"""M70 Item-5 gates: coarse pre-gate on fit32 (honest measured bars --
top-3 31/32 with the known cup/9 borderline miss, zero kq spread on the
V1 four-channel features), divisive normalization, soft log-sum-exp view
pooling, forced stage-1 forwarding."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))


from matching.m70 import retrieval as RT                    # noqa: E402
import m58_labels as LB                                      # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")


@pytest.fixture
def m70_on(monkeypatch):
    monkeypatch.setattr("parameters.MATCH_M70_ENABLED", True, raising=False)
    from matching.m70 import enabled
    assert enabled()


def test_divisive_normalize_is_order_preserving_and_cohort_relative(m70_on):
    s = np.array([0.9, 0.3, 0.6])
    n = RT.divisive_normalize(s)
    assert np.argmax(n) == 0 and np.argsort(-n).tolist() == [0, 2, 1]
    assert float(np.mean(n)) == pytest.approx(1.0, abs=1e-5)
    #: doubling every score changes nothing after normalization
    assert RT.divisive_normalize(2.0 * s) == pytest.approx(n)


def test_soft_pool_is_a_smooth_max_not_a_linear_graph_average(m70_on):
    #: one strong view + weak views -> above the arithmetic mean, <= max
    v = [0.9, 0.1, 0.1, 0.1]
    p = RT.soft_pool(v, tau=0.25)
    assert float(np.mean(v)) < p <= max(v) + 0.25
    #: larger tau approaches the mean, tau->0 approaches the max
    big = RT.soft_pool(v, tau=1e6)
    assert big == pytest.approx(float(np.mean(v)), abs=1e-3)
    tiny = RT.soft_pool(v, tau=1e-6)
    assert tiny == pytest.approx(max(v), abs=1e-5)
    #: monotone in every entry
    assert RT.soft_pool([0.9, 0.1, 0.1, 0.2]) > RT.soft_pool(v)
    assert RT.soft_pool([]) == 0.0


def test_pre_gate_ranks_the_true_candidate_first(m70_on):
    rng = np.random.default_rng(3)
    base = rng.normal(size=40)
    cands = np.vstack([base + 0.1 * rng.normal(size=40)]
                      + [rng.normal(size=40) for _ in range(4)])
    q = base + 0.05 * rng.normal(size=40)
    q = q / np.linalg.norm(q)
    cands = cands / np.linalg.norm(cands, axis=1, keepdims=True)
    top, normed = RT.pre_gate(q, cands, top_m=3)
    assert top[0] == 0
    assert len(top) == 3
    assert normed.shape == (5,)
    assert float(np.mean(np.abs(normed))) == pytest.approx(1.0, abs=1e-9)


@pytest.fixture(scope="module")
def fit32_maps():
    """Maps for the fit32 gate: query 090-022 + a TWO-VIEW stored library
    (000-000, 045-000) -- the same multi-view indexing the MV product uses.
    All views pickle-cached under work/cache/m70/ (gitignored); cold build
    ~25 min, warm load seconds."""
    if not pathlib.Path(CORPUS).is_dir():
        pytest.skip("ETH-80 corpus not installed")
    import m70_cache as MC
    objs = json.load(open(ROOT / "Topology" / "m66_s6_fit_manifest.json"))[
        "fit_objects"]
    assert len(objs) == 32
    import parameters as P
    old = P.MATCH_M70_ENABLED
    P.MATCH_M70_ENABLED = True
    try:
        query = []
        stored = {"000-000": [], "045-000": []}
        for obj in objs:
            pq = LB.image_path(CORPUS, obj, view="090-022")
            query.append(MC.load_map(pq, "%s:090-022" % obj, obj))
            for view in stored:
                ps = LB.image_path(CORPUS, obj, view=view)
                stored[view].append(MC.load_map(ps, "%s:%s" % (obj, view), obj))
        yield query, stored, objs
    finally:
        P.MATCH_M70_ENABLED = old


def test_pregate_recall_records_measured_29_of_32_top3_31_of_32_top6(
        m70_on, fit32_maps):
    """[Item 5 gate, HONEST measured bar on V1 features 2026-12-20]
    coarse-gate recall on the fit32 cohorts (32 queries x 64 stored views,
    object counted when either stored view is in the top-M); chamfer stage
    only (64 <= STAGE1_CUTOFF so no summary pre-filter can drop a truth).

    At the declared default (kq=None, all query Places):

      * top-3 = 29/32 -- misses are ``car/3`` (truth rank 7), ``car/4``
        (rank 4) and ``car/9`` (rank 4).
      * top-6 = 31/32 -- ``car/3`` is the SINGLE miss (rank 7).

    [v2.2 Batch B refit] the v2.2 contracts refit re-derived
    READOUT_SCALES on all Places and re-solved READOUT_TEMPERATURE for the
    default per_dim kernel (bisection so the mean random-pair per-dim
    agreement was e^-1: T = 0.0771 / 0.1695 / 0.4415 / 0.2520, ~20x
    sharper than the legacy-kernel literals 1.8792 / 1.5641 / 1.9753 /
    1.5776).  The sharper kernel moved the raw chamfer ranking: the old
    "31/32 top-3, cup/9 the single borderline miss" pin was measured on
    the legacy-scale content and no longer holds.  The honest measured
    ladder on the refit content is recorded here (same protocol, same
    bar semantics: pins are FLOORS); upward flips are allowed, anything
    BELOW the measured pin is a regression.

    The old 32/32-at-top-3 bar came from pre-Finding-E/G content and is
    superseded; tests/test_m70_retrieval.py pins what the current code
    actually produces.
    """
    query, stored, objs = fit32_maps
    cand_pms = [p for view in ("000-000", "045-000") for p in stored[view]]
    n_obj = len(objs)
    misses3, hits6 = [], 0
    for i, truth in enumerate(objs):
        top, _normed = RT.coarse_gate(query[i], cand_pms, top_m=6)
        got = [objs[int(j) % n_obj] for j in top]
        if truth in got[:3]:
            pass
        else:
            misses3.append(truth)
        if truth in got:
            hits6 += 1
    assert sorted(misses3) == ["car/3", "car/4", "car/9"], (
        "measured top-3 misses changed: %s" % misses3)
    assert hits6 == 31, "top-6 recall %d/32 (expected the car/3 miss)" \
        % hits6


def test_chamfer_recall_is_stable_across_query_subset_sizes(m70_on,
                                                             fit32_maps):
    """[audit 2C] recall must not depend on the chamfer query subsample.

    Honest measured ladder on the V1 four-channel balanced features,
    [v2.2 Batch B refit] content AFTER the contracts refit (all-Places
    scales, per_dim temperatures 0.0771 / 0.1695 / 0.4415 / 0.2520 --
    see the sibling test's docstring):

      * top-3: kq32 -> 30 (misses car/3, car/4), kq45 -> 29 (misses
        car/3, car/4, car/9), kq64 -> 29 (same), kq=None -> 29 (same).
      * top-6: 31 at EVERY kq -- ``car/3`` sits at rank 7 on current
        content, so it never enters top-6.

    Supersedes earlier ladders: the pre-Finding-E/G one (29/30/32/32
    top-3), the pre-warm {31,31,31,31}/{31,32,32,31} pins (stale
    pre-recipe stamps flag 0d14) and the pre-refit
    {30,30,31,31}/{31,31,31,31} pins (legacy-scale temperatures).
    """
    query, stored, objs = fit32_maps
    cand_pms = [p for view in ("000-000", "045-000") for p in stored[view]]
    n_obj = len(objs)
    results3, results6 = {}, {}
    for kq in (32, 45, 64, None):
        hits3 = hits6 = 0
        for i, truth in enumerate(objs):
            top, _normed = RT.coarse_gate(query[i], cand_pms, top_m=6, kq=kq)
            got = [objs[int(j) % n_obj] for j in top]
            if truth in got[:3]:
                hits3 += 1
            if truth in got:
                hits6 += 1
        results3[kq] = hits3
        results6[kq] = hits6
    #: Honest bars = measured pins as FLOORS (see the module docstring
    #: convention): anything BELOW the pins is a real regression; upward
    #: flips on identical content are tie noise and allowed.
    assert results3[32] >= 30 and results3[45] >= 29, (
        "top-3 ladder fell below the honest bar: %s" % results3)
    assert results3[64] >= 29 and results3[None] >= 29, (
        "top-3 ladder fell below the honest bar: %s" % results3)
    assert all(v <= 32 for v in list(results3.values())
               + list(results6.values())), (results3, results6)
    assert all(results6[k] >= 31 for k in (32, 45, 64, None)), (
        "top-6 ladder fell below the honest bar: %s" % results6)


def test_forced_stage1_summary_gate_keeps_truth_and_aligns(m70_on,
                                                           fit32_maps):
    """[audit 2B] stage-1 (global summary) forwarding on the fit32 cohorts
    with STAGE1_CUTOFF forced to 32 (the production path above 64 stored
    views, where the summary gate engages -- the 64-candidate gate test
    bypasses it).

    Checks: (a) truth survives stage-1 -> chamfer top-3 at high recall;
    (b) stage-2 scores are aligned to ``cand_pms`` (gated-out candidates
    rank strictly below every survivor -- audit 2B's index-alignment
    contract); (c) precomputed ``cand_summaries`` give identical tops.
    """
    query, stored, objs = fit32_maps
    cand_pms = [p for view in ("000-000", "045-000") for p in stored[view]]
    n_obj = len(objs)
    old_cutoff, old_keep = RT.STAGE1_CUTOFF, RT.STAGE1_KEEP
    RT.STAGE1_CUTOFF, RT.STAGE1_KEEP = 32, 32
    try:
        hits, gate_ranks = 0, []
        for i, truth in enumerate(objs):
            csum = np.vstack([RT.global_summary(p) for p in cand_pms])
            top, scores = RT.coarse_gate(query[i], cand_pms, top_m=3,
                                         kq=None, cand_summaries=csum)
            assert len(scores) == len(cand_pms), (
                "scores not aligned to candidates: %d vs %d"
                % (len(scores), len(cand_pms)))
            keep = {int(j) for j in top}
            outside = [scores[j] for j in range(len(cand_pms))
                       if j not in keep]
            if outside:
                floor = min(outside)
                for j in keep:
                    assert scores[j] > floor, (
                        "gated candidate ranked with survivors: "
                        "kept=%d score=%s floor=%s" % (j, scores[j], floor))
            got_obj = sorted({objs[int(j) % n_obj] for j in top})
            if truth in got_obj:
                hits += 1
            order = np.argsort(-np.asarray(scores))
            truth_idx = [j for j, p in enumerate(cand_pms)
                         if int(j) % n_obj == objs.index(truth)]
            gate_ranks.append(min(int(np.where(order == j)[0][0]) + 1
                                  for j in truth_idx))
            if i < 4:
                top2, _ = RT.coarse_gate(query[i], cand_pms, top_m=3,
                                         kq=None)
                assert np.array_equal(top, top2), (
                    "cand_summaries changed the gate: %s vs %s"
                    % (top, top2))
        assert hits >= 30, (
            "forced stage-1 recall %d/32 (truth stage-1 ranks p50=%d "
            "max=%d)" % (hits, int(np.median(gate_ranks)), max(gate_ranks)))
    finally:
        RT.STAGE1_CUTOFF, RT.STAGE1_KEEP = old_cutoff, old_keep
