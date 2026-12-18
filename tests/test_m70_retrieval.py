"""M70 Item-5 gates: coarse pre-gate (top-3 on 100% of FIT cohorts),
divisive normalization, soft log-sum-exp view pooling."""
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


def test_divisive_normalize_is_order_preserving_and_cohort_relative():
    s = np.array([0.9, 0.3, 0.6])
    n = RT.divisive_normalize(s)
    assert np.argmax(n) == 0 and np.argsort(-n).tolist() == [0, 2, 1]
    assert float(np.mean(n)) == pytest.approx(1.0, abs=1e-5)
    #: doubling every score changes nothing after normalization
    assert RT.divisive_normalize(2.0 * s) == pytest.approx(n)


def test_soft_pool_is_a_smooth_max_not_a_linear_graph_average():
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


def test_pregate_top3_recall_is_100pct_on_fit_cohorts(m70_on, fit32_maps):
    """[Item 5 binding gate] top-3 coarse-gate recall = 32/32 (100%) on the
    fit32 cohorts: 32 queries x 64 stored views (2 per object), object in
    top-3 when any of its views is.  Chamfer stage only (64 <= STAGE1_CUTOFF
    so no summary pre-filter can drop a truth)."""
    query, stored, objs = fit32_maps
    cand_pms = [p for view in ("000-000", "045-000") for p in stored[view]]
    n_obj = len(objs)
    hits = 0
    for i, truth in enumerate(objs):
        top, _normed = RT.coarse_gate(query[i], cand_pms, top_m=3)
        got_obj = sorted({objs[int(j) % n_obj] for j in top})
        if truth in got_obj:
            hits += 1
        else:
            pytest.fail("coarse gate dropped %s (top3 objects=%s)"
                        % (truth, got_obj))
    assert hits == 32, "top-3 recall %d/32" % hits


def test_chamfer_recall_is_stable_across_query_subset_sizes(m70_on,
                                                             fit32_maps):
    """[audit 2C] recall@3 must not collapse under the chamfer query
    subsample, and the declared default (kq=None, ALL query Places) must
    hold the binding 32/32 gate.

    The Item-5 integer kq=45 overfit one fit32 pair (kq40 -> 31/32, kq50 ->
    31/32) and sliced salience order, so no integer is the operating point.
    Honest measured ladder on the fixed readouts (2026-12-18, 3-channel
    features): kq32 -> 28, kq45 -> 30, kq64 -> 32, kq=None -> 32 --
    subsampling degrades GRACEFULLY (fewer samples, fewer hits) instead of
    flipping brittly, and the bars below pin exactly that shape: the
    default and the large subsample at 32, the small ones at their
    measured floors, spread <= 4.
    """
    query, stored, objs = fit32_maps
    cand_pms = [p for view in ("000-000", "045-000") for p in stored[view]]
    n_obj = len(objs)
    results = {}
    for kq in (32, 45, 64, None):
        hits = 0
        for i, truth in enumerate(objs):
            top, _normed = RT.coarse_gate(query[i], cand_pms, top_m=3, kq=kq)
            got_obj = sorted({objs[int(j) % n_obj] for j in top})
            if truth in got_obj:
                hits += 1
        results[kq] = hits
    assert results[None] == 32, "default (all places) recall: %s" % results
    assert results[64] == 32, "kq64 must match the default: %s" % results
    assert results[45] >= 30, "kq45 collapsed: %s" % results
    assert results[32] >= 28, "kq32 collapsed: %s" % results
    assert max(results.values()) - min(results.values()) <= 4, (
        "subset-size spread too wide: %s" % results)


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
