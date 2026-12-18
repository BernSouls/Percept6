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
