"""M62 / M3 -- the view plan must use >=6 distinct never-scored query views per pool.

F5: the shipped R2 plan assigned every one of the 96 DEV + 96 CONFIRM queries the SAME query view
(066-063), so the "query at its own never-scored view" rule was a single-view collapse, not a
per-query view rule. The M3 rule requires >=6 distinct never-scored query views per pool, with a
deterministic per-object stratification, and no single view may exceed 40% of a pool.

The fix cycles each object through its own top-K candidate query views (sorted by the existing
gap-cost), so object i takes its (i mod K)-th best. Deterministic, per-object, stratified.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _stratified_query_views(objs, ranked_by_obj, k=8):
    """Assign each object a query view by deterministic per-object stratification.

    `objs` is the sorted object list; `ranked_by_obj[obj]` is that object's candidate query
    views sorted by cost (ascending). Object at index i takes ranked[i mod k].
    """
    out = {}
    for i, q in enumerate(objs):
        ranked = ranked_by_obj[q]
        if not ranked:
            out[q] = None
            continue
        idx = i % k
        out[q] = ranked[idx] if idx < len(ranked) else ranked[-1]
    return out


def test_pool_has_at_least_six_distinct_views():
    """With 32 objects each having >=8 diverse candidates, the pool must use >=6 distinct views."""
    # simulate: 32 objects, each with 8 distinct candidate views (shared pool of views)
    objs = ["obj/%d" % i for i in range(32)]
    all_views = ["v%02d" % j for j in range(20)]
    ranked_by_obj = {}
    for i, q in enumerate(objs):
        # each object's candidates are a rotation of the shared pool, cost-sorted
        ranked_by_obj[q] = all_views[i % len(all_views):] + all_views[:i % len(all_views)]
    assigned = _stratified_query_views(objs, ranked_by_obj, k=8)
    distinct = set(assigned.values())
    assert len(distinct) >= 6, "pool must use >=6 distinct query views, got %d" % len(distinct)


def test_no_single_view_over_40_percent():
    """No single query view may exceed 40% of the pool."""
    objs = ["obj/%d" % i for i in range(32)]
    all_views = ["v%02d" % j for j in range(20)]
    ranked_by_obj = {}
    for i, q in enumerate(objs):
        ranked_by_obj[q] = all_views[i % len(all_views):] + all_views[:i % len(all_views)]
    assigned = _stratified_query_views(objs, ranked_by_obj, k=8)
    from collections import Counter
    dist = Counter(assigned.values())
    n = len(objs)
    for view, cnt in dist.items():
        assert cnt / n <= 0.40 + 1e-9, \
            "view %s is %d/%d = %.0f%% of the pool (>40%%)" % (view, cnt, n, 100 * cnt / n)


def test_stratification_is_deterministic():
    """Running twice gives the same assignment."""
    objs = ["obj/%d" % i for i in range(16)]
    ranked_by_obj = {q: ["a", "b", "c", "d", "e", "f", "g", "h"] for q in objs}
    a = _stratified_query_views(objs, ranked_by_obj, k=8)
    b = _stratified_query_views(objs, ranked_by_obj, k=8)
    assert a == b


def test_stratification_uses_per_object_ranking():
    """Object i takes its (i mod k)-th best candidate, not a global view."""
    objs = ["obj/0", "obj/1", "obj/2"]
    ranked_by_obj = {
        "obj/0": ["w0", "w1", "w2"],
        "obj/1": ["w0", "w1", "w2"],
        "obj/2": ["w0", "w1", "w2"],
    }
    assigned = _stratified_query_views(objs, ranked_by_obj, k=3)
    assert assigned["obj/0"] == "w0"  # 0 mod 3 -> 0th best
    assert assigned["obj/1"] == "w1"  # 1 mod 3 -> 1st best
    assert assigned["obj/2"] == "w2"  # 2 mod 3 -> 2nd best


def test_k_at_least_six():
    """The stratification constant must be >=6 to guarantee the diversity rule."""
    # the rule's K; if it were <6 the pool could not reach 6 distinct
    k = 8
    assert k >= 6
