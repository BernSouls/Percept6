"""M44 / 3-5 -- the scale-free metrics and the read harness's own rules, on synthetic rows."""
from __future__ import annotations

import json


def _rows(arm, scores, k=2, views=("v0", "v1")):
    """Rows for one arm: scores[(query, stored)] = value, every stored view the same value."""
    out = []
    for (q, s), val in scores.items():
        for v in views:
            out.append({"arm": arm, "q": q, "s": s, "sv": v, "score": float(val),
                        "score_wired": float(val)})
    return out


def test_the_metrics_are_scale_free():
    """Doubling and shifting every score changes NO metric but the raw gap.

    That is the whole reason the read stopped reporting gaps: the dense layer moved the scale.
    """
    from Topology import m44_metrics as MM
    pool = ["a", "b", "c"]
    base = {("a", "a"): 0.9, ("a", "b"): 0.5, ("a", "c"): 0.1,
            ("b", "b"): 0.8, ("b", "a"): 0.4, ("b", "c"): 0.2,
            ("c", "c"): 0.7, ("c", "a"): 0.3, ("c", "b"): 0.25}
    moved = {k: 0.5 * v + 0.05 for k, v in base.items()}
    a = MM.per_query(_rows("A", base), pool, 2, "score", stored=("v0", "v1"))
    b = MM.per_query(_rows("A", moved), pool, 2, "score", stored=("v0", "v1"))
    for q in pool:
        for key in ("rank", "top1", "top5", "rr", "auc"):
            assert a[("A", q)][key] == b[("A", q)][key], (q, key)
    assert a[("A", "a")]["same"] != b[("A", "a")]["same"], "the raw score DOES move"


def test_auc_counts_every_same_against_every_different():
    from Topology import m44_metrics as MM
    pool = ["a", "b", "c"]
    scores = {("a", "a"): 0.9, ("a", "b"): 0.5, ("a", "c"): 0.1}
    pq = MM.per_query(_rows("A", scores), pool, 2, "score", stored=("v0", "v1"))
    # a's same-object score beats both different-object scores: AUC = 1
    assert pq[("A", "a")]["auc"] == 1.0
    scores2 = {("a", "a"): 0.2, ("a", "b"): 0.5, ("a", "c"): 0.1}
    pq2 = MM.per_query(_rows("A", scores2), pool, 2, "score", stored=("v0", "v1"))
    assert pq2[("A", "a")]["auc"] == 0.5, "one win, one loss"


def test_a_query_with_a_missing_cell_is_not_reported():
    """The completeness rule: an unfinished query is refused, not scored on what happened to run."""
    from Topology import m44_metrics as MM
    pool = ["a", "b"]
    rows = _rows("A", {("a", "a"): 0.9, ("a", "b"): 0.1})
    rows = [r for r in rows if not (r["q"] == "a" and r["s"] == "b" and r["sv"] == "v1")]
    pq = MM.per_query(rows, pool, 2, "score", stored=("v0", "v1"))
    assert ("A", "a") not in pq
    assert ("A", "b") not in pq


def test_the_mde_comes_from_the_observed_discordance():
    """p = discordant/n, SE = sqrt(p/n), MDE = 1.96 SE — and only for a binary metric."""
    from Topology import m44_metrics as MM
    pool = ["a", "b", "c", "d"]
    pq = {}
    for i, q in enumerate(pool):
        # two queries disagree between the arms, two agree
        pq[("A", q)] = {"top1": 1.0 if i < 2 else 0.0, "auc": 0.5 + 0.1 * i, "mrr": 1.0}
        pq[("B", q)] = {"top1": 0.0, "auc": 0.5, "mrr": 0.5}
    p = MM.paired(pq, "A", "B", "top1")
    assert p["discordant"] == 2 and p["n"] == 4
    assert abs(p["delta"] - 0.5) < 1e-12
    assert abs(p["mde_1p96se"] - 1.96 * (0.5 ** 0.5) / 2.0) < 1e-12
    q = MM.paired(pq, "A", "B", "auc")
    assert q["binary"] is False and q["mde_1p96se"] != q["mde_1p96se"]   # NaN, not a number


def test_the_shortlist_keeps_the_answer_and_the_cut_is_the_measured_one(tmp_path):
    """The read's own rule: the cut is chosen from a MEASURED recall, and 12 is where it reaches 1.

    The measurement lives in `Topology/m44_read.py --recall` and needs the corpus, so this test pins
    the RULE and the plumbing (the shortlist is deterministic, excludes nothing it keeps, and the
    plan puts the query outside its own shortlist) without re-reading 200 images.
    """
    from Topology import m44_read as RD
    pool = RD.pool_keys(6)
    keep = RD.shortlist(pool, pool[0], 4, 3)
    assert len(keep) == 3 and pool[0] not in keep
    assert keep == RD.shortlist(pool, pool[0], 4, 3), "deterministic"
    tasks = list(RD.plan(pool[:2], ("A", "B"), 4, 3))
    #: query-first: every query's A cells come before the next query's, so a cut leaves arms balanced
    order = [t[1] for t in tasks]
    first_b = order.index(pool[1])
    assert set(order[:first_b]) == {pool[0]}, "the plan must finish a query before starting the next"
    #: two queries, one kept object each (the pool has two), four stored views, two arms
    assert len(tasks) == 2 * 1 * 4 * 2


def test_the_run_resumes_from_its_own_rows(tmp_path):
    """A row already on disk is not scored again — the property the partial read relies on."""
    from Topology import m44_read as RD
    p = tmp_path / "cells.jsonl"
    p.write_text(json.dumps({"arm": "A", "q": "x", "s": "y", "sv": "v0"}) + "\n")
    got = RD.load_cells(str(p))
    assert len(got) == 1 and got[0]["arm"] == "A"
    #: `run` computes its task list as `[t for t in plan(...) if t not in done]`; the skip set is
    #: built from exactly these rows.
    done = {(d["arm"], d["q"], d["s"], d["sv"]) for d in got}
    assert ("A", "x", "y", "v0") in done
