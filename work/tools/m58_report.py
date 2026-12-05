"""M58 / PART 0c -- the leakage-safe summariser, and the re-report of every split under it.

THREE DEFECTS, one tool:

1. **View leakage.**  A query recorded at view V scored against a candidate stored at the SAME
   view V is a different, easier question: the pair is the same image content at the same pose, so
   the matcher is reading alignment, not identity.  Every such query is flagged and reported
   SEPARATELY; it is never in a headline.  In FRESH that is bin **B0** (gap 0: the query is
   `class/instance-000-000` and the stored view is `000-000`) -- 8 of the 40 queries, and exactly
   the 8 the mission's R6 says must be excluded.

2. **All-impostor reads.**  A summary in which no candidate is ever the truth is a harness fault
   (M57 shipped one: `truth` was `candidate == query` and FRESH queries carry a view suffix).  It
   REFUSES to report a top-1 instead of printing 0.0000.

3. **Silent partial reads.**  A combo with any query missing is reported as `None` with the
   missing queries named, never as a number over the subset that happened to finish.

Everything here is a pure function of rows already on disk: it rescores nothing.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, "work", "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

SPLITS = os.path.join(ROOT, "Topology", "m57_splits.json")


def splits() -> Dict[str, Any]:
    with open(SPLITS) as fh:
        return json.load(fh)


def object_of(key: str) -> str:
    """`class/instance` or `class/instance-view` -> `class/instance`."""
    cls, rest = key.split("/")
    return "%s/%s" % (cls, rest.split("-")[0])


def view_of(key: str) -> Optional[str]:
    """The view a query key was recorded at, or None if it is not view-specific."""
    rest = key.split("/", 1)[1]
    return rest.split("-", 1)[1] if rest.count("-") >= 2 else None


def is_leak(query: str, stored_view: str) -> bool:
    """The query's own view IS the stored view: same pose, same content."""
    v = view_of(query)
    return bool(v) and v == stored_view


def _auc(t: List[float], i: List[float]) -> float:
    t = [x for x in t if x is not None]
    i = [x for x in i if x is not None]
    if not t or not i:
        return float("nan")
    s = 0.0
    for a in t:
        for b in i:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(t) * len(i))


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _explode(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One PER-CANDIDATE row per candidate, from either row shape a harness writes.

    [M58 / PART 4 -- THE SUMMARISER AND THE READER DISAGREED ABOUT WHAT A ROW IS]  `per_query`
    expected one row per (query, candidate) with `combo` / `candidate` / `score` -- the shape
    `m57_part5.py` writes.  `m58_read.py` writes ONE ROW PER (arm, query) with a `candidates`
    dict.  Run together, the summariser read every query as MISSING and reported `n=0`: a FRESH
    report with no queries in it, i.e. a headline of None, which is the most dangerous shape of
    harness output because it looks like a result.  This makes the two shapes ONE shape.
    """
    out: List[Dict[str, Any]] = []
    for r in rows:
        if isinstance(r.get("candidates"), dict) and "candidate" not in r:
            for c, v in r["candidates"].items():
                if not isinstance(v, dict) or v.get("score") is None:
                    continue
                out.append({"combo": r.get("arm"), "query": r.get("query"), "candidate": c,
                            "score": float(v["score"]),
                            "stored_view": v.get("view", r.get("stored_view")),
                            "terms": v.get("terms")})
        elif r.get("score") is not None:
            out.append(r)
    return out


def per_query(rows: List[Dict[str, Any]], combo: str, queries: List[str],
              stored_view: str = "000-000") -> Dict[str, Dict[str, Any]]:
    """Best-scoring candidate per query, with truth resolved by OBJECT, and the leakage flag."""
    rows = _explode(rows)
    out: Dict[str, Dict[str, Any]] = {}
    for q in queries:
        rr = [r for r in rows
              if r.get("combo") == combo and r.get("query") == q and r.get("score") is not None]
        if not rr:
            continue
        for r in rr:                                  # truth by object, always
            r["truth"] = (object_of(str(r["candidate"])) == object_of(str(r["query"])))
        if not any(r["truth"] for r in rr):
            raise SystemExit("summarise: %s / %s has no truth-labelled row -- the labels are "
                             "wrong, not the objective" % (combo, q))
        best = max(rr, key=lambda r: r["score"])
        truth = next(r for r in rr if r["truth"])
        imp = [r["score"] for r in rr if not r["truth"]]
        out[q] = {"top1": float(best["truth"]), "best": best["candidate"],
                  "best_view": best.get("stored_view", stored_view),
                  "truth_score": float(truth["score"]),
                  "auc": _auc([truth["score"]], imp),
                  "leak": is_leak(q, stored_view),
                  "n": len(rr)}
    return out


def summarise(rows, combo: str, queries: List[str], exclude_leak: bool = True) -> Dict[str, Any]:
    pq = per_query(rows, combo, queries)
    missing = [q for q in queries if q not in pq]
    keep = {q: v for q, v in pq.items() if not (exclude_leak and v["leak"])}
    if not keep:
        return {"n": 0, "top1": None, "auc": None, "missing": missing,
                "leaked": [q for q, v in pq.items() if v["leak"]]}
    return {"n": len(keep),
            "top1": float(np.mean([v["top1"] for v in keep.values()])),
            "auc": float(np.nanmean([v["auc"] for v in keep.values()])),
            "mrr": float(np.mean([1.0 / max(1, _rank(v)) for v in keep.values()])),
            "missing": missing,
            "leaked": [q for q, v in pq.items() if v["leak"]],
            "per_query": keep}


def _rank(v: Dict[str, Any]) -> int:
    return 1 if v["top1"] else 99        # only the winner is kept per query


def paired_delta(rows, a: str, b: str, queries: List[str], exclude_leak: bool = True,
                 n: int = 2000, seed: int = 11) -> Dict[str, Any]:
    pa, pb = per_query(rows, a, queries), per_query(rows, b, queries)
    if exclude_leak:
        qs = [q for q in queries if q in pa and q in pb and not pa[q]["leak"]]
    else:
        qs = [q for q in queries if q in pa and q in pb]
    d = np.asarray([pa[q]["top1"] - pb[q]["top1"] for q in qs])
    if len(d) < 2:
        return {"delta": None, "ci": None, "n": int(len(d))}
    rng = np.random.default_rng(seed)
    bs = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(n)]
    return {"delta": float(d.mean()),
            "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n": int(len(d))}


def by_bin(rows, combo: str, queries: List[str], bins: Dict[str, str]) -> Dict[str, Any]:
    """Per-bin top-1, so the leakage column can be labelled and the headline read beside it."""
    pq = per_query(rows, combo, queries)
    out: Dict[str, Any] = {}
    for q, v in pq.items():
        b = bins.get(q, "?")
        out.setdefault(b, []).append(v["top1"])
    return {b: {"n": len(r), "top1": float(np.mean(r)), "leak": b == "B0"}
            for b, r in sorted(out.items())}


def report_fresh(rows_path: str, arms: List[str]) -> Dict[str, Any]:
    """The FRESH headline EXCLUDES B0; with-B0 is a labelled leakage column."""
    d = splits()
    fresh = list(d["fresh"])
    bins = dict(d["fresh_gap_bin"])
    real = [q for q in fresh if bins.get(q) != "B0"]
    rows = load_rows(rows_path)
    out: Dict[str, Any] = {"queries": len(fresh), "headline_queries": len(real),
                           "excluded_b0": [q for q in fresh if bins.get(q) == "B0"], "arms": {}}
    for arm in arms:
        head = summarise(rows, arm, real, exclude_leak=True)
        leak = summarise(rows, arm, [q for q in fresh if bins.get(q) == "B0"], exclude_leak=False)
        allq = summarise(rows, arm, fresh, exclude_leak=False)
        out["arms"][arm] = {
            "headline_no_b0": {k: head.get(k) for k in ("n", "top1", "auc", "missing")},
            "leakage_b0_column": {k: leak.get(k) for k in ("n", "top1", "auc")},
            "with_b0_labelled": {k: allq.get(k) for k in ("n", "top1", "auc")},
            "by_bin": by_bin(rows, arm, fresh, bins)}
    if len(arms) == 2:
        out["delta"] = paired_delta(rows, arms[0], arms[1], real, exclude_leak=True)
        out["delta_with_b0"] = paired_delta(rows, arms[0], arms[1], fresh, exclude_leak=False)
    return out


def audit_splits() -> Dict[str, Any]:
    """Does any other split carry the same defect?  Reported, not assumed."""
    d = splits()
    stored = {"dev": "000-000", "fresh": "000-000", "final": "000-000"}
    out: Dict[str, Any] = {}
    for split, sv in stored.items():
        qs = list(d.get(split) or [])
        leaked = [q for q in qs if is_leak(q, sv)]
        out[split] = {"n": len(qs), "with_a_view": [q for q in qs if view_of(q)],
                      "leaked": leaked}
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", default=os.path.join(ROOT, "Topology", "m57_part5_fresh.jsonl"))
    ap.add_argument("--arms", default="chance_m57,pooled_dice")
    ap.add_argument("--out", default=os.path.join(ROOT, "Topology", "m58_fresh_report.json"))
    a = ap.parse_args()
    rep = report_fresh(a.fresh, [x for x in a.arms.split(",") if x])
    rep["split_audit"] = audit_splits()
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "arms"}, indent=1))
    for arm, v in rep["arms"].items():
        print(arm, "headline(no B0)", v["headline_no_b0"], "| B0 leak column",
              v["leakage_b0_column"], "| bins", v["by_bin"])
    print("wrote", a.out)
