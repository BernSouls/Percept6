"""M58 / PART 4 -- PER-BIN, PER-TERM AUC.

THE QUESTION.  For every gap bin separately: on a query's shortlist, does the TRUE object's TERM
come out above the impostors'?  For each term the objective actually measured, using the term's OWN
values carried in the rows by the one scorer.

RULES.  R6: the FRESH headline excludes B0 (gap 0 -- the stored view IS the query view); with-B0 is
a labelled leakage column beside it, never inside a headline.  R7: no dense mass enters any
denominator here -- the terms are ratios the objective already formed, and this tool averages AUCs
over queries.  An UNMEASURED term (None) is skipped, never scored as zero.

Run:  .venv/bin/python work/tools/m58_perterm.py --rows Topology/m58_read_rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work" / "tools"))

import m58_labels as LB  # noqa: E402


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _auc(pos: List[float], neg: List[float]) -> float:
    """P(pos > neg) with ties counting 1/2.  NaN when either side is empty."""
    if not pos or not neg:
        return float("nan")
    s = 0.0
    for x in pos:
        for y in neg:
            s += 1.0 if x > y else (0.5 if x == y else 0.0)
    return s / (len(pos) * len(neg))


def per_query_terms(row: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """term -> AUC over THIS query's shortlist, for every term present on the candidates."""
    cand = row.get("candidates") or {}
    truth = row.get("truth")
    if not cand or truth not in cand:
        return {}
    names = {"__score__"}
    for v in cand.values():
        if isinstance(v.get("terms"), dict):
            names |= set(v["terms"])
    out: Dict[str, Optional[float]] = {}
    for name in sorted(names):
        pos, neg = [], []
        for c, v in cand.items():
            if name == "__score__":
                x = v.get("score")
            else:
                t = v.get("terms")
                x = t.get(name) if isinstance(t, dict) else None
            if x is None:
                continue                       # unmeasured for this pair: not a zero
            (pos if c == truth else neg).append(float(x))
        out[name] = _auc(pos, neg) if (pos and neg) else None
    return out


def summarise(rows: List[Dict[str, Any]], arm: str, queries: List[str],
              bins: Dict[str, str], exclude_leak: bool = True) -> Dict[str, Any]:
    want = set(queries)
    by_q: Dict[str, Dict[str, Optional[float]]] = {}
    for r in rows:
        if r.get("arm") != arm or r.get("query") not in want:
            continue
        if r.get("rank") is None or r.get("error"):
            continue
        if exclude_leak and bins.get(r["query"]) == "B0":
            continue
        by_q[r["query"]] = per_query_terms(r)
    terms = sorted({t for v in by_q.values() for t in v})
    out: Dict[str, Any] = {"arm": arm, "queries": len(by_q),
                           "excluded_b0": sorted(q for q in want if bins.get(q) == "B0")
                           if exclude_leak else [],
                           "pooled": {}, "by_bin": {}}
    for t in terms:
        vals = [v[t] for v in by_q.values() if v.get(t) is not None]
        out["pooled"][t] = {"auc": float(np.mean(vals)) if vals else None,
                            "n_queries": len(vals)}
    for b in sorted({bins.get(q, "?") for q in by_q}):
        qs = [q for q in by_q if bins.get(q, "?") == b]
        out["by_bin"][b] = {"n": len(qs), "leak": b == "B0"}
        for t in terms:
            vals = [by_q[q][t] for q in qs if by_q[q].get(t) is not None]
            out["by_bin"][b][t] = {"auc": float(np.mean(vals)) if vals else None,
                                   "n": len(vals)}
    top1 = [1.0 if r.get("rank") == 1 else 0.0 for r in rows
            if r.get("arm") == arm and r.get("query") in by_q]
    out["top1"] = float(np.mean(top1)) if top1 else None
    return out


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(ROOT / "Topology" / "m58_read_rows.jsonl"))
    ap.add_argument("--arms", default="")
    ap.add_argument("--queries", default="fresh")
    ap.add_argument("--out", default=str(ROOT / "Topology" / "m58_perterm.json"))
    a = ap.parse_args(argv)
    rows = load_rows(a.rows)
    arms = [x for x in a.arms.split(",") if x] or sorted({r.get("arm") for r in rows})
    d = json.loads((ROOT / "Topology" / "m57_splits.json").read_text(encoding="utf-8"))
    queries = list(d[a.queries]) if a.queries in d else [x for x in a.queries.split(",") if x]
    bins = LB.gap_bins()
    out = {"rows": a.rows, "queries": a.queries, "n_rows": len(rows), "arms": {}}
    for arm in arms:
        s = summarise(rows, arm, queries, bins, exclude_leak=True)
        leak = summarise(rows, arm, queries, bins, exclude_leak=False)
        out["arms"][arm] = {"headline": s, "with_b0_labelled_leakage": leak["pooled"]}
        print("%-12s n=%-3d top1=%.4f  " % (arm, s["queries"], s["top1"] or 0.0)
              + "  ".join("%s=%.3f" % (t, v["auc"]) for t, v in s["pooled"].items()
                          if v["auc"] is not None))
        for b, v in s["by_bin"].items():
            if b == "B0":
                continue
            line = "    %-3s n=%-2d " % (b, v["n"])
            line += "  ".join("%s=%.3f" % (t, v[t]["auc"]) for t in v
                              if t not in ("n", "leak") and v[t]["auc"] is not None)
            print(line)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
