"""dense_audit / a5 -- the same cells read as three galleries (k = 1, 2, 4), honestly.

The read already scored every stored view of every shortlisted object, so the galleries cost nothing
new: a k-view gallery is the MAX over the first k stored views, which is exactly what the read's own
aggregation does.  The views are FIXED IN ADVANCE (`000-000`, then `090-000`, then the ladder), never
chosen to suit an arm.

The reporting rule, from the mission: an arm ordering may not be claimed from fewer than 16 queries
or fewer than 8 classes.  This script prints the counts next to the numbers so that rule can be
applied to whatever file it is pointed at.

    python3 Topology/dense_audit/a5_galleries.py --cells Topology/m45_read_cells.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

QUERIES = ("apple/10", "apple/2", "apple/4", "apple/5", "apple/8", "car/10", "car/2")


def _rank(scores: Dict[str, float], q: str) -> int:
    order = sorted(scores, key=lambda s: (-scores[s], s))
    return order.index(q) + 1 if q in order else len(order) + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=os.path.join(ROOT, "Topology", "m45_read_cells.jsonl"))
    a = ap.parse_args()
    from Topology import m44_read as R
    views = R.stored_views(4)
    rows: List[Dict[str, Any]] = [json.loads(line) for line in open(a.cells)]
    by: Dict[Any, float] = {(r["arm"], r["q"], r["s"], r["sv"]): float(r["score"]) for r in rows}
    pool = R.pool_keys()
    qs = [q for q in QUERIES if any(k[1] == q for k in by)]
    print("queries with rows: %d %s" % (len(qs), qs))
    classes = sorted({q.split("/")[0] for q in qs})
    print("classes covered: %d %s" % (len(classes), classes))
    out: Dict[str, Any] = {}
    for k in (1, 2, 4):
        use = views[:k]
        print("\nk = %d  views %s" % (k, use))
        for arm in sorted({r["arm"] for r in rows}):
            per_q: Dict[str, Dict[str, float]] = {}
            for q in qs:
                keep = {}
                for s in {k2[2] for k2 in by if k2[1] == q}:
                    vals = [by[(arm, q, s, v)] for v in use if (arm, q, s, v) in by]
                    if vals:
                        keep[s] = max(vals)
                if q in keep:
                    per_q[q] = keep
            if not per_q:
                continue
            ranks = {q: _rank(v, q) for q, v in per_q.items()}
            aucs = {}
            for q, v in per_q.items():
                others = [x for s2, x in v.items() if s2 != q]
                if others:
                    aucs[q] = sum(1.0 if v[q] > x else (0.5 if v[q] == x else 0.0)
                                  for x in others) / len(others)
            top1 = sum(1 for r in ranks.values() if r == 1) / len(ranks)
            mrr = sum(1.0 / r for r in ranks.values()) / len(ranks)
            auc = sum(aucs.values()) / len(aucs) if aucs else float("nan")
            per_class = {}
            for c in classes:
                rs = [ranks[q] for q in ranks if q.split("/")[0] == c]
                if rs:
                    per_class[c] = {"n": len(rs), "top1": sum(1 for r in rs if r == 1) / len(rs),
                                    "mrr": sum(1.0 / r for r in rs) / len(rs)}
            print("  %-2s n=%2d top1 %.2f  MRR %.3f  AUC %.3f   per class %s"
                  % (arm, len(ranks), top1, mrr, auc,
                     {c: (round(v["top1"], 2), v["n"]) for c, v in per_class.items()}))
            out["k%d:%s" % (k, arm)] = {"n": len(ranks), "top1": top1, "mrr": mrr, "auc": auc,
                                        "per_class": per_class}
    json.dump(out, open(os.path.join(ROOT, "Topology", "dense_audit", "a5_galleries.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
