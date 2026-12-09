"""M61 / STEP 7 -- build the CONFIRM-pool view assignment with the SAME per-query view rule as R2.

Identical rule to `m61_r2_views.py` (which produced the DEV plan), applied to the 32 CONFIRM objects
and excluding the CONFIRM pooled (already-scored) views.  No graph build.  Writes
`Topology/m61_r2_views_confirm.json` in the same shape as the DEV plan so the Stage A read can be
reused verbatim.
"""
from __future__ import annotations
import glob, json, os, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"
BINS = [("N", 30.0, 15.0), ("M", 45.0, 37.5), ("F", 65.0, 55.0)]


def main() -> int:
    import m58_labels as LB
    from matching.placement_views import distance

    def views_of(inst_dir):
        out = []
        for h in glob.glob(os.path.join(inst_dir, "*.png")):
            if h.endswith("-map.png"):
                continue
            b = os.path.basename(h)[:-4]
            az, el = b.rsplit("-", 2)[-2], b.rsplit("-", 1)[-1]
            out.append("%s-%s" % (az, el))
        return sorted(set(out))

    split = json.load(open(ROOT / "Topology" / "m61_split.json"))
    confirm = [k for k, v in split["split"].items() if v == "confirm"]
    pooled = set(split.get("confirm_pooled_views") or [])
    print("CONFIRM queries: %d ; pooled (already-scored) views excluded: %d"
          % (len(confirm), len(pooled)))

    rows, unfillable = [], []
    for q in confirm:
        obj = LB.object_of(q)
        cls, inst = obj.split("/")
        d = os.path.join(str(CORPUS), str(LB.CLASS_ID[cls]), inst)
        if not os.path.isdir(d):
            unfillable.append({"query": q, "bin": "*", "why": "no instance directory"})
            continue
        allv = views_of(d)

        def best_gap(qv, cap):
            cands = [distance(qv, v) for v in allv if v != qv and v not in pooled
                     and distance(qv, v) <= cap]
            return min(cands) if cands else float("inf")

        def cost(qv):
            return sum(abs(best_gap(qv, cap) - target) for _n, cap, target in BINS)

        un = [v for v in allv if v not in pooled]
        qv = min(un, key=lambda v: (round(cost(v), 2), v)) if un else None
        if qv is None:
            unfillable.append({"query": q, "bin": "*", "why": "every view already scored"})
            continue
        for name, cap, target in BINS:
            cands = [(distance(qv, v), v) for v in allv
                     if v != qv and v not in pooled and distance(qv, v) <= cap]
            if not cands:
                near = min((distance(qv, v), v) for v in allv if v != qv) if len(allv) > 1 else None
                unfillable.append({"query": q, "bin": name,
                                   "why": "no unscored label within %.0f deg of %s (closest %.1f)"
                                          % (cap, qv, near[0] if near else float("nan"))})
                continue
            cands.sort(key=lambda t: (abs(t[0] - target), t[1]))
            gap, label = cands[0]
            rows.append({"query": q, "bin": name, "query_view": qv,
                         "stored_label": label, "gap": round(gap, 1), "target": target,
                         "ceiling": cap})

    print("fillable: %d object-bins ; unfillable: %d" % (len(rows), len(unfillable)))
    for u in unfillable:
        print("  UNFILLABLE %-9s %-3s  %s" % (u["query"], u["bin"], u["why"]))
    per_q = defaultdict(set)
    for r in rows:
        per_q[(r["query"], r["bin"])].add(r["stored_label"])
    bad = {k: v for k, v in per_q.items() if len(v) != 1}
    print("SAME-LABEL-FOR-ALL-8 check: %s" % ("PASS" if not bad else "FAIL %r" % bad))
    print("gaps within ceiling: %s"
          % ("PASS" if all(r["gap"] <= r["ceiling"] + 1e-9 for r in rows) else "FAIL"))
    json.dump({"rows": rows, "unfillable": unfillable, "bins": BINS},
              open(ROOT / "Topology" / "m61_r2_views_confirm.json", "w"), indent=1)
    print("wrote Topology/m61_r2_views_confirm.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
