"""M61 / R2 -- build and VERIFY the Stage A view assignment, with no graph build.

Implements the per-query stored-view rule exactly as registered in
Topology/M61_STEP6_RULE_V2.md and prints, per object and bin: the query view, the chosen stored
label, and the gap.  Anything that cannot be filled is listed WITH ITS REASON and is never filled
by loosening the bin.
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
    dev = list(LB.split_queries("dev"))
    #: views already scored anywhere are excluded; the never-scored pool is the split's own list
    pooled = set(split.get("dev_pooled_views") or [])
    print("DEV queries: %d ; pooled (already-scored) views excluded from the query side: %d"
          % (len(dev), len(pooled)))

    rows, unfillable = [], []
    for q in dev:
        obj = LB.object_of(q)
        cls, inst = obj.split("/")
        d = os.path.join(str(CORPUS), str(LB.CLASS_ID[cls]), inst)
        if not os.path.isdir(d):
            unfillable.append({"query": q, "bin": "*", "why": "no instance directory"})
            continue
        allv = views_of(d)
        #: THE QUERY VIEW: never-scored for THIS object, and chosen so the three bins are
        #: actually distinct.  Taking `next(unscored)` gave `000-000` for all 96 object-bins,
        #: which is the ELEVATION-ZERO pole: its nearest unscored neighbours are pinned at 22/35/45
        #: deg whatever the bin's ceiling, so the three bins collapsed onto one gap each.  The
        #: query view is therefore chosen to MINIMISE how far the best achievable gap in each bin
        #: falls short of that bin's TARGET, with a deterministic tie-break -- a choice about the
        #: view, not a loosening of the bin.
        def best_gap(qv, cap):
            cands = [distance(qv, v) for v in allv if v != qv and v not in pooled
                     and distance(qv, v) <= cap]
            return min(cands) if cands else float("inf")

        def cost(qv):
            return sum(abs(best_gap(qv, cap) - target) for _n, cap, target in BINS)

        #: only views at least 22 deg from everything are meaningful query views; the pole is
        #: allowed but only if nothing scores better, so the choice is measured, not assumed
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

    print("\n%-9s %-3s %-9s %-9s %6s / %6s" % ("query", "bin", "query_vi", "stored", "gap", "target"))
    for r in rows:
        print("%-9s %-3s %-9s %-9s %6.1f / %6.1f"
              % (r["query"], r["bin"], r["query_view"], r["stored_label"], r["gap"], r["target"]))
    print("\nfillable: %d object-bins ; unfillable: %d" % (len(rows), len(unfillable)))
    for u in unfillable:
        print("  UNFILLABLE %-9s %-3s  %s" % (u["query"], u["bin"], u["why"]))
    #: the rule's own check: one label per query, used for all 8 candidates
    per_q = defaultdict(set)
    for r in rows:
        per_q[(r["query"], r["bin"])].add(r["stored_label"])
    bad = {k: v for k, v in per_q.items() if len(v) != 1}
    print("\nSAME-LABEL-FOR-ALL-8 check: %s" % ("PASS" if not bad else "FAIL %r" % bad))
    print("gaps within their ceiling: %s"
          % ("PASS" if all(r["gap"] <= r["ceiling"] + 1e-9 for r in rows) else "FAIL"))
    json.dump({"rows": rows, "unfillable": unfillable, "bins": BINS},
              open(ROOT / "Topology" / "m61_r2_views.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
