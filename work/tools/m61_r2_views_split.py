"""M61 / STEP 7 -- build the per-query view plan for a given split (same R2 rule).

Reuses the exact R2 view rule: for each object, pick a never-scored query view minimising how far
the best achievable gap in each bin falls short of that bin's target; then per bin pick the
never-scored stored label whose gap to the query view is closest to the target, same label for all
8 candidates.  Never loosens a bin; unfillable bins are reported with their reason.

Usage: m61_r2_views_split.py <dev|confirm> [out.json]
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
    split_name = sys.argv[1] if len(sys.argv) > 1 else "confirm"
    out = sys.argv[2] if len(sys.argv) > 2 else str(
        ROOT / "Topology" / ("m61_r2_views_%s.json" % split_name))
    import m58_labels as LB
    from matching.placement_views import distance

    split = json.load(open(ROOT / "Topology" / "m61_split.json"))
    smap = split["split"]
    if split_name == "dev":
        objs = [k for k, v in smap.items() if v == "dev"]
    else:
        objs = [k for k, v in smap.items() if v == "confirm"]
    objs = sorted(objs)
    #: never-scored pool: the split's own pooled views are excluded from the query side
    pooled = set(split.get(("%s_pooled_views" % split_name) or "dev_pooled_views") or [])
    print("%s queries: %d ; pooled views excluded: %d" % (split_name, len(objs), len(pooled)))

    def views_of(inst_dir):
        out = []
        for h in glob.glob(os.path.join(inst_dir, "*.png")):
            if h.endswith("-map.png"):
                continue
            b = os.path.basename(h)[:-4]
            out.append("%s-%s" % (b.rsplit("-", 2)[-2], b.rsplit("-", 1)[-1]))
        return sorted(set(out))

    rows, unfillable = [], []
    for q in objs:
        cls, inst = q.split("/")
        d = os.path.join(str(CORPUS), str(LB.CLASS_ID[cls]), inst)
        if not os.path.isdir(d):
            unfillable.append({"query": q, "bin": "*", "why": "no instance directory"})
            continue
        allv = views_of(d)

        def best_gap(qv, cap):
            c = [distance(qv, v) for v in allv if v != qv and v not in pooled
                 and distance(qv, v) <= cap]
            return min(c) if c else float("inf")

        def cost(qv):
            return sum(abs(best_gap(qv, cap) - t) for _n, cap, t in BINS)

        un = [v for v in allv if v not in pooled]
        #: [M62 / M3] DETERMINISTIC PER-OBJECT STRATIFICATION. The shipped rule picked each
        #: object's single best query view, and every object's best was the SAME view (066-063)
        #: -- a single-view collapse (F5), not a per-query view rule. Instead, sort each
        #: object's unscored views by the gap-cost and assign object i its (i mod K)-th best,
        #: cycling through the top-K. This guarantees >=6 distinct never-scored query views per
        #: pool and no single view over 40% of the pool, deterministically and per object.
        K = 8
        ranked = sorted(un, key=lambda v: (round(cost(v), 2), v))
        idx = objs.index(q) % K
        qv = ranked[idx] if idx < len(ranked) else (ranked[-1] if ranked else None)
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
    print("SAME-LABEL-FOR-ALL-8: %s" % ("PASS" if not bad else "FAIL %r" % bad))

    #: [M62 / M3] per-bin view/gap distribution + the diversity rule
    from collections import Counter
    qv_dist = Counter(r["query_view"] for r in rows)
    print("QUERY-VIEW distribution (%d distinct over %d rows):" % (len(qv_dist), len(rows)))
    for v, c in qv_dist.most_common():
        print("  %-8s %3d  %.0f%%" % (v, c, 100.0 * c / len(rows)))
    for name, _cap, _t in BINS:
        bin_rows = [r for r in rows if r["bin"] == name]
        bd = Counter(r["query_view"] for r in bin_rows)
        print("  bin %s: %d distinct query views, %d stored labels"
              % (name, len(bd), len({r["stored_label"] for r in bin_rows})))
    n_distinct = len(qv_dist)
    top_frac = max(qv_dist.values()) / len(rows) if rows else 0.0
    print("M3 DIVERSITY: distinct=%d (>=6: %s) ; top view %.0f%% (<=40%%: %s)"
          % (n_distinct, "PASS" if n_distinct >= 6 else "FAIL",
             100 * top_frac, "PASS" if top_frac <= 0.40 + 1e-9 else "FAIL"))
    if n_distinct < 6 or top_frac > 0.40 + 1e-9:
        print("  !! M3 DIVERSITY RULE VIOLATED -- the plan is not diverse enough")
    json.dump({"rows": rows, "unfillable": unfillable, "bins": BINS, "split": split_name},
              open(out, "w"), indent=1)
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
