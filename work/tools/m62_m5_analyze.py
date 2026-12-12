"""M62 / M5 analysis -- the CONFIRMATION read's report.

Inputs:
  Topology/m62_m5_confirm.json  -- 768 CONFIRM pairs, final config, stratified plan

Reports (per the M5 spec):
  * per-(query, bin) top-1 and AUC
  * the four channel AUCs (node_query, node_stored, edge, place)
  * the colour baseline (place channel) as a standalone AUC
  * the door-miss cap: recall at shortlist sizes S = 8, 12, 16, 32 (how often the true candidate
    is within the top-S by score)
  * object-clustered CIs on the key deltas

All metrics use the shared m62_metrics module (group by (query, bin), top-1 on the rankable
denominator, object-clustered CI).
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))


def main() -> int:
    import m62_metrics as M
    data = json.load(open(str(ROOT / "Topology" / "m62_m5_confirm.json")))
    rows = []
    for r in data["rows"]:
        arm = r.get("baseline") or {}
        if "error" in arm or "rejected" in arm:
            continue
        sc = arm.get("score_off")
        if sc is None:
            continue
        rows.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                     "is_truth": r["is_truth"], "score": float(sc),
                     "place": arm.get("place"), "n_mapped": arm.get("n_mapped"),
                     "node_query": arm.get("node_query"), "node_stored": arm.get("node_stored"),
                     "edge": arm.get("edge")})
    print("M5 analysis: %d rows, clique K=%s" % (len(rows), data.get("clique_k")), flush=True)

    # ---- overall + per-bin ----
    agg = M.aggregate(rows, "score", 8)
    pb = agg["per_bin"]
    print("\n== OVERALL ==  AUC %.4f  top-1 %d/%d=%.4f" %
          (agg["auc_mean"], agg["top1_rankable"], agg["n_rankable"], agg["top1_rankable_rate"]))
    for b in ("N", "M", "F"):
        print("  bin %s: AUC %.4f  top-1 %d/%d" %
              (b, pb[b]["auc"], pb[b]["top1_rankable"], pb[b]["n_rankable"]))

    # ---- per-(query, bin) top-1 table (head) ----
    print("\n== per-(query,bin) top-1 (first 12) ==")
    g = M.groups(rows, 8)
    per = []
    for k, v in sorted(g.items()):
        t = M.top1(v, "score")
        per.append((k[0], k[1], t[0], t[1]))
    for q, b, t1, n in per[:12]:
        print("  %-9s %-2s  top1 %d/%d" % (q, b, t1, n))
    print("  ... (%d groups total)" % len(per))

    # ---- the four channel AUCs ----
    print("\n== CHANNEL AUCs ==")
    for ch in ("node_query", "node_stored", "edge", "place"):
        a = M.channel_auc(rows, ch, 8)
        print("  %-12s AUC %s" % (ch, ("%.4f" % a) if a is not None else "n/a"))

    # ---- the colour (place) baseline as a standalone AUC ----
    print("\n== COLOUR BASELINE (place channel, standalone) ==")
    pa = M.channel_auc(rows, "place", 8)
    print("  place AUC %s" % (("%.4f" % pa) if pa is not None else "n/a"))

    # ---- door-miss cap: recall at S = 8, 12, 16, 32 (overall + per-class) ----
    #: [D7] also record absent_truth: query-bins whose truth is NOT in the gallery at all.
    print("\n== DOOR-MISS CAP (recall at shortlist size S) ==")
    import collections, statistics
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[(r["query"], r["bin"])].append(r)
    #: absent_truth: query-bins with NO truth candidate in the gallery
    n_qb = len(by_group)
    n_with_truth = sum(1 for v in by_group.values() if any(r["is_truth"] for r in v))
    absent_truth = n_qb - n_with_truth
    print("  query-bins: %d total, %d with truth in gallery, %d absent_truth" %
          (n_qb, n_with_truth, absent_truth))
    door_recall = {}
    door_recall_per_class = {}
    for S in (8, 12, 16, 32):
        hit = 0; tot = 0
        per_cls = collections.defaultdict(lambda: [0, 0])  # class -> [hit, tot]
        for k, v in by_group.items():
            truths = [r for r in v if r["is_truth"]]
            if not truths:
                continue
            v_sorted = sorted(v, key=lambda r: -r["score"])
            top = v_sorted[:S]
            top_ids = {r["cand"] for r in top}
            cls = k[0].split("/")[0]
            for tr in truths:
                tot += 1
                per_cls[cls][1] += 1
                if tr["cand"] in top_ids:
                    hit += 1
                    per_cls[cls][0] += 1
        door_recall[S] = {"hit": hit, "tot": tot, "rate": (hit / tot) if tot else None}
        door_recall_per_class[S] = {
            c: {"hit": v[0], "tot": v[1], "rate": (v[0] / v[1]) if v[1] else None}
            for c, v in sorted(per_cls.items())}
        print("  S=%-2d  recall %d/%d = %.4f" % (S, hit, tot, (hit / tot) if tot else float("nan")))

    # ---- object-clustered CI on the overall AUC ----
    #: [D8] bootstrap over OBJECTS: one AUC per query-object, resample the object set.
    #: [M63-B B2 FIX] cluster by the FULL object id (k[0] = "apple/1"), NOT the class
    #: (k[0].split("/")[0] -> "apple"). 16 DEV / 32 CONFIRM objects, not 8 classes.
    print("\n== object-clustered CI ==")
    auc_by_obj = collections.defaultdict(list)
    for k, v in g.items():
        a = M._wauc(v, "score")
        if a is not None:
            auc_by_obj[k[0]].append(a)
    ci_obj = None
    if auc_by_obj:
        obj_means = {c: statistics.mean(v) for c, v in auc_by_obj.items()}
        import random
        rng = random.Random(1234)
        objs = list(obj_means)
        vals = []
        for _ in range(20000):
            s = rng.choices(objs, k=len(objs))
            vals.append(statistics.mean(obj_means[o] for o in s))
        vals.sort()
        ci_obj = {"mean": statistics.mean(obj_means.values()),
                  "lo": vals[int(0.025 * len(vals))],
                  "hi": vals[int(0.975 * len(vals))],
                  "n_objects": len(objs)}
        print("  per-object mean AUC: mean %.4f  CI [%.4f, %.4f]  over %d objects" %
              (ci_obj["mean"], ci_obj["lo"], ci_obj["hi"], ci_obj["n_objects"]))

    out = {"overall": agg, "channel_aucs": {ch: M.channel_auc(rows, ch, 8)
              for ch in ("node_query", "node_stored", "edge", "place")},
           "place_auc": pa, "clique_k": data.get("clique_k"), "n_rows": len(rows),
           #: [D7] door recall persisted (was printed only), per S overall + per-class
           "absent_truth": absent_truth,
           "n_query_bins": n_qb, "n_with_truth": n_with_truth,
           "door_recall": door_recall,
           "door_recall_per_class": door_recall_per_class,
           #: [D8] object-clustered CI on the overall AUC, persisted
           "object_clustered_ci": ci_obj}
    json.dump(out, open(str(ROOT / "Topology" / "m62_m5_analysis.json"), "w"), indent=1)
    print("\nwrote Topology/m62_m5_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
