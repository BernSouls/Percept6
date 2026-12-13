"""M63-B / STAGE E -- CONFIRM re-measure (SECOND LOOK) analysis.

Reads Topology/m63_stagee_confirm.json (768 CONFIRM pairs on the FIXED kernel, paired with
the old M5 confirm rows) and reports the Stage E deliverables:

  * overall + per-bin AUC / top-1 (fixed kernel vs old M5)
  * paired AUC delta (new - old) with an object-clustered CI
  * the four channel AUCs (node_query, node_stored, edge, place)
  * A3 colour baseline: the place channel as a standalone AUC (door's own colour ranking)
  * door recall on BOTH denominators: rankable (truth in gallery) and all query-bins
  * object-clustered CIs (full object id, per the M63-B B2 fix)

All metrics use the shared m62_metrics module.
"""
from __future__ import annotations
import collections, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))


def main() -> int:
    import m62_metrics as M
    data = json.load(open(str(ROOT / "Topology" / "m63_stagee_confirm.json")))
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
    print("Stage E analysis: %d rows (fixed kernel CONFIRM re-measure)" % len(rows), flush=True)

    # ---- overall + per-bin ----
    agg = M.aggregate(rows, "score", 8)
    pb = agg["per_bin"]
    print("\n== OVERALL (fixed kernel) ==  AUC %.4f  top-1 rankable %d/%d=%.4f"
          % (agg["auc_mean"], agg["top1_rankable"], agg["n_rankable"], agg["top1_rankable_rate"]))
    for b in ("N", "M", "F"):
        print("  bin %s: AUC %.4f  top-1 %d/%d" % (b, pb[b]["auc"], pb[b]["top1_rankable"], pb[b]["n_rankable"]))

    # ---- channel AUCs + A3 colour baseline ----
    print("\n== CHANNEL AUCs (fixed kernel) ==")
    chans = {}
    for ch in ("node_query", "node_stored", "edge", "place"):
        a = M.channel_auc(rows, ch, 8)
        chans[ch] = a
        print("  %-12s AUC %s" % (ch, ("%.4f" % a) if a is not None else "n/a"))
    print("\n== A3 COLOUR BASELINE (place channel, standalone) ==  AUC %s"
          % (("%.4f" % chans["place"]) if chans["place"] is not None else "n/a"))

    # ---- door recall on BOTH denominators ----
    print("\n== DOOR RECALL (both denominators, fixed kernel) ==")
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[(r["query"], r["bin"])].append(r)
    n_qb = len(by_group)
    n_with_truth = sum(1 for v in by_group.values() if any(r["is_truth"] for r in v))
    absent_truth = n_qb - n_with_truth
    print("  query-bins: %d total, %d with truth in gallery, %d absent_truth"
          % (n_qb, n_with_truth, absent_truth))
    door_recall = {}
    door_recall_per_class = {}
    for S in (8, 12, 16, 32):
        hit = 0; tot = 0
        per_cls = collections.defaultdict(lambda: [0, 0])
        for k, v in by_group.items():
            truths = [r for r in v if r["is_truth"]]
            if not truths:
                continue
            v_sorted = sorted(v, key=lambda r: -r["score"])
            top_ids = {r["cand"] for r in v_sorted[:S]}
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
    # both-denominator door recall: rankable and all
    door_both = {"rankable_n_qb": n_with_truth, "all_n_qb": n_qb, "absent_truth": absent_truth}

    # ---- object-clustered CI on the overall AUC (full object id) ----
    print("\n== object-clustered CI (full object id, fixed kernel) ==")
    g = M.groups(rows, 8)
    auc_by_obj = collections.defaultdict(list)
    for k, v in g.items():
        a = M._wauc(v, "score")
        if a is not None:
            auc_by_obj[k[0]].append(a)
    ci_obj = None
    if auc_by_obj:
        import random, statistics
        obj_means = {c: statistics.mean(v) for c, v in auc_by_obj.items()}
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
        print("  per-object mean AUC: mean %.4f  CI [%.4f, %.4f]  over %d objects"
              % (ci_obj["mean"], ci_obj["lo"], ci_obj["hi"], ci_obj["n_objects"]))

    # ---- paired delta: fixed kernel vs old M5 (object-clustered) ----
    print("\n== PAIRED DELTA (fixed kernel - old M5), object-clustered ==")
    # old M5 rows
    old = {}
    for r in data["rows"]:
        if "old_baseline" in r and r["old_baseline"]:
            ob = r["old_baseline"]
            if "error" not in ob and ob.get("score_off") is not None:
                old[(r["query"], r["cand"], r["bin"])] = float(ob["score_off"])
    new_by_key = {(r["query"], r["cand"], r["bin"]): r["score"] for r in rows}
    # per-object paired AUC delta
    delta_by_obj = collections.defaultdict(list)
    for key, nsc in new_by_key.items():
        if key in old:
            delta_by_obj[key[0]].append((nsc, old[key]))
    paired_ci = None
    if delta_by_obj:
        import random as _rnd, statistics
        obj_deltas = {c: statistics.mean([d[0] - d[1] for d in v]) for c, v in delta_by_obj.items()}
        _rnd.seed(1234)
        vals = []
        obs = statistics.mean(obj_deltas.values())
        objs = list(obj_deltas)
        for _ in range(20000):
            s = _rnd.choices(objs, k=len(objs))
            vals.append(statistics.mean(obj_deltas[o] for o in s))
        vals.sort()
        paired_ci = {"mean": obs,
                     "lo": vals[int(0.025 * len(vals))],
                     "hi": vals[int(0.975 * len(vals))],
                     "n_objects": len(objs)}
        print("  paired AUC delta (new-old) per object: mean %+.4f  CI [%+.4f, %+.4f]  n=%d objects"
              % (paired_ci["mean"], paired_ci["lo"], paired_ci["hi"], paired_ci["n_objects"]))

    out = {"n_rows": len(rows),
           "overall": agg,
           "channel_aucs": chans,
           "place_auc_a3": chans["place"],
           "door_recall": door_recall,
           "door_recall_per_class": door_recall_per_class,
           "door_recall_both_denominators": door_both,
           "absent_truth": absent_truth,
           "n_query_bins": n_qb,
           "n_with_truth": n_with_truth,
           "object_clustered_ci": ci_obj,
           "paired_delta_vs_old_m5": paired_ci}
    json.dump(out, open(str(ROOT / "Topology" / "m63_stagee_analysis.json"), "w"), indent=1)
    print("\nwrote Topology/m63_stagee_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
