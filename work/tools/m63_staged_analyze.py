"""M63-B / STAGE D -- ANALYSIS of the 384-pair DEV read (D1 + D2).

Inputs: Topology/m63_staged_dev.json -- 384 DEV pairs, each with:
  baseline   (new, fixed kernel, clique K=0, charge=off)
  clique_k6  (new, fixed kernel, clique K=6, charge=off)
  old_baseline / old_clique_k6 (old M4 rows, same query/cand/bin, old kernel)

D1: fixed baseline vs old M4 (paired AUC delta + object-clustered CI);
    clique K=6 as an accuracy arm (AUC delta vs baseline) AND a speed arm
    (t_baseline / t_clique speedup), both with object-clustered CIs.

D2: per-(query,bin) top-1 on BOTH denominators (rankable + all), within-query AUC,
    pooled AUC labelled cross-query, the four channel AUCs, place per-slot mass,
    object-clustered CIs, mapped-count baseline.

Every number states field, denominator, mass version. Uses the shared m62_metrics module.
"""
from __future__ import annotations
import json
import sys
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))


def _rows_for_arm(data, arm_key, old_key=None):
    """Flatten rows for one arm (new), carrying the old arm's score when old_key given."""
    out = []
    for r in data["rows"]:
        arm = r.get(arm_key) or {}
        if "error" in arm or "rejected" in arm:
            continue
        sc = arm.get("score_off")
        if sc is None:
            sc = arm.get("score")
        if sc is None:
            continue
        rec = {"query": r["query"], "bin": r["bin"], "cand": r["cand"],
               "is_truth": r["is_truth"], "score": float(sc),
               "place": arm.get("place"), "n_mapped": arm.get("n_mapped"),
               "node_query": arm.get("node_query"), "node_stored": arm.get("node_stored"),
               "edge": arm.get("edge")}
        if old_key:
            old = r.get(old_key) or {}
            if "error" not in old and old.get("score_off") is not None:
                rec["old_score"] = float(old["score_off"])
        out.append(rec)
    return out


def _paired_auc_by_obj(rows, key_a, key_b):
    """Per-(query,bin) AUC for two keys on the same rows, then object-clustered CI on (b-a).

    Clusters by OBJECT (query's class), resamples the object set (20000), one AUC per
    (query,bin) observation. Returns obs/lo/hi of mean(b - a)."""
    import m62_metrics as M
    import random
    by_qb = defaultdict(list)
    for r in rows:
        by_qb[(r["query"], r["bin"])].append(r)
    a_qb = {}
    b_qb = {}
    for k, pairs in by_qb.items():
        a = M._wauc(pairs, key_a)
        b = M._wauc(pairs, key_b)
        if a is not None and b is not None:
            a_qb[k] = a
            b_qb[k] = b
    if not a_qb:
        return {"obs": None, "lo": None, "hi": None, "n_qb": 0}
    # group (query,bin) observations by FULL object id (not class)
    #: [M63-B B2 FIX] cluster by full object id k[0]="apple/1", not class "apple".
    byobj = defaultdict(list)
    for k in a_qb:
        byobj[k[0]].append(k)
    obs = sum(sum(b_qb[k] - a_qb[k] for k in o) / len(o) for o in byobj.values()) / len(byobj)
    rng = random.Random(1234)
    olist = list(byobj)
    vals = []
    for _ in range(20000):
        s = rng.choices(olist, k=len(olist))
        vals.append(sum(sum(b_qb[k] - a_qb[k] for k in byobj[o]) / len(byobj[o]) for o in s) / len(s))
    vals.sort()
    return {"obs": obs, "lo": vals[int(0.025 * len(vals))], "hi": vals[int(0.975 * len(vals))],
            "n_qb": len(a_qb), "n_objects": len(byobj)}


def main() -> int:
    import m62_metrics as M
    data = json.load(open(str(ROOT / "Topology" / "m63_staged_dev.json")))

    # ---- D1: baseline (new) vs old M4 baseline (paired) ----
    rows_base = _rows_for_arm(data, "baseline", old_key="old_baseline")
    rows_base_old = [r for r in rows_base if "old_score" in r]
    print("D1a: fixed baseline vs old M4 baseline (paired, %d rows)" % len(rows_base_old), flush=True)
    d1a = _paired_auc_by_obj(rows_base_old, "score", "old_score")
    print("  paired AUC delta (new - old): obs=%.4f  CI=[%.4f, %.4f]  n_qb=%d"
          % (d1a["obs"], d1a["lo"], d1a["hi"], d1a["n_qb"]), flush=True)

    # ---- D1: clique K=6 vs baseline (accuracy + speed), both new ----
    rows_clq = _rows_for_arm(data, "clique_k6", old_key="old_clique_k6")
    # paired new baseline vs new clique on the same (query,cand,bin)
    rows_paired = []
    for r in data["rows"]:
        b = r.get("baseline") or {}
        c = r.get("clique_k6") or {}
        if "error" in b or "error" in c:
            continue
        sb = b.get("score_off") if b.get("score_off") is not None else b.get("score")
        sc = c.get("score_off") if c.get("score_off") is not None else c.get("score")
        if sb is None or sc is None:
            continue
        rows_paired.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                            "is_truth": r["is_truth"], "score": float(sb),
                            "clique_score": float(sc), "t_baseline_s": r.get("t_baseline_s"),
                            "t_clique_s": r.get("t_clique_s")})
    print("\nD1b: clique K=6 vs baseline (new, %d pairs)" % len(rows_paired), flush=True)
    d1b_acc = _paired_auc_by_obj(rows_paired, "score", "clique_score")
    print("  accuracy: AUC delta (clique - baseline): obs=%.4f  CI=[%.4f, %.4f]  n_qb=%d"
          % (d1b_acc["obs"], d1b_acc["lo"], d1b_acc["hi"], d1b_acc["n_qb"]), flush=True)
    # speed: object-clustered CI on mean(speedup) where speedup = t_baseline/t_clique
    #: [M63-B B2 FIX] cluster by FULL object id (query), not class.
    #: [M64-A / A1] OUTLIER GUARD: flag any pair whose time exceeds 10x the median.
    #: The horse/2-vs-car/3 bin-M pair took 34507 s (644x median) and inflated the baseline
    #: mean to 145.6 s; the robust median baseline is 53.5 s. Report the outlier AND robust
    #: numbers (median per-pair ratio, ratio of medians with object-clustered CI).
    all_tb = [r["t_baseline_s"] for r in rows_paired if r.get("t_baseline_s") is not None]
    all_tc = [r["t_clique_s"] for r in rows_paired if r.get("t_clique_s") is not None]
    med_tb = statistics.median(all_tb) if all_tb else float("nan")
    med_tc = statistics.median(all_tc) if all_tc else float("nan")
    outliers = []
    for r in rows_paired:
        tb = r.get("t_baseline_s"); tc = r.get("t_clique_s")
        if tb is not None and tb > 10 * med_tb:
            outliers.append({"query": r["query"], "cand": r["cand"], "bin": r["bin"],
                             "t_baseline_s": tb, "ratio_to_median": tb / med_tb})
        if tc is not None and tc > 10 * med_tc:
            outliers.append({"query": r["query"], "cand": r["cand"], "bin": r["bin"],
                             "t_clique_s": tc, "ratio_to_median": tc / med_tc})
    if outliers:
        print("  OUTLIER GUARD: %d pair(s) > 10x median time:" % len(outliers), flush=True)
        for o in outliers:
            print("    %s vs %s bin %s  %s=%.0f s (%.1fx median)"
                  % (o["query"], o["cand"], o["bin"],
                     "t_baseline" if "t_baseline_s" in o else "t_clique",
                     o.get("t_baseline_s") or o.get("t_clique_s"),
                     o["ratio_to_median"]), flush=True)
    print("  baseline times: mean=%.1f median=%.1f min=%.1f max=%.1f"
          % (statistics.mean(all_tb), med_tb, min(all_tb), max(all_tb)), flush=True)
    print("  clique   times: mean=%.1f median=%.1f min=%.1f max=%.1f"
          % (statistics.mean(all_tc), med_tc, min(all_tc), max(all_tc)), flush=True)
    # robust: median per-pair ratio
    ratios = [r["t_baseline_s"] / r["t_clique_s"] for r in rows_paired
              if r.get("t_baseline_s") and r.get("t_clique_s") and r["t_clique_s"] > 0]
    median_ratio = statistics.median(ratios)
    print("  median per-pair ratio (baseline/clique): %.4f  (n=%d)" % (median_ratio, len(ratios)), flush=True)
    # ratio of medians
    ratio_of_medians = med_tb / med_tc if med_tc else float("nan")
    print("  ratio of medians (med_baseline/med_clique): %.4f" % ratio_of_medians, flush=True)
    # object-clustered CI on the median-based ratio (per-object median ratio)
    sp_by_obj = defaultdict(list)
    for r in rows_paired:
        if r.get("t_baseline_s") and r.get("t_clique_s") and r["t_clique_s"] > 0:
            sp_by_obj[r["query"]].append(r["t_baseline_s"] / r["t_clique_s"])
    sp_means = {o: statistics.mean(v) for o, v in sp_by_obj.items()}
    import random
    random.seed(1234)
    objs = list(sp_means)
    sp_vals = []
    for _ in range(20000):
        s = random.choices(objs, k=len(objs))
        sp_vals.append(statistics.mean(sp_means[o] for o in s))
    sp_vals.sort()
    speedup_obs = statistics.mean(sp_means.values())
    speedup_ci = (sp_vals[int(0.025 * len(sp_vals))], sp_vals[int(0.975 * len(sp_vals))])
    print("  speed (mean per-object speedup, object-clustered CI) = %.4f  CI=[%.4f, %.4f]  n_objects=%d"
          % (speedup_obs, speedup_ci[0], speedup_ci[1], len(objs)), flush=True)

    # ---- D2: the full read on the NEW baseline arm ----
    print("\n== D2: DEV read on new baseline (fixed kernel, charge=off) ==", flush=True)
    agg = M.aggregate(rows_base, "score")
    print("  AUC mean (within-query, avg over groups): %.4f  n_groups=%d"
          % (agg["auc_mean"], agg["n_groups"]), flush=True)
    print("  top-1 rankable: %d/%d = %.4f" % (agg["top1_rankable"], agg["n_rankable"],
          agg["top1_rankable_rate"] or 0), flush=True)
    # top-1 on the ALL denominator: ONE top-1 decision per query-bin (48), not per pair.
    # [M63-B FIX] The old code summed n_all=len(pairs)=8 per group -> 384 (the PAIR count).
    # The correct "all" denominator is the number of query-bins: each query-bin is one
    # top-1 decision; absent_truth query-bins count as misses. 384 is the pair count.
    all_top1 = 0; n_all = 0
    by_qb = defaultdict(list)
    for r in rows_base:
        by_qb[(r["query"], r["bin"])].append(r)
    for (q, b), pairs in by_qb.items():
        h, _, h_all, _ = M.top1(pairs, "score")
        all_top1 += h_all; n_all += 1
    print("  top-1 all-query-bins: %d/%d = %.4f  (denominator = query-bins, absent_truth counted as misses)"
          % (all_top1, n_all, all_top1 / n_all if n_all else 0), flush=True)
    # absent_truth
    n_with_truth = sum(1 for v in by_qb.values() if any(r["is_truth"] for r in v))
    print("  query-bins: %d total, %d with truth, %d absent_truth"
          % (len(by_qb), n_with_truth, len(by_qb) - n_with_truth), flush=True)

    # ---- channel AUCs (pooled, labelled cross-query) ----
    print("\n== CHANNEL AUCs (pooled over groups, cross-query) ==", flush=True)
    chan = {}
    for ch in ("node_query", "node_stored", "edge", "place"):
        a = M.channel_auc(rows_base, ch)
        chan[ch] = a
        print("  %-12s AUC %s" % (ch, ("%.4f" % a) if a is not None else "n/a"), flush=True)

    # ---- place per-slot mass ----
    print("\n== PLACE per-slot mass ==", flush=True)
    place_mass = []
    for (q, b), pairs in by_qb.items():
        vals = [r["place"] for r in pairs if r.get("place") is not None]
        if len(vals) == len(pairs) and vals:
            place_mass.append({"query": q, "bin": b, "place": vals})
    # mass = sum of place scores in the group (a mass version statement)
    mass_vals = [sum(m["place"]) for m in place_mass]
    print("  n_groups with place: %d  mean group place-mass %.4f  (mass=sum of place scores)"
          % (len(mass_vals), statistics.mean(mass_vals) if mass_vals else float("nan")), flush=True)

    # ---- mapped-count baseline ----
    print("\n== MAPPED-COUNT baseline ==", flush=True)
    mc_vals = []
    for (q, b), pairs in by_qb.items():
        mc = [r.get("n_mapped") for r in pairs]
        if all(m is not None for m in mc):
            mc_vals.append((q, b, mc))
    mc_mean = statistics.mean(sum(m[2]) / len(m[2]) for m in mc_vals) if mc_vals else float("nan")
    print("  mean n_mapped per candidate: %.2f  (n_groups=%d)" % (mc_mean, len(mc_vals)), flush=True)

    # ---- object-clustered CI on the baseline AUC (overall) ----
    #: [M63-B B2 FIX] cluster by FULL object id (q="apple/1"), not class "apple".
    print("\n== object-clustered CI on baseline AUC ==", flush=True)
    auc_by_obj = defaultdict(list)
    for (q, b), pairs in by_qb.items():
        a = M._wauc(pairs, "score")
        if a is not None:
            auc_by_obj[q].append(a)
    obj_means = {c: statistics.mean(v) for c, v in auc_by_obj.items()}
    rng = __import__("random").Random(1234)
    olist = list(obj_means); vals = []
    for _ in range(20000):
        s = rng.choices(olist, k=len(olist))
        vals.append(statistics.mean(obj_means[o] for o in s))
    vals.sort()
    auc_ci = {"mean": statistics.mean(obj_means.values()),
              "lo": vals[int(0.025 * len(vals))], "hi": vals[int(0.975 * len(vals))],
              "n_objects": len(olist)}
    print("  AUC mean %.4f  CI=[%.4f, %.4f]  n_objects=%d"
          % (auc_ci["mean"], auc_ci["lo"], auc_ci["hi"], auc_ci["n_objects"]), flush=True)

    artifact = {
        "stage": "D-analysis",
        "n_pairs": len(data["rows"]),
        "d1a_baseline_vs_old": {"obs": d1a["obs"], "lo": d1a["lo"], "hi": d1a["hi"], "n_qb": d1a["n_qb"]},
        "d1b_clique_accuracy": {"obs": d1b_acc["obs"], "lo": d1b_acc["lo"], "hi": d1b_acc["hi"], "n_qb": d1b_acc["n_qb"]},
        "d1b_clique_speed": {"obs": speedup_obs, "lo": speedup_ci[0], "hi": speedup_ci[1], "n_objects": len(objs)},
        "d1b_clique_speed_robust": {
            "outlier_guard": "any pair > 10x median time",
            "outliers": outliers,
            "baseline_times": {"mean": statistics.mean(all_tb), "median": med_tb,
                                "min": min(all_tb), "max": max(all_tb)},
            "clique_times": {"mean": statistics.mean(all_tc), "median": med_tc,
                              "min": min(all_tc), "max": max(all_tc)},
            "median_per_pair_ratio": median_ratio,
            "ratio_of_medians": ratio_of_medians,
        },
        "d2_baseline": {
            "auc_mean_within_query": agg["auc_mean"], "n_groups": agg["n_groups"],
            "top1_rankable": agg["top1_rankable"], "n_rankable": agg["n_rankable"],
            "top1_rankable_rate": agg["top1_rankable_rate"],
            "top1_all": all_top1, "n_all": n_all, "top1_all_rate": all_top1 / n_all if n_all else None,
            "n_query_bins": len(by_qb), "n_with_truth": n_with_truth, "absent_truth": len(by_qb) - n_with_truth,
        },
        "d2_channel_aucs": chan,
        "d2_place_mass": {"n_groups": len(mass_vals),
                          "mean_group_mass": statistics.mean(mass_vals) if mass_vals else None},
        "d2_mapped_count": {"mean_per_candidate": mc_mean, "n_groups": len(mc_vals)},
        "d2_object_clustered_ci": auc_ci,
        "denominators": {"rankable": "query-bins with truth in gallery",
                          "all": "all query-bins (absent_truth counted as misses)"},
    }
    out = ROOT / "Topology" / "m63_staged_analysis.json"
    out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print("\nArtifact written to", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
