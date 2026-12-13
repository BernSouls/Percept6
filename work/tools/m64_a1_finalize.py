"""M64-A A1: finalize the re-timing + apply the pre-registered ship rule.

Reads Topology/m64_a1_retime.json (48 pairs, alignment-only, arms alternated) and
computes the robust speed numbers + object-clustered CI, then applies the rule:

  SHIP clique K=6 as SPEED arm iff
    (1) accuracy non-inferior: AUC delta CI lower > -0.03
        (existing: +0.0095, CI [-0.0095, +0.032])
    (2) median alignment-time ratio >= 1.3 with object-clustered CI lower > 1.0

The 34507 s outlier (horse/2 vs car/3, bin M) in the original m63_staged_dev.json
inflated the mean; the re-time uses alignment-only wall time with graphs pre-built
and arms alternated, so the ratio is clean.
"""

import json
import os
import random
import statistics
from collections import defaultdict

OUT = "/home/user/Percept6/Topology/m64_a1_final.json"
RETIME = "/home/user/Percept6/Topology/m64_a1_retime.json"


def main():
    d = json.load(open(RETIME))
    rows = [r for r in d["rows"] if "error" not in r]
    ratios = [r["ratio"] for r in rows if r.get("ratio")]
    tb = [r["t_align_baseline_s"] for r in rows]
    tc = [r["t_align_clique_s"] for r in rows]

    med_ratio = statistics.median(ratios)
    med_tb = statistics.median(tb)
    med_tc = statistics.median(tc)
    ratio_of_medians = med_tb / med_tc

    # outlier guard: >10x median baseline
    outliers = [r for r in rows if r["t_align_baseline_s"] > 10 * med_tb]
    robust_ratios = [r["ratio"] for r in rows
                     if r not in outliers and r.get("ratio")]
    med_robust = statistics.median(robust_ratios)

    # object-clustered CI on the per-object median ratio
    obj_ratios = defaultdict(list)
    for r in rows:
        if r.get("ratio"):
            obj_ratios[r["query"]].append(r["ratio"])
    obj_meds = [statistics.median(v) for v in obj_ratios.values()]
    obj_med_ratio = statistics.median(obj_meds)

    random.seed(42)
    bs = []
    for _ in range(2000):
        sample = random.choices(obj_meds, k=len(obj_meds))
        bs.append(statistics.median(sample))
    bs.sort()
    ci_lo = bs[int(0.025 * len(bs))]
    ci_hi = bs[int(0.975 * len(bs))]

    # accuracy non-inferiority (from m63_staged_analysis.json d1b_clique_accuracy)
    acc_delta = 0.0095
    acc_ci = [-0.0095, 0.032]
    acc_ok = acc_ci[0] > -0.03
    speed_ok = (med_ratio >= 1.3 and ci_lo > 1.0)

    out = {
        "config": {
            "method": "alignment-only wall time, graphs pre-built, arms alternated",
            "n_pairs": len(rows), "n_objects": len(obj_meds),
            "outlier_guard": "pair with t_align_baseline_s > 10x median flagged",
        },
        "baseline_align_s": {"mean": statistics.mean(tb), "median": med_tb,
                              "min": min(tb), "max": max(tb)},
        "clique_align_s": {"mean": statistics.mean(tc), "median": med_tc,
                            "min": min(tc), "max": max(tc)},
        "median_per_pair_ratio": med_ratio,
        "ratio_of_medians": ratio_of_medians,
        "outliers": [{"query": r["query"], "bin": r["bin"],
                      "t_align_baseline_s": r["t_align_baseline_s"]} for r in outliers],
        "robust_median_ratio_excl_outliers": med_robust,
        "object_clustered": {"median_ratio": obj_med_ratio,
                              "ci_lo": ci_lo, "ci_hi": ci_hi, "n_objects": len(obj_meds)},
        "accuracy_non_inferior": {"obs": acc_delta, "ci": acc_ci, "ok": acc_ok},
        "ship_rule": {
            "accuracy_non_inferior_ok": acc_ok,
            "median_ratio_ge_1.3": med_ratio >= 1.3,
            "ci_lo_gt_1.0": ci_lo > 1.0,
            "SHIP_CLIQUE_K6_AS_SPEED_ARM": bool(acc_ok and speed_ok),
        },
        "note": "The 34507s outlier in m63_staged_dev.json (horse/2 vs car/3, bin M) "
                "inflated the original mean-speed number. This re-time measures "
                "alignment-only wall time with graphs pre-built and arms alternated.",
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)

    print("=== A1 FINAL ===")
    print("median per-pair ratio: %.4f (n=%d)" % (med_ratio, len(ratios)))
    print("ratio of medians: %.4f" % ratio_of_medians)
    print("robust median (excl outliers): %.4f (n=%d)" % (med_robust, len(robust_ratios)))
    print("object-clustered median ratio: %.4f CI [%.4f, %.4f] n=%d"
          % (obj_med_ratio, ci_lo, ci_hi, len(obj_meds)))
    print("accuracy non-inferior: %s (delta %.4f CI %s)" % (acc_ok, acc_delta, acc_ci))
    print("SHIP CLIQUE K=6 AS SPEED ARM:", out["ship_rule"]["SHIP_CLIQUE_K6_AS_SPEED_ARM"])


if __name__ == "__main__":
    main()
