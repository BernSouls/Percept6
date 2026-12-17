"""Fast, leakage-safe analytical raw-evidence cohort probe on frozen Stage 5 DEV rows.

This is a control-flow diagnostic, NOT a live Stage 6 run. It reads only S5 DEV/MV artifacts;
no res16, conf16, or CONFIRM scores are opened. MV cohort weights are formed once per query
object after each candidate's best of four stored views is selected.
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

from matching import channel_fusion as CF

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
PRIORS = {c: 1.0 for c in CHANNELS}
GATE, FLOOR = 0.10, 0.05


def _record(fused):
    return {
        "utilities": dict(fused.get("utilities", {})),
        "raw_utilities": {c: CF.positive_evidence(
            fused.get("scores", {}).get(c, 0.0), fused.get("nulls", {}).get(c, 0.0))
            for c in CHANNELS},
        "reliabilities": dict(fused.get("reliabilities", {})),
        "contradiction_factor": fused.get("contradiction_factor", 1.0),
        "binding_factor": fused.get("binding_factor", 1.0),
    }


def _metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["query"], row.get("bin", "MV"))].append(row)
    aucs, top1 = [], []
    for group in groups.values():
        pos = [r["score"] for r in group if r["is_truth"]]
        neg = [r["score"] for r in group if not r["is_truth"]]
        if pos and neg:
            aucs.append(sum((x > y) + 0.5 * (x == y) for x in pos for y in neg)
                        / (len(pos) * len(neg)))
            top1.append(max(pos) > max(neg))
    return {"auc": sum(aucs) / len(aucs), "top1": sum(top1) / len(top1),
            "n_groups": len(aucs)}


def run():
    dev = json.loads((ROOT / "Topology/m65_s5_dev.json").read_text())["rows"]
    mv = json.loads((ROOT / "Topology/m65_s5_multiview_dev.json").read_text())["rows"]
    dev_out, spread_dev = [], []
    ordered = sorted(dev, key=lambda r: (r["query"], r["bin"]))
    for _, it in itertools.groupby(ordered, key=lambda r: (r["query"], r["bin"])):
        rows = list(it)
        gallery = [_record(r["seg"]["fused"]) for r in rows]
        cohort = CF.cohort_score(gallery, PRIORS, signal_gate=GATE,
                                 shrink_floor=FLOOR, raw_evidence=True)
        spread_dev.append(cohort["spread"])
        dev_out.extend({**r, "score": score["score"]}
                       for r, score in zip(rows, cohort["scores"]))

    mv_out, spread_mv = [], []
    ordered_mv = sorted(mv, key=lambda r: r["query"])
    for _, it in itertools.groupby(ordered_mv, key=lambda r: r["query"]):
        rows = list(it)
        chosen = [max(r["views"], key=lambda v: v["seg"]["fused"]["score"])
                  for r in rows]
        cohort = CF.cohort_score([_record(v["seg"]["fused"]) for v in chosen], PRIORS,
                                 signal_gate=GATE, shrink_floor=FLOOR, raw_evidence=True)
        spread_mv.append(cohort["spread"])
        mv_out.extend({"query": r["query"], "cand": r["cand"],
                       "is_truth": r["is_truth"], "score": s["score"]}
                      for r, s in zip(rows, cohort["scores"]))

    dev_base = [{**r, "score": r["seg"]["fused"]["score"]} for r in dev]
    mv_base = []
    for r in mv:
        best = max(r["views"], key=lambda v: v["seg"]["fused"]["score"])
        mv_base.append({"query": r["query"], "cand": r["cand"],
                        "is_truth": r["is_truth"], "score": best["seg"]["fused"]["score"]})
    all_spread = spread_dev + spread_mv
    return {
        "schema": "m66-s6-cohort-raw-probe-v1",
        "source": "Stage 5 stored DEV/MV rows; analytical re-fusion only (not live recompute)",
        "gate": GATE, "floor": FLOOR,
        "dev": {"base": _metrics(dev_base), "raw_cohort": _metrics(dev_out)},
        "mv_best4": {"base": _metrics(mv_base), "raw_cohort": _metrics(mv_out)},
        "surface_spread": {
            "dev_mean": sum(x.get("SURFACE", 0.0) for x in spread_dev) / len(spread_dev),
            "mv_mean": sum(x.get("SURFACE", 0.0) for x in spread_mv) / len(spread_mv),
            "dev_nonzero": sum(x.get("SURFACE", 0.0) > 0 for x in spread_dev),
            "mv_nonzero": sum(x.get("SURFACE", 0.0) > 0 for x in spread_mv),
            "dev_cohorts": len(spread_dev), "mv_object_cohorts": len(spread_mv),
        },
        "rows": {"dev": len(dev), "mv": len(mv)},
        "leakage": "No CONFIRM, res16, or conf16 data read; Stage 5 DEV/MV artifacts only.",
        "interpretation": "This fast calculation validates the raw-evidence spread path, but is "
                          "not a substitute for live Stage 6 DEV/MV recomputation.",
    }


if __name__ == "__main__":
    result = run()
    out = ROOT / "Topology/m66_s6_cohort_raw_probe.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))
