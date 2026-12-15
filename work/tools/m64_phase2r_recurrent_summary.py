"""Summarize the paired, resumable 1-vs-4-step DEV probe once both arms finish."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONE = ROOT / "Topology" / "m64_phase2r_recurrent_probe_one.json"
FOUR = ROOT / "Topology" / "m64_phase2r_recurrent_probe_four.json"
OUT = ROOT / "Topology" / "m64_phase2r_recurrent_probe_summary.json"


def _auc(rows):
    pos = [float(r["score"]) for r in rows if r["is_truth"]]
    neg = [float(r["score"]) for r in rows if not r["is_truth"]]
    if not pos or not neg:
        return None
    return sum(1.0 if x > y else 0.5 if x == y else 0.0
               for x in pos for y in neg) / (len(pos) * len(neg))


def _top1(rows):
    if not rows:
        return False
    best = sorted(rows, key=lambda r: (-float(r["score"]), str(r["cand"]), str(r["bin"])))
    return bool(best[0]["is_truth"])


def _arm(data):
    rows = [r for r in data["rows"] if "error" not in r and r.get("score") is not None]
    by_q = defaultdict(list)
    by_qb = defaultdict(list)
    by_bin = defaultdict(list)
    for r in rows:
        by_q[r["query"]].append(r)
        by_qb[(r["query"], r["bin"])].append(r)
        by_bin[r["bin"]].append(r)
    aucs = [v for v in (_auc(rs) for rs in by_q.values()) if v is not None]
    per_bin = {}
    for b in ("N", "M", "F"):
        qgroups = [rs for (q, bb), rs in by_qb.items() if bb == b]
        ba = [v for v in (_auc(rs) for rs in qgroups) if v is not None]
        per_bin[b] = {"n_pairs": len(by_bin[b]), "n_query_bins": len(qgroups),
                      "within_query_auc": statistics.mean(ba) if ba else None,
                      "top1": (sum(_top1(rs) for rs in qgroups) / len(qgroups)
                               if qgroups else None)}
    times = [float(r["total_s"]) for r in rows]
    graph_times = [float(r["graph_or_cache_s"]) for r in rows]
    align_times = [float(r["alignment_s"]) for r in rows]
    return {"n_pairs": len(rows), "n_queries": len(by_q),
            "within_query_auc": statistics.mean(aucs) if aucs else None,
            "top1": sum(_top1(rs) for rs in by_q.values()) / len(by_q) if by_q else None,
            "per_bin": per_bin,
            "latency_s": {"pair_mean": statistics.mean(times),
                          "pair_median": statistics.median(times),
                          "graph_or_cache_mean": statistics.mean(graph_times),
                          "alignment_mean": statistics.mean(align_times),
                          "pair_total": sum(times)}}


def main():
    one, four = json.loads(ONE.read_text()), json.loads(FOUR.read_text())
    for name, d in (("one", one), ("four", four)):
        if len(d.get("rows", [])) != 64 or d.get("completed_pairs") != 64:
            raise RuntimeError("%s-step arm is incomplete" % name)
        if any("error" in r for r in d["rows"]):
            raise RuntimeError("%s-step arm contains failed rows" % name)
    keys_one = {(r["query"], r["cand"], r["bin"], r["is_truth"]) for r in one["rows"]}
    keys_four = {(r["query"], r["cand"], r["bin"], r["is_truth"]) for r in four["rows"]}
    if keys_one != keys_four:
        raise RuntimeError("1-step and 4-step arms are not paired on identical DEV examples")
    a, b = _arm(one), _arm(four)
    out = {"schema": "m64-phase2r-recurrent-probe-summary-v1",
           "protocol": {"n_pairs_per_arm": 64, "n_dev_objects": 16,
                        "bins": ["N", "M", "F"],
                        "pair_selection": "two bins per DEV query; one identity positive and one fixed shortlist impostor per query-bin",
                        "recipe": "FE.apply_recipe() applied in both arms",
                        "phase2r": one["phase2r"],
                        "confirm_used": False, "calibration_fit_on_dev": False},
           "one_step": a, "four_step": b,
           "delta_four_minus_one": {"within_query_auc": b["within_query_auc"] - a["within_query_auc"],
                                    "top1": b["top1"] - a["top1"]},
           "runtime_ratio_four_over_one": b["latency_s"]["pair_mean"] / a["latency_s"]["pair_mean"],
           "decision_rule": "Gate four-step default if AUC gain <= +0.005 and runtime ratio is material; do not inspect CONFIRM for this choice."}
    tmp = OUT.with_suffix(OUT.suffix + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(OUT)
    print(json.dumps({"one_step_auc": a["within_query_auc"], "four_step_auc": b["within_query_auc"],
                      "delta_auc": out["delta_four_minus_one"]["within_query_auc"],
                      "one_step_top1": a["top1"], "four_step_top1": b["top1"],
                      "runtime_ratio_4_over_1": out["runtime_ratio_four_over_one"]}, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
