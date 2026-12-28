"""[Build Z9] scoreboard assembler against CORRECTED Part 1 masks.

Reads per-stage fig-direct eval JSONs (/tmp/z9_traces/iou_<stage>_
<tag>.json, produced by eval_figure_iou.py --fig-iou on regenerated
stage traces) + trace pkls for freeze frames, writes
docs/verification/xray_z9/scoreboard.json with risk-coverage
(coverage, wrong IoU<0.10), whole-frame baseline, pre/post-freeze
split, and all_frames vs popped_only aggregations -- never mixed.

Stages: Z7h (40a0fb8), Z8a-fixed (f1f4517), Z8a.1 (04ba97f),
Z8d_L10on (bdd356a archive; its trace harness hard-enabled the
L10 ego exclusion -- labeled L10=on per Z9 Part 0.1, production
default is off).  Prompted-enrollment runs (Z9 Part 3) are merged
under a separate "prompted_enroll_fgmask" stage key when their
eval JSONs exist (/tmp/z9_traces/iou_prompted_<tag>.json) --
unprompted and prompted rows are never mixed.
"""
import json, os, pickle, sys

STAGES = [
    ("Z7h", "/tmp/z9_traces/iou_z7h_{tag}.json", "/tmp/z9_traces/z7h_trace_{tag}.pkl"),
    ("Z8a-fixed", "/tmp/z9_traces/iou_z8af_{tag}.json", "/tmp/z9_traces/z8af_trace_{tag}.pkl"),
    ("Z8a.1", "/tmp/z9_traces/iou_z8a1_{tag}.json", "/tmp/z9_traces/z8a1_trace_{tag}.pkl"),
    ("Z8d_L10on", "/tmp/z9_traces/iou_z8d_{tag}.json", "/tmp/z9_traces/z8d_trace_{tag}.pkl"),
    ("Z9_unprompted", "/tmp/z9_traces/iou_z9_{tag}.json", "/tmp/z9_traces/z9_trace_{tag}.pkl"),
    ("prompted_enroll_fgmask", "/tmp/z9_traces/iou_prompted_{tag}.json", "/tmp/z9_traces/prompted_trace_{tag}.pkl"),
]
TAGS = ["cat1", "cat5", "cat3", "white"]


def _freeze_frame(pkl):
    try:
        with open(pkl, "rb") as f:
            d = pickle.load(f)
        ff = d.get("freeze_frame")
        return int(ff) if ff is not None else None
    except Exception:
        return None


def _agg(rows):
    if not rows:
        return None
    popped = [r for r in rows if r["status"] == "popped"]
    wrong = [r for r in popped if r["iou"] < 0.10]
    med = sorted(r["iou"] for r in rows)
    n = len(med)
    median = med[n // 2] if n % 2 else 0.5 * (med[n // 2 - 1] + med[n // 2])
    return {
        "n": n, "n_popped": len(popped),
        "coverage": len(popped) / n,
        "iou_mean_all_frames": sum(r["iou"] for r in rows) / n,
        "iou_median_all_frames": median,
        "iou_mean_popped_only": (sum(r["iou"] for r in popped) / len(popped)
                                 if popped else None),
        "n_wrong_masks_iou_lt_0.10": len(wrong),
        "whole_frame_baseline_iou_mean": sum(r["gt_frac"] for r in rows) / n,
    }


def main(out_path):
    board = {}
    for tag in TAGS:
        board[tag] = {}
        for stage, jpat, ppat in STAGES:
            jp, pp = jpat.format(tag=tag), ppat.format(tag=tag)
            if not os.path.exists(jp):
                continue
            rows = json.load(open(jp))["rows"]
            ff = _freeze_frame(pp)
            entry = _agg(rows)
            entry["freeze_frame"] = ff
            entry["rows"] = {int(r["t"]): r["iou"] for r in rows}
            entry["status"] = {int(r["t"]): r["status"] for r in rows}
            if ff is not None:
                entry["pre_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] < ff])
                entry["post_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] >= ff])
            board[tag][stage] = entry
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(board, open(out_path, "w"), indent=1)
    for tag in TAGS:
        print(f"== {tag}")
        for stage, e in board[tag].items():
            po = e["iou_mean_popped_only"]
            print(f"  {stage:24s} freeze={e['freeze_frame']} "
                  f"all={e['iou_mean_all_frames']:.3f} "
                  f"popOnly={po if po is None else round(po,3)} "
                  f"cov={e['coverage']:.2f} "
                  f"wrong={e['n_wrong_masks_iou_lt_0.10']} "
                  f"wholeFrame={e['whole_frame_baseline_iou_mean']:.3f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else "docs/verification/xray_z9/scoreboard.json")
