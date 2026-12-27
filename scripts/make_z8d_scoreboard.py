"""[Build Z8d] side-by-side scoreboard assembler.

Reads per-stage fig-direct eval JSONs (Z7h / Z8a-fixed / Z8a.1 /
Z8d-Part1 / Z8d-final) from /tmp and writes scoreboard.json +
stats block for docs/verification/xray_z8d/findings.md.

Reporting contract (Z8d step 3):
* risk-coverage: coverage = popped/masks; risk reported as
  popped IoU mean AND wrong-mask count (popped with IoU < 0.10)
  -- abstentions are never silently averaged into "wrong";
* whole-frame baseline: IoU of the all-ones mask vs GT (= GT
  fraction), the do-nothing reference every stage must beat;
* pre- vs post-freeze split at each stage's freeze frame;
* all_frames (abstain = IoU 0) vs popped_only aggregations kept
  separate -- never mixed.
"""
import json, os, pickle, sys

STAGES = [
    ("Z7h", "/tmp/iou_z7h_{tag}.json", "/tmp/z7h_trace_{tag}.pkl"),
    ("Z8a-fixed", "/tmp/iou_z8af_{tag}.json", "/tmp/z8af_trace_{tag}.pkl"),
    ("Z8a.1", "/tmp/iou_z8a1_{tag}.json", "/tmp/z8a1_trace_{tag}.pkl"),
    ("Z8d-Part1", "/tmp/iou_z8d1_{tag}.json", "/tmp/z8d1_trace_{tag}.pkl"),
    ("Z8d", "/tmp/iou_z8d_{tag}.json", "/tmp/z8d_trace_{tag}.pkl"),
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
    return {
        "n": len(rows),
        "n_popped": len(popped),
        "coverage": len(popped) / len(rows),
        "iou_mean_all_frames": sum(r["iou"] for r in rows) / len(rows),
        "iou_median_all_frames": sorted(r["iou"] for r in rows)[len(rows) // 2]
        if len(rows) % 2 else 0.5 * (sorted(r["iou"] for r in rows)[len(rows) // 2 - 1]
                                     + sorted(r["iou"] for r in rows)[len(rows) // 2]),
        "iou_mean_popped_only": (sum(r["iou"] for r in popped) / len(popped)
                                 if popped else None),
        "n_wrong_masks_iou_lt_0.10": len(wrong),
        "whole_frame_baseline_iou_mean": sum(r["gt_frac"] for r in rows) / len(rows),
    }


def main(out_path):
    board = {}
    for tag in TAGS:
        board[tag] = {}
        for stage, jpat, ppat in STAGES:
            jp, pp = jpat.format(tag=tag), ppat.format(tag=tag)
            # Z8d-Part1 cat5 was re-evaluated after tier-C (z8d1b)
            alt = jp.replace("iou_z8d1_", "iou_z8d1b_")
            if stage == "Z8d-Part1" and os.path.exists(alt):
                jp = alt
            if stage == "Z8d-Part1" and tag == "cat5":
                pp = "/tmp/z8d1b_trace_cat5.pkl"
            if not os.path.exists(jp):
                continue
            rows = json.load(open(jp))["rows"]
            ff = _freeze_frame(pp)
            entry = _agg(rows)
            entry["freeze_frame"] = ff
            entry["rows"] = {int(r["t"]): r["iou"] for r in rows}
            if ff is not None:
                entry["pre_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] < ff])
                entry["post_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] >= ff])
            board[tag][stage] = entry
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(board, open(out_path, "w"), indent=1)
    # console table
    for tag in TAGS:
        print(f"== {tag}")
        for stage, e in board[tag].items():
            print(f"  {stage:10s} freeze={e['freeze_frame']} "
                  f"all={e['iou_mean_all_frames']:.3f} "
                  f"popOnly={e['iou_mean_popped_only']} "
                  f"cov={e['coverage']:.2f} wrong={e['n_wrong_masks_iou_lt_0.10']} "
                  f"wholeFrame={e['whole_frame_baseline_iou_mean']:.3f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else "docs/verification/xray_z8d/scoreboard.json")
