"""[Build Z9.5] scoreboard assembler against CORRECTED GT masks.

Same protocol as scripts/make_z9_scoreboard.py (risk-coverage,
whole-frame baseline, pre/post-freeze split, all_frames vs
popped_only -- never mixed), stages regenerated under Z9.5
production defaults (L10 ego-exclusion is the unconditional
sole path in runner.py since [Part 4]; the historical "L10 OFF"
wording is superseded):

  Z9.5_unprompted             (border witness ON, production)
  Z9.5_prompted               (GT fg_mask prompt until slot-0
                               freeze, cap 60f -- separate rows)
  Z9.5_unprompted_borderOFF   (border witness ablated OFF)

Reads /tmp/z95_traces/iou_<stage>_<tag>.json (eval_figure_iou.py
--fig-iou) + trace pkls; writes
docs/verification/xray_z9_5/scoreboard.json and stats.json
(freeze_frame / crashes / frames_run / static_matched_total /
bank_size per tag x stage).  (Z9 reference scoreboard deleted in
the Phase 1 cleanup; superseded by the z9_5 board written here.)
"""
import json, os, pickle, sys
# [Stage7] repo root on sys.path: trace pkls contain production
# objects (attention_memory.* etc.); without this, unpickling
# raised ModuleNotFoundError, silently swallowed by _freeze_frame
# (freeze_frame=None everywhere) and the stats loop (empty
# stats.json).  Same bootstrap as the other generator scripts.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

STAGES = [
    ("Z9.5_unprompted", "/tmp/z95_traces/iou_unp_{tag}.json", "/tmp/z95_traces/unp_{tag}.pkl"),
    ("Z9.5_prompted", "/tmp/z95_traces/iou_pro_{tag}.json", "/tmp/z95_traces/pro_{tag}.pkl"),
    ("Z9.5_unprompted_borderOFF", "/tmp/z95_traces/iou_boff_{tag}.json", "/tmp/z95_traces/boff_{tag}.pkl"),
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
    # stats.json: per tag x stage trace counters (Z9 schema)
    stats = {}
    for tag in TAGS:
        stats[tag] = {}
        for stage, _jpat, ppat in STAGES:
            pp = ppat.format(tag=tag)
            if not os.path.exists(pp):
                continue
            try:
                with open(pp, "rb") as f:
                    d = pickle.load(f)
            except Exception:
                continue
            sm_total = 0
            for fig in (d.get("figures") or {}).values():
                si = fig.get("seed_info") or {}
                sm_total += int(si.get("static_matched", 0) or 0)
            stats[tag][stage] = {
                "freeze_frame": d.get("freeze_frame"),
                "crashes": d.get("crashes"),
                "frames_run": d.get("frames_run"),
                "static_matched_total": sm_total,
                "bank_size": len(d.get("bank") or []),
                # [Stage A] fall back to stage-derived truth for
                # pre-metadata traces (absent keys read as the
                # production defaults, never False/None lies):
                # prompted only on the prompted stage, border
                # witness on unless borderOFF, L10 sole-path on.
                "prompted": bool(d.get(
                    "prompted", stage == "Z9.5_prompted")),
                "border_witness": d.get(
                    "border_witness",
                    stage != "Z9.5_unprompted_borderOFF"),
                "l10_enabled": d.get("l10_enabled", True),
            }
    stats_path = os.path.join(os.path.dirname(out_path), "stats.json")
    json.dump(stats, open(stats_path, "w"), indent=1)
    print(f"wrote {stats_path}")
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
         else "docs/verification/xray_z9_5/scoreboard.json")
