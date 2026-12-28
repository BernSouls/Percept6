"""Build Z2: real-video cue evaluation driver (cat1/cat3/cat5).

Runs the Stage1Runner over real 2D-only video files (OpenCV decode in
scripts/ only) with strict honest contract: depths=None,
R_cam_part=None, c_cam=None, ref_dist=None, fg_mask=None -- no
fabricated poses or depths, no GT masks.  Tracks are the same REAL
pyramidal-LK + Shi-Tomasi replenishment machinery as
pc_eval_video.py (imported, not duplicated; pc_eval_video.py itself
is untouched).

Modes:
  --cues off   strict legacy runner (all Build Z/Z2 flags False)
  --cues on    enable_ego_gate + enable_rigidity_2d +
               allow_ordinal_depth_edges (optional --ablate <cue>)
  --cues both  run off then on per video (combined JSON)

Per-run stats: ego regime counts, tracked-map/drift-valid frames,
ref2d refreshes, rigidity_2d verdicts + top abstain reasons,
common-fate observability (incl. static_object_hold), per-cue
observable frames + mean edges (motion_parallax / occlusion /
texture_gradient / fused), L5 Evidence totals, crash count.

In OFF mode the ego-regime counts come from a driver-side
classify_ego_regime diagnostic on the same track arrays (read-only;
the runner's gate stays False and untouched).  In ON mode they come
from runner.last_ego_obs.

Usage:
  .venv/bin/python scripts/pc_eval_cues_video.py \
      --videos cat1.mov cat3.mov cat5.mov --cues both \
      --out docs/verification/z2-cat-results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pc_eval_video as PEV  # noqa: E402
from p6ext.accumulate import Evidence  # noqa: E402
from p6ext.ego import EgoRegime, classify_ego_regime  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402

CUE_NAMES = ("motion_parallax", "occlusion", "texture_gradient",
             "common_fate")


def load_video(path, width, max_frames, stride):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    frames, idx, total = [], 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        total += 1
        if idx % stride == 0:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            h, w = fr.shape[:2]
            nh = max(1, round(h * width / w))
            frames.append(cv2.resize(fr, (width, nh),
                                     interpolation=cv2.INTER_AREA))
            if max_frames and len(frames) >= max_frames:
                break
        idx += 1
    cap.release()
    return frames, total


def _top(counter, n=5):
    return dict(counter.most_common(n))


def run_one(path, frames, total_read, *, mode, ablate, seed):
    cues_on = mode != "off"
    tag = Path(path).stem
    tmp_root = tempfile.mkdtemp(prefix="z3_cues_")
    stored, view0 = PEV.enroll(frames, tag, tmp_root)
    kw = {}
    if cues_on:
        kw = dict(enable_ego_gate=True, enable_rigidity_2d=True,
                  allow_ordinal_depth_edges=True,
                  ablate_cues=(ablate,) if ablate else ())
        if mode == "closed_loop_on":
            kw["enable_top_down_feedback"] = True
    runner = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                          **kw)
    evidence2d = None
    if mode == "closed_loop_on":
        # [Build Z3] SEPARATE 2D Evidence sink: REFRESHED_2D keyframe
        # activity is logged here, never in 3D Evidence.totals().
        evidence2d = Evidence(runner._score)
        runner.controller.ports.accumulate_2d = evidence2d
    tracker = PEV.LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays = [PEV._track_gray(f) for f in frames]
    tracks_by_t = [None] * len(frames)
    for t in range(1, len(frames)):
        tracks_by_t[t] = tracker.step(grays[t - 1], grays[t])

    ego_counts = Counter({r.name: 0 for r in EgoRegime})
    legacy_ego = Counter()
    drift_valid_frames = 0
    tracked_map_frames = 0
    verdicts = Counter()
    rig_abstain = Counter()
    split_ready_frames = 0
    cf_evaluated = cf_observable = cf_hold = 0
    cue_eval = Counter()
    cue_obs = Counter()
    cue_edges = {n: [] for n in CUE_NAMES}
    cue_abstain = {n: Counter() for n in CUE_NAMES}
    fused_edges = []
    crashes = 0
    crash_msgs = []
    td_active_frames = 0
    ord_checked = ord_agree = 0
    vid_max = 0
    t0 = time.time()
    for t, fr in enumerate(frames):
        if t == 0:
            prev_xy = cur_xy = np.zeros((0, 2))
            bg_mask = np.zeros(0, bool)
            fg_ids = []
        else:
            ids, prev_xy, cur_xy, ages = tracks_by_t[t]
            wh = (fr.shape[1], fr.shape[0])
            _bt, _bstd = PEV._border_textured(grays[t])
            if len(ids):
                bg_mask, _mode = PEV.split_bg_fg(
                    prev_xy, cur_xy, ages, wh, bg_disp_px=1.0,
                    seed=seed + t, border_textured=_bt, return_mode=True)
            else:
                bg_mask = np.zeros(0, bool)
            fg_ids = [i for i, b in zip(ids, bg_mask) if not b]
            if isinstance(_mode, str) and _mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
        # OFF-mode regime diagnostic (read-only; runner untouched).
        diag_obs = None
        if not cues_on and t > 0 and len(prev_xy):
            try:
                diag_obs = classify_ego_regime(
                    prev_xy, cur_xy, bg_mask,
                    (fr.shape[1], fr.shape[0]))
            except Exception:
                diag_obs = None
        try:
            runner.step_frame(
                image=fr, prev_xy=prev_xy, cur_xy=cur_xy,
                bg_mask=bg_mask, tracked_ids=fg_ids,
                view_id=f"tracked:{t}", object_id=tag, depths=None,
                prev_graph=view0.graph if t == 0 else None,
                fg_mask=None, R_cam_part=None, c_cam=None,
                ref_dist=None, part_id="part")
        except Exception as e:  # counted honestly, run continues
            crashes += 1
            if len(crash_msgs) < 20:
                crash_msgs.append(f"t={t}: {type(e).__name__}: {e}")
            continue
        fl = runner.frame_log[-1] if runner.frame_log else {}
        legacy_ego[str(fl.get("ego"))] += 1
        if fl.get("tracked_map"):
            tracked_map_frames += 1
        obs = diag_obs if not cues_on else getattr(
            runner, "last_ego_obs", None)
        if obs is not None:
            ego_counts[obs.regime.name] += 1
            if obs.drift_valid:
                drift_valid_frames += 1
        r2 = getattr(runner, "last_rigidity_2d", None)
        if cues_on and r2 is not None:
            verdicts[r2.verdict] += 1
            if not r2.observable:
                rig_abstain[r2.abstain_reason] += 1
            if r2.split_ready:
                split_ready_frames += 1
        cf = getattr(runner, "last_common_fate", None)
        if cues_on and cf is not None:
            cf_evaluated += 1
            if cf.observable:
                cf_observable += 1
            if cf.abstain_reason == "static_object_hold":
                cf_hold += 1
        if mode == "closed_loop_on":
            _b = getattr(runner, "last_top_down_belief", None)
            if _b is not None and _b.active:
                td_active_frames += 1
            _oc = getattr(runner, "last_ordinal_consistency", {}) or {}
            ord_checked += int(_oc.get("checked", 0))
            ord_agree += int(_oc.get("agree", 0))
            vid_max = max(vid_max, int(getattr(
                runner, "last_video_depths", 0) or 0))
        if cues_on:
            for c in getattr(runner, "last_cue_results", ()) or ():
                cue_eval[c.source_cue] += 1
                if c.observable:
                    cue_obs[c.source_cue] += 1
                else:
                    cue_abstain[c.source_cue][c.abstain_reason] += 1
                if c.source_cue in cue_edges:
                    cue_edges[c.source_cue].append(len(c.ordinal_edges))
            fused_edges.append(len(getattr(runner, "_ordinal_pairs", ())))
    per_cue = {}
    for n in CUE_NAMES:
        per_cue[n] = {
            "evaluated_frames": int(cue_eval.get(n, 0)),
            "observable_frames": int(cue_obs.get(n, 0)),
            "mean_edges": (float(np.mean(cue_edges[n]))
                           if cue_edges[n] else 0.0),
            "top_abstain_reasons": _top(cue_abstain[n]),
        }
    per_cue["fused_ordinal_edges"] = {
        "mean_edges": (float(np.mean(fused_edges)) if fused_edges else 0.0),
        "frames_with_edges": int(sum(1 for e in fused_edges if e > 0)),
        "evaluated_frames": int(len(fused_edges)),
    }
    return {
        "video": str(path), "tag": tag,
        "cues": mode,
        "ablate": ablate if cues_on else None,
        "frames_in_file_read": int(total_read),
        "frames_processed": int(len(frames)),
        "seconds": round(time.time() - t0, 1),
        "ego_regime_counts": dict(ego_counts),
        "ego_source": ("runner.last_ego_obs" if cues_on else
                       "driver-side classify_ego_regime diagnostic "
                       "(runner gate OFF, read-only)"),
        "legacy_ego_counts": dict(legacy_ego),
        "tracked_map_frames": int(tracked_map_frames),
        "drift_valid_frames": int(drift_valid_frames),
        "ref2d_refreshes": int(getattr(runner, "ref2d_refreshes", 0)),
        "rigidity_2d": {
            "verdict_counts": dict(verdicts),
            "split_ready_frames": int(split_ready_frames),
            "top_abstain_reasons": _top(rig_abstain),
        },
        "common_fate": {
            "evaluated_frames": int(cf_evaluated),
            "observable_frames": int(cf_observable),
            "static_object_hold": int(cf_hold),
        },
        "per_cue": per_cue,
        "evidence_totals": {k: float(v) for k, v in runner.totals().items()},
        "evidence_n": int(runner.evidence.n_total),
        "anchor_status": dict(runner.counters.get("anchor_status", {})),
        "reinit_reasons": list(runner.reinit_reasons),
        "top_down": {
            "active_frames": int(td_active_frames),
            "decay_events": int(getattr(runner, "top_down_decay_events", 0)),
            "final_active": bool(
                (getattr(runner, "last_top_down_belief", None) is not None
                 and runner.last_top_down_belief.active)),
            "final_confidence": float(
                runner.last_top_down_belief.confidence)
            if getattr(runner, "last_top_down_belief", None) is not None
            else 0.0,
        },
        "accumulate_2d_n": int(evidence2d.n_total) if evidence2d else 0,
        "stage3_2d": {
            "scores": {k: float(v) for k, v in
                       getattr(runner, "stage3_2d_scores", {}).items()},
            "matches": int(sum(1 for e in runner.stage3_log
                                if e.get("kind") == "stage3_2d")),
        },
        "ref2d_grace_hits": int(getattr(runner, "ref2d_grace_hits", 0)),
        "parts_2d": sorted(getattr(runner, "_parts2d", {}) or {}),
        "object_model_2d": {
            "present": getattr(runner, "last_object_model_2d", None)
            is not None,
            "parts": list(runner.last_object_model_2d.parts)
            if getattr(runner, "last_object_model_2d", None) is not None
            else [],
        },
        "video_depth": {
            "abstain": getattr(runner, "video_depth_abstain", None),
            "max_observable_built": int(vid_max),
        },
        "ordinal_consistency": {
            "checked": int(ord_checked), "agree": int(ord_agree),
            "frac": (ord_agree / ord_checked) if ord_checked else None,
        },
        "crashes": int(crashes),
        "crash_messages": crash_msgs,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", nargs="+", action="append", required=True,
                    help="video files (repeatable/list): "
                         "--videos cat1.mov cat3.mov cat5.mov")
    ap.add_argument("--cues", default="off", choices=["off", "on", "both"],
                    help="off=strict legacy; on=ego gate + rigidity2d "
                         "+ ordinal edges; both=off then on")
    ap.add_argument("--top-down", default="off", choices=["off", "on"],
                    help="on adds closed_loop_on mode (cues + top-down "
                         "feedback + separate accumulate_2d Evidence)")
    ap.add_argument("--ablate", default=None,
                    help="single cue name to ablate in ON mode "
                         "(e.g. motion_parallax)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="0 = all selected frames")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    videos = [v for grp in a.videos for v in grp]
    if a.cues == "both":
        modes = ["off", "cues_on"]
        if a.top_down == "on":
            modes.append("closed_loop_on")
    elif a.cues == "on":
        modes = ["closed_loop_on" if a.top_down == "on" else "cues_on"]
    else:
        modes = ["off"]
    out_videos = {}
    for vp in videos:
        frames, total = load_video(vp, a.width, a.max_frames, a.stride)
        if not frames:
            raise SystemExit(f"no frames decoded from {vp}")
        tag = Path(vp).stem
        per_mode = {}
        for m in modes:
            res = run_one(vp, frames, total, mode=m,
                          ablate=a.ablate, seed=a.seed)
            per_mode[m] = res
            print(json.dumps({
                "tag": tag, "cues": m, "frames": res["frames_processed"],
                "seconds": res["seconds"],
                "ego": res["ego_regime_counts"],
                "tracked_map": res["tracked_map_frames"],
                "drift_valid": res["drift_valid_frames"],
                "ref2d_refreshes": res["ref2d_refreshes"],
                "rigidity": res["rigidity_2d"]["verdict_counts"],
                "split_ready": res["rigidity_2d"]["split_ready_frames"],
                "cf_obs": res["common_fate"]["observable_frames"],
                "cf_hold": res["common_fate"]["static_object_hold"],
                "fused_mean_edges": round(
                    res["per_cue"]["fused_ordinal_edges"]["mean_edges"], 3),
                "evidence": res["evidence_totals"],
                "evidence_n": res["evidence_n"],
                "td_active": res["top_down"]["active_frames"],
                "acc2d": res["accumulate_2d_n"],
                "stage3_2d_matches": res["stage3_2d"]["matches"],
                "crashes": res["crashes"]}, default=str), flush=True)
        out_videos[tag] = (per_mode if len(modes) > 1
                           else per_mode[modes[0]])
    out = {
        "config": {"videos": videos, "cues": a.cues,
                   "top_down": a.top_down,
                   "ablate": a.ablate, "max_frames": a.max_frames,
                   "stride": a.stride, "width": a.width,
                   "seed": a.seed,
                   "contract": "depths=None R_cam_part=None c_cam=None "
                               "ref_dist=None fg_mask=None (2D-only)"},
        "videos": out_videos,
    }
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
