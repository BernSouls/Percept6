"""Track B: SegTrack v2 masked-animal eval (zero-background foreground).

Honesty contract (per mission):
  * Real GT pixel foreground masks passed into fg_mask= (zero background).
  * No camera poses / depth: depths=None, R_cam_part=None, c_cam=None,
    ref_dist=None -- nothing fabricated.
  * Stage1Runner (stage2+stage3) must abstain honestly (unknown / no
    crashes); STRUCTURE v2 and REFRESHED_2D anchors reported.
Outputs one JSON per sequence.
"""
from __future__ import annotations

import argparse, glob, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from matching.m70 import calibration as CAL
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.pipeline import StoredObject
from matching.m70.recognition import ViewGraph
from matching.m70.continuity import build_channel_geometries
from matching.m70 import dorsal as _DOR
from matching.m70 import bundle3d as _B3D
from matching.m70.correspondence import match_pair as _match_pair
from p6ext.runner import Stage1Runner
from dataclasses import replace as _dc
from pc_eval_video import (LKTracks, split_bg_fg, _border_textured,
                           _track_gray, harness_profile)


def load_frames_gray(seq_dir, max_frames=0, stride=1):
    files = sorted(glob.glob(str(seq_dir / "*.*")))
    if stride > 1:
        files = files[::stride]
    if max_frames:
        files = files[:max_frames]
    imgs = []
    for f in files:
        im = Image.open(f).convert("RGB")
        imgs.append(np.asarray(im, np.uint8))
    return imgs, files


def load_gt_mask(gt_dir, idx, files, size):
    """Return bool foreground mask for frame idx from SegTrack GT."""
    # GT files are named like Comp_195.png; match by index.
    gt_files = sorted(glob.glob(str(gt_dir / "*.*")))
    if not gt_files:
        return None
    gf = gt_files[min(idx, len(gt_files) - 1)]
    im = Image.open(gf).convert("L")
    im = im.resize((size[0], size[1]), Image.NEAREST)
    arr = np.asarray(im, np.uint8)
    return arr > 0


def harness_profile():
    def curve(ch):
        return CAL.LLRCurve(channel=ch, relation="agreement",
                            edges=(0.0, 0.5, 1.0), llr=(-0.5, 1.5),
                            support=(10, 10), chance=0.0)
    return CAL.CalibratedLLRProfile(
        coverage=CAL.LLRCurve.neutral(CAL.COVERAGE_CHANNEL,
                                      CAL.COVERAGE_RELATION),
        dustbin=CAL.LLRCurve.neutral(CAL.DUSTBIN_CHANNEL,
                                     CAL.DUSTBIN_RELATION),
        channels={ch: curve(ch) for ch in ("BOUNDARY", "COLOUR",
                                           "SURFACE", "STRUCTURE")},
        combo_weights={"BOUNDARY": 1.0, "COLOUR": 1.0,
                       "SURFACE": 1.0, "STRUCTURE": 1.0})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--stage3", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-mask", action="store_true",
                    help="run WITHOUT fg_mask (compare vs unmasked)")
    a = ap.parse_args()

    imgs, files = load_frames_gray(Path(a.seq_dir),
                                   max_frames=a.max_frames, stride=a.stride)
    n = len(imgs)
    size = (imgs[0].shape[1], imgs[0].shape[0])
    tag = Path(a.seq_dir).name
    print(f"TrackB: {tag} {n} frames {size}, mask={'OFF' if a.no_mask else 'ON'}")

    # Enroll frame 0 (no depth lift: observable_z=False).
    tmp = Path(tempfile.mkdtemp(prefix="bonn_trackB_"))
    pth0 = tmp / f"{tag}_0.png"
    Image.fromarray(imgs[0]).save(pth0)
    view0 = frontend.load_view(str(pth0))
    pm0 = build_place_map(str(pth0), view_id=f"{tag}:0", object_id=tag,
                          descriptor_version="v1", view_input=view0)  # [Part 3] was "v2"
    pm0_stored = pm0
    geoms0 = build_channel_geometries(pm0_stored, str(pth0),
                                      view_fields=view0.fields)
    stored = StoredObject(tag, (ViewGraph(pm0_stored, geoms0),))

    runner = Stage1Runner([stored], llr_profile=harness_profile(),
                          enable_stage2=a.stage2, enable_stage3=a.stage3)
    tracker = LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays = [_track_gray(im) for im in imgs]
    pos_hist = [dict(tracker.pos)]
    tracks_by_t = [None] * n
    for tt in range(1, n):
        tracks_by_t[tt] = tracker.step(grays[tt - 1], grays[tt])
        pos_hist.append(dict(tracker.pos))

    per_frame = []
    for t in range(n):
        im = imgs[t]
        if t == 0:
            prev_xy = cur_xy = np.zeros((0, 2)); bg_mask = np.zeros(0, bool)
            fg_ids = []; split_mode = "init"
        else:
            ids, prev_xy, cur_xy, ages = tracks_by_t[t]
            wh = size
            _bt, _bstd = _border_textured(grays[t])
            if len(ids):
                bg_mask, split_mode = split_bg_fg(
                    prev_xy, cur_xy, ages, wh, bg_disp_px=1.0,
                    seed=t, border_textured=_bt, return_mode=True)
            else:
                bg_mask, split_mode = np.zeros(0, bool), "empty"
            fg_ids = [i for i, b in zip(ids, bg_mask) if not b]
            if isinstance(split_mode, str) and split_mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
        fg_mask = None
        if not a.no_mask:
            m = load_gt_mask(Path(a.gt_dir), t, files, size)
            if m is not None:
                fg_mask = m
        runner.step_frame(image=im, prev_xy=prev_xy, cur_xy=cur_xy,
                          bg_mask=bg_mask, tracked_ids=fg_ids,
                          view_id=f"tracked:{t}", object_id=tag,
                          depths=None, prev_graph=None, fg_mask=fg_mask,
                          R_cam_part=None, c_cam=None, ref_dist=None,
                          part_id="part")
        fl = runner.frame_log[-1] if runner.frame_log else {}
        per_frame.append({"t": t, "ego": fl.get("ego"),
            "tracked_map": bool(fl.get("tracked_map")),
            "resid_med_px": fl.get("residual_med_px"),
            "n_tracks": len(prev_xy) if t else 0,
            "n_fg": len(fg_ids), "n_bg": int(bg_mask.sum()) if len(bg_mask) else 0,
            "split_mode": split_mode, "mask_used": fg_mask is not None,
            "fg_frac": float(fg_mask.mean()) if fg_mask is not None else None})
    r = runner
    verdicts = {}
    for e in r.stage2_log:
        if e.get("kind") == "rigidity":
            v = e.get("verdict"); verdicts[v] = verdicts.get(v, 0) + 1
    out = {"tag": tag, "n_frames": n, "size": list(size),
           "mask": not a.no_mask,
           "per_frame": per_frame,
           "evidence_totals": r.totals(), "evidence_n": r.evidence.n_total,
           "reinit_reasons": list(r.reinit_reasons),
           "stage2": {"verdicts": verdicts, "splits": len(r.split_log),
                      "parts": sorted(r._parts)},
           "stage3": {"scores": dict(r.stage3_scores),
                      "log": r.stage3_log},
           "counters": {"reasons": dict(r.counters.get("reasons", {})),
                        "anchor_status": dict(r.counters.get("anchor_status", {}))},
           "causal": None}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
