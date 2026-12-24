"""Build T: real-sequence end-to-end driver for p6ext Stage1Runner.

Runs the full stack (L0 ego -> L1 tracked placemap -> L2 Phase A/B ->
L4 anchor port -> L5 Evidence, plus opt-in Stage-2 rigidity/seam and
Stage-3 partgraph) over a real image sequence directory and writes a
diagnostics JSON (per-frame L0-L6a traces + summary counters).

Input honesty contract:
- Tracks are REAL: pyramidal Lucas-Kanade (OpenCV) seeded from the
  enrollment graph's anchor nodes, replenished with fresh Shi-Tomasi
  features (negative ids, never colliding with graph node ids).
- Background witnesses are REAL static-consensus tracks
  (displacement <= bg_disp_px after >=2 frames); foreground is the
  rest.  No GT masks, no GT poses, no GT depths are injected.
- Depths are None (no depth sensor on these sequences): Stage-2
  enrollment therefore abstains (`observable_z` unknown) on real
  photos; Stage-3 abstains with <2 confirmed parts.  Dynamics of
  L3/L6a on depth-bearing data are covered by the synthetic dense
  harness gates (tests/test_build_r.py, tests/test_build_s.py).
- fg_mask is None (no oracle mask).
- Frames are resized to 128px working width at load.

Perturbations (--perturb) are applied to the delivered frames before
tracking/enrollment, seeded deterministically: jitter (integer
translations), exposure (per-frame gain), blur (Gaussian), jpeg
(quality round-trip), occlusion (seeded random-walk erasure box from
frame 5), handheld (jitter+exposure).  Enrollment uses the perturbed
frame 0 as delivered.

Usage:
  .venv/bin/python scripts/pc_eval_video.py --frames-dir DIR \
      --tag coil_obj14 --perturb none --stage2 --stage3 \
      --max-frames 72 --out /tmp/build_t_data/coil14.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import frontend  # noqa: E402
from matching.m70.placemap import build_place_map  # noqa: E402
from matching.m70.pipeline import StoredObject  # noqa: E402
from matching.m70.recognition import ViewGraph  # noqa: E402
from matching.m70.continuity import build_channel_geometries  # noqa: E402
from p6ext.deform import DeformGraph, fit_similarity_2d  # noqa: E402
import p6ext.runner as R  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402


def harness_profile():
    """Same construction as tests/dense_harness.profile() (the shared
    synthetic-harness LLR profile), inlined so the driver needs no
    test-suite imports."""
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


def load_frames(frames_dir, pattern, max_frames, stride, width=128):
    paths = sorted(Path(frames_dir).glob(pattern))
    if stride > 1:
        paths = paths[::stride]
    if max_frames:
        paths = paths[:max_frames]
    frames = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if im.size[0] != width:
            h = max(1, round(im.size[1] * width / im.size[0]))
            im = im.resize((width, h), Image.BILINEAR)
        frames.append(np.asarray(im))
    return frames


def perturb(frames, kind, seed):
    rng = np.random.default_rng(seed)
    out = []
    occ_c = np.array([64.0, 64.0])
    for t, fr in enumerate(frames):
        im = fr.copy()
        if kind in ("jitter", "handheld"):
            dx, dy = (rng.integers(-3, 4, 2) if kind == "jitter"
                      else rng.integers(-2, 3, 2))
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            im = cv2.warpAffine(im, M, (im.shape[1], im.shape[0]),
                                borderMode=cv2.BORDER_REPLICATE)
        if kind in ("exposure", "handheld"):
            g = float(rng.uniform(0.7, 1.4)) if kind == "exposure" \
                else float(rng.uniform(0.85, 1.15))
            im = np.clip(im.astype(float) * g, 0, 255).astype(np.uint8)
        if kind == "blur":
            im = cv2.GaussianBlur(im, (5, 5), 1.2)
        if kind == "jpeg":
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 30])
            if ok:
                im = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR),
                                  cv2.COLOR_BGR2RGB)
        if kind == "occlusion" and t >= 5:
            occ_c = occ_c + rng.normal(0, 6, 2)
            occ_c = np.clip(occ_c, 12, 116)
            x0, y0 = int(occ_c[0]) - 12, int(occ_c[1]) - 12
            im[y0:y0 + 24, x0:x0 + 24] = tuple(
                int(v) for v in im.reshape(-1, 3).mean(0))
        out.append(im)
    return out


class LKTracks:
    """Persistent LK tracks.  Ids >=0 are enrollment-graph node ids;
    replenishments get negative ids (never collide with graph ids)."""

    def __init__(self, cap=900):
        self.pos = {}    # id -> (x, y) at previous frame
        self.age = {}    # id -> frames survived
        self.next_neg = -1
        self.cap = cap

    def seed_from_graph(self, anchors):
        self.pos = {int(k): (float(v[0]), float(v[1]))
                    for k, v in anchors.items()}
        self.age = {k: 0 for k in self.pos}

    def _detect(self, gray):
        pts = cv2.goodFeaturesToTrack(gray, 4000, 0.001, 2)
        if pts is None:
            return []
        return [(float(p[0][0]), float(p[0][1])) for p in pts]

    def step(self, prev_gray, gray):
        """Returns (ids, prev_xy, cur_xy, ages) for age>=1 tracks."""
        if not self.pos:
            return [], np.zeros((0, 2)), np.zeros((0, 2)), []
        ids = sorted(self.pos)
        prev = np.array([self.pos[i] for i in ids], dtype=np.float32)
        cur, st, err = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray, prev.reshape(-1, 1, 2), None,
            winSize=(15, 15), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                      30, 0.01))
        cur = cur.reshape(-1, 2)
        # NOTE: OpenCV's returned `err` is the LK patch SSD, not pixels;
        # thresholding it at 3.0 (Build T initial driver) silently dropped
        # ~93% of geometrically valid tracks on real photos.  Use the
        # standard forward-backward consistency check (<=1px) instead.
        back, stb, _ = cv2.calcOpticalFlowPyrLK(
            gray, prev_gray, cur.reshape(-1, 1, 2).astype(np.float32), None,
            winSize=(15, 15), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                      30, 0.01))
        fb = np.linalg.norm(back.reshape(-1, 2) - prev, axis=1)
        ok = (st.ravel().astype(bool) & stb.ravel().astype(bool)
              & (fb <= 1.0))
        out_ids, out_prev, out_cur, out_age = [], [], [], []
        new_pos, new_age = {}, {}
        for k, tid in enumerate(ids):
            if not ok[k]:
                continue
            x, y = float(cur[k, 0]), float(cur[k, 1])
            if not (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]):
                continue
            new_pos[tid] = (x, y)
            new_age[tid] = self.age.get(tid, 0) + 1
            if new_age[tid] >= 1:
                out_ids.append(tid)
                out_prev.append(prev[k])
                out_cur.append((x, y))
                out_age.append(new_age[tid])
        self.pos, self.age = new_pos, new_age
        # replenish every frame up to cap, away from existing tracks
        if len(self.pos) < self.cap:
            cur_pts = (np.array(list(self.pos.values()), float)
                       if self.pos else np.zeros((0, 2)))
            for (x, y) in self._detect(gray):
                if len(self.pos) >= self.cap:
                    break
                if len(cur_pts) and float(np.min(np.linalg.norm(
                        cur_pts - [x, y], axis=1))) < 2.0:
                    continue
                nid = self.next_neg
                self.next_neg -= 1
                self.pos[nid] = (x, y)
                self.age[nid] = 0
                cur_pts = np.vstack([cur_pts, [x, y]]) if len(cur_pts) \
                    else np.array([[x, y]])
        return (out_ids, np.asarray(out_prev, float).reshape(-1, 2),
                np.asarray(out_cur, float).reshape(-1, 2), out_age)


def _track_gray(frame_rgb):
    """Tracking-only grayscale: per-frame affine intensity
    standardisation.  Makes LK brightness constancy robust to
    exposure/gain steps (measured on COIL-14 under +-40% gain:
    raw grays lost 17/24 ego frames, normalised 7/24).  Enrollment
    and runner inputs always use the unaltered frames."""
    g = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(float)
    g = np.clip((g - g.mean()) / (g.std() + 1e-6) * 40.0 + 128.0,
                0, 255).astype(np.uint8)
    return g


def _spread_cells(pts, wh, grid=3):
    if len(pts) == 0:
        return 0
    c = np.clip((pts / np.asarray(wh, float) * grid).astype(int),
                0, grid - 1)
    return len({tuple(x) for x in c})


def split_bg_fg(prev_xy, cur_xy, ages, wh, bg_disp_px=1.0, seed=0):
    """Real-input bg/fg split (no oracle mask).

    Static-consensus first (camera-free identity motion): tracks with
    displacement <= bg_disp_px px after >=2 frames, when >=12 of them
    span >=4 image cells.  Otherwise dominant-motion consensus:
    deterministic RANSAC similarity over all age>=2 tracks, inliers
    (<=2px) become the ego witnesses.  Falls back to the static mask
    (possibly empty -> L0 honestly unobservable).
    """
    n = len(prev_xy)
    if n == 0:
        return np.zeros(0, bool)
    disp = np.linalg.norm(cur_xy - prev_xy, axis=1)
    aged = np.asarray(ages) >= 2
    static = (disp <= bg_disp_px) & aged
    if static.sum() >= 12 and _spread_cells(prev_xy[static], wh) >= 4:
        return static
    cand = np.flatnonzero(aged)
    if len(cand) < 12:
        return static
    rng = np.random.default_rng(seed)
    P, C = prev_xy[cand], cur_xy[cand]
    best = None
    for _ in range(200):
        i = rng.choice(len(cand), 2, replace=False)
        T = fit_similarity_2d(P[i], C[i])
        if T is None or not (0.5 < T[0] < 2.0):
            continue
        s_, R_, t_ = T
        resid = np.linalg.norm(s_ * P @ R_.T + t_ - C, axis=1)
        inl = resid <= 2.0
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 12:
        return static
    T = fit_similarity_2d(P[best], C[best])
    if T is None:
        return static
    s_, R_, t_ = T
    resid = np.linalg.norm(s_ * P @ R_.T + t_ - C, axis=1)
    inl = resid <= 2.0
    mask = np.zeros(n, bool)
    mask[cand[inl]] = True
    if mask.sum() >= 12 and _spread_cells(prev_xy[mask], wh) >= 4:
        return mask
    return static


def enroll(frames, tag, tmp_root):
    """Stored object from frame 0 (no depth lift: observable_z False)."""
    d = Path(tmp_root) / tag
    d.mkdir(parents=True, exist_ok=True)
    p0 = d / "frame0.png"
    Image.fromarray(frames[0]).save(p0)
    view = frontend.load_view(str(p0))
    pm0 = build_place_map(str(p0), view_id="stored:0", object_id=tag,
                          descriptor_version="v2", view_input=view)
    geoms0 = build_channel_geometries(pm0, str(p0), view_fields=view.fields)
    stored = StoredObject(tag, (ViewGraph(pm0, geoms0),))
    return stored, view


def run_sequence(frames, tag, *, stage2=False, stage3=False, focal=None,
                 seed=0, bg_disp_px=1.0, verbose=True):
    from collections import Counter
    diag = {"verify": [], "channels": [], "deform": []}
    _vs, _cu, _dg = R.Stage1Runner._verify_staged, R._unified_channel_sum, DeformGraph.step

    def vs_wrap(self, cloud, corr, **kw):
        r = _vs(self, cloud, corr, **kw)
        diag["verify"].append({
            "accepted": bool(r.accepted), "reason": r.reason,
            "med": (None if r.median_residual_px is None
                    else float(r.median_residual_px)),
            "det": (None if r.pose is None else float(r.pose.det)),
            "do": list(r.depth_order), "fdo": list(r.flipped_depth_order),
            "nvis": int(r.n_visible), "nvis_m": int(r.n_visible_matched)})
        return r

    def cu_wrap(by_channel, fuse_channels, curves, combo, weights, conf):
        s = _cu(by_channel, fuse_channels, curves, combo, weights, conf)
        diag["channels"].append({
            "by_channel": {k: (None if v is None else float(v))
                           for k, v in dict(by_channel).items()},
            "fuse": list(fuse_channels), "sum": float(s)})
        return s

    def dg_wrap(self, obs):
        pos, info = _dg(self, obs)
        diag["deform"].append({
            "n_obs": int(info.get("n_obs", 0)),
            "prior_frac": float(info.get("prior_driven_frac", -1)),
            "M": int(len(self.G)) if self.G is not None else 0,
            "cut": int(len(getattr(self, "cut_set", ()) or ()))})
        return pos, info

    R.Stage1Runner._verify_staged = vs_wrap
    R._unified_channel_sum = cu_wrap
    DeformGraph.step = dg_wrap
    try:
        return _run(frames, tag, stage2=stage2, stage3=stage3, focal=focal,
                    seed=seed, bg_disp_px=bg_disp_px, verbose=verbose,
                    diag=diag)
    finally:
        R.Stage1Runner._verify_staged = _vs
        R._unified_channel_sum = _cu
        DeformGraph.step = _dg


def _run(frames, tag, *, stage2, stage3, focal, seed, bg_disp_px, verbose,
         diag):
    from collections import Counter
    tmp_root = tempfile.mkdtemp(prefix="pc_eval_video_")
    stored, view0 = enroll(frames, tag, tmp_root)
    runner = Stage1Runner([stored], llr_profile=harness_profile(),
                          focal_px=focal, enable_stage2=stage2,
                          enable_stage3=stage3)
    tracker = LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    # Tracking-only photometric normalisation (see _track_gray).
    # The frames handed to the runner/enrollment are NOT altered.
    grays = [_track_gray(f) for f in frames]
    per_frame = []
    t0 = time.time()
    for t, fr in enumerate(frames):
        if t == 0:
            ids = sorted(tracker.pos)[:0]
            prev_xy = cur_xy = np.zeros((0, 2))
            bg_mask = np.zeros(0, bool)
            fg_ids = []
        else:
            ids, prev_xy, cur_xy, ages = tracker.step(grays[t - 1],
                                                      grays[t])
            wh = (fr.shape[1], fr.shape[0])
            bg_mask = split_bg_fg(prev_xy, cur_xy, ages, wh,
                                  bg_disp_px=bg_disp_px, seed=seed + t) \
                if len(ids) else np.zeros(0, bool)
            fg_ids = [i for i, b in zip(ids, bg_mask) if not b]
        # driver-side Phase A residual over fg rows
        phase_a = None
        if t > 0 and len(fg_ids) >= 2:
            fg_rows = [k for k, b in enumerate(bg_mask) if not b]
            sim = fit_similarity_2d(prev_xy[fg_rows], cur_xy[fg_rows])
            if sim is not None:
                s_, R_, t_ = sim
                pred = s_ * prev_xy[fg_rows] @ R_.T + t_
                phase_a = float(np.median(np.linalg.norm(
                    cur_xy[fg_rows] - pred, axis=1)))
        runner.step_frame(
            image=fr, prev_xy=prev_xy, cur_xy=cur_xy, bg_mask=bg_mask,
            tracked_ids=fg_ids, view_id=f"tracked:{t}", object_id=tag,
            depths=None,
            prev_graph=view0.graph if t == 0 else None,
            fg_mask=None, R_cam_part=None, c_cam=None, ref_dist=None,
            part_id="part")
        fl = runner.frame_log[-1] if runner.frame_log else {}
        pm = runner.current_map
        rec = {"t": t, "ego": fl.get("ego"),
               "tracked_map": bool(fl.get("tracked_map")),
               "resid_med_px": fl.get("residual_med_px"),
               "parallax_deg": math.degrees(fl.get("parallax_rad", 0.0)),
               "phaseA_med_px": phase_a,
               "n_tracks": len(ids), "n_fg": len(fg_ids),
               "n_bg": int(bg_mask.sum()) if len(bg_mask) else 0,
               "n_places": (len(pm.places) if pm is not None else 0),
               "n_keyframes": len(runner._keyframes),
               "deform_M": (len(runner._deform.G)
                            if runner._deform is not None
                            and runner._deform.G is not None else 0)}
        per_frame.append(rec)
        if verbose and (t % 10 == 0 or t == len(frames) - 1):
            print(f"[{tag}] t={t} ego={rec['ego']} tracks={rec['n_tracks']} "
                  f"fg={rec['n_fg']} bg={rec['n_bg']} "
                  f"map={rec['tracked_map']} resid={rec['resid_med_px']} "
                  f"phaseA={phase_a}", flush=True)
    r = runner
    verdicts = Counter(e.get("verdict") for e in r.stage2_log
                       if e.get("kind") == "rigidity")
    seams = Counter(e.get("model") for e in r.stage2_log
                    if e.get("kind") == "seam")
    vreason = Counter(v["reason"] for v in diag["verify"])
    zero_sums = sum(1 for c in diag["channels"] if c["sum"] == 0.0)
    all_none = sum(1 for c in diag["channels"]
                   if all(v is None for v in c["by_channel"].values()))
    out = {
        "tag": tag, "n_frames": len(frames), "seconds": round(time.time() - t0, 1),
        "per_frame": per_frame,
        "counters": {"reasons": dict(r.counters.get("reasons", {})),
                     "anchor_status": dict(r.counters.get("anchor_status", {}))},
        "verify_reasons": dict(vreason),
        "verify_attempts": diag["verify"],
        "channel_sums": {"calls": len(diag["channels"]),
                         "zero_sums": zero_sums,
                         "all_channel_none": all_none},
        "deform_steps": diag["deform"],
        "evidence_totals": r.totals(),
        "evidence_log": [list(map(str, e)) for e in r.evidence.log],
        "evidence_n": len(r.evidence.log),
        "reinit_reasons": list(r.reinit_reasons),
        "stage2": {"verdicts": dict(verdicts), "seams": dict(seams),
                   "splits": len(r.split_log), "split_log": r.split_log,
                   "parts": sorted(r._parts)},
        "stage3": {"scores": dict(r.stage3_scores),
                   "log": r.stage3_log},
        "frame_log_summary": {
            "ego_counts": dict(Counter(f["ego"] for f in per_frame)),
            "tracked_map_frames": sum(1 for f in per_frame if f["tracked_map"]),
            "resid_med_median": float(np.median(
                [f["resid_med_px"] for f in per_frame
                 if f["resid_med_px"] is not None] or [float("nan")])),
            "phaseA_med_median": float(np.median(
                [f["phaseA_med_px"] for f in per_frame
                 if f["phaseA_med_px"] is not None] or [float("nan")]))},
        "buffers": {"keyframes": len(r._keyframes),
                    "child_keyframes": {k: len(v) for k, v in
                                        r.child_keyframes.items()},
                    "deform_M_final": per_frame[-1]["deform_M"] if per_frame else 0,
                    "tracks_map": len(r.tracks._by_pid) if hasattr(r.tracks, "_by_pid") else -1},
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--pattern", default="*.png")
    ap.add_argument("--tag", default="seq")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--perturb", default="none",
                    choices=["none", "jitter", "exposure", "blur", "jpeg",
                             "occlusion", "handheld"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--stage3", action="store_true")
    ap.add_argument("--focal", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = load_frames(a.frames_dir, a.pattern, a.max_frames, a.stride)
    if not frames:
        raise SystemExit(f"no frames in {a.frames_dir} pattern={a.pattern}")
    if a.perturb != "none":
        frames = perturb(frames, a.perturb, a.seed)
    out = run_sequence(frames, a.tag, stage2=a.stage2, stage3=a.stage3,
                       focal=a.focal, seed=a.seed)
    out["perturb"] = a.perturb
    out["seed"] = a.seed
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"tag": a.tag, "frames": out["n_frames"],
                      "ego": out["frame_log_summary"]["ego_counts"],
                      "tracked_map_frames": out["frame_log_summary"]["tracked_map_frames"],
                      "resid_med": out["frame_log_summary"]["resid_med_median"],
                      "anchors": out["counters"]["anchor_status"],
                      "evidence": out["evidence_totals"],
                      "splits": out["stage2"]["splits"],
                      "verify_reasons": out["verify_reasons"]}, default=str))


if __name__ == "__main__":
    main()
