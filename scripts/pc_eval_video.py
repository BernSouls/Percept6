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
cv2.setNumThreads(1)  # [Build Z7a determinism] threaded LK/flow reductions are scheduling-dependent; single-thread for reproducible traces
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
from dataclasses import replace as _dc_replace  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from matching.m70 import dorsal as _DOR  # noqa: E402
from matching.m70 import bundle3d as _B3D  # noqa: E402
from matching.m70 import camera_adapter as _CA  # noqa: E402
from matching.m70.correspondence import match_pair as _match_pair  # noqa: E402
from matching.m70.correspondence import NoCorrespondence as _NoCorr  # noqa: E402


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


def _border_textured(gray, band=12, min_frac=0.25, grad_thresh=60.0):
    """True iff the outer image band carries trackable texture.

    Metric: fraction of border-band pixels whose Sobel gradient
    magnitude exceeds `grad_thresh` on the tracking-normalised gray
    (global std ~40).  Measured [Build U audit]: COIL-20 black
    surround frac60 = 0.10-0.23 (smooth gradient backdrop + object
    reflection only; 72f max measured 0.228); Herz-Jesu street/sky
    frac60 = 0.28-0.44.  Threshold 0.25 sits between the two.
    Intensity std was rejected as the metric: the COIL backdrop
    gradient inflates band std to ~40 despite zero trackable detail.
    Returns (textured, frac60)."""
    h, w = gray.shape[:2]
    b = max(1, min(band, h // 4, w // 4))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    m = np.zeros((h, w), bool)
    m[:b] = m[-b:] = True
    m[:, :b] = m[:, -b:] = True
    frac = float((mag[m] > grad_thresh).mean())
    return frac >= min_frac, frac


def split_bg_fg(prev_xy, cur_xy, ages, wh, bg_disp_px=1.0, seed=0,
                border_textured=None, return_mode=False):
    """Real-input bg/fg split (no oracle mask).

    Static-consensus first (camera-free identity motion): tracks with
    displacement <= bg_disp_px px after >=2 frames, when >=12 of them
    span >=4 image cells.  Otherwise dominant-motion consensus:
    deterministic RANSAC similarity over all age>=2 tracks, inliers
    (<=2px) become the ego witnesses.  Falls back to the static mask
    (possibly empty -> L0 honestly unobservable).

    [Build U Step 1] When the caller supplies border texture info,
    static witnesses are the STRICT zero-motion set (disp <= 0.35px,
    the ego estimator's noise) -- see inline audit.  When the border
    is featureless (`border_textured=False`) and strict consensus is
    insufficient, dominant-motion promotion is REFUSED -- on a
    turntable shot against a black surround the dominant RANSAC
    similarity is the rotating foreground object, and promoting it
    fabricated `ego='moving'` on 50/72 COIL-14 frames.  Returns the
    strict mask (honest unobservable downstream) instead.
    """
    def _ret(mask, mode):
        return (mask, mode) if return_mode else mask

    n = len(prev_xy)
    if n == 0:
        return _ret(np.zeros(0, bool), "empty")
    disp = np.linalg.norm(cur_xy - prev_xy, axis=1)
    aged = np.asarray(ages) >= 2
    static = (disp <= bg_disp_px) & aged
    if border_textured is not None:
        # [Build U Step 1 audit] COIL-14 spurious ego='moving' (50/72
        # in Build T) came mostly from the STATIC set itself: slow
        # rotating-object points (disp<=1px near the axis) pass the
        # static test and their coherent drift fits a 'moving' ego;
        # border-band subsets were strip-concentrated (top backdrop
        # only) and ill-conditioned.  Honest witness definition:
        # tracks consistent with ZERO motion within the ego
        # estimator's own noise (0.35px).  Genuine static-surround
        # tracks pass; slow foreground drift (0.35-1px) does not.
        # Legacy callers (border_textured=None) keep the Build T
        # full-frame static behaviour.
        strict = (disp <= 0.35) & aged
        if strict.sum() >= 12 and _spread_cells(prev_xy[strict], wh) >= 4:
            return _ret(strict, "static_strict")
        if border_textured is False:
            return _ret(strict, "static_strict_featureless")
    elif static.sum() >= 12 and _spread_cells(prev_xy[static], wh) >= 4:
        return _ret(static, "static")
    cand = np.flatnonzero(aged)
    if len(cand) < 12:
        return _ret(static, "static_sparse")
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
        return _ret(static, "static_no_consensus")
    T = fit_similarity_2d(P[best], C[best])
    if T is None:
        return _ret(static, "static_no_consensus")
    s_, R_, t_ = T
    resid = np.linalg.norm(s_ * P @ R_.T + t_ - C, axis=1)
    inl = resid <= 2.0
    mask = np.zeros(n, bool)
    mask[cand[inl]] = True
    if mask.sum() >= 12 and _spread_cells(prev_xy[mask], wh) >= 4:
        return _ret(mask, "dominant")
    return _ret(static, "static_consensus_spread_fail")


# ---------------------------------------------------------- [Build U]
# Real triangulated geometry modes.  Depths fed to the runner come
# ONLY from dorsal.orbit_depth triangulations of real correspondences
# (match_pair at enrollment; LK two-step tracks per step) under
# explicitly-labelled camera models:
#   mode "herz": real calibrated EPFL poses (.png.P), loaded through
#                camera_adapter.CameraTable.from_colmap_txt.
#   mode "ring": COIL-20 turntable ring assumption (5deg steps,
#                stated radius/focal; sign probed, see t-results).
# orbit_depth returns ORTHOGRAPHIC signed depths (px rel. centroid);
# conversion to the runner's metric camera depth uses a scale/shift
# fit: Herz via DLT triangulation under the real P matrices on the
# enrollment pairs; ring via the stated model (a=D, b=+-D/f).


def _rq_from_P(P):
    """P (3x4) -> (K, R_wc, C) with K upper-triangular, det(R)=+1."""
    M = np.asarray(P, float)[:, :3]
    r3 = M[2] / np.linalg.norm(M[2])
    r2 = M[1] - (M[1] @ r3) * r3
    r2 = r2 / np.linalg.norm(r2)
    r1 = np.cross(r2, r3)
    R = np.stack([r1, r2, r3])
    K = M @ R.T
    if float(np.linalg.det(R)) < 0:
        R, K = -R, -K
    C = -np.linalg.solve(M, np.asarray(P, float)[:, 3])
    return K, R, C


def _R_to_quat(R):
    """Rotation matrix -> (qw,qx,qy,qz), COLMAP convention."""
    tr = float(np.trace(R))
    if tr > 0:
        s_ = np.sqrt(tr + 1.0) * 2
        q = (0.25 * s_, (R[2, 1] - R[1, 2]) / s_, (R[0, 2] - R[2, 0]) / s_,
             (R[1, 0] - R[0, 1]) / s_)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s_ = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = ((R[2, 1] - R[1, 2]) / s_, 0.25 * s_,
             (R[0, 1] + R[1, 0]) / s_, (R[0, 2] + R[2, 0]) / s_)
    elif R[1, 1] > R[2, 2]:
        s_ = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 2] - R[2, 0]) / s_, (R[0, 1] + R[1, 0]) / s_,
             0.25 * s_, (R[1, 2] + R[2, 1]) / s_)
    else:
        s_ = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[1, 0] - R[0, 1]) / s_, (R[0, 2] + R[2, 0]) / s_,
             (R[1, 2] + R[2, 1]) / s_, 0.25 * s_)
    q = np.asarray(q, float)
    return tuple(float(v) for v in q / np.linalg.norm(q))


def herz_cameras(p_dir, stems, orig_wh, width=128):
    """Real EPFL Herz-Jesu poses (.png.P) via COLMAP txt + CameraTable.

    Returns dict(R=[R_wc...], C=[...], f=focal@width, P=[P@width...]).
    The COLMAP files are written to a temp dir; poses are then loaded
    back through camera_adapter.from_colmap_txt (Build U spec)."""
    W0, H0 = orig_wh
    sx = width / float(W0)
    h128 = max(1, round(H0 * sx))
    S = np.diag([sx, sx, 1.0])
    Rs, Cs, Ps = [], [], []
    K0 = None
    for stem in stems:
        P = np.loadtxt(Path(p_dir) / f"{stem}.png.P")
        K, R, C = _rq_from_P(P)
        K0 = K if K0 is None else K0
        Rs.append(R); Cs.append(C); Ps.append(S @ P)
    f128 = float(0.5 * (K0[0, 0] + K0[1, 1]) * sx)
    tmp = Path(tempfile.mkdtemp(prefix="herz_colmap_"))
    cam_lines = [f"1 PINHOLE {width} {h128} {K0[0,0]*sx:.6f} {K0[1,1]*sx:.6f} "
                 f"{K0[0,2]*sx:.6f} {K0[1,2]*sx:.6f}"]
    img_lines = []
    for i, stem in enumerate(stems):
        q = _R_to_quat(Rs[i])
        t = -(Rs[i] @ Cs[i])
        img_lines.append(f"{i+1} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} "
                         f"{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} 1 {stem}.png")
        img_lines.append("")
    (tmp / "cameras.txt").write_text("\n".join(cam_lines) + "\n")
    (tmp / "images.txt").write_text("\n".join(img_lines) + "\n")
    table = _CA.CameraTable.from_colmap_txt(str(tmp / "images.txt"),
                                            str(tmp / "cameras.txt"))
    R_out, C_out = [], []
    for stem in stems:
        pose = table[f"{stem}.png"]
        R_out.append(np.asarray(pose.R, float))
        C_out.append(np.asarray(pose.centre, float))
    return {"R": R_out, "C": C_out, "f": f128, "P": Ps, "table_n": len(table)}


def ring_cameras(n, step_deg=5.0, dist=10.0, focal=110.0, sign=1):
    """COIL-20 turntable ring model (stated assumptions, Build U).

    World: origin at object centre, y down, frame0 camera at
    (0,0,-dist) looking +z (R_wc=I, depth=dist to centre).  Camera t
    orbits azimuth sign*step_deg*t about y.  `sign` direction is
    probed empirically (rigidity_err gate), see t-results."""
    Rs, Cs = [], []
    for t in range(n):
        phi = math.radians(sign * step_deg * t)
        c, sn = math.cos(phi), math.sin(phi)
        R = np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]])
        C = np.array([dist * sn, 0.0, -dist * c])
        Rs.append(R); Cs.append(C)
    return {"R": Rs, "C": Cs, "f": float(focal), "P": None}


def _dlt_point(Pa, xa, Pb, xb):
    """Linear triangulation of one correspondence under two P matrices."""
    def row(P, x, y):
        return np.stack([y * P[2] - P[1], P[0] - x * P[2]])
    A = np.vstack([row(Pa, xa[0], xa[1]), row(Pb, xb[0], xb[1])])
    _u, _s, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-12:
        return None
    return X[:3] / X[3]


def _raw_place_maps(frames_sub, tag, tmp_root):
    """Full place maps for the enrollment subset (deterministic ids)."""
    d = Path(tmp_root) / f"{tag}_raw"
    d.mkdir(parents=True, exist_ok=True)
    pms, views = [], []
    for i, fr in enumerate(frames_sub):
        pth = d / f"raw{i}.png"
        Image.fromarray(fr).save(pth)
        view = frontend.load_view(str(pth))
        pm = build_place_map(str(pth), view_id=f"{tag}:raw{i}", object_id=tag,
                             descriptor_version="v2", view_input=view)
        pms.append(pm); views.append(view)
    return pms, views


def enroll_lifted(frames_sub, tag, tmp_root, R_list, Ps_sub=None,
                  ring_dist=None, ring_focal=None, bsign=1.0,
                  sigma_px=1.0, min_sin=0.15):
    """Enroll frame0 with REAL orbit_depth depths fused into frame0.

    Observations: direct pairs (0,j) + sequential pairs (i,i+1)
    reframed to frame0 (bundle3d.reframe_depth) with identity chained
    via match_pair alignments, fused with fuse_chained_points.
    Ortho->metric conversion: DLT fit under real P matrices if given
    (Herz), else ring (a=dist, b=bsign*dist/focal).
    Returns (stored, view0, (a0, b0), diag)."""
    pms, views = _raw_place_maps(frames_sub, tag, tmp_root)
    pm0, view0 = pms[0], views[0]
    n = len(pms)
    aligns = {}
    pair_ij = [(0, j) for j in range(1, n)] + [(i, i + 1) for i in range(1, n - 1)]
    for (i, j) in sorted(set(pair_ij)):
        try:
            aligns[(i, j)] = _match_pair(pms[i], pms[j])["alignment"]
        except Exception:
            aligns[(i, j)] = None
    by_id = [{pl.place_id: pl for pl in pm.places} for pm in pms]
    obs = {}
    n_obs_direct = n_obs_seq = 0
    # direct (0,j) observations (already in frame0 ortho coords)
    direct_z = {}
    for j in range(1, n):
        al = aligns.get((0, j))
        if al is None:
            continue
        try:
            _lift, depths, _meta = _DOR.orbit_depth(
                pms[0], pms[j], al, R_list[0], R_list[j],
                sigma_px=sigma_px, min_sin_angle=min_sin,
                max_rigidity_px=3.0)
        except Exception:
            continue
        direct_z[j] = {d.place_id: d for d in depths if d.observable}
        for d in depths:
            if not d.observable:
                continue
            pl = by_id[0][d.place_id]
            o = _B3D.reframe_observation(
                d.place_id, pl.anchor, pms[0].centroid, d.z, d.sigma_z,
                R_list[0], R_list[0], sigma_px=sigma_px,
                rigidity_err=float(d.rigidity_err or 0.0),
                observable=True, reason=d.reason)
            obs.setdefault(d.place_id, []).append(o)
            n_obs_direct += 1
    # sequential (i,i+1) observations reframed i -> 0, ids chained 0->i
    for i in range(1, n - 1):
        al_seq = aligns.get((i, i + 1))
        al_0i = aligns.get((0, i))
        if al_seq is None or al_0i is None:
            continue
        inv0i = {b: a for a, b in dict(al_0i.pairs).items()}
        try:
            _lift, depths, _meta = _DOR.orbit_depth(
                pms[i], pms[i + 1], al_seq, R_list[i], R_list[i + 1],
                sigma_px=sigma_px, min_sin_angle=min_sin,
                max_rigidity_px=3.0)
        except Exception:
            continue
        for d in depths:
            if not d.observable or d.place_id not in inv0i:
                continue
            pid0 = inv0i[d.place_id]
            pl_i = by_id[i][d.place_id]
            o = _B3D.reframe_depth(d, pl_i.anchor, pms[i].centroid,
                                   R_list[i], R_list[0], sigma_px=sigma_px)
            if not o.observable:
                continue
            obs.setdefault(pid0, []).append(_dc_replace(o, place_id=pid0))
            n_obs_seq += 1
    fused = {}
    for pid, ol in obs.items():
        try:
            pt, cov = _B3D.fuse_chained_points(ol)
        except Exception:
            continue
        fused[pid] = (float(pt[2]), float(np.sqrt(max(float(cov[2][2]), 0.0))))
    # ortho -> metric conversion
    diag = {"n_places0": len(pm0.places), "n_fused": len(fused),
            "n_obs_direct": n_obs_direct, "n_obs_seq": n_obs_seq,
            "X_scene": None}
    if Ps_sub is not None:
        # DLT fit on the widest direct pair with depths
        jfit = max(direct_z.keys(), key=lambda j: len(direct_z[j])) \
            if direct_z else None
        xs, ys_d, pts = [], [], []
        if jfit is not None:
            al = aligns[(0, jfit)]
            pb = by_id[jfit]
            for a_, b_ in dict(al.pairs).items():
                if a_ not in direct_z[jfit]:
                    continue
                X = _dlt_point(Ps_sub[0], by_id[0][a_].anchor,
                               Ps_sub[jfit], pb[b_].anchor)
                if X is None:
                    continue
                xs.append(float(direct_z[jfit][a_].z)); pts.append(X)
        a0 = b0 = None
        X_scene = None
        if pts:
            _K, _R0, C0 = _rq_from_P(Ps_sub[0])
            xs_arr = np.array(xs, float)
            zs_arr = np.array([float(R_list[0][2] @ (_X - C0)) for _X in pts])
            # robust two-pass linear fit Z = a + b*z_ortho
            m = np.isfinite(xs_arr) & np.isfinite(zs_arr)
            if m.sum() >= 8:
                cf = np.polyfit(xs_arr[m], zs_arr[m], 1)
                r = zs_arr[m] - np.polyval(cf, xs_arr[m])
                keep = np.abs(r) < max(3.0 * (np.std(r) + 1e-9), 1e-9)
                idx = np.flatnonzero(m)[keep]
                if len(idx) >= 8:
                    cf = np.polyfit(xs_arr[idx], zs_arr[idx], 1)
                    X_scene = tuple(float(v) for v in
                                    np.median(np.array(pts)[idx], axis=0))
                a0, b0 = float(cf[1]), float(cf[0])
                diag.update({"fit_j": int(jfit), "fit_n": int(m.sum()),
                             "fit_a": a0, "fit_b": b0})
        if a0 is None:
            raise RuntimeError("DLT ortho->metric fit failed (no pairs)")
        diag["X_scene"] = X_scene
    else:
        a0 = float(ring_dist)
        b0 = float(bsign) * float(ring_dist) / float(ring_focal)
    lifted_places = []
    n_lifted = 0
    stored_vid = f"{tag}:stored"
    for pl in pm0.places:
        if pl.place_id in fused:
            z_o, s_o = fused[pl.place_id]
            z_m = a0 + b0 * z_o
            if np.isfinite(z_m) and z_m > 0.25 * a0:
                lifted_places.append(_dc_replace(
                    pl, view_id=stored_vid, z=float(z_m),
                    sigma_z=float(abs(b0) * s_o), observable_z=True))
                n_lifted += 1
                continue
        lifted_places.append(_dc_replace(pl, view_id=stored_vid))
    diag["n_lifted"] = n_lifted
    pm0_lifted = _dc_replace(pm0, view_id=stored_vid,
                             places=tuple(lifted_places))
    geoms0 = build_channel_geometries(pm0_lifted, str(
        Path(tmp_root) / f"{tag}_raw" / "raw0.png"),
        view_fields=view0.fields)
    stored = StoredObject(tag, (ViewGraph(pm0_lifted, geoms0),))
    return stored, view0, (float(a0), float(b0)), diag


def _conv_for_frame(conv0, C_t, X_scene, ring_dist):
    a_t = float(np.linalg.norm(np.asarray(C_t, float) - np.asarray(X_scene, float))) \
        if X_scene is not None else float(ring_dist)
    return a_t, float(conv0[1] * a_t / conv0[0])


def _synth_map_b(pm_prev, pos_prev, pos_next, match_tol=3.0,
                 view_id="synth_next"):
    """Synthetic next-epoch map for orbit_depth (extracted [Build V]
    from compute_step_depths so the centroid/depth bias can be
    gated directly).

    Correspondences: pm_prev anchor -> nearest LK track position at
    the anchor epoch (pos_prev) -> same track at the other epoch
    (pos_next).  The synthetic map carries ALL pm_prev places:
    matched anchors at their real tracked positions, unmatched
    anchors similarity-predicted from the matched fit -- so its
    centroid is the full-map corresponding origin, not a biased
    matched-subset centroid (Build U measured ~20px origin offset
    -> median rigidity err 11.4px with the subset centroid).
    Alignment pairs include ONLY actually-matched places: the
    similarity-filled anchors set the origin but are never
    triangulated (no fabricated pins).

    Returns (synth_b | None, pairs, match_of, sim)."""
    if not pos_prev or not pos_next or pm_prev is None:
        return None, [], {}, None
    ids_prev = list(pos_prev.keys())
    Pprev = np.array([pos_prev[i] for i in ids_prev], float)
    match_of = {}
    for pl in pm_prev.places:
        d2 = np.linalg.norm(Pprev - np.asarray(pl.anchor, float), axis=1)
        k = int(np.argmin(d2))
        if float(d2[k]) > match_tol:
            continue
        tid = ids_prev[k]
        if tid in pos_next:
            match_of[pl.place_id] = tid
    if len(match_of) < 4:
        return None, [], match_of, None
    _mp = np.array([pos_prev[match_of[pid]] for pid in match_of], float)
    _mc = np.array([pos_next[match_of[pid]] for pid in match_of], float)
    _sim = fit_similarity_2d(_mp, _mc)
    syn_places, syn_reads, pairs = [], [], []
    for pl, rd in zip(pm_prev.places, pm_prev.readouts):
        syn_id = f"syn:{pl.place_id}"
        if pl.place_id in match_of:
            b_xy = tuple(map(float, pos_next[match_of[pl.place_id]]))
            pairs.append((pl.place_id, syn_id))
        elif _sim is not None:
            _s, _R, _t = _sim
            b_xy = tuple(map(float, _s * (_R @ np.asarray(pl.anchor, float)) + _t))
        else:
            continue
        syn_places.append(_dc_replace(pl, place_id=syn_id, view_id=view_id,
                                      anchor=b_xy))
        syn_reads.append(_dc_replace(rd, place_id=syn_id))
    if not syn_places:
        return None, [], match_of, _sim
    cent_b = tuple(float(v) for v in np.mean(
        np.array([pl.anchor for pl in syn_places], float), axis=0))
    synth_b = _dc_replace(pm_prev, view_id=view_id,
                          places=tuple(syn_places), readouts=tuple(syn_reads),
                          centroid=cent_b)
    return synth_b, pairs, match_of, _sim


def compute_step_depths(pm_prev, pos_prev, pos_next, R_prev, R_next,
                        a_t, b_t, sigma_px=1.0, match_tol=3.0):
    """Real per-step depths for pm_prev places via orbit_depth.

    Correspondences: pm_prev anchor -> nearest LK track position at
    t-1 (pos_prev) -> same track at t2 (pos_next).  Synthetic map_b
    carries the t2 anchors; orbit_depth solves ortho depths in the
    pm_prev frame; converted to metric (a_t, b_t).  Returns
    (depths, diag) with per-place honest abstentions dropped."""
    if not pos_prev or not pos_next or pm_prev is None:
        return [], {"n_places": 0, "n_matched": 0, "n_observable": 0}
    synth_b, pairs, match_of, _sim = _synth_map_b(
        pm_prev, pos_prev, pos_next, match_tol=match_tol)
    diag = {"n_places": len(pm_prev.places), "n_matched": len(match_of),
            "n_observable": 0}
    if synth_b is None:
        return [], diag
    alignment = _NS(pairs=pairs, scale_x=1.0, scale_y=1.0)
    try:
        # min_sin 0.10 (driver parameter, production default 0.15
        # untouched): admits Herz adjacent pairs down to ~5.7deg
        # (last-frame fallback where no t+1 exists) while COIL 5deg
        # steps (sin 0.087) still abstain honestly -- two-step pairs
        # (sin 0.174) carry the load there.  sigma_z grows as 1/sin
        # either way, so no gate is silently loosened.
        _lift, depths, _meta = _DOR.orbit_depth(
            pm_prev, synth_b, alignment, R_prev, R_next,
            sigma_px=sigma_px, min_sin_angle=0.10, max_rigidity_px=3.0)
    except Exception:
        return [], diag
    out = []
    for d in depths:
        if not d.observable:
            continue
        z_m = a_t + b_t * float(d.z)
        if not np.isfinite(z_m) or z_m <= 0.25 * a_t:
            continue
        out.append(_DOR.Depth(d.place_id, z=float(z_m),
                              sigma_z=float(abs(b_t) * float(d.sigma_z)),
                              rigidity_err=float(d.rigidity_err or 0.0),
                              observable=True, reason="ok",
                              frame_view_id=pm_prev.view_id))
    diag["n_observable"] = len(out)
    return out, diag


def enroll(frames, tag, tmp_root, *, coverage_fill=False,
           typed_structure=False, additive_first=False,
           colour_step_mode="legacy"):
    """Stored object from frame 0 (no depth lift: observable_z False)."""
    d = Path(tmp_root) / tag
    d.mkdir(parents=True, exist_ok=True)
    p0 = d / "frame0.png"
    Image.fromarray(frames[0]).save(p0)
    view = frontend.load_view(str(p0))
    pm0 = build_place_map(str(p0), view_id="stored:0", object_id=tag,
                          descriptor_version="v2", view_input=view,
                          coverage_fill=bool(coverage_fill))
    geoms0 = build_channel_geometries(pm0, str(p0), view_fields=view.fields,
                                      typed_structure=bool(typed_structure),
                                      additive_first=bool(additive_first),
                                      colour_step_mode=colour_step_mode)
    stored = StoredObject(tag, (ViewGraph(pm0, geoms0),))
    return stored, view


def run_sequence(frames, tag, *, stage2=False, stage3=False, focal=None,
                 seed=0, bg_disp_px=1.0, verbose=True, geom=None,
                 extra_frames=None, extra_tag=None, lift_idx=(0, 1, 2, 3),
                 causal=False):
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
                    diag=diag, geom=geom, extra_frames=extra_frames,
                    extra_tag=extra_tag, lift_idx=lift_idx, causal=causal)
    finally:
        R.Stage1Runner._verify_staged = _vs
        R._unified_channel_sum = _cu
        DeformGraph.step = _dg


def _run(frames, tag, *, stage2, stage3, focal, seed, bg_disp_px, verbose,
         diag, geom=None, extra_frames=None, extra_tag=None,
         lift_idx=(0, 1, 2, 3), causal=False):
    from collections import Counter
    tmp_root = tempfile.mkdtemp(prefix="pc_eval_video_")
    lift_diag = {}
    convs = None
    if geom is not None:
        sub = [frames[i] for i in lift_idx]
        R_sub = [geom["R"][i] for i in lift_idx]
        P_sub = [geom["P"][i] for i in lift_idx] if geom.get("P") else None
        stored, view0, conv0, lift_diag = enroll_lifted(
            sub, tag, tmp_root, R_sub, Ps_sub=P_sub,
            ring_dist=geom.get("ring_dist"), ring_focal=geom.get("ring_focal"),
            bsign=geom.get("bsign", 1.0))
        stores = [stored]
        if extra_frames is not None:
            esub = [extra_frames[i] for i in lift_idx]
            estored, _eview, _econv, ediag = enroll_lifted(
                esub, extra_tag or "extra", tmp_root, R_sub,
                Ps_sub=None, ring_dist=geom.get("ring_dist"),
                ring_focal=geom.get("ring_focal"),
                bsign=geom.get("bsign", 1.0))
            stores.append(estored)
            lift_diag["extra"] = ediag
        X_scene = lift_diag.get("X_scene")
        convs = [_conv_for_frame(conv0, geom["C"][t], X_scene,
                                 geom.get("ring_dist"))
                 for t in range(len(frames))]
        lift_diag["conv0"] = conv0
    else:
        stored, view0 = enroll(frames, tag, tmp_root)
        stores = [stored]
    runner = Stage1Runner(stores, llr_profile=harness_profile(),
                          focal_px=focal, enable_stage2=stage2,
                          enable_stage3=stage3)
    tracker = LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    # Tracking-only photometric normalisation (see _track_gray).
    # The frames handed to the runner/enrollment are NOT altered.
    grays = [_track_gray(f) for f in frames]
    # [Build U] tracker pre-pass for all frames (independent of the
    # runner): per-step tracks + per-frame position snapshots enable
    # two-step (t-1 -> t+1) triangulation correspondences.
    tracks_by_t = [None] * len(frames)
    pos_hist = [dict(tracker.pos)]
    for _tt in range(1, len(frames)):
        tracks_by_t[_tt] = tracker.step(grays[_tt - 1], grays[_tt])
        pos_hist.append(dict(tracker.pos))
    per_frame = []
    t0 = time.time()
    for t, fr in enumerate(frames):
        split_mode, _bt, _bstd = "init", None, None  # _bstd = border grad frac
        if t == 0:
            ids = sorted(tracker.pos)[:0]
            prev_xy = cur_xy = np.zeros((0, 2))
            bg_mask = np.zeros(0, bool)
            fg_ids = []
        else:
            ids, prev_xy, cur_xy, ages = tracks_by_t[t]
            wh = (fr.shape[1], fr.shape[0])
            _bt, _bstd = _border_textured(grays[t])
            if len(ids):
                bg_mask, split_mode = split_bg_fg(
                    prev_xy, cur_xy, ages, wh, bg_disp_px=bg_disp_px,
                    seed=seed + t, border_textured=_bt, return_mode=True)
            else:
                bg_mask, split_mode = np.zeros(0, bool), "empty"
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
        depths = None
        depth_diag = {}
        R_cam_part = c_cam = ref_dist = None
        if geom is not None:
            R_cam_part = geom["R"][t]
            C_t = np.asarray(geom["C"][t], float)
            c_cam = R_cam_part @ (-C_t)
            ref_dist = float(np.linalg.norm(C_t))
            if t >= 1 and runner.current_map is not None:
                # [Build V] --causal: (t-1 -> t-2) past pair instead
                # of the (t-1 -> t+1) look-ahead.  Same anchor epoch
                # (t-1 map + convs[t-1]); the other view is the past
                # frame t-2.  t=1 abstains (no past pair exists).
                t2 = (t - 2) if causal else min(t + 1, len(frames) - 1)
                if t2 >= 0 and t2 != t - 1:
                    a_t, b_t = convs[t - 1]
                    depths, depth_diag = compute_step_depths(
                        runner.current_map, pos_hist[t - 1], pos_hist[t2],
                        geom["R"][t - 1], geom["R"][t2], a_t, b_t)
        runner.step_frame(
            image=fr, prev_xy=prev_xy, cur_xy=cur_xy, bg_mask=bg_mask,
            tracked_ids=fg_ids, view_id=f"tracked:{t}", object_id=tag,
            depths=depths,
            prev_graph=view0.graph if t == 0 else None,
            fg_mask=None, R_cam_part=R_cam_part, c_cam=c_cam,
            ref_dist=ref_dist,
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
               "split_mode": split_mode, "border_textured": _bt,
               "border_grad_frac": _bstd,
               "n_places": (len(pm.places) if pm is not None else 0),
               "n_keyframes": len(runner._keyframes),
               "n_depths": len(depths) if depths else 0,
               "depth_matched": depth_diag.get("n_matched", 0),
               "depth_observable": depth_diag.get("n_observable", 0),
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
        # [Build W] full history: archived (pre-reinit) segments +
        # the live segment, partitioned exactly once.
        "evidence_log": [list(map(str, e)) for e in
                         (r.evidence.archive + r.evidence.log)],
        "evidence_n": r.evidence.n_total,
        "reinit_reasons": list(r.reinit_reasons),
        "stage2": {"verdicts": dict(verdicts), "seams": dict(seams),
                   "splits": len(r.split_log), "split_log": r.split_log,
                   "parts": sorted(r._parts), "log": r.stage2_log},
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
        "mode": (geom.get("mode", "geom") if geom is not None else "none"),
        "causal": bool(causal),
        "lift_diag": lift_diag,
        "n_depths_total": sum(f.get("n_depths", 0) for f in per_frame),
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
    ap.add_argument("--mode", default="none", choices=["none", "herz", "ring"],
                    help="none=Build T camera-free; herz=real calibrated "
                         "EPFL poses via COLMAP/CameraTable; "
                         "ring=COIL turntable ring model")
    ap.add_argument("--herz-dir", default=None,
                    help="dir containing <stem>.png.P (herz mode)")
    ap.add_argument("--ring-sign", type=int, default=1, choices=[1, -1])
    ap.add_argument("--ring-focal", type=float, default=110.0,
                    help="assumed COIL focal px@128 (relief scale probe)")
    ap.add_argument("--causal", action="store_true",
                    help="use (t-1 -> t-2) past-pair depths instead of "
                         "the (t-1 -> t+1) look-ahead [Build V]")
    ap.add_argument("--ring-bsign", type=int, default=1, choices=[1, -1],
                    help="ortho->metric depth sign (ring mode, probed)")
    ap.add_argument("--extra-frames-dir", default=None)
    ap.add_argument("--extra-pattern", default="*.png")
    ap.add_argument("--extra-tag", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = load_frames(a.frames_dir, a.pattern, a.max_frames, a.stride)
    if not frames:
        raise SystemExit(f"no frames in {a.frames_dir} pattern={a.pattern}")
    geom = None
    focal_run = a.focal
    extra_frames = None
    if a.mode == "herz":
        paths = sorted(Path(a.frames_dir).glob(a.pattern))
        if a.stride > 1:
            paths = paths[::a.stride]
        if a.max_frames:
            paths = paths[:a.max_frames]
        stems = [pth.name[:-4] if pth.name.endswith(".png") else pth.stem
                 for pth in paths]
        with Image.open(paths[0]) as im0:
            orig_wh = im0.size
        caminfo = herz_cameras(a.herz_dir, stems, orig_wh)
        geom = {"R": caminfo["R"], "C": caminfo["C"], "f": caminfo["f"],
                "P": caminfo["P"], "mode": "herz-real-calibrated-3D",
                "ring_dist": None, "ring_focal": caminfo["f"], "bsign": 1.0}
        focal_run = caminfo["f"]
    elif a.mode == "ring":
        caminfo = ring_cameras(len(frames), sign=a.ring_sign,
                               focal=a.ring_focal)
        geom = {"R": caminfo["R"], "C": caminfo["C"], "f": caminfo["f"],
                "P": None, "mode": "ring-real-turntable-5deg",
                "ring_dist": 10.0, "ring_focal": caminfo["f"],
                "bsign": float(a.ring_bsign)}
        focal_run = caminfo["f"]
    if a.extra_frames_dir:
        extra_frames = load_frames(a.extra_frames_dir, a.extra_pattern,
                                   a.max_frames, a.stride)
    if a.perturb != "none":
        frames = perturb(frames, a.perturb, a.seed)
    out = run_sequence(frames, a.tag, stage2=a.stage2, stage3=a.stage3,
                       focal=focal_run, seed=a.seed, geom=geom,
                       extra_frames=extra_frames, extra_tag=a.extra_tag,
                       causal=a.causal)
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
                      "mode": out.get("mode"),
                      "n_depths": out.get("n_depths_total"),
                      "lift": {k: out.get("lift_diag", {}).get(k)
                               for k in ("n_places0", "n_lifted", "fit_a", "fit_b")},
                      "stage2_verdicts": out["stage2"]["verdicts"],
                      "verify_reasons": out["verify_reasons"]}, default=str))


if __name__ == "__main__":
    main()
