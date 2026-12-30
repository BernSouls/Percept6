### `scripts/pc_eval_video.py:1-1000`

```python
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
from p6ext.fg_split import _spread_cells, split_bg_fg  # noqa: E402,F401  [Z9 Part 2] moved; re-exported for harness compatibility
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
                             descriptor_version="v1", view_input=view)  # [Part 3] was "v2"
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


def enroll(frames, tag, tmp_root, *, coverage_fill=True):  # [Part 4] sole path
    """Stored object from frame 0 (no depth lift: observable_z False)."""
    d = Path(tmp_root) / tag
    d.mkdir(parents=True, exist_ok=True)
    p0 = d / "frame0.png"
    Image.fromarray(frames[0]).save(p0)
    view = frontend.load_view(str(p0))
    pm0 = build_place_map(str(p0), view_id="stored:0", object_id=tag,
                          descriptor_version="v1", view_input=view,  # [Part 3] was "v2"
                          coverage_fill=bool(coverage_fill))
    geoms0 = build_channel_geometries(pm0, str(p0), view_fields=view.fields)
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
            if isinstance(split_mode, str) and split_mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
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

```

### `scripts/pc_eval_w_trackA_bonn.py:1-609`

```python
"""Track A: Bonn RGB-D Dynamic (balloon) -- corrected real calibrated RGB-D eval.

Fixes applied (no production edits, no downloads):
  1. prev_graph=view0.graph if t==0 else None passed in ALL runner steps;
     assert runner._prev_graph is not None after t=0.
  2. Bonn's official T_m / T_ROS / T_0 transform applied (compute_global_transformation.py
     convention); T_m's ~1.0593 scale removed via SVD orthonormalisation (det=+1).
     Static-room depth reprojection pixel error verified (median < 2px) on
     consecutive stride=20 pairs BEFORE running Percept6; BOTH R and R.T tested.
  3. OLS coefficients fixed: G = intercept + slope * z.
  4. Silent (a0<=0 or b0<=0) -> (2.0,1.0) fallback REMOVED; raw DLT a0,b0,r2 printed.
  5. 4-case diagnostic (a) orbit_depth current R / (b) orbit_depth R.T /
     (c) calibrated pinhole DLT [R|t] control reported side by side.
     Runner also reports ego under strict 0.35px gate AND with known-pose override
     so depths/verify_cloud/Stage-2/Stage-3/Evidence actually run on Bonn.
No production code touched; datasets untouched.
"""
from __future__ import annotations

import argparse, json, math, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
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
import p6ext.deform as _defmod
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile

T_m = np.array([[1.0157,0.1828,-0.2389,0.0113],[0.0009,-0.8431,-0.6413,-0.0098],[-0.3009,0.6147,-0.8085,0.0111],[0,0,0,1.0]],float)
T_ROS=np.array([[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1.0]],float)
FX,FY=542.822841,542.576870; CX,CY=315.593520,237.756098
DIST=np.array([0.039903,-0.099343,-0.000730,-0.000144,0.0],float)

def _quat_to_R(qx,qy,qz,qw):
    x,y,z,w=qx,qy,qz,qw
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]],float)
def _nearest(ts,lst): return min(lst,key=lambda r:abs(r[0]-ts))
def _load_assoc(p):
    rows=[]
    for line in Path(p).read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); rows.append((float(tok[0]),tok[1]))
    return rows

def load_bonn(stride,max_frames=0):
    seq=Path("E:/Percept6/percept7/dataset/rgbd_bonn_balloon")
    rgb=_load_assoc(seq/"rgb.txt"); dep=_load_assoc(seq/"depth.txt")
    gt=[]
    for line in (seq/"groundtruth.txt").read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); gt.append((float(tok[0]),[float(v) for v in tok[1:]]))
    if stride>1: rgb=rgb[::stride]
    if max_frames: rgb=rgb[:max_frames]
    frames=[];recs=[];depth_m=[];first_wh=None
    for ts,name in rgb:
        gts=_nearest(ts,gt); v=gts[1]
        # T_0 = first GT pose; T_g = T_ROS^-1 T_0 T_ROS T_m
        frames.append(None); recs.append(None); depth_m.append(None)  # placeholder
    # rebuild properly below with T0 from first row
    return frames,recs,depth_m

def build_poses(gt_rows, rgb_ts):
    """T_0 = first groundtruth row; T_g = T_ROS^-1 @ T_0 @ T_ROS @ T_m."""
    T0=np.eye(4)
    v0=gt_rows[0][1]
    T0[:3,:3]=_quat_to_R(*v0[3:]); T0[:3,3]=v0[:3]
    S_SCALE=float(np.mean(np.linalg.norm(T_m[:3,:3],axis=1)))
    out=[]
    for ts in rgb_ts:
        gts=_nearest(ts,gt_rows); v=gts[1]
        Tg=np.linalg.inv(T_ROS)@T0@T_ROS@T_m
        R_raw=Tg[:3,:3]/S_SCALE
        U,_,Vt=np.linalg.svd(R_raw); R=U@Vt
        if float(np.linalg.det(R))<0: U[:,-1]*=-1; R=U@Vt
        C=np.asarray(v[:3],float)/S_SCALE
        out.append(NS(R_wc=R,C=C))
    return out

def _slerp_q(q0,q1,alpha):
    q0=np.asarray(q0,float); q1=np.asarray(q1,float)
    n0=np.linalg.norm(q0); n1=np.linalg.norm(q1)
    if n0<=0 or n1<=0: return q0
    q0=q0/n0; q1=q1/n1
    d=float(np.dot(q0,q1))
    if d<0: q1=-q1; d=-d
    if d>0.9995:
        q=q0+alpha*(q1-q0); return q/np.linalg.norm(q)
    th=np.arccos(min(1.0,d)); s=np.sin(th)
    return (np.sin((1-alpha)*th)*q0+np.sin(alpha*th)*q1)/s

def _interp_gt(ts,gt):
    # [Build Y] GT pose at ts: linear-in-t translation + quaternion
    # SLERP between bracketing rows (max gap 0.05 s); nearest-row
    # fallback outside the track or across a larger gap.  (Was:
    # nearest row only -- up to half a MoCap sample period of pose
    # error, silently, on every frame.)
    if ts<=gt[0][0] or ts>=gt[-1][0]:
        return list(_nearest(ts,gt)[1])
    lo=max(i for i,(t,_v) in enumerate(gt) if t<=ts)
    hi=lo+1
    if hi>=len(gt): return list(gt[lo][1])
    t0,v0=gt[lo]; t1,v1=gt[hi]
    if t1-t0>0.05 or t1<=t0:
        return list(_nearest(ts,gt)[1])
    a=(ts-t0)/(t1-t0)
    out=[v0[i]+a*(v1[i]-v0[i]) for i in range(3)]
    out+=list(_slerp_q(v0[3:],v1[3:],a))
    return out

def load_bonn_full(stride,max_frames=0,width=128,seq_dir=None):
    seq=Path(seq_dir) if seq_dir else Path("E:/Percept6/percept7/dataset/rgbd_bonn_balloon")
    rgb=_load_assoc(seq/"rgb.txt"); dep=_load_assoc(seq/"depth.txt")
    gt=[]
    for line in (seq/"groundtruth.txt").read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); gt.append((float(tok[0]),[float(v) for v in tok[1:]]))
    if stride>1: rgb=rgb[::stride]
    if max_frames: rgb=rgb[:max_frames]
    frames=[];recs=[];depth_m=[];first_wh=None
    # [Build X] per-frame GT pose (was: frame-0-frozen T0 + R_cw stored
    # as R_wc + raw v[:3] as C, which froze every pose to frame 0 and
    # made orbit_depth see zero rotation). T_wc = T_ROS @ T_gt @ T_ROS
    # @ Polar(T_m); R_wc = T_wc[:3,:3].T (world->cam), C = T_wc[:3,3].
    _Um,_Sm,_Vtm=np.linalg.svd(T_m[:3,:3])
    _Tm=np.eye(4); _Tm[:3,:3]=_Um@_Vtm
    if float(np.linalg.det(_Tm[:3,:3]))<0:
        _Um[:,-1]*=-1; _Tm[:3,:3]=_Um@_Vtm
    _Tm[:3,3]=T_m[:3,3]/float(np.mean(_Sm))
    K640=np.array([[FX,0,CX],[0,FY,CY],[0,0,1]],float)
    _dmaps={}
    def _depth_maps(w0,h0):
        if (w0,h0) not in _dmaps:
            _dmaps[(w0,h0)]=cv2.initUndistortRectifyMap(K640,DIST,None,K640,(w0,h0),cv2.CV_32FC1)
        return _dmaps[(w0,h0)]
    sx=float(width)/640.0
    for ts,name in rgb:
        v=_interp_gt(ts,gt)  # [Build Y] interpolated GT (was nearest)
        T_gt=np.eye(4); T_gt[:3,:3]=_quat_to_R(*v[3:]); T_gt[:3,3]=v[:3]
        T_wc=T_ROS@T_gt@T_ROS@_Tm
        R=np.asarray(T_wc[:3,:3].T,float); C=np.asarray(T_wc[:3,3],float)
        im=Image.open(seq/name).convert("RGB")
        if first_wh is None: first_wh=im.size
        W0,H0=im.size; sx=float(width)/float(W0); h=max(1,round(H0*sx))
        # [Build Y] undistort at FULL res BEFORE downscaling (was:
        # PIL-bilinear resize to 128 first, then undistort with the
        # scaled K -- ~0.4px centre mismatch vs CX*sx; depth was
        # NEAREST-resized and NEVER undistorted, up to ~0.74px
        # radial shift at 128px).  --width is now honoured here
        # (was hardcoded 128 regardless of the CLI flag).
        rgb_u=cv2.undistort(np.asarray(im,np.uint8),K640,DIST)
        fr=cv2.resize(rgb_u,(int(width),h),interpolation=cv2.INTER_LINEAR) \
            if (int(width),h)!=(W0,H0) else rgb_u
        frames.append(fr)
        recs.append(NS(R_wc=R,C=C))
        dts=_nearest(ts,dep); dimg=np.asarray(Image.open(seq/dts[1]))
        mx,my=_depth_maps(W0,H0)
        dep_u=cv2.remap(dimg,mx,my,cv2.INTER_NEAREST,borderValue=0)
        dep_s=cv2.resize(dep_u,(int(width),h),interpolation=cv2.INTER_NEAREST) \
            if (int(width),h)!=(W0,H0) else dep_u
        depth_m.append(dep_s.astype(np.float32)/5000.0)
    K=np.array([[FX*sx,0,CX*sx],[0,FY*sx,CY*sx],[0,0,1]],float)
    return frames,recs,depth_m,K,first_wh

PNG_CACHE=Path(tempfile.mkdtemp(prefix="bonn_trackA_png"))
def build_pm(fr,i,tag):
    p=PNG_CACHE/f"{tag}_{i}.png"
    if not p.exists(): Image.fromarray(fr.astype(np.uint8)).save(p)
    view=frontend.load_view(str(p))
    pm=build_place_map(str(p),view_id=f"{tag}:{i}",object_id=tag,
                       descriptor_version="v1",view_input=view)  # [Part 3] was "v2"
    return pm,view

def dlt_depth(P_a,P_b,x_a,x_b):
    """Two-view DLT triangulation. [Build Y] returns BOTH cameras'
    residuals and depths in a dict {X, ra, rb, rmax, za, zb} (was:
    one-sided -- resid vs x_a only, ignoring P_b -- so a point
    consistent in A but garbage in B, z<0 or z>1000m, passed with
    resid~0 and poisoned every downstream statistic)."""
    def row(P,x,y): return np.stack([y*P[2]-P[1], P[0]-x*P[2]])
    A=np.vstack([row(P_a,x_a[0],x_a[1]),row(P_b,x_b[0],x_b[1])])
    _,_,Vt=np.linalg.svd(A)
    X=Vt[-1]
    if abs(X[3])<1e-12: return None
    X=X[:3]/X[3]
    Xh=np.append(X,1.0)
    out={"X":X}
    for tag,P,x in (("a",P_a,x_a),("b",P_b,x_b)):
        xc=P@Xh
        if abs(xc[2])<1e-9: return None
        x_hat=np.array([xc[0]/xc[2],xc[1]/xc[2]])
        out["r"+tag]=float(np.linalg.norm(x_hat-np.asarray(x,float)))
        out["z"+tag]=float(xc[2])
    out["rmax"]=max(out["ra"],out["rb"])
    return out

def _dlt_ok(d,max_px=2.0,zmin=0.5,zmax=6.0):
    # [Build Y] both-camera gate: in-range positive depth in BOTH
    # views AND two-sided reprojection < max_px (px at working
    # width).  Audit stress test: unfiltered DLT r2~0.008 on
    # synthetic Bonn-like pairs; this gate recovers r2~0.56 on the
    # identical points.  (An outlier displaced ALONG the epipolar
    # line can still pass rmax -- the z-range gate in both views
    # is what catches those.)
    return (d is not None and zmin<d["za"]<zmax and zmin<d["zb"]<zmax
            and d["rmax"]<max_px)

def reprojection_check(pms,recs,K,stride):
    """Verify static-room depth reprojection pixel error on stride pairs.
    Test R (current) and R.T; report median px err for each.
    [Build Y] scope unified with case_diagnostic (ALL consecutive
    pairs 1..n; was 1..5 only, so the two diagnostics disagreed by
    construction: p90 17.02px over t=1..5 vs 34.61px over t=1..n on
    the same run) and residuals are two-sided (max over both
    cameras) with the both-camera-gated subset (_dlt_ok) reported
    alongside the raw set.  Pairs are unmasked PlaceMap matches
    over a dynamic scene, so the raw p90 mixes moving-object
    mismatches into the "static-room" number -- read median_px /
    inlier_lt2_pct / gated_pct for the static-room claim."""
    results={}
    for label,R_fn in (("R_current",lambda R:R),("R_T",lambda R:R.T)):
        errs=[];gated=[];n=0
        for t in range(1,len(pms)):
            pm_a,_=pms[t-1]; pm_b,_=pms[t]
            try: al=_match_pair(pm_a,pm_b)["alignment"]
            except Exception: continue
            if al is None: continue
            pairs=dict(al.pairs)
            Pa=K@np.hstack([R_fn(recs[t-1].R_wc),(-R_fn(recs[t-1].R_wc)@recs[t-1].C).reshape(3,1)])
            Pb=K@np.hstack([R_fn(recs[t].R_wc),(-R_fn(recs[t].R_wc)@recs[t].C).reshape(3,1)])
            by_a={pl.place_id:pl for pl in pm_a.places}; by_b={pl.place_id:pl for pl in pm_b.places}
            for pid_a,pid_b in pairs.items():
                if pid_a not in by_a or pid_b not in by_b: continue
                r=dlt_depth(Pa,Pb,by_a[pid_a].anchor,by_b[pid_b].anchor)
                if r:
                    errs.append(r["rmax"]); n+=1
                    if _dlt_ok(r): gated.append(r["rmax"])
        if errs:
            e=np.array(errs)
            results[label]={"n":n,"median_px":float(np.median(e)),"p90_px":float(np.percentile(e,90)),
                            "inlier_lt2_pct":100.0*float((e<2.0).sum())/len(e),
                            "n_gated":len(gated),
                            "gated_pct":100.0*len(gated)/max(1,len(errs))}
        else:
            results[label]={"n":0}
    return results

def case_diagnostic(pms,recs,depth_m,K):
    """4-case diagnostic on same matched pairs."""
    n=len(pms); case_a=[];case_b=[];case_c=[];c_reproj=[]
    R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
    for t in range(1,n):
        pm_a,_=pms[t-1]; pm_b,_=pms[t]
        try: al=_match_pair(pm_a,pm_b)["alignment"]
        except Exception: continue
        if al is None: continue
        pairs=dict(al.pairs)
        try:
            _lift,da,_=_DOR.orbit_depth(pm_a,pm_b,al,R_list[t-1],R_list[t],
                                        sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
        except Exception: da=[]
        try:
            _lift,db,_=_DOR.orbit_depth(pm_a,pm_b,al,R_list[t-1].T,R_list[t].T,
                                        sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
        except Exception: db=[]
        da={d.place_id:d for d in da if d.observable}
        db={d.place_id:d for d in db if d.observable}
        def Pmat(R,C): return K@np.hstack([R,(-R@C).reshape(3,1)])
        Pa=Pmat(R_list[t-1],C_list[t-1]); Pb=Pmat(R_list[t],C_list[t])
        by_a={pl.place_id:pl for pl in pm_a.places}; by_b={pl.place_id:pl for pl in pm_b.places}
        Ht,Wt=depth_m[t-1].shape
        for pid_a,pid_b in pairs.items():
            if pid_a not in by_a or pid_b not in by_b: continue
            pl_a=by_a[pid_a]; x_a=pl_a.anchor; x_b=by_b[pid_b].anchor
            ui,vi=int(round(x_a[0])),int(round(x_a[1]))
            if not(0<=ui<Wt and 0<=vi<Ht): continue
            g=float(depth_m[t-1][vi,ui])
            if not np.isfinite(g) or g<=0: continue
            if pid_a in da: case_a.append((float(da[pid_a].z),g))
            if pid_a in db: case_b.append((float(db[pid_a].z),g))
            r=dlt_depth(Pa,Pb,x_a,x_b)
            if r: c_raw+=1
            # [Build Y] case (c) counts only both-camera-gated
            # triangulations (was: every finite DLT result, incl.
            # z<0, z>1000m and 40px-residual outliers, flowed into
            # the correlation -- the r2=0.0027 false NO-GO).
            # r["za"] is the cam-a depth == old R[2]@(X-C) form.
            if _dlt_ok(r):
                case_c.append((float(r["za"]),g)); c_reproj.append(r["rmax"])
    def stats(name,vals,is_px):
        if len(vals)<8: print(f"{name}: n={len(vals)} too few"); return None
        z=np.array([v[0] for v in vals],float); g=np.array([v[1] for v in vals],float)
        m=np.isfinite(z)&np.isfinite(g)&(g>0)
        if m.sum()<8: print(f"{name}: n={len(vals)} valid={int(m.sum())} too few"); return None
        r=float(np.corrcoef(z[m],g[m])[0,1]); r2=r*r
        A=np.vstack([z[m],np.ones_like(z[m])]).T
        coef,_=np.linalg.lstsq(A,g[m],rcond=None)[:2]
        slope,intercept=float(coef[0]),float(coef[1])
        Zm=intercept+slope*z[m]
        err=Zm-g[m]
        out={"n":int(m.sum()),"r":r,"r2":r2,"slope":slope,"intercept":intercept,
             "rmse_m":float(np.sqrt(np.mean(err**2))),"median_abs_err_m":float(np.median(np.abs(err)))}
        print(f"=== {name}: n={out['n']} r={r:.4f} r2={r2:.4f} "
              f"G={intercept:.6f}+{slope:.6f}*z  rmse={out['rmse_m']:.4f}m  med_abs={out['median_abs_err_m']:.4f}m",flush=True)
        return out
    print("\n=== 4-CASE DIAGNOSTIC (same matched pairs) ===",flush=True)
    res_a=stats("(a) orbit_depth current R",case_a,True)
    res_b=stats("(b) orbit_depth R.T",case_b,True)
    res_c=stats("(c) pinhole DLT [R|t]",case_c,False)
    if c_reproj:
        cr=np.array(c_reproj)
        # [Build Y] c_reproj is the GATED set (all <2px by _dlt_ok
        # construction); report raw->gated survival honestly.
        print(f"DLT control (c) reprojection: raw={c_raw} gated={len(cr)} ({100.0*len(cr)/max(1,c_raw):.1f}%) median={float(np.median(cr)):.2f}px p90={float(np.percentile(cr,90)):.2f}px",flush=True)
    return {"a":res_a,"b":res_b,"c":res_c,
            "dlt_raw_n":c_raw,"dlt_gated_n":len(case_c),
            "dlt_reproj_inlier_pct":(100.0*float((np.array(c_reproj)<2.0).sum())/len(c_reproj) if c_reproj else None),
            "dlt_reproj_median_px":(float(np.median(c_reproj)) if c_reproj else None)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stride",type=int,default=20)
    ap.add_argument("--width",type=int,default=128,
                    help="working width px (loader honours it since Build Y; 128px SNR is poor: sigma_Z~0.87m at B=0.15m -- consider 256/320 for the depth ruler)")
    ap.add_argument("--max-frames",type=int,default=0)
    ap.add_argument("--seq",default=None,
                    help="Bonn TUM dir (default: E:/Percept6/percept7/dataset/rgbd_bonn_balloon)")
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    frames,recs,depth_m,K,first_wh=load_bonn_full(a.stride,a.max_frames,a.width,a.seq)
    n=len(frames)
    print(f"TrackA: {n} strided frames stride={a.stride} {first_wh} -> {a.width}px f={float(0.5*(K[0,0]+K[1,1])):.1f}",flush=True)
    d0=depth_m[0]; v0=d0[(np.isfinite(d0))&(d0>0)]
    print(f"frame0 depth_m: min={float(v0.min()):.2f} median={float(np.median(v0)):.2f} max={float(v0.max()):.2f} n_valid={len(v0)}/{d0.size}",flush=True)
    assert 0.5<=float(v0.min()) and float(v0.max())<=6.0
    # build place maps for all frames (cache)
    pms={}
    for i,fr in enumerate(frames):
        pms[i]=build_pm(fr,i,"trackA")
    # reprojection check
    rep=reprojection_check(pms,recs,K,a.stride)
    print("Reprojection check (static-room, stride pairs):",flush=True)
    for label,r in rep.items():
        print(f"  {label}: n={r['n']} median_px={r.get('median_px',float('nan')):.2f} p90_px={r.get('p90_px',float('nan')):.2f} inlier<2px={r.get('inlier_lt2_pct',float('nan')):.1f}%",flush=True)
    # 4-case diagnostic
    diag=case_diagnostic(pms,recs,depth_m,K)
    # enrollment lift from frames 0,20,40,60 (stride indices 1,2,3)
    tag=f"bonn_w{a.width}_stride{a.stride}"
    pm0,_=pms[0]
    aligns={}
    for j in (1,2,3):
        if j>=n: continue
        try: aligns[j]=_match_pair(pm0,pms[j][0])["alignment"]
        except Exception: aligns[j]=None
    R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
    obs={};n_obs=0
    for j,al in aligns.items():
        if al is None: continue
        try:
            _lift,depths,_=_DOR.orbit_depth(pm0,pms[j][0],al,R_list[0],R_list[j],
                                            sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
        except Exception: continue
        by0={pl.place_id:pl for pl in pm0.places}
        for d in depths:
            if not d.observable or d.place_id not in by0: continue
            o=_B3D.reframe_observation(d.place_id,by0[d.place_id].anchor,pm0.centroid,d.z,d.sigma_z,
                                       R_list[0],R_list[0],sigma_px=1.0,
                                       rigidity_err=float(d.rigidity_err or 0.0),
                                       observable=True,reason=d.reason)
            obs.setdefault(d.place_id,[]).append(o); n_obs+=1
    fused={}
    for pid,ol in obs.items():
        try:
            pt,cov=_B3D.fuse_chained_points(ol); fused[pid]=(pt,cov)
        except: continue
    # DLT scale fit honestly (no fallback)
    xs=[];mzs=[]
    jfit=1
    al=aligns.get(jfit)
    if al is not None:
        def row(P,x,y): return np.stack([y*P[2]-P[1],P[0]-x*P[2]])
        Pa=K@np.hstack([R_list[0],(-R_list[0]@C_list[0]).reshape(3,1)])
        Pb=K@np.hstack([R_list[jfit],(-R_list[jfit]@C_list[jfit]).reshape(3,1)])
        by0={pl.place_id:pl for pl in pm0.places}; byj={pl.place_id:pl for pl in pms[jfit][0].places}
        for pid_a,pid_b in dict(al.pairs).items():
            if pid_a not in fused: continue
            r=dlt_depth(Pa,Pb,by0[pid_a].anchor,byj[pid_b].anchor)
            # [Build Y] gated DLT only.  Unfiltered points here
            # collapsed the enrollment fit (a0=0.63, b0=0.0008):
            # negative-disparity outliers were dropped by the
            # zm>0 mask while positive ones survived, biasing the
            # slope to ~0 and pinning _relief (hence the verify
            # acceptance) near zero.  r["za"] == cam-0 depth.
            if _dlt_ok(r):
                zo=float(fused[pid_a][0][2]); zm=float(r["za"])
                xs.append(zo);mzs.append(zm)
    a0,b0,fit_n=2.0,1.0,0
    if len(xs)>=8:
        xsa=np.array(xs,float);mzsa=np.array(mzs,float)
        m=np.isfinite(xsa)&np.isfinite(mzsa)&(mzsa>0)
        if m.sum()>=8:
            A=np.vstack([xsa[m],np.ones_like(xsa[m])]).T
            coef,_=np.linalg.lstsq(A,mzsa[m],rcond=None)[:2]
            b0,a0=float(coef[0]),float(coef[1]); fit_n=int(m.sum())
    print(f"Enrollment (frames 0,20,40,60 = stride 1,2,3): n_places0={len(pm0.places)} n_fused={len(fused)} n_lifted={sum(1 for pl in pm0.places if pl.place_id in fused)} n_obs={n_obs}",flush=True)
    print(f"  DLT scale fit: a0={a0:.6f} b0={b0:.6f} fit_n={fit_n}  (no fallback; report honestly)",flush=True)
    # Build stored object with lifted depths
    lifted=[];n_lifted=0
    for pl in pm0.places:
        if pl.place_id in fused:
            zo=float(fused[pl.place_id][0][2]); zm=a0+b0*zo
            if np.isfinite(zm) and zm>0.25*a0:
                lifted.append(_dc(pl,view_id=f"{tag}:stored",z=float(zm),
                                  sigma_z=float(abs(b0)*np.sqrt(max(float(fused[pl.place_id][1][2][2]),0.0))),
                                  observable_z=True)); n_lifted+=1; continue
        lifted.append(_dc(pl,view_id=f"{tag}:stored"))
    pm0_lift=_dc(pm0,view_id=f"{tag}:stored",places=tuple(lifted))
    geoms0=build_channel_geometries(pm0_lift,str(PNG_CACHE/f"{tag}_0.png"),view_fields=pms[0][1].fields)
    stored=StoredObject(tag,(ViewGraph(pm0_lift,geoms0),))
    # Runner: default + causal, strict ego gate AND known-pose override
    results={}
    for causal in (False,True):
        for pose_mode in ("strict","known_pose"):
            # [Build X] pose_mode now WIRED: known_pose opts into the
            # runner's trust_caller_pose bypass (valid R_cam_part/
            # c_cam are passed per frame below); strict keeps the
            # legacy 2D-ego behaviour bit-identical.
            _deform_step_log.clear()
            runner=Stage1Runner([stored],llr_profile=harness_profile(),
                                focal_px=float(0.5*(K[0,0]+K[1,1])),
                                enable_stage2=True,enable_stage3=True,
                                trust_caller_pose=(pose_mode=="known_pose"))
            _vrec=[]
            _orig_vs=runner._verify_staged
            def _rec_vs(cloud,corr,**kw):
                _res=_orig_vs(cloud,corr,**kw)
                _det=None
                try:
                    if _res.pose is not None: _det=float(np.linalg.det(np.asarray(_res.pose.R,float)))
                except Exception: pass
                _vrec.append({"accepted":bool(_res.accepted),"reason":_res.reason,"median_residual_px":_res.median_residual_px,"detR":_det})
                return _res
            runner._verify_staged=_rec_vs
            tracker=LKTracks(); tracker.seed_from_graph(pms[0][1].graph.subgraph.anchor_of_node)
            grays=[_track_gray(f) for f in frames]
            pos_hist=[dict(tracker.pos)]; age_hist=[dict(tracker.age)]
            for tt in range(1,n):
                tracker.step(grays[tt-1],grays[tt]); pos_hist.append(dict(tracker.pos)); age_hist.append(dict(tracker.age))
            per_frame=[]
            for t in range(n):
                fr=frames[t]
                if t==0:
                    prev_xy=cur_xy=np.zeros((0,2)); bg_mask=np.zeros(0,bool); fg_ids=[]; split_mode="init"; ages=[]
                else:
                    pos=pos_hist[t]; prev_pos=pos_hist[t-1]
                    ids=[i for i in pos.keys() if i in prev_pos]
                    prev_xy=np.array([prev_pos[i] for i in ids],float).reshape(-1,2)
                    cur_xy=np.array([pos[i] for i in ids],float).reshape(-1,2)
                    ages=[age_hist[t].get(i,0) for i in ids]
                    wh=(fr.shape[1],fr.shape[0])
                    _bt,_bstd=_border_textured(grays[t])
                    if len(ids):
                        bg_mask,split_mode=split_bg_fg(prev_xy,cur_xy,ages,wh,bg_disp_px=1.0,seed=t,border_textured=_bt,return_mode=True)
                    else:
                        bg_mask=np.zeros(0,bool); split_mode="empty"
                    fg_ids=[i for i,b in zip(ids,bg_mask) if not b]
                    if isinstance(split_mode, str) and split_mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
                depths=None;depth_diag={}
                R_cam=recs[t].R_wc; c_cam=R_cam@(-recs[t].C); ref_dist=float(np.linalg.norm(recs[t].C))
                if t>=1 and runner.current_map is not None:
                    t2=(t-2) if causal else min(t+1,n-1)
                    if t2>=0 and t2!=t-1 and t2<len(pos_hist):
                        from p6ext.deform import fit_similarity_2d
                        pm_cur=runner.current_map
                        # [Build Y] identity-based association.
                        # pm_cur places live at epoch t-1: match them
                        # to tracks AT t-1 (nearest <=3px, same epoch,
                        # so the threshold is honest), then follow the
                        # SAME track id to pos_hist[t2] (LKTracks ids
                        # persist across the stride steps; pos_hist is
                        # one tracker stepped frame by frame).  Was:
                        # pm_cur matched directly against pos_hist[t2]
                        # by raw image distance -- at stride 20 the
                        # t-1->t2 motion is >>3px, so nearly every
                        # place was rejected -- and `continue` then
                        # SKIPPED runner.step_frame entirely, silently
                        # dropping frames from the runner sequence.
                        # Now any association failure just leaves
                        # depths=None; step_frame always runs.
                        pos_prev=pos_hist[t-1]; pos_t2=pos_hist[t2]
                        match_of={}
                        if pos_prev and pos_t2:
                            Pprev=np.array(list(pos_prev.values()),float)
                            idprev=list(pos_prev.keys())
                            for pl in pm_cur.places:
                                d2=np.linalg.norm(Pprev-np.asarray(pl.anchor,float),axis=1)
                                k=int(np.argmin(d2))
                                if float(d2[k])<=3.0 and idprev[k] in pos_t2:
                                    match_of[pl.place_id]=idprev[k]
                        if len(match_of)>=4:
                            syn_places=[];syn_reads=[];pairs=[]
                            for pl,rd in zip(pm_cur.places,pm_cur.readouts):
                                if pl.place_id not in match_of: continue
                                syn_id=f"syn:{pl.place_id}"
                                b_xy=tuple(map(float,pos_t2[match_of[pl.place_id]]))
                                pairs.append((pl.place_id,syn_id))
                                syn_places.append(_dc(pl,place_id=syn_id,view_id="synth_next",anchor=b_xy))
                                syn_reads.append(_dc(rd,place_id=syn_id))
                            if syn_places:
                                cent_b=tuple(float(v) for v in np.mean(np.array([pl.anchor for pl in syn_places],float),axis=0))
                                synth_b=_dc(pm_cur,view_id="synth_next",places=tuple(syn_places),
                                            readouts=tuple(syn_reads),centroid=cent_b)
                                al=NS(pairs=pairs,scale_x=1.0,scale_y=1.0)
                                try:
                                    _lift,dep_obs,_=_DOR.orbit_depth(pm_cur,synth_b,al,R_list[t-1],R_list[t2],
                                                                       sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
                                    out=[]
                                    for d in dep_obs:
                                        if not d.observable: continue
                                        zm=a0+b0*float(d.z)
                                        if np.isfinite(zm) and zm>0.25*a0:
                                            out.append(_DOR.Depth(d.place_id,z=float(zm),
                                                                  sigma_z=float(abs(b0)*float(d.sigma_z)),
                                                                  rigidity_err=float(d.rigidity_err or 0.0),
                                                                  observable=True,reason="ok",
                                                                  frame_view_id=pm_cur.view_id))
                                    depths=out; depth_diag={"n_observable":len(out)}
                                except Exception: pass
                runner.step_frame(image=fr,prev_xy=prev_xy,cur_xy=cur_xy,bg_mask=bg_mask,tracked_ids=fg_ids,
                                  view_id=f"tracked:{t}",object_id=tag,depths=depths,prev_graph=(pms[0][1].graph if t==0 else None),
                                  fg_mask=None,R_cam_part=R_cam,c_cam=c_cam,ref_dist=ref_dist,part_id="part")
                # assert _prev_graph set after t=0
                if t==0:
                    assert runner._prev_graph is not None, "_prev_graph not set after t=0"
                fl=runner.frame_log[-1] if runner.frame_log else {}
                per_frame.append({"t":t,"ego":fl.get("ego"),"tracked_map":bool(fl.get("tracked_map")),
                    "resid_med_px":fl.get("residual_med_px"),"n_tracks":len(prev_xy) if t else 0,
                    "n_fg":len(fg_ids),"n_bg":int(bg_mask.sum()) if len(bg_mask) else 0,
                    "split_mode":split_mode,"n_depths":len(depths) if depths else 0,
                    "depth_observable":depth_diag.get("n_observable",0)})
            r=runner
            verdicts={}
            for e in r.stage2_log:
                if e.get("kind")=="rigidity":
                    v=e.get("verdict"); verdicts[v]=verdicts.get(v,0)+1
            # [Build X] verify attempts come from the _verify_staged
            # recorder (stage2_log never carries "verify" records,
            # so verify_counts was permanently {})
            verify_counts={}
            for _vr in _vrec:
                verify_counts[_vr["reason"]]=verify_counts.get(_vr["reason"],0)+1
            detR=[_vr["detR"] for _vr in _vrec]
            med_resid=[_vr["median_residual_px"] for _vr in _vrec]
            ego_counts={}
            for f in per_frame: e=f["ego"]; ego_counts[e]=ego_counts.get(e,0)+1
            results[f"causal={causal}_pose={pose_mode}"]={"n_frames":n,"per_frame":per_frame,
                "deform_steps":list(_deform_step_log),
                "evidence_totals":r.totals(),"evidence_n":r.evidence.n_total,
                "reinit_reasons":list(r.reinit_reasons),
                "stage2":{"verdicts":verdicts,"splits":len(r.split_log),"parts":sorted(r._parts)},
                "stage3":{"scores":dict(r.stage3_scores),"log":r.stage3_log},
                "ego_counts":ego_counts,"verify_counts":verify_counts,
                "detR":[float(x) if x else None for x in detR],
                "med_resid_px":[float(x) if x else None for x in med_resid],
                "causal":bool(causal),"pose_mode":pose_mode}
    out={"stride":a.stride,"n_frames":n,"first_wh":list(first_wh),
         "focal_px":float(0.5*(K[0,0]+K[1,1])),
         "frame0_depth_m":{"min":float(v0.min()),"median":float(np.median(v0)),"max":float(v0.max()),"n_valid":int(len(v0))},
         "intrinsics":{"fx":FX,"fy":FY,"cx":CX,"cy":CY,"dist":DIST.tolist()},
         "reprojection":rep,
         "case_diagnostic":diag,
         "enrollment":{"n_places0":len(pm0.places),"n_fused":len(fused),"n_lifted":n_lifted,"n_obs":n_obs,
                       "a0":a0,"b0":b0,"fit_n":fit_n},
         "runs":results}
    Path(a.out).write_text(json.dumps(out,indent=1,default=str))
    print("wrote",a.out,flush=True)

_deform_step_log=[]
def _make_wrapped_deform_step():
    _orig=_defmod.DeformGraph.step
    def _wrapped(self, obs):
        res=_orig(self, obs)
        info=res[1] if isinstance(res,tuple) and len(res)>1 else {}
        M=len(getattr(self,"G",[]))
        _deform_step_log.append({"n_obs":info.get("n_obs"),"prior_driven_frac":info.get("prior_driven_frac"),"M":M})
        return res
    return _wrapped
_defmod.DeformGraph.step=_make_wrapped_deform_step()

if __name__=="__main__":
    main()

```

### `scripts/pc_eval_w_trackB_animals.py:1-184`

```python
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

```

### `scripts/ruler_rigorous.py:1-244`

```python
"""Track A depth ruler: rigorous ortho-z vs metric-depth measurement.

Collects (raw ortho z, metric sensor depth_G) pairs across ALL strided steps
via dorsal.orbit_depth + bundle3d.reframe_depth + fuse_chained_points, then
reports BOTH raw correlation and best-fit linear scale metrics. Caches
place-maps to disk for fast re-runs.
"""
from __future__ import annotations

import json, math, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.correspondence import match_pair as _match_pair
from matching.m70 import dorsal as _DOR
from matching.m70 import bundle3d as _B3D

T_m = np.array([[1.0157,0.1828,-0.2389,0.0113],[0.0009,-0.8431,-0.6413,-0.0098],[-0.3009,0.6147,-0.8085,0.0111],[0,0,0,1.0]],float)
T_ROS=np.array([[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1.0]],float)
FX,FY=542.822841,542.576870; CX,CY=315.593520,237.756098
DIST=np.array([0.039903,-0.099343,-0.000730,-0.000144,0.0],float)

def _quat_to_R(qx,qy,qz,qw):
    x,y,z,w=qx,qy,qz,qw
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]],float)

def _nearest(ts,lst): return min(lst,key=lambda r:abs(r[0]-ts))
def _load_assoc(p):
    rows=[]
    for line in Path(p).read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); rows.append((float(tok[0]),tok[1]))
    return rows

def _slerp_q(q0,q1,alpha):
    q0=np.asarray(q0,float); q1=np.asarray(q1,float)
    n0=np.linalg.norm(q0); n1=np.linalg.norm(q1)
    if n0<=0 or n1<=0: return q0
    q0=q0/n0; q1=q1/n1
    d=float(np.dot(q0,q1))
    if d<0: q1=-q1; d=-d
    if d>0.9995:
        q=q0+alpha*(q1-q0); return q/np.linalg.norm(q)
    th=np.arccos(min(1.0,d)); s=np.sin(th)
    return (np.sin((1-alpha)*th)*q0+np.sin(alpha*th)*q1)/s

def _interp_gt(ts,gt):
    # [Build Y] linear-in-t + quaternion SLERP (max gap 0.05 s),
    # nearest-row fallback outside/across gaps.  (Was: nearest only.)
    if ts<=gt[0][0] or ts>=gt[-1][0]:
        return list(_nearest(ts,gt)[1])
    lo=max(i for i,(t,_v) in enumerate(gt) if t<=ts)
    hi=lo+1
    if hi>=len(gt): return list(gt[lo][1])
    t0,v0=gt[lo]; t1,v1=gt[hi]
    if t1-t0>0.05 or t1<=t0:
        return list(_nearest(ts,gt)[1])
    a=(ts-t0)/(t1-t0)
    out=[v0[i]+a*(v1[i]-v0[i]) for i in range(3)]
    out+=list(_slerp_q(v0[3:],v1[3:],a))
    return out

def load_bonn(stride,seq_dir=None):
    seq=Path(seq_dir) if seq_dir else Path("E:/Percept6/percept7/dataset/rgbd_bonn_balloon")
    rgb=_load_assoc(seq/"rgb.txt"); dep=_load_assoc(seq/"depth.txt")
    gt=[]
    for line in (seq/"groundtruth.txt").read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); gt.append((float(tok[0]),[float(v) for v in tok[1:]]))
    if stride>1: rgb=rgb[::stride]
    frames=[];recs=[];depth_m=[];first_wh=None
    _Um,_Sm,_Vtm=np.linalg.svd(T_m[:3,:3])
    _Tm=np.eye(4); _Tm[:3,:3]=_Um@_Vtm
    if float(np.linalg.det(_Tm[:3,:3]))<0:
        _Um[:,-1]*=-1; _Tm[:3,:3]=_Um@_Vtm
    _Tm[:3,3]=T_m[:3,3]/float(np.mean(_Sm))
    K640=np.array([[FX,0,CX],[0,FY,CY],[0,0,1]],float)
    _dmaps={}
    def _depth_maps(w0,h0):
        if (w0,h0) not in _dmaps:
            _dmaps[(w0,h0)]=cv2.initUndistortRectifyMap(K640,DIST,None,K640,(w0,h0),cv2.CV_32FC1)
        return _dmaps[(w0,h0)]
    for ts,name in rgb:
        v=_interp_gt(ts,gt)  # [Build Y] interpolated GT (was nearest)
        # [Build X] T_wc = T_ROS @ T_gt @ T_ROS @ Polar(T_m); store
        # R_wc = T_wc[:3,:3].T, C = T_wc[:3,3]. (Was: T_m dropped and
        # R_cw accumulated as R_wc -- optical +z ended up opposite
        # the camera direction.)
        T_gt=np.eye(4); T_gt[:3,:3]=_quat_to_R(*v[3:]); T_gt[:3,3]=v[:3]
        T_wc=T_ROS@T_gt@T_ROS@_Tm
        R=np.asarray(T_wc[:3,:3].T,float); C=np.asarray(T_wc[:3,3],float)
        im=Image.open(seq/name).convert("RGB")
        if first_wh is None: first_wh=im.size
        W0,H0=im.size; sx=128.0/float(W0); h=max(1,round(H0*sx))
        # [Build Y] undistort at FULL res before downscaling; depth
        # remapped NEAREST then resized (was: resize first, depth
        # never undistorted -- mirrors pc_eval_w_trackA_bonn).
        rgb_u=cv2.undistort(np.asarray(im,np.uint8),K640,DIST)
        fr=cv2.resize(rgb_u,(128,h),interpolation=cv2.INTER_LINEAR) \
            if (128,h)!=(W0,H0) else rgb_u
        frames.append(fr)
        recs.append(NS(R_wc=R,C=C))
        dts=_nearest(ts,dep); dimg=np.asarray(Image.open(seq/dts[1]))
        mx,my=_depth_maps(W0,H0)
        dep_u=cv2.remap(dimg,mx,my,cv2.INTER_NEAREST,borderValue=0)
        dep_s=cv2.resize(dep_u,(128,h),interpolation=cv2.INTER_NEAREST) \
            if (128,h)!=(W0,H0) else dep_u
        depth_m.append(dep_s.astype(np.float32)/5000.0)
    return frames,recs,depth_m,first_wh

def build_pm_cache(frames,cache_dir,tag):
    cache_dir=Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True)
    out={}
    for i,fr in enumerate(frames):
        p=cache_dir/f"{tag}_{i}.png"
        if not p.exists(): Image.fromarray(fr.astype(np.uint8)).save(p)
        if p.exists():
            view=frontend.load_view(str(p))
            pm=build_place_map(str(p),view_id=f"{tag}:{i}",object_id=tag,
                               descriptor_version="v1",view_input=view)  # [Part 3] was "v2"
            out[i]=(pm,view)
    return out

def main():
    stride=20
    frames,recs,depth_m,first_wh=load_bonn(stride)
    n=len(frames)
    print(f"{n} strided frames stride={stride} {first_wh}",flush=True)
    cache=Path(tempfile.mkdtemp(prefix="bonn_ruler_cache"))
    pms=build_pm_cache(frames,cache,"ruler")
    print(f"built {len(pms)} place-maps in {cache}",flush=True)
    R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
    all_z=[];all_g=[];pair_info=[];n_total=0;n_lifted=0;n_pairs=0
    Ht,Wt=depth_m[0].shape
    for t in range(1,n):
        try: al=_match_pair(pms[t-1][0],pms[t][0])["alignment"]
        except Exception as e:
            print(f"t={t}: match_pair failed {e}",flush=True); continue
        if al is None:
            print(f"t={t}: no alignment",flush=True); continue
        n_pairs+=1
        try:
            _lift,depths,_=_DOR.orbit_depth(pms[t-1][0],pms[t][0],al,R_list[t-1],R_list[t],
                                            sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
        except Exception as e:
            print(f"t={t}: orbit_depth failed {e}",flush=True); continue
        nobs=sum(1 for d in depths if d.observable)
        by={pl.place_id:pl for pl in pms[t-1][0].places}
        obs={}
        for d in depths:
            if not d.observable: continue
            o=_B3D.reframe_depth(d,by[d.place_id].anchor,pms[t-1][0].centroid,R_list[t-1],R_list[t-1],sigma_px=1.0)
            obs.setdefault(d.place_id,[]).append(o)
        fused={}
        for pid,ol in obs.items():
            try:
                pt,cov=_B3D.fuse_chained_points(ol); fused[pid]=(pt,cov)
            except: continue
        n_total+=len(pms[t-1][0].places); n_lifted+=len(fused)
        errs=[];compared=0;pz=[];pg=[]
        for pid,(pt,cov) in fused.items():
            z= float(pt[2])
            pl=by[pid]; u,v=pl.anchor; ui,vi=int(round(u)),int(round(v))
            if not(0<=ui<Wt and 0<=vi<Ht): continue
            g=float(depth_m[t-1][vi,ui])
            if not np.isfinite(g) or g<=0: continue
            all_z.append(z); all_g.append(g); compared+=1; pz.append(z); pg.append(g)
        if compared:
            # [Build Y] per-pair correlation alongside the pooled
            # stats: pooled signed orbit z cancels across handheld
            # steps whose translation flips the orbit-depth sign
            # (orbit_depth models pure centroid rotation and
            # ignores camera translation C -- audit Finding 2), so
            # pooled r2~0.01 is EXPECTED even when per-pair r is
            # healthy.  Read pair_info pearson_r/r2 per step.
            _pi={"t":t,"n_places":len(pms[t-1][0].places),"n_lifted":len(fused),"n_compared":compared}
            if len(pz)>=8 and float(np.std(pz))>0 and float(np.std(pg))>0:
                _r=float(np.corrcoef(np.array(pz,float),np.array(pg,float))[0,1])
                _pi["pearson_r"]=_r; _pi["r2"]=_r*_r
            pair_info.append(_pi)
        print(f"t={t}: observable={nobs} fused={len(fused)} compared={compared}",flush=True)
    Z=np.array(all_z,float); G=np.array(all_g,float)
    msk=np.isfinite(Z)&np.isfinite(G)&(G>0)&(Z!=0)
    print(f"\n=== RAW (ortho z vs metric G), n_compared={int(msk.sum())} ===",flush=True)
    if msk.sum()>=8:
        Zr,Gz=Z[msk],G[msk]
        print(f"z: min={float(Zr.min()):.3f} median={float(np.median(Zr)):.3f} max={float(Zr.max()):.3f}",flush=True)
        print(f"G: min={float(Gz.min()):.3f} median={float(np.median(Gz)):.3f} max={float(Gz.max()):.3f}",flush=True)
        r_raw=float(np.corrcoef(Zr,Gz)[0,1])
        A=np.vstack([Zr,np.ones_like(Zr)]).T
        coef,_=np.linalg.lstsq(A,Gz,rcond=None)[:2]
        pred=A@coef
        ss_res=float(np.sum((Gz-pred)**2)); ss_tot=float(np.sum((Gz-Gz.mean())**2))
        r2_raw=1-ss_res/max(ss_tot,1e-9)
        print(f"raw pearson_r={r_raw:.4f} raw r2={r2_raw:.4f} (z in pixel units, no scale)",flush=True)
        # [Build X] coef is [slope, intercept] for the A=[Zr,1] design;
        # print/apply in that order (was swapped -> intercept-scale fit).
        print(f"best linear fit G = {coef[1]:.6f} + {coef[0]:.6f} * z",flush=True)
        Zm=coef[1]+coef[0]*Zr
        err=Zm-Gz
        print(f"median abs err m={float(np.median(np.abs(err))):.4f}",flush=True)
        print(f"RMSE m={float(np.sqrt(np.mean(err**2))):.4f}",flush=True)
        print(f"median rel err={float(np.median(np.abs(err/Gz))):.4f}",flush=True)
        print(f"mean rel err={float(np.mean(np.abs(err/Gz))):.4f}",flush=True)
        print(f"pearson_r={float(np.corrcoef(Zm,Gz)[0,1]):.4f} r2={r2_raw:.4f}",flush=True)
    print(f"\nn_pairs_with_data={len(pair_info)} n_total_places={n_total} n_lifted={n_lifted} lifted_frac={n_lifted/max(n_total,1):.4f}",flush=True)
    out={"stride":stride,"n_frames":n,"first_wh":list(first_wh),
         "n_compared_raw":int(msk.sum()),"n_pairs_with_data":len(pair_info),
         "n_total_places":n_total,"n_lifted":n_lifted,
         "raw_pearson_r": (float(np.corrcoef(Z[msk],G[msk])[0,1]) if msk.sum()>=8 else None),
         "raw_r2": (r2_raw if msk.sum()>=8 else None),
         "z_min":float(Z[msk].min()) if msk.sum() else None,
         "z_median":float(np.median(Z[msk])) if msk.sum() else None,
         "z_max":float(Z[msk].max()) if msk.sum() else None,
         "G_min":float(G[msk].min()) if msk.sum() else None,
         "G_median":float(np.median(G[msk])) if msk.sum() else None,
         "G_max":float(G[msk].max()) if msk.sum() else None,
         "best_fit_a0":float(coef[1]) if msk.sum()>=8 else None,
         "best_fit_b0":float(coef[0]) if msk.sum()>=8 else None,
         "best_fit_slope":float(coef[0]) if msk.sum()>=8 else None,
         "best_fit_intercept":float(coef[1]) if msk.sum()>=8 else None,
         "fit_median_abs_err_m":float(np.median(np.abs(err))) if msk.sum()>=8 else None,
         "fit_rmse_m":float(np.sqrt(np.mean(err**2))) if msk.sum()>=8 else None,
         "fit_median_rel_err":float(np.median(np.abs(err/Gz))) if msk.sum()>=8 else None,
         "fit_pearson_r":float(np.corrcoef(Zm,Gz)[0,1]) if msk.sum()>=8 else None,
         "fit_r2":r2_raw if msk.sum()>=8 else None,
         "pair_info":pair_info,
         "cache_dir":str(cache)}
    Path("/tmp/percept6_w_probe/ruler_rigorous.json").write_text(json.dumps(out,indent=1,default=str))
    print("wrote /tmp/percept6_w_probe/ruler_rigorous.json",flush=True)

if __name__=="__main__":
    main()

```

### `scripts/runner_only.py:1-188`

```python
"""Track A runner-only on strided Bonn (no depth block): ego/stage2/stage3/evidence."""
from __future__ import annotations

import argparse, json, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import calibration as CAL
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.pipeline import StoredObject
from matching.m70.recognition import ViewGraph
from matching.m70.continuity import build_channel_geometries
from p6ext.runner import Stage1Runner
from dataclasses import replace as _dc
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile

T_m=np.array([[1.0157,0.1828,-0.2389,0.0113],[0.0009,-0.8431,-0.6413,-0.0098],[-0.3009,0.6147,-0.8085,0.0111],[0,0,0,1.0]],float)
T_ROS=np.array([[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1.0]],float)
FX,FY=542.822841,542.576870; CX,CY=315.593520,237.756098
DIST=np.array([0.039903,-0.099343,-0.000730,-0.000144,0.0],float)

def _quat_to_R(qx,qy,qz,qw):
    x,y,z,w=qx,qy,qz,qw
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]],float)
def _nearest(ts,lst): return min(lst,key=lambda r:abs(r[0]-ts))
def _load_assoc(p):
    rows=[]
    for line in Path(p).read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); rows.append((float(tok[0]),tok[1]))
    return rows

def _slerp_q(q0,q1,alpha):
    q0=np.asarray(q0,float); q1=np.asarray(q1,float)
    n0=np.linalg.norm(q0); n1=np.linalg.norm(q1)
    if n0<=0 or n1<=0: return q0
    q0=q0/n0; q1=q1/n1
    d=float(np.dot(q0,q1))
    if d<0: q1=-q1; d=-d
    if d>0.9995:
        q=q0+alpha*(q1-q0); return q/np.linalg.norm(q)
    th=np.arccos(min(1.0,d)); s=np.sin(th)
    return (np.sin((1-alpha)*th)*q0+np.sin(alpha*th)*q1)/s

def _interp_gt(ts,gt):
    # [Build Y] linear-in-t + quaternion SLERP (max gap 0.05 s),
    # nearest-row fallback outside/across gaps.  (Was: nearest only.)
    if ts<=gt[0][0] or ts>=gt[-1][0]:
        return list(_nearest(ts,gt)[1])
    lo=max(i for i,(t,_v) in enumerate(gt) if t<=ts)
    hi=lo+1
    if hi>=len(gt): return list(gt[lo][1])
    t0,v0=gt[lo]; t1,v1=gt[hi]
    if t1-t0>0.05 or t1<=t0:
        return list(_nearest(ts,gt)[1])
    a=(ts-t0)/(t1-t0)
    out=[v0[i]+a*(v1[i]-v0[i]) for i in range(3)]
    out+=list(_slerp_q(v0[3:],v1[3:],a))
    return out

def load_bonn(stride,max_frames=0):
    seq=Path("E:/Percept6/percept7/dataset/rgbd_bonn_balloon")
    rgb=_load_assoc(seq/"rgb.txt"); gt=[]
    for line in (seq/"groundtruth.txt").read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); gt.append((float(tok[0]),[float(v) for v in tok[1:]]))
    if stride>1: rgb=rgb[::stride]
    if max_frames: rgb=rgb[:max_frames]
    frames=[];recs=[];first_wh=None
    _Um,_Sm,_Vtm=np.linalg.svd(T_m[:3,:3])
    _Tm=np.eye(4); _Tm[:3,:3]=_Um@_Vtm
    if float(np.linalg.det(_Tm[:3,:3]))<0:
        _Um[:,-1]*=-1; _Tm[:3,:3]=_Um@_Vtm
    _Tm[:3,3]=T_m[:3,3]/float(np.mean(_Sm))
    K640=np.array([[FX,0,CX],[0,FY,CY],[0,0,1]],float)
    for ts,name in rgb:
        v=_interp_gt(ts,gt)  # [Build Y] interpolated GT (was nearest)
        # [Build X] T_wc = T_ROS @ T_gt @ T_ROS @ Polar(T_m); store
        # R_wc = T_wc[:3,:3].T, C = T_wc[:3,3]. (Was: T_m omitted
        # entirely and R_cw accumulated as R_wc.)
        T_gt=np.eye(4); T_gt[:3,:3]=_quat_to_R(*v[3:]); T_gt[:3,3]=v[:3]
        T_wc=T_ROS@T_gt@T_ROS@_Tm
        R=np.asarray(T_wc[:3,:3].T,float); C=np.asarray(T_wc[:3,3],float)
        im=Image.open(seq/name).convert("RGB")
        if first_wh is None: first_wh=im.size
        W0,H0=im.size; sx=128.0/float(W0); h=max(1,round(H0*sx))
        # [Build Y] undistort at FULL res before downscaling (was:
        # resize-then-undistort -- mirrors pc_eval_w_trackA_bonn).
        rgb_u=cv2.undistort(np.asarray(im,np.uint8),K640,DIST)
        fr=cv2.resize(rgb_u,(128,h),interpolation=cv2.INTER_LINEAR) \
            if (128,h)!=(W0,H0) else rgb_u
        frames.append(fr)
        recs.append(NS(R_wc=R,C=C))
    return frames,recs,first_wh

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stride",type=int,default=20)
    ap.add_argument("--max-frames",type=int,default=0)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    frames,recs,first_wh=load_bonn(a.stride,a.max_frames)
    n=len(frames)
    print(f"TrackA-runner: {n} strided frames stride={a.stride}",flush=True)
    K=np.array([[FX*128.0/first_wh[0],0,CX*128.0/first_wh[0]],[0,FY*128.0/first_wh[0],CY*128.0/first_wh[0]],[0,0,1]],float)
    tag=f"bonn_runner_stride{a.stride}"
    tmp=Path(tempfile.mkdtemp(prefix="bonn_runner_cache"))
    pth=tmp/f"{tag}_0.png"; Image.fromarray(frames[0].astype(np.uint8)).save(pth)
    view0=frontend.load_view(str(pth))
    pm0=build_place_map(str(pth),view_id=f"{tag}:0",object_id=tag,
                        descriptor_version="v1",view_input=view0)  # [Part 3] was "v2"
    geoms0=build_channel_geometries(pm0,str(pth),view_fields=view0.fields)
    stored=StoredObject(tag,(ViewGraph(pm0,geoms0),))
    results={}
    for causal in (False,True):
        runner=Stage1Runner([stored],llr_profile=harness_profile(),
                            focal_px=float(0.5*(K[0,0]+K[1,1])),
                            enable_stage2=True,enable_stage3=True)
        tracker=LKTracks()
        tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
        grays=[_track_gray(f) for f in frames]
        pos_hist=[dict(tracker.pos)]; age_hist=[dict(tracker.age)]
        for tt in range(1,n):
            tracker.step(grays[tt-1],grays[tt])
            pos_hist.append(dict(tracker.pos)); age_hist.append(dict(tracker.age))
        per_frame=[]
        R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
        for t in range(n):
            fr=frames[t]
            if t==0:
                prev_xy=cur_xy=np.zeros((0,2)); bg_mask=np.zeros(0,bool); fg_ids=[]; split_mode="init"; ages=[]
            else:
                pos=pos_hist[t]; prev_pos=pos_hist[t-1]
                ids=[i for i in pos.keys() if i in prev_pos]
                prev_xy=np.array([prev_pos[i] for i in ids],float).reshape(-1,2)
                cur_xy=np.array([pos[i] for i in ids],float).reshape(-1,2)
                ages=[age_hist[t].get(i,0) for i in ids]
                wh=(fr.shape[1],fr.shape[0])
                _bt,_bstd=_border_textured(grays[t])
                if len(ids):
                    bg_mask,split_mode=split_bg_fg(prev_xy,cur_xy,ages,wh,bg_disp_px=1.0,seed=t,border_textured=_bt,return_mode=True)
                else:
                    bg_mask=np.zeros(0,bool); split_mode="empty"
                fg_ids=[i for i,b in zip(ids,bg_mask) if not b]
                if isinstance(split_mode, str) and split_mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
            runner.step_frame(image=fr,prev_xy=prev_xy,cur_xy=cur_xy,bg_mask=bg_mask,tracked_ids=fg_ids,
                              view_id=f"tracked:{t}",object_id=tag,depths=None,prev_graph=None,fg_mask=None,
                              R_cam_part=R_list[t],c_cam=R_list[t]@(-C_list[t]),ref_dist=float(np.linalg.norm(C_list[t])),part_id="part")
            fl=runner.frame_log[-1] if runner.frame_log else {}
            per_frame.append({"t":t,"ego":fl.get("ego"),"tracked_map":bool(fl.get("tracked_map")),
                "resid_med_px":fl.get("residual_med_px"),"n_tracks":len(prev_xy) if t else 0,
                "n_fg":len(fg_ids),"n_bg":int(bg_mask.sum()) if len(bg_mask) else 0,"split_mode":split_mode})
        r=runner
        verdicts={}
        for e in r.stage2_log:
            if e.get("kind")=="rigidity":
                v=e.get("verdict"); verdicts[v]=verdicts.get(v,0)+1
        ego_counts={}
        for f in per_frame: e=f["ego"]; ego_counts[e]=ego_counts.get(e,0)+1
        results[f"causal={causal}"]={"n_frames":n,"per_frame":per_frame,
            "evidence_totals":r.totals(),"evidence_n":r.evidence.n_total,
            "reinit_reasons":list(r.reinit_reasons),
            "stage2":{"verdicts":verdicts,"splits":len(r.split_log),"parts":sorted(r._parts)},
            "stage3":{"scores":dict(r.stage3_scores),"log":r.stage3_log},
            "ego_counts":ego_counts,"causal":bool(causal)}
    out={"stride":a.stride,"n_frames":n,"first_wh":list(first_wh),"focal_px":float(0.5*(K[0,0]+K[1,1])),"runs":results}
    Path(a.out).write_text(json.dumps(out,indent=1,default=str))
    print("wrote",a.out,flush=True)
    for causal,res in results.items():
        print(f"=== {causal} ===",flush=True)
        print(" ego_counts:",res["ego_counts"],flush=True)
        print(" evidence:",res["evidence_totals"],"n=",res["evidence_n"],flush=True)
        print(" reinit:",res["reinit_reasons"],flush=True)
        print(" stage2:",res["stage2"],flush=True)
        print(" stage3:",res["stage3"]["scores"],[e["why"] for e in res["stage3"]["log"]],flush=True)

if __name__=="__main__":
    main()

```
