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

### `matching/m70/__init__.py:3-3` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
```

### `matching/m70/calibration.py:251-382` — def `fit_evidence`

```python
def fit_evidence(values: Sequence[float], labels: Sequence[bool],
                 objs_a: Sequence[str], objs_b: Sequence[str],
                 channel: str, relation: str, *,
                 alpha: Optional[float] = None,
                 shrink: Optional[float] = None,
                 max_abs_llr: Optional[float] = None,
                 root: Optional[Path] = None) -> LLRCurve:
    """Fit one monotone LLR curve on fit32 values (P0-1 + P0-2).

    CURVE-LEVEL zero-signal guard: no positive pairs, no negative pairs,
    or < MIN_SUPPORT distinct objects overall -> exact neutral curve.
    Otherwise quantile bins; EVERY bin (including pure tails) gets a
    Jeffreys-smoothed log-odds; knots shrink by the bin's total distinct
    objects and PAVA is weighted by pair counts (n_same + n_cross).
    ``support`` = min(per-class distinct objects), audit-only.

    [Build K / L2-fix; Part 4] smoothing is the SOLE path: ``alpha``
    pseudo-count replacing ALPHA, ``shrink`` replacing SHRINK,
    ``max_abs_llr`` hard bound on |LLR| (applied after PAVA; clipping
    preserves monotonicity), and one monotone-preserving 3-tap
    ([0.25, 0.5, 0.25]) smoothing pass over the PAVA knots so a
    pure-tail jump ramps over neighbouring bins instead of stepping
    at a single knot.  (The ``smooth_knots`` opt-in is deleted.)
    """
    vals = np.asarray(values, dtype=np.float64)
    labs = np.asarray(labels, dtype=bool)
    #: [Audit] drop non-finite evidence rows (aligned across vals /
    #: labs / objs_a / objs_b) BEFORE the empty/single-class guard and
    #: the length assert, so a NaN/inf pair can neither poison the
    #: quantile bins nor masquerade as a class by itself.
    _keep = np.isfinite(vals)
    if not _keep.all():
        vals = vals[_keep]
        labs = labs[_keep]
        objs_a = [o for o, _k in zip(objs_a, _keep) if _k]
        objs_b = [o for o, _k in zip(objs_b, _keep) if _k]
    if vals.size == 0 or not np.any(labs) or not np.any(~labs):
        return LLRCurve.neutral(channel, relation)
    assert len(objs_a) == len(objs_b) == vals.size
    #: [P0-1 curve-level] too few distinct objects overall -> no evidence
    if len(set(objs_a) | set(objs_b)) < MIN_SUPPORT:
        return LLRCurve.neutral(channel, relation)

    #: quantile edges on the pooled fit values (deduped, rounded -- M15);
    #: [Part 2A1] FIT_NBINS levels warped toward 1 for tail resolution
    _u = np.linspace(0.0, 1.0, FIT_NBINS + 1)
    _levels = 1.0 - (1.0 - _u) ** 1.5
    q = np.quantile(vals, _levels)
    edges = np.unique(np.round(q, 10))
    if edges.size < 3:
        return LLRCurve.neutral(channel, relation)
    k = edges.size - 1

    n_same = np.zeros(k, dtype=np.int64)
    n_cross = np.zeros(k, dtype=np.int64)
    sup = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    for b in range(k):
        lo, hi = float(edges[b]), float(edges[b + 1])
        #: outer bins are open-ended so M15's edge rounding can never drop
        #: the min/max value out of every bin (counts must sum to n)
        if k == 1:
            mask = np.ones(vals.size, dtype=bool)
        elif b == 0:
            mask = vals < hi
        elif b == k - 1:
            mask = vals >= lo
        else:
            mask = (vals >= lo) & (vals < hi)
        s_idx = np.flatnonzero(mask & labs)
        c_idx = np.flatnonzero(mask & ~labs)
        n_same[b] = s_idx.size
        n_cross[b] = c_idx.size
        #: [P0-1 audit] distinct objects per class (both endpoints count)
        s_objs = {objs_a[i] for i in s_idx} | {objs_b[i] for i in s_idx}
        c_objs = {objs_a[i] for i in c_idx} | {objs_b[i] for i in c_idx}
        sup[b] = min(len(s_objs), len(c_objs))
        #: [P0-2] TOTAL distinct objects in the bin -- the shrink weight
        tot[b] = len(s_objs | c_objs)

    a_s = ALPHA if alpha is None else float(alpha)
    s_k = SHRINK if shrink is None else float(shrink)
    if not (math.isfinite(a_s) and a_s > 0.0):
        raise ValueError("alpha must be finite > 0, got %r" % (alpha,))
    if not (math.isfinite(s_k) and s_k >= 0.0):
        raise ValueError("shrink must be finite >= 0, got %r" % (shrink,))
    cap = None
    if max_abs_llr is not None:
        cap = float(max_abs_llr)
        if not (math.isfinite(cap) and cap >= 0.0):
            raise ValueError("max_abs_llr must be finite >= 0, got %r"
                             % (max_abs_llr,))
    n_s = int(n_same.sum())
    n_c = int(n_cross.sum())
    raw = np.zeros(k, dtype=np.float64)
    w = np.zeros(k, dtype=np.float64)
    for b in range(k):
        #: [bugfix] Jeffreys-smoothed log-odds for EVERY bin, pure tails
        #: included (the old `continue` wiped exactly the most
        #: discriminative bins and their evidence)
        raw[b] = (math.log((n_same[b] + a_s) / (n_s + a_s * k))
                  - math.log((n_cross[b] + a_s) / (n_c + a_s * k)))
        #: PAVA weight = pair counts: empty/sparse knots never distort
        #: well-supported neighbours
        w[b] = float(n_same[b] + n_cross[b])
    #: [P0-2] shrink by TOTAL bin distinct objects BEFORE the isotonic fit
    #: (so PAVA's output stays non-decreasing; min(same,cross) here would
    #: zero every pure-tail bin -- the Phase-B floor bug)
    shrunk = [raw[b] * (tot[b] / (tot[b] + s_k)) for b in range(k)]
    llr_list = _pava_non_decreasing(shrunk, w)
    if len(llr_list) >= 3:  # [Part 4] knot smoothing sole path
        #: [Build K] 3-tap smoothing of a non-decreasing sequence stays
        #: non-decreasing (each output difference is a non-negative
        #: combination of input differences) while spreading a tail
        #: jump over the neighbouring knots.
        sm = list(llr_list)
        sm[0] = 0.75 * llr_list[0] + 0.25 * llr_list[1]
        sm[-1] = 0.25 * llr_list[-2] + 0.75 * llr_list[-1]
        for i in range(1, len(llr_list) - 1):
            sm[i] = (0.25 * llr_list[i - 1] + 0.5 * llr_list[i]
                     + 0.25 * llr_list[i + 1])
        llr_list = sm
    if cap is not None:
        llr_list = [min(cap, max(-cap, float(x))) for x in llr_list]
    llr = tuple(float(x) for x in llr_list)
    return LLRCurve(channel=channel, relation=relation,
                    edges=tuple(float(x) for x in edges),
                    llr=llr,
                    support=tuple(int(x) for x in sup),
                    n_same=tuple(int(x) for x in n_same),
                    n_cross=tuple(int(x) for x in n_cross),
                    chance=0.0)
```

### `matching/m70/camera_adapter.py:139-353` — class `CameraTable`

```python
class CameraTable:
    """Mapping of opaque ``view_id`` strings to :class:`CameraPose`."""

    def __init__(self, poses: Iterable[CameraPose] = ()):
        self._poses: Dict[str, CameraPose] = {}
        for p in poses:
            if not isinstance(p, CameraPose):
                raise ValueError("CameraTable entries must be CameraPose")
            if p.view_id in self._poses:
                raise ValueError("duplicate view_id %r" % (p.view_id,))
            self._poses[p.view_id] = p

    # -- mapping protocol -------------------------------------------------
    def __getitem__(self, view_id: str) -> CameraPose:
        return self._poses[view_id]

    def __contains__(self, view_id: str) -> bool:
        return view_id in self._poses

    def __iter__(self):
        return iter(self._poses)

    def __len__(self) -> int:
        return len(self._poses)

    def keys(self):
        return self._poses.keys()

    def items(self):
        return self._poses.items()

    def values(self):
        return self._poses.values()

    def get(self, view_id: str, default=None):
        return self._poses.get(view_id, default)

    @property
    def view_ids(self) -> List[str]:
        return sorted(self._poses.keys())

    def __repr__(self):
        return "CameraTable(%d views)" % len(self._poses)

    # -- loaders ------------------------------------------------------------
    @classmethod
    def from_colmap_txt(cls, images_path, cameras_path=None) -> "CameraTable":
        """Parse COLMAP sparse text format.

        ``images.txt``: ``#`` comment lines, then per image TWO lines:
        line 1 ``IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME`` and
        line 2 the 2D point observations (skipped here).  The
        quaternion/translation map world -> camera
        (``x_cam = R x_world + t``); the centre is ``C = -R^T t``.

        ``cameras.txt`` (optional): ``CAMERA_ID MODEL WIDTH HEIGHT
        PARAMS...`` -- intrinsics are attached to poses by camera id.
        Malformed headers, non-finite quaternions/translations and
        improper rotations raise ValueError.
        """
        intrinsics_by_cam: Dict[str, dict] = {}
        if cameras_path is not None:
            for line in Path(cameras_path).read_text("utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                tok = line.split()
                if len(tok) < 4:
                    raise ValueError("malformed cameras.txt line: %r" % line)
                cam_id, model = tok[0], tok[1]
                try:
                    width, height = int(tok[2]), int(tok[3])
                    params = [float(x) for x in tok[4:]]
                except ValueError as exc:
                    raise ValueError(
                        "malformed cameras.txt line: %r" % line) from exc
                if not all(math.isfinite(x) for x in params):
                    raise ValueError("non-finite camera params: %r" % line)
                intrinsics_by_cam[cam_id] = dict(
                    model=model, width=width, height=height, params=params)
        poses = []
        lines = Path(images_path).read_text("utf-8").splitlines()
        #: [Build O] explicit 2-line record state machine: a header
        #: line (IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, >= 10
        #: tokens) is followed by exactly one 2D-points line (possibly
        #: blank).  The old int(tok[0]) heuristic misread long numeric
        #: points lines as headers and dropped images following a
        #: blank points line.
        expect_points = False
        for raw in lines:
            line = raw.strip()
            if line.startswith("#"):
                continue
            if expect_points:
                expect_points = False
                continue  # the 2D-points line (any content, incl. blank)
            if not line:
                continue  # blank separator before a header
            tok = line.split()
            if len(tok) < 10:
                raise ValueError("malformed images.txt header: %r" % line)
            try:
                int(tok[0])
                qw, qx, qy, qz = (float(tok[k]) for k in (1, 2, 3, 4))
                tx, ty, tz = (float(tok[k]) for k in (5, 6, 7))
            except ValueError as exc:
                raise ValueError(
                    "malformed images.txt header: %r" % line) from exc
            cam_id, name = tok[8], tok[9]
            if not all(math.isfinite(v)
                       for v in (qw, qx, qy, qz, tx, ty, tz)):
                raise ValueError("non-finite pose in images.txt: %r" % line)
            R = quaternion_to_R(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            centre = tuple(float(x) for x in (-(R.T @ t)))
            poses.append(CameraPose(
                view_id=name, R=tuple(map(tuple, R)), centre=centre,
                intrinsics=intrinsics_by_cam.get(cam_id)))
            expect_points = True
        if expect_points:
            raise ValueError(
                "images.txt ends after a header without its "
                "2D-points line: %r" % (lines[-1].strip(),))
        if not poses:
            raise ValueError("no images parsed from %s" % (images_path,))
        return cls(poses)

    @classmethod
    def from_co3d_annotations(cls, records_or_path, *,
                              convention: str = "colmap"
                              ) -> "CameraTable":
        """Parse CO3D annotations into a CameraTable.

        Accepted inputs: a path (``.json`` / ``.jsonl`` / ``.jgz``
        gzipped JSON), or a Python iterable of record dicts.  Records
        may be CO3D category documents (``{"frames": [...]}``) or flat
        per-frame dicts.  Per frame we read:

        - view id: ``view_id``, else ``image.path``, else
          ``image_name``/``image_id``;
        - rotation: ``viewpoint.R`` / ``viewpoint.camera_R`` /
          top-level ``camera_R`` / ``R`` (3x3 nested or flat-9);
        - translation: ``viewpoint.T`` / ``viewpoint.camera_t`` /
          top-level ``camera_t`` / ``T``;
        - intrinsics (optional): ``focal_length`` and
          ``principal_point`` as scalars or ``[fx, fy]`` / ``[px, py]``
          pairs (finite positive values required).

        CONVENTIONS (explicit, ``convention=`` parameter):

        - ``"colmap"`` (default): ``(R, T)`` is OpenCV/COLMAP
          world-to-camera, ``x_cam = R @ x_world + T`` (+x right,
          +y down, +z forward).  ``R_cv = R``, ``t_cv = T``,
          centre ``C = -R^T T``.
        - ``"pytorch3d"``: real CO3D v1/v2 annotations use the
          PyTorch3D convention ``X_cam = X_world @ R_p3d + T``
          (row-vector form; camera axes +x LEFT, +y UP, +z forward).
          With the proper rotation ``D = diag(-1, -1, 1)`` mapping
          p3d axes to OpenCV axes, ``R_cv = D @ R_p3d^T``,
          ``t_cv = D @ T``, centre ``C = -R_cv^T t_cv = -R_p3d @ T``.
          Use this for raw CO3D files.

        Either way the stored pose is OpenCV world-to-camera with
        det(R) = +1 validated.  Unknown conventions, missing keys,
        non-finite values and improper rotations raise ValueError.
        The unit tests pin both orientations by projecting known
        world points.
        """
        if convention not in ("colmap", "pytorch3d"):
            raise ValueError(
                "convention must be 'colmap' or 'pytorch3d' (got %r)"
                % (convention,))
        records = _co3d_records(records_or_path)
        poses = []
        for rec in records:
            if not isinstance(rec, Mapping):
                raise ValueError("CO3D record must be a mapping: %r"
                                 % (type(rec),))
            vid = (rec.get("view_id") or _dig(rec, "image", "path")
                   or rec.get("image_name") or rec.get("image_id"))
            if vid is None or str(vid) == "":
                raise ValueError("CO3D record missing view id: %r"
                                 % (sorted(rec.keys()),))
            vp = rec.get("viewpoint") or {}
            #: explicit None checks (never `or`): R/T may be np.ndarray
            #: values whose truthiness is ambiguous [Build N].
            Rraw = _first_present(vp, ("R", "camera_R"))
            if Rraw is None:
                Rraw = _first_present(rec, ("camera_R", "R"))
            Traw = _first_present(vp, ("T", "camera_t"))
            if Traw is None:
                Traw = _first_present(rec, ("camera_t", "T"))
            if Rraw is None or Traw is None:
                raise ValueError(
                    "CO3D record %r missing R/T (viewpoint.R/camera_R, "
                    "viewpoint.T/camera_t)" % (vid,))
            R_in = _as_rotation_3x3(Rraw, vid)
            t_in = np.asarray(Traw, dtype=np.float64)
            if t_in.shape != (3,) or not np.isfinite(t_in).all():
                raise ValueError("CO3D translation for %r must be 3 "
                                 "finite numbers" % (vid,))
            if convention == "pytorch3d":
                D = np.diag([-1.0, -1.0, 1.0])
                R = validate_rotation(D @ R_in.T)
                t = D @ t_in
            else:
                R, t = R_in, t_in
            centre = tuple(float(x) for x in (-(R.T @ t)))
            intr = _parse_co3d_intrinsics(vp, rec, vid)
            poses.append(CameraPose(
                view_id=str(vid), R=tuple(map(tuple, R)),
                centre=centre, intrinsics=intr))
        if not poses:
            raise ValueError("no CO3D frames parsed")
        return cls(poses)
```

### `matching/m70/camera_adapter.py:482-541` — def `build_frame_graph`

```python
def build_frame_graph(table: CameraTable, *, sin_min: float = 0.2,
                      sin_max: float = 0.6, max_neighbors=None
                      ) -> Dict[str, List[str]]:
    """Parallax-band neighbor graph (replaces ``CHAIN_SEGMENT``).

    For each ordered view pair (a, b): relative rotation
    ``R_b @ R_a^T`` with angle theta, and optical-axis angle phi
    between the cameras' world-frame z axes.  The edge a->b is kept
    when ALL of: ``theta <= 90deg``, the optical axes share a
    hemisphere (``dot(Ra[2], Rb[2]) > 0``),
    ``sin_min <= sin(theta) <= sin_max``, and
    ``sin(phi) >= sin_min``.  The angle cap + hemisphere clause are
    essential [Build N]: sin(150deg) = 0.5 lies inside the band, so
    a sin-only test admits 150-degree flips and opposite-hemisphere
    axis pairs.  The axis clause rejects roll-only pairs (pure
    rotation about the optical axis: theta can sit in-band while
    parallax is exactly zero) and duplicate views (theta = 0).

    Neighbors are sorted deterministically -- closest sin(theta) to
    the band midpoint first, ties by view_id -- and optionally
    truncated to ``max_neighbors``.  Every view appears as a key
    (possibly with an empty neighbor list).
    """
    if not (math.isfinite(sin_min) and math.isfinite(sin_max)
            and 0.0 <= sin_min <= sin_max <= 1.0):
        raise ValueError("require 0 <= sin_min <= sin_max <= 1 finite")
    if max_neighbors is not None and (not isinstance(max_neighbors, int)
                                      or max_neighbors < 0):
        raise ValueError("max_neighbors must be a non-negative int or None")
    mid = 0.5 * (sin_min + sin_max)
    ids = table.view_ids
    graph: Dict[str, List[str]] = {}
    for a in ids:
        Ra = table[a].R_array
        scored = []
        for b in ids:
            if b == a:
                continue
            Rb = table[b].R_array
            rel = Rb @ Ra.T
            theta = rotation_angle(rel)
            s_rel = math.sin(theta)
            axis_sin = float(np.linalg.norm(
                np.cross(Ra[2], Rb[2])))
            #: [Build N] sin alone is NOT enough: sin(150deg) = 0.5 sits
            #: inside the band, so cap the angle at <= 90deg and require
            #: the optical axes to share a hemisphere (dot > 0).  This
            #: rejects 150deg flips and opposite-hemisphere axis pairs
            #: (phi ~ 150deg, axis_sin = 0.5) that sin(theta) admits.
            if (theta <= math.pi / 2.0
                    and float(np.dot(Ra[2], Rb[2])) > 0.0
                    and sin_min <= s_rel <= sin_max
                    and axis_sin >= sin_min):
                scored.append((abs(s_rel - mid), b))
        scored.sort(key=lambda kv: (kv[0], kv[1]))
        nbrs = [b for _d, b in scored]
        if max_neighbors is not None:
            nbrs = nbrs[:max_neighbors]
        graph[a] = nbrs
    return graph
```

### `matching/m70/camera_adapter.py:439-479` — def `normalize_scale`

```python
def normalize_scale(table: CameraTable, *, pin_depths=None
                    ) -> Tuple[CameraTable, float]:
    """Divide camera centres by a robust per-sequence scale.

    Scale source (in order): the median of positive finite
    ``pin_depths`` when supplied, else the median distance of camera
    centres from their centroid.  Returns ``(new_table, scale)`` where
    every centre is ``C / scale`` (translations scale identically,
    ``t' = t / scale``).  Raises ValueError on non-finite/non-positive
    scale or when no centres are available -- a silent wrong scale is
    worse than a loud failure.
    """
    if pin_depths is not None:
        vals = [float(x) for x in pin_depths
                if x is not None and math.isfinite(float(x))
                and float(x) > 0]
        if not vals:
            raise ValueError("pin_depths contains no positive finite value")
        scale = float(np.median(vals))
    else:
        centres = [p.centre for p in table.values() if p.centre is not None]
        if len(centres) < 2:
            raise ValueError(
                "centre-based scale needs >= 2 poses with centres "
                "(or supply pin_depths)")
        C = np.asarray(centres, dtype=np.float64)
        d = np.linalg.norm(C - C.mean(axis=0), axis=1)
        d = d[d > _EPS]
        if d.size == 0:
            raise ValueError("all camera centres coincide; scale undefined")
        scale = float(np.median(d))
    if not math.isfinite(scale) or scale <= _EPS:
        raise ValueError("scale must be finite and > eps (got %r)" % scale)
    out = []
    for p in table.values():
        if p.centre is None:
            out.append(p)
        else:
            out.append(replace(p, centre=tuple(
                float(x) / scale for x in p.centre)))
    return CameraTable(out), scale
```

### `matching/m70/continuity.py:302-783` — def `build_channel_geometries`

```python
def build_channel_geometries(pm: PlaceMap, path: str, *,
                             top_k: int = TOP_K,
                             kernel_mode: str = KERNEL_MODE,
                             edge_graph_mode: str = "hybrid",
                             view_fields: Optional[frontend.ViewFields] = None
                             ) -> Dict[str, ChannelGeometry]:
    """The four typed continuity graphs for one view.

    [Part 4] ``emit_mode="top2"`` DELETED: each source Place keeps its
    ``top_k`` strongest edges (``"hard"`` sole path; the top-2-per-kind
    variant was never passed by the runner and only densified graphs).
    ``kernel_mode`` (default ``per_dim``) selects the agreement kernel.
    ``edge_graph_mode`` (default ``"hybrid"``): dense local spatial
    neighbours (LOCAL_K) plus sparse typed long-range links to feature-similar
    Places (LONG_RANGE_K); ``"all_pairs"`` scans every pair O(n^2) and
    ``"knn"`` restricts candidates to k=8 nearest spatial neighbors.
    [Part 4] STRUCTURE typing, additive-first BOUNDARY cue order and
    the local colour-step threshold are the SOLE path (the opt-in
    params and legacy fallbacks were deleted): typed STRUCTURE
    candidate enumeration + per-kind reserves, border_ownership /
    amodal_link evaluated before the collinear/parallel/cocircular
    early returns, contrast_step threshold capped at
    ``max(5.0, 3 * local-neighbour median dE)``.
    """
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
        raise ValueError("unknown edge_graph_mode %r" % (edge_graph_mode,))
    from matching.m70.placemap_readouts import _polarity_and_coherence, smoothed_grey_grad
    from matching.m70.placemap_v2_precompute import _view_precompute, colour_fields

    fields = frontend.load_fields(path) if view_fields is None else view_fields
    img, field = fields.image, fields.dense
    #: [1A.2] DenseNode positions/theta no longer feed near_th/near_coh
    #: (chromatic-contaminated); the log-lum pair below replaces them.

    #: [AUDIT 3] tangents read the SAME scale-proportional smoothed grey the
    #: map builder's gradients/Hessians use (no 1-px noise).
    grey, _sm, gx, gy, _mag = smoothed_grey_grad(img, pm.support_radius)
    L_map, A_map, B_map = colour_fields(img, pm.colour_constancy)

    n = len(pm.places)
    ids = pm.place_ids
    anchors = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
    extents = pm.extent
    supports = pm.support_radius
    frames = np.asarray([p.frame_angle for p in pm.places])
    rs = np.asarray([p.r_norm for p in pm.places])
    thetas = np.asarray([p.theta for p in pm.places])
    fams = [p.landmark for p in pm.places]

    #: per-place axial TANGENT: the image gradient at the anchor is the edge
    #: normal; its perpendicular is the tangent (axial [0, pi)).
    tang = np.zeros(n)
    gh, gw = grey.shape
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        normal_ax = math.atan2(float(gy[iy, ix]), float(gx[iy, ix])) % math.pi
        tang[i] = (normal_ax + math.pi / 2.0) % math.pi

    #: [v2.1] per-Place gradient coherence + signed isophote curvature
    #: (from the Place contract) gate flat-patch tangents and tell a
    #: C-curve (same curvature sign) from an S-curve (opposite sign).
    coh_place = np.zeros(n)
    for i, (x, y) in enumerate(anchors):
        _pol, _coh = _polarity_and_coherence(gx, gy, float(x), float(y),
                                             supports)
        coh_place[i] = float(_coh)
    curv = np.asarray([float(p.curvature_norm) for p in pm.places],
                      dtype=np.float64)

    #: [1A.2 restore of 3290bcd's Part 2C-GEO] orientation sources are
    #: the per-view precompute fields: BOUNDARY tangents/coherence
    #: derive from the pooled support-disk Di Zenzo tensor over the
    #: log-luminance + log-opponent gradients (multi-channel
    #: outer-product sums), and near_th/near_coh are a matched
    #: LUMINANCE pair (direction from the log-lum gradient at the
    #: anchor, coherence windowed over the Place support).
    #: DenseNode theta/coh are NOT used: node theta still carries the
    #: chromatic bank contribution and is not luminance shading
    #: evidence (the old chromatic fallback is deleted).  The
    #: single-pixel grey values above remain only as the zero-signal
    #: fallback when the pooled gate finds no energy.
    near_th = np.zeros(n)
    near_coh = np.zeros(n)
    _pc = _view_precompute(grey, img, supports)
    _gx_lg, _gy_lg = _pc["gx_lg"], _pc["gy_lg"]
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        gxv, gyv = float(_gx_lg[iy, ix]), float(_gy_lg[iy, ix])
        mag2_lum = gxv * gxv + gyv * gyv
        #: [Part 2C-GEO] pooled support-disk Di Zenzo tensor --
        #: replaces the single-pixel rank-1 tensor whose
        #: coherence was identically ~1 and whose tangent
        #: followed whichever channel dominated the anchor
        #: pixel.
        #: [S2.2-9] pooling is UNCONDITIONAL: the former
        #: single-pixel any-channel energy gate skipped pooling
        #: whenever the anchor pixel alone was flat, discarding
        #: valid disk structure (an edge beside the anchor).  The
        #: helper's own pooled-energy floor abstains instead.
        _pt, _pc_oh, _pe = _pooled_tensor_coherence(
            _gx_lg, _gy_lg, _pc["gx_o1"], _pc["gy_o1"],
            _pc["gx_o2"], _pc["gy_o2"], float(x), float(y),
            supports)
        if _pe > 1e-12:
            tang[i] = _pt
            coh_place[i] = _pc_oh
        #: [Build O] near_th/near_coh are a matched LUMINANCE pair:
        #: direction from the log-lum gradient, coherence windowed
        #: over the Place support.  The single-pixel Di Zenzo
        #: coherence is rank-1-degenerate for one gradient (== 1
        #: identically) and must not feed near_coh; the
        #: multi-channel coherence stays in coh_place (BOUNDARY).
        #: [S2.2-9] on a flat anchor pixel the direction falls back
        #: to the pooled window polarity (axial) instead of the
        #: fabricated 0.0 default, so a coherent window beside a
        #: flat anchor still carries its true normal.
        _pol_i, _coh_i = _polarity_and_coherence(
            _gx_lg, _gy_lg, float(x), float(y), supports)
        if mag2_lum > 1e-12:
            near_th[i] = math.atan2(gyv, gxv) % math.pi
        elif _pol_i is not None:
            near_th[i] = float(_pol_i) % math.pi
        near_coh[i] = float(_coh_i)

    from matching.m70 import contracts as CT
    descriptor_version = CT.descriptor_version_of_readouts(pm.readouts)
    #: [Part 3] v1-only: descriptor_version is validated by
    #: descriptor_version_of_readouts (v2 readouts now raise there).
    z_bnd = _normed(pm.readouts, "BOUNDARY", descriptor_version)
    z_col = _normed(pm.readouts, "COLOUR", descriptor_version)
    z_srf = _normed(pm.readouts, "SURFACE", descriptor_version)
    z_str = _normed(pm.readouts, "STRUCTURE", descriptor_version)
    #: [Part 3] v1-only: there is no COLOUR abstention (that was a v2
    #: mechanism); every Place carries colour.  `abst` stays as the
    #: all-False guard downstream consumers already accept.
    abst = np.zeros(n, dtype=bool)
    #: anchor Lab is [n48+3 : n48+6] = [51:54]; see _COLOUR_ANCHOR.
    labs = np.asarray([r.colour[_COLOUR_ANCHOR] for r in pm.readouts],
                      dtype=np.float64)
    #: [Part 2C-SRF] v1 SURFACE layout (contracts): 24 sector
    #: cells, then 24=roughness, 25=isotropy, 26=mean activity.
    rough = np.asarray([r.surface[24] for r in pm.readouts])
    act = np.asarray([r.surface[26] for r in pm.readouts])
    corner = np.asarray([r.boundary[24] for r in pm.readouts])
    junc = np.asarray([r.boundary[25] for r in pm.readouts])
    border_own = np.asarray([r.boundary[26] for r in pm.readouts],
                            dtype=np.float64)
    t_junc = np.asarray([r.boundary[28] if len(r.boundary) > 28 else 0.0
                         for r in pm.readouts], dtype=np.float64)
    vertex_junc = np.asarray([r.boundary[29] if len(r.boundary) > 29 else 0.0
                              for r in pm.readouts], dtype=np.float64)
    term = np.asarray([r.boundary[30] if len(r.boundary) > 30 else 0.0
                       for r in pm.readouts], dtype=np.float64)
    z_by_ch = {"BOUNDARY": z_bnd, "COLOUR": z_col,
                "SURFACE": z_srf, "STRUCTURE": z_str}
    #: [v2.2] true bilateral mirror axis of the view (principal axis of the
    #: object-centered Place cloud); used by STRUCTURE bilateral_symmetry.
    mirror_alpha = _estimate_mirror_axis(anchors, pm.centroid)

    #: [v2.1] step-branch thresholds: ABSOLUTE physical/noise-floor minimums
    #: (the view-internal 75th percentile is only an adaptive upper part).
    #: A uniform image therefore emits ZERO contrast_step / texture_boundary
    #: / fold_step edges instead of turning noise into ~25% of all pairs.
    pair_i, pair_j = np.triu_indices(n, k=1)
    if len(pair_i):
        #: [Part 3] v1 has no COLOUR abstention: every pair enters the
        #: percentile denominator (the v2 NaN-lab exclusion died with v2).
        dE = np.linalg.norm(labs[pair_i] - labs[pair_j], axis=1)
        med_dE = max(COLOUR_STEP_MIN_LAB,
                     float(np.percentile(dE, STEP_PERCENTILE))
                     if dE.size else COLOUR_STEP_MIN_LAB)
        rgh = np.abs(rough[pair_i] - rough[pair_j])
        acd = np.abs(act[pair_i] - act[pair_j])
        med_rgh = max(SURFACE_ROUGH_STEP_MIN,
                      float(np.percentile(rgh, STEP_PERCENTILE)))
        med_acd = max(SURFACE_ACT_STEP_MIN,
                      float(np.percentile(acd, STEP_PERCENTILE)))
    else:                                                     # pragma: no cover
        med_dE, med_rgh, med_acd = (COLOUR_STEP_MIN_LAB,
                                    SURFACE_ROUGH_STEP_MIN,
                                    SURFACE_ACT_STEP_MIN)
    if n > 1 and len(labs) == n:  # [Part 4] local threshold sole path
        #: [Build Z5] the legacy threshold is the view-global p75 of ALL
        #: pairwise chroma distances, but candidate pairs are local /
        #: feature-similar by construction, so genuine material steps
        #: (local dE ~5) sit far below it.  Cap the threshold at a
        #: LOCAL scale: 3x the median dE of spatial-neighbour pairs,
        #: floored at 5.0 (a clearly visible chroma shift; uniform
        #: views have local medians ~0 and still emit zero steps).
        _loc_d = []
        for _i in range(n):
            if len(abst) == n and bool(abst[_i]):
                continue
            _d = np.hypot(anchors[:, 0] - anchors[_i, 0],
                          anchors[:, 1] - anchors[_i, 1])
            for _j in np.argsort(_d, kind="stable")[1:1 + LOCAL_K]:
                _j = int(_j)
                if len(abst) == n and bool(abst[_j]):
                    continue
                _loc_d.append(float(np.linalg.norm(labs[_i] - labs[_j])))
        if _loc_d:
            med_dE = float(min(med_dE, max(5.0,
                                           3.0 * float(np.median(_loc_d)))))

    #: [Build A3 / Build F] sparse long-range feature-similar neighbours,
    #: computed INDEPENDENTLY PER CHANNEL from only that channel's normalized
    #: readouts (plus the shared spatial distance).  Concatenating all four
    #: channels here made shuffling COLOUR change STRUCTURE/SURFACE/BOUNDARY
    #: edges.  Each channel now has its own neighbour lists and its own
    #: long_range markers.
    feat_long: Dict[str, List[List[int]]] = {
        ch: [[] for _ in range(n)] for ch in CHANNELS}
    long_pairs_by_ch: Dict[str, set] = {ch: set() for ch in CHANNELS}
    if edge_graph_mode == "hybrid" and n > 1:
        d_xy = np.hypot(anchors[:, None, 0] - anchors[None, :, 0],
                        anchors[:, None, 1] - anchors[None, :, 1])
        for ch in CHANNELS:
            #: [1B.1] feature-dim slicing: metadata slots (BOUNDARY
            #: strength gate, COLOUR anchor/coarse) never enter the
            #: long-range feature distances.
            fv = _slice_feature_rows(
                np.asarray(z_by_ch[ch], dtype=np.float64))
            d_feat = np.sqrt(np.maximum(
                ((fv[:, None, :] - fv[None, :, :]) ** 2).sum(axis=2), 0.0))
            #: [Part 2C-IND] abstained COLOUR rows carry NO colour
            #: measurement: they must not enter the COLOUR long-range
            #: pool at all (neither as sources nor as neighbours --
            #: their zero rows would look like the perfect match).
            _ch_abst = abst if ch == "COLOUR" else None
            for ii in range(n):
                if _ch_abst is not None and len(_ch_abst) > ii \
                        and bool(_ch_abst[ii]):
                    feat_long[ch][ii] = []
                    continue
                order = np.argsort(d_feat[ii], kind="stable")
                picked: List[int] = []
                def _ok(j):
                    return _ch_abst is None or len(_ch_abst) <= j \
                        or not bool(_ch_abst[j])
                for jj in order:
                    j = int(jj)
                    if j == ii or not _ok(j):
                        continue
                    if d_xy[ii, j] >= supports:
                        picked.append(j)
                        if len(picked) >= LONG_RANGE_K:
                            break
                if len(picked) < LONG_RANGE_K:
                    for jj in order:
                        j = int(jj)
                        if j != ii and j not in picked and _ok(j):
                            picked.append(j)
                            if len(picked) >= LONG_RANGE_K:
                                break
                feat_long[ch][ii] = picked
                for j in picked:
                    long_pairs_by_ch[ch].add((ii, j))

    #: [Build Z5] typed STRUCTURE candidates (opt-in): containment pairs
    #: (centre place -> same-ray outer place) and bilateral mirror
    #: partners are far apart and feature-DISSIMILAR, so neither the
    #: local-KNN nor the feature-similar long-range lists ever contain
    #: them (measured 0/144 and 0/76 qualifying directed pairs in
    #: hybrid candidates).  Add bounded same-ray outward + mirror
    #: candidates per source for the STRUCTURE channel only.
    ray_cands: Optional[List[List[int]]] = None
    mirror_cands: Optional[List[List[int]]] = None
    if edge_graph_mode == "hybrid" and n > 1:  # [Part 4] typed sole path
        ray_cands = [[] for _ in range(n)]
        mirror_cands = [[] for _ in range(n)]
        for _i in range(n):
            _ray_far = []
            _ray_near = []
            _mir = []
            for _j in range(n):
                if _j == _i:
                    continue
                _dth = abs(_wrap_signed_pi(float(thetas[_i]),
                                           float(thetas[_j])))
                if _dth <= math.pi / 3.0 \
                        and float(rs[_j]) >= float(rs[_i]) + 0.25:
                    _ray_near.append((float(rs[_j]) - float(rs[_i]), _j))
                    if float(rs[_j]) >= 0.45:
                        #: far-outward same-ray: containment needs the
                        #: OUTER place at r >= 0.45, so nearest-outward
                        #: alone (r ~ 0.36) never qualifies.
                        _ray_far.append((_dth, float(rs[_j]) - float(rs[_i]),
                                         _j))
                _me = abs((float(thetas[_i]) + float(thetas[_j])
                           - 2.0 * float(mirror_alpha) + math.pi)
                          % TWO_PI - math.pi)
                if _me <= math.pi / 6.0:
                    _mir.append((_me, _j))
            _ray_far.sort()
            _ray_near.sort()
            _mir.sort()
            _picks = [j for _t, _d, j in _ray_far[:3]]
            for _d, j in _ray_near[:1]:
                if j not in _picks:
                    _picks.append(j)
            ray_cands[_i] = _picks
            mirror_cands[_i] = [j for _d, j in _mir[:3]]

    #: raw directed tuples per channel: (w, i, j, kind, bearing, dist, extra)
    out: Dict[str, List[Tuple[float, int, int, str, float, float,
                              Tuple[Tuple[str, float], ...]]]] = {
        ch: [] for ch in CHANNELS}
    for i in range(n):
        xi, yi = anchors[i]
        if edge_graph_mode == "knn":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            base_cands = [int(j) for j in np.argsort(dists_i, kind="stable")
                          if int(j) != i][:8]
            hybrid_local = None
        elif edge_graph_mode == "hybrid":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            hybrid_local = [int(j) for j in np.argsort(dists_i, kind="stable")
                            if int(j) != i][:LOCAL_K]
            base_cands = None
        else:
            base_cands = [j for j in range(n) if i != j]
            hybrid_local = None
        for ch in CHANNELS:
            if hybrid_local is not None:
                cands_j = sorted(set(hybrid_local) | set(feat_long[ch][i]))
                if ch == "STRUCTURE" and ray_cands is not None:
                    cands_j = sorted(set(cands_j) | set(ray_cands[i])
                                     | set(mirror_cands[i]))
            else:
                cands_j = base_cands
            for j in cands_j:
                xj, yj = anchors[j]
                dx, dy = xj - xi, yj - yi
                gap_px = math.hypot(dx, dy)
                if gap_px <= 0.0:                           # pragma: no cover
                    continue
                bearing = _wrap(math.atan2(dy, dx) - frames[i])
                dist = gap_px / extents
                gap_n = gap_px / supports
                chord = math.atan2(dy, dx)
                if ch == "BOUNDARY":
                    _emit_boundary(out[ch], i, j, gap_n, bearing, dist,
                                   chord, tang, coh_place, corner, junc, curv,
                                   z_bnd, kernel_mode, term=term, t_junc=t_junc,
                                   vertex_junc=vertex_junc,
                                   border_own=border_own)
                elif ch == "COLOUR":
                    _emit_colour(out[ch], i, j, gap_n, bearing, dist, anchors,
                                 labs, L_map, A_map, B_map, z_col, med_dE,
                                 kernel_mode, abstain=abst)
                elif ch == "SURFACE":
                    #: [Build O] NO abstain= here: `abst` is COLOUR's
                    #: mask (COLOUR slot 7) and must never suppress
                    #: SURFACE edges when RGB clips.  SURFACE abstains
                    #: only on its own non-finite readout data (_agr).
                    _emit_surface(out[ch], i, j, gap_n, bearing, dist, z_srf,
                                  rough, act, near_th, near_coh, med_rgh,
                                  med_acd, kernel_mode)
                else:
                    _emit_structure(out[ch], i, j, gap_n, bearing, dist, rs,
                                    thetas, z_str, kernel_mode,
                                    mirror_alpha=mirror_alpha,
                                    typed=True)

    #: [Build A3] store geometric continuity and photometric continuity
    #: SEPARATELY on every edge (extra fields), never only as one coupled
    #: weight.  The legacy ``weight`` remains for backward compatibility.
    for ch in CHANNELS:
        rows2 = []
        for w, i, j, kind, bearing, dist, extra in out[ch]:
            tmp_edge = GeometryEdge(a=ids[i], b=ids[j], kind=kind, weight=w,
                                    bearing=bearing, distance=dist, extra=extra)
            geom_c = geometry_only_weight(tmp_edge)
            photo_c = _agr(z_by_ch[ch], i, j,
                           READOUT_TEMPERATURE[ch], kernel_mode,
                           abstain=abst if ch == "COLOUR" else None)
            ex = tuple((k, v) for k, v in extra
                       if k not in ("geom_continuity", "photo_continuity",
                                    "long_range", "figure_weight"))
            #: [Build A3-patch] soft figure weight is stored separately as
            #: edge metadata.  [Build F] It NEVER overwrites the raw
            #: structural/geometric edge weight: colour-derived figure
            #: weighting is applied explicitly only by the pooling/scoring
            #: stages that opt in.
            fw_i = float(getattr(pm.places[i], "figure_weight", 1.0))
            fw_j = float(getattr(pm.places[j], "figure_weight", 1.0))
            fw_pair = min(max(fw_i, 0.0), max(fw_j, 0.0))
            ex = ex + (("figure_weight", fw_pair),)
            if (i, j) in long_pairs_by_ch[ch]:
                ex = ex + (("long_range", 1.0),)
            #: [Part 3] the v2-only BOUNDARY flag side-car extras died
            #: with the v2 descriptor (v1 flags live in the readouts).
            rows2.append((float(w), i, j, kind, bearing, dist,
                          ex + (("geom_continuity", float(geom_c)),
                                ("photo_continuity", float(photo_c)))))
        out[ch] = rows2

    geoms: Dict[str, ChannelGeometry] = {}
    for ch in CHANNELS:
        by_src: Dict[int, List[Tuple[float, int, int, str, float, float,
                                     Tuple[Tuple[str, float], ...]]]] = {}
        for row in out[ch]:
            if row[0] >= W_MIN:
                by_src.setdefault(row[1], []).append(row)
        kept: List[GeometryEdge] = []
        for a in sorted(by_src):
            #: [v2.2] channel-distinct neighbour priority: BOUNDARY prefers
            #: low-turn contour chains, COLOUR low-dE region links plus strong
            #: steps, SURFACE normal-consistent shading plus texture steps.
            rows = sorted(by_src[a],
                          key=lambda t: (-_row_priority(ch, t), -t[0],
                                         t[2], t[3]))
            if ch == "BOUNDARY":
                #: [Build A3] termination is a node property first: at most
                #: one termination edge per source, never a 45-78% swamp.
                term_seen = 0
                filtered = []
                for t in rows:
                    if t[3] == "termination":
                        if term_seen >= 1:
                            continue
                        term_seen += 1
                    filtered.append(t)
                rows = filtered
            cap = max(int(top_k), 1)
            #: [Build A3] reserve at most ONE sparse typed long-range link
            #: per source so feature-similar distant Places are not starved
            #: by dense local adjacency rows.
            long_rows = [r for r in rows
                         if dict(r[6]).get("long_range", 0.0) > 0.5]
            if long_rows:
                first_long = long_rows[0]
                rest = [r for r in rows if r is not first_long]
                if ch == "STRUCTURE":
                    rows = [first_long] + _select_structure_rows(
                        rest, cap - 1, typed=True)
                else:
                    rows = ([first_long] + rest[:max(cap - 1, 0)])
            elif ch == "STRUCTURE":
                rows = _select_structure_rows(rows, cap,
                                              typed=True)
            else:
                rows = rows[:cap]
            for w, ia, ib, kind, bearing, dist, extra in rows:
                kept.append(GeometryEdge(
                    a=ids[ia], b=ids[ib], kind=kind, weight=w, bearing=bearing,
                    distance=dist, extra=extra))
        if ch == "BOUNDARY" and kept:
            #: global cap: termination <= 15% of BOUNDARY edges (min 1).
            term_edges = [e for e in kept if e.kind == "termination"]
            max_term = max(1, int(0.15 * len(kept)))
            if len(term_edges) > max_term:
                term_edges.sort(key=lambda e: (-e.weight, e.a, e.b))
                drop = {id(e) for e in term_edges[max_term:]}
                kept = [e for e in kept if id(e) not in drop]
        kept.sort(key=lambda e: (e.a, e.b, e.kind))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(kept))
    #: [v2.1] edge reciprocity flag: extra["reciprocal"] = 1.0 when the
    #: reverse edge b -> a (SAME channel and SAME kind) also survives, else
    #: 0.0.  Edges stay directed (frame-relative bearings); correspondence
    #: gets a clean reciprocity cue from the stored extra.
    for ch in CHANNELS:
        g = geoms[ch]
        present = {(e.b, e.a, e.kind) for e in g.edges}
        new_edges = []
        for e in g.edges:
            if any(k == "reciprocal" for k, _v in e.extra):
                new_edges.append(e)
                continue
            recip = 1.0 if (e.a, e.b, e.kind) in present else 0.0
            new_edges.append(GeometryEdge(
                a=e.a, b=e.b, kind=e.kind, weight=e.weight,
                bearing=e.bearing, distance=e.distance,
                extra=tuple(e.extra) + (("reciprocal", recip),)))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(new_edges))
    return geoms
```

### `matching/m70/contracts.py:328-447` — class `Place`

```python
class Place:
    """One local Patch-Place in one view (Item 2's unit of shared identity)."""
    place_id: str
    view_id: str                    # f"{object_id}:{view_index}"
    object_id: str
    landmark: str                   # one of LANDMARK_FAMILIES
    anchor: Tuple[float, float]     # pixel (x, y) in the view image
    centroid: Tuple[float, float]   # perception-derived object centroid (pixel)
    extent: float                   # active-object extent scale (px), > 0
    frame_angle: float              # DIRECTED frame axis, canonical [0, 2*pi)
    r_norm: float                   # object-centered radius, r/extent, >= 0
    theta: float                    # object-centered angle in the directed frame, [0, 2*pi)
    curvature_norm: float           # scale-normalized supporting curvature
    n_rings: int                    # polar rings in the patch support
    n_sectors: int                  # angular sectors per ring
    #: [v2 / future fovea+3D hook] optional depth slot for the planned
    #: motion-grouped sparse constellation (x, y, z, sigma_z).  Defaults are
    #: inert 0.0: no 2D readout reads them yet, and no 3D machinery exists.
    #:
    #: [M70 Pack 1] ``observable_z`` is the observability gate for those
    #: slots.  HAZARD: ``z = 0.0`` alone is a SENTINEL for "never lifted",
    #: never a measurement of zero depth -- a reader MUST gate on
    #: ``observable_z`` (set True only by a lift whose Depth.observable was
    #: True) before trusting ``z`` / ``sigma_z``.  The default False keeps
    #: every pre-Pack-1 dict / JSON / frozen artifact loading unchanged
    #: (``from_dict`` reads the key with a False fallback, schema unchanged).
    z: float = 0.0
    sigma_z: float = 0.0
    observable_z: bool = False
    #: [Build A2] mask-free soft figure-ground weight in [0, 1].  1.0 means
    #: the figure gate abstained (cluttered / non-uniform backdrop) or the
    #: Place is fully figure; 0.0 means backdrop. Never a hard delete.
    figure_weight: float = 1.0
    #: [Build F2] boundary side-car flags carried on the Place for v2 edges
    #: (corner/junction/border_own/t_junction/vertex_junction/termination).
    #: Empty for v1 so the v1 serialized schema is byte-identical.
    edge_flags: Tuple[Tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ("place_id", "view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        if self.landmark not in LANDMARK_FAMILIES:
            raise ValueError("landmark %r not in %r" % (self.landmark, LANDMARK_FAMILIES))
        object.__setattr__(self, "anchor", _f2(self.anchor, "anchor"))
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "frame_angle", _mod2pi(self.frame_angle, "frame_angle"))
        r = _finite(self.r_norm, "r_norm")
        if r < 0.0:
            raise ValueError("r_norm must be >= 0, got %r" % (r,))
        object.__setattr__(self, "r_norm", r)
        object.__setattr__(self, "theta", _mod2pi(self.theta, "theta"))
        object.__setattr__(self, "curvature_norm", _finite(self.curvature_norm,
                                                           "curvature_norm"))
        z = _finite(self.z, "z")
        sz = _finite(self.sigma_z, "sigma_z")
        if sz < 0.0:
            raise ValueError("sigma_z must be >= 0, got %r" % (sz,))
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_z", sz)
        if not isinstance(self.observable_z, bool):
            raise ValueError("observable_z must be a JSON boolean")
        if self.observable_z and (not math.isfinite(z) or not math.isfinite(sz)
                                  or sz <= 0.0):
            raise ValueError("observable depth requires finite z and sigma_z > 0")
        fw = _finite(self.figure_weight, "figure_weight")
        if fw < 0.0 or fw > 1.0:
            raise ValueError("figure_weight must be in [0, 1], got %r" % (fw,))
        object.__setattr__(self, "figure_weight", fw)
        flags = tuple((str(k), _finite(v, "edge_flags"))
                      for k, v in (self.edge_flags or ()))
        object.__setattr__(self, "edge_flags", flags)
        for name in ("n_rings", "n_sectors"):
            n = int(getattr(self, name))
            if n < 1:
                raise ValueError("%s must be >= 1, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, n)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA_PLACE, "place_id": self.place_id, "view_id": self.view_id,
            "object_id": self.object_id, "landmark": self.landmark,
            "anchor": list(self.anchor), "centroid": list(self.centroid),
            "extent": self.extent, "frame_angle": self.frame_angle,
            "r_norm": self.r_norm, "theta": self.theta,
            "curvature_norm": self.curvature_norm,
            "n_rings": self.n_rings, "n_sectors": self.n_sectors,
            "z": self.z, "sigma_z": self.sigma_z,
            "observable_z": self.observable_z,
            "figure_weight": self.figure_weight,
        }
        #: v1 keeps the exact old serialization; v2 side-car flags are added
        #: only when present (atomic v2 metadata, no v1 schema break).
        if self.edge_flags:
            out["edge_flags"] = [[k, float(v)] for k, v in self.edge_flags]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Place":
        _schema(d, SCHEMA_PLACE)
        return cls(place_id=d["place_id"], view_id=d["view_id"], object_id=d["object_id"],
                   landmark=d["landmark"], anchor=tuple(d["anchor"]),
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   frame_angle=d["frame_angle"], r_norm=d["r_norm"], theta=d["theta"],
                   curvature_norm=d["curvature_norm"], n_rings=int(d["n_rings"]),
                   n_sectors=int(d["n_sectors"]), z=float(d.get("z", 0.0)),
                   sigma_z=float(d.get("sigma_z", 0.0)),
                   #: Older schema-v3 artifacts may omit this field.
                   observable_z=(d.get("observable_z", False)
                                 if isinstance(d.get("observable_z", False), bool)
                                 else (_ for _ in ()).throw(ValueError(
                                     "observable_z must be a JSON boolean"))),
                   figure_weight=float(d.get("figure_weight", 1.0)),
                   edge_flags=tuple((str(k), float(v)) for k, v in
                                    (d.get("edge_flags") or ())))
```

### `matching/m70/contracts.py:770-856` — class `PlaceMap`

```python
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"))
```

### `matching/m70/contracts.py:451-498` — class `PlaceReadouts`

```python
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_READOUTS, "place_id": self.place_id,
                **{c.lower(): list(getattr(self, c.lower())) for c in CHANNELS}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out
```

### `matching/m70/contracts.py:74-76` — const `READOUT_DIMS_V1`

```python
READOUT_DIMS_V1: Dict[str, int] = {
    "BOUNDARY": 58, "COLOUR": 61, "SURFACE": 33, "STRUCTURE": 29,
}
```

### `matching/m70/correspondence.py:49-50` — class `NoCorrespondence`

```python
class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""
```
