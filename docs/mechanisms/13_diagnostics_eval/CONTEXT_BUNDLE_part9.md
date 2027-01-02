### `scripts/pc_eval_video.py:1-1007`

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

import similarity_scoring.calibration as CAL
import fixed_features.frontend as frontend
from channels_placemap.placemap import build_place_map
from similarity_scoring.pipeline import StoredObject
from similarity_scoring.recognition import ViewGraph
from channels_placemap.continuity import build_channel_geometries
from motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from motion_ego_rigidity.fg_split import _spread_cells, split_bg_fg
import orchestrator.runner as R
from orchestrator.runner import Stage1Runner
from dataclasses import replace as _dc_replace  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
import motion_ego_rigidity.dorsal as _DOR
import geometry_3d.bundle3d as _B3D
import geometry_3d.camera_adapter as _CA
from similarity_scoring.correspondence import match_pair as _match_pair
from similarity_scoring.correspondence import NoCorrespondence as _NoCorr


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
        # [Commit 2] density-appropriate cap: the seeded enrollment
        # must not starve replenishment.  With the old fixed cap=900
        # a ~3,043-point enrollment decayed lane-by-lane to 900 live
        # tracks before replenishment could ever run (cap now floors
        # at the seeded enrollment size = frame coverage, never
        # below the 900 default).
        self.cap = max(self.cap, len(self.pos))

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


def enroll(frames, tag, tmp_root):  # [Commit G2/F29] coverage_fill param removed (sole path)
    """Stored object from frame 0 (no depth lift: observable_z False)."""
    d = Path(tmp_root) / tag
    d.mkdir(parents=True, exist_ok=True)
    p0 = d / "frame0.png"
    Image.fromarray(frames[0]).save(p0)
    view = frontend.load_view(str(p0))
    pm0 = build_place_map(str(p0), view_id="stored:0", object_id=tag,
                          descriptor_version="v1", view_input=view)  # [Part 3] was "v2"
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
            tracked_ids=fg_ids, bg_tracked_ids=ids,
            view_id=f"tracked:{t}", object_id=tag,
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

### `attention_memory/memory_attention.py:80-174` — class `AttentionConfig`

```python
class AttentionConfig:
    """Every knob of the memory-attention rule (Z5 literals retired
    to here: relax 0.66 -> tau_relax_median, veto 0.50 ->
    tau_veto_median, coast horizon 90 stays a runner gate-age
    concern, pair floor 8 -> min_pairs)."""
    min_places: int = 8
    min_pairs: int = 8
    coast_horizon_calls: int = 90
    min_cues: int = 3
    tau_relax_median: float = 0.62
    tau_relax_mean: float = 0.645
    # [Build Z7b] half-width of the borderline abstain band around
    # tau_relax_median: entry medians inside
    # [tau_relax_median - abstain_band, tau_relax_median + abstain_band]
    # abstain ("borderline_band") instead of knife-edge relaxing or
    # blindly holding.  Default 0.0 = disabled (Z6 contract preserved
    # bit-for-bit); the runner enables 0.04.  Width evidence (Z7a
    # traces, slot-0-relative): healthy-hold minima cat1 0.706 /
    # cat5 0.655, historical wrong-pm point 0.61; untouched cat3 was
    # NOT used to tune this (its 0.607 minimum is a check, not a fit).
    abstain_band: float = 0.0
    # [Build Z7f] bottom-up information-content floor for slot-0
    # freezing: freeze_anchor defers (returns False, counted on
    # MemoryAttention.deferred_low_info) while the candidate gated
    # build's snapshot_richness is below this floor, instead of
    # permanently locking slot 0 onto the first gated build even
    # when it spans a flat, low-information uniform surface.
    # Default 0.0 = disabled (Z6/Z7e contract preserved bit-for-bit:
    # richness is below 0.0 never); the live runner opts in.
    # Threshold evidence (fitted on synthetic archetypes + cat1/
    # cat5 gated builds ONLY; cat3/white measured afterwards as
    # untouched checks): with the audit-revised metric (stripped
    # COLOUR MAD + local BOUNDARY variation) accepted freeze
    # builds score cat1 t41 3.43 / cat5 t5 3.24; full gated-series
    # minima 2.86 (cat1) / 2.44 (cat5).  The runner floor sits
    # between the textured-flat synthetic archetype and the
    # weakest gated cat build (see tests for the archetype values
    # under this metric).
    freeze_min_info: float = 0.0
    # [Build Z7f audit revision] provisional warm-up: when the
    # floor is enabled, slot 0 freezes only after this many
    # CONSECUTIVE gated, richness-clearing frames whose stripped-
    # COLOUR prototypes stay within freeze_proto_gate of the
    # streak's first frame (common-fate/fg coherence proxy from
    # existing mats).  A low-info gated frame or a prototype jump
    # restarts the streak.  [Build Z7g bug #5] an UNGATED frame
    # also resets it (note_ungated_frame, called by the runner):
    # Z7f's neutral ungated handling let non-consecutive gated
    # builds complete the streak.  Inert when freeze_min_info == 0
    # (legacy).
    # Consecutive-frame prototype distances on cat1/cat5 gated
    # series: median ~0.9, p90 ~4-5, max 13.7 -- gate 15.0 sits
    # just above the genuine-motion max.
    freeze_warmup_frames: int = 3
    freeze_proto_gate: float = 15.0
    # [Build Z8d L7] pre-pop enclosure-contrast floor for slot-0
    # freezing: when > 0, freeze_anchor additionally defers while
    # the same-frame enclosure contrast at the candidate snapshot
    # anchors (median enc_map at anchors minus frame-border
    # median, measured by the RUNNER on the current frame -- never
    # a stale t-1 map, never an F-mask enc-delta that cannot exist
    # before the first pop) is below this floor.  Default 0.0 =
    # disabled (legacy bit-for-bit); the live runner opts in at
    # 0.05, calibrated from measured freeze-attempt contrasts:
    # cat1 attempts 0.063-0.161 (its gated-snapshot contrast p50
    # is ~0.01, so any floor >= ~0.1 would block slot 0
    # indefinitely), cat5 >= 0.318, cat3 >= 0.485, white >= 0.912.
    # The witness only ever DEFERS (streak reset, counted on
    # deferred_low_enc); it never loosens the richness floor or
    # the gating/warm-up guards, and an unmeasured contrast
    # (None) never defers.
    freeze_min_enc_contrast: float = 0.0
    # [L7 completion; Part 4 split] the fg-motion enclosure rescue
    # and the 10-frame provisional revocation (note_slot0_verdict)
    # are UNCONDITIONAL.  The border-fraction deferral and the
    # periodic-regularity (``median_reg``/L5c) deferral are DELETED:
    # both blocked legitimate freezes (border-touching subjects;
    # tabby fur rating 0.99 periodic).
    tau_veto_median: float = 0.55
    tau_veto_mean: float = 0.60
    min_low_cues: int = 2
    warn_floors: Tuple[Tuple[str, float], ...] = (
        ("COLOUR", 0.80), ("SURFACE", 0.70), ("BOUNDARY", 0.60),
        ("STRUCTURE", 0.55), ("COVERAGE", 0.62))
    slot0_floor_median: float = 0.50
    nonanchor_hold_median: float = 0.72
    # keyframe bank
    max_keyframes: int = 5
    admit_median_min: float = 0.80
    admit_mean_min: float = 0.78
    admit_slot0_median_min: float = 0.65
    admit_distinct_min: float = 0.15
    # memory-verified region expansion (defect-2 repair)
    expand_min_median: float = 0.60
    expand_pair_structure_min: float = 0.30
```

### `attention_memory/memory_attention.py:720-1202` — class `MemoryAttention`

```python
class MemoryAttention:
    """Pose-safe keyframe bank + multi-cue verdicts."""

    def __init__(self, cfg: Optional[AttentionConfig] = None):
        self.cfg = cfg or AttentionConfig()
        self._bank: list = []
        # [Build Z7f] freeze-guard observability: last candidate
        # richness seen by freeze_anchor and how many gated
        # candidates were deferred as low-information.
        self.last_freeze_info: Optional[float] = None
        self.deferred_low_info: int = 0
        # [Build Z8d L7] enclosure-witness observability (mirror).
        self.last_freeze_enc: Optional[float] = None
        self.deferred_low_enc: int = 0
        # [Build Z7f audit revision] warm-up streak observability.
        self.freeze_streak: int = 0
        self.deferred_warmup: int = 0
        self._streak_proto: Optional[np.ndarray] = None
        # [Part 4] provisional-revocation state (slot-0 age in frames
        # since freeze, consecutive veto streak, revocation count).
        # (deferred_border_frac / deferred_periodic_reg counters
        # deleted with their guards.)
        self.revoked_provisional: int = 0
        self._slot0_age: int = 0
        self._slot0_veto_streak: int = 0

    # -- bank management -------------------------------------------------
    @property
    def bank_size(self) -> int:
        return len(self._bank)

    @property
    def has_anchor(self) -> bool:
        return bool(self._bank)

    def freeze_anchor(self, snap: PlaceSnapshot,
                      enc_contrast: Optional[float] = None, *,
                      fg_motion_frac: Optional[float] = None) -> bool:
        """Slot 0: frozen forever from the first verified seeded
        build; never overwritten (anti-ratchet).

        [Build Z7f] when ``cfg.freeze_min_info > 0`` the candidate
        must also clear the bottom-up information-content floor
        (:func:`snapshot_richness`): a low-information gated build
        (places spanning one flat uniform surface) is DEFERRED --
        counted on ``deferred_low_info``, richness recorded on
        ``last_freeze_info`` -- and slot 0 stays open for a later,
        richer seeded build instead of locking forever onto the
        blanket.  Default floor 0.0 disables the guard entirely
        (legacy behaviour bit-for-bit)."""
        if self._bank or snap is None or not snap.gated:
            return False
        _floor = float(getattr(self.cfg, "freeze_min_info", 0.0) or 0.0)
        _efloor = float(getattr(
            self.cfg, "freeze_min_enc_contrast", 0.0) or 0.0)
        _info = None
        if _floor > 0.0 or _efloor > 0.0:
            _info = snapshot_richness(snap)
            self.last_freeze_info = _info
        # [p6ext audit] _as_float hoisted above its first use so
        # enc_contrast gets the same bool/finite guard as the
        # other guard kwargs (was a raw float()).
        def _as_float(_v):
            # [Audit fix 4] bool is an int subclass (True -> 1.0
            # would spuriously defer/rescue) and inf/nan are not
            # measurements: both read as unmeasured (None).
            if _v is None or isinstance(_v, bool):
                return None
            try:
                _val = float(_v)
            except (TypeError, ValueError):
                return None
            return _val if math.isfinite(_val) else None

        _enc_f = _as_float(enc_contrast)
        if _enc_f is not None:
            self.last_freeze_enc = _enc_f
        # [Part 4] border-fraction and periodic-regularity (L5c)
        # deferrals DELETED (see AttentionConfig note).  Unparseable
        # guard kwargs read as unmeasured (None): they never rescue
        # and must not raise out of freeze_anchor.
        # [Build Z8d L7] independent enclosure witness: a
        # near-zero-contrast candidate (anchors in open,
        # unenclosed surface) defers slot 0 exactly like a
        # low-information one.  Unmeasured (None) never defers.
        # [L7 completion] OR-branch rescue: strong moving-foreground
        # anchor coverage (>= 0.40) overrides the enclosure deferral
        # (the candidate is anchored on the moving subject even
        # though the frame enclosure contrast is low).
        _enc_low = (_efloor > 0.0 and _enc_f is not None
                    and _enc_f < _efloor)
        _fmf = _as_float(fg_motion_frac)
        _enc_rescue = (_fmf is not None and _fmf >= 0.40)  # [Part 4] unconditional
        if _enc_low and not _enc_rescue:
            self.deferred_low_enc += 1
            self.freeze_streak = 0
            self._streak_proto = None
            return False
        if _floor > 0.0:
            if _info < _floor:
                self.deferred_low_info += 1
                self.freeze_streak = 0
                self._streak_proto = None
                return False
            # [Build Z7f audit revision] provisional warm-up:
            # require freeze_warmup_frames consecutive gated,
            # richness-clearing frames with coherent stripped-
            # COLOUR prototypes before the permanent freeze.
            _warm = int(getattr(self.cfg, "freeze_warmup_frames", 3)
                        or 0)
            if _warm > 1:
                _proto = _colour_prototype(snap)
                _pgate = float(getattr(self.cfg, "freeze_proto_gate",
                                       15.0))
                if (_proto is not None and self._streak_proto is not None
                        and float(np.linalg.norm(
                            _proto - self._streak_proto)) > _pgate):
                    # view changed under the streak: restart here
                    self._streak_proto = _proto
                    self.freeze_streak = 1
                else:
                    if self._streak_proto is None and _proto is not None:
                        self._streak_proto = _proto
                    self.freeze_streak += 1
                if self.freeze_streak < _warm:
                    self.deferred_warmup += 1
                    return False
        self._bank.append(snap)
        # [L7 completion] the provisional-revocation clock starts
        # at freeze (10 frames to prove slot 0, then permanent).
        self._slot0_age = 0
        self._slot0_veto_streak = 0
        return True

    def note_slot0_verdict(self, verdict) -> bool:
        """[L7 completion] once-per-frame slot-0 verdict ageing.

        The runner calls this AT MOST once per frame (never from
        code paths that can run 0-2x per frame).  While the bank
        is non-empty and the slot-0 age is under 10 frames, each
        call ages slot 0 by one frame; at age 10 slot 0 is
        permanent and verdicts have no effect.  Within the
        provisional window: three CONSECUTIVE vetoes revoke the
        provisional freeze (bank cleared, streak/age/proto reset,
        ``revoked_provisional`` incremented, True returned so the
        runner can drop dependent state immediately); a hold
        resets the veto streak; an abstain neither increments nor
        resets it (absence of evidence is not evidence either
        way).  Inert (False, no state change) when the bank is empty.
        [Part 4] unconditional (the L7 flag is deleted)."""
        if not self._bank:
            return False
        if self._slot0_age >= 10:
            return False                       # permanent after frame 10
        self._slot0_age += 1
        action = getattr(verdict, "action", None)
        if action == "veto":
            self._slot0_veto_streak += 1
            if self._slot0_veto_streak >= 3:
                self._bank.clear()
                self.freeze_streak = 0
                self._streak_proto = None
                self._slot0_age = 0
                self._slot0_veto_streak = 0
                self.revoked_provisional += 1
                return True
        elif action == "hold":
            self._slot0_veto_streak = 0
        # abstain / unknown: streak untouched, never revokes here
        return False

    def note_ungated_frame(self) -> None:
        """[Build Z7g bug #5 fix] reset the provisional freeze
        warm-up streak.  The warm-up requires CONSECUTIVE gated,
        richness-clearing frames; Z7f left ungated frames neutral
        (neither advancing nor resetting), so gated builds
        separated by ungated frames could still complete a
        'consecutive' streak.  The runner calls this on every
        ungated frame before slot 0 freezes.  Once the bank is
        frozen the streak is meaningless and untouched."""
        if not self._bank:
            self.freeze_streak = 0
            self._streak_proto = None

    def distinctness(self, cand: PlaceSnapshot) -> float:
        """Fraction of candidate anchors with no bank anchor within
        one support radius (0 when the bank is empty/unmeasured)."""
        if not self._bank or cKDTree is None:
            return 0.0
        sup = float(cand.support_radius
                    or self._bank[0].support_radius or 0.0)
        if sup <= 0.0:
            return 0.0
        bank_anchors = np.vstack([e.anchors for e in self._bank])
        tree = cKDTree(bank_anchors)
        dist, _ = tree.query(cand.anchors, distance_upper_bound=sup)
        return float((~np.isfinite(dist)).mean())

    def consider_admission(
            self, cand: PlaceSnapshot
    ) -> Tuple[bool, AttentionVerdict, float]:
        """Admit ``cand`` as a new keyframe iff it clearly verifies
        against the bank AND is sufficiently distinct in layout.
        Slot 0 must never be bypassed: with an empty bank this only
        freezes the anchor (via :meth:`freeze_anchor` callers)."""
        verdict = self.verify(cand)
        distinct = self.distinctness(cand)
        cfg = self.cfg
        ok = (cand.gated and self._bank
              and len(self._bank) < cfg.max_keyframes
              and verdict.median_score is not None
              and verdict.median_score >= cfg.admit_median_min
              and (verdict.combined_score or 0.0) >= cfg.admit_mean_min
              and (verdict.slot0_median is None
                   or verdict.slot0_median >= cfg.admit_slot0_median_min)
              and distinct >= cfg.admit_distinct_min)
        if ok:
            self._bank.append(cand)
        return bool(ok), verdict, distinct

    # -- verification ------------------------------------------------------
    def _score_bank(self, cand: PlaceSnapshot) -> list:
        return [score_against(entry, cand, self.cfg)
                for entry in self._bank]

    def verify(self, cand: Optional[PlaceSnapshot]) -> AttentionVerdict:
        """Best-entry multi-cue verdict for a candidate snapshot."""
        cfg = self.cfg
        base = AttentionVerdict(action="abstain", combined_score=None,
                                median_score=None,
                                cue_scores={c: None for c in ALL_CUES},
                                active_kf_count=len(self._bank))
        if cand is None:
            base.reason = "bad_snapshot"
            return base
        if not self._bank:
            base.reason = "no_bank"
            return base
        # [Build Z7e regime contract] A gated/ungated candidate
        # mismatch no longer abstains wholesale.  Bank entries are
        # frozen/admitted gated-only (descriptor regime pure), but
        # LIVE builds are legitimately ungated whenever the motion
        # gate abstains (cold start, still subject, caller fg mask)
        # -- that is a production regime, not an error, and the Z7d
        # harness's post-hoc snapshot-flag flips were papering over
        # exactly this.  score_against abstains per-cue where the
        # descriptor spaces genuinely differ (STRUCTURE: object
        # frame + landmark-population density), while the patch-local
        # cues (COLOUR/SURFACE/BOUNDARY) and COVERAGE remain
        # comparable -- measured on same-image gated-vs-ungated
        # builds: COLOUR 0.84 / SURFACE 1.00 / BOUNDARY 0.82.
        # The verdict still carries regime_guarded=True whenever the
        # surviving report was scored cross-regime, and min_cues /
        # min_pairs abstentions below still apply unchanged.
        # Cross-regime HOLDs are honoured; veto/relax downgrade to
        # abstain further below (destructive actions need full-cue
        # evidence).
        scored = self._score_bank(cand)
        slot0 = scored[0]
        best_i, best = 0, slot0
        for i, ps in enumerate(scored):
            if ps.median is not None and (
                    best.median is None or ps.median > best.median):
                best_i, best = i, ps
        avail = [best.cue_scores[c] for c in ALL_CUES
                 if best.cue_scores.get(c) is not None]
        base.cue_scores = dict(best.cue_scores)
        base.n_matched = best.n_matched
        base.best_kf = best_i if best.n_matched else None
        base.slot0_median = slot0.median
        base.regime_guarded = best.regime_guarded
        base.active_kf_count = len(self._bank)
        if best.n_matched < cfg.min_pairs:
            base.reason = "too_few_pairs"
            return base
        if len(avail) < cfg.min_cues:
            base.reason = "too_few_cues"
            return base
        # Anti-hostage combine across entries: the frozen anchor
        # holds on its own verdict.  A non-anchor keyframe may
        # rescue a pose the anchor no longer recognises only with
        # a STRONG match (median >= nonanchor_hold_median) and
        # only while the anchor does not egregiously disagree --
        # a merely-adequate extra entry (cat5 wrong lock vs the
        # legitimately admitted t49 keyframe: median 0.638 vs
        # slot-0 0.607) must not vouch for a false lock.  An
        # abstaining anchor (no measurable overlap, e.g. a rotated
        # pose) does not block a strong keyframe rescue.
        # [p6ext audit] an under-cued slot 0 (fewer available cues
        # than cfg.min_cues -- a cross-regime or partially scored
        # frozen anchor) abstains as too_few_cues without _classify:
        # it must neither hold on its own nor veto/block a valid
        # keyframe rescue via the floor-median test below.  A fully
        # cued slot 0 keeps the _classify verdict (and its veto).
        slot0_avail = [slot0.cue_scores[c] for c in ALL_CUES
                       if slot0.cue_scores.get(c) is not None]
        slot0_under_cued = len(slot0_avail) < cfg.min_cues
        if slot0_under_cued:
            slot0_action, slot0_reason = "abstain", "too_few_cues"
        else:
            slot0_action, slot0_reason = _classify(slot0, cfg)
        best_action, best_reason = _classify(best, cfg)
        report, report_i = best, best_i
        if slot0_action == "hold":
            action, reason = "hold", "verified"
            report, report_i = slot0, 0
        elif best_action == "hold" and best_i != 0 \
                and best.median is not None \
                and best.median >= cfg.nonanchor_hold_median \
                and (slot0_under_cued or slot0.median is None
                     or slot0.median >= cfg.slot0_floor_median):
            action, reason = "hold", "verified_keyframe"
        elif slot0_action == "veto" and best_action == "veto":
            action, reason = "veto", "multi_cue_veto"
        elif slot0_action == "abstain" and best_action == "abstain":
            if "borderline_band" in (slot0_reason, best_reason):
                # [Build Z7b] scored but borderline: keep the best
                # report (median/cues stay visible to consumers such
                # as memory-verified seeding expansion).
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "unscorable"
                report = None
        elif slot0_action == "abstain" and best_action == "hold":
            # [Build Z7a fix] unscorable anchor + merely-adequate
            # non-anchor entry: neither verifies nor refutes --
            # abstain honestly instead of falling through to relax.
            # [Build Z7b] a borderline (band) anchor abstention is
            # labelled as such rather than as unscorable.
            if slot0_reason == "borderline_band":
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "anchor_unscorable_weak_keyframe"
        elif slot0_action == "veto":
            # [Build Z7f audit fix] the frozen anchor vetoes and no
            # keyframe met the rescue bar above: the anchor's veto
            # stands.  (Previously this fell into the generic else
            # and emitted relax/"verified" -- _classify's hold
            # reason leaking through a veto override.)
            action, reason = "veto", "slot0_floor_failed"
        else:
            action, reason = "relax", best_reason
        # [Build Z7e regime contract, safety half] cross-regime
        # evidence may HOLD (positive match on the comparable cues)
        # but may not VETO or RELAX: those are the destructive /
        # region-releasing actions consumers act on (the motion
        # gate clears its coasted region on veto), and they must
        # rest on full-cue evidence.  A cross-regime veto/relax is
        # downgraded to an honest abstention (median/cues stay
        # visible for diagnostics; matched-anchor expansion is
        # separately gated on hold, see matched_anchors).
        if cand.gated != self._bank[0].gated \
                and action in ("veto", "relax"):
            action, reason = "abstain", "regime_guarded_abstain"
        if report is not None:
            base.cue_scores = dict(report.cue_scores)
            base.n_matched = report.n_matched
            base.best_kf = report_i if report.n_matched else None
            base.regime_guarded = report.regime_guarded
            base.median_score = report.median
            base.combined_score = report.mean
        else:
            base.median_score = None
            base.combined_score = None
        base.action = action
        base.reason = reason
        return base

    def matched_anchors(self, cand: Optional[PlaceSnapshot],
                        verdict: Optional[AttentionVerdict] = None
                        ) -> Optional[np.ndarray]:
        """Current-map anchors verified against the bank (best
        entry's greedy pairs, STRUCTURE-cosine gated when available)
        -- the memory-verified cloud for region seeding.  None when
        the candidate does not verify (never expand on faith)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z7e] cross-regime expansion requires an actual
        # hold (borderline-band medians stay visible for same-
        # regime consumers; cross-regime pairs have no STRUCTURE
        # gate, so the verdict itself must carry the verification).
        # [Build Z9.5 F4] hold required UNCONDITIONALLY: same-regime
        # pairs DO have a STRUCTURE gate, but a same-regime veto /
        # relax / abstain verdict means the bank entry contradicts
        # the candidate -- expanding on it seeds the figure from a
        # rejected snapshot (slot0 veto 0.301 must not expand kf1).
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
            idx = ps.cand_idx[keep]
        else:
            idx = ps.cand_idx
        if len(idx) < self.cfg.min_pairs:
            return None
        return cand.anchors[idx]

    def matched_anchor_pairs(
            self, cand: Optional[PlaceSnapshot],
            verdict: Optional[AttentionVerdict] = None,
            with_idx: bool = False
            ) -> Optional[Tuple]:
        """[Build Z7e] :meth:`matched_anchors` plus the per-pair
        multi-cue descriptor cosine (median over the cues that
        scored for that pair; STRUCTURE abstains cross-regime).

        Returns ``(anchors, pair_cos)`` aligned row-for-row (plus
        candidate-snapshot row indices when ``with_idx=True``, for
        callers that intersect the pairs with a per-place mask
        such as current-frame foreground identity), or ``None``
        exactly when :meth:`matched_anchors` would return ``None``
        (same verdict gates, same STRUCTURE pair gate).
        The figure seed filter consumes ``pair_cos`` as its
        appearance evidence (see ``figure.filter_seed_points``), so
        the production path computes it here instead of callers
        recomputing descriptor cosines ad hoc -- and, crucially,
        with honest snapshot regime flags (no flag mutation)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z9.5 F4] hold required unconditionally (see
        # matched_anchors); regime_guarded only affects cue gating.
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        ref = self._bank[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
        else:
            keep = np.ones(len(ps.cand_idx), bool)
        idx = np.flatnonzero(keep)
        if len(idx) < self.cfg.min_pairs:
            return None
        # per-pair median cosine over the scored descriptor cues
        cols = []
        for cue in DESCRIPTOR_CUES:
            if ps.regime_guarded and cue == "STRUCTURE":
                continue  # cross-regime: not comparable (see verify)
            if cue == "COLOUR" and ref.mats[cue].shape[1] == 8:
                # [Build Z7f audit fix] same v2 masking as
                # score_against: metadata slots excluded, pairs
                # without a chromatic measurement on both sides
                # contribute NaN (nanmedian over remaining cues).
                # [Phase A] v2-stub-only, as in score_against:
                # production v1 COLOUR (61 dims) has no metadata
                # tail and takes the plain full-width cosine.
                _, cos = _median_cosine(
                    ref.mats[cue], cand.mats[cue],
                    ps.ref_idx, ps.cand_idx, 1,
                    use_cols=slice(0, 6),
                    pair_valid=_colour_pair_valid(
                        ref.mats[cue], cand.mats[cue],
                        ps.ref_idx, ps.cand_idx))
            else:
                _, cos = _median_cosine(ref.mats[cue], cand.mats[cue],
                                        ps.ref_idx, ps.cand_idx, 1)
            cols.append(cos)
        if not cols:
            return None
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            pair_cos = np.nanmedian(np.vstack(cols), axis=0)
        pair_cos = np.where(np.isfinite(pair_cos), pair_cos, 0.0)
        sel = idx
        if with_idx:
            return (cand.anchors[ps.cand_idx[sel]], pair_cos[sel],
                    ps.cand_idx[sel])
        return cand.anchors[ps.cand_idx[sel]], pair_cos[sel]
```

### `attention_memory/provisional_seeds.py:27-58` — def `provisional_pop_is_flood`

```python
def provisional_pop_is_flood(mask, kept_pts, link_radius):
    """(is_flood, info) for a provisional-source grown mask.

    Flood signature: the grown region covers a large frame
    fraction while the kept seed points support only a small part
    of it (seeds clustered on enclosed background; growth leaked
    through stripped exterior walls).  ``info`` carries the
    measured maskfrac + seed-coverage for seed_info reporting.
    """
    m = np.asarray(mask, bool)
    h, w = m.shape
    frac = float(m.mean()) if m.size else 0.0
    info = {"mask_frac": frac, "seed_cov": None}
    if frac <= PROVISIONAL_SPARSE_FRAC:
        return False, info
    cov = 0.0
    pts = np.asarray(kept_pts, float) if kept_pts is not None \
        else np.zeros((0, 2))
    if len(pts):
        from scipy.ndimage import binary_dilation
        sm = np.zeros((h, w), bool)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        sm[yi, xi] = True
        dil = binary_dilation(
            sm, iterations=max(1, int(round(float(link_radius)))))
        cov = float((m & dil).sum()) / max(int(m.sum()), 1)
    info["seed_cov"] = cov
    flood = bool(frac > PROVISIONAL_MASK_FRAC_MAX
                 or (frac > PROVISIONAL_SPARSE_FRAC
                     and cov < PROVISIONAL_SPARSE_COV_MAX))
    return flood, info
```

### `channels_placemap/continuity.py:410-1060` — def `build_channel_geometries`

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
    from channels_placemap.placemap_readouts import _polarity_and_coherence, smoothed_grey_grad
    from channels_placemap.placemap_v2_precompute import _view_precompute, colour_fields

    fields = frontend.load_fields(path) if view_fields is None else view_fields
    img, field = fields.image, fields.dense
    #: [1A.2] DenseNode positions/theta no longer feed near_th/near_coh
    #: (chromatic-contaminated); the log-lum pair below replaces them.

    #: [AUDIT 3] tangents read the SAME scale-proportional smoothed grey the
    #: map builder's gradients/Hessians use (no 1-px noise).
    grey, _sm, gx, gy, _mag = smoothed_grey_grad(img, pm.support_radius)
    #: [Commit B/F6] trust the build-time stored verdict: a stored
    #: 'border_illuminant' means the view gate passed at build time.
    L_map, A_map, B_map = colour_fields(
        img, pm.colour_constancy,
        uniform_gate=(True if pm.colour_constancy == "border_illuminant"
                      else None))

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
    place_E = np.zeros(n)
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
        place_E[i] = _pe
        if _pe >= F25_TENSOR_E_MIN:
            tang[i] = _pt
            coh_place[i] = _pc_oh
        else:
            #: [Commit F25] pooled tensor abstains below the absolute
            #: energy floor: zero the polarity-fallback coherence too
            #: (no coherence claim from noise energy; the single-pixel
            #: tangent fallback remains for flag-cue turns only).
            coh_place[i] = 0.0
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
        #: [Commit F25] absolute anchor-energy floor (was 1e-12 on
        #: mag^2: flat-noise anchors passed with random directions);
        #: below it the window-polarity fallback (S2.2-9) applies.
        if mag2_lum > F25_ANCHOR_MAG2_MIN:
            near_th[i] = math.atan2(gyv, gxv) % math.pi
        elif _pol_i is not None:
            near_th[i] = float(_pol_i) % math.pi
        near_coh[i] = float(_coh_i)

    #: [Commit F25] per-view low-quartile MAD noise floor: sigma_e is
    #: the mean summed pixel energy over the frame's lowest-energy
    #: quartile (the quietest pixels carry the sensor-noise estimate;
    #: textured views keep sigma_e ~ 0 because their quiet quartile is
    #: genuinely flat, so only the absolute floor binds there).
    _epix = (_pc["gx_lg"] ** 2 + _pc["gy_lg"] ** 2
             + _pc["gx_o1"] ** 2 + _pc["gy_o1"] ** 2
             + _pc["gx_o2"] ** 2 + _pc["gy_o2"] ** 2)
    if _epix.size:
        _q25 = float(np.percentile(_epix, 25.0))
        _sigma_e = float(_epix[_epix <= _q25].mean())
    else:                                                  # pragma: no cover
        _sigma_e = 0.0
    _flat_e_max = max(F25_TENSOR_E_MIN,
                      min(F25_MAD_MULT * _sigma_e, F25_MAD_E_CEIL))
    flat_places = place_E <= _flat_e_max
    #: [Post-H fixup] view-level flat fraction: when (nearly) every
    #: place is flat the view is degenerate noise and the F25 gates
    #: stay absolute; on a mixed view (a real object with flat
    #: interiors) the STRUCTURE geometry kinds must still emit for
    #: flat-region pairs -- their weights derive from anchor geometry
    #: (r, theta, gap), not from Lab/texture MAD noise, and gating
    #: them wiped adjacency/radial_layout on the cat videos.
    _flat_frac = float(flat_places.mean()) if n else 0.0
    #: [Post-H fixup] scale-relative adjacency threshold.  The legacy
    #: absolute gate gap_n <= 0.35 assumed anchor spacing well under
    #: half a support radius; with the current min-separation ladder
    #: the nearest-neighbour floor sits at ~0.40 gap_n on the cat
    #: videos, so adjacency could never emit (0 rows on cat5/white).
    #: "Adjacent" means immediate spatial neighbours: 1.5x the
    #: view's median nearest-neighbour gap (floored at the legacy
    #: 0.35, capped at one support radius).
    _adj_gap_max = 0.35
    if n > 1:
        _dnn = np.hypot(anchors[:, None, 0] - anchors[None, :, 0],
                        anchors[:, None, 1] - anchors[None, :, 1])
        np.fill_diagonal(_dnn, np.inf)
        _nn_med = float(np.median(_dnn.min(axis=1))) / float(supports)
        _adj_gap_max = min(1.0, max(0.35, 1.5 * _nn_med))
    if flat_places.any():
        coh_place[flat_places] = 0.0

    import contracts.contracts as CT
    descriptor_version = CT.descriptor_version_of_readouts(pm.readouts)
    #: [Part 3] v1-only: descriptor_version is validated by
    #: descriptor_version_of_readouts (v2 readouts now raise there).
    z_bnd = _normed(pm.readouts, "BOUNDARY", descriptor_version)
    z_col = _normed(pm.readouts, "COLOUR", descriptor_version)
    z_srf = _normed(pm.readouts, "SURFACE", descriptor_version)
    z_str = _normed(pm.readouts, "STRUCTURE", descriptor_version)
    #: [Commit B/F4] REAL colour abstention (was an all-False stub):
    #: a Place whose support disk is < 50% colour-valid (clipped /
    #: shadow / beyond the illuminant gate) carries no trustworthy
    #: colour measurement, so _emit_colour/_agr abstain on pairs
    #: touching it instead of comparing fabricated Lab values.
    #: valid_col is the same strict mask the map builder used.
    abst = np.zeros(n, dtype=bool)
    _vc_abst = _pc.get("valid_col") if isinstance(_pc, dict) else None
    if _vc_abst is not None:
        _vc_abst = np.asarray(_vc_abst, dtype=bool)
        _r_abst = max(1, int(round(float(supports))))
        for _ai, (_ax, _ay) in enumerate(anchors):
            _ix = int(round(np.clip(_ax, 0, gw - 1)))
            _iy = int(round(np.clip(_ay, 0, gh - 1)))
            _box = _vc_abst[max(0, _iy - _r_abst):_iy + _r_abst + 1,
                            max(0, _ix - _r_abst):_ix + _r_abst + 1]
            if _box.size == 0 or float(_box.mean()) < 0.5:
                abst[_ai] = True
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
    #: [Commit E/F21] per-place owner-direction vectors (Place field;
    #: (0,0) absent sentinel on legacy maps).
    own_vec = np.asarray([getattr(p, "border_own_vec", (0.0, 0.0))
                          for p in pm.places], dtype=np.float64)
    if own_vec.ndim != 2 or own_vec.shape[1] < 2:
        own_vec = np.zeros((n, 2), dtype=np.float64)
    t_junc = np.asarray([r.boundary[28] if len(r.boundary) > 28 else 0.0
                         for r in pm.readouts], dtype=np.float64)
    vertex_junc = np.asarray([r.boundary[29] if len(r.boundary) > 29 else 0.0
                              for r in pm.readouts], dtype=np.float64)
    term = np.asarray([r.boundary[30] if len(r.boundary) > 30 else 0.0
                       for r in pm.readouts], dtype=np.float64)
    z_by_ch = {"BOUNDARY": z_bnd, "COLOUR": z_col,
                "SURFACE": z_srf, "STRUCTURE": z_str}
    #: [Commit F/F9] per-channel validity matrices ([n x full-width]
    #: bool, aligned with z_by_ch BEFORE feature slicing) from the
    #: emitted per-slot masks; a channel is None when NO readout
    #: carries masks (legacy maps keep the row-abstain path only).
    #: Missing/short masks count as all-valid rows (legacy
    #: synthetic/sidecar readouts).
    def _valid_matrix(_ch):
        _rows = [getattr(_r, _ch.lower() + "_valid", None)
                 for _r in pm.readouts]
        if all(_v is None for _v in _rows):
            return None
        _w = int(z_by_ch[_ch].shape[1])
        _m = np.ones((n, _w), dtype=bool)
        for _i, _v in enumerate(_rows):
            if _v is not None and len(_v) == _w:
                _m[_i] = np.asarray(_v, dtype=bool)
        return _m

    valid_by_ch = {ch: _valid_matrix(ch) for ch in CHANNELS}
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
        #: sit far below the global p75.  Cap the threshold at a LOCAL
        #: scale: 3x the median dE of spatial-neighbour pairs.
        #: [Commit F26] the cap floor is COLOUR_STEP_MIN_LAB (8.0, the
        #: documented absolute minimum above), reconciling the former
        #: hardcoded 5.0 which let the local path undercut the floor
        #: the global path enforces; sub-8 dE "steps" remain
        #: sub-threshold by design (uniform views still emit zero).
        #: [Commit F26] SURFACE caps mirror the COLOUR rule exactly
        #: (was global-p75 only): same LOCAL_K neighbour samples,
        #: 3x local median, floored at the channel's documented
        #: absolute minimum; SURFACE has no abstain mask [Build O],
        #: so its local samples are unfiltered.
        _loc_d = []
        _loc_r = []
        _loc_a = []
        for _i in range(n):
            _d = np.hypot(anchors[:, 0] - anchors[_i, 0],
                          anchors[:, 1] - anchors[_i, 1])
            _nbrs = [int(_j) for _j in
                     np.argsort(_d, kind="stable")[1:1 + LOCAL_K]]
            _i_abst = len(abst) == n and bool(abst[_i])
            for _j in _nbrs:
                _loc_r.append(abs(float(rough[_i] - rough[_j])))
                _loc_a.append(abs(float(act[_i] - act[_j])))
                if _i_abst or (len(abst) == n and bool(abst[_j])):
                    continue
                _loc_d.append(float(np.linalg.norm(labs[_i] - labs[_j])))
        if _loc_d:
            med_dE = float(min(med_dE, max(COLOUR_STEP_MIN_LAB,
                                           3.0 * float(np.median(_loc_d)))))
        if _loc_r:
            med_rgh = float(min(med_rgh, max(SURFACE_ROUGH_STEP_MIN,
                                             3.0 * float(np.median(_loc_r)))))
        if _loc_a:
            med_acd = float(min(med_acd, max(SURFACE_ACT_STEP_MIN,
                                             3.0 * float(np.median(_loc_a)))))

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
                #: [Commit F27] the fallback fill above may pick NEARBY
                #: places (distance gate dropped to fill the quota);
                #: only genuinely far picks earn the long_range tag --
                #: a nearby pair labelled long_range corrupted the
                #: per-source long-link reserve downstream.
                for j in picked:
                    if d_xy[ii, j] >= supports:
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
                    #: [Post-H fixup] the former rs[_j] >= 0.45 gate on
                    #: _ray_far was the pre-F28 absolute-band proxy in
                    #: candidate generation: it dropped genuinely
                    #: enclosed pairs with r_hi < 0.45 (r_lo + rho <=
                    #: r_hi satisfiable) before _emit_structure's real
                    #: enclosure test could judge them.  Candidates now
                    #: flow through; F28 decides.
                    _ray_far.append((_dth, float(rs[_j]) - float(rs[_i]),
                                     _j))
                _me = abs((float(thetas[_i]) + float(thetas[_j])
                           - 2.0 * float(mirror_alpha) + math.pi)
                          % TWO_PI - math.pi)
                #: [Commit B/F5] a bilateral partner sits at (nearly)
                #: the SAME radius from the centroid: filter
                #: |r_j - r_i| <= 0.05 BEFORE the [:3] truncation below
                #: so angularly-close but radially-wrong candidates
                #: cannot consume all three mirror slots.
                if (_me <= math.pi / 6.0
                        and abs(float(rs[_j]) - float(rs[_i])) <= 0.05):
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
                #: [Remediation R2/F14] TWO normalisations, by design
                #: (pinned in test_remediationR2): `dist` (stored on
                #: GeometryEdge.distance) is the Directed-Frame-Rule
                #: layout distance -- extent-normalised, the scale
                #: STRUCTURE_BANDS and downstream layout consumers
                #: are defined in.  `gap_n` is the SUPPORT-normalised
                #: decay scale every emitter's exp(-gap_n) weights
                #: use.  They answer different questions (where in
                #: the object vs how many supports apart); unifying
                #: them would silently re-band STRUCTURE selection.
                dist = gap_px / extents
                gap_n = gap_px / supports
                chord = math.atan2(dy, dx)
                if ch == "BOUNDARY":
                    _emit_boundary(out[ch], i, j, gap_n, bearing, dist,
                                   chord, tang, coh_place, corner, junc, curv,
                                   z_bnd, kernel_mode, term=term, t_junc=t_junc,
                                   vertex_junc=vertex_junc,
                                   border_own=border_own,
                                   border_vec=own_vec,
                                   valid_rows=valid_by_ch["BOUNDARY"],
                                   flat=flat_places)
                elif ch == "COLOUR":
                    _emit_colour(out[ch], i, j, gap_n, bearing, dist, anchors,
                                 labs, L_map, A_map, B_map, z_col, med_dE,
                                 kernel_mode, abstain=abst,
                                 valid_col=_pc.get("valid_col")
                                 if isinstance(_pc, dict) else None,
                                 valid_rows=valid_by_ch["COLOUR"],
                                 flat=flat_places)
                elif ch == "SURFACE":
                    #: [Build O] NO abstain= here: `abst` is COLOUR's
                    #: mask (COLOUR slot 7) and must never suppress
                    #: SURFACE edges when RGB clips.  SURFACE abstains
                    #: only on its own non-finite readout data (_agr).
                    _emit_surface(out[ch], i, j, gap_n, bearing, dist, z_srf,
                                  rough, act, near_th, near_coh, med_rgh,
                                  med_acd, kernel_mode,
                                  valid_rows=valid_by_ch["SURFACE"],
                                  flat=flat_places)
                else:
                    _emit_structure(out[ch], i, j, gap_n, bearing, dist, rs,
                                    thetas, z_str, kernel_mode,
                                    mirror_alpha=mirror_alpha,
                                    typed=True,
                                    valid_rows=valid_by_ch["STRUCTURE"],
                                    #: [Post-H fixup] flat gate only on
                                    #: degenerate all-flat views (F25 pin);
                                    #: mixed views emit geometry kinds for
                                    #: flat-region pairs (see _flat_frac).
                                    flat=(flat_places if _flat_frac >= 0.95
                                          else None),
                                    adj_gap_max=_adj_gap_max)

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
                           abstain=abst if ch == "COLOUR" else None,
                           valid_rows=valid_by_ch.get(ch))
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
                        rest, cap - 1, typed=True,
                        used_nbrs=frozenset((first_long[2],)))
                else:
                    #: [Commit F27] unique-neighbour fill (was a plain
                    #: rows[:cap-1] slice: duplicate kinds for one pair
                    #: ate the budget).
                    rows = _select_unique_rows(
                        rows, cap,
                        reserve_kinds=_SELECT_RESERVE_KINDS.get(ch, ()),
                        first_long=first_long,
                        reserve_cap=_SELECT_RESERVE_CAP.get(ch))
            elif ch == "STRUCTURE":
                rows = _select_structure_rows(rows, cap,
                                              typed=True)
            else:
                rows = _select_unique_rows(
                    rows, cap,
                    reserve_kinds=_SELECT_RESERVE_KINDS.get(ch, ()),
                    reserve_cap=_SELECT_RESERVE_CAP.get(ch))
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
