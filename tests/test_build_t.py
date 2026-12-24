"""Build T gates: real-sequence driver fixes + contracts.

Covers the three root-cause fixes landed from the Build T real-data
runs (COIL-20 turntable, Herz-Jesu-P8, ETH-80 ring; see
docs/verification/t-results.json):

 1 LK tracking used OpenCV's patch SSD (`err < 3`) as a pixel error,
   silently dropping ~93% of valid tracks on real photos.  Fixed to
   forward-backward consistency (<=1px); regression: shifted-noise
   texture tracks despite patch SSD >> 3.
 2 bg/fg split was static-consensus only (displacement <=1px), which
   yields zero ego witnesses on moving-camera sequences (Herz-Jesu:
   8/8 frames ego-unobservable).  Fixed with dominant-motion RANSAC
   similarity consensus fallback; static consensus still preferred.
 3 Raw grays under +-40% gain steps broke LK brightness constancy
   (COIL-14 exposure stress: 17/24 ego-unobservable).  Fixed with
   tracking-only per-frame intensity standardisation (_track_gray);
   enrollment/runner inputs untouched.

Plus driver contracts: det(R)>0 verified poses, Stage-3 scores never
stack into L5 Evidence totals, bounded keyframe buffer, repeated
rejection -> _reinit recovery, and zero crash on all-abstained
(devoid-of-tracks) frames with Stage2+Stage3 enabled.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts"))

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
import pc_eval_video as D  # noqa: E402

from matching.m70 import verify3d as V3  # noqa: E402
from p6ext.keyframe import (AnchorResult, KeyframeController, PartObs,
                            Ports, Status)  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402


# ------------------------------------------------------------------ 1
def test_lk_fb_filter_keeps_tracks_despite_patch_ssd():
    rng = np.random.default_rng(3)
    tex = rng.integers(0, 255, (128, 128)).astype(np.uint8)
    shift = np.float32([[1, 0, 2], [0, 1, -1]])
    tex2 = cv2.warpAffine(tex, shift, (128, 128),
                          borderMode=cv2.BORDER_REPLICATE)
    tex2 = cv2.GaussianBlur(tex2, (3, 3), 0.8)  # photometric drift
    # the OLD filter: OpenCV patch SSD is not pixels -- it is >>3 here
    pts = np.array([[x, y] for y in range(8, 120, 8)
                    for x in range(8, 120, 8)], dtype=np.float32)
    _c, _st, err = cv2.calcOpticalFlowPyrLK(
        tex, tex2, pts.reshape(-1, 1, 2), None, winSize=(15, 15),
        maxLevel=3)
    assert float(np.median(err)) > 3.0  # old `err<3` drops most tracks
    tr = D.LKTracks(cap=400)
    tr.seed_from_graph({i: (float(p[0]), float(p[1]))
                        for i, p in enumerate(pts)})
    ids, prev_xy, cur_xy, ages = tr.step(tex, tex2)
    assert len(ids) >= 0.5 * len(pts)  # FB consistency keeps them
    disp = np.median(cur_xy - prev_xy, axis=0)
    assert abs(disp[0] - 2.0) < 0.75 and abs(disp[1] + 1.0) < 0.75


# ------------------------------------------------------------------ 3
def test_track_gray_gain_invariance():
    rng = np.random.default_rng(0)
    fr = rng.integers(0, 200, (128, 128, 3)).astype(np.uint8)
    fr2 = np.clip(fr.astype(float) * 1.4 + 10, 0, 255).astype(np.uint8)
    a = D._track_gray(fr).astype(float)
    b = D._track_gray(fr2).astype(float)
    assert abs(a.mean() - b.mean()) < 1.0
    assert float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) > 0.99


# ------------------------------------------------------------------ 2
def _grid(n=10):
    xs = np.linspace(8, 120, n)
    return np.array([[x, y] for y in xs for x in xs], float)


def test_split_bg_static_consensus_preferred():
    prev = _grid()
    cur = prev.copy()
    cur[:20] += [9.0, -7.0]  # foreground outliers
    ages = np.full(len(prev), 3)
    mask = D.split_bg_fg(prev, cur, ages, (128, 128))
    assert mask[20:].all() and not mask[:20].any()


def test_split_bg_moving_consensus_fallback():
    prev = _grid()
    th = np.radians(6.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = np.array([64.0, 64.0])
    cur = (prev - c) @ R.T + c + [3.0, -2.0]
    cur = cur + np.random.default_rng(1).normal(0, 0.05, cur.shape)
    true_bg = np.ones(len(prev), bool)
    true_bg[:20] = False
    cur[:20] += [15.0, 11.0]
    ages = np.full(len(prev), 3)
    mask = D.split_bg_fg(prev, cur, ages, (128, 128), seed=0)
    recall = float((mask & true_bg).sum()) / float(true_bg.sum())
    false_pos = float((mask & ~true_bg).sum())
    assert recall >= 0.85 and false_pos <= 3


# ------------------------------------------------------- pose contract
def test_verified_pose_det_positive():
    rng = np.random.default_rng(11)
    gx, gy = np.meshgrid(np.linspace(-2, 2, 14), np.linspace(-1.5, 1.5, 9))
    gx, gy = gx.ravel(), gy.ravel()
    gz = 0.12 * np.sin(gx * 1.3) * np.cos(gy * 2.0) + 0.04 * gx
    X = np.column_stack([gx, gy, gz])
    by_id = {f"p{i:03d}": tuple(map(float, X[i])) for i in range(len(X))}
    ids = sorted(by_id)
    pairs = []
    for r in range(9):
        for c in range(14):
            i = r * 14 + c
            if c < 13:
                pairs.append((ids[i], ids[i + 1]))
            if r < 8:
                pairs.append((ids[i], ids[i + 14]))
    from scipy.spatial.transform import Rotation
    Rt = Rotation.from_rotvec([0.45, 0.12, 0.08]).as_matrix()
    pose_t = V3.OrthographicPose(
        R=tuple(tuple(map(float, r)) for r in Rt), t=(64.0, 64.0),
        scale=33.0)
    edges = V3.cloud_depth_order_edges(by_id, pairs, pose=pose_t)
    xt, _ = pose_t.project(X)
    x = xt + rng.normal(0, 1.0, xt.shape)
    pose = V3.estimate_orthographic_pose(
        X, x, scale=33.0, depth_order_edges=edges, points_by_id=by_id)
    assert pose.det > 0.99  # proper rotation, never the mirror twin


# ------------------------------------------------------ reinit recovery
def test_repeated_rejection_triggers_reinit():
    calls = {"reinit": []}

    def anchor(obs, reasons, allow_3d):
        return AnchorResult(Status.REJECTED)

    ports = Ports(anchor=anchor, accumulate=lambda *a, **k: None,
                  reinit=lambda why: calls["reinit"].append(why))
    ctl = KeyframeController(ports, sigma_px=1.0, patch_radius=0.1)
    info = {f"t{i}": 1.0 for i in range(20)}
    resid = {k: np.array([10.0, 0.0]) for k in info}
    for _ in range(60):
        ctl.step([PartObs(part_id="part", info=dict(info),
                          residual_px=dict(resid),
                          drift_residual_px=dict(resid))])
    assert calls["reinit"]  # liveness recovered via _reinit, no crash


# ------------------------------------------- zero-crash all-abstained
def test_zero_crash_all_abstained_frames():
    blank = np.zeros((128, 128), np.uint8)
    tr = D.LKTracks()
    tr.seed_from_graph({})
    ids, prev_xy, cur_xy, ages = tr.step(blank, blank)
    assert ids == [] and prev_xy.shape == (0, 2)
    mask = D.split_bg_fg(prev_xy, cur_xy, ages, (128, 128))
    assert mask.shape == (0,) and mask.dtype == bool

    runner = Stage1Runner([], llr_profile=D.harness_profile(),
                          enable_stage2=True, enable_stage3=True)
    img = np.zeros((128, 128, 3), np.uint8)
    empty = np.zeros((0, 2))
    for t in range(3):
        runner.step_frame(image=img, prev_xy=empty, cur_xy=empty,
                          bg_mask=np.zeros(0, bool), tracked_ids=[],
                          view_id=f"tracked:{t}", object_id="none",
                          depths=None,
                          prev_graph=None, fg_mask=None)
    assert runner.frame_log[-1]["ego"] == "unobservable"
    assert runner.totals() == {}
    assert runner._keyframes.maxlen == 8  # bounded buffer contract


# -------------------------------------------- Stage-3 non-stacking
def test_stage3_scores_never_stack_into_evidence():
    import dense_harness as H
    frames, keep = H.make_sequence(n_frames=10, step_deg=1.5,
                                   clutter=False)
    out = H.run_sequence(frames, keep, "t_stage3_probe",
                         stage2_kw={"enable_stage2": True,
                                    "enable_stage3": True},
                         verbose=False)
    runner = out["runner"]
    before = dict(runner.totals())
    log_before = len(runner.stage3_log)
    runner._stage3_update("tracked:probe_final")
    assert dict(runner.totals()) == before  # Evidence untouched
    assert len(runner.stage3_log) >= log_before
    assert len(runner._keyframes) <= 8
    assert [e for e in runner.stage3_log]  # abstain or score recorded
