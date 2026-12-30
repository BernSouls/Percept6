"""Build U gates: real end-to-end 3D execution (no depths=None bypass).

Covers the fixes landed from the Build U real-3D runs (COIL-20
turntable, Herz-Jesu-P8 real calibration; docs/verification/u-results.json):

 1 COIL-14 reported ego='moving' on 50/72 static-camera frames: the
   dominant-motion RANSAC promoted the rotating foreground object to
   'background', and the loose (<=1px) static set itself contained
   slow rotating-object points whose coherent drift fits a 'moving'
   ego.  Fixed: strict zero-motion witnesses (disp <= 0.35px, the ego
   estimator's noise) when border info is supplied, and dominant
   promotion REFUSED on featureless borders.
 2 Static-camera turntable starved L4 verification: the ego-translation
   parallax proxy is identically zero when the OBJECT rotates, so
   verify_cloud never ran despite real depths + poses.  Fixed:
   caller-pose parallax (angle of R_cur @ R_anchor^T since the last
   ACCEPTED anchor) for state=='static'; ego-moving path unchanged.
 3 Phase-B starvation: observation matching dropped every obs whose
   single nearest previous node was a dead short-lived replenishment
   track (Herz t6: 32/33 lost).  Fixed: try previous-node candidates
   in distance order, take the first alive in current fg rows within
   the same support radius.
 4 Geometry contracts: ring cameras are proper rotations with a
   chirality sign; EPFL .P decomposition yields det(R)=+1.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts"))

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import pc_eval_video as D


# ------------------------------------------------------------ grid utils
def _grid(n, lo=10.0, hi=118.0, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, size=(n, 2))


def _rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


# ------------------------------------------- strict witnesses + refusal
def test_featureless_border_refuses_dominant_promotion():
    """Coherent rotating majority + no zero-motion witnesses +
    featureless border -> honest unobservable, never 'dominant'."""
    wh = (128, 128)
    prev = _grid(60, seed=1)
    centre = np.array([64.0, 64.0])
    cur = centre + (prev - centre) @ _rot(4.0).T + np.array([1.5, 0.0])
    ages = np.full(60, 5)
    mask, mode = D.split_bg_fg(prev, cur, ages, wh,
                                border_textured=False, return_mode=True)
    assert mode == "static_strict_featureless"
    assert mask.sum() == 0  # no witnesses at all -> downstream unobservable


def test_slow_rotator_excluded_from_strict_witnesses():
    """Slow coherent drift (0.6px) passes the legacy <=1px static test
    but must NOT become ego witnesses under the strict policy."""
    wh = (128, 128)
    zero = _grid(20, seed=2)
    slow_base = _grid(25, seed=3)
    slow = slow_base + np.array([0.6, 0.0])
    prev = np.vstack([zero, slow_base])
    cur = np.vstack([zero, slow])
    ages = np.full(len(prev), 6)
    mask, mode = D.split_bg_fg(prev, cur, ages, wh,
                                border_textured=False, return_mode=True)
    assert mode == "static_strict"
    assert mask[:20].all()          # true zero-motion tracks kept
    assert not mask[20:].any()      # slow rotators excluded


def test_textured_border_still_promotes_dominant():
    """Regression (Herz path): with a textured border, a dominant
    coherent motion IS promoted to background witnesses."""
    wh = (128, 128)
    prev = _grid(80, seed=4)
    cur = prev @ _rot(-3.0).T + np.array([6.0, -2.0]) + \
        np.random.default_rng(5).normal(0, 0.1, prev.shape)
    ages = np.full(80, 5)
    mask, mode = D.split_bg_fg(prev, cur, ages, wh,
                                border_textured=True, return_mode=True)
    assert mode == "dominant"
    assert mask.sum() >= 60


def test_legacy_caller_keeps_static_consensus():
    """border_textured=None (legacy callers/tests) keeps Build T
    behaviour: <=1px static consensus preferred."""
    wh = (128, 128)
    prev = _grid(30, seed=6)
    cur = prev + np.array([0.5, 0.0])
    ages = np.full(30, 4)
    mask, mode = D.split_bg_fg(prev, cur, ages, wh, return_mode=True)
    assert mode == "static"
    assert mask.sum() == 30


# ------------------------------------------------ border texture metric
def test_border_texture_metric_separates_gradient_from_noise():
    h, w = 128, 128
    grad = np.tile(np.linspace(0, 80, w, dtype=np.float32), (h, 1))
    textured, frac_grad = D._border_textured(grad)
    assert not textured and frac_grad < 0.25
    noise = np.random.default_rng(7).normal(128, 40, (h, w)).astype(np.float32)
    textured_n, frac_n = D._border_textured(noise)
    assert textured_n and frac_n > frac_grad


# --------------------------------------- caller-pose parallax (static)
def test_static_turntable_parallax_from_caller_pose():
    """Static ego + rotating caller pose + real depths -> parallax
    exceeds the 2deg gate and L4 verification runs.  Without the
    Build U fix the ego-translation proxy is identically zero here."""
    import dense_harness as H
    import mechanisms.orchestrator.runner as R

    frames, keep = H.make_sequence(n_frames=24, step_deg=3.0,
                                   clutter=False)
    orig = R.estimate_ego
    R.estimate_ego = lambda *a, **k: ("static", None)
    verify_calls = {"n": 0}
    _vs = R.Stage1Runner._verify_staged

    def vs_wrap(self, *a, **k):
        verify_calls["n"] += 1
        return _vs(self, *a, **k)

    R.Stage1Runner._verify_staged = vs_wrap
    try:
        out = H.run_sequence(frames, keep, "u_parallax_probe",
                             stage2_kw={"enable_stage2": True},
                             verbose=False)
    finally:
        R.estimate_ego = orig
        R.Stage1Runner._verify_staged = _vs
    runner = out["runner"]
    pars = [fl.get("parallax_rad", 0.0) for fl in runner.frame_log]
    assert max(pars) > np.radians(2.0)   # cumulative caller-pose angle
    assert verify_calls["n"] >= 1        # verify_cloud actually ran


# ------------------------------------------- Phase-B observation smoke
def test_phaseb_steps_receive_observations():
    """DeformGraph.step is fed real observations on a tracked sequence
    (n_obs > 0 on at least one step)."""
    import dense_harness as H
    from mechanisms.motion_ego_rigidity.deform import DeformGraph

    frames, keep = H.make_sequence(n_frames=16, step_deg=2.0,
                                   clutter=False)
    infos = []
    _step = DeformGraph.step

    def wrap(self, obs):
        pos, info = _step(self, obs)
        infos.append(dict(info))
        return pos, info

    DeformGraph.step = wrap
    try:
        H.run_sequence(frames, keep, "u_phaseb_probe",
                       stage2_kw={"enable_stage2": True}, verbose=False)
    finally:
        DeformGraph.step = _step
    assert infos and max(i.get("n_obs", 0) for i in infos) >= 5


# ------------------------------------------------ geometry contracts
def test_ring_cameras_proper_and_chiral():
    a = D.ring_cameras(8, sign=1)
    b = D.ring_cameras(8, sign=-1)
    for R in list(a["R"]) + list(b["R"]):
        assert abs(np.linalg.det(R) - 1.0) < 1e-9
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    # opposite chirality: rotations are transposes of each other
    assert np.allclose(a["R"][3], b["R"][3].T)
    assert np.allclose(a["C"][0], b["C"][0])


def test_rq_decomposition_proper_rotation():
    """EPFL-style .P decomposition: det(R)=+1 and P reconstructed."""
    rng = np.random.default_rng(8)
    # random proper rotation
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    K = np.array([[2760.0, 0, 512.0], [0, 2764.0, 384.0], [0, 0, 1.0]])
    C = np.array([-6.7, -14.2, 0.3])
    P = K @ np.hstack([Q, (-Q @ C).reshape(3, 1)])
    K2, R2, C2 = D._rq_from_P(P)
    assert abs(np.linalg.det(R2) - 1.0) < 1e-6
    assert np.allclose(C2, C, atol=1e-6)
    t2 = -R2 @ C2
    P2 = K2 @ np.hstack([R2, t2.reshape(3, 1)])
    xh = P @ np.array([1.0, 2.0, 5.0, 1.0])
    xh2 = P2 @ np.array([1.0, 2.0, 5.0, 1.0])
    assert np.allclose(xh[:2] / xh[2], xh2[:2] / xh2[2], atol=1e-6)
