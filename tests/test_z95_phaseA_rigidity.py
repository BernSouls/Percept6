"""[Phase A3] rigidity fixes.

A3a: _affine_cost outlier treatment.  Winsorizing at cap2=25
alone lets TWO gross outliers (+50) flip a rigid verdict at
calibrated noise (n=30, dof 54, alpha=0.01 crit ~81.1, clean cost
~50-56).  Fix: exclude r^2 > cap2 points (<=10% of tracks),
refit clean, shrink n_keep so dof 2*n_keep-6 stays calibrated.
Genuine articulation must still flip non_rigid (CP4 contract:
hinge misfit r^2 <~ 20 is never excluded; >10% gross points ->
nothing excluded, winsorized cost stands).

"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechanisms.motion_ego_rigidity.rigidity import Persist, _affine_cost, rigidity_2d_test

SIGMA = 2.0


def _scene(rng, n=30, noise=SIGMA):
    x = np.r_[np.linspace(-50, -3, n // 2), np.linspace(3, 50, n - n // 2)]
    ref = np.c_[x, rng.uniform(-20, 20, n)] + 64
    A = np.array([[0.6, 0.1], [0.0, 1.0]])
    cur = (ref - 64) @ A + 70 + rng.normal(0, noise, ref.shape)
    return ref, cur


def test_two_gross_outliers_keep_rigid_at_calibrated_noise():
    rng = np.random.default_rng(11)
    ref, cur = _scene(rng)
    clean = rigidity_2d_test("a", ref, cur, range(30), Persist(1))
    assert clean.verdict == "rigid"
    cur2 = cur.copy()
    cur2[0] += 60.0
    cur2[1] -= 55.0
    out = rigidity_2d_test("a", ref, cur2, range(30), Persist(1))
    assert out.verdict == "rigid", out


def test_outlier_exclusion_shrinks_n_keep():
    rng = np.random.default_rng(11)
    ref, cur = _scene(rng)
    cur[0] += 60.0
    cur[1] -= 55.0
    cost, n_keep = _affine_cost(ref, cur, SIGMA)
    assert n_keep == 28
    assert cost < 76.0  # chi2(50) 99% crit ~76.4


def test_articulated_subset_still_non_rigid():
    rng = np.random.default_rng(11)
    ref, cur = _scene(rng)
    # right third rotates an extra 20 deg about the part centroid:
    # strong articulation (many r^2 > cap2 -> nothing excluded).
    c = ref.mean(0)
    th = np.deg2rad(20.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    sub = ref[:, 0] > 79
    cur[sub] = (ref[sub] - c) @ R.T + c + np.array([6.0, 6.0]) \
        + rng.normal(0, SIGMA, (int(sub.sum()), 2))
    out = rigidity_2d_test("a", ref, cur, range(30), Persist(1))
    assert out.verdict == "non_rigid", out


def test_moderate_hinge_still_non_rigid():
    rng = np.random.default_rng(11)
    ref, cur = _scene(rng)
    c = ref.mean(0)
    th = np.deg2rad(8.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    sub = ref[:, 0] > 79
    cur[sub] = (ref[sub] - c) @ R.T + c + np.array([6.0, 6.0]) \
        + rng.normal(0, SIGMA, (int(sub.sum()), 2))
    out = rigidity_2d_test("a", ref, cur, range(30), Persist(1))
    assert out.verdict == "non_rigid", out


def test_epoch_tiebreak_numeric_not_lexicographic():
    # Tie 6 vs 6 between epoch 2 (rigid) and epoch 10 (garbage
    # cohort: permuted targets, no affine fits).  Numeric order
    # picks epoch 2 -> rigid; lexicographic str() picks "10" ->
    # non_rigid (pre-fix failure mode).
    rng = np.random.default_rng(5)
    ref, cur = _scene(rng, n=12)
    cur[6:] = cur[6:][::-1]
    epochs = [2] * 6 + [10] * 6
    out = rigidity_2d_test("a", ref, cur, range(12), Persist(1),
                           epochs=epochs)
    assert out.verdict == "rigid", out


def test_epoch_tiebreak_numeric_strings():
    rng = np.random.default_rng(5)
    ref, cur = _scene(rng, n=12)
    cur[6:] = cur[6:][::-1]
    epochs = ["2"] * 6 + ["10"] * 6
    out = rigidity_2d_test("a", ref, cur, range(12), Persist(1),
                           epochs=epochs)
    assert out.verdict == "rigid", out
