"""[M38 / F6] The keypoint lens: a noise floor, a frame-aligned pair, a per-kind z.

Every test here is RED on revert of the fix it names.  The three defects, with the numbers that
made them defects:

1. **No noise floor.**  The threshold is a per-image PERCENTILE, which is a quota by construction,
   so a blank frame emitted its full share: 0 detections at noise sigma = 0, then 98 / 91 / 101 /
   103 at sigma = 0.5 / 1 / 2 / 5 grey levels.  A relative floor cannot repair it (K = 317 needed
   on the Harris map, because on a nearly flat frame most pixels are exactly equal), so the floor
   is absolute: the image's own noise level through the response's own kernel.

2. **A saturated variance.**  `var = 1 / (2|den|)` clipped to `[1e-3, 1]` pins at the cap wherever
   the response is normalised -- M31 measured ONE distinct value over 46,059 places -- so every
   keypoint carried the same number and `along = min(1, across + 4)` was literally constant.

3. **An anisotropy that was not frame-aligned.**  With the pair in image axes, a 45-degree edge
   had `across` and `along` swapped, and the rotation of the DIAGONAL alone could not see it
   (`cos^2 = sin^2 = 1/2` collapses the pair to its average: measured share(across < along) =
   0.18 on a 45-degree step).  The off-diagonal second derivative is measured too.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from lenses import keypoints as KP  # noqa: E402


def _frame(grey: np.ndarray) -> np.ndarray:
    """A grey array in [0, 255] as a 3-channel 8-bit image, the way the front end hands one over."""
    a = np.clip(np.asarray(grey, dtype=np.float64), 0.0, 255.0).astype(np.uint8)
    return np.repeat(a[..., None], 3, axis=2)


def _edge(angle_deg: float, n: int = 96, blur: float = 1.2) -> np.ndarray:
    """A soft step edge through the centre at `angle_deg` (0 = a vertical edge)."""
    from scipy.ndimage import gaussian_filter
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    th = np.radians(angle_deg)
    proj = np.cos(th) * (xx - n / 2.0) + np.sin(th) * (yy - n / 2.0)
    f = gaussian_filter(1.0 / (1.0 + np.exp(-proj / 0.8)), blur)
    f = (f - f.min()) / (f.max() - f.min())
    return _frame(f * 220.0 + 16.0)


# ---------------------------------------------------------------------------------------------
# 1. the noise floor
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sigma", [0.0, 1.0, 2.0, 5.0, 12.0])
def test_a_blank_frame_emits_nothing(sigma: float) -> None:
    """RED on revert: a percentile threshold emits `corner_quantile`'s share of pure noise."""
    total = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        grey = 128.0 + rng.normal(0.0, sigma, (160, 160))
        total += sum(KP.detected(KP.detect(_frame(grey))).values())
    #: The measured residual of the shipped floor over 5 seeds: 0 at sigma = 0, and 1 point per
    #: frame or fewer from sigma = 1 upwards (the 8-bit quantisation of a small sigma biases the
    #: noise estimator low, so the budget there is looser and stated, not hidden).
    budget = 0 if sigma == 0.0 else 5
    assert total <= budget, (
        "a blank frame at noise sigma %.1f emitted %d keypoints (budget %d): the percentile is "
        "still acting as a quota" % (sigma, total, budget))


def test_the_floor_does_not_cost_a_real_image_a_keypoint() -> None:
    """RED on revert of the MAX: a floor that dominates the percentile would delete real points."""
    counted = KP.detected(KP.detect(_edge(0.0)))
    #: a straight edge gives edges and (at the frame border) blobs, never Harris corners -- the
    #: floor must leave both of those exactly as the percentile found them
    assert counted.get("edge", 0) > 60, counted
    assert counted.get("blob", 0) > 0, counted


# ---------------------------------------------------------------------------------------------
# 2. the variance is a measurement, not a cap
# ---------------------------------------------------------------------------------------------
def test_the_variance_is_not_the_clip_and_has_more_than_one_value() -> None:
    """RED on revert: `1/(2|den|)` clipped to [1e-3, 1] returned the cap for every place."""
    pts = KP.detect(_edge(0.0))
    values = np.array([p.var_x for p in pts] + [p.var_y for p in pts])
    assert len(np.unique(np.round(values, 6))) >= 4, (
        "the variance columns collapse: %r" % (np.unique(np.round(values, 6))[:8],))
    assert float(values.min()) < 0.999


# ---------------------------------------------------------------------------------------------
# 3. across/along, in the keypoint's own frame, at every orientation
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0, 60.0, 90.0])
def test_across_the_edge_is_tighter_than_along_it(angle: float) -> None:
    """RED on revert of the rotation or of the off-diagonal term.

    Reverted to `min(1, 0.5*(vx+vy) + 4)` the pair is (1.0, 1.0); reverted to the diagonal-only
    rotation the 45-degree case collapses to the average (measured share 0.18, not 1.00).
    """
    pts = [p for p in KP.detect(_edge(angle)) if p.kind == "edge"]
    assert len(pts) >= 30, len(pts)
    across = np.array([p.var_x for p in pts])
    along = np.array([p.var_y for p in pts])
    share = float((across < along).mean())
    assert share >= 0.95, "share(across < along) = %.2f at %.0f degrees" % (share, angle)
    assert float(across.mean()) < float(along.mean()) - 0.05


def test_the_pair_is_two_numbers() -> None:
    """RED on revert: the constant branch made `across` and `along` the SAME number.

    On a perfectly straight edge `along` is 1.0 and that is the honest answer -- the ridge is
    constant along itself, so the three-point fit says nothing (which is exactly what 1.0 means).
    The defect was that `across` was 1.0 as well.
    """
    pts = [p for p in KP.detect(_edge(0.0)) if p.kind == "edge"]
    across = np.array([p.var_x for p in pts])
    along = np.array([p.var_y for p in pts])
    assert float(across.mean()) < 0.99, "across is still the constant 1.0"
    assert np.any(np.abs(across - along) > 1e-6), "the pair is one number, not two"


# ---------------------------------------------------------------------------------------------
# 4. the switches are declared where the front end can see them
# ---------------------------------------------------------------------------------------------
def test_the_switches_are_declared_and_on() -> None:
    """RED on revert: a `getattr(..., default)` on an undeclared name is a silent fallback."""
    import parameters as P
    import eth80_frontend as F
    assert getattr(P, "KP_ANISOTROPY_RATIO") is True
    assert float(getattr(P, "KP_NOISE_FLOOR_K")) > 0.0
    assert "KP_ANISOTROPY_RATIO" in F._FRONTEND_SWITCHES
    assert "KP_NOISE_FLOOR_K" in F._FRONTEND_SWITCHES
