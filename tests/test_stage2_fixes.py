"""Stage 2 (N3 / F2.3 / F2.1) targeted tests.

N3: partial edge blocks in _downsample (percentile path) and
_local_floor_map pool over VALID pixels only -- edge-replication
padding let a lone edge speckle corroborate itself in the
second-max term and let a duplicated border row dominate the
local floor median/MAD.
F2.3: the chroma-plane gradient floor in _texture_ridge is a
smooth Wiener weight s^2/(s^2+f^2), not a hard skip -- the ridge
response is continuous through the floor; and the ridge peaks
EXACTLY on the true step columns (no dilation slack).
F2.1: docstring accuracy (beta blend + global-pooled scale) --
behavioural anchor: local floor lowers the numerator only.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import contracts._text as P
from enclosure.enclosure import _texture_ridge
from enclosure.interior_field import (_downsample, _local_floor_map,
                                      _normalise_magnitude)


def _lum_texture(arr):
    lum = arr.mean(axis=-1)
    m = gaussian_filter(lum, 1.0, mode="nearest")
    return np.sqrt(np.maximum(
        gaussian_filter(lum * lum, 1.0, mode="nearest") - m * m, 0.0))


# ---------------------------------------------------------------- N3
def test_n3_downsample_edge_speckle_not_self_coroborated():
    # 18x18 at work 5 -> f=4; block (4,2) is a partial bottom block
    # (rows 16-17 valid, rows 18-19 were edge-replication padding).
    arr = np.zeros((18, 18))
    arr[17, 9] = 1.0
    P.INTERIOR_DS_PCTILE = 100.0
    legacy = _downsample(arr, 5)[0]
    assert legacy[4, 2] == 1.0  # precondition: MAX pools it strong
    del P.INTERIOR_DS_PCTILE
    coarse = _downsample(arr, 5)[0]
    # Valid-only pooling: second-max over valid cells is 0 and the
    # valid-cell p75 is 0 -> no fabricated barrier from padding.
    assert coarse[4, 2] <= 0.35


def test_n3_local_floor_partial_block_valid_only():
    # Only the last row carries signal; block=32 -> bottom blocks
    # are partial (8 valid rows).  Edge replication used to expand
    # that row to 25 of 32 block-rows (floor ~88); valid-only
    # median/MAD over the 8 valid rows is ~0.
    mag = np.zeros((40, 40))
    mag[39, :] = 100.0
    fm = _local_floor_map(mag, 2.0, 0.0)
    assert fm[36:, :].mean() < 5.0
    # Guard: a uniformly hot frame still yields a hot floor.
    fm2 = _local_floor_map(np.full((40, 40), 100.0), 2.0, 0.0)
    assert fm2[20, 20] > 50.0


# -------------------------------------------------------------- F2.3
def _ortho_scene(a, size=128):
    yy, xx = np.mgrid[0:size, 0:size]
    lum_s = np.where((xx // 4) % 2 == 0, 0.25, -0.25)   # vertical lum
    s = np.where((yy // 2) % 2 == 0, a, -a)             # horizontal chroma
    return np.clip(np.stack([0.5 + lum_s + s, 0.5 + lum_s - s,
                             0.5 + lum_s], axis=-1), 0, 1)


def test_f23_smooth_floor_no_cliff():
    # Chroma p99.5 gradient scale crosses the 0.01 floor between
    # a=0.006 (scale ~0.0086) and a=0.008 (scale ~0.0115).  The
    # hard gate jumped ridge mean 0.231 -> 0.042 there; the smooth
    # Wiener weight must move gradually and only reach the
    # suppressed state as scale >> floor.
    P.INTERIOR_TEXRIDGE_CHROMA = True

    def mean_ridge(a):
        arr = _ortho_scene(a)
        lay = SimpleNamespace(texture=_lum_texture(arr))
        return float(_texture_ridge(arr, lay).mean())

    m_lo = mean_ridge(0.006)   # just below the floor
    m_hi = mean_ridge(0.008)   # just above the floor
    m_far = mean_ridge(0.030)  # scale ~0.043, weight ~0.95
    assert abs(m_hi - m_lo) <= 0.05, "cliff at the floor (hard gate was 0.19)"
    assert m_hi > m_far + 0.05, "response must keep moving past the floor"
    assert mean_ridge(0.0) > m_far  # chroma still matters at full weight


def test_f23_ridge_exact_position_step_edge():
    # Single isoluminant step (red | green at x=63/64): the column
    # profile's >=0.9*max columns are EXACTLY the two columns
    # straddling the step -- no dilated neighbourhood slack.
    size = 128
    arr = np.zeros((size, size, 3))
    arr[:, :, :] = [1.0, 0.0, 0.0]
    arr[:, 64:, :] = [0.0, 1.0, 0.0]
    lay = SimpleNamespace(texture=_lum_texture(arr))
    P.INTERIOR_TEXRIDGE_CHROMA = True
    ridge = _texture_ridge(arr, lay)
    cols = ridge[32:96, :].mean(axis=0)
    hi = set(np.nonzero(cols >= 0.9 * cols.max())[0].tolist())
    assert hi == {63, 64}


# -------------------------------------------------------------- F2.1
def test_f21_local_floor_lowers_numerator_only():
    # Uniform hot-quiet split: left half noisy, right half quiet
    # with a weak contour.  With the local blend the quiet contour
    # earns barrier (numerator floor lowered locally); the scale
    # denominator stays pooled above the GLOBAL floor.
    rng = np.random.default_rng(5)
    size = 256
    mag = np.abs(rng.normal(0, 0.02, (size, size)))
    mag[:, :size // 2] = np.abs(rng.normal(0, 0.30, (size, size // 2)))
    mag[size // 2 - 1:size // 2 + 1, 3 * size // 4] = 1.0  # weak contour px
    out_local = _normalise_magnitude(mag.copy())
    P.INTERIOR_FLOOR_LOCAL = 0.0
    try:
        out_global = _normalise_magnitude(mag.copy())
    finally:
        P.INTERIOR_FLOOR_LOCAL = 1.0
    # Numerator floor can only drop (min(global, local) blend);
    # the shared global-pooled denominator means the local output
    # dominates the global one pointwise, strictly on a positive
    # fraction of the quiet half.
    assert (out_local >= out_global - 1e-9).all()
    assert (out_local[:, size // 2:] > out_global[:, size // 2:] + 1e-9).mean() > 0.01
