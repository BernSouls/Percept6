"""[F2] Enclosure upgrade fixtures.

Each post-condition must FAIL before the F2 edit and PASS after,
with the ablation toggle (contracts._text param) restoring the
pre-F2 behaviour:

* F2.1 local-floor `_normalise_magnitude`: a contour in a quiet
  region must earn a barrier even when distant clutter inflates
  the frame-global med+2MAD floor; on a uniform frame the local
  floor must not move the result.
* F2.2 speckle-safe `_downsample`: an isolated 1-px speckle must
  not pool to a full-strength coarse barrier (block-MAX did),
  while a 1-px contour crossing the block must survive.
* F2.3 chroma-aware `_texture_ridge`: isoluminant red/green
  texture (flat under arr.mean(-1)) must produce a ridge via the
  L*+opponent planes; a flat frame must stay ~0 (F10 gate).
"""
from types import SimpleNamespace

import numpy as np
import pytest

import contracts._text as P
from enclosure.interior_field import _downsample, _normalise_magnitude
from enclosure.enclosure import _texture_ridge


@pytest.fixture(autouse=True)
def _restore_params():
    saved = {k: getattr(P, k, None) for k in
             ("INTERIOR_FLOOR_LOCAL", "INTERIOR_DS_PCTILE",
              "INTERIOR_TEXRIDGE_CHROMA")}
    yield
    for k, v in saved.items():
        if v is None:
            if hasattr(P, k):
                delattr(P, k)
        else:
            setattr(P, k, v)


def _ring_mask(h, w, cy, cx, r, half=1):
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.abs(np.hypot(yy - cy, xx - cx) - r)
    return d <= half


# --------------------------------------------------------------- F2.1
def test_f21_local_floor_quiet_contour_earns_barrier():
    rng = np.random.default_rng(7)
    h = w = 160
    mag = np.abs(rng.normal(0.0, 0.004, (h, w)))
    mag[:, 80:] += np.abs(rng.normal(0.0, 0.06, (h, w // 2)))  # clutter half
    ring = _ring_mask(h, w, 40, 40, 18, half=1)
    mag[ring] = 0.04
    P.INTERIOR_FLOOR_LOCAL = 0.0
    off = _normalise_magnitude(mag)
    P.INTERIOR_FLOOR_LOCAL = 1.0
    on = _normalise_magnitude(mag)
    assert off[ring].mean() <= 0.15, "precondition: global floor zeroes ring"
    assert on[ring].mean() >= 0.32, "local floor must let quiet contour earn barrier"


def test_f21_local_floor_clean_frame_unchanged():
    rng = np.random.default_rng(11)
    h = w = 160
    mag = np.abs(rng.normal(0.0, 0.004, (h, w)))
    ring = _ring_mask(h, w, 80, 80, 30, half=1)
    mag[ring] = 0.05
    P.INTERIOR_FLOOR_LOCAL = 0.0
    off = _normalise_magnitude(mag)
    P.INTERIOR_FLOOR_LOCAL = 1.0
    on = _normalise_magnitude(mag)
    assert abs(float(on[ring].mean()) - float(off[ring].mean())) <= 0.06


# --------------------------------------------------------------- F2.2
def test_f22_downsample_speckle_vs_contour():
    for size, r in ((256, 90), (512, 180)):
        arr = np.zeros((size, size))
        ring = _ring_mask(size, size, size // 2, size // 2, r, half=0.5)
        arr[ring] = 1.0
        speckles = [(size // 5, size // 5), (4 * size // 5, size // 5),
                    (size // 5, 4 * size // 5)]
        for sy, sx in speckles:
            arr[sy, sx] = 1.0
        P.INTERIOR_DS_PCTILE = 100.0
        legacy0, ycen, xcen, f = _downsample(arr, 128)
        del P.INTERIOR_DS_PCTILE
        coarse = _downsample(arr, 128)[0]
        assert f >= 2
        for sy, sx in speckles:
            by, bx = sy // f, sx // f
            assert coarse[by, bx] <= 0.35, f"speckle pooled strong at f={f}"
        # ring blocks: blocks that CONTAIN ring pixels (legacy MAX
        # > 0) and sit near the circle (speckle blocks excluded).
        yy, xx = np.meshgrid(ycen, xcen, indexing="ij")
        d = np.abs(np.hypot(yy - size / 2, xx - size / 2) - r)
        ring_blocks = coarse[(legacy0 > 0.5) & (d <= f + 1)]
        assert ring_blocks.mean() >= 0.50, f"contour diluted at f={f}"
        # legacy MAX ablation
        P.INTERIOR_DS_PCTILE = 100.0
        legacy, ly, lx, _ = _downsample(arr, 128)
        sy, sx = speckles[0]
        assert legacy[sy // f, sx // f] == 1.0
        del P.INTERIOR_DS_PCTILE


def test_f22_ring_interior_survives_pooling():
    from enclosure.interior_field import interior_field
    size = 256
    edge = np.zeros((size, size))
    edge[_ring_mask(size, size, 128, 128, 70, half=1)] = 1.0
    edge[30, 30] = 1.0  # isolated edge speckles outside the ring
    edge[210, 200] = 1.0
    lum = np.full((size, size), 0.5)
    P.INTERIOR_DS_PCTILE = 100.0
    legacy = interior_field(lum, edge=edge.copy())
    assert legacy["interior"][30, 30] >= 0.5, "precondition: MAX pools speckle pocket"
    P.INTERIOR_DS_PCTILE = 75.0
    f = interior_field(lum, edge=edge.copy())
    assert f["interior"][128, 128] >= 0.6, "ring must still seal after pooling"
    assert f["interior"][30, 30] <= 0.35, "speckle pocket must collapse"
    assert f["interior"][210, 200] <= 0.35


# --------------------------------------------------------------- F2.3
def _stripe_annulus(colours, size=128):
    arr = np.full((size, size, 3), 0.5)
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.hypot(yy - 64, xx - 64)
    annulus = (d >= 40) & (d <= 58)
    stripe = (xx // 2) % 2 == 0
    c0, c1 = colours
    arr[annulus & stripe] = c0
    arr[annulus & ~stripe] = c1
    return arr, annulus


def _lum_texture(arr):
    from scipy.ndimage import gaussian_filter
    lum = arr.mean(axis=-1)
    m = gaussian_filter(lum, 1.0, mode="nearest")
    return np.sqrt(np.maximum(
        gaussian_filter(lum * lum, 1.0, mode="nearest") - m * m, 0.0))


def test_f23_texture_ridge_isoluminant():
    arr, annulus = _stripe_annulus(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    layers = SimpleNamespace(texture=_lum_texture(arr))
    P.INTERIOR_TEXRIDGE_CHROMA = False
    off = _texture_ridge(arr, layers)
    P.INTERIOR_TEXRIDGE_CHROMA = True
    on = _texture_ridge(arr, layers)
    assert off[annulus].mean() <= 0.05, "precondition: mean-lum ridge blind"
    assert on[annulus].mean() >= 0.20, "chroma ridge must fire on isoluminant stripes"


def test_f23_texture_ridge_flat_guard():
    rng = np.random.default_rng(3)
    arr = np.clip(0.5 + rng.normal(0, 0.004, (128, 128, 3)), 0, 1)
    layers = SimpleNamespace(texture=_lum_texture(arr))
    P.INTERIOR_TEXRIDGE_CHROMA = True
    ridge = _texture_ridge(arr, layers)
    assert ridge.max() <= 0.10


def test_f23_texture_ridge_luminance_no_regression():
    arr, annulus = _stripe_annulus(((0.9, 0.9, 0.9), (0.1, 0.1, 0.1)))
    layers = SimpleNamespace(texture=_lum_texture(arr))
    P.INTERIOR_TEXRIDGE_CHROMA = False
    off = _texture_ridge(arr, layers)
    P.INTERIOR_TEXRIDGE_CHROMA = True
    on = _texture_ridge(arr, layers)
    assert on[annulus].mean() >= 0.7 * off[annulus].mean()
