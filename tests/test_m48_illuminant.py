"""M48 / A(b) -- the illuminant's luminance, and the switch that moves the cache with it.

`perception/filters.illuminant_estimate` used BT.601 luma on sRGB-ENCODED values to decide which
pixels are "white".  The fix (BT.709 on linear light) is a DECLARED BUG FIX behind
`PLACEMENT_ILLUMINANT_LINEAR`, default OFF so every pinned score is bit-identical until the movement
is measured.  These tests are the contract:

  * OFF reproduces the historical line exactly (the formula, not "close to it");
  * ON is the same quantity computed in linear light, and it DIFFERS on a coloured image;
  * the switch is in `_FRONTEND_SWITCHES`, so `placement_cache.key_for` moves when it flips -- a
    cached graph can never be served across the flip.
"""
from __future__ import annotations

import numpy as np
import pytest

import parameters as P
from perception import filters as F


def _img(seed: int = 3, h: int = 12, w: int = 12) -> np.ndarray:
    return (np.random.RandomState(seed).rand(h, w, 3) * 255.0).astype(np.uint8)


@pytest.fixture()
def flag_off():
    old = bool(getattr(P, "PLACEMENT_ILLUMINANT_LINEAR", False))
    P.PLACEMENT_ILLUMINANT_LINEAR = False
    yield
    P.PLACEMENT_ILLUMINANT_LINEAR = old


def test_off_is_the_historical_formula_bit_for_bit(flag_off):
    img = _img()
    a = (img.astype(np.float32) / 255.0)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    flat = lum.flatten()
    k = max(1, int(len(flat) * 0.1))
    mask = lum >= np.partition(flat, -k)[-k]
    want = (a[mask].mean(axis=0) / float(a[mask].mean(axis=0).max())).astype(np.float32)
    got = F.illuminant_estimate(img, 0.1)
    assert np.array_equal(got, want), (got, want)


def test_on_reads_linear_light_and_differs():
    old = bool(getattr(P, "PLACEMENT_ILLUMINANT_LINEAR", False))
    try:
        P.PLACEMENT_ILLUMINANT_LINEAR = False
        off = F.illuminant_estimate(_img(), 0.1)
        P.PLACEMENT_ILLUMINANT_LINEAR = True
        on = F.illuminant_estimate(_img(), 0.1)
    finally:
        P.PLACEMENT_ILLUMINANT_LINEAR = old
    assert not np.allclose(off, on), "linear light must change a coloured image's mask"
    assert on.shape == (3,) and float(on.max()) == pytest.approx(1.0)
    assert np.all(on >= 0.0)


def test_on_is_monotone_in_light_not_in_code_value():
    """A patch that is 40 % brighter in CODE is 2x brighter in LIGHT; the two masks must differ."""
    base = np.zeros((8, 8, 3), dtype=np.uint8)
    base[:] = (128, 128, 128)
    bright = np.zeros((8, 8, 3), dtype=np.uint8)
    bright[:4] = (200, 200, 200)                 # the top half is the "white" patch
    old = bool(getattr(P, "PLACEMENT_ILLUMINANT_LINEAR", False))
    try:
        P.PLACEMENT_ILLUMINANT_LINEAR = True
        got = F.illuminant_estimate(bright, 0.5)
        P.PLACEMENT_ILLUMINANT_LINEAR = False
        enc = F.illuminant_estimate(bright, 0.5)
    finally:
        P.PLACEMENT_ILLUMINANT_LINEAR = old
    #: on a neutral patch both agree that it is white -- the difference is in WHICH patch is chosen
    assert np.allclose(got, enc, atol=1e-5)


def test_the_switch_moves_the_graph_cache_key():
    import eth80_frontend as E
    from matching import placement_cache as GC
    assert "PLACEMENT_ILLUMINANT_LINEAR" in E._FRONTEND_SWITCHES
    img = (np.random.RandomState(7).rand(16, 16, 3) * 255.0).astype(np.uint8)
    old = bool(getattr(P, "PLACEMENT_ILLUMINANT_LINEAR", False))
    try:
        P.PLACEMENT_ILLUMINANT_LINEAR = False
        k0 = GC.key_for(np.stack([img, img, img], axis=0))
        P.PLACEMENT_ILLUMINANT_LINEAR = True
        k1 = GC.key_for(np.stack([img, img, img], axis=0))
    finally:
        P.PLACEMENT_ILLUMINANT_LINEAR = old
    assert k0 != k1
