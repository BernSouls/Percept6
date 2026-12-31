"""[H1] act_col dual-implementation parity: consensus._activity_col_both
vs local_difference.dense_field act_col branch, executed on identical
inputs (the parity rule: never claim replica equivalence untested).

Contract under test (post-H1):
- both divide signed opponent planes by RAW LINEAR luminance
  (``linear_grey(img)`` == ``opponent_channels(...)[:,:,0]`` exactly),
  floored at 0.02 -- shading-invariant;
- denominator floors match in normalized units (_COL_DENOM_FLOOR ==
  _CHROMA_DENOM_EPS == 0.05) and the normaliser-mode formulas are
  algebraically identical in all 4 modes;
- pure multiplicative shadow seam (s=0.2) fires in NEITHER;
- isoluminant hue step fires in BOTH (dense act_col runs ~0.45x the
  consensus g_col scale by its own pooling denominators -- measured
  0.146 vs 0.322 on the fixture);
- achromatic +-1 LSB ripple wall stays quiet in both;
- chromatic +-1 LSB ripple inside a deep dark shadow (linear
  lum ~0.01 <= 0.02 floor) stays far below chroma_thr in both
  (measured maxima 0.054 consensus / 0.044 dense) -- the /0.02
  floor does not blow up dark chroma noise.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import contracts._text as P
from consensus import consensus as C
from fixed_features import local_difference as LD
from fixed_features.filters import linear_grey, opponent_channels

SEAM = np.s_[20:44, 46:51]


def _shadowed(rgb, s):
    lin = (np.array(rgb, float) / 255.) ** 2.2 * s
    return np.clip(255. * lin ** (1 / 2.2), 0, 255)


def _seam_scene(left, right):
    img = np.full((64, 96, 3), (170., 170, 170))
    img[14:50, 12:48] = left
    img[14:50, 48:84] = right
    return np.clip(img, 0, 255).astype(np.uint8)


# --------------------------------------------------------------- planes

def test_linear_grey_equals_opponent_lum_all_dtypes():
    rng = np.random.default_rng(3)
    base = rng.uniform(0, 255, (24, 32, 3))
    for img in (base.astype(np.uint8),
                (base / 255.).astype(np.float32),
                base.astype(np.float32)):
        d = float(np.abs(linear_grey(img)
                         - opponent_channels(img, linear_chroma=True)[:, :, 0]).max())
        assert d < 1e-12, d


def test_denominator_parity_all_modes():
    # shared constants
    assert C._COL_DENOM_FLOOR == LD._CHROMA_DENOM_EPS == 0.05
    assert C._WEBER_EPS == LD._WEBER_EPS
    assert C.DENOM_FLOOR_FRAC == LD.DENOM_FLOOR_FRAC
    rng = np.random.default_rng(5)
    den_mag = rng.uniform(0, 0.4, (17, 23))

    def dense_cden(mode):
        eps = LD._CHROMA_DENOM_EPS
        if mode == "global":
            return np.full_like(den_mag, max(float(np.median(den_mag)), eps))
        if mode == "none":
            return np.ones_like(den_mag)
        if mode == "local_none":
            return np.maximum(den_mag, eps)
        return np.maximum(den_mag, max(eps, LD.DENOM_FLOOR_FRAC
                                       * float(np.median(den_mag))))

    for mode in ("local", "local_none", "global", "none"):
        cons = np.maximum(C._denominator(den_mag, mode),
                          float(C._COL_DENOM_FLOOR))
        assert np.allclose(cons, dense_cden(mode), atol=0, rtol=0), mode


def test_normaliser_modes_agree(monkeypatch):
    for mode in ("local", "local_none", "global", "none"):
        monkeypatch.setattr(P, "DENSE_NORMALISER", mode, raising=False)
        assert C._normaliser() == mode
        assert LD._normaliser() == mode


# ------------------------------------------------------------ behaviour

def test_shadow_seam_invariant_in_both():
    img = _seam_scene((220., 90, 40), _shadowed((220., 90, 40), 0.2))
    L = C.compute_boundary_layers(img)
    df = LD.dense_field(img)
    assert float(np.median(L.colour[SEAM])) < 0.25        # measured 0.012
    assert float(np.median(df.maps["activity_col_4"][SEAM])) < 0.25  # 0.006
    assert float(np.median(L.shadow[SEAM])) > 0.5         # shadow tag fires


def test_isoluminant_hue_step_fires_both():
    img = _seam_scene((190., 110, 60), (60., 110, 190))
    L = C.compute_boundary_layers(img)
    df = LD.dense_field(img)
    assert float(np.median(L.colour[SEAM])) >= 0.25       # measured 0.322
    assert float(np.median(df.maps["activity_col_4"][SEAM])) >= 0.12  # 0.146


def test_achromatic_ripple_wall_quiet_both():
    rng = np.random.default_rng(7)
    rip = np.full((64, 96, 3), 128.)
    rip += rng.integers(-1, 2, size=rip.shape)
    rip = np.clip(rip, 0, 255).astype(np.uint8)
    L = C.compute_boundary_layers(rip)
    df = LD.dense_field(rip)
    assert float((L.colour >= 0.25).mean()) < 0.01
    assert float((df.maps["activity_col_4"] >= 0.25).mean()) < 0.01


def test_dark_shadow_chromatic_ripple_contained():
    rng = np.random.default_rng(11)
    dark = np.full((64, 96, 3), (34., 22, 16))  # linear lum ~0.0095
    assert float(linear_grey(dark.astype(np.uint8)).mean()) < 0.02
    rip = np.clip(dark + rng.integers(-1, 2, size=dark.shape), 0, 255).astype(np.uint8)
    L = C.compute_boundary_layers(rip)
    df = LD.dense_field(rip)
    # measured maxima: consensus 0.054, dense 0.044 -- far below 0.25
    assert float(L.colour.max()) < 0.25
    assert float(df.maps["activity_col_4"].max()) < 0.25
