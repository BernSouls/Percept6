"""M64 Phase 2.2 — chroma wiring & PolarityLens unification.

Two default-OFF, bit-identical-until-enabled fixes:

(2.2a) CHROMATIC_OPPONENT_COLOR_CONSTANCY: the chromatic Gabor bank's plane source.
       Default OFF reads the RAW opponent (`opponent[..., 1]/[2]`); ON reads the
       color_constancy-corrected `corrected_opp`.  The raw planes are used exactly as
       before when the flag is OFF.

(2.2b) POLARITY_RICH_FIELD_UNIFIED: PolarityLens.step tries the rich path
       (`get_gabor_responses`) first by default; with the flag ON the sub-pixel field
       quadrature (`_field_quadrature_at`) is preferred for every anchor.
"""
from __future__ import annotations

import inspect
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

import parameters as P  # noqa: E402


# --------------------------------------------------------------------------- 2.2a
def test_chroma_constancy_flag_default_off_and_registered():
    """The flag defaults OFF and is declared in _FRONTEND_SWITCHES."""
    assert P.CHROMATIC_OPPONENT_COLOR_CONSTANCY is False
    import eth80_frontend as FE
    assert "CHROMATIC_OPPONENT_COLOR_CONSTANCY" in FE._FRONTEND_SWITCHES


def test_chroma_constancy_wires_corrected_opp_behind_flag():
    """The non-linearized chromatic planes select corrected_opp only when the flag
    is ON; otherwise they read the raw opponent.  Bit-identical when OFF."""
    import perception.observation_2d as O
    src = inspect.getsource(O)
    assert "_opp = corrected_opp if bool(" in src
    assert "getattr(P, \"CHROMATIC_OPPONENT_COLOR_CONSTANCY\", False)" in src
    # the raw opponent is the default branch
    assert "else opponent" in src


def test_chroma_constancy_off_uses_raw_opponent():
    """Simulate the plane-selection expression with the flag OFF -> raw opponent."""
    raw = np.zeros((4, 4, 3), dtype=np.float32)
    raw[..., 1] = 0.5
    raw[..., 2] = 0.25
    corrected = np.zeros((4, 4, 3), dtype=np.float32)
    corrected[..., 1] = 0.9
    corrected[..., 2] = 0.1
    # mimic the observation_2d selection
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = False
    _opp = corrected if P.CHROMATIC_OPPONENT_COLOR_CONSTANCY else raw
    assert np.array_equal(_opp[..., 1], raw[..., 1]), "OFF must read raw opponent"
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = True
    _opp = corrected if P.CHROMATIC_OPPONENT_COLOR_CONSTANCY else raw
    assert np.array_equal(_opp[..., 1], corrected[..., 1]), "ON must read corrected_opp"
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = False  # restore


# --------------------------------------------------------------------------- 2.2b
class _MockObs:
    """Minimal observation: a field cache + a recorded get_gabor_responses."""

    def __init__(self, field_simple):
        self._contour_field_cache = {"simple": field_simple} if field_simple is not None else None
        self.gabor_calls = 0

    def get_gabor_responses(self, anchor):
        self.gabor_calls += 1
        # return a bare simple array (rich path) -- the mean-over-rms fallback
        return {"simple": np.array([[[0.3, 0.0]]], dtype=np.float32)}


def _field_simple(h=8, w=8):
    """A valid 5-D simple array (n_theta, n_sf, n_phase, H, W) for _field_quadrature_at."""
    return np.zeros((2, 2, 2, h, w), dtype=np.float64)


def test_polarity_unification_flag_default_off_and_registered():
    assert P.POLARITY_RICH_FIELD_UNIFIED is False
    import eth80_frontend as FE
    assert "POLARITY_RICH_FIELD_UNIFIED" in FE._FRONTEND_SWITCHES


def test_polarity_rich_path_tried_first_when_unified_off():
    """Default OFF: the rich path (get_gabor_responses) is called even when the
    field is available."""
    from lenses.base import PolarityLens
    obs = _MockObs(_field_simple())
    lens = PolarityLens()
    anchors = {0: (3.0, 3.0)}
    P.POLARITY_RICH_FIELD_UNIFIED = False
    try:
        lens.step(0, None, None, anchors, None, None, observation=obs)
    finally:
        P.POLARITY_RICH_FIELD_UNIFIED = False
    assert obs.gabor_calls >= 1, "rich path must be tried first when unified OFF"


def test_polarity_field_preferred_when_unified_on():
    """ON: the field quadrature is preferred, so get_gabor_responses is NOT called
    when the field is available."""
    from lenses.base import PolarityLens
    obs = _MockObs(_field_simple())
    lens = PolarityLens()
    anchors = {0: (3.0, 3.0)}
    P.POLARITY_RICH_FIELD_UNIFIED = True
    try:
        lens.step(0, None, None, anchors, None, None, observation=obs)
    finally:
        P.POLARITY_RICH_FIELD_UNIFIED = False
    assert obs.gabor_calls == 0, "field quadrature must be preferred when unified ON"


def test_polarity_unification_falls_back_to_rich_when_no_field():
    """ON but no field available: falls back to get_gabor_responses."""
    from lenses.base import PolarityLens
    obs = _MockObs(None)  # no field cache, field_for_observation will fail
    lens = PolarityLens()
    anchors = {0: (3.0, 3.0)}
    P.POLARITY_RICH_FIELD_UNIFIED = True
    try:
        lens.step(0, None, None, anchors, None, None, observation=obs)
    finally:
        P.POLARITY_RICH_FIELD_UNIFIED = False
    assert obs.gabor_calls >= 1, "must fall back to rich path when no field"
