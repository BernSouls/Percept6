"""Polarity prefers the per-region Gabor summary when available."""

import numpy as np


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


def test_polarity_uses_rich_summary_before_field():
    """The rich path (get_gabor_responses) is called even when the
    field is available."""
    from mechanisms.fixed_features.base import PolarityLens
    obs = _MockObs(_field_simple())
    lens = PolarityLens()
    anchors = {0: (3.0, 3.0)}
    lens.step(0, None, None, anchors, None, None, observation=obs)
    assert obs.gabor_calls >= 1, "rich path must be tried first"
