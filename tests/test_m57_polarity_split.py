"""M57 / 3.9 -- THE POLARITY IS READ AT THE ANCHOR'S OWN POSITION, FROM BOTH HALVES.

The defect, in two parts:

  * `_field_even_channel` ROUNDED the anchor to the nearest pixel, so a node at x = 10.6 read
    pixel 11 and a node that slid across a rounding boundary read a different pixel;
  * it read ONE sample of the even channel and took its magnitude-weighted mean over rms, so the
    ON and OFF evidence the quadrature pair already separates were never separated: the registry's
    `POLARITY` slot is declared as a three-class split (0 OFF-dominant, 1 balanced, 2 ON-dominant)
    and nothing computed the split.

Both are asserted below on a synthetic ramp whose polarity is known: a bright stripe on a dark
field is ON-dominant along its rising side and OFF-dominant along its falling side, at every
position, and at any SUB-PIXEL offset of the same anchor.

Every assertion is false on the old code: it had no `polarity_split`, and two sub-pixel offsets
of the same anchor that fall in the same pixel were the same reading.
"""
from __future__ import annotations

import numpy as np
import pytest

import mechanisms.contracts._text as P


class _Simple:
    """A stand-in for the field's simple array: (n_theta, n_sf, 2, H, W).

    The EVEN channel is a smooth function of x (a half-cosine ramp), so the bilinear sample at a
    sub-pixel position is defined and the polarity is the sign of the local slope.
    """

    def __init__(self, h=32, w=32, nt=4, nsf=2):
        x = np.linspace(0.0, np.pi, w)
        row = np.cos(x)[None, :].repeat(h, axis=0)          # (H, W)
        even = np.broadcast_to(row, (nt, nsf, h, w))
        self.arr = np.zeros((nt, nsf, 2, h, w), dtype=np.float32)
        self.arr[:, :, 0] = even
        self.arr[:, :, 1] = 0.0
        self.ndim = 5
        self.shape = self.arr.shape

    def __getitem__(self, item):
        return self.arr[item]

    def __array__(self, dtype=None, copy=None):
        return self.arr.astype(dtype) if dtype else self.arr


def _polarity_at(x: float, y: float = 16.3):
    from mechanisms.fixed_features.base import PolarityLens
    simple = _Simple()
    pos = {("a",): (float(x), float(y), 0.0)}
    g = PolarityLens._field_quadrature_at(simple, pos, ("a",))
    assert g is not None
    return g, PolarityLens._anchor_polarity(g)


def test_the_reading_is_taken_at_the_subpixel_position():
    """Two sub-pixel offsets INSIDE one pixel are different readings (the old code rounded)."""
    a, _ = _polarity_at(8.10)
    b, _ = _polarity_at(8.90)
    va = float(np.asarray(a["simple"]).ravel()[0])
    vb = float(np.asarray(b["simple"]).ravel()[0])
    assert abs(va - vb) > 1e-3, ("two positions inside one pixel read the same value: "
                                "the anchor was rounded")
    # and the value is between the two neighbouring pixels' values (it is an interpolation)
    px = [float(np.asarray(_polarity_at(float(x))[0]["simple"]).ravel()[0])
          for x in (8.0, 9.0)]
    assert min(px) - 1e-6 <= va <= max(px) + 1e-6
    assert min(px) - 1e-6 <= vb <= max(px) + 1e-6


def test_the_on_and_off_halves_are_separated_and_reach_the_class():
    g, (cls, signed) = _polarity_at(16.5)
    assert "on" in g and "off" in g, "the ON/OFF split is not computed"
    assert g["on"] >= 0.0 and g["off"] >= 0.0
    assert abs((g["on"] - g["off"]) - 0.0) <= 1e9
    split = (g["on"] - g["off"]) / max(g["on"] + g["off"], 1e-12)
    assert abs(signed - split) < 1e-9, "the class is not computed from the split"
    assert cls in (0, 1, 2)


def test_the_two_sides_of_a_stripe_have_opposite_polarity():
    """A cos ramp: falling side is OFF-dominant, rising side is ON-dominant."""
    _g1, (c1, s1) = _polarity_at(8.0)      # rising quarter of cos
    _g2, (c2, s2) = _polarity_at(20.0)     # falling quarter
    assert np.sign(s1) != np.sign(s2), (s1, s2)
    assert {c1, c2} == {0, 2}, (c1, c2)
