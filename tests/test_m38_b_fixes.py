"""[M38 / Part B] F3, F5 and F8: one grey, a symmetric gate, a hue that can be absent.

Each test is RED on revert of the change it names, and each states the measurement that made the
change necessary.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]


# ---------------------------------------------------------------------------------------------
# F3 -- ONE grey: sRGB -> linear light -> BT.709 Y, used by every caller
# ---------------------------------------------------------------------------------------------
def test_the_grey_is_bt709_on_linear_light() -> None:
    """RED on revert: three callers each computed their own, on gamma-encoded values.

    Two primaries at equal BT.709 luminance must produce the SAME grey.  On gamma-encoded values
    with 1/3 weights (the old `mean`), or with BT.601 weights (the old `opponent_channels`), a
    red-to-green swap at equal luminance moves the grey -- which is what rotated the gradients
    (M37: more than 3 degrees on 74 % of pixels, median 7.66).
    """
    from mechanisms.fixed_features.filters import linear_grey

    def enc(y: float) -> float:
        """linear light -> sRGB encoding (the inverse of the decode `linear_grey` applies)."""
        return 1.055 * y ** (1.0 / 2.4) - 0.055

    y = 0.20
    red = np.array([[[enc(y / 0.2126), 0.0, 0.0]]], dtype=np.float32)
    green = np.array([[[0.0, enc(y / 0.7152), 0.0]]], dtype=np.float32)
    gr = float(linear_grey(red)[0, 0])
    gg = float(linear_grey(green)[0, 0])
    assert abs(gr - gg) < 1e-6, (gr, gg)
    assert abs(gr - y) < 1e-6, gr


# ---------------------------------------------------------------------------------------------
# F5 -- the dense place gate is symmetric and abstains on cross-class owners
# ---------------------------------------------------------------------------------------------
def _sigs(nodes, cls, pop):
    """The shape `candidate_mask` reads: (class_, population) per node."""
    return {int(u): (cls, pop) for u in nodes}


# ---------------------------------------------------------------------------------------------
# F8 -- an unmeasured hue is absent, and the barrier sees chroma
# ---------------------------------------------------------------------------------------------
def test_an_unmeasured_hue_is_a_flat_axis_not_bin_zero() -> None:
    """RED on revert: `_vec("hue", 0.0)` said "this patch is red" when nothing was measured."""
    import inspect
    import mechanisms.fixed_features.v4 as V
    src = inspect.getsource(V)
    assert '_absent_vec("hue")' in src
    assert 'else _vec("hue", 0.0)' not in src
    from mechanisms.contracts.registries import population_axis
    from mechanisms.contracts.population import axis_similarity
    ax = population_axis("SURFACE_PATCH", "hue")
    flat = tuple([1.0 / ax.n_bins] * ax.n_bins)
    peaked = list(flat)
    peaked[0] = 1.0
    #: the fabricated zero used to score 1.0 against a genuinely red patch
    assert axis_similarity(list(flat), peaked) == 0.0


def test_an_isoluminant_boundary_is_a_wall() -> None:
    """RED on revert: a luminance-only barrier does not see red-on-green at equal luminance."""
    from mechanisms.fixed_features.filters import linear_grey, opponent_channels
    from mechanisms.enclosure.interior_field import interior_field

    def enc(y: float) -> float:
        return 1.055 * y ** (1.0 / 2.4) - 0.055

    n = 64
    yy, xx = np.mgrid[0:n, 0:n]
    disc = ((yy - n / 2.0) ** 2 + (xx - n / 2.0) ** 2) < (n / 3.0) ** 2
    y = 0.20
    red = np.array([enc(y / 0.2126), 0.0, 0.0])
    green = np.array([0.0, enc(y / 0.7152), 0.0])
    rgb = np.where(disc[..., None], red, green).astype(np.float32)
    lum = linear_grey(rgb)
    assert float(lum.max() - lum.min()) < 1e-6, "the fixture is not isoluminant"
    opp = opponent_channels(rgb)
    chroma = np.stack([opp[..., 1], opp[..., 2]], axis=-1)

    alone = interior_field(lum)
    seen = interior_field(lum, chroma=chroma)
    #: the luminance-only field must NOT invent a barrier out of float rounding (F8's absolute
    #: floor), and the chroma-aware field must find the real one
    assert float(alone["edge"].max()) < 1e-6, float(alone["edge"].max())
    assert float(seen["edge"].max()) > 0.9
    assert float(seen["interior"][n // 2, n // 2]) > 0.5
    assert float(seen["interior"][1, 1]) < 0.5


def test_the_field_reads_the_observation_colour() -> None:
    """RED on revert: `interior_field_for` never asked the observation for its colour planes."""
    import inspect
    import mechanisms.enclosure.interior_field as I
    assert "INTERIOR_CHROMA_BARRIER" in inspect.getsource(I._chroma_planes)
    import mechanisms.contracts._text as P
    assert P.INTERIOR_CHROMA_BARRIER is True
    assert float(P.INTERIOR_EDGE_ABS_MIN) > 0.0


# ---------------------------------------------------------------------------------------------
# F9 -- the junction turn test is continuous across its tolerance
# ---------------------------------------------------------------------------------------------
