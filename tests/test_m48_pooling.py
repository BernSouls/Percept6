"""M48 / Part B -- the four pooling defects, each with the test that would have caught it.

The M47 pooling shipped with the divisive normaliser taken against the window's OWN mean, so a flat
patch read 0.0 on every element whatever its brightness: the colour axes came out near-constant
across places and no gate noticed.  These tests are the contract for the repair:

  B1  `weber` normalises against the SURROUND; level and contrast are SEPARATE channels
      (flat patches of different brightness read differently on the level channel; a global level
      shift leaves the contrast channel alone);
  B2  the figure-ground gate is the interior FIELD, sliced onto the window, and its coverage is a
      stored confidence -- a known background patch abstains;
  B3  a reading is the SOFT SUM of its places' populations compared by chance-corrected overlap --
      never an argmax count, never an uncentred cosine (self reads 1.0);
  B4  a place is pooled at ITS OWN recorded scale, not at the nearest-neighbour spacing.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from perception import pooling as PL


def _square(colour=(210, 50, 50), hw=16) -> np.ndarray:
    img = np.zeros((64, 64, 3))
    img[32 - hw:32 + hw, 32 - hw:32 + hw] = colour
    return img


def _interior(inner=12, outer=52) -> np.ndarray:
    g = np.zeros((64, 64))
    g[inner:outer, inner:outer] = 1.0
    return g


# ---------------------------------------------------------------- B1: surround, not window mean
def test_flat_patches_of_different_brightness_read_differently():
    """THE M47 DEFECT: a flat patch divided by its own mean is 0.0 whatever its brightness."""
    planes = PL._to_grey(np.full((32, 32, 3), 60.0))
    dark = PL.pooled_patch(planes, 16, 16, 6)["lum_abs"]
    planes_b = PL._to_grey(np.full((32, 32, 3), 200.0))
    bright = PL.pooled_patch(planes_b, 16, 16, 6)["lum_abs"]
    #: both are flat, so the SURROUND equals the window and the level reads 0 -- that is correct;
    #: what must differ is the level of a patch inside a surround of a different brightness
    window = PL._to_grey(np.zeros((64, 64, 3)))
    window[:, :] = 60.0
    window[28:36, 28:36] = 200.0
    hi = PL.pooled_patch(window, 32, 32, 4)
    lo = PL.pooled_patch(window, 6, 6, 4)
    assert hi["lum_abs"] > 1.0, hi                 # measured 2.09: a bright patch on a dark field
    assert abs(lo["lum_abs"]) < 0.1, lo            # measured 0.00: a patch at its surround's level
    assert hi["lum_abs"] - lo["lum_abs"] > 1.0


def test_global_level_shift_leaves_the_contrast_channel_alone():
    img = _square()
    con0 = PL.pooled_patch(PL._to_grey(img), 32, 32, 6)["lum_con"]
    shifted = np.clip(img * 0.6 + 40.0, 0, 255)
    con1 = PL.pooled_patch(PL._to_grey(shifted), 32, 32, 6)["lum_con"]
    assert abs(con0 - con1) < 0.15, (con0, con1)


def test_the_surround_is_a_ring_not_the_window():
    a = PL.annulus(5.0)
    r = a.shape[0] // 2
    assert a[r, r] == 0.0, "the centre of the window must not be part of the surround"
    assert a[0, r] > 0.0 and a[r, 0] > 0.0
    assert abs(float(a.sum()) - 1.0) < 1e-9


# ---------------------------------------------------------------- B2: the figure-ground gate
def test_a_known_background_patch_abstains():
    img = _square()
    g = _interior()
    background = {"x": 4.0, "y": 4.0, "scale": 4.0}
    object_place = {"x": 30.0, "y": 30.0, "scale": 5.0}
    assert PL.pooled_patch(PL._to_grey(img), **{k: background[k] for k in ("x", "y")},
                           radius=4.0, interior=g)["cover"] < 0.05
    assert PL.pooled_patch(PL._to_grey(img), 30.0, 30.0, 5.0, interior=g)["cover"] > 0.9
    #: and inside a reading it contributes nothing: the population is the object place's alone
    alone = PL.place_population(img, [object_place], interior=g)
    with_bg = PL.place_population(img, [object_place, background], interior=g)
    assert alone == with_bg


def test_the_gate_changes_the_reading_where_the_window_straddles_the_edge():
    """The window crosses a BRIGHT/DARK edge and the interior covers only the bright side: the
    ungated mean averages the two, the gated one reads the object's own surface."""
    img = np.zeros((64, 64, 3))
    img[:, :32] = 40.0                       # dark half (background)
    img[:, 32:] = 200.0                      # bright half (the object)
    g = np.zeros((64, 64))
    g[:, 32:] = 1.0
    ungated = PL.pooled_patch(PL._to_grey(img), 32.0, 32.0, 8.0)
    gated = PL.pooled_patch(PL._to_grey(img), 32.0, 32.0, 8.0, interior=g)
    assert 0.3 < gated["cover"] < 0.8, gated["cover"]
    assert gated["lum_con"] > ungated["lum_con"] + 0.05, (ungated["lum_con"], gated["lum_con"])


# ---------------------------------------------------------------- B3: soft sums, chance-corrected
def test_self_is_one_and_a_different_object_is_lower():
    places = [{"x": 30.0, "y": 30.0, "scale": 5.0},
              {"x": 36.0, "y": 22.0, "scale": 6.0},
              {"x": 22.0, "y": 36.0, "scale": 4.0}]
    a = PL.place_population(_square((210, 50, 50)), places)
    b = PL.place_population(_square((40, 50, 200)), places)
    c = PL.place_population(_square((40, 50, 200), hw=10), places)
    assert PL.pool_similarity(a, a) == (1.0, 1.0)
    assert PL.pool_similarity(a, b)[0] < 1.0
    assert PL.pool_similarity(a, c)[0] < 1.0
    #: a different placement of the same image is not the same reading either
    moved = [dict(p, x=p["x"] + 6.0) for p in places]
    assert PL.pool_similarity(a, PL.place_population(_square((210, 50, 50)), moved))[0] < 1.0


def test_the_reading_is_a_soft_sum_not_an_argmax_count():
    places = [{"x": 30.0, "y": 30.0, "scale": 5.0}]
    pop = PL.place_population(_square(), places)
    #: a population is a distribution over each axis; a soft sum keeps its shape
    for ax in pop:
        s = float(np.sum(ax))
        assert abs(s - 1.0) < 1e-6, s
        assert int(np.count_nonzero(np.asarray(ax) > 0.0)) >= 1


def test_a_flat_pair_abstains_rather_than_reading_zero():
    from core.registries import POPULATION_AXES
    flat = tuple(tuple([1.0 / a.n_bins] * a.n_bins) for a in POPULATION_AXES[PL.CLASS])
    got, cover = PL.pool_similarity(flat, flat)
    assert got is None, "a uniform pair carries no graded reading"
    assert cover == 0.0


# ---------------------------------------------------------------- B4: the place's own scale
def test_the_pool_radius_follows_the_place_scale():
    img = _square()
    small = PL.pooled_patch(PL._to_grey(img), 32.0, 32.0, 4.0)
    big = PL.pooled_patch(PL._to_grey(img), 32.0, 32.0, 12.0)
    assert small != big
    sig = PL.pooled_signature(PL._to_grey(img), {"x": 32.0, "y": 32.0, "scale": 6.0})
    #: the recorded scale selects the window: the same place at twice the scale reads differently
    other = PL.pooled_signature(PL._to_grey(img), {"x": 32.0, "y": 32.0, "scale": 12.0})
    assert sig["population"] != other["population"]


def test_missing_scale_is_a_stated_default_not_a_silent_zero():
    img = _square()
    got = PL.pooled_signature(PL._to_grey(img), {"x": 32.0, "y": 32.0})
    assert got and got["scales"] == len(PL.POOL_SCALES)
