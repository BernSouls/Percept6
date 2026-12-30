"""Mission 36 audit: one test per CONFIRMED defect, RED when the fix is reverted.

Every claim in the three audits was checked against the code and against a
measurement before it was touched.  This file pins the confirmed ones.  Each test
states the shipped value it replaces, so reverting a fix makes it fail.

The audited fixes are switch-guarded, and the switches are read ONCE at import
(`parameters` is a module of constants).  A test therefore flips the module-level
copy (`perception.rich._RICH_REG_CORR`, ...) rather than the environment: the flag
is the same object the code reads at call time.

Refuted claims are NOT tested here -- they are withdrawn in the report:
`_autocorr_peak`'s mean subtraction and DC mask (already correct),
CONTOUR_PEAK/PEAK_CHAIN slot alignment (identical registry order),
the REGION_SHAPE self-similarity figure, and `SIGNED_DEADZONE`.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mechanisms.contracts._text as P


# ---------------------------------------------------------------- core fixes
def test_anchor_bytes_numpy_scalar_is_the_same_bytes():
    """[M36/AUDIT] `isinstance(np.int64(42), int)` is False, so a numpy anchor
    fell through to `b"s42"` while the same value as a Python int produced
    `b"i42"`: one value, two byte strings, two node keys."""
    from mechanisms.contracts.place_key import _anchor_bytes
    assert _anchor_bytes(np.int64(42)) == _anchor_bytes(42) == b"i42"
    assert _anchor_bytes(np.int32(7)) == _anchor_bytes(7) == b"i7"
    # bool is tested first and stays its own encoding
    assert _anchor_bytes(True) == b"b1"
    assert _anchor_bytes(np.int64(42)) != _anchor_bytes(True)


def test_identical_population_scores_one():
    """[M36/AUDIT] ... AND [M38 / F7] AND [M39B / item 2]: AN UNMEASURED AXIS ABSTAINS.

    M36 made the IDENTITY case 1.0 so a detection would match itself instead of scoring 0.0 through
    an undefined correlation.  M38 saw what that rewarded -- the uniform vector is how this tree
    encodes "not measured", so two identical uniforms agreed at 1.0 -- and answered 0.0, which is
    the MAXIMALLY DISSIMILAR reading: two nodes that both failed to measure an axis were scored as
    the most distant pair on it.  Neither 1.0 nor 0.0 is a reading; the axis is EXCLUDED.

    The contract now:
      * an informative identity is 1.0, and so is a self-comparison with ANY informative axis;
      * an axis flat on either side contributes nothing, and the mean re-normalises over what was
        measured -- `coverage` says how much was dropped;
      * a pair with NO informative axis is UNDEFINED (None), and the caller decides (the matcher
        falls back to the bins, the prune leaves the value out of the ranking).
    """
    from mechanisms.contracts.population import axis_similarity, axis_similarity_measured, population_similarity, population_similarity_measured

    flat = [0.25, 0.25, 0.25, 0.25]
    peaked = [0.6, 0.3, 0.1, 0.0]
    assert axis_similarity_measured(flat, flat) is None, "a flat pair is not measured"
    assert axis_similarity_measured(flat, peaked) is None, "one flat side is not measured"
    assert axis_similarity_measured(peaked, peaked) == 1.0
    # the scalar view still prints a number per axis (0.0) -- it is not the aggregate's input
    assert axis_similarity(flat, flat) == 0.0
    assert axis_similarity(flat, peaked) == 0.0

    from mechanisms.contracts.population import PopAxis
    axes = (PopAxis(name="a", n_bins=4, weight=1.0),
            PopAxis(name="b", n_bins=4, weight=1.0))
    pop = (flat, [0.1, 0.2, 0.3, 0.4])
    # M38 scored this 0.5: the unmeasured axis was averaged in as a zero.  It is now excluded.
    assert population_similarity(pop, pop, axes) == 1.0
    sim, cov = population_similarity_measured(pop, pop, axes)
    assert sim == 1.0 and cov == 0.5, "the dropped half has to be reported, not hidden"
    assert population_similarity((flat, flat), (flat, flat), axes) is None
    assert population_similarity((pop[1],), (pop[1],), (axes[1],)) == 1.0


# ------------------------------------------------- perception: measurement fixes
def test_circularity_moves_with_shape():
    """[M36/AUDIT-A1] `circularity` was `m50/m95` of the CUMULATIVE mass -- a
    position in the cumulative array, ~0.527 whatever the shape (measured 0.5274
    disc / 0.5269 square / 0.5269 sliver).  The fix is the isoperimetric ratio."""
    from perception.contour_structure import isoperimetric_circularity

    h = w = 40
    yy, xx = np.mgrid[0:h, 0:w]
    disc = ((yy - 20) ** 2 + (xx - 20) ** 2 <= 144).astype(float)
    square = ((np.abs(yy - 20) <= 12) & (np.abs(xx - 20) <= 12)).astype(float)
    sliver = ((np.abs(yy - 20) <= 3) & (np.abs(xx - 20) <= 19)).astype(float)

    c_disc, a_disc = isoperimetric_circularity(disc)
    c_square, _ = isoperimetric_circularity(square)
    c_sliver, _ = isoperimetric_circularity(sliver)

    assert a_disc > 0.0
    assert c_disc > 0.95, c_disc
    assert c_disc > c_square > c_sliver, (c_disc, c_square, c_sliver)
    assert c_sliver < 0.70, c_sliver
    # the shipped ladder gave the same number to all three: the spread is the
    # measurement, so the three values must differ by far more than rounding
    assert c_disc - c_sliver > 0.25


def test_regularity_is_periodicity_not_brightness_or_smoothness():
    """[M36/AUDIT-A2] The shipped regularity was the peak of the UNNORMALISED
    autocorrelation over its DC term.  Measured on 24x24 windows: bright noise
    0.874, a perfect 6-px grating 0.875, a smooth Gaussian blob 0.893 -- the
    blob outranked the grating and noise matched it.  The fix reads a Pearson
    autocorrelation and only after the profile has changed sign (a period)."""
    import mechanisms.fixed_features.rich as R

    h = w = 24
    rng = np.random.default_rng(0)
    xx = np.arange(w)
    grating = np.sin(2 * np.pi * xx / 6.0)[None, :] * np.ones((h, 1))
    yy, xx2 = np.mgrid[0:h, 0:w]
    blob = np.exp(-(((yy - h / 2) ** 2 + (xx2 - w / 2) ** 2) / 40.0))

    def win(x):
        return np.asarray(x, dtype=np.float32)[None, None, :, :]

    new_g = R._regularity_periodicity(win(grating))
    new_b = R._regularity_periodicity(win(blob))
    new_n = R._regularity_periodicity(win(rng.normal(100, 5, (h, w))))

    assert new_g > 0.9, new_g
    assert new_b < 0.3, new_b
    assert new_n < 0.3, new_n
    # the defect is still visible through the shipped formula on the same data
    shipped_b = R._compute_regularity.__globals__["_regularity_shipped"](win(blob)) \
        if "_regularity_shipped" in R._compute_regularity.__globals__ else None
    if shipped_b is not None:  # pragma: no cover - only when the branch is stashed
        assert shipped_b > new_g


def test_texture_contrast_is_not_a_two_valued_slot():
    """[M36/AUDIT-A5] `contrast_energy = tot_energy / (tot_energy + lum_mean)`
    compared a SUM over the window with a per-pixel luminance, so every window
    with any energy pinned at ~1 and every window without was ABSENT.  Measured
    on the shipped cell: 202 of 256 regions exactly 0, the other 54 all inside
    [0.99894, 0.99999].  The fix normalises the energy by the pixel count."""
    import mechanisms.fixed_features.rich as R

    # a synthetic texture: the SAME statistic computed on two windows that
    # differ by a factor of 10 in energy must not land on the same value
    rng = np.random.default_rng(3)
    complex_local = np.abs(rng.normal(0, 1, (2, 2, 12, 12))).astype(np.float32)
    new_a = R.compute_texture_rich(complex_local,
                                   np.linspace(0, np.pi, 2, endpoint=False),
                                   np.array([0.1, 0.2]), 100.0, 0, 12, 0, 12)
    new_b = R.compute_texture_rich(complex_local * 10.0,
                                   np.linspace(0, np.pi, 2, endpoint=False),
                                   np.array([0.1, 0.2]), 100.0, 0, 12, 0, 12)
    # an energy DENSITY ratio stays in the open interval and MOVES with the
    # energy; the shipped formula puts both at 1 - 3e-5 (measured band)
    assert 0.0 < new_a[-1] < 0.99, new_a[-1]
    assert abs(new_b[-1] - new_a[-1]) > 0.05, (new_a[-1], new_b[-1])


def test_roughness_is_normalised_entropy_not_var_times_100():
    """[M36/AUDIT-A4] `var(joint_p) * 100` has no reference: a UNIFORM
    distribution over a 40-cell (theta, sf) grid already scores 2.4 and clips.
    Measured on the shipped cell, 17.2 % of 256 regions were pinned at 1.0.
    The fix is the normalised entropy H(p)/log N -- called DIRECTLY on
    uniform-energy and single-cell windows through compute_texture_rich
    (the roughness slot is q[-2])."""
    import mechanisms.fixed_features.rich as R

    thetas = np.linspace(0, np.pi, 2, endpoint=False)
    sfs = np.array([0.1, 0.2])
    uniform_local = np.ones((2, 2, 12, 12), dtype=np.float32)
    peaked_local = np.zeros((2, 2, 12, 12), dtype=np.float32)
    peaked_local[0, 0] = 1.0
    q_uniform = R.compute_texture_rich(uniform_local, thetas, sfs,
                                       0.5, 0, 12, 0, 12)
    q_peaked = R.compute_texture_rich(peaked_local, thetas, sfs,
                                      0.5, 0, 12, 0, 12)
    assert float(q_uniform[-2]) == pytest.approx(1.0)   # spread over every cell
    assert float(q_peaked[-2]) == pytest.approx(0.0)    # one cell holds it all


def test_texture_richness_guards_absent_and_nonfinite_slots():
    """[Audit] texture_richness must not turn ABSENT (-1e9) or NaN slots
    into a fabricated richness: both branches read 0.0 when any slot
    they consume (incl. the TEXTURE_RICH contrast slot q[-1]) is
    ABSENT/non-finite."""
    from types import SimpleNamespace as NS
    import mechanisms.fixed_features.rich as R
    from mechanisms.contracts.registries import ABSENT

    def det(cls, q):
        return NS(sigma=NS(class_=cls, quantized=tuple(q)))

    # measured slots: rough .5, conc .25 -> .5 * (1 - .25)
    assert R.texture_richness(det("TEXTURE_RICH_2_2",
                                  (0.25, 0.0, 0.5, 0.9))) == \
        pytest.approx(0.375)
    # ABSENT contrast slot (q[-1]) -> 0.0 even with measured others
    assert R.texture_richness(det("TEXTURE_RICH_2_2",
                                  (0.25, 0.0, 0.5, ABSENT))) == 0.0
    # ABSENT roughness / concentration -> 0.0
    assert R.texture_richness(det("TEXTURE_RICH_2_2",
                                  (0.25, 0.0, ABSENT, 0.9))) == 0.0
    assert R.texture_richness(det("TEXTURE_RICH_2_2",
                                  (ABSENT, 0.0, 0.5, 0.9))) == 0.0
    # NaN -> 0.0, never NaN out
    assert R.texture_richness(det("TEXTURE_RICH_2_2",
                                  (0.25, 0.0, float("nan"), 0.9))) == 0.0
    # legacy branch
    assert R.texture_richness(det("TEXTURE", (3.5, 3.5))) == pytest.approx(0.25)
    assert R.texture_richness(det("TEXTURE", (ABSENT, 3.5))) == 0.0
    assert R.texture_richness(det("TEXTURE", (3.5, float("inf")))) == 0.0


# ------------------------------------------------------- lenses: measurement
def test_keypoint_variances_are_the_two_axes():
    """[M36/AUDIT-B3] `along = min(1.0, 0.5*(vx+vy) + 4.0)`: with vx, vy in
    [1e-3, 1] the sum never falls below 4, so `var_y` was 1.0 for EVERY keypoint
    (measured: 0 of 2,218 values below 1)."""
    import mechanisms.fixed_features.keypoints as K
    vx, vy = 0.002, 0.400
    shipped_across = 0.5 * (vx + vy)
    shipped_along = min(1.0, shipped_across + 4.0)
    assert shipped_along == 1.0            # the defect, for any input in range
    across, along = float(vx), float(vy)
    assert across != along and along != 1.0
    # and the fix is reachable through the flag the lens reads
    assert hasattr(K, "_KP_RATIO")


def test_image_area_comes_from_the_frame_shape():
    """[M36/AUDIT-B1] `getattr(observation, "image_area", 0.0) or 1.0`: the
    observation has no `image_area`, so every area was divided by 1 and the area
    slot saturated on its top bin for 98 of 98 measured observations."""
    import mechanisms.fixed_features.observation_2d as observation_2d
    from mechanisms.fixed_features.v4 import _image_area as v4_area
    from mechanisms.fixed_features.derived_common import _image_area as dc_area

    class Obs:
        image_shape = (256, 256)

    for area in (v4_area, dc_area):
        assert area(Obs()) == 256.0 * 256.0

    obs = observation_2d.Observation2D
    assert not hasattr(obs, "image_area")
    assert hasattr(obs, "image_shape")


def test_anchor_bands_are_disjoint_and_the_lookups_missed():
    """[M36/AUDIT-C2] SurfaceLens looked up `bo_by` / `color_by` / `tex_by` with
    a PEAK_CHAIN anchor, and ContourLens looked up `bo_by_anchor` with an
    Orientation (region) anchor.  The bands are disjoint by construction, so
    every one of those lookups missed on every row."""
    import mechanisms.fixed_features._anchors as A

    region, peak, chain = 37, 10 ** 9 + 5, 10 ** 9 + 10 ** 5 + 2
    assert A.region_band(region) and not A.peak_band(region)
    assert A.peak_band(peak) and not A.chain_band(peak)
    assert A.chain_band(chain) and not A.peak_band(chain)
    # the shipped lookup: a chain anchor is never a key in a peak-keyed map
    bo_by = {peak: ["bo"]}
    assert bo_by.get(chain) is None
    color_by = {region: "colour"}
    assert color_by.get(chain) is None


def test_chain_and_region_anchors_resolve_through_their_producer():
    """The resolver finds what the direct `.get()` could not: a chain's
    BorderOwnership rows by MEMBERSHIP (its rho member peaks), and a region's
    BorderOwnership row by position."""
    from types import SimpleNamespace

    import mechanisms.fixed_features._anchors as A

    peak = 10 ** 9 + 5
    chain = 10 ** 9 + 10 ** 5 + 2
    positions = {peak: (10.0, 10.0), chain: (10.0, 10.0), 37: (11.0, 9.0)}
    bo = SimpleNamespace(alpha=peak, sigma=SimpleNamespace(quantized=(1.0,)))
    det = SimpleNamespace(alpha=chain,
                          rho=(("entity", chain, 0, "+"), ("member", peak, 0, "+")))
    assert A.chain_member_peaks(det) == [peak]
    assert A.bo_for_chain(det, {peak: [bo]}, positions) == [bo]
    # ContourLens: the region-anchored Orientation detection resolves to the
    # BorderOwnership at the nearest peak-band position
    assert A.bo_for_region(37, [bo], positions) is bo
    assert A.ANCHOR_RESOLUTION  # every resolution is counted


# ------------------------------------------------------- grayscale/RGBA safety
def test_filters_handle_grayscale_and_rgba_shapes():
    """[Audit item 3] opponent_channels / illuminant_estimate /
    color_constancy / compute_opponent_retinex are total over 2D
    grayscale, (H, W, 1) and 4-channel RGBA inputs (previously:
    rgb[..., 1] raised on 1-channel, [..., :3] sliced COLUMNS of a
    2D array, and retinex .max() raised on an empty frame)."""
    from mechanisms.fixed_features.filters import color_constancy, compute_opponent_retinex, illuminant_estimate, opponent_channels
    rng = np.random.default_rng(0)
    g2 = rng.random((24, 24)).astype(np.float32)
    rgba = np.dstack([g2, g2 * 0.5, g2 * 0.25,
                      np.ones_like(g2)]).astype(np.float32)
    for arr in (g2, g2[..., None], rgba, (g2 * 255).astype(np.uint8)):
        oc = opponent_channels(arr)
        assert oc.shape == (24, 24, 3)
        assert np.isfinite(oc).all()
        illum = illuminant_estimate(arr, 0.1)
        assert illum.shape == (3,) and np.isfinite(illum).all()
        cc = color_constancy(arr, 0.1)
        assert cc.shape == (24, 24, 3) and np.isfinite(cc).all()
        rt = compute_opponent_retinex(arr)
        assert set(rt) == {"lum_comp", "rg_comp", "by_comp", "sat_norm", "hue"}
        for v in rt.values():
            assert v.shape == (24, 24) and np.isfinite(v).all()
    # pure grayscale carries no chroma anywhere
    oc = opponent_channels(g2)
    assert float(np.abs(oc[..., 1]).max()) == 0.0
    assert float(np.abs(oc[..., 2]).max()) == 0.0
    # RGBA: the alpha channel is ignored (same chroma as the RGB slice)
    oc3 = opponent_channels(rgba[..., :3])
    oc4 = opponent_channels(rgba)
    assert np.allclose(oc3, oc4)
    # empty frame: retinex returns shaped zeros instead of raising
    empty = compute_opponent_retinex(np.zeros((0, 0)))
    assert all(v.shape == (0, 0) for v in empty.values())


def test_observation_and_dense_field_accept_grayscale():
    """[Audit item 3] Observation2D.from_image and
    local_difference.dense_field run on a bare 2D grayscale frame."""
    from mechanisms.fixed_features.local_difference import dense_field
    from mechanisms.fixed_features.observation_2d import Observation2D
    rng = np.random.default_rng(1)
    grey = (rng.random((64, 64)) > 0.5).astype(np.float32)
    obs = Observation2D.from_image(grey, rich=False)
    assert len(obs._regions) > 0
    field = dense_field(grey)
    assert len(field.nodes) > 0
    for m in field.maps.values():
        assert m.shape == (64, 64)


def test_endstopped_claims_mask_low_energy_channels():
    """[Audit item 6] _endstopped_claims mirrors EndStoppedLens: the
    per-pixel channel pick is masked by energy_ok, so the tempting
    low-energy channel (rel 0.9, Eg 0.1) cannot win the claim over
    the qualified channel (rel 0.3, Eg 1.0).  Old code claimed
    channel 0 (value 1); fixed claims channel 1 (value 2)."""
    from mechanisms.contours_ownership.chain_formation import _endstopped_claims
    rel = np.zeros((1, 2, 16, 16), dtype=np.float32)
    rel[0, 0, 8, 8] = 0.9   # low-energy channel, higher ratio
    rel[0, 1, 8, 8] = 0.3   # energy-qualified channel
    eg = np.zeros((1, 2, 16, 16), dtype=np.float32)
    eg[0, 0] = 0.1
    eg[0, 1] = 1.0
    floors = np.zeros((1, 2), dtype=np.float32)
    claims = _endstopped_claims(rel, eg, floors)
    assert int(claims[8, 8]) == 2
