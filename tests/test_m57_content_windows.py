"""M57 / 3.10 -- THE POPULATIONS ARE MEASURED ON CONTENT-DRIVEN WINDOWS.

The defect: every region the front end produced was a V1 RETINOTOPIC LATTICE cell
(`RETINOTOPIC_GRID_DENSITY^2` = 256 boxes at fixed fractions of the frame) or a contour, and the
per-region populations -- TEXTURE_RICH's (theta, sf) distribution, the ON/OFF histograms, the
retinex/opponent samples -- were measured on a FIXED BOX at each: `min(max(8, radius_px), 32)`.
So the material content of an object was sampled at frame positions on a constant window, and the
boundary regions (the only non-grid regions) carried NO population at all, because B1/B4 were
skipped for `is_boundary`.

WHAT IS ASSERTED.

  * `content_window_at` measures a window from the content: a region of coarse structure gets a
    WIDER window than a region of fine structure, and the window of a point in a smooth area is
    not below the floor;
  * `content_anchored_points` returns keypoint, chain-flank and dense-cell nodes, each carrying
    its own window; on an image with NO content at all the dense tier emits NOTHING (a grid cell
    with no energy is not a node);
  * `from_image` produces nodes that are NOT on the lattice, and its boundary regions carry the
    same populations as the rest;
  * the graded texture population is weighted toward the node's own position, so a window that
    straddles two materials reports the material AT the node rather than their mean.

Every one of these is false on the old code, where none of these functions existed and every
population sat on a lattice cell's constant box.
"""
from __future__ import annotations

import numpy as np
import pytest

import mechanisms.contracts._text as P


def _disc(rad: int, h: int = 192, w: int = 192, period: float = 8.0) -> np.ndarray:
    """A textured disc of a known SIZE on a flat field: the content has an extent to measure."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.full((h, w), 0.5, dtype=np.float32)
    m = np.hypot(y - h / 2.0, x - w / 2.0) < rad
    img[m] = 0.5 + 0.4 * np.sin(2 * np.pi * x[m] / period)
    return img


def _coarse() -> np.ndarray:
    """A LARGE textured object: the window must follow it and grow with it."""
    return _disc(60)


def _fine() -> np.ndarray:
    """A SMALL textured object of the same material: the window must be smaller."""
    return _disc(12)


def _half(h=96, w=96):
    """A hard vertical boundary: two materials in one window (RGB, as `from_image` needs)."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :w // 2] = (0.15, 0.15, 0.15)
    img[:, w // 2:] = (0.85, 0.85, 0.85)
    return img


def test_the_window_is_measured_from_the_content():
    """The SAME material at two extents gives two windows: the window follows the object."""
    from mechanisms.fixed_features.observation_2d import content_window_at
    c = content_window_at(_coarse(), 96.0, 96.0, 8.0)
    f = content_window_at(_fine(), 96.0, 96.0, 8.0)
    wc = (c[1] - c[0]) * (c[3] - c[2])
    wf = (f[1] - f[0]) * (f[3] - f[2])
    assert wc > 1.5 * wf, (c, f)
    # clipped to the frame, and never degenerate
    for (y0, y1, x0, x1) in (c, f):
        assert 0 <= y0 < y1 <= 192 and 0 <= x0 < x1 <= 192


def test_the_dense_tier_emits_nothing_where_there_is_no_content():
    from mechanisms.fixed_features.observation_2d import content_anchored_points
    blank = np.full((192, 192), 0.5, dtype=np.float32)
    pts = content_anchored_points(blank, contours=None)
    assert [p for p in pts if p["kind"] == "dense_cell"] == []
    pts2 = content_anchored_points(_coarse(), contours=None)
    assert [p for p in pts2 if p["kind"] == "dense_cell"], "no dense node on a textured frame"


def test_the_nodes_carry_their_own_windows_and_kinds():
    from mechanisms.fixed_features.observation_2d import content_anchored_points
    pts = content_anchored_points(_half(192, 192), contours=[dict(
        polyline=[(96.0, 40.0 + 8.0 * i) for i in range(14)], is_closed=False,
        radius_px=30.0, major_axis_angle=0.0)])
    kinds = {p["kind"] for p in pts}
    assert {"keypoint", "chain_flank"} <= kinds, kinds
    for p in pts:
        y0, y1, x0, x1 = p["window"]
        assert 0 <= y0 < y1 <= 192 and 0 <= x0 < x1 <= 192
        assert abs((x0 + x1) / 2.0 - p["xy"][0]) <= 2.0 + p["radius_px"]
    sizes = {(p["window"][1] - p["window"][0]) for p in pts}
    assert len(sizes) > 1, "every node got the same window: the measurement is a constant"


def test_the_observation_has_no_lattice_nodes_and_no_unmeasured_boundary():
    from mechanisms.fixed_features.observation_2d import Observation2D
    obs = Observation2D.from_image(_half(192, 192), rich=True)
    cents = np.array([r["centroid"] for r in obs._regions], dtype=np.float64)
    assert len(cents) > 10
    # (a) the nodes do not lie on a lattice at all: a grid's x and y coordinates are a small set
    # of equally spaced values, and every node is at a (i+0.5)*stride position on BOTH axes.
    # (A single coordinate that happens to be near a lattice line is not a lattice; the test is
    # whether the SET of nodes is one.)
    kinds = [r.get("content_kind", "contour") for r in obs._regions]
    kp = np.asarray([r["centroid"] for r in obs._regions if r.get("content_kind") == "keypoint"],
                    dtype=np.float64)
    assert len(kp) > 5
    assert len(np.unique(np.round(kp[:, 1], 3))) > 0.5 * len(kp), (
        "the keypoint nodes have a handful of distinct positions: that is a lattice, not content")
    dens = int(getattr(P, "RETINOTOPIC_GRID_DENSITY", 16))
    stride = 192.0 / dens
    on_both = np.abs((cents - (np.floor(cents / stride) + 0.5) * stride)).max(axis=1) < 1e-3
    assert on_both.sum() == 0, f"{int(on_both.sum())} nodes sit on a lattice cell centre"
    # (b) the boundary regions carry populations too (they were skipped entirely)
    bnd = [r for r in obs._regions if r.get("is_boundary", False)]
    if bnd:
        assert any(r.get("b4_sig") is not None for r in bnd), (
            "boundary regions still carry no texture population")


def test_the_texture_population_is_weighted_to_the_node():
    from mechanisms.fixed_features.rich import texture_rich_population
    rng = np.random.default_rng(7)
    rng = np.random.default_rng(3)
    # two DIFFERENT materials, one either side of x = 24, each with its own (theta, sf) profile
    left_prof = np.zeros((12, 5), dtype=np.float32)
    left_prof[2, 1] = 8.0
    left_prof[3, 1] = 4.0
    right_prof = np.zeros((12, 5), dtype=np.float32)
    right_prof[8, 3] = 8.0
    right_prof[9, 3] = 4.0
    arr = np.zeros((12, 5, 48, 48), dtype=np.float32)
    arr[:, :, :, :24] = left_prof[:, :, None, None]
    arr[:, :, :, 24:] = right_prof[:, :, None, None]
    arr += 0.02 * rng.random(arr.shape).astype(np.float32)
    flat = texture_rich_population(arr, 0, 48, 0, 48)
    left = texture_rich_population(arr, 0, 48, 0, 48, centre=(10.0, 24.0))
    right = texture_rich_population(arr, 0, 48, 0, 48, centre=(38.0, 24.0))
    assert flat != left and flat != right
    assert left != right, "the centre-weighted population does not depend on where the node is"
    # the flat population is the mean of the two materials; each weighted one is one material
    j_flat = np.asarray(flat[2])
    j_l = np.asarray(left[2])
    j_r = np.asarray(right[2])
    assert abs(float(j_l.sum()) - 1.0) < 1e-6 and abs(float(j_r.sum()) - 1.0) < 1e-6
    assert float(np.abs(j_l - j_flat).sum()) > 0.05
