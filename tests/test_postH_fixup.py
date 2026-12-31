"""Post-H fixup pins (continuity selection/emission balance).

BOUNDARY: termination removed from reserves (Build A3 demotes it;
reserving it consumed one slot + neighbour per place), contour kinds
reserved first under a cap, reserve loop honours unique-neighbour
(incl. the caller's long-range reserve), cocircular mutual-arc path
restored with chord guard.
STRUCTURE: adjacency/radial_layout join typed reserves (second slot
each); adjacency locality threshold is scale-relative (legacy
absolute gap_n <= 0.35 unreachable at current anchor spacing);
_ray_far candidate gate rs >= 0.45 removed so F28 enclosure judges
enclosed pairs with r_hi < 0.45; flat gate only on degenerate views.
F25 COLOUR: both-flat skip gated on dE < COLOUR_STEP_MIN_LAB so a
solid flat red<->blue step fires while flat noise stays silent.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import channels_placemap.continuity as CT
import channels_placemap.placemap as PM
import contracts.contracts as C


def _row(w, j, kind, dist=0.1):
    return (float(w), 0, int(j), kind, 0.0, float(dist), (("gap_n", 1.0),))


def _kinds(rows):
    return Counter(r[3] for r in rows)


# ------------------------------------------------------- BOUNDARY reserves
def test_boundary_reserves_contours_not_termination():
    """Termination rows dominate raw priority (present for every
    neighbour) yet contours+cues must survive selection: collinear
    reserved twice, cocircular/parallel reserved, termination only
    via leftover fill."""
    rows = []
    for j in range(2, 12):
        rows.append(_row(0.99, j, "termination"))
        rows.append(_row(0.70, j, "junction_link"))
    for j in range(2, 10):
        rows.append(_row(0.50, j, "contour_collinear"))
    rows.append(_row(0.45, 5, "contour_cocircular"))
    rows.append(_row(0.48, 6, "parallel_edge"))
    rows.append(_row(0.65, 7, "corner_turn"))
    rows.sort(key=lambda r: -r[0])  # priority order, as in production
    chosen = CT._select_unique_rows(
        rows, 8,
        reserve_kinds=CT._SELECT_RESERVE_KINDS["BOUNDARY"],
        reserve_cap=CT._SELECT_RESERVE_CAP["BOUNDARY"])
    k = _kinds(chosen)
    assert k["contour_collinear"] == 2
    assert k["contour_cocircular"] == 1
    assert k["parallel_edge"] == 1
    assert k["junction_link"] >= 1 and k["corner_turn"] >= 1
    assert k["termination"] <= 2  # fill leftovers only, never reserved


def test_reserve_loop_respects_used_neighbours():
    """A reserve may not share the long-range reserve's neighbour:
    the best collinear row targets the same neighbour, so the next
    collinear row must be taken instead."""
    first_long = _row(0.9, 2, "long_range")
    rows = [_row(0.95, 2, "contour_collinear"),
            _row(0.80, 3, "contour_collinear"),
            _row(0.70, 4, "junction_link")]
    rows.sort(key=lambda r: -r[0])
    chosen = CT._select_unique_rows(
        rows, 4, reserve_kinds=("contour_collinear", "junction_link"),
        first_long=first_long)
    coll_nbrs = [r[2] for r in chosen if r[3] == "contour_collinear"]
    assert coll_nbrs == [3]


# ---------------------------------------------------- STRUCTURE reserves
def test_structure_typed_reserves_skip_used_neighbour():
    """adjacency/radial_layout reserved alongside containment; the
    typed loop skips neighbours already consumed (used_nbrs) -- the
    best containment row targets a used neighbour, so the next
    containment row must be taken; low-weight adjacency/radial rows
    survive only via their reserves (weight-ordered fill and the
    part_offset-dominated mid band would drop them)."""
    rows = [_row(0.95, 12, "part_offset", dist=0.4),
            _row(0.90, 13, "part_offset", dist=0.4),
            _row(0.88, 14, "part_offset", dist=0.4),
            _row(0.90, 5, "containment", dist=0.9),  # neighbour used
            _row(0.85, 6, "containment", dist=0.9),
            _row(0.80, 7, "bilateral_symmetry", dist=0.9),
            _row(0.10, 9, "adjacency", dist=0.1),
            _row(0.09, 10, "adjacency", dist=0.1),
            _row(0.08, 11, "radial_layout", dist=0.1)]
    rows.sort(key=lambda r: -r[0])
    chosen = CT._select_structure_rows(
        rows, 6, typed=True, used_nbrs=frozenset((5,)))
    k = _kinds(chosen)
    assert all(r[2] != 5 for r in chosen)
    assert k["containment"] == 1 and k["bilateral_symmetry"] == 1
    assert k["adjacency"] == 2 and k["radial_layout"] == 1


# ------------------------------------------------------- cocircular arc
def _boundary(**kw):
    n = C.READOUT_DIMS["BOUNDARY"]
    z = np.zeros((2, n))
    args = dict(out=[], i=0, j=1, gap_n=0.3, bearing=0.0, dist=0.1,
                chord=0.0, tang=np.array([0.0, 0.0]),
                coh=np.array([1.0, 1.0]), corner=np.zeros(2),
                junc=np.zeros(2), curv=np.array([1.0, 1.0]), z_bnd=z)
    args.update(kw)
    out = args.pop("out")
    CT._emit_boundary(out, **args)
    return out


def test_cocircular_mutual_arc_with_cues_present():
    """Arc: tangents agree with each other (mutual >= 0.6) but turn
    37deg > COLLINEAR_TURN_MAX and chord alignment < 0.70, so neither
    collinear nor the chord-aligned cocircular path fires; the mutual
    path must emit cocircular even with junction/corner cues on."""
    out = _boundary(tang=np.array([-0.65, 0.0]),
                    junc=np.array([1.0, 0.0]))
    kinds = [r[3] for r in out]
    assert "contour_cocircular" in kinds
    assert "contour_collinear" not in kinds
    assert "junction_link" in kinds  # cues coexist, not crowded out


def test_cocircular_sameside_arc_needs_curvature_corroboration():
    """Same-side tangent offsets (turn 37deg > collinear max, chord
    alignment < 0.70): cocircular fires only with same-sign curvature
    above CURV_MIN at both ends; zero curvature -> rejected (F7)."""
    out = _boundary(chord=0.0, tang=np.array([-0.75, -0.1]),
                    curv=np.array([1.0, 1.0]))
    assert "contour_cocircular" in [r[3] for r in out]
    out0 = _boundary(chord=0.0, tang=np.array([-0.75, -0.1]),
                     curv=np.array([0.0, 0.0]))
    assert "contour_cocircular" not in [r[3] for r in out0]


def test_cocircular_chord_guard_rejects_parallel_tangents():
    """F7 guard: mutually-parallel tangents whose chord is far off
    (min chord alignment < 0.25) never emit cocircular."""
    out = _boundary(chord=1.2, tang=np.array([0.0, 0.0]))
    kinds = [r[3] for r in out]
    assert "contour_cocircular" not in kinds


# ------------------------------------------------ STRUCTURE emission gates
def _structure(rs, thetas, gap_n, dist, **kw):
    z = np.zeros((2, C.READOUT_DIMS["STRUCTURE"]))
    edges = []
    CT._emit_structure(edges, 0, 1, gap_n, 0.0, dist, rs, thetas, z, **kw)
    return [e[3] for e in edges]


def test_structure_enclosure_below_045_emits_containment():
    """Genuinely enclosed pair with r_hi = 0.30 < 0.45 (r_lo + rho
    <= r_hi, same ray) emits containment under the F28 test."""
    kinds = _structure([0.05, 0.30], [0.3, 0.3], gap_n=1.0, dist=0.25)
    assert "containment" in kinds


def test_adjacency_scale_relative_threshold():
    """gap_n = 0.5 exceeds the legacy absolute 0.35 (unreachable at
    current anchor spacing) but is local under the scale-relative
    threshold: adjacency fires, part_offset (its complement) does not."""
    kinds_default = _structure([0.5, 0.52], [0.0, 0.1], 0.5, 0.2)
    assert "adjacency" not in kinds_default
    assert "part_offset" in kinds_default
    kinds_scaled = _structure([0.5, 0.52], [0.0, 0.1], 0.5, 0.2,
                              adj_gap_max=0.7)
    assert "adjacency" in kinds_scaled
    assert "part_offset" not in kinds_scaled
    assert "radial_layout" in kinds_scaled


# ------------------------------------------------------------- F25 COLOUR
def _colour(lab_i, lab_j, flat):
    z = np.zeros((2, C.READOUT_DIMS["COLOUR"]))
    out = []
    anchors = np.array([[0.0, 0.0], [5.0, 0.0]])
    labs = np.array([lab_i, lab_j], dtype=float)
    mp = np.zeros((4, 4))
    CT._emit_colour(out, 0, 1, 0.3, 0.0, 0.1, anchors, labs,
                    mp, mp, mp, z, thr_dE=10.0,
                    flat=np.array(flat, dtype=bool))
    return [r[3] for r in out]


def test_flat_solid_colour_step_fires_flat_noise_silent():
    """Both-flat pair: a genuine Lab step (red vs blue, dE >> floor)
    emits contrast_step; a noise-level Lab difference emits nothing."""
    step = _colour([50.0, 40.0, 30.0], [50.0, -30.0, -40.0], [True, True])
    assert "contrast_step" in step
    noise = _colour([50.0, 0.0, 0.0], [51.0, 0.5, 0.0], [True, True])
    assert noise == []


# ------------------------------------------------------- pipeline checks
def _geos(img, tag):
    tmp = Path(tempfile.mkdtemp(prefix="postH_"))
    p = str(tmp / f"{tag}.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pm = PM.build_place_map(p, view_id=f"{tag}:0", object_id=tag)
    return pm, CT.build_channel_geometries(pm, p)


def test_pipeline_containment_candidates_below_045():
    """Concentric discs: inner places are enclosed by annulus places
    at r_hi < 0.45; with the stale rs >= 0.45 candidate gate those
    pairs never reached the emitter."""
    img = np.full((256, 256, 3), 128, dtype=np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    d2 = (xx - 128) ** 2 + (yy - 128) ** 2
    img[d2 <= 80 ** 2] = (200, 200, 200)
    img[d2 <= 30 ** 2] = (70, 70, 70)
    pm, geos = _geos(img, "discs")
    r_of = {p.place_id: float(p.r_norm) for p in pm.places}
    cont = [e for e in geos["STRUCTURE"].edges if e.kind == "containment"]
    assert cont, "expected containment edges on concentric discs"
    assert any(max(r_of[e.a], r_of[e.b]) < 0.45 for e in cont)


def test_pipeline_solid_flat_colour_halves_step():
    """End-to-end: two solid flat colour halves (both places flat)
    still emit contrast_step across the boundary."""
    img = np.empty((256, 256, 3), dtype=np.uint8)
    img[:, :128] = (200, 30, 30)
    img[:, 128:] = (30, 30, 200)
    _pm, geos = _geos(img, "redblue")
    kinds = Counter(e.kind for e in geos["COLOUR"].edges)
    assert kinds["contrast_step"] >= 1
