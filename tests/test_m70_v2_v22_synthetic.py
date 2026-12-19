"""[v2.2] Synthetic tests for the representation pass (no ETH-80 required).

Batch 1: side-car position wiring (without touching anchor_of_node), bounded
saturated flag encoding, V-shape collinear rejection + weight match, step
weights by strength/gap only, true bilateral mirror symmetry vs point
reflection, STRUCTURE distance-band selection / long-range reach, termination
cue, and slot occupancy audit.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                             # noqa: E402
from matching.m70 import CHANNELS, contracts as C                  # noqa: E402
from matching.m70 import continuity as CT                          # noqa: E402
from matching.m70 import placemap as PM                            # noqa: E402


@pytest.fixture(autouse=True)
def _m70_on():
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


def _place(x=10.0, y=10.0):
    return C.Place(place_id="v:p000", view_id="o/1:0", object_id="o/1",
                   landmark="sample", anchor=(x, y), centroid=(50.0, 50.0),
                   extent=100.0, frame_angle=0.0, r_norm=0.0, theta=0.0,
                   curvature_norm=0.0, n_rings=3, n_sectors=8)


# ------------------------------------------------- 1. side-car position wiring
def test_sidecar_positions_are_read_without_touching_anchor_of_node():
    anchor_of_node = {1: (10.0, 10.0)}
    g = SimpleNamespace(
        subgraph=SimpleNamespace(anchor_of_node=anchor_of_node),
        node_positions={1: (10.0, 10.0), 2: (11.0, 9.0), 3: (12.0, 8.0)})
    ids, pts = PM._sidecar_positions(g)
    assert ids == [1, 2, 3]
    assert np.allclose(pts, [[10.0, 10.0], [11.0, 9.0], [12.0, 8.0]])
    #: read-only: anchor_of_node is untouched and still only has node 1
    assert g.subgraph.anchor_of_node == {1: (10.0, 10.0)}
    #: missing side-car is empty, never an error
    ids2, pts2 = PM._sidecar_positions(SimpleNamespace(subgraph=SimpleNamespace(
        anchor_of_node={})))
    assert ids2 == [] and pts2.shape == (0, 2)


def test_sidecar_detections_feed_flags_in_readouts():
    sigs = {
        1: ("BORDER_OWNERSHIP", SimpleNamespace(
            class_="BORDER_OWNERSHIP", quantized=(0.0, 7.0, 0.0, 7.0))),
        2: ("ENDSTOPPED", SimpleNamespace(class_="EndStopped", quantized=())),
        3: ("T", SimpleNamespace(class_="JUNCTION", quantized=())),
    }
    g = SimpleNamespace(sigs=sigs, subgraph=SimpleNamespace(
        anchor_of_node={1: (10.0, 10.0)}))
    place = _place()
    zero = np.zeros((20, 20))
    side_pts = np.array([[10.0, 10.0], [10.5, 10.0]])
    r = PM._readouts_for(
        place=place, grey=np.full((20, 20), 100.0), grad_mag=zero,
        L=zero, A=zero, B=zero, act_map=None, g=g, gids=[1],
        nodes=[], graph_pts=np.array([[10.0, 10.0]]),
        dense_pts=np.zeros((0, 2)), support_r=2.0,
        side_ids=[2, 3], side_pts=side_pts)
    #: side-car end-stopped -> termination slot; T junction -> slot 28
    assert r.boundary[30] > 0.5
    assert r.boundary[28] > 0.5
    assert r.boundary[26] > 0.5


# ------------------------------------------------ 2. bounded flags / saturation
def test_flags_use_saturated_presence_not_fraction_of_all_nodes():
    sigs = {k: ("CORNER", SimpleNamespace(class_="CORNER", quantized=()))
            for k in range(1, 5)}
    g = SimpleNamespace(sigs=sigs)
    #: 4 corners among 500 nearby nodes: old fraction = 0.008, new = 1-e^-4
    flags = PM._graph_flags(g, list(range(1, 501)))
    assert flags["corner"] == pytest.approx(1.0 - math.exp(-4.0))
    assert flags["corner"] > 0.9
    assert flags["junction"] == 0.0
    #: one detection is already >= FLAG_PRESENT_MIN > 0.30
    assert (1.0 - math.exp(-1.0)) >= CT.FLAG_PRESENT_MIN
    #: corner_turn now fires from a single wired corner detection
    z = np.zeros((2, C.READOUT_DIMS["BOUNDARY"]))
    out = []
    CT._emit_boundary(out, 0, 1, 0.3, 0.0, 0.1, chord=0.0,
                      tang=np.array([math.pi / 2, math.pi / 2]),
                      coh=np.array([0.0, 0.0]),
                      corner=np.array([1.0 - math.exp(-1.0), 0.0]),
                      junc=np.array([0.0, 0.0]),
                      curv=np.array([0.0, 0.0]), z_bnd=z)
    assert out and out[0][3] == "corner_turn"


# ------------------------------------------- 3. V-shape rejection + weight match
def test_v_shape_is_rejected_by_mutual_tangent_alignment():
    z = np.zeros((2, C.READOUT_DIMS["BOUNDARY"]))
    out = []
    #: both tangents are 30 deg from the chord (pass chord alignment), but
    #: 60 deg from each other -> V-shape, rejected (turn > 35 deg)
    t = math.radians(30.0)
    CT._emit_boundary(out, 0, 1, 0.3, 0.0, 0.1, chord=0.0,
                      tang=np.array([t, -t]),
                      coh=np.array([1.0, 1.0]),
                      corner=np.array([0.0, 0.0]),
                      junc=np.array([0.0, 0.0]),
                      curv=np.array([0.0, 0.0]), z_bnd=z)
    assert not out or out[0][3] != "contour_collinear"
    #: a gentle 20 deg mutual bend is collinear
    t2 = math.radians(10.0)
    out2 = []
    CT._emit_boundary(out2, 0, 1, 0.3, 0.0, 0.1, chord=0.0,
                      tang=np.array([t2, -t2]),
                      coh=np.array([1.0, 1.0]),
                      corner=np.array([0.0, 0.0]),
                      junc=np.array([0.0, 0.0]),
                      curv=np.array([0.0, 0.0]), z_bnd=z)
    assert out2 and out2[0][3] == "contour_collinear"


def test_collinear_emitter_weight_matches_geometry_only_weight():
    z = np.ones((2, C.READOUT_DIMS["BOUNDARY"])) * 0.0
    t = math.radians(12.0)
    out = []
    CT._emit_boundary(out, 0, 1, 0.3, 0.0, 0.1, chord=0.0,
                      tang=np.array([t, -t]),
                      coh=np.array([1.0, 1.0]),
                      corner=np.array([0.0, 0.0]),
                      junc=np.array([0.0, 0.0]),
                      curv=np.array([0.0, 0.0]), z_bnd=z)
    assert out and out[0][3] == "contour_collinear"
    w, kind, extra = out[0][0], out[0][3], dict(out[0][6])
    e = C.GeometryEdge(a="p0", b="p1", kind=kind, weight=w,
                       bearing=0.0, distance=0.1, extra=out[0][6])
    g = CT.geometry_only_weight(e)
    assert w == pytest.approx(g, rel=1e-9)
    assert extra["turn_rad"] == pytest.approx(2.0 * t)


# ------------------------------------------------- 4. step weights (no agr)
def test_step_weights_use_strength_and_gap_not_endpoint_agreement():
    z_col_a = np.zeros((2, C.READOUT_DIMS["COLOUR"]))
    z_col_b = np.ones((2, C.READOUT_DIMS["COLOUR"])) * 100.0
    labs = np.array([[50.0, 10.0, 10.0], [50.0, 30.0, 10.0]])
    zmap = np.zeros((4, 4))
    outs = []
    for z in (z_col_a, z_col_b):
        out = []
        CT._emit_colour(out, 0, 1, 0.3, 0.0, 0.1,
                        anchors=[(1.0, 1.0), (1.0, 1.0)], labs=labs,
                        L_map=zmap, A_map=zmap, B_map=zmap,
                        z_col=z, thr_dE=CT.COLOUR_STEP_MIN_LAB)
        assert out and out[0][3] == "contrast_step"
        outs.append(out[0][0])
        ex = dict(out[0][6])
        dE = float(np.linalg.norm(labs[0] - labs[1]))
        step = 1.0 - math.exp(-dE / CT.COLOUR_STEP_MIN_LAB)
        chroma_share = 20.0 / 20.0
        expected = math.exp(-0.3) * step * (0.4 + 0.6 * chroma_share)
        assert outs[-1] == pytest.approx(expected, rel=1e-9)
        assert ex["step_strength"] == pytest.approx(step)
    assert outs[0] == pytest.approx(outs[1], abs=1e-12)
    #: SURFACE texture_boundary / fold_step: no 1.5 boost, no agr dependence
    z_srf_a = np.zeros((2, C.READOUT_DIMS["SURFACE"]))
    z_srf_b = np.ones((2, C.READOUT_DIMS["SURFACE"])) * 100.0
    for z in (z_srf_a, z_srf_b):
        out = []
        CT._emit_surface(out, 0, 1, 0.3, 0.0, 0.1, z,
                         rough=np.array([0.0, 0.5]),
                         act=np.array([0.0, 0.0]),
                         near_th=np.array([0.0, 0.0]),
                         near_coh=np.array([1.0, 1.0]),
                         thr_rgh=0.25, thr_acd=0.25)
        assert out and out[0][3] == "texture_boundary"
        strength = 1.0 - math.exp(-0.5 / 0.25)
        assert out[0][0] == pytest.approx(math.exp(-0.3) * strength,
                                          rel=1e-9)
        assert out[0][0] < math.exp(-0.3)          # no arbitrary 1.5x boost


# ----------------------------------------- 5. mirror symmetry vs point reflection
def test_bilateral_symmetry_accepts_mirror_and_rejects_point_reflection():
    z = np.zeros((2, C.READOUT_DIMS["STRUCTURE"]))
    z[0] = [0.3, 1.0, 0.5, 0.8, 0.4]
    z[1] = [0.3, -1.0, -0.5, 0.8, 0.4]
    #: mirror about alpha = 0.3: theta_j = 2*alpha - theta_i
    alpha = 0.3
    th_i = 0.7
    th_j = (2.0 * alpha - th_i) % (2.0 * math.pi)
    out = []
    CT._emit_structure(out, 0, 1, 0.3, 0.0, 0.1,
                       rs=np.array([0.5, 0.5]),
                       thetas=np.array([th_i, th_j]),
                       z_str=z, kernel_mode="per_dim",
                       mirror_alpha=alpha)
    assert any(r[3] == "bilateral_symmetry" for r in out)
    #: point-reflection partner (theta + pi) about alpha = 0 is NOT a mirror
    out2 = []
    CT._emit_structure(out2, 0, 1, 0.3, 0.0, 0.1,
                       rs=np.array([0.5, 0.5]),
                       thetas=np.array([0.7, 0.7 + math.pi]),
                       z_str=z, kernel_mode="per_dim",
                       mirror_alpha=0.0)
    assert not any(r[3] == "bilateral_symmetry" for r in out2)


def test_estimated_mirror_axis_reflects_principal_orientation():
    #: elongated cloud along the y axis -> axis ~ pi/2
    pts = np.array([[50.0, 0.0], [50.0, 20.0], [50.0, 80.0],
                    [50.0, 100.0], [49.0, 50.0], [51.0, 50.0]])
    alpha = CT._estimate_mirror_axis(pts, (50.0, 50.0))
    assert abs(math.sin(alpha)) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------- 6. long-range STRUCTURE survival
def test_long_range_part_offset_survives_weight_floor_and_structure_bands():
    z = np.ones((2, C.READOUT_DIMS["STRUCTURE"])) * 0.5
    out = []
    #: gap_n = 6 -> dist = 0.75 extent (>= 50% of object extent)
    CT._emit_structure(out, 0, 1, 6.0, 0.0, 0.75,
                       rs=np.array([0.3, 0.6]),
                       thetas=np.array([0.0, 2.0]),
                       z_str=z, kernel_mode="per_dim")
    assert out and out[0][3] == "part_offset"
    assert out[0][0] >= CT.W_MIN
    #: band selection reserves far-band slots even when near edges are stronger
    def row(w, dist, j):
        return (w, 0, j, "part_offset", 0.0, dist, (("gap_n", dist / 0.125),))
    rows = [row(0.9 - 0.01 * k, 0.05 + 0.005 * k, k) for k in range(8)]
    rows.append(row(0.15, 0.80, 99))
    rows = sorted(rows, key=lambda t: (-t[0], t[2], t[3]))
    sel = CT._select_structure_rows(rows, 8)
    assert any(r[2] == 99 for r in sel)
    assert len(sel) == 8


# ------------------------------------------------ 6b. termination cue / audit
def test_termination_kind_is_in_disjoint_vocabulary_and_weight():
    assert "termination" in CT.KINDS_BY_CHANNEL["BOUNDARY"]
    assert "termination" in CT.KIND_FAMILY
    for ch, kinds in CT.KINDS_BY_CHANNEL.items():
        if ch != "BOUNDARY":
            assert "termination" not in kinds
    e = C.GeometryEdge(a="p0", b="p1", kind="termination", weight=0.9,
                       bearing=0.0, distance=0.1,
                       extra=(("gap_n", 0.0),))
    assert CT.geometry_only_weight(e) == pytest.approx(0.7)
    z = np.zeros((2, C.READOUT_DIMS["BOUNDARY"]))
    out = []
    CT._emit_boundary(out, 0, 1, 0.3, 0.0, 0.1, chord=0.0,
                      tang=np.array([0.0, 0.0]),
                      coh=np.array([0.0, 0.0]),
                      corner=np.array([0.0, 0.0]),
                      junc=np.array([0.0, 0.0]),
                      curv=np.array([0.0, 0.0]), z_bnd=z,
                      term=np.array([0.7, 0.0]))
    assert out and out[0][3] == "termination"


def test_v22_slot_occupancy_audit_runs_on_synthetic_maps():
    import m70_audit_slots as AU
    pm = _synth_map()
    rep = AU.slot_report([pm])
    assert rep["n_places"] == 1 and rep["n_views"] == 1
    for ch in CHANNELS:
        block = rep["channels"][ch]
        assert block["dim"] == C.READOUT_DIMS[ch]
        assert len(block["slots"]) == block["dim"]
    #: side-car populated flags are reported as occupied
    assert rep["channels"]["BOUNDARY"]["slots"][30]["occupancy"] == 1.0


def _synth_map():
    d = C.READOUT_DIMS
    place = _place()
    boundary = [0.0] * d["BOUNDARY"]
    boundary[30] = 0.5
    r = C.PlaceReadouts(place_id=place.place_id,
                        boundary=tuple(boundary),
                        colour=tuple(0.0 for _ in range(d["COLOUR"])),
                        surface=tuple(0.0 for _ in range(d["SURFACE"])),
                        structure=tuple(0.0 for _ in range(d["STRUCTURE"])))
    return C.PlaceMap(view_id="o/1:0", object_id="o/1",
                      centroid=(50.0, 50.0), extent=100.0,
                      support_radius=12.5, places=(place,), readouts=(r,))


def test_v22_batch1_dims_and_roundtrip():
    assert C.READOUT_DIMS == {"BOUNDARY": 31, "COLOUR": 57,
                              "SURFACE": 30, "STRUCTURE": 5}
    d = C.READOUT_DIMS
    r = C.PlaceReadouts(place_id="p",
                        boundary=tuple(0.1 for _ in range(d["BOUNDARY"])),
                        colour=tuple(0.1 for _ in range(d["COLOUR"])),
                        surface=tuple(0.1 for _ in range(d["SURFACE"])),
                        structure=tuple(0.1 for _ in range(d["STRUCTURE"])))
    assert C.PlaceReadouts.from_dict(r.to_dict()) == r
    import m70_fit_readouts as FR
    import m70_patch_contracts as PC
    assert FR.SCALE_FLOORS == C.READOUT_SCALE_FLOORS
    assert PC.SCALE_FLOORS == C.READOUT_SCALE_FLOORS
    assert FR.SCALE_FLOORS["BOUNDARY"][30] == 0.25
