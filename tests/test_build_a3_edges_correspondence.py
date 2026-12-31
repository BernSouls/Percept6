"""Build A3 synthetic checks: typed Gestalt edges + correspondence/conf."""
from __future__ import annotations

import inspect
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts.contracts import CHANNELS
import contracts.contracts as C
import channels_placemap.continuity as CT
import similarity_scoring.correspondence as COR
import fixed_features.frontend as frontend
import channels_placemap.placemap as PM
import similarity_scoring.variable_similarity as VS
from similarity_scoring.correspondence_refine import _refine
from similarity_scoring.correspondence_score import _alignment_reliability, _geometry_only_conf, _score
from channels_placemap.placemap_readouts import _graph_flags, _sig_family


def _boundary(**kw):
    n = C.READOUT_DIMS["BOUNDARY"]
    z = np.zeros((2, n))
    args = dict(out=[], i=0, j=1, gap_n=0.3, bearing=0.0, dist=0.1,
                chord=0.0, tang=np.array([0.0, 0.0]),
                coh=np.array([1.0, 1.0]), corner=np.zeros(2),
                junc=np.zeros(2), curv=np.zeros(2), z_bnd=z)
    args.update(kw)
    out = args.pop("out")
    CT._emit_boundary(out, **args)
    return out


def test_a3_parallel_lines_emit_parallel_not_cocircular():
    out = _boundary(chord=math.pi / 2,
                    tang=np.array([0.0, 0.0]),
                    curv=np.array([1.0, 2.0]))
    assert out and out[0][3] == "parallel_edge"
    assert all(r[3] != "contour_cocircular" for r in out)


def test_a3_arc_with_20deg_tangents_emits_cocircular():
    t = math.radians(20.0)
    out = _boundary(chord=0.0, tang=np.array([-t, t]),
                    curv=np.array([1.0, 2.0]))
    assert out and out[0][3] == "contour_cocircular"
    assert "chord_align" in dict(out[0][6])


def test_a3_collinear_corner_junction_and_graded_single_flag():
    out = _boundary(chord=0.0, tang=np.array([0.0, 0.0]), coh=np.array([0.9, 0.9]))
    assert out and out[0][3] == "contour_collinear"
    # graded soft single detection is 1-exp(-0.25) == 0.221 and passes gate
    soft1 = 1.0 - math.exp(-0.25)
    assert soft1 >= CT.FLAG_PRESENT_MIN
    out = _boundary(coh=np.zeros(2), corner=np.array([soft1, 0.0]))
    assert out and out[0][3] == "corner_turn"
    out = _boundary(coh=np.zeros(2), junc=np.array([0.9, 0.0]))
    assert out and out[0][3] == "junction_link"


def test_a3_t_junction_and_vertex_reach_place_flags_and_family():
    sig_t = ("T", types.SimpleNamespace(class_="JUNCTION"))
    sig_y = ("Y", types.SimpleNamespace(class_="JUNCTION"))
    assert _sig_family(sig_t) == "junction"
    assert _sig_family(sig_y) == "junction"
    g = types.SimpleNamespace(sigs={1: sig_t, 2: sig_y})
    flags = _graph_flags(g, [1, 2])
    assert flags["junction"] >= 1.0 - math.exp(-2.0)
    assert flags["t_junction"] > 0.0
    assert flags["vertex_junction"] > 0.0
    assert flags["t_junction"] >= CT.FLAG_PRESENT_MIN


def test_a3_amodal_link_surface_fold_border_ownership_symmetry():
    out = _boundary(coh=np.zeros(2), t_junc=np.array([0.9, 0.0]),
                    border_own=np.array([0.7, 0.0]), gap_n=0.5)
    assert out and any(r[3] == "amodal_link" for r in out), out
    out = _boundary(coh=np.zeros(2), border_own=np.array([0.8, -0.6]),
                    gap_n=0.5)
    assert out and out[0][3] == "border_ownership"
    # surface fold: activity step across a strong normal discontinuity
    z = np.zeros((2, C.READOUT_DIMS["SURFACE"]))
    sout = []
    CT._emit_surface(sout, 0, 1, 0.3, 0.0, 0.1, z,
                     rough=np.array([0.1, 0.1]),
                     act=np.array([0.1, 0.8]),
                     near_th=np.array([0.0, math.pi / 2.0]),
                     near_coh=np.array([0.8, 0.8]),
                     thr_rgh=0.25, thr_acd=0.25)
    assert sout and sout[0][3] == "surface_fold"
    # bilateral symmetry
    zs = np.zeros((2, C.READOUT_DIMS["STRUCTURE"]))
    zs[:] = 0.5
    st = []
    CT._emit_structure(st, 0, 1, 0.3, 0.0, 0.1,
                       rs=np.array([0.5, 0.5]),
                       thetas=np.array([0.5, -0.5]), z_str=zs,
                       mirror_alpha=0.0)
    assert st and st[0][3] == "bilateral_symmetry"


def test_a3_border_ownership_does_not_swallow_vertex_or_amodal_cues():
    out = _boundary(coh=np.zeros(2),
                    border_own=np.array([0.8, -0.7]),
                    corner=np.array([0.9, 0.0]),
                    junc=np.array([0.9, 0.0]),
                    t_junc=np.array([0.9, 0.0]),
                    gap_n=0.5)
    kinds = {r[3] for r in out}
    assert {"border_ownership", "amodal_link", "corner_turn",
            "junction_link"} <= kinds, kinds


def test_a3_termination_is_capped_and_part_offset_has_no_agr_gate():
    # termination present only: direct emitter still reports the node property
    out = _boundary(coh=np.zeros(2), term=np.array([0.9, 0.0]))
    assert out and out[0][3] == "termination"
    # distinct parts with low feature agreement still connect by part_offset
    z = np.zeros((2, C.READOUT_DIMS["STRUCTURE"]))
    z[0] = 0.0
    z[1] = 10.0                       # completely different readouts -> agr low
    out = []
    CT._emit_structure(out, 0, 1, 5.0, 0.0, 0.4,
                       rs=np.array([0.1, 0.8]),
                       thetas=np.array([0.0, 2.0]), z_str=z)
    assert out and out[0][3] == "part_offset"
    assert out[0][0] >= CT.W_MIN
    # capped in the built graph
    places = []
    reads = []
    for k in range(10):
        x, y = 10.0 + 15.0 * (k % 5), 10.0 + 15.0 * (k // 5)
        pid = "v:p%03d" % k
        places.append(C.Place(pid, "v", "o/1", "sample", (x, y),
                              (30.0, 30.0), 60.0, 0.0, 0.0, 0.0, 0.0, 3, 8))
        b = [0.0] * C.READOUT_DIMS["BOUNDARY"]
        b[30] = 0.9
        reads.append(C.PlaceReadouts(pid, tuple(b),
                                     tuple(0.0 for _ in range(C.READOUT_DIMS["COLOUR"])),
                                     tuple(0.0 for _ in range(C.READOUT_DIMS["SURFACE"])),
                                     tuple(0.0 for _ in range(C.READOUT_DIMS["STRUCTURE"]))))
    pm = C.PlaceMap("v", "o/1", (30.0, 30.0), 60.0, 8.0,
                    tuple(places), tuple(reads))
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    vf = frontend.ViewFields(
        img, types.SimpleNamespace(nodes=(), maps={}))
    geoms = CT.build_channel_geometries(pm, "unused", edge_graph_mode="all_pairs",
                                        view_fields=vf)
    bedges = geoms["BOUNDARY"].edges
    term = [e for e in bedges if e.kind == "termination"]
    assert len(term) <= max(1, int(0.15 * len(bedges)))
    per_src = {}
    for e in term:
        per_src[e.a] = per_src.get(e.a, 0) + 1
    assert all(v <= 1 for v in per_src.values())


def test_a3_sparse_long_range_edges_and_decoupled_geom_photo_fields():
    places, reads = [], []
    # dense local cluster + one far feature-similar Place
    for k in range(16):
        x, y = 5.0 + 3.0 * (k % 4), 5.0 + 3.0 * (k // 4)
        pid = "v:p%03d" % k
        places.append(C.Place(pid, "v", "o/1", "sample", (x, y),
                              (50.0, 50.0), 100.0, 0.0, 0.0, 0.0, 0.0, 3, 8))
        reads.append(C.PlaceReadouts(
            pid, *(tuple(0.0 for _ in range(C.READOUT_DIMS[ch]))
                   for ch in CHANNELS)))
    pid = "v:p999"
    places.append(C.Place(pid, "v", "o/1", "sample", (85.0, 85.0),
                          (50.0, 50.0), 100.0, 0.0, 0.0, 0.0, 0.0, 3, 8))
    reads.append(C.PlaceReadouts(
        pid, *(tuple(0.0 for _ in range(C.READOUT_DIMS[ch]))
               for ch in CHANNELS)))
    pm = C.PlaceMap("v", "o/1", (50.0, 50.0), 100.0, 60.0,
                    tuple(places), tuple(reads))
    #: [Commit F25] textured checker carrier (flat carriers are
    #: MAD-flat: both-flat pairs emit nothing, starving this test).
    _yy, _xx = np.mgrid[0:128, 0:128]
    img = np.repeat((((( _xx // 8 + _yy // 8) % 2) * 130 + 60)
                     .astype(np.uint8))[:, :, None], 3, axis=2)
    vf = frontend.ViewFields(img, types.SimpleNamespace(nodes=(), maps={}))
    geoms = CT.build_channel_geometries(pm, "unused", view_fields=vf)
    assert CT.build_channel_geometries.__defaults__ is None
    # default is hybrid (local + sparse feature-similar long range)
    sig = inspect.signature(CT.build_channel_geometries)
    assert sig.parameters["edge_graph_mode"].default == "hybrid"
    all_edges = [e for g in geoms.values() for e in g.edges]
    assert all_edges
    assert any(e.distance > 0.5 for e in all_edges)
    for e in all_edges:
        ex = dict(e.extra)
        assert "geom_continuity" in ex and "photo_continuity" in ex
        assert 0.0 <= ex["geom_continuity"] <= 1.0
        assert 0.0 <= ex["photo_continuity"] <= 1.0


def test_a3_structure_survives_90_degree_rotation():
    z = np.zeros((2, C.READOUT_DIMS["STRUCTURE"]))
    z[:] = 0.5
    a = []
    CT._emit_structure(a, 0, 1, 0.3, 0.0, 0.1,
                       rs=np.array([0.5, 0.5]),
                       thetas=np.array([0.5, -0.5]), z_str=z,
                       mirror_alpha=0.0)
    shift = math.pi / 2.0
    b = []
    CT._emit_structure(b, 0, 1, 0.3, shift, 0.1,
                       rs=np.array([0.5, 0.5]),
                       thetas=np.array([0.5 + shift, -0.5 + shift]),
                       z_str=z,
                       mirror_alpha=0.0 + shift)
    assert a and b and a[0][3] == b[0][3]
    assert a[0][0] == pytest.approx(b[0][0], abs=1e-12)


# ------------------------------------------------ correspondence / confidence
def _full_reads(pid, value=0.5):
    return C.PlaceReadouts(
        pid, *(tuple([value] * C.READOUT_DIMS[ch]) for ch in CHANNELS))


def _map(view, coords, extent=80.0, support=20.0, unique=False):
    places, reads = [], []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, "o/1", "sample", (float(x), float(y)),
                              (20.0, 20.0), extent, 0.0, 0.0, 0.0, 0.0, 3, 8))
        if unique:
            rng = np.random.default_rng(1000 + k)
            reads.append(C.PlaceReadouts(
                pid, *(tuple(float(v) for v in
                             rng.normal(size=C.READOUT_DIMS[ch]))
                       for ch in CHANNELS)))
        else:
            reads.append(_full_reads(pid))
    return C.PlaceMap(view, "o/1", (20.0, 20.0), extent, support,
                      tuple(places), tuple(reads))


def test_a3_default_is_hungarian_dustbin_occlusion():
    sig = inspect.signature(COR.match_pair)
    assert sig.parameters["assign_mode"].default == "hungarian"
    assert sig.parameters["c_out"].default == 0.5
    coords = [(10 + 12 * (k % 3), 10 + 12 * (k // 3)) for k in range(6)]
    pma = _map("va", coords)
    pmb = _map("vb", list(coords) + [(500.0, 500.0), (520.0, 500.0)])
    res = COR.match_pair(pma, pmb)
    assert res["assign_mode"] == "hungarian"
    assert res["c_out"] == 0.5
    pairs = res["alignment"].pairs
    assert len(set(a for a, _ in pairs)) == len(pairs)
    assert len(set(b for _, b in pairs)) == len(pairs)
    matched_b = {b for _, b in pairs}
    assert "vb:p006" not in matched_b and "vb:p007" not in matched_b
    assert len(pairs) >= 3


def test_a3_r_geom_drops_on_noisy_alignment_and_conf_is_independent():
    coords = [(10 + 12 * (k % 3), 10 + 12 * (k // 3)) for k in range(6)]
    pma = _map("va", coords)
    pmb = _map("vb", coords)
    pairs = [(k, k) for k in range(6)]
    exact = _alignment_reliability(pairs, pma, pmb, np.eye(2),
                                       np.array([20.0, 20.0]),
                                       np.array([20.0, 20.0]))
    noisy = _alignment_reliability(pairs, pma, pmb, np.eye(2),
                                       np.array([35.0, 35.0]),
                                       np.array([20.0, 20.0]))
    assert 0.0 <= noisy < exact <= 1.0
    ids_a, ids_b = pma.place_ids, pmb.place_ids
    ga, gb = {}, {}
    for ch in CHANNELS:
        es_a = tuple(C.GeometryEdge(ids_a[k], ids_a[(k + 1) % 6],
                                    {"BOUNDARY": "contour_collinear",
                                     "COLOUR": "colour_smooth",
                                     "SURFACE": "texture_consistent",
                                     "STRUCTURE": "radial_layout"}[ch],
                                    0.9, 0.0, 0.2,
                                    (("gap_n", 0.2),))
                   for k in range(6))
        es_b = tuple(C.GeometryEdge(ids_b[k], ids_b[(k + 1) % 6],
                                    {"BOUNDARY": "contour_collinear",
                                     "COLOUR": "colour_smooth",
                                     "SURFACE": "texture_consistent",
                                     "STRUCTURE": "radial_layout"}[ch],
                                    0.9, 0.0, 0.2,
                                    (("gap_n", 0.2),))
                   for k in range(6))
        ga[ch] = C.ChannelGeometry(ch, "va", ids_a, es_a)
        gb[ch] = C.ChannelGeometry(ch, "vb", ids_b, es_b)
    za = {ch: np.zeros((6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb = {ch: np.zeros((6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    sc1 = _score(pairs, za, zb, pma, pmb, ga, gb,
                     a_matrix=np.eye(2))
    rng = np.random.default_rng(13)
    za2 = {ch: rng.normal(size=(6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb2 = {ch: rng.normal(size=(6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    sc2 = _score(pairs, za2, zb2, pma, pmb, ga, gb,
                     a_matrix=np.eye(2))
    assert sc1["conf"] == sc2["conf"]
    assert isinstance(sc1["conf"], float)
    assert "r_geom" in sc1


def test_a3_local_consistency_beats_single_global_affine_on_piecewise_depth():
    # two depth layers: left half x compressed x0.5, right half x expanded x1.5
    coords_a = [(float(x), float(y)) for y in (-10.0, 0.0, 10.0)
                for x in (-20.0, -15.0, -10.0, -5.0, 5.0, 10.0, 15.0, 20.0)]
    coords_b = [(x * (0.5 if x < 0 else 1.5), y) for x, y in coords_a]
    pma = _map("va", coords_a, extent=100.0, support=4.0, unique=True)
    pmb = _map("vb", coords_b, extent=100.0, support=4.0, unique=True)
    # start from identity; local residual field should recover more pairs
    pairs_l, A_l, t_l = _refine(
        pma, pmb, np.eye(2), np.zeros(2), np.array([0.0, 0.0]),
        np.asarray(coords_b), assign_mode="hungarian", c_out=0.5,
        local_consistency=True)
    pairs_g, _, _ = _refine(
        pma, pmb, np.eye(2), np.zeros(2), np.array([0.0, 0.0]),
        np.asarray(coords_b), assign_mode="hungarian", c_out=0.5,
        local_consistency=False)
    correct_l = sum(1 for i, j in pairs_l if i == j)
    correct_g = sum(1 for i, j in pairs_g if i == j)
    print("A3 local consistency pairs:", len(pairs_l), "correct", correct_l,
          "vs single global", len(pairs_g), "correct", correct_g)
    assert len(pairs_l) >= len(pairs_g)
    assert correct_l > correct_g


def _map_fw(view, coords, fws, extent=80.0, support=20.0):
    places = []
    for k, ((x, y), fw) in enumerate(zip(coords, fws)):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, "o/1", "sample",
                              (float(x), float(y)), (20.0, 20.0), extent,
                              0.0, 0.0, 0.0, 0.0, 3, 8, figure_weight=fw))
    reads = tuple(_full_reads(p.place_id) for p in places)
    return C.PlaceMap(view, "o/1", (20.0, 20.0), extent, support,
                      tuple(places), reads)


def test_a3_figure_weight_modulates_edges_and_pair_score():
    # edges: background-to-background weight shrinks, object edge stays
    places, reads = [], []
    for k, (x, y, fw) in enumerate(((10.0, 10.0, 1.0), (13.0, 10.0, 1.0),
                                    (10.0, 13.0, 0.05), (13.0, 13.0, 0.05))):
        pid = "v:p%03d" % k
        places.append(C.Place(pid, "v", "o/1", "sample", (x, y),
                              (10.0, 10.0), 40.0, 0.0, 0.0, 0.0, 0.0, 3, 8,
                              figure_weight=fw))
        b = [0.0] * C.READOUT_DIMS["BOUNDARY"]
        b[30] = 0.9                  # termination: ensures boundary edges exist
        reads.append(C.PlaceReadouts(
            pid, tuple(b),
            tuple(0.0 for _ in range(C.READOUT_DIMS["COLOUR"])),
            tuple(0.0 for _ in range(C.READOUT_DIMS["SURFACE"])),
            tuple(0.0 for _ in range(C.READOUT_DIMS["STRUCTURE"]))))
    pm = C.PlaceMap("v", "o/1", (10.0, 10.0), 40.0, 20.0,
                    tuple(places), tuple(reads))
    #: [Commit F25] textured checker carrier (see above).
    _yy, _xx = np.mgrid[0:64, 0:64]
    img = np.repeat((((( _xx // 8 + _yy // 8) % 2) * 130 + 60)
                     .astype(np.uint8))[:, :, None], 3, axis=2)
    vf = frontend.ViewFields(img, types.SimpleNamespace(nodes=(), maps={}))
    geoms = CT.build_channel_geometries(
        pm, "unused", view_fields=vf, edge_graph_mode="all_pairs")
    all_edges = [e for g in geoms.values() for e in g.edges]
    obj_edges = [e for e in all_edges
                 if {e.a, e.b} == {"v:p000", "v:p001"}]
    bg_edges = [e for e in all_edges
                if {e.a, e.b} == {"v:p002", "v:p003"}]
    assert obj_edges
    assert all(dict(e.extra).get("figure_weight") == pytest.approx(1.0)
               for e in obj_edges)
    # background pair edges are either dropped or scaled by min(fw)=0.05
    if bg_edges:
        assert all(dict(e.extra).get("figure_weight") == pytest.approx(0.05)
                   for e in bg_edges)

    # _score: one badly mismatched low-weight backdrop pair barely hurts
    coords = [(10.0 + 12.0 * (k % 3), 10.0 + 12.0 * (k // 3))
              for k in range(6)]
    pairs = [(k, k) for k in range(6)]
    rng = np.random.default_rng(20)
    za = {ch: rng.normal(size=(6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb = {ch: za[ch].copy() for ch in CHANNELS}
    bad_a = {ch: np.full((1, C.READOUT_DIMS[ch]), 50.0) for ch in CHANNELS}
    bad_b = {ch: np.full((1, C.READOUT_DIMS[ch]), -50.0) for ch in CHANNELS}
    za_bad = {ch: np.vstack([za[ch], bad_a[ch]]) for ch in CHANNELS}
    zb_bad = {ch: np.vstack([zb[ch], bad_b[ch]]) for ch in CHANNELS}
    pma = _map_fw("va", coords, [1.0] * 6)
    pmb = _map_fw("vb", coords, [1.0] * 6)
    good = _score(pairs, za, zb, pma, pmb, None, None)
    bad_pairs = pairs + [(6, 6)]
    pma_low = _map_fw("va", coords + [(50.0, 50.0)], [1.0] * 6 + [0.05])
    pmb_low = _map_fw("vb", coords + [(50.0, 50.0)], [1.0] * 6 + [0.05])
    pma_clut = _map_fw("va", coords + [(50.0, 50.0)], [1.0] * 7)
    pmb_clut = _map_fw("vb", coords + [(50.0, 50.0)], [1.0] * 7)
    low = _score(bad_pairs, za_bad, zb_bad, pma_low, pmb_low,
                     None, None)
    clut = _score(bad_pairs, za_bad, zb_bad, pma_clut, pmb_clut,
                      None, None)
    assert low["node"]["COLOUR"] > good["node"]["COLOUR"] - 0.05
    assert low["node"]["COLOUR"] > clut["node"]["COLOUR"] + 0.05


def _geom_fixture(pma, pmb, bearing=0.0):
    ids_a, ids_b = pma.place_ids, pmb.place_ids
    ga, gb = {}, {}
    for ch in CHANNELS:
        kind = {"BOUNDARY": "contour_collinear",
                "COLOUR": "colour_smooth",
                "SURFACE": "texture_consistent",
                "STRUCTURE": "radial_layout"}[ch]
        es_a = tuple(C.GeometryEdge(ids_a[k], ids_a[(k + 1) % 6], kind,
                                    0.9, bearing, 0.2, (("gap_n", 0.2),))
                     for k in range(6))
        es_b = tuple(C.GeometryEdge(ids_b[k], ids_b[(k + 1) % 6], kind,
                                    0.9, bearing, 0.2, (("gap_n", 0.2),))
                     for k in range(6))
        ga[ch] = C.ChannelGeometry(ch, pma.view_id, ids_a, es_a)
        gb[ch] = C.ChannelGeometry(ch, pmb.view_id, ids_b, es_b)
    return ga, gb


def test_a3_geometry_only_conf_is_rotation_tolerant_and_feature_independent():
    coords_a = [(-12.0, -9.0), (15.0, -4.0), (7.0, 12.0),
                (-8.0, 11.0), (3.0, 1.0), (-2.0, -5.0)]
    # exact 90-degree rotation of every anchor, no feature information
    coords_b = [(-y, x) for x, y in coords_a]
    pma = _map("va", coords_a)
    pmb = _map("vb", coords_b)
    ga, gb = _geom_fixture(pma, pmb, bearing=0.3)
    conf = _geometry_only_conf(pma, pmb, ga, gb)
    print("A3 rotated geometry-only conf:", round(conf, 4))
    assert conf > 0.8
    pairs = [(k, k) for k in range(6)]
    za = {ch: np.zeros((6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb = {ch: np.zeros((6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    sc1 = _score(pairs, za, zb, pma, pmb, ga, gb, a_matrix=R)
    rng = np.random.default_rng(31)
    za2 = {ch: rng.normal(size=(6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb2 = {ch: rng.normal(size=(6, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    sc2 = _score(pairs, za2, zb2, pma, pmb, ga, gb, a_matrix=R)
    assert sc1["conf"] > 0.8
    assert sc1["conf"] == pytest.approx(sc2["conf"])



def test_a3_fit_block_sign_contract():
    rng = np.random.default_rng(3)
    n = 40
    x = rng.normal(size=(n, 2))
    y = np.array([True] * (n // 2) + [False] * (n // 2))
    x[:n // 2, 0] += 3.0                # similarity feature: same higher
    w, _ = VS._fit_block(x, y, 0.0)
    assert w[0] > w[1]
    # distance feature: same LOWER; must be explicit, never silently inverted
    dist = -x
    wd, _ = VS._fit_block(dist, y, 0.0, higher_is_more_similar=False)
    assert wd[0] > wd[1]
    w_bad, _ = VS._fit_block(dist, y, 0.0)
    assert w_bad[0] < wd[0]
    with pytest.raises(TypeError):
        VS._fit_block(dist, y, 0.0, higher_is_more_similar="yes")
