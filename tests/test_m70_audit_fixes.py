"""Fast regression tests for M70 audit remediation contracts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import parameters as P
from matching.m70 import CHANNELS
from matching.m70 import bundle3d, calibration, digests
from matching.m70 import dorsal, query_weighting, variable_similarity as VS
from matching.m70.contracts import Place


def test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance(
        tmp_path, monkeypatch):
    path = tmp_path / "profile.json"
    base = {"schema": calibration.SCHEMA, "chance": 0.0, "curves": {}}
    path.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="stale M70"):
        calibration.load_profile(path)
    good = dict(base, provenance=digests.provenance(kind="code"))
    path.write_text(json.dumps(good))
    assert calibration.load_profile(path)[0] == {}
    stale = dict(good, provenance={**good["provenance"], "m70_code_digest": "old"})
    path.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="stale M70"):
        calibration.load_profile(path)
    tampered = dict(good, provenance={**good["provenance"], "settings_digest": "tampered"})
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="stale M70"):
        calibration.load_profile(path)


def test_depth_frame_roundtrip_and_mixed_frame_rejection():
    a = dorsal.Depth("pin", 2.0, 0.2, observable=True, reason="ok",
                     frame_view_id="object:view-a")
    b = dorsal.Depth.from_dict(json.loads(json.dumps(a.to_dict())))
    assert b == a and b.to_dict()["frame_view_id"] == "object:view-a"
    assert bundle3d.fuse_depths([a]).z_frame_view_id == "object:view-a"
    other = dorsal.Depth("pin", 3.0, 0.2, observable=True, reason="ok",
                         frame_view_id="object:view-b")
    with pytest.raises(ValueError, match="mixed_z_frames"):
        bundle3d.fuse_depths([a, other])
    missing = dorsal.Depth("pin", 3.0, 0.2, observable=True, reason="ok")
    with pytest.raises(ValueError, match="unknown_z_frame"):
        bundle3d.fuse_depths([missing])


def test_veto_weights_preserve_mean_and_all_veto_abstains():
    rows = {"o%d" % i: {ch: float(i * (j + 1))
                         for j, ch in enumerate(CHANNELS)}
            for i in range(12)}
    rel = {ch: 0.9 for ch in CHANNELS}
    rel[CHANNELS[0]] = 0.1
    got = query_weighting.query_weights(
        rows, rel, reliability_mode="veto_below_chance")
    assert not got.abstained
    values = np.array([got.weights[ch] for ch in CHANNELS])
    assert values[0] == pytest.approx(0.25)
    assert abs(float(values.mean()) - 1.0) < 1e-9
    all_veto = query_weighting.query_weights(
        rows, {ch: 0.2 for ch in CHANNELS},
        reliability_mode="veto_below_chance")
    assert all_veto.abstained
    assert all_veto.reason == "all_channels_below_chance"
    assert abs(np.mean(list(all_veto.weights.values())) - 1.0) < 1e-9


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_modulation_rejects_nonfinite_confidence(value):
    params = VS.VariableSimilarity(
        weights={ch: (1.0,) * VS.READOUT_DIMS[ch] for ch in CHANNELS},
        tolerances={ch: (1.0,) * VS.READOUT_DIMS[ch] for ch in CHANNELS},
        edge_weights=(1.0,) * len(VS.EDGE_TERMS),
        edge_tolerances=(1.0,) * len(VS.EDGE_TERMS),
        channel_weights={ch: 1.0 for ch in CHANNELS},
        mode="structure_modulated", structure_gain=0.2)
    with pytest.raises(ValueError, match="finite"):
        VS.modulation_scale(value, params)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_reliability_rejects_nonfinite_auc(bad):
    aucs = {ch: 0.7 for ch in CHANNELS}
    aucs[CHANNELS[0]] = bad
    with pytest.raises(ValueError, match="finite"):
        VS.reliability_from_auc(aucs)


def test_reliability_requires_every_channel():
    with pytest.raises(ValueError, match="missing AUC channels"):
        VS.reliability_from_auc({ch: 0.7 for ch in CHANNELS[:-1]})


def _place():
    return Place("pin", "view", "object", "sample", (1., 2.), (1., 2.),
                 10., 0., 0., 0., 0., 1, 1)


def test_place_bool_and_observable_depth_contract():
    p = _place()
    assert Place.from_dict(json.loads(json.dumps(p.to_dict()))) == p
    bad_bool = dict(p.to_dict(), observable_z="false")
    with pytest.raises(ValueError, match="JSON boolean"):
        Place.from_dict(bad_bool)
    with pytest.raises(ValueError, match="sigma_z > 0"):
        Place.from_dict(dict(p.to_dict(), observable_z=True, z=1., sigma_z=0.))
    assert Place.from_dict(dict(p.to_dict(), observable_z=True, z=1.,
                                sigma_z=0.2)).observable_z is True


def _map_with_depth(z=0.0, sigma=0.0, observable=False):
    from matching.m70.contracts import PlaceMap, PlaceReadouts, READOUT_DIMS
    p = Place("pin", "view-A", "object", "sample", (1., 2.), (1., 2.),
              10., 0., 0., 0., 0., 1, 1, z=z, sigma_z=sigma,
              observable_z=observable)
    readouts = PlaceReadouts("pin", *(tuple([0.1] * READOUT_DIMS[ch])
                                       for ch in CHANNELS))
    return PlaceMap("view-A", "object", (1., 2.), 10., 2., (p,), (readouts,))


def test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts():
    from dataclasses import replace
    from matching.m70.attention_wiring import place_bundles
    pm = _map_with_depth()
    lifted, _ = dorsal._lift(pm, (dorsal.Depth(
        "pin", z=4., sigma_z=.5, observable=True, reason="ok",
        frame_view_id="view-A"),))
    rows = place_bundles(lifted, depths=None)
    assert rows[0].observable_z and rows[0].z == 4. and rows[0].sigma_z == .5
    with pytest.raises(ValueError, match="conflicting depth observability"):
        place_bundles(lifted, depths=[dorsal.Depth("pin", reason="missing",
                                                  frame_view_id="view-A")])
    mismatch = replace(lifted.places[0], z=5.)
    bad_map = replace(lifted, places=(mismatch,))
    with pytest.raises(ValueError, match="conflicting Place and Depth values"):
        place_bundles(bad_map, depths=[dorsal.Depth(
            "pin", z=4., sigma_z=.5, observable=True, reason="ok",
            frame_view_id="view-A")])


def test_dense_field_cache_invalidates_same_path_rewrite(tmp_path, monkeypatch):
    from matching.m70 import frontend
    from perception import local_difference
    from PIL import Image
    import os

    path = tmp_path / "same.bmp"
    Image.new("RGB", (8, 8), (1, 0, 0)).save(path)
    before = path.stat()
    calls = []
    monkeypatch.setattr(local_difference, "dense_field", lambda img, **kw: calls.append(img) or object())
    first = frontend.load_fields(str(path))
    assert frontend.load_fields(str(path)) is first
    Image.new("RGB", (8, 8), (2, 0, 0)).save(path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    second = frontend.load_fields(str(path))
    assert second is not first and int(second.image[0, 0, 0]) == 2
    assert len(calls) == 2


def test_refine_stable_ties_and_edge_denominators():
    from matching.m70 import correspondence as COR
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS, ChannelGeometry, GeometryEdge

    # Tied distances determinism in _refine
    n = 4
    places_a = tuple(Place(f"a{i}", "va", "obj", "sample", (float(i), 0.0),
                           (0.0, 0.0), 10.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                     for i in range(n))
    places_b = tuple(Place(f"b{i}", "vb", "obj", "sample", (0.0, 0.0),
                           (0.0, 0.0), 10.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                     for i in range(n))
    reads_a = tuple(PlaceReadouts(p.place_id, *(tuple([0.2] * READOUT_DIMS[ch]) for ch in CHANNELS))
                    for p in places_a)
    reads_b = tuple(PlaceReadouts(p.place_id, *(tuple([0.2] * READOUT_DIMS[ch]) for ch in CHANNELS))
                    for p in places_b)
    pma = PlaceMap("va", "obj", (0.0, 0.0), 10.0, 2.0, places_a, reads_a)
    pmb = PlaceMap("vb", "obj", (0.0, 0.0), 10.0, 2.0, places_b, reads_b)

    # Run refine twice and verify bit-identical pairs
    pairs1 = COR._refine(pma, pmb, np.eye(2), np.zeros(2), np.zeros(2),
                         np.zeros((n, 2)))
    pairs2 = COR._refine(pma, pmb, np.eye(2), np.zeros(2), np.zeros(2),
                         np.zeros((n, 2)))
    assert pairs1[0] == pairs2[0]
    assert np.array_equal(pairs1[1], pairs2[1])
    assert np.array_equal(pairs1[2], pairs2[2])

    # Verify edge denominators in _score
    edges_a = (
        GeometryEdge("a0", "a1", "radial", 1.0, 0.2, 0.1),
        GeometryEdge("a0", "a2", "radial", 1.0, 0.2, 0.1),
        GeometryEdge("a0", "a3", "radial", 1.0, 0.2, 0.1),
    )
    edges_b = (
        GeometryEdge("b0", "b1", "radial", 1.0, 0.2, 0.1),
    )
    geoms_a = {ch: ChannelGeometry(ch, "va", tuple(p.place_id for p in places_a), edges_a)
               for ch in CHANNELS}
    geoms_b = {ch: ChannelGeometry(ch, "vb", tuple(p.place_id for p in places_b), edges_b)
               for ch in CHANNELS}
    pairs = ((0, 0), (1, 1))  # a0->b0, a1->b1. a2 and a3 are not matched!
    za = {ch: np.asarray([r.channel(ch) for r in reads_a], dtype=float) for ch in CHANNELS}
    zb = {ch: np.asarray([r.channel(ch) for r in reads_b], dtype=float) for ch in CHANNELS}
    sc = COR._score(pairs, za, zb, pma, pmb, geoms_a, geoms_b)
    for ch in CHANNELS:
        assert sc["edge_asserted_total"][ch] == 3
        assert sc["edge_endpoint_matched"][ch] == 1
        assert sc["edge_evaluated"][ch] == 1


def test_batch3_boundary_upgrades():
    from matching.m70 import placemap as PM
    # 1. Fourier vs hist8
    gx = np.ones((20, 20), dtype=float)
    gy = np.zeros((20, 20), dtype=float)
    h8 = PM._oriented_energy_hist(gx, gy, 10.0, 10.0, 5.0, mode="hist8")
    four = PM._oriented_energy_hist(gx, gy, 10.0, 10.0, 5.0, mode="fourier")
    assert h8.shape == (8,) and four.shape == (8,)
    assert abs(float(h8.sum()) - 1.0) < 1e-6
    assert abs(four[0] - 1.0) < 1e-6  # horizontal edge has Fourier k=1 magnitude ~1.0

    # 2. Flag mode soft vs kernel
    class DummySigClass:
        class_ = "CORNER"
    class DummyGraph:
        sigs = {1: ("Corner", DummySigClass())}
    flags_k = PM._graph_flags(DummyGraph(), [1], flag_mode="kernel")
    flags_s = PM._graph_flags(DummyGraph(), [1], flag_mode="soft")
    assert flags_k["corner"] == pytest.approx(1.0 - math.exp(-1.0))
    assert flags_s["corner"] == pytest.approx(1.0 - math.exp(-0.25))

    # 3. Separate border-own
    class DummyBOSig:
        class_ = "BORDER_OWNERSHIP"
        quantized = (0, 0, 0, 0)
    class DummyBOGraph:
        sigs = {1: ("bo", DummyBOSig())}
    bo_def = PM._graph_flags(DummyBOGraph(), [1], separate_border_own=False)
    bo_sep = PM._graph_flags(DummyBOGraph(), [1], separate_border_own=True)
    assert bo_def["border_own"] < 0.0  # raw signed value
    assert bo_sep["border_own"] > 0.0  # mapped into positive presence/sign spectrum


def test_batch3_retrieval_and_pooling():
    from matching.m70 import retrieval as RT
    vals = [1.0, 2.0, 3.0]
    assert RT.soft_pool(vals, mode="max") == 3.0
    assert RT.soft_pool(vals, mode="sum_llr") == 6.0
    assert RT.soft_pool(vals, mode="soft_pool") < RT.soft_pool(vals, mode="lse_tau")
    assert RT.soft_pool(vals, mode="soft_pool") == RT.soft_pool(vals)  # default parity


def test_batch3_continuity_and_correspondence_hooks():
    from matching.m70 import correspondence as COR, variable_similarity as VS
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS, ChannelGeometry, GeometryEdge

    n = 6
    places_a = tuple(Place(f"a{i}", "va", "obj", "sample", (float(i % 3 * 10), float(i // 3 * 10)),
                           (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                     for i in range(n))
    places_b = tuple(Place(f"b{i}", "vb", "obj", "sample", (float(i % 3 * 10), float(i // 3 * 10)),
                           (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                     for i in range(n))
    reads_a = tuple(PlaceReadouts(p.place_id, *(tuple([0.3] * READOUT_DIMS[ch]) for ch in CHANNELS))
                    for p in places_a)
    reads_b = tuple(PlaceReadouts(p.place_id, *(tuple([0.3] * READOUT_DIMS[ch]) for ch in CHANNELS))
                    for p in places_b)
    pma = PlaceMap("va", "obj", (0.0, 0.0), 30.0, 5.0, places_a, reads_a)
    pmb = PlaceMap("vb", "obj", (0.0, 0.0), 30.0, 5.0, places_b, reads_b)

    # 1. Hungarian assignment
    match_h = COR.match_pair(pma, pmb, assign_mode="hungarian", c_out=1.0)
    assert len(match_h["alignment"].pairs) > 0

    # 2. Relational holdout
    match_std = COR.match_pair(pma, pmb, rel_holdout=False)
    match_hold = COR.match_pair(pma, pmb, rel_holdout=True)
    assert "relational" in match_std["scores"]
    assert "relational" in match_hold["scores"]

    # 3. Channel fuse mode linear vs tukey
    scs = dict(zip(CHANNELS, [0.1, 0.7, 0.8, 0.9]))
    rels = {ch: 1.0 for ch in CHANNELS}
    f_tukey = VS.robust_fuse_channels(scs, rels, channel_fuse_mode="tukey")
    f_linear = VS.robust_fuse_channels(scs, rels, channel_fuse_mode="linear")
    assert f_tukey > f_linear  # Tukey downweights the outlier channel


def test_batch3_continuity_knn_and_missing_edges(tmp_path, monkeypatch):
    from matching.m70 import continuity as CONT, correspondence as COR
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS, ChannelGeometry, GeometryEdge
    from perception import local_difference

    dummy_file = tmp_path / "dummy.png"
    dummy_file.write_bytes(b"dummy")

    # 1. edge_graph_mode knn vs all_pairs
    n = 10
    places = tuple(Place(f"p{i}", "v", "obj", "sample", (float(i * 2), float(i % 2 * 3)),
                         (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                   for i in range(n))
    reads = tuple(PlaceReadouts(p.place_id, *(tuple([0.2] * READOUT_DIMS[ch]) for ch in CHANNELS))
                  for p in places)
    pm = PlaceMap("v", "obj", (10.0, 5.0), 30.0, 5.0, places, reads)

    # Supply synthetic fields; channel geometry needs no graph.
    import types
    fake_img = np.zeros((30, 30, 3), dtype=np.uint8)
    from matching.m70 import frontend
    fields = frontend.ViewFields(fake_img, types.SimpleNamespace(nodes=(), maps={}))
    monkeypatch.setattr(frontend, "load_fields", lambda path: fields)

    geoms_all = CONT.build_channel_geometries(pm, str(dummy_file), edge_graph_mode="all_pairs")
    geoms_knn = CONT.build_channel_geometries(pm, str(dummy_file), edge_graph_mode="knn")
    assert "BOUNDARY" in geoms_all and "BOUNDARY" in geoms_knn
    assert len(geoms_knn["BOUNDARY"].edges) <= len(geoms_all["BOUNDARY"].edges)

    # 2. count_missing_edges
    edges_a = (
        GeometryEdge("p0", "p1", "radial", 1.0, 0.2, 0.1),
        GeometryEdge("p0", "p2", "radial", 1.0, 0.2, 0.1),
    )
    edges_b = (
        GeometryEdge("p0", "p1", "radial", 1.0, 0.2, 0.1),
    )
    geoms_a = {ch: ChannelGeometry(ch, "v", tuple(p.place_id for p in places[:3]), edges_a)
               for ch in CHANNELS}
    geoms_b = {ch: ChannelGeometry(ch, "v", tuple(p.place_id for p in places[:3]), edges_b)
               for ch in CHANNELS}
    pairs = ((0, 0), (1, 1), (2, 2))
    za = {ch: np.asarray([r.channel(ch) for r in reads[:3]], dtype=float) for ch in CHANNELS}
    zb = {ch: np.asarray([r.channel(ch) for r in reads[:3]], dtype=float) for ch in CHANNELS}
    pm_sub = PlaceMap("v", "obj", (10.0, 5.0), 30.0, 5.0, places[:3], reads[:3])
    sc_skip = COR._score(pairs, za, zb, pm_sub, pm_sub, geoms_a, geoms_b, count_missing_edges=False)
    sc_count = COR._score(pairs, za, zb, pm_sub, pm_sub, geoms_a, geoms_b, count_missing_edges=True)
    for ch in CHANNELS:
        assert sc_count["edge_n"][ch] >= sc_skip["edge_n"][ch]


def test_batch3_bag_channel_weights():
    from matching.m70 import retrieval as RT
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS

    p = Place("p0", "v", "obj", "sample", (0.0, 0.0), (0.0, 0.0), 10.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
    r = PlaceReadouts("p0", *(tuple([0.2] * READOUT_DIMS[ch]) for ch in CHANNELS))
    pm = PlaceMap("v", "obj", (0.0, 0.0), 10.0, 2.0, (p,), (r,))

    feats_full = RT.place_features(pm)
    feats_drop_struct = RT.place_features(pm, bag_channel_weights={"STRUCTURE": 0.0})
    assert feats_drop_struct.shape[1] < feats_full.shape[1]
    assert feats_drop_struct.shape[1] == feats_full.shape[1] - READOUT_DIMS["STRUCTURE"]


def test_item2_hungarian_c_out_validation_and_no_drop():
    from matching.m70 import correspondence as COR
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS

    n = 6
    places_a = tuple(Place(f"a{i}", "va", "obj", "sample", (float(i % 3 * 10), float(i // 3 * 10)),
                           (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                     for i in range(n))
    places_b = tuple(Place(f"b{i}", "vb", "obj", "sample", (float(i % 3 * 10), float(i // 3 * 10)),
                           (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                     for i in range(n))
    reads_a = tuple(PlaceReadouts(p.place_id, *(tuple([0.5] * READOUT_DIMS[ch]) for ch in CHANNELS))
                    for p in places_a)
    reads_b = tuple(PlaceReadouts(p.place_id, *(tuple([0.5] * READOUT_DIMS[ch]) for ch in CHANNELS))
                    for p in places_b)
    pma = PlaceMap("va", "obj", (10.0, 5.0), 30.0, 5.0, places_a, reads_a)
    pmb = PlaceMap("vb", "obj", (10.0, 5.0), 30.0, 5.0, places_b, reads_b)

    # c_out must be > 0
    with pytest.raises(ValueError, match="c_out must be finite and > 0"):
        COR.match_pair(pma, pmb, assign_mode="hungarian", c_out=0.0)
    with pytest.raises(ValueError, match="c_out must be finite and > 0"):
        COR.match_pair(pma, pmb, assign_mode="hungarian", c_out=-0.5)

    # With c_out=0.5, exact matches have cost <= 0.5, so all n pairs are matched
    m_half = COR.match_pair(pma, pmb, assign_mode="hungarian", c_out=0.5)
    assert len(m_half["alignment"].pairs) == n

    # Tolerates NaN entries in feature_mat gracefully without crashing or dropping valid matches
    pa_xy = np.asarray([p.anchor for p in pma.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pmb.places], dtype=np.float64)
    ca = np.median(pa_xy, axis=0)
    feat_mat_nan = np.ones((n, n), dtype=np.float64)
    feat_mat_nan[0, 0] = float("nan")
    pairs, _, _ = COR._refine(pma, pmb, np.eye(2), np.zeros(2), ca, pb_xy,
                              assign_mode="hungarian", c_out=0.5, feature_mat=feat_mat_nan)
    assert len(pairs) > 0


def test_item2_rel_holdout_guard():
    from matching.m70 import correspondence as COR
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS, ChannelGeometry

    # Test with fewer than 6 pairs -> rel must be 0.0
    places = tuple(Place(f"p{i}", "v", "obj", "sample", (float(i * 5), float(i * 2)),
                         (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                   for i in range(4))
    reads = tuple(PlaceReadouts(p.place_id, *(tuple([0.2] * READOUT_DIMS[ch]) for ch in CHANNELS))
                  for p in places)
    pm = PlaceMap("v", "obj", (10.0, 5.0), 30.0, 5.0, places, reads)
    geoms = {ch: ChannelGeometry(ch, "v", tuple(p.place_id for p in places), ())
             for ch in CHANNELS}
    za = zb = {ch: np.asarray([r.channel(ch) for r in reads], dtype=float) for ch in CHANNELS}
    pairs_4 = ((0, 0), (1, 1), (2, 2), (3, 3))
    sc = COR._score(pairs_4, za, zb, pm, pm, geoms, geoms, a_matrix=np.eye(2), rel_holdout=True)
    assert sc["relational"] == 0.0

    # Test with 6 collinear pairs (rank < 3) -> rel must be 0.0
    places_collinear = tuple(Place(f"p{i}", "v", "obj", "sample", (float(i * 5), float(i * 5)),
                                   (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                             for i in range(6))
    reads_6 = tuple(PlaceReadouts(p.place_id, *(tuple([0.2] * READOUT_DIMS[ch]) for ch in CHANNELS))
                    for p in places_collinear)
    pm_6 = PlaceMap("v", "obj", (10.0, 5.0), 30.0, 5.0, places_collinear, reads_6)
    geoms_6 = {ch: ChannelGeometry(ch, "v", tuple(p.place_id for p in places_collinear), ())
               for ch in CHANNELS}
    za_6 = zb_6 = {ch: np.asarray([r.channel(ch) for r in reads_6], dtype=float) for ch in CHANNELS}
    pairs_6 = tuple((i, i) for i in range(6))
    sc_collinear = COR._score(pairs_6, za_6, zb_6, pm_6, pm_6, geoms_6, geoms_6, a_matrix=np.eye(2), rel_holdout=True)
    assert sc_collinear["relational"] == 0.0

    # Test with mirror-flipped target (det(A_half) < 0) -> rel must be 0.0
    places_flip = tuple(Place(f"p{i}", "v", "obj", "sample", (float(i % 3 * 10), float(-(i // 3 * 10))),
                              (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                        for i in range(6))
    pm_flip = PlaceMap("v", "obj", (10.0, -5.0), 30.0, 5.0, places_flip, reads_6)
    sc_flip = COR._score(pairs_6, za_6, zb_6, pm_6, pm_flip, geoms_6, geoms_6, a_matrix=np.diag([1.0, -1.0]), rel_holdout=True)
    assert sc_flip["relational"] == 0.0


def test_item4_continuity_knn_duplicate_anchors_zero_self_loops(tmp_path, monkeypatch):
    from matching.m70 import continuity as CONT
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS
    from perception import local_difference
    import types

    dummy_file = tmp_path / "dummy.png"
    dummy_file.write_bytes(b"dummy")

    # Create 8 places with two pairs having exact duplicate anchors
    anchors = [(10.0, 10.0), (10.0, 10.0), (20.0, 10.0), (20.0, 10.0),
               (10.0, 20.0), (20.0, 20.0), (15.0, 15.0), (30.0, 30.0)]
    places = tuple(Place(f"p{i}", "v", "obj", "sample", anchors[i],
                         (10.0, 5.0), 30.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
                   for i in range(len(anchors)))
    reads = tuple(PlaceReadouts(p.place_id, *(tuple([0.2] * READOUT_DIMS[ch]) for ch in CHANNELS))
                  for p in places)
    pm = PlaceMap("v", "obj", (15.0, 15.0), 30.0, 5.0, places, reads)

    fake_img = np.zeros((40, 40, 3), dtype=np.uint8)
    from matching.m70 import frontend
    fields = frontend.ViewFields(fake_img, types.SimpleNamespace(nodes=(), maps={}))
    monkeypatch.setattr(frontend, "load_fields", lambda path: fields)

    geoms_knn = CONT.build_channel_geometries(pm, str(dummy_file), edge_graph_mode="knn")
    for ch, geom in geoms_knn.items():
        for edge in geom.edges:
            assert edge.a != edge.b, f"Found self-loop in channel {ch}: {edge}"


def test_item6_surface_lum_only_dark_background_guard(tmp_path, monkeypatch):
    from matching.m70 import placemap as PM
    from perception import local_difference
    import types

    fake_file = tmp_path / "dark_img.png"
    fake_file.write_bytes(b"dark")

    # Near pitch-black image (pixel value 1 / 255)
    fake_img = np.ones((40, 40, 3), dtype=np.uint8)
    fake_anchors = {i: (float(10 + (i % 10) * 2), float(10 + (i // 10) * 2))
                    for i in range(120)}
    fake_graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=fake_anchors),
        sigs={0: ("Corner", types.SimpleNamespace(class_="CORNER"))},
        node_positions={})
    fake_node = types.SimpleNamespace(x=15.0, y=15.0, activity=1.0, theta=0.2, coh=0.8,
                                      scale_index=0, chroma=(0.0, 0.0))
    fake_field = types.SimpleNamespace(nodes=(fake_node,), maps={})

    from matching.m70 import frontend
    view = frontend.ViewInput(frontend.ViewFields(fake_img, fake_field), fake_graph)
    monkeypatch.setattr(frontend, "load_view", lambda path: view)

    pm = PM.build_place_map(str(fake_file), view_id="v0", object_id="obj", target=3,
                            surface_lum_only=True)
    assert len(pm.places) >= 3
    # Verify all surface readouts remain finite and not exploding
    for r in pm.readouts:
        surf = r.channel("SURFACE")
        assert np.all(np.isfinite(surf))
        assert np.all(np.abs(surf) < 100.0)


def test_batch3_build_place_map_hooks(tmp_path, monkeypatch):
    from matching.m70 import placemap as PM
    from perception import local_difference
    import types

    fake_file = tmp_path / "img.png"
    fake_file.write_bytes(b"image")

    fake_img = np.ones((40, 40, 3), dtype=np.uint8) * 100
    fake_anchors = {i: (float(10 + (i % 10) * 2), float(10 + (i // 10) * 2))
                    for i in range(120)}
    fake_graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=fake_anchors),
        sigs={0: ("Corner", types.SimpleNamespace(class_="CORNER")),
              1: ("bo", types.SimpleNamespace(class_="BORDER_OWNERSHIP", quantized=(0, 0, 0, 0)))},
        node_positions={})
    fake_node = types.SimpleNamespace(x=15.0, y=15.0, activity=1.0, theta=0.2, coh=0.8,
                                      scale_index=0, chroma=(0.0, 0.0))
    fake_field = types.SimpleNamespace(nodes=(fake_node,), maps={})

    from matching.m70 import frontend
    view = frontend.ViewInput(frontend.ViewFields(fake_img, fake_field), fake_graph)
    monkeypatch.setattr(frontend, "load_view", lambda path: view)

    # Test build_place_map with all default-off Batch 3 hooks
    pm = PM.build_place_map(
        str(fake_file), view_id="v0", object_id="obj", target=3,
        boundary_orient_mode="fourier",
        boundary_flag_mode="soft",
        separate_border_own=True,
        colour_constancy="grey_world",
        surface_lum_only=True,
        frame_source="objectness",
        structure_mode="canonical_moments")

    assert len(pm.places) >= 3
    assert len(pm.readouts) == len(pm.places)

    # Test retinex constancy path
    pm_ret = PM.build_place_map(
        str(fake_file), view_id="v0", object_id="obj", target=3,
        colour_constancy="retinex")
    assert len(pm_ret.places) >= 3


# -------------------------------------------------- M70 audit batch: Items 1-12

def _audit_pm(vid, offs, dims, val=0.2, colour_meta=None):
    """Tiny PlaceMap (audit-test helper) with constant readouts."""
    from matching.m70.contracts import PlaceMap, PlaceReadouts, READOUT_DIMS_V2
    places, reads = [], []
    for k, (x, y) in enumerate(offs):
        pid = "%s:p%02d" % (vid, k)
        places.append(Place(pid, vid, "obj", "sample", (float(x), float(y)),
                            (0.0, 0.0), 10.0, 0.0, 0.0, 0.0, 0.0, 1, 1))
        chans = []
        for ch in CHANNELS:
            v = [val] * dims[ch]
            if ch == "COLOUR" and colour_meta is not None:
                v[6:8] = list(colour_meta)
            chans.append(tuple(v))
        reads.append(PlaceReadouts(pid, *chans))
    return PlaceMap(vid, "obj", (0.0, 0.0), 10.0, 2.0,
                    tuple(places), tuple(reads))


def test_place_channel_scores_and_discrimination_run():
    """Item 2: place_channel_scores used CT without importing it."""
    from matching.m70 import continuity as CTY
    from matching.m70.contracts import READOUT_DIMS
    offs = [(0, 0), (5, 0), (0, 5), (5, 5)]
    pma = _audit_pm("va", offs, READOUT_DIMS)
    pmb = _audit_pm("vb", offs, READOUT_DIMS)
    sc = CTY.place_channel_scores(pma, 0, pmb, 0)
    assert set(sc) == set(CHANNELS) | {"combined"}
    assert all(0.0 <= sc[ch] <= 1.0 for ch in CHANNELS)
    disc = CTY.cross_view_discrimination(pma, pmb)
    assert disc["n_sampled"] == 4 and "pass" in disc


def test_v2_colour_metadata_dims_excluded():
    """Item 1: v2 COLOUR conf/abstain dims [6:8] are metadata, not features."""
    from matching.m70 import correspondence as COR
    from matching.m70 import contracts as CT
    from matching.m70 import retrieval as RE
    rng = np.random.default_rng(0)
    za = {ch: rng.normal(size=(3, CT.READOUT_DIMS_V2[ch])) for ch in CHANNELS}
    zb = {ch: rng.normal(size=(3, CT.READOUT_DIMS_V2[ch])) for ch in CHANNELS}
    zb_meta = {ch: v.copy() for ch, v in zb.items()}
    zb_meta["COLOUR"][:, 6:8] += 5.0                      # metadata only
    a = COR._agreement_matrices(za, zb)
    b = COR._agreement_matrices(za, zb_meta)
    assert all(np.allclose(x, y) for x, y in zip(a, b))
    # retrieval chamfer (both kernels): COLOUR metadata cols are 17+6:17+8
    assert sum(CT.READOUT_DIMS_V2.values()) == 59
    q = rng.normal(size=(4, 59))
    c = rng.normal(size=(5, 59))
    c_meta = c.copy()
    c_meta[:, 23:25] += 7.0
    for mode in ("per_dim", "legacy"):
        assert RE.chamfer_distance(q, c, kernel_mode=mode) == \
            pytest.approx(RE.chamfer_distance(q, c_meta, kernel_mode=mode))


def test_v2_global_summary_zeroes_colour_metadata():
    """Item 1: global_summary mean/std blocks zero COLOUR dims 6:8.

    (conf/abstain still serve their DESIGNED roles -- pooling weights
    and the explicit conf_mean/abst_mean features -- but they carry no
    mean/std statistics in blocks 4/5.)"""
    from matching.m70 import contracts as CT
    from matching.m70 import retrieval as RE
    offs = [(0, 0), (3, 1), (1, 4)]
    pm = _audit_pm("va", offs, CT.READOUT_DIMS_V2, colour_meta=(0.9, 0.0))
    s = RE.global_summary(pm)
    # block layout: h1(100) h2(64) spread(5) | means(59) | stds(59) | texture
    means0 = 100 + 64 + 5
    col0 = means0 + CT.READOUT_DIMS_V2["BOUNDARY"]       # COLOUR offset
    assert s[col0 + 6] == 0.0 and s[col0 + 7] == 0.0     # mean entries
    stds0 = means0 + 59
    assert s[stds0 + 23] == 0.0 and s[stds0 + 24] == 0.0  # std entries
    # feature dims 0..5 of COLOUR DO carry statistics (nonzero mean here)
    assert s[col0 + 0] != 0.0


def test_estimate_orthographic_pose_tilted_planar_regression():
    """Item 3: subset-local SVD sign must not flip the refined pose."""
    from matching.m70 import verify3d as V3

    def _Rx(a):
        return np.array([[1.0, 0.0, 0.0],
                         [0.0, math.cos(a), -math.sin(a)],
                         [0.0, math.sin(a), math.cos(a)]])

    def _Rz(a):
        return np.array([[math.cos(a), -math.sin(a), 0.0],
                         [math.sin(a), math.cos(a), 0.0],
                         [0.0, 0.0, 1.0]])

    rng = np.random.default_rng(7)
    X = np.c_[rng.uniform(-50, 50, 24), rng.uniform(-40, 40, 24), np.zeros(24)]
    R_true = _Rz(0.4) @ _Rx(0.6)                        # tilted plane
    s_true = 1.7
    t_true = np.array([120.0, -80.0])
    Y = (s_true * (X @ R_true.T))[:, :2] + t_true
    pose = V3.estimate_orthographic_pose(X, Y, scale=s_true)
    R, t = np.asarray(pose.R, dtype=float), np.asarray(pose.t, dtype=float)
    resid = np.linalg.norm((pose.scale * (X @ R.T))[:, :2] + t - Y, axis=1)
    assert resid.max() < 1e-5
    pose2 = V3.estimate_orthographic_pose(X, Y, scale=s_true)
    assert np.allclose(np.asarray(pose2.R), R)
    assert np.allclose(np.asarray(pose2.t), t)


def test_structure_mirror_sector_reflection_mapping():
    """Item 4: sector bins are centred at s*45deg -> s -> (8-s)%8."""
    from matching.m70 import continuity as CTY
    perm = (-np.arange(8)) % 8
    assert [int(v) for v in perm[[1, 2, 3, 0, 4]]] == [7, 6, 5, 0, 4]
    # Behavioural: partner = (8-s)%8 mirror of centre -> bilateral fires
    # (under the old 7-s mapping sector 1 would mirror to sector 6, not 7).
    a = np.zeros(24)
    a[1] = 1.0                                          # ring 0, sector 1
    b = np.zeros(24)
    b[7] = 1.0                                          # ring 0, sector 7
    z = np.vstack([a, b])
    alpha = 0.7
    out = []
    CTY._emit_structure(out, 0, 1, 0.2, 0.0, 0.3,
                        np.array([0.5, 0.5]),
                        np.array([alpha + 0.3, alpha - 0.3]), z,
                        mirror_alpha=alpha)
    assert "bilateral_symmetry" in [e[3] for e in out]


def test_readouts_v2_for_fallback_without_precomputed():
    """Item 5: direct _readouts_v2_for call (no precompute) must not NameError."""
    from matching.m70 import placemap as PM
    from matching.m70.contracts import READOUT_DIMS_V2
    rng = np.random.default_rng(3)
    grey = rng.uniform(0.3, 0.7, (48, 48))
    rgb = rng.uniform(0.0, 1.0, (48, 48, 3))
    zero = np.zeros((48, 48))
    pl = Place("p0", "v", "o", "sample", (24.0, 24.0), (24.0, 24.0),
               40.0, 0.0, 0.0, 0.0, 0.0, 1, 1)
    r = PM._readouts_v2_for(place=pl, grey=grey, grad_mag=zero,
                            L=zero, A=zero, B=zero, support_r=6.0,
                            view_precomputed=None, v2_surface_maps=None,
                            rgb=rgb)
    assert r.dims == READOUT_DIMS_V2


def test_score_zero_agreement_edge_counts_evaluated():
    """Item 6b: all-zero-agreement candidate edges still count evaluated."""
    from matching.m70 import correspondence as COR
    from matching.m70.contracts import (ChannelGeometry, GeometryEdge,
                                        READOUT_DIMS)
    offs = [(0, 0), (5, 0), (0, 5), (5, 5)]
    pma = _audit_pm("va", offs, READOUT_DIMS)
    pmb = _audit_pm("vb", offs, READOUT_DIMS)
    # A asserts a0->a1 (matched); B's only b0->b1 edge is kind-incompatible,
    # so agreement is 0.0 for every candidate and best_parts stays None.
    edges_a = (GeometryEdge("va:p00", "va:p01", "radial", 1.0, 0.2, 0.1,
                            (("gap_n", 0.2),)),)
    edges_b = (GeometryEdge("vb:p00", "vb:p01", "colour_smooth", 1.0, 0.2, 0.1,
                            (("gap_n", 0.2),)),)
    geoms_a = {ch: ChannelGeometry(ch, "va",
                                   tuple(p.place_id for p in pma.places),
                                   edges_a) for ch in CHANNELS}
    geoms_b = {ch: ChannelGeometry(ch, "vb",
                                   tuple(p.place_id for p in pmb.places),
                                   edges_b) for ch in CHANNELS}
    za = {ch: np.asarray([r.channel(ch) for r in pma.readouts], dtype=float)
          for ch in CHANNELS}
    zb = {ch: np.asarray([r.channel(ch) for r in pmb.readouts], dtype=float)
          for ch in CHANNELS}
    sc = COR._score(((0, 0), (1, 1)), za, zb, pma, pmb, geoms_a, geoms_b)
    for ch in CHANNELS:
        assert sc["edge_evaluated"][ch] == 1


def test_extra_agreement_dtheta_wrap_and_signed_border_own():
    """Item 6c: d_theta wraps circularly; border_own_i/j are signed keys."""
    from matching.m70 import correspondence as COR
    wrapped = COR._extra_agreement((("d_theta", -math.pi + 0.1),),
                                   (("d_theta", math.pi - 0.1),))
    assert wrapped == pytest.approx(math.exp(-((0.2) / (math.pi / 4)) ** 2))
    assert COR._extra_agreement((("border_own_i", 0.8),),
                                (("border_own_i", -0.8),)) == 0.0
    assert COR._extra_agreement((("border_own_i", 0.8),),
                                (("border_own_i", 0.3),)) == 1.0
    # zero on either side is uninformative (neutral), like bend_sign
    assert COR._extra_agreement((("border_own_j", 0.8),),
                                (("border_own_j", 0.0),)) == 0.5


def test_extract_motifs_frame_aligned_bearings():
    """Item 7: reverse bearings re-expressed in the target place's frame."""
    from matching.m70 import motifs as MO
    from matching.m70.contracts import (ChannelGeometry, GeometryEdge,
                                        PlaceMap, PlaceReadouts, READOUT_DIMS)

    def _pl(pid, lm, frame):
        return Place(pid, "v", "o", lm, (0.0, 0.0), (0.0, 0.0), 10.0,
                     frame, 0.0, 0.0, 0.0, 1, 1)

    a = _pl("a", "corner", 0.0)
    b = _pl("b", "junction", math.pi / 2)
    c = _pl("c", "blob", 0.0)
    reads = tuple(PlaceReadouts(p.place_id,
                                *(tuple([0.2] * READOUT_DIMS[ch])
                                  for ch in CHANNELS)) for p in (a, b, c))
    pm = PlaceMap("v", "o", (0.0, 0.0), 10.0, 2.0, (a, b, c), reads)
    ids = ("a", "b", "c")
    # continuity stores bearing relative to the SOURCE frame:
    # a->b world +x (frame a = 0) -> stored 0.  b->c world +y (frame b = pi/2)
    # -> stored pi/2 - pi/2 = 0.
    e1 = GeometryEdge("a", "b", "contour_collinear", 1.0, 0.0, 1.0, ())
    e2 = GeometryEdge("b", "c", "contour_collinear", 1.0, 0.0, 1.0, ())
    dup = GeometryEdge("a", "b", "colour_smooth", 1.0, 0.0, 1.0, ())
    geoms = {"BOUNDARY": ChannelGeometry("BOUNDARY", "v", ids, (e1, e2)),
             "COLOUR": ChannelGeometry("COLOUR", "v", ids, (dup,))}
    motifs = MO.extract_motifs(pm, geoms)
    at_b = [m for m in motifs if m.center_id == "b"]
    # in b's frame: to-a = pi (world) - pi/2 = pi/2; to-c = 0 -> angle pi/2
    assert any(abs(m.angle - math.pi / 2) < 1e-9 for m in at_b)
    # same-neighbour pairs (dup a->b via COLOUR) never form a motif
    assert all(m.neighbor_landmarks != ("corner", "corner") for m in motifs)


def test_epipolar_band_width_scales_to_map_b_pixels():
    """Item 9: width_extent_frac half-width converts A px -> B px by scale."""
    I = np.eye(3)
    b1 = bundle3d.epipolar_search_band((10.0, 10.0), (0.0, 0.0), (0.0, 0.0),
                                       I, I, extent=100.0,
                                       width_extent_frac=0.1, scale=1.0)
    b2 = bundle3d.epipolar_search_band((10.0, 10.0), (0.0, 0.0), (0.0, 0.0),
                                       I, I, extent=100.0,
                                       width_extent_frac=0.1, scale=2.0)
    assert b1.band_half_width_px == pytest.approx(10.0)
    assert b2.band_half_width_px == pytest.approx(20.0)   # extent_b = 2*extent_a


def test_parallax_parallel_flow_admits_near_zero_negative_rho():
    """Item 10: parallel-flow inliers allow rho within noise of zero."""
    from matching.m70.contracts import PlaceMap, PlaceReadouts, READOUT_DIMS
    from matching.m70.dorsal import (Flow, GlobalMotion, MotionField,
                                     motion_parallax_order)
    from p6ext.ego import EgoRegime
    rng = np.random.default_rng(0)
    anchors = rng.uniform(10, 118, (30, 2))
    places, reads = [], []
    for k, (x, y) in enumerate(anchors):
        p = Place("p%02d" % k, "v", "o", "sample", (float(x), float(y)),
                  (64.0, 64.0), 80.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
        places.append(p)
        reads.append(PlaceReadouts(
            p.place_id, *(tuple([0.2] * READOUT_DIMS[ch]) for ch in CHANNELS)))
    pm = PlaceMap("v", "o", (64.0, 64.0), 80.0, 20.0,
                  tuple(places), tuple(reads))
    inv = np.where(np.arange(30) % 2, 0.08, 0.02)
    V = np.c_[100 * inv, np.zeros(30)]
    V[20:] = [-0.4, 0.0]     # near-zero counter-flow: rho=-0.4 >= -2.5*0.5
    field = MotionField(tuple(
        Flow(p.place_id, float(V[int(p.place_id[1:])][0]),
             float(V[int(p.place_id[1:])][1]), confidence=1.0)
        for p in pm.places))
    out = motion_parallax_order(pm, field, GlobalMotion((64.0, 64.0)),
                                EgoRegime.TRANSLATION_PARALLAX,
                                gyro_omega=(0, 0, 0))
    assert out.observable


def test_fit_evidence_drops_nonfinite_rows():
    """Item 12: non-finite evidence rows are filtered (aligned) up front."""
    ev_kw = dict(channel="COLOUR", relation="node")
    vals = [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1] * 2
    labs = [True] * 8 + [False] * 8
    oa = ["a%d" % i for i in range(16)]
    ob = ["b%d" % i for i in range(16)]
    full = calibration.fit_evidence(vals, labs, oa, ob, **ev_kw)
    dirty_vals = vals + [float("nan"), float("inf"), float("-inf")]
    dirty_labs = labs + [True, False, True]
    dirty = calibration.fit_evidence(
        dirty_vals, dirty_labs, oa + ["x"] * 3, ob + ["y"] * 3, **ev_kw)
    assert dirty.n_same == full.n_same and dirty.n_cross == full.n_cross
    for x in (0.05, 0.35, 0.55, 0.85, 0.95):
        assert dirty.score(x) == pytest.approx(full.score(x), abs=1e-12)
    # all-non-finite evidence -> exact neutral curve
    none_ev = calibration.fit_evidence([float("nan")] * 4, [True, False] * 2,
                                       ["a"] * 4, ["b"] * 4, **ev_kw)
    assert none_ev.score(0.5) == 0.0


def test_estimate_orthographic_pose_vertical_plane_regression():
    """Audit: canonical-sign reference is the PROJECTED plane normal.

    On a vertical plane x=0 the old reference (candidate third column
    R[:2, 2]) is zero (identity) or orthogonal to R[:2] @ n_ref
    (Rx tilt), so both twins canonicalised to +1.  Using the projected
    normal R_i[:2] @ n_ref separates the twins by construction."""
    from matching.m70 import verify3d as V3

    def _Rx(a):
        return np.array([[1.0, 0.0, 0.0],
                         [0.0, math.cos(a), -math.sin(a)],
                         [0.0, math.sin(a), math.cos(a)]])

    rng = np.random.default_rng(11)
    uv = rng.uniform(-45, 45, (24, 2))
    X = np.c_[np.zeros(24), uv]                     # vertical plane x = 0
    for R_true in (np.eye(3), _Rx(0.5)):
        s_true = 1.3
        t_true = np.array([40.0, 25.0])
        Y = (s_true * (X @ R_true.T))[:, :2] + t_true
        pose = V3.estimate_orthographic_pose(X, Y, scale=s_true)
        R, t = np.asarray(pose.R, dtype=float), np.asarray(pose.t, dtype=float)
        resid = np.linalg.norm((pose.scale * (X @ R.T))[:, :2] + t - Y,
                               axis=1)
        assert resid.max() < 1e-5
        pose2 = V3.estimate_orthographic_pose(X, Y, scale=s_true)
        assert np.allclose(np.asarray(pose2.R), R)
        assert np.allclose(np.asarray(pose2.t), t)


def test_score_v2_colour_query_weights_sliced_to_features():
    """Audit: full-width qfw is sliced to feature dims 0..5, not dropped.

    For v2 COLOUR a length-8 feature_weights vector must keep its
    per-dimension query weights on dims 0..5 (differing from the
    unweighted dim_agreement) while metadata dims 6:8 -- in za/zb and
    in qfw itself -- must not affect the score."""
    from types import SimpleNamespace

    from matching.m70 import correspondence as COR
    from matching.m70.contracts import READOUT_DIMS_V2

    offs = [(0, 0), (5, 0), (0, 5)]
    pma = _audit_pm("va", offs, READOUT_DIMS_V2, colour_meta=(0.0, 0.0))
    pmb = _audit_pm("vb", offs, READOUT_DIMS_V2, colour_meta=(0.0, 0.0))
    rng = np.random.default_rng(5)
    za = {ch: rng.normal(size=(3, READOUT_DIMS_V2[ch])) for ch in CHANNELS}
    zb = {ch: rng.normal(size=(3, READOUT_DIMS_V2[ch])) for ch in CHANNELS}
    qfw8 = np.array([8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 7.0])

    def _qs(fw):
        return SimpleNamespace(
            placement_weights={}, node_weights={},
            node_weights_by_channel={},
            feature_weights={ch: tuple(fw) if ch == "COLOUR" else ()
                             for ch in CHANNELS},
            edge_weights={}, channel_weights={})

    pairs = ((0, 0), (1, 1), (2, 2))
    weighted = COR._score(pairs, za, zb, pma, pmb, None, None,
                          query_self=_qs(qfw8))
    unweighted = COR._score(pairs, za, zb, pma, pmb, None, None)
    assert weighted["node"]["COLOUR"] != pytest.approx(
        unweighted["node"]["COLOUR"], abs=1e-9)
    za2 = {ch: v.copy() for ch, v in za.items()}
    za2["COLOUR"][:, 6:8] += 4.0
    zb2 = {ch: v.copy() for ch, v in zb.items()}
    zb2["COLOUR"][:, 6:8] -= 2.0
    qfw8b = qfw8.copy()
    qfw8b[6:8] = [999.0, 555.0]
    again = COR._score(pairs, za2, zb2, pma, pmb, None, None,
                       query_self=_qs(qfw8b))
    assert again["node"]["COLOUR"] == pytest.approx(
        weighted["node"]["COLOUR"], abs=1e-12)


def test_border_ownership_edge_emits_opposite_signs_only():
    # [Audit] positive border_own = figure/owner side (placemap
    # _place_figure_weight): an ownership edge joins places on
    # OPPOSITE sides of a border -- the convention dorsal's
    # bo_sign=+1 consumer assumes (oa >= thresh, ob <= -thresh).
    # Same-sign emission starved that consumer of every edge.
    from matching.m70 import continuity as CT

    def emit(bo):
        out = []
        CT._emit_boundary(out, 0, 1, 0.5, 0.0, 10.0, 0.0,
                          tang=np.zeros(2), coh=np.zeros(2),
                          corner=np.zeros(2), junc=np.zeros(2),
                          curv=np.zeros(2), z_bnd=np.zeros((2, 17)),
                          term=np.zeros(2), t_junc=np.zeros(2),
                          border_own=np.asarray(bo, float),
                          vertex_junc=np.zeros(2),
                          curv_gate_border=True, additive_first=True)
        return out

    opp = emit([0.8, -0.6])
    bo_edges = [r for r in opp if r[3] == "border_ownership"]
    assert bo_edges
    ex = dict(bo_edges[0][6])
    assert ex["border_own_i"] * ex["border_own_j"] < 0.0
    same = emit([0.8, 0.6])
    assert not [r for r in same if r[3] == "border_ownership"]


def test_aniso_params_rejects_bool_components():
    # [Audit] bool is an int subclass: float(True) == 1.0 passed
    # the finite/variance guards as a degenerate angle of 1.
    from matching.m70.correspondence import _aniso_params
    assert _aniso_params((True, 1.0, 1.0, 2)) is None
    assert _aniso_params((0.0, True, 1.0, 2)) is None
    assert _aniso_params((0.0, 1.0, False, 2)) is None
    assert _aniso_params((0.0, 1.0, 1.0, True)) is None
    assert _aniso_params((0.3, 1.0, 2.0, 2)) is not None
