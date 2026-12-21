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
from work.tools import _m70_cache_manifest as cache_manifest


@pytest.fixture(autouse=True)
def _enabled():
    old = P.MATCH_M70_ENABLED
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


def test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance(
        tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "_cook_recipe", lambda: None)
    path = tmp_path / "profile.json"
    base = {"schema": calibration.SCHEMA, "chance": 0.0, "curves": {}}
    path.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="stale M70 payload"):
        calibration.load_profile(path)
    good = dict(base, provenance=digests.provenance(kind="code"))
    path.write_text(json.dumps(good))
    assert calibration.load_profile(path)[0] == {}
    stale = dict(good, provenance={**good["provenance"], "m70_code_digest": "old"})
    path.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="stale M70 payload"):
        calibration.load_profile(path)
    tampered = dict(good, provenance={**good["provenance"], "flag_digest": "tampered"})
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="stale M70 payload"):
        calibration.load_profile(path)


def test_content_manifest_rejects_stale_cache(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text("{}")
    expected = cache_manifest.manifest(
        code_digest="code", profile_sha="profile", config={"x": 1},
        pair_set=[("a", "b")])
    cache_manifest.write_manifest(cache, expected)
    cache_manifest.verify_manifest(cache, expected)
    changed = cache_manifest.manifest(
        code_digest="code", profile_sha="profile", config={"x": 2},
        pair_set=[("a", "b")])
    with pytest.raises(ValueError, match="stale cache manifest"):
        cache_manifest.verify_manifest(cache, changed)
    cache_manifest.sidecar_path(cache).unlink()
    with pytest.raises(ValueError, match="manifest missing"):
        cache_manifest.verify_manifest(cache, expected)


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


def test_fusion_rejects_degenerate_oof_and_nonfinite_model():
    from matching.m70 import fusion
    rows = []
    for fold in (0, 1):
        for label in (False, True):
            values = {name: float(label) for name in fusion.FEATURE_NAMES}
            rows.append({"features": values, "label": label, "fold": fold})
    valid = fusion.fit_fusion_model(rows, l2_grid=(0.1,))
    assert fusion.validate_model(valid)
    with pytest.raises(ValueError, match="two effective folds"):
        fusion.fit_fusion_model([dict(r, fold=0) for r in rows], l2_grid=(0.1,))
    with pytest.raises(ValueError, match="coefficients must be finite"):
        fusion.validate_model(dict(valid, coef=[float("nan")] + valid["coef"][1:]))
    with pytest.raises(ValueError, match="oof_auc is missing"):
        fusion.validate_model(dict(valid, oof_auc=None))
    assert fusion.validate_model(dict(valid, oof_auc=None), allow_unvalidated=True)


def test_dense_field_cache_invalidates_same_path_rewrite(tmp_path, monkeypatch):
    from matching.m70 import placemap
    from perception import local_difference
    path = tmp_path / "same.png"
    path.write_bytes(b"one")
    placemap._FIELD_CACHE.clear()
    calls = []
    monkeypatch.setattr(local_difference, "dense_field", lambda img: calls.append(img) or img)
    assert placemap.dense_field_for(str(path), "first") == "first"
    assert placemap.dense_field_for(str(path), "ignored") == "first"
    path.write_bytes(b"rewritten-content")
    assert placemap.dense_field_for(str(path), "second") == "second"
    assert calls == ["first", "second"]


def test_run_suite_row_errors_are_invalid_unless_allowed(monkeypatch):
    from work.tools import m70_dev_eval as dev_eval
    monkeypatch.setattr(dev_eval, "eval_query",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected")))
    args = ("synthetic", [("object", "view")], [], [], {}, {})
    with pytest.raises(RuntimeError, match="1 row errors"):
        dev_eval.run_suite(*args)
    summary = dev_eval.run_suite(*args, allow_errors=True)
    assert summary["n"] == 1 and summary["effective_n"] == 0
    assert summary["error_count"] == 1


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


def test_batch3_nonnegative_fusion():
    from matching.m70 import fusion
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 4))
    # True coefs have a negative element
    y = (X @ [2.0, -3.0, 1.0, 0.5] > 0)
    m_std = fusion.fit_logistic(X, y, l2=0.1, nonnegative=False)
    m_nonneg = fusion.fit_logistic(X, y, l2=0.1, nonnegative=True)
    assert any(c < 0 for c in m_std["coef"])
    assert all(c >= 0 for c in m_nonneg["coef"])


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

    # Monkeypatch PF.cell and cell_extra so build_channel_geometries runs synthetically
    import types
    fake_img = np.zeros((30, 30, 3), dtype=np.uint8)
    fake_graph = types.SimpleNamespace(subgraph=types.SimpleNamespace(anchor_of_node={}),
                                       sigs={}, node_positions={})
    from matching import placement_frontend as PF
    monkeypatch.setattr(PF, "cell", lambda path: (fake_img, fake_graph, None))
    monkeypatch.setattr(PF, "cell_extra", lambda path: {})
    monkeypatch.setattr(local_difference, "dense_field", lambda img: types.SimpleNamespace(nodes=(), maps={}))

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


def test_batch3_llr_fit_flags():
    from work.tools import m70_llr_fit
    with pytest.raises(NotImplementedError):
        m70_llr_fit.parse_ablation(["--all-places"])

    cfg = m70_llr_fit.parse_ablation(["--nested-object-cv"])
    assert cfg.get("nested_object_cv") is True
    akey = m70_llr_fit.ablation_key(cfg)
    assert '"nested_object_cv": true' in akey


def test_item1_stats_manifest_cache_check(tmp_path, monkeypatch):
    from work.tools import m70_llr_fit, _m70_cache_manifest
    from matching.m70 import digests as MG

    fake_cache = tmp_path / "llr_fit_stats.json"
    cfg = m70_llr_fit.ABLATION_DEFAULTS
    skey = m70_llr_fit.stats_ablation_key(cfg)
    feature = "raw_node_topology"
    pairs = [("o1", "v1", "o1", "v2")]
    r_pairs = [("o2", "v1", "o3", "v2")]

    stats_manifest = _m70_cache_manifest.manifest(
        code_digest=MG.m70_code_digest(), profile_sha=None,
        config={"cfg": cfg, "skey": skey, "feature": feature},
        pair_set={"pairs": pairs, "r_pairs": r_pairs},
    )
    fake_cache.write_text(json.dumps({
        "pairs": [list(p) for p in pairs],
        "r_pairs": [list(p) for p in r_pairs],
        "stats_ablation": skey,
        "feature_source": feature,
        "node": {}, "edge": {}, "geom": {}, "bag": [],
        "coverage": [], "matched_count": [], "relational": [],
        "r_node": {}, "r_edge": {}, "r_geom": {}, "r_bag": [],
        "r_coverage": [], "r_matched_count": [], "r_relational": [],
    }))
    _m70_cache_manifest.write_manifest(fake_cache, stats_manifest)

    # Verify that verify_manifest executes cleanly against this manifest (no NameError)
    _m70_cache_manifest.verify_manifest(fake_cache, stats_manifest)


def test_item1_nested_object_cv_disjoint_folds():
    from work.tools import m70_llr_fit as FIT
    objs = FIT.fit_objects()
    same = FIT.same_pairs(objs)
    rng = np.random.default_rng(FIT.SEED)
    cross = FIT.cross_pairs(objs, rng)
    pairs = same + cross
    labs = [True] * len(same) + [False] * len(cross)

    splits = FIT.build_nested_object_folds(pairs, labs, n_folds=4)
    assert len(splits) == 4
    for tr_idx, va_idx in splits:
        # Zero leakage: train and val are disjoint indices
        assert len(set(tr_idx) & set(va_idx)) == 0
        # Zero object leakage: no object in val appears in train
        va_objs = set([pairs[i][0] for i in va_idx] + [pairs[i][2] for i in va_idx])
        tr_objs = set([pairs[i][0] for i in tr_idx] + [pairs[i][2] for i in tr_idx])
        assert len(va_objs & tr_objs) == 0
        # Both classes in every train and val fold
        assert any(labs[i] for i in tr_idx)
        assert any(not labs[i] for i in tr_idx)
        assert any(labs[i] for i in va_idx)
        assert any(not labs[i] for i in va_idx)

    # stats_ablation_key stability: nested_object_cv and all_places do not alter skey
    cfg_base = dict(FIT.ABLATION_DEFAULTS)
    skey_base = FIT.stats_ablation_key(cfg_base)
    cfg_nested = dict(cfg_base, nested_object_cv=True, all_places=True)
    assert FIT.stats_ablation_key(cfg_nested) == skey_base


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


def test_item3_nonnegative_logistic_kkt_optimality():
    from matching.m70 import fusion as FU
    # Generate data where unconstrained logistic regression assigns a negative coefficient to feature 1
    n = 200
    rng = np.random.default_rng(123)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    X = np.column_stack([x0, x1])
    y = (x0 - 2.0 * x1 > 0).astype(bool)

    # Unconstrained has negative coef for feature 1
    m_uncon = FU.fit_logistic(X, y, l2=0.01, nonnegative=False)
    assert m_uncon["coef"][1] < -0.5

    # Nonnegative solver
    m_nn = FU.fit_logistic(X, y, l2=0.01, nonnegative=True)
    assert m_nn["converged"] is True
    assert m_nn["coef"][1] == 0.0
    assert m_nn["coef"][0] > 0.0

    # Check KKT conditions directly on the unstandardized/standardized objective
    mean = np.asarray(m_nn["train_mean"])
    std = np.asarray(m_nn["train_std"])
    Xs = (X - mean) / std
    Xa = np.hstack([Xs, np.ones((n, 1))])
    w_std = np.array([m_nn["coef"][0] * std[0], m_nn["coef"][1] * std[1],
                      m_nn["intercept"] + np.dot(m_nn["coef"], mean)])
    p = 1.0 / (1.0 + np.exp(-Xa @ w_std))
    grad = (Xa.T @ (p - y.astype(float))) / float(n)
    grad[:2] += 0.01 * w_std[:2]

    # Active constraint (w[1] == 0): grad[1] >= 0
    assert grad[1] >= -1e-4
    # Inactive constraint (w[0] > 0): grad[0] == 0
    assert abs(grad[0]) < 1e-3
    # Intercept unconstrained: grad[2] == 0
    assert abs(grad[2]) < 1e-3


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
    fake_graph = types.SimpleNamespace(subgraph=types.SimpleNamespace(anchor_of_node={}),
                                       sigs={}, node_positions={})
    from matching import placement_frontend as PF
    monkeypatch.setattr(PF, "cell", lambda path: (fake_img, fake_graph, None))
    monkeypatch.setattr(PF, "cell_extra", lambda path: {})
    monkeypatch.setattr(local_difference, "dense_field", lambda img: types.SimpleNamespace(nodes=(), maps={}))

    geoms_knn = CONT.build_channel_geometries(pm, str(dummy_file), edge_graph_mode="knn")
    for ch, geom in geoms_knn.items():
        for edge in geom.edges:
            assert edge.a != edge.b, f"Found self-loop in channel {ch}: {edge}"


def test_item5_qw_weight_sets_manifest_profile_sha(tmp_path, monkeypatch):
    from work.tools import m70_pack1_wiring_eval as WE
    from matching.m70 import CHANNELS

    # Monkeypatch the slow/corpus steps to run real qw_weight_sets logic:
    monkeypatch.setattr(WE, "fit32_stats", lambda **kwargs: None)
    monkeypatch.setattr(WE.DA, "load_fit32", lambda: ({"pairs": [("apple/1", "000-000", "apple/1", "045-000")]}, {}))
    monkeypatch.setattr(WE.DA, "_pair_channel_evidence", lambda stats, curves, i: {ch: 0.5 for ch in CHANNELS})
    monkeypatch.setattr(WE.CAL, "load_profile", lambda path: ({}, {}))

    out = WE.qw_weight_sets(workers=1, force=True)
    assert "sets" in out
    cache_path = WE.CACHE / "pack1_qw_weights.json"
    assert cache_path.exists()

    # Mutating AUDIT_JSON invalidates cache
    fake_audit = tmp_path / "mutated_audit.json"
    fake_audit.write_text('{"mutated": true}')
    monkeypatch.setattr(WE, "AUDIT_JSON", fake_audit)
    with pytest.raises(ValueError, match="stale cache manifest"):
        WE.qw_weight_sets(workers=1, force=False)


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

    from matching import placement_frontend as PF
    monkeypatch.setattr(PF, "cell", lambda path: (fake_img, fake_graph, None))
    monkeypatch.setattr(PF, "cell_extra", lambda path: {"field": fake_field})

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

    from matching import placement_frontend as PF
    monkeypatch.setattr(PF, "cell", lambda path: (fake_img, fake_graph, None))
    monkeypatch.setattr(PF, "cell_extra", lambda path: {"field": fake_field})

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
