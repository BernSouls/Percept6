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
