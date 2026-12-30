"""Build B1 synthetic checks: fitted variable similarity + structure modulation.

All fit data below is synthetic and object-separated; no pipeline masks are
used.  Tests state the explicit higher-is-more-similar sign contract and the
leakage invariant: confidence and r_geom must not change when node readouts
are scrambled.
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as C                    # noqa: E402
from matching.m70 import continuity as CT                            # noqa: E402
from matching.m70 import correspondence as COR                       # noqa: E402
from matching.m70 import frontend                                    # noqa: E402
from matching.m70 import variable_similarity as VS                   # noqa: E402
from matching.m70.correspondence_score import _score


def _fit_features():
    rng = np.random.default_rng(41)
    n = 48
    X = rng.normal(size=(n, len(VS.FEATURE_LAYOUT)))
    y = np.array([k % 2 == 0 for k in range(n)], dtype=bool)
    objects = ["fit/obj%02d" % (k % 12) for k in range(n)]
    # first BOUNDARY feature is genuinely higher for same-label pairs
    X[y, 0] += 2.5
    X[~y, 0] -= 2.5
    return X, y, objects


def test_b1_fit_feature_and_edge_kind_sign_and_bounds():
    X, y, objs = _fit_features()
    p = VS.fit_variable_similarity(X, y, objs)
    w = p.weights["BOUNDARY"]
    t = p.tolerances["BOUNDARY"]
    assert w[0] > w[1]
    assert t[0] <= t[1]
    assert all(VS.WEIGHT_MIN <= v <= VS.WEIGHT_MAX for v in w)
    assert all(VS.TOL_MIN <= v <= VS.TOL_MAX for v in t)
    # Distance-matrix sign must be explicit; the wrong sign inverts weights.
    wd, _ = VS._fit_block(-X[:, :C.READOUT_DIMS["BOUNDARY"]], y, VS.SHRINK,
                          higher_is_more_similar=False)
    wbad, _ = VS._fit_block(-X[:, :C.READOUT_DIMS["BOUNDARY"]], y,
                            VS.SHRINK)
    assert wd[0] > wd[1]
    assert wbad[0] < wd[0]
    with pytest.raises(TypeError):
        VS._fit_block(X, y, VS.SHRINK, higher_is_more_similar="yes")

    # per-edge-kind fit: junction_link predicts same-label, corner_turn noise
    kinds = ("junction_link", "corner_turn", "contour_collinear")
    K = np.full((len(y), len(kinds)), 0.5, dtype=np.float64)
    rng = np.random.default_rng(7)
    K[:, 0] = np.where(y, 0.9, 0.1) + rng.normal(0, 0.02, len(y))
    K[:, 1] = rng.uniform(0, 1, len(y))
    kw, kt = VS.fit_edge_kind_parameters(K, kinds, y, objs)
    assert kw["junction_link"] > kw["corner_turn"]
    assert kt["junction_link"] < kt["corner_turn"]
    assert all(VS.WEIGHT_MIN <= v <= VS.WEIGHT_MAX for v in kw.values())
    assert all(VS.TOL_MIN <= v <= VS.TOL_MAX for v in kt.values())
    # low support and single-class fit stay uniform
    ones_w = {k: 1.0 for k in kinds}
    ones_t = {k: 1.0 for k in kinds}
    assert VS.fit_edge_kind_parameters(K, kinds, np.zeros(len(y), bool),
                                       objs) == (ones_w, ones_t)
    assert VS.fit_edge_kind_parameters(K, kinds, y, ["one"] * len(y)) == (
        ones_w, ones_t)

    # combined fitted profile + serialization round trip
    E = np.full((len(y), len(CHANNELS), len(VS.EDGE_TERMS)), 0.5)
    E[:, 0, 0] = np.where(y, 0.9, 0.2)
    prof = VS.fit_m70_similarity(X, y, objs, edge_matrix=E,
                                 edge_kind_matrix=K, edge_kinds=kinds,
                                 structure_gain=0.3)
    assert prof.mode == VS.ACTIVE_VSIM_MODE
    assert prof.edge_kind_weights["junction_link"] > 1.0
    rt = VS.VariableSimilarity.from_dict(prof.as_dict())
    assert rt.as_dict() == prof.as_dict()
    assert VS.active_params().mode == VS.ACTIVE_VSIM_MODE
    assert VS.default_params().mode == "fixed"


def test_b1_structure_modulation_both_directions_and_support_shrink():
    base = VS.default_params()
    p = VS.VariableSimilarity(
        weights=base.weights, tolerances=base.tolerances,
        edge_weights=base.edge_weights, edge_tolerances=base.edge_tolerances,
        channel_weights=base.channel_weights, mode="structure_modulated",
        structure_gain=0.5, min_scale=0.8, max_scale=1.2,
        modulation_support_k=8.0)
    xa = [0.0] * C.READOUT_DIMS["COLOUR"]
    xb = [0.5] * len(xa)
    high = VS.channel_similarity(xa, xb, p, "COLOUR",
                                 confidence=1.0, support=1e6)
    neutral = VS.channel_similarity(xa, xb, p, "COLOUR",
                                    confidence=0.5, support=1e6)
    low = VS.channel_similarity(xa, xb, p, "COLOUR",
                                confidence=0.0, support=1e6)
    # high structural agreement tightens tolerance -> lower mismatch agreement
    # low structural agreement widens tolerance -> higher mismatch agreement
    assert high < neutral < low
    # low support shrinks the modulation smoothly toward exact neutral 1.0
    assert VS.modulation_scale(1.0, p, support=0.0) == pytest.approx(1.0)
    assert VS.modulation_scale(1.0, p, support=1.0) < VS.modulation_scale(
        1.0, p, support=100.0)
    assert VS.channel_similarity(xa, xb, p, "COLOUR", confidence=1.0,
                                 support=0.0) == pytest.approx(neutral)
    # each feature group/channel shares one tolerance and MSE entry point
    mse = [0.25] * len(xa)
    assert VS.similarity_from_mse(mse, p, "COLOUR", confidence=1.0,
                                  support=1e6) == pytest.approx(high)
    # fitted edge kind tolerance/weight actually affects edge_similarity
    q = VS.VariableSimilarity(
        weights=base.weights, tolerances=base.tolerances,
        edge_weights=base.edge_weights, edge_tolerances=base.edge_tolerances,
        channel_weights=base.channel_weights,
        edge_kind_weights={"junction_link": 2.0, "corner_turn": 0.5},
        edge_kind_tolerances={"junction_link": 0.5, "corner_turn": 2.0})
    terms = {"bearing": 0.4, "distance_ratio": 0.5,
             "co_present_frac": 0.8, "extra": 0.6}
    assert VS.edge_similarity(terms, q, kind="junction_link") > \
        VS.edge_similarity(terms, q, kind="corner_turn")


def _reads(pid, seed=None):
    if seed is None:
        return C.PlaceReadouts(pid, *(tuple([0.5] * C.READOUT_DIMS[ch])
                                      for ch in CHANNELS))
    rng = np.random.default_rng(seed)
    return C.PlaceReadouts(
        pid, *(tuple(float(v) for v in rng.normal(size=C.READOUT_DIMS[ch]))
               for ch in CHANNELS))


def _map(view, coords, seed=None):
    places, reads = [], []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, "obj/1", "sample", (float(x), float(y)),
                              (20.0, 20.0), 80.0, 0.0, 0.0, 0.0, 0.0, 3, 8))
        reads.append(_reads(pid, None if seed is None else seed + k))
    return C.PlaceMap(view, "obj/1", (20.0, 20.0), 80.0, 20.0,
                      tuple(places), tuple(reads))


def _geoms(pm):
    ids = pm.place_ids
    out = {}
    for ch in CHANNELS:
        es = tuple(C.GeometryEdge(ids[k], ids[(k + 1) % len(ids)],
                                  "contour_collinear", 0.8, 0.0, 0.2,
                                  (("gap_n", 0.2),))
                   for k in range(len(ids)))
        out[ch] = C.ChannelGeometry(ch, pm.view_id, ids, es)
    return out


def test_b1_conf_and_r_geom_do_not_depend_on_readout_weights():
    coords = [(10.0 + 12.0 * (k % 3), 10.0 + 12.0 * (k // 3))
              for k in range(6)]
    pma = _map("va", coords, seed=100)
    pmb = _map("vb", coords)
    ga, gb = _geoms(pma), _geoms(pmb)
    pairs = [(k, k) for k in range(6)]
    prof = VS.active_params()
    za = {ch: CT._normed(pma.readouts, ch) for ch in CHANNELS}
    zb = {ch: CT._normed(pmb.readouts, ch) for ch in CHANNELS}
    sc1 = _score(pairs, za, zb, pma, pmb, ga, gb, vsim=prof,
                     vsim_mode="structure_modulated")
    rng = np.random.default_rng(99)
    za2 = {ch: rng.normal(size=za[ch].shape) for ch in CHANNELS}
    zb2 = {ch: rng.normal(size=zb[ch].shape) for ch in CHANNELS}
    sc2 = _score(pairs, za2, zb2, pma, pmb, ga, gb, vsim=prof,
                     vsim_mode="structure_modulated")
    assert sc1["conf"] == pytest.approx(sc2["conf"], abs=1e-12)
    assert sc1["r_geom"] == pytest.approx(sc2["r_geom"], abs=1e-12)
    assert sc1["conf"] > 0.5
    assert sc1["r_geom"] > 0.0
    # raw node changes with readouts, but conf/r_geom stay independent
    assert sc1["node"] != pytest.approx(sc2["node"], abs=1e-6)
    # API: supplied fitted profile selects its active mode automatically;
    # vsim=None stays fixed and backward compatible.
    auto = COR.match_pair(pma, pmb, geoms_a=ga, geoms_b=gb, vsim=prof)
    assert auto["scores"]["vsim_mode"] == "structure_modulated"
    assert auto["scores"]["modulated"] is True
    assert "vsim_node" in auto["scores"]
    fixed = COR.match_pair(pma, pmb, geoms_a=ga, geoms_b=gb)
    assert fixed["scores"]["vsim_mode"] == "fixed"
    assert "vsim_node" not in fixed["scores"]
