"""M70 v2 synthetic tests (no ETH-80 required).

Covers: variable similarity (bounded, shrunk, neutral, modulated, monotone),
per-channel voting + conflict, robust affine refinement + shear bound, soft
edge compatibility, co-presence signal, geometry_only edge weights, signed
border ownership, fovea region isolation, OFF fail-closed, digest coverage.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                             # noqa: E402
from matching.m70 import CHANNELS                                  # noqa: E402
from matching.m70 import calibration as CAL                        # noqa: E402
from matching.m70 import contracts as C                            # noqa: E402
from matching.m70 import continuity as CT                          # noqa: E402
from matching.m70 import correspondence as COR                     # noqa: E402
from matching.m70 import digests as D                              # noqa: E402
from matching.m70 import placemap as PM                            # noqa: E402
from matching.m70 import retrieval as RT                           # noqa: E402
from matching.m70 import variable_similarity as VS                 # noqa: E402


@pytest.fixture(autouse=True)
def _m70_on():
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


# ------------------------------------------------------------------ helpers
def _readouts(pid: str, rng=None, *, shift: float = 0.0):
    d = C.READOUT_DIMS
    if rng is None:
        vals = {ch: tuple(0.1 for _ in range(d[ch])) for ch in CHANNELS}
    else:
        vals = {ch: tuple(float(x) for x in rng.normal(size=d[ch]))
                for ch in CHANNELS}
    return C.PlaceReadouts(place_id=pid,
                           boundary=tuple(v + shift for v in vals["BOUNDARY"]),
                           colour=tuple(v + shift for v in vals["COLOUR"]),
                           surface=tuple(v + shift for v in vals["SURFACE"]),
                           structure=tuple(v + shift for v in vals["STRUCTURE"]))


def _place(pid: str, x: float, y: float, extent: float = 100.0,
           view_id: str = "o/1:0", object_id: str = "o/1", angle: float = 0.0):
    cx, cy = 50.0, 50.0
    return C.Place(
        place_id=pid, view_id=view_id, object_id=object_id,
        landmark="sample", anchor=(x, y), centroid=(cx, cy), extent=extent,
        frame_angle=angle, r_norm=math.hypot(x - cx, y - cy) / extent,
        theta=math.atan2(y - cy, x - cx) % (2 * math.pi),
        curvature_norm=0.0, n_rings=3, n_sectors=8)


def _placemap(view_id="o/1:0", object_id="o/1", n=6, seed=0, offset=(0.0, 0.0),
              extra=()):
    rng = np.random.default_rng(seed)
    places, reads = [], []
    for k in range(n):
        x = 50.0 + offset[0] + 20.0 * math.cos(2 * math.pi * k / n)
        y = 50.0 + offset[1] + 20.0 * math.sin(2 * math.pi * k / n)
        pid = "%s:p%03d" % (view_id, k)
        places.append(_place(pid, x, y, view_id=view_id,
                             object_id=object_id))
        reads.append(_readouts(pid, rng))
    for k, (x, y) in enumerate(extra):
        pid = "%s:q%03d" % (view_id, k)
        places.append(_place(pid, x, y, view_id=view_id, object_id=object_id))
        reads.append(_readouts(pid, rng))
    return C.PlaceMap(view_id=view_id, object_id=object_id,
                      centroid=(50.0 + offset[0], 50.0 + offset[1]),
                      extent=100.0, support_radius=12.5,
                      places=tuple(places), readouts=tuple(reads))


# ------------------------------------------------------- variable similarity
def test_variable_similarity_is_bounded_and_shrinks_toward_uniform():
    rng = np.random.default_rng(1)
    n = 240
    n_feat = len(VS.FEATURE_LAYOUT)
    X = rng.normal(size=(n, n_feat))
    y = np.array([True] * (n // 2) + [False] * (n // 2))
    objs = ["o/%d" % (i % 16) for i in range(n)]
    #: make a handful of dimensions strongly separable (same panel +2.0)
    for j in (0, 1, 60, 100):
        X[:n // 2, j] += 2.0
    p = VS.fit_variable_similarity(X, y, objs)
    assert p.mode == "learned_static"
    for ch in CHANNELS:
        assert len(p.weights[ch]) == C.READOUT_DIMS[ch]
        assert all(VS.WEIGHT_MIN <= w <= VS.WEIGHT_MAX for w in p.weights[ch])
        assert all(VS.TOL_MIN <= t <= VS.TOL_MAX for t in p.tolerances[ch])
    for ch in CHANNELS:
        assert VS.CHANNEL_WEIGHT_MIN <= p.channel_weights[ch] <= VS.CHANNEL_WEIGHT_MAX
    #: separable dims get higher weight and tighter tolerance than noise
    w0 = np.array(p.weights["BOUNDARY"])
    t0 = np.array(p.tolerances["BOUNDARY"])
    assert w0[0] > float(np.median(w0[2:24]))
    assert t0[0] <= float(np.median(t0[2:24]))


def test_variable_similarity_low_support_and_zero_signal_return_uniform():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(10, len(VS.FEATURE_LAYOUT)))
    #: too few objects (< MIN_SUPPORT) -> exact uniform default
    p = VS.fit_variable_similarity(X, [True] * 5 + [False] * 5,
                                   ["a/1"] * 5 + ["a/2"] * 5)
    d = VS.default_params()
    assert p.weights == d.weights and p.tolerances == d.tolerances
    #: cross-only (no positives) -> exact uniform default
    p2 = VS.fit_variable_similarity(X, [False] * 10,
                                    ["o/%d" % (i % 16) for i in range(10)])
    assert p2.weights == d.weights and p2.tolerances == d.tolerances
    #: ACCEPTANCE: exact neutral curve chance == 0.0 when nothing separates
    vals = [0.2, 0.4, 0.6, 0.8, 0.3, 0.7, 0.5, 0.5]
    labs = [True, True, True, True, False, False, False, False]
    oa = ["o/%d" % i for i in range(8)]
    ob = oa[:]
    ev = CAL.fit_evidence(vals, labs, oa, ob, "BOUNDARY", "node")
    assert ev.chance == 0.0


def test_channel_similarity_and_modulation_are_bounded_and_monotone():
    p = VS.default_params()
    a = [0.0] * C.READOUT_DIMS["COLOUR"]
    #: default model matches the fixed temperature kernel exactly
    from matching.m70.contracts import READOUT_TEMPERATURE
    b = [0.7] * len(a)
    fixed = math.exp(-(0.7 ** 2) / READOUT_TEMPERATURE["COLOUR"])
    assert VS.channel_similarity(a, b, p, "COLOUR") == pytest.approx(fixed)
    vals = [VS.channel_similarity(a, [x] * len(a), p, "COLOUR")
            for x in np.linspace(0.0, 3.0, 31)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(b <= a_ + 1e-12 for a_, b in zip(vals, vals[1:]))
    #: default mode: modulation is exactly 1
    assert VS.modulation_scale(0.9, p) == 1.0
    pm = VS.VariableSimilarity(
        weights=p.weights, tolerances=p.tolerances,
        edge_weights=p.edge_weights, edge_tolerances=p.edge_tolerances,
        channel_weights=p.channel_weights, mode="structure_modulated",
        structure_gain=0.5, min_scale=0.8, max_scale=1.2)
    for conf in np.linspace(0.0, 1.0, 21):
        s = VS.modulation_scale(float(conf), pm)
        assert 0.8 - 1e-12 <= s <= 1.2 + 1e-12
    #: modulation now changes the TOLERANCE (never multiplies raw similarity)
    for conf in (0.0, 0.25, 0.75, 1.0):
        v = VS.channel_similarity(a, b, pm, "COLOUR", confidence=conf)
        assert 0.0 <= v <= 1.0
        assert VS.channel_similarity(a, a, pm, "COLOUR",
                                      confidence=conf) == pytest.approx(1.0)
    assert (VS.channel_similarity(a, b, pm, "COLOUR", confidence=1.0)
            > VS.channel_similarity(a, b, pm, "COLOUR", confidence=0.0))
    #: monotone in confidence, and never leaves bounds even for odd input
    assert VS.modulation_scale(1.0, pm) > VS.modulation_scale(0.0, pm)
    for bad in (-5.0, 5.0):
        s = VS.modulation_scale(bad, pm)
        assert 0.8 - 1e-12 <= s <= 1.2 + 1e-12
    #: robust fusion: one erratic channel cannot veto unanimous agreement
    scores = {"BOUNDARY": 0.9, "COLOUR": 0.9, "STRUCTURE": 0.9, "SURFACE": 0.0}
    fused = VS.robust_fuse_channels(scores, {ch: 1.0 for ch in CHANNELS})
    assert fused > 0.6
    #: reliability_fusion is bounded and uniform at chance AUC
    rel = VS.reliability_from_auc({ch: 0.5 for ch in CHANNELS})
    assert rel == {ch: 1.0 for ch in CHANNELS}
    rel2 = VS.reliability_from_auc({"BOUNDARY": 0.9, "COLOUR": 0.9,
                                    "STRUCTURE": 0.9, "SURFACE": 0.5})
    assert rel2["SURFACE"] < rel2["BOUNDARY"]


def test_edge_similarity_weights_and_co_present_signal():
    p = VS.default_params()
    t = {k: 1.0 for k in VS.EDGE_TERMS}
    #: ONE dict input (not the same dict passed twice)
    assert VS.edge_similarity(t, p) == pytest.approx(1.0)
    low = dict(t, co_present_frac=0.0)
    high = dict(t, co_present_frac=1.0)
    assert VS.edge_similarity(low, p) < VS.edge_similarity(high, p)
    with pytest.raises(TypeError):
        VS.edge_similarity(t, t, p)                        # type: ignore[arg-type]
    #: out-of-range terms are clipped, never NaN/Inf
    weird = dict(t, bearing=5.0, distance_ratio=-3.0)
    v = VS.edge_similarity(weird, p)
    assert math.isfinite(v) and 0.0 <= v <= 1.0


# ------------------------------------------------------ per-channel voting
def test_vote_conflict_metric_behaves_sensibly():
    #: [v2.3 Block F] adjacent bins (2 vs 1) now AGREE within +-1 pose bin;
    #: disjoint bins (5 vs 1) conflict.
    key_a, key_b = (1, 0, 0), (5, 0, 0)
    agree = {ch: key_a for ch in CHANNELS}
    assert COR._vote_conflict(agree, key_a) == 0.0
    conflict = {ch: (key_a if i < 2 else key_b)
                for i, ch in enumerate(CHANNELS)}
    assert COR._vote_conflict(conflict, key_a) == pytest.approx(0.5)
    adjacent = {ch: ((1, 0, 0) if i < 2 else (2, 0, 0))
                for i, ch in enumerate(CHANNELS)}
    assert COR._vote_conflict(adjacent, key_a) == 0.0
    assert COR._vote_conflict({}, key_a) == 0.0


def test_per_channel_voting_converges_to_one_shared_alignment():
    pm_a = _placemap("o/1:0", "o/1", n=8, seed=5)
    pm_b = _placemap("o/1:1", "o/1", n=8, seed=5, offset=(3.0, -2.0))
    res_j = COR.match_pair(pm_a, pm_b, vote_mode="joint")
    res_c = COR.match_pair(pm_a, pm_b, vote_mode="per_channel")
    for res in (res_j, res_c):
        al = res["alignment"]
        ids_a = set(pm_a.place_ids)
        ids_b = set(pm_b.place_ids)
        assert all(a in ids_a and b in ids_b for a, b in al.pairs)
        assert len(set(a for a, _ in al.pairs)) == len(al.pairs)
        assert len(set(b for _, b in al.pairs)) == len(al.pairs)
        assert res["n_matched"] == len(al.pairs)
    assert res_c["vote_mode"] == "per_channel"
    assert 0.0 <= res_c["vote_conflict"] <= 1.0
    assert set(res_c["channel_votes"]) == set(CHANNELS)
    #: ONE shared alignment: all four channels are scored at the same pair set
    assert [c for c, _ in res_c["alignment"].channel_scores] == sorted(CHANNELS)
    #: unknown mode is refused
    with pytest.raises(ValueError):
        COR.match_pair(pm_a, pm_b, vote_mode="bogus")


# ---------------------------------------------- robust affine refinement
def test_robust_affine_downweights_outliers_and_bounds_reject():
    rng = np.random.default_rng(0)
    n = 30
    X = np.hstack([rng.uniform(-1, 1, size=(n, 2)),
                   np.ones((n, 1))])
    A_true = np.array([[1.2, 0.1], [-0.05, 0.9]])
    t_true = np.array([0.3, -0.2])
    Y = X[:, :2] @ A_true.T + t_true
    #: 4 gross outliers
    Y[:4] += np.array([[8.0, -6.0], [-7.0, 5.0], [6.0, 6.0], [-5.0, -8.0]])
    sol_ls, *_ = np.linalg.lstsq(X, Y, rcond=None)
    A_ls = sol_ls[:2, :].T
    A_rob, t_rob = COR._robust_affine(X, Y)
    assert np.linalg.norm(A_rob - A_true) < np.linalg.norm(A_ls - A_true)
    assert np.allclose(t_rob, t_true, atol=0.1)
    #: shear / condition-number bound
    assert COR._affine_within_bounds(A_true)
    assert not COR._affine_within_bounds(np.diag([10.0, 1.0]))    # cond 10 > 4
    assert not COR._affine_within_bounds(np.array([[1.0, 0.0],
                                                   [0.0, 0.0]]))  # singular
    skewed = np.array([[1.0, 2.5], [0.0, 1.0]])                   # shear ~68deg
    assert not COR._affine_within_bounds(skewed)
    #: _refine returns finite affine; mirror flip is rejected (not returned)
    pm_a = _placemap("o/1:0", "o/1", n=8, seed=5)
    pm_b = _placemap("o/1:1", "o/1", n=8, seed=5)
    pa_xy = np.asarray([p.anchor for p in pm_a.places])
    ca = np.median(pa_xy, axis=0)
    pairs, A_out, t_out = COR._refine(
        pm_a, pm_b, np.eye(2), np.median(pa_xy, axis=0), ca,
        np.asarray([p.anchor for p in pm_b.places]),
        geoms_a=None, geoms_b=None, refine_mode="robust")
    assert len(pairs) >= 3
    assert float(np.linalg.det(A_out)) > 0.0
    assert COR._affine_within_bounds(A_out)


# ------------------------------------- soft kinds, edge modes, co-presence
def test_soft_edge_kind_compat_and_modes():
    #: same kind / same family / graded cross-family / unrelated
    assert CT.kind_affinity("contrast_step", "contrast_step") == 1.0
    assert CT.kind_affinity("colour_smooth", "colour_continues") == pytest.approx(
        CT.KIND_SOFT_SAME_FAMILY)
    assert 0.0 < CT.kind_affinity("contrast_step", "colour_smooth") < 0.5
    assert CT.kind_affinity("contrast_step", "part_offset") == 0.0
    e_step = C.GeometryEdge("p0", "p1", "contrast_step", 1.0, 0.0, 0.1)
    e_smooth = C.GeometryEdge("p0", "p1", "colour_smooth", 1.0, 0.0, 0.1)
    assert COR._edge_agreement(e_step, e_smooth, ratio=1.0) == 0.0
    soft = COR._edge_agreement(e_step, e_smooth, ratio=1.0, kind_mode="soft")
    assert 0.0 <= soft < 0.2
    with pytest.raises(ValueError):
        COR.match_pair(_placemap(), _placemap("o/1:1"), kind_mode="bogus")


def test_geometry_only_edge_weights_and_co_presence_are_selectable():
    pm_a = _placemap("o/1:0", "o/1", n=6, seed=3)
    pm_b = _placemap("o/1:1", "o/1", n=6, seed=3)
    #: synthetic geometry with one very light edge: coupled skips its weight,
    #: geometry_only counts it with full weight 1.0
    edges = []
    for k in range(6):
        a, b = pm_a.place_ids[k], pm_a.place_ids[(k + 1) % 6]
        edges.append(C.GeometryEdge(a=a, b=b, kind="contour_collinear",
                                    weight=0.2, bearing=0.0, distance=0.2))
    geoms = {ch: C.ChannelGeometry(channel=ch, view_id=pm_a.view_id,
                                   place_ids=pm_a.place_ids,
                                   edges=tuple(edges) if ch == "BOUNDARY"
                                   else ()) for ch in CHANNELS}
    edges_b = tuple(C.GeometryEdge(a=pm_b.place_ids[k],
                                   b=pm_b.place_ids[(k + 1) % 6],
                                   kind="contour_collinear", weight=0.2,
                                   bearing=0.0, distance=0.2)
                    for k in range(6))
    geoms_b = {ch: C.ChannelGeometry(channel=ch, view_id=pm_b.view_id,
                                     place_ids=pm_b.place_ids,
                                     edges=edges_b if ch == "BOUNDARY"
                                     else ()) for ch in CHANNELS}
    za = {ch: CT._normed(pm_a.readouts, ch) for ch in CHANNELS}
    zb = {ch: CT._normed(pm_b.readouts, ch) for ch in CHANNELS}
    pairs = [(k, k) for k in range(6)]
    sc_c = COR._score(pairs, za, zb, pm_a, pm_b, geoms, geoms_b,
                      edge_weight_mode="coupled")
    sc_g = COR._score(pairs, za, zb, pm_a, pm_b, geoms, geoms_b,
                      edge_weight_mode="geometry_only")
    assert sc_c["edge_weight_mode"] == "coupled"
    assert sc_g["edge_weight_mode"] == "geometry_only"
    assert sc_c["edge_n"]["BOUNDARY"] == 6
    assert sc_g["edge_n"]["BOUNDARY"] == 6
    assert set(sc_c["co_present_frac"]) == set(CHANNELS)
    #: co-presence now enters the vsim score explicitly
    p = VS.default_params()
    sc_v = COR._score(pairs, za, zb, pm_a, pm_b, geoms, geoms_b,
                      vsim=p, vsim_mode="learned_static")
    assert 0.0 <= sc_v["combined"] <= 1.0
    with pytest.raises(ValueError):
        COR.match_pair(pm_a, pm_b, edge_weight_mode="bogus")


# ------------------------------------------------ signed border ownership
def _fake_graph(bin_index: float):
    sig = SimpleNamespace(class_="BORDER_OWNERSHIP",
                          quantized=(0.0, float(bin_index), 0.0, 0.0))
    return SimpleNamespace(sigs={1: ("BORDER_OWNERSHIP", sig)})


def test_signed_border_ownership_flips_with_figure_side():
    #: bin 7 -> +0.875 (figure on the directed side); bin 0 -> -0.875
    pos = PM._graph_flags(_fake_graph(7), [1])["border_own"]
    neg = PM._graph_flags(_fake_graph(0), [1])["border_own"]
    assert pos > 0.5 and neg < -0.5
    assert pos == pytest.approx(-neg, abs=1e-12)
    #: absent sentinel is exactly 0.0 (no ownership detections nearby)
    assert PM._graph_flags(SimpleNamespace(sigs={}), [1])["border_own"] == 0.0
    #: wired into the BOUNDARY readout slot 26 of _readouts_for
    place = _place("v:p000", 10.0, 10.0)
    grey = np.full((20, 20), 100.0)
    zero = np.zeros((20, 20))
    nodes = []
    for graph in (_fake_graph(7), _fake_graph(0)):
        r = PM._readouts_for(
            place=place, grey=grey, grad_mag=zero, L=zero, A=zero, B=zero,
            act_map=None, g=graph, gids=[1], nodes=nodes,
            graph_pts=np.array([[10.0, 10.0]]), dense_pts=np.zeros((0, 2)),
            support_r=2.0)
        assert len(r.boundary) == PM.READOUT_DIMS["BOUNDARY"]
        assert abs(r.boundary[26]) > 0.5
        assert r.boundary[26] == pytest.approx(
            PM._graph_flags(graph, [1])["border_own"], abs=1e-12)


# ------------------------------------------------------- fovea isolation
def test_fovea_region_isolates_frame_scale_and_summary():
    inside = np.array([[10.0, 10.0], [20.0, 12.0], [14.0, 22.0]])
    outside = np.array([[500.0, 500.0], [520.0, 480.0]])
    allpts = np.vstack([inside, outside])
    region = (15.0, 15.0, 40.0)          # radius 20 covers `inside` only
    c0, e0, r0 = PM.object_frame(inside)
    c1, e1, r1 = PM.object_frame(allpts, region=region)
    assert np.allclose(c0, c1) and e0 == pytest.approx(e1)
    assert r0 == pytest.approx(r1)
    #: without the region the distractor cloud moves the frame
    c2, e2, _ = PM.object_frame(allpts)
    assert not np.allclose(c0, c2) or e0 != pytest.approx(e2)
    #: _global_scale: out-of-region distractors cannot move the scale
    pm_a = _placemap("o/1:0", "o/1", n=4, seed=7)
    pm_b = _placemap("o/1:1", "o/1", n=4, seed=7, offset=(2.0, -1.0))
    pm_b2 = _placemap("o/1:1", "o/1", n=4, seed=7, offset=(2.0, -1.0),
                      extra=[(900.0, 900.0), (950.0, 20.0)])
    reg = (50.0, 50.0, 120.0)            # keeps the 4 core places
    s0 = COR._global_scale(pm_a, pm_b, region=(50.0, 50.0, 120.0))
    s1 = COR._global_scale(pm_a, pm_b2, region=reg)
    assert s0 == pytest.approx(s1)
    #: global_summary(region) equals the summary of an in-region-only map
    only = _placemap("o/1:0", "o/1", n=4, seed=7)
    full = _placemap("o/1:0", "o/1", n=4, seed=7,
                     extra=[(900.0, 900.0), (950.0, 20.0)])
    assert np.allclose(RT.global_summary(full, region=reg),
                       RT.global_summary(only))


def test_fit_vsim_channel_score_separates_synthetic_same_from_cross():
    """[fix] rows store -mse <= 0; the scorer must NOT collapse to 1.0."""
    import m70_fit_vsim as FV
    p = VS.default_params()
    off = sum(C.READOUT_DIMS[c] for c in CHANNELS[:CHANNELS.index("COLOUR")])
    dim = C.READOUT_DIMS["COLOUR"]
    same_row = np.zeros(len(VS.FEATURE_LAYOUT))
    cross_row = np.zeros(len(VS.FEATURE_LAYOUT))
    same_row[off:off + dim] = -0.05        # tiny same-object MSE
    cross_row[off:off + dim] = -1.50       # large cross-object MSE
    s_same = FV._channel_score(same_row, p, "COLOUR")
    s_cross = FV._channel_score(cross_row, p, "COLOUR")
    assert 0.0 < s_cross < s_same < 1.0
    #: LOO AUC of the score over a synthetic 10/10 split is exactly 1.0
    ys = [FV._channel_score(same_row, p, "COLOUR") for _ in range(10)]
    cs = [FV._channel_score(cross_row, p, "COLOUR") for _ in range(10)]
    auc = sum((a > b) + 0.5 * (a == b) for a in ys for b in cs) / 100.0
    assert auc == pytest.approx(1.0)
    #: profile notes must state the uniform edge placeholder and zero-signal
    src = (ROOT / "work" / "tools" / "m70_fit_vsim.py").read_text(
        encoding="utf-8")
    assert "fit_edge_parameters" in src
    assert "zero_signal" in src


def test_readouts_for_rejects_mismatched_nodes_and_dense_pts():
    place = _place("v:p000", 10.0, 10.0)
    zero = np.zeros((20, 20))
    with pytest.raises(ValueError, match="length mismatch"):
        PM._readouts_for(
            place=place, grey=zero, grad_mag=zero, L=zero, A=zero, B=zero,
            act_map=None, g=SimpleNamespace(sigs={}), gids=[],
            nodes=[SimpleNamespace(x=1.0, y=1.0, theta=0.0, coh=0.0,
                                   activity=0.0)],
            graph_pts=np.zeros((0, 2)), dense_pts=np.zeros((0, 2)),
            support_r=2.0)


def test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic():
    rng = np.random.default_rng(5)
    vals = list(rng.uniform(0.55, 1.0, 120)) + list(rng.uniform(0.0, 0.65, 120))
    labs = [True] * 120 + [False] * 120
    objs = ["o/%d" % (i % 16) for i in range(240)]
    ev = CAL.fit_evidence(vals, labs, objs, objs, "SURFACE", "edge")
    assert ev.chance == 0.0
    grid = [ev.score(x) for x in np.linspace(0.0, 1.0, 201)]
    assert all(b >= a - 1e-12 for a, b in zip(grid, grid[1:]))


def test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact():
    pm_a = _placemap("o/1:0", "o/1", n=8, seed=5)
    pm_b = _placemap("o/1:1", "o/1", n=8, seed=6, offset=(3.0, -2.0))
    base = VS.default_params()
    params = VS.VariableSimilarity(
        weights=base.weights, tolerances=base.tolerances,
        edge_weights=base.edge_weights, edge_tolerances=base.edge_tolerances,
        channel_weights=base.channel_weights, mode="structure_modulated",
        structure_gain=0.5, min_scale=0.8, max_scale=1.2)
    #: cyclic same-kind typed edges so confidence != 0.5 (independent signal)
    def _geoms(pm):
        ids = pm.place_ids
        es = tuple(C.GeometryEdge(a=ids[k], b=ids[(k + 1) % len(ids)],
                                  kind="contour_collinear", weight=0.8,
                                  bearing=0.0, distance=0.2)
                   for k in range(len(ids)))
        return {ch: C.ChannelGeometry(channel=ch, view_id=pm.view_id,
                                      place_ids=ids,
                                      edges=es if ch == "BOUNDARY" else ())
                for ch in CHANNELS}
    ga, gb = _geoms(pm_a), _geoms(pm_b)
    res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb, vsim=params,
                         vsim_mode="structure_modulated")
    sc = res["scores"]
    assert sc["modulated"] is True
    assert sc["vsim_mode"] == "structure_modulated"
    assert 0.0 <= sc["combined"] <= 1.0
    za = {ch: CT._normed(pm_a.readouts, ch) for ch in CHANNELS}
    zb = {ch: CT._normed(pm_b.readouts, ch) for ch in CHANNELS}
    pairs = [(pm_a.place_ids.index(a), pm_b.place_ids.index(b))
             for a, b in res["alignment"].pairs]
    assert pairs
    raw = float(np.mean([
        VS.channel_similarity(za["COLOUR"][i], zb["COLOUR"][j],
                              params, "COLOUR") for i, j in pairs]))
    #: [v2.1] raw ``node`` uses the default bounded per-dim kernel
    #: mean_d exp(-dz_d^2 / T); vsim unmodulated agreement is exposed
    #: separately as ``vsim_node``.
    raw_plain = float(np.mean([
        float(np.mean(np.exp(
            -((za["COLOUR"][i] - zb["COLOUR"][j]) ** 2)
            / COR.READOUT_TEMPERATURE["COLOUR"]))) for i, j in pairs]))
    assert sc["node"]["COLOUR"] == pytest.approx(raw_plain, abs=1e-9)
    assert sc["vsim_node"]["COLOUR"] == pytest.approx(raw, abs=1e-9)
    assert sc["vsim_node_mod"]["COLOUR"] != pytest.approx(raw, abs=1e-9)
    conf = 0.5 * (float(np.mean(list(sc["co_present_frac"].values())))
                  + float(np.mean(list(sc["topology"].values()))))
    assert conf != pytest.approx(0.5, abs=1e-6)
    mod = float(np.mean([
        VS.channel_similarity(za["COLOUR"][i], zb["COLOUR"][j],
                              params, "COLOUR", confidence=conf)
        for i, j in pairs]))
    assert mod != pytest.approx(raw, abs=1e-9)
    #: tolerance modulation never pushes similarity outside [0, 1]; COLOUR has
    #: no typed edges so lam = 0 and by_channel == modulated_mean * coverage
    assert 0.0 <= mod <= 1.0
    assert sc["by_channel"]["COLOUR"] == pytest.approx(
        mod * sc["coverage"], abs=1e-9)


# ------------------------------------------------- determinism and OFF gate
def test_coarse_gate_ties_are_deterministic():
    pm = _placemap("o/1:0", "o/1", n=5, seed=9)
    cands = [_placemap("o/2:0", "o/2", n=5, seed=9, offset=(10.0, 0.0))
             for _ in range(4)]
    top1, sc1 = RT.coarse_gate(pm, cands, top_m=3)
    for _ in range(3):
        top2, sc2 = RT.coarse_gate(pm, cands, top_m=3)
        assert list(top1) == list(top2)
        assert np.array_equal(sc1, sc2)
    #: pre_gate stable tie-break on identical candidate summaries
    q = np.ones(8)
    c = np.ones((4, 8))
    top, _ = RT.pre_gate(q, c, top_m=3)
    assert list(top) == [0, 1, 2]


def test_all_new_public_entry_points_fail_closed_when_off(monkeypatch):
    monkeypatch.setattr(P, "MATCH_M70_ENABLED", False)
    with pytest.raises(RuntimeError, match="disabled"):
        VS.default_params()
    with pytest.raises(RuntimeError, match="disabled"):
        VS.fit_variable_similarity(
            np.zeros((2, len(VS.FEATURE_LAYOUT))), [True, False],
            ["a", "b"])
    with pytest.raises(RuntimeError, match="disabled"):
        VS.channel_similarity([0.0], [0.0], None, "BOUNDARY")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="disabled"):
        VS.edge_similarity({}, None)                         # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="disabled"):
        VS.modulation_scale(0.5, None)                       # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="disabled"):
        VS.reliability_from_auc({})
    with pytest.raises(RuntimeError, match="disabled"):
        VS.robust_fuse_channels({}, {})
    with pytest.raises(RuntimeError, match="disabled"):
        COR.match_pair(None, None)
    with pytest.raises(RuntimeError, match="disabled"):
        RT.global_summary(None)                              # type: ignore[arg-type]


def test_every_m70_module_is_covered_by_the_code_digest(tmp_path):
    pkg = tmp_path / "m70"
    pkg.mkdir()
    src = Path(__file__).resolve().parents[1] / "matching" / "m70"
    for f in src.glob("*.py"):
        shutil.copyfile(f, pkg / f.name)
    assert "variable_similarity.py" in [p.name for p in pkg.glob("*.py")]
    base = D.m70_code_digest(pkg)
    (pkg / "variable_similarity.py").write_text(
        (pkg / "variable_similarity.py").read_text() + "\n# edit\n")
    assert D.m70_code_digest(pkg) != base
    #: provenance(kind='code') carries the whole-package digest
    prov = D.provenance(pkg, kind="code", repo_root=pkg)
    assert "m70_code_digest" in prov and "variable_similarity.py" not in prov


# ---------------------------------------------------- v2 polish audit tests
def _copy_map_with_readouts(pm, readouts):
    return C.PlaceMap(view_id=pm.view_id, object_id=pm.object_id,
                      centroid=pm.centroid, extent=pm.extent,
                      support_radius=pm.support_radius, places=pm.places,
                      readouts=tuple(readouts))


def test_independent_per_channel_vote_unaffected_by_vetoing_channels():
    """[v2 fix] per-channel votes use ONLY their own channel term: a
    vetoing channel (other channels favouring a rotated alignment) must not
    flip BOUNDARY's own vote cell or change it between variants."""
    n = 8
    pm_a = _placemap("o/1:0", "o/1", n=n, seed=11)
    pm_b0 = _placemap("o/1:1", "o/1", n=n, seed=11)
    #: BOUNDARY identical (identity alignment wins), all other channels are
    #: shifted -> they strongly favour a rotated pairing.
    shift1 = []
    shift2 = []
    for i in range(n):
        shift1.append(C.PlaceReadouts(
            place_id=pm_b0.readouts[i].place_id,
            boundary=pm_a.readouts[i].boundary,
            colour=pm_a.readouts[(i + 1) % n].colour,
            surface=pm_a.readouts[(i + 1) % n].surface,
            structure=pm_a.readouts[(i + 1) % n].structure))
        shift2.append(C.PlaceReadouts(
            place_id=pm_b0.readouts[i].place_id,
            boundary=pm_a.readouts[i].boundary,
            colour=pm_a.readouts[(i + 3) % n].colour,
            surface=pm_a.readouts[(i + 3) % n].surface,
            structure=pm_a.readouts[(i + 3) % n].structure))
    r1 = COR.match_pair(pm_a, _copy_map_with_readouts(pm_b0, shift1),
                        vote_mode="per_channel")
    r2 = COR.match_pair(pm_a, _copy_map_with_readouts(pm_b0, shift2),
                        vote_mode="per_channel")
    v1, v2 = r1["channel_votes"], r2["channel_votes"]
    assert v1["BOUNDARY"] is not None and v1["BOUNDARY"][0] == 0
    assert v2["BOUNDARY"] == v1["BOUNDARY"]
    #: at least one vetoing channel votes a different rotation family
    assert any(ch != "BOUNDARY" and v1[ch] is not None
               and v1[ch][0] != 0 for ch in CHANNELS)
    assert 0.0 <= r1["vote_conflict"] <= 1.0
    assert r1["vote_conflict"] > 0.0


def test_refine_rollback_keeps_pairs_and_affine_in_sync(monkeypatch):
    """[v2 fix] a rejected affine step restores the previous round's pairs
    so the returned pairs always correspond to the returned (A, t)."""
    pm_a = _placemap("o/1:0", "o/1", n=8, seed=13)
    pm_b = _placemap("o/1:1", "o/1", n=8, seed=13)
    A = np.eye(2)
    t = np.asarray(pm_b.centroid, dtype=np.float64)   # same frame, zero offset
    ca = np.asarray(pm_a.centroid)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    orig_rounds = COR.REFINE_ROUNDS
    orig_robust = COR._robust_affine
    try:
        monkeypatch.setattr(COR, "REFINE_ROUNDS", 1)
        p1, A1, t1 = COR._refine(pm_a, pm_b, A, t, ca, pb_xy)
        assert len(p1) >= 3
        calls = {"n": 0}

        def fake_robust(X, Y):
            calls["n"] += 1
            if calls["n"] == 1:
                return orig_robust(X, Y)
            return np.diag([-1.0, 1.0]), np.zeros(2)     # mirror flip: det < 0

        monkeypatch.setattr(COR, "REFINE_ROUNDS", 2)
        monkeypatch.setattr(COR, "_robust_affine", fake_robust)
        p2, A2, t2 = COR._refine(pm_a, pm_b, A, t, ca, pb_xy)
        assert calls["n"] == 2
        assert p2 == p1
        assert np.allclose(A2, A1) and np.allclose(t2, t1)
    finally:
        monkeypatch.setattr(COR, "REFINE_ROUNDS", orig_rounds)
        monkeypatch.setattr(COR, "_robust_affine", orig_robust)


def test_edge_terms_are_real_four_component_dict_not_composite_label():
    """[v2 fix] _score exposes bearing / distance_ratio / extra /
    co_present_frac; edge_similarity consumes that real 4-term dict and
    never mislabels composite typed agreement as 'extra'."""
    pm_a = _placemap("o/1:0", "o/1", n=6, seed=5)
    pm_b = _placemap("o/1:1", "o/1", n=6, seed=6, offset=(2.0, -1.0))

    def _geoms(pm, kind="contour_collinear", bearing=0.05):
        ids = pm.place_ids
        es = tuple(C.GeometryEdge(a=ids[k], b=ids[(k + 1) % len(ids)],
                                  kind=kind, weight=0.8, bearing=bearing,
                                  distance=0.2, extra=(("gap_n", 0.5),))
                   for k in range(len(ids)))
        return {ch: C.ChannelGeometry(channel=ch, view_id=pm.view_id,
                                      place_ids=ids,
                                      edges=es if ch == "BOUNDARY" else ())
                for ch in CHANNELS}
    #: bearing differs so the composite typed agreement < 1 while the real
    #: 'extra' term (structure extras) stays 1.0 -- proves they are not the
    #: same mislabeled quantity
    ga, gb = _geoms(pm_a, bearing=0.05), _geoms(pm_b, bearing=1.0)
    params = VS.default_params()
    res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb, vsim=params,
                         vsim_mode="learned_static")
    sc = res["scores"]
    assert set(sc["edge_terms"]) == set(CHANNELS)
    for ch in CHANNELS:
        assert set(sc["edge_terms"][ch]) == {
            "bearing", "distance_ratio", "extra", "co_present_frac"}
        t = sc["edge_terms"][ch]
        assert all(math.isfinite(float(v)) and 0.0 <= float(v) <= 1.0
                   for v in t.values())
        assert sc["vsim_edge"][ch] == pytest.approx(
            VS.edge_similarity(t, params), abs=1e-9)
    #: a channel with no typed edges reports zeros (no fake composite term)
    for ch in CHANNELS:
        if not ga[ch].edges:
            t = sc["edge_terms"][ch]
            assert t == {"bearing": 0.0, "distance_ratio": 0.0,
                         "extra": 0.0, "co_present_frac": 0.0}
    #: BOUNDARY's real composite typed agreement is separate from 'extra'
    assert 0.0 < sc["topology"]["BOUNDARY"] < 1.0
    assert sc["edge_terms"]["BOUNDARY"]["bearing"] < 1.0
    assert sc["edge_terms"]["BOUNDARY"]["extra"] == pytest.approx(1.0)
    assert sc["edge_terms"]["BOUNDARY"]["extra"] != pytest.approx(
        sc["topology"]["BOUNDARY"], abs=1e-9)


def test_vsim_outputs_exposed_separately_and_raw_node_untouched():
    pm_a = _placemap("o/1:0", "o/1", n=8, seed=5)
    pm_b = _placemap("o/1:1", "o/1", n=8, seed=6, offset=(3.0, -2.0))
    base = VS.default_params()
    #: non-uniform tolerance so vsim node similarity differs numerically
    #: from the shipped raw node kernel
    params = VS.VariableSimilarity(
        weights=base.weights,
        tolerances={ch: tuple(0.5 for _ in base.tolerances[ch])
                    for ch in CHANNELS},
        edge_weights=base.edge_weights, edge_tolerances=base.edge_tolerances,
        channel_weights=base.channel_weights, mode="learned_static")
    mod = VS.VariableSimilarity(
        weights=base.weights, tolerances=params.tolerances,
        edge_weights=base.edge_weights, edge_tolerances=base.edge_tolerances,
        channel_weights=base.channel_weights, mode="structure_modulated",
        structure_gain=0.5, min_scale=0.8, max_scale=1.2)
    za = {ch: CT._normed(pm_a.readouts, ch) for ch in CHANNELS}
    zb = {ch: CT._normed(pm_b.readouts, ch) for ch in CHANNELS}
    pairs = [(k, k) for k in range(len(pm_a.places))]
    fixed = COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                       vsim=None, vsim_mode="fixed")
    static = COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                        vsim=params, vsim_mode="learned_static")
    geo = COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                     vsim=mod, vsim_mode="structure_modulated")
    assert "vsim_node" not in fixed
    for s in (static, geo):
        for k in ("vsim_node", "vsim_node_mod", "vsim_edge"):
            assert k in s and set(s[k]) == set(CHANNELS)
        #: raw node/topology stay untouched by vsim activation
        assert s["node"] == pytest.approx(fixed["node"], abs=1e-12)
        assert s["topology"] == pytest.approx(fixed["topology"], abs=1e-12)
        #: vsim_node is exposed separately from raw node
        assert s["vsim_node"] != pytest.approx(fixed["node"], abs=1e-6)
    #: learned_static: unmodulated == tolerance-modulated vsim node
    assert static["vsim_node_mod"] == pytest.approx(static["vsim_node"],
                                                     abs=1e-12)
    #: structure_modulated: unmodulated vsim_node unchanged by modulation
    assert geo["vsim_node"] == pytest.approx(static["vsim_node"], abs=1e-12)
    #: match_pair exposes the same keys when vsim is active
    r = COR.match_pair(pm_a, pm_b, vsim=params, vsim_mode="learned_static")
    for k in ("vsim_node", "vsim_node_mod", "vsim_edge"):
        assert k in r["scores"]
    assert "vsim_node" not in COR.match_pair(
        pm_a, pm_b, vsim_mode="fixed")["scores"]


def test_dev_eval_view_evidence_uses_vsim_scores_when_requested():
    import m70_dev_eval as DE

    class _Id:
        def score(self, x):
            return float(x)
    keys = [CAL.curve_key(ch, r) for ch in CHANNELS
            for r in ("node", "edge")]
    keys.append(CAL.curve_key(CAL.GEOM_CHANNEL, "geom"))
    curves = {k: _Id() for k in keys}
    sc = {
        "node": {ch: 0.1 for ch in CHANNELS},
        "topology": {ch: 0.2 for ch in CHANNELS},
        "vsim_node": {ch: 0.3 for ch in CHANNELS},
        "vsim_node_mod": {ch: 0.7 for ch in CHANNELS},
        "vsim_edge": {ch: 0.4 for ch in CHANNELS},
        "combined": 0.6,
    }
    res = {"scores": sc, "global_scale": (1.0, 1.0)}
    raw = DE.view_evidence(res, curves)
    for ch in CHANNELS:
        assert raw[ch] == pytest.approx(0.3, abs=1e-12)
    assert raw["vsim_node"] == pytest.approx(0.3)
    assert raw["vsim_edge"] == pytest.approx(0.4)
    assert raw["vsim_combined"] == pytest.approx(0.6)
    vs = DE.view_evidence(res, curves, use_vsim=True)
    for ch in CHANNELS:
        assert vs[ch] == pytest.approx(0.7 + 0.4, abs=1e-12)
    #: without vsim scores use_vsim falls back to raw node/topology
    raw_res = {"scores": {"node": sc["node"], "topology": sc["topology"]},
               "global_scale": (1.0, 1.0)}
    fb = DE.view_evidence(raw_res, curves, use_vsim=True)
    for ch in CHANNELS:
        assert fb[ch] == pytest.approx(0.1 + 0.2, abs=1e-12)


def test_coarse_gate_region_restricts_query_places():
    reg = (50.0, 50.0, 120.0)
    full = _placemap("o/1:0", "o/1", n=4, seed=7,
                     extra=[(900.0, 900.0), (950.0, 20.0)])
    only = _placemap("o/1:0", "o/1", n=4, seed=7)
    cands = [_placemap("o/2:0", "o/2", n=4, seed=7, offset=(1.0, 1.0)),
             _placemap("o/2:1", "o/2", n=4, seed=8, offset=(6.0, 3.0))]
    #: region= keeps exactly the in-region query Places
    assert np.allclose(RT.place_features(full, region=reg),
                       RT.place_features(only))
    t_reg, s_reg = RT.coarse_gate(full, cands, top_m=2, region=reg)
    t_only, s_only = RT.coarse_gate(only, cands, top_m=2)
    t_full, s_full = RT.coarse_gate(full, cands, top_m=2)
    assert list(t_reg) == list(t_only)
    assert np.allclose(s_reg, s_only)
    assert not np.allclose(s_reg, s_full) or list(t_reg) != list(t_full)


def test_border_ownership_opposite_detections_cancel_to_zero():
    def _bo_graph(entries):
        sigs = {}
        for k, (bin_index, strength_bin) in enumerate(entries, 1):
            sigs[k] = ("BORDER_OWNERSHIP", SimpleNamespace(
                class_="BORDER_OWNERSHIP",
                quantized=(0.0, float(bin_index), 0.0, float(strength_bin))))
        return SimpleNamespace(sigs=sigs)

    #: opposite figure side at equal strength (bin 7 = +0.875, bin 0 = -0.875)
    b = PM._graph_flags(_bo_graph([(7, 7), (0, 7)]), [1, 2])["border_own"]
    assert b == pytest.approx(0.0, abs=1e-12)
    #: opposite travel direction across the same physical boundary produces
    #: the same opposite-signed pair -> also cancels to exactly 0.0
    b2 = PM._graph_flags(_bo_graph([(0, 7), (7, 7)]), [1, 2])["border_own"]
    assert b2 == pytest.approx(0.0, abs=1e-12)
    #: agreeing detections do NOT cancel; strength weights dominate
    b3 = PM._graph_flags(_bo_graph([(7, 7), (7, 3)]), [1, 2])["border_own"]
    assert b3 > 0.5
    b4 = PM._graph_flags(_bo_graph([(7, 7), (0, 1)]), [1, 2])["border_own"]
    assert b4 > 0.0


def test_arena_ablation_cli_defaults_match_shipped_modes():
    import m70_llr_fit as FIT
    import m70_dev_eval as DE
    import m70_fit_readouts as FR
    #: shared defaults equal dev_eval CFG and match_pair signature defaults
    assert FIT.ABLATION_DEFAULTS == DE.CFG
    cfg = FIT.parse_ablation(["--vote-mode", "per_channel",
                              "--edge-weight-mode", "geometry_only",
                              "--pool-mode", "area",
                              "--frame-mode", "polarity_gated",
                              "--refine-mode", "ls", "--kind-mode", "soft",
                              "--vsim-profile", "p.json",
                              "--vsim-mode", "structure_modulated"])
    assert cfg["vote_mode"] == "per_channel"
    assert cfg["edge_weight_mode"] == "geometry_only"
    assert cfg["pool_mode"] == "area"
    assert cfg["refine_mode"] == "ls"
    assert cfg["kind_mode"] == "soft"
    assert cfg["vsim_mode"] == "structure_modulated"
    assert cfg["vsim_profile"] == "p.json"
    with pytest.raises(SystemExit):
        FIT.parse_ablation(["--vote-mode", "bogus"])

    class _P:
        mode = "learned_static"
    assert FIT.feature_source(dict(FIT.ABLATION_DEFAULTS), None) == \
        "raw_node_topology"
    c2 = dict(FIT.ABLATION_DEFAULTS, vsim_mode="learned_static")
    assert FIT.feature_source(c2, _P()) == "vsim_node+vsim_edge"
    c3 = dict(FIT.ABLATION_DEFAULTS, vsim_mode="structure_modulated")
    assert FIT.feature_source(c3, _P()) == "vsim_node_mod+vsim_edge"
    #: readouts refit CLI
    rc = FR._parse(["--pool-mode", "area", "--frame-mode", "polarity_gated",
                    "--all-places"])
    assert rc == {"pool_mode": "area", "frame_mode": "polarity_gated",
                  "all_places": True}
    with pytest.raises(SystemExit):
        FR._parse(["--pool-mode", "bogus"])


def test_continuity_emit_mode_validates_and_hard_is_default():
    with pytest.raises(ValueError, match="unknown emit_mode"):
        CT.build_channel_geometries(None, "unused", emit_mode="bogus")

# ---------------------------------------------- late P0/P1/P2 audit tests
def test_explicit_vsim_mode_overrides_learned_static_profile_mode():
    """[P0 fix] an explicit vsim_mode wins over the mode stored in the
    profile: a learned_static profile run with structure_modulated really
    modulates vsim_node_mod instead of silently returning 1.0 scale."""
    pm_a = _placemap("o/1:0", "o/1", n=8, seed=5)
    pm_b = _placemap("o/1:1", "o/1", n=8, seed=6, offset=(3.0, -2.0))
    base = VS.default_params()
    profile_like = VS.VariableSimilarity(
        weights=base.weights, tolerances=base.tolerances,
        edge_weights=base.edge_weights, edge_tolerances=base.edge_tolerances,
        channel_weights=base.channel_weights, mode="learned_static",
        structure_gain=0.5, min_scale=0.8, max_scale=1.2)

    def _geoms(pm):
        ids = pm.place_ids
        es = tuple(C.GeometryEdge(a=ids[k], b=ids[(k + 1) % len(ids)],
                                  kind="contour_collinear", weight=0.8,
                                  bearing=0.0, distance=0.2)
                   for k in range(len(ids)))
        return {ch: C.ChannelGeometry(channel=ch, view_id=pm.view_id,
                                      place_ids=ids,
                                      edges=es if ch == "BOUNDARY" else ())
                for ch in CHANNELS}
    ga, gb = _geoms(pm_a), _geoms(pm_b)
    res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb,
                         vsim=profile_like, vsim_mode="structure_modulated")
    sc = res["scores"]
    assert sc["modulated"] is True
    assert sc["vsim_mode"] == "structure_modulated"
    conf = 0.5 * (float(np.mean(list(sc["co_present_frac"].values())))
                  + float(np.mean(list(sc["topology"].values()))))
    assert conf != pytest.approx(0.5, abs=1e-6)
    assert any(sc["vsim_node_mod"][ch] != pytest.approx(
        sc["vsim_node"][ch], abs=1e-9) for ch in CHANNELS)
    #: the profile object itself is not mutated in place
    assert profile_like.mode == "learned_static"


def test_dev_eval_cli_validation_and_profile_source_check(monkeypatch):
    import m70_dev_eval as DE
    old_cfg = dict(DE.CFG)
    old_paths = dict(DE.PATHS)
    try:
        DE._parse_cfg(["--vote-mode", "per_channel",
                       "--pool_mode", "area",
                       "--frame-mode", "polarity_gated",
                       "--llr-profile", "Topology/custom.json"])
        assert DE.CFG["vote_mode"] == "per_channel"
        assert DE.CFG["pool_mode"] == "area"
        assert DE.CFG["frame_mode"] == "polarity_gated"
        assert DE.PATHS["llr_profile"] == ROOT / "Topology" / "custom.json"
        with pytest.raises(SystemExit):
            DE._parse_cfg(["--vote-mode", "bogus"])
        with pytest.raises(SystemExit):
            DE._parse_cfg(["--pool-mode", "soft"])
    finally:
        DE.CFG.clear()
        DE.CFG.update(old_cfg)
        DE.PATHS.clear()
        DE.PATHS.update(old_paths)

    class _V:
        mode = "learned_static"
    v = _V()
    #: legacy profile without feature_source == raw node/topology
    assert DE.check_profile_source({}, None, "fixed") == "raw_node_topology"
    with pytest.raises(ValueError, match="feature_source"):
        DE.check_profile_source({}, v, "learned_static")
    with pytest.raises(ValueError, match="feature_source"):
        DE.check_profile_source({"feature_source": "raw_node_topology"},
                                v, "structure_modulated")
    assert DE.check_profile_source(
        {"feature_source": "vsim_node+vsim_edge"},
        v, "learned_static") == "vsim_node+vsim_edge"
    #: vsim_combined joins the scorer order before gate_plus_llr
    rows = [{"scorers": {"gate": {}, "vsim_combined": {},
                          "gate_plus_llr": {}}}]
    names = DE._scorer_names(rows)
    assert "vsim_combined" in names
    assert names.index("vsim_combined") < names.index("gate_plus_llr")
    assert "vsim_combined" not in DE._scorer_names([{"scorers": {}}])


def test_llr_fit_out_flag_and_per_flag_validation():
    import m70_llr_fit as FIT
    assert FIT.parse_out([]) == FIT.OUT
    assert FIT.parse_out(["--out", "Topology/x.json"]) == \
        ROOT / "Topology" / "x.json"
    with pytest.raises(SystemExit):
        FIT.parse_ablation(["--pool-mode", "soft"])
    with pytest.raises(SystemExit):
        FIT.parse_ablation(["--kind-mode", "area"])

# ---------------------------------------------------- v2 Batch1 audit tests
def test_dev_eval_out_flag_sha1_tag_and_vsim_validation(tmp_path):
    import m70_dev_eval as DE
    old_cfg = dict(DE.CFG)
    old_paths = dict(DE.PATHS)
    try:
        p = tmp_path / "arm1.json"
        DE._parse_cfg(["--out", str(p), "--llr-profile",
                       "Topology/custom.json"])
        assert DE.PATHS["out"] == p
        assert DE.PATHS["llr_profile"] == ROOT / "Topology" / "custom.json"
        #: mode != fixed without vsim-profile fails loudly
        with pytest.raises(SystemExit, match="requires --vsim-profile"):
            DE.validate_vsim_cfg({"vsim_mode": "learned_static",
                                  "vsim_profile": None})
        assert DE.validate_vsim_cfg({"vsim_mode": "fixed",
                                     "vsim_profile": None})
        assert DE.validate_vsim_cfg({"vsim_mode": "learned_static",
                                     "vsim_profile": "x.json"})
        #: file_sha1 changes when a profile is refit in place
        f = tmp_path / "profile.json"
        f.write_text('{"v": 1}')
        h1 = DE.file_sha1(f)
        assert h1 and len(h1) == 40
        f.write_text('{"v": 2}')
        assert DE.file_sha1(f) != h1
        assert DE.file_sha1(None) is None
        assert DE.file_sha1(tmp_path / "missing.json") is None
    finally:
        DE.CFG.clear()
        DE.CFG.update(old_cfg)
        DE.PATHS.clear()
        DE.PATHS.update(old_paths)


def test_dev_diag_code_digest_stamp_and_cli_hash(tmp_path):
    import m70_dev_diag as DD
    saved = (dict(DD.CFG), DD.VSIM, DD.FEATURE_SOURCE, DD.PROFILE,
             DD.OUT, DD.CACHE_DIR)
    try:
        DD._configure(["--out", str(tmp_path / "diag.json"),
                       "--vote-mode", "per_channel"])
        assert DD.CFG["vote_mode"] == "per_channel"
        assert DD.OUT == tmp_path / "diag.json"
        assert DD.CACHE_DIR != DD.DEFAULT_CACHE_DIR
        assert DD.CACHE_DIR.name.startswith("diag_")
        with pytest.raises(SystemExit, match="requires --vsim-profile"):
            DD._configure(["--vsim-mode", "learned_static"])
        #: cached query JSON is refused when code_digest differs
        c = tmp_path / "q.json"
        good = {"cache_v": DD.CACHE_V, "code_digest": "abc",
                "feature_source": "raw_node_topology", "query": ["o", "v"]}
        c.write_text(json.dumps(good))
        assert DD.load_query_cache(c, "abc", "raw_node_topology") == good
        with pytest.raises(SystemExit, match="stale"):
            DD.load_query_cache(c, "different-digest",
                                "raw_node_topology")
        with pytest.raises(SystemExit, match="stale"):
            DD.load_query_cache(c, "abc", "vsim_node+vsim_edge")
        old = dict(good, cache_v=2)
        c.write_text(json.dumps(old))
        with pytest.raises(SystemExit, match="stale"):
            DD.load_query_cache(c, "abc", "raw_node_topology")
    finally:
        (cfg, DD.VSIM, DD.FEATURE_SOURCE, DD.PROFILE, DD.OUT,
         DD.CACHE_DIR) = saved
        DD.CFG.clear()
        DD.CFG.update(cfg)


def test_patch_contracts_validates_and_writes_real_metadata():
    import m70_patch_contracts as PC
    import ast
    sds = {ch: [0.5] * C.READOUT_DIMS[ch] for ch in CHANNELS}
    temps = {"BOUNDARY": 0.5, "COLOUR": 1.0, "SURFACE": 0.8,
             "STRUCTURE": 0.6}
    meta = {"n_total": 1234, "n_views": 96, "views": ["090-022", "000-000"],
            "pool_mode": "area", "frame_mode": "polarity_gated",
            "all_places": True, "n_per_view": "all", "kernel": "per_dim"}
    assert PC.validate_meta(sds, temps, meta) is True
    with pytest.raises(ValueError, match="n_total"):
        PC.validate_meta(sds, temps, dict(meta, n_total=0))
    with pytest.raises(ValueError, match="metadata missing"):
        PC.validate_meta(sds, temps, {"n_total": 5})
    with pytest.raises(ValueError, match="kernel"):
        PC.validate_meta(sds, temps, dict(meta, kernel="legacy"))
    #: [v2.1] physical scale floors are enforced per slot
    low_own = list(sds["BOUNDARY"])
    low_own[26] = 0.10
    with pytest.raises(ValueError, match="below physical floor"):
        PC.validate_meta(dict(sds, BOUNDARY=low_own), temps, meta)
    bad = dict(sds, BOUNDARY=[0.5] * (C.READOUT_DIMS["BOUNDARY"] - 1))
    with pytest.raises(ValueError, match="length"):
        PC.validate_meta(bad, temps, meta)
    with pytest.raises(ValueError, match="non-finite or <= 0"):
        PC.validate_meta(dict(sds, STRUCTURE=[0.5, 0.5, 0.5, 0.5, 0.0]),
                         temps, meta)
    with pytest.raises(ValueError, match="finite > 0"):
        PC.validate_meta(sds, dict(temps, COLOUR=-0.5), meta)
    with pytest.raises(ValueError, match="non-finite or <= 0"):
        PC.validate_meta(dict(sds, SURFACE=[0.5] * (C.READOUT_DIMS["SURFACE"] - 1)
                              + [float("nan")]),
                         temps, meta)
    src = (ROOT / "matching" / "m70" / "contracts.py").read_text(
        encoding="utf-8")
    new_src = PC.patch_text(src, sds, temps, meta)
    ast.parse(new_src)
    assert "pool_mode=area, frame_mode=polarity_gated, all_places=True" \
        in new_src
    assert "n_total=1234 (96 views)" in new_src
    assert "first 100 Places" not in new_src
    assert '"BOUNDARY": (0.5000,' in new_src
    assert '"BOUNDARY": 0.5000' in new_src
    #: patching twice replaces the old note instead of duplicating it
    again = PC.patch_text(new_src, sds, temps, meta)
    assert again.count("re-fit] recomputed") == 1


def test_ablation_fit32_stats_cache_default_check():
    import m70_ablation_fit32 as AB
    import m70_llr_fit as FIT
    ok = {"ablation": {k: (bool(v) if k == "vsim_profile" else v)
                       for k, v in FIT.ABLATION_DEFAULTS.items()},
          "feature_source": "raw_node_topology"}
    assert AB.cache_matches_defaults(ok)
    assert not AB.cache_matches_defaults(
        dict(ok, feature_source="vsim_node+vsim_edge"))
    bad = dict(ok)
    bad["ablation"] = dict(ok["ablation"], vote_mode="per_channel")
    assert not AB.cache_matches_defaults(bad)
    assert not AB.cache_matches_defaults({})
    assert not AB.cache_matches_defaults({"ablation": "x"})

# ---------------------------------------------------- v2 Batch2 audit tests
def _edge_fixture(seed=21, n=240, n_objs=16):
    rng = np.random.default_rng(seed)
    y = np.array([True] * (n // 2) + [False] * (n // 2))
    objs = ["o/%d" % (i % n_objs) for i in range(n)]
    E = rng.uniform(0.05, 0.45, size=(n, len(CHANNELS), len(VS.EDGE_TERMS)))
    ci = VS.EDGE_TERMS.index("co_present_frac")
    E[:, :, ci] = rng.uniform(0.3, 0.9, size=(n, len(CHANNELS)))
    return E, y, objs


def test_fit_edge_parameters_prefers_discriminative_term():
    E, y, objs = _edge_fixture()
    bi = VS.EDGE_TERMS.index("bearing")
    E[y, :, bi] += 0.5          # bearing separates same vs cross
    E = np.clip(E, 0.0, 1.0)
    w, t = VS.fit_edge_parameters(E, y, objs)
    assert len(w) == len(VS.EDGE_TERMS) and len(t) == len(VS.EDGE_TERMS)
    others_w = [w[i] for i in range(len(w)) if i != bi]
    others_t = [t[i] for i in range(len(t)) if i != bi]
    assert w[bi] > float(np.median(others_w))
    assert t[bi] < float(np.median(others_t))
    assert all(VS.WEIGHT_MIN <= v <= VS.WEIGHT_MAX for v in w)
    assert all(VS.TOL_MIN <= v <= VS.TOL_MAX for v in t)
    assert float(np.mean(w)) == pytest.approx(1.0, abs=1e-9)


def test_fit_edge_parameters_zero_signal_and_low_support_uniform():
    E, y, objs = _edge_fixture()
    T = len(VS.EDGE_TERMS)
    ones = (1.0,) * T
    #: no positives
    assert VS.fit_edge_parameters(E, np.zeros(len(y), dtype=bool),
                                  objs) == (ones, ones)
    #: no negatives
    assert VS.fit_edge_parameters(E, np.ones(len(y), dtype=bool),
                                  objs) == (ones, ones)
    #: too few distinct objects (< MIN_SUPPORT)
    low = ["o/%d" % (i % 3) for i in range(len(y))]
    assert VS.fit_edge_parameters(E, y, low) == (ones, ones)
    #: constant features -> d == 0 -> exact uniform
    const = np.full_like(E, 0.4)
    assert VS.fit_edge_parameters(const, y, objs) == (ones, ones)
    #: non-finite input -> uniform
    bad = E.copy()
    bad[0, 0, 0] = float("nan")
    assert VS.fit_edge_parameters(bad, y, objs) == (ones, ones)


def test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object():
    E, y, objs = _edge_fixture(seed=22)
    #: build (a, b) pair endpoints cycling over 16 objects
    oa = [objs[i] for i in range(len(objs))]
    ob = [objs[(i + 1) % len(objs)] for i in range(len(objs))]
    held = "o/0"
    keep = [i for i, (a, b) in enumerate(zip(oa, ob))
            if held not in (a, b)]
    here = [i for i in range(len(oa)) if i not in set(keep)]
    assert here and any(held in (oa[i], ob[i]) for i in here)
    base = VS.fit_edge_parameters(E[keep], y[keep],
                                  [oa[i] for i in keep] + [ob[i] for i in keep])
    #: mutating ONLY held-out rows must not change the fold parameters
    E2 = E.copy()
    E2[here] = 1.0 - E2[here]
    fold = VS.fit_edge_parameters(E2[keep], y[keep],
                                  [oa[i] for i in keep] + [ob[i] for i in keep])
    assert fold == base
    #: if the held rows had leaked, the full fit would see the mutation
    full2 = VS.fit_edge_parameters(E2, y, oa + ob)
    assert full2 != base


def test_missing_edge_rows_do_not_poison_geometric_edge_terms():
    E, y, objs = _edge_fixture(seed=23)
    ci = VS.EDGE_TERMS.index("co_present_frac")
    bi = VS.EDGE_TERMS.index("bearing")
    E[:, :, ci] = 1.0
    E[y, :, bi] = np.clip(E[y, :, bi] + 0.4, 0.0, 1.0)
    #: append rows with NO evaluated edges (co_present_frac == 0) whose
    #: geometric placeholders differ between two variants
    zero_cp = np.zeros((40, len(CHANNELS), len(VS.EDGE_TERMS)))
    zy = np.array([True] * 20 + [False] * 20)
    zo = ["o/%d" % (i % 16) for i in range(40)]
    shared = np.ones_like(zero_cp)
    E_a = np.concatenate([E, zero_cp], axis=0)
    E_b = np.concatenate([E, zero_cp + shared * (1.0 - zero_cp) * 0], axis=0)
    #: variant b sets all geometric terms to 1.0 on the zero-edge rows
    E_b[-40:] = 1.0
    E_b[-40:, :, ci] = 0.0
    y_all = np.concatenate([y, zy])
    o_all = objs + zo
    wa, ta = VS.fit_edge_parameters(E_a, y_all, o_all)
    wb, tb = VS.fit_edge_parameters(E_b, y_all, o_all)
    assert (wa, ta) == (wb, tb)
    assert wa[bi] > float(np.median([wa[i] for i in range(4)
                                     if i != bi]))


def test_fit_vsim_fit_reports_edge_and_fused_loo_with_fitted_edges():
    import m70_fit_vsim as FV
    E, y, objs = _edge_fixture(seed=24, n=160, n_objs=16)
    rng = np.random.default_rng(25)
    X = rng.normal(size=(160, len(VS.FEATURE_LAYOUT)))
    yl = list(y)
    bi = VS.EDGE_TERMS.index("bearing")
    E[y, :, bi] = np.clip(E[y, :, bi] + 0.4, 0.0, 1.0)
    oa = [objs[i] for i in range(160)]
    ob = [objs[(i + 7) % 16] for i in range(160)]
    held = sorted(set(objs))
    params, loo_aucs, per_curve, reliab = FV.fit(X, E, yl, oa, ob, held)
    assert set(per_curve) == set(CHANNELS) | {"edge", "fused"}
    assert set(loo_aucs) == set(CHANNELS)
    #: edge parameters are fitted (not uniform placeholders)
    assert any(v != pytest.approx(1.0) for v in params.edge_weights)
    assert all(VS.WEIGHT_MIN <= v <= VS.WEIGHT_MAX
               for v in params.edge_weights)
    assert all(VS.TOL_MIN <= v <= VS.TOL_MAX for v in params.edge_tolerances)
    assert per_curve["edge"] is not None and per_curve["fused"] is not None
    src = (ROOT / "work" / "tools" / "m70_fit_vsim.py").read_text(
        encoding="utf-8")
    assert "fit_edge_parameters" in src
    assert "co_present_frac > 0" in src
    assert "UNIFORM PLACEHOLDERS v1" not in src


def _fake_eval_doc(scores, fs="raw_node_topology", off=True,
                   keys=None):
    keys = keys or ["a@v", "b@v"]
    pq = {}
    for i, k in enumerate(keys):
        s = scores[i]
        pq[k] = {"gate": {"top1": 0, "w3": 0.5},
                 "llr_soft": {"top1": int(s >= 0.5), "w3": float(s)}}
    return {
        "alloff": {"off_refuses": off, "error": "x"},
        "feature_source": fs,
        "dev16": ["a", "b"],
        "stored_views": ["000-000", "045-000"],
        "suites": {
            "m65_protocol_query": {
                "n": 2, "top1": 1, "top3": 2, "within_top3_auc": 0.75,
                "auc_full_reference": 0.9,
                "mean_vote_conflict": 0.25,
                "mean_co_present_frac": 0.6,
                "runtime": {"total_s": 12.3},
                "query_keys": sorted(keys),
                "per_query": pq,
                "deltas_vs_gate": {
                    "llr_soft": {"within_top3_auc_vs_gate":
                                 {"delta": 0.25}}},
            }
        },
    }


def test_compare_arms_table_parity_and_baseline_delta(tmp_path, monkeypatch,
                                                       capsys):
    import m70_compare_arms as CA
    a = _fake_eval_doc([0.5, 1.0])
    b = _fake_eval_doc([0.9, 0.9])
    pa, pb = tmp_path / "arm_a.json", tmp_path / "arm_b.json"
    pa.write_text(json.dumps(a))
    pb.write_text(json.dumps(b))
    rows = CA.build_rows([("arm_a", a), ("arm_b", b)],
                         baseline=str(pa))
    assert len(rows) == 2
    ra, rb = rows
    assert ra["delta_vs_baseline"] is None
    assert rb["delta_vs_baseline"] == pytest.approx(0.15, abs=1e-6)
    assert ra["delta_vs_gate"] == pytest.approx(0.25, abs=1e-6)
    md = CA.to_markdown(rows)
    assert "| arm | suite | top1 | top3 | w3_auc | full_auc" in md
    assert "mean_vote_conflict" in md and "arm_b" in md
    #: parity / provenance failures are loud
    with pytest.raises(ValueError, match="alloff"):
        CA.validate_arms([("x", _fake_eval_doc([0.5, 0.5], off=False))])
    bad = _fake_eval_doc([0.5, 0.5])
    bad.pop("feature_source")
    with pytest.raises(ValueError, match="feature_source"):
        CA.validate_arms([("x", bad)])
    with pytest.raises(ValueError, match="provenance differs"):
        CA.validate_arms([("arm_a", a),
                          ("arm_b", _fake_eval_doc([0.5, 0.5],
                                                   keys=["a@v", "c@v"]))])
    bad2 = _fake_eval_doc([0.5, 0.5])
    bad2["suites"]["m65_protocol_query"].pop("query_keys")
    with pytest.raises(ValueError, match="query_keys"):
        CA.validate_arms([("x", bad2)])
    #: CLI main prints the table and writes --out
    out = tmp_path / "arms.md"
    monkeypatch.setattr(sys, "argv", ["m70_compare_arms.py", str(pa),
                                      str(pb), "--baseline", str(pa),
                                      "--out", str(out)])
    assert CA.main() == 0
    text = out.read_text(encoding="utf-8")
    assert "| arm_b |" in text
    assert "wrote" in capsys.readouterr().out

# ---------------------------------------------------- v2 Batch3 audit tests
def test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts():
    pm_a = _placemap("o/1:0", "o/1", n=6, seed=5)
    pm_b = _placemap("o/1:1", "o/1", n=6, seed=6)
    za = {ch: CT._normed(pm_a.readouts, ch) for ch in CHANNELS}
    zb = {ch: CT._normed(pm_b.readouts, ch) for ch in CHANNELS}
    pairs = [(k, k) for k in range(len(pm_a.places))]

    def _geoms(pm, weights, bearings):
        ids = pm.place_ids
        es = tuple(C.GeometryEdge(a=ids[k], b=ids[(k + 1) % len(ids)],
                                  kind="contour_collinear",
                                  weight=weights[k],
                                  bearing=bearings[k], distance=0.3,
                                  extra=(("turn_rad", 0.2), ("gap_n", 0.4)))
                   for k in range(len(ids)))
        return {ch: C.ChannelGeometry(channel=ch, view_id=pm.view_id,
                                      place_ids=ids,
                                      edges=es if ch == "BOUNDARY" else ())
                for ch in CHANNELS}
    n = len(pm_a.places)
    #: B edges alternate good (bearing agrees) and bad (bearing mismatches),
    #: so swapping which agreement gets the high salience weight changes
    #: the realised coupled topology mean, while geometry-only weights
    #: (same geometry on every edge) stay identical.
    ga = _geoms(pm_a, [0.8] * n, [0.0] * n)
    gb_bear = [0.0 if k % 2 == 0 else 1.0 for k in range(n)]
    gb_lo = _geoms(pm_b, [0.9 if k % 2 == 0 else 0.1 for k in range(n)],
                   gb_bear)
    gb_hi = _geoms(pm_b, [0.1 if k % 2 == 0 else 0.8 for k in range(n)],
                   gb_bear)
    #: coupled weights embed readout salience: changing B's edge weight
    #: changes the coupled topology score
    c_lo = COR._score(pairs, za, zb, pm_a, pm_b, ga, gb_lo,
                      edge_weight_mode="coupled")
    c_hi = COR._score(pairs, za, zb, pm_a, pm_b, ga, gb_hi,
                      edge_weight_mode="coupled")
    assert c_lo["topology"]["BOUNDARY"] != pytest.approx(
        c_hi["topology"]["BOUNDARY"], abs=1e-9)
    #: geometry_only weights come ONLY from geometry (decay * alignment):
    #: a readout-weight swap on the edge leaves them identical
    g_lo = COR._score(pairs, za, zb, pm_a, pm_b, ga, gb_lo,
                      edge_weight_mode="geometry_only")
    g_hi = COR._score(pairs, za, zb, pm_a, pm_b, ga, gb_hi,
                      edge_weight_mode="geometry_only")
    assert g_lo["topology"]["BOUNDARY"] == pytest.approx(
        g_hi["topology"]["BOUNDARY"], abs=1e-12)
    assert g_lo["edge_terms"]["BOUNDARY"]["extra"] == pytest.approx(1.0)
    #: geometry_only weight is independent of edge.weight and bounded
    e1 = ga["BOUNDARY"].edges[0]
    e2 = C.GeometryEdge(a=e1.a, b=e1.b, kind=e1.kind, weight=0.01,
                        bearing=e1.bearing, distance=e1.distance,
                        extra=e1.extra)
    w1 = CT.geometry_only_weight(e1)
    assert w1 == pytest.approx(CT.geometry_only_weight(e2))
    assert 0.0 < w1 <= 1.0
    #: distance decay: farther (bigger gap_n) is lighter
    e3 = C.GeometryEdge(a=e1.a, b=e1.b, kind=e1.kind, weight=e1.weight,
                        bearing=e1.bearing, distance=e1.distance,
                        extra=(("turn_rad", 0.2), ("gap_n", 2.0)))
    assert CT.geometry_only_weight(e3) < w1


def test_cache_build_tag_emit_mode_default_unchanged():
    import m70_cache as MC
    import m70_llr_fit as FIT
    import m70_dev_eval as DE
    assert MC._build_tag() == ""
    assert MC._build_tag(pool_mode="area") == \
        "region=;pool=area;frame=radial"
    assert MC._build_tag(emit_mode="hard") == ""
    assert MC._build_tag(emit_mode="top2") == \
        "region=;pool=point;frame=radial;emit=top2"
    assert MC._build_tag(pool_mode="area", frame_mode="polarity_gated",
                         emit_mode="top2") == \
        "region=;pool=area;frame=polarity_gated;emit=top2"
    with pytest.raises(ValueError, match="unknown emit_mode"):
        MC._build_tag(emit_mode="bogus")
    assert FIT.ABLATION_DEFAULTS["emit_mode"] == "hard"
    assert DE.CFG["emit_mode"] == "hard"
    assert FIT.ABLATION_DEFAULTS == DE.CFG
    cfg = FIT.parse_ablation(["--emit-mode", "top2"])
    assert cfg["emit_mode"] == "top2"
    with pytest.raises(SystemExit):
        FIT.parse_ablation(["--emit-mode", "bogus"])
