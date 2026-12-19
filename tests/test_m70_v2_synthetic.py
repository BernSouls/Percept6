"""M70 v2 synthetic tests (no ETH-80 required).

Covers: variable similarity (bounded, shrunk, neutral, modulated, monotone),
per-channel voting + conflict, robust affine refinement + shear bound, soft
edge compatibility, co-presence signal, geometry_only edge weights, signed
border ownership, fovea region isolation, OFF fail-closed, digest coverage.
"""
from __future__ import annotations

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
        assert 0.0 <= VS.modulate_similarity(0.5, float(conf), pm) <= 1.0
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
    assert VS.edge_similarity(t, t, p) == pytest.approx(1.0)
    low = dict(t, co_present_frac=0.0)
    high = dict(t, co_present_frac=1.0)
    assert VS.edge_similarity(low, low, p) < VS.edge_similarity(high, high, p)
    #: out-of-range terms are clipped, never NaN/Inf
    weird = dict(t, bearing=5.0, distance_ratio=-3.0)
    v = VS.edge_similarity(weird, weird, p)
    assert math.isfinite(v) and 0.0 <= v <= 1.0


# ------------------------------------------------------ per-channel voting
def test_vote_conflict_metric_behaves_sensibly():
    key_a, key_b = (1, 0, 0), (2, 0, 0)
    agree = {ch: key_a for ch in CHANNELS}
    assert COR._vote_conflict(agree, key_a) == 0.0
    conflict = {ch: (key_a if i < 2 else key_b)
                for i, ch in enumerate(CHANNELS)}
    assert COR._vote_conflict(conflict, key_a) == pytest.approx(0.5)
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
        VS.edge_similarity({}, {}, None)                     # type: ignore[arg-type]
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
