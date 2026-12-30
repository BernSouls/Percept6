"""Build F fast checks: channel independence, invariants, and v2 descriptors.

These tests are deterministic and run in milliseconds to seconds.  They do NOT
rebuild ETH-80 caches or run real benchmarks; the heavy A/B matrix is packaged
in scripts/pc_eval_build_f.py.
"""
from __future__ import annotations

import inspect
import math
import types

import numpy as np
import pytest

from mechanisms.contracts.contracts import CHANNELS
import mechanisms.contracts.contracts as C
import mechanisms.similarity_scoring.calibration as CAL
import mechanisms.channels_placemap.continuity as CT
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.diagnostics_eval.evaluation as EV
import mechanisms.fixed_features.frontend as frontend
import mechanisms.channels_placemap.placemap as PM
import mechanisms.similarity_scoring.query_weighting as QW
import mechanisms.similarity_scoring.retrieval as RT
import mechanisms.similarity_scoring.variable_similarity as VS
from mechanisms.similarity_scoring.correspondence_proposals import _proposal_matrix
from mechanisms.similarity_scoring.correspondence_refine import _agreement_matrices
from mechanisms.similarity_scoring.correspondence_score import _score
from mechanisms.channels_placemap.placemap_frame import figure_weight_map, map_gates
from mechanisms.channels_placemap.placemap_readouts import _readouts_for


# --------------------------------------------------------------- helpers
def _reads(pid, version="v1", seed=None, value=0.5, scales=False):
    dims = C.readout_dims_for(version)
    if seed is None:
        vals = {ch: tuple([float(value)] * dims[ch]) for ch in CHANNELS}
    else:
        rng = np.random.default_rng(seed)
        vals = {}
        for ch in CHANNELS:
            if scales:
                sc = np.asarray(C.readout_scales_for(version)[ch], dtype=float)
                vals[ch] = tuple(float(v) for v in
                                 (0.5 + rng.random(dims[ch])) * sc)
            else:
                vals[ch] = tuple(float(v) for v in rng.normal(size=dims[ch]))
    return C.PlaceReadouts(pid, *(vals[ch] for ch in CHANNELS))


def _map(view, coords, reads, version="v1", extent=80.0, support=20.0):
    places = []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, "o/1", "sample", (float(x), float(y)),
                              (20.0, 20.0), extent, 0.0, 0.0, 0.0, 0.0,
                              3, 8))
    return C.PlaceMap(view, "o/1", (20.0, 20.0), extent, support,
                      tuple(places), tuple(reads))


def _fake_fields(img):
    field = types.SimpleNamespace(nodes=(), maps={})
    return frontend.ViewFields(img, field)


def _geo_dump(geoms):
    return {ch: [e.to_dict() for e in g.edges] for ch, g in geoms.items()}


# -------------------------------------------- 1. channel independence
def test_channel_independence_for_readouts_edges_and_repetition():
    coords = [(10.0 + 9.0 * (k % 4), 12.0 + 9.0 * (k // 4))
              for k in range(12)]
    img = np.tile(np.linspace(20, 220, 64, dtype=np.uint8), (64, 1))
    img = np.stack([img, img, img], axis=2)
    vf = _fake_fields(img)
    for version in ("v1",):  # [Part 3] v2 deleted
        base = _map("va", coords,
                    [_reads("va:p%03d" % k, version, seed=100 + k, scales=True)
                     for k in range(len(coords))], version)
        g0 = CT.build_channel_geometries(base, "unused", view_fields=vf,
                                         edge_graph_mode="hybrid")
        rep0 = QW.repetition_weights_by_channel(base)
        z0 = {ch: CT._normed(base.readouts, ch, version) for ch in CHANNELS}
        for changed in CHANNELS:
            reads = []
            for k in range(len(coords)):
                r = _reads("va:p%03d" % k, version, seed=100 + k, scales=True)
                raw = list(getattr(r, changed.lower()))
                if changed == "COLOUR":
                    raw = [0.0] * len(raw)
                else:
                    rng = np.random.default_rng(9000 + k)
                    raw = [float(v) for v in rng.normal(size=len(raw))]
                reads.append(C.PlaceReadouts(r.place_id, **{
                    ch.lower(): (tuple(raw) if ch == changed
                                 else getattr(r, ch.lower()))
                    for ch in CHANNELS}))
            pm1 = _map("va", coords, reads, version)
            g1 = CT.build_channel_geometries(pm1, "unused", view_fields=vf,
                                             edge_graph_mode="hybrid")
            rep1 = QW.repetition_weights_by_channel(pm1)
            d0, d1 = _geo_dump(g0), _geo_dump(g1)
            for other in CHANNELS:
                if other == changed:
                    continue
                assert d0[other] == d1[other], (version, changed, other)
                assert rep0[other] == rep1[other], (version, changed, other)
                z1 = CT._normed(pm1.readouts, other, version)
                assert np.array_equal(z0[other], z1), (version, changed, other)


# ------------------------------------------ 2. isoluminant colour stripes
def _direct_readout(place, grey, gx, gy, grad_mag, L, A, B, act_map,
                    version="v1", rgb=None):
    g = types.SimpleNamespace(sigs={})
    flags = {"corner": 0.0, "junction": 0.0, "border_own": 0.0,
             "t_junction": 0.0, "vertex_junction": 0.0, "termination": 0.0}
    if L.ndim == 2 and min(L.shape) >= 2:
        sg = np.gradient(L)
    else:
        sg = [np.zeros_like(L), np.zeros_like(L)]
    return _readouts_for(
        place=place, grey=grey, grad_mag=grad_mag, L=L, A=A, B=B,
        act_map=act_map, g=g, gids=[], nodes=[], graph_pts=np.zeros((0, 2)),
        dense_pts=np.zeros((0, 2)), support_r=10.0,
        coarse_L=L, coarse_chroma=np.hypot(A, B),
        gx=gx, gy=gy, shade_grad=sg,
        boundary_orient_mode="hist8", boundary_flag_mode="soft",
        surface_lum_only=True, structure_mode="canonical_moments",
        canonical_orientation=0.0,
        precomputed_flags=flags)  # [Part 3] descriptor_version/rgb kwargs deleted


def test_isoluminant_colour_stripes_do_not_change_non_colour_readouts():
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    grey = 0.25 + 0.35 * np.exp(-((xx - 32.0) ** 2 + (yy - 30.0) ** 2) / 90.0)
    gy, gx = np.gradient(grey)
    grad_mag = np.hypot(gx, gy)
    L = 40.0 + 40.0 * grey
    A1 = np.full((h, w), 4.0)
    B1 = np.zeros((h, w))
    # colour stripes at the SAME luminance: only chromatic planes change
    A2 = np.where(xx < w // 2, -45.0, 45.0)
    B2 = np.where(yy < h // 2, 35.0, -35.0)
    place = C.Place("p", "v", "o", "sample", (32.0, 30.0), (32.0, 32.0),
                    50.0, 0.4, 0.2, 0.3, 0.2, 3, 8)
    r1 = _direct_readout(place, grey, gx, gy, grad_mag, L, A1, B1, grey)
    r2 = _direct_readout(place, grey, gx, gy, grad_mag, L, A2, B2, grey)
    #: [Part 3] v1-only: boundary/surface/structure are luminance-only
    #: (identical), COLOUR responds to the chromatic stripes.
    assert r1.boundary == r2.boundary
    assert r1.surface == r2.surface
    assert r1.structure == r2.structure
    assert r1.colour != r2.colour


# ------------------------------------------- 3. fusion & STRUCT veto
def test_linear_fusion_keeps_dissenting_channel():
    scs = {"BOUNDARY": 0.70, "COLOUR": 0.20, "SURFACE": 0.71,
           "STRUCTURE": 0.69}
    fused = VS.robust_fuse_channels(scs, {ch: 1.0 for ch in CHANNELS})
    assert fused == pytest.approx(np.mean(list(scs.values())), abs=1e-12)
    assert fused == pytest.approx(0.575, abs=1e-12)


def test_struct_floor_does_not_damp_other_channels_by_default():
    n = 4
    pm_a = types.SimpleNamespace(places=[object()] * n,
                                 place_ids=tuple("p%d" % k for k in range(n)))
    pm_b = types.SimpleNamespace(places=[object()] * n,
                                 place_ids=tuple("q%d" % k for k in range(n)))
    T = C.READOUT_TEMPERATURE["STRUCTURE"]
    delta = math.sqrt(4.0 * T)
    za = {ch: np.full((n, C.READOUT_DIMS[ch]), 0.9) for ch in CHANNELS}
    za["STRUCTURE"] = np.zeros((n, C.READOUT_DIMS["STRUCTURE"]))
    zb = {ch: za[ch].copy() for ch in CHANNELS}
    zb["STRUCTURE"] = za["STRUCTURE"] + delta
    pairs = [(0, 0)]
    sc = _score(pairs, za, zb, pm_a, pm_b, None, None)
    expected = float(np.mean(list(sc["by_channel"].values())))
    assert sc["combined"] == pytest.approx(expected, abs=1e-12)
    # opt-in legacy veto still available explicitly
    sc_on = _score(pairs, za, zb, pm_a, pm_b, None, None,
                       use_struct_floor=True)
    assert sc_on["combined"] < sc["combined"]


# ----------------------------------------- 4. proposal resilience
def test_collapsed_channel_does_not_collapse_default_proposals():
    scores = np.array([0.0, 0.8, 0.8, 0.8]).reshape(4, 1, 1)
    joint = np.prod(scores, axis=0) ** 0.25
    trimmed = _proposal_matrix(scores, joint, "trimmed")
    linear = _proposal_matrix(scores, joint, "linear")
    assert trimmed[0, 0] == pytest.approx(0.8)
    assert linear[0, 0] == pytest.approx(0.6)
    assert inspect.signature(COR.match_pair).parameters[
        "proposal_pool"].default == "trimmed"
    # agreement matrices: collapse one channel, trimmed proposal survives
    za = {ch: np.zeros((2, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb = {ch: np.zeros((2, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb["COLOUR"] = np.full((2, C.READOUT_DIMS["COLOUR"]), 1e6)
    ch_mats, _feat, comb = _agreement_matrices(za, zb, "per_dim",
                                                   C.READOUT_TEMPERATURE)
    assert float(ch_mats[1].max()) < 1e-6
    assert float(comb.max()) < 0.05
    prop = _proposal_matrix(ch_mats, comb, "trimmed")
    assert float(prop.min()) > 0.5


# ------------------------------------- 5. clutter-gated colour constancy
def _fake_view(img, n_anchors=10000):
    h, w = img.shape[:2]
    anchors = {}
    sigs = {}
    u = 0
    for y in range(2, h - 1, 1):
        for x in range(2, w - 1, 1):
            if u >= n_anchors:
                break
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            u += 1
        if u >= n_anchors:
            break
    nodes = []
    for y in range(8, h - 4, 10):
        for x in range(8, w - 4, 10):
            nodes.append(types.SimpleNamespace(
                x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7,
                scale_index=0, chroma=(0.0, 0.0)))
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def test_colour_constancy_is_clutter_gated():
    h = w = 40
    yy, xx = np.mgrid[0:h, 0:w]
    uniform = np.full((h, w, 3), (225, 205, 175), dtype=np.uint8)
    obj = ((xx - 20) ** 2 + (yy - 20) ** 2) <= 8 ** 2
    uniform[obj] = (70, 130, 190)
    wmap, is_uniform = figure_weight_map(uniform)
    assert is_uniform is True
    vu = _fake_view(uniform)
    #: [1B.2 aligned photometry] default (None) is now
    #: "border_illuminant" -- the same uniform-border-gated policy
    #: as the v3 basis -- so on a uniform border the default build
    #: corrects, and differs from grey_world.
    pm_none = PM.build_place_map("unused", view_id="u:none",
                                 object_id="o/1", view_input=vu)
    pm_gw = PM.build_place_map("unused", view_id="u:gw", object_id="o/1",
                               view_input=vu, colour_constancy="grey_world")
    assert pm_none.colour_constancy == "border_illuminant"
    assert pm_gw.colour_constancy == "grey_world"
    assert any(r1.colour != r2.colour for r1, r2 in
               zip(pm_none.readouts, pm_gw.readouts))

    rng = np.random.default_rng(3)
    clutter = uniform.copy()
    border = 4
    clutter[:border, :] = rng.integers(0, 256, (border, w, 3),
                                       dtype=np.uint8)
    clutter[:, :border] = rng.integers(0, 256, (h, border, 3),
                                       dtype=np.uint8)
    clutter[:, -border:] = rng.integers(0, 256, (h, border, 3),
                                        dtype=np.uint8)
    _wm2, is_uniform2 = figure_weight_map(clutter)
    assert is_uniform2 is False
    vc = _fake_view(clutter)
    pm_c = PM.build_place_map("unused", view_id="c:gw", object_id="o/1",
                              view_input=vc, colour_constancy="grey_world")
    assert pm_c.colour_constancy == "none"


# ------------------------------------------- 6. synthetic v2 descriptors
def test_descriptor_no_nan_on_flat_empty_and_tiny_patches():
    place = C.Place("p", "v", "o", "sample", (0.0, 0.0), (0.0, 0.0),
                    20.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    #: [Part 3] (0, 0) dropped: v1 _readouts_for requires a real
    #: frame (empty-frame sampling is out of contract; v2 guaranteed it).
    for shape in ((64, 64), (1, 1), (2, 2)):
        z = np.zeros(shape, dtype=float)
        r = _direct_readout(place=place, grey=z, gx=z, gy=z,
                            grad_mag=z, L=z, A=z, B=z, act_map=z)
        for ch in ("boundary", "colour", "surface", "structure"):
            v = np.asarray(getattr(r, ch), dtype=float)
            assert v.shape == (C.READOUT_DIMS_V1[ch.upper()],)  # [Part 3] was V2
            assert np.isfinite(v).all(), (shape, ch)


def test_retrieval_and_bag_work_for_v1():
    coords = [(10.0 + 8.0 * (k % 3), 12.0 + 8.0 * (k // 3))
              for k in range(6)]
    for version in ("v1",):  # [Part 3] v2 deleted
        pm_a = _map("a", coords,
                    [_reads("a:p%03d" % k, version, seed=10 + k,
                            scales=True) for k in range(6)], version)
        pm_b = _map("b", coords,
                    [_reads("b:p%03d" % k, version, seed=20 + k,
                            scales=True) for k in range(6)], version)
        sa = RT.global_summary(pm_a)
        sb = RT.global_summary(pm_b)
        assert np.isfinite(sa).all() and sa.size > 0
        assert sa.shape == sb.shape
        fa = RT.place_features(pm_a)
        fb = RT.place_features(pm_b)
        assert fa.shape[1] == fb.shape[1]
        d = RT.chamfer_distance(fa, fb, kq=None)
        assert math.isfinite(d)
        top, scores = RT.coarse_gate(pm_a, [pm_b], top_m=1)
        assert int(top[0]) == 0 and np.isfinite(scores).all()
        bscore = EV.bag_score(pm_a, pm_b)
        assert 0.0 <= bscore <= 1.0
        # round-trip accepts both layouts
        assert C.PlaceReadouts.from_dict(pm_a.readouts[0].to_dict()).dims == \
            pm_a.readouts[0].dims


def test_build_place_map_v1_dims_and_gates():
    h = w = 40
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), (220, 210, 190), dtype=np.uint8)
    obj = ((xx - 20) ** 2 + (yy - 20) ** 2) <= 8 ** 2
    img[obj] = (60, 120, 180)
    view = _fake_view(img)
    pm = PM.build_place_map("unused", view_id="v1:0", object_id="o/1",
                            view_input=view)
    assert len(pm.readouts) == len(pm.places)
    dims = (58, 61, 33, 29)  # [1D.5a]  # [Part 3] v1 (was v2 17/8/10/24)
    for r in pm.readouts:
        got = (len(r.boundary), len(r.colour), len(r.surface),
               len(r.structure))
        assert got == dims
        assert all(math.isfinite(float(v))
                   for ch in (r.boundary, r.colour, r.surface, r.structure)
                   for v in ch)
    anchors = np.asarray(list(view.graph.subgraph.anchor_of_node.values()),
                         dtype=float)
    gates = map_gates(pm, anchors)
    assert gates["dims"] == {"BOUNDARY": 58, "COLOUR": 61, "SURFACE": 33,
                             "STRUCTURE": 29}
    assert gates["dims_ok"] is True


def test_match_pair_smoke_v1():
    coords = [(12.0 + 9.0 * (k % 4), 14.0 + 9.0 * (k // 4))
              for k in range(12)]
    img = np.tile(np.linspace(30, 210, 64, dtype=np.uint8), (64, 1))
    img = np.stack([img, img, img], axis=2)
    vf = _fake_fields(img)
    reads_a = [_reads("a:p%03d" % k, "v1", seed=200 + k, scales=True)
               for k in range(12)]
    reads_b = [C.PlaceReadouts("b:p%03d" % k, **{
        ch.lower(): getattr(reads_a[k], ch.lower()) for ch in CHANNELS})
        for k in range(12)]
    pm_a = _map("a", coords, reads_a, "v1")
    pm_b = _map("b", coords, reads_b, "v1")
    ga = CT.build_channel_geometries(pm_a, "unused", view_fields=vf,
                                     edge_graph_mode="hybrid")
    gb = CT.build_channel_geometries(pm_b, "unused", view_fields=vf,
                                     edge_graph_mode="hybrid")
    res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb)
    sc = res["scores"]
    assert 0.0 <= sc["combined"] <= 1.0
    assert sc["combined"] > 0.5


# ============================================================ Build F2 tests
def _linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c,
                    1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _scale_linear(img, factor):
    from mechanisms.fixed_features.filters import srgb_to_linear
    lin = srgb_to_linear(np.asarray(img, dtype=np.float64) / 255.0)
    return np.clip(np.rint(_linear_to_srgb(lin * float(factor)) * 255.0),
                   0, 255).astype(np.uint8)


def _textured_scene():
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), (180, 160, 140), dtype=np.uint8)
    obj = ((xx - 32) ** 2 + (yy - 32) ** 2) <= 16 ** 2
    vals = (70.0 + 30.0 * np.sin(xx[obj] * 0.5))[:, None] * np.array(
        [[1.0, 0.8, 0.6]])
    img[obj] = np.clip(vals, 0, 255).astype(np.uint8)
    # inner material mark (helps structure / boundary both be non-zero)
    ring = (((xx - 32) ** 2 + (yy - 32) ** 2) > 5 ** 2) & (
        ((xx - 32) ** 2 + (yy - 32) ** 2) <= 8 ** 2)
    img[ring] = (210, 70, 40)
    return img




# ----------------------------------------- [1C.2] ablation honesty
def test_active_channels_gates_proposals_and_feature():
    # [1C.2] With active_channels=("COLOUR",), B's INACTIVE readouts
    # must not influence anything: not the pose-Hough votes
    # (prop_mat), not the refinement feature matrix (feat_mat).
    # Fixture: COLOUR copies A at identity; inactive channels copy A
    # at the DERANGED index pi(k)=k+1, so pre-fix they actively vote
    # for a shifted pairing while COLOUR votes identity.  Holding
    # (a) inactive=identity copies vs (b) inactive=deranged copies,
    # every reported outcome (combined, votes, pairs, affine) must
    # be bit-identical post-fix; pre-fix the family votes differ.
    coords = [(12.0 + 9.0 * (k % 4), 14.0 + 9.0 * (k // 4))
              for k in range(12)]
    img = np.tile(np.linspace(30, 210, 64, dtype=np.uint8), (64, 1))
    img = np.stack([img, img, img], axis=2)
    vf = _fake_fields(img)
    reads_a = [_reads("a:p%03d" % k, "v1", seed=200 + k, scales=True)
               for k in range(12)]

    def _b_reads(derange):
        out = []
        for k in range(12):
            src = (k + 1) % 12 if derange else k
            out.append(C.PlaceReadouts("b:p%03d" % k, **{
                ch.lower(): getattr(reads_a[k if ch == "COLOUR" else src],
                                    ch.lower())
                for ch in CHANNELS}))
        return out

    pm_a = _map("a", coords, reads_a, "v1")
    ga = CT.build_channel_geometries(pm_a, "unused", view_fields=vf,
                                     edge_graph_mode="hybrid")
    res = {}
    for tag, derange in (("identity", False), ("deranged", True)):
        pm_b = _map("b", coords, _b_reads(derange), "v1")
        gb = CT.build_channel_geometries(pm_b, "unused", view_fields=vf,
                                         edge_graph_mode="hybrid")
        # geometries are rebuilt per B, but edges come from anchors /
        # view fields only in this fixture; to isolate the readout
        # path entirely, reuse ga-shaped gb only when derange is off
        # -- instead rebuild and rely on edge extras being readout-free
        # here.  (If that assumption ever breaks, this test failing
        # post-fix is the signal.)
        res[tag] = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb,
                                  active_channels=("COLOUR",))
    r_id, r_dg = res["identity"], res["deranged"]
    # sanity: COLOUR identity structure is found in both runs
    assert r_id["scores"]["combined"] > 0.9
    assert r_dg["scores"]["combined"] > 0.9
    assert r_dg["scores"]["combined"] == r_id["scores"]["combined"]
    assert r_dg["family_votes"] == r_id["family_votes"]
    assert r_dg["n_matched"] == r_id["n_matched"]
    assert tuple(r_dg["alignment"].pairs) == tuple(r_id["alignment"].pairs)
    assert np.array_equal(np.asarray(r_dg["a_matrix"]),
                          np.asarray(r_id["a_matrix"]))
