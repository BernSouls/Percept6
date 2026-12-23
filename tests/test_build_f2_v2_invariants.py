"""Build F2 fast v2 invariants: border illuminant, scale separation, flags,
vote mode, and calibrated PAVA hooks (seconds, no ETH-80 sweeps)."""
from __future__ import annotations

import inspect
import math
import types

import numpy as np
import pytest

from matching.m70 import CHANNELS, contracts as C
from matching.m70 import calibration as CAL
from matching.m70 import continuity as CT
from matching.m70 import correspondence as COR
from matching.m70 import frontend
from matching.m70 import placemap as PM
from matching.m70 import recognition as REC


def _reads(pid, version="v2", seed=None, value=0.5, scales=False):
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


def _map(view, coords, reads, version="v2", extent=80.0, support=20.0):
    places = []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, "o/1", "sample", (float(x), float(y)),
                              (20.0, 20.0), extent, 0.0, 0.0, 0.0, 0.0,
                              3, 8))
    return C.PlaceMap(view, "o/1", (20.0, 20.0), extent, support,
                      tuple(places), tuple(reads))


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


def _textured_scene():
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), (180, 160, 140), dtype=np.uint8)
    obj = ((xx - 32) ** 2 + (yy - 32) ** 2) <= 16 ** 2
    vals = (70.0 + 30.0 * np.sin(xx[obj] * 0.5))[:, None] * np.array(
        [[1.0, 0.8, 0.6]])
    img[obj] = np.clip(vals, 0, 255).astype(np.uint8)
    ring = (((xx - 32) ** 2 + (yy - 32) ** 2) > 5 ** 2) & (
        ((xx - 32) ** 2 + (yy - 32) ** 2) <= 8 ** 2)
    img[ring] = (210, 70, 40)
    return img


def test_v2_border_illuminant_beats_grey_world_and_clutter_abstains():
    h = w = 80
    yy, xx = np.mgrid[0:h, 0:w]
    scene = np.full((h, w, 3), (150, 150, 150), dtype=np.uint8)
    obj = ((xx - 40) ** 2 + (yy - 40) ** 2) <= 26 ** 2
    scene[obj] = (200, 30, 30)
    warm = np.clip(scene.astype(np.float64) * np.array([1.3, 1.0, 0.7]),
                   0, 255).astype(np.uint8)
    _L0, A0, B0 = PM.colour_fields(scene, "none")
    _L1, A1, B1 = PM.colour_fields(warm, "border_illuminant")
    _L2, A2, B2 = PM.colour_fields(warm, "grey_world")
    err_border = float(np.hypot(A1[5, 5] - A0[5, 5], B1[5, 5] - B0[5, 5]))
    err_grey = float(np.hypot(A2[5, 5] - A0[5, 5], B2[5, 5] - B0[5, 5]))
    assert err_border < 0.5 * err_grey
    err_border_obj = float(np.hypot(A1[40, 40] - A0[40, 40],
                                    B1[40, 40] - B0[40, 40]))
    err_grey_obj = float(np.hypot(A2[40, 40] - A0[40, 40],
                                  B2[40, 40] - B0[40, 40]))
    assert err_border_obj < err_grey_obj
    rng = np.random.default_rng(1)
    clutter = warm.copy()
    b = 4
    clutter[:b] = rng.integers(0, 256, (b, w, 3), dtype=np.uint8)
    clutter[:, :b] = rng.integers(0, 256, (h, b, 3), dtype=np.uint8)
    clutter[:, -b:] = rng.integers(0, 256, (h, b, 3), dtype=np.uint8)
    clutter[-b:] = rng.integers(0, 256, (b, w, 3), dtype=np.uint8)
    pm = PM.build_place_map("unused", view_id="clut", object_id="o/1",
                            view_input=_fake_view(clutter),
                            descriptor_version="v2")
    assert pm.colour_constancy == "none"
    pm_u = PM.build_place_map("unused", view_id="uni", object_id="o/1",
                              view_input=_fake_view(warm),
                              descriptor_version="v2")
    assert pm_u.colour_constancy == "border_illuminant"


def test_v2_scale_separation_structure_ignores_local_disk():
    from perception.filters import linear_grey
    base = _textured_scene()
    grey = linear_grey(base)
    place = C.Place("p", "v", "o", "sample", (32.0, 32.0), (32.0, 32.0),
                    50.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    L = 40.0 + 40.0 * grey
    A = 12.0 * np.sin(np.arange(64)[None, :] * 0.2) * np.ones((64, 1))
    B = 11.0 * np.cos(np.arange(64)[:, None] * 0.2) * np.ones((1, 64))
    r0 = PM._readouts_v2_for(
        place=place, grey=grey, grad_mag=np.hypot(*np.gradient(grey)),
        L=L, A=A, B=B, support_r=10.0, rgb=base)
    assert float(np.sum(r0.structure)) == pytest.approx(1.0, abs=1e-6)
    yy, xx = np.mgrid[0:64, 0:64]
    inside = ((xx - 32.0) ** 2 + (yy - 32.0) ** 2) <= 10.0 ** 2
    img2 = base.copy()
    img2[inside] = (20, 230, 50)
    grey2 = linear_grey(img2)
    r1 = PM._readouts_v2_for(
        place=place, grey=grey2, grad_mag=np.hypot(*np.gradient(grey2)),
        L=L, A=A, B=B, support_r=10.0, rgb=img2)
    assert np.asarray(r1.structure) == pytest.approx(
        np.asarray(r0.structure), abs=1e-10)
    assert np.asarray(r1.boundary) != pytest.approx(
        np.asarray(r0.boundary), abs=1e-6)
    assert np.asarray(r1.structure).shape == (24,)


def test_v2_edge_flags_populated_and_chroma_only_colour_edges():
    coords = [(10.0 + 9.0 * (k % 3), 12.0 + 9.0 * (k // 3))
              for k in range(6)]
    img = _textured_scene()
    vf = frontend.ViewFields(img, types.SimpleNamespace(nodes=(), maps={}))
    reads = [_reads("v:p%03d" % k, "v2", seed=300 + k, scales=True)
             for k in range(6)]
    places = []
    for k, (x, y) in enumerate(coords):
        flags = (("corner", 0.0), ("junction", 0.0),
                 ("border_own", 0.0), ("t_junction", 0.0),
                 ("vertex_junction", 0.0), ("termination", 0.0))
        if k == 0:
            flags = (("corner", 0.2), ("junction", 0.9),
                     ("border_own", 0.55), ("t_junction", 0.8),
                     ("vertex_junction", 0.7), ("termination", 0.6))
        places.append(C.Place("v:p%03d" % k, "v", "o/1", "sample",
                              (float(x), float(y)), (20.0, 20.0), 60.0,
                              0.0, 0.0, 0.0, 0.0, 3, 8,
                              edge_flags=flags))
    pm = C.PlaceMap("v", "o/1", (20.0, 20.0), 60.0, 20.0,
                    tuple(places), tuple(reads))
    geoms = CT.build_channel_geometries(pm, "unused", view_fields=vf,
                                        edge_graph_mode="hybrid")
    bs = [dict(e.extra) for e in geoms["BOUNDARY"].edges]
    assert bs
    for key in ("t_junction", "vertex_junction", "termination", "border_own"):
        assert all(key in d for d in bs)
    assert max(d["t_junction"] for d in bs) == pytest.approx(0.8)
    assert max(d["vertex_junction"] for d in bs) == pytest.approx(0.7)
    assert max(d["termination"] for d in bs) == pytest.approx(0.6)
    assert max(d["border_own"] for d in bs) == pytest.approx(0.55)
    out = []
    labs = np.array([[10.0, 20.0], [-30.0, 40.0]])
    anchors = np.array([[0.0, 0.0], [5.0, 0.0]])
    z8 = np.zeros((8, 8))
    CT._emit_colour(out, 0, 1, 0.5, 0.0, 1.0, anchors, labs,
                    z8, z8, z8, np.zeros((2, 2)), 0.1, chroma_only=True)
    assert out and out[0][3] == "contrast_step"
    ex = dict(out[0][6])
    assert "d_l" not in ex
    assert ex["chroma_only"] == 1.0
    for e in geoms["COLOUR"].edges:
        d = dict(e.extra)
        if "d_l" in d:
            assert d["d_l"] > 0.0
    d = pm.places[0].to_dict()
    assert "edge_flags" in d
    assert C.Place.from_dict(d).edge_flags == pm.places[0].edge_flags
    v1p = C.Place("p", "v", "o", "sample", (1.0, 1.0), (1.0, 1.0), 10.0,
                  0.0, 0.0, 0.0, 0.0, 3, 8)
    assert "edge_flags" not in v1p.to_dict()


def test_vote_mode_default_per_channel_and_vote_conflict():
    assert inspect.signature(COR.match_pair).parameters[
        "vote_mode"].default == "per_channel"
    assert inspect.signature(REC.match_views).parameters[
        "vote_mode"].default == "per_channel"
    coords = [(12.0 + 9.0 * (k % 4), 14.0 + 9.0 * (k // 4))
              for k in range(12)]
    img = _textured_scene()
    vf = frontend.ViewFields(img, types.SimpleNamespace(nodes=(), maps={}))
    ra = [_reads("a:p%03d" % k, "v2", seed=400 + k, scales=True)
          for k in range(12)]
    rb = [C.PlaceReadouts("b:p%03d" % k, *[getattr(ra[k], ch.lower())
                                          for ch in CHANNELS])
          for k in range(12)]
    pm_a = _map("a", coords, ra, "v2")
    pm_b = _map("b", coords, rb, "v2")
    ga = CT.build_channel_geometries(pm_a, "unused", view_fields=vf)
    gb = CT.build_channel_geometries(pm_b, "unused", view_fields=vf)
    res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb)
    assert res["vote_mode"] == "per_channel"
    assert res["vote_conflict"] is not None
    assert 0.0 <= float(res["vote_conflict"]) <= 1.0


def test_pava_coverage_and_dustbin_llr_hooks():
    cov = CAL.LLRCurve("COVERAGE", "score", (0.0, 0.5, 1.0),
                       (0.0, 1.0), (1, 1), 0.0)
    dust = CAL.LLRCurve("DUSTBIN", "quality", (0.0, 0.5, 1.0),
                        (-2.0, 0.5), (1, 1), 0.0)
    profile = CAL.CalibratedLLRProfile(cov, dust)
    n = 6
    pm_a = types.SimpleNamespace(places=[object()] * n,
                                 place_ids=tuple("p%d" % k for k in range(n)))
    pm_b = types.SimpleNamespace(places=[object()] * n,
                                 place_ids=tuple("q%d" % k for k in range(n)))
    za = {ch: np.full((n, C.READOUT_DIMS[ch]), 0.5) for ch in CHANNELS}
    zb = {ch: za[ch].copy() for ch in CHANNELS}
    pairs = [(0, 0), (1, 1), (2, 2)]
    base = COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                      coverage_mode="separate")
    got = COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                     coverage_llr=cov)
    assert got["coverage_llr_applied"] is True
    assert got["coverage_base"] == pytest.approx(base["combined"], abs=1e-12)
    p0 = min(max(base["combined"], 1e-6), 1.0 - 1e-6)
    want = 1.0 / (1.0 + math.exp(-(math.log(p0 / (1.0 - p0))
                                   + cov.score(base["coverage"]))))
    assert got["combined"] == pytest.approx(want, abs=1e-9)
    pm_map = _map("a", [(10 + 8 * (k % 3), 12 + 8 * (k // 3))
                        for k in range(n)],
                  [_reads("a:p%03d" % k, "v1", value=0.5)
                   for k in range(n)], "v1")
    pm_map_b = _map("b", [(10 + 8 * (k % 3), 12 + 8 * (k // 3))
                          for k in range(n)],
                    [_reads("b:p%03d" % k, "v1", value=0.5)
                     for k in range(n)], "v1")
    res = COR.match_pair(pm_map, pm_map_b, llr_profile=profile)
    assert res["c_out"] == 0.0
    assert res["dustbin_llr"] is True
    assert res["coverage_llr"] is True
    assert res["llr_profile"] is True
    vals, labels, oa, ob = [], [], [], []
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            same = (i // 4) == (j // 4)
            vals.append(0.2 + 0.5 * (i % 4) / 3.0 + (0.1 if same else 0.0))
            labels.append(bool(same))
            oa.append("obj%d" % i)
            ob.append("obj%d" % j)
    c1 = CAL.fit_coverage_llr(vals, labels, oa, ob)
    c2 = CAL.fit_dustbin_llr(vals, labels, oa, ob)
    for c in (c1, c2):
        assert len(c.llr) >= 2
        assert all(c.llr[k] <= c.llr[k + 1] + 1e-9
                   for k in range(len(c.llr) - 1))
