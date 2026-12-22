"""[v2 Batch3] End-to-end synthetic harness (NO ETH-80 required).

Part A builds a tiny deterministic image corpus in tmp_path and runs the real
image chain: build_place_map (point/area x radial/polarity_gated) ->
build_channel_geometries (hard/top2) -> match_pair (every ablation knob,
including a learned_static profile with vsim_mode=structure_modulated).

Part B runs the tooling chain on fast synthetic PlaceMap fixtures through
m70_fit_vsim (node + edge params + LOO-21 + res16_unseen), m70_llr_fit (raw
and vsim profiles to separate --out paths + --verify), m70_dev_eval (partial
resume, tag mismatch rejection, feature_source mismatch failure, --out),
and m70_compare_arms.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parameters as P                                             # noqa: E402
from matching.m70 import CHANNELS, contracts as C                  # noqa: E402
from matching.m70 import calibration as CAL                        # noqa: E402
from matching.m70 import continuity as CT                          # noqa: E402
from matching.m70 import correspondence as COR                     # noqa: E402
from matching.m70 import placemap as PM                            # noqa: E402
from matching.m70 import variable_similarity as VS                 # noqa: E402


def _syn_place(pid, x, y, view_id, object_id):
    cx, cy = 50.0, 50.0
    return C.Place(place_id=pid, view_id=view_id, object_id=object_id,
                   landmark="sample", anchor=(x, y), centroid=(cx, cy),
                   extent=100.0, frame_angle=0.0,
                   r_norm=math.hypot(x - cx, y - cy) / 100.0,
                   theta=math.atan2(y - cy, x - cx) % (2 * math.pi),
                   curvature_norm=0.0, n_rings=3, n_sectors=8)


def _syn_readouts(pid, rng):
    d = C.READOUT_DIMS
    return C.PlaceReadouts(
        place_id=pid,
        boundary=tuple(float(v) for v in rng.normal(size=d["BOUNDARY"])),
        colour=tuple(float(v) for v in rng.normal(size=d["COLOUR"])),
        surface=tuple(float(v) for v in rng.normal(size=d["SURFACE"])),
        structure=tuple(float(v) for v in rng.normal(size=d["STRUCTURE"])))


def _syn_map(key, object_id=None, n=6, seed_extra=None):
    """Fast deterministic synthetic PlaceMap (same pattern as unit tests)."""
    view_id = key
    object_id = object_id or key.split(":")[0]
    h = hashlib.sha1((key + "|" + str(seed_extra)).encode()).digest()
    seed = int.from_bytes(h[:4], "little")
    rng = np.random.default_rng(seed)
    places, reads = [], []
    ox, oy = float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3))
    for k in range(n):
        x = 50.0 + ox + 20.0 * math.cos(2 * math.pi * k / n)
        y = 50.0 + oy + 20.0 * math.sin(2 * math.pi * k / n)
        pid = "%s:p%03d" % (view_id, k)
        places.append(_syn_place(pid, x, y, view_id, object_id))
        reads.append(_syn_readouts(pid, rng))
    return C.PlaceMap(view_id=view_id, object_id=object_id,
                      centroid=(50.0 + ox, 50.0 + oy), extent=100.0,
                      support_radius=12.5, places=tuple(places),
                      readouts=tuple(reads))


def _syn_geoms(pm):
    ids = pm.place_ids
    es = tuple(C.GeometryEdge(a=ids[k], b=ids[(k + 1) % len(ids)],
                              kind="contour_collinear", weight=0.8,
                              bearing=0.0, distance=0.2,
                              extra=(("gap_n", 0.5), ("turn_rad", 0.1)))
               for k in range(len(ids)))
    return {ch: C.ChannelGeometry(channel=ch, view_id=pm.view_id,
                                  place_ids=ids,
                                  edges=es if ch == "BOUNDARY" else ())
            for ch in CHANNELS}


# ------------------------------------------------------- Part A: real images
def test_e2e_synthetic_image_chain(tmp_path):
    cv2 = pytest.importorskip("cv2")
    imgs = tmp_path / "corpus"
    imgs.mkdir()

    def _make(name, color, shape, angle, bg):
        img = np.full((32, 32, 3), bg, dtype=np.uint8)
        if shape == "circle":
            cv2.circle(img, (16, 16), 9, color, -1)
        else:
            pts = cv2.boxPoints(((16, 16), (17, 15), angle)).astype(np.int32)
            cv2.fillConvexPoly(img, pts, color)
        p = imgs / name
        cv2.imwrite(str(p), img)
        return str(p)

    a0 = _make("a_090.png", (200, 40, 40), "circle", 0, (30, 30, 30))
    a1 = _make("a_000.png", (190, 50, 40), "circle", 0, (30, 60, 90))
    b0 = _make("b_090.png", (40, 60, 200), "tri", 20, (30, 30, 30))
    b1 = _make("b_000.png", (40, 60, 190), "tri", 40, (60, 30, 30))

    #: build_place_map: point & area, radial & polarity_gated
    maps = {}
    for pool, frame in (("point", "radial"), ("area", "polarity_gated")):
        for tag, path, vid, oid in (
                ("a0", a0, "a/1:090-022", "a/1"),
                ("a1", a1, "a/1:000-000", "a/1"),
                ("b0", b0, "b/1:090-022", "b/1"),
                ("b1", b1, "b/1:000-000", "b/1")):
            pm = PM.build_place_map(path, view_id=vid, object_id=oid,
                                    pool_mode=pool, frame_mode=frame)
            assert len(pm.places) > 0
            #: [v2.1] new readout dims + finite signed curvature + coarse dims
            r0 = pm.readouts[0]
            d = C.READOUT_DIMS
            assert len(r0.boundary) == d["BOUNDARY"] == 39
            assert len(r0.colour) == d["COLOUR"] == 57
            assert len(r0.surface) == d["SURFACE"] == 33
            assert len(r0.structure) == d["STRUCTURE"] == 7
            assert all(math.isfinite(v) for v in r0.boundary[30:39])
            assert all(math.isfinite(v) for v in r0.surface[30:33])
            assert all(math.isfinite(p.curvature_norm) for p in pm.places)
            maps[(pool, frame, tag)] = (pm, path)
    #: build_channel_geometries: hard & top2
    geoms = {}
    for tag in ("a0", "a1", "b0", "b1"):
        pm, path = maps[("point", "radial", tag)]
        g_hard = CT.build_channel_geometries(pm, path, emit_mode="hard")
        for ch in CHANNELS:
            assert len(g_hard[ch].edges) <= len(pm.places) * CT.TOP_K
            #: [v2.1] every edge carries the reciprocity flag, matching a
            #: reverse edge of the SAME channel AND SAME kind
            by_key = {(e.a, e.b, e.kind) for e in g_hard[ch].edges}
            for e in g_hard[ch].edges:
                ex = dict(e.extra)
                assert "reciprocal" in ex and ex["reciprocal"] in (0.0, 1.0)
                want = 1.0 if (e.b, e.a, e.kind) in by_key else 0.0
                assert ex["reciprocal"] == want
        geoms[("hard", tag)] = g_hard
    for tag in ("a0", "b0"):
        pm, path = maps[("point", "radial", tag)]
        g_top2 = CT.build_channel_geometries(pm, path, emit_mode="top2")
        geoms[("top2", tag)] = g_top2
        #: top2 caps each kind at 2 per source and still <= TOP_K per source
        assert len(g_top2["BOUNDARY"].edges) > 0

    #: match_pair: every ablation knob + learned_static profile run with
    #: vsim_mode=structure_modulated (explicit mode must win over profile)
    pm_a = maps[("point", "radial", "a0")][0]
    pm_b = maps[("point", "radial", "a1")][0]
    ga = geoms[("hard", "a0")]
    gb = geoms[("hard", "a1")]
    base_params = VS.default_params()
    prof_params = VS.VariableSimilarity(
        weights=base_params.weights, tolerances=base_params.tolerances,
        edge_weights=base_params.edge_weights,
        edge_tolerances=base_params.edge_tolerances,
        channel_weights=base_params.channel_weights, mode="learned_static",
        structure_gain=0.25)
    arms = [
        dict(),
        dict(kernel_mode="legacy"),
        dict(vote_mode="per_channel"),
        dict(edge_weight_mode="geometry_only"),
        dict(kind_mode="soft"),
        dict(refine_mode="ls"),
        dict(vsim=prof_params, vsim_mode="learned_static"),
        dict(vsim=prof_params, vsim_mode="structure_modulated"),
    ]
    for kw in arms:
        res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb, **kw)
        sc = res["scores"]
        assert 0.0 <= sc["combined"] <= 1.0
        assert 0.0 <= sc["coverage"] <= 1.0
        if kw.get("vsim_mode") == "structure_modulated":
            assert sc["modulated"] is True
            for k in ("vsim_node", "vsim_node_mod", "vsim_edge"):
                assert k in sc
            assert sc["vsim_node_mod"] != pytest.approx(sc["vsim_node"],
                                                        abs=1e-9)
    #: emit top2 graph usable in match_pair; area/polarity_gated maps usable
    res_top = COR.match_pair(pm_a, pm_b, geoms_a=geoms[("top2", "a0")],
                             geoms_b=gb)
    assert res_top["scores"]["combined"] >= 0.0
    pm_aa = maps[("area", "polarity_gated", "a0")][0]
    pm_ab = maps[("area", "polarity_gated", "a1")][0]
    res_area = COR.match_pair(pm_aa, pm_ab)
    assert 0.0 <= res_area["scores"]["combined"] <= 1.0


# ------------------------------------------------- Part B: full tooling chain
