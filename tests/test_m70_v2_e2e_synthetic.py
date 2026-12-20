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
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                             # noqa: E402
from matching.m70 import CHANNELS, contracts as C                  # noqa: E402
from matching.m70 import calibration as CAL                        # noqa: E402
from matching.m70 import continuity as CT                          # noqa: E402
from matching.m70 import correspondence as COR                     # noqa: E402
from matching.m70 import placemap as PM                            # noqa: E402
from matching.m70 import variable_similarity as VS                 # noqa: E402


@pytest.fixture(autouse=True)
def _m70_on():
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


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
            assert len(r0.structure) == d["STRUCTURE"] == 5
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
def test_e2e_tools_chain(tmp_path, monkeypatch, capsys):
    import m70_cache as MC
    import m58_labels as LB
    import m70_fit_vsim as FV
    import m70_llr_fit as FIT
    import m70_dev_eval as DE
    import m70_compare_arms as CA

    #: [v2.1 audit] DE.main mutates module-level CFG in place; restore it
    #: after this test so later tests keep seeing the shipped CLI defaults.
    monkeypatch.setattr(DE, "CFG", dict(DE.CFG))
    monkeypatch.setattr(FIT, "ABLATION_DEFAULTS", dict(FIT.ABLATION_DEFAULTS))

    #: synthetic object names never hit the real ETH-80 path helper
    monkeypatch.setattr(LB, "image_path",
                        lambda corpus, key, view=None:
                        "%s-%s.png" % (key, view))
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(MC, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(MC, "TMPDIR", str(tmp_path), raising=False)

    def stub_load_map(img_path, view_id, object_id, *, region=None,
                      pool_mode="point", frame_mode="radial", **kw):
        if not P.MATCH_M70_ENABLED:
            raise RuntimeError("m70 disabled")
        return _syn_map(view_id, object_id=object_id,
                        seed_extra="%s|%s" % (pool_mode, frame_mode))

    def stub_load_geoms(img_path, view_id, object_id, *, region=None,
                        pool_mode="point", frame_mode="radial",
                        emit_mode="hard", **kw):
        pm = stub_load_map(img_path, view_id, object_id,
                           pool_mode=pool_mode, frame_mode=frame_mode)
        return pm, _syn_geoms(pm)

    monkeypatch.setattr(MC, "load_map", stub_load_map)
    monkeypatch.setattr(MC, "load_geoms", stub_load_geoms)

    fit_objs = ["synth/o%02d" % i for i in range(32)]
    unseens = ["unseen/o%02d" % i for i in range(16)]
    res16_names = fit_objs[:16] + unseens
    monkeypatch.setattr(FIT, "ROOT", tmp_path)
    monkeypatch.setattr(FIT, "fit_objects", lambda: list(fit_objs))
    monkeypatch.setattr(FIT, "res16_objects", lambda: list(res16_names))
    V2 = ("090-022", "000-000")
    monkeypatch.setattr(FIT, "VIEWS", V2)
    monkeypatch.setattr(CAL, "LOO_OBJECTS", tuple(fit_objs[:8]))

    def same_pairs(objs):
        return [(o, V2[0], o, V2[1]) for o in objs[:8]]

    def cross_pairs(objs, rng):
        pool = list(objs)[:8]
        if len(pool) < 2:
            return []
        out = []
        for i in range(min(len(pool), 8)):
            for s in (1, 2):
                a = pool[i]
                b = pool[(i + s) % len(pool)]
                out.append(tuple(sorted([(a, V2[0]), (b, V2[1])])[0]
                               + sorted([(a, V2[0]), (b, V2[1])])[1]))
        return out

    monkeypatch.setattr(FIT, "same_pairs", same_pairs)
    monkeypatch.setattr(FIT, "cross_pairs", cross_pairs)
    monkeypatch.setattr(FV, "ROOT", tmp_path)
    monkeypatch.setattr(FV, "OUT", tmp_path / "vsim_profile.json")

    # ---- 1. m70_fit_vsim: node + edge params + LOO-21 + res16_unseen
    monkeypatch.setattr(sys, "argv", ["m70_fit_vsim.py", "--refit"])
    assert FV.cmd_fit() == 0
    assert FV.cmd_verify() == 0
    vdoc = json.loads((tmp_path / "vsim_profile.json").read_text())
    assert set(vdoc["loo21_auc"]) == set(CHANNELS) | {"edge", "fused"}
    assert "edge_fit" in vdoc
    assert len(vdoc["edge_fit"]["edge_weights"]) == len(VS.EDGE_TERMS)
    assert vdoc["res16_unseen"]["n_pairs"] > 0
    assert "chance" not in vdoc["res16_unseen"]

    # ---- 2. m70_llr_fit: raw and vsim profiles to SEPARATE --out paths
    monkeypatch.setattr(FIT, "OUT", tmp_path / "llr_raw.json")
    monkeypatch.setattr(sys, "argv", ["m70_llr_fit.py", "--refit",
                                      "--pair-mode", "old", "--out",
                                      str(tmp_path / "llr_raw.json")])
    assert FIT.cmd_fit() == 0
    monkeypatch.setattr(sys, "argv", ["m70_llr_fit.py", "--verify", "--out",
                                      str(tmp_path / "llr_raw.json")])
    assert FIT.cmd_verify() == 0
    raw_doc = json.loads((tmp_path / "llr_raw.json").read_text())
    assert raw_doc["feature_source"] == "raw_node_topology"
    vout = tmp_path / "llr_vsim.json"
    monkeypatch.setattr(
        sys, "argv",
        ["m70_llr_fit.py", "--refit", "--pair-mode", "old",
         "--out", str(vout),
         "--vsim-profile", str(tmp_path / "vsim_profile.json"),
         "--vsim-mode", "structure_modulated"])
    assert FIT.cmd_fit() == 0
    monkeypatch.setattr(sys, "argv",
                        ["m70_llr_fit.py", "--verify", "--out", str(vout)])
    assert FIT.cmd_verify() == 0
    v_doc = json.loads(vout.read_text())
    assert v_doc["feature_source"] == "vsim_node_mod+vsim_edge"
    #: raw baseline profile was NOT overwritten by the vsim run
    assert json.loads((tmp_path / "llr_raw.json").read_text())[
        "feature_source"] == "raw_node_topology"

    # ---- 3. m70_dev_eval: partial resume, tag mismatch, feature_source
    #        failure, --out
    dev_objs = ["synth/d%02d" % i for i in range(16)]
    monkeypatch.setattr(DE, "dev16", lambda: list(dev_objs))
    monkeypatch.setattr(
        DE, "query_sets",
        lambda dev: {"m65_protocol_query": [(dev[0], DE.M65_QUERY),
                                            (dev[1], DE.M65_QUERY)]})
    partial = tmp_path / "partial.json"
    monkeypatch.setattr(DE, "PARTIAL", partial)
    monkeypatch.setitem(DE.PATHS, "llr_profile", tmp_path / "llr_raw.json")
    monkeypatch.setattr(DE, "PROFILE",
                        tmp_path / "llr_raw.json")
    monkeypatch.setattr(DE, "VSIM_PROFILE", tmp_path / "vsim_profile.json")
    monkeypatch.setattr(DE, "ROOT", tmp_path)
    #: ROOT is used for relative_to() in main; keep manifests irrelevant
    raw_out = tmp_path / "dev_raw.json"
    monkeypatch.setattr(sys, "argv", ["m70_dev_eval.py", "--out",
                                      str(raw_out)])
    assert DE.main() == 0
    raw_eval = json.loads(raw_out.read_text())
    assert raw_eval["alloff"]["off_refuses"] is True
    assert raw_eval["feature_source"] == "raw_node_topology"
    assert len(raw_eval["dev16"]) == 16
    keys = sorted(raw_eval["suites"]["m65_protocol_query"]["query_keys"])
    #: resume: same arm + same partial tag reuses all rows (no rerun eval)
    pdoc = json.loads(partial.read_text())
    assert pdoc["tag"]["llr_profile_sha1"]
    calls = {"n": 0}
    orig_eval = DE.eval_query

    def counting_eval(*a, **kw):
        calls["n"] += 1
        return orig_eval(*a, **kw)

    monkeypatch.setattr(DE, "eval_query", counting_eval)
    monkeypatch.setattr(sys, "argv", ["m70_dev_eval.py", "--out",
                                      str(raw_out)])
    assert DE.main() == 0
    assert calls["n"] == 0, "same-tag partial cache must resume without work"
    #: tag mismatch rejection: changing the arm tag forces a fresh suite
    pdoc = json.loads(partial.read_text())
    pdoc["tag"]["llr_profile_sha1"] = "stale-digest-from-other-arm"
    partial.write_text(json.dumps(pdoc))
    perch_out = tmp_path / "dev_perch.json"
    monkeypatch.setattr(sys, "argv",
                        ["m70_dev_eval.py", "--out", str(perch_out),
                         "--vote-mode", "per_channel"])
    assert DE.main() == 0
    assert calls["n"] == 2, "tag mismatch must re-run the queries"
    perch_eval = json.loads(perch_out.read_text())
    assert sorted(perch_eval["suites"]["m65_protocol_query"]["query_keys"]) \
        == keys
    #: feature_source mismatch fails loudly (raw profile + vsim mode)
    monkeypatch.setattr(
        sys, "argv",
        ["m70_dev_eval.py", "--out", str(tmp_path / "bad.json"),
         "--vsim-profile", str(tmp_path / "vsim_profile.json"),
         "--vsim-mode", "structure_modulated"])
    with pytest.raises((SystemExit, ValueError), match="feature_source"):
        DE.main()
    #: vsim-mode without a profile fails loudly
    monkeypatch.setattr(sys, "argv",
                        ["m70_dev_eval.py", "--vsim-mode", "learned_static"])
    with pytest.raises(SystemExit, match="requires --vsim-profile"):
        DE.main()
    #: vsim arm with matching vsim LLR profile succeeds via --llr-profile
    vsim_out = tmp_path / "dev_vsim.json"
    monkeypatch.setattr(
        sys, "argv",
        ["m70_dev_eval.py", "--out", str(vsim_out),
         "--llr-profile", str(vout),
         "--vsim-profile", str(tmp_path / "vsim_profile.json"),
         "--vsim-mode", "structure_modulated"])
    assert DE.main() == 0
    vsim_eval = json.loads(vsim_out.read_text())
    assert vsim_eval["feature_source"] == "vsim_node_mod+vsim_edge"

    # ---- 4. m70_compare_arms over the generated arms
    arms = tmp_path / "arms.md"
    monkeypatch.setattr(
        sys, "argv",
        ["m70_compare_arms.py", str(raw_out), str(perch_out), str(vsim_out),
         "--baseline", str(raw_out), "--out", str(arms)])
    assert CA.main() == 0
    text = arms.read_text(encoding="utf-8")
    assert "| arm | suite | top1 | top3 | w3_auc | full_auc" in text
    assert "dev_vsim" in text and "dev_perch" in text
    assert "wrote" in capsys.readouterr().out
