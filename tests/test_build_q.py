"""Build Q tests: p6ext Phase-1 guards + Phase-2 audit pins +
Phase-3/4 Stage-1 behavioural gates.

Phase-1 guards (this file, first block):
  - projectors.fit_pose: empty input, singular whitener (sigma=0),
    lam clamp termination, rank-deficient subsets -- no crashes.
  - views.ViewBins.observe: ref_dist=0.0 is not treated as missing.
  - adapters.verify_anchor: allow_3d=False never runs 3D verify.
  - rigidity.seam_test: rank-deficient n=4 subsets return cleanly.
  - partgraph: permutation-null median below true match score;
    calibrate() returns a threshold below the true score.
  - deform.DeformGraph: M==1, len(E)==0, add() after tear (Q-distance
    attachment) edge cases.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from p6ext.projectors import Pinhole, fit_pose
from p6ext.views import ViewBins
from p6ext.adapters import verify_anchor
from p6ext.keyframe import AnchorResult, Status
from p6ext.rigidity import seam_test
from p6ext.partgraph import Graph, _scramble, build as pg_build, match as pg_match, calibrate
from p6ext.deform import DeformGraph


# ------------------------------------------------------- fit_pose guards
def test_fit_pose_empty_input_safe():
    R, t, chi2, rank = fit_pose(np.zeros((0, 3)), np.zeros((0, 3, 3)),
                                np.zeros((0, 2)), Pinhole(500), 1.0,
                                np.eye(3), np.zeros(3))
    assert rank == 0 and chi2 == float("inf")
    assert np.allclose(R, np.eye(3))


def test_fit_pose_singular_whitener_safe():
    """sigma=0 + zero covariance makes S singular: the jittered
    Cholesky path must return a finite pose record, not raise."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (12, 3)) + [0, 0, 5]
    cov = np.zeros((12, 3, 3))
    uv = Pinhole(500).project(X)
    R, t, chi2, rank = fit_pose(X, cov, uv, Pinhole(500), 0.0,
                                np.eye(3), np.zeros(3))
    assert np.isfinite(R).all() and np.isfinite(t).all()
    assert rank >= 1


def test_fit_pose_lam_clamp_terminates():
    """Hopeless residuals (uv wildly off): lam escalation must clamp
    and terminate with finite R/t instead of overflowing."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (10, 3)) + [0, 0, 5]
    uv = rng.uniform(-1e5, 1e5, (10, 2))
    R, t, chi2, rank = fit_pose(X, np.tile(np.eye(3), (10, 1, 1)), uv,
                                Pinhole(500), 1.0, np.eye(3), np.zeros(3),
                                iters=50)
    assert np.isfinite(R).all() and np.isfinite(t).all()


def test_fit_pose_rank_deficient_subset_safe():
    """4 collinear points: rank-deficient Jacobian/Hessian must not
    raise (the seam_test n=4 subset path)."""
    X = np.array([[0., 0, 5], [1, 0, 5], [2, 0, 5], [3, 0, 5]])
    cov = np.tile(np.eye(3) * 0.01, (4, 1, 1))
    uv = Pinhole(500).project(X)
    R, t, chi2, rank = fit_pose(X, cov, uv, Pinhole(500), 0.5,
                                np.eye(3), np.zeros(3))
    assert np.isfinite(R).all() and rank <= 6


# ---------------------------------------------------------- views guard
def test_viewbins_ref_dist_zero_is_not_missing():
    vb = ViewBins()
    R = np.eye(3)
    c = np.array([0.0, 0.0, 5.0])
    # ref_dist=0.0 explicitly: degenerate reference -> no observation
    # (pre-guard code silently substituted dist via truthiness).
    key, settled = vb.observe("p", R, c, ref_dist=0.0)
    assert key is None and settled is False
    assert "p" not in vb._s
    # ref_dist=None -> distance itself is the reference
    key, settled = vb.observe("p", R, c)
    assert key is not None and vb._s["p"]["z0"] == 5.0
    # explicit positive ref_dist is honoured verbatim
    vb2 = ViewBins()
    _k, _s = vb2.observe("q", R, c, ref_dist=2.0)
    assert vb2._s["q"]["z0"] == 2.0


# ------------------------------------------------------ adapters guard
def _fake_verify_factory(calls):
    def fake_verify(cloud, corr, **kw):
        calls.append("verify")
        return types.SimpleNamespace(accepted=True, n_correspondences=10)
    return fake_verify


def test_verify_anchor_allow3d_enforced():
    calls = []

    def build_inputs(obs, reasons, allow_3d):
        calls.append("build")
        return ({"a": (0, 0, 0)}, {"a": (0, 0)}, [],
                lambda r: ("a",))

    def refresh_true(obs):
        calls.append("refresh")
        return True

    def refresh_false(obs):
        calls.append("refresh")
        return False

    obs = object()
    # allow_3d=False + drift + refresh succeeds -> REFRESHED_2D,
    # and NEITHER build_inputs NOR verify_cloud may run.
    anchor = verify_anchor(_fake_verify_factory(calls), build_inputs,
                           refresh_true)
    res = anchor(obs, ["drift"], False)
    assert res.status is Status.REFRESHED_2D
    assert calls == ["refresh"], calls
    # allow_3d=False, no drift -> ABSTAINED, verify never runs
    calls.clear()
    res = anchor(obs, ["information"], False)
    assert res.status is Status.ABSTAINED and calls == []
    # allow_3d=False, drift but refresh declines -> ABSTAINED
    anchor2 = verify_anchor(_fake_verify_factory(calls), build_inputs,
                            refresh_false)
    res = anchor2(obs, ["drift"], False)
    assert res.status is Status.ABSTAINED and calls == ["refresh"]
    # allow_3d=True -> normal 3D path runs
    calls.clear()
    res = anchor(obs, ["drift"], True)
    assert res.status is Status.ACCEPTED and res.anchored_ids == ("a",)
    assert calls == ["build", "verify"]


# ------------------------------------------------------ rigidity guard
def test_seam_test_rank_deficient_subsets_safe():
    """Near-collinear cloud: seam split subsets hit rank-deficient
    fit_pose paths; seam_test must return a SeamResult, not throw."""
    rng = np.random.default_rng(2)
    t = np.linspace(-1, 1, 40)
    X = np.c_[t, 0.01 * rng.normal(size=40), 4 + 0.01 * rng.normal(size=40)]
    cov = np.tile(np.eye(3) * 0.01, (40, 1, 1))
    uv = Pinhole(500).project(X) + rng.normal(0, 0.3, (40, 2))
    out = seam_test(X, cov, uv, X[:, 0].copy(), Pinhole(500), 0.5,
                    np.eye(3), np.zeros(3))
    assert out.model in {"unknown", "rigid", "hinge", "band"}


# ----------------------------------------------------- partgraph guard
def _polarity_graphs():
    g = np.linspace(-1.5, 1.5, 8)
    top = np.array([[a, b, 0.001 * a * b] for a in g for b in g])

    def rod(x, y, z):
        tt = np.linspace(-0.5, 0.5, 20)
        return np.c_[x + 0.01 * np.sin(20 * tt), y + 0.01 * np.cos(20 * tt),
                     z + tt]
    xy = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    legs = pg_build([top] + [rod(x, y, -0.6) for x, y in xy], top=0)
    return legs


def test_partgraph_permutation_null_below_true():
    legs = _polarity_graphs()
    true_score = pg_match(legs, legs, 0.2)[0]
    nulls = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        nulls.append(pg_match(legs, Graph(legs.nodes,
                                          _scramble(legs.edges, rng)),
                              0.2)[0])
    assert float(np.median(nulls)) < true_score
    out = calibrate([(legs, legs)], z_grid=[0.1, 0.2, 0.3],
                    seed=0, n_perm=8)
    assert out is not None
    z, thr = out
    assert thr < pg_match(legs, legs, z)[0]


# -------------------------------------------------------- deform edges
def test_deformgraph_single_node_and_no_edges():
    proj = Pinhole(500)
    X = {0: np.array([0.0, 0, 5]), 1: np.array([0.1, 0, 5]),
         2: np.array([0.0, 0.1, 5])}
    g = DeformGraph(proj, spacing_frac=10.0)   # spacing > diameter -> M=1
    g.build(X)
    assert len(g.G) == 1 and len(g._edges()) == 0
    uv = proj.project(np.array([X[0], X[1], X[2]]))
    pos, info = g.step({i: (uv[i], 1.0) for i in range(3)})
    assert set(pos) == {0, 1, 2}
    assert all(np.isfinite(p).all() for p in pos.values())
    g.predict(np.eye(3), np.array([0.1, 0.0, 0.0]))
    assert all(np.isfinite(p).all() for p in g.positions().values())


def test_deformgraph_all_edges_cut_and_add_after_tear():
    proj = Pinhole(500)
    rng = np.random.default_rng(0)
    pts = {}
    k = 0
    for cx in (-1.0, 1.0):
        for _ in range(8):
            pts[k] = np.array([cx, 0, 0.0]) + rng.normal(0, 0.05, 3) \
                + [0, 0, 5]
            k += 1
    g = DeformGraph(proj, spacing_frac=0.4)
    g.build(pts)
    # tear EVERYTHING: no edges remain; step must still run
    g.cut_set = set(g._pairs())
    g._reskin()
    assert len(g._edges()) == 0
    uv = proj.project(np.array([pts[i] for i in sorted(pts)]))
    pos, info = g.step({i: (uv[i], 1.0) for i in sorted(pts)})
    assert set(pos) == set(pts)
    assert all(np.isfinite(p).all() for p in pos.values())
    # add() after tear: newborn at a control node's CURRENT Q
    # attaches by Q-distance -> rest position == that node's G.
    q0 = g.Q[0].copy()
    g.add("newborn", q0)
    assert np.allclose(g.rest["newborn"], g.G[0])
    assert "newborn" in g.positions()


# ============================================================ Phase 2/3/4
# Stage-1 wiring gates: tracked placemap opt-in, fg_mask seam, runner
# ego/depth behaviour, non-stacking scorer, liveness->reinit, novelty,
# synthetic + cached-ETH sequential residuals.
import types as _types

from scipy.ndimage import gaussian_filter as _gf

from matching.m70 import calibration as CAL
from matching.m70 import frontend as FE
from matching.m70 import placemap as PM
from matching.m70 import query_weighting as QW
from matching.m70.continuity import build_channel_geometries
from matching.m70.correspondence import _unified_channel_sum, match_pair
from matching.m70.dorsal import Depth
from matching.m70.pipeline import StoredObject
from matching.m70.recognition import ViewGraph
from matching.m70.verify3d import OrthographicPose
from p6ext.adapters import ortho_from_pose, require_frame
from p6ext.accumulate import Evidence
from p6ext.keyframe import (AnchorResult, KeyframeController, PartObs,
                            Ports, Status)
from p6ext.runner import Stage1Runner, TrackIDMap, build_tracked_map


def _textured(h=96, w=96, seed=3):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, (h, w, 3)).astype(np.float64)
    return np.clip(_gf(base, sigma=(1, 1, 0)), 0, 255).astype(np.uint8)


def _fake_view(img, n_anchors=10000):
    h, w = img.shape[:2]
    anchors, sigs, u = {}, {}, 0
    for y in range(2, h - 1):
        for x in range(2, w - 1):
            if u >= n_anchors:
                break
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, _types.SimpleNamespace(class_=cls.upper()))
            u += 1
        if u >= n_anchors:
            break
    nodes = []
    for y in range(8, h - 4, 10):
        for x in range(8, w - 4, 10):
            nodes.append(_types.SimpleNamespace(
                x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7,
                scale_index=0, chroma=(0.0, 0.0)))
    field = _types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = _types.SimpleNamespace(
        subgraph=_types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions=dict(anchors))
    return FE.ViewInput(FE.ViewFields(img, field), graph)


@pytest.fixture(scope="module")
def scene():
    img = _textured()
    fv = _fake_view(img)
    pm_s = PM.build_place_map("unused", view_id="stored:0", object_id="obj1",
                              view_input=fv, descriptor_version="v2")
    geoms_s = build_channel_geometries(pm_s, "unused", view_fields=fv.fields)
    stored = StoredObject(
        "obj1", (ViewGraph(pm_s, geoms_s),),
        channel_weights={"BOUNDARY": 1.5, "COLOUR": 1.0,
                         "SURFACE": 1.0, "STRUCTURE": 1.0})

    def curve(ch):
        return CAL.LLRCurve(channel=ch, relation="agreement",
                            edges=(0.0, 0.5, 1.0), llr=(-0.5, 1.5),
                            support=(10, 10), chance=0.0)
    prof = CAL.CalibratedLLRProfile(
        coverage=CAL.LLRCurve.neutral(CAL.COVERAGE_CHANNEL,
                                      CAL.COVERAGE_RELATION),
        dustbin=CAL.LLRCurve.neutral(CAL.DUSTBIN_CHANNEL,
                                     CAL.DUSTBIN_RELATION),
        channels={ch: curve(ch) for ch in
                  ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")},
        combo_weights={"BOUNDARY": 1.0, "COLOUR": 1.0,
                       "SURFACE": 1.0, "STRUCTURE": 1.0})
    allg = sorted(fv.graph.subgraph.anchor_of_node)
    fg_ids = allg[::37][:20]
    bg_pts = np.array([[10, 10], [48, 10], [86, 10], [10, 48], [48, 48],
                       [86, 48], [10, 86], [48, 86], [86, 86], [24, 24],
                       [72, 24], [24, 72], [72, 72], [48, 24]], float)
    fg_pts = np.array([fv.graph.subgraph.anchor_of_node[g] for g in fg_ids],
                      float)
    prev_xy = np.vstack([bg_pts, fg_pts])
    bg = np.array([True] * len(bg_pts) + [False] * len(fg_ids))
    return dict(img=img, fv=fv, pm_stored=pm_s, geoms_stored=geoms_s,
                stored=stored, prof=prof, fg_ids=fg_ids, prev_xy=prev_xy,
                bg=bg)


def _pan_frames(runner, sc, n=3, **kw):
    cur = sc["prev_xy"].copy()
    why = None
    for _ in range(n):
        nxt = cur.copy()
        nxt[~sc["bg"]] += [3.0, 1.0]
        why = runner.step_frame(
            image=sc["img"], prev_xy=cur, cur_xy=nxt, bg_mask=sc["bg"],
            tracked_ids=sc["fg_ids"], view_id="tracked",
            object_id="obj1", prev_graph=sc["fv"].graph, **kw)
        cur = nxt
    return why


# ------------------------------------------------------------- fg_mask seam
def test_fg_mask_all_true_bit_identical(scene):
    fv, img = scene["fv"], scene["img"]
    pm1 = PM.build_place_map("unused", view_id="stored:0", object_id="obj1",
                             view_input=fv, descriptor_version="v2",
                             fg_mask=np.ones(img.shape[:2], dtype=bool))
    pm0 = scene["pm_stored"]
    assert pm1.place_ids == pm0.place_ids
    for r0, r1 in zip(pm0.readouts, pm1.readouts):
        assert (r0.boundary == r1.boundary and r0.colour == r1.colour
                and r0.surface == r1.surface
                and r0.structure == r1.structure)


def test_fg_mask_changes_structure_only(scene):
    fv, img = scene["fv"], scene["img"]
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[:, :48] = True
    pm2 = PM.build_place_map("unused", view_id="stored:0", object_id="obj1",
                             view_input=fv, descriptor_version="v2",
                             fg_mask=mask)
    pm0 = scene["pm_stored"]
    n_struct = 0
    for r0, r2 in zip(pm0.readouts, pm2.readouts):
        assert r0.boundary == r2.boundary
        assert r0.colour == r2.colour
        assert r0.surface == r2.surface
        n_struct += int(r0.structure != r2.structure)
    assert n_struct > 0  # mask really gates the non-local annulus


def test_fg_mask_fail_closed(scene):
    fv, img = scene["fv"], scene["img"]
    with pytest.raises(ValueError, match="fg_mask"):
        PM.build_place_map("unused", view_id="v", object_id="o/1",
                           view_input=fv, descriptor_version="v1",
                           fg_mask=np.ones(img.shape[:2], bool))
    with pytest.raises(ValueError, match="fg_mask shape"):
        PM.build_place_map("unused", view_id="v", object_id="o/1",
                           view_input=fv, descriptor_version="v2",
                           fg_mask=np.ones((10, 10), bool))


# ------------------------------------------------- tracked map / geom reuse
def test_tracked_map_geom_reuse_guard(scene):
    fv, img = scene["fv"], scene["img"]
    pos = {u: (xy[0] + 2.0, xy[1] + 1.0)
           for u, xy in fv.graph.subgraph.anchor_of_node.items()}
    pm3, geoms3, reused = build_tracked_map(
        fv.graph, img, pos, view_id="stored:0", object_id="obj1",
        prev_geoms=scene["geoms_stored"])
    assert pm3 is not None and reused is True
    assert pm3.place_ids == scene["pm_stored"].place_ids
    # different view_id -> ids differ -> MUST rebuild, never reuse
    pm4, geoms4, reused4 = build_tracked_map(
        fv.graph, img, pos, view_id="other:9", object_id="obj1",
        prev_geoms=scene["geoms_stored"])
    assert pm4 is not None and reused4 is False
    assert geoms4["BOUNDARY"].view_id == "other:9"
    # tiny candidate population -> honest abstention, no raise
    tiny = _fake_view(img, n_anchors=12)
    pm5, _g5, reused5 = build_tracked_map(
        tiny.graph, img, {}, view_id="t", object_id="o/1")
    assert pm5 is None and reused5 is False


# ------------------------------------------------------------ runner gates
def test_runner_static_inplane_no_l5_spam(scene):
    runner = Stage1Runner([scene["stored"]], llr_profile=scene["prof"])
    _pan_frames(runner, scene, n=3)
    assert runner.totals() == {}
    assert runner.evidence.log == []
    assert all(f["tracked_map"] for f in runner.frame_log)
    assert all(f["parallax_rad"] == 0.0 for f in runner.frame_log)


def test_runner_ego_unobservable_abstains(scene):
    runner = Stage1Runner([scene["stored"]], llr_profile=scene["prof"])
    clustered = np.array([[5., 5.], [7, 5], [5, 7], [7, 7]] * 4)
    prev = np.vstack([clustered, scene["prev_xy"][~scene["bg"]]])
    cur = prev.copy()
    bg = np.array([True] * len(clustered)
                  + [False] * int((~scene["bg"]).sum()))
    runner.step_frame(image=scene["img"], prev_xy=prev, cur_xy=cur,
                      bg_mask=bg, tracked_ids=scene["fg_ids"],
                      view_id="tracked", object_id="obj1",
                      prev_graph=scene["fv"].graph)
    assert runner.frame_log[-1]["ego"] == "unobservable"
    assert runner.frame_log[-1]["tracked_map"] is False
    assert runner.totals() == {}


def test_runner_depth_frame_mismatch_no_crash(scene):
    runner = Stage1Runner([scene["stored"]], llr_profile=scene["prof"])
    _pan_frames(runner, scene, n=1)
    cur_ids = list(runner.current_map.place_ids)[:6]
    bad = [Depth(pid, z=100.0, sigma_z=1.0, observable=True,
                 frame_view_id="WRONG:frame") for pid in cur_ids]
    _pan_frames(runner, scene, n=1, depths=bad)
    assert runner.frame_log[-1]["parallax_rad"] == 0.0
    assert runner.totals() == {}


def test_require_frame_contract_direct():
    good = Depth("v:p000", z=10.0, sigma_z=1.0, observable=True,
                 frame_view_id="v")
    bad = Depth("v:p001", z=10.0, sigma_z=1.0, observable=True,
                frame_view_id="other")
    unobs = Depth("v:p002", observable=False, frame_view_id="v")
    out = require_frame([good, unobs], "v")
    assert out == [good]                      # observable only
    with pytest.raises(ValueError, match="not in frame"):
        require_frame([good, bad], "v")       # mismatch raises loudly


def test_scorer_non_stacking(scene):
    from matching.m70 import query_weighting as QW_mod
    runner = Stage1Runner([scene["stored"]], llr_profile=scene["prof"])
    _pan_frames(runner, scene, n=1)
    info = {runner.tracks.register(pid): 1.0
            for pid in runner.current_map.place_ids[:5]}
    got = runner._score("part", info)
    assert "obj1" in got
    res = match_pair(runner.current_map, scene["pm_stored"],
                     geoms_a=runner.current_geoms,
                     geoms_b=scene["geoms_stored"], unified_fusion=False)
    sc = res["scores"]
    bc = sc["by_channel"]
    rel = QW_mod.query_self_weights(runner.current_map,
                                    runner.current_geoms).reliability
    cohort = [{ch: (float(scene["prof"].channel_llr(ch, float(bc[ch])))
                    if bc.get(ch) is not None else None)
               for ch in sc.get("fuse_channels", ())}]
    conf = QW_mod.condition_confidence(dict(rel), cohort_llrs=cohort)
    once = _unified_channel_sum(bc, sc.get("fuse_channels", ()),
                                scene["prof"].channels,
                                scene["prof"].combo_weights,
                                scene["stored"].channel_weights, conf)
    assert got["obj1"] == pytest.approx(once, abs=1e-12)
    squared = {ch: float(w) ** 2 for ch, w in
               scene["stored"].channel_weights.items()}
    twice = _unified_channel_sum(bc, sc.get("fuse_channels", ()),
                                 scene["prof"].channels,
                                 scene["prof"].combo_weights,
                                 squared, conf)
    assert got["obj1"] != pytest.approx(twice, abs=1e-9)
    # no profile -> honest abstention, never a fabricated LLR
    bare = Stage1Runner([scene["stored"]], llr_profile=None)
    _pan_frames(bare, scene, n=1)
    assert bare._score("part", {}) == {}


def test_runner_reinit_archives_evidence_and_clears_tracks(scene):
    # [Build W contract] _reinit ARCHIVES the finalized evidence
    # segment instead of wiping it: the live log restarts empty and
    # tracks clear, but totals() keeps the pre-reinit entry (moved
    # exactly once into the archive -- never lost, never doubled).
    runner = Stage1Runner([scene["stored"]], llr_profile=scene["prof"])
    runner.evidence.log.append(("part", (0, 0), "obj1", 1.5))
    runner.tracks.register("tracked:p000")
    runner._reinit("test-reason")
    assert runner.evidence.log == []
    assert runner.evidence.archive == [("part", (0, 0), "obj1", 1.5)]
    assert runner.totals() == {"obj1": 1.5}
    assert runner.tracks.place_of("t00001") is None
    assert runner.reinit_reasons == ["test-reason"]


def test_trackidmap_inherit_and_reset():
    tm = TrackIDMap()
    t1 = tm.register("v0:p000")
    t2 = tm.register("v0:p001")
    assert t1 != t2 and tm.track_of("v0:p000") == t1
    tm.inherit([("v0:p000", "v1:p000"), ("v0:p099", "v1:p099")])
    assert tm.track_of("v1:p000") == t1
    assert tm.track_of("v1:p099") is None     # unknown prev: no inherit
    assert tm.place_of(t1) == "v1:p000"
    tm.reset()
    assert tm.track_of("v1:p000") is None


# ------------------------------------------- controller novelty / liveness
def test_high_parallax_180_novel_bin_still_reaches_l5():
    from scipy.spatial.transform import Rotation as Rot
    events = []

    def anchor(o, reasons, allow_3d):
        events.append(("anchor", bool(allow_3d)))
        return AnchorResult(Status.ACCEPTED, tuple(o.info))

    def accumulate(part_id, bin_key, info):
        events.append(("accumulate", bin_key))

    ports = Ports(anchor, accumulate, lambda why: events.append(("reinit", why)))
    c = KeyframeController(ports, sigma_px=1.0, patch_radius=0.1)
    info = {str(i): 1.0 for i in range(6)}
    canon = {str(i): np.array([float(i), 0.0, 0.0]) for i in range(6)}
    for angle in [0] * 5 + [180] * 10:
        R = Rot.from_euler("x", angle, degrees=True).as_matrix()
        c.step([PartObs("lid", dict(info),
                        R_cam_part=R, c_cam=np.array([0.0, 0.0, 5.0]),
                        canon=canon, parallax_rad=np.radians(10.0))])
    accs = [e for e in events if e[0] == "accumulate"]
    assert len(accs) >= 2 and accs[0][1] != accs[-1][1]
    # L4 (anchor, allow_3d=True at high parallax) precedes L5 on the
    # novel-bin frame: the accumulate event follows an anchor event
    # with allow_3d True and no earlier accumulate for that bin.
    seen_bins = set()
    ok = False
    last_anchor_3d = False
    for kind, val in events:
        if kind == "anchor":
            last_anchor_3d = bool(val)
        elif kind == "accumulate":
            if val not in seen_bins and last_anchor_3d:
                ok = True
            seen_bins.add(val)
    assert ok


def test_repeated_rejections_trigger_reinit_and_clear_evidence():
    reasons = []
    evidence = Evidence(lambda part_id, info: {"objX": 1.0})
    evidence.log.append(("part", (0, 0), "objX", 2.5))

    def reinit(why):
        reasons.append(why)
        evidence.reset()

    ports = Ports(lambda o, r, a: AnchorResult(Status.REJECTED), evidence,
                  reinit)
    c = KeyframeController(ports, sigma_px=1.0, patch_radius=0.1)
    info = {str(i): 1.0 for i in range(6)}
    for _ in range(40):
        resid = {k: np.array([10.0, 0.0]) for k in info}
        c.step([PartObs("part", dict(info), residual_px=resid)])
        if reasons:
            break
    assert reasons == ["repeated anchor rejection"]
    assert evidence.log == []


# ------------------------------------------------------------ ortho adapter
def test_ortho_from_pose_convention():
    from scipy.spatial.transform import Rotation as Rot
    rng = np.random.default_rng(0)
    R = Rot.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    X = rng.normal(size=(40, 3)) * 3
    for scale in (1.0, 100.0, 37.5):
        pose = OrthographicPose(R=tuple(map(tuple, R)), t=(12.5, -3.25),
                                scale=scale)
        proj, R2, t3 = ortho_from_pose(pose, X)
        a = proj.project(X @ R2.T + t3)
        b, _z = pose.project(X)
        if scale == 1.0:
            assert np.array_equal(a, b)          # bit-identical at s=1
        else:
            # documented: t/scale round-trip -> ~1e-13, not bit-exact
            assert float(np.abs(a - b).max()) < 1e-9


# ------------------------------------------------------- sequential residuals
def test_synthetic_sequential_deform_residual():
    from p6ext.deform import DeformGraph
    from p6ext.projectors import Pinhole
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (50, 3)) * [1, 1, 0.3] + [0, 0, 5]
    proj = Pinhole(500)
    g = DeformGraph(proj, spacing_frac=0.6)
    g.build({i: x for i, x in enumerate(X)})
    for step in range(1, 6):
        uv = proj.project(X + [0.04 * step, 0.01 * step, 0])
        pos, _info = g.step({i: (uv[i], 1.0) for i in range(len(X))})
        est = proj.project(np.array([pos[i] for i in range(len(X))]))
        med = float(np.median(np.linalg.norm(est - uv, axis=1)))
        assert med < 1.5, (step, med)


def test_eth80_sequential_residual_cached():
    import importlib.util
    from pathlib import Path as _P
    cache = _P("/tmp/pc_eval_j_cache")
    if not (cache / "maps").exists() or not (cache / "images").exists():
        pytest.skip("ETH-80 cache absent on this host")
    spec = importlib.util.spec_from_file_location(
        "pch_q", "/home/user/Percept6/scripts/pc_eval_build_h.py")
    pch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pch)
    from matching.m70 import verify3d as V3
    from matching.m70.correspondence import NoCorrespondence
    names = ["000-000", "022-000", "045-000", "068-000", "090-000"]
    views = []
    for nm in names:
        p = cache / "images" / f"eth_1_1_{nm}@128_128x128.png"
        if not p.exists():
            pytest.skip("cached ETH view missing: %s" % p.name)
        views.append(pch.load_or_build_view(cache, p, f"eth_1_1_{nm}",
                                            "v1", size=128))
    res_all = []
    for a, b in zip(views[:-1], views[1:]):
        try:
            res = match_pair(a.places, b.places, geoms_a=a.channels,
                             geoms_b=b.channels)
        except NoCorrespondence:
            continue
        pairs = res["alignment"].pairs
        pa, pb = a.places.by_id, b.places.by_id
        X = np.array([[*pa[i].anchor,
                       pa[i].z if pa[i].observable_z else 0.0]
                      for i, j in pairs])
        x = np.array([pb[j].anchor for i, j in pairs])
        pose = V3.estimate_orthographic_pose(
            X, x, scale=b.places.extent / a.places.extent)
        xy, _ = pose.project(X)
        res_all.extend(np.linalg.norm(x - xy, axis=1).tolist())
    res_all = np.asarray(res_all)
    assert len(res_all) >= 100
    # Build P Stage-0b ETH residual_std baseline: 2.86 px @128.
    assert float(res_all.std()) < 2.86
    assert float(np.median(res_all)) < 4.0
