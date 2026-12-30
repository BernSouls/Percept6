"""Build S gates: verified-3D audit fixes (Phases 1.1-1.6) + Stage-3
wiring (Phase 2).  Unit/synthetic level; runner-sequence behaviour is
gated in tests/test_build_r.py (Build R) and the Phase-1.3 sweep is
recorded in docs/verification/s-results.json.

 1 planar_twin: proper SO(3) twin (det=+1, never the det=-1 mirror),
   involution, estimator recovers depth order on near-planar clouds;
   runner _verify_staged accepts only the proper twin.
 2 require_frame rejects stale (but internally consistent) depths
   against the RECORDED lift view (_depths_view_id).
 3 _reinit clears ALL Stage-2/3 state; _score scores a child's own
   PlaceMap; _reslice_child prunes sibling nodes (with fallback);
   keyframes retain {place_id: track_id} snapshots.
 4 per-axis ptp in the Ortho test branch; frozen enrollment baseline
   in reference_cov (no shrink with camera motion) + Z<=0 guard;
   seam_test band_margin separates band-vs-hinge from rigid margin.
 5 fuse_chained_points drops unobservable sentinels, validates
   place/frame consistency.
 6 verify3d scale=None recovers true scale on a tilted plane.
 7 _global_scale scopes region_a/region_b independently.
 8 Stage-3 partgraph gates + runner non-stacking/abstention;
   Drift consumes anchor-predicted residuals.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import dense_harness as H
import mechanisms.geometry_3d.verify3d as V3
from mechanisms.geometry_3d.bundle3d import fuse_chained_points
from mechanisms.similarity_scoring.correspondence_proposals import _global_scale
from mechanisms.motion_ego_rigidity.dorsal import Depth
import mechanisms.attention_memory.partgraph as PG
from mechanisms.attention_memory.adapters import require_frame
from mechanisms.motion_ego_rigidity.keyframe import AnchorResult, KeyframeController, PartObs, Ports, Status
from mechanisms.motion_ego_rigidity.rigidity import Persist, reference_cov, seam_test
from mechanisms.orchestrator.runner import Stage1Runner
from mechanisms.motion_ego_rigidity.projectors import Pinhole


# ------------------------------------------------------------------ 1
def _near_planar(seed=11):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.linspace(-2, 2, 14), np.linspace(-1.5, 1.5, 9))
    gx, gy = gx.ravel(), gy.ravel()
    gz = 0.12 * np.sin(gx * 1.3) * np.cos(gy * 2.0) + 0.04 * gx
    X = np.column_stack([gx, gy, gz])
    by_id = {f"p{i}": tuple(map(float, X[i])) for i in range(len(X))}
    ids = sorted(by_id)
    pairs = []
    for r in range(9):
        for c in range(14):
            i = r * 14 + c
            if c < 13:
                pairs.append((ids[i], ids[i + 1]))
            if r < 8:
                pairs.append((ids[i], ids[i + 14]))
    Rt = Rotation.from_rotvec([0.45, 0.12, 0.08]).as_matrix()
    pose_t = V3.OrthographicPose(
        R=tuple(tuple(map(float, r)) for r in Rt), t=(64.0, 64.0), scale=33.0)
    edges = V3.cloud_depth_order_edges(by_id, pairs, pose=pose_t)
    return rng, X, by_id, pose_t, edges


def test_planar_twin_proper_and_involution():
    _rng, X, by_id, pose_t, edges = _near_planar()
    twin = V3.planar_twin(pose_t, X)
    assert twin.det > 0 and abs(twin.det - 1.0) < 1e-9          # never -1
    back = V3.planar_twin(twin, X)
    assert float(np.abs(np.asarray(back.R) - np.asarray(pose_t.R)).max()) < 1e-9
    assert V3.depth_order_agreement(back, by_id, edges)[0] == len(edges)


def test_estimator_recovers_twin_depth_order():
    rng, X, by_id, pose_t, edges = _near_planar()
    wrong = V3.planar_twin(pose_t, X)
    xw, _ = wrong.project(X)
    x = xw + rng.normal(0, 1.5, xw.shape)
    m = rng.random(len(x)) < 0.08
    x[m] += rng.normal(0, 9, (int(m.sum()), 2))
    pose = V3.estimate_orthographic_pose(
        X, x, scale=33.0, depth_order_edges=edges, points_by_id=by_id)
    agree, n = V3.depth_order_agreement(pose, by_id, edges)
    assert pose.det > 0.99
    assert agree >= 0.85 * n


def test_verify_staged_recovers_proper_pose():
    # zero-padded ids: lexicographic order == grid order (the
    # production _build_inputs sorts ids the same way)
    rng = np.random.default_rng(11)
    gx, gy = np.meshgrid(np.linspace(-2, 2, 14), np.linspace(-1.5, 1.5, 9))
    gx, gy = gx.ravel(), gy.ravel()
    gz = 0.12 * np.sin(gx * 1.3) * np.cos(gy * 2.0) + 0.04 * gx
    X = np.column_stack([gx, gy, gz])
    by_id = {f"p{i:03d}": tuple(map(float, X[i])) for i in range(len(X))}
    ids = sorted(by_id)
    pairs = []
    for r in range(9):
        for c in range(14):
            i = r * 14 + c
            if c < 13:
                pairs.append((ids[i], ids[i + 1]))
            if r < 8:
                pairs.append((ids[i], ids[i + 14]))
    Rt = Rotation.from_rotvec([0.45, 0.12, 0.08]).as_matrix()
    pose_t = V3.OrthographicPose(
        R=tuple(tuple(map(float, r)) for r in Rt), t=(64.0, 64.0), scale=33.0)
    edges = V3.cloud_depth_order_edges(by_id, pairs, pose=pose_t)
    wrong = V3.planar_twin(pose_t, X)
    xw, _ = wrong.project(X)
    x = xw + rng.normal(0, 1.5, xw.shape)
    m = rng.random(len(x)) < 0.04
    x[m] += rng.normal(0, 9, (int(m.sum()), 2))
    corr = {pid: (float(x[i, 0]), float(x[i, 1]))
            for i, pid in enumerate(ids)}
    r = Stage1Runner([], llr_profile=None)
    res = r._verify_staged(by_id, corr, scale=33.0, accept_median_px=4.0,
                           depth_order_edges=edges)
    assert res.accepted
    assert res.pose is not None and res.pose.det > 0.99         # proper, not mirror
    assert res.depth_order[0] >= 0.85 * len(edges)


def test_verify_staged_twin_branch_never_mirror(monkeypatch):
    # stub verify_cloud to the depth_order_inverted primary the
    # runner's twin branch exists for: acceptance must come back
    # with the PROPER planar twin (det=+1), own-median rechecked.
    import dataclasses
    import mechanisms.orchestrator.runner as R
    _rng, X, by_id, pose_t, edges = _near_planar()
    wrong = V3.planar_twin(pose_t, X)
    xw, _ = wrong.project(X)
    x = xw + _rng.normal(0, 1.5, xw.shape)
    corr = {pid: (float(x[i, 0]), float(x[i, 1]))
            for i, pid in enumerate(by_id)}   # dict order == grid order
    base = V3.verify_cloud(by_id, corr, scale=33.0,
                           accept_median_px=12.0, depth_order_edges=edges)
    stub = dataclasses.replace(
        base, accepted=False, reason="depth_order_inverted", pose=wrong,
        depth_order=(4, len(edges)), flipped_depth_order=(225, len(edges)),
        median_residual_px=2.0, n_visible=126, n_visible_matched=126)
    monkeypatch.setattr(R, "verify_cloud", lambda *a, **k: stub)
    r = Stage1Runner([], llr_profile=None)
    res = r._verify_staged(by_id, corr, scale=33.0,
                           accept_median_px=12.0, depth_order_edges=edges)
    assert res.accepted and res.reason == "ok_twin_corrected"
    assert res.pose.det > 0.99 and abs(res.pose.det - 1.0) < 1e-6
    assert res.depth_order[0] > 4
    # branch-entry guard: flipped agreement not dominating -> stands rejected
    stub2 = dataclasses.replace(stub, flipped_depth_order=(2, len(edges)))
    monkeypatch.setattr(R, "verify_cloud", lambda *a, **k: stub2)
    res2 = r._verify_staged(by_id, corr, scale=33.0,
                            accept_median_px=12.0, depth_order_edges=edges)
    assert not res2.accepted


# ------------------------------------------------------------------ 2
def _depths(frame):
    return [Depth(f"p{i}", z=5.0, sigma_z=0.1, observable=True,
                  frame_view_id=frame) for i in range(3)]


def test_require_frame_rejects_stale_despite_consistency():
    ds = _depths("tracked:3")          # internally consistent...
    with pytest.raises(ValueError):
        require_frame(ds, "tracked:9")  # ...but stale vs recorded lift view
    assert len(require_frame(ds, "tracked:3")) == 3
    # runner gate: recorded _depths_view_id governs, returns None (abstain)
    r = Stage1Runner([], enable_stage2=True)
    r._pm = SimpleNamespace(view_id="tracked:9")
    r._depths = ds
    r._depths_view_id = "tracked:9"
    assert r._build_inputs(None, [], True) is None


# ------------------------------------------------------------------ 3
def test_reinit_clears_all_stage2_state():
    r = Stage1Runner([], enable_stage2=True, enable_stage3=True)
    r._parts["x"] = {"canon": {"t1": (0, 0, 0)}}
    r._track_part["t1"] = "x"
    r._split_children["x"] = ["x:a"]
    r._keyframes.append({"view_id": "v"})
    r.child_keyframes["x"] = [{}]
    r._depths_view_id = "tracked:3"
    r._head_z_by_tid = {"t1": 1.0}
    r._head_pid_by_tid = {"t1": "p1"}
    r._head_place_by_tid = {"t1": object()}
    r._drift_by_tid = {"t1": np.zeros(2)}
    r._cur_positions = {"1": (0.0, 0.0)}
    r._stage3_prev_graph = object()
    r.stage3_scores["tracked:3"] = 1.0
    r._reinit("test_reason")
    assert r._parts == {} and r._track_part == {} and r._split_children == {}
    assert len(r._keyframes) == 0 and r.child_keyframes == {}
    assert r._depths_view_id is None
    assert r._head_z_by_tid == {} and r._head_pid_by_tid == {}
    assert r._head_place_by_tid == {} and r._drift_by_tid == {}
    assert r._cur_positions == {}
    assert r._stage3_prev_graph is None and r.stage3_scores == {}
    assert r.reinit_reasons == ["test_reason"]


def test_keyframe_track_id_snapshot():
    r = Stage1Runner([], enable_stage2=True)
    r._pm = SimpleNamespace(view_id="tracked:1", places=[
        SimpleNamespace(place_id="p1"), SimpleNamespace(place_id="p2")])
    tid = r.tracks.register("p1")
    r._retain_keyframe()
    kf = r._keyframes[-1]
    assert kf["track_ids"] == {"p1": tid}        # unregistered p2 excluded
    r.tracks.bind(tid, "p9")                      # live map pops p1...
    assert kf["track_ids"]["p1"] == tid           # ...snapshot retains it


@pytest.fixture(scope="module")
def case2():
    frames, keep = H.make_sequence(n_frames=2, step_deg=1.5, clutter=False)
    return frames, H.build_case(frames, keep, "s_case2")


def test_score_uses_child_place_map(case2):
    from mechanisms.channels_placemap.placemap import build_place_map
    from PIL import Image
    frames, case = case2
    r = Stage1Runner([case["stored"]], llr_profile=H.profile(),
                     focal_px=H.F_PX)
    r._pm = case["stored"].views[0].places
    path = "/tmp/s_child_pm.png"
    Image.fromarray(frames[1]["image"]).save(path)
    child_pm = build_place_map(path, view_id="child_pm", object_id="book")  # [Part 3] v1
    seen = []
    orig = r._pass1

    def spy(view, pm=None):
        seen.append(pm)
        return orig(view, pm)

    r._pass1 = spy
    r.child_keyframes = {"part:a": [{"place_map": child_pm}]}
    # [Build V] a STALE child-keyframe map (view_id not built for
    # the current frame) must never be scored again -- the Build S
    # "latest child map" fallback replayed the frozen t_split view
    # on every later frame.  Falls back to the current map here
    # (no tracks enrolled to part:a, so no masked subset exists).
    r._score("part:a", {})
    assert seen and all(pm is r._pm for pm in seen)
    # Same-frame reslice (view_id "<cid>@<current>") IS honoured.
    child_pm2 = build_place_map(path, view_id="part:a@%s" % r._pm.view_id,
                                object_id="book")  # [Part 3] v1
    r.child_keyframes = {"part:a": [{"place_map": child_pm2}]}
    seen.clear()
    r._score("part:a", {})
    assert seen and all(pm is child_pm2 for pm in seen)  # child's own map
    # Explicit place_map wins over everything.
    seen.clear()
    r._score("part:a", {}, place_map=child_pm)
    assert seen and all(pm is child_pm for pm in seen)
    seen.clear()
    r._score("part", {})
    assert seen and all(pm is r._pm for pm in seen)      # root: full frame


def test_reslice_child_prunes_and_fallback(case2):
    frames, case = case2
    r = Stage1Runner([case["stored"]], enable_stage2=True,
                     focal_px=H.F_PX)
    r._image = frames[1]["image"]
    r._prev_graph = case["view"].graph
    r._pm = case["stored"].views[0].places
    uv = frames[1]["obj_uv"]
    # all graph nodes as the tracked population (positions at their
    # detection anchors); child proximity selects the left subset
    r._cur_positions = {str(n): tuple(map(float, xy)) for n, xy
                        in case["view"].graph.subgraph.anchor_of_node.items()}
    left = [p for p in r._pm.places if p.anchor[0] < 64]
    ctids = [f"c{i}" for i in range(len(left))]
    meas = {t: (SimpleNamespace(anchor=p.anchor), 5.0,
                SimpleNamespace(observable=True))
            for t, p in zip(ctids, left)}
    anchors = np.array([p.anchor for p in left], float)
    mask = r._hull_mask(anchors)
    r._reslice_child("part:a", ctids, meas, mask)
    ent = r.child_keyframes["part:a"][0]
    assert ent.get("place_map") is not None
    assert ent["n_child_nodes"] < len(r._cur_positions)
    inside = sum(bool(mask[int(np.clip(round(p.anchor[1]), 0, 127)),
                             int(np.clip(round(p.anchor[0]), 0, 127))])
                 for p in ent["place_map"].places)
    assert inside >= 0.9 * len(ent["place_map"].places)   # siblings dropped
    # fallback: 2 anchors -> pruned graph below the candidate floor ->
    # unpruned rebuild recorded honestly, map still produced
    meas2 = {t: meas[t] for t in ctids[:1]}
    r._reslice_child("part:z", ctids[:1], meas2, mask)
    ent2 = r.child_keyframes["part:z"][0]
    assert ent2.get("place_map") is not None
    assert ent2.get("pruned") is False


# ------------------------------------------------------------------ 4
def _ortho_runner(canon, uv_list, baseline=1.0, far_camera=False):
    r = Stage1Runner([], enable_stage2=True)   # focal_px None -> Ortho branch
    r._image = np.zeros((128, 128, 3))
    tids = [f"t{i}" for i in range(len(uv_list))]
    r._parts["part"] = {"canon": dict(canon), "persist": Persist(n=3),
                        "baseline": baseline}
    meas = {t: (SimpleNamespace(anchor=tuple(map(float, uv))),
                5.0, None) for t, uv in zip(tids, uv_list)}
    rec = {t: (1.0, np.array([0.1, 0.1])) for t in tids}
    pm = SimpleNamespace(centroid=(500.0, 300.0), extent=100.0)
    if far_camera:
        r._cur_R = Rotation.from_rotvec([0.0, 0.5, 0.0]).as_matrix()
        r._cur_t = np.array([4.0, 0.0, 0.0])
    return r, tids, meas, rec, pm


def test_ptp_per_axis_ortho_scale():
    gx, gy = np.meshgrid(np.linspace(-2, 2, 5), np.linspace(-1, 1, 5))
    X = np.column_stack([gx.ravel(), gy.ravel(),
                         0.15 * np.sin(gx.ravel()) * np.cos(gy.ravel())])
    canon = {f"t{i}": tuple(map(float, X[i])) for i in range(len(X))}
    # uv far off-origin: flattened ptp (325) != per-axis max (100);
    # only the per-axis scale (25) fits the rigid transform.
    uv = 25.0 * X[:, :2] + np.array([500.0, 300.0])
    r, tids, meas, rec, pm = _ortho_runner(canon, uv)
    r._stage2_test_part("part", tids, meas, rec, pm)
    verdicts = [e["verdict"] for e in r.stage2_log if e["kind"] == "rigidity"]
    assert verdicts == ["rigid"]


def test_reference_cov_frozen_baseline_and_z_guard(monkeypatch):
    import mechanisms.orchestrator.runner as R
    gx, gy = np.meshgrid(np.linspace(-2, 2, 5), np.linspace(-1, 1, 5))
    X = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(25)])
    canon = {f"t{i}": tuple(map(float, X[i])) for i in range(25)}
    uv = 25.0 * X[:, :2] + np.array([500.0, 300.0])
    r, tids, meas, rec, pm = _ortho_runner(canon, uv, baseline=3.0,
                                           far_camera=True)
    seen = []
    orig = R.reference_cov

    def spy(Xr, f, baseline, sigma):
        seen.append(float(baseline))
        return orig(Xr, f, baseline, sigma)

    monkeypatch.setattr(R, "reference_cov", spy)
    r._stage2_test_part("part", tids, meas, rec, pm)
    assert seen and all(b == 3.0 for b in seen)   # never ||C_cur-C_ref||
    # Z<=0 / non-finite rows: finite PD fallback, no crash
    Xb = np.array([[1.0, 2.0, 0.0], [0.5, -1.0, 3.0],
                   [1.0, 1.0, -2.0], [0.0, 0.5, 4.0]])
    C = reference_cov(Xb, 110.0, 1.0, 2.0)
    assert np.isfinite(C).all()
    assert min(float(np.linalg.eigvalsh(c).min()) for c in C) > 0


def test_seam_band_margin_classification():
    proj = Pinhole(110.0, 64.0, 64.0)
    gx, gy = np.meshgrid(np.linspace(-2, 2, 20), np.linspace(-1.2, 1.2, 10))
    X = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 10.0)])
    s = X[:, 0].copy()
    span = np.ptp(s)
    g = np.clip((s - 0.0) / (0.35 * span) + 0.5, 0, 1)
    g = g * g * (3 - 2 * g)
    piv = np.array([0.0, 0.0, 10.0])
    Y = Rotation.from_rotvec(g[:, None] * np.array([0.0, 0.9, 0.0])).apply(X - piv) + piv
    Rb = Rotation.from_euler("yz", [0.2, 0.3]).as_matrix()
    uv0 = proj.project(Y @ Rb.T + np.array([0.5, -0.3, 0.0]))
    rng = np.random.default_rng(7)
    noise = 0.85
    uv = uv0 + rng.normal(0, noise, uv0.shape)
    sig_u = noise / 110.0 * 10.0
    cov = np.repeat((np.eye(3) * sig_u ** 2)[None], len(X), axis=0)
    kw = dict(margin=30.0)
    r6 = seam_test(X, cov, uv, s, proj, noise, np.eye(3), np.zeros(3),
                   band_margin=6.0, **kw)
    r30 = seam_test(X, cov, uv, s, proj, noise, np.eye(3), np.zeros(3),
                    band_margin=30.0, **kw)
    assert r6.model == "band"        # rigid margin no longer charged to band
    assert r30.model == "hinge"      # discriminating regime


# ------------------------------------------------------------------ 5
def _obs(pt, cov_scale=0.04, observable=True, place="p1", frame="f1"):
    return SimpleNamespace(
        place_id=place, frame_view_id=frame, observable=observable,
        point_ref=tuple(map(float, pt)),
        cov_ref=tuple(map(tuple, (np.eye(3) * cov_scale).tolist())),
        sigma_z=float(np.sqrt(cov_scale)))


def test_fuse_chained_points_drops_sentinel_and_validates():
    a, b = _obs((1, 0, 0)), _obs((1.2, 0.1, 0))
    sentinel = _obs((0, 0, 0), observable=False)
    sentinel.cov_ref = tuple(map(tuple, np.zeros((3, 3)).tolist()))
    pt, cov = fuse_chained_points([a, sentinel, b])
    # BLUE of the observable pair only (sentinel must not collapse to mean)
    L = sum(np.linalg.inv(np.asarray(o.cov_ref, float)) for o in (a, b))
    want = np.linalg.solve(L, sum(np.linalg.inv(np.asarray(o.cov_ref, float))
                                  @ np.asarray(o.point_ref, float)
                                  for o in (a, b)))
    assert np.allclose(pt, want, atol=1e-9) and cov is not None
    with pytest.raises(ValueError):
        fuse_chained_points([a, _obs((0, 0, 1), place="p2")])
    with pytest.raises(ValueError):
        fuse_chained_points([a, _obs((0, 0, 1), frame="f2")])
    with pytest.raises(ValueError):
        fuse_chained_points([sentinel])


# ------------------------------------------------------------------ 6
def test_affine_scale_none_tilted_plane():
    gx, gy = np.meshgrid(np.linspace(-2, 2, 12), np.linspace(-1.5, 1.5, 9))
    X = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    Rt = Rotation.from_rotvec([np.radians(60), 0.05, 0.0]).as_matrix()
    pose_t = V3.OrthographicPose(
        R=tuple(tuple(map(float, r)) for r in Rt), t=(64.0, 64.0), scale=20.0)
    x, _ = pose_t.project(X)
    pose = V3.estimate_orthographic_pose(X, x, scale=None)
    assert pose.scale == pytest.approx(20.0, rel=0.02)
    assert abs(pose.det - 1.0) < 1e-6


# ------------------------------------------------------------------ 7
def test_global_scale_regions_independent():
    def pm(anchors):
        return SimpleNamespace(
            places=[SimpleNamespace(anchor=tuple(map(float, a)))
                    for a in anchors])

    A = ([(x, 50.0) for x in np.linspace(44, 56, 13)]
         + [(200.0, 200.0), (201.0, 200.0), (199.0, 200.0)])   # in disk B
    B = ([(x, 200.0) for x in np.linspace(176, 224, 13)]
         + [(50.0, 50.0), (51.0, 50.0), (49.0, 50.0)])        # in disk A
    sx, sy = _global_scale(pm(A), pm(B), region_a=(50, 50, 16),
                           region_b=(200, 200, 48))
    # kept extents 10.8 (A in its disk) / 43.2 (B in its disk) -> 4.0;
    # the pre-S leak (A's region applied to B) would keep only B's
    # distractor cluster and give ~0.3.
    assert sx == pytest.approx(4.0, rel=1e-6)
    assert sy == pytest.approx(1.0)


# ------------------------------------------------------------------ 8
def _box(rng, c, s, n=40):
    return np.column_stack([c[k] + rng.normal(0, s[k], n) for k in range(3)])


def _legs(seed, noise=0.0):
    rng = np.random.default_rng(seed)
    clouds = [_box(rng, (x, y, 0.5), (0.1, 0.1, 0.5))
              for x, y in [(-1, -1), (1, -1), (-1, 1), (1, 1)]]
    clouds.append(_box(rng, (0, 0, 1.1), (1.2, 1.2, 0.08)))
    if noise:
        clouds = [c + rng.normal(0, noise, c.shape) for c in clouds]
    return clouds


def _spokes(seed):
    rng = np.random.default_rng(seed)
    clouds = []
    for ang in (0.5, 0.5 + np.pi / 2, 0.5 + np.pi, 0.5 + 3 * np.pi / 2):
        d = np.array([np.cos(ang), np.sin(ang), 0.0])
        clouds.append(d * 1.0 + rng.normal(0, 0.1, (40, 3))
                      + np.outer(rng.normal(0, 0.5, 40), d))
    clouds.append(_box(rng, (0, 0, 0.1), (0.35, 0.35, 0.1)))
    return clouds


def test_partgraph_legs_vs_spokes():
    A = PG.build(_legs(7), top=4)
    B = PG.build(_legs(7, noise=0.01), top=4)
    s_leg, pairs = PG.match(A, B, 0.0)
    assert len(pairs) == 5
    C = PG.build(_spokes(7), top=4)
    s_spk, _ = PG.match(A, C, 0.0)
    assert s_spk < s_leg


def test_partgraph_polarity_abstains_isotropic_top():
    rng = np.random.default_rng(3)
    ball = _box(rng, (0, 0, 0), (0.5, 0.5, 0.5))
    other = _box(rng, (2, 0, 0), (0.4, 0.4, 0.05))
    G = PG.build([ball, other], top=0)     # isotropic "top"
    assert np.isnan(G.edges[..., 2]).all()  # polarity abstains


def test_partgraph_dustbin_4_vs_6():
    A = PG.build(_legs(7)[:4], top=None)
    B = PG.build(_legs(7) + [_box(np.random.default_rng(1), (3, 3, 0),
                                   (0.2, 0.2, 0.2))], top=4)
    score, pairs = PG.match(A, B, 0.0)
    assert np.isfinite(score) and len(pairs) <= 4


def test_partgraph_calibrate_permutation_null():
    A = PG.build(_legs(7), top=4)
    B = PG.build(_legs(7, noise=0.01), top=4)
    cal = PG.calibrate([(A, B)], [0.0, 0.2, 0.4], seed=0, n_perm=10)
    assert cal is not None
    z, thr = cal
    assert PG.match(A, B, z)[0] > thr


def _inject_legs(r, seed=7):
    clouds = _legs(seed)
    for i, X in enumerate(clouds):
        r._parts[f"p{i}"] = {"canon": {f"t{i}_{j}": tuple(map(float, pt))
                                       for j, pt in enumerate(X)}}


def test_stage3_top_unambiguous_only():
    clouds = _legs(7)
    assert Stage1Runner._stage3_top(clouds) == 4          # only the slab is flat
    clouds2 = clouds + [_box(np.random.default_rng(2), (3, 0, 1.1),
                             (1.2, 1.2, 0.08))]
    assert Stage1Runner._stage3_top(clouds2) is None      # two slabs: ambiguous


def test_stage3_non_stacking_and_abstention():
    r = Stage1Runner([], enable_stage2=True, enable_stage3=True)
    r._stage3_update("v0")                                # <2 parts: abstain
    assert r.stage3_scores == {}
    assert any(e["kind"] == "partgraph_abstain" for e in r.stage3_log)
    _inject_legs(r)
    r._stage3_update("v1")
    assert r.stage3_scores == {}                          # first graph: no match
    r._parts["p0"]["canon"]["t0_new"] = (0.0, 0.0, 0.0)    # signature change
    r._stage3_update("v2")
    assert "v2" in r.stage3_scores and np.isfinite(r.stage3_scores["v2"])
    ent = [e for e in r.stage3_log if e.get("view_id") == "v2"][0]
    assert ent["functional"] is None                      # L6c abstained
    assert r.totals() == {} and r.evidence.log == []      # never stacked


def test_drift_uses_anchor_predicted_residuals():
    calls = []

    def fake_anchor(obs, reasons, _allow):
        calls.append(list(reasons))
        return AnchorResult(Status.REJECTED)

    def ctrl():
        return KeyframeController(
            Ports(anchor=fake_anchor, accumulate=lambda *a: None,
                  reinit=lambda r: None), sigma_px=1.0, patch_radius=0.1)

    info = {f"t{i}": 1.0 for i in range(5)}
    small = {f"t{i}": np.array([0.1, 0.0]) for i in range(5)}
    big = {f"t{i}": np.array([10.0, 0.0]) for i in range(5)}
    ctrl().step([PartObs("part", dict(info), residual_px=small,
                         drift_residual_px=big)])
    assert calls and "drift" in calls[-1]     # anchor-predicted drift fires
    calls.clear()
    ctrl().step([PartObs("part", dict(info), residual_px=big,
                         drift_residual_px=small)])
    assert all("drift" not in c for c in calls)  # post-L2 size ignored
