"""Build X gates: 5 live-verified production bugs in p6ext/runner.py
(docs/verification/x-summary.md).

 1 cov_ref is NOT rescaled by (sigma/2)^2: frozen enrollment
   covariances (actual sigma_z^2) enter chi2 unscaled at any live
   sigma (whitener already adds sigma^2 * I_2 for live noise).
 2 _refresh_2d preserves fg_mask and the CURRENT view_id (stored
   in step_frame as _cur_view_id), falling back to the map's own
   id only when no current view was recorded.
 3 Phase-B projector: centered depths (z<=0, no focal) fall back
   to Ortho(1.0) on raw pixel coords instead of feeding Z<=0 into
   Pinhole; positive depths or a calibrated focal keep Pinhole.
 4 One shared _mask_place_map helper (weighted centroid + p90
   extent) behind _child_masked_map and split-keyframe replay,
   with a <3 places floor matching match_pair.
 5 Unobservable hygiene + opt-in trust_caller_pose: no stale-_pm
   re-association and no rvec-substituted Drift on unobservable
   frames; a trusted valid caller pose bypasses the 2D ego
   abstention for map building/parallax (default OFF).
"""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts"))

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import mechanisms.orchestrator.runner as Rmod
from mechanisms.motion_ego_rigidity.projectors import Ortho, Pinhole
from mechanisms.motion_ego_rigidity.rigidity import Persist
from mechanisms.orchestrator.runner import Stage1Runner


def Rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0],
                     [np.sin(a), np.cos(a), 0],
                     [0, 0, 1.0]])


def _runner(**kw):
    kw.setdefault("enable_stage2", True)
    return Stage1Runner([], **kw)


# ------------------------------------------------ #1 cov_ref unscaled
def test_cov_ref_not_scaled_by_sigma(monkeypatch):
    r = _runner()
    r._image = np.zeros((128, 128, 3), np.uint8)
    tids = ["t%d" % i for i in range(6)]
    canon = {t: np.array([float(i), float((i * i) % 5), 5.0])
             for i, t in enumerate(tids)}
    cov_ref = {}
    for i, t in enumerate(tids):
        A = np.array([[1.0, 0.3 * i, 0.0], [0.0, 1.0, 0.2],
                      [0.1, 0.0, 2.0]])
        cov_ref[t] = A @ A.T * (0.01 * (i + 1))
    r._parts = {"part": {"canon": canon, "cov_ref": cov_ref,
                         "persist": Persist(), "R_ref": np.eye(3),
                         "t_ref": np.zeros(3)}}
    meas = {t: (NS(anchor=np.array([50.0 + 10 * i, 60.0])), 5.0,
                NS(observable=True)) for i, t in enumerate(tids)}
    captured = {}

    def fake_rigidity(X_ref, cov, uv, mask, proj, sigma, R0, t0,
                      flag, relief_px=None):
        captured["cov"] = np.array(cov, float)
        captured["sigma"] = sigma
        return "rigid"

    monkeypatch.setattr(Rmod, "rigidity_test", fake_rigidity)
    pm = NS(centroid=(64.0, 64.0), extent=100.0)
    for resid in (2.0, 4.0, 8.0):
        rec = {t: (None, np.array([resid, 0.0])) for t in tids}
        r._stage2_test_part("part", tids, meas, rec, pm)
        assert captured["sigma"] >= resid - 1e-9
        for i, t in enumerate(tids):
            # frozen enrollment covariance enters UNSCALED at any
            # live sigma (pre-X: multiplied by (sigma/2)^2 -- 4x at
            # resid=4, 16x at resid=8)
            assert np.allclose(captured["cov"][i], cov_ref[t]), (resid, i)


# --------------------------------------- #2 _refresh_2d mask/view hygiene
def test_refresh_2d_preserves_fg_mask_and_view_id(monkeypatch):
    r = _runner()
    mask = np.zeros((128, 128), bool)
    mask[40:80, 40:80] = True
    seen = {}

    def fake_build(prev_graph, image, positions, view_id=None,
                   object_id=None, prev_geoms=None, **kw):
        seen.update(view_id=view_id, kw=kw)
        return NS(view_id=view_id, object_id=object_id), {}, False

    monkeypatch.setattr(Rmod, "build_tracked_map", fake_build)
    r._prev_graph = NS()
    r._image = np.zeros((128, 128, 3), np.uint8)
    r._positions2d = {"n1": (10.0, 10.0)}
    r._pm = NS(view_id="tracked:3", object_id="part")
    r._frame_fg_mask = mask
    r._cur_view_id = "tracked:42"
    assert r._refresh_2d(NS()) is True
    assert seen["view_id"] == "tracked:42"        # current, not stale
    #: [Part 3] fg_mask was a v2-only placemap param: no longer
    #: forwarded to build_tracked_map; the runner's frame-mask
    #: STATE must survive the refresh untouched instead.
    assert "fg_mask" not in seen["kw"]
    assert r._frame_fg_mask is mask                # mask state preserved
    assert r._pm.view_id == "tracked:42"
    # fallback: nothing recorded this frame -> map's own id stands
    r._cur_view_id = None
    r._pm = NS(view_id="tracked:3", object_id="part")
    assert r._refresh_2d(NS()) is True
    assert seen["view_id"] == "tracked:3"


# ------------------------------------- #4 shared masked-map helper + floor
def test_mask_place_map_helper_and_floor():
    import dense_harness as H
    frames, keep = H.make_sequence(n_frames=2, step_deg=1.5,
                                   clutter=False)
    case = H.build_case(frames, keep, "x_mask")
    r = _runner()
    pm = case["stored"].views[0].places
    r._pm = pm
    idx = [0, 1, 2]
    masked = r._mask_place_map(pm, idx)
    kept = [pm.places[i] for i in idx]
    assert [p.place_id for p in masked.places] == \
        [p.place_id for p in kept]
    pts = np.array([p.anchor for p in kept], float)
    wts = np.clip(np.array([p.figure_weight for p in kept], float),
                  0.0, 1.0)
    cen = (pts * wts[:, None]).sum(axis=0) / wts.sum()
    assert np.allclose(masked.centroid, cen)
    rr = np.linalg.norm(pts - cen, axis=1)
    order = np.argsort(rr, kind="mergesort")
    cum = np.cumsum(wts[order]) / wts.sum()
    p90 = float(rr[order[min(int(np.searchsorted(cum, 0.90)),
                             len(rr) - 1)]])
    assert abs(masked.extent - max(2.0 * p90, 8.0)) < 1e-9
    assert masked.extent > 0
    # <3 floor: a part with 2 visible places gets NO masked map
    # (match_pair floor), with 3 it gets the child-local map
    pids = [p.place_id for p in pm.places[:3]]
    tids3 = [r.tracks.register(p) for p in pids]
    r._track_part = {tids3[0]: "part:x", tids3[1]: "part:x"}
    assert r._child_masked_map("part:x") is None
    r._track_part[tids3[2]] = "part:x"
    m3 = r._child_masked_map("part:x")
    assert m3 is not None and len(m3.places) == 3
    assert np.allclose(m3.centroid, cen)


# ------------------------------------------------------- step_frame drives
def _drive(monkeypatch, *, focal=None, trust=False):
    import dense_harness as H
    frames, keep = H.make_sequence(n_frames=2, step_deg=1.5,
                                   clutter=False)
    case = H.build_case(frames, keep, "x_drive")
    r = Stage1Runner([case["stored"]], focal_px=focal,
                     trust_caller_pose=trust)
    obs_box = []
    r.controller.step = lambda obs_list: obs_box.append(obs_list) or "t"
    graph = case["view"].graph
    items = list(graph.subgraph.anchor_of_node.items())
    tracked_ids = [n for n, _ in items]
    prev_xy = np.array([xy for _, xy in items], float)
    bg_mask = np.zeros(len(prev_xy), bool)
    # ego.py needs >=12 background witnesses spread over >=4 grid
    # cells: take ~150 evenly spread rows as witnesses.
    bg_mask[::max(1, len(prev_xy) // 150)] = True
    build_calls = []
    _orig_build = Rmod.build_tracked_map

    def _spy_build(*a, **k):
        build_calls.append(k)
        return _orig_build(*a, **k)

    monkeypatch.setattr(Rmod, "build_tracked_map", _spy_build)
    return NS(r=r, obs_box=obs_box, graph=graph,
              tracked_ids=tracked_ids, prev_xy=prev_xy,
              bg_mask=bg_mask, image=frames[1]["image"],
              build_calls=build_calls)


def _step(d, view_id, shift, **kw):
    kw.setdefault("image", d.image)
    kw.setdefault("prev_xy", d.prev_xy)
    kw.setdefault("cur_xy", d.prev_xy + np.array(shift, float))
    kw.setdefault("bg_mask", d.bg_mask)
    kw.setdefault("tracked_ids", d.tracked_ids)
    kw.setdefault("object_id", "part")
    kw.setdefault("prev_graph", d.graph)
    return d.r.step_frame(view_id=view_id, **kw)


# ------------------------------------------- #3 Phase-B Z<=0 projector guard
def test_phaseb_centered_depths_fall_back_to_ortho(monkeypatch):
    d = _drive(monkeypatch, focal=None)
    r = d.r
    _step(d, "tracked:0", [2.0, 0.0])
    assert r._pm is not None and r._pm.view_id == "tracked:0"
    assert r._cur_view_id == "tracked:0"          # [fix #2 storage]
    seen = []

    class SpyDG(Rmod.DeformGraph):
        def __init__(self, proj, sigma_px=1.0, **kw):
            seen.append(type(proj).__name__)
            super().__init__(proj, sigma_px=sigma_px, **kw)

    monkeypatch.setattr(Rmod, "DeformGraph", SpyDG)
    # centered depths (half <= 0), no focal -> Ortho(1.0) + raw px rest
    pl = list(r._pm.places)
    vid = r._pm.view_id
    depths = [NS(place_id=p.place_id,
                 z=float(i - len(pl) // 2) * 0.1, sigma_z=0.05,
                 observable=True, frame_view_id=vid)
              for i, p in enumerate(pl)]
    _step(d, "tracked:1", [4.0, 0.0], depths=depths)
    assert seen and seen[0] == "Ortho"
    assert isinstance(r._deform.proj, Ortho)
    anchors_x = {float(p.anchor[0]) for p in pl}
    assert any(float(v[0]) in anchors_x
               for v in r._deform.rest.values())   # raw px, not (px-c)*z/f
    # ego observable + head places -> Drift populated (abstention is
    # conditional on ego_T, proven empty in the #5 gate)
    obs = d.obs_box[-1][0]
    assert obs.drift_residual_px
    # all-positive depths next frame -> Pinhole (graph rebuilt)
    depths3 = [NS(place_id=p.place_id, z=5.0, sigma_z=0.05,
                  observable=True, frame_view_id=r._pm.view_id)
               for p in r._pm.places]
    _step(d, "tracked:2", [6.0, 0.0], depths=depths3)
    assert seen[-1] == "Pinhole"
    assert isinstance(r._deform.proj, Pinhole)


# ------------------------------------- #5 unobservable hygiene + trust bypass
def test_unobservable_hygiene_and_trust_bypass(monkeypatch):
    unobs = lambda *a, **k: ("unobservable", None)  # noqa: E731

    # --- default OFF: observable frame builds; unobservable frame
    # --- must not build, must not assemble against the stale map
    d = _drive(monkeypatch)
    r = d.r
    _step(d, "tracked:0", [2.0, 0.0])
    assert r._pm is not None and r._pm.view_id == "tracked:0"
    n_builds = len(d.build_calls)
    monkeypatch.setattr(Rmod, "estimate_ego", unobs)
    _step(d, "tracked:1", [4.0, 0.0])
    assert len(d.build_calls) == n_builds          # no rebuild
    assert r._pm.view_id == "tracked:0"            # frozen map kept
    assert r.frame_log[-1]["tracked_map"] is False
    obs = d.obs_box[-1][0]
    assert obs.info == {}                          # no stale re-association
    assert obs.drift_residual_px == {}             # abstain, never rvec

    # --- trust ON + valid caller pose: bypass proceeds
    d2 = _drive(monkeypatch, trust=True)
    monkeypatch.setattr(Rmod, "estimate_ego", unobs)
    r2 = d2.r
    _step(d2, "tracked:0", [2.0, 0.0],
          R_cam_part=np.eye(3), c_cam=np.zeros(3))
    assert len(d2.build_calls) >= 1                # map built anyway
    assert r2._pm is not None and r2._pm.view_id == "tracked:0"
    obs = d2.obs_box[-1][0]
    assert len(obs.info) > 0                       # assembly proceeded
    assert obs.drift_residual_px == {}             # ego_T None -> abstain
    # caller-pose parallax proceeds on trusted frames
    _step(d2, "tracked:1", [4.0, 0.0],
          R_cam_part=Rz(10.0), c_cam=np.zeros(3))
    assert r2.frame_log[-1]["parallax_rad"] > 0.1
    assert r2._cur_view_id == "tracked:1"

    # --- trust ON but INVALID caller pose: no bypass (legacy)
    d3 = _drive(monkeypatch, trust=True)
    monkeypatch.setattr(Rmod, "estimate_ego", unobs)
    _step(d3, "tracked:0", [2.0, 0.0],
          R_cam_part=np.diag([1.0, 1.0, -1.0]), c_cam=np.zeros(3))
    assert d3.build_calls == []
    assert d3.r._pm is None
