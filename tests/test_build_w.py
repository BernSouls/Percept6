"""Build W gates: remaining Build V code bugs (docs/verification/
w-summary.md).

 1 _stage2_split keyframe replay: degenerate keyframes (<2 child
   pins) are SKIPPED (never scored as place_map=None == current
   frame), and built masked child maps carry the CHILD's own
   recomputed centroid/extent (weighted frame, extent > 0).
 2 Evidence persists across _reinit: pre-reinit entries survive in
   totals() via an immutable archive; all transient Stage-2/3
   geometry resets so recycled track/part ids inherit zero stale
   state; archive + live log partition history exactly once (no
   double-count across recycled part ids).
 3 _verify_staged >80deg depth-order retry verifies np.isfinite
   and det > 0 on both the seed pose (r.pose.R) and the retry
   pose (_r8.pose.R) before trusting either.

(Tracks A/B -- Bonn RGB-D Dynamic GT-depth ruler and SegTrack v2 /
FBMS-59 masked animal evaluation -- are deferred until the real
dataset slices are uploaded; see w-summary.md.)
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
from mechanisms.orchestrator.runner import Stage1Runner


def Rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0],
                     [np.sin(a), np.cos(a), 0],
                     [0, 0, 1.0]])


def _runner(**kw):
    kw.setdefault("enable_stage2", True)
    return Stage1Runner([], **kw)


# ------------------------------------------------ #2 evidence persistence
def test_evidence_survives_reinit_totals():
    r = _runner()
    r.evidence.log.append(("part", "k0", "objX", 2.0))
    r.evidence.log.append(("part", "k0", "objY", -1.0))
    assert r.totals() == {"objX": 2.0, "objY": -1.0}
    r._reinit("mostly unattached")
    assert r.evidence.log == []                    # live segment restarts
    assert r.evidence.n_total == 2                 # ... history kept
    assert r.totals() == {"objX": 2.0, "objY": -1.0}
    # a second (empty-segment) reinit neither loses nor duplicates
    r._reinit("mostly unattached")
    assert r.totals() == {"objX": 2.0, "objY": -1.0}
    assert r.evidence.n_total == 2


def test_reinit_zero_stale_geometry():
    r = _runner()
    r._parts = {"part:a": {"canon": {"t00001": np.zeros(3)}}}
    r._track_part = {"t00001": "part:a"}
    r._split_children = {"part": ["part:a", "part:b"]}
    r.child_keyframes = {"part:a": [{"place_map": NS()}]}
    r._par_R_anchor = {"part:a": np.eye(3)}
    r._head_pid_by_tid = {"t00001": "part:a"}
    r._head_z_by_tid = {"t00001": 3.0}
    r._head_place_by_tid = {"t00001": NS()}
    r._deform = object()
    r.evidence.log.append(("part:a", "k0", "objX", 4.0))
    r._reinit("drift")
    # transient Stage-2/3 state fully reset ...
    assert r._parts == {} and r._track_part == {}
    assert r._split_children == {} and r.child_keyframes == {}
    assert r._par_R_anchor == {} and r._deform is None
    assert r._head_pid_by_tid == {} and r._head_z_by_tid == {}
    assert r._head_place_by_tid == {}
    assert r._depths_view_id is None
    assert not r._is_split_child("part:a")
    assert r._leaf_children("part") == []
    # ... while evidence survived the wipe
    assert r.totals() == {"objX": 4.0}
    # recycled track id enrolls into a FRESH part: no child state
    r._track_part["t00001"] = "part"
    r._parts["part"] = {"canon": {"t00001": np.zeros(3)}}
    assert not r._is_split_child("part")
    assert r._leaf_children("part") == []
    assert r.totals() == {"objX": 4.0}


def test_no_double_count_recycled_part_id():
    r = _runner()
    r.evidence.log.append(("part", "seg1", "objX", 2.0))
    r._reinit("mostly unattached")
    # recycled part id "part" scores again in the new segment
    r.evidence.log.append(("part", "seg2", "objX", 3.0))
    assert r.totals() == {"objX": 5.0}
    assert r.evidence.n_total == 2
    # exact-once partition across the reinit boundary
    assert r.evidence.archive + r.evidence.log == [
        ("part", "seg1", "objX", 2.0), ("part", "seg2", "objX", 3.0)]
    # drop_part on the recycled id prunes ONLY the live segment;
    # the archived segment is immutable (no deletion, no recount)
    r.evidence.drop_part("part")
    assert r.totals() == {"objX": 2.0}
    assert r.evidence.archive == [("part", "seg1", "objX", 2.0)]


# ------------------------------------------- #1 keyframe replay in split
def test_split_keyframe_skip_and_masked_frame():
    import dense_harness as H
    from dataclasses import replace as _rep
    frames, keep = H.make_sequence(n_frames=2, step_deg=1.5,
                                   clutter=False)
    case = H.build_case(frames, keep, "w_kf")
    r = Stage1Runner([case["stored"]], enable_stage2=True,
                     focal_px=H.F_PX)
    r._image = frames[1]["image"]
    r._prev_graph = case["view"].graph
    r._pm = case["stored"].views[0].places
    r._cur_R = np.eye(3)
    r._cur_t = np.zeros(3)
    r._cur_positions = {str(n): tuple(map(float, xy)) for n, xy
                        in case["view"].graph.subgraph.anchor_of_node.items()}
    pm = r._pm
    places = list(pm.places)
    assert len(places) >= 6
    # kf_degen snapshot: p0->ta0 (child A's ONLY pin), p1..p3->tb*,
    # p4->tz9 (unassigned); kf_ok snapshot: p0/p4/p5 -> ta0/ta1/ta2.
    # [Build X] the replay floor is now <3 pins (match_pair parity),
    # so kf_ok carries three child-A pins to remain scorable.
    snap = {places[0].place_id: "ta0", places[1].place_id: "tb0",
            places[2].place_id: "tb1", places[3].place_id: "tb2",
            places[4].place_id: "tz9"}
    kf2_pm = _rep(pm, places=(places[0], places[4], places[5]),
                  readouts=(pm.readouts[0], pm.readouts[4],
                            pm.readouts[5]))
    snap2 = {places[0].place_id: "ta0", places[4].place_id: "ta1",
             places[5].place_id: "ta2"}
    r._keyframes = [
        {"view_id": "kf_degen", "place_map": pm, "track_ids": snap},
        {"view_id": "kf_ok", "place_map": kf2_pm, "track_ids": snap2},
    ]
    r._parts = {"part": {"canon": {}, "R_ref": np.eye(3),
                         "t_ref": np.zeros(3)}}
    tids = ["ta0", "ta1", "ta2", "tb0", "tb1", "tb2"]
    s_coord = np.array([-2.0, -1.0, -0.5, 1.0, 2.0, 3.0])
    meas = {t: (NS(anchor=np.array([50.0 + 10 * i, 60.0])), 5.0,
                NS(observable=True)) for i, t in enumerate(tids)}
    calls = []

    def _spy(pid, info, place_map=None):
        calls.append((pid, place_map))
        return {}

    r.evidence.score = _spy
    r._stage2_split("part", tids, s_coord, 0.0, meas)
    cid_a = r._track_part["ta0"]
    cid_b = r._track_part["tb0"]
    assert cid_a != cid_b
    a_maps = [m for pid_, m in calls if pid_ == cid_a]
    b_maps = [m for pid_, m in calls if pid_ == cid_b]
    # child A: kf_degen (1 pin) SKIPPED -- scored only via kf_ok,
    # with a built 3-place masked map (never place_map=None)
    assert len(a_maps) == 1 and a_maps[0] is not None
    assert len(a_maps[0].places) == 3
    # child B: kf_degen scored with a 3-place masked map; kf_ok
    # contributes nothing (0 pins -> info empty)
    assert len(b_maps) == 1 and b_maps[0] is not None
    assert len(b_maps[0].places) == 3
    # masked map carries the CHILD's own weighted frame, not the
    # unmasked parent map's centroid/extent
    kept = [places[1], places[2], places[3]]
    pts = np.array([p.anchor for p in kept], float)
    wts = np.clip(np.array([p.figure_weight for p in kept], float),
                  0.0, 1.0)
    cen = (pts * wts[:, None]).sum(axis=0) / wts.sum()
    assert np.allclose(b_maps[0].centroid, cen)
    assert not np.allclose(b_maps[0].centroid, pm.centroid)
    rr = np.linalg.norm(pts - cen, axis=1)
    order = np.argsort(rr, kind="mergesort")
    cum = np.cumsum(wts[order]) / wts.sum()
    p90 = float(rr[order[min(int(np.searchsorted(cum, 0.90)),
                             len(rr) - 1)]])
    assert abs(b_maps[0].extent - max(2.0 * p90, 8.0)) < 1e-9
    assert b_maps[0].extent > 0


# -------------------------------------- #3 >80deg retry finite/det guards
from dataclasses import dataclass as _dc


@_dc
class _FakeResult:
    # dataclass (not NS): the >80deg retry applies
    # dataclasses.replace() to accepted results, as with the
    # real VerifyResult.
    accepted: bool
    reason: str
    pose: object
    flipped_depth_order: tuple = (0, 0)
    depth_order: tuple = (5, 5)
    median_residual_px: float = 1.0
    n_visible_matched: int = 8
    n_visible: int = 8


def _fake_result(R, accepted=False, reason="depth_order_inverted"):
    return _FakeResult(accepted=accepted, reason=reason,
                       pose=NS(R=np.asarray(R, float)))


def test_verify_staged_gt80_finite_det_guards(monkeypatch):
    cube = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.)
                     for z in (-1., 1.)], float)   # non-planar cloud
    monkeypatch.setattr(Rmod, "_corr_arrays",
                        lambda c, co, kw: (None, cube, None))
    kw = dict(depth_order_edges={("a", "b")}, accept_median_px=2.0,
              min_correspondences=4, min_visible_fraction=0.5)

    def run(queue):
        seen = []

        def fake(cloud, corr, **k):
            seen.append(k)
            return queue.pop(0)

        monkeypatch.setattr(Rmod, "verify_cloud", fake)
        r = _runner()
        r._staged_scale = None
        out = r._verify_staged({}, {}, **dict(kw))
        return out, seen

    # positive: valid >80deg seed, proper retry pose -> accepted
    out, seen = run([_fake_result(Rz(100.0)),
                     _fake_result(np.eye(3), accepted=True,
                                  reason="ok")])
    assert out.accepted and out.reason == "ok_depth_order_dropped_gt80"
    assert len(seen) == 2 and seen[1].get("depth_order_edges") == ()

    # retry pose improper (det<0 reflection): rejection stands
    out, seen = run([_fake_result(Rz(100.0)),
                     _fake_result(np.diag([1.0, 1.0, -1.0]),
                                  accepted=True, reason="ok")])
    assert not out.accepted and out.reason == "depth_order_inverted"
    assert len(seen) == 2

    # non-finite seed pose: no retry, original result untouched
    bad = _fake_result(np.full((3, 3), np.nan))
    out, seen = run([bad])
    assert out is bad and len(seen) == 1

    # improper (det<0) seed pose: no retry either
    ref = _fake_result(np.diag([1.0, 1.0, -1.0]))
    out, seen = run([ref])
    assert out is ref and len(seen) == 1
