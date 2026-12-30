"""Build Z3 gates: closed-loop wiring (top-down belief decay/ablation,
ego suppression, internal video->3D build, 2D split -> Stage 3,
_ref2d grace hysteresis).  See docs/verification/z3-summary.md."""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from mechanisms.motion_ego_rigidity.ego import EgoRegime
from mechanisms.motion_ego_rigidity.keyframe import TopDownBelief
from mechanisms.orchestrator.runner import Stage1Runner, top_down_attention_mask

IMG = np.zeros((128, 128, 3), np.uint8)


def _step(r, prev, cur, bg, tids, vid, **kw):
    return r.step_frame(image=IMG, prev_xy=np.asarray(prev, float),
                        cur_xy=np.asarray(cur, float),
                        bg_mask=np.asarray(bg, bool),
                        tracked_ids=list(tids), view_id=vid,
                        object_id="part", **kw)


def _seeded_belief(**kw):
    base = dict(active=True, source="2d_common_fate", object_id="part",
                confidence=0.9, expected_fg_points=((64.0, 64.0),),
                expected_fg_bbox=(40.0, 40.0, 90.0, 90.0),
                part_labels={"a": "part"}, suppress_from_ego=("a",))
    base.update(kw)
    return TopDownBelief(**base)


# 1 ------------------------------------------------------- decay (anti-hallucination)
def test_top_down_decay_within_3_frames():
    r = Stage1Runner([], enable_top_down_feedback=True)
    r.controller.step = lambda obs_list: "t"
    r.last_top_down_belief = _seeded_belief(confidence=1.0)
    pts = np.array([[20 + 15 * i, 30 + 10 * i] for i in range(6)], float)
    states = []
    for t in range(3):
        _step(r, pts, pts, np.ones(6, bool), [], f"tracked:{t}")
        states.append(r.last_top_down_belief.active)
    assert states[0] is True            # x0.7 -> 0.7 still >= 0.6
    assert states[1] is False           # x0.7 -> 0.49 < 0.6, within <=3
    assert r.top_down_decay_events >= 1
    b = r.last_top_down_belief
    assert b.suppress_from_ego == ()
    assert b.expected_fg_points == ()
    assert b.expected_fg_bbox is None
    assert int(top_down_attention_mask(IMG.shape, b).sum()) == 0


# 2 ------------------------------------------------------- top-down helps ego
def _poisoned_scene():
    rng = np.random.default_rng(3)
    gx, gy = np.meshgrid(np.linspace(10, 118, 6), np.linspace(10, 118, 6))
    static = np.c_[gx.ravel(), gy.ravel()]                       # 36 spread bg
    ox, oy = np.meshgrid(np.linspace(46, 84, 10), np.linspace(46, 84, 11))
    obj = np.c_[ox.ravel(), oy.ravel()] + rng.normal(0, 1.0, (110, 2))
    prev = np.vstack([static, obj])
    cur = prev.copy()
    cur[len(static):] += rng.normal(0, 12.0, obj.shape)          # chaotic object
    return prev, cur, obj


def test_top_down_suppression_restores_ego():
    prev, cur, obj = _poisoned_scene()
    bg = np.ones(len(prev), bool)        # driver mislabels everything bg
    # control: ego gate on, no feedback -> poisoned witnesses abstain
    rc = Stage1Runner([], enable_ego_gate=True)
    rc.controller.step = lambda obs_list: "t"
    _step(rc, prev, cur, bg, [], "tracked:0")
    assert rc.last_ego_obs.regime is EgoRegime.UNOBSERVABLE
    # feedback on: belief points suppress the object rows from ego
    r = Stage1Runner([], enable_ego_gate=True, enable_top_down_feedback=True)
    r.controller.step = lambda obs_list: "t"
    r.last_top_down_belief = _seeded_belief(
        expected_fg_points=tuple(map(tuple, obj)),
        expected_fg_bbox=(40.0, 40.0, 90.0, 90.0), suppress_from_ego=())
    _step(r, prev, cur, bg, [], "tracked:0")
    assert r.last_ego_obs.regime is EgoRegime.STATIC
    assert r.last_ego_obs.drift_valid


# 6 ------------------------------------------------------- single-channel ablation
def test_ablate_top_down_ego_only():
    prev, cur, obj = _poisoned_scene()
    bg = np.ones(len(prev), bool)
    r = Stage1Runner([], enable_ego_gate=True, enable_top_down_feedback=True,
                     ablate_top_down=("ego",))
    r.controller.step = lambda obs_list: "t"
    r.last_top_down_belief = _seeded_belief(
        expected_fg_points=tuple(map(tuple, obj)),
        expected_fg_bbox=(40.0, 40.0, 90.0, 90.0), suppress_from_ego=())
    _step(r, prev, cur, bg, [], "tracked:0")
    # ego channel disabled -> still poisoned/unobservable ...
    assert r.last_ego_obs.regime is EgoRegime.UNOBSERVABLE
    # ... but grouping/attention channels remain live
    b = r.last_top_down_belief
    assert b.active and b.part_labels
    assert int(top_down_attention_mask(IMG.shape, b).sum()) > 0


# 5 ------------------------------------------------------- ref2d grace hysteresis
def test_ref2d_grace_hysteresis():
    r = Stage1Runner([], enable_rigidity_2d=True)
    r.controller.step = lambda obs_list: "t"
    grid = np.array([[15 + 12 * (i % 6), 20 + 14 * (i // 6)]
                     for i in range(12)], float)
    ids0 = [f"t{i}" for i in range(12)]
    _step(r, grid, grid + [3, 0], np.zeros(12, bool), ids0, "tracked:0")
    persist0 = r._persist2d["part"]
    dip_ids = ids0[:4] + [f"n{i}" for i in range(8)]      # overlap 4 < 6
    dip_prev = np.vstack([grid[:4] + [3, 0], grid[4:12]])
    _step(r, dip_prev, dip_prev + [2, 0], np.zeros(12, bool), dip_ids,
          "tracked:1")
    assert r.ref2d_refreshes == 0 and r.ref2d_grace_hits >= 1
    assert r._persist2d["part"] is persist0               # NOT wiped
    assert set(r._ref2d["part"]) == set(ids0)
    # healthy frame resets the streak (non-consecutive dips don't add up)
    _step(r, grid + [5, 0], grid + [7, 0], np.zeros(12, bool), ids0,
          "tracked:2")
    assert r.ref2d_refreshes == 0
    _step(r, dip_prev, dip_prev + [2, 0], np.zeros(12, bool), dip_ids,
          "tracked:3")
    assert r.ref2d_refreshes == 0                         # streak back to 1
    _step(r, dip_prev + [2, 0], dip_prev + [4, 0], np.zeros(12, bool),
          dip_ids, "tracked:4")
    assert r.ref2d_refreshes == 1                         # 2nd consecutive: refresh
    assert r._persist2d["part"] is not persist0
    assert set(r._ref2d["part"]) == set(dip_ids)


# 4 ------------------------------------------------------- 2D split -> Stage 3
def test_split_2d_registers_parts_and_stage3():
    r = Stage1Runner([], enable_rigidity_2d=True)
    r.controller.step = lambda obs_list: "t"
    rng = np.random.default_rng(0)
    x = np.r_[np.linspace(-50, -3, 15), np.linspace(3, 50, 15)]
    base = np.c_[x, rng.uniform(-20, 20, 30)] + 64.0
    ids = [f"t{i}" for i in range(30)]

    def bent(k):
        # piecewise translation hinge: the right half drifts +8px per
        # frame, which no single affine fits (verified sequence:
        # anchor, rigid, non_rigid x3 -> split; after the split
        # re-anchor the cycle repeats and Stage 3 sees graph #2).
        pts = base.copy()
        pts[15:, 0] += 8.0 * k
        return pts

    prev = bent(0)
    for t in range(0, 10):
        cur = bent(t)
        _step(r, prev, cur, np.zeros(30, bool), ids, f"tracked:{t}")
        prev = cur
        if t == 4:
            # first confirmed split (Persist(3)): children registered
            assert {"part:a", "part:b"} <= set(r._parts2d)
            assert r.last_graph_2d is not None
    # second split_ready matched strictly 2D-vs-2D in Stage 3
    assert r.stage3_2d_scores
    assert any(e.get("kind") == "stage3_2d" for e in r.stage3_log)
    assert {c for c in r._split_children2d["part"]} == {"part:a", "part:b"}
    # scores live OUTSIDE L5 Evidence (no stored objects -> empty totals)
    assert r.totals() == {}
    om = r.last_object_model_2d
    assert om is not None and set(om.parts) == {"part:a", "part:b"}
    assert om.graph_2d is r.last_graph_2d


# 3 ------------------------------------------------------- internal video -> 3D build
def test_internal_video_depth_build():
    import dense_harness as H

    frames, keep = H.make_sequence(n_frames=5, step_deg=8.0, clutter=False)
    case = H.build_case(frames, keep, "z3_drive")
    r = Stage1Runner([case["stored"]], llr_profile=H.profile(),
                     focal_px=110.0, enable_video_depth_build=True,
                     trust_caller_pose=True)
    aids, is_fg, k_obj = case["aids"], case["is_fg"], case["k_obj"]
    bg_uv_all, _bgz = H._bg_flow(case["Pw"], frames)
    fg_ids = [a for a, f in zip(aids, is_fg) if f]
    bg_mask = ~np.asarray(is_fg, bool)

    def uvs(t):
        fr = frames[t]
        return np.where(np.asarray(is_fg)[:, None],
                        fr["obj_uv"][k_obj], bg_uv_all[t]).astype(float)

    max_built = 0
    for t, fr in enumerate(frames):
        cur = uvs(t)
        prev = uvs(t - 1) if t > 0 else cur.copy()
        r.step_frame(image=fr["image"], prev_xy=prev, cur_xy=cur,
                     bg_mask=bg_mask, tracked_ids=fg_ids,
                     view_id=f"tracked:{t}", object_id="book", depths=None,
                     prev_graph=case["view"].graph if t == 0 else None,
                     fg_mask=None, R_cam_part=fr["R_wc"],
                     c_cam=fr["R_wc"] @ (-fr["C"]),
                     ref_dist=float(np.linalg.norm(fr["C"])),
                     part_id="part")
        max_built = max(max_built, int(r.last_video_depths))
    # internal orbit_depth+bundle3d lifting actually produced depths
    assert max_built > 0
    assert r.video_depth_abstain == "ok"
    # ...and the verified path wrote L5 Evidence (stored view verified
    # under caller-pose parallax; internal depths fed Phase B/canon)
    assert r.evidence.n_total > 0
    assert r.totals()
    # control: same drive without the flag builds nothing internally
    r2 = Stage1Runner([case["stored"]], llr_profile=H.profile(),
                      focal_px=110.0, trust_caller_pose=True)
    for t, fr in enumerate(frames[:3]):
        cur = uvs(t)
        prev = uvs(t - 1) if t > 0 else cur.copy()
        r2.step_frame(image=fr["image"], prev_xy=prev, cur_xy=cur,
                      bg_mask=bg_mask, tracked_ids=fg_ids,
                      view_id=f"tracked:{t}", object_id="book", depths=None,
                      prev_graph=case["view"].graph if t == 0 else None,
                      fg_mask=None, R_cam_part=fr["R_wc"],
                      c_cam=fr["R_wc"] @ (-fr["C"]),
                      ref_dist=float(np.linalg.norm(fr["C"])),
                      part_id="part")
    assert r2.last_video_depths == 0 and r2._pending_video_depths == ()
