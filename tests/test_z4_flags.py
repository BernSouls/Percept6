"""Build Z4 gates: the five opt-in flags (cf smoothing, robust belief
bbox, local ordinal, ref2d population, motion-gated places) default OFF
(legacy bit-identical) and each changes behaviour only when enabled.
See docs/verification/z4-summary.md and xray_channels/findings.md."""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from matching.m70.contracts import (ChannelGeometry, GeometryEdge, Place,
                                    PlaceMap, PlaceReadouts)
from matching.m70.dorsal import common_fate_fg_weights, occlusion_order_cue
from p6ext.keyframe import TopDownBelief
from p6ext.runner import Stage1Runner, _robust_fg_keep

IMG = np.zeros((128, 128, 3), np.uint8)
Z4_FLAGS = ("enable_cf_smoothing", "enable_robust_belief_bbox",
            "enable_local_ordinal", "enable_ref2d_population",
            "enable_motion_gated_places")


def _pm(anchors, flags=None, extent=50.0):
    flags, ids = flags or {}, [f"p{i}" for i in range(len(anchors))]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)),
                         (64.0, 64.0), extent, 0.0, 0.5, 0.0, 0.0, 3, 8,
                         edge_flags=tuple(flags.get(i, {}).items()))
                   for i, a in zip(ids, anchors))
    ro = tuple(PlaceReadouts(i, (0.0,) * 17, (0.0,) * 8, (0.0,) * 10,
                             (0.0,) * 24) for i in ids)
    return PlaceMap("v", "o", (64.0, 64.0), extent, extent, places, ro)


def _step(r, prev, cur, bg, tids, vid, **kw):
    return r.step_frame(image=IMG, prev_xy=np.asarray(prev, float),
                        cur_xy=np.asarray(cur, float),
                        bg_mask=np.asarray(bg, bool),
                        tracked_ids=list(tids), view_id=vid,
                        object_id="part", **kw)


# 1 ------------------------------------------------------- defaults OFF
def test_z4_flags_default_off():
    r = Stage1Runner([])
    for name in Z4_FLAGS:
        assert getattr(r, name) is False, name


def test_z4_flags_opt_in():
    r = Stage1Runner([], **{name: True for name in Z4_FLAGS})
    for name in Z4_FLAGS:
        assert getattr(r, name) is True, name


# 2 ------------------------------------------------------- robust fg keep
def test_robust_fg_keep_dominant_cluster():
    rng = np.random.default_rng(0)
    cluster = np.c_[30 + 3 * rng.random(20), 30 + 3 * rng.random(20)]
    outliers = np.array([[150.0, 150.0], [160.0, 40.0], [40.0, 160.0]])
    pts = np.vstack([cluster, outliers])
    keep = _robust_fg_keep(pts, 10.0)
    assert keep == list(range(20))


def test_robust_fg_keep_small_or_connected():
    assert _robust_fg_keep(np.zeros((5, 2)), 10.0) is None      # < 8 pts
    grid = np.array([[10 * (i % 4), 10 * (i // 4)] for i in range(12)],
                    float)
    assert _robust_fg_keep(grid, 20.0) is None                  # one cluster


# 3 ------------------------------------------------------- cf smoothing
def test_cf_smoothing_pulls_isolated_mover():
    # left block moves coherently (+4x); one isolated right-edge place
    # moves identically alone; everyone else static.
    anchors, movers = [], set()
    for ix, x in enumerate((24.0, 36.0, 64.0, 88.0, 112.0)):
        for iy, y in enumerate((24.0, 48.0, 72.0, 96.0)):
            anchors.append((x, y))
            if ix < 2:
                movers.add(len(anchors) - 1)
    iso = anchors.index((112.0, 72.0))
    movers.add(iso)
    pm = _pm(anchors)
    link = {f"p{i}": i for i in range(len(anchors))}
    prev = {i: a for i, a in enumerate(anchors)}
    cur = {i: (a[0] + 4.0, a[1]) if i in movers else a
           for i, a in enumerate(anchors)}
    raw, _, _ = common_fate_fg_weights(pm, prev, cur, link)
    sm, _, _ = common_fate_fg_weights(pm, prev, cur, link,
                                      smooth_speed=True, smooth_k=6)
    assert raw.observable and sm.observable
    pid = f"p{iso}"
    assert sm.place_weights[pid] < raw.place_weights[pid]
    # a coherent-block member keeps full weight under smoothing
    block_pid = "p0"
    assert sm.place_weights[block_pid] >= raw.place_weights[block_pid] - 1e-9


# 4 ------------------------------------------------------- local ordinal
def test_local_ordinal_locality_gate():
    pm = _pm([(10, 10), (80, 10), (35, 10.5)],
             flags={"p0": {"termination": 0.8}, "p2": {"t_junction": 0.9}})
    geom = ChannelGeometry("BOUNDARY", "v", ("p0", "p1", "p2"),
                           (GeometryEdge("p0", "p1", "amodal_link", 1.0,
                                         0.0, 1.0),))
    full = occlusion_order_cue(pm, geom)
    assert {(e.near_id, e.far_id) for e in full.ordinal_edges} == \
        {("p2", "p0"), ("p2", "p1")}
    local = occlusion_order_cue(pm, geom, max_edge_px=40.0)
    # the ~45px (p2,p1) pair is gated out; the ~25px (p2,p0) pair stays
    assert {(e.near_id, e.far_id) for e in local.ordinal_edges} == \
        {("p2", "p0")}


# 5 ------------------------------------------------------- ref2d population
def _rig_runner(population):
    r = Stage1Runner([], enable_rigidity_2d=True,
                     enable_ref2d_population=population)
    r.controller.step = lambda obs_list: "t"
    return r


def _pts10(tids_seed=0):
    rng = np.random.default_rng(tids_seed)
    gx, gy = np.meshgrid(np.linspace(20, 108, 5), np.linspace(30, 98, 2))
    return np.c_[gx.ravel(), gy.ravel()] + rng.normal(0, 0.3, (10, 2))


def test_ref2d_population_admits_new_tracks_without_refresh():
    pts = _pts10()
    tids_a = [f"a{i}" for i in range(10)]
    tids_b = [f"b{i}" for i in range(10)]     # complete label churn
    on = _rig_runner(True)
    for t in range(3):
        _step(on, pts, pts, np.zeros(10, bool), tids_a, f"tracked:{t}")
    for t in range(3, 6):
        _step(on, pts, pts, np.zeros(10, bool), tids_b, f"tracked:{t}")
    ref = on._ref2d.get("part", {})
    assert all(tid in ref for tid in tids_b)   # admitted at first sight
    assert on.ref2d_refreshes == 0             # no collapse-refresh needed


def test_ref2d_population_retires_stale_tracks():
    pts = _pts10()
    base = [f"a{i}" for i in range(9)] + ["z"]
    keep = [f"a{i}" for i in range(9)]
    r = _rig_runner(True)
    _step(r, pts, pts, np.zeros(10, bool), base, "tracked:0")
    for t in range(1, 40):
        _step(r, pts[:9], pts[:9], np.zeros(9, bool), keep, f"tracked:{t}")
    assert "z" not in r._ref2d.get("part", {})      # retired after >30f
    assert all(tid in r._ref2d["part"] for tid in keep)


# 6 ------------------------------------------------------- motion gate
def _belief(pts):
    return TopDownBelief(active=True, source="2d_common_fate",
                         object_id="part", confidence=0.9,
                         expected_fg_points=tuple(pts),
                         expected_fg_bbox=(0.0, 0.0, 128.0, 128.0),
                         part_labels={}, suppress_from_ego=())


def test_motion_gate_off_is_legacy_passthrough():
    r = Stage1Runner([])
    assert r._z4_motion_gate(None) == (None, None, False)
    mask = np.ones((8, 8), bool)
    region, fgm, gated = r._z4_motion_gate(mask)
    # [Build Z9 Part 3] a caller mask is an explicit prompt: it
    # gates candidates regardless of the motion-gate flag (the
    # pre-Z9 gated=False passthrough was the fg_mask trap that
    # permanently blocked freeze_anchor).  No-mask flag-off
    # above remains the legacy passthrough bit-for-bit.
    assert region is None and fgm is mask and gated is True


def test_motion_gate_region_and_disjoint_rejection():
    r = Stage1Runner([], enable_motion_gated_places=True)
    rng = np.random.default_rng(1)
    near = [(50.0 + dx, 50.0 + dy) for dx, dy in rng.normal(0, 2, (20, 2))]
    r.last_top_down_belief = _belief(near)
    region, _fgm, gated = r._z4_motion_gate(None)
    assert region is not None and gated is False
    assert abs(region[0] - 50.0) < 3.0 and abs(region[1] - 50.0) < 3.0
    assert region[2] > 0.0
    far = [(115.0 + dx, 115.0 + dy) for dx, dy in rng.normal(0, 2, (20, 2))]
    r.last_top_down_belief = _belief(far)
    region2, _fgm2, _g2 = r._z4_motion_gate(None)
    # disjoint jump rejected: previous region coasts, not the far corner
    assert region2 is not None
    assert abs(region2[0] - region[0]) < 1e-6
    assert abs(region2[1] - region[1]) < 1e-6
