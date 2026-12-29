"""[Build Z9.5 Checkpoint 1] stress/regression tests.

F1 greedy bound assignment, F2 scene-graph live population,
F4 unconditional-hold expansion gate, F11 COLOUR validity mask
in snapshot_richness, F7 2D liveness + reinit clears, F14
_cf_weights keyed by persistent track id.
"""
import os
import sys
import types as _types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from p6ext.memory_attention import (AttentionConfig, AttentionVerdict,
                                    MemoryAttention, PlaceSnapshot,
                                    snapshot_richness)
from p6ext.runner import (Stage1Runner, greedy_place_assignment,
                          tracked_view_input)


# ------------------------------------------------------------------- F1
def test_f1_far_tracks_never_claim_cat_places():
    anchors = [(30.0 * i, 50.0) for i in range(15)]
    preds = [(x + 0.5, 50.0) for x, _ in anchors]
    preds += [(500.0 + 40.0 * j, 500.0) for j in range(5)]  # far fg
    out = greedy_place_assignment(np.array(preds),
                                  np.array(anchors), radius=10.0)
    assert out == {i: i for i in range(15)}


def test_f1_collision_nearest_wins_loser_unassigned():
    anchors = [(0.0, 0.0), (100.0, 0.0)]
    preds = [(1.0, 0.0), (2.0, 0.0), (101.0, 0.0)]
    out = greedy_place_assignment(np.array(preds),
                                  np.array(anchors), radius=10.0)
    assert out == {0: 0, 2: 1}


# ------------------------------------------------------------------- F2
def _fake_graph(n=200):
    anchors = {i: (float(i % 20), float(i // 20)) for i in range(n)}
    return _types.SimpleNamespace(
        subgraph=_types.SimpleNamespace(anchor_of_node=dict(anchors)),
        sigs={}, node_positions=dict(anchors))


def test_f2_replenished_added_dead_pruned():
    img = np.zeros((96, 96, 3), np.uint8)
    g = _fake_graph(200)
    positions = {0: (1.0, 1.0), -1: (50.0, 50.0), -2: (60.0, 60.0)}
    live = set(range(100)) | {-1, -2}
    vi = tracked_view_input(g, img, positions, live_ids=live)
    anch = vi.graph.subgraph.anchor_of_node
    assert anch[-1] == (50.0, 50.0) and anch[-2] == (60.0, 60.0)
    assert 150 not in anch and 199 not in anch   # genuinely dead pruned
    assert len(anch) == 102


def test_f2_prune_floored_at_place_min():
    img = np.zeros((96, 96, 3), np.uint8)
    g = _fake_graph(200)
    positions = {0: (1.0, 1.0), -1: (50.0, 50.0)}
    vi = tracked_view_input(g, img, positions, live_ids={0, 1, -1})
    anch = vi.graph.subgraph.anchor_of_node
    assert anch[-1] == (50.0, 50.0)      # added regardless
    assert len(anch) == 201              # floor: nothing pruned


def test_f2_no_live_ids_legacy_update_only():
    # [Z9.5 CP3 correction] legacy path (live_ids=None) is
    # UPDATE-ONLY (the Z9 contract): unseen ids are added only
    # when the caller enumerates live tracks.  CP1 initially
    # added unconditionally, which admitted foreign str keys
    # from _reslice_child and crashed build_place_map sorting
    # (test_build_s::test_reslice_child_prunes_and_fallback).
    img = np.zeros((96, 96, 3), np.uint8)
    g = _fake_graph(50)
    vi = tracked_view_input(g, img, {3: (9.0, 9.0), -7: (5.0, 5.0)})
    anch = vi.graph.subgraph.anchor_of_node
    assert anch[3] == (9.0, 9.0)
    assert -7 not in anch
    assert len(anch) == 50


# ------------------------------------------------------------------- F4
def _snap8(anchors, seed=0):
    rng = np.random.default_rng(seed)
    n = len(anchors)
    mats = {}
    for cue, d in (("COLOUR", 8), ("SURFACE", 4), ("BOUNDARY", 17),
                   ("STRUCTURE", 6)):
        m = rng.normal(size=(n, d))
        if cue == "COLOUR":
            m[:, 6] = 0.9
            m[:, 7] = 0.1
        mats[cue] = m
    return PlaceSnapshot(np.asarray(anchors, float), mats, 28.0, True)


def _bank2():
    anch = np.array([(10.0 + 14.0 * (i % 8), 10.0 + 14.0 * (i // 8))
                     for i in range(24)], float)
    ma = MemoryAttention()
    assert ma.freeze_anchor(_snap8(anch, seed=1))
    ma._bank.append(_snap8(anch, seed=2))   # kf1
    return ma, anch


def test_f4_veto_relax_abstain_never_expand():
    ma, anch = _bank2()
    cand = _snap8(anch, seed=1)
    for action in ("veto", "relax", "abstain"):
        v = AttentionVerdict(action=action, combined_score=0.9,
                             median_score=0.994, best_kf=1,
                             regime_guarded=False)
        assert ma.matched_anchors(cand, v) is None, action
        assert ma.matched_anchor_pairs(cand, v) is None, action


def test_f4_hold_still_expands():
    ma, anch = _bank2()
    cand = _snap8(anch, seed=1)
    v = AttentionVerdict(action="hold", combined_score=0.9,
                         median_score=0.994, best_kf=0,
                         regime_guarded=False)
    out = ma.matched_anchors(cand, v)
    assert out is not None and len(out) >= 8


# ------------------------------------------------------------------ F11
def test_f11_abstained_colour_rows_do_not_inflate_richness():
    rng = np.random.default_rng(3)
    vivid = rng.normal(size=(10, 8))
    vivid[:, :6] = 100.0
    vivid[:, 6] = 0.9
    vivid[:, 7] = 0.1                     # valid rows, identical colour
    abst = np.zeros((10, 8))              # abstained zero rows
    anch = np.array([(10.0 * i, 20.0) for i in range(20)], float)
    m_mixed = np.vstack([vivid, abst])
    m_clean = vivid.copy()
    s_mixed = PlaceSnapshot(anch, {"COLOUR": m_mixed}, 28.0, True)
    s_clean = PlaceSnapshot(anch[:10], {"COLOUR": m_clean}, 28.0, True)
    r_mixed = snapshot_richness(s_mixed)
    r_clean = snapshot_richness(s_clean)
    # identical valid rows -> MAD 0 either way; abstained zeros
    # must not fabricate spread (pre-fix they did via the flag
    # content) nor clear any floor.
    assert r_mixed == pytest.approx(r_clean, abs=1e-9)
    assert r_mixed < 1.8


def test_f11_all_abstained_colour_term_zero():
    anch = np.array([(10.0 * i, 20.0) for i in range(12)], float)
    m = np.zeros((12, 8))
    m[:, 7] = 1.0                         # every row abstained
    s = PlaceSnapshot(anch, {"COLOUR": m}, 28.0, True)
    assert snapshot_richness(s) == 0.0


# --------------------------------------------------------------- F7 + F14
def _scene_runner(**flags):
    from test_z9_phase3 import _disc_scene, _harness_profile
    import matching.m70.placemap as PM
    from matching.m70.continuity import build_channel_geometries
    from matching.m70.recognition import ViewGraph
    from matching.m70.pipeline import StoredObject
    img, fv = _disc_scene()
    pm_s = PM.build_place_map("unused", view_id="stored:0",
                              object_id="obj1", view_input=fv,
                              )  # [Part 3] v1 default (was "v2")
    geoms_s = build_channel_geometries(pm_s, "unused",
                                       view_fields=fv.fields)
    stored = StoredObject(
        "obj1", (ViewGraph(pm_s, geoms_s),),
        channel_weights={"BOUNDARY": 1.5, "COLOUR": 1.0,
                         "SURFACE": 1.0, "STRUCTURE": 1.0})
    r = Stage1Runner([stored], llr_profile=_harness_profile(),
                     enable_motion_gated_places=True,
                     enable_z5_fixes=True, **flags)
    allg = sorted(fv.graph.subgraph.anchor_of_node)
    _disc = [g for g in allg
             if fv.graph.subgraph.anchor_of_node[g][0] < 52
             and 22 < fv.graph.subgraph.anchor_of_node[g][1] < 74]
    fg_ids = _disc[::37][:24]
    fg_pts = np.array([fv.graph.subgraph.anchor_of_node[g] for g in fg_ids],
                      float)
    bg_pts = np.array([[10, 10], [48, 10], [86, 10], [10, 48], [48, 48],
                       [86, 48], [10, 86], [48, 86], [86, 86], [24, 24],
                       [72, 24], [24, 72], [72, 72], [48, 24]], float)
    prev_xy = np.vstack([bg_pts, fg_pts])
    bg = np.array([True] * len(bg_pts) + [False] * len(fg_ids))
    return r, img, fv, fg_ids, prev_xy, bg


def _step2(r, img, fv, fg_ids, prev_xy, bg, t, move=(2.0, 1.0)):
    cur = prev_xy.copy()
    cur[~bg] += move
    r.step_frame(image=img, prev_xy=prev_xy, cur_xy=cur, bg_mask=bg,
                 tracked_ids=fg_ids, view_id=f"tracked:{t}",
                 object_id="obj1", prev_graph=fv.graph)
    return cur


def test_f7_2d_only_valid_map_is_liveness():
    r, img, fv, fg_ids, prev_xy, bg = _scene_runner()
    cur = _step2(r, img, fv, fg_ids, prev_xy, bg, 0)
    assert r._pm is not None
    r.controller.live.waiting = 95
    r.controller.live.had_anchor = False
    r.controller.live.had_min = False
    cur = _step2(r, img, fv, fg_ids, cur, bg, 1)
    assert r.controller.live.waiting < 90
    assert "never acquired" not in r.reinit_reasons


def test_f7_reinit_clears_session_state():
    r, img, fv, fg_ids, prev_xy, bg = _scene_runner()
    cur = _step2(r, img, fv, fg_ids, prev_xy, bg, 0)
    r._fig_persist = object()
    r._enc_cache = object()
    r._static_matched_pts = np.ones((3, 2))
    r._l10_excluded_rows = 7
    r._reinit("test")
    assert r._fig_persist is None
    assert r._enc_cache is None
    assert r._pm is None and r._geoms is None
    assert r._static_matched_pts.shape == (0, 2)
    assert r._l10_excluded_rows == 0 and r._l10_last_excluded == 0
    assert r._z7e_prev_image is None


def test_f14_cf_weights_keyed_by_track_id_bounded():
    r, img, fv, fg_ids, prev_xy, bg = _scene_runner(
        enable_ego_gate=True, enable_top_down_feedback=True,
        enable_cf_smoothing=True)
    cur = prev_xy
    saw_weights = False
    for t in range(8):
        cur = _step2(r, img, fv, fg_ids, cur, bg, t)
        w = getattr(r, "_cf_weights", {}) or {}
        saw_weights = saw_weights or bool(w)
        for k in w:
            assert "tracked:" not in str(k), "place_id key leaked"
        assert len(w) <= 400
    assert saw_weights, "common fate never produced weights in scene"
