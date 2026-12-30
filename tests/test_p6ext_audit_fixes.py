"""p6ext audit fixes: greyscale CIE L* scale (consensus/figure),
_refresh_2d identity handover + z4 gate reuse, step_frame NaN/inf
row guards, under-cued slot-0 verify, legacy str->int node keys,
ref2d-population frame-1 stamps, state-leak clears/transfers, and
the par_hard all-seeds-stripped leak.  One regression per fix."""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import mechanisms.orchestrator.runner as Rmod
from mechanisms.consensus.consensus import compute_boundary_layers
from mechanisms.figure.figure import TemporalFigurePersistence, _norm01_lum, build_figure
from mechanisms.enclosure.enclosure import _enclosure_map
from mechanisms.orchestrator.runner import Stage1Runner
from mechanisms.motion_ego_rigidity.tracking_view import tracked_view_input

IMG = np.zeros((128, 128, 3), np.uint8)


def _step(r, prev, cur, bg, tids, vid):
    return r.step_frame(image=IMG, prev_xy=np.asarray(prev, float),
                        cur_xy=np.asarray(cur, float),
                        bg_mask=np.asarray(bg, bool),
                        tracked_ids=list(tids), view_id=vid,
                        object_id="part")


# ---------------------------------------------------------- 1 greyscale L*
def test_greyscale_texture_on_Lstar_scale():
    # A 130-level grey step: on the CIE L* [0, 100] scale the
    # texture statistic is O(3); raw [0, 1] grey kept it ~0.03
    # (the Z7b greyscale texture-CAUSE defect).
    grey = np.full((48, 48), 60, np.uint8)
    grey[:, 24:] = 190
    layers = compute_boundary_layers(grey)
    assert float(np.asarray(layers.texture).max()) > 1.0
    # uniform grey stays texture-free on either scale
    flat = compute_boundary_layers(np.full((32, 32), 128, np.uint8))
    assert float(np.asarray(flat.texture).max()) < 0.1


def test_greyscale_store_prototype_is_Lstar():
    p = TemporalFigurePersistence()
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    p.store(m, np.full((20, 20), 128, np.uint8))
    # CIE L* of mid-grey 128 is ~53.6, never the raw level 128.
    assert abs(float(p.lab[0]) - 53.5858) < 1.0
    assert abs(float(p.lab[1])) < 0.01 and abs(float(p.lab[2])) < 0.01


def test_scale_helpers_dark_uint8_and_float01_agree():
    dark = np.array([[0, 1]], np.uint8)
    out = _norm01_lum(dark)
    assert out is not None
    assert abs(float(out.max()) - 1.0 / 255.0) < 1e-12
    # [0, 1] floats pass through unscaled
    out_f = _norm01_lum(np.array([[0.0, 0.5]]))
    assert abs(float(out_f.max()) - 0.5) < 1e-12
    # enclosure: uint8 and its [0, 1] float twin agree exactly
    a = np.full((24, 24), 200, np.uint8)
    a[:, 12:] = 40
    layers = compute_boundary_layers(a)
    i_u8, _ = _enclosure_map(a, False, layers)
    i_f, _ = _enclosure_map(a.astype(float) / 255.0, False, layers)
    assert float(np.abs(i_u8 - i_f).max()) == 0.0


def test_enclosure_colour_fallback_is_2d(monkeypatch):
    import mechanisms.figure.figure as F
    rgb = np.zeros((20, 20, 3), np.float64)
    rgb[:, 10:] = 0.8
    layers = compute_boundary_layers(
        (rgb * 255).astype(np.uint8))
    import mechanisms.enclosure.enclosure as _enc_mod
    monkeypatch.setattr(_enc_mod, "planes_from_rgb", lambda *a, **k: None)
    interior, signed = _enclosure_map(rgb, True, layers)
    assert interior.shape == (20, 20)
    assert np.isfinite(interior).all() and np.isfinite(signed).all()


# ------------------------------------------- 2 _refresh_2d inherit + cache
def test_refresh_2d_inherits_ids_and_reuses_gate(monkeypatch):
    r = Stage1Runner([])
    r._prev_graph = NS()
    r._image = IMG
    r._positions2d = {"n1": (10.0, 10.0)}
    r._head_pid_by_tid = {}
    old_pm = NS(view_id="tracked:3", object_id="part",
                places=[NS(place_id="p_old")])
    new_pm = NS(view_id="tracked:42", object_id="part",
                places=[NS(place_id="p_new")], support_radius=10.0)
    r._pm, r._geoms = old_pm, {"g": 1}
    r._frame_fg_mask = None
    r._cur_view_id = "tracked:42"
    tid = r.tracks.register("p_old")
    monkeypatch.setattr(
        Rmod, "build_tracked_map",
        lambda prev_graph, image, positions, view_id=None,
        object_id=None, fg_mask=None, prev_geoms=None, **kw:
        (new_pm, {"g": 2}, False))
    monkeypatch.setattr(
        Rmod, "match_pair",
        lambda a, b, geoms_a=None, geoms_b=None,
        unified_fusion=False:
        {"alignment": NS(pairs=[("p_old", "p_new")])})
    gate_calls = []
    r._z4_motion_gate = lambda m: (gate_calls.append(1),
                                   (None, m, False))[1]
    r._z4_gate_cache = ("tracked:42", (("reg",), None, True))
    assert r._refresh_2d(NS()) is True
    assert gate_calls == []                       # cached: no 2nd call
    assert r.tracks.track_of("p_new") == tid      # identity inherited
    # cache miss -> the gate runs exactly once
    r._pm, r._geoms = old_pm, {"g": 1}
    r._z4_gate_cache = None
    assert r._refresh_2d(NS()) is True
    assert len(gate_calls) == 1
    # place->tid refreshed in the caller-LK namespace
    r._lk_by_track2d = {tid: "lk1"}
    r._pm, r._geoms = old_pm, {"g": 1}
    assert r._refresh_2d(NS()) is True
    assert r._last_place_to_tid == {"p_new": "lk1"}


def test_refresh_2d_stub_maps_without_places(monkeypatch):
    # test_build_x direct-call contract: NS stubs lacking .places
    # must refresh cleanly (no inherit attempt, no crash).
    r = Stage1Runner([])
    r._prev_graph = NS()
    r._image = IMG
    r._positions2d = {"n1": (10.0, 10.0)}
    r._head_pid_by_tid = {}
    r._pm = NS(view_id="tracked:3", object_id="part")
    r._geoms = None
    r._frame_fg_mask = None
    r._cur_view_id = "tracked:42"
    new_pm = NS(view_id="tracked:42", object_id="part")
    monkeypatch.setattr(
        Rmod, "build_tracked_map",
        lambda prev_graph, image, positions, view_id=None,
        object_id=None, fg_mask=None, prev_geoms=None, **kw:
        (new_pm, {}, False))
    assert r._refresh_2d(NS()) is True
    assert r._pm.view_id == "tracked:42"


# ------------------------------------------------------ 3 NaN row guards
def test_step_frame_nan_fg_row_alignment():
    r = Stage1Runner([], enable_stage2=True)
    r.controller.step = lambda obs_list: "t"
    pts = np.array([[20., 30.], [50., 30.], [80., 30.],
                    [20., 90.], [50., 90.], [80., 90.]])
    cur = pts.copy()
    cur[4] = np.nan                       # middle fg row poisoned
    _step(r, pts, cur, np.zeros(6, bool),
          ["a", "b", "c", "d", "e", "f"], "tracked:0")
    # fg_idx NOT shrunk: alignment intact, NaN row simply absent
    assert sorted(r._positions2d.keys()) == ["a", "b", "c", "d", "f"]
    assert r._positions2d["f"] == (80.0, 90.0)
    assert all(np.isfinite(v).all() for v in r._positions2d.values())
    assert all(np.isfinite(v).all() for v in r._pred2d.values())


def test_step_frame_nan_bg_row():
    r = Stage1Runner([], enable_stage2=True)
    r.controller.step = lambda obs_list: "t"
    pts = np.array([[20. + 15 * i, 30. + 10 * i] for i in range(8)])
    cur = pts.copy()
    cur[1] = np.inf                       # poisoned background row
    frames_bg = np.array([True, True, True, True,
                          False, False, False, False])
    _step(r, pts, cur, frames_bg, ["a", "b", "c", "d"], "tracked:0")
    assert all(np.isfinite(v).all() for v in r._positions2d.values())


# ------------------------------------------------- 4 under-cued slot 0
def _pairscore(cues, median):
    from mechanisms.attention_memory.memory_attention import ALL_CUES, PairScore
    cs = {c: None for c in ALL_CUES}
    cs.update(cues)
    avail = [v for v in cs.values() if v is not None]
    return PairScore(cue_scores=cs, n_matched=20, median=median,
                     mean=float(np.mean(avail)) if avail else None,
                     cand_idx=np.arange(20), ref_idx=np.arange(20),
                     structure_cos=None, regime_guarded=False)


def test_verify_undercued_slot0_cannot_veto():
    from mechanisms.attention_memory.memory_attention import ALL_CUES, AttentionConfig, MemoryAttention
    attn = MemoryAttention(AttentionConfig())
    snap = NS(gated=True)
    attn._bank = [snap, snap]
    full = {c: 0.85 for c in ALL_CUES}
    # slot0: ONE cue only (< min_cues=3), median under the floor;
    # entry 1: strong full-cue match -> rescue must hold.
    attn._score_bank = lambda c: [_pairscore({"COLOUR": 0.9}, 0.30),
                                  _pairscore(full, 0.85)]
    v = attn.verify(snap)
    assert v.action == "hold" and v.reason == "verified_keyframe"
    # a FULLY cued slot 0 keeps its veto (pinned z7f behaviour)
    weak = {c: 0.1 for c in ALL_CUES}
    attn._score_bank = lambda c: [_pairscore(weak, 0.10),
                                  _pairscore(full, 0.60)]
    v2 = attn.verify(snap)
    assert v2.action == "veto" and v2.reason == "slot0_floor_failed"


# ------------------------------------------- 5 legacy str->int node keys
def test_tracked_view_input_legacy_str_keys():
    graph = NS(subgraph=NS(anchor_of_node={3: (0.0, 0.0),
                                           5: (9.0, 9.0)}),
               node_positions={3: (0.0, 0.0), 5: (9.0, 9.0)})
    view = tracked_view_input(graph, IMG,
                              {"3": (1.0, 2.0), "9": (3.0, 4.0)})
    anchors = view.graph.subgraph.anchor_of_node
    assert anchors[3] == (1.0, 2.0)       # str key resolved to int id
    assert 9 not in anchors and "9" not in anchors  # never inserted
    assert all(not isinstance(k, str) for k in anchors)
    assert view.graph.node_positions[3] == (1.0, 2.0)
    # original graph untouched (deepcopy discipline)
    assert graph.subgraph.anchor_of_node[3] == (0.0, 0.0)


# ------------------------------------------------------ 7 ref2d frame 1
def test_ref2d_population_frame1_stamps():
    r = Stage1Runner([], enable_rigidity_2d=True)
    r.controller.step = lambda obs_list: "t"
    pts = np.array([[20 + 15 * i, 30 + 10 * (i % 3)]
                    for i in range(10)], float)
    tids = ["a%d" % i for i in range(10)]
    _step(r, pts, pts, np.zeros(10, bool), tids, "tracked:0")
    assert r._rig2d_frame == 1
    assert r._ref2d_set["part"] == {t: 1 for t in tids}
    assert set(r._ref2d["part"].keys()) == set(tids)
    _step(r, pts, pts, np.zeros(10, bool), tids, "tracked:1")
    assert r._rig2d_frame == 2
    assert r._ref2d_set["part"] == {t: 1 for t in tids}  # no re-stamp


# ------------------------------------------------------- 8 state leaks
def test_reinit_clears_positions_and_freeze_state():
    r = Stage1Runner([])
    r._positions2d = {"x": (1.0, 2.0)}
    r._freeze_deferred = 3
    r._freeze_info = 0.42
    r._freeze_enc = 0.11
    r._freeze_enc_deferred = 2
    r._freeze_deferred_no_witness = 1
    r._z4_gate_cache = ("v", (None, None, False))
    r._reinit("test")
    assert r._positions2d == {}
    assert r._freeze_deferred == 0 and r._freeze_info is None
    assert r._freeze_enc is None and r._freeze_enc_deferred == 0
    assert r._freeze_deferred_no_witness == 0
    assert r._z4_gate_cache is None


def test_belief_uses_live_evidence_only():
    r = Stage1Runner([], enable_top_down_feedback=True)
    r.controller.step = lambda obs_list: "t"
    r.evidence.log.append(("part", "v0", "obj", 1.0))
    r.evidence.archive_segment()          # archived only: log empty
    assert r.evidence.n_total == 1 and len(r.evidence.log) == 0
    r.last_common_fate = NS(observable=True, place_weights={},
                            confidence=0.5)
    r._positions2d = {"a": (10.0, 10.0)}
    r._update_top_down_belief()
    assert r.last_top_down_belief.source != "3d_verified"
    assert r.last_top_down_belief.source == "2d_common_fate"


def test_static_matched_entry_popped_on_early_return():
    #: [Part 4] figure gain is unconditional: with no bank/seeds the
    #: black frame abstains (empty mask) instead of returning None,
    #: and the stale static_matched witness is still popped up front.
    r = Stage1Runner([])
    r._parts2d = {"static_matched:part": {"kind": "static_matched"}}
    region = r._update_figure_gain(IMG)
    assert region is not None and not region.mask.any()
    assert "static_matched:part" not in r._parts2d


def test_split_transfers_founded_and_canon_epoch():
    r = Stage1Runner([], enable_stage2=True)
    r._image = IMG
    r._pm = NS(view_id="v0", places=[], object_id="part",
               centroid=(64.0, 64.0))
    r._cur_R = None
    r._cur_t = None
    canon = {"t%d" % i: np.array([float(i), 0.0, 5.0]) for i in range(6)}
    r._parts = {"part": {"canon": canon, "cov_ref": {},
                         "R_ref": np.eye(3), "t_ref": np.zeros(3),
                         "baseline": 1.0}}
    tids = ["t%d" % i for i in range(6)]
    s = np.array([-2.0, -1.0, -0.5, 1.0, 2.0, 3.0])
    meas = {t: (NS(anchor=np.array([50.0 + 10 * i, 60.0])), 5.0,
                NS(observable=True)) for i, t in enumerate(tids)}
    r._stage2_split("part", tids, s, 0.0, meas)
    for cid, want in (("part:a", tids[:3]), ("part:b", tids[3:])):
        assert cid in r._parts
        assert "_founded_at" in r._parts[cid]
        assert sorted(r._parts[cid]["canon_epoch"].keys()) == want


# ------------------------------------------------- 9 par_hard seed strip
def test_par_hard_stripping_all_seeds_abstains():
    grey = np.full((40, 40), 128, np.uint8)
    layers = compute_boundary_layers(grey)
    seeds = np.zeros((40, 40), bool)
    seeds[18:22, 18:22] = True
    # parallax hard everywhere: every seed stripped -> honest
    # abstention, never the disconnected filled region leaking in
    reg = build_figure(grey, layers, seeds,
                       parallax=np.ones((40, 40)))
    assert int(reg.mask.sum()) == 0
    assert reg.abstain_reason == "growth_empty"
    # control: no parallax evidence -> the figure grows normally
    reg2 = build_figure(grey, layers, seeds, parallax=None)
    assert reg2.abstain_reason is None
    assert int(reg2.mask.sum()) > int(seeds.sum())


# ---------------------------------------------- self-audit follow-up
def test_greedy_assignment_nan_row_cannot_steal_place():
    # A NaN distance compares False against every radius, so a
    # non-finite pred row entered the competition and could claim
    # a place ahead of the finite row that should win it.
    from mechanisms.orchestrator.runner import greedy_place_assignment
    pred = np.array([[np.nan, np.nan], [10.0, 10.0]])
    anchors = [np.array([10.0, 10.0]), np.array([50.0, 50.0])]
    assert greedy_place_assignment(pred, anchors, radius=30.0) == {1: 0}


# ---------------------------------------------- 8 sidecar motion propagation
def test_tracked_view_input_moves_unanchored_sidecars():
    """[S2.2-5] Unanchored sidecar detections (BORDER_OWNERSHIP /
    ENDSTOPPED / junction nodes: in node_positions + sigs but NOT in
    anchor_of_node) previously FROZE at enrollment coordinates in
    tracked_view_input while anchors moved on, silently zeroing
    BOUNDARY[24/26/28/30] in tracked maps (X-ray z4 dead slots).
    They now take the displacement of their nearest tracked anchor;
    t/vertex junction position lists shift with them."""
    graph = NS(subgraph=NS(anchor_of_node={3: (0.0, 0.0),
                                           5: (9.0, 9.0)}),
               node_positions={3: (0.0, 0.0), 5: (9.0, 9.0),
                               7: (1.0, 1.0)},   # 7: unanchored sidecar
               t_junction_positions=[(1.0, 1.0)],
               vertex_junction_positions=[])
    view = tracked_view_input(graph, IMG, {3: (10.0, 20.0)})
    np_after = view.graph.node_positions
    assert np_after[7] == (11.0, 21.0)   # nearest anchor 3: (+10,+20)
    # [Phase B/Addendum-1] untracked anchor 5 with ego abstaining
    # keeps its legacy position (F2 contract; stale-on-abstain
    # governs the capped-borrowing sidecar population, not
    # measured-anchor population control via positions/live_ids).
    assert abs(np_after[5][0] - 9.0) < 1e-9 and abs(np_after[5][1] - 9.0) < 1e-9
    assert view.graph.t_junction_positions == [(11.0, 21.0)]
    # original graph untouched (deepcopy discipline)
    assert graph.node_positions[7] == (1.0, 1.0)


def test_tracked_view_input_live_prune_keeps_sidecars():
    """[S2.2-5] The live_ids prune in tracked_view_input deleted
    EVERY non-live node_positions entry -- including unanchored
    sidecar detections (BORDER_OWNERSHIP/ENDSTOPPED/...), which by
    construction never appear in live_ids.  That zeroed
    BOUNDARY[24/26/28/30] in every RUNNER tracked map (the X-ray's
    z4 slots), even after propagation.  Sidecars now survive the
    prune (riding the nearest-anchor displacement); anchored-but-
    dead nodes are still pruned from both dicts."""
    anch = {i: (float(i), 0.0) for i in range(120)}
    npos = dict(anch)
    npos[500] = (1.0, 1.0)            # unanchored sidecar near anchor 0
    # anchor 119 is dead (absent from positions/live); all others
    # translate by (+10, +20)
    # [Phase B/Addendum-1] +9 (not +10): x=128 would be out of
    # frame for the 128px IMG and correctly marked stale.
    positions = {i: (float(i) + 9.0, 20.0) for i in range(119)}
    graph = NS(subgraph=NS(anchor_of_node=dict(anch)),
               node_positions=dict(npos),
               t_junction_positions=[], vertex_junction_positions=[])
    view = tracked_view_input(graph, IMG, positions,
                              live_ids=set(positions))
    np_after = view.graph.node_positions
    assert np_after[500] == (10.0, 21.0)     # survived AND shifted
    assert 119 not in view.graph.subgraph.anchor_of_node
    assert 119 not in np_after               # anchored-dead pruned
    assert len(view.graph.subgraph.anchor_of_node) == 119
    # original graph untouched (deepcopy discipline)
    assert graph.node_positions[500] == (1.0, 1.0)
