"""[Build Z9 Part 3] fg_mask enrollment gate + freeze discipline.

Pins:
- caller fg_mask returns (None, mask, True) from _z4_motion_gate
  and arms the freeze seed (the fg_mask trap: prompted builds
  were "ungated" and could never freeze slot 0);
- prompted step_frame builds are gated, frozen slot-0 anchors
  land strictly inside the prompt mask;
- fg_box converts to a bool mask at enrollment;
- unprompted slot-0 freeze waits for a clean fg witness: a
  present-but-inactive belief resets the warm-up streak instead
  of freezing on a textured/enclosed coast-gated build.
"""
import types as _types

import numpy as np
import pytest

import mechanisms.channels_placemap.placemap as PM
import mechanisms.fixed_features.frontend as FE
import mechanisms.similarity_scoring.calibration as CAL
from mechanisms.channels_placemap.continuity import build_channel_geometries
from mechanisms.similarity_scoring.recognition import ViewGraph
from mechanisms.similarity_scoring.pipeline import StoredObject
from mechanisms.orchestrator.runner import Stage1Runner, fg_mask_from_box


# --------------------------------------------------------------- gate unit
def _stub_runner(**kw):
    r = object.__new__(Stage1Runner)
    r.enable_motion_gated_places = kw.get("mgp", True)
    r._pm = _types.SimpleNamespace(extent=40.0)
    r._z5_seed_pending = False
    r._z4_gate_calls = 0
    r._z4_last_region = None
    r._z4_max_extent = 0.0
    r.last_top_down_belief = _types.SimpleNamespace(
        active=False, expected_fg_points=())
    return r


def test_gate_caller_mask_gates_and_arms_seed():
    #: [Part 3b] v1-native caller-mask gating derives a region disk
    #: from the mask (median centre, r90 aperture) instead of
    #: returning region None; gate stays True and the seed is armed.
    mask = np.zeros((96, 96), bool)
    mask[:, :48] = True
    r = _stub_runner()
    region, fgm, gate = r._z4_motion_gate(mask)
    assert region is not None and fgm is mask and gate is True
    assert 0.0 <= region[0] < 48.0 and region[2] > 0.0
    assert r._z5_seed_pending is True


def test_gate_caller_mask_gates_even_without_motion_flag():
    mask = np.ones((8, 8), bool)
    r = _stub_runner(mgp=False)
    region, fgm, gate = r._z4_motion_gate(mask)
    assert region is not None and gate is True


def test_gate_no_mask_flag_off_legacy():
    r = _stub_runner(mgp=False)
    assert r._z4_motion_gate(None) == (None, None, False)


def test_fg_mask_from_box_clips_and_half_open():
    m = fg_mask_from_box((10, 12), (2, 3, 6, 5))
    assert m.shape == (10, 12) and int(m.sum()) == 8
    assert m[3:5, 2:6].all()
    big = fg_mask_from_box((10, 12), (-9, -9, 99, 99))
    assert big.all()
    emp = fg_mask_from_box((10, 12), (5, 5, 5, 9))
    assert not emp.any()


# ------------------------------------------------------------- scene build
def _disc_scene():
    from scipy.ndimage import gaussian_filter as _gf
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:96, 0:96]
    img = np.full((96, 96, 3), 200, np.uint8)
    tex = np.clip(_gf(rng.integers(40, 220, (96, 96, 3)).astype(float),
                      sigma=(1, 1, 0)), 0, 255)
    inside = np.hypot(xx - 28, yy - 48) <= 24
    img[inside] = tex[inside].astype(np.uint8)
    h, w = img.shape[:2]
    anchors, sigs, u = {}, {}, 0
    for y in range(2, h - 1):
        for x in range(2, w - 1):
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, _types.SimpleNamespace(class_=cls.upper()))
            u += 1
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
    fv = FE.ViewInput(FE.ViewFields(img, field), graph)
    return img, fv


def _harness_profile():
    def curve(ch):
        return CAL.LLRCurve(channel=ch, relation="agreement",
                            edges=(0.0, 0.5, 1.0), llr=(-0.5, 1.5),
                            support=(10, 10), chance=0.0)
    return CAL.CalibratedLLRProfile(
        coverage=CAL.LLRCurve.neutral(CAL.COVERAGE_CHANNEL,
                                      CAL.COVERAGE_RELATION),
        dustbin=CAL.LLRCurve.neutral(CAL.DUSTBIN_CHANNEL,
                                     CAL.DUSTBIN_RELATION),
        channels={ch: curve(ch) for ch in
                  ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")},
        combo_weights={c: 1.0 for c in
                       ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")})


def _prompted_runner():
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
    r = Stage1Runner([stored], llr_profile=_harness_profile())
    allg = sorted(fv.graph.subgraph.anchor_of_node)
    fg_ids = [g for g in allg
              if fv.graph.subgraph.anchor_of_node[g][0] < 52][:180:9][:20]
    fg_pts = np.array([fv.graph.subgraph.anchor_of_node[g] for g in fg_ids],
                      float)
    bg_pts = np.array([[10, 10], [48, 10], [86, 10], [10, 48], [48, 48],
                       [86, 48], [10, 86], [48, 86], [86, 86], [24, 24],
                       [72, 24], [24, 72], [72, 72], [48, 24]], float)
    prev_xy = np.vstack([bg_pts, fg_pts])
    bg = np.array([True] * len(bg_pts) + [False] * len(fg_ids))
    mask = np.zeros(img.shape[:2], bool)
    mask[:, :58] = True
    return r, img, fv, fg_ids, prev_xy, bg, mask


def _step(r, img, fv, fg_ids, prev_xy, bg, t, move=(2.0, 1.0), **kw):
    cur = prev_xy.copy()
    cur[~bg] += move
    r.step_frame(image=img, prev_xy=prev_xy, cur_xy=cur, bg_mask=bg,
                 tracked_ids=fg_ids, view_id=f"tracked:{t}",
                 object_id="obj1",
                 prev_graph=fv.graph, **kw)
    return cur


def test_prompted_mask_gates_build_and_freezes_inside_mask():
    r, img, fv, fg_ids, prev_xy, bg, mask = _prompted_runner()
    cur = prev_xy
    gated_seen = False
    for t in range(6):
        cur = _step(r, img, fv, fg_ids, cur, bg, t, fg_mask=mask)
        gated_seen = gated_seen or bool(getattr(r, "_z5_pm_gated", False))
    assert gated_seen, "prompted builds must count as gated"
    attn = r._attn
    assert attn is not None and attn.has_anchor, (
        f"slot 0 must freeze under prompt (info_def="
        f"{attn.deferred_low_info} enc_def={attn.deferred_low_enc} "
        f"warm_def={attn.deferred_warmup} streak={attn.freeze_streak})")
    anch = np.asarray(attn._bank[0].anchors, float)
    assert len(anch) > 0
    assert (anch[:, 0] < 58).all(), "frozen anchors strictly inside mask"


def test_prompted_box_converts_at_enrollment():
    r, img, fv, fg_ids, prev_xy, bg, mask = _prompted_runner()
    cur = _step(r, img, fv, fg_ids, prev_xy, bg, 0,
                fg_box=(4, 20, 56, 76))
    fm = r._frame_fg_mask
    assert fm is not None and fm.shape == img.shape[:2]
    assert int(fm.sum()) == 52 * 56
    assert fm[20:76, 4:56].all() and not fm[:20].any()


def test_unprompted_freeze_waits_for_fg_witness():
    """Present-but-inactive belief: streak resets, no freeze."""
    r, img, fv, fg_ids, prev_xy, bg, mask = _prompted_runner()
    r._update_top_down_belief = lambda: None  # hold belief inactive
    cur = _step(r, img, fv, fg_ids, prev_xy, bg, 0)  # enroll, unprompted
    attn = r._get_attn()
    assert attn is not None and not attn.has_anchor
    bel = getattr(r, "last_top_down_belief", None)
    assert bel is not None and not getattr(bel, "active", False)
    # simulate a gated, seed-armed fresh build with no fg witness
    r._z5_pm_gated = True
    r._z5_seed_pending = True
    r._z5_ref_pm = 0
    r._frame_fg_mask = None
    attn.freeze_streak = 2
    r._update_ordinal_cues({}, {})
    assert not attn.has_anchor
    assert int(getattr(r, "_freeze_deferred_no_witness", 0) or 0) >= 1
    assert attn.freeze_streak == 0
