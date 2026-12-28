"""L7/L8/L9/L15b completion features (all default OFF).

Covers: L7 full freeze guards + provisional revocation, L8
cluttered figure weights, L9 static readmission, L15b shadow
confidence attenuation -- each with default-off parity.
"""
import inspect
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest


def _verdict(action):
    from p6ext.memory_attention import AttentionVerdict
    return AttentionVerdict(action=action, combined_score=None,
                            median_score=None)


# --------------------------------------------------------------- defaults

def test_all_new_flags_default_off():
    from p6ext.memory_attention import AttentionConfig
    from p6ext.runner import Stage1Runner, build_tracked_map
    from matching.m70.placemap import (_place_figure_weight,
                                      build_place_map)
    from lenses.v4 import RegionShapeLens, SurfaceLens

    assert AttentionConfig().enable_l7_full_guards is False
    init = inspect.signature(Stage1Runner.__init__).parameters
    for name in ("enable_l7_full_guards",
                 "enable_l8_cluttered_figure_weight",
                 "enable_l9_static_readmit"):
        assert init[name].default is False, name
    r = Stage1Runner([])
    assert r.enable_l7_full_guards is False
    assert r.enable_l8_cluttered_figure_weight is False
    assert r.enable_l9_static_readmit is False
    assert SurfaceLens.enable_l15b_shadow_conf is False
    assert RegionShapeLens.enable_l15b_shadow_conf is False
    for fn in (_place_figure_weight, build_place_map, build_tracked_map):
        sig = inspect.signature(fn)
        assert sig.parameters["enable_l8_cluttered_figure_weight"].default \
            is False, fn.__name__
        assert sig.parameters["interior_map"].default is None, fn.__name__


# ------------------------------------------------------------------- L7

def _snap(n=6, gated=True):
    from p6ext.memory_attention import PlaceSnapshot
    anchors = np.array([[10.0 + 5 * i, 20.0] for i in range(n)])
    from p6ext.memory_attention import DESCRIPTOR_CUES
    mats = {c: np.zeros((n, 4)) for c in DESCRIPTOR_CUES}
    return PlaceSnapshot(anchors, mats, 10.0, gated)


def _attn(**kw):
    from p6ext.memory_attention import AttentionConfig, MemoryAttention
    kw.setdefault("enable_l7_full_guards", True)
    return MemoryAttention(AttentionConfig(**kw))


def test_l7_border_frac_veto_and_boundary():
    att = _attn()
    assert att.freeze_anchor(_snap(), border_frac=0.5) is False
    assert att.deferred_border_frac == 1
    assert att.bank_size == 0
    assert att.freeze_streak == 0
    # Exactly 0.25 does not defer (strict >).
    att2 = _attn()
    assert att2.freeze_anchor(_snap(), border_frac=0.25) is True
    assert att2.bank_size == 1
    # Unmeasured (None) never defers.
    att3 = _attn()
    assert att3.freeze_anchor(_snap(), border_frac=None) is True


def test_l7_periodic_reg_veto():
    att = _attn()
    assert att.freeze_anchor(_snap(), median_reg=0.45) is False
    assert att.deferred_periodic_reg == 1
    assert att.bank_size == 0
    att2 = _attn()
    assert att2.freeze_anchor(_snap(), median_reg=0.44) is True


def test_l7_enc_motion_or_rescue():
    # Low enclosure contrast defers UNLESS fg motion coverage rescues.
    att = _attn(freeze_min_enc_contrast=0.05)
    assert att.freeze_anchor(_snap(), enc_contrast=0.01,
                             fg_motion_frac=0.40) is True
    att2 = _attn(freeze_min_enc_contrast=0.05)
    assert att2.freeze_anchor(_snap(), enc_contrast=0.01,
                              fg_motion_frac=0.39) is False
    assert att2.deferred_low_enc == 1
    att3 = _attn(freeze_min_enc_contrast=0.05)
    assert att3.freeze_anchor(_snap(), enc_contrast=0.01,
                              fg_motion_frac=None) is False
    # Flag OFF: kwargs ignored entirely (legacy deferral).
    from p6ext.memory_attention import AttentionConfig, MemoryAttention
    att4 = MemoryAttention(AttentionConfig(freeze_min_enc_contrast=0.05))
    assert att4.freeze_anchor(_snap(), enc_contrast=0.01,
                              fg_motion_frac=0.95,
                              border_frac=0.9, median_reg=0.99) is False
    assert att4.deferred_low_enc == 1
    assert att4.deferred_border_frac == 0
    assert att4.deferred_periodic_reg == 0


def test_l7_frozen_guards_flagoff_freezes():
    from p6ext.memory_attention import AttentionConfig, MemoryAttention
    att = MemoryAttention(AttentionConfig())
    assert att.freeze_anchor(_snap(), border_frac=0.99,
                             median_reg=0.99) is True
    assert att.bank_size == 1


def test_l7_provisional_revocation_three_vetoes():
    att = _attn()
    assert att.freeze_anchor(_snap()) is True
    assert att.note_slot0_verdict(_verdict("veto")) is False
    assert att.note_slot0_verdict(_verdict("veto")) is False
    assert att.bank_size == 1
    # Abstain: no increment, no reset, no revocation.
    assert att.note_slot0_verdict(_verdict("abstain")) is False
    assert att._slot0_veto_streak == 2
    assert att.bank_size == 1
    # Third veto (streak preserved across the abstain) revokes.
    assert att.note_slot0_verdict(_verdict("veto")) is True
    assert att.bank_size == 0
    assert att.revoked_provisional == 1
    assert att._slot0_veto_streak == 0 and att._slot0_age == 0


def test_l7_hold_resets_veto_streak():
    att = _attn()
    assert att.freeze_anchor(_snap()) is True
    att.note_slot0_verdict(_verdict("veto"))
    att.note_slot0_verdict(_verdict("veto"))
    att.note_slot0_verdict(_verdict("hold"))
    assert att._slot0_veto_streak == 0
    att.note_slot0_verdict(_verdict("veto"))
    att.note_slot0_verdict(_verdict("veto"))
    assert att.bank_size == 1          # only 2 consecutive vetoes
    assert att.note_slot0_verdict(_verdict("veto")) is True
    assert att.bank_size == 0


def test_l7_age_once_per_call_and_permanence():
    att = _attn()
    assert att.freeze_anchor(_snap()) is True
    for k in range(1, 11):
        assert att.note_slot0_verdict(_verdict("abstain")) is False
        assert att._slot0_age == k     # exactly +1 per call
    # Permanent after frame 10: vetoes no longer revoke.
    for _ in range(3):
        assert att.note_slot0_verdict(_verdict("veto")) is False
    assert att.bank_size == 1
    assert att.revoked_provisional == 0
    assert att._slot0_age == 10


def test_l7_note_inert_when_flag_off():
    from p6ext.memory_attention import AttentionConfig, MemoryAttention
    att = MemoryAttention(AttentionConfig())
    assert att.freeze_anchor(_snap()) is True
    for _ in range(3):
        assert att.note_slot0_verdict(_verdict("veto")) is False
    assert att.bank_size == 1


def test_l7_runner_tick_revokes_and_clears_z4_region():
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([], enable_z5_fixes=True,
                     enable_l7_full_guards=True)
    attn = r._get_attn()
    assert attn is not None
    assert attn.cfg.enable_l7_full_guards is True
    # AttentionConfig is frozen: install slot 0 directly (the
    # freeze guards themselves are covered by the pure tests).
    attn._bank.append(_snap())
    attn._slot0_age = 0
    attn._slot0_veto_streak = 0
    r._z4_last_region = ((10.0, 10.0, 30.0), 3)
    r._attn_verify_pm = lambda pm: _verdict("veto")
    r._l7_slot0_tick()
    r._l7_slot0_tick()
    assert r._z4_last_region is not None
    r._l7_slot0_tick()                 # third veto -> revoke
    assert attn.bank_size == 0
    assert r._z4_last_region is None


def test_l7_runner_freeze_helpers():
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([])
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    grat = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 6.0)
    r._image = np.stack([grat] * 3, axis=-1)
    snap_c = NS(anchors=np.array([[48.0, 48.0], [40.0, 44.0]]),
                support_radius=10.0)
    assert r._freeze_median_reg(snap_c) > 0.45          # grating
    blob = np.exp(-(((xx - 48) ** 2 + (yy - 48) ** 2) / 200.0))
    r._image = np.stack([blob] * 3, axis=-1)
    assert r._freeze_median_reg(snap_c) < 0.45          # smooth blob
    # Corner anchors have no fully-inside 24x24 patch -> None.
    snap_corner = NS(anchors=np.array([[2.0, 2.0]]), support_radius=10.0)
    assert r._freeze_median_reg(snap_corner) is None
    # Border fraction: 2% strip of 100px frame.
    r._image = np.zeros((100, 100, 3), np.uint8)
    snap_b = NS(anchors=np.array([[1.0, 50.0], [50.0, 50.0],
                                  [99.0, 50.0]]), support_radius=10.0)
    assert r._freeze_border_frac(snap_b) == pytest.approx(2 / 3)
    snap_mid = NS(anchors=np.array([[50.0, 50.0]]), support_radius=10.0)
    assert r._freeze_border_frac(snap_mid) == 0.0
    # Motion fraction [audit]: 2 of 3 anchors sit on tracks that
    # moved >= 0.5 px between prev_pos and cur_pos.  Proximity to
    # _positions2d alone NEVER counts any more.
    snap_m = NS(anchors=np.array([[20.0, 20.0], [22.0, 22.0],
                                  [80.0, 80.0]]), support_radius=10.0)
    prev_pos = {"t1": (19.0, 20.0), "t2": (22.0, 22.0)}
    cur_pos = {"t1": (20.0, 20.0), "t2": (22.0, 22.0)}
    # t1 moved 1.0 px; t2 is static (0 px) -> only anchor 1 counts.
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=cur_pos) == pytest.approx(1 / 3)
    cur_moved = {"t1": (20.0, 20.0), "t2": (23.0, 22.0)}
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=cur_moved) \
        == pytest.approx(2 / 3)
    # No motion measurement possible -> None (never rescue).
    assert r._freeze_fg_motion_frac(snap_m) is None
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos={}, cur_pos=cur_pos) is None
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos={}) is None
    # Tracks only in cur (no prev witness) never count as moving.
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos={"t9": (0.0, 0.0)}, cur_pos=cur_moved) == 0.0


def test_l7_static_tracks_do_not_rescue_low_enclosure():
    # [Audit] static foreground tracks (0 px/frame) must NOT
    # rescue a low enclosure contrast; genuinely moving tracks
    # (>= 0.5 px) do.
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([])
    snap_m = NS(anchors=np.array([[20.0, 20.0], [21.0, 21.0],
                                  [80.0, 80.0]]), support_radius=10.0)
    prev_pos = {"t1": (20.0, 20.0), "t2": (22.0, 22.0)}
    static_cur = dict(prev_pos)                       # 0 px motion
    frac_static = r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=static_cur)
    assert frac_static == 0.0
    att = _attn(freeze_min_enc_contrast=0.05)
    assert att.freeze_anchor(_snap(), enc_contrast=0.01,
                             fg_motion_frac=frac_static) is False
    assert att.deferred_low_enc == 1 and att.bank_size == 0
    # Sub-threshold motion (0.3 px) also does not rescue.
    creep_cur = {"t1": (20.3, 20.0), "t2": (22.0, 22.3)}
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=creep_cur) == 0.0
    # Moving tracks rescue (2/3 anchors on >= 0.5 px tracks).
    moved_cur = {"t1": (21.0, 20.0), "t2": (22.0, 23.0)}
    frac_moved = r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=moved_cur)
    assert frac_moved == pytest.approx(2 / 3)
    att2 = _attn(freeze_min_enc_contrast=0.05)
    assert att2.freeze_anchor(_snap(), enc_contrast=0.01,
                              fg_motion_frac=frac_moved) is True


def test_l7_fg_motion_ego_compensation():
    # [Audit] with a valid same-frame ego transform, pure camera
    # translation is compensated away (residual < 0.5 px -> not
    # moving); without a valid ego the raw displacement counts.
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([])
    snap_m = NS(anchors=np.array([[20.0, 20.0], [21.0, 21.0]]),
                support_radius=10.0)
    prev_pos = {"t1": (19.0, 20.0), "t2": (21.0, 21.0)}
    cur_pos = {"t1": (20.0, 20.0), "t2": (22.0, 21.0)}   # +1x camera pan
    r._last_ego_T = None
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=cur_pos) == 1.0
    # Ego (s=1, R=I, t=(1,0)): residual 0 -> nothing moving.
    r._last_ego_T = (1.0, np.eye(2), np.array([1.0, 0.0]))
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=cur_pos) == 0.0
    # Array (3, 2) form parses identically.
    r._last_ego_T = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=cur_pos) == 0.0
    # Malformed ego -> raw displacement fallback.
    r._last_ego_T = ("junk", None, object())
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=cur_pos) == 1.0
    r._last_ego_T = (float("nan"), np.eye(2), np.zeros(2))
    assert r._freeze_fg_motion_frac(
        snap_m, prev_pos=prev_pos, cur_pos=cur_pos) == 1.0


# ------------------------------------------------------------------- L8

def test_l8_place_figure_weight_cluttered():
    from matching.m70.placemap import _place_figure_weight
    fig = np.zeros((40, 40))
    interior = np.zeros((40, 40))
    interior[:, :20] = 0.9
    interior[:, 20:] = 0.1
    on = dict(interior_map=interior,
              enable_l8_cluttered_figure_weight=True)
    wl = _place_figure_weight(fig, False, 10.0, 20.0, 6.0, 0.0, **on)
    wr = _place_figure_weight(fig, False, 30.0, 20.0, 6.0, 0.0, **on)
    assert wl > 0.8 and wr < 0.2                    # fg/bg separation
    # Flag off / missing map / mismatched map: legacy 1.0 exactly.
    assert _place_figure_weight(fig, False, 10.0, 20.0, 6.0, 0.0) == 1.0
    assert _place_figure_weight(
        fig, False, 10.0, 20.0, 6.0, 0.0,
        interior_map=None, enable_l8_cluttered_figure_weight=True) == 1.0
    assert _place_figure_weight(
        fig, False, 10.0, 20.0, 6.0, 0.0,
        interior_map=np.zeros((9, 9)),
        enable_l8_cluttered_figure_weight=True) == 1.0
    # Strong border ownership blends 70/30; |own| == 0.125 does not.
    half = np.full((40, 40), 0.5)
    kw = dict(interior_map=half, enable_l8_cluttered_figure_weight=True)
    assert _place_figure_weight(fig, False, 20.0, 20.0, 6.0, 1.0,
                                **kw) == pytest.approx(0.65)
    assert _place_figure_weight(fig, False, 20.0, 20.0, 6.0, 0.125,
                                **kw) == pytest.approx(0.5)
    assert _place_figure_weight(fig, False, 20.0, 20.0, 6.0, -0.5,
                                **kw) == pytest.approx(0.425)
    # Uniform border: flag changes nothing (legacy disk-mean path).
    fig2 = np.full((40, 40), 0.3)
    a = _place_figure_weight(fig2, True, 20.0, 20.0, 6.0, 0.0)
    b = _place_figure_weight(fig2, True, 20.0, 20.0, 6.0, 0.0, **kw)
    assert a == b == pytest.approx(0.3)


def test_l8_build_place_map_descriptors_invariant(tmp_path):
    import cv2
    from matching.m70.placemap import build_place_map
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    path = str(tmp_path / "clutter.png")
    assert cv2.imwrite(path, img)
    pm_off = build_place_map(path, view_id="v", object_id="o")
    pm_on = build_place_map(path, view_id="v", object_id="o",
                            interior_map=np.full((128, 128), 0.9),
                            enable_l8_cluttered_figure_weight=True)
    assert len(pm_off.places) == len(pm_on.places) > 0
    fw_off = [p.figure_weight for p in pm_off.places]
    fw_on = [p.figure_weight for p in pm_on.places]
    assert all(v == 1.0 for v in fw_off)            # cluttered abstains
    assert any(v < 0.99 for v in fw_on)             # interior separates
    assert fw_off != fw_on
    # BOUNDARY / SURFACE / STRUCTURE descriptors bit-identical.
    ro_off = {r.place_id: r for r in pm_off.readouts}
    ro_on = {r.place_id: r for r in pm_on.readouts}
    assert set(ro_off) == set(ro_on)
    for pid, r0 in ro_off.items():
        r1 = ro_on[pid]
        for fld in ("boundary", "surface", "structure"):
            assert np.array_equal(np.asarray(getattr(r0, fld), float),
                                  np.asarray(getattr(r1, fld), float)), \
                (pid, fld)


def test_l8_runner_info_floor():
    # Stubbed step_frame drive (probe-verified): places carry
    # figure_weight 0.1; with L8 on info floors to 0.25, off stays.
    from p6ext.runner import Stage1Runner
    rng = np.random.default_rng(0)
    IMG = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    anchors = [(20.0 + 20 * i, 20.0 + 20 * j)
               for j in range(5) for i in range(5)][:20]
    places = [NS(place_id="p%d" % i, anchor=a, figure_weight=0.1)
              for i, a in enumerate(anchors)]
    pm = NS(view_id="v1", object_id="part", places=places,
            by_id={p.place_id: p for p in places},
            support_radius=20.0, extent=100.0)

    def run(flag):
        r = Stage1Runner([], enable_l8_cluttered_figure_weight=flag)
        captured = {}
        r.controller.step = lambda obs: captured.update(
            info=dict(obs[0].info)) or "ok"
        r._pm = pm
        r._geoms = {}
        r._prev_graph = object()
        r._refresh_2d = lambda obs: True
        lk = ["lk%d" % i for i in range(len(places))]
        for p in places:
            r.tracks.register(p.place_id)
        r._head_place_by_tid = {
            r.tracks.track_of(p.place_id): p for p in places}
        r._positions2d = {lk[i]: anchors[i] for i in range(len(places))}
        r._lk_by_track2d = {
            r.tracks.track_of(p.place_id): lk[i]
            for i, p in enumerate(places)}
        xy = np.array(anchors, float)
        r.step_frame(image=IMG, prev_xy=xy, cur_xy=xy,
                     bg_mask=np.zeros(len(xy), bool), tracked_ids=lk,
                     view_id="v1", object_id="part")
        return captured.get("info", {})

    info_on = run(True)
    info_off = run(False)
    assert len(info_on) == 20 and len(info_off) == 20
    assert set(info_on.values()) == {0.25}
    assert set(info_off.values()) == {0.1}


def test_l8_step_frame_primary_build_passes_interior(monkeypatch):
    # [Audit fix 1] step_frame's PRIMARY build_tracked_map calls
    # (not just _refresh_2d) must carry interior_map + the L8 flag
    # when enabled, and (None, False) when disabled.  The builder
    # is captured (not executed): the drive reaches the primary
    # path via a static-ego frame with a stub prev graph.
    import p6ext.runner as runner_mod
    from p6ext.runner import Stage1Runner
    rng = np.random.default_rng(0)
    IMG = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    anchors = [(20.0 + 15 * i, 20.0 + 15 * j)
               for j in range(4) for i in range(4)][:12]
    places = [NS(place_id="p%d" % i, anchor=a, figure_weight=0.1)
              for i, a in enumerate(anchors)]
    pm = NS(view_id="v1", object_id="part", places=places,
            by_id={p.place_id: p for p in places},
            support_radius=15.0, extent=80.0)
    gx, gy = np.meshgrid([10.0, 40.0, 70.0, 90.0],
                         [10.0, 40.0, 70.0, 90.0])
    bg = np.c_[gx.ravel(), gy.ravel()]

    def run(flag):
        calls = []

        def fake_build(*a, **k):
            calls.append(k)
            return (None, {}, False)

        monkeypatch.setattr(runner_mod, "build_tracked_map", fake_build)
        r = Stage1Runner([], enable_l8_cluttered_figure_weight=flag)
        r.controller.step = lambda obs: "ok"
        r._pm = pm
        r._geoms = {}
        r._prev_graph = object()
        r._refresh_2d = lambda obs: True     # isolate the primary path
        lk = ["lk%d" % i for i in range(len(places))]
        for p in places:
            r.tracks.register(p.place_id)
        r._head_place_by_tid = {
            r.tracks.track_of(p.place_id): p for p in places}
        r._positions2d = {lk[i]: anchors[i] for i in range(len(places))}
        r._lk_by_track2d = {
            r.tracks.track_of(p.place_id): lk[i]
            for i, p in enumerate(places)}
        xy_fg = np.array(anchors, float)
        prev = np.vstack([bg, xy_fg])
        cur = prev.copy()
        bg_mask = np.array([True] * len(bg) + [False] * len(xy_fg))
        r.step_frame(image=IMG, prev_xy=prev, cur_xy=cur,
                     bg_mask=bg_mask, tracked_ids=lk,
                     view_id="v1", object_id="part")
        return calls

    calls_on = run(True)
    assert calls_on, "primary build_tracked_map never reached"
    for k in calls_on:
        assert k.get("enable_l8_cluttered_figure_weight") is True
        imap = k.get("interior_map")
        assert imap is not None
        assert np.asarray(imap).shape == (96, 96)
    calls_off = run(False)
    assert calls_off
    for k in calls_off:
        assert k.get("enable_l8_cluttered_figure_weight") is False
        assert k.get("interior_map") is None


def test_l8_interior_map_helper_contract():
    # [Audit fix 1] the shared helper returns (None, False) flag-off
    # and (field, True) flag-on, (None, True) without an image.
    from p6ext.runner import Stage1Runner
    rng = np.random.default_rng(1)
    r_off = Stage1Runner([])
    r_off._image = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    assert r_off._l8_interior_map() == (None, False)
    r_on = Stage1Runner([], enable_l8_cluttered_figure_weight=True)
    imap, on = r_on._l8_interior_map()
    assert on is True and imap is None            # no image yet
    r_on._image = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    imap, on = r_on._l8_interior_map()
    assert on is True and np.asarray(imap).shape == (32, 32)


def test_l8_nonfinite_interior_abstains():
    # [Audit] a NaN-poisoned interior map abstains to legacy 1.0
    # instead of propagating NaN into figure_weight.
    from matching.m70.placemap import _place_figure_weight
    fig = np.zeros((40, 40))
    bad = np.full((40, 40), np.nan)
    kw = dict(interior_map=bad, enable_l8_cluttered_figure_weight=True)
    assert _place_figure_weight(fig, False, 20.0, 20.0, 6.0, 0.0,
                                **kw) == 1.0
    # Non-finite ownership reads as 0 (plain enc_disk returned).
    half = np.full((40, 40), 0.5)
    kw2 = dict(interior_map=half, enable_l8_cluttered_figure_weight=True)
    assert _place_figure_weight(fig, False, 20.0, 20.0, 6.0,
                                float("nan"), **kw2) == pytest.approx(0.5)


def test_l8_reslice_child_passes_interior(monkeypatch):
    # [Audit] _reslice_child's build_place_map calls carry the
    # same interior_map + flag (single _l8_interior_map helper).
    import p6ext.runner as runner_mod
    from p6ext.runner import Stage1Runner
    calls = []

    def fake_bpm(*a, **k):
        calls.append(k)
        return NS(view_id=k.get("view_id"))

    monkeypatch.setattr(runner_mod, "build_place_map", fake_bpm)
    monkeypatch.setattr(runner_mod, "tracked_view_input",
                        lambda *a, **k: object())
    rng = np.random.default_rng(2)
    r = Stage1Runner([], enable_l8_cluttered_figure_weight=True)
    r._image = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
    r._pm = NS(view_id="v1", object_id="part")
    r._prev_graph = object()
    r._cur_positions = {"n1": (10.0, 10.0)}
    r._depths = []
    meas = {"t1": (NS(anchor=np.array([10.0, 10.0])), None,
                   NS(observable=True))}
    r._reslice_child("child", ["t1"], meas, np.zeros((48, 48), bool))
    assert calls, "build_place_map never reached from _reslice_child"
    for k in calls:
        assert k.get("enable_l8_cluttered_figure_weight") is True
        assert np.asarray(k.get("interior_map")).shape == (48, 48)


def test_l15b_shadow_mean_accepts_array_points():
    # [Audit] ndarray point clouds must not raise (ambiguous truth
    # on `points or ()`); they sample identically to point lists.
    from lenses.v4 import _shadow_mean_at_points
    sm = np.full((30, 30), 0.5)
    pts_arr = np.array([[5.0, 5.0], [10.0, 10.0]])
    assert _shadow_mean_at_points(sm, pts_arr) == pytest.approx(0.5)
    assert _shadow_mean_at_points(sm, [(5.0, 5.0)]) == pytest.approx(0.5)
    assert _shadow_mean_at_points(sm, None) is None
    assert _shadow_mean_at_points(sm, 3.5) is None


def test_l7_guard_parsers_reject_bool_and_inf():
    # [Audit fix 4] True/float("inf") guard kwargs read as
    # unmeasured: bool must not defer (border) or rescue (motion),
    # inf must not defer (median_reg) or rescue (fg_motion_frac).
    att = _attn(freeze_min_enc_contrast=0.05)
    assert att.freeze_anchor(_snap(), enc_contrast=0.01,
                             fg_motion_frac=True, border_frac=True,
                             median_reg=float("inf")) is False
    assert att.deferred_low_enc == 1            # enc deferral fired
    assert att.deferred_border_frac == 0        # True did NOT defer
    assert att.deferred_periodic_reg == 0       # inf did NOT defer
    assert att.bank_size == 0                   # True did NOT rescue
    att2 = _attn(freeze_min_enc_contrast=0.05)
    assert att2.freeze_anchor(_snap(), enc_contrast=0.01,
                              fg_motion_frac=float("inf")) is False
    assert att2.deferred_low_enc == 1 and att2.bank_size == 0
    # NaN/-inf are unmeasured too: a clean candidate still freezes.
    att3 = _attn(freeze_min_enc_contrast=0.05)
    assert att3.freeze_anchor(_snap(), enc_contrast=None,
                              border_frac=float("nan"),
                              median_reg=float("-inf"),
                              fg_motion_frac=float("nan")) is True


def test_l7_step_frame_freeze_frame_not_aged(monkeypatch):
    # [Audit fix 3] a step_frame whose ordinal update freezes
    # slot 0 must leave _slot0_age == 0 at frame end (the
    # end-of-frame tick is skipped on the freeze frame: no
    # ageing, no verdict overwrite) -- 10 full future frames
    # remain; the t+1 frame ticks normally.
    import p6ext.runner as runner_mod
    from p6ext.memory_attention import (AttentionConfig, MemoryAttention)
    from p6ext.runner import Stage1Runner
    rng = np.random.default_rng(0)
    IMG = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    anchors = [(20.0 + 15 * i, 20.0 + 15 * j)
               for j in range(4) for i in range(4)][:12]
    places = [NS(place_id="p%d" % i, anchor=a, figure_weight=0.5,
                 edge_flags={}) for i, a in enumerate(anchors)]
    pm = NS(view_id="v1", object_id="part", places=places,
            by_id={p.place_id: p for p in places},
            support_radius=15.0, extent=80.0,
            centroid=(48.0, 48.0), readouts=[])
    gx, gy = np.meshgrid([10.0, 40.0, 70.0, 90.0],
                         [10.0, 40.0, 70.0, 90.0])
    bg = np.c_[gx.ravel(), gy.ravel()]
    monkeypatch.setattr(runner_mod, "try_snapshot",
                        lambda pm_, gated, cfg: _snap())
    monkeypatch.setattr(runner_mod, "build_tracked_map",
                        lambda *a, **k: (None, {}, False))
    r = Stage1Runner([], enable_l7_full_guards=True,
                     enable_motion_gated_places=True,
                     enable_z5_fixes=True)
    r.controller.step = lambda obs: "ok"
    r._attn = MemoryAttention(AttentionConfig(
        freeze_min_info=0.0, freeze_min_enc_contrast=0.0,
        enable_l7_full_guards=True))
    r._pm = pm
    r._geoms = {}
    r._prev_graph = object()
    r._refresh_2d = lambda obs: True
    lk = ["lk%d" % i for i in range(len(places))]
    for p in places:
        r.tracks.register(p.place_id)
    r._head_place_by_tid = {
        r.tracks.track_of(p.place_id): p for p in places}
    r._positions2d = {lk[i]: anchors[i] for i in range(len(places))}
    r._lk_by_track2d = {
        r.tracks.track_of(p.place_id): lk[i]
        for i, p in enumerate(places)}
    r._z5_seed_pending = True
    r._z5_pm_gated = True            # a gated build is current
    r.last_top_down_belief = None
    sentinel = NS(action="sentinel")
    r.last_attention_verdict = sentinel
    xy_fg = np.array(anchors, float)
    prev = np.vstack([bg, xy_fg])
    cur = prev.copy()
    bg_mask = np.array([True] * len(bg) + [False] * len(xy_fg))

    def drive(view):
        return r.step_frame(image=IMG, prev_xy=prev, cur_xy=cur,
                            bg_mask=bg_mask, tracked_ids=lk,
                            view_id=view, object_id="part")

    assert drive("v1") == "ok"
    assert r._attn.bank_size == 1                 # slot 0 froze
    assert r._attn._slot0_age == 0                # NOT aged same frame
    assert r.last_attention_verdict is sentinel   # tick did not run
    assert r._l7_slot0_frozen_now is False        # marker consumed
    assert drive("v2") == "ok"
    assert r._attn._slot0_age == 1                # ticks from t+1
    assert r.last_attention_verdict is not sentinel


def test_l7_freeze_garbage_kwargs_never_raise():
    # [Audit] unparseable L7 guard kwargs read as unmeasured:
    # no raise, no deferral, no rescue.
    att = _attn(freeze_min_enc_contrast=0.05)
    assert att.freeze_anchor(_snap(), enc_contrast=0.01,
                             fg_motion_frac="fast!",
                             border_frac="edgey",
                             median_reg=object()) is False
    assert att.deferred_low_enc == 1
    assert att.deferred_border_frac == 0
    assert att.deferred_periodic_reg == 0


# ------------------------------------------------------------------- L9

def _l9_setup(monkeypatch, action, flag=True, fg_identity=True):
    from p6ext.figure import TemporalFigurePersistence
    from p6ext.runner import Stage1Runner

    img = np.full((96, 96, 3), (200, 200, 200), np.uint8)
    img[24:73, 24:73] = (50, 50, 50)
    mask = np.zeros((96, 96), bool)
    mask[24:73, 24:73] = True

    r = Stage1Runner([], enable_figure_gain=True,
                     enable_z5_fixes=True,
                     enable_l9_static_readmit=flag)
    persist = TemporalFigurePersistence()
    persist.store(mask, img)
    persist.age = 3
    r._fig_persist = persist
    r._cur_view_id = "v1"
    if fg_identity:
        r._positions2d = {"lk1": (30.0, 64.0)}
        r._last_place_to_tid = {"p0": "lk1"}
    else:
        # [Audit fix 3] all fg tracks lapsed: _fg_pids derives empty.
        r._positions2d = {}
        r._last_place_to_tid = {}
    r._pm = NS(view_id="v1", places=[NS(place_id="p0"),
                                     NS(place_id="p1"),
                                     NS(place_id="p2")],
               support_radius=12.0)

    pts = np.array([[30.0, 64.0], [40.0, 40.0], [50.0, 50.0]])
    pc = np.array([0.10, 0.90, 0.40])   # fg/coldrop, admit, enc-only
    rows = np.array([0, 1, 2])

    class _FakeAttn:
        has_anchor = True
        cfg = None

        def verify(self, snap):
            return _verdict(action)

        def matched_anchor_pairs(self, snap, verdict=None,
                                 with_idx=False):
            return (pts, pc, rows)

        def note_ungated_frame(self):
            pass

    r._attn = _FakeAttn()
    monkeypatch.setattr("p6ext.runner.try_snapshot",
                        lambda pm, gated, cfg: NS(anchors=pts))
    monkeypatch.setattr(
        "p6ext.figure._enclosure_map",
        lambda *a, **k: (np.full((96, 96), 0.9, np.float32), None))
    r._update_figure_gain(img)                  # prime prev image
    persist.age = 3                             # reset after prime abstain
    region = r._update_figure_gain(img)
    return r, persist, region


def _seed_point_set(region):
    pts = (region.seed_info or {}).get("seed_points") or []
    return {(float(x), float(y)) for x, y in pts}


def test_l9_static_readmit_hold_admits_without_cold_effects(monkeypatch):
    r, persist, region = _l9_setup(monkeypatch, "hold", flag=True)
    assert region is not None and region.abstain_reason is None
    kept = _seed_point_set(region)
    assert (40.0, 40.0) in kept                # admitted static point
    assert (50.0, 50.0) not in kept            # pair_cos 0.40 < 0.65
    assert (30.0, 64.0) not in kept            # cold pc 0.10 dropped
    # seed_source never "none" here (temporal also seeded).
    assert region.seed_source == "temporal_F"
    # TTL aged, NOT reset: static readmission is never corroboration.
    assert persist.age == 4


def test_l9_static_readmit_blocked_unless_hold(monkeypatch):
    _r, _p, region_hold = _l9_setup(monkeypatch, "hold", flag=True)
    _r2, _p2, region_veto = _l9_setup(monkeypatch, "veto", flag=True)
    _r3, _p3, region_off = _l9_setup(monkeypatch, "hold", flag=False)
    only_hold = _seed_point_set(region_hold) - _seed_point_set(region_veto)
    assert only_hold == {(40.0, 40.0)}
    assert _seed_point_set(region_hold) - _seed_point_set(region_off) \
        == {(40.0, 40.0)}


def test_l9_static_candidates_when_all_fg_lapsed(monkeypatch):
    # [Audit fix 3] _fg_pids empty (full-body pause): every
    # bank-matched place becomes a static_matched candidate, so
    # the hold-verified readmission and the legacy static witness
    # still fire.  Cold still abstains (no (30,64) cold seed).
    r_on, persist_on, region_on = _l9_setup(
        monkeypatch, "hold", flag=True, fg_identity=False)
    _r_off, _p_off, region_off = _l9_setup(
        monkeypatch, "hold", flag=False, fg_identity=False)
    assert region_on is not None and region_on.abstain_reason is None
    # Legacy static witness populated only via the new else-branch.
    sm_pts = {(float(x), float(y))
              for x, y in np.asarray(r_on._static_matched_pts, float)}
    assert (40.0, 40.0) in sm_pts
    assert (30.0, 64.0) in sm_pts            # candidate, pc 0.10 < 0.65
    # Readmission delta vs flag-off is exactly the admitted point.
    assert _seed_point_set(region_on) - _seed_point_set(region_off) \
        == {(40.0, 40.0)}
    assert (30.0, 64.0) not in _seed_point_set(region_on)
    assert (50.0, 50.0) not in _seed_point_set(region_on)
    # TTL aged, NOT reset by static readmission.
    assert persist_on.age == 4


def test_l9_parts2d_live_resolution_in_motion_gate():
    from p6ext.runner import Stage1Runner
    bel_pts = tuple((20.0 + dx, 20.0 + dy)
                    for dx in (-2, 0, 2) for dy in (-2, 0, 2))[:8]

    def gate(setup):
        r = Stage1Runner([], enable_motion_gated_places=True,
                         enable_l9_static_readmit=True)
        r._image = np.zeros((100, 100, 3), np.uint8)
        r._pm = None
        r._cur_view_id = "v1"
        r.last_top_down_belief = NS(active=True,
                                     expected_fg_points=bel_pts)
        r._z4_last_region = None
        r._z4_gate_calls = 0
        setup(r)
        return r._z4_motion_gate(None)[0]

    def child(frame, live):
        def s(r):
            r._parts2d = {"part:a": {
                "parent": "part", "tids": ["t1", "t2", "t3"],
                "positions": {"t1": (26.0, 20.0), "t2": (28.0, 20.0),
                              "t3": (30.0, 20.0)},
                "frame": frame}}
            r._positions2d = ({"t1": (26.0, 20.0), "t2": (28.0, 20.0),
                               "t3": (30.0, 20.0)} if live else {})
        return s

    base = gate(lambda r: None)
    assert base is not None
    live = gate(child("v0", True))
    stale = gate(child("v0", False))
    frozen_cur = gate(child("v1", False))

    def static_kind(r):
        r._parts2d = {"static_matched:part": {
            "parent": "part", "tids": ["t1", "t2", "t3"],
            "positions": {"t1": (26.0, 20.0), "t2": (28.0, 20.0),
                          "t3": (30.0, 20.0)},
            "frame": "v1", "kind": "static_matched"}}
        r._positions2d = {"t1": (26.0, 20.0), "t2": (28.0, 20.0),
                          "t3": (30.0, 20.0)}

    sk = gate(static_kind)
    # Live child anchors extend the aperture; stale split-frame
    # positions (frame != current) are NOT used; frozen positions
    # from THIS frame are; static_matched entries never echo in.
    assert live[2] > 2 * base[2]
    assert stale[2] == pytest.approx(base[2])
    assert frozen_cur[2] == pytest.approx(live[2])
    assert sk[2] == pytest.approx(base[2])


# ----------------------------------------------------------------- L15b

def test_l15b_surface_shadow_attenuation():
    from lenses.v4 import SurfaceLens
    lens = SurfaceLens()
    apos = {"a": (5.0, 5.0)}

    def emit(flag, sm):
        lens.enable_l15b_shadow_conf = flag
        obs = NS(_shadow_map=sm) if sm is not None else NS()
        return lens._emit_one(0, "a", 0.25, [], None, None, None, {},
                              obs, apos)

    d0 = emit(True, np.zeros((20, 20)))
    assert d0.z == 0.25                        # never inflated to 1.0
    d5 = emit(True, np.full((20, 20), 0.5))
    assert d5.z == pytest.approx(0.125)
    d1 = emit(True, np.ones((20, 20)))
    assert d1.z == pytest.approx(0.025)        # 0.25 * clip floor 0.1
    assert emit(False, np.ones((20, 20))).z == 0.25
    assert emit(True, None).z == 0.25          # missing map: unchanged
    assert emit(True, np.zeros((4, 4, 4))).z == 0.25   # malformed: same
    # sigma untouched by attenuation.
    assert d0.sigma.quantized == d5.sigma.quantized == d1.sigma.quantized
    assert tuple(d0.sigma.population) == tuple(d5.sigma.population)


def test_l15b_surface_member_vertices_sampled():
    from lenses.v4 import SurfaceLens
    lens = SurfaceLens()
    lens.enable_l15b_shadow_conf = True
    sm = np.zeros((30, 30))
    sm[10, 10] = 0.6                           # only member 1 in shadow
    flank = {"members": [{"vertex": (10.0, 10.0)},
                         {"vertex": (20.0, 20.0)}]}
    d = lens._emit_one(0, "a", 0.4, [], None, None, flank, {},
                       NS(_shadow_map=sm), {"a": (0.0, 0.0)})
    # mean over member vertices = (0.6 + 0) / 2 = 0.3 -> factor 0.7
    assert d.z == pytest.approx(0.28)


def test_l15b_region_shape_shadow_attenuation():
    from core.types import Detection, TypedSignature
    from lenses.v4 import RegionShapeLens
    base = 1_000_000_000
    pts = [(10.0 + 5 * i, 20.0 + 2.0 * math.sin(i * 0.7)) for i in range(8)]
    rho = tuple(("member", base + i, 0, "+") for i in range(8))
    det = Detection(k="PEAK_CHAIN", source_layer=0, scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL", class_="PEAK_CHAIN",
                        relation="CHAIN", quantized=(0, 0, 0, 0, 0, 0),
                        population=()),
                    alpha=base + 999, z=1.0, t=0, rho=rho)
    apos = {base + i: p for i, p in enumerate(pts)}

    def run(flag, sm):
        lens = RegionShapeLens()
        lens.enable_l15b_shadow_conf = flag
        obs = NS(_shadow_map=sm) if sm is not None else NS()
        out = lens.step(0, None, None, apos, None,
                        {"PEAK_CHAIN": [det]}, 0.0, None, obs)
        assert len(out) == 1
        return out[0]

    d0 = run(True, np.zeros((60, 80)))
    d8 = run(True, np.full((60, 80), 0.8))
    assert d0.z == 1.0
    assert d8.z == pytest.approx(0.2)
    assert run(False, np.full((60, 80), 0.8)).z == 1.0
    assert run(True, None).z == 1.0
    assert d0.sigma.quantized == d8.sigma.quantized
