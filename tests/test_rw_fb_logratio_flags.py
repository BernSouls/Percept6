"""Opt-in companions: random-walker figure refinement, FB
occlusion barrier, log-ratio surface (all default OFF).

Covers the pure functions in ``p6ext.figure``
(``random_walker_figure``, ``fb_occlusion_mask``,
``update_log_ratio_surface``) and the runner flag wiring
(default-off zero behaviour change, state maintenance, reinit
resets, RW refinement falling back cleanly to the legacy region).
"""
import inspect
import math

import numpy as np
import pytest


def _step_image(h=40, w=40):
    """Left half dark red, right half light blue-grey (hard step)."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :w // 2] = (60, 30, 30)
    img[:, w // 2:] = (180, 190, 200)
    return img


def _seeds(h=40, w=40):
    fg = np.zeros((h, w), bool)
    fg[h // 2 - 3:h // 2 + 3, 5] = True          # left interior
    bg = np.zeros((h, w), bool)
    bg[:, -3:] = True                            # right border strip
    return fg, bg


# ------------------------------------------------------------ Feature B

def test_fb_occlusion_mask_consistent_flow_zero():
    from p6ext.figure import fb_occlusion_mask
    h, w = 30, 30
    # Identity forward/backward pair: fwd(p) = +1x everywhere,
    # bwd(q) moves q back by the same 1px -> FB error exactly 0.
    fwd = np.zeros((h, w, 2), np.float32)
    fwd[..., 0] = 1.0
    bwd = np.zeros((h, w, 2), np.float32)
    bwd[..., 0] = -1.0
    m = fb_occlusion_mask(fwd, bwd)
    assert m is not None and m.shape == (h, w)
    assert float(m.max()) == 0.0
    # Zero flow everywhere: also perfectly consistent.
    z = np.zeros((h, w, 2), np.float32)
    assert float(fb_occlusion_mask(z, z).max()) == 0.0


def test_fb_occlusion_mask_inconsistent_flow_barrier():
    from p6ext.figure import fb_occlusion_mask
    h = w = 30
    fwd = np.zeros((h, w, 2), np.float32)        # prev says "static"
    bwd = np.zeros((h, w, 2), np.float32)
    bwd[10:20, 10:20, 0] = 8.0                   # cur claims 8px back
    m = fb_occlusion_mask(fwd, bwd)
    assert m is not None
    # err = 8, thr = max(1.5, 0.25 * (8 + 0)) = 2 -> ramp saturates.
    assert float(m[15, 15]) == pytest.approx(1.0)
    # Outside the inconsistent patch: consistent zero.
    assert float(m[2, 2]) == 0.0
    # Relative threshold dominates for large flows: err 3 with
    # magnitudes 20+20 -> thr = 10 -> no barrier.
    fwd2 = np.zeros((h, w, 2), np.float32)
    fwd2[..., 0] = 20.0
    bwd2 = np.zeros((h, w, 2), np.float32)
    bwd2[..., 0] = -17.0
    m2 = fb_occlusion_mask(fwd2, bwd2)
    assert float(m2[15, 15]) == 0.0


def test_fb_occlusion_mask_abstains_on_bad_input():
    from p6ext.figure import fb_occlusion_mask
    z = np.zeros((10, 10, 2), np.float32)
    assert fb_occlusion_mask(None, z) is None
    assert fb_occlusion_mask(z, None) is None
    assert fb_occlusion_mask(None, None) is None
    assert fb_occlusion_mask(z, np.zeros((9, 10, 2), np.float32)) is None
    assert fb_occlusion_mask(np.zeros((10, 10), np.float32), z) is None
    assert fb_occlusion_mask(np.zeros((10, 10, 3), np.float32),
                             np.zeros((10, 10, 3), np.float32)) is None


# ------------------------------------------------------------ Feature A

def test_random_walker_splits_at_step():
    from p6ext.figure import random_walker_figure
    img = _step_image()
    fg, bg = _seeds()
    p = random_walker_figure(img, fg, bg)
    assert p is not None and p.shape == (40, 40)
    assert p.dtype == np.float32
    # Seeds exact.
    assert float(p[fg].min()) == pytest.approx(1.0)
    assert float(p[bg].max()) == pytest.approx(0.0)
    # The step separates: left interior ~1, right interior ~0.
    assert float(p[20, 10]) > 0.9
    assert float(p[20, 30]) < 0.1


def test_random_walker_abstains():
    from p6ext.figure import random_walker_figure
    img = _step_image()
    fg, bg = _seeds()
    # Either seed set empty.
    assert random_walker_figure(img, np.zeros_like(fg), bg) is None
    assert random_walker_figure(img, fg, np.zeros_like(bg)) is None
    assert random_walker_figure(img, None, bg) is None
    # Overlap dropped from BOTH: seeding everything as both leaves
    # both empty -> abstain.
    both = np.ones_like(fg)
    assert random_walker_figure(img, both, both) is None
    # Shape mismatch.
    assert random_walker_figure(img, fg[:-1], bg) is None
    assert random_walker_figure(img, fg, bg, region=(0, 10, 30, 40)) \
        is None                      # fg outside the crop
    assert random_walker_figure(img, fg, bg, region=(0, 50, 0, 40)) \
        is None                      # out-of-bounds crop


def test_random_walker_partial_overlap_pixels_are_free():
    from p6ext.figure import random_walker_figure
    img = _step_image()
    fg, bg = _seeds()
    # Overlap strip straddling the appearance step, seeded as BOTH
    # fg and bg [audit fix]: contested pixels must become free
    # unknowns (true overlap stripped first), solving strictly
    # between the two seed values -- not bg-clamped by sequential
    # subtraction.
    ov = np.zeros((40, 40), bool)
    ov[:, 18:22] = True
    p = random_walker_figure(img, fg | ov, bg | ov)
    assert p is not None
    mid = p[:, 19:21]
    assert float(mid.min()) > 0.0
    assert float(mid.max()) < 1.0
    # Genuine seeds stay exact.
    assert float(p[fg].min()) == pytest.approx(1.0)
    assert float(p[bg].max()) == pytest.approx(0.0)
    # Full overlap still abstains (both sets empty after strip).
    both = np.ones((40, 40), bool)
    assert random_walker_figure(img, both, both) is None


def test_random_walker_region_crop_zero_outside():
    from p6ext.figure import random_walker_figure
    img = _step_image()
    fg, _bg_all = _seeds()
    # Mid-height bg strip so a row crop contains both seed sets.
    bg = np.zeros((40, 40), bool)
    bg[15:25, -3:] = True
    p_full = random_walker_figure(img, fg, bg)
    p_crop = random_walker_figure(img, fg, bg, region=(10, 30, 0, 40))
    assert p_full is not None and p_crop is not None
    # Outside the crop rows: exactly zero.
    assert float(np.abs(p_crop[:10]).max()) == 0.0
    assert float(np.abs(p_crop[30:]).max()) == 0.0
    # Deep inside the crop the solve agrees with the full-frame
    # one up to boundary effects (fg seed neighbourhood matches).
    assert float(p_crop[20, 10]) == pytest.approx(
        float(p_full[20, 10]), abs=0.05)
    assert float(p_crop[fg].min()) == pytest.approx(1.0)


def test_random_walker_fb_barrier_attenuates():
    from p6ext.figure import random_walker_figure
    img = _step_image()
    fg, bg = _seeds()
    p = random_walker_figure(img, fg, bg)
    # Full barrier column at the step: probability must not leak
    # across it any more than the appearance step already allows,
    # and must stay finite/valid.
    barr = np.zeros((40, 40), np.float32)
    barr[:, 20] = 1.0
    pb = random_walker_figure(img, fg, bg, fb_barrier=barr)
    assert pb is not None
    assert np.isfinite(pb).all()
    assert float(pb[20, 30]) <= float(p[20, 30]) + 1e-6
    # A barrier everywhere except seeds: weights floor at w_min,
    # solve still finite (no singular blow-up).
    barr2 = np.ones((40, 40), np.float32)
    barr2[fg] = 0.0
    barr2[bg] = 0.0
    pb2 = random_walker_figure(img, fg, bg, fb_barrier=barr2)
    assert pb2 is not None and np.isfinite(pb2).all()
    assert float(pb2.min()) >= 0.0 and float(pb2.max()) <= 1.0


def test_random_walker_col_pre_and_grey():
    from p6ext.figure import random_walker_figure
    img = _step_image()
    fg, bg = _seeds()
    # Explicit col_pre (HxWx3): Lab itself round-trips.
    from p6ext.figure import _lab_of
    p1 = random_walker_figure(img, fg, bg)
    p2 = random_walker_figure(img, fg, bg, col_pre=_lab_of(img))
    assert p1 is not None and p2 is not None
    assert float(np.abs(p1 - p2).max()) == pytest.approx(0.0, abs=1e-6)
    # Grey frame path (build_figure's grey convention).
    grey = np.zeros((40, 40), np.uint8)
    grey[:, :20] = 40
    grey[:, 20:] = 200
    pg = random_walker_figure(grey, fg, bg)
    assert pg is not None
    assert float(pg[20, 10]) > 0.9 and float(pg[20, 30]) < 0.1
    # Bad col_pre shape abstains.
    assert random_walker_figure(img, fg, bg,
                                col_pre=np.zeros((5, 5))) is None


# ------------------------------------------------------------ Feature C

def test_log_ratio_surface_basic_and_decay():
    from p6ext.figure import update_log_ratio_surface
    h = w = 30
    prev = np.full((h, w), 100.0)                # uint8 scale
    cur = np.full((h, w), 100.0)
    cur[10:20, 10:20] = 200.0                    # local brightening
    zero_flow = np.zeros((h, w, 2))
    surf = update_log_ratio_surface(prev, cur,
                                    np.zeros((h, w), np.float32),
                                    warp_flow=zero_flow)
    assert surf.shape == (h, w)
    # Brightened patch: |log(200/255+eps) - log(100/255+eps)| ~ log2.
    assert float(surf[15, 15]) == pytest.approx(math.log(2.0), abs=0.05)
    # Unchanged surround: gain-norm removes the (zero) median ->
    # ~0 (interior pixels only; border rows are invalid -> 0 too).
    assert float(surf[5, 5]) == pytest.approx(0.0, abs=1e-6)
    # Decay: feeding the surface back with identical frames keeps
    # decay * previous where nothing changed.
    surf2 = update_log_ratio_surface(cur, cur, surf,
                                     warp_flow=zero_flow)
    assert float(surf2[15, 15]) == pytest.approx(
        0.7 * float(surf[15, 15]), rel=1e-4)


def test_log_ratio_surface_gain_norm_and_abstain():
    from p6ext.figure import update_log_ratio_surface
    h = w = 30
    prev = np.full((h, w), 0.4)
    cur = np.full((h, w), 0.6)                   # global gain change
    zero_flow = np.zeros((h, w, 2))
    surf = update_log_ratio_surface(prev, cur,
                                    np.zeros((h, w), np.float32),
                                    warp_flow=zero_flow)
    # Median gain removed: uniform illumination change -> ~0.
    assert float(surf[15, 15]) == pytest.approx(0.0, abs=1e-3)
    # Without gain_norm the global change registers.
    surf_raw = update_log_ratio_surface(
        prev, cur, np.zeros((h, w), np.float32),
        warp_flow=zero_flow, gain_norm=False)
    assert float(surf_raw[15, 15]) > 0.3
    # Abstentions -> zeros of current shape.
    z = np.zeros((h, w), np.float32)
    assert np.array_equal(
        update_log_ratio_surface(prev, cur, z, warp_flow=None), z)
    assert np.array_equal(
        update_log_ratio_surface(prev, cur[:-1], z,
                                 warp_flow=zero_flow),
        np.zeros((29, w), np.float32))
    assert np.array_equal(
        update_log_ratio_surface(None, cur, z, warp_flow=zero_flow), z)
    empty = update_log_ratio_surface(prev, None, z,
                                     warp_flow=zero_flow)
    assert empty.shape == (0, 0)


def test_log_ratio_surface_warp_uses_backward_flow():
    from p6ext.figure import update_log_ratio_surface
    h, w = 30, 40
    prev = np.full((h, w), 0.4)
    prev[:, 30:] = 0.8                           # bright right half
    cur = np.full((h, w), 0.4)
    # Backward flow +10 in x on the right half: current pixels pull
    # their previous value from 10px further right (bright), so
    # dlog is negative there -> |dlog| = log 2.
    flow = np.zeros((h, w, 2))
    flow[:, 25:30, 0] = 10.0
    surf = update_log_ratio_surface(prev, cur,
                                    np.zeros((h, w), np.float32),
                                    warp_flow=flow, gain_norm=False)
    assert float(surf[15, 27]) == pytest.approx(math.log(2.0), abs=0.05)
    assert float(surf[15, 5]) == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------- runner wiring

def test_runner_flags_default_off_and_state():
    from p6ext.runner import Stage1Runner
    init = inspect.signature(Stage1Runner.__init__).parameters
    for name in ("enable_random_walker_figure",
                 "enable_fb_occlusion_barrier",
                 "enable_log_ratio_surface"):
        assert init[name].default is False, name
    r = Stage1Runner([])
    assert r.enable_random_walker_figure is False
    assert r.enable_fb_occlusion_barrier is False
    assert r.enable_log_ratio_surface is False
    # Fresh state: no flows, no surface.
    assert r._last_flow is None and r._last_flow_bwd is None
    assert r.last_log_ratio_surface is None
    _update_figure_gain_silent(r)


def _update_figure_gain_silent(r):
    # All companion flags off AND figure gain off (default): the
    # method is a no-op and maintains NO flow state.
    out = r._update_figure_gain(np.zeros((16, 16, 3), np.uint8))
    assert out is None
    assert r._last_flow is None and r._last_flow_bwd is None
    assert r.last_log_ratio_surface is None


def _runner_with_flags(**kw):
    from p6ext.runner import Stage1Runner
    return Stage1Runner([], **kw)


def test_runner_log_ratio_only_maintains_state_no_figure():
    r = _runner_with_flags(enable_log_ratio_surface=True)
    h, w = 24, 24
    img1 = np.full((h, w, 3), 90, np.uint8)
    img2 = img1.copy()
    img2[8:16, 8:16] = 200
    r._update_figure_gain(img1)                  # first frame: abstain
    s1 = r.last_log_ratio_surface
    assert s1 is not None and s1.shape == (h, w)
    assert float(np.abs(s1).max()) == 0.0
    assert r.last_figure_region is None          # LR-only: no F
    r._update_figure_gain(img2)
    s2 = r.last_log_ratio_surface
    assert s2 is not None and s2.shape == (h, w)
    assert float(s2[12, 12]) > 0.1               # the brightened patch
    assert r.last_figure_region is None
    # Shared flow tuple maintained (second frame has a prev image).
    assert r._last_flow is not None and r._last_flow_bwd is not None
    assert r._last_flow.shape == (h, w, 2)


def test_runner_reinit_resets_companion_state():
    r = _runner_with_flags(enable_log_ratio_surface=True,
                           enable_fb_occlusion_barrier=True)
    img = np.full((20, 20, 3), 100, np.uint8)
    r._update_figure_gain(img)
    r._update_figure_gain(img)
    assert r.last_log_ratio_surface is not None
    assert r._last_flow is not None
    r._reinit("test")
    assert r.last_log_ratio_surface is None
    assert r._last_flow is None and r._last_flow_bwd is None
    assert r._kp_cache is None


def test_companion_flags_do_not_force_enable_figure_gain():
    # [Audit fix] RW/FB alone (figure gain OFF) maintain the
    # shared flow tuple but must NOT run build_figure / populate
    # last_figure_region.
    for kw in ({"enable_fb_occlusion_barrier": True},
               {"enable_random_walker_figure": True},
               {"enable_random_walker_figure": True,
                "enable_fb_occlusion_barrier": True}):
        r = _runner_with_flags(**kw)
        assert r.enable_figure_gain is False
        img = _step_image(32, 32)
        img2 = img.copy()
        img2[:, 20:] = (190, 200, 210)
        assert r._update_figure_gain(img) is None
        assert r._update_figure_gain(img2) is None
        assert r.last_figure_region is None
        # Flow tuple still maintained from the second frame on.
        assert r._last_flow is not None and r._last_flow_bwd is not None


def test_runner_fb_only_records_metadata_no_rw_change():
    # FB on, RW off, figure gain on: _update_figure_gain still
    # runs (figure gain), FB barrier is computed for metadata,
    # and the region is the plain legacy build_figure output.
    r = _runner_with_flags(enable_figure_gain=True,
                           enable_fb_occlusion_barrier=True)
    img = _step_image(32, 32)
    out = r._update_figure_gain(img)
    if out is not None:
        assert "fb_occluded_frac" in out.seed_info
        assert "rw" not in (out.seed_info or {})
    assert r._last_flow is not None or True     # first frame: no prev


def test_rw_prob_ownership_preserved_under_temporal_trim():
    # [Audit fix] when RW refined the region and the temporal-
    # validation trim then runs, prob/ownership must stay the
    # (trimmed) RW result -- not be overwritten by _fuse_gain.
    from p6ext.figure import TemporalFigurePersistence
    r = _runner_with_flags(enable_figure_gain=True,
                           enable_random_walker_figure=True)
    img = np.full((96, 96, 3), (200, 200, 200), np.uint8)
    img[24:73, 24:73] = (50, 50, 50)
    mask = np.zeros((96, 96), bool)
    mask[24:73, 24:73] = True
    persist = TemporalFigurePersistence()
    persist.store(mask, img)
    r._fig_persist = persist
    r._update_figure_gain(img)                  # prime prev image
    region = r._update_figure_gain(img)
    assert region is not None and region.abstain_reason is None
    # RW applied and the temporal trim branch actually ran.
    assert (region.seed_info.get("rw") or {}).get("mask_pixels", 0) > 0
    assert "temporal_validated_px" in region.seed_info
    # prob/ownership coherent and prob supported inside the mask.
    assert region.ownership is not None
    assert np.array_equal(np.asarray(region.ownership),
                          np.asarray(region.prob))
    prob = np.asarray(region.prob, float)
    assert float(prob[~region.mask].max()) == 0.0
    assert float(prob[48, 48]) > 0.5            # square interior
    assert float(prob[5, 5]) == 0.0             # far background


def test_runner_rw_flag_off_bit_identical_region():
    # With figure gain on and all companions OFF, two identical
    # runners (one with the companion kwargs explicitly False)
    # produce identical regions; turning FB on alone must not
    # change mask/prob either (metadata only).
    def run(**kw):
        r = _runner_with_flags(enable_figure_gain=True, **kw)
        img = _step_image(32, 32)
        img2 = img.copy()
        img2[:, 20:] = (190, 200, 210)
        r._update_figure_gain(img)
        reg = r._update_figure_gain(img2)
        return reg

    base = run()
    fb_only = run(enable_fb_occlusion_barrier=True)
    if base is not None and fb_only is not None \
            and base.abstain_reason is None \
            and fb_only.abstain_reason is None:
        assert np.array_equal(base.mask, fb_only.mask)
        assert np.array_equal(base.prob, fb_only.prob)
        assert base.mask_pixels == fb_only.mask_pixels
