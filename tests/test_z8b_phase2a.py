"""[Build Z8b Phase 2A] L4/L5a/L5b/L5c/L6a/L8/L2b witness tests.

Every threshold here was locked by measurement probes first (see
docs/verification/xray_z8b/findings.md): cast-shadow |du| 0.008-0.018
vs material change 0.205; spectrum median L1 separation 1.23 at
matched lstd; L2b boundary-band grad-norm p50 0.094 vs far-field
p99 0.26; interior_field_for flooded (frac_at_1 0.77-0.81) so L8
uses the runner enclosure instead.
"""
import inspect

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
cv2.setNumThreads(1)

from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

from p6ext.consensus import (CAUSE_TEXTURE_ONLY, compute_boundary_layers)
from p6ext.figure import (FigureConfig, _enclosure_map, build_figure)
from p6ext.runner import build_tracked_map
from matching.m70 import placemap as _pm


def _lab_rgb(rgb):
    from p6ext.figure import _rgb_to_lab
    L, A, B = _rgb_to_lab(rgb)
    return np.stack([L, A, B], axis=-1)


def _lin2srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c,
                    1.055 * np.power(c, 1 / 2.4) - 0.055)


def _srgb2lin(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92,
                    ((c + 0.055) / 1.055) ** 2.4)


def _seeds(cx, cy, r=4, shape=(96, 96)):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.hypot(xx - cx, yy - cy) <= r


def _cov(mask, region):
    return float(mask[region].mean()) if region.any() else 0.0


# ---------------------------------------------------------------- L4

def _cast_shadow_img(scale=0.30):
    h, w = 96, 96
    base = _srgb2lin(np.array([165.0, 110.0, 70.0]))
    lin = np.tile(base, (h, w, 1)).copy()
    lin[:, 48:] *= scale
    rng = np.random.default_rng(4)
    lin *= (1.0 + rng.normal(0, 0.02, (h, w, 1)))
    return (np.clip(_lin2srgb(lin), 0, 1) * 255).astype(np.uint8)


def test_l4_cast_shadow_allowance_crosses_when_lstd_ablated():
    # The shadow-step allowance itself is proven by ablation: with
    # the lstd pair opened (texture_gate=99) the allowance crosses
    # the sharp cast-shadow step; without it growth seals at the
    # edge.  [Build Z9.5 F9] the old documented residue (default
    # gate stalling ~4px before the edge because the bilateral
    # lstd window straddles the step) is now FIXED properly --
    # lstd pair neutralised for _shadow_step candidates, shadow-
    # excluded reference samples, pooled shadow witness -- so the
    # DEFAULT gate crosses too (asserted below); the dilated-band
    # abstention from the Step 1 unwind stays rolled back.
    img = _cast_shadow_img(0.30)
    lay = compute_boundary_layers(img)
    seeds = _seeds(24, 48)
    right = np.zeros((96, 96), bool)
    right[:, 60:90] = True
    reg = build_figure(img, lay, seeds,
                       cfg=FigureConfig(texture_gate=99.0))
    assert reg.abstain_reason is None
    assert _cov(reg.mask, right) > 0.65
    reg_off = build_figure(img, lay, seeds,
                           cfg=FigureConfig(texture_gate=99.0,
                                            shadow_step_shadow_min=2.0))
    assert _cov(reg_off.mask, right) < 0.35
    reg_def = build_figure(img, lay, seeds, cfg=FigureConfig())
    assert _cov(reg_def.mask, right) > 0.65  # [Z9.5 F9] was <0.35


def test_l4_neutral_and_material_steps_stay_sealed():
    # neutral black/white step: no chroma witness may fire
    img = np.zeros((96, 96, 3), np.uint8)
    img[:, :48] = 40
    img[:, 48:] = 210
    lay = compute_boundary_layers(img)
    right = np.zeros((96, 96), bool)
    right[:, 56:90] = True
    reg = build_figure(img, lay, _seeds(24, 48), cfg=FigureConfig())
    assert _cov(reg.mask, right) < 0.05
    # muted brown -> grey material step (dC large, |du| ~0.2)
    img2 = np.zeros((96, 96, 3), np.uint8)
    img2[:, :48] = (150, 105, 70)
    img2[:, 48:] = (70, 70, 70)
    lay2 = compute_boundary_layers(img2)
    reg2 = build_figure(img2, lay2, _seeds(24, 48), cfg=FigureConfig())
    assert _cov(reg2.mask, right) < 0.05


def test_l4_smooth_ramp_walks_with_widened_drift():
    h, w = 96, 96
    base = _srgb2lin(np.array([215.0, 175.0, 135.0]))
    rng = np.random.default_rng(6)
    # log-spaced scalar keeps adjacent steps small (~1-3 L*) while the
    # total L* span (~47) exceeds BOTH the legacy shade_l_gate (35)
    # and the legacy global gate (2*colour_gate = 44), so only the
    # L4 widening can walk it; dC_seed stays < colour_gate (strict).
    scalar = np.exp(np.linspace(np.log(0.03), 0.0, w))[None, :] \
        * np.ones((h, 1))
    lin = base[None, None, :] * scalar[..., None] \
        * (1.0 + rng.normal(0, 0.03, (h, w, 1)))
    img = (np.clip(_lin2srgb(lin), 0, 1) * 255).astype(np.uint8)
    lay = compute_boundary_layers(img)
    seeds = _seeds(84, 48)
    dark = np.zeros((h, w), bool)
    dark[:, 2:10] = True        # L* here is >38 below the seed median
    reg = build_figure(img, lay, seeds, cfg=FigureConfig())
    assert reg.abstain_reason is None
    assert _cov(reg.mask, dark) > 0.55
    # witness disabled -> legacy cumulative bound stalls the walk
    reg_off = build_figure(img, lay, seeds,
                           cfg=FigureConfig(shade_dir_cmin=1e9))
    assert _cov(reg_off.mask, dark) < 0.35


# ---------------------------------------------------------------- L5a

def _lstd9(Lf):
    from scipy.ndimage import uniform_filter
    m = uniform_filter(Lf, 9, mode="nearest")
    return np.sqrt(np.maximum(
        uniform_filter(Lf * Lf, 9, mode="nearest") - m * m, 0.0))


def test_l5a_spectrum_optin_separates_matched_lstd_textures():
    # PARKED by default (Step 1 unwind): cfg.spectrum_gate=None
    # disables the gate (measured: parked leaks across the seam).
    # Opted in at tau=0.6 the clean simple form (windowed signature
    # vs eroded-interior median) seals the matched-lstd seam while
    # recalling the seeded side -- the separation the gate exists
    # for, without any abstention heuristics.
    rng = np.random.default_rng(7)
    h = w = 96
    base = np.array([150.0, 118.0, 92.0])
    fine = rng.normal(0, 6, (h, w))
    cn = gaussian_filter(rng.normal(0, 1, (h, w)), 3.0, mode="nearest")
    coarse = cn / cn.std() * 6
    Lf = 50 + fine
    target = float(np.median(_lstd9(Lf)))
    coarse *= target / max(float(np.median(_lstd9(50 + coarse))), 1e-9)
    tex = np.where(np.arange(w)[None, :] < 48, fine, coarse)
    img = np.clip(base[None, None, :] + tex[..., None], 0, 255)
    img = img.astype(np.uint8)
    lay = compute_boundary_layers(img)
    right = np.zeros((h, w), bool)
    right[:, 60:92] = True
    assert FigureConfig().spectrum_gate is None     # parked default
    reg = build_figure(img, lay, _seeds(24, 48),
                       cfg=FigureConfig(spectrum_gate=0.6))
    assert reg.abstain_reason is None
    assert _cov(reg.mask, right) < 0.35
    reg_parked = build_figure(img, lay, _seeds(24, 48),
                              cfg=FigureConfig())
    assert _cov(reg_parked.mask, right) > 0.55      # parked = no gate


def test_l5a_ramp_and_step_own_side_not_vetoed():
    # smooth ramp keeps a stable signature (measured L1 drift 0.013)
    h, w = 96, 96
    rng = np.random.default_rng(11)
    ramp = np.tile(np.linspace(30, 75, w), (h, 1)) \
        + rng.normal(0, 1.0, (h, w))
    base = np.array([150.0, 118.0, 92.0])
    img = np.clip(base[None, None, :] + (ramp - 52.5)[..., None], 0, 255)
    img = img.astype(np.uint8)
    lay = compute_boundary_layers(img)
    mid = np.zeros((h, w), bool)
    mid[:, 40:60] = True
    reg = build_figure(img, lay, _seeds(12, 48),
                       cfg=FigureConfig(spectrum_gate=0.6))
    assert reg.abstain_reason is None
    assert _cov(reg.mask, mid) > 0.6


# ---------------------------------------------------------------- L5b

def test_raw_specialist_maps_unmodified_by_build_figure():
    # Standing rule ("independent specialists, shared address, zero
    # early fusion"): build_figure reads layers but must NEVER
    # mutate another specialist's raw map.  (L5b's guarded
    # TEXTURE_ONLY wall participation was reverted in the Step 1
    # unwind -- deferred pending real-frame IoU; the wall code path
    # is gone, this test pins the no-mutation contract.)
    rng = np.random.default_rng(13)
    h = w = 96
    base = np.array([150.0, 118.0, 92.0])
    fine = rng.normal(0, 5, (h, w))
    tex = np.where(np.arange(w)[None, :] < 48, fine, 0.0)
    img = np.clip(base[None, None, :] + tex[..., None], 0, 255)
    img = img.astype(np.uint8)
    lay = compute_boundary_layers(img)
    before = {k: np.array(getattr(lay, k)) for k in
              ("cause", "texture", "shadow", "luminance", "strength")
              if getattr(lay, k) is not None}
    reg = build_figure(img, lay, _seeds(24, 48), cfg=FigureConfig())
    assert reg.abstain_reason is None
    for k, v in before.items():
        assert np.array_equal(np.asarray(getattr(lay, k)), v), k


# ---------------------------------------------------------------- L5c

def test_l5c_periodicity_benchmarks_documented_not_wired():
    # Measured with perception.rich._regularity_periodicity on
    # (lab_l - gaussian3) 24x24 windows: cardinal 0.989, diagonal
    # plane-wave 0.933 (axis projections of a plane wave are
    # periodic -- no cardinal-only blind spot for plane waves),
    # isotropic fur 0.0, white noise 0.0, jittered tabby 0.99.
    # Tabby reading periodic + ~3ms/window runtime means wiring it
    # into _probe_strong fails the clean-separation/recall/runtime
    # conditions, so L5c ships as this benchmark (documented), not
    # as a growth gate.
    from perception.rich import _regularity_periodicity
    rng = np.random.default_rng(17)
    yy, xx = np.mgrid[0:24, 0:24]

    def val(field):
        hp = field - gaussian_filter(field, 3.0, mode="nearest")
        return float(_regularity_periodicity(hp[None, None]))

    assert val(50 + 10 * np.sin(2 * np.pi * xx / 6)) > 0.9
    assert val(50 + 10 * np.sin(2 * np.pi * (xx + yy) / 8.5)) > 0.8
    assert val(50 + gaussian_filter(rng.normal(0, 1, (24, 24)), 1.0,
                                    mode="nearest") * 8) < 0.1
    assert val(50 + rng.normal(0, 5, (24, 24))) < 0.1
    assert val(50 + 10 * np.sin(
        2 * np.pi * (yy + 2.0 * np.sin(xx / 7.0)) / 9.0)) > 0.9


# ---------------------------------------------------------------- L6a

def test_l6a_ridge_flag_augments_without_flooding():
    rng = np.random.default_rng(3)
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - 48, yy - 48)
    stripes = 128 + 6 * np.sin(2 * np.pi * xx / 5.0)
    img = np.where((r >= 18) & (r <= 30), stripes, 128.0)
    rgb = np.stack([np.clip(img, 0, 255).astype(np.uint8)] * 3, axis=-1)
    lay = compute_boundary_layers(rgb)
    tex_before = np.array(lay.texture, float)
    enc_raw, _ = _enclosure_map(rgb, True, lay, texture_ridge=False)
    enc_ridge, _ = _enclosure_map(rgb, True, lay, texture_ridge=True)
    inside = r < 15
    assert enc_ridge[inside].mean() >= enc_raw[inside].mean()
    assert enc_raw[inside].mean() > 0.8          # isoluminant ring closes
    # clutter bounded with the ridge on
    noise = np.clip(128 + rng.normal(0, 18, (h, w)), 0, 255)
    rgb_n = np.stack([noise.astype(np.uint8)] * 3, axis=-1)
    lay_n = compute_boundary_layers(rgb_n)
    enc_n, _ = _enclosure_map(rgb_n, True, lay_n, texture_ridge=True)
    assert float(np.percentile(enc_n, 95)) < 0.25
    # tabby-everywhere: bounded rise, no flooding (raw ~0, ridge <0.15)
    tab = 128 + 10 * np.sin(2 * np.pi * (yy + 2 * np.sin(xx / 7.0)) / 9.0)
    rgb_t = np.stack([np.clip(tab, 0, 255).astype(np.uint8)] * 3, axis=-1)
    lay_t = compute_boundary_layers(rgb_t)
    enc_t, _ = _enclosure_map(rgb_t, True, lay_t, texture_ridge=True)
    assert float(enc_t.mean()) < 0.15
    assert np.array_equal(np.asarray(lay.texture, float), tex_before)


# ---------------------------------------------------------------- L8

def test_l8_stays_unwired_after_flood_measurement():
    # interior_field_for measured FLOODED (frac_at_1 0.77-0.81,
    # mean ~0.89 on cat1/cat5/white at INTERIOR_TEXTURE_BARRIER=True)
    # so L8 stays gated/unwired: no enc_map plumbing exists in the
    # PlaceMap builders and figure_weight keeps its legacy
    # uniform-border behaviour bit-identical.
    assert "enc_map" not in inspect.signature(_pm.build_place_map).parameters
    assert "enc_map" not in inspect.signature(build_tracked_map).parameters
    fig = np.zeros((48, 48))
    assert _pm._place_figure_weight(fig, True, 24, 24, 4.0) == pytest.approx(0.0)
    assert _pm._place_figure_weight(np.ones((48, 48)), True, 24, 24, 4.0) == pytest.approx(1.0)


# ---------------------------------------------------------------- L2b

def _structured(seed, blur, amp, shape=(96, 96), base=140.0):
    r2 = np.random.default_rng(seed)
    n = gaussian_filter(r2.normal(0, 1, shape), blur, mode="nearest")
    return np.clip(base + n / n.std() * amp, 0, 255)


def _gmr(f_prev, f_cur, t_e=(2.0, 0.0)):
    """Runner L2b formula: ego-compensated backward-flow residual."""
    g = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    fb = cv2.calcOpticalFlowFarneback(g(f_cur), g(f_prev), None,
                                      0.5, 3, 15, 3, 5, 1.2, 0).astype(float)
    h, w = f_cur.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    xc = np.stack([xx, yy], axis=-1).astype(float)
    pred = xc - np.asarray(t_e, float)          # s=1, R=I
    v = fb - pred
    vx = gaussian_filter(v[..., 0], 1.0, mode="nearest")
    vy = gaussian_filter(v[..., 1], 1.0, mode="nearest")
    gy1, gx1 = np.gradient(vx)
    gy2, gx2 = np.gradient(vy)
    return np.clip(np.hypot(np.hypot(gx1, gy1), np.hypot(gx2, gy2)), 0, 1)


def test_l2b_moving_disk_sealed_same_appearance():
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    bg = _structured(5, 2.0, 25)
    # disk shows the SAME bg texture displaced: appearance gates all
    # pass across the boundary; only the motion residual separates.
    f0 = np.stack([bg] * 3, axis=-1).astype(np.uint8)
    shifted = np.roll(bg, (1, 5), axis=(0, 1))
    disk0 = np.hypot(xx - 38, yy - 48) <= 13
    f1arr = bg.copy()
    f1arr[disk0] = shifted[disk0]
    f1 = np.roll(np.stack([f1arr] * 3, axis=-1).astype(np.uint8),
                 2, axis=1)                     # camera pan +2x
    disk1 = np.roll(disk0, 2, axis=1)
    lay = compute_boundary_layers(f1)
    par = _gmr(f0, f1)
    eroded = binary_erosion(disk1, iterations=2)
    corr = np.zeros((h, w), bool)
    cfg = FigureConfig(parallax_hard=0.10)
    outside = ~binary_dilation(disk1, iterations=2)
    outside[:, :4] = False
    reg = build_figure(f1, lay, _seeds(40, 48, shape=(h, w)), cfg=cfg,
                       parallax=par, parallax_eroded_mask=eroded,
                       parallax_corroborated=corr)
    assert reg.abstain_reason is None
    assert _cov(reg.mask, outside) < 0.25
    reg_off = build_figure(f1, lay, _seeds(40, 48, shape=(h, w)), cfg=cfg)
    assert _cov(reg_off.mask, outside) > 0.5


def test_l2b_moving_tail_same_fur_not_sliced():
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    bg = _structured(21, 2.0, 25)
    body = np.hypot(xx - 35, yy - 48) <= 14
    tail = (xx >= 47) & (xx <= 78) & (yy >= 43) & (yy <= 53)
    subject = body | tail
    f1arr = bg.copy()
    # tail pattern displaced +3x relative to body (same fur material)
    tail_tex = np.roll(bg, 3, axis=1)
    f1arr[tail] = tail_tex[tail]
    f1 = np.roll(np.stack([f1arr] * 3, axis=-1).astype(np.uint8),
                 2, axis=1)
    subject1 = np.roll(subject, 2, axis=1)
    tail1 = np.roll(tail, 2, axis=1)
    f0 = np.stack([bg] * 3, axis=-1).astype(np.uint8)
    lay = compute_boundary_layers(f1)
    par = _gmr(f0, f1)
    eroded = binary_erosion(subject1, iterations=2)
    corr = np.zeros((h, w), bool)
    cfg = FigureConfig(parallax_hard=0.10)
    reg = build_figure(f1, lay, _seeds(37, 48, shape=(h, w)), cfg=cfg,
                       parallax=par, parallax_eroded_mask=eroded,
                       parallax_corroborated=corr)
    assert reg.abstain_reason is None
    # tail core (inside the eroded warped mask) must not be sliced
    # off by the internal motion ridge of the moving tail.
    tail_core = binary_erosion(tail1, iterations=2)
    assert _cov(reg.mask, tail_core) > 0.6
