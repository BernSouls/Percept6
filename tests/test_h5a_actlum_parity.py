"""[H5a] act_lum physical floor parity (dense_field <-> consensus).

The Weber denominator floor _WEBER_EPS was calibrated 1e-3 -> 0.02 in
BOTH implementations (pooled-energy surround medians: white t15 0.027
vs cats 0.8-1.2, so 1e-3 never bound on real frames; at 0.02 the
+-2LSB-class synthetic step is suppressed in the dense map
(p95 0.157 < lum_thr 0.25) while +-4LSB steps still fire, and white
t15 consensus luminance_only drops ~1/3 with cat frames identical).
Mirroring tests/test_h1_actcol_parity.py: constants + denominator
formulas must match EXACTLY across all four normaliser modes, and
both implementations must show the same qualitative behaviour
(wall quiet, real steps fire) on identical inputs.
"""
import numpy as np

import fixed_features.local_difference as LD
import consensus.consensus as CC
from consensus.consensus import compute_boundary_layers

H, W = 160, 128


def _grey(v):
    return np.repeat(np.asarray(v, np.uint8)[..., None], 3, axis=2)


def _dense_denominator(surround, mode):
    """Replica of the web_den block in dense_field (lines ~394-402)."""
    surround = np.asarray(surround, float)
    med = float(np.median(surround))
    if mode == "global":
        return np.full_like(surround, max(med, LD._WEBER_EPS))
    if mode == "none":
        return np.ones_like(surround)
    if mode == "local_none":
        return np.maximum(surround, LD._WEBER_EPS)
    return np.maximum(surround,
                      max(LD._WEBER_EPS, LD.DENOM_FLOOR_FRAC * med))


def test_weber_eps_constants_match_and_calibrated():
    assert LD._WEBER_EPS == CC._WEBER_EPS == 0.02
    assert LD.DENOM_FLOOR_FRAC == CC.DENOM_FLOOR_FRAC


def test_denominator_parity_all_modes():
    rng = np.random.default_rng(3)
    for scale in (0.0, 1e-4, 0.03, 1.0):
        surround = rng.random((37, 53)) * scale
        for mode in ("local", "local_none", "global", "none"):
            d_dense = _dense_denominator(surround, mode)
            d_cons = CC._denominator(surround, mode)
            assert np.array_equal(d_dense, d_cons), (scale, mode)


def _both_maps(img):
    f = LD.dense_field(img)
    dense_lum2 = np.asarray(f.maps["activity_lum_2"], float)
    layers = compute_boundary_layers(
        img, flow=np.zeros(img.shape[:2] + (2,), np.float32))
    cons_lum = np.asarray(layers.luminance, float)
    return dense_lum2, cons_lum


def test_wall_ripple_quiet_in_both():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:H, 0:W]
    wall = 200 + 3 * np.sin(xx / W * np.pi) \
        + rng.choice([-1, 0, 1], size=(H, W)) \
        + rng.normal(0, 0.5, (H, W))
    img = _grey(np.clip(np.round(wall), 0, 255))
    dense_lum2, cons_lum = _both_maps(img)
    assert float((dense_lum2 > 0.25).mean()) < 0.01
    assert float((cons_lum > 0.25).mean()) < 0.01


def test_low_contrast_steps_still_fire_in_both():
    band = slice(W // 2 - 6, W // 2 + 7)
    for delta in (4, 8):
        g = np.full((H, W), 128, np.uint8)
        g[:, W // 2:] = 128 + delta
        dense_lum2, cons_lum = _both_maps(_grey(g))
        assert float(dense_lum2[:, band].max()) > 0.4, delta
        assert float(cons_lum[:, band].max()) > 0.4, delta


def test_two_lsb_step_suppressed_in_dense_map():
    # the calibration point of the 0.02 floor: a +-2LSB-class step no
    # longer reads as luminance content in the dense activity map.
    g = np.full((H, W), 128, np.uint8)
    g[:, W // 2:] = 130
    f = LD.dense_field(_grey(g))
    a2 = np.asarray(f.maps["activity_lum_2"], float)
    assert float(np.percentile(a2, 95)) < 0.25
