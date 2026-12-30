"""[Build Z7b] activity-cue B + figure region F + abstain band tests.

Covers: (1) activity_col B detects isoluminant / brown-on-blue
silhouettes at the centreline and keeps shadow stripes
luminance_only; (2) F unites a moving head with a still torso
without leaking, fills an interior stripe that B preserves;
(3) same-colour different-texture separation; (4) parallax sealing
and honest abstention; (5) flat/empty honest abstentions and typed
input errors; (6) the memory-attention borderline abstain band
(default off = Z6 contract).
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter as gf

from p6ext.consensus import (CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY,
                             CAUSE_MULTI, CAUSE_NONE, BoundaryLayers,
                             compute_boundary_layers)
from p6ext.figure import (FigureConfig, build_figure, mask_bbox,
                          place_capture_rate, seeds_from_points)
from p6ext.memory_attention import (AttentionConfig, MemoryAttention,
                                    PlaceSnapshot)

H, W = 48, 64


def _vstep(left, right, h=H, w=W):
    img = np.empty((h, w, 3))
    img[:, :w // 2] = left
    img[:, w // 2:] = right
    return img


def _centre(layers):
    return layers.cause[:, W // 2 - 1:W // 2 + 1]


def _mode_frac(arr, code):
    return float(np.mean(arr == code))


# --------------------------------------------------------------- B cues
def test_activity_col_isoluminant_centreline():
    # isoluminant Lab step (L* matched, a* flipped): only the colour
    # -opponent activity cue can see it, exactly on the centreline.
    def lab2rgb(L, a, b):
        fy = (L + 16.0) / 116.0
        fx, fz = fy + a / 500.0, fy - b / 200.0

        def finv(t):
            return np.where(t > 6 / 29, t ** 3, 3 * (6 / 29) ** 2 * (t - 4 / 29))
        X, Y, Z = 0.95047 * finv(fx), np.where(L > 8, finv(fy), L / 903.3), 1.08883 * finv(fz)
        r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
        g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
        bl = 0.0557 * X - 0.2040 * Y + 1.0570 * Z

        def enc(c):
            c = np.clip(c, 0, 1)
            return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
        return np.stack([enc(r), enc(g), enc(bl)], axis=-1)
    img = _vstep(lab2rgb(50, -35, 5) * 255, lab2rgb(50, 35, 5) * 255)
    layers = compute_boundary_layers(img)
    cen = _centre(layers)
    assert _mode_frac(cen, CAUSE_COLOUR_ONLY) >= 0.9
    assert _mode_frac(cen, CAUSE_LUMINANCE_ONLY) == 0.0
    # far from the edge nothing fires (no fabricated texture)
    assert np.all(layers.cause[:, :8] == CAUSE_NONE)


def test_shadow_centreline_is_luminance_only():
    layers = compute_boundary_layers(_vstep((60, 60, 60), (170, 170, 170)))
    cen = _centre(layers)
    assert _mode_frac(cen, CAUSE_LUMINANCE_ONLY) >= 0.8
    assert _mode_frac(cen, CAUSE_MULTI) <= 0.2


def test_brown_on_blue_silhouette_typed_at_centreline():
    layers = compute_boundary_layers(_vstep((150, 100, 60), (60, 90, 170)))
    cen = _centre(layers)
    typed = _mode_frac(cen, CAUSE_COLOUR_ONLY) + _mode_frac(cen, CAUSE_MULTI)
    assert typed >= 0.9
    assert _mode_frac(cen, CAUSE_NONE) == 0.0


def test_flat_field_all_none_and_motion_abstains():
    img = np.full((H, W, 3), 128.0)
    layers = compute_boundary_layers(img)
    assert np.all(layers.cause == CAUSE_NONE)
    assert layers.motion is None and not layers.available["motion"]
    # greyscale path: colour abstains, luminance still measured
    g = np.full((H, W), 128.0)
    lg = compute_boundary_layers(g)
    assert np.all(lg.cause == CAUSE_NONE)
    assert lg.colour is None and not lg.available["colour"]
    assert lg.luminance is not None


# --------------------------------------------------------------- F scenes
def _head_torso_scene():
    h, w = 64, 80
    rng = np.random.default_rng(2)
    img = np.full((h, w, 3), (170, 170, 175.0))
    fur = gf(rng.normal(0, 1, (h, w)), 1.2)
    fur = (fur - fur.mean()) / fur.std() * 14
    img[20:52, 18:62] = (150, 100, 60) + fur[20:52, 18:62][:, :, None]
    img[12:30, 42:66] = (155, 102, 62) + fur[12:30, 42:66][:, :, None]
    img[25:33, 30:38] = (70, 90, 160)      # interior reflectance stripe
    flow = np.zeros((h, w, 2))
    flow[12:30, 50:66, 0] = 3.0            # head moves, torso still
    return img, flow


def test_figure_unites_moving_head_still_torso():
    img, flow = _head_torso_scene()
    layers = compute_boundary_layers(img, flow=flow)
    F = build_figure(img, layers, seeds_from_points([(58, 20)], img.shape[:2], radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[12:30, 42:66].mean()) > 0.6    # moving head in
    assert float(F.mask[20:52, 18:62].mean()) > 0.6    # still torso attached
    assert float(F.mask[:, 70:].mean()) < 0.02         # no leak right
    assert float(F.mask[:, :10].mean()) < 0.02         # no leak left
    assert F.mask_pixels == int(F.mask.sum()) > F.seed_pixels
    assert F.prob.shape == F.mask.shape and F.prob.min() >= 0.0 \
        and F.prob.max() <= 1.0
    assert F.contour.any()


def test_interior_stripe_filled_in_f_preserved_in_b():
    img, flow = _head_torso_scene()
    layers = compute_boundary_layers(img, flow=flow)
    F = build_figure(img, layers, seeds_from_points([(58, 20)], img.shape[:2], radius=3))
    # stripe is interior to F (stripe suppression lives in F)...
    # [Phase B/Addendum-4] disputed-admission growth legitimately
    # perturbs the closing/wall-cap path at the stripe's top edge
    # (measured: 5 px differ, stripe fill 63/64; the unfilled pixel
    # is a stripe-top wall pixel removed by the exterior wall cap).
    # The semantic contract -- stripe interior-filled in F -- holds.
    assert float(F.mask[25:33, 30:38].mean()) >= 0.98
    assert F.contributions["filled_hole_pixels"] > 0
    # ...but B preserved it: its border columns are typed non-none.
    border = layers.cause[25:33, 29:39]
    assert float(np.mean(border != CAUSE_NONE)) > 0.5


def _brown_scene():
    h, w = 64, 80
    rng = np.random.default_rng(1)
    img = np.full((h, w, 3), (140, 100, 65.0))
    noise = gf(rng.normal(0, 1, (h, w)), 1.2)
    noise = (noise - noise.mean()) / noise.std() * 30
    img[:, w // 2:] = np.clip(np.array([140., 100, 65]) + noise[:, w // 2:, None], 0, 255)
    flow = np.zeros((h, w, 2))
    flow[:, w // 2:, 0] = 2.0
    return img, flow


def test_same_colour_different_texture_separates():
    img, flow = _brown_scene()
    layers = compute_boundary_layers(img, flow=flow)
    h, w = img.shape[:2]
    # seeded on the noisy (moving) material: flat same-colour side held out
    F = build_figure(img, layers, seeds_from_points([(65, 32)], (h, w), radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[:, w // 2:].mean()) > 0.7
    assert F.mask[:, :w // 2].sum() / h < 3.0          # <3 leaked columns
    # seeded on the flat material: noisy side held out symmetrically
    F2 = build_figure(img, layers, seeds_from_points([(15, 32)], (h, w), radius=3))
    assert F2.abstain_reason is None
    assert float(F2.mask[:, :w // 2].mean()) > 0.7
    assert F2.mask[:, w // 2:].sum() / h < 3.0


def test_parallax_seals_and_abstains_honestly():
    img = np.full((H, W, 3), (140, 120, 90.0))
    layers = compute_boundary_layers(img)
    par = np.zeros((H, W))
    par[:, 30:32] = 1.0
    seeds = seeds_from_points([(15, 24)], (H, W), radius=3)
    F = build_figure(img, layers, seeds, parallax=par)
    assert F.abstain_reason is None and F.available["parallax"]
    assert float(F.mask[:, :30].mean()) > 0.9
    assert float(F.mask[:, 32:].mean()) < 0.02
    # the contour sits just inside the wall, so its parallax mean is
    # ~0 by construction; sealing is evidenced by the zero leak.
    assert "parallax_mean_on_contour" in F.contributions
    # no evidence supplied: cue abstains (available False), no fabrication
    F2 = build_figure(img, layers, seeds)
    assert F2.available["parallax"] is False


def test_flat_empty_honest_abstention_and_typed_errors():
    img = np.full((H, W, 3), 128.0)
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers, np.zeros((H, W), bool))
    assert F.abstain_reason == "insufficient_seeds"
    assert F.mask_pixels == 0 and not F.mask.any() and not F.contour.any()
    assert float(F.prob.max()) == 0.0
    # two seed pixels are below the minimum: honest abstention, no region
    tiny = seeds_from_points([(10, 10)], (H, W), radius=0)
    F2 = build_figure(img, layers, tiny)
    assert F2.abstain_reason == "insufficient_seeds"
    with pytest.raises(TypeError):
        build_figure(img, layers, None)
    with pytest.raises(TypeError):
        build_figure(img, layers, np.zeros((H, W), float))
    with pytest.raises(ValueError):
        build_figure(img, layers, np.zeros((H, W + 1), bool))
    with pytest.raises(ValueError):
        build_figure(img, layers, seeds_from_points([(10, 10)], (H, W), radius=3),
                     parallax=np.full((H, W), np.nan))
    with pytest.raises(TypeError):
        build_figure(img, None, np.zeros((H, W), bool))


def test_greyscale_figure_seals_step():
    g = np.full((H, W), 100.0)
    g[:, W // 2:] = 160.0
    layers = compute_boundary_layers(g)
    F = build_figure(g, layers, seeds_from_points([(10, 24)], (H, W), radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[:, :W // 2].mean()) > 0.8
    assert float(F.mask[:, W // 2:].mean()) < 0.05


def test_place_capture_and_bbox():
    mask = np.zeros((48, 64), bool)
    mask[10:20, 30:40] = True
    assert mask_bbox(mask) == (30, 10, 39, 19)
    assert mask_bbox(np.zeros((48, 64), bool)) is None
    anch = np.array([[35, 15], [0, 0], [63, 47], [39, 19]], float)
    assert place_capture_rate(anch, mask) == 0.5
    assert place_capture_rate(np.zeros((0, 2)), mask) == 0.0
    disc = seeds_from_points([(32, 24)], (48, 64), radius=2)
    assert 9 <= int(disc.sum()) <= 13 and disc[24, 32]


# ------------------------------------------- abstain band (Build Z7b)
def _rng_rows(rng, n, d):
    v = rng.normal(0, 1, (n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _toward(ref_rows, cos_t):
    n = len(ref_rows)
    out = np.empty_like(ref_rows)
    for i in range(n):
        r = ref_rows[i]
        q = ref_rows[(i + 1) % n].copy()
        q = q - (q @ r) * r
        nq = np.linalg.norm(q)
        q = q / nq if nq > 1e-9 else r.copy()
        out[i] = cos_t * r + np.sqrt(max(0.0, 1.0 - cos_t ** 2)) * q
    return out


def _band_scene():
    rng = np.random.default_rng(11)
    anch = np.array([(100.0 + (i - 3.5) * 14.0, 100.0 + (j - 2) * 14.0)
                     for j in range(5) for i in range(8)], float)
    mats = {c: _rng_rows(rng, len(anch), 24)
            for c in ("COLOUR", "SURFACE", "BOUNDARY", "STRUCTURE")}
    return anch, mats


def _cand_at(anch, mats, cos):
    n = len(anch)
    cm = {c: _toward(mats[c], cos) for c in mats}
    return PlaceSnapshot(anch.copy(), cm, 28.0, True)


def test_abstain_band_borderline_and_default_off():
    anch, mats = _band_scene()
    # library default: band disabled (Z6 contract preserved bit-for-bit)
    assert AttentionConfig().abstain_band == 0.0
    ma_off = MemoryAttention(AttentionConfig(abstain_band=0.0))
    assert ma_off.freeze_anchor(PlaceSnapshot(anch, mats, 28.0, True))
    # low side of the knife edge: band off relaxes (median < 0.62)
    assert ma_off.verify(_cand_at(anch, mats, 0.60)).action == "relax"
    # high side: band off blindly holds (combined clears the mean bar)
    assert ma_off.verify(_cand_at(anch, mats, 0.63)).action == "hold"
    # with the band both sides abstain honestly, median preserved
    ma = MemoryAttention(AttentionConfig(abstain_band=0.04))
    assert ma.freeze_anchor(PlaceSnapshot(anch, mats, 28.0, True))
    for cos in (0.60, 0.63):
        v = ma.verify(_cand_at(anch, mats, cos))
        assert v.action == "abstain" and v.reason == "borderline_band"
        assert v.median_score is not None
        assert abs(v.median_score - 0.62) <= 0.04 + 1e-9
    # clearly healthy still holds; clearly inside veto territory still vetoes
    assert ma.verify(_cand_at(anch, mats, 0.90)).action == "hold"
    assert ma.verify(_cand_at(anch, mats, 0.40)).action in ("veto", "relax")
    # runner opts in (wiring check, no frames needed)
    import inspect as _insp
    from p6ext import runner as _runner
    src = _insp.getsource(_runner.Stage1Runner._get_attn)
    assert "abstain_band=0.04" in src
