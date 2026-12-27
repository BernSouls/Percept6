"""[Build Z7c] reconciliation tests.

Covers: (1) act_col-backed B on brown-on-blue + isoluminant edges;
(2) the two-part physical shadow test (pure cast shadow passes both
parts; hue/material change fails part 1; textured dark material fails
part 2; specular fails); (3) dense HxW interior_field enclosure fed
with the act_col barrier (not a collapsed scalar); (4) aggregate
consistency keeping moving-head/still-torso united with interior
stripes suppressed in F but preserved in B; (5) ownership fusion +
motion-parallax depth order: near != figure (a nearer distractor is
not auto-selected; unobservable ego abstains); (6) abstain-band
borderline behaviour; (7) non-cat object + empty-scene abstention.
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter as gf

from perception.interior_field import interior_field
from p6ext.consensus import (CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY,
                             CAUSE_MULTI, CAUSE_NONE,
                             compute_boundary_layers)
from p6ext.figure import build_figure, seeds_from_points
from p6ext.memory_attention import (AttentionConfig, MemoryAttention,
                                    PlaceSnapshot)

H, W = 48, 64


def _vstep(left, right, h=H, w=W):
    img = np.empty((h, w, 3))
    img[:, :w // 2] = left
    img[:, w // 2:] = right
    return img


def _cen_shadow(img):
    bl = compute_boundary_layers(img)
    return bl, bl.shadow[:, W // 2 - 2:W // 2 + 2]


# ------------------------------------------------- (1) act_col-backed B
def test_act_col_brown_on_blue_and_isoluminant():
    # brown-on-blue: centreline typed colour/multi, never none
    bl = compute_boundary_layers(_vstep((150, 100, 60), (60, 90, 170)))
    cen = bl.cause[:, W // 2 - 1:W // 2 + 1]
    typed = float(np.mean((cen == CAUSE_COLOUR_ONLY) | (cen == CAUSE_MULTI)))
    assert typed >= 0.9
    # isoluminant-ish opposing hues: colour GROUP fires (boundary
    # types colour_only or multi, never luminance_only/none)
    bl2 = compute_boundary_layers(_vstep((200, 80, 60), (60, 90, 200)))
    cen2 = bl2.cause[:, W // 2 - 1:W // 2 + 1]
    fired = float(np.mean((cen2 == CAUSE_COLOUR_ONLY) | (cen2 == CAUSE_MULTI)))
    assert fired >= 0.9
    assert float(np.mean(cen2 == CAUSE_LUMINANCE_ONLY)) == 0.0
    assert bl2.colour is not None and float(bl2.colour.max()) > 0.25


# ------------------------------------------------- (2) two-part shadow test
def test_shadow_pure_cast_shadow_passes_both_parts():
    # [Build Z7f audit contract change] an achromatic step carries
    # ZERO chromaticity evidence for cast shadow (part 1 = 0), so
    # even a perfectly uniform achromatic attenuation scores low:
    # grey-world shadow edges stay unmarked rather than borrowing
    # confidence from a vacuous part 1.  (Pre-Z7f this asserted
    # > 0.8 via the vacuous pass; the audit retired that reading.)
    _, s = _cen_shadow(_vstep((60, 60, 60), (170, 170, 170)))
    assert float(np.median(s)) < 0.25
    # chromatic cast shadow (same surface, x2 in gamma values ~
    # uniform multiplicative attenuation in linear light): both parts
    _, s2 = _cen_shadow(_vstep((90, 60, 40), (180, 120, 80)))
    assert float(np.median(s2)) > 0.6
    # raw measurements untouched: cause stays luminance_only, and the
    # shadow map is exposed + available, never a deletion
    bl, _ = _cen_shadow(_vstep((60, 60, 60), (170, 170, 170)))
    assert bl.shadow is not None and bl.available["shadow"] is True
    assert float(np.mean(bl.cause[:, W // 2 - 1:W // 2 + 1]
                         == CAUSE_LUMINANCE_ONLY)) >= 0.8


def test_shadow_hue_change_fails_part1():
    # material/hue change with a strong luminance step: chromaticity
    # is NOT preserved -> shadow likelihood ~0 despite the luminance edge
    _, s = _cen_shadow(_vstep((150, 100, 60), (60, 90, 170)))
    assert float(np.median(s)) < 0.2


def test_shadow_textured_dark_material_fails_part2():
    rng = np.random.default_rng(0)
    img = np.full((H, W, 3), (170, 170, 170.0))
    noise = gf(rng.normal(0, 1, (H, W)), 0.8)
    noise = (noise - noise.mean()) / noise.std() * 26
    img[:, W // 2:] = np.clip(85 + noise[:, W // 2:, None], 0, 255)
    _, s = _cen_shadow(img)
    # attenuation along the edge is non-uniform -> part 2 rejects
    assert float(np.median(s)) < 0.45


def test_shadow_specular_highlight_and_flat():
    img = np.full((H, W, 3), (90, 80, 70.0))
    img[20:28, 28:36] = (240, 240, 235)     # localised bright glint
    bl = compute_boundary_layers(img)
    ring = np.zeros((H, W), bool)
    ring[19:29, 27:37] = True
    ring[20:28, 28:36] = False
    assert float(np.median(bl.shadow[ring])) < 0.2
    flat = compute_boundary_layers(np.full((H, W, 3), 128.0))
    assert float(flat.shadow.max()) == 0.0
    assert np.all(flat.cause == CAUSE_NONE)


# --------------------------------------- (3) dense interior_field + act_col
def test_interior_field_dense_act_col_barrier():
    # closed chroma contour (disc) on flat ground: enclosure must be
    # high inside the contour and lower in the annulus just outside,
    # and the map must be a dense HxW field, not a collapsed scalar.
    img = np.full((H, W, 3), (150, 150, 150.0))
    yy, xx = np.mgrid[0:H, 0:W]
    disc = (yy - 24) ** 2 + (xx - 32) ** 2 <= 12 ** 2
    img[disc] = (185, 95, 55)
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers, seeds_from_points([(32, 24)], (H, W), radius=3))
    assert F.enclosure is not None and F.enclosure.shape == (H, W)
    assert float(F.enclosure.std()) > 0.05          # dense, not a scalar
    # chamfer enclosure saturates inside the contour and decays with
    # distance outside it (bounded diffusion): disc >> far field.
    far = ((yy - 24) ** 2 + (xx - 32) ** 2 > 24 ** 2)
    assert float(F.enclosure[disc].mean()) > float(F.enclosure[far].mean()) + 0.3
    # direct reuse contract: interior_field with an explicit edge map
    edge = np.clip(np.asarray(layers.colour, float), 0.0, 1.0)
    fld = interior_field(np.full((H, W), 0.5), edge=edge)
    assert fld["interior"].shape == (H, W)
    assert float(fld["interior"][disc].mean()) > float(fld["interior"][far].mean()) + 0.3


# --------------------------------------- (4) consistency + stripe rules
def _head_torso_scene():
    h, w = 64, 80
    rng = np.random.default_rng(2)
    img = np.full((h, w, 3), (170, 170, 175.0))
    fur = gf(rng.normal(0, 1, (h, w)), 1.2)
    fur = (fur - fur.mean()) / fur.std() * 14
    img[20:52, 18:62] = (150, 100, 60) + fur[20:52, 18:62][:, :, None]
    img[12:30, 42:66] = (155, 102, 62) + fur[12:30, 42:66][:, :, None]
    img[25:33, 30:38] = (70, 90, 160)
    flow = np.zeros((h, w, 2))
    flow[12:30, 50:66, 0] = 3.0
    return img, flow


def test_moving_head_still_torso_united_stripe_in_f_not_b():
    img, flow = _head_torso_scene()
    layers = compute_boundary_layers(img, flow=flow)
    F = build_figure(img, layers, seeds_from_points([(58, 20)], img.shape[:2], radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[12:30, 42:66].mean()) > 0.6     # moving head
    assert float(F.mask[20:52, 18:62].mean()) > 0.6     # still torso attached
    assert float(F.mask[:, 70:].mean()) < 0.02          # no leak
    assert float(F.mask[25:33, 30:38].mean()) == 1.0    # stripe interior to F
    border = layers.cause[25:33, 29:39]
    assert float(np.mean(border != CAUSE_NONE)) > 0.5   # ...preserved in B
    assert F.ownership is not None and F.ownership.shape == F.mask.shape
    assert float(F.ownership[F.mask].mean()) > 0.8


# --------------------------------------- (5) ownership + parallax order
def test_depth_order_near_is_not_figure():
    h, w = 64, 80
    rng = np.random.default_rng(2)
    fur = gf(rng.normal(0, 1, (h, w)), 1.2)
    fur = (fur - fur.mean()) / fur.std() * 14
    img = np.full((h, w, 3), (170, 170, 175.0))
    img[20:44, 10:36] = (150, 100, 60) + fur[20:44, 10:36][:, :, None]  # "cat"
    img[16:52, 52:64] = (145, 138, 120)                                 # nearer post
    layers = compute_boundary_layers(img)
    dord = np.full((h, w), 1.0)
    dord[:, 52:64] = -1.0        # depth order flips: post is NEARER
    seeds = seeds_from_points([(22, 32)], (h, w), radius=3)
    F = build_figure(img, layers, seeds, depth_order=dord)
    assert F.abstain_reason is None and F.available["parallax"] is True
    assert float(F.mask[20:44, 10:36].mean()) > 0.5
    assert float(F.mask[16:52, 52:64].mean()) < 0.02   # nearer != figure
    assert float(F.ownership[16:52, 52:64].mean()) \
        < float(F.ownership[20:44, 10:36].mean())
    # depth order alone never changes the measured mask (fusion only)
    F0 = build_figure(img, layers, seeds)
    assert np.array_equal(F.mask, F0.mask)
    assert F0.available["parallax"] is False           # unobservable -> abstain
    assert F0.ownership is not None                     # fusion still runs


def test_parallax_unobservable_and_invalid_inputs_abstain():
    img = np.full((H, W, 3), (140, 120, 90.0))
    layers = compute_boundary_layers(img)
    seeds = seeds_from_points([(15, 24)], (H, W), radius=3)
    F = build_figure(img, layers, seeds)                # no ego evidence
    assert F.available["parallax"] is False
    with pytest.raises(ValueError):
        build_figure(img, layers, seeds,
                     depth_order=np.full((H, W), np.nan))
    with pytest.raises(ValueError):
        build_figure(img, layers, seeds,
                     depth_order=np.zeros((H, W + 1)))


# --------------------------------------- (6) abstain band (compact harness)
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


def test_abstain_band_borderline_z7c():
    rng = np.random.default_rng(11)
    anch = np.array([(100.0 + (i - 3.5) * 14.0, 100.0 + (j - 2) * 14.0)
                     for j in range(5) for i in range(8)], float)
    mats = {c: _rng_rows(rng, len(anch), 24)
            for c in ("COLOUR", "SURFACE", "BOUNDARY", "STRUCTURE")}

    def cand(cos):
        return PlaceSnapshot(anch.copy(),
                             {c: _toward(mats[c], cos) for c in mats},
                             28.0, True)
    assert AttentionConfig().abstain_band == 0.0        # Z6 contract default
    ma = MemoryAttention(AttentionConfig(abstain_band=0.04))
    assert ma.freeze_anchor(PlaceSnapshot(anch, mats, 28.0, True))
    for cos in (0.60, 0.63):
        v = ma.verify(cand(cos))
        assert v.action == "abstain" and v.reason == "borderline_band"
        assert v.median_score is not None
    assert ma.verify(cand(0.90)).action == "hold"


# --------------------------------------- (7) non-cat object + empty abstention
def test_noncat_object_and_empty_scene_abstention():
    # a mug-like synthetic object (no cat colours/shapes anywhere)
    img = np.full((H, W, 3), (200, 195, 185.0))
    img[18:40, 24:44] = (40, 90, 160)                   # blue body
    img[24:34, 44:54] = (200, 195, 185)                 # handle hole (bg)
    img[18:40, 44:54] = (40, 90, 160)                   # handle rim
    img[24:34, 44:54] = (200, 195, 185)
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers, seeds_from_points([(34, 29)], (H, W), radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[20:38, 26:42].mean()) > 0.8     # body interior captured
    assert float(F.mask[18:40, 24:44].mean()) > 0.55    # incl. rim (rim px excluded)
    assert float(F.mask[24:34, 44:54].mean()) < 0.3     # handle hole excluded-ish
    assert float(F.mask[:8, :].mean()) < 0.05           # table not captured
    # empty scene: no seeds -> honest abstention, enclosure still emitted
    flat = np.full((H, W, 3), 128.0)
    fl = compute_boundary_layers(flat)
    F2 = build_figure(flat, fl, np.zeros((H, W), bool))
    assert F2.abstain_reason == "insufficient_seeds"
    assert F2.mask_pixels == 0 and F2.ownership is None
    assert F2.enclosure is not None and F2.enclosure.shape == (H, W)
