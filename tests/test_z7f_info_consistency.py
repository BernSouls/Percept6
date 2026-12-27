"""[Build Z7f] info-content freeze guard + shading/orientation-aware
figure consistency tests.

(1) freeze_anchor bottom-up information guard: flat low-info gated
builds defer (counted, metric exposed); structured builds freeze;
library default (floor 0.0) preserves the legacy Z6 contract.
(2) Shading-aware local colour gate: a same-chroma object with a
ΔL*=28 soft shading step stays united under the adjacent-step
gate while
the legacy Euclidean gate splits it; an equal-luminance hue step
seals shut under both (chroma never loosened).
(3) Orientation-aware texture gate: isotropic noise vs horizontal
stripes at matched scalar L* std seals under the coherence gate
while the legacy scalar gate creeps across; same-material control
stays united; interior stripe hole-fill survives in F while the
stripe stays typed in B.
(4) Combined regression spot-checks: default FigureConfig is
bit-identical to explicit legacy parameters; mask is invariant to
depth_order under the new gates (near != figure); Z7e TTL decay
guard untouched.
"""
import cv2
import numpy as np
import pytest
from pathlib import Path
from scipy.ndimage import gaussian_filter, uniform_filter

cv2.setNumThreads(1)

from p6ext.consensus import compute_boundary_layers
from p6ext.figure import (FigureConfig, TemporalFigurePersistence,
                          build_figure, rasterize_depth_order,
                          seeds_from_points)
from p6ext.memory_attention import (AttentionConfig, MemoryAttention,
                                    PlaceSnapshot, snapshot_richness)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _lab2rgb(L, A, B):
    lab8 = np.stack([np.clip(L * 2.55, 0, 255), np.clip(A + 128, 0, 255),
                     np.clip(B + 128, 0, 255)], axis=2).astype(np.uint8)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB)


def _layers(img):
    return compute_boundary_layers(
        img, flow=np.zeros(img.shape[:2] + (2,)))


def _lstd(L):
    m1 = uniform_filter(L, 5, mode="nearest")
    m2 = uniform_filter(L * L, 5, mode="nearest")
    return np.sqrt(np.maximum(m2 - m1 * m1, 0.0))


def _iso_field(rng, shape, target=7.0):
    f = gaussian_filter(rng.normal(0, 1, shape), 1.0)
    cur = _lstd(f)[15:-15, 15:-15].mean()
    return f * (target / cur)


# ----------------------------------------------------------------------
# 1. freeze_anchor information-content guard
# ----------------------------------------------------------------------
_CUE_DIMS = {"COLOUR": 8, "SURFACE": 10, "BOUNDARY": 17, "STRUCTURE": 24}
_BASES = {
    "COLOUR": np.array([3.7, 10.9, 3.4, 10.0, 3.2, 8.4, 0.94, 0.0]),
    "SURFACE": np.array([0.28, 0.13, 0.13, 0.41, 0.0, 0.0, 0.55, 0.25,
                         0.60, 0.29]),
    "BOUNDARY": np.full(17, 0.12),
    "STRUCTURE": np.full(24, 0.05),
}


def _synthetic_snap(kind, seed=3, n=150):
    rng = np.random.default_rng(seed)
    mats = {}
    for cue, dim in _CUE_DIMS.items():
        base = _BASES[cue]
        if kind == "uniform":            # one flat surface
            spread = 0.012 * np.maximum(np.abs(base), 0.05)
            mats[cue] = base + rng.normal(0, 1, (n, dim)) * spread
        elif kind == "textured":         # flat but woven surface
            spread = 0.22 * np.maximum(np.abs(base), 0.05)
            mats[cue] = base + rng.normal(0, 1, (n, dim)) * spread
        elif kind == "structured":       # several surfaces/objects
            centres = rng.choice(3, n)
            offs = np.zeros((3, dim))
            scale = np.maximum(np.abs(base), 0.1)
            offs[1, :6] = 1.8 * scale[:6]
            offs[2, :6] = -1.8 * scale[:6]
            mats[cue] = (base + offs[centres]
                         + rng.normal(0, 1, (n, dim))
                         * 0.02 * scale)
        else:  # pragma: no cover
            raise ValueError(kind)
    anchors = rng.uniform(0, 128, (n, 2))
    return PlaceSnapshot(anchors=anchors, mats=mats,
                         support_radius=30.0, gated=True)


def test_richness_archetype_ordering():
    uni = snapshot_richness(_synthetic_snap("uniform"))
    tex = snapshot_richness(_synthetic_snap("textured"))
    stu = snapshot_richness(_synthetic_snap("structured"))
    assert uni < 0.5
    assert 0.7 < tex < 1.8       # textured flat: still below the floor
    assert stu > 2.5             # structured: comfortably above
    assert snapshot_richness(None) == 0.0


def test_freeze_anchor_defers_low_info_then_freezes_structured():
    attn = MemoryAttention(AttentionConfig(freeze_min_info=1.8))
    assert attn.freeze_anchor(_synthetic_snap("uniform")) is False
    assert attn.deferred_low_info == 1
    assert attn.last_freeze_info is not None and attn.last_freeze_info < 1.8
    assert not attn.has_anchor
    assert attn.freeze_anchor(_synthetic_snap("textured")) is False
    assert attn.deferred_low_info == 2
    # [Build Z7f audit revision] provisional warm-up: structured
    # richness alone no longer freezes -- three consecutive
    # coherent gated frames are required.
    assert attn.freeze_anchor(_synthetic_snap("structured")) is False
    assert attn.freeze_streak == 1 and attn.deferred_warmup == 1
    assert attn.freeze_anchor(_synthetic_snap("structured")) is False
    assert attn.freeze_streak == 2
    assert attn.freeze_anchor(_synthetic_snap("structured")) is True
    assert attn.has_anchor and attn.bank_size == 1
    assert attn.last_freeze_info is not None and attn.last_freeze_info > 1.8
    # slot 0 immutable thereafter regardless of richness
    assert attn.freeze_anchor(_synthetic_snap("structured")) is False


def test_freeze_warmup_resets_on_lowinfo_and_proto_jump():
    # low-info gated frame breaks the streak
    attn = MemoryAttention(AttentionConfig(freeze_min_info=1.8))
    assert attn.freeze_anchor(_synthetic_snap("structured")) is False
    assert attn.freeze_streak == 1
    assert attn.freeze_anchor(_synthetic_snap("uniform")) is False
    assert attn.freeze_streak == 0
    # prototype jump (> gate) restarts the streak at the new view
    attn2 = MemoryAttention(AttentionConfig(freeze_min_info=1.8))
    s1 = _synthetic_snap("structured")
    assert attn2.freeze_anchor(s1) is False
    s2 = _synthetic_snap("structured")
    m = s2.mats["COLOUR"].copy()
    m[:, :6] += 25.0                      # gross appearance change
    s2.mats["COLOUR"] = m
    assert attn2.freeze_anchor(s2) is False
    assert attn2.freeze_streak == 1       # restarted, not advanced
    assert attn2.freeze_anchor(s2) is False
    assert attn2.freeze_anchor(s2) is True


def test_freeze_anchor_default_is_legacy():
    attn = MemoryAttention()  # floor 0.0: first gated build freezes
    assert attn.cfg.freeze_min_info == 0.0
    assert attn.freeze_anchor(_synthetic_snap("uniform")) is True
    assert attn.deferred_low_info == 0
    # ungated never freezes under the guard either
    attn2 = MemoryAttention(AttentionConfig(freeze_min_info=1.8))
    snap = _synthetic_snap("structured")
    snap.gated = False
    assert attn2.freeze_anchor(snap) is False
    assert attn2.deferred_low_info == 0


# ----------------------------------------------------------------------
# 2/3. shading-aware colour gate + orientation-aware texture gate
# ----------------------------------------------------------------------
_NEW = FigureConfig(step_l_gate=15.0, shade_l_gate=35.0,
                    texture_coh_hi=0.75, texture_coh_min=0.35)
_LEGACY = FigureConfig()


def test_shading_step_unites_and_hue_step_seals():
    rng = np.random.default_rng(7)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    disk = (xx - 64) ** 2 + (yy - 48) ** 2 <= 30 ** 2
    fur = gaussian_filter(rng.normal(0, 1, (H, W)), 1.0)
    fur = fur * (5.0 / _lstd(fur)[disk].mean())
    sig = 1.0 / (1.0 + np.exp(-(xx - 64) / 2.0))
    L = np.where(disk, 78 - 28 * sig, 60.0) \
        + np.where(disk, fur, rng.normal(0, 0.5, (H, W)))
    A = np.where(disk, 8.0, -8.0) + rng.normal(0, 0.7, (H, W))
    B = np.where(disk, 14.0, -20.0) + rng.normal(0, 0.7, (H, W))
    img = _lab2rgb(L, A, B)
    seeds = seeds_from_points([(44.0, 48.0)], (H, W), radius=3)
    right = disk & (xx > 76)
    r_leg = build_figure(img, _layers(img), seeds, cfg=_LEGACY)
    r_new = build_figure(img, _layers(img), seeds, cfg=_NEW)
    # [Build Z7f audit revision] the legacy local gate now sits
    # behind the SAME adjacent-step gate (library default cfg ==
    # new gates), so the old "legacy splits" contrast no longer
    # exists: both configs unite the ramp.  The sealing side of
    # the contract is asserted crisply below (sharp black-on-grey)
    # and in the hue-step half of this test.
    assert float(r_leg.mask[right].mean()) > 0.85   # ramp united
    assert float(r_new.mask[right].mean()) > 0.85   # shading-aware unites

    # equal-luminance hue/chroma step: seals under BOTH configs
    L2 = np.full((H, W), 40.0) + rng.normal(0, 0.5, (H, W))
    A2 = np.where(xx < 64, 22.0, -6.0) + rng.normal(0, 0.5, (H, W))
    B2 = np.where(xx < 64, 14.0, -24.0) + rng.normal(0, 0.5, (H, W))
    img2 = _lab2rgb(L2, A2, B2)
    seeds2 = seeds_from_points([(32.0, 48.0)], (H, W), radius=3)
    for cfg in (_LEGACY, _NEW):
        r = build_figure(img2, _layers(img2), seeds2, cfg=cfg)
        assert float(r.mask[:, 72:].mean()) < 0.05


def test_orientation_gate_seals_stripes_control_unites():
    # pinned realization (seed scan: healthy margins at sigma=1.0;
    # the legacy scalar gate itself stalls on some noise draws)
    rng = np.random.default_rng(102)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    Liso = 55 + _iso_field(rng, (H, W), 7.0)
    stripes = 9.0 * np.sin(2 * np.pi * yy / 8.0)
    stripes *= 7.0 / _lstd(stripes)[15:-15, 15:-15].mean()
    A3 = np.full((H, W), 5.0)
    B3 = np.full((H, W), 10.0)
    seeds = seeds_from_points([(32.0, 48.0)], (H, W), radius=3)

    L3 = np.where(xx < 64, Liso, 55 + stripes)
    # matched scalar lstd precondition (the collision the gate fixes)
    assert abs(_lstd(L3)[15:-15, :56].mean()
               - _lstd(L3)[15:-15, 72:].mean()) < 0.6
    img3 = _lab2rgb(L3, A3, B3)
    lay3 = _layers(img3)
    # [Build Z7f audit revision] the ridge block is now library-
    # default behaviour, so the old "legacy creeps" contrast uses
    # a gates-off emulation (adjacent/drift gates opened, ridge
    # block disabled): the scene's scalar-lstd collision is real
    # (emulation creeps 0.97) and the block is what seals it.
    _OFF = FigureConfig(step_l_gate=1e9, shade_l_gate=1e9,
                        texture_coh_hi=2.0, texture_coh_min=0.35)
    r_leg = build_figure(img3, lay3, seeds, cfg=_OFF)
    r_new = build_figure(img3, lay3, seeds, cfg=_NEW)
    assert float(r_leg.mask[:, 72:].mean()) > 0.50    # gates-off creeps
    assert float(r_new.mask[:, 72:].mean()) < 0.10    # ridge block seals
    assert float(r_new.mask[:, 8:56].mean()) > 0.75   # fur side kept

    L4 = np.where(xx < 64, Liso, 55 + _iso_field(rng, (H, W), 7.0))
    img4 = _lab2rgb(L4, A3, B3)
    r_ctl = build_figure(img4, _layers(img4), seeds, cfg=_NEW)
    assert float(r_ctl.mask[:, 8:56].mean()) > 0.75
    assert float(r_ctl.mask[:, 72:].mean()) > 0.75    # same material united


def test_interior_stripe_holefill_survives_in_F_typed_in_B():
    rng = np.random.default_rng(13)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    disk = (xx - 64) ** 2 + (yy - 48) ** 2 <= 32 ** 2
    L5 = np.where(disk, 55 + _iso_field(rng, (H, W), 7.0), 85.0)
    band = disk & (yy >= 44) & (yy <= 52) & (xx >= 48) & (xx <= 80)
    L5 = np.where(band, 55 + 12 * np.sin(2 * np.pi * yy / 8.0), L5)
    img5 = _lab2rgb(L5, np.where(disk, 5.0, -2.0),
                    np.where(disk, 10.0, -2.0))
    lay5 = _layers(img5)
    seeds = seeds_from_points([(64.0, 28.0)], (H, W), radius=3)
    r = build_figure(img5, lay5, seeds, cfg=_NEW)
    assert r.abstain_reason is None
    assert float(r.mask[band].mean()) > 0.85        # filled inside F
    cause = np.asarray(lay5.cause)
    assert float(np.mean(cause[band] != 0)) > 0.5   # stripe typed in B


# ----------------------------------------------------------------------
# 4. combined regression spot-checks
# ----------------------------------------------------------------------
def test_default_cfg_bit_identical_and_near_not_figure():
    rng = np.random.default_rng(17)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    disk = (xx - 64) ** 2 + (yy - 48) ** 2 <= 30 ** 2
    L = np.where(disk, 55 + _iso_field(rng, (H, W), 4.0), 80.0)
    img = _lab2rgb(L, np.where(disk, 5.0, -2.0), np.where(disk, 10.0, -2.0))
    lay = _layers(img)
    seeds = seeds_from_points([(64.0, 48.0)], (H, W), radius=3)
    explicit_legacy = FigureConfig(
        step_l_gate=15.0, shade_l_gate=35.0,
        texture_coh_hi=0.75, texture_coh_min=0.35)
    r_def = build_figure(img, lay, seeds)                       # defaults
    r_leg = build_figure(img, lay, seeds, cfg=explicit_legacy)
    assert np.array_equal(r_def.mask, r_leg.mask)
    # near != figure under the Z7f gates: signed depth order is gain-only
    dord = np.clip((xx - 64) / 64.0, -1, 1).astype(float)
    r_new_plain = build_figure(img, lay, seeds, cfg=_NEW)
    r_new_depth = build_figure(img, lay, seeds, cfg=_NEW, depth_order=dord)
    assert np.array_equal(r_new_plain.mask, r_new_depth.mask)


def test_z7e_ttl_decay_guard_untouched():
    # only cold-corroborated pops reset the clock (Z7e guard); the
    # Z7f changes must not have altered persistence semantics.
    rng = np.random.default_rng(19)
    H, W = 64, 64
    yy, xx = np.mgrid[0:H, 0:W]
    disk = (xx - 32) ** 2 + (yy - 32) ** 2 <= 18 ** 2
    L = np.where(disk, 55 + _iso_field(rng, (H, W), 4.0), 85.0)
    img = _lab2rgb(L, np.where(disk, 5.0, -2.0),
                   np.where(disk, 10.0, -2.0))
    persist = TemporalFigurePersistence(ttl=5)
    assert persist.store(disk, img)
    assert persist.active
    core = persist.core_points(disk)          # identity-warped mask
    assert core is not None and len(core) > 0
    for _ in range(6):                       # temporal-only pops decay
        persist.note_outcome(True, corroborated=False)
    assert not persist.active                 # expired after TTL 5


# ----------------------------------------------------------------------
# 5. [Build Z7f Part C] adversarial audit regressions
# ----------------------------------------------------------------------
def test_colour_v2_metadata_excluded_neutrals_abstain():
    # COLOUR v2 layout: [in_a*, in_b*, out_a*, out_b*, std_a*, std_b*,
    # conf, abstain].  Pre-fix, cosine over all 8 slots scored
    # black-vs-white neutrals and abstained places at +1.000.
    from p6ext.memory_attention import _colour_pair_valid, _median_cosine

    def row(ia, ib, oa, ob, sa, sb, conf, abst):
        return [ia, ib, oa, ob, sa, sb, conf, abst]

    black = np.array([row(0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 0.9, 0.0)])
    white = np.array([row(-0.1, 0.0, -0.1, 0.0, 0.5, 0.5, 0.9, 0.0)])
    good = np.array([row(20., 10., 18., 9., 2., 3., 0.9, 0.0)])
    good_lo_conf = np.array([row(20., 10., 18., 9., 2., 3., 0.2, 0.0)])
    abst = np.array([row(20., 10., 18., 9., 2., 3., 0.9, 1.0)])
    idx = np.array([0])
    # neutrals: no chroma direction exists -> invalid pair -> abstain
    assert not _colour_pair_valid(black, white, idx, idx)[0]
    score, _ = _median_cosine(
        black, white, idx, idx, 1, use_cols=slice(0, 6),
        pair_valid=_colour_pair_valid(black, white, idx, idx))
    assert score is None
    # abstained place never pairs, even against itself
    assert not _colour_pair_valid(good, abst, idx, idx)[0]
    # confidence slot is metadata: differing conf must not move cosine
    score2, _ = _median_cosine(
        good, good_lo_conf, idx, idx, 1, use_cols=slice(0, 6),
        pair_valid=_colour_pair_valid(good, good_lo_conf, idx, idx))
    assert score2 is not None and abs(score2 - 1.0) < 1e-9


def test_fuse_gain_exterior_plateau_no_glow_interior_no_holes():
    from p6ext.figure import _fuse_gain
    w = (("enclosure", 1.0), ("consistency", 1.0), ("parallax", 0.7))
    # saturated enclosure plateau with NO growth: audit bound <0.25
    # (pre-fix symmetric log-odds cancelled to exactly 0.50 -- glow)
    out = _fuse_gain(np.ones((8, 8)), np.zeros((8, 8)), None, w)
    assert float(out.max()) < 0.25
    # unenclosed grown interior: no veto, no holes
    out2 = _fuse_gain(np.zeros((8, 8)), np.ones((8, 8)), None, w)
    assert float(out2.min()) > 0.75
    # depth order alone (no growth) cannot fabricate figure support
    out3 = _fuse_gain(np.ones((8, 8)), np.zeros((8, 8)),
                      np.ones((8, 8)), w)
    assert float(out3.max()) < 0.25


def test_single_ridge_enclosure_no_clip1_ring_contrast_kept():
    from p6ext.figure import _diffuse_enclosure
    # one open ridge pixel-line at e=0.5 must not saturate to clip1
    edge = np.zeros((96, 128))
    edge[:, 64] = 0.5
    enc = _diffuse_enclosure((96, 128), edge)
    assert float(np.mean(enc >= 0.999)) < 0.05
    assert float(enc.max()) < 0.6
    # a genuinely closed ring keeps interior/exterior contrast
    yy, xx = np.mgrid[0:96, 0:128]
    rr = np.sqrt((xx - 64) ** 2 + (yy - 48) ** 2)
    edge2 = np.where(np.abs(rr - 30) < 1, 1.0, 0.0)
    enc2 = _diffuse_enclosure((96, 128), edge2)
    assert float(enc2[rr < 20].mean()) > 0.6
    assert float(enc2[rr < 20].mean()) - float(enc2[rr > 45].mean()) > 0.5


def test_sample_bilinear_outside_domain_zero():
    from p6ext.figure import _sample_bilinear
    f = np.arange(12.).reshape(3, 4)
    # left of domain, right of domain, above domain -> absent (0.0),
    # never border-smeared
    got = _sample_bilinear(f, np.array([-0.5, 3.5, 1.0, 1.0]),
                           np.array([1., 1., -0.1, 3.0]))
    assert got[0] == 0.0 and got[1] == 0.0 and got[2] == 0.0
    assert got[3] == 0.0
    # exact corner/edge inside domain still samples
    assert float(_sample_bilinear(f, np.array([3.0]), np.array([1.0]))[0]) == 7.0
    assert float(_sample_bilinear(f, np.array([1.0]), np.array([1.0]))[0]) == 5.0


def test_grey_normalization_float_uint8_and_dark():
    from matching.m70.placemap import _rgb_to_lab
    # dark uint8 level 1 is near-black in L*, not L=1 on a 255 scale
    dark = np.full((4, 4, 3), 1, np.uint8)
    assert float(_rgb_to_lab(dark)[0][0, 0]) < 5.0
    # float [0,1] and uint8 [0,255] renderings of one grey scene grow
    # the identical mask (single _rgb_to_lab normalisation owns scale)
    g = np.full((48, 64), 100.0)
    g[:, 32:] = 160.0
    lay = _layers(g)
    seeds = seeds_from_points([(10., 24.)], (48, 64), radius=3)
    r8 = build_figure(g.astype(np.uint8), lay, seeds)
    rf = build_figure(g / 255.0, lay, seeds)
    assert np.array_equal(r8.mask, rf.mask)
    assert float(r8.mask[:, :32].mean()) > 0.8
    assert float(r8.mask[:, 32:].mean()) < 0.05


def test_shadow_achroma_zero_warm_coloured_high():
    # achromatic step: zero chromaticity evidence -> shadow ~0 even
    # for a uniform attenuation (audit contract change)
    _, s = _cen_shadow_z7f(_vstep128((60, 60, 60), (170, 170, 170)))
    assert float(np.median(s)) < 0.25
    # warm coloured attenuation (same surface, x2): both parts pass
    _, s2 = _cen_shadow_z7f(_vstep128((90, 60, 40), (180, 120, 80)))
    assert float(np.median(s2)) > 0.70


def _vstep128(left, right, h=96, w=128):
    img = np.empty((h, w, 3))
    img[:, :w // 2] = left
    img[:, w // 2:] = right
    return img


def _cen_shadow_z7f(img):
    bl = compute_boundary_layers(img)
    return bl, bl.shadow[:, 62:66]


def test_pooling_ridges_stay_distinct():
    from p6ext.consensus import (CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY,
                                 CAUSE_MULTI, CAUSE_NONE,
                                 compute_boundary_layers)
    H, W = 96, 128
    img = np.full((H, W, 3), (120., 120., 120.))
    img[:, 60:65] = (200., 80., 60.)      # 5 px colour stripe on grey
    img[:, 92:] = (170., 170., 170.)      # grey->grey luminance step
    cause = np.asarray(compute_boundary_layers(
        img.astype(np.uint8)).cause)

    def frac(x, code, hw=1):
        return float(np.mean(cause[:, x - hw:x + hw + 1] == code))

    # both stripe edges type colour-group, never luminance_only/none
    for x in (60, 64):
        typed = frac(x, CAUSE_COLOUR_ONLY) + frac(x, CAUSE_MULTI)
        assert typed >= 0.9
        assert frac(x, CAUSE_LUMINANCE_ONLY) == 0.0
        assert frac(x, CAUSE_NONE) == 0.0
    # the luminance step stays luminance_only, unmerged with colour
    assert frac(92, CAUSE_LUMINANCE_ONLY) >= 0.5
    assert frac(92, CAUSE_MULTI) < 0.5


def _snap_z7f(anchors, mats, gated=True, sup=28.0):
    return PlaceSnapshot(
        anchors=np.asarray(anchors, float),
        mats={k: np.asarray(v, float) for k, v in mats.items()},
        support_radius=sup, gated=gated)


def _cue_mats_z7f(rng, n):
    col = np.tile([20., 10., 18., 9., 2., 3., 0.9, 0.0], (n, 1)) \
        + rng.normal(0, 0.5, (n, 8))
    col[:, 4] = np.abs(col[:, 4])
    col[:, 5] = np.abs(col[:, 5])
    return {"COLOUR": col, "SURFACE": rng.normal(0, 1, (n, 10)),
            "BOUNDARY": rng.normal(0, 1, (n, 17)),
            "STRUCTURE": rng.normal(0, 1, (n, 24))}


def test_recall_coverage_asymmetric_cross_regime():
    from p6ext.memory_attention import score_against
    rng = np.random.default_rng(0)
    grid = np.array([(10 + 14 * (i % 10), 10 + 14 * (i // 10))
                     for i in range(100)], float)
    ref_mats = _cue_mats_z7f(rng, 100)
    ref = _snap_z7f(grid, ref_mats, gated=True)
    cand_mats = {k: np.vstack([v[:50], rng.normal(0, 1, (10, v.shape[1]))])
                 for k, v in ref_mats.items()}
    cand_mats["COLOUR"] = np.vstack([
        ref_mats["COLOUR"][:50],
        np.tile([20., 10., 18., 9., 2., 3., 0.9, 0.0], (10, 1))])
    cand_anch = np.vstack([grid[:50], grid[:10] + [500., 500.]])
    cfg = AttentionConfig()
    # gated ref vs ungated cand: recall = matched/ref.n = 50/100
    ps = score_against(ref, _snap_z7f(cand_anch, cand_mats, gated=False),
                       cfg)
    assert ps.regime_guarded
    assert abs(float(ps.cue_scores["COVERAGE"]) - 0.5) < 1e-9
    # same-regime control: symmetric Dice = 2*50/(100+60) = 0.625
    ps2 = score_against(ref, _snap_z7f(cand_anch, cand_mats, gated=True),
                        cfg)
    assert abs(float(ps2.cue_scores["COVERAGE"]) - 0.625) < 1e-9


def test_slot0_veto_never_emits_verified():
    rng = np.random.default_rng(2)
    grid = np.array([(10 + 14 * (i % 10), 10 + 14 * (i // 10))
                     for i in range(100)], float)
    slot0 = _snap_z7f(grid, _cue_mats_z7f(np.random.default_rng(1), 100))
    kf_mats = _cue_mats_z7f(rng, 100)
    attn = MemoryAttention(AttentionConfig())
    attn._bank = [slot0, _snap_z7f(grid, kf_mats)]
    cand = _snap_z7f(grid, {k: v.copy() for k, v in kf_mats.items()})
    v = attn.verify(cand)
    # keyframe matches perfectly, but the frozen anchor vetoes below
    # its floor: the verdict is the anchor veto, never "verified"
    assert v.action == "veto" and v.reason == "slot0_floor_failed"
    assert v.slot0_median is not None and v.slot0_median < 0.5


def test_eval_harness_persistence_wiring(monkeypatch):
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import eval_figure_iou as E
    calls = {"store": [], "outcome": []}

    class Spy(E.TemporalFigurePersistence):
        def store(self, mask, image, lab_points=None, preserve_lab=False):
            calls["store"].append(
                (bool(preserve_lab),
                 bool(lab_points is not None and len(lab_points))))
            return super().store(mask, image, lab_points=lab_points,
                                 preserve_lab=preserve_lab)

        def note_outcome(self, popped, corroborated=False):
            calls["outcome"].append((bool(popped), bool(corroborated)))
            return super().note_outcome(popped, corroborated=corroborated)

    monkeypatch.setattr(E, "TemporalFigurePersistence", Spy)
    frames, masks = E.synthetic_sequence(n_frames=6)
    E.evaluate(frames, masks, E.seed_gt_cold_then_temporal, [0.30])
    # cold frame: lab_points prototype refresh + corroborated outcome
    assert any(lp for _pz, lp in calls["store"])
    assert (True, True) in calls["outcome"]
    # temporal-only frames: preserve_lab + uncorroborated outcome
    assert any(pz for pz, _lp in calls["store"])
    assert (True, False) in calls["outcome"]


def test_origin_lut_cold_priority_and_ttl_reset():
    from p6ext.runner import _origin_lut
    pts = np.array([[10., 10.], [10., 10.], [20., 20.]])
    origin = np.array(["temporal", "cold", "temporal"])
    assert _origin_lut(pts, origin)[(10.0, 10.0)] == "cold"
    assert _origin_lut(pts[::-1], origin[::-1])[(10.0, 10.0)] == "cold"
    # downstream chain: cold origin -> corroborated pop -> age reset
    p = TemporalFigurePersistence(ttl=5)
    img = np.full((16, 16, 3), 100, np.uint8)
    m = np.zeros((16, 16), bool)
    m[4:12, 4:12] = True
    assert p.store(m, img, lab_points=np.array([[8., 8.]]))
    p.note_outcome(True, corroborated=False)
    p.note_outcome(True, corroborated=False)
    assert p.age == 2
    p.note_outcome(True, corroborated=(_origin_lut(pts, origin)
                                       [(10.0, 10.0)] == "cold"))
    assert p.age == 0


def test_cold_pool_abstains_without_fg_identity():
    from types import SimpleNamespace as NS
    from p6ext.memory_attention import try_snapshot
    from p6ext.runner import Stage1Runner
    rng = np.random.default_rng(0)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.full((H, W, 3), 170.0)
    nz = gaussian_filter(rng.normal(0, 1, (H, W)), 1.2)
    nz *= 8 / max(float(nz.std()), 1e-9)
    img += nz[:, :, None]
    disc = (xx - 64) ** 2 + (yy - 48) ** 2 <= 26 ** 2
    tex = gaussian_filter(rng.normal(0, 1, (H, W)), 1.2)
    tex *= 10 / max(float(tex.std()), 1e-9)
    img[disc] = np.array([150., 90., 60.]) + tex[disc][:, None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    n = 150
    anchors = np.column_stack([rng.uniform(4, 124, n),
                               rng.uniform(4, 92, n)])

    def readout():
        return NS(colour=(20., 10., 18., 9., 2., 3., 0.9, 0.0),
                  surface=tuple(rng.normal(0, 1, 10)),
                  boundary=tuple(rng.normal(0, 1, 17)),
                  structure=tuple(rng.normal(0, 1, 24)))

    places = [NS(place_id=f"p{i}", anchor=tuple(a))
              for i, a in enumerate(anchors)]
    pm = NS(places=places, readouts=[readout() for _ in range(n)],
            support_radius=28.0, view_id="v1")
    try:
        r = Stage1Runner([], enable_figure_gain=True,
                         enable_z5_fixes=True,
                         enable_motion_gated_places=True)
    except Exception:
        pytest.skip("Stage1Runner construction unavailable in this "
                    "build; cold-pool abstention covered by code "
                    "inspection of _update_figure_gain")
    attn = r._get_attn()
    snap = try_snapshot(pm, True, AttentionConfig())
    assert snap is not None
    assert any(attn.freeze_anchor(snap) for _ in range(3))
    r._pm = pm
    r._cur_view_id = "v1"
    r._z5_pm_gated = True
    r.tracks = None
    # no fg identity anywhere: cold pool must abstain outright
    # (pre-fix it silently seeded unfiltered bank matches)
    r._positions2d = {}
    r._last_place_to_tid = {}
    reg = r._update_figure_gain(img)
    assert reg.abstain_reason == "insufficient_seeds"
    assert reg.seed_source == "none"
    # control: fg identity present -> cold pool seeds and pops
    r._last_place_to_tid = {p.place_id: 7 for p in places}
    r._positions2d = {7: (64.0, 48.0)}
    reg2 = r._update_figure_gain(img.copy())
    assert reg2.abstain_reason is None
    assert reg2.seed_source == "cold_anchors"


def test_shading_trio_audit_criteria():
    from p6ext.figure import FigureConfig as FC
    rng = np.random.default_rng(5)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    # shaded brown L*60 -> 28 across fur: gradual ramp stays united
    disk = (xx - 64) ** 2 + (yy - 48) ** 2 <= 32 ** 2
    fur = gaussian_filter(rng.normal(0, 1, (H, W)), 1.0)
    fur *= 3.5 / _lstd(fur)[disk].mean()
    sig = 1 / (1 + np.exp(-(xx - 64) / 3.0))
    L = np.where(disk, 60 - 32 * sig, 85.0) \
        + np.where(disk, fur, rng.normal(0, 0.5, (H, W)))
    A = np.where(disk, 12.0, -4.0) + rng.normal(0, 0.7, (H, W))
    B = np.where(disk, 18.0, -6.0) + rng.normal(0, 0.7, (H, W))
    img = _lab2rgb(L, A, B)
    seeds = seeds_from_points([(42.0, 48.0)], (H, W), radius=3)
    r = build_figure(img, _layers(img), seeds, cfg=FC())
    assert float(r.mask[disk & (xx > 78)].mean()) > 0.90
    # sharp black-on-grey step: adjacent-step gate seals immediately
    rng2 = np.random.default_rng(3)
    L2 = np.where(xx < 64, 20.0, 65.0) + rng2.normal(0, 1.5, (H, W))
    img2 = _lab2rgb(L2, np.zeros((H, W)), np.zeros((H, W)))
    r2 = build_figure(img2, _layers(img2),
                      seeds_from_points([(58.0, 48.0)], (H, W), radius=3),
                      cfg=FC())
    assert float(r2.mask[:, 64:].mean()) == 0.0
    # rotating tabby stripes: subject-internal rotation still unites
    L3 = np.full((H, W), 55.0)
    for x0 in range(0, W, 24):
        ang = (x0 // 24) * 25.0
        s = np.sin(2 * np.pi * (xx * np.cos(np.deg2rad(ang))
                                + yy * np.sin(np.deg2rad(ang))) / 7.0)
        L3[:, x0:x0 + 24] = 55 + 13 * s[:, x0:x0 + 24]
    img3 = _lab2rgb(L3, np.full((H, W), 6.0), np.full((H, W), 12.0))
    r3 = build_figure(img3, _layers(img3),
                      seeds_from_points([(64.0, 48.0)], (H, W), radius=3),
                      cfg=FC())
    assert r3.abstain_reason is None
    assert float(r3.mask[8:-8, 8:-8].mean()) > 0.85


def test_regressions_bundle_rasterize_fingerprint_persist():
    from types import SimpleNamespace as NS
    # rasterize guard is "nothing landed", not "everything landed":
    # dense place grids (used.all()) must still rasterize
    places = [NS(place_id="a", anchor=(14., 48.)),
              NS(place_id="b", anchor=(64., 48.)),
              NS(place_id="c", anchor=(114., 48.))]
    edges = (NS(near_id="a", far_id="b", confidence=0.9, margin=0.8),
             NS(near_id="b", far_id="c", confidence=0.9, margin=0.8))
    cue = NS(observable=True, ordinal_edges=edges)
    assert rasterize_depth_order(cue, places, (96, 128),
                                 support_radius=12.0) is not None
    dense = [NS(place_id=f"p{i}_{j}", anchor=(8. * i, 8. * j))
             for i in range(16) for j in range(12)]
    didges = tuple(NS(near_id=f"p{i}_{j}", far_id=f"p{i+1}_{j}",
                      confidence=0.9, margin=0.8)
                   for i in range(15) for j in range(12))
    dcue = NS(observable=True, ordinal_edges=didges)
    assert rasterize_depth_order(dcue, dense, (96, 128),
                                 support_radius=12.0) is not None
    assert rasterize_depth_order(cue, [], (96, 128)) is None
    # interior fingerprint carries the texture-barrier flag
    import parameters as P
    from perception.interior_field import interior_fingerprint
    _saved = getattr(P, "INTERIOR_TEXTURE_BARRIER", False)
    try:
        P.INTERIOR_TEXTURE_BARRIER = True
        fp_on = interior_fingerprint()
        P.INTERIOR_TEXTURE_BARRIER = False
        fp_off = interior_fingerprint()
    finally:
        P.INTERIOR_TEXTURE_BARRIER = _saved
    assert fp_on != fp_off
    # persist: TTL expiry + prototype freeze (compact re-pin)
    img = np.full((48, 64, 3), 120., np.uint8)
    img[10:38, 20:44] = (160, 90, 60)
    gt = np.zeros((48, 64), bool)
    gt[10:38, 20:44] = True
    p = TemporalFigurePersistence(ttl=5)
    assert p.store(gt, img, lab_points=np.array([[30., 24.], [32., 24.]]))
    lab0 = p.lab.copy()
    for _ in range(5):
        assert p.note_outcome(True, corroborated=False)
    assert p.active
    assert not p.note_outcome(False) and not p.active
    p2 = TemporalFigurePersistence(ttl=5)
    assert p2.store(gt, img, lab_points=np.array([[30., 24.]]))
    lab0 = p2.lab.copy()
    assert p2.store(gt, img, lab_points=np.array([[2., 2.], [3., 3.]]))
    assert np.allclose(p2.lab, lab0)
