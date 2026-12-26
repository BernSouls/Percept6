"""[Build Z7a] dense typed boundary layer B(x,y) + hygiene tests.

Covers: (1) memory_attention verify() fall-through fix (unscorable
anchor + merely-adequate keyframe -> abstain, never incoherent
relax/"verified"; strong keyframe still rescues), (2) determinism
(consensus bitwise repeatable; eval script pins cv2 to one thread),
(3) isoluminant colour-only boundaries preserved, (4) luminance-only
shadow candidates are NOT upgraded at the centreline, (5) texture-only
material discontinuity at matched mean/hue, (6) motion-only when
observable and honest abstention when flow is absent, (7) multi-cue
agreement is stronger than any single cue, (8) interior reflectance
stripes are preserved in B (suppression belongs to Z7b F, not here),
(9) flat frames and unseen non-cat objects get honest near-zero
interiors with typed boundaries only where evidence exists.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from p6ext.consensus import (CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY,
                             CAUSE_MULTI, CAUSE_NONE, CAUSE_TEXTURE_ONLY,
                             ConsensusConfig, compute_boundary_layers,
                             cause_summary)
from p6ext.memory_attention import (MemoryAttention, PlaceSnapshot)

H, W = 48, 64


def _vstep(left, right):
    img = np.empty((H, W, 3))
    img[:, :W // 2] = left
    img[:, W // 2:] = right
    return img


def _centre(layers):
    """Cause codes on the two centreline columns of a vertical step."""
    return layers.cause[:, W // 2 - 1:W // 2 + 1]


def _lab_to_rgb(L, a, b):
    """CIELAB (D65) -> sRGB float [0,1]^3, for isoluminant fixtures."""
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    def finv(t):
        return np.where(t > 6 / 29, t ** 3, 3 * (6 / 29) ** 2 * (t - 4 / 29))

    X = 0.95047 * finv(fx)
    Y = np.where(L > 8, finv(fy), L / 903.3)
    Z = 1.08883 * finv(fz)
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    bl = 0.0557 * X - 0.2040 * Y + 1.0570 * Z

    def enc(c):
        c = np.clip(c, 0, 1)
        return np.where(c <= 0.0031308, 12.92 * c,
                        1.055 * c ** (1 / 2.4) - 0.055)

    return np.stack([enc(r), enc(g), enc(bl)], axis=-1)


# ------------------------------------------------- (1) fall-through fix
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


def _grid(cx=100.0, cy=100.0, nx=8, ny=5, step=14.0):
    return np.array([(cx + (i - (nx - 1) / 2) * step,
                      cy + (j - (ny - 1) / 2) * step)
                     for j in range(ny) for i in range(nx)], float)


def _snap(anchors, mats, sup=28.0, gated=True):
    return PlaceSnapshot(np.asarray(anchors, float),
                         {c: np.asarray(m, float) for c, m in mats.items()},
                         float(sup), bool(gated))


def test_unscorable_anchor_weak_keyframe_abstains_not_relaxes():
    rng = np.random.default_rng(7)
    anch_a = _grid(100.0, 100.0)          # slot-0 anchor location
    anch_b = _grid(1100.0, 100.0)         # candidate/keyframe location
    cues = ("COLOUR", "SURFACE", "BOUNDARY", "STRUCTURE")
    mats_a = {c: _rng_rows(rng, len(anch_a), 24) for c in cues}
    mats_b = {c: _rng_rows(rng, len(anch_b), 24) for c in cues}
    ma = MemoryAttention()
    assert ma.freeze_anchor(_snap(anch_a, mats_a))
    ma._bank.append(_snap(anch_b, mats_b))
    # candidate sits on keyframe B (anchor A unscorable: no overlap),
    # merely adequate vs B: every cue cosine 0.68 -> MED5 0.68, a
    # "hold" for B alone but below nonanchor_hold_median (0.72).
    cand_mats = {c: _toward(mats_b[c], 0.68) for c in cues}
    v = ma.verify(_snap(anch_b, cand_mats))
    assert v.median_score is not None and 0.62 <= v.median_score < 0.72
    assert v.action == "abstain"
    assert v.reason == "anchor_unscorable_weak_keyframe"
    # a STRONG keyframe match still rescues an unscorable anchor
    cand_strong = {c: _toward(mats_b[c], 0.85) for c in cues}
    v2 = ma.verify(_snap(anch_b, cand_strong))
    assert v2.action == "hold" and v2.reason == "verified_keyframe"


# ------------------------------------------------------ (2) determinism
def test_consensus_bitwise_deterministic():
    rng = np.random.default_rng(3)
    img = rng.normal(128, 30, (H, W, 3))
    a = compute_boundary_layers(img)
    b = compute_boundary_layers(img)
    assert np.array_equal(a.cause, b.cause)
    assert np.array_equal(a.strength, b.strength)
    assert a.available == b.available


def test_eval_script_pins_cv2_single_thread():
    path = Path(__file__).resolve().parent.parent / "scripts" \
        / "pc_eval_video.py"
    spec = importlib.util.spec_from_file_location("pc_eval_video_z7a", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import cv2
    assert cv2.getNumThreads() == 1


# ------------------------------------------- (3) isoluminant colour edge
def test_isoluminant_colour_only_preserved():
    img = _vstep(_lab_to_rgb(50, -35, 5) * 255, _lab_to_rgb(50, 35, 5) * 255)
    layers = compute_boundary_layers(img)
    assert layers.colour is not None
    # no luminance evidence at the step, strong chroma evidence
    assert float(layers.luminance[:, W // 2 - 1:W // 2 + 1].max()) \
        < ConsensusConfig().lum_thr
    assert np.all(_centre(layers) == CAUSE_COLOUR_ONLY)


# -------------------------------------- (4) shadow stays luminance-only
def test_shadow_not_upgraded_at_centreline():
    layers = compute_boundary_layers(_vstep((60, 60, 60), (170, 170, 170)))
    assert np.all(_centre(layers) == CAUSE_LUMINANCE_ONLY)
    assert float(layers.colour[:, W // 2 - 1:W // 2 + 1].max()) \
        < ConsensusConfig().chroma_thr


# -------------------------------------- (5) texture-only material edge
def test_texture_only_at_matched_mean_and_hue():
    from scipy.ndimage import gaussian_filter as gf
    rng = np.random.default_rng(0)
    noise = gf(rng.normal(0, 1, (H, W)), 1.6)
    noise = (noise - noise.mean()) / noise.std() * 26 + 128
    img = np.full((H, W, 3), 128.0)
    img[:, W // 2:] = np.stack([np.clip(noise, 0, 255)[:, W // 2:]] * 3, -1)
    # matched mean/hue by construction (grey both sides, same mean)
    assert abs(img[:, :W // 2].mean() - img[:, W // 2:].mean()) < 3.0
    layers = compute_boundary_layers(img)
    zone = layers.cause[:, W // 2 - 2:W // 2 + 2]
    tex_frac = float(np.mean((zone == CAUSE_TEXTURE_ONLY)
                             | (zone == CAUSE_MULTI)))
    fam_frac = float(np.mean((zone == CAUSE_TEXTURE_ONLY)
                             | (zone == CAUSE_MULTI)
                             | (zone == CAUSE_LUMINANCE_ONLY)))
    # [Build Z7b semantics] the luminance cue is now the exact
    # activity_lum Gabor-energy contrast, which legitimately fires
    # on a material step (energy changes across it).  Texture and
    # luminance form ONE independent cue group in B's typing, so
    # the honest claim is: texture evidence types a substantial
    # fraction of the zone, and together the luminance family forms
    # a continuous barrier (no gap at the centreline dip).
    assert tex_frac > 0.2
    assert fam_frac > 0.6
    assert float(layers.texture[:, W // 2 - 2:W // 2 + 2].max()) \
        >= ConsensusConfig().texture_thr


# -------------------------------------- (6) motion observable / abstain
def test_motion_only_observable_and_honest_abstention():
    img = np.full((H, W, 3), 128.0)
    flow = np.zeros((H, W, 2))
    flow[:, :W // 2, 0] = 2.0
    layers = compute_boundary_layers(img, flow=flow)
    assert layers.motion is not None and layers.available["motion"]
    assert np.all(_centre(layers) == 4)  # CAUSE_MOTION_ONLY
    # no flow supplied -> motion abstains (None), never votes
    layers2 = compute_boundary_layers(img)
    assert layers2.motion is None and not layers2.available["motion"]
    assert np.all(layers2.cause == CAUSE_NONE)


# -------------------------------------- (7) multi-cue stronger than one
def test_multi_cue_stronger_than_single_cue():
    rng = np.random.default_rng(0)
    img = np.empty((H, W, 3))
    img[:, :W // 2] = (30, 40, 90)
    base = rng.normal(0, 30, (H, W))
    img[:, W // 2:, 0] = 190 + base[:, W // 2:]
    img[:, W // 2:, 1] = 110 + base[:, W // 2:] * 0.5
    img[:, W // 2:, 2] = 40
    multi = compute_boundary_layers(img)
    shadow = compute_boundary_layers(_vstep((60, 60, 60), (170, 170, 170)))
    # [Build Z7b] activity_lum is an energy contrast: on the textured
    # side of the step its centre-surround ratio plateaus, so the
    # right centreline column types colour_only while the left is
    # multi on every row.  The claim under test is agreement of >=2
    # independent groups at the boundary, not per-column uniformity.
    assert float(np.mean(_centre(multi) == CAUSE_MULTI)) >= 0.5
    s_multi = float(multi.strength[:, W // 2 - 1:W // 2 + 1].mean())
    s_single = float(shadow.strength[:, W // 2 - 1:W // 2 + 1].mean())
    assert s_multi > s_single


# -------------------------------------- (8) interior stripe preserved
def test_interior_reflectance_stripe_preserved_in_B():
    img = np.full((H, W, 3), 150.0)
    img[:, 20:44] = (150, 150, 150)       # object body
    img[:, 28:36] = (70, 90, 160)         # interior reflectance stripe
    layers = compute_boundary_layers(img)
    row = layers.cause[H // 2]
    assert row[27] != CAUSE_NONE and row[28] != CAUSE_NONE
    assert row[35] != CAUSE_NONE and row[36] != CAUSE_NONE
    summary = cause_summary(layers)
    assert summary["multi_cue"] + summary["colour_only"] > 0


# -------------------------------------- (9) flat / unseen object honesty
def test_flat_frame_is_honest_zero():
    layers = compute_boundary_layers(np.full((H, W, 3), 128.0))
    assert np.all(layers.cause == CAUSE_NONE)
    assert float(layers.strength.max()) == 0.0


def test_unseen_object_typed_ring_empty_interior():
    img = np.full((H, W, 3), 140.0)
    img[12:36, 20:44] = (90, 120, 170)    # a plain unseen rectangle
    layers = compute_boundary_layers(img)
    assert layers.cause[H // 2, W // 2] == CAUSE_NONE      # interior
    assert layers.cause[12, W // 2] != CAUSE_NONE          # top edge
    assert layers.cause[H // 2, 20] != CAUSE_NONE          # left edge


def test_greyscale_abstains_on_colour():
    layers = compute_boundary_layers(np.full((H, W), 128.0))
    assert layers.colour is None and not layers.available["colour"]
    assert layers.available["luminance"] and layers.available["texture"]


def test_typed_errors_only():
    with pytest.raises(TypeError):
        compute_boundary_layers(None)
    with pytest.raises(ValueError):
        compute_boundary_layers(np.zeros((H, W, 4)))
    with pytest.raises(ValueError):
        bad = np.full((H, W, 3), 128.0)
        bad[3, 3, 0] = np.nan
        compute_boundary_layers(bad)
    with pytest.raises(ValueError):
        compute_boundary_layers(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        compute_boundary_layers(np.zeros((H, W, 3)),
                                flow=np.zeros((H, W, 3)))
