"""[Audit fixes Part I] F1-F4 independent-audit regression tests.

1. S6 typed-wall: BoundaryLayers exposes ``cause`` (singular);
   the runner/eval S6 sites read ``layers.cause`` so the stamp
   clip is live with a real BoundaryLayers.
2. F2.1 _normalise_magnitude: local-floor numerator with a
   globally-consistent scale -- no denominator collapse/saturation
   when the above-local-floor percentile falls below the global
   floor.
3. F2.3 _texture_ridge: near-flat chroma planes are gated against
   a physical gradient floor so 1-LSB chroma dither cannot destroy
   luminance coherence.
4. S2 store policy (resolve_store_mask): empty Lab-gate trim ->
   store nothing (never the untrimmed grown mask).
"""
import numpy as np
import pytest


def test_f2_normalise_no_denominator_collapse():
    from enclosure.interior_field import _normalise_magnitude
    mag = np.full((128, 128), 0.18)
    xs = np.linspace(0.10, 0.20, 128)[None, :].repeat(128, 0)
    mag[:, :51] = xs[:, :51]                 # 40% quiet gradient, 60% const
    out = _normalise_magnitude(mag)
    med = np.median(mag)
    mad = np.median(np.abs(mag - med))
    floor = max(med + 2.0 * 1.4826 * mad, 0.5 / 255.0)
    # precondition: the bug's trigger (global floor above every
    # quiet-gradient value; local floors far below it)
    assert floor >= mag[:, :51].max() - 1e-9
    frac_sat = float((out >= 0.999).mean())
    assert frac_sat < 0.01, f"denominator collapse saturated {frac_sat:.3f}"
    assert float(out.max()) < 1.0


def test_texture_ridge_chroma_dither_immune():
    import enclosure.enclosure as ENC
    from enclosure.enclosure import _texture_ridge
    from consensus.consensus import compute_boundary_layers
    rng = np.random.default_rng(0)
    H = W = 128
    stripes = ((np.arange(W) // 8) % 2 * 60 + 90).astype(np.uint8)
    clean = np.repeat(np.repeat(stripes[None, :], H, 0)[..., None], 3, 2).copy()
    dith = clean.copy()
    dith[:, :, 0] = np.clip(dith[:, :, 0].astype(int)
                            + rng.integers(-1, 2, (H, W)), 0, 255)
    dith[:, :, 2] = np.clip(dith[:, :, 2].astype(int)
                            + rng.integers(-1, 2, (H, W)), 0, 255)
    lay_c = compute_boundary_layers(clean)
    lay_d = compute_boundary_layers(dith)
    rc = _texture_ridge(clean, lay_c)
    assert float(rc.mean()) > 0.005           # precondition: real ridge
    # Chroma-on under +-1 LSB chroma dither must match the legacy
    # luminance-only ridge (chroma-off) on the SAME dithered frame:
    # pre-fix the amplified isotropic chroma tensor destroys
    # coherence (ridge mean collapses ~10x); post-fix the sub-floor
    # chroma planes contribute nothing and the two agree.
    _had = hasattr(ENC.P, "INTERIOR_TEXRIDGE_CHROMA")
    _old = getattr(ENC.P, "INTERIOR_TEXRIDGE_CHROMA", True)
    try:
        ENC.P.INTERIOR_TEXRIDGE_CHROMA = True
        r_on = _texture_ridge(dith, lay_d)
        ENC.P.INTERIOR_TEXRIDGE_CHROMA = False
        r_off = _texture_ridge(dith, lay_d)
    finally:
        if _had:
            ENC.P.INTERIOR_TEXRIDGE_CHROMA = _old
        elif hasattr(ENC.P, "INTERIOR_TEXRIDGE_CHROMA"):
            delattr(ENC.P, "INTERIOR_TEXRIDGE_CHROMA")
    assert float(r_off.mean()) > 0.003
    assert float(r_on.mean()) >= 0.9 * float(r_off.mean())
    assert float(np.abs(r_on - r_off).mean()) < 0.001


def test_s6_eval_stamp_clip_real_layers():
    import sys
    sys.path.insert(0, "scripts")
    import eval_figure_iou as ev
    # 1px bright line at x=64 on a dark field: strong typed wall
    # at cols 63/65 (cause 3 = TEXTURE_ONLY, strength 2.0).
    # Candidates at x=63 (on the wall edge): radius-2 stamp px at
    # x=65 sit ACROSS the line and are growth-unreachable.
    img = np.full((96, 128, 3), 60, np.uint8)
    img[:, 64] = 255
    pts = np.array([[63.0, 44.0], [63.0, 48.0], [63.0, 52.0]])
    pc = np.ones(3)
    region, _layers, kept, _o = ev._run_frame(
        img, None, pts, pc, None, None, 0.30)
    assert len(kept) >= 3
    assert region.mask[48, 63]                # centre preserved
    assert not region.mask[48, 65]            # across-wall stamp clipped


def test_s6_runner_source_uses_cause_and_clipped_seeds():
    # [Stage1/N2] the cause/strength fallback moved into
    # figure.strong_typed_wall (reads cause_raw/strength_raw,
    # falls back to cause/strength); runner + eval call the helper
    # for stamp clipping instead of inlining the typed wall.
    src = open("orchestrator/runner.py").read()
    # [Stage A/M3] the call site now goes through the
    # _stamp_wall_union helper (parallax UNION typed wall), which
    # reads figure.strong_typed_wall; the evidence contract is
    # unchanged (raw typing via the helper, never layers.causes).
    assert "_stamp_wall_union(" in src
    assert "strong_typed_wall as _stw" in src
    assert ".causes" not in src
    src_ev = open("scripts/eval_figure_iou.py").read()
    assert "strong_typed_wall(" in src_ev
    assert "layers.causes" not in src_ev
    src_fig = open("figure/figure.py").read()
    assert "cause_raw" in src_fig and ".causes" not in src_fig


def test_resolve_store_mask_policy():
    from figure.figure import resolve_store_mask
    mask = np.zeros((6, 6), bool); mask[2:4, 2:4] = True
    trim = mask.copy(); trim[3, 3] = False
    empty = np.zeros((6, 6), bool)
    assert (resolve_store_mask(mask, None) == mask).all()
    assert (resolve_store_mask(mask, trim) == trim).all()
    assert resolve_store_mask(mask, empty) is None
