"""[Phase B/Addendum-4] figure growth: separate colour/texture
claims; disagreements arbitrated by the enclosure third witness.

Scene: torso + head share one fur texture field; the head's base
colour differs from the torso by Lab dist 17.25 < colour_gate 22,
so the head is BOTH-claims-pass (the original Addendum-4 narrative
said colour claim NO / disputed -- measured false for this
fixture; see G1).  Without a wall between them both-pass growth
admits the head; with a dark seam wall the head is never reached /
stays out.  The
existing z7b same-colour-different-texture separation test is the
mirror guardrail (texture NO / colour YES across a texture wall
must still separate).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter as gf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from consensus.consensus import compute_boundary_layers
from figure.figure import build_figure, seeds_from_points


def _scene(wall=False):
    h, w = 64, 96
    rng = np.random.default_rng(4)
    img = np.full((h, w, 3), (170, 170, 175.0))
    fur = gf(rng.normal(0, 1, (h, w)), 1.2)
    fur = (fur - fur.mean()) / fur.std() * 12
    img[20:50, 15:56] = np.array([150., 100, 60]) \
        + fur[20:50, 15:56][:, :, None]
    img[24:44, 56:82] = np.array([105., 70, 45]) \
        + fur[24:44, 56:82][:, :, None]
    if wall:
        img[24:44, 54:56] = (30, 30, 30)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_disputed_head_admitted_by_enclosure_witness():
    img = _scene(wall=False)
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers,
                     seeds_from_points([(35, 35)], img.shape[:2],
                                       radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[20:50, 15:56].mean()) > 0.9    # torso
    # [F3.4 refinement] enc>=0.85 exemption: head coverage 0.985
    # (literal strength-only gate measured 0.765 -- rejected).
    assert float(F.mask[24:44, 56:82].mean()) > 0.8    # disputed head in
    assert F.seed_info.get("dispute_admitted_px", 0) > 0


def test_wall_blocks_disputed_head():
    img = _scene(wall=True)
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers,
                     seeds_from_points([(35, 35)], img.shape[:2],
                                       radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[20:50, 15:56].mean()) > 0.8
    assert float(F.mask[24:44, 56:82].mean()) < 0.05   # head stays out


# ----------------------------------------------------------- Addendum-5

def test_enclosure_abstains_at_frame_borders():
    """[Phase B/Addendum-5] at frame borders the enclosure field
    abstains (neutral 0.5 interior / 0.0 signed) instead of voting
    "open" (0.0); a sealed interior keeps its high value."""
    from enclosure.enclosure import _enclosure_map
    img = np.full((64, 80, 3), (170, 170, 175.0))
    img[16:48, 20:60] = (150, 100, 60)     # sealed-ish block interior
    layers = compute_boundary_layers(img)
    enc, signed = _enclosure_map(img, True, layers)
    assert np.allclose(enc[0, :], 0.5)          # border abstains
    assert np.allclose(enc[-1, :], 0.5)
    assert np.allclose(enc[:, 0], 0.5)
    assert np.allclose(signed[0, :], 0.0)       # signed neutral
    assert float(enc[24:40, 30:50].mean()) > 0.6  # interior intact


# ----------------------------------------------------------- Addendum-6a

def test_fb_consistency_abstains_motion():
    """[Phase B/Addendum-6] motion abstains per-pixel where the
    forward/backward flow pair does not close, and in the border
    band whose warped targets are unverifiable; a consistent pair
    keeps the motion claim."""
    from consensus.consensus import compute_boundary_layers as _cbl
    h, w = 40, 80
    img = np.full((h, w, 3), (150, 150, 150.0))
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    fwd = np.zeros((h, w, 2)); fwd[..., 0] = 0.2 * xx
    bwd = np.zeros((h, w, 2)); bwd[..., 0] = -xx / 6.0  # exact inverse
    good = _cbl(img, flow=fwd, flow_bwd=bwd)
    assert good.available.get("motion_fb") is True
    assert float(good.motion[:, 40].mean()) > 0.05       # interior claims
    assert float(good.motion[:, :3].mean()) == 0.0       # border abstains
    bad = _cbl(img, flow=fwd, flow_bwd=np.zeros_like(bwd))
    assert float(bad.motion[:, 40].mean()) == 0.0        # pair doesn't close
    legacy = _cbl(img, flow=fwd)                          # no bwd supplied
    assert legacy.available.get("motion_fb") is False
    assert float(legacy.motion[:, 40].mean()) > 0.05


# ----------------------------------------------------------- Addendum-6b

def test_thin_ridge_assign_no_isotropic_widening():
    """[Phase B/Addendum-6b] _thin_ridge_assign samples only
    along the response-gradient direction: an isolated peak
    spreads horizontally (gradient direction) but NOT to
    diagonal neighbours (the retired 21-tap disk pool filled
    the whole radius-sqrt(5) disk)."""
    from consensus.consensus import _thin_ridge_assign
    out = np.zeros((21, 21)); out[10, 10] = 1.0
    gx = np.ones((21, 21)); gy = np.zeros((21, 21))   # dir = +x
    a = _thin_ridge_assign(out, gx, gy)
    assert a[10, 10] == 1.0
    assert a[10, 13] == 1.0 and a[10, 7] == 1.0      # along gradient
    assert a[12, 12] == 0.0 and a[8, 8] == 0.0       # no diagonal bleed
    assert a[13, 10] == 0.0                          # no cross-gradient bleed


def test_xray_figure_panel_renders_runner_region():
    """[Phase B/Addendum-7] The X-ray figure panel renders the REAL
    runner figure (Stage1Runner.last_figure_region captured in
    run_capture), never the deleted toy harness (farthest-point
    motion seeds + offline build_figure)."""
    import inspect as _insp
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), '..', 'scripts'))
    import inspect_channels as IC
    src = _insp.getsource(IC.panel_figure)
    assert "fig_region" in src
    assert "REAL runner figure" in src
    assert "build_figure(" not in src
    assert "seeds_from_points" not in src
    # run_capture captures the runner field
    src2 = _insp.getsource(IC.run_capture)
    assert "last_figure_region" in src2
    assert "figure_region" in src2


def test_disputed_witness_border_abstain_is_neutral():
    """[Cleanup-1] B5 border can't-tell (enclosure exactly 0.5)
    must not silently veto disputed growth as 'no wall' -- the
    witness waives the level there (depth cap still governs).
    Deterministic via build_figure's explicit enclosure param:
    enc==0.5 (abstain) behaves like enc>=0.65 (witness pass),
    unlike a measured enc=0.49 (witness fail)."""
    import numpy as _np
    from consensus.consensus import compute_boundary_layers as _cbl
    from figure.figure import build_figure as _bf, seeds_from_points as _sfp
    img = _np.full((96, 96, 3), 200, _np.uint8)
    img[20:76, 10:86] = (70, 60, 50)
    stripes = (((_np.arange(38) // 2) % 2) * 90)[None, :]
    tex = img[20:76, 48:86, 0].astype(int) + stripes
    img[20:76, 48:86] = _np.repeat(
        _np.clip(tex, 0, 255)[:, :, None].astype(_np.uint8), 3, axis=2)
    layers = _cbl(img, flow=None)
    seeds = _sfp([(24, 48)], img.shape[:2], radius=3)

    # [F3] the wall gate is disabled here to isolate the border
    # semantics (the stripe field is TEXTURE_ONLY-strong and the
    # gate would block every disputed px -- F3.4's own concern,
    # covered in tests/test_f3_growth.py).  S1 caps the enc==0.5
    # witness at dispute_border_cap=2px, so border admissions no
    # longer reach the enc>=0.65 depth-7 reach.
    from figure.figure import FigureConfig as _FC
    _cfg = _FC(dispute_wall_gate=False)

    def _disp(ev):
        F = _bf(img, layers, seeds, cfg=_cfg,
                enclosure=_np.full(img.shape[:2], ev, _np.float32))
        return int(F.seed_info.get("dispute_admitted_px", 0))

    assert _disp(0.5) > 0        # abstain: witness waived (depth-capped)
    assert _disp(0.49) == 0      # measured low: witness fails
    assert _disp(0.5) < _disp(0.7)  # [F3/S1] border cap < witness reach


def test_b3_fallback_excludes_neutral_abstain():
    """[Cleanup-1] runner B3 still-frame fallback uses STRICT
    enc > 0.5 so B5's neutral 0.5 border abstain is not accepted
    as positive enclosure evidence for provisional seeds."""
    import inspect as _insp
    import attention_memory.provisional_seeds as _PS
    src = _insp.getsource(_PS)
    assert "_ev > 0.5" in src
    assert "_ev >= 0.5" not in src


def test_motion_valid_mask_distinguishes_abstain():
    """[Cleanup-2] motion_valid exposes the 3rd state: pixels where
    FB abstains (motion zeroed) vs pixels measured zero-gradient
    (motion zero) are indistinguishable in `motion` alone."""
    import numpy as _np
    from consensus.consensus import compute_boundary_layers as _cbl
    img = _np.full((48, 48, 3), 128, _np.uint8)
    yy, xx = _np.mgrid[0:48, 0:48]
    fwd = _np.stack([xx * 0.1, yy * 0.0], axis=-1).astype(_np.float32)
    bwd0 = _np.zeros_like(fwd)
    L = _cbl(img, flow=fwd, flow_bwd=bwd0)
    assert L.motion_valid is not None
    assert bool(L.motion_valid[24, 8]) is True      # small |F|: closes
    assert bool(L.motion_valid[24, 40]) is False    # |F|=8 vs B=0: abstain
    assert float(L.motion[24, 40]) == 0.0           # zeroed (legacy)
    # measured-zero control: zero flow is VALID zero, not abstain
    L0 = _cbl(img, flow=bwd0.copy(), flow_bwd=bwd0.copy())
    assert bool(L0.motion_valid[24, 24]) is True
    assert float(L0.motion[24, 24]) == 0.0
    # no flow at all -> None (unobservable)
    assert _cbl(img, flow=None).motion_valid is None
    # flow without bwd -> valid everywhere (legacy, no FB check)
    Lf = _cbl(img, flow=fwd)
    assert bool(Lf.motion_valid.all())


def test_periodic_suppression_synthetic_and_default_off():
    """[Cleanup-4] periodic suppression lever: on synthetic square
    stripes it cuts pooled luminance firing ~4x while an isolated
    step is untouched; production default is DISABLED (measured
    figure flood via wall-cap demotion, cat1 IoU 0.542->0.340)."""
    import numpy as _np
    from consensus.consensus import ConsensusConfig as _CC, compute_boundary_layers as _cbl

    def _stripes(p):
        x = _np.arange(128)
        col = ((x // p) % 2) * 180 + 30
        return _np.repeat(
            _np.repeat(col[None, :], 128, axis=0)[:, :, None], 3,
            axis=2).astype(_np.uint8)

    def _step():
        im = _np.full((128, 128), 60.0)
        im[:, 64:] = 210.0
        return _np.repeat(im[:, :, None], 3, axis=2).astype(_np.uint8)

    assert _CC().periodic_strength == 0.0     # shipped disabled
    import inspect as _insp2
    import consensus.consensus as _C
    _sig = _insp2.signature(_C._activity_lum_both)
    assert _sig.parameters['periodic_strength'].default == 0.0
    on = _CC(periodic_strength=0.85)
    off = _CC(periodic_strength=0.0)
    f_off = float((_cbl(_stripes(12), cfg=off).luminance >= 0.25).mean())
    f_on = float((_cbl(_stripes(12), cfg=on).luminance >= 0.25).mean())
    assert f_on < 0.4 * f_off                 # stripes suppressed
    s_off = float((_cbl(_step(), cfg=off).luminance >= 0.25).mean())
    s_on = float((_cbl(_step(), cfg=on).luminance >= 0.25).mean())
    assert abs(s_on - s_off) < 1e-9           # isolated step untouched


def test_phaseD_xray_harness_titles_axes_white():
    """[Phase D] inspect_channels: live v1 dims in titles (no stale
    17/10/24), _base locks axes to frame bounds, OOB markers exist,
    white clip mapped + targeted."""
    import inspect as _insp
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(__file__),
                                      '..', 'scripts'))
    import inspect_channels as IC
    src = _insp.getsource(IC)
    for stale in ("BOUNDARY (17", "SURFACE (10", "STRUCTURE (24",
                  "no COLOUR abstention"):
        assert stale not in src, stale
    for live in ("BOUNDARY (58", "SURFACE (33", "STRUCTURE (29"):
        assert live in src, live
    bsrc = _insp.getsource(IC._base)
    assert "set_xlim(0, img.shape[1])" in bsrc
    assert "set_ylim(img.shape[0], 0)" in bsrc
    assert callable(IC._oob_markers)
    assert IC.CLIP_FILES["white"].endswith(".mp4")
    assert "white" in IC.TARGETS


def test_phaseD_white_skip_and_stats_flush():
    """[Phase D] white frames with no place map are skipped
    honestly (no_place_map) instead of crashing the regen, and
    stats flush per tag."""
    import inspect as _insp
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(__file__),
                                      '..', 'scripts'))
    import inspect_channels as IC
    src = _insp.getsource(IC.main)
    assert "no_place_map" in src
    assert "stats flushed" in src
