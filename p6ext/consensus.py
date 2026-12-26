"""[Build Z7a] Dense typed cross-channel boundary layer ``B(x,y)``.

A pure, read-only layer *above* extraction: it consumes dense
per-pixel measurements and types every strong physical discontinuity
by the independent physical cause(s) that produced it.  It never
feeds back into extraction (zero circular poisoning) and it never
biases the 150-place coverage sample, which deliberately protects
low-texture interiors for STRUCTURE annulus sectors.

Measurement reuse (verified in code, Build Z7a Step 2.1):
``matching.m70.placemap.build_place_map`` computes dense Lab fields
(``_rgb_to_lab``), smoothed-grey gradients and coarse chroma on
**every** build — tracked (zero-Gabor) builds included — but retains
none of them on the returned ``PlaceMap`` (only places/readouts/
frame).  The dense Gabor ``DenseField`` maps exist only on
enrollment/keyframe views.  This module therefore reuses placemap's
single Lab implementation (`_rgb_to_lab`, so there is exactly one
sRGB→Lab definition in the repo) and mirrors its gradient machinery
(``gaussian_filter`` + ``np.gradient``, cf. the ``shade_L`` path),
without re-running any Gabor bank.

Typed physical causes (per pixel, inspectable thresholds in
:class:`ConsensusConfig`):

* ``luminance_only`` — luminance step without chroma/texture change:
  shadow / specular candidate.  Tagged separately and *weaker* than
  a multi-cue outline (no agreement bonus); never silently upgraded.
* ``colour_only`` — chroma step at (near-)constant luminance:
  reflectance discontinuity.  Isoluminant boundaries are preserved
  as first-class evidence, never dropped for lacking a luminance cue.
* ``texture_only`` — local texture-energy step (material change,
  e.g. fur vs cat-tree vs blinds) at matched mean luminance/hue.
* ``motion_only`` — flow discontinuity (depth/occlusion edge) when a
  dense flow field is supplied; honestly ``None`` (abstains) when
  motion is unobservable.
* ``multi_cue`` — ≥2 independent cues fire: reinforced boundary,
  stronger score by construction (summed capped cue ratios).

Critical rule: **nothing is deleted here.**  Interior reflectance
stripes appear in ``B`` exactly like object outlines (they are real
measurements STRUCTURE/SURFACE need).  Object-level stripe
suppression, if ever warranted, belongs to a future object layer
``F(x,y)`` — not to this physical-discontinuity layer.

Honest abstention: the motion cue is ``None`` when no flow is given;
the colour cue is ``None`` for single-channel (greyscale) input.
Invalid inputs raise typed ``TypeError``/``ValueError`` — no bare
``except`` anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from matching.m70.placemap import _rgb_to_lab

CAUSE_NONE = 0
CAUSE_LUMINANCE_ONLY = 1
CAUSE_COLOUR_ONLY = 2
CAUSE_TEXTURE_ONLY = 3
CAUSE_MOTION_ONLY = 4
CAUSE_MULTI = 5

CAUSE_NAMES: Dict[int, str] = {
    CAUSE_NONE: "none",
    CAUSE_LUMINANCE_ONLY: "luminance_only",
    CAUSE_COLOUR_ONLY: "colour_only",
    CAUSE_TEXTURE_ONLY: "texture_only",
    CAUSE_MOTION_ONLY: "motion_only",
    CAUSE_MULTI: "multi_cue",
}


@dataclass(frozen=True)
class ConsensusConfig:
    """All thresholds/scales of the B layer (Lab units per pixel for
    gradients; texture in L* local-std units per pixel; motion in
    (px/frame) per pixel).  Defaults are starting points chosen from
    the synthetic cause separations in tests — NOT fitted to any
    video (cat3 remains an untouched generalization check)."""
    sigma: float = 1.0            # edge gradient smoothing (px)
    texture_sigma: float = 2.0    # local texture window (px)
    texture_offset: int = 4       # two-sided sampling offset (px)
    motion_sigma: float = 1.0     # flow smoothing before gradient (px)
    lum_thr: float = 4.0          # |grad L*|
    chroma_thr: float = 3.0       # sqrt(|grad a*|^2 + |grad b*|^2)
    texture_thr: float = 0.7      # two-sided local-std difference per px
    motion_thr: float = 0.12      # flow-gradient Frobenius norm
    ratio_cap: float = 2.0        # per-cue strength-ratio cap


@dataclass
class BoundaryLayers:
    """Dense typed boundary output.  ``motion`` is None when motion
    was unobservable (flow not supplied); ``colour`` likewise for
    greyscale input.  All other arrays are always measured."""
    cause: np.ndarray             # int8 HxW cause codes (CAUSE_*)
    strength: np.ndarray          # float32 HxW summed capped cue ratios
    luminance: np.ndarray         # |grad L*|
    colour: Optional[np.ndarray]  # chroma gradient norm, or None
    texture: np.ndarray           # |grad local-std(L*)|
    motion: Optional[np.ndarray]  # flow gradient norm, or None
    available: Dict[str, bool]    # per-cue observability


def _grad_mag(channel: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(channel)
    return np.hypot(gx, gy)


def _validate_image(image) -> Tuple[np.ndarray, bool]:
    """Return (float64 image, is_colour).  Typed errors only."""
    if image is None:
        raise TypeError("image is None")
    arr = np.asarray(image)
    if arr.ndim == 2:
        is_colour = False
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_colour = True
    else:
        raise ValueError(
            f"expected (H,W) grey or (H,W,3) RGB, got shape {arr.shape}")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(f"image too small for gradients: {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("image contains non-finite values")
    return arr, is_colour


def _validate_flow(flow, shape: Tuple[int, int]) -> np.ndarray:
    arr = np.asarray(flow, dtype=np.float64)
    if arr.shape != (shape[0], shape[1], 2):
        raise ValueError(
            f"flow must have shape (H,W,2)={shape + (2,)}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("flow contains non-finite values")
    return arr


def compute_boundary_layers(image, flow=None, *,
                            cfg: Optional[ConsensusConfig] = None
                            ) -> BoundaryLayers:
    """Typed dense boundary layer for one frame.

    ``image``: (H,W,3) RGB (uint8 0–255 or float) or (H,W) greyscale.
    ``flow``: optional dense (H,W,2) flow in px/frame (fx, fy); when
    None the motion cue abstains (``motion=None``) rather than voting.
    """
    cfg = cfg or ConsensusConfig()
    arr, is_colour = _validate_image(image)
    h, w = arr.shape[:2]
    if is_colour:
        lab_l, lab_a, lab_b = _rgb_to_lab(arr)
        lab_l = np.asarray(lab_l, float)
        lab_a = np.asarray(lab_a, float)
        lab_b = np.asarray(lab_b, float)
    else:
        lab_l = arr.copy()
        lab_a = lab_b = None

    sigma = float(cfg.sigma)
    l_sm = gaussian_filter(lab_l, sigma, mode="nearest")
    g_lum = _grad_mag(l_sm)
    if is_colour:
        a_sm = gaussian_filter(lab_a, sigma, mode="nearest")
        b_sm = gaussian_filter(lab_b, sigma, mode="nearest")
        g_col = np.sqrt(_grad_mag(a_sm) ** 2 + _grad_mag(b_sm) ** 2)
    else:
        g_col = None

    # texture: two-sided local-std difference at offset d (decoupled
    # from the window sigma).  E = local std of L* is a symmetric bump
    # on a pure luminance step, so E(x+d)-E(x-d) nulls exactly on the
    # shadow centreline (shadows stay luminance_only there), while at
    # a material change (fur vs flat tree/blinds) E itself steps and
    # the difference peaks.  Honest limitation: a narrow texture halo
    # (single-cue, occasionally multi where the luminance flank is
    # also strong) forms a few px either side of strong steps.
    ts = float(cfg.texture_sigma)
    mean1 = gaussian_filter(lab_l, ts, mode="nearest")
    mean2 = gaussian_filter(lab_l * lab_l, ts, mode="nearest")
    local_std = np.sqrt(np.maximum(mean2 - mean1 * mean1, 0.0))
    d = int(cfg.texture_offset)
    if d < 1:
        raise ValueError("texture_offset must be >= 1")
    sp = np.pad(local_std, d, mode="edge")
    diff_x = np.abs(sp[d:d + h, 2 * d:2 * d + w] - sp[d:d + h, 0:w])
    diff_y = np.abs(sp[2 * d:2 * d + h, d:d + w] - sp[0:h, d:d + w])
    g_tex = np.maximum(diff_x, diff_y) / (2.0 * d)

    g_mot: Optional[np.ndarray] = None
    if flow is not None:
        fl = _validate_flow(flow, (h, w))
        ms = float(cfg.motion_sigma)
        fx = gaussian_filter(fl[:, :, 0], ms, mode="nearest")
        fy = gaussian_filter(fl[:, :, 1], ms, mode="nearest")
        g_mot = np.sqrt(_grad_mag(fx) ** 2 + _grad_mag(fy) ** 2)

    lum_hi = g_lum >= cfg.lum_thr
    col_hi = (g_col >= cfg.chroma_thr) if g_col is not None \
        else np.zeros((h, w), bool)
    tex_hi = g_tex >= cfg.texture_thr
    mot_hi = (g_mot >= cfg.motion_thr) if g_mot is not None \
        else np.zeros((h, w), bool)

    cap = float(cfg.ratio_cap)
    strength = np.clip(g_lum / cfg.lum_thr, 0.0, cap).astype(np.float64)
    strength += np.clip(g_tex / cfg.texture_thr, 0.0, cap)
    if g_col is not None:
        strength += np.clip(g_col / cfg.chroma_thr, 0.0, cap)
    if g_mot is not None:
        strength += np.clip(g_mot / cfg.motion_thr, 0.0, cap)

    n_flags = (lum_hi.astype(np.int8) + col_hi.astype(np.int8)
               + tex_hi.astype(np.int8) + mot_hi.astype(np.int8))
    cause = np.zeros((h, w), np.int8)
    # single-cue precedence: luminance > colour > texture > motion
    # (only binds where exactly one cue fires).
    cause[mot_hi & (n_flags == 1)] = CAUSE_MOTION_ONLY
    cause[tex_hi & (n_flags == 1)] = CAUSE_TEXTURE_ONLY
    cause[col_hi & (n_flags == 1)] = CAUSE_COLOUR_ONLY
    cause[lum_hi & (n_flags == 1)] = CAUSE_LUMINANCE_ONLY
    cause[n_flags >= 2] = CAUSE_MULTI

    return BoundaryLayers(
        cause=cause,
        strength=strength.astype(np.float32),
        luminance=g_lum.astype(np.float32),
        colour=None if g_col is None else g_col.astype(np.float32),
        texture=g_tex.astype(np.float32),
        motion=None if g_mot is None else g_mot.astype(np.float32),
        available={"luminance": True, "colour": bool(is_colour),
                   "texture": True, "motion": g_mot is not None},
    )


def cause_summary(layers: BoundaryLayers) -> Dict[str, int]:
    """Pixel counts per cause code (honest inventory for reports)."""
    counts = {name: 0 for name in CAUSE_NAMES.values()}
    codes, freq = np.unique(layers.cause, return_counts=True)
    for code, n in zip(codes.tolist(), freq.tolist()):
        name = CAUSE_NAMES.get(int(code))
        if name is not None:
            counts[name] = int(n)
    return counts
