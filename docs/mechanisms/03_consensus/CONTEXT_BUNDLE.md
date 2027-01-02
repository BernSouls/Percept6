# CONTEXT BUNDLE — 03_consensus

HEAD: 8136918f62745da7a17e2be1d1d41af8fc34cb67  (commit date 2027-01-02)

## Owned files (primary ownership)

- `consensus/__init__.py` (0 lines)
- `consensus/consensus.py` (924 lines)
- `consensus/layer_cache.py` (138 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:consensus/__init__.py`
- block 3: `owned:consensus/consensus.py`
- block 4: `owned:consensus/layer_cache.py`
- block 5: `ext:channels_placemap/placemap_v2_precompute.py:_rgb_to_lab`
- block 6: `ext:contours_ownership/chain_flanks.py:planes_from_rgb`
- block 7: `ext:contracts/_text.py:DENSE_NORMALISER`
- block 8: `ext:fixed_features/filters.py:GaborBank`
- block 9: `ext:fixed_features/filters.py:compute_responses`
- block 10: `ext:fixed_features/filters.py:opponent_channels`
- block 11: `ext:fixed_features/local_difference.py:CENTRE_FRAC`
- block 12: `ext:fixed_features/local_difference.py:DENOM_FLOOR_FRAC`
- block 13: `ext:fixed_features/local_difference.py:POOL_FRAC`
- block 14: `ext:fixed_features/local_difference.py:SURROUND_FRAC`
- block 15: `ext:fixed_features/local_difference.py:bank_sigma`
- block 16: `caller:orchestrator/runner.py:2760`
- block 17: `caller:orchestrator/runner.py:2832`
- block 18: `caller:orchestrator/runner.py:2866`
- block 19: `caller:scripts/inspect_channels.py:1044`
- block 20: `caller:scripts/inspect_channels.py:1097`
- block 21: `caller:scripts/eval_figure_iou.py:52`
- block 22: `caller:scripts/eval_figure_iou.py:109`
- block 23: `caller:scripts/eval_figure_iou.py:429`
- block 24: `caller:scripts/make_xray_z8b.py:18`
- block 25: `caller:scripts/make_xray_z8b.py:125`
- block 26: `caller:enclosure/enclosure.py:14`
- block 27: `caller:enclosure/enclosure.py:188`
- block 28: `caller:enclosure/enclosure.py:302`
- block 29: `caller:figure/figure.py:94`
- block 30: `caller:figure/figure.py:359`
- block 31: `caller:figure/figure.py:910`
- block 32: `__PINS__`

### `consensus/__init__.py:1-0`

```python

```

### `consensus/consensus.py:1-924`

```python
"""[Build Z7a→Z7b] Dense typed cross-channel boundary layer ``B(x,y)``.

A pure, read-only layer *above* extraction: it consumes dense
per-pixel measurements and types every strong physical discontinuity
by the independent physical cause(s) that produced it.  It never
feeds back into extraction (zero circular poisoning) and it never
biases the 150-place coverage sample, which deliberately protects
low-texture interiors for STRUCTURE annulus sectors.

Measurement reuse (verified in code): Z7a used raw ``sigma=1.0`` Lab
gradients and typified ``colour_only`` at only 0.7–1.7% of pixels.
Build Z7b instead wires the front end's own multi-scale
centre-surround contrast maps from ``perception.local_difference``
— ``activity_col_2/4`` (signed opponent-plane DoG ratios: isoluminant
sign flips fire, luminance-only blanket stripes stay dark) and
``activity_lum_2/4`` (pooled Gabor-energy DoG ratios) — replicating
their exact formulas (same planes via ``planes_from_rgb``, same
pool/centre/surround fractions, same local-Weber denominators; the
colour replica is bit-comparable to the enrollment maps, max diff
~2e-7 = float32 rounding).  The Gabor bank is built once per frame
scale and cached; responses cost ~0.15 s on a 128×228 frame, and the
colour cue needs no bank at all.  Lab (placemap's single
``_rgb_to_lab``) still supplies the L* plane for the texture cue.

Typed physical causes (per pixel, inspectable thresholds in
:class:`ConsensusConfig`; cue values are centre-surround *ratios*,
so the defaults reuse the front end's own ``DENSE_TAU`` convention):

* ``luminance_only`` — luminance-energy contrast without chroma/
  texture change: shadow / specular / luminance-stripe candidate.
  Tagged separately and *weaker* than a multi-cue outline (no
  agreement bonus); never silently upgraded.
* ``colour_only`` — opponent-colour contrast step: reflectance
  discontinuity.  Isoluminant boundaries are preserved as
  first-class evidence (brown cat on blue blanket traces cleanly
  while horizontal luminance-only blanket stripes stay out).
* ``texture_only`` — two-sided local-std(L*) difference (material
  change, e.g. fur vs cat-tree vs blinds) at matched mean/hue.
* ``motion_only`` — flow discontinuity (depth/occlusion edge) when a
  dense flow field is supplied; honestly ``None`` (abstains) when
  motion is unobservable.
* ``multi_cue`` — ≥2 independent cue *groups* fire (colour / motion /
  luminance-family {activity_lum, texture}, the latter two sharing
  the L* channel): reinforced boundary, stronger score by
  construction (summed capped cue ratios).

Critical rule: **nothing is deleted here.**  Interior reflectance
stripes appear in ``B`` exactly like object outlines (they are real
measurements STRUCTURE/SURFACE need).  Object-level stripe
suppression lives in ``p6ext.figure`` (Build Z7b ``F(x,y)``), not in
this physical-discontinuity layer.

Grounding (functional analogies, not claims of neural identity):
keeping luminance / opponent-colour / texture / motion as parallel
typed channels follows the parallel-pathway organisation of early
vision (Hubel & Wiesel; Livingstone & Hubel 1988) and the
what-vs-where split (Ungerleider & Mishkin 1982) — surface identity
and spatial layout are measured separately and only combined
downstream.  The texture cue is a local second-order statistic in
the spirit of texture-statistic models (Okazawa/Komatsu; Freeman &
Simoncelli).  The Z7c shadow tag adds the illumination physics a
cast shadow obeys (chromaticity preserved under multiplicative
attenuation); it tags likelihood, it does not erase measurements.
Build Z7d additionally exports the pre-ridge-assignment activity maps
(``luminance_pre``/``colour_pre``, before the 5x5 max-pool) so F's
enclosure barrier can consume a non-dilated edge map through
``interior_field``'s own normalisation; B typing itself is unchanged.

Honest abstention: the motion cue is ``None`` when no flow is given;
the colour cue is ``None`` for single-channel (greyscale) input.
Invalid inputs raise typed ``TypeError``/``ValueError`` — no bare
``except`` anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from contours_ownership.chain_flanks import planes_from_rgb
from fixed_features.filters import GaborBank, compute_responses, opponent_channels
from fixed_features.local_difference import CENTRE_FRAC, DENOM_FLOOR_FRAC, POOL_FRAC, SURROUND_FRAC, bank_sigma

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

_WEBER_EPS = 0.02  # mirrors local_difference._WEBER_EPS ([H5a] calibrated, see there)
# [Build Z7g] physical linear-opponent denominator floor for
# _activity_col_both.  Opponent channels are linear (roughly
# [-0.5, 0.5]); +-1 uint8 JPEG ripples on a neutral wall are
# ~0.003 in opponent units, and dividing that by the 1e-3 Weber
# floor lit up seamless neutral walls (white validation frame:
# colour_only frac 0.38 / multi 0.53 on wall pixels).  Measured
# candidates on synthetic independent-channel +-1-level wall
# ripple + faint isoluminant steps + cat1/cat5 frames (white/cat3
# are report-only validation, never calibrated on): floor 0.01
# left ripple colour_hi at 0.74, 0.015 at 0.11, 0.02 at 0.005
# (~0), while faint/isoluminant seam bands stay fully typed at
# every candidate (edge denominator magnitude >> floor) and cat5
# frames are unchanged; cat1 colour_hi falls 0.471 -> 0.383 at
# 0.02 (reported in findings).  Shipped: 0.02 opponent units
# (~5 uint8 levels of chroma).
# [G4/CF-5] the act_col planes are now NORMALIZED chromaticity
# (signed/lum, see _activity_col_both), so the floor is in normalized
# units: 0.05 ~= the old 0.02 raw at lum~0.4.  Ripple rejection
# re-measured in probeG4 (achromatic +-1 LSB wall: colour_hi frac 0).
_COL_DENOM_FLOOR = 0.05
_BANK_CACHE: Dict[float, GaborBank] = {}


@dataclass(frozen=True)
class ConsensusConfig:
    """All thresholds/scales of the B layer.  ``lum_thr``/``chroma_thr``
    are activity-ratio thresholds (defaults = the front end's own
    ``DENSE_TAU`` node threshold, not fitted to any video — cat3
    remains an untouched generalization check); texture is in L*
    local-std units per pixel; motion in (px/frame) per pixel."""
    activity_scales: Tuple[int, ...] = (2, 4)  # isf indices for col/lum cues
    texture_sigma: float = 2.0    # local texture window (px)
    texture_offset: int = 4       # two-sided sampling offset (px)
    motion_sigma: float = 1.0     # flow smoothing before gradient (px)
    lum_thr: float = 0.25         # activity_lum ratio (== DENSE_TAU)
    chroma_thr: float = 0.25      # activity_col ratio (== DENSE_TAU)
    texture_thr: float = 0.7      # two-sided local-std difference per px
    motion_thr: float = 0.12      # flow-gradient Frobenius norm
    # [Phase B/Addendum-6] forward/backward flow consistency:
    # motion abstains where |F(x) + B(x+F(x))| > motion_fb_tol
    # (px/frame), and also where the warped target leaves the
    # frame or lands within motion_fb_margin px of the border
    # (Farneback border padding is structurally unverifiable --
    # measured cat3: the border band held ~53% of all
    # MOTION_ONLY pixels at 3.7x interior density).
    motion_fb_tol: float = 1.0
    motion_fb_margin: int = 5
    # [Cleanup-4] periodic-field suppression strength: fraction of
    # the luminance response removed where the along-gradient
    # profile contains >= periodic_min_groups distinct ridge groups
    # (see _periodic_groups).  DEFAULT 0 (disabled).
    # [Phase 3.2] typing suppression is now separated from wall
    # evidence: compute_boundary_layers exports cause_raw /
    # strength_raw (unsuppressed typing) + periodic_mask, and
    # figure's exterior wall cap + the runner's parallax
    # corroboration read the raw maps, so enabling suppression no
    # longer demotes fur MULTI-walls (the measured cat1 figure
    # IoU 0.542 -> 0.340 flood under the old shared typing).
    # Still default-off: re-measure traces before enabling.
    periodic_strength: float = 0.0
    periodic_min_groups: int = 4
    ratio_cap: float = 2.0        # per-cue strength-ratio cap
    # [Build Z7c] two-part physical shadow test (see
    # _shadow_likelihood): side-sampling offset along the edge normal,
    # tangent offsets for the attenuation-uniformity samples, and the
    # log-attenuation variance scale.
    shadow_offset: int = 3
    shadow_tangents: Tuple[int, ...] = (-4, -2, 0, 2, 4)
    shadow_var_scale: float = 0.025


@dataclass
class BoundaryLayers:
    """Dense typed boundary output.  ``motion`` is None when motion
    was unobservable (flow not supplied); ``colour`` likewise for
    greyscale input.  All other arrays are always measured."""
    cause: np.ndarray             # int8 HxW cause codes (CAUSE_*)
    strength: np.ndarray          # float32 HxW summed capped cue ratios
    luminance: np.ndarray         # activity_lum ratio map (max over scales)
    colour: Optional[np.ndarray]  # activity_col ratio map, or None
    texture: np.ndarray           # two-sided local-std difference:
                                  #   max(|E(x+d)-E(x-d)|,
                                  #       |E(y+d)-E(y-d)|) / (2d),
                                  #   E = gaussian local std of L*
                                  #   (sigma=texture_sigma), d=texture_offset
    motion: Optional[np.ndarray]  # flow gradient norm, or None
    available: Dict[str, bool]    # per-cue observability
    # [Build Z7c] two-part physical shadow likelihood in [0,1] (edge-
    # gated): high where a luminance edge is consistent with a cast
    # shadow (chromaticity preserved AND uniform multiplicative
    # attenuation on the darker side).  A tag, never a deletion: raw
    # cue maps and causes are unchanged; downstream F/ownership may
    # down-weight shadow-consistent edges.
    shadow: Optional[np.ndarray] = None
    # [Build Z7d] pre-ridge-assignment activity maps (before the
    # thin ridge assignment that produces `luminance`/`colour`;
    # [G6] the retired 5x5 maximum_filter pooling and its import
    # were removed -- assignment is _thin_ridge_assign since 6b):
    # crisp centre-surround flank peaks, exposed so downstream
    # consumers (F's enclosure barrier) can use a non-dilated edge
    # map through interior_field's own normalisation instead of the
    # blocky pooled map.  B typing still reads ONLY the pooled maps
    # (unchanged bit-for-bit); these fields are read-only exports.
    luminance_pre: Optional[np.ndarray] = None
    colour_pre: Optional[np.ndarray] = None
    # [Cleanup-2] per-pixel 3-state motion observability: True where
    # the motion cue is MEASURED trustworthy, False where the FB
    # check abstains (pair doesn't close / unverifiable border).
    # None when no flow was supplied.  ``motion`` itself stays
    # zeroed at abstains (backwards-compatible cause typing), so
    # without this mask can't-tell is indistinguishable from a
    # measured zero gradient.
    motion_valid: Optional[np.ndarray] = None
    # [Phase 3] unsuppressed typing exports: cause/strength recomputed
    # from the RAW pooled luminance map (periodic suppression off).
    # Figure's exterior wall cap reads these when present, so
    # periodic suppression (typing/display only) cannot demote
    # walls.  None when periodic_strength == 0 (cause/strength are
    # already the raw typing then).  periodic_mask marks pixels
    # where suppression was applied (ridge groups >= min_groups).
    cause_raw: Optional[np.ndarray] = None
    strength_raw: Optional[np.ndarray] = None
    periodic_mask: Optional[np.ndarray] = None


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
    # [Build Z9.5 F10] honour the perception/filters 8-bit contract
    # explicitly: uint8 inputs are scaled to [0,1] BEFORE the float
    # cast, so a dark uint8 frame (max value 1 of 255) can never be
    # misread as ~1.0 white by the >1.5 range heuristics downstream
    # (_lum01 / planes_from_rgb already accept [0,1] floats as-is).
    _is_u8 = arr.dtype == np.uint8
    arr = arr.astype(np.float64)
    if _is_u8:
        arr = arr / 255.0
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


def _normaliser() -> str:
    """Mirror of local_difference._normaliser (the parameter if
    declared, else the module default "local")."""
    try:
        import contracts._text as P
        v = str(getattr(P, "DENSE_NORMALISER", "") or "local")
    except ImportError:
        v = "local"
    return v if v in ("local", "local_none", "global", "none") else "local"


def _denominator(surround: np.ndarray, mode: str) -> np.ndarray:
    """Local-Weber denominator, exactly as dense_field builds it."""
    if mode == "global":
        return np.full_like(surround, max(float(np.median(surround)),
                                          _WEBER_EPS))
    if mode == "none":
        return np.ones_like(surround)
    if mode == "local_none":
        return np.maximum(surround, _WEBER_EPS)
    med = float(np.median(surround))
    return np.maximum(surround, max(_WEBER_EPS, DENOM_FLOOR_FRAC * med))


def _bank(h: int, w: int) -> GaborBank:
    """Cached Gabor bank at this frame's front-end scale (deterministic;
    kernel construction is a pure function of the scale)."""
    scale = round(max(float(min(h, w)) / 256.0, 1e-6), 6)
    bank = _BANK_CACHE.get(scale)
    if bank is None:
        bank = GaborBank.build_default(scale)
        _BANK_CACHE[scale] = bank
    return bank


def _thin_ridge_assign(out: np.ndarray, gx: np.ndarray,
                       gy: np.ndarray) -> np.ndarray:
    """[Phase B/Addendum-6b] thin ridge assignment replacing the
    isotropic 21-tap disk broadcast (retired _RIDGE_POOL footprint,
    deleted [G6]).  Bandpass flank
    peaks sit +-2-3 px from the ridge centreline (which nulls);
    the old disk max-pool broadcast those peaks to EVERY pixel
    within radius sqrt(5), merging distinct ridges along
    diagonals.  Here each pixel samples `out` only along the
    smoothed-response gradient direction (+-1..3 steps,
    8-sector quantised; uphill points at the flank peaks
    through the centreline dip): a centreline pixel still
    inherits its flank peaks, but assignment no longer widens
    isotropically or bridges diagonal neighbours off-axis.
    (An NMS variant was measured and rejected: it broke the
    centreline-continuity contracts -- z7a/z7b 9 failures.)
    [G4/CF-9] re-measured before any rewrite: on noisy straight /
    diagonal / curved flank-peak responses (production-style
    smoothed gradient) centreline pixels inherit 0.83-0.91 of the
    flank peak with <=0.014 median bleed >=4px off-axis -- the
    mechanism works as designed; a perfectly symmetric synthetic
    nulls the gradient at the centreline and misreads as failure
    (degenerate fixture, not a production regime).  No rewrite."""
    _dirs = ((1, 0), (1, 1), (0, 1), (-1, 1),
             (-1, 0), (-1, -1), (0, -1), (1, -1))
    _ang = np.arctan2(gy, gx)
    _sector = np.mod(np.round(_ang / (np.pi / 4.0)).astype(int), 8)
    _pad = np.pad(out, 3, mode="edge")
    _h, _w = out.shape
    _best = out.copy()
    for _si, (_dx, _dy) in enumerate(_dirs):
        _m = _sector == _si
        if not _m.any():
            continue
        for _k in (1, 2, 3):
            for _sgn in (1, -1):
                _sx = 3 + _sgn * _k * _dx
                _sy = 3 + _sgn * _k * _dy
                _samp = _pad[_sy:_sy + _h, _sx:_sx + _w]
                _best = np.where(_m & (_samp > _best), _samp, _best)
    return _best


def _periodic_groups(out: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """[Cleanup-4/Phase 3] distinct ridge-group count per pixel along
    the signal gradient (the discriminator _activity_lum_both scales
    the luminance response by where the count reaches
    periodic_min_groups; exported via BoundaryLayers.periodic_mask
    so consumers can separate typing suppression from wall
    evidence).  Dense periodic fields
    (stripes/fur) make the centre-surround response fire on every
    period -- measured pre-6b: 52-67% of square-stripe fields above
    threshold before any pooling.  Discriminator: sample the
    response along the SIGNAL gradient direction (across the
    stripes) +-26 px; count distinct ridge groups via anchored
    greedy NMS (a kept peak suppresses the next 7 samples, so a
    step's flank pair counts once).  Isolated steps yield 1 group
    (untouched -- centreline contracts preserved); periodic fields
    yield >=min_groups and are scaled by (1-strength).  Measured
    synthetic (min_groups=4): sq-stripe pooled luminance firing
    p12 0.99->0.27, p16 0.92->0.22, p24 0.91->0.25; isolated step
    unchanged.  (min_groups=3 suppressed stripes further but broke
    the z7a texture-seam contract, fam_frac 0.583 < 0.6.)"""
    _gs = gaussian_filter(sig, 1.0, mode="nearest")
    _gy, _gx = np.gradient(_gs)
    _dirs = ((1, 0), (1, 1), (0, 1), (-1, 1),
             (-1, 0), (-1, -1), (0, -1), (1, -1))
    _ang = np.arctan2(_gy, _gx)
    _sector = np.mod(np.round(_ang / (np.pi / 4.0)).astype(int), 8)
    _h, _w = out.shape
    _PAD = 26
    _pad = np.pad(out, _PAD, mode="edge")
    _stack = np.empty((2 * _PAD + 1, _h, _w), np.float32)
    for _si, (_dx, _dy) in enumerate(_dirs):
        _m = _sector == _si
        if not _m.any():
            continue
        for _j, _k in enumerate(range(-_PAD, _PAD + 1)):
            _sx = _PAD + _k * _dx
            _sy = _PAD + _k * _dy
            _stack[_j] = np.where(
                _m, _pad[_sy:_sy + _h, _sx:_sx + _w], _stack[_j])
    _pmax = _stack.max(axis=0)
    _core = _stack[1:-1]
    _pk = np.zeros_like(_stack, bool)
    _pk[1:-1] = ((_core > _stack[:-2]) & (_core >= _stack[2:])
                 & (_core > 0.6 * _pmax[None]))
    _grp = np.zeros((_h, _w), int)
    _blocked = np.zeros((_h, _w), int)
    for _j in range(2 * _PAD + 1):
        _take = _pk[_j] & (_blocked == 0)
        _grp += _take.astype(int)
        _blocked = np.where(_take, 7, np.maximum(_blocked - 1, 0))
    return _grp


def _activity_lum_both(lum01: np.ndarray,
                       scales: Tuple[int, ...],
                       periodic_strength: float = 0.0,
                       periodic_min_groups: int = 4
                       ) -> Tuple[np.ndarray, np.ndarray,
                                      np.ndarray, Optional[np.ndarray]]:
    """(typed pooled, pre-pool raw, raw pooled, periodic groups)
    activity_lum maps.  The typed pooled map applies the ridge
    assignment on the (optionally periodic-suppressed) response;
    the pre-pool map is the raw centre-surround ratio with flank
    peaks nulling on the ridge ([Build Z7d] exposed for F's
    enclosure barrier); the raw pooled map is the ridge assignment
    of the UNSUPPRESSED response ([Phase 3] wall evidence);
    groups is None when suppression is disabled."""
    h, w = lum01.shape
    bank = _bank(h, w)
    energy_all = np.asarray(
        compute_responses(bank, lum01.astype(np.float32))["complex"],
        dtype=np.float64)
    mode = _normaliser()
    out = np.zeros((h, w), np.float64)
    _n_valid = 0
    for isf in scales:
        isf = int(isf)
        if isf < 0 or isf >= energy_all.shape[1]:
            continue
        _n_valid += 1
        sigma = float(bank_sigma(bank, isf))
        pool = float(max(0.8, POOL_FRAC * sigma))
        pooled = gaussian_filter(energy_all[:, isf].sum(axis=0), pool,
                                 mode="reflect")
        centre = gaussian_filter(pooled, max(0.6, CENTRE_FRAC * sigma),
                                 mode="reflect")
        surround = gaussian_filter(pooled,
                                   max(1.2, SURROUND_FRAC * sigma),
                                   mode="reflect")
        out = np.maximum(out, np.abs(centre - surround)
                         / _denominator(surround, mode))
    if _n_valid == 0:
        # [G3/CF-8] all requested scales out of range: fail loudly
        # instead of returning an all-zero activity map that downstream
        # typing reads as "no luminance edges anywhere".
        raise ValueError(
            f"no valid activity scales in {tuple(scales)!r} for "
            f"bank with {energy_all.shape[1]} sf bands")
    # Centre-surround differences are bandpass responses: they null
    # exactly on a step ridge and peak ±2-3 px either side (node
    # placement reads those flank maxima).  B types pixels, so the
    # peak evidence is assigned back to the ridge neighbourhood with
    # a radius-sqrt(5) disk max-pool (the maps themselves are unchanged
    # measurements; only this assignment is pooled).
    # [Build Z7f audit fix] the 5x5 SQUARE pool bloated stripes and
    # merged distinct ridges along diagonals; a 3x3 square was
    # measured to break centreline typing entirely (flank peaks sit
    # +-2-3 px from the ridge, outside radius 1).  The sqrt(5) disk
    # (21 taps vs the square's 25) keeps the axial bridge the
    # centreline needs while shedding the square's far corners.
    # [Phase B/Addendum-6b] replaced by thin directional assignment
    # along the smoothed response gradient (see
    # _thin_ridge_assign): uphill points at the flank peaks.
    # [Cleanup-4] periodic-field response suppression applies to
    # the POOLED typing map only; the returned `pre` map always
    # stays the RAW centre-surround response.  [Phase 3] the raw
    # ridge-assigned pooled map is ALSO returned so typing can be
    # duplicated unsuppressed (BoundaryLayers.cause_raw /
    # strength_raw): figure's exterior wall cap reads the raw
    # typing, so enabling suppression for display no longer demotes
    # fur MULTI-walls (the measured cat1 IoU 0.542 -> 0.340 flood).
    _grp = _periodic_groups(out, lum01) if periodic_strength > 0 else None
    if _grp is not None:
        _sup = out * np.where(_grp >= int(periodic_min_groups),
                              1.0 - float(periodic_strength), 1.0)
    else:
        _sup = out
    _gs = gaussian_filter(_sup, 2.0, mode="nearest")
    _gy, _gx = np.gradient(_gs)
    _typed = _thin_ridge_assign(_sup, _gx, _gy)
    if _grp is None:
        _raw_pooled = _typed
    else:
        _gs0 = gaussian_filter(out, 2.0, mode="nearest")
        _gy0, _gx0 = np.gradient(_gs0)
        _raw_pooled = _thin_ridge_assign(out, _gx0, _gy0)
    return _typed, out, _raw_pooled, _grp


# [G6] the retired radius-sqrt(5) disk footprint (_RIDGE_POOL,
# [Build Z7f]) was deleted: dead since [Phase B/Addendum-6b]
# replaced the isotropic broadcast with _thin_ridge_assign.
# Recorded here so the name's absence is not mistaken for an
# oversight; the historical measurements live in git history.


def _activity_col_both(opp: np.ndarray,
                       scales: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
    """(pooled, pre-pool) activity_col maps (see _activity_lum_both).
    Exact replica of dense_field's act_col branch (Gaussian-only, no
    bank) -- including [G4/CF-5] normalized-chromaticity planes in
    BOTH implementations (never fix one alone: they must measure the
    same quantity)."""
    h, w = opp.shape[:2]
    bank = _bank(h, w)
    mode = _normaliser()
    out = np.zeros((h, w), np.float64)
    _n_valid = 0
    for isf in scales:
        isf = int(isf)
        if isf < 0 or isf >= int(np.asarray(bank.sf).shape[0]):
            continue
        _n_valid += 1
        sigma = float(bank_sigma(bank, isf))
        pool = float(max(0.8, POOL_FRAC * sigma))
        sc = max(0.6, CENTRE_FRAC * sigma)
        ss = max(1.2, SURROUND_FRAC * sigma)
        act = np.zeros((h, w), np.float64)
        #: [G4/CF-5] normalized chromaticity: divide the signed
        #: opponent planes by LOCAL luminance before the DoG.  The
        #: raw signed DoG fires on pure multiplicative shading
        #: (measured: g_col 0.29-0.34 at s=0.15-0.2 shadow seams,
        #: crossing chroma_thr -> false colour group at cast
        #: shadows); signed/lum is shading-invariant (linear
        #: multiply scales numerator and divisor together), while
        #: hue/material steps still step the normalized planes.
        #: Divisor floored at 0.02 linear lum (~sRGB 39/255).
        #: UNSMOOTHED per-pixel divisor: any smoothing smears the
        #: quotient transition across the seam and dilutes the DoG
        #: step response (measured: brown-on-blue centreline g_col
        #: 0.2488 pool-wide / 0.2472 sigma=1 vs thr 0.25, pre-fix
        #: raw 0.2706); per-pixel signed/lum is piecewise constant
        #: with a clean step, shading-invariant exactly (both
        #: planes scale by s per pixel), and the existing pool
        #: smoothing downstream denoises it.
        _lum_s = np.asarray(opp[:, :, 0], np.float64)
        _den_lum = np.maximum(_lum_s, 0.02)
        for ch in (1, 2):
            signed = np.asarray(opp[:, :, ch], np.float64) / _den_lum
            psigned = gaussian_filter(signed, pool, mode="reflect")
            centre_s = gaussian_filter(psigned, sc, mode="reflect")
            surround_s = gaussian_filter(psigned, ss, mode="reflect")
            mag = gaussian_filter(np.abs(signed), pool, mode="reflect")
            den_mag = gaussian_filter(mag, ss, mode="reflect")
            # [Build Z7g] neutral-chroma noise floor: the colour
            # denominator never drops below _COL_DENOM_FLOOR
            # (normalized-chromaticity units since [G4/CF-5]), so
            # +-1-level JPEG chroma ripples on achromatic surfaces
            # cannot reach chroma_thr.
            _den = np.maximum(_denominator(den_mag, mode),
                              float(_COL_DENOM_FLOOR))
            act = np.maximum(act, np.abs(centre_s - surround_s) / _den)
        out = np.maximum(out, act)
    if _n_valid == 0:
        # [G3/CF-8] see _activity_lum_both.
        raise ValueError(
            f"no valid activity scales in {tuple(scales)!r} for "
            f"bank with {int(np.asarray(bank.sf).shape[0])} sf bands")
    # Same thin ridge assignment as _activity_lum (bandpass null
    # at centre) [Phase B/Addendum-6b]; direction from the
    # smoothed response gradient.
    _gs = gaussian_filter(out, 2.0, mode="nearest")
    _gy, _gx = np.gradient(_gs)
    return _thin_ridge_assign(out, _gx, _gy), out


def _lum01(arr: np.ndarray, is_colour: bool) -> np.ndarray:
    """Feed the luminance cue the same adapted plane dense_field uses
    (planes_from_rgb), normalised to [0,1] like _norm_planes_lum."""
    if is_colour:
        pl = planes_from_rgb(arr, linear_chroma=True)
        if pl is not None and "lum" in pl:
            lum = np.asarray(pl["lum"], np.float64)
        else:  # pragma: no cover - planes_from_rgb fallback path
            lum = np.asarray(opponent_channels(arr, linear_chroma=True)
                             [:, :, 0], np.float64)
    else:
        lum = arr.copy()
    if lum.size and float(lum.max()) > 1.5:
        lum = lum / 255.0
    return np.clip(lum, 0.0, 1.0)


def _shadow_likelihood(lum01: np.ndarray, opp: Optional[np.ndarray],
                       g_lum: np.ndarray, cfg: ConsensusConfig) -> np.ndarray:
    """[Build Z7c] Two-part physical cast-shadow likelihood in [0,1].

    A cast shadow is (to first order) a multiplicative attenuation of
    the same surface: the surface's chromaticity is preserved and the
    luminance is scaled by a locally near-constant factor.  A material
    edge changes the surface itself (hue/chroma change); a textured
    dark material changes luminance non-uniformly along the edge; a
    specular glint is a localised brightening, not a uniform scaling.
    The test therefore scores, at each pixel with a luminance edge:

    * Part 1 — chromaticity ratio preserved across the edge: the
      normalised opponent direction (rg, by)/lum sampled just on the
      light and dark sides must agree in direction and magnitude.
      Achromatic sides (both magnitudes ~0) carry no hue evidence
      and zero Part 1 ([Build Z7f]), so greyscale input yields an
      identically-zero shadow map (availability False, [G3/CF-7]).
    * Part 2 — uniform multiplicative attenuation on the darker side:
      log(lum_dark/lum_light) sampled at several offsets along the
      edge tangent must have low variance (and mean attenuation < 1).

    The score is gated by the activity_lum edge evidence itself
    (clip(g_lum/lum_thr)) so it only ever tags real luminance edges.
    It never modifies any raw map or cause: it is a likelihood tag
    downstream layers may use to down-weight shadow-consistent edges
    (e.g. F's barrier reporting, ownership fusion).
    """
    h, w = lum01.shape
    d = float(cfg.shadow_offset)
    # Luminance must live in the SAME linearization as the opponent
    # planes (rg/by are linear-light): mixing gamma lum with linear
    # chroma corrupts the normalised-chroma magnitude ratio.
    lum_src = np.asarray(opp[:, :, 0], float) if opp is not None else lum01
    L = gaussian_filter(lum_src, 1.0, mode="nearest")
    if opp is not None:
        rg = gaussian_filter(np.asarray(opp[:, :, 1], float), 1.0,
                             mode="nearest")
        by = gaussian_filter(np.asarray(opp[:, :, 2], float), 1.0,
                             mode="nearest")
    else:
        rg = np.zeros_like(L)
        by = np.zeros_like(L)
    # edge normal = uphill direction of log-luminance (toward light side)
    logL = np.log(np.maximum(gaussian_filter(lum_src, 1.5, mode="nearest"),
                             1e-4))
    gy, gx = np.gradient(logL)
    gn = np.hypot(gx, gy)
    gs = np.where(gn > 1e-9, gn, 1.0)
    nx, ny = gx / gs, gy / gs
    tx, ty = -ny, nx
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    def _sample(F, ox, oy):
        return map_coordinates(F, [yy + oy, xx + ox], order=1,
                               mode="nearest")

    eps_l = 1e-3
    # --- Part 1: normalised-chromaticity agreement across the edge
    LA = np.maximum(_sample(L, d * nx, d * ny), eps_l)
    LB = np.maximum(_sample(L, -d * nx, -d * ny), eps_l)
    uAx = _sample(rg, d * nx, d * ny) / LA
    uAy = _sample(by, d * nx, d * ny) / LA
    uBx = _sample(rg, -d * nx, -d * ny) / LB
    uBy = _sample(by, -d * nx, -d * ny) / LB
    mA = np.hypot(uAx, uAy)
    mB = np.hypot(uBx, uBy)
    eps_c = 0.03
    both_achroma = (mA < eps_c) & (mB < eps_c)
    # [Build Z9.5 F18] compute the ACTUAL chroma cosine whenever
    # both sides carry any chroma (mA, mB > 0): defaulting to 1.0
    # when one side sat just below eps_c (0.025 < 0.03 < 0.035)
    # scored opposite hues as perfect agreement.  both_achroma
    # still forces part1 = 0 below (unchanged).
    cos = np.where((mA > 0) & (mB > 0),
                   (uAx * uBx + uAy * uBy) / np.maximum(mA * mB, 1e-12),
                   1.0)
    log_ratio = np.log(np.maximum(mA, 1e-6) / np.maximum(mB, 1e-6))
    part1 = np.clip((cos - 0.7) / 0.3, 0.0, 1.0) \
        * np.clip(1.0 - np.abs(log_ratio) / np.log(2.0), 0.0, 1.0)
    # [Build Z7f audit fix] a neutral (achromatic) edge carries ZERO
    # chromaticity evidence for cast shadow -- normalised chroma is
    # undefined on both sides, so agreement must not read as 1.0.
    # (Previously both_achroma forced part1=1, tagging every plain
    # black/white material step as shadow-consistent.)
    part1 = np.where(both_achroma, 0.0, part1)
    # --- Part 2: uniformity of log-attenuation along the tangent
    logs = []
    for tau in cfg.shadow_tangents:
        tau = float(tau)
        La = np.maximum(_sample(L, d * nx + tau * tx, d * ny + tau * ty),
                        eps_l)
        Lb = np.maximum(_sample(L, -d * nx + tau * tx, -d * ny + tau * ty),
                        eps_l)
        logs.append(np.log(Lb / La))
    logs = np.stack(logs, axis=0)
    var = logs.var(axis=0)
    mean_log = logs.mean(axis=0)
    part2 = np.exp(-var / max(float(cfg.shadow_var_scale), 1e-9)) \
        * np.clip(-mean_log / 0.1, 0.0, 1.0)
    # [Build Z7f audit fix] cap the attenuation to the physical
    # cast-shadow regime: a diffuse shadow rarely darkens below
    # ~0.25x the lit side, so a >20x luminance step along the edge
    # is an albedo/material boundary, not a shadow -- ramp the
    # attenuation evidence out between ratios 0.25 and 0.05 instead
    # of letting clip(-mean_log/0.1) saturate at 1.0 for arbitrarily
    # large steps.
    _att_ramp = np.clip(
        (mean_log - np.log(0.05)) / (np.log(0.25) - np.log(0.05)),
        0.0, 1.0)
    part2 = part2 * _att_ramp
    edge_gate = np.clip(g_lum / max(float(cfg.lum_thr), 1e-9), 0.0, 1.0)
    # [G4/CF-6] the likelihood is already a conjunctive multi-witness
    # product (chromaticity part1 x tangent-uniformity part2 x
    # luminance-edge gate); measured recall on synthetic linear-
    # multiply shadows (s=0.15..0.5, saturated materials) medians
    # 0.66-0.94 at the seam with isolum/material controls at 0 --
    # no further gating applied (probeG4).
    return (edge_gate * part1 * part2).astype(np.float32)


def compute_boundary_layers(image, flow=None, flow_bwd=None, *,
                            cfg: Optional[ConsensusConfig] = None
                            ) -> BoundaryLayers:
    """Typed dense boundary layer for one frame.

    ``image``: (H,W,3) RGB (uint8 0–255 or float) or (H,W) greyscale.
    ``flow``: optional dense (H,W,2) flow in px/frame (fx, fy); when
    None the motion cue abstains (``motion=None``) rather than voting.
    ``flow_bwd``: optional backward flow (current->previous frame);
    when supplied, the motion cue abstains per-pixel where the
    forward/backward pair is inconsistent or the warped target is
    unverifiable at the border ([Phase B/Addendum-6]); when None
    the consistency check itself abstains (legacy behaviour).
    """
    cfg = cfg or ConsensusConfig()
    arr, is_colour = _validate_image(image)
    # [Speedup Step 4] disk layer cache: identical (image, flow,
    # flow_bwd, cfg, defining-code) inputs return the identical
    # BoundaryLayers in milliseconds.  Fail-soft; small frames
    # bypass.  See consensus/layer_cache.py.
    _lc_key = None
    if arr.size >= 4096:
        try:
            from consensus.layer_cache import _MISS as _LC_MISS
            from consensus.layer_cache import array_part as _lc_part
            from consensus.layer_cache import load_pickle as _lc_load
            from consensus.layer_cache import make_key as _lc_keyfn
            import os as _lc_os
            _repo = _lc_os.path.dirname(_lc_os.path.dirname(
                _lc_os.path.abspath(__file__)))
            _lc_key = _lc_keyfn(
                "layers-v1",
                [_lc_part(arr), _lc_part(flow), _lc_part(flow_bwd),
                 repr(cfg)],
                files=[__file__,
                       _lc_os.path.join(_repo, "fixed_features",
                                        "filters.py")])
            _lc_hit = _lc_load("layers", _lc_key)
            if _lc_hit is not _LC_MISS:
                return _lc_hit
        except Exception:
            _lc_key = None
    h, w = arr.shape[:2]
    scales = tuple(int(s) for s in cfg.activity_scales)
    lum01 = _lum01(arr, is_colour)
    g_lum, g_lum_pre, g_lum_raw, _periodic_grp = _activity_lum_both(
        lum01, scales, periodic_strength=float(cfg.periodic_strength),
        periodic_min_groups=int(cfg.periodic_min_groups))
    opp = None
    g_col_pre = None
    if is_colour:
        lab_l = np.asarray(_rgb_to_lab(arr)[0], float)
        opp = opponent_channels(arr, linear_chroma=True)
        g_col, g_col_pre = _activity_col_both(
            np.asarray(opp, np.float64), scales)
    else:
        # [p6ext audit] greyscale L* is CIE L* [0, 100], exactly as
        # the colour branch above -- raw [0, 1] grey kept the
        # texture/edge statistics ~100x too small (the Z7b
        # greyscale texture CAUSE misclassification).
        lab_l = np.asarray(
            _rgb_to_lab(np.repeat(arr[..., None], 3, axis=-1))[0], float)
        g_col = None
    # [Build Z7c] physical shadow tag (never alters causes above).
    shadow = _shadow_likelihood(lum01, opp, g_lum, cfg)

    # texture: two-sided local-std difference at offset d (decoupled
    # from the window sigma).  E = local std of L* is a symmetric bump
    # on a pure luminance step, so E(x+d)-E(x-d) nulls exactly on the
    # shadow centreline (shadows stay luminance_only there), while at
    # a material change (fur vs flat tree/blinds) E itself steps and
    # the difference peaks.  Honest limitation: a narrow texture halo
    # (single-cue, occasionally multi where the luminance flank is
    # also strong) forms a few px either side of strong steps.
    # Offset calibration (Build Z7b, synthetic neutral step): d=2,3
    # upgrade the shadow centreline to multi_cue; d=4 is the smallest
    # offset keeping it luminance_only, d>=5 only widens the halo.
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
    _motion_fb = False
    _motion_valid: Optional[np.ndarray] = None
    if flow is not None:
        fl = _validate_flow(flow, (h, w))
        ms = float(cfg.motion_sigma)
        fx = gaussian_filter(fl[:, :, 0], ms, mode="nearest")
        fy = gaussian_filter(fl[:, :, 1], ms, mode="nearest")
        g_mot = np.sqrt(_grad_mag(fx) ** 2 + _grad_mag(fy) ** 2)
        _motion_valid = np.ones((h, w), bool)  # measured; FB narrows
        if flow_bwd is not None:
            # [Phase B/Addendum-6] FB consistency: sample B at the
            # forward target x+F(x); abstain where the pair does
            # not close (|F+B| > tol), where the target leaves the
            # frame, or lands within the border margin (padded
            # Farneback flow there is unverifiable).
            _motion_fb = True
            _bw = _validate_flow(flow_bwd, (h, w))
            from scipy.ndimage import map_coordinates as _mc
            _yy, _xx = np.mgrid[0:h, 0:w].astype(np.float64)
            _tx = _xx + fl[:, :, 0]
            _ty = _yy + fl[:, :, 1]
            _mg = int(cfg.motion_fb_margin)
            _bad = ((_tx < _mg) | (_tx > (w - 1 - _mg))
                    | (_ty < _mg) | (_ty > (h - 1 - _mg)))
            _bx = _mc(_bw[:, :, 0], [_ty, _tx], order=1,
                      mode="constant", cval=0.0)
            _by = _mc(_bw[:, :, 1], [_ty, _tx], order=1,
                      mode="constant", cval=0.0)
            _res = np.hypot(fl[:, :, 0] + _bx, fl[:, :, 1] + _by)
            _bad |= _res > float(cfg.motion_fb_tol)
            _motion_valid = ~_bad
            g_mot = np.where(_bad, 0.0, g_mot)

    col_hi = (g_col >= cfg.chroma_thr) if g_col is not None \
        else np.zeros((h, w), bool)
    tex_hi = g_tex >= cfg.texture_thr
    mot_hi = (g_mot >= cfg.motion_thr) if g_mot is not None \
        else np.zeros((h, w), bool)
    cap = float(cfg.ratio_cap)

    def _type_maps(g_lum_):
        # Typing with independent cue *groups*: colour and motion are
        # independent physical channels; luminance (activity_lum) and
        # texture (two-sided local-std) are both functionals of the
        # same L* channel, so they form ONE group — counting them as
        # two independent cues would double-count one channel (a
        # material step's energy contrast firing activity_lum is a
        # byproduct of the texture change itself).  multi_cue
        # requires >= 2 groups.  Within the luminance group, texture
        # takes the single label when it fires (material change
        # dominates its energy shadow signature); a pure luminance
        # step stays luminance_only.
        lum_hi = g_lum_ >= cfg.lum_thr
        strength_ = np.clip(g_lum_ / cfg.lum_thr, 0.0, cap).astype(np.float64)
        #: [G3/CF-10] luminance and texture are ONE cue group (same L*
        #: channel -- see _type_maps comment above): within-group
        #: strength is their MAX, not their sum.  Summing double-
        #: counted a single channel's evidence at material steps
        #: (energy contrast firing both terms).  Independent groups
        #: (colour, motion) still add below.
        strength_ = np.maximum(
            strength_, np.clip(g_tex / cfg.texture_thr, 0.0, cap))
        if g_col is not None:
            strength_ += np.clip(g_col / cfg.chroma_thr, 0.0, cap)
        if g_mot is not None:
            strength_ += np.clip(g_mot / cfg.motion_thr, 0.0, cap)
        grp_lumfam = lum_hi | tex_hi
        n_groups = (col_hi.astype(np.int8) + mot_hi.astype(np.int8)
                    + grp_lumfam.astype(np.int8))
        cause_ = np.zeros((h, w), np.int8)
        only_lumfam = grp_lumfam & (n_groups == 1)
        cause_[only_lumfam & tex_hi] = CAUSE_TEXTURE_ONLY
        cause_[only_lumfam & ~tex_hi] = CAUSE_LUMINANCE_ONLY
        cause_[col_hi & (n_groups == 1)] = CAUSE_COLOUR_ONLY
        cause_[mot_hi & (n_groups == 1)] = CAUSE_MOTION_ONLY
        cause_[n_groups >= 2] = CAUSE_MULTI
        return cause_, strength_

    cause, strength = _type_maps(g_lum)
    # [Phase 3] unsuppressed duplicates for wall evidence (only when
    # suppression actually ran; otherwise cause/strength ARE raw).
    if _periodic_grp is not None:
        cause_raw, strength_raw = _type_maps(g_lum_raw)
        periodic_mask = (_periodic_grp
                         >= int(cfg.periodic_min_groups))
    else:
        cause_raw = strength_raw = periodic_mask = None

    _layers_out = BoundaryLayers(
        cause=cause,
        strength=strength.astype(np.float32),
        luminance=g_lum.astype(np.float32),
        colour=None if g_col is None else g_col.astype(np.float32),
        texture=g_tex.astype(np.float32),
        motion=None if g_mot is None else g_mot.astype(np.float32),
        available={"luminance": True, "colour": bool(is_colour),
                   "texture": True, "motion": g_mot is not None,
                   "motion_fb": bool(_motion_fb),
                   #: [G3/CF-7] greyscale shadow likelihood is
                   #: identically zero (part1 zeroed on achromatic
                   #: sides -- see _shadow_likelihood): report the
                   #: cue unavailable instead of True.
                   "shadow": bool(is_colour)},
        shadow=shadow,
        luminance_pre=g_lum_pre.astype(np.float32),
        colour_pre=None if g_col_pre is None
        else g_col_pre.astype(np.float32),
        motion_valid=_motion_valid,
        cause_raw=cause_raw,
        strength_raw=None if strength_raw is None
        else strength_raw.astype(np.float32),
        periodic_mask=periodic_mask,
    )
    if _lc_key is not None:
        try:
            from consensus.layer_cache import save_pickle as _lc_save
            _lc_save("layers", _lc_key, _layers_out)
        except Exception:
            pass
    return _layers_out


def cause_summary(layers: BoundaryLayers) -> Dict[str, int]:
    """Pixel counts per cause code (honest inventory for reports)."""
    counts = {name: 0 for name in CAUSE_NAMES.values()}
    codes, freq = np.unique(layers.cause, return_counts=True)
    for code, n in zip(codes.tolist(), freq.tolist()):
        name = CAUSE_NAMES.get(int(code))
        if name is not None:
            counts[name] = int(n)
    return counts

```

### `consensus/layer_cache.py:1-138`

```python
"""[Speedup Step 4] disk cache for unchanged upstream per-frame inputs.

Caches Farneback flow pairs, BoundaryLayers, and enclosure maps
under /tmp/percept6_layer_cache/ so iterating on figure/seed code
or re-running unp/pro/boff modes loads upstream layers in
milliseconds instead of recomputing them.

Design rules:
- Always on (no perception flag); every cache op is fail-soft --
  any error degrades to a plain recompute with identical results.
- Content-addressed: keys hash the exact input bytes + relevant
  config repr + the defining modules' (size, mtime) tags, so any
  input/config/code change auto-invalidates.  A hit is therefore
  bit-identical to recomputing (verified by tests).
- Writes are atomic (tmp file + os.replace) so parallel mode
  processes sharing the cache cannot corrupt entries.
- Small frames (< 4096 px, i.e. synthetic unit tests) bypass the
  cache entirely: no /tmp litter, no per-call IO overhead there.
"""
from __future__ import annotations

import hashlib
import os
import pickle
from typing import Any, Dict, Iterable, List, Optional, Tuple

_MIN_CACHE_PX = 4096
_MISS = object()


def cache_dir() -> str:
    return os.environ.get("PERCEPT6_LAYER_CACHE_DIR",
                          "/tmp/percept6_layer_cache")


def _file_tag(path: str) -> str:
    try:
        st = os.stat(path)
        return "%s:%d:%d" % (path, st.st_size, st.st_mtime_ns)
    except OSError:
        return "%s:missing" % path


def make_key(tag: str, parts: Iterable[Any],
             files: Iterable[str] = ()) -> str:
    """Content key for one cache entry (see module docstring)."""
    h = hashlib.blake2b(digest_size=20)
    h.update(tag.encode())
    for p in parts:
        if isinstance(p, (bytes, bytearray, memoryview)):
            b = bytes(p)
        else:
            b = str(p).encode()
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    for f in files:
        h.update(_file_tag(f).encode())
    return h.hexdigest()


def _path(tag: str, key: str, ext: str) -> str:
    return os.path.join(cache_dir(), "%s_%s.%s" % (tag, key, ext))


def load_pickle(tag: str, key: str) -> Any:
    """Cached object or the _MISS sentinel (any failure = miss)."""
    try:
        with open(_path(tag, key, "pkl"), "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return _MISS


def save_pickle(tag: str, key: str, obj: Any) -> None:
    try:
        d = cache_dir()
        os.makedirs(d, exist_ok=True)
        path = _path(tag, key, "pkl")
        tmp = "%s.tmp%d" % (path, os.getpid())
        with open(tmp, "wb") as fh:
            pickle.dump(obj, fh, protocol=4)
        os.replace(tmp, path)
    except Exception:
        pass


def load_arrays(tag: str, key: str,
                names: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
    try:
        import numpy as np
        with np.load(_path(tag, key, "npz")) as z:
            return {n: z[n] for n in names}
    except Exception:
        return None


def save_arrays(tag: str, key: str, arrays: Dict[str, Any]) -> None:
    try:
        import numpy as np
        d = cache_dir()
        os.makedirs(d, exist_ok=True)
        path = _path(tag, key, "npz")
        tmp = "%s.tmp%d.npz" % (path, os.getpid())
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except Exception:
        pass


def load_npy(tag: str, key: str):
    try:
        import numpy as np
        return np.load(_path(tag, key, "npy"))
    except Exception:
        return None


def save_npy(tag: str, key: str, arr: Any) -> None:
    try:
        import numpy as np
        d = cache_dir()
        os.makedirs(d, exist_ok=True)
        path = _path(tag, key, "npy")
        tmp = "%s.tmp%d.npy" % (path, os.getpid())
        np.save(tmp, arr)
        os.replace(tmp, path)
    except Exception:
        pass


def array_part(a: Any) -> bytes:
    """Stable bytes fingerprint part for an optional ndarray."""
    if a is None:
        return b"<none>"
    import numpy as np
    aa = np.asarray(a)
    return b"|".join([str(aa.shape).encode(), str(aa.dtype).encode(),
                      aa.tobytes()])

```

### `channels_placemap/placemap_v2_precompute.py:330-380` — def `_rgb_to_lab`

```python
def _rgb_to_lab(rgb: np.ndarray, *, grey_world: bool = False,
                border_illuminant: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sRGB (uint8 / float 0-255 / float 0-1) -> CIELAB (D65), vectorized.

    [Build F3 / #3] Input scale is normalised by the single ``_rgb01``
    helper (integer or float-max>1.5 -> /255; float [0, 1] untouched), so
    a uint8 frame and its float [0, 1] twin produce identical Lab.
    After illuminant gains, linear values above 1.0 (possible where a
    gain > 1 amplifies a bright sample) are kept as-is on the
    ``border_illuminant`` path [Build H]: clipping them saturates a
    gain-dependent (hence view-dependent) pixel set and distorts a*, b*
    asymmetrically between views of one object.  This is deliberately
    NOT a global ``lin /= lin.max()`` rescale either, which would
    multiply every (including unsaturated) pixel by 1/max and shift
    a*, b* exposure-dependently.  [Build F3b doc check] The
    ``grey_world`` branch below keeps its per-pixel ``np.clip(lin, 0, 1)``
    saturation handling -- no peak rescale anywhere.
    [Build L / #14 audit] the asymmetry is intentional and pinned by
    tests/test_m70_frontend_isolation.py: keep both behaviours as-is.
    """
    #: [Commit B/F8] 2-D grayscale guard: a single-channel frame is
    #: replicated to RGB (grey in = grey Lab out, a*=b*=0) instead of
    #: crashing / mis-broadcasting downstream in srgb_to_linear.
    _rgb_in = np.asarray(rgb)
    if _rgb_in.ndim == 2:
        _rgb_in = np.stack([_rgb_in, _rgb_in, _rgb_in], axis=-1)
    a = _rgb01(_rgb_in)
    from fixed_features.filters import M_srgb_to_xyz, srgb_to_linear

    lin = srgb_to_linear(a)
    if grey_world:
        # Illuminant gains act on linear light, not gamma-coded samples.
        means = lin.mean(axis=(0, 1))
        lin = lin * (float(means.mean()) / np.maximum(means, 1e-4))
        lin = np.clip(lin, 0.0, 1.0)
    elif border_illuminant:
        # No global peak rescale: forcing highlights below 1.0 would
        # multiply every channel by k and shift a*, b* by ~k^(1/3).
        # [Build H] NO per-pixel saturation clip after gains: gains are
        # view-dependent (e.g. R x2.8 on a dark blue backdrop), so clipping
        # at 1.0 saturates DIFFERENT pixel sets in different views of the
        # same object -- a view-dependent a*/b* distortion measured on
        # ETH-80 warm pairs.  Linear light > 1 is legitimate radiance
        # (scene-referred); the cube-root Lab branch handles t > 1.
        # Sensor saturation belongs to the image itself, upstream.
        #: [S2.2-4] gains estimated over measurable border pixels
        #: only (per-channel linear clip/shadow rule, same family
        #: as _snr_valid_mask) so a clipped border cannot skew them.
        lin = lin * _border_illuminant_gains(
            lin, valid=_illuminant_valid_mask(lin))
    return _lab_from_linear(lin)
```

### `contours_ownership/chain_flanks.py:130-169` — def `planes_from_rgb`

```python
def planes_from_rgb(rgb: Any, *, linear_chroma: bool = False) -> Optional[Dict[str, Any]]:
    #: [Build L / #13 audit] the ``linear_chroma=False`` default is
    #: DELIBERATE: the lens consumers (lenses/v2.py, lenses/v4.py) and
    #: tests/test_m57_surface_hue.py call this with the default and
    #: were built on gamma-coded opponent channels, while
    #: local_difference._planes passes ``linear_chroma=True``
    #: explicitly.  Flipping the default here would silently change
    #: every lens flank plane; consumers that want linear chroma must
    #: say so (as local_difference does).
    """The front-end planes, from ONE luminance path, for every flank consumer.

    Before this existed, chain geometry came from
    `luminance_adapt(opponent_channels(rgb)[..., 0])` while the flank
    samplers read `compute_opponent_retinex(rgb)['lum_comp']`. Measured
    directly, those two planes differ by up to 0.95 in absolute value
    (retinex mean -0.06 / min -0.53 / max 0.87; adapted mean 0.48 / range
    0.40-0.60). A flank therefore had its contrast measured on a plane the
    chain it belongs to was never derived from.

    Both now use the SAME adapted luminance, so a flank's two samples and
    the contour linking them live on one plane. The opponent channels stay
    raw and signed: `luminance_adapt` is a Weber-regime divisive transform
    defined for luminance, and applying it to a signed red-green axis would
    map it into [0,1) and destroy the sign that ownership is computed from.
    """
    if rgb is None:
        return None
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    from fixed_features.filters import luminance_adapt, opponent_channels
    opp = opponent_channels(a.astype(np.float32), linear_chroma=linear_chroma)
    lum = luminance_adapt(opp[..., 0])
    if np.asarray(lum).ndim != 2 or np.asarray(lum).size == 0:
        return None
    return {"lum": np.asarray(lum, dtype=np.float64),
            "rg": np.asarray(opp[..., 1], dtype=np.float64),
            "by": np.asarray(opp[..., 2], dtype=np.float64)}
```

### `contracts/_text.py:308-308` — const `DENSE_NORMALISER`

```python
DENSE_NORMALISER: str = "local"
```

### `fixed_features/filters.py:417-494` — class `GaborBank`

```python
class GaborBank:
    """V1 Gabor filter bank.

    Hubel & Wiesel 1962; De Valois & De Valois 1988; Jones & Palmer 1987.
    """

    kernels: Any
    theta: Any
    sf: Any
    #: [Speedup Step 2] precomputed per-kernel convolution prep:
    #: (shape_key, {(it,isf,ip): (cv2_kernel|None, fallback_kernel)}).
    #: cv2_kernel is the cropped, flipped, contiguous float32 kernel
    #: ready for cv2.filter2D (odd sizes only); fallback_kernel is
    #: exactly what the legacy _conv2d received (cropped view when
    #: the symmetric-crop condition holds, else the full kernel).
    cropped: Any = field(default=None, repr=False, compare=False)

    @classmethod
    def build_default(cls, scale: float = 1.0):
        """Build the bank. `scale` is _front_end_scale(h, w) of the frame:
        the cycles-per-pixel band is DIVIDED by it so the bank stays tuned to
        the same physical structures at any resolution (1.0 = the 256x256
        reference, i.e. the historical band).

        Note: the top of the band can exceed Nyquist at low resolution; those
        filters simply match nothing. The bank arity (n_sf) is deliberately
        NOT reduced, because signature class names embed it.
        """
        n_theta = P.GABOR_N_THETA
        s = max(float(scale), 1e-6)
        sfs = np.geomspace(P.GABOR_SF_MIN / s, P.GABOR_SF_MAX / s, P.GABOR_N_SF)
        phases = (0.0, math.pi / 2.0)
        specs = []
        max_size = 1
        for isf, sf in enumerate(sfs):
            sx = P.GABOR_SIGMA_X_FRAC / float(sf)
            sy = sx / P.GABOR_ASPECT
            # [FIX 1] With GABOR_KERNEL_SIZE_FROM_MAX_SIGMA on, size uses
            # max(sigma_x, sigma_y) = sigma_y (since GABOR_ASPECT=0.5 makes
            # sy = 2*sx). Otherwise the old behavior uses sigma_x, clipping
            # the bar-length envelope at 1.5 * sigma_y instead of 3 * sigma_y.
            sigma_for_size = max(sx, sy) if P.GABOR_KERNEL_SIZE_FROM_MAX_SIGMA else sx
            size = int(2 * math.ceil(3.0 * sigma_for_size)) + 1
            # [ROUND 11 / O3] GABOR_KERNEL_MAX is the support cap at the
            # 256x256 reference (scale 1.0). At a higher front-end scale the
            # SAME physical support occupies more pixels, so the cap scales
            # with it; a fixed pixel cap truncates the coarsest band at high
            # resolution and the field stops being degree-invariant (same
            # scene, different detections). The cap is kept odd so kernels
            # stay centred. At scale 1.0 this is exactly the old cap.
            cap = int(round(float(P.GABOR_KERNEL_MAX) * max(1.0, s)))
            if cap % 2 == 0:
                cap += 1
            size = min(size, cap)
            if size % 2 == 0:
                size += 1
            max_size = max(max_size, size)
            specs.append((isf, float(sf), sx, sy, size))
        padded = np.zeros(
            (n_theta, len(sfs), 2, max_size, max_size), dtype=np.float32
        )
        for isf, sf, sx, sy, size in specs:
            off = (max_size - size) // 2
            for it in range(n_theta):
                theta = it * math.pi / n_theta
                for ip, phase in enumerate(phases):
                    padded[
                        it, isf, ip, off:off + size, off:off + size
                    ] = _gabor_kernel(theta, sf, phase, sx, sy, size)
        bank = cls(
            kernels=padded,
            theta=np.array(
                [k * math.pi / n_theta for k in range(n_theta)],
                dtype=np.float32,
            ),
            sf=sfs.astype(np.float32),
        )
        return bank
```

### `fixed_features/filters.py:588-622` — def `compute_responses`

```python
def compute_responses(bank, img):
    """Run the whole bank on ONE channel.

    [B.46 adoption] Returns a dict rather than a positional tuple, so
    the ON and OFF results cannot be positionally confused:
    {"simple": (n_theta, n_sf, n_phase, H, W),
     "complex": (n_theta, n_sf, H, W),
     "phase":   (n_theta, n_sf, H, W)}.
    The arrays are byte-identical to the former positional return. The
    key is "complex" (the tree's public name), not the draft
    snippet's "complex_" -- one spelling per array.
    """
    nt, nsf, nph = bank.kernels.shape[:3]
    h, w = img.shape
    simple = np.zeros((nt, nsf, nph, h, w), dtype=np.float32)
    img_arr = np.asarray(img)
    _prep = _bank_prep(bank)
    _fast = _cv2 is not None and img_arr.dtype in (np.float32, np.float64)
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                # [Speedup Step 2] cached cropped/flipped kernels,
                # prepared ONCE per bank (see _prepare_bank_kernels);
                # the convolution itself is numerically the legacy
                # reflect convolution (parity < 1e-5, tests pin it).
                _cv2k, _kc = _prep[(it, isf, ip)]
                if _fast and _cv2k is not None:
                    simple[it, isf, ip] = _cv2.filter2D(
                        img_arr, -1, _cv2k,
                        borderType=_cv2.BORDER_REFLECT)
                else:
                    simple[it, isf, ip] = _conv2d(img, _kc)
    complex_ = np.sqrt(simple[:, :, 0] ** 2 + simple[:, :, 1] ** 2)
    phase = np.arctan2(simple[:, :, 1], simple[:, :, 0])
    return {"simple": simple, "complex": complex_, "phase": phase}
```

### `fixed_features/filters.py:82-106` — def `opponent_channels`

```python
def opponent_channels(rgb, *, linear_chroma: bool = True):
    """Retinal/LGN colour transform.

    Hurvich & Jameson 1957; De Valois 1960; Zeki 1980; Buchsbaum 1980.
    """
    arr = np.asarray(rgb)
    # Luminance is always linear BT.709 before any configured output transfer.
    # The old encoded-chroma readout stays available for frozen experiments.
    lum = linear_grey(arr)
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        rgb3 = arr[..., :3]
        if (rgb3.dtype == np.uint8 or np.issubdtype(rgb3.dtype, np.integer)
                or _max_gt_1p5(rgb3)):
            rgb3 = rgb3.astype(np.float32) / 255.0
        if linear_chroma:
            rgb3 = srgb_to_linear(np.clip(rgb3, 0.0, 1.0))
        r, g, b = rgb3[..., 0], rgb3[..., 1], rgb3[..., 2]
        rg, by = r - g, b - 0.5 * (r + g)
    else:
        # Grayscale (2D or <3 channels): there is no chroma to measure.
        rg = np.zeros_like(lum, dtype=np.float32)
        by = np.zeros_like(lum, dtype=np.float32)
    return np.stack(
        [lum, rg, by], axis=-1
    ).astype(np.float32)
```

### `fixed_features/local_difference.py:69-69` — const `CENTRE_FRAC`

```python
CENTRE_FRAC: float = 0.5
```

### `fixed_features/local_difference.py:126-126` — const `DENOM_FLOOR_FRAC`

```python
DENOM_FLOOR_FRAC: float = 0.5
```

### `fixed_features/local_difference.py:67-67` — const `POOL_FRAC`

```python
POOL_FRAC: float = 0.5
```

### `fixed_features/local_difference.py:70-70` — const `SURROUND_FRAC`

```python
SURROUND_FRAC: float = 1.5
```

### `fixed_features/local_difference.py:572-576` — def `bank_sigma`

```python
def bank_sigma(bank: Any, isf: int) -> float:
    """The sigma, in px, of the bank's filters at one scale index."""
    import contracts._text as P
    sf = float(np.asarray(bank.sf, dtype=float)[int(isf)])
    return float(P.GABOR_SIGMA_X_FRAC / max(sf, 1e-9))
```

### caller `orchestrator/runner.py:2760-2788` (references `compute_boundary_layers`)

```python
            _claimed_t.add(tid3)
            _claimed_n.add(_bn)
        return obs_uv

    # ------------------------------------------------------------- one frame
    def _frame_enc_map(self, arr):
        """[Build Z8d L7] this frame's enclosure map, computed
        once and cached identity-keyed on the frame array (the
        freeze witness and _update_figure_gain share it within
        the frame; a new frame array always misses).  Raw layers
        are never mutated (boundary layers are a fresh read)."""
        _cached = getattr(self, "_enc_cache", None)
        if _cached is not None and _cached[0] is arr:
            return _cached[1]
        from consensus.consensus import compute_boundary_layers
        from enclosure.enclosure import _enclosure_map
        _layers = compute_boundary_layers(arr)
        _enc, _ = _enclosure_map(arr, arr.ndim == 3, _layers,
                                 texture_ridge=True)
        self._enc_cache = (arr, _enc)
        return _enc

    def _freeze_enc_contrast(self, snap):
        """Delegate: see p6ext.freeze_witnesses.freeze_enc_contrast."""
        return freeze_enc_contrast(self._image, self._frame_enc_map, snap)

    def _freeze_fg_motion_frac(self, snap, prev_pos=None, cur_pos=None):
        """Delegate: see p6ext.freeze_witnesses.freeze_fg_motion_frac."""
        return freeze_fg_motion_frac(
```

### caller `orchestrator/runner.py:2832-2860` (references `compute_boundary_layers`)

```python
        # [Part 4] figure gain unconditional; the RW/FB/log-ratio
        # sidecar companions are DELETED (dead/metadata-only or a
        # risky secondary solver -- see figure.py notes).
        # [p6ext audit] drop last frame's static_matched witness up
        # front (before every early return): it is re-added below
        # only when this frame's witnessed points are non-empty --
        # otherwise a stale entry kept reporting a static
        # association that no longer exists.
        _p2d = getattr(self, "_parts2d", None)
        if _p2d is not None:
            _p2d.pop("static_matched:%s" % str(
                getattr(self, "_cur_part_id", "part")), None)
        import cv2
        from channels_placemap.placemap_v2_precompute import _rgb_to_lab
        from consensus.consensus import compute_boundary_layers
        from figure.figure import FigureConfig, SeedFilterConfig, TemporalFigurePersistence, _enclosure_map, belief_present, build_figure, clip_seed_stamp, filter_seed_points, lab_gate_trim, rasterize_depth_order, resolve_store_mask, seeds_from_points, trim_prototype
        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            return None
        h, w = arr.shape[:2]
        prev = getattr(self, "_z7e_prev_image", None)
        flow = flow_bwd = None

        def _to_u8(a):
            # [Build Z7f audit fix] cv2 colour conversion and
            # Farneback require uint8; float frames ([0,1] or
            # [0,255]) cast safely instead of raising/scaling
            # silently.  uint8 input passes through bit-identical.
            a = np.asarray(a)
```

### caller `orchestrator/runner.py:2866-2894` (references `array_part`)

```python
            return np.clip(np.round(af), 0, 255).astype(np.uint8)

        if prev is not None and np.shape(prev) == arr.shape:
            g1 = cv2.cvtColor(_to_u8(arr), cv2.COLOR_RGB2GRAY) \
                if arr.ndim == 3 else _to_u8(arr)
            g0 = cv2.cvtColor(_to_u8(prev), cv2.COLOR_RGB2GRAY) \
                if np.ndim(prev) == 3 else _to_u8(prev)
            # [Speedup Step 4] disk flow cache (content key on the
            # two grey frames; Farneback params are fixed above).
            # Fail-soft: any cache error recomputes identically.
            _flow_hit = None
            _flow_key = None
            if g0.size >= 4096:
                try:
                    from consensus.layer_cache import array_part as _lc_part_f
                    from consensus.layer_cache import load_arrays as _lc_la_f
                    from consensus.layer_cache import make_key as _lc_kf_f
                    _flow_key = _lc_kf_f(
                        "flow-v1",
                        [_lc_part_f(g0), _lc_part_f(g1),
                         "0.5,3,15,3,5,1.2,0"])
                    _flow_hit = _lc_la_f("flow", _flow_key,
                                         ("flow", "flow_bwd"))
                except Exception:
                    _flow_hit = None
                    _flow_key = None
            if _flow_hit is not None:
                flow = _flow_hit["flow"]
                flow_bwd = _flow_hit["flow_bwd"]
```

### caller `scripts/inspect_channels.py:1044-1072` (references `CAUSE_COLOUR_ONLY`)

```python
                             for k in CHANNEL_KINDS[ch]}, cap=120)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p = Path(outdir) / f"t0_vs_tracked_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


# --------------------------------------------------------------- main
def panel_consensus(pm_z4, img, prev_img, verdict, bbox, stats_out,
                    tag, t, outdir):
    """[Build Z7a] dense typed B(x,y) next to the 150-place coverage
    web.  The two objects are DIFFERENT: B is a per-pixel typed
    boundary layer (p6ext.consensus); the web is the sparse PlaceMap
    sampling.  Side-by-side rendering never implies the web IS B."""
    from consensus.consensus import CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY, CAUSE_MOTION_ONLY, CAUSE_MULTI, CAUSE_TEXTURE_ONLY, compute_boundary_layers, cause_summary
    flow = None
    flow_bwd = None
    if prev_img is not None:
        import cv2
        cv2.setNumThreads(1)

        def _gray(im):
            a = np.asarray(im)
            if a.dtype != np.uint8:
                a = np.clip(a, 0, 255).astype(np.uint8)
            return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) \
                if a.ndim == 3 else a

        flow = cv2.calcOpticalFlowFarneback(
```

### caller `scripts/inspect_channels.py:1097-1125` (references `cause_summary`)

```python
    fig, axes = plt.subplots(2, 4, figsize=(19, 10), dpi=170)
    fig.suptitle(
        f"{tag} t={t}: dense typed B(x,y) vs 150-place coverage web — "
        f"two different objects\n"
        f"B = per-pixel typed causes (p6ext.consensus) · web = sparse "
        f"PlaceMap anchors (NOT B) · {_tracked_mode()}", fontsize=13)
    ax = axes[0, 0]
    _base(ax, img, "150-place coverage web (PlaceMap + support)")
    _support_circles(ax, anch, r, alpha=0.16)
    ax.scatter(anch[:, 0], anch[:, 1], s=10, c="white", edgecolors="none")
    _bbox_rect(ax, bbox)
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax = axes[0, 1]
    _base(ax, np.clip(bimg, 0, 1), "dense typed B(x,y)")
    summ = cause_summary(layers)
    _text(ax, "\n".join(f"{k}={v}" for k, v in summ.items() if v))
    ax = axes[0, 2]
    ax.imshow((cause == CAUSE_MULTI).astype(float), cmap="gray",
              vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("multi_cue only (≥2 cues agree)", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[0, 3]
    ax.imshow(np.clip(strength / 3.0, 0, 1), cmap="inferno",
              interpolation="nearest")
    ax.set_title("B strength (summed capped cue ratios)", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    for ax, code, name in (
            (axes[1, 0], CAUSE_LUMINANCE_ONLY, "luminance_only (shadow cand.)"),
            (axes[1, 1], CAUSE_COLOUR_ONLY, "colour_only (reflectance)"),
```

### caller `scripts/eval_figure_iou.py:52-80` (references `compute_boundary_layers`)

```python
repo's copy, so it cannot be scored here until masks exist::

    python scripts/eval_figure_iou.py --dir <balloon_rgb_dir> <balloon_mask_dir> --json bonn_balloon_iou.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from consensus.consensus import compute_boundary_layers
from figure.figure import SeedFilterConfig, TemporalFigurePersistence, build_figure, clip_seed_stamp, filter_seed_points, lab_gate_trim, resolve_store_mask, seeds_from_points, strong_typed_wall
from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from enclosure.enclosure import _enclosure_map


# ----------------------------------------------------------------------
# IoU core (pure functions -- unit tested exactly)
# ----------------------------------------------------------------------
def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-union of two binary masks.  Two empty
    masks score 1.0 (perfect agreement on absence); empty vs
    non-empty scores 0.0."""
    p = np.asarray(pred, bool)
    g = np.asarray(gt, bool)
```

### caller `scripts/eval_figure_iou.py:109-137` (references `compute_boundary_layers`)

```python
    return m > 127


def _sample(field, pts, shape):
    h, w = shape
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return field[ys, xs]


def _run_frame(image, flow, cand_pts, cand_pc, belief_mask, belief_lab,
               enc_min, origins=None, link_radius=None):
    """One F frame through the production seed filter + growth.
    Returns the FigureRegion (abstains honestly on empty seeds)."""
    layers = compute_boundary_layers(image, flow=flow)
    shape = image.shape[:2]
    # [F4/S3] an empty belief mask is belief-ABSENT (runner
    # parity): never pass an empty gating belief.
    if belief_mask is not None and not np.asarray(belief_mask).any():
        belief_mask = None
    kept = np.zeros((0, 2), float)
    finfo = {"reason": "empty_candidates"}
    if cand_pts is not None and len(cand_pts):
        # [Build Z9.5 F16] production parity: the runner's frame
        # enclosure is computed WITH the texture ridge
        # (runner._frame_enc_map); the eval previously used the
        # unridged map, so seed-filter enclosure gating replayed
        # a different F than production.
        enc_map, _ = _enclosure_map(image, image.ndim == 3, layers,
```

### caller `scripts/eval_figure_iou.py:429-457` (references `_bank`)

```python


def make_seed_trace_mode(snaps_by_t, bank, frames_by_t):
    """--trace protocol factory: cold matched-anchor pairs from the
    recorded snapshots (honest regime flags) + temporal persistence."""
    from attention_memory.memory_attention import AttentionConfig, MemoryAttention

    def seed_trace(t, ctx):
        persist = ctx["persist"]
        snap = snaps_by_t.get(t)
        pts_list, pc_list = [], []
        origins = []
        if snap is not None and bank:
            attn = MemoryAttention(AttentionConfig())
            attn._bank = list(bank)
            pr = attn.matched_anchor_pairs(snap)
            if pr is not None and len(pr[0]):
                pts_list.append(pr[0])
                pc_list.append(pr[1])
                origins.append("cold")
        warped = None
        if persist.active and ctx["flow_bwd"] is not None:
            warped = persist.warp_forward(ctx["flow_bwd"])
            if warped is not None and warped.any():
                tp = persist.core_points(warped)
                if len(tp):
                    pts_list.append(tp)
                    pc_list.append(np.full(len(tp), 1.0))
                    origins.append("temporal")
```

### caller `scripts/make_xray_z8b.py:18-46` (references `compute_boundary_layers`)

```python
150-place coverage web (white dots, Panel 7).  par_hard
counters (par_hard_px / par_frontier_vetoes / par_stripped_px)
are aggregated per clip when the trace generation recorded
them (Z8a.1+ traces; earlier traces report 0 with
frames_with_par_report=0)."""
import sys, os, json, pickle, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO); sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2; cv2.setNumThreads(1)
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inspect_channels import load_frames
from consensus.consensus import compute_boundary_layers
from collections import Counter
from enclosure.enclosure import _diffuse_enclosure, _enclosure_map
from channels_placemap.placemap_v2_precompute import _view_precompute

_ap = argparse.ArgumentParser()
_ap.add_argument('--trace-prefix', default='/tmp/z8b_trace_')
_ap.add_argument('--out', default=os.path.join(_REPO, 'docs/verification/xray_z8b'))
_ap.add_argument('--z7h-stats', default=os.path.join(_REPO, 'docs/verification/xray_z7h/stats.json'))
_args = _ap.parse_args()
OUT = _args.out
os.makedirs(OUT, exist_ok=True)
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}
SHEETS = {'cat1': [15,26,28,38,40,52,53,54], 'cat5': [51,236,239],
```

### caller `scripts/make_xray_z8b.py:125-153` (references `compute_boundary_layers`)

```python
    _ce = Counter()
    for _f in figs.values():
        for _k, _v in ((_f.get('seed_info') or {}).get('cue_edges', {}) or {}).items():
            _ce[_k] += int(_v)
    stats[f'cue_edges_{tag}'] = {'edge_totals': dict(_ce),
        'frames_with_any': sum(1 for _f in figs.values()
                               if any(((_f.get('seed_info') or {}).get('cue_edges', {}) or {}).values())),
        'frames': len(figs)}
    # sheets
    for t in SHEETS[tag]:
        f = figs.get(t)
        if f is None:
            print(f'  !! {tag} t{t} no figure'); continue
        img = frames[t]
        lay = compute_boundary_layers(img, flow=flow_of(frames[t-1], img) if t>0 else None)
        enc = f.get('enclosure')
        if enc is None:
            enc, _ = _enclosure_map(img, True, lay)
        enc = np.asarray(enc, float)
        mask = f['mask']; frac = float(mask.mean())
        pl = places.get(t)
        cap = float(np.mean(mask[pl[:,1].astype(int).clip(0,mask.shape[0]-1),
                                 pl[:,0].astype(int).clip(0,mask.shape[1]-1)])) if pl is not None and len(pl) else 0.0
        es = enc_stats(enc, mask if f['abstain_reason'] is None else None)
        si = f['seed_info'] or {}
        pooled = np.asarray(lay.colour, float) if getattr(lay,'colour',None) is not None else np.zeros(mask.shape)
        pre = np.asarray(lay.colour_pre, float) if getattr(lay,'colour_pre',None) is not None else np.zeros(mask.shape)
        # [Build Z7g] share at the ACTIVE threshold tau: fraction
        # of pooled-support pixels (colour >= tau) whose pre-pool
```

### caller `enclosure/enclosure.py:14-42` (references `BoundaryLayers`)

```python

import warnings
from typing import TYPE_CHECKING, Dict, Tuple

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from contours_ownership.chain_flanks import planes_from_rgb
import contracts._text as P
from enclosure.interior_field import _downsample, _edge_magnitude, _normalise_magnitude, _upsample

if TYPE_CHECKING:
    from consensus.consensus import BoundaryLayers


# [Build Z7h] screened-Poisson enclosure constants, dedicated to
# this solver -- deliberately NOT perception.interior_field's
# INTERIOR_EDGE_PENALTY / INTERIOR_ENCLOSURE_SCALE, whose chamfer
# cost/scale semantics they do not share (interior_field itself is
# untouched).  Calibration (synthetics only, probe table in
# docs/verification/xray_z7h/findings.md): at kappa=60, k_lam=36 --
# empty max 0; single-bar behind-region p95 0.000; closed rings
# r6/r15/r28 interior means 0.69/0.83/0.86 with p95-p5 plateau
# spread <= 0.01 and outside max 0.000; off-centre ring flat with
# out mean 0.004 / out p95 0.021; open-C clearly below closed;
# soft rings (e=0.5/0.25) contrasts 0.67/0.49; 3px-gap and
# border-touch rings honest with no cliff; speckle clutter
```

### caller `enclosure/enclosure.py:188-216` (references `BoundaryLayers`)

```python
    # enclosure evidence -- a contour touching the frame edge is
    # indistinguishable from open space there.  Encode can't-tell
    # as the neutral midpoint 0.5 (signed field 0.0): threshold
    # gates calibrated below/above abstain-pass / witness-absent
    # respectively instead of voting "open" (0.0).
    _vf_full = v_free
    if _vf_full.shape != (h, w):
        _vf_full = _upsample(_vf_full, ycen, xcen, h, w)
    enc = np.asarray(enc, np.float64)
    enc[_vf_full >= 0.9] = 0.5
    return enc.astype(np.float32)


def _texture_ridge(arr: np.ndarray,
                     layers: BoundaryLayers) -> np.ndarray:
    """[Build Z8b L6a] high-coherence NMS ridge on ``layers.texture``
    in [0, 1]: texture magnitude (p99.5-normalised) gated by the
    luminance structure-tensor coherence (x1.5 ramp) and thinned to
    local maxima.  Raw ``layers.texture`` is never mutated; this is
    a derived specialist view for the enclosure barrier only.
    Measured: isoluminant stripe ring closes with or without it
    (inside 0.969 raw / 0.971 ridge); uniform tabby field rises to
    mean 0.087 (bounded, no flooding); cat1_t53 enclosure mean
    +0.051 when augmented -- hence the explicit opt-in flag."""
    tex = getattr(layers, "texture", None)
    # [p6ext audit] capture uint8 BEFORE the float cast: a dark
    # uint8 frame (max <= 1) defeated the max > 1.5 heuristic and
    # its luminance ridge was computed on the raw 0-255 scale.
    is_u8 = np.asarray(arr).dtype == np.uint8
```

### caller `enclosure/enclosure.py:302-330` (references `BoundaryLayers`)

```python
    # on a near-flat frame a 2/255 ripple (tex ~0.039, far below
    # the consensus texture threshold 0.7 L*/px) became a 1.0
    # enclosure wall.  Gate at 1/10 of that threshold (0.07).
    _tex_floor = 0.07
    tn = np.where(tex >= _tex_floor,
                  np.clip(tex / max(float(np.percentile(tex, 99.5)),
                                    1e-9), 0.0, 1.0),
                  0.0)
    ridge = tn * np.clip(coh * 1.5, 0.0, 1.0)
    nms = ridge >= _mf(ridge, size=3, mode="nearest") - 1e-12
    return np.where(nms, ridge, 0.0)


def _enclosure_map(arr: np.ndarray, is_colour: bool,
                   layers: BoundaryLayers,
                   texture_ridge: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Dense enclosure from a *normalised* composed barrier (HxW
    retained — never collapsed to a scalar here; see
    :func:`_diffuse_enclosure` for why the diffusion is driven
    directly).  Returns (interior [0,1], signed [-1,1]).

    Barrier = max(luminance edge, chroma edge), each normalised to
    [0,1] against the frame's own noise floor + p90 scale:
    ``_edge_magnitude(lum)`` for luminance, and — colour frames —
    ``_normalise_magnitude`` over the *pre-dilation* ``act_col`` map
    (``layers.colour_pre``; pooled ``layers.colour`` only as a
    pre-Z7d fallback).  The Z7c version fed the pooled act_col map
    clipped to [0,1], bypassing all normalisation: cost flooded and
    the enclosure clipped to 1.0 across ~95% of real frames.
```

### caller `figure/figure.py:94-122` (references `BoundaryLayers`)

```python
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
try:
    import cv2 as _cv2_fig
except Exception:  # pragma: no cover - cv2 is a hard env dependency
    _cv2_fig = None
from scipy.ndimage import (binary_closing, binary_dilation,
                           binary_erosion, binary_fill_holes,
                           distance_transform_edt, gaussian_filter, label,
                           sobel, uniform_filter)

from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from consensus.consensus import CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY, CAUSE_MOTION_ONLY, CAUSE_MULTI, CAUSE_TEXTURE_ONLY, BoundaryLayers
from enclosure.enclosure import _enclosure_map

# cause code -> reporting barrier weight multiplier (luminance down)
_CAUSE_W = {
    CAUSE_MULTI: 1.0,
    CAUSE_COLOUR_ONLY: 0.85,
    CAUSE_TEXTURE_ONLY: 0.85,
    CAUSE_MOTION_ONLY: 0.85,
    CAUSE_LUMINANCE_ONLY: 0.25,
}


@dataclass(frozen=True)
class FigureConfig:
```

### caller `figure/figure.py:359-387` (references `CAUSE_MULTI`)

```python
    unclipped stamps crossing it contaminated banked
    prototypes.  Bisect proof (docs/verification/
    stage1_bisect.md): removing the term at 8c52534 restores
    cat5 t236/t239 to 0.5981/0.5633 (exact borderOFF values);
    with the term they collapse to 0.4330/0.4138.  On the F9
    synthetic the term changed the wall by only 5px -- the
    harm was cumulative through banking on real frames."""
    _cause = np.asarray(layers.cause_raw
                        if getattr(layers, 'cause_raw', None) is not None
                        else layers.cause)
    _strength = np.asarray(
        layers.strength_raw
        if getattr(layers, 'strength_raw', None) is not None
        else layers.strength, float)
    return ((_cause == CAUSE_MULTI)
            | (_cause == CAUSE_TEXTURE_ONLY)) \
        & (_strength >= float(strength_norm))


def lab_gate_trim(mask: np.ndarray, lab_img: Optional[np.ndarray],
                  proto_lab: Optional[np.ndarray], gate: float,
                  seeds_mask: np.ndarray) -> Optional[np.ndarray]:
    """[F4/S2] seed-connected Lab-gate trim of a grown mask:
    components of ``mask & (Lab dist to proto <= gate)`` that
    intersect the seed stamp survive.  Returns None when no
    prototype/lab evidence exists (caller falls back to the
    full mask); an all-False array when evidence exists but no
    seed-connected consistent pixel survives."""
    if proto_lab is None or lab_img is None:
```

### caller `figure/figure.py:910-938` (references `BoundaryLayers`)

```python
    if len(kept_idx) < int(cfg.min_kept_points):
        info["reason"] = "too_few_after_filter"
        return np.zeros((0, 2), float), info
    kept_idx.sort()
    out = surv[np.asarray(kept_idx, int)]
    info["kept"] = int(len(out))
    info["reason"] = "ok"
    # [Build Z8a.1 #5] actual kept seed points for x-ray sheets
    # (reporting only; distinct from the uniform place web).
    info["seed_points"] = [[float(x), float(y)] for x, y in
                           out.astype(np.float64)]
    return out.astype(np.float64), info


def _barrier_weight(layers: BoundaryLayers, cfg: FigureConfig,
                    parallax: Optional[np.ndarray]) -> np.ndarray:
    """Reporting barrier map: per-cause weight x clipped strength,
    parallax added softly.  Used for contour attribution only (see
    module docstring for why barriers are not growth walls).
    [Build Z7c] luminance_only pixels are further down-weighted by
    B's physical shadow likelihood (a shadow-consistent edge is a
    weaker candidate outline), without touching raw measurements."""
    w = np.zeros(layers.cause.shape, np.float64)
    sfac = np.clip(np.asarray(layers.strength, float) / cfg.strength_norm,
                   0.3, 1.0)
    shadow = getattr(layers, "shadow", None)
    for code, cw in _CAUSE_W.items():
        m = layers.cause == code
        if m.any():
```

## Pin tests (index only — bodies live in tests/)

- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_audit_fixes_i.py`: `test_f2_normalise_no_denominator_collapse`, `test_resolve_store_mask_policy`, `test_s6_eval_stamp_clip_real_layers`, `test_s6_runner_source_uses_cause_and_clipped_seeds`, `test_texture_ridge_chroma_dither_immune`
- `tests/test_build_a1_contracts.py`: `test_absent_is_not_clamped_to_zero_in_texture_contrast`, `test_build_graph_mints_nodes_without_binder_edges`, `test_carrier_to_tangent_matches_gabor_bar_axis`, `test_contour_peak_slot_order_and_endpoint_clamping`, `test_curve_complex_template_hits_skip_absent_sequence_slots`, `test_junction_lens_absent_gaps_are_sentinel_and_none`, `test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize`, `test_population_distance_soft_bumps_are_not_uniform_for_small_axes`, `test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius`, `test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys`, `test_wrapped_bin_distance_wraps_before_min`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_t.py`: `test_lk_fb_filter_keeps_tracks_despite_patch_ssd`, `test_repeated_rejection_triggers_reinit`, `test_split_bg_moving_consensus_fallback`, `test_split_bg_static_consensus_preferred`, `test_stage3_scores_never_stack_into_evidence`, `test_track_gray_gain_invariance`, `test_verified_pose_det_positive`, `test_zero_crash_all_abstained_frames`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_dorsal_seam_cut.py`: `test_hinge_link_overrides_seam_cut_for_that_pair_only`, `test_legacy_none_parity`, `test_seam_cut_stops_blind_merge_and_tags_provenance`, `test_seam_cut_validation`, `test_seam_keep_vote_cannot_create_or_remove_links`, `test_singleton_fragment_preserved_only_when_opted_in`, `test_spatial_singleton_fragment_tagged_under_preserve`
- `tests/test_f3_growth.py`: `test_f3_s1_border_witness_depth_cap`, `test_f3_s4_proto_from_eroded_core`, `test_f3_s5a_depth_4conn_diagonal_chain`, `test_f3_s5b_grounded_reset_only`, `test_f3_wall_gate_disputed_only`
- `tests/test_f4_seeds.py`: `test_f4_border_witness_enc_exemption`, `test_f4_s2_lab_gate_trim_seed_connected`, `test_f4_s3_belief_presence_predicate`, `test_f4_s6_clip_seed_stamp`, `test_f4_s7_par_waiver_seed_connected_only`
- `tests/test_h1_actcol_parity.py`: `test_achromatic_ripple_wall_quiet_both`, `test_dark_shadow_chromatic_ripple_contained`, `test_denominator_parity_all_modes`, `test_isoluminant_hue_step_fires_both`, `test_linear_grey_equals_opponent_lum_all_dtypes`, `test_normaliser_modes_agree`, `test_shadow_seam_invariant_in_both`
- `tests/test_h3b_par_enclosure.py`: `test_exterior_par_ridge_still_seals_outside_enclosure`, `test_interior_par_blob_no_longer_stalls_growth_inside_enclosure`
- `tests/test_h5a_actlum_parity.py`: `test_denominator_parity_all_modes`, `test_low_contrast_steps_still_fire_in_both`, `test_two_lsb_step_suppressed_in_dense_map`, `test_wall_ripple_quiet_in_both`, `test_weber_eps_constants_match_and_calibrated`
- `tests/test_i1_strip_par_consistency.py`: `test_corroborated_ridge_blocks_growth_and_strip`, `test_hole_fill_par_px_inside_enclosure_retained`, `test_strip_agrees_with_waiver_growth_no_strip_inside_enclosure`
- `tests/test_i3_enclosure_barrier.py`: `test_clean_control_encloses`, `test_gap_arc_degrades_enclosure`, `test_gap_sector_barrier_is_weak`, `test_striped_closed_annulus_encloses`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m37_mission.py`: `test_b7b_colour_activity_sees_an_isoluminant_edge`, `test_d6_no_shipped_module_imports_the_harness`
- `tests/test_m57_endstop_strength.py`: `test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin`, `test_the_strength_the_lens_reports_is_continuous`, `test_two_sharpnesses_give_different_endstopped_signatures`
- `tests/test_m57_polarity_split.py`: `test_the_on_and_off_halves_are_separated_and_reach_the_class`, `test_the_reading_is_taken_at_the_subpixel_position`, `test_the_two_sides_of_a_stripe_have_opposite_polarity`
- `tests/test_m57_scale_invariance.py`: `test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size`, `test_the_endstopped_flank_length_scales_with_the_frame`, `test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size`
- `tests/test_m57_surface_hue.py`: `test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues`, `test_the_flank_reports_its_own_hue_and_the_hue_step`, `test_the_surface_hue_population_follows_the_measured_hue`
- `tests/test_m57_texture_colour_roles.py`: `test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role`, `test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role`, `test_the_two_roles_carry_their_own_class_and_unit_table`
- `tests/test_m63_d14_elongation_arm.py`: `test_unmeasured_elongation_preserves_peak_with_absent_slot`
- `tests/test_m63_p0_chroma_wiring.py`: `test_chroma_credit_combined_with_luminance`
- `tests/test_m64_phase2_2_chroma_polarity.py`: `test_polarity_uses_rich_summary_before_field`
- `tests/test_m64c_c5_mask_isolation.py`: `test_no_production_module_reads_masks`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_periodic_wall_separation.py`: `test_default_off_exports_none_and_bitidentical`, `test_figure_mask_identical_with_suppression_separated`, `test_isolated_step_untouched`, `test_legacy_layers_without_raw_fallback`, `test_suppressed_exports_raw_bitidentical_to_off`, `test_wall_evidence_raw_equals_off_typed_demoted`
- `tests/test_phaseB_figure.py`: `test_b3_fallback_excludes_neutral_abstain`, `test_disputed_head_admitted_by_enclosure_witness`, `test_disputed_witness_border_abstain_is_neutral`, `test_enclosure_abstains_at_frame_borders`, `test_fb_consistency_abstains_motion`, `test_motion_valid_mask_distinguishes_abstain`, `test_periodic_suppression_synthetic_and_default_off`, `test_phaseD_white_skip_and_stats_flush`, `test_phaseD_xray_harness_titles_axes_white`, `test_thin_ridge_assign_no_isotropic_widening`, `test_wall_blocks_disputed_head`, `test_xray_figure_panel_renders_runner_region`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_speed_cache.py`: `test_cache_roundtrips_and_code_tag_invalidation`, `test_layers_cache_hit_identical`, `test_layers_cache_miss_on_cfg_change`, `test_layers_cache_miss_on_input_change`, `test_small_frames_bypass_cache`
- `tests/test_stage1_fixes.py`: `test_n1_par_strip_connected_removes_ridge_px`, `test_n2_completion_wall_includes_texture_only`, `test_n2_strong_typed_wall_reads_raw_typing`, `test_n4_trim_prototype_fallback`, `test_n7_strength_norm_is_parameterised`
- `tests/test_stage4_fixes.py`: `test_deep_exemption_uses_seed_connected_mask`
- `tests/test_stageB_fixes.py`: `test_m4_1px_centre_does_not_bridge_wall`, `test_m4_centre_inside_pocket_still_anchors`, `test_m4_unclipped_connected_control`, `test_m5_deep_threshold_is_gte_085_everywhere`, `test_m7_deleted_raw_exemption_single_path`
- `tests/test_stageC_fixes.py`: `test_stageC_ds50_cuts_clutter_mass_vs_ds75`, `test_stageC_ds75_default_declared_after_revert`, `test_stageC_ds_toggle_not_stale_cached`
- `tests/test_stageE_contracts.py`: `test_e1_rank_cost_orders_by_gaussian_nll_not_proximity`, `test_e2_kernel_distance_bounded`, `test_e2_sigma_band_and_logdet_band`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z7a_consensus.py`: `test_consensus_bitwise_deterministic`, `test_eval_script_pins_cv2_single_thread`, `test_flat_frame_is_honest_zero`, `test_greyscale_abstains_on_colour`, `test_interior_reflectance_stripe_preserved_in_B`, `test_isoluminant_colour_only_preserved`, `test_motion_only_observable_and_honest_abstention`, `test_multi_cue_stronger_than_single_cue`, `test_shadow_not_upgraded_at_centreline`, `test_texture_only_at_matched_mean_and_hue`, `test_typed_errors_only`, `test_unscorable_anchor_weak_keyframe_abstains_not_relaxes`, `test_unseen_object_typed_ring_empty_interior`
- `tests/test_z7b_figure.py`: `test_abstain_band_borderline_and_default_off`, `test_activity_col_isoluminant_centreline`, `test_brown_on_blue_silhouette_typed_at_centreline`, `test_figure_unites_moving_head_still_torso`, `test_flat_empty_honest_abstention_and_typed_errors`, `test_flat_field_all_none_and_motion_abstains`, `test_greyscale_figure_seals_step`, `test_interior_stripe_filled_in_f_preserved_in_b`, `test_parallax_seals_and_abstains_honestly`, `test_place_capture_and_bbox`, `test_same_colour_different_texture_separates`, `test_shadow_centreline_is_luminance_only`
- `tests/test_z7c_reconcile.py`: `test_abstain_band_borderline_z7c`, `test_act_col_brown_on_blue_and_isoluminant`, `test_depth_order_near_is_not_figure`, `test_interior_field_dense_act_col_barrier`, `test_moving_head_still_torso_united_stripe_in_f_not_b`, `test_noncat_object_and_empty_scene_abstention`, `test_parallax_unobservable_and_invalid_inputs_abstain`, `test_shadow_hue_change_fails_part1`, `test_shadow_pure_cast_shadow_passes_both_parts`, `test_shadow_specular_highlight_and_flat`, `test_shadow_textured_dark_material_fails_part2`
- `tests/test_z7d_enclosure_seeding.py`: `test_filter_seed_points_appearance_gate_and_abstentions`, `test_filter_seed_points_enclosure_gate_stops_poisoned_belief`, `test_filter_seed_points_rejects_off_object_distractors`, `test_fuse_gain_no_flood_when_consistency_negative`, `test_fuse_gain_vectorised_matches_scalar_reference`, `test_near_not_figure_regression`, `test_shadow_two_part_regressions`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z7h_fixes.py`: `test_build_figure_precomputed_enclosure_bit_parity`, `test_colour_prototype_requires_two_valid_rows`, `test_runner_enclosure_exactly_once`, `test_screened_poisson_probe_table`, `test_temporal_validation_empty_clears_prob_and_ownership`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8b_phase2a.py`: `test_l2b_moving_disk_sealed_same_appearance`, `test_l2b_moving_tail_same_fur_not_sliced`, `test_l4_cast_shadow_allowance_crosses_when_lstd_ablated`, `test_l4_neutral_and_material_steps_stay_sealed`, `test_l4_smooth_ramp_walks_with_widened_drift`, `test_l5a_ramp_and_step_own_side_not_vetoed`, `test_l6a_ridge_flag_augments_without_flooding`, `test_l8_stays_unwired_after_flood_measurement`, `test_raw_specialist_maps_unmodified_by_build_figure`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
