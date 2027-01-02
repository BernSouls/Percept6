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
    # [Stage D1] Lab chroma magnitude floor for hue-direction
    # evidence (mirrors figure.py shade_dir_cmin).
    hue_cmin: float = 5.0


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
    # [Stage D1] read-only hue-pair fields (NO gating change):
    # per-pixel max over horizontal/vertical flank pairs (offset
    # = texture_offset) of the Lab unit-chroma-direction distance
    # |du| where BOTH flanks carry chroma >= hue_cmin, and the
    # paired min-side chroma magnitude.  Zero where either flank
    # is low-chroma (abstain: white/grey/dark-safe).  Conventions
    # mirror figure.py's direction witnesses (shade_dir_cmin=5.0,
    # |du| bounds 0.12 shadow-step / 0.25 drift).  None for
    # greyscale input.  Raw specialist maps and cause typing are
    # untouched; consumers may read these for veto evidence.
    hue_disagree: Optional[np.ndarray] = None
    chroma_pair_strength: Optional[np.ndarray] = None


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


def _hue_pair_fields(arr: np.ndarray, cfg: ConsensusConfig,
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """[Stage D1] (hue_disagree, chroma_pair_strength) from Lab.

    Flank pairs at +-texture_offset along both axes (edge-padded).
    Per axis: both flanks chroma >= hue_cmin -> du = |u1-u2| on
    unit Lab chroma directions, strength = min(C1, C2); else both
    zero (low chroma on either side abstains -- white/grey/dark
    safe).  Fields are the per-axis maxima.  Read-only export:
    nothing downstream gates on these yet (Stage D2 candidate).
    """
    _lab = _rgb_to_lab(arr)
    a = gaussian_filter(np.asarray(_lab[1], float), 1.0, mode="nearest")
    b = gaussian_filter(np.asarray(_lab[2], float), 1.0, mode="nearest")
    h, w = a.shape
    cmag = np.hypot(a, b)
    safe = np.maximum(cmag, 1e-9)
    ua = np.where(cmag > 1e-9, a / safe, 0.0)
    ub = np.where(cmag > 1e-9, b / safe, 0.0)
    cmin = float(cfg.hue_cmin)
    d = max(1, int(cfg.texture_offset))

    def _pair(c1, c2, ua1, ua2, ub1, ub2):
        both = (c1 >= cmin) & (c2 >= cmin)
        du = np.where(both, np.hypot(ua1 - ua2, ub1 - ub2), 0.0)
        st = np.where(both, np.minimum(c1, c2), 0.0)
        return du, st

    def _shift(F, dy, dx):
        return np.pad(F, d, mode="edge")[d + dy:d + dy + h,
                                        d + dx:d + dx + w]

    du_x, st_x = _pair(_shift(cmag, 0, -d), _shift(cmag, 0, d),
                       _shift(ua, 0, -d), _shift(ua, 0, d),
                       _shift(ub, 0, -d), _shift(ub, 0, d))
    du_y, st_y = _pair(_shift(cmag, -d, 0), _shift(cmag, d, 0),
                       _shift(ua, -d, 0), _shift(ua, d, 0),
                       _shift(ub, -d, 0), _shift(ub, d, 0))
    # [Stage2 fix] winning-axis selection: du and strength must
    # come from the SAME flank pair.  Independent maxima let a
    # noisy low-chroma x-flip (du large, strength ~cmin) pair
    # with a vivid same-hue y strength, fabricating strong
    # veto evidence no single pair supports.
    _use_x = du_x >= du_y
    return (np.where(_use_x, du_x, du_y).astype(np.float32),
            np.where(_use_x, st_x, st_y).astype(np.float32))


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

    # [Stage D1] read-only hue-pair export (colour frames only;
    # greyscale carries no hue evidence -> None, abstain).
    if is_colour:
        _hue_disagree, _chroma_pair_strength = _hue_pair_fields(arr, cfg)
    else:
        _hue_disagree = _chroma_pair_strength = None

    return BoundaryLayers(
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
                   "shadow": bool(is_colour),
                   "hue_disagree": bool(is_colour)},
        shadow=shadow,
        luminance_pre=g_lum_pre.astype(np.float32),
        colour_pre=None if g_col_pre is None
        else g_col_pre.astype(np.float32),
        motion_valid=_motion_valid,
        cause_raw=cause_raw,
        strength_raw=None if strength_raw is None
        else strength_raw.astype(np.float32),
        periodic_mask=periodic_mask,
        hue_disagree=_hue_disagree,
        chroma_pair_strength=_chroma_pair_strength,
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
