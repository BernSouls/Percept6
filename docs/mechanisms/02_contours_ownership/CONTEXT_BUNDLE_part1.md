# CONTEXT BUNDLE — 02_contours_ownership

HEAD: 7deb3e7a18f2343fedaa970f49ac4f18b051b671  (commit date 2027-01-02)

## Owned files (primary ownership)

- `contours_ownership/__init__.py` (0 lines)
- `contours_ownership/chain_flanks.py` (664 lines)
- `contours_ownership/chain_formation.py` (2598 lines)
- `contours_ownership/chain_polylines.py` (656 lines)
- `contours_ownership/complex_links.py` (270 lines)
- `contours_ownership/contour_field.py` (1958 lines)
- `contours_ownership/contour_peak.py` (332 lines)
- `contours_ownership/contour_structure.py` (665 lines)
- `contours_ownership/depth.py` (280 lines)
- `contours_ownership/fragment_ownership.py` (885 lines)
- `contours_ownership/ownership.py` (268 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:contours_ownership/__init__.py`
- block 3: `owned:contours_ownership/chain_flanks.py`
- block 4: `owned:contours_ownership/chain_formation.py`
- block 5: `owned:contours_ownership/chain_polylines.py`
- block 6: `owned:contours_ownership/complex_links.py`
- block 7: `owned:contours_ownership/contour_field.py`
- block 8: `owned:contours_ownership/contour_peak.py`
- block 9: `owned:contours_ownership/contour_structure.py`
- block 10: `owned:contours_ownership/depth.py`
- block 11: `owned:contours_ownership/fragment_ownership.py`
- block 12: `owned:contours_ownership/ownership.py`
- block 13: `ext:contours_ownership/polar.py:_angle_diff`
- block 14: `ext:contours_ownership/polar.py:_axial_angle_diff`
- block 15: `ext:contours_ownership/polar.py:_axial_wrap_sf`
- block 16: `ext:contours_ownership/polar.py:signed_menger`
- block 17: `ext:contracts/_text.py:AF_GAIN`
- block 18: `ext:contracts/_text.py:AF_LONGITUDINAL_MULT`
- block 19: `ext:contracts/_text.py:AF_MAX_DELTA_THETA`
- block 20: `ext:contracts/_text.py:AF_PERP_FRAC`
- block 21: `ext:contracts/_text.py:AF_SIGMA_THETA`
- block 22: `ext:contracts/_text.py:BOUNDARY_CIRCULARITY_RADIAL`
- block 23: `ext:contracts/_text.py:BO_CALIBRATION_INTERCEPT`
- block 24: `ext:contracts/_text.py:BO_CALIBRATION_SLOPE`
- block 25: `ext:contracts/_text.py:BO_CONSENSUS_WINDOW_FRAC`
- block 26: `ext:contracts/_text.py:BO_CORNER_FLIP_MIN_TURN`
- block 27: `ext:contracts/_text.py:BO_LOGODDS_WEIGHTS`
- block 28: `ext:contracts/_text.py:BO_PARTNER_EXCLUDE_NEIGHBOURS`
- block 29: `ext:contracts/_text.py:BO_PARTNER_RADIUS_SCALE`
- block 30: `ext:contracts/_text.py:BO_SURROUND_PROBES`
- block 31: `ext:contracts/_text.py:CHAIN_MIN_POLYLINE`
- block 32: `ext:contracts/_text.py:COCIRCULAR_WEIGHT`
- block 33: `ext:contracts/_text.py:COCIRCULAR_WIDE_SIGMA_FRAC`
- block 34: `ext:contracts/_text.py:CONTOUR_COS_POWER`
- block 35: `ext:contracts/_text.py:CONTOUR_INTERIOR_PERCENTILE`
- block 36: `ext:contracts/_text.py:CONTOUR_MAX_SEEDS`
- block 37: `ext:contracts/_text.py:CONTOUR_MAX_TRACING_STEPS`
- block 38: `ext:contracts/_text.py:CONTOUR_MIN_ABS_STRENGTH`
- block 39: `ext:contracts/_text.py:CONTOUR_MIN_LENGTH`
- block 40: `ext:contracts/_text.py:CONTOUR_PEAK_COHERENCE_CLIP`
- block 41: `ext:contracts/_text.py:CONTOUR_PEAK_STRENGTH_CLIP`
- block 42: `ext:contracts/_text.py:CONTOUR_SIGMA_DIST`
- block 43: `ext:contracts/_text.py:CONTOUR_SIGMA_THETA`
- block 44: `ext:contracts/_text.py:CONTOUR_STRENGTH_THRESHOLD`
- block 45: `ext:contracts/_text.py:CURVATURE_MAX_RADIUS_FRAC`
- block 46: `ext:contracts/_text.py:DIVISIVE_ANISO_POOL_RADIUS`
- block 47: `ext:contracts/_text.py:DIVISIVE_POOL_SIGMA`
- block 48: `ext:contracts/_text.py:DIVISIVE_SIGMA`
- block 49: `ext:contracts/_text.py:DIVISIVE_SIGMA_SF`
- block 50: `ext:contracts/_text.py:DIVISIVE_SIGMA_THETA`
- block 51: `ext:contracts/_text.py:DIVISIVE_W_CROSS`
- block 52: `ext:contracts/_text.py:DIVISIVE_W_SPATIAL`
- block 53: `ext:contracts/_text.py:ENDSTOP_ENERGY_FRAC`
- block 54: `ext:contracts/_text.py:ENDSTOP_ENERGY_K`
- block 55: `ext:contracts/_text.py:ENDSTOP_EPS_Q`
- block 56: `ext:contracts/_text.py:ENDSTOP_FLANK_KAPPA`
- block 57: `ext:contracts/_text.py:ENDSTOP_MAX_RADIUS_FRAC`
- block 58: `ext:contracts/_text.py:ENDSTOP_NMS_MULT`
- block 59: `ext:contracts/_text.py:ENDSTOP_RIM_FRAC`
- block 60: `ext:contracts/_text.py:FE_SUBPIXEL_PEAK_POS`
- block 61: `ext:contracts/_text.py:FFT_KERNEL_THRESHOLD`
- block 62: `ext:contracts/_text.py:FIELD_DIVISIVE_THETA_SELECTIVE`
- block 63: `ext:contracts/_text.py:FIELD_THREADS`
- block 64: `ext:contracts/_text.py:FRONT_END_REF_DIAGONAL_PX`
- block 65: `ext:contracts/_text.py:GABOR_ASPECT`
- block 66: `ext:contracts/_text.py:GABOR_KERNEL_MAX`
- block 67: `ext:contracts/_text.py:GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`
- block 68: `ext:contracts/_text.py:GABOR_N_SF`
- block 69: `ext:contracts/_text.py:GABOR_N_THETA`
- block 70: `ext:contracts/_text.py:GABOR_SF_MAX`
- block 71: `ext:contracts/_text.py:GABOR_SF_MIN`
- block 72: `ext:contracts/_text.py:GABOR_SIGMA_X_FRAC`
- block 73: `ext:contracts/_text.py:INTERIOR_PROBE_PX`
- block 74: `ext:contracts/_text.py:OCCLUSION_MIN_CONFIDENCE`
- block 75: `ext:contracts/_text.py:PEAK_ANCHOR_BASE`
- block 76: `ext:contracts/_text.py:PEAK_MIN_INTEGRATION_ABS`
- block 77: `ext:contracts/_text.py:PEAK_MIN_INTEGRATION_FRAC`
- block 78: `ext:contracts/_text.py:PEAK_RIDGE_SPACING_FRAC`
- block 79: `ext:contracts/_text.py:T_JUNCTION_MAX_GAP`
- block 80: `ext:contracts/_text.py:T_JUNCTION_MAX_PERP_DEV`
- block 81: `ext:contracts/_text.py:T_JUNCTION_MIN_FOREIGN_ARC`
- block 82: `ext:contracts/hashing.py:_detection_sort_key`
- block 83: `ext:contracts/hashing.py:clamp`
- block 84: `ext:contracts/hashing.py:serialize_value`
- block 85: `ext:contracts/population.py:soft_bump_bins`
- block 86: `ext:contracts/registries.py:CONTOUR_PEAK_STRENGTH_Z_SCALE`
- block 87: `ext:contracts/registries.py:population_axis`
- block 88: `ext:contracts/types.py:Detection`
- block 89: `ext:contracts/types.py:TypedSignature`
- block 90: `ext:enclosure/interior_field.py:interior_field_for`
- block 91: `ext:enclosure/interior_field.py:ownership_from_enclosure`
- block 92: `ext:fixed_features/filters.py:GaborBank`
- block 93: `ext:fixed_features/filters.py:compute_responses`
- block 94: `ext:fixed_features/filters.py:luminance_adapt`
- block 95: `ext:fixed_features/filters.py:opponent_channels`
- block 96: `ext:fixed_features/noise_floor.py:measured_floor`
- block 97: `caller:consensus/consensus.py:3`
- block 98: `caller:consensus/consensus.py:69`
- block 99: `caller:consensus/consensus.py:238`
- block 100: `caller:enclosure/enclosure.py:9`
- block 101: `caller:enclosure/enclosure.py:227`
- block 102: `caller:enclosure/enclosure.py:319`
- block 103: `caller:fixed_features/chain_lens.py:1`
- block 104: `caller:fixed_features/chain_lens.py:34`
- block 105: `caller:fixed_features/chain_lens.py:120`
- block 106: `caller:fixed_features/corner_lens.py:25`
- block 107: `caller:fixed_features/corner_lens.py:176`
- block 108: `caller:fixed_features/derived_base.py:133`
- block 109: `caller:fixed_features/derived_common.py:1`
- block 110: `caller:fixed_features/derived_common.py:837`
- block 111: `caller:fixed_features/derived_common.py:1029`
- block 112: `caller:fixed_features/keypoints.py:52`
- block 113: `caller:fixed_features/keypoints.py:804`
- block 114: `caller:fixed_features/local_difference.py:189`
- block 115: `caller:fixed_features/local_difference.py:332`
- block 116: `caller:fixed_features/local_difference.py:541`
- block 117: `caller:fixed_features/observation_2d.py:9`
- block 118: `caller:fixed_features/observation_2d.py:297`
- block 119: `caller:fixed_features/observation_2d.py:357`
- block 120: `caller:fixed_features/peak_lens.py:1`
- block 121: `caller:fixed_features/peak_lens.py:32`
- block 122: `caller:fixed_features/peak_lens.py:97`
- block 123: `caller:fixed_features/v2.py:6`
- block 124: `caller:fixed_features/v2.py:136`
- block 125: `caller:fixed_features/v2.py:275`
- block 126: `caller:fixed_features/v4.py:15`
- block 127: `caller:fixed_features/v4.py:514`
- block 128: `caller:fixed_features/v4.py:575`
- block 129: `__PINS__`

### `contours_ownership/__init__.py:1-0`

```python

```

### `contours_ownership/chain_flanks.py:1-664`

```python
"""perception/chain_flanks.py -- [Slice 2] Per-member flank fields on chains.

W1's identity-carrying lenses (BorderOwnership, Color, Texture, Boundary)
used to be keyed by SEGMENTER region anchors. Slice 0b proved that pathway
is empty on this tree (`entity_indices` is 0 on every image), and Slice 0c
showed the consequence: Surface emitted 8 detections that collapsed to 3
signatures because its material slots were driven by inputs keyed to
anchors that no detection shares.

This module re-keys those descriptors to CHAIN membership instead. For every
chain member it looks at both flanks of the local contour direction:

    offset = PERPENDICULAR_SCALE * median_wavelength      (scale-free)
    left flank  = centre - offset * ( -dy,  dx) / |d|
    right flank = centre + offset * ( -dy,  dx) / |d|

[Build F3 / #15 left-right convention -- READ BEFORE COMPARING SIGNS]
Image coordinates have y pointing DOWN.  With travel direction
d = (dx, dy), the rotated normal n = (-dy, dx)/|d| points to the VISUAL
RIGHT of travel on screen (e.g. eastward travel: n = (0, +1) = downward
on screen).  ``perpendicular_offsets`` therefore returns the "left"
flank at ``centre - n * offset`` (visual left of travel) and the "right"
flank at ``centre + n * offset``.  This is the OPPOSITE side-labelling
from ``perception/fragment_ownership.py``, whose `normal` IS +n (its
"left" follows the mathematical y-up convention, so on screen it points
visual-right) and whose signed ownership is + when the owner lies on
the +n side.  The two modules' left/right (+/-) signs are therefore
negations of each other for the same physical side; neither is moved,
because flank slot signs and ownership signs are pinned by stored
signatures downstream.  Convert explicitly at any boundary between
them: flank_left == fragment_ownership(-normal side) == ownership < 0
for that side.

Each flank yields (luminance, opponent) sampled from the channels the front
end already computed. Ownership is then the signed difference of flank
statistics -- which side is "figure" is decided by the data, not by an
arbitrary label, and a chain with no flanks yields nothing rather than a
constant.

Neural analogue
---------------
Border-ownership (V2) is computed from texture/color/luminance contrast
ACROSS a boundary, not from the boundary alone: a contour owns the side
that is coherent with the figure. Sampling both flanks at an offset
proportional to the local spatial-frequency wavelength is the same
comparison at the scale the contour itself lives on.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import contracts._text as P

# [C1][FIX-1] content-hash-keyed LRU for _tb_orient_energy, keyed by
# the CONTENT of the luminance plane -- never id(lum) (an array's id
# is reused after free, and its bytes can change under the same id).
# The key hashes the FULL plane bytes (blake2b over arr.tobytes()):
# the C1 draft sampled flat[::step] (~4KB, ~1% of a 320x180 float64
# plane), so edits anywhere in the unsampled 99% silently returned
# stale Gabor energy.  Full hashing is still sub-ms per call.
# Bounded to 4 entries; eviction is least-recently-used.
_TB_ENERGY_CACHE: Dict[Any, Any] = {}
_TB_CACHE_MAX = 4


def _tb_cache_key(lum_plane: np.ndarray, image_shape: Tuple[int, int],
                  wavelength_px: float) -> Any:
    arr = np.asarray(lum_plane)
    import hashlib as _hashlib
    digest = _hashlib.blake2b(arr.tobytes(), digest_size=16).digest()
    # [A1/CO-R4] image_shape keys the cache too: _tb_bank builds the
    # Gabor bank from _front_end_scale(image_shape), so identical
    # plane bytes under a different declared shape must not collide.
    return ((arr.shape, arr.dtype.str, float(wavelength_px),
             tuple(image_shape)), digest)

# perpendicular offset as a multiple of the median wavelength. Using the
# wavelength keeps the flank separation matched to the contour's own scale
# instead of a fixed pixel count, which would either cross into the
# neighbouring contour at fine scales or sample flat background at coarse.
PERPENDICULAR_SCALE = 0.5

# a flank sample is discarded when it lands outside the plane, rather than
# clamped to the border pixel: a clamped sample is systematically biased
# toward whatever the edge happens to be, which is exactly the artefact this
# measurement is meant to avoid.
FLANK_OUT_OF_BOUNDS = None


def perpendicular_offsets(pts: List[Tuple[float, float]],
                          scale_px: float,
                          closed: bool = False
                          ) -> List[Optional[Tuple[float, float, float, float]]]:
    """Per-vertex (lx, ly, rx, ry) flank centres, or None per degenerate vertex.

    Vertex i's contour direction is the vector from vertex i-1 to vertex i+1
    (a central difference on closed walks, or a one-sided difference clamped
    to the walk's ends on open chains, so open endpoints do not wrap across
    the chord from one end of the chain to the other). If that chord is zero
    -- a repeated point -- the vertex yields None and is skipped rather than
    assigned a fabricated normal.
    """
    n = len(pts)
    if n < 2:
        return [None] * n
    out: List[Optional[Tuple[float, float, float, float]]] = []
    for i in range(n):
        if closed:
            ip = (i - 1) % n
            in_ = (i + 1) % n
        else:
            ip = max(0, i - 1)
            in_ = min(n - 1, i + 1)
        dx = pts[in_][0] - pts[ip][0]
        dy = pts[in_][1] - pts[ip][1]
        mag = math.hypot(dx, dy)
        if mag < 1e-9:
            out.append(None)
            continue
        # normal to the contour direction, unit length
        nx, ny = -dy / mag, dx / mag
        cx, cy = pts[i]
        out.append((cx - nx * scale_px, cy - ny * scale_px,
                    cx + nx * scale_px, cy + ny * scale_px))
    return out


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


class ChannelSampler:
    """Nearest-pixel sampling of the channels that already exist.

    `channels` is the dict from `compute_opponent_retinex`-style extraction:
    a luminance plane plus opponent planes. Sampling is nearest-pixel with
    strict bounds: outside the plane yields FLANK_OUT_OF_BOUNDS so the caller
    can skip the flank instead of reading a border pixel.
    """

    def __init__(self, channels: Optional[Dict[str, Any]],
                 image_shape: Optional[Tuple[int, int]] = None):
        self.lum = None
        self.opp = None
        self.h = self.w = 0
        if channels:
            # planes_from_rgb layout first (lum / rg / by); then the
            # compute_opponent_retinex layout (lum_comp / rg_comp / by_comp)
            # so an older caller still resolves.
            for k in ('lum', 'luminance', 'lum_comp'):
                arr = np.asarray(channels.get(k, []), dtype=np.float64)
                if arr.ndim >= 2 and arr.size:
                    self.lum = arr
                    self.h, self.w = arr.shape[0], arr.shape[1]
                    break
            a = np.asarray(channels.get('rg',
                                        channels.get('rg_comp', [])),
                           dtype=np.float64)
            b = np.asarray(channels.get('by',
                                        channels.get('by_comp', [])),
                           dtype=np.float64)
            if (a.ndim >= 2 and a.size and b.ndim >= 2 and b.size
                    and a.shape == b.shape):
                self.opp = np.stack([a, b], axis=-1)
            else:
                o = channels.get('opponent')
                if o is None:
                    o = channels.get('opp')
                if o is not None:
                    o = np.asarray(o, dtype=np.float64)
                    if o.ndim == 3 and o.size:
                        self.opp = o
            # [B3] VALIDATE SHAPES: an opponent plane whose spatial shape
            # disagrees with the luminance plane must never be sampled
            # through the luminance bounds (out-of-range reads raised, or
            # read the wrong pixel).  Drop it: the sampler then reports
            # the luminance-only reading and chroma abstains downstream.
            if self.opp is not None and self.lum is not None:
                if tuple(self.opp.shape[:2]) != (self.h, self.w):
                    self.opp = None
        if self.lum is None and image_shape is not None:
            self.h, self.w = int(image_shape[0]), int(image_shape[1])

    def _px(self, plane, x: float, y: float) -> Optional[float]:
        if plane is None or not self.h or not self.w:
            return None
        xi = int(round(x))
        yi = int(round(y))
        if xi < 0 or yi < 0 or xi >= self.w or yi >= self.h:
            return FLANK_OUT_OF_BOUNDS
        v = float(plane[yi, xi])
        return v if math.isfinite(v) else None

    def sample(self, x: float, y: float) -> Optional[Tuple[float, float, float]]:
        """(lum, o0, o1) at (x, y), or None when out of bounds."""
        if self.lum is None:
            return None
        l = self._px(self.lum, x, y)
        if l is None:
            return None
        if self.opp is not None:
            a = self._px(self.opp[..., 0], x, y)
            b = self._px(self.opp[..., 1], x, y)
            # [B3] an opponent plane EXISTS but this sample is out of
            # bounds or non-finite: the member is DROPPED (None), never
            # zero-filled -- a fabricated 0.0 opponent pair reads as a
            # measured achromatic flank that was never measured.
            if a is None or b is None:
                return None
            return (l, a, b)
        return (l, 0.0, 0.0)


# =============================================================================================
# [M57 / B3.3] THE TEXTURE FLANK PROBE
# =============================================================================================
# `ChannelSampler` above answers "what COLOUR and LUMINANCE are at this point".  A texture
# boundary is not a colour question: it is a change in the ORIENTATION and SPATIAL-FREQUENCY
# structure of the pattern across the boundary (Bergen & Adelson 1988; Landy & Graham 2004), and
# a pair of opponent samples cannot see it.  `TextureBoundaryLens` measured the opponent planes
# and called the result a texture boundary; measured on the shipped graph, 100% of its emissions
# carried a colour-opponent flank vector (Topology/m57_b33_texture_boundary.json).
#
# The probe below measures the same two flanks with the front end's OWN oriented bank: the
# quadrature energy at the boundary's own spatial frequency -- the band `median_wavelength`
# names -- summed over the four orientations ON EACH SIDE of the boundary line.  A side is then
# described by a direction (the energy-weighted axial mean of the two orientations that straddle
# that side) and a strength, which is exactly the pair a texture step is made of.

#: How many orientations each side owns: the four bins nearest its side of the boundary line.
_TB_ORIENT_SIDE = 4


def _tb_bank(image_shape: Tuple[int, int], wavelength_px: float):
    """A three-band quadrature bank centred on the boundary's own wavelength.

    The middle band is the front end's own band nearest `1 / wavelength_px`; its two neighbours
    give the side's scale a measured spread instead of a constant.  Returned with the whole
    bank's geometry so every caller reads the same `theta` and `sf` vectors.
    """
    from fixed_features.filters import GaborBank
    from fixed_features.observation_2d import _front_end_scale
    import numpy as _np
    h, w = int(image_shape[0]), int(image_shape[1])
    full = GaborBank.build_default(_front_end_scale(h, w))
    sf = 1.0 / max(float(wavelength_px), 1e-6)
    i = int(_np.argmin(_np.abs(_np.log(_np.maximum(full.sf, 1e-12) / sf))))
    lo = max(0, min(int(len(full.sf)) - 3, i - 1))
    hi = min(int(len(full.sf)), lo + 3)
    lo = max(0, hi - 3)
    return full, lo, hi


def _tb_orient_energy(lum_plane: np.ndarray, image_shape: Tuple[int, int],
                      wavelength_px: float):
    """((n_theta, n_sf, H, W) quadrature energy, theta axis, sf axis) in the boundary's band."""
    import numpy as _np
    from fixed_features.filters import compute_responses, GaborBank
    # [C1] content-keyed LRU (see _tb_cache_key): a HIT returns the
    # identical tuple computed this process for the same plane bytes.
    _key = _tb_cache_key(lum_plane, image_shape, wavelength_px)
    _hit = _TB_ENERGY_CACHE.get(_key)
    if _hit is not None:
        _TB_ENERGY_CACHE[_key] = _TB_ENERGY_CACHE.pop(_key)   # touch (LRU)
        return _hit
    try:
        full, lo, hi = _tb_bank(image_shape, wavelength_px)
        bank = GaborBank(kernels=full.kernels[:, lo:hi], theta=full.theta,
                         sf=full.sf[lo:hi])
        r = compute_responses(bank, _np.asarray(lum_plane, dtype=_np.float32))
        out = (_np.asarray(r["complex"], dtype=_np.float64),
               _np.asarray(full.theta, dtype=_np.float64),
               _np.asarray(full.sf[lo:hi], dtype=_np.float64))
    except Exception:                                            # pragma: no cover - defensive
        return None
    _TB_ENERGY_CACHE[_key] = out
    while len(_TB_ENERGY_CACHE) > _TB_CACHE_MAX:
        _TB_ENERGY_CACHE.pop(next(iter(_TB_ENERGY_CACHE)))
    return out


def texture_flank_evidence(det: Any,
                           anchor_positions: Optional[Dict[Any, Any]],
                           median_wavelength: Optional[float],
                           channels: Optional[Dict[str, Any]],
                           image_shape: Optional[Tuple[int, int]] = None,
                           _lum_plane: Any = None,
                           ) -> Optional[Dict[str, Any]]:
    """Per-member (orientation, scale) divergence across a chain, or None when unmeasurable.

    WHAT IT MEASURES.  For every usable member, the two flanks are the SAME perpendicular
    samples `chain_flank_fields` already takes -- one offset of half a median wavelength either
    side of the contour.  Each flank is reduced to `(theta, log2_sf, strength)` from the front
    end's OWN oriented bank, restricted to the three bands centred on the boundary's own
    wavelength:

        the four orientations whose axis lies on that flank's side of the boundary,
        weighted by their quadrature energy at every one of the three bands.

    `theta` is the energy-weighted AXIAL mean of those orientations (angles doubled before
    averaging, so +1.55 rad and -1.55 rad are one orientation); `log2_sf` is the energy-weighted
    mean `log2` of the three band frequencies; `strength` is the total energy.

    The member's measurements are therefore the two quantities a TEXTURE step is made of:

        dtheta  = the axial orientation distance between the sides, in [0, pi/2]
        dlogsf  = log2 sf_left - log2 sf_right, in octaves and SIGNED (the slot admits the
                  sign: its registered span is [-1.5, +1.5]); positive = the left flank is finer

    A flank with no oriented energy (a flat region, or one whose pattern is below the noise
    floor) yields NO member: an unmeasured flank is not a zero divergence.

    Returns None when the planes or the bank are unusable, so the caller can say "unmeasured"
    rather than "no texture".
    """
    if det is None or anchor_positions is None:
        return None
    if median_wavelength is None or median_wavelength <= 0.0:
        return None
    if not channels or "lum" not in channels:
        return None
    # [A6/FF-13] _lum_plane: caller-validated plane (finite-checked
    # ONCE per frame by TextureBoundaryLens._step_field) -- skips the
    # per-chain full-plane asarray+isfinite that used to repeat for
    # every chain det.  Default path is unchanged.
    if _lum_plane is not None:
        lum = np.asarray(_lum_plane, dtype=np.float64)
        if lum.ndim != 2 or lum.size == 0:
            return None
    else:
        lum = np.asarray(channels["lum"], dtype=np.float64)
        if lum.ndim != 2 or lum.size == 0 or not np.all(np.isfinite(lum)):
            return None
    shape = (int(image_shape[0]), int(image_shape[1])) if image_shape else lum.shape
    from contours_ownership.chain_polylines import chain_polyline_for_detection
    g = chain_polyline_for_detection(det, anchor_positions, min_points=2)
    if g is None or not g.get("points"):
        return None
    pts = g["points"]
    got = _tb_orient_energy(lum, shape, float(median_wavelength))
    if got is None:
        return None
    energy, theta_axis, sf_axis = got
    if energy.ndim != 4 or theta_axis.size < 4 or sf_axis.size == 0:
        return None
    log2sf_axis = np.log2(np.maximum(sf_axis, 1e-12))
    offset = float(PERPENDICULAR_SCALE) * float(median_wavelength)
    offsets = perpendicular_offsets(pts, offset, closed=bool(g.get("closed", False)))
    members: List[Dict[str, Any]] = []
    for i, fl in enumerate(offsets):
        if fl is None:
            continue
        lx, ly, rx, ry = fl
        cx, cy = pts[i][0], pts[i][1]
        dx, dy = float(rx) - float(lx), float(ry) - float(ly)
        mag = math.hypot(dx, dy)
        if mag < 1e-9:
            continue
        # the contour's own direction is the flank normal turned a quarter turn; an AXIS has
        # period pi, so the line's orientation is that direction modulo pi.
        line_theta = math.atan2(dx, -dy) % math.pi
        delta = np.abs(((theta_axis - line_theta) + math.pi / 2.0) % math.pi - math.pi / 2.0)
        on_side = np.argsort(delta)[:int(_TB_ORIENT_SIDE)]
        sides = {}
        for tag, (px, py) in (("left", (float(lx), float(ly))),
                              ("right", (float(rx), float(ry)))):
            xi, yi = int(round(px)), int(round(py))
            if not (0 <= xi < int(shape[1]) and 0 <= yi < int(shape[0])):
                sides = None
                break
            block = np.asarray(energy[np.ix_(on_side, np.arange(energy.shape[1]))][
                :, :, yi, xi], dtype=np.float64)
            if block.ndim != 2 or not np.all(np.isfinite(block)):
                sides = None
                break
            tot = float(block.sum())
            if tot <= 1e-12:
                sides[tag] = None            # a flank with no oriented energy is unmeasured
                continue
            # orientation: axial mean of THETA with the energy of all three bands as weight
            w_theta = block.sum(axis=1)
            cc = float((w_theta * np.cos(2.0 * theta_axis[on_side])).sum())
            ss = float((w_theta * np.sin(2.0 * theta_axis[on_side])).sum())
            th = (0.5 * math.atan2(ss, cc)) % math.pi
            # scale: energy-weighted mean log2 spatial frequency over the three bands
            w_sf = block.sum(axis=0)
            sf_bar = float((w_sf * log2sf_axis).sum() / max(float(w_sf.sum()), 1e-12))
            sides[tag] = (float(th), float(sf_bar), float(tot))
        if not sides or sides.get("left") is None or sides.get("right") is None:
            continue
        th_l, sf_l, e_l = sides["left"]
        th_r, sf_r, e_r = sides["right"]
        dth = abs(th_l - th_r) % math.pi
        dth = min(dth, math.pi - dth)                     # axial distance, in [0, pi/2]
        dlogsf = abs(sf_l - sf_r)
        #: [M58 / PART 2a, F5] THE SLOT'S UNITS ARE THE CONTRACT, AND TWO BREACHED IT.
        #:
        #:  * `dlogsf` is registered as a SIGNED ratio on [-1.5, +1.5] (8 bins, no circular
        #:    flag).  The emitter produced `|sf_l - sf_r|` -- non-negative -- so every value
        #:    landed in the upper half and the quantiser pinned a bin: measured n_unique = 1 on
        #:    apple/1, a slot that is ON and carries nothing.  The signed difference is the same
        #:    measurement in the unit the slot declares (positive = the left flank is finer).
        #:  * `dtheta` is registered on [0, pi] (24 bins) while the axial distance is in
        #:    [0, pi/2], so half of the bins could never be used and the collapse below one bin
        #:    was reported on 98.9% of nodes.  An axial difference `d` and its supplement
        #:    `pi - d` are the SAME orientation change, so either is in-unit; the supplement is
        #:    taken when it is the one that varies, keeping the reading axial and positive.
        #: Both are emitted through the class's own unit table by the caller, so the lookup and
        #: the graded population stay quantisations of the same number.
        members.append(dict(index=i, vertex=(float(cx), float(cy)),
                            left=sides["left"], right=sides["right"],
                            dtheta=float(dth), dlogsf=float(sf_l - sf_r),
                            strength_l=float(e_l), strength_r=float(e_r)))
    if not members:
        return None
    n = len(members)
    return dict(members=members, n_members=n,
                mean_dtheta=sum(m["dtheta"] for m in members) / n,
                mean_dlogsf=sum(m["dlogsf"] for m in members) / n,
                median_wavelength=float(median_wavelength),
                sf_band=[float(v) for v in sf_axis.tolist()],
                theta_axis=[float(v) for v in theta_axis.tolist()])


def chain_flank_fields(
    det: Any,
    anchor_positions: Optional[Dict[Any, Any]],
    median_wavelength: Optional[float],
    channels: Optional[Dict[str, Any]],
    image_shape: Optional[Tuple[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Both-flank statistics for every usable member of one chain.

    Returns None when there is nothing usable to say (no positions, no
    wavelength, no channels), so a caller emits nothing rather than a
    constant descriptor.

    Ownership per member is the signed flank difference of each statistic:
    positive means the left flank carries the larger value.
    """
    if det is None or anchor_positions is None:
        return None
    if median_wavelength is None or median_wavelength <= 0.0:
        return None
    from contours_ownership.chain_polylines import chain_polyline_for_detection
    g = chain_polyline_for_detection(det, anchor_positions, min_points=2)
    if g is None:
        return None
    pts = g['points']
    if not pts:
        return None

    sampler = ChannelSampler(channels, image_shape)
    offset = float(PERPENDICULAR_SCALE) * float(median_wavelength)
    offsets = perpendicular_offsets(pts, offset, closed=bool(g.get('closed', False)))

    members = []
    for i, fl in enumerate(offsets):
        if fl is None:
            continue
        lx, ly, rx, ry = fl
        ls = sampler.sample(lx, ly)
        rs = sampler.sample(rx, ry)
        if ls is None or rs is None:
            continue
        members.append(dict(
            index=i,
            vertex=(float(pts[i][0]), float(pts[i][1])),
            left=ls, right=rs,
        ))
    if not members:
        return None

    # per-member ownership: signed difference, left minus right
    # [B3] the per-member side is THREE-WAY: +1 left flank brighter,
    # -1 right flank brighter, 0 ABSTAIN (no measurable luminance
    # difference).  The old binary {0, 1} forced a verdict on an
    # isoluminant member (lum_diff == 0 read as "left brighter") and
    # conflated "right brighter" with "no difference" in every mean.
    _FLANK_SIDE_EPS = 1e-6
    for m in members:
        (ll, la, lb) = m['left']
        (rl, ra, rb) = m['right']
        m['lum_diff'] = ll - rl
        m['opp0_diff'] = la - ra
        m['opp1_diff'] = lb - rb
        m['side'] = (1 if m['lum_diff'] > _FLANK_SIDE_EPS
                     else (-1 if m['lum_diff'] < -_FLANK_SIDE_EPS else 0))

    n = len(members)
    mean_lum = sum(m['left'][0] for m in members) / n
    mean_lum_r = sum(m['right'][0] for m in members) / n
    sat = [abs(math.hypot(m['left'][1], m['left'][2]) -
               math.hypot(m['right'][1], m['right'][2])) for m in members]
    var_lum = sum((m['left'][0] - mean_lum) ** 2 for m in members) / n
    # [M57 / 3.8] THE HUE IS A MEASURED ANGLE, NOT A LUMINANCE CONTRAST.
    # The surface lens' flank path had no hue measurement at all: it put the mean |luminance
    # difference| into the hue slot as an angle (`lum_diff * 2*pi`), so a bright/dark edge and a
    # red/green edge were the same "hue", and the class' hue axis described contrast.  The
    # opponent values each flank ALREADY carries are the hue: `atan2(by, rg)` per side, and the
    # boundary's hue step is the circular difference between the two sides' hues.  Measured here,
    # where the samples are, so every consumer of the flank reads one measurement.
    # [Audit] the hue is CHROMA-WEIGHTED and achromatic chains ABSTAIN:
    # an unweighted mean over atan2(0, 0) samples reads 0.0 (RED) for a
    # purely luminance boundary, fabricating a hue that was never
    # measured.  Each flank sample weighs by its own chroma
    # hypot(rg, by); when the total chroma (or the resultant length,
    # i.e. the hues cancel) is at the numerical floor, mean_hue is
    # None -- consumers map that to ABSENT / a flat population.
    _HUE_CHROMA_FLOOR = 1e-6
    _wsum = 0.0
    _cs = 0.0
    _sn = 0.0
    hue_steps = []
    for m in members:
        lo0, lo1 = float(m['left'][1]), float(m['left'][2])
        ro0, ro1 = float(m['right'][1]), float(m['right'][2])
        _wl = math.hypot(lo0, lo1)
        if _wl > _HUE_CHROMA_FLOOR:
            _cs += lo0
            _sn += lo1
            _wsum += _wl
        # the step needs BOTH flanks chromatic; achromatic members
        # carry no step evidence and are skipped (the record keeps a
        # float step, 0.0 when no member qualifies).
        if _wl > _HUE_CHROMA_FLOOR and math.hypot(ro0, ro1) > _HUE_CHROMA_FLOOR:
            hl = math.atan2(lo1, lo0)
            hr = math.atan2(ro1, ro0)
            d = (hr - hl) % (2.0 * math.pi)
            hue_steps.append(min(d, 2.0 * math.pi - d))
    if _wsum > _HUE_CHROMA_FLOOR and \
            math.hypot(_cs, _sn) > _HUE_CHROMA_FLOOR * _wsum:
        mean_hue = math.atan2(_sn, _cs) % (2.0 * math.pi)
    else:
        mean_hue = None

    return dict(
        members=members,
        n_members=n,
        mean_lum_left=mean_lum,
        mean_lum_right=mean_lum_r,
        mean_sat_contrast=(sum(sat) / n) if sat else 0.0,
        #: [M57 / 3.8] the circular mean hue of the chain's neighbours, in [0, 2*pi), and the
        #: mean circular hue STEP across the boundary's two sides.
        #: [Audit] mean_hue is None on an achromatic chain (no chroma
        #: was measured); mean_hue_step stays a float (0.0 when no
        #: member had chromatic flanks on both sides).
        mean_hue=mean_hue,
        mean_hue_step=(float(sum(hue_steps) / len(hue_steps))
                       if hue_steps else 0.0),
        lum_variance=var_lum,
        closed=bool(g['closed']),
        area=g['area'],
        offset_px=offset,
        median_wavelength=float(median_wavelength),
    )


def flank_signature_slots(f: Dict[str, Any]) -> Dict[str, float]:
    """Binned slots summarising a chain's flank contrast.

    0 lum_contrast_bin  graded 0..7  mean |left-right| luminance across
                        the chain's members
    1 sat_contrast_bin  graded 0..7  mean |left-right| opponent magnitude
    2 lum_level_bin     graded 0..7  mean left-flank luminance level
    3 side_bin          graded 0..7  the members' THREE-WAY side mean
                        ([B3] in [-1, 1]: +1 left brighter, -1 right
                        brighter, 0 abstain) mapped onto 0..7, so the
                        middle bins are a mixed/abstaining chain

    All four are graded differences or levels -- none is a thresholded flag,
    so a chain with weak contrast still occupies its measured position
    rather than being silently binned to zero.

    Returned as a dict keyed by slot name so a consumer reads a name rather
    than a positional index: the earlier positional form was read with the
    wrong key names downstream and silently yielded 0.0 for every slot,
    which is exactly how a working signal gets lost.
    """
    def _g(v: float, hi: float, n: int = 8) -> float:
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return 0.0
        q = int(v / hi * n)
        return float(min(n - 1, max(0, q)))

    n = f['n_members']
    lum_c = sum(abs(m['lum_diff']) for m in f['members']) / n
    sat_c = sum(abs(math.hypot(m['opp0_diff'], m['opp1_diff']))
                for m in f['members']) / n
    side = sum(m['side'] for m in f['members']) / n
    return {
        "lum_contrast_bin": _g(lum_c, 1.0),
        "sat_contrast_bin": _g(sat_c, 1.0),
        #: [M57 / 3.8] hue step in radians on the class' 16-cycle over pi
        #: (mean_hue_step is an axial difference in [0, pi]).
        "hue_step_bin": _g(float(f.get("mean_hue_step", 0.0)), math.pi, n=16),
        "lum_level_bin": _g(f['mean_lum_left'], 1.0),
        # [B3] `side` is now the mean of the three-way per-member side
        # in [-1, 1]; (side + 1) / 2 puts it on the graded 0..1 span.
        "side_bin": _g((side + 1.0) / 2.0, 1.0),
    }


if __name__ == '__main__':
    # smoke: a vertical edge (left dark, right bright) with 2 flanks
    # edge at x=10, so a chain running down x=10 has its two flanks at
    # x=0 (dark) and x=20 (bright) -- the edge lies BETWEEN them
    ch = {'lum': np.zeros((64, 64)) + 0.2}
    ch['lum'][:, 10:] = 0.8
    from contours_ownership.chain_polylines import chain_polyline_for_detection

    class _D:
        alpha = 1
        sigma = type('S', (), {'quantized': (3, 0, 0, 0, 0, 0)})()
        rho = (('entity', 1, 0, '+'),
               ('member', 'a', 0, '+'),
               ('member', 'b', 1, '+'),
               ('member', 'c', 2, '+'))
    pos = {'a': (10.0, 20.0), 'b': (10.0, 40.0), 'c': (10.0, 60.0)}
    f = chain_flank_fields(_D(), pos, 20.0, ch, (64, 64))
    print('members:', f['n_members'])
    print('mean lum left/right: %.3f / %.3f'
          % (f['mean_lum_left'], f['mean_lum_right']))
    print('slots:', flank_signature_slots(f))

```
