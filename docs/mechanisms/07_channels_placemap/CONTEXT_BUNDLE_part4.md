### `channels_placemap/placemap_v2_precompute.py:1-593`

```python
"""v2 precompute planes for the place map (extracted Step 3).

Verbatim move from matching/m70/placemap.py.  Hosts the module
constants block (lowest sibling in the dependency order) and the
colour/precompute stack feeding placemap_frame/placemap_readouts.
``_view_precompute`` here is the golden-v2 bit-identity surface.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES, Place, PlaceMap, PlaceReadouts
#: [Commit G2/F33] shared Di Zenzo tail (channels_placemap/geometry.py)
from channels_placemap.geometry import structure_tensor_stats

TWO_PI = 2.0 * math.pi

#: map-size contract (~100-200 Places per view; greedy fills to the target).
PLACE_TARGET: int = 150
PLACE_MIN: int = 100
PLACE_MAX: int = 200
#: patch disk as a fraction of the active object extent (spec: 10-15%).
SUPPORT_FRAC: float = 0.125
N_RINGS: int = 3
N_SECTORS: int = 8
#: Item-2 gates.
COVERAGE_GATE: float = 0.90
COUNT_VARIATION_MAX: float = 0.20
#: candidates stay inside the perception-derived core (p90 radius x this).
OBJECT_CORE_FRAC: float = 1.15
#: non-redundant sampling: minimum separation between Place anchors, as a
#: fraction of the patch radius.  DETERMINISTIC relaxation ladder: a full pass
#: at the current level that cannot reach the target drops to the next level and
#: re-scans (accepted Places are never evicted), so a packed object still fills
#: the ~100-200 contract without ever merging duplicates at one level.
MIN_SEP_LADDER: Tuple[float, ...] = (0.75, 0.55, 0.40, 0.30)
#: coverage repair uses the ladder's last level.
MIN_SEP_RELAXED_FRAC: float = MIN_SEP_LADDER[-1]

SECTOR_CENTERS: Tuple[float, ...] = tuple(
    (j + 0.5) * TWO_PI / N_SECTORS for j in range(N_SECTORS))       # (j+0.5)*45deg
RING_RADII: Tuple[float, ...] = tuple(
    (i + 0.5) / N_RINGS for i in range(N_RINGS))                    # ring centers, /R

#: aliases of the contract layout -- contracts.READOUT_DIMS is the source of
#: truth (COLOUR includes the circular chroma triplet; SURFACE the two
#: circular fold slots).
BOUNDARY_DIM: int = READOUT_DIMS["BOUNDARY"]                          # 58
COLOUR_DIM: int = READOUT_DIMS["COLOUR"]                              # 61
SURFACE_DIM: int = READOUT_DIMS["SURFACE"]                            # 33
STRUCTURE_DIM: int = READOUT_DIMS["STRUCTURE"]                        # 29

#: [AUDIT 3] scale-proportional smoothing + polarity framing.
#: gaussian sigma for the grey used by gradients/Hessians, as a fraction of
#: the patch support (1/8 -> true contour curvature, not 1-px noise).
SMOOTH_SIGMA_FRAC: float = 1.0 / 8.0
#: [Commit G2/F29] RADIAL_R_NORM_MAX (0.12) deleted: unused since the
#: Commit D smoothstep blend replaced the hard r_norm gate (the
#: RADIAL_BLEND_LO/HI band below carries the semantics now).
POLARITY_COHERENCE_MIN: float = 0.30
#: [v2.1] smooth frame-angle blend between polarity and radial over this
#: r_norm band, so moving a Place across 0.12 never flips its patch 180 deg.
RADIAL_BLEND_LO: float = 0.06
RADIAL_BLEND_HI: float = 0.24
#: [v2.1] signed isophote curvature floor: below this structure-tensor
#: coherence (or with a zero gradient) the curvature is 0.0 (no claim).
CURVATURE_COHERENCE_MIN: float = 0.15
#: [v2.2] gradient-magnitude floor (grey units / px on the smoothed grey):
#: a weak gradient cannot support a reliable curvature claim either.
#: [Build F2] `smoothed_grey_grad` now returns log(linear_grey + eps)
#: gradients (exposure invariant); gradients are d/dpx of log luminance.
#: [v2.2 BUG FIX] historical linear-light grey gradient units were in [0, 1]
#: (gradients 1e-4 .. 1e-1 per px), NOT
#: on a 0..255 scale -- the 0.5 floor was above the whole distribution
#: (max ~0.10), so `isophote_curvature` returned 0.0 at EVERY real anchor
#: and BOUNDARY[27] / Place.curvature_norm were identically zero.  0.5 on a
#: 0..255 grey is 0.5/255 = 0.00196 in these units.
CURVATURE_GRAD_MIN: float = 0.5 / 255.0
#: [v2.1] roughness denominator floor: flat zero-activity patches report
#: ~0, never 50.0 from dividing by 1e-6.
RGH_FLOOR: float = 0.05
#: [v2.1] axial-vector shrinkage pseudo-count: a single noisy dense node
#: cannot force isotropy to 0.0.
ISOTROPY_SHRINK: float = 3.0
#: [v2.2] BOUNDARY oriented-energy histogram: 8 axial (mod pi) bins over
#: the Place support, weighted by gradient magnitude.
ORIENT_BINS: int = 8

#: sig class -> landmark family (uppercased).  Everything else samples.
#: [AUDIT 3] T/Y/L/Arrow/RegionShape are junction/region structure, not
#: "sample" filler -- they used to fall through the map.
_FAMILY_BY_CLASS: Dict[str, str] = {
    "CORNER": "corner", "CORNERPOINT": "corner",
    "JUNCTION": "junction", "T": "junction", "Y": "junction",
    "L": "junction", "ARROW": "junction",
    "BLOB": "blob", "COLOR": "blob", "REGION_SHAPE": "blob",
    "REGIONSHAPE": "blob",
    "CONTOUR_PEAK": "peak", "PEAK_CHAIN": "peak",
    "ENDSTOPPED": "peak", "POLARITY": "peak",
}
_FAMILY_PRIORITY: Dict[str, float] = {
    "corner": 5.0, "junction": 5.0, "peak": 4.0, "blob": 3.0, "sample": 1.0,
}



FIGURE_BORDER_FRAC: float = 0.06
#: Allow modest studio backdrop variation before the figure cue abstains.
FIGURE_BORDER_DELTA_E: float = 16.0
FIGURE_BORDER_INLIER_FRAC: float = 0.90
FIGURE_RAMP_LO: float = 4.0
FIGURE_RAMP_MIN_HI: float = 12.0

FIGURE_PIXEL_EPS: float = 1e-12
FIGURE_PIXEL_MIN_COUNT: int = 3
#: [Build C1] deterministic rotated-lattice site count slack for the scale-4
#: Place selector (a finite lattice inside a disk needs a few percent more
#: sites than the continuous area ratio to fill ``want`` Places).
GRID_SITE_FACTOR: float = 1.08
GRID_SCALE_INDEX: int = 4

def _uniform_border_stats(L: np.ndarray, A: np.ndarray, B: np.ndarray,
                          valid: np.ndarray = None
                          ) -> Tuple[bool, float, float, float]:
    """Shared CIELAB uniform-border gate (one rule for figure and colour).

    Returns ``(uniform_border, median_L, median_A, median_B)``.  The same
    border strip, CIELAB median and delta-E <= FIGURE_BORDER_DELTA_E rule
    must be used by figure_weight_map and border_illuminant.

    [S2.2-4] ``valid`` (optional pixel-validity mask) restricts the
    border sample to measurable pixels: clipped/shadow border pixels
    cannot poison the medians or the inlier fraction.  When fewer
    than half the border pixels are valid the gate abstains -- a
    sliver of valid border is not an illuminant estimate.  ``None``
    keeps the legacy all-border-pixels behaviour (figure_weight_map).
    """
    h, w = int(L.shape[0]), int(L.shape[1])
    if h < 4 or w < 4:
        return False, 0.0, 0.0, 0.0
    border = _border_mask(h, w)
    if valid is not None:
        _vm = np.asarray(valid, dtype=bool)
        if _vm.shape == border.shape:
            sample = border & _vm
            if int(sample.sum()) < max(8, 0.5 * float(border.sum())):
                return False, 0.0, 0.0, 0.0
            border = sample
    _inl, mL, mA, mB = _border_inlier_frac(L, A, B, border)
    return bool(_inl >= FIGURE_BORDER_INLIER_FRAC), mL, mA, mB


def _border_mask(h: int, w: int) -> np.ndarray:
    """[Commit D/F24] the shared frame-border strip (FIGURE_BORDER_FRAC
    of the smaller side).  Assumes the border is backdrop -- see
    _border_inlier_frac."""
    bw = max(1, int(round(min(h, w) * FIGURE_BORDER_FRAC)))
    border = np.zeros((h, w), dtype=bool)
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    return border


def _border_inlier_frac(L: np.ndarray, A: np.ndarray, B: np.ndarray,
                        border: np.ndarray, valid: np.ndarray = None
                        ) -> Tuple[float, float, float, float]:
    """[Commit D/F24] (border inlier fraction, median Lab) over a
    precomputed border mask -- the evidence behind the uniform gate,
    exposed so figure_weight_map can apply temporal hysteresis near
    the threshold.  The gate ASSUMES the frame border is backdrop
    (the background reference colour): if the object touches every
    border the median/inlier describe the object, not the backdrop,
    and the gate's verdict must not be trusted -- cluttered verdicts
    abstain downstream (raw Lab, all-ones figure map).
    [Remediation R3] ``valid`` restricts the sample to measurable
    pixels with the same <50% abstention as _uniform_border_stats
    (inlier 0.0 -> cluttered verdict): figure_weight_map previously
    read the gate over ALL border pixels, so a clipped-white border
    (uniform at the clip ceiling) could force a uniform verdict --
    and with it illuminant gains -- on a thin valid sliver.
    ``None`` keeps the legacy all-border-pixels behaviour
    bit-identical for existing callers."""
    if valid is not None:
        _vm = np.asarray(valid, dtype=bool)
        if _vm.shape == border.shape:
            sample = border & _vm
            if int(sample.sum()) < max(8, 0.5 * float(border.sum())):
                return 0.0, 0.0, 0.0, 0.0
            border = sample
    bL, bA, bB = L[border], A[border], B[border]
    mL, mA, mB = float(np.median(bL)), float(np.median(bA)), float(np.median(bB))
    bd = np.sqrt((bL - mL) ** 2 + (bA - mA) ** 2 + (bB - mB) ** 2)
    inlier = float(np.mean(bd <= FIGURE_BORDER_DELTA_E)) if bd.size else 0.0
    return inlier, mL, mA, mB


V2_LOG_EPS = 1e-4
V2_SHADOW_MIN = 0.004          # linear luminance floor (ultra-dark abstains)
V2_CLIP_MAX = 0.985            # linear value near 1.0 = clipped highlight
V2_SHADOW_CONF = 0.01          # SNR confidence half-saturation luminance
V2_SNR_ABSTAIN = 0.20          # confidence below this abstains chroma
V2_VALID_FRAC_MIN = 0.50       # usable-pixel fraction below this abstains

def _snr_valid_mask(grey, rgb=None):
    """Pixel validity from shadow/clip SNR: valid dark texture ok, pure
    black / clipped highlights / noisy ultra-dark pixels abstain."""
    g = np.asarray(grey, dtype=np.float64)
    if rgb is not None:
        from fixed_features.filters import srgb_to_linear
        arr = np.asarray(rgb, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] >= 3:
            a = arr[..., :3]
            if a.size and float(np.max(a)) > 1.5:
                a = a / 255.0
            lin = srgb_to_linear(np.clip(a, 0.0, 1.0))
            max_ch = lin.max(axis=-1)
            valid = (g > V2_SHADOW_MIN) & (max_ch < V2_CLIP_MAX)
            return valid, lin
    valid = (g > V2_SHADOW_MIN) & (g < V2_CLIP_MAX)
    lin = np.stack([g, g, g], axis=-1)
    return valid, lin


def _rgb01(rgb: np.ndarray) -> np.ndarray:
    """[Build F3 / #3] ONE input-scale normalisation to float sRGB [0, 1].

    Integer dtypes (uint8 frames from PIL/frontend) are divided by 255;
    float arrays with ``max > 1.5`` are on a 0..255 scale and divided the
    same way; float arrays already in [0, 1] pass through untouched.
    ``_rgb_to_lab`` used to divide by 255 unconditionally, so a float
    [0, 1] caller (and ``figure_weight_map`` on one) was double-scaled
    into near-black.  Every Lab entry point now goes through here.
    """
    arr = np.asarray(rgb)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64) / 255.0
    arr = arr.astype(np.float64)
    if arr.size and float(np.max(arr)) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _border_illuminant_gains(lin: np.ndarray,
                              valid: np.ndarray = None) -> np.ndarray:
    """Estimate illuminant gains from the image border only (no object bias).

    [Build F3 / #3] A (near-)black uniform border ABSTAINS (unit gains):
    its channel means are ~0, so ``target / means`` would be ~0/0 -- the
    old code floored the denominator at 1e-4 with target = 0.0, yielding
    gains [0, 0, 0] and turning the entire image black.  Abstention when
    the target (or any single border channel mean) is at/below
    ``V2_SHADOW_MIN`` returns raw Lab instead.

    [S2.2-4] ``valid`` restricts the border sample to measurable
    pixels (clipped/shadow border pixels must not skew the channel
    means); ``None`` keeps the legacy strip-concatenation bit-exact.
    """
    h, w = lin.shape[:2]
    b = max(1, int(round(0.06 * min(h, w))))
    if valid is not None:
        _vm = np.asarray(valid, dtype=bool)
        if _vm.shape == (h, w):
            _bm = np.zeros((h, w), dtype=bool)
            _bm[:b, :] = True
            _bm[-b:, :] = True
            _bm[:, :b] = True
            _bm[:, -b:] = True
            _bm &= _vm
            if int(_bm.sum()) < 8:
                return np.ones(3, dtype=np.float64)
            border = lin[_bm]
            means = border.mean(axis=0)
            target = float(np.mean(means))
            if target <= V2_SHADOW_MIN or float(np.min(means)) <= V2_SHADOW_MIN:
                return np.ones(3, dtype=np.float64)
            return target / np.maximum(means, 1e-4)
    border = np.concatenate([
        lin[:b, :, :].reshape(-1, 3), lin[-b:, :, :].reshape(-1, 3),
        lin[:, :b, :].reshape(-1, 3), lin[:, -b:, :].reshape(-1, 3)], axis=0)
    means = border.mean(axis=0)
    target = float(np.mean(means))
    if target <= V2_SHADOW_MIN or float(np.min(means)) <= V2_SHADOW_MIN:
        return np.ones(3, dtype=np.float64)
    return target / np.maximum(means, 1e-4)


def _lab_from_linear(lin: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIELAB (D65) from linear-light sRGB already in hand -- the
    conversion tail of `_rgb_to_lab`, split out so callers that
    already linearized (`colour_fields`, `_view_precompute`) do not
    re-linearize (and re-estimate gains) on the border-illuminant
    path."""
    from fixed_features.filters import M_srgb_to_xyz
    xyz = lin @ M_srgb_to_xyz.T
    wp = np.array([0.95047, 1.0, 1.08883])
    t = xyz / wp
    delta = 6.0 / 29.0
    f = np.where(t > delta ** 3, np.cbrt(np.clip(t, 1e-12, None)),
                 t / (3 * delta ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    A = 500.0 * (f[..., 0] - f[..., 1])
    B = 200.0 * (f[..., 1] - f[..., 2])
    return L, A, B


def _illuminant_valid_mask(lin: np.ndarray) -> np.ndarray:
    """[S2.2-15] THE shared border-illuminant validity definition:
    measurable pixels only -- BT.709 linear luminance above the
    shadow floor AND no channel at the clip ceiling.  One definition
    for `_rgb_to_lab`'s gain estimation, `colour_fields`' gate +
    gains, and (via `valid_col`, built from `_snr_valid_mask`'s
    identical rule) `_view_precompute`.  Replaces `_rgb_to_lab`'s
    former max-channel-only `_gvalid`, which admitted saturated
    dark pixels (one bright channel, luminance below the shadow
    floor) into the illuminant estimate."""
    from fixed_features.filters import BT709_Y
    grey_lin = lin @ np.asarray(BT709_Y, dtype=np.float64)
    return ((grey_lin > V2_SHADOW_MIN)
            & (lin.max(axis=-1) < V2_CLIP_MAX))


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


def colour_fields(rgb: np.ndarray, mode: str, *,
                  uniform_gate=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared colour planes for node readouts and continuity along a chord."""
    if mode == "border_illuminant":
        #: [Build F2] direct mode uses the SAME CIELAB uniform-border gate
        #: as figure_weight_map: a non-uniform border abstains to "none".
        #: [Build F3 / #3] scale normalisation lives in `_rgb_to_lab`
        #: (`_rgb01`); the old manual *255 here double-handled float
        #: [0, 1] inputs against `_rgb_to_lab`'s own /255.
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[-1] < 3:
            return _rgb_to_lab(rgb, grey_world=False)
        #: [S2.2-4/-15] SAME gate as the v3 precompute: uniform-border
        #: stats over measurable (valid) border pixels only, ONE
        #: linearization shared by gate Lab, gain estimation and the
        #: gained conversion (formerly `_rgb_to_lab` ran twice and
        #: re-estimated gains under its own max-channel-only mask).
        from fixed_features.filters import srgb_to_linear as _s2l
        _lin = _s2l(_rgb01(arr))
        _valid = _illuminant_valid_mask(_lin)
        L0, A0, B0 = _lab_from_linear(_lin)
        if uniform_gate is None:
            uniform, _mL, _mA, _mB = _uniform_border_stats(
                L0, A0, B0, valid=_valid)
            if not uniform:
                return L0, A0, B0
        elif not uniform_gate:
            #: [Commit B/F6] ONE gate verdict per view: the caller
            #: (build_place_map's figure_weight_map verdict) already
            #: decided non-uniform, so the stored colour_constancy
            #: and the applied correction cannot disagree.
            return L0, A0, B0
        return _lab_from_linear(
            _lin * _border_illuminant_gains(_lin, valid=_valid))
    if mode in ("none", "grey_world"):
        return _rgb_to_lab(rgb, grey_world=(mode == "grey_world"))
    if mode == "retinex":
        from fixed_features.filters import compute_opponent_retinex

        ret = compute_opponent_retinex(rgb)
        return ((np.asarray(ret["lum_comp"], dtype=np.float64) + 1.0) * 50.0,
                np.asarray(ret["rg_comp"], dtype=np.float64) * 100.0,
                np.asarray(ret["by_comp"], dtype=np.float64) * 100.0)
    raise ValueError(f"unknown colour_constancy {mode!r}")


def _grad2_full(a: np.ndarray):
    """(gy, gx) of a 2-D array (zeros for degenerate shapes)."""
    if a.ndim == 2 and a.shape[0] >= 2 and a.shape[1] >= 2:
        gy_, gx_ = np.gradient(a)
        return gy_, gx_
    z0 = np.zeros_like(np.asarray(a, dtype=np.float64))
    return z0, z0


def _view_precompute(grey, rgb, support_r: float) -> Dict[str, Any]:
    """[Build F3 / #8 PERF_TRAP] Per-view masked maps, computed ONCE.

    [Part 3] formerly the v2 descriptor's per-view precompute
    (``_readouts_v2_for`` consumed these slices); the v2 readout is
    deleted, but the atoms v3 basis + fit scripts consume this helper
    directly, so its bit-identity contract is pinned by the golden
    precompute test.  Computes, once on the full frame: masked
    (normalized-convolution over ``valid``) ``log_lum_s`` at sigma,
    sigma*2 and sigma*4; log-opponent planes smoothed over
    ``valid_col``; their gradients; the Di Zenzo tensor components
    with ``mag`` and the dominant gradient angle ``ang0``; and the
    raw-gradient pair.

    Masking: dark (log ~ -9.21) pixels are excluded by normalized
    convolution instead of bleeding across sigma into valid disks.
    ``valid_col`` (per-channel clip, strict) gates only the chromatic
    gradients.  [Build Z8a L3] LUMINANCE validity waives the upper
    clip UNCONDITIONALLY (``g > V2_SHADOW_MIN & g <= 1.0``): clipped
    highlights are blind for COLOUR but keep their silhouette in
    BOUNDARY/SURFACE/STRUCTURE -- the 1-px erosion of ``valid_grad``
    must not erase a clipped-white object against mid-grey clutter.
    [S2.2-4] ``valid_col`` intersects the SNR mask with the
    luminance range UNCONDITIONALLY (clipped/shadow chroma is not
    evidence); the former ``bright_uniform_border`` waiver is
    removed -- it was never passed True by any caller, and the
    Z9.5 F22 retention rationale does not survive a clipped-pixel
    poisoning audit.
    """
    from scipy.ndimage import gaussian_filter as _gf
    from scipy.ndimage import binary_erosion as _erode
    g = np.nan_to_num(np.asarray(grey, dtype=np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    sigma = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
    rgb_arr = None
    if rgb is not None:
        arr = np.asarray(rgb)
        if arr.ndim == 3 and arr.shape[:2] == g.shape[:2]:
            rgb_arr = arr
    valid_col, lin = _snr_valid_mask(g, rgb_arr)
    # [Build Z8a L3] decouple luminance validity from colour
    # validity UNCONDITIONALLY: clipped highlights (g at/above
    # V2_CLIP_MAX) are blind for COLOUR (valid_col stays strict:
    # chroma of a clipped channel is meaningless) but NOT for
    # luminance -- BOUNDARY/SURFACE/STRUCTURE keep the silhouette
    # of a clipped-white object (e.g. the white cat) against
    # mid-grey clutter.  Previously the upper clip gated `valid`
    # too unless the whole frame had a bright uniform border, so
    # clipped objects vanished from every luminance channel.
    valid = (g > V2_SHADOW_MIN) & (g <= 1.0)
    valid_col = valid_col & (g > V2_SHADOW_MIN) & (g < V2_CLIP_MAX)
    valid_grad = (_erode(valid, iterations=1, border_value=1)
                  if valid.size else valid)
    valid_col_grad = (_erode(valid_col, iterations=1, border_value=1)
                      if valid_col.size else valid_col)

    def _masked_smooth(vals, mask, sig, fallback):
        den = _gf(mask.astype(np.float64), sigma=sig)
        safe = den > 1e-8
        num = _gf(np.where(mask, vals, 0.0), sigma=sig)
        return np.where(safe, num / np.maximum(den, 1e-8), fallback)

    log_raw = np.log(np.maximum(g, 0.0) + V2_LOG_EPS)
    log_lum_s = _masked_smooth(log_raw, valid, sigma, log_raw)
    m2 = _masked_smooth(log_raw, valid, 2.0 * sigma, log_lum_s)
    m3 = _masked_smooth(log_raw, valid, 4.0 * sigma, log_lum_s)
    surface_maps = (np.abs(np.where(valid, log_raw, log_lum_s) - log_lum_s),
                    np.abs(log_lum_s - m2),
                    np.abs(m2 - m3))
    # [Build Z8b L5a] frozen-contract alignment guard: the 3-band
    # DoG spectrum consumer (figure.py) relies on exactly three
    # (H, W)-aligned band maps; assert here at the source.
    assert len(surface_maps) == 3 and all(
        m.shape == log_raw.shape for m in surface_maps), \
        "surface_maps contract: 3-band (H, W) alignment"
    gy_lg, gx_lg = _grad2_full(log_lum_s)
    gx_lg = np.where(valid_grad, gx_lg, 0.0)
    gy_lg = np.where(valid_grad, gy_lg, 0.0)
    eps = V2_LOG_EPS
    r_ch, g_ch, b_ch = lin[..., 0], lin[..., 1], lin[..., 2]
    o1 = (np.log(np.maximum(r_ch, 0.0) + eps)
          - np.log(np.maximum(g_ch, 0.0) + eps))
    o2 = (np.log(np.maximum(0.5 * (r_ch + g_ch), 0.0) + eps)
          - np.log(np.maximum(b_ch, 0.0) + eps))
    o1_s = _masked_smooth(o1, valid_col, sigma, 0.0)
    o2_s = _masked_smooth(o2, valid_col, sigma, 0.0)
    #: [Atoms 2.5a-audit] smoothed CIELAB planes, exposed for the v3
    #: COLOUR form (luminance-normalized Lab opponents).  Purely
    #: additive: no v2 consumer reads these keys (golden-pinned).
    #: When no usable rgb was supplied the planes are zeros (the v3
    #: COLOUR block then abstains via its SNR/validity gates downstream
    #: only if masks say so; values are simply uninformative).
    if rgb_arr is not None:
        #: [S2.2-4/-15] frame-level colour constancy UNIFIED with the
        #: m70 colour_fields rule over the lin already computed
        #: above (no second _rgb_to_lab pass): shared uniform-border
        #: gate over valid_col border pixels only (clipped/shadow
        #: border pixels cannot poison the estimate), then the
        #: shared multiplicative linear-light gains.  valid_col
        #: carries the same _illuminant_valid_mask definition
        #: (_snr_valid_mask core, ANDed with the grey SNR terms).
        #: (The former subtractive smoothed-Lab median rule gated
        #: on mask-filled planes ignoring valid_col and diverged
        #: from m70 on the same frame.)
        _L_lab, _A_lab, _B_lab = _lab_from_linear(lin)
        _uniform, _mL, _mA, _mB = _uniform_border_stats(
            _L_lab, _A_lab, _B_lab, valid=valid_col)
        if _uniform:
            _L_lab, _A_lab, _B_lab = _lab_from_linear(
                lin * _border_illuminant_gains(lin, valid=valid_col))
        l_s = _masked_smooth(_L_lab, valid_col, sigma, 0.0)
        a_s = _masked_smooth(_A_lab, valid_col, sigma, 0.0)
        b_s = _masked_smooth(_B_lab, valid_col, sigma, 0.0)
        a_raw = np.where(valid_col, _A_lab, 0.0)
        b_raw = np.where(valid_col, _B_lab, 0.0)
    else:
        l_s = np.zeros_like(log_raw)
        a_s = np.zeros_like(log_raw)
        b_s = np.zeros_like(log_raw)
        a_raw = np.zeros_like(log_raw)
        b_raw = np.zeros_like(log_raw)
    gy_o1, gx_o1 = _grad2_full(o1_s)
    gy_o2, gx_o2 = _grad2_full(o2_s)
    gx_o1 = np.where(valid_col_grad, gx_o1, 0.0)
    gy_o1 = np.where(valid_col_grad, gy_o1, 0.0)
    gx_o2 = np.where(valid_col_grad, gx_o2, 0.0)
    gy_o2 = np.where(valid_col_grad, gy_o2, 0.0)
    jxx = gx_lg * gx_lg + gx_o1 * gx_o1 + gx_o2 * gx_o2
    jyy = gy_lg * gy_lg + gy_o1 * gy_o1 + gy_o2 * gy_o2
    jxy = gx_lg * gy_lg + gx_o1 * gy_o1 + gx_o2 * gy_o2
    #: [Commit G2/F33] shared Di Zenzo tail (elementwise identical)
    _tr_t, disc, _coh_t, ang0 = structure_tensor_stats(jxx, jyy, jxy)
    lam_max = 0.5 * (jxx + jyy + disc)
    mag = np.sqrt(np.maximum(lam_max, 0.0))
    log_struct = np.where(valid, log_raw, log_lum_s)
    gy_raw, gx_raw = _grad2_full(log_struct)
    gx_raw = np.where(valid_grad, gx_raw, 0.0)
    gy_raw = np.where(valid_grad, gy_raw, 0.0)
    return {
        "valid": valid, "valid_col": valid_col,
        "valid_grad": valid_grad, "valid_col_grad": valid_col_grad,
        "log_raw": log_raw, "log_lum_s": log_lum_s,
        "gx_lg": gx_lg, "gy_lg": gy_lg,
        "gx_o1": gx_o1, "gy_o1": gy_o1, "gx_o2": gx_o2, "gy_o2": gy_o2,
        #: [Atoms Part 1] smoothed log-opponent planes, exposed for
        #: the v3 basis (matching/atoms).  Purely additive: no v2
        #: consumer reads these keys (golden-pinned).
        "o1_s": o1_s, "o2_s": o2_s,
        "l_s": l_s, "a_s": a_s, "b_s": b_s,
        "a_raw": a_raw, "b_raw": b_raw,
        "mag": mag, "ang0": ang0,
        "gx_raw": gx_raw, "gy_raw": gy_raw,
        "surface_maps": surface_maps, "sigma": sigma,
    }



```

### `contracts/contracts.py:26-26` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")  # was matching/m70/__init__
```

### `contracts/contracts.py:38-38` — const `COLOUR_CONSTANCY_MODES`

```python
COLOUR_CONSTANCY_MODES = ("none", "grey_world", "retinex", "border_illuminant")
```

### `contracts/contracts.py:629-675` — class `ChannelGeometry`

```python
class ChannelGeometry:
    """One channel's continuity graph over a view's shared Place IDs.

    The four graphs built for a view MUST carry byte-identical ``place_ids``
    sets (the Item-3 gate -- see :func:`assert_shared_place_ids`) while keeping
    distinct typed edges.
    """
    channel: str
    view_id: str
    place_ids: Tuple[str, ...]      # canonical: sorted, unique
    edges: Tuple[GeometryEdge, ...]

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        if not isinstance(self.view_id, str) or not self.view_id:
            raise ValueError("view_id must be a non-empty string")
        ids = tuple(sorted(set(self.place_ids)))
        if not ids:
            raise ValueError("place_ids must be non-empty")
        object.__setattr__(self, "place_ids", ids)
        edges = tuple(self.edges)
        known = set(ids)
        for e in edges:
            if not isinstance(e, GeometryEdge):
                raise ValueError("edges must be GeometryEdge instances: %r" % (e,))
            if e.a not in known or e.b not in known:
                raise ValueError(
                    "edge %s->%s references a Place outside place_ids (%s)"
                    % (e.a, e.b, self.channel))
        object.__setattr__(self, "edges", edges)

    @property
    def edge_types(self) -> Tuple[str, ...]:
        return tuple(sorted({e.kind for e in self.edges}))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_GEOMETRY, "channel": self.channel,
                "view_id": self.view_id, "place_ids": list(self.place_ids),
                "edges": [e.to_dict() for e in self.edges]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ChannelGeometry":
        _schema(d, SCHEMA_GEOMETRY)
        return cls(channel=d["channel"], view_id=d["view_id"],
                   place_ids=tuple(d["place_ids"]),
                   edges=tuple(GeometryEdge.from_dict(e) for e in d.get("edges", ())))
```

### `contracts/contracts.py:575-625` — class `GeometryEdge`

```python
class GeometryEdge:
    """One typed continuity relation between two Places of the SAME view.

    All frame-to-frame quantities obey the Directed Frame Rule: ``bearing`` is
    the signed mod-2pi bearing of ``b`` measured in ``a``'s directed frame
    (canonical [0, 2*pi)), ``distance`` is a continuous normalized length
    (r/extent, never floored).  [M3] ``scale_ratio`` was removed (schema v2):
    within a single view's map it could only ever be the dead constant 0.0.
    """
    a: str
    b: str
    kind: str                      # channel-specific typed relation (see ChannelGeometry)
    weight: float                  # graded, continuous in [0, 1]
    bearing: float                 # signed mod-2pi bearing of b in a's frame
    distance: float                # continuous normalized distance, >= 0
    extra: Tuple[Tuple[str, float], ...] = ()   # kind-specific scalars

    def __post_init__(self) -> None:
        for name in ("a", "b", "kind"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        w = _finite(self.weight, "weight")
        if not (0.0 <= w <= 1.0):
            raise ValueError("weight must be in [0, 1], got %r" % (w,))
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "bearing", _mod2pi(self.bearing, "bearing"))
        d = _finite(self.distance, "distance")
        if d < 0.0:
            raise ValueError("distance must be >= 0, got %r" % (d,))
        object.__setattr__(self, "distance", d)
        extra = tuple(self.extra or ())
        for pair in extra:
            if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
                raise ValueError("extra entries must be (name, float): %r" % (pair,))
        object.__setattr__(self, "extra",
                           tuple((str(k), _finite(v, "extra.%s" % k))
                                 for k, v in extra))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EDGE, "a": self.a, "b": self.b, "kind": self.kind,
                "weight": self.weight, "bearing": self.bearing,
                "distance": self.distance,
                "extra": [list(p) for p in self.extra]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GeometryEdge":
        _schema(d, SCHEMA_EDGE)
        return cls(a=d["a"], b=d["b"], kind=d["kind"], weight=d["weight"],
                   bearing=d["bearing"], distance=d["distance"],
                   extra=tuple(tuple(p) for p in d.get("extra", ())))
```

### `contracts/contracts.py:46-46` — const `KERNEL_MODE`

```python
KERNEL_MODE: str = "per_dim"
```

### `contracts/contracts.py:45-45` — const `KERNEL_MODES`

```python
KERNEL_MODES: Tuple[str, ...] = ("per_dim", "legacy")
```

### `contracts/contracts.py:351-481` — class `Place`

```python
class Place:
    """One local Patch-Place in one view (Item 2's unit of shared identity)."""
    place_id: str
    view_id: str                    # f"{object_id}:{view_index}"
    object_id: str
    landmark: str                   # one of LANDMARK_FAMILIES
    anchor: Tuple[float, float]     # pixel (x, y) in the view image
    centroid: Tuple[float, float]   # perception-derived object centroid (pixel)
    extent: float                   # active-object extent scale (px), > 0
    frame_angle: float              # DIRECTED frame axis, canonical [0, 2*pi)
    r_norm: float                   # object-centered radius, r/extent, >= 0
    theta: float                    # object-centered angle in the directed frame, [0, 2*pi)
    curvature_norm: float           # scale-normalized supporting curvature
    n_rings: int                    # polar rings in the patch support
    n_sectors: int                  # angular sectors per ring
    #: [v2 / future fovea+3D hook] optional depth slot for the planned
    #: motion-grouped sparse constellation (x, y, z, sigma_z).  Defaults are
    #: inert 0.0: no 2D readout reads them yet, and no 3D machinery exists.
    #:
    #: [M70 Pack 1] ``observable_z`` is the observability gate for those
    #: slots.  HAZARD: ``z = 0.0`` alone is a SENTINEL for "never lifted",
    #: never a measurement of zero depth -- a reader MUST gate on
    #: ``observable_z`` (set True only by a lift whose Depth.observable was
    #: True) before trusting ``z`` / ``sigma_z``.  The default False keeps
    #: every pre-Pack-1 dict / JSON / frozen artifact loading unchanged
    #: (``from_dict`` reads the key with a False fallback, schema unchanged).
    z: float = 0.0
    sigma_z: float = 0.0
    observable_z: bool = False
    #: [Build A2] mask-free soft figure-ground weight in [0, 1].  1.0 means
    #: the figure gate abstained (cluttered / non-uniform backdrop) or the
    #: Place is fully figure; 0.0 means backdrop. Never a hard delete.
    figure_weight: float = 1.0
    #: [Build F2] boundary side-car flags carried on the Place for v2 edges
    #: (corner/junction/border_own/t_junction/vertex_junction/termination).
    #: Empty for v1 so the v1 serialized schema is byte-identical.
    edge_flags: Tuple[Tuple[str, float], ...] = ()
    #: [Commit E/F21] mean border-ownership OWNER-DIRECTION vector
    #: (unit-ish; magnitude = strength-weighted coherence, (0,0) =
    #: absent).  The scalar BOUNDARY[26] keeps its legacy slot; this
    #: vector is the geometric quantity the chord tests consume.
    #: Serialized with a (0,0) fallback for older artifacts.
    border_own_vec: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for name in ("place_id", "view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        if self.landmark not in LANDMARK_FAMILIES:
            raise ValueError("landmark %r not in %r" % (self.landmark, LANDMARK_FAMILIES))
        object.__setattr__(self, "anchor", _f2(self.anchor, "anchor"))
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        object.__setattr__(self, "border_own_vec",
                           _f2(self.border_own_vec, "border_own_vec"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "frame_angle", _mod2pi(self.frame_angle, "frame_angle"))
        r = _finite(self.r_norm, "r_norm")
        if r < 0.0:
            raise ValueError("r_norm must be >= 0, got %r" % (r,))
        object.__setattr__(self, "r_norm", r)
        object.__setattr__(self, "theta", _mod2pi(self.theta, "theta"))
        object.__setattr__(self, "curvature_norm", _finite(self.curvature_norm,
                                                           "curvature_norm"))
        z = _finite(self.z, "z")
        sz = _finite(self.sigma_z, "sigma_z")
        if sz < 0.0:
            raise ValueError("sigma_z must be >= 0, got %r" % (sz,))
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_z", sz)
        if not isinstance(self.observable_z, bool):
            raise ValueError("observable_z must be a JSON boolean")
        if self.observable_z and (not math.isfinite(z) or not math.isfinite(sz)
                                  or sz <= 0.0):
            raise ValueError("observable depth requires finite z and sigma_z > 0")
        fw = _finite(self.figure_weight, "figure_weight")
        if fw < 0.0 or fw > 1.0:
            raise ValueError("figure_weight must be in [0, 1], got %r" % (fw,))
        object.__setattr__(self, "figure_weight", fw)
        flags = tuple((str(k), _finite(v, "edge_flags"))
                      for k, v in (self.edge_flags or ()))
        object.__setattr__(self, "edge_flags", flags)
        for name in ("n_rings", "n_sectors"):
            n = int(getattr(self, name))
            if n < 1:
                raise ValueError("%s must be >= 1, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, n)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA_PLACE, "place_id": self.place_id, "view_id": self.view_id,
            "object_id": self.object_id, "landmark": self.landmark,
            "anchor": list(self.anchor), "centroid": list(self.centroid),
            "extent": self.extent, "frame_angle": self.frame_angle,
            "r_norm": self.r_norm, "theta": self.theta,
            "curvature_norm": self.curvature_norm,
            "n_rings": self.n_rings, "n_sectors": self.n_sectors,
            "z": self.z, "sigma_z": self.sigma_z,
            "observable_z": self.observable_z,
            "figure_weight": self.figure_weight,
            "border_own_vec": list(self.border_own_vec),
        }
        #: v1 keeps the exact old serialization; v2 side-car flags are added
        #: only when present (atomic v2 metadata, no v1 schema break).
        if self.edge_flags:
            out["edge_flags"] = [[k, float(v)] for k, v in self.edge_flags]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Place":
        _schema(d, SCHEMA_PLACE)
        return cls(place_id=d["place_id"], view_id=d["view_id"], object_id=d["object_id"],
                   landmark=d["landmark"], anchor=tuple(d["anchor"]),
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   frame_angle=d["frame_angle"], r_norm=d["r_norm"], theta=d["theta"],
                   curvature_norm=d["curvature_norm"], n_rings=int(d["n_rings"]),
                   n_sectors=int(d["n_sectors"]), z=float(d.get("z", 0.0)),
                   sigma_z=float(d.get("sigma_z", 0.0)),
                   #: Older schema-v3 artifacts may omit this field.
                   observable_z=(d.get("observable_z", False)
                                 if isinstance(d.get("observable_z", False), bool)
                                 else (_ for _ in ()).throw(ValueError(
                                     "observable_z must be a JSON boolean"))),
                   figure_weight=float(d.get("figure_weight", 1.0)),
                   edge_flags=tuple((str(k), float(v)) for k, v in
                                    (d.get("edge_flags") or ())),
                   border_own_vec=tuple(d.get("border_own_vec")
                                        or (0.0, 0.0)))
```

### `contracts/contracts.py:843-953` — class `PlaceMap`

```python
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"
    #: [Commit D/F17] frame PROVENANCE report: which estimator produced
    #: (centroid, extent, seed_orientation) -- "pixel" / "weighted" /
    #: "graph" / "objectness" / "objectness-graph" ("" = unreported,
    #: legacy constructions).  Distinct from build_place_map's
    #: frame_source PARAMETER ("anchors"/"objectness" selector).
    frame_origin: str = ""
    #: [Commit D/F17] moment anisotropy of the frame cloud in [0, 1]
    #: (0 = isotropic: seed orientation is meaningless; -1 = unreported).
    frame_anisotropy: float = -1.0
    #: [Commit D/F24] the uniform-border verdict this map was built
    #: under (hysteresis input for the tracked lane; False = cluttered
    #: or unreported).
    border_uniform: bool = False

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy,
                #: [Remediation R2] Commit-D provenance/verdict fields
                #: (were dropped on round-trip, resetting
                #: border_uniform hysteresis input to False).
                "frame_origin": self.frame_origin,
                "frame_anisotropy": self.frame_anisotropy,
                "border_uniform": bool(self.border_uniform)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"),
                   #: [Remediation R2] fallbacks = dataclass defaults
                   #: for pre-R2 artifacts.
                   frame_origin=str(d.get("frame_origin", "") or ""),
                   frame_anisotropy=float(d.get("frame_anisotropy", -1.0)),
                   border_uniform=bool(d.get("border_uniform", False)))
```

### `contracts/contracts.py:485-571` — class `PlaceReadouts`

```python
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]
    #: [Commit F/F9] per-slot validity masks aligned to the channel
    #: vectors above: True = measured, False = abstained (clipped /
    #: missing / low-support / zero-energy -- never conflated with a
    #: measured 0.0).  None = legacy/unmasked readout; agreement
    #: consumers treat None rows as all-valid.
    boundary_valid: Optional[Tuple[bool, ...]] = None
    colour_valid: Optional[Tuple[bool, ...]] = None
    surface_valid: Optional[Tuple[bool, ...]] = None
    structure_valid: Optional[Tuple[bool, ...]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))
        for _mn in ("boundary_valid", "colour_valid", "surface_valid",
                    "structure_valid"):
            _mv = getattr(self, _mn)
            if _mv is not None:
                object.__setattr__(self, _mn,
                                   tuple(bool(_x) for _x in _mv))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        #: [Commit F/F9] validity masks serialize alongside their
        #: vectors when present (absent key = legacy unmasked readout).
        _d: Dict[str, Any] = {"schema": SCHEMA_READOUTS,
                              "place_id": self.place_id,
                              **{c.lower(): list(getattr(self, c.lower()))
                                 for c in CHANNELS}}
        for _c in CHANNELS:
            _mv = getattr(self, _c.lower() + "_valid")
            if _mv is not None:
                _d[_c.lower() + "_valid"] = list(_mv)
        return _d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        def _mask(_ch: str):
            _mv = d.get(_ch.lower() + "_valid")
            if _mv is None:
                return None
            _vec = d.get(_ch.lower(), ())
            if len(_mv) != len(_vec):
                raise ValueError(
                    "PlaceReadouts %s_valid length %d != %s length %d"
                    % (_ch.lower(), len(_mv), _ch.lower(), len(_vec)))
            return tuple(bool(_x) for _x in _mv)

        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())),
                  boundary_valid=_mask("BOUNDARY"),
                  colour_valid=_mask("COLOUR"),
                  surface_valid=_mask("SURFACE"),
                  structure_valid=_mask("STRUCTURE"))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out
```

### `contracts/contracts.py:86-86` — const `READOUT_DIMS`

```python
READOUT_DIMS: Dict[str, int] = READOUT_DIMS_V1
```

### `contracts/contracts.py:162-167` — const `READOUT_SCALES`

```python
READOUT_SCALES: Dict[str, Tuple[float, ...]] = {
    "BOUNDARY": (13.273838537465773, 13.732387303732152, 13.803923966363538, 13.738879005395482, 13.538541047519619, 13.524501759387732, 13.768513129642631, 13.294419951308473, 11.615548394607583, 12.196434220664624, 13.295436401001139, 13.766555574428173, 14.095297424514408, 12.925528776485052, 12.663143363217443, 11.541314833751546, 10.801103164678134, 11.293601461993026, 13.02032593079412, 14.029131976824434, 14.140451051122875, 13.057760462554267, 11.568951909063642, 10.604981491307377, 0.33488060639020867, 0.25, 0.5, 1.7172817615996394, 0.25, 0.25, 0.28860850319070136, 0.17308406901162826, 0.11580615014749801, 0.1050638629115845, 0.1, 0.1, 0.11200460963653472, 0.12234153304727985, 0.16314198573764277, 0.20659641289694003, 0.1262648320595738, 0.12014540718616083, 0.10551047407341498, 0.1016613110372295, 0.1220466692243269, 0.13941491270977446, 0.20065502707860874, 1.352043248717239, 0.9219986945820484, 1.4409611331867094, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5, 0.25, 0.25),
    "COLOUR": (11.03696914216386, 35.91359452328967, 11.028883763815266, 36.20207643966836, 11.275157824279368, 36.729935486002795, 11.523217351988372, 36.990290801673, 11.516556174812743, 37.053902976990635, 11.337995454607363, 36.835847917324486, 10.996435456060162, 36.29491451276831, 10.975472194456003, 35.873876666604424, 10.770126707369885, 34.38515510905428, 11.08549283784287, 35.88088028579057, 11.664590622682232, 37.133936732619865, 12.249618987749145, 37.47579249585982, 12.260462173571407, 37.50446272857247, 11.777651910134217, 37.35538669077425, 11.047807830254413, 35.8494831936784, 10.845355032751812, 34.44070865509479, 10.406904657384022, 32.44536067602078, 11.073492094866815, 34.762658301435884, 12.048351472465267, 37.46502579774124, 12.546271141411697, 37.66622909517433, 12.544278557999137, 37.88753864779394, 12.102022476637307, 37.584657144987005, 11.002401621219803, 34.94380369712394, 10.428540115148833, 32.724957446923874, 0.6936536142758163, 0.628121656025176, 0.27369948171678016, 26.42020708260127, 10.942164692797006, 36.26876827310955, 19.577191250522105, 5.617542545872803, 24.92510176569919, 0.07472498333601424, 0.07362234141158033, 0.3050328711762739, 0.15759701838998544),
    "SURFACE": (0.3585964876973973, 0.3605811705873004, 0.37037687143038034, 0.3826525525476853, 0.38343645062210907, 0.3741894646926412, 0.3608525264324598, 0.3583248517151696, 0.3493177004101249, 0.36341610227492016, 0.3823460771802333, 0.411388946697225, 0.4068204080167378, 0.3920129590474516, 0.3516226778211122, 0.34256620460869364, 0.32404767757500086, 0.3505933868493726, 0.38415876855155245, 0.4189364656210868, 0.43147364203263633, 0.3855306229945503, 0.33623151796210865, 0.32119801556890176, 0.2235317307579561, 0.2604141555759669, 0.2733153610977179, 0.26041415557596687, 0.5287925637599077, 0.4555865603014745, 68.78948212962425, 0.8173382614431625, 0.5555126870425816),
    "STRUCTURE": (0.13833864379125035, 0.701976120791498, 0.70694132655574, 0.25, 0.30547504955429033, 0.271526784527773, 0.24565398917862363, 0.23916383867422789, 0.321381836593798, 0.3277008900937983, 0.23047734653175694, 0.23052149649985104, 0.32728986675328453, 0.3367999011428902, 0.22555455704439975, 0.23036885960383183, 0.3096926080409234, 0.3161024670617861, 0.2267849217093854, 0.29788678518562905, 0.21775188843942445, 0.2123829780570925, 0.29828363031363775, 0.3109798593542962, 0.22436673648806169, 0.2223604762218545, 0.3135798646291555, 0.25, 6.99725059440936),
}
```

### `contracts/contracts.py:247-249` — const `READOUT_TEMPERATURE`

```python
READOUT_TEMPERATURE: Dict[str, float] = {
    "BOUNDARY": 0.17905144484792646, "COLOUR": 0.1546289687832384, "SURFACE": 0.2819568149177333, "STRUCTURE": 0.10430189379913782,
}
```

### `contracts/contracts.py:91-91` — const `STRUCTURE_SYM_SLOTS`

```python
STRUCTURE_SYM_SLOTS: Tuple[int, ...] = (0, 3, 4)
```

### `contracts/registries.py:35-35` — const `ABSENT`

```python
ABSENT: float = -1.0e9
```

### `fixed_features/filters.py:264-264` — const `BT709_Y`

```python
BT709_Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
```

### `fixed_features/filters.py:240-244` — const `M_srgb_to_xyz`

```python
M_srgb_to_xyz = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
```

### `fixed_features/filters.py:307-382` — def `compute_opponent_retinex`

```python
def compute_opponent_retinex(rgb_img: np.ndarray, extraction_scale: float = 5.0) -> dict:
    """Computes Retinex-normalized log-opponent (Weber-scaled) channels."""
    eps = 1e-4
    # [Audit] grayscale/RGBA safety: promote to (H, W, 3) first (the
    # tensordot below contracts axis 2), guard the empty frame before
    # any .max(), and align the float-range threshold with
    # opponent_channels (> 1.5 means a 0..255 float frame).
    arr = _promote_rgb3(np.asarray(rgb_img))
    if arr.size == 0:
        _z = np.zeros(arr.shape[:2], dtype=np.float64)
        return {"lum_comp": _z, "rg_comp": _z.copy(), "by_comp": _z.copy(),
                "sat_norm": _z.copy(), "hue": _z.copy()}
    if arr.dtype == np.uint8 or np.issubdtype(arr.dtype, np.integer) or _max_gt_1p5(arr):
        rgb_float = arr.astype(np.float64) / 255.0
    else:
        rgb_float = arr.astype(np.float64)
    rgb_float = np.clip(rgb_float, 0.0, None)
    lin = srgb_to_linear(rgb_float)

    xyz = np.tensordot(lin, M_srgb_to_xyz, axes=([2], [1]))
    lms = np.tensordot(xyz, M_xyz_to_lms, axes=([2], [1]))

    log_L = np.log(np.maximum(lms[..., 0], 0.0) + eps)
    log_M = np.log(np.maximum(lms[..., 1], 0.0) + eps)
    log_S = np.log(np.maximum(lms[..., 2], 0.0) + eps)

    sigma_fine = max(1.0, extraction_scale * P.COLOR_RETINEX_SIGMA_FINE_RATIO)
    sigma_coarse = max(2.0, sigma_fine * P.COLOR_RETINEX_SIGMA_COARSE_RATIO)

    # [AUDIT #14 FIX] Floor illuminant scale at a fraction of the image short side
    s_ill = max(2.0, max(sigma_fine, P.COLOR_ILLUM_FRAC * min(arr.shape[:2])))
    illum_L = gaussian_filter(log_L, sigma=s_ill)
    illum_M = gaussian_filter(log_M, sigma=s_ill)
    illum_S = gaussian_filter(log_S, sigma=max(sigma_coarse, s_ill))

    r_L = log_L - illum_L
    r_M = log_M - illum_M
    r_S = log_S - illum_S

    sigma_smooth = max(1.0, 0.1 * sigma_fine)
    r_L = gaussian_filter(r_L, sigma=sigma_smooth)
    r_M = gaussian_filter(r_M, sigma=sigma_smooth)
    r_S = gaussian_filter(r_S, sigma=sigma_smooth)

    lum_raw = r_L + r_M
    rg_raw = r_L - r_M
    by_raw = r_S - (r_L + r_M) / 2.0

    alpha_LM = P.COLOR_LOG_OPPONENT_ALPHA_LM
    alpha_S = P.COLOR_LOG_OPPONENT_ALPHA_S

    lum_raw = np.clip(lum_raw, -2.5 * alpha_LM, 2.5 * alpha_LM)
    rg_raw = np.clip(rg_raw, -2.5 * alpha_LM, 2.5 * alpha_LM)

    by_weighted_raw = by_raw * P.COLOR_BY_WEIGHT
    by_weighted_raw = np.clip(by_weighted_raw, -2.5 * alpha_S, 2.5 * alpha_S)

    hue = np.arctan2(by_weighted_raw, rg_raw) % (2 * math.pi)
    sat_raw = np.sqrt(rg_raw**2 + by_weighted_raw**2)

    # [AUDIT #14 FIX] Below achromatic threshold, hue is noise -> clamp to 0.0
    hue = np.where(sat_raw < P.COLOR_ACHROMATIC_EPS, 0.0, hue)

    sat_norm = np.clip(sat_raw / P.COLOR_SAT_SCALE, 0.0, 1.0)

    lum_comp = np.tanh(lum_raw / alpha_LM)
    rg_comp = np.tanh(rg_raw / alpha_LM)
    by_comp = np.tanh(by_weighted_raw / alpha_S)

    return {
        "lum_comp": lum_comp,
        "rg_comp": rg_comp,
        "by_comp": by_comp,
        "sat_norm": sat_norm,
        "hue": hue,
    }
```

### `fixed_features/filters.py:267-304` — def `linear_grey`

```python
def linear_grey(rgb: np.ndarray) -> np.ndarray:
    """sRGB (uint8, or float in [0, 1] / [0, 255]) -> BT.709 luminance on linear light.

    Used by opponent channels, keypoint detection and gradient geometry.
    A
    single-channel input is decoded as if R = G = B (a grey pixel), so the function is total.
    """
    a = np.asarray(rgb)
    if a.dtype == np.uint8 or np.issubdtype(a.dtype, np.integer):
        a = a.astype(np.float64) / 255.0
    else:
        a = a.astype(np.float64)
        if _max_gt_1p5(a):
            a = a / 255.0
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 3 and a.shape[-1] >= 3:
        lin = srgb_to_linear(a[..., :3])
        y = (lin[..., 0] * BT709_Y[0] + lin[..., 1] * BT709_Y[1]
             + lin[..., 2] * BT709_Y[2])
    elif a.ndim == 3:
        y = srgb_to_linear(a[..., 0])
    else:
        y = srgb_to_linear(a)
    #: [M39B / item 6c] ONE SWITCH, ONE OTHER GREY, AND IT IS NOT RUN UNTIL THE READ.
    #: `linear_grey` is the single definition every caller shares; `GREY_FORM` names the
    #: transfer applied to the luminance, and it defaults to "linear" -- the shipped
    #: reading.  "lstar" is the perceptual (CIE L*, on the 0..1 scale) reading, declared
    #: here so arm D of the read is one flag and not a second copy of this function.
    #: Nothing runs it before step 7: the pinned scores are measured under "linear".
    #: [A5] the switch now applies AFTER merging the 2D/3D paths, so a 2D
    #: grey frame and its equal-channel 3D twin read identically under
    #: GREY_FORM="lstar" (previously only the 3D branch transferred).
    import contracts._text as _P
    if str(getattr(_P, "GREY_FORM", "linear")).lower() in ("lstar", "l*"):
        y = np.where(y > 216.0 / 24389.0,
                     116.0 * np.cbrt(y) - 16.0,
                     y * 24389.0 / 27.0) / 100.0
    return np.asarray(y, dtype=np.float32)
```

### `fixed_features/filters.py:252-254` — def `srgb_to_linear`

```python
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Gamma-decode sRGB to linear RGB."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
```

### `fixed_features/frontend.py:94-104` — def `load_view`

```python
def load_view(path: str | Path, size: int | None = None) -> ViewInput:
    """Read graph evidence and dense measurements from the same RGB input.

    [Build P] `size` forwards to `load_fields` (see there); the
    image graph is built from the same (possibly resized) pixels,
    so graph anchors share the fields' frame."""
    fields = load_fields(path, size=size)
    graph = get_or_build(fields.image)
    if P.VIEWGRAPH_DROP_CLASSES:
        graph = without_classes(graph, P.VIEWGRAPH_DROP_CLASSES)
    return ViewInput(fields, graph)
```

### `fixed_features/noise_floor.py:35-47` — def `measured_floor`

```python
def measured_floor(x: np.ndarray, k: float) -> Tuple[float, float, float]:
    """Return (med, mad, floor) for the finite values in `x`.

    floor = med + k * mad.  All three are 0.0 for empty / all-NaN /
    degenerate input.
    """
    a = np.asarray(x, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0, 0.0, 0.0
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    return med, mad, med + float(k) * mad
```

### caller `orchestrator/runner.py:12-40` (references `build_channel_geometries`)

```python
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import similarity_scoring.query_weighting as QW
from geometry_3d.camera_adapter import validate_rotation
import geometry_3d.bundle3d as _bundle3d
import motion_ego_rigidity.dorsal as _dorsal
from channels_placemap.continuity import build_channel_geometries, extract_form_cues
from contracts.contracts import CHANNELS, PlaceMap
from similarity_scoring.correspondence import NoCorrespondence, match_pair
from similarity_scoring.correspondence_score import _unified_channel_sum
from channels_placemap.placemap import build_place_map
from geometry_3d.verify3d import cloud_depth_order_edges, depth_order_agreement, planar_twin, verify_cloud
from fixed_features.local_difference import DenseField

from motion_ego_rigidity.accumulate import Evidence
from attention_memory.adapters import require_frame, verify_anchor
from motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime, estimate_ego
from motion_ego_rigidity.keyframe import AnchorResult, KeyframeController, PartObs, Ports, Status, TopDownBelief
from motion_ego_rigidity.projectors import Ortho, Pinhole, fit_pose
from motion_ego_rigidity.rigidity import Persist, reference_cov, rigidity_2d_test, rigidity_test, seam_test, perspective_relief_px
```

### caller `orchestrator/runner.py:174-202` (references `PLACE_MIN`)

```python
    for ch in CHANNELS:
        g = prev_geoms.get(ch)
        if g is None or g.view_id != pm.view_id:
            return False
        if tuple(g.place_ids) != tuple(pm.place_ids):
            return False
    return True


def fg_mask_from_box(shape, box):
    """[Build Z9 Part 3] bool fg mask from an (x0, y0, x1, y1) box
    (half-open, clipped to the frame): the prompted-enrollment
    box helper.  An empty/out-of-frame box yields an all-False
    mask, which gated builds abstain on honestly (FgMaskAbstain
    below PLACE_MIN) rather than cropping or upsampling."""
    m = np.zeros(shape[:2], dtype=bool)
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    h, w = m.shape
    x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
    y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    return m


def build_tracked_map(prev_graph: Any, image: np.ndarray,
                      positions: Mapping[Any, Sequence[float]], *,
                      view_id: str, object_id: str,
                      descriptor_version: str = "v1",  # [Part 3] was "v2"
```

### caller `orchestrator/runner.py:211-239` (references `build_place_map`)

```python
    """Tracked L1 refresh. Returns (pm, geoms, geoms_reused).

    On the insufficient-candidates `ValueError` from
    `build_place_map` (zero-Gabor population too small) returns
    ``(None, prev_geoms, False)`` — an honest abstention the caller
    must fall back from (e.g. a full `build_place_map`/`load_view`),
    never a fabricated map.
    """
    view_input = tracked_view_input(prev_graph, image, positions,
                                    live_ids=live_ids,
                                    support_radius=support_radius,
                                    ego_sim=ego_sim)
    #: [Commit D/F17+F24] tracked-lane temporal inputs from the
    #: previous map: per-place frame prior (nearest-anchor blend in
    #: build_place_map) + border-gate hysteresis verdict.
    _frame_prior = None
    _prev_uniform = None
    if prev_pm is not None:
        try:
            _pplaces = list(getattr(prev_pm, "places", ()) or ())
            if _pplaces:
                _frame_prior = (
                    np.asarray([p.anchor for p in _pplaces], dtype=np.float64),
                    np.asarray([p.frame_angle for p in _pplaces], dtype=np.float64))
            _prev_uniform = bool(getattr(prev_pm, "border_uniform", False))
        except Exception:
            _frame_prior = None
            _prev_uniform = None
    try:
```

### caller `scripts/inspect_channels.py:1-22` (references `build_place_map`)

```python
#!/usr/bin/env python3
"""Build Z5 visual-layers audit (read-only): what the front-end lenses,
nodes and the four segregated channels actually produce on cat1/cat5,
and how zero-Gabor tracked rebuilds (t>0) differ from the full front-end
(t=0) on the exact same frame.  Mirrors scripts/inspect_memory.py's
runner setup exactly (enroll + Stage1Runner closed loop, strict 2D),
with the five Z4 flags ON; additionally builds, per target frame, the
FULL front-end place map (frontend.load_view + build_place_map) and a
legacy ungated zero-Gabor tracked map for drift isolation.

Outputs (docs/verification/xray_channels by default):
  lenses_<tag>_t*.png        every DenseField map, large, with stats
  nodes_<tag>_t*.png         dense/graph funnel + baseline-vs-Z4 places
  channel_<ch>_<tag>_t*.png  per-channel reconstructions on the real image
  t0_vs_tracked_<tag>_t*.png full vs zero-Gabor tracked, same frame
  channel_stats.json         dead/flat/saturated + separation + drift
  index.html
Nothing here feeds back into production; no numbers are hidden.
"""
import argparse
import datetime
import json
```

### caller `scripts/inspect_channels.py:33-61` (references `RING_RADII`)

```python

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
CH_ATTR = {"BOUNDARY": "boundary", "COLOUR": "colour",
           "SURFACE": "surface", "STRUCTURE": "structure"}
import contracts.contracts as _CT
from channels_placemap.placemap_v2_precompute import (
    RING_RADII, SECTOR_CENTERS)
DIMS = {ch: int(_CT.READOUT_DIMS[ch]) for ch in CHANNELS}
TARGETS = {"cat1": [15, 19, 22, 26, 38, 54, 81],
           "cat5": [51, 238, 239], "cat3": [25, 100, 200],
           "white": [10, 30, 50]}
#: [Phase D] clip file per tag (white's file is a content hash).
CLIP_FILES = {"white": "zds_32c2f85789855cc883a8483279c75f99.mp4"}
EDGE_COLORS = {
    "contour_collinear": "#2ca02c", "contour_cocircular": "#17becf",
    "corner_turn": "#d62728", "parallel_edge": "#9467bd",
    "termination": "#e377c2", "amodal_link": "#7f7f7f",
    "border_ownership": "#ff7f0e", "junction_link": "#8c564b",
    "colour_smooth": "#7fb069", "colour_continues": "#4d908e",
    "contrast_step": "#d62728",
    "texture_consistent": "#2ca02c", "shading_continuity": "#1f77b4",
```

### caller `scripts/inspect_channels.py:100-128` (references `build_place_map`)

```python
            h, w = fr.shape[:2]
            frames.append(cv2.resize(
                fr, (width, max(1, round(h * width / w))),
                interpolation=cv2.INTER_AREA))
        idx += 1
    cap.release()
    return frames


# --------------------------------------------------------------- captures
def readout_matrices(pm, surface_lum_only=True):
    """pm -> per-channel (n, dim) float arrays + place metadata.

    ``surface_lum_only`` must match the mode the map was BUILT with
    (production default True: build_place_map/build_tracked_map);
    panel_surface labels SURFACE[26]/[27] from it (Commit A)."""
    rods = {r.place_id: r for r in pm.readouts}
    n = len(pm.places)
    mats = {}
    for ch in CHANNELS:
        attr = CH_ATTR[ch]
        m = np.zeros((n, DIMS[ch]), dtype=np.float64)
        for i, p in enumerate(pm.places):
            v = np.asarray(getattr(rods[p.place_id], attr, ()), float)
            k = min(DIMS[ch], len(v))
            if k:
                m[i, :k] = v[:k]
        mats[ch] = m
    #: [Remediation R3/F10] flags derived from the REAL BOUNDARY
```

### caller `scripts/bench_atoms_latency.py:28-56` (references `smoothed_grey_grad`)

```python

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # scripts-only
cv2.setNumThreads(1)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import learned_atoms.detector as detector
import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.vocab as VO
import learned_atoms.v3_basis as V3
from channels_placemap.placemap_readouts import smoothed_grey_grad

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
TARGETS_MS = {128: 33.0, 512: 100.0}


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine() or "unknown"

```

### caller `scripts/bench_atoms_latency.py:85-113` (references `smoothed_grey_grad`)

```python
            if not ok:
                break
            used += 1
            frame = _resize_short(frame_bgr, short_side)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            grey_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            t0 = time.perf_counter()
            by_tier = detector.detect_by_tier(grey_u8)
            t_detect.append((time.perf_counter() - t0) * 1e3)

            radii = sorted(by_tier, reverse=True)
            cur = {}
            for r in radii:
                grey_sm = smoothed_grey_grad(rgb, r)[0]
                ms = V3.MultiScaleV3(grey_sm, rgb)
                lst = []
                for det in by_tier[r][: int(anchors_per_tier)]:
                    lst.append(((det.x, det.y), ms.forms((det.x, det.y), r)))
                cur[float(r)] = lst
            t_extract.append((time.perf_counter() - t0) * 1e3
                             - t_detect[-1])
            n_anchors += sum(len(v) for v in cur.values())

            # coarse assignment over every extracted anchor/form
            t0 = time.perf_counter()
            if vocab is not None:
                for lst in cur.values():
                    for _xy, forms in lst:
```

### caller `scripts/build_atoms_fit.py:46-74` (references `smoothed_grey_grad`)

```python
import numpy as np

import cv2  # scripts-only
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.tracks as tracks
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO
import channels_placemap.placemap as PM
from channels_placemap.placemap_readouts import smoothed_grey_grad
from channels_placemap.placemap_v2_precompute import _view_precompute
from similarity_scoring.calibration import fit_evidence
#: [Part 3] Arm A (placemap v2 readouts + READOUT_SCALES_V2/
#: READOUT_TEMPERATURE_V2 agreement) deleted with the v2
#: descriptor; this script fits/evaluates the atoms v3
#: basis (Arm B) only.

#: [Part 3] hierarchical-vocabulary / cross-fit sizing (FIT only;
#: deterministic strides, never dev/test-peeking subsamples).
VOCAB_N_COARSE = 12
VOCAB_FINE_PER_COARSE = 6
VOCAB_SUBSAMPLE_CAP = 6000
OOF_MAX_RECORDS_PER_FOLD = 20000

```

### caller `scripts/build_atoms_fit.py:173-201` (references `smoothed_grey_grad`)

```python
        frame_idx = -1
        while wanted:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            pts = wanted.pop(frame_idx, None)
            if pts is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            by_radius: Dict[float, List[Tuple[float, float]]] = {}
            for (x, y, rad) in pts:
                by_radius.setdefault(rad, []).append((x, y))
            for rad, xy_list in by_radius.items():
                grey, _s, _x, _y, _gm = smoothed_grey_grad(
                    rgb, rad)
                pre = _view_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    key = data.key(frame_idx, x, y, rad)

                    data.endpoints[key] = (forms,)
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    if _cache_file:
```

### caller `scripts/eval_figure_iou.py:54-82` (references `_rgb_to_lab`)

```python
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
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
```

### caller `scripts/eval_figure_iou.py:128-156` (references `_rgb_to_lab`)

```python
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
                                    texture_ridge=True)
        penc = _sample(enc_map, cand_pts, shape)
        plab = None
        if image.ndim == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab_img = np.stack(_rgb_to_lab(image), axis=-1)
            plab = _sample(lab_img, cand_pts, shape)
        # [Build Z7g] production parity: cold-origin candidates
        # carry is_cold into the filter (cold re-acquisition).
        _is_cold = None
        if origins is not None:
            _org_arr = np.asarray(origins, dtype=object)
            if len(_org_arr) == len(np.asarray(cand_pts)):
                _is_cold = np.asarray(_org_arr == "cold", bool)
        # [Build Z8a.1 #6] production parity: same dominant-border
        # appearance modes the runner feeds the seed filter.
        _bmodes = None
        if image.ndim == 3:
```

### caller `scripts/eval_figure_iou.py:281-309` (references `_rgb_to_lab`)

```python
                if kept_origins is not None and len(kept):
                    _cold = np.asarray(kept)[kept_origins == "cold"]
                elif kept_origins is None and len(kept):
                    _cold = np.asarray(kept)   # unlabelled: all cold
                else:
                    _cold = np.zeros((0, 2), float)
                # [Build Z7g] runner parity: corroboration needs
                # >= 3 cold-kept points to reset the TTL clock.
                # [F4/S2] runner parity: the stored mask is the
                # seed-connected Lab-gate trim; the trimmed mask
                # is also published on the reported region.
                _smask = region.mask
                _trim_empty_ev = False
                if persist.lab is not None and img.ndim == 3:
                    _lab_ev = np.stack(_rgb_to_lab(img), axis=-1)
                    # [Audit fix] connectivity from the S6-clipped
                    # stamp (recomputed from _run_frame's layers),
                    # not a fresh unclipped stamp.
                    _stamp_ev = seeds_from_points(
                        [(float(x), float(y)) for x, y in kept],
                        img.shape[:2], radius=2) if len(kept) \
                        else np.zeros(img.shape[:2], bool)
                    if _layers is not None and len(kept):
                        # [Stage2 parity] explicit strength_norm,
                        # matching _run_frame's runner-parity
                        # construction above (no reliance on the
                        # helper's implicit default).
                        from figure.figure import FigureConfig as _FC_par
                        _sw_ev = strong_typed_wall(
```

### caller `scripts/make_xray_z8b.py:21-49` (references `_view_precompute`)

```python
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
          'cat3': [100], 'white': [5,60,115]}
CLIPS = {'cat1': (12,58), 'cat5': (232,244), 'cat3': (90,100), 'white': (0,120)}
# [Build Z7g] colours match scripts/inspect_channels.py exactly:
```

### caller `scripts/make_xray_z8b.py:403-431` (references `build_place_map`)

```python
    blob = (xx-128)**2 + (yy-96)**2 <= 30**2
    img[blob] = (255, 255, 255)
    anchors, sigs, nodes = {}, {}, []; u = 0
    # [Stage7] grid step 8 -> 5: placemap place selection now
    # accepts only 57/713 anchors on this synthetic scene (< the
    # 100-place minimum, was passing when authored); step 5
    # accepts 141.  Synthetic probe only -- no production path.
    for y in range(8, h-4, 5):
        for x in range(8, w-4, 5):
            anchors[u] = (float(x), float(y)); cls = "Corner" if (x+y) % 2 == 0 else "Blob"
            sigs[u] = (cls, _t.SimpleNamespace(class_=cls.upper()))
            nodes.append(_t.SimpleNamespace(x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7, scale_index=0, chroma=(0.0, 0.0))); u += 1
    field = _t.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = _t.SimpleNamespace(subgraph=_t.SimpleNamespace(anchor_of_node=anchors), sigs=sigs, node_positions={})
    pm = PM.build_place_map("unused", view_id="s:0", object_id="o/1", view_input=FE.ViewInput(FE.ViewFields(img, field), graph), descriptor_version="v1")  # [Part 3] was "v2"
    reads = {r.place_id: r for r in pm.readouts}
    rim_b16 = 0.0; centre_col7 = None; struct_rim = 0.0
    for p in pm.places:
        d = float(np.hypot(p.anchor[0]-128, p.anchor[1]-96)); r = reads[p.place_id]
        if d <= 10 and centre_col7 is None: centre_col7 = float(r.colour[7])
        if 20 <= d <= 42:
            rim_b16 = max(rim_b16, float(r.boundary[16])); struct_rim = max(struct_rim, float(np.linalg.norm(r.structure)))
    pc = _view_precompute(linear_grey(img), img, 8.0)  # [S2.2-4] bright_uniform_border kwarg removed
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    axs[0].imshow(img); axs[0].set_title("clipped white paw on mid-grey", fontsize=9)
    axs[1].imshow(pc["valid"].astype(float), cmap="gray", vmin=0, vmax=1); axs[1].set_title(f"valid (luminance) centre={bool(pc['valid'][96,128])}", fontsize=9)
    axs[2].imshow(pc["valid_col"].astype(float), cmap="gray", vmin=0, vmax=1); axs[2].set_title(f"valid_col centre={bool(pc['valid_col'][96,128])}", fontsize=9)
    axs[3].imshow(pc["mag"], cmap="inferno"); axs[3].set_title(f"DiZenzo mag (lum grads on)\nrim BOUNDARY[16] max={rim_b16:.3f}", fontsize=9)
    for ax in axs: ax.axis("off")
```

### caller `scripts/pc_eval_build_f.py:46-74` (references `PLACE_MIN`)

```python
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import diagnostics_eval.diagnostics as DIAG
import diagnostics_eval.evaluation as EV
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import contracts.m70_digests as DG
import channels_placemap.placemap as PM
from channels_placemap.placemap_v2_precompute import PLACE_MIN
from similarity_scoring.recognition import ViewGraph

FIT_FOLDER = "1"
CONFIRM_FOLDERS = ("2", "3", "4", "5", "6", "7", "8", "9", "10")
DEFAULT_SIZE = 128


# --------------------------------------------------------------- utilities
def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def _json_write(path: Path, data: Any) -> None:
```

### caller `scripts/pc_eval_build_f.py:201-229` (references `build_place_map`)

```python
                                    else _code_digests())))


def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: Optional[str] = None,
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1") -> PM.PlaceMap:
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path))
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PLACE_MIN, colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    _json_write(fp, pm.to_dict())
    return pm


def load_or_build_view(cache_dir: Path, path: Path, label: str,
                       variant: str, *, size: int,
                       colour_constancy: Optional[str] = None,
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1") -> ViewGraph:
```

### caller `scripts/pc_eval_build_f.py:240-268` (references `build_channel_geometries`)

```python
    key = _sha1(dict(label=label, variant=variant, size=size,
                     edge_graph_mode="hybrid",
                     colour_constancy=colour_constancy,
                     surface_lum_only=bool(surface_lum_only),
                     descriptor_version=descriptor_version,
                     scales=scales, temps=temps,
                     code_digests=_code_digests()))
    fp = cache_dir / "geoms" / (key + ".json")
    if fp.exists():
        raw = json.loads(fp.read_text("utf-8"))
        geoms = {ch: CT.ChannelGeometry.from_dict(raw["channels"][ch])
                 for ch in CHANNELS}
        return ViewGraph(pm, geoms)
    view = frontend.load_view(str(path))
    geoms = CON.build_channel_geometries(
        pm, str(path), edge_graph_mode="hybrid", view_fields=view.fields)
    _json_write(fp, {"channels": {ch: geoms[ch].to_dict()
                                  for ch in CHANNELS}})
    return ViewGraph(pm, geoms)


def _apply_fit(fit: Dict[str, Any]) -> CAL.CalibratedLLRProfile:
    scales = fit.get("scales", fit.get("READOUT_SCALES"))
    temps = fit.get("temps", fit.get("READOUT_TEMPERATURE"))
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS.get(ch, {})
        vals = []
        for k, raw in enumerate(scales[ch]):
            vals.append(max(float(raw), float(floors.get(k, 0.0)), 1e-6))
```

### caller `scripts/pc_eval_build_h.py:43-71` (references `PLACE_MIN`)

```python
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import diagnostics_eval.diagnostics as DIAG
import diagnostics_eval.evaluation as EV
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import contracts.m70_digests as DG
import channels_placemap.placemap as PM
from channels_placemap.placemap_v2_precompute import PLACE_MIN
from similarity_scoring.recognition import ViewGraph

# [Build G] strictly disjoint multi-object split: FIT objects 1-3,
# CONFIRM objects 4-6 (per-category count still caps CONFIRM),
# objects 7-10 untouched.  "maps/" dirs are excluded by _category_folders.
FIT_FOLDERS = ("1", "2", "3")
CONFIRM_FOLDERS = ("4", "5", "6", "7", "8", "9", "10")
VARIANTS = ("base", "warm", "inplane", "oop")
DEFAULT_SIZE = 128


# --------------------------------------------------------------- utilities
def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
```

### caller `scripts/pc_eval_build_h.py:231-259` (references `build_place_map`)

```python
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1",
                         load_size: Optional[int] = None) -> PM.PlaceMap:
    #: [Build P] `load_size` (opt-in): resize pixels at load_view
    #: time.  Default None = historical native-res path, so ETH-80
    #: eval callers stay bit-identical; the CO3D adapter passes
    #: load_size=size to bound native-res memory.
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version,
                            load_size=load_size)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path), size=load_size)
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PLACE_MIN, colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    _json_write(fp, pm.to_dict())
    return pm


def load_or_build_view(cache_dir: Path, path: Path, label: str,
                       variant: str, *, size: int,
                       colour_constancy: Optional[str] = None,
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1",
```

### caller `scripts/pc_eval_build_h.py:275-303` (references `build_channel_geometries`)

```python
               surface_lum_only=bool(surface_lum_only),
               descriptor_version=descriptor_version,
               scales=scales, temps=temps,
               code_digests=_code_digests())
    if load_size is not None:
        _gd["load_size"] = int(load_size)
    key = _sha1(_gd)
    fp = cache_dir / "geoms" / (key + ".json")
    if fp.exists():
        raw = json.loads(fp.read_text("utf-8"))
        geoms = {ch: CT.ChannelGeometry.from_dict(raw["channels"][ch])
                 for ch in CHANNELS}
        return ViewGraph(pm, geoms)
    view = frontend.load_view(str(path), size=load_size)
    geoms = CON.build_channel_geometries(
        pm, str(path), edge_graph_mode="hybrid", view_fields=view.fields)
    _json_write(fp, {"channels": {ch: geoms[ch].to_dict()
                                  for ch in CHANNELS}})
    return ViewGraph(pm, geoms)


def _apply_fit(fit: Dict[str, Any]) -> CAL.CalibratedLLRProfile:
    scales = fit.get("scales", fit.get("READOUT_SCALES"))
    temps = fit.get("temps", fit.get("READOUT_TEMPERATURE"))
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS.get(ch, {})
        vals = []
        for k, raw in enumerate(scales[ch]):
            vals.append(max(float(raw), float(floors.get(k, 0.0)), 1e-6))
```

### caller `scripts/pc_eval_build_i.py:45-73` (references `PLACE_MIN`)

```python

_spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", ROOT / "scripts" / "pc_eval_build_h.py")
H = importlib.util.module_from_spec(_spec)
sys.modules["pc_eval_build_h"] = H   # so fork-pool pickling finds _score_one
_spec.loader.exec_module(H)

import geometry_3d.bundle3d as B3D
import similarity_scoring.correspondence as COR
import motion_ego_rigidity.dorsal as D
import diagnostics_eval.evaluation as EV
import channels_placemap.placemap as PM
import geometry_3d.verify3d as V
from similarity_scoring.query_weighting import query_weights
from channels_placemap.placemap_v2_precompute import PLACE_MIN

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
RING_VIEWS = ["090-%03d" % a for a in
              (0, 22, 45, 68, 90, 112, 135, 158, 180, 202, 225, 248, 270,
               292, 315, 338)]
CHAIN_SEGMENT = ["000-000", "022-000", "045-000", "068-000", "090-000"]
# ^ azimuth-0 meridian, adjacent ~22deg elevation steps (parallax sin~0.37).
# Elevation-90 azimuth steps are roll-only under bundle3d._camera
# (sin_angle ~ 0, orbit_depth can never observe) -- not a usable orbit.
REF_TAG = CHAIN_SEGMENT[0]
HELD_OUT_TAG = "045-000"
WIDE_QUERY_TAG = "090-000"
GALLERY_TAGS = ["000-000", "022-000", "045-000", "068-000", "090-000",
                "022-090", "045-090", "068-090",
```

### caller `scripts/pc_eval_build_i.py:558-586` (references `build_place_map`)

```python
            arr = np.asarray(im.convert("RGB"))
        B = arr.shape[0] // 4
        blocks = [arr[i * B:(i + 1) * B, j * B:(j + 1) * B].copy()
                  for i in range(4) for j in range(4)]
        perm16 = rng.permutation(16)
        arr2 = np.zeros_like(arr)
        for dst, src_i in enumerate(perm16):
            dy, dx = divmod(int(dst), 4)
            arr2[dy * B:(dy + 1) * B, dx * B:(dx + 1) * B] = blocks[src_i]
        perm_path = cache_dir / "images" / (
            "eth_%s_%s_patchperm_128x128.png" % (cat, folder.name))
        Image.fromarray(arr2).save(perm_path)
        import fixed_features.frontend as FE
        view = FE.load_view(str(perm_path))
        pm_img = PM.build_place_map(
            str(perm_path), view_id="%s:patchperm" % label,
            object_id="obj/%s" % label, view_input=view,
            target=PLACE_MIN, descriptor_version="v1",  # [Part 3] was "v2"
            surface_lum_only=True)
        pm_base = H.load_or_build_places(cache_dir, src_path, label,
                                         "base", size=128,
                                         descriptor_version="v1")  # [Part 3] was "v2"
        entry = dict(label=label,
                     bag=float(EV.bag_score(pm_base, pm_img)))
        try:
            res = COR.match_pair(pm_base, pm_img)
        except Exception as exc:
            entry.update(verify_accepted=False,
                         verify_reason=type(exc).__name__)
```

### caller `scripts/pc_eval_video.py:41-69` (references `build_place_map`)

```python
import tempfile
import time
from pathlib import Path

import cv2
cv2.setNumThreads(1)  # [Build Z7a determinism] threaded LK/flow reductions are scheduling-dependent; single-thread for reproducible traces
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import similarity_scoring.calibration as CAL
import fixed_features.frontend as frontend
from channels_placemap.placemap import build_place_map
from similarity_scoring.pipeline import StoredObject
from similarity_scoring.recognition import ViewGraph
from channels_placemap.continuity import build_channel_geometries
from motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from motion_ego_rigidity.fg_split import _spread_cells, split_bg_fg
import orchestrator.runner as R
from orchestrator.runner import Stage1Runner
from dataclasses import replace as _dc_replace  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
import motion_ego_rigidity.dorsal as _DOR
import geometry_3d.bundle3d as _B3D
import geometry_3d.camera_adapter as _CA
from similarity_scoring.correspondence import match_pair as _match_pair
from similarity_scoring.correspondence import NoCorrespondence as _NoCorr
```

### caller `scripts/pc_eval_video.py:382-410` (references `build_place_map`)

```python
    if abs(X[3]) < 1e-12:
        return None
    return X[:3] / X[3]


def _raw_place_maps(frames_sub, tag, tmp_root):
    """Full place maps for the enrollment subset (deterministic ids)."""
    d = Path(tmp_root) / f"{tag}_raw"
    d.mkdir(parents=True, exist_ok=True)
    pms, views = [], []
    for i, fr in enumerate(frames_sub):
        pth = d / f"raw{i}.png"
        Image.fromarray(fr).save(pth)
        view = frontend.load_view(str(pth))
        pm = build_place_map(str(pth), view_id=f"{tag}:raw{i}", object_id=tag,
                             descriptor_version="v1", view_input=view)  # [Part 3] was "v2"
        pms.append(pm); views.append(view)
    return pms, views


def enroll_lifted(frames_sub, tag, tmp_root, R_list, Ps_sub=None,
                  ring_dist=None, ring_focal=None, bsign=1.0,
                  sigma_px=1.0, min_sin=0.15):
    """Enroll frame0 with REAL orbit_depth depths fused into frame0.

    Observations: direct pairs (0,j) + sequential pairs (i,i+1)
    reframed to frame0 (bundle3d.reframe_depth) with identity chained
    via match_pair alignments, fused with fuse_chained_points.
    Ortho->metric conversion: DLT fit under real P matrices if given
```

### caller `scripts/pc_eval_video.py:532-560` (references `build_channel_geometries`)

```python
    for pl in pm0.places:
        if pl.place_id in fused:
            z_o, s_o = fused[pl.place_id]
            z_m = a0 + b0 * z_o
            if np.isfinite(z_m) and z_m > 0.25 * a0:
                lifted_places.append(_dc_replace(
                    pl, view_id=stored_vid, z=float(z_m),
                    sigma_z=float(abs(b0) * s_o), observable_z=True))
                n_lifted += 1
                continue
        lifted_places.append(_dc_replace(pl, view_id=stored_vid))
    diag["n_lifted"] = n_lifted
    pm0_lifted = _dc_replace(pm0, view_id=stored_vid,
                             places=tuple(lifted_places))
    geoms0 = build_channel_geometries(pm0_lifted, str(
        Path(tmp_root) / f"{tag}_raw" / "raw0.png"),
        view_fields=view0.fields)
    stored = StoredObject(tag, (ViewGraph(pm0_lifted, geoms0),))
    return stored, view0, (float(a0), float(b0)), diag


def _conv_for_frame(conv0, C_t, X_scene, ring_dist):
    a_t = float(np.linalg.norm(np.asarray(C_t, float) - np.asarray(X_scene, float))) \
        if X_scene is not None else float(ring_dist)
    return a_t, float(conv0[1] * a_t / conv0[0])


def _synth_map_b(pm_prev, pos_prev, pos_next, match_tol=3.0,
                 view_id="synth_next"):
```

### caller `consensus/consensus.py:9-37` (references `_rgb_to_lab`)

```python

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
```

### caller `consensus/consensus.py:68-96` (references `_rgb_to_lab`)

```python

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
```

### caller `consensus/consensus.py:741-769` (references `_rgb_to_lab`)

```python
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

```

### caller `diagnostics_eval/evaluation.py:22-50` (references `PLACE_MIN`)

```python
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import channels_placemap.placemap as PM
import similarity_scoring.retrieval as RT
import similarity_scoring.variable_similarity as VS
from channels_placemap.placemap_v2_precompute import PLACE_MIN

SIZE = 128
FIT_OBJECTS = ("fit_ellipse", "fit_oval", "fit_square", "fit_triangle",
               "fit_cross", "fit_tall")
CONFIRM_OBJECTS = ("confirm_triangle", "confirm_cross")
SPECS: Dict[str, dict] = {
    "fit_ellipse": dict(shape="ellipse", base=(62, 104, 188), spot=(214, 76, 48),
                        nspots=4, amp=15.0, phase=0.2, seed=11),
    "fit_oval": dict(shape="ellipse", base=(188, 112, 56), spot=(50, 190, 210),
                     nspots=3, amp=12.0, phase=1.1, seed=12),
    "fit_square": dict(shape="square", base=(70, 156, 82), spot=(232, 206, 62),
                       nspots=5, amp=18.0, phase=0.7, seed=13),
    "fit_triangle": dict(shape="triangle", base=(128, 76, 172), spot=(235, 236, 240),
                         nspots=3, amp=14.0, phase=1.8, seed=14),
```

### caller `diagnostics_eval/evaluation.py:425-453` (references `build_place_map`)

```python
                         f"  {m['abstain_pos']:7d} {m['abstain_neg']:7d}"
                         f"  {fmt(m['positive_mean'], '.4f'):>8s} {fmt(m['negative_mean'], '.4f'):>8s}"
                         f"  {fmt(m['margin'], '+.4f'):>7s}  {m['top1_accuracy']:.3f}")
    return "\n".join(lines)


@lru_cache(maxsize=160)
def _cached_view(root, label, vname, shape, pixels, target, edge_mode,
                 colour_constancy, surface_lum_only=True,
                 descriptor_version="v1"):
    from similarity_scoring.recognition import ViewGraph
    path = root / f"{label}_{vname}.png"
    Image.fromarray(np.frombuffer(pixels, dtype=np.uint8).reshape(shape)).save(path)
    view = frontend.load_view(path)
    pm = PM.build_place_map(str(path), view_id=f"{label}:{vname}",
                            object_id=f"obj/{label}", view_input=view, target=target,
                            colour_constancy=colour_constancy,
                            surface_lum_only=surface_lum_only,
                            descriptor_version=descriptor_version)
    return ViewGraph(pm, CON.build_channel_geometries(
        pm, str(path), edge_graph_mode=edge_mode, view_fields=view.fields))


def _build_vg(root: Path, label: str, vname: str, img: np.ndarray,
              colour_constancy: Optional[str] = None,
              surface_lum_only: bool = True,
              descriptor_version: str = "v1") -> Any:
    return _cached_view(root, label, vname, img.shape, img.tobytes(), PLACE_MIN,
                        "hybrid", colour_constancy, surface_lum_only,
```

### caller `docs/tensor_frame_eval_harness.py:1-29` (references `build_place_map`)

```python
"""Upgrade #3 harness v3: argv synthetic|video. Sub-pixel transforms,
position-match jumps + readout-NN TPR. dphi for rot25 = -25deg (cv2).
[Commit H note] the "tensor"/"tensor_pol" modes were removed when the
candidate was dropped (Upgrade #3), so this script now runs the radial
mode only unless the wiring is restored from commit 168efea^.
[Post-H fixup] docstring close repaired (a premature triple-quote
from the H-note insertion made lines 1-6 a SyntaxError); one valid
docstring now.
"""
import math, os, sys, tempfile
os.environ.setdefault("PERCEPT_GRAPH_CACHE", "/tmp/u3_cache")
import cv2
import numpy as np
sys.path.insert(0, "/home/user/Percept6")
from channels_placemap.placemap import build_place_map
import contracts.contracts as CT

TMP = os.environ.get("U3_TMP", tempfile.mkdtemp(prefix="u3c_"))
def build(img, view, mode):
    p = os.path.join(TMP, f"{view}_{mode}.png")
    if not os.path.exists(p):
        cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return build_place_map(p, view_id=view, object_id="o", frame_mode=mode)

def scene(seed):
    rng = np.random.default_rng(seed)
    img = np.full((240, 240, 3), 205, np.uint8)
    yy, xx = np.mgrid[0:240, 0:240]
    for _ in range(14):
```

### caller `figure/figure.py:93-121` (references `_rgb_to_lab`)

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
```

### caller `figure/figure.py:1042-1070` (references `_rgb_to_lab`)

```python
            0.0)
    if depth_order is not None and "parallax" in wmap:
        lo = lo + np.where(
            gro > 0.05,
            float(wmap["parallax"])
            * np.clip(np.asarray(depth_order, np.float64), -1.0, 1.0),
            0.0)
    lo = np.clip(lo, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-lo))).astype(np.float32)


def _lab_of(image) -> Optional[np.ndarray]:
    """HxWx3 float Lab for an RGB/grey frame, mirroring
    :func:`build_figure`'s input handling exactly (grey enters as
    R=G=B through the same ``_rgb_to_lab`` normalisation).  None
    for any other shape."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        _g3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_g3)[0], float)
        return np.stack([lab_l, np.zeros_like(lab_l),
                         np.zeros_like(lab_l)], axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.stack([np.asarray(c, float)
                         for c in _rgb_to_lab(arr)], axis=-1)
    return None


def _norm01_lum(a) -> Optional[np.ndarray]:
```

### caller `figure/figure.py:1115-1143` (references `_rgb_to_lab`)

```python
    computes it internally.
    ``debug_out``: [F1] optional diagnostics sink - when a dict is
    passed it is populated (post-growth) with read-only attribution
    counters and field copies for telemetry probes.  Purely
    additive: behaviour with/without the hook is identical.
    """
    cfg = cfg or FigureConfig()
    if layers is None:
        raise TypeError("layers is None")
    arr = np.asarray(image)
    is_colour = False
    if arr.ndim == 2:
        shape = arr.shape
        # [Build Z7f audit fix] greyscale enters in CIE L* [0,100]
        # through the SAME _rgb_to_lab normalisation as colour
        # frames (grey read as R=G=B): uint8 [0,255] and float
        # [0,1] inputs now agree, and a max=1 uint8 frame reads
        # near-black (L* < 1) instead of L=1.0 on a 0-255 scale
        # that silently loosened every L* gate by 2.55x.
        _grey3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_grey3)[0], float)
        lab_a = np.zeros(shape)
        lab_b = np.zeros(shape)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_colour = True
        shape = arr.shape[:2]
        # raw input (uint8 preserved where given): _rgb01 inside
        # _rgb_to_lab owns the single scale normalisation.
        lab_l, lab_a, lab_b = (np.asarray(c, float)
```

### caller `learned_atoms/v3_basis.py:1-18` (references `_view_precompute`)

```python
"""Percept6 Learned Atoms - patch basis (spec v11.0; BASIS_VERSION below).

Six atom forms over the per-view v2 precompute (placemap
``_view_precompute``, which also exposes smoothed opponent planes).
Every block returns
``(vec, valid, valid_dims, dir_valid, coherence)`` plus
``basis_version="v7"`` (see :class:`V3Block`); LAYOUT blocks add
``polarity_valid`` / ``axial_valid`` / ``contrast``.

Forms (dims / min_dims frozen for Part 1):
  BOUNDARY-full      18 / 9   Di Zenzo tensor, 2 rings x 8 axial
                              soft bins relative to the pooled inner-disk
                              orientation + mean magnitude + [1D.5]
                              chroma log energy share.  Validity: mean
                              tensor trace over the valid disk
                              >= TRACE_FLOOR (total Di Zenzo trace,
                              so isoluminant chroma edges - zero
                              luminance gradient, nonzero opponent
```

### caller `learned_atoms/v3_basis.py:387-415` (references `V2_SHADOW_CONF`)

```python


def _colour_block(patch: _Patch):
    """COLOUR = luminance-normalized Lab opponents (2.5a audit).

    Raw log-opponent (o1_s/o2_s) chrominance lost ~30pts TPR@1%FPR
    to v2's Lab on real (dark/muted) fur under every combination
    rule: 8-bit quantization steps in log ratios are not compressed
    the way perceptual Lab compresses them.  We therefore measure
    smoothed a*/b* but divide by the patch's cube-root luminance
    factor (L̄*+16)/116 — under a global linear exposure scale s the
    Lab opponents scale by ~s^(1/3) exactly like that factor (in the
    cube-root regime), so the normalized dims keep Lab's
    discrimination AND exposure invariance.  The v2 SNR abstain is
    restored: disk-mean luminance confidence g/(g+V2_SHADOW_CONF)
    below V2_SNR_ABSTAIN (or valid fraction below V2_VALID_FRAC_MIN)
    invalidates every dim instead of emitting dark-noise chroma.
    """
    from channels_placemap.placemap_v2_precompute import V2_SHADOW_CONF, V2_SNR_ABSTAIN, V2_VALID_FRAC_MIN
    valid_col = patch.plane("valid_col")
    a_s = patch.plane("a_s").astype(np.float64)
    b_s = patch.plane("b_s").astype(np.float64)
    l_s = patch.plane("l_s").astype(np.float64)
    vec = np.zeros(8, dtype=np.float64)
    mask_out = [False] * 8
    vm = patch.disk & valid_col
    frac = float(vm.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    g_lin = np.maximum(np.exp(patch.plane("log_raw").astype(np.float64))
```
