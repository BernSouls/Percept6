### `channels_placemap/placemap_readouts.py:1-1691`

```python
"""Per-place channel readouts for the place map (extracted Step 3).

Verbatim move from matching/m70/placemap.py: ``_readouts_for``,
``_boundary_extended``, ``_structure_extended`` and the
colour/surface readout helpers.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES, Place, PlaceMap, PlaceReadouts
from contracts.registries import ABSENT
from channels_placemap.placemap_v2_precompute import TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, COUNT_VARIATION_MAX, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SECTOR_CENTERS, RING_RADII, BOUNDARY_DIM, COLOUR_DIM, SURFACE_DIM, STRUCTURE_DIM, SMOOTH_SIGMA_FRAC, POLARITY_COHERENCE_MIN, RADIAL_BLEND_LO, RADIAL_BLEND_HI, CURVATURE_COHERENCE_MIN, CURVATURE_GRAD_MIN, RGH_FLOOR, ISOTROPY_SHRINK, ORIENT_BINS, _FAMILY_BY_CLASS, _FAMILY_PRIORITY
from channels_placemap.placemap_v2_precompute import V2_LOG_EPS, V2_SHADOW_MIN, _snr_valid_mask
#: [Commit G2/F33] shared Di Zenzo tail (channels_placemap/geometry.py)
from channels_placemap.geometry import structure_tensor_stats

def _family(class_name: str) -> str:
    return _FAMILY_BY_CLASS.get(str(class_name).upper(), "sample")


_JUNCTION_RAW = frozenset({"T", "TJUNCTION", "T-JUNCTION", "Y", "L",
                           "ARROW", "YJUNCTION", "LJUNCTION"})

def _sig_family(sig) -> str:
    """Family from a graph signature ``(Detection.k, TypedSignature)``.

    [Build A3] Junction/vertex detections carry their subtype in ``k`` (T,
    Y, L, Arrow) while ``class_`` may stay generic JUNCTION; read both so
    T-junctions and 3D vertices reliably reach Place candidates.
    """
    raw = ""
    cls = ""
    if sig is not None:
        try:
            raw = str(sig[0]).upper() if sig[0] is not None else ""
            cls = str(getattr(sig[1], "class_", "")).upper() if len(sig) > 1 else ""
        except (TypeError, IndexError):
            pass
    if cls:
        fam = _family(cls)
        if fam != "sample":
            return fam
    if raw in _JUNCTION_RAW:
        return "junction"
    return _family(raw)


def isophote_curvature(gx: float, gy: float, gxx: float, gxy: float,
                       gyy: float, coherence: float, scale: float = None,
                       *, extent: float = None,
                       coherence_min: float = CURVATURE_COHERENCE_MIN,
                       grad_min: float = CURVATURE_GRAD_MIN
                       ) -> float:
    #: [Commit B/F16] ``extent=`` kept as a deprecated alias for the
    #: renamed ``scale`` parameter (existing test call sites).
    if scale is None:
        scale = float(extent) if extent is not None else 1.0
    """[v2.1] Signed isophote curvature, scale-normalized and bounded.

    kappa = -(gy^2*gxx - 2*gx*gy*gxy + gx^2*gyy) / (gx^2 + gy^2)^(3/2),
    scaled by ``scale`` (the PER-PLACE support_r [Commit B/F14] --
    the parameter was renamed from ``extent`` so a view-global extent
    cannot be passed by mistake again).  [Commit B/F16] the hard +-5
    clip is replaced by support-normalized soft saturation
    sign(k)*5*tanh(|k|/5) so extreme curvatures keep their ordering
    instead of piling up at +-5, and ``grad_min`` is noise-calibrated
    per support at the call site (the constant CURVATURE_GRAD_MIN =
    0.5/255 sits BELOW flat-noise gradients at support 8 and mildly
    above them at support 32; measured 2026-12-23).  Returns 0.0 when
    gradient magnitude or coherence is below the floor (no claim on
    flat patches).  Sign convention matches BOUNDARY slot 51's signed
    mean-k imbalance: convex/concave bends get opposite signs; a
    C-curve has the same sign at both ends, an S-curve opposite signs.
    """
    g2 = float(gx) * float(gx) + float(gy) * float(gy)
    if coherence < coherence_min or g2 <= max(float(grad_min), 0.0) ** 2:
        return 0.0
    num = -((float(gy) ** 2) * float(gxx)
            - 2.0 * float(gx) * float(gy) * float(gxy)
            + (float(gx) ** 2) * float(gyy))
    kappa = num / (g2 ** 1.5 + 1e-12) * float(scale)
    return float(5.0 * math.tanh(abs(kappa) / 5.0)
                 * (1.0 if kappa >= 0 else -1.0))


#: [Commit F/F9] absolute energy floors, calibrated on flat+-1/+-3
#: noise vs textured/cat1 places (flat mean smoothed log-grey grad
#: mag p99 ~4.5e-4 vs textured p1 ~7.6e-3; shade q flat p99 ~7e-4
#: vs textured p50 ~0.017; Di Zenzo mag_c cat1 p1 ~1.25e-3).
#: Below these, normalized quantities (histograms, ratios,
#: entropies, directions) abstain (zeros + invalid mask) instead of
#: normalizing pure noise to unit length / full direction.
F9_LUM_MEAN_MAG_MIN = 2e-3        #: mean |grad log-grey| (disk/ring)
F9_CHROMA_MEAN_MAG_MIN = 0.04     #: mean opponent grad mag (Lab units)
F9_CHROMA_HIST_MEAN_MIN = 5e-4    #: mean Di Zenzo mag_c (Lab/100 units)
F9_SHADE_Q_MIN = 2e-3             #: pooled shade-gradient magnitude
F9_RESID_VAR_MIN = 4e-4           #: mean resid^2 of detrended grey profile
F9_COLOUR_SHARE_DEN_MIN = 1.0     #: |dL| + dAB contrast (Lab units)
F9_E_LUM_MIN = 4e-6               #: lum energy density floor (log-ratio)
F9_E_CHR_MIN = 4e-4               #: logopp chroma energy density floor


def smoothed_grey_grad(img, support_r):
    """[Build F2] log-luminance Gaussian-smoothed at sigma = support_r/8.

    Computes log(linear_grey + eps) so multiplicative dimming/exposure
    changes become additive constants and gradients are exposure invariant.
    A shadow/clip SNR mask zeros gradients in ultra-dark or clipped pixels
    (no explosion of dark noise, no fake edges from clipped highlights).
    Returns ``(grey, log_sm, gx, gy, grad_mag)``.
    """
    from scipy.ndimage import gaussian_filter, binary_erosion
    from fixed_features.filters import linear_grey
    grey = np.asarray(linear_grey(np.asarray(img)), dtype=np.float64)
    #: [Commit B/F20] sigma floor: max(0.5, support_r/8) -- below
    #: support_r = 4 the floor binds and smoothing is wider than
    #: support_r/8 (documented, not hidden: pooling scale then
    #: exceeds the nominal support fraction).  Production supports
    #: (>= ~16px) are unaffected.
    sigma = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
    log_g = np.log(np.maximum(grey, 0.0) + V2_LOG_EPS)
    #: [Commit B/F2] luminance validity (grey > V2_SHADOW_MIN) &
    #: (grey <= 1.0) -- clipped highlights KEEP luminance gradients
    #: (the strict SNR mask also excluded them, erasing clipped
    #: silhouettes) -- and NORMALIZED smoothing so shadow pixels
    #: (~-9.21 log) cannot bleed across sigma into valid disks.
    #: Mirrors _view_precompute's masking exactly (that function
    #: itself is untouched/golden).
    valid = (grey > V2_SHADOW_MIN) & (grey <= 1.0)
    _den = gaussian_filter(valid.astype(np.float64), sigma=sigma)
    _num = gaussian_filter(np.where(valid, log_g, 0.0), sigma=sigma)
    sm = np.where(_den > 1e-8, _num / np.maximum(_den, 1e-8), log_g)
    #: [Commit B/F3] differentiate BEFORE masking, then invalidate
    #: on the ERODED mask (mask borders must not manufacture
    #: gradients/curvature from the mask edge itself).
    gy, gx = np.gradient(sm)
    _valid_grad = (binary_erosion(valid, iterations=1, border_value=1)
                   if valid.size else valid)
    gx = np.where(_valid_grad, gx, 0.0)
    gy = np.where(_valid_grad, gy, 0.0)
    return grey, sm, gx, gy, np.hypot(gx, gy)


def _polarity_and_coherence(gx, gy, x, y, half_win):
    """[AUDIT 3] directed mean-gradient polarity + structure-tensor coherence
    in a box around (x, y).  Returns (angle in [0, 2pi) or None, coherence).
    The MEAN gradient is a signed vector -- never a mod-pi axis."""
    h, w = gx.shape
    ix0 = max(0, int(math.floor(x - half_win)))
    ix1 = min(w, int(math.ceil(x + half_win)) + 1)
    iy0 = max(0, int(math.floor(y - half_win)))
    iy1 = min(h, int(math.ceil(y + half_win)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None, 0.0
    wx = gx[iy0:iy1, ix0:ix1].ravel()
    wy = gy[iy0:iy1, ix0:ix1].ravel()
    if not len(wx):
        return None, 0.0
    mx = float(wx.mean())
    my = float(wy.mean())
    l11 = float((wx * wx).mean())
    l22 = float((wy * wy).mean())
    l12 = float((wx * wy).mean())
    tr = l11 + l22
    if tr <= 1e-12:
        return None, 0.0
    #: [Commit G2/F33] shared Di Zenzo tail (identical expressions)
    _tr2, _disc, coherence, _ang = structure_tensor_stats(l11, l22, l12)
    if mx == 0.0 and my == 0.0:
        return None, coherence
    return math.atan2(my, mx) % TWO_PI, coherence


def _directed_frame(ax: float, ay: float, cx: float, cy: float, *,
                    r_norm: float = 1.0, polarity: Any = None,
                    coherence: Any = None) -> float:
    """The Place's DIRECTED frame axis, canonical [0, 2*pi).

    [AUDIT 3] Near the object centroid (small r_norm) the
    outward radial is a short lever -- atan2(dy, dx) flips under sub-support
    translation.  There gradient POLARITY wins when the local structure
    coherence clears POLARITY_COHERENCE_MIN; low coherence falls back to the
    radial axis; a degenerate radial falls back to polarity, else 0.  Any
    replacement must still return a directed [0, 2*pi) angle -- never mod pi.

    [Commit D/F15] CONTINUOUS coherence-weighted blend (was: hard
    coherence >= POLARITY_COHERENCE_MIN (~0.30) gate, so a place whose
    coherence oscillated across 0.30 frame-to-frame flipped its frame
    between polarity and radial -- a >45deg jump from noise).  Now
    ``w_pol = coh_w * rad_w`` with smoothstep weights (coherence
    0.15->0.50 ramp; r_norm RADIAL_BLEND_LO->HI ramp, semantics kept),
    so the frame moves continuously with both.  [Remediation R1] the
    blend is a SHORTEST-ARC rotation (slerp) from radial toward
    polarity, NOT a unit-vector sum: the vector sum passes through
    zero for antipodal polarity at w_pol=0.5, and the old <0.05
    deadband only hid that single point -- sweeping w_pol across
    0.52->0.53 snapped the frame 180deg.  Slerp is continuous in
    w_pol for every fixed (polarity, radial) pair (the antipodal
    midpoint frames perpendicular, the continuous path).
    """
    dx, dy = float(ax) - float(cx), float(ay) - float(cy)
    if dx == 0.0 and dy == 0.0:
        return (float(polarity) % TWO_PI) if polarity is not None else 0.0
    radial = math.atan2(dy, dx) % TWO_PI
    if polarity is None:
        return radial
    try:
        _coh = float(coherence) if coherence is not None else 0.0
    except (TypeError, ValueError):
        _coh = 0.0
    if not math.isfinite(_coh):
        _coh = 0.0
    _coh = min(max(_coh, 0.0), 1.0)

    def _smooth01(u: float) -> float:
        u = min(max(float(u), 0.0), 1.0)
        return u * u * (3.0 - 2.0 * u)

    _coh_w = _smooth01((_coh - 0.15) / 0.35)
    _rad_w = 1.0 - _smooth01((float(r_norm) - RADIAL_BLEND_LO)
                             / max(RADIAL_BLEND_HI - RADIAL_BLEND_LO, 1e-9))
    _w_pol = _coh_w * _rad_w
    if _w_pol <= 0.0:
        return radial
    pol = float(polarity) % TWO_PI
    #: [Remediation R1] shortest-arc interpolation (see docstring):
    #: continuous in _w_pol even for antipodal polarity (the vector
    #: sum this replaced vanished at _w_pol=0.5 and snapped 180deg
    #: just outside its <0.05 deadband).
    _d = (pol - radial + math.pi) % TWO_PI - math.pi
    return (radial + _w_pol * _d) % TWO_PI


def _box_mean(arr: np.ndarray, ix: int, iy: int) -> float:
    """Mean of the 3x3 box centred on (ix, iy), edge-clamped -- the light
    local smoothing [audit 1D] for anchor-point Lab reads."""
    h, w = arr.shape[:2]
    x0, x1 = max(int(ix) - 1, 0), min(int(ix) + 2, w)
    y0, y1 = max(int(iy) - 1, 0), min(int(iy) + 2, h)
    return float(arr[y0:y1, x0:x1].mean())


def _sample(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray,
            nan_off_frame: bool = False) -> np.ndarray:
    """Bilinear sample of a 2-D array at (xs, ys), edge-clamped.

    [Commit B/F8] with ``nan_off_frame=True`` sites outside the
    frame return NaN instead of the edge-clamped border pixel:
    polar sector sites beyond the frame edge must ABSTAIN (the
    caller maps NaN to the 0.0 absent sentinel), not present the
    smeared border value as a measurement.
    """
    h, w = arr.shape[:2]
    _xs = np.asarray(xs, dtype=np.float64); _ys = np.asarray(ys, dtype=np.float64)
    x = np.clip(_xs, 0.0, w - 1.0)
    y = np.clip(_ys, 0.0, h - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    v = (arr[y0, x0] * (1 - fx) * (1 - fy) + arr[y0, x1] * fx * (1 - fy)
         + arr[y1, x0] * (1 - fx) * fy + arr[y1, x1] * fx * fy)
    v = np.asarray(v, dtype=np.float64)
    if nan_off_frame:
        _off = (_xs < 0.0) | (_xs > w - 1.0) | (_ys < 0.0) | (_ys > h - 1.0)
        v = np.where(_off, np.nan, v)
    return v


def surface_activity_map(grey_sm: np.ndarray, support_r: float,
                         gaussian=None, valid=None) -> np.ndarray:
    """[Build F3 / #1] v1 luminance-only activity: PURE log-difference.

    ``grey_sm`` is log-luminance (``<= ~0`` everywhere, ~-9.21 in shadow),
    so the old Weber form ``|grey_sm - bg| / max(bg, max(0.05, 0.05*max))``
    divided by the 0.05 floor almost everywhere and multiplied every
    log-contrast by ~20x.  The fixed map subtracts a Gaussian background
    in log space with NO division: multiplicative exposure changes are
    additive constants and cancel, and the result is a genuine
    log-contrast in [0, ~2] rather than a floor-amplified ratio.
    """
    if gaussian is None:
        from scipy.ndimage import gaussian_filter as gaussian
    sm = np.asarray(grey_sm, dtype=np.float64)
    _sig_bg = max(1.0, float(support_r))
    if valid is not None:
        #: [Commit B/F20] normalized-convolution background over the
        #: luminance-valid mask; activity is 0 outside it (shadow
        #: interiors must not read as texture from the smoothing
        #: bleed of the -9.21 log floor).
        _v = np.asarray(valid, dtype=bool)
        _den = gaussian(_v.astype(np.float64), sigma=_sig_bg)
        _num = gaussian(np.where(_v, sm, 0.0), sigma=_sig_bg)
        bg = np.where(_den > 1e-8, _num / np.maximum(_den, 1e-8), sm)
        return np.where(_v, np.abs(sm - bg), 0.0)
    bg = gaussian(sm, sigma=_sig_bg)
    return np.abs(sm - bg)


def _polar_offsets(angle0: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ring_idx, sector_idx, (dx, dy)) sample offsets in the directed frame.

    Ring i sits at ((i + 0.5) / N_RINGS) * R along sector j's centre ray
    ``angle0 + (j + 0.5) * 2*pi/N_SECTORS`` -- the rings x sectors layout every
    readout is indexed by (i * N_SECTORS + j).
    """
    ring: List[int] = []
    sect: List[int] = []
    dx: List[float] = []
    dy: List[float] = []
    for i, rr in enumerate(RING_RADII):
        for j, th0 in enumerate(SECTOR_CENTERS):
            th = angle0 + th0
            ring.append(i)
            sect.append(j)
            dx.append(rr * math.cos(th))
            dy.append(rr * math.sin(th))
    return (np.asarray(ring), np.asarray(sect),
            (np.asarray(dx), np.asarray(dy)))


def _sample_area(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                 radius: float) -> np.ndarray:
    """[M5] area pooling: mean over a small circular disk (>= 1 px
    radius) around every site -- a true local average instead of a
    bilinear point.
    [Upgrade #4/F18] the disk mask (dx^2 + dy^2 <= r^2) replaces the
    former square box: a box weights corners -- diagonal neighbours
    at sqrt(2)*r -- equally with axial ones, so the pooled value
    depended on the site's angle to the pixel grid; the disk is
    isotropic.  Out-of-frame disk pixels are dropped (mean over the
    in-frame remainder, as the box did)."""
    h, w = arr.shape[:2]
    r = max(1, int(round(float(radius))))
    _offs = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
             if dx * dx + dy * dy <= r * r]
    out = np.empty(len(xs), dtype=np.float64)
    for k, (x, y) in enumerate(zip(xs, ys)):
        ix = int(round(np.clip(float(x), 0.0, w - 1.0)))
        iy = int(round(np.clip(float(y), 0.0, h - 1.0)))
        _s = 0.0; _c = 0
        for _dx, _dy in _offs:
            _xx = ix + _dx; _yy = iy + _dy
            if 0 <= _xx < w and 0 <= _yy < h:
                _s += float(arr[_yy, _xx]); _c += 1
        out[k] = _s / max(_c, 1)
    return out


def _gabor_wavelengths(r: float) -> Tuple[float, float]:
    """[S2.2-5] BOUNDARY Gabor wavelengths (slot 56/57 pair): tied
    to support_r at 0.4r / 0.8r with a true Nyquist floor of 2 px.
    The former 4/8 px floors pinned both wavelengths at fixed
    pixel periods for every r <= 10, so small-support places all
    measured the same relative frequency.  Values at r=10 (4/8)
    and r=20 (8/16) are unchanged."""
    r = max(float(r), 0.5)
    return (max(2.0, 0.4 * r), max(2.0, 0.8 * r))


def _boundary_extended(gx, gy, grey, x0, y0, support_r, phi,
                       chroma_grad=None, hess=None,
                       valid=None, valid_col=None,
                       logopp_grad=None, want_valid: bool = False):
    """[Part 4 extended BOUNDARY module] 19 appended slots (see
    contracts.READOUT_DIMS_V1 note): chroma-only axial hist8,
    log(E_chroma/E_lum), weighted isophote-curvature moments
    (mean|k|, std k, frac|k|>2, signed imbalance; k dimensionless
    via support_r), lum orientation entropy, 2nd-harmonic tensor
    energy |sum mag*e^{i4t}|/sum mag, signed normal polarity
    (directed; flips under contrast reversal -- the unsigned axial
    hist8 slots alongside preserve reversal invariance), and normal
    textural phase (detrended lag-1 autocorrelation + Gabor energies
    at support-tied wavelengths -- 4/8 px at r=10 -- along the
    dominant normal).  Zeros (absent sentinel) when the gradient
    fields are unavailable, and the whole module abstains when the
    disk is mostly off-frame or below 50% valid luminance coverage
    [1D.1]; chroma slots (incl. the log ratio) abstain below 50%
    valid_col coverage of the disk.  ``valid``/``valid_col`` are
    full-frame pixel maps (None = no validity info, gate waived).
    [S2.2-6] ``logopp_grad`` (gx_o1, gy_o1, gx_o2, gy_o2 log-opponent
    gradient fields) puts out[8]'s chroma energy in the same
    dimensionless log units as e_lum (v3 vec[17] formulation);
    without it the legacy Lab/100 energy is used (arbitrary 1e-4
    unit offset in the log-ratio -- direct-caller fallback only).
    [S2.2-18] unit note: out[0:8] (chroma axial hist8) histograms
    the DIRECTION of the Lab A/B gradients (``chroma_grad``),
    while out[8] (log-ratio) uses the ENERGY of the matched
    ``logopp_grad`` fields -- direction and energy intentionally
    come from different chroma representations (Lab/opponent
    direction is what the hist8 bins; dimensionless log energy is
    what the ratio compares against e_lum)."""
    out = np.zeros(19, dtype=np.float64)
    #: [Commit F/F9] per-slot validity mask (returned only when
    #: want_valid; legacy callers keep the plain array).
    _valid19 = np.zeros(19, dtype=bool)

    def _done():
        return (out, _valid19) if want_valid else out

    if gx is None or gy is None:
        return _done()
    h, w = gx.shape[:2]
    r = max(float(support_r), 0.5)
    xa = max(0, int(math.floor(x0 - r))); xb = min(w, int(math.ceil(x0 + r)) + 1)
    ya = max(0, int(math.floor(y0 - r))); yb = min(h, int(math.ceil(y0 + r)) + 1)
    if xb <= xa or yb <= ya:
        return _done()
    yy, xx = np.mgrid[ya:yb, xa:xb]
    dxm = (xx - x0).astype(np.float64); dym = (yy - y0).astype(np.float64)
    rad = np.hypot(dxm, dym)
    disk = rad <= r
    if not disk.any():
        return _done()
    #: [1D.1 coverage gating] a disk mostly off-frame or mostly
    #: invalid luminance measures the image border, not the place:
    #: abstain (zeros) below 50% coverage (mirrors the atoms-side
    #: COVERAGE_RING_MIN).  Luminance statistics run over
    #: disk & valid (gradients are zeroed outside valid upstream,
    #: so this changes densities/gates, not the weighted moments).
    _n_disk = int(disk.sum())
    if _n_disk < 0.5 * math.pi * r * r:
        return _done()
    mask = disk
    if valid is not None:
        _vm = np.asarray(valid[ya:yb, xa:xb], dtype=bool)
        if _vm.shape == disk.shape:
            mask = disk & _vm
            if int(mask.sum()) < 0.5 * _n_disk:
                return _done()
    if not mask.any():
        return _done()
    gxm = np.asarray(gx[ya:yb, xa:xb], dtype=np.float64)[mask]
    gym = np.asarray(gy[ya:yb, xa:xb], dtype=np.float64)[mask]
    dxs = dxm[mask]; dys = dym[mask]; rads = rad[mask]
    mag = np.hypot(gxm, gym)
    tot = float(mag.sum())
    # --- chroma-only axial hist8 + log energy ratio -----------------
    #: [1D.1] energies are per-pixel DENSITIES over their own valid
    #: populations (lum: disk&valid; chroma: disk&valid_col) and the
    #: log-ratio floor is relative to total density -- the old
    #: absolute 1e-12 floor saturated out[8] to +-6 whenever one
    #: side was merely small (or absent).  Chroma slots incl.
    #: out[8] abstain (stay 0.0) unless valid_col covers >= half
    #: the disk.
    e_lum = float(np.sum(mag * mag)) / max(int(mask.sum()), 1)
    e_chr = 0.0
    _chr_e_floor = F9_CHROMA_HIST_MEAN_MIN ** 2
    _chroma_ok = False
    if chroma_grad is not None:
        cmask = disk
        if valid_col is not None:
            _cm = np.asarray(valid_col[ya:yb, xa:xb], dtype=bool)
            if _cm.shape == disk.shape:
                cmask = disk & _cm
        if int(cmask.sum()) >= 0.5 * _n_disk:
            _chroma_ok = True
            _o1x, _o1y, _o2x, _o2y = [np.asarray(f[ya:yb, xa:xb],
                                                 dtype=np.float64)[cmask] / 100.0
                                      for f in chroma_grad]
            jxx = _o1x * _o1x + _o2x * _o2x
            jyy = _o1y * _o1y + _o2y * _o2y
            jxy = _o1x * _o1y + _o2x * _o2y
            #: [Commit G2/F33] shared Di Zenzo tail (elementwise identical)
            _tr_c, disc, _coh_c, _ang_c = structure_tensor_stats(jxx, jyy, jxy)
            mag_c = np.sqrt(np.maximum(0.5 * (jxx + jyy + disc), 0.0))
            e_chr = (float(np.sum(mag_c * mag_c))
                     / max(int(cmask.sum()), 1))
            tot_c = float(mag_c.sum())
            #: [Commit F/F9] absolute mean-magnitude floor (was
            #: 1e-12 on the sum): noise chroma normalized to a
            #: full unit histogram before this gate.
            if tot_c / max(int(cmask.sum()), 1) >= F9_CHROMA_HIST_MEAN_MIN:
                _valid19[0:8] = True
                ang_c = (_ang_c - float(phi)) % math.pi
                idx = np.clip((ang_c / math.pi * 8).astype(np.int64), 0, 7)
                out[0:8] = np.bincount(idx, weights=mag_c, minlength=8) / tot_c
    if _chroma_ok and logopp_grad is not None:
        #: [S2.2-6] matched-units chroma energy: log-opponent
        #: gradient energy over the same cmask population, no
        #: arbitrary scale (mirrors v3_basis vec[17] exactly).
        _lo = [np.asarray(f[ya:yb, xa:xb], dtype=np.float64)[cmask]
               for f in logopp_grad]
        if _lo and all(_a.size == int(cmask.sum()) for _a in _lo):
            e_chr = float(sum(float(np.mean(_a * _a)) for _a in _lo))
            _chr_e_floor = F9_E_CHR_MIN
    #: [Commit F/F9] absolute energy floors: the ratio abstains
    #: only when BOTH energies are noise-level (it saturated to
    #: -6 on flat patches: noise/noise).  A pure-chroma signal
    #: (isoluminant edge, e_lum ~ 0 but e_chr large) still fires
    #: -- it is signal, not noise.  The chroma floor follows the
    #: units of whichever chroma energy was computed (logopp
    #: dimensionless vs legacy Lab/100).
    if _chroma_ok and (e_lum >= F9_E_LUM_MIN or e_chr >= _chr_e_floor):
        _floor = 1e-9 * (e_lum + e_chr) + 1e-18
        out[8] = float(np.clip(math.log((e_chr + _floor) / (e_lum + _floor)),
                               -6.0, 6.0))
        _valid19[8] = True
    # --- weighted isophote curvature moments ------------------------
    if hess is not None:
        _gxx, _gxy, _gyy = [np.asarray(f[ya:yb, xa:xb],
                                       dtype=np.float64)[mask] for f in hess]
        den = gxm * gxm + gym * gym
        #: [Remediation R1] ABSOLUTE noise-calibrated floor (same
        #: calibration as slot 27's grad_min gate at the placemap call
        #: site): the Commit-B purely-relative floor degenerated on
        #: flat noise -- median(den) ~1e-6 there made the threshold
        #: ~1e-18, admitting every pure-noise pixel (worse than the
        #: old absolute 1e-15).  The relative term is kept only as a
        #: never-binding guard for extreme-energy disks.
        _grad_min_cal = min(0.02, CURVATURE_GRAD_MIN
                            * max(1.0, (32.0 / max(float(r), 1e-6)) ** 2))
        _den_floor = max(_grad_min_cal ** 2,
                         1e-12 * (float(np.median(den)) if den.size else 0.0))
        ok = den > _den_floor
        if ok.any() and tot > 1e-12:
            kap = np.zeros_like(gxm)
            #: [Commit B/F16] k = kappa * support_r (dimensionless at
            #: the place scale; sigma2 = support_r/8 smoothing makes
            #: raw kappa scale as 1/sigma2, and support_r = 8*sigma2
            #: cancels that).  Same convention/scale as slot 27's
            #: place.curvature_norm (isophote_curvature now takes
            #: support_r, not the view extent [F14]).
            #: [Remediation R1] SIGN: slot 27 (isophote_curvature) carries
            #: a leading minus on this bracket; the extended module's
            #: copy omitted it, so slot 51 (signed imbalance) was
            #: systematically OPPOSITE to slot 27 despite both comments
            #: claiming the unified convention.  Minus restored.
            kap[ok] = -((_gxx[ok] * gym[ok] ** 2
                         - 2.0 * _gxy[ok] * gxm[ok] * gym[ok]
                         + _gyy[ok] * gxm[ok] ** 2)
                        / den[ok] ** 1.5) * r
            kap = np.clip(kap, -50.0, 50.0)
            wk = mag[ok]; kk = kap[ok]
            sw = float(wk.sum())
            if sw > 1e-12:
                mean = float(np.sum(wk * kk) / sw)
                meanabs = float(np.sum(wk * np.abs(kk)) / sw)
                out[9] = meanabs
                out[10] = float(np.sqrt(max(
                    float(np.sum(wk * (kk - mean) ** 2) / sw), 0.0)))
                out[11] = float(np.sum(wk[np.abs(kk) > 2.0]) / sw)
                out[12] = float(mean / meanabs) if meanabs > 1e-12 else 0.0
                _valid19[9:13] = True
                #: [Remediation R4] slot 12 (signed imbalance) is a
                #: 0.0 sentinel when meanabs ~ 0 -- do not claim it
                #: measured (slots 9-11 are defined there).
                if meanabs <= 1e-12:
                    _valid19[12] = False
    #: [Commit F/F9] absolute mean-magnitude floor over the lum
    #: population (was 1e-12 on the sum): entropy/harmonic/polarity
    #: below this are noise statistics dressed as measurements.
    if tot / max(int(mask.sum()), 1) < F9_LUM_MEAN_MAG_MIN:
        return _done()
    # --- lum orientation entropy + 2nd-harmonic energy --------------
    ang = np.arctan2(gym, gxm)
    ang_ax = (ang - float(phi)) % math.pi
    idx = np.clip((ang_ax / math.pi * 8).astype(np.int64), 0, 7)
    hist = np.bincount(idx, weights=mag, minlength=8) / tot
    nz = hist[hist > 1e-15]
    out[13] = float(-np.sum(nz * np.log(nz)) / math.log(8.0)) if len(nz) else 0.0
    out[14] = float(abs(np.sum(mag * np.exp(4j * ang))) / tot)
    _valid19[13] = True
    _valid19[14] = True
    # --- signed normal polarity (directed) --------------------------
    inner = rads > 1e-9
    if inner.any():
        cosrel = ((gxm[inner] * dxs[inner] + gym[inner] * dys[inner])
                  / np.maximum(mag[inner] * rads[inner], 1e-15))
        out[15] = float(np.sum(mag[inner] * cosrel) / tot)
        _valid19[15] = True
    # --- normal textural phase --------------------------------------
    jxx_m = float(np.mean(gxm * gxm)); jyy_m = float(np.mean(gym * gym))
    jxy_m = float(np.mean(gxm * gym))
    #: [Commit G2/F33] shared Di Zenzo tail angle
    _tr_m, _disc_m, _coh_m, th_n = structure_tensor_stats(jxx_m, jyy_m, jxy_m)
    nx, ny = math.cos(th_n), math.sin(th_n)
    R = max(int(round(r)), 1)
    tt = np.arange(-R, R + 1, dtype=np.float64)
    prof = _sample(np.asarray(grey, dtype=np.float64),
                   x0 + tt * nx, y0 + tt * ny)
    if len(prof) >= 5 and np.isfinite(prof).all():
        _A = np.column_stack([np.ones(len(tt)), tt])
        try:
            _coef, *_ = np.linalg.lstsq(_A, prof, rcond=None)
            resid = prof - _A @ _coef
        except np.linalg.LinAlgError:
            resid = prof - float(np.mean(prof))
        den = float(np.sum(resid * resid))
        #: [Commit F/F9] absolute resid-variance floor (was
        #: den > 1e-15, passed by any detrended noise): below it
        #: the profile carries no measurable texture phase.
        if den / max(len(resid), 1) >= F9_RESID_VAR_MIN:
            out[16] = float(np.clip(
                float(np.sum(resid[:-1] * resid[1:])) / den, -1.0, 1.0))
            _valid19[16] = True
            sabs = float(np.sum(np.abs(resid)))
            if sabs > 1e-15:
                _valid19[17:19] = True
                #: [1D.1+S2.2-5] wavelengths tied to support_r via
                #: _gabor_wavelengths (4/8 px at r=10, Nyquist floor
                #: 2 px): fixed pixel wavelengths measured a
                #: different relative frequency at every place scale.
                _lam1, _lam2 = _gabor_wavelengths(r)
                for _slot, _lam in ((17, _lam1), (18, _lam2)):
                    _ph = np.exp(-2j * math.pi * tt / _lam)
                    out[_slot] = float(np.clip(
                        abs(np.sum(resid * _ph)) / sabs, 0.0, 1.0))
    return _done()


def _structure_extended(loc, radii, x0, y0, support_r, phi, gx, gy,
                        chroma_grad, grad_mag, energy_scale,
                        img_shape, valid=None,
                        valid_col=None, want_valid: bool = False):
    """[Part 4 extended STRUCTURE module] 22 appended slots: contour
    tangent orientation hist (3 rings x 4 axial bins, landmark-sampled
    luminance gradient tangents), chromatic contour hists for the two
    Lab opponents o1/o2 (4 axial bins each), annulus valid-pixel
    fraction and annulus gradient energy (extent-scaled like the
    BOUNDARY sectors).  Zero slots abstain when their population is
    empty or below the per-ring landmark/energy floors [1D.3].
    ``valid``/``valid_col`` are full-frame pixel maps (None = legacy
    bounds-only behaviour for direct callers): out[20] then counts
    genuinely valid annulus pixels instead of merely in-frame ones,
    and the chromatic hists sample only valid_col landmarks."""
    out = np.zeros(22, dtype=np.float64)
    #: [Commit F/F9] per-slot validity (returned only when want_valid).
    _valid22 = np.zeros(22, dtype=bool)
    r = max(float(support_r), 0.5)
    if loc is not None and len(loc) and gx is not None and gy is not None:
        lx = np.asarray(loc[:, 0], dtype=np.float64)
        ly = np.asarray(loc[:, 1], dtype=np.float64)
        ring = np.clip((np.asarray(radii, dtype=np.float64) / r * 3.0)
                       .astype(np.int64), 0, 2)

        def _hist4(fx, fy):
            _gx = _sample(np.asarray(fx, dtype=np.float64), lx, ly)
            _gy = _sample(np.asarray(fy, dtype=np.float64), lx, ly)
            _m = np.hypot(_gx, _gy)
            _a = (np.arctan2(_gy, _gx) - float(phi)) % math.pi
            _b = np.clip((_a / math.pi * 4).astype(np.int64), 0, 3)
            return _b, _m

        #: [1D.3] tangent bins + magnitudes from ONE sampling pass
        #: (the old code ran _hist4 for the magnitudes, discarded
        #: its bins, and re-sampled both fields for the tangents).
        _tgx = _sample(np.asarray(gx, dtype=np.float64), lx, ly)
        _tgy = _sample(np.asarray(gy, dtype=np.float64), lx, ly)
        tm = np.hypot(_tgx, _tgy)
        tang = (np.arctan2(_tgy, _tgx) + math.pi / 2.0
                - float(phi)) % math.pi
        tb = np.clip((tang / math.pi * 4).astype(np.int64), 0, 3)
        #: [S2.2-8] luminance tangent landmarks gate by `valid`
        #: exactly as the opponent hists below gate by valid_col:
        #: shadow/clipped landmarks carry no measurable tangent.
        #: (valid=None keeps the legacy all-landmarks population.)
        _vok = np.ones(len(lx), dtype=bool)
        if valid is not None:
            _vok = (_sample(np.asarray(valid, dtype=np.float64),
                            lx, ly) >= 0.5)
        #: [1D.3 floors] a ring histogram from <3 landmarks, or
        #: from landmarks whose mean gradient magnitude is <2% of
        #: the place-wide landmark mean, is noise dressed as
        #: orientation: abstain (zeros).
        _lum_mean = float(np.mean(tm[_vok])) if tm[_vok].size else 0.0
        for ri in range(3):
            sel = (ring == ri) & _vok
            if int(np.count_nonzero(sel)) < 3:
                continue
            _rm = tm[sel]
            if (_lum_mean > 1e-12
                    and float(np.mean(_rm)) < 0.02 * _lum_mean):
                continue
            #: [Commit F/F9] absolute floor on top of the relative
            #: one: a noise-only place passes relative floors
            #: trivially (its own mean IS the noise level).
            if float(np.mean(_rm)) < F9_LUM_MEAN_MAG_MIN:
                continue
            s_w = float(_rm.sum())
            if s_w > 1e-12:
                out[ri * 4:(ri + 1) * 4] = (np.bincount(
                    tb[sel], weights=_rm, minlength=4) / s_w)
                _valid22[ri * 4:(ri + 1) * 4] = True
        if chroma_grad is not None:
            #: [1D.3] chromatic hists sample valid_col landmarks
            #: only (clipped/shadow landmarks carry no chroma).
            _lsel = np.ones(len(lx), dtype=bool)
            if valid_col is not None:
                _lsel = (_sample(np.asarray(valid_col, dtype=np.float64),
                                 lx, ly) >= 0.5)
            _o1x, _o1y, _o2x, _o2y = chroma_grad
            for _off, (_fx, _fy) in ((12, (_o1x, _o1y)), (16, (_o2x, _o2y))):
                _b, _m = _hist4(_fx, _fy)
                _mm = _m[_lsel]
                if len(_mm) < 3:
                    continue
                _cmean = float(np.mean(_m)) if _m.size else 0.0
                if (_cmean > 1e-12
                        and float(np.mean(_mm)) < 0.02 * _cmean):
                    continue
                #: [Commit F/F9] absolute floor (Lab-grad units).
                if float(np.mean(_mm)) < F9_CHROMA_MEAN_MAG_MIN:
                    continue
                s_w = float(_mm.sum())
                if s_w > 1e-12:
                    out[_off:_off + 4] = (np.bincount(
                        _b[_lsel], weights=_mm, minlength=4) / s_w)
                    _valid22[_off:_off + 4] = True
    # annulus valid fraction + energy
    h_img, w_img = img_shape[:2]
    xa = int(math.floor(x0 - r)); xb = int(math.ceil(x0 + r)) + 1
    ya = int(math.floor(y0 - r)); yb = int(math.ceil(y0 + r)) + 1
    yy, xx = np.mgrid[ya:yb, xa:xb]
    rho = np.hypot(xx - x0, yy - y0)
    ann = (rho > (2.0 / 3.0) * r) & (rho <= r)
    if ann.any():
        _valid22[20] = True
        in_frame = (ann & (xx >= 0) & (xx < w_img)
                    & (yy >= 0) & (yy < h_img))
        #: [1D.3] out[20] counts GENUINELY valid annulus pixels
        #: when a valid map is supplied -- shadow/clipped pixels are
        #: not evidence; the old code counted mere in-frame-ness.
        #: [S2.2-1] the denominator is the FULL geometric annulus
        #: (ann spans off-frame pixels too), so an annulus truncated
        #: by the frame edge reports proportionally lower coverage
        #: instead of a flattering in-frame-only mean.  Without a
        #: map the legacy bounds fraction is kept for direct
        #: callers.  The energy mean likewise runs over valid
        #: in-frame pixels.
        _vmask = in_frame
        _vv = (np.asarray(valid, dtype=bool) if valid is not None
               else None)
        if _vv is not None and _vv.shape == (h_img, w_img):
            if in_frame.any():
                _vsel = _vv[yy[in_frame], xx[in_frame]]
                out[20] = (float(np.count_nonzero(_vsel))
                           / float(ann.sum()))
                _vmask = np.zeros_like(in_frame)
                _vmask[in_frame] = _vsel
            else:
                out[20] = 0.0
        else:
            out[20] = float(in_frame.sum()) / float(ann.sum())
        if _vmask.any() and grad_mag is not None:
            _gm = np.asarray(grad_mag, dtype=np.float64)
            _xv = xx[_vmask]; _yv = yy[_vmask]
            out[21] = float(np.mean(_gm[_yv, _xv])) * float(energy_scale)
            _valid22[21] = True
    #: [Commit F/F9] want_valid returns (out, mask); default plain array.
    return (out, _valid22) if want_valid else out


def _readouts_for(*, place: Place, grey, grad_mag, L, A, B, act_map,
                  g, gids, nodes, graph_pts, dense_pts,
                  support_r: float, pool_mode: str = "area",
                  coarse_L=None, coarse_chroma=None,
                  side_ids=None, side_pts=None,
                  gx=None, gy=None, shade_grad=None, shade_floor=None,
                  chroma_grad=None, hess=None, raw_lab=None,
                  valid=None, valid_col=None, logopp_grad=None,
                  boundary_orient_mode: str = "hist8_soft",
                  boundary_flag_mode: str = "soft",
                                    surface_lum_only: bool = True,
                  structure_mode: str = "canonical_moments",
                  canonical_orientation: float = 0.0,
                  precomputed_flags=None) -> PlaceReadouts:
    #: [Part 3] v1-only: the _readouts_v2_for dispatch (and the whole
    #: v2 descriptor) was deleted; descriptor_version is validated by
    #: build_place_map against contracts.DESCRIPTOR_VERSIONS.
    if len(nodes) != len(dense_pts):
        #: [v2 fix] dense_pts and nodes must be the same filtered population
        #: (the old code passed core-filtered nodes with unfiltered points).
        raise ValueError("nodes (%d) and dense_pts (%d) length mismatch"
                         % (len(nodes), len(dense_pts)))
    x0, y0 = place.anchor
    phi = place.frame_angle
    ring_i, sect_j, (dxs, dys) = _polar_offsets(phi)
    xs = x0 + dxs * support_r
    ys = y0 + dys * support_r
    n24 = N_RINGS * N_SECTORS
    area_r = 0.35 * support_r / N_RINGS

    def _pool(arr: np.ndarray) -> np.ndarray:
        #: [Commit B/F8] off-frame polar sites abstain (0.0 absent
        #: sentinel) instead of reading the edge-clamped border.
        _off = ((xs < 0.0) | (xs > arr.shape[1] - 1.0)
                | (ys < 0.0) | (ys > arr.shape[0] - 1.0))
        if pool_mode == "area":
            _v = _sample_area(arr, xs, ys, area_r)
        else:
            _v = np.nan_to_num(_sample(arr, xs, ys, nan_off_frame=True),
                               nan=0.0)
        return np.where(_off, 0.0, _v)

    #: [Commit F/F9] per-site validity for the emitted slot masks:
    #: off-frame polar sites and sites with pooled validity < 0.5
    #: carry no measurement (their pooled value is the 0.0 absent
    #: sentinel by construction in _pool).
    _off24 = ((xs < 0.0) | (xs > grey.shape[1] - 1.0)
              | (ys < 0.0) | (ys > grey.shape[0] - 1.0))
    _pv24 = (_pool(np.asarray(valid, dtype=np.float64))
             if valid is not None else None)
    _pvc24 = (_pool(np.asarray(valid_col, dtype=np.float64))
              if valid_col is not None else None)
    _site_lum_ok = ~_off24 if _pv24 is None else (~_off24 & (_pv24 >= 0.5))
    _site_col_ok = ~_off24 if _pvc24 is None else (~_off24 & (_pvc24 >= 0.5))

    # BOUNDARY: 24 sector gradient densities + corner + junction + SIGNED
    # figure-side border ownership + the stored scale-normalized curvature.
    boundary = np.zeros(BOUNDARY_DIM, dtype=np.float64)
    #: [Finding E] scale-normalized contrast: raw per-pixel gradient
    #: magnitude scales as 1/support_r (the same object blurred over 2x
    #: the pixels halves it), so it is multiplied by the PER-PLACE
    #: scale support_r / SUPPORT_FRAC [Commit B/F14] -- the old
    #: view-global extent (max(w,h)) made sector magnitudes swallow
    #: the frame size while grad_mag was pooled on support_r.
    #: curvature_norm (slot 27) uses the same per-place scale.
    _pm_scale = float(support_r) / SUPPORT_FRAC
    boundary[:n24] = _pool(grad_mag) * _pm_scale
    if precomputed_flags is not None:
        flags = precomputed_flags
    else:
        near_ids = [gids[k] for k in np.flatnonzero(
            _near_mask(graph_pts, x0, y0, support_r))]
        if side_pts is not None and len(side_pts) and side_ids:
            near_ids.extend(u for u, k in zip(side_ids,
                                              _near_mask(side_pts, x0, y0,
                                                         support_r)) if k)
        flags = _graph_flags(g, near_ids, flag_mode=boundary_flag_mode,
                                              place_xy=(float(x0), float(y0)),
                             support_r=support_r)
    boundary[n24] = flags["corner"]
    boundary[n24 + 1] = flags["junction"]
    boundary[n24 + 2] = flags["border_own"]
    boundary[n24 + 3] = place.curvature_norm
    #: [v2.1] junction type split: T = occlusion boundary, Y/L/ARROW =
    #: 3D-vertex / corner-in-depth cue (kept alongside the all-junction slot).
    boundary[n24 + 4] = flags["t_junction"]
    boundary[n24 + 5] = flags["vertex_junction"]
    #: [v2.2] end-stopped contour termination presence.
    boundary[n24 + 6] = flags["termination"]
    #: [v2.2] 8-bin axial oriented-energy histogram (slots 31..38), rotated
    #: into the Place's directed frame exactly like the polar sectors.
    _oh, _orient_ok = _oriented_energy_hist(
        gx, gy, x0, y0, support_r, phi=phi, mode=boundary_orient_mode,
        want_valid=True)
    boundary[n24 + 7:n24 + 7 + ORIENT_BINS] = _oh
    #: [Part 4 extended] BOUNDARY module appended at slot 39 (see
    #: _boundary_extended): chroma hist8 + logratio + curvature
    #: moments + entropy/harmonic/polarity/phase.
    _bx = n24 + 7 + ORIENT_BINS
    _bx_out, _bx_valid = _boundary_extended(
        gx, gy, grey, x0, y0, support_r, phi,
        chroma_grad=chroma_grad, hess=hess,
        valid=valid, valid_col=valid_col, logopp_grad=logopp_grad,
        want_valid=True)
    boundary[_bx:_bx + 19] = _bx_out

    # COLOUR: interleaved [a0,b0,a1,b1,...] sector pairs (24 x 2 = 48) +
    # nearest dense chroma-EDGE orientation AXIALLY encoded (cos 2theta,
    # sin 2theta, coh; zeros when absent; Finding G) rotated by -2*phi into
    # the Place canonical frame + the anchor's own Lab (L,a,b).
    colour = np.zeros(COLOUR_DIM, dtype=np.float64)
    n48 = n24 * 2
    colour[0:n48:2] = _pool(A)
    colour[1:n48:2] = _pool(B)
    h, w = grey.shape
    ix = int(round(np.clip(x0, 0, w - 1)))
    iy = int(round(np.clip(y0, 0, h - 1)))
    #: [Commit C/F12] COLOUR[48:51] pools the axial chroma-edge
    #: orientation (Di Zenzo tensor over both Lab opponents at the
    #: polar sites, tangent-aligned like the dense bank) on BOTH
    #: fresh and tracked builds.  The nearest-DenseNode read
    #: (_nearest_dense_chroma, DELETED) was dead (0,0,0) on every
    #: zero-Gabor tracked build and a single-node sample on fresh
    #: ones; the pooled estimator measures the same quantity from
    #: the gradient fields both paths already carry.
    if chroma_grad is not None:
        ch_c, ch_s, ch_coh = _pooled_chroma_orientation(
            chroma_grad, xs, ys, valid_col=valid_col)
    else:
        ch_c, ch_s, ch_coh = (0.0, 0.0, 0.0)
    ch_c2, ch_s2 = math.cos(2.0 * phi), math.sin(2.0 * phi)
    colour[n48] = ch_c * ch_c2 + ch_s * ch_s2
    colour[n48 + 1] = -ch_c * ch_s2 + ch_s * ch_c2
    colour[n48 + 2] = ch_coh
    #: [audit 1D] lightly smoothed (3x3 box) anchor Lab: a single pixel
    #: is noisy for colour_continues/contrast_step decisions downstream.
    colour[n48 + 3:n48 + 6] = (_box_mean(L, ix, iy),
                               _box_mean(A, ix, iy),
                               _box_mean(B, ix, iy))
    #: [v2.1] coarse low-frequency colour summary (sigma = support_r / 2):
    #: L* mean, L* contrast (std over the 24 sites) and coarse chroma mean.
    if coarse_L is None:
        coarse_L = L
    if coarse_chroma is None:
        coarse_chroma = np.hypot(np.asarray(A, dtype=np.float64),
                                 np.asarray(B, dtype=np.float64))
    cl = _pool(np.asarray(coarse_L, dtype=np.float64))
    cc = _pool(np.asarray(coarse_chroma, dtype=np.float64))
    colour[n48 + 6] = float(cl.mean())
    colour[n48 + 7] = float(cl.std())
    colour[n48 + 8] = float(cc.mean())
    #: [Part 4 extended + 1B.2 + 1D.2] COLOUR centre-surround
    #: identity at slots 57..59: inner ring (ring 0) vs outer rings
    #: (1-2) contrast of the RAW Lab fields -- genuinely raw
    #: (``raw_lab`` threaded from the builder; never
    #: constancy-corrected, so the identity cannot drift with the
    #: illuminant estimate; falls back to the readout L/A/B fields
    #: for direct callers).  ΔL signed outer-inner (/100);
    #: dAB = ||mean(A,B)_outer - mean(A,B)_inner|| (/100) -- a
    #: VECTOR norm, so a pure hue rotation at constant chroma
    #: magnitude counts (the old |mean(hypot) difference| missed
    #: it entirely); chroma_share = dAB / (|ΔL| + dAB) separating
    #: shadow layouts (ΔL only) from material layouts (dAB).
    #: [1D.2 gating] a site enters only if its pooled valid AND
    #: valid_col support is >= 50%; each ring needs >= 50% of its
    #: sites valid or all three slots abstain (stay 0.0).  Direct
    #: callers without validity maps keep legacy behaviour.
    _inner = ring_i == 0
    _outer = ~_inner
    _site_ok = None
    if valid is not None or valid_col is not None:
        _site_ok = np.ones(ring_i.shape, dtype=bool)
        if valid is not None:
            _site_ok &= _pool(np.asarray(valid, dtype=np.float64)) >= 0.5
        if valid_col is not None:
            _site_ok &= (_pool(np.asarray(valid_col, dtype=np.float64))
                         >= 0.5)

    def _sel(_m):
        if _site_ok is None:
            return _m
        _s = _m & _site_ok
        return _s if int(_s.sum()) >= 0.5 * max(int(_m.sum()), 1) else None

    _sel_in, _sel_out = _sel(_inner), _sel(_outer)
    _c59_ok = False
    if (_sel_in is not None and _sel_out is not None
            and _sel_in.any() and _sel_out.any()):
        if raw_lab is not None:
            _Lr, _Ar, _Br = raw_lab
        else:
            _Lr, _Ar, _Br = L, A, B
        _lraw = _pool(np.asarray(_Lr, dtype=np.float64))
        _araw = _pool(np.asarray(_Ar, dtype=np.float64))
        _braw = _pool(np.asarray(_Br, dtype=np.float64))
        _dL = float(np.mean(_lraw[_sel_out]) - np.mean(_lraw[_sel_in]))
        _v_in = np.array([float(np.mean(_araw[_sel_in])),
                          float(np.mean(_braw[_sel_in]))])
        _v_out = np.array([float(np.mean(_araw[_sel_out])),
                           float(np.mean(_braw[_sel_out]))])
        _dAB = float(np.linalg.norm(_v_out - _v_in))
        colour[n48 + 9] = _dL / 100.0
        colour[n48 + 10] = _dAB / 100.0
        _den = abs(_dL) + _dAB
        #: [Commit F/F9] absolute contrast floor for the share
        #: ratio: below 1 Lab unit total contrast the share is a
        #: noise/noise ratio (was den > 1e-9, passed by any noise).
        _c59_ok = _den >= F9_COLOUR_SHARE_DEN_MIN
        colour[n48 + 11] = float(_dAB / _den) if _c59_ok else 0.0
    #: [1D.5a] edge-sided oriented chroma contrast at slot 60: split
    #: the polar sites by the dominant gradient NORMAL at the place
    #: (pooled structure tensor over the disk sites), then the Lab
    #: VECTOR contrast ||mean(A,B)_plus - mean(A,B)_minus||/100
    #: ACROSS the edge -- the centre-surround slots (57..59) cannot
    #: see a lateral edge passing beside the anchor.  Same
    #: valid-site gating as 57..59 (_sel); abstains (0.0) when the
    #: tensor is incoherent (no dominant normal: isotropic/flat
    #: places), a side lacks >=50% valid sites, or a side is empty.
    #: [S2.2-7] the tensor is the pooled multi-channel Di Zenzo sum
    #: (log-luminance + log-opponent chroma, matched dimensionless
    #: units) so a pure ISOLUMINANT edge (zero luminance gradient)
    #: still orients the split; the luminance-only tensor abstained
    #: on exactly those edges.  Lab-grad fallback when no
    #: log-opponent fields are threaded.
    _c60_ok = False
    if gx is not None and gy is not None:
        _gx2 = np.asarray(gx, dtype=np.float64)
        _gy2 = np.asarray(gy, dtype=np.float64)
        _txx = float(np.mean(_pool(_gx2 * _gx2)))
        _tyy = float(np.mean(_pool(_gy2 * _gy2)))
        _txy = float(np.mean(_pool(_gx2 * _gy2)))
        _ch_pairs = None
        if logopp_grad is not None:
            _ch_pairs = ((logopp_grad[0], logopp_grad[1]),
                         (logopp_grad[2], logopp_grad[3]))
        elif chroma_grad is not None:
            #: [S2.2-16] Lab A/B gradients run ~100x the log-opponent
            #: scale; rescale to the Lab/100 convention so the
            #: fallback tensor stays in matched units with the
            #: log-luminance term (unscaled, chroma swamped the
            #: tensor by ~1000x whenever logopp_grad was absent).
            _ch_pairs = tuple(
                (np.asarray(_cgx, dtype=np.float64) / 100.0,
                 np.asarray(_cgy, dtype=np.float64) / 100.0)
                for _cgx, _cgy in ((chroma_grad[0], chroma_grad[1]),
                                   (chroma_grad[2], chroma_grad[3])))
        if _ch_pairs is not None:
            for _cgx, _cgy in _ch_pairs:
                _cgx2 = np.asarray(_cgx, dtype=np.float64)
                _cgy2 = np.asarray(_cgy, dtype=np.float64)
                _txx += float(np.mean(_pool(_cgx2 * _cgx2)))
                _tyy += float(np.mean(_pool(_cgy2 * _cgy2)))
                _txy += float(np.mean(_pool(_cgx2 * _cgy2)))
        _tr = _txx + _tyy
        _coh_e = (math.hypot(_txx - _tyy, 2.0 * _txy) / _tr
                  if _tr > 1e-12 else 0.0)
        if _tr > 1e-12 and _coh_e >= 0.30:
            _thn = 0.5 * math.atan2(2.0 * _txy, _txx - _tyy)
            _proj = dxs * math.cos(_thn) + dys * math.sin(_thn)
            _sp = _sel(_proj > 1e-9)
            _sm = _sel(_proj < -1e-9)
            if (_sp is not None and _sm is not None
                    and _sp.any() and _sm.any()):
                if raw_lab is not None:
                    _Ar2, _Br2 = raw_lab[1], raw_lab[2]
                else:
                    _Ar2, _Br2 = A, B
                _a2 = _pool(np.asarray(_Ar2, dtype=np.float64))
                _b2 = _pool(np.asarray(_Br2, dtype=np.float64))
                _vp = np.array([float(np.mean(_a2[_sp])),
                                float(np.mean(_b2[_sp]))])
                _vm2 = np.array([float(np.mean(_a2[_sm])),
                                 float(np.mean(_b2[_sm]))])
                colour[n48 + 12] = float(
                    np.linalg.norm(_vp - _vm2)) / 100.0
                _c60_ok = True

    # SURFACE: 24 sector dense-activity + roughness + isotropy + mean
    # activity + mean coh + mean cos2phi + mean sin2phi (M4: slot names as
    # built).  The (cos 2phi, sin 2phi) pair is the double-angle fold /
    # chroma-edge orientation rotated by -2*frame_angle into the canonical frame.
    surface = np.zeros(SURFACE_DIM, dtype=np.float64)
    sc2, ss2 = math.cos(2.0 * phi), math.sin(2.0 * phi)
    if act_map is not None:
        surface[:n24] = _pool(act_map)
        mean = float(surface[:n24].mean())
        surface[n24] = float(np.clip(surface[:n24].std()
                                     / (abs(mean) + RGH_FLOOR), 0.0, 50.0))
    near_d = _near_mask(dense_pts, x0, y0, support_r)
    thetas = [float(n.theta) for n, nd in zip(nodes, near_d) if nd]
    cohs = [float(n.coh) for n, nd in zip(nodes, near_d) if nd]
    _surf_tr = 0.0
    if surface_lum_only and gx is not None and gy is not None:
        h_g, w_g = grey.shape
        ix = int(round(np.clip(x0, 0, w_g - 1)))
        iy = int(round(np.clip(y0, 0, h_g - 1)))
        r_box = max(1, int(round(support_r / 2.0)))
        y_min, y_max = max(0, iy - r_box), min(h_g, iy + r_box + 1)
        x_min, x_max = max(0, ix - r_box), min(w_g, ix + r_box + 1)
        jxx = float(np.mean(gx[y_min:y_max, x_min:x_max] ** 2))
        jyy = float(np.mean(gy[y_min:y_max, x_min:x_max] ** 2))
        jxy = float(np.mean(gx[y_min:y_max, x_min:x_max] * gy[y_min:y_max, x_min:x_max]))
        tr = jxx + jyy
        _surf_tr = tr
        #: [Commit C/F11] SURFACE[26] is the TRUE mean activity (mean
        #: of the 24 pooled act_map sector values -- the same quantity
        #: the non-lum path writes from node activities) on BOTH
        #: paths.  The lum path previously wrote the tensor trace tr
        #: here (an energy, ~10-100x the activity scale), which
        #: starved the SURFACE_ACT_STEP_MIN=0.05 fold-step gate to a
        #: 0.000 firing fraction.  Slots [25]=1-strength and
        #: [27]=strength are RETAINED as metadata readings but are
        #: retired from feature_dims (contracts.FEATURE_META_DIMS_V1)
        #: -- they are one number written twice.
        surface[n24 + 2] = float(surface[:n24].mean())
        if tr > 1e-12:
            c2 = (jxx - jyy) / tr
            s2 = 2.0 * jxy / tr
            strength = min(1.0, math.hypot(c2, s2))
            surface[n24 + 1] = float(np.clip(1.0 - strength, 0.0, 1.0))
            surface[n24 + 3] = strength
            surface[n24 + 4] = c2 * sc2 + s2 * ss2
            surface[n24 + 5] = -c2 * ss2 + s2 * sc2
        else:
            surface[n24 + 1] = 1.0
    elif thetas:
        #: [AUDIT 3] axial fold phase CIRCULAR: the mean of (cos 2phi, sin
        #: 2phi) over nearby dense orientations -- no wrap-around at the
        #: 0/pi seam (raw radians averaged across it would).
        c2 = float(np.mean(np.cos(2.0 * np.asarray(thetas))))
        s2 = float(np.mean(np.sin(2.0 * np.asarray(thetas))))
        strength = math.hypot(c2, s2)                    # axial vector strength
        #: [v2.1] shrink by n/(n + ISOTROPY_SHRINK): one noisy node cannot
        #: force isotropy to 0.0.
        n_th = float(len(thetas))
        strength *= n_th / (n_th + ISOTROPY_SHRINK)
        surface[n24 + 1] = float(np.clip(1.0 - strength, 0.0, 1.0))   # isotropy
        acts = [float(n.activity) for n, nd in zip(nodes, near_d) if nd]
        surface[n24 + 2] = float(np.mean(acts)) if acts else 0.0
        surface[n24 + 3] = float(np.mean(cohs))
        #: canonical-frame double-angle orientation (-2*frame_angle)
        surface[n24 + 4] = c2 * sc2 + s2 * ss2             # canonical cos 2th
        surface[n24 + 5] = -c2 * ss2 + s2 * sc2            # canonical sin 2th
    else:
        surface[n24 + 1] = 1.0                            # no structure: isotropic
        #: fold slots stay 0.0 -- the absent sentinel (no direction claimed)

    # SURFACE [v2.2]: smooth-shading gradient magnitude + direction in the
    # Place's directed frame (slots 30..32), from the coarse L* gradient.
    _shade_q = 0.0
    #: [D3c] effective shade floor: the absolute F9 floor, raised by the
    #: frame's measured floor (med + 1.25*MAD of the pooled shade-gradient
    #: field, computed in placemap.py) when supplied.  Applied
    #: BEFORE _pm_scale amplification -- studio-backdrop micro-shading
    #: at/below the frame floor now reads slot 30 = 0 (abstained below)
    # instead of an amplified noise claim on every background place.
    _shade_floor_eff = F9_SHADE_Q_MIN
    if shade_floor is not None and math.isfinite(float(shade_floor)):
        _shade_floor_eff = max(_shade_floor_eff, float(shade_floor))
    if shade_grad is not None:
        sgx, sgy = shade_grad
        mx = float(np.mean(_pool(np.asarray(sgx, dtype=np.float64))))
        my = float(np.mean(_pool(np.asarray(sgy, dtype=np.float64))))
        cf, sf = math.cos(phi), math.sin(phi)
        lx = mx * cf + my * sf
        ly = -mx * sf + my * cf
        q = math.hypot(lx, ly)
        _shade_q = q
        surface[n24 + 6] = (max(0.0, q - _shade_floor_eff) * _pm_scale
                            if q > _shade_floor_eff else 0.0)
        #: [Commit F/F9] absolute shade-magnitude floor for the
        #: direction slots (was q > 1e-12: pure noise got a
        #: full-length direction on every place).
        #: [E2] strict >: at q == floor the reading abstains
        #: (slots 30-32), exactly mirroring slot 30's branch above
        #: and the validity gates below -- previously the boundary
        #: kept slot 30 valid-at-0.0 and set the direction.
        if q > _shade_floor_eff:
            surface[n24 + 7] = lx / q
            surface[n24 + 8] = ly / q

    # STRUCTURE: normalized object-centered position + local landmark density
    # + elongation.  [v2.2] slot 3 is the fraction of the view's graph/side-car
    # nodes lying inside this Place's support disk: len(loc) / N_total.  This
    # varies smoothly in [0, 1] even on dense ETH-80 patches (median ~123
    # nodes, where 1 - exp(-n) pegged at 1.0) and is NOT the tautological
    # fixed fraction of support_r.
    structure = np.zeros(STRUCTURE_DIM, dtype=np.float64)
    structure[0] = place.r_norm
    if structure_mode == "canonical_moments":
        th_canon = 2.0 * (place.theta - canonical_orientation)
        structure[1] = math.cos(th_canon)
        structure[2] = math.sin(th_canon)
    else:
        structure[1] = math.cos(place.theta)
        structure[2] = math.sin(place.theta)
    loc_all = graph_pts
    if side_pts is not None and len(side_pts):
        loc_all = np.vstack([graph_pts, side_pts]) if len(graph_pts) \
            else np.asarray(side_pts, dtype=np.float64)
    loc = loc_all[_near_mask(loc_all, x0, y0, support_r)]
    n_total_view = len(graph_pts) + (len(side_pts) if side_pts is not None
                                     else 0)
    if n_total_view >= 1:
        structure[3] = float(np.clip(len(loc) / float(n_total_view),
                                     0.0, 1.0))
    if len(loc) >= 2:
        if len(loc) >= 3:
            cov = np.cov((loc - loc.mean(axis=0)).T)
            ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
            structure[4] = float(np.clip(
                1.0 - (ev[1] / ev[0] if ev[0] > 1e-12 else 1.0), 0.0, 1.0))
    # Local organization: directional dispersion and radial alignment of
    # neighboring landmarks, not photometric or contour-energy histograms.
    offsets = loc - np.array([x0, y0])
    radii = np.linalg.norm(offsets, axis=1)
    #: NB: named rad_ok, NOT valid -- `valid` is the 2-D validity
    #: map parameter threaded to _structure_extended below; a local
    #: 1-D mask of the same name would shadow it (audit item S2.2-1).
    rad_ok = radii > 1e-6
    if np.count_nonzero(rad_ok) >= 2:
        directions = offsets[rad_ok] / radii[rad_ok, None]
        structure[5] = np.clip(1.0 - np.linalg.norm(directions.mean(axis=0)), 0, 1)
        radial = np.array([math.cos(place.theta), math.sin(place.theta)])
        structure[6] = np.mean((directions @ radial) ** 2)
    #: [Part 4 extended] STRUCTURE module appended at slot 7 (tangent
    #: hist 3x4 + opponent contour hists 4+4 + annulus valid/energy).
    #: [Commit G2/F29] cryptic _sxl alias renamed _sx_pts (same object)
    _sx_pts = loc if len(loc_all) else loc_all
    _sx_out, _sx_valid = _structure_extended(
        _sx_pts,
        (np.linalg.norm(_sx_pts - np.array([x0, y0]), axis=1)
         if len(_sx_pts) else np.zeros(0)),
        x0, y0, support_r, phi, gx, gy, chroma_grad, grad_mag,
        #: [Commit B/F14] per-place energy scale (was view extent)
        _pm_scale, grey.shape,
        valid=valid, valid_col=valid_col, want_valid=True)
    structure[7:29] = _sx_out
    #: [Commit F/F9] per-slot validity masks (see
    #: contracts.PlaceReadouts).  True = measured, False = abstained.
    _bvalid = np.ones(BOUNDARY_DIM, dtype=bool)
    _bvalid[:n24] = _site_lum_ok
    if gx is not None and gy is not None:
        _amx = float(_sample(np.asarray(gx, dtype=np.float64),
                             np.array([x0]), np.array([y0]))[0])
        _amy = float(_sample(np.asarray(gy, dtype=np.float64),
                             np.array([x0]), np.array([y0]))[0])
        #: slot 27's calibrated grad floor, mirrored from the
        #: placemap call site (isophote_curvature grad_min)
        _gmin27 = min(0.02, CURVATURE_GRAD_MIN
                      * max(1.0, (32.0 / max(float(support_r), 1e-6)) ** 2))
        if math.hypot(_amx, _amy) < _gmin27:
            _bvalid[n24 + 3] = False
        else:
            #: [Remediation R4] mirror isophote_curvature's second
            #: gate: curv_norm is 0.0 (no claim) when the placemap
            #: coherence (same _polarity_and_coherence call,
            #: half_win=support_r) is below CURVATURE_COHERENCE_MIN.
            _, _coh27 = _polarity_and_coherence(
                np.asarray(gx, dtype=np.float64),
                np.asarray(gy, dtype=np.float64), x0, y0, support_r)
            if _coh27 < CURVATURE_COHERENCE_MIN:
                _bvalid[n24 + 3] = False
    else:
        _bvalid[n24 + 3] = False
    _bvalid[n24 + 7:n24 + 7 + ORIENT_BINS] = bool(_orient_ok)
    _bvalid[_bx:_bx + 19] = _bx_valid

    _cvalid = np.ones(COLOUR_DIM, dtype=bool)
    _cvalid[0:n48:2] = _site_col_ok
    _cvalid[1:n48:2] = _site_col_ok
    _col_ok_frac = (float(np.mean(_pvc24 >= 0.5))
                    if _pvc24 is not None else 1.0)
    if chroma_grad is None or _col_ok_frac < 0.5:
        _cvalid[n48:n48 + 3] = False
    if _col_ok_frac < 0.5:
        #: whole-channel abstention (mirrors continuity's F4 rule:
        #: <50% colour-valid support carries no colour identity)
        _cvalid[:] = False
    elif valid_col is not None:
        _avc = float(_sample(np.asarray(valid_col, dtype=np.float64),
                             np.array([x0]), np.array([y0]))[0])
        if _avc < 0.5:
            _cvalid[n48 + 3:n48 + 6] = False
    if _sel_in is None or _sel_out is None:
        _cvalid[n48 + 9:n48 + 12] = False
    elif not _c59_ok:
        _cvalid[n48 + 11] = False
    if not _c60_ok:
        _cvalid[n48 + 12] = False

    _svalid = np.ones(SURFACE_DIM, dtype=bool)
    _svalid[:n24] = _site_lum_ok
    if float(np.mean(_site_lum_ok)) < 0.5:
        _svalid[n24:n24 + 6] = False
    #: [Remediation R4] on the lum-only path the [24:30] block reads
    #: the gx/gy structure tensor: no tensor (gx/gy absent) or a
    #: zero trace leaves the sentinel values, not measurements.
    if surface_lum_only and (gx is None or gy is None
                             or _surf_tr <= 1e-12):
        _svalid[n24:n24 + 6] = False
    if shade_grad is None:
        #: [Remediation R4] slot 30 is a shade reading: abstain
        #: whenever no shade field was supplied at all.
        _svalid[n24 + 6] = False
    elif _shade_q <= _shade_floor_eff:
        #: [D3c] at/below the calibrated/measured floor the magnitude
        #: is backdrop noise, not shading: slot 30 abstains with it.
        #: [E2] <= (boundary abstains; see direction gate above).
        _svalid[n24 + 6] = False
    if shade_grad is None or _shade_q <= _shade_floor_eff:
        _svalid[n24 + 7:n24 + 9] = False

    _tvalid = np.ones(STRUCTURE_DIM, dtype=bool)
    _tvalid[3] = n_total_view >= 1
    _tvalid[4] = len(loc) >= 3
    _rad_ok_n = int(np.count_nonzero(rad_ok))
    _tvalid[5] = _rad_ok_n >= 2
    _tvalid[6] = _rad_ok_n >= 2
    _tvalid[7:29] = _sx_valid

    return PlaceReadouts(place_id=place.place_id, boundary=tuple(boundary),
                         colour=tuple(colour), surface=tuple(surface),
                         structure=tuple(structure),
                         boundary_valid=tuple(_bvalid),
                         colour_valid=tuple(_cvalid),
                         surface_valid=tuple(_svalid),
                         structure_valid=tuple(_tvalid))


def _near_mask(pts: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    if not len(pts):
        return np.zeros(0, dtype=bool)
    return np.hypot(pts[:, 0] - x, pts[:, 1] - y) <= r


def _sidecar_positions(g) -> Tuple[List[int], np.ndarray]:
    """[v2.2] Higher-tier detection positions as a READ-ONLY side-car.

    Reads ``g.node_positions`` (every graph node's minted (x, y), populated by
    ``graph.build.build_graph`` from the ConceptGraph position map).  Never
    touches ``g.subgraph.anchor_of_node`` or any Stage 4/5 output.  Returns
    ``(sorted node ids, (N, 2) points)`` for every node with a finite
    position; an empty list/array when the graph carries no side-car.
    """
    raw = getattr(g, "node_positions", None) or {}
    sigs = getattr(g, "sigs", None)
    ids: List[int] = []
    pts: List[Tuple[float, float]] = []
    for u in sorted(raw, key=lambda k: int(k)):
        #: [v2.2 fix] pruned/stale ConceptGraph positions without a graph
        #: signature are skipped, so they never enter candidates as "sample".
        if sigs is not None and int(u) not in sigs:
            continue
        p = raw[u]
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            ids.append(int(u))
            pts.append((x, y))
    arr = (np.asarray(pts, dtype=np.float64).reshape(-1, 2) if pts
           else np.zeros((0, 2), dtype=np.float64))
    return ids, arr


#: [D3a] soft-mode presence rate for _graph_flags (see the calibration
#: note there): one count reads 0.139, two counts 0.259, against the
#: downstream 0.2 flag threshold.
_PRES_SOFT_RATE: float = 0.15

#: [FIX-7] per-kind soft rates.  D3a's global 0.15 correctly de-saturated
#: the dense kinds (corner/junction/termination/vertex_junction: one
#: nearby node no longer flags a place), but it also buried the RARE
#: cue: a single true T-junction in a support disk read 0.139 < 0.2 and
#: vanished, though one T-contact is strong occlusion evidence, not
#: noise.  t_junction keeps the sensitive 0.25 rate (cnt=1 -> 0.221 >
#: 0.2); the dense kinds stay at the calibrated 0.15.
_PRES_SOFT_RATES: Dict[str, float] = {"t_junction": 0.25}


def _presence(count: int) -> float:
    """[v2.2] Bounded saturated presence in [0, 1): 1 - exp(-count).

    Replaces the sparse-landmark fraction count/all_nodes, whose denominator
    was dominated by the dense field (a single corner read ~0.008 and never
    reached the old 0.25 trigger).
    """
    return float(1.0 - math.exp(-max(int(count), 0)))


def _graph_flags(g, near_ids: Sequence[int], *,
                 flag_mode: str = "kernel",
                                  place_xy: Optional[Tuple[float, float]] = None,
                 support_r: Optional[float] = None) -> Dict[str, float]:
    """Bounded corner/junction/termination presence + T/3D-vertex presence
+ SIGNED border ownership (M6).

    ``border_own`` is the strength-weighted MEAN signed ownership scalar of
    nearby BORDER_OWNERSHIP detections, decoded exactly as
    ``perception.ownership.ownership_signed`` does from the second quantized
    slot ``(bin + 0.5) / 8 * 2 - 1`` in [-1, 1].

    Exact convention (verified against perception/ownership.py and
    lenses/v2.py): the scalar is ENTITY-vs-NEIGHBOUR ownership of that
    detection (+1 = the detection's own entity/alpha is the figure side,
    -1 = its named neighbour in rho is the figure side), NOT a bearing in
    the Place's radial frame.  The signed bins are therefore the SAME
    scalar convention for every detection regardless of travel orientation,
    so averaging is well defined; strength weights (slot 3 bin centre) keep
    weak detections from dominating.  Opposite-valued detections legitimately
    cancel toward 0 (ambiguous/conflicting ownership).  0.0 = no detection
    nearby (absent sentinel).  This replaces the old unsigned PRESENCE
    fraction that made the figure-ground sign unrecoverable from readouts.

    [Finding F] ``corner`` reads ``class_ in {CORNER, CORNERPOINT}`` from
    the signature slots; those classes come from ``lenses.corner_lens``
    (wired by the graph writer), NOT from the Contour/Curve
    lenses, so a legitimate 0 stays 0.

    [v2.1 audit] junction SUBTYPE (T occlusion vs Y/L/Arrow 3D vertex) is
    read from ``s[0]`` = ``Detection.k``, because ``lenses/v2.py`` keeps
    the signature class_ as "JUNCTION" and carries the family in ``k``.
    ``s[1].class_`` is only a fallback for generic/synthetic signatures.
    """
    counts = {"corner": 0, "junction": 0, "border_own": 0, "n": 0,
              "bo_w": 0.0, "bo_sum": 0.0, "bo_vx": 0.0, "bo_vy": 0.0,
              "bo_vec_w": 0.0,
              "t_junction": 0, "vertex_junction": 0, "termination": 0}
    #: [Remediation R1/F23] signature-junction positions (support-cell
    #: keys) so sidecar records for the SAME physical junction (minted
    #: both as a graph signature node and as an observation sidecar)
    #: are not counted twice below.  Cell semantics mirror
    #: extract_form_cues' across-place dedup (support-sized cells).
    _node_pos = getattr(g, "node_positions", None) or {}
    _sig_t_cells: set = set()
    _sig_v_cells: set = set()
    for u in near_ids:
        s = g.sigs.get(int(u))
        if s is None:
            continue
        counts["n"] += 1
        #: s = (Detection.k, TypedSignature): graph sigs store the lens NAME
        #: in s[0] (lenses/v2.py writes "T", "Y", "L", "Arrow", "Corner"
        #: as k, while s[1].class_ stays "JUNCTION" -- signature untouched).
        raw_k = str(s[0]).upper() if len(s) > 0 and s[0] is not None else ""
        cls = (str(getattr(s[1], "class_", "")).upper()
               if len(s) > 1 and s[1] is not None else "")
        #: family/corner/junction counts stay class_-based (backward compat:
        #: JunctionLens k="Corner" is still counted as junction, not corner).
        fam = _family(cls)
        if fam == "corner":
            counts["corner"] += 1
        elif fam == "junction":
            counts["junction"] += 1
        #: [v2.1 audit] subtype comes from Detection.k (s[0]); fall back to
        #: class_ only for generic/synthetic signatures that lack a subtype
        #: in k (e.g. older synthetic inputs with class_="T" etc.).
        subtype = raw_k if raw_k in (
            "T", "TJUNCTION", "Y", "L", "ARROW", "YJUNCTION",
            "LJUNCTION", "CORNER", "CORNERPOINT") else cls
        if subtype in ("T", "TJUNCTION") or subtype in (
                "Y", "L", "ARROW", "YJUNCTION", "LJUNCTION"):
            _pos = _node_pos.get(int(u)) if _node_pos else None
            if _pos is None and _node_pos:
                _pos = _node_pos.get(u)
            _cell = None
            if _pos is not None and support_r is not None:
                _cr = max(float(support_r), 1.0)
                try:
                    _cell = (int(round(float(_pos[0]) / _cr)),
                             int(round(float(_pos[1]) / _cr)))
                except (TypeError, ValueError, IndexError):
                    _cell = None
            if subtype in ("T", "TJUNCTION"):
                counts["t_junction"] += 1
                if _cell is not None:
                    _sig_t_cells.add(_cell)
            else:
                counts["vertex_junction"] += 1
                if _cell is not None:
                    _sig_v_cells.add(_cell)
        #: [v2.2] end-stopped / contour-termination cue (optional kind).
        if cls in ("ENDSTOPPED", "ENDSTOPPEDCELL") or raw_k in (
                "ENDSTOPPED", "ENDSTOPPEDCELL", "ENDSTOP"):
            counts["termination"] += 1
        if cls == "BORDER_OWNERSHIP":
            q = tuple(getattr(s[1], "quantized", ()) or ())
            #: [R5] abstention guard: the emitter writes ABSENT owner
            #: slots (q[4]/q[5]) exactly when signed == 0.0 (no owner
            #: side) -- such an emission decodes q[1] to the +0.125
            #: bin-4 centre with an enclosure-gated strength weight
            #: (slot 3 bins _z_conf = owner_prob), a fake positive
            #: vote in the border_own mean.  Skip it entirely (sum
            #: AND weight), mirroring the vector-slot guard below.
            #: An ABSENT q[1] (legacy/corrupt) abstains too instead
            #: of poisoning the mean at ~1e8 scale.  Legacy 4-slot
            #: signatures carry no owner slots and decode as before.
            if len(q) >= 2 and float(q[1]) != ABSENT and not (
                    len(q) >= 6 and (float(q[4]) == ABSENT
                                     or float(q[5]) == ABSENT)):
                signed = (float(q[1]) + 0.5) / 8.0 * 2.0 - 1.0
                strength = ((float(q[3]) + 0.5) / 8.0
                            if len(q) >= 4 else 1.0)
                counts["bo_sum"] += signed * strength
                counts["bo_w"] += strength
                #: [Commit E/F21] owner-direction vector (quantized
                #: slots [4]/[5], 8-bin signed; absent on legacy
                #: 4-slot signatures -> contributes nothing).
                #: [B3/FF-8] ABSENT owner slots (signed == 0.0: no
                #: owner side) contribute NOTHING -- neither value nor
                #: vec_w; decoding the -1e9 sentinel would poison the
                #: mean by ~1e8 * strength.
                if len(q) >= 6:  # both present (abstention guard above)
                    counts["bo_vx"] += (((float(q[4]) + 0.5) / 8.0
                                         * 2.0 - 1.0) * strength)
                    counts["bo_vy"] += (((float(q[5]) + 0.5) / 8.0
                                         * 2.0 - 1.0) * strength)
                    #: [Remediation R2] vector mean divides by the
                    #: 6-slot-only weight sum (legacy 4-slot sigs
                    #: carry no vector and must not dilute it).
                    counts["bo_vec_w"] += strength
    #: [Build C1] observation-owned junction geometry side-cars.  The graph
    #: minted T-junction contact points and Y/L/ARROW vertex junctions are
    #: read-only positions (not anchor_of_node entries); count the ones whose
    #: contact lies inside this Place's support disk.  Existing synthetic
    #: callers omit place_xy/support_r and keep the signature-only counts.
    if place_xy is not None and support_r is not None:
        sr = float(support_r)
        if math.isfinite(sr) and sr >= 0.0:
            px, py = float(place_xy[0]), float(place_xy[1])
            for rec in getattr(g, "t_junction_positions", ()) or ():
                try:
                    tx, ty = float(rec[0]), float(rec[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if (math.isfinite(tx) and math.isfinite(ty)
                        and math.hypot(tx - px, ty - py) <= sr):
                    #: [Remediation R1/F23] skip when a T signature at
                    #: the same support cell already counted this
                    #: physical junction.
                    _tcell = (int(round(tx / max(sr, 1.0))),
                              int(round(ty / max(sr, 1.0))))
                    if _tcell in _sig_t_cells:
                        continue
                    counts["t_junction"] += 1
                    counts["junction"] += 1
            for rec in getattr(g, "vertex_junction_positions", ()) or ():
                try:
                    subtype = str(rec[0]).upper()
                    vx, vy = float(rec[1]), float(rec[2])
                except (TypeError, ValueError, IndexError):
                    continue
                if subtype not in ("Y", "L", "ARROW"):
                    continue
                if (math.isfinite(vx) and math.isfinite(vy)
                        and math.hypot(vx - px, vy - py) <= sr):
                    #: [Remediation R1/F23] same-cell signature dedup
                    #: as for T sidecars above.
                    _vcell = (int(round(vx / max(sr, 1.0))),
                              int(round(vy / max(sr, 1.0))))
                    if _vcell in _sig_v_cells:
                        continue
                    counts["vertex_junction"] += 1
                    counts["junction"] += 1
    bw = counts["bo_w"]
    def _pres(cnt: int, kind: str = "") -> float:
        if flag_mode == "soft":
            # [D3a] calibrated soft rate: the BOUNDARY flag slots are
            # read against a 0.2 presence threshold downstream, so a
            # SINGLE nearby node must not cross it (the old 0.25 rate
            # gave 1-exp(-0.25)=0.221 for cnt=1 -- every place with one
            # corner/junction in support flagged present).  At 0.15:
            # cnt=1 -> 0.139 (< 0.2), cnt=2 -> 0.259 (> 0.2): the flag
            # now requires corroboration by at least two nodes.
            # [FIX-7] per-kind override: t_junction keeps the sensitive
            # 0.25 rate (see _PRES_SOFT_RATES) so one true T-contact in
            # a disk still flags; dense kinds stay calibrated.
            _rate = _PRES_SOFT_RATES.get(kind, _PRES_SOFT_RATE)
            return float(1.0 - math.exp(-_rate * max(int(cnt), 0)))
        return _presence(cnt)
    # [Part 4] separate_border_own encoding DELETED (legacy v2-era
    # shift to [0.33, 1.0]); signed [-1, +1] ownership is the sole form.
    bo_val = (counts["bo_sum"] / bw) if bw > 1e-12 else 0.0
    return {"corner": _pres(counts["corner"], "corner"),
            "junction": _pres(counts["junction"], "junction"),
            "t_junction": _pres(counts["t_junction"], "t_junction"),
            "vertex_junction": _pres(counts["vertex_junction"], "vertex_junction"),
            "termination": _pres(counts["termination"], "termination"),
            "border_own": bo_val,
            #: [Commit E/F21] mean owner-direction vector (unit-ish;
            #: magnitude <= 1; (0,0) when no vector slots present).
            "border_own_vec": ((counts["bo_vx"] / counts["bo_vec_w"],
                                counts["bo_vy"] / counts["bo_vec_w"])
                               if counts["bo_vec_w"] > 1e-12
                               else (0.0, 0.0))}


def _oriented_energy_hist(gx, gy, x: float, y: float, support_r: float,
                          n_bins: int = ORIENT_BINS, *,
                          phi: float = 0.0,
                          mode: str = "hist8",
                          want_valid: bool = False):
    """[v2.2] Compact axial oriented-energy histogram over the Place support.

    Samples every pixel inside the support disk, bins the AXIAL gradient
    orientation (mod pi) into ``n_bins`` and weights by gradient magnitude.
    ``phi`` rotates the gradient orientation into the Place's DIRECTED frame
    (``ang = (atan2(gy, gx) - phi) % pi``), so rotating the object rotates the
    histogram with it instead of moving all energy to other bins.  The bins
    sum to 1 when any energy is present, else all zero (absent sentinel).

    ``mode="fourier"`` computes rotation-invariant angular Fourier magnitudes
    |sum E_m e^{i 2 k theta_m}| for k=1..4 in slots 0..3 (zeros elsewhere).
    """
    out = np.zeros(int(n_bins), dtype=np.float64)

    def _ret(_v, _ok):
        #: [Commit F/F9] want_valid returns (hist, ok); the legacy
        #: plain-array contract is preserved for direct callers.
        return (_v, _ok) if want_valid else _v

    if gx is None or gy is None:
        return _ret(out, False)
    h, w = gx.shape[:2]
    r = max(float(support_r), 0.5)
    x0 = max(0, int(math.floor(x - r)))
    x1 = min(w, int(math.ceil(x + r)) + 1)
    y0 = max(0, int(math.floor(y - r)))
    y1 = min(h, int(math.ceil(y + r)) + 1)
    if x1 <= x0 or y1 <= y0:
        return _ret(out, False)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    if not mask.any():
        return _ret(out, False)
    gxm = np.asarray(gx[y0:y1, x0:x1], dtype=np.float64)[mask]
    gym = np.asarray(gy[y0:y1, x0:x1], dtype=np.float64)[mask]
    mag = np.hypot(gxm, gym)
    total = float(mag.sum())
    #: [Commit F/F9] absolute mean-magnitude floor (was 1e-12 on the
    #: SUM, which any noise passes): below it the normalized
    #: histogram would be pure noise scaled to sum 1.
    if total / max(int(mask.sum()), 1) < F9_LUM_MEAN_MAG_MIN:
        return _ret(out, False)
    if mode == "hist8_soft":
        #: [Upgrade #4/F19] circular soft binning: each axial angle
        #: splits its magnitude between the two neighbouring bins by
        #: fractional position (wrapping at the pi seam), instead of
        #: a hard bin edge -- a +-10deg perturbation then moves mass
        #: smoothly instead of flipping whole counts across edges.
        ang = (np.arctan2(gym, gxm) - float(phi)) % math.pi
        #: [Remediation R4] the -0.5 shift puts soft bin CENTRES on
        #: the hard bins' centres ((k+0.5)*pi/n): an angle exactly at
        #: a hard-bin centre lands wholly in that bin here too, so
        #: BOUNDARY[31:39] (soft lum) and [39:47] (hard chroma) read
        #: the same orientation in the same bin.  Unshifted, soft
        #: centres sat half a bin off the hard ones.
        u = ang / math.pi * int(n_bins) - 0.5
        i0 = np.floor(u).astype(np.int64)
        frac = u - i0
        hist = np.bincount(i0 % int(n_bins),
                           weights=mag * (1.0 - frac),
                           minlength=int(n_bins)).astype(float)
        hist += np.bincount((i0 + 1) % int(n_bins),
                            weights=mag * frac,
                            minlength=int(n_bins)).astype(float)
        return _ret(hist / total, True)
    if mode == "fourier":
        ang = np.arctan2(gym, gxm) % math.pi
        for k in range(1, min(5, int(n_bins) + 1)):
            c_k = float(np.sum(mag * np.cos(2.0 * k * ang)))
            s_k = float(np.sum(mag * np.sin(2.0 * k * ang)))
            out[k - 1] = math.hypot(c_k, s_k) / total
        return _ret(out, True)
    ang = (np.arctan2(gym, gxm) - float(phi)) % math.pi
    idx = np.clip((ang / math.pi * int(n_bins)).astype(np.int64),
                  0, int(n_bins) - 1)
    hist = np.bincount(idx, weights=mag, minlength=int(n_bins)).astype(float)
    return _ret(hist / total, True)


def _pooled_chroma_orientation(chroma_grad, xs, ys, valid_col=None
                               ) -> Tuple[float, float, float]:
    """[S2.2-5]/[Commit C/F12] dominant Lab-opponent gradient
    orientation pooled (Di Zenzo tensor over both opponent channels)
    at the place's polar sites -- the SOLE COLOUR[48:51] estimator
    on fresh and tracked builds alike (the nearest-DenseNode read
    was deleted; see _readouts_for).  Original [S2.2-5] text:
    dominant Lab-opponent gradient orientation pooled (Di Zenzo
    tensor over both opponent channels) at the place's sample
    sites.  Returns the same contract -- ``(cos 2*theta, sin 2*theta,
    coherence)`` with theta the axial dominant chroma-EDGE (tangent)
    direction, matching the dense-bank marginal's convention, and
    coherence ``(lam1-lam2)/(lam1+lam2)`` in [0, 1]
    -- or ``(0, 0, 0)`` (the absent sentinel) when the pooled
    chroma gradient energy vanishes.

    [S2.2-17] ``valid_col`` gates the pooled sites (bilinear-sampled
    validity >= 0.5, same rule as the STRUCTURE luminance landmarks):
    clipped/shadow sites contribute no gradient energy, so a chroma
    edge that exists only inside invalid territory abstains instead
    of reporting an orientation.  ``None`` keeps the legacy
    ungated pooling for direct callers."""
    gxa, gya, gxb, gyb = chroma_grad
    ax = _sample(gxa, xs, ys)
    ay = _sample(gya, xs, ys)
    bx = _sample(gxb, xs, ys)
    by = _sample(gyb, xs, ys)
    if valid_col is not None:
        _w = _sample(np.asarray(valid_col, dtype=np.float64), xs, ys)
        _w = (_w >= 0.5).astype(np.float64)
        ax = ax * _w
        ay = ay * _w
        bx = bx * _w
        by = by * _w
    jxx = float((ax * ax + bx * bx).sum())
    jxy = float((ax * ay + bx * by).sum())
    jyy = float((ay * ay + by * by).sum())
    #: [Commit G2/F33] shared Di Zenzo tail (identical expressions)
    tr, disc, _coh_t, _ang_t = structure_tensor_stats(jxx, jyy, jxy)
    if tr <= 1e-12 or disc <= 1e-12:
        return (0.0, 0.0, 0.0)
    #: the dense-bank convention is EDGE-TANGENT aligned (verified
    #: empirically against full builds: the gradient-aligned double
    #: angle anti-correlates, median dot -0.67, n=60 matched places);
    #: negating rotates psi by pi/2 onto the tangent axis.
    return (-(jxx - jyy) / disc, -2.0 * jxy / disc, min(1.0, disc / tr))


```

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
