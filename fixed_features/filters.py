"""Retinal, opponent-colour and oriented receptive-field filters."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve as fftconvolve
from scipy.ndimage import convolve as nd_convolve
from scipy.fft import next_fast_len
import math
from dataclasses import dataclass, field
from typing import Any
import contracts._text as P

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover - cv2 is a hard env dependency
    _cv2 = None

def center_surround(lum, center_sigma=None, surround_sigma=None):
    """Difference-of-Gaussians retinal receptive field. Zero-mean by
    construction, so a uniform field produces no response."""
    if center_sigma is None:
        center_sigma = float(P.RETINAL_CENTER_SIGMA)
    if surround_sigma is None:
        surround_sigma = float(P.RETINAL_SURROUND_MULT) * center_sigma
    c = gaussian_filter(lum.astype(np.float32),
                        sigma=center_sigma, mode="reflect")
    s = gaussian_filter(lum.astype(np.float32),
                        sigma=surround_sigma, mode="reflect")
    return (c - s).astype(np.float32)

def split_on_off(lum, center_sigma=None):
    """Split luminance into non-negative retinal ON and OFF channels."""
    dog = center_surround(lum, center_sigma=center_sigma)
    on = np.maximum(dog, 0.0).astype(np.float32)
    off = np.maximum(-dog, 0.0).astype(np.float32)
    return on, off

#: [A5] defined above first use (was at module bottom, line ~464).
_TINY = 1e-12


def luminance_adapt(lum: np.ndarray) -> np.ndarray:
    """Divisive local luminance adaptation (Weber regime).

    R = L / (L + L0 + A * Lbar_local).

    Scaling the whole scene by k leaves R unchanged once k*Lbar >> L0, so a
    shadowed and a sunlit copy of the same material produce the SAME
    signature. Output in [0, 1).

    [B19 NOTE] R is in [0,1) but its MEAN is well below 1 (typically ~0.4-0.5),
    so every absolute threshold calibrated on raw luminance is now too high by
    roughly 2x. B18's noise floor must be measured on ADAPTED energy; see the
    B18 note. Re-measure the B1 block weights at the same time.
    """
    lum = np.clip(np.asarray(lum, np.float64), 0.0, None)
    s = max(2.0, P.LUM_ADAPT_FRAC * min(lum.shape[:2]))
    lbar = gaussian_filter(lum, sigma=s, mode="reflect")
    return (lum / (lum + P.LUM_ADAPT_L0 + P.LUM_ADAPT_A * lbar + _TINY)).astype(np.float32)

def _promote_rgb3(rgb) -> np.ndarray:
    """One canonical (H, W, 3) view of an image array.

    2D grayscale and (H, W, 1) / (H, W, <3) inputs are promoted by
    repeating the single measured channel (a grey pixel IS R=G=B);
    (H, W, >=3) inputs -- RGB or RGBA -- are sliced to the first three
    channels.  Without this, ``arr[..., :3]`` on a 2D array slices
    COLUMNS and ``arr[..., 1]`` raises on a 1-channel array.
    """
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3:
        if arr.shape[-1] >= 3:
            return arr[..., :3]
        grey = arr[..., 0]
        return np.stack([grey, grey, grey], axis=-1)
    return arr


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

def color_contrast(channel, radius):
    surround = gaussian_filter(channel, sigma=radius / 2.0, mode="reflect")
    return np.abs(channel - surround).astype(np.float32)

def _max_gt_1p5(arr) -> bool:
    """[A7/FF-22a] True when a float array's scale is 0..255, not [0, 1].

    Empty arrays never need scaling; NaN pixels must not suppress it
    (``float(arr.max())`` is NaN -> False, leaving a 0..255 frame
    unscaled), so the max is taken with nanmax.  An all-NaN array
    reads False (nothing to scale)."""
    a = np.asarray(arr)
    if a.size == 0:
        return False
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        try:
            m = float(np.nanmax(a))
        except (ValueError, TypeError):
            return False
    return bool(m > 1.5)


def _rgb01(rgb) -> np.ndarray:
    """[Build F3] ONE input-scale normalisation for the illuminant helpers.

    Any integer dtype is scaled by 1/255 (the project's 8-bit convention,
    shared with ``opponent_channels``); float arrays with ``max > 1.5`` are
    on a 0..255 scale and are scaled identically; float arrays already in
    [0, 1] pass through.  Returning one canonical float64 [0, 1] sRGB array
    here stops ``color_constancy`` and ``illuminant_estimate`` disagreeing
    about what a float [0, 255] frame means.
    """
    arr = np.asarray(rgb)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64) / 255.0
    arr = arr.astype(np.float64)
    if _max_gt_1p5(arr):
        arr = arr / 255.0
    return arr


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Inverse of ``srgb_to_linear`` (standard sRGB electro-optical transfer)."""
    lin = np.asarray(lin, dtype=np.float64)
    return np.where(lin <= 0.0031308, 12.92 * lin,
                    1.055 * np.power(np.clip(lin, 0.0, None), 1.0 / 2.4) - 0.055)


#: [R5/FF-20] linear clip ceiling for illuminant candidacy --
#: MUST match channels_placemap.placemap_v2_precompute.V2_CLIP_MAX
#: (kept local: fixed_features does not import channels_placemap).
_ILLUM_CLIP_MAX = 0.985


def illuminant_estimate(rgb, top_frac):
    """Mean LINEAR-light RGB of the brightest pixels by BT.709 luminance.

    [Build F3] The estimate itself is computed in linear light: the
    brightest-pixel selection ranks by linear BT.709 luminance and the
    returned illuminant is the mean of the selected pixels' LINEAR RGB
    (normalised so its max component is 1).  Averaging gamma-encoded
    samples instead biases the estimate toward whichever channel the
    encoding inflates least.  The return value is therefore a linear-light
    illuminant, ready for a Von Kries division in linear light (see
    ``color_constancy``); callers must not treat it as sRGB.
    """
    # [Audit] promote grayscale FIRST: slicing [..., :3] a 2D array
    # would slice its columns, not its channels.
    srgb = np.clip(_rgb01(_promote_rgb3(rgb)), 0.0, 1.0)
    lin = srgb_to_linear(srgb)
    lum = (lin[..., 0] * BT709_Y[0] + lin[..., 1] * BT709_Y[1]
           + lin[..., 2] * BT709_Y[2]).astype(np.float32)

    #: [R5/FF-20] clipped pixels (any linear channel >= the clip
    #: ceiling, mirroring placemap_v2_precompute.V2_CLIP_MAX) are not
    #: illuminant evidence: a saturated coloured specular highlight
    #: otherwise wins the brightest-pixel selection and tints the
    #: estimate.  placemap's border illuminant already excludes
    #: them (_illuminant_valid_mask); the front-end estimate now
    #: agrees.  k stays sized on the full frame and the pool is
    #: filled by luminance rank, so highlight-free frames select
    #: identically; an all-clipped frame falls back to the
    #: unfiltered selection below.
    _pool = lin.max(axis=-1) < _ILLUM_CLIP_MAX
    if _pool.any():
        flat = np.where(_pool, lum, -np.inf).flatten()
    else:
        flat = lum.flatten()
    k = max(1, int(len(flat) * top_frac))
    thresh = np.partition(flat, -k)[-k]
    mask = lum >= thresh
    if _pool.any():
        mask = mask & _pool
    if mask.sum() == 0:
        return np.ones(3, dtype=np.float32)
    mean_lin = lin[mask].mean(axis=0)
    m = float(mean_lin.max())
    if m > 0:
        return (mean_lin / m).astype(np.float32)
    return np.ones(3, dtype=np.float32)

def color_constancy(rgb, top_frac):
    """Illuminant normalization in LINEAR light, re-encoded to sRGB.

    [Build F3] Von Kries division is physically a linear-light operation:
    decode sRGB to linear, estimate the illuminant in linear light
    (``illuminant_estimate``), divide per channel, then re-encode to sRGB
    so callers keep receiving a float32 [0, 1] sRGB array exactly as
    before (``opponent_channels(corrected_rgb)`` in ``observation_2d``
    gamma-decodes again, so the round trip is consistent).  Integer
    dtypes and float arrays with max > 1.5 are normalised by the shared
    ``_rgb01`` helper.

    [D5/FF-20] Alignment re-verified end-to-end (the Build F3 repair
    above is the fix; no further change): the illuminant is estimated
    in linear light and max-normalised, the division happens in
    linear light, and the re-encoded sRGB feeds opponent_channels'
    decode.  Measured: exact identity on neutral grey (max err 0.0),
    and a warm cast is estimated at its linear illuminant and
    corrected to neutral.
    """
    srgb = np.clip(_rgb01(_promote_rgb3(rgb)), 0.0, 1.0)
    illum = illuminant_estimate(srgb, top_frac).astype(np.float64)
    lin = srgb_to_linear(srgb)
    corrected_lin = lin / np.maximum(illum, 1e-6)
    out = np.array(srgb, dtype=np.float64, copy=True)
    out[..., :3] = np.clip(_linear_to_srgb(np.clip(corrected_lin, 0.0, None)),
                           0.0, 1.0)
    return out.astype(np.float32)

M_srgb_to_xyz = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

M_xyz_to_lms = np.array([
    [ 0.4002, 0.7076, -0.0808],
    [-0.2263, 1.1653,  0.0457],
    [ 0.0000, 0.0000,  0.9182],
], dtype=np.float64)

def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Gamma-decode sRGB to linear RGB."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

#: [M38 / F3] THE ONE GREY.  Three callers used to compute their own luminance, and all three
#: disagreed: `opponent_channels` used the BT.601 luma weights (0.299 / 0.587 / 0.114) *on
#: gamma-encoded values* -- the wrong coefficients applied to the wrong domain -- while
#: `keypoints._gray`, `placement_shape._gray` and `node_frames_keypoint` each used a plain
#: `mean` of the three channels (weights 1/3, 1/3, 1/3), again on gamma-encoded values.  Measured
#: in M37: the resulting greys correlate 0.992 but their GRADIENTS disagree by more than 3 degrees
#: on 74 % of pixels (median 7.66 degrees), which is the quantity every downstream lens reads.
#: BT.709's `Y` is defined on LINEAR light, so the conversion is: decode sRGB, then weight.
BT709_Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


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

def _gabor_kernel(theta, sf, phase, sigma_x, sigma_y, size):
    """One oriented Gabor: Gaussian envelope times a sine carrier.

    ``a0`` varies along array axis 0 and ``a1`` along array axis 1
    (``indexing="ij"``). The signs below are not conventional-looking but
    they are the ones that make the channel index mean what it says: with
    them, channel ``it`` responds to a bar at exactly ``it * pi / n_theta``
    in image coordinates (x = column, y = row). Verified empirically over
    all 12 channel angles in ``diagnostics/_q1_binding_exp.py`` (option C).

    The transpose of this matrix (``a0*ct + a1*st``) was in force before and
    is a MIRROR, not a rotation: every oblique orientation was reported
    negated (a 30-degree bar answered as 150 degrees, a 45-degree bar as
    135). Axis-aligned bars are self-mirrored, so the defect was invisible
    on horizontal/vertical fixtures while oblique contours silently lost
    their orientation. See ``diagnostics/_q1_kernel_check.py``.
    """
    half = size / 2.0
    g = np.arange(-half + 0.5, half + 0.5, 1.0)
    a0, a1 = np.meshgrid(g, g, indexing="ij")
    ct, st = math.cos(theta), math.sin(theta)
    x_t = a0 * ct - a1 * st
    y_t = a0 * st + a1 * ct
    env = np.exp(-0.5 * ((x_t / sigma_x) ** 2 + (y_t / sigma_y) ** 2))
    carrier = np.cos(2.0 * math.pi * sf * x_t + phase)
    k = env * carrier
    k -= k.mean()
    n = math.sqrt(float((k ** 2).sum()))
    if n > 0:
        k /= n
    return k.astype(np.float32)

@dataclass(frozen=True)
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

def _crop_kernel(k):
    """Legacy symmetric-crop view of one padded bank kernel.

    Returns the cropped view when the bank's own centring makes the
    zero flanks symmetric (equal offsets both sides, odd extents) --
    the exact condition compute_responses always applied -- else
    the full kernel.  Zero rows/cols contribute nothing either way.
    """
    _kh, _kw = k.shape
    _nzr = np.nonzero(np.any(k != 0.0, axis=1))[0]
    _nzc = np.nonzero(np.any(k != 0.0, axis=0))[0]
    if _nzr.size and _nzc.size:
        _r0, _r1 = int(_nzr[0]), int(_nzr[-1]) + 1
        _c0, _c1 = int(_nzc[0]), int(_nzc[-1]) + 1
        if (_r0 == _kh - _r1 and _c0 == _kw - _c1
                and (_r1 - _r0) % 2 == 1 and (_c1 - _c0) % 2 == 1):
            return k[_r0:_r1, _c0:_c1]
    return k


def _prepare_bank_kernels(kernels):
    """[Speedup Step 2] ONCE per bank: cropped+flipped cv2 kernels.

    Replaces the per-response np.nonzero crop scan (1,440 scans per
    10 frames) and the per-call kernel flip with a cached prep dict.
    cv2.filter2D correlates, scipy.ndimage.convolve convolves, so
    the stored kernel is pre-flipped; BORDER_REFLECT is exactly
    scipy mode="reflect" (verified bit-identical on the direct
    path, <=1e-6 vs the FFT path).  Even-sized kernels keep the
    legacy scipy/FFT path (cv2 anchor centring differs there).
    """
    nt, nsf, nph = kernels.shape[:3]
    prep = {}
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                _kc = _crop_kernel(np.asarray(kernels[it, isf, ip]))
                if (_cv2 is not None and _kc.shape[0] % 2 == 1
                        and _kc.shape[1] % 2 == 1
                        and _kc.dtype == np.float32):
                    _cv2k = np.ascontiguousarray(
                        _kc[::-1, ::-1], dtype=np.float32)
                else:
                    _cv2k = None
                prep[(it, isf, ip)] = (_cv2k, _kc)
    return (tuple(kernels.shape), prep)


def _bank_prep(bank):
    prep = getattr(bank, "cropped", None)
    if prep is not None and prep[0] == tuple(np.asarray(bank.kernels).shape):
        return prep[1]
    prep = _prepare_bank_kernels(np.asarray(bank.kernels))
    try:
        object.__setattr__(bank, "cropped", prep)
    except Exception:
        pass
    return prep[1]


def _conv2d(img, kernel):
    """Same-size convolution under ONE padding convention (reflect/symmetric).

    [Speedup Step 2] odd-sized float32 kernels on float32/float64
    images run through cv2.filter2D (correlation with the flipped
    kernel == convolution; BORDER_REFLECT == scipy "reflect").
    Large odd kernels previously took the manual symmetric-pad +
    fftconvolve path; cv2 measured faster AND within 1e-6 of it.
    Even-sized kernels and exotic dtypes keep the exact legacy
    scipy/FFT paths below (cv2's even-kernel anchor differs).
    """
    kernel = np.asarray(kernel)
    if (_cv2 is not None and kernel.shape[0] % 2 == 1
            and kernel.shape[1] % 2 == 1
            and kernel.dtype == np.float32
            and np.asarray(img).dtype in (np.float32, np.float64)):
        _kf = np.ascontiguousarray(kernel[::-1, ::-1],
                                    dtype=np.float32)
        return _cv2.filter2D(np.asarray(img), -1, _kf,
                             borderType=_cv2.BORDER_REFLECT
                             ).astype(np.float32)
    # [A7/FF-22a] BOTH dims gate the FFT path and pad independently:
    # a non-square kernel took its padding from shape[0] alone and
    # thresholded on rows only, misaligning the valid-mode output.
    if (kernel.shape[0] <= P.FFT_KERNEL_THRESHOLD
            and kernel.shape[1] <= P.FFT_KERNEL_THRESHOLD):
        return nd_convolve(img, kernel, mode="reflect").astype(np.float32)
    ph = int(kernel.shape[0]) // 2
    pw = int(kernel.shape[1]) // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="symmetric")
    return fftconvolve(padded, kernel, mode="valid").astype(np.float32)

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

