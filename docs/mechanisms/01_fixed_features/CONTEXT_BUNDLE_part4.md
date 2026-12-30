### `mechanisms/fixed_features/filters.py:1-465`

```python
"""Retinal, opponent-colour and oriented receptive-field filters."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve as fftconvolve
from scipy.ndimage import convolve as nd_convolve
from scipy.fft import next_fast_len
import math
from dataclasses import dataclass
from typing import Any
import mechanisms.contracts._text as P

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
                or (rgb3.size and float(np.asarray(rgb3).max()) > 1.5)):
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
    if arr.size and float(np.max(arr)) > 1.5:
        arr = arr / 255.0
    return arr


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Inverse of ``srgb_to_linear`` (standard sRGB electro-optical transfer)."""
    lin = np.asarray(lin, dtype=np.float64)
    return np.where(lin <= 0.0031308, 12.92 * lin,
                    1.055 * np.power(np.clip(lin, 0.0, None), 1.0 / 2.4) - 0.055)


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

    flat = lum.flatten()
    k = max(1, int(len(flat) * top_frac))
    thresh = np.partition(flat, -k)[-k]
    mask = lum >= thresh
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
        if a.size and float(np.max(a)) > 1.5:
            a = a / 255.0
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 3:
        if a.shape[-1] >= 3:
            lin = srgb_to_linear(a[..., :3])
            y = (lin[..., 0] * BT709_Y[0] + lin[..., 1] * BT709_Y[1]
                 + lin[..., 2] * BT709_Y[2])
            #: [M39B / item 6c] ONE SWITCH, ONE OTHER GREY, AND IT IS NOT RUN UNTIL THE READ.
            #: `linear_grey` is the single definition every caller shares; `GREY_FORM` names the
            #: transfer applied to the luminance, and it defaults to "linear" -- the shipped
            #: reading.  "lstar" is the perceptual (CIE L*, on the 0..1 scale) reading, declared
            #: here so arm D of the read is one flag and not a second copy of this function.
            #: Nothing runs it before step 7: the pinned scores are measured under "linear".
            import mechanisms.contracts._text as _P
            if str(getattr(_P, "GREY_FORM", "linear")).lower() in ("lstar", "l*"):
                y = np.where(y > 216.0 / 24389.0,
                             116.0 * np.cbrt(y) - 16.0,
                             y * 24389.0 / 27.0) / 100.0
            return np.asarray(y, dtype=np.float32)
        a = a[..., 0]
    return srgb_to_linear(a).astype(np.float32)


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
    if arr.dtype == np.uint8 or np.issubdtype(arr.dtype, np.integer) or float(arr.max()) > 1.5:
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
        return cls(
            kernels=padded,
            theta=np.array(
                [k * math.pi / n_theta for k in range(n_theta)],
                dtype=np.float32,
            ),
            sf=sfs.astype(np.float32),
        )

def _conv2d(img, kernel):
    """Same-size convolution under ONE padding convention (reflect/symmetric).

    Direct for small kernels; for large kernels the FFT path is used, but
    scipy.signal.fftconvolve has no padding-mode argument and mode="same"
    would ZERO-pad -- making large-kernel and small-kernel responses
    non-comparable at the border. Pad manually first so both paths
    reflect-pad identically. Mirrors contour_field._convolve_same (FIX 3).
    """
    if kernel.shape[0] <= P.FFT_KERNEL_THRESHOLD:
        return nd_convolve(img, kernel, mode="reflect").astype(np.float32)
    ph = pw = int(kernel.shape[0]) // 2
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
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                simple[it, isf, ip] = _conv2d(img, bank.kernels[it, isf, ip])
    complex_ = np.sqrt(simple[:, :, 0] ** 2 + simple[:, :, 1] ** 2)
    phase = np.arctan2(simple[:, :, 1], simple[:, :, 0])
    return {"simple": simple, "complex": complex_, "phase": phase}


_TINY = 1e-12


```

### `mechanisms/fixed_features/frontend.py:1-85`

```python
"""Read both the dense field and graph evidence from one RGB snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import mechanisms.contracts._text as P
from mechanisms.fixed_features.build import ImageGraph, without_classes
from mechanisms.fixed_features.cache import get_or_build
from mechanisms.fixed_features.local_difference import DenseField, dense_settings_key


@dataclass(frozen=True)
class ViewFields:
    image: np.ndarray
    dense: DenseField


@dataclass(frozen=True)
class ViewInput:
    fields: ViewFields
    graph: ImageGraph


def _resize_width(rgb: np.ndarray, width: int) -> np.ndarray:
    """Resize RGB pixels TO `width` px wide, preserving aspect.

    [Build P] honoring the working-size contract at load time bounds
    downstream dense-field/graph memory (native-res extraction OOMs:
    a 3072x2048 decode is ~19MB but the dense field + graph at that
    resolution are not).  Pixels already at `width` return the
    input array untouched, so callers passing the native width (or
    None, below) stay bit-identical."""
    h, w = rgb.shape[:2]
    if w == width or w <= 0:
        return rgb
    nh = max(1, int(round(h * float(width) / float(w))))
    resample = getattr(Image, "BICUBIC", None)
    if resample is None:
        resample = Image.Resampling.BICUBIC
    return np.asarray(
        Image.fromarray(rgb).resize((int(width), nh), resample),
        dtype=np.uint8)


@lru_cache(maxsize=4)
def _fields(encoded: bytes, settings_key: tuple,
            size: int | None = None) -> ViewFields:
    from mechanisms.fixed_features.local_difference import dense_field

    with Image.open(BytesIO(encoded)) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    if size is not None:
        rgb = _resize_width(rgb, int(size))
    return ViewFields(rgb, dense_field(rgb))


def load_fields(path: str | Path, size: int | None = None) -> ViewFields:
    """Read pixels and their dense field, without building a graph.

    [Build P] `size` (optional working width in px) resizes the
    decoded pixels BEFORE the dense field is computed, so every
    downstream coordinate (field nodes, graph anchors, placemap
    places) lives in the resized frame consistently.  `size=None`
    (default) or an image already at `size` px wide is
    bit-identical to the historical native-res path."""
    return _fields(Path(path).read_bytes(), dense_settings_key(), size)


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

### `mechanisms/fixed_features/higher.py:1-191`

```python
"""Dispatch for the declared higher perceptual lens tier."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from mechanisms.contracts.types import Detection
from mechanisms.fixed_features.observation import make_signature_provider
from mechanisms.fixed_features.derived_common import LENS_DECLARATION_BY_NAME
from mechanisms.fixed_features.v2 import BorderOwnershipLens, ContourLens, JunctionLens, TextureBoundaryLens
from mechanisms.fixed_features.v4 import CurveComplexLens, IllusoryContourLens, RegionShapeLens, SurfaceLens
from lenses.derived_base import EndStoppedLens


# [P0-1] HOW EACH LENS'S OUTPUT ENTERS THE SHARED DETECTION DICT.
#
# The canonical order every reader of the dict sees is the detection sort
# key. The V1/V2 lenses' outputs are sorted before they enter the dict; the
# ONE-ROUTE group (EndStopped, RegionShape, Polarity, TextureBoundary)
# enters in the lens's own order, which is what it always did. The
# declaration table says what each lens READS; this table says how its
# output is ORDERED, and the two are different facts.
_HIGHER_LENS_OUTPUT_SORTED: Dict[str, bool] = {
    "Peak": True,
    "Chain": True,
    "BorderOwnership": True,
    "Surface": True,
    "Contour": True,
    "Junction": True,
    "Corner": True,
    "EndStopped": False,
    "RegionShape": False,
    "Polarity": False,
    "TextureBoundary": False,
    "IllusoryContour": True,
    "CurveComplex": False,
}


class HigherLensRunner:
    """Shared dispatch for the episode pipeline and the single-view builder."""

    def _run_higher_lens(
        self,
        name: str,
        t: int,
        cg: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        current_detections_by_k: Dict[str, List[Detection]],
        extraction_scale: float,
        observation: Any,
    ) -> List[Detection]:
        """Run ONE higher lens with the arguments it has always been given.

        The dispatch is per lens because the CALLS differ (some lenses take
        the whole detection dict, some a named subset; some read the
        observation, some do not; the V1/V2 lenses take the providers'
        signature provider and the field lenses the floor's). The ORDER of
        the calls is NOT decided here: it is derived from the declared
        inputs (see `declared_lens_order`).
        """
        lens = getattr(self, LENS_DECLARATION_BY_NAME[name].attribute)
        by_k = current_detections_by_k
        if name == "Peak":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None, {},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name == "Chain":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {"Orientation": by_k.get("Orientation", [])},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name == "BorderOwnership":
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                dict(by_k), extraction_scale,
                observation=observation,
            )
        if name == "Surface":
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                {
                    "Boundary": by_k.get("Boundary", []),
                    "BorderOwnership": by_k.get("BorderOwnership", []),
                    "Color": by_k.get("Color", []),
                    "Texture": by_k.get("Texture", []),
                    # [A] the surface is a property of a FRAGMENT, so the
                    # lens must see the chains.
                    "PEAK_CHAIN": by_k.get("PEAK_CHAIN", []),
                },
                extraction_scale=extraction_scale,
                # [A] without the observation the lens has no image plane,
                # so every material slot falls back to the emitter's
                # constant zero.
                observation=observation,
            )
        if name == "Contour":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Orientation": by_k.get("Orientation", []),
                    # [U21 LEAD 1] the family the continuity edges join
                    "OrientationPol": by_k.get("OrientationPol", []),
                    "BorderOwnership": by_k.get("BorderOwnership", []),
                    # [U20 LEAD 2] the field spine, for the identity mapping
                    "PEAK_CHAIN": by_k.get("PEAK_CHAIN", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "Junction":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Orientation": by_k.get("Orientation", []),
                    # [U21 LEAD 1] the family its pattern edges join
                    "OrientationPol": by_k.get("OrientationPol", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "Corner":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {"PEAK_CHAIN": list(by_k.get("PEAK_CHAIN", []))},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name in ("EndStopped", "RegionShape", "Polarity",
                    "TextureBoundary"):   # (its ColorBoundary role steps with it)
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                dict(by_k),
                extraction_scale=extraction_scale,
                envelope_mask=None,
                observation=observation,
            )
        if name == "IllusoryContour":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "EndStopped": by_k.get("EndStopped", []),
                    "Termination": by_k.get("Termination", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "CurveComplex":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Contour": by_k.get("Contour", []),
                    "Junction": by_k.get("Junction", []),
                },
                extraction_scale=extraction_scale,
            )
        raise ValueError(f"unknown higher lens {name!r}")


class HigherLensTier(HigherLensRunner):
    """Own the lenses for an independent view graph."""

    def __init__(self, cg):
        from mechanisms.fixed_features.base import PolarityLens
        from mechanisms.fixed_features.chain_lens import ChainLens
        from lenses.corner_lens import CornerLens
        from mechanisms.fixed_features.peak_lens import PeakLens

        self.concept_graph = cg
        self.signature_provider = make_signature_provider(cg)
        self.border_ownership_lens = BorderOwnershipLens()
        self.surface_lens = SurfaceLens()
        self.contour_lens = ContourLens()
        self.junction_lens = JunctionLens()
        self.peak_lens = PeakLens()
        self.chain_lens = ChainLens()
        self.corner_lens = CornerLens()
        self.illusory_contour_lens = IllusoryContourLens()
        self.curve_complex_lens = CurveComplexLens()
        self.region_shape_lens = RegionShapeLens()
        self.polarity_lens = PolarityLens()
        self.endstopped_lens = EndStoppedLens()
        self.texture_boundary_lens = TextureBoundaryLens()

```

### `mechanisms/fixed_features/keypoints.py:1-719`

```python
"""MISSION 5 STAGE 3 -- the true-keypoint frame layer (DARK).

The front end's placement endpoints are region centroids and integer Gabor
argmax points.  Neither is a feature a second view can be asked to reproduce:
a centroid is the average of a tile, and an argmax is a pixel.  Measured
node-to-node on 20 FIT scenes, localisation given the right node is 1.08-1.48 px
median against a 0.50 px gate.

This module detects the things a view CAN reproduce, analytically and
deterministically:

    corner  a Harris corner, sub-pixel by a quadratic fit of the response
    blob    a multi-scale LoG extremum, with its scale
    edge    a point on a boundary, sampled by ARC LENGTH and flagged 1-D --
            its position is reliable ACROSS the boundary and undefined along it

Every detection carries what a frame needs and what a tolerance needs:

    theta      dominant orientation (structure tensor, sub-bin)
    coherence  (l1 - l2) / (l1 + l2) of the structure tensor
    scale      the sigma at which the response peaked
    var_x/y    per-axis position variance from the fit curvature
    dim        2 for a point, 1 for a boundary arc

Nothing here reads truth: no masks, no depth, no tracks.  It takes pixels.

NMS is applied in (x, y, scale) and NEVER MOVES A POSITION: a suppressed
detection is dropped, the survivor keeps the position it measured.

The graph recipe enables this layer and the graph cache keys that setting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Graph lens type registered for each detection kind.
LENS_OF_KIND: Dict[str, str] = {
    "corner": "CornerPoint",
    "blob": "Blob",
    "edge": "BoundaryArc",
}

#: The minimum separation NMS enforces, in pixels (and in octaves of scale).
#: Stated here because the mission requires it to be stated: two detections
#: closer than this in space, AND within SCALE_OCTAVES of each other, cannot
#: both survive.
MIN_SEPARATION_PX: float = 2.0
SCALE_OCTAVES: float = 0.6          # 2 ** 0.6 = 1.52x

DEFAULT_SIGMAS: Tuple[float, ...] = (1.0, 1.6, 2.5, 4.0)


def _front_end_scale_px(h: int, w: int) -> float:
    """[M57 / 3.2] The front end's own frame scale (1.0 at the 256x256 reference).

    Read through the same function the Gabor bank and every pixel-denominated threshold use, so
    the keypoint ladder cannot drift from the filters it describes.
    """
    try:
        from perception.contour_field import front_end_scale
        s = float(front_end_scale(int(h), int(w)))
        import math as _math
        return s if (_math.isfinite(s) and s > 0.0) else 1.0
    except Exception:                                            # pragma: no cover - defensive
        return 1.0

#: [M38 / F6] THE FRAME-ALIGNED VARIANCES SHIP.  The M36 fix (`across, along = vx, vy`) was
#: written behind `KP_ANISOTROPY_RATIO`, which M40 declared with its DEFAULT OFF, so the shipped
#: path ran the CONSTANT branch: `along = min(1, across + 4)` with `across <= 1` is 1.0 for every
#: edge keypoint (0 of 2,218 below 1, measured in M36).  The flag's default is now ON, and the
#: pair it emits is un-saturated and rotated into the keypoint's own frame (`_var_of`).
_KP_RATIO = bool(getattr(__import__("parameters"), "KP_ANISOTROPY_RATIO", True))

#: [M38 / F6] THE NOISE FLOOR.  A per-image percentile always keeps the top (100 - q) % of a
#: response map, so a BLANK image -- where every response is the same noise -- still emitted its
#: 1.5 % / 1.5 % / 3 % quota of "corners", "blobs" and "edge" points.  Measured on a uniform grey
#: field plus additive noise: 0 detections at sigma = 0, then 98 / 91 / 101 / 103 at sigma = 0.5 /
#: 1 / 2 / 5 of 8-bit levels -- i.e. the detector reported corners that were nothing but noise.
#:
#: A percentile cannot fix that (it is a quota by construction) and a _relative_ floor cannot
#: either: `median + K * 1.4826 * MAD` needs K = 317 to empty the Harris map, because on a nearly
#: flat image most pixels are *exactly* equal, so the MAD is ~0 while the handful of quantisation
#: steps towers over it in relative terms and is absolutely nothing.  What is missing is an
#: ABSOLUTE scale: how large would this response be if the image were *only* noise?  That is
#: computable, because the response is a linear filter (or a product of two of them) of the
#: image: `s` = the image's own noise level (Immerkaer's Laplacian-MAD estimator), `k` = the
#: filter kernel, so the response of pure noise has standard deviation `s * ||k||`.  The floor is
#: `KP_NOISE_FLOOR_K` times that: an absolute, kernel-aware, image-aware level below which a
#: response cannot be distinguished from noise.  A real image's percentile still dominates (the
#: floor is the MAX of the two), so structured content is unaffected.
_KP_NOISE_K = float(getattr(__import__("parameters"), "KP_NOISE_FLOOR_K", 6.0))

#: [M38 / F6] HOW FAR ABOVE THAT SD THE NOISE ALONE REACHES -- measured, per response type, because
#: the three maps are not the same statistic.  On a 160x160 frame of pure noise, over the four
#: scales and three seeds, the frame MAXIMUM sits at `3.28 / 0.85 / 1.14` times the standard
#: deviation the formula predicts for the Harris / blob / edge map; the floor is set at
#: `KP_NOISE_FLOOR_K` times that measured ratio, rounded up, so that a blank frame emits nothing
#: with margin rather than by a hair.  These are not tuning knobs: on a real image the percentile
#: is far above every one of them (measured on 8 ETH-80 views: identical counts at K = 0, 6, 20),
#: so the factor only ever decides what a *flat* frame emits.
_KP_NOISE_TAIL = {"corner": 4.0, "blob": 1.6, "edge": 1.0}


def _noise_sd(g: np.ndarray) -> float:
    """Immerkaer's noise estimate: `median(|laplacian|) * sqrt(pi/2) / 6`.

    The 3x3 Laplacian `[[1,-2,1],[-2,4,-2],[1,-2,1]]` has unit response to white noise of unit
    variance, and the MAD-to-sigma factor for a zero-centred Gaussian is `sqrt(pi/2)`; the 6 is the
    kernel's own `sqrt(sum(k^2))`.  Structure raises the median only where the structure covers the
    whole frame, so an edge or a textured object does not inflate the estimate.
    """
    from scipy.ndimage import convolve
    if g.size < 9:
        return 0.0
    k = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])
    r = convolve(g.astype(np.float64), k, mode="nearest")
    return float(np.median(np.abs(r)) * np.sqrt(np.pi / 2.0) / 6.0)


#: [M39B / item 6d] THE IMPULSE TERMS ARE A PROPERTY OF THE FILTER, NOT OF THE IMAGE.  They used
#: to be recomputed for every detection call -- three kinds x four scales, twelve impulse
#: convolutions on an n x n canvas at the image's own size, per image, for numbers that depend only
#: on (kind, shape, sigma).  Cached here by exactly that key, bounded; the arithmetic that turns
#: them into a floor is UNCHANGED, so the answer is bit-identical by construction.
_IMPULSE_TERMS: Dict[Tuple[str, Tuple[int, int], float], float] = {}
_IMPULSE_CAP = 512


def _impulse_terms(kind: str, shape: Tuple[int, int], sigma: float) -> float:
    """`v` (edge) / `sum(k^2)` (blob) / `v^2 (1-4 kappa^2)` (corner) -- the noise-free part.

    Returned for a NOISE_SD of 1; `_noise_response` applies the image's own power, exactly as the
    one-expression version did, so every float is the float it was before.
    """
    from scipy.ndimage import gaussian_filter, gaussian_laplace
    key = (str(kind), (int(shape[0]), int(shape[1])), round(float(sigma), 12))
    got = _IMPULSE_TERMS.get(key)
    if got is not None:
        return got
    h, w = shape
    n = max(9, int(h), int(w))
    imp = np.zeros((n, n))
    imp[n // 2, n // 2] = 1.0
    if kind == "blob":
        k = -float(sigma) ** 2 * gaussian_laplace(imp, float(sigma), mode="nearest")
        val = float(np.sum(k * k))
    else:
        bl = gaussian_filter(imp, float(sigma), mode="nearest")
        v = float(np.sum(bl * bl)) / 2.0
        val = v
    if len(_IMPULSE_TERMS) > _IMPULSE_CAP:                    # pragma: no cover - bounded
        _IMPULSE_TERMS.clear()
    _IMPULSE_TERMS[key] = val
    return val


def _noise_response(kind: str, shape: Tuple[int, int], sigma: float,
                    kappa: float, noise_sd: float) -> float:
    """The standard deviation of the response map when the image is ONLY noise.

    Everything here is the same filter the detector applies, run on an impulse to get its norm
    `||k||_2`, scaled by the image's noise level `s` (a linear filter turns white noise of variance
    `s^2` into output of variance `s^2 ||k||^2`).

    corner -- `har = jxx*jyy - jxy^2 - kappa*(jxx+jyy)^2` is QUADRATIC in the gradient, so there
    are two powers of `s`: with `a = blur(image)`, `Var(gx) = Var(a)/2 = s^2 ||blur||^2 / 2 =: v`
    and `E[har] = v^2 (1 - 4 kappa^2)`;
    blob -- `-sigma^2 * laplace(blur(image))`, linear, norm measured through BOTH filters;
    edge -- `|grad(blur(image))|`, two independent components of standard deviation `s sqrt(v)`,
    which is the scale of the Rayleigh magnitude they form.

    [M39B / item 6d] the noise-free part is memoised (`_impulse_terms`); the expression below is
    the shipped one, term for term.
    """
    s2 = float(noise_sd) * float(noise_sd)
    unit = _impulse_terms(kind, shape, sigma)
    if kind == "corner":
        return float(s2 * s2 * unit * unit * (1.0 - 4.0 * float(kappa) ** 2))
    if kind == "blob":
        return float(np.sqrt(s2 * unit))
    return float(np.sqrt(s2 * unit))


#: [M39B / item 6d] THE NOISE ESTIMATE PER IMAGE, by the image's own hash.  `_noise_sd` is one
#: convolution over the frame; keyed on the bytes, an image that is detected twice (two lenses, a
#: re-detect, a pair scored twice) pays once.  Bounded, and the value is a pure function of the
#: bytes, so a hit cannot answer differently from a miss.
_NOISE_SD_CACHE: Dict[str, float] = {}
_NOISE_SD_CAP = 256


def _image_key(g: np.ndarray) -> str:
    import hashlib
    a = np.ascontiguousarray(g)
    return hashlib.sha1(a.tobytes() + str(a.shape).encode() + str(a.dtype).encode()).hexdigest()


def _noise_floor(resp: np.ndarray) -> float:
    """Kept for callers that only have the map: its own robust spread (MAD units)."""
    finite = resp[np.isfinite(resp)]
    if finite.size == 0:
        return float("inf")
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    return med + _KP_NOISE_K * 1.4826 * mad


def _threshold(resp: np.ndarray, quantile: float, floor: float = 0.0) -> float:
    """The detection threshold: the percentile of the response, floored by the noise level.

    [M38 / F6] `floor` is the ABSOLUTE noise-equivalent response (see `_kernel_norm`); `_noise_floor`
    alone cannot separate a blank-with-noise image from a structured one, because its scale
    collapses when most pixels are identical.
    """
    finite = resp[np.isfinite(resp)]
    if finite.size == 0:
        return float("inf")
    return max(float(np.percentile(finite, quantile)),
               _noise_floor(resp) if _KP_NOISE_K < 0 else float(floor))


@dataclass(frozen=True)
class Keypoint:
    kind: str
    x: float
    y: float
    scale: float
    theta: float
    coherence: float
    resp: float
    var_x: float
    var_y: float
    dim: int
    #: [M32] the peak curvature the clip destroys: |den| is the second difference of the response
    #: at the peak (``den = cm + cp - 2 c0``), i.e. HOW SHARP the corner/blob is, and
    #: ``curv = |den| / |c0|`` is the same measurement made scale-tolerant by the response itself.
    #: `var_x`/`var_y` are ``1/(2|den|)`` clipped to [1e-3, 1], which pins at the cap for every
    #: place of a normalised response; these four carry the quantity the clip threw away.
    sharp_x: Optional[float] = None
    sharp_y: Optional[float] = None
    curv_x: Optional[float] = None
    curv_y: Optional[float] = None
    #: front-end frame scale at detection (1.0 at the 256x256 reference), so
    #: `scale / fe_scale` is the resolution-normalised sigma.
    fe_scale: float = 1.0

    @property
    def lens(self) -> str:
        return LENS_OF_KIND.get(self.kind, "Keypoint")

    def as_row(self) -> Dict[str, Any]:
        return {"kind": self.kind, "x": self.x, "y": self.y,
                "scale": self.scale, "theta": self.theta,
                "coherence": self.coherence, "resp": self.resp,
                "var_x": self.var_x, "var_y": self.var_y, "dim": self.dim,
                "sharp_x": self.sharp_x, "sharp_y": self.sharp_y,
                "curv_x": self.curv_x, "curv_y": self.curv_y,
                "lens": self.lens}


def _gray(image: Any) -> np.ndarray:
    """[M38 / F3] THE SHARED GREY: sRGB -> linear light -> BT.709 Y.

    This used to be a plain `mean` of the three channels on gamma-encoded values, which is a
    different luminance from `opponent_channels`' BT.601 luma and from the other two callers';
    the three greys agree to 0.992 in value and disagree by a median of 7.66 degrees in GRADIENT
    ORIENTATION, which is what every lens downstream reads.
    """
    from mechanisms.fixed_features.filters import linear_grey
    return np.asarray(linear_grey(image), dtype=np.float32)


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, sigma, mode="nearest")


def _parabola(c0: float, cm: float, cp: float) -> Tuple[float, float]:
    """Sub-pixel offset and its variance from a 3-point parabola.

    Returns (offset in [-0.5, 0.5], variance).  A flat or convex window has no
    peak, and then the offset is 0 and the variance is the maximum -- an honest
    statement that the fit says nothing, not a silent 0.5.
    """
    den = cm + cp - 2.0 * c0
    if den >= -1e-12:
        return 0.0, 1.0
    off = 0.5 * (cm - cp) / den
    off = max(-0.5, min(0.5, float(off)))
    var = 1.0 / (2.0 * abs(den))
    return off, float(max(1e-3, min(1.0, var)))


def _rel(den: float, c0: float) -> float:
    """``|den| / |c0|``: the relative curvature, tolerant to how large the response is."""
    d = float(abs(den))
    a = float(abs(c0))
    return float(d / a) if a > 0.0 else 0.0


def _var_of(sharp: float, c0: float) -> float:
    """[M38 / F6] THE POSITION VARIANCE, UN-SATURATED.

    `_parabola` returns `1 / (2|den|)` clipped to `[1e-3, 1]`, and on a normalised response `|den|`
    is far below 0.5 everywhere, so the returned variance is the CAP for every place -- M31 measured
    ONE distinct value over 46,059 places and M32 exposed the raw `|den|` beside it.  A capped
    quantity cannot say "across the boundary is tight, along it is not": every keypoint carried the
    same number (and, through `min(1, across + 4)`, `along` was literally 1.0).

    The variance here is `1 / (1 + |den| / |c0|)`: monotone in the sharpness of the peak, bounded in
    (0, 1], scale-tolerant (the same denominator `_rel` uses), and 1.0 exactly when the window is
    flat -- "the fit says nothing" -- which is the semantics the docstring always claimed.
    """
    return float(1.0 / (1.0 + _rel(sharp, c0)))


def _width_var(h: float, c0: float, sigma: float) -> float:
    """[M39B / item 3] THE RIDGE WIDTH, IN PIXELS, AGAINST THE DETECTOR'S OWN LENGTH.

    `_var_of` divides the curvature by the peak's HEIGHT: `1 / (1 + |h|/|c0|)`.  Both scale with
    the edge contrast, and on the response the peak's shape is set by the DETECTOR's smoothing, so
    the ratio is a constant of the filter, not a reading of the image.  Measured, 6 angles x 5 blur
    widths: `across` covered 0.862-0.976 while the physical ridge width moved 2.50-6.35 px, and on
    the tangent axis (a ridge has no maximum along itself) `|h| -> 0`, so `along` pinned at 1.000.

    The width is the quantity that has the shape: a maximum `h < 0` with height `c0` has
    `w^2 = c0 / |h|` (px^2), and the variance is `w^2 / (w^2 + L^2)` with `L = 1.5 sigma` -- the
    scale at which this detector cannot resolve anything finer, and the scale of the structure
    window it already uses.  Monotone in sharpness (a sharper edge is a narrower ridge -> a
    smaller variance), bounded in (0, 1), and 1.0 exactly when the axis has NO maximum at all.

    The `h < 0` test is also a fix: `_var_of(abs(h), c0)` reads the magnitude, so a TROUGH along
    the axis was given the same tight variance as a peak.
    """
    try:
        h = float(h)
        c0 = float(c0)
    except (TypeError, ValueError):
        return 1.0
    if not (h < 0.0) or not np.isfinite(h) or not (c0 > 0.0):
        return 1.0
    w2 = c0 / -h
    if not np.isfinite(w2) or w2 <= 0.0:
        return 1.0
    L2 = (1.5 * float(sigma)) ** 2
    return float(w2 / (w2 + L2))


def _parabola_curv(c0: float, cm: float, cp: float) -> Tuple[float, float, float]:
    """``(offset, clipped variance, |den|)`` -- the variance's own denominator, exposed (M32).

    ``_parabola`` returns ``1 / (2|den|)`` clipped to [1e-3, 1]; on a normalised response ``|den|``
    is far below 0.5 for every place, so the returned variance is the CAP for all of them and the
    column is constant (M31 measured one distinct value over 46,059 places).  ``|den|`` is the
    measurement the clip discarded; ``|den|/|c0|`` is the same thing made scale-tolerant.
    """
    off, var = _parabola(c0, cm, cp)
    den = cm + cp - 2.0 * c0
    return off, var, float(abs(den))


def _local_maxima(resp: np.ndarray, thr: float, cap: int) -> List[Tuple[float, int, int]]:
    """3x3 local maxima of `resp` above `thr`, strongest first, deterministic."""
    from scipy.ndimage import maximum_filter
    if resp.size == 0:
        return []
    m = maximum_filter(resp, size=3, mode="nearest")
    ys, xs = np.nonzero((resp >= m) & (resp > thr) & np.isfinite(resp))
    if ys.size == 0:
        return []
    vals = resp[ys, xs]
    order = np.lexsort((xs, ys, -vals))
    out: List[Tuple[float, int, int]] = []
    for i in order[:cap]:
        out.append((float(vals[i]), int(ys[i]), int(xs[i])))
    return out


def _orientation(jxx: float, jyy: float, jxy: float) -> Tuple[float, float]:
    """(theta, coherence) of a 2x2 structure tensor."""
    tr = jxx + jyy
    det = jxx * jyy - jxy * jxy
    disc = max(0.0, tr * tr / 4.0 - det)
    root = float(np.sqrt(disc))
    l1 = tr / 2.0 + root
    l2 = tr / 2.0 - root
    coh = (l1 - l2) / (l1 + l2) if (l1 + l2) > 1e-12 else 0.0
    theta = 0.5 * float(np.arctan2(2.0 * jxy, jxx - jyy))
    return theta, float(max(0.0, min(1.0, coh)))


def _nms(points: List[Keypoint], min_sep: float) -> List[Keypoint]:
    # [Audit/perf] log2(scale) once per keypoint (the sort order and
    # clash test are unchanged; scale ratios on the detector ladder
    # are powers of two, so the subtraction is exact there).
    def _log2_scale(_s: float) -> float:
        return math.log2(_s) if _s > 0.0 else float("-inf")

    keep: List[Tuple[Keypoint, float]] = []
    for p in sorted(points, key=lambda q: (-q.resp, q.kind, q.x, q.y, q.scale)):
        _lp = _log2_scale(float(p.scale))
        clash = False
        for q, _lq in keep:
            # [Audit-2] a non-positive scale reads -inf: two of those
            # would compute -inf - -inf = NaN (never <= the octave
            # gate, so no clash was ever reported).  Both -inf means
            # the SAME (unmeasured) scale; exactly one means different
            # scale regimes, which cannot clash on scale grounds.
            if _lp == float("-inf") or _lq == float("-inf"):
                _scale_ok = (_lp == _lq)
            else:
                _scale_ok = abs(_lp - _lq) <= SCALE_OCTAVES
            if (abs(p.x - q.x) <= min_sep and abs(p.y - q.y) <= min_sep
                    and _scale_ok):
                clash = True
                break
        if not clash:
            keep.append((p, _lp))
    return [p for p, _l in keep]


def detect(image: Any, sigmas: Sequence[float] = None,
           harris_k: float = 0.05, min_sep: float = None,
           max_per_kind: int = 220, corner_quantile: float = 98.5,
           blob_quantile: float = 98.5, edge_quantile: float = 97.0
           ) -> List[Keypoint]:
    """Detect corners, blobs and boundary-arc points.  Deterministic.

    [M57 / 3.2] THE SIGMA LADDER AND THE MINIMUM SEPARATION ARE PIXEL QUANTITIES, SO THEY
    SCALE WITH THE FRAME.  The ladder (1.0, 1.6, 2.5, 4.0 px) and the NMS separation (2 px) were
    constants, so the same object photographed at 128, 256 and 512 pixels was described by
    DIFFERENT relative scales -- at 512 every keypoint was at the bottom of a ladder that only
    covered the finest 3% of the object, at 128 the coarsest rung was a quarter of its size.
    The front end's own `_front_end_scale(h, w)` (1.0 at the 256x256 reference) now multiplies
    both, so one physical structure is detected at one relative scale at every size.
    `sigmas=None` and `min_sep=None` mean "the ladder for this image"; passing either explicitly
    keeps the caller's exact numbers (the harness and the tests rely on that).
    """
    g_probe = _gray(image)
    if getattr(g_probe, "ndim", 0) == 2 and min(g_probe.shape) >= 5:
        _fe = _front_end_scale_px(int(g_probe.shape[0]), int(g_probe.shape[1]))
    else:
        _fe = 1.0
    if sigmas is None:
        sigmas = tuple(float(s) * _fe for s in DEFAULT_SIGMAS)
    if min_sep is None:
        min_sep = float(MIN_SEPARATION_PX) * _fe
    from scipy.ndimage import gaussian_laplace
    g = _gray(image)
    if g.ndim != 2 or min(g.shape) < 5:
        return []
    out: List[Keypoint] = []
    #: [M38 / F6] the image's own noise level, estimated ONCE from the unblurred grey: every floor
    #: below is this, pushed through the filter that produces the response.
    if _KP_NOISE_K > 0.0:
        #: [M39B / item 6d] per-image, by hash: the detector runs more than once per image in a
        #: pair, and the estimate is a pure function of the bytes.
        _ik = _image_key(g)
        _s_noise = _NOISE_SD_CACHE.get(_ik)
        if _s_noise is None:
            _s_noise = _noise_sd(g)
            if len(_NOISE_SD_CACHE) > _NOISE_SD_CAP:          # pragma: no cover - bounded
                _NOISE_SD_CACHE.clear()
            _NOISE_SD_CACHE[_ik] = _s_noise
    else:
        _s_noise = 0.0

    for sigma in sigmas:
        gs = _blur(g, sigma)
        gy, gx = np.gradient(gs)
        w = sigma * 1.5
        jxx = _blur(gx * gx, w)
        jyy = _blur(gy * gy, w)
        jxy = _blur(gx * gy, w)

        # --- corners: Harris, sub-pixel from the response itself
        for scale_norm in (1.0,):
            har = (jxx * jyy - jxy * jxy) - harris_k * (jxx + jyy) ** 2
            har = scale_norm * har
            finite = har[np.isfinite(har)]
            if finite.size == 0:
                continue
            thr = _threshold(har, corner_quantile,
                             _KP_NOISE_K * _KP_NOISE_TAIL["corner"] * _noise_response(
                                 "corner", g.shape, sigma, harris_k, _s_noise))
            if not np.isfinite(thr) or thr <= 0.0:
                thr = float(np.max(finite)) * 0.5
            for val, y, x in _local_maxima(har, thr, max_per_kind):
                ox, vx, sx = _parabola_curv(float(har[y, x]), float(har[y, x - 1]),
                                           float(har[y, x + 1])) if 0 < x < g.shape[1] - 1 \
                    else (0.0, 1.0, 0.0)
                oy, vy, sy = _parabola_curv(float(har[y, x]), float(har[y - 1, x]),
                                           float(har[y + 1, x])) if 0 < y < g.shape[0] - 1 \
                    else (0.0, 1.0, 0.0)
                theta, coh = _orientation(float(jxx[y, x]), float(jyy[y, x]),
                                          float(jxy[y, x]))
                _vx, _vy = _var_of(sx, val), _var_of(sy, val)
                out.append(Keypoint("corner", x + ox, y + oy, float(sigma),
                                    theta, coh, float(val), _vx, _vy, 2,
                                    sx, sy, _rel(sx, val), _rel(sy, val),
                                    fe_scale=float(_fe)))

        # --- blobs: LoG, sub-pixel from the LoG response
        log = -float(sigma) ** 2 * gaussian_laplace(g, float(sigma),
                                                    mode="nearest")
        alog = np.abs(log)
        finite = alog[np.isfinite(alog)]
        if finite.size:
            thr = _threshold(alog, blob_quantile,
                             _KP_NOISE_K * _KP_NOISE_TAIL["blob"] * _noise_response(
                                 "blob", g.shape, sigma, harris_k, _s_noise))
            for val, y, x in _local_maxima(alog, thr, max_per_kind):
                ox, vx, sx = _parabola_curv(float(alog[y, x]), float(alog[y, x - 1]),
                                           float(alog[y, x + 1])) if 0 < x < g.shape[1] - 1 \
                    else (0.0, 1.0, 0.0)
                oy, vy, sy = _parabola_curv(float(alog[y, x]), float(alog[y - 1, x]),
                                           float(alog[y + 1, x])) if 0 < y < g.shape[0] - 1 \
                    else (0.0, 1.0, 0.0)
                theta, coh = _orientation(float(jxx[y, x]), float(jyy[y, x]),
                                          float(jxy[y, x]))
                _vx, _vy = _var_of(sx, val), _var_of(sy, val)
                out.append(Keypoint("blob", x + ox, y + oy, float(sigma),
                                    theta, coh, float(val), _vx, _vy, 2,
                                    sx, sy, _rel(sx, val), _rel(sy, val),
                                    fe_scale=float(_fe)))

        # --- boundary arc points: gradient-magnitude ridge, flagged 1-D
        mag = np.hypot(gx, gy)
        finite = mag[np.isfinite(mag)]
        if finite.size:
            thr = _threshold(mag, edge_quantile,
                             _KP_NOISE_K * _KP_NOISE_TAIL["edge"] * _noise_response(
                                 "edge", g.shape, sigma, harris_k, _s_noise))
            for val, y, x in _local_maxima(mag, thr, max_per_kind):
                if not (0 < x < g.shape[1] - 1 and 0 < y < g.shape[0] - 1):
                    continue
                ox, vx, sx = _parabola_curv(float(mag[y, x]), float(mag[y, x - 1]),
                                            float(mag[y, x + 1]))
                oy, vy, sy = _parabola_curv(float(mag[y, x]), float(mag[y - 1, x]),
                                            float(mag[y + 1, x]))
                theta, coh = _orientation(float(jxx[y, x]), float(jyy[y, x]),
                                          float(jxy[y, x]))
                # ACROSS the boundary is reliable, ALONG it is not: the
                # variance is inflated along theta and tightened across it.
                if _KP_RATIO:
                    # [M36/AUDIT-B3] THE TWO VARIANCES ARE THE TWO AXES, AND [M38 / F6] THEY ARE
                    # THE TWO AXES OF THE KEYPOINT'S OWN FRAME.  `0.5*(vx+vy)` with
                    # `min(1.0, across + 4.0)` was a constant (`along` was 1.0 for every keypoint:
                    # 0 of 2,218 values below 1).  M36 replaced it with the raw `vx, vy`, which is
                    # right about the PAIR and wrong about the FRAME: `vx` is the curvature along
                    # image x, and the boundary runs at `theta`, so on a 45-degree edge the
                    # "across" and "along" labels were swapped.  The curvature pair is rotated
                    # into the frame the keypoint declares:
                    #     across = cos^2(theta) * vx + sin^2(theta) * vy   (normal to the edge)
                    #     along  = sin^2(theta) * vx + cos^2(theta) * vy   (the edge's own tangent)
                    # [M38 / F6] ... AND THE OFF-DIAGONAL TERM IS MEASURED, because a rotation of
                    # the DIAGONAL alone cannot see a 45-degree edge: there cos^2 = sin^2 = 1/2, so
                    # `across` and `along` collapse to the same average and the anisotropy is
                    # unobservable (measured: share(across < along) = 0.18 on a 45-degree step,
                    # against 1.00 at 0 and 90 degrees -- the 45-degree failure is the absence of
                    # `h_xy`, not a property of the edge).  The full 2x2 second-derivative matrix
                    # of the ridge response is measured: `h_xx`, `h_yy` from the two 1-D windows
                    # already read, and `h_xy` from the diagonal window (the second difference
                    # along (1,1) is `h_xx + 2 h_xy + h_yy`), so the pair is the true quadratic
                    # form along the keypoint's own normal and tangent.
                    _c, _s = float(np.cos(theta)), float(np.sin(theta))
                    _d_xx = float(mag[y, x - 1]) + float(mag[y, x + 1]) - 2.0 * float(val)
                    _d_yy = float(mag[y - 1, x]) + float(mag[y + 1, x]) - 2.0 * float(val)
                    _d_pp = (float(mag[y + 1, x + 1]) + float(mag[y - 1, x - 1])
                             - 2.0 * float(val))
                    _h_xy = 0.5 * (_d_pp - _d_xx - _d_yy)
                    _h_nn = (_c * _c * _d_xx + 2.0 * _c * _s * _h_xy + _s * _s * _d_yy)
                    _h_tt = (_s * _s * _d_xx - 2.0 * _c * _s * _h_xy + _c * _c * _d_yy)
                    #: [M39B / item 3] the width form: monotone in sharpness and honest about a
                    #: ridge that has no maximum along its own tangent (`along` = 1.0 there is a
                    #: measurement, not a saturation -- the tangent really is unlocalised).
                    across = _width_var(_h_nn, float(val), float(sigma))
                    along = _width_var(_h_tt, float(val), float(sigma))
                else:
                    _vx, _vy = _var_of(sx, val), _var_of(sy, val)
                    across = 0.5 * (_vx + _vy)
                    along = 0.5 * (_vx + _vy)
                out.append(Keypoint("edge", x + ox, y + oy, float(sigma),
                                    theta + np.pi / 2.0, coh, float(val),
                                    across, along, 1,
                                    sx, sy, _rel(sx, val), _rel(sy, val),
                                    fe_scale=float(_fe)))

    return _nms(out, float(min_sep))


def detected(out: List[Keypoint]) -> Dict[str, int]:
    """Counts by kind, for a caller that only wants to know what fired."""
    c: Dict[str, int] = {}
    for p in out:
        c[p.kind] = c.get(p.kind, 0) + 1
    return c


# ---------------------------------------------------------------------------
# [MISSION 6 / STEP 2] THE LAYER AS BINDER DETECTIONS
# ---------------------------------------------------------------------------
#: Orientation bins over pi (a direction has no sign) and the scale index.
THETA_BINS: int = 12
COHERENCE_BINS: int = 4
KIND_INDEX: Dict[str, int] = {"corner": 0, "blob": 1, "edge": 2}


def _q(v: float, lo: float, hi: float, n: int) -> int:
    if hi <= lo:
        return 0
    x = (float(v) - lo) / (hi - lo)
    return int(max(0, min(n - 1, int(x * n))))


def signature_of(p: Keypoint) -> Any:
    """The signature a keypoint node carries.

    Quantised so that the SAME feature seen from another view lands in the same
    bin: orientation to pi/12, coherence to quarters, scale to its sigma index,
    kind to its own slot.  This is what `identity` reads, so it must be stable
    under small pose change and MUST NOT carry position.

    [M16] The bins are an INDEX, not a verdict.  This class name is not a key in
    the registries (`core/registries.py:1540`), so with the flag off the graded
    kernel is never reached and a keypoint pair scores 1.0 on bin equality and
    0.0 on one bin of difference -- a 15 deg rotation is one bin.  Under
    `KP_GRADED_SIMILARITY` the class gets a constitution
    (`core/keypoint_classes.py`) and the same tuple is compared by the kernel
    every other class uses; `KP_GRADED_VARIANT` selects the theta tuning width.
    """
    from mechanisms.contracts.types import TypedSignature
    import mechanisms.contracts.keypoint_classes as _KPC
    _KPC.maybe_register()
    th = float(p.theta) % np.pi
    return TypedSignature(
        kind="CANONICAL",
        class_=LENS_OF_KIND.get(p.kind, "Keypoint"),
        quantized=(float(_q(th, 0.0, np.pi, THETA_BINS)),
                   float(_q(p.coherence, 0.0, 1.0, COHERENCE_BINS)),
                   float(round(float(p.scale) / max(float(getattr(p, "fe_scale", 1.0)), 1e-9), 3)),
                   float(KIND_INDEX.get(p.kind, 3)),
                   float(p.dim)),
        population=_KPC.population_of(p),
    )


def aniso_meta_of(p: Keypoint) -> Tuple[float, float, float, int]:
    """[L11] The anisotropy side-car of one keypoint, as
    ``(theta_normal, var_across, var_along, dim)`` -- the tuple shape
    every opt-in anisotropic consumer takes.  ``theta_normal`` is the
    angle of the ACROSS (normal) axis: ``n = (cos, sin)``,
    ``t = (-sin, cos)`` along the boundary/point frame.

    Edge keypoints store ``theta + pi/2`` (the tangent), so their
    normal is recovered by subtracting pi/2 and their ``var_x/var_y``
    already ARE the (across, along) pair.  Corner/blob keypoints
    store the dominant gradient direction and per-image-axis
    variances; theirs are rotated into the (normal, tangent) pair
    (diagonal approximation -- no off-diagonal term is measured for
    dim 2).  The variances are the detector's dimensionless (0, 1]
    quantities, carried verbatim; consumers apply their own floors.
    """
    theta = float(p.theta)
    dim = int(p.dim)
    vx, vy = float(p.var_x), float(p.var_y)
    if dim == 1:
        return (theta - float(np.pi) / 2.0, vx, vy, dim)
    tn = theta
    c, s = float(np.cos(tn)), float(np.sin(tn))
    across = c * c * vx + s * s * vy
    along = s * s * vx + c * c * vy
    return (tn, float(across), float(along), dim)


def anchor_of(p: Keypoint, idx: int) -> Tuple[Any, ...]:
    """A unique, hashable anchor key for a keypoint (never an int region id)."""
    return ("kp", str(p.kind), int(idx))


def as_detections(image: Any, t: int = 0, **kw: Any) -> Tuple[List[Any], Dict[Any, Tuple[float, float, float]]]:
    """(detections, anchor -> position) for one image.

    The position map is the part that makes the writer real: the binder looks a
    node's position up by its anchor, so every keypoint hands it its own
    sub-pixel (x, y) with z = 0.
    """
    from mechanisms.contracts.types import Detection
    pts = detect(image, **kw)
    dets: List[Any] = []
    pos: Dict[Any, Tuple[float, float, float]] = {}
    # [M38 / F6] z IS A SALIENCE, SO IT MUST BE ON ONE SCALE.  `z = p.resp` handed the binder a
    # Harris response (order 1e-2), a LoG magnitude (order 1e1) and a gradient magnitude (order
    # 1e-1) as if they were the same quantity: a blob outranked every corner by three orders of
    # magnitude for no reason but its units.  Each kind is divided by its own maximum, so z is the
    # detection's strength RELATIVE TO ITS OWN KIND and a cross-kind comparison is meaningful.
    _zmax: Dict[str, float] = {}
    for _p in pts:
        _zmax[_p.kind] = max(_zmax.get(_p.kind, 0.0), abs(float(_p.resp)))
    for i, p in enumerate(pts):
        a = anchor_of(p, i)
        pos[a] = (float(p.x), float(p.y), 0.0)
        _m = _zmax.get(p.kind, 0.0)
        _z = (abs(float(p.resp)) / _m) if _m > 0.0 else 0.0
        d = Detection(k=LENS_OF_KIND.get(p.kind, "Keypoint"),
                      source_layer=0, scale=0, sigma=signature_of(p),
                      alpha=a, z=float(_z), t=int(t), rho=())
        # The detection's own measured place, so the writer fix carries it even
        # if the map lookup is bypassed by a caller.
        object.__setattr__(d, "_place_pos", (float(p.x), float(p.y)))
        # [L11] the anisotropy side-car (not identity: see
        # core/types.py `_kp_aniso`), for opt-in anisotropic consumers.
        object.__setattr__(d, "_kp_aniso", aniso_meta_of(p))
        dets.append(d)
    return dets, pos

```

### `mechanisms/fixed_features/local_difference.py:1-665`

```python
"""[MISSION 36 / PART B] THE DENSE LOCAL-DIFFERENCE FIELD.

WHAT THIS IS.  A node wherever the LOCAL CONTENT DIFFERS from its neighbourhood,
at several scales, at every location the difference clears a threshold -- not on a
lattice, and with no segmenter anywhere.  A uniform region produces nothing; a
shading gradient, a colour edge, a texture boundary and a contour all produce
nodes.

THE OPERATION, and why each part of it is the right one:

  * CENTRE-SURROUND.  The difference is measured as a difference of Gaussians of
    the local energy, exactly the retinal operation (`perception.filters.
    center_surround`): a zero-mean kernel, so a uniform field gives exactly 0
    (Kuffler 1953).  Dividing by the local mean (Weber) is what keeps the
    response to the SAME surface stable under a change of illumination (Turner et
    al. 2018): the node exists for a ratio, not for a brightness.
  * THE RADII ARE THE FILTER'S OWN.  Every radius below is a multiple of the
    Gabor filter's sigma at that scale (`GABOR_SIGMA_X_FRAC / sf`), never a fixed
    pixel count, so the same physical structure is measured the same way at any
    image size.
  * QUADRATURE ENERGY, POOLED (B2).  The measurement at a scale is the quadrature
    pair's squared sum over the bank and a Gaussian pool (`POOL_FRAC * sigma`),
    so a response survives a small shift without an interest point: a complex
    cell answers its orientation ANYWHERE in a small region (Adelson & Bergen
    1985).
  * OVERCOMPLETE.  Three scales, all orientations, both colour opponents; a node
    is minted per local maximum per scale, so supports overlap and the field
    covers the surface rather than sampling points on it (Olshausen & Field 1997;
    Nauhaus 2016).
  * ACTIVITY IS SPARSE, COVERAGE IS NOT.  Only positions where the difference
    clears the threshold are nodes (Tang et al. 2018: few units active), and the
    count is a property of the IMAGE, not of a grid -- `nodes_per_image` on a
    uniform patch is 0 and on a textured one is large (see `selftest_contrast`).

WHAT IT IS NOT.  No region growing, no patch boundary decision, no merging, no
clustering: a threshold on a local difference measurement, then a local maximum.
Nothing here decides what an object is.

WHAT IT CARRIES.  One `DENSE_FIELD` signature per node, holding the local content:
the dominant orientation, the orientation coherence, the Weber contrast that
minted it, the local opponent colour and luminance, and the scale.  The class is
registered in `core.registries` (`POPULATION_SLOTS`, `POPULATION_AXES`,
`CONSTITUTIONAL_RANGES`, `CIRCULAR_CYCLE_LENGTHS`), so the tree's own kernel
compares it (`core.types._similarity_gaussian`); an unregistered class scores 0.0.

POSITION IS NOT CLAIMED TO BE STABLE.  A dense node is carried by the place it
attaches to (`matching/placement_join.py`), which is why nothing downstream treats
its coordinates as an identity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: The class name every dense node's signature carries.
DENSE_CLASS = "DENSE_FIELD"

#: Scales used, as INDICES into the Gabor bank's sf axis.  The bank's sf band is
#: geometric, so these are roughly one octave apart; the sigma of each is
#: `GABOR_SIGMA_X_FRAC / sf` (9.3 / 3.9 / 1.6 px at the 256-px reference).
DENSE_SCALES: Tuple[int, ...] = (0, 2, 4)

#: The pool radius, as a fraction of the scale's own sigma (B2).
POOL_FRAC: float = 0.5
#: Centre and surround radii, as fractions of the scale's own sigma (B1).
CENTRE_FRAC: float = 0.5
SURROUND_FRAC: float = 1.5
#: A node is minted where the normalised difference reaches this.  A FIXED
#: constant, not a quantile: a per-image quantile would mint the same number of
#: nodes on every image, which is exactly the lattice defect B4 tests for.
DENSE_TAU: float = 0.25
#: The local maximum footprint, as a fraction of the scale's sigma.  Two nodes of
#: one scale are at least this far apart; nodes of DIFFERENT scales may coincide
#: (their supports differ, which is the overcomplete part).
PEAK_FRAC: float = 0.75

#: [M36/B1] THE SAMPLING RULE THAT MAKES COVERAGE DENSE.  A local maximum alone is
#: a SPARSITY device: on 256x256 it produced ~514 nodes against the cell's 518
#: places -- one dense node per place, so the second level added nothing to the
#: first.  The mission's distinction is sparse CODING vs sparse SAMPLING: the
#: sampling must be dense.  So the node set is the greedy packing of the
#: ABOVE-THRESHOLD sites, taking the strongest first and rejecting any site closer
#: than MIN_SPACING_FRAC * sigma to a site already taken at that scale.  That is
#: still one threshold on a local difference measurement plus a spacing rule --
#: no region, no merge, no boundary decision -- and it guarantees that no content
#: region wider than the scale is left without a node.
#: PRE-REGISTERED at 1.5 (a node every one-and-a-half sigmas), not tuned.
MIN_SPACING_FRAC: float = 1.5

#: The pre-fix control: peaks only, no packing (kept so the report can name both).
DENSE_PEAK_ONLY: bool = False
#: Floor on the Weber denominator, in the same units as the pooled energy.
_WEBER_EPS: float = 1e-3
#: [M36/B1 FIX] THE DENOMINATOR'S FLOOR, as a fraction of the frame's MEDIAN
#: surround energy at that scale.  Without it the Weber ratio divides by a
#: surround that can be ~0 in a smooth area, and sensor noise is amplified into
#: "content": measured on cup1-035-045, the SMOOTHEST decile of 32x32 patches
#: inside the object yielded 25.6 nodes per patch while the MOST TEXTURED decile
#: yielded 8.3 -- the field read the absence of content as content.  With the
#: floor the ratio cannot exceed the frame's own typical energy scale, so a
#: smooth area stays quiet and a textured one does not.
#: PRE-REGISTERED at 0.5 (half the frame's median energy) -- not tuned.
DENOM_FLOOR_FRAC: float = 0.5
#: HOW THE DIFFERENCE IS NORMALISED (see `normaliser_choice`):
#:   "local"  -- divide by the local surround mean (Weber).  Invariant to a local
#:               illumination change; normalises away an image's global contrast,
#:               which is why a globally busier frame can give FEWER peaks.
#:   "global" -- divide by the frame's median surround (one number per scale).
#:               Invariant to an overall gain change and keeps the image-to-image
#:               contrast ordering.
#:   "none"   -- no normalisation (the control: a gain change moves the count).
#: The default is set by `DENSE_NORMALISER` in parameters; `normaliser_choice`
#: documents the measurement that chose it.
DENSE_NORMALISER: str = "local"


@dataclass(frozen=True)
class DenseNode:
    """One dense node: where it is, at what scale, and what it holds."""

    x: float
    y: float
    scale_index: int
    sigma_px: float
    support_px: float
    #: the local difference that minted it, in [0, inf) -- Weber-normalised
    activity: float
    #: the registered slot values, IN SLOT ORDER (core.slots.SLOT_NAMES[DENSE_CLASS])
    slots: Tuple[float, ...]
    #: the same measurements BEFORE quantisation (the population's centres)
    values: Tuple[float, ...]
    #: [M58 / PART 2b, F4] (theta_c, coh_c): the node's own CHROMATIC orientation and coherence,
    #: measured on the oriented chromatic tensor exactly as `theta`/`coh` are on the luminance one.
    #: `None` when the chromatic bank is off, which is the pre-fix behaviour exactly.  Not part of
    #: `values`: the slot vector's arity is a contract, and a stored field's seven columns must
    #: keep meaning what they meant.
    chroma: Optional[Tuple[float, float]] = None

    def anchor(self) -> Tuple[float, float, float]:
        """The node's anchor tuple: position plus the scale it was measured at."""
        return (float(self.x), float(self.y), float(self.scale_index))

    # --- the named slots, read in ONE place rather than by index at the call sites ---
    @property
    def theta(self) -> float:
        """Dominant local orientation, AXIAL, in [0, pi)."""
        return float(self.values[0])

    @property
    def coh(self) -> float:
        """Orientation coherence: the vector strength of the node's orientation marginal."""
        return float(self.values[1])

    @property
    def energy(self) -> float:
        """The Weber-normalised local difference that minted the node."""
        return float(self.values[2])

    def slot(self, name: str) -> float:
        """One slot by NAME (the layout's order is the registry's business, not a caller's)."""
        from mechanisms.contracts.registries import POPULATION_SLOTS
        names = [s.name for s in POPULATION_SLOTS[DENSE_CLASS]]
        return float(self.values[names.index(str(name))])


@dataclass
class DenseField:
    """The field of one image: its nodes plus the maps they were read from."""

    nodes: Tuple[DenseNode, ...]
    #: per-scale (activity, energy, coherence) maps, for the measurements in
    #: `coverage`/`stability` and for a test that wants to look at the field.
    maps: Dict[str, Any] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
def _planes(rgb: Any, *, linear_chroma: bool = True) -> Dict[str, np.ndarray]:
    """The front end's own planes: lum, rg, by (one luminance path, as the chains use)."""
    from mechanisms.contours_ownership.chain_flanks import planes_from_rgb
    pl = planes_from_rgb(np.asarray(rgb), linear_chroma=linear_chroma)
    if pl is not None and all(k in pl for k in ("lum", "rg", "by")):
        return {k: np.asarray(pl[k], dtype=np.float32) for k in ("lum", "rg", "by")}
    from mechanisms.fixed_features.filters import opponent_channels
    opp = opponent_channels(np.asarray(rgb), linear_chroma=linear_chroma)
    return {"lum": np.asarray(opp[:, :, 0], dtype=np.float32),
            "rg": np.asarray(opp[:, :, 1], dtype=np.float32),
            "by": np.asarray(opp[:, :, 2], dtype=np.float32)}


def _front_end_scale(h: int, w: int) -> float:
    """The bank's scale for a frame: 1.0 at the 256-px reference (the tree's convention)."""
    return max(float(min(h, w)) / 256.0, 1e-6)


def _normaliser() -> str:
    """The normaliser in force: the parameter if declared, else the module default."""
    try:
        import mechanisms.contracts._text as P
        v = str(getattr(P, "DENSE_NORMALISER", "") or DENSE_NORMALISER)
    except Exception:  # pragma: no cover
        v = DENSE_NORMALISER
    return v if v in ("local", "local_none", "global", "none") else DENSE_NORMALISER


def _norm01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def _local_maxima(activity: np.ndarray, sigma: float, border_mode: str) -> np.ndarray:
    """A boolean mask of local maxima, one footprint per scale (content-driven spacing)."""
    from scipy.ndimage import maximum_filter
    size = int(max(3, 2 * int(math.ceil(PEAK_FRAC * float(sigma))) + 1))
    return (activity >= maximum_filter(activity, size=size, mode=border_mode)) & \
           (activity >= DENSE_TAU)


def _pack(activity: np.ndarray, sigma: float, tau: float,
          spacing_frac: Optional[float] = None, peak_only: Optional[bool] = None,
          *, border_mode: str = "reflect") -> np.ndarray:
    """The node mask at one scale: greedy packing of the above-threshold sites.

    Order is by activity, descending, so a local maximum always wins its own
    neighbourhood; a site is rejected when a site already taken is closer than
    ``spacing_frac * sigma`` in EUCLIDEAN distance.  Deterministic: ties in
    activity are broken by (y, x), and the grid test is a fixed integer radius.
    """
    sf = MIN_SPACING_FRAC if spacing_frac is None else float(spacing_frac)
    if bool(DENSE_PEAK_ONLY if peak_only is None else peak_only) or sf <= 0.0:
        return _local_maxima(activity, sigma, border_mode)
    cand = np.asarray(activity, dtype=np.float64) >= float(tau)
    if not cand.any():
        return np.zeros(activity.shape, dtype=bool)
    ys, xs = np.nonzero(cand)
    vals = activity[ys, xs].astype(np.float64)
    order = np.lexsort((xs, ys, -vals))
    r = float(sf) * float(sigma)
    r2 = r * r
    taken = np.zeros(activity.shape, dtype=bool)
    rad = int(math.ceil(r))
    if rad <= 0:
        return cand
    h, w = activity.shape
    for i in order.tolist():
        y = int(ys[i]); x = int(xs[i])
        if taken[y, x]:
            continue
        y0, y1 = max(0, y - rad), min(h, y + rad + 1)
        x0, x1 = max(0, x - rad), min(w, x + rad + 1)
        win = taken[y0:y1, x0:x1]
        if win.any():
            wy, wx = np.nonzero(win)
            dy = (wy + y0) - y
            dx = (wx + x0) - x
            if (dy * dy + dx * dx).min() <= r2:
                continue
        taken[y, x] = True
    return taken


def dense_settings_key() -> tuple:
    """Runtime inputs to the RGB dense field, not graph or matcher settings."""
    import mechanisms.contracts._text as P

    return (_normaliser(), bool(P.CHROMATIC_ORIENTED_BANK), P.GREY_FORM,
            P.LUM_ADAPT_FRAC, P.LUM_ADAPT_L0, P.LUM_ADAPT_A,
            P.GABOR_N_THETA, P.GABOR_SF_MIN, P.GABOR_SF_MAX, P.GABOR_N_SF,
            P.GABOR_SIGMA_X_FRAC, P.GABOR_ASPECT, P.GABOR_KERNEL_SIZE_FROM_MAX_SIGMA,
            P.GABOR_KERNEL_MAX, P.FFT_KERNEL_THRESHOLD)


def dense_field(rgb: Any, *, scales: Sequence[int] = DENSE_SCALES,
                tau: Optional[float] = None, border_mode: str = "reflect",
                linear_chroma: bool = True) -> DenseField:
    """The dense local-difference field of one image.

    Returns the nodes (canonically ordered by scale, then y, then x) and the maps
    they were read from.  Pure function of the pixels and the parameters.
    """
    from scipy.ndimage import gaussian_filter
    from mechanisms.fixed_features.filters import GaborBank, compute_responses

    img = np.asarray(rgb)
    if img.ndim == 3:
        h, w = int(img.shape[0]), int(img.shape[1])
    else:  # pragma: no cover - a single-channel frame still has a field
        h, w = int(img.shape[0]), int(img.shape[1])
    if border_mode not in ("nearest", "reflect"):
        raise ValueError(f"unsupported dense field border mode: {border_mode!r}")
    planes = _planes(img, linear_chroma=linear_chroma)
    lum = _norm_planes_lum(planes["lum"])
    scale_fe = _front_end_scale(h, w)
    bank = GaborBank.build_default(scale_fe)
    resp = compute_responses(bank, lum)
    energy_all = np.asarray(resp["complex"], dtype=np.float32)     # (nt, nsf, H, W)
    import mechanisms.contracts._text as _P
    #: [M58 / PART 2b, F4] THE ORIENTED CHROMATIC ENERGY IS KEPT AS ITS OWN TENSOR, not only
    #: folded into the mask through `max()`.  Measured on apple1/000-000: a chromatic plane is the
    #: maximum in 46.4% of (theta, band, y, x) cells, so the energy is there -- but every node's
    #: OWN angle, coherence and energy slots were read from `theta_marg` built on the LUMINANCE
    #: tensor, so a node that exists only because of an isoluminant colour edge reported the
    #: luminance orientation of its neighbourhood (typically no oriented luminance structure at
    #: all).  `energy_chroma` is the same (theta, band, H, W) shape so the two can be compared
    #: per node, and it is None when the bank is off, so the off path is bit-identical.
    energy_chroma = None
    if bool(getattr(_P, "CHROMATIC_ORIENTED_BANK", False)) and img.ndim == 3:
        # [M54 / CLOSE-4, C1, D8] Chromatic oriented quadrature energy on opponent planes.
        _rg_c = np.asarray(compute_responses(bank, np.asarray(planes["rg"], dtype=np.float32))["complex"], dtype=np.float32)
        _by_c = np.asarray(compute_responses(bank, np.asarray(planes["by"], dtype=np.float32))["complex"], dtype=np.float32)
        energy_chroma = np.maximum(_rg_c, _by_c)
        #: [Build F3 / #5 DECOUPLING] `energy_chroma` is NEVER folded into
        #: `energy_all` any more: `energy_all` here is the purely
        #: luminance tensor driving `DenseNode.theta` / `DenseNode.coh`
        #: and the luminance activity term.  Chromatic
        #: orientation/coherence live strictly on `DenseNode.chroma`,
        #: read from `energy_chroma` via `theta_marg_c`.  Previously the
        #: max() meant an isoluminant chromatic edge overwrote the
        #: luminance orientation marginal, leaking colour into every
        #: downstream SURFACE orientation read from `node.theta`.
        #: Chromatic energy still contributes to node PLACEMENT through
        #: the separate `act_col` term (exposed per-scale as
        #: `activity_col_<isf>`), so isoluminant edges still mint nodes
        #: that carry a real `.chroma` measurement.
    nt = int(energy_all.shape[0])

    thr = float(DENSE_TAU if tau is None else tau)
    nodes: List[DenseNode] = []
    maps: Dict[str, Any] = {}
    stats: Dict[str, Any] = {"scales": [], "tau": thr, "n_theta": nt}

    for isf in scales:
        isf = int(isf)
        if isf < 0 or isf >= energy_all.shape[1]:
            continue
        sigma = float(bank_sigma(bank, isf))
        energy = np.asarray(energy_all[:, isf], dtype=np.float32)   # (nt, H, W)
        summed = energy.sum(axis=0)
        pool = float(max(0.8, POOL_FRAC * sigma))
        pooled = gaussian_filter(summed, sigma=pool, mode=border_mode)
        centre = gaussian_filter(pooled, sigma=max(0.6, CENTRE_FRAC * sigma), mode=border_mode)
        surround = gaussian_filter(pooled, sigma=max(1.2, SURROUND_FRAC * sigma), mode=border_mode)
        _med = float(np.median(surround))
        if _normaliser() == "global":
            web_den = np.full_like(surround, max(_med, _WEBER_EPS))
        elif _normaliser() == "none":
            web_den = np.ones_like(surround)
        elif _normaliser() == "local_none":
            # the pre-fix control: no floor at all
            web_den = np.maximum(surround, _WEBER_EPS)
        else:
            web_den = np.maximum(surround, max(_WEBER_EPS, DENOM_FLOOR_FRAC * _med))
        act_lum = np.abs(centre - surround) / web_den

        # colour: the same centre-surround on each opponent plane, normalised by
        # its own local magnitude (a ratio, so illumination drops out).
        #
        # [M37/B7b] THE SIGN IS THE MEASUREMENT.  The numerator used to be the DoG of
        # |channel|, which is blind to an isoluminant SIGN FLIP of equal magnitude: measured
        # on a 128x128 frame whose two halves have identical luminance (0.3897 / 0.3888) and
        # rg = +0.300 / -0.303, |rg| is 0.300 on both sides, so the difference is ~0 and the
        # frame minted **16 nodes** against **494** for a luminance edge of the same strength.
        # The numerator is now the DoG of the SIGNED channel (a sign flip gives a difference
        # of 0.6, an edge of the same sign a difference of its own step), while the
        # DENOMINATOR still measures the local amount of colour present (|channel|), so a
        # colourless area cannot be amplified by the ratio.
        act_col = np.zeros_like(act_lum)
        for key in ("rg", "by"):
            signed = np.asarray(planes[key], dtype=np.float32)
            psigned = gaussian_filter(signed, sigma=pool, mode=border_mode)
            centre_s = gaussian_filter(psigned, sigma=max(0.6, CENTRE_FRAC * sigma), mode=border_mode)
            surround_s = gaussian_filter(psigned, sigma=max(1.2, SURROUND_FRAC * sigma),
                                         mode=border_mode)
            # the DENOMINATOR is the local AMOUNT of colour present (|channel|, pooled and
            # surrounded), so a colourless area cannot be amplified by the ratio -- a signed
            # surround would cancel to ~0 there and the ratio would explode.
            mag = gaussian_filter(np.abs(signed), sigma=pool, mode=border_mode)
            den_mag = gaussian_filter(mag, sigma=max(1.2, SURROUND_FRAC * sigma), mode=border_mode)
            _gc = float(np.median(den_mag))
            if _normaliser() == "global":
                cden = np.full_like(den_mag, max(_gc, _WEBER_EPS))
            elif _normaliser() == "none":
                cden = np.ones_like(den_mag)
            elif _normaliser() == "local_none":
                cden = np.maximum(den_mag, _WEBER_EPS)
            else:
                cden = np.maximum(den_mag, max(_WEBER_EPS, DENOM_FLOOR_FRAC * _gc))
            act_col = np.maximum(act_col, np.abs(centre_s - surround_s) / cden)

        #: [Build F3 / #5] placement activity may combine luminance and
        #: chromatic local difference (an isoluminant edge should still
        #: mint a node), but the two terms stay SEPARATE measurements:
        #: `act_lum` (from the luminance tensor only) is the luminance
        #: node activity, `act_col` is stored on its own map below and
        #: never feeds `theta`/`coh`.
        activity = np.maximum(act_lum, act_col).astype(np.float32)
        mask = _pack(activity, sigma, float(thr), border_mode=border_mode)

        # local colour/luminance read through the same pool, so a node's content
        # is the surface it covers and not a single pixel.
        lum_s = gaussian_filter(lum, sigma=pool, mode=border_mode)
        rg_s = gaussian_filter(np.asarray(planes["rg"], dtype=np.float32), sigma=pool, mode=border_mode)
        by_s = gaussian_filter(np.asarray(planes["by"], dtype=np.float32), sigma=pool, mode=border_mode)
        # the orientation marginal, pooled per channel so a single noisy cell
        # cannot decide the node's orientation
        theta_marg = np.stack([gaussian_filter(energy[it], sigma=pool, mode=border_mode)
                               for it in range(nt)], axis=0)
        #: [M58 / PART 2b] the chromatic marginal, same pooling and same axis order
        theta_marg_c = (np.stack([gaussian_filter(energy_chroma[:, isf][it], sigma=pool,
                                                 mode=border_mode) for it in range(nt)], axis=0)
                        if energy_chroma is not None else None)
        theta_bank = np.asarray(bank.theta, dtype=np.float64)

        ys, xs = np.nonzero(mask)
        for y, x in zip(ys.tolist(), xs.tolist()):
            p = np.maximum(theta_marg[:, y, x].astype(np.float64), 0.0)
            tot = float(p.sum())
            if tot <= 1e-12:
                coh = 0.0
                theta_c = 0.0
            else:
                p = p / tot
                c = float((p * np.cos(2.0 * theta_bank)).sum())
                s = float((p * np.sin(2.0 * theta_bank)).sum())
                coh = float(min(1.0, math.hypot(c, s)))
                theta_c = float(0.5 * math.atan2(s, c)) % math.pi
            #: [M58 / PART 2b, F4] the node's own CHROMATIC orientation and coherence, read
            #: exactly as the luminance ones but from the chromatic tensor at the same cell.
            coh_c, theta_c_c = 0.0, 0.0
            if energy_chroma is not None:
                q_c = np.maximum(theta_marg_c[:, y, x].astype(np.float64), 0.0)
                tot_c = float(q_c.sum())
                if tot_c > 1e-12:
                    q_c = q_c / tot_c
                    cc = float((q_c * np.cos(2.0 * theta_bank)).sum())
                    ss = float((q_c * np.sin(2.0 * theta_bank)).sum())
                    coh_c = float(min(1.0, math.hypot(cc, ss)))
                    theta_c_c = float(0.5 * math.atan2(ss, cc)) % math.pi
            vals = (
                float(theta_c),                                  # theta        (rad, axial)
                float(coh),                                      # coh          (0..1)
                _norm01(float(activity[y, x])),                  # energy       (Weber contrast)
                _norm01(float(lum_s[y, x])),                     # lum          (0..1)
                float(np.clip(rg_s[y, x], -1.0, 1.0)),           # rg           (-1..1)
                float(np.clip(by_s[y, x], -1.0, 1.0)),           # by           (-1..1)
                _norm01(float(np.log2(max(sigma, 1e-3)) / 5.0)),  # sigma        (log2 px over 2^5)
            )
            nodes.append(DenseNode(
                x=float(x), y=float(y), scale_index=isf, sigma_px=float(sigma),
                support_px=float(max(1.5, 1.5 * sigma)),
                activity=float(activity[y, x]),
                slots=_quantise_slots(vals), values=vals,
                #: NO MEASUREMENT is `None`, not a zero: with the chromatic bank off there is no
                #: chromatic orientation to report, and (0.0, 0.0) would claim there is one at
                #: angle zero with no coherence -- an unmeasured slot pretending to be a value.
                chroma=((float(theta_c_c), float(coh_c))
                        if energy_chroma is not None else None)))
        maps[f"activity_{isf}"] = activity
        maps[f"activity_lum_{isf}"] = act_lum.astype(np.float32)
        maps[f"activity_col_{isf}"] = act_col.astype(np.float32)
        maps[f"mask_{isf}"] = mask
        stats["scales"].append({
            "scale_index": isf, "sigma_px": round(float(sigma), 3),
            "n_nodes": int(mask.sum()),
            "activity_mean": round(float(activity.mean()), 6),
            "activity_max": round(float(activity.max()), 6),
            "mask_frac": round(float(mask.mean()), 6),
        })

    nodes.sort(key=lambda n: (int(n.scale_index), float(n.y), float(n.x)))
    stats["n_nodes"] = len(nodes)
    return DenseField(nodes=tuple(nodes), maps=maps, stats=stats)


def _norm_planes_lum(lum: Any) -> np.ndarray:
    """Luminance onto [0, 1]: `planes_from_rgb` already adapts, but a caller's plane
    may be 0..255.  The bank is scale-free, yet the Weber denominator is not: one
    convention keeps `_WEBER_EPS` meaningful."""
    a = np.asarray(lum, dtype=np.float32)
    if float(a.max()) > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0).astype(np.float32)


def bank_sigma(bank: Any, isf: int) -> float:
    """The sigma, in px, of the bank's filters at one scale index."""
    import mechanisms.contracts._text as P
    sf = float(np.asarray(bank.sf, dtype=float)[int(isf)])
    return float(P.GABOR_SIGMA_X_FRAC / max(sf, 1e-9))


def _quantise_slots(values: Sequence[float]) -> Tuple[float, ...]:
    """The bins path: each value through its slot's own quantiser, by NAME."""
    import mechanisms.contracts.registries as R
    spec = R.POPULATION_SLOTS.get(DENSE_CLASS, ())
    if len(spec) != len(values):
        raise ValueError("DENSE_FIELD slot layout disagrees with the emitter "
                         "(%d slots registered, %d measured)" % (len(spec), len(values)))
    return tuple(float(R.quantise(s, float(v))) for s, v in zip(spec, values))


# ---------------------------------------------------------------------------
# MEASUREMENTS (B4, B5) -- in the module, not in a harness, so a test can hold them
# ---------------------------------------------------------------------------
def coverage(field_: DenseField, shape: Tuple[int, int],
             support_of: Optional[Any] = None) -> float:
    """The share of the frame inside SOME node's support.

    A support is a disc of radius `support_px` around the node; the union is
    computed on the pixel grid.  Reported over the whole frame, which is the
    conservative denominator (the object does not fill it).
    """
    h, w = int(shape[0]), int(shape[1])
    cover = np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    for n in field_.nodes:
        r = float(n.support_px if support_of is None else support_of(n))
        cover |= ((yy - n.y) ** 2 + (xx - n.x) ** 2) <= r * r
    return float(cover.mean())


def object_mask(rgb: Any, tol: float = 18.0) -> np.ndarray:
    """A BACKGROUND mask for the coverage measurement -- not a segmenter.

    ETH-80's objects sit on a near-uniform background, so "object" for a COVERAGE
    REPORT is "pixel differs from the frame's border colour by more than `tol`".
    Nothing mints a node from this mask: the field is a threshold on the local
    difference, independent of what an object is.  It exists because B4 asks for
    the share of OBJECT pixels covered, and that question needs a denominator.
    """
    img = np.asarray(rgb, dtype=np.float32)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    border = np.concatenate([img[0, :, :3], img[-1, :, :3],
                             img[:, 0, :3], img[:, -1, :3]], axis=0)
    bg = np.median(border, axis=0)
    d = np.abs(img[..., :3] - bg[None, None, :]).max(axis=-1)
    m = d > float(tol)
    if m.mean() < 0.02:                      # a frame whose border is not background
        m = d > float(np.percentile(d, 75.0))
    return m


def object_coverage(field_: DenseField, rgb: Any) -> float:
    """The share of OBJECT pixels inside some node's support (B4)."""
    img = np.asarray(rgb)
    h, w = int(img.shape[0]), int(img.shape[1])
    mask = object_mask(img)
    if not mask.any():
        return float("nan")
    cover = np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    for n in field_.nodes:
        cover |= ((yy - n.y) ** 2 + (xx - n.x) ** 2) <= float(n.support_px) ** 2
    return float((cover & mask).sum()) / float(mask.sum())


def content_variation(rgb: Any) -> float:
    """A measure of the IMAGE's own content variation, for B4's correlation.

    The mean absolute Laplacian of the luminance, in [0, 1]: a uniform frame is 0,
    a textured one is large.  Computed from the pixels, independent of the field,
    so it is a genuine external regressor rather than a restatement of the node
    count.
    """
    from scipy.ndimage import laplace
    lum = _norm_planes_lum(_planes(rgb)["lum"])
    return float(np.abs(laplace(lum, mode="reflect")).mean())


def content_matrix(field_: DenseField) -> np.ndarray:
    """The nodes' measured (pre-quantisation) content, one row per node."""
    if not field_.nodes:
        return np.zeros((0, 0), dtype=float)
    return np.asarray([n.values for n in field_.nodes], dtype=float)


def _axial_features(M: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """The measured content of the matched rows, with the axial angle as its two components.

    [M40 / item 6] THE COHERENCE COLUMN IS KEPT.  The node's content is, in slot order,
    `(theta, coh, energy, lum, rg, by, sigma)`; the function replaced theta with its two axial
    components and then took `X[:, 2:]`, which silently DROPPED `coh` -- the one column that says
    how well-defined the orientation is, i.e. exactly the column an axial comparison depends on.
    The content vector is now `(cos 2theta, sin 2theta, coh, energy, lum, rg, by, sigma)`.
    """
    X = np.asarray(M[idx], dtype=float).copy()
    th = X[:, 0]
    return np.concatenate([np.stack([np.cos(2.0 * th), np.sin(2.0 * th)], axis=1),
                           X[:, 1:]], axis=1)


def stability(fa: DenseField, fb: DenseField,
              radius_px: float = 6.0) -> Dict[str, float]:
    """B5: how stable is a dense node's CONTENT across two views, position aside?

    For every node of `fa`, the nearest node of `fb` is found within `radius_px`
    (a POSITIONAL match; no identity is claimed).  Content stability is the
    Pearson correlation, over the matched pairs, of the two views' standardised
    content vectors -- each column z-scored over the pairs so no slot dominates,
    the axial angle carried as cos/sin(2*theta).  Positional stability is the mean
    match distance in px.  Position instability with content stability is the
    EXPECTED result: a dense node is carried by its place, not by its coordinates.
    """
    if not fa.nodes or not fb.nodes:
        return {"n_pairs": 0, "content_r": float("nan"), "mean_dist_px": float("nan")}
    A = content_matrix(fa)
    B = content_matrix(fb)
    posB = np.asarray([(n.x, n.y) for n in fb.nodes], dtype=float)
    pairs: List[Tuple[int, int, float]] = []
    for i, n in enumerate(fa.nodes):
        d = np.hypot(posB[:, 0] - n.x, posB[:, 1] - n.y)
        j = int(np.argmin(d))
        if float(d[j]) <= float(radius_px):
            pairs.append((i, j, float(d[j])))
    if len(pairs) < 3:
        return {"n_pairs": len(pairs), "content_r": float("nan"),
                "mean_dist_px": float(np.mean([p[2] for p in pairs]) if pairs else float("nan"))}
    ia = np.asarray([p[0] for p in pairs], dtype=int)
    ib = np.asarray([p[1] for p in pairs], dtype=int)
    Xa = _axial_features(A, ia)
    Xb = _axial_features(B, ib)
    mu_a, sd_a = Xa.mean(axis=0), Xa.std(axis=0)
    mu_b, sd_b = Xb.mean(axis=0), Xb.std(axis=0)
    sd_a = np.where(sd_a < 1e-9, 1.0, sd_a)
    sd_b = np.where(sd_b < 1e-9, 1.0, sd_b)
    Za = ((Xa - mu_a) / sd_a).ravel()
    Zb = ((Xb - mu_b) / sd_b).ravel()
    r = float(np.corrcoef(Za, Zb)[0, 1]) if Za.std() > 1e-12 and Zb.std() > 1e-12 else float("nan")
    return {"n_pairs": len(pairs), "content_r": r,
            "mean_dist_px": float(np.mean([p[2] for p in pairs]))}


def selftest_contrast() -> Dict[str, Any]:
    """B4's own fixture: a uniform patch must produce (almost) nothing, texture must.

    Returns the node counts on four synthetic 128x128 frames so a test can assert
    the field is content-driven rather than a lattice.
    """
    rng = np.random.default_rng(20261118)
    h = w = 128
    yy, xx = np.mgrid[0:h, 0:w]
    out: Dict[str, Any] = {}
    uniform = np.full((h, w, 3), 128.0, dtype=np.float32)
    gradient = np.clip(60.0 + 120.0 * (xx / float(w)), 0, 255)[..., None] * np.ones(3)
    noise = np.clip(128.0 + rng.normal(0, 40, (h, w, 3)), 0, 255)
    grating = (128.0 + 60.0 * np.sin(2 * np.pi * xx / 6.0))[..., None] * np.ones(3)
    for name, im in (("uniform", uniform), ("gradient", gradient),
                     ("noise", noise), ("grating", grating)):
        f = dense_field(im.astype(np.uint8))
        out[name] = {"n_nodes": len(f.nodes), "coverage": round(coverage(f, (h, w)), 4)}
    return out


if __name__ == "__main__":  # pragma: no cover - a manual probe
    import json
    import sys
    from PIL import Image
    p = sys.argv[1] if len(sys.argv) > 1 else "data/ETH-80-master/1/1/apple1-035-045.png"
    rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    f = dense_field(rgb)
    print(json.dumps({"nodes": len(f.nodes), "stats": f.stats,
                      "coverage": coverage(f, rgb.shape[:2])}, indent=1))

```

### `mechanisms/fixed_features/noise_floor.py:1-47`

```python
"""perception/noise_floor.py -- the ONE robust noise-floor statistic.

[U30 R-D3] Every energy gate in the front end must answer the question
"is this reading distinguishable from this channel's own background, this
frame?" with the SAME statistic, measured on this frame, instead of a
global constant.

    med   = median(x)              (the channel's own central level)
    MAD   = median(|x - med|)      (raw median absolute deviation)
    floor = med + k * MAD          (a reading is evidence only above this)

`k` is recorded by the caller in parameters (k=3 for the endstop
energy gate; k_emit for the per-channel emission gates) — it is never a
free constant inside a gate.

`mad` is the RAW median absolute deviation, deliberately not the
1.4826*sigma-consistent normalisation: the statistic is a floor for
gating, not an estimator of sigma, and multiplying by a constant that
assumes Gaussianity would pretend the frame's noise is Gaussian when it
is measured, not assumed.

The function is total: empty / all-NaN / degenerate inputs return
(0.0, 0.0, 0.0) so a caller that has not inspected the return can still
clamp harmlessly — but callers SHOULD short-circuit on empty input.
Non-finite values are excluded from the statistics; if any finite value
remains, it is used.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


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

### `mechanisms/fixed_features/observation.py:1-205`

```python
"""Observation geometry, V1 suppression, and bound graph readout."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

import mechanisms.contracts._text as P
from mechanisms.contracts.graph_types import Subgraph, anchor_positions_for, edge_params_for
from mechanisms.contracts.hashing import _detection_sort_key, hash_64
from mechanisms.contracts.place_key import sig_hash_of
from mechanisms.contracts.spatial import _pos_dist
from mechanisms.contracts.types import Detection, EdgeType, TypedSignature, serialize_detection


# =============================================================================
# [PHASE B] B.4 SURROUND SUPPRESSION
# =============================================================================




def _anchor_pos(
    anchor: Any,
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
) -> Optional[Tuple[float, ...]]:
    if not anchor_positions:
        return None
    return anchor_positions.get(anchor)




def surround_suppress(
    dets: FrozenSet[Detection],
    anchor_positions: Dict[Any, Tuple[float, ...]],
    extraction_scale: float,
) -> FrozenSet[Detection]:
    """B.4 non-max suppression of near-duplicate V1 detections.

    Within one lens type, a detection is dropped when a strictly higher
    scoring detection sits within KAPPA_SURROUND_SUPPRESS * extraction_scale
    and is at least as similar (THETA_SURROUND_SUPPRESS).

    [PHASE B] Step 4. The neighbourhood radius is a multiple of the
    extraction quantum, NOT an absolute length: the draft's absolute 1.5
    was in grid-cell units while anchor_positions is in pixels/meters, so
    on the Phase-A grid (min anchor separation 32px) it suppressed nothing
    at all. A non-positive extraction_scale means the observation exposes
    no region radii, so there is no metric neighbourhood to work in and
    the set passes through untouched.
    """
    if not anchor_positions:
        return dets
    if extraction_scale <= 0.0:
        return dets
    sample_pos = next(iter(anchor_positions.values()), None)
    if sample_pos is None:
        return dets
    dims = min(3, len(sample_pos))
    if any(len(p) < dims for p in anchor_positions.values()):
        return dets
    radius = P.KAPPA_SURROUND_SUPPRESS * extraction_scale
    by_k: Dict[str, List[Detection]] = defaultdict(list)
    for d in sorted(dets, key=_detection_sort_key):
        by_k[d.k].append(d)
    kept: Set[Detection] = set()
    for k, group in sorted(by_k.items()):
        group_sorted = sorted(
            group, key=lambda d: (-d.z, hash_64(serialize_detection(d)))
        )
        grid: Dict[
            Tuple[int, ...],
            List[Tuple[TypedSignature, Tuple[float, ...]]],
        ] = defaultdict(list)
        cell_size = radius
        for d in group_sorted:
            pos = _anchor_pos(d.alpha, anchor_positions)
            if pos is None:
                kept.add(d)
                continue
            cell = tuple(
                int(math.floor(pos[i] / cell_size)) for i in range(dims)
            )
            suppressed = False
            for off in itertools.product((-1, 0, 1), repeat=dims):
                nc = tuple(cell[i] + off[i] for i in range(dims))
                for (other_sig, other_pos) in grid.get(nc, ()):
                    if _pos_dist(pos, other_pos) < radius:
                        if (
                            d.sigma.similarity(other_sig)
                            >= P.THETA_SURROUND_SUPPRESS
                        ):
                            suppressed = True
                            break
                if suppressed:
                    break
            if not suppressed:
                kept.add(d)
                grid[cell].append((d.sigma, pos))
    return frozenset(kept)


def derive_anchor_positions(observation):
    """Image anchor coordinates, including subpixel Gabor positions."""
    anchor_positions = observation.get_positions()
    # [MISSION 6] THE WRITER FIX.
    #
    # Everything above is the observation's own map: region index ->
    # region CENTROID.  That map is what the binder reads, so every
    # tiling lens bound its node to a centroid no matter what its cell
    # had measured.  Under the dark flag the Gabor place of each region
    # replaces the centroid it was standing in for; regions the front end
    # can place keep their entry exactly, so flag-off is bit-identical.
    if bool(getattr(P, "FE_SUBPIXEL_GABOR_ANCHOR", False)):
        try:
            from mechanisms.fixed_features.base import gabor_place_positions
            anchor_positions.update(
                gabor_place_positions(observation, anchor_positions))
        except Exception:
            pass
    return anchor_positions

def derive_extraction_scale(observation) -> float:
    """Extraction quantum (median region radius), 0.0 if unavailable."""
    extraction_scale = 0.0
    _es_getter = getattr(observation, "get_extraction_scale", None)
    if callable(_es_getter):
        try:
            extraction_scale = float(_es_getter() or 0.0)
        except (TypeError, ValueError):
            extraction_scale = 0.0
    return extraction_scale

def make_signature_provider(
    concept_graph: Any,
) -> Callable[[int], Optional[Tuple[str, Any]]]:
    """Return a callable `(nid) -> Optional[(lens_type, TypedSignature)]`.

    Reads from the D1 pattern-node signature store. Returns None for
    unknown or signature-less nodes.

    The returned tuple's second element is the raw TypedSignature object
    from the graph's store — it is not copied. Callers must not mutate it;
    TypedSignature is a frozen dataclass, so mutability is already
    prevented by construction.
    """

    def _provider(nid: int) -> Optional[Tuple[str, Any]]:
        key = concept_graph.get_pattern_node_signature(nid)
        if key is None:
            return None
        sig = concept_graph.get_pattern_node_full_signature(nid)
        if sig is None:
            return None
        return (key[0], sig)

    return _provider


def observed_subgraph(cg: Any, detections: Set[Detection]) -> Subgraph:
    """Read the induced graph of the detections bound on this presentation."""
    nodes: Set[int] = set()
    lookup = getattr(cg, "get_pattern_node_id", None)
    for d in detections:
        if callable(lookup):
            nid = lookup(d.k, sig_hash_of(d))
        else:
            # Consolidated fallback: ConceptGraph's key→id index.
            # Flagged for concept_graph.py to expose the public
            # accessor (module-boundary rule §1.10.3).
            nid = cg._pattern_node_id_by_key.get(  # noqa: SLF001
                (d.k, sig_hash_of(d))
            )
        if nid is not None:
            nodes.add(nid)

    edges: Set[Tuple[int, int, EdgeType]] = set()
    for nid in nodes:
        for edge in cg.get_outgoing_edges(nid):
            if edge.child in nodes:
                edges.add((edge.parent, edge.child, edge.edge_type))
        for edge in cg.get_incoming_edges(nid):
            if edge.parent in nodes:
                edges.add((edge.parent, edge.child, edge.edge_type))

    return Subgraph(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        # Preserve current writer signal for downstream family selection,
        # including newly observed edges whose EMA has not yet committed.
        weights={e: max(float(cg.edges[e].weight),
                        float(cg.edges[e].pending_signal))
                 for e in edges if e in cg.edges},
        # [Pass 24] Populate edge_params from the concept graph's edge
        # store. Without this, _mcs_accumulate's graded edge matching
        # never fires: qp/cp are both None and param_sim falls through
        # to the ungraded default for every edge, so the graded path is
        # silently inert rather than raising.
        edge_params=edge_params_for(cg, edges),
        anchor_of_node=anchor_positions_for(
            nodes, cg.pattern_node_position
        ),
    )

```
