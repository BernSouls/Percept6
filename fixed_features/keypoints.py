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

import contracts._text as P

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
        from contours_ownership.contour_field import front_end_scale
        s = float(front_end_scale(int(h), int(w)))
        import math as _math
        return s if (_math.isfinite(s) and s > 0.0) else 1.0
    except (ImportError, AttributeError, TypeError, ValueError):  # pragma: no cover - defensive  # [C2/FF-21]
        return 1.0

#: [M38 / F6] THE FRAME-ALIGNED VARIANCES SHIP.  The M36 fix (`across, along = vx, vy`) was
#: written behind `KP_ANISOTROPY_RATIO`, which M40 declared with its DEFAULT OFF, so the shipped
#: path ran the CONSTANT branch: `along = min(1, across + 4)` with `across <= 1` is 1.0 for every
#: edge keypoint (0 of 2,218 below 1, measured in M36).  The flag's default is now ON, and the
#: pair it emits is un-saturated and rotated into the keypoint's own frame (`_var_of`).
def _kp_ratio() -> bool:
    # [A3] live read (see v2._lens_anchor_res).
    return bool(getattr(P, "KP_ANISOTROPY_RATIO", True))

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
def _kp_noise_k() -> float:
    # [A3] live read (see v2._lens_anchor_res).
    return float(getattr(P, "KP_NOISE_FLOOR_K", 6.0))

#: [M38 / F6] HOW FAR ABOVE THAT SD THE NOISE ALONE REACHES -- measured, per response type, because
#: the three maps are not the same statistic.  On a 160x160 frame of pure noise, over the four
#: scales and three seeds, the frame MAXIMUM sits at `3.28 / 0.85 / 1.14` times the standard
#: deviation the formula predicts for the Harris / blob / edge map; the floor is set at
#: `KP_NOISE_FLOOR_K` times that measured ratio, rounded up, so that a blank frame emits nothing
#: with margin rather than by a hair.  These are not tuning knobs: on a real image the percentile
#: is far above every one of them (measured on 8 ETH-80 views: identical counts at K = 0, 6, 20),
#: so the factor only ever decides what a *flat* frame emits.
#: [B4/FF-4] RE-MEASURED under the corrected operators (actual-gradient
#: impulse terms at the worst -- border -- position, composite LoG,
#: Immerkaer 1.4826 sd): worst full-frame max/predicted over the F6
#: explicit regime (160^2) AND the fe-scaled regimes (128^2, 64^2),
#: 3 seeds each, is corner 7.36 / blob 5.04 / edge 4.39.  Floor factors
#: (K=6 x tail) are 24 / 9.6 / 9.0 -- margins 3.3x / 1.9x / 2.1x over
#: the worst observed.  Only the edge tail moved (1.0 -> 1.5, restoring
#: the >=2x margin its 1.0 had lost when the border units shrank the
#: predicted scale); corner/blob tails are unchanged.
#: [R4] that frame-wide worst-position floor now floors ONLY the 1px
#: border ring; the interior floors at the centre impulse term with
#: separately calibrated tails (_KP_NOISE_TAIL_INTERIOR, _floor_map)
#: -- measured border gain is confined to d=0 (d=1 energy 0.64x
#: centre), so interior features are no longer suppressed by it.
_KP_NOISE_TAIL = {"corner": 4.0, "blob": 1.6, "edge": 1.5}
#: [R4] INTERIOR tails for the centre-unit floor (see _floor_map):
#: calibrated on interior (d>=1) noise maxima / centre-predicted over
#: RGB128 + gray160 x3 seeds: corner <= 99.5x (K*tail = 180 -> 1.8x
#: margin; the quadratic Harris tail is shape/sigma dependent),
#: blob <= 6.4x (factor 12 -> 1.9x), edge <= 9.1x (factor 18 -> 2.0x).
#: The 1px border ring keeps the B4 worst-unit tails above unchanged.
_KP_NOISE_TAIL_INTERIOR = {"corner": 30.0, "blob": 2.0, "edge": 3.0}


def _noise_sd(g: np.ndarray) -> float:
    """Immerkaer's noise estimate: `median(|laplacian|) * 1.4826 / 6`.

    The 3x3 Laplacian `[[1,-2,1],[-2,4,-2],[1,-2,1]]` has `sqrt(sum(k^2))` = 6, and the
    MAD-to-sigma factor for a zero-centred Gaussian MEDIAN is `1/0.6745 = 1.4826`
    (the 0.75-quantile of |N(0,1)|).  [B4/FF-4] was `sqrt(pi/2)` = 1.2533 -- the
    MEAN-absolute-deviation factor applied to a median, which understates sigma by
    1.2533/1.4826 = 0.845x.  Structure raises the median only where the structure
    covers the whole frame, so an edge or a textured object does not inflate it.
    """
    from scipy.ndimage import convolve
    if g.size < 9:
        return 0.0
    k = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])
    r = convolve(g.astype(np.float64), k, mode="nearest")
    return float(np.median(np.abs(r)) * 1.4826 / 6.0)


#: [M39B / item 6d] THE IMPULSE TERMS ARE A PROPERTY OF THE FILTER, NOT OF THE IMAGE.  They used
#: to be recomputed for every detection call -- three kinds x four scales, twelve impulse
#: convolutions on an n x n canvas at the image's own size, per image, for numbers that depend only
#: on (kind, shape, sigma).  Cached here by exactly that key, bounded; the arithmetic that turns
#: them into a floor is UNCHANGED, so the answer is bit-identical by construction.
_IMPULSE_TERMS: Dict[Tuple[str, Tuple[int, int], float], float] = {}
_IMPULSE_CAP = 512


def _impulse_pair(kind: str, shape: Tuple[int, int], sigma: float) -> Tuple[float, float]:
    """`v` (edge) / `sum(k^2)` (blob) / `v^2 (1-4 kappa^2)` (corner) -- the noise-free part.

    Returned for a NOISE_SD of 1; `_noise_response` applies the image's own power, exactly as the
    one-expression version did, so every float is the float it was before.
    """
    from scipy.ndimage import gaussian_filter, laplace
    key = (str(kind), (int(shape[0]), int(shape[1])), round(float(sigma), 12))
    got = _IMPULSE_TERMS.get(key)
    if got is not None:
        return got
    h, w = shape
    n = max(9, int(h), int(w))
    imp = np.zeros((n, n))
    # [B4/FF-4] impulse terms from the ACTUAL operators, at the WORST
    # position (centre / edge-mid / corner): the border gain of
    # np.gradient's one-sided edge differences and the nearest-
    # extension blur shelf is far above the interior's (measured
    # corner-position gradient energy 228x centre at sigma=4; blob
    # energy 530x), and a centre-only impulse is blind to it -- every
    # blank-frame keypoint the old floor leaked sat on the border
    # (x=0 corners).  A frame-wide floor must cover the operator's
    # worst position, so the term is the max over positions (the
    # position energies are themselves the exact white-noise variance
    # multipliers at those pixels for the linear kinds, and a
    # conservative proxy for the quadratic corner scale).
    _vals = []
    for (_py, _px) in ((n // 2, n // 2), (0, n // 2), (0, 0)):
        imp[:] = 0.0
        imp[_py, _px] = 1.0
        if kind == "blob":
            # [B4/FF-4] the SAME composite the detector applies:
            # laplace(gaussian_filter(..., mode="nearest")) -- NOT
            # gaussian_laplace, whose derivative-kernel
            # discretisation has a different norm.
            k = -float(sigma) ** 2 * laplace(
                gaussian_filter(imp, float(sigma), mode="nearest"))
            _v = float(np.sum(k * k))
        else:
            bl = gaussian_filter(imp, float(sigma), mode="nearest")
            _igy, _igx = np.gradient(bl)
            _v = (float(np.sum(_igx * _igx))
                  + float(np.sum(_igy * _igy))) / 2.0
        _vals.append(_v)
    val = max(_vals)
    if len(_IMPULSE_TERMS) > _IMPULSE_CAP:                    # pragma: no cover - bounded
        _IMPULSE_TERMS.clear()
    #: [R4] cache (centre, worst): centre floors the interior, worst
    #: floors the 1px border ring (see _floor_map).
    _IMPULSE_TERMS[key] = (_vals[0], val)
    return (_vals[0], val)


def _impulse_terms(kind: str, shape: Tuple[int, int], sigma: float) -> float:
    """Worst-position impulse energy (B4 semantics, unchanged)."""
    return _impulse_pair(kind, shape, sigma)[1]


def _impulse_centre(kind: str, shape: Tuple[int, int], sigma: float) -> float:
    """Centre-position impulse energy (the interior operator norm)."""
    return _impulse_pair(kind, shape, sigma)[0]


def _floor_map(kind: str, shape: Tuple[int, int], sigma: float,
               kappa: float, noise_sd: float) -> np.ndarray:
    """[R4] Border-aware absolute noise floor map.

    Interior pixels (distance >= 1px from the border) floor at the
    CENTRE impulse term with the interior tails; the outermost pixel
    ring floors at the WORST-position term with the B4 tails.  The
    border gain of np.gradient's one-sided differences and the
    nearest-extension blur shelf is confined to that ring (measured
    impulse energy at d=1 is 0.64x centre), so the worst-position
    term -- correct for the ring -- no longer suppresses interior
    features frame-wide (measured: interior blobs on cat1/cat3 up
    ~25% vs the frame-wide worst floor; corners/edges unchanged)."""
    cen = _noise_response(kind, shape, sigma, kappa, noise_sd,
                          unit=_impulse_centre(kind, shape, sigma))
    wst = _noise_response(kind, shape, sigma, kappa, noise_sd)
    k = _kp_noise_k()
    m = np.full((int(shape[0]), int(shape[1])),
                k * _KP_NOISE_TAIL_INTERIOR[kind] * cen)
    if m.size:
        ring = k * _KP_NOISE_TAIL[kind] * wst
        m[0, :] = ring; m[-1, :] = ring; m[:, 0] = ring; m[:, -1] = ring
    return m


def _noise_response(kind: str, shape: Tuple[int, int], sigma: float,
                    kappa: float, noise_sd: float,
                    unit: float = None) -> float:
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
    if unit is None:
        unit = _impulse_terms(kind, shape, sigma)
    unit = float(unit)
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
    return med + _kp_noise_k() * 1.4826 * mad


def _threshold(resp: np.ndarray, quantile: float, floor: float = 0.0) -> float:
    """The detection threshold: the percentile of the response, floored by the noise level.

    [M38 / F6] `floor` is the ABSOLUTE noise-equivalent response (see `_kernel_norm`); `_noise_floor`
    alone cannot separate a blank-with-noise image from a structured one, because its scale
    collapses when most pixels are identical.
    """
    finite = resp[np.isfinite(resp)]
    if finite.size == 0:
        return float("inf")
    pct = float(np.percentile(finite, quantile))
    if _kp_noise_k() < 0:
        return max(pct, _noise_floor(resp))
    #: [R4] floor may be a per-pixel map (border-aware floor, _floor_map)
    if np.ndim(floor):
        return np.maximum(pct, np.asarray(floor, float))
    return max(pct, float(floor))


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
    from fixed_features.filters import linear_grey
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

    # [B5/FF-12] per-kind resp normalization BEFORE thinning: raw
    # resp units differ by orders of magnitude across kinds (Harris
    # ~1e-2, LoG ~1e0, gradient ~1e-1), so a raw cross-kind sort let
    # every blob outrank every corner in a clash for no reason but
    # units.  Each kind is divided by its own max |resp| (the same
    # convention as the detection z in step_keypoints); within-kind
    # order is unchanged, cross-kind clashes compare rel. strength.
    _kmax: Dict[str, float] = {}
    for _q in points:
        _kmax[_q.kind] = max(_kmax.get(_q.kind, 0.0), abs(float(_q.resp)))
    def _nms_key(q: Keypoint):
        _m = _kmax.get(q.kind, 0.0)
        _r = (float(q.resp) / _m) if _m > 0.0 else 0.0
        return (-_r, q.kind, q.x, q.y, q.scale)
    keep: List[Tuple[Keypoint, float]] = []
    for p in sorted(points, key=_nms_key):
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
    from scipy.ndimage import laplace
    g = _gray(image)
    if g.ndim != 2 or min(g.shape) < 5:
        return []
    out: List[Keypoint] = []
    #: [M38 / F6] the image's own noise level, estimated ONCE from the unblurred grey: every floor
    #: below is this, pushed through the filter that produces the response.
    if _kp_noise_k() > 0.0:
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
                             _floor_map("corner", g.shape, sigma, harris_k,
                                        _s_noise))
            if np.ndim(thr):
                if not np.all(np.isfinite(thr)) or float(np.max(thr)) <= 0.0:
                    thr = float(np.max(finite)) * 0.5
            elif not np.isfinite(thr) or thr <= 0.0:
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
        # [B4/FF-4] laplace(gaussian_filter(..., mode="nearest")) --
        # gs IS that blur (see _blur), so the composite reuses it;
        # the noise-floor impulse term measures this same operator.
        log = -float(sigma) ** 2 * laplace(gs)
        alog = np.abs(log)
        finite = alog[np.isfinite(alog)]
        if finite.size:
            thr = _threshold(alog, blob_quantile,
                             _floor_map("blob", g.shape, sigma, harris_k,
                                        _s_noise))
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
                             _floor_map("edge", g.shape, sigma, harris_k,
                                        _s_noise))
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
                if _kp_ratio():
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
    from contracts.types import TypedSignature
    import contracts.keypoint_classes as _KPC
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
    from contracts.types import Detection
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
