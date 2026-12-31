### `fixed_features/keypoints.py:1-835`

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

```

### `fixed_features/local_difference.py:1-723`

```python
"""[MISSION 36 / PART B] THE DENSE LOCAL-DIFFERENCE FIELD.

WHAT THIS IS.  A node wherever the LOCAL CONTENT DIFFERS from its neighbourhood,
at several scales, at every location the difference clears a threshold -- not on a
lattice, and with no segmenter anywhere.  A uniform region produces nothing; a
shading gradient, a colour edge, a texture boundary and a contour all produce
nodes.

THE OPERATION, and why each part of it is the right one:

  * CENTRE-SURROUND.  The difference is measured as a difference of Gaussians of
    the local energy, exactly the retinal operation (`fixed_features.filters.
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
#: [H5a] calibrated 1e-3 -> 0.02 (both implementations, parity-tested in
#: tests/test_h5a_actlum_parity.py): pooled-energy surround medians measure
#: 0.027 (white t15) vs 0.8-1.2 (cats), so the 1e-3 floor never bound on
#: real frames -- the effective floor was DENOM_FLOOR_FRAC*med (0.013 on
#: white).  At 0.02: synthetic +-2LSB-class steps are suppressed
#: (activity p95 0.157 < 0.25 thr) while +-4LSB steps still fire
#: (p95 0.311 @128, 0.499 @48); white t15 consensus luminance_only drops
#: 2560 -> 1695 (single-frame recompute) with cat frames bit-identical
#: (medians >> floor).  0.04 was measured and rejected (kills the
#: 4LSB@128 step, p95 0.156).
_WEBER_EPS: float = 0.02
#: [B7] Floor on the CHROMA denominator: opponent planes carry larger
#: quantization noise than the luminance tensor, so the shared 1e-3
#: Weber floor amplified flat-area chroma noise into fake colour
#: activity; the chroma ratio floors at 0.015 instead.
#: [G4/CF-5] act_col now runs on NORMALIZED chromaticity planes
#: (signed/local-lum, shading-invariant -- see the act_col loop and
#: the replica in consensus._activity_col_both; fix both or
#: neither), so the floor is in normalized units: 0.05 ~= the old
#: 0.015 raw at lum~0.3.  The value rides dense_settings_key.
_CHROMA_DENOM_EPS: float = 0.05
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
        from contracts.registries import POPULATION_SLOTS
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
    from contours_ownership.chain_flanks import planes_from_rgb
    pl = planes_from_rgb(np.asarray(rgb), linear_chroma=linear_chroma)
    if pl is not None and all(k in pl for k in ("lum", "rg", "by")):
        return {k: np.asarray(pl[k], dtype=np.float32) for k in ("lum", "rg", "by")}
    from fixed_features.filters import luminance_adapt, opponent_channels
    opp = opponent_channels(np.asarray(rgb), linear_chroma=linear_chroma)
    # [B7] the fallback (the 2-D grey path: planes_from_rgb requires 3
    # bands) applies the SAME luminance adaptation as the main path --
    # raw linear grey here made the dense field's luminance a different
    # plane from the chains' on grey frames.
    return {"lum": np.asarray(luminance_adapt(opp[:, :, 0]), dtype=np.float32),
            "rg": np.asarray(opp[:, :, 1], dtype=np.float32),
            "by": np.asarray(opp[:, :, 2], dtype=np.float32)}


from contours_ownership.contour_structure import _front_end_scale  # [C2/FF-23] single definition (delegates to contour_field.front_end_scale; was a verbatim twin)


def _normaliser() -> str:
    """The normaliser in force: the parameter if declared, else the module default."""
    try:
        import contracts._text as P
        v = str(getattr(P, "DENSE_NORMALISER", "") or DENSE_NORMALISER)
    except (ImportError, AttributeError, TypeError, ValueError):  # pragma: no cover  # [C2/FF-21]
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
    import contracts._text as P

    return (_normaliser(), bool(P.CHROMATIC_ORIENTED_BANK), P.GREY_FORM,
            P.LUM_ADAPT_FRAC, P.LUM_ADAPT_L0, P.LUM_ADAPT_A,
            P.GABOR_N_THETA, P.GABOR_SF_MIN, P.GABOR_SF_MAX, P.GABOR_N_SF,
            P.GABOR_SIGMA_X_FRAC, P.GABOR_ASPECT, P.GABOR_KERNEL_SIZE_FROM_MAX_SIGMA,
            P.GABOR_KERNEL_MAX, P.FFT_KERNEL_THRESHOLD,
            # [B7] scale/floor tag: the unified front-end scale's
            # reference diagonal and the chroma denominator floor --
            # changing either changes every dense field, so the cache
            # key must name them.
            float(getattr(P, "FRONT_END_REF_DIAGONAL_PX", 362.0386719678744)),
            float(_CHROMA_DENOM_EPS),
            # [D4/FF-17] sigma slot scale-normalised + achromatic
            # frames carry chroma=None: dense fields built before this
            # differ, so the cache key must name the change.
            "ff17-sigma-norm+grey-chroma-none",
            # [G4/CF-5] act_col on normalized chromaticity
            # (signed/local-lum) in dense_field AND its consensus
            # replica: shading seams stop firing colour activity.
            # [H1] the divisor is RAW LINEAR luminance (linear_grey)
            # in both implementations -- the previous tag divided by
            # the ADAPTED lum plane, which broke shading invariance
            # (measured far ratio 0.22 vs 0.91) and replica parity.
            # [H5a] the luminance Weber denominator floor is now
            # _WEBER_EPS=0.02 (was 1e-3): value rides the key.
            "cf5-norm-chroma-linear-lum-weber0.02",
            float(_WEBER_EPS))


def dense_field(rgb: Any, *, scales: Sequence[int] = DENSE_SCALES,
                tau: Optional[float] = None, border_mode: str = "reflect",
                linear_chroma: bool = True) -> DenseField:
    """The dense local-difference field of one image.

    Returns the nodes (canonically ordered by scale, then y, then x) and the maps
    they were read from.  Pure function of the pixels and the parameters.
    """
    from scipy.ndimage import gaussian_filter
    from fixed_features.filters import GaborBank, compute_responses, linear_grey

    img = np.asarray(rgb)
    if img.ndim == 3:
        h, w = int(img.shape[0]), int(img.shape[1])
    else:  # pragma: no cover - a single-channel frame still has a field
        h, w = int(img.shape[0]), int(img.shape[1])
    if border_mode not in ("nearest", "reflect"):
        raise ValueError(f"unsupported dense field border mode: {border_mode!r}")
    planes = _planes(img, linear_chroma=linear_chroma)
    lum = _norm_planes_lum(planes["lum"])
    #: [H1] RAW linear luminance for the act_col divisor ONLY (the
    #: adapted `lum` above still feeds the Gabor/luminance path):
    #: signed/lum is shading-invariant iff lum is the raw linear
    #: plane (identical to opponent_channels[:,:,0] -- verified
    #: exact across dtypes in tests/test_h1_actcol_parity.py).  The
    #: adapted plane R = L/(L+L0+A*Lbar) compresses the shadow side
    #: less than linear, breaking invariance (far ratio 0.22).
    _lum_lin = linear_grey(img)
    scale_fe = _front_end_scale(h, w)
    bank = GaborBank.build_default(scale_fe)
    resp = compute_responses(bank, lum)
    energy_all = np.asarray(resp["complex"], dtype=np.float32)     # (nt, nsf, H, W)
    import contracts._text as _P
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
        # [D4/FF-17] An achromatic 3-channel frame (R==G==B) has exactly
        # zero opponent planes, hence an exactly-zero chromatic tensor:
        # every node's chroma would read (0.0, 0.0) -- an unmeasured
        # slot pretending to be a value (the same class as the bank-off
        # None).  A uniform tint is likewise orientation-free (Gabor
        # responses vanish).  Gate on the tensor itself: no chromatic
        # oriented energy anywhere -> no chroma measurement.  Node
        # placement (act_col) reads the planes directly, unaffected.
        if float(np.max(energy_chroma)) <= 0.0:
            energy_chroma = None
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
        #: [G4/CF-5] normalized chromaticity planes (signed/local
        #: luminance): raw signed DoG fires on pure multiplicative
        #: shading (measured g_col 0.29-0.34 at s=0.15-0.2 shadow
        #: seams in the consensus replica).  Divisor = per-pixel lum
        #: floored at 0.02 (unsmoothed: smoothing smears the quotient
        #: transition and dilutes the seam DoG -- see replica).
        #: Replica: consensus._activity_col_both.
        _lum_s = _lum_lin
        _den_lum = np.maximum(_lum_s, 0.02)
        for key in ("rg", "by"):
            signed = (np.asarray(planes[key], dtype=np.float32)
                      / _den_lum.astype(np.float32))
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
            # [B7] chroma denominators floor at _CHROMA_DENOM_EPS (0.05),
            # not the shared luminance _WEBER_EPS -- see the constant.
            if _normaliser() == "global":
                cden = np.full_like(den_mag, max(_gc, _CHROMA_DENOM_EPS))
            elif _normaliser() == "none":
                cden = np.ones_like(den_mag)
            elif _normaliser() == "local_none":
                cden = np.maximum(den_mag, _CHROMA_DENOM_EPS)
            else:
                cden = np.maximum(den_mag, max(_CHROMA_DENOM_EPS, DENOM_FLOOR_FRAC * _gc))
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
                # [D4/FF-17] sigma normalised by the front-end scale:
                # the bank is built at scale_fe, so raw sigma_px grows
                # with frame size and this slot drifted by log2(scale_fe)
                # between resolutions of the same scene.
                _norm01(float(np.log2(max(sigma / max(scale_fe, 1e-9), 1e-3)) / 5.0)),  # sigma (log2 ref-scale px over 2^5)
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
    # [A7/FF-22a] empty-safe + NaN-safe scale decision (nanmax);
    # float(a.max()) raised on empty planes and read False on any
    # NaN pixel, leaving 0..255 planes unscaled.
    if a.size:
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            _m = float(np.nanmax(a))
        if _m > 1.5:
            a = a / 255.0
    return np.clip(a, 0.0, 1.0).astype(np.float32)


def bank_sigma(bank: Any, isf: int) -> float:
    """The sigma, in px, of the bank's filters at one scale index."""
    import contracts._text as P
    sf = float(np.asarray(bank.sf, dtype=float)[int(isf)])
    return float(P.GABOR_SIGMA_X_FRAC / max(sf, 1e-9))


def _quantise_slots(values: Sequence[float]) -> Tuple[float, ...]:
    """The bins path: each value through its slot's own quantiser, by NAME."""
    import contracts.registries as R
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

### `fixed_features/noise_floor.py:1-47`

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

### `fixed_features/observation.py:1-232`

```python
"""Observation geometry, V1 suppression, and bound graph readout."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

import contracts._text as P
from contracts.graph_types import Subgraph, anchor_positions_for, edge_params_for
from contracts.hashing import _detection_sort_key, hash_64
from contracts.place_key import sig_hash_of
from contracts.spatial import _pos_dist
from contracts.types import Detection, EdgeType, TypedSignature, serialize_detection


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
    # [A7/FF-22a] NaN scale must not reach int(floor(pos/NaN)).
    try:
        _es = float(extraction_scale)
    except (TypeError, ValueError):
        return dets
    if not (math.isfinite(_es) and _es > 0.0):
        return dets
    extraction_scale = _es
    sample_pos = next(iter(anchor_positions.values()), None)
    if sample_pos is None or len(sample_pos) < 1:
        return dets
    # [B1] suppression is planar: fix the grid at 2 dims.  The old
    # dims-from-first-entry (up to 3) aborted the WHOLE suppression
    # whenever the map mixed 2D and 3D positions (any(len < dims));
    # _pos_dist already handles mixed lengths via min(len, 3).
    dims = min(2, len(sample_pos))
    # [A7/FF-22a] ONE short/malformed anchor no longer aborts
    # suppression for the whole frame: such detections are kept
    # unsuppressed individually (per-det check below).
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
            # [B1] a detection's own recorded place wins over the
            # anchor map: fragments sharing one parent anchor would
            # otherwise all resolve to the anchor's single position
            # (mutual distance 0) and suppress each other.
            _pp = getattr(d, "_place_pos", None)
            if _pp is not None and len(_pp) >= 2:
                pos = tuple(float(v) for v in _pp)
            else:
                pos = _anchor_pos(d.alpha, anchor_positions)
            # [A7] skip THIS det on short/non-finite positions
            # instead of aborting the frame's suppression.
            try:
                _pos_ok = (pos is not None and len(pos) >= dims
                           and all(math.isfinite(float(pos[i]))
                                   for i in range(dims)))
            except (TypeError, ValueError, IndexError):
                _pos_ok = False
            if not _pos_ok:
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
            from fixed_features.base import gabor_place_positions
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
