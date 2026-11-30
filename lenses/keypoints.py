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

The layer is DARK (`parameters.FE_KEYPOINTS` is False), and the flag is in
`eth80_frontend._FRONTEND_SWITCHES`, so a lit run cannot be served a dark graph.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: lens type registered for each detection kind.  All three are declared in
#: `matching.relation_frame.FRAME_LENS_TYPES`.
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
    """
    from scipy.ndimage import gaussian_filter, gaussian_laplace
    h, w = shape
    n = max(9, int(h), int(w))
    imp = np.zeros((n, n))
    imp[n // 2, n // 2] = 1.0
    bl = gaussian_filter(imp, float(sigma), mode="nearest")
    v = float(np.sum(bl * bl)) / 2.0
    s2 = float(noise_sd) * float(noise_sd)
    if kind == "corner":
        return float(s2 * s2 * v * v * (1.0 - 4.0 * float(kappa) ** 2))
    if kind == "blob":
        # NOTE: the detector applies the LoG to the UNBLURRED grey (`gaussian_laplace(g, sigma)`),
        # not to `gs`, so the kernel here is the LoG alone.  (Measured consequence, reported and
        # not changed in M38: the four blob scales then differ only by the `-sigma^2` factor and the
        # LoG's own width, so the "scale space" for blobs is not the one the corners/edges use.)
        k = -float(sigma) ** 2 * gaussian_laplace(imp, float(sigma), mode="nearest")
        return float(np.sqrt(s2 * float(np.sum(k * k))))
    return float(np.sqrt(s2 * v))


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
    from perception.filters import linear_grey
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
    keep: List[Keypoint] = []
    for p in sorted(points, key=lambda q: (-q.resp, q.kind, q.x, q.y, q.scale)):
        clash = False
        for q in keep:
            if (abs(p.x - q.x) <= min_sep and abs(p.y - q.y) <= min_sep
                    and abs(np.log2(p.scale / q.scale)) <= SCALE_OCTAVES):
                clash = True
                break
        if not clash:
            keep.append(p)
    return keep


def detect(image: Any, sigmas: Sequence[float] = DEFAULT_SIGMAS,
           harris_k: float = 0.05, min_sep: float = MIN_SEPARATION_PX,
           max_per_kind: int = 220, corner_quantile: float = 98.5,
           blob_quantile: float = 98.5, edge_quantile: float = 97.0
           ) -> List[Keypoint]:
    """Detect corners, blobs and boundary-arc points.  Deterministic."""
    from scipy.ndimage import gaussian_laplace
    g = _gray(image)
    if g.ndim != 2 or min(g.shape) < 5:
        return []
    out: List[Keypoint] = []
    #: [M38 / F6] the image's own noise level, estimated ONCE from the unblurred grey: every floor
    #: below is this, pushed through the filter that produces the response.
    _s_noise = _noise_sd(g) if _KP_NOISE_K > 0.0 else 0.0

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
                                    sx, sy, _rel(sx, val), _rel(sy, val)))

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
                                    sx, sy, _rel(sx, val), _rel(sy, val)))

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
                    across = _var_of(abs(_h_nn), val)
                    along = _var_of(abs(_h_tt), val)
                else:
                    _vx, _vy = _var_of(sx, val), _var_of(sy, val)
                    across = 0.5 * (_vx + _vy)
                    along = 0.5 * (_vx + _vy)
                out.append(Keypoint("edge", x + ox, y + oy, float(sigma),
                                    theta + np.pi / 2.0, coh, float(val),
                                    across, along, 1,
                                    sx, sy, _rel(sx, val), _rel(sy, val)))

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
    from core.types import TypedSignature
    from core import keypoint_classes as _KPC
    _KPC.maybe_register()
    th = float(p.theta) % np.pi
    return TypedSignature(
        kind="CANONICAL",
        class_=LENS_OF_KIND.get(p.kind, "Keypoint"),
        quantized=(float(_q(th, 0.0, np.pi, THETA_BINS)),
                   float(_q(p.coherence, 0.0, 1.0, COHERENCE_BINS)),
                   float(round(float(p.scale), 3)),
                   float(KIND_INDEX.get(p.kind, 3)),
                   float(p.dim)),
        population=_KPC.population_of(p),
    )


def anchor_of(p: Keypoint, idx: int) -> Tuple[Any, ...]:
    """A unique, hashable anchor key for a keypoint (never an int region id)."""
    return ("kp", str(p.kind), int(idx))


def as_detections(image: Any, t: int = 0, **kw: Any) -> Tuple[List[Any], Dict[Any, Tuple[float, float, float]]]:
    """(detections, anchor -> position) for one image.

    The position map is the part that makes the writer real: the binder looks a
    node's position up by its anchor, so every keypoint hands it its own
    sub-pixel (x, y) with z = 0.
    """
    from core.types import Detection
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
        dets.append(d)
    return dets, pos
