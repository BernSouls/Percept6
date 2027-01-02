"""perception/interior_field.py -- bounded-diffusion interior/exterior field.

THE GAP THIS FILLS. The representation had no per-pixel figure-ground signal:
regions carried a single hard `interior=(x,y)` point from polygon containment
(`perception/chain_regions.py`), and `BO_WEIGHTS` in `parameters/_text.py`
(reserved keys `enclosure`, `convexity`, `symmetry`, ...) was DEFINED but never
consumed by any lens. Enclosure -- "which side of this boundary is the object we
own" -- therefore had no source.

WHAT IT COMPUTES. A SOFT, signed interior(+)/exterior(-) scalar field. For every
pixel we ask how much EXTRA path cost the edges impose on getting to the image
frame, against the same trip through an edge-FREE image:

    geo_barrier = geodesic distance from the frame where crossing an edge costs
                  (1 + INTERIOR_EDGE_PENALTY * edge) per pixel entered,
    geo_free    = the same geodesic distance when every pixel costs 1,
    interior    = clip((geo_barrier - geo_free) / INTERIOR_ENCLOSURE_SCALE, 0, 1)
    signed      = 2*interior - 1                     (+ inside, - outside)

This is why it fills: any point sealed inside a closed high-edge boundary must
pay the extra edge cost to escape, so its interiorness is > 0 across the WHOLE
enclosed area. It is why a blank image reads 0 EVERYWHERE (the two trips are
identical -- enclosure must be EARNED by edges, and a finite-A artifact of a
naive bounded diffusion is impossible). And it is why the field is SOFT: the
geodesic is computed on a coarse working grid and bilinearly upsampled, so the
boundary transition is graded rather than a hard mask.

WHY A BOUNDED DIFFUSION, NOT A HARMONIC SOLVE. The enclosure signal lives in the
FINITE-TIME spread of the frame value; the steady state of `div(g grad u)=0` with
u=1 on the frame is u==1 everywhere for ANY positive conductance g, i.e. it
carries no enclosure at all. So the field is a bounded (fixed-sweep) min-plus
relaxation, the discrete analogue of a bounded diffusion.

CONTRACT (the mission's requirements for every mechanism):
  * deterministic; no randomness, no per-pixel ODE.
  * bounded compute: O((h+w) * hw) sweeps on a grid of longest side
    INTERIOR_WORK_SIZE, with early exit when the relaxation stops changing.
  * pure function of (luminance, parameters); memoised by content hash +
    front-end fingerprint (mirrors lenses/peak_lens.py::_field_key).
  * scale-aware BY CONSTRUCTION: the working grid is a fixed size, so the same
    INTERIOR_ENCLOSURE_SCALE means the same thing at every image resolution.
"""
from __future__ import annotations

import hashlib
import math
import zlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
import contracts._text as P

_INF = 1.0e18


def _params() -> Tuple[float, float, int, int, float]:
    return (
        float(P.INTERIOR_EDGE_PENALTY),
        float(P.INTERIOR_ENCLOSURE_SCALE),
        int(P.INTERIOR_WORK_SIZE),
        int(P.INTERIOR_FIELD_CACHE_SIZE),
        float(P.INTERIOR_EDGE_FLOOR_PCT),
    )


def interior_fingerprint() -> str:
    """Stable digest of everything that changes the field, so a cache keyed on
    content hash can never hand back a field built under other parameters."""
    extra = (getattr(P, "INTERIOR_EDGE_NOISE_K", 2.0),
             getattr(P, "INTERIOR_EDGE_SCALE_PCT", 90.0),
             #: [M38 / F8] the absolute floor and the chromatic barrier are part of the field's
             #: identity: a cached field built without them must never be served under them.
             round(float(getattr(P, "INTERIOR_EDGE_ABS_MIN", 0.5 / 255.0)), 9),
             bool(getattr(P, "INTERIOR_CHROMA_BARRIER", True)),
             #: [Build Z7f audit fix] the texture barrier changes the
             #: field exactly like the chroma barrier does; a cache
             #: keyed without it could serve a barrier-built field
             #: under barrier-off parameters (and vice versa).
             bool(getattr(P, "INTERIOR_TEXTURE_BARRIER", False)),
             #: [F2] the local-floor blend, the speckle-safe pooling
             #: percentile and the chroma texture ridge all change
             #: the composed barrier; a field cached without them
             #: must never be served under them.
             round(float(getattr(P, "INTERIOR_FLOOR_LOCAL", 1.0)), 3),
             round(float(getattr(P, "INTERIOR_DS_PCTILE", 75.0)), 3),
             bool(getattr(P, "INTERIOR_TEXRIDGE_CHROMA", True)),
             "v4-f2-localfloor-ds75-texchroma")
    return "|".join(str(v) for v in _params() + extra)


def _local_floor_map(mag: np.ndarray, k: float, abs_min: float,
                     block: int = 32) -> np.ndarray:
    """[F2.1] Per-block ``median + k*1.4826*MAD`` floor, bilinearly
    upsampled and smoothed -- the local noise floor of each region.
    Clutter is spatially concentrated (fur, rug): a frame-global
    floor set by the cluttered region zeroes a genuine contour in
    a quiet region.  The caller blends
    ``(1-beta)*global + beta*min(global, local)`` (beta =
    INTERIOR_FLOOR_LOCAL, default 1.0 = pure min), so the local map
    can only LOWER the numerator floor where a region is locally
    quiet; the normalisation scale stays pooled above the GLOBAL
    floor (Part I audit fix) so scale-minus-floor cannot collapse.
    On a uniform frame local ~= global up to per-block MAD variation
    and the blend is a near no-op.  Partial edge blocks pool over
    valid pixels only ([Stage2/N3])."""
    from scipy.ndimage import gaussian_filter
    h, w = mag.shape
    bh = int(np.ceil(h / block)); bw = int(np.ceil(w / block))
    padded = np.pad(mag, ((0, bh * block - h), (0, bw * block - w)),
                    mode="edge")
    blocks = padded.reshape(bh, block, bw, block).transpose(
        0, 2, 1, 3).reshape(bh, bw, -1)
    med = np.median(blocks, axis=2)
    mad = np.median(np.abs(blocks - med[..., None]), axis=2)
    # [Stage2/N3] valid-only stats for partial edge blocks: edge
    # replication let the duplicated border row/column dominate
    # the block median/MAD (measured: floor 88 from padding vs ~0
    # valid-only when only the last row carried signal).  Only the
    # last block row/column can be partial; recompute those blocks
    # on their valid slices.  Fully-valid blocks unchanged.
    _partial = []
    if bh * block > h:
        _partial += [(bh - 1, bx) for bx in range(bw)]
    if bw * block > w:
        # [Stage A/M1] when bh*block == h (no row padding) the
        # corner block (bh-1, bw-1) is still column-partial and
        # must be recomputed valid-only; range(bh - 1) skipped it
        # whenever the row side was exact.
        _partial += [(by, bw - 1)
                     for by in range(bh - 1 if bh * block > h else bh)]
    for _by, _bx in _partial:
        _v = mag[_by * block:min((_by + 1) * block, h),
                 _bx * block:min((_bx + 1) * block, w)]
        med[_by, _bx] = np.median(_v)
        mad[_by, _bx] = np.median(np.abs(_v - med[_by, _bx]))
    floor_b = np.maximum(med + k * 1.4826 * mad, abs_min)
    ys0 = np.arange(bh) * block
    xs0 = np.arange(bw) * block
    ycen = ys0 + (np.minimum(block, h - ys0) - 1) / 2.0
    xcen = xs0 + (np.minimum(block, w - xs0) - 1) / 2.0
    up = _upsample(floor_b, ycen, xcen, h, w)
    return gaussian_filter(up, sigma=max(block / 4.0, 1.0), mode="nearest")


def _normalise_magnitude(mag: np.ndarray) -> np.ndarray:
    """A raw gradient magnitude -> [0, 1], against the FRAME'S OWN noise floor and edge scale."""
    mag = np.asarray(mag, dtype=np.float64)
    if mag.size == 0:
        return np.zeros_like(mag)
    k = float(getattr(P, "INTERIOR_EDGE_NOISE_K", 2.0))
    top = float(getattr(P, "INTERIOR_EDGE_SCALE_PCT", 90.0))
    med = float(np.median(mag))
    mad = float(np.median(np.abs(mag - med)))
    #: [M38 / F8] THE FLOOR HAS AN ABSOLUTE ANCHOR.  `median + k*1.4826*MAD` is RELATIVE: on a
    #: plane with no gradient at all (an isoluminant frame, luminance span 1.5e-8) it still ranks
    #: the float rounding errors and normalises the largest of them to a FULL-STRENGTH barrier --
    #: measured: `edge.max() = 1.000` and 10 % of the frame above half scale on an image whose
    #: luminance is constant.  Half a grey level is the smallest gradient this data can express,
    #: so nothing below it is an edge, whatever the frame's own spread says.
    abs_min = float(getattr(P, "INTERIOR_EDGE_ABS_MIN", 0.5 / 255.0))
    floor = max(med + k * 1.4826 * mad, abs_min)
    #: [F2.1] local/global floor blend (INTERIOR_FLOOR_LOCAL: 1.0 =
    #: trust the locally-quiet floor where it is lower, 0.0 = the
    #: legacy frame-global floor bit-for-bit).  The scale stays the
    #: frame-global p90-above-floor; only the floor adapts.
    beta = float(getattr(P, "INTERIOR_FLOOR_LOCAL", 1.0))
    floor_arr = None
    if beta > 0.0 and mag.ndim == 2 and min(mag.shape) >= 64:
        floor_arr = (1.0 - beta) * floor + beta * np.minimum(
            floor, _local_floor_map(mag, k, abs_min))
    # [Audit fix] the scale pool is thresholded by the GLOBAL
    # floor (as legacy) even when the numerator floor is local:
    # thresholding by floor_arr lets quiet-region pixels dominate
    # `above`, the p90 scale can fall BELOW the global floor, and
    # `scale - floor` collapses to 1e-12 -- saturating every
    # above-local-floor pixel to 1.0.  With the global pool,
    # scale > floor strictly and the range is mutually consistent.
    above = mag[mag > floor]
    if above.size == 0:
        return np.zeros_like(mag)
    scale = float(np.percentile(above, top))
    if floor_arr is not None:
        return np.clip((mag - floor_arr) / max(scale - floor, 1e-12),
                       0.0, 1.0)
    return np.clip((mag - floor) / max(scale - floor, 1e-12), 0.0, 1.0)


def _chroma_magnitude(chroma: np.ndarray) -> np.ndarray:
    """[M38 / F8] The CHROMATIC boundary energy: |grad(rg)| and |grad(by)| combined.

    An isoluminant boundary -- red on green at equal luminance -- has `grad(lum) = 0` everywhere,
    so a barrier built from luminance alone does not exist there and the enclosure field leaks
    straight through it.  The opponent planes carry the boundary that luminance cannot see.
    """
    from scipy.ndimage import gaussian_filter
    c = np.asarray(chroma, dtype=np.float64)
    if c.ndim == 2:
        c = c[..., None]
    total = None
    for i in range(c.shape[-1]):
        sm = gaussian_filter(c[..., i], sigma=1.0, mode="nearest")
        gy, gx = np.gradient(sm)
        m = np.hypot(gx, gy)
        total = m if total is None else np.maximum(total, m)
    if total is None:
        return np.zeros(c.shape[:2])
    return _normalise_magnitude(total)


def _edge_magnitude(lum: np.ndarray) -> np.ndarray:
    """Gradient magnitude in [0, 1] with a MEASURED noise floor.

    floor = median + k * 1.4826 * MAD of the gradient magnitude -- the frame's own
    noise level at k-sigma significance (k=2: the largest k whose
    boundary floor still admits a contour of ~3x the texture amplitude; k=3
    put the floor ON such a boundary and the enclosure leaked) (INTERIOR_EDGE_NOISE_K, default 2).
    scale = INTERIOR_EDGE_SCALE_PCT (default 90) percentile of the magnitudes ABOVE
    the floor, i.e. what real edges look like in THIS frame.

    The previous pair (floor = p95, scale = p95) had a span of exactly zero, so the
    map collapsed to a binary 'top 5% of pixels by rank' whatever the image held:
    0.5% luminance noise put barriers on 5% of the background. Here nothing is
    forced to occupy a fixed fraction of the frame, and the output is continuous.
    """
    from scipy.ndimage import gaussian_filter

    sm = gaussian_filter(lum.astype(np.float64), sigma=1.0, mode="nearest")
    gy, gx = np.gradient(sm)
    return _normalise_magnitude(np.hypot(gx, gy))


def _frame_mask(h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = True
    return m


def _chamfer(cost: np.ndarray) -> np.ndarray:
    """Geodesic distance from the frame through per-pixel traversal `cost`
    (8-neighbour chamfer / min-plus relaxation, diagonal step sqrt(2)).

    A DIAGONAL step may not slip between two diagonally-adjacent barrier pixels:
    it pays max(cost[target], min(cost[a], cost[b])) where a, b are the two
    4-neighbours shared by source and target. Without this rule a 1-px, 8-connected
    diagonal barrier is crossable for free (measured: extra path cost 0.41 vs 8.0
    for the same barrier axis-aligned). In an edge-free image every cost is 1 and
    the result is bit-identical to the plain chamfer, so geo_barrier - geo_free
    remains a like-for-like comparison.
    """
    h, w = cost.shape
    d = np.full((h, w), _INF, dtype=np.float64)
    frame = _frame_mask(h, w)
    d[frame] = 0.0
    sqrt2 = math.sqrt(2.0)
    pc = np.pad(cost, 1, constant_values=_INF)
    dcost = {}
    for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        ca = pc[1 + dy:1 + dy + h, 1:1 + w]
        cb = pc[1:1 + h, 1 + dx:1 + dx + w]
        dcost[(dy, dx)] = np.maximum(cost, np.minimum(ca, cb))

    def shifted(dy: int, dx: int) -> np.ndarray:
        out = np.full_like(d, _INF)
        ys = slice(max(0, -dy), h - max(0, dy))
        xs = slice(max(0, -dx), w - max(0, dx))
        yd = slice(max(0, dy), h - max(0, -dy))
        xd = slice(max(0, dx), w - max(0, -dx))
        out[ys, xs] = d[yd, xd]            # out[y, x] = d[y + dy, x + dx]
        return out

    cap = h + w + 2
    for _ in range(cap):
        axial = np.minimum(np.minimum(shifted(-1, 0), shifted(1, 0)),
                           np.minimum(shifted(0, -1), shifted(0, 1)))
        best = axial + cost
        for (dy, dx), dc in dcost.items():
            best = np.minimum(best, shifted(dy, dx) + sqrt2 * dc)
        nd = np.minimum(d, best)
        nd[frame] = 0.0
        if np.array_equal(nd, d):
            break
        d = nd
    return d


def _downsample(arr: np.ndarray, work: int):
    """Block MAX over valid pixels to a grid whose longest side is <= work.

    Returns (coarse, y_centres, x_centres, f), centres in fine-pixel units.
    MAX, not mean: a barrier anywhere inside a block bars the block, so the
    crossing cost does not shrink as 1/f when the image is larger than the work
    grid (block-mean made the same scene read enclosure 1.00 / 0.78 / 0.39 at
    256 / 512 / 1024 px). Partial edge blocks pool over valid pixels only
    ([Stage2/N3]: NaN-excluded padding, never replicated border pixels).
    """
    h, w = arr.shape
    f = max(1, int(np.ceil(max(h, w) / max(1, work))))
    if f == 1:
        return (arr.astype(np.float64), np.arange(h, dtype=np.float64),
                np.arange(w, dtype=np.float64), 1)
    ys = np.arange(0, h, f)
    xs = np.arange(0, w, f)
    cy = np.diff(np.append(ys, h))
    cx = np.diff(np.append(xs, w))
    a = arr.astype(np.float64)
    #: [F2.2] speckle-safe pooling (INTERIOR_DS_PCTILE, default 75;
    #: >=100 restores the legacy block-MAX bit-for-bit).  Block-MAX
    #: promoted a lone speckle pixel to a full-strength coarse
    #: barrier (false pockets); percentile+second-max pooling needs
    #: either broad support (top quartile) or a corroborating
    #: second pixel, while a 1-px contour crossing the block --
    #: >= f supported pixels -- survives at full strength.
    pct = float(getattr(P, "INTERIOR_DS_PCTILE", 75.0))
    if pct >= 100.0:
        mx = np.maximum.reduceat(np.maximum.reduceat(a, ys, axis=0), xs, axis=1)
    else:
        hb, wb = len(ys), len(xs)
        # [Stage2/N3] valid-only partial blocks.  Edge-replication
        # padding duplicated border pixels into partial edge
        # blocks: a lone edge speckle corroborated ITSELF in the
        # second-max term (measured at f=4: edge-block speckle
        # pooled 1.0 vs interior speckle 0.0) and skewed the
        # percentile.  NaN padding excludes padded cells from the
        # percentile; -inf padding keeps them out of second-max.
        # Fully-valid blocks are bit-identical to the unpadded
        # computation.
        padded = np.pad(a, ((0, hb * f - h), (0, wb * f - w)),
                        mode="constant", constant_values=np.nan)
        blocks = padded.reshape(hb, f, wb, f).transpose(
            0, 2, 1, 3).reshape(hb, wb, f * f)
        # [Speedup Step 3] vectorized nanpercentile (linear method,
        # identical formula): np.nanpercentile ureduces per block
        # (72960 Python-level calls / 10 frames measured).  Sorting
        # puts NaNs last, so each block's valid prefix is sorted;
        # rank = pct/100*(m-1) over the m valid values interpolates
        # exactly as numpy does.  Empty blocks keep NaN.
        _counts = np.sum(~np.isnan(blocks), axis=2)
        _sorted = np.sort(blocks, axis=2)
        _rank = (pct / 100.0) * np.maximum(_counts - 1, 0)
        _lo = np.floor(_rank).astype(np.int64)
        _hi = np.minimum(_lo + 1, np.maximum(_counts - 1, 0))
        _frac = _rank - _lo
        _alo = np.take_along_axis(_sorted, _lo[:, :, None], axis=2)[:, :, 0]
        _ahi = np.take_along_axis(_sorted, _hi[:, :, None], axis=2)[:, :, 0]
        mx = _alo + (_ahi - _alo) * _frac
        mx = np.where(_counts > 0, mx, np.nan)
        if f * f >= 2:
            binf = np.where(np.isnan(blocks), -np.inf, blocks)
            second = np.partition(binf, binf.shape[2] - 2,
                                   axis=2)[:, :, -2]
            mx = np.maximum(mx, second)
    return mx, ys + (cy - 1) / 2.0, xs + (cx - 1) / 2.0, f


def _upsample(coarse: np.ndarray, ycen: np.ndarray, xcen: np.ndarray,
              h: int, w: int) -> np.ndarray:
    """Bilinear sample of a coarse grid whose node (i, j) sits at
    (ycen[i], xcen[j]) fine pixels (scipy.zoom aligned corners instead, which
    shifted the field by up to ~f/2 px and more at partial blocks)."""
    def axis(c: np.ndarray, n: int):
        p = np.arange(n, dtype=np.float64)
        if len(c) < 2:
            z = np.zeros(n, dtype=np.int64)
            return z, z, np.zeros(n)
        i1 = np.clip(np.searchsorted(c, p, side="right"), 1, len(c) - 1)
        i0 = i1 - 1
        den = np.where(c[i1] - c[i0] == 0, 1.0, c[i1] - c[i0])
        return i0, i1, np.clip((p - c[i0]) / den, 0.0, 1.0)
    y0, y1, ty = axis(ycen, h)
    x0, x1, tx = axis(xcen, w)
    r = coarse[y0, :] * (1 - ty)[:, None] + coarse[y1, :] * ty[:, None]
    return r[:, x0] * (1 - tx)[None, :] + r[:, x1] * tx[None, :]


def interior_field(lum: np.ndarray,
                   edge: Optional[np.ndarray] = None,
                   chroma: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Bounded-diffusion interior/exterior field.

    Returns {"interior": [0,1] HxW, "signed": [-1,1] HxW, "edge": [0,1] HxW}.

    [M38 / F8] `chroma` (HxWx2 of the opponent planes `rg`, `by`, or None) raises the barrier on
    boundaries with NO luminance gradient: an isoluminant red-on-green edge is a wall the eye
    sees and a luminance-only field does not.  The barrier is the pixel-wise MAXIMUM of the
    normalised luminance and chromatic magnitudes, so a boundary either channel can see is a
    boundary, and the field's own edge scale still sets what counts as an edge in THIS frame.
    """
    arr = np.asarray(lum, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape
    if h < 3 or w < 3:
        z = np.zeros((h, w), dtype=np.float32)
        return {"interior": z, "signed": z, "edge": z}

    penalty, enclose_scale, work, _cache, _floor_pct = _params()
    e_full = _edge_magnitude(arr) if edge is None else np.clip(
        np.asarray(edge, dtype=np.float64), 0.0, 1.0)
    if chroma is not None:
        c = np.asarray(chroma)
        if c.ndim == 3 and c.shape[:2] == e_full.shape:
            e_full = np.maximum(e_full, _chroma_magnitude(c))
    if bool(getattr(P, "INTERIOR_TEXTURE_BARRIER", False)):
        e_full = np.maximum(e_full, _texture_orientation_barrier(arr))

    e, ycen, xcen, _f = _downsample(e_full, work)
    cost = 1.0 + penalty * e
    geo_barrier = _chamfer(cost)
    geo_free = _chamfer(np.ones_like(cost))
    enc = np.clip((geo_barrier - geo_free) / max(enclose_scale, 1e-6), 0.0, 1.0)

    if enc.shape != (h, w):
        enc = np.clip(_upsample(enc, ycen, xcen, h, w), 0.0, 1.0)

    interior = enc.astype(np.float32)
    signed = (2.0 * interior - 1.0).astype(np.float32)
    return {"interior": interior, "signed": signed,
            "edge": e_full.astype(np.float32)}


def _texture_orientation_barrier(arr: np.ndarray) -> np.ndarray:
    """[M53 / C3, D9] Orientation-divergence barrier from the smoothed structure tensor.

    On two adjacent gratings of equal mean luminance and colour but different orientation,
    the doubled-angle orientation field (cos 2theta, sin 2theta) jumps across the seam,
    creating a barrier where luminance and chroma gradients are both ~0.
    """
    from scipy.ndimage import gaussian_filter
    gx = np.zeros_like(arr, dtype=np.float64)
    gy = np.zeros_like(arr, dtype=np.float64)
    gx[:, 1:-1] = 0.5 * (arr[:, 2:] - arr[:, :-2])
    gy[1:-1, :] = 0.5 * (arr[2:, :] - arr[:-2, :])
    jxx = gaussian_filter(gx * gx, sigma=2.5, mode="nearest")
    jyy = gaussian_filter(gy * gy, sigma=2.5, mode="nearest")
    jxy = gaussian_filter(gx * gy, sigma=2.5, mode="nearest")
    trace = jxx + jyy
    denom = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) + 1e-6
    coh = np.clip((np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / (trace + 1e-6), 0.0, 1.0)
    c2 = ((jxx - jyy) / denom) * coh
    s2 = ((2.0 * jxy) / denom) * coh
    dcx = np.zeros_like(c2)
    dcy = np.zeros_like(c2)
    dsx = np.zeros_like(s2)
    dsy = np.zeros_like(s2)
    dcx[:, 1:-1] = 0.5 * (c2[:, 2:] - c2[:, :-2])
    dcy[1:-1, :] = 0.5 * (c2[2:, :] - c2[:-2, :])
    dsx[:, 1:-1] = 0.5 * (s2[:, 2:] - s2[:, :-2])
    dsy[1:-1, :] = 0.5 * (s2[2:, :] - s2[:-2, :])
    mag = np.sqrt(dcx * dcx + dcy * dcy + dsx * dsx + dsy * dsy)
    peak = float(np.percentile(mag, 99.0)) if mag.size else 0.0
    #: [Build F3 / #16] absolute floor before the relative normalisation:
    #: on a flat frame `mag` is pure float noise (~1e-7) and dividing by
    #: its own p99 would amplify that noise to a full-strength barrier.
    #: `INTERIOR_EDGE_ABS_MIN` is the same absolute gradient floor
    #: `_normalise_magnitude` already applies to ordinary edges.  Below
    #: the floor there is no texture seam to report -> zeros.
    abs_min = float(getattr(P, "INTERIOR_EDGE_ABS_MIN", 0.5 / 255.0))
    if peak <= abs_min:
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip(mag / max(peak, abs_min), 0.0, 1.0)


def _bilinear(field: np.ndarray, y: float, x: float) -> float:
    h, w = field.shape
    if not (0.0 <= y <= h - 1 and 0.0 <= x <= w - 1):
        return 0.0
    y0, x0 = int(np.floor(y)), int(np.floor(x))
    y1, x1 = min(y0 + 1, h - 1), min(x0 + 1, w - 1)
    fy, fx = y - y0, x - x0
    return float(
        field[y0, x0] * (1 - fy) * (1 - fx)
        + field[y1, x0] * fy * (1 - fx)
        + field[y0, x1] * (1 - fy) * fx
        + field[y1, x1] * fy * fx)


def ownership_from_enclosure(field: Dict[str, np.ndarray],
                             point: Tuple[float, float],
                             normal: Tuple[float, float],
                             probe: Optional[float] = None) -> float:
    """Enclosure cue at a boundary point: positive when the +normal side is the
    enclosed (interior) side, negative when the -normal side is, 0 when the
    field is flat there (no enclosure evidence). `point` is (x, y); `normal` is
    a (nx, ny) whose sign is the candidate figure direction."""
    interior = field.get("interior")
    if interior is None:
        return 0.0
    p = float(P.INTERIOR_PROBE_PX) if probe is None else float(probe)
    x, y = float(point[0]), float(point[1])
    nx, ny = float(normal[0]), float(normal[1])
    nrm = (nx * nx + ny * ny) ** 0.5
    if nrm <= 1e-9:
        return 0.0
    nx, ny = nx / nrm, ny / nrm
    plus = _bilinear(interior, y + ny * p, x + nx * p)
    minus = _bilinear(interior, y - ny * p, x - nx * p)
    diff = (plus - minus) * 2.0
    # [A2] propagate non-finite evidence as NaN instead of clamping it
    # to a fabricated +1.0 vote; the sole caller (_enclosure_cue)
    # abstains per-probe on non-finite values.
    if not math.isfinite(diff):
        return float("nan")
    return float(max(-1.0, min(1.0, diff)))


def interior_weighted_sample(
    plane: np.ndarray,
    interior: np.ndarray,
    x: float,
    y: float,
    radius: float,
    sigma: Optional[float] = None,
) -> Optional[float]:
    """Soft interior-weighted mean of `plane` around (x, y).

    The weight of each pixel is the product of the CONTINUOUS interior field
    (an enclosure strength in [0, 1], never thresholded) and a Gaussian falloff
    of radius `sigma` (default `radius`). No hard mask is ever formed: a pixel
    on the exterior simply contributes proportionally less, so a surface sample
    is pulled toward the enclosed material without a boundary cut. Returns None
    when the window falls entirely outside the plane or the weights vanish, so
    the caller can keep its own default rather than read a fabricated 0.
    """
    if plane is None or interior is None:
        return None
    p = np.asarray(plane, dtype=np.float64)
    enc = np.asarray(interior, dtype=np.float64)
    if p.ndim != 2 or enc.ndim != 2 or p.shape != enc.shape:
        return None
    h, w = p.shape
    r = max(1, int(math.ceil(float(radius))))
    s = float(sigma) if sigma and sigma > 0.0 else max(float(radius), 1e-6)
    x0, x1 = int(math.floor(x - r)), int(math.ceil(x + r))
    y0, y1 = int(math.floor(y - r)), int(math.ceil(y + r))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w - 1, x1), min(h - 1, y1)
    if x1 < x0 or y1 < y0:
        return None
    num = 0.0
    den = 0.0
    for yy in range(y0, y1 + 1):
        dy = (yy - y) / s
        for xx in range(x0, x1 + 1):
            dx = (xx - x) / s
            gw = math.exp(-0.5 * (dx * dx + dy * dy))
            iw = float(enc[yy, xx])
            if not math.isfinite(iw):
                continue
            wgt = gw * iw
            if wgt <= 0.0:
                continue
            v = float(p[yy, xx])
            if not math.isfinite(v):
                continue
            num += wgt * v
            den += wgt
    if den <= 1e-12:
        return None
    return float(num / den)


_CACHE: Dict[Any, Dict[str, np.ndarray]] = {}


def _cache_key(lum: np.ndarray) -> Tuple:
    h = hashlib.blake2b(
        np.ascontiguousarray(np.asarray(lum, dtype=np.float32)).tobytes(),
        digest_size=16).digest()
    return (np.asarray(lum).shape, h, interior_fingerprint())


def _chroma_planes(observation: Any) -> Optional[np.ndarray]:
    """[M38 / F8] the observation's opponent planes, when it still holds the image it came from.

    `_raw_image` is what `get_luminance` falls back to; the same source gives the colour, and the
    barrier needs it: an isoluminant boundary is invisible to luminance alone (measured: a
    red-on-green disc at equal BT.709 luminance produces `edge.max() = 0.000` from luminance and
    `1.000` once chroma is consulted).
    """
    if observation is None or not bool(getattr(P, "INTERIOR_CHROMA_BARRIER", True)):
        return None
    raw = getattr(observation, "_raw_image", None)
    if raw is None:
        return None
    a = np.asarray(raw)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    try:
        from fixed_features.filters import opponent_channels
        opp = opponent_channels(a)
    except Exception:
        return None
    if opp.ndim != 3 or opp.shape[-1] < 3:
        return None
    return np.stack([opp[..., 1], opp[..., 2]], axis=-1)


def interior_field_for(observation: Any = None,
                       luminance: Any = None,
                       chroma: Any = None) -> Optional[Dict[str, np.ndarray]]:
    """Share one interior field per observation, memoised by content hash +
    fingerprint (module-level, bounded). Returns None when no luminance is
    reachable."""
    cached = None
    if observation is not None:
        c = getattr(observation, "_interior_field_cache", None)
        if isinstance(c, dict) and "interior" in c:
            cached = c
    lum = luminance
    if lum is None and observation is not None:
        getter = getattr(observation, "get_luminance", None)
        if callable(getter):
            lum = getter()
    if lum is None:
        # [U30 D7] The observation's cached field is only handed back when
        # the fingerprint it was computed under is still the current one.
        # Without this check the observation cache silently outlived
        # changes to any INTERIOR_* constant that moved enclosure — the
        # cached field was handed back with no parameters verification at
        # all.  Unverifiable -> abstain (the caller keeps its own
        # default), never a stale field.
        fp = getattr(observation, "_interior_field_fingerprint", None)
        if (cached is not None
                and fp is not None
                and fp == interior_fingerprint()):
            return cached
        return None
    arr = np.asarray(lum)
    if arr.ndim == 3:
        from fixed_features.filters import luminance_adapt, opponent_channels
        opp = opponent_channels(arr.astype(np.float32))
        if chroma is None:
            # [M53 / D1] Preserve opponent chroma when an RGB image is passed directly.
            chroma = np.stack([opp[..., 1], opp[..., 2]], axis=-1).astype(np.float32)
        arr = luminance_adapt(opp[..., 0])
    if arr.ndim != 2:
        return cached
    arr = arr.astype(np.float32, copy=False)
    if chroma is None:
        chroma = _chroma_planes(observation)
    else:
        chroma = np.asarray(chroma, dtype=np.float32)
    key = _cache_key(arr)
    if chroma is not None:
        #: [M38 / F8] the field now depends on the colour as well as on the luminance, so the
        #: content hash must too -- otherwise two frames with the same grey and different
        #: colours share one cached field.
        key = key + (":c" + str(zlib.crc32(np.ascontiguousarray(chroma).tobytes()) & 0xFFFFFFFF),)
    if cached is not None and getattr(
            observation, "_interior_field_cache_key", None) == key:
        return cached
    hit = _CACHE.get(key)
    if hit is None:
        hit = interior_field(arr, chroma=chroma)
        size = int(P.INTERIOR_FIELD_CACHE_SIZE)
        if size > 0:
            if len(_CACHE) >= size:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = hit
    if observation is not None:
        try:
            observation._interior_field_cache = hit
            observation._interior_field_cache_key = key
            observation._interior_field_fingerprint = interior_fingerprint()
        except (AttributeError, TypeError):
            pass
    return hit
