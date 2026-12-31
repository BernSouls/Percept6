### `fixed_features/observation_2d.py:1-1735`

```python
"""Image observation, receptive-field responses and measured anchors."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import zoom
import math
import logging
from typing import Any, Dict, List, Optional, Tuple, FrozenSet
import contracts._text as P

logger = logging.getLogger(__name__)
from contracts.hashing import clamp
from contracts.registries import b1_class_name, b4_class_name
from contracts.spatial import SpatialHash
from contracts.types import TypedSignature
from contours_ownership.polar import (  # noqa: F401
    _angle_diff,
    _axial_angle_diff,
)
from fixed_features.rich import _compute_coarseness, compute_texture_rich, texture_rich_population
from contours_ownership.contour_structure import (  # noqa: F401
    _detect_t_junctions,
    _detect_vertex_junctions,
    _extract_association_field_contours,
    _front_end_scale,
    _local_edge_at,
)
from fixed_features.filters import GaborBank, _conv2d, _max_gt_1p5, color_constancy, color_contrast, compute_opponent_retinex, compute_responses, luminance_adapt, opponent_channels, split_on_off
from fixed_features.rich import _B1_SLOT_WEIGHTS_BY_CLASS, b1_region_signature, b1_register, b4_register, compute_responses_b1

def _window_mean(arr: Any, y0: int, y1: int, x0: int, x1: int) -> Optional[float]:
    """Mean of `arr` over a window, or None when the window is empty.

    [O3] A per-region material quantity is a statistic of the region's own
    window, not the value of the single pixel nearest its centroid: one pixel
    is a sample of noise (a texture, a highlight, an anti-aliasing step), and
    two regions that look alike can land on opposite sides of it. None means
    "no measurement", so a caller keeps its own fallback instead of reading a
    fabricated zero.
    """
    a = np.asarray(arr)
    win = a[y0:y1, x0:x1]
    if win.size == 0:
        return None
    v = float(np.mean(win))
    return v if math.isfinite(v) else None


def _window_circular_mean(arr: Any, y0: int, y1: int, x0: int, x1: int,
                          period: float = 2.0 * math.pi,
                          weights: Any = None,
                          min_mean_weight: float = 0.0) -> Optional[float]:
    """Circular mean of an angular `arr` over a window, or None.

    Averaging angles linearly is wrong (pi and -pi are neighbours, 0 and 2*pi
    are the same angle). The mean is taken on the unit circle and returned in
    [0, period). [O3] This is the window statistic the retinex hue and the
    ON/OFF phase planes use instead of a single pixel's phase.

    [B3] `weights` (same shape as `arr`, e.g. the retinex saturation
    plane) makes the pooling CHROMA-WEIGHTED: an achromatic pixel's hue
    is atan2(noise) and must not outvote a chromatic neighbour's measured
    hue.  When the window's mean weight falls below `min_mean_weight`
    the window measured no chroma at all and the mean ABSTAINS (None)
    instead of fabricating an angle.
    """
    a = np.asarray(arr, dtype=np.float64)
    win = a[y0:y1, x0:x1]
    if win.size == 0:
        return None
    unit = np.exp(1j * (win * (2.0 * math.pi / period)))
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)[y0:y1, x0:x1]
        if w.shape != win.shape:
            w = None
    else:
        w = None
    if w is None:
        z = np.mean(unit)
    else:
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        wsum = float(w.sum())
        if wsum <= 0.0 or (wsum / w.size) < float(min_mean_weight):
            return None
        z = np.sum(w * unit) / wsum
    if not np.isfinite(z.real) or not np.isfinite(z.imag) or abs(z) <= 1e-12:
        return None
    ang = math.atan2(z.imag, z.real) * (period / (2.0 * math.pi))
    return float(ang % period)


def _window_circular_mean_channels(arr: Any, y0: int, y1: int, x0: int, x1: int,
                                   period: float = 2.0 * math.pi) -> Any:
    """Per-channel circular mean over a window for an (..., H, W) angle map.

    Returns an array of the leading shape; channels whose resultant vanishes
    are left at 0.0 (their phase is undefined, never a fabricated angle).
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim < 2:
        return np.zeros((), dtype=np.float32)
    win = a[..., y0:y1, x0:x1]
    if win.size == 0:
        return np.zeros(a.shape[:-2], dtype=np.float32)
    z = np.mean(np.exp(1j * (win * (2.0 * math.pi / period))),
                axis=(-1, -2))
    out = np.angle(z) * (period / (2.0 * math.pi))
    out = np.where(np.abs(z) > 1e-12, out % period, 0.0)
    return out.astype(np.float32)


def _memo_conv2d(bank, simple, src_img):
    """A `conv2d` for ``compute_responses_b1`` that REUSES an already
    computed raw Gabor triple.

    [SPEED / TRAP 5] ``fixed_features.rich.compute_responses_b1`` convolves the
    bank on a plane; ``fixed_features.filters.compute_responses`` convolves the
    SAME bank on the SAME plane, with the SAME convolution routine
    (``fixed_features.filters._conv2d``) and the SAME kernels, so the two
    ``simple`` arrays are BIT-IDENTICAL.  Running the bank twice therefore
    buys nothing: this closure returns the already-computed plane for each
    kernel and removes one full bank pass (n_theta * n_sf * n_phase
    convolutions) per image.

    The memo is keyed by the kernel's own bytes, so a plane can only be
    returned for the exact kernel it was computed from, and it is scoped to
    one source image: if a different image is ever passed, the closure falls
    back to the real convolution instead of returning the wrong plane.

    This is value-preserving by construction: the returned plane is the very
    array the bank produced, not a recomputation of it.
    """
    memo: Dict[bytes, Any] = {}
    nt, nsf, nph = bank.kernels.shape[:3]
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                memo[bank.kernels[it, isf, ip].tobytes()] = simple[it, isf, ip]

    def _conv(img, kernel):
        if img is not src_img:
            return _conv2d(img, kernel)
        return memo[kernel.tobytes()]

    return _conv


def _polyline_shape_invariants(pts, is_closed: bool) -> Dict[str, float]:
    """The shape invariants of one region, MEASURED from its own polyline.

    [SHAPE HONESTY] These five used to be literal constants in the region
    dict ("circularity 1.0 if closed else 0.2", "roughness 0.05",
    "isotropy 0.2", "elongation 0.2 / 0.8", "area = length * 2") -- a
    fabricated shape signal in a shape-perception system, and the boundary,
    texture and region-shape lenses read them. They are computed here from
    the polyline itself:

      area        the shoelace area, in px^2
      circularity the isoperimetric ratio 4*pi*A / L^2 (1 = a circle)
      complexity  the total absolute turn in full turns (|T| / 2*pi)
      roughness   the mean |turn| per vertex, over pi (0 = smooth)
      isotropy    the directional isotropy of the segment directions
                  (|mean of the doubled-angle unit vectors|; 1 = isotropic)
      elongation  sqrt(lambda2 / lambda1) of the second-moment matrix
                  (1 = round)
    """
    pts = list(pts)
    if is_closed and len(pts) >= 4:
        if math.hypot(float(pts[-1][0]) - float(pts[0][0]),
                      float(pts[-1][1]) - float(pts[0][1])) < 1e-6:
            pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return {"area": 0.0, "circularity": 0.0, "complexity": 0.0,
                "roughness": 0.0, "isotropy": 0.0, "elongation": 1.0}
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    # The shoelace area and the perimeter.
    area2 = 0.0
    perim = 0.0
    seg_dirs: List[float] = []
    m = n if is_closed else n - 1
    mx = sum(xs) / n
    my = sum(ys) / n
    for i in range(m):
        j = (i + 1) % n
        if is_closed:
            area2 += (xs[i] - mx) * (ys[j] - my) - (xs[j] - mx) * (ys[i] - my)
        dx = xs[j] - xs[i]
        dy = ys[j] - ys[i]
        d = math.hypot(dx, dy)
        perim += d
        if d > 1e-9:
            seg_dirs.append(math.atan2(dy, dx))
    area = abs(area2) * 0.5 if is_closed else 0.0
    # The turning at each interior vertex (and the closing vertices, when the
    # contour is closed).
    turns: List[float] = []
    turn_indices = range(n) if is_closed else range(1, n - 1)
    for i in turn_indices:
        ip = (i - 1) % n
        in_ = (i + 1) % n
        ax = xs[i] - xs[ip]
        ay = ys[i] - ys[ip]
        bx = xs[in_] - xs[i]
        by = ys[in_] - ys[i]
        la = math.hypot(ax, ay)
        lb = math.hypot(bx, by)
        if la < 1e-9 or lb < 1e-9:
            continue
        cross = ax * by - ay * bx
        dot = ax * bx + ay * by
        turns.append(abs(math.atan2(cross, dot)))
    # The second-moment matrix of the boundary points (the inertia ellipse).
    sxx = syy = sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    sxx /= n
    syy /= n
    sxy /= n
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = max(0.0, tr * tr * 0.25 - det)
    l1 = tr * 0.5 + math.sqrt(disc)
    l2 = tr * 0.5 - math.sqrt(disc)
    elong = math.sqrt(max(0.0, l2) / l1) if l1 > 1e-12 else 1.0
    # The directional isotropy of the segment directions. The directions are
    # AXIAL (a segment and its reverse are the same direction), so the
    # doubled-angle resultant measures their AGREEMENT: 1 = every segment
    # shares one direction, 0 = they are spread. Isotropy is its complement
    # (1 = the directions are spread, i.e. the boundary has no preferred
    # direction), which is the convention the symbolic observation uses
    # (1 = isotropic).
    iso = 0.0
    if seg_dirs:
        sx = sum(math.sin(2.0 * a) for a in seg_dirs)
        sy = sum(math.cos(2.0 * a) for a in seg_dirs)
        iso = 1.0 - math.hypot(sx, sy) / len(seg_dirs)
    total_turn = sum(turns)
    return {
        "area": float(area),
        "circularity": (float(4.0 * math.pi * area / (perim * perim))
                         if perim > 1e-9 else 0.0),
        "complexity": float(total_turn / (2.0 * math.pi)),
        "roughness": float((total_turn / len(turns)) / math.pi
                           if turns else 0.0),
        "isotropy": float(iso),
        "elongation": float(elong),
    }


def _boundary_sample_xy(r: Dict[str, Any], h: int, w: int) -> Tuple[int, int]:
    """[A4/FF-6] Per-pixel sample point for gabor_simple/gabor_phase.

    Boundary regions sample at the contour's ARC-LENGTH MIDPOINT
    (FIX-6/FF-14.2): for a curved or closed contour the centroid can
    sit off-contour entirely (a ring's centre is background), so a
    centroid read describes the hole, not the contour.  Everything
    else falls back to the clipped centroid pixel.  Shared by the
    rich and rich=False paths so both read the same point."""
    sx = int(np.clip(round(float(r["centroid"][0])), 0, w - 1))
    sy = int(np.clip(round(float(r["centroid"][1])), 0, h - 1))
    if r.get("is_boundary", False):
        poly = r.get("boundary_polyline") or []
        if len(poly) >= 2:
            segs = [math.hypot(float(poly[k + 1][0]) - float(poly[k][0]),
                               float(poly[k + 1][1]) - float(poly[k][1]))
                    for k in range(len(poly) - 1)]
            tot = sum(segs)
            if tot > 1e-9:
                acc = 0.0
                for k, sl in enumerate(segs):
                    if acc + sl >= 0.5 * tot:
                        sx = int(np.clip(round(float(poly[k][0])), 0, w - 1))
                        sy = int(np.clip(round(float(poly[k][1])), 0, h - 1))
                        break
                    acc += sl
    return sx, sy


def content_window_at(
    image: Any,
    x: float,
    y: float,
    radius_px: float,
    is_boundary: bool = False,
    energy_map: Optional[np.ndarray] = None,
) -> Tuple[int, int, int, int]:
    """[M57 / 3.10] THE WINDOW A POPULATION IS MEASURED ON, FROM THE CONTENT AT (x, y).

    The rule it replaces was a fixed box: `min(max(TEXTURE_MIN_WINDOW, radius_px), 32)`, i.e. a
    window that is EITHER a constant (8 px) OR the region's own radius clipped at 32 px, on EVERY
    anchor -- and every anchor was a lattice cell, so the whole population was measured on a
    32-px box at grid centres.  A material does not have one size: a keypoint's texture is the
    material under that keypoint, a contour flank's is the material beside that flank, and a
    large smooth region's is not the material of the 32-px box at its centre.

    This returns (y0, y1, x0, x1) -- a square window anchored at the sub-pixel (x, y) whose half
    width is the MULTI-SCALE ENERGY RADIUS of the content at that point:

        * the front-end's own complex energy (the V1 bank the observer already computed) is
          summed over (theta, sf) around the point;
        * the radius is the distance at which that summed energy falls to
          `CONTENT_WINDOW_ENERGY_FRAC` of its value at the point -- a measured extent, not a
          constant;
        * it is clamped to `[TEXTURE_MIN_WINDOW, CONTENT_WINDOW_MAX_PX * front_end_scale]`, so a
          flat region still gets a window and a smear of edge does not swallow the frame;
        * a boundary anchor's floor is its own flank length (`radius_px`), because the material of
          a chain is beside the chain, not on it.

    The window is CLIPPED to the frame, so a node near the border is measured on what exists.
    """
    h, w = int(np.asarray(image).shape[0]), int(np.asarray(image).shape[1])
    fe = _front_end_scale(h, w)
    lo = max(2.0, float(getattr(P, "TEXTURE_MIN_WINDOW", 8)) * fe)
    hi = max(lo, float(getattr(P, "CONTENT_WINDOW_MAX_PX", 48)) * fe)
    want = max(lo, float(radius_px) if is_boundary else lo)
    # [Audit] callers that already hold the summed energy map pass it in,
    # so a frame of N windows costs ONE V1 bank, not N (the radius probe
    # used to recompute v1_responses per node).
    r = float(_content_energy_radius(image, x, y, lo, hi,
                                     energy_map=energy_map))
    r = max(want, min(hi, r))
    cx = float(np.clip(x, 0.0, w - 1.0))
    cy = float(np.clip(y, 0.0, h - 1.0))
    ri = max(1, int(round(r)))
    x0 = max(0, int(round(cx)) - ri)
    x1 = min(w, int(round(cx)) + ri + 1)
    y0 = max(0, int(round(cy)) - ri)
    y1 = min(h, int(round(cy)) + ri + 1)
    return (y0, y1, x0, x1)


def content_anchored_points(image: Any, contours: Optional[List[Dict[str, Any]]] = None,
                            energy_map: Any = None
                            ) -> List[Dict[str, Any]]:
    """[M57 / 3.10] THE POINTS THE ON/OFF AND TEXTURE POPULATIONS ARE MEASURED AT.

    Every population in this front end used to be measured on the V1 lattice: a square sheet of
    boxes at fixed fractions of the frame, each carrying a texture and an ON/OFF distribution.
    (The lattice and its density were REMOVED -- there is no such switch on this tree.)  A grid
    cell is a place in the IMAGE, not a place on the OBJECT: 256 of the 293 regions of a 256x256
    ETH-80 frame were lattice cells, so the texture content of a frame was a picture of the
    frame's own geometry.

    The points here are CONTENT, in three tiers:

      * `keypoint`    -- the keypoint detector's own corners, blobs and boundary-arc points, at
                         the sub-pixel position and the scale each was detected at.  A keypoint
                         is where the image's own structure is, by construction.
      * `chain_flank` -- a point on each contour chain's flank, OFFSET PERPENDICULARLY off the
                         chain by the chain's own flank offset.  The material beside a boundary
                         is the material the boundary separates, and the point ON the boundary is
                         a mixture by construction.
      * `dense_cell`  -- the multi-scale energy peak of each cell of a coarse content partition
                         (only where the cell HAS energy).  This is the DENSE tier: it is what
                         keeps smooth interiors from being unrepresented, and unlike the lattice
                         it may be EMPTY (a cell with no energy yields no node), so the points
                         follow the content rather than the frame.

    Every point carries its own measurement radius from `content_window_at`, so nothing below
    re-uses a global window.  Returns a list of dicts: kind, xy (sub-pixel), radius_px, scale
    (for keypoints), theta, plus `window` (y0, y1, x0, x1).
    """
    h, w = int(np.asarray(image).shape[0]), int(np.asarray(image).shape[1])
    fe = _front_end_scale(h, w)
    pts: List[Dict[str, Any]] = []

    # ---- 1. keypoints -------------------------------------------------------
    # Thinned to the MATERIAL scale: the detector's own NMS is 2 px, which is right for corners
    # and wrong for a texture measurement -- a dozen corner points down one edge all describe the
    # same material.  The greedy pass keeps the strongest point within `CONTENT_KEYPOINT_SEP_PX`
    # front-end pixels, so what remains is one sample per material patch.
    try:
        from fixed_features.keypoints import detect as _kp_detect
        _sep = float(getattr(P, "CONTENT_KEYPOINT_SEP_PX", 8.0)) * fe
        _cap = int(getattr(P, "CONTENT_NODE_MAX_PER_KIND", 120))
        _kept: List[Tuple[float, float]] = []
        # [B5/FF-12] per-kind resp normalization before thinning (the
        # _nms defect repeated here: raw resp units differ by kind,
        # so blobs hogged the greedy material quota).
        _kps = _kp_detect(image)
        _kmax: Dict[str, float] = {}
        for _q in _kps:
            _kmax[_q.kind] = max(_kmax.get(_q.kind, 0.0),
                                 abs(float(_q.resp)))
        def _kp_key(q):
            _m = _kmax.get(q.kind, 0.0)
            return -(float(q.resp) / _m) if _m > 0.0 else 0.0
        for kp in sorted(_kps, key=_kp_key):
            if any(abs(float(kp.x) - a) <= _sep and abs(float(kp.y) - b) <= _sep
                   for a, b in _kept):
                continue
            _kept.append((float(kp.x), float(kp.y)))
            pts.append(dict(kind="keypoint", xy=(float(kp.x), float(kp.y)),
                            scale=float(kp.scale), theta=float(kp.theta),
                            radius_px=max(float(kp.scale) * 3.0,
                                          float(P.TEXTURE_MIN_WINDOW) * fe)))
            if len(_kept) >= _cap:
                break
    except Exception:
        pass

    # ---- 2. chain flanks ----------------------------------------------------
    # [B5/FF-12] the bank wavelength: median of the Gabor ladder
    # (the same geomspace fallback sfs_for_observation replicates).
    # c_info dicts carry NO per-chain wavelength/scale key.
    _bank_wl = 8.0
    try:
        from contours_ownership import contour_field as _cf
        _fe_bank = float(_cf.front_end_scale(h, w))
        _sfs = np.geomspace(_cf._GABOR_SF_MIN / max(_fe_bank, 1e-6),
                            _cf._GABOR_SF_MAX / max(_fe_bank, 1e-6),
                            int(_cf._GABOR_N_SF))
        _wl = float(np.median(1.0 / np.maximum(_sfs, 1e-9)))
        if math.isfinite(_wl) and _wl > 0.0:
            _bank_wl = _wl
    except (AttributeError, TypeError, ValueError):  # [C2/FF-21] bank-ladder reads
        pass
    if contours:
        for c_info in contours:
            poly = c_info.get("polyline") or ()
            if len(poly) < 3:
                continue
            # the flank offset is the chain's own offset (the same rule the flank sampler
            # uses): PERPENDICULAR_SCALE * median wavelength of the chain
            mid = len(poly) // 2
            x1, y1 = float(poly[mid][0]), float(poly[mid][1])
            x0_, y0_ = float(poly[max(0, mid - 1)][0]), float(poly[max(0, mid - 1)][1])
            tx, ty = (x1 - x0_), (y1 - y0_)
            norm = math.hypot(tx, ty)
            if norm <= 1e-9:
                continue
            nx, ny = -ty / norm, tx / norm
            # [B5/FF-12] c_info carries {polyline, theta_profile,
            # strength_profile, length, is_closed} ONLY -- the old
            # reads of "radius_px"/"major_axis_angle" never existed,
            # so .get defaults silently pinned scale=8.0 and
            # theta=0.0 on EVERY chain_flank point.  Scale is the
            # bank wavelength (above); theta is the chain tangent
            # at the midpoint vertex (theta_profile is per-vertex,
            # aligned with polyline).
            rad = _bank_wl
            _th = c_info.get("theta_profile") or ()
            _theta = float(_th[mid]) if mid < len(_th) else 0.0
            off = max(float(P.TEXTURE_MIN_WINDOW) * fe,
                      float(getattr(P, "PERPENDICULAR_SCALE", 1.0)) * rad * 0.25)
            for sgn in (1.0, -1.0):
                px = x1 + sgn * nx * off
                py = y1 + sgn * ny * off
                if not (1 <= px <= w - 2 and 1 <= py <= h - 2):
                    continue
                pts.append(dict(kind="chain_flank", xy=(px, py),
                                scale=float(rad), theta=float(_theta),
                                radius_px=off))

    # ---- 3. dense nodes: content-driven seeding, NO LATTICE ------------------
    #
    # [M58 / PART 2c, F6 + R2] WHAT THIS REPLACES.  A fixed `CONTENT_NODE_CELLS` x itself grid of
    # the frame, each cell contributing at most one node at its own energy peak.  The energy gates
    # below (a frame-relative threshold and an absolute floor) were real repairs and are kept, but
    # the GRID was not a property of the content: it put a node's SEED where the 6x6 partition said
    # to look, so a large object got one node per cell however much structure it had, a small one
    # could get a node in a cell that was mostly background, and the count was capped at 36 by
    # construction.  The owner's paradigm is "a node wherever content differs"; a fixed lattice
    # violates it, and R2 says it goes even if a margin drops.
    #
    # WHAT REPLACES IT.  The seeds are the local maxima of the same multi-scale energy map, taken
    # non-maximum-suppressed at the material scale (`CONTENT_KEYPOINT_SEP_PX`), which is
    # content-driven in both DIRECTIONS: a busy material emits as many nodes as it has separated
    # peaks, and an empty region emits none because there is no peak there.  Two bounds remain and
    # both are safety, not structure: `CONTENT_NODE_MAX_PER_KIND` caps a frame, and
    # `CONTENT_NODE_MIN_SEP_PX` keeps two seeds from being the same sample twice.
    # [A6/FF-13] energy_map supplied by the caller (computed ONCE
    # per from_image on corrected_rgb) -- previously this ran the
    # 60-conv V1 bank, and the rich window loop then ran it AGAIN on
    # the identical plane.
    energy = energy_map if energy_map is not None else _local_energy_map(image)
    if energy is not None and energy.size:
        frac = float(getattr(P, "CONTENT_CELL_ENERGY_FRAC", 0.30))
        # "NO CONTENT" IS A PROPERTY OF THE FRAME'S OWN DISTRIBUTION, not of a global maximum --
        # kept verbatim from the grid version, including its two measured reasons: a uniform frame
        # HAS Gabor energy at its border, and the bank's float noise on a constant field has a
        # +-40% "spread" that a purely relative threshold reads as content.
        _m = max(4, int(round(0.08 * min(energy.shape))))
        _inner = energy[_m:energy.shape[0] - _m, _m:energy.shape[1] - _m]
        if _inner.size == 0:
            _inner = energy
        _med = float(np.median(_inner))
        _span = float(np.percentile(_inner, 99.0)) - _med
        _floor = float(getattr(P, "CONTENT_CELL_ENERGY_FLOOR", 0.01))
        thr = ((_med + frac * _span) if _span > 1e-12 else float("inf"))
        thr = max(thr, _floor)
        from scipy.ndimage import maximum_filter
        sep = max(1, int(round(float(getattr(P, "CONTENT_KEYPOINT_SEP_PX", 8.0)) * fe)))
        cap = int(getattr(P, "CONTENT_NODE_MAX_PER_KIND", 120))
        if np.isfinite(thr):
            peak = (energy == maximum_filter(energy, size=sep, mode="nearest"))
            cand = np.argwhere(peak & (energy >= thr))
            if len(cand):
                # strongest first, so the cap keeps the material and not the frame's corners
                vals = energy[cand[:, 0], cand[:, 1]]
                order = np.argsort(-vals)[:cap]
                for k in order:
                    cy_, cx_ = int(cand[k, 0]), int(cand[k, 1])
                    pts.append(dict(kind="dense_cell",
                                    xy=(float(cx_), float(cy_)),
                                    scale=float(fe), theta=0.0,
                                    radius_px=float(max(P.TEXTURE_MIN_WINDOW, sep))))

    out: List[Dict[str, Any]] = []
    for p in pts:
        win = content_window_at(image, p["xy"][0], p["xy"][1], p["radius_px"],
                                is_boundary=(p["kind"] == "chain_flank"),
                                energy_map=energy)
        p["window"] = win
        out.append(p)
    return out



def _local_energy_map(image: Any) -> Optional[np.ndarray]:
    """The V1 bank's complex energy, summed over (theta, sf), on the SAME luminance the
    observer used.  `None` when there is nothing to measure."""
    try:
        arr = np.asarray(image)
        if arr.ndim == 3:
            if arr.dtype == np.uint8:
                arr = arr.astype(np.float32) / 255.0
            from fixed_features.filters import luminance_adapt, opponent_channels
            lum = luminance_adapt(opponent_channels(arr.astype(np.float32))[..., 0])
        elif arr.ndim == 2:
            # [Audit] grayscale takes the SAME path as the 3D branch:
            # integer frames are 0..255 (normalise) and the result is
            # luminance-adapted -- the raw plane used to feed the bank
            # unscaled, so a uint8 grey frame's energy was ~255^2x and
            # its radius probe measured a different bank than 3D.
            a2 = arr
            if a2.dtype == np.uint8 or np.issubdtype(a2.dtype, np.integer):
                a2 = a2.astype(np.float32) / 255.0
            elif a2.size and _max_gt_1p5(a2):
                a2 = a2.astype(np.float32) / 255.0
            from fixed_features.filters import luminance_adapt
            lum = luminance_adapt(a2.astype(np.float32, copy=False))
        else:
            return None
        from contours_ownership.contour_field import v1_responses
        # [Audit] the bank runs at the frame's own front-end scale, like
        # every other consumer; the default scale=1.0 measured a
        # 256-px bank on 128/512-px frames.
        _fe = _front_end_scale(int(arr.shape[0]), int(arr.shape[1]))
        _s, cx, _p = v1_responses(np.asarray(lum, dtype=np.float32), scale=_fe)
        return np.asarray(cx, dtype=np.float64).sum(axis=(0, 1))
    except Exception:
        return None


def _content_energy_radius(image: Any, x: float, y: float,
                           lo: float, hi: float,
                           energy_map: Optional[np.ndarray] = None) -> float:
    """The radius at which the local multi-scale energy has fallen to `FRAC` of its centre value.

    Read off the SAME complex-energy map the observer's own V1 bank produced (`local_energy_map`),
    summed over (theta, sf).  Falls back to `lo` when there is no energy to measure.
    """
    h, w = int(np.asarray(image).shape[0]), int(np.asarray(image).shape[1])
    cx = int(np.clip(round(float(x)), 0, w - 1))
    cy = int(np.clip(round(float(y)), 0, h - 1))
    # [Audit] an already-computed summed energy map is reused as-is;
    # the bank is only recomputed when the caller has none.
    e = energy_map if energy_map is not None else _local_energy_map(image)
    if e is None:
        return lo
    e = np.asarray(e, dtype=np.float64)
    if e.ndim != 2 or e.size == 0:
        return lo
    hh, ww = e.shape
    cy = int(np.clip(cy, 0, hh - 1))
    cx = int(np.clip(cx, 0, ww - 1))
    # a 3x3 seed: one pixel of a smooth field is not a measurement of its own scale
    e0 = float(e[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2].mean())
    if not np.isfinite(e0) or e0 <= 1e-12:
        return lo
    # A FRACTION OF THE LOCAL VALUE, not of the frame mean.  Using the frame mean as the floor
    # made the radius "the distance to the average pixel": on a frame whose material is
    # everywhere brighter than average, the first ring fell below it and EVERY node got the
    # floor window (measured: a 64-px-period grating and a 4-px-period one both returned the
    # same 9-px window).
    frac = float(getattr(P, "CONTENT_WINDOW_ENERGY_FRAC", 0.5))
    target = frac * e0
    rmax = int(min(hi, max(lo, 0.5 * min(hh, ww))))
    yy, xx = np.mgrid[-rmax:rmax + 1, -rmax:rmax + 1]
    rad = np.hypot(yy, xx)
    ys = np.clip(cy + yy, 0, hh - 1)
    xs = np.clip(cx + xx, 0, ww - 1)
    vals = e[ys, xs]
    for rr in range(int(max(lo, 1.0)), rmax + 1):
        ring = (rad >= rr - 0.5) & (rad < rr + 0.5)
        if not ring.any():
            continue
        if float(vals[ring].mean()) <= target:
            return float(rr)
    return float(rmax)


class Observation2D:
    """2D Image observation container supporting two-stream biological vision.

    [M58 / PART 0d] THIS DOCSTRING DESCRIBED A TREE THAT NO LONGER EXISTS.  It said the front end
    ran "dense retinotopic hypercolumns" on a "V1 lattice", and that `from_image` merged that
    lattice's cells into `all_regions`.  The V1 lattice and its density switch (`RETINOTOPIC_
    GRID_DENSITY`) were REMOVED: there is no lattice in this module, and a docstring that says
    otherwise is how a reader comes to believe a representation is present that was deleted.

    WHAT IT ACTUALLY RUNS.  `content_anchored_points` (the content tier) and the contour tracer:
    populations are measured at CONTENT-ANCHORED points -- keypoints, chain flanks and, since
    M58/PART 2c, the non-maximum-suppressed local maxima of the multiscale energy map -- each with
    a window taken from the content at that point (`content_window_at`).  A place is a place on the
    OBJECT, not a cell of the frame.
    """

    # [Stage 5] Optional dataset view metadata (e.g. ETH-80 azimuth /
    # elevation / instance / label). Set by the data driver, e.g.
    # ``obs.view_meta = parse_eth80_view(path)``. When set (and
    # P.ASPECT_ENABLED), Pipeline.step feeds it to the AspectGraph.
    view_meta: Optional[Dict[str, Any]] = None  # Class-level default

    def __init__(
        self,
        regions: List[Dict[str, Any]],
        image_shape: Tuple[int, int],
        contours: Optional[List[Dict[str, Any]]] = None,
    ):
        self.view_meta = None  # [Stage 5] instance-level view metadata
        self._regions = list(regions)
        self._N = len(self._regions)
        self._h, self._w = image_shape
        # [O1] THE PIXEL CONSTANTS BELOW GO THROUGH THE FRONT-END SCALE.
        # The region adjacency graph used bare pixel constants (2 px of
        # hypercolumn overlap, 10 px of contour margin, 4 px of contour
        # proximity) while the rest of the front end scales every pixel
        # threshold by _front_end_scale(h, w).  At 512^2 those constants
        # are half-size relative to the structure; at 128^2 they are
        # double.  The 256-vs-512 contract therefore held for the contour
        # extraction and NOT for the region graph.
        self._fe_scale = _front_end_scale(self._h, self._w)
        self._contours = list(contours) if contours is not None else []

        # [Stage 1.2] Explicit two-stream categorization:
        # structural = boundary contours/junctions, surface = hypercolumns.
        self._structural_anchors: FrozenSet[int] = frozenset(
            i for i, r in enumerate(self._regions) if r.get("is_boundary", False)
        )
        self._surface_anchors: FrozenSet[int] = frozenset(
            i for i, r in enumerate(self._regions) if not r.get("is_boundary", False)
        )

        # [Stage 1.2] (contour_anchor, surface_anchor, signal) contacts used
        # by Binder._run_stream_binding to emit cross-stream PART_CONTENT.
        self._contour_surface_contacts: List[Tuple[int, int, float]] = []

        if self._N > 0:
            cents = np.array([r["centroid"] for r in self._regions], dtype=np.float64)
            rads = np.array([r["radius_px"] for r in self._regions], dtype=np.float64)
            is_bnd = np.array([bool(r.get("is_boundary", False)) for r in self._regions], dtype=bool)

            hyper_idx = np.where(~is_bnd)[0]
            bnd_idx = np.where(is_bnd)[0]

            if len(bnd_idx) > 0:
                # [Stage 1.2] Resolve polylines safely: primary path reads
                # self._contours via the region's _contour_idx; falls back to
                # the region's own boundary_polyline (region-built obs).
                # NOTE: the draft gated this block on `and self._contours`,
                # which would silently disable all contour adjacency for
                # from_regions() observations lacking a contours list.
                bnd_polys: List[Optional[np.ndarray]] = []
                for orig_b in bnd_idx:
                    r_b = self._regions[orig_b]
                    ci = r_b.get("_contour_idx")
                    poly_raw = None
                    if ci is not None and 0 <= ci < len(self._contours):
                        poly_raw = self._contours[ci].get("polyline")
                    if not poly_raw:
                        poly_raw = r_b.get("boundary_polyline")
                    bnd_polys.append(
                        np.array(poly_raw, dtype=np.float64)
                        if poly_raw and len(poly_raw) >= 2 else None
                    )

                # Contour-to-hypercolumn contact + stream-binding contacts
                for b_local, orig_b in enumerate(bnd_idx):
                    poly = bnd_polys[b_local]
                    if poly is None or len(poly) < 2:
                        continue
                    # [Audit] the bbox margin must admit every hypercolumn
                    # whose own radius could reach this contour: a
                    # content-window node carries radius_px up to
                    # CONTENT_WINDOW_MAX_PX * _fe_scale (48), so the old
                    # fixed 10*_fe_scale margin silently dropped
                    # contacts the distance gate below would have kept.
                    if len(hyper_idx):
                        _margin = (float(max(float(rads[_hi])
                                             for _hi in hyper_idx))
                                   + 2.0 * self._fe_scale)
                    else:
                        _margin = 10.0 * self._fe_scale
                    p_min = poly.min(axis=0) - _margin
                    p_max = poly.max(axis=0) + _margin
                    for orig_h in hyper_idx:
                        hc = cents[orig_h]
                        if not (p_min[0] <= hc[0] <= p_max[0] and p_min[1] <= hc[1] <= p_max[1]):
                            continue
                        d_vert = np.hypot(poly[:, 0] - hc[0], poly[:, 1] - hc[1])
                        min_d = float(d_vert.min())
                        hc_rad = float(rads[orig_h])
                        if min_d <= (hc_rad + 2.0 * self._fe_scale):
                            # [Stage 1.2] populate cross-stream contacts
                            sig = 1.0 - clamp(min_d / (hc_rad + 1e-6), 0.0, 1.0)
                            self._contour_surface_contacts.append(
                                (orig_b, orig_h, sig)
                            )

        # [v9] T-junction detection on the final region list.
        # [FIX-6/CO-19] pixel thresholds scale with the frame.
        self._t_junctions = _detect_t_junctions(
            self._regions, scale=self._fe_scale)
        # [Build C1] 3D-vertex / corner junction subtypes (Y/L/ARROW) from the
        # same observation-owned contour geometry.
        self._vertex_junctions = _detect_vertex_junctions(
            self._regions, scale=self._fe_scale)

        # [U30] 2.5D ontology ruling: intermediate computation, not a node.
        # Memoised observation-level cache of the SurfaceFragment field
        # (content-hash keyed, like ``_contour_field_cache``).  Emitters read
        # this slot instead of rebuilding the field per call; nodes stop
        # carrying fragments as graph-identity detections.
        self._surface_fragment_cache = None
        self._surface_fragment_cache_key = None


    def num_atoms(self) -> int:
        return self._N







    # --- Contour accessors ---
    def get_luminance(self) -> Optional[Any]:
        """The adapted luminance plane consumed by the front end, or None.

        Prefers the plane the Gabor bank actually ran on (`_lum_adapted`,
        i.e. after luminance_adapt); falls back to the raw image's first
        channel for region-built observations that never adapted one.
        """
        lum = getattr(self, "_lum_adapted", None)
        if lum is not None:
            return lum
        raw = getattr(self, "_raw_image", None)
        if raw is not None and getattr(raw, "ndim", 0) >= 2:
            return raw[..., 0]
        return None

    def get_contours(self) -> List[Dict[str, Any]]:
        """Return the list of association-field contour dicts attached at
        construction time. Each dict has keys: polyline, theta_profile,
        strength_profile, length, is_closed."""
        return list(self._contours)

    def get_contour_polyline(self, contour_idx: int) -> Optional[List[Tuple[int, int]]]:
        """Return the pixel polyline for contour ``contour_idx``, or None."""
        if 0 <= contour_idx < len(self._contours):
            return self._contours[contour_idx].get("polyline")
        return None

    def get_contour_count(self) -> int:
        """Number of contours attached to this observation."""
        return len(self._contours)

    # --- [Stage 1.2] STREAM ACCESSORS ---
    def get_structural_anchors(self) -> FrozenSet[int]:
        """Boundary contour / junction anchors (structural stream)."""
        return self._structural_anchors

    def get_surface_anchors(self) -> FrozenSet[int]:
        """Hypercolumn anchors (surface stream)."""
        return self._surface_anchors

    def get_contour_surface_contacts(self) -> List[Tuple[int, int, float]]:
        """(contour_anchor, surface_anchor, signal) cross-stream contacts."""
        return list(self._contour_surface_contacts)

    # --- Micro-Lens Accessors queried by lenses.py ---
    # [M60 / AUDIT A2] ABSTENTION OVER FABRICATION.
    #
    # These four fields used to fall back to a CONSTANT when a region had no real
    # measurement (0.5 circularity, 0.1 complexity, 0.0 roughness, 1.0 isotropy).
    # Because every non-boundary content region on `rich=False` carries the
    # placeholder constants written by `hypercolumn_regions`, Boundary and Texture
    # were emitting nodes built entirely from invented values -- thousands of them --
    # and EDGE_TEXTURE_BOUNDARY then compared one fabrication against another. A
    # cortex does not hallucinate a circularity; it abstains. These return None when
    # the measurement is absent, and the lenses skip the anchor.
    #
    # A None is also what the region dict itself now stores, so `r.get(k)` and the
    # accessor agree.
    def get_circularity(self, u: int) -> Optional[float]:
        if not 0 <= u < self._N:
            return None
        v = self._regions[u].get("circularity")
        return None if v is None else float(v)

    def get_complexity(self, u: int) -> Optional[float]:
        if not 0 <= u < self._N:
            return None
        v = self._regions[u].get("complexity")
        return None if v is None else float(v)

    def get_roughness(self, u: int) -> Optional[float]:
        if not 0 <= u < self._N:
            return None
        v = self._regions[u].get("roughness")
        return None if v is None else float(v)

    def get_isotropy(self, u: int) -> Optional[float]:
        if not 0 <= u < self._N:
            return None
        v = self._regions[u].get("isotropy")
        return None if v is None else float(v)

    def get_elongation(self, u: int) -> Optional[float]:
        if not 0 <= u < self._N:
            return None
        v = self._regions[u].get("elongation")
        return None if v is None else float(v)

    def get_radius(self, u: int) -> float:
        return self._regions[u]["radius_norm"] if 0 <= u < self._N else 0.1

    def get_extraction_scale(self) -> float:
        """[PHASE B] Step 4. Median region radius in PIXELS — the same units
        get_positions() returns (centroid pixel coordinates).

        Deliberately reads `_regions[i]["radius_px"]` rather than going
        through `get_radius()`, which returns `radius_norm` (a 0-1
        normalized value). Using the normalized form here would put the
        scale three orders of magnitude below the positions it has to be
        commensurate with.
        """
        radii = []
        for r in self._regions:
            rp = r.get("radius_px")
            if rp is None:
                continue
            try:
                v = float(rp)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v) and v > 0.0:
                radii.append(v)
        if not radii:
            return 0.0
        radii.sort()
        mid = len(radii) // 2
        if len(radii) % 2 == 1:
            return radii[mid]
        return 0.5 * (radii[mid - 1] + radii[mid])

    def get_anchor_rgb(self, u: int) -> Optional[Tuple[float, float, float]]:
        # [M57 / 3.10] CONTENT NODES ARE NOT LATTICE CELLS, and the lattice measured every
        # region's `mean_rgb` in its own feature pass.  A content node carries the colour of the
        # surface it was measured on; a node with no measurement ABSTAINS (None), it does not
        # raise, and nothing is invented for it.
        if not (0 <= u < self._N):
            return None
        rgb = self._regions[u].get("mean_rgb")
        if rgb is None:
            return None
        return tuple(float(c) for c in rgb)

    def get_position(self, u: int) -> List[float]:
        # Macro-envelope-normalized address (rel_x/rel_y in [0, 1] mapped
        # back to [-1, 1]): view-stable spatial address per Patch 2.
        if 0 <= u < self._N:
            rx = self._regions[u].get("rel_x", 0.5)
            ry = self._regions[u].get("rel_y", 0.5)
            return [2.0 * rx - 1.0, 2.0 * ry - 1.0, 0.0]
        return [0.0, 0.0, 0.0]

    def get_positions(self) -> Dict[int, Tuple[float, float, float]]:
        return {i: (self._regions[i]["centroid"][0], self._regions[i]["centroid"][1], 0.0) for i in range(self._N)}

    def get_boundary_polyline(
        self, u: int
    ) -> Optional[List[Tuple[int, int]]]:
        """[v9] Ordered boundary polyline for region u, or None if the
        trace failed OR the polyline is below
        ORIENTATION_SEGMENT_MIN_POLYLINE."""
        if 0 <= u < self._N:
            poly = self._regions[u].get("boundary_polyline")
            if poly and len(poly) >= P.ORIENTATION_SEGMENT_MIN_POLYLINE:
                return poly
        return None

    def get_chain_id(self, u: int) -> Optional[int]:
        """[v9] Chain identity for region u. Always None under v10
        (chaining removed)."""
        if 0 <= u < self._N:
            return self._regions[u].get("chain_id")
        return None

    def get_chain_bounds(self, u: int) -> Optional[Tuple[float, float]]:
        """[v9] (chain_pos_start, chain_pos_end) for region u. Always
        (0.0, 1.0) under v10 (singleton chains)."""
        if 0 <= u < self._N:
            r = self._regions[u]
            return (
                r.get("chain_pos_start", 0.0),
                r.get("chain_pos_end", 1.0),
            )
        return None

    def get_t_junctions(
        self,
    ) -> List[Tuple[int, int, Tuple[float, float], float]]:
        """[v9] Precomputed T-junctions. Entries are
        (stem_region_idx, top_region_idx, contact_point, confidence)."""
        return list(getattr(self, "_t_junctions", []))

    def get_vertex_junctions(
        self,
    ) -> List[Tuple[str, Tuple[float, float], float]]:
        """[Build C1] Precomputed 3D-vertex / corner junctions from the
        observation's own contour geometry. Entries are
        (subtype, contact_point, confidence) with subtype in {"Y","L","ARROW"}."""
        return list(getattr(self, "_vertex_junctions", []))

    def get_orientation(self, u: int) -> Optional[Tuple[float, float]]:
        """[v8] (angle, elongation) of the region's major axis.
        angle ∈ [0, π), elongation ∈ [0, 1]. None if unavailable."""
        if 0 <= u < self._N:
            r = self._regions[u]
            # [M60 / AUDIT A2] BOTH channels must be measured. `elongation` is now
            # None where nothing was measured; `float(None)` used to be impossible
            # only because a constant was there instead.
            if (r.get("major_axis_angle") is not None
                    and r.get("elongation") is not None):
                return (float(r["major_axis_angle"]), float(r["elongation"]))
        return None

    def get_b4_sig(self, u: int) -> Optional[TypedSignature]:
        """Return the V2 second-order texture signature for region u.
        Bounds-checked: returns None for invalid index or missing signature."""
        if not isinstance(u, int) or u < 0 or u >= self._N:
            return None
        r = self._regions[u]
        sig = r.get("b4_sig")
        if sig is None:
            return None
        if isinstance(sig, TypedSignature):
            return sig
        nt = getattr(P, "GABOR_N_THETA", 12)
        nsf = getattr(P, "GABOR_N_SF", 5)
        cls_name = r.get("b4_class", f"TEXTURE_RICH_{nt}_{nsf}")
        return TypedSignature(
            kind="CANONICAL",
            class_=cls_name,
            relation="SECOND_ORDER_STATS",
            quantized=tuple(float(x) for x in sig),
        )

    def get_b1_sig(self, u: int) -> Optional[TypedSignature]:
        """Return the V1 hypercolumn orientation signature for region u.
        Bounds-checked: returns None for invalid index or missing signature."""
        if not isinstance(u, int) or u < 0 or u >= self._N:
            return None
        r = self._regions[u]
        sig = r.get("b1_sig")
        pop = r.get("b1_population")
        if sig is None:
            return None
        if isinstance(sig, TypedSignature):
            return sig
        nt = getattr(P, "GABOR_N_THETA", 12)
        nsf = getattr(P, "GABOR_N_SF", 5)
        cls_name = r.get("b1_class", f"ORIENTATION_RICH_{nt}_{nsf}")
        return TypedSignature(
            kind="CANONICAL",
            class_=cls_name,
            relation="HYPERCOLUMN_POPULATION",
            quantized=tuple(float(x) for x in sig),
            population=tuple(tuple(float(v) for v in axis) for axis in pop) if pop else (),
        )

    # ------------------------------------------------------------------
    # [V9 Phase 4b / draft B.6] Pixel-to-graph entry point + front-end
    # accessors. The region-primary constructor above is the live entry
    # (unchanged, byte-for-byte); these add the raw-image path alongside
    # it, per ruling (a). See the schema-delta report in the register:
    # the draft's assumed region keys already exist here.
    # ------------------------------------------------------------------

    @classmethod
    def from_image(cls, raw_image, *,
                   contours=None, rich: bool = True):
        """Pixel-to-graph bridge: run the two-stream front-end.

        Stream 1 (content): the keypoints, the contour flanks and the dense content cells,
        via `content_anchored_points`.
        Stream 2 (Association field): extracts curvilinear contours via
        _extract_association_field_contours().

        The two region sets are merged into ``all_regions`` and passed to
        the constructor as ``regions`` + ``contours``.

        When ``contours`` is passed explicitly (e.g. from a pre-computed
        cache), the contour region dicts are appended as boundary entities.

        ``rich=False`` skips the per-region rich-signature machinery
        (B1/B4 signatures, pooled Gabor, ON/OFF populations). Contours,
        the shock skeleton, and the aspect descriptor are computed from the
        SAME Gabor complex-energy map, so with rich=False the contours and
        descriptors are bit-identical to rich=True -- only the per-region
        response dicts are absent (get_gabor_responses returns None). The
        gate/cache paths only read contours, so they use rich=False for a
        ~3x speedup; ~73% of from_image's runtime was this machinery.

        Region-built instances (via from_regions) carry no stored
        responses: ``get_gabor_responses`` returns None for them.
        """
        h, w = raw_image.shape[:2]
        # [D5/FF-14.3] The canonical uint8 frame, captured BEFORE the
        # float normalisation below rebinds raw_image: build.py's
        # keypoint layer reads obs.image_u8 when present (and the
        # builder's own float `image` argument otherwise, which need
        # not be the frame this observation was built from).
        # Integer inputs are already 0..255; float inputs follow
        # linear_grey's convention ([0,1] scaled up, >1.5 read as
        # 0..255).  Region-built observations (from_regions) carry no
        # image and keep the attribute ABSENT, so hasattr stays the
        # correct discriminator there.
        _a8 = np.asarray(raw_image)
        if _a8.dtype == np.uint8:
            _image_u8 = _a8.copy()
        elif np.issubdtype(_a8.dtype, np.integer):
            _image_u8 = np.clip(_a8, 0, 255).astype(np.uint8)
        else:
            _f8 = _a8.astype(np.float64)
            #: [R1] finite-safe scale decision: np.max propagates NaN
            #: (NaN > 1.5 is False), which silently skipped the /255
            #: scaling and then warned on the cast -- the exact bug
            #: A7 removed elsewhere.  Judge scale from finite values
            #: only; scrub non-finite before clip/cast.
            _fin8 = _f8[np.isfinite(_f8)]
            if _fin8.size and float(np.max(_fin8)) > 1.5:
                _f8 = _f8 / 255.0
            _image_u8 = np.clip(
                np.rint(np.nan_to_num(_f8, nan=0.0, posinf=255.0,
                                      neginf=0.0) * 255.0),
                0, 255).astype(np.uint8)
        # [U30 D5a] The contract, in its exact form: INTEGER/8-integer
        # input images are normalised to float32 in [0, 1] exactly the way
        # opponent_channels and illuminant_estimate do it (/255). Float
        # inputs pass through UNTOUCHED — re-quantising a float64 image to
        # float32 at this boundary changes the bytes the V1 cache keys on,
        # silently breaking the byte-identical nature of the reuse pin
        # (tests/perception/test_field_threads_and_cache.py). Everything
        # below this line (opponent_channels, color_constancy, retinex,
        # luminance) reads from the identity path for floats and from the
        # pinned path for ints.
        if raw_image.dtype == np.uint8 or np.issubdtype(raw_image.dtype, np.integer):
            raw_image = raw_image.astype(np.float32) / 255.0
        else:
            raw_image = np.asarray(raw_image)

        # --- Front-end: opponent colour + retinex ---
        opponent = opponent_channels(raw_image)
        corrected_rgb = color_constancy(raw_image, P.ILLUMINANT_TOP_FRAC)
        corrected_opp = opponent_channels(corrected_rgb)
        rg_contrast = color_contrast(
            corrected_opp[..., 1], P.COLOR_CONTRAST_RADIUS
        )
        by_contrast = color_contrast(
            corrected_opp[..., 2], P.COLOR_CONTRAST_RADIUS
        )
        retinex_res = compute_opponent_retinex(raw_image, extraction_scale=5.0)

        lum_raw = opponent[..., 0]
        lum = luminance_adapt(lum_raw)
        # [Scale-relative front end] Pixel constants in the contour tracer and
        # the Gabor cycles-per-pixel band are scaled to this frame's diagonal;
        # 1.0 at the 256x256 reference, so reference-resolution behaviour is
        # unchanged.
        _fe_scale = _front_end_scale(h, w)
        bank = GaborBank.build_default(_fe_scale)
        _lum_resp = compute_responses(bank, lum)
        simple = _lum_resp["simple"]
        complex_ = _lum_resp["complex"]
        phase = _lum_resp["phase"]
        # [M60 / AUDIT A1] PURE LUMINANCE QUADRATURE, kept separate.
        #
        # `simple` below is max-combined with the chromatic simple responses so the
        # contour tracer sees isoluminant boundaries. That is right for the TRACER
        # and wrong for POLARITY: PolarityLens._field_quadrature_at reads simple to
        # split ON from OFF, and a red/green or blue/yellow simple cell is a
        # chromatic-opponency phase, not a luminance ON/OFF phase. Without this
        # copy, fixing the V1 cache (below) would leak rg/by phase into the
        # ON/OFF split and conflate colour opponency with contrast polarity.
        simple_lum = simple
        if bool(getattr(P, "CHROMATIC_ORIENTED_BANK", False)):
            # The linear-light opponent planes already share the luminance
            # bank's input scale; do not divide their responses by 255 again.
            _opp = opponent
            _rg_plane = np.asarray(_opp[..., 1], dtype=np.float32)
            _by_plane = np.asarray(_opp[..., 2], dtype=np.float32)
            _rg_r = compute_responses(bank, _rg_plane)
            _by_r = compute_responses(bank, _by_plane)
            _rg_c = _rg_r["complex"]
            _by_c = _by_r["complex"]
            _m_rg = _rg_c > complex_
            complex_ = np.where(_m_rg, _rg_c, complex_)
            phase = np.where(_m_rg, _rg_r["phase"], phase)
            simple = np.where(_m_rg[:, :, None, :, :], _rg_r["simple"], simple)
            _m_by = _by_c > complex_
            complex_ = np.where(_m_by, _by_c, complex_)
            phase = np.where(_m_by, _by_r["phase"], phase)
            simple = np.where(_m_by[:, :, None, :, :], _by_r["simple"], simple)
        # [M60 / AUDIT A1] AND ON THE OBSERVATION ITSELF.
        #
        # The module-level cache above is a ONE-ENTRY dict that clears itself on
        # every write (perception/contour_field.py `v1_responses`). The settle loop
        # builds a throwaway coarse observation with `obs.at_scale(...)` AFTER this
        # full-resolution triple is cached, and that second from_image() evicts it.
        # PeakLens then misses the cache and recomputes LUMINANCE-ONLY, so
        # CONTOUR_PEAK / PEAK_CHAIN / BorderOwnership / Corner / RegionShape were
        # chroma-blind on every view despite CHROMATIC_ORIENTED_BANK=True.
        #
        # Attaching the triple to the observation makes it survive any number of
        # later from_image() calls, because it travels with the object that owns it.


        # The remaining response populations feed ONLY the per-region rich
        # signatures, never the contour tracer (which reads `complex_`), so
        # they are skipped in contour-only mode.
        if rich:
            complex_pooled = gaussian_filter(
                complex_,
                sigma=(0, 0, P.DIVISIVE_POOL_SIGMA, P.DIVISIVE_POOL_SIGMA),
                mode="reflect",
            )

            # [B.46 adoption] Retinal ON/OFF substrate
            _on_img, _off_img = split_on_off(lum)
            _on_resp = compute_responses(bank, _on_img)
            _off_resp = compute_responses(bank, _off_img)

            # Attach Gabor/colour/retinex responses to hypercolumn regions
            _B1_AVAILABLE = all(name in globals() for name in (
                'compute_responses_b1', 'b1_register', 'b1_region_signature',
                'b1_class_name', '_B1_SLOT_WEIGHTS_BY_CLASS'))

            _lum_resp_b1 = None
            _on_resp_b1 = None
            _off_resp_b1 = None

            if _B1_AVAILABLE:
                b1_register(bank)
                # [SPEED / TRAP 5] The B1 populations convolve the SAME bank
                # on the SAME planes that compute_responses just convolved,
                # with the SAME convolution routine, so their raw `simple`
                # arrays are bit-identical. Passing a memoising `conv2d`
                # reuses the planes instead of running the bank a second
                # time: three bank passes per image instead of six.
                _lum_resp_b1 = compute_responses_b1(
                    bank, lum, conv2d=_memo_conv2d(bank, _lum_resp["simple"],
                                                   lum))
                _on_resp_b1 = compute_responses_b1(
                    bank, _on_img, conv2d=_memo_conv2d(bank, _on_resp["simple"],
                                                       _on_img))
                _off_resp_b1 = compute_responses_b1(
                    bank, _off_img, conv2d=_memo_conv2d(bank,
                                                         _off_resp["simple"],
                                                         _off_img))

                nt_b1, nsf_b1 = len(bank.theta), len(bank.sf)
                assert _lum_resp_b1["complex_local"].shape[:2] == (nt_b1, nsf_b1), \
                    "Bank shape mismatch"

        # --- Stream 2: Association Field Contours (first: stream 1 now reads them) ---
        if contours is None:
            contours = _extract_association_field_contours(
                complex_, bank.theta, bank.sf, h, w
            )

        # --- Stream 1: CONTENT-ANCHORED NODES ---
        #
        # [M57 / 3.10] THE STREAM USED TO BE A V1 RETINOTOPIC LATTICE, and every population the
        # observations carry -- TEXTURE_RICH's (theta, sf) distribution, the ON/OFF histograms,
        # the retinex/opponent samples -- was measured on its cells: `RETINOTOPIC_GRID_DENSITY^2`
        # = 256 boxes at fixed fractions of the FRAME.  Measured on one 256^2 ETH-80 frame: 256
        # of the 293 regions were lattice cells, so the texture content of an object was a
        # picture of the frame's geometry, and the same object at another resolution or another
        # crop was a different material.
        #
        # The stream is now the content: the keypoint detector's own points, the material beside
        # each contour chain (offset perpendicularly off it), and the energy peak of each cell of
        # a coarse content partition, WITH NO NODE WHERE THERE IS NO ENERGY.  Each node carries
        # the window its own content measured (`content_window_at`), and the populations below
        # are measured on that window and weighted toward the node's own sub-pixel position.
        # [A6/FF-13] ONE summed-energy bank on corrected_rgb per
        # from_image, shared by content_anchored_points, the rich
        # window loop and the rich=False sampling loop below.
        # (Reusing complex_.sum instead would NOT be bit-identical:
        # complex_ ran on the RAW luminance, this map on the
        # colour-corrected plane -- equal only at exactly neutral
        # illuminant, so the exact-once sharing is used.)
        _energy_corr = _local_energy_map(corrected_rgb)
        content_nodes = content_anchored_points(
            corrected_rgb, contours, energy_map=_energy_corr)
        hypercolumn_regions: List[Dict[str, Any]] = []
        for _p in content_nodes:
            _y0, _y1, _x0, _x1 = _p["window"]
            hypercolumn_regions.append({
                "anchor_id": len(hypercolumn_regions),
                "centroid": (float(_p["xy"][0]), float(_p["xy"][1])),
                "radius_px": float(max(2.0, 0.5 * (_x1 - _x0))),
                "radius_norm": float(max(2.0, 0.5 * (_x1 - _x0))
                                     / (0.35 * math.sqrt(h * h + w * w) + 1e-6)),
                "rel_position": (float((_p["xy"][0] / w) * 2.0 - 1.0),
                                 float((_p["xy"][1] / h) * 2.0 - 1.0)),
                "rel_x": float(_p["xy"][0] / w),
                "rel_y": float(_p["xy"][1] / h),
                # [M60 / AUDIT A2] ABSTAIN, DO NOT FABRICATE.
                #
                # These were constants (1.0, 0.1, 1.0, 0.0, 1.0) on every
                # non-boundary content region, i.e. on most nodes in the graph.
                # Boundary and Texture then emitted nodes from invented values and
                # EDGE_TEXTURE_BOUNDARY compared fabrications against fabrications:
                # a Texture node with roughness 0.0 and isotropy 1.0 differs from
                # every real Surface node by construction, so the edge fired
                # between nearly all pairs. None means "not measured", the lenses
                # skip it, and `major_axis_angle` stays because it is a real
                # measurement (the region's own theta), not a placeholder.
                "circularity": None,
                "complexity": None,
                "elongation": None,
                "major_axis_angle": float(_p.get("theta", 0.0)),
                "roughness": None,
                "isotropy": None,
                "boundary_polyline": None,
                "is_boundary": False,
                #: [M57 / 3.10] where this node came from, and the window it was measured on
                "content_kind": _p["kind"],
                "content_scale": float(_p.get("scale", 0.0)),
                "content_window": (_y0, _y1, _x0, _x1),
            })
        # the feature pass below used to read the lattice's radius for every contour window;
        # the front end's own scale is what that quantity was standing in for
        lattice_rad = float(P.TEXTURE_MIN_WINDOW) * _fe_scale
        diag_ref = math.sqrt(h * h + w * w)

        contour_regions: List[Dict[str, Any]] = []
        for c_idx, c_info in enumerate(contours):
            pts = c_info["polyline"]
            if len(pts) < 3:
                continue
            pts_arr = np.array(pts, dtype=np.float64)
            cy = float(np.mean(pts_arr[:, 1]))
            cx = float(np.mean(pts_arr[:, 0]))

            mid_idx = len(pts) // 2
            sample_x, sample_y = pts[mid_idx]
            c_int_x = max(0, min(w - 1, int(round(sample_x))))
            c_int_y = max(0, min(h - 1, int(round(sample_y))))

            dists = np.hypot(pts_arr[:, 0] - cx, pts_arr[:, 1] - cy)
            rad_px = max(2.0, float(np.max(dists)))
            _shape = _polyline_shape_invariants(pts, bool(c_info["is_closed"]))

            contour_regions.append({
                "anchor_id": len(hypercolumn_regions) + c_idx,
                "centroid": (float(cx), float(cy)),
                "radius_px": float(rad_px),
                "radius_norm": float(rad_px / (0.35 * diag_ref + 1e-6)),
                "rel_position": (float((cx / w) * 2.0 - 1.0), float((cy / h) * 2.0 - 1.0)),
                "rel_x": float(cx / w),
                "rel_y": float(cy / h),
                # [SHAPE HONESTY] These five were LITERAL CONSTANTS
                # ("circularity 1.0 if closed else 0.2", "roughness 0.05",
                # "isotropy 0.2", "elongation 0.2/0.8", "area = length * 2"):
                # fabricated shape in a shape-perception system, read by the
                # boundary, texture and region-shape lenses. They are now
                # MEASURED from the region's own polyline (see
                # `_polyline_shape_invariants`).
                "area": _shape["area"],
                "circularity": _shape["circularity"],
                "complexity": _shape["complexity"],
                "roughness": _shape["roughness"],
                "isotropy": _shape["isotropy"],
                "elongation": _shape["elongation"],
                "major_axis_angle": float(c_info["theta_profile"][0]) if c_info["theta_profile"] else 0.0,
                "mean_rgb": tuple(float(x) for x in corrected_rgb[c_int_y, c_int_x][:3]),
                "boundary_polyline": c_info["polyline"],
                # [Stage 1.2] index into the contours list for robust
                # polyline resolution in Observation2D.__init__
                "_contour_idx": c_idx,
                "is_boundary": True,
                "sample_xy": (c_int_x, c_int_y),
            })

        all_regions = hypercolumn_regions + contour_regions

        # 4. Gabor & Retinex sampling across all anchors
        # Per-region response dictionaries (rich mode only). Contours, the
        # shock skeleton and the aspect descriptor do not read these.
        if rich:
            # [Audit] the summed V1 energy map of the corrected frame is
            # computed ONCE for the whole region loop (it is the same
            # corrected_rgb every content_window_at below reads); the
            # per-node radius probe reuses it instead of recomputing
            # the bank per region.
            for r in all_regions:
                # [M57 / 3.10] THE WINDOW IS THE NODE'S OWN MEASUREMENT, NOT A CONSTANT BOX.
                # A content node carries the window its own multi-scale energy measured
                # (`content_window_at`); a contour carries one anchored at its sub-pixel sample
                # point, with the content's own radius.  The old rule was
                # `min(max(TEXTURE_MIN_WINDOW, radius_px), 32)` -- a box that was EITHER the
                # 8-px constant OR the region's radius clipped at 32 px, on every anchor.
                if r.get("is_boundary", False):
                    cx = int(np.clip(round(float(r["centroid"][0])), 0, w - 1))
                    cy = int(np.clip(round(float(r["centroid"][1])), 0, h - 1))
                    y0, y1, x0, x1 = content_window_at(
                        corrected_rgb, float(r["centroid"][0]), float(r["centroid"][1]),
                        float(r["radius_px"]), is_boundary=True,
                        energy_map=_energy_corr)
                elif r.get("content_window") is not None:
                    y0, y1, x0, x1 = r["content_window"]
                    cx = int(np.clip(round(float(r["centroid"][0])), 0, w - 1))
                    cy = int(np.clip(round(float(r["centroid"][1])), 0, h - 1))
                else:
                    cx = int(np.clip(round(float(r["centroid"][0])), 0, w - 1))
                    cy = int(np.clip(round(float(r["centroid"][1])), 0, h - 1))
                    y0, y1, x0, x1 = content_window_at(
                        corrected_rgb, float(r["centroid"][0]), float(r["centroid"][1]),
                        float(r["radius_px"]), energy_map=_energy_corr)

                window_slice = complex_[:, :, y0:y1, x0:x1]
                r["interior_variance"] = float(np.var(window_slice)) if window_slice.size > 0 else 0.0
                r["coarseness"] = _compute_coarseness(window_slice)
                #: [Part 4] r["regularity"] deleted with
                #: rich._regularity_periodicity (L5c).
                r["gabor_complex"] = window_slice.mean(axis=(2, 3)).astype(np.float32) if window_slice.size > 0 else np.zeros((len(bank.theta), len(bank.sf)), dtype=np.float32)

                # [FIX-6/FF-14.2] per-pixel planes (simple/phase) sample
                # at the contour's ARC-LENGTH MIDPOINT for boundary
                # regions, not the interior centroid pixel: for a curved
                # or closed contour the centroid can sit off-contour
                # entirely (a ring's centre is background), so the old
                # (cy, cx) read described the hole, not the contour.
                # [A4/FF-6] shared midpoint sampler; simple cells are
                # the LUMINANCE planes (simple_lum), not the
                # chromatically merged `simple` (rebound under
                # CHROMATIC_ORIENTED_BANK -- rg/by must not leak
                # into the ON/OFF simple store).
                _sx, _sy = _boundary_sample_xy(r, h, w)
                r["gabor_simple"] = (simple_lum if simple_lum is not None else simple)[:, :, :, _sy, _sx].copy()
                r["gabor_phase"] = phase[:, :, _sy, _sx].copy()
                r["gabor_complex_pooled"] = complex_pooled[:, :, y0:y1, x0:x1].mean(axis=(2, 3)).astype(np.float32) if window_slice.size > 0 else np.zeros_like(r["gabor_complex"])
                r["gabor_complex_on"] = _on_resp["complex"][:, :, y0:y1, x0:x1].mean(axis=(2, 3)).astype(np.float32) if window_slice.size > 0 else np.zeros_like(r["gabor_complex"])
                r["gabor_complex_off"] = _off_resp["complex"][:, :, y0:y1, x0:x1].mean(axis=(2, 3)).astype(np.float32) if window_slice.size > 0 else np.zeros_like(r["gabor_complex"])
                # [O3] WINDOW STATISTICS, NOT ONE PIXEL PER REGION.
                #
                # These planes used to be read at the single pixel nearest the
                # region's centroid. A pixel is a sample of noise -- a texture
                # grain, a highlight, an anti-aliasing step -- so two regions
                # with the SAME material could be described by opposite
                # samples, and a region straddling a boundary by whichever
                # side its centroid happened to land on. Every material plane
                # is now the statistic of the region's OWN window. Phase and
                # hue are circular, so they take a circular mean (a linear
                # mean of angles is meaningless); the rest take a mean.
                r["gabor_phase_on"] = _window_circular_mean_channels(
                    _on_resp["phase"], y0, y1, x0, x1)
                r["gabor_phase_off"] = _window_circular_mean_channels(
                    _off_resp["phase"], y0, y1, x0, x1)
                _opp_mean = [
                    _window_mean(opponent[..., _k], y0, y1, x0, x1)
                    for _k in range(3)]
                r["opponent"] = np.asarray(
                    [float(opponent[cy, cx, _k]) if _opp_mean[_k] is None
                     else _opp_mean[_k] for _k in range(3)], dtype=np.float32)
                _ret = [
                    _window_mean(retinex_res["lum_comp"], y0, y1, x0, x1),
                    _window_mean(retinex_res["rg_comp"], y0, y1, x0, x1),
                    _window_mean(retinex_res["by_comp"], y0, y1, x0, x1),
                    _window_mean(retinex_res["sat_norm"], y0, y1, x0, x1),
                    _window_circular_mean(retinex_res["hue"], y0, y1, x0, x1,
                                        weights=retinex_res["sat_norm"],
                                        min_mean_weight=(
                                            P.COLOR_ACHROMATIC_EPS
                                            / P.COLOR_SAT_SCALE)),
                ]
                _ret_point = (
                    float(retinex_res["lum_comp"][cy, cx]),
                    float(retinex_res["rg_comp"][cy, cx]),
                    float(retinex_res["by_comp"][cy, cx]),
                    float(retinex_res["sat_norm"][cy, cx]),
                    float(retinex_res["hue"][cy, cx]),
                )
                # [A7/FF-22a] hue (slot 4) PRESERVES the circular-mean
                # abstention: _ret[4] is None for achromatic windows,
                # and the point fallback would fabricate atan2(noise)
                # hue.  Slots 0-3 keep the point fallback (consumers
                # require floats there -- see base._run_color).
                r["opponent_retinex"] = tuple(
                    (None if _ret[4] is None else float(_ret[4])) if _k == 4
                    else (_ret_point[_k] if _ret[_k] is None
                          else float(_ret[_k]))
                    for _k in range(5))
                _corr = [
                    _window_mean(corrected_opp[..., _k], y0, y1, x0, x1)
                    for _k in range(3)]
                r["corrected_opponent"] = np.asarray(
                    [float(corrected_opp[cy, cx, _k]) if _corr[_k] is None
                     else _corr[_k] for _k in range(3)], dtype=np.float32)
                _rgb_mean = [
                    _window_mean(corrected_rgb[..., _k], y0, y1, x0, x1)
                    for _k in range(3)]
                r["corrected_rgb"] = np.asarray(
                    [float(corrected_rgb[cy, cx, _k]) if _rgb_mean[_k] is None
                     else _rgb_mean[_k] for _k in range(3)], dtype=np.float32)
                _rgc = _window_mean(rg_contrast, y0, y1, x0, x1)
                _byc = _window_mean(by_contrast, y0, y1, x0, x1)
                r["rg_contrast"] = (float(rg_contrast[cy, cx])
                                    if _rgc is None else float(_rgc))
                r["by_contrast"] = (float(by_contrast[cy, cx])
                                    if _byc is None else float(_byc))
                r["local_edge"] = _local_edge_at(lum, cy, cx)

                # Skip B1/B4 for thin contours
                # [M57 / 3.10] THE GRID-ONLY GATE IS GONE.  B1/B4 were skipped for every
                # boundary region (`not r.get("is_boundary")`), so the structure the contour
                # tracer found carried NO texture and NO ON/OFF population at all -- and since
                # every non-boundary region was a lattice cell, the populations were measured
                # exclusively where the frame put a box.  A content node is measured wherever it
                # is; a boundary region is measured on the window anchored at its own sample.
                if _lum_resp_b1 is not None:
                    _sig_b1, _pop_b1, _st_b1 = b1_region_signature(
                        bank, _lum_resp_b1, _on_resp_b1, _off_resp_b1,
                        y0, y1, x0, x1, lum, _on_img, _off_img,
                        cy, cx, r["radius_px"]
                    )
                    r["b1_sig"] = _sig_b1
                    r["b1_population"] = _pop_b1
                    r["b1_class"] = b1_class_name(len(bank.theta), len(bank.sf))
                    r["b1_stats"] = _st_b1

                    b4_register(bank)
                    _win_b4 = lum[y0:y1, x0:x1]
                    _lum_mean_b4 = float(_win_b4.mean()) if _win_b4.size else 0.0
                    _sig_b4 = compute_texture_rich(
                        _lum_resp_b1["complex_local"],
                        bank.theta, bank.sf,
                        _lum_mean_b4,
                        y0, y1, x0, x1,
                    )
                    _cls_b4 = b4_class_name(len(bank.theta), len(bank.sf))
                    # [O3] The graded population is the window's own
                    # DISTRIBUTION over (theta, sf); without it the class
                    # compared only per-cell scalars measured on the window
                    # mean, so two different materials with the same mean
                    # were indistinguishable.  Empty when the window has no
                    # energy (no fabricated uniform distribution).
                    # [M57 / 3.10] weighted toward the node's own sub-pixel position: a window
                    # that spans a boundary would otherwise report the mean of two materials as
                    # one material
                    _pop_b4 = texture_rich_population(
                        _lum_resp_b1["complex_local"], y0, y1, x0, x1,
                        centre=(float(r["centroid"][0]), float(r["centroid"][1])))
                    r["b4_sig"] = TypedSignature(
                        kind="CANONICAL",
                        class_=_cls_b4,
                        relation="SECOND_ORDER_STATS",
                        quantized=_sig_b4,
                        population=_pop_b4,
                    )
                    r["b4_class"] = _cls_b4
        elif bool(getattr(P, "OBSERVATION_RETINEX_ON_SPARSE", False)):
            # [M53 / C2, D7] Attach already-computed opponent retinex channels on rich=False
            # so Color nodes emit real opponent populations instead of COLOR_LEGACY with population=().
            for r in all_regions:
                cx = int(round(clamp(r["centroid"][0], 0, w - 1)))
                cy = int(round(clamp(r["centroid"][1], 0, h - 1)))
                # [Audit] rich=False honours the node's own measured
                # content window when it has one (content nodes carry
                # it from content_anchored_points); the fixed win box
                # is only the fallback for anchors that measured none.
                _cw = r.get("content_window")
                if _cw is not None:
                    y0, y1, x0, x1 = (int(_cw[0]), int(_cw[1]),
                                      int(_cw[2]), int(_cw[3]))
                else:
                    win = min(max(P.TEXTURE_MIN_WINDOW, int(r["radius_px"])), 32)
                    y0, y1 = max(0, cy - win), min(h, cy + win + 1)
                    x0, x1 = max(0, cx - win), min(w, cx + win + 1)
                _ret = [
                    _window_mean(retinex_res["lum_comp"], y0, y1, x0, x1),
                    _window_mean(retinex_res["rg_comp"], y0, y1, x0, x1),
                    _window_mean(retinex_res["by_comp"], y0, y1, x0, x1),
                    _window_mean(retinex_res["sat_norm"], y0, y1, x0, x1),
                    _window_circular_mean(retinex_res["hue"], y0, y1, x0, x1,
                                        weights=retinex_res["sat_norm"],
                                        min_mean_weight=(
                                            P.COLOR_ACHROMATIC_EPS
                                            / P.COLOR_SAT_SCALE)),
                ]
                _ret_point = (
                    float(retinex_res["lum_comp"][cy, cx]),
                    float(retinex_res["rg_comp"][cy, cx]),
                    float(retinex_res["by_comp"][cy, cx]),
                    float(retinex_res["sat_norm"][cy, cx]),
                    float(retinex_res["hue"][cy, cx]),
                )
                # [A7/FF-22a] hue (slot 4) PRESERVES the circular-mean
                # abstention: _ret[4] is None for achromatic windows,
                # and the point fallback would fabricate atan2(noise)
                # hue.  Slots 0-3 keep the point fallback (consumers
                # require floats there -- see base._run_color).
                r["opponent_retinex"] = tuple(
                    (None if _ret[4] is None else float(_ret[4])) if _k == 4
                    else (_ret_point[_k] if _ret[_k] is None
                          else float(_ret[_k]))
                    for _k in range(5))

        # [M60 / AUDIT A2] LIGHTWEIGHT PER-ANCHOR QUADRATURE ON rich=False.
        #
        # `get_gabor_responses` returns None when a region has no "gabor_simple"
        # key, and only the RICH path ever wrote one. So on the real (rich=False)
        # pass the Orientation lens never entered its Gabor branch at all, fell
        # back to the geometry path, and that path was gated on the placeholder
        # constants this mission just removed -- emitting 0 Orientation nodes on 7
        # of 8 DEV views. Orientation, OrientationPol, the contour tier and the
        # junction tier starve from that one absence.
        #
        # The full-resolution quadrature is ALREADY COMPUTED above (`simple_lum`,
        # `complex_`, `phase`); attaching a per-anchor sample of it costs a copy of
        # one (n_theta, n_sf) slice per region and no convolution at all. This is
        # a MEASUREMENT where there was previously an absence, not a fabrication.
        if all_regions and simple_lum is not None and complex_ is not None:
            # simple_lum is (n_theta, n_sf, 2, H, W); complex_/phase are
            # (n_theta, n_sf, H, W).
            _n_theta, _n_sf = complex_.shape[0], complex_.shape[1]
            # [A6/FF-13] _energy_corr is the shared map computed
            # above (no second bank here).
            # [A4/FF-6] SAME sampling/windowing as the rich path:
            # arc-length midpoint for boundary regions (not the
            # off-contour centroid of a ring) and content_window_at /
            # the node's own content_window -- the fixed
            # min(max(8, radius), 32) box is gone.
            for r in all_regions:
                if "gabor_simple" in r:
                    continue
                _cw = r.get("content_window")
                if _cw is not None:
                    _y0, _y1, _x0, _x1 = (int(_cw[0]), int(_cw[1]),
                                          int(_cw[2]), int(_cw[3]))
                else:
                    _y0, _y1, _x0, _x1 = content_window_at(
                        corrected_rgb, float(r["centroid"][0]),
                        float(r["centroid"][1]), float(r["radius_px"]),
                        is_boundary=bool(r.get("is_boundary", False)),
                        energy_map=_energy_corr)
                _slice = complex_[:, :, _y0:_y1, _x0:_x1]
                _sx, _sy = _boundary_sample_xy(r, h, w)
                r["gabor_simple"] = simple_lum[:, :, :, _sy, _sx].copy()
                r["gabor_phase"] = phase[:, :, _sy, _sx].copy()
                r["gabor_complex"] = (
                    _slice.mean(axis=(2, 3)).astype(np.float32)
                    if _slice.size > 0
                    else np.zeros((_n_theta, _n_sf), dtype=np.float32))
                # the sparse path has no divisively pooled variant; alias it so the
                # key exists and no consumer distinguishes "absent" from "unpooled"
                r["gabor_complex_pooled"] = r["gabor_complex"]

        # Macro envelope normalization
        if all_regions:
            all_cx = [r["centroid"][0] for r in all_regions]
            all_cy = [r["centroid"][1] for r in all_regions]
            env_cx = (min(all_cx) + max(all_cx)) / 2.0
            env_cy = (min(all_cy) + max(all_cy)) / 2.0
            env_ext = max(max(all_cx) - min(all_cx), max(all_cy) - min(all_cy), 1.0)
            for r in all_regions:
                r["rel_x"] = clamp((r["centroid"][0] - env_cx) / env_ext + 0.5, 0.0, 1.0)
                r["rel_y"] = clamp((r["centroid"][1] - env_cy) / env_ext + 0.5, 0.0, 1.0)

        for r in all_regions:
            r["chain_id"] = None
            r["chain_pos_start"] = 0.0
            r["chain_pos_end"] = 1.0

        obj = cls(all_regions, (h, w), contours=contours)
        obj._raw_image = raw_image
        obj.image_u8 = _image_u8  # [D5/FF-14.3] canonical uint8 frame
        # [M60 / AUDIT A1] The V1 triple travels WITH the observation.
        #
        # The module-level `_V1_RESPONSE_CACHE` is a one-entry dict that clears
        # itself on every write. The settle loop builds a throwaway coarse
        # observation via `obs.at_scale(...)` after this full-resolution triple
        # was cached, and that second from_image() evicts it -- so PeakLens missed
        # the cache and recomputed LUMINANCE-ONLY, making CONTOUR_PEAK,
        # PEAK_CHAIN, BorderOwnership, Corner and RegionShape chroma-blind on
        # every view despite CHROMATIC_ORIENTED_BANK=True. An object attribute
        # cannot be evicted by another object's constructor.
        obj._v1_triple = (simple_lum, complex_, phase)
        obj._v1_fe_scale = _fe_scale
        # [M60 / AUDIT A1] so `downsample_observation` can keep the mode.
        obj._rich_mode = bool(rich)
        obj._lum_adapted = lum
        obj._gabor_complex = complex_
        obj._gabor_thetas = bank.theta
        obj._gabor_sfs = bank.sf
        return obj

    def get_gabor_responses(self, u):
        """Per-region Gabor summary, or None on the region path.

        The data guard (not `hasattr`) is what tells the two paths apart:
        every Observation2D now HAS this method, so the B.7 branch must
        test the return value.
        """
        if 0 <= u < self._N:
            r = self._regions[u]
            if "gabor_simple" not in r:
                return None
            out = {"simple": r["gabor_simple"],
                   "complex": r["gabor_complex"],
                   "phase": r["gabor_phase"],
                   "complex_pooled": r["gabor_complex_pooled"]}
            for _pub, _src in (("complex_on", "gabor_complex_on"),
                               ("complex_off", "gabor_complex_off"),
                               ("phase_on", "gabor_phase_on"),
                               ("phase_off", "gabor_phase_off")):
                if _src in r:
                    out[_pub] = r[_src]
            return out
        return None

    def get_region_centroid_by_anchor(self, u):
        if 0 <= u < self._N:
            return (float(self._regions[u]["centroid"][0]),
                    float(self._regions[u]["centroid"][1]))
        return None

    def get_anchors_within(self, pos, radius):
        """Anchors within `radius` of `pos` (lazily built spatial hash)."""
        sh = getattr(self, "_spatial_hash", None)
        if sh is None:
            sh = SpatialHash(
                {i: (self._regions[i]["centroid"][0],
                     self._regions[i]["centroid"][1])
                 for i in range(self._N)},
                cell_size=max(P.SPATIAL_CELL_MIN, 1.0),
            )
            self._spatial_hash = sh
        return [a for a, _ in sh.neighbors(pos, radius)]

    def get_local_edge(self, u):
        if 0 <= u < self._N and "local_edge" in self._regions[u]:
            return self._regions[u]["local_edge"]
        return None

    def get_coarseness(self, u):
        if 0 <= u < self._N and "coarseness" in self._regions[u]:
            return float(self._regions[u]["coarseness"])
        return 0.0

    def get_opponent_channels(self, u):
        if 0 <= u < self._N:
            r = self._regions[u]
            if "opponent_retinex" in r:
                return r["opponent_retinex"]
            if "corrected_opponent" in r:
                co = r["corrected_opponent"]
                return (float(co[1]), float(co[2]), float(co[0]),
                        float(max(r["rg_contrast"], r["by_contrast"])))
        return None

    def get_anchor_opponent(self, u):
        return self.get_opponent_channels(u)

    @property
    def image_shape(self):
        return (self._h, self._w)

    def at_scale(self, level):
        """Downsampled view of this observation (raw-image path only)."""
        return downsample_observation(self, level)

def downsample_observation(obs, level):
    if not isinstance(obs, Observation2D):
        return obs
    if level == 0:
        return obs
    if getattr(obs, "_raw_image", None) is None:
        return obs
    factor = 2 ** level
    h, w = obs.image_shape
    nh = max(P.MIN_PYRAMID_DIM, h // factor)
    nw = max(P.MIN_PYRAMID_DIM, w // factor)
    small = _bilinear_resize(obs._raw_image, nh, nw)
    return Observation2D.from_image(
        small,
        # [M60 / AUDIT A1] PROPAGATE THE MODE. This call used to default to
        # rich=True, so the settle loop's throwaway coarse pass built a RICH
        # observation (and therefore a whole expensive response set) that the run
        # never used, and -- via the one-entry V1 cache -- evicted the real
        # full-resolution triple on its way out. Carrying the parent's mode makes
        # the coarse pass cheap AND stops it disturbing the full-res entry.
        rich=bool(getattr(obs, "_rich_mode", True)),
    )

def _bilinear_resize(img, nh, nw):
    from scipy.ndimage import zoom
    if img.ndim == 3:
        return zoom(img, (nh / img.shape[0], nw / img.shape[1], 1), order=1)
    return zoom(img, (nh / img.shape[0], nw / img.shape[1]), order=1)


```

### `fixed_features/peak_lens.py:1-148`

```python
"""V1 peak lens. Owns the contour-field cache and emits CONTOUR_PEAK only.

Peak i in the field's original order has anchor PEAK_ANCHOR_BASE + i. The
field's order is never re-sorted when allocating anchors: chain membership
indexes that same list. Position is stored outside the arity-8 signature.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import contracts._text as P
from contracts.types import Detection
from contours_ownership.contour_field import field_from_luminance, field_fingerprint
from contours_ownership.contour_peak import peaks_to_contour_peak_detections
from fixed_features.derived_base import HigherLens


def _field_key(lum: np.ndarray, v1_triple: Any = None) -> Tuple:
    """(shape, content hash, parameter fingerprint) for the field cache.

    [BUG-03 / A6] The observation-attached cache must not hand a grayscale run
    the field built from a colour run (or vice versa), so the key folds in the
    exact input luminance, not just observation identity.
    [A7/FF-22a] the V1 triple joins the key (identity + shapes): the
    field keeps the triple's chromatic max-combine, so a cache built
    from a luminance-only triple must not serve a chromatic-triple
    caller (or vice versa) on the same luminance bytes.
    """
    h = hashlib.blake2b(np.ascontiguousarray(lum).tobytes(), digest_size=16).digest()
    _tfp = None
    if v1_triple is not None:
        try:
            _tfp = (id(v1_triple),
                    tuple(np.asarray(_t).shape for _t in v1_triple))
        except (TypeError, AttributeError, ValueError):  # [C2/FF-21] shape reads on the triple
            _tfp = (id(v1_triple), None)
    return (lum.shape, h, field_fingerprint(), _tfp)


def sfs_for_observation(observation: Any,
                        lum_shape: Any = None) -> Optional[np.ndarray]:
    """[A4] Spatial frequencies for a lens, from cached observation state.

    SurfaceLens/TextureBoundaryLens used to call field_from_luminance
    (a full field pass) just to read ``sfs``.  Read the observation's
    cached contour field first, then its Gabor bank sfs; as a last
    resort replicate contour_field's own geomspace ladder exactly
    (same constants and front_end_scale), so values are unchanged.
    """
    f = getattr(observation, "_contour_field_cache", None) \
        if observation is not None else None
    if isinstance(f, dict) and f.get("sfs") is not None:
        return np.asarray(f["sfs"], dtype=np.float64)
    sfs = getattr(observation, "_gabor_sfs", None) \
        if observation is not None else None
    if sfs is not None:
        return np.asarray(sfs, dtype=np.float64)
    from contours_ownership import contour_field as _cf

    scale = 1.0
    if lum_shape is not None:
        scale = float(_cf.front_end_scale(int(lum_shape[0]),
                                          int(lum_shape[1])))
    return np.geomspace(
        _cf._GABOR_SF_MIN / max(scale, 1e-6),
        _cf._GABOR_SF_MAX / max(scale, 1e-6),
        _cf._GABOR_N_SF).astype(np.float64)


def field_for_observation(observation: Any, luminance: Any = None) -> Optional[Dict]:
    """Share one field per observation between V1 PeakLens and V2 ChainLens."""
    cached = None
    if observation is not None:
        c = getattr(observation, "_contour_field_cache", None)
        if isinstance(c, dict) and "peaks" in c and "endstop" in c:
            cached = c
    if luminance is None and observation is not None:
        getter = getattr(observation, "get_luminance", None)
        if callable(getter):
            luminance = getter()
    lum = None
    if luminance is not None:
        arr = np.asarray(luminance)
        # [A7/FF-22a] uint8 frames scale to [0, 1] HERE, once: the
        # 2-D path below used to astype(float32) the raw 0..255
        # values (a differently-scaled field), and float [0, 1]
        # arrays are NOT touched (no max-based guessing).
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        if arr.ndim == 3:
            from fixed_features.filters import luminance_adapt, opponent_channels
            arr = luminance_adapt(opponent_channels(arr.astype(np.float32))[..., 0])
        if arr.ndim == 2:
            lum = arr.astype(np.float32, copy=False)
    _triple_pre = getattr(observation, "_v1_triple", None) \
        if observation is not None else None
    key = _field_key(lum, _triple_pre) if lum is not None else None
    if cached is not None:
        cached_key = getattr(observation, "_contour_field_cache_key", None)
        # No key available (no luminance): trust the observation-scoped cache.
        if key is None or cached_key == key:
            return cached
    if lum is None:
        return None
    # [M60 / AUDIT A1] Pass the observation's own V1 triple so the field keeps the
    # chromatic max-combine instead of recomputing luminance-only after the
    # one-entry cache was evicted by the settle loop's coarse pass.
    _triple = getattr(observation, "_v1_triple", None) if observation is not None else None
    field = field_from_luminance(lum, v1_triple=_triple)
    if observation is not None:
        try:
            observation._contour_field_cache = field
            if key is not None:
                observation._contour_field_cache_key = key
        except (AttributeError, TypeError):
            pass
    return field


class PeakLens(HigherLens):
    """First-stage peak detections; chain formation belongs exclusively to V2."""

    def step(
        self, t: int, concept_graph: Any, sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0, envelope_mask: Any = None,
        observation: Any = None, luminance: Any = None, **kwargs: Any,
    ) -> List[Detection]:
        field = field_for_observation(observation, luminance)
        if field is None:
            return []
        peaks = field.get("peaks") or []
        if len(peaks) >= int(P.CHAIN_ANCHOR_OFFSET):
            raise ValueError("peak count collides with chain anchor range")
        # The adapter uses the field's exact list order when index-addressing.
        next_index = iter(range(len(peaks)))
        def allocate(y: int, x: int) -> int:
            return int(P.PEAK_ANCHOR_BASE) + next(next_index)
        out = peaks_to_contour_peak_detections(
            peaks, allocate, anchor_positions, extraction_scale,
            preserve_input_order=True, t=t,
        )
        self._emitted_total += len(out)
        return out

```

### `fixed_features/recipe.py:1-64`

```python
"""Default switches for the graph writer, shared across image entry points."""
import os

GRAPH_RECIPE = {
    "FE_KEYPOINTS": True,
    "FE_PLACE_LAYER": True,
    "FE_SUBPIXEL_PEAK_POS": True,
    "FE_SUBPIXEL_GABOR_ANCHOR": True,
    "KP_GRADED_SIMILARITY": True,
}
RECIPE_EXTRA = {"KP_GRADED_POPULATION": True}
RECIPE_KEYPOINT_CLASS = "wide"

_RECIPE_COOKED = False


def _text_init_default(name: str):
    """The value contracts._text assigned at import -- anything else
    present at first ensure_recipe() time is an explicit harness
    override.  [R3] Read from _text's import-time snapshot
    (_INIT_FLAG_VALUES) when available: the env pattern is not
    uniform (default-True flags and float flags exist), so
    re-deriving from os.environ guesses wrong on such keys.  The env
    recomputation remains only as a fallback for names the snapshot
    does not carry (non-bool flags)."""
    import contracts._text as P
    snap = getattr(P, "_INIT_FLAG_VALUES", None)
    if snap is not None and name in snap:
        return snap[name]
    if name == "FE_SUBPIXEL_PEAK_POS":
        return False
    return os.environ.get(name, "0") != "0"


def apply_recipe(force: bool = True) -> None:
    """Set and register perception defaults, without setting matcher flags.

    [A3] force=False (the ensure_recipe path) preserves any recipe key
    a harness explicitly overrode before the first ensure: key_for()
    calls ensure_recipe(), which previously clobbered such overrides
    silently whenever _RECIPE_COOKED was still False."""
    import contracts._text as P
    import contracts.keypoint_classes as KPC

    global _RECIPE_COOKED
    for name, value in (GRAPH_RECIPE | RECIPE_EXTRA).items():
        if not force and getattr(P, name, None) != _text_init_default(name):
            continue
        setattr(P, name, value)
    #: [R3] force=False must not clobber an explicit KPC variant
    #: registration: once any variant (key != "population") is in
    #: REGISTRATIONS the harness owns that choice.  Population install
    #: is orthogonal and idempotent, so it always runs.
    if force or not any(k != "population" for k in KPC.REGISTRATIONS):
        KPC.unregister()
        KPC.register(RECIPE_KEYPOINT_CLASS)
    KPC.register_population()
    _RECIPE_COOKED = True


def ensure_recipe() -> None:
    """Initialize once; do not overwrite a harness's subsequent overrides."""
    if not _RECIPE_COOKED:
        apply_recipe(force=False)

```
