"""Object frame + anchor selection for the place map (extracted Step 3).

Verbatim move from matching/m70/placemap.py: object frame,
figure-weight frame, ``active_anchors`` and coverage/gate helpers.
(The b2_proposers frame-exclusion lives in build_place_map, which
stays in the placemap.py facade.)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES, Place, PlaceMap, PlaceReadouts
from channels_placemap.placemap_v2_precompute import TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, COUNT_VARIATION_MAX, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SECTOR_CENTERS, RING_RADII, BOUNDARY_DIM, COLOUR_DIM, SURFACE_DIM, STRUCTURE_DIM, SMOOTH_SIGMA_FRAC, RADIAL_R_NORM_MAX, POLARITY_COHERENCE_MIN, RADIAL_BLEND_LO, RADIAL_BLEND_HI, CURVATURE_COHERENCE_MIN, CURVATURE_GRAD_MIN, RGH_FLOOR, ISOTROPY_SHRINK, ORIENT_BINS, _FAMILY_BY_CLASS, _FAMILY_PRIORITY
from channels_placemap.placemap_v2_precompute import FIGURE_BORDER_DELTA_E, FIGURE_BORDER_FRAC, FIGURE_BORDER_INLIER_FRAC, FIGURE_PIXEL_EPS, FIGURE_PIXEL_MIN_COUNT, FIGURE_RAMP_LO, FIGURE_RAMP_MIN_HI, GRID_MAX_NODES, GRID_SCALE_INDEX, GRID_SITE_FACTOR, _rgb_to_lab, _rgb01, _illuminant_valid_mask, _uniform_border_stats, _border_inlier_frac, _border_mask
from channels_placemap.placemap_readouts import _sample


def figure_weight_map(img: np.ndarray, prev_uniform: bool = None
                      ) -> Tuple[np.ndarray, bool]:
    """Return ``(weight_map, uniform_border)`` for one RGB view.

    The backdrop colour is the per-channel Lab median of the frame border.
    The border must be UNIFORM (>= 90% of its pixels within 16 delta-E of that
    median) before any background colour is trusted.  On a uniform border the
    map is a soft ramp in [0, 1] on Lab distance from the backdrop: 0 = the
    backdrop itself, 1 = clearly different (figure/interior).  On a cluttered
    or non-uniform border the map is all ones (abstain, weight == 1.0).

    [Commit D/F24] GREY-BACKDROP ASSUMPTION (documented, gated): the
    frame border is assumed to be BACKDROP.  If the object touches
    every border, the median describes the object and the ramp is
    meaningless -- the uniformity gate is the only guard, and it
    abstains (cluttered) when the border is not one colour.  Views
    violating the assumption (object filling the frame) degrade to
    the cluttered path by design.
    [Commit D/F24] ``prev_uniform`` (tracked lane only): HYSTERESIS --
    when the border inlier fraction is within +/-0.05 of the 0.90
    threshold, the previous verdict is kept instead of flip-flopping
    frame to frame (which toggled colour_constancy + figure weighting
    on borderline views).  ``None`` (fresh builds) = no hysteresis.
    """
    rgb = np.asarray(img)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h < 4 or w < 4:
        return np.ones((h, w), dtype=np.float64), False
    L, A, B = _rgb_to_lab(rgb)
    #: [Remediation R3/F6] SAME measurable-pixel restriction as
    #: colour_fields' gate fallback: clipped/shadow border pixels
    #: cannot swing the uniform verdict (one gate per view, F6).
    from fixed_features.filters import srgb_to_linear as _s2l
    _valid = _illuminant_valid_mask(_s2l(_rgb01(rgb)))
    _inl, mL, mA, mB = _border_inlier_frac(L, A, B, _border_mask(h, w),
                                           valid=_valid)
    uniform = bool(_inl >= FIGURE_BORDER_INLIER_FRAC)
    if prev_uniform is not None and abs(_inl - FIGURE_BORDER_INLIER_FRAC) < 0.05:
        uniform = bool(prev_uniform)
    if not uniform:
        return np.ones((h, w), dtype=np.float64), False
    d = np.sqrt((L - mL) ** 2 + (A - mA) ** 2 + (B - mB) ** 2)
    p995 = float(np.percentile(d, 99.5)) if d.size else 0.0
    hi = max(FIGURE_RAMP_MIN_HI, 0.6 * p995)
    ramp = np.clip((d - FIGURE_RAMP_LO) / max(hi - FIGURE_RAMP_LO, 1e-6),
                   0.0, 1.0)
    return ramp, True


def _pixel_figure_frame(img: np.ndarray, fig_map: np.ndarray,
                        uniform_border: bool,
                        region: Optional[Sequence[float]] = None
                        ) -> Optional[Tuple[np.ndarray, float, float, float]]:
    """[Build C1] Rotation- and brightness-stable frame from figure pixels.

    On a uniform-border view the soft figure map is defined over PIXELS, not
    over the (view-dependent) graph anchor cloud: a 90 deg turn or a 0.7x
    dim maps the pixel population exactly, so the weighted centroid, weighted
    p90 radius and weighted moment principal axis are invariant.  Returns
    ``(centroid, extent, core_radius, seed_orientation)`` or ``None`` when the
    border abstains, the figure mass is empty, or too few pixels carry mass
    (callers then fall back to the anchor-cloud frame).
    """
    if not uniform_border:
        return None
    fw = np.asarray(fig_map, dtype=np.float64)
    if fw.ndim != 2 or fw.size == 0:
        return None
    ys, xs = np.nonzero(fw > FIGURE_PIXEL_EPS)
    if len(xs) == 0:
        return None
    if region is not None:
        cx, cy, ext = float(region[0]), float(region[1]), float(region[2])
        keep = np.hypot(xs - cx, ys - cy) <= 0.5 * ext
        xs, ys = xs[keep], ys[keep]
        if len(xs) == 0:
            return None
    if len(xs) < FIGURE_PIXEL_MIN_COUNT:
        return None
    ww = fw[ys, xs]
    tot = float(ww.sum())
    if not math.isfinite(tot) or tot <= 1e-12:
        return None
    centroid = np.array([
        float((xs.astype(np.float64) * ww).sum() / tot),
        float((ys.astype(np.float64) * ww).sum() / tot),
    ], dtype=np.float64)
    r = np.hypot(xs - centroid[0], ys - centroid[1])
    order = np.argsort(r, kind="mergesort")
    cum = np.cumsum(ww[order]) / tot
    p90_i = int(np.searchsorted(cum, 0.90))
    p90 = float(r[order[min(p90_i, len(order) - 1)]])
    if not math.isfinite(p90) or p90 <= 0.0:
        return None
    dx = xs.astype(np.float64) - centroid[0]
    dy = ys.astype(np.float64) - centroid[1]
    mu20 = float((ww * dx * dx).sum() / tot)
    mu02 = float((ww * dy * dy).sum() / tot)
    mu11 = float((ww * dx * dy).sum() / tot)
    seed = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02) % math.pi
    extent = max(2.0 * p90, 8.0)
    core_r = p90 * OBJECT_CORE_FRAC
    return centroid, float(extent), float(core_r), float(seed)


def _moment_seed(points: np.ndarray, centroid: np.ndarray) -> float:
    """Moment principal axis (mod pi) of ``points`` around ``centroid``."""
    diffs = np.asarray(points, dtype=np.float64).reshape(-1, 2) - centroid
    mu20 = float(np.mean(diffs[:, 0] ** 2)) if len(diffs) else 0.0
    mu02 = float(np.mean(diffs[:, 1] ** 2)) if len(diffs) else 0.0
    mu11 = float(np.mean(diffs[:, 0] * diffs[:, 1])) if len(diffs) else 0.0
    return 0.5 * math.atan2(2.0 * mu11, mu20 - mu02) % math.pi


def _weighted_object_frame(points: np.ndarray, weights: np.ndarray
                           ) -> Tuple[np.ndarray, float, float]:
    """Weighted analogue of object_frame used for the soft figure frame."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    wts = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(pts) == 0:
        raise ValueError("object_frame needs at least one active anchor")
    wts = np.clip(wts, 0.0, 1.0)
    tot = float(wts.sum())
    if tot <= 1e-9:
        return object_frame(pts)
    c = np.sum(pts * wts[:, None], axis=0) / tot
    r = np.linalg.norm(pts - c, axis=1)
    order = np.argsort(r, kind="mergesort")
    cum = np.cumsum(wts[order]) / tot
    p90_i = int(np.searchsorted(cum, 0.90))
    p90 = float(r[order[min(p90_i, len(order) - 1)]])
    extent = max(2.0 * p90, 8.0)
    return c, extent, p90 * OBJECT_CORE_FRAC


def _place_figure_weight(fig_map: np.ndarray, uniform_border: bool,
                         x: float, y: float, support_r: float,
                         border_own: float = 0.0,
                         interior_map: Optional[np.ndarray] = None,
                         border_own_vec=None, centroid=None) -> float:
    """Soft mean figure map in the Place support disk.

    When the frame backdrop is uniform, the map's disk mean is combined with
    signed border ownership (when a nearby BORDER_OWNERSHIP measurement
    exists) as an interior cue.  A non-uniform border previously abstained
    -> 1.0; [Part 4] the enclosure interior field now unconditionally
    replaces that abstention (verified non-saturating; see
    runner._l8_interior_map): ``enc_disk`` is the interior-map disk mean; a
    strong border-ownership signal (|own| > 0.125) blends it
    70/30 with the ownership term.  [Commit B/F13] missing /
    mismatched / non-finite interior maps now abstain to 0.5 (maximum
    uncertainty) instead of the legacy 1.0 -- 1.0 read as CERTAIN
    figure membership fabricated from no evidence at all.  This touches ONLY
    the returned figure_weight -- never BOUNDARY/SURFACE/STRUCTURE
    descriptors or edge weights.
    """
    if not uniform_border:
        try:
            _imap = (None if interior_map is None
                     else np.asarray(interior_map, float))
        except (TypeError, ValueError):
            _imap = None
        if _imap is None or _imap.shape != np.asarray(fig_map).shape[:2]:
            return 0.5  # [Commit B/F13] abstain uncertain, never certain-figure
        h, w = _imap.shape[:2]
        r = max(1, int(math.ceil(float(support_r))))
        ix = int(round(np.clip(float(x), 0.0, w - 1.0)))
        iy = int(round(np.clip(float(y), 0.0, h - 1.0)))
        x0, x1 = max(0, ix - r), min(w, ix + r + 1)
        y0, y1 = max(0, iy - r), min(h, iy + r + 1)
        if x1 <= x0 or y1 <= y0:
            enc_disk = 0.5  # [Commit B/F13] empty disk: abstain
        else:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            disk = np.hypot(xx - float(x), yy - float(y)) \
                <= max(float(support_r), 1.0)
            vals = _imap[y0:y1, x0:x1][disk]
            enc_disk = float(vals.mean()) if vals.size else 0.5
        # [Audit] a non-finite interior mean (NaN-poisoned map)
        # abstains instead of propagating NaN into figure_weight;
        # a non-finite ownership reads as 0.  [Commit B/F13] the
        # abstention value is 0.5 (uncertain), not legacy 1.0.
        if not math.isfinite(enc_disk):
            return 0.5
        try:
            own = float(np.clip(border_own, -1.0, 1.0))
        except (TypeError, ValueError):
            own = 0.0
        if not math.isfinite(own):
            own = 0.0
        #: [Commit E/F21] chord-geometry ownership: when the owner-
        #: direction VECTOR is available, the scalar (travel-relative
        #: sign, geometrically mushy across fragments) is replaced by
        #: its projection onto the place->centroid direction: owner
        #: pointing centroid-ward = figure side.  Falls back to the
        #: scalar test when no vector/centroid is supplied.
        if border_own_vec is not None and centroid is not None:
            try:
                _vx, _vy = float(border_own_vec[0]), float(border_own_vec[1])
                _dx = float(centroid[0]) - float(x)
                _dy = float(centroid[1]) - float(y)
                _dn = math.hypot(_dx, _dy)
                if _dn > 1e-9 and math.isfinite(_vx) and math.isfinite(_vy):
                    _proj = (_vx * _dx + _vy * _dy) / _dn
                    if abs(_proj) > 0.125:
                        return float(np.clip(
                            0.7 * enc_disk + 0.3 * (0.5 + 0.5 * _proj),
                            0.0, 1.0))
                    return float(np.clip(enc_disk, 0.0, 1.0))
            except (TypeError, ValueError, IndexError):
                pass
        if abs(own) > 0.125:
            return float(np.clip(
                0.7 * enc_disk + 0.3 * (0.5 + 0.5 * own), 0.0, 1.0))
        return float(np.clip(enc_disk, 0.0, 1.0))
    h, w = fig_map.shape[:2]
    r = max(1, int(math.ceil(float(support_r))))
    ix = int(round(np.clip(float(x), 0.0, w - 1.0)))
    iy = int(round(np.clip(float(y), 0.0, h - 1.0)))
    x0, x1 = max(0, ix - r), min(w, ix + r + 1)
    y0, y1 = max(0, iy - r), min(h, iy + r + 1)
    if x1 <= x0 or y1 <= y0:
        #: [Remediation R2] empty disk abstains 0.5 (uncertain), not
        #: the legacy 1.0 "certain figure" -- same F13 contract as
        #: the cluttered branch above.
        base = 0.5
    else:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = np.hypot(xx - float(x), yy - float(y)) <= max(float(support_r), 1.0)
        vals = fig_map[y0:y1, x0:x1][disk]
        base = float(vals.mean()) if vals.size else 0.5
    own = float(np.clip(border_own, -1.0, 1.0))
    #: [Commit E/F21] uniform branch: same vector projection
    #: replacing the travel-relative scalar when available.
    if border_own_vec is not None and centroid is not None:
        try:
            _vx, _vy = float(border_own_vec[0]), float(border_own_vec[1])
            _dx = float(centroid[0]) - float(x)
            _dy = float(centroid[1]) - float(y)
            _dn = math.hypot(_dx, _dy)
            if _dn > 1e-9 and math.isfinite(_vx) and math.isfinite(_vy):
                #: [Remediation R2] clip the projection to [-1, 1]
                #: (a mean of decoded unit-ish vectors can exceed
                #: unit magnitude in projection; the scalar path
                #: above is clipped, so is this one).
                own = float(np.clip((_vx * _dx + _vy * _dy) / _dn,
                                    -1.0, 1.0))
                if not math.isfinite(own):
                    own = float(np.clip(border_own, -1.0, 1.0))
        except (TypeError, ValueError, IndexError):
            pass
    if abs(own) > 1e-9:
        own_w = 0.5 + 0.5 * own
        base = 0.75 * base + 0.25 * own_w
    return float(np.clip(base, 0.0, 1.0))


def _in_region(pts: np.ndarray, region: Optional[Sequence[float]]) -> np.ndarray:
    """Boolean mask of points inside ``region=(cx, cy, extent)``.

    The fovea region is the disk of radius ``extent / 2`` around (cx, cy);
    ``None`` keeps every point.  Works for an (N, 2) array or an empty one.
    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if region is None:
        return np.ones(len(arr), dtype=bool)
    if len(region) != 3:
        raise ValueError("region must be (cx, cy, extent), got %r" % (region,))
    cx, cy, ext = float(region[0]), float(region[1]), float(region[2])
    if not (math.isfinite(cx) and math.isfinite(cy)
            and math.isfinite(ext) and ext > 0.0):
        raise ValueError("region must be finite with extent > 0")
    if not len(arr):
        return np.zeros(0, dtype=bool)
    return np.hypot(arr[:, 0] - cx, arr[:, 1] - cy) <= 0.5 * ext


def object_frame(points: np.ndarray,
                 region: Optional[Sequence[float]] = None
                 ) -> Tuple[np.ndarray, float, float]:
    """(centroid, extent, core_radius) from the ACTIVE anchor cloud.

    Robust and perception-derived: median centre, extent = 2 x p90 radius
    (floor 8 px so a degenerate cloud still has a scale), candidate core =
    p90 radius x OBJECT_CORE_FRAC.  ``region`` (fovea) filters the cloud to
    the ROI BEFORE any statistic -- anchors outside never move the frame.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if region is not None:
        pts = pts[_in_region(pts, region)]
    if len(pts) == 0:
        raise ValueError("object_frame needs at least one active anchor")
    c = np.median(pts, axis=0)
    r = np.linalg.norm(pts - c, axis=1)
    p90 = float(np.percentile(r, 90))
    extent = max(2.0 * p90, 8.0)
    return c, extent, p90 * OBJECT_CORE_FRAC


def _covered_mask(acc_xy: Sequence[Tuple[float, float]], active: np.ndarray,
                  support_r: float) -> np.ndarray:
    if not len(acc_xy) or not len(active):
        return np.zeros(len(active), dtype=bool)
    ax = np.asarray([a[0] for a in acc_xy])
    ay = np.asarray([a[1] for a in acc_xy])
    d = np.min(np.hypot(active[:, None, 0] - ax[None, :],
                        active[:, None, 1] - ay[None, :]), axis=1)
    return d <= support_r


def active_anchors(path: str,
                   region: Optional[Sequence[float]] = None) -> np.ndarray:
    """The coverage population: in-core graph + dense-field anchors (no mask).

    ``region`` (fovea) filters the population exactly as ``build_place_map``
    does, so coverage at a ROI is measured only against in-ROI anchors.
    """
    from fixed_features.frontend import load_view

    view = load_view(path)
    g, field = view.graph, view.fields.dense
    anchors_u = getattr(g.subgraph, "anchor_of_node", {}) or {}
    graph_pts = np.asarray([(float(a[0]), float(a[1]))
                            for a in anchors_u.values()], dtype=np.float64)
    #: [Phase B/Addendum-2] mirror exclude proposals from the frame
    _b2_prop2 = getattr(g, "b2_proposers", None) or {}
    _b2_str2 = {str(k) for k in _b2_prop2}
    if _b2_str2 and len(graph_pts):
        _fm2 = np.array([str(u) not in _b2_str2 for u in anchors_u])
        frame_pts2 = (graph_pts[_fm2] if _fm2.any() else graph_pts)
    else:
        frame_pts2 = graph_pts
    if region is not None:
        if len(graph_pts):
            _inreg = _in_region(graph_pts, region)
            graph_pts = graph_pts[_inreg]
            frame_pts2 = frame_pts2[_in_region(frame_pts2, region)]
            # [Cleanup-3] region may hold ONLY b2_proposers: the
            # frame subset empties while graph_pts survives ->
            # fall back to graph_pts (mirrors the _fm2.any()
            # fallback above and build_place_map), never feed an
            # empty cloud to object_frame (ValueError).
            if not len(frame_pts2):
                frame_pts2 = graph_pts
    #: [Build C1] mirror build_place_map's pixel-level figure frame whenever
    #: the view supplies one, so gate coverage is measured against the same
    #: active core the builder used.
    fig_map, uniform_border = figure_weight_map(view.fields.image)
    pf = _pixel_figure_frame(view.fields.image, fig_map, uniform_border,
                             region=region)
    if pf is not None:
        centroid, _extent, core_r, _seed = pf
    elif uniform_border and len(frame_pts2):
        #: [Audit] mirror build_place_map:992's soft-figure weighted
        #: frame on a uniform border (same fig_map weights), so the
        #: coverage core matches the builder's active core instead of
        #: the unweighted object_frame.
        _fw = np.clip(_sample(fig_map, frame_pts2[:, 0], frame_pts2[:, 1]),
                      0.0, 1.0)
        centroid, _extent, core_r = _weighted_object_frame(frame_pts2, _fw)
    else:
        centroid, _extent, core_r = object_frame(frame_pts2)
    graph_pts = graph_pts[np.linalg.norm(graph_pts - centroid, axis=1)
                          <= core_r]
    dense_pts = np.asarray([(float(n.x), float(n.y))
                            for n in getattr(field, "nodes", ())],
                           dtype=np.float64).reshape(-1, 2)
    if len(dense_pts):
        if region is not None:
            dense_pts = dense_pts[_in_region(dense_pts, region)]
        dense_pts = dense_pts[np.linalg.norm(dense_pts - centroid, axis=1)
                              <= core_r]
    return (np.vstack([graph_pts, dense_pts]) if len(dense_pts) else graph_pts)


def coverage(pm: PlaceMap, anchors: np.ndarray) -> float:
    """Fraction of active anchors within a Place's support disk."""
    if not len(anchors):
        return 1.0
    covered = _covered_mask([(float(p.anchor[0]), float(p.anchor[1]))
                             for p in pm.places], anchors, pm.support_radius)
    return float(covered.mean())


def count_variation(counts: Sequence[int]) -> float:
    """Max deviation from the mean Place count, as a fraction (gate <= 0.20)."""
    if not len(counts):
        raise ValueError("no view counts")
    arr = np.asarray(counts, dtype=np.float64)
    mean = float(arr.mean())
    if mean <= 0.0:
        raise ValueError("mean count must be > 0")
    return float(np.max(np.abs(arr - mean)) / mean)


def map_gates(pm: PlaceMap, anchors: np.ndarray) -> Dict[str, Any]:
    """The Item-2 gate report for one view (coverage, size, dims, frame)."""
    cov = coverage(pm, anchors)
    taus = np.asarray([p.frame_angle for p in pm.places])
    #: [M4] observed dims come from THIS map's readouts (not the contract
    #: dict): a truncated vector is then visible as dims != READOUT_DIMS
    #: instead of being masked by echoing the contract back.
    observed = (dict(pm.readouts[0].dims) if pm.readouts else {})
    expected = (CT.readout_dims_for(CT.descriptor_version_of_readouts(pm.readouts))
                if pm.readouts else READOUT_DIMS)
    return {
        "view_id": pm.view_id,
        "n_places": len(pm.places),
        "coverage": cov,
        "coverage_ok": cov >= COVERAGE_GATE,
        "size_ok": PLACE_MIN <= len(pm.places) <= PLACE_MAX,
        "dims": observed,
        "dims_ok": bool(pm.readouts) and all(r.dims == expected
                                             for r in pm.readouts),
        "frame_directed_ok": bool(np.all((taus >= 0.0) & (taus < TWO_PI))),
    }


