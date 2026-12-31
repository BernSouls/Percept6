### `contours_ownership/contour_structure.py:1-665`

```python
"""perception/contour_structure.py -- contour tracing, structure and lattice
symbols moved VERBATIM from perception/contours.py (ITEM 4 deletion prep,
MOVE ONLY: nothing deleted). perception/contours.py keeps a thin re-export
shim so every existing import path keeps working. Importers per
diagnostics/_item4_symbol_audit.md.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy.ndimage import maximum_filter

import contracts._text as P
from contracts.hashing import (  # noqa: F401
    clamp,
)
from contours_ownership.polar import (  # noqa: F401
    _angle_diff,
    _axial_angle_diff,
    _axial_wrap_sf,
    signed_menger,
)


def _local_edge_at(lum, cy, cx):
    """(contrast, polarity, sharpness, orientation) at one pixel."""
    h, w = lum.shape

    def at(y, x):
        return lum[max(0, min(h - 1, y)), max(0, min(w - 1, x))]

    gx = (at(cy, cx + 1) - at(cy, cx - 1)) * 0.5
    gy = (at(cy + 1, cx) - at(cy - 1, cx)) * 0.5
    contrast = math.sqrt(gx * gx + gy * gy)
    gxx = at(cy, cx + 1) - 2 * at(cy, cx) + at(cy, cx - 1)
    gyy = at(cy + 1, cx) - 2 * at(cy, cx) + at(cy - 1, cx)
    lap = gxx + gyy
    polarity = 1.0 if lap < 0 else -1.0
    sharpness = min(1.0, abs(lap) / (contrast + 1e-6))
    orient = math.atan2(gy, gx) % math.pi
    return (contrast, polarity, sharpness, orient)

def _polyline_arc_length(polyline: List[Tuple[int, int]]) -> float:
    """Sum of consecutive Euclidean step lengths. Diagonals cost √2."""
    if len(polyline) < 2:
        return 0.0
    total = 0.0
    for i in range(len(polyline) - 1):
        dr = polyline[i + 1][0] - polyline[i][0]
        dc = polyline[i + 1][1] - polyline[i][1]
        total += math.sqrt(dr * dr + dc * dc)
    return total

def _tangent_at(
    polyline: List[Tuple[int, int]], at_start: bool, span: int = 3
) -> float:
    """Local tangent (atan2(dr, dc)) at one end of an ordered polyline,
    using up to `span` pixels of local support."""
    n = len(polyline)
    if n < 2:
        return 0.0
    span = max(1, min(span, n - 1))
    if at_start:
        p1, p2 = polyline[0], polyline[span]
    else:
        p1, p2 = polyline[n - 1 - span], polyline[n - 1]
    # Boundary polylines store (x, y), so the image-plane tangent is atan2(dy, dx).
    return math.atan2(p2[1] - p1[1], p2[0] - p1[0])

def _detect_t_junctions(
    regions: List[Dict[str, Any]], *, scale: float = 1.0
) -> List[Tuple[int, int, Tuple[float, float], float]]:
    """[v9] Geometric T-junction detection. Returns
    [(stem_region_idx, top_region_idx, contact_point, confidence)].

    [FIX-6/CO-19] pixel-denominated thresholds (max gap, min foreign arc)
    scale with the front-end scale -- at 512px the old unscaled 6px gap /
    10px arc demanded a far tighter contact than the same physical
    junction at 256px.  Closed stems are skipped: a closed polyline has
    no endpoint, so it cannot terminate on a bar (its "ends" are the
    same point twice)."""
    sc = max(float(scale), 1e-3)
    max_gap = P.T_JUNCTION_MAX_GAP * sc
    min_arc = P.T_JUNCTION_MIN_FOREIGN_ARC * sc
    tjs: List[Tuple[int, int, Tuple[float, float], float]] = []
    for i, r_stem in enumerate(regions):
        poly_stem = r_stem.get("boundary_polyline", [])
        if not poly_stem or len(poly_stem) < 2:
            continue
        if bool(r_stem.get("is_closed", False)) or (
                len(poly_stem) >= 2
                and math.hypot(float(poly_stem[0][0]) - float(poly_stem[-1][0]),
                               float(poly_stem[0][1]) - float(poly_stem[-1][1])) <= 1e-6):
            continue        # closed stem: no endpoint to terminate on a bar
        for is_start in (True, False):
            pt = poly_stem[0] if is_start else poly_stem[-1]
            tan_stem_in = _tangent_at(poly_stem, at_start=is_start)
            tan_stem_out = (tan_stem_in + math.pi) % (2.0 * math.pi)
            for j, r_top in enumerate(regions):
                if i == j:
                    continue
                poly_top = r_top.get("boundary_polyline", [])
                if not poly_top or len(poly_top) < 2:
                    continue
                top_arc = _polyline_arc_length(poly_top)
                if top_arc < min_arc:
                    continue
                best_d = float("inf")
                best_idx = -1
                for k, q in enumerate(poly_top):
                    dd = math.sqrt(
                        (pt[0] - q[0]) ** 2 + (pt[1] - q[1]) ** 2
                    )
                    if dd < best_d:
                        best_d = dd
                        best_idx = k
                if best_d > max_gap:
                    continue
                lo = max(0, best_idx - 3)
                hi = min(len(poly_top) - 1, best_idx + 3)
                if hi - lo < 1:
                    continue
                p_lo, p_hi = poly_top[lo], poly_top[hi]
                tan_top = math.atan2(
                    p_hi[1] - p_lo[1], p_hi[0] - p_lo[0]
                )
                ang = abs(_angle_diff(tan_stem_out, tan_top))
                ang = min(ang, math.pi - ang)
                perp_dev = abs(ang - math.pi / 2.0)
                if perp_dev > P.T_JUNCTION_MAX_PERP_DEV:
                    continue
                gap_conf = 1.0 - best_d / max_gap
                perp_conf = 1.0 - perp_dev / P.T_JUNCTION_MAX_PERP_DEV
                len_conf = min(
                    1.0, top_arc / (2.0 * min_arc)
                )
                confidence = gap_conf * perp_conf * len_conf
                if confidence < P.OCCLUSION_MIN_CONFIDENCE:
                    continue
                contact_pt = (
                    (pt[0] + poly_top[best_idx][0]) / 2.0,
                    (pt[1] + poly_top[best_idx][1]) / 2.0,
                )
                tjs.append((i, j, contact_pt, confidence))
    return tjs

def _detect_vertex_junctions(
    regions: List[Dict[str, Any]], *, scale: float = 1.0
) -> List[Tuple[str, Tuple[float, float], float]]:
    """[Build C1] Geometric 3D-vertex / corner junction detection over the
    observation's own boundary polylines.

    Returns ``[(subtype, contact_point, confidence)]`` with subtype in
    ``{"Y", "L", "ARROW"}``.  Every candidate is read from contour geometry:

    * ``L`` -- one polyline turns sharply with support on both arms, OR two
      contour endpoints meet at a non-collinear angle;
    * ``Y`` -- three contour arms converge at one point with no collinear pair
      and every angular gap <= pi;
    * ``ARROW`` -- three arms converge with one gap > pi (all arms in one
      half-plane, a crow's foot).

    Three-arm clusters with a collinear pair are T-junctions and are left to
    :func:`_detect_t_junctions`.  Coordinates follow the boundary polyline
    convention ``(x, y)``; pixel thresholds scale with the front-end scale.
    """
    sc = max(float(scale), 1e-3)
    span = max(2, int(round(6.0 * sc)))
    join_tol = max(4.0, 10.0 * sc)
    min_arm = max(2.0, 3.0 * sc)
    turn_min = 0.45                      # rad (~26 deg)
    arm_cluster_tol = 0.35               # rad (~20 deg)
    collinear_tol = 0.35                 # rad (~20 deg)
    min_conf = 0.30

    lines: List[Tuple[int, List[Tuple[float, float]], bool]] = []
    for idx, region in enumerate(regions):
        if not isinstance(region, dict):
            continue
        raw = region.get("boundary_polyline")
        if not raw or len(raw) < 4:
            continue
        pts: List[Tuple[float, float]] = []
        for p in raw:
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
        if len(pts) < 4:
            continue
        closed = (math.hypot(pts[0][0] - pts[-1][0],
                             pts[0][1] - pts[-1][1]) <= 1e-6
                  or bool(region.get("is_closed")))
        lines.append((idx, pts, closed))

    cands: List[Tuple[str, float, float, float]] = []   # subtype, x, y, conf

    # 1. Interior sharp bends on each polyline -> L.
    for _idx, pts, _closed in lines:
        n = len(pts)
        if n < 2 * span + 1:
            continue
        for i in range(span, n - span):
            ax = pts[i][0] - pts[i - span][0]
            ay = pts[i][1] - pts[i - span][1]
            bx = pts[i + span][0] - pts[i][0]
            by = pts[i + span][1] - pts[i][1]
            la = math.hypot(ax, ay)
            lb = math.hypot(bx, by)
            if la < min_arm or lb < min_arm:
                continue
            turn = math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by)
            if turn < turn_min:
                continue
            conf = min(1.0, turn / (math.pi / 3.0))
            cands.append(("L", pts[i][0], pts[i][1], float(conf)))

    # 2. Endpoint convergence clusters -> L / Y / ARROW.
    ends: List[Tuple[float, float, float, int]] = []    # x, y, outward ang, line
    arm_span = max(2, min(span, 3))
    for idx, pts, closed in lines:
        if closed:
            continue
        arc = _polyline_arc_length([(int(p[0]), int(p[1])) for p in pts])
        if arc < max(2.0, 4.0 * sc):
            continue
        for at_start in (True, False):
            if at_start:
                p = pts[0]
                q = pts[min(arm_span, len(pts) - 1)]
            else:
                p = pts[-1]
                q = pts[max(0, len(pts) - 1 - arm_span)]
            dx, dy = p[0] - q[0], p[1] - q[1]
            if math.hypot(dx, dy) < 1e-9:
                continue
            # Outward direction: from the contour interior toward the endpoint.
            ang = math.atan2(dy, dx) % (2.0 * math.pi)
            ends.append((float(p[0]), float(p[1]), float(ang), int(idx)))
    ends.sort(key=lambda e: (round(e[0], 6), round(e[1], 6),
                             round(e[2], 6), e[3]))

    m = len(ends)

    # [D3/CO-R13] Seed-anchored clusters: greedy leader clustering in the
    # deterministic endpoint order above.  Each cluster is the endpoints
    # within join_tol OF ITS SEED (the first unassigned endpoint); the
    # emitted contact point is the seed endpoint itself.  The previous
    # union-find single-linkage chained A-B-C into one cluster whenever
    # consecutive endpoints were within tol (A-C arbitrarily far apart),
    # and reported the centroid -- a point no contour actually touches.
    _assigned = [False] * m
    groups: List[List[int]] = []
    for i in range(m):
        if _assigned[i]:
            continue
        _assigned[i] = True
        grp = [i]
        sx0, sy0, _sa, sline = ends[i]
        for j in range(i + 1, m):
            if _assigned[j] or ends[j][3] == sline:
                continue
            if math.hypot(ends[j][0] - sx0, ends[j][1] - sy0) <= join_tol:
                _assigned[j] = True
                grp.append(j)
        groups.append(grp)

    for grp in groups:
        if len(grp) < 2:
            continue
        xs = [ends[k][0] for k in grp]
        ys = [ends[k][1] for k in grp]
        # Contact anchored at the seed endpoint (grp[0] is the seed by
        # construction); compactness below measures distance from it.
        cx = xs[0]
        cy = ys[0]
        # Merge duplicate/parallel arm directions (same side of the point).
        arms: List[float] = []
        for k in grp:
            a = ends[k][2]
            if any(abs(math.atan2(math.sin(a - b), math.cos(a - b)))
                   < arm_cluster_tol for b in arms):
                continue
            arms.append(a)
        n_arms = len(arms)
        if n_arms < 2 or n_arms > 3:
            continue
        arms.sort()
        gaps = [((arms[(i + 1) % n_arms] - arms[i]) % (2.0 * math.pi))
                for i in range(n_arms)]
        mean_d = sum(math.hypot(x - cx, y - cy)
                     for x, y in zip(xs, ys)) / len(grp)
        compact = max(0.0, min(1.0, 1.0 - mean_d / max(join_tol, 1e-9)))
        compact_factor = 0.75 + 0.25 * compact
        if n_arms == 2:
            bend = min(gaps[0], 2.0 * math.pi - gaps[0])
            # Nearly opposite arms are a broken straight continuation, not a vertex.
            if bend > math.pi - collinear_tol:
                continue
            dev = math.pi - bend
            conf = min(1.0, dev / (math.pi / 3.0)) * compact_factor
            if conf >= min_conf:
                cands.append(("L", cx, cy, float(conf)))
        else:  # n_arms == 3
            # A collinear pair is a T-junction (handled by _detect_t_junctions).
            if any(abs(g - math.pi) < collinear_tol for g in gaps):
                continue
            balance = min(gaps) / (2.0 * math.pi / 3.0)
            # [FIX-6/CO-20] balance floor: at balance -> 0 the conf
            # formula gives 0.4 * compact_factor >= 0.4 * 0.75 = 0.30
            # == min_conf -- a degenerate 3-arm cluster (two arms nearly
            # coincident) passed the 3-arm gate for free.  Require the
            # tightest angular gap to span at least a quarter of the
            # ideal 120deg before this counts as a 3-arm vertex.
            if balance < 0.25:
                continue
            conf = min(1.0, 0.4 + 0.6 * balance) * compact_factor
            if max(gaps) > math.pi + collinear_tol:
                subtype = "ARROW"
            else:
                subtype = "Y"
            if conf >= min_conf:
                cands.append((subtype, cx, cy, float(conf)))

    # 3. Deterministic non-maximum suppression (keep highest confidence).
    prio = {"Y": 2, "ARROW": 2, "L": 1}
    cands.sort(key=lambda c: (-round(c[3], 9), -prio.get(c[0], 0),
                              round(c[2], 6), round(c[1], 6), c[0]))
    nms_r = max(2.5, 5.0 * sc)
    kept: List[Tuple[str, Tuple[float, float], float]] = []
    for subtype, x, y, conf in cands:
        if conf < min_conf:
            continue
        if any(math.hypot(x - kx, y - ky) <= nms_r
               for _s, (kx, ky), _c in kept):
            continue
        kept.append((subtype, (float(x), float(y)), float(conf)))
    return kept


def _front_end_scale(h: int, w: int) -> float:
    """Scale of this frame relative to the calibrated reference resolution.

    Pixel-denominated front-end thresholds are multiplied by this factor and
    the Gabor cycles-per-pixel band is divided by it, so the same physical
    tuning holds at any resolution. 1.0 at the 256x256 reference frame, so
    behaviour there is unchanged. See the note on
    P.FRONT_END_REF_DIAGONAL_PX for the A/B/C experiment that motivated this.

    [C1/CO-R6] Delegates to the single definition
    (``contour_field.front_end_scale``); this wrapper re-implemented
    the identical formula (same fallback constant; verified
    numerically equal on every frame size).  Local import keeps the
    module graph acyclic.
    """
    from contours_ownership.contour_field import front_end_scale

    return float(front_end_scale(int(h), int(w)))

def _extract_association_field_contours(
    complex_energy: np.ndarray,
    bank_theta: np.ndarray,
    bank_sf: np.ndarray,
    h: int,
    w: int,
) -> List[Dict[str, Any]]:
    """Extract continuous curvilinear contours from oriented energy via association fields.

    Field, Hayes & Hess (1993): Collinear and co-circular integration along
    the edge tangent ridge (orthogonal to Gabor carrier orientation).

    [Scale-relative] Pixel-denominated constants (sigma_dist, min_length,
    max_seeds, closure distance) are scaled by _front_end_scale(h, w); the
    normalised/angular ones are resolution-independent and left as-is.
    """
    scale = _front_end_scale(h, w)
    min_len = getattr(P, "CONTOUR_MIN_LENGTH", 12) * scale
    s_theta = getattr(P, "CONTOUR_SIGMA_THETA", 0.45)
    s_dist = getattr(P, "CONTOUR_SIGMA_DIST", 3.5) * scale
    p_cos = getattr(P, "CONTOUR_COS_POWER", 2.0)
    s_thresh = getattr(P, "CONTOUR_STRENGTH_THRESHOLD", 0.12)
    max_steps = getattr(P, "CONTOUR_MAX_TRACING_STEPS", 350)
    max_seeds = max(1, int(round(getattr(P, "CONTOUR_MAX_SEEDS", 180) * scale)))

    nt = len(bank_theta)

    # 1. Energy pooling and dominant carrier orientation
    energy_over_sf = complex_energy.max(axis=1)  # (nt, H, W)
    strength_map = energy_over_sf.max(axis=0).astype(np.float64)  # (H, W)
    carrier_idx = np.argmax(energy_over_sf, axis=0)  # (H, W)

    # [Front-end fix 2026-10-10] Global-max normalisation let the frame-edge
    # convolution artifacts (the reflect-padded lowest-SF kernel manufactures
    # ridges at ~3*sigma_x inside the border) set the reference, so a small
    # object's edge energy was diluted below CONTOUR_STRENGTH_THRESHOLD and it
    # vanished entirely -- measured on the synthetic zoom sweep: a disc at
    # r <= 0.20 of a 256^2 frame yielded ZERO contours. Normalise against a
    # high percentile of the INTERIOR, with the border margin taken from the
    # lowest-SF kernel's support (scale-relative via _front_end_scale).
    sf_min = float(np.min(bank_sf)) if len(bank_sf) else P.GABOR_SF_MIN
    # bank_sf is already scale-adjusted by GaborBank.build_default(scale), so
    # this is the EFFECTIVE kernel sigma in pixels at this resolution.
    sigma_min = P.GABOR_SIGMA_X_FRAC / max(sf_min, 1e-6)
    margin = int(max(1, math.ceil(3.0 * sigma_min)))
    margin = min(margin, max(1, (min(h, w) - 1) // 2))
    interior = strength_map[margin:h - margin, margin:w - margin]
    if interior.size == 0:
        interior = strength_map
    s_ref = float(np.percentile(interior, P.CONTOUR_INTERIOR_PERCENTILE))
    if s_ref < 1e-9:
        s_ref = float(strength_map.max())
    # [front-end fix, gate 1] Absolute floor. A percentile reference has no
    # notion of "is there structure at all": on a uniform field it normalises
    # numerical noise into ridges. Measured on a blank 256^2 frame the interior
    # p99.5 is 6.9e-07 while the hardest real small object is 2.75e-01, so the
    # floor separates the two by ~5 orders of magnitude.
    if s_ref < P.CONTOUR_MIN_ABS_STRENGTH:
        return []
    strength_norm = strength_map / s_ref

    # 2. THE BANK'S INDEX IS THE TANGENT.  [STAGE 7 / PHASE 1]
    # The dominant channel's angle, AS THE INDEX STANDS, is the boundary
    # TANGENT on this bank: measured against renderer truth on 18 synthetic
    # scenes it is a median 0.0 deg from the true tangent on every
    # axis-aligned scene (single_box 0.0, f_box_b 0.0, box_over_box 0.0) and
    # 14-45 deg on the curved ones, where a 15-deg channel quantises a
    # tangent that moves across the aperture; adding pi/2 gives a median
    # 49.5 deg with 3 % under 20 deg (diagnostics/results/
    # phase7_p1_tangent_before.txt / phase7_p1_tangent.txt).
    # The old line added pi/2 ("the Gabor carrier is normal"), which made
    # every traced polyline run ACROSS its edge: the polylines' own local
    # direction was a median 90.0 deg from truth, which is where the
    # fragment's chord -- and so `tau_angle` and the stream-2 channel index
    # -- got a constant quarter turn.  Nothing downstream is patched for it;
    # the tracer now follows the ridge it was already following.
    carrier_rad = carrier_idx.astype(np.float64) * (math.pi / float(nt))
    tangent_rad = carrier_rad % math.pi

    # 3. Dense Non-Maximum Suppression with bounded seed budget
    local_max = maximum_filter(strength_norm, size=3)
    ridge_mask = (strength_norm == local_max) & (strength_norm >= s_thresh)

    ys, xs = np.where(ridge_mask)
    if len(xs) == 0:
        return []

    ridge_seeds = [(int(x), int(y), float(strength_norm[y, x])) for x, y in zip(xs, ys)]
    ridge_seeds.sort(key=lambda s: -s[2])
    ridge_seeds = ridge_seeds[:max_seeds]

    # [D3/CO-R7] Per-direction used marks: a pixel may be claimed once
    # per AXIS (4 axes over the 8 neighbour offsets, opposite offsets
    # sharing an axis so a ridge cannot be re-traced backwards).  The
    # single bool grid made the first contour through a shared pixel own
    # it outright, so a later trace on a different axis terminated at
    # the pixel even when it could legitimately pass.  Same-axis
    # re-entry stays blocked (loop prevention + no duplicate tracing);
    # the any-direction grid below keeps the FIX-6/CO-8 contact test
    # and the seed claim byte-identical in meaning.
    used_axis = np.zeros((4, h, w), dtype=bool)
    used_any = np.zeros((h, w), dtype=bool)
    contours: List[Dict[str, Any]] = []

    neighbor_offsets = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    ]
    _offset_axis = (0, 0, 1, 1, 2, 3, 3, 2)

    def _trace_branch(start_x: int, start_y: int, heading_angle: float) -> Tuple[List[Tuple[int, int]], List[float], List[float]]:
        path: List[Tuple[int, int]] = []
        thetas: List[float] = []
        strengths: List[float] = []

        cx, cy = start_x, start_y
        curr_heading = heading_angle

        for _ in range(max_steps):
            best_next = None
            best_w = 0.0
            best_heading = curr_heading
            best_axis = 0
            # [FIX-6/CO-8] a used neighbour whose tangent runs
            # near-ORTHOGONALLY to our heading is a crossing bar we
            # have run into (a T contact), not a continuation: recorded
            # so the trace can terminate ON that contact pixel instead
            # of wandering along the bar or stopping one pixel short.
            contact = None

            for _oi, (dx, dy) in enumerate(neighbor_offsets):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                # [D3/CO-R7] Contact candidacy keys on the any-direction
                # grid (a bar claimed on ANY axis is still a contact for
                # a terminating stem); step-blocking keys on the axis.
                if used_any[ny, nx] and contact is None and \
                        strength_norm[ny, nx] >= (s_thresh * 0.4):
                    _sd = math.atan2(dy, dx)
                    _dh = abs((_sd - curr_heading + math.pi)
                              % (2.0 * math.pi) - math.pi)
                    if _dh <= (math.pi / 2.0) and \
                            _axial_angle_diff(tangent_rad[ny, nx],
                                              curr_heading) > math.pi / 4.0:
                        contact = (nx, ny)
                if used_axis[_offset_axis[_oi], ny, nx]:
                    continue
                if strength_norm[ny, nx] < (s_thresh * 0.4):
                    continue

                step_dist = math.hypot(dx, dy)
                step_dir = math.atan2(dy, dx)

                # Forward cone check: must step in forward hemisphere
                d_head = abs((step_dir - curr_heading + math.pi) % (2.0 * math.pi) - math.pi)
                if d_head > (math.pi / 2.0):
                    continue

                # Tangent agreement (axial mod pi)
                n_tangent = tangent_rad[ny, nx]
                d_theta = _axial_angle_diff(n_tangent, curr_heading)

                # Association field equation
                w_assoc = (
                    math.exp(-(d_theta ** 2) / (s_theta ** 2))
                    * math.exp(-(step_dist ** 2) / (s_dist ** 2))
                    * (max(0.0, math.cos(d_head)) ** p_cos)
                    * float(strength_norm[ny, nx])
                )

                if w_assoc > best_w:
                    best_w = w_assoc
                    best_next = (nx, ny)
                    best_heading = step_dir
                    best_axis = _offset_axis[_oi]

            if best_next is None or best_w < 0.05:
                if contact is not None:
                    # [FIX-6/CO-8] terminate ON the bar contact pixel:
                    # the stem's endpoint touches the through-contour
                    # (a T-contact).  Not marked used -- it belongs to
                    # the bar's own trace.
                    _nx, _ny = contact
                    path.append((_nx, _ny))
                    thetas.append(float(tangent_rad[_ny, _nx]))
                    strengths.append(float(strength_norm[_ny, _nx]))
                break

            nx, ny = best_next
            path.append((nx, ny))
            thetas.append(float(tangent_rad[ny, nx]))
            strengths.append(float(strength_norm[ny, nx]))
            used_axis[best_axis, ny, nx] = True
            used_any[ny, nx] = True

            cx, cy = nx, ny
            curr_heading = best_heading

        return path, thetas, strengths

    for sx, sy, _ in ridge_seeds:
        if used_any[sy, sx]:
            continue

        used_any[sy, sx] = True
        used_axis[:, sy, sx] = True
        tan_0 = tangent_rad[sy, sx]

        # Trace both branches starting from seed
        fwd_pts, fwd_th, fwd_st = _trace_branch(sx, sy, tan_0)
        bwd_pts, bwd_th, bwd_st = _trace_branch(sx, sy, (tan_0 + math.pi) % (2.0 * math.pi))

        full_pts = list(reversed(bwd_pts)) + [(sx, sy)] + fwd_pts
        full_th = list(reversed(bwd_th)) + [float(tan_0)] + fwd_th
        full_st = list(reversed(bwd_st)) + [float(strength_norm[sy, sx])] + fwd_st

        if len(full_pts) < min_len:
            continue

        d_close = math.hypot(full_pts[0][0] - full_pts[-1][0], full_pts[0][1] - full_pts[-1][1])
        # [B6c] closure floor: tracing steps are pixel-adjacent at ANY
        # resolution (one diagonal step = sqrt(2) px), so the closure
        # gap cannot shrink below ~2px when the frame is small --
        # 3.0*scale alone reached 0.75px at 64x64 and no ring closed.
        # [FIX-4] the length floor scales too (B6c floored only the
        # distance): 16 px at reference scale is a 4-vertex ring at
        # 64x64 (scale 0.25) -- an absolute 16 blocked every small ring.
        is_closed = (d_close <= max(3.0 * scale, 2.0)
                     and len(full_pts) >= max(6, int(round(16 * scale))))
        if is_closed:
            full_pts.append(full_pts[0])
            full_th.append(full_th[0])
            full_st.append(full_st[0])

        arc_len = sum(
            math.hypot(full_pts[i+1][0] - full_pts[i][0], full_pts[i+1][1] - full_pts[i][1])
            for i in range(len(full_pts) - 1)
        )

        contours.append({
            "polyline": full_pts,
            "theta_profile": full_th,
            "strength_profile": full_st,
            "length": float(arc_len),
            "is_closed": bool(is_closed),
        })

    return contours

# [M57 / 3] THE V1 RETINOTOPIC LATTICE IS GONE.
#
# `V1RetinotopicLattice` tessellated the visual array into
# `RETINOTOPIC_GRID_DENSITY^2` = 256 overlapping boxes at FIXED FRACTIONS OF THE FRAME, sampled
# the Gabor energy in each, and handed them to the observation as its "hypercolumns".  Measured
# on one 256x256 ETH-80 frame: 256 of the 293 regions the observation held were lattice cells, so
# the texture, ON/OFF and opponent content of an object was sampled on a grid that describes the
# FRAME's geometry -- the same object at another resolution or crop was a different object, and
# the content the grid did not happen to cover was not described at all.
#
# Its role is taken by `perception.observation_2d.content_anchored_points`, which takes its
# support from the content: keypoints, contour flanks and the energy peaks of a coarse content
# partition, with no node where there is no content.  Nothing else read the lattice -- not the
# binder, not the lens tier, not the graph -- so the class, its density constant and its overlap
# constant are deleted rather than left reachable.

_CIRC_RADIAL = bool(getattr(__import__("contracts._text", fromlist=["_text"]), "BOUNDARY_CIRCULARITY_RADIAL", False))

def isoperimetric_circularity(win_spatial: np.ndarray):
    """(circularity, footprint_px) of one window's energy footprint.

    [M36/AUDIT-A1] 4*pi*A / P^2 on the 10 %-of-peak footprint of the window's
    spatial energy.  1.0 = a circle; measured on the pixel grid, a disc scores
    ~0.90, a square 0.78 and a 10:1 sliver ~0.35, so the number MOVES with the
    shape.  The statistic this replaces (`m50/m95` of the cumulative mass) is a
    ladder: 0.5274 on a disc, 0.5269 on a square, 0.5269 on a sliver.

    The perimeter is the total variation of the smoothed footprint, and the ratio
    is clipped to [0, 1]; a window whose footprint is under 4 px is reported as
    0.5 with footprint 0.0 (no shape to measure).
    """
    win = np.asarray(win_spatial, dtype=np.float64)
    if win.size == 0 or not np.isfinite(win).any():
        return 0.5, 0.0
    peak = float(win.max())
    if peak <= 0.0:
        return 0.5, 0.0
    foot = win >= 0.10 * peak
    area_px = float(foot.sum())
    if area_px < 4.0:
        return 0.5, 0.0
    # Perimeter as the TOTAL VARIATION of the smoothed footprint: for a convex
    # region the coarea identity makes int|grad(G * m)| the true perimeter, and
    # unlike a 4-neighbour side count it does not over-charge a diagonal edge.
    # Measured on 40x40 masks: disc 1.000, square 0.876, ellipse 0.736,
    # 6x38 sliver 0.559.
    from scipy.ndimage import gaussian_filter as _gf
    sm = _gf(foot.astype(np.float64), 1.5, mode="nearest")
    gy, gx = np.gradient(sm)
    per_px = float(np.hypot(gx, gy).sum())
    return clamp(4.0 * math.pi * area_px / (per_px * per_px + 1e-9), 0.0, 1.0), area_px

```

### `contours_ownership/depth.py:1-280`

```python
"""perception/depth.py -- depth DAG helpers (Tarjan, constraint
resolution, spatial clustering).

MOVE ONLY from higher_lens_helpers.py (whole file, one concern).
"""
from __future__ import annotations

import math
from collections import defaultdict
import heapq
from typing import Any, Dict, List, Optional, Set, Tuple
from contracts.hashing import (  # noqa: F401
    serialize_value,
)
from contracts.types import (  # noqa: F401
    Detection,
)


# The Binder and higher lenses share one interpretation of Detection.rho.
# Ignore malformed roles and use explicit ordinals, with canonical bytes as
# a tie-break, so results do not depend on extraction or set iteration order.
def _extract_member_anchors(det: Detection) -> List[Any]:
    """Observation anchors of a higher-tier detection's members, in rho
    ordinal order."""
    pairs: List[Tuple[int, bytes, Any]] = []
    for role in det.rho:
        if not role or role[0] != "member":
            continue
        if len(role) < 3 or not isinstance(role[2], int):
            continue
        pairs.append((role[2], serialize_value(role[1]), role[1]))
    pairs.sort(key=lambda p: (p[0], p[1]))
    return [a for _, _, a in pairs]

def _extract_node_ids_for_role(
    det: Detection, role_name: str
) -> List[int]:
    """Shared body of the four node-id extractors.

    Each carries a 1-tuple of node ids under `role_name` in rho[1] and its
    ordinal in rho[2]; the output is ordered by that ordinal. Factored out
    because the four differ ONLY in the role name — four copies of this
    loop would be four places to drift.
    """
    pairs: List[Tuple[int, int]] = []
    for role in det.rho:
        # TOTAL: test the length BEFORE indexing, so a 1-tuple role named
        # `role_name` is skipped instead of raising IndexError.
        if not role or role[0] != role_name or len(role) < 3:
            continue
        v = role[1]
        if not (isinstance(v, tuple) and len(v) == 1 and isinstance(v[0], int)):
            continue
        if not isinstance(role[2], int):
            continue
        pairs.append((role[2], v[0]))
    # ORDER-INDEPENDENT: ties on the ordinal are broken on the node id, not
    # left to rho order (a stable sort on the ordinal alone kept rho order).
    pairs.sort()
    return [n for _, n in pairs]

def _pos_dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    """Euclidean distance over at most 3 dims (workspace is 2D/3D)."""
    dims = min(len(a), len(b), 3)
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(dims)))

def _anchor_pos(
    anchor: Any,
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
) -> Optional[Tuple[float, ...]]:
    if not anchor_positions:
        return None
    return anchor_positions.get(anchor)

def spatial_clustering(
    dets: List[Detection],
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
    radius: float,
    unpositioned: str = "drop",
) -> List[List[Detection]]:
    """Connected components by spatial proximity.

    A detection whose anchor has no position cannot be placed in any
    component.  ``unpositioned="drop"`` (the historical behaviour) omits it
    from the output; ``"singleton"`` returns it as its own one-member
    component so the caller can see it was not clustered.  Either way the
    choice is now explicit instead of an unlogged ``continue``.
    """
    if unpositioned not in ("drop", "singleton"):
        raise ValueError("unpositioned must be 'drop' or 'singleton'")
    if not dets:
        return []
    if not anchor_positions:
        # [U30 D6] An empty position table cannot place ANY detection:
        # "singleton" yields one one-member component per detection;
        # "drop" yields nothing.  Never fall back to "all dets as one
        # component" — that binds mutually unplaceable detections.
        if unpositioned == "singleton":
            return [[d] for d in dets]
        return []
    # [C1] uniform-grid neighbour search (exact-value-preserving): a
    # detection within `radius` of a query point lies in the query
    # point's cell or an adjacent one (cell = radius).  Component
    # MEMBERSHIP is identical to the full scan; the member ORDER is
    # re-sorted to the original `dets` order before returning, so the
    # output lists are byte-identical to the full-scan version.
    components: List[List[Detection]] = []
    assigned: Set[Detection] = set()
    _grid: Dict[Tuple[int, int], List[Detection]] = {}
    if radius > 0.0:
        for d in dets:
            _p = anchor_positions.get(d.alpha)
            if _p is None or len(_p) < 2:
                continue
            _grid.setdefault(
                (int(math.floor(_p[0] / radius)),
                 int(math.floor(_p[1] / radius))), []).append(d)
    _order = {id(d): k for k, d in enumerate(dets)}
    for d in dets:
        if d in assigned:
            continue
        pos = anchor_positions.get(d.alpha)
        if pos is None or len(pos) < 2:
            if unpositioned == "singleton":
                assigned.add(d)
                components.append([d])
            continue
        comp = [d]
        assigned.add(d)
        stack = [d]
        while stack:
            curr = stack.pop()
            p_curr = anchor_positions.get(curr.alpha)
            if p_curr is None or len(p_curr) < 2:
                continue
            if radius > 0.0:
                _gx, _gy = (int(math.floor(p_curr[0] / radius)),
                            int(math.floor(p_curr[1] / radius)))
                _near = [o for _cx in range(_gx - 1, _gx + 2)
                         for _cy in range(_gy - 1, _gy + 2)
                         for o in _grid.get((_cx, _cy), ())]
            else:
                _near = dets
            for other in _near:
                if other in assigned:
                    continue
                p_other = anchor_positions.get(other.alpha)
                if p_other is None or len(p_other) < 2:
                    continue
                if math.hypot(p_curr[0] - p_other[0], p_curr[1] - p_other[1]) <= radius:
                    comp.append(other)
                    assigned.add(other)
                    stack.append(other)
        comp.sort(key=lambda z: _order[id(z)])
        components.append(comp)
    return components

def _k(x):
    """Deterministic structural sort key (never object repr/id)."""
    return serialize_value(x)

def tarjan_scc(nodes, adj):
    index, low, on, stack, out, counter = {}, {}, set(), [], [], 0
    for root in nodes:
        if root in index:
            continue
        index[root] = low[root] = counter; counter += 1
        stack.append(root); on.add(root)
        work = [(root, iter(adj.get(root, ())))]
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter; counter += 1
                    stack.append(w); on.add(w)
                    work.append((w, iter(adj.get(w, ()))))
                    advanced = True
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop(); on.discard(w); comp.append(w)
                    if w == v:
                        break
                out.append(comp)
    return out

def resolve_depth_constraints(constraints, trust=None):
    """constraints: (near, far, weight, source); near is in front of far.
    Effective weight = weight * trust[source]. Returns (kept, removed) with RAW
    weights; deterministic. Exact ties remove the alphabetically-first source."""
    trust = trust or {}
    merged = {}
    for near, far, w, src in constraints:
        if near == far:
            continue
        w = float(w)
        eff = w * float(trust.get(src, 1.0))
        # A non-finite weight has no order: NaN compares False with
        # everything, so it would make the removal choice depend on input
        # order.  It is evidence of nothing; skip it.
        if not (math.isfinite(w) and math.isfinite(eff)):
            continue
        # Total order on (effective weight, source, RAW weight).  The raw
        # weight matters when trust[src] == 0: every eff is 0 and the kept
        # raw weight would otherwise be whichever constraint came first.
        key = (eff, _k(src), w)
        cur = merged.get((near, far))
        if cur is None or key > cur[0]:
            merged[(near, far)] = (key, src, w)
    removed = []
    while True:
        nodes = sorted({n for e in merged for n in e}, key=_k)
        adj = defaultdict(list)
        for a, b in sorted(merged, key=lambda e: (_k(e[0]), _k(e[1]))):
            adj[a].append(b)
        cyc = [c for c in tarjan_scc(nodes, adj) if len(c) > 1]
        if not cyc:
            break
        for comp in sorted(cyc, key=lambda c: min(_k(x) for x in c)):
            cs = set(comp)
            inside = [e for e in merged if e[0] in cs and e[1] in cs]
            if inside:
                v = min(inside, key=lambda e: (merged[e][0], _k(e[0]), _k(e[1])))
                removed.append((v[0], v[1], merged[v][2], merged[v][1]))
                del merged[v]
    kept = [(a, b, raw, s) for (a, b), (_key, s, raw) in
            sorted(merged.items(), key=lambda kv: (_k(kv[0][0]), _k(kv[0][1])))]
    return kept, removed

def depth_layout(kept):
    """-> (rank, layers). rank: longest-path layer, 0 = nearest, comparable ONLY
    within a weakly connected component. layers[n]: number of layers in n's
    component (stack depth), which is comparable across components."""
    preds, succs, und, nodes = defaultdict(list), defaultdict(list), defaultdict(set), set()
    for a, b, _, _ in kept:
        succs[a].append(b); preds[b].append(a); und[a].add(b); und[b].add(a); nodes |= {a, b}
    indeg = {n: len(preds[n]) for n in nodes}
    rank = {n: 0 for n in nodes}
    ready = [(_k(n), n) for n in nodes if indeg[n] == 0]
    heapq.heapify(ready)
    processed = 0
    while ready:
        _, n = heapq.heappop(ready)
        processed += 1
        for m in succs[n]:
            rank[m] = max(rank[m], rank[n] + 1)
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(ready, (_k(m), m))
    if processed != len(nodes):
        # Members of a cycle never reach in-degree 0 and would silently keep
        # rank 0.  `kept` from resolve_depth_constraints is acyclic by
        # construction, so this only fires on a caller bug.
        raise ValueError("depth_layout: constraint graph has a cycle "
                         "(run resolve_depth_constraints first)")
    layers, seen = {}, set()
    for n in sorted(nodes, key=_k):
        if n in seen:
            continue
        members, st = [], [n]
        seen.add(n)
        while st:
            x = st.pop(); members.append(x)
            for y in sorted(und[x], key=_k):
                if y not in seen:
                    seen.add(y); st.append(y)
        L = max(rank[m] for m in members) + 1
        for m in members:
            layers[m] = L
    return rank, layers

```

### `contours_ownership/fragment_ownership.py:1-885`

```python
"""contours_ownership/fragment_ownership.py -- [ROUND 10 / C] Per-flank fragment ownership.

WHAT THIS REPLACES
------------------
The old BorderOwnershipLens attached figure-ground to SEGMENTER region anchors
(observation.entity_indices), which is empty on this tree: it emitted nothing by
default, and when it did fire it named a region, not a contour fragment. This
module makes ownership a property of the ORIENTED EDGE FRAGMENT itself:

    one fragment = one chain member (a CONTOUR_PEAK)
    orientation  = the chain's TRAVEL direction (tangent -> left normal)
    side bit     = the SIGN of the signed ownership: + means the owner (figure)
                   lies on the LEFT of the travel direction

[Build F3 / #15 left-right convention -- READ BEFORE COMPARING SIGNS]
"Left" here is the MATHEMATICAL (y-up) convention: the normal is the
tangent rotated +90 degrees, n = (-ty, tx)/|t|.  Image coordinates have
y pointing DOWN, so on screen that +n side is the VISUAL RIGHT of
travel (eastward travel: n = (0, +1), downward on screen).  This is the
OPPOSITE side-labelling from ``perception/chain_flanks`` flank slots,
whose "left" flank sits at centre - n*offset (visual left) -- see the
convention note at the top of that module.  Signed ownership > 0 here
(owner on the +n side) therefore corresponds to chain_flanks' RIGHT
flank, not its left.  Neither convention is changed (both signs are
pinned by stored signatures); convert explicitly when crossing between
the modules.

A closed chain's members arrive in index order, not traversal order, so the ring
is reordered with `order_ring_positions` before any tangent is taken. Ownership
is then blended with a chain-wide consensus along the contour; a lone opposite
member is absorbed into its neighbours unless it sits at a corner or a junction.

EDGES ARE DERIVED, NOT VOTED
----------------------------
Ownership is intrinsic to each fragment. Edges come afterwards: step along the
OWNER-side normal (radius relative to the fragment's own flank offset) and look
for the fragment standing there. If that fragment's own ownership points back,
the two belong to the SAME figure (a positive partner); if it diverges across the
boundary, they are an occlusion pair (a negative neighbour). Close same-chain
neighbours are never partners, but a circle's far side (many members away) may
be. No candidate -> no edge, rather than a fabricated partner.

CUES (C3)
---------
    convexity   the side of the centre of curvature (turn sign)
    enclosure   interior-field difference ACROSS the edge, at several scales
                (this is the multi-scale term that replaces a separate
                surroundedness weight)
    t_junction  proximity/side of a T-junction contact (occlusion evidence)

Combined in LOG-ODDS (perception/ownership.py `combine_ownership_logodds`).
CONTRAST POLARITY IS DELIBERATELY NOT A VOTER: V2 ownership is largely
polarity-independent, so a fragment's luminance/opponent contrast stays a
linking/descriptor property (perception/chain_flanks.py), not a side vote.

All geometry is read from positions the lenses already maintain, so this module
is testable without an image and deterministic: chains are visited in
detection-sort order and every tie-break is explicit.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import contracts._text as P

from contracts.hashing import serialize_value, _detection_sort_key
from contours_ownership.chain_flanks import ChannelSampler, PERPENDICULAR_SCALE
from contours_ownership.chain_polylines import chain_is_closed, order_ring_positions
from contours_ownership.ownership import combine_ownership_logodds, ownership_logodds, ownership_probability

__all__ = [
    "fragment_ownership_records",
    "DEFAULT_WEIGHTS",
]

#: Fallback log-odds weights, used when `P.BO_LOGODDS_WEIGHTS` is absent.
#: These are the seed values; the fitted values are produced by
#: diagnostics/_round10_C_fit.py on the synthetic ground-truth corpus.
DEFAULT_WEIGHTS: Dict[str, float] = {
    "convexity": 1.0,
    "enclosure": 1.2,
    "t_junction": 0.8,
}

#: |ownership| below this is treated as ambiguous: no side, and no edge step.
_AMBIGUOUS = 0.02


_WEIGHTS_CACHE: Optional[Dict[str, float]] = None
_CALIBRATION_CACHE: Optional[Dict[str, float]] = None


def _weights() -> Dict[str, float]:
    """The log-odds cue weights, in precedence order.

    1. the FITTED file (`parameters/_ownership_weights.json`), written by
       diagnostics/_round10_C_fit.py -- logistic fit on the synthetic corpus;
    2. the `P.BO_LOGODDS_WEIGHTS` override;
    3. `DEFAULT_WEIGHTS` (the seeds, identical to the shipped parameter).
    """
    global _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is not None:
        return dict(_WEIGHTS_CACHE)
    fitted = None
    try:
        import json
        import os
        path = os.path.join(os.path.dirname(getattr(P, "__file__", "")),
                            "_ownership_weights.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            w = data.get("weights") if isinstance(data, dict) else None
            if isinstance(w, dict) and w:
                fitted = {k: float(v) for k, v in w.items()}
    except (ImportError, OSError, ValueError, TypeError, AttributeError):  # [C2/FF-21] JSON calibration load
        fitted = None
    if fitted:
        base = dict(DEFAULT_WEIGHTS)
        base.update(fitted)
        _WEIGHTS_CACHE = base
        return dict(base)
    w = P.BO_LOGODDS_WEIGHTS
    _WEIGHTS_CACHE = dict(w) if isinstance(w, dict) and w else dict(DEFAULT_WEIGHTS)
    return dict(_WEIGHTS_CACHE)


def _calibration() -> Dict[str, float]:
    """The ownership probability calibration (Session G, E1).

    ``sigmoid(slope * |logodds| + intercept)`` fitted on the synthetic
    occlusion corpus against the renderer's object ids.  Same precedence
    pattern as ``_weights``: the fitted file, then the parameter override,
    then a monotone identity.
    """
    global _CALIBRATION_CACHE
    if _CALIBRATION_CACHE is not None:
        return dict(_CALIBRATION_CACHE)
    fitted: Optional[Dict[str, float]] = None
    try:
        import json
        import os
        path = os.path.join(os.path.dirname(getattr(P, "__file__", "")),
                            "_ownership_calibration.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            got = data.get("logistic") if isinstance(data, dict) else None
            if isinstance(got, dict):
                fitted = {"slope": float(got.get("slope", 1.0)),
                          "intercept": float(got.get("intercept", 0.0))}
    except (ImportError, OSError, ValueError, TypeError, AttributeError):  # [C2/FF-21] JSON calibration load
        fitted = None
    if fitted is None:
        fitted = {"slope": float(getattr(P, "BO_CALIBRATION_SLOPE", 1.0)),
                  "intercept": float(getattr(P, "BO_CALIBRATION_INTERCEPT",
                                              0.0))}
    _CALIBRATION_CACHE = dict(fitted)
    return dict(_CALIBRATION_CACHE)


# -- geometry ---------------------------------------------------------------

def _travel_members(det: Any, anchor_positions: Dict[Any, Any]):
    """(anchors, positions, peak_indices, closed) in TRAVEL order.

    Members are taken from the chain's rho roles in the order the emitter wrote
    them. For a closed chain that order is index order, which is not a walk, so
    the ring is reordered along the contour when a simple cycle is found; if it
    is not a simple cycle the engine's order is kept (measure the output rather
    than invent).
    """
    anchors: List[Any] = []
    positions: List[Tuple[float, float]] = []
    idxs: List[int] = []
    base = int(P.PEAK_ANCHOR_BASE)
    for role in getattr(det, "rho", ()) or ():
        if len(role) < 2 or role[0] != "member":
            continue
        pos = anchor_positions.get(role[1]) if anchor_positions else None
        if pos is None or len(pos) < 2:
            continue
        try:
            x, y = float(pos[0]), float(pos[1])
        except (TypeError, IndexError, ValueError):
            continue
        anchors.append(role[1])
        positions.append((x, y))
        try:
            idxs.append(int(role[1]) - base)
        except (TypeError, ValueError):
            idxs.append(len(idxs))
    closed = False
    q = getattr(getattr(det, "sigma", None), "quantized", None)
    if q and len(q) >= 4:
        # [F1] ONE reader of the closure slot.
        closed = chain_is_closed(det)
    if closed and len(positions) >= 3:
        order = order_ring_positions(list(positions), list(idxs),
                               link_order=list(range(len(positions))))
        if order is not None and len(order) == len(positions):
            anchors = [anchors[i] for i in order]
            positions = [positions[i] for i in order]
            idxs = [idxs[i] for i in order]
    return anchors, positions, idxs, closed


def _frame(positions: Sequence[Tuple[float, float]],
           closed: bool
           ) -> List[Optional[Tuple[float, float, float]]]:
    """Per-member (normal_x, normal_y, signed_turn) or None when degenerate.

    The tangent is the central difference of the neighbouring members in TRAVEL
    order; the normal is the tangent rotated +90 deg, i.e. the LEFT side of the
    travel direction. The signed turn is the discrete curvature at the member,
    normalised by pi/2 into [-1, 1]; open endpoints have no turn (0.0).
    """
    n = len(positions)
    frames: List[Optional[Tuple[float, float, float]]] = []
    for i in range(n):
        if closed:
            ip, in_ = (i - 1) % n, (i + 1) % n
        else:
            ip, in_ = max(0, i - 1), min(n - 1, i + 1)
        if ip == in_:
            frames.append(None)
            continue
        tx = positions[in_][0] - positions[ip][0]
        ty = positions[in_][1] - positions[ip][1]
        mag = math.hypot(tx, ty)
        if mag < 1e-9:
            frames.append(None)
            continue
        nx, ny = -ty / mag, tx / mag
        turn = 0.0
        if ip != i and in_ != i:
            ax = positions[i][0] - positions[ip][0]
            ay = positions[i][1] - positions[ip][1]
            bx = positions[in_][0] - positions[i][0]
            by = positions[in_][1] - positions[i][1]
            turn = math.atan2(ax * by - ay * bx, ax * bx + ay * by)
            turn = max(-1.0, min(1.0, turn / (math.pi / 2.0)))
        frames.append((nx, ny, turn))
    return frames


# -- observation-backed fields ---------------------------------------------

def _luminance(observation: Any) -> Optional[Any]:
    if observation is None:
        return None
    g = getattr(observation, "get_luminance", None)
    if callable(g):
        try:
            return g()
        except Exception:
            return None
    return None



def _median_wavelength(observation: Any) -> Optional[float]:
    field = getattr(observation, "_contour_field_cache", None) if observation is not None else None
    if not isinstance(field, dict):
        return None
    sfs = field.get("sfs")
    if sfs is None:
        return None
    arr = np.asarray(sfs, dtype=np.float64).ravel()
    if arr.size == 0:
        return None
    wl = float(np.median(1.0 / np.maximum(arr, 1e-6)))
    if not math.isfinite(wl) or wl <= 0.0:
        return None
    return wl


#: [A3] enclosure-field availability, recorded once: the producer used
#: to swallow a failed `interior_field_for` import silently (interior =
#: None looked identical to a genuinely flat field).  We now warn once
#: and carry the outcome so callers/tests can tell "no enclosure
#: evidence available" from "enclosure evidence says flat".
_ENCLOSURE_AVAILABLE: Optional[bool] = None
_ENCLOSURE_WARNED = False


def _note_enclosure_import(ok: bool) -> None:
    global _ENCLOSURE_AVAILABLE, _ENCLOSURE_WARNED
    _ENCLOSURE_AVAILABLE = bool(ok)
    if not ok and not _ENCLOSURE_WARNED:
        _ENCLOSURE_WARNED = True
        warnings.warn(
            "enclosure.interior_field import failed; ownership "
            "enclosure cues will abstain (interior=None)",
            RuntimeWarning, stacklevel=3)


def _clamp_signed(v: Any) -> float:
    """Clamp to [-1, 1]; non-finite input abstains to neutral 0.0 [A2]."""
    fv = float(v)
    if not math.isfinite(fv):
        return 0.0
    return max(-1.0, min(1.0, fv))


def _enclosure_cue(field: Optional[Dict[str, np.ndarray]],
                   point: Tuple[float, float],
                   normal: Tuple[float, float]) -> Optional[float]:
    """Multi-scale interior-field difference across the edge.

    The interior field is sampled at several probes (multiples of
    INTERIOR_PROBE_PX). The nearer probes carry more weight, because the local
    interior/exterior split at the edge is the more specific evidence; the
    wider probes supply the global enclosedness. Returns None when there is no
    field, so the cue is a non-vote rather than a fabricated 0.
    """
    if field is None:
        return None
    from enclosure.interior_field import ownership_from_enclosure
    probes = tuple(getattr(P, "BO_SURROUND_PROBES", (1.0, 2.0, 4.0)))
    if not probes:
        return None
    num = 0.0
    den = 0.0
    for k, scale in enumerate(probes):
        probe = float(P.INTERIOR_PROBE_PX) * float(scale)
        v = ownership_from_enclosure(field, point, normal, probe=probe)
        # [A2] non-finite probe values abstain (their weight leaves the
        # denominator too); all probes non-finite -> None non-vote
        # below, never a fabricated +1.0 from clamping NaN.
        if v is None or not math.isfinite(float(v)):
            continue
        w = 1.0 / (k + 1.0)
        num += w * float(v)
        den += w
    if den <= 1e-12:
        return None
    return max(-1.0, min(1.0, num / den))


def _t_junctions(observation: Any,
                 explicit: Optional[Sequence[Any]]) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    if explicit is not None:
        for rec in explicit:
            # [B34] The junction record is ``(near, far, contact, ...)`` and the
            # CONTACT POINT is slot 2 -- the same slot the observation path below
            # reads.  The condition here was inverted (`not isinstance(...) or
            # len(rec) == 0`), so for every well-formed tuple record it took
            # `p = rec` and then read `rec[0]`/`rec[1]` -- the two chain
            # identities -- AS IF THEY WERE COORDINATES.  The two wirings of the
            # same cue therefore returned different junction locations, and a
            # malformed 2-tuple silently became a wrong coordinate instead of
            # being skipped.
            try:
                if isinstance(rec, (tuple, list)):
                    if len(rec) >= 3:
                        p = rec[2]        # (near, far, contact, ...)
                    elif (len(rec) == 2
                          and all(isinstance(v, (int, float))
                                  and not isinstance(v, bool) for v in rec)):
                        p = rec           # a bare (x, y) point
                    else:
                        continue          # malformed: nothing to read
                else:
                    p = rec               # already a bare point
                pts.append((float(p[0]), float(p[1])))
            except (TypeError, IndexError, ValueError):
                continue
        return pts
    if observation is None:
        # [FIX-6/U3c] no observation: fall back to the T-contacts minted
        # by the chain-formation cuts of the most recent call.
        try:
            from contours_ownership.chain_formation import LAST_T_CONTACTS
            pts.extend((float(x), float(y)) for x, y in LAST_T_CONTACTS)
        except (ImportError, TypeError, ValueError):  # [C2/FF-21]
            pass
        return pts
    g = getattr(observation, "get_t_junctions", None)
    if callable(g):
        # [A3] per-record isolation (mirrors the explicit path above):
        # one malformed record must not discard every valid contact.
        try:
            recs = list(g())
        except Exception:
            return []
        for rec in recs:
            try:
                cp = rec[2]
                pts.append((float(cp[0]), float(cp[1])))
            except (TypeError, IndexError, ValueError):
                continue
    if not pts:
        # [FIX-6/U3c] the observation carries no T-junction records:
        # fall back to the contacts minted from chain-formation cuts
        # (transversality + support gated there).
        # [A2/CO-R5] frame-carried contacts win: ChainLens stamps
        # ``_t_contacts_from_cuts`` on the observation it minted them
        # for, so interleaved frames cannot leak each other's
        # contacts through the module global.  The global remains the
        # fallback for observations minted before/without ChainLens.
        _carried = getattr(observation, "_t_contacts_from_cuts", None)
        if _carried is not None:
            try:
                pts.extend((float(x), float(y)) for x, y in _carried)
            except (TypeError, ValueError):
                pass
        else:
            try:
                from contours_ownership.chain_formation import LAST_T_CONTACTS
                pts.extend((float(x), float(y)) for x, y in LAST_T_CONTACTS)
            except (ImportError, TypeError, ValueError):  # [C2/FF-21]
                pass
    return pts


def _near_junction(point: Tuple[float, float],
                   tjs: Sequence[Tuple[float, float]],
                   radius: float) -> bool:
    for jx, jy in tjs:
        if math.hypot(jx - point[0], jy - point[1]) <= radius:
            return True
    return False


def _t_junction_cue(point: Tuple[float, float],
                    normal: Tuple[float, float],
                    tjs: Sequence[Tuple[float, float]],
                    radius: float) -> Optional[float]:
    """Signed occlusion evidence from nearby T-junction contacts.

    A T-junction marks where one surface occludes another; the stem side is the
    occluding (figure) surface. With no stem orientation available here the cue
    is conservative: a contact on the +normal side within `radius` votes for the
    owner being on the LEFT (+), a contact on the -normal side votes for the
    RIGHT (-), scaled by proximity. No contact -> None (non-vote).
    """
    if not tjs or radius <= 0.0:
        return None
    best: Optional[float] = None
    nx, ny = normal
    for jx, jy in tjs:
        d = math.hypot(jx - point[0], jy - point[1])
        if d > radius:
            continue
        side = (jx - point[0]) * nx + (jy - point[1]) * ny
        val = max(-1.0, min(1.0, side / (d + 1e-9))) * math.exp(-d / radius)
        # [A2] non-finite geometry abstains instead of clamping to +1.
        if not math.isfinite(val):
            continue
        if best is None or abs(val) > abs(best):
            best = val
    return best


# -- consensus --------------------------------------------------------------

def _consensus(s_list: List[float],
               frames: List[Optional[Tuple[float, float, float]]],
               closed: bool,
               positions: Sequence[Tuple[float, float]],
               tjs: Sequence[Tuple[float, float]],
               radius: float) -> List[float]:
    """Blend the local side vote with a chain-wide consensus.

    A moving average along the contour is taken first; a member keeps its LOCAL
    value only where it is a corner (|turn| >= BO_CORNER_FLIP_MIN_TURN) or sits
    at a junction -- the only places ownership is allowed to switch side.
    Elsewhere an isolated one-member island of the opposite sign is absorbed
    into its neighbours, so a single noisy flank cannot flip the chain.
    """
    n = len(s_list)
    if n == 0:
        return []
    w = max(1, int(round(float(P.BO_CONSENSUS_WINDOW_FRAC) * n)))
    smoothed: List[float] = []
    for i in range(n):
        acc = 0.0
        cnt = 0
        for k in range(-w, w + 1):
            j = i + k
            if closed:
                j %= n
            elif j < 0 or j >= n:
                continue
            acc += s_list[j]
            cnt += 1
        smoothed.append(acc / cnt if cnt else 0.0)

    corner = [bool(fr is not None and abs(fr[2]) >= float(P.BO_CORNER_FLIP_MIN_TURN))
              for fr in frames]
    junction = [_near_junction(positions[i], tjs, radius) for i in range(n)]
    out = [s_list[i] if (corner[i] or junction[i]) else smoothed[i]
           for i in range(n)]

    if n >= 3:
        consolidated = list(out)
        for i in range(n):
            if closed:
                ip, in_ = (i - 1) % n, (i + 1) % n
            else:
                ip, in_ = i - 1, i + 1
                if ip < 0 or in_ >= n:
                    continue
            a, b, c = out[ip], out[i], out[in_]
            if corner[i] or junction[i]:
                continue
            if (a > 0.0 > b and c > 0.0) or (a < 0.0 < b and c < 0.0):
                consolidated[i] = 0.5 * (a + c)
        out = consolidated
    return out


# -- edge derivation --------------------------------------------------------

def _pair_edges(fragments: List[Dict[str, Any]]) -> None:
    """Fill each fragment's `partner` (same figure) / `neighbor` (occlusion).

    For a fragment whose owner is on side d, the owner-side sample point is
    `p + off*d`. The nearest OTHER fragment within `radius` of that point is its
    candidate. If the candidate's own ownership points back toward `p` the pair
    is the same figure (`partner`, positive); otherwise it is an occlusion pair
    (`neighbor`, negative). Close same-chain neighbours are excluded (a circle's
    far side may still pair). No candidate -> neither field is set.

    [F2] Three eligibility rules the shipped version did not have, each of which
    was measured fabricating `neighbor` pairs that `occlusion_order_edges` then
    turned into directed depth edges:

    * a candidate must HAVE an owner side (|signed| >= _AMBIGUOUS).  The source
      loop already skipped ambiguous fragments; the candidate search did not, so
      a fragment with no side at all was named as another's occluder (measured on
      box_over_box: a neighbour pair with signed +0.10 / 0.00).
    * same-chain members are excluded by DISTANCE, not only by the
      |vertex_a - vertex_b| <= exclude index window.  The window has no
      wraparound for a chain whose members are incomplete, and it measures
      nothing about the contour: single_disk emitted an occlusion pair between
      two members of ONE closed silhouette 2.00 px apart (3 vertices apart, so
      the window let them through, and the chain's own step there is ~6 px).
      Two members closer than one sampling step of their own chain are the same
      local piece of contour.
    * an occlusion pair requires the two owner directions to DIVERGE.  With
      identical owner directions "A is on B's non-owner side" and "B is on A's
      non-owner side" are mutually exclusive, so nothing can be occluding
      anything: the two fragments are the same side of the same boundary.  The
      bound is the chain layer's own ALIGNMENT_TOL (35 deg, derived there as the
      geometric midpoint between the parallel-line deviation of 45 deg at one
      wavelength and the tightest representable arc's 28.65 deg) -- no new
      constant.  Measured on the corpus before the fix: of box_over_box's 6
      neighbour pairs, 3 had n_a . n_b in {+1.00, 0.00} and 0 of 6 were mutual.
    """
    from contours_ownership.chain_formation import ALIGNMENT_TOL
    same_side_cos = math.cos(ALIGNMENT_TOL)
    for f in fragments:
        f["partner"] = None
        f["neighbor"] = None
    radius_scale = float(P.BO_PARTNER_RADIUS_SCALE)
    exclude = int(P.BO_PARTNER_EXCLUDE_NEIGHBOURS)

    # [C1] uniform-grid candidate pruning (exact-value-preserving).  The
    # candidate search only ever needs the fragment CLOSEST to the
    # owner-side target within `radius`, so candidates are bucketed by
    # their own positions on a grid of cell = max radius over eligible
    # fragments: any fragment outside the 3x3 cells around the target
    # lies beyond `radius` (two cells away on an axis is more than one
    # cell width -- hence more than `radius` -- from the target on that
    # axis alone; see the loop comment below).
    _elig = [f for f in fragments if abs(f["signed"]) >= _AMBIGUOUS]
    _grid_cell = 0.0
    for f in _elig:
        _grid_cell = max(_grid_cell, radius_scale * float(f["offset"]))
    #: [F1] cells store (fragment_index, fragment) so the query can
    #: assemble candidates from the 9 cells alone (sorted by index to
    #: restore original order) instead of scanning every fragment.
    _grid: Dict[Tuple[int, int], List[Tuple[int, Dict[str, Any]]]] = {}
    if _grid_cell > 0.0:
        for _fi, f in enumerate(fragments):
            if abs(f["signed"]) < _AMBIGUOUS:
                continue
            _grid.setdefault(
                (int(math.floor(f["pos"][0] / _grid_cell)),
                 int(math.floor(f["pos"][1] / _grid_cell))), []).append((_fi, f))

    # [F2c] each chain's own sampling step, from its consecutive members
    rows_of: Dict[Any, List[Dict[str, Any]]] = {}
    for f in fragments:
        rows_of.setdefault(f["chain"], []).append(f)
    step_of: Dict[Any, float] = {}
    for chain, rows in rows_of.items():
        rows = sorted(rows, key=lambda z: int(z["index"]))
        gaps = []
        n = len(rows)
        for k in range(n - 1):
            gaps.append(math.hypot(rows[k + 1]["pos"][0] - rows[k]["pos"][0],
                                   rows[k + 1]["pos"][1] - rows[k]["pos"][1]))
        if n > 2 and rows[0].get("closed"):
            gaps.append(math.hypot(rows[0]["pos"][0] - rows[-1]["pos"][0],
                                   rows[0]["pos"][1] - rows[-1]["pos"][1]))
        if gaps:
            step_of[chain] = float(np.median(np.asarray(gaps, dtype=np.float64)))

    for i, f in enumerate(fragments):
        s = f["signed"]
        if abs(s) < _AMBIGUOUS:
            continue
        nx, ny = f["normal"]
        dx, dy = (nx, ny) if s >= 0.0 else (-nx, -ny)
        off = f["offset"]
        tx = f["pos"][0] + dx * off
        ty = f["pos"][1] + dy * off
        radius = max(radius_scale * off, 1e-6)
        best_d = None
        best_g = None
        best_key = None
        # [C1] candidate set: the 3x3 grid cells around the target.  Any
        # fragment within `radius` of (tx, ty) lies in a cell differing
        # from the target's cell by at most one per axis, because the
        # cell width is >= every eligible fragment's radius (cell =
        # max radius): a point two cells away on an axis is more than
        # one cell width -- hence more than `radius` -- from the target
        # on that axis alone.  Iterated in the original fragment order
        # so tie-breaking is unchanged.
        if _grid_cell > 0.0:
            _tc = (int(math.floor(tx / _grid_cell)),
                   int(math.floor(ty / _grid_cell)))
            #: [F1] gather the 9 cells' (idx, g) pairs and sort by idx:
            #: O(k log k) in the candidate count k instead of the old
            #: O(N) scan of all fragments per query.  Sorting restores
            #: exact original iteration order (tie-breaking unchanged);
            #: each fragment lives in exactly one cell, so no dedup.
            _cand = [g for _fi, g in sorted(
                (p for _ci in range(_tc[0] - 1, _tc[0] + 2)
                 for _cj in range(_tc[1] - 1, _tc[1] + 2)
                 for p in _grid.get((_ci, _cj), ())),
                key=lambda p: p[0])]
        else:
            _cand = fragments
        for g in _cand:
            if g is f:
                continue
            # [A8/CO-R11] explicit candidate eligibility: the grid
            # path only buckets eligible fragments, but the
            # _grid_cell == 0 fallback iterates ALL fragments --
            # an ambiguous candidate must never be chosen there.
            if abs(g["signed"]) < _AMBIGUOUS:
                continue
            d_self = math.hypot(g["pos"][0] - f["pos"][0],
                                g["pos"][1] - f["pos"][1])
            if g["chain"] == f["chain"]:
                di = abs(g["index"] - f["index"])
                if f["closed"]:
                    di = min(di, f["n_chain"] - di)
                if di <= exclude:
                    continue
                st = step_of.get(f["chain"])
                if st and d_self < st:
                    # [F2c] closer together than the chain's own sampling step:
                    # the same local piece of one contour, not two flanks.  The
                    # bound is the measured step, so it needs no constant, and
                    # it is strict so that a chain of two members (whose median
                    # step IS their own separation) is not emptied out.
                    continue
            d = math.hypot(g["pos"][0] - tx, g["pos"][1] - ty)
            if d > radius:
                continue
            key = serialize_value(g["alpha"])
            if (best_d is None or d < best_d
                    or (d == best_d and (best_key is None or key < best_key))):
                best_d, best_g, best_key = d, g, key
        if best_g is None:
            continue
        gs = best_g["signed"]
        gnx, gny = best_g["normal"]
        gdx, gdy = (gnx, gny) if gs >= 0.0 else (-gnx, -gny)
        back = (gdx * (f["pos"][0] - best_g["pos"][0])
                + gdy * (f["pos"][1] - best_g["pos"][1]))
        # [F2a] an occlusion needs the two owner sides to diverge; two owner
        # directions inside the alignment tolerance are the same side of the
        # same boundary and carry no relation at all.
        if dx * gdx + dy * gdy > same_side_cos:
            continue
        if gs != 0.0 and back > 0.0:
            f["partner"] = best_g["alpha"]
        else:
            f["neighbor"] = best_g["alpha"]


# -- producer ---------------------------------------------------------------

def fragment_ownership_records(
    chain_dets: Sequence[Any],
    anchor_positions: Optional[Dict[Any, Any]],
    observation: Any = None,
    extraction_scale: float = 0.0,
    t_junction_positions: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """One ownership record per chain member (an oriented edge fragment).

    Record keys: alpha (the fragment's CONTOUR_PEAK anchor), partner (same-figure
    fragment anchor or None), neighbor (occlusion fragment anchor or None),
    signed ([-1, 1]; + = owner on the LEFT of travel), curvature ([-1, 1]),
    arc (member position as a fraction of the chain), strength (|signed|),
    vertex (member index).

    Geometry is carried as non-identity data so a consumer does not have to
    re-derive a second source of truth from the anchors:

    * ``pos`` -- image position (x, y) of the member peak.
    * ``normal`` -- unit LEFT normal of the travel direction, i.e. the side
      the owner is on when ``signed > 0``.
    * ``turn`` -- signed discrete turn in TRAVEL order, normalised by pi/2
      into [-1, 1].  Owner-relative curvature is ``turn * sign(signed)``.
    * ``chain``, ``n_chain``, ``closed`` -- chain membership and closure.

    These keys are derived from the same travel walk as ``signed``; adding
    them changes no existing value.
    """
    if not chain_dets or not anchor_positions:
        return []

    lum = _luminance(observation)
    interior = None
    try:
        from enclosure.interior_field import interior_field_for
        interior = interior_field_for(observation, luminance=lum)
        _note_enclosure_import(True)
    except Exception:
        # [A3] warn-once + recorded flag instead of silent swallow.
        _note_enclosure_import(False)
        interior = None
    median_wl = _median_wavelength(observation)
    if median_wl is None or median_wl <= 0.0:
        base = float(extraction_scale) if extraction_scale > 0.0 else 1.0
        median_wl = base * 0.5
    offset = float(PERPENDICULAR_SCALE) * float(median_wl)
    tjs = _t_junctions(observation, t_junction_positions)
    junction_radius = float(P.BO_PARTNER_RADIUS_SCALE) * offset
    weights = _weights()

    fragments: List[Dict[str, Any]] = []
    for det in sorted(chain_dets, key=_detection_sort_key):
        anchors, positions, _idxs, closed = _travel_members(det, anchor_positions)
        n = len(positions)
        if n < 2:
            continue
        frames = _frame(positions, closed)
        s_local: List[float] = []
        lo_local: List[float] = []
        enc_local: List[float] = []
        for i in range(n):
            fr = frames[i]
            if fr is None:
                s_local.append(0.0)
                lo_local.append(0.0)
                enc_local.append(0.0)
                continue
            nx, ny, curv = fr
            enc_i = _enclosure_cue(interior, positions[i], (nx, ny))
            cues = {
                "convexity": curv,
                "enclosure": enc_i,
                "t_junction": _t_junction_cue(positions[i], (nx, ny), tjs,
                                              junction_radius),
            }
            s_local.append(combine_ownership_logodds(cues, weights))
            lo_local.append(ownership_logodds(cues, weights))
            enc_local.append(float(enc_i) if enc_i is not None else 0.0)
        s_final = _consensus(s_local, frames, closed, positions, tjs,
                             junction_radius)
        # The RAW log-odds get the same consensus smoothing.  They are carried
        # alongside `signed` (which stays the tanh value, so nothing that reads
        # it changes) and are what the calibrated probability is fitted on.
        lo_final = _consensus(lo_local, frames, closed, positions, tjs,
                              junction_radius)
        cal = _calibration()
        chain_key = serialize_value(det.alpha)
        # [B6a] the arc position is ARC-LENGTH normalised (cumulative
        # chord length from the chain start to this vertex, over the
        # chain's total length; a closed ring includes the wrap segment),
        # not the member index fraction -- unevenly spaced peaks of one
        # contour must sit at their geometric positions along it.  Falls
        # back to the index fraction when the chain has no measurable
        # length.
        _segs = [math.hypot(float(positions[k + 1][0]) - float(positions[k][0]),
                            float(positions[k + 1][1]) - float(positions[k][1]))
                 for k in range(n - 1)]
        if closed and n >= 3:
            _segs.append(math.hypot(float(positions[0][0]) - float(positions[-1][0]),
                                    float(positions[0][1]) - float(positions[-1][1])))
        _arc_total = sum(_segs)
        if _arc_total > 0.0 and math.isfinite(_arc_total):
            arc_fracs: List[float] = []
            _cum = 0.0
            for _ai in range(n):
                arc_fracs.append(_cum / _arc_total)
                if _ai < len(_segs):
                    _cum += _segs[_ai]
        else:
            arc_fracs = [(_ai + 0.5) / n for _ai in range(n)]
        for i in range(n):
            fr = frames[i]
            if fr is None:
                continue
            fragments.append(dict(
                alpha=anchors[i],
                pos=positions[i],
                normal=(fr[0], fr[1]),
                curv=fr[2],
                signed=s_final[i],
                logodds=float(lo_final[i]),
                logodds_local=float(lo_local[i]),
                enclosure=float(enc_local[i]),
                # Calibrated on ENCLOSURE, not on the log-odds: Session G
                # measured the raw log-odds magnitude to carry no information
                # about correctness (AUC 0.43-0.53), while |enclosure| carries
                # 0.65 on held-out scenes and separates a silhouette from an
                # occlusion boundary at AUC 0.9997.
                owner_prob=ownership_probability(float(enc_local[i]),
                                                 slope=cal["slope"],
                                                 intercept=cal["intercept"]),
                chain=chain_key,
                index=i,
                n_chain=n,
                closed=closed,
                offset=offset,
                arc=float(arc_fracs[i]),
            ))

    _pair_edges(fragments)

    records: List[Dict[str, Any]] = []
    for f in fragments:
        n = max(1, f["n_chain"])
        # [A2] non-finite record values abstain to the neutral 0.0
        # instead of clamping to +1.0 (a fabricated strong vote).
        signed = _clamp_signed(f["signed"])
        # [B6b] HONEST turn_angle: `curv` is the normalised TURN ANGLE
        # from _frame (turn / (pi/2) into [-1, 1]), not a Menger
        # curvature, and the record now names it so.  `turn` remains as
        # its legacy alias key; `curvature` -- the key the BORDER_
        # OWNERSHIP slot reads -- carries the OWNER-RELATIVE bend
        # turn * sign(signed), so the slot's sign is measured from the
        # owner's side.  A chain where NO vertex measured a turn (a
        # 2-member OPEN chain: no vertex has two neighbours) ABSTAINS
        # with None rather than a fabricated 0.0 -- and CHAIN_MIN_
        # POLYLINE is not raised to hide the case.
        _turn_angle = _clamp_signed(f["curv"])
        if not f["closed"] and int(f["n_chain"]) < 3:
            _turn_angle = None
            _curvature = None
        elif signed == 0.0:
            # [FIX-2] no owner side -> owner-relative curvature is
            # UNDEFINED: multiplying turn by 0.0 reported a sharp 90deg
            # corner as curvature 0.0 ("straight").  Abstain (None ->
            # ABSENT in the v2 writer); turn_angle stays measured.
            _curvature = None
        else:
            _sgn = 1.0 if signed > 0.0 else -1.0
            _curvature = _clamp_signed(_turn_angle * _sgn)
        records.append(dict(
            alpha=f["alpha"],
            partner=f["partner"],
            neighbor=f["neighbor"],
            signed=signed,
            curvature=_curvature,
            arc=float(f.get("arc", (f["index"] + 0.5) / n)),
            strength=abs(signed),
            vertex=int(f["index"]),
            pos=(float(f["pos"][0]), float(f["pos"][1])),
            normal=(float(f["normal"][0]), float(f["normal"][1])),
            turn=_turn_angle,
            turn_angle=_turn_angle,
            chain=f["chain"],
            n_chain=n,
            closed=bool(f["closed"]),
            logodds=float(f["logodds"]),
            logodds_local=float(f["logodds_local"]),
            enclosure=float(f["enclosure"]),
            owner_prob=float(f["owner_prob"]),
        ))
    return records

```

### `contours_ownership/ownership.py:1-268`

```python
"""perception/ownership.py -- the ONE border-ownership reader.

WHY THIS MODULE EXISTS. `BorderOwnershipLens` (fixed_features/v2.py) emits
one detection per sampled boundary vertex with signature (arity 4):

    (arc_pos_bin, signed_dir_bin, curvature_bin, strength_bin)

`signed_dir_bin` is `_q_signed(signed_dir, max_bins=8)`, i.e. a SIGNED SCALAR
in [-1, 1] mapped to 0..7 -- NOT an angle, and NOT a cyclic direction. Three
readers in the tree disagreed about that slot:

  * fixed_features/v2.py ContourLens: treated it as an 8-bin direction over
    2*pi and compared it with an edge bearing (a category error);
  * orchestration/binder.py `_run_border_ownership_edge`: treated it as an
    AXIAL angle over pi: `(bin + 0.5) * pi / 8` (a category error);
  * orchestration/binder.py `_bo_depth_constraints`: `(bin + 0.5)/8*2 - 1`, a
    signed scalar -- the ONLY reading that matches the producer.

This module is the single source of truth for that decode, so the readers
cannot drift again. The signed scalar is the edge-level FIGURE-GROUND signal:
`signed_dir > 0` means the detection's entity (its `alpha`) is the figure side
of the boundary, `< 0` means the named neighbour in `rho` ("neighbor") is.

SIGN + TRAVEL-ORDER NOTE. The producer `fragment_ownership_records`
(contours_ownership/fragment_ownership.py) walks each chain in TRAVEL order
(closed chains reordered by `order_ring_positions`), rotates the tangent
+90 deg to get the LEFT normal, and emits `signed > 0` when the figure is
on that left side (equivalently: this detection's entity `alpha` is the
figure). `fixed_features/v2.py` ContourLens consumes the SAME scalar with the same
convention (neighbour side `cross = t x d` against `signed`). Two nearby
detections with opposite figure side, or with opposite travel direction
across the same physical boundary, therefore produce OPPOSITE signed
values; combining them by the strength-weighted mean in
`matching/m70/placemap.py::_graph_flags` cancels them to 0.0 (conflicting /
ambiguous ownership -- intentionally neutral, never a guessed side).

SIGNED EDGE VOCABULARY. A border belongs to exactly one of its two flank
owners. We expose `figure_ground_pair` so the binder can emit the relation as
a SIGNED edge: positive coupling binds the border to the figure it owns and
negative coupling (OCCLUSION, sign=-1) marks the ground / T-occlusion side.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
    "BO_BINS",
    "ownership_signed",
    "ownership_strength",
    "figure_ground_pair",
    "combine_ownership_cues",
    "combine_ownership_logodds",
    "ownership_logodds",
    "ownership_probability",
]

#: Bin count of the signed-direction slot (the producer's `_q_signed(..., 8)`).
BO_BINS = 8


def _quantized(det: Any) -> Tuple[float, ...]:
    q = getattr(getattr(det, "sigma", None), "quantized", None)
    return tuple(q) if q else ()


def ownership_signed(det: Any) -> float:
    """The signed figure-ground value of a BorderOwnership detection, in
    [-1, 1]: +1 = the entity (`alpha`) is the figure, -1 = the neighbour is.
    Decoded as the bin CENTRE of the `_q_signed(..., 8)` slot, matching the
    producer and `_bo_depth_constraints`."""
    q = _quantized(det)
    if len(q) < 2:
        return 0.0
    return (float(q[1]) + 0.5) / BO_BINS * 2.0 - 1.0


def _neighbor(det: Any) -> Optional[Any]:
    for role in getattr(det, "rho", ()) or ():
        if len(role) >= 2 and role[0] == "neighbor":
            return role[1]
    return None


def _weighted_logodds_sum(
    cues: Mapping[str, Optional[float]],
    weights: Mapping[str, float],
) -> float:
    """Shared weighted log-odds loop [C1/CO-R6 dedupe].

    ``ownership_logodds`` returns this raw; ``combine_ownership_logodds``
    squashes it through ``tanh``.  Non-finite cues abstain (a NaN
    clamped to +/-0.999 would fabricate a maximal vote).
    """
    total = 0.0
    for name, w in weights.items():
        v = cues.get(name)
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            continue
        v = max(-0.999, min(0.999, fv))
        total += float(w) * math.log((1.0 + v) / (1.0 - v))
    return float(total)


def ownership_logodds(
    cues: Mapping[str, Optional[float]],
    weights: Mapping[str, float],
) -> float:
    """The UNSQUASHED log-odds of "the owner is on the LEFT of travel".

    This is the quantity ``combine_ownership_logodds`` feeds to ``tanh``.  The
    tanh is kept for the legacy graded value, but it is NOT a confidence: it
    compresses any real evidence into a narrow band near zero whenever the
    cues disagree (Session F measured p10 0.20, p50 0.214, max 0.347 over 552
    detections -- a 0.15-wide range that gates nothing).

    The raw sum is the actual evidence.  It is unbounded, so a single strong
    vote is not squashed into the same band as three weak ones, and it is the
    input the calibrated probability below is fitted on.
    """
    return _weighted_logodds_sum(cues, weights)


def ownership_probability(evidence: float, *,
                          slope: float = 1.0,
                          intercept: float = 0.0) -> float:
    """P(owner side is correct) from a graded ownership statistic.

    ``evidence`` is the statistic the calibration selected (Session G: the
    multi-scale ENCLOSURE magnitude, because the raw log-odds magnitude was
    measured to carry no information about correctness -- AUC 0.43-0.53 --
    while |enclosure| carries AUC 0.65 on held-out scenes and separates a
    silhouette from an occlusion boundary at AUC 0.9997).  The shape is
    ``sigmoid(slope * |evidence| + intercept)``: the SIGN of the ownership
    claim is the claim itself, so confidence can only depend on magnitude.

    ``slope`` and ``intercept`` are fitted on the synthetic occlusion corpus
    against the renderer's object ids and recorded in
    ``parameters/_ownership_calibration.json``; the defaults are monotone so
    an uncalibrated caller gets a graded, not a false, reading.
    """
    x = abs(float(evidence))
    z = float(slope) * x + float(intercept)
    if z >= 60.0:
        return 1.0
    if z <= -60.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def combine_ownership_logodds(
    cues: Mapping[str, Optional[float]],
    weights: Mapping[str, float],
) -> float:
    """Log-odds (logit) combination of the per-fragment ownership cues.

    Each cue is a signed evidence in [-1, 1] for "the owner is on the LEFT of
    the travel direction" (+1) vs "on the right" (-1); 0 is a non-vote. The cue
    is read as a probability-like quantity and mapped to log-odds via the logit
    `log((1+v)/(1-v))`, weighted, and the summed log-odds is squashed back with
    `tanh` -- so independent agreements reinforce sub-linearly and a single
    strong dissenter cannot flip a well-supported side. A `None` cue (no
    evidence) is omitted, never treated as a 0.0 vote, so its weight does not
    dilute the survivors.

    The weights are the `BO_LOGODDS_WEIGHTS` family, fitted by logistic
    regression on a synthetic ground-truth corpus (known convex, concave and
    occluding layouts). This is the C3 combiner for the fragment producer;
    `combine_ownership_cues` remains the equal-authority mean used elsewhere.
    """
    total = _weighted_logodds_sum(cues, weights)
    if not math.isfinite(total):
        return 0.0
    return max(-1.0, min(1.0, math.tanh(total)))


# ---------------------------------------------------------------------------
# [F1] The three names `__all__` advertised and the module never defined.
#
# `from perception.ownership import *` raised AttributeError, and any binder
# call to `figure_ground_pair(det)` -- the SIGNED figure-ground edge this module
# exists to be the single reader of -- raised AttributeError too.  That these
# were lost rather than never written is visible in the body: `_neighbor(det)`,
# the reader `figure_ground_pair` needs in order to name the occluded side, was
# defined and had no caller at all.
# ---------------------------------------------------------------------------

#: One bin centre step of the signed slot.  `_q_signed` maps a true 0.0 to bin 4,
#: which decodes to +1/BO_BINS, so "no claim" is not readable as exactly zero:
#: anything within one bin step of zero is inside the quantiser's own resolution
#: and must be an abstention, not a weak vote for a side.
SIGNED_DEADZONE = 1.0 / BO_BINS


def ownership_strength(det: Any) -> float:
    """Magnitude of the ownership claim, in [0, 1].

    ``abs(ownership_signed(det))`` -- the SIGN of the decode is the claim (which
    flank owns the border) and the magnitude is how far from the dead centre of
    the slot it sits, i.e. the only confidence the quantised producer preserved.
    It is NOT a probability: ``ownership_probability`` is the calibrated reading
    and is fitted on the enclosure statistic, not on this magnitude (Session G
    measured the raw magnitude to carry no information about correctness, AUC
    0.43-0.53).
    """
    return abs(ownership_signed(det))


def combine_ownership_cues(
    cues: Mapping[str, Optional[float]],
    weights: Mapping[str, float],
) -> float:
    """Equal-authority mean of the signed ownership cues, in [-1, 1].

    The other combiner in this module (``combine_ownership_logodds``) weights
    the cues by the fitted ``BO_LOGODDS_WEIGHTS`` and squashes the sum; this one
    is the equal-authority mean its docstring refers to, for callers that must
    not inherit a fitted weighting.  ``weights`` is accepted and deliberately
    IGNORED so the two combiners are drop-in for one another -- a caller that
    passes a weighting gets the mean anyway, which is the point of naming it
    "equal authority".

    A ``None`` cue is omitted, never read as a 0.0 vote, so a cue that has no
    evidence does not dilute the ones that do.  With no voting cue at all the
    result is 0.0 (a non-vote).
    """
    # [A2] non-finite cues abstain like None (never clamp NaN to +1.0).
    votes = [max(-1.0, min(1.0, float(v)))
             for v in cues.values()
             if v is not None and math.isfinite(float(v))]
    if not votes:
        return 0.0
    return float(sum(votes) / len(votes))


def figure_ground_pair(det: Any) -> Optional[Tuple[Any, int]]:
    """The border as a SIGNED edge ``(other, sign)``, or None to abstain.

    The module contract: positive coupling binds the border to the figure it
    owns, negative coupling marks the ground / T-occlusion side.

    * ``signed > 0`` -- this detection's entity is the figure, so the named
      neighbour is the occluded side: ``(neighbor, -1)``.  This is the OCCLUSION
      edge, and it is the only place in the tree where the sign -1 is minted.
    * ``signed < 0`` -- the neighbour is the figure, so this detection's own
      entity is the ground side and the binding edge is ``(entity, +1)``.
    * ``|signed| <= SIGNED_DEADZONE`` -- inside one bin step of the slot's
      centre, i.e. the producer did not commit to a side: abstain (None).  A
      true 0.0 decodes to +1/BO_BINS, so testing for exact zero here would read
      every abstention as a weak vote for the entity's own side.
    * ``signed > 0`` with no neighbour named -- there is no other flank to bind
      the border to, so there is no edge to emit: abstain.

    No truth, no object class: the decode, the detection's own alpha and the
    ``neighbor`` role in its rho.
    """
    s = ownership_signed(det)
    if abs(s) <= SIGNED_DEADZONE:
        return None
    if s > 0.0:
        other = _neighbor(det)
        if other is None:
            return None
        return (other, -1)
    return (getattr(det, "alpha", None), +1)

```

### `contours_ownership/polar.py:162-167` — def `_angle_diff`

```python
def _angle_diff(a: float, b: float) -> float:
    """Signed shortest angular difference a − b, in (−π, π]."""
    d = (a - b) % (2.0 * math.pi)
    if d > math.pi:
        d -= 2.0 * math.pi
    return d
```

### `contours_ownership/polar.py:169-172` — def `_axial_angle_diff`

```python
def _axial_angle_diff(a: float, b: float) -> float:
    """Absolute shortest distance between two axial angles (mod pi)."""
    d = abs((a % math.pi) - (b % math.pi))
    return min(d, math.pi - d)
```

### `contours_ownership/polar.py:6-7` — def `_axial_wrap_sf`

```python
def _axial_wrap_sf(x: float) -> float:
    return (x + math.pi / 2.0) % math.pi - math.pi / 2.0
```

### `contours_ownership/polar.py:9-21` — def `signed_menger`

```python
def signed_menger(p1, p2, p3, c) -> float:
    """Menger curvature 4A/(abc); + when the arc bends TOWARD reference point c.
    Traversal-direction independent. NOTE: c = object centroid is a shortcut for
    'object interior'; pass a figure-side reference (see inside_points) for
    non-convex objects."""
    a = math.hypot(p2[0]-p1[0], p2[1]-p1[1]); b = math.hypot(p3[0]-p2[0], p3[1]-p2[1])
    d = math.hypot(p3[0]-p1[0], p3[1]-p1[1])
    if a < 1e-9 or b < 1e-9 or d < 1e-9:
        return 0.0
    turn = (p2[0]-p1[0])*(p3[1]-p2[1]) - (p2[1]-p1[1])*(p3[0]-p2[0])
    side = (p3[0]-p1[0])*(c[1]-p1[1]) - (p3[1]-p1[1])*(c[0]-p1[0])
    s = ((turn > 0) - (turn < 0)) * ((side > 0) - (side < 0))
    return 2.0 * abs(turn) / (a * b * d) * s
```

### `contracts/_text.py:493-493` — const `AF_GAIN`

```python
AF_GAIN = 1.0
```

### `contracts/_text.py:489-489` — const `AF_LONGITUDINAL_MULT`

```python
AF_LONGITUDINAL_MULT = 3.0
```

### `contracts/_text.py:485-485` — const `AF_MAX_DELTA_THETA`

```python
AF_MAX_DELTA_THETA = math.pi / GABOR_N_THETA
```

### `contracts/_text.py:487-487` — const `AF_PERP_FRAC`

```python
AF_PERP_FRAC = 0.3
```

### `contracts/_text.py:491-491` — const `AF_SIGMA_THETA`

```python
AF_SIGMA_THETA = 0.15
```

### `contracts/_text.py:792-793` — const `BOUNDARY_CIRCULARITY_RADIAL`

```python
BOUNDARY_CIRCULARITY_RADIAL: bool = os.environ.get(
    "BOUNDARY_CIRCULARITY_RADIAL", "1") != "0"
```

### `contracts/_text.py:225-225` — const `BO_CALIBRATION_INTERCEPT`

```python
BO_CALIBRATION_INTERCEPT: float = 0.0
```

### `contracts/_text.py:223-223` — const `BO_CALIBRATION_SLOPE`

```python
BO_CALIBRATION_SLOPE: float = 1.0
```

### `contracts/_text.py:211-211` — const `BO_CONSENSUS_WINDOW_FRAC`

```python
BO_CONSENSUS_WINDOW_FRAC: float = 0.25
```

### `contracts/_text.py:213-213` — const `BO_CORNER_FLIP_MIN_TURN`

```python
BO_CORNER_FLIP_MIN_TURN: float = 0.5
```

### `contracts/_text.py:236-236` — const `BO_LOGODDS_WEIGHTS`

```python
BO_LOGODDS_WEIGHTS: dict = {"convexity": 1.0, "enclosure": 1.2, "t_junction": 0.8}
```

### `contracts/_text.py:221-221` — const `BO_PARTNER_EXCLUDE_NEIGHBOURS`

```python
BO_PARTNER_EXCLUDE_NEIGHBOURS: int = 2
```

### `contracts/_text.py:219-219` — const `BO_PARTNER_RADIUS_SCALE`

```python
BO_PARTNER_RADIUS_SCALE: float = 2.0
```

### `contracts/_text.py:230-230` — const `BO_SURROUND_PROBES`

```python
BO_SURROUND_PROBES: tuple = (1.0, 2.0, 4.0)
```

### `contracts/_text.py:55-55` — const `CHAIN_MIN_POLYLINE`

```python
CHAIN_MIN_POLYLINE = 3
```

### `contracts/_text.py:695-695` — const `COCIRCULAR_WEIGHT`

```python
COCIRCULAR_WEIGHT: float = 0.25
```

### `contracts/_text.py:693-693` — const `COCIRCULAR_WIDE_SIGMA_FRAC`

```python
COCIRCULAR_WIDE_SIGMA_FRAC: float = 2.0
```

### `contracts/_text.py:669-669` — const `CONTOUR_COS_POWER`

```python
CONTOUR_COS_POWER: float = 2.0
```

### `contracts/_text.py:679-679` — const `CONTOUR_INTERIOR_PERCENTILE`

```python
CONTOUR_INTERIOR_PERCENTILE: float = 99.5
```

### `contracts/_text.py:677-677` — const `CONTOUR_MAX_SEEDS`

```python
CONTOUR_MAX_SEEDS: int = 180
```

### `contracts/_text.py:675-675` — const `CONTOUR_MAX_TRACING_STEPS`

```python
CONTOUR_MAX_TRACING_STEPS: int = 350
```

### `contracts/_text.py:681-681` — const `CONTOUR_MIN_ABS_STRENGTH`

```python
CONTOUR_MIN_ABS_STRENGTH: float = 1e-3
```

### `contracts/_text.py:673-673` — const `CONTOUR_MIN_LENGTH`

```python
CONTOUR_MIN_LENGTH: int = 12
```

### `contracts/_text.py:497-497` — const `CONTOUR_PEAK_COHERENCE_CLIP`

```python
CONTOUR_PEAK_COHERENCE_CLIP = 0.4925
```

### `contracts/_text.py:495-495` — const `CONTOUR_PEAK_STRENGTH_CLIP`

```python
CONTOUR_PEAK_STRENGTH_CLIP = 29.84
```

### `contracts/_text.py:667-667` — const `CONTOUR_SIGMA_DIST`

```python
CONTOUR_SIGMA_DIST: float = 3.5
```

### `contracts/_text.py:665-665` — const `CONTOUR_SIGMA_THETA`

```python
CONTOUR_SIGMA_THETA: float = 0.45
```

### `contracts/_text.py:671-671` — const `CONTOUR_STRENGTH_THRESHOLD`

```python
CONTOUR_STRENGTH_THRESHOLD: float = 0.12
```

### `contracts/_text.py:705-705` — const `CURVATURE_MAX_RADIUS_FRAC`

```python
CURVATURE_MAX_RADIUS_FRAC: float = 2.0
```

### `contracts/_text.py:416-416` — const `DIVISIVE_ANISO_POOL_RADIUS`

```python
DIVISIVE_ANISO_POOL_RADIUS = 16.0   # px; NOT DIVISIVE_POOL_RADIUS
```

### `contracts/_text.py:400-400` — const `DIVISIVE_POOL_SIGMA`

```python
DIVISIVE_POOL_SIGMA = 2.0
```

### `contracts/_text.py:396-396` — const `DIVISIVE_SIGMA`

```python
DIVISIVE_SIGMA = 0.1
```

### `contracts/_text.py:414-414` — const `DIVISIVE_SIGMA_SF`

```python
DIVISIVE_SIGMA_SF = 0.8             # log2 spatial-frequency width
```

### `contracts/_text.py:410-410` — const `DIVISIVE_SIGMA_THETA`

```python
DIVISIVE_SIGMA_THETA = 1.2          # orientation pooling width, radians
```

### `contracts/_text.py:404-404` — const `DIVISIVE_W_CROSS`

```python
DIVISIVE_W_CROSS = 0.3
```

### `contracts/_text.py:402-402` — const `DIVISIVE_W_SPATIAL`

```python
DIVISIVE_W_SPATIAL = 0.7
```

### `contracts/_text.py:575-575` — const `ENDSTOP_ENERGY_FRAC`

```python
ENDSTOP_ENERGY_FRAC: float = 0.25
```

### `contracts/_text.py:701-701` — const `ENDSTOP_ENERGY_K`

```python
ENDSTOP_ENERGY_K: float = 3.0
```

### `contracts/_text.py:703-703` — const `ENDSTOP_EPS_Q`

```python
ENDSTOP_EPS_Q: float = 0.00595069462503979
```

### `contracts/_text.py:573-573` — const `ENDSTOP_FLANK_KAPPA`

```python
ENDSTOP_FLANK_KAPPA: float = 1.5
```

### `contracts/_text.py:697-697` — const `ENDSTOP_MAX_RADIUS_FRAC`

```python
ENDSTOP_MAX_RADIUS_FRAC: float = 2.0
```

### `contracts/_text.py:581-581` — const `ENDSTOP_NMS_MULT`

```python
ENDSTOP_NMS_MULT: float = 2.0
```

### `contracts/_text.py:583-583` — const `ENDSTOP_RIM_FRAC`

```python
ENDSTOP_RIM_FRAC: float = 1.0
```

### `contracts/_text.py:729-729` — const `FE_SUBPIXEL_PEAK_POS`

```python
FE_SUBPIXEL_PEAK_POS: bool = False
```

### `contracts/_text.py:371-371` — const `FFT_KERNEL_THRESHOLD`

```python
FFT_KERNEL_THRESHOLD = 31
```

### `contracts/_text.py:412-412` — const `FIELD_DIVISIVE_THETA_SELECTIVE`

```python
FIELD_DIVISIVE_THETA_SELECTIVE: bool = True
```

### `contracts/_text.py:390-390` — const `FIELD_THREADS`

```python
FIELD_THREADS = 4
```

### `contracts/_text.py:663-663` — const `FRONT_END_REF_DIAGONAL_PX`

```python
FRONT_END_REF_DIAGONAL_PX: float = 362.0386719678744  # sqrt(256^2 + 256^2)
```

### `contracts/_text.py:335-335` — const `GABOR_ASPECT`

```python
GABOR_ASPECT = 0.5
```

### `contracts/_text.py:337-337` — const `GABOR_KERNEL_MAX`

```python
GABOR_KERNEL_MAX = 113
```

### `contracts/_text.py:339-341` — const `GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`

```python
GABOR_KERNEL_SIZE_FROM_MAX_SIGMA: bool = (
    os.environ.get("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "1") == "1"
)
```

### `contracts/_text.py:323-323` — const `GABOR_N_SF`

```python
GABOR_N_SF = 5
```

### `contracts/_text.py:321-321` — const `GABOR_N_THETA`

```python
GABOR_N_THETA = 12
```

### `contracts/_text.py:331-331` — const `GABOR_SF_MAX`

```python
GABOR_SF_MAX = 0.35
```

### `contracts/_text.py:329-329` — const `GABOR_SF_MIN`

```python
GABOR_SF_MIN = 0.06
```

### `contracts/_text.py:333-333` — const `GABOR_SIGMA_X_FRAC`

```python
GABOR_SIGMA_X_FRAC = 0.56
```

### `contracts/_text.py:507-507` — const `INTERIOR_PROBE_PX`

```python
INTERIOR_PROBE_PX: float = 3.0
```

### `contracts/_text.py:67-67` — const `OCCLUSION_MIN_CONFIDENCE`

```python
OCCLUSION_MIN_CONFIDENCE = 0.4
```

### `contracts/_text.py:707-707` — const `PEAK_ANCHOR_BASE`

```python
PEAK_ANCHOR_BASE: int = 1_000_000_000
```

### `contracts/_text.py:691-691` — const `PEAK_MIN_INTEGRATION_ABS`

```python
PEAK_MIN_INTEGRATION_ABS: float = 0.048
```

### `contracts/_text.py:689-689` — const `PEAK_MIN_INTEGRATION_FRAC`

```python
PEAK_MIN_INTEGRATION_FRAC: float = 0.15
```

### `contracts/_text.py:686-686` — const `PEAK_RIDGE_SPACING_FRAC`

```python
PEAK_RIDGE_SPACING_FRAC: float = 1.0
```

### `contracts/_text.py:57-57` — const `T_JUNCTION_MAX_GAP`

```python
T_JUNCTION_MAX_GAP = 6.0
```

### `contracts/_text.py:59-59` — const `T_JUNCTION_MAX_PERP_DEV`

```python
T_JUNCTION_MAX_PERP_DEV = 0.5
```

### `contracts/_text.py:61-61` — const `T_JUNCTION_MIN_FOREIGN_ARC`

```python
T_JUNCTION_MIN_FOREIGN_ARC = 10.0
```

### `contracts/hashing.py:176-182` — def `_detection_sort_key`

```python
def _detection_sort_key(d: Detection) -> Tuple[Any, ...]:
    return (
        d.k,
        _node_signature_hash(d.sigma),
        serialize_value(d.alpha),
        d.t,
    )
```

### `contracts/hashing.py:157-168` — def `clamp`

```python
def clamp(x: float, lo: float, hi: float) -> float:
    # [A2] NaN-safe: max(lo, min(hi, nan)) == hi would fabricate a maximal
    # reading from missing evidence.  NaN returns the lo bound (the
    # neutral floor); +/-inf still saturate to hi/lo naturally.
    # [FIX-2] WARNING for SIGNED callers: at lo=-1 the returned floor is
    # bin 0 -- a maximal NEGATIVE vote.  Signed callers must
    # math.isfinite-guard before clamping (see fixed_features/base.py
    # _run_position / _run_orientation_gabor).
    x = float(x)
    if x != x:
        return float(lo)
    return max(lo, min(hi, x))
```

### `contracts/hashing.py:87-110` — def `serialize_value`

```python
def serialize_value(value: Any) -> bytes:
    """Universal deterministic serialization for heterogeneous role values."""
    if isinstance(value, bool):
        return serialize_int(1 if value else 0)
    elif isinstance(value, int):
        return serialize_int(value)
    elif isinstance(value, float):
        return serialize_float(value)
    elif isinstance(value, str):
        return serialize_bytes(value.encode("utf-8"))
    elif isinstance(value, bytes):
        return serialize_bytes(value)
    elif hasattr(value, "serialize") and callable(value.serialize):
        return value.serialize()
    elif isinstance(value, tuple):
        return serialize_tuple([serialize_value(v) for v in value])
    elif isinstance(value, (set, frozenset)):
        return serialize_set([serialize_value(v) for v in value])
    elif isinstance(value, list):
        return serialize_tuple([serialize_value(v) for v in value])
    elif value is None:
        return b"\x00"
    else:
        return serialize_bytes(f"{type(value).__name__}:{value}".encode("utf-8"))
```

### `contracts/population.py:78-93` — def `soft_bump_bins`

```python
def soft_bump_bins(center_bins: float, axis: PopAxis) -> Tuple[float, ...]:
    """A normalised tuning bump centred at `center_bins` (a continuous bin index).

    Deterministic Gaussian profile; circular axes wrap. Returns an L1-normalised
    tuple of length `axis.n_bins`.
    """
    n = axis.n_bins
    s = axis.sigma_bins
    act = []
    for j in range(n):
        d = _wrapped_bin_distance(j - center_bins, n, axis.circular)
        act.append(math.exp(-0.5 * (d / s) ** 2))
    total = sum(act)
    if total <= 0.0:
        return tuple(1.0 / n for _ in range(n))
    return tuple(a / total for a in act)
```

### `contracts/registries.py:444-444` — const `CONTOUR_PEAK_STRENGTH_Z_SCALE`

```python
CONTOUR_PEAK_STRENGTH_Z_SCALE: float = 25.0
```

### `contracts/registries.py:1134-1139` — def `population_axis`

```python
def population_axis(class_name: str, axis_name: str) -> Optional[PopAxis]:
    """ONE axis of a class, by NAME (None when the class declares none)."""
    for ax in POPULATION_AXES.get(class_name) or ():
        if ax.name == axis_name:
            return ax
    return None
```

### `contracts/types.py:680-810` — class `Detection`

```python
class Detection:
    """Frozen value object for lens/binder-emitted detections.

    Deliberately NOT a @dataclass. The dataclass decorator's interaction
    with class-body __hash__ / __eq__ has produced a tp_hash desync on
    Python 3.11.9 where hash(d) dispatches to a slot wrapper instead of
    the class-dict __hash__, silently bypassing the cached serialized
    hash. An explicit class with __slots__ guarantees the declared
    methods are the ones actually invoked by hash() and ==.
    """

    __slots__ = (
        "k",
        "source_layer",
        "scale",
        "sigma",
        "alpha",
        "z",
        "t",
        "rho",
        "substrate_hash",
        "_hash_cache",
        "_curv_profile",
        # [STAGE 6 / R1] a ContourFragment's own midpoint and chord direction.
        # Carried like `_curv_profile`: not part of the signature, the
        # equality or the hash, so the node is the same node.  Read by
        # perception/attachment.py.
        "_frag_mid",
        "_frag_tangent",
        "_frag_host_arc",
        # [MISSION 6] A detection's OWN measured place position, in pixels.
        #
        # The node position used to be looked up in the step map by
        # `d.alpha`, and for the tiling lenses that key is the REGION index,
        # so every node took the region CENTROID.  A lens that measures a
        # better position (the Gabor pixel anchor, the keypoint layer) had
        # nowhere to put it.  Carried like `_frag_mid`: not part of the
        # signature, equality or hash, so the node is the same node and a
        # dark flag cannot move a single default bit.
        "_place_pos",
        # [L11] A keypoint detection's OWN anisotropy side-car:
        # (theta_normal, var_across, var_along, dim) in the keypoint's
        # frame.  Carried like `_place_pos`: not part of the signature,
        # the equality or the hash, so the node is the same node and a
        # dark flag cannot move a single default bit.  Read only by
        # opt-in anisotropic-kp consumers (deform / correspondence /
        # memory attention) as a measurement side-car.
        "_kp_aniso",
        # [M60-C / C3] The ORDER-ALONG-CHAIN successor of a Contour landmark.
        #
        # A contour chain is the grouping BACKBONE; the identity lives in the
        # curvature landmarks ON it, and their ORDER along the chain is the one
        # relation that says "this landmark precedes that one". Without it the
        # binder can only relate contour pairs by proximity -- which is what
        # CURVATURE_SIGN_CONTINUITY turned out to be doing (see C3), because the
        # chirality gate it rests on is constant on this corpus and the gate
        # therefore passes for every pair within 2R.
        #
        # Held WITHOUT duplicate mass: the value is the tuple
        #     (member_ordinal, arc_offset_wavelengths, turn_radians, closed)
        # for the successor member, and the successor is derived from `rho`'s
        # own ordinals, so it adds ORDER and no new node. Carried like
        # `_curv_profile`: not part of the signature, equality or hash, so the
        # contour node is the same node and a dark flag moves no default bit.
        "_chain_successor",
    )

    def __init__(
        self,
        k: str,
        source_layer: int,
        scale: int,
        sigma: TypedSignature,
        alpha: Any,
        z: float,
        t: int,
        rho: Tuple[Tuple, ...],
        substrate_hash: int = 0,
    ):
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "source_layer", source_layer)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "substrate_hash", substrate_hash)
        object.__setattr__(self, "_curv_profile", None)
        object.__setattr__(self, "_frag_mid", None)
        object.__setattr__(self, "_frag_tangent", None)
        object.__setattr__(self, "_frag_host_arc", None)
        object.__setattr__(self, "_place_pos", None)
        object.__setattr__(self, "_kp_aniso", None)
        object.__setattr__(self, "_chain_successor", None)
        object.__setattr__(
            self, "_hash_cache", hash_64_signed(serialize_detection(self))
        )

    def __setattr__(self, name, value):
        raise AttributeError(f"Detection is immutable; cannot set attribute {name!r}")

    def __delattr__(self, name):
        raise AttributeError(
            f"Detection is immutable; cannot delete attribute {name!r}"
        )

    def __hash__(self) -> int:
        return self._hash_cache

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Detection):
            return NotImplemented
        return (
            self.k == other.k
            and self.source_layer == other.source_layer
            and self.scale == other.scale
            and self.sigma == other.sigma
            and self.alpha == other.alpha
            and serialize_float(self.z) == serialize_float(other.z)
            and self.t == other.t
            and self.rho == other.rho
            and self.substrate_hash == other.substrate_hash
        )

    def __repr__(self) -> str:
        return (
            f"Detection(k={self.k!r}, source_layer={self.source_layer}, "
            f"scale={self.scale}, z={self.z}, t={self.t}, "
            f"substrate_hash={self.substrate_hash})"
        )
```

### `contracts/types.py:335-397` — class `TypedSignature`

```python
class TypedSignature:
    kind: str
    type_tag: str = ""
    hash_value: int = 0
    class_: str = ""
    relation: str = ""
    quantized: Tuple[float, ...] = ()
    # [POPULATION CODING] Graded activity vectors, one per declared axis (see
    # core/registries.POPULATION_AXES). Deliberately EXCLUDED from the byte
    # serialization / hash / equality: the quantized bins are the coarse INDEX
    # (node identity, edge extraction), while the population is the graded
    # truth the similarity reads. Empty => bins-only (all legacy signatures).
    population: Tuple[Tuple[float, ...], ...] = ()

    def __post_init__(self):
        b = _typed_signature_bytes(self)
        object.__setattr__(self, "_bytes_cache", b)
        object.__setattr__(self, "_hash_cache", hash_64_signed(b))

    @staticmethod
    def opaque(type_tag: str, hash_value: int) -> "TypedSignature":
        return TypedSignature(kind="OPAQUE", type_tag=type_tag, hash_value=hash_value)

    def __hash__(self) -> int:
        return self._hash_cache

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TypedSignature):
            return False
        if self.kind != other.kind:
            return False
        if self.kind == "CANONICAL":
            return (
                self.class_ == other.class_
                and self.relation == other.relation
                and self.quantized == other.quantized
            )
        return self.type_tag == other.type_tag and self.hash_value == other.hash_value

    def serialize(self) -> bytes:
        return self._bytes_cache

    def compatible(self, other) -> bool:
        """Structural compatibility (§A.6): CANONICAL signatures match on
        class, relation, and quantized arity regardless of values."""
        if self.kind == "CANONICAL" and getattr(other, "kind", None) == "CANONICAL":
            return (
                self.class_ == other.class_
                and self.relation == other.relation
                and len(self.quantized) == len(other.quantized)
            )
        return False

    def similarity(self, other, context: Any = None) -> float:
        """Phase A dispatcher: Gaussian (default) or legacy linear L1.

        SIMILARITY_MODE is snapshotted at import (see _SIM_MODE). Both
        branches preserve the §2.21.5 contract (OPAQUE hash equality,
        CANONICAL class/relation/arity gate, unregistered class → 0.0).
        """
        base = _SIMILARITY_IMPL(self, other, context=context)
        from contracts.graded_features import feature_similarity
        return feature_similarity(self, other, base)
```
