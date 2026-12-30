### `perception/contour_structure.py:1-729`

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

import parameters as P
from core.hashing import (  # noqa: F401
    clamp,
)
from perception.polar import (  # noqa: F401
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

def _moore_neighbor_trace(
    coords: List[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """[v9/v10] Moore-Neighbor boundary tracing.

    Returns the OUTER contour as an ordered list of (r, c) pixels,
    traversed clockwise from the topmost-leftmost boundary pixel. Uses
    a simplified stopping criterion (halts upon re-entering the start
    pixel). For non-simple boundaries, the trace may halt early, but
    the closure check (trace[0] == trace[-1]) safely rejects them as [].

    CONVENTION: prev_dir_idx is the DIRECTION OF MOTION (set to
    found_idx after each move), not the backtrack direction. Scan start
    offset is +5 (backtrack +4, one clockwise step past it).

    Returns [] on any failure (sentinel — callers treat as "not traced"):
      - region area < 3;
      - fewer than 3 boundary pixels;
      - start pixel is isolated;
      - trace length < 3;
      - trace length < len(boundary) // 3;
      - trace does not close.
    """
    if len(coords) < 3:
        return []
    coord_set = set(coords)

    def _is_boundary(r: int, c: int) -> bool:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if (r + dr, c + dc) not in coord_set:
                return True
        return False

    boundary = [(r, c) for (r, c) in coords if _is_boundary(r, c)]
    if len(boundary) < 3:
        return []

    start = min(boundary, key=lambda p: (p[0], p[1]))
    bnd_set = set(boundary)
    assert start in bnd_set, "start pixel must be in bnd_set"

    dirs = [
        (0, -1), (-1, -1), (-1, 0), (-1, 1),
        (0, 1), (1, 1), (1, 0), (1, -1),
    ]

    prev_dir_idx = 0
    found = False
    for k in range(8):
        di = (prev_dir_idx + k) % 8
        dr, dc = dirs[di]
        if (start[0] + dr, start[1] + dc) in bnd_set:
            prev_dir_idx = di
            found = True
            break
    if not found:
        return []

    trace = [start]
    trace_set: Set[Tuple[int, int]] = {start}
    curr = start
    max_steps = 8 * len(boundary) + 8
    for _ in range(max_steps):
        search_start = (prev_dir_idx + 5) % 8
        found_idx = None
        for k in range(8):
            di = (search_start + k) % 8
            dr, dc = dirs[di]
            nxt = (curr[0] + dr, curr[1] + dc)
            if nxt in bnd_set:
                found_idx = di
                break
        if found_idx is None:
            break
        dr, dc = dirs[found_idx]
        nxt = (curr[0] + dr, curr[1] + dc)
        if nxt == start and len(trace) >= 3:
            trace.append(start)
            break
        if nxt in trace_set:
            trace.append(nxt)
            break
        trace.append(nxt)
        trace_set.add(nxt)
        curr = nxt
        prev_dir_idx = found_idx

    if len(trace) < 3:
        return []
    if len(trace) < len(boundary) // 3:
        return []
    if trace[0] != trace[-1]:
        return []
    return trace

def _detect_t_junctions(
    regions: List[Dict[str, Any]],
) -> List[Tuple[int, int, Tuple[float, float], float]]:
    """[v9] Geometric T-junction detection. Returns
    [(stem_region_idx, top_region_idx, contact_point, confidence)]."""
    tjs: List[Tuple[int, int, Tuple[float, float], float]] = []
    for i, r_stem in enumerate(regions):
        poly_stem = r_stem.get("boundary_polyline", [])
        if not poly_stem or len(poly_stem) < 2:
            continue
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
                if top_arc < P.T_JUNCTION_MIN_FOREIGN_ARC:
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
                if best_d > P.T_JUNCTION_MAX_GAP:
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
                gap_conf = 1.0 - best_d / P.T_JUNCTION_MAX_GAP
                perp_conf = 1.0 - perp_dev / P.T_JUNCTION_MAX_PERP_DEV
                len_conf = min(
                    1.0, top_arc / (2.0 * P.T_JUNCTION_MIN_FOREIGN_ARC)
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
    parent = list(range(m))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(m):
        for j in range(i + 1, m):
            if ends[i][3] == ends[j][3]:
                continue
            if math.hypot(ends[i][0] - ends[j][0],
                          ends[i][1] - ends[j][1]) <= join_tol:
                _union(i, j)
    groups: Dict[int, List[int]] = {}
    for i in range(m):
        groups.setdefault(_find(i), []).append(i)

    for root in sorted(groups):
        grp = groups[root]
        if len(grp) < 2:
            continue
        xs = [ends[k][0] for k in grp]
        ys = [ends[k][1] for k in grp]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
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
    """
    ref = float(getattr(P, "FRONT_END_REF_DIAGONAL_PX", 362.0386719678744))
    return math.hypot(float(h), float(w)) / max(ref, 1e-6)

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

    used = np.zeros((h, w), dtype=bool)
    contours: List[Dict[str, Any]] = []

    neighbor_offsets = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    ]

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

            for dx, dy in neighbor_offsets:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h) or used[ny, nx]:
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

            if best_next is None or best_w < 0.05:
                break

            nx, ny = best_next
            path.append((nx, ny))
            thetas.append(float(tangent_rad[ny, nx]))
            strengths.append(float(strength_norm[ny, nx]))
            used[ny, nx] = True

            cx, cy = nx, ny
            curr_heading = best_heading

        return path, thetas, strengths

    for sx, sy, _ in ridge_seeds:
        if used[sy, sx]:
            continue

        used[sy, sx] = True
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
        is_closed = (d_close <= 3.0 * scale and len(full_pts) >= 16)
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

_CIRC_RADIAL = bool(getattr(__import__("parameters"), "BOUNDARY_CIRCULARITY_RADIAL", False))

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

def _resample_contours(contours, step, min_points=12):
    pts = []  # (x, y, theta_axial, contour_idx, arc)
    for ci, c in enumerate(contours):
        pl = c.get("polyline")
        if not pl or len(pl) < min_points:
            continue
        P_ = [(float(x), float(y)) for x, y in pl]
        cum = [0.0]
        for i in range(1, len(P_)):
            cum.append(cum[-1] + math.hypot(P_[i][0] - P_[i-1][0], P_[i][1] - P_[i-1][1]))
        if cum[-1] < 4 * step:
            continue
        smp, j = [], 0
        for k in range(int(cum[-1] / step) + 1):
            s = min(cum[-1], k * step)
            while j < len(cum) - 2 and cum[j+1] < s:
                j += 1
            seg = cum[j+1] - cum[j]
            f = 0.0 if seg < 1e-9 else (s - cum[j]) / seg
            smp.append((P_[j][0] + f * (P_[j+1][0] - P_[j][0]), P_[j][1] + f * (P_[j+1][1] - P_[j][1]), s))
        for k, (x, y, s) in enumerate(smp):
            a, b = smp[max(0, k-2)], smp[min(len(smp)-1, k+2)]
            pts.append((x, y, math.atan2(b[1] - a[1], b[0] - a[0]) % math.pi, ci, s))
    return pts

def _segment_profile(r, tol):
    """Split a radius profile at significant interior extrema (hysteresis tol).
    Returns (cut_indices, kinds) with kinds 'min' (neck) or 'max' (bulge/seed)."""
    cuts, kinds, ext_v, ext_i, mode = [], [], r[0], 0, 0
    for i in range(1, len(r)):
        v = r[i]
        if mode == 0:
            if v - ext_v > tol:
                mode, ext_v, ext_i = 1, v, i
            elif ext_v - v > tol:
                mode, ext_v, ext_i = -1, v, i
        elif mode == 1:
            if v > ext_v:
                ext_v, ext_i = v, i
            elif ext_v - v > tol:
                cuts.append(ext_i)
                kinds.append("max")
                mode, ext_v, ext_i = -1, v, i
        else:
            if v < ext_v:
                ext_v, ext_i = v, i
            elif v - ext_v > tol:
                cuts.append(ext_i)
                kinds.append("min")
                mode, ext_v, ext_i = 1, v, i
    return cuts, kinds

```

### `perception/depth.py:1-339`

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
from core.hashing import (  # noqa: F401
    serialize_value,
)
from core.types import (  # noqa: F401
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

def _extract_member_node_ids(det: Detection) -> List[int]:
    """Pattern-node ids of members (B.6/B.7/B.8 role "member_node")."""
    return _extract_node_ids_for_role(det, "member_node")

def _extract_cc_node_ids(det: Detection) -> List[int]:
    """CurveComplex node ids of a Part (role "curveComplex")."""
    return _extract_node_ids_for_role(det, "curveComplex")

def _extract_content_node_ids(det: Detection) -> List[int]:
    """Content node ids of a Part (role "content_node")."""
    return _extract_node_ids_for_role(det, "content_node")

def _extract_part_node_ids(det: Detection) -> List[int]:
    """Part node ids of an ObjectShape (role "part_node")."""
    return _extract_node_ids_for_role(det, "part_node")

def _mean_position(
    member_anchors: List[Any],
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
) -> Optional[Tuple[float, ...]]:
    """Centroid of the members that actually have a position.

    Returns None when no member is positioned, or when the positioned
    members disagree on dimensionality — a ragged position table would make
    the centroid meaningless, and silently averaging it would put a
    higher-tier node at a position no observation supports.
    """
    anchor_positions = anchor_positions or {}
    positions = [
        anchor_positions[a] for a in member_anchors if a in anchor_positions
    ]
    if not positions:
        return None
    dims = len(positions[0])
    if any(len(p) != dims for p in positions):
        return None
    return tuple(
        sum(p[d] for p in positions) / len(positions) for d in range(dims)
    )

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
    components: List[List[Detection]] = []
    assigned: Set[Detection] = set()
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
            for other in dets:
                if other in assigned:
                    continue
                p_other = anchor_positions.get(other.alpha)
                if p_other is None or len(p_other) < 2:
                    continue
                if math.hypot(p_curr[0] - p_other[0], p_curr[1] - p_other[1]) <= radius:
                    comp.append(other)
                    assigned.add(other)
                    stack.append(other)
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



def depth_layout_bounds(kept):
    """-> (lo, hi, layers).  The honest version of ``depth_layout``.

    ``depth_layout`` gives every node its LONGEST-PATH-FROM-A-SOURCE rank.
    That pushes every node as NEAR as the evidence allows: in A->B->C plus
    D->C, D gets rank 0 and so looks nearer than B, although no constraint
    compares D with B.  Ordinal depth from occlusion is a PARTIAL order, and a
    single integer per node asserts comparisons the evidence never made.

    ``lo[n]`` = that same longest path from a source (nearest layer n can be
    in).  ``hi[n]`` = (layers - 1) minus the longest path from n to a sink
    (farthest layer n can be in).  ``lo[n] == hi[n]`` means the constraints
    PIN n's layer; ``lo[n] < hi[n]`` means n is under-determined and any
    layer-vs-layer claim involving n is not supported.  Same component rules
    as ``depth_layout``: layers are comparable only inside a weakly connected
    component.  Raises ValueError on a cyclic input, like ``depth_layout``.
    """
    lo, layers = depth_layout(kept)
    succs = defaultdict(list)
    for a, b, _, _ in kept:
        succs[a].append(b)
    down = {}                                   # longest path n -> any sink

    def _down(n):
        # iterative post-order (no recursion limit on deep chains)
        stack = [n]
        while stack:
            v = stack[-1]
            if v in down:
                stack.pop()
                continue
            pending = [w for w in succs[v] if w not in down]
            if pending:
                stack.extend(pending)
                continue
            down[v] = 1 + max((down[w] for w in succs[v]), default=-1)
            stack.pop()
        return down[n]

    hi = {n: layers[n] - 1 - _down(n) for n in lo}
    return lo, hi, layers

```

### `perception/fragment_ownership.py:1-712`

```python
"""perception/fragment_ownership.py -- [ROUND 10 / C] Per-flank fragment ownership.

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import parameters as P

from core.hashing import serialize_value, _detection_sort_key
from perception.chain_flanks import ChannelSampler, PERPENDICULAR_SCALE
from perception.chain_polylines import chain_is_closed, order_ring_positions
from perception.ownership import (combine_ownership_logodds,
                                  ownership_logodds,
                                  ownership_probability)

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
    except Exception:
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
    except Exception:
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
    from perception.interior_field import ownership_from_enclosure
    probes = tuple(getattr(P, "BO_SURROUND_PROBES", (1.0, 2.0, 4.0)))
    if not probes:
        return None
    num = 0.0
    den = 0.0
    for k, scale in enumerate(probes):
        probe = float(P.INTERIOR_PROBE_PX) * float(scale)
        v = ownership_from_enclosure(field, point, normal, probe=probe)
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
        return pts
    g = getattr(observation, "get_t_junctions", None)
    if callable(g):
        try:
            for rec in g():
                cp = rec[2]
                pts.append((float(cp[0]), float(cp[1])))
        except Exception:
            return []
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
    from perception.chain_formation import ALIGNMENT_TOL
    same_side_cos = math.cos(ALIGNMENT_TOL)
    for f in fragments:
        f["partner"] = None
        f["neighbor"] = None
    radius_scale = float(P.BO_PARTNER_RADIUS_SCALE)
    exclude = int(P.BO_PARTNER_EXCLUDE_NEIGHBOURS)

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
        for j, g in enumerate(fragments):
            if j == i:
                continue
            if abs(g["signed"]) < _AMBIGUOUS:
                continue        # [F2d] no owner side -> cannot be a flank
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
        from perception.interior_field import interior_field_for
        interior = interior_field_for(observation, luminance=lum)
    except Exception:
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
            ))

    _pair_edges(fragments)

    records: List[Dict[str, Any]] = []
    for f in fragments:
        n = max(1, f["n_chain"])
        signed = max(-1.0, min(1.0, float(f["signed"])))
        records.append(dict(
            alpha=f["alpha"],
            partner=f["partner"],
            neighbor=f["neighbor"],
            signed=signed,
            curvature=max(-1.0, min(1.0, float(f["curv"]))),
            arc=(f["index"] + 0.5) / n,
            strength=abs(signed),
            vertex=int(f["index"]),
            pos=(float(f["pos"][0]), float(f["pos"][1])),
            normal=(float(f["normal"][0]), float(f["normal"][1])),
            turn=max(-1.0, min(1.0, float(f["curv"]))),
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

### `perception/ownership.py:1-255`

```python
"""perception/ownership.py -- the ONE border-ownership reader.

WHY THIS MODULE EXISTS. `BorderOwnershipLens` (lenses/v2.py) emits
one detection per sampled boundary vertex with signature (arity 4):

    (arc_pos_bin, signed_dir_bin, curvature_bin, strength_bin)

`signed_dir_bin` is `_q_signed(signed_dir, max_bins=8)`, i.e. a SIGNED SCALAR
in [-1, 1] mapped to 0..7 -- NOT an angle, and NOT a cyclic direction. Three
readers in the tree disagreed about that slot:

  * lenses/v2.py ContourLens: treated it as an 8-bin direction over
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
(perception/fragment_ownership.py) walks each chain in TRAVEL order
(closed chains reordered by `order_ring_positions`), rotates the tangent
+90 deg to get the LEFT normal, and emits `signed > 0` when the figure is
on that left side (equivalently: this detection's entity `alpha` is the
figure). `lenses/v2.py` ContourLens consumes the SAME scalar with the same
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
    total = 0.0
    for name, w in weights.items():
        v = cues.get(name)
        if v is None:
            continue
        v = max(-0.999, min(0.999, float(v)))
        total += float(w) * math.log((1.0 + v) / (1.0 - v))
    return float(total)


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
    total = 0.0
    for name, w in weights.items():
        v = cues.get(name)
        if v is None:
            continue
        v = max(-0.999, min(0.999, float(v)))
        lo = math.log((1.0 + v) / (1.0 - v))
        total += float(w) * lo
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
    votes = [max(-1.0, min(1.0, float(v)))
             for v in cues.values() if v is not None]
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

### `core/hashing.py:166-172` — def `_detection_sort_key`

```python
def _detection_sort_key(d: Detection) -> Tuple[Any, ...]:
    return (
        d.k,
        _node_signature_hash(d.sigma),
        serialize_value(d.alpha),
        d.t,
    )
```

### `core/hashing.py:157-158` — def `clamp`

```python
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))
```

### `core/hashing.py:87-110` — def `serialize_value`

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

### `core/population.py:78-93` — def `soft_bump_bins`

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

### `core/registries.py:440-440` — const `CONTOUR_PEAK_STRENGTH_Z_SCALE`

```python
CONTOUR_PEAK_STRENGTH_Z_SCALE: float = 25.0
```

### `core/registries.py:1125-1130` — def `population_axis`

```python
def population_axis(class_name: str, axis_name: str) -> Optional[PopAxis]:
    """ONE axis of a class, by NAME (None when the class declares none)."""
    for ax in POPULATION_AXES.get(class_name) or ():
        if ax.name == axis_name:
            return ax
    return None
```

### `core/types.py:698-828` — class `Detection`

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

### `core/types.py:353-415` — class `TypedSignature`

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
        from core.graded_features import feature_similarity
        return feature_similarity(self, other, base)
```

### `parameters/_text.py:489-489` — const `AF_GAIN`

```python
AF_GAIN = 1.0
```

### `parameters/_text.py:485-485` — const `AF_LONGITUDINAL_MULT`

```python
AF_LONGITUDINAL_MULT = 3.0
```

### `parameters/_text.py:481-481` — const `AF_MAX_DELTA_THETA`

```python
AF_MAX_DELTA_THETA = math.pi / GABOR_N_THETA
```

### `parameters/_text.py:483-483` — const `AF_PERP_FRAC`

```python
AF_PERP_FRAC = 0.3
```

### `parameters/_text.py:487-487` — const `AF_SIGMA_THETA`

```python
AF_SIGMA_THETA = 0.15
```

### `parameters/_text.py:786-787` — const `BOUNDARY_CIRCULARITY_RADIAL`

```python
BOUNDARY_CIRCULARITY_RADIAL: bool = os.environ.get(
    "BOUNDARY_CIRCULARITY_RADIAL", "1") != "0"
```

### `parameters/_text.py:221-221` — const `BO_CALIBRATION_INTERCEPT`

```python
BO_CALIBRATION_INTERCEPT: float = 0.0
```

### `parameters/_text.py:219-219` — const `BO_CALIBRATION_SLOPE`

```python
BO_CALIBRATION_SLOPE: float = 1.0
```

### `parameters/_text.py:207-207` — const `BO_CONSENSUS_WINDOW_FRAC`

```python
BO_CONSENSUS_WINDOW_FRAC: float = 0.25
```

### `parameters/_text.py:209-209` — const `BO_CORNER_FLIP_MIN_TURN`

```python
BO_CORNER_FLIP_MIN_TURN: float = 0.5
```

### `parameters/_text.py:232-232` — const `BO_LOGODDS_WEIGHTS`

```python
BO_LOGODDS_WEIGHTS: dict = {"convexity": 1.0, "enclosure": 1.2, "t_junction": 0.8}
```

### `parameters/_text.py:217-217` — const `BO_PARTNER_EXCLUDE_NEIGHBOURS`

```python
BO_PARTNER_EXCLUDE_NEIGHBOURS: int = 2
```

### `parameters/_text.py:215-215` — const `BO_PARTNER_RADIUS_SCALE`

```python
BO_PARTNER_RADIUS_SCALE: float = 2.0
```

### `parameters/_text.py:226-226` — const `BO_SURROUND_PROBES`

```python
BO_SURROUND_PROBES: tuple = (1.0, 2.0, 4.0)
```

### `parameters/_text.py:51-51` — const `CHAIN_MIN_POLYLINE`

```python
CHAIN_MIN_POLYLINE = 8
```

### `parameters/_text.py:689-689` — const `COCIRCULAR_WEIGHT`

```python
COCIRCULAR_WEIGHT: float = 0.25
```

### `parameters/_text.py:687-687` — const `COCIRCULAR_WIDE_SIGMA_FRAC`

```python
COCIRCULAR_WIDE_SIGMA_FRAC: float = 2.0
```

### `parameters/_text.py:663-663` — const `CONTOUR_COS_POWER`

```python
CONTOUR_COS_POWER: float = 2.0
```

### `parameters/_text.py:673-673` — const `CONTOUR_INTERIOR_PERCENTILE`

```python
CONTOUR_INTERIOR_PERCENTILE: float = 99.5
```

### `parameters/_text.py:671-671` — const `CONTOUR_MAX_SEEDS`

```python
CONTOUR_MAX_SEEDS: int = 180
```

### `parameters/_text.py:669-669` — const `CONTOUR_MAX_TRACING_STEPS`

```python
CONTOUR_MAX_TRACING_STEPS: int = 350
```

### `parameters/_text.py:675-675` — const `CONTOUR_MIN_ABS_STRENGTH`

```python
CONTOUR_MIN_ABS_STRENGTH: float = 1e-3
```

### `parameters/_text.py:667-667` — const `CONTOUR_MIN_LENGTH`

```python
CONTOUR_MIN_LENGTH: int = 12
```

### `parameters/_text.py:493-493` — const `CONTOUR_PEAK_COHERENCE_CLIP`

```python
CONTOUR_PEAK_COHERENCE_CLIP = 0.4925
```

### `parameters/_text.py:491-491` — const `CONTOUR_PEAK_STRENGTH_CLIP`

```python
CONTOUR_PEAK_STRENGTH_CLIP = 29.84
```

### `parameters/_text.py:661-661` — const `CONTOUR_SIGMA_DIST`

```python
CONTOUR_SIGMA_DIST: float = 3.5
```

### `parameters/_text.py:659-659` — const `CONTOUR_SIGMA_THETA`

```python
CONTOUR_SIGMA_THETA: float = 0.45
```

### `parameters/_text.py:665-665` — const `CONTOUR_STRENGTH_THRESHOLD`

```python
CONTOUR_STRENGTH_THRESHOLD: float = 0.12
```

### `parameters/_text.py:699-699` — const `CURVATURE_MAX_RADIUS_FRAC`

```python
CURVATURE_MAX_RADIUS_FRAC: float = 2.0
```

### `parameters/_text.py:412-412` — const `DIVISIVE_ANISO_POOL_RADIUS`

```python
DIVISIVE_ANISO_POOL_RADIUS = 16.0   # px; NOT DIVISIVE_POOL_RADIUS
```

### `parameters/_text.py:396-396` — const `DIVISIVE_POOL_SIGMA`

```python
DIVISIVE_POOL_SIGMA = 2.0
```

### `parameters/_text.py:392-392` — const `DIVISIVE_SIGMA`

```python
DIVISIVE_SIGMA = 0.1
```

### `parameters/_text.py:410-410` — const `DIVISIVE_SIGMA_SF`

```python
DIVISIVE_SIGMA_SF = 0.8             # log2 spatial-frequency width
```

### `parameters/_text.py:406-406` — const `DIVISIVE_SIGMA_THETA`

```python
DIVISIVE_SIGMA_THETA = 1.2          # orientation pooling width, radians
```

### `parameters/_text.py:400-400` — const `DIVISIVE_W_CROSS`

```python
DIVISIVE_W_CROSS = 0.3
```

### `parameters/_text.py:398-398` — const `DIVISIVE_W_SPATIAL`

```python
DIVISIVE_W_SPATIAL = 0.7
```

### `parameters/_text.py:571-571` — const `ENDSTOP_ENERGY_FRAC`

```python
ENDSTOP_ENERGY_FRAC: float = 0.25
```

### `parameters/_text.py:695-695` — const `ENDSTOP_ENERGY_K`

```python
ENDSTOP_ENERGY_K: float = 3.0
```

### `parameters/_text.py:697-697` — const `ENDSTOP_EPS_Q`

```python
ENDSTOP_EPS_Q: float = 0.00595069462503979
```

### `parameters/_text.py:569-569` — const `ENDSTOP_FLANK_KAPPA`

```python
ENDSTOP_FLANK_KAPPA: float = 1.5
```

### `parameters/_text.py:691-691` — const `ENDSTOP_MAX_RADIUS_FRAC`

```python
ENDSTOP_MAX_RADIUS_FRAC: float = 2.0
```

### `parameters/_text.py:577-577` — const `ENDSTOP_NMS_MULT`

```python
ENDSTOP_NMS_MULT: float = 2.0
```

### `parameters/_text.py:579-579` — const `ENDSTOP_RIM_FRAC`

```python
ENDSTOP_RIM_FRAC: float = 1.0
```

### `parameters/_text.py:723-723` — const `FE_SUBPIXEL_PEAK_POS`

```python
FE_SUBPIXEL_PEAK_POS: bool = False
```

### `parameters/_text.py:367-367` — const `FFT_KERNEL_THRESHOLD`

```python
FFT_KERNEL_THRESHOLD = 31
```

### `parameters/_text.py:408-408` — const `FIELD_DIVISIVE_THETA_SELECTIVE`

```python
FIELD_DIVISIVE_THETA_SELECTIVE: bool = True
```

### `parameters/_text.py:386-386` — const `FIELD_THREADS`

```python
FIELD_THREADS = 4
```

### `parameters/_text.py:657-657` — const `FRONT_END_REF_DIAGONAL_PX`

```python
FRONT_END_REF_DIAGONAL_PX: float = 362.0386719678744  # sqrt(256^2 + 256^2)
```

### `parameters/_text.py:331-331` — const `GABOR_ASPECT`

```python
GABOR_ASPECT = 0.5
```

### `parameters/_text.py:333-333` — const `GABOR_KERNEL_MAX`

```python
GABOR_KERNEL_MAX = 113
```

### `parameters/_text.py:335-337` — const `GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`

```python
GABOR_KERNEL_SIZE_FROM_MAX_SIGMA: bool = (
    os.environ.get("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "1") == "1"
)
```

### `parameters/_text.py:319-319` — const `GABOR_N_SF`

```python
GABOR_N_SF = 5
```

### `parameters/_text.py:317-317` — const `GABOR_N_THETA`

```python
GABOR_N_THETA = 12
```

### `parameters/_text.py:327-327` — const `GABOR_SF_MAX`

```python
GABOR_SF_MAX = 0.35
```

### `parameters/_text.py:325-325` — const `GABOR_SF_MIN`

```python
GABOR_SF_MIN = 0.06
```

### `parameters/_text.py:329-329` — const `GABOR_SIGMA_X_FRAC`

```python
GABOR_SIGMA_X_FRAC = 0.56
```

### `parameters/_text.py:503-503` — const `INTERIOR_PROBE_PX`

```python
INTERIOR_PROBE_PX: float = 3.0
```

### `parameters/_text.py:63-63` — const `OCCLUSION_MIN_CONFIDENCE`

```python
OCCLUSION_MIN_CONFIDENCE = 0.4
```

### `parameters/_text.py:701-701` — const `PEAK_ANCHOR_BASE`

```python
PEAK_ANCHOR_BASE: int = 1_000_000_000
```

### `parameters/_text.py:685-685` — const `PEAK_MIN_INTEGRATION_ABS`

```python
PEAK_MIN_INTEGRATION_ABS: float = 0.048
```

### `parameters/_text.py:683-683` — const `PEAK_MIN_INTEGRATION_FRAC`

```python
PEAK_MIN_INTEGRATION_FRAC: float = 0.15
```

### `parameters/_text.py:680-680` — const `PEAK_RIDGE_SPACING_FRAC`

```python
PEAK_RIDGE_SPACING_FRAC: float = 1.0
```

### `parameters/_text.py:53-53` — const `T_JUNCTION_MAX_GAP`

```python
T_JUNCTION_MAX_GAP = 6.0
```

### `parameters/_text.py:55-55` — const `T_JUNCTION_MAX_PERP_DEV`

```python
T_JUNCTION_MAX_PERP_DEV = 0.5
```

### `parameters/_text.py:57-57` — const `T_JUNCTION_MIN_FOREIGN_ARC`

```python
T_JUNCTION_MIN_FOREIGN_ARC = 10.0
```

### `perception/filters.py:354-423` — class `GaborBank`

```python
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
```

### `perception/filters.py:440-461` — def `compute_responses`

```python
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
```

### `perception/filters.py:34-51` — def `luminance_adapt`

```python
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
```

### `perception/filters.py:73-97` — def `opponent_channels`

```python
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
```

### `perception/interior_field.py:466-535` — def `interior_field_for`

```python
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
        from perception.filters import luminance_adapt, opponent_channels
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
```

### `perception/interior_field.py:351-371` — def `ownership_from_enclosure`

```python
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
    return float(max(-1.0, min(1.0, (plus - minus) * 2.0)))
```

### `perception/noise_floor.py:35-47` — def `measured_floor`

```python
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
