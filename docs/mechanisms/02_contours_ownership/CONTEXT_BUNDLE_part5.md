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

### `mechanisms/contracts/_text.py:489-489` — const `AF_GAIN`

```python
AF_GAIN = 1.0
```

### `mechanisms/contracts/_text.py:485-485` — const `AF_LONGITUDINAL_MULT`

```python
AF_LONGITUDINAL_MULT = 3.0
```

### `mechanisms/contracts/_text.py:481-481` — const `AF_MAX_DELTA_THETA`

```python
AF_MAX_DELTA_THETA = math.pi / GABOR_N_THETA
```

### `mechanisms/contracts/_text.py:483-483` — const `AF_PERP_FRAC`

```python
AF_PERP_FRAC = 0.3
```

### `mechanisms/contracts/_text.py:487-487` — const `AF_SIGMA_THETA`

```python
AF_SIGMA_THETA = 0.15
```

### `mechanisms/contracts/_text.py:786-787` — const `BOUNDARY_CIRCULARITY_RADIAL`

```python
BOUNDARY_CIRCULARITY_RADIAL: bool = os.environ.get(
    "BOUNDARY_CIRCULARITY_RADIAL", "1") != "0"
```

### `mechanisms/contracts/_text.py:221-221` — const `BO_CALIBRATION_INTERCEPT`

```python
BO_CALIBRATION_INTERCEPT: float = 0.0
```

### `mechanisms/contracts/_text.py:219-219` — const `BO_CALIBRATION_SLOPE`

```python
BO_CALIBRATION_SLOPE: float = 1.0
```

### `mechanisms/contracts/_text.py:207-207` — const `BO_CONSENSUS_WINDOW_FRAC`

```python
BO_CONSENSUS_WINDOW_FRAC: float = 0.25
```

### `mechanisms/contracts/_text.py:209-209` — const `BO_CORNER_FLIP_MIN_TURN`

```python
BO_CORNER_FLIP_MIN_TURN: float = 0.5
```

### `mechanisms/contracts/_text.py:232-232` — const `BO_LOGODDS_WEIGHTS`

```python
BO_LOGODDS_WEIGHTS: dict = {"convexity": 1.0, "enclosure": 1.2, "t_junction": 0.8}
```

### `mechanisms/contracts/_text.py:217-217` — const `BO_PARTNER_EXCLUDE_NEIGHBOURS`

```python
BO_PARTNER_EXCLUDE_NEIGHBOURS: int = 2
```

### `mechanisms/contracts/_text.py:215-215` — const `BO_PARTNER_RADIUS_SCALE`

```python
BO_PARTNER_RADIUS_SCALE: float = 2.0
```

### `mechanisms/contracts/_text.py:226-226` — const `BO_SURROUND_PROBES`

```python
BO_SURROUND_PROBES: tuple = (1.0, 2.0, 4.0)
```

### `mechanisms/contracts/_text.py:51-51` — const `CHAIN_MIN_POLYLINE`

```python
CHAIN_MIN_POLYLINE = 8
```

### `mechanisms/contracts/_text.py:689-689` — const `COCIRCULAR_WEIGHT`

```python
COCIRCULAR_WEIGHT: float = 0.25
```

### `mechanisms/contracts/_text.py:687-687` — const `COCIRCULAR_WIDE_SIGMA_FRAC`

```python
COCIRCULAR_WIDE_SIGMA_FRAC: float = 2.0
```

### `mechanisms/contracts/_text.py:663-663` — const `CONTOUR_COS_POWER`

```python
CONTOUR_COS_POWER: float = 2.0
```

### `mechanisms/contracts/_text.py:673-673` — const `CONTOUR_INTERIOR_PERCENTILE`

```python
CONTOUR_INTERIOR_PERCENTILE: float = 99.5
```

### `mechanisms/contracts/_text.py:671-671` — const `CONTOUR_MAX_SEEDS`

```python
CONTOUR_MAX_SEEDS: int = 180
```

### `mechanisms/contracts/_text.py:669-669` — const `CONTOUR_MAX_TRACING_STEPS`

```python
CONTOUR_MAX_TRACING_STEPS: int = 350
```

### `mechanisms/contracts/_text.py:675-675` — const `CONTOUR_MIN_ABS_STRENGTH`

```python
CONTOUR_MIN_ABS_STRENGTH: float = 1e-3
```

### `mechanisms/contracts/_text.py:667-667` — const `CONTOUR_MIN_LENGTH`

```python
CONTOUR_MIN_LENGTH: int = 12
```

### `mechanisms/contracts/_text.py:493-493` — const `CONTOUR_PEAK_COHERENCE_CLIP`

```python
CONTOUR_PEAK_COHERENCE_CLIP = 0.4925
```

### `mechanisms/contracts/_text.py:491-491` — const `CONTOUR_PEAK_STRENGTH_CLIP`

```python
CONTOUR_PEAK_STRENGTH_CLIP = 29.84
```

### `mechanisms/contracts/_text.py:661-661` — const `CONTOUR_SIGMA_DIST`

```python
CONTOUR_SIGMA_DIST: float = 3.5
```

### `mechanisms/contracts/_text.py:659-659` — const `CONTOUR_SIGMA_THETA`

```python
CONTOUR_SIGMA_THETA: float = 0.45
```

### `mechanisms/contracts/_text.py:665-665` — const `CONTOUR_STRENGTH_THRESHOLD`

```python
CONTOUR_STRENGTH_THRESHOLD: float = 0.12
```

### `mechanisms/contracts/_text.py:699-699` — const `CURVATURE_MAX_RADIUS_FRAC`

```python
CURVATURE_MAX_RADIUS_FRAC: float = 2.0
```

### `mechanisms/contracts/_text.py:412-412` — const `DIVISIVE_ANISO_POOL_RADIUS`

```python
DIVISIVE_ANISO_POOL_RADIUS = 16.0   # px; NOT DIVISIVE_POOL_RADIUS
```

### `mechanisms/contracts/_text.py:396-396` — const `DIVISIVE_POOL_SIGMA`

```python
DIVISIVE_POOL_SIGMA = 2.0
```

### `mechanisms/contracts/_text.py:392-392` — const `DIVISIVE_SIGMA`

```python
DIVISIVE_SIGMA = 0.1
```

### `mechanisms/contracts/_text.py:410-410` — const `DIVISIVE_SIGMA_SF`

```python
DIVISIVE_SIGMA_SF = 0.8             # log2 spatial-frequency width
```

### `mechanisms/contracts/_text.py:406-406` — const `DIVISIVE_SIGMA_THETA`

```python
DIVISIVE_SIGMA_THETA = 1.2          # orientation pooling width, radians
```

### `mechanisms/contracts/_text.py:400-400` — const `DIVISIVE_W_CROSS`

```python
DIVISIVE_W_CROSS = 0.3
```

### `mechanisms/contracts/_text.py:398-398` — const `DIVISIVE_W_SPATIAL`

```python
DIVISIVE_W_SPATIAL = 0.7
```

### `mechanisms/contracts/_text.py:571-571` — const `ENDSTOP_ENERGY_FRAC`

```python
ENDSTOP_ENERGY_FRAC: float = 0.25
```

### `mechanisms/contracts/_text.py:695-695` — const `ENDSTOP_ENERGY_K`

```python
ENDSTOP_ENERGY_K: float = 3.0
```

### `mechanisms/contracts/_text.py:697-697` — const `ENDSTOP_EPS_Q`

```python
ENDSTOP_EPS_Q: float = 0.00595069462503979
```

### `mechanisms/contracts/_text.py:569-569` — const `ENDSTOP_FLANK_KAPPA`

```python
ENDSTOP_FLANK_KAPPA: float = 1.5
```

### `mechanisms/contracts/_text.py:691-691` — const `ENDSTOP_MAX_RADIUS_FRAC`

```python
ENDSTOP_MAX_RADIUS_FRAC: float = 2.0
```

### `mechanisms/contracts/_text.py:577-577` — const `ENDSTOP_NMS_MULT`

```python
ENDSTOP_NMS_MULT: float = 2.0
```

### `mechanisms/contracts/_text.py:579-579` — const `ENDSTOP_RIM_FRAC`

```python
ENDSTOP_RIM_FRAC: float = 1.0
```

### `mechanisms/contracts/_text.py:723-723` — const `FE_SUBPIXEL_PEAK_POS`

```python
FE_SUBPIXEL_PEAK_POS: bool = False
```

### `mechanisms/contracts/_text.py:367-367` — const `FFT_KERNEL_THRESHOLD`

```python
FFT_KERNEL_THRESHOLD = 31
```

### `mechanisms/contracts/_text.py:408-408` — const `FIELD_DIVISIVE_THETA_SELECTIVE`

```python
FIELD_DIVISIVE_THETA_SELECTIVE: bool = True
```

### `mechanisms/contracts/_text.py:386-386` — const `FIELD_THREADS`

```python
FIELD_THREADS = 4
```

### `mechanisms/contracts/_text.py:657-657` — const `FRONT_END_REF_DIAGONAL_PX`

```python
FRONT_END_REF_DIAGONAL_PX: float = 362.0386719678744  # sqrt(256^2 + 256^2)
```

### `mechanisms/contracts/_text.py:331-331` — const `GABOR_ASPECT`

```python
GABOR_ASPECT = 0.5
```

### `mechanisms/contracts/_text.py:333-333` — const `GABOR_KERNEL_MAX`

```python
GABOR_KERNEL_MAX = 113
```

### `mechanisms/contracts/_text.py:335-337` — const `GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`

```python
GABOR_KERNEL_SIZE_FROM_MAX_SIGMA: bool = (
    os.environ.get("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "1") == "1"
)
```

### `mechanisms/contracts/_text.py:319-319` — const `GABOR_N_SF`

```python
GABOR_N_SF = 5
```

### `mechanisms/contracts/_text.py:317-317` — const `GABOR_N_THETA`

```python
GABOR_N_THETA = 12
```

### `mechanisms/contracts/_text.py:327-327` — const `GABOR_SF_MAX`

```python
GABOR_SF_MAX = 0.35
```

### `mechanisms/contracts/_text.py:325-325` — const `GABOR_SF_MIN`

```python
GABOR_SF_MIN = 0.06
```

### `mechanisms/contracts/_text.py:329-329` — const `GABOR_SIGMA_X_FRAC`

```python
GABOR_SIGMA_X_FRAC = 0.56
```

### `mechanisms/contracts/_text.py:503-503` — const `INTERIOR_PROBE_PX`

```python
INTERIOR_PROBE_PX: float = 3.0
```

### `mechanisms/contracts/_text.py:63-63` — const `OCCLUSION_MIN_CONFIDENCE`

```python
OCCLUSION_MIN_CONFIDENCE = 0.4
```

### `mechanisms/contracts/_text.py:701-701` — const `PEAK_ANCHOR_BASE`

```python
PEAK_ANCHOR_BASE: int = 1_000_000_000
```

### `mechanisms/contracts/_text.py:685-685` — const `PEAK_MIN_INTEGRATION_ABS`

```python
PEAK_MIN_INTEGRATION_ABS: float = 0.048
```

### `mechanisms/contracts/_text.py:683-683` — const `PEAK_MIN_INTEGRATION_FRAC`

```python
PEAK_MIN_INTEGRATION_FRAC: float = 0.15
```

### `mechanisms/contracts/_text.py:680-680` — const `PEAK_RIDGE_SPACING_FRAC`

```python
PEAK_RIDGE_SPACING_FRAC: float = 1.0
```

### `mechanisms/contracts/_text.py:53-53` — const `T_JUNCTION_MAX_GAP`

```python
T_JUNCTION_MAX_GAP = 6.0
```

### `mechanisms/contracts/_text.py:55-55` — const `T_JUNCTION_MAX_PERP_DEV`

```python
T_JUNCTION_MAX_PERP_DEV = 0.5
```

### `mechanisms/contracts/_text.py:57-57` — const `T_JUNCTION_MIN_FOREIGN_ARC`

```python
T_JUNCTION_MIN_FOREIGN_ARC = 10.0
```

### `mechanisms/contracts/hashing.py:166-172` — def `_detection_sort_key`

```python
def _detection_sort_key(d: Detection) -> Tuple[Any, ...]:
    return (
        d.k,
        _node_signature_hash(d.sigma),
        serialize_value(d.alpha),
        d.t,
    )
```

### `mechanisms/contracts/hashing.py:87-110` — def `serialize_value`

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

### `mechanisms/enclosure/interior_field.py:466-535` — def `interior_field_for`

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
        from mechanisms.fixed_features.filters import luminance_adapt, opponent_channels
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

### `mechanisms/enclosure/interior_field.py:351-371` — def `ownership_from_enclosure`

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

### `mechanisms/fixed_features/filters.py:354-423` — class `GaborBank`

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

### `mechanisms/fixed_features/filters.py:440-461` — def `compute_responses`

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

### `mechanisms/fixed_features/filters.py:34-51` — def `luminance_adapt`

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

### `mechanisms/fixed_features/filters.py:73-97` — def `opponent_channels`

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

### `perception/polar.py:149-154` — def `_angle_diff`

```python
def _angle_diff(a: float, b: float) -> float:
    """Signed shortest angular difference a − b, in (−π, π]."""
    d = (a - b) % (2.0 * math.pi)
    if d > math.pi:
        d -= 2.0 * math.pi
    return d
```

### `perception/polar.py:156-159` — def `_axial_angle_diff`

```python
def _axial_angle_diff(a: float, b: float) -> float:
    """Absolute shortest distance between two axial angles (mod pi)."""
    d = abs((a % math.pi) - (b % math.pi))
    return min(d, math.pi - d)
```

### `perception/polar.py:6-7` — def `_axial_wrap_sf`

```python
def _axial_wrap_sf(x: float) -> float:
    return (x + math.pi / 2.0) % math.pi - math.pi / 2.0
```

### `perception/polar.py:9-21` — def `signed_menger`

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

### caller `lenses/derived_base.py:127-155` (references `front_end_scale`)

```python
        # the BANK's kernel, and the bank is built at `_front_end_scale(h, w)` -- so the FLANK
        # already tracks the frame and multiplying kappa by that scale again would make the
        # receptive field shrink as the image grows.
        #
        # The NMS WINDOW and the rim are the pixel quantities: `L_px = kappa * 3` is a constant
        # 4.5 px whatever the frame, so at 128 px the window suppressed a 3x3 region of an object
        # that occupies half the image, while at 512 it was a 4.5 px speck on an object ten times
        # larger and every ripple of the response survived.  Measured on one synthetic object at
        # 128/256/512 px, terminations per object: constant window 43 / 218 / 410 (2.0x more at
        # 512 than at 128); window scaled with the frame 266 / 218 / 146 (1.8x the other way);
        # window scaled and rim NOT scaled (the rim is a border guard, a pixel safety margin, not
        # a property of the object) 154 / 218 / 155.  That last one is the fix.
        _fe_scale = 1.0
        try:
            from perception.contour_field import front_end_scale as _fes
            _h, _w = int(Eg.shape[-2]), int(Eg.shape[-1])
            _fe_scale = float(_fes(_h, _w))
        except Exception:                                        # pragma: no cover - defensive
            _fe_scale = 1.0
        # THE NMS WINDOW AND THE RIM ARE DIFFERENT KINDS OF QUANTITY.  The window is how
        # far apart on the OBJECT two terminations must be, so it is the flank length times
        # the frame scale; the rim is a BORDER GUARD -- a safety margin from the pad band,
        # a pure pixel count -- so it is the flank length alone, unscaled.  Scaling both was
        # measured (one synthetic object at 128/256/512 px): 0.67 / 1.00 / 3.11 relative
        # terminations, i.e. it moved the problem instead of fixing it; the window alone
        # gives 1.22 / 1.00 / 0.67, and the two effects are what the combined 2.04 / 1.00 /
        # 1.41 was.  What remains is the discrete peak map (a 3 px window on a 512 px frame
        # cannot resolve the object's own 4-px-apart ripples), which this lens does not own:
        # the FIELD's peak extraction decides it.
```

### caller `mechanisms/consensus/consensus.py:3-31` (references `planes_from_rgb`)

```python
A pure, read-only layer *above* extraction: it consumes dense
per-pixel measurements and types every strong physical discontinuity
by the independent physical cause(s) that produced it.  It never
feeds back into extraction (zero circular poisoning) and it never
biases the 150-place coverage sample, which deliberately protects
low-texture interiors for STRUCTURE annulus sectors.

Measurement reuse (verified in code): Z7a used raw ``sigma=1.0`` Lab
gradients and typified ``colour_only`` at only 0.7–1.7% of pixels.
Build Z7b instead wires the front end's own multi-scale
centre-surround contrast maps from ``perception.local_difference``
— ``activity_col_2/4`` (signed opponent-plane DoG ratios: isoluminant
sign flips fire, luminance-only blanket stripes stay dark) and
``activity_lum_2/4`` (pooled Gabor-energy DoG ratios) — replicating
their exact formulas (same planes via ``planes_from_rgb``, same
pool/centre/surround fractions, same local-Weber denominators; the
colour replica is bit-comparable to the enrollment maps, max diff
~2e-7 = float32 rounding).  The Gabor bank is built once per frame
scale and cached; responses cost ~0.15 s on a 128×228 frame, and the
colour cue needs no bank at all.  Lab (placemap's single
``_rgb_to_lab``) still supplies the L* plane for the texture cue.

Typed physical causes (per pixel, inspectable thresholds in
:class:`ConsensusConfig`; cue values are centre-surround *ratios*,
so the defaults reuse the front end's own ``DENSE_TAU`` convention):

* ``luminance_only`` — luminance-energy contrast without chroma/
  texture change: shadow / specular / luminance-stripe candidate.
  Tagged separately and *weaker* than a multi-cue outline (no
```

### caller `mechanisms/consensus/consensus.py:69-97` (references `planes_from_rgb`)

```python
Honest abstention: the motion cue is ``None`` when no flow is given;
the colour cue is ``None`` for single-channel (greyscale) input.
Invalid inputs raise typed ``TypeError``/``ValueError`` — no bare
``except`` anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from mechanisms.channels_placemap.placemap_v2_precompute import _rgb_to_lab
from mechanisms.contours_ownership.chain_flanks import planes_from_rgb
from mechanisms.fixed_features.filters import GaborBank, compute_responses, opponent_channels
from mechanisms.fixed_features.local_difference import CENTRE_FRAC, DENOM_FLOOR_FRAC, POOL_FRAC, SURROUND_FRAC, bank_sigma

CAUSE_NONE = 0
CAUSE_LUMINANCE_ONLY = 1
CAUSE_COLOUR_ONLY = 2
CAUSE_TEXTURE_ONLY = 3
CAUSE_MOTION_ONLY = 4
CAUSE_MULTI = 5

CAUSE_NAMES: Dict[int, str] = {
    CAUSE_NONE: "none",
    CAUSE_LUMINANCE_ONLY: "luminance_only",
    CAUSE_COLOUR_ONLY: "colour_only",
```

### caller `mechanisms/consensus/consensus.py:220-248` (references `planes_from_rgb`)

```python
    arr = np.asarray(image)
    if arr.ndim == 2:
        is_colour = False
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_colour = True
    else:
        raise ValueError(
            f"expected (H,W) grey or (H,W,3) RGB, got shape {arr.shape}")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(f"image too small for gradients: {arr.shape}")
    # [Build Z9.5 F10] honour the perception/filters 8-bit contract
    # explicitly: uint8 inputs are scaled to [0,1] BEFORE the float
    # cast, so a dark uint8 frame (max value 1 of 255) can never be
    # misread as ~1.0 white by the >1.5 range heuristics downstream
    # (_lum01 / planes_from_rgb already accept [0,1] floats as-is).
    _is_u8 = arr.dtype == np.uint8
    arr = arr.astype(np.float64)
    if _is_u8:
        arr = arr / 255.0
    if not np.isfinite(arr).all():
        raise ValueError("image contains non-finite values")
    return arr, is_colour


def _validate_flow(flow, shape: Tuple[int, int]) -> np.ndarray:
    arr = np.asarray(flow, dtype=np.float64)
    if arr.shape != (shape[0], shape[1], 2):
        raise ValueError(
            f"flow must have shape (H,W,2)={shape + (2,)}, got {arr.shape}")
```

### caller `mechanisms/enclosure/enclosure.py:9-37` (references `planes_from_rgb`)

```python

The B5 border-abstain encoding lives in ``_diffuse_enclosure``
(``enc[_vf_full >= 0.9] = 0.5``) and moves with it.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Dict, Tuple

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from mechanisms.contours_ownership.chain_flanks import planes_from_rgb
from mechanisms.enclosure.interior_field import _downsample, _edge_magnitude, _normalise_magnitude, _upsample

if TYPE_CHECKING:
    from mechanisms.consensus.consensus import BoundaryLayers


# [Build Z7h] screened-Poisson enclosure constants, dedicated to
# this solver -- deliberately NOT perception.interior_field's
# INTERIOR_EDGE_PENALTY / INTERIOR_ENCLOSURE_SCALE, whose chamfer
# cost/scale semantics they do not share (interior_field itself is
# untouched).  Calibration (synthetics only, probe table in
# docs/verification/xray_z7h/findings.md): at kappa=60, k_lam=36 --
# empty max 0; single-bar behind-region p95 0.000; closed rings
# r6/r15/r28 interior means 0.69/0.83/0.86 with p95-p5 plateau
```

### caller `mechanisms/enclosure/enclosure.py:253-281` (references `planes_from_rgb`)

```python
    retained — never collapsed to a scalar here; see
    :func:`_diffuse_enclosure` for why the diffusion is driven
    directly).  Returns (interior [0,1], signed [-1,1]).

    Barrier = max(luminance edge, chroma edge), each normalised to
    [0,1] against the frame's own noise floor + p90 scale:
    ``_edge_magnitude(lum)`` for luminance, and — colour frames —
    ``_normalise_magnitude`` over the *pre-dilation* ``act_col`` map
    (``layers.colour_pre``; pooled ``layers.colour`` only as a
    pre-Z7d fallback).  The Z7c version fed the pooled act_col map
    clipped to [0,1], bypassing all normalisation: cost flooded and
    the enclosure clipped to 1.0 across ~95% of real frames.
    Greyscale frames have no chroma barrier: luminance edge only."""
    if is_colour:
        pl = planes_from_rgb(arr, linear_chroma=True)
        if pl is not None and "lum" in pl:
            lum = np.asarray(pl["lum"], float)
        else:
            # [p6ext audit] fallback: reduce RGB to 2D luminance
            # (_edge_magnitude takes 2D) and scale by dtype BEFORE
            # dividing -- unconditional /255 crushed [0, 1] floats.
            _fb = np.asarray(arr, float)
            if _fb.ndim == 3:
                _fb = _fb.mean(axis=-1)
            if np.asarray(arr).dtype == np.uint8 or \
                    (_fb.size and float(_fb.max()) > 1.5):
                _fb = _fb / 255.0
            lum = _fb
        lum = np.asarray(lum, float)
```

### caller `mechanisms/fixed_features/chain_lens.py:1-18` (references `form_chains`)

```python
"""lenses/chain_lens.py -- [A5] ChainLens.

Groups the continuous contour field's peaks into chains via
`perception.chain_formation.form_chains` and emits one PEAK_CHAIN detection
per chain, with rho roles linking it to its member CONTOUR_PEAKs.

Why this exists
---------------
`form_chains` returns (indices, is_ring) tuples. A bare tuple is not visible
to the graph: this lens emits a canonical chain detection with explicit
membership roles. PeakLens owns member peak detections; the Binder resolves
those roles into containment edges (container -> member).

Anchor scheme
-------------
Peak and chain anchors are computed from their index in the field output, so
any lens can reference one without a lookup table:

```

### caller `mechanisms/fixed_features/chain_lens.py:33-61` (references `form_chains`)

```python
    5 length_bin           graded  0..7    total length / (8 * median_wavelength)

Slot 1 is circular: CONTOUR_PEAK's theta axis is pi-periodic, so the mean is
computed on doubled angles and folded back, and the bin is taken modulo 12 to
satisfy the registry's N/2 range convention (range 6.0 over cycle 12).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import mechanisms.contracts._text as P
from mechanisms.contracts.types import Detection, TypedSignature
from mechanisms.contours_ownership.chain_formation import form_chains
from mechanisms.fixed_features.peak_lens import field_for_observation
from lenses.derived_base import (  # noqa: F401
    HigherLens,
)

K_CHAIN = "PEAK_CHAIN"
CLASS_CHAIN = "PEAK_CHAIN"
RELATION_CHAIN = "CHAIN_PROFILE"

# arity-6 slot bin counts
N_PEAKS_BINS = 16        # slot 0 max, clipped to 15
N_THETA_BINS = 12        # slot 1: circular bins over [0, pi)
N_VAR_BINS = 8           # slot 2 max, clipped to 7
N_CURV_BINS = 8          # slot 4 max, clipped to 7
```

### caller `mechanisms/fixed_features/chain_lens.py:119-147` (references `form_chains`)

```python


def _peak_anchor(index: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(index)


def _chain_anchor(ordinal: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(P.CHAIN_ANCHOR_OFFSET) + int(ordinal)


class ChainLens(HigherLens):
    """[A5] Field peak chains. Emits PEAK_CHAIN detections.

    Reads the continuous contour field (peaks + end-stop), groups its peaks
    into chains with perception.chain_formation.form_chains, and emits one
    PEAK_CHAIN per chain with member roles pointing at the member peaks'
    computed anchors. Members are consumed by the Binder's
    `_run_peak_chain_orientation`, which turns them into CONTOUR_ORIENTATION
    containment edges.
    """

    def __init__(self) -> None:
        super().__init__()
        self._candidates_evaluated = 0
        self._field_rebuilt = 0
        self._no_luminance = 0
        self._field_missing = 0

    def get_diagnostics(self) -> Dict[str, int]:
```

### caller `mechanisms/fixed_features/derived_common.py:1-28` (references `_pos_dist`)

```python
"""lenses/derived_common.py -- shared constants and helpers for the derived lenses (Move 3.5, part 2)."""
from __future__ import annotations

import numpy as np
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, Sequence
import mechanisms.contracts._text as P
from mechanisms.contracts.quantize import carrier_to_tangent
from mechanisms.contracts.slots import orientation_theta_radians
from mechanisms.contracts.registries import CONSTITUTIONAL_RANGES
from mechanisms.contracts.types import Detection, EdgeType
from mechanisms.contracts.spatial import _pos_dist
from perception.depth import (  # noqa: F401
    _extract_member_anchors,
)
from mechanisms.fixed_features.filters import _TINY


EPSILON = 1e-9

# =============================================================================
# [P0-1] THE LENS INPUT CONTRACT -- ONE PLACE, READ BY THE PIPELINE
# =============================================================================
#
# The higher tier used to be a hand-written sequence in the Pipeline: the
# order in which the lenses ran, and the order in which their outputs were
```

### caller `mechanisms/fixed_features/derived_common.py:863-891` (references `_pos_dist`)

```python
                for j in grid.get(neighbor_cell, []):
                    for i in indices:
                        if i >= j:
                            continue
                        nid_i = det_to_nid.get(i)
                        nid_j = det_to_nid.get(j)
                        if nid_i is None or nid_j is None:
                            continue
                        if (nid_i, nid_j) not in pattern_continuity:
                            continue
                        pos_i = anchor_positions.get(orient_dets[i].alpha)
                        pos_j = anchor_positions.get(orient_dets[j].alpha)
                        if not pos_i or not pos_j or len(pos_i) < 2 or len(pos_j) < 2:
                            continue
                        if _pos_dist(pos_i, pos_j) <= junction_radius:
                            continuity_nbr[i].add(j)
                            continuity_nbr[j].add(i)
    return continuity_nbr

def _envelope_cov(env: np.ndarray) -> np.ndarray:
    kh, kw = env.shape
    yy, xx = np.mgrid[0:kh, 0:kw].astype(np.float64)
    w = env / (env.sum() + 1e-12)
    dy, dx = yy - (w * yy).sum(), xx - (w * xx).sum()
    return np.array([[(w * dy * dy).sum(), (w * dy * dx).sum()],
                     [(w * dx * dy).sum(), (w * dx * dx).sum()]], dtype=np.float64)

def compute_endstopped_map(
    Eg: np.ndarray,
```

### caller `mechanisms/fixed_features/derived_common.py:1025-1053` (references `_extract_member_anchors`)

```python
    ("corner_n",     [ 0.0,  0.0,  1.0,  0.0,  0.0]),
    ("corner_e",     [ 1.0,  0.7,  0.0,  0.0,  0.0]),
    ("corner_s",     [ 0.0,  0.0, -1.0,  0.0,  0.0]),
    ("corner_w",     [ 0.0,  0.0,  0.0,  0.7,  1.0]),
    ("t_shape",      [ 0.5,  0.5,  1.0,  0.5,  0.5]),
    ("y_shape",      [-0.5, -0.5, -1.0, -0.5, -0.5]),
]

def sample_curvature_profile(contour_det, anchor_positions, n=5):
    """Sample a signed, max-normalized curvature profile along a contour.

    Anchors come from the contour detection's member roles; the profile is
    arc-length resampled to n points (menger curvature at interior points).
    """
    anchors = _extract_member_anchors(contour_det)
    pts = [anchor_positions[a] for a in anchors if a in anchor_positions]
    if len(pts) < 3:
        return np.zeros(n, dtype=np.float32)
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(
            cum[-1]
            + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        )
    total = cum[-1]
    if total < 1e-6:
        return np.zeros(n, dtype=np.float32)
    sample_arcs = np.linspace(0, total, n)
    sampled = []
```

### caller `mechanisms/fixed_features/keypoints.py:50-78` (references `front_end_scale`)

```python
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
```

### caller `mechanisms/fixed_features/keypoints.py:688-716` (references `_p`)

```python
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
```

### caller `mechanisms/fixed_features/local_difference.py:169-197` (references `planes_from_rgb`)

```python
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

```

### caller `mechanisms/fixed_features/local_difference.py:464-492` (references `planes_from_rgb`)

```python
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

```

### caller `mechanisms/fixed_features/observation_2d.py:9-37` (references `_detect_t_junctions`)

```python
from typing import Any, Dict, List, Optional, Tuple, FrozenSet
import mechanisms.contracts._text as P

logger = logging.getLogger(__name__)
from mechanisms.contracts.hashing import clamp
from mechanisms.contracts.registries import b1_class_name, b4_class_name
from mechanisms.contracts.spatial import SpatialHash
from mechanisms.contracts.types import TypedSignature
from perception.polar import (  # noqa: F401
    _angle_diff,
    _axial_angle_diff,
)
from mechanisms.fixed_features.rich import _compute_coarseness, compute_texture_rich, texture_rich_population
from perception.contour_structure import (  # noqa: F401
    _detect_t_junctions,
    _detect_vertex_junctions,
    _extract_association_field_contours,
    _front_end_scale,
    _local_edge_at,
)
from mechanisms.fixed_features.filters import GaborBank, _conv2d, color_constancy, color_contrast, compute_opponent_retinex, compute_responses, luminance_adapt, opponent_channels, split_on_off
from mechanisms.fixed_features.rich import _B1_SLOT_WEIGHTS_BY_CLASS, b1_region_signature, b1_register, b4_register, compute_responses_b1

def _window_mean(arr: Any, y0: int, y1: int, x0: int, x1: int) -> Optional[float]:
    """Mean of `arr` over a window, or None when the window is empty.

    [O3] A per-region material quantity is a statistic of the region's own
    window, not the value of the single pixel nearest its centroid: one pixel
    is a sample of noise (a texture, a highlight, an anti-aliasing step), and
```

### caller `mechanisms/fixed_features/observation_2d.py:245-273` (references `front_end_scale`)

```python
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
```

### caller `mechanisms/fixed_features/observation_2d.py:304-332` (references `_front_end_scale`)

```python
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
        from mechanisms.fixed_features.keypoints import detect as _kp_detect
        _sep = float(getattr(P, "CONTENT_KEYPOINT_SEP_PX", 8.0)) * fe
        _cap = int(getattr(P, "CONTENT_NODE_MAX_PER_KIND", 120))
        _kept: List[Tuple[float, float]] = []
        for kp in sorted(_kp_detect(image), key=lambda q: -float(q.resp)):
            if any(abs(float(kp.x) - a) <= _sep and abs(float(kp.y) - b) <= _sep
```

### caller `mechanisms/fixed_features/peak_lens.py:1-29` (references `field_fingerprint`)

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
import mechanisms.contracts._text as P
from mechanisms.contracts.types import Detection
from perception.contour_field import field_from_luminance, field_fingerprint
from perception.contour_peak import peaks_to_contour_peak_detections
from lenses.derived_base import HigherLens


def _field_key(lum: np.ndarray) -> Tuple:
    """(shape, content hash, parameter fingerprint) for the field cache.

    [BUG-03 / A6] The observation-attached cache must not hand a grayscale run
    the field built from a colour run (or vice versa), so the key folds in the
    exact input luminance, not just observation identity.
    """
    h = hashlib.blake2b(np.ascontiguousarray(lum).tobytes(), digest_size=16).digest()
    return (lum.shape, h, field_fingerprint())

```

### caller `mechanisms/fixed_features/peak_lens.py:48-76` (references `field_from_luminance`)

```python
        if arr.ndim == 2:
            lum = arr.astype(np.float32, copy=False)
    key = _field_key(lum) if lum is not None else None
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
```

### caller `mechanisms/fixed_features/peak_lens.py:80-99` (references `peaks_to_contour_peak_detections`)

```python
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

### caller `mechanisms/fixed_features/v2.py:2-30` (references `ownership_signed`)

```python
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import numpy as np
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
import mechanisms.contracts._text as P

import mechanisms.fixed_features._anchors as _anchors
_LENS_ANCHOR_RES = bool(getattr(__import__("parameters"), "LENS_ANCHOR_RESOLUTION", False))
from mechanisms.contours_ownership.ownership import ownership_signed
from mechanisms.contracts.place_key import salted_sig_hash
from mechanisms.contracts.hashing import _detection_sort_key, _node_signature_hash, clamp, serialize_tuple, serialize_value
from mechanisms.contracts.slots import orientation_theta, orientation_theta_radians
from mechanisms.contracts.quantize import _q_signed, _q_unsigned, q_linear
from mechanisms.contracts.quantize import _aang, carrier_to_tangent
from mechanisms.contracts.registries import ABSENT, is_absent, POPULATION_SLOTS, population_from_values, population_values_in_span, quantise, slot_spec
from mechanisms.contracts.types import Detection, EdgeType, TypedSignature
from mechanisms.contracts.spatial import _pos_dist
from mechanisms.fixed_features.derived_common import JUNCTION_FAMILY_KINDS, JUNCTION_RESIDUAL_KIND, _JUNCTION_CANONICAL_BINS, _arm_tangent_stats, _collect_continuity_neighbours, _contour_measurements, _contour_slots_from_measurements, qi
from lenses.derived_base import (  # noqa: F401
    HigherLens,
)

# [UNIT TABLE] The unit table of the classes this module emits, looked up BY
```

### caller `mechanisms/fixed_features/v2.py:115-143` (references `chain_is_closed`)

```python
                # must not crash the gate.
                continue
            a = role[1]
            p = (anchor_positions or {}).get(a)
            if p is None or len(p) < 2:
                continue
            ordinals.append(o)
            anchors_m.append(a)
            pts_m.append((float(p[0]), float(p[1])))
        if not pts_m or not any(a == src for a in anchors_m):
            continue
        if len(pts_m) < 2:
            continue
        try:
            from mechanisms.contours_ownership.chain_polylines import chain_is_closed
            _closed = bool(chain_is_closed(chain))
        except Exception:
            _closed = False
        anchors = list(anchors_m)
        pts = list(pts_m)
        if _closed and len(pts) >= 3:
            # [Audit-2] a ring's rho order need not be its travel order.
            # Reorder EXACTLY as fragment_ownership._travel_members does
            # (the producer of `signed`): peak indices from the anchor
            # band, link order = rho order; _travel_members then keeps
            # it only if it is a valid ring walk.  Mirroring the call
            # guarantees this tangent uses the same travel direction
            # that produced the ownership sign this gate tests against.
            _base = int(P.PEAK_ANCHOR_BASE)
```

### caller `mechanisms/fixed_features/v2.py:150-178` (references `_p`)

```python
            _order = None
            try:
                from mechanisms.contours_ownership.chain_polylines import order_ring_positions
                _order = order_ring_positions(
                    list(pts), list(_idxs),
                    link_order=list(range(len(pts))))
            except Exception:
                _order = None
            if _order is not None and len(_order) == len(pts):
                anchors = [anchors[_i] for _i in _order]
                pts = [pts[_i] for _i in _order]
        else:
            _paired = sorted(zip(ordinals, anchors, pts),
                             key=lambda _t: _t[0])
            anchors = [_a for _o, _a, _p in _paired]
            pts = [_p for _o, _a, _p in _paired]
        _idx = next(_i for _i, _a in enumerate(anchors) if _a == src)
        _n = len(pts)
        if _closed and _n >= 3:
            _prev = pts[(_idx - 1) % _n]
            _next = pts[(_idx + 1) % _n]
        elif _idx == 0:
            _prev, _next = pts[0], pts[1]
        elif _idx == _n - 1:
            _prev, _next = pts[_n - 2], pts[_n - 1]
        else:
            _prev, _next = pts[_idx - 1], pts[_idx + 1]
        tx = _next[0] - _prev[0]
        ty = _next[1] - _prev[1]
```

### caller `mechanisms/fixed_features/v4.py:11-39` (references `field_from_luminance`)

```python
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
import mechanisms.contracts._text as P

import mechanisms.fixed_features._anchors as _anchors
from mechanisms.fixed_features.v2 import edge_association_strength
_LENS_ANCHOR_RES = bool(getattr(__import__("parameters"), "LENS_ANCHOR_RESOLUTION", False))
from mechanisms.contracts.place_key import salted_sig_hash
from mechanisms.contracts.hashing import _detection_sort_key, _node_signature_hash, clamp, hash_64, serialize_int, serialize_tuple, serialize_value
from mechanisms.contracts.quantize import _aang, _opens_toward, carrier_to_tangent
from mechanisms.contracts.types import Detection, EdgeType, TypedSignature
from mechanisms.contracts.registries import ABSENT, is_absent, POPULATION_SLOTS, get_population_axes, population_axis, population_for_bins, population_for_slot_value, population_from_named_vectors, population_from_values, population_slot_vector, quantise, slot_axes
from mechanisms.contracts.population import soft_bump_from_value
from mechanisms.contracts.slots import slot_slice, slot_value
from perception.contour_field import field_from_luminance  # noqa: F401
from mechanisms.contours_ownership.chain_flanks import planes_from_rgb
from mechanisms.enclosure.interior_field import interior_field_for, interior_weighted_sample
from mechanisms.fixed_features.rich import texture_richness
from perception.depth import (  # noqa: F401
    _extract_member_anchors,
    spatial_clustering,
)
from mechanisms.fixed_features.derived_common import CURVATURE_TEMPLATES, _canonical_curvature_sequence, _chamfer, _resample_closed, polyline_shape_descriptor, contour_self_symmetry, match_templates, qi, qi_circ, sample_curvature_profile
from lenses.derived_base import (  # noqa: F401
    HigherLens,
)

# [UNIT TABLE] The unit tables of the classes this module emits, looked up BY
# NAME, so the bins path and the graded population read the SAME declaration
```

### caller `mechanisms/fixed_features/v4.py:490-518` (references `_p`)

```python
    try:
        sm = np.asarray(shadow_map, float)
    except (TypeError, ValueError):
        return None
    if sm.ndim != 2 or sm.size == 0:
        return None
    h, w = sm.shape
    if points_xy is None:
        return None
    try:
        _plist = list(points_xy)
    except TypeError:
        return None
    vals = []
    for _p in _plist:
        try:
            _px, _py = float(_p[0]), float(_p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(_px) and math.isfinite(_py)):
            continue
        _ix, _iy = int(round(_px)), int(round(_py))
        if 0 <= _ix < w and 0 <= _iy < h:
            _v = float(sm[_iy, _ix])
            if math.isfinite(_v):
                vals.append(_v)
    if not vals:
        return None
    _m = float(np.mean(vals))
```

### caller `mechanisms/fixed_features/v4.py:551-579` (references `group`)

```python
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        observation: Optional[Any] = None,
        luminance: Optional[Any] = None,
        **kwargs,
    ) -> List[Detection]:
        if not current_detections:
            return []
        color_by = {d.alpha: d for d in current_detections.get("Color", [])}
        tex_by = {d.alpha: d for d in current_detections.get("Texture", [])}
        bo_by: Dict[Any, List[Any]] = defaultdict(list)
        for d in current_detections.get("BorderOwnership", []):
            bo_by[d.alpha].append(d)
        _bo_list = [d for group in bo_by.values() for d in group]
        _color_list = list(current_detections.get("Color", []))
        _tex_list = list(current_detections.get("Texture", []))

        # The FRAGMENT source: one surface per PEAK_CHAIN (a contour
        # fragment). There is no region and no entity any more -- the
        # material of a fragment is measured on its two flanks, with the
        # continuous interior field deciding which side is figure and which
        # is ground.
        chain_dets = list((current_detections or {}).get("PEAK_CHAIN", []))
        emitted = []
        if chain_dets:
            # Field entities: iterate anchors in the source's own order. Each
            # member of the chain contributes its flank contrast, so a chain
            # emits ONE detection per chain (not per member) whose slots are
```

### caller `perception/chain_polylines.py:1-1` (references `chain_is_closed`)

```python
from mechanisms.contours_ownership.chain_polylines import chain_is_closed, order_ring_positions  # noqa: F401  (Phase-2 cutover shim: untouched foreign files still import the legacy path)
```
