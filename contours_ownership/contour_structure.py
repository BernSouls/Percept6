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
            # [FIX-6/CO-8] a used neighbour whose tangent runs
            # near-ORTHOGONALLY to our heading is a crossing bar we
            # have run into (a T contact), not a continuation: recorded
            # so the trace can terminate ON that contact pixel instead
            # of wandering along the bar or stopping one pixel short.
            contact = None

            for dx, dy in neighbor_offsets:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if used[ny, nx]:
                    if contact is None and \
                            strength_norm[ny, nx] >= (s_thresh * 0.4):
                        _sd = math.atan2(dy, dx)
                        _dh = abs((_sd - curr_heading + math.pi)
                                  % (2.0 * math.pi) - math.pi)
                        if _dh <= (math.pi / 2.0) and \
                                _axial_angle_diff(tangent_rad[ny, nx],
                                                  curr_heading) > math.pi / 4.0:
                            contact = (nx, ny)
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
