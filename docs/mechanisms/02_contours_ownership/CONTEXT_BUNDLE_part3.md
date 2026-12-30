    against the channel's med + 3*MAD_raw with an eps_q backstop; only
    samples within one chain spacing of an endpoint count; mid-chord
    claims are ignored; a claim rejects only with its open side facing
    along the chord toward the other endpoint; subtractive over rejections
    only.

    This is the ORDINARY path: no occlusion bridging. Junction separation
    is the SAME structural split `form_chains_detailed` uses (U4/CH-1):
    `_apply_junction_split` runs on the spanning tree before path
    decomposition, so a stem terminating on a through-contour is released as
    its own component rather than stitched into it. Nothing here bridges an
    occluded gap."""
    g = _graph_components(
        peaks,
        endstopped_map,
        median_wavelength,
        chain_max_gap_factor,
        chain_endstop_max,
        orientations,
        integration,
        sfs,
        link_support_min,
    )
    if g["n"] == 0:
        return []
    # [U4 / CH-1] One structural mechanism owns junction separation for BOTH
    # entry points. Before this, the ordinary path applied a second, local
    # >120-degree turn cutter inside `_chains_from`, which could not fire on a
    # 90-degree T-junction and left the two entry points disagreeing.
    tree, keys, _cuts, cut_keys = _apply_junction_split(g)
    closure_keys = set(g.get("geo_keys", ())) - cut_keys
    comps = _components_of(tree, g["n"], keep_isolated=True)
    return _chains_from(
        g, comps, tree, keys, chain_min_peaks, closure_keys=closure_keys
    )


def form_chains_detailed(
    peaks: List[Dict],
    endstopped_map,
    median_wavelength: float,
    chain_max_gap_factor: float = 2.0,
    chain_angle_tol: float = 0.3,
    chain_endstop_max: float = CHAIN_ENDSTOP_MAX,
    chain_min_peaks: int = 2,
    orientations: Optional[np.ndarray] = None,
    integration: Optional[np.ndarray] = None,
    sfs: Optional[np.ndarray] = None,
    link_support_min: float = LINK_SUPPORT_MIN,
    bridge: bool = True,
    max_gap_factor: float = BRIDGE_MAX_GAP_FACTOR,
    t_cross_wl: float = BRIDGE_T_CROSS_WL,
    tj_min_angle: float = BRIDGE_TJ_MIN_ANGLE,
    relat_tol: float = BRIDGE_RELAT_TOL,
    min_strength: float = BRIDGE_MIN_STRENGTH,
    channels=None,
    t_junctions=None,
) -> Tuple[List[Tuple[List[int], bool]], List[Dict]]:
    """Occlusion-aware chain formation: (chains, bridges).

    The chains are the same peaks grouped into 1-D contours, with junction
    branches released as their own contour and the two sides of an occluded
    gap joined when, and only when, the evidence supports it. ``bridges`` is
    the non-identity record of every accepted join (and, in ``diagnostics``
    form, of every refused candidate, through `bridge_candidates`).

    Identity is untouched: a bridge is a pair of PEAK INDICES plus measured
    strengths, never part of a Detection's serialized content.

    [Part 4] the L13 amodal-bridge metadata sidecar
    (``enable_amodal_bridges``) is DELETED: it computed flank-matched
    candidates that were stored in ``details["bridges"]`` and never
    merged into contours -- zero effect on outputs, pure overhead.
    """
    # [A3#13] reset FIRST: an empty input returned without clearing the
    # previous call's candidates, so diagnostics showed stale bridges.
    global LAST_BRIDGE_CANDIDATES
    LAST_BRIDGE_CANDIDATES = []
    g = _graph_components(
        peaks,
        endstopped_map,
        median_wavelength,
        chain_max_gap_factor,
        chain_endstop_max,
        orientations,
        integration,
        sfs,
        link_support_min,
    )
    if g["n"] == 0:
        return [], []
    g["curv"] = {
        i: float(peaks[i].get("signed_curvature", 0.0) or 0.0) for i in range(g["n"])
    }
    # [U3][U4 / CH-1] One structural mechanism owns junction separation for
    # BOTH entry points: `form_chains` calls this same `_apply_junction_split`
    # before its path decomposition. The local >120-degree turn cutter that
    # used to live inside `_chains_from` is gone; it could not fire on a
    # 90-degree T-junction and made the two entry points disagree.
    tree, keys, cuts, cut_keys = _apply_junction_split(g)
    accepted: List[Dict] = []
    cands: List[Dict] = []
    if bridge:
        accepted, cands = _find_bridges(
            g,
            tree,
            keys,
            max_gap_factor,
            t_cross_wl,
            tj_min_angle,
            relat_tol,
            min_strength,
            channels=channels,
            t_junctions=t_junctions,
        )
        g["bridge_candidates"] = cands
        if bridge:
            for c in accepted:
                a, b = c["a"], c["b"]
                tree[a].append(b)
                tree[b].append(a)
                keys.add(a * g["n"] + b)
                keys.add(b * g["n"] + a)
    LAST_BRIDGE_CANDIDATES = cands
    g["branch_cuts"] = cuts
    # [A3#12] `form_chains` honours the chain_min_peaks=1 contract; this path
    # never emitted singletons.
    comps = _components_of(tree, g["n"], keep_isolated=(chain_min_peaks <= 1))
    # [D6] Closure reads the geometric adjacency (pre-support) minus the
    # junction cuts: a released stem must not be closed back onto the bar, and
    # a bridge is a completion across an occluder, not a ring.
    closure_keys = set(g.get("geo_keys", ())) - cut_keys
    chains = _chains_from(
        g, comps, tree, keys, chain_min_peaks, closure_keys=closure_keys
    )
    return chains, accepted

```

### `mechanisms/contours_ownership/chain_polylines.py:1-611`

```python
"""perception/chain_polylines.py -- [W1] Ordered polylines from PEAK_CHAINs.

The old eye's Shape family (RegionShapeLens, HolisticShapeLens,
TextureBoundaryLens, BorderOwnershipLens, SurfaceLens) read closed
polylines produced by the segmenter (`observation.get_boundary_polyline`).
That made shape identity depend on a boundary tracer that the new
field-based front end does not run.

This module recovers the same object -- an ORDERED polyline plus a
curvature profile -- directly from the chain structures the field
already produces, so the Shape family can be rewired without the
segmenter.

Why chains and not raw peaks
----------------------------
An unordered point set has no intrinsic visit order, so any polyline drawn
through it is an artefact of the drawing routine. `form_chains` has already
solved this: it orders peaks along the ridge and reports closure. Reusing
that order is what makes the polyline -- and therefore the shape
descriptor computed on it -- deterministic and physically meaningful
rather than a cosmetic re-sort.

Neural analogue
---------------
A contour's trace is represented in V1/V4 as an ordered sequence of
orientation-tagged edge fragments, not as an unordered scatter. Keeping the
order and deriving curvature from consecutive turn angles is the standard
curvature-tuned description of that trace.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import mechanisms.contracts._text as P

# a chain polyline with fewer points than this cannot carry a shape: 3 is
# the minimum for a non-degenerate turn angle at the middle vertex.
CHAIN_MIN_POLYLINE = 3

# curvature of a 3-point arc is 2*sin(turn/2)/|chord|; a straight run has
# turn == 0. Bins span [0, CURV_CLIP] as a graded, unsigned quantity.
CURV_CLIP = 0.35
N_CURV_BINS = 8

# [SPEED] Memo of the ring traversal, keyed by the exact (points, indices,
# link_order) triple [Build L / #13]. The traversal is a pure function of
# that triple, and the four
# callers ask for the same ring several times per closed chain. The cache
# is bounded; the oldest entry is evicted first.
_RING_ORDER_CACHE: Dict[Any, Optional[List[int]]] = {}
_RING_ORDER_CACHE_MAX = 256
_RING_ORDER_MISS = object()


def chain_polyline(det: Any,
                   anchor_positions: Optional[Dict[Any, Any]],
                   min_points: int = CHAIN_MIN_POLYLINE) -> Optional[
                       List[Tuple[float, float]]]:
    """Ordered polyline for one PEAK_CHAIN detection, or None if unusable.

    A chain with fewer than `min_points` ordered members is rejected: the
    turn-angle sequence would be empty or single-valued, so the descriptor
    would be constant and would add a slot that carries no information.
    Closure is NOT used to close the ring here -- the caller decides
    whether to append the first vertex (see `close_polyline`).
    """
    pts = member_positions(det, anchor_positions)
    if len(pts) < min_points:
        return None
    if any(not (math.isfinite(p[0]) and math.isfinite(p[1])) for p in pts):
        return None
    return pts


def close_polyline(pts: List[Tuple[float, float]],
                   closed: bool = True) -> List[Tuple[float, float]]:
    """Append the first vertex when `closed`, making a ring walkable.

    A ring-shaped contour is analysed as a cycle, so its polyline must
    return to the start. Guarded against degenerate zero-length rings and
    against duplicating a vertex that is already present.
    """
    if not closed or len(pts) < 3:
        return pts
    first, last = pts[0], pts[-1]
    if abs(first[0] - last[0]) < 1e-9 and abs(first[1] - last[1]) < 1e-9:
        return pts
    return list(pts) + [first]


def turn_angles(pts: List[Tuple[float, float]]) -> List[float]:
    """Signed turn angle at every interior vertex, in (-pi, pi].

    The turn at vertex i is the angle between the incoming and outgoing
    segments, signed by the 2-D cross product so left and right turns are
    distinguishable. This is the standard discrete curvature of a polyline
    and is what a curvature-tuned cortical unit responds to.
    """
    out: List[float] = []
    for i in range(1, len(pts) - 1):
        ax, ay = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
        bx, by = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
        cross = ax * by - ay * bx
        dot = ax * bx + ay * by
        out.append(math.atan2(cross, dot))
    return out


def signed_curvature_sequence(pts: List[Tuple[float, float]]) -> List[float]:
    """Per-vertex curvature 2*sin(turn/2)/|chord|, signed.

    Normalising the raw turn angle by the local chord length keeps the
    measure comparable across chain lengths, so a 3-peak tight corner and
    a 9-peak tight corner land in the same bin.
    """
    out: List[float] = []
    for i in range(1, len(pts) - 1):
        ax = pts[i][0] - pts[i - 1][0]
        ay = pts[i][1] - pts[i - 1][1]
        bx = pts[i + 1][0] - pts[i][0]
        by = pts[i + 1][1] - pts[i][1]
        chord = math.hypot(ax + bx, ay + by)
        if chord <= 1e-9:
            continue
        turn = math.atan2(ax * by - ay * bx, ax * bx + ay * by)
        # Menger curvature of the three consecutive points: for a circle arc
        # of radius R this equals 1/R (the old sin(turn/2) numerator was half).
        out.append(2.0 * math.sin(turn) / chord)
    return out


def curvature_histogram(curvs: List[float], n_bins: int = N_CURV_BINS,
                        clip: float = CURV_CLIP) -> Tuple[float, ...]:
    """Graded bin histogram of per-vertex curvatures, normalised to sum 1.

    Uses signed curvature split about zero so convex and concave arcs are
    not merged into one "curvy" bucket -- the sign is what distinguishes
    them, and merging is exactly the information loss this replaced.
    """
    if not curvs:
        return (0.0,) * (2 * n_bins)
    step = clip / float(n_bins)
    hist = [0.0] * (2 * n_bins)

    def idx(v: float) -> int:
        q = int(abs(v) / step)
        return min(n_bins - 1, max(0, q))

    for c in curvs:
        if not math.isfinite(c):
            continue
        v = min(clip, max(-clip, c))
        hist[idx(v) if v >= 0.0 else n_bins + idx(v)] += 1.0
    total = sum(hist)
    if total <= 0.0:
        return (0.0,) * (2 * n_bins)
    return tuple(h / total for h in hist)



def centroid_and_area(pts: List[Tuple[float, float]],
                      closed: bool = False) -> Tuple[float, float, float]:
    """(cx, cy, area) of the polyline; area is 0 unless closed.

    Shoelace formula for a closed ring; open chains have no interior, so
    reporting a nonzero area for one would be fabricated extent.
    """
    if len(pts) < 2:
        return (0.0, 0.0, 0.0)
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    if not closed or len(pts) < 3:
        return (cx, cy, 0.0)
    acc = 0.0
    for i in range(len(pts) - 1):
        acc += pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1]
    return (cx, cy, abs(acc) / 2.0)


def member_entries(det: Any,
                   anchor_positions: Optional[Dict[Any, Any]]
                   ) -> List[Tuple[int, Tuple[float, float]]]:
    """(peak_index, (x, y)) per member, in the chain's own rho order.

    `peak_index` is the peak's index in the FIELD's peak list, recovered
    from the anchor as `anchor - PEAK_ANCHOR_BASE`. That distinction
    matters: the chain's rho order can arrive permuted, so positional index
    in this list is arbitrary and must not be used for any tie-break. The
    field peak index is the stable identity.
    """
    if det is None or anchor_positions is None:
        return []
    out: List[Tuple[int, Tuple[float, float]]] = []
    base = int(P.PEAK_ANCHOR_BASE)
    for role in getattr(det, "rho", ()) or ():
        if len(role) < 2 or role[0] != "member":
            continue
        pos = anchor_positions.get(role[1])
        if pos is None:
            continue
        try:
            x, y = float(pos[0]), float(pos[1])
        except (TypeError, IndexError, ValueError):
            continue
        try:
            idx = int(role[1]) - base
        except (TypeError, ValueError):
            idx = len(out)
        out.append((idx, (x, y)))
    return out


def member_positions(det: Any,
                     anchor_positions: Optional[Dict[Any, Any]]
                     ) -> List[Tuple[float, float]]:
    """Peak (x, y) for each member of `det`, in the chain's own order."""
    return [p for _idx, p in member_entries(det, anchor_positions)]


def _valid_ring_order(pts: List[Tuple[float, float]],
                      order: List[int]) -> bool:
    """True when `order` walks a simple closed ring of distinct points.

    The checks are the same shape facts ``_angular_ring_order`` enforces:
    distinct points, no edge crossing, strictly positive enclosed area, and
    total turning of +/-2*pi (Hopf Umlaufsatz), with a pi/2 tolerance that
    only a self-crossing vertex could violate. No distance threshold is
    introduced; this is the acceptance gate for a supplied link order.
    """
    m = len(order)
    if m < 3:
        return False
    if len({(float(pts[i][0]), float(pts[i][1])) for i in order}) != m:
        return False
    if not _polygon_is_simple(pts, order):
        return False
    area2 = 0.0
    for i in range(m):
        x0, y0 = pts[order[i]]
        x1, y1 = pts[order[(i + 1) % m]]
        area2 += x0 * y1 - x1 * y0
    if abs(area2) <= 1e-9:
        return False
    total = 0.0
    for i in range(m):
        a = pts[order[(i - 1) % m]]
        b = pts[order[i]]
        c = pts[order[(i + 1) % m]]
        v1x, v1y = b[0] - a[0], b[1] - a[1]
        v2x, v2y = c[0] - b[0], c[1] - b[1]
        total += math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)
    return abs(abs(total) - 2.0 * math.pi) <= 0.5 * math.pi


def order_ring_positions(pts: List[Tuple[float, float]],
                         indices: Optional[List[int]] = None,
                         link_order: Optional[List[int]] = None
                         ) -> Optional[List[int]]:
    """Traversal order for a closed ring of points, or None if not a ring.

    Why this exists
    ---------------
    A closed ring MUST be read in traversal order. `form_chains` emits a
    ring in the traversal order of the fundamental cycle it was detected
    from; the emission order IS the link order ([Ruling 1 / Part B.1]).
    When a caller has exactly that sequence, pass it as `link_order` and
    no geometry is consulted. This function exists for producers that
    do NOT carry the link order: then the contour order is recovered
    from positions alone, which is impossible to guarantee for a thin
    outline, so it is best-effort and may return None.

    Historically (before Part B.1) rings were reported as `sorted(members)`
    -- index order -- and this function rescued the contour from that. The
    sorted-members report is gone; the link order is preserved end to end.

    Method (no thresholds)
    ----------------------
    Each point's two NEAREST neighbours are taken as its ring adjacency.
    That is parameter-free: there is no distance cutoff to tune, and it
    reduces exactly to ring topology for any ring sampled finely enough to
    be a ring at all. Traversal starts at the lowest point under the same
    (x, y, ...) key form `form_chains` uses for D7 tie-breaking, and the
    first step goes toward the lower-index of that point's two neighbours.

    [Ruling 1 / Part B.1] `link_order`, when supplied, is the traversal
    the chain was BUILT with (the emission order of the chaining engine,
    i.e. the traversal of the contour). Spatial coordinates alone cannot
    resolve the sequence of a 6 px-wide outline, so when a valid link
    order is in hand it is used; the geometry below exists only as the
    fallback for producers that do not carry one. It must be a permutation
    of the point positions and is accepted only when it passes
    `_valid_ring_order` (distinct points, simple polygon, positive area,
    total turning +/-2*pi); otherwise the reconstruction runs as before.
    No threshold is introduced either way.

    `indices` supplies the FIELD peak index of each entry, used for that
    tie-break. It defaults to list position, which is only meaningful when
    the caller is passing a list already in a stable order -- callers that
    can permute the list must pass the real indices so the break is a
    function of the data rather than of arrival order. Later steps continue
    the cycle; where two unvisited continuations tie, the lower index wins,
    keeping the order deterministic.

    [SPEED] The traversal is a PURE function of (points, indices,
    link_order) [Build L / #13: the memo key includes link_order], and the
    four callers that need it (chain_formation, chain_flanks,
    fragment_ownership, anti_phase) ask for the SAME ring of the SAME chain
    up to four times per closed chain. The result is therefore memoised on
    the exact (points, indices, link_order) triple [Build L / #13]. The key is the point coordinates
    THEMSELVES, not their identity, so a re-derived chain with the same
    geometry hits the cache; the returned list is a copy, so a consumer that
    mutated it could not corrupt the cache. The cache is bounded and
    FIFO-evicted.
    """
    n = len(pts)
    if n < 3:
        return None
    if indices is None:
        indices = list(range(n))
    if len(indices) != n:
        return None

    #: [Build L / #13] the memo key MUST include link_order: the
    #: result is a function of (points, indices, link_order), not of
    #: (points, indices) alone.  Keying on the pair alone would serve
    #: a link-order-derived traversal to a geometry-only caller (and
    #: vice versa) for identical geometry.
    _lo_key = (tuple(int(i) for i in link_order)
               if link_order is not None else None)
    key = (tuple((float(p[0]), float(p[1])) for p in pts),
           tuple(int(i) for i in indices), _lo_key)
    cached = _RING_ORDER_CACHE.get(key, _RING_ORDER_MISS)
    # [Audit] a cache hit on the exact (points, indices, link_order)
    # key is already the validated answer for this call: return it
    # cleanly BEFORE re-running _valid_ring_order on a cached
    # link_order (the validation result cannot differ for the same
    # key, so the re-check only burned time).
    if cached is not _RING_ORDER_MISS:
        return list(cached) if cached is not None else None
    if link_order is not None:
        lo = [int(i) for i in link_order]
        if (len(lo) == n and sorted(lo) == list(range(n))
                and _valid_ring_order(pts, lo)):
            order = lo
            if len(_RING_ORDER_CACHE) >= _RING_ORDER_CACHE_MAX:
                for k in list(_RING_ORDER_CACHE.keys())[:1]:
                    _RING_ORDER_CACHE.pop(k, None)
            _RING_ORDER_CACHE[key] = order
            return list(order)

    order = _order_ring_positions_uncached(pts, indices)
    if len(_RING_ORDER_CACHE) >= _RING_ORDER_CACHE_MAX:
        # FIFO eviction: drop the oldest entry.
        for k in list(_RING_ORDER_CACHE.keys())[:1]:
            _RING_ORDER_CACHE.pop(k, None)
    _RING_ORDER_CACHE[key] = order
    return list(order) if order is not None else None


def _order_ring_positions_uncached(
    pts: List[Tuple[float, float]], indices: List[int]
) -> Optional[List[int]]:
    """The traversal itself (see `order_ring_positions` for the method)."""
    n = len(pts)

    neigh: List[List[int]] = []
    for i in range(n):
        d = sorted(
            ((math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]), j)
             for j in range(n) if j != i)
        )
        if len(d) < 2:
            return None
        neigh.append([j for _dist, j in d[:2]])

    # degree must be exactly 2 everywhere, else it is not a simple ring
    for i in range(n):
        if len(neigh[i]) != 2:
            return None
    # and the adjacency must be symmetric: a mutual nearest-neighbour pair
    for i in range(n):
        for j in neigh[i]:
            if i not in neigh[j]:
                return None

    start = min(range(n), key=lambda k: (pts[k][0], pts[k][1], indices[k]))
    a, b = neigh[start]
    first = min((a, b), key=lambda m: indices[m])
    order = [start, first]
    seen = {start, first}
    while len(order) < n:
        cur = order[-1]
        prev = order[-2]
        cands = [j for j in neigh[cur] if j != prev and j not in seen]
        if not cands:
            return _angular_ring_order(pts, indices)
        nxt = min(cands, key=lambda m: indices[m])
        order.append(nxt)
        seen.add(nxt)
    if len(order) != n:
        return _angular_ring_order(pts, indices)
    return order


def _polygon_is_simple(pts: List[Tuple[float, float]],
                       order: List[int]) -> bool:
    """True when the closed polygon visits distinct points and no two
    non-adjacent edges cross. Parameter-free; O(n^2), n is a chain."""
    m = len(order)
    if m < 3:
        return False
    for i in range(m):
        if pts[order[i]] == pts[order[(i + 1) % m]]:
            return False
    for i in range(m):
        a0 = pts[order[i]]
        a1 = pts[order[(i + 1) % m]]
        for j in range(i + 1, m):
            if j == i or (j + 1) % m == i or (i + 1) % m == j:
                continue            # same or adjacent edge
            b0 = pts[order[j]]
            b1 = pts[order[(j + 1) % m]]
            if _segments_cross(a0, a1, b0, b1):
                return False
    return True


def _segments_cross(p: Tuple[float, float], q: Tuple[float, float],
                    r: Tuple[float, float], s: Tuple[float, float]) -> bool:
    def orient(a, b, c):
        v = ((b[0] - a[0]) * (c[1] - a[1])
             - (b[1] - a[1]) * (c[0] - a[0]))
        if v > 1e-9:
            return 1
        if v < -1e-9:
            return -1
        return 0
    o1 = orient(p, q, r)
    o2 = orient(p, q, s)
    o3 = orient(r, s, p)
    o4 = orient(r, s, q)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _angular_ring_order(pts: List[Tuple[float, float]],
                        indices: List[int]) -> Optional[List[int]]:
    """Fallback traversal for a star-shaped ring whose sampling is uneven.

    The two-nearest-neighbour test above is exact only for evenly sampled
    rings: one member whose own two nearest neighbours are pulled off the
    contour makes the mutual-neighbour graph asymmetric and the whole ring
    unorderable (measured: a 37-member front silhouette, 5 asymmetric
    vertices).  A simple closed curve around a compact region is star-shaped
    about its centroid, so ordering by angle about the centroid IS the
    contour order there.

    The order is accepted only when it is demonstrably a ring and not an
    invented one: distinct points, a simple (non-self-intersecting) polygon,
    strictly positive enclosed area, and total turning +/-2*pi (Hopf
    Umlaufsatz).  A straight run (zero area), a figure-eight (coincident
    point / crossing edges) and a degenerate triangle all fail those checks,
    which are the same shape facts ``_total_turning_closes`` uses; no
    distance threshold is introduced.
    """
    n = len(pts)
    if n < 3:
        return None
    if len(set(pts)) != n:
        return None                     # coincident points: not a simple ring
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    order = sorted(range(n), key=lambda i: (
        math.atan2(pts[i][1] - cy, pts[i][0] - cx), indices[i]))
    if not _polygon_is_simple(pts, order):
        return None
    area2 = 0.0
    for i in range(n):
        x0, y0 = pts[order[i]]
        x1, y1 = pts[order[(i + 1) % n]]
        area2 += x0 * y1 - x1 * y0
    if abs(area2) <= 1e-9:
        return None
    total = 0.0
    for i in range(n):
        a = pts[order[(i - 1) % n]]
        b = pts[order[i]]
        c = pts[order[(i + 1) % n]]
        v1x, v1y = b[0] - a[0], b[1] - a[1]
        v2x, v2y = c[0] - b[0], c[1] - b[1]
        total += math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)
    if abs(abs(total) - 2.0 * math.pi) > 0.5 * math.pi:
        return None
    return order


def chain_polyline_for_detection(
    det: Any,
    anchor_positions: Optional[Dict[Any, Any]],
    min_points: int = CHAIN_MIN_POLYLINE,
) -> Optional[Dict[str, Any]]:
    """Everything the Shape lenses need, computed once per chain.

    Returns a dict (or None when the chain is unusable) with:
      points      ordered polyline
      closed      ring flag (closure_bin on the PEAK_CHAIN signature)
      curvatures  signed curvature sequence
      curvature_hist  2*n_bins graded histogram
      turns       raw turn angles
      area        shoelace area (0 when open)
      centroid    (cx, cy)
      length      total Euclidean path length

    Computing this once keeps the five Shape lenses from recomputing the
    same geometry, and makes them agree slot-for-slot by construction.
    """
    entries = member_entries(det, anchor_positions)
    if len(entries) < min_points:
        return None
    idxs = [e[0] for e in entries]
    pts = [e[1] for e in entries]
    if any(not (math.isfinite(p[0]) and math.isfinite(p[1])) for p in pts):
        return None
    # [F1] ONE reader of the closure slot.
    closed = chain_is_closed(det)
    if closed:
        # A ring's members arrive in index order, which is not a traversal.
        # Reorder them along the contour so the geometry below describes the
        # contour instead of the member numbering. The break uses the FIELD
        # peak indices, not list position, so the traversal is a function of
        # the field and not of how the chain happened to arrive. If the
        # points do not form a simple cycle the engine's order is kept
        # unchanged -- better to measure the engine's output than to invent.
        order = order_ring_positions(pts, idxs,
                                      link_order=list(range(len(pts))))
        if order is not None:
            pts = [pts[i] for i in order]
    walk = close_polyline(pts, closed)
    curv = signed_curvature_sequence(walk)
    cx, cy, area = centroid_and_area(walk, closed)
    length = sum(math.hypot(walk[i + 1][0] - walk[i][0],
                            walk[i + 1][1] - walk[i][1])
                 for i in range(len(walk) - 1))
    return dict(
        points=pts, closed=closed, walk=walk,
        curvatures=curv,
        curvature_hist=curvature_histogram(curv),
        turns=turn_angles(walk),
        area=area, centroid=(cx, cy), length=length,
    )



if __name__ == "__main__":
    # smoke: a square ring must give 4 roughly equal right turns.
    sq = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    g = chain_polyline_for_detection(
        type("D", (), {"alpha": 1,
                       "sigma": type("S", (), {"quantized": (4, 0, 0, 1, 0, 0)})(),
                       "rho": (("entity", 1, 0, "+"),
                               ("member", "m0", 0, "+"),
                               ("member", "m1", 1, "+"),
                               ("member", "m2", 2, "+"),
                               ("member", "m3", 3, "+"))})(),
        {"m0": sq[0], "m1": sq[1], "m2": sq[2], "m3": sq[3]})
    print("closed:", g["closed"], "area:", round(g["area"], 2),
          "turns:", [round(x, 3) for x in g["turns"]])


def chain_is_closed(det: Any) -> bool:
    """Whether a PEAK_CHAIN detection reports itself as a closed ring.

    The flag is the chain's OWN closure slot (slot 3 of the six PEAK_CHAIN
    slots), measured by the chain lens from the total turning of the chain
    (the Hopf Umlaufsatz test). It is not inferred from a region.
    """
    try:
        q = det.sigma.quantized
        if len(q) < 4:
            return False
        return float(q[3]) >= 0.5
    except Exception:
        return False


def chain_polylines(
    dets: Optional[List[Any]],
    anchor_positions: Optional[Dict[Any, Any]],
    with_closure: bool = False,
) -> Dict[Any, Any]:
    """anchor -> ordered polyline, one per PEAK_CHAIN (a contour FRAGMENT).

    The chain's member order IS the polyline's order, so the polyline is
    determined by the field rather than by a drawing routine, and the chain's
    own closure slot says whether it is a ring. There is no region, no chord
    envelope and no entity here: a fragment is what it is.

    `with_closure=True` returns `anchor -> (polyline, closed)`.
    """
    out: Dict[Any, Any] = {}
    for det in (dets or ()):
        pts = chain_polyline(det, anchor_positions)
        if not pts:
            continue
        closed = chain_is_closed(det)
        if with_closure:
            out[det.alpha] = (close_polyline(pts, closed), closed)
        else:
            out[det.alpha] = pts
    return out

```

### `mechanisms/contours_ownership/complex_links.py:1-203`

```python
"""[STAGE 6 / R5] The CurveComplex link rule: one step of geometry.

Which Contours belong to one complex?  The old rule read a temporal EMA
(`Edge.weight` of CONTOUR_CONTINUITY / JUNCTION_CONTOUR).  On the first
presentation that weight is 0.0, so every complex was one Contour; with the
weight available every pair within reach linked and one complex swallowed the
graph (stage 5, A2 trial; reproduced on the multi-step route in stage 6, 0a).

This rule (pre-registered, diagnostics/results/phase6_preregistration.md,
section 4) reads no weight at all:

  * evidence is geometry between contour ENDS in this step: the gap between
    the two end vertices, and the bend, i.e. how far the step from one end to
    the other departs from the direction each contour is travelling in there;
  * a link is possible iff gap <= GAP_MAX and bend <= BEND_MAX;
  * each END takes at most one link (best first), so a Contour has degree
    <= 2 and a complex is a simple path or a cycle;
  * a Junction within GAP_MAX of an end takes that end (the nearest one,
    unless a second junction is nearly as near); an end a junction holds is
    not available for a contour link.  A junction may hold any number of ends.

Pure geometry: no graph, no state.  `lenses/v4.py` (CurveComplexLens) and
`diagnostics/phase6_complex_rule.py` both call `group`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: adjacent cells of the region grid, the diagonal included (1.77 scales)
GAP_MAX: float = 1.8
#: one step of direction on that grid
BEND_MAX: float = math.pi / 4.0
#: two junctions this close in distance (as seen from an end) are not told apart
JUNCTION_MARGIN: float = 0.5
_EPS = 1e-9


@dataclass(frozen=True)
class ContourEnds:
    """A Contour as the rule sees it: its two ends and where each one heads."""
    key: Any                                   # canonical identity (sortable)
    ends: Tuple[Tuple[float, float], Tuple[float, float]]
    out: Tuple[Tuple[float, float], Tuple[float, float]]   # unit, pointing away


def contour_ends(key: Any, pts: Sequence[Tuple[float, float]],
                 mean_theta: Optional[float]) -> Optional[ContourEnds]:
    """Ends and outward directions of a contour polyline (member order).

    With two or more distinct vertices the outward direction of an end is the
    last segment, pointing away from the contour.  A one-vertex contour has no
    segment: its two "ends" are the same point, heading the two ways along its
    own mean orientation.  None when neither is available."""
    p = [(float(x), float(y)) for x, y in pts]
    if not p:
        return None

    def unit(dx, dy):
        n = math.hypot(dx, dy)
        return (dx / n, dy / n) if n > 0.0 else None

    first = last = None
    if len(p) >= 2:
        for q in p[1:]:
            first = unit(p[0][0] - q[0], p[0][1] - q[1])
            if first is not None:
                break
        for q in reversed(p[:-1]):
            last = unit(p[-1][0] - q[0], p[-1][1] - q[1])
            if last is not None:
                break
    if first is None or last is None:
        if mean_theta is None:
            return None
        t = (math.cos(mean_theta), math.sin(mean_theta))
        return ContourEnds(key=key, ends=(p[0], p[-1]),
                           out=((-t[0], -t[1]), t))
    return ContourEnds(key=key, ends=(p[0], p[-1]), out=(first, last))


def _angle(u: Tuple[float, float], v: Tuple[float, float]) -> float:
    d = max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))
    return math.acos(d)


def link_evidence(a: ContourEnds, ea: int, b: ContourEnds, eb: int,
                  scale: float) -> Tuple[float, float]:
    """(gap in scales, bend in radians) between end `ea` of a and `eb` of b."""
    pa, pb = a.ends[ea], b.ends[eb]
    dx, dy = pb[0] - pa[0], pb[1] - pa[1]
    gap_px = math.hypot(dx, dy)
    into_b = (-b.out[eb][0], -b.out[eb][1])
    if gap_px <= 0.0:
        return 0.0, _angle(a.out[ea], into_b)
    c = (dx / gap_px, dy / gap_px)
    return gap_px / scale, max(_angle(a.out[ea], c), _angle(c, into_b))


def group(
    contours: Sequence[ContourEnds],
    junctions: Sequence[Tuple[Any, Tuple[float, float]]],
    scale: float,
    gap_max: float = GAP_MAX,
    bend_max: float = BEND_MAX,
    junction_margin: float = JUNCTION_MARGIN,
) -> Tuple[List[Tuple[List[Any], List[Any]]], Dict[str, int]]:
    """Group contours (and the junctions that hold their ends) into complexes.

    Returns `(complexes, stats)`; a complex is `(contour keys, junction keys)`,
    both sorted, and the complexes are sorted by their first contour key.
    Junctions that hold no end are not in any complex.  Deterministic: every
    order is the canonical key order and every tie is broken by it.
    `stats["max_contour_degree"]` is the largest number of contour-to-contour
    links any one Contour took (never above 2).
    """
    scale = float(scale)
    cs = sorted(contours, key=lambda c: c.key)
    js = sorted(junctions, key=lambda j: j[0])
    stats = {"candidates": 0, "links": 0, "ends_on_junctions": 0,
             "ends_junction_ambiguous": 0, "max_contour_degree": 0}
    taken: Dict[Tuple[int, int], Any] = {}        # (contour index, end) -> owner
    j_links: List[Tuple[int, int]] = []           # (contour index, junction index)
    cands: List[Tuple[float, int, int, int, int]] = []
    if scale > 0.0:
        for ci, c in enumerate(cs):
            one_place = c.ends[0] == c.ends[1]
            # a one-vertex contour has ONE place: one junction at most
            for e in ((0,) if one_place else (0, 1)):
                best = second = None
                best_j = -1
                for ji, (_k, pj) in enumerate(js):
                    d = math.hypot(pj[0] - c.ends[e][0], pj[1] - c.ends[e][1]) / scale
                    if best is None or d < best:
                        second, best, best_j = best, d, ji
                    elif second is None or d < second:
                        second = d
                if best is None or best > gap_max + _EPS:
                    continue
                if second is not None and (second - best) < junction_margin:
                    stats["ends_junction_ambiguous"] += 1
                    continue
                taken[(ci, e)] = ("J", best_j)
                if one_place:
                    taken[(ci, 1)] = ("J", best_j)
                j_links.append((ci, best_j))
                stats["ends_on_junctions"] += 1
        for ai in range(len(cs)):
            for bi in range(ai + 1, len(cs)):
                for ea in (0, 1):
                    if (ai, ea) in taken:
                        continue
                    for eb in (0, 1):
                        if (bi, eb) in taken:
                            continue
                        gap, bend = link_evidence(cs[ai], ea, cs[bi], eb, scale)
                        if gap <= gap_max + _EPS and bend <= bend_max + _EPS:
                            cands.append((gap / gap_max + bend / bend_max,
                                          ai, ea, bi, eb))
        stats["candidates"] = len(cands)
        cands.sort()
    parent = list(range(len(cs) + len(js)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    degree = [0] * len(cs)
    for _cost, ai, ea, bi, eb in cands:
        if (ai, ea) in taken or (bi, eb) in taken:
            continue
        if find(ai) == find(bi) and (cs[ai].ends[0] == cs[ai].ends[1]
                                     or cs[bi].ends[0] == cs[bi].ends[1]):
            # a one-vertex contour has ONE place: linking both of its "ends"
            # to the same partner would count that place twice
            continue
        taken[(ai, ea)] = ("C", bi)
        taken[(bi, eb)] = ("C", ai)
        degree[ai] += 1
        degree[bi] += 1
        union(ai, bi)
        stats["links"] += 1
    stats["max_contour_degree"] = max(degree) if degree else 0
    for ci, ji in j_links:
        union(ci, len(cs) + ji)
    comps: Dict[int, Tuple[List[Any], List[Any]]] = {}
    for ci, c in enumerate(cs):
        comps.setdefault(find(ci), ([], []))[0].append(c.key)
    held = {ji for _ci, ji in j_links}
    for ji, (k, _p) in enumerate(js):
        if ji in held:
            comps.setdefault(find(len(cs) + ji), ([], []))[1].append(k)
    out = [(sorted(cc), sorted(jj)) for cc, jj in comps.values() if cc]
    out.sort(key=lambda t: t[0][0])
    return out, stats

```

### `mechanisms/contours_ownership/fragment_ownership.py:1-710`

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
import mechanisms.contracts._text as P

from mechanisms.contracts.hashing import serialize_value, _detection_sort_key
from mechanisms.contours_ownership.chain_flanks import ChannelSampler, PERPENDICULAR_SCALE
from mechanisms.contours_ownership.chain_polylines import chain_is_closed, order_ring_positions
from mechanisms.contours_ownership.ownership import combine_ownership_logodds, ownership_logodds, ownership_probability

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
    from mechanisms.enclosure.interior_field import ownership_from_enclosure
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
    from mechanisms.contours_ownership.chain_formation import ALIGNMENT_TOL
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
        from mechanisms.enclosure.interior_field import interior_field_for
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

### `mechanisms/contours_ownership/ownership.py:1-255`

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
