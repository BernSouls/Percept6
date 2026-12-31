            # at occluder boundaries, 0 accepted bridges remains the
            # expected, non-fabricating outcome -- this widens the
            # SEARCH, not the acceptance.)
            radius_pair = max(radius, 0.5 * d + wl)
            ta = _nearest_transversal(
                g, tree, piece_of, ea, pa_id, th[ea], radius_pair, tj_min_angle
            )
            tb = _nearest_transversal(
                g, tree, piece_of, eb, pb_id, th[eb], radius_pair, tj_min_angle
            )
            same_bar = bool(ta is not None and tb is not None and ta[3] == tb[3])
            ca = (
                0.0
                if ta is None
                else max(0.0, 1.0 - ta[0] / radius_pair)
                * ((-ta[1] - tj_min_angle) / (math.pi / 2.0 - tj_min_angle))
            )
            cb = (
                0.0
                if tb is None
                else max(0.0, 1.0 - tb[0] / radius_pair)
                * ((-tb[1] - tj_min_angle) / (math.pi / 2.0 - tj_min_angle))
            )
            ca = min(1.0, max(0.0, ca))
            cb = min(1.0, max(0.0, cb))
            grade_rel = (
                max(0.0, 1.0 - rel["err"] / relat_tol)
                if math.isfinite(rel["err"])
                else 0.0
            )
            # [A3#13] only form_chains_detailed sets g["curv"]; a direct
            # _find_bridges caller raised KeyError.
            curv = g.get("curv", {})
            ka, kb = curv.get(ea, 0.0), curv.get(eb, 0.0)
            if abs(ka) + abs(kb) > 1e-12:
                grade_curv = 1.0 - abs(ka - kb) / (abs(ka) + abs(kb))
            else:
                grade_curv = 1.0
            strength = grade_rel * ca * cb * grade_curv
            reason = None
            if not math.isfinite(rel["err"]) or rel["err"] > relat_tol:
                reason = "not_relatable"
            elif ta is None or tb is None:
                reason = "no_transversal_bar"
            elif not same_bar:
                reason = "bar_differs"
            elif strength < min_strength:
                reason = "weak"
            cands.append(
                dict(
                    a=int(ea),
                    b=int(eb),
                    piece_a=int(pa_id),
                    piece_b=int(pb_id),
                    d_px=float(d),
                    d_wl=float(d / wl),
                    relat_err=None
                    if not math.isfinite(rel["err"])
                    else float(rel["err"]),
                    R_px=None if not math.isfinite(rel["R"]) else float(rel["R"]),
                    bar_piece=None if not same_bar else int(ta[3]),
                    bar_a=None
                    if ta is None
                    else [int(ta[2]), float(ta[0] / wl), math.degrees(-ta[1])],
                    bar_b=None
                    if tb is None
                    else [int(tb[2]), float(tb[0] / wl), math.degrees(-tb[1])],
                    grade_rel=float(grade_rel),
                    grade_a=float(ca),
                    grade_b=float(cb),
                    grade_curv=float(grade_curv),
                    strength=float(strength),
                    accepted=reason is None,
                    reason=reason,
                )
            )
    # Deterministic greedy acceptance: strongest first, then (a, b). One
    # bridge per end, so no vertex ever gains a second link.
    cands.sort(key=lambda c: (-c["strength"], c["a"], c["b"]))
    used: Set[int] = set()
    accepted: List[Dict] = []
    # [A3#4] "one bridge per end" does NOT prevent a cycle: two bridges can join
    # the same pair of pieces, or three pieces can be joined in a loop. The
    # resulting cyclic "forest" made `_subtree_adj` walk back into main and
    # `_decompose_paths` recurse on essentially the same graph (RecursionError).
    # A union-find over the PIECES refuses a bridge that would close a cycle.
    puf: Dict[int, int] = {pid: pid for pid in pieces}

    def pfind(x: int) -> int:
        while puf[x] != x:
            puf[x] = puf[puf[x]]
            x = puf[x]
        return x

    for c in cands:
        if not c["accepted"]:
            continue
        if c["a"] in used or c["b"] in used:
            c["accepted"] = False
            c["reason"] = "end_already_bridged"
            continue
        ra, rb = pfind(c["piece_a"]), pfind(c["piece_b"])
        if ra == rb:
            c["accepted"] = False
            c["reason"] = "would_close_cycle"
            continue
        puf[max(ra, rb)] = min(ra, rb)
        used.add(c["a"])
        used.add(c["b"])
        accepted.append(c)
    accepted.sort(key=lambda c: (c["a"], c["b"]))
    # [Part 4] amodal-bridge metadata sidecar DELETED (was opt-in
    # ``enable_amodal_bridges``: candidates never merged into chains).
    return accepted, cands


def form_chains(
    peaks: List[Dict],
    endstopped_map,
    median_wavelength: float,
    chain_max_gap_factor: float = 2.0,
    chain_angle_tol: float = 0.3,  # [M2] superseded by co-circularity
    chain_endstop_max: float = CHAIN_ENDSTOP_MAX,
    chain_min_peaks: int = 2,
    orientations: Optional[np.ndarray] = None,
    integration: Optional[np.ndarray] = None,
    sfs: Optional[np.ndarray] = None,
    link_support_min: float = LINK_SUPPORT_MIN,
) -> List[Tuple[List[int], bool]]:
    """Group peaks into chains. Returns (chain, is_ring) tuples, each chain
    being a list of indices into ``peaks`` ordered along the chain. Chains
    smaller than ``chain_min_peaks`` are dropped. Uses only peak["x"],
    peak["y"], peak["theta"] (or ``orientations`` when supplied, which is
    the same length and index-aligned with ``peaks``).

    ``integration``/``sfs`` are the field's integration array and spatial
    frequencies. When supplied, the link-support rule (LINK_SUPPORT_MIN) is
    applied; when omitted, only the geometric, corner and end-stop rules
    gate adjacency, which is the behaviour callers that have no field (unit
    tests, synthetic peak lists) rely on.

    ``endstopped_map`` is the R-D3 v2 evidence bundle:
    ``(rel_best, side[, thetas])`` from
    ``lenses.derived_common.endstopped_map_for(observation)`` —
    the RAW pre-normalization energy plane and the map's open-side sign,
    or a plain 4-D raw-energy array (side=None — the chord gate then never
    rejects), or None (no evidence, nothing rejects). The chord gate
    follows the R-D3 v2 amendment: matched-orientation evidence floored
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
    # [FIX-6/U3c] mint T-contacts from the cuts (transversality +
    # support gated); reset on every call beside the bridge ledger.
    global LAST_T_CONTACTS
    LAST_T_CONTACTS = (_t_contacts_from_cuts(g, tree, _cuts)
                       if _cuts else [])
    g["t_contacts"] = LAST_T_CONTACTS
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
    global LAST_BRIDGE_CANDIDATES, LAST_T_CONTACTS
    LAST_BRIDGE_CANDIDATES = []
    LAST_T_CONTACTS = []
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
    # [FIX-6/U3c] mint T-contacts on the pure split tree, before any
    # bridge edges are appended below.
    LAST_T_CONTACTS = _t_contacts_from_cuts(g, tree, cuts) if cuts else []
    g["t_contacts"] = LAST_T_CONTACTS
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

### `contours_ownership/chain_polylines.py:1-650`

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
import contracts._text as P

# [Commit G] single source in contracts._text (was a drifted local
# literal shadowing an unread _text value of 8; live value unchanged):
# a chain polyline with fewer points than this cannot carry a shape --
# 3 is the minimum for a non-degenerate turn angle at the middle vertex.
CHAIN_MIN_POLYLINE = int(P.CHAIN_MIN_POLYLINE)

# curvature of a 3-point arc is the Menger curvature 2*sin(turn)/|chord|
# (turn = exterior angle at the middle vertex; equals 1/R on a circle);
# a straight run has turn == 0. Bins span [0, CURV_CLIP] as a graded,
# unsigned quantity.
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


def _vertex_triples(pts: List[Tuple[float, float]],
                    closed: bool = False
                    ) -> List[Tuple[Tuple[float, float], Tuple[float, float],
                                     Tuple[float, float]]]:
    """(prev, vertex, next) triples the turn/curvature sequences measure.

    [B6a] a CLOSED ring is a cycle: every vertex has neighbours on both
    sides (the seam vertex wraps to the last), so the triples are cyclic
    and one per vertex -- member/vertex correspondence is preserved.
    An open polyline measures interior vertices only.
    """
    n = len(pts)
    if closed and n >= 3:
        return [(pts[(i - 1) % n], pts[i], pts[(i + 1) % n])
                for i in range(n)]
    return [(pts[i - 1], pts[i], pts[i + 1]) for i in range(1, n - 1)]


def turn_angles(pts: List[Tuple[float, float]],
                closed: bool = False) -> List[float]:
    """Signed turn angle at every measured vertex, in (-pi, pi].

    The turn at vertex i is the angle between the incoming and outgoing
    segments, signed by the 2-D cross product so left and right turns are
    distinguishable. This is the standard discrete curvature of a polyline
    and is what a curvature-tuned cortical unit responds to.

    [B6a] with `closed=True` the ring is treated cyclically: one turn per
    vertex, aligned with `pts` (the seam vertex included), instead of the
    interior-only sequence of an open chain.
    """
    out: List[float] = []
    for p_prev, p, p_next in _vertex_triples(pts, closed):
        ax, ay = p[0] - p_prev[0], p[1] - p_prev[1]
        bx, by = p_next[0] - p[0], p_next[1] - p[1]
        cross = ax * by - ay * bx
        dot = ax * bx + ay * by
        out.append(math.atan2(cross, dot))
    return out


def signed_curvature_sequence(pts: List[Tuple[float, float]],
                              closed: bool = False) -> List[float]:
    """Per-vertex Menger curvature 2*sin(turn)/|chord|, signed.

    Normalising the raw turn angle by the local chord length keeps the
    measure comparable across chain lengths, so a 3-peak tight corner and
    a 9-peak tight corner land in the same bin.

    [B6a] with `closed=True` the sequence is CYCLIC: one curvature per
    vertex, aligned with `pts` including the seam (a degenerate chord
    contributes 0.0 rather than dropping the vertex and shifting every
    later correspondence).  Open chains keep the interior-only sequence.
    """
    cyclic = bool(closed) and len(pts) >= 3
    out: List[float] = []
    for p_prev, p, p_next in _vertex_triples(pts, closed):
        ax = p[0] - p_prev[0]
        ay = p[1] - p_prev[1]
        bx = p_next[0] - p[0]
        by = p_next[1] - p[1]
        chord = math.hypot(ax + bx, ay + by)
        if chord <= 1e-9:
            if cyclic:
                out.append(0.0)
            continue
        turn = math.atan2(ax * by - ay * bx, ax * bx + ay * by)
        # Menger curvature of the three consecutive points: for a circle arc
        # of radius R this equals 1/R (2*sin(turn)/|chord|, turn exterior).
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
    # [B6a] turns/curvatures are measured CYCLICALLY on the ring's own
    # vertices (not on the duplicated-seam walk), so a closed chain's
    # sequences align 1:1 with `points` -- seam vertex included.
    curv = signed_curvature_sequence(pts, closed)
    cx, cy, area = centroid_and_area(walk, closed)
    length = sum(math.hypot(walk[i + 1][0] - walk[i][0],
                            walk[i + 1][1] - walk[i][1])
                 for i in range(len(walk) - 1))
    return dict(
        points=pts, closed=closed, walk=walk,
        curvatures=curv,
        curvature_hist=curvature_histogram(curv),
        turns=turn_angles(pts, closed),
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

### `contours_ownership/complex_links.py:1-271`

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

Pure geometry: no graph, no state.  `fixed_features/v4.py` (CurveComplexLens) and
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
        # [C1] exact-value-preserving junction search.  An end is
        # ACCEPTED only when best <= gap_max, and flagged ambiguous
        # only when second - best < junction_margin.  So a junction
        # returning from the search must cover every junction that
        # could be best-accepted (distance <= gap_max*scale px) AND
        # every junction that could witness ambiguity against an
        # accepted best (second < best + margin <= (gap_max +
        # junction_margin)*scale px).  A grid cell of
        # (gap_max + junction_margin)*scale px with its 3x3 block
        # covers exactly that reach: any point more than one cell
        # away on an axis is farther than the reach on that axis.
        # Distances inside are computed identically to the full scan,
        # and the scan order (grid cell-major) only matters through
        # the strict `<` comparisons, which keep the same nearest /
        # second-nearest VALUES regardless of order -- best_j can
        # differ only on an exact distance tie between two junctions,
        # where the full scan kept the lowest ji; the grid version
        # keeps the first minimum encountered, then the same '<' rule
        # applies.  (Tie-breaking between equidistant junctions is
        # NOT preserved in general -- see the loop note below.)
        _reach = (gap_max + junction_margin) * scale
        _jgrid: Dict[Tuple[int, int], List[int]] = {}
        if _reach > 0.0:
            for ji, (_k, pj) in enumerate(js):
                _jgrid.setdefault((int(math.floor(pj[0] / _reach)),
                                    int(math.floor(pj[1] / _reach))),
                                   []).append(ji)
        _ncell = 1   # cell == reach, so the 3x3 block covers +/- reach
        for ci, c in enumerate(cs):
            one_place = c.ends[0] == c.ends[1]
            # a one-vertex contour has ONE place: one junction at most
            for e in ((0,) if one_place else (0, 1)):
                best = second = None
                best_j = -1
                if _reach > 0.0:
                    _ex, _ey = c.ends[e]
                    _gx, _gy = (int(math.floor(_ex / _reach)),
                                int(math.floor(_ey / _reach)))
                    _near = [ji for _cx in range(_gx - _ncell, _gx + _ncell + 1)
                             for _cy in range(_gy - _ncell, _gy + _ncell + 1)
                             for ji in _jgrid.get((_cx, _cy), ())]
                else:
                    _near = range(len(js))
                for ji in _near:
                    _k, pj = js[ji]
                    d = math.hypot(pj[0] - c.ends[e][0], pj[1] - c.ends[e][1]) / scale
                    # [C1] the `ji < best_j` tie-break makes the chosen
                    # junction the LOWEST index among equidistant minima,
                    # exactly as the full scan did -- regardless of the
                    # grid iteration order.
                    if (best is None or d < best
                            or (d == best and ji < best_j)):
                        if best is not None and d >= best:
                            second = best      # equidistant old best
                        else:
                            second = best
                        best, best_j = d, ji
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
        # [C1] ends-to-ends candidates via a uniform grid over end
        # positions (cell = gap_max*scale px): only ends within
        # gap_max*scale px can satisfy gap <= gap_max, and the
        # expensive link_evidence (which computes the bend) runs only
        # for those pairs.  Candidates are generated per end pair and
        # then sorted -- the sort makes generation order irrelevant,
        # and the (cost, ai, ea, bi, eb) tuples are identical to the
        # full pair scan's.
        _ends_grid: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        _ecell = gap_max * scale
        if _ecell > 0.0:
            for _ci, _c in enumerate(cs):
                for _e in (0, 1):
                    _px, _py = _c.ends[_e]
                    _ends_grid.setdefault(
                        (int(math.floor(_px / _ecell)),
                         int(math.floor(_py / _ecell))), []).append((_ci, _e))
            for ai in range(len(cs)):
                for ea in (0, 1):
                    if (ai, ea) in taken:
                        continue
                    _pa = cs[ai].ends[ea]
                    _gx, _gy = (int(math.floor(_pa[0] / _ecell)),
                                int(math.floor(_pa[1] / _ecell)))
                    for _cx in range(_gx - 1, _gx + 2):
                        for _cy in range(_gy - 1, _gy + 2):
                            for bi, eb in _ends_grid.get((_cx, _cy), ()):
                                if bi <= ai or (bi, eb) in taken:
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
