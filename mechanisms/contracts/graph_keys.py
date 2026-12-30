"""Deterministic key and kNN helpers salvaged from orchestration/binder.py.

Pure stateless implementations: no ConceptGraph cache mutation, no Binder
state, explicit ``None`` when a distance is unmeasured, and deterministic
tie-breaking by node id.  Large point sets should use a spatial index; the
notes on each function say when the implementation is an exact small-N
reference.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "canonical_node_key",
    "canonical_pair_key",
    "content_key_index",
    "median_nn_distance",
    "effective_degree_radius",
    "symmetric_knn_filter",
]


def _pattern_table(source: Any) -> Mapping[Any, int]:
    if hasattr(source, "items"):
        return source
    table = getattr(source, "_pattern_node_id_by_key", None)
    return table or {}


def canonical_node_key(source: Any, nid: int) -> Tuple[Any, ...]:
    """Order-independent content key of a node (no build-order dependence).

    ``source`` is either a ``{(lens, sig_hash): nid}`` mapping or an object
    exposing ``_pattern_node_id_by_key``.  Pure and stateless: no cache is
    written onto the graph.  The inverse lookup is a linear scan of the table
    (O(pattern count)); precompute :func:`content_key_index` when keying many
    nodes in a loop.  Falls back to the numeric id when no pattern exists.
    """
    table = _pattern_table(source)
    target = int(nid)
    for key, got in table.items():
        if int(got) == target:
            return (str(key[0]), bytes(key[1]))
    return ("", b"", target)


def content_key_index(source: Any) -> Dict[int, Tuple[Any, ...]]:
    """Precompute ``nid -> canonical content key`` once (deterministic)."""
    table = _pattern_table(source)
    out: Dict[int, Tuple[Any, ...]] = {}
    for key in sorted(table, key=lambda k: (str(k[0]), bytes(k[1]))):
        nid = int(table[key])
        out.setdefault(nid, (str(key[0]), bytes(key[1])))
    return out


def canonical_pair_key(source: Any, u: int, v: int) -> Tuple[Any, ...]:
    """Order-independent content key of an unordered node pair."""
    a = canonical_node_key(source, u)
    b = canonical_node_key(source, v)
    return (a, b) if a <= b else (b, a)


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    k = min(len(a), len(b))
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(k)))


def median_nn_distance(points: Iterable[Optional[Sequence[float]]]
                       ) -> Optional[float]:
    """Median nearest-neighbour Euclidean distance among positioned points.

    Returns ``None`` for fewer than two finite points (no fake zero).  This is
    the exact small-N reference implementation: it is O(N^2) over points, so
    for large N use a spatial index / kNN structure or bound the candidate
    set first.  Coordinates may be any dimension (common dimensions used).
    """
    pts: List[Tuple[float, ...]] = []
    for p in points:
        if p is None:
            continue
        try:
            q = tuple(float(x) for x in p)
        except (TypeError, ValueError):
            continue
        if q and all(math.isfinite(x) for x in q):
            pts.append(q)
    if len(pts) < 2:
        return None
    nn_dists: List[float] = []
    for i, pi in enumerate(pts):
        best = math.inf
        for j, pj in enumerate(pts):
            if i == j:
                continue
            d = _dist(pi, pj)
            if d < best:
                best = d
        if math.isfinite(best):
            nn_dists.append(best)
    if not nn_dists:
        return None
    nn_dists.sort()
    mid = len(nn_dists) // 2
    if len(nn_dists) % 2 == 1:
        return nn_dists[mid]
    return 0.5 * (nn_dists[mid - 1] + nn_dists[mid])


def effective_degree_radius(l_med: Optional[float], *,
                            kappa: float = 1.5,
                            floor: float = 1e-6) -> float:
    """Scale-adaptive radius ``max(kappa * l_med, floor)``.

    ``l_med`` is the scene median nearest-neighbour distance; ``None`` or a
    non-positive value returns the explicit floor.  Pure stateless replacement
    for the Binder method that read ``self._step_l_med`` and P constants.
    """
    if l_med is None or not math.isfinite(float(l_med)) or float(l_med) <= 0.0:
        return float(floor)
    return max(float(kappa) * float(l_med), float(floor))


def symmetric_knn_filter(candidates: List[Tuple],
                         k: int,
                         node_positions: Optional[Mapping[int, Sequence[float]]] = None
                         ) -> List[Tuple]:
    """Keep the symmetric UNION of both endpoints' k nearest candidates.

    Candidates are tuples whose first two entries are endpoint ids and whose
    third (optional) entry is a salience.  Neighbours are ranked by Euclidean
    distance when both endpoints have valid positions (dimension-agnostic),
    else by salience descending; node id is the final deterministic tie-break.
    An edge survives when EITHER endpoint names the other among its own k
    nearest, making the result independent of candidate order.  ``k <= 0``
    returns the input list object unchanged.

    Complexity: one pass over candidates plus a per-node ranking of its
    incident edges (O(E + sum_v deg(v) log deg(v))); no all-pairs candidate
    scan and no spatial-index requirement because the candidate graph is
    supplied.  For large coordinate clouds build positions via a spatial hash
    first if many non-candidate pairs must be excluded.
    """
    if k is None or int(k) <= 0 or len(candidates) <= 1:
        return candidates
    k = int(k)
    nbrs: Dict[int, Dict[int, Tuple]] = {}
    for c in candidates:
        a, b = int(c[0]), int(c[1])
        if a == b:
            continue
        sal = float(c[2]) if len(c) > 2 else 0.0
        dist: Optional[float] = None
        if node_positions is not None:
            pa, pb = node_positions.get(a), node_positions.get(b)
            if (pa is not None and pb is not None
                    and len(pa) >= 2 and len(pb) >= 2):
                dist = _dist(pa, pb)
        rank_a = (0, dist, -sal, b) if dist is not None else (1, -sal, b)
        rank_b = (0, dist, -sal, a) if dist is not None else (1, -sal, a)
        prev_a = nbrs.setdefault(a, {}).get(b)
        if prev_a is None or rank_a < prev_a:
            nbrs[a][b] = rank_a
        prev_b = nbrs.setdefault(b, {}).get(a)
        if prev_b is None or rank_b < prev_b:
            nbrs[b][a] = rank_b
    kept_pairs = set()
    for node, rels in nbrs.items():
        for other, _rk in sorted(rels.items(), key=lambda kv: kv[1])[:k]:
            kept_pairs.add((min(node, other), max(node, other)))
    return [c for c in candidates
            if (min(int(c[0]), int(c[1])), max(int(c[0]), int(c[1])))
            in kept_pairs]
