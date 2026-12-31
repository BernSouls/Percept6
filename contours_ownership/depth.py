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
