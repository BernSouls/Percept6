"""Observation geometry, V1 suppression, and bound graph readout."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

import contracts._text as P
from contracts.graph_types import Subgraph, anchor_positions_for, edge_params_for
from contracts.hashing import _detection_sort_key, hash_64
from contracts.place_key import sig_hash_of
from contracts.spatial import _pos_dist
from contracts.types import Detection, EdgeType, TypedSignature, serialize_detection


# =============================================================================
# [PHASE B] B.4 SURROUND SUPPRESSION
# =============================================================================




def _anchor_pos(
    anchor: Any,
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
) -> Optional[Tuple[float, ...]]:
    if not anchor_positions:
        return None
    return anchor_positions.get(anchor)




def surround_suppress(
    dets: FrozenSet[Detection],
    anchor_positions: Dict[Any, Tuple[float, ...]],
    extraction_scale: float,
) -> FrozenSet[Detection]:
    """B.4 non-max suppression of near-duplicate V1 detections.

    Within one lens type, a detection is dropped when a strictly higher
    scoring detection sits within KAPPA_SURROUND_SUPPRESS * extraction_scale
    and is at least as similar (THETA_SURROUND_SUPPRESS).

    [PHASE B] Step 4. The neighbourhood radius is a multiple of the
    extraction quantum, NOT an absolute length: the draft's absolute 1.5
    was in grid-cell units while anchor_positions is in pixels/meters, so
    on the Phase-A grid (min anchor separation 32px) it suppressed nothing
    at all. A non-positive extraction_scale means the observation exposes
    no region radii, so there is no metric neighbourhood to work in and
    the set passes through untouched.
    """
    if not anchor_positions:
        return dets
    # [A7/FF-22a] NaN scale must not reach int(floor(pos/NaN)).
    try:
        _es = float(extraction_scale)
    except (TypeError, ValueError):
        return dets
    if not (math.isfinite(_es) and _es > 0.0):
        return dets
    extraction_scale = _es
    sample_pos = next(iter(anchor_positions.values()), None)
    if sample_pos is None or len(sample_pos) < 1:
        return dets
    # [B1] suppression is planar: fix the grid at 2 dims.  The old
    # dims-from-first-entry (up to 3) aborted the WHOLE suppression
    # whenever the map mixed 2D and 3D positions (any(len < dims));
    # _pos_dist already handles mixed lengths via min(len, 3).
    dims = min(2, len(sample_pos))
    # [A7/FF-22a] ONE short/malformed anchor no longer aborts
    # suppression for the whole frame: such detections are kept
    # unsuppressed individually (per-det check below).
    radius = P.KAPPA_SURROUND_SUPPRESS * extraction_scale
    by_k: Dict[str, List[Detection]] = defaultdict(list)
    for d in sorted(dets, key=_detection_sort_key):
        by_k[d.k].append(d)
    kept: Set[Detection] = set()
    for k, group in sorted(by_k.items()):
        group_sorted = sorted(
            group, key=lambda d: (-d.z, hash_64(serialize_detection(d)))
        )
        grid: Dict[
            Tuple[int, ...],
            List[Tuple[TypedSignature, Tuple[float, ...]]],
        ] = defaultdict(list)
        cell_size = radius
        for d in group_sorted:
            # [B1] a detection's own recorded place wins over the
            # anchor map: fragments sharing one parent anchor would
            # otherwise all resolve to the anchor's single position
            # (mutual distance 0) and suppress each other.
            _pp = getattr(d, "_place_pos", None)
            if _pp is not None and len(_pp) >= 2:
                pos = tuple(float(v) for v in _pp)
            else:
                pos = _anchor_pos(d.alpha, anchor_positions)
            # [A7] skip THIS det on short/non-finite positions
            # instead of aborting the frame's suppression.
            try:
                _pos_ok = (pos is not None and len(pos) >= dims
                           and all(math.isfinite(float(pos[i]))
                                   for i in range(dims)))
            except (TypeError, ValueError, IndexError):
                _pos_ok = False
            if not _pos_ok:
                kept.add(d)
                continue
            cell = tuple(
                int(math.floor(pos[i] / cell_size)) for i in range(dims)
            )
            suppressed = False
            for off in itertools.product((-1, 0, 1), repeat=dims):
                nc = tuple(cell[i] + off[i] for i in range(dims))
                for (other_sig, other_pos) in grid.get(nc, ()):
                    if _pos_dist(pos, other_pos) < radius:
                        if (
                            d.sigma.similarity(other_sig)
                            >= P.THETA_SURROUND_SUPPRESS
                        ):
                            suppressed = True
                            break
                if suppressed:
                    break
            if not suppressed:
                kept.add(d)
                grid[cell].append((d.sigma, pos))
    return frozenset(kept)


def derive_anchor_positions(observation):
    """Image anchor coordinates, including subpixel Gabor positions."""
    anchor_positions = observation.get_positions()
    # [MISSION 6] THE WRITER FIX.
    #
    # Everything above is the observation's own map: region index ->
    # region CENTROID.  That map is what the binder reads, so every
    # tiling lens bound its node to a centroid no matter what its cell
    # had measured.  Under the dark flag the Gabor place of each region
    # replaces the centroid it was standing in for; regions the front end
    # can place keep their entry exactly, so flag-off is bit-identical.
    if bool(getattr(P, "FE_SUBPIXEL_GABOR_ANCHOR", False)):
        try:
            from fixed_features.base import gabor_place_positions
            anchor_positions.update(
                gabor_place_positions(observation, anchor_positions))
        except Exception:
            pass
    return anchor_positions

def derive_extraction_scale(observation) -> float:
    """Extraction quantum (median region radius), 0.0 if unavailable."""
    extraction_scale = 0.0
    _es_getter = getattr(observation, "get_extraction_scale", None)
    if callable(_es_getter):
        try:
            extraction_scale = float(_es_getter() or 0.0)
        except (TypeError, ValueError):
            extraction_scale = 0.0
    return extraction_scale

def make_signature_provider(
    concept_graph: Any,
) -> Callable[[int], Optional[Tuple[str, Any]]]:
    """Return a callable `(nid) -> Optional[(lens_type, TypedSignature)]`.

    Reads from the D1 pattern-node signature store. Returns None for
    unknown or signature-less nodes.

    The returned tuple's second element is the raw TypedSignature object
    from the graph's store — it is not copied. Callers must not mutate it;
    TypedSignature is a frozen dataclass, so mutability is already
    prevented by construction.
    """

    def _provider(nid: int) -> Optional[Tuple[str, Any]]:
        key = concept_graph.get_pattern_node_signature(nid)
        if key is None:
            return None
        sig = concept_graph.get_pattern_node_full_signature(nid)
        if sig is None:
            return None
        return (key[0], sig)

    return _provider


def observed_subgraph(cg: Any, detections: Set[Detection]) -> Subgraph:
    """Read the induced graph of the detections bound on this presentation."""
    nodes: Set[int] = set()
    lookup = getattr(cg, "get_pattern_node_id", None)
    for d in detections:
        if callable(lookup):
            nid = lookup(d.k, sig_hash_of(d))
        else:
            # Consolidated fallback: ConceptGraph's key→id index.
            # Flagged for concept_graph.py to expose the public
            # accessor (module-boundary rule §1.10.3).
            nid = cg._pattern_node_id_by_key.get(  # noqa: SLF001
                (d.k, sig_hash_of(d))
            )
        if nid is not None:
            nodes.add(nid)

    edges: Set[Tuple[int, int, EdgeType]] = set()
    for nid in nodes:
        for edge in cg.get_outgoing_edges(nid):
            if edge.child in nodes:
                edges.add((edge.parent, edge.child, edge.edge_type))
        for edge in cg.get_incoming_edges(nid):
            if edge.parent in nodes:
                edges.add((edge.parent, edge.child, edge.edge_type))

    return Subgraph(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        # Preserve current writer signal for downstream family selection,
        # including newly observed edges whose EMA has not yet committed.
        weights={e: max(float(cg.edges[e].weight),
                        float(cg.edges[e].pending_signal))
                 for e in edges if e in cg.edges},
        # [Pass 24] Populate edge_params from the concept graph's edge
        # store. Without this, _mcs_accumulate's graded edge matching
        # never fires: qp/cp are both None and param_sim falls through
        # to the ungraded default for every edge, so the graded path is
        # silently inert rather than raising.
        edge_params=edge_params_for(cg, edges),
        anchor_of_node=anchor_positions_for(
            nodes, cg.pattern_node_position
        ),
    )
