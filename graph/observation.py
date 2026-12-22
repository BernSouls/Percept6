"""Observation geometry, V1 suppression, and bound graph readout."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

import parameters as P
from core.graph_types import Subgraph, anchor_positions_for, edge_params_for
from core.hashing import _detection_sort_key, hash_64
from core.place_key import sig_hash_of
from core.spatial import _pos_dist
from core.types import Detection, EdgeType, TypedSignature, serialize_detection


# =============================================================================
# [PHASE B] B.4 SURROUND SUPPRESSION
# =============================================================================


def observation_modality(observation: Any) -> str:
    """'image' or 'symbolic' for this observation.

    Reuses the codebase's existing capability discriminator rather than
    inventing a second one: the Boundary lens (lenses.py) already splits
    behaviour on "does this observation expose per-entity shape channels"
    (Observation2D/Observation3D carry `get_circularity`; SymbolicObservation
    does not). B.1 scopes the whole higher tier to image modality, so that
    same probe is the correct gate here.
    """
    return "image" if hasattr(observation, "get_circularity") else "symbolic"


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
    observation_modality_: str,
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
    if not anchor_positions or observation_modality_ == "symbolic":
        return dets
    if extraction_scale <= 0.0:
        return dets
    sample_pos = next(iter(anchor_positions.values()), None)
    if sample_pos is None:
        return dets
    dims = min(3, len(sample_pos))
    if any(len(p) < dims for p in anchor_positions.values()):
        return dets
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
            pos = _anchor_pos(d.alpha, anchor_positions)
            if pos is None:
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
    """Anchor positions from the observation, both modality shapes.

    Extracted verbatim from `step` (same statements, same order) so the
    region path is byte-identical and the raw-image route can obtain
    the map before Step 2.
    """
    anchor_positions: Dict[Any, Tuple[float, ...]] = {}
    positions_attr = getattr(observation, "positions", None)
    if positions_attr is None:
        getter = getattr(observation, "get_positions", None)
        if callable(getter):
            positions_attr = getter()
    if positions_attr is not None:
        if isinstance(positions_attr, dict):
            items = positions_attr.items()
        else:
            items = enumerate(positions_attr)
        for idx, pos in items:
            if pos is None:
                continue
            if not isinstance(pos, (list, tuple)):
                continue
            if len(pos) < 2:
                continue
            try:
                x = float(pos[0])
                y = float(pos[1])
            except (TypeError, ValueError):
                continue
            if x == -1.0 and y == -1.0:
                continue
            if len(pos) >= 3:
                try:
                    z = float(pos[2])
                except (TypeError, ValueError):
                    z = 0.0
                if not math.isfinite(z):
                    z = 0.0
            else:
                z = 0.0
            anchor_positions[idx] = (x, y, z)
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
            from lenses.base import gabor_place_positions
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
