"""Pattern nodes and typed edges recorded by the image graph writer."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any

import parameters as P
from core.population import merge_populations
from core.registries import SELF_BINDER_TYPES, get_population_axes
from core.schema import EdgeParams, EdgeParamsMixture
from core.types import EdgeType, TypedSignature


class ConceptFamily(Enum):
    """Family labels used by Binder's subgraph classifier."""

    SPATIAL_OBJECT = auto()
    EVENT_CAUSAL = auto()
    TEMPORAL_CHAIN = auto()
    RECURSIVE_COMPOSITION = auto()
    CROSS_DOMAIN_PATTERN = auto()

@dataclass
class Edge:
    """Typed relation with a pending observation and a committed weight."""

    parent: int
    child: int
    weight: float
    edge_type: EdgeType
    inactive_time: int = 0
    pending_signal: float = 0.0
    observed_at: int = -1
    initialized: bool = False
    params: EdgeParams | EdgeParamsMixture | None = field(default=None, compare=False)

class ConceptGraph:
    """Store image pattern nodes, first-written geometry, and Binder edges."""

    def __init__(self) -> None:
        self._pattern_node_id_by_key: dict[tuple[str, bytes], int] = {}
        self._pattern_node_key_by_id: dict[int, tuple[str, bytes]] = {}
        self._pattern_node_signature: dict[int, TypedSignature] = {}
        self._pattern_node_population_count: dict[int, int] = {}
        self._pattern_node_anchor: dict[int, Any] = {}
        self._pattern_node_position: dict[int, tuple[float, float]] = {}

        self.edges: dict[tuple[int, int, EdgeType], Edge] = {}
        self._outgoing: dict[int, set[tuple[int, EdgeType]]] = defaultdict(set)
        self._incoming: dict[int, set[tuple[int, EdgeType]]] = defaultdict(set)
        # Canonical adjacency order is independent of weights and parameters.
        self._topo_version = 0
        self._out_cache: dict[int, tuple[int, list[Edge]]] = {}
        self._in_cache: dict[int, tuple[int, list[Edge]]] = {}

    def get_or_create_pattern_node(
        self,
        lens_type: str,
        signature_hash: bytes,
        signature: TypedSignature | None = None,
    ) -> int:
        key = (lens_type, signature_hash)
        nid = self._pattern_node_id_by_key.get(key)
        if nid is not None:
            if signature is not None:
                self._accumulate_pattern_population(nid, signature)
            return nid
        nid = len(self._pattern_node_id_by_key)
        self._pattern_node_id_by_key[key] = nid
        self._pattern_node_key_by_id[nid] = key
        if signature is not None:
            self._pattern_node_signature[nid] = signature
        return nid

    def _accumulate_pattern_population(self, nid: int, signature: TypedSignature) -> None:
        """Fold one writer's graded population into the node's posterior.

        The node's BINS are first-write-wins (the identity); the population
        is the running mean over the writers, so a pattern that many
        observations agree on reads differently from one a single writer
        asserted. Deterministic and order-independent in the limit: the mean
        of the same set of writers is the same vector whatever order they
        arrive in.
        """
        prev = self._pattern_node_signature.get(nid)
        if prev is None:
            self._pattern_node_signature[nid] = signature
            self._pattern_node_population_count[nid] = 1
            return
        pop = getattr(signature, "population", None)
        if not pop:
            return
        axes = get_population_axes(getattr(prev, "class_", "") or "")
        if axes is None:
            return
        n_prev = float(self._pattern_node_population_count.get(nid, 1))
        merged = merge_populations(getattr(prev, "population", ()) or (),
                                   n_prev, pop, 1.0, axes)
        if not merged:
            return
        self._pattern_node_signature[nid] = replace(
            prev, population=merged)
        self._pattern_node_population_count[nid] = int(n_prev) + 1

    def get_pattern_node_signature(self, nid: int) -> tuple[str, bytes] | None:
        return self._pattern_node_key_by_id.get(nid)

    def get_pattern_node_full_signature(self, nid: int) -> TypedSignature | None:
        return self._pattern_node_signature.get(nid)

    def note_pattern_node_anchor(self, nid: int, anchor: Any) -> None:
        """Record the anchor that first wrote this node."""
        self._pattern_node_anchor.setdefault(nid, anchor)

    def pattern_node_anchor_map(self) -> dict[int, Any]:
        return dict(self._pattern_node_anchor)

    def note_pattern_node_position(self, nid: int, position: Any) -> None:
        """Keep the first available image position for the node."""
        if nid not in self._pattern_node_position and position is not None and len(position) >= 2:
            self._pattern_node_position[nid] = (float(position[0]), float(position[1]))

    def pattern_node_position_map(self) -> dict[int, tuple[float, float]]:
        return dict(self._pattern_node_position)

    def pattern_node_position(self, nid: int) -> tuple[float, float] | None:
        return self._pattern_node_position.get(nid)

    def upsert_edge(
        self,
        src: int,
        dst: int,
        edge_type: EdgeType,
        signal: float,
        t: int,
        params: EdgeParams | EdgeParamsMixture | None = None,
    ) -> None:
        """Binder write path. Records the raw signal for this step; the
        weight EMA is applied by step_28_update_edges.

        Self-loop guard (§3.4): only SELF_BINDER_TYPES may have src == dst.
        """
        if src == dst and edge_type not in SELF_BINDER_TYPES:
            return
        key = (src, dst, edge_type)
        edge = self.edges.get(key)
        if edge is None:
            self.edges[key] = Edge(
                parent=src,
                child=dst,
                weight=0.0,
                edge_type=edge_type,
                pending_signal=signal,
                observed_at=t,
                initialized=False,
                params=params,
            )
            self._outgoing[src].add((dst, edge_type))
            self._incoming[dst].add((src, edge_type))
            self._topo_version += 1
        else:
            prev_t = edge.observed_at  # Capture previous observation step before update
            if edge.observed_at == t:
                edge.pending_signal = max(edge.pending_signal, signal)
            else:
                edge.pending_signal = signal
            edge.observed_at = t

            # [S3] Accumulate multimodal parameter distributions decaying strictly by time
            if params is not None:
                cur = edge.params
                if cur is None:
                    edge.params = params
                elif isinstance(cur, EdgeParamsMixture):
                    if isinstance(params, EdgeParamsMixture):
                        for p, m in zip(params.protos, params.mass):
                            cur.observe(p, t, weight=m * signal)
                    else:
                        cur.observe(params, t, weight=signal)
                elif isinstance(cur, EdgeParams):
                    mix = EdgeParamsMixture.from_point(cur, prev_t)
                    if isinstance(params, EdgeParamsMixture):
                        for p, m in zip(params.protos, params.mass):
                            mix.observe(p, t, weight=m * signal)
                    else:
                        mix.observe(params, t, weight=signal)
                    edge.params = mix

    def get_outgoing_edges(
        self, src: int, edge_type: EdgeType | None = None
    ) -> list[Edge]:
        cached = self._out_cache.get(src)
        if cached is None or cached[0] != self._topo_version:
            out = []
            for dst, et in self._outgoing.get(src, set()):
                e = self.edges.get((src, dst, et))
                if e is not None:
                    out.append(e)
            # [DETERMINISM §9] canonical order (see _topo_version note):
            # EdgeType hashes by Enum _name_ (a str), so raw set iteration
            # is PYTHONHASHSEED-randomized; every consumer must see ONE
            # order. Cached; rebuilt only on topology change.
            out.sort(key=lambda e: (e.child, e.edge_type.value))
            self._out_cache[src] = (self._topo_version, out)
        else:
            out = cached[1]
        if edge_type is None:
            return list(out)
        return [e for e in out if e.edge_type == edge_type]

    def get_incoming_edges(
        self, dst: int, edge_type: EdgeType | None = None
    ) -> list[Edge]:
        cached = self._in_cache.get(dst)
        if cached is None or cached[0] != self._topo_version:
            out = []
            for src, et in self._incoming.get(dst, set()):
                e = self.edges.get((src, dst, et))
                if e is not None:
                    out.append(e)
            # [DETERMINISM §9] canonical order; cached (see _topo_version).
            out.sort(key=lambda e: (e.parent, e.edge_type.value))
            self._in_cache[dst] = (self._topo_version, out)
        else:
            out = cached[1]
        if edge_type is None:
            return list(out)
        return [e for e in out if e.edge_type == edge_type]

    def _remove_edge(self, key: tuple[int, int, EdgeType]) -> None:
        e = self.edges.pop(key, None)
        if e is None:
            return
        self._topo_version += 1
        s = self._outgoing.get(e.parent)
        if s is not None:
            s.discard((e.child, e.edge_type))
            if not s:
                self._outgoing.pop(e.parent, None)
        s = self._incoming.get(e.child)
        if s is not None:
            s.discard((e.parent, e.edge_type))
            if not s:
                self._incoming.pop(e.child, None)

    def step_28_update_edges(self, t: int) -> None:
        """Commit Binder observations for t and age unobserved edges."""
        beta_edge = P.BETA_W
        to_remove = []
        for key, edge in self.edges.items():
            observed = edge.observed_at == t
            edge.inactive_time = 0 if observed else edge.inactive_time + 1
            signal = edge.pending_signal if observed else 0.0
            if signal < 0.0:
                signal = 0.0
            elif signal > 1.0:
                signal = 1.0
            if not edge.initialized:
                edge.weight = signal
                edge.initialized = True
            else:
                edge.weight = beta_edge * edge.weight + (1.0 - beta_edge) * signal
            if edge.inactive_time >= P.TAU_EDGE_INACTIVE:
                to_remove.append(key)

        for key in to_remove:
            self._remove_edge(key)
