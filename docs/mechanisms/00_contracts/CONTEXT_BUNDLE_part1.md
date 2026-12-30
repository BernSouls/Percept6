# CONTEXT BUNDLE — 00_contracts

HEAD: ca50db38bb71625d0b56fe1f55100712fccac38f  (commit date 2026-12-30)

## Owned files (primary ownership)

- `concept_graph.py` (269 lines)
- `core/__init__.py` (0 lines)
- `core/digests.py` (27 lines)
- `core/graded_features.py` (90 lines)
- `core/graph_types.py` (168 lines)
- `core/hashing.py` (181 lines)
- `core/junction_families.py` (2 lines)
- `core/keypoint_classes.py` (262 lines)
- `core/place_key.py` (127 lines)
- `core/population.py` (508 lines)
- `core/population_distance.py` (503 lines)
- `core/quantize.py` (138 lines)
- `core/registries.py` (2174 lines)
- `core/schema.py` (2357 lines)
- `core/slots.py` (371 lines)
- `core/spatial.py` (107 lines)
- `core/types.py` (921 lines)
- `matching/m70/contracts.py` (856 lines)
- `matching/m70/digests.py` (50 lines)
- `matching/m70/geometry_ops.py` (44 lines)
- `matching/m70/graph_keys.py` (174 lines)
- `parameters/_text.py` (800 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:concept_graph.py`
- block 3: `owned:core/__init__.py`
- block 4: `owned:core/digests.py`
- block 5: `owned:core/graded_features.py`
- block 6: `owned:core/graph_types.py`
- block 7: `owned:core/hashing.py`
- block 8: `owned:core/junction_families.py`
- block 9: `owned:core/keypoint_classes.py`
- block 10: `owned:core/place_key.py`
- block 11: `owned:core/population.py`
- block 12: `owned:core/population_distance.py`
- block 13: `owned:core/quantize.py`
- block 14: `owned:core/registries.py`
- block 15: `owned:core/schema.py`
- block 16: `owned:core/slots.py`
- block 17: `owned:core/spatial.py`
- block 18: `owned:core/types.py`
- block 19: `owned:matching/m70/contracts.py`
- block 20: `owned:matching/m70/digests.py`
- block 21: `owned:matching/m70/geometry_ops.py`
- block 22: `owned:matching/m70/graph_keys.py`
- block 23: `owned:parameters/_text.py`
- block 24: `ext:graph/cache.py:ROOT`
- block 25: `ext:graph/cache.py:frontend_source_digest`
- block 26: `ext:graph/recipe.py:ensure_recipe`
- block 27: `ext:matching/m70/__init__.py:CHANNELS`
- block 28: `caller:p6ext/runner.py:1`
- block 29: `caller:p6ext/runner.py:22`
- block 30: `caller:p6ext/runner.py:82`
- block 31: `caller:scripts/inspect_channels.py:32`
- block 32: `caller:scripts/inspect_channels.py:147`
- block 33: `caller:scripts/inspect_channels.py:705`
- block 34: `caller:scripts/make_xray_z8b.py:293`
- block 35: `caller:scripts/make_xray_z8b.py:337`
- block 36: `caller:graph/build.py:14`
- block 37: `caller:graph/build.py:102`
- block 38: `caller:graph/build.py:141`
- block 39: `caller:graph/cache.py:1`
- block 40: `caller:graph/cache.py:29`
- block 41: `caller:graph/higher.py:1`
- block 42: `caller:graph/higher.py:35`
- block 43: `caller:graph/observation.py:1`
- block 44: `caller:graph/observation.py:25`
- block 45: `caller:graph/observation.py:54`
- block 46: `caller:lenses/base.py:1`
- block 47: `caller:lenses/base.py:25`
- block 48: `caller:lenses/base.py:81`
- block 49: `caller:lenses/chain_lens.py:33`
- block 50: `caller:lenses/chain_lens.py:180`
- block 51: `caller:lenses/chain_lens.py:260`
- block 52: `caller:lenses/corner_lens.py:18`
- block 53: `caller:lenses/corner_lens.py:103`
- block 54: `caller:lenses/corner_lens.py:197`
- block 55: `caller:lenses/derived_base.py:1`
- block 56: `caller:lenses/derived_base.py:46`
- block 57: `caller:lenses/derived_base.py:87`
- block 58: `caller:lenses/derived_common.py:1`
- block 59: `caller:lenses/derived_common.py:61`
- block 60: `caller:lenses/derived_common.py:263`
- block 61: `caller:lenses/keypoints.py:622`
- block 62: `caller:lenses/keypoints.py:678`
- block 63: `caller:lenses/peak_lens.py:1`
- block 64: `caller:lenses/peak_lens.py:66`
- block 65: `caller:lenses/v2.py:3`
- block 66: `caller:lenses/v2.py:32`
- block 67: `caller:lenses/v2.py:270`
- block 68: `caller:lenses/v4.py:4`
- block 69: `caller:lenses/v4.py:34`
- block 70: `caller:lenses/v4.py:68`
- block 71: `caller:matching/m70/bundle3d.py:8`
- block 72: `caller:matching/m70/bundle3d.py:131`
- block 73: `caller:matching/m70/continuity.py:1`
- block 74: `caller:matching/m70/continuity.py:20`
- block 75: `caller:matching/m70/continuity.py:140`
- block 76: `caller:matching/m70/correspondence.py:1`
- block 77: `caller:matching/m70/correspondence.py:19`
- block 78: `caller:matching/m70/correspondence.py:65`
- block 79: `caller:matching/m70/correspondence_assign.py:11`
- block 80: `caller:matching/m70/correspondence_assign.py:47`
- block 81: `caller:matching/m70/correspondence_proposals.py:11`
- block 82: `caller:matching/m70/correspondence_proposals.py:87`
- block 83: `caller:matching/m70/correspondence_proposals.py:120`
- block 84: `caller:matching/m70/correspondence_refine.py:10`
- block 85: `caller:matching/m70/correspondence_refine.py:158`
- block 86: `caller:matching/m70/correspondence_refine.py:191`
- block 87: `caller:matching/m70/correspondence_score.py:10`
- block 88: `caller:matching/m70/correspondence_score.py:55`
- block 89: `caller:matching/m70/correspondence_score.py:113`
- block 90: `caller:matching/m70/dorsal.py:9`
- block 91: `caller:matching/m70/dorsal.py:41`
- block 92: `caller:matching/m70/dorsal.py:81`
- block 93: `caller:matching/m70/placemap.py:1`
- block 94: `caller:matching/m70/placemap.py:16`
- block 95: `caller:matching/m70/placemap.py:52`
- block 96: `caller:matching/m70/placemap_frame.py:3`
- block 97: `caller:matching/m70/placemap_frame.py:132`
- block 98: `__PINS__`

### `concept_graph.py:1-269`

```python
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

```

### `core/__init__.py:1-0`

```python

```

### `core/digests.py:1-27`

```python
"""Content identities for runtime settings and local source files."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


def source_digest(root: Path, names: Iterable[str]) -> str:
    """Hash relative paths and normalized file contents in a stable order."""
    h = hashlib.sha256()
    for name in sorted(names):
        path = root / name
        data = path.read_bytes() if path.is_file() else b"<missing>"
        h.update(name.encode() + b"\0")
        h.update(hashlib.sha256(data.replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def settings_digest() -> str:
    """Hash the current values of the declared live production parameters."""
    import parameters as P
    from parameters import _text

    names = sorted(name for name in vars(_text) if name.isupper() and not name.startswith("_"))
    values = tuple((name, getattr(P, name)) for name in names)
    return hashlib.sha256(repr(values).encode()).hexdigest()

```

### `core/graded_features.py:1-90`

```python
"""Lossless named attribute features on a physical FRAME signature.

A feature retains the WHOLE quantized tuple and population of its source.  It
is not a bin echo, not a new anonymous axis, and not a change to frame identity.
The source class's existing unit/circular/identity registrations govern its
comparison.  Attachment names are canonical typed strings, never repr/id.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import math
import struct
from core.types import TypedSignature


def serialize_feature_payload(features) -> bytes:
    """Typed, lossless binary64 encoding used only for feature-aware IDs."""
    def pack(value):
        if value is None:
            return b'n'
        if isinstance(value, bool):
            return b'b' + bytes((value,))
        if isinstance(value, int):
            data = str(value).encode('ascii')
            return b'i' + struct.pack('<Q', len(data)) + data
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError('non-finite feature float')
            return b'f' + struct.pack('<d', value)
        if isinstance(value, (str, bytes)):
            data = value.encode('utf-8') if isinstance(value, str) else value
            return (b's' if isinstance(value, str) else b'y') + struct.pack('<Q', len(data)) + data
        if isinstance(value, (tuple, list)):
            return b't' + struct.pack('<Q', len(value)) + b''.join(pack(v) for v in value)
        raise TypeError(f'unsupported feature payload type: {type(value).__name__}')
    return pack(tuple(feature.key() for feature in features))


@dataclass(frozen=True)
class NamedFeature:
    name: str
    source_lens: str
    signature: TypedSignature
    attachment: Tuple[Tuple[str, object], ...] = ()
    def key(self):
        return (self.name, self.source_lens, self.signature.kind,
                self.signature.class_, self.signature.relation,
                tuple(self.signature.quantized),
                tuple(tuple(v) for v in self.signature.population), self.attachment)

def with_features(sig: TypedSignature, features) -> TypedSignature:
    from dataclasses import replace
    old = getattr(sig, "_named_features", ())
    # TypedSignature equality intentionally ignores population, so using a
    # set of NamedFeatures would discard distinct graded measurements.
    by_key = {f.key(): f for f in (*old, *tuple(features))}
    allf = [by_key[k] for k in sorted(by_key)]
    out = replace(sig)
    object.__setattr__(out, "_named_features", tuple(allf))
    return out

def feature_similarity(a: TypedSignature, b: TypedSignature, base: float) -> float:
    if not a.compatible(b):
        return float(base)
    from collections import defaultdict
    fa, fb = defaultdict(list), defaultdict(list)
    for f in getattr(a, "_named_features", ()):
        fa[(f.name, f.source_lens)].append(f)
    for f in getattr(b, "_named_features", ()):
        fb[(f.name, f.source_lens)].append(f)
    if not fa and not fb:
        return base
    vals = []
    for name in sorted(set(fa) | set(fb)):
        left, right = fa.get(name, []), fb.get(name, [])
        if not left or not right:
            vals.append(0.0)
        elif len(left) == len(right) == 1:
            vals.append(left[0].signature.similarity(right[0].signature))
        else:
            # Repeated measurements of one named feature retain their full
            # populations and receive an exact, symmetric assignment. An
            # unmatched feature contributes zero, rather than disappearing.
            from scipy.optimize import linear_sum_assignment
            matrix = [[x.signature.similarity(y.signature) for y in right]
                      for x in left]
            rows, cols = linear_sum_assignment(matrix, maximize=True)
            vals.append(sum(matrix[i][j] for i, j in zip(rows, cols))
                        / max(len(left), len(right)))
    return 0.5 * float(base) + 0.5 * sum(vals) / len(vals)

```

### `core/graph_types.py:1-168`

```python
"""core/graph_types.py -- the subgraph type shared by matching,
memory and orchestration (Subgraph, edge_params_for,
anchor_positions_for).

MOVE ONLY from prediction.py. Because `core/` sits beneath every
layer, matching and memory no longer need `prediction` to name a
graph, which deletes several cycle edges at once.
"""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple, FrozenSet
from core.schema import EdgeParams  # noqa: F401
from core.types import EdgeType  # noqa: F401

@dataclass
class Subgraph:
    """Minimal structural representation for prediction scoping and
    containment. Kept in this module so prediction does not depend on
    mapper/consolidator structures before they exist."""

    nodes: FrozenSet[int] = field(default_factory=frozenset)
    edges: FrozenSet[Tuple[int, int, EdgeType]] = field(default_factory=frozenset)

    # [C1] Optional per-edge structural arrangement parameters.
    # Excluded from __eq__ so Subgraph equality still compares only
    # structural content.
    edge_params: Dict[Tuple[int, int, EdgeType], EdgeParams] = field(
        default_factory=dict, compare=False
    )

    # [v32 CONTENT TIER] Optional edge weights for content-tier pooling:
    # records how many instance edges collapsed into each content edge.
    # Excluded from __eq__ so Subgraph equality still compares only
    # structural content. NOTE: Subgraph is a non-frozen @dataclass, so
    # __hash__ is already None and Subgraph is unhashable; this field
    # changes nothing about that. Do not make Subgraph frozen to "fix"
    # the field — that would change behavior for no consumer's benefit.
    weights: Dict[Tuple[int, int, EdgeType], float] = field(
        default_factory=dict, compare=False
    )
    # [v32.2 GRADED] Per-node weight / mass. Semantic shift mid-pipeline:
    #   - At materialization: intersection consistency prior ∈ [0, 1].
    #   - After _content_discriminative_filter: final mass.
    # Fallback contract for readers:
    #   - Empty dict → treat every element as mass 1.0.
    #   - Non-empty dict, missing key → treat the element as mass 0.0.
    node_weights: Dict[int, float] = field(
        default_factory=dict, compare=False
    )

    # [V9 Track 2 — B.26 / B.11] Occupancy metadata: which 2D anchor each
    # pattern node was built from, and the scene's T-junctions.
    #
    # compare=False is REQUIRED on both. Without it, Subgraph equality
    # starts comparing occupancy, which silently invalidates every cached
    # structural comparison downstream (mcs_score's memo, the
    # consolidation buffer, map_all's _match_cache). The existing
    # `weights` / `node_weights` fields set the precedent.
    #
    # Empty means "unknown", not "no anchors": consumers must treat an
    # absent entry as missing data (the same fallback contract the
    # node_weights docstring states) rather than as position (0, 0).
    # Populated by B.26's registry; until then both stay at the default.
    anchor_of_node: Dict[int, Tuple[float, float]] = field(
        default_factory=dict, compare=False
    )
    t_junctions: FrozenSet = field(default=frozenset(), compare=False)

    # Per-window graded signature overlay, excluded from graph identity. This
    # never mutates the graph registry's coarse pattern-node signature.
    signature_overrides: Dict[int, Any] = field(default_factory=dict, compare=False)
    perceptual_prepared: bool = field(default=False, compare=False)

    def is_empty(self) -> bool:
        return not self.nodes and not self.edges

def edge_params_for(cg, edges) -> Dict[Tuple[int, int, Any], Any]:
    """[Pass 24] Look up EdgeParams for `edges` in a ConceptGraph edge store.

    Every Subgraph construction site must call this. `Subgraph.edge_params`
    defaults to an empty dict, and `_mcs_accumulate` falls back to an
    ungraded `param_sim` whenever BOTH query and core params are missing --
    so an unpopulated Subgraph silently disables graded edge matching for
    the whole classification path rather than raising.

    DETERMINISM: `edges` is a frozenset whose members embed EdgeType enum
    members, whose default hash is identity-based and therefore varies with
    memory addresses between runs. Keys are therefore visited in a canonical
    sorted order (by int endpoints then et.value), so that an undirected edge
    present under both orientations always resolves the same way.
    """
    store = getattr(cg, "edges", None)
    if not store:
        return {}
    ordered = sorted(
        edges,
        key=lambda e: (min(e[0], e[1]), max(e[0], e[1]),
                       getattr(e[2], "value", 0)),
    )
    out: Dict[Tuple[int, int, Any], Any] = {}
    for src, dst, et in ordered:
        key = _canonical_edge_key(src, dst, et)
        edge_obj = store.get(key) or store.get((src, dst, et))
        if edge_obj is None:
            continue
        params = getattr(edge_obj, "params", None)
        if params is not None:
            out.setdefault(key, params)
    return out

def anchor_positions_for(
    nodes,
    *sources,
) -> Dict[int, Tuple[float, float]]:
    """[V9 Track 2 - B.26] node -> (x, y), from the first source that knows
    the node.

    Sources are either mappings (a parent Subgraph's `anchor_of_node`) or
    single-node lookups (`ConceptGraph.pattern_node_position`). The lookup
    form exists so the consolidation hot paths do not materialize a full
    copy of the registry per candidate subgraph: `_minimize_core` rebuilds
    a Subgraph for every node and edge it tries to remove.

    Only nodes with known geometry appear in the result. A Subgraph over
    nodes minted outside the Binder carries occupancy for the resolvable
    subset and nothing else -- never a placeholder, and never (0, 0), which
    would be indistinguishable from a real anchor at the origin.
    """
    out: Dict[int, Tuple[float, float]] = {}
    for nid in nodes:
        for src in sources:
            if not src:
                continue
            getter = getattr(src, "get", None)
            p = getter(nid) if getter is not None else src(nid)
            if p is not None:
                out[nid] = p
                break
    return out



def _canonical_edge_key(src: int, dst: int, et) -> Tuple[int, int, Any]:
    """[Pass 24] Canonical (src, dst, type) key for a concept-graph edge.

    Undirected channels are stored under (min, max) by ConceptGraph.upsert_edge,
    so a reader must canonicalize the same way or the lookup silently misses.
    Directed channels keep (src, dst) order.

    [Q3 bug fix] This function used to fall off the end for every DIRECTED
    edge type, returning None. `edge_params_for` then did
    ``out.setdefault(None, params)`` for each directed edge, so the whole
    directed population's EdgeParams collapsed onto one None key (first
    writer wins) and every later reader's ``edge_params.get((u, v, et))``
    missed. The symptom was found on the Q3 two-panel composites: a
    sign=-1 EDGE_BORDER_OWNERSHIP mixture under the None key while the 11
    positive border-ownership edges of the same subgraph read back as
    ``params=None``. Every other canonicalizer in the tree (memory/cores.py,
    memory/content.py, consolidator.py, mapper.py) returns the edge unchanged
    for the directed case; this one now does the same.
    """
    from core.types import UNDIRECTED_EDGE_TYPES

    if et in UNDIRECTED_EDGE_TYPES:
        return (min(src, dst), max(src, dst), et)
    return (src, dst, et)

```

### `core/hashing.py:1-181`

```python
"""core/hashing.py -- pure serialization, hashing and numeric utilities.

MOVE ONLY. Function bodies extracted VERBATIM from primitives.py by _reorg_move1_core.py, so the hashing contract is
unchanged. primitives.py re-exports from here. Zero project imports by
contract.
"""
from __future__ import annotations

import hashlib
import math
import struct
from typing import Any, Dict, List

_SERIALIZE_INT_CACHE = {}
_SERIALIZE_INT_CACHE_MAX = 1_000_000


def serialize_int(x: int) -> bytes:
    x = int(x)
    cached = _SERIALIZE_INT_CACHE.get(x)
    if cached is not None:
        return cached
    if -(2**63) <= x < 2**63:
        data = struct.pack("<q", x)
    elif 0 <= x < 2**64:
        data = struct.pack("<Q", x)
    else:
        raise ValueError(f"Integer out of range for 64-bit serialization: {x}")
    if len(_SERIALIZE_INT_CACHE) >= _SERIALIZE_INT_CACHE_MAX:
        _SERIALIZE_INT_CACHE.clear()
    _SERIALIZE_INT_CACHE[x] = data
    return data

def serialize_float(x: float) -> bytes:
    """Fixed-point float serialization at 1e-6 resolution.

    Non-finite floats are rejected. The system's values are bounded, but
    a defensive guard catches upstream NaN/inf at the boundary rather than
    letting it propagate into a confusing failure inside math.floor.

    Note: serialize_float(0.0) and serialize_int(0) produce identical bytes.
    Callers know which type they are passing; the collision is theoretical.
    A future revision that requires type-tagged serialization would need
    to add a tag to both functions consistently.
    """
    if math.isnan(x) or math.isinf(x):
        raise ValueError(f"Cannot serialize non-finite float: {x}")
    if x >= 0:
        scaled = math.floor(x * 1_000_000 + 0.5)
    else:
        scaled = math.ceil(x * 1_000_000 - 0.5)
    return serialize_int(int(scaled))

def serialize_bytes(b: bytes) -> bytes:
    """Length-prefixed byte-string serialization.

    Note: serialize_bytes(b"") and serialize_int(0) produce identical bytes
    (both are 8 zero bytes). Callers know which type they are passing; the
    collision is theoretical. A future revision that requires type-tagged
    serialization would need to add a tag to both functions consistently.
    """
    return serialize_int(len(b)) + b

def serialize_tuple(elems: List[bytes]) -> bytes:
    """Length-prefixed tuple serialization.

    Output = serialize_int(len(elems)) + b"".join(elems). Unambiguous:
    no two distinct lists of bytes can produce the same output. This
    replaces the v30 scheme (empty -> b'\\x00', otherwise join), which had
    a theoretical collision between the empty tuple and a singleton tuple
    containing b'\\x00'.

    Every tuple-derived hash in v31 uses this encoding. Do not change it
    after v31 hashing is in production.
    """
    return serialize_int(len(elems)) + b"".join(elems)

def serialize_set(elems: List[bytes]) -> bytes:
    """Length-prefixed, order-independent set serialization.

    Elements are sorted lexicographically before joining, so set iteration
    order does not affect the output. Length-prefixed for the same
    ambiguity-elimination reason as serialize_tuple.
    """
    return serialize_int(len(elems)) + b"".join(sorted(elems))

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

def hash_64(data: bytes) -> int:
    """Canonical 64-bit unsigned little-endian SHA-256 slice.

    Return range is [0, 2^64 - 1]. Note that Python's `hash()` builtin
    operates on signed Py_hash_t (= signed 64-bit on all mainstream
    platforms), so any cached value intended to be returned from
    `__hash__` must be masked via `hash_64_signed` to fit [0, 2^63 - 1].

    Used for: OPAQUE TypedSignature hash_value (§4.13), tie-breaker
    hashes in the current architecture, and all legacy v30 callers.
    """
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little", signed=False)

def hash_64_signed(data: bytes) -> int:
    """64-bit hash masked to fit in Py_ssize_t (positive signed 64-bit).

    Use this for any value that will be returned from `__hash__`. Using
    the raw `hash_64` for that purpose causes silent truncation by
    CPython's `PyLong_AsSsize_t`, breaking the contract
    `hash(obj) == obj._hash_cache`.
    """
    return hash_64(data) & 0x7FFFFFFFFFFFFFFF

def hash_128(data: bytes) -> bytes:
    """Canonical 128-bit byte hash: first 16 bytes of SHA-256.

    Returns a fixed-length byte value suitable for dictionary keys,
    comparison, and serialization. Unlike hash_64 (which returns an
    int), hash_128 is a byte value so it composes cleanly with the
    spec's canonical-hash-as-bytes convention (§4.12, §4.13, §4.14).

    Used exclusively for:
      - Canonical subgraph hashing (WL refinement output, §4.12)
      - Detection-set hashing (cross_section_key, §4.14)
      - CANONICAL signature node-identity hashing (§4.13)

    NOT used to construct TypedSignature.hash_value. That value is
    always produced by hash_64 (§4.13 "Hash function terminology").

    Collision bound at 2^-128: with L entries, P_any_random_collision
    <= L^2 * 2^-128. For L = 10^6, P ~ 10^-26. Collisions are treated
    as terminal errors, not engineered around (§4.12).
    """
    return hashlib.sha256(data).digest()[:16]

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def heaviside(x: float) -> int:
    return 1 if x >= 0 else 0


# --- moved from binder.py (Move 3c): pure helpers that the derived
# lenses need, so they no longer import binder at all -----------
def _detection_sort_key(d: Detection) -> Tuple[Any, ...]:
    return (
        d.k,
        _node_signature_hash(d.sigma),
        serialize_value(d.alpha),
        d.t,
    )

def _node_signature_hash(sigma: TypedSignature) -> bytes:
    """§4.13: OPAQUE → serialize_int(hash_value); CANONICAL → hash_128."""
    if sigma.kind == "OPAQUE":
        return serialize_int(sigma.hash_value)
    if sigma.kind == "CANONICAL":
        return hash_128(sigma.serialize())
    raise ValueError(f"Unknown sigma kind: {sigma.kind}")


```

### `core/junction_families.py:1-2`

```python
"""Additional physical junction kinds, separate from the historical U20 pin."""
JUNCTION_FAMILY_EXTENSIONS = ("L", "Arrow")

```

### `core/keypoint_classes.py:1-262`

```python
"""core/keypoint_classes.py -- the keypoint lens classes' CONSTITUTION (M16).

WHY THIS FILE EXISTS (the verified defect, M16 report section 1)

`lenses/keypoints.py::signature_of` writes a `TypedSignature(kind="CANONICAL",
class_=<lens name>, quantized=(theta_bin, coherence_bin, scale, kind_index, dim))`
with **no `population`** and with a `class_` that is the DISPLAY lens name
(`CornerPoint`, `Blob`, `BoundaryArc`).  Every other lens in the tree writes the
UPPER_SNAKE registry key (`CORNER`, `BOUNDARY`, `COLOR`, ...).  The registries are
keyed by those UPPER_SNAKE names, so for a keypoint:

  * `get_similarity_ranges("Blob")` is **None**  -> `core/types.py:494-496` returns 0.0,
  * `get_population_axes("Blob")` is **None**     -> the graded branch is skipped,
  * `self.quantized == other.quantized` -> 1.0    (`core/types.py:492-493`).

So a keypoint pair scores exactly 1.0 when its quantised tuple is equal and exactly
0.0 otherwise: `THETA_BINS = 12` over pi means a 15 deg rotation is ONE bin, and one
bin is the difference between 1.0 and 0.0.  That is the mechanism behind Mission
15's (ii)@2 falling 1.00 -> 0.40 (5 deg) -> 0.05 (15 deg); the anchor stays put
((i)@2 0.82-0.93) while identity is destroyed by a bin edge.

WHAT THIS FILE ADDS

The three keypoint classes get a CONSTITUTION -- ranges, slot weights, circular
cycle lengths and (optionally) population axes -- so the SAME quantised tuple is
compared by the graded kernel that every other class uses.  Nothing here runs
unless `parameters.KP_GRADED_SIMILARITY` is on: registration is a data change to
the registries, and a graded reading changes every similarity the tree computes,
which is exactly what a dark flag is for.

UNITS (required by the mission, stated once here and repeated in the report)

Slot 0 theta      : BIN units, 12 bins over pi (15 deg per bin), CIRCULAR.
Slot 1 coherence  : BIN units, 4 bins over [0, 1].
Slot 2 scale      : PIXELS of Gaussian sigma ({1.0, 1.6, 2.5, 4.0} in the tree).
Slot 3 kind       : CATEGORICAL index (corner 0, blob 1, edge 2).
Slot 4 dim        : CATEGORICAL (1 = line-like, 2 = blob-like).

`CONSTITUTIONAL_RANGES[c]` is the axis span in the slot's OWN unit; the graded
kernel uses sigma_i = ranges[i] / 3 (the house convention, `core/types.py:521-524`).
So `ranges[0] = 3.0` means sigma_theta = ONE BIN = 15 deg, and `ranges[0] = 12.0`
means sigma_theta = four bins = 60 deg.  Those are the two variants measured in
`Topology/placement_m16_similarity.py`; the winner is selected on FIT, not by
argument.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

#: The classes this file governs: the three keypoint lenses plus the fallback name
#: `lenses/keypoints.py` uses for an unknown kind.
KEYPOINT_CLASSES: Tuple[str, ...] = ("CornerPoint", "Blob", "BoundaryArc", "Keypoint")

#: (theta_span_bins, weights) per variant.  theta span is in BINS; the kernel's
#: sigma_theta = span / 3, so `narrow` = 1 bin = 15 deg and `wide` = 4 bins = 60 deg.
VARIANTS: Dict[str, Dict[str, Any]] = {
    "narrow": {
        "ranges": (3.0, 4.0, 3.0, 1.0, 1.0),
        "weights": (4.0, 1.0, 2.0, 1.0, 1.0),
        "cycle": {0: 12},
        "note": "sigma_theta = 1 bin = 15 deg; a 15 deg rotation is 1 sigma",
    },
    "wide": {
        "ranges": (12.0, 4.0, 3.0, 1.0, 1.0),
        "weights": (4.0, 1.0, 2.0, 1.0, 1.0),
        "cycle": {0: 12},
        "note": "sigma_theta = 4 bins = 60 deg; edge wobble is nearly free",
    },
}

#: EVERY registration this module performed, and every REFUSAL, so a dark feature
#: that silently does nothing cannot be mistaken for one that works (quality bar 3).
REGISTRATIONS: Dict[str, Any] = {}
REFUSALS: Dict[str, str] = {}
#: The registries as they were BEFORE this module touched them, keyed by explicit
#: TABLE NAME (never by `id()`: an id-keyed map silently restored one table's value
#: into another and made `core.slots` read a string as a PopAxis).
_PRIOR: Dict[str, Dict[str, Any]] = {}
_INSTALLED: Dict[str, set] = {}
_TABLES = ("CONSTITUTIONAL_RANGES", "SLOT_WEIGHT_PRIORS", "CIRCULAR_CYCLE_LENGTHS",
           "POPULATION_AXES")


def _registries() -> Any:
    from core import registries as R
    return R


def _install(table_name: str, cls: str, value: Any) -> None:
    R = _registries()
    table = getattr(R, table_name)
    _PRIOR.setdefault(table_name, {})
    if cls not in _PRIOR[table_name]:
        _PRIOR[table_name][cls] = table.get(cls, None)
    table[cls] = value
    _INSTALLED.setdefault(table_name, set()).add(cls)


def unregister() -> None:
    """Put back exactly what this module installed (idempotent, table by table)."""
    R = _registries()
    for table_name, classes in list(_INSTALLED.items()):
        table = getattr(R, table_name)
        prior = _PRIOR.get(table_name, {})
        for cls in sorted(classes):
            was = prior.get(cls, None)
            if was is None:
                table.pop(cls, None)
            else:
                table[cls] = was
        _INSTALLED[table_name] = set()
    REGISTRATIONS.clear()


def register(variant: str = "narrow", *, strict: bool = True) -> Dict[str, Any]:
    """Install the keypoint constitution into the live registries.  Idempotent.

    `strict` raises on an unknown variant instead of silently registering nothing
    (the programme has been bitten five times by a dark path that no-ops).
    """
    if variant not in VARIANTS:
        REFUSALS["register:%s" % variant] = "unknown variant"
        if strict:
            raise ValueError("keypoint_class variant %r unknown; have %s"
                             % (variant, sorted(VARIANTS)))
        return {}
    if variant in REGISTRATIONS:
        return REGISTRATIONS[variant]
    spec = VARIANTS[variant]
    for cls in KEYPOINT_CLASSES:
        _install("CONSTITUTIONAL_RANGES", cls, tuple(spec["ranges"]))
        _install("SLOT_WEIGHT_PRIORS", cls, tuple(spec["weights"]))
        _install("CIRCULAR_CYCLE_LENGTHS", cls, dict(spec["cycle"]))
    REGISTRATIONS[variant] = {"classes": list(KEYPOINT_CLASSES),
                              "ranges": list(spec["ranges"]),
                              "weights": list(spec["weights"]),
                              "cycle": dict(spec["cycle"]), "note": spec["note"]}
    return REGISTRATIONS[variant]


# --------------------------------------------------------------------- population
#: [M16 / the thesis] Bins are the INDEX; the graded vector is the reading.  The
#: population arm gives the keypoint classes tuning curves on the same axes their
#: bins quantise, so a rotation that stays inside a bin still moves the reading
#: (sub-bin resolution) instead of being invisible until the edge.
#: (name, n_bins, circular, sigma_bins, weight) x 3 axes, per measured variant.
#: The DEFAULT is the FIT winner ("theta2-balanced": mean AUC 0.959 over
#: 0/5/15 deg/1.15x on the synthetic FIT images, against 0.942 for theta-sigma 1
#: and 0.752 for the shipped 0/1 reading).
POPULATION_SPECS: Dict[str, Tuple[Tuple[str, int, bool, float, float], ...]] = {
    "theta1-heavy": (("theta", 12, True, 1.0, 8.0),
                     ("coherence", 4, False, 1.0, 1.0),
                     ("scale", 4, False, 1.0, 1.0)),
    "theta1-balanced": (("theta", 12, True, 1.0, 4.0),
                        ("coherence", 4, False, 1.0, 1.0),
                        ("scale", 4, False, 1.0, 2.0)),
    "theta2-heavy": (("theta", 12, True, 2.0, 8.0),
                     ("coherence", 4, False, 1.0, 1.0),
                     ("scale", 4, False, 1.0, 1.0)),
    "theta2-balanced": (("theta", 12, True, 2.0, 4.0),
                        ("coherence", 4, False, 1.0, 1.0),
                        ("scale", 4, False, 1.0, 2.0)),
}
POPULATION_AXIS_SPEC = POPULATION_SPECS["theta2-balanced"]


def population_spec() -> Tuple[Tuple[str, int, bool, float, float], ...]:
    """The spec in force: the parameter's variant, refused loudly if unknown."""
    import parameters as P
    name = str(getattr(P, "KP_GRADED_POP_VARIANT", "theta2-balanced"))
    spec = POPULATION_SPECS.get(name)
    if spec is None:
        REFUSALS["population_variant:%s" % name] = "unknown population variant"
        raise ValueError("KP_GRADED_POP_VARIANT %r unknown; have %s"
                         % (name, sorted(POPULATION_SPECS)))
    return spec


def population_axes() -> Tuple[Any, ...]:
    from core.population import PopAxis
    return tuple(PopAxis(name=n, n_bins=int(b), circular=bool(c),
                         sigma_bins=float(s), weight=float(w))
                 for (n, b, c, s, w) in population_spec())


def register_population() -> Dict[str, Any]:
    """Install the population axes for the keypoint classes.  Idempotent."""
    axes = population_axes()
    for cls in KEYPOINT_CLASSES:
        _install("POPULATION_AXES", cls, axes)
    REGISTRATIONS["population"] = {"axes": [a.name for a in axes],
                                   "classes": list(KEYPOINT_CLASSES)}
    return REGISTRATIONS["population"]


def population_of(p: Any) -> Tuple[Tuple[float, ...], ...]:
    """The graded activity vector of one keypoint, or () if the arm is off.

    theta      : the SUB-BIN angle over [0, pi), circular.
    coherence  : the measured coherence over [0, 1].
    scale      : log2 of the Gaussian sigma, over the tree's four sigmas
                 (1.0 .. 4.0 -> 0 .. 2 octaves), so a scale step is one octave.
    """
    import math
    import parameters as P
    if not bool(getattr(P, "KP_GRADED_POPULATION", False)):
        return ()
    from core.population import soft_bump_from_value
    # NOTE (measured, not assumed): the axes come from the SPEC, not the registry, so
    # this always returns a vector when the flag is on.  What decides whether the
    # reader USES it is `get_population_axes(class_)` plus `POPULATION_CODING_ENABLED`
    # at core/types.py:457-469 -- i.e. the arm needs the constitution REGISTERED on
    # the reading side, and the payload PRESENT on the writing side.  A graph built
    # with `KP_GRADED_POPULATION` off carries no payload even after re-registration;
    # the graph harness's equivalence build is what caught that.
    axes = population_axes()
    th = float(p.theta) % math.pi
    _fe = max(float(getattr(p, "fe_scale", 1.0)), 1e-9)
    lvl = math.log2(max(float(p.scale) / _fe, 1e-6) / 1.0)
    vals = ((th, 0.0, math.pi), (float(p.coherence), 0.0, 1.0), (lvl, 0.0, 2.0))
    out = []
    for (v, lo, hi), ax in zip(vals, axes):
        out.append(soft_bump_from_value(v, lo, hi, ax))
    return tuple(out)


def active() -> bool:
    import parameters as P
    return bool(getattr(P, "KP_GRADED_SIMILARITY", False))


def maybe_register(*, strict: bool = True) -> Dict[str, Any]:
    """Register when the flag is on; report (never raise) when it is off.

    Bar 3 -- NO SILENT FALLBACK: the population arm REQUIRES the graded arm (its
    axes must be registered), so asking for it alone raises rather than quietly
    producing bins-only signatures.
    """
    import parameters as P
    if not active():
        if bool(getattr(P, "KP_GRADED_POPULATION", False)):
            REFUSALS["population_without_graded"] = (
                "KP_GRADED_POPULATION needs KP_GRADED_SIMILARITY: the axes are not "
                "registered, so the activity vector would never be read")
            if strict:
                raise RuntimeError(REFUSALS["population_without_graded"])
        return {}
    got = register(str(getattr(P, "KP_GRADED_VARIANT", "narrow")), strict=strict)
    if bool(getattr(P, "KP_GRADED_POPULATION", False)):
        got = dict(got)
        got["population"] = register_population()
    return got


def report() -> Dict[str, Any]:
    """What the registries hold for the keypoint classes RIGHT NOW."""
    R = _registries()
    return {cls: {"ranges": R.CONSTITUTIONAL_RANGES.get(cls),
                  "weights": tuple(R.SLOT_WEIGHT_PRIORS.get(cls, ())),
                  "cycle": R.CIRCULAR_CYCLE_LENGTHS.get(cls),
                  "axes": R.get_population_axes(cls)}
            for cls in KEYPOINT_CLASSES}

```

### `core/place_key.py:1-127`

```python
"""The place key: one node per physical place, not one per signature class.

[MISSION 7] A pattern node is keyed by ``(lens_type, signature_hash)``, so every
detection that quantises to the same signature folds into ONE node with ONE
position (first write wins).  Measured on one control scene: Orientation 105
detections -> 32 nodes, Texture 135 -> 27, Color 110 -> 7, Onset 64 -> 1,
keypoints 405 -> 96.  A node was therefore a SIGNATURE CLASS, and "one place per
physical feature" was not representable at all.

The repair is to SALT the signature hash with the detection's own anchor -- a
region/cell tuple for the tiling lenses, ``("kp", kind, idx)`` for the keypoint
layer.  Each detection of a place lens then gets its own node, and because the
position is carried on the node (never in the signature), matching is unchanged:
the stored `TypedSignature` stays position-free.

NO GRID ROUNDING is used anywhere here.  Rounding would merge two genuinely
distinct detections that happen to land in one cell and split one that straddles
a boundary; the anchor is the thing the lens actually emitted, so it is what the
key is salted with.

Determinism: the salt is a sha256 over the anchor's canonical serialization, so
it is stable across processes and independent of dict order.
"""
from __future__ import annotations

import hashlib

import numpy as np
from typing import Any, Iterable, Tuple

#: Lenses minted per PLACE.  Everything else keeps the signature-class key,
#: which is correct for it: an attribute lens describes what a place is like, so
#: folding its detections is the intended behaviour.
DEFAULT_PLACE_LENSES: Tuple[str, ...] = (
    "Orientation",
    "Texture",
    "Color",
    "Contour",
    "Boundary",
    # the keypoint layer (Mission 6)
    "CornerPoint",
    "Blob",
    "BoundaryArc",
)


def place_lenses() -> Tuple[str, ...]:
    """The place lenses, from the parameter if declared, else the default."""
    try:
        import parameters as P
    except ImportError:
        return DEFAULT_PLACE_LENSES
    v = getattr(P, "PLACE_LAYER_LENSES", None)
    return tuple(v) if v else DEFAULT_PLACE_LENSES


def place_layer_on() -> bool:
    """The dark flag."""
    try:
        import parameters as P
    except ImportError:
        return False
    return bool(getattr(P, "FE_PLACE_LAYER", False))


def is_place_lens(lens: str) -> bool:
    return str(lens) in place_lenses()


def _anchor_bytes(anchor: Any) -> bytes:
    """Canonical bytes for an anchor, independent of dict/iteration order.

    [M36/AUDIT] ``isinstance(np.int64(42), int)`` is False, so a numpy index fell
    through to ``b"s" + str(...)`` and produced DIFFERENT bytes from the same value
    as a Python int (b"i42" vs b"s42").  A salted node whose anchor came out of an
    ``np.nonzero`` therefore minted a twin that no lookup using a Python int could
    find.  The integer test now covers the numpy scalar types too, so one value has
    one byte string whichever way it was produced (and ``True``/``False`` still do
    not decode as integers: ``bool`` is tested first).
    """
    if isinstance(anchor, tuple):
        return b"T(" + b"|".join(_anchor_bytes(a) for a in anchor) + b")"
    if isinstance(anchor, (list,)):
        return b"L(" + b"|".join(_anchor_bytes(a) for a in anchor) + b")"
    if isinstance(anchor, bool):
        return b"b" + (b"1" if anchor else b"0")
    if isinstance(anchor, (int, np.integer)):
        return b"i%d" % int(anchor)
    if isinstance(anchor, float):
        return b"f%.6f" % float(anchor)
    return b"s" + str(anchor).encode()


def salted_sig_hash(lens: str, sig_hash: bytes, anchor: Any) -> bytes:
    """The node key's second element, salted with the place's anchor.

    Flag off, or a non-place lens, returns `sig_hash` UNCHANGED, so the default
    graph cannot move.
    """
    if not place_layer_on() or not is_place_lens(lens):
        return sig_hash
    h = hashlib.sha256()
    h.update(b"place|")
    h.update(bytes(sig_hash))
    h.update(b"|")
    h.update(_anchor_bytes(anchor))
    return h.digest()[:16]


def node_key(lens: str, sig_hash: bytes, anchor: Any) -> Tuple[str, bytes]:
    """The key a mint site should use."""
    return (str(lens), salted_sig_hash(lens, sig_hash, anchor))


def sig_hash_of(det: Any) -> bytes:
    """The salted signature hash for a DETECTION (the one call sites should use).

    Every place that builds a `(lens, hash)` pair -- a mint, a lookup, a
    presence set, an onset table -- must agree, or a salted node gets an
    unsalted twin that nothing can find.  Measured: salting only the mint sites
    made the graph LOSE its Orientation/Texture/Color/Boundary nodes entirely
    (657 -> 496), because every downstream lookup was still unsalted.
    """
    from core.hashing import _node_signature_hash
    lens = getattr(det, "k", "")
    return salted_sig_hash(lens, _node_signature_hash(getattr(det, "sigma", None)),
                           getattr(det, "alpha", None))

```

### `core/population.py:1-508`

```python
"""core/population.py -- population coding primitives.

THESIS (representation is the hard problem; matching is trivial afterwards):
a quantity is held as GRADED ACTIVITY over overlapping tuning curves, and
similarity is read as the OVERLAP of those activity vectors. Bins are retained
only as LOOKUP KEYS (for identity, indexing and the coarse graph). This is
robust to bin-edge wobble -- the failure mode of argmax binning, where a value
that sits just across a bin edge scores maximally far from its true neighbour.

Design decisions (mine, stated so they can be audited):
  * Tuning width. A population bump has standard deviation `sigma_bins`
    expressed in BIN units. The default is 1.0 bin, i.e. the tuning width is
    the front-end resolution: adjacent-bin overlap is high (exp(-0.5) ~ 0.61 at
    one bin) which is exactly what removes edge wobble. For orientation the
    filter bank has GABOR_N_THETA channels spanning [0, pi), so one channel = one
    bin and the width IS the filter bandwidth, not a tuned free parameter.
  * Circular axes use a WRAPPED Gaussian in bin units; no doubling trick is
    needed because the axis is already the pi-periodic bin odometer.
  * Activity vectors are non-negative and L1-normalised, so they are
    distributions; the scale (how much evidence) travels separately in `z`,
    never inside the shape vector.
   * Similarity is the CHANCE-CORRECTED overlap: Pearson correlation of the
     activity vectors (mean subtracted, i.e. against the uniform null), read as
     its non-negative part. Identical shapes -> 1.0; unrelated bumps (orthogonal
     or negatively correlated, as disjoint supports always are) -> 0.0; a
     uniform (uninformative) vector -> 0.0. This is the overlap reading, and it
     agrees with the fuzzy-Gaussian branch's "far apart -> ~0" behaviour.
  * Deterministic; bounded compute (n_bins adds per axis); no randomness, no
    iteration to convergence, no ODEs.

Nothing here imports the rest of the project, so it can sit under core/.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

DEFAULT_SIGMA_BINS = 1.0

import numpy as np



@dataclass(frozen=True)
class PopAxis:
    """One tuning-curve axis of a population code.

    name      : stable identifier (documentation + diagnostics)
    n_bins    : number of tuning curves on the axis
    circular  : True if the axis wraps (last bin adjacent to first)
    sigma_bins: tuning width, in bins
    weight    : contribution to the combined similarity (>= 0)
    """
    name: str
    n_bins: int
    circular: bool = False
    sigma_bins: float = DEFAULT_SIGMA_BINS
    weight: float = 1.0

    def __post_init__(self):
        if self.n_bins <= 0:
            raise ValueError(f"PopAxis {self.name!r}: n_bins must be > 0")
        if self.sigma_bins <= 0.0:
            raise ValueError(f"PopAxis {self.name!r}: sigma_bins must be > 0")
        if self.weight < 0.0:
            raise ValueError(f"PopAxis {self.name!r}: weight must be >= 0")


def _wrapped_bin_distance(d: float, n_bins: int, circular: bool) -> float:
    d = abs(d)
    if circular and n_bins > 0:
        d = d % n_bins
        d = min(d, n_bins - d)
    return d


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


def soft_bump_from_value(value: float, lo: float, hi: float,
                         axis: PopAxis) -> Tuple[float, ...]:
    """A normalised tuning bump for a CONTINUOUS value in [lo, hi], centred at
    the sub-bin position (value - lo) / (hi - lo) * n_bins.

    This is the graded companion of `population_for_bins`: the same axis, but
    centred on the pre-quantization value so the activity vector carries the
    sub-bin information the coarse bin throws away (the representation thesis:
    keep the full vector on the detection, bins as index only).
    """
    span = hi - lo
    if span <= 0.0:
        center = 0.0
    else:
        if not axis.circular:
            value = min(max(float(value), float(lo)), float(hi))
        # [M38 / F7] THE BUMP LANDS ON A NEURON, NEVER PAST THE LAST ONE.  A linear axis maps its
        # span onto its n neurons (`t * (n - 1)`), so `hi` centres on neuron n-1 exactly and no
        # value can centre past it; the old `t * n` put `hi` a whole neuron outside the axis and
        # collapsed the top interval onto the last neuron.  A circular axis has no last neuron and
        # keeps `t * n`.
        n = float(axis.n_bins if axis.circular else max(0, axis.n_bins - 1))
        center = (float(value) - float(lo)) / span * n
    return soft_bump_bins(center, axis)


def population_centre_bins(vec: Sequence[float], axis: PopAxis) -> float:
    """The CONTINUOUS bin position a tuning bump is centred at, recovered
    from its activity vector.

    The inverse of `soft_bump_bins`: a bump centred at a fractional bin
    position has its activity distribution's centre at that same
    fractional position.  This is what lets a reader address a population
    WITHOUT going through the quantiser -- and therefore without the
    quantiser's bin-edge jumps.

    For a circular axis the centre is the CIRCULAR mean of the activity
    weighted by the angle, so a bump straddling the wrap point still
    reports its true centre.
    """
    n = axis.n_bins
    if len(vec) != n or n == 0:
        return 0.0
    if axis.circular:
        s = 0.0
        c = 0.0
        for j, a in enumerate(vec):
            ang = 2.0 * math.pi * j / n
            s += a * math.sin(ang)
            c += a * math.cos(ang)
        if abs(s) < 1e-15 and abs(c) < 1e-15:
            return 0.0
        frac = (math.atan2(s, c) / (2.0 * math.pi)) % 1.0
        return frac * n
    total = 0.0
    acc = 0.0
    for j, a in enumerate(vec):
        acc += j * a
        total += a
    if total <= 0.0:
        return 0.0
    return acc / total


def merge_populations(
    pop_a: Sequence[Sequence[float]], n_a: float,
    pop_b: Sequence[Sequence[float]], n_b: float,
    axes: Sequence[PopAxis],
) -> Tuple[Tuple[float, ...], ...]:
    """Merge two member populations into a cluster centroid (a mixture).

    Each axis's activity vectors are averaged with weights (n_a, n_b), then
    L1-renormalised so the result stays a distribution. Averaging is valid for
    circular axes too (a distribution over wrapped bins is just a vector).
    Returns the more-populated side unchanged when layouts disagree, so a
    merge never destroys evidence.
    """
    if pop_a is None or not pop_a:
        return tuple(tuple(v) for v in (pop_b or ()))
    if pop_b is None or not pop_b:
        return tuple(tuple(v) for v in pop_a)
    if len(pop_a) != len(pop_b) or len(pop_a) != len(axes):
        return tuple(tuple(v) for v in pop_a) if n_a >= n_b else tuple(tuple(v) for v in pop_b)
    wa = float(n_a) if n_a > 0.0 else 1.0
    wb = float(n_b) if n_b > 0.0 else 1.0
    wsum = wa + wb
    out = []
    for axis, va, vb in zip(axes, pop_a, pop_b):
        if len(va) != len(vb):
            out.append(tuple(va) if n_a >= n_b else tuple(vb))
            continue
        merged = [((wa * a) + (wb * b)) / wsum for a, b in zip(va, vb)]
        total = sum(merged)
        if total > 0.0:
            merged = [m / total for m in merged]
        out.append(tuple(merged))
    return tuple(out)


def mixture_bins(center_bins_list: Sequence[float], axis: PopAxis,
                 weights: Optional[Sequence[float]] = None) -> Tuple[float, ...]:
    """A break-stable distribution: the normalised sum of member bumps.

    Used for ensembles (a chain has a DISTRIBUTION of member orientations, not a
    single mean). Weights default to uniform.
    """
    n = axis.n_bins
    acc = [0.0] * n
    if not center_bins_list:
        return tuple(1.0 / n for _ in range(n))
    if weights is None:
        weights = [1.0] * len(center_bins_list)
    for c, w in zip(center_bins_list, weights):
        bump = soft_bump_bins(c, axis)
        for j in range(n):
            acc[j] += float(w) * bump[j]
    total = sum(acc)
    if total <= 0.0:
        return tuple(1.0 / n for _ in range(n))
    return tuple(a / total for a in acc)


#: [MISSION 12 / step 1c] THE CENTRED FORM OF A VECTOR IS A PROPERTY OF THE VECTOR.
#: ``centered_cosine`` recomputed the mean, the centred vector and the sum of
#: squares of BOTH sides on every call -- and a population vector is compared
#: against every candidate of a match, so the same vector was re-centred millions
#: of times.  The centred vector and its sum of squares are cached here, keyed on
#: the identity of the vector object and VALIDATED against a digest of its
#: contents, so a mutated vector can never be read through a stale entry and an
#: id can never be recycled while the entry holds a reference to it.
#:
#: The cached values are the SAME floats in the SAME accumulation order the
#: function computed before (mean, then the per-element difference, then the sums
#: in element order), so every call returns the bit-identical result.
_CENTERED_CACHE: Dict[Any, Tuple[Any, Any, Tuple[float, ...], float]] = {}
_CENTERED_CACHE_MAX = 200000


def _vec_digest(vec: Any) -> Any:
    """A cheap, exact fingerprint of a vector's contents (validates the cache)."""
    try:
        return (len(vec), tuple(vec))
    except TypeError:
        return None


def _centered_form(vec: Sequence[float]) -> Tuple[Tuple[float, ...], float]:
    """(centred vector, sum of its squares), cached and bit-identical."""
    #: [Build B3 audit] key the cache by the vector's content digest, never
    #: by Python id(); identical content always gets identical centered form.
    dig = _vec_digest(vec)
    if dig is not None:
        ent = _CENTERED_CACHE.get(dig)
        if ent is not None and ent[0] == dig:
            return ent[1], ent[2]
    n = len(vec)
    if n == 0:
        return (), 0.0
    m = sum(vec) / n
    out = []
    ss = 0.0
    for x in vec:
        d = x - m
        out.append(d)
        ss += d * d
    c = tuple(out)
    if dig is not None and len(_CENTERED_CACHE) < _CENTERED_CACHE_MAX:
        _CENTERED_CACHE[dig] = (dig, c, ss)
    return c, ss


def centered_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Pearson correlation of two activity vectors (chance correction = the
    uniform null). Returns 0.0 when either vector has ~no variance (uniform),
    i.e. carries no information -> neutral similarity (see axis_similarity)."""
    n = len(a)
    if n == 0 or len(b) != n:
        return 0.0
    ca, va = _centered_form(a)
    if va <= 1e-18:
        return 0.0
    cb, vb = _centered_form(b)
    if vb <= 1e-18:
        return 0.0
    num = 0.0
    for dx, dy in zip(ca, cb):
        num += dx * dy
    return max(-1.0, min(1.0, num / math.sqrt(va * vb)))


def _informative(v: Sequence[float]) -> bool:
    """True when the activity vector has any shape at all (non-zero centred variance).

    The tolerance is exact-arithmetic only: a vector whose entries all equal its mean is the
    uniform "no measurement" encoding, and every other vector carries a reading.

    [M39B / item 2 + 6d] THE DECISION IS UNCHANGED AND IT IS NOW CHEAP.  `any(|x - mean| > 1e-12)`
    is `max(x - mean) > 1e-12 or min(x - mean) < -1e-12`, and the centred form is already built and
    memoised by `_centered_form` (the same `sum(...)/n` mean, so the same deviations and the same
    decision).  The generator this replaces was 1.1 million Python-level comparisons per pair once
    every axis comparison started asking the question -- measured: the pair went from 8.7 s to
    20 s, ALL of it here.
    """
    try:
        if len(v) == 0:
            return False
        c, _ss = _centered_form(v)
        if not c:
            return False
        return bool(max(c) > 1e-12 or min(c) < -1e-12)
    except (TypeError, ValueError):
        return False


def axis_similarity_measured(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Chance-corrected overlap of ONE axis -- or None when the axis is not measured.

    [M39B / item 2] AN UNMEASURED AXIS IS NOT A MEASUREMENT.  A flat activity vector is how this
    tree encodes "not measured" (`population_from_values` writes it for an ABSENT value), and the
    chance-corrected overlap of anything with a flat vector is UNDEFINED: there is no centred
    vector to correlate.  M36 answered 1.0 (so a detection could match itself), M38 answered 0.0
    (so "no information" would not read as perfect agreement) -- and 0.0 is the MAXIMALLY
    DISSIMILAR reading, which is just as wrong: two nodes that both failed to measure an axis
    were scored as the most distant pair on it.  The answer is neither: the axis is EXCLUDED from
    the average, and a population with no informative axis has no graded reading at all (None).
    The caller decides what a missing reading means for it; `axis_similarity` is the scalar view.

    Identical INFORMATIVE vectors are 1.0 (the identity case, checked first so exact arithmetic
    cannot turn a self-comparison into 0.99...).
    """
    if not _informative(a) or not _informative(b):
        return None
    if len(a) == len(b) and list(a) == list(b):
        return 1.0
    c = centered_cosine(a, b)
    return c if c > 0.0 else 0.0


def axis_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """The scalar view of `axis_similarity_measured`: an unmeasured axis reads 0.0.

    Kept for the callers that need a number per axis (reports, tests that print a table); every
    AGGREGATE in this module uses `axis_similarity_measured`, so an unmeasured axis contributes
    nothing rather than a zero.
    """
    v = axis_similarity_measured(a, b)
    return 0.0 if v is None else float(v)


def population_similarity_measured(
    pop_a: Sequence[Sequence[float]],
    pop_b: Sequence[Sequence[float]],
    axes: Sequence[PopAxis],
) -> Tuple[Optional[float], float]:
    """(similarity or None, coverage) over the axes BOTH sides measured.

    [M39B / item 2] The average runs over the MEASURED axes only, re-normalised by their weight:
    a flat axis on either side is excluded, not scored.  `coverage` is the excluded-reading
    fraction, `measured weight / total weight`, so a comparison that stands on one of four axes
    says so instead of hiding inside a diluted mean.

    None means UNDEFINED: no axis was measured on both sides, so this pair has no graded reading.
    The old answer in that case was 0.0 -- "maximally dissimilar" -- which fires the matcher's
    rejection on two nodes that simply agree about having nothing to say.

    A LAYOUT MISMATCH still reads 0.0, not None: that is a different statement ("these two are not
    comparable"), the callers rely on it to fall back to the bins, and it is not a missing reading
    inside a comparable pair.
    """
    if pop_a is None or pop_b is None:
        return 0.0, 0.0
    if len(pop_a) != len(pop_b) or len(pop_a) != len(axes):
        return 0.0, 0.0
    total = 0.0
    wsum = 0.0
    wall = 0.0
    for axis, va, vb in zip(axes, pop_a, pop_b):
        if len(va) != axis.n_bins or len(vb) != axis.n_bins:
            return 0.0, 0.0
        w = float(axis.weight)
        wall += w
        got = axis_similarity_measured(va, vb)
        if got is None:
            continue
        total += w * got
        wsum += w
    if wall <= 0.0:
        return 0.0, 0.0
    if wsum <= 0.0:
        return None, 0.0
    return total / wsum, wsum / wall


def population_similarity(
    pop_a: Sequence[Sequence[float]],
    pop_b: Sequence[Sequence[float]],
    axes: Sequence[PopAxis],
) -> Optional[float]:
    """Weighted mean of per-axis chance-corrected overlaps over the MEASURED axes.

    Returns None when no axis was measured on both sides (see `population_similarity_measured`);
    returns 0.0 on layout mismatch, which the caller reads as "population not applicable" and
    falls back to bins.  A self-comparison is 1.0 whenever at least one axis is informative.
    """
    sim, _cov = population_similarity_measured(pop_a, pop_b, axes)
    return sim


def aligned_population_similarity(
    pop_a: Sequence[Sequence[float]],
    pop_b: Sequence[Sequence[float]],
    axes: Sequence[PopAxis],
) -> Optional[float]:
    """The overlap over the axes BOTH sides actually carry.

    [P2] A class' population LAYOUT may declare more graded axes than a given writer has been
    taught to fill -- the CONTOUR_PEAK end-stop magnitude and the PEAK_CHAIN closure are exactly
    that case.  The strict comparison would then return a layout mismatch and SILENTLY disable
    the graded comparison for the whole class, so this skips the axes a side does not carry.

    [M39B / item 2] It also skips an axis either side left FLAT, and returns None when nothing is
    left: same rule as `population_similarity`, applied to the axes that exist on both sides.
    """
    if not pop_a or not pop_b or not axes:
        return 0.0
    total = 0.0
    wsum = 0.0
    n = 0
    for i, axis in enumerate(axes):
        if i >= len(pop_a) or i >= len(pop_b):
            continue
        va, vb = pop_a[i], pop_b[i]
        if len(va) != axis.n_bins or len(vb) != axis.n_bins:
            continue
        n += 1
        got = axis_similarity_measured(va, vb)
        if got is None:
            continue
        total += axis.weight * got
        wsum += axis.weight
    if n == 0:
        return 0.0
    if wsum <= 0.0:
        return None
    return total / wsum


def validate_population(pop: Sequence[Sequence[float]],
                        axes: Sequence[PopAxis]) -> None:
    """Contract check: one vector per axis, each of length axis.n_bins,
    non-negative and finite. Raises ValueError on violation."""
    if len(pop) != len(axes):
        raise ValueError(
            f"population has {len(pop)} axes but {len(axes)} were declared")
    for axis, v in zip(axes, pop):
        if len(v) != axis.n_bins:
            raise ValueError(
                f"axis {axis.name!r}: vector length {len(v)} != n_bins "
                f"{axis.n_bins}")
        for a in v:
            if not math.isfinite(a) or a < 0.0:
                raise ValueError(
                    f"axis {axis.name!r}: activity must be finite and >= 0")


def population_overlap_matrix(pop_a: Sequence[Sequence[Sequence[float]]],
                              pop_b: Sequence[Sequence[Sequence[float]]],
                              axes: Sequence["PopAxis"]) -> np.ndarray:
    """[M48 / SEED] The same reading `population_similarity_measured` gives, for EVERY pair.

    Pairwise loops over populations are what kept a pooled similarity out of the matcher: a
    200 x 200 candidate rectangle is 40 000 pairs and each pair walks eight axes in Python.  This is
    the matrix form of the SAME arithmetic -- centred cosine per axis (the uniform null), the flat
    axis excluded on either side, the weighted mean over the axes both sides measured, 0.0 where
    nothing was measured -- so `population_similarity_measured(a, b)` and
    `population_overlap_matrix([a], [b], axes)[0, 0]` agree to floating-point tolerance.

    Returns an (nA, nB) array in [0, 1].  It is a COMPARISON, never a score: callers that admit a
    cell on it must say so (`matching/placement_pool.py`).
    """
    na, nb = len(pop_a), len(pop_b)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)
    total = np.zeros((na, nb), dtype=np.float64)
    wsum = np.zeros((na, nb), dtype=np.float64)
    for k, axis in enumerate(axes):
        #: ragged by construction (an axis of 12 bins beside axes of 8): one array PER AXIS
        try:
            pa = np.asarray([list(p[k]) for p in pop_a], dtype=np.float64)
            pb = np.asarray([list(p[k]) for p in pop_b], dtype=np.float64)
        except (IndexError, TypeError, ValueError):
            return np.zeros((na, nb), dtype=np.float64)
        if pa.ndim != 2 or pb.ndim != 2 or pa.shape[1] != pb.shape[1]:
            return np.zeros((na, nb), dtype=np.float64)
        ca = pa - pa.mean(axis=1, keepdims=True)
        cb = pb - pb.mean(axis=1, keepdims=True)
        #: "informative" is the centred form's own test, vectorised (tolerance as in `_informative`)
        ia = (ca.max(axis=1) > 1e-12) | (ca.min(axis=1) < -1e-12)
        ib = (cb.max(axis=1) > 1e-12) | (cb.min(axis=1) < -1e-12)
        va = np.einsum("ij,ij->i", ca, ca)
        vb = np.einsum("ij,ij->i", cb, cb)
        num = ca @ cb.T
        den = np.sqrt(np.outer(va, vb))
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = np.where(den > 1e-18, num / den, 0.0)
        cos = np.clip(cos, -1.0, 1.0)
        measured = np.outer(ia, ib)
        w = float(getattr(axis, "weight", 1.0))
        total += np.where(measured, w * np.clip(cos, 0.0, None), 0.0)
        wsum += np.where(measured, w, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(wsum > 0.0, total / wsum, 0.0)
    return np.clip(out, 0.0, 1.0)

```

### `core/population_distance.py:1-503`

```python
"""core/population_distance.py -- graded population distance over edge axes.

Graded distance for measured population axes, used by ``EdgeParams`` and
optional node similarity. Schema and physical axis units live in ``core``;
no matcher or memory dependency is needed.

Design (stated so it can be audited):

* **One distance per axis, in the axis's own unit.**  The activity vectors are
  distributions over bin centres; the distance between them is the 1-D
  Wasserstein-1 (earth mover's) distance, which transports mass instead of
  charging a full bin for a bump that moved half a bin.  It is therefore the
  continuous reading of a quantity whose bins are only a lookup index -- the
  codebase's own representation thesis (core/population.py).

* **Topology comes from the axis declaration.**  A circular axis (axial bearing
  over [0, pi), polar angle over [0, 2*pi), a wrapped turn angle) uses the
  classic circular EMD: the optimal flow adds one constant circulation, and the
  cost is minimised at the MEDIAN of the CDF difference.  A linear axis cuts at
  the ends.  No doubling trick, no special-casing per category.

* **ABSENT is not a value.**  A slot the writer could not measure carries a
  uniform vector.  A uniform vector is skipped, never scored: absence lowers
  the reported COVERAGE of the comparison and contributes no evidence either
  way.  (The existing `population_similarity` divides by every axis weight,
  including absent ones, so absence currently dilutes the score -- audit M5.)

* **Lookup-key slots are topology, not distance.**  A categorical slot
  (`topo_class`, `source_cue`, `relation`, `side`) is gated by
  `identity_mismatch`, never by the mover's distance.

* **Deterministic.**  Sorted/fixed iteration, `math.fsum` for the sums, no
  randomness, no wall clock.  Same inputs -> bit-identical outputs.

Pure: imports only `core.schema` (the U30 unit table) and stdlib.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from core.schema import U30_EDGE_UNIT_TABLE, UNKNOWN

#: Gaussian width on the NORMALISED distance, matching the codebase's
#: `range / 3` convention for graded metrics.  At d = 1/3 the similarity is
#: 0.61; at d = 1 it is 0.011.
DEFAULT_SIGMA = 1.0 / 3.0

#: Absence is NEUTRAL (AGIFINAL): an unmeasured axis contributes no evidence
#: and must never dilute or penalise the score.  With
#: `conf = floor + (1 - floor) * coverage`, neutrality is floor = 1.0 (floor
#: 0.0 is the MAXIMUM discount).  `coverage` is still returned as the size of
#: the evidence base; callers that want to weight it can, but the similarity
#: itself is not charged for what is missing.
DEFAULT_COVERAGE_FLOOR = 1.0

#: Per-axis veto: an axis at the largest distance its own declaration allows
#: is MAXIMALLY wrong.  One such axis zeroes the comparison, so four good axes
#: can never outvote a decisive mismatch.  Measured in normalised units, so
#: the threshold is the same for every axis.
DEFAULT_VETO_DISTANCE = 1.0

#: Two vectors within this of each other are the same constant -> uniform.
_UNIFORM_TOL = 1e-9


@dataclass(frozen=True)
class AxisUnit:
    """One graded axis plus the PHYSICAL declaration its distance needs.

    `core.population.PopAxis` carries the bin count and circularity but not the
    span, because it was built for the overlap metric (span-free).  A distance
    in the axis's own unit needs the span, so this carries it alongside.
    """
    name: str
    n_bins: int
    lo: float = 0.0
    hi: float = 1.0
    circular: bool = False
    weight: float = 1.0
    quantiser: str = "floor"

    @property
    def span(self) -> float:
        return float(self.hi) - float(self.lo)

    @property
    def is_key(self) -> bool:
        """A categorical lookup key: topology, not a graded quantity."""
        return self.quantiser == "lookup_key"

    @property
    def default_sigma(self) -> float:
        """ONE BIN of slack, on the normalised distance scale.

        Derived from the axis's own resolution, not a global constant: a
        12-bin circular axis normalises by span/2, so one bin is 2/n; a
        linear axis normalises by span*(n-1)/n, so one bin is 1/(n-1).
        """
        if self.circular:
            return 2.0 / float(max(self.n_bins, 2))
        return 1.0 / float(max(self.n_bins - 1, 1))

    @property
    def max_w1(self) -> float:
        """The largest mover's distance the axis can express (normaliser).

        Circular: antipodal point masses travel span/2 (half the
        circumference).  Linear: point masses at the two extreme BIN CENTRES
        travel (n-1)/n of the span, not the full span (the span includes the
        half-bin margins outside the outermost centres)."""
        if self.circular:
            return self.span / 2.0
        n = max(self.n_bins, 2)
        return self.span * (n - 1) / float(n)


def u30_axis_units(class_name: str) -> Tuple[AxisUnit, ...]:
    """The graded axis declarations of one U30 edge class ("EDGE_PROXIMITY")."""
    specs = U30_EDGE_UNIT_TABLE.get(class_name, ())
    return tuple(
        AxisUnit(
            name=s.name,
            n_bins=int(s.n_bins),
            lo=float(s.lo),
            hi=float(s.hi),
            circular=bool(s.circular),
            quantiser=str(getattr(s, "quantiser", "floor")),
        )
        for s in specs
    )


def category_axis_units(category: Any) -> Tuple[AxisUnit, ...]:
    """`u30_axis_units` for an `EdgeCategory` member or a bare name."""
    name = getattr(category, "name", None)
    if name is None:
        name = str(category)
    if not name.startswith("EDGE_"):
        name = "EDGE_" + name
    return u30_axis_units(name)


def _as_floats(vec: Sequence[float]) -> list:
    return [float(v) for v in vec]


def _is_uniform(vec: Sequence[float]) -> bool:
    """True when the vector carries no usable measurement.

    Informativeness is judged at the axis's own resolution: a population is
    uninformative when it displaces less than ONE BIN's share of mass from
    flat (total-variation distance from uniform < 1/n).  The earlier absolute
    tolerance (max - min <= 1e-9) accepted a vector with 0.1% noise as
    informative, so its "mode" was noise and the opposed-axes veto fired on
    pairs with NO evidence (3.6-7.8% of noise-only axis pairs; a noise-only
    CONTINUITY edge was forced to similarity 0.0 in 17.6% of pairs).
    """
    if not vec:
        return True
    vals = [float(v) for v in vec]
    n = len(vals)
    lo = min(vals)
    hi = max(vals)
    if (hi - lo) <= _UNIFORM_TOL:
        return True
    total = math.fsum(vals)
    if total <= 0.0:
        return True
    flat = 1.0 / n
    tv = 0.5 * math.fsum(abs(v / total - flat) for v in vals)
    return tv < 0.05


def _cdf(vec: Sequence[float]) -> list:
    """Cumulative distribution, normalised so the last entry is 1."""
    total = math.fsum(float(v) for v in vec)
    if total <= 0.0:
        return [0.0] * len(vec)
    acc = 0.0
    out = []
    for v in vec:
        acc += float(v)
        out.append(acc / total)
    return out


def population_distance(
    vec_a: Optional[Sequence[float]],
    vec_b: Optional[Sequence[float]],
    unit: AxisUnit,
) -> Optional[float]:
    """Normalised mover's distance on one axis, in [0, 1].

    Returns None when the axis carries NO comparable measurement: either side
    missing, arity mismatch, a lookup-key axis (topology, not distance), or a
    uniform (uninformative) vector on either side.  None is "no evidence", and
    must never be read as 0.0 (identical) or 1.0 (maximally different).
    """
    if vec_a is None or vec_b is None:
        return None
    if unit.is_key or unit.n_bins < 2 or unit.max_w1 <= 0.0:
        return None
    a = _as_floats(vec_a)
    b = _as_floats(vec_b)
    if len(a) != unit.n_bins or len(b) != unit.n_bins:
        return None
    if _is_uniform(a) or _is_uniform(b):
        return None

    n = unit.n_bins
    delta = unit.span / float(n)
    ca, cb = _cdf(a), _cdf(b)
    if unit.circular:
        # Optimal circulation: subtract the median of the CDF difference.
        diff = [ca[k] - cb[k] for k in range(n)]
        med = sorted(diff)[n // 2]
        w1 = delta * math.fsum(abs(d - med) for d in diff)
    else:
        # The last CDF difference is identically 0 (both distributions sum to 1).
        w1 = delta * math.fsum(abs(ca[k] - cb[k]) for k in range(n - 1))
    return min(1.0, max(0.0, w1 / unit.max_w1))


def axis_similarity_from_distance(distance: float, sigma: float = DEFAULT_SIGMA) -> float:
    """Gaussian reading of a normalised axis distance, in (0, 1]."""
    if sigma <= 0.0:
        raise ValueError("sigma must be > 0")
    return float(math.exp(-0.5 * (float(distance) / sigma) ** 2))


def _mode_bin(vec: Sequence[float]) -> int:
    """Deterministic mode of a population vector (smallest index on ties)."""
    best_i, best_v = 0, float(vec[0])
    for i in range(1, len(vec)):
        v = float(vec[i])
        if v > best_v:
            best_i, best_v = i, v
    return best_i


def axes_opposed(vec_a: Sequence[float], vec_b: Sequence[float],
                 unit: AxisUnit) -> bool:
    """True when the two supports sit at the axis's MAXIMUM separation.

    `population_distance` reaches 1.0 only for point masses; a soft bump
    shifted antipodally tops out near 0.88 (the kernel's width costs a little
    transport), so a literal `distance >= 1.0` veto would never fire on real
    emitted populations.  The veto therefore reads the axis's own topology:
    the two ends of a linear axis, or antipodal modes on a circular one.
    Either is "maximally wrong" in the units the axis declares.
    """
    a = _as_floats(vec_a)
    b = _as_floats(vec_b)
    if len(a) != unit.n_bins or len(b) != unit.n_bins:
        return False
    if _is_uniform(a) or _is_uniform(b):
        return False
    i, j = _mode_bin(a), _mode_bin(b)
    if unit.circular:
        sep = abs(i - j)
        sep = min(sep, unit.n_bins - sep)
        return 2 * sep >= unit.n_bins
    return abs(i - j) >= unit.n_bins - 1


def population_similarity_masked(
    pop_a: Optional[Sequence[Sequence[float]]],
    pop_b: Optional[Sequence[Sequence[float]]],
    units: Sequence[AxisUnit],
    sigma: Optional[float] = None,
    agg: str = "mean",
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
    veto: bool = True,
) -> Tuple[Optional[float], float]:
    """Axis similarity over the axes BOTH sides measured, plus its coverage.

    Returns ``(similarity, coverage)``:
      * similarity: `raw * (floor + (1 - floor) * coverage)`, where `raw` is the
        weighted mean (or the MINIMUM, agg="min") over the measured axes only.
        ABSENT axes cannot dilute `raw`; the floor makes a thin evidence base
        pay, so one measured axis cannot read the same as four.
      * coverage: measured weight / total non-key weight, in [0, 1].

    `sigma=None` uses each axis's own one-bin width (`AxisUnit.default_sigma`).
    Vectors are normalised to distributions before the distance is taken, so
    raw mass cannot change the result.
    """
    if not units:
        return None, 0.0
    total_w = 0.0
    measured: list = []
    vetoed = False
    for i, unit in enumerate(units):
        if unit.is_key:
            continue
        total_w += unit.weight
        if pop_a is None or pop_b is None:
            continue
        if i >= len(pop_a) or i >= len(pop_b):
            continue
        d = population_distance(pop_a[i], pop_b[i], unit)
        if d is None:
            continue
        if veto and (d >= DEFAULT_VETO_DISTANCE - 1e-9
                     or axes_opposed(pop_a[i], pop_b[i], unit)):
            vetoed = True
        s = axis_similarity_from_distance(
            d, unit.default_sigma if sigma is None else sigma)
        measured.append((unit.weight, s))
    if not measured:
        return None, 0.0
    den = math.fsum(w for w, _ in measured)
    if den <= 0.0:
        return None, 0.0
    if agg == "min":
        raw = min(s for _, s in measured)
    elif agg == "mean":
        raw = math.fsum(w * s for w, s in measured) / den
    else:
        raise ValueError(f"unknown aggregation {agg!r}")
    coverage = (den / total_w) if total_w > 0.0 else 0.0
    if vetoed:
        # A decisive mismatch: no amount of good evidence outvotes it.
        return 0.0, min(1.0, max(0.0, coverage))
    floor = min(1.0, max(0.0, float(coverage_floor)))
    conf = floor + (1.0 - floor) * min(1.0, coverage)
    return min(1.0, max(0.0, raw * conf)), min(1.0, max(0.0, coverage))


def per_axis_distances(
    pop_a: Optional[Sequence[Sequence[float]]],
    pop_b: Optional[Sequence[Sequence[float]]],
    units: Sequence[AxisUnit],
) -> Tuple[Dict[str, Optional[float]], float]:
    """Per-axis normalised distances (for diagnostics / a pre-filter), plus
    the measured weight fraction.  `None` marks an axis with no evidence."""
    out: Dict[str, Optional[float]] = {}
    measured_w = 0.0
    total_w = 0.0
    for i, unit in enumerate(units):
        if unit.is_key:
            continue
        total_w += unit.weight
        if pop_a is None or pop_b is None or i >= len(pop_a) or i >= len(pop_b):
            out[unit.name] = None
            continue
        d = population_distance(pop_a[i], pop_b[i], unit)
        out[unit.name] = d
        if d is not None:
            measured_w += unit.weight
    return out, (measured_w / total_w if total_w > 0.0 else 0.0)


def _is_measured(value: float) -> bool:
    if value == UNKNOWN:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def identity_mismatch(
    quantized_a: Sequence[float],
    quantized_b: Sequence[float],
    units: Sequence[AxisUnit],
) -> bool:
    """True when the DISCRETE topology contradicts: a lookup-key slot differs.

    Follows the codebase's NAP convention: UNKNOWN on either side is a wildcard
    and passes; a measured difference of at least half a bin is a contradiction.
    """
    for i, unit in enumerate(units):
        if not unit.is_key:
            continue
        if i >= len(quantized_a) or i >= len(quantized_b):
            continue
        a = quantized_a[i]
        b = quantized_b[i]
        if not _is_measured(a) or not _is_measured(b):
            continue
        if abs(float(a) - float(b)) >= 0.5:
            return True
    return False


def edge_population_distance(
    ep_a: Any,
    ep_b: Any,
    class_name: Optional[str] = None,
    units: Optional[Sequence[AxisUnit]] = None,
) -> Tuple[Optional[float], float]:
    """Convenience for two `EdgeParams`: (similarity, coverage).

    Returns (None, 0.0) when either side carries no stored population, which is
    the signal for the caller to keep the existing bins path untouched.
    """
    if ep_a is None or ep_b is None:
        return None, 0.0
    cls = class_name or getattr(ep_a, "class_", None) or getattr(ep_b, "class_", None)
    if not cls:
        return None, 0.0
    if getattr(ep_a, "class_", None) != getattr(ep_b, "class_", None):
        return None, 0.0
    if units is None:
        units = u30_axis_units(str(cls))
    if not units:
        return None, 0.0
    pop_a = getattr(ep_a, "population", ()) or ()
    pop_b = getattr(ep_b, "population", ()) or ()
    if not pop_a or not pop_b:
        return None, 0.0
    return population_similarity_masked(pop_a, pop_b, units)


# ---------------------------------------------------------------------------
# Self-test: the invariants the live wiring will rely on.
# ---------------------------------------------------------------------------

def _selftest() -> None:
    from core.population import soft_bump_bins

    # Linear axis, 8 bins over [0, 8) (spacings).
    lin = AxisUnit("distance", 8, 0.0, 8.0, circular=False)
    a = soft_bump_bins(2.0, _axis(lin))
    b = soft_bump_bins(2.0, _axis(lin))
    c = soft_bump_bins(6.0, _axis(lin))
    assert population_distance(a, b, lin) == 0.0, "identical must be 0"
    d = population_distance(a, c, lin)
    assert d is not None and 0.4 < d <= 1.0, d
    assert d == population_distance(c, a, lin), "symmetry"
    assert 0.0 <= d <= 1.0

    # Uniform => ABSENT (no evidence), never a penalty.
    uniform = tuple([1.0 / 8] * 8)
    assert population_distance(uniform, a, lin) is None
    sim, cov = population_similarity_masked(
        (uniform, a), (uniform, b), (lin, lin), coverage_floor=0.0)
    # One of two axes is ABSENT: raw is 1.0, coverage 0.5, floor 0.0 -> 0.5.
    assert sim is not None and abs(sim - 0.5) < 1e-12, (sim, cov)
    assert abs(cov - 0.5) < 1e-12, cov
    # Absence is neutral: one identical measured axis reads 1.0, not 0.75.
    sim_floor, _ = population_similarity_masked((uniform, a), (uniform, b),
                                                (lin, lin))
    assert sim_floor is not None and abs(sim_floor - 1.0) < 1e-12, sim_floor
    # Both axes measured identically: coverage 1.0 -> similarity 1.0.
    sim_full, cov_full = population_similarity_masked(
        (a, a), (b, b), (lin, lin))
    assert abs(sim_full - 1.0) < 1e-12 and abs(cov_full - 1.0) < 1e-12

    # No comparable axis at all => None, not 0.0.
    sim_none, cov_none = population_similarity_masked((uniform,), (uniform,), (lin,))
    assert sim_none is None and cov_none == 0.0

    # Per-axis veto: opposite extremes on ONE axis zero the comparison even
    # though the other measured axis is identical.
    far_a = (1.0,) + (0.0,) * 7
    far_b = (0.0,) * 7 + (1.0,)
    sim_veto, cov_veto = population_similarity_masked(
        (far_a, a), (far_b, b), (lin, lin), coverage_floor=0.0)
    assert sim_veto == 0.0 and abs(cov_veto - 1.0) < 1e-12, (sim_veto, cov_veto)

    # Circular axis over [0, pi) for 12 bins: 0.05pi and 0.95pi are adjacent.
    circ = AxisUnit("bearing", 12, 0.0, math.pi, circular=True)
    edge_lo = soft_bump_bins(0.05 * 12, _axis(circ, 12))
    edge_hi = soft_bump_bins(0.95 * 12, _axis(circ, 12))
    mid = soft_bump_bins(6.0, _axis(circ, 12))
    assert population_distance(edge_lo, edge_hi, circ) < 0.3, "wrap must be cheap"
    assert population_distance(edge_lo, mid, circ) > 0.5, "opposite must be far"

    # Axial fold over [-pi/2, pi/2]: +1.4 and -1.4 are neighbours.
    fold = AxisUnit("turn_angle", 12, -0.5 * math.pi, 0.5 * math.pi, circular=True)
    plus = soft_bump_bins((1.4 - fold.lo) / fold.span * 12, _axis(fold, 12))
    minus = soft_bump_bins((-1.4 - fold.lo) / fold.span * 12, _axis(fold, 12))
    assert population_distance(plus, minus, fold) < 0.3, "fold must be cheap"

    # Identity gate: lookup-key slots, with UNKNOWN as wildcard.
    # EDGE_JUNCTION = (angle_delta, topo_class[key], arm_count).
    units = u30_axis_units("EDGE_JUNCTION")
    assert units and units[1].is_key
    assert identity_mismatch((0.0, 0.0, 3.0), (0.0, 1.0, 3.0), units) is True
    assert identity_mismatch((0.0, 2.0, 3.0), (0.0, 2.0, 5.0), units) is False
    assert identity_mismatch((0.0, UNKNOWN, 3.0), (0.0, 4.0, 3.0), units) is False

    # Lookup-key axes never enter the graded mean: EDGE_OCCLUSION has two keys
    # and two graded axes; with everything uniform there is no evidence at all.
    occ = u30_axis_units("EDGE_OCCLUSION")
    occ_pop = tuple(tuple([1.0 / u.n_bins] * u.n_bins) for u in occ)
    sim_key, cov_key = population_similarity_masked(occ_pop, occ_pop, occ)
    assert sim_key is None and cov_key == 0.0, (sim_key, cov_key)
    print("population_distance self-test: OK")


def _axis(unit: AxisUnit, n_bins: Optional[int] = None):
    """A PopAxis view of an AxisUnit, for soft_bump_bins in the self-test."""
    from core.population import PopAxis
    return PopAxis(unit.name, n_bins or unit.n_bins, circular=unit.circular)


if __name__ == "__main__":
    _selftest()

```

### `core/quantize.py:1-138`

```python
"""core/quantize.py -- pure bin/angle quantizers shared by the derived lenses.

Sources: primitives.py (Move 2), lenses.py (Move 3c) and
lenses/base.py (Move 3.5, _q_linear_safe). Zero project imports
by contract.
"""
from __future__ import annotations

from core.slots import slot_value  # noqa: F401
import math


_MAX_BINS = 20  # Generic cap for signature quantization


def q_linear(value: float, n_bins: int, lo: float = 0.0, hi: float = 1.0) -> int:
    """[C-ARITY.1 / C1] Canonical quantizer. Quantize value into
    [0, n_bins-1] over [lo, hi].

    Deterministic: floor of normalized value, clamped to [0, n_bins-1].
    Bin k means value in [lo + k*(hi-lo)/n_bins, lo + (k+1)*(hi-lo)/n_bins).

    [V9 Track 2] Prerequisite for the arity work: C-ARITY.2 (Contour
    curvature-profile slots) and C-ARITY.3 (ObjectShape symmetry/aspect/
    identity histogram) both quantize through this function.

    Scope note on the other two wrappers, so nobody "unifies" them by
    mistake:
      * `_q_unsigned` / `_q_signed` below already reproduce the drafts'
        bodies line-for-line (verified), so they are NOT rewritten here --
        rewriting them is a no-op with a fingerprint risk and zero gain.
      * `_q_arc_len` already derives its step from
        P.ORIENTATION_SEGMENT_ARC_MAX / P.ORIENTATION_SEGMENT_N_ARC
        (:325-327). The draft's B.26a calls that rewrite a behaviour
        change and gates it; measured, it is arithmetically identical on
        every input domain (only the exception type on +/-inf differs).
        Left alone -- it is already canonical and the arity work does not
        need it.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    if hi <= lo:
        raise ValueError(f"hi must be > lo, got lo={lo}, hi={hi}")
    v = max(lo, min(hi, value))
    norm = (v - lo) / (hi - lo)
    q = int(math.floor(norm * n_bins))
    return min(n_bins - 1, max(0, q))


def _q_unsigned(value: float, step: float, max_bins: int = _MAX_BINS) -> int:
    """Quantize a non-negative scalar into [0, max_bins].

    Deterministic: floor of value / step, clamped to [0, max_bins].
    Raises on non-finite input. Raises on non-positive step.
    """
    if step <= 0.0:
        raise ValueError(f"quantize step must be positive, got {step}")
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    v = max(0.0, value)
    q = int(math.floor(v / step))
    if q > max_bins:
        return max_bins
    return q


def _q_signed(value: float, max_bins: int = 8) -> int:
    """Quantize a signed value in [-1, 1] into [0, max_bins - 1].

    Values outside [-1, 1] are clamped. The mapping is (v + 1) / 2 * max_bins,
    floored, and capped at max_bins - 1. Deterministic.
    """
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    if max_bins <= 0:
        raise ValueError(f"max_bins must be positive, got {max_bins}")
    v = max(-1.0, min(1.0, value))
    norm = (v + 1.0) * 0.5
    q = int(math.floor(norm * max_bins))
    if q >= max_bins:
        return max_bins - 1
    return q


def _q_linear_safe(v: float, n_bins: int, lo: float, hi: float) -> int:
    """Wrapper for q_linear that enforces half-open [lo, hi) contract."""
    v = max(lo, min(hi, float(v)))
    return int(min(n_bins - 1, max(0, q_linear(v, n_bins, lo, hi))))


def _aang(a: float, b: float) -> float:
    """Undirected angle difference in [0, pi/2] (orientations are axial)."""
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


# ---------------------------------------------------------------------------
# [AUDIT #7/#11] SINGLE SOURCE OF TRUTH for the orientation convention.
# ---------------------------------------------------------------------------
def carrier_to_tangent(theta_rad: float) -> float:
    """Return the bar tangent for an orientation theta.

    Verified against perception/filters.py:_gabor_kernel: channel `it` responds
    to a bar at exactly `it * pi / n_theta` in image coordinates, so the bank
    theta IS the bar tangent. The old +pi/2 rotation was a 90-degree error;
    this identity alias is kept for callers that still import the name.
    """
    return float(theta_rad) % math.pi


def _opens_toward(det, vec, n_theta: int) -> bool:
    """Does this EndStopped terminator face along `vec`?

    [AUDIT #7 FIX] `ends` (D1 slot 2): 0 = both flanks empty (short bar/dot,
    directionless -> accept), 1 = open toward -a, 2 = open toward +a, where
    a = the bar's long axis = (-sin th, cos th) in (x, y).
    """
    if len(det.sigma.quantized) < 3:
        return True
    # [O2] The ENDSTOPPED OPEN SIDE, by name.
    ends = int(slot_value(det.sigma, "ENDSTOPPED", "ends",
                           default=0.0))
    if ends == 0:
        return True
    # [O2] The terminator THETA, by name.
    # ENDSTOPPED uses a round quantizer with bin q at q * pi / n_theta and
    # the bar axis is (cos(th), sin(th)) (no half-bin shift, no +pi/2).
    th = slot_value(det.sigma, "ENDSTOPPED", "theta",
                    default=0.0) * math.pi / n_theta
    a = (math.cos(th), math.sin(th))  # +a in (x, y)
    return (ends == 2) == ((a[0] * vec[0] + a[1] * vec[1]) > 0)


def theta_to_bin(it: int, nt: int, n_theta: int) -> float:
    """[AUDIT #6/#13 FIX] Map a bank theta INDEX to its signature bin."""
    return float((it * n_theta) // nt)

```
