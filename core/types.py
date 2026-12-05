"""core/types.py -- representation types shared by every layer.

MOVE ONLY. Blocks copied verbatim from binder.py (EdgeType + the edge-type
registries) and sensory_floor.py (TypedSignature, its similarity dispatch,
Detection and their serializers). binder.py and sensory_floor.py now import
these from here, so modules that only wanted an enum or a signature no longer pull
in the whole binder/perception stack.

Contract: core/ imports NOTHING else from the project.
EXCEPTIONS (documented, transitional):
  * `import parameters as P` -- parameters.py is a leaf config
    module (imports no project module), so it cannot cycle.
  * the schema lookups `get_similarity_ranges`, `get_slot_weights`,
    `CIRCULAR_CYCLE_LENGTHS`, `EPSILON` come from primitives.py.
    primitives is the module that BECOMES core/schema.py, so this is
    a seam that collapses when primitives is split (next move);
    primitives itself imports only `parameters`, so no cycle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import parameters as P  # noqa: F401  (leaf config; see the note above)
from core.registries import (  # noqa: F401
    ABSENT,
    CIRCULAR_CYCLE_LENGTHS,
    get_population_axes,
    get_similarity_ranges,
    get_slot_weights,
)
from core.population import (
    aligned_population_similarity,
    population_similarity,
)
from core.slots import class_slot_distance  # noqa: F401
from parameters import EPSILON  # noqa: F401


#: [M17 / O5] A SIGNATURE'S PAYLOAD IS PART OF WHAT AN ARM NEEDS.
#:
#: The graded population vector rides in the signature payload but NOT in the graph
#: cache key's node content, so a graph built with `KP_GRADED_POPULATION` off carries
#: no payload -- and before this counter existed, the population arm read it anyway,
#: silently scoring on the plain kernel and reporting itself as the population reading.
#: Mission 16's equivalence build caught it by accident (identical node keys, different
#: AUC); this makes it impossible to miss: every such comparison is counted here, and
#: `KP_POPULATION_PAYLOAD_STRICT` turns it into an exception.
POPULATION_PAYLOAD_MISSES: Dict[str, int] = {}


class PopulationPayloadMissing(RuntimeError):
    """A population arm was handed a signature that carries no population payload."""


def record_population_payload_miss(class_: str) -> None:
    POPULATION_PAYLOAD_MISSES[class_] = POPULATION_PAYLOAD_MISSES.get(class_, 0) + 1
    import parameters as _P
    if bool(getattr(_P, "KP_POPULATION_PAYLOAD_STRICT", False)):
        raise PopulationPayloadMissing(
            "class %r has registered population axes and the population arm is on, but "
            "this signature carries no population payload: the graph it came from was "
            "built with KP_GRADED_POPULATION off (that flag is in the front-end digest, "
            "so this is a graph built outside the cache path, or a signature made by "
            "hand).  Reading it would score on the plain kernel and call itself the "
            "population arm." % (class_,))

from core.hashing import (
    hash_64,
    hash_64_signed,
    serialize_bytes,
    serialize_float,
    serialize_int,
    serialize_set,
    serialize_tuple,
    serialize_value,
)


# --- from binder.py: edge-type enum ---
class EdgeType(Enum):
    CO_ACTIVATION = 0
    TRANSITION = 1
    CO_MOTION = 2
    CONTRAST = 3
    PERIODICITY = 4
    PERSISTENCE = 5
    TOPOLOGY = 6
    DEGREE = 7
    CONTACT = 8
    SEQUENCE = 9
    SYNCHRONY = 13  # [P2-2] phase-locked onset synchrony (undirected)
    ORIENTATION_CONTINUITY = 14  # [v8] collinear oriented edges
    SURFACE_GROUPING = 15  # [v8] similar surface properties
    CURVATURE = 16  # [v9] adjacent-segment bend
    OCCLUSION = 17  # [v9] occlusion relation
    # v32 cross-lens binders
    CO_LOCATED = 18
    ORIENTATION_BEND = 19
    ORIENTATION_JUNCTION = 20
    # [PHASE B] Higher-tier structure (futurework3.md B.11). Emitted by
    # Binder.emit_pending_edges, partitioned by level: v2 = 21/22,
    # v4 = 23, lo_pit = 24/25, ait = 26.
    CONTOUR_CONTINUITY = 21
    JUNCTION_CONTOUR = 22
    CURVE_CONTAINMENT = 23
    PART_CONTAINMENT = 24
    REGION_CONTENT = 25
    # [PHASE B] B.11 values 27/28: the V2 lenses' link back to the
    # Orientation segments they summarize. Added in Step 3 (the final
    # spec's B.11 lists eight types, not six).
    CONTOUR_ORIENTATION = 27
    JUNCTION_ORIENTATION = 28
    # [V9 Track 2 - B.8] values 29-32. Additive registration: the
    # emitters land later in Track 2/3, so nothing reads these yet.
    PARALLEL = 31
    # [Pass 12] Relational edge types E8–E11
    SYMMETRY = 34
    BORDER_OWNERSHIP_EDGE = 37
    # [Pass 16] Relational edge types
    CURVATURE_SIGN_CONTINUITY = 38
    AMODAL_LINK = 39
    COCIRCULAR = 40
    SHARED_BOUNDARY = 41

    # [Pass 23] V4 non-Cartesian + chromatic/motion/3D relational edges
    CONCENTRICITY = 42
    TEXTURE_BOUNDARY_EDGE = 43
    SURFACE_FOLD = 44
    RADIALITY = 45
    SPIRALITY = 46
    COLOR_OPPONENT_BORDER = 47
    MOTION_OPPOSITION = 48
    CROSS_SCALE_IDENTITY = 49
    BINOCULAR_DISPARITY = 50
    LINE_TERMINATION = 51
    # [STAGE 6 / R1-R3] measured relations a correspondence can grow along
    BOUNDARY_ATTACHMENT = 52    # host boundary -> a local feature on it
    BOUNDARY_SUCCESSOR = 53     # consecutive member peaks of one chain
    ILLUSORY_INDUCER = 54       # illusory contour -> each of its inducers
    # [PLACEMENT] source -> target, carrying WHERE the target sits in the
    # SOURCE's OWN frame.  Directed (the frame belongs to the source), and
    # distinct from ORIENTATION_CONTINUITY so the shipped matcher's edge term
    # (which is frozen this mission) never consumes it.
    SOURCE_FRAME_PLACEMENT = 55

    # [MISSION 36 / PART C] THE DENSE LAYER, JOINED TO THE SPARSE PLACES.
    #
    # `DENSE_IN_PLACE` is place -> dense node: the place OWNS the dense content it
    # covers, and the payload is that dense node's position in the PLACE's own
    # axial frame.  This is the edge that gives a place a degree: before the join
    # every one of a cell's 518 places sat at degree 0 because the placement vector
    # was written into the matcher payload only, never into the graph.
    #
    # `DENSE_PROXIMITY` is dense -> dense, between two dense nodes that share a
    # place, carrying the TARGET's position in the SOURCE's own frame (the same
    # convention as SOURCE_FRAME_PLACEMENT: the frame belongs to the source).
    # Both are new values at the end of the enum so no shipped ordering changes.
    DENSE_IN_PLACE = 56
    DENSE_PROXIMITY = 57


# --- from binder.py: edge-type registries ---
_UNDIRECTED_EDGE_TYPES_BASE: FrozenSet[EdgeType] = frozenset(
    {
        EdgeType.CO_ACTIVATION,
        EdgeType.CO_MOTION,
        EdgeType.PERIODICITY,
        EdgeType.DEGREE,
        EdgeType.CONTACT,
        EdgeType.SYNCHRONY,
        EdgeType.ORIENTATION_CONTINUITY,
        EdgeType.SURFACE_GROUPING,
        EdgeType.CURVATURE,
        EdgeType.CO_LOCATED,
        EdgeType.ORIENTATION_BEND,
        EdgeType.ORIENTATION_JUNCTION,
        # [PHASE B] B.11: CONTOUR_CONTINUITY (a chain is continuous with
        # its neighbour either way) and PART_CONTENT (content membership
        # is unordered). The other four higher-tier types are directed
        # containment/relation and are deliberately absent here.
        EdgeType.CONTOUR_CONTINUITY,
        EdgeType.REGION_CONTENT,
        # [V9 B.8] unordered relations: co-circular arc membership,
        # parallelism, and the co-located-channel link.
        EdgeType.COCIRCULAR,
        EdgeType.PARALLEL,
        EdgeType.SYMMETRY,
        EdgeType.CURVATURE_SIGN_CONTINUITY,
        EdgeType.AMODAL_LINK,
        EdgeType.SHARED_BOUNDARY,
        # [Pass 23] undirected among the new vocabulary
        EdgeType.TEXTURE_BOUNDARY_EDGE,
        EdgeType.RADIALITY,
        EdgeType.SPIRALITY,
        EdgeType.COLOR_OPPONENT_BORDER,
        EdgeType.LINE_TERMINATION,
        # [STAGE 6 / R2] a chain's member order is the chain former's choice
        # (a gauge), so "successor" has no direction of its own
        EdgeType.BOUNDARY_SUCCESSOR,
    }
)


class _UndirectedEdgeTypes(frozenset):
    """[U31] The undirected-edge set, category-aware under `in`.

    Before U31 the set held EdgeType members only, so `category in
    UNDIRECTED_EDGE_TYPES` was False for all 8 U30 categories and every
    category edge was treated as directed: CONTAINMENT/OCCLUSION (genuinely
    directed) were right by accident, and the other six lost their
    (min, max) canonicalisation, so one relation stored under both
    orientations scored as two different edges.

    `__contains__` answers a category from EDGE_CATEGORY_DIRECTED and every
    EdgeType from the plain frozenset, so legacy call sites are bit-identical
    without being touched.
    """

    __slots__ = ()

    def __contains__(self, edge_type) -> bool:
        if isinstance(edge_type, EdgeCategory):
            return edge_type not in EDGE_CATEGORY_DIRECTED
        return frozenset.__contains__(self, edge_type)


UNDIRECTED_EDGE_TYPES = _UndirectedEdgeTypes(_UNDIRECTED_EDGE_TYPES_BASE)


def is_undirected_edge(edge_type) -> bool:
    """[U31] Directedness of an EdgeType OR an EdgeCategory."""
    return edge_type in UNDIRECTED_EDGE_TYPES


REPRODUCIBLE_EDGE_TYPES: FrozenSet[EdgeType] = frozenset({
    EdgeType.CO_ACTIVATION,
    EdgeType.CO_MOTION,
    EdgeType.CONTRAST,
    EdgeType.PERSISTENCE,
    EdgeType.TOPOLOGY,
    EdgeType.DEGREE,
    EdgeType.CONTACT,
    EdgeType.ORIENTATION_CONTINUITY,
    EdgeType.SURFACE_GROUPING,
    EdgeType.CURVATURE,
    EdgeType.OCCLUSION,
    EdgeType.CO_LOCATED,
    EdgeType.ORIENTATION_BEND,
    EdgeType.ORIENTATION_JUNCTION,
    # [PHASE B] B.11: all six higher-tier types are added IMMEDIATELY —
    # they are structural containment relations, not onset transients.
    # Without membership, consolidator.prune_path strips them from ACTION
    # cores and the higher tier never reaches a crystallized concept.
    EdgeType.CONTOUR_CONTINUITY,
    EdgeType.JUNCTION_CONTOUR,
    EdgeType.CURVE_CONTAINMENT,
    EdgeType.PART_CONTAINMENT,
    EdgeType.REGION_CONTENT,
    EdgeType.CONTOUR_ORIENTATION,
    EdgeType.JUNCTION_ORIENTATION,
    # [V9 B.8] 29-32: geometric/relational structure, not onset
    # transients -- the same reasoning as the six higher-tier types.
    EdgeType.AMODAL_LINK,
    EdgeType.COCIRCULAR,
    EdgeType.PARALLEL,
    EdgeType.SYMMETRY,
    EdgeType.BORDER_OWNERSHIP_EDGE,
    EdgeType.CURVATURE_SIGN_CONTINUITY,
    EdgeType.SHARED_BOUNDARY,
    # [Pass 23] all 10 new types are reproducible
    EdgeType.CONCENTRICITY,
    EdgeType.TEXTURE_BOUNDARY_EDGE,
    EdgeType.SURFACE_FOLD,
    EdgeType.RADIALITY,
    EdgeType.SPIRALITY,
    EdgeType.COLOR_OPPONENT_BORDER,
    EdgeType.MOTION_OPPOSITION,
    EdgeType.CROSS_SCALE_IDENTITY,
    EdgeType.BINOCULAR_DISPARITY,
    EdgeType.LINE_TERMINATION,
    # [STAGE 6] structural: a feature's place on its boundary is geometry
    EdgeType.BOUNDARY_ATTACHMENT,
    EdgeType.BOUNDARY_SUCCESSOR,
    EdgeType.ILLUSORY_INDUCER,
})

HEBBIAN_BOOST_TYPES: FrozenSet[EdgeType] = frozenset({
    EdgeType.CO_ACTIVATION,
    EdgeType.CO_MOTION,
    EdgeType.CONTRAST,
    EdgeType.PERIODICITY,
    EdgeType.PERSISTENCE,
    EdgeType.TOPOLOGY,
    EdgeType.DEGREE,
    EdgeType.CONTACT,
    EdgeType.SYNCHRONY,
    EdgeType.ORIENTATION_CONTINUITY,
    EdgeType.SURFACE_GROUPING,
    EdgeType.CURVATURE,
    EdgeType.OCCLUSION,
    EdgeType.CO_LOCATED,
    EdgeType.ORIENTATION_BEND,
    EdgeType.ORIENTATION_JUNCTION,
    # [PHASE B] B.11: all six higher-tier types boost — they are
    # corroborated by the structure they describe, which is exactly the
    # evidence the Hebbian term is meant to reinforce.
    EdgeType.CONTOUR_CONTINUITY,
    EdgeType.JUNCTION_CONTOUR,
    EdgeType.CURVE_CONTAINMENT,
    EdgeType.PART_CONTAINMENT,
    EdgeType.REGION_CONTENT,
    EdgeType.CONTOUR_ORIENTATION,
    EdgeType.JUNCTION_ORIENTATION,
    # [V9 B.8] corroborated by the geometry they describe.
    EdgeType.AMODAL_LINK,
    EdgeType.COCIRCULAR,
    EdgeType.PARALLEL,
    EdgeType.SYMMETRY,
    EdgeType.BORDER_OWNERSHIP_EDGE,
    EdgeType.CURVATURE_SIGN_CONTINUITY,
    EdgeType.SHARED_BOUNDARY,
    # [Pass 23] geometrically corroborated
    EdgeType.CONCENTRICITY,
    EdgeType.TEXTURE_BOUNDARY_EDGE,
    EdgeType.SURFACE_FOLD,
    EdgeType.RADIALITY,
    EdgeType.SPIRALITY,
    EdgeType.COLOR_OPPONENT_BORDER,
    EdgeType.MOTION_OPPOSITION,
    EdgeType.CROSS_SCALE_IDENTITY,
    EdgeType.BINOCULAR_DISPARITY,
    EdgeType.LINE_TERMINATION,
    # [STAGE 6] corroborated by the geometry they describe
    EdgeType.BOUNDARY_ATTACHMENT,
    EdgeType.BOUNDARY_SUCCESSOR,
    EdgeType.ILLUSORY_INDUCER,
})


# --- from sensory_floor.py: typed signatures ---
_SIM_MODE = P.SIMILARITY_MODE

def _typed_signature_bytes(sig: "TypedSignature") -> bytes:
    if sig is None:
        # A detection carrying no signature at all (short/abstaining) serializes
        # as empty bytes; the decoder reads its length below.
        return serialize_bytes(b"")
    if sig.kind == "CANONICAL":
        parts = [
            serialize_int(0),
            serialize_bytes(sig.class_.encode()),
            serialize_bytes(sig.relation.encode()),
            serialize_tuple([serialize_float(f) for f in sig.quantized]),
        ]
        return serialize_tuple(parts)
    elif sig.kind == "OPAQUE":
        parts = [
            serialize_int(1),
            serialize_bytes(sig.type_tag.encode()),
            serialize_int(sig.hash_value),
        ]
        return serialize_tuple(parts)
    else:
        raise ValueError(f"Unknown sig kind: {sig.kind}")

@dataclass(frozen=True)
class TypedSignature:
    kind: str
    type_tag: str = ""
    hash_value: int = 0
    class_: str = ""
    relation: str = ""
    quantized: Tuple[float, ...] = ()
    # [POPULATION CODING] Graded activity vectors, one per declared axis (see
    # core/registries.POPULATION_AXES). Deliberately EXCLUDED from the byte
    # serialization / hash / equality: the quantized bins are the coarse INDEX
    # (node identity, edge extraction), while the population is the graded
    # truth the similarity reads. Empty => bins-only (all legacy signatures).
    population: Tuple[Tuple[float, ...], ...] = ()

    def __post_init__(self):
        b = _typed_signature_bytes(self)
        object.__setattr__(self, "_bytes_cache", b)
        object.__setattr__(self, "_hash_cache", hash_64_signed(b))

    @staticmethod
    def opaque(type_tag: str, hash_value: int) -> "TypedSignature":
        return TypedSignature(kind="OPAQUE", type_tag=type_tag, hash_value=hash_value)

    def __hash__(self) -> int:
        return self._hash_cache

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TypedSignature):
            return False
        if self.kind != other.kind:
            return False
        if self.kind == "CANONICAL":
            return (
                self.class_ == other.class_
                and self.relation == other.relation
                and self.quantized == other.quantized
            )
        return self.type_tag == other.type_tag and self.hash_value == other.hash_value

    def serialize(self) -> bytes:
        return self._bytes_cache

    def compatible(self, other) -> bool:
        """Structural compatibility (§A.6): CANONICAL signatures match on
        class, relation, and quantized arity regardless of values."""
        if self.kind == "CANONICAL" and getattr(other, "kind", None) == "CANONICAL":
            return (
                self.class_ == other.class_
                and self.relation == other.relation
                and len(self.quantized) == len(other.quantized)
            )
        return False

    def similarity(self, other, context: Any = None) -> float:
        """Phase A dispatcher: Gaussian (default) or legacy linear L1.

        SIMILARITY_MODE is snapshotted at import (see _SIM_MODE). Both
        branches preserve the §2.21.5 contract (OPAQUE hash equality,
        CANONICAL class/relation/arity gate, unregistered class → 0.0).
        """
        base = _SIMILARITY_IMPL(self, other, context=context)
        from core.graded_features import feature_similarity
        return feature_similarity(self, other, base)

# --- from sensory_floor.py: detections ---
_SIGMA_FALLBACK_RANGE0 = P.SIGMA_FALLBACK_FOR_RANGE0

_SIM_MODE = P.SIMILARITY_MODE

def _population_skipping_absent(self, other, axes):
    """Compare population axes named by slots, excluding missing readings.

    Returns None when there are no ABSENT markers, leaving the shipped path
    untouched. A comparison with no common measured axis returns zero.

    [MERGE FIX] The mechanism addresses a population axis BY ITS SLOT NAME.
    A class whose population axes are NOT slot-named therefore cannot be
    compared by it -- and the old code took the mechanism anyway (it is
    entered whenever ANY slot is ABSENT), found no addressable axis, and
    returned ZERO.  MEASURED: two IDENTICAL TEXTURE_RICH_12_5 signatures
    (whose axes are theta_marginal / sf_marginal / joint, while its 244
    slots are ac_peak_* / xchan_* / orient_conc / ...) scored 0.0 instead
    of 1.0, because contrast_energy is ABSENT for that window.

    The fix is the mechanism's own scope: it applies only to a class that
    HAS a slot-named population axis.  Otherwise it leaves the shipped path
    untouched (None), which is the correct answer for a class it cannot
    read.  A class whose axes ARE slot-named keeps the new behaviour: the
    absent readings are skipped, and a comparison with no common measured
    axis is zero.
    """
    qa, qb = self.quantized, other.quantized
    if not any(v == ABSENT for v in qa) and not any(v == ABSENT for v in qb):
        return None
    from core.slots import slot_names
    from core.population import axis_similarity_measured
    names = slot_names(self.class_)
    indices = {name: i for i, name in enumerate(names)}
    addressable = [i for i, axis in enumerate(axes) if axis.name in indices]
    if not addressable:
        # this class's population axes are not slot-named: the mechanism
        # cannot read it, so the shipped path stands
        return None
    total = weight = 0.0
    for i in addressable:
        axis = axes[i]
        idx = indices[axis.name]
        if idx >= len(qa) or idx >= len(qb):
            continue
        if qa[idx] == ABSENT or qb[idx] == ABSENT:
            continue
        if i >= len(self.population) or i >= len(other.population):
            continue
        va, vb = self.population[i], other.population[i]
        if len(va) != axis.n_bins or len(vb) != axis.n_bins:
            continue
        #: [M39B / item 2] an axis either side left FLAT is not measured here; it is skipped
        #: (`axis_similarity_measured` -> None), never scored as 0.0.  With nothing measured the
        #: helper returns None and the caller falls back to the bins, which is this module's
        #: convention for "no graded reading".
        got = axis_similarity_measured(va, vb)
        if got is None:
            continue
        total += axis.weight * got
        weight += axis.weight
    return total / weight if weight else None


def _similarity_gaussian(self, other, context: Any = None) -> float:
    other_kind = getattr(other, "kind", None)
    if self.kind == "OPAQUE" and other_kind == "OPAQUE":
        return 1.0 if self == other else 0.0
    if self.kind == "CANONICAL" and other_kind == "CANONICAL":
        if self.class_ != other.class_ or self.relation != other.relation:
            return 0.0
        # [POPULATION CODING] If both sides carry a graded population for this
        # class, similarity IS the chance-corrected overlap of the activity
        # vectors; the quantized bins below are only the fallback index.
        _pop_axes = get_population_axes(self.class_)
        _pa = self.population
        _pb = getattr(other, "population", ())
        if _pop_axes is not None and not _pa and not _pb:
            # [M17 / O5] the arm is on, the axes are registered, and neither side carries
            # the payload.  Counted, and refused when strict.
            import parameters as _P
            if bool(getattr(_P, "KP_GRADED_POPULATION", False)):
                record_population_payload_miss(self.class_)
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED):
            _without_absent = _population_skipping_absent(self, other, _pop_axes)
            if _without_absent is not None:
                return _without_absent
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED
                and len(_pa) == len(_pop_axes) == len(_pb)):
            #: [M39B / item 2] None means "no axis was measured on both sides": the graded
            #: reading is undefined here, so the bins below are the reading (they are the coarse
            #: index of the same content), rather than a 0.0 that would read as maximally distant.
            _strict = population_similarity(_pa, _pb, _pop_axes)
            if _strict is not None:
                return _strict
        # [P2] The layout may declare more graded axes than this writer
        # fills (the CONTOUR_PEAK end-stop magnitude, the PEAK_CHAIN
        # closure).  The strict comparison above would then return 0.0 (a
        # layout mismatch) and SILENTLY disable the graded comparison for
        # the class; the aligned comparison skips the axes neither side
        # carries instead, so the class keeps its graded reading and the
        # new axes start to contribute as soon as the writer fills them.
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED):
            _aligned = aligned_population_similarity(_pa, _pb, _pop_axes)
            if _aligned is not None and _aligned > 0.0:      # None = nothing measured
                return _aligned
        if len(self.quantized) != len(other.quantized):
            return 0.0
        # [O1] AN ABSENT SLOT IS NO INFORMATION, NOT A MEASUREMENT.  A slot
        # the writer could not measure carries the ABSENT marker; it
        # contributes neither distance nor weight, and the remaining slots
        # are re-normalised over the slots that WERE measured.  When every
        # slot is absent the comparison scores 0.0 -- the house convention
        # for a missing group ("absent is not zero").
        if all(a == ABSENT or b == ABSENT
               for a, b in zip(self.quantized, other.quantized)):
            return 0.0
        if self.quantized == other.quantized:
            return 1.0
        ranges = get_similarity_ranges(self.class_)
        if ranges is None or len(ranges) != len(self.quantized):
            return 0.0
        cycle_lengths = CIRCULAR_CYCLE_LENGTHS.get(self.class_)
        weights = get_slot_weights(self.class_, len(ranges), context=context)
        W_sum = float(sum(weights)) if weights else float(len(self.quantized))
        if W_sum <= 0.0:
            W_sum = float(len(self.quantized)) or 1.0

        absent = [i for i, (a, b) in enumerate(zip(self.quantized, other.quantized))
                  if a == ABSENT or b == ABSENT]

        total_sq = 0.0
        W_used = 0.0
        for i, (a, b) in enumerate(zip(self.quantized, other.quantized)):
            if a == ABSENT or b == ABSENT:
                continue
            d = abs(a - b)
            if cycle_lengths and i in cycle_lengths:
                n = cycle_lengths[i]
                d = min(d, n - d)
            # [O1] The class' OWN rule for this slot, when it has one
            # (core/slots.py).  The generic kernel no longer knows about
            # any individual class.
            override = class_slot_distance(self.class_, i, a, b, self, other)
            if override is not None:
                d = override
            if ranges[i] > 0.0:
                sigma = ranges[i] / 3.0
            else:
                sigma = _SIGMA_FALLBACK_RANGE0
            w = weights[i] if (weights and i < len(weights)) else 1.0
            if absent:
                # Re-normalise over the measured slots only.
                total_sq += w * (d / sigma) ** 2
                W_used += w
            else:
                total_sq += (w / W_sum) * (d / sigma) ** 2
        if absent:
            if W_used <= 0.0:
                return 0.0
            return math.exp(-total_sq / W_used)
        return math.exp(-total_sq)
    return 0.0

def _similarity_linear(self, other, context: Any = None) -> float:
    other_kind = getattr(other, "kind", None)
    if self.kind == "OPAQUE" and other_kind == "OPAQUE":
        return 1.0 if self == other else 0.0
    if self.kind == "CANONICAL" and other_kind == "CANONICAL":
        if self.class_ != other.class_ or self.relation != other.relation:
            return 0.0
        # [POPULATION CODING] See _similarity_gaussian: population overlap wins
        # when both sides carry one for this class; bins remain the index.
        _pop_axes = get_population_axes(self.class_)
        _pa = self.population
        _pb = getattr(other, "population", ())
        if _pop_axes is not None and not _pa and not _pb:
            # [M17 / O5] the arm is on, the axes are registered, and neither side carries
            # the payload.  Counted, and refused when strict.
            import parameters as _P
            if bool(getattr(_P, "KP_GRADED_POPULATION", False)):
                record_population_payload_miss(self.class_)
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED):
            _without_absent = _population_skipping_absent(self, other, _pop_axes)
            if _without_absent is not None:
                return _without_absent
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED
                and len(_pa) == len(_pop_axes) == len(_pb)):
            #: [M39B / item 2] undefined -> the bins are the reading (see _similarity_gaussian)
            _strict = population_similarity(_pa, _pb, _pop_axes)
            if _strict is not None:
                return _strict
        # [P2] The layout may declare more graded axes than this writer
        # fills (the CONTOUR_PEAK end-stop magnitude, the PEAK_CHAIN
        # closure).  The strict comparison above would then return 0.0 (a
        # layout mismatch) and SILENTLY disable the graded comparison for
        # the class; the aligned comparison skips the axes neither side
        # carries instead, so the class keeps its graded reading and the
        # new axes start to contribute as soon as the writer fills them.
        if (_pa and _pb and _pop_axes is not None
                and P.POPULATION_CODING_ENABLED):
            _aligned = aligned_population_similarity(_pa, _pb, _pop_axes)
            if _aligned is not None and _aligned > 0.0:      # None = nothing measured
                return _aligned
        if len(self.quantized) != len(other.quantized):
            return 0.0
        # [O1] An all-absent comparison carries no information: 0.0, the
        # house convention for a missing group.
        if all(a == ABSENT or b == ABSENT
               for a, b in zip(self.quantized, other.quantized)):
            return 0.0
        if self.quantized == other.quantized:
            return 1.0
        ranges = get_similarity_ranges(self.class_)
        if ranges is None or len(ranges) != len(self.quantized):
            return 0.0
        weights = get_slot_weights(self.class_, len(ranges), context=context)
        cycle_lengths = CIRCULAR_CYCLE_LENGTHS.get(self.class_)
        total_diff = 0.0
        total_weight = 0.0
        for i, (a, b) in enumerate(zip(self.quantized, other.quantized)):
            if a == ABSENT or b == ABSENT:
                continue
            d = abs(a - b)
            if cycle_lengths and i in cycle_lengths:
                n = cycle_lengths[i]
                d = min(d, n - d)
            # [O1] The class' OWN rule for this slot (core/slots.py).
            override = class_slot_distance(self.class_, i, a, b, self, other)
            if override is not None:
                d = override
            total_diff += weights[i] * d
            total_weight += weights[i] * ranges[i]
        if total_weight <= 0.0:
            return 0.0
        return max(0.0, 1.0 - total_diff / max(total_weight, EPSILON))
    return 0.0

_SIMILARITY_IMPL = (
    _similarity_gaussian if _SIM_MODE == "gaussian" else _similarity_linear
)

def _serialize_any(value: Any) -> bytes:
    if isinstance(value, bool):
        return serialize_int(int(value))
    if isinstance(value, int):
        return serialize_int(value)
    if isinstance(value, str):
        return serialize_bytes(value.encode())
    if isinstance(value, bytes):
        return serialize_bytes(value)
    if isinstance(value, float):
        return serialize_float(value)
    if isinstance(value, TypedSignature):
        return value.serialize()
    if isinstance(value, tuple):
        return serialize_tuple([_serialize_any(v) for v in value])
    if isinstance(value, (frozenset, set, list)):
        return serialize_set([_serialize_any(v) for v in value])
    raise TypeError(f"Unsupported detection value type: {type(value).__name__}")

def serialize_detection(det: "Detection") -> bytes:
    return serialize_tuple(
        [
            serialize_bytes(det.k.encode()),
            serialize_int(det.source_layer),
            serialize_int(det.scale),
            serialize_bytes(_typed_signature_bytes(det.sigma)),
            _serialize_any(det.alpha),
            serialize_float(det.z),
            serialize_int(det.t),
            _serialize_any(det.rho),
            serialize_int(det.substrate_hash),
        ]
    )

class Detection:
    """Frozen value object for lens/binder-emitted detections.

    Deliberately NOT a @dataclass. The dataclass decorator's interaction
    with class-body __hash__ / __eq__ has produced a tp_hash desync on
    Python 3.11.9 where hash(d) dispatches to a slot wrapper instead of
    the class-dict __hash__, silently bypassing the cached serialized
    hash. An explicit class with __slots__ guarantees the declared
    methods are the ones actually invoked by hash() and ==.
    """

    __slots__ = (
        "k",
        "source_layer",
        "scale",
        "sigma",
        "alpha",
        "z",
        "t",
        "rho",
        "substrate_hash",
        "_hash_cache",
        "_curv_profile",
        # [STAGE 6 / R1] a ContourFragment's own midpoint and chord direction.
        # Carried like `_curv_profile`: not part of the signature, the
        # equality or the hash, so the node is the same node.  Read by
        # perception/attachment.py.
        "_frag_mid",
        "_frag_tangent",
        "_frag_host_arc",
        # [MISSION 6] A detection's OWN measured place position, in pixels.
        #
        # The node position used to be looked up in the step map by
        # `d.alpha`, and for the tiling lenses that key is the REGION index,
        # so every node took the region CENTROID.  A lens that measures a
        # better position (the Gabor pixel anchor, the keypoint layer) had
        # nowhere to put it.  Carried like `_frag_mid`: not part of the
        # signature, equality or hash, so the node is the same node and a
        # dark flag cannot move a single default bit.
        "_place_pos",
        # [M60-C / C3] The ORDER-ALONG-CHAIN successor of a Contour landmark.
        #
        # A contour chain is the grouping BACKBONE; the identity lives in the
        # curvature landmarks ON it, and their ORDER along the chain is the one
        # relation that says "this landmark precedes that one". Without it the
        # binder can only relate contour pairs by proximity -- which is what
        # CURVATURE_SIGN_CONTINUITY turned out to be doing (see C3), because the
        # chirality gate it rests on is constant on this corpus and the gate
        # therefore passes for every pair within 2R.
        #
        # Held WITHOUT duplicate mass: the value is the tuple
        #     (member_ordinal, arc_offset_wavelengths, turn_radians, closed)
        # for the successor member, and the successor is derived from `rho`'s
        # own ordinals, so it adds ORDER and no new node. Carried like
        # `_curv_profile`: not part of the signature, equality or hash, so the
        # contour node is the same node and a dark flag moves no default bit.
        "_chain_successor",
    )

    def __init__(
        self,
        k: str,
        source_layer: int,
        scale: int,
        sigma: TypedSignature,
        alpha: Any,
        z: float,
        t: int,
        rho: Tuple[Tuple, ...],
        substrate_hash: int = 0,
    ):
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "source_layer", source_layer)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "substrate_hash", substrate_hash)
        object.__setattr__(self, "_curv_profile", None)
        object.__setattr__(self, "_frag_mid", None)
        object.__setattr__(self, "_frag_tangent", None)
        object.__setattr__(self, "_frag_host_arc", None)
        object.__setattr__(self, "_place_pos", None)
        object.__setattr__(self, "_chain_successor", None)
        object.__setattr__(
            self, "_hash_cache", hash_64_signed(serialize_detection(self))
        )

    def __setattr__(self, name, value):
        raise AttributeError(f"Detection is immutable; cannot set attribute {name!r}")

    def __delattr__(self, name):
        raise AttributeError(
            f"Detection is immutable; cannot delete attribute {name!r}"
        )

    def __hash__(self) -> int:
        return self._hash_cache

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Detection):
            return NotImplemented
        return (
            self.k == other.k
            and self.source_layer == other.source_layer
            and self.scale == other.scale
            and self.sigma == other.sigma
            and self.alpha == other.alpha
            and abs(self.z - other.z) < 1e-9
            and self.t == other.t
            and self.rho == other.rho
            and self.substrate_hash == other.substrate_hash
        )

    def __repr__(self) -> str:
        return (
            f"Detection(k={self.k!r}, source_layer={self.source_layer}, "
            f"scale={self.scale}, z={self.z}, t={self.t}, "
            f"substrate_hash={self.substrate_hash})"
        )


# [U30] The 8 physical edge categories -- the ontology ruling for the U30
# taxonomy migration. Coexist ADDITIVELY with the legacy EdgeType
# enumeration; nothing maps legacy names onto legacy semantics via this slot.
# See diagnostics/_u29_percept2_mergebook.md (tier classification) and
# diagnostics/_u30_inventory.md for the disposition of every legacy member.


class EdgeCategory(Enum):
    PROXIMITY = 1001
    CONTINUITY = 1002
    CONTAINMENT = 1003
    OCCLUSION = 1004
    JUNCTION = 1005
    SURFACE = 1006
    SHAPE = 1007
    MATERIAL = 1008


EDGE_CATEGORY_NAMES: frozenset = frozenset(x.name for x in EdgeCategory)

EDGE_CATEGORY_TIER: Dict[EdgeCategory, int] = {
    EdgeCategory.PROXIMITY: 0,
    EdgeCategory.CONTINUITY: 1,
    EdgeCategory.CONTAINMENT: 2,
    EdgeCategory.OCCLUSION: 2,
    EdgeCategory.JUNCTION: 1,
    EdgeCategory.SURFACE: 2,
    EdgeCategory.SHAPE: 3,
    EdgeCategory.MATERIAL: 3,
}

# Legacy-to-category disposition map (U30, post-rulings R1-R4 + A1-A5 --
# see diagnostics/_u30_inventory.md §Decisions).  This table is EVIDENCE, not
# wiring: it is the audit trail of the member population the migration has
# to satisfy.  BORDER_OWNERSHIP_EDGE is deliberately mapped to OCCLUSION
# (the two-sided / anti-phase case, R3(i)); the one-sided legacy
# BO-node -> owner-surface attachment routes to CONTAINMENT at the emitter
# (R3(ii)) and carries ownership_strength/side instead of the depth axes.
LEGACY_TO_CATEGORY = {
    EdgeType.OCCLUSION: EdgeCategory.OCCLUSION,             # depth order
    EdgeType.BORDER_OWNERSHIP_EDGE: EdgeCategory.OCCLUSION,  # R3(i) two-sided; one-sided -> CONTAINMENT at the emitter
    EdgeType.BINOCULAR_DISPARITY: EdgeCategory.OCCLUSION,   # A4 (dormant), depth order
    EdgeType.LINE_TERMINATION: EdgeCategory.OCCLUSION,      # A3, source_cue=line_termination
    EdgeType.BOUNDARY_ATTACHMENT: EdgeCategory.CONTAINMENT,  # [STAGE 6] a feature ON its boundary
    EdgeType.BOUNDARY_SUCCESSOR: EdgeCategory.CONTINUITY,    # [STAGE 6] next along the chain
    EdgeType.ILLUSORY_INDUCER: EdgeCategory.CONTINUITY,      # [STAGE 6] completion -> inducer
    EdgeType.MOTION_OPPOSITION: EdgeCategory.OCCLUSION,     # R3, source_cue=kinetic (dormant on static frames)
    EdgeType.CO_MOTION: EdgeCategory.SURFACE,               # R3, kinematic axis (dormant on static frames)
    EdgeType.ORIENTATION_CONTINUITY: EdgeCategory.CONTINUITY,
    EdgeType.CONTOUR_CONTINUITY: EdgeCategory.CONTINUITY,
    EdgeType.CURVATURE_SIGN_CONTINUITY: EdgeCategory.CONTINUITY,
    EdgeType.ORIENTATION_BEND: EdgeCategory.CONTINUITY,
    EdgeType.AMODAL_LINK: EdgeCategory.CONTINUITY,
    EdgeType.CURVATURE: EdgeCategory.CONTINUITY,            # A5 (was SHAPE)
    EdgeType.CO_LOCATED: EdgeCategory.PROXIMITY,
    EdgeType.CONTACT: EdgeCategory.PROXIMITY,
    EdgeType.TOPOLOGY: EdgeCategory.PROXIMITY,
    EdgeType.DEGREE: EdgeCategory.PROXIMITY,
    EdgeType.CROSS_SCALE_IDENTITY: EdgeCategory.PROXIMITY,
    EdgeType.JUNCTION_CONTOUR: EdgeCategory.CONTAINMENT,    # A1 (was JUNCTION)
    EdgeType.JUNCTION_ORIENTATION: EdgeCategory.CONTAINMENT,  # A1 (was JUNCTION)
    EdgeType.ORIENTATION_JUNCTION: EdgeCategory.JUNCTION,   # the only JUNCTION emitter
    EdgeType.SURFACE_GROUPING: EdgeCategory.SURFACE,
    EdgeType.SHARED_BOUNDARY: EdgeCategory.SURFACE,
    EdgeType.SURFACE_FOLD: EdgeCategory.SURFACE,
    EdgeType.CURVE_CONTAINMENT: EdgeCategory.CONTAINMENT,
    EdgeType.PART_CONTAINMENT: EdgeCategory.CONTAINMENT,
    EdgeType.REGION_CONTENT: EdgeCategory.CONTAINMENT,
    EdgeType.CONTOUR_ORIENTATION: EdgeCategory.CONTAINMENT,
    EdgeType.PARALLEL: EdgeCategory.SHAPE,
    EdgeType.SYMMETRY: EdgeCategory.SHAPE,
    EdgeType.COCIRCULAR: EdgeCategory.SHAPE,
    EdgeType.CONCENTRICITY: EdgeCategory.SHAPE,
    EdgeType.RADIALITY: EdgeCategory.SHAPE,
    EdgeType.SPIRALITY: EdgeCategory.SHAPE,
    EdgeType.TEXTURE_BOUNDARY_EDGE: EdgeCategory.MATERIAL,
    EdgeType.COLOR_OPPONENT_BORDER: EdgeCategory.MATERIAL,
    # Activation/temporal members (R1) are intentionally absent: their
    # emission is OFF and their reader paths are DELETED in Phase 3; the
    # members are deleted at Phase 4.
}

#: [U30] v2 category directedness.  CONTAINMENT (whole -> part) and
#: OCCLUSION (near -> far / figure -> ground) are DIRECTED.  The other six
#: canonicalize (min_id, max_id) at the merge step, which is also what
#: makes cross-channel contributions to one (src, dst, category) merge into
#: a single edge.
EDGE_CATEGORY_DIRECTED = frozenset({
    EdgeCategory.CONTAINMENT,
    EdgeCategory.OCCLUSION,
})
