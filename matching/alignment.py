"""matching/alignment.py -- global-consistency graph alignment.

The correspondence layer of the fuzzy graded matcher (Phase 5).

Given two node sets, a node-similarity function (the *population-overlap*
similarity produced by ``TypedSignature.similarity``) and the typed edge sets,
this module produces a bijective correspondence that maximises not just local
node similarity but GLOBAL CONSISTENCY: neighbouring nodes that are connected in
one graph are preferred to map onto neighbouring connected nodes in the other
(systematicity). It is seeded from the existing approximate Hungarian
(``_max_weight_bipartite_matching``) and refined by bounded fixed-point
re-assignment plus a coupled swap search.

Decisions (mine, stated so they can be audited):

* **THE JOINT OBJECTIVE.** A pair (u, v) is worth

      q(u, v) = sim(u, v) · (1 − β) + β · rel(u, v)

  -- the APPEARANCE term and the STRUCTURE term are ADDITIVE, so a relation
  that agrees can outbid a better-looking but unconnected candidate, and both
  terms stay inside [0, 1].  The old matrix was ``sim · (1 − β + β · rel)``,
  which MULTIPLIED the structure into the appearance: a pair whose relations
  all contradicted could never beat an unrelated pair, so the relations could
  not change WHO PAIRS -- only how much a pair already chosen was worth.

* **NO EVIDENCE IS NOT PERFECT AGREEMENT.** A node with no relations has NO
  relational support: ``rel`` is 0.0, not 1.0.  Under the old reading the
  ABSENCE of structure was worth 1.82x the PRESENCE of a tenth of it, and
  58 % of the frame nodes are degree-0, so this was the common case.

* **THE CANDIDATE IS EVALUATED IN THE WORLD IT INDUCES.** A pair is scored
  against the mapping it would produce -- with the partner it displaces
  released -- not against the previous round's frozen map.  The frozen map
  made a wrong pair look *better* than the right one (the right pair's
  partner still pointed at the right pair's own image, so the relation it
  should have preserved was looked for as a self-loop).

* **COUPLED MOVES.** The assignment is one-to-one on NODES; the relations
  are decided with it.  After every sweep the mapping is offered the coupled
  swap of every relation's endpoints, accepted only on a strict increase of
  the joint objective.  A swap is the only move that can change WHO PAIRS
  for a pair of coupled nodes.

* **MONOTONIC, AND THE BEST IS RETURNED.** A round that does not improve the
  joint objective is not accepted, a repeated mapping ends the search, and
  the best mapping seen is the one returned.

* **EXPLICIT UNMATCHED COST.** A pair is only ever matched when its NET
  SURPLUS over the price of leaving both nodes unmatched is positive
  (``max(0, q − unmatched_cost)``).  The assignment therefore maximises what
  is actually gained, not the gross quality: two mediocre pairs can no
  longer outbid one good one.

* **SYMMETRIC COVERAGE.** Coverage is the Dice overlap ``2|M| / (|A|+|B|)``,
  so a mapping that explains both sides is rewarded and a mapping that covers
  one side by leaving the other entirely unmatched is not. Forward/backward
  edge coverage are reported separately and CONJUNCTED (min), never averaged.

* **SYSTEMATICITY.** The conjunctive (min) fraction of typed edges preserved in
  each direction. Min, not mean: a clean A side must not compensate a
  contradicted B side.

* **DETERMINISM.** Every iteration sorts its inputs; ties break on
  ``(weight desc, row asc, col asc)``; the returned mapping is a sorted dict.

Pure, stateless, budgeted, no randomness.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from core.types import UNDIRECTED_EDGE_TYPES
from matching.structural_similarity import (
    _max_weight_bipartite_matching,
    _t_junction_near_nodes,
    _tj_spatial_index,
)
import parameters as P


class _S6SwapShareLimit(Exception):
    """Internal signal: the dedicated S6 swap-pass relation-evaluation share is spent."""


class _S6SwapPairLimit(Exception):
    """Internal signal: the absolute alignment pair-evaluation budget is spent mid-swap."""

#: (u, v) -> similarity in [0, 1]. 0.0 means "not comparable".
SimFn = Callable[[int, int], float]
#: node -> list of (neighbour, edge_type, outward). `outward` True when the
#: node is the edge's source.
Incidence = Dict[int, List[Tuple[int, object, bool]]]
Edge = Tuple[int, int, object]
#: the tolerance of an objective comparison.  Below it a move is not a move.
_EPS = 1e-12
#: how many times the final pruning may re-read the relations it pruned by.
_PRUNE_PASSES = 8


#: [M60 / PART 5] what the correspondence layer decided, for the run to report.
#: Nothing in the scored path reads this; it exists so "flag ON changes a real alignment"
#: is a measured claim rather than an assertion.
_CORRESPONDENCE_STATS: Dict[str, int] = {"rows": 0, "abstained": 0, "committed": 0,
                                         "changed": 0}

def correspondence_stats() -> Dict[str, int]:
    return dict(_CORRESPONDENCE_STATS)

def reset_correspondence_stats() -> None:
    for _k in _CORRESPONDENCE_STATS:
        _CORRESPONDENCE_STATS[_k] = 0


@dataclass(frozen=True)
class Alignment:
    """Result of a global-consistency alignment.

    mapping      : A-node -> B-node, sorted by A-node for determinism.
    quality      : A-node -> final pair quality in [0, 1]
                   (= sim·(1−β) + β·rel).
    systematicity: conjunctive typed-edge preservation, in [0, 1].
    fwd_edge_cov : fraction of A edges preserved in B, in [0, 1].
    bwd_edge_cov : fraction of B edges preserved in A, in [0, 1].
    node_coverage: symmetric Dice 2|M| / (|A|+|B|), in [0, 1].
    unmatched_a  : sorted A nodes left unmatched.
    unmatched_b  : sorted B nodes left unmatched.
    rounds_used  : refinement sweeps actually performed.
    budget_exhausted: True when the pair-evaluation budget stopped refinement.
    """
    mapping: Dict[int, int]
    quality: Dict[int, float]
    systematicity: float
    fwd_edge_cov: float
    bwd_edge_cov: float
    node_coverage: float
    unmatched_a: Tuple[int, ...] = ()
    unmatched_b: Tuple[int, ...] = ()
    rounds_used: int = 0
    budget_exhausted: bool = False
    #: Stage 6: number of swap-candidate evaluations, separate from relational pair_evals.
    #: [M66 / B8 + C1] Counts only relational-agreement COMPUTATIONS made inside swap
    #: deltas (cache misses); a cache hit is not an evaluation.  `pair_evals` keeps the
    #: shipped cumulative semantics (every `_rel` question, hits included).
    swap_evals: int = 0
    #: [M66 / C1] every `_rel` call made inside the swap phase, cache hits included, so
    #: a test can pin `swap_evals <= swap_rel_calls` (strict when the cache hit).
    swap_rel_calls: int = 0
    #: [M66 / C2] the alignment's final cumulative pair_evals (the S5 budget counter).
    pair_evals: int = 0
    #: [M61 / STEP 5b] the A-nodes the CORRESPONDENCE LAYER ABSTAINED on.  An abstention is the
    #: ABSENCE OF A MEASUREMENT, not evidence about the object: the scoring charge for these
    #: nodes is decided by `MATCH_CORRESPONDENCE_CHARGE` and, under `exclude`, they leave the
    #: numerator AND the denominator.  Empty with the layer off, so the shipped path is untouched.
    abstained_nodes: Tuple[int, ...] = ()
    #: [M61 / STEP 5d] A-nodes whose row was DISTINCT but WEAK and was kept: in the mapping at ZERO
    #: node credit, with their incident edges measured.  Distinct from `abstained_nodes` -- a row
    #: is one or the other, never both.
    kept_distinct_nodes: Tuple[int, ...] = ()
    #: [M66 / Step 1] swap-share diagnostics, exported on the Alignment (and, from
    #: `align_channel`, onto every DEV row).  `swap_capped` is True ONLY when the swap
    #: SHARE cap truncated the search -- the S5 `pair_evals >= swap_cap` break or the
    #: S6 `_S6SwapShareLimit` -- never for a plain `max_pair_evals` exhaustion (that
    #: is `budget_exhausted`).  `swap_cand_total` counts the candidates OFFERED
    #: (summed per sweep, `_swap_candidates(mp)` recomputed inside every sweep),
    #: `swap_cand_evaluated` the candidates whose delta was actually computed.
    swap_capped: bool = False
    swap_cand_total: int = 0
    swap_cand_evaluated: int = 0
    #: [M66 / Step 1] the (u1, u2) of each EVALUATED candidate, in evaluation order --
    #: the prefix a binding share cap kept.  Recorded under the S6 counter only (the
    #: capped path a quartile-coverage test audits); the all-OFF path pays nothing
    #: for it, so production rows keep the three counters above and this stays ().
    swap_cand_evaluated_ids: Tuple[Tuple[int, int], ...] = ()

    def edge_coverage(self) -> float:
        """The CONJUNCTIVE edge coverage: the MIN of the two directions.

        A mean let a clean A side compensate a contradicted B side, and the
        MEAN of two 1.0s is 1.0 -- so an alignment that preserved NOTHING
        read as FULL coverage.  The codebase's own convention (the
        systematicity term, and the docstrings here and in
        ``matching/fuzzy.py``) is the conjunction: min, not mean.
        """
        return min(self.fwd_edge_cov, self.bwd_edge_cov)


class _Incidence(dict):
    """The incidence map, plus the geometry the occlusion credit needs.

    ``matching/structural_similarity.py`` reads an unmapped partner as an
    OCCLUSION (a T-junction near either end) and pays the partial credit.
    The aligner had no access to the geometry, so it paid nothing and an
    occluded relation read as a contradiction.  The incidence therefore
    carries the anchors and the junctions of its side.
    """

    __slots__ = ("anchors", "junctions", "tj_index", "classes")

    def __init__(self, *args, anchors=None, junctions=None, tj_index=None,
                 classes=None):
        super().__init__(*args)
        self.anchors = anchors or {}
        self.junctions = junctions or ()
        self.tj_index = tj_index
        #: endpoint pair -> the schema classes of the relations that span it
        #: ([A9] the compatibility layer)
        self.classes = classes or {}


def _edge_sort_key(t: Edge) -> Tuple:
    """The canonical order of a typed edge: endpoints, then the edge type.

    The edge type is ordered by ``(is_enum, value, name)`` so that an
    ``EdgeType`` enum member and a U30 CATEGORY STRING have a TOTAL order.
    The old key was ``getattr(t[2], "value", 0)``, which collapsed every
    category string to 0 and so left the order of two same-endpoint edges
    of different categories to the sort's own stability.
    """
    et = t[2]
    value = getattr(et, "value", None)
    if value is not None:
        return (min(t[0], t[1]), max(t[0], t[1]), 0, float(value),
                str(getattr(et, "name", "")), t[0], t[1])
    return (min(t[0], t[1]), max(t[0], t[1]), 1, 0.0, str(et), t[0], t[1])


def build_incidence(
    edges: Iterable[Edge],
    anchors: Optional[Dict[int, Sequence[float]]] = None,
    junctions: Sequence[Any] = (),
) -> Incidence:
    """node -> [(neighbour, et, outward)] from a typed edge iterable.

    [A10] The incidence is CANONICAL: an undirected relation appears ONCE
    per endpoint pair -- its two directions are one relation -- and a
    self-loop appears ONCE at its node.  The old code appended a self-loop
    twice and appended BOTH orientations of an undirected relation, so a
    node was charged twice for one relation while ``_edge_indexes``
    (which canonicalises into a set) could match it only once: the
    denominator of the agreement was inflated relative to the number of
    relations that could be matched at all.

    An undirected relation is oriented canonically (low id -> high id) on
    BOTH sides, so the two graphs are read the same way and the edge
    similarity of an undirected pair never sees a reversed endpoint order.
    """
    radius = float(getattr(P, "T_JUNCTION_RADIUS", 0.0) or 0.0)
    inc = _Incidence(
        anchors=anchors,
        junctions=tuple(junctions or ()),
        tj_index=_tj_spatial_index(tuple(junctions or ()), radius),
        classes=_pair_class_index(edges),
    )
    seen_undirected: Set[Tuple[int, int, object]] = set()
    for e in sorted(edges, key=_edge_sort_key):
        s, d, et = e
        if s == d:
            # a self-loop is ONE relation
            inc.setdefault(s, []).append((d, et, True))
            continue
        if _is_undirected(et):
            lo, hi = (s, d) if s < d else (d, s)
            if (lo, hi, et) in seen_undirected:
                continue
            seen_undirected.add((lo, hi, et))
            inc.setdefault(lo, []).append((hi, et, True))
            inc.setdefault(hi, []).append((lo, et, False))
            continue
        inc.setdefault(s, []).append((d, et, True))
        inc.setdefault(d, []).append((s, et, False))
    return inc


def _edge_indexes(edges: Iterable[Edge]) -> Tuple[Set[Edge], Set[Edge]]:
    directed: Set[Edge] = set()
    undirected: Set[Edge] = set()
    for s, d, et in edges:
        if _is_undirected(et):
            undirected.add((min(s, d), max(s, d), et))
        else:
            directed.add((s, d, et))
    return directed, undirected


#: The schema classes each edge type may be matched by.  The lookup is a
#: pure function of the type, so the cache cannot change an answer.
_COMPAT_CLASSES: Dict[str, frozenset] = {}
#: [MISSION 12 / step 1] Two memos that turn two of the hottest pure calls in the
#: aligner into dict lookups.  Measured with cProfile on one synthetic pair:
#: `_compatible_classes` was called 2.36 M times (5.5 s) and the custom
#: `UNDIRECTED_EDGE_TYPES.__contains__` 4.7 M times (6.6 s) -- both pure functions of
#: the edge type, which the schema fixes at import.  Caching them changes no value.
_COMPAT_BY_TYPE: Dict[object, frozenset] = {}
#: [M37 / Part 3] the empty pair-set a per-type index misses on (one object, not one per lookup).
_EMPTY_PAIRS: frozenset = frozenset()
_REL_CACHE_ON = __import__("os").environ.get("M12_REL_CACHE", "1") != "0"
_UNDIRECTED_BY_TYPE: Dict[object, bool] = {}
_UNDIRECTED_BY_ID: Dict[int, Tuple[bool, object]] = {}
import enum as _enum_mod
_ENUM_TYPES: Tuple[type, ...] = (_enum_mod.Enum,)


def _is_undirected(et: object) -> bool:
    """`et in UNDIRECTED_EDGE_TYPES`, memoised per edge type (pure lookup).

    [M43 / 1d] MEASURED HOT SPOT: 8.9 million calls and 3.9 s of a 47.6 s profile of one pair,
    3.7 s of it in `enum.__hash__` -- the memo is keyed on the member, so even a HIT hashes an
    enum member.  An `Enum` member is a singleton that the class holds forever, so its `id` is a
    stable key; the value is cached under the id and the member itself is kept in the value, so the
    id cannot be recycled while the entry lives.  A non-Element type keeps the old key.
    """
    try:
        return _UNDIRECTED_BY_TYPE[et]
    except (KeyError, TypeError):
        pass
    v = bool(et in UNDIRECTED_EDGE_TYPES)
    try:
        _UNDIRECTED_BY_TYPE[et] = v
    except TypeError:
        pass
    return v


def _undirected_of(et: object) -> bool:
    """[M43 / 1d] `_is_undirected` with an id-keyed hit path for Enum members."""
    if _ENUM_TYPES and isinstance(et, _ENUM_TYPES):
        key = id(et)
        hit = _UNDIRECTED_BY_ID.get(key)
        if hit is not None:
            return hit[0]
        v = bool(et in UNDIRECTED_EDGE_TYPES)
        _UNDIRECTED_BY_ID[key] = (v, et)
        return v
    return _is_undirected(et)


def _edge_class_name(et: object) -> str:
    """The schema class of an edge type: ``EDGE_`` + the type's name."""
    name = getattr(et, "name", None) or str(et)
    return name if name.startswith("EDGE_") else "EDGE_" + name


def _compatible_classes(et: object) -> frozenset:
    """The schema classes a relation of this type may be matched by.

    [A9] THE COMPATIBILITY LAYER WAS UNREACHABLE FROM THE LIVE ALIGNER.
    The aligner compared the edge types for EQUALITY, so an
    ORIENTATION_CONTINUITY relation could never be preserved by a
    CONTOUR_CONTINUITY one -- the very relations the polymorphic machinery
    exists for, and the reason ``core.schema.get_compatible_types`` exists
    at all.  An unknown class is compatible only with itself, so the
    behaviour is unchanged for every type outside a declared family.
    """
    try:
        return _COMPAT_BY_TYPE[et]
    except (KeyError, TypeError):
        pass
    cls = _edge_class_name(et)
    got = _COMPAT_CLASSES.get(cls)
    if got is None:
        from core.schema import get_compatible_types
        got = frozenset(get_compatible_types(cls))
        _COMPAT_CLASSES[cls] = got
    try:
        _COMPAT_BY_TYPE[et] = got
    except TypeError:
        pass
    return got


def _pair_class_index(edges: Iterable[Edge]) -> Dict[Tuple[int, int], Set[str]]:
    """Endpoint pair -> the schema classes of the relations that span it.

    The key is the canonical pair for an undirected relation and the
    directed pair otherwise, so a DIRECTED relation is only ever matched by
    a relation pointing the same way.
    """
    out: Dict[Tuple[int, int], Set[str]] = {}
    for (s, d, et) in edges:
        key = (min(s, d), max(s, d)) if et in UNDIRECTED_EDGE_TYPES else (s, d)
        out.setdefault(key, set()).add(_edge_class_name(et))
    return out


def _preserved_edge(
    a_src: int, a_dst: int, et: object,
    mapping: Dict[int, int],
    b_dir: Set[Edge], b_und: Set[Edge],
    b_classes: Optional[Dict[Tuple[int, int], Set[str]]] = None,
) -> bool:
    b_src = mapping.get(a_src)
    b_dst = mapping.get(a_dst)
    if b_src is None or b_dst is None:
        return False
    if _is_undirected(et):
        lo, hi = (b_src, b_dst) if b_src < b_dst else (b_dst, b_src)
        if (lo, hi, et) in b_und:
            return True
        # [A9] a relation of a COMPATIBLE class preserves it too
        if b_classes:
            return bool(_compatible_classes(et) & b_classes.get((lo, hi), frozenset()))
        return False
    if (b_src, b_dst, et) in b_dir:
        return True
    if b_classes:
        return bool(_compatible_classes(et) & b_classes.get((b_src, b_dst),
                                                            frozenset()))
    return False


def systematicity(
    mapping: Dict[int, int],
    edges_a: Sequence[Edge],
    edges_b: Sequence[Edge],
) -> Tuple[float, float, float]:
    """Return (conjunctive, forward, backward) typed-edge preservation.

    conjunctive = min(forward, backward), with an edgeless side read as 1.0
    (vacuous), matching the codebase's conjunction convention.

    [A10] The denominators are the CANONICAL relation counts (the same
    sets the edge index matches against), not the raw edge-list lengths: an
    undirected relation stored under both orientations is ONE relation, and
    a raw length counted it twice while only one match was possible.
    """
    a_dir, a_und = _edge_indexes(edges_a)
    b_dir, b_und = _edge_indexes(edges_b)
    # [A9] the schema classes each side carries at every endpoint pair, so a
    # relation of a COMPATIBLE class can preserve a relation.
    a_classes = _pair_class_index(edges_a)
    b_classes = _pair_class_index(edges_b)
    rev = {v: u for u, v in mapping.items()}

    n_a = len(a_dir) + len(a_und)
    n_b = len(b_dir) + len(b_und)
    both_empty = (n_a == 0 and n_b == 0)
    if not both_empty and (n_a == 0 or n_b == 0):
        return 0.0, 0.0, 0.0
    if both_empty:
        return 1.0, 1.0, 1.0

    fwd = 0
    for (s, d, et) in a_dir:
        if _preserved_edge(s, d, et, mapping, b_dir, b_und, b_classes):
            fwd += 1
    for (lo, hi, et) in a_und:
        if _preserved_edge(lo, hi, et, mapping, b_dir, b_und, b_classes):
            fwd += 1
    fwd = fwd / float(n_a)

    bwd = 0
    for (s, d, et) in b_dir:
        if _preserved_edge(s, d, et, rev, a_dir, a_und, a_classes):
            bwd += 1
    for (lo, hi, et) in b_und:
        if _preserved_edge(lo, hi, et, rev, a_dir, a_und, a_classes):
            bwd += 1
    bwd = bwd / float(n_b)
    return min(fwd, bwd), fwd, bwd


def _relational_agreement(
    u: int,
    v: int,
    mapping: Dict[int, int],
    inc_a: Incidence,
    inc_b: Incidence,
    b_dir: Set[Edge],
    b_und: Set[Edge],
    a_dir: Set[Edge],
    a_und: Set[Edge],
    rev: Dict[int, int],
    edge_similarity=None,
    *,
    checkable: bool = False,
    candidate: Optional[Tuple[int, int]] = None,
    edge_weight_fn=None,
    edge_weight_fn_b=None,
    pre_a: Optional[Dict[int, Tuple]] = None,
    pre_b: Optional[Dict[int, Tuple]] = None,
    idx: Optional[Tuple] = None,
) -> float:
    """Conjunctive mapped-context preservation for pair (u, v).

    Fraction of u's typed relations whose images under `mapping` exist at v,
    min the same from v's side.

    [A1] A node with NO relations has NO relational support: that side reads
    0.0, not 1.0.  The old reading made the ABSENCE of structure worth more
    than the PRESENCE of it: with ``w = sim·(1−β+β·rel)`` at β=0.5 an
    isolated pair scored ``sim`` while a pair preserving a tenth of its
    relations scored ``0.55·sim`` -- a 1.82x reward for having no structure
    at all, on a corpus where 58 % of the frame nodes are degree-0.

    [A4] `checkable` selects the DENOMINATOR.  With it OFF (the default) the
    denominator is EVERY relation of the side, so an unmapped neighbour
    costs the side it is on -- the symmetry the pins fix.  With it ON the
    denominator is only the CHECKABLE mass: the relations whose partner IS
    mapped (plus the relations whose partner is unmapped but OCCLUDED, which
    are explained rather than unknown).  A pair is then scored on the
    evidence it can actually be checked against instead of being diluted by
    relations that are not mapped yet -- which is what left the early
    rounds with no gradient to climb.

    [A5] An unmapped partner is not automatically a contradiction: when a
    T-junction lies near either end of the relation, the relation is
    OCCLUDED and earns the partial occlusion credit, exactly as
    ``matching/structural_similarity.py`` reads it.

    [A2] `candidate` is the pair being EVALUATED.  The relation evidence is
    read in the world that pair induces: the candidate's own image is the
    candidate's partner, and the node the candidate DISPLACES is released
    (its own image is then unknown, so it earns nothing).  Reading the
    evidence against the previous round's frozen map made a wrong pair look
    better than the right one: the right pair's partner still pointed at the
    right pair's own image, so the relation it should have preserved was
    looked for as a self-loop and came back absent.
    """
    unmapped_credit = float(getattr(P, "MATCH_ALIGN_UNMAPPED_CREDIT", 0.0))
    occlusion_credit = float(getattr(P, "PARTIAL_OCCLUSION_CREDIT", 0.0))
    # [PART 4] weight-aware counting: when enabled, each matched edge's
    # contribution is scaled by its graded weight (edge_weight_fn), and the
    # denominator accumulates the weight instead of a unit count.  Old graphs
    # without weights default to 1.0, so this reduces to the old behaviour.
    use_weight = bool(getattr(P, "EDGE_MATCH_USE_CONFIDENCE", False)) and edge_weight_fn is not None

    # [M65 / S5 Step 2] the weight is 1.0 whenever EDGE_MATCH_USE_CONFIDENCE is off (the
    # shipped configuration): the `_ew` wrapper was called ~43 M times returning the literal.
    # The same expression is inlined at its call sites; values and evaluation order identical.
    _uw = use_weight
    _ewf = edge_weight_fn
    #: [M66 / A2] The B-SIDE weight function.  When present (Stage 6), the v-side walk
    #: reads GRAPH B's own learned edge weights at B's node ids -- the shipped single fn
    #: is bound to graph A, so the old code evaluated A's edge_params at B's ids (a
    #: value decided by accidental node-id collisions) in the denominator while the
    #: numerator used A ids: numerator and denominator keyed on different graphs.  With
    #: fn present both numerators also take the min(w_a, w_b) pair rule `channel_score`
    #: reports (A3).  None keeps the shipped single-fn behaviour bit-identical (S5).
    _ewfb = edge_weight_fn_b if _uw else None
    _fsum = math.fsum
    _tjn = _t_junction_near_nodes
    _empty = _EMPTY_PAIRS
    _mget = mapping.get
    _rget = rev.get

    anchors_a = getattr(inc_a, "anchors", None) or {}
    anchors_b = getattr(inc_b, "anchors", None) or {}
    junc_a = getattr(inc_a, "junctions", None) or ()
    junc_b = getattr(inc_b, "junctions", None) or ()
    tj_a = getattr(inc_a, "tj_index", None)
    tj_b = getattr(inc_b, "tj_index", None)
    # [A9] the schema classes each side carries at every endpoint pair
    a_classes = getattr(inc_a, "classes", None) or {}
    b_classes = getattr(inc_b, "classes", None) or {}

    cand_u = cand_v = None
    if candidate is not None:
        cand_u, cand_v = candidate

    # [M37 / Part 3] THE RELATIONS ARE READ, NOT REBUILT.  `pre_a`/`pre_b` carry each node's
    # relations with the undirected test ALREADY APPLIED -- one tuple per relation, built once per
    # alignment call by the caller (see `global_consistency_alignment`).  It is the same data the
    # function used to fetch from the incidence and re-test per call: 1.7 M `_undirected_of` lookups
    # and 0.8 M incidence reads per pair.  When the caller passes nothing (the structural-similarity
    # reader), the old path is taken unchanged.
    # [M37 / Part 3] THE RELATIONS ARE INDEXED BY TYPE, ONCE PER PAIR.  `(lo, hi, et) in b_und`
    # hashes the edge type on every check -- 10.4 M enum hashes per pair, measured -- where
    # `(lo, hi) in by_type[et]` hashes two integers.  The four sets are a pure re-indexing of the
    # ones the function is handed, so a hit means the same thing; when the caller passes no index
    # (the structural-similarity reader) the tuple form is used unchanged.
    if idx is not None:
        _a_dir_t, _a_und_t, _b_dir_t, _b_und_t = idx
    else:
        _a_dir_t = _a_und_t = _b_dir_t = _b_und_t = None
    edges_u = (pre_a.get(u) if pre_a is not None else None) or inc_a.get(u)
    edges_v = (pre_b.get(v) if pre_b is not None else None) or inc_b.get(v)
    # [M37 / Part 3] THE TWO DEGREE-0 SHORT CIRCUITS.  [A1] says a side with no relations reads
    # 0.0, and the answer is `min(agree_u, agree_v)`: when EITHER side has nothing to check the
    # answer is 0.0 whatever the other side says, so the other side is never walked.  On this
    # corpus 58% of the frame nodes are degree-0, and the v side is the longer of the two walks
    # whenever v is the better connected node.
    if not edges_u or not edges_v:
        return 0.0
    _neg = False
    _ag = anchors_a.get
    _bg = anchors_b.get
    _has_ja = bool(junc_a)
    _has_jb = bool(junc_b)
    _bcget = b_classes.get
    _acget = a_classes.get
    if edges_u:
        terms = []
        _append = terms.append
        denominator = 0
        for _rel_u in edges_u:
            # [M65 / S5 Step 2] the precomputed relation is a 6-tuple carrying the RESOLVED
            # per-type endpoint set from the other side's index (built once per alignment by
            # `global_consistency_alignment`), so the hot loop hashes no edge type and does no
            # dict.get per relation.  A 5-/3-tuple (direct callers and the structural-similarity
            # reader) takes the unpack fallback below, bit-identical to the old code.
            try:
                w, et, outward, und, compat, _rset = _rel_u
            except ValueError:
                w, et, outward = _rel_u[0], _rel_u[1], _rel_u[2]
                # [M37 / Part 3] ONE undirected test per relation.
                und = _rel_u[3] if len(_rel_u) > 3 else _undirected_of(et)
                compat = _rel_u[4] if len(_rel_u) > 4 else _compatible_classes(et)
                _rset = None
            mw = _mget(w)
            if cand_u is not None:
                if w == cand_u:
                    # the candidate's own relation: its partner IS the
                    # candidate's image
                    mw = cand_v
                elif mw == cand_v:
                    # w is the node the candidate DISPLACES: under the
                    # candidate its image is unknown
                    mw = None
            if mw is None:
                # [A5] an unmapped partner is not a contradiction when the
                # relation is occluded by a T-junction.
                # [D11] T-junction credit and denominator weighted by _ew on BOTH sides.
                _w_edge_u = float(_ewf(u, w, et)) if _uw else 1.0
                if _has_ja and _tjn(_ag(u), _ag(w), junc_a, index=tj_a):
                    _append(_w_edge_u * occlusion_credit)
                    denominator += _w_edge_u
                elif unmapped_credit != 0.0:
                    _append(_w_edge_u * unmapped_credit)
                    if not checkable:
                        denominator += _w_edge_u
                elif not checkable:
                    denominator += _w_edge_u
                continue
            denominator += float(_ewf(u, w, et)) if _uw else 1.0
            if und:
                lo, hi = (v, mw) if v < mw else (mw, v)
                if _rset is not None:
                    ok = (lo, hi) in _rset
                else:
                    if _b_und_t is not None:
                        ok = (lo, hi) in _b_und_t.get(et, _empty)
                    else:
                        ok = (lo, hi, et) in b_und
                    if not ok:
                        # [A9] a relation of a COMPATIBLE class preserves it
                        ok = not compat.isdisjoint(_bcget((lo, hi), _empty))
            else:
                key = (v, mw) if outward else (mw, v)
                if _rset is not None:
                    ok = key in _rset
                else:
                    if _b_dir_t is not None:
                        ok = key in _b_dir_t.get(et, _empty)
                    else:
                        ok = ((v, mw, et) if outward else (mw, v, et)) in b_dir
                    if not ok:
                        ok = not compat.isdisjoint(_bcget(key, _empty))
            if ok:
                if und:
                    # the endpoints are canonical on BOTH sides, so the edge
                    # similarity never sees a reversed order
                    a1, a2 = (u, w) if u < w else (w, u)
                    b1, b2 = (v, mw) if v < mw else (mw, v)
                else:
                    a1, a2 = (u, w) if outward else (w, u)
                    b1, b2 = (v, mw) if outward else (mw, v)
                if edge_similarity is None:
                    if _ewfb is None:
                        _append(float(_ewf(a1, a2, et)) if _uw else 1.0)
                    else:
                        #: [A3] min(w_a, w_b): the pair rule `channel_score` reports.
                        _append(min(float(_ewf(a1, a2, et)),
                                    float(_ewfb(b1, b2, et))))
                else:
                    got = edge_similarity(a1, a2, b1, b2, et)
                    if got is None:
                        # [B7] INCOMPARABLE: the two relations have no common
                        # ontology, so they are NOT COMPARED -- no credit and
                        # no charge (the "score it 0" reading made an absent
                        # counterpart look like evidence AGAINST the pair).
                        #: [A3] the incomparable edge leaves the mass exactly as it
                        #: entered it (channel_score's mass rule).
                        denominator -= float(_ewf(a1, a2, et)) if _uw else 1.0
                        continue
                    if got < 0.0:
                        _neg = True                      # a negative term can win the minimum
                    if _ewfb is None:
                        _append((float(_ewf(a1, a2, et)) if _uw else 1.0) * got)
                    else:
                        _append(min(float(_ewf(a1, a2, et)),
                                    float(_ewfb(b1, b2, et))) * got)
        agree_u = (_fsum(terms) / denominator) if denominator else 0.0
        # [M37 / Part 3] EARLY TERMINATION.  The return value is min(agree_u, agree_v), so a side
        # that agrees on NOTHING ends the evaluation: 0.0 is the answer whatever the v side would
        # have said.  Guarded by the sign contract -- every term is a weight, a credit or a
        # similarity, all >= 0 (the two credits are checked, the edge similarity is checked where
        # it enters) -- so the minimum can never come from a negative v side instead.
        if agree_u == 0.0 and not _neg and unmapped_credit >= 0.0 and occlusion_credit >= 0.0:
            return 0.0
    else:
        # [A1] no relations is NO relational support, not perfect agreement.
        agree_u = 0.0

    if edges_v:
        terms = []
        _append = terms.append
        denominator = 0
        for _rel_v in edges_v:
            try:
                x, et, outward, und, compat, _rset = _rel_v
            except ValueError:
                x, et, outward = _rel_v[0], _rel_v[1], _rel_v[2]
                und = _rel_v[3] if len(_rel_v) > 3 else _undirected_of(et)
                compat = _rel_v[4] if len(_rel_v) > 4 else _compatible_classes(et)
                _rset = None
            ux = _rget(x)
            if cand_u is not None:
                if x == cand_v:
                    ux = cand_u
                elif ux == cand_u:
                    ux = None
            if ux is None:
                # [D11] symmetric with agree_u: weight the T-junction credit by _ew too.
                # [M66 / A2] the v side's own weight comes from GRAPH B when the B fn
                # is wired, never from graph A evaluated at B's ids.
                if _ewfb is not None:
                    _w_edge_v = float(_ewfb(v, x, et))
                else:
                    _w_edge_v = float(_ewf(v, x, et)) if _uw else 1.0
                if _has_jb and _tjn(_bg(v), _bg(x), junc_b, index=tj_b):
                    _append(_w_edge_v * occlusion_credit)
                    denominator += _w_edge_v
                elif unmapped_credit != 0.0:
                    _append(_w_edge_v * unmapped_credit)
                    if not checkable:
                        denominator += _w_edge_v
                elif not checkable:
                    denominator += _w_edge_v
                continue
            if _ewfb is not None:
                denominator += float(_ewfb(v, x, et))
            else:
                denominator += float(_ewf(v, x, et)) if _uw else 1.0
            if und:
                lo, hi = (u, ux) if u < ux else (ux, u)
                if _rset is not None:
                    ok = (lo, hi) in _rset
                else:
                    if _a_und_t is not None:
                        ok = (lo, hi) in _a_und_t.get(et, _empty)
                    else:
                        ok = (lo, hi, et) in a_und
                    if not ok:
                        # [A9] a relation of a COMPATIBLE class preserves it
                        ok = not compat.isdisjoint(_acget((lo, hi), _empty))
            else:
                # the image of the v-side edge v->x (outward=True means v is
                # the source) is u->ux.
                key = (u, ux) if outward else (ux, u)
                if _rset is not None:
                    ok = key in _rset
                else:
                    if _a_dir_t is not None:
                        ok = key in _a_dir_t.get(et, _empty)
                    else:
                        ok = ((u, ux, et) if outward else (ux, u, et)) in a_dir
                    if not ok:
                        ok = not compat.isdisjoint(_acget(key, _empty))
            if ok:
                if und:
                    a1, a2 = (u, ux) if u < ux else (ux, u)
                    b1, b2 = (v, x) if v < x else (x, v)
                else:
                    a1, a2 = (u, ux) if outward else (ux, u)
                    b1, b2 = (v, x) if outward else (x, v)
                if edge_similarity is None:
                    if _ewfb is None:
                        _append(float(_ewf(a1, a2, et)) if _uw else 1.0)
                    else:
                        #: [A2/A3] the v-side relation carries GRAPH B's weight, paired
                        #: with the A-side image weight by the min rule.
                        _append(min(float(_ewfb(v, x, et)),
                                    float(_ewf(a1, a2, et))))
                else:
                    got = edge_similarity(a1, a2, b1, b2, et)
                    if got is None:
                        # [B7] INCOMPARABLE -- not compared at all (no credit,
                        # no charge); see the u side.
                        if _ewfb is None:
                            denominator -= float(_ewf(a1, a2, et)) if _uw else 1.0
                        else:
                            #: the mass leaves exactly as it entered (own-side weight).
                            denominator -= float(_ewfb(v, x, et))
                        continue
                    if _ewfb is None:
                        _append((float(_ewf(a1, a2, et)) if _uw else 1.0) * got)
                    else:
                        _append(min(float(_ewfb(v, x, et)),
                                    float(_ewf(a1, a2, et))) * got)
        agree_v = (_fsum(terms) / denominator) if denominator else 0.0
    else:
        agree_v = 0.0
    return min(agree_u, agree_v)


# ---------------------------------------------------------------------------------------------
# [M43 / 1b] THE SPARSE ALIGNMENT PATH.  The dense caller builds an n x m list-of-lists even when
# 99 % of it is zero, and every stage downstream (`_assign`, the refinement, the final prune) walks
# that dense rectangle: 8.5 M Python entries per directional pass on a joined view-graph.  Here the
# matrix is a list of per-row dicts `{column: similarity}` holding ONLY the candidates, and every
# walk visits the candidates.  A zero candidate keeps its meaning -- it is neither evaluated nor
# charged -- because a zero candidate is simply absent.
#
# WHAT IS IDENTICAL, AND WHY.  The dense path reads a candidate of similarity `s` as
# `s if s >= unmatched_cost else 0.0`, gives it weight `max(0, q - unmatched_cost)` with
# `q = s(1-beta) + beta*rel`, and solves the maximum-weight bipartite matching EXACTLY
# (`_exact_max_weight_matching`).  The sparse path does the same arithmetic on the same candidates
# and solves the same problem exactly, but per CONNECTED COMPONENT of the candidate graph (a
# component is a few hundred nodes where the rectangle is thousands), which is exact because a
# component has no edges to any other.  One solution can differ from the other only if the optimum
# is degenerate (two different matchings with the same total weight); a test compares the mapping
# and the score on real pairs and would go red on a revert.
def _preclip_grid(cands, sim, nodes_a, nodes_b, matrix, unmatched_cost):
    """The classifier's grid: RAW similarity per cell, NOT clipped at 0.

    A cell that the scoring path zeroes must still show the classifier HOW FAR BELOW the null it
    was, or a row whose bulk sits under the null is indistinguishable from an empty one -- the
    defect `Topology/M61_STEP5D_RULE_V2.md` records.  Keys are B-node ids so the row reads exactly
    like the one `classify_row` documents.  Only cells the scoring path considered are included:
    a pair the caller never evaluated is absent, not zero.
    """
    nb = list(nodes_b)
    out = []
    if cands is not None:
        for row in cands:
            d = {}
            for j, v in row:
                d[nb[int(j)]] = float(v)
            out.append(d)
        return out
    if sim is not None:
        for i in range(len(nodes_a)):
            out.append({nb[j]: float(sim[i][j]) for j in range(len(nb))})
        return out
    out = [dict(r) for r in matrix]
    return out


def _rows_from_candidates(cands: Sequence[Sequence[Tuple[int, float]]],
                          unmatched_cost: float) -> List[Dict[int, float]]:
    """[M43 / 1b] The candidate rows, built with the dense path's own rule.

    A CELL OF VALUE 0 IS NOT A CANDIDATE.  The dense path stores `s` as `0.0` when `s <
    unmatched_cost` and every later stage reads `> 0.0`, so a zero can neither be assigned nor be
    blended into a live cell.  The sparse path must drop it for the same reason: keeping 6 zero
    cells on a real joined-graph pair let the placement blend resurrect all six into live
    candidates and moved the score by 1.4e-4, which is exactly the kind of "storage only" claim
    this item exists to make true.
    """
    return [{int(j): float(v) for j, v in row
             if float(v) >= unmatched_cost and float(v) > 0.0}
            for row in cands]


def _matching_from_candidates(w: List[Dict[int, float]], n_b: int) -> List[Tuple[int, int]]:
    """Exact max-weight matching of a sparse bipartite graph, per connected component."""
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i, row in enumerate(w):
        for j in row:
            union(i, n_b + j)
    comps: Dict[int, Tuple[List[int], List[int]]] = {}
    for i, row in enumerate(w):
        for j in row:
            root = find(i)
            rows, cols = comps.setdefault(root, ([], []))
            rows.append(i)
            cols.append(j)
    out: List[Tuple[int, int]] = []
    for root, (rows, cols) in comps.items():
        R = sorted(set(rows))
        C = sorted(set(cols))
        ri = {r: a for a, r in enumerate(R)}
        ci = {c: a for a, c in enumerate(C)}
        sub = [[0.0] * len(C) for _ in R]
        for r in R:
            for c, v in w[r].items():
                sub[ri[r]][ci[c]] = float(v)
        from matching.structural_similarity import _exact_max_weight_matching as _exact
        for a, b in _exact(sub):
            if sub[a][b] > 0.0:
                out.append((R[a], C[b]))
    out.sort()
    return out


# [M43 / 1b] THE ASSIGNMENT MUST NOT DEPEND ON HOW THE MATRIX IS STORED.
#
# The rectangle optimum and the per-component optimum have the SAME total weight (measured on a real
# joined-graph pair: 1858.196929555 both, to 1e-12) but they do not always pick the same pairs: the
# content layer produces EXACT ties (duplicated content rows score identically against a whole column
# set), and 258 of 2701 pairs differed between the two storage forms.  The score then moved by 1.5 %
# (0.2135335492 rectangle vs 0.2102347919 components) -- an artefact of the STORAGE FORM, not of the
# matcher.  A rank perturbation of the weights cannot fix it: a tie-break fine enough to be unique at
# the rectangle scale (1e-16 per unit of rank) is invisible to a double, and one coarse enough to be
# visible (1e-6) can reorder genuinely different optima; measured, 77 pairs still differed.
#
# So the tie is resolved ONCE, in the same place, for both storage forms: the exact assignment is
# solved on the candidate graph, per connected component (a component is a few hundred nodes and has
# no edges to any other, so the decomposition is exact).  The dense-with-candidates path feeds the
# SAME solver its positive cells, so the mapping and the score are a function of the candidate set
# alone -- max diff 0.0, and a test pins it.  With no candidate set (the shipped path, flag off) the
# rectangle solver is used unchanged, so the flag-off numbers are bit-identical.


def _assign_sparse(rows: List[Dict[int, float]],
                   nodes_a: List[int],
                   nodes_b: List[int],
                   rel_weight: Optional[Callable[[int, int], float]] = None,
                   beta: float = 0.0,
                   unmatched_cost: float = 0.0,
                   canonical: bool = False) -> Dict[int, int]:
    """`_assign` on candidate rows: same weight, same rule, no dense rectangle."""
    n_a, n_b = len(nodes_a), len(nodes_b)
    w: List[Dict[int, float]] = []
    for i, row in enumerate(rows):
        if not row:
            w.append({})
            continue
        if rel_weight is None or beta == 0.0:
            w.append({j: v - unmatched_cost for j, v in row.items() if v - unmatched_cost > 0.0})
        else:
            wi: Dict[int, float] = {}
            for j, v in row.items():
                if v <= 0.0:
                    continue
                q = v * (1.0 - beta) + beta * float(rel_weight(i, j))
                wv = q - unmatched_cost
                if wv > 0.0:
                    wi[j] = wv
            w.append(wi)

    out: Dict[int, int] = {}
    for i, j in _matching_from_candidates(w, len(nodes_b)):
        out[nodes_a[i]] = nodes_b[j]
    return out


def _assign(sim: List[List[float]],
            nodes_a: List[int],
            nodes_b: List[int],
            rel_weight: Optional[Callable[[int, int], float]] = None,
            beta: float = 0.0,
            skip_zero: bool = False,
            unmatched_cost: float = 0.0,
            canonical: bool = False) -> Dict[int, int]:
    """One bipartite assignment.

    When `rel_weight` is given the matrix is

        q(i, j) = sim(i, j)·(1 − β) + β·rel(i, j)

    -- the APPEARANCE and the STRUCTURE term are ADDITIVE, so a relation
    that agrees can outbid a better-looking candidate whose context
    contradicts, and both terms stay inside [0, 1].  The old matrix was
    ``sim·(1 − β + β·rel)``, which multiplied the structure into the
    appearance: the relations could only discount a pair, never outbid
    one, and an isolated pair was worth MORE than a connected one.

    The weights the assignment maximises are the NET SURPLUS
    ``max(0, q − unmatched_cost)``: leaving a node unmatched is a decision
    with a PRICE, so a pair is matched only when it beats that price and
    the assignment maximises what is actually gained.  (The old code
    maximised the gross quality and filtered afterwards, so two mediocre
    pairs could outbid one good one.)

    A candidate of similarity 0 is never comparable, so its weight is 0.0
    whatever its relational agreement is.

    `skip_zero`: a candidate of similarity 0 keeps the weight 0.0 without
    its relational agreement being evaluated -- the matrix is the same and
    the evaluation is saved."""
    n_b = len(nodes_b)
    if rel_weight is None:
        q = sim
    elif skip_zero:
        q = [
            [(sim[i][j] * (1.0 - beta) + beta * rel_weight(i, j))
             if sim[i][j] > 0.0 else 0.0
             for j in range(n_b)]
            for i in range(len(nodes_a))
        ]
    else:
        q = [
            [(sim[i][j] * (1.0 - beta) + beta * rel_weight(i, j))
             if sim[i][j] > 0.0 else 0.0
             for j in range(n_b)]
            for i in range(len(nodes_a))
        ]
    if unmatched_cost > 0.0:
        w = [[max(0.0, q[i][j] - unmatched_cost) for j in range(n_b)]
             for i in range(len(nodes_a))]
    else:
        w = q

    if canonical:
        # [M43 / 1b] the SAME solver the sparse path uses, fed the positive cells of this matrix: the
        # storage form stops being able to change the answer (see the block above).
        _rows = [{j: w[i][j] for j in range(n_b) if w[i][j] > 0.0}
                 for i in range(len(nodes_a))]
        pairs = _matching_from_candidates(_rows, n_b)
    else:
        pairs = _max_weight_bipartite_matching(w)
    m: Dict[int, int] = {}
    for i, j in pairs:
        if w[i][j] > 0.0:
            m[nodes_a[i]] = nodes_b[j]
    return m


def _incident_edge_types(edges: Sequence[Edge]) -> Dict[int, set]:
    out: Dict[int, set] = {}
    for x, y, et in edges:
        out.setdefault(x, set()).add(et)
        out.setdefault(y, set()).add(et)
    return out


def _relational_seed_matrix(matrix: List[List[float]], nodes_a: List[int],
                            nodes_b: List[int], edges_a: Sequence[Edge],
                            edges_b: Sequence[Edge]) -> List[List[float]]:
    """Seed weights biased by incident relation-type overlap.

    The old seed is a pure node-similarity Hungarian.  This keeps the node
    term but multiplies it by (1 + 2 * overlap) so a pair that already
    agrees on WHAT relations leave each node is the first one assigned.  It
    is a seed only; the fixed point still uses the full typed relational
    agreement.

    [LEAD] The overlap is a MULTISET overlap over ``(type, direction)``:
    the old one compared the SETS of incident types, so ten relations of
    one type read the same as one, and a directed relation read the same
    whichever way it pointed.  The Dice coefficient over the multisets
    counts the multiplicity and the direction.
    """
    ta = _incident_relation_signatures(edges_a)
    tb = _incident_relation_signatures(edges_b)
    out: List[List[float]] = []
    for i, u in enumerate(nodes_a):
        row = []
        sa = ta.get(u, {})
        for j, v in enumerate(nodes_b):
            sb = tb.get(v, {})
            overlap = _dice_multiset(sa, sb)
            row.append(float(matrix[i][j]) * (1.0 + 2.0 * overlap))
        out.append(row)
    return out


def _incident_relation_signatures(edges: Sequence[Edge]) -> Dict[int, Dict[Any, int]]:
    """node -> {(relation type, direction): how many}."""
    out: Dict[int, Dict[Any, int]] = {}
    for x, y, et in edges:
        if _is_undirected(et):
            key = (et, "")
            out.setdefault(x, {})
            out.setdefault(y, {})
            out[x][key] = out[x].get(key, 0) + 1
            out[y][key] = out[y].get(key, 0) + 1
        else:
            out.setdefault(x, {})
            out.setdefault(y, {})
            ko = (et, "out")
            ki = (et, "in")
            out[x][ko] = out[x].get(ko, 0) + 1
            out[y][ki] = out[y].get(ki, 0) + 1
    return out


def _dice_multiset(a: Dict[Any, int], b: Dict[Any, int]) -> float:
    """The Dice coefficient of two count multisets, in [0, 1]."""
    if not a or not b:
        return 0.0
    total_a = sum(a.values())
    total_b = sum(b.values())
    shared = 0
    for key, n in a.items():
        m = b.get(key)
        if m:
            shared += min(n, m)
    return (2.0 * shared) / float(total_a + total_b)


def _clamped_cosine(a, b) -> float:
    """Cosine of two vectors clamped to [0, 1].  1.0 when either is absent
    (the seed is left unchanged for a node with no address code)."""
    import numpy as np
    if a is None or b is None:
        return 1.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    return max(0.0, min(1.0, float(np.dot(a, b) / (na * nb))))


def _address_seed_factor(
    nodes_a: Sequence[int],
    nodes_b: Sequence[int],
    addrs_a: Optional[Dict[int, Any]],
    addrs_b: Optional[Dict[int, Any]],
    k: Optional[int],
) -> Optional[List[List[float]]]:
    """[B2] Element-wise clamped-cosine factor over node address vectors.

    Returns a matrix [i][j] of cosines (clamped 0..1) between the level-``k``
    address vectors of node i (A) and node j (B), or None when no addresses
    are supplied.  A node with no address vector contributes a factor of 1.0
    (its seed is unchanged).  This is a SEED adjustment only: it multiplies
    the seed matrix and introduces NO pruning of candidate pairs.
    """
    if not addrs_a or not addrs_b:
        return None
    if k is None:
        keys = [kk for kk in addrs_a if isinstance(kk, int)]
        k = max(keys) if keys else None
        if k is None or k not in addrs_b:
            return None
    la = addrs_a.get(k, {})
    lb = addrs_b.get(k, {})
    return [[_clamped_cosine(la.get(u), lb.get(v)) for v in nodes_b]
            for u in nodes_a]


def _degree0_neutral() -> bool:
    """[M15 / item 6] the dark switch: a pair with no checkable edge is neutral."""
    try:
        import parameters as P
    except Exception:            # pragma: no cover
        return False
    return bool(getattr(P, "MATCH_DEGREE0_PAIR_USES_APPEARANCE", False))


def _swap_priority_order(cands: Sequence[Tuple[int, int]],
                         mp: Mapping[int, int],
                         raw: Callable[[int, int], float]) -> List[Tuple[int, int]]:
    """[M66 / Step 1] the S6 counter's deterministic swap-candidate priority.

    Replaces the old `swap_pass_index % len(cands)` rotation: candidates are sorted
    by DESCENDING raw-gain proxy

        proxy(u1, u2) = raw(u1, v2) + raw(u2, v1) - raw(u1, v1) - raw(u2, v2),

    where (v1, v2) is the current pairing -- exactly what the swap would gain on the
    base cells alone.  A binding share cap therefore spends itself on the candidates
    whose CURRENT pairing the raw evidence violates worst, instead of starving a
    fixed node-id band (rotation) that the cap's cutoff could wipe out entirely.

    The proxy is four matrix lookups: ZERO `_rel` / `_quality` calls, so it never
    touches the pair-evaluation budget or the relational cache.  Ties break on
    (u1, u2), so the order is a pure function of (cands, mp, raw) -- reproducible
    across runs.  Candidates the search would skip anyway (unmapped, or already
    cross-wired) proxy to -inf and sort last.
    """
    def _proxy(c: Tuple[int, int]) -> float:
        u1, u2 = c
        v1 = mp.get(u1)
        v2 = mp.get(u2)
        if v1 is None or v2 is None or v1 == v2:
            return -math.inf
        return (raw(u1, v2) + raw(u2, v1)) - (raw(u1, v1) + raw(u2, v2))

    return sorted(cands, key=lambda c: (-_proxy(c), c[0], c[1]))


def global_consistency_alignment(
    nodes_a: Sequence[int],
    nodes_b: Sequence[int],
    sim_fn: SimFn,
    edges_a: Sequence[Edge] = (),
    edges_b: Sequence[Edge] = (),
    *,
    unmatched_cost: float = 0.0,
    systematicity_weight: float = 0.5,
    rounds: int = 6,
    max_pair_evals: Optional[int] = None,
    sim: Optional[Sequence[Sequence[float]]] = None,
    cands: Optional[Sequence[Sequence[Tuple[int, float]]]] = None,
    budget_refinement_only: bool = True,
    seed_evals_charged: int = 0,
    edge_similarity=None,
    anchors_a: Optional[Dict[int, Sequence[float]]] = None,
    anchors_b: Optional[Dict[int, Sequence[float]]] = None,
    junctions_a: Sequence[Any] = (),
    junctions_b: Sequence[Any] = (),
    addrs_a: Optional[Dict[int, Any]] = None,
    addrs_b: Optional[Dict[int, Any]] = None,
    address_k: Optional[int] = None,
    edge_weight_fn=None,
    edge_weight_fn_b=None,
    pair_weight_fn=None,
    placement_payloads_a: Optional[Dict[Any, Any]] = None,
    placement_payloads_b: Optional[Dict[Any, Any]] = None,
    placement_tolerance: Optional[float] = None,
    placement_side_a: Optional[Any] = None,
    placement_side_b: Optional[Any] = None,
    placement_images: Optional[Sequence[Any]] = None,
) -> Alignment:
    """Global-consistency alignment seeded from the approximate Hungarian.

    [D2 PREREQUISITES] `max_pair_evals` is the budget of the REFINEMENT
    (P.MATCH_ALIGN_MAX_PAIR_EVALS: "pair-evaluation budget for the
    refinement"). Historically the seed's similarity matrix was charged to
    it when this function built the matrix (`sim_fn`) and not when the
    caller supplied one (`sim`), so the same inputs gave two answers by
    entry point, and on any pair with more candidates than the budget the
    `sim_fn` route returned the unrefined seed.

    [A11] `budget_refinement_only` now DEFAULTS to True, which is the
    accounting the tree's own parameter declares
    (P.MATCH_ALIGN_BUDGET_REFINEMENT_ONLY = True) and the accounting every
    live caller already used: the seed is never charged, and a candidate
    of similarity 0 is neither evaluated nor charged (its weight is 0.0
    whatever its agreement).  False is the historical accounting -- the
    `sim_fn` route charges the whole n x m matrix -- and `seed_evals_charged`
    lets a caller that supplies `sim` reproduce that charge exactly.  The
    two routes agree under the default.

    Steps:
      1. Build the node-similarity matrix (or use a supplied `sim`, indexed
         ``[i][j]`` over the SORTED node lists); prune pairs below
         `unmatched_cost`.
      2. Seed the correspondence with the approximate Hungarian on it.
      3. Refine: re-assign on ``sim·(1−β) + β·rel`` -- the relations are
         read against the world each candidate induces -- then offer the
         coupled swap of every relation's endpoints.  A round that does not
         improve the joint objective is not accepted, a repeated mapping
         ends the search, and the BEST mapping seen is returned.
      4. Keep only pairs whose final quality beats `unmatched_cost`, as a
         FIXED POINT: the relations are re-read against the mapping that
         survived the pruning, until it stops changing.

    `unmatched_cost == 0.0` recovers the classic "any positive similarity may
    match" behaviour; raising it makes unmatched an explicit, priced decision.

    [M66] `edge_weight_fn_b` is the B-side relational weight function (Stage 6); the
    v-side walk reads it at B's node ids instead of evaluating the A-bound fn there.
    `pair_weight_fn(u, v)` scales the RELATIONAL term of every pair quality by the
    caller's learned node-pair weight f: the caller hands `sim` ALREADY scaled by the
    same f, so `q = f*cc*(1-beta) + beta*f*rel = f*(cc*(1-beta) + beta*rel)` -- the
    convex blend and the unmatched-cost decisions keep their shipped scale while the
    objective weights every pair by f.  Both default to None and leave the shipped
    path bit-identical.
    """
    nodes_a = sorted(set(nodes_a))
    nodes_b = sorted(set(nodes_b))
    # [A8] the empty result's coverage slots: a graph pair that HAS edges
    # and matched NOTHING has preserved nothing, so its edge coverage is
    # 0.0, not the 1.0 the old empty result carried (which made a
    # zero-match alignment read as FULLY covered).
    both_edgeless = not edges_a and not edges_b
    empty_cov = 1.0 if both_edgeless else 0.0
    empty = Alignment({}, {}, empty_cov, empty_cov, empty_cov, 0.0,
                      tuple(nodes_a), tuple(nodes_b))
    if not nodes_a or not nodes_b:
        return empty

    # 1. similarity matrix (supplied or built), pruned by the unmatched cost.
    #    [M43 / 1b] With `cands` the matrix is never allocated: each row is a dict of its
    #    candidates, read exactly as the dense path reads the same entries.
    if cands is not None:
        sparse_rows: List[Dict[int, float]] = _rows_from_candidates(cands, unmatched_cost)
        matrix = sparse_rows
        pair_evals = 0
    else:
        sparse_rows = None
    pair_evals = 0
    swap_evals = 0
    swap_rel_calls = 0
    s6_in_swap_pass = False
    _pwf = pair_weight_fn
    #: [M66 / Step 1] candidate-iteration diagnostics accumulated across every swap
    #: pass of this alignment (see the `Alignment` field comments): `swap_capped` is
    #: sticky once a share cap truncates a pass; the id list is recorded under the
    #: S6 counter only, so the all-OFF path never grows it.
    swap_capped = False
    swap_cand_total = 0
    swap_cand_evaluated = 0
    _swap_cand_ids: List[Tuple[int, int]] = []
    s6_swap_eval_cap: Optional[int] = None
    s6_counter_enabled = bool(getattr(P, "MATCH_S6_SWAP_COUNTER", False))
    if s6_counter_enabled and float(getattr(P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.0) or 0.0) <= 0.0:
        #: [M66 Step 0] counter ON with a non-positive share would run the swap
        #: pass with NO share cap (silently uncapped) -- refuse instead.
        raise ValueError(
            "MATCH_S6_SWAP_COUNTER=True requires MATCH_S6_SWAP_BUDGET_SHARE > 0 "
            "(share=%r would run the S6 swap pass uncapped)"
            % (getattr(P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.0),))
    if cands is None and sim is None:
        sim = [[0.0] * len(nodes_b) for _ in nodes_a]
        for i, u in enumerate(nodes_a):
            for j, v in enumerate(nodes_b):
                sim[i][j] = float(sim_fn(u, v))
                pair_evals += 1
    elif cands is None:
        pair_evals = int(seed_evals_charged)
    if budget_refinement_only:
        pair_evals = 0
    _sparse = cands is not None and bool(getattr(P, "MATCH_ALIGN_SPARSE", False))
    if cands is not None and not _sparse:
        # the caller supplied candidates but the sparse path is off: materialise the rectangle
        # EXACTLY as the dense caller would have, so the two paths are comparable bit for bit
        matrix: List[Any] = [[0.0] * len(nodes_b) for _ in nodes_a]
        for i, row in enumerate(cands):
            for j, v in row:
                matrix[i][int(j)] = (0.0 if float(v) < unmatched_cost else float(v))
    elif cands is None:
        matrix: List[Any] = [
            [(0.0 if float(sim[i][j]) < unmatched_cost else float(sim[i][j]))
             for j in range(len(nodes_b))]
            for i in range(len(nodes_a))
        ]
    #: [M61 / R3.a] THE PRE-CLIP GRID, kept for the CLASSIFIER ONLY.
    #:
    #: `matrix` above is clipped at 0 by `unmatched_cost`, so a below-null cell is indistinguishable
    #: from a null-level one once it is in `matrix`.  STEP 5d's rule says the distinct-but-weak
    #: decision is made BEFORE that clip, and F3 measured that it was not: rows were built from
    #: `matrix[i][j] > 0.0`, which hides precisely the cells the decision needs.  This copy holds
    #: the raw per-class-corrected similarity for every kind-compatible cell, values allowed <= 0.
    #:
    #: `matrix` IS NOT CHANGED here -- the aligner keeps scoring exactly as shipped, and with
    #: `MATCH_KEEP_DISTINCT` off this copy is never read.
    _preclip: Optional[Any] = None
    if bool(getattr(P, "MATCH_KEEP_DISTINCT", False)):
        _preclip = _preclip_grid(cands, sim, nodes_a, nodes_b, matrix, unmatched_cost)

    # [M15 / item 9] THE BUDGET MUST SCALE WITH THE GRAPHS IT BUDGETS.
    #
    # `MATCH_ALIGN_MAX_PAIR_EVALS` is charged per relational evaluation, and one
    # refinement matrix over two ~600-node graphs is ~360 000 evaluations, so the
    # configured 200 000 is exhausted INSIDE the first round: the mapping a run
    # reports can be the seed plus part of one round, and `_swap_pass` may never
    # run.  On, the budget is raised to at least `positive_cells * factor`, i.e.
    # to the size of the matrix the round actually costs.
    if (max_pair_evals is not None
            and bool(getattr(P, "MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS", False))):
        _pos = int(sum(1 for _row in matrix for _v in _row if _v > 0.0))
        _fac = float(getattr(P, "MATCH_ALIGN_BUDGET_CELL_FACTOR", 1.0))
        max_pair_evals = max(int(max_pair_evals), int(_pos * _fac))

    # [B2] Address seed: multiply the SEED matrix element-wise by the clamped
    # cosine of the per-graph address vectors.  Nothing else -- no pruning of
    # candidate pairs (the unmatched_cost prune above is unchanged).
    addr_factor = _address_seed_factor(nodes_a, nodes_b, addrs_a, addrs_b,
                                       address_k)
    if addr_factor is not None:
        if _sparse:
            for i, row in enumerate(matrix):
                for j in list(row):
                    row[j] *= addr_factor[i][j]
        else:
            for i in range(len(nodes_a)):
                for j in range(len(nodes_b)):
                    matrix[i][j] *= addr_factor[i][j]

    # [PLACEMENT / dark] Part 3's scorer as a MODIFIER on node similarity.
    #
    # sim'(u, v) = sim(u, v) * (1 + w * (support(u) - 0.5))
    #
    # with ONE pre-stated w (P.PLACEMENT_WEIGHT) -- no sweep, no fitted beta.
    # The modifier is NEUTRAL at support 0.5, bounded to [1 - w/2, 1 + w/2],
    # and a node with NO CHECKABLE EDGE keeps its similarity exactly (support
    # None => no credit and no penalty; the mission forbids rewarding mere
    # presence).  It is applied to the SEED matrix using the seed's own
    # provisional mapping, so the support is read against a correspondence
    # the aligner produced, never against truth.
    #
    # Dark by default: PLACEMENT_ENABLED is False and every argument is
    # optional, so the shipped path is untouched (a caller that passes
    # nothing gets exactly the old matrix).
    if (bool(getattr(P, "PLACEMENT_SCORER_ENABLED", False))
            and placement_payloads_a is not None
            and placement_payloads_b is not None
            and placement_tolerance):
        try:
            from matching.placement_scorer import node_support
            _prov: Dict[int, int] = {}
            for _i, _u in enumerate(nodes_a):
                _bj, _bv = -1, 0.0
                if _sparse:
                    for _j, _v in matrix[_i].items():
                        if _v > _bv:
                            _bv, _bj = _v, _j
                else:
                    for _j, _v in enumerate(nodes_b):
                        if matrix[_i][_j] > _bv:
                            _bv, _bj = matrix[_i][_j], _j
                if _bj >= 0 and _bv > 0.0:
                    _prov[int(_u)] = int(nodes_b[_bj])
            _w = float(getattr(P, "PLACEMENT_WEIGHT", 0.25))
            _mc = float(getattr(P, "PLACEMENT_MAX_NEIGHBOUR_CREDIT", 1.0))
            for _i, _u in enumerate(nodes_a):
                _rep = node_support(int(_u), _prov, placement_payloads_a,
                                    placement_payloads_b,
                                    float(placement_tolerance),
                                    max_credit=_mc)
                if _rep is None or _rep["support"] is None:
                    continue          # uncheckable: no credit, no penalty
                _f = 1.0 + _w * (float(_rep["support"]) - 0.5)
                if _sparse:
                    for _j in list(matrix[_i]):
                        matrix[_i][_j] *= _f
                else:
                    for _j in range(len(nodes_b)):
                        matrix[_i][_j] *= _f
        except Exception:
            # A dark feature may never break the aligner.
            pass

    # [MISSION 9 / dark] THE CREDITED SCORER, at the CANDIDATE level.
    #
    # The block above is the old modifier: one factor per row, which cannot
    # reorder the candidates inside that row, and which reads its context from
    # the seed argmax it then leaves alone.  Mission 8 credited a different arm
    # (P_plus_ctx: existence + geometry, two fitted coefficients, iterated
    # context, blended per CANDIDATE), and this is that arm applied to the seed
    # matrix the aligner is about to use.
    #
    # Dark: PLACEMENT_MATCHER_ENABLED is False, and both sides must be supplied,
    # so a caller that passes nothing gets exactly the old matrix.
    if (bool(getattr(P, "PLACEMENT_MATCHER_ENABLED", False))
            and placement_side_a is not None
            and placement_side_b is not None
            and getattr(placement_side_a, "usable", False)
            and getattr(placement_side_b, "usable", False)):
        from matching import placement_matcher as PM
        _strict = bool(getattr(P, "PLACEMENT_MATCHER_STRICT", False))
        _geom = not bool(getattr(P, "PLACEMENT_MATCHER_PRESENCE", False))
        _stats: Dict[str, Any] = {}
        try:
            PM.frozen()          # refuses to run with drifted caps
            if _sparse:
                # [M43 / 1b] the SAME re-scoring on the candidate rows: `rescore_rows` is the
                # candidate storage form of `rescore_matrix` (which is now a wrapper over it), so
                # this stage cannot be what makes the two paths differ.
                matrix = PM.rescore_rows(matrix, nodes_a, nodes_b,
                                         placement_side_a, placement_side_b,
                                         use_geometry=_geom, stats=_stats,
                                         images=placement_images)
            else:
                matrix = PM.rescore_matrix(matrix, nodes_a, nodes_b,
                                           placement_side_a, placement_side_b,
                                           use_geometry=_geom, stats=_stats,
                                           images=placement_images)
            PM.FAILURES["rescored"] += 1
            _placement_stats = _stats
        except Exception as _exc:      # pragma: no cover - loud in test mode
            PM.FAILURES["raised" if _strict else "fell_back"] += 1
            if _strict:
                raise
            import logging
            logging.getLogger("matching.alignment").warning(
                "placement matcher fell back to the raw matrix: %r", _exc)
    else:
        if (bool(getattr(P, "PLACEMENT_MATCHER_ENABLED", False))
                and bool(getattr(P, "PLACEMENT_MATCHER_STRICT", False))):
            from matching import placement_matcher as _PM
            _PM.FAILURES["skipped"] += 1
            raise ValueError(
                "PLACEMENT_MATCHER_STRICT is on and no usable placement side was "
                "supplied: the deployed scorer would have been silently skipped")

    if not any(any(row) for row in matrix):
        return empty

    inc_a = build_incidence(edges_a, anchors=anchors_a, junctions=junctions_a)
    inc_b = build_incidence(edges_b, anchors=anchors_b, junctions=junctions_b)
    a_dir, a_und = _edge_indexes(edges_a)
    b_dir, b_und = _edge_indexes(edges_b)
    has_edges = bool(edges_a) or bool(edges_b)
    idx_a = {n: i for i, n in enumerate(nodes_a)}
    idx_b = {n: j for j, n in enumerate(nodes_b)}

    conjunction = bool(getattr(P, "MATCH_RELATIONAL_CONJUNCTION", False))
    anneal = bool(getattr(P, "MATCH_ALIGN_BETA_ANNEAL", False))
    final_beta = 1.0 if conjunction else float(systematicity_weight)

    # [MISSION 12 / step 1] THE RELATIONAL AGREEMENT IS A PURE FUNCTION OF A SMALL
    # CONTEXT.  `_relational_agreement(u, v, mp, rv, ...)` reads the mapping only
    # through the images of u's neighbours and the preimages of v's neighbours; every
    # other input is static graph data.  So the value is fully determined by
    # (u, v, those two small tuples) and caching on exactly that key cannot change a
    # single bit -- unlike a cache keyed on the mapping object, which a fresh `dict`
    # per swap attempt would silently make stale.  The fingerprint costs ~20 dict
    # lookups against the ~70 us evaluation it stands in for.
    _rel_cache: Dict[Tuple, float] = {}

    # [M37 / Part 3] EACH NODE'S RELATIONS, ONCE.  (image, edge type, outward, undirected,
    # compatible classes, target per-type endpoint set) per relation, so the 236k relational
    # evaluations of a pair do not each re-read the incidence and re-ask `_undirected_of`.
    # [M65 / S5 Step 2] The TARGET per-type set is resolved HERE, once per relation, instead of
    # a `_b_und_t.get(et)` / `_a_dir_t.get(et)` lookup per evaluation: that lookup hashed the
    # EdgeType member -- ~15 M enum hashes per BOUNDARY pair, measured -- where the hot loop now
    # reads a pre-bound frozenset (membership hashes two ints).  Same sets, same membership
    # answer, and a relation whose type has no edges on the other side carries the empty set
    # (identical to the old `.get(et, _EMPTY_PAIRS)` miss).
    def _fuse(t_dir: Dict[Any, frozenset], t_und: Dict[Any, frozenset]
              ) -> Dict[Any, Tuple[frozenset, frozenset]]:
        """Per relation type: (directed pair keys, undirected pair keys) that preserve it.

        [M65 / S5 Step 2] The hot loop checks `key in exact_set or compat & classes[pair]`.
        Both halves are pure functions of the relation TYPE and the static target graph, so the
        union is resolved HERE, once per alignment: `key in fused_set` is one frozenset
        membership (hashes two ints) where the old check paid a dict.get plus a frozenset
        intersection PER RELATION on every evaluation -- 40 M `isdisjoint` calls on one BOUNDARY
        pair, measured.  The union is exactly the pairs the two-step test accepted, with each
        orientation keyed as the old code keyed `classes`: directed pairs as stored `(s, d)`,
        undirected pairs canonical `(min, max)`.  The pair -> class map is rebuilt from the same
        edge-type tables the exact sets came from (a directed and an undirected relation on the
        same endpoints live in separate maps because their keys mean different things).
        """
        _cls_d: Dict[Tuple[int, int], set] = {}
        for _et, _pairs in t_dir.items():
            _cn = _edge_class_name(_et)
            for _pair in _pairs:
                _cls_d.setdefault(_pair, set()).add(_cn)
        _cls_u: Dict[Tuple[int, int], set] = {}
        for _et, _pairs in t_und.items():
            _cn = _edge_class_name(_et)
            for _pair in _pairs:
                _k = (_pair[0], _pair[1]) if _pair[0] < _pair[1] else (_pair[1], _pair[0])
                _cls_u.setdefault(_k, set()).add(_cn)
        _items_d = list(_cls_d.items())
        _items_u = list(_cls_u.items())
        out: Dict[Any, Tuple[frozenset, frozenset]] = {}
        for _et in list(t_dir) + list(t_und):
            if _et in out:
                continue
            _compat = _compatible_classes(_et)
            _ex_d = t_dir.get(_et) or _EMPTY_PAIRS
            _ex_u = t_und.get(_et) or _EMPTY_PAIRS
            if not _compat:
                out[_et] = (_ex_d, _ex_u)
                continue
            _acc_d = set(_ex_d)
            _acc_u = set(_ex_u)
            if _items_d:
                for _pair, _cls in _items_d:
                    if not _compat.isdisjoint(_cls):
                        _acc_d.add(_pair)
            if _items_u:
                for _pair, _cls in _items_u:
                    if not _compat.isdisjoint(_cls):
                        _acc_u.add(_pair)
            out[_et] = (frozenset(_acc_d), frozenset(_acc_u))
        return out

    def _pre(inc: Any, nodes: Sequence[int],
             fused: Dict[Any, Tuple[frozenset, frozenset]]) -> Dict[int, Tuple]:
        out: Dict[int, Tuple] = {}
        for _n in nodes:
            _e = inc.get(_n)
            if _e:
                _rows = []
                for (_w, _et, _o) in _e:
                    _und = _undirected_of(_et)
                    _f = fused.get(_et)
                    _rs = (_f[1] if _und else _f[0]) if _f is not None else _EMPTY_PAIRS
                    _rows.append((_w, _et, _o, _und, _compatible_classes(_et), _rs))
                out[int(_n)] = tuple(_rows)
        return out

    def _by_type(edges: Any) -> Dict[Any, frozenset]:
        """{(source, target) per edge type}: the same membership test, hashed on two ints."""
        _acc: Dict[Any, set] = {}
        for (_s, _d, _et) in edges:
            _acc.setdefault(_et, set()).add((_s, _d))
        return {_k: frozenset(_v) for _k, _v in _acc.items()}

    _idx = (_by_type(a_dir), _by_type(a_und), _by_type(b_dir), _by_type(b_und))
    _fuse_b = _fuse(_idx[2], _idx[3])
    _fuse_a = _fuse(_idx[0], _idx[1])
    _pre_a = _pre(inc_a, nodes_a, _fuse_b)
    _pre_b = _pre(inc_b, nodes_b, _fuse_a)

    # [M65 / S5 Step 2] the neighbour ids per node, once: `_rel_ctx` maps them through the
    # current mapping with `map(mp.get, ...)` instead of a generator re-walking the incidence
    # tuple on every cache lookup (56 M genexpr iterations per BOUNDARY pair, measured).
    _nb_a: Dict[int, Tuple] = {int(_n): tuple(_r[0] for _r in _e)
                               for _n, _e in inc_a.items()}
    _nb_b: Dict[int, Tuple] = {int(_v): tuple(_r[0] for _r in _e)
                               for _v, _e in inc_b.items()}

    def _rel_ctx(u: int, v: int, mp: Dict[int, int], rv: Dict[int, int]) -> Tuple:
        ka = tuple(map(mp.get, _nb_a.get(u, ())))
        kb = tuple(map(rv.get, _nb_b.get(v, ())))
        return (u, v, ka, kb)

    def _rel(u: int, v: int, mp: Dict[int, int], rv: Dict[int, int],
             candidate=None) -> float:
        """One charged relational-agreement evaluation.

        [M66 / B8 + C1] `pair_evals` counts EVERY question (cache hits included) --
        the shipped S5 budget semantics, unchanged.  `swap_evals` counts only swap-phase
        COMPUTATIONS (cache misses / uncached candidate evals), so a cache hit can no
        longer burn the Stage 6 share budget; `swap_rel_calls` counts the swap-phase
        questions so the two semantics stay comparable in tests.
        """
        nonlocal pair_evals, swap_evals, swap_rel_calls
        _in_swap = s6_counter_enabled and s6_in_swap_pass
        if _in_swap:
            swap_rel_calls += 1
            if max_pair_evals is not None and pair_evals >= max_pair_evals:
                raise _S6SwapPairLimit
            if s6_swap_eval_cap is not None and swap_evals >= s6_swap_eval_cap:
                raise _S6SwapShareLimit
        pair_evals += 1
        if candidate is None and _REL_CACHE_ON:
            key = _rel_ctx(u, v, mp, rv)
            hit = _rel_cache.get(key)
            if hit is not None:
                return hit                      # [B8] a cache hit is not an evaluation
            val = _relational_agreement(
                u, v, mp, inc_a, inc_b, b_dir, b_und, a_dir, a_und, rv,
                edge_similarity, checkable=True, candidate=None,
                edge_weight_fn=edge_weight_fn, edge_weight_fn_b=edge_weight_fn_b,
                pre_a=_pre_a, pre_b=_pre_b, idx=_idx,
            )
            if _in_swap:
                swap_evals += 1
            if len(_rel_cache) > 400000:
                _rel_cache.clear()
            _rel_cache[key] = val
            return val
        val = _relational_agreement(
            u, v, mp, inc_a, inc_b, b_dir, b_und, a_dir, a_und, rv,
            edge_similarity, checkable=True, candidate=candidate,
            edge_weight_fn=edge_weight_fn, edge_weight_fn_b=edge_weight_fn_b,
            pre_a=_pre_a, pre_b=_pre_b, idx=_idx,
        )
        if _in_swap:
            swap_evals += 1
        return val

    # [M65 / S5 Step 2] the flag is constant for the whole alignment (a parameter read, not
    # state): hoisted out of the ~378k `_quality` calls that asked for it per pair.
    _deg0 = _degree0_neutral()

    def _quality(u: int, v: int, mp: Dict[int, int], rv: Dict[int, int],
                 beta: float) -> float:
        """The pair quality: the appearance term plus the structure term.

        [M15 / item 6] NO CHECKABLE EDGE = NEUTRAL.  A pair whose two nodes are
        BOTH degree-0 has nothing to check: `_relational_agreement` reads it as
        0.0, so its quality is `s*(1-beta)` -- half of what the same appearance
        would be worth on a connected pair, on graphs where most nodes are
        degree-0.  Under MATCH_DEGREE0_PAIR_USES_APPEARANCE such a pair takes its
        OWN appearance in place of the relation score, so it is neither rewarded
        nor punished for having no relations.  A connected pair is untouched, and
        because rel <= 1 <= s is not needed for the guarantee: at rel = 1 the
        connected pair scores `s*(1-beta)+beta >= s` for every s in [0,1], so a
        perfectly agreeing connected pair can never score below the
        appearance-only value.
        """
        # [M43 / 1b] a candidate that is not in the row is a zero, exactly as the dense
        # rectangle stores it -- the sparse path never materialises the zeros.
        s = (matrix[idx_a[u]].get(idx_b[v], 0.0) if _sparse
             else matrix[idx_a[u]][idx_b[v]])
        if s <= 0.0:
            return 0.0
        if _deg0 and not inc_a.get(u) and not inc_b.get(v):
            return float(s)
        rel = _rel(u, v, mp, rv)
        if _pwf is not None:
            rel = _pwf(u, v) * rel
        return s * (1.0 - beta) + beta * rel

    def _objective(mp: Dict[int, int], beta: float) -> float:
        """THE JOINT OBJECTIVE of a mapping: the sum of its pair qualities.

        This is the same quantity the assignment maximises, so the
        refinement's moves and the assignment are measured on ONE scale.
        """
        rv = {v: u for u, v in mp.items()}
        return math.fsum(
            _quality(u, v, mp, rv, beta) for u, v in sorted(mp.items())
        )

    def _swap_candidates(mp: Dict[int, int]) -> List[Tuple[int, int]]:
        """The coupled moves: the node pairs whose images may be swapped.

        A swap is the only move that can change WHO PAIRS for two coupled
        nodes: the assignment moves one node at a time, so it can never
        exchange two partners that only make sense together.
        """
        rv = {v: u for u, v in mp.items()}
        out: List[Tuple[int, int]] = []
        seen: Set[Tuple[int, int]] = set()

        def _add(a: int, b: int) -> None:
            if a == b:
                return
            key = (a, b) if a < b else (b, a)
            if key not in seen:
                seen.add(key)
                out.append(key)

        for (s, d, _et) in edges_a:
            if s in mp and d in mp:
                _add(s, d)
        for (s, d, _et) in edges_b:
            us = rv.get(s)
            ud = rv.get(d)
            if us is not None and ud is not None:
                _add(us, ud)
        return sorted(out)

    def _swap_delta(mp: Dict[int, int], u1: int, u2: int, v1: int, v2: int,
                    beta: float, rv: Optional[Dict[int, int]] = None) -> float:
        """The change of the joint objective if u1 and u2 exchange images.

        Only the pairs that can change are re-read: the pairs incident to
        u1/u2 on the A side (their neighbours' images changed) and the
        pairs incident to v1/v2 on the B side (their preimages changed).
        Every other pair reads the same relations under both mappings.

        The SWAPPED pairs are accounted separately: the pair (u1, v1)
        exists only in the old mapping and (u1, v2) only in the new one, so
        they cannot be differenced against each other -- each is compared
        with its counterpart on the OTHER side of the swap.
        """
        # [M37 / Part 3] THE TWO REVERSE MAPS ARE NOT REBUILT PER CANDIDATE SWAP.  This function
        # used to invert the WHOLE mapping twice before reading anything -- 2 x ~1,500 entries on
        # every one of ~6,900 swap candidates, i.e. ~20 M dictionary inserts per pair for data the
        # caller already holds.  `rv` is passed in (the pass maintains it as it accepts swaps) and
        # `trv` is that dict with the two swapped entries replaced, which is exactly the inversion
        # of `trial` whenever the mapping is injective -- checked once per pass by the caller, and
        # when it is not, both dicts are rebuilt here as before (never a silent guess).
        trial = dict(mp)
        trial[u1] = v2
        trial[u2] = v1
        if rv is None:
            rv = {v: u for u, v in mp.items()}
            trv = {v: u for u, v in trial.items()}
        else:
            trv = dict(rv)
            trv[v2] = u1
            trv[v1] = u2
        affected_a = {u1, u2}
        for u in (u1, u2):
            for (w, _et, _o) in inc_a.get(u) or ():
                affected_a.add(w)
        affected_b = {v1, v2}
        for v in (v1, v2):
            for (x, _et, _o) in inc_b.get(v) or ():
                affected_b.add(x)
        # the pairs that exist in BOTH mappings
        pairs: Set[Tuple[int, int]] = set()
        for u in affected_a - {u1, u2}:
            v = mp.get(u)
            if v is not None and trial.get(u) == v:
                pairs.add((u, v))
        for v in affected_b - {v1, v2}:
            u = rv.get(v)
            if u is not None and trv.get(v) == u:
                pairs.add((u, v))
        delta = 0.0
        for (u, v) in sorted(pairs):
            delta += (_quality(u, v, trial, trv, beta)
                      - _quality(u, v, mp, rv, beta))
        delta += (_quality(u1, v2, trial, trv, beta)
                  + _quality(u2, v1, trial, trv, beta)
                  - _quality(u1, v1, mp, rv, beta)
                  - _quality(u2, v2, mp, rv, beta))
        return delta

    def _swap_pass(mp: Dict[int, int], beta: float) -> Tuple[Dict[int, int], bool]:
        """The coupled swap search: accept a swap only on a strict gain.

        [M66 / Step 1] `_swap_candidates(mp)` is recomputed INSIDE every sweep on
        both paths -- the Stage-5 shipped shape, restored: each sweep re-derives the
        candidates from the CURRENT mapping.  Under the S6 counter the iteration
        order is `_swap_priority_order` (deterministic raw-gain proxy, zero `_rel`);
        with the counter OFF the shipped sorted order runs verbatim.
        """
        nonlocal swap_evals, s6_in_swap_pass, s6_swap_eval_cap
        nonlocal swap_capped, swap_cand_total, swap_cand_evaluated, _swap_cand_ids
        exhausted = False
        # Stage 5's cumulative pair_evals budget remains unchanged when the dedicated
        # Stage 6 counter is OFF. Stage 6 counts relational pair evaluations made INSIDE
        # swap deltas (not candidate swaps), so expensive swaps cannot evade the share.
        _swap_cap: Optional[int] = None
        _s6_counter = s6_counter_enabled
        _share = (float(getattr(P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.0) or 0.0)
                  if _s6_counter else
                  float(getattr(P, "MATCH_S5_SWAP_BUDGET_SHARE", 0.0) or 0.0))
        if _share > 0.0 and max_pair_evals is not None:
            _swap_cap = int(max_pair_evals * _share)
        s6_swap_eval_cap = _swap_cap if _s6_counter else None
        # [M37 / Part 3] the reverse map, maintained as swaps are accepted (see `_swap_delta`).
        rv = {v: u for u, v in mp.items()}
        _injective = (len(rv) == len(mp))

        def _raw(u: int, v: int) -> float:
            """[Step 1] the raw cell, read exactly as `_quality` reads it: the same
            dense/sparse rectangle, four lookups per proxy, and never a relational
            question (the priority order must not touch the pair-eval budget)."""
            return float(matrix[idx_a[u]].get(idx_b[v], 0.0) if _sparse
                         else matrix[idx_a[u]][idx_b[v]])

        for _sweep in range(4):
            improved = False
            #: [M66 / Step 1] candidates are re-derived from the CURRENT mapping
            #: inside every sweep (both paths -- the shipped Stage-5 shape).
            cands = _swap_candidates(mp)
            if _s6_counter and cands:
                cands = _swap_priority_order(cands, mp, _raw)
            swap_cand_total += len(cands)
            for (u1, u2) in cands:
                if max_pair_evals is not None and pair_evals >= max_pair_evals:
                    exhausted = True
                    break
                if _swap_cap is not None and not _s6_counter and pair_evals >= _swap_cap:
                    # Historical S5 cumulative pair_evals check is preserved verbatim:
                    # the share is spent -- record the truncation and stop.
                    swap_capped = True
                    break
                if _swap_cap is not None and _s6_counter and swap_evals >= _swap_cap:
                    swap_capped = True
                    break
                v1 = mp.get(u1)
                v2 = mp.get(u2)
                if v1 is None or v2 is None or v1 == v2:
                    continue
                try:
                    if _s6_counter:
                        s6_in_swap_pass = True
                    delta = _swap_delta(mp, u1, u2, v1, v2, beta,
                                        rv=(rv if _injective else None))
                except _S6SwapShareLimit:
                    # The unfinished candidate is discarded; no mapping change is committed.
                    # [Step 1] the SHARE cap fired mid-delta: the search is capped.
                    swap_capped = True
                    break
                except _S6SwapPairLimit:
                    exhausted = True
                    break
                finally:
                    s6_in_swap_pass = False
                swap_cand_evaluated += 1
                if _s6_counter:
                    _swap_cand_ids.append((u1, u2))
                if delta > _EPS:
                    mp[u1] = v2
                    mp[u2] = v1
                    if _injective:
                        rv[v2] = u1
                        rv[v1] = u2
                    improved = True
            if exhausted or not improved:
                break
        return mp, exhausted

    seed_matrix = matrix
    if bool(getattr(P, "MATCH_ALIGN_RELATIONAL_SEED", False)) and has_edges and not _sparse:
        seed_matrix = _relational_seed_matrix(matrix, nodes_a, nodes_b,
                                               edges_a, edges_b)
    # [M43 / 1b] `_canonical` is ON exactly when the caller supplied a candidate set: then the
    # matrix has zeros the caller never scored, and the tie-break makes the chosen optimum a
    # function of the candidate values alone -- not of the storage form or the decomposition.
    _canon = cands is not None
    mapping = (_assign_sparse(seed_matrix, nodes_a, nodes_b, unmatched_cost=unmatched_cost,
                              canonical=_canon)
               if _sparse else
               _assign(seed_matrix, nodes_a, nodes_b, unmatched_cost=unmatched_cost,
                       canonical=_canon))

    # =====================================================================================
    # [M60 / PART 5] THE CORRESPONDENCE LAYER -- variable similarity INSIDE one view-pair.
    # =====================================================================================
    # A row-relative score is trusted only when the best cell beats the runner-up by a margin
    # AND clears a floor; a flat or weak row ABSTAINS.  The abstention removes that row's
    # commitment from the ALIGNMENT it seeds -- nothing else.  In particular:
    #
    #   * the scalar is NOT rescaled: `matrix`, `nodes_a`/`nodes_b` and every mass are
    #     untouched, so the pair score stays absolute and calibrated (one ruler across
    #     objects and views);
    #   * an abstaining row's nodes stay in the mapping's DOMAIN -- they simply carry no
    #     correspondence, so their placement still votes at ZERO node credit.
    #
    # DEFAULT OFF, and the off path does not execute a single statement of this block, so the
    # shipped score is bit-identical (pinned by tests/test_m60_p5_correspondence.py).
    #: the A-nodes the layer abstained on, carried out for the SCORING charge (STEP 5b).
    _abstained_nodes_out: Tuple[int, ...] = ()
    #: [M61 / STEP 5d] the A-nodes a DISTINCT-but-weak row was kept for.  They stay in the mapping
    #: at zero node credit and their incident edges are measured, instead of being dropped at
    #: chance.  Empty unless `MATCH_KEEP_DISTINCT` is on.
    _kept_distinct_out: Tuple[int, ...] = ()
    #: [M61 / STEP 5d] `MATCH_KEEP_DISTINCT` may run WITHOUT the 5b layer: it is a different
    #: question (which rows are matchable) from the charge (what an abstention costs), and the
    #: pre-registration says they never stack.
    if bool(getattr(P, "MATCH_CORRESPONDENCE", False)) or bool(
            getattr(P, "MATCH_KEEP_DISTINCT", False)):
        from matching.correspondence import classify_row
        _abst_rows: List[int] = []
        _kept_distinct_rows: List[int] = []
        _committed = 0
        _n_rows = len(cands or ()) if _sparse else len(matrix)
        for _i in range(_n_rows):
            #: [R3.a] the row the DECISION sees: every kind-compatible cell from the PRE-CLIP grid,
            #: values allowed <= 0.  This is the rule's own statement ("the margin is computed
            #: before the at-chance clip") finally implemented.  With the flag off `_preclip` is
            #: None and the shipped row-building is used unchanged, so the off path is identical.
            if _preclip is not None:
                _r = _preclip[_i]
            elif _sparse:
                _r = {nodes_b[_j]: float(_v) for _j, _v in (cands[_i] or ()) if float(_v) > 0.0}
            else:
                _r = {nodes_b[_j]: float(matrix[_i][_j])
                      for _j in range(len(nodes_b)) if float(matrix[_i][_j]) > 0.0}
            _dec, _cls = classify_row(_r)
            if _cls == "distinct_weak":
                #: [STEP 5d] counted whether or not the flag keeps it, so the measurement can say
                #: how many rows the rule WOULD have kept before the flag is turned on.
                _CORRESPONDENCE_STATS["distinct_weak"] = \
                    _CORRESPONDENCE_STATS.get("distinct_weak", 0) + 1
            if _cls == "distinct_weak" and not _dec.abstained:
                _kept_distinct_rows.append(_i)
            elif _dec.abstained:
                _abst_rows.append(_i)
                #: [M61 / STEP 5c.d] THE ABSTENTION'S REASON, counted.  A gate that abstains on
                #: most rows is itself a suspect, and the three reasons mean different things:
                #: `empty`/`below_floor` = no above-chance evidence at all; `flat` = evidence that
                #: cannot choose (ambiguity).  They cannot be fixed by the same change, so they
                #: must not share one counter.
                _reason = str(_dec.reason or "").split("(")[0]
                _CORRESPONDENCE_STATS["reason_" + _reason] = \
                    _CORRESPONDENCE_STATS.get("reason_" + _reason, 0) + 1
            else:
                _committed += 1
        _abst_nodes_t = tuple(sorted(nodes_a[_i] for _i in _abst_rows))
        #: [M61 / STEP 5d] THE KEPT ROWS, carried out so the SCORER can keep them in the mapping
        #: at zero node credit instead of dropping them at chance (`objective.py`).  Empty unless
        #: the flag is on, so the shipped path is bit-identical.
        _kept_distinct_t = tuple(sorted(nodes_a[_i] for _i in _kept_distinct_rows))
        #: [M61 / STEP 5b] THE SEED IS NEVER MASKED, UNDER ANY CHARGE NAME.
        #
        #: STEP 5 measured that this block's original seed-masking was overruled by refinement
        #: (2979 rows seen, 2020 abstained, final score identical to OFF).  Under the registered
        #: rule the masking was the WRONG FIX rather than an incomplete one: zeroing a row is how
        #: a node loses its correspondence, and an abstention must never do that.  Measured, with
        #: this block masking the seed: the seed assignment drops to {} and the final mapping to
        #: {} (see the mutation log in Topology/M61_STEP5B_MEASURE.md).  So the layer now records
        #: WHAT IT ABSTAINED ON and the charge is made once, at scoring level, where the three
        #: arms read the same alignment and are therefore comparable.
        _abstained_nodes_out = _abst_nodes_t
        _kept_distinct_out = _kept_distinct_t
        _CORRESPONDENCE_STATS["rows"] += _n_rows
        _CORRESPONDENCE_STATS["abstained"] += len(_abst_rows)
        _CORRESPONDENCE_STATS["committed"] += _committed
        _CORRESPONDENCE_STATS["changed"] += 1 if _abst_rows else 0

    rounds_used = 0
    budget_exhausted = False
    if has_edges and rounds > 1:
        n_ref = max(1, rounds - 1)
        best_mapping = dict(mapping)
        best_objective = _objective(mapping, final_beta)
        current_objective = best_objective
        seen: Set[Tuple[Tuple[int, int], ...]] = {
            tuple(sorted(mapping.items()))
        }
        for round_index in range(max(0, rounds - 1)):
            if max_pair_evals is not None and pair_evals >= max_pair_evals:
                budget_exhausted = True
                break
            rev = {v: u for u, v in mapping.items()}

            def rel_weight(i: int, j: int, _mapping=mapping, _rev=rev) -> float:
                # [A2] the candidate is evaluated in the world it induces
                u = nodes_a[i]
                v = nodes_b[j]
                val = _rel(u, v, _mapping, _rev, candidate=(u, v))
                #: [M66] the matrix cell already carries f; scaling rel by the same f
                #: keeps q = f*(cc*(1-beta) + beta*rel) -- one weight, both terms.
                return _pwf(u, v) * val if _pwf is not None else val

            if conjunction and anneal:
                # Pre-registered schedule: beta_k = (k+1)/(rounds-1),
                # k=0..rounds-2, so the last refinement round runs at 1.0.
                beta_k = min(1.0, (round_index + 1) / n_ref)
            elif conjunction:
                beta_k = 1.0
            else:
                beta_k = float(systematicity_weight)
            #: [M61 / STEP 5 + 5b]  STEP 5 found that refinement re-reads this RAW matrix, so a
            #: row the layer abstained on at the seed is RESTORED on the first round -- the mask
            #: reached the seed and was overruled (2979 rows seen, 2020 abstained, final score
            #: identical to OFF to the last digit).  That is a real finding, but under the
            #: PRE-REGISTERED RULE (Topology/M61_STEP5B_RULE.md, rule 1) it is the CORRECT
            #: behaviour: an abstention is the ABSENCE OF A MEASUREMENT and must NEVER delete a
            #: node from the mapping.  So refinement and the prune keep reading `matrix`, and the
            #: abstention is charged at SCORING level where the three arms are commensurable.
            #: Reading `matrix` here is bit-identical to the shipped path.
            new_mapping = (_assign_sparse(
                matrix, nodes_a, nodes_b, rel_weight,
                beta=beta_k, unmatched_cost=unmatched_cost, canonical=_canon)
                if _sparse else _assign(
                matrix, nodes_a, nodes_b, rel_weight,
                beta=beta_k,
                skip_zero=bool(budget_refinement_only),
                unmatched_cost=unmatched_cost,
                canonical=_canon,
            ))
            # the coupled moves: the relations may change WHO PAIRS
            new_mapping, exhausted = _swap_pass(new_mapping, final_beta)
            if exhausted:
                budget_exhausted = True
            rounds_used += 1
            key = tuple(sorted(new_mapping.items()))
            if key in seen:
                # [A3] a repeated mapping ends the search ONLY when the
                # schedule has run out.  Breaking earlier (as the old
                # `if new_mapping == mapping: break` did) stopped the
                # ANNEAL at a beta below the final one and then scored the
                # result at the final beta -- a mapping optimised for one
                # relational weight and judged at another.
                if not (conjunction and anneal) or beta_k >= final_beta - _EPS:
                    break
            seen.add(key)
            objective = _objective(new_mapping, final_beta)
            if objective > best_objective + _EPS:
                best_objective = objective
                best_mapping = dict(new_mapping)
            if objective > current_objective + _EPS:
                # [A3] a round that does not improve is not accepted
                current_objective = objective
                mapping = new_mapping
            elif key == tuple(sorted(mapping.items())):
                break
        mapping = best_mapping

    # 2. Final quality and the unmatched floor, as a FIXED POINT.
    #    [A7] the relations are re-read against the mapping that SURVIVED
    #    the pruning: the old code read them against the pre-pruning map, so
    #    a pair kept the credit of a partner that had just been dropped.
    filtered = dict(mapping)
    quality: Dict[int, float] = {}
    for _pass in range(_PRUNE_PASSES):
        rev_filtered = {v: u for u, v in filtered.items()}
        new_filtered: Dict[int, int] = {}
        new_quality: Dict[int, float] = {}
        for u, v in sorted(filtered.items()):
            #: [M61 / STEP 5b] see the note at the refinement call: the prune also reads the RAW
            #: matrix, because the abstention is charged at SCORING level and must never delete.
            s = (matrix[idx_a[u]].get(idx_b[v], 0.0) if _sparse
                 else matrix[idx_a[u]][idx_b[v]])
            if s <= 0.0:
                continue
            if has_edges:
                rel = _rel(u, v, filtered, rev_filtered)
                if _pwf is not None:
                    rel = _pwf(u, v) * rel
            else:
                rel = _pwf(u, v) if _pwf is not None else 1.0
            # [M15 / item 6] the SAME rule in the prune: a degree-0 pair is not
            # dropped for having no relations to check.
            if _degree0_neutral() and not inc_a.get(u) and not inc_b.get(v):
                q = float(s)
            else:
                q = s * (1.0 - final_beta) + final_beta * rel
            if q <= unmatched_cost:
                continue
            new_filtered[u] = v
            new_quality[u] = q
        settled = (new_filtered == filtered)
        filtered = new_filtered
        quality = new_quality
        if settled:
            break

    sys_conj, fwd, bwd = systematicity(filtered, edges_a, edges_b)
    n_match = len(filtered)
    node_cov = (2.0 * n_match) / float(len(nodes_a) + len(nodes_b))
    unmatched_a = tuple(u for u in nodes_a if u not in filtered)
    unmatched_b = tuple(v for v in nodes_b if v not in set(filtered.values()))

    return Alignment(
        mapping=dict(sorted(filtered.items())),
        quality=quality,
        systematicity=sys_conj,
        fwd_edge_cov=fwd,
        bwd_edge_cov=bwd,
        node_coverage=node_cov,
        unmatched_a=unmatched_a,
        unmatched_b=unmatched_b,
        rounds_used=rounds_used,
        budget_exhausted=budget_exhausted,
        swap_evals=swap_evals,
        swap_rel_calls=swap_rel_calls,
        pair_evals=pair_evals,
        swap_capped=swap_capped,
        swap_cand_total=swap_cand_total,
        swap_cand_evaluated=swap_cand_evaluated,
        swap_cand_evaluated_ids=tuple(_swap_cand_ids),
        abstained_nodes=_abstained_nodes_out,
        kept_distinct_nodes=_kept_distinct_out,
    )
