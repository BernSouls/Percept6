"""M56 PART 1 -- THE MATCHER OBJECTIVE, REBUILT FROM FIRST PRINCIPLES.

WHY THIS MODULE EXISTS.  The retired objective (kept as the named arm
``MATCH_OBJECTIVE = "pooled_dice"``) was

    2 * (node_credit + w * edge_credit) / (|A| + |B| + |E_A| + |E_B|)

and it is wrong in three ways that were measured, not guessed:

  * the stored view's RAW EDGE COUNT is a linear term of the denominator, so the score ranks
    candidates by how sparse their graph is (tomato/1: truth 4,306 edges against an impostor's
    2,523 loses with the HIGHER node credit; the pooled column mean correlates -0.995 with the
    held-out edge count);
  * node similarity sits at ~0.86 for a true pair AND for an impostor, because the aligner picks
    the best of hundreds of candidates of the same lens class -- the credit is not above chance;
  * the dense content a place carries was either absent or padded into the global denominator.

THE PRINCIPLE, term by term.

(a) CHANCE-CORRECTED CREDIT.  A node's credit is its similarity ABOVE what the same lens class
    gets against RANDOM nodes of the other graph::

        chance_c = mean over (u in A_c, v in B_c) of sim(u, v)
        credit   = clip((sim - chance_c) / (1 - chance_c), 0, 1)

    A pair at chance earns exactly 0 and is dropped from the mapping; the aligner may leave
    nodes unmatched.  An edge pair is corrected the same way, against the mean typed similarity
    of sampled random pairs of the SAME edge type.  A type whose similarity is 1.0 for every
    random pair (a presence-only relation: a count, not physics) can never earn and leaves the
    mass.

(b) EVERY TERM ON ITS OWN MASS, PER SIDE.  Node coverage of the query ``NC / |A|``, node
    coverage of the stored view ``NC / |B|``, and edge coverage of each side.  A one-to-one
    correspondence can preserve at most ``min(|E_A|, |E_B|)`` relations, so each side is charged
    its own relation mass UP TO THAT CAPACITY: padding a stored graph with unmatched edges can
    move the score only until the stored side reaches the query's mass, and never past it.  The
    terms are combined by their GEOMETRIC MEAN, so no raw candidate edge count is a linear term
    of the score and a zero term cannot be hidden by a large one.

(c) PER-PLACE SCORING IN THE PLACE'S FRAME.  Each matched sparse place is scored on its own
    content -- its dense nodes, by local bearing, normalised distance and scale ratio (the
    ``DENSE_IN_PLACE`` vectors) -- and the places are combined by their own masses.  See
    ``matching.placement_join.place_frame_scores``.

EVERY SUM IS ORDER-INDEPENDENT (``math.fsum``) and every reduction is symmetric in the two
sides, so the same pair scores identically whichever side is called the query and whatever
order the edge lists arrive in.
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.types import UNDIRECTED_EDGE_TYPES

#: How many edges per side and per type are sampled for the edge chance level. The sample uses a
#: fixed, stable seed over the canonically sorted edge list of each side, so it does not depend on
#: edge arrival order. The full cross product is taken, which is symmetric when sides are swapped.
EDGE_CHANCE_SAMPLE: int = 24
#: Fixed seed for the edge-null subsampling. Per edge type this is mixed with a stable SHA-256
#: digest of the canonical type key, never Python's process-randomized hash().
EDGE_CHANCE_SEED: int = 20261202

#: A chance level at (or within this of) 1.0 means the relation carries no graded information.
_ONE_EPS: float = 1e-12

#: A chance-corrected credit that does not exceed this IS AT CHANCE.  The mean of many identical
#: readings is not always bit-identical to one reading, and a pair that beats its class mean by
#: less than floating-point noise must not be kept on the strength of that noise.
_AT_CHANCE_EPS: float = 1e-12


# ---------------------------------------------------------------------------------------------
# (a) NODES
# ---------------------------------------------------------------------------------------------
def class_blocks(kinds_a: Sequence[Any], kinds_b: Sequence[Any]
                 ) -> Dict[Any, Tuple[List[int], List[int]]]:
    """class -> (row indices in A, column indices in B), for the classes present on BOTH sides."""
    ca: Dict[Any, List[int]] = {}
    for i, k in enumerate(kinds_a):
        ca.setdefault(k, []).append(i)
    cb: Dict[Any, List[int]] = {}
    for j, k in enumerate(kinds_b):
        cb.setdefault(k, []).append(j)
    return {k: (ca[k], cb[k]) for k in sorted(set(ca) & set(cb), key=str)}


def class_chance_levels(grid: "np.ndarray", kinds_a: Sequence[Any], kinds_b: Sequence[Any]
                        ) -> Dict[Any, float]:
    """The chance level of every node class: the mean similarity of a RANDOM pair of that class.

    The mean is taken over the whole cross product of the class, with ``math.fsum`` (exactly
    rounded, so it does not depend on the order the pairs are visited in and is identical for
    the transposed grid).
    """
    out: Dict[Any, float] = {}
    for k, (ia, ib) in class_blocks(kinds_a, kinds_b).items():
        blk = grid[np.ix_(ia, ib)]
        n = int(blk.size)
        out[k] = (math.fsum(blk.ravel().tolist()) / n) if n else 0.0
    return out


def corrected_grid(grid: "np.ndarray", kinds_a: Sequence[Any], kinds_b: Sequence[Any],
                   chance: Dict[Any, float]) -> "np.ndarray":
    """``clip((sim - chance_c) / (1 - chance_c), 0, 1)`` inside each class block; 0 elsewhere.

    A class whose chance level is 1.0 (every random pair of that class is identical) carries no
    evidence and earns 0, rather than dividing by zero.
    """
    out = np.zeros(grid.shape, dtype=np.float64)
    for k, (ia, ib) in class_blocks(kinds_a, kinds_b).items():
        ch = float(chance.get(k, 0.0))
        if ch >= 1.0 - _ONE_EPS:
            continue
        blk = grid[np.ix_(ia, ib)]
        vals = np.clip((blk - ch) / (1.0 - ch), 0.0, 1.0)
        vals[vals <= _AT_CHANCE_EPS] = 0.0
        out[np.ix_(ia, ib)] = vals
    return out


def corrected_credit(raw: float, chance: Optional[float]) -> float:
    """One chance-corrected credit in [0, 1]; ``None`` (no chance reference) earns 0."""
    if chance is None:
        return 0.0
    ch = float(chance)
    if ch >= 1.0 - _ONE_EPS:
        return 0.0
    v = (float(raw) - ch) / (1.0 - ch)
    if v <= _AT_CHANCE_EPS:
        return 0.0
    return float(min(1.0, v))


def node_similarity_grid(na: Sequence[int], nb: Sequence[int], sigs_a: Any, sigs_b: Any
                         ) -> "np.ndarray":
    """The ``|na| x |nb|`` node-similarity matrix over the SORTED node lists.

    A node with no signature is compared as ``None`` (the kernel's own answer for a missing
    signature is 0.0), so one unmeasured node cannot make the whole grid unavailable.
    """
    from matching.signature_matrix import signature_similarity_matrix
    from memory.cores import _sig_similarity

    ga = [(sigs_a.get(n) or (None, None))[1] for n in na]
    gb = [(sigs_b.get(n) or (None, None))[1] for n in nb]
    return np.asarray(signature_similarity_matrix(ga, gb, _sig_similarity), dtype=np.float64)


# ---------------------------------------------------------------------------------------------
# (a) EDGES
# ---------------------------------------------------------------------------------------------
def _edge_type_key(t: Any) -> Tuple[int, Any, str]:
    value = getattr(t, "value", None)
    return (0, value, "") if value is not None else (1, 0, str(t))


def canonical_edges(graph: Any) -> List[Tuple[int, int, Any]]:
    """The graph's edges in a canonical order that does not depend on the edge-list order."""
    out = [(int(x), int(y), et) for x, y, et in getattr(graph, "edges", ()) or ()]
    out.sort(key=lambda e: (_edge_type_key(e[2]), e[0], e[1]))
    return out


def stride_sample(items: Sequence[Any], m: int, seed: int = EDGE_CHANCE_SEED) -> List[Any]:
    """A seeded, deterministic sample of at most ``m`` items (the whole list if shorter).

    Callers provide canonically ordered items. Selected indices are sorted back into canonical
    order, so the sample is repeatable and downstream sums do not inherit RNG iteration order.
    """
    n = len(items)
    m = int(m)
    if m <= 0 or n <= 0:
        return []
    if n <= m:
        return list(items)
    rng = random.Random(int(seed))
    indices = sorted(rng.sample(range(n), m))
    return [items[i] for i in indices]


def _type_seed(seed: int, key: Tuple[int, Any, str]) -> int:
    """Stable per-type seed; do not use hash(), which is salted between Python processes."""
    digest = hashlib.sha256(repr(key).encode("utf-8", "replace")).digest()
    mixed = int.from_bytes(digest[:8], "big") ^ int(seed)
    return mixed & ((1 << 64) - 1)


def edge_chance_levels(a: Any, b: Any, sample: int = EDGE_CHANCE_SAMPLE,
                       seed: int = EDGE_CHANCE_SEED
                       ) -> Dict[Tuple[int, Any, str], Optional[float]]:
    """type -> the mean typed similarity of a RANDOM pair of edges of that type across the sides.

    ``None`` means the type has no comparable counterpart (it is not charged and cannot earn);
    ``1.0`` means a presence-only relation (a count, not physics: not charged, cannot earn).
    Both sides use the same fixed per-type seed over canonical edge lists, and the full cross
    product is taken, so the level is repeatable and symmetric in the two sides.
    """
    from matching.joint_mcs import edge_pair_credit

    ea: Dict[Tuple[int, Any, str], List[Tuple[int, int, Any]]] = {}
    for e in canonical_edges(a):
        ea.setdefault(_edge_type_key(e[2]), []).append(e)
    eb: Dict[Tuple[int, Any, str], List[Tuple[int, int, Any]]] = {}
    for e in canonical_edges(b):
        eb.setdefault(_edge_type_key(e[2]), []).append(e)
    out: Dict[Tuple[int, Any, str], Optional[float]] = {}
    for key in sorted(set(ea) & set(eb)):
        type_seed = _type_seed(int(seed), key)
        sa = stride_sample(ea[key], int(sample), seed=type_seed)
        sb = stride_sample(eb[key], int(sample), seed=type_seed)
        vals: List[float] = []
        for x, y, et in sa:
            for u, v, _et2 in sb:
                raw = edge_pair_credit(a, b, x, y, u, v, et)
                if raw is None:
                    continue                       # incomparable: neither credited nor charged
                vals.append(float(raw))
        out[key] = (math.fsum(vals) / len(vals)) if vals else None
    return out


#: One set of chance levels per graph PAIR, whichever direction asks first.  The levels are
#: symmetric in the two sides, so the forward and the reverse pass of one pair read the same
#: numbers instead of computing them twice; the graphs are held in the entry so an `id()` cannot
#: be recycled under a live key.
_CHANCE_MEMO: "OrderedDict[Tuple[int, int, int, int], Tuple[Any, Any, Dict[Any, Any], Dict[Any, Any]]]" = \
    OrderedDict()
_CHANCE_MEMO_MAX: int = 4


def pair_chance_levels(a: Any, b: Any, na: Sequence[int], nb: Sequence[int],
                       sigs_a: Any, sigs_b: Any, grid: Optional["np.ndarray"] = None,
                       sample: int = EDGE_CHANCE_SAMPLE, seed: int = EDGE_CHANCE_SEED,
                       ) -> Tuple[Dict[Any, float], Dict[Tuple[int, Any, str], Optional[float]]]:
    """(node chance levels, edge chance levels) for one pair, sample protocol and seed."""
    sample_key, seed_key = int(sample), int(seed)
    for key in ((id(a), id(b), sample_key, seed_key),
                (id(b), id(a), sample_key, seed_key)):
        ent = _CHANCE_MEMO.get(key)
        if ent is not None and ((ent[0] is a and ent[1] is b) or (ent[0] is b and ent[1] is a)):
            _CHANCE_MEMO.move_to_end(key)
            return ent[2], ent[3]
    if grid is None:
        grid = node_similarity_grid(na, nb, sigs_a, sigs_b)
    ka = [(sigs_a.get(n) or (None,))[0] for n in na]
    kb = [(sigs_b.get(n) or (None,))[0] for n in nb]
    node_chance = class_chance_levels(grid, ka, kb)
    edge_chance = edge_chance_levels(a, b, sample=sample, seed=seed)
    key = (id(a), id(b), sample_key, seed_key)
    _CHANCE_MEMO[key] = (a, b, node_chance, edge_chance)
    while len(_CHANCE_MEMO) > _CHANCE_MEMO_MAX:
        _CHANCE_MEMO.popitem(last=False)
    return node_chance, edge_chance


def chargeable_types(edge_chance: Dict[Tuple[int, Any, str], Optional[float]]) -> set:
    """The edge types that can earn: a chance reference exists and it is below 1."""
    return {k for k, v in edge_chance.items() if v is not None and float(v) < 1.0 - _ONE_EPS}


def edge_credit_and_mass(a: Any, b: Any, mapping: Dict[int, int],
                         edge_chance: Dict[Tuple[int, Any, str], Optional[float]]
                         ) -> Dict[str, Any]:
    """The edge pieces of one mapping: credit, both sides' masses, and the counts behind them.

    ``credit`` is the chance-corrected credit of every relation the mapping preserves, summed
    order-independently.  ``mass_a`` / ``mass_b`` are the sides' own relation masses: the edges
    of a chargeable type, minus the preserved pairs that are incomparable (the tree's rule: a
    relation with no common ontology is neither credited nor charged).  A preserved pair that
    earns 0 because it sits at chance IS charged -- failing to explain a relation is evidence
    against the correspondence, which is the whole point of a coverage.
    """
    from matching.joint_mcs import edge_key, edge_pair_credit

    charge = chargeable_types(edge_chance)
    b_und = {(min(x, y), max(x, y), et) for x, y, et in b.edges if et in UNDIRECTED_EDGE_TYPES}
    b_dir = {(x, y, et) for x, y, et in b.edges if et not in UNDIRECTED_EDGE_TYPES}
    credits: List[float] = []
    raws: List[float] = []
    incomparable = 0
    n_preserved = 0
    n_presence_only = 0
    for x, y, et in sorted(a.edges, key=edge_key):
        u, v = mapping.get(x), mapping.get(y)
        if u is None or v is None:
            continue
        if et in UNDIRECTED_EDGE_TYPES:
            target = (min(u, v), max(u, v), et)
            present = target in b_und
        else:
            target = (u, v, et)
            present = target in b_dir
        if not present:
            continue
        if _edge_type_key(et) not in charge:
            n_presence_only += 1
            continue
        raw = edge_pair_credit(a, b, x, y, u, v, et)
        if raw is None:
            incomparable += 1
            continue
        n_preserved += 1
        raws.append(float(raw))
        credits.append(corrected_credit(float(raw), edge_chance.get(_edge_type_key(et))))
    mass_a = sum(1 for e in a.edges if _edge_type_key(e[2]) in charge) - incomparable
    mass_b = sum(1 for e in b.edges if _edge_type_key(e[2]) in charge) - incomparable
    return {"credit": math.fsum(credits), "raw_credit": math.fsum(raws),
            "mass_a": max(0, int(mass_a)), "mass_b": max(0, int(mass_b)),
            "n_preserved": int(n_preserved), "n_incomparable": int(incomparable),
            "n_presence_only": int(n_presence_only)}


# ---------------------------------------------------------------------------------------------
# (b) THE COMBINATION
# ---------------------------------------------------------------------------------------------
def geometric_mean(terms: Sequence[float]) -> float:
    """The geometric mean of the MEASURED terms; an empty set of terms is 0.0.

    ``math.fsum`` over the logs keeps the result independent of the order the terms arrive in,
    and the two sides' terms are themselves symmetric, so the number does not depend on which
    side was called the query.
    """
    vals = [float(t) for t in terms]
    if not vals:
        return 0.0
    if any(t <= 0.0 for t in vals):
        return 0.0
    return float(math.exp(math.fsum(math.log(t) for t in vals) / float(len(vals))))


def edge_coverages(credit: float, mass_a: int, mass_b: int) -> Tuple[Optional[float], Optional[float]]:
    """(coverage of A, coverage of B) -- each side's credit over its own mass, capped at the
    correspondence capacity ``min(mass_a, mass_b)``.  ``None`` when a side has no chargeable
    relation at all (an unmeasured term is not a zero)."""
    cap = min(int(mass_a), int(mass_b))
    if cap <= 0:
        return None, None
    cov = float(credit) / float(cap)
    return cov, cov


# ---------------------------------------------------------------------------------------------
# THE OBJECTIVE OVER A GIVEN MAPPING
# ---------------------------------------------------------------------------------------------
def chance_corrected_objective(a: Any, b: Any, sigs_a: Any, sigs_b: Any,
                               mapping: Dict[int, int], *,
                               grid: Optional["np.ndarray"] = None,
                               node_chance: Optional[Dict[Any, float]] = None,
                               edge_chance: Optional[Dict[Tuple[int, Any, str], Optional[float]]] = None,
                               joined: Optional[Tuple[Any, Any]] = None,
                               sample: int = EDGE_CHANCE_SAMPLE,
                               seed: int = EDGE_CHANCE_SEED,
                               ) -> Tuple[float, Dict[str, Any]]:
    """(score, record) of the rebuilt objective for one mapping.  Pure: no aligner is run here.

    ``grid`` is the ``|A| x |B|`` node-similarity matrix over the SORTED node lists; it is built
    here when the caller has none.  ``joined`` is the pair of JOINED graphs (the dense layer
    attached to the places) when the per-place term is to be measured.
    """
    na = sorted(int(n) for n in a.nodes)
    nb = sorted(int(n) for n in b.nodes)
    ka = [(sigs_a.get(n) or (None,))[0] for n in na]
    kb = [(sigs_b.get(n) or (None,))[0] for n in nb]
    if grid is None:
        grid = node_similarity_grid(na, nb, sigs_a, sigs_b)
    if node_chance is None:
        node_chance = class_chance_levels(grid, ka, kb)
    if edge_chance is None:
        edge_chance = edge_chance_levels(a, b, sample=sample, seed=seed)

    ia = {n: i for i, n in enumerate(na)}
    ib = {n: j for j, n in enumerate(nb)}
    cc = corrected_grid(grid, ka, kb, node_chance)
    kept: Dict[int, int] = {}
    dropped = 0
    node_credits: List[float] = []
    for u, v in sorted(mapping.items()):
        u, v = int(u), int(v)
        if u not in ia or v not in ib:
            dropped += 1
            continue
        c = float(cc[ia[u], ib[v]])
        if c <= 0.0:
            dropped += 1                      # a pair at chance earns 0 and leaves the mapping
            continue
        kept[u] = v
        node_credits.append(c)
    node_credit = math.fsum(node_credits)
    cov_na = (node_credit / len(na)) if na else None
    cov_nb = (node_credit / len(nb)) if nb else None

    e = edge_credit_and_mass(a, b, kept, edge_chance)
    e_credit, mass_a, mass_b = float(e["credit"]), int(e["mass_a"]), int(e["mass_b"])
    cov_ea, cov_eb = edge_coverages(e_credit, mass_a, mass_b)

    place_term: Optional[float] = None
    place_record: Optional[Dict[str, Any]] = None
    if joined is not None and joined[0] is not None and joined[1] is not None:
        from matching import placement_join as PJ
        place_term, place_record = PJ.place_frame_scores(kept, joined[0], joined[1])

    terms: List[Tuple[str, Optional[float]]] = [
        ("node_query", cov_na), ("node_stored", cov_nb),
        ("edge_query", cov_ea), ("edge_stored", cov_eb),
        ("place", place_term),
    ]
    measured = [float(v) for _k, v in terms if v is not None]
    score = geometric_mean(measured)
    record: Dict[str, Any] = {
        "objective": "chance_corrected",
        "terms": {k: (None if v is None else float(v)) for k, v in terms},
        "measured_terms": [k for k, v in terms if v is not None],
        "score": float(score),
        "node": {"credit": float(node_credit), "mass_a": len(na), "mass_b": len(nb),
                 "n_mapped": len(kept), "n_dropped_at_chance": int(dropped),
                 "mapping": {int(u): int(v) for u, v in kept.items()},
                 "chance": {str(k): float(v) for k, v in sorted(node_chance.items(), key=str)}},
        "edge": {"credit": float(e_credit), "raw_credit": float(e["raw_credit"]),
                 "mass_a": int(mass_a), "mass_b": int(mass_b),
                 "capacity": int(min(mass_a, mass_b)), "n_preserved": int(e["n_preserved"]),
                 "n_incomparable": int(e["n_incomparable"]),
                 "n_presence_only": int(e["n_presence_only"]),
                 "chance_sample": int(sample), "chance_seed": int(seed),
                 "chance": {str(k): (None if v is None else float(v))
                            for k, v in sorted(edge_chance.items(), key=str)}},
        "place": place_record,
    }
    return float(score), record
