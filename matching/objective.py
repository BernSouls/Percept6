"""M56 PART 1 -- THE MATCHER OBJECTIVE, REBUILT FROM FIRST PRINCIPLES.

WHY THIS MODULE EXISTS. The retired objective (kept as the named arm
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

(a) CALIBRATED ALIGNER-NULL CREDIT.  A node's lens-class baseline is measured once from
    deterministic, unrelated stored-view pairs: run the real aligner on each pair and record the
    similarity of the pairs it matches.  This estimates the *best match the aligner typically
    obtains by searching many candidates*, not the mean of random cells in the scored pair::

        null_c   = mean aligned similarity for class c across unrelated reference pairs
        credit   = clip((sim - null_c) / (1 - null_c), 0, 1)

    The seed, reference IDs, class baselines and sample counts live in
    ``matching/objective_node_null.json``.  A pair at null or below receives exactly 0 and the
    corrected matrix is the one passed to the aligner, so such a node can remain unmatched.
    Edge credit uses a separately sampled typed-edge baseline, with the documented fixed seed.

(b) TERMS HAVE EXPLICIT MASSES.  The query and stored-node terms are ``credit / |A|`` and
    ``credit / |B|``.  Edge credit is deliberately a SINGLE symmetric term, ``credit / max(E_A,
    E_B)`` over chargeable relation masses, rather than duplicate edge terms with a shared
    denominator.  The per-place term is measured in its own frame and mass.

(c) A WEAK TERM LOWERS; IT DOES NOT ZERO THE SCORE.  The final score is the arithmetic mean of
    all measured terms.  A zero term contributes zero to that mean (rather than collapsing the
    product); unmeasured terms are omitted, not fabricated.  No raw candidate edge count is a
    linear final-score term.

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
import json
import math
import random
from collections import OrderedDict
from pathlib import Path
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
#: [M58 / PART 1a] THE PROFILE `chance_corrected` READS BY DEFAULT is the M58 one: calibrated
#: AFTER the front-end fixes, on 16 reserved objects that are excluded from the headline decision
#: set, and PROVEN to reproduce (19/19 lens classes to 1e-9, worst diff 0.000e+00, same flag
#: digest -- `python -m Topology.m58_calibrate_null --verify`).
#:
#: The M56 file was the default and is unusable on this tree: it lacks lens classes today's
#: estimator produces, so `chance_corrected` raised `KeyError: node-null profile lacks shared
#: lens classes: ColorBoundary` unless a caller monkeypatched this path (F9c), and it does not
#: reproduce here at all (19/23 classes return, 3 agree to 1e-9 -- F11).  The M56 and M57 files
#: stay on disk and stay loadable, so every earlier read can still be re-entered exactly.
NODE_NULL_PATH = Path(__file__).with_name("objective_node_null_m58.json")
#: [M58 / PART 3] THE NULL MUST BE CALIBRATED ON THE SAME GRAPH VIEW THE READ ALIGNS.  The M58
#: profile was aligned on `places_only`; the live place term reads the JOINED graph, whose node set
#: includes DENSE_FIELD, so the places-only null has no entry for that class and the dense path
#: died with `KeyError: node-null profile lacks shared lens classes: DENSE_FIELD` on its first
#: pair.  Declaring DENSE_FIELD "uncalibrated" would have been worse than the crash: the sentinel
#: is chance=1.0, i.e. every dense node earns zero credit, and the place term would have been
#: quietly dead while looking measured.  So the joined view has its own profile, and the DEFAULT
#: is chosen by the view actually being aligned.
NODE_NULL_PATH_JOINED = Path(__file__).with_name("objective_node_null_m58_joined.json")
#: [M57 / PART 5] The schema the loader accepts.  A tuple, not one string: the recalibrated
#: profile is a DIFFERENT file with a DIFFERENT distribution (5 lens classes the frozen one
#: carries are absent from today's estimator), and the loader must be able to tell them apart
#: while still refusing an unknown file.  Nothing about the frozen M56 profile changed.
NODE_NULL_SCHEMA = "m56-unrelated-aligner-best-v1"
NODE_NULL_SCHEMAS = (NODE_NULL_SCHEMA, "m57-unrelated-aligner-best-v1",
                     "m58-unrelated-aligner-best-v1",
                     #: [M58 / PART 3] the JOINED-view profile: same estimator, aligned on the
                     #: graph that includes the dense node set, which is the view the live place
                     #: term reads.  A separate schema because it is a different node set.
                     "m58-unrelated-aligner-best-joined-v1")


_NODE_NULL_CACHE: Optional[Dict[str, Any]] = None


def load_node_null_profile(path: Optional[Path] = None,
                           joined: Optional[bool] = None) -> Dict[str, Any]:
    """Load the frozen, seeded unrelated-object aligner null exactly once per process.

    [M58 / PART 3] `joined` selects the profile calibrated on the graph INCLUDING the dense node
    set.  `None` means "whichever the caller's graph view implies", read from the switch that
    built the graph (`PLACEMENT_DENSE_JOIN`), so the two cannot be run out of step by a harness
    that forgets to pass a view.
    """
    global _NODE_NULL_CACHE
    if joined is None:
        import parameters as _P
        joined = bool(getattr(_P, "PLACEMENT_DENSE_JOIN", False))
    if path is None and _NODE_NULL_CACHE is not None and _NODE_NULL_CACHE.get("aligner_view") == (
            "joined" if joined else "places_only"):
        return _NODE_NULL_CACHE
    if path is None:
        path = NODE_NULL_PATH_JOINED if joined else NODE_NULL_PATH
    p = Path(path) if path is not None else NODE_NULL_PATH
    with p.open(encoding="utf-8") as fh:
        profile = json.load(fh)
    if profile.get("schema") not in NODE_NULL_SCHEMAS:
        raise ValueError(f"unsupported node-null schema in {p}: {profile.get('schema')!r}")
    # M58 uses separate empirical profiles for the sparse places-only graph and the
    # joined graph that includes DENSE_FIELD. Reject stale/misnamed profiles rather than
    # silently pretending a places-only calibration covers dense nodes.
    if profile.get("schema", "").startswith("m58-"):
        expected_view = "joined" if joined else "places_only"
        actual_view = profile.get("aligner_view")
        if actual_view != expected_view:
            raise ValueError(
                f"node-null profile view mismatch in {p}: expected {expected_view!r}, "
                f"found {actual_view!r}; recalibrate with the matching graph view")
    values = profile.get("null_by_lens_class")
    counts = profile.get("samples_by_lens_class")
    uncalibrated = profile.get("uncalibrated_lens_classes", [])
    if (not isinstance(values, dict) or not isinstance(counts, dict) or not values
            or not isinstance(uncalibrated, list)
            or any(not isinstance(name, str) or not name for name in uncalibrated)):
        raise ValueError(f"incomplete node-null profile: {p}")
    if len(set(uncalibrated)) != len(uncalibrated):
        raise ValueError(f"duplicate uncalibrated class in node-null profile: {p}")
    overlap = sorted(set(values) & set(uncalibrated))
    if overlap:
        raise ValueError(f"classes cannot be both calibrated and uncalibrated: {overlap}")
    if set(counts) != set(values) | set(uncalibrated):
        raise ValueError("node-null sample counts must cover exactly the calibrated and "
                         "uncalibrated classes")
    for name, value in values.items():
        v = float(value)
        if not 0.0 <= v < 1.0:
            raise ValueError(f"invalid aligner-null for {name}: {value}")
        if int(counts.get(name, 0)) <= 0:
            raise ValueError(f"no calibration observations for lens class {name}")
    for name in uncalibrated:
        if int(counts.get(name, 0)) != 0:
            raise ValueError(f"uncalibrated lens class {name} has nonzero sample count")
    if path is None:
        _NODE_NULL_CACHE = profile
    return profile


def node_null_levels(kinds_a: Sequence[Any], kinds_b: Sequence[Any],
                     profile: Optional[Dict[str, Any]] = None) -> Dict[Any, float]:
    """Return calibrated nulls for shared classes; explicitly uncalibrated classes earn zero.

    A profile may name a class as uncalibrated when the unrelated reference pairs produced no
    aligned samples for it (for example, a class whose stored signatures are entirely ABSENT).
    Such a class gets the sentinel 1.0, which ``corrected_grid`` maps to zero credit. A class
    omitted from both profile lists is still an error: it was not accounted for by calibration.
    """
    p = profile if profile is not None else load_node_null_profile()
    values = p["null_by_lens_class"]
    uncalibrated = set(p.get("uncalibrated_lens_classes", ()))
    shared = sorted({str(k) for k in kinds_a} & {str(k) for k in kinds_b})
    missing = [name for name in shared if name not in values and name not in uncalibrated]
    if missing:
        raise KeyError("node-null profile lacks shared lens classes: " + ", ".join(missing))
    return {name: (float(values[name]) if name in values else 1.0) for name in shared}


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


#: [M70 / Phase 0] memo for `_chance_on_tau_scale`: the distinct (chance, tau) pairs
#: are few (one null per class x the profile's small tau table), so the exact scalar
#: map stays O(distinct pairs) instead of O(cells).
_CHANCE_SCALE_MEMO: Dict[Tuple[float, float], float] = {}


def _chance_on_tau_scale(ch: float, tau: float) -> float:
    """Raw-scale chance pushed through the EXACT tau map `_node_grid` applies to cells.

    [M70 / Phase 0] This is ``similarity(cell_deviance(ch), tau)`` computed with the
    SAME scalar functions in the SAME order as the grid's own transform, so a cell
    whose raw similarity equals its chance corrects to EXACTLY 0.0 for every tau --
    no ULP drift between two implementations of one formula.  ``ch <= 0`` maps to
    0.0 (the limit; ``cell_deviance`` would clamp to 1e-300 and leave a ~1e-34
    residue that is not exactly zero).
    """
    if ch <= 0.0:
        return 0.0
    if ch >= 1.0:
        return 1.0
    key = (float(ch), float(tau))
    hit = _CHANCE_SCALE_MEMO.get(key)
    if hit is None:
        from matching.feature_evidence import cell_deviance, similarity
        hit = float(similarity(cell_deviance(ch), tau))
        if len(_CHANCE_SCALE_MEMO) > 8192:
            _CHANCE_SCALE_MEMO.clear()
        _CHANCE_SCALE_MEMO[key] = hit
    return hit


def _block_chance(ch: float, tau_slice: Optional["np.ndarray"],
                  chance_slice: Optional["np.ndarray"],
                  shape: Tuple[int, ...]) -> Tuple["np.ndarray", "np.ndarray"]:
    """One class block's chance ON THE GRID'S SCALE + the unusable-baseline mask.

    ``chance_slice`` (per-cell raw chance) overrides the class scalar; ``tau_slice``
    then pushes every distinct (chance, tau) pair through :func:`_chance_on_tau_scale`
    -- the exact `_node_grid` map -- so chance and cells live on one scale.
    """
    if chance_slice is None:
        cells = np.full(shape, float(ch), dtype=np.float64)
        if tau_slice is not None:
            t = np.asarray(tau_slice, dtype=np.float64)
            out = np.empty(shape, dtype=np.float64)
            for tv in np.unique(t):
                out[t == tv] = _chance_on_tau_scale(float(ch), float(tv))
            cells = out
    else:
        cells = np.asarray(chance_slice, dtype=np.float64).reshape(shape)
        if tau_slice is not None:
            t = np.asarray(tau_slice, dtype=np.float64).reshape(shape)
            pairs = np.stack([cells.ravel(), t.ravel()], axis=1)
            uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
            vals = np.array([_chance_on_tau_scale(float(a), float(b)) for a, b in uniq],
                            dtype=np.float64)
            cells = vals[inv].reshape(shape)
    return cells, cells >= 1.0 - _ONE_EPS


def corrected_grid(grid: "np.ndarray", kinds_a: Sequence[Any], kinds_b: Sequence[Any],
                   null_by_class: Dict[Any, float], *,
                   tau_grid: Optional["np.ndarray"] = None,
                   chance_grid: Optional["np.ndarray"] = None) -> "np.ndarray":
    """``clip((sim - unrelated_aligner_null_c) / (1 - null_c), 0, 1)`` per shared class.

    The baseline is a frozen empirical profile of matched similarities from unrelated stored
    views, not a random-cell mean from this candidate pair. A class explicitly marked
    uncalibrated receives the sentinel null 1 and therefore zero credit; a class missing from
    both profile lists is an error. This avoids inventing an empirical baseline for classes the
    unrelated aligner never matched.

    [M70 / Phase 0] ``tau_grid`` (from ``_node_grid(..., return_tau=True)``) pushes the
    per-class null through the SAME per-cell tau map the grid cells went through, so an
    at-chance cell earns exactly 0.0 for every tau in [0.5, 3.0], symmetrically
    A->B == B->A.  ``chance_grid`` supplies a per-cell raw-scale chance instead of the
    class scalar (it too is tau-mapped when ``tau_grid`` is given).  BOTH default to
    None: that is the shipped Stage-5 arithmetic, byte-for-byte.
    """
    out = np.zeros(grid.shape, dtype=np.float64)
    for k, (ia, ib) in class_blocks(kinds_a, kinds_b).items():
        if k in null_by_class:
            ch = float(null_by_class[k])
        elif str(k) in null_by_class:
            ch = float(null_by_class[str(k)])
        else:
            raise KeyError(f"no unrelated-aligner null for lens class {k!r}")
        if ch >= 1.0 - _ONE_EPS:
            continue
        blk = grid[np.ix_(ia, ib)]
        if tau_grid is None and chance_grid is None:
            vals = np.clip((blk - ch) / (1.0 - ch), 0.0, 1.0)
        else:
            ch_cells, bad = _block_chance(
                ch,
                None if tau_grid is None else np.asarray(tau_grid)[np.ix_(ia, ib)],
                None if chance_grid is None else np.asarray(chance_grid)[np.ix_(ia, ib)],
                blk.shape)
            with np.errstate(divide="ignore", invalid="ignore"):
                vals = np.clip((blk - ch_cells) / (1.0 - ch_cells), 0.0, 1.0)
            vals[bad] = 0.0          # an unusable per-cell baseline earns zero credit
        vals[vals <= _AT_CHANCE_EPS] = 0.0
        out[np.ix_(ia, ib)] = vals
    return out


def unclipped_corrected_grid(grid: "np.ndarray", kinds_a: Sequence[Any], kinds_b: Sequence[Any],
                             null_by_class: Dict[Any, float], *,
                             tau_grid: Optional["np.ndarray"] = None,
                             chance_grid: Optional["np.ndarray"] = None) -> "np.ndarray":
    """The PRE-CLIP chance-corrected grid for the 5d classifier (R3.a / F3).

    ``corrected_grid`` CLIPS every cell to [0, 1] and zeroes at-chance, which makes below-null
    cells invisible: a row whose bulk sits at or below its class null reads ``empty``. The 5d
    rule requires the classifier to see the row AS GIVEN, i.e. BEFORE the clip, so values are
    allowed ``<= 0``.

    Differences from ``corrected_grid``:
      * NO clip and NO at-chance zeroing -- a below-null cell stays NEGATIVE.
      * CROSS-CLASS cells are NaN (masked), so they cannot enter a row's median/spread; only
        kind-compatible (same-class-on-both-sides) cells are live. ``corrected_grid`` leaves them
        at 0.0, which pollutes the row statistics.
      * A class with no null reference is left NaN (no fabricated baseline), matching the
        "never invent a baseline" rule.

    The shipped ``corrected_grid`` is UNCHANGED -- the alignment keeps scoring exactly as shipped;
    this grid is carried alongside for the 5d decision only.

    [M70 / Phase 0] ``tau_grid`` / ``chance_grid`` mean the same thing here as in
    :func:`corrected_grid`: chance is pushed through the exact per-cell tau map, so an
    at-chance cell is EXACTLY 0.0 (still unclipped, still can go negative, still NaN
    where no usable baseline exists).  Both default to None = shipped arithmetic.
    """
    out = np.full(grid.shape, np.nan, dtype=np.float64)
    for k, (ia, ib) in class_blocks(kinds_a, kinds_b).items():
        ch = None
        if k in null_by_class:
            ch = float(null_by_class[k])
        elif str(k) in null_by_class:
            ch = float(null_by_class[str(k)])
        if ch is None or ch >= 1.0 - _ONE_EPS:
            continue  # no usable null -> masked (NaN), never a fabricated baseline
        blk = grid[np.ix_(ia, ib)]
        if tau_grid is None and chance_grid is None:
            out[np.ix_(ia, ib)] = (blk - ch) / (1.0 - ch)
        else:
            ch_cells, bad = _block_chance(
                ch,
                None if tau_grid is None else np.asarray(tau_grid)[np.ix_(ia, ib)],
                None if chance_grid is None else np.asarray(chance_grid)[np.ix_(ia, ib)],
                blk.shape)
            with np.errstate(divide="ignore", invalid="ignore"):
                res = (blk - ch_cells) / (1.0 - ch_cells)
            res[bad] = np.nan       # unusable per-cell baseline -> masked, never fabricated
            out[np.ix_(ia, ib)] = res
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
                       profile: Optional[Dict[str, Any]] = None,
                       ) -> Tuple[Dict[Any, float], Dict[Tuple[int, Any, str], Optional[float]]]:
    """(frozen unrelated-aligner node null, sampled typed-edge null) for one graph pair."""
    sample_key, seed_key = int(sample), int(seed)
    for key in ((id(a), id(b), sample_key, seed_key),
                (id(b), id(a), sample_key, seed_key)):
        ent = _CHANCE_MEMO.get(key)
        if ent is not None and ((ent[0] is a and ent[1] is b) or (ent[0] is b and ent[1] is a)):
            _CHANCE_MEMO.move_to_end(key)
            return ent[2], ent[3]
    ka = [(sigs_a.get(n) or (None,))[0] for n in na]
    kb = [(sigs_b.get(n) or (None,))[0] for n in nb]
    node_chance = node_null_levels(ka, kb, profile=profile)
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
                         edge_chance: Dict[Tuple[int, Any, str], Optional[float]],
                         abstained: Any = (),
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
    touched_credits: List[float] = []
    _abst_ref = {int(u) for u in (abstained or ())}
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
        #: [M61 / STEP 5b] the credit carried by relations the ABSTENTION touches, accumulated in
        #: the SAME loop that makes the total, so `exclude` subtracts exactly these credits.
        if x in _abst_ref or y in _abst_ref:
            touched_credits.append(credits[-1])
    mass_a = sum(1 for e in a.edges if _edge_type_key(e[2]) in charge) - incomparable
    mass_b = sum(1 for e in b.edges if _edge_type_key(e[2]) in charge) - incomparable
    return {"credit": math.fsum(credits), "raw_credit": math.fsum(raws),
            "credit_touched": math.fsum(touched_credits),
            "mass_a": max(0, int(mass_a)), "mass_b": max(0, int(mass_b)),
            "n_preserved": int(n_preserved), "n_incomparable": int(incomparable),
            "n_presence_only": int(n_presence_only)}


# ---------------------------------------------------------------------------------------------
# (b) THE COMBINATION
# ---------------------------------------------------------------------------------------------
def measured_mean(terms: Sequence[Optional[float]]) -> float:
    """Arithmetic mean of measured terms; zero lowers the mean but never collapses it.

    ``None`` is an unmeasured term and is omitted. Zero is measured evidence and is included.
    ``math.fsum`` plus caller-defined stable term order keeps summation reproducible.
    """
    vals = [float(t) for t in terms if t is not None]
    if not vals:
        return 0.0
    return float(math.fsum(vals) / len(vals))


def edge_coverage(credit: float, mass_a: int, mass_b: int) -> Optional[float]:
    """One symmetric edge term: conserved credit divided by the larger chargeable edge mass.

    The larger mass charges unmatched relations on either side.  This intentionally collapses
    the former duplicate ``edge_query``/``edge_stored`` terms into one honest term.
    """
    mass = max(int(mass_a), int(mass_b))
    if mass <= 0:
        return None
    return float(max(0.0, min(float(credit) / float(mass), 1.0)))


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
                               abstained: Optional[Any] = (),
                               charge: str = "off",
                               kept_distinct: Optional[Any] = (),
                               ) -> Tuple[float, Dict[str, Any]]:
    """(score, record) of the rebuilt objective for one mapping.  Pure: no aligner is run here.

    ``grid`` is the raw ``|A| x |B|`` matrix. ``node_chance`` must be the frozen empirical
    unrelated-aligner baseline per shared lens class. ``joined`` is the pair of JOINED graphs
    (the dense layer attached to the places); when absent, place is unmeasured and omitted.
    """
    na = sorted(int(n) for n in a.nodes)
    nb = sorted(int(n) for n in b.nodes)
    ka = [(sigs_a.get(n) or (None,))[0] for n in na]
    kb = [(sigs_b.get(n) or (None,))[0] for n in nb]
    if grid is None:
        grid = node_similarity_grid(na, nb, sigs_a, sigs_b)
    if node_chance is None:
        node_chance = node_null_levels(ka, kb)
    if edge_chance is None:
        edge_chance = edge_chance_levels(a, b, sample=sample, seed=seed)

    ia = {n: i for i, n in enumerate(na)}
    ib = {n: j for j, n in enumerate(nb)}
    cc = corrected_grid(grid, ka, kb, node_chance)
    kept: Dict[int, int] = {}
    dropped = 0
    node_credits: List[float] = []
    #: [M61 / STEP 5d] A DISTINCT-BUT-WEAK row that the aligner kept is NOT dropped at chance.
    #: It stays in the mapping at ZERO node credit, and its incident edges are measured below
    #: (they are credited by `edge_credit_and_mass` over `kept`, so keeping the entry is what
    #: makes them measured).  This is the second of the two weak-match kill points.
    _kd = {int(u) for u in (kept_distinct or ())}
    zero_credit_kept = 0
    for u, v in sorted(mapping.items()):
        u, v = int(u), int(v)
        if u not in ia or v not in ib:
            dropped += 1
            continue
        c = float(cc[ia[u], ib[v]])
        if c <= 0.0:
            if u in _kd:
                #: KEPT AT ZERO CREDIT.  No node credit (`c` is <= 0, so appending it would be
                #: crediting a correspondence that earned nothing), but the entry exists.
                kept[u] = v
                zero_credit_kept += 1
                continue
            dropped += 1                      # a pair at chance earns 0 and leaves the mapping
            continue
        kept[u] = v
        node_credits.append(c)
    node_credit = math.fsum(node_credits)
    cov_na = (node_credit / len(na)) if na else None
    cov_nb = (node_credit / len(nb)) if nb else None

    e = edge_credit_and_mass(a, b, kept, edge_chance, abstained=abstained)
    e_credit, mass_a, mass_b = float(e["credit"]), int(e["mass_a"]), int(e["mass_b"])
    _e_touched = float(e.get("credit_touched", 0.0))
    #: ==========================================================================================
    #: [M61 / STEP 5b] THE CORRESPONDENCE ABSTENTION CHARGE, INSIDE THE OBJECTIVE.
    #: Pre-registered in Topology/M61_STEP5B_RULE.md, committed and pushed BEFORE this code.
    #: ==========================================================================================
    #: An abstention is the ABSENCE OF A MEASUREMENT, not evidence about the object.
    #:   rule 1: the abstained node is NEVER deleted -- `kept` above is untouched by the charge.
    #:   rule 2: it leaves the node NUMERATOR and the node DENOMINATOR, and every edge with an
    #:           abstained endpoint leaves the edge numerator and the edge mass.
    #:   rule 3: the terms are then scaled by the MEASURED SHARE, so refusing to judge cannot pay.
    #: The charge is made HERE because this objective is what the tree actually scores: charging
    #: the legacy pooled formula afterwards left the number invisible, which is exactly the
    #: failure STEP 5 was sent to find.  All four charge names are computed from this ONE pass.
    _charge = str(charge or "off")
    _abst = {int(u) for u in (abstained or ())}
    charge_record: Optional[Dict[str, Any]] = None
    if _abst:
        _chargeable = chargeable_types(edge_chance)
        _rev_kept = {v: u for u, v in kept.items()}
        _abst_kept = sorted(u for u in _abst if u in kept)
        #: node credit earned by the abstained entries; `delete` removes it, `exclude` keeps it
        #: out (the entries are unmeasured), `keep_zero` leaves the number exactly as shipped
        _abst_node_credit = math.fsum(cc[ia[u], ib[kept[u]]] for u in _abst_kept)
        _touch_a = int(sum(1 for x, y, et in a.edges
                           if (x in _abst or y in _abst) and _edge_type_key(et) in _chargeable))
        _touch_b = int(sum(1 for x, y, et in b.edges
                           if ((x in _rev_kept and _rev_kept[x] in _abst)
                               or (y in _rev_kept and _rev_kept[y] in _abst))
                           and _edge_type_key(et) in _chargeable))
        charge_record = {
            "charge": _charge, "abstained_nodes": len(_abst),
            "abstained_kept": len(_abst_kept),
            "abstained_node_credit": float(_abst_node_credit),
            "touched_edge_mass_a": _touch_a, "touched_edge_mass_b": _touch_b,
            "full_node_mass_a": len(na), "full_node_mass_b": len(nb),
            "full_edge_mass_a": int(mass_a), "full_edge_mass_b": int(mass_b),
            "n_mapped": len(kept),
        }
    cov_edge = edge_coverage(e_credit, mass_a, mass_b)

    place_term: Optional[float] = None
    place_record: Optional[Dict[str, Any]] = None
    if joined is not None and joined[0] is not None and joined[1] is not None:
        from matching import placement_join as PJ
        place_term, place_record = PJ.place_frame_scores(kept, joined[0], joined[1])

    #: the shipped terms, computed exactly as before (flag off == the shipped number)
    terms: List[Tuple[str, Optional[float]]] = [
        ("node_query", cov_na), ("node_stored", cov_nb),
        ("edge", cov_edge), ("place", place_term),
    ]
    score = measured_mean([v for _k, v in terms])
    score_shipped_here = score
    _delete_score = float(score)
    _exclude_score = float(score)
    if charge_record is not None:
        _shipped_terms = {k: (None if v is None else float(v)) for k, v in terms}
        #: ------------------------------------------------------------------------------------
        #: [RULE 4] EVERY CHARGE COMPUTED UNCONDITIONALLY, FROM THIS ONE ALIGNMENT.
        #: An earlier version computed only the SELECTED branch and then reported the other
        #: names from variables that were never assigned -- so `delete` came out equal to `off`
        #: and the arm looked inert.  All three term-sets are built here and the selected one is
        #: chosen at the end; no arm can borrow another's number.
        #: ------------------------------------------------------------------------------------
        #: [D10] `keep_zero`: the abstained node earns ZERO credit but its mass stays FULL
        #: (nothing is deleted, the denominator is not reduced).  The old code set
        #: `_keep_terms = list(terms)`, which is the shipped/off terms by construction and
        #: made score_keep_zero == score_off on every row.  Here the abstained node/edge
        #: credit is subtracted from the NUMERATOR while the FULL denominator is kept.
        _kz_na = ((node_credit - _abst_node_credit) / len(na)) if na else None
        _kz_nb = ((node_credit - _abst_node_credit) / len(nb)) if nb else None
        _kz_e = edge_coverage(max(0.0, e_credit - _e_touched), mass_a, mass_b)
        _keep_terms = [("node_query", _kz_na), ("node_stored", _kz_nb),
                       ("edge", _kz_e), ("place", place_term)]
        _keep_score = measured_mean([v for _k, v in _keep_terms])
        #: `delete`: REJECTED.  The abstained pairs' OWN SHARE of each term is removed and the
        #: mass stays FULL, i.e. the abstention is charged as missing structure.  (Removing the
        #: raw corrected credit instead collapses the arm below chance -- a defect, not a charge.)
        _d_na = (cov_na * (1.0 - len(_abst_kept) / float(len(na)))) if (na and cov_na) else cov_na
        _d_nb = (cov_nb * (1.0 - len(_abst_kept) / float(len(nb)))) if (nb and cov_nb) else cov_nb
        _d_e = (cov_edge * (1.0 - (_e_touched / e_credit))
                if (cov_edge and e_credit > 0.0) else cov_edge)
        _delete_terms = [("node_query", _d_na), ("node_stored", _d_nb),
                         ("edge", _d_e), ("place", place_term)]
        _delete_score = measured_mean([v for _k, v in _delete_terms])
        #: `exclude`: THE RULE.  Measured masses only, and the measured share over ALL terms (the
        #: `place` term too: an abstained node shifts which places are paired, so it is unmeasured
        #: as well and must not be averaged as if it had been judged).
        _m_na = max(0, len(na) - len(_abst_kept))
        _m_nb = max(0, len(nb) - len(_abst_kept))
        _m_ma = max(0, int(mass_a) - charge_record["touched_edge_mass_a"])
        _m_mb = max(0, int(mass_b) - charge_record["touched_edge_mass_b"])
        _x_na = ((node_credit - _abst_node_credit) / _m_na) if _m_na else None
        _x_nb = ((node_credit - _abst_node_credit) / _m_nb) if _m_nb else None
        _x_e = edge_coverage(e_credit - _e_touched, _m_ma, _m_mb)
        _exclude_terms = [("node_query", _x_na), ("node_stored", _x_nb),
                          ("edge", _x_e), ("place", place_term)]
        _base = measured_mean([v for _k, v in _exclude_terms])
        _wfull = (len(na) + len(nb) + int(mass_a) + int(mass_b))
        _wmeas = (_m_na + _m_nb + _m_ma + _m_mb)
        _share = (_wmeas / _wfull) if _wfull else 0.0
        charge_record["measured_node_mass_a"] = _m_na
        charge_record["measured_node_mass_b"] = _m_nb
        charge_record["measured_edge_mass_a"] = _m_ma
        charge_record["measured_edge_mass_b"] = _m_mb
        charge_record["measured_share"] = float(_share)
        charge_record["base_excluding"] = float(_base)
        _exclude_score = float(_base * _share)
        #: the SELECTED one.  Only the three charging modes override the shipped terms/score;
        #: charge="off" keeps the uncharged baseline (score_shipped_here) as the shipped score
        #: while the variants above are still recorded for comparison.
        if _charge == "delete":
            terms, score = _delete_terms, _delete_score
        elif _charge == "exclude":
            terms, score = _exclude_terms, _exclude_score
        elif _charge == "keep_zero":
            terms, score = _keep_terms, _keep_score
        charge_record["score_shipped"] = float(score_shipped_here)
        charge_record["score_charged"] = float(score)
        #: [RULE 4] EVERY CHARGE FROM THIS ONE PASS.  The four names are the same arithmetic on
        #: the same terms, so they are all reported here: a reader can compare the arms without
        #: re-aligning anything, and no arm can differ from another by an alignment it never ran.
        charge_record["variants"] = {
            "off": float(score_shipped_here),
            "keep_zero": float(_keep_score),
            "delete": float(_delete_score),
            "exclude": float(_exclude_score),
        }
    record: Dict[str, Any] = {
        "objective": "chance_corrected",
        "combination": "arithmetic_mean_of_measured_terms; zero counts, None omitted",
        "edge_mass_rule": "single term: credit / max(chargeable_mass_query, chargeable_mass_stored)",
        "terms": {k: (None if v is None else float(v)) for k, v in terms},
        "measured_terms": [k for k, v in terms if v is not None],
        "score": float(score),
        #: [M61 / STEP 5b] the charge's own accounting, beside the score it produced.  `None` on
        #: the shipped path, so nothing downstream can read a phantom charge.
        "charge": charge_record,
        "node": {"credit": float(node_credit), "mass_a": len(na), "mass_b": len(nb),
                 "n_mapped": len(kept), "n_dropped_at_chance": int(dropped),
                 "n_kept_at_zero_credit": int(zero_credit_kept),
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
