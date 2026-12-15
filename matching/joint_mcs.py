"""Unsupervised, balanced, graded one-to-one graph correspondence.

This score intentionally uses unweighted node and edge masses: unlike the
historical mcs_similarity its node credit is graded and its matched-edge mass
is not amplified by axis-count facilitation. Correspondence is a bounded
fixed-point approximation, not a certificate of a globally optimal MCS.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from collections import OrderedDict
from functools import lru_cache
import math
import time
import parameters as P
from core.schema import (edge_categorical_axes, edge_graded_axes,
                         edge_params_incomparable)
from core.types import UNDIRECTED_EDGE_TYPES
from matching.alignment import global_consistency_alignment
from matching.structural_similarity import (_lookup_edge_params,
                                             _lookup_edge_params_oriented,
                                             _pair_edge_sim_typed)


def _edge_type_key(t):
    """Total order over enum edge types and named U30 category strings."""
    value = getattr(t, "value", None)
    return (0, value, "") if value is not None else (1, 0, str(t))


def edge_key(e):
    a,b,t=e
    return (min(a,b),max(a,b),_edge_type_key(t),a,b)


def edge_pair_credit(a, b, x, y, u, v, et, edge_weight_fn=None):
    """Typed edge credit; missing parameters yield presence, not physics.

    [LEAD / UNDIRECTED REVERSAL] An edge's parameters may be DIRECTIONAL, and
    a comparison must read both sides in the SAME convention.
    `_pair_edge_sim_typed` decides whether to reverse the second side from
    the ORDER OF THE NODE IDS it is handed -- not from the order the
    parameters are stored in.  The two are independent, so the pair was
    reversed or not by accident: the same undirected relation read two
    different ways depending on which end the caller happened to name
    first.  The ORIENTATION each side's parameters are stored in is
    therefore resolved once, from the store, and the endpoints are handed
    over in it: the reversal inside `_pair_edge_sim_typed` then fires
    exactly when the two sides' conventions differ.

    [B3] ``edge_weight_fn`` is threaded through for the weight-aware path;
    the returned credit is the typed SIMILARITY (the min-weight numerator
    credit is applied by the caller's matched-pairs loop).
    """
    p, flip_a = _lookup_edge_params_oriented(a.edge_params, x, y, et)
    q, flip_b = _lookup_edge_params_oriented(b.edge_params, u, v, et)
    if edge_params_incomparable(p, q):
        # [B7] INCOMPARABLE IS NOT CONTRADICTORY.  The typed comparison would
        # score this pair 0.0 -- "no common ontology" read as "these two
        # relations disagree".  A relation with no counterpart is not
        # evidence AGAINST a match, so it is not compared at all.
        return None
    if flip_a:
        x, y = y, x
    if flip_b:
        u, v = v, u
    # [PHASE 3 / F3] I5 must be JOINT: a presence-only relation is a count,
    # not physics, so it earns no relational agreement inside the alignment
    # either.  The flag is read here, where the aligner asks for the edge
    # weight, so gating it can change WHO PAIRS.
    if bool(getattr(P, "MATCH_PRESENCE_ONLY_EDGES_ARE_NOT_EVIDENCE", False)):
        if p is None or q is None:
            return 0.0
        if edge_graded_axes(p, q) == 0:
            # [THREE-WAY EVIDENCE] a categorical agreement (a T junction is
            # a T junction) is physical organization, not a bare count.
            cat = edge_categorical_axes(p, q)
            if cat <= 0:
                return 0.0
            if bool(getattr(P, "MATCH_CATEGORICAL_AGREEMENT_GRADED", False)):
                # [TUNE / EDGES] GRADED, not binary: the credit is the
                # fraction of identity axes that agree, so a two-of-three
                # categorical match is not the same evidence as a complete
                # one.
                slots = getattr(p, "identity_slots", None) or ()
                total = len(slots) if slots else 1
                return min(1.0, cat / float(max(1, total)))
            return 1.0
    elif p is None and q is None:
        # [J2] BOTH sides carry no measurement: the relation exists on both
        # sides and nothing else is known about it.  That is the
        # historical full unit of evidence.
        return 1.0
    elif p is None or q is None:
        # [J2] A MISSING MEASUREMENT IS NOT A PERFECT ONE.  One side's
        # parameters are unknown, so the pair cannot be compared at all;
        # reading it as 1.0 made an unmeasured relation look like a perfect
        # match.  (F6's own contract: "a pair with params on ONE side only
        # stays 0.0 under either setting".)
        return 0.0
    return _pair_edge_sim_typed(x, y, et, p, u, v, et, q, False)


#: [MISSION 11] counters for the placement-aware pair score.  They are per process
#: (a read aggregates them) and they exist so a dark run can prove it was not
#: vacuous: a score that is "placement aware" but judged nothing must be visible.
PLACEMENT_SCORE_STATS = {"pairs_scored": 0, "pairs_no_sides": 0,
                         "mapped_nodes": 0, "judged_nodes": 0,
                         "nonzero_evidence": 0, "strict_failures": 0}


#: [M43] what the content prune kept, so a run can report the search domain it actually used.
_pair_prune_stats: Dict[str, Any] = {"calls": 0, "candidates": 0, "of_pairs": 0,
                                     "mask_seconds": 0.0, "fallbacks": 0}


def prune_stats() -> Dict[str, Any]:
    out = dict(_pair_prune_stats)
    out["candidate_fraction"] = (round(out["candidates"] / out["of_pairs"], 4)
                                 if out["of_pairs"] else None)
    return out


def _reset_placement_score_stats():
    for k in PLACEMENT_SCORE_STATS:
        PLACEMENT_SCORE_STATS[k] = 0


def placement_evidence(mapping, side_a, side_b, fit, pfit, a_e, a_g):
    """(E, n_judged, share_judged) -- the coverage-neutral placement evidence.

    Written down before the fit (see parameters/_text.py::PLACEMENT_SCORE_EVIDENCE):

        E = sum over JUDGED mapped pairs of (plus_score(pair) - 0.5) / (n_judged + k)

    A judged pair is one with at least one slot the frozen estimator can check.
    Each pair is centred at the estimator's own 0.5, so "no evidence" is 0 and a
    negative E is evidence against.  The denominator is the number judged plus the
    shrinkage k, so E is a mean quality and not a count of correspondences.

    Truth-free: it reads the mapping the matcher produced and the two payload
    sides; no ground truth, no absolute position.
    """
    from matching import placement_llr as L

    # [MISSION 12 / step 2] THE FIT-CHOSEN READING OF E.  With
    # PLACEMENT_E_NORMALISED the pair contributes the MEAN over the slots it
    # actually judged (`plus_score(normalise=True)`) instead of the sum over the
    # cap, and a pair that judged fewer than PLACEMENT_E_MIN_JUDGED slots is
    # REFUSED (0.5 exactly, i.e. 0 to E) rather than read on one measurement.
    # Both flags are dark, so this function is bit-identical with them off.
    _norm = bool(getattr(P, "PLACEMENT_E_NORMALISED", False))
    _min_j = int(getattr(P, "PLACEMENT_E_MIN_JUDGED", 0) or 0)
    judged = 0
    total = 0.0
    mapped = 0
    for u, v in sorted(mapping.items()):
        mapped += 1
        slots = L.slots_for_candidate(u, v, mapping, side_a.incident,
                                      side_a.index, side_b.index)
        if not slots:
            continue
        judged += 1
        term = L.plus_score(u, v, mapping, side_a.incident, side_a.index,
                            side_b.index, fit, pfit, a_e, a_g,
                            normalise=_norm, min_judged=_min_j)
        total += float(term) - 0.5
    k = float(getattr(P, "PLACEMENT_SCORE_SHRINK", 8.0))
    evidence = total / (judged + k) if judged else 0.0
    share = (judged / mapped) if mapped else 0.0
    return evidence, judged, share


@dataclass(frozen=True)
class JointMCS:
    score: float
    mapping: dict
    matched_edges: int
    graded_edges: int
    graded_edge_similarity_sum: float
    presence_only_edges: int
    budget_exhausted: bool
    #: [PHASE 3] the mass the presence-only (identity-only) edges WOULD have
    #: earned as evidence.  It is reported so the mechanism is visible: with
    #: MATCH_PRESENCE_ONLY_EDGES_ARE_NOT_EVIDENCE the score does not count
    #: it, but the trace says how much was withheld.
    presence_only_credit: float = 0.0
    #: [PHASE 3] the numerator's two parts and their normalizations.  The
    #: node term and the edge term are what the density arm separates, so
    #: they are reported whether the arm is on or off.
    node_credit: float = 0.0
    edge_credit: float = 0.0
    node_term: float = 0.0
    edge_term: float = 0.0
    denominator: float = 0.0
    #: [MISSION 11] the placement-aware pair score.  `score_shipped` is the number
    #: the mission's baseline arms report (and, with the flag off, equals `score`
    #: exactly); `score` is `score_shipped + w * placement_evidence` once the dark
    #: flag is on.  The three diagnostics are exposed so a read can say how much of
    #: the score was placement and how many pairs it could actually judge.
    score_shipped: float = 0.0
    #: [M38 / 1a] the same formula with the dense wiring's relations charged and credited.
    #: Measured whenever the caller hands the joined graphs over; RETURNED as
    #: `score_shipped` only when `PLACEMENT_DOOR_DENSE_WIRING` is on.  With the layer off it
    #: equals `score_shipped` exactly.
    score_wired: float = 0.0
    #: [M40 / 3a] the same formula over the CONTENT-ANCHORED correspondence: same gate, same
    #: mass, same kernel -- only which dense nodes are paired changes.  Equal to `score_wired`
    #: when the content arm is not built (`PLACEMENT_DENSE_CONTENT_MATCH` off).
    score_wired_content: float = 0.0
    placement_evidence: float = 0.0
    placement_judged: int = 0
    placement_share_judged: float = 0.0
    #: [M39 / 1d] THE PER-PAIR CREDIT RECORD: every piece of a wired score (the dense
    #: correspondence's census, the credit and mass of each relation type, the dense
    #: content's credit and mass, and the places' own pieces), so an analysis can split a
    #: score without rescoring anything.  `None` when no wiring was handed over.
    dense_record: Any = None
    #: [M42 / 2b] THE SCORER'S OWN RECORD: the pieces the places arm was made of, with BOTH sides'
    #: node counts, so the shipped and the per-side node rules can both be rebuilt from a stored
    #: pair without rescoring.  `None` unless `PLACEMENT_NODE_PER_SIDE` or `PLACEMENT_SCORER_RECORD`
    #: is on (the dense record and this one are independent records).
    scorer_record: Any = None
    #: [M61 / STEP 5b] THE ABSTENTION CHARGE's own record: how many nodes abstained, what credit
    #: and mass the abstention removed, the measured share, and the score before and after.  `None`
    #: unless `MATCH_CORRESPONDENCE_CHARGE` selects a charge AND the layer abstained on something,
    #: so the shipped path carries `None` and nothing downstream can read a phantom.
    charge_record: Any = None
    #: [M64 / STAGE 3] THE SEGREGATED-CHANNEL RECORD.  Present only when
    #: `MATCH_SEGREGATED_CHANNELS` is on and `joint_mcs` took the per-channel path: the
    #: `channel_graphs.score_channel_pair` record (per-channel s_c / x_c / mapping, the
    #: fused pair score, the bridge kappa, the presence map).  `None` on every shipped
    #: path, where this field is never written and the score is the monolithic one.
    channel_record: Any = None
    @property
    def mean_graded_edge_similarity(self):
        return self.graded_edge_similarity_sum / self.graded_edges if self.graded_edges else None


# ---------------------------------------------------------------------------------------------
# [M43] THE CANDIDATE PRUNE, BY GRADED SIMILARITY.
#
# The alignment is about to build an n x m content matrix and search it.  On a joined view-graph
# (every lens the machinery extracts, plus the dense nodes) n and m are in the thousands and the
# matrix -- not the search -- is the cost.  The prune keeps, per node and per class, the top-k
# partners by the REGISTERED GRADED kernel the scorer already uses: the chance-corrected overlap
# of the population axes (`core.population.population_similarity`: weighted mean over axes of
# `max(0, Pearson)` with the identity case scoring 1.0).  The same axes, the same weights, the
# same clipping -- only evaluated as a matrix instead of one pair at a time.
#
# A bin boundary can neither keep nor drop a pair here: the ranking is the graded value itself,
# so two nodes whose readings differ slightly but straddle a quantised bin edge are both kept as
# each other's candidates whenever their graded overlap puts them in the top k.
#
# The prune decides WHICH PAIRS ARE SCORED.  Every score that is kept is the same
# `_sig_similarity` call as before, and the masses are untouched.
def graded_matrix(rows_a, rows_b, axes) -> "np.ndarray":
    """The registered population kernel, vectorised: same axes, same weights, same clipping.

    [M39B / item 2] AN UNMEASURED AXIS IS EXCLUDED, AND NOTHING MEASURED IS NaN.  The scalar
    kernel (`core.population.population_similarity`) drops an axis that either side left flat and
    answers None when no axis is left; this matrix has to answer with a number, so an undefined
    pair is NaN -- not 0.0 ("maximally dissimilar") and not 1.0 ("identical", which is what the
    identity shortcut used to give two identical FLAT vectors).  The prune ranks by this matrix
    with `argpartition(-S)`, and NaN sorts last, so an undefined pair is the last candidate to be
    kept and is never the first.
    """
    import numpy as np
    total = np.zeros((len(rows_a), len(rows_b)), dtype=np.float64)
    wsum = np.zeros((len(rows_a), len(rows_b)), dtype=np.float64)
    if not axes:
        return np.full((len(rows_a), len(rows_b)), np.nan)
    for j, axis in enumerate(axes):
        Xa = np.asarray([r[j] for r in rows_a], dtype=np.float64)
        Xb = np.asarray([r[j] for r in rows_b], dtype=np.float64)
        if Xa.ndim != 2 or Xb.ndim != 2 or Xa.shape[1] != Xb.shape[1]:
            return np.zeros((len(rows_a), len(rows_b)))
        Ca = Xa - Xa.mean(axis=1, keepdims=True)
        Cb = Xb - Xb.mean(axis=1, keepdims=True)
        # the scalar's `_informative`: any entry more than 1e-12 from its own mean
        ma = np.abs(Ca).max(axis=1) > 1e-12
        mb = np.abs(Cb).max(axis=1) > 1e-12
        valid = np.outer(ma, mb)
        na = np.linalg.norm(Ca, axis=1)
        nb = np.linalg.norm(Cb, axis=1)
        den = np.outer(na, nb)
        num = Ca @ Cb.T
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = np.where(den > 1e-18, num / np.maximum(den, 1e-300), 0.0)
        sim = np.clip(np.clip(cos, -1.0, 1.0), 0.0, None)      # axis_similarity: max(0, r)
        eq = (Xa[:, None, :] == Xb[None, :, :]).all(axis=2)     # the identity shortcut
        if eq.any():
            sim = np.where(eq, 1.0, sim)
        w = float(getattr(axis, "weight", 1.0))
        total += np.where(valid, w * sim, 0.0)
        wsum += np.where(valid, w, 0.0)
    with np.errstate(invalid="ignore"):
        return np.where(wsum > 0.0, total / np.maximum(wsum, 1e-300), np.nan)


def _pop_rows(sigs, nodes):
    """{class: {layout: (axes, [(node, population), ...])}} -- only comparable rows are ranked.

    Two signatures are only compared by the population kernel when their layouts agree
    (`population_similarity` returns 0.0 otherwise and the scorer falls through to the bins);
    the prune therefore ranks inside a layout and leaves every other node a full-class candidate.
    """
    from core.registries import get_population_axes
    out: Dict[Any, Dict[Any, Any]] = {}
    for u in nodes:
        s = sigs.get(u)
        if s is None:
            continue
        sig = s[1]
        pop = getattr(sig, "population", ()) or ()
        if not pop:
            continue
        axes = get_population_axes(getattr(sig, "class_", s[0]))
        if axes is None or len(pop) != len(axes):
            continue
        layout = tuple(len(v) for v in pop)
        if layout != tuple(int(getattr(a, "n_bins", -1)) for a in axes):
            continue
        ent = out.setdefault(s[0], {}).setdefault(layout, (axes, []))
        ent[1].append((int(u), tuple(pop)))
    return out


def candidate_mask(sigs_a, sigs_b, nodes_a, nodes_b, top_k: int,
                   owners_a: Optional[Dict[int, int]] = None,
                   owners_b: Optional[Dict[int, int]] = None,
                   dense_top_m: int = 0) -> "np.ndarray":
    """(len(nodes_a), len(nodes_b)) boolean: top-k by graded similarity, in BOTH directions.

    A pair survives if EITHER node ranks the other among its `top_k` best of the same class (the
    union keeps a good match that is only good from one side).  A node whose signature carries no
    registered population cannot be RANKED by this kernel, so it is never pruned: it stays a
    candidate against every node of its own class, and the bins fallback the scorer uses decides
    the score as it always did.

    [M43 / 1c] THE COARSE PLACE GATE FOR DENSE NODES.  A dense node is a site inside a place, and
    a site is only comparable to another site when the places that own them are comparable: so a
    dense pair survives only when the owning place of one side is among the `dense_top_m` best
    places of the owning place of the other (the SAME graded kernel, the same populations, the top-m
    of the very matrix computed here), AND the dense pair is in the dense content top-k inside that
    set.  No image-space coordinate threshold is involved: the gate is a place-level content
    ranking.  A dense node with no owner, and a place the kernel cannot rank, gates nothing --
    `dense_top_m <= 0` turns the gate off and the dense nodes rank against their whole class.
    """
    import numpy as np
    mask = np.zeros((len(nodes_a), len(nodes_b)), dtype=bool)
    ia = {int(u): i for i, u in enumerate(nodes_a)}
    jb = {int(v): j for j, v in enumerate(nodes_b)}
    pa = _pop_rows(sigs_a, nodes_a)
    pb = _pop_rows(sigs_b, nodes_b)
    cls_a: Dict[Any, List[int]] = {}
    for u in nodes_a:
        s = sigs_a.get(u)
        cls_a.setdefault(None if s is None else s[0], []).append(int(u))
    cls_b: Dict[Any, List[int]] = {}
    for v in nodes_b:
        s = sigs_b.get(v)
        cls_b.setdefault(None if s is None else s[0], []).append(int(v))
    k = max(1, int(top_k))
    m_place = max(0, int(dense_top_m or 0))
    own_a = {int(a): int(b) for a, b in (owners_a or {}).items()}
    own_b = {int(a): int(b) for a, b in (owners_b or {}).items()}
    from matching.placement_join import DENSE_ID_BASE as _DENSE
    dense_a = [int(u) for u in nodes_a if int(u) >= _DENSE]
    dense_b = [int(v) for v in nodes_b if int(v) >= _DENSE]
    gated = bool(m_place > 0 and dense_a and dense_b)
    gate = (np.zeros((len(nodes_a), len(nodes_b)), dtype=bool) if gated else None)
    #: [M38 / F5] the owner pairs the gate actually has an opinion about (see the note below)
    decided = (np.zeros((len(nodes_a), len(nodes_b)), dtype=bool) if gated else None)
    for cls in set(cls_a) & set(cls_b):
        UA, UB = cls_a[cls], cls_b[cls]
        la, lb = pa.get(cls) or {}, pb.get(cls) or {}
        ranked_a: set = set()
        ranked_b: set = set()
        for layout in set(la) & set(lb):
            axes, rows_a = la[layout]
            _axes, rows_b = lb[layout]
            S = graded_matrix([r for _, r in rows_a], [r for _, r in rows_b], axes)
            ii = np.asarray([ia[u] for u, _ in rows_a])
            jj = np.asarray([jb[v] for v, _ in rows_b])
            m = np.zeros_like(S, dtype=bool)
            kk = min(k, S.shape[1])
            np.put_along_axis(m, np.argpartition(-S, kk - 1, axis=1)[:, :kk], True, axis=1)
            kk2 = min(k, S.shape[0])
            np.put_along_axis(m, np.argpartition(-S, kk2 - 1, axis=0)[:kk2, :], True, axis=0)
            mask[np.ix_(ii, jj)] |= m
            if gated:
                # the PLACE part of the same matrix, top-m per row: the coarse gate
                pr = np.asarray([x for x, (u, _r) in enumerate(rows_a) if int(u) < _DENSE],
                                dtype=int)
                pc = np.asarray([x for x, (v, _r) in enumerate(rows_b) if int(v) < _DENSE],
                                dtype=int)
                if pr.size and pc.size:
                    Sp = S[np.ix_(pr, pc)]
                    mg = np.zeros_like(Sp, dtype=bool)
                    # [M38 / F5] THE GATE IS SYMMETRIC, as the content mask above it already is.
                    # Row-wise top-m alone says "A's best places include B's owner", so a place
                    # that is the best partner of a dense site but does not reciprocate loses the
                    # pair -- the same one-sided defect the union in `mask` was written to avoid.
                    mm = min(m_place, Sp.shape[1])
                    np.put_along_axis(mg, np.argpartition(-Sp, mm - 1, axis=1)[:, :mm],
                                      True, axis=1)
                    mc = min(m_place, Sp.shape[0])
                    np.put_along_axis(mg, np.argpartition(-Sp, mc - 1, axis=0)[:mc, :],
                                      True, axis=0)
                    gate[np.ix_(ii[pr], jj[pc])] |= mg
                    #: [M38 / F5] WHICH OWNER PAIRS THE GATE RULED ON.  The gate is built inside
                    #: the per-class loop, so a dense pair whose two owners are of DIFFERENT
                    #: classes is never compared -- and reading "not ruled on" as "refused"
                    #: silently pruned exactly the cross-class site pairs the gate has no opinion
                    #: about.  Those fall back to the dense content kernel.
                    decided[np.ix_(ii[pr], jj[pc])] = True
            ranked_a.update(u for u, _ in rows_a)
            ranked_b.update(v for v, _ in rows_b)
        # a node this kernel cannot rank (no population, or a layout nobody shares) is never
        # pruned: the scorer's own fallback decides it, exactly as before
        no_a = [u for u in UA if u not in ranked_a]
        no_b = [v for v in UB if v not in ranked_b]
        if no_a:
            mask[np.ix_([ia[u] for u in no_a], [jb[v] for v in UB])] = True
        if no_b:
            mask[np.ix_([ia[u] for u in UA], [jb[v] for v in no_b])] = True
    if gated:
        # the gate, applied to the dense rectangle only
        ra = np.asarray([ia[u] for u in dense_a], dtype=int)
        cb = np.asarray([jb[v] for v in dense_b], dtype=int)
        ga = np.asarray([ia.get(own_a.get(u, -1), -1) for u in dense_a], dtype=int)
        gb = np.asarray([jb.get(own_b.get(v, -1), -1) for v in dense_b], dtype=int)
        ok_r, ok_c = ga >= 0, gb >= 0
        sub = gate[np.ix_(np.where(ok_r, ga, 0), np.where(ok_c, gb, 0))]
        ruled = decided[np.ix_(np.where(ok_r, ga, 0), np.where(ok_c, gb, 0))]
        allow = sub | (~ok_r)[:, None] | (~ok_c)[None, :] | (~ruled)
        _before = int(mask[np.ix_(ra, cb)].sum())
        mask[np.ix_(ra, cb)] &= allow
        _pair_prune_stats["dense_kept_after_gate"] = int(mask[np.ix_(ra, cb)].sum())
        _pair_prune_stats["dense_before_gate"] = _before
    return mask


def _as_image_graph(subgraph: Any, sigs: Any) -> Any:
    """A minimal ImageGraph-shaped view of (subgraph, sigs).

    The placement payload builder needs `.subgraph` and `.sigs` and nothing else;
    production call sites already hold the two pieces separately, so this avoids
    forcing every caller to build a wrapper.
    """
    from types import SimpleNamespace
    return SimpleNamespace(subgraph=subgraph, sigs=dict(sigs or {}))


# =====================================================================================
# [M45 / 1] THE ALIGNMENT MEMO -- one alignment per graph pair, whichever arm asks first
# =====================================================================================
# CAN THE DENSE LAYER CHANGE THE SPARSE ALIGNMENT?  No, by construction, in three places:
#
#   * `joint_mcs` is called by the shipped door (`matching/placement_frontend.pair_score`) with
#     `places_only(...)` on BOTH sides (placement_frontend.py:332-333), and `places_only` returns
#     `subgraph.pre_join` -- the graph as it was BEFORE the join added the dense nodes
#     (matching/placement_join.py:481-483).  The dense nodes are not in the node list the aligner
#     sees.
#   * the aligner's domain is `na, nb = sorted(a.nodes), sorted(b.nodes)` and every term it uses is
#     read from `a`/`b`/`sigs_a`/`sigs_b`; the wiring is passed separately as `dense_wiring` and is
#     read ONLY after the alignment returns (joint_mcs.py:779-800, after `al=...` at :644).
#   * the dense FLAGS do not reach the aligner: `candidate_mask` is built from `sigs_a`/`sigs_b`
#     (joint_mcs.py:616-627) and `_owners` only NARROWS the mask for the nodes the join wrote, which
#     on a places-only view is empty on both sides.
#
# So A and B share one alignment, and so does every arm whose GRAPH is the same.  Arm C is not:
# `PLACEMENT_GRADED_POPULATIONS` changes the node signatures themselves (core/types.py, the
# population vector is part of the signature), so its alignment is its own -- measured, not assumed
# (see Topology/M45_REPORT.md step 1).
#
# THE MEMO.  Keyed by the two graphs' identity AND a digest of every parameter whose value can reach
# the aligner, and holding a strong reference to the graphs so an `id()` can never be reused for a
# different object while the entry lives.  The value is the `Alignment` object itself, so a hit is
# the same floats, not recomputed ones.
_ALIGN_MEMO: "OrderedDict[Tuple[Any, ...], Tuple[Any, Any]]" = OrderedDict()
_ALIGN_MEMO_MAX: int = 12
_ALIGN_MEMO_STATS: Dict[str, int] = {"hits": 0, "misses": 0}


def _align_flag_digest() -> str:
    """Every `parameters` name the aligner can read, and its value, as one string."""
    names = sorted(n for n in dir(P)
                   if n.startswith(("MATCH_", "PARTIAL_", "EDGE_MATCH", "PLACEMENT_MATCHER",
                                    "PLACEMENT_DENSE")))
    return "|".join("%s=%r" % (n, getattr(P, n, None)) for n in names)


#: [M45 / step 1b] ONE NODE-SIMILARITY GRID PER PAIR.  `signature_similarity_matrix` fills
#: `[[_sig_similarity(a_i, b_j)]]` bit for bit in vectorised blocks (`matching/signature_matrix.py`,
#: pinned by its own test); measured on the pinned same-object pair it fills the whole 1,530 x 1,649
#: grid in 0.72 s, against 2.1 s for the 150 k candidate pairs alone as scalar calls.  The grid is
#: kept as a float64 array (20 MB, not the 250 MB of the list-of-lists) and the REVERSE directional
#: pass reads its transpose, a view of the same doubles -- no second fill, no second cost.
#:
#: `node_sim` is `0.0` when the two nodes' classes differ, and the scalar returns `0.0` for exactly
#: that case (`core/types._similarity_gaussian`: `class_ != other.class_`), so the grid is the same
#: function on every pair -- checked against the scalar on 200 000 random pairs, 0 differences.
_PAIR_SIM: "OrderedDict[Tuple[Any, ...], Tuple[Any, Any, Any]]" = OrderedDict()
_PAIR_SIM_MAX: int = 3
_PAIR_SIM_STATS: Dict[str, int] = {"fill": 0, "reuse": 0, "declined": 0}


def _pair_sim_grid(a, b, na, nb, sigs_a, sigs_b):
    """(grid, transposed) for this pair, or (None, False) when the grid cannot be used."""
    if not bool(getattr(P, "MATCH_ALIGN_SHARE_SIM", True)):
        return None, False
    key = (id(a), id(b), len(na), len(nb))
    ent = _PAIR_SIM.get(key)
    if ent is not None and ent[0] is a and ent[1] is b:
        _PAIR_SIM.move_to_end(key)
        _PAIR_SIM_STATS["reuse"] += 1
        return ent[2], False
    rkey = (id(b), id(a), len(nb), len(na))
    ent = _PAIR_SIM.get(rkey)
    if ent is not None and ent[0] is b and ent[1] is a:
        _PAIR_SIM.move_to_end(rkey)
        grid = ent[2].T                      # a VIEW: the same doubles, no copy, no refill
        _PAIR_SIM[key] = (a, b, grid)
        _PAIR_SIM_STATS["reuse"] += 1
        while len(_PAIR_SIM) > _PAIR_SIM_MAX:
            _PAIR_SIM.popitem(last=False)
        return grid, True
    try:
        import numpy as _np
        from memory.cores import _sig_similarity
        from matching.signature_matrix import signature_similarity_matrix
        ga = [sigs_a[n][1] for n in na]
        gb = [sigs_b[n][1] for n in nb]
        ka = [sigs_a[n][0] for n in na]
        kb = [sigs_b[n][0] for n in nb]
    except (KeyError, TypeError):
        _PAIR_SIM_STATS["declined"] += 1
        return None, False
    grid = _np.asarray(signature_similarity_matrix(ga, gb, _sig_similarity), dtype=_np.float64)
    #: [M45 / step 1b, MEASURED] `node_sim` GATES ON THE NODE'S KIND BEFORE IT ASKS THE SCALAR --
    #: `if x is None or y is None or x[0] != y[0]: return 0.0` -- and the scalar does NOT make that
    #: test for every pair it is handed: on `apple1 x car1` a Corner against a Junction, a T and a Y
    #: reads 0.43 / 0.69 / 0.68 from `_sig_similarity` and 0.0 through `node_sim`.  The grid is the
    #: scalar's answer, so the gate has to be applied to it, or the seed matrix gains pairs the
    #: shipped path never scores (measured: the sparse pinned score moved +1.4e-05 before this line
    #: existed).  The kinds are coded to small ints once and compared as one outer product.
    _codes: Dict[Any, int] = {}
    ia = _np.array([_codes.setdefault(k, len(_codes)) for k in ka], dtype=_np.int64)
    ib = _np.array([_codes.setdefault(k, len(_codes)) for k in kb], dtype=_np.int64)
    grid *= (ia[:, None] == ib[None, :])
    _PAIR_SIM[key] = (a, b, grid)
    _PAIR_SIM_STATS["fill"] += 1
    while len(_PAIR_SIM) > _PAIR_SIM_MAX:
        _PAIR_SIM.popitem(last=False)
    return grid, False


def _dense_axes():
    """The registered population axes of DENSE_FIELD, in the signature's own order."""
    from core.registries import POPULATION_AXES
    return POPULATION_AXES["DENSE_FIELD"]


def _dense_place_vectors(graph, sigs, nodes):
    """place -> the place's dense CONTENT as a registered population, one axis per axis.

    [M47 / Part 1] THE M46 VECTOR WAS BUILT FROM BIN INDICES AND THAT IS A DEFECT.

    It averaged `signature.quantized` -- seven INTEGER bin indices -- and compared the means with an
    uncentred cosine.  Three things follow, all measured in the M46 audit: theta is a 12-cycle, so
    two nodes at bins 0 and 11 average to 5.5, which is the OPPOSITE orientation, not the mean of
    adjacent ones; sigma is `log2(sigma/5)` quantised, so the mean of bins 0 and 5 is a scale that
    neither node has; and an uncentred cosine over non-negative integer vectors shares a large
    baseline (0.65 between unrelated places), which is why the credit looked like signal.

    The repaired vector is the place's dense content AS A POPULATION: every node carries its
    REGISTERED population already (`lenses/dense_field.signature_of` -> `core.registries
    .population_from_values`), a soft bump per axis with the circular axes wrapped, so summing the
    nodes on a place gives a circular histogram for theta and ordinary histograms elsewhere.  No
    index is ever averaged.

    Returns {place_id: (n_nodes, (axis_vector, ...))}; a place with no dense node is absent, and a
    node whose signature carries no population is skipped (it is not measurable, and M39B's rule is
    that an unmeasured axis is not a measurement).
    """
    import numpy as np
    from matching import placement_join as _PJ
    try:
        own = _PJ._owners(graph)
    except Exception:                                        # pragma: no cover - no join
        return {}
    axes = _dense_axes()
    acc: Dict[int, Any] = {}
    for d, p in own.items():
        got = sigs.get(int(d))
        if got is None:
            continue
        pop = getattr(got[1], "population", None)
        if not pop or len(pop) != len(axes):
            continue
        vec = []
        for a_i, axis in enumerate(axes):
            v = np.asarray([float(x) for x in pop[a_i]], dtype=np.float64)
            if v.size != int(axis.n_bins):
                vec = []
                break
            vec.append(v)
        if not vec:
            continue
        ent = acc.get(int(p))
        if ent is None:
            acc[int(p)] = (1, vec)
        else:
            n, prev = ent
            acc[int(p)] = (n + 1, [u + w for u, w in zip(prev, vec)])
    return acc


def _pop_matrix(pa, pb, axes):
    """Chance-corrected similarity of two place populations, the numpy form of `core.population`.

    Exactly the arithmetic of `core.population.population_similarity_measured`: per axis, a FLAT
    vector (no centred variance) is UNMEASURED and is excluded rather than scored; otherwise the
    CENTRED cosine, clipped at 0; the reading is the weight-normalised mean over the measured axes,
    and `coverage` is the measured share.  Centring is the chance correction: the component every
    pair shares -- the reason the uncentred cosine sat at 0.65 -- is removed before the comparison.

    Returns (sim, measured) where `sim[i, j]` is in [0, 1] and `measured[i, j]` says whether any
    axis was comparable at all on that pair (M39B: an unmeasured pair is not a zero).
    """
    import numpy as np
    n_a, n_b = len(pa), len(pb)
    total = np.zeros((n_a, n_b), dtype=np.float64)
    wsum = np.zeros((n_a, n_b), dtype=np.float64)
    wall = 0.0
    for a_i, axis in enumerate(axes):
        va = np.stack([pa[i][1][a_i] for i in range(n_a)])
        vb = np.stack([pb[j][1][a_i] for j in range(n_b)])
        ca = va - va.mean(axis=1, keepdims=True)
        cb = vb - vb.mean(axis=1, keepdims=True)
        na_ = np.linalg.norm(ca, axis=1)
        nb_ = np.linalg.norm(cb, axis=1)
        w = float(getattr(axis, "weight", 1.0))
        wall += w
        ok = (na_ > 1e-12)[:, None] & (nb_ > 1e-12)[None, :]
        cos = np.zeros((n_a, n_b), dtype=np.float64)
        denom = np.outer(na_, nb_)
        nz = denom > 1e-12
        cos[nz] = (ca @ cb.T)[nz] / denom[nz]
        cos = np.where(ok, np.clip(cos, 0.0, None), 0.0)
        total += np.where(ok, w * cos, 0.0)
        wsum += np.where(ok, w, 0.0)
    measured = wsum > 0.0
    sim = np.zeros((n_a, n_b), dtype=np.float64)
    sim[measured] = total[measured] / wsum[measured]
    return sim, measured


def _dense_match_boost(dense_a, dense_b, na, nb, sigs_a, sigs_b):
    """The dense CONTENT of two places as ONE chance-corrected similarity per comparable place pair.

    [M46 / dense-in-match, repaired by M47 / Part 1] The M46 version blended a raw cosine of
    bin-index means, which shares a baseline between every pair.  This version reads the registered
    populations (`_dense_place_vectors`) and compares them with the chance-corrected, abstaining
    kernel (`_pop_matrix`), then standardises what is left WITHIN ITS OWN ROW, so only the excess
    over the row's own chance can move the seed matrix:

        z(i, j) = (sim(i, j) - row mean) / row sd        over the row's MEASURED pairs
        boost    = clip(z, 0, 3) / 3

    A pair with no comparable axis keeps the sparse value exactly; a place carrying no dense node is
    never penalised for it.  Returns (boost, coverage) or None when the layer has nothing to say.
    """
    import numpy as np
    va = _dense_place_vectors(dense_a, sigs_a, na)
    vb = _dense_place_vectors(dense_b, sigs_b, nb)
    if not va or not vb:
        return None
    ia = [i for i, u in enumerate(na) if int(u) in va]
    ib = [j for j, v in enumerate(nb) if int(v) in vb]
    if not ia or not ib:
        return None
    pa = [va[int(na[i])] for i in ia]
    pb = [vb[int(nb[j])] for j in ib]
    sim, measured = _pop_matrix(pa, pb, _dense_axes())
    if not measured.any():
        return None
    masked = np.where(measured, sim, np.nan)
    mu = np.nanmean(masked, axis=1, keepdims=True)
    sd = np.nanstd(masked, axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        z = (masked - mu) / sd
    z = np.where(measured & (sd > 1e-12), np.clip(z, 0.0, 3.0) / 3.0, 0.0)
    boost = np.zeros((len(na), len(nb)), dtype=np.float64)
    boost[np.ix_(ia, ib)] = z
    cov = float(measured.sum()) / float(measured.size) if measured.size else 0.0
    return boost, cov


def _alignment_memo(a, b, key_extra, build):
    """The cached alignment of (a, b), or `build()`'s answer, under one flag digest."""
    if not bool(getattr(P, "MATCH_ALIGN_MEMO", False)):
        return build()
    key = (id(a), id(b), _align_flag_digest()) + tuple(key_extra)
    hit = _ALIGN_MEMO.get(key)
    if hit is not None:
        _ALIGN_MEMO_STATS["hits"] += 1
        _ALIGN_MEMO.move_to_end(key)
        return hit[2]
    _ALIGN_MEMO_STATS["misses"] += 1
    val = build()
    #: the graphs are held in the entry, so `id()` cannot be recycled under a live key
    _ALIGN_MEMO[key] = (a, b, val)
    while len(_ALIGN_MEMO) > _ALIGN_MEMO_MAX:
        _ALIGN_MEMO.popitem(last=False)
    return val



#: [M61 / STEP 5b] the per-pair charge lines, newest last, bounded so a long run cannot grow.
from collections import deque as _deque
_LAST_CHARGE: "object" = _deque(maxlen=64)

def _directional_joint_mcs(a, b, sigs_a, sigs_b, addrs_a=None, addrs_b=None,
                           address_k=None, placement_images=None, dense_wiring=None):
    """Two graphs in; no labels, training sets, filtering or learned masses.

    Each matched node contributes its signature similarity; each preserved
    same-type edge contributes its parameter similarity, or one unit of
    topology-only presence if either side has no parameters. Identical
    predicates with no shared graded axes are never called a physical reading.
    The numerator is twice the total matched node/edge credit; denominator is
    the number of nodes plus edges on BOTH sides.

    [J4] THE EDGE WEIGHT IS READ IN THE POOLED BRANCH.  The pooled score is
    the offline pooled form, term for term:
    ``2·(node_credit + w·edge_credit) / (na + nb + edge_mass)`` with
    ``w = MATCH_EDGE_WEIGHT``.  The pooled branch used to ignore ``w``
    entirely, so the production number was the offline w=1.0 cell of the
    tuned surface while the SELECTED cell was a different number: no cell
    of the surface was production-equivalent and the selected configuration
    could not be deployed.  The separate-term arm is the OTHER offline form
    (``2·((1−w)·node_term + w·edge_term)``, the two terms on their own
    masses), and it stays behind its own flag.

    [PHASE 3] TWO ARMS, both behind a flag whose default is the historical
    behaviour:

    MATCH_PRESENCE_ONLY_EDGES_ARE_NOT_EVIDENCE -- a matched relation with
    no measured axes on either side is a COUNT, not physics (the tree's own
    rule, core/schema.py::edge_graded_axes).  A CATEGORICAL agreement (the
    same topology class) is physical organization and still earns credit.
    In the pooled branch the two edges it spans leave the denominator;
    under MATCH_SEPARATE_TERM_NORMALIZATION the edge term is charged against
    ALL edges on both sides, so an unpreserved relation always costs.

    MATCH_SEPARATE_TERM_NORMALIZATION -- the node term and the edge term
    are normalized by their OWN masses and combined with
    MATCH_EDGE_WEIGHT, so the held-out graph's edge density cannot
    dominate the pooled denominator (measured: the class-matrix column
    mean correlates -0.995 with the held-out edge count).
    """
    from memory.cores import _sig_similarity
    not_evidence = bool(getattr(P, "MATCH_PRESENCE_ONLY_EDGES_ARE_NOT_EVIDENCE", False))
    separate = bool(getattr(P, "MATCH_SEPARATE_TERM_NORMALIZATION", False))
    exclude_isolated = bool(getattr(
        P, "MATCH_EXCLUDE_ISOLATED_FROM_CORRESPONDENCE", False))
    # [B3] Edge-weight credit mode: matched pairs credit min(weight on each
    # side) in the numerator; the denominators carry the raw weights.
    min_credit = bool(getattr(P, "MATCH_EDGE_MIN_CREDIT", False))

    def _edge_weight(graph, x, y, et):
        """Graded weight of one edge: EdgeParams.confidence (default 1.0)."""
        p = _lookup_edge_params(getattr(graph, "edge_params", None), x, y, et)
        return float(getattr(p, "confidence", 1.0)) if p is not None else 1.0

    # [B3] edge_weight_fn threaded through edge_pair_credit and the alignment.
    # The alignment's internal weight-aware relational path is gated by its
    # own flag (EDGE_MATCH_USE_CONFIDENCE); this wiring makes the weight
    # available without touching that pin.
    def _align_edge_weight(x, y, et):
        return _edge_weight(a, x, y, et)
    # [B8] EXCLUSION IS A DOWN-WEIGHT, NOT A DELETION.  Removing isolated
    # nodes from na/nb made an edgeless graph pair produce an EMPTY alignment:
    # every class then scored 0 and argmax fell to the alphabetical tie-break
    # (the "no-edges 0.1250" artefact).  The correspondence domain is now the
    # SAME for every arm; exclusion is the declared isolated-node weight, and
    # a floor keeps the node term measurable when neither graph has edges.
    na, nb = sorted(a.nodes), sorted(b.nodes)
    if exclude_isolated:
        isolated_floor = float(getattr(P, "MATCH_EXCLUDE_ISOLATED_FLOOR", 0.5))
        isolated_w = min(float(getattr(P, "MATCH_ISOLATED_NODE_WEIGHT", 1.0)),
                         isolated_floor)
    else:
        isolated_w = float(getattr(P, "MATCH_ISOLATED_NODE_WEIGHT", 1.0))
    deg_a = {}
    for s0, d0, _et0 in a.edges:
        deg_a[s0] = deg_a.get(s0, 0) + 1
        deg_a[d0] = deg_a.get(d0, 0) + 1
    deg_b = {}
    for s0, d0, _et0 in b.edges:
        deg_b[s0] = deg_b.get(s0, 0) + 1
        deg_b[d0] = deg_b.get(d0, 0) + 1
    # isolated_w is declared here (the [B8] down-weight rule) but NOT applied
    # inside node_sim.  [T3] The baseline instrument (solver.py / TUNING_REPORT
    # line 39) applies the isolated down-weight at SCORE time, per-node, AFTER
    # the alignment has run on the RAW similarity.  Applying it pre-alignment
    # (inside node_sim) changes the correspondence itself -- the alignment sees
    # a deflated matrix and maps fewer nodes -- so the score is not the baseline
    # cell.  The flag value is unchanged; only the placement moves to score
    # time, where the baseline instrument reads it.
    # [MISSION 12 / step 3] The CONTENT-keyed similarity cache.  `node_sim` is
    # memoised on the node ids of this one directional call; the same signature
    # CONTENT recurs across pairs and across a retrieval run, and the similarity
    # is a pure function of that content (plus the two tolerance flags, which
    # are part of the cache's namespace).  The cached value IS the shipped
    # `_sig_similarity` call, so with the flag off this branch does not exist
    # and with it on the returned floats are the same floats.
    if bool(getattr(P, "MATCH_SIG_SIM_CACHE", False)):
        from matching import sig_sim_cache as _SC

        @lru_cache(maxsize=None)
        def node_sim(u, v):
            x, y = sigs_a.get(u), sigs_b.get(v)
            if x is None or y is None or x[0] != y[0]:
                return 0.0
            return _SC.sim(x[1], y[1], x[0])
    else:
        @lru_cache(maxsize=None)
        def node_sim(u,v):
            x,y=sigs_a.get(u),sigs_b.get(v)
            if x is None or y is None or x[0]!=y[0]: return 0.0
            return _sig_similarity(x[1],y[1])

    unmatched_cost = float(P.MATCH_UNMATCHED_COST)
    if bool(getattr(P, "MATCH_UNMATCHED_COST_DERIVED", False)):
        # [F2] c = mean positive node similarity over the same-lens candidate
        # matrix.  [B9] THE PRICE MUST BE ON q's SCALE.  A relative criterion
        # (the mean of the raw similarities) compared against
        # q = sim*(1-beta) + beta*rel made every >=1-side-edgeless pair
        # unmatchable at high beta with the isolated down-weight on
        # (q = 0.125*sim < c=0.15 collapsed a mapping from 229 to 56 nodes).
        # node_sim is memoized (B3), and the price is scaled by exactly the
        # coefficients q applies to a node similarity, so the comparison is
        # a cost accounting in the objective's own units.
        positive = [s for u in na for v in nb
                    if (s := node_sim(u, v)) > 0.0]
        price_scale = ((1.0 - float(P.MATCH_SYSTEMATICITY_WEIGHT))
                       * isolated_w)
        unmatched_cost = ((math.fsum(positive) / len(positive)) * price_scale
                          if positive else 0.0)

    # [MISSION 9] Build the placement sides for the credited scorer.  The
    # builder needs the PIXELS (the source frame is read off the field), so a
    # caller that wants the scorer must hand them over; when it does not, the
    # flag is on and STRICT is on, the aligner raises instead of skipping.
    _side_a = _side_b = None
    if bool(getattr(P, "PLACEMENT_MATCHER_ENABLED", False)) and placement_images:
        from matching import placement_matcher as _PM
        _img_a, _img_b = placement_images[0], placement_images[1]
        if _img_a is not None and _img_b is not None:
            # [MISSION 12 / step 1b] ONE SIDE PER IMAGE.  The forward and the
            # reverse directional call both build both sides, so the same image's
            # payload was built up to four times per pair.  `build_side_cached` is
            # the same pure function keyed on (graph object, pixels, switches):
            # it returns the identical Side, so every value downstream is
            # unchanged, and the repeat builds disappear.
            #: [M45] the payload cache's switch is read HERE, off the graph-build path: a
            #: payload-cache flag cannot change a graph, so it must not key the graph cache (see
            #: `placement_matcher._SIDE_DISK_DEFAULT`).
            _disk = bool(getattr(P, "PLACEMENT_SIDE_DISK_CACHE", True))
            _side_a = _PM.build_side_cached(_as_image_graph(a, sigs_a), _img_a, disk=_disk)
            _side_b = _PM.build_side_cached(_as_image_graph(b, sigs_b), _img_b, disk=_disk)

    @lru_cache(maxsize=None)
    def edge_sim(x,y,u,v,et):
        return edge_pair_credit(a,b,x,y,u,v,et,edge_weight_fn=_align_edge_weight)

    # [M43] THE PRUNE, if the flag says so.  The DOMAIN stays whole -- `na`/`nb` are the masses
    # every term is divided by, and they do not move -- but the aligner is handed a similarity
    # matrix in which only the pairs graded content can support are scored.  A pruned pair scores
    # 0.0, and the aligner neither evaluates nor charges a zero candidate (its own rule), so the
    # search visits the candidates and the score is still charged on both full graphs.
    _sim_matrix = None
    _cands = None
    if bool(getattr(P, "MATCH_PRUNE_BY_CONTENT", False)):
        import numpy as _np
        _t0 = time.time()
        # [M43 / 1c] the dense node -> owning place map the join wrote (DENSE_IN_PLACE).  A caller
        # may hand us the wrapper OR the graph itself; both carry `.edges`.
        try:
            from matching.placement_join import _owners as _pj_owners
            _own_a = _pj_owners(getattr(a, "subgraph", a))
            _own_b = _pj_owners(getattr(b, "subgraph", b))
        except Exception:                      # a graph without the join: no gate possible
            _own_a = _own_b = {}
        _mask = candidate_mask(sigs_a, sigs_b, na, nb,
                               int(getattr(P, "MATCH_PRUNE_TOP_K", 8)),
                               owners_a=_own_a, owners_b=_own_b,
                               #: [M38 / F5] NO SILENT FALLBACK: the name is declared
                               #: (`MATCH_PRUNE_DENSE_TOP_M = 0`), so a `getattr` default of 24
                               #: here was a SECOND default -- the gate was ON at 24 whenever the
                               #: name was missing, the opposite of the declared value.
                               dense_top_m=int(getattr(P, "MATCH_PRUNE_DENSE_TOP_M", 0)))
        _ii, _jj = _np.nonzero(_mask)
        # per-row candidate lists: the ONLY structure either path needs.  The sparse path reads
        # them directly (never allocating the rectangle); the dense path materialises the same
        # numbers into a rectangle, which is what makes the two comparable to the last bit.
        _rows: List[List[Tuple[int, float]]] = [[] for _ in na]
        _grid, _tr = _pair_sim_grid(a, b, na, nb, sigs_a, sigs_b)
        if _grid is not None:
            #: [M45 / step 1b] the same numbers, one vectorised fill per pair instead of 150 k
            #: scalar calls per pass; the reverse pass reads the transpose of this array.
            for _i, _j in zip(_ii.tolist(), _jj.tolist()):
                _rows[_i].append((int(_j), float(_grid[_i, _j])))
        else:
            for _i, _j in zip(_ii.tolist(), _jj.tolist()):
                _rows[_i].append((int(_j), float(node_sim(na[_i], nb[_j]))))
        _cands = _rows
        if _ii.size and bool(getattr(P, "MATCH_ALIGN_SPARSE", False)):
            _sim_matrix = None            # sparse: the rectangle is never built
        elif _ii.size:
            _sim_matrix = _np.zeros((len(na), len(nb)), dtype=_np.float64)
            for _i, _row in enumerate(_rows):
                for _j, _v in _row:
                    _sim_matrix[_i, _j] = _v
        _pair_prune_stats["calls"] += 1
        _pair_prune_stats["candidates"] += int(_ii.size)
        _pair_prune_stats["of_pairs"] += int(len(na) * len(nb))
        _pair_prune_stats["mask_seconds"] = _pair_prune_stats.get("mask_seconds", 0.0) + \
            round(time.time() - _t0, 3)
        if _ii.size == 0:                    # never search an empty domain
            _sim_matrix = None
            _cands = None
            _pair_prune_stats["fallbacks"] += 1
    #: [M45 / step 1b] THE SEED MATRIX, FILLED ONCE AND SHARED BY BOTH DIRECTIONS.
    #:
    #: `MATCH_PRUNE_BY_CONTENT` is OFF in the shipped configuration, so `_cands` and `_sim_matrix` are
    #: None here and `global_consistency_alignment` would build the whole `len(na) x len(nb)` matrix
    #: itself, pair by pair, through `sim_fn` -- 2.5 M calls of `node_sim` per directional pass, twice
    #: per pair.  `signature_similarity_matrix` produces the same numbers in vectorised blocks, and
    #: the reverse pass reads the array's transpose, so the grid is filled once for the pair.  The
    #: aligner keeps its own list-of-lists of Python floats (`float(sim[i][j])`), so every downstream
    #: value is the same double it was.
    if _cands is None and _sim_matrix is None:
        _grid, _tr = _pair_sim_grid(a, b, na, nb, sigs_a, sigs_b)
        if _grid is not None:
            _sim_matrix = _grid
    #: [M56 / PART A] THE ALIGNER AND SCORER SHARE THE CALIBRATED OBJECTIVE. The shipped arm
    #: obtains per-class nulls from unrelated stored-view alignments and hands the corrected matrix
    #: to the aligner itself. Null-or-worse pairs are exact zeros and stay out of its positive
    #: assignment graph. `pooled_dice` skips this block to reproduce the retired results.
    _new_objective = str(getattr(P, "MATCH_OBJECTIVE", "pooled_dice")) == "chance_corrected"
    _node_chance: Dict[Any, float] = {}
    _edge_chance: Dict[Any, Any] = {}
    _grid = None
    _corrected_grid = None
    if _new_objective:
        from matching import objective as _OBJ
        _grid, _tr = _pair_sim_grid(a, b, na, nb, sigs_a, sigs_b)
        if _grid is None:
            _grid = _OBJ.node_similarity_grid(na, nb, sigs_a, sigs_b)
        _profile = _OBJ.load_node_null_profile()
        _node_chance, _edge_chance = _OBJ.pair_chance_levels(
            a, b, na, nb, sigs_a, sigs_b, grid=_grid, profile=_profile)
        _kinds_a = [(sigs_a.get(n) or (None,))[0] for n in na]
        _kinds_b = [(sigs_b.get(n) or (None,))[0] for n in nb]
        _corrected_grid = _OBJ.corrected_grid(_grid, _kinds_a, _kinds_b, _node_chance)
        if _cands is None:
            _sim_matrix = _corrected_grid
        else:
            # Keep any content-prune mask, but remove every null-or-worse pair from the candidate
            # list: the sparse aligner must not see an explicit zero as a matchable candidate.
            _cands = [[(int(j), float(_corrected_grid[i, int(j)]))
                       for j, _v in row if float(_corrected_grid[i, int(j)]) > 0.0]
                      for i, row in enumerate(_cands)]
            if bool(getattr(P, "MATCH_ALIGN_SPARSE", False)):
                #: [M58 / PART 1b, F9d] THIS USED TO SET `_sim_matrix = None`, and the dense-in-match
                #: block below requires a matrix -- so `chance_corrected` + `MATCH_PRUNE_BY_CONTENT`
                #: + `MATCH_ALIGN_SPARSE` silently skipped `_dense_match_boost` entirely: the flag was
                #: on and the layer never entered the match.  The mask is what makes the sparse matrix
                #: worth building, so it is built (zeros where the corrected grid is <= 0, i.e. at or
                #: worse than chance) instead of discarded; the sparse ALIGNER still reads `_cands`.
                import numpy as _np
                _sim_matrix = _np.zeros_like(_corrected_grid)
                for _i, _row in enumerate(_cands):
                    for _j, _v in _row:
                        _sim_matrix[_i, _j] = _v
            else:
                import numpy as _np
                _sim_matrix = _np.zeros_like(_corrected_grid)
                for _i, _row in enumerate(_cands):
                    for _j, _v in _row:
                        _sim_matrix[_i, _j] = _v
    #: [M46 / dense-in-match] THE DENSE LAYER ENTERS THE MATCH.
    #:
    #: The audit (dense_audit/a1, a2, a3) measured the blended dense term as anti-predictive on the
    #: door's own score (dense-only AUC 0.167 on 1 true vs 12 false, and the true pair earning
    #: 63.7 units of wiring credit against a false pair's 241), while the dense CONTENT on its own
    #: carries real identity information (bag AUC 0.639 over 40 objects).  A pair-wide rate cannot
    #: use that: every pair shares the baseline.  Here the dense evidence is spent where the
    #: alignment can act on it -- one chance-corrected similarity per PLACE PAIR, blended into the
    #: seed matrix.  A place with no dense content keeps its sparse value exactly, so the layer can
    #: never punish a place for carrying no texture, and a pair with no dense evidence at all is the
    #: sparse pair, bit for bit.
    if (_sim_matrix is not None and dense_wiring is not None
            and bool(getattr(P, "PLACEMENT_DENSE_IN_MATCH", False))):
        _got = _dense_match_boost(dense_wiring[0], dense_wiring[1], na, nb, sigs_a, sigs_b)
        if _got is not None:
            import numpy as _np
            _boost, _cov = _got
            _alpha = float(getattr(P, "PLACEMENT_DENSE_MATCH_ALPHA", 0.5))
            _base = _np.asarray(_sim_matrix, dtype=_np.float64)
            _mix = (1.0 - _alpha) * _base + _alpha * _boost
            #: only where the layer has evidence AND the pair is comparable at all
            _sim_matrix = _np.where((_boost > 0.0) & (_base > 0.0), _mix, _base)
    #: [M45 / 1] ONE ALIGNMENT PER GRAPH PAIR.  The build below is a pure function of the two
    #: places-only views, the signature maps and the flags in the digest, so a second arm asking
    #: for the same pair gets the same `Alignment` object instead of a second search.
    _build_kw = dict(
        nodes_a=na, nodes_b=nb, sim_fn=node_sim, sim=_sim_matrix, cands=_cands,
        #: [M56 / PART 1] the rebuilt objective is edge-order independent by construction: the
        #: aligner is handed the edges in the canonical order, so the incidence it builds -- and
        #: every tie it breaks -- cannot depend on the order the edge list arrived in.  The
        #: retired arm keeps the order it always had, so its old numbers are reproducible.
        edges_a=(sorted(a.edges, key=edge_key) if _new_objective else a.edges),
        edges_b=(sorted(b.edges, key=edge_key) if _new_objective else b.edges),
        unmatched_cost=unmatched_cost,
        systematicity_weight=float(P.MATCH_SYSTEMATICITY_WEIGHT),
        rounds=int(P.MATCH_ALIGN_ROUNDS),
        #: [M60 / PART 4 -- THE SCALING FLAG COULD NOT REACH THE SOLVER]  This call site
        #: passes the budget EXPLICITLY, and `alignment.py`'s scaling block only fires when
        #: `max_pair_evals is None` -- so `MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS` was dead on
        #: every path that goes through `joint_mcs`, which is every scored pair.  Measured:
        #: baseline / degree0 / budget / both all returned the SAME score on 8 DEV pairs and
        #: all four still reported `budget_exhausted`.  The flag is honoured here by handing
        #: `None` to the solver, which is exactly the "let the budget be derived" mode the
        #: block implements; with the flag OFF the configured value is passed unchanged, so
        #: the off path is bit-identical.
        max_pair_evals=(None if bool(getattr(P, "MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS", False))
                        else int(P.MATCH_ALIGN_MAX_PAIR_EVALS)),
        budget_refinement_only=bool(P.MATCH_ALIGN_BUDGET_REFINEMENT_ONLY),
        # [A5] the geometry the occlusion credit needs
        anchors_a=getattr(a,"anchor_of_node",None),
        anchors_b=getattr(b,"anchor_of_node",None),
        junctions_a=getattr(a,"t_junctions",None) or (),
        junctions_b=getattr(b,"t_junctions",None) or (),
        edge_similarity=edge_sim,
        # [B2] the vector address is a fast code of node similarity; it ONLY
        # seeds the alignment (multiplies the seed matrix).  It never enters
        # the objective.
        addrs_a=getattr(a,"addrs",None) if addrs_a is None else addrs_a,
        addrs_b=getattr(b,"addrs",None) if addrs_b is None else addrs_b,
        address_k=address_k,
        edge_weight_fn=_align_edge_weight,
        # [MISSION 9 / dark] the credited scorer.  Sides are built HERE, from
        # the graph and the pixels it came from, only when the flag is on and a
        # caller supplied the images; otherwise both stay None and the aligner's
        # new block never runs.
        placement_side_a=_side_a,
        placement_side_b=_side_b,
        placement_images=(_img_a, _img_b) if _side_a is not None else None)
    al = _alignment_memo(a, b, (len(na), len(nb), _cands is not None),
                         lambda: global_consistency_alignment(**_build_kw))
    del _build_kw
    assert len(set(al.mapping.values()))==len(al.mapping)
    b_und={(min(x,y),max(x,y),et) for x,y,et in b.edges if et in UNDIRECTED_EDGE_TYPES}
    b_dir={(x,y,et) for x,y,et in b.edges if et not in UNDIRECTED_EDGE_TYPES}
    a_und={(min(x,y),max(x,y),et) for x,y,et in a.edges if et in UNDIRECTED_EDGE_TYPES}
    a_dir={(x,y,et) for x,y,et in a.edges if et not in UNDIRECTED_EDGE_TYPES}
    credits=[];graded=[];presence=0
    #: [M61 / STEP 5b] every credited relation, tagged with the A-nodes it spans, so the
    #: correspondence charge below can subtract exactly the credits it removes -- from the SAME
    #: numbers the score used, not a re-derivation that could drift.
    credited_pairs=[]
    presence_credit=0.0;presence_pairs=0
    # [B3] raw weight of the presence-only edges (subtracted from the
    # weighted denominator, mirroring the count subtraction).
    presence_weight=0.0
    # [J8] the presence-only relations among the CHECKABLE ones (both
    # endpoints mapped): they can never earn, so they leave the edge mass.
    presence_checkable_a=0
    presence_checkable_b=0
    for x,y,et in sorted(a.edges,key=edge_key):
        u,v=al.mapping.get(x),al.mapping.get(y)
        if u is None or v is None:continue
        target=(min(u,v),max(u,v),et) if et in UNDIRECTED_EDGE_TYPES else (u,v,et)
        present=(target in b_und if et in UNDIRECTED_EDGE_TYPES else target in b_dir)
        if not present:continue
        p=_lookup_edge_params(a.edge_params,x,y,et);q=_lookup_edge_params(b.edge_params,u,v,et)
        # [B7] INCOMPARABLE IS NOT CONTRADICTORY: a relation with no common
        # ontology is neither credited NOR charged -- it leaves both the
        # numerator and the denominator.
        if edge_params_incomparable(p,q):
            continue
        if edge_graded_axes(p,q)>0:
            value=edge_sim(x,y,u,v,et)
            graded.append(value)
            if min_credit:
                # [B3] numerator: min(weight on each side) * similarity
                wa=_edge_weight(a,x,y,et); wb=_edge_weight(b,u,v,et)
                credits.append(min(wa, wb) * value)
                credited_pairs.append(((x, y), min(wa, wb) * value))
            else:
                credits.append(value)
                credited_pairs.append(((x, y), value))
        else:
            # [PHASE 3 / I5] NO MEASURED AXES: this is the topological fact
            # that the relation exists on both sides -- a membership flag, a
            # parameter-less predicate -- and the tree's own rule calls that
            # "a count", not physics.  The historical behaviour credits it a
            # FULL unit of evidence; the flag withholds that credit and
            # removes the two edges it spans from the denominator.
            #
            # [J1] THE CATEGORICAL CREDIT IS READ HERE.  A CATEGORICAL
            # agreement -- the same topology class on both sides, e.g. "a T
            # junction joining these two contours" -- is physical
            # organization, and `edge_pair_credit` already reads it (the
            # identity axes that agree).  The loop used the RAW typed
            # similarity instead, which reads a categorical agreement as
            # 0.0 (no common MEASURED axis), so a T junction that was a T
            # junction on both sides earned NOTHING here while the
            # alignment itself was told it was evidence.
            raw = edge_sim(x,y,u,v,et)
            # [J2] the WITHHELD mass is what the relation would have earned
            # without the flag, read with the same (fixed) rules: a relation
            # with no parameters on BOTH sides is the historical full unit, a
            # relation measured on ONE side only is a missing measurement and
            # worth nothing, and a relation with parameters on both sides is
            # worth its typed similarity.
            withheld=(1.0 if (p is None and q is None)
                      else (0.0 if (p is None or q is None)
                            else _pair_edge_sim_typed(x,y,et,p,u,v,et,q,False)))
            presence+=1
            presence_credit+=withheld
            presence_checkable_a+=1
            if not_evidence and raw <= 0.0:
                # the presence-only edges (one on each side) can never earn,
                # so they must not dilute the mass that can
                presence_pairs+=1
                if min_credit:
                    presence_weight += (_edge_weight(a,x,y,et)
                                        + _edge_weight(b,u,v,et))
            else:
                if min_credit:
                    # [B3] the categorical credit is also weighted by the
                    # weaker side's edge weight
                    wa=_edge_weight(a,x,y,et); wb=_edge_weight(b,u,v,et)
                    credits.append(min(wa, wb) * raw)
                    credited_pairs.append(((x, y), min(wa, wb) * raw))
                else:
                    credits.append(raw)
                    credited_pairs.append(((x, y), raw))
    # [T3] SCORE-TIME ISOLATED DOWN-WEIGHT.  The baseline instrument
    # (solver.py / TUNING_REPORT line 39) applies the isolated-node weight
    # AFTER the alignment, per mapped node, to the node credit only.  node_sim
    # is raw now; here each mapped pair's contribution is scaled by
    # isolated_w when either endpoint is isolated.  This is the placement the
    # baseline cell declares (isolated=downweight), not a new mechanism.
    nodes=math.fsum(node_sim(u,v) * (
        isolated_w if (deg_a.get(u, 0) == 0 or deg_b.get(v, 0) == 0) else 1.0
    ) for u,v in sorted(al.mapping.items()))
    # [M38 / 1a] THE DENSE WIRING.  The door aligned the PLACES; the layer's relations were
    # never read by anything that scores.  With the flag on, the correspondence is carried to
    # the dense population through the places that own it and every wiring relation that the
    # correspondence preserves is credited here, ONCE, by the same typed edge credit the graph
    # already uses.  Nothing else changes: the credited relations simply join `credits`, and
    # their count joins the edge mass below, so the score is the shipped formula over a
    # larger set of relations.  Flag off: this block does not run and the number is bit-identical.
    dense_record = None
    wiring_credit = 0.0
    wiring_mass = 0.0
    dense_node_credit = 0.0
    dense_node_mass = 0.0
    # [M40 / 3a] the SECOND dense arm, read from the same alignment: the correspondence is
    # chosen by content inside the same gate, and everything else (mass, kernel, formula) is
    # the geometric arm's.  Built only when the flag is on, so with it off the cost and the
    # numbers are exactly M39's.
    content_credit = 0.0
    content_node_credit = 0.0
    content_record = None
    _swc = 0.0                       # overwritten wherever `score_wired` is computed
    if dense_wiring is not None and not _new_objective:
        from matching import placement_join as _PJ
        _fa, _fb = dense_wiring
        if _fa is not None and _fb is not None:
            # the kernel is bound inside, on the JOINED graphs: the places-only view this
            # alignment ran on carries no parameters for the wiring relations.
            #: [M39B / item 1] the correspondence is the DECLARED one (`content` by default):
            #: the node's own content chooses who is who, the geometry is the relation that is
            #: then credited.  See `PLACEMENT_DENSE_CORRESPONDENCE` for the measurements.
            _dc, dense_record = _PJ.dense_wiring_credit(
                _fa, _fb, dict(al.mapping),
                correspondence=str(getattr(P, "PLACEMENT_DENSE_CORRESPONDENCE", "content")))
            wiring_credit = math.fsum(_dc)
            wiring_mass = float(dense_record["mass"])
            # [M39 / 1c] the dense CONTENT joins the node term, and every dense node on
            # both sides joins the node mass -- the same principle the places follow.
            dense_node_credit = float(dense_record["dense_content"]["credit"])
            dense_node_mass = float(dense_record["dense_content"]["mass"])
            if bool(getattr(P, "PLACEMENT_DENSE_CONTENT_MATCH", False)):
                _dc2, content_record = _PJ.dense_wiring_credit(_fa, _fb, dict(al.mapping),
                                                               correspondence="content")
                content_credit = math.fsum(_dc2)
                content_node_credit = float(content_record["dense_content"]["credit"])
    edge_credit=math.fsum(credits)
    rev={v:k for k,v in al.mapping.items()}
    # [TUNE / DENOMINATOR] the checkable masses and the image-side credit.
    # checkable_a counts A edges with BOTH endpoints mapped; checkable_b the
    # same from B's side through the inverse mapping.  The b-side credit is
    # only needed by the non-historical denominator modes.
    mode=str(getattr(P, "MATCH_EDGE_DENOMINATOR_MODE", "all"))
    gamma=float(getattr(P, "MATCH_COVERAGE_EXPONENT_GAMMA", 1.0))
    checkable_a=sum(1 for x,y,_et in a.edges
                    if al.mapping.get(x) is not None and al.mapping.get(y) is not None)
    checkable_b=sum(1 for x,y,_et in b.edges
                    if rev.get(x) is not None and rev.get(y) is not None)
    # [B3] raw edge-weight masses for the weighted denominator
    raw_mass_a = math.fsum(_edge_weight(a, x, y, et) for x, y, et in a.edges)
    raw_mass_b = math.fsum(_edge_weight(b, x, y, et) for x, y, et in b.edges)
    # [B3] raw weight of the CHECKABLE edges (both endpoints mapped), for the
    # checkable/per_side denominator arms.
    checkable_mass_a = math.fsum(
        _edge_weight(a, x, y, et) for x, y, et in a.edges
        if al.mapping.get(x) is not None and al.mapping.get(y) is not None)
    checkable_mass_b = math.fsum(
        _edge_weight(b, x, y, et) for x, y, et in b.edges
        if rev.get(x) is not None and rev.get(y) is not None)
    b_credit=0.0
    if mode != "all":
        for x,y,et in sorted(b.edges,key=edge_key):
            u,v=rev.get(x),rev.get(y)
            if u is None or v is None:continue
            target=(min(u,v),max(u,v),et) if et in UNDIRECTED_EDGE_TYPES else (u,v,et)
            present=(target in a_und) if et in UNDIRECTED_EDGE_TYPES else (target in a_dir)
            if not present:continue
            p=_lookup_edge_params(b.edge_params,x,y,et);q=_lookup_edge_params(a.edge_params,u,v,et)
            # [B7] an incomparable relation leaves the denominator too
            if edge_params_incomparable(p,q):
                continue
            if edge_graded_axes(p,q)>0:
                b_credit+=edge_sim(u,v,x,y,et)
            else:
                # [J1] the categorical credit is read here too, for the
                # reason given in the A-side loop.
                raw=edge_sim(u,v,x,y,et)
                presence_checkable_b+=1
                if not not_evidence or raw > 0.0:
                    b_credit+=raw
    if mode == "all" and gamma == 1.0:
        if min_credit:
            # [B3] denominators carry the raw weights, not the counts
            denom=len(na)+len(nb)+raw_mass_a+raw_mass_b
            if presence_pairs:
                denom=max(0,denom-presence_weight)
        else:
            denom=len(na)+len(nb)+len(a.edges)+len(b.edges)
            if presence_pairs:
                # the presence-only edges (one on each side) can never earn, so they
                # must not dilute the mass that can
                denom=max(0,denom-2*presence_pairs)
        node_denom=len(na)+len(nb)
        if separate:
            # [FIX 2] The edge term charges against ALL edges on both sides.
            # Preserving 10% of the edges must score at most 0.10 on this term.
            edge_denom=(raw_mass_a+raw_mass_b) if min_credit else (len(a.edges)+len(b.edges))
        else:
            edge_denom=(max(0, raw_mass_a+raw_mass_b-presence_weight)
                        if min_credit else
                        max(0,len(a.edges)+len(b.edges)-2*presence_pairs))
        node_term=(nodes/node_denom) if node_denom else 0.0
        edge_term=(edge_credit/edge_denom) if edge_denom else 0.0
        # [J4] MATCH_EDGE_WEIGHT IS READ IN THE POOLED BRANCH.  It was not:
        # the pooled branch always gave the edge term its FULL weight, so
        # the parameter had no effect on the production score at all.  The
        # production number was the offline w=1.0 cell of the tuned surface
        # exactly, while the SELECTED cell was a different number (0.669147
        # against 0.867295), so NO cell of the surface was
        # production-equivalent and the selected configuration could not be
        # deployed.  The form is the offline pooled form, term for term:
        #     2·(node_credit + w·edge_credit) / (na + nb + edge_mass)
        # so the production score now EQUALS the tuned cell it names.
        w=float(P.MATCH_EDGE_WEIGHT)
        if separate:
            # [FIX 2] the separate-term arm is the OTHER offline form: the
            # two terms on their OWN masses, blended with the declared
            # weight.
            score=2.0*((1.0-w)*node_term+w*edge_term)
        else:
            # [M38 / 1a] THE WIRING, IN THE DOOR'S OWN FORMULA.  The wiring relations are
            # charged exactly like the graph's own edges -- both sides' relations in the
            # denominator, the preserved ones in the numerator -- with the SAME declared
            # weight.  No new parameter enters: `score_wired` is the shipped expression over
            # the enlarged relation set.  With the flag off it is measured but not returned.
            if bool(getattr(P, "PLACEMENT_DOOR_DENSE_WIRING", False)) and (wiring_mass or dense_node_mass):
                score=2.0*((nodes+dense_node_credit)+w*(edge_credit+wiring_credit)) \
                    /(denom+dense_node_mass+wiring_mass) \
                    if (denom+dense_node_mass+wiring_mass) else 0.0
            else:
                score=2.0*(nodes+w*edge_credit)/denom if denom else 0.0
        score_wired=((2.0*((nodes+dense_node_credit)+w*(edge_credit+wiring_credit))
                      /(denom+dense_node_mass+wiring_mass))
                     if ((wiring_mass or dense_node_mass)
                         and (denom+dense_node_mass+wiring_mass)) else float(score))
        _swc = ((2.0*((nodes+content_node_credit)+w*(edge_credit+content_credit))
                 /(denom+dense_node_mass+wiring_mass))
                if (content_record is not None and (wiring_mass or dense_node_mass)
                    and (denom+dense_node_mass+wiring_mass)) else float(score_wired))
        if dense_record is not None:
            dense_record["score_content_arm"] = float(_swc)
            if content_record is not None:
                # [M40 / 3a] the content arm's own pieces, so E5 can be read per arm from the
                # same stored record (the geometric arm's pieces stay where M39 put them).
                dense_record["content_arm"] = content_record
            # [M39 / 1d] EVERY PIECE THE WIRED SCORE IS MADE OF, in the one record the caller
            # gets back.  With these a reader can rebuild `score_wired` exactly, without
            # rescoring:  2*((node_credit + dense_node_credit) + w*(edge_credit +
            # wiring_credit)) / ((node_mass + dense_node_mass) + (edge_mass + wiring_mass)).
            # `score_shipped` is assigned below, so the score pair is attached there.
            dense_record["places"] = {"node_credit": float(nodes),
                                      "node_mass": float(len(na) + len(nb)),
                                      "edge_credit": float(edge_credit),
                                      "edge_mass": float(denom - (len(na) + len(nb))),
                                      "w": float(w)}
            dense_record["score"] = {"wired": float(score_wired)}
        edge_credit_total=edge_credit
        edge_mass=float(edge_denom)
        denom=node_denom+edge_mass
    else:
        # [TUNE / DENOMINATOR] the arms the grid measures.  The node mass is
        # always na+nb; only the edge mass changes.  gamma < 1 makes the
        # charge for an unmatched edge sublinear instead of a full unit.
        #
        # [J8] THE PRESENCE-ONLY EDGES LEAVE THE EDGE MASS IN EVERY ARM.
        # They can never earn (a relation with no measured axes has no
        # physics to read), so they must not dilute the mass that can.  The
        # pooled branch already did this; the checkable and per_side arms
        # counted them, so the same graph scored differently depending on
        # which denominator was declared -- for a reason that has nothing to
        # do with the physics.
        if mode == "checkable":
            if min_credit:
                edge_mass=float(2*min(checkable_mass_a, checkable_mass_b))
            else:
                edge_mass=float(2*min(checkable_a-presence_checkable_a,
                                      checkable_b-presence_checkable_b))
        elif mode == "per_side":
            if min_credit:
                edge_mass=float(checkable_mass_a+checkable_mass_b)
            else:
                edge_mass=float((checkable_a-presence_checkable_a)
                                +(checkable_b-presence_checkable_b))
        else:
            if min_credit:
                edge_mass=float(max(0,raw_mass_a+raw_mass_b-presence_weight))
            else:
                edge_mass=float(max(0,len(a.edges)+len(b.edges)-2*presence_pairs))
        edge_mass=max(0.0,edge_mass)
        if gamma != 1.0:
            edge_mass=float(edge_mass**gamma) if edge_mass>0.0 else 0.0
        edge_credit_total=edge_credit+b_credit
        node_denom=len(na)+len(nb)
        denom=node_denom+edge_mass
        node_term=(nodes/node_denom) if node_denom else 0.0
        edge_term=(edge_credit_total/edge_mass) if edge_mass else 0.0
        # [J4] the same declared weight here: the arms of the grid are
        # measured with the weight they declare.
        w=float(P.MATCH_EDGE_WEIGHT)
        score=2.0*(nodes+w*edge_credit_total)/denom if denom else 0.0
        score_wired=(2.0*(nodes+w*(edge_credit_total+wiring_credit))/(denom+wiring_mass)
                     if (wiring_mass and (denom+wiring_mass)) else float(score))
        _swc = (2.0*(nodes+w*(edge_credit_total+content_credit))/(denom+wiring_mass)
                if (content_record is not None and wiring_mass and (denom+wiring_mass))
                else float(score_wired))
    # [MISSION 11 / step 1] THE PAIR SCORE ITSELF.  Placement has so far only
    # moved the MAPPING; the number a retrieval arm ranks by is this one, and it
    # knows nothing about the evidence that produced the correspondence.  With
    # the dark flag on, one term is ADDED to the shipped score:
    #     score' = score + w * E
    # with E the coverage-neutral, shrinkage-damped mean centred placement credit
    # (see placement_evidence above and parameters/_text.py for the definition
    # written down before the fit).  Flag off: `score` is byte-for-byte the
    # shipped number and nothing below runs.
    #
    # [M42 / 2a] THE NODE TERM, CHARGED PER SIDE.  `2*credit/(|A|+|B|)` is the harmonic mean of
    # `credit/|A|` and `credit/|B|`; the flag replaces that mean by the MINIMUM of the two, scaled
    # by the same node mass and divided by the same denominator, so the edge term, the masses, the
    # weight and the alignment are untouched:
    #     shipped   (H*M + 2*w*E) / (M + edge_mass)
    #     per-side  (m*M + 2*w*E) / (M + edge_mass)     m = min(credit/|A|, credit/|B|)
    # ALGEBRA CHECK (a test pins it): H*M == 2*credit exactly, so with the flag off this branch is
    # not entered and `score` is the shipped number to the last bit.
    scorer_record = None
    _per_side = bool(getattr(P, "PLACEMENT_NODE_PER_SIDE", False))
    _record_on = _per_side or bool(getattr(P, "PLACEMENT_SCORER_RECORD", False))
    _na_len, _nb_len = int(len(na)), int(len(nb))
    _node_mass = float(_na_len + _nb_len)
    _h = (2.0 * nodes / _node_mass) if _node_mass else 0.0
    _n_a = (nodes / _na_len) if _na_len else 0.0
    _n_b = (nodes / _nb_len) if _nb_len else 0.0
    _m = min(_n_a, _n_b)
    _den = float(_node_mass + edge_mass)
    # `edge_credit_total` is the same number the shipped expression used in both denominator
    # branches (== edge_credit in the shipped `all` mode, edge_credit + b_credit otherwise).
    _score_per_side = ((_m * _node_mass + 2.0 * w * edge_credit_total) / _den) if _den else 0.0
    if _record_on:
        scorer_record = {"node_credit": float(nodes), "node_mass_a": _na_len,
                         "node_mass_b": _nb_len, "node_mass": _node_mass,
                         "node_term_harmonic": float(_h), "node_fraction_a": float(_n_a),
                         "node_fraction_b": float(_n_b), "node_term_min": float(_m),
                         "edge_credit": float(edge_credit_total), "edge_mass": float(edge_mass),
                         "w": float(w), "denominator": _den,
                         "score_shipped": float(score), "score_per_side": float(_score_per_side),
                         "n_mapped": int(len(al.mapping))}
    if _per_side and not _new_objective:
        score = _score_per_side
    #: what the result carries; the rebuilt objective replaces every one of these below.
    # =====================================================================================
    # [M61 / STEP 5b] THE CORRESPONDENCE ABSTENTION CHARGE.
    # Pre-registered in Topology/M61_STEP5B_RULE.md, committed and pushed BEFORE this code.
    # The arithmetic lives in ONE place (`matching.charge_lab.charge_score`) so the guard tests
    # exercise the shipped formula instead of a copy of it.
    # =====================================================================================
    # An abstention is the ABSENCE OF A MEASUREMENT, not evidence about the object.  Every arm
    # below is read from THIS ONE ALIGNMENT, so the arms are commensurable: nothing re-aligns.
    _charge = str(getattr(P, "MATCH_CORRESPONDENCE_CHARGE", "off"))
    #: [M61 / STEP 5d] the kept-distinct rows are recorded for the measurement even with no charge
    _kept_distinct = tuple(getattr(al, "kept_distinct_nodes", ()) or ())
    _abst = set(getattr(al, "abstained_nodes", ()) or ())
    charge_record = None
    if _abst and _charge in ("delete", "keep_zero", "exclude"):
        from matching.charge_lab import charge_score
        _abst_pairs = [(u, v) for u, v in sorted(al.mapping.items()) if u in _abst]
        #: the node credit the abstention removes, computed the way `nodes` is computed
        _lost_node = math.fsum(
            node_sim(u, v) * (isolated_w if (deg_a.get(u, 0) == 0 or deg_b.get(v, 0) == 0) else 1.0)
            for u, v in _abst_pairs)
        #: the edge credit the abstention removes, read from the SAME tagged credits the score
        #: used -- never a re-derivation, so the two cannot drift apart.
        _lost_edge = math.fsum(c for (x, _y), c in credited_pairs if x in _abst)
        _touch_a = float(math.fsum(_edge_weight(a, x, y, et) for x, y, et in a.edges
                                   if x in _abst or y in _abst))
        _touch_b = float(math.fsum(_edge_weight(b, x, y, et) for x, y, et in b.edges
                                   if (x in rev and rev[x] in _abst)
                                   or (y in rev and rev[y] in _abst)))
        _ckw = dict(node_credit=float(nodes), edge_credit=float(edge_credit_total),
                    node_mass=float(_node_mass), edge_mass=float(edge_mass),
                    lost_node=float(_lost_node), lost_edge=float(_lost_edge),
                    touch_a=_touch_a, touch_b=_touch_b, w=float(w),
                    abstained_nodes=len(_abst), abstained_pairs=len(_abst_pairs),
                    unshot=float(score))
        score, charge_record = charge_score(_charge, **_ckw)
        #: [RULE 4] EVERY CHARGE FROM THIS ONE ALIGNMENT.  The arms must be commensurable, so
        #: they are all computed here, from the same alignment, in the same pass -- a read that
        #: re-aligned per charge would let an alignment difference wear a charge's name, which is
        #: precisely the defect this mission exists to stop.  No extra alignment is run.
        _variants = {}
        for _c in ("off", "delete", "keep_zero", "exclude"):
            _variants[_c] = float(charge_score(_c, **_ckw)[0])
        charge_record["variants"] = _variants
        #: the compact line a measurement reads: no alignment re-run, no rescoring, and the
        #: abstention's own accounting beside it.
        _LAST_CHARGE.append({"charge": _charge,
                             "variants": _variants,
                             "abstained": len(_abst), "abstained_pairs": len(_abst_pairs),
                             "mapped": int(len(al.mapping)),
                             "share": float(charge_record["measured_share"])})
    _ret = {"mapping": dict(al.mapping), "matched": len(credits), "graded": len(graded),
            "charge_record": charge_record,
            "n_kept_distinct": len(_kept_distinct),
            "graded_sum": math.fsum(graded), "presence": presence,
            "presence_credit": presence_credit, "node_credit": nodes,
            "edge_credit": edge_credit_total, "node_term": node_term, "edge_term": edge_term,
            "denom": float(denom), "wired": float(score_wired), "wired_content": float(_swc),
            "dense_record": dense_record, "scorer_record": scorer_record}
    if _new_objective:
        # [M56 / PART 1] the rebuilt objective, over the mapping the aligner produced.  A pair at
        # null-or-worse nodes are excluded from the mapping here; node sides, a single edge term,
        # and the per-place term are averaged arithmetically (zero lowers, but does not collapse).
        # `dense_wiring`
        # carries the JOINED graphs, which is where a place's own dense content lives.
        from matching import objective as _OBJ
        _new_score, _new_record = _OBJ.chance_corrected_objective(
            a, b, sigs_a, sigs_b, dict(al.mapping), grid=_grid,
            node_chance=_node_chance, edge_chance=_edge_chance,
            joined=dense_wiring if dense_wiring is not None else None,
            #: [M61 / STEP 5b] the objective is what the tree scores, so the charge is made
            #: THERE.  With the layer off `_abst` is empty and both arguments are inert.
            abstained=tuple(_abst), charge=_charge,
            kept_distinct=tuple(getattr(al, "kept_distinct_nodes", ()) or ()))
        score = float(_new_score)
        _t = _new_record["terms"]
        _ret.update({
            "mapping": {int(u): int(v) for u, v in _new_record["node"]["mapping"].items()},
            "matched": int(_new_record["edge"]["n_preserved"]),
            "graded": int(_new_record["edge"]["n_preserved"]),
            "graded_sum": float(_new_record["edge"]["raw_credit"]),
            "presence": int(_new_record["edge"]["n_presence_only"]),
            "presence_credit": 0.0,
            "node_credit": float(_new_record["node"]["credit"]),
            "edge_credit": float(_new_record["edge"]["credit"]),
            "node_term": float(_OBJ.measured_mean([_t["node_query"], _t["node_stored"]])),
            "edge_term": (0.0 if _t["edge"] is None else float(_t["edge"])),
            # the rebuilt score has no single pooled denominator; the edge capacity (the most a
            # one-to-one correspondence can preserve) is reported in the slot.
            "denom": float(_new_record["edge"]["capacity"]),
            "wired": float(_new_score), "wired_content": float(_new_score),
            "dense_record": _new_record["place"],
            "scorer_record": _new_record,
            "charge_record": _new_record.get("charge") or charge_record,
        })
    #: [M61 / STEP 5b] `score_shipped` is what every harness reads, so the charge must land here
    #: or it would be invisible to the measurement and the layer would look inert AGAIN -- the
    #: exact failure STEP 5 was sent to find.  With the charge off this is the shipped number.
    if charge_record is not None:
        charge_record["score_before_charge"] = float(charge_record["score_unshot"])
    score_shipped = float(score)
    if dense_record is not None and not _new_objective:
        # [M39 / 1d] the shipped arm's own number, beside the wired one (see the record block
        # above where every other piece is attached).
        dense_record["score"] = {"places": float(score_shipped), "wired": float(score_wired),
                                 "wired_content": float(_swc)}
    ev = 0.0
    judged = 0
    share = 0.0
    if bool(getattr(P, "PLACEMENT_SCORE_EVIDENCE", False)):
        if _side_a is not None and _side_b is not None:
            from matching import placement_matcher as _PM
            _fit, _pfit = _PM.fit_objects()
            _b = _PM.frozen()
            ev, judged, share = placement_evidence(
                dict(_ret["mapping"]), _side_a, _side_b, _fit, _pfit,
                float(_b["_a_exist"]), float(_b["_a_geom"]))
            w_score = float(getattr(P, "PLACEMENT_SCORE_WEIGHT", 0.0))
            score = score_shipped + w_score * ev
            PLACEMENT_SCORE_STATS["pairs_scored"] += 1
            PLACEMENT_SCORE_STATS["mapped_nodes"] += len(_ret["mapping"])
            PLACEMENT_SCORE_STATS["judged_nodes"] += judged
            if abs(ev) > 0.0:
                PLACEMENT_SCORE_STATS["nonzero_evidence"] += 1
        else:
            # Flag on with no sides: in TEST MODE that is a wiring error and it
            # raises; in production it is counted and the shipped score stands.
            PLACEMENT_SCORE_STATS["pairs_no_sides"] += 1
            if bool(getattr(P, "PLACEMENT_MATCHER_STRICT", False)):
                PLACEMENT_SCORE_STATS["strict_failures"] += 1
                raise RuntimeError(
                    "PLACEMENT_SCORE_EVIDENCE needs placement_images for both "
                    "sides; got none (strict mode)")
    return JointMCS(float(score),_ret["mapping"],_ret["matched"],_ret["graded"],_ret["graded_sum"],_ret["presence"],al.budget_exhausted,_ret["presence_credit"],_ret["node_credit"],_ret["edge_credit"],_ret["node_term"],_ret["edge_term"],_ret["denom"],score_shipped,_ret["wired"],_ret["wired_content"],float(ev),int(judged),float(share),_ret["dense_record"],_ret["scorer_record"],
                     _ret.get("charge_record") or {})


def _segmented_channel_joint_mcs(a, b, sigs_a, sigs_b, placement_images=None,
                                 dense_wiring=None):
    """[M64 / STAGE 3] THE SEGREGATED-CHANNEL PAIR SCORE.

    `MATCH_SEGREGATED_CHANNELS` ON: the two graphs are partitioned by the four-channel
    partition (`channel_graphs.channel_subgraphs`), each channel is aligned INDEPENDENTLY
    (the better of the two alignment directions by channel score), every channel is scored
    by the chance-corrected objective restricted to its own nodes/edges, and the four
    channel scores are fused by `channel_fusion.pair_score` against the reserved-reference
    channel nulls (`channel_null_profile.json`).

    Returns a `JointMCS` whose `score` and `score_shipped` are the FUSED channel score,
    whose `mapping` is the union of the per-channel mappings (the channels are disjoint
    node partitions, so the union is one-to-one), and whose `channel_record` is the full
    per-channel + fused + bridge record.  The monolithic terms (`matched_edges`, node/edge
    credit) are left at their zero defaults: they are not defined for a fused score and a
    zero cannot be mistaken for a measurement.  This branch is only entered when the flag
    is on; with it off `joint_mcs` runs its historical path, bit for bit.
    """
    from matching import channel_graphs as CG

    img_a = img_b = None
    if placement_images:
        img_a = placement_images[0] if len(placement_images) >= 1 else None
        img_b = placement_images[1] if len(placement_images) >= 2 else None
    #: THE JOINED VIEW IS THE ONE THE PARTITION READS.  DENSE_FIELD is a SURFACE member and
    #: the channel null profile is calibrated on the joined graph, so when the caller hands
    #: the dense wiring over (`dense_wiring = (joined_a, joined_b)`) the channels are cut from
    #: those graphs; a caller without a join is partitioned as handed over.
    ga = gb = None
    if dense_wiring is not None:
        ga, gb = dense_wiring[0], dense_wiring[1]
    if ga is None:
        ga = a
    if gb is None:
        gb = b
    rec = CG.score_channel_pair(ga, gb, sigs_a, sigs_b, images=(img_a, img_b))
    fused = float(rec["fused"]["score"])
    mapping: Dict[int, int] = {}
    for ch in CG.CHANNELS:
        c = rec["channels"].get(ch) or {}
        for u, v in (c.get("mapping") or {}).items():
            mapping[int(u)] = int(v)
    return JointMCS(fused, mapping, 0, 0, 0.0, 0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    fused, 0.0, 0.0, 0.0, 0, 0.0, None, None, None,
                    channel_record=rec)


def joint_mcs(a, b, sigs_a, sigs_b, addrs_a=None, addrs_b=None, address_k=None,
              placement_images=None, dense_wiring=None):
    """Symmetric score: retain the better of both directional heuristic solves.

    This does not certify optimality. Reversing graph arguments considers the
    same two candidates, so the scalar score is symmetric even if the bounded
    heuristic's seed or refinement behaves differently in the two directions.

    [B2] ``addrs_a``/``addrs_b`` are the per-graph vector addresses (a side
    structure beside the graph).  They seed the alignment only.
    """
    #: [M64 / STAGE 3] THE SEGREGATED-CHANNEL PATH.  Read at call time; default OFF, in
    #: which case this block does not exist for the computation and the two directional
    #: solves below are the whole of `joint_mcs`, bit for bit.
    if bool(getattr(P, "MATCH_SEGREGATED_CHANNELS", False)):
        return _segmented_channel_joint_mcs(a, b, sigs_a, sigs_b,
                                            placement_images=placement_images,
                                            dense_wiring=dense_wiring)
    forward = _directional_joint_mcs(a, b, sigs_a, sigs_b, addrs_a, addrs_b,
                                     address_k, placement_images, dense_wiring)
    reverse = _directional_joint_mcs(
        b, a, sigs_b, sigs_a, addrs_b, addrs_a, address_k,
        (placement_images[1], placement_images[0]) if placement_images else None,
        (dense_wiring[1], dense_wiring[0]) if dense_wiring else None)
    if forward.score >= reverse.score:
        # symmetric budget reporting: the other direction's exhaustion is
        # still information about this pair.
        if reverse.budget_exhausted and not forward.budget_exhausted:
            return replace(forward, budget_exhausted=True)
        return forward
    return JointMCS(reverse.score, {v:k for k,v in reverse.mapping.items()},
                    reverse.matched_edges, reverse.graded_edges,
                    reverse.graded_edge_similarity_sum, reverse.presence_only_edges,
                    forward.budget_exhausted or reverse.budget_exhausted,
                    reverse.presence_only_credit, reverse.node_credit,
                    reverse.edge_credit, reverse.node_term, reverse.edge_term,
                    reverse.denominator, reverse.score_shipped, reverse.score_wired,
                    reverse.score_wired_content,
                    reverse.placement_evidence, reverse.placement_judged,
                    reverse.placement_share_judged, reverse.dense_record,
                    #: the charge record must survive the symmetric pick, or a charged arm would
                    #: silently report no charge whenever the reverse direction won.
                    reverse.scorer_record, reverse.charge_record)
