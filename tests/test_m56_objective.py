"""M56 PART 1 -- the rebuilt matcher objective: the four properties the mission names as DONE.

  (1) pad a stored graph with N unmatched random edges: the score falls by a bounded amount that
      does not grow with N                                   `test_1_*`
  (2) a mapping at chance earns 0 credit                     `test_2_*`
  (3) the same pair scores identically regardless of edge-list order and of which side is called
      the query                                             `test_3_*`
  (4) per-place scores sum on place masses                   `test_4_*`

Plus the arm contract: the retired pooled formula is still reproducible under its own name, while
the M54 default remains in place until the preregistered M56 comparison establishes a strict win.
The rebuilt objective is exercised explicitly, independent of that default decision.
"""
from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

IMG_Q = os.path.join("data", "ETH-80-master", "1", "1", "apple1-035-045.png")
IMG_R = os.path.join("data", "ETH-80-master", "1", "1", "apple1-022-000.png")
AVAILABLE = os.path.exists(os.path.join(ROOT, IMG_Q)) and os.path.exists(os.path.join(ROOT, IMG_R))
needs_data = pytest.mark.skipif(not AVAILABLE, reason="ETH-80 mirror not present")


@pytest.fixture(scope="module")
def pair():
    """The pinned apple pair: places-only views, joined graphs, signatures, images."""
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    qi, qg, _ = FE.cell(IMG_Q, "core")
    ri, rg, _ = FE.cell(IMG_R, "core")
    qa = PJ.places_only(qg.subgraph)
    ra = PJ.places_only(rg.subgraph)
    return {"qi": qi, "qg": qg, "ri": ri, "rg": rg, "qa": qa, "ra": ra,
            "qj": getattr(qa, "pre_join", None) or qg.subgraph,
            "rj": getattr(ra, "pre_join", None) or rg.subgraph}


def _objective(a, b, sigs_a, sigs_b, mapping, **kw):
    from matching import objective as OBJ
    return OBJ.chance_corrected_objective(a, b, sigs_a, sigs_b, mapping, **kw)


# ---------------------------------------------------------------------------------------------
# (1) PADDING WITH UNMATCHED EDGES
# ---------------------------------------------------------------------------------------------
def _pad(graph: Any, n: int, seed: int, et: Any, params_of: Dict[Any, Any],
         avoid: Any = frozenset(), mapping: Dict[int, int] | None = None) -> Any:
    """A copy of `graph` with `n` extra edges of type `et` between random node pairs.

    Each padded edge carries the parameters of a random EXISTING edge of the same type, so the
    padded edges are drawn from the type's own parameter distribution and the type's chance level
    does not move because of them.  The pairs are drawn from a seeded generator, so the test is
    deterministic.  With `mapping`, a pair whose image exists on the other side is skipped, so
    every padded edge is UNMATCHED by construction.
    """
    from core.graph_types import Subgraph
    rng = np.random.default_rng(seed)
    nodes = np.asarray(sorted(int(n) for n in graph.nodes), dtype=np.int64)
    edges = set(graph.edges)
    params = dict(graph.edge_params)
    keys = sorted(params_of)
    added = 0
    tries = 0
    while added < n and tries < 40 * n + 1000:
        tries += 1
        x, y = (int(v) for v in rng.choice(nodes, size=2, replace=False))
        key = (x, y, et)
        if key in edges or (y, x, et) in edges:
            continue
        if mapping is not None:
            u, v = mapping.get(x), mapping.get(y)
            if u is not None and v is not None and ((u, v, et) in avoid or (v, u, et) in avoid):
                continue
        edges.add(key)
        params[key] = params_of[keys[int(rng.integers(0, len(keys)))]]
        added += 1
    out = Subgraph(nodes=frozenset(graph.nodes), edges=frozenset(edges), edge_params=params,
                   weights=dict(getattr(graph, "weights", {}) or {}))
    for name in ("anchor_of_node", "t_junctions", "addrs"):
        if hasattr(graph, name):
            try:
                object.__setattr__(out, name, getattr(graph, name))
            except Exception:                                   # pragma: no cover
                pass
    assert added == n
    return out


def _padding_setup(pair):
    """(dense side, sparse side): the side with FEWER chargeable relations is the one padded, so
    the capacity ``min(mass_a, mass_b)`` really moves and the property is not vacuous."""
    from matching import objective as OBJ
    a, b = pair["qa"], pair["ra"]
    ch = OBJ.edge_chance_levels(a, b)
    charge = OBJ.chargeable_types(ch)
    ma = sum(1 for e in a.edges if OBJ._edge_type_key(e[2]) in charge)
    mb = sum(1 for e in b.edges if OBJ._edge_type_key(e[2]) in charge)
    if ma >= mb:
        return a, b, pair["qg"].sigs, pair["rg"].sigs, pair["qj"], pair["rj"], ma, mb
    return b, a, pair["rg"].sigs, pair["qg"].sigs, pair["rj"], pair["qj"], mb, ma


def _padded_type(a: Any, b: Any) -> Tuple[Any, Dict[Any, Any]]:
    """The chargeable edge type with the most edges on the padded side, and its parameters."""
    from collections import Counter
    from matching import objective as OBJ
    charge = OBJ.chargeable_types(OBJ.edge_chance_levels(a, b))
    cnt = Counter(OBJ._edge_type_key(e[2]) for e in b.edges if OBJ._edge_type_key(e[2]) in charge)
    et_key = cnt.most_common(1)[0][0]
    et = next(e[2] for e in b.edges if OBJ._edge_type_key(e[2]) == et_key)
    params_of = {k: v for k, v in b.edge_params.items() if OBJ._edge_type_key(k[2]) == et_key}
    assert params_of
    return et, params_of


@needs_data
def test_1_padding_unmatched_edges_falls_by_a_bounded_amount(pair) -> None:
    from matching import objective as OBJ
    from matching.joint_mcs import joint_mcs
    a, b, sa, sb, ja, jb, ma, mb = _padding_setup(pair)
    assert mb < ma, "the padded side must be the sparser one for the property to bite"
    # one fixed correspondence for every measurement: the property is a property of the OBJECTIVE,
    # so the mapping is held still and only the stored graph changes.
    c = joint_mcs(a, b, sa, sb, placement_images=None, dense_wiring=(ja, jb))
    mapping = dict(c.mapping)
    s0, r0 = _objective(a, b, sa, sb, mapping, joined=(ja, jb))
    assert s0 > 0.0 and r0["edge"]["capacity"] == mb
    et, params_of = _padded_type(a, b)
    a_edges = set(a.edges)
    scores = {}
    records = {}
    for n in (10, 100, 1000, 20000):
        bp = _pad(b, n, seed=1234 + n, et=et, params_of=params_of, avoid=a_edges, mapping=mapping)
        padded = set(bp.edges) - set(b.edges)
        assert len(padded) == n
        # every padded edge is UNMATCHED: no image of it exists on the other side
        for x, y, _t in padded:
            u, v = mapping.get(x), mapping.get(y)
            if u is not None and v is not None:
                assert (u, v, et) not in a_edges and (v, u, et) not in a_edges
        s, r = _objective(a, bp, sa, sb, mapping, joined=(ja, jb))
        scores[n] = s
        records[n] = r
        assert r["edge"]["mass_b"] == r0["edge"]["mass_b"] + n
    # Padding changes only the edge term. Its credit is normalized by the LARGER side's chargeable
    # mass and bounded to [0, 1]; the other three measured terms stay fixed. Therefore, regardless
    # of N, the total score can lose at most the initial edge term's 1/4 share (or its share if a
    # term is unmeasured), rather than acquiring a raw-edge-count penalty in the denominator.
    terms0 = r0["terms"]
    n_terms = len(r0["measured_terms"])
    assert "edge" in r0["measured_terms"] and n_terms > 0
    non_edge = [k for k in r0["measured_terms"] if k != "edge"]
    floor = math.fsum(float(terms0[k]) for k in non_edge) / n_terms
    max_edge_share = float(terms0["edge"]) / n_terms
    for n, s in scores.items():
        r = records[n]
        assert r["measured_terms"] == r0["measured_terms"]
        for key in non_edge:
            assert r["terms"][key] == terms0[key]
        assert 0.0 <= float(r["terms"]["edge"]) <= 1.0
        assert s >= floor - 1e-12, (n, s, floor)
        assert s >= s0 - max_edge_share - 1e-12, (n, s0, s, max_edge_share)
        expected = math.fsum(float(r["terms"][k]) for k in r["measured_terms"]) / n_terms
        assert abs(s - expected) < 1e-15
    assert scores[20000] > 0.0


@needs_data
def test_1_the_retired_arm_fails_the_padding_property(pair) -> None:
    """RED on the old code: under the retired pooled formula the fall GROWS with N."""
    import parameters as P
    from matching.joint_mcs import joint_mcs
    a, b, sa, sb, ja, jb, ma, mb = _padding_setup(pair)
    old = P.MATCH_OBJECTIVE
    P.MATCH_OBJECTIVE = "pooled_dice"
    try:
        c = joint_mcs(a, b, sa, sb, placement_images=None, dense_wiring=None)
        s0 = float(c.score_shipped)
        mapping = dict(c.mapping)
        et, params_of = _padded_type(a, b)
        falls = {}
        for n in (1000, 20000):
            bp = _pad(b, n, seed=99 + n, et=et, params_of=params_of, avoid=set(a.edges),
                      mapping=mapping)
            c2 = joint_mcs(a, bp, sa, sb, placement_images=None, dense_wiring=None)
            falls[n] = s0 - float(c2.score_shipped)
        # the pooled denominator is linear in N, so 20x the padding costs far more than 20x less
        assert falls[20000] > 3.0 * falls[1000] > 0.0, falls
    finally:
        P.MATCH_OBJECTIVE = old


# ---------------------------------------------------------------------------------------------
# (2) A MAPPING AT CHANCE EARNS ZERO
# ---------------------------------------------------------------------------------------------
def _blob_pool(sigs: Any, k: int) -> List[Any]:
    """``k`` distinct real Blob signatures of one image.

    A signature entry is ``node id -> (class, TypedSignature)``: the class lives in the VALUE,
    the key is only a node id.
    """
    seen: Dict[bytes, Any] = {}
    for _node, entry in sigs.items():
        if not isinstance(entry, tuple) or entry[0] != "Blob":
            continue
        sig = entry[1]
        key = sig.serialize()
        if key not in seen:
            seen[key] = sig
        if len(seen) >= k:
            break
    out = list(seen.values())
    assert len(out) == k, "the image must carry at least k distinct Blob readings"
    return out


@needs_data
def test_2_a_mapping_at_chance_earns_zero(pair) -> None:
    """Every node of A carries one real signature and every node of B another of the same class:
    the similarity of ANY pair is the class's chance level, so every mapped pair earns exactly 0
    and is dropped from the mapping."""
    from core.graph_types import Subgraph
    from memory.cores import _sig_similarity
    from matching import objective as OBJ

    s1 = _blob_pool(pair["qg"].sigs, 4)[0]
    s2 = next(s for s in _blob_pool(pair["rg"].sigs, 4) if s.serialize() != s1.serialize())
    sim = float(_sig_similarity(s1, s2))
    assert 0.0 < sim < 1.0, "the two readings must be comparable and differ"

    # 3 x 3 pairs: the kernel answers every cell one at a time, so every cell is the same number
    n = 3
    a = Subgraph(nodes=frozenset(range(n)), edges=frozenset())
    b = Subgraph(nodes=frozenset(range(n)), edges=frozenset())
    sa = {i: ("Blob", s1) for i in range(n)}
    sb = {i: ("Blob", s2) for i in range(n)}
    mapping = {i: i for i in range(n)}
    score, rec = _objective(a, b, sa, sb, mapping, node_chance={"Blob": sim},
                            edge_chance={})
    assert rec["node"]["credit"] == 0.0
    assert rec["node"]["n_mapped"] == 0
    assert rec["node"]["n_dropped_at_chance"] == n
    assert score == 0.0
    # the credit of one pair is the excess over chance, and it is exactly zero at chance
    ch = rec["node"]["chance"]["Blob"]
    assert abs(ch - sim) < 1e-15
    assert OBJ.corrected_credit(ch, ch) == 0.0
    assert OBJ.corrected_credit(1.0, ch) == 1.0
    assert OBJ.corrected_credit(0.5 * ch, ch) == 0.0


@needs_data
def test_2_an_edge_mapping_at_chance_earns_zero(pair) -> None:
    """The same for relations: every edge of A has one reading and every edge of B another, so
    every preserved relation sits at the type's chance level and earns 0.

    The NODES are heterogeneous on purpose: each node carries one of several real readings and
    the diagonal pair shares it, so the node pairs are above chance and the mapping survives --
    otherwise there would be no preserved relation left to measure."""
    from core.graph_types import Subgraph
    from matching import objective as OBJ
    from matching.joint_mcs import edge_pair_credit

    qa, ra = pair["qa"], pair["ra"]
    # two real readings of one edge type that carries parameters on both sides and compares to
    # a graded value strictly between 0 and 1
    et = None
    pa = pb = None
    raw = 0.0
    for x, y, t in OBJ.canonical_edges(qa):
        p = qa.edge_params.get((x, y, t))
        if p is None:
            continue
        for u, v, t2 in OBJ.canonical_edges(ra):
            if t2 != t:
                continue
            q = ra.edge_params.get((u, v, t2))
            if q is None or q.quantized == p.quantized:
                continue
            r = edge_pair_credit(qa, ra, x, y, u, v, t)
            if r is None or not (0.0 < float(r) < 1.0):
                continue
            et, pa, pb, raw = t, p, q, float(r)
            break
        if et is not None:
            break
    assert et is not None
    n = 8
    ea = frozenset((i, i + 1, et) for i in range(n - 1))
    eb = frozenset((i, i + 1, et) for i in range(n - 1))
    a = Subgraph(nodes=frozenset(range(n)), edges=ea,
                 edge_params={(x, y, t): pa for x, y, t in ea})
    b = Subgraph(nodes=frozenset(range(n)), edges=eb,
                 edge_params={(x, y, t): pb for x, y, t in eb})
    pool = _blob_pool(pair["qg"].sigs, 4)
    sa = {i: ("Blob", pool[i % len(pool)]) for i in range(n)}
    sb = dict(sa)
    score, rec = _objective(a, b, sa, sb, {i: i for i in range(n)})
    assert rec["node"]["chance"]["Blob"] < 1.0
    assert rec["node"]["n_mapped"] == n
    assert rec["edge"]["n_preserved"] == n - 1
    assert rec["edge"]["credit"] == 0.0
    assert rec["edge"]["raw_credit"] > 0.0
    # every preserved pair carries the same reading, so the type's chance level IS that reading
    assert abs(float(rec["edge"]["raw_credit"]) / (n - 1) - raw) < 1e-12
    assert rec["terms"]["edge"] == 0.0
    assert score > 0.0  # zero edge credit lowers the arithmetic mean; it does not collapse it


# ---------------------------------------------------------------------------------------------
# (3) ORDER AND SIDE INDEPENDENCE
# ---------------------------------------------------------------------------------------------
class _Ordered:
    """A graph whose node and edge lists arrive in a chosen order (the objective may not care)."""

    def __init__(self, g: Any, reverse: bool) -> None:
        from matching.joint_mcs import edge_key
        self.nodes = sorted((int(n) for n in g.nodes), reverse=reverse)
        self.edges = sorted(g.edges, key=edge_key, reverse=reverse)
        self.edge_params = dict(g.edge_params)
        for name in ("weights", "anchor_of_node", "t_junctions", "addrs"):
            setattr(self, name, getattr(g, name, None))
        self.pre_join = None


@needs_data
def test_3_score_is_edge_order_and_side_independent(pair) -> None:
    import parameters as P
    from matching.joint_mcs import joint_mcs
    old_objective = P.MATCH_OBJECTIVE
    P.MATCH_OBJECTIVE = "chance_corrected"
    try:
        qa, ra = pair["qa"], pair["ra"]
        sq, sr = pair["qg"].sigs, pair["rg"].sigs
        wiring = (pair["qj"], pair["rj"])
        base = joint_mcs(qa, ra, sq, sr, placement_images=None, dense_wiring=wiring)
        swapped = joint_mcs(ra, qa, sr, sq, placement_images=None,
                            dense_wiring=(wiring[1], wiring[0]))
        assert float(base.score_shipped) == float(swapped.score_shipped)
        rev = joint_mcs(_Ordered(qa, True), _Ordered(ra, False), sq, sr,
                        placement_images=None, dense_wiring=wiring)
        assert float(rev.score_shipped) == float(base.score_shipped)
        rev2 = joint_mcs(_Ordered(ra, True), _Ordered(qa, True), sr, sq,
                         placement_images=None, dense_wiring=(wiring[1], wiring[0]))
        assert float(rev2.score_shipped) == float(base.score_shipped)
        # the terms themselves are identical, not just the combined number
        tb = dict(base.scorer_record["terms"])
        ts = dict(swapped.scorer_record["terms"])
        assert tb["node_query"] == ts["node_stored"] and tb["node_stored"] == ts["node_query"]
        assert tb["edge"] == ts["edge"] and tb["place"] == ts["place"]
    finally:
        P.MATCH_OBJECTIVE = old_objective


# ---------------------------------------------------------------------------------------------
# (4) PER-PLACE SCORES SUM ON PLACE MASSES
# ---------------------------------------------------------------------------------------------
@needs_data
def test_4_place_scores_sum_on_place_masses(pair) -> None:
    import parameters as P
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    old_objective = P.MATCH_OBJECTIVE
    P.MATCH_OBJECTIVE = "chance_corrected"
    try:
        qa, ra = pair["qa"], pair["ra"]
        c = joint_mcs(qa, ra, pair["qg"].sigs, pair["rg"].sigs, placement_images=None,
                      dense_wiring=(pair["qj"], pair["rj"]))
        term, rec = PJ.place_frame_scores(dict(c.mapping), pair["qj"], pair["rj"])
        assert term is not None and rec["places"]
        num = math.fsum(float(m) * float(s) for _p, _p2, m, _cr, s in rec["places"])
        den = float(sum(int(m) for _p, _p2, m, _cr, _s in rec["places"]))
        assert den == float(rec["mass"]) and den > 0.0
        assert abs(term - num / den) < 1e-15
        for _p, _p2, m, cr, s in rec["places"]:
            assert m > 0
            assert abs(float(s) - float(cr) / float(m)) < 1e-15
            assert 0.0 <= float(s) <= 1.0 + 1e-12  # one-to-one pairing over max(side masses)
        assert abs(term - float(rec["credit"]) / float(rec["mass"])) < 1e-15
        assert abs(float(c.scorer_record["terms"]["place"]) - term) < 1e-15
    finally:
        P.MATCH_OBJECTIVE = old_objective


# ---------------------------------------------------------------------------------------------
# THE ARM CONTRACT
# ---------------------------------------------------------------------------------------------
@needs_data
def test_retired_arm_reproduces_the_m54_pin() -> None:
    """The retired pooled arm reproduces the current, post-M54 baseline pin.

    The older M39/M52 pin (0.3318384190899538) is stale: `Topology/M54_STATUS.md` records that
    the `interior_field_for` repair moved this OFF baseline to 0.327736, then FIX-2 moved it to
    0.324149.  The exact current-tip value below was reproduced from the pristine `dec7943`
    baseline before re-pinning; this test exercises it through `pair_score` with dense flags off
    and the old edge weight.
    """
    import parameters as P
    from matching import placement_frontend as FE
    names = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING",
             "MATCH_OBJECTIVE")
    old = {n: getattr(P, n, None) for n in names}
    try:
        for n in names[:3]:
            setattr(P, n, False)
        P.MATCH_OBJECTIVE = "pooled_dice"
        FE.clear_cells()
        got = FE.pair_score(IMG_Q, IMG_R, weight=0.5)
        assert got == 0.3241486437395313
    finally:
        for n, v in old.items():
            if v is None:
                try:
                    delattr(P, n)
                except AttributeError:
                    pass
            else:
                setattr(P, n, v)
        FE.clear_cells()


def test_default_remains_pooled_until_comparison_proves_a_strict_win() -> None:
    """Keep the M54 pin as default until the preregistered M56 comparison is complete."""
    import parameters as P
    assert P.MATCH_OBJECTIVE == "pooled_dice"
