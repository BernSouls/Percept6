"""M43 / 1f: every relation is credited ONCE when the shipped placement flags are on.

The joined view-graph carries its relations twice over: as graph edges (`a.edges`, which the
matcher's credit loop walks) and inside the placement payload (`side.incident`, which the shipped
scorer reads).  A relation that both loops count would be paid for twice out of a mass that charges
it once.

RED ON REVERT:

  * `test_a_joined_graph_carries_no_duplicate_relation` -- the join writes each relation once, and
    a relation of an undirected type is not written in both directions (which would credit one
    relation twice out of one unit of mass).
  * `test_the_wiring_credit_counts_a_relation_once` -- `dense_wiring_credit` credits a relation at
    most once even when the graph hands it the same relation twice, and the mass is the same set.
  * `test_the_placement_payload_does_not_readd_relations_the_graph_already_paid` -- the payload's
    incident relations are the ones the dense wiring credit dedups against: the number of credited
    relations never exceeds the number of DISTINCT relations on either side.
"""
from __future__ import annotations

import os
import sys
from collections import Counter

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402

IMG = os.path.join(ROOT, "data/ETH-80-master/1/1/apple1-035-045.png")
IMG_B = os.path.join(ROOT, "data/ETH-80-master/1/1/apple1-090-022.png")
AVAILABLE = os.path.exists(IMG) and os.path.exists(IMG_B)
needs_data = pytest.mark.skipif(not AVAILABLE, reason="ETH-80 mirror not present")


@pytest.fixture(autouse=True)
def _restore_parameters():
    saved = {k: v for k, v in vars(P).items() if k.startswith(("MATCH_", "PLACEMENT_"))}
    try:
        yield
    finally:
        for k in [k for k in vars(P) if k.startswith(("MATCH_", "PLACEMENT_")) and k not in saved]:
            delattr(P, k)
        for k, v in saved.items():
            setattr(P, k, v)


@pytest.fixture()
def joined():
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    P.PLACEMENT_DOOR_DENSE_WIRING = True
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    img_a, ga, _ = FE.cell(IMG, "core")
    img_b, gb, _ = FE.cell(IMG_B, "core")
    return ga, gb


@needs_data
def test_a_joined_graph_carries_no_duplicate_relation(joined):
    ga, gb = joined
    from core.types import UNDIRECTED_EDGE_TYPES
    for g in (ga, gb):
        counts = Counter((int(x), int(y), getattr(t, "name", str(t))) for x, y, t in g.subgraph.edges)
        dupes = {k: n for k, n in counts.items() if n > 1}
        assert not dupes, dupes
        # an undirected relation written in both directions would be credited twice
        for (x, y, name), n in counts.items():
            et = next(t for a, b, t in g.subgraph.edges
                      if int(a) == x and int(b) == y and getattr(t, "name", str(t)) == name)
            if et in UNDIRECTED_EDGE_TYPES and x != y:
                assert (y, x, name) not in counts, (x, y, name)


@needs_data
def test_the_wiring_credit_counts_a_relation_once(joined):
    from matching import placement_join as PJ
    ga, gb = joined
    a, b = ga.subgraph, gb.subgraph
    mapping = {int(n): int(n) for n in a.nodes if int(n) in set(b.nodes)}
    base, rec = PJ.dense_wiring_credit(a, b, mapping)
    # hand the SAME graph over with every wiring relation duplicated: the credit and the mass must
    # not move, because the credit loop visits a relation once
    import copy
    from types import SimpleNamespace
    dup = copy.copy(a)
    dup.edges = list(a.edges) + [(x, y, t) for x, y, t in a.edges
                                          if str(getattr(t, "name", t)) in PJ.DENSE_RELATION_TYPES]
    dup_a = SimpleNamespace(edges=dup.edges, edge_params=a.edge_params,
                            dense_vectors=getattr(a, "dense_vectors", {}),
                            nodes=dup.nodes, sigs=ga.sigs)
    again, rec2 = PJ.dense_wiring_credit(dup_a, b, mapping)
    assert len(again) == len(base), (len(again), len(base))
    assert abs(sum(again) - sum(base)) < 1e-12
    assert rec2["mass"] == rec["mass"], "the mass counts the distinct relations, not the rows"


@needs_data
def test_the_placement_payload_does_not_readd_relations_the_graph_already_paid(joined):
    """The credit the wiring adds is bounded by the DISTINCT relations of each side."""
    from matching import placement_join as PJ
    ga, gb = joined
    a, b = ga.subgraph, gb.subgraph
    mapping = {int(n): int(n) for n in a.nodes if int(n) in set(b.nodes)}
    credits, rec = PJ.dense_wiring_credit(a, b, mapping)
    ra = {(int(x), int(y), getattr(t, "name", str(t))) for x, y, t in PJ.dense_relations(a)}
    rb = {(int(x), int(y), getattr(t, "name", str(t))) for x, y, t in PJ.dense_relations(b)}
    assert rec["n_credited"] <= len(ra), (rec["n_credited"], len(ra))
    assert len(credits) <= len(ra)
    #: [M39B / item 1] ONE RELATION, ONE CHARGE -- ACROSS THE TWO TERMS.  The place->place payload
    #: is IN the graph the matcher scores, so charging it here as well cost it twice (measured:
    #: 4,861 + 4,747 relations in both the edge term and this one).  The mass is the relations that
    #: involve a DENSE node; the place->place ones are counted (`n_place_relations`) and dropped.
    dense_a = {(x, y, t) for x, y, t in ra
               if int(x) >= PJ.DENSE_ID_BASE or int(y) >= PJ.DENSE_ID_BASE}
    dense_b = {(x, y, t) for x, y, t in rb
               if int(x) >= PJ.DENSE_ID_BASE or int(y) >= PJ.DENSE_ID_BASE}
    #: [M44 / 2] the population is `mass_all` (every dense relation on both sides); the CHARGE is
    #: the subset whose both endpoints the correspondence could pair (`mass_paired`).
    assert rec["mass_all"] == len(dense_a) + len(dense_b), (rec["mass_all"], len(dense_a), len(dense_b))
    assert int(rec["mass"]) == int(rec["mass_paired"]) <= int(rec["mass_all"])
    #: the counter counts the SOURCE side's relations (the loop walks A; B is only the index)
    assert int(rec.get("n_place_relations", 0)) == len(ra) - len(dense_a), (
        rec.get("n_place_relations"), len(ra), len(dense_a))
    # one credit per distinct source relation, and the record counts them
    assert len(credits) == rec["n_credited"]
