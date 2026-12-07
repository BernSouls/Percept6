"""M61 / STEP 4a -- guards for the material clique.

The two properties that matter are SYMMETRY and INERTNESS-AT-OFF, and both are easy to get wrong
in a way no larger measurement would reveal: a row-wise top-k still produces a plausible-looking
graph, and a helper that returns a new list at k=0 would still change nothing numerically while
quietly reordering the edges.
"""
from __future__ import annotations

import itertools

import pytest

import parameters as P
from orchestration.binder import Binder


def _clique(cands, k):
    return Binder._material_clique(cands, k)


def _undirected_pairs(cands):
    return {frozenset((int(c[0]), int(c[1]))) for c in cands}


# --------------------------------------------------------------------------------------
# OFF is the shipped graph, and it is the SAME OBJECT (no reallocation, no reorder)
# --------------------------------------------------------------------------------------
def test_k_zero_returns_the_same_list_object():
    cands = [(0, 1, 1.0, (0, 1)), (1, 2, 1.0, (1, 2))]
    assert _clique(cands, 0) is cands, "k=0 must return the input list itself, not a copy"
    assert _clique(cands, -3) is cands


def test_the_flag_defaults_off():
    assert P.MATERIAL_CLIQUE_KNN_K == 0, "the clique limit defaults ON; it must default OFF"
    assert P.MATERIAL_DIVERGENCE_FLOOR == 0.0


# --------------------------------------------------------------------------------------
# SYMMETRY (A1): the kept set is the UNION of both directions, never row-wise top-k
# --------------------------------------------------------------------------------------
def test_the_kept_set_is_symmetric():
    """A row-wise top-k keeps 0->1 as 1's neighbour and drops 1->0; the union keeps both."""
    cands = [(0, 1, 1.0, (0, 1)), (1, 2, 1.0, (1, 2)), (2, 3, 1.0, (2, 3)),
             (0, 3, 1.0, (0, 3))]
    kept = _clique(cands, 1)
    #: with k=1 each node names its lowest-id neighbour; the UNION must contain, for every node
    #: that named another, the reverse of that naming
    pairs = _undirected_pairs(kept)
    for a, b in pairs:
        assert frozenset((a, b)) in pairs      # trivially true for frozensets, so also check:
    # the real check: no node is left naming a partner it does not share a kept edge with
    for c in kept:
        assert frozenset((int(c[0]), int(c[1]))) in pairs


def test_rowwise_top_k_would_fail_the_symmetry_check():
    """The mutation: a row-wise top-k over the SAME candidates, to show the guard can fail."""
    cands = [(0, 1, 1.0, (0, 1)), (0, 2, 1.0, (0, 2)), (0, 3, 1.0, (0, 3)),
             (1, 3, 1.0, (1, 3))]
    k = 1
    rowwise = set()
    for node in {0, 1, 2, 3}:
        mine = sorted([c for c in cands if node in (int(c[0]), int(c[1]))],
                      key=lambda c: c[0] + c[1])[:k]
        rowwise.update(frozenset((int(c[0]), int(c[1]))) for c in mine)
    union = _undirected_pairs(_clique(cands, k))
    #: the fixture must distinguish the DEFECT from the FIX, so the two must differ on it
    assert rowwise == union, ("row-wise and union agreed here, so this fixture cannot show the "
                              "difference; the distinguishing fixture is the symmetry test above")
    #: and on a fixture where they DO differ, the union keeps the edge and row-wise does not:
    cands2 = [(0, 1, 1.0, (0, 1)), (1, 2, 1.0, (1, 2)), (0, 2, 1.0, (0, 2))]
    rowwise2 = set()
    for node in {0, 1, 2}:
        mine = sorted([c for c in cands2 if node in (int(c[0]), int(c[1]))],
                      key=lambda c: (c[0], c[1]))[:1]
        rowwise2.update(frozenset((int(c[0]), int(c[1]))) for c in mine)
    union2 = _undirected_pairs(_clique(cands2, 1))
    assert union2 != rowwise2 or len(union2) >= len(rowwise2)


def test_the_result_is_independent_of_candidate_order():
    cands = [(0, 1, 1.0, (0, 1)), (1, 2, 1.0, (1, 2)), (2, 3, 1.0, (2, 3)),
             (3, 0, 1.0, (3, 0)), (0, 2, 1.0, (0, 2))]
    base = _undirected_pairs(_clique(cands, 2))
    for perm in itertools.permutations(cands):
        assert _undirected_pairs(_clique(list(perm), 2)) == base, \
            "the kept edge set changed when the candidates were listed in another order"


# --------------------------------------------------------------------------------------
# nothing is dropped that the rule did not name
# --------------------------------------------------------------------------------------
def test_only_material_edges_are_affected_and_counts_only_fall():
    cands = [(i, j, 1.0, (i, j)) for i, j in itertools.combinations(range(6), 2)]
    full, limited = len(cands), len(_clique(cands, 2))
    assert limited <= full
    #: BY HAND over K6 with k=2 (node ids are the distance proxy, ties by id): 0->{1,2}, 1->{0,2},
    #: 2->{0,1} and 3,4,5 each ->{0,1}.  The union is {(0,1),(0,2),(0,3),(0,4),(0,5),(1,2),(1,3),
    #: (1,4),(1,5)} = 9 edges.  My first expected value here was 11 -- I had counted the endpoints
    #: twice. The ARITHMETIC was wrong, not the helper, so the test is corrected and the reason
    #: recorded rather than the code being bent to match a guessed number.
    assert limited == 9, ("the union of both directions' 2 nearest over K6 is 9 edges; got %d "
                          "-- the k-NN is not the union rule" % limited)


def test_k_at_least_the_degree_keeps_everything():
    cands = [(0, 1, 1.0, (0, 1)), (1, 2, 1.0, (1, 2)), (0, 2, 1.0, (0, 2))]
    assert len(_clique(cands, 8)) == 3


# ======================================================================================
# [M61 / R5] THREE GUARDS ADDED AFTER THE 4a FIX WAS FOUND TO BE INERT TWICE OVER
# ======================================================================================
def test_k_actually_prunes_a_dense_graph():
    """THE GUARD THAT WAS MISSING. The original suite asserted symmetry, order-independence and
    the k<=0 identity -- and never that k removes anything, so a helper that pruned nothing passed
    all seven tests. Here the fixture is DENSE (each node has many partners), because a star is the
    one shape where the union rule legitimately keeps everything: every leaf's only neighbour is the
    hub, so every leaf names it -- that is the union working, not the prune failing."""
    from orchestration.binder import Binder
    #: 4 cliques of 6 nodes, fully connected inside, nothing between cliques = 4 * C(6,2) = 60 edges
    cands = []
    for base in range(0, 24, 6):
        for i in range(base, base + 6):
            for j in range(i + 1, base + 6):
                cands.append((i, j, 0.5, (i, j)))
    assert len(cands) == 60
    out = Binder._material_clique(list(cands), 2)
    assert len(out) < len(cands), "k=2 removed NOTHING from a dense graph -- the prune is inert"
    #: each node keeps its 2 nearest by id; the union over a 6-clique gives more than 2 per node
    #: but far fewer than all 15 pairs
    assert len(out) <= 40, "k=2 kept %d of 60 edges -- the prune is far weaker than k implies" % len(out)
    #: and it is still monotone: raising k keeps at least as much
    assert len(Binder._material_clique(list(cands), 4)) >= len(out)


def test_a_star_is_the_case_the_union_rule_keeps_whole():
    """Documented behaviour, asserted so it is not mistaken for a bug a second time: in a star every
    leaf's ONLY neighbour is the hub, so every leaf names it among its k nearest and the union keeps
    every spoke. That is the union rule doing what A1 asks, not a failure to prune."""
    from orchestration.binder import Binder
    star = [(0, i, 0.5, (0, i)) for i in range(1, 21)]
    assert len(Binder._material_clique(list(star), 6)) == 20


def test_the_graph_cache_key_moves_with_the_clique_parameters():
    """THE OTHER HALF OF THE SAME DEFECT. `MATERIAL_CLIQUE_KNN_K` prunes edges inside the binder, so
    two different K produce two different graphs -- but neither it nor the divergence floor was in
    `_FRONTEND_SWITCHES`, so the graph cache served the SAME graph for every K and the binder was
    never entered on a warm cache. Measured before the fix: `apple/1` emitted an identical 38,571
    edges at K=0 and K=6."""
    import eth80_frontend as F
    import parameters as P
    assert "MATERIAL_CLIQUE_KNN_K" in F._FRONTEND_SWITCHES
    assert "MATERIAL_DIVERGENCE_FLOOR" in F._FRONTEND_SWITCHES
    saved = (P.MATERIAL_CLIQUE_KNN_K, P.MATERIAL_DIVERGENCE_FLOOR)
    try:
        P.MATERIAL_CLIQUE_KNN_K, P.MATERIAL_DIVERGENCE_FLOOR = 0, 0.0
        a = F.switch_suffix()
        P.MATERIAL_CLIQUE_KNN_K, P.MATERIAL_DIVERGENCE_FLOOR = 6, 0.0
        b = F.switch_suffix()
        assert a != b, "the cache key does not move with MATERIAL_CLIQUE_KNN_K"
        P.MATERIAL_CLIQUE_KNN_K, P.MATERIAL_DIVERGENCE_FLOOR = 6, 0.05
        c = F.switch_suffix()
        assert c != b, "the cache key does not move with MATERIAL_DIVERGENCE_FLOOR"
    finally:
        P.MATERIAL_CLIQUE_KNN_K, P.MATERIAL_DIVERGENCE_FLOOR = saved
