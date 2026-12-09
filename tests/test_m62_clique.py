"""M62 / M2a -- the material clique must rank neighbours by EUCLIDEAN DISTANCE, not node id.

F2: R5's "fix" still sorted by `sorted(others)[:k]` (integer node id), so it kept long-range
edges to low-id nodes and dropped nearest neighbours. These tests pin the distance/salience
ranking and would FAIL under the node-id ranking.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orchestration.binder import Binder


def _cliq(cands, k, pos=None):
    return Binder._material_clique(list(cands), k, node_positions=pos)


def test_two_cluster_drops_cross_cluster_edges():
    """Two spatial clusters; with positions + k=1 the prune keeps ONLY within-cluster edges.
    Under the old node-id ranking, node 3 would keep node 1 (lowest id) and KEEP the cross-cluster
    edge (1,3) -- this test fails on that ranking."""
    #: cluster A: 1@(0,0), 2@(1,0); cluster B: 3@(100,0), 4@(101,0). all-pairs.
    cands = [(1, 2, 0.5), (1, 3, 0.5), (1, 4, 0.5),
             (2, 3, 0.5), (2, 4, 0.5), (3, 4, 0.5)]
    pos = {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (100.0, 0.0), 4: (101.0, 0.0)}
    kept = _cliq(cands, 1, pos)
    kept_pairs = {(min(a, b), max(a, b)) for a, b, *_ in kept}
    assert (1, 2) in kept_pairs, "within-cluster A edge dropped"
    assert (3, 4) in kept_pairs, "within-cluster B edge dropped"
    for cross in ((1, 3), (1, 4), (2, 3), (2, 4)):
        assert cross not in kept_pairs, "cross-cluster edge %r survived the distance prune" % (cross,)


def test_k0_is_identity():
    cands = [(1, 2, 0.5), (2, 3, 0.5), (3, 1, 0.5)]
    out = Binder._material_clique(cands, 0)
    assert out is cands, "k=0 must return the input list object itself"


def test_invariant_under_node_id_permutation():
    """Relabeling the nodes and shuffling the edge order must keep the same spatial clusters."""
    #: cluster A: {10,20} near; cluster B: {30,40} far
    cands = [(10, 20, 0.5), (10, 30, 0.5), (10, 40, 0.5),
             (20, 30, 0.5), (20, 40, 0.5), (30, 40, 0.5)]
    pos = {10: (0.0, 0.0), 20: (1.0, 0.0), 30: (100.0, 0.0), 40: (101.0, 0.0)}
    kept = _cliq(cands, 1, pos)
    kp = {(min(a, b), max(a, b)) for a, b, *_ in kept}
    assert kp == {(10, 20), (30, 40)}


def test_k_prunes_dense_graph():
    """k must remove edges from a dense graph (the prune is not inert)."""
    cands = []
    for i in range(6):
        for j in range(i + 1, 6):
            cands.append((i, j, 0.5))
    assert len(cands) == 15
    out = _cliq(cands, 2)  # no positions -> salience fallback (all equal) -> node-id tiebreak
    assert len(out) < 15, "k=2 removed NOTHING from a dense graph"
    assert len(out) <= 12, "k=2 kept %d of 15 -- weaker than k implies" % len(out)


def test_salience_fallback_when_no_positions():
    """Without positions, the prune falls back to salience (descending), then node id."""
    #: node 1 connected to 2 (sal 0.1) and 3 (sal 0.9); k=1 keeps the high-salience 3.
    cands = [(1, 2, 0.1), (1, 3, 0.9), (2, 3, 0.5)]
    kept = _cliq(cands, 1, None)
    kp = {(min(a, b), max(a, b)) for a, b, *_ in kept}
    assert (1, 3) in kp, "salience fallback did not keep the high-salience edge"
