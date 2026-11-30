"""M37 / Part 3: the relational term's cost, with the answer held fixed.

RED ON REVERT:

  * `test_the_precomputed_relations_change_no_answer` -- `_relational_agreement` called with the
    per-node relation tables and the per-type indexes the aligner now passes returns the value it
    returns without them, pair for pair.  The precomputation is a re-indexing, never a different
    reading (it does not even exist before this mission: the call raises TypeError).
  * `test_each_relation_is_tested_for_direction_once` -- with the tables supplied, `_undirected_of`
    is not called at all inside the evaluation (the flag rides in the table); the reverted code
    asks twice per relation.
  * `test_the_index_is_the_sets` -- `(lo, hi) in by_type[et]` is exactly `(lo, hi, et) in the_set`
    for every edge of a real pair, both directions, both directedness.
  * `test_an_isolated_side_ends_the_evaluation` -- a pair with one isolated side returns 0.0 without
    walking the other side (the answer is min(agree_u, agree_v); 0.0 is 0.0).
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402

IMG_A = os.path.join(ROOT, "data/ETH-80-master/1/1/apple1-090-022.png")
IMG_B = os.path.join(ROOT, "data/ETH-80-master/1/1/apple1-090-000.png")
needs_data = pytest.mark.skipif(not (os.path.exists(IMG_A) and os.path.exists(IMG_B)),
                                reason="ETH-80 mirror not present")


@pytest.fixture(scope="module")
def pair():
    """Two real cells and their alignment inputs, built once."""
    from matching import placement_frontend as FE
    from matching import alignment as A
    P.PLACEMENT_DENSE_FIELD = P.PLACEMENT_DENSE_JOIN = P.PLACEMENT_DOOR_DENSE_WIRING = False
    FE.apply_recipe()
    _ia, ga, _sa = FE.cell(IMG_A, "core")
    _ib, gb, _sb = FE.cell(IMG_B, "core")
    edges_a = [(int(u), int(v), t) for (u, v, t) in ga.subgraph.edges]
    edges_b = [(int(u), int(v), t) for (u, v, t) in gb.subgraph.edges]
    anchors_a = dict(getattr(ga.subgraph, "anchor_of_node", {}) or {})
    anchors_b = dict(getattr(gb.subgraph, "anchor_of_node", {}) or {})
    inc_a = A.build_incidence(edges_a, anchors=anchors_a, junctions=())
    inc_b = A.build_incidence(edges_b, anchors=anchors_b, junctions=())
    a_dir, a_und = A._edge_indexes(edges_a)
    b_dir, b_und = A._edge_indexes(edges_b)
    nodes_a = sorted(int(n) for n in ga.subgraph.nodes)
    nodes_b = sorted(int(n) for n in gb.subgraph.nodes)

    def _pre(inc, nodes):
        out = {}
        for n in nodes:
            e = inc.get(n)
            if e:
                out[int(n)] = tuple((w, et, o, A._undirected_of(et), A._compatible_classes(et))
                                    for (w, et, o) in e)
        return out

    def _by_type(edges):
        acc = {}
        for (s, d, et) in edges:
            acc.setdefault(et, set()).add((s, d))
        return {k: frozenset(v) for k, v in acc.items()}

    return {"inc_a": inc_a, "inc_b": inc_b, "a_dir": a_dir, "a_und": a_und,
            "b_dir": b_dir, "b_und": b_und, "nodes_a": nodes_a, "nodes_b": nodes_b,
            "pre_a": _pre(inc_a, nodes_a), "pre_b": _pre(inc_b, nodes_b),
            "idx": (_by_type(a_dir), _by_type(a_und), _by_type(b_dir), _by_type(b_und)),
            "edges_a": edges_a, "edges_b": edges_b}


@needs_data
def test_the_index_is_the_sets(pair):
    by = dict(zip(("a_dir", "a_und", "b_dir", "b_und"), pair["idx"]))
    for name, edges in (("a", pair["edges_a"]), ("b", pair["edges_b"])):
        for (s, d, et) in edges:
            for tag in ("dir", "und"):
                key = ("%s_%s" % (name, tag))
                assert ((s, d) in by[key].get(et, frozenset())) == ((s, d, et) in pair[key])


@needs_data
def test_the_precomputed_relations_change_no_answer(pair):
    from matching import alignment as A
    # a deterministic sample of pairs that actually carry relations on both sides
    deg_a = {u: len(v) for u, v in pair["pre_a"].items()}
    deg_b = {v: len(w) for v, w in pair["pre_b"].items()}
    us = [u for u in sorted(deg_a) if deg_a[u] > 1][:40]
    vs = [v for v in sorted(deg_b) if deg_b[v] > 1][:40]
    assert us and vs
    mapping = {u: vs[i % len(vs)] for i, u in enumerate(us)}
    rev = {v: u for u, v in mapping.items()}
    checked = 0
    for u in us:
        for v in vs:
            plain = A._relational_agreement(
                u, v, mapping, pair["inc_a"], pair["inc_b"], pair["b_dir"], pair["b_und"],
                pair["a_dir"], pair["a_und"], rev, None, checkable=True)
            fast = A._relational_agreement(
                u, v, mapping, pair["inc_a"], pair["inc_b"], pair["b_dir"], pair["b_und"],
                pair["a_dir"], pair["a_und"], rev, None, checkable=True,
                pre_a=pair["pre_a"], pre_b=pair["pre_b"], idx=pair["idx"])
            assert fast == plain, (u, v, fast, plain)
            checked += 1
    assert checked >= 100


@needs_data
def test_each_relation_is_tested_for_direction_once(pair, monkeypatch):
    from matching import alignment as A
    calls = {"n": 0}
    orig = A._undirected_of

    def counting(et):
        calls["n"] += 1
        return orig(et)

    monkeypatch.setattr(A, "_undirected_of", counting)
    us = [u for u in sorted(pair["pre_a"])][:10]
    vs = [v for v in sorted(pair["pre_b"])][:10]
    mapping = {u: vs[i % len(vs)] for i, u in enumerate(us)}
    rev = {v: u for u, v in mapping.items()}
    for u in us:
        for v in vs:
            A._relational_agreement(
                u, v, mapping, pair["inc_a"], pair["inc_b"], pair["b_dir"], pair["b_und"],
                pair["a_dir"], pair["a_und"], rev, None, checkable=True,
                pre_a=pair["pre_a"], pre_b=pair["pre_b"], idx=pair["idx"])
    assert calls["n"] == 0


@needs_data
def test_an_isolated_side_ends_the_evaluation(pair):
    from matching import alignment as A
    connected = {u for u in pair["pre_a"]}
    isolated = [n for n in pair["nodes_a"] if n not in connected]
    if not isolated:
        pytest.skip("no isolated node on this cell")
    u = isolated[0]
    v = sorted(pair["pre_b"])[0]
    # the v side is NOT read: a mapping whose lookup would raise on any neighbour image
    class _Boom(dict):
        def get(self, k, d=None):
            raise AssertionError("the v side was walked for a pair that cannot score")

    assert A._relational_agreement(
        u, v, {}, pair["inc_a"], pair["inc_b"], pair["b_dir"], pair["b_und"],
        pair["a_dir"], pair["a_und"], _Boom(), None, checkable=True) == 0.0
