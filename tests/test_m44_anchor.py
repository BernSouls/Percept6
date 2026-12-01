"""M44 / 1-2 -- the anchored dense correspondence and the pairability mass.

These are unit tests on synthetic graphs: they pin the RULE, not a corpus number (the corpus numbers
are in Topology/M44_REPORT.md and are re-measured by Topology/m44_pins.py).  Each test names the
behaviour that the shipped code did NOT have before M44.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

D = 1 << 20


def _sig(name: str, ident: str):
    """A stand-in signature: (class_, payload).  The kernel is replaced in the fixtures below."""
    return (name, ident)


def _graph(places, dense_owner, edges_place=(), sigs=None, coords=None, theta=0.0, scale=1.0):
    """A joined-shaped graph: places, dense nodes owned by places, place->place ring edges."""
    from core.types import EdgeType
    nodes = set(int(p) for p in places) | set(int(d) for d in dense_owner)
    edges = set()
    params = {}
    dense_vectors = {}
    for d, p in dense_owner.items():
        e = (int(p), int(d), EdgeType.DENSE_IN_PLACE)
        edges.add(e)
        params[e] = SimpleNamespace(class_="EDGE_DENSE_PLACEMENT", quantized=(0.0, 0.0, 0.0))
        dense_vectors[e] = SimpleNamespace(direction=0.0, distance=1.0, log_scale=0.0,
                                           source_theta=float(theta), source_scale=float(scale))
    for u, v in edges_place:
        e = (int(u), int(v), EdgeType.SOURCE_FRAME_PLACEMENT)
        edges.add(e)
        params[e] = SimpleNamespace(class_="EDGE_DENSE_PLACEMENT", quantized=(0.0, 0.0, 0.0))
    g = SimpleNamespace(nodes=frozenset(nodes), edges=frozenset(edges), edge_params=params,
                        dense_vectors=dense_vectors, weights={},
                        anchor_of_node=dict(coords or {}), sigs=dict(sigs or {}))
    return g


@pytest.fixture()
def fake_kernel(monkeypatch):
    """Content similarity read from a table: pairs not in it score 0."""
    table = {}

    def _sim(a, b):
        key = (getattr(a, "name", str(a)), getattr(b, "name", str(b)))
        return float(table.get(key, table.get((key[1], key[0]), 0.1)))

    import memory.cores as C
    monkeypatch.setattr(C, "_sig_similarity", _sim)
    return table


def test_the_partner_place_alone_pairs_nothing_when_it_owns_no_dense_node(fake_kernel):
    """THE DEFECT THIS ITEM EXISTS FOR.

    In the shipped rule the candidates are the dense nodes of the MATCHED place pair.  When the
    partner place owns no dense node the correspondence is empty -- the node is lost even though its
    anchor was matched perfectly -- and on the pinned corpus pair that happens for ~3 places in 4.
    """
    from matching import placement_join as PJ
    a = _graph([1], {D + 1: 1}, sigs={D + 1: _sig("ORIENTATION", "x")},
               coords={1: (0.0, 0.0), D + 1: (1.0, 0.0)})
    b = _graph([1, 2], {D + 9: 2}, edges_place=[(1, 2)],
               sigs={D + 9: _sig("ORIENTATION", "y")},
               coords={1: (0.0, 0.0), 2: (1.0, 0.0), D + 9: (2.0, 0.0)})
    mapping = {1: 1}
    base, sbase = PJ.match_dense_content_one_to_one(mapping, a, b)
    assert base == {} and sbase["n_matched"] == 0
    anchor, sanchor = PJ.match_dense_anchor_one_to_one(mapping, a, b)
    assert anchor == {D + 1: D + 9}, "the neighbour's dense node must be reachable through the anchor"
    assert sanchor["n_matched"] == 1 and sanchor["n_ring_places"] == 1


def test_an_anchor_with_no_partner_pairs_nothing(fake_kernel):
    """The rule is anchored, so an unmatched anchor leaves its nodes unpaired -- and counted."""
    from matching import placement_join as PJ
    a = _graph([1], {D + 1: 1}, sigs={D + 1: _sig("ORIENTATION", "x")}, coords={D + 1: (1.0, 0.0)})
    b = _graph([1], {D + 9: 1}, sigs={D + 9: _sig("ORIENTATION", "y")}, coords={D + 9: (1.0, 0.0)})
    out, st = PJ.match_dense_anchor_one_to_one({}, a, b)
    assert out == {} and st["n_matched"] == 0 and st["n_unmatched_a"] == 1


def test_the_correspondence_is_one_to_one_and_content_chooses(fake_kernel):
    """Two anchors of A may not be given the same node of B, and the better content wins."""
    from matching import placement_join as PJ
    a = _graph([1, 2], {D + 1: 1, D + 2: 2},
               sigs={D + 1: _sig("ORIENTATION", "good"), D + 2: _sig("ORIENTATION", "bad")},
               coords={1: (0.0, 0.0), 2: (2.0, 0.0), D + 1: (1.0, 0.0), D + 2: (3.0, 0.0)})
    b = _graph([7], {D + 9: 7}, sigs={D + 9: _sig("ORIENTATION", "good")},
               coords={7: (0.0, 0.0), D + 9: (1.0, 0.0)})
    fake_kernel[("good", "good")] = 0.9
    fake_kernel[("bad", "good")] = 0.2
    out, st = PJ.match_dense_anchor_one_to_one({1: 7, 2: 7}, a, b)
    assert out == {D + 1: D + 9}, out
    assert st["n_matched"] == 1 and st["n_unmatched_a"] == 1


def test_position_is_compared_in_the_anchors_own_frame(fake_kernel):
    """Two nodes at the same place-relative bearing are `n_inside_limit`; a rotated one is not.

    The comparison is in the ANCHOR's frame, so a node of a neighbour place is measured from the
    anchor, not from its own owner -- the number is reported, never used to admit.
    """
    from matching import placement_join as PJ
    # anchor at the origin; A's node at bearing 0, distance 1 in the anchor's frame
    a = _graph([1], {D + 1: 1}, sigs={D + 1: _sig("ORIENTATION", "x")},
               coords={1: (0.0, 0.0), D + 1: (1.0, 0.0)})
    # B's partner owns nothing; its NEIGHBOUR holds a node at the same place-relative spot
    b_near = _graph([1, 2], {D + 9: 2}, edges_place=[(1, 2)],
                    sigs={D + 9: _sig("ORIENTATION", "y")},
                    coords={1: (0.0, 0.0), 2: (5.0, 0.0), D + 9: (1.0, 0.0)})
    _out, st_near = PJ.match_dense_anchor_one_to_one({1: 1}, a, b_near)
    assert st_near["n_matched"] == 1
    assert st_near["n_inside_limit"] == 1, "same bearing, same distance in the anchor's frame"
    # the same node rotated by a quarter turn about the anchor is outside the half-bin count
    b_far = _graph([1, 2], {D + 9: 2}, edges_place=[(1, 2)],
                   sigs={D + 9: _sig("ORIENTATION", "y")},
                   coords={1: (0.0, 0.0), 2: (5.0, 0.0), D + 9: (0.0, 1.0)})
    _out2, st_far = PJ.match_dense_anchor_one_to_one({1: 1}, a, b_far)
    assert st_far["n_inside_limit"] == 0, "a quarter turn is outside half a bin"


def test_the_mass_charges_only_what_the_correspondence_could_reach(fake_kernel):
    """[M44 / 2] `mass` is the paired subset, `mass_all` is the population, and both are reported."""
    import parameters as P
    from core.types import EdgeType
    from matching import placement_join as PJ

    def pair_graph(owner_place):
        dense = D + 5
        e1 = (int(owner_place), dense, EdgeType.DENSE_IN_PLACE)
        e2 = (dense, dense + 1, EdgeType.DENSE_PROXIMITY)      # second endpoint unowned: unpaired
        ep = {e1: SimpleNamespace(class_="EDGE_DENSE_PLACEMENT", quantized=(0.0, 0.0, 0.0)),
              e2: SimpleNamespace(class_="EDGE_DENSE_PLACEMENT", quantized=(0.0, 0.0, 0.0))}
        return SimpleNamespace(nodes=frozenset({int(owner_place), dense, dense + 1}),
                               edges=frozenset({e1, e2}), edge_params=ep,
                               dense_vectors={e1: SimpleNamespace(direction=0.0, distance=1.0,
                                                                  log_scale=0.0, source_theta=0.0,
                                                                  source_scale=1.0)},
                               weights={}, anchor_of_node={int(owner_place): (0.0, 0.0), dense: (1.0, 0.0)},
                               sigs={dense: _sig("ORIENTATION", "x"),
                                     dense + 1: _sig("ORIENTATION", "z")})
    a = pair_graph(1)
    b = pair_graph(1)
    _c, rec = PJ.dense_wiring_credit(a, b, {1: 1})
    assert rec["mass_rule"] == "paired"
    assert rec["mass_all"] == 4, rec["mass_all"]
    assert rec["mass"] == 2, rec["mass"]          # only the DENSE_IN_PLACE relations are pairable
    assert rec["coverage"]["a"] == 1.0 and rec["coverage"]["b"] == 1.0
