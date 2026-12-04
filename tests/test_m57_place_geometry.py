"""M57 / PART B -- THE PLACE TERM'S GEOMETRY, PINNED.

The design, in one sentence: **a dense node's position is scored in the PLACE's frame, and its
orientation is a CONTENT slot relative to that same place frame, weighted by the node's own
coherence; a node's own frame is never used for geometry.**

Three tests, each of which must FAIL on the code this mission inherited and PASS on the repaired
one:

  (a) IDENTITY MAP.  Two copies of one frame, matched by the identity, must give every slot
      difference EXACTLY 0 and the place term its maximum.
  (b) THE PLACE FRAME IS THE ONLY FRAME.  Turning the place's frame moves the position bearing by
      exactly that angle and leaves the distance and the scale ratio untouched; turning a NODE's
      own frame moves nothing at all.
  (c) COHERENCE GATES THE ORIENTATION SLOT.  A node whose coherence is 0 contributes exactly zero
      weight to the orientation slot, whatever its orientation difference is.

Run:  python -m pytest tests/test_m57_place_geometry.py -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.types import EdgeType                                    # noqa: E402


# --------------------------------------------------------------------------- the scene
def scene(place_theta=0.0, place_scale=10.0, node_theta=0.7, node_coh=1.0):
    """One place at (100, 100) owning four dense nodes at bearing 0/90/180/270 in ITS frame.

    The nodes are laid out so that their bearing IN THE PLACE'S FRAME is 0, pi/2, pi, -pi/2
    whatever the place's frame is: this is the quantity the term is supposed to read, so the
    fixture states it rather than letting the world frame decide it.
    """
    from matching.placement_join import DENSE_ID_BASE
    p = 7
    nodes = {}
    for i, (bx, by) in enumerate(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))):
        c, s = math.cos(place_theta), math.sin(place_theta)
        ox, oy = bx * place_scale, by * place_scale
        nodes[DENSE_ID_BASE + i] = (100.0 + ox * c - oy * s, 100.0 + ox * s + oy * c)
    return {"place": p, "places": {p: (100.0, 100.0)}, "nodes": nodes,
            "theta": {p: place_theta}, "scale": {p: place_scale},
            "own": {d: (node_theta, 3.0) for d in nodes},
            "coh": {d: node_coh for d in nodes}}


def scene_theta_cross(place_theta=0.0):
    """The same scene with each node carrying its OWN orientation (0, 45, 90, 135 deg)."""
    sc = scene(place_theta=place_theta)
    for i, d in enumerate(sorted(sc["nodes"])):
        sc["own"][d] = (0.0 + i * (math.pi / 4.0), 3.0)
    return sc


def graph(sc):
    """The scene as the object the place term reads, with its DENSE_IN_PLACE vectors built by
    the SAME function the join calls (`placement_edges.placement_vector_from`)."""

    class G:
        pass

    g = G()
    g.nodes = frozenset(list(sc["places"]) + list(sc["nodes"]))
    g.anchor_of_node = {}
    for p, (x, y) in sc["places"].items():
        g.anchor_of_node[int(p)] = (float(x), float(y), 0.0, float(sc["scale"][p]))
    for d, (x, y) in sc["nodes"].items():
        g.anchor_of_node[int(d)] = (float(x), float(y), 0.0)
    g.dense_own_frames = dict(sc["own"])
    g._theta, g._scale = dict(sc["theta"]), dict(sc["scale"])
    g.sigs, g.edge_params, g.edges = {}, {}, set()
    g.dense_vectors = {}
    build(g)
    return g


def build(g):
    """(Re)build the DENSE_IN_PLACE vectors from the graph's CURRENT frames."""
    from matching import placement_edges as PE
    from matching.placement_join import _Proxy
    for d in sorted(g.dense_own_frames):
        for p in sorted(g._theta):
            if abs(g.anchor_of_node[int(d)][0] - g.anchor_of_node[int(p)][0]) > 1000:
                continue
            vec = PE.placement_vector_from(_Proxy(g.anchor_of_node, g.dense_own_frames),
                                           int(p), int(d), float(g._theta[int(p)]),
                                           float(g._scale[int(p)]))
            if vec is None:
                continue
            g.dense_vectors[(int(p), int(d), EdgeType.DENSE_IN_PLACE)] = vec
            g.edges.add((int(p), int(d), EdgeType.DENSE_IN_PLACE))


def vectors(g):
    from matching.placement_join import in_place_vectors
    return {d: v for (_p, d), v in in_place_vectors(g).items()}


def wrap_ax(a: float) -> float:
    return (a + math.pi / 2.0) % math.pi - math.pi / 2.0


# --------------------------------------------------------------------------- (a) identity
def test_a_identity_map_has_exactly_zero_slot_difference():
    """Two copies of one frame under the identity: every slot difference is EXACTLY 0, and the
    place term takes its maximum over the identity."""
    from matching.placement_join import dense_slot_diff, place_frame_scores
    for th in (0.0, 0.4, -1.2, 2.9):
        v = vectors(graph(scene(place_theta=th, node_theta=0.31)))
        assert len(v) == 4
        for d in sorted(v):
            assert dense_slot_diff(v[d], v[d]) == (0.0, 0.0, 0.0)
    #: (i) ALL FOUR nodes at ONE orientation: the identity is the maximum the term can give
    g = graph(scene(node_theta=0.7))
    term, rec = place_frame_scores({7: 7}, g, g)
    assert rec["n_dense_pairs"] == 4
    assert term is not None and term == pytest.approx(1.0, abs=1e-12)
    #: (ii) FOUR orientations around the place (a cross must have a bearing for its position to
    #: mean anything): the identity is still the maximum, and that is a MEASUREMENT, not a
    #: definition -- `chance_gap` records what a wrong pairing would have cost
    g2 = graph(scene_theta_cross())
    term2, rec2 = place_frame_scores({7: 7}, g2, g2)
    assert rec2["n_dense_pairs"] == 4
    assert term2 == pytest.approx(1.0, abs=1e-12)
    assert max(rec2["chance_gap"]) > 0.1, "the geometry has no spread to recover"


# --------------------------------------------------------------------------- (b) frames
def test_b_turning_the_place_frame_moves_the_bearing_by_exactly_that_angle():
    """The bearing is the node's position in the PLACE's frame: turning the place turns it, and
    distance and scale ratio do not move."""
    from matching.placement_join import dense_slot_diff
    g0 = graph(scene(place_theta=0.0))
    v0 = vectors(g0)
    for delta in (0.3, 1.0, 2.5):
        g1 = graph(scene(place_theta=0.0))
        g1._theta[7] = float(delta)          # the place's frame turns; the nodes stay put
        g1.dense_vectors.clear()
        g1.edges.clear()
        build(g1)
        v1 = vectors(g1)
        for d in sorted(v0):
            diff = dense_slot_diff(v0[d], v1[d])
            assert abs(diff[0] - abs(wrap_ax(delta))) < 1e-9, (d, diff, delta)
            assert diff[1] < 1e-9, "the place's turn moved the distance"
            assert diff[2] < 1e-9, "the place's turn moved the scale ratio"


def test_b2_turning_a_nodes_own_frame_moves_nothing():
    """A node's own frame is CONTENT, not geometry: turning it must not move the geometry."""
    from matching.placement_join import dense_slot_diff
    g0 = graph(scene(node_theta=0.0))
    g1 = graph(scene(node_theta=1.1))
    v0, v1 = vectors(g0), vectors(g1)
    assert sorted(v0) == sorted(v1) and len(v0) == 4
    for d in sorted(v0):
        assert dense_slot_diff(v0[d], v1[d]) == (0.0, 0.0, 0.0)


def test_b3_the_place_frame_rotation_is_what_the_design_says_not_the_world_frame():
    """Rotating the whole scene in the world (place frame AND nodes together) changes nothing:
    the term reads a relative quantity, so a global rotation is not a view change."""
    from matching.placement_join import dense_slot_diff
    v0 = vectors(graph(scene(place_theta=0.0)))
    for delta in (0.3, 1.7):
        v1 = vectors(graph(scene(place_theta=delta)))
        for d in sorted(v0):
            assert max(dense_slot_diff(v0[d], v1[d])) < 1e-9


# --------------------------------------------------------------------------- (c) coherence
def test_c_zero_coherence_contributes_zero_orientation_weight():
    """The orientation slot is weighted by the node's own coherence: incoherent, no weight."""
    from matching.placement_join import (dense_content_slot_diff, dense_orientation_weight,
                                        dense_pair_credit)
    assert dense_orientation_weight(0.0) == 0.0
    assert dense_orientation_weight(1e-12) < 1e-9
    assert dense_orientation_weight(float("nan")) == 0.0
    w = [dense_orientation_weight(c) for c in (0.0, 0.1, 0.5, 1.0)]
    assert w[0] == 0.0 and all(w[i] < w[i + 1] for i in range(len(w) - 1))
    #: any orientation difference at all, at zero coherence, earns zero credit
    for dth in (0.0, 0.4, 1.2, 1.57):
        assert dense_pair_credit((dth, 0.0), (1.2, 0.0), 0.0) == 0.0
    #: and at full coherence the credit is the measurement itself
    assert dense_pair_credit((0.0, 1.0), (0.0, 1.0), 0.0) == pytest.approx(1.0)
    assert dense_pair_credit((0.0, 1.0), (1.2, 1.0), 0.0) < 0.5
    #: the difference is taken ABOUT THE PLACE, so the place frame cancels
    d1, _w1 = dense_content_slot_diff((0.3, 1.0), (0.5, 1.0), 0.0)
    d2, _w2 = dense_content_slot_diff((0.3, 1.0), (0.5, 1.0), 1.1)
    assert d1 == pytest.approx(d2, abs=1e-12)


# --------------------------------------------------------------------------- (d) the harness
def test_d_the_harness_measures_the_arm_it_names():
    """[M57 / PART C] Two arms that differ ONLY in the frame rule must build DIFFERENT graphs.

    This is the pin for the insensitivity the mission asked to explain: `placement_frontend.cell`
    used to re-apply the shipped recipe on every build, and the recipe carries
    `PLACEMENT_FRAME_KEYPOINT_SIGMA="matched"`, so every arm was measured as "matched" whatever it
    asked for -- a before/after place-term AUC then came out identical to every digit.  The test
    asserts the observable consequence: a different rule, a different graph.
    """
    import hashlib

    import _bootstrap  # noqa: F401
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_join import in_place_vectors

    path = str(ROOT / "data" / "ETH-80-master" / "7" / "2" / "pear2-000-000.png")
    names = ("PLACEMENT_FRAME_KEYPOINT_SIGMA", "PLACEMENT_DENSE_FIELD",
             "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")
    saved = {n: getattr(P, n, None) for n in names}

    def digest(rule):
        try:
            #: the recipe is applied ONCE per process (`placement_frontend._recipe_once`), so a
            #: test that has already built a cell must put the base configuration back itself;
            #: the arm's key is then set ON TOP, exactly as `m57_bench.apply_arm` does.
            FE.apply_recipe()
            P.PLACEMENT_FRAME_KEYPOINT_SIGMA = rule
            P.PLACEMENT_DENSE_FIELD = P.PLACEMENT_DENSE_JOIN = True
            P.PLACEMENT_DOOR_DENSE_WIRING = False
            FE._CELLS.clear()
            _img, g, _side = FE.cell(path, "corepair")
            vs = in_place_vectors(g.subgraph)
            h = hashlib.sha256()
            for k in sorted(vs):
                v = vs[k]
                h.update(("%d,%d,%.9f,%.9f,%.9f;" % (k[0], k[1], v.direction, v.distance,
                                                     v.log_scale)).encode())
            return h.hexdigest()
        finally:
            for n, v in saved.items():
                if v is not None:
                    setattr(P, n, v)
            FE._CELLS.clear()

    a, b = digest("largest"), digest("smallest")
    assert a != b, ("the frame rule did not reach the graph: the harness is measuring the "
                    "recipe, not the arm")
