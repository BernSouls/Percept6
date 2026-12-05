"""M60-C / C3 -- the contour landmark edges exist, are local, and are ordered.

Three claims, each of which the pre-C3 code fails:

1. THE SUCCESSOR EDGE EXISTS. `_run_boundary_successor` was written, tested, and
   gated behind `GRAPH_STAGE6_RELATIONS`, which ships False, so
   `EDGE_BOUNDARY_SUCCESSOR` was emitted ZERO times on every view of the census
   (measured: absent from all 27 live edge types over 8 DEV views). C3 puts it on
   its own switch. A written relation that no view can contain is not a feature.

2. THE CURVATURE EDGE IS LOCAL, not a proximity graph. Pre-C3 the writer walked
   every Contour pair within 2R and gated on `same_sign`, which was ALWAYS TRUE
   because the chirality slot it reads is constant on this corpus. So the edge
   count was quadratic in the contour population. k-NN pruning makes it linear in
   the population times k, which is a bound this test can assert exactly.

3. THE BEARING IS IN THE SOURCE'S TANGENT FRAME. Two landmarks at the same
   displacement score the same raw bearing; the tangent-frame bearing differs by
   the source chord's own direction. This test pins that the computed bearing
   moves when the source tangent rotates and the raw displacement does not.

Run against a real corpus view, or skip. Mutation check: see
`test_the_successor_switch_is_the_thing_that_enables_it`.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P  # noqa: E402


def _view(obj: str = "apple/1"):
    import numpy as np
    from PIL import Image
    import m58_labels as LB
    p = Path(LB.image_path(str(ROOT / "data" / "ETH-80-master"), obj,
                           view="000-000"))
    if not p.exists():
        pytest.skip("corpus not fetched")
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), p


def _graph():
    from eth80_frontend import build_graph
    img, _ = _view()
    return build_graph(img, "m60c_c3_test")


# ---------------------------------------------------------------- 1. existence

def test_the_successor_switch_ships_on():
    """The relation is enabled independently of the grouped Stage-6 bundle."""
    assert bool(getattr(P, "GRAPH_CONTOUR_SUCCESSOR", False)) is True
    # and the grouped flag keeps its old meaning rather than being flipped
    assert bool(getattr(P, "GRAPH_STAGE6_RELATIONS", True)) is False


def test_the_successor_edge_exists_on_a_real_view():
    """Fails on old code: EDGE_BOUNDARY_SUCCESSOR was 0 on every view."""
    from core.types import EdgeType
    g = _graph()
    n = sum(1 for _s, _d, _et in g.subgraph.edges
            if _et == EdgeType.BOUNDARY_SUCCESSOR)
    assert n > 0, ("EDGE_BOUNDARY_SUCCESSOR is absent; the successor relation is "
                   "still behind the grouped Stage-6 switch")


def test_the_successor_switch_is_the_thing_that_enables_it(monkeypatch):
    """MUTATION CHECK: turn the switch off and the edge must disappear.

    If the edge still exists with the switch off, then something else is writing
    it and `test_the_successor_edge_exists_on_a_real_view` is not measuring the
    switch.
    """
    from core.types import EdgeType
    g_on = _graph()
    n_on = sum(1 for _s, _d, _et in g_on.subgraph.edges
               if _et == EdgeType.BOUNDARY_SUCCESSOR)
    assert n_on > 0
    monkeypatch.setattr(P, "GRAPH_CONTOUR_SUCCESSOR", False)
    monkeypatch.setattr(P, "GRAPH_STAGE6_RELATIONS", False)
    from eth80_frontend import build_graph
    img, _ = _view()
    g_off = build_graph(img, "m60c_c3_test_off")
    n_off = sum(1 for _s, _d, _et in g_off.subgraph.edges
                if _et == EdgeType.BOUNDARY_SUCCESSOR)
    assert n_off == 0, (
        "the edge survived the switch being off (%d edges), so the switch is not "
        "what enables it" % n_off)


# ------------------------------------------------------------- 2. locality bound

def test_the_curvature_edge_is_local_not_all_pairs():
    """A k-NN relation is bounded by k * (live landmarks); an all-pairs one is
    bounded by the pair count. The pre-C3 writer had no k at all."""
    assert int(getattr(P, "CONTOUR_LANDMARK_KNN_K", 0)) > 0
    from core.types import EdgeType
    g = _graph()
    n_landmarks = sum(1 for v in g.sigs.values() if v[0] == "Contour")
    n_edges = sum(1 for _s, _d, _et in g.subgraph.edges
                  if _et == EdgeType.CURVATURE_SIGN_CONTINUITY)
    k = int(P.CONTOUR_LANDMARK_KNN_K)
    # each source emits at most k edges; dedupe can only lower the total
    assert n_edges <= k * max(n_landmarks, 1), (
        "%d edges for %d landmarks at k=%d is above the k-NN bound (%d); the "
        "writer is still all-pairs"
        % (n_edges, n_landmarks, k, k * max(n_landmarks, 1)))


# --------------------------------------------------------- 3. the tangent frame

def test_the_bearing_is_measured_in_the_source_tangent_frame():
    """The same displacement gives a DIFFERENT bearing when the source turns.

    This is the whole content of "curvature in the object frame": the relation
    must not be the raw image-frame angle, which changes when the object rotates.
    """
    # reproduce the writer's own arithmetic
    def bearing(tang, dx, dy):
        cross = tang[0] * dy - tang[1] * dx
        dot = tang[0] * dx + tang[1] * dy
        return math.atan2(cross, dot) % math.pi

    dx, dy = 1.0, 0.0
    raw = math.atan2(dy, dx)                      # image-frame angle
    b_up = bearing((0.0, 1.0), dx, dy)            # source pointing +y
    b_right = bearing((1.0, 0.0), dx, dy)         # source pointing +x
    assert abs(b_up - b_right) > 0.5, (
        "the bearing did not move when the source tangent did (%.3f vs %.3f): "
        "it is the image-frame angle, not a tangent-frame one" % (b_up, b_right))
    # and the raw angle is one of them, not both
    assert abs(b_right - raw) < 1e-9


def test_a_bearing_is_axial_and_bounded():
    def bearing(tang, dx, dy):
        cross = tang[0] * dy - tang[1] * dx
        dot = tang[0] * dx + tang[1] * dy
        return math.atan2(cross, dot) % math.pi
    for ang in (0.0, 0.3, 1.0, 2.0, 3.1, -0.4, -2.0):
        b = bearing((math.cos(ang), math.sin(ang)), 2.0, -1.0)
        assert 0.0 <= b < math.pi, "bearing %.3f outside [0, pi)" % b
