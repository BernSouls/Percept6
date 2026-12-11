"""M63 / D11 -- T-junction credit and denominator MUST be weighted by _ew on BOTH sides.

Old bug: agree_u's T-junction branch did `denominator += 1` (unscaled) while agree_v did
`denominator += _ew(...)`, so min(agree_u, agree_v) broke query/stored symmetry for edge weights
!= 1.0. This test builds a minimal PURE T-junction scenario (the T-junction is the only relation)
and requires the result to be INDEPENDENT of the edge weight. On the old code the result DEPENDS
on the weight (the unscaled side dominates the min); on the fixed code both sides weight by _ew
and the weight cancels. It FAILS on the old code.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P
from matching import alignment as A
from core.types import EdgeType

ET = EdgeType.CONTOUR_CONTINUITY


def _incidence(weight_label):
    """Side with node 1 -> node 2 (one relation), a T-junction between them."""
    edges = [(1, 2, ET)]
    anchors = {1: (0.0, 0.0), 2: (1.0, 0.0)}
    junctions = [(0, 1, (0.5, 0.0), 1.0)]  # 4-tuple (stem, top, contact, conf)
    return A.build_incidence(edges, anchors=anchors, junctions=junctions)


def _run(weight):
    P.EDGE_MATCH_USE_CONFIDENCE = True
    P.PARTIAL_OCCLUSION_CREDIT = 0.7
    P.T_JUNCTION_RADIUS = 10.0
    inc_a = _incidence("a")
    inc_b = _incidence("b")
    a_dir, a_und = A._edge_indexes([(1, 2, ET)])
    b_dir, b_und = A._edge_indexes([(1, 2, ET)])
    mapping = {1: 1}          # node 1 mapped; node 2 unmapped on both sides
    rev = {1: 1}
    ewf = lambda a1, a2, et: weight
    return A._relational_agreement(
        1, 1, mapping, inc_a, inc_b, b_dir, b_und, a_dir, a_und, rev,
        None, checkable=True, edge_weight_fn=ewf)


def test_tjunction_result_independent_of_edge_weight():
    r_hi = _run(2.0)
    r_lo = _run(0.5)
    #: fixed code: both sides weight by _ew, the weight cancels -> equal (== occlusion_credit)
    assert abs(r_hi - r_lo) < 1e-12, (
        "T-junction result depends on edge weight (D11 asymmetry): w=2 -> %r, w=0.5 -> %r"
        % (r_hi, r_lo))
    #: and the value is the occlusion credit (weight cancelled)
    assert abs(r_hi - 0.7) < 1e-9, "expected occlusion_credit 0.7, got %r" % r_hi
