"""M63 / D15 -- v4 CurveComplex MUST use edge_association_strength(edge, t), not edge.weight.

Old bug: v4's step gated the component walk on `edge.weight`, the homeostatic EMA that is only
updated in Phase 5 (AFTER the lens tier) and is 0.0 for a freshly-upserted edge. A fresh continuity
edge carrying pending_signal above the threshold was therefore dropped, splitting a contour chain
into two components (two CurveComplex emissions). On the fixed code the edge is admitted
(pending_signal clears the threshold) -> one component -> one emission.

This drives the REAL v4.step and FAILS on the old (edge.weight) code.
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
from core.types import Detection, TypedSignature, EdgeType
from concept_graph import ConceptGraph
from lenses import v4 as V4


def _contour_det(k, alpha):
    #: quantized must carry >= 27 bins so the emission path reads a curvature sequence
    q = (0.5, 4.0) + tuple([0.5] * 25)
    sig = TypedSignature(kind="CANONICAL", class_="Contour", relation="curve",
                         quantized=q)
    return Detection(k=k, source_layer=1, scale=1, sigma=sig, alpha=alpha,
                     z=1.0, t=0, rho=())


def test_fresh_edge_with_pending_signal_links_the_chain():
    P.THETA_CONTOUR_EDGE = 0.1
    P.GRAPH_STAGE6_RELATIONS = False  # exercise the weight-based walk (the D15 path)
    P.T_JUNCTION_RADIUS = 10.0

    cg = ConceptGraph()
    cg.t = 0
    a_det = _contour_det("cA", "anchorA")
    b_det = _contour_det("cB", "anchorB")
    #: use the EXACT hash the step computes, so the edge lands on the nodes the step walks
    from core.hashing import _node_signature_hash
    from core.place_key import salted_sig_hash
    na = cg.get_or_create_pattern_node(
        a_det.k, salted_sig_hash(a_det.k, _node_signature_hash(a_det.sigma), a_det.alpha),
        signature=a_det.sigma)
    nb = cg.get_or_create_pattern_node(
        b_det.k, salted_sig_hash(b_det.k, _node_signature_hash(b_det.sigma), b_det.alpha),
        signature=b_det.sigma)
    #: a FRESH edge: weight 0.0 (EMA not yet updated) but pending_signal above threshold, observed now
    cg.upsert_edge(na, nb, EdgeType.CONTOUR_CONTINUITY, t=0, signal=0.5)

    #: the emission path needs curvature profiles; stub them so the component walk (the D15
    #: site) is what runs. The walk decision -- edge admitted or not -- is unaffected.
    _n_templates = len(V4.CURVATURE_TEMPLATES)
    V4.sample_curvature_profile = lambda *a, **k: [0.5] * 5
    V4.match_templates = lambda prof: (0, 0.0, [1.0 / _n_templates] * _n_templates)

    lens = V4.CurveComplexLens()
    out = lens.step(
        t=0, concept_graph=cg, sig_provider=None,
        anchor_positions={"anchorA": (0.0, 0.0), "anchorB": (5.0, 0.0)},
        anchor_velocities=None,
        current_detections={"Contour": [a_det, b_det], "Junction": []},
        extraction_scale=1.0,
    )
    #: fixed code: the fresh edge is traversed -> ONE CurveComplex covering both contours
    assert len(out) == 1, (
        "fresh edge with pending_signal was dropped, splitting the chain (D15): %d emissions"
        % len(out))
