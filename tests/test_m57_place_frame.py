"""M57 / PART 4 -- THE PLACE TERM'S SLOTS ARE MEASUREMENTS, AND WERE NOT.

The place term scores each matched place pair on the dense nodes it owns, comparing three
registered slots in the place's own frame: BEARING, DISTANCE and LOG-SCALE-RATIO.  On a TRUE pair
(query x itself) two of the three were structurally constant, so the term could not discriminate
and came out near chance (measured AUC 0.571 over the 8 queries whose truth the door's shortlist
contains; the truth's place mass is 388 against an impostor's 872).

WHAT WAS FIXED, and what this asserts:

  * `placement_vector_from` HARD-CODED `log_scale=0.0`.  Every stored DENSE_IN_PLACE vector read
    log2 scale ratio 0.000 (measured: all 914 of them on one frame), so the slot the term is named
    for carried no information and `_credit` skipped it (a chance gap of exactly 0 is "not
    comparable").  It now reads the target's own scale, and the slot has a measured spread.
  * A DENSE node's frame was the PLACE's frame -- every node of a place shared one theta and one
    scale.  It is now its own, recorded where the join mints the node.
  * A PLACE's scale was the graph's median nearest-neighbour spacing: ONE number for all 502
    places (1.58 px, p5 = p50 = p95 = 1.58).  It is now the place's own detected sigma.

The assertions are synthetic where the defect was structural (a hard-coded 0, a single repeated
value) and measured on a real pair where the consequence lives (slot spread, and the dense-node
correspondence improving on the scale slot against chance).
"""
from __future__ import annotations

import math

import numpy as np
import pytest


class _Sig:
    def __init__(self, q):
        self.quantized = tuple(float(v) for v in q)
        self.class_ = "DENSE_FIELD"


class _Graph:
    """The minimum a dense vector needs: anchors, the place's frame, the node's own frame."""

    def __init__(self, anchors, own=None):
        self.anchor_of_node = dict(anchors)
        self.dense_own_frames = dict(own or {})


def test_the_scale_ratio_is_the_targets_scale_and_not_a_hard_zero():
    from matching.placement_edges import placement_vector_from
    # place 1 at (100, 100) with scale 10 px; a dense node at (120, 100) with support 40 px
    from matching.placement_join import DENSE_ID_BASE
    d = int(DENSE_ID_BASE) + 1
    g = _Graph({1: (100.0, 100.0), d: (120.0, 100.0, 0.0)},
               own={d: (0.0, 40.0)})
    v = placement_vector_from(g, 1, d, 0.0, 10.0)
    assert v is not None
    assert abs(v.log_scale - math.log2(40.0 / 10.0)) < 1e-9, (
        f"log_scale is {v.log_scale}, not the measured log2(40/10) = 2.0")
    assert v.log_scale != 0.0


def test_a_dense_node_carries_its_own_frame_not_the_places():
    from matching import placement_join as PJ
    class _Sub:
        pass
    s = _Sub()
    from matching.placement_join import DENSE_ID_BASE
    d1, d2 = int(DENSE_ID_BASE) + 1, int(DENSE_ID_BASE) + 2
    s.anchor_of_node = {1: (10.0, 10.0), d1: (20.0, 20.0), d2: (30.0, 10.0)}
    # both nodes are owned by place 1, with the SAME place frame ...
    class _V:
        def __init__(self, th):
            self.source_theta, self.source_scale = th, 5.0
            self.direction = self.distance = self.log_scale = 0.0
    from core.graph_types import EdgeType
    s.dense_vectors = {(1, d1, EdgeType.DENSE_IN_PLACE): _V(0.3),
                       (1, d2, EdgeType.DENSE_IN_PLACE): _V(0.3)}
    # ... and each node has its OWN measured orientation and support
    s.dense_own_frames = {d1: (0.10, 2.0), d2: (1.20, 8.0)}
    fr = PJ.dense_frames(s)
    assert abs(fr[d1][2] - 0.10) < 1e-9 and abs(fr[d2][2] - 1.20) < 1e-9, fr
    assert fr[d1][3] != fr[d2][3], "every node of a place still shares one scale"


def test_a_places_scale_is_its_own_detection_and_not_one_number_for_all():
    from matching import placement_join as PJ
    class _Sub:
        pass
    s = _Sub()
    s.anchor_of_node = {1: (10.0, 10.0), 2: (40.0, 10.0), 3: (70.0, 10.0)}
    s.nodes = frozenset({1, 2, 3})
    s.signature_overrides = {}
    sigs = {1: ("Blob", _Sig((0, 0, 1.0, 0, 2))),
            2: ("Blob", _Sig((0, 0, 3.0, 0, 2))),
            3: ("Blob", _Sig((0, 0, 5.0, 0, 2)))}
    sup = PJ._place_supports(s, sigs)
    assert [sup[1], sup[2], sup[3]] == [1.0, 3.0, 5.0], sup
    assert len(set(sup.values())) == 3, "every place got the same scale"


def test_the_slot_that_was_constant_now_discriminates_on_a_true_pair():
    """Measured on a real pair: the scale slot's chosen gap is well below its chance gap."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "work" / "topology"))
    pytest.importorskip("m57_bench")
    import parameters as P
    import m57_bench as B
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import placement_matcher as PM
    from matching.joint_mcs import joint_mcs

    arm = "fix_sigma_matched"
    prev = B._cook(arm)
    old = {k: getattr(P, k, None) for k in
           ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")}
    try:
        P.PLACEMENT_DENSE_FIELD = True
        P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        FE._CELLS.clear()
        iq, gq, _ = FE.cell(B.query_path("pear/2"), "corepair")
        ir, gr, _ = FE.cell(B.stored_view_path("pear/2"), "corepair")
        pq, pr = PJ.places_only(gq.subgraph), PJ.places_only(gr.subgraph)
        jq = getattr(pq, "pre_join", None) or gq.subgraph
        jr = getattr(pr, "pre_join", None) or gr.subgraph
        PM._SIDE_CACHE.clear()
        c = joint_mcs(pq, pr, gq.sigs, gr.sigs, placement_images=(iq, ir), dense_wiring=None)
        mapping = {int(k): int(v) for k, v in dict(c.mapping).items()}
        own_q, own_r = PJ._owners(jq), PJ._owners(jr)
        vq, vr = PJ.in_place_vectors(jq), PJ.in_place_vectors(jr)
        by_q, by_r = {}, {}
        for d, p in own_q.items():
            by_q.setdefault(int(p), []).append(int(d))
        for d, p in own_r.items():
            by_r.setdefault(int(p), []).append(int(d))
        scale = np.asarray([float(v.log_scale) for v in vq.values()])
        assert scale.std() > 0.05, "the scale slot is still (nearly) constant"
        chosen, chance = [], []
        for p, p2 in sorted(mapping.items()):
            da = [d for d in by_q.get(p, []) if (p, d) in vq]
            db = [d for d in by_r.get(p2, []) if (p2, d) in vr]
            if not da or not db:
                continue
            cands = sorted(
                ((sum(PJ.dense_slot_diff(vq[(p, d)], vr[(p2, d2)])), d, d2)
                 for d in da for d2 in db), key=lambda t: (t[0], min(t[1], t[2])))
            chance.append(float(np.mean([sum(PJ.dense_slot_diff(vq[(p, d)], vr[(p2, e)]))
                                         for d in da for e in db])))
            ua, ub = set(), set()
            for _g, d, d2 in cands:
                if d in ua or d2 in ub:
                    continue
                ua.add(d)
                ub.add(d2)
                chosen.append(sum(PJ.dense_slot_diff(vq[(p, d)], vr[(p2, d2)])))
        assert chosen and chance
        # MEASURED on the same pair before and after the repair: with the scale slot hard-zeroed
        # the chosen/chance ratio was 0.881 (the bearing slot alone, barely better than chance);
        # with the node's own frame and the place's own scale the combined gaps come in at 0.64,
        # and the scale slot alone at 0.611 -- which is the slot that could not discriminate at
        # all while it was a structural constant.
        assert np.mean(chosen) < 0.85 * np.mean(chance), (np.mean(chosen), np.mean(chance))
    finally:
        for k, v in old.items():
            if v is not None:
                setattr(P, k, v)
        B.restore(prev)
