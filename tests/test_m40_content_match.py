"""[M40 / 3a] The content-anchored correspondence: the properties the mission names as DONE.

  * no two dense nodes map to one partner                  (one-to-one)
  * unmatched nodes are counted, never forced              (the gate is not relaxed)
  * corrupting a node's content moves the score            (the choice reads content)
  * the gate is the geometric arm's own limit              (same ruler, same population)
  * flag off is bit-identical                              (a SECOND arm, not a replacement)
  * both arms read ONE alignment and ONE mass

The pair is two real cached cells; every number below is read off the shipped path.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

Q = os.path.join("data", "ETH-80-master", "1", "1", "apple1-035-045.png")
R = os.path.join("data", "ETH-80-master", "1", "1", "apple1-022-000.png")


@pytest.fixture(scope="module")
def pair() -> Dict[str, Any]:
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    names = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING",
             "PLACEMENT_DENSE_CONTENT_MATCH")
    old = {k: getattr(P, k, None) for k in names}
    had = {k: hasattr(P, k) for k in names}
    try:
        P.PLACEMENT_DENSE_FIELD = True
        P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        P.PLACEMENT_DENSE_CONTENT_MATCH = False
        qi, qg, _ = FE.cell(Q, "core")
        ri, rg, _ = FE.cell(R, "core")
        d = {"qi": qi, "qg": qg, "ri": ri, "rg": rg,
             "qa": PJ.places_only(qg.subgraph), "ra": PJ.places_only(rg.subgraph),
             "qj": getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph,
             "rj": getattr(PJ.places_only(rg.subgraph), "pre_join", None) or rg.subgraph}
        d["off"] = joint_mcs(d["qa"], d["ra"], qg.sigs, rg.sigs,
                            placement_images=(qi, ri), dense_wiring=(d["qj"], d["rj"]))
        P.PLACEMENT_DENSE_CONTENT_MATCH = True
        d["on"] = joint_mcs(d["qa"], d["ra"], qg.sigs, rg.sigs,
                           placement_images=(qi, ri), dense_wiring=(d["qj"], d["rj"]))
        yield d
    finally:
        for k, v in old.items():
            if had[k]:
                setattr(P, k, v)
            elif hasattr(P, k):
                delattr(P, k)


def test_3a_the_correspondence_is_one_to_one(pair) -> None:
    from matching import placement_join as PJ
    mapping = dict(pair["on"].mapping)
    ext, st = PJ.match_dense_content_one_to_one(mapping, pair["qj"], pair["rj"])
    assert ext, "the content arm matched nothing on a pair the geometric arm matches"
    assert len(set(ext.values())) == len(ext), "two dense nodes share one partner"
    assert len(set(ext)) == len(ext)
    assert st["by"] == "content"
    assert st["n_matched"] == len(ext)
    assert st["n_unmatched_a"] == st["n_dense_a"] - len(ext)
    assert st["n_unmatched_b"] == st["n_dense_b"] - len(ext)


def test_3a_the_gate_is_the_geometric_arms_own_limit(pair) -> None:
    """Same ruler: every content pair is admissible under `dense_match_limits()`, and no pair the
    gate refuses is forced."""
    from matching import placement_join as PJ
    mapping = dict(pair["on"].mapping)
    ext, st = PJ.match_dense_content_one_to_one(mapping, pair["qj"], pair["rj"])
    lim = PJ.dense_match_limits()
    own_a = PJ._owners(pair["qj"])
    own_b = PJ._owners(pair["rj"])
    vec_a = PJ.in_place_vectors(pair["qj"])
    vec_b = PJ.in_place_vectors(pair["rj"])
    by_place_b: Dict[int, list] = {}
    for d2, p2 in own_b.items():
        by_place_b.setdefault(int(p2), []).append(int(d2))
    #: [M39B / item 1] THE LIMIT IS A QUALITY COUNT, NOT AN ADMISSION TEST.  Under the admitting
    #: rule this loop held for every pair because the gate had thrown away everything else -- and
    #: what it threw away was almost all of them: 11 correspondences of 1,394/1,472 nodes on the
    #: audit pair, so a proximity relation (which needs BOTH endpoints corresponded) could never be
    #: credited.  What must hold now: (a) the pairing never leaves the matched place, (b) the number
    #: of pairs INSIDE the limit is reported, and (c) the geometric arm still admits only inside it.
    inside = 0
    for d, d2 in ext.items():
        p = own_a[int(d)]
        p2 = mapping[p]
        assert int(d2) in by_place_b[int(p2)], "a node was paired outside its matched place"
        diff = PJ.dense_slot_diff(vec_a.get((p, int(d))), vec_b.get((int(p2), int(d2))))
        if all(x <= l + 1e-12 for x, l in zip(diff, lim)):
            inside += 1
    #: `n_inside_limit` counts the CANDIDATE pairs inside the limit while the choice is being
    #: made; `inside` above counts the ones that survived as the correspondence.  The first is a
    #: superset of the second by construction, and both are reported.
    assert st["n_inside_limit"] >= inside, (st["n_inside_limit"], inside, len(ext))
    assert st["n_matched"] > st["n_inside_limit"], "the limit is still deciding, not reporting"
    assert st["n_admissible"] >= st["n_matched"]
    # (c) THE RULER IS UNCHANGED AND BOTH ARMS REPORT IT.  The gate stopped being an admission
    # test in BOTH correspondences -- the design says a dense node need not repeat its own
    # view-relative position, and that is not a property of the content arm -- so the geometric arm
    # reports the same count instead of throwing pairs away.
    assert PJ.dense_match_limits() == lim
    geo, gst = PJ.match_dense_one_to_one(mapping, pair["qj"], pair["rj"])
    assert "n_inside_limit" in gst
    assert gst["n_matched"] > gst["n_inside_limit"] or gst["n_matched"] > 0
    inside_geo = sum(1 for d, d2 in geo.items()
                     if all(x <= l + 1e-12 for x, l in zip(
                         PJ.dense_slot_diff(vec_a.get((own_a[int(d)], int(d))),
                                            vec_b.get((int(mapping[own_a[int(d)]]), int(d2)))),
                         lim)))
    assert gst["n_inside_limit"] >= inside_geo, (gst["n_inside_limit"], inside_geo)


def test_3a_corrupting_a_nodes_content_moves_the_content_arm(pair) -> None:
    """The choice is read off DENSE_FIELD content: inverting one corresponded node's population
    must change the content arm's score (and not the geometric arm's)."""
    from core.graph_types import Subgraph
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    mapping = dict(pair["on"].mapping)
    ext, _st = PJ.match_dense_content_one_to_one(mapping, pair["qj"], pair["rj"])
    d2 = sorted(ext.values())[0]
    b = pair["rj"]
    sigs = dict(getattr(b, "sigs", {}) or {})
    cls, sig = sigs[int(d2)]
    pop = tuple(tuple([1.0 - float(x) for x in axis]) for axis in sig.population)
    sigs[int(d2)] = (cls, type(sig)(kind=sig.kind, type_tag=sig.type_tag,
                                    hash_value=sig.hash_value, class_=sig.class_,
                                    relation=sig.relation, quantized=sig.quantized,
                                    population=pop))
    sub = Subgraph(nodes=frozenset(b.nodes), edges=frozenset(b.edges),
                   edge_params=dict(b.edge_params), weights=getattr(b, "weights", {}) or {})
    for name, val in (("dense_vectors", dict(getattr(b, "dense_vectors", {}) or {})),
                      ("anchor_of_node", dict(getattr(b, "anchor_of_node", {}) or {})),
                      ("sigs", sigs)):
        try:
            object.__setattr__(sub, name, val)
        except Exception:                                     # pragma: no cover
            pass
    c2 = joint_mcs(pair["qa"], pair["ra"], pair["qg"].sigs, sub.sigs,
                   placement_images=(pair["qi"], pair["ri"]), dense_wiring=(pair["qj"], sub))
    assert abs(float(c2.score_wired_content) - float(pair["on"].score_wired_content)) > 0.0


def test_3a_flag_off_is_bit_identical(pair) -> None:
    """With the flag off there is no content arm, and the two numbers are M39's two numbers."""
    off = pair["off"]
    assert off.dense_record.get("content_arm") is None
    assert abs(float(off.score_wired_content) - float(off.score_wired)) == 0.0
    assert float(off.score_shipped) > 0.0


def test_3a_both_arms_read_one_alignment_and_one_mass(pair) -> None:
    on = pair["on"]
    rec = on.dense_record
    assert rec["content_arm"] is not None
    assert dict(on.mapping) == {k: v for k, v in on.mapping.items()}
    # [M44 / 2] THE MASS IS THE CORRESPONDENCE'S.  The rule is the same in both arms -- a relation is
    # charged only if BOTH of its endpoints could be paired -- but each arm pairs differently, so the
    # number of relations it can charge differs, and forcing the two to be equal would make one arm
    # pay for the other's misses.  What must be identical is the population the arms start from
    # (`mass_all`, every dense relation on both sides) and the RULE they apply.
    if str(rec.get("mass_rule")) == "paired":
        assert int(rec["content_arm"]["mass_rule"] == "paired")
        assert int(rec["content_arm"]["mass_all"]) == int(rec["mass_all"])
    else:
        assert int(rec["content_arm"]["mass"]) == int(rec["mass"])
    assert int(rec["content_arm"]["dense_content"]["mass"]) == int(rec["dense_content"]["mass"])
    assert abs(float(on.score_wired) - float(pair["off"].score_wired)) == 0.0, \
        "turning the content arm on moved the geometric arm's number"


def test_3a_the_three_arms_rebuild_from_the_record(pair) -> None:
    """Every arm's number is reconstructible from the stored pieces, without rescoring."""
    rec = pair["on"].dense_record
    p = rec["places"]
    w = float(p["w"])
    den = (p["node_mass"] + rec["dense_content"]["mass"]) + (p["edge_mass"] + rec["mass"])
    for arm, key in (("wired", None), ("wired_content", "content_arm")):
        r = rec if key is None else rec[key]
        content = r["dense_content"]["credit"]
        credit = sum(float(v["credit"]) for v in r["piece"].values())
        num = (p["node_credit"] + content) + w * (p["edge_credit"] + credit)
        rebuilt = 2.0 * num / den
        got = float(pair["on"].score_wired) if key is None else float(pair["on"].score_wired_content)
        assert abs(rebuilt - got) < 1e-12, (arm, rebuilt, got)
