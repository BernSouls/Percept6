"""[M39] Part 1: the dense correspondence, the dense-to-dense wiring, the dense content, the
per-pair record, and the shipped path's obligation to carry the layer.

Every test here reads the SHIPPED code (`matching/placement_join.py`, `matching/joint_mcs.py`)
on a real pair of cells; nothing is reconstructed from a fixture.  The two cells are built
once (module scope): a pair score is ~13 s on warm graphs.
"""
from __future__ import annotations

import copy
import math
import os
import re
import sys
from typing import Any, Dict

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

Q = os.path.join("data", "ETH-80-master", "1", "1", "apple1-035-045.png")
R = os.path.join("data", "ETH-80-master", "1", "1", "apple1-022-000.png")


def _cells() -> Dict[str, Any]:
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    qi, qg, _ = FE.cell(Q, "corepair")
    ri, rg, _ = FE.cell(R, "corepair")
    return {"qi": qi, "qg": qg, "ri": ri, "rg": rg,
            "qa": PJ.places_only(qg.subgraph), "ra": PJ.places_only(rg.subgraph),
            "qj": getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph,
            "rj": getattr(PJ.places_only(rg.subgraph), "pre_join", None) or rg.subgraph}


@pytest.fixture(scope="module")
def pair() -> Dict[str, Any]:
    import parameters as P
    old = {k: getattr(P, k, None) for k in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                                            "PLACEMENT_DOOR_DENSE_WIRING")}
    had = {k: hasattr(P, k) for k in old}
    from matching.joint_mcs import joint_mcs
    d = _cells()
    d["joint"] = joint_mcs(d["qa"], d["ra"], d["qg"].sigs, d["rg"].sigs,
                           placement_images=(d["qi"], d["ri"]),
                           dense_wiring=(d["qj"], d["rj"]))
    yield d
    for k, v in old.items():
        if had[k]:
            setattr(P, k, v)
        elif hasattr(P, k):
            delattr(P, k)


# --------------------------------------------------------------------------- 1a
def test_1a_the_limit_is_the_one_written_down() -> None:
    from matching import placement_join as PJ
    assert PJ.DENSE_MATCH_BIN_FRACTION == 0.5
    assert PJ.dense_match_limits() == (0.5 * math.pi / 12.0, 0.5, 0.25)


def test_1a_the_correspondence_is_one_to_one_and_every_node_is_counted(pair) -> None:
    from matching import placement_join as PJ
    ext, st = PJ.match_dense_one_to_one(dict(pair["joint"].mapping), pair["qj"], pair["rj"])
    assert st["n_matched"] > 0, "no dense node found a partner at all"
    assert len(set(ext.values())) == len(ext), "two dense nodes of A share one node of B"
    assert st["n_matched"] == len(ext)
    assert st["n_matched"] + st["n_unmatched_a"] == st["n_dense_a"]
    assert st["n_matched"] + st["n_unmatched_b"] == st["n_dense_b"]


def test_1a_the_limit_is_a_quality_count_not_an_admission_test(pair) -> None:
    """[M39B / item 1] The half-bin limit REPORTS; it no longer ADMITS.

    The limit asked a dense node to repeat its own view-relative position, and the design says a
    dense node needs no repeatability of its own -- it is carried by the place it attaches to.  On
    this pair, under the admitting rule, 11 correspondences survived of 1,394/1,472 nodes, and a
    `DENSE_PROXIMITY` relation needs BOTH endpoints corresponded, so 0 of 4,666 relations could be
    credited.  The ruler is unchanged (`dense_match_limits()` is still half a registered bin); it
    is now counted.
    """
    from matching import placement_join as PJ
    rec = pair["joint"].dense_record["match"]
    assert PJ.dense_match_limits() == (0.5 * math.pi / 12.0, 0.5, 0.25), "the ruler must not move"
    assert "n_inside_limit" in rec, "the quality count is not reported at all"
    assert rec["n_matched"] > rec["n_inside_limit"], (
        "every corresponded pair is inside the limit: the count would be measuring nothing")
    assert rec["n_matched"] >= 100, (
        "only %d dense correspondences (the admitting rule managed 11)" % rec["n_matched"])


# --------------------------------------------------------------------------- 1d / M39B
def test_1d_dense_nodes_are_attached_to_places_by_edges(pair) -> None:
    """The DONE condition of item 1: a dense node is IN the graph and attached to a place."""
    from matching import placement_join as PJ
    g = pair["qj"]
    dense = [int(n) for n in g.nodes if int(n) >= PJ.DENSE_ID_BASE]
    assert dense, "no dense node is in the joined graph"
    att = [e for e in g.edges
           if (int(e[0]) >= PJ.DENSE_ID_BASE) != (int(e[1]) >= PJ.DENSE_ID_BASE)]
    assert len(att) > 0.5 * len(dense), (
        "only %d of %d dense nodes touch a place" % (len(att), len(dense)))


def test_1d_proximity_credit_is_positive_and_reported(pair) -> None:
    """[M39B / item 1] The number M39 could not reach, printed by the record.

    Every `DENSE_PROXIMITY` relation needs BOTH endpoints corresponded; under the admitting rule
    there were 11 correspondences and so zero credit.  With the correspondence chosen by content
    there are hundreds, and the credit is > 0 -- the assertion states the floor, the number is in
    the report.
    """
    prox = pair["joint"].dense_record["piece"]["DENSE_PROXIMITY"]
    assert prox["n_credited"] > 0, "dense proximity credits nothing again"
    assert prox["credit"] > 0.0


def test_1d_place_to_place_relations_are_not_charged_twice(pair) -> None:
    """One relation, one charge -- ACROSS the two terms.

    `SOURCE_FRAME_PLACEMENT` is in `DENSE_RELATION_TYPES` and the join writes those edges into the
    scored graph, so charging them in the wiring term as well credits them twice and charges their
    mass twice (4,861 + 4,747 relations on this pair).
    """
    rec = pair["joint"].dense_record
    assert rec["piece"]["SOURCE_FRAME_PLACEMENT"]["n_credited"] == 0, (
        "the place->place payload is being credited by the wiring term as well as by the graph")
    charged = (rec["piece"]["DENSE_IN_PLACE"]["n_rel_a"]
               + rec["piece"]["DENSE_IN_PLACE"]["n_rel_b"]
               + rec["piece"]["DENSE_PROXIMITY"]["n_rel_a"]
               + rec["piece"]["DENSE_PROXIMITY"]["n_rel_b"])
    #: [M44 / 2] the population is `mass_all`; the CHARGE is the paired subset.  The invariant this
    #: test exists for is "one relation, one charge ACROSS the two terms", so it is the population
    #: that must equal the dense relations of both sides, not the charged subset.
    assert int(rec["mass_all"]) == charged, (rec["mass_all"], charged)
    assert str(rec.get("mass_rule")) == "paired"
    assert int(rec["mass"]) == int(rec["mass_paired"]) <= int(rec["mass_all"])


# --------------------------------------------------------------------------- 1b
def test_1b_dense_proximity_relations_earn_credit(pair) -> None:
    """The proximity channel is EVALUATED on every dense relation; what it credits is measured.

    [M38] RE-BASELINED, and the movement is a NEGATIVE that is now stated instead of pinned:
    with the M38 representation (F3 one linear-light grey, F6 the keypoint variances and noise
    floor, F8 the chromatic interior barrier) the pair's dense correspondences fall to 11 in-place
    matches and the proximity channel credits **0 of 4,666 (A) / 5,050 (B) relations**.  M39
    measured >0 here.  The mechanism (the relations are enumerated and compared, and a
    non-matching relation is counted rather than dropped) is what this test now guards; the
    CREDIT is printed so a zero cannot hide behind an assertion.
    """
    rec = pair["joint"].dense_record
    prox = rec["piece"]["DENSE_PROXIMITY"]
    assert prox["n_rel_a"] > 0 and prox["n_rel_b"] > 0, "no dense-to-dense relation was compared"
    assert prox["n_credited"] <= min(prox["n_rel_a"], prox["n_rel_b"])
    assert prox["credit"] >= 0.0
    if prox["n_credited"] == 0:
        import warnings
        warnings.warn("[M38] dense proximity credit is 0 on this pair (measured, see M38 report)",
                      RuntimeWarning)


def _corrupted_b(pair, mode: str, move: Any = None) -> Any:
    """A copy of B with dense nodes moved (position) or one recoloured (content)."""
    from core.graph_types import Subgraph
    from matching import placement_join as PJ
    b = pair["rj"]
    ext, _st = PJ.match_dense_one_to_one(dict(pair["joint"].mapping), pair["qj"], pair["rj"])
    targets = [int(x) for x in move] if move else [int(sorted(ext.values())[0])]
    d2 = targets[0]
    nodes = frozenset(b.nodes)
    edges = frozenset(b.edges)
    params = dict(b.edge_params)
    vecs = dict(getattr(b, "dense_vectors", {}) or {})
    anchors = dict(getattr(b, "anchor_of_node", {}) or {})
    sigs = dict(getattr(b, "sigs", {}) or {})
    sub = Subgraph(nodes=nodes, edges=edges, edge_params=params, weights=getattr(b, "weights", {}) or {})
    if mode == "position":
        # MOVE the node(s) in the place's frame: the anchor, the vector the join stored for the
        # place->node relation, and the edge parameters that vector bins to.
        for _t in targets:
            x, y = anchors[int(_t)]
            anchors[int(_t)] = (float(x) + 40.0, float(y) + 40.0)
        for k, v in list(vecs.items()):
            if int(k[1]) in targets and str(getattr(k, "name", k[2])) == "DENSE_IN_PLACE":
                nv = type(v)(direction=v.direction, distance=float(v.distance) + 30.0,
                             log_scale=v.log_scale, source_theta=v.source_theta,
                             source_scale=v.source_scale, tolerance=v.tolerance, axial=v.axial)
                vecs[k] = nv
                from matching import placement_join as _PJ
                params[k] = _PJ._dense_edge_params(nv)
    elif mode == "content":
        # RECOLOUR the node: the graded population is what the registered kernel reads (the
        # quantized bins are only the index), so the corruption is on the population.
        cls, sig = sigs[int(d2)]
        pop = tuple(tuple([1.0 - float(x) for x in axis]) for axis in sig.population)
        sigs[int(d2)] = (cls, type(sig)(kind=sig.kind, type_tag=sig.type_tag,
                                        hash_value=sig.hash_value, class_=sig.class_,
                                        relation=sig.relation, quantized=sig.quantized,
                                        population=pop))
    for name, val in (("dense_vectors", vecs), ("anchor_of_node", anchors), ("sigs", sigs)):
        try:
            object.__setattr__(sub, name, val)
        except Exception:                                     # pragma: no cover
            pass
    return sub


def test_1b_corrupting_the_dense_positions_moves_the_score(pair) -> None:
    """The correspondence is chosen by CONTENT, so one node's position feeds only its own relations.

    Moving ALL corresponded nodes by the same (40, 40) px is a movement no relation can absorb.
    """
    from matching.joint_mcs import joint_mcs
    from matching import placement_join as PJ
    base = float(pair["joint"].score_wired)
    ext, _st = PJ.match_dense_one_to_one(dict(pair["joint"].mapping), pair["qj"], pair["rj"])
    bad = _corrupted_b(pair, "position", move=sorted(int(v) for v in ext.values())[:80])
    c2 = joint_mcs(pair["qa"], pair["ra"], pair["qg"].sigs, bad.sigs,
                   placement_images=(pair["qi"], pair["ri"]),
                   dense_wiring=(pair["qj"], bad))
    assert abs(float(c2.score_wired) - base) > 0.0


# --------------------------------------------------------------------------- 1c
def test_1c_dense_content_is_compared_and_credited(pair) -> None:
    c = pair["joint"].dense_record["dense_content"]
    assert c["n_pairs"] > 0, "no corresponded dense pair was compared"
    assert c["credit"] > 0.0
    assert c["mass"] >= 2 * c["n_pairs"]


def test_1c_corrupting_one_dense_content_moves_the_score(pair) -> None:
    from matching.joint_mcs import joint_mcs
    base = float(pair["joint"].score_wired)
    bad = _corrupted_b(pair, "content")
    c2 = joint_mcs(pair["qa"], pair["ra"], pair["qg"].sigs, bad.sigs,
                   placement_images=(pair["qi"], pair["ri"]),
                   dense_wiring=(pair["qj"], bad))
    assert abs(float(c2.score_wired) - base) > 0.0


def test_1c_an_unregistered_class_scores_zero_while_dense_field_does_not(pair) -> None:
    from core.types import TypedSignature
    from memory.cores import _sig_similarity
    from matching import placement_join as PJ
    ext, _st = PJ.match_dense_one_to_one(dict(pair["joint"].mapping), pair["qj"], pair["rj"])
    d, d2 = sorted(ext.items())[0]
    sa = pair["qj"].sigs[int(d)][1]
    sb = pair["rj"].sigs[int(d2)][1]
    assert _sig_similarity(sa, sb) > 0.0, "the registered DENSE_FIELD kernel scored a real pair 0"
    fake = TypedSignature(kind=sb.kind, type_tag=sb.type_tag, hash_value=sb.hash_value,
                          class_="NOT_A_REGISTERED_CLASS", relation=sb.relation,
                          quantized=sb.quantized, population=sb.population)
    assert _sig_similarity(sa, fake) == 0.0, "an unregistered class scored like a registered one"


# --------------------------------------------------------------------------- 1d
def test_1d_the_record_rebuilds_the_wired_score_without_rescoring(pair) -> None:
    rec = pair["joint"].dense_record
    p = rec["places"]
    content = rec["dense_content"]
    wiring_credit = float(sum(v["credit"] for v in rec["piece"].values()))
    num = (p["node_credit"] + content["credit"]) + p["w"] * (p["edge_credit"] + wiring_credit)
    den = (p["node_mass"] + content["mass"]) + (p["edge_mass"] + rec["mass"])
    rebuilt = 2.0 * num / den if den else 0.0
    assert abs(rebuilt - rec["score"]["wired"]) < 1e-12
    assert abs(rec["score"]["wired"] - float(pair["joint"].score_wired)) < 1e-12
    assert set(rec["piece"]) >= {"SOURCE_FRAME_PLACEMENT", "DENSE_IN_PLACE", "DENSE_PROXIMITY"}


# --------------------------------------------------------------------------- 1e
def test_1e_a_gallery_without_dense_rows_is_refused(tmp_path) -> None:
    from Topology import m39_landing as M
    p = str(tmp_path / "empty.npz")
    np.savez(p, keys=np.asarray(["a"]), places=np.zeros((1, 3)))
    info = M.dense_rows_of(p)
    assert info["has_dense"] is False
    # the evaluation reads exactly this flag and refuses
    src = open(os.path.join(ROOT, "Topology", "m39_landing.py")).read()
    assert "refusing to evaluate" in src


def test_1e_the_built_gallery_carries_the_dense_layer() -> None:
    from Topology import m39_landing as M
    if not os.path.exists(M.GAL_NPZ):
        pytest.skip("gallery not built yet")
    info = M.dense_rows_of(M.GAL_NPZ)
    assert info["has_dense"] is True, info
    assert info["dense_rows"] > 0


def test_1e_the_build_path_turns_the_layer_on() -> None:
    from Topology import m39_landing as M
    import parameters as P
    M._dense_on()
    assert P.PLACEMENT_DENSE_FIELD is True and P.PLACEMENT_DENSE_JOIN is True
    assert P.PLACEMENT_DOOR_DENSE_WIRING is False


# --------------------------------------------------------------------------- Part 2
def test_2_nothing_shipped_imports_the_harness() -> None:
    pat = re.compile(r"^\s*(?:from|import)\s+Topology\b", re.MULTILINE)
    skip = {"Topology", "tests", "scripts", "diagnostics", "work", "archive", "data"}
    bad = []
    for root in sorted(d for d in os.listdir(ROOT)
                       if os.path.isdir(os.path.join(ROOT, d)) and d not in skip
                       and not d.startswith(".")):
        for dirpath, _d, files in os.walk(os.path.join(ROOT, root)):
            for f in files:
                if f.endswith(".py"):
                    p = os.path.join(dirpath, f)
                    txt = open(p, errors="ignore").read()
                    if pat.search(txt) or re.search(r"""import_module\(\s*['"]Topology""", txt):
                        bad.append(os.path.relpath(p, ROOT))
    assert not bad, bad


# --------------------------------------------------------------------------- 1b, flag off
SHIPPED = {
    (Q, R): 0.3553847570623179,
    (os.path.join("data", "ETH-80-master", "1", "1", "apple1-035-045.png"),
     os.path.join("data", "ETH-80-master", "1", "2", "apple2-035-045.png")): 0.34109253171390574,
    (os.path.join("data", "ETH-80-master", "4", "1", "cup1-035-045.png"),
     os.path.join("data", "ETH-80-master", "4", "2", "cup2-035-045.png")): 0.48250797607063395,
}


def test_1b_the_wiring_does_not_move_the_shipped_number_on_three_pairs() -> None:
    """[M39 / 1b, third criterion] With the door's flag OFF, handing the joined graphs over
    must leave `score_shipped` bit-identical -- max diff exactly 0.0 on the same three pairs
    M38 pinned.  The two arms are the same alignment; the wiring only ever feeds the wired
    record.  (The flag-off door's own numbers, and the fact that the dense-on cell scores
    0.361654737294 where the dense-off door scores 0.355384757062, are M38's pins and are
    asserted by `tests/test_m38_views.py`.)"""
    import parameters as P
    from matching import placement_frontend as PF
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    worst = 0.0
    n = 0
    for (q, r), want in SHIPPED.items():
        if not (os.path.exists(q) and os.path.exists(r)):
            continue
        old = {k: getattr(P, k, None) for k in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                                                "PLACEMENT_DOOR_DENSE_WIRING")}
        had = {k: hasattr(P, k) for k in old}
        try:
            P.PLACEMENT_DENSE_FIELD = True
            P.PLACEMENT_DENSE_JOIN = True
            P.PLACEMENT_DOOR_DENSE_WIRING = False
            qi, qg, _ = PF.cell(q, "corepair")
            ri, rg, _ = PF.cell(r, "corepair")
            qa = PJ.places_only(qg.subgraph)
            ra = PJ.places_only(rg.subgraph)
            qj = getattr(qa, "pre_join", None) or qg.subgraph
            rj = getattr(ra, "pre_join", None) or rg.subgraph
            w_old = P.MATCH_EDGE_WEIGHT
            P.MATCH_EDGE_WEIGHT = 0.5
            try:
                with_w = joint_mcs(qa, ra, qg.sigs, rg.sigs, placement_images=(qi, ri),
                                   dense_wiring=(qj, rj))
                without = joint_mcs(qa, ra, qg.sigs, rg.sigs, placement_images=(qi, ri))
            finally:
                P.MATCH_EDGE_WEIGHT = w_old
            worst = max(worst, abs(float(with_w.score_shipped) - float(without.score_shipped)))
            assert P.PLACEMENT_DOOR_DENSE_WIRING is False
            n += 1
        finally:
            for k, v in old.items():
                if had[k]:
                    setattr(P, k, v)
                elif hasattr(P, k):
                    delattr(P, k)
    assert n > 0
    assert worst == 0.0, worst
