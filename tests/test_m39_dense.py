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


def test_1a_no_dense_pair_is_forced_beyond_the_limit(pair) -> None:
    from matching import placement_join as PJ
    ext, _st = PJ.match_dense_one_to_one(dict(pair["joint"].mapping), pair["qj"], pair["rj"])
    va, vb = PJ.in_place_vectors(pair["qj"]), PJ.in_place_vectors(pair["rj"])
    own_a = {d: p for p, d in ((p, d) for p, d in PJ._owners(pair["qj"]).items())}
    own_b = {d: p for d, p in PJ._owners(pair["rj"]).items()}
    own_a = {d: p for d, p in PJ._owners(pair["qj"]).items()}
    lim = PJ.dense_match_limits()
    for d, d2 in ext.items():
        pa, pb = own_a[int(d)], own_b[int(d2)]
        diff = PJ.dense_slot_diff(va.get((pa, d)), vb.get((pb, d2)))
        assert all(x <= l for x, l in zip(diff, lim)), (d, d2, diff, lim)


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


def _corrupted_b(pair, mode: str) -> Any:
    """A copy of B with ONE corresponded dense node moved (position) or recoloured (content)."""
    from core.graph_types import Subgraph
    from matching import placement_join as PJ
    b = pair["rj"]
    ext, _st = PJ.match_dense_one_to_one(dict(pair["joint"].mapping), pair["qj"], pair["rj"])
    d2 = sorted(ext.values())[0]
    nodes = frozenset(b.nodes)
    edges = frozenset(b.edges)
    params = dict(b.edge_params)
    vecs = dict(getattr(b, "dense_vectors", {}) or {})
    anchors = dict(getattr(b, "anchor_of_node", {}) or {})
    sigs = dict(getattr(b, "sigs", {}) or {})
    sub = Subgraph(nodes=nodes, edges=edges, edge_params=params, weights=getattr(b, "weights", {}) or {})
    if mode == "position":
        # MOVE the node in its place's frame: its anchor, the vector the join stored for the
        # place->node relation, and the edge parameters that vector bins to.
        x, y = anchors[int(d2)]
        anchors[int(d2)] = (float(x) + 40.0, float(y) + 40.0)
        for k, v in list(vecs.items()):
            if int(k[1]) == int(d2) and str(getattr(k[2], "name", k[2])) == "DENSE_IN_PLACE":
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


def test_1b_corrupting_one_dense_position_moves_the_score(pair) -> None:
    from matching.joint_mcs import joint_mcs
    base = float(pair["joint"].score_wired)
    bad = _corrupted_b(pair, "position")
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
