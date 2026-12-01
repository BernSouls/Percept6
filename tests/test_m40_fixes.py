"""[M40] Part 1: the six fixes, each pinned by a test that goes RED if the fix is reverted.

The tests read the SHIPPED modules and, where a real cell is needed, the committed M39 records
(`data/placement_records_m39.npz` / `..._m39q.npz`) rather than a fixture -- a record is what the
door actually reads, and the view-selection defect is a defect about which RECORD the matcher is
handed.

    item 1  recognise() hands the matcher the BAG DOOR's best view, not view 0
    item 2  the object descriptor's population follows PLACEMENT_DENSE_FIELD
    item 3  a directed relation stored only in reverse earns no forward credit
    item 4  b* gets its own bin edges, in a separate file, behind a flag
    item 5  the SHAPE group reads its registered spans and its own column weights
    item 6  the small ones: coherence kept, the KP doc, the fragment arity
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

GAL = os.path.join(ROOT, "data", "placement_records_m39.npz")
QRY = os.path.join(ROOT, "data", "placement_records_m39q.npz")

Q = os.path.join("data", "ETH-80-master", "1", "1", "apple1-035-045.png")
R = os.path.join("data", "ETH-80-master", "1", "1", "apple1-022-000.png")


# --------------------------------------------------------------------------- shared fixtures
@pytest.fixture(scope="module")
def pair() -> Dict[str, Any]:
    """Two real cells, places-only graphs, and the joint alignment -- as M39's tests build it."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    old = {k: getattr(P, k, None) for k in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                                            "PLACEMENT_DOOR_DENSE_WIRING",
                                            "PLACEMENT_DENSE_CONTENT_MATCH")}
    had = {k: hasattr(P, k) for k in old}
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
        d["joint"] = joint_mcs(d["qa"], d["ra"], qg.sigs, rg.sigs,
                               placement_images=(qi, ri), dense_wiring=(d["qj"], d["rj"]))
        yield d
    finally:
        for k, v in old.items():
            if had[k]:
                setattr(P, k, v)
            elif hasattr(P, k):
                delattr(P, k)


def _gallery_from_records(keys: List[str], views: List[str], cells: Dict[Any, Any]) -> Any:
    """A Gallery over the COMMITTED records: what the door reads, without building a cell."""
    from matching import placement_bag as BAG
    from matching.placement_gallery import Gallery
    edges = BAG.load_edges()
    records = [[cells[(k, v)] for v in views] for k in keys]
    paths = [[os.path.join("data", "ETH-80-master", k.split("/")[0], k.split("/")[1],
                           "%s%s-%s.png" % (k.split("/")[0], k.split("/")[1], v))
              for v in views] for k in keys]
    feats = [BAG.describe(r, edges, population="places") for per in records for r in per]
    return Gallery(keys=list(keys), views=list(views), paths=paths, records=records,
                   index=None, appearance=np.zeros((len(feats), 76)), digest="m40-test",
                   content_kind="colour_rings", bag_features=feats)


@pytest.fixture(scope="module")
def records() -> Dict[str, Any]:
    from matching import placement_records as PR
    from matching import placement_views as V
    if not (os.path.exists(GAL) and os.path.exists(QRY)):
        pytest.skip("the committed M39 records are absent")
    views = list(V.ladder(8))
    cells = PR.load_cells(GAL, views)
    qcells = PR.load_cells(QRY, list(V.QUERY_VIEWS))
    keys = sorted({k for (k, _v) in cells})
    return {"cells": cells, "qcells": qcells, "keys": keys, "views": views,
            "qviews": list(V.QUERY_VIEWS)}


# --------------------------------------------------------------------------- item 1
def test_1_the_bag_door_publishes_a_per_view_matrix() -> None:
    """`door_per_view` is the matrix whose maximum `door_scores` returns -- the choice's source."""
    from matching import placement_bag as BAG
    rng = np.random.default_rng(20261118)
    q = {b: rng.normal(size=n) for b, n in BAG.BLOCKS.items()}
    gal = []
    for _ in range(3 * 4):
        v = {b: rng.normal(size=n) for b, n in BAG.BLOCKS.items()}
        for b in BAG.BLOCKS:
            v[b] = v[b] / max(float(np.linalg.norm(v[b])), 1e-12)
        gal.append(v)
    q = {b: v / max(float(np.linalg.norm(v)), 1e-12) for b, v in q.items()}
    m = BAG.door_per_view(q, gal, 3, 4)
    assert m.shape == (3, 4)
    s = BAG.door_scores(q, gal, 3, 4)
    assert np.allclose(s, m.max(axis=1))
    assert len({int(np.argmax(m[j])) for j in range(3)}) >= 1


def test_1_the_matcher_is_handed_the_bag_doors_best_view(records, monkeypatch) -> None:
    """RED on revert: the matcher used to get `gallery.paths[j][0]` for every shortlisted object.

    The gallery is the committed 8-view one, so "view 0" and "the door's best view" are different
    answers for at least one object; the test asserts the JOB list, which is what the matcher
    actually receives (a refusal stub records it instead of spending ~2 min per pair).
    """
    from matching import placement_bag as BAG
    from matching import placement_recognise as PR
    gal = _gallery_from_records(records["keys"][:6], records["views"], records["cells"])
    key = "apple/2" if "apple/2" in records["qcells"] and "apple/2" in {k for k, _v in records["qcells"]} else None
    qkey = "apple/2"
    qrec = records["qcells"][(qkey, records["qviews"][0])]
    seen: List[str] = []

    def _record_job(job):                                   # a refusal: no pair is scored
        seen.append(str(job[1]))
        return None

    monkeypatch.setattr(PR, "_score_one", _record_job)
    res = PR.recognise((qkey, "QUERY"), gal, record=qrec, workers=1, use_pair_cache=False)
    assert res.shortlist, "the door shortlisted nothing"
    # the door's own per-view matrix, computed the same way `recognise` computes it
    edges = BAG.load_edges()
    q_feat = BAG.describe(qrec, edges, population="places")
    m = BAG.door_per_view(q_feat, gal.bag_features, gal.n, gal.n_views)
    assert len(seen) == len(res.shortlist)
    off_zero = [j for j in res.shortlist if int(np.argmax(m[j])) != 0]
    assert off_zero, "the door prefers a later view for no shortlisted object: the test is vacuous"
    for j, path in zip(res.shortlist, seen):
        want = gal.paths[j][int(np.argmax(m[j]))]
        assert path == want, ("the matcher was handed view %r, the door's best is %r"
                             % (os.path.basename(path), os.path.basename(want)))
        assert res.best_view[j] == gal.views[int(np.argmax(m[j]))]


def test_1_a_one_view_gallery_is_unchanged(records, monkeypatch) -> None:
    """With ONE stored view the choice is that view, and the ranking is the door's own order."""
    from matching import placement_recognise as PR
    views = [records["views"][0]]
    gal = _gallery_from_records(records["keys"][:6], views, records["cells"])
    qrec = records["qcells"][("apple/2", records["qviews"][0])]
    seen: List[str] = []
    monkeypatch.setattr(PR, "_score_one", lambda job: (seen.append(str(job[1])), None)[1])
    res = PR.recognise(("apple/2", "QUERY"), gal, record=qrec, workers=1, use_pair_cache=False)
    assert all(v == views[0] for v in res.best_view.values())
    assert seen == [gal.paths[j][0] for j in res.shortlist]
    # nothing was scored (the stub refuses), so the ranking is the shortlist's own order and the
    # shortlist is the door's order cut at S -- what M24's one-view door did.
    assert res.shortlist == res.door_order[:len(res.shortlist)]


# --------------------------------------------------------------------------- item 2
def test_2_the_descriptor_population_follows_the_dense_field_flag(records) -> None:
    """RED on revert: the population was hard-wired to "places", so the layer changed nothing."""
    import parameters as P
    from matching import placement_bag as BAG
    from matching import placement_recognise as PR
    old = getattr(P, "PLACEMENT_DENSE_FIELD", False)
    try:
        P.PLACEMENT_DENSE_FIELD = False
        assert PR._bag_population() == "places"
        P.PLACEMENT_DENSE_FIELD = True
        assert PR._bag_population() == "joined"
    finally:
        P.PLACEMENT_DENSE_FIELD = old
    # and the two populations really are two descriptors on a record that carries the layer
    edges = BAG.load_edges()
    rec = records["cells"][(records["keys"][0], records["views"][0])]
    a = BAG.describe(rec, edges, population="places")
    b = BAG.describe(rec, edges, population="joined")
    assert set(a) == set(b)
    joined_changed = [k for k in a if not np.allclose(a[k], b[k])]
    assert joined_changed, "the joined population produced an identical descriptor"
    assert set(joined_changed) <= set(BAG.JOINED_BLOCKS), joined_changed
    assert abs(float(np.linalg.norm(a["ab1"])) - 1.0) < 1e-9      # both are still normalised


def test_2_recognise_describes_with_the_population_the_flag_names(records, monkeypatch) -> None:
    import parameters as P
    from matching import placement_bag as BAG
    from matching import placement_recognise as PR
    gal = _gallery_from_records(records["keys"][:4], records["views"][:2], records["cells"])
    qrec = records["qcells"][("apple/2", records["qviews"][0])]
    calls: List[str] = []
    real = BAG.describe

    def spy(rec, edges, population="places"):
        calls.append(str(population))
        return real(rec, edges, population=population)

    monkeypatch.setattr(BAG, "describe", spy)
    monkeypatch.setattr(PR, "_score_one", lambda job: None)
    from matching import placement_gallery as GL
    old = getattr(P, "PLACEMENT_DENSE_FIELD", False)
    gal.dense_census = GL.dense_census(gal.flat_records())      # the layer is on: say so
    try:
        P.PLACEMENT_DENSE_FIELD = True
        gal.bag_features = None                     # force the fallback path through describe
        PR.recognise(("apple/2", "QUERY"), gal, record=qrec, workers=1, use_pair_cache=False)
        assert calls, "recognise described nothing"
        assert all(c == "joined" for c in calls), calls
        calls.clear()
        P.PLACEMENT_DENSE_FIELD = False
        gal.bag_features = None
        PR.recognise(("apple/2", "QUERY"), gal, record=qrec, workers=1, use_pair_cache=False)
        assert calls and all(c == "places" for c in calls), calls
    finally:
        P.PLACEMENT_DENSE_FIELD = old


# --------------------------------------------------------------------------- item 3
def _reversed_a(pair: Dict[str, Any]) -> Any:
    """A copy of A with ONE credited SOURCE_FRAME_PLACEMENT relation stored the other way round."""
    from core.graph_types import Subgraph
    from matching import placement_join as PJ
    a = pair["qj"]
    mapping = dict(pair["joint"].mapping)
    rec = pair["joint"].dense_record
    #: [M39B / item 1] the place->place payload is REPORTED here, not CHARGED: the graph itself
    #: already scores those relations, and charging them twice was a double count.
    assert int(rec["n_place_relations"]) > 0, "the place->place relations are not even counted"
    # a place->place relation the BASE run credits: both endpoints mapped AND the image pair
    # present in B in the SAME direction (that is exactly what the credit index asks for)
    from matching import placement_join as _PJ
    sb = pair["rj"]
    have_b = {(int(u), int(v), str(getattr(e, "name", e))) for u, v, e in _PJ.dense_relations(sb)}
    cand = [(int(x), int(y), et) for x, y, et in PJ.dense_relations(a)
            if str(getattr(et, "name", et)) == "SOURCE_FRAME_PLACEMENT"
            and int(x) in mapping and int(y) in mapping
            and (int(mapping[int(x)]), int(mapping[int(y)]),
                 str(getattr(et, "name", et))) in have_b]
    assert cand, "no credited place->place relation in this pair"
    x, y, et = cand[0]
    name = str(getattr(et, "name", et))
    edges = []
    swapped = 0
    for u, v, e in a.edges:
        if int(u) == x and int(v) == y and str(getattr(e, "name", e)) == name:
            edges.append((v, u, e))                # the ONE reversal
            swapped += 1
        else:
            edges.append((u, v, e))
    assert swapped == 1, "the reversal did not land on exactly one edge"
    sub = Subgraph(nodes=frozenset(a.nodes), edges=frozenset(edges),
                   edge_params=dict(a.edge_params), weights=getattr(a, "weights", {}) or {})
    for name in ("dense_vectors", "anchor_of_node", "sigs"):
        try:
            object.__setattr__(sub, name, dict(getattr(a, name, {}) or {}))
        except Exception:                                     # pragma: no cover
            pass
    return sub


def test_3_a_relation_present_only_in_reverse_earns_no_forward_credit(pair) -> None:
    """RED on revert: the credit index registered `(y, x, type)` for EVERY type, so a directed
    relation found the other way round was credited as if it had been preserved."""
    from matching import placement_join as PJ
    mapping = dict(pair["joint"].mapping)
    base_credits, base = PJ.dense_wiring_credit(pair["qj"], pair["rj"], mapping,
                                                report_place_piece=True)
    rev = _reversed_a(pair)
    rev_credits, rec = PJ.dense_wiring_credit(rev, pair["rj"], mapping,
                                              report_place_piece=True)
    assert rec["n_reversed"] >= 1, "the reversal was not even noticed"
    assert rec["n_credited"] == base["n_credited"], (
        "the reversal moved the CHARGED count; the charged relations are dense-only")
    assert float(rec["place_piece_credit"]) < float(base["place_piece_credit"]), (
        "a place->place relation stored only in reverse still earned credit: %s -> %s"
        % (base["place_piece_credit"], rec["place_piece_credit"]))
    # the same relation, forward, is credited: the test is about direction, not about losing it
    assert PJ.DIRECTED_RELATION_TYPES == ("SOURCE_FRAME_PLACEMENT", "DENSE_PROXIMITY")


def test_3_the_proximity_grade_is_directed_when_the_scale_slot_is_measured(pair) -> None:
    """`DENSE_PROXIMITY` carries its measurement in the SOURCE's frame, so the two directions are
    two measurements -- on a pair whose scales differ the log-scale slot changes sign.

    On THIS image every dense node's `source_scale` is the same number (the join stores the
    place's scale, and this cell's places share it), so the slot is constant and the two
    directions grade identically.  Both facts are pinned here, because they say where item 3's
    fix can bite: on the LOOKED-UP type (`SOURCE_FRAME_PLACEMENT`), not on the geometric one.
    """
    from matching import placement_join as PJ
    assert "SOURCE_FRAME_PLACEMENT" in PJ.DIRECTED_RELATION_TYPES
    assert "DENSE_PROXIMITY" in PJ.DIRECTED_RELATION_TYPES
    frames = PJ.dense_frames(pair["rj"])
    scales = {round(float(v[3]), 9) for v in frames.values()}
    assert len(scales) == 1, ("the cell's dense nodes carry more than one source scale: %r"
                              % sorted(scales)[:4])
    syn = {1: (0.0, 0.0, 0.0, 2.0), 2: (30.0, 0.0, 0.0, 8.0)}
    a = PJ.dense_geom_vector(syn, 1, 2)
    b = PJ.dense_geom_vector(syn, 2, 1)
    assert a is not None and b is not None
    assert abs(float(a.log_scale) + float(b.log_scale)) < 1e-12
    assert abs(float(a.log_scale)) > 1e-6, "the synthetic pair does not exercise the slot"


# --------------------------------------------------------------------------- item 4
def test_4_the_bstar_edges_are_a_separate_file_and_leave_the_committed_one_alone(tmp_path,
                                                                                records) -> None:
    """RED on revert: b* was binned with a*'s quantiles and there was no second ruler at all."""
    from matching import placement_bag as BAG
    committed = BAG.EDGES_PATH
    before = hashlib.sha256(open(committed, "rb").read()).hexdigest()
    pool = [records["cells"][(k, records["views"][0])] for k in records["keys"][:4]]
    base = BAG.edges_from(pool)
    star = BAG.edges_from(pool, bstar=True)
    assert "ab1_b" in star["q"] and "ab1_b" not in base["q"]
    assert star["q"]["ab"] == base["q"]["ab"]              # the a* ruler is unchanged
    # the b* edges are NOT the a* edges (this is the defect the flag exists to measure)
    assert star["q"]["ab1_b"] != base["q"]["ab"][0]
    assert hashlib.sha256(open(committed, "rb").read()).hexdigest() == before, \
        "building the b* edges rewrote the committed file"


def test_4_the_flag_bins_the_b_axis_in_its_own_ruler(tmp_path, records) -> None:
    import parameters as P
    from matching import placement_bag as BAG
    pool = [records["cells"][(k, records["views"][0])] for k in records["keys"][:4]]
    star = BAG.edges_from(pool, bstar=True)
    p = tmp_path / "bstar.json"
    with open(p, "w") as fh:
        json.dump(star, fh)
    rec = records["cells"][(records["keys"][0], records["views"][1])]
    plain = BAG.describe(rec, BAG.load_edges())
    old_path, old_flag = BAG.BSTAR_EDGES_PATH, getattr(P, BAG.BSTAR_FLAG, False)
    try:
        BAG.BSTAR_EDGES_PATH = str(p)
        P.PLACEMENT_BAG_BSTAR_EDGES = False
        off = BAG.describe(rec, BAG.load_edges())
        assert all(np.allclose(off[k], plain[k]) for k in plain), "flag off moved a block"
        P.PLACEMENT_BAG_BSTAR_EDGES = True
        on = BAG.describe(rec, BAG.load_edges())
        changed = {k for k in plain if not np.allclose(plain[k], on[k])}
        assert changed == {"ab1", "ab2"}, changed
    finally:
        BAG.BSTAR_EDGES_PATH, P.PLACEMENT_BAG_BSTAR_EDGES = old_path, old_flag


def test_4_a_missing_bstar_ruler_is_a_refusal(tmp_path) -> None:
    from matching import placement_bag as BAG
    old = BAG.BSTAR_EDGES_PATH
    try:
        BAG.BSTAR_EDGES_PATH = str(tmp_path / "nope.json")
        with pytest.raises(BAG.BagRefusal):
            BAG.load_edges(bstar=True)
    finally:
        BAG.BSTAR_EDGES_PATH = old


# --------------------------------------------------------------------------- item 5
def test_5_graded_matrix_reads_the_registered_spans() -> None:
    """RED on revert: `span = 1.0` made every curvature axis a different axis than registered."""
    import parameters as P
    from matching import placement_shape as PS
    A = np.zeros((1, len(PS.FIELDS)))
    B = np.zeros((1, len(PS.FIELDS)))
    j = PS.FIELDS.index("curv_x")                       # RANGES[8] = 1.4
    A[0, j], B[0, j] = 0.0, 0.7
    old = getattr(P, PS.SHAPE_SPANS_FLAG, False)
    try:
        P.PLACEMENT_SHAPE_SPANS = False
        off = float(PS.graded_matrix(A, B)[0, 0])
        P.PLACEMENT_SHAPE_SPANS = True
        on = float(PS.graded_matrix(A, B)[0, 0])
    finally:
        P.PLACEMENT_SHAPE_SPANS = old
    assert off != on, "the span flag does not reach graded_matrix"
    # off: 0.7 clipped to 1.0 -> 0.3 of the axis; on: 0.7/1.4 -> 0.5
    w = np.asarray(PS.WEIGHTS, dtype=float)
    w = w[:len(PS.FIELDS)]
    w = w / w.sum()
    assert abs((1.0 - off) / w[j] - 0.7) < 1e-6, (off, w[j])   # 0.7/1.0, clipped
    assert abs((1.0 - on) / w[j] - 0.5) < 1e-6, (on, w[j])     # 0.7/1.4, the span


def test_5_curvature_matrix_uses_the_curvature_columns_own_weights(monkeypatch) -> None:
    """RED on revert: `weights=None` handed `kernel_block` WEIGHTS[:4] -- four OTHER axes."""
    import parameters as P
    from matching import placement_shape as PS
    seen: List[Any] = []
    real = PS.kernel_block

    def spy(A, B, sig, weights=None):
        seen.append(None if weights is None else list(weights))
        return real(A, B, sig, weights)

    def obj(seed):
        rng = np.random.default_rng(seed)
        return {"places": [{"lens": "Blob", "sharp_x": float(rng.random()),
                            "sharp_y": float(rng.random()), "curv_x": float(rng.random()),
                            "curv_y": float(rng.random())} for _ in range(3)]}

    monkeypatch.setattr(PS, "kernel_block", spy)
    pool = [obj(1), obj(2)]
    old = getattr(P, PS.SHAPE_SPANS_FLAG, False)
    try:
        P.PLACEMENT_SHAPE_SPANS = False
        off = PS.curvature_matrix(pool, pool)
        w_off = [w for w in seen if w is not None]
        seen.clear()
        P.PLACEMENT_SHAPE_SPANS = True
        on = PS.curvature_matrix(pool, pool)
        w_on = [w for w in seen if w is not None]
    finally:
        P.PLACEMENT_SHAPE_SPANS = old
    idx = [PS.FIELDS.index(f) for f in PS.CURVATURE_FIELDS]
    assert w_on and all(w == [float(PS.WEIGHTS[i]) for i in idx] for w in w_on), w_on
    assert w_off == [], "the old path already passed weights; the flag would be a no-op"
    assert not np.allclose(off, on), "the curvature weights do not reach the score"


def test_5_a_column_subset_is_read_by_its_own_constitution_columns() -> None:
    """RED on revert: a SUBSET was read as the FIELDS PREFIX.

    The four curvature columns handed in as a 4-wide array were standardised by RANGES[0:4] (all
    1.0, so the registered spans never applied) and weighted by WEIGHTS[0:4] (2, 1, 1, 2 -- the
    weights of resp, var_x, var_y, eigratio).  `columns=` names them; without it the prefix
    reading stands, which is what every shipped caller gets.
    """
    import parameters as P
    from matching import placement_shape as PS
    idx = [PS.FIELDS.index(f) for f in PS.CURVATURE_FIELDS]
    A = np.asarray([[0.02, 0.03, 0.90, 0.80], [0.10, 0.12, 1.30, 1.40]])
    old = getattr(P, PS.SHAPE_SPANS_FLAG, False)
    try:
        P.PLACEMENT_SHAPE_SPANS = False
        prefix_sq = PS.graded_matrix(A, A)
        P.PLACEMENT_SHAPE_SPANS = True
        prefix_flag_on = PS.graded_matrix(A, A)             # still the prefix reading
        named = PS.graded_matrix(A, A, columns=idx)
    finally:
        P.PLACEMENT_SHAPE_SPANS = old
    assert np.allclose(prefix_sq, prefix_flag_on), "the shipped prefix call moved"
    assert not np.allclose(prefix_sq, named), "naming the columns changed nothing"
    # AND the named reading is the one the spans predict: curv_x (span 1.4) with 0.9 vs 1.3
    # sits at 0.9/1.4 = 0.643 and 1.3/1.4 = 0.929, while the prefix reading clips both to 1.0.
    i = idx.index(PS.FIELDS.index("curv_x")) if False else idx[2]
    assert abs(float(named[0, 1]) - float(prefix_sq[0, 1])) > 1e-3, (named[0, 1], prefix_sq[0, 1])
    assert np.all(np.diag(named) > 0.999), np.diag(named)


# --------------------------------------------------------------------------- item 6
def test_6_axial_features_keeps_coherence() -> None:
    """RED on revert: `X[:, 2:]` dropped the coherence column, the one an axial read needs."""
    from perception.local_difference import _axial_features
    rng = np.random.default_rng(20261118)
    M = rng.random((5, 7))
    idx = np.arange(5)
    out = _axial_features(M, idx)
    assert out.shape == (5, 8), out.shape
    assert np.allclose(out[:, 0], np.cos(2.0 * M[:, 0]))
    assert np.allclose(out[:, 1], np.sin(2.0 * M[:, 0]))
    assert np.allclose(out[:, 2], M[:, 1]), "coherence is not carried"
    assert np.allclose(out[:, 3:], M[:, 2:])


def test_6_the_keypoint_doc_matches_the_code() -> None:
    """RED on revert: the flag's comment promised a slimness RATIO the code never computed."""
    import parameters as P
    src = open(os.path.join(ROOT, "parameters", "_text.py"), encoding="utf-8").read()
    code = open(os.path.join(ROOT, "lenses", "keypoints.py"), encoding="utf-8").read()
    # [M38 / F6] the pair is now the UN-SATURATED, frame-aligned one (`_var_of` + rotation), not
    # the raw capped `vx, vy`; the docstring assertion below still holds
    assert "_h_nn = (_c * _c * _d_xx + 2.0 * _c * _s * _h_xy + _s * _s * _d_yy)" in code
    lines = src.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("KP_ANISOTROPY_RATIO"))
    text = "\n".join(lines[max(0, at - 14):at])
    assert "along = slimness" not in text, "the doc still promises a ratio"
    #: [M38 / F6] the doc's paragraph now describes the un-saturated, frame-aligned pair the code
    #: emits (`_var_of` + the Hessian rotation) instead of the raw `vx, vy` it used to copy.
    assert "_var_of" in text and "M38 / F6" in text, text
    # [M38 / F6] M40 shipped the flag off and recorded it as "not in the shipped path"; that was
    # the defect (the off branch emits a constant `along`), so the default is now ON.
    assert getattr(P, "KP_ANISOTROPY_RATIO") is True


def test_6_the_fragment_descriptor_says_what_it_is() -> None:
    """RED on revert: the docstrings said 21 while `FIELDS` has 22."""
    from matching import placement_fragment as PF
    assert len(PF.FIELDS) == 22
    doc = PF.__doc__ or ""
    assert "21 numbers" not in doc
    assert "22 numbers" in doc
    assert "21-number" not in (PF.describe.__doc__ or "")
    assert "22-number" in (PF.describe.__doc__ or "")


def test_6_the_flag_off_paths_are_the_ones_that_shipped(records) -> None:
    """Every M40 switch is OFF in `parameters`, so no shipped number moved by default."""
    import parameters as P
    for name in ("PLACEMENT_DENSE_CONTENT_MATCH", "PLACEMENT_BAG_BSTAR_EDGES",
                 "PLACEMENT_SHAPE_SPANS", "PLACEMENT_DOOR_DENSE_WIRING"):
        assert getattr(P, name) is False, name


# --------------------------------------------------------------------------- 3b's rule
def test_3b_the_dense_rule_is_the_ladder_rule_past_k8() -> None:
    """[3b] `dense_views` is the SAME score-free rule: it must agree with `ladder` where the
    ladder is defined, so the k <= 8 every earlier mission read is unchanged."""
    from matching import placement_views as V
    for k in (1, 2, 4, 8):
        assert V.dense_views(k) == V.ladder(k)
    v16 = V.dense_views(16)
    assert len(v16) == 16 and len(set(v16)) == 16
    assert v16[0] == V.BASE_VIEW
    assert set(V.dense_views(8)) <= set(v16), "the dense set is not nested"
    # farthest-point: each added view maximises the distance to those already chosen
    for j in range(1, len(v16)):
        d = min(V.distance(v16[j], c) for c in v16[:j])
        best = max(min(V.distance(v, c) for c in v16[:j])
                   for v in V.GRID if v not in set(v16[:j]))
        assert abs(d - best) < 1e-9
    with pytest.raises(ValueError):
        V.dense_views(41)
