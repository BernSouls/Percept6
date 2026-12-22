"""[M70 v2.3] Synthetic unit/E2E tests for Blocks A-H (no ETH-80 needed)."""
from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                             # noqa: E402
from matching.m70 import CHANNELS, contracts as C                  # noqa: E402
from matching.m70 import calibration as CAL                        # noqa: E402
from matching.m70 import correspondence as COR                     # noqa: E402
from work.tools import m70_fusion as FU                              # noqa: E402
from matching.m70 import variable_similarity as VS                 # noqa: E402


@pytest.fixture(autouse=True)
def _m70_on():
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


# ---------------------------------------------------------------- helpers
def _readouts(pid: str, rng=None):
    d = C.READOUT_DIMS
    vals = ({ch: tuple(float(x) for x in rng.normal(size=d[ch]))
             for ch in CHANNELS} if rng is not None else
            {ch: tuple(0.1 for _ in range(d[ch])) for ch in CHANNELS})
    return C.PlaceReadouts(place_id=pid, boundary=vals["BOUNDARY"],
                           colour=vals["COLOUR"], surface=vals["SURFACE"],
                           structure=vals["STRUCTURE"])


def _place(pid: str, x: float, y: float, view_id="o/1:0", object_id="o/1"):
    return C.Place(place_id=pid, view_id=view_id, object_id=object_id,
                   landmark="sample", anchor=(x, y), centroid=(50.0, 50.0),
                   extent=100.0, frame_angle=0.0,
                   r_norm=math.hypot(x - 50.0, y - 50.0) / 100.0,
                   theta=math.atan2(y - 50.0, x - 50.0) % (2 * math.pi),
                   curvature_norm=0.0, n_rings=3, n_sectors=8)


def _reid(r, pid):
    return C.PlaceReadouts(place_id=pid, boundary=r.boundary,
                           colour=r.colour, surface=r.surface,
                           structure=r.structure)


def _map(view_id="o/1:0", object_id="o/1", n=6, seed=0, offset=(0.0, 0.0),
         reads=None):
    rng = np.random.default_rng(seed)
    places, rs = [], []
    for k in range(n):
        x = 50.0 + offset[0] + 20.0 * math.cos(2 * math.pi * k / n)
        y = 50.0 + offset[1] + 20.0 * math.sin(2 * math.pi * k / n)
        pid = "%s:p%03d" % (view_id, k)
        places.append(_place(pid, x, y, view_id, object_id))
        rs.append(_reid(reads[k], pid) if reads is not None
                  else _readouts(pid, rng))
    return C.PlaceMap(view_id=view_id, object_id=object_id,
                      centroid=(50.0 + offset[0], 50.0 + offset[1]),
                      extent=100.0, support_radius=12.5,
                      places=tuple(places), readouts=tuple(rs))


# ------------------------------------------------------- Block A scale floors
FITTED_SLOTS = (
    ("BOUNDARY", 24), ("BOUNDARY", 30), ("BOUNDARY", 31),
    ("BOUNDARY", 32), ("BOUNDARY", 33), ("BOUNDARY", 36),
    ("BOUNDARY", 37), ("BOUNDARY", 38),
    ("SURFACE", 30), ("SURFACE", 31), ("SURFACE", 32),
)


def test_block_a_fitted_scale_literals_survive_floor_application():
    assert len(FITTED_SLOTS) == 11
    for ch, slot in FITTED_SLOTS:
        live = C.READOUT_SCALES[ch][slot]
        floor = C.READOUT_SCALE_FLOORS[ch][slot]
        assert live >= floor - 1e-12, (ch, slot, live, floor)
    assert C.READOUT_SCALES["BOUNDARY"][24] == pytest.approx(0.4236)
    assert C.READOUT_SCALES["BOUNDARY"][30] == pytest.approx(0.3850)
    assert C.READOUT_SCALES["BOUNDARY"][31] == pytest.approx(0.1924)
    assert C.READOUT_SCALES["SURFACE"][30] == pytest.approx(69.78)
    assert C.READOUT_SCALES["SURFACE"][31] == pytest.approx(0.7782)
    assert C.READOUT_SCALES["SURFACE"][32] == pytest.approx(0.5497)
    src = (ROOT / "matching" / "m70" / "contracts.py").read_text(
        encoding="utf-8")
    assert "_vals[_slot] = max(float(_vals[_slot]), float(_floor))" in src
    assert "must be finite > 0" in src


def test_block_a_patch_text_is_non_destructive_above_floor():
    import m70_patch_contracts as PC
    sds = {ch: [float(v) for v in C.READOUT_SCALES[ch]] for ch in CHANNELS}
    sds["SURFACE"][30] = 69.78
    temps = {ch: 1.0 for ch in CHANNELS}
    meta = {"n_total": 100, "pool_mode": "point", "frame_mode": "radial",
            "all_places": True, "views": ["000-000"], "kernel": "per_dim",
            "n_views": 1, "n_per_view": "all"}
    src = (ROOT / "matching" / "m70" / "contracts.py").read_text(
        encoding="utf-8")
    new_src = PC.patch_text(src, sds, temps, meta)
    ast.parse(new_src)
    assert "69.7800" in new_src
    #: max(fitted, floor) keeps a fitted value above the floor
    sds2 = {ch: [0.0] * len(sds[ch]) for ch in CHANNELS}
    for ch, dims in PC.SCALE_FLOORS.items():
        for k in dims:
            sds2[ch][k] = dims[k]
    for ch in CHANNELS:
        for k in range(len(sds2[ch])):
            if sds2[ch][k] == 0.0:
                sds2[ch][k] = 0.05
    new2 = PC.patch_text(src, sds2, temps, meta)
    assert '"SURFACE": (0.05,' in new2 or "0.0500" in new2
    assert new2.count("re-fit] recomputed") == 1


# ------------------------------------------ Block B kernel parity + tuner
def test_block_b_fitter_and_runtime_kernel_match_to_1e9():
    import m70_fit_vsim as FV
    p = VS.default_params()
    rng = np.random.default_rng(11)
    a = rng.normal(size=C.READOUT_DIMS["COLOUR"])
    b = rng.normal(size=C.READOUT_DIMS["COLOUR"])
    runtime = VS.channel_similarity(a, b, p, "COLOUR")
    dz2 = (a - b) ** 2
    off = sum(C.READOUT_DIMS[c] for c in CHANNELS[:CHANNELS.index("COLOUR")])
    row = np.zeros(len(VS.FEATURE_LAYOUT))
    row[off:off + C.READOUT_DIMS["COLOUR"]] = -dz2
    fitter = FV._channel_score(row, p, "COLOUR")
    assert abs(fitter - runtime) < 1e-9
    #: per-matched-place kernel average differs from exp(-mean(dz^2))
    dz_rows = [list(dz2), list(dz2 * 4.0)]
    pair_score = FV._channel_score_pairs(dz_rows, p, "COLOUR")
    exp_mean = float(np.mean(np.exp(-np.mean(np.asarray(dz_rows), axis=0)
                                    / C.READOUT_TEMPERATURE["COLOUR"])))
    assert pair_score != pytest.approx(exp_mean, abs=1e-6)
    assert pair_score == pytest.approx(
        float(np.mean([VS.similarity_from_mse(np.asarray(r), p, "COLOUR")
                       for r in dz_rows])), abs=1e-12)


def test_block_b_tuner_doc_roundtrip_and_loo_auc(tmp_path):
    import m70_tune_temps as TT
    rng = np.random.default_rng(12)
    rows_labels = [True] * 8 + [False] * 8
    oa = ["o/%d" % (i % 8) for i in range(16)]
    ob = [oa[i] if rows_labels[i] else "o/%d" % ((i + 3) % 8)
          for i in range(16)]
    dz_pairs = []
    for i, lab in enumerate(rows_labels):
        matched = {}
        for ch in CHANNELS:
            dim = C.READOUT_DIMS[ch]
            rows = []
            for _ in range(3):
                arr = (rng.normal(scale=0.1 if lab else 2.0, size=dim)) ** 2
                rows.append([float(x) for x in arr])
            matched[ch] = rows
        dz_pairs.append(matched)
    doc = TT.make_dz2_doc(dz_pairs, rows_labels, oa, ob)
    assert doc["schema"] == "m70-dz2-v1"
    assert list(doc["channels"]) == list(CHANNELS)
    assert len(doc["rows"]) == 16
    assert len(doc["rows"][0]["matched"]["COLOUR"][0]) == C.READOUT_DIMS["COLOUR"]
    path = tmp_path / "dz.json"
    TT.write_dz2_doc(doc, str(path))
    loaded = TT.load_dz2_doc(path)
    assert loaded["rows"][0]["label"] is True
    res = TT.tune_doc(loaded)
    assert res["schema"] == "m70-temp-tune-v1"
    for ch in CHANNELS:
        r = res["channels"][ch]
        assert r["T"] > 0 and r["sharpening"] > 0
        assert r["loo_auc"] is not None and r["loo_auc"] >= 0.5
        assert r["t_e1_diag"] is not None and r["t_e1_diag"] > 0
        assert r["old_T"] == pytest.approx(TT.OLD_T[ch])


# -------------------------------------- Block C test-matched pair pool
def _synthetic_pool_meta():
    classes = {"a/1": "apple", "a/2": "apple", "b/1": "car",
               "b/2": "car", "c/1": "cow", "c/2": "cow",
               "d/1": "cup", "d/2": "cup"}
    fit = list(classes)
    #: explicit two disjoint folds: all "1" in fold 0, all "2" in fold 1
    folds = {o: (0 if o.endswith("/1") else 1) for o in fit}
    queries = []
    tilts = ["000", "035", "045", "066"]
    for i, qo in enumerate(fit):
        tilt = tilts[i % len(tilts)]
        qv = "%s-000" % tilt
        #: library lacks query view for qo, includes another view of qo
        other_view = "090-022" if qv == "045-000" else "045-000"
        lib = [[o, (other_view if o == qo else "000-000")]
               for o in fit]
        gate = []
        for j, co in enumerate(fit):
            if co == qo:
                continue
            gate.append([co, "090-022", 1.0 - 0.01 * j])
        #: identical-view negative must be dropped
        gate.insert(0, [fit[(i + 1) % len(fit)], qv, 99.0])
        queries.append({"object": qo, "view": qv, "tilt": tilt,
                        "library": lib, "gate_candidates": gate})
    return {"fit_objects": fit, "classes": classes, "folds": folds,
            "queries": queries, "negatives_per_query": 3}


def test_block_c_pair_pool_invariants_and_report():
    import m70_llr_fit as FIT
    meta = _synthetic_pool_meta()
    pool = FIT.build_test_matched_pool(meta, max_pairs=40, seed=7)
    pairs = pool["pairs"]
    assert pairs
    assert len(pairs) <= 40
    #: no identical-view pairs at all
    assert all(p[1] != p[3] for p in pairs)
    #: two disjoint object folds: every pair only touches its fold's objects
    fold_objs = {0: set(), 1: set()}
    for o in meta["fit_objects"]:
        fold_objs[meta["folds"][o]].add(o)
    for p, f in zip(pairs, pool["folds"]):
        assert p[0] in fold_objs[f] and p[2] in fold_objs[f]
        assert p[1] != p[3]
    assert fold_objs[0].isdisjoint(fold_objs[1])
    rep = pool["report"]
    assert rep["zero_dev16"] is True and rep["zero_confirm"] is True
    #: same-class sibling negatives are included and reported
    assert rep["by_class"]["same_class"] > 0
    assert rep["by_class"]["cross_class"] > 0
    same_pairs = [p for p, m in zip(pairs, pool["pair_meta"])
                  if not m["same_class"]]
    assert same_pairs
    #: all four tilt families covered
    for t in ("000", "035", "045", "066"):
        assert rep["by_tilt_family"].get(t, 0) > 0
    assert rep["by_view_gap"]
    assert rep["by_label"]["same_object"] > 0
    assert rep["by_label"]["cross_object"] > 0
    assert rep["by_fold"].get("0", 0) > 0 and rep["by_fold"].get("1", 0) > 0
    #: max-pairs cap is configurable; time budget zero yields empty safely
    small = FIT.build_test_matched_pool(meta, max_pairs=5, seed=7)
    assert len(small["pairs"]) <= 5
    empty = FIT.build_test_matched_pool(meta, max_pairs=5,
                                        time_budget_s=0.0)
    assert empty["pairs"] == []


def test_block_c_forbidden_dev16_and_confirm_objects_never_enter_pool():
    import m70_llr_fit as FIT
    meta = _synthetic_pool_meta()
    forbidden = "a/1"
    meta["dev16"] = [forbidden]
    pool = FIT.build_test_matched_pool(meta, max_pairs=100)
    assert all(forbidden not in (p[0], p[2]) for p in pool["pairs"])
    assert pool["report"]["skipped"]["forbidden"] >= 1


# ------------------------------------------- Block D feature-aware assignment
def test_block_d_displaced_counterpart_found_by_union_best_not_local():
    rng = np.random.default_rng(21)
    reads_a = [_readouts("a:p%03d" % k, rng) for k in range(8)]
    pm_a = _map("a:v", "a/o", n=8, reads=reads_a)
    pts_b = [(p.anchor[0], p.anchor[1]) for p in pm_a.places]
    #: displace B place 3 beyond 1.5 * support_r (gate = 18.75)
    pts_b[3] = (pts_b[3][0] + 30.0, pts_b[3][1] + 20.0)
    rng2 = np.random.default_rng(22)
    places_b, reads_b = [], []
    for k, (x, y) in enumerate(pts_b):
        pid = "b:v:p%03d" % k
        places_b.append(_place(pid, x, y, "b:v", "b/o"))
        reads_b.append(_reid(reads_a[k], pid))
    pm_b = C.PlaceMap(view_id="b:v", object_id="b/o",
                      centroid=(50.0, 50.0), extent=100.0,
                      support_radius=12.5, places=tuple(places_b),
                      readouts=tuple(reads_b))
    pb_xy = np.asarray(pts_b, dtype=np.float64)
    A = np.eye(2)
    t = np.zeros(2)
    d_union, d_local = {}, {}
    pairs_u, _A, _t = COR._refine(
        pm_a, pm_b, A, t, np.array([50.0, 50.0]), pb_xy,
        assign_mode="union_best", diag_out=d_union)
    pairs_l, _A2, _t2 = COR._refine(
        pm_a, pm_b, A, t, np.array([50.0, 50.0]), pb_xy,
        assign_mode="local", diag_out=d_local)
    assert (3, 3) in pairs_u
    assert (3, 3) not in pairs_l
    assert 0.0 <= d_union["assignment_efficiency"] <= 1.0
    assert 0.0 <= d_union["in_gate_frac"] <= 1.0
    assert 0.0 <= d_local["in_gate_frac"] <= 1.0


def test_block_d_match_pair_exposes_assignment_diagnostics():
    rng = np.random.default_rng(31)
    reads = [_readouts("a:v:p%03d" % k, rng) for k in range(6)]
    pa = _map("a:v", "a/o", n=6, reads=reads)
    pb = _map("b:v", "b/o", n=6, reads=reads, offset=(3.0, -2.0))
    res = COR.match_pair(pa, pb, assign_mode="union_best")
    assert res["assign_mode"] == "union_best"
    assert 0.0 <= res["assignment_efficiency"] <= 1.0
    assert 0.0 <= res["in_gate_frac"] <= 1.0
    res_l = COR.match_pair(pa, pb, assign_mode="local")
    assert res_l["assign_mode"] == "local"
    with pytest.raises(ValueError, match="assign_mode"):
        COR.match_pair(pa, pb, assign_mode="bogus")


# -------------------------------- Block E coverage, BAG, relational, logistic
def test_block_e_coverage_aware_stats_and_relational_without_edges():
    rng = np.random.default_rng(41)
    n = 8
    ids = tuple("p%03d" % k for k in range(n))
    pm_a = SimpleNamespace(places=[SimpleNamespace(anchor=(float(k), 0.0))
                                   for k in range(n)], place_ids=ids)
    pm_b = SimpleNamespace(places=[SimpleNamespace(anchor=(float(k), 2.0))
                                   for k in range(n)],
                           place_ids=tuple("q%03d" % k for k in range(n)))
    za = {ch: rng.normal(size=(n, 8)) for ch in CHANNELS}
    zb = {ch: za[ch] + 0.05 for ch in CHANNELS}
    pairs = [(k, k) for k in range(n)]
    sc = COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                    a_matrix=np.eye(2))
    assert sc["matched_pair_count"] == n
    assert sc["coverage"] == pytest.approx(1.0)
    for ch in CHANNELS:
        assert sc["node_cov"][ch] == pytest.approx(
            sc["node"][ch] * sc["coverage"], abs=1e-12)
        assert sc["topology_cov"][ch] == pytest.approx(
            sc["topology"][ch] * sc["coverage"], abs=1e-12)
    #: relational uses matched pairs only, needs no B typed edge
    assert sc["relational"] == pytest.approx(1.0, abs=1e-3)
    pm_b_mis = SimpleNamespace(
        places=[SimpleNamespace(anchor=(1.5 * float(k), 0.0))
                for k in range(n)],
        place_ids=tuple("q%03d" % k for k in range(n)))
    sc_mis = COR._score(pairs, za, zb, pm_a, pm_b_mis, None, None,
                        a_matrix=np.eye(2))
    assert 0.0 <= sc_mis["relational"] < sc["relational"]


def test_block_e_bag_curve_and_no_geom_in_new_profile():
    import m70_llr_fit as FIT
    labs = [True] * 10 + [False] * 10
    oa = ["o/%d" % (i % 8) for i in range(20)]
    ob = [oa[i] if labs[i] else "o/%d" % ((i + 2) % 8) for i in range(20)]
    node = {ch: [0.8 if lab else 0.2 for lab in labs] for ch in CHANNELS}
    edge = {ch: [0.7 if lab else 0.3 for lab in labs] for ch in CHANNELS}
    geom = [0.5] * 20
    bag = [0.9 if lab else 0.1 for lab in labs]
    curves = FIT.fit_all(node, edge, geom, labs, oa, ob, bag=bag)
    assert CAL.curve_key(CAL.BAG_CHANNEL, "bag") in curves
    assert not any(k.startswith(CAL.GEOM_CHANNEL + ":") for k in curves)
    assert len(curves) == 2 * len(CHANNELS) + 1
    assert curves[CAL.curve_key(CAL.BAG_CHANNEL, "bag")].max_abs > 0.0


def test_block_e_logistic_fusion_crossfit_toggles_and_no_geom():
    rows = []
    for i in range(24):
        lab = i < 12
        fold = 0 if (i % 2 == 0) else 1
        val = 0.9 if lab else 0.1
        fd = FU.feature_dict(
            bag=val, node={ch: val if ch == "COLOUR" else 0.5
                           for ch in CHANNELS},
            edge={ch: 0.5 for ch in CHANNELS}, coverage=0.8,
            matched_count=10, relational=val)
        rows.append({"features": fd, "label": lab, "fold": fold})
    m = FU.fit_fusion_model(rows, use_bag=True, use_relational=True,
                            l2_grid=(0.1, 1.0))
    FU.validate_model(m)
    assert m["oof_auc"] == pytest.approx(1.0)
    assert set(m["fold_aucs"]) == {"0", "1"}
    same = FU.feature_dict(bag=0.9, node={ch: 0.9 for ch in CHANNELS},
                           edge={ch: 0.5 for ch in CHANNELS},
                           coverage=0.8, matched_count=10, relational=0.9)
    cross = FU.feature_dict(bag=0.1, node={ch: 0.1 for ch in CHANNELS},
                            edge={ch: 0.5 for ch in CHANNELS},
                            coverage=0.8, matched_count=10, relational=0.1)
    assert FU.model_score(m, same) > FU.model_score(m, cross)
    #: toggle flags drop BAG and relational from the feature block
    m_no_bag = FU.fit_fusion_model(rows, use_bag=False,
                                   use_relational=True)
    assert "BAG" not in m_no_bag["feature_names"]
    assert "relational" in m_no_bag["feature_names"]
    m_no_rel = FU.fit_fusion_model(rows, use_bag=True,
                                   use_relational=False)
    assert "relational" not in m_no_rel["feature_names"]
    assert "BAG" in m_no_rel["feature_names"]
    #: GEOM is rejected from the fusion feature set
    bad = dict(m, feature_names=["GEOM"] + list(m["feature_names"])[1:])
    with pytest.raises(ValueError, match="GEOM"):
        FU.validate_model(bad)


def test_block_e_dev_view_evidence_uses_coverage_aware_stats_and_bag():
    import m70_dev_eval as DE

    class _Id:
        def score(self, x):
            return float(x)
    keys = [CAL.curve_key(ch, r) for ch in CHANNELS
            for r in ("node", "edge")]
    keys.append(CAL.curve_key(CAL.BAG_CHANNEL, "bag"))
    curves = {k: _Id() for k in keys}
    sc = {
        "node": {ch: 0.1 for ch in CHANNELS},
        "topology": {ch: 0.2 for ch in CHANNELS},
        "node_cov": {ch: 0.06 for ch in CHANNELS},
        "topology_cov": {ch: 0.12 for ch in CHANNELS},
        "coverage": 0.6, "matched_pair_count": 9,
        "relational": 0.7,
    }
    res = {"scores": sc, "global_scale": (1.0, 1.0)}
    ev = DE.view_evidence(res, curves, bag=0.8, coverage=0.6,
                          matched_count=9, relational=0.7)
    for ch in CHANNELS:
        assert ev[ch] == pytest.approx(0.18, abs=1e-12)
    assert ev[CAL.BAG_CHANNEL] == pytest.approx(0.8)
    assert CAL.GEOM_CHANNEL not in ev
    assert "geom_raw" in ev
    assert "fused" in ev


# ------------------------------------------------- Block F vote diagnostic
def test_block_f_adjacent_pose_bins_agree_and_disjoint_conflict():
    assert COR._pose_bins_agree((0, 0, 0), (1, 0, 0))
    assert COR._pose_bins_agree((0, 0, 0), (23, 0, 0))
    assert not COR._pose_bins_agree((0, 0, 0), (2, 0, 0))
    assert not COR._pose_bins_agree((0, 0, 0), (0, 2, 0))
    k = (5, 1, 1)
    tops = {ch: ((5, 1, 1) if i < 2 else (7, 1, 1))
            for i, ch in enumerate(CHANNELS)}
    assert COR._vote_conflict(tops, k) == pytest.approx(0.5)
    adj = {ch: ((5, 1, 1) if i < 2 else (4, 0, 2))
           for i, ch in enumerate(CHANNELS)}
    assert COR._vote_conflict(adj, k) == 0.0


def test_block_f_unpruned_proposals_reach_per_channel_diagnostic(monkeypatch):
    rng = np.random.default_rng(51)
    reads = [_readouts("o:p%03d" % k, rng) for k in range(8)]
    pa = _map("a:v", "a/o", n=8, reads=reads)
    pb = _map("b:v", "b/o", n=8, reads=reads, offset=(3.0, -2.0))
    res = COR.match_pair(pa, pb, vote_mode="per_channel")
    assert res["channel_votes"]
    assert 0.0 <= res["vote_conflict"] <= 1.0
    #: even with a tiny joint keep, the diagnostic still uses all proposals
    monkeypatch.setattr(COR, "COARSE_KEEP", 1)
    res2 = COR.match_pair(pa, pb, vote_mode="per_channel")
    assert res2["channel_votes"]
    assert 0.0 <= res2["vote_conflict"] <= 1.0
    src = (ROOT / "matching" / "m70" / "correspondence.py").read_text(
        encoding="utf-8")
    assert "all_prop = list(prop)" in src
    assert "cells_all_ch" in src


# ---------------------------------------------- Block G harness & reporting
def _synthetic_eval_rows():
    rows = []
    for i, obj in enumerate(("apple/1", "apple/2", "car/1", "car/2")):
        view = "066-063" if i < 2 else "035-045"
        selected = [obj, "car/1" if obj.startswith("apple") else "apple/1"]
        scorers = {}
        for nm in ("gate", "coarse_gate", "llr_soft", "logistic_soft",
                   "raw_combined"):
            scorers[nm] = {o: (1.0 if o == obj else 0.1)
                           for o in selected}
        preds = {nm: {"instance": obj, "class": obj.split("/")[0],
                      "instance_correct": True, "class_correct": True}
                 for nm in scorers}
        rows.append({
            "key": "%s@%s" % (obj, view), "query_view": view,
            "gate_hit": True, "rank": 1, "auc": 1.0,
            "within_top3_auc": 1.0, "n_scored": 2,
            "per_channel": {}, "gate_order": selected,
            "selected": selected, "diagnostic_only": ["gate_plus_llr"],
            "use_vsim_features": False,
            "mean_vote_conflict": 0.0, "mean_co_present_frac": 0.5,
            "mean_matched_pair_count": 10.0, "mean_coverage": 0.4,
            "mean_assignment_efficiency": 0.8, "mean_in_gate_frac": 0.9,
            "mean_relational": 0.7, "mean_bag": 0.6,
            "predicted_instance": {nm: obj for nm in scorers},
            "predicted_class": {nm: obj.split("/")[0] for nm in scorers},
            "predictions": preds,
            "scorers": scorers, "seconds": 0.1, "pair_seconds": [0.01, 0.02],
        })
    return rows


def test_block_g_reporting_schema_predictions_and_tables():
    import m70_dev_eval as DE
    import m70_compare_arms as CA
    rows = _synthetic_eval_rows()
    summ = DE.summarise(rows, suite="m65_protocol_query")
    assert summ["schema"] == "m70-dev-eval-v3"
    assert summ["predicted_class"] if "predicted_class" in summ else True
    assert set(summ["predictions"]) == {r["key"] for r in rows}
    for k, p in summ["predictions"].items():
        assert "predictions" in p
        for nm, pd in p["predictions"].items():
            assert "instance" in pd and "class" in pd
    assert summ["instance_top1"] == 4
    assert summ["class_top1"] == 4
    assert set(summ["per_view"]) == {"066-063", "035-045"}
    assert summ["mean_matched_pair_count"] == pytest.approx(10.0)
    assert summ["mean_coverage"] == pytest.approx(0.4)
    assert summ["mean_assignment_efficiency"] == pytest.approx(0.8)
    assert summ["mean_in_gate_frac"] == pytest.approx(0.9)
    table = summ["scorers_table"]
    assert "coarse_gate" in table
    for nm, rec in table.items():
        assert "instance_top1" in rec and "class_top1" in rec
        assert "within_top3_auc" in rec
        assert rec["auc_full_random_baseline"] == 0.9333
    assert "coarse_gate" in summ["per_query"][rows[0]["key"]]
    doc = {
        "schema": "m70-dev-eval-v3", "alloff": {"off_refuses": True},
        "feature_source": "raw_node_topology",
        "dev16": [r["key"].split("@")[0] for r in rows],
        "stored_views": ["000-000"],
        "suites": {"m65_protocol_query": summ},
    }
    cr = CA.build_rows([("dev_test", doc)])
    md = CA.to_markdown(cr)
    assert "class_top1" in md and "coarse_gate_top1" in md
    assert "coarse_gate_w3_auc" in md and "mean_assignment_efficiency" in md
    assert "dev_test" in md


def test_block_g_cli_flags_new_knobs_and_paths(tmp_path):
    import m70_dev_eval as DE
    import m70_llr_fit as FIT
    old_cfg = dict(DE.CFG)
    old_paths = dict(DE.PATHS)
    try:
        DE._parse_cfg([
            "--assign-mode", "local", "--no-bag", "--use-relational",
            "--no-relational", "--frame-mode", "polarity_gated",
            "--llr-profile", "Topology/p.json",
            "--vsim-profile", "Topology/v.json",
            "--out", "Topology/o.json",
        ])
        assert DE.CFG["assign_mode"] == "local"
        assert DE.CFG["use_bag"] is False
        assert DE.CFG["use_relational"] is False
        assert DE.CFG["frame_mode"] == "polarity_gated"
        assert DE.PATHS["out"] == ROOT / "Topology" / "o.json"
        assert DE.PATHS["llr_profile"] == ROOT / "Topology" / "p.json"
        with pytest.raises(SystemExit):
            DE._parse_cfg(["--assign-mode", "bogus"])
        cfg = FIT.parse_ablation([
            "--assign-mode", "local", "--no-bag", "--no-relational",
            "--vsim-mode", "learned_static", "--vsim-profile", "v.json"])
        assert cfg["assign_mode"] == "local"
        assert cfg["use_bag"] is False
        assert cfg["use_relational"] is False
        assert cfg["vsim_mode"] == "learned_static"
    finally:
        DE.CFG.clear()
        DE.CFG.update(old_cfg)
        DE.PATHS.clear()
        DE.PATHS.update(old_paths)


# ------------------------------------------------------- Block H docs
def test_block_h_docs_dims_and_arena_cli_order():
    vsrc = (ROOT / "matching" / "m70" / "variable_similarity.py").read_text(
        encoding="utf-8")
    assert "BOUNDARY 39" in vsrc and "SURFACE 33" in vsrc
    assert "134 total" in vsrc
    assert "BOUNDARY 30" not in vsrc
    dsrc = (ROOT / "Topology" / "M70_V2_DESIGN.md").read_text(
        encoding="utf-8")
    assert "v2.3" in dsrc
    assert "m70_fit_readouts.py" in dsrc
    assert "m70_tune_temps.py" in dsrc
    assert "m70_llr_fit.py" in dsrc
    assert "m70_dev_eval.py" in dsrc


# ------------------------------------------------- v2.3 follow-up fixes
def test_followup_pool_meta_builder_fit32_only_and_cli(tmp_path, monkeypatch,
                                                       capsys):
    import m70_build_pool_meta as PM
    import m70_cache as MC
    import m70_llr_fit as FIT
    from matching.m70 import retrieval as RT
    classes = ("apple", "car", "cow", "cup", "dog", "horse", "pear",
               "tomato")
    fit_objs = ["%s/%d" % (c, i) for c in classes for i in range(1, 5)]
    forbidden = {"apple/5", "car/6", "horse/7"}
    monkeypatch.setattr(FIT, "fit_objects", lambda: list(fit_objs))
    monkeypatch.setattr(FIT, "_forbidden_objects",
                        lambda: set(forbidden))
    monkeypatch.setattr(PM, "CORPUS", "synthetic-corpus")
    monkeypatch.setattr(__import__("m58_labels"), "image_path",
                        lambda corpus, obj, view=None:
                        "fake-%s-%s.png" % (obj, view))

    def fake_load_map(img_path, view_id, object_id, **kw):
        return SimpleNamespace(object_id=object_id, view_id=view_id)

    def fake_coarse_gate(qpm, cand_pms, top_m=3):
        qcls = qpm.object_id.split("/")[0]
        sc = np.asarray([
            0.95 if ":%s:" % qcls in ":" + pm.object_id + ":" else 0.40
            for pm in cand_pms], dtype=np.float64)
        #: simple deterministic score preference within class
        sc = sc + np.linspace(0.0, 0.02, num=len(cand_pms))
        top = np.argsort(-sc)[:max(int(top_m), 0)]
        return top.astype(int), sc

    monkeypatch.setattr(MC, "load_map", fake_load_map)
    monkeypatch.setattr(RT, "coarse_gate", fake_coarse_gate)
    out = tmp_path / "pool_meta.json"
    assert PM.main(["--out", str(out), "--max-queries", "32"]) == 0
    text = capsys.readouterr().out
    assert "by_tilt=" in text and "zero_dev16=True" in text
    meta = json.loads(out.read_text(encoding="utf-8"))
    assert meta["schema"] == "m70-fit32-pool-meta-v1"
    assert meta["fit_objects"] == sorted(fit_objs)
    assert meta["zero_dev16"] is True and meta["zero_confirm"] is True
    folds = meta["folds"]
    assert set(folds) == set(fit_objs)
    f0 = sorted(o for o in fit_objs if folds[o] == 0)
    f1 = sorted(o for o in fit_objs if folds[o] == 1)
    assert len(f0) == len(f1) == 16 and set(f0).isdisjoint(f1)
    assert f0 == sorted(fit_objs)[:16] and f1 == sorted(fit_objs)[16:]
    assert len(meta["queries"]) == 32
    for t in ("000", "035", "045", "066"):
        assert meta["counts"]["by_tilt"][t] > 0
    assert meta["counts"]["by_fold"]["0"] > 0
    assert meta["counts"]["by_fold"]["1"] > 0
    for q in meta["queries"]:
        qo, qv, fold = q["object"], q["view"], folds[q["object"]]
        assert qo in fit_objs and qo not in forbidden
        assert q["tilt"] in ("000", "035", "045", "066")
        lib = [tuple(r) for r in q["library"]]
        #: query view absent from the query object's own library
        assert not any(lo == qo and lv == qv for lo, lv in lib)
        assert q["gate_candidates"]
        for co, cv, sc in q["gate_candidates"]:
            assert co in fit_objs and co != qo and co not in forbidden
            assert folds[co] == fold and cv != qv
            assert isinstance(sc, float) and np.isfinite(sc)
        assert any(FIT._class_of(co) == FIT._class_of(qo)
                   for co, _cv, _sc in q["gate_candidates"])
    #: tilt 000 uses held-out 000-000 and never touches forbidden objects
    q000 = [q for q in meta["queries"] if q["tilt"] == "000"]
    assert q000 and all(q["view"] == "000-000" for q in q000)
    for q in q000:
        assert not any(lv == "000-000" and lo == q["object"]
                       for lo, lv in q["library"])
    #: integration with the fit32 pair-pool builder
    pool = FIT.build_test_matched_pool(meta, max_pairs=200)
    assert pool["pairs"]
    assert pool["report"]["zero_dev16"] is True
    assert pool["report"]["zero_confirm"] is True
    touched = {o for p in pool["pairs"] for o in (p[0], p[2])}
    assert touched <= set(fit_objs)
    assert touched.isdisjoint(forbidden)
    assert all(p[1] != p[3] for p in pool["pairs"])
    for t in ("000", "035", "045", "066"):
        assert pool["report"]["by_tilt_family"].get(t, 0) > 0
    assert pool["report"]["by_class"]["same_class"] > 0


def test_followup_pool_builder_dict_library_leak_check():
    import m70_llr_fit as FIT
    meta = {
        "fit_objects": ["a/1", "a/2", "b/1", "b/2"],
        "classes": {"a/1": "apple", "a/2": "apple",
                    "b/1": "car", "b/2": "car"},
        "folds": {"a/1": 0, "a/2": 0, "b/1": 1, "b/2": 1},
        "queries": [{
            "object": "a/1", "view": "035-045", "tilt": "035",
            "library": [{"object": "a/1", "view": "035-045"}],
            "gate_candidates": [["a/2", "000-000", 1.0]],
        }],
    }
    pool = FIT.build_test_matched_pool(meta)
    assert pool["pairs"] == []
    assert pool["report"]["skipped"]["query_view_in_library"] == 1
    #: dict rows that do NOT leak the query view still contribute positives
    meta2 = {
        "fit_objects": ["a/1", "a/2", "b/1", "b/2"],
        "fold_override": True,
        "folds": {"a/1": 0, "a/2": 0, "b/1": 1, "b/2": 1},
        "queries": [{
            "object": "a/1", "view": "035-045", "tilt": "035",
            "library": [{"object": "a/1", "view": "045-000"},
                        {"object": "a/2", "view": "000-000"}],
            "gate_candidates": [["a/2", "045-000", 1.0]],
        }],
    }
    pool2 = FIT.build_test_matched_pool(meta2)
    assert any(p[0] == "a/1" and p[2] == "a/1" for p in pool2["pairs"])
    assert pool2["report"]["skipped"]["query_view_in_library"] == 0


def test_followup_test_matched_refuses_missing_or_empty_pool(monkeypatch,
                                                             tmp_path):
    import m70_llr_fit as FIT
    fit_objs = ["o/%02d" % i for i in range(32)]
    monkeypatch.setattr(FIT, "fit_objects", lambda: list(fit_objs))
    monkeypatch.setattr(FIT, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv",
                        ["m70_llr_fit.py", "--pair-mode", "test_matched"])
    with pytest.raises(SystemExit, match="needs fit32 pool metadata"):
        FIT.cmd_fit()
    #: explicit missing --pool-meta path is a SystemExit too
    monkeypatch.setattr(sys, "argv",
                        ["m70_llr_fit.py", "--pool-meta", "missing.json"])
    with pytest.raises(SystemExit, match="pool metadata not found"):
        FIT.cmd_fit()
    #: empty pool must also fail loudly, not fall back to old pairs
    monkeypatch.setattr(sys, "argv",
                        ["m70_llr_fit.py", "--pool-meta", "supplied.json"])
    monkeypatch.setattr(FIT, "load_pool_metadata", lambda p: {})
    monkeypatch.setattr(FIT, "build_test_matched_pool",
                        lambda meta, **kw: {"pairs": [], "report": {
                            "n_pairs": 0}})
    with pytest.raises(SystemExit, match="test-matched pool is empty"):
        FIT.cmd_fit()


def test_followup_no_bag_no_relational_refuses_mismatched_fusion_profile():
    import m70_dev_eval as DE
    old = dict(DE.CFG)
    try:
        DE.CFG.update(DE.DEFAULT_CFG)
        prof = {"fusion": {"feature_names": ["BAG", "relational",
                                             "COLOUR:node"]}}
        assert DE.check_fusion_cfg(prof) is True
        DE.CFG["use_bag"] = False
        with pytest.raises(SystemExit, match="--no-bag"):
            DE.check_fusion_cfg(prof)
        DE.CFG["use_bag"] = True
        DE.CFG["use_relational"] = False
        with pytest.raises(SystemExit, match="--no-relational"):
            DE.check_fusion_cfg(prof)
        DE.CFG["use_bag"] = False
        DE.CFG["use_relational"] = False
        with pytest.raises(SystemExit, match="--llr-profile"):
            DE.check_fusion_cfg(prof)
        #: a matching refit profile without those features is accepted
        assert DE.check_fusion_cfg({"fusion": {
            "feature_names": ["COLOUR:node", "coverage"]}}) is True
        assert DE.check_fusion_cfg({}) is True
    finally:
        DE.CFG.clear()
        DE.CFG.update(old)


def test_followup_vsim_static_is_raw_unmodulated_vsim_node():
    import m70_dev_eval as DE
    evs = [{"vsim_combined": 0.90, "vsim_node": 0.20},
           {"vsim_combined": 0.70, "vsim_node": 0.40}]
    got = DE.vsim_pool_scores(evs)
    from matching.m70 import retrieval as RT
    assert got["vsim_combined"] == pytest.approx(
        RT.soft_pool([0.90, 0.70]))
    assert got["vsim_static"] == pytest.approx(
        RT.soft_pool([0.20, 0.40]))
    assert got["vsim_static"] != pytest.approx(got["vsim_combined"])
    #: omitted honestly if one view lacks raw vsim_node
    got2 = DE.vsim_pool_scores([{"vsim_combined": 0.9, "vsim_node": 0.2},
                                {"vsim_combined": 0.8}])
    assert "vsim_static" not in got2 and "vsim_combined" in got2
