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

import contracts._text as P
from contracts.contracts import CHANNELS
import contracts.contracts as C
import similarity_scoring.calibration as CAL
import similarity_scoring.correspondence as COR
import similarity_scoring.variable_similarity as VS
from similarity_scoring.correspondence_proposals import _pose_bins_agree, _vote_conflict
from similarity_scoring.correspondence_refine import _refine
from similarity_scoring.correspondence_score import _score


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
    #: [Pin sync] literals refreshed to the post-b00e793/R4 refit
    #: table (BOUNDARY[24] 0.33488, [31] 0.17308 after the R4
    #: hist8_soft alignment refit; SURFACE[30:33] from b00e793).
    assert C.READOUT_SCALES["BOUNDARY"][24] == pytest.approx(0.33488060639020867)
    assert C.READOUT_SCALES["BOUNDARY"][30] == pytest.approx(0.28860850319070136)
    assert C.READOUT_SCALES["BOUNDARY"][31] == pytest.approx(0.17308406901162826)
    assert C.READOUT_SCALES["SURFACE"][30] == pytest.approx(68.78948212962425)
    assert C.READOUT_SCALES["SURFACE"][31] == pytest.approx(0.8173382614431625)
    assert C.READOUT_SCALES["SURFACE"][32] == pytest.approx(0.5555126870425816)
    src = (ROOT / "contracts" / "contracts.py").read_text(
        encoding="utf-8")
    assert "_vals[_slot] = max(float(_vals[_slot]), float(_floor))" in src
    assert "must be finite > 0" in src


# ------------------------------------------ Block B kernel parity + tuner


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
    pairs_u, _A, _t = _refine(
        pm_a, pm_b, A, t, np.array([50.0, 50.0]), pb_xy,
        assign_mode="union_best", diag_out=d_union)
    pairs_l, _A2, _t2 = _refine(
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
    sc = _score(pairs, za, zb, pm_a, pm_b, None, None,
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
    sc_mis = _score(pairs, za, zb, pm_a, pm_b_mis, None, None,
                        a_matrix=np.eye(2))
    assert 0.0 <= sc_mis["relational"] < sc["relational"]


# ------------------------------------------------- Block F vote diagnostic
def test_block_f_adjacent_pose_bins_agree_and_disjoint_conflict():
    assert _pose_bins_agree((0, 0, 0), (1, 0, 0))
    assert _pose_bins_agree((0, 0, 0), (23, 0, 0))
    assert not _pose_bins_agree((0, 0, 0), (2, 0, 0))
    assert not _pose_bins_agree((0, 0, 0), (0, 2, 0))
    k = (5, 1, 1)
    tops = {ch: ((5, 1, 1) if i < 2 else (7, 1, 1))
            for i, ch in enumerate(CHANNELS)}
    assert _vote_conflict(tops, k) == pytest.approx(0.5)
    adj = {ch: ((5, 1, 1) if i < 2 else (4, 0, 2))
           for i, ch in enumerate(CHANNELS)}
    assert _vote_conflict(adj, k) == 0.0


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
    src = (ROOT / "similarity_scoring" / "correspondence.py").read_text(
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


# ------------------------------------------------------- Block H docs


# ------------------------------------------------- v2.3 follow-up fixes
