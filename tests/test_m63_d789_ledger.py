"""M63 / D7, D8, D9 -- ledger artifacts must exist and contain the claimed evidence.

D7: the M5 analysis must persist door recall (per S, overall + per-class) and absent_truth.
    Previously these were printed but NOT written to the JSON.
D8: the M5 analysis must persist the colour baseline (place AUC) and an object-clustered CI.
D9: the M62 status ledger must carry the SECOND LOOK statement for the CONFIRM pool.

These tests FAIL on the pre-fix artifacts (which lacked door_recall, absent_truth, object_ci,
and the D9 statement).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))


def test_d7_door_recall_and_absent_truth_persisted():
    d = json.loads((ROOT / "Topology" / "m62_m5_analysis.json").read_text())
    #: D7: absent_truth recorded (9/96 query-bins have no truth in gallery)
    assert "absent_truth" in d, "absent_truth not persisted (D7)"
    assert d["absent_truth"] == 9, "expected absent_truth=9, got %r" % d["absent_truth"]
    assert d["n_query_bins"] == 96
    assert d["n_with_truth"] == 87
    #: door recall persisted for S = 8, 12, 16, 32
    assert "door_recall" in d, "door_recall not persisted (D7)"
    for S in ("8", "12", "16", "32"):
        assert S in d["door_recall"], "door_recall missing S=%s (D7)" % S
        assert d["door_recall"][S]["tot"] == 87, (
            "door_recall S=%s tot should be 87 (truths), got %r" % (S, d["door_recall"][S]))
    #: per-class door recall persisted
    assert "door_recall_per_class" in d, "door_recall_per_class not persisted (D7)"
    assert set(d["door_recall_per_class"]["8"]) == {
        "apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato"}


def test_d8_colour_baseline_and_object_ci_persisted():
    d = json.loads((ROOT / "Topology" / "m62_m5_analysis.json").read_text())
    #: colour baseline (place channel) persisted
    assert "place_auc" in d, "place_auc not persisted (D8)"
    assert d["place_auc"] is not None
    #: object-clustered CI persisted
    assert "object_clustered_ci" in d, "object_clustered_ci not persisted (D8)"
    ci = d["object_clustered_ci"]
    assert ci is not None
    assert ci["lo"] < ci["mean"] < ci["hi"], "CI not ordered: %r" % ci
    assert ci["n_objects"] == 8


def test_d9_second_look_statement_in_ledger():
    ledger = (ROOT / "Topology" / "M62_M7_STATUS.md").read_text()
    assert "SECOND LOOK" in ledger, "no SECOND LOOK statement (D9)"
    assert "defective" in ledger.lower(), "D9 must state the pool was read on a defective pipeline"
    assert "untouched" in ledger.lower(), "D9 must state no untouched objects remain"
