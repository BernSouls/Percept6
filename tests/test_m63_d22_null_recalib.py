"""M63 / D22 -- recalibrate Contour/CurveComplex nulls after D15/D17/D19 changed kernel inputs.

D15 (v4 CurveComplex uses edge_association_strength instead of edge.weight), D17 (PolarityLens
unification), and D19 (binder texture-boundary None pass-through) change the kernel inputs, so the
null similarities on record (Contour 0.93221, CurveComplex 0.93865) must be re-measured.

This test verifies the recalibration output (Topology/m61_r1g_slots.json) exists and records the
NEW nulls. It is a measurement test, not a code-defect test: it asserts the recalibration ran and
the new nulls are within a sane range (mean_null < mean_self, saturated slots flagged).
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

RECALIB = ROOT / "Topology" / "m61_r1g_slots.json"


def test_recalibration_output_present_and_well_formed():
    assert RECALIB.exists(), "recalibration output missing (D22): %s" % RECALIB
    d = json.loads(RECALIB.read_text())
    for cls in ("Contour", "CurveComplex"):
        assert cls in d["per_class"], "%s missing from recalibration output" % cls
        assert "slots" in d["per_class"][cls]
        assert d["per_class"][cls]["n_null_pairs"] > 0


def test_new_nulls_recorded_and_sane():
    """The new nulls after D15/D17/D19: mean_null must be below mean_self (a null is not a
    perfect agreement), and every saturated slot must be flagged."""
    d = json.loads(RECALIB.read_text())
    out = {}
    for cls in ("Contour", "CurveComplex"):
        slots = d["per_class"][cls]["slots"]
        nulls = [s["null_mean"] for s in slots
                 if isinstance(s.get("null_mean"), (int, float)) and not math.isnan(s["null_mean"])]
        ids = [s["self_mean"] for s in slots
               if isinstance(s.get("self_mean"), (int, float)) and not math.isnan(s["self_mean"])]
        mean_null = sum(nulls) / len(nulls)
        mean_self = sum(ids) / len(ids)
        #: a null must not reach the identity ceiling
        assert mean_null < mean_self + 1e-9, (
            "%s null (%.5f) >= self (%.5f) -- recalibration not sane" % (cls, mean_null, mean_self))
        #: the tool flags saturates when null_mean > 0.95; verify the flag is consistent
        for s in slots:
            nm = s.get("null_mean")
            if isinstance(nm, (int, float)) and not math.isnan(nm):
                assert s.get("saturates") == (nm > 0.95), (
                    "%s slot %d saturates flag inconsistent with null=%r" % (cls, s["slot"], nm))
        out[cls] = (round(mean_null, 5), round(mean_self, 5), len(nulls))
    #: record the new nulls for the defect register
    print("D22 new nulls:", out)
    assert "Contour" in out and "CurveComplex" in out
