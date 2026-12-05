"""M60 PART 2c -- an uncalibrated class must be KNOWN to earn nothing.

Finding (evidence: Topology/m60_part2c_credit.json): `Onset` and `Orientation` are
listed in the null profile's `uncalibrated_lens_classes`. `node_null_levels()`
gives such a class the sentinel 1.0, and `corrected_grid()` skips any class whose
null is `>= 1 - eps`, leaving its block at the initialised zero. So the class
occupies rows in the grid and contributes NOTHING to the score at any similarity.

The label "scored-but-uncalibrated" that PART 2a attached to them was therefore
wrong, and these tests pin the corrected reading so it cannot drift back:

  * an uncalibrated class earns exactly zero credit, even at similarity 0.95;
  * a calibrated class earns strictly positive credit at the same similarity;
  * the two sets are disjoint and every class the profile names is in one of them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.objective import (  # noqa: E402
    class_blocks,
    corrected_grid,
    load_node_null_profile,
    node_null_levels,
)

UNCALIBRATED = ("Onset", "Orientation")


@pytest.fixture(scope="module")
def profile():
    return load_node_null_profile()


def _credit(profile, kinds, sim):
    grid = np.full((len(kinds), len(kinds)), float(sim), dtype=np.float64)
    nulls = node_null_levels(kinds, kinds, profile)
    corrected = corrected_grid(grid, kinds, kinds, nulls)
    blocks = class_blocks(kinds, kinds)
    out = {}
    for k in kinds:
        ia, ib = blocks[k]
        out[str(k)] = float(corrected[np.ix_(ia, ib)].sum())
    return out, nulls


def test_the_two_part2c_classes_are_marked_uncalibrated(profile):
    listed = set(profile.get("uncalibrated_lens_classes", ()))
    assert set(UNCALIBRATED) <= listed, (
        "PART 2c's subject classes are no longer uncalibrated; the finding moved "
        "-- re-measure before changing this test")


def test_an_uncalibrated_class_earns_exactly_zero_credit_even_at_high_similarity(profile):
    """The whole point: 0.95 similarity buys nothing for an uncalibrated class."""
    kinds = list(UNCALIBRATED)
    credit, nulls = _credit(profile, kinds, 0.95)
    for k in UNCALIBRATED:
        assert float(nulls[k]) >= 1.0 - 1e-9, (
            "%s should receive the sentinel null 1.0" % k)
        assert credit[k] == 0.0, (
            "%s earned %r credit at similarity 0.95; if this is now positive the "
            "class has been calibrated and PART 2c's conclusion must be rewritten, "
            "not this assertion removed" % (k, credit[k]))


def test_a_calibrated_class_earns_positive_credit_at_the_same_similarity(profile):
    """The control: the zero above is a property of the class, not of the grid."""
    values = profile["null_by_lens_class"]
    calibrated = sorted(values, key=lambda k: float(values[k]))[:3]
    credit, _ = _credit(profile, calibrated, 0.95)
    for k in calibrated:
        assert credit[str(k)] > 0.0, (
            "calibrated class %s earned nothing at 0.95; the measurement harness "
            "is broken, so the zero for Onset/Orientation would prove nothing" % k)


def test_every_class_is_either_calibrated_or_uncalibrated_never_both(profile):
    values = set(profile["null_by_lens_class"])
    uncal = set(profile.get("uncalibrated_lens_classes", ()))
    assert not (values & uncal), "a class cannot be both calibrated and uncalibrated"
    counts = set(profile["samples_by_lens_class"])
    assert counts == values | uncal, (
        "sample counts must cover exactly the calibrated and uncalibrated classes")


def test_the_auc_arm_refuses_rather_than_inventing_a_number(tmp_path):
    """PART 2c: a per-class AUC for a zero-credit class would be a fiction.

    `m60_features.py --auc` must report the refusal and name the classes, so no
    later reader mistakes an absent number for an unrun experiment.
    """
    import json
    import subprocess
    import sys as _sys

    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        [_sys.executable, str(root / "work" / "tools" / "m60_features.py"), "--auc"],
        capture_output=True, text=True, timeout=600, cwd=str(root))
    assert out.returncode == 0, out.stderr[-2000:]
    payload = json.loads((root / "Topology" / "m60_auc_refusal.json").read_text())
    auc = payload["auc"]
    assert auc["status"] == "refused-with-reason"
    assert set(auc["classes_with_undefined_auc"]) == {"Onset", "Orientation"}
    assert "zero credit" in auc["reason"]
