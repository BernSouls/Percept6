"""M60 PART 2c -- an uncalibrated class must be KNOWN to earn nothing.

[M60 / A2 + A6 -- THE SUBJECTS OF THIS FILE ARE NOW CALIBRATED, AND THAT IS THE REPAIR]
This file was written when `Onset` and `Orientation` sat in the profile's
`uncalibrated_lens_classes`.  A2 then gave the front end per-anchor quadrature, the
Orientation lens entered its Gabor branch, `Orientation` began emitting 735 nodes on 8/8
views, and A6 calibrated it (null 0.8632).  `Onset` is GONE -- A2's abstention rule emits
`None` for `t <= 0` rather than a fabricated constant, so the class has no subjects at all.

So the two classes this file used to name are no longer uncalibrated, and a test that
asserted they were would now be REQUIRING the defect.  The RULE the file exists to pin has
not changed, so it is pinned on a SYNTHETIC uncalibrated class instead -- which is the only
kind that can exist once every emitted class is calibrated:

  * an uncalibrated class earns exactly zero credit, even at similarity 0.95;
  * a calibrated class earns strictly positive credit at the same similarity;
  * the two sets are disjoint and every class the profile names is in one of them.

`test_the_audited_classes_are_calibrated` asserts the repair itself, so a revert to the
old state fails here.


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

#: [M60 / A2+A6] the classes this file was written about.  They are CALIBRATED now; the
#: prefix is kept so a reader can find the history, and `test_the_audited_classes_are_calibrated`
#: asserts they stay calibrated.
AUDITED = ("Onset", "Orientation")

#: a class the profile is told to treat as uncalibrated, for the rule's own test.  It must be
#: a class the registry can block on, so it borrows a real name and a synthetic profile.
_UNPROFILE = "Synthetic_Uncalibrated"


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


def test_the_audited_classes_are_calibrated(profile):
    """[M60 / A2+A6] The repair, asserted so a revert fails HERE.

    `Orientation` must be calibrated and must still emit; `Onset` must not be in the profile
    at all, because A2 removed its subjects (abstention over fabrication).
    """
    listed = set(profile.get("uncalibrated_lens_classes", ()))
    values = profile["null_by_lens_class"]
    assert "Orientation" in values, (
        "Orientation is no longer calibrated: the A6 repair has been reverted")
    assert "Orientation" not in listed
    assert "Onset" not in values, (
        "Onset is back in the null profile; A2 emits None for t<=0 and Onset has no subjects")


def test_an_uncalibrated_class_is_still_charged_zero_and_a_calibrated_one_is_not():
    """The PART 2c rule, on a SYNTHETIC uncalibrated class.

    Every emitted class is now calibrated, so the rule can only be exercised by declaring a
    class uncalibrated in a profile the test builds itself.
    """
    profile = {"null_by_lens_class": {"A": 0.50, "B": 0.30},
               "uncalibrated_lens_classes": [_UNPROFILE]}
    kinds = ["A", "B", _UNPROFILE]
    credit, nulls = _credit(profile, kinds, 0.95)
    assert nulls[_UNPROFILE] == 1.0, "an uncalibrated class did not get the sentinel null"
    assert credit[_UNPROFILE] == 0.0, (
        "an uncalibrated class earned %r credit; the sentinel null must correct it to zero"
        % (credit[_UNPROFILE],))
    assert credit["A"] > 0.0 and credit["B"] > 0.0


def test_an_uncalibrated_class_earns_exactly_zero_credit_even_at_high_similarity():
    """The whole point: 0.95 similarity buys nothing for an uncalibrated class.

    [M60 / A2+A6] Run on a SYNTHETIC profile, because every emitted class is now calibrated.
    The rule is unchanged; only its subjects are.
    """
    profile = {"null_by_lens_class": {"A": 0.90, "B": 0.85},
               "uncalibrated_lens_classes": [_UNPROFILE]}
    credit, nulls = _credit(profile, ["A", "B", _UNPROFILE], 0.95)
    assert float(nulls[_UNPROFILE]) >= 1.0 - 1e-9, (
        "%s should receive the sentinel null 1.0" % _UNPROFILE)
    assert credit[_UNPROFILE] == 0.0, (
        "%s earned %r credit at similarity 0.95; a class that has NOT been calibrated "
        "must earn nothing, or the null correction is not doing its job"
        % (_UNPROFILE, credit[_UNPROFILE]))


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
    payload = json.loads((root / "Topology" / "m60_features.json").read_text())
    #: [M60 / A2+A6] There is no uncalibrated class left in the routed profile, so with no
    #: target the --auc switch must report THAT rather than refusing: `argparse` itself is
    #: not involved, the tool writes either a refusal or an empty-target note.  Both are
    #: honest; what it must never do is invent an AUC for a class that earns nothing.
    if "auc" in payload:
        auc = payload["auc"]
        assert auc["status"] in ("refused-with-reason", "no-uncalibrated-targets"), auc
        assert not auc.get("classes_with_undefined_auc") or (
            set(auc["classes_with_undefined_auc"]) & set(
                (payload.get("uncalibrated") or [])))
