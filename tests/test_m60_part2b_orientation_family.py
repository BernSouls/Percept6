"""M60 PART 2b -- the orientation family and the dead contour/junction tier.

Every test here FAILS on the pre-M60 code, so it is a real regression test rather
than a description of current behaviour.

The defect (diagnosis: Topology/m60_part2b_root_cause.json, rule:
Topology/M60_PART2B_RULE.md):

  * `lenses/v2.py` `_ORIENTATION_FAMILY_CLASSES` listed three of the FOUR classes
    the Orientation lens emits and omitted `ORIENTATION_SEGMENT`, which is the
    class the boundary-polyline path emits. On views whose detections are all
    SEGMENTs, `orientation_representatives()` therefore returned `{}` and
    Contour/Junction produced nothing.
  * `missing_inputs()` only asks whether the declared input KIND is non-empty, so
    a lens that runs and discards everything is reported as healthy. Contour and
    Junction never appeared in `skipped_lenses` even though they emitted 0 nodes.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechanisms.contracts.types import Detection, TypedSignature
from mechanisms.fixed_features.v2 import _ORIENTATION_FAMILY_CLASSES, orientation_representatives


# ---------------------------------------------------------------------------
# The REAL value objects: the helper sorts with the canonical detection sort,
# which hashes the signature, so a stand-in would test the stand-in.
# ---------------------------------------------------------------------------
def _det(alpha, class_, n_quantized=4, k="Orientation"):
    return Detection(
        k=k, source_layer=0, scale=0,
        sigma=TypedSignature(
            kind="CANONICAL", class_=class_, relation="TEST",
            quantized=tuple(float(i) for i in range(n_quantized))),
        alpha=alpha, z=1.0, t=0, rho=(),
    )


def _classes_emitted_by_the_lens() -> set:
    """The ORIENTATION_* classes lenses/base.py actually constructs."""
    src = (ROOT / "mechanisms" / "fixed_features" / "base.py").read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r'class_="(ORIENTATION[A-Z_0-9]*)"', src))


# ---------------------------------------------------------------------------
# 1. THE FAMILY MUST COVER EVERY CLASS THE LENS EMITS
# ---------------------------------------------------------------------------
def test_the_orientation_family_admits_every_class_the_lens_emits():
    """Fails on old code: ORIENTATION_SEGMENT was missing from the tuple.

    This is the structural statement of the bug. Anything the Orientation lens
    can emit is a member of the orientation family by construction, so the
    family list must contain it. A future emission class added without a family
    entry fails here too, which is the point.
    """
    emitted = _classes_emitted_by_the_lens()
    assert "ORIENTATION_SEGMENT" in emitted, (
        "base.py no longer emits ORIENTATION_SEGMENT; this test's premise moved")
    missing = sorted(emitted - set(_ORIENTATION_FAMILY_CLASSES))
    assert not missing, (
        "the Orientation lens emits %r but the family list excludes them; "
        "orientation_representatives() would silently drop those detections"
        % (missing,))


def test_a_segment_detection_yields_a_representative():
    """Fails on old code: the helper returned {} for a SEGMENT-only input."""
    dets = {"Orientation": [_det(alpha=i, class_="ORIENTATION_SEGMENT")
                            for i in range(6)]}
    reps = orientation_representatives(dets)
    assert len(reps) == 6, (
        "6 SEGMENT detections produced %d representatives; on the DEV views every "
        "Orientation detection is a SEGMENT, so 0 here means Contour and Junction "
        "are starved and CONTOUR_CONTINUITY/ORIENTATION_JUNCTION never emit"
        % len(reps))


def test_segment_admission_is_not_a_blanket_acceptance():
    """The arity gate must still bite: a 2-slot signature is not a contour.

    Guards against 'fixing' the bug by deleting the filter.
    """
    dets = {"Orientation": [
        _det(alpha=1, class_="ORIENTATION_SEGMENT", n_quantized=4),
        _det(alpha=2, class_="ORIENTATION_SEGMENT", n_quantized=2),
        _det(alpha=3, class_="SOMETHING_ELSE", n_quantized=7),
    ]}
    reps = orientation_representatives(dets)
    assert set(reps) == {1}, (
        "expected only the 4-slot SEGMENT anchor; a short signature or a foreign "
        "class must not become a contour seed")


def test_representatives_are_one_per_anchor_and_prefer_the_polarised_family():
    """Unchanged behaviour that the fix must not disturb."""
    dets = {"Orientation": [_det(alpha=7, class_="ORIENTATION_SEGMENT")],
            "OrientationPol": [_det(alpha=7, class_="ORIENTATION_POL", k="OrientationPol")]}
    reps = orientation_representatives(dets)
    assert set(reps) == {7}
    assert reps[7].sigma.class_ == "ORIENTATION_POL", (
        "the ORIENTATION_POL representative must win for the same anchor")


# ---------------------------------------------------------------------------
# 2. THE GATE MUST NOT CALL A LENS HEALTHY WHEN IT RAN AND PRODUCED NOTHING
# ---------------------------------------------------------------------------
def test_a_lens_that_runs_and_emits_nothing_is_not_silently_healthy():
    """Fails on old code: Contour/Junction never entered `skipped_lenses`.

    The declared-input check cannot see this failure mode -- the input KIND was
    populated, the lens ran, and it discarded everything internally. The gate
    needs a post-run emptiness record so such a lens is named, not silent.
    """
    from mechanisms.fixed_features.derived_common import missing_inputs_runs_empty

    # Contour declares ('Orientation','OrientationPol'): populated, so the
    # declared-input test says 'fine' -- and that is exactly the blind spot.
    available = {"Orientation": ["a-detection"], "OrientationPol": [], "Contour": []}
    record = missing_inputs_runs_empty(available, produced=0)
    assert record is not None, (
        "a lens whose declared input was populated but which emitted 0 nodes "
        "must be reported (RAN_EMPTY), not passed over in silence")

    # And a lens that produced nodes must NOT be flagged.
    assert missing_inputs_runs_empty(available, produced=5) is None


def test_the_ran_empty_record_names_the_kind_and_the_input_counts():
    from mechanisms.fixed_features.derived_common import missing_inputs_runs_empty

    available = {"Orientation": ["d1", "d2", "d3"], "OrientationPol": []}
    rec = missing_inputs_runs_empty(available, produced=0)
    assert rec["reason"] == "RAN_EMPTY"
    assert rec["inputs"] == {"Orientation": 3, "OrientationPol": 0}
