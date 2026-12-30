"""M60-C / C4 -- a neutral/absent curvature slot ABSTAINS, and is never agreement.

THE DEFECT. `_splat` writes a turn into the two slots it falls between, so a slot
holding no turn has value exactly 0.0. `_signed_log_level(0.0)` returns
`levels // 2` = 4 -- the MEDIAN level, which is numerically identical to "flat
here", a claim. Every contour therefore carried a curvature sequence whose empty
slots asserted flatness. `matching.structural_similarity` builds its curvature
`pairs` by skipping only `is_absent`, so those slots were pairs on both sides and
`turning_function_similarity` scored two empty sequences as PERFECT agreement.

Measured in step 1: about 68% of Contour nodes carry no curvature landmark at
all, and on the dog view none does. So the noisiest nodes were the ones whose
agreement was most easily maximised.

THE RULE THE PROMPT SETS. Neutral/absent curvature slots must ABSTAIN -- be
EXCLUDED from the kernel -- never counted as agreement; and neither the slots nor
their weights may be deleted or zeroed to game a metric. That is exactly what
ABSENT does here: the slot stays in the signature, keeps its declared range and
its full weight, and is simply not a measurement.

Every test below fails on the pre-C4 code.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechanisms.contracts.registries import ABSENT, is_absent
from mechanisms.fixed_features.derived_common import _canonical_curvature_measurements, _signed_log_level

X = [0.2, 0.5, 0.8]


def test_an_empty_turn_is_absent_not_the_median_level():
    """The core assertion: no turn -> ABSENT, not level levels//2."""
    import mechanisms.contracts._text as P
    median = P.CONTOUR_SEQ_LEVELS // 2
    # pre-C4 this exact input produced a sequence of 4s
    assert _signed_log_level(0.0, P.CONTOUR_SEQ_LEVELS,
                             math.pi / P.ORIENTATION_N_THETA) == median, \
        "the premise: zero curvature encodes to the median level"
    seq, _total, _cont = _canonical_curvature_measurements(
        [0, 0, 0], [0.0, 0.0, 0.0], X, False)
    assert all(is_absent(v) for v in seq), (
        "an empty turn was encoded as a level; the sequence is asserting "
        "flatness it did not measure: %r" % (seq[:5],))


def test_a_real_turn_is_still_measured():
    """The fix must not blank the measurement it is protecting."""
    seq, _total, _cont = _canonical_curvature_measurements(
        [0, 3, 0], [0.0, 1.2, 0.0], X, False)
    measured = [v for v in seq if not is_absent(v)]
    assert measured, "a real 1.2 rad turn left no measured slot"
    # and the slots it did not touch are still absent, not zero-level
    assert sum(1 for v in seq if is_absent(v)) > 0


def test_the_slot_count_is_unchanged():
    """No slot may be deleted: the arity is a contract with the registries."""
    import mechanisms.contracts._text as P
    seq, _t, _c = _canonical_curvature_measurements(
        [0, 0, 0], [0.0, 0.0, 0.0], X, True)
    assert len(seq) == P.CONTOUR_N_SEQ, (
        "abstention changed the arity (%d != %d); the rule says exclude, "
        "never delete" % (len(seq), P.CONTOUR_N_SEQ))
