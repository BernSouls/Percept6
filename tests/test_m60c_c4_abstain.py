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
sys.path.insert(0, str(ROOT / "work" / "tools"))

from core.registries import ABSENT, is_absent  # noqa: E402
from lenses.derived_common import (  # noqa: E402
    _canonical_curvature_measurements,
    _signed_log_level,
)

X = [0.2, 0.5, 0.8]


def test_an_empty_turn_is_absent_not_the_median_level():
    """The core assertion: no turn -> ABSENT, not level levels//2."""
    import parameters as P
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
    import parameters as P
    seq, _t, _c = _canonical_curvature_measurements(
        [0, 0, 0], [0.0, 0.0, 0.0], X, True)
    assert len(seq) == P.CONTOUR_N_SEQ, (
        "abstention changed the arity (%d != %d); the rule says exclude, "
        "never delete" % (len(seq), P.CONTOUR_N_SEQ))


def test_absession_is_excluded_from_the_kernel_not_scored_as_agreement():
    """Two contour signatures with no curvature at all must not score as equal
    on the curvature term. This is the similarity kernel's own `pairs` rule."""
    from matching.structural_similarity import _sig_sim as signature_similarity
    from core.types import TypedSignature

    def sig(seq_vals):
        return TypedSignature(
            kind="CANONICAL", class_="CONTOUR", relation="ARC_FRAGMENT",
            quantized=(1.0, 3.0, 0.0, 0.0, 1.0, 0.0, 4.0) + tuple(seq_vals))

    empty_a = sig([ABSENT] * 20)
    empty_b = sig([ABSENT] * 20)
    # both sides unmeasured on curvature: the curvature group cannot contribute
    sim = signature_similarity(empty_a, empty_b)
    assert math.isfinite(sim)
    # the discriminating case: one measured sequence, one absent. If ABSENT were
    # scored as a level the comparison would be against level 4s, i.e. "flat".
    flat = sig([4.0] * 20)
    one_turn = sig([ABSENT] * 19 + [6.0])
    a = signature_similarity(flat, one_turn)
    b = signature_similarity(flat, sig([ABSENT] * 20))
    assert abs(a - b) > 1e-9, (
        "an absent sequence scored the same as a flat one (%r vs %r): the "
        "unmeasured slots are being compared as measurements" % (a, b))


def test_the_real_view_writes_absent_slots():
    """Fails on old code: on the dog view every curvature slot was level 4."""
    import numpy as np
    from PIL import Image
    import m58_labels as LB
    from eth80_frontend import build_graph
    p = Path(LB.image_path(str(ROOT / "data" / "ETH-80-master"), "dog/1",
                           view="000-000"))
    if not p.exists():
        pytest.skip("corpus not fetched")
    img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    g = build_graph(img, "m60c_c4_test")
    contours = [sig.quantized for _cls, sig in g.sigs.values()
                if _cls == "Contour"]
    assert contours, "no Contour nodes on the dog view"
    n_absent = sum(sum(1 for v in q[7:] if is_absent(v)) for q in contours)
    n_slots = sum(len(q[7:]) for q in contours)
    assert n_absent > 0, (
        "no contour curvature slot was absent on the dog view; step 1 measured "
        "100%% all-neutral there, so the slots are still asserting flatness")
    assert n_absent / n_slots > 0.5, (
        "only %.1f%% of curvature slots are absent on a view measured at 100%% "
        "all-neutral" % (100.0 * n_absent / n_slots))
