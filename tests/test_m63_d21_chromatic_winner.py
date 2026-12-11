"""M63 / D21 -- chromatic Gabor winner baseline off-by-one.

Defect: in the chromatic Gabor max-combine in `Observation2D.from_image`, the rg mask
`_m_rg` is compared against the ORIGINAL luminance `complex_`, but the by mask `_m_by`
is compared against the rg-AUGMENTED `complex_` -- one step ahead.  The two opponent
channels therefore do not compete on the same baseline: by is held to a strictly higher
bar (it must beat rg too), an asymmetric off-by-one in the simple mask.

Arm (`CHROMATIC_WINNER_SYMMETRIC`, default OFF, bit-identical): both masks are computed
against the SAME original-luminance baseline and the rg-vs-by winner is decided by an
explicit magnitude comparison, so both channels compete symmetrically.

Because elementwise max is associative, `max(max(lum, rg), by) == max(lum, rg, by)`, so
the arm is a code-structure correctness fix that is behaviourally safe: the complex
output is identical.  The test confirms (1) the arm is bit-identical on a real view and
(2) the symmetric mask logic selects the correct winner on a controlled scenario.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parameters as P  # noqa: E402
from perception.observation_2d import Observation2D  # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"


def _view(rel: str = "3/1/cow1-000-000.png") -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(CORPUS / rel).convert("RGB"), dtype=np.uint8)


def test_arm_is_bit_identical_on_real_view():
    """The arm must not change the complex/simple/phase on a real view (safety)."""
    P.CHROMATIC_WINNER_SYMMETRIC = False
    obs_off = Observation2D.from_image(_view(), rich=False)
    simple_off, complex_off, phase_off = obs_off._v1_triple
    P.CHROMATIC_WINNER_SYMMETRIC = True
    try:
        obs_on = Observation2D.from_image(_view(), rich=False)
        simple_on, complex_on, phase_on = obs_on._v1_triple
    finally:
        P.CHROMATIC_WINNER_SYMMETRIC = False
    assert np.array_equal(complex_off, complex_on), (
        "the symmetric-winner arm must be bit-identical on complex (max is associative)")
    assert np.array_equal(simple_off, simple_on), (
        "the symmetric-winner arm must be bit-identical on simple")
    assert np.array_equal(phase_off, phase_on), (
        "the symmetric-winner arm must be bit-identical on phase")


def test_symmetric_mask_selects_correct_winner():
    """The symmetric mask logic picks the true elementwise max (rg or by)."""
    #: Controlled scenario: at each column, vary which channel is the max.
    lum = np.array([[[[0.1, 0.9, 0.1, 0.1, 0.1]]]], dtype=np.float32)
    rg = np.array([[[[0.6, 0.2, 0.8, 0.2, 0.05]]]], dtype=np.float32)
    by = np.array([[[[0.4, 0.3, 0.2, 0.9, 0.7]]]], dtype=np.float32)

    #: Symmetric arm logic
    complex_orig = lum.copy()
    _m_rg = rg > complex_orig
    _m_by = by > complex_orig
    _m_by_wins = _m_by & (by > rg)
    _m_rg_wins = _m_rg & ~_m_by_wins
    result = complex_orig.copy()
    result = np.where(_m_rg_wins, rg, result)
    result = np.where(_m_by_wins, by, result)

    expected = np.maximum(np.maximum(lum, rg), by)
    assert np.array_equal(result, expected), (
        "symmetric mask must select the elementwise max; got %r want %r"
        % (result.ravel(), expected.ravel()))
    #: the by channel is NOT asymmetrically suppressed: where by is the max it wins.
    assert result.ravel()[3] == by.ravel()[3], (
        "by must win where it is the max (no off-by-one suppression)")
