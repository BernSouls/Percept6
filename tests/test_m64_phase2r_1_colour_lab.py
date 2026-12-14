"""M64 Phase 2R.1 — CIELAB L*-swamping fix in the placement colour term.

The shipped colour term (PLACEMENT_NODE_COLOUR ON) scored ring vectors with
`np.dot` on unit-normalised (L/100, a/128, b/128) rows.  Because L is 0.4-1.0
while a, b sit near 0.05, the unit vector's DIRECTION is almost entirely
lightness: every pair's cosine pins at >= 0.998 and the chromatic channel ranks
on the fourth decimal.  M32 fixed this in `PC.d2`/`PC.similarity_lab` (a real
distance with a lightness weight `lam_L`); the matcher now stores RAW
`PC.features` and scores with `PC.similarity_lab` via `_colour_sim`.

The OFF path (PLACEMENT_NODE_COLOUR = False) is bit-identical: the colour term
returns the matrix untouched.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

import parameters as P  # noqa: E402
from matching import placement_content as PC  # noqa: E402
from matching.placement_matcher import _colour_sim  # noqa: E402


def _ring_vec(L: float, a: float, b: float) -> np.ndarray:
    """A (6,) ring vector: two identical rings of SCALED Lab (L/100, a/128, b/128).

    The arguments ARE the scaled values `PC.features` returns (L/100, a/128,
    b/128) -- NOT raw CIELAB.  (L=0.7, a=0.3, b=0) means L/100=0.7, a/128=0.3.
    """
    triple = (float(L), float(a), float(b))
    return np.array([triple[0], triple[1], triple[2],
                     triple[0], triple[1], triple[2]], dtype=np.float64)


def test_lam_l_and_sigma_parameters_exist():
    """The two new colour parameters exist with the documented defaults."""
    assert hasattr(P, "PLACEMENT_NODE_COLOUR_LAM_L")
    assert hasattr(P, "PLACEMENT_NODE_COLOUR_SIGMA")
    # lam_L default 0.0 = pure chrominance; sigma is the label-free constant.
    assert P.PLACEMENT_NODE_COLOUR_LAM_L == pytest.approx(0.0)
    assert P.PLACEMENT_NODE_COLOUR_SIGMA == pytest.approx(0.31561305491994285)


def test_lam_l_and_sigma_registered_in_frontend_switches():
    """Both new parameters move the matcher cache key."""
    import eth80_frontend as FE
    assert "PLACEMENT_NODE_COLOUR_LAM_L" in FE._FRONTEND_SWITCHES
    assert "PLACEMENT_NODE_COLOUR_SIGMA" in FE._FRONTEND_SWITCHES


def test_old_cosine_collapses_near_one_for_same_L_opposite_a():
    """The OLD method (np.dot on unit vectors) collapses: same L, opposite a
    still scores a high cosine, demonstrating the L*-swamping defect."""
    A = _ring_vec(0.7, +0.3, 0.0)
    B = _ring_vec(0.7, -0.3, 0.0)
    old_cos = float(PC.similarity(PC.unit(A[None, :]), PC.unit(B[None, :]))[0, 0])
    # The shipped defect: the cosine is dominated by the shared L component.
    assert old_cos > 0.5, "old cosine should be high (L*-swamped), got %r" % old_cos


def test_new_similarity_lab_does_not_collapse():
    """The NEW method (PC.similarity_lab via _colour_sim) does NOT collapse:
    same L, opposite a gives a LOW similarity, far from 0.998."""
    A = _ring_vec(0.7, +0.3, 0.0)
    B = _ring_vec(0.7, -0.3, 0.0)
    new_sim = _colour_sim(A, B)
    # The chromatic difference (a = +0.3 vs -0.3) must produce a LOW similarity.
    assert new_sim < 0.1, \
        "new similarity collapsed near 1.0 (got %r); L*-swamping not fixed" % new_sim
    assert not (0.99 <= new_sim <= 1.0), \
        "new similarity is in the collapse band [0.99, 1.0]"


def test_new_similarity_discriminates_better_than_old():
    """The new method discriminates the chromatic pair far better than the old."""
    A = _ring_vec(0.7, +0.3, 0.0)
    B = _ring_vec(0.7, -0.3, 0.0)
    old_cos = float(PC.similarity(PC.unit(A[None, :]), PC.unit(B[None, :]))[0, 0])
    new_sim = _colour_sim(A, B)
    assert new_sim < old_cos, \
        "new similarity (%r) must be lower than old cosine (%r)" % (new_sim, old_cos)


def test_same_colour_pair_scores_high():
    """A pair with the SAME colour (same L, a, b) scores high under the new
    method -- the fix preserves true matches, only removes the collapse."""
    A = _ring_vec(0.7, +0.3, 0.0)
    same = _ring_vec(0.7, +0.3, 0.0)
    assert _colour_sim(A, same) > 0.9, \
        "identical colour pair should score > 0.9, got %r" % _colour_sim(A, same)


def test_pure_chrominance_lam_l_zero_excludes_lightness():
    """With lam_L = 0.0 (pure chrominance), two vectors with the same chroma
    but different L score the SAME as identical chroma -- lightness is excluded."""
    A = _ring_vec(0.7, +0.3, 0.0)
    B_diff_L = _ring_vec(0.9, +0.3, 0.0)   # same chroma, different L
    # With lam_L = 0.0, the L difference does not enter d2, so the similarity
    # equals the identical-chroma case.
    assert _colour_sim(A, B_diff_L) == pytest.approx(_colour_sim(A, A), abs=1e-9)


def test_lam_l_025_penalises_lightness_difference():
    """With lam_L = 0.25 (M32 default), a lightness difference DOES reduce the
    similarity -- the weight is active, not ignored."""
    A = _ring_vec(0.7, +0.3, 0.0)
    B_diff_L = _ring_vec(0.9, +0.3, 0.0)
    sim_lam025 = PC.similarity_lab(
        A[None, :], B_diff_L[None, :], P.PLACEMENT_NODE_COLOUR_SIGMA, 0.25)[0, 0]
    sim_lam0 = PC.similarity_lab(
        A[None, :], B_diff_L[None, :], P.PLACEMENT_NODE_COLOUR_SIGMA, 0.0)[0, 0]
    assert sim_lam025 < sim_lam0, \
        "lam_L=0.25 must penalise the L difference more than lam_L=0.0"


def test_colour_matcher_stores_raw_not_unit():
    """The matcher's colour cache stores RAW features, not unit vectors."""
    import inspect
    import matching.placement_matcher as PM
    src = inspect.getsource(PM._side_colour)
    assert "PC.features(img, places)" in src
    assert "PC.unit(PC.features" not in src, \
        "_side_colour still normalises the ring vector (L*-swamping defect)"


def test_colour_scoring_uses_similarity_lab_not_npdot():
    """The scoring sites use _colour_sim (PC.similarity_lab), not np.dot."""
    import inspect
    import matching.placement_matcher as PM
    src = inspect.getsource(PM)
    # No np.dot(ca, cb) at the colour scoring sites.
    assert "np.dot(ca, cb)" not in src, \
        "a colour scoring site still uses the L*-swamping np.dot"
    assert "_colour_sim(ca, cb)" in src
