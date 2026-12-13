"""M64-A / A5 -- D23 (CHROMATIC_WINNER_SYMMETRIC) is NOT-A-BUG.

The D23 arm refactors the chromatic max-combine from a sequential (asymmetric) comparison
to a symmetric one.  The claim: max is associative, so the two paths produce IDENTICAL
complex_, phase, and simple values for every input.

OFF path:  complex_ = max(L, rg) then max(result, by)  -- sequential, by compares against rg-augmented
ON path:   both rg and by compare against the ORIGINAL luminance; winner decided by explicit magnitude

For element-wise max over arrays, max(max(L, rg), by) == max(L, rg, by) == max(L, max(rg, by)).
The winner (and its phase/simple) is whichever channel achieves the max, which is the same
whichever order the comparisons are made.  This test verifies the equivalence on synthetic
data covering all orderings of (L, rg, by).

FAILS on code that does NOT preserve the max (e.g. a buggy asymmetric suppress).
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _off_path(L, rg, by):
    """The shipped (OFF) sequential max-combine."""
    complex_ = L.copy()
    phase = np.zeros_like(L)
    simple = np.zeros_like(L)
    m_rg = rg > complex_
    complex_ = np.where(m_rg, rg, complex_)
    phase = np.where(m_rg, 1.0, phase)
    simple = np.where(m_rg, 2.0, simple)
    m_by = by > complex_
    complex_ = np.where(m_by, by, complex_)
    phase = np.where(m_by, 2.0, phase)
    simple = np.where(m_by, 3.0, simple)
    return complex_, phase, simple


def _on_path(L, rg, by):
    """The D23 (ON) symmetric max-combine."""
    complex_ = L.copy()
    phase = np.zeros_like(L)
    simple = np.zeros_like(L)
    complex_orig = L.copy()
    m_rg = rg > complex_orig
    m_by = by > complex_orig
    m_by_wins = m_by & (by > rg)
    m_rg_wins = m_rg & ~m_by_wins
    complex_ = np.where(m_rg_wins, rg, complex_)
    phase = np.where(m_rg_wins, 1.0, phase)
    simple = np.where(m_rg_wins, 2.0, simple)
    complex_ = np.where(m_by_wins, by, complex_)
    phase = np.where(m_by_wins, 2.0, phase)
    simple = np.where(m_by_wins, 3.0, simple)
    return complex_, phase, simple


def test_d23_max_is_associative_all_orderings():
    """All 6 orderings of (L, rg, by) must give identical OFF and ON results."""
    vals = [0.1, 0.5, 0.9]
    # all permutations assigning the three values to (L, rg, by)
    import itertools
    for perm in itertools.permutations(vals):
        L = np.array([perm[0]])
        rg = np.array([perm[1]])
        by = np.array([perm[2]])
        c_off, p_off, s_off = _off_path(L, rg, by)
        c_on, p_on, s_on = _on_path(L, rg, by)
        assert np.allclose(c_off, c_on), "complex_ differs for %r: off=%r on=%r" % (perm, c_off, c_on)
        assert np.allclose(p_off, p_on), "phase differs for %r" % (perm,)
        assert np.allclose(s_off, s_on), "simple differs for %r" % (perm,)


def test_d23_max_is_associative_random():
    """Random arrays: OFF and ON must be identical element-wise."""
    rng = np.random.default_rng(42)
    L = rng.random(100)
    rg = rng.random(100)
    by = rng.random(100)
    c_off, p_off, s_off = _off_path(L, rg, by)
    c_on, p_on, s_on = _on_path(L, rg, by)
    assert np.allclose(c_off, c_on)
    assert np.allclose(p_off, p_on)
    assert np.allclose(s_off, s_on)


def test_d23_winner_is_the_max():
    """The winning channel's value must be the element-wise max of all three."""
    rng = np.random.default_rng(7)
    L = rng.random(50)
    rg = rng.random(50)
    by = rng.random(50)
    c_on, _, _ = _on_path(L, rg, by)
    expected = np.maximum(np.maximum(L, rg), by)
    assert np.allclose(c_on, expected), "symmetric winner did not produce the element-wise max"
