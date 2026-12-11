"""M63 / D6 -- _wauc MUST average ranks for tied scores; top1 MUST be tie-aware.

Old bug: _wauc assigned distinct sequential ranks (i+1) to tied scores, breaking the
Mann-Whitney U statistic; top1 used a non-tie-aware max that could miss a truth tied at the top.
These tests FAIL on the old code.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import m62_metrics as M


def _rows(scores, truth_idx):
    """scores: list of floats; truth_idx: index that is the truth."""
    return [{"is_truth": i == truth_idx, "score": s} for i, s in enumerate(scores)]


def test_wauc_averages_ties():
    """Two positives and two negatives, all four scores EQUAL -> AUC must be exactly 0.5.
    The old distinct-rank code gives a non-0.5 value because ties get arbitrary ranks."""
    rows = _rows([0.5, 0.5, 0.5, 0.5], 0)  # one truth among four equal scores
    #: with one truth and three negatives, all tied: AUC = 0.5 by the tie definition
    auc = M._wauc(rows, "score")
    assert auc is not None
    assert abs(auc - 0.5) < 1e-12, "tied AUC must be 0.5, got %r" % auc


def test_wauc_tie_permutation_invariance():
    """AUC must be invariant to permutation of the candidate ORDER (truth assignment fixed)."""
    base = _rows([0.3, 0.7, 0.7, 0.2], 1)  # truth at score 0.7 (index 1)
    a = M._wauc(base, "score")
    #: same rows, reordered (truth still on the score-0.7 candidate)
    shuffled = [base[2], base[3], base[0], base[1]]
    b = M._wauc(shuffled, "score")
    assert a is not None and b is not None
    assert abs(a - b) < 1e-12, "AUC changed under permutation with ties: %r vs %r" % (a, b)


def test_top1_tie_aware():
    """Truth tied at the max with a non-truth: old max() picks the first (non-truth) -> miss.
    Tie-aware must count it as a hit."""
    rows = [{"is_truth": False, "score": 0.9},
            {"is_truth": True, "score": 0.9}]  # truth tied at the top, listed second
    hit, n_rk, hit_all, n_all = M.top1(rows, "score")
    assert hit == 1, "tie at the top with truth must be a hit, got %r" % hit
    assert n_rk == 1


def test_top1_no_tie_still_works():
    rows = [{"is_truth": False, "score": 0.4},
            {"is_truth": True, "score": 0.9}]
    hit, n_rk, hit_all, n_all = M.top1(rows, "score")
    assert hit == 1 and n_rk == 1
    rows2 = [{"is_truth": True, "score": 0.4},
             {"is_truth": False, "score": 0.9}]
    hit2, _, _, _ = M.top1(rows2, "score")
    assert hit2 == 0
