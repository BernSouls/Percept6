"""Metric helper checks for the paired recurrent-step probe report."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "work" / "tools")]
import m64_phase2r_recurrent_summary as summary


def test_auc_and_top1_treat_ties_as_half_credit():
    rows = [
        {"score": 0.9, "is_truth": True, "cand": "a", "bin": "N"},
        {"score": 0.4, "is_truth": True, "cand": "b", "bin": "N"},
        {"score": 0.9, "is_truth": False, "cand": "c", "bin": "N"},
        {"score": 0.2, "is_truth": False, "cand": "d", "bin": "N"},
    ]
    assert summary._auc(rows) == 0.625
    assert summary._top1(rows)
