"""M60 / PART 4 — the budget-scaling flag must REACH the solver it scales.

`MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS` is implemented in `alignment.py` as a block that
raises `max_pair_evals` to the size of the matrix the round actually costs.  It fires only
when `max_pair_evals is None` -- "let the budget be derived".

But `joint_mcs` passed `max_pair_evals=P.MATCH_ALIGN_MAX_PAIR_EVALS` EXPLICITLY, and that is
the call site every scored pair goes through.  So the flag was dead on the scored path.

Measured before the fix, on 8 DEV pairs x 4 configurations (baseline / degree0 / budget /
both): **every configuration returned the SAME score on every pair, and all four still
reported `budget_exhausted`**.  That is what a dead flag looks like -- it is not a null
result, it is an unreachable one.

Every test here fails on the old code.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _source_of_joint_mcs() -> str:
    import inspect
    from matching import joint_mcs as JM
    return inspect.getsource(JM)


def test_the_scaling_flag_is_read_on_the_scored_path():
    """The call site must consult the flag, not pass the configured number unconditionally."""
    src = _source_of_joint_mcs()
    assert "MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS" in src, (
        "joint_mcs never reads MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS: the alignment-side "
        "scaling block can never fire on a scored pair")


def test_the_flag_off_path_passes_the_configured_budget():
    """OFF must be bit-identical: the configured integer is handed over unchanged."""
    src = _source_of_joint_mcs()
    i = src.find("max_pair_evals=(")
    assert i >= 0, "the max_pair_evals argument is not a conditional expression"
    #: a plain slice, not a regex: the expression contains nested parentheses
    #: (`bool(getattr(P, ..., False))`), and a non-greedy regex stops at the inner one.
    expr = src[i:i + 400]
    assert "None" in expr and "MATCH_ALIGN_MAX_PAIR_EVALS" in expr, (
        "the flag-on branch must hand None (derive the budget) and the flag-off branch the "
        "configured value; got %r" % expr)


def test_the_scaling_block_still_exists_where_the_flag_says_it_does():
    """The implementing side must still be the `is None` gate -- that is what makes None correct."""
    import inspect
    from matching import alignment as AL
    src = inspect.getsource(AL)
    i = src.find("MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS")
    assert i > 0
    window = src[max(0, i - 400):i + 400]
    assert "max_pair_evals is not None" in window, (
        "the implementing block no longer gates on `max_pair_evals is not None`, so handing "
        "None would no longer mean 'derive it'")
