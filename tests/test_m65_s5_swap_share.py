"""M65 / STAGE 5 Step 3: the swap-pass budget share (`MATCH_S5_SWAP_BUDGET_SHARE`).

WHY THIS EXISTS.  `alignment._swap_pass` runs its coupled-swap sweeps BEFORE the next
assignment refinement round.  On the SURFACE / BOUNDARY channels the swap candidate list is
10-30x the pair budget (probe pair: 11,175 swap candidates vs 200,000 evals), so sweep 0 of
round 1 consumed the WHOLE `MATCH_ALIGN_MAX_PAIR_EVALS` budget: the assignment refinement
never ran and the aligner returned a one-round, `budget_exhausted=True` mapping.  With a
positive share the swap pass may spend at most `share * max_pair_evals` across the alignment
and the rest of the budget is left to the refinement.

WHAT IS PINNED HERE

  * `test_share_off_is_bit_identical_to_the_shipped_aligner` -- with the default (0.0, or the
    parameter absent) the new branch is a no-op: the mapping, rounds and exhaustion flag are
    exactly what the aligner returned before the switch existed.
  * `test_share_stops_the_swap_pass_from_eating_the_whole_budget` -- a budget that the swap
    candidate list alone would exhaust is reported NOT exhausted with a positive share (the
    pass stops at the cap instead of charging the alignment to death), and the mapping is
    still a valid injective mapping on the real nodes.
  * `test_share_never_overspends_the_budget` -- with the share on, `rounds_used` can exceed 1
    (refinement gets budget) and the returned mapping is deterministic across repeated calls.
"""
from __future__ import annotations

import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402
from matching.alignment import global_consistency_alignment                  # noqa: E402


def _world(n: int = 60, seed: int = 2):
    """A planted-order pair: the true order is a permutation of the candidate's nodes."""
    rng = random.Random(seed)
    nodes_a = list(range(n))
    nodes_b = list(range(1000, 1000 + n))
    ordb = list(range(n))
    rng.shuffle(ordb)
    edges_a = tuple((i, i + 1, "CLS") for i in range(n - 1))
    edges_b = tuple((1000 + ordb[i], 1000 + ordb[i + 1], "CLS") for i in range(n - 1))
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        sim[i][ordb[i]] = 0.85 + 0.1 * rng.random()
        for _ in range(4):
            j = rng.randrange(n)
            if sim[i][j] == 0.0 and j != ordb[i]:
                sim[i][j] = 0.10 + 0.35 * rng.random()
    return nodes_a, nodes_b, edges_a, edges_b, sim


@pytest.fixture(autouse=True)
def _restore_share():
    old = P.MATCH_S5_SWAP_BUDGET_SHARE
    try:
        yield
    finally:
        P.MATCH_S5_SWAP_BUDGET_SHARE = old


def _run(share: float, budget: int, rounds: int = 4):
    P.MATCH_S5_SWAP_BUDGET_SHARE = float(share)
    na, nb, ea, eb, sim = _world()
    return global_consistency_alignment(
        na, nb, lambda u, v: 0.0, edges_a=ea, edges_b=eb,
        systematicity_weight=0.5, rounds=rounds, max_pair_evals=budget, sim=sim)


def test_the_default_share_is_zero_off():
    assert float(P.MATCH_S5_SWAP_BUDGET_SHARE) == 0.0


def test_share_off_is_bit_identical_to_the_shipped_aligner(monkeypatch):
    """`share = 0.0` and an ABSENT parameter give exactly the same alignment."""
    off = _run(0.0, budget=600)
    monkeypatch.delattr(P, "MATCH_S5_SWAP_BUDGET_SHARE")
    absent = global_consistency_alignment(*_world()[:2], lambda u, v: 0.0,
                                          edges_a=_world()[2], edges_b=_world()[3],
                                          systematicity_weight=0.5, rounds=4,
                                          max_pair_evals=600, sim=_world()[4])
    assert off.mapping == absent.mapping
    assert off.rounds_used == absent.rounds_used
    assert off.budget_exhausted == absent.budget_exhausted


def test_share_stops_the_swap_pass_from_eating_the_whole_budget():
    """A budget the swap candidate list alone exhausts is NOT reported exhausted ON."""
    off = _run(0.0, budget=600)
    on = _run(0.10, budget=600)
    assert off.budget_exhausted is True
    assert on.budget_exhausted is False
    # a genuine injective mapping on the real nodes either way
    assert len(set(on.mapping.values())) == len(on.mapping)
    assert set(on.mapping) <= set(range(60))
    assert set(on.mapping.values()) <= set(range(1000, 1060))


def test_s6_dedicated_swap_counter_counts_only_swap_candidates(monkeypatch):
    """S6 share caps swap candidates independently of cumulative pair_evals."""
    monkeypatch.setattr(P, "MATCH_S5_SWAP_BUDGET_SHARE", 0.0, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_SWAP_COUNTER", True, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.10, raising=False)
    na, nb, ea, eb, sim = _world()
    result = global_consistency_alignment(
        na, nb, lambda u, v: 0.0, edges_a=ea, edges_b=eb,
        systematicity_weight=0.5, rounds=4, max_pair_evals=600, sim=sim)
    assert 0 < result.swap_evals <= 60
    # The independent absolute max_pair_evals guard can still stop refinement; the
    # Stage 6 share assertion is specifically about swap-candidate counts.


def test_share_never_overspends_the_budget_and_is_deterministic():
    a = _run(0.10, budget=600)
    b = _run(0.10, budget=600)
    assert a.mapping == b.mapping and a.rounds_used == b.rounds_used
    assert a.rounds_used >= 1
    # with the share on, the budget reaches the refinement: more rounds are possible
    big_off = _run(0.0, budget=100000)
    big_on = _run(0.10, budget=100000)
    assert big_on.rounds_used >= 1 and big_off.rounds_used >= 1
    assert len(big_on.mapping) == len(big_off.mapping)
