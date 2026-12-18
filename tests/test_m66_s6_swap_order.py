"""[M66 / Step 1, done-criterion (b)] the S6 counter's swap-candidate priority.

When the dedicated counter is ON, `_swap_pass` orders candidates by the
deterministic raw-gain proxy (`_swap_priority_order`) instead of the old
`swap_pass_index % len(cands)` rotation, and a BINDING share cap therefore
spends itself across the whole node-id space instead of starving the ids the
rotating cutoff happened to abandon.

The world: an identity chain (both sides, "CLS") with EVERY adjacent pair
cross-wired both ways at 0.95 against a 0.90 diagonal.  The assignment lands
off-diagonal, the swap pass trades it back toward identity, and the priority
band that a share cap truncates walks the node ids in a spread the rotation
never guaranteed.  The cap must actually bind: `swap_capped`, and fewer
evaluated than offered candidates.
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import parameters as P                                                       # noqa: E402
from matching.alignment import (                                             # noqa: E402
    _swap_priority_order, global_consistency_alignment)

N = 16
BUDGET = 10000
SHARE = 0.008                    # cap 80: binds mid-window (natural run = 36)


def _world():
    nodes_a = list(range(N))
    nodes_b = list(range(1000, 1000 + N))
    edges_a = tuple((i, i + 1, "CLS") for i in range(N - 1))
    edges_b = tuple((1000 + i, 1000 + i + 1, "CLS") for i in range(N - 1))
    sim = [[0.0] * N for _ in range(N)]
    for i in range(N):
        sim[i][i] = 0.9
    for i in range(N - 1):
        sim[i][i + 1] = 0.95
        sim[i + 1][i] = 0.95
    return nodes_a, nodes_b, edges_a, edges_b, sim


def _run():
    na, nb, ea, eb, sim = _world()
    return global_consistency_alignment(
        na, nb, lambda u, v: 0.0, edges_a=ea, edges_b=eb,
        systematicity_weight=0.5, rounds=4, max_pair_evals=BUDGET, sim=sim)


@pytest.fixture(autouse=True)
def _counter_on():
    old = (P.MATCH_S6_SWAP_COUNTER, P.MATCH_S6_SWAP_BUDGET_SHARE)
    P.MATCH_S6_SWAP_COUNTER = True
    P.MATCH_S6_SWAP_BUDGET_SHARE = SHARE
    try:
        yield
    finally:
        (P.MATCH_S6_SWAP_COUNTER, P.MATCH_S6_SWAP_BUDGET_SHARE) = old


def test_cap_binding_candidates_span_all_four_node_id_quartiles():
    al = _run()
    #: the share cap is what stopped the search -- not the plain budget.
    assert al.swap_capped is True
    assert 0 < al.swap_cand_evaluated < al.swap_cand_total
    ids = al.swap_cand_evaluated_ids
    assert len(ids) == al.swap_cand_evaluated
    quart = [0, 0, 0, 0]
    for u1, u2 in ids:
        assert u1 < u2
        quart[u1 * 4 // N] += 1
    shares = [c / len(ids) for c in quart]
    assert min(shares) >= 0.10, (
        "a cap-binding swap run starved a node-id quartile: %s (ids=%s)"
        % (shares, ids))


def test_the_capped_run_is_deterministic():
    a, b = _run(), _run()
    assert a.swap_capped == b.swap_capped
    assert a.swap_cand_total == b.swap_cand_total
    assert a.swap_cand_evaluated == b.swap_cand_evaluated
    assert a.swap_cand_evaluated_ids == b.swap_cand_evaluated_ids
    assert a.mapping == b.mapping


def test_priority_order_is_descending_raw_proxy_and_input_order_independent():
    mp = {0: 10, 1: 11, 2: 12, 3: 13}
    cells = {
        (0, 11): 0.9, (1, 10): 0.9, (0, 10): 0.1, (1, 11): 0.1,   # (0,1): +1.6
        (2, 13): 0.5, (3, 12): 0.5, (2, 12): 0.4, (3, 13): 0.4,   # (2,3): +0.2
        (1, 12): 0.3, (2, 11): 0.3, (1, 11): 0.1, (2, 12): 0.4,   # (1,2): +0.1
    }

    def raw(u, v):
        return float(cells.get((u, v), 0.0))

    cands = [(1, 2), (2, 3), (0, 1)]
    want = [(0, 1), (2, 3), (1, 2)]
    assert _swap_priority_order(cands, mp, raw) == want
    assert _swap_priority_order(list(reversed(cands)), mp, raw) == want
    # every proxy ties -> the (u1, u2) tie-break alone decides, still deterministic
    assert _swap_priority_order(cands, mp, lambda u, v: 0.0) == [
        (0, 1), (1, 2), (2, 3)]
    # an unmapped candidate proxies -inf: evaluated last, never first
    assert _swap_priority_order([(0, 1), (7, 8)], mp, raw) == [(0, 1), (7, 8)]
