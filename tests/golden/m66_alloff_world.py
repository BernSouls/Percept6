"""[M66 / Step 1] the §5.1 appendix world generator -- the golden's shared inputs.

Pure stdlib (no repo imports), so the SAME module serves two processes:

  * the one-off generator that ran against a CLEAN TEMP WORKTREE of `a2f4cbb`
    (pre-Step-1 code) to freeze `m66_alloff_a2f4cbb.json`, and
  * `tests/test_m66_alloff_golden.py`, which re-runs every config through the
    CURRENT aligner and requires 0/96 rows to differ on
    mapping / rounds_used / budget_exhausted.

`world(n, seed, ties)` (plan §5.1, pinned here): nodes ``range(n)`` /
``range(1000, 1000+n)``, chain + skip-2 edges labelled ``"CLS"`` on BOTH sides
(the identity correspondence is structure-preserving), the diagonal
``sim[i][i] = 0.9 + 0.02*rng.random()``, plus up to ``ties`` tie cells per row
at columns ``i + 2 .. i+6 (mod n)`` with a fresh draw of the same range -- the
ties are what give the swap pass real work (a tie can beat its row's diagonal
and steal a column, so the assignment lands off-diagonal and the coupled swaps
have something to trade).

`run_one` constructs the exact §5.1 call and normalises the result; `gca` and
`P` are PASSED IN so each process uses its own checkout's modules.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence, Tuple

#: seeds 0..15 x (n, ties, budget) x share {0.0, 0.10} = 96 golden rows.
CONFIGS: Tuple[Tuple[int, int, int], ...] = ((40, 2, 3000),
                                             (80, 3, 20000),
                                             (120, 4, 80000))
SHARES: Tuple[float, ...] = (0.0, 0.10)
SEEDS: Sequence[int] = tuple(range(16))
GOLDEN_FIELDS = ("mapping", "rounds_used", "budget_exhausted")


def world(n: int, seed: int, ties: int) -> Tuple[List[int], List[int], Tuple, Tuple, List[List[float]]]:
    """One deterministic planted-diagonal world (see the module docstring)."""
    rng = random.Random(seed)
    nodes_a = list(range(n))
    nodes_b = list(range(1000, 1000 + n))
    ordb = list(range(n))                      # planted order = the identity
    edges_a = tuple((i, j, "CLS") for i in range(n) for j in (i + 1, i + 2) if j < n)
    edges_b = tuple((1000 + i, 1000 + j, "CLS")
                    for i in range(n) for j in (i + 1, i + 2) if j < n)
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        sim[i][ordb[i]] = 0.9 + 0.02 * rng.random()
        for _ in range(ties):
            j = (i + 1 + rng.randrange(1, 6)) % n     # offset 2..6: never the diagonal
            sim[i][j] = 0.9 + 0.02 * rng.random()
    return nodes_a, nodes_b, edges_a, edges_b, sim


def run_one(gca: Any, P: Any, share: float,
            cfg: Tuple[int, int, int], seed: int) -> Dict[str, Any]:
    """The exact §5.1 call for one (share, config, seed), fields normalised."""
    n, ties, budget = cfg
    old = float(getattr(P, "MATCH_S5_SWAP_BUDGET_SHARE", 0.0))
    P.MATCH_S5_SWAP_BUDGET_SHARE = float(share)
    try:
        na, nb, ea, eb, sim = world(n, seed, ties)
        al = gca(na, nb, lambda u, v: 0.0, edges_a=ea, edges_b=eb,
                 systematicity_weight=0.5, rounds=4,
                 max_pair_evals=budget, sim=sim)
    finally:
        P.MATCH_S5_SWAP_BUDGET_SHARE = old
    return {"seed": int(seed), "n": int(n), "ties": int(ties),
            "budget": int(budget), "share": float(share),
            "mapping": {str(u): int(v) for u, v in sorted(al.mapping.items())},
            "rounds_used": int(al.rounds_used),
            "budget_exhausted": bool(al.budget_exhausted)}
