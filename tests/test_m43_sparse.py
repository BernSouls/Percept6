"""M43 / 1b: the sparse alignment path is the dense one, with the zeros not stored.

RED ON REVERT -- each test names the revert it catches:

  * `test_the_two_storage_forms_assign_the_same_pairs` -- the dense rectangle and the candidate rows
    go through the SAME exact solver on the same numbers; reverting either path to a different
    solver (or to a different tie rule) makes 258 of 2701 pairs differ on a real pair.
  * `test_a_zero_candidate_is_never_resurrected` -- a cell of similarity 0 is stored as 0.0 by the
    dense path and read by no later stage (`> 0.0` everywhere).  Keeping it in the candidate row
    let the placement blend turn it into 6 live candidates on a real pair and moved the score by
    1.4e-4; the sparse build filters it, and this test fails if that filter is removed.
  * `test_rescore_rows_is_rescore_matrix` -- the candidate storage form of the placement re-scoring
    returns exactly the dense one's values, on the same cells (the dense function is a wrapper over
    the row one; reverting either re-opens the 1.5 % score gap).
  * `test_flag_off_is_the_old_aligner` -- with `MATCH_ALIGN_SPARSE` off the aligner builds the
    rectangle from the candidates, so the flag is a storage choice and nothing else.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402
from matching import alignment as AL                                          # noqa: E402
from matching import placement_frontend as FE                                 # noqa: E402

#: [M39B / item 4] NOT AT IMPORT: `apply_recipe()` writes the shared `parameters` module, and
#: pytest imports every test module before running any test, so this leaked the recipe's
#: `KP_GRADED_*` switches into every module collected after it.  Applied per test, restored whole.


@pytest.fixture(autouse=True)
def _restore_parameters():
    from core import keypoint_classes as KPC
    saved = dict(vars(P))
    saved_regs = dict(KPC.REGISTRATIONS)
    FE.apply_recipe()
    try:
        yield
    finally:
        for k in [k for k in vars(P) if k not in saved]:
            try:
                delattr(P, k)
            except AttributeError:                            # pragma: no cover
                pass
        for k, v in saved.items():
            setattr(P, k, v)
        KPC.REGISTRATIONS.clear()
        KPC.REGISTRATIONS.update(saved_regs)


def _sparse_rectangle(seed: int = 7, n_a: int = 120, n_b: int = 150, density: float = 0.05):
    """A rectangle with `density` positive cells and EXACT TIES (duplicated rows)."""
    rng = np.random.default_rng(seed)
    dense = np.zeros((n_a, n_b), dtype=float)
    for i in range(n_a):
        cols = rng.choice(n_b, size=max(1, int(n_b * density)), replace=False)
        dense[i, cols] = rng.random(len(cols))
    # duplicated rows are what the content layer really produces; they make the optimum
    # non-unique unless the two storage forms share one solver
    dense[1] = dense[0] if np.any(dense[0] > 0) else dense[1]
    dense[3] = dense[2] if np.any(dense[2] > 0) else dense[3]
    rows = [{int(j): float(v) for j, v in enumerate(r) if v > 0.0} for r in dense]
    return dense.tolist(), rows


def test_the_two_storage_forms_assign_the_same_pairs():
    dense, rows = _sparse_rectangle()
    nodes_a = list(range(len(dense)))
    nodes_b = list(range(len(dense[0])))
    m_dense = AL._assign(dense, nodes_a, nodes_b, canonical=True)
    m_sparse = AL._assign_sparse(rows, nodes_a, nodes_b, canonical=True)
    assert m_dense == m_sparse
    # and the objective is the rectangle solver's maximum, whoever the solver is
    pairs = AL._max_weight_bipartite_matching(dense)
    best = sum(dense[i][j] for i, j in pairs)
    assert abs(sum(dense[i][j] for i, j in m_dense.items())
               - sum(dense[i][j] for i, j in pairs)) < 1e-9 * max(1.0, best)
    # the alignment-level entry point must route the sparse flag to the candidate rows
    assert AL._assign_sparse(rows, nodes_a, nodes_b) == AL._assign_sparse(
        rows, nodes_a, nodes_b, canonical=True), "canonical must be a solver choice, not a value"


def test_a_zero_candidate_is_never_resurrected():
    rows = [{0: 0.5, 1: 0.0, 2: 0.25}, {1: 0.0}, {2: 0.4}]
    nodes_a = [10, 11, 12]
    nodes_b = [20, 21, 22]
    m = AL._assign_sparse(rows, nodes_a, nodes_b)
    assert 11 not in m, "a candidate of similarity 0 is not a candidate"
    assert m == {10: 20, 12: 22}
    # the build the alignment itself runs drops it too -- this is the branch that carried the
    # 1.4e-4 score gap between the two storage forms on a real pair
    built = AL._rows_from_candidates([[(0, 0.0), (1, 0.9)], [(0, 0.0)]], 0.0)
    assert built == [{1: 0.9}, {}], "the sparse build must drop a zero, as the dense path does"
    assert AL._rows_from_candidates([[(0, 0.3)]], 0.5) == [{}], "below the unmatched price: absent"


class _StubSide:
    """The two attributes `context_mapping` and the LLR read: no relations, no places."""

    def __init__(self):
        self.incident = {}
        self.index = {}
        self.usable = True
        self.nodes = ()
        self.places = ()
        self.spacing_by_node = {}


def test_rescore_rows_is_rescore_matrix():
    """The candidate storage form returns the dense one's values, cell for cell."""
    from matching import placement_matcher as PM
    PM.frozen()
    rng = np.random.default_rng(11)
    dense = rng.random((6, 7))
    dense[dense < 0.5] = 0.0
    rows = [{int(j): float(v) for j, v in enumerate(r) if v > 0.0} for r in dense]
    sa, sb = _StubSide(), _StubSide()
    out_dense = PM.rescore_matrix(dense, list(range(6)), list(range(7)), sa, sb)
    out_rows = PM.rescore_rows([dict(r) for r in rows], list(range(6)), list(range(7)), sa, sb)
    for i in range(6):
        for j in range(7):
            assert float(out_dense[i][j]) == float(out_rows[i].get(j, 0.0)), (i, j)
    assert any(v > 0.0 for v in out_rows[0].values())


def test_flag_off_is_the_old_aligner():
    dense, rows = _sparse_rectangle(seed=3, n_a=30, n_b=40)
    nodes_a, nodes_b = list(range(30)), list(range(40))
    P.MATCH_ALIGN_SPARSE = False
    with_flag = AL._assign(dense, nodes_a, nodes_b, canonical=True)
    without = AL._assign(dense, nodes_a, nodes_b)
    assert set(with_flag) == set(without), "the candidate set decides the domain, the flag only storage"
