"""M48 / Step 3 -- THE VERTICAL SLICE, as a test that would fail if the mechanism were faked.

The pooled signature has to reach a real pair score: image -> side/record -> place content -> SEED
that can CREATE a candidate -> alignment -> score.  This test runs the shipped sparse path on one
real pinned pair and checks three things, in this order:

  1. OFF is bit-identical to the post-M54 pooled pin (`0.3241486437395313`) -- the flag cannot leak;
  2. ON moves the score, and the movement is produced by cells the kernel had at zero
     (`placement_matcher.FAILURES["pool_seed_cells"] > 0`);
  3. MUTATION: replace the population comparison with a constant and the score changes -- the test
     fails if the comparison is faked.
"""
from __future__ import annotations

import os

import pytest

import parameters as P

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "ETH-80-master")
QA = os.path.join(DATA, "1/1/apple1-035-045.png")
QB = os.path.join(DATA, "1/1/apple1-022-000.png")
PIN = 0.3241486437395313  # post-M54 FIX-2 baseline; M39/M52's 0.331838 pin is superseded


def _score(seed: bool, alpha: float) -> float:
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import placement_matcher as PM
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight

    for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING"):
        setattr(P, n, False)
    P.MATCH_OBJECTIVE = "pooled_dice"  # this test exercises the retained M48 seed path
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.PLACEMENT_POOL_SEED = bool(seed)
    P.PLACEMENT_POOL_SEED_ALPHA = float(alpha)
    try:
        FE.clear_cells()
        q_img, q, _sq = FE.cell(QA, "corepair")
        r_img, r, _sr = FE.cell(QB, "corepair")
        c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                      placement_images=(q_img, r_img), dense_wiring=None)
        return float(c.score_shipped)
    finally:
        P.PLACEMENT_POOL_SEED = False
        P.PLACEMENT_POOL_SEED_ALPHA = 0.05


@pytest.fixture(scope="module")
def off() -> float:
    if not os.path.exists(QA):
        pytest.skip("ETH-80 corpus not present")
    return _score(False, 0.05)


def test_off_is_the_frozen_pin(off):
    assert off == pytest.approx(PIN, abs=1e-12)


def test_on_moves_the_score_through_cells_the_kernel_masked(off):
    from matching import placement_matcher as PM
    before = dict(PM.FAILURES)
    on = _score(True, 0.05)
    made = int(PM.FAILURES.get("pool_seed_cells", 0)) - int(before.get("pool_seed_cells", 0))
    assert made > 0, "the seed must open cells the kernel had at zero"
    assert on != off
    assert abs(on - off) > 1e-6


def test_mutation_a_constant_comparison_does_not_reproduce_the_score(off):
    """MUTATION: replace the population comparison with a CONSTANT and the score must move.

    The mechanism is not "open a cell": it is "open the cell the pooled populations AGREE on".  With
    the overlap matrix forced to a constant, the seed opens the same NUMBER of cells and the score is
    a different number -- so the test fails if the comparison is faked.  (Note what alpha does not
    do: an opened cell is scored by the LLR stage whether it was opened at 0.0 or at alpha*value,
    which is why this mutation targets WHICH cells open, not at what value.)
    """
    from core import population as POP
    real = POP.population_overlap_matrix

    def constant(pop_a, pop_b, axes):
        import numpy as np
        return np.full((len(pop_a), len(pop_b)), 0.9, dtype=float)

    POP.population_overlap_matrix = constant
    try:
        faked = _score(True, 0.05)
    finally:
        POP.population_overlap_matrix = real
    honest = _score(True, 0.05)
    assert faked != pytest.approx(honest, abs=1e-9), "a constant comparison must not pass"
    assert faked != pytest.approx(off, abs=1e-9)
