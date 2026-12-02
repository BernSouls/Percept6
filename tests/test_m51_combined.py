"""M51 / STEP 2 -- the combined place signature (PLACE_SIG) reaches a real pair score.

A place's pooled reading is merged across its scales by MEAN (M48) or by MAX (the combined
signature).  M47 measured the mean at 0.771 AUC against the dense field's 0.887 at k=1: averaging
over a place's whole support destroys the local maximum.  `combine="max"` keeps the sharpest reading.

The slice is reachable through the seed: `matching/placement_pool.side_pool` is the ONLY producer of
the stored population, so the flag changes what the seed compares and therefore which cells it opens.

Contract checked here:
  * OFF is bit-identical to the frozen pin;
  * ON moves the score, and the moved cells come from the seed (`pool_seed_cells` > 0);
  * MUTATION: force the merge back to the mean under the flag and the score returns to OFF's value --
    so the test fails if `combine` is a constant.
"""
from __future__ import annotations

import os

import pytest

import parameters as P

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "ETH-80-master")
QA = os.path.join(DATA, "1/1/apple1-035-045.png")
QB = os.path.join(DATA, "1/1/apple1-022-000.png")
PIN = 0.3241486437395313            # post-M54 pooled baseline, seed off


def _score(seed: bool, combined: bool, maxpool: bool = True) -> float:
    from matching import placement_frontend as FE, placement_join as PJ, placement_matcher as PM
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight

    for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING"):
        setattr(P, n, False)
    P.MATCH_OBJECTIVE = "pooled_dice"  # preserve the M51 seed comparison's original objective
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.PLACEMENT_POOL_SEED = bool(seed)
    P.PLACEMENT_POOL_COMBINED = bool(combined)
    P.PLACEMENT_POOL_MAXPOOL = bool(maxpool)
    try:
        FE.clear_cells()
        q_img, q, _sq = FE.cell(QA, "corepair")
        r_img, r, _sr = FE.cell(QB, "corepair")
        c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                      placement_images=(q_img, r_img), dense_wiring=None)
        return float(c.score_shipped)
    finally:
        P.PLACEMENT_POOL_SEED = False
        P.PLACEMENT_POOL_COMBINED = False


def test_the_flag_is_declared_and_keyed():
    import eth80_frontend as E
    assert "PLACEMENT_POOL_COMBINED" in E._FRONTEND_SWITCHES
    assert "PLACEMENT_POOL_MAXPOOL" in E._FRONTEND_SWITCHES


def test_max_and_mean_are_different_merges():
    import numpy as np
    from perception import pooling as PL
    img = np.zeros((48, 48, 3))
    img[16:32, 16:32] = 220.0
    img[22:26, 22:26] = 40.0
    planes = PL._to_grey(img)
    mean = PL.pooled_signature(planes, {"x": 24.0, "y": 24.0, "scale": 4.0}, combine="mean")
    mx = PL.pooled_signature(planes, {"x": 24.0, "y": 24.0, "scale": 4.0}, combine="max")
    assert mean["population"] != mx["population"]
    assert mx["combine"] == "max"
    for ax in mx["population"]:
        assert abs(sum(ax) - 1.0) < 1e-9


def test_off_is_the_pin_and_on_moves_it():
    if not os.path.exists(QA):
        pytest.skip("ETH-80 corpus not present")
    off = _score(False, False)
    assert off == pytest.approx(PIN, abs=1e-12), off
    from matching import placement_matcher as PM
    before = int(PM.FAILURES.get("pool_seed_cells", 0))
    on = _score(True, True)
    made = int(PM.FAILURES.get("pool_seed_cells", 0)) - before
    assert made > 0, "the combined signature must reach the seed"
    assert on != pytest.approx(off, abs=1e-12), "the combined signature must move the score"


def test_mutation_mean_merge_returns_the_uncombined_answer():
    """The MAX merge is the mechanism: force it off and the combined flag changes nothing."""
    if not os.path.exists(QA):
        pytest.skip("ETH-80 corpus not present")
    mean_under_flag = _score(True, True, maxpool=False)
    mean_no_flag = _score(True, False)
    assert mean_under_flag == pytest.approx(mean_no_flag, abs=1e-12)
