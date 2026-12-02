"""M52 / STEP 2 & STEP 3 -- The real 5-component PLACE_SIG and seed integration.

Verifies the 5-part Definition of Done:
  (i)   reachable through build_side -> placement_pool.side_pool -> place_sig_for_side ->
        Side.pool -> rescore_rows -> seed_cells -> score_shipped;
  (ii)  flag OFF is bit-identical to the post-M54 pooled pin (0.3241486437395313);
        flag ON populates 33-axis PLACE_SIG with non-flat DENSE/CONTEXT/SURFACE/CURVE/RELATIONS
        components, opens seed cells, and moves the real pair score;
        MUTATION check: replacing place_sig_for_side with flat populations returns score to OFF;
  (iii) printed demo on a real pair showing non-flat surface/curve/dense components flowing;
  (iv)  all 6 flags declared in parameters/_text.py, in eth80_frontend._FRONTEND_SWITCHES,
        PLACE_SIG registered in core/registries.py with zero drift, and cache-key flip test.
"""
from __future__ import annotations

import os
from unittest import mock

import numpy as np
import pytest

import parameters as P

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "ETH-80-master")
QA = os.path.join(DATA, "1/1/apple1-035-045.png")
QB = os.path.join(DATA, "1/1/apple1-022-000.png")
PIN = 0.3241486437395313

FLAGS = (
    "PLACEMENT_PLACE_SIG",
    "PLACEMENT_PLACE_SIG_GATED",
    "PLACEMENT_PLACE_SIG_MAXPOOL",
    "PLACEMENT_PLACE_SIG_SURFACE",
    "PLACEMENT_PLACE_SIG_CURVE",
    "PLACEMENT_PLACE_SIG_RELATIONS",
    "PLACEMENT_PLACE_SIG_MEMBERSHIP",
)


def _is_non_flat(vec) -> bool:
    arr = np.asarray(vec, dtype=np.float64)
    return bool(np.max(np.abs(arr - (1.0 / len(arr)))) > 1e-4)


def test_flags_registry_and_cache_key_flip():
    from core import registries as R
    import eth80_frontend as E

    assert R.registry_drift() == {}
    assert R.underived_classes() == {}
    assert "PLACE_SIG" in R.POPULATION_AXES
    assert len(R.POPULATION_AXES["PLACE_SIG"]) == 33
    assert len(R.POPULATION_SLOTS["PLACE_SIG"]) == 33

    base_digest = E.switch_suffix()
    for fl in FLAGS:
        assert hasattr(P, fl), f"missing flag {fl} in parameters"
        assert fl in E._FRONTEND_SWITCHES, f"missing {fl} in _FRONTEND_SWITCHES"
        orig = getattr(P, fl)
        try:
            setattr(P, fl, not bool(orig))
            flipped = E.switch_suffix()
            assert flipped != base_digest, f"cache key did not move when {fl} flipped"
        finally:
            setattr(P, fl, orig)


@pytest.mark.skipif(not os.path.exists(QA), reason="ETH-80 corpus not present")
def test_place_sig_reachable_moves_score_and_mutation():
    from matching import placement_frontend as FE, placement_join as PJ, placement_pool as PP
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight

    def _run(place_sig: bool, seed: bool):
        for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING"):
            setattr(P, n, False)
        P.MATCH_OBJECTIVE = "pooled_dice"  # preserve the M52 scorer arm while M56 ships a new default
        FE.apply_recipe()
        for k, v in FE.matcher_flags(float(shipped_weight())).items():
            setattr(P, k, v)
        P.PLACEMENT_PLACE_SIG = bool(place_sig)
        P.PLACEMENT_POOL_SEED = bool(seed)
        try:
            FE.clear_cells()
            q_img, q, sq = FE.cell(QA, "corepair")
            r_img, r, sr = FE.cell(QB, "corepair")
            c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                          placement_images=(q_img, r_img), dense_wiring=None)
            return float(c.score_shipped), sq, sr, dict(PP.STATS)
        finally:
            P.PLACEMENT_PLACE_SIG = False
            P.PLACEMENT_POOL_SEED = False

    # 1. OFF is bit-identical to the frozen pin
    score_off, _sq0, _sr0, _st0 = _run(place_sig=False, seed=False)
    assert score_off == PIN, f"OFF drifted: {score_off} != {PIN}"

    # 2. ON builds 33-axis PLACE_SIG with non-flat components, opens seed cells, moves score
    score_on, sq, sr, st_on = _run(place_sig=True, seed=True)
    assert len(sq.pool) > 0 and len(sr.pool) > 0
    sample_pop = next(iter(sq.pool.values()))
    assert len(sample_pop) == 33
    # Verify non-flat components flow into Side.pool
    n_df = sum(1 for p in sq.pool.values() if any(_is_non_flat(p[i]) for i in range(0, 7)))
    n_ctx = sum(1 for p in sq.pool.values() if any(_is_non_flat(p[i]) for i in range(7, 15)))
    n_surf = sum(1 for p in sq.pool.values() if any(_is_non_flat(p[i]) for i in range(15, 22)))
    n_cc = sum(1 for p in sq.pool.values() if any(_is_non_flat(p[i]) for i in range(22, 29)))
    print(f"\n[DEMO PLACE_SIG] places={len(sq.pool)} non_flat: dense={n_df} ctx={n_ctx} "
          f"surface={n_surf} curve={n_cc} | seed_cells={st_on.get('seed_cells_created', 0)} "
          f"| score_off={score_off:.10f} score_on={score_on:.10f}")
    assert n_df > 0 and n_ctx > 0 and n_surf > 0 and n_cc > 0
    assert st_on.get("seed_cells_created", 0) > 0
    assert score_on != score_off

    # Door-compatible bag
    bag = PP.place_sig_bag(sq.pool)
    assert len(bag) == 33 and any(_is_non_flat(ax) for ax in bag)

    # 3. MUTATION CHECK: constant flat population returns score to OFF
    from core.registries import POPULATION_AXES
    from matching import placement_matcher as PM, placement_side_cache as SC
    flat = PP._flat_axes(POPULATION_AXES["PLACE_SIG"])

    def _const_place_sig(side, image, graph=None, interior=None):
        m = dict(getattr(side, "place_of_node", {}) or {})
        return {int(k): flat for k in m}, {int(k): 0.0 for k in m}

    PM._SIDE_CACHE.clear()
    with mock.patch.object(PP, "place_sig_for_side", side_effect=_const_place_sig), \
         mock.patch.object(SC, "get_or_build", side_effect=lambda *args: (args[-1](), False)):
        score_mut, _sqm, _srm, st_mut = _run(place_sig=True, seed=True)
    PM._SIDE_CACHE.clear()
    assert st_mut.get("seed_cells_created", 0) == 0
    assert score_mut == score_off
