"""M48 / Step 2b -- the pooled reading is built ONCE and STORED with the side.

The seed used to pool 1606 places per side on every comparison.  It now does it at BUILD time and the
payload carries the result (`Side.pool`, `Side.pool_cover`), on disk under the side cache key, so:

  * a side built with the flag ON carries a population per placed node;
  * the disk payload returns the SAME populations (a stored view is scored with no live graph);
  * the stored reading is exactly the reading a live pool produces -- the two paths cannot drift;
  * with the flag OFF nothing is pooled and the side is what it always was (bit-identical pair
    scores are checked by the pin files).
"""
from __future__ import annotations

import os

import pytest

import parameters as P

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "ETH-80-master")
IMG = os.path.join(DATA, "1/1/apple1-035-045.png")


@pytest.fixture(scope="module")
def side_pair():
    from matching import placement_frontend as FE
    from matching import placement_matcher as PM
    from matching.placement_bundle import shipped_weight

    if not os.path.exists(IMG):
        pytest.skip("ETH-80 corpus not present")
    old = bool(getattr(P, "PLACEMENT_POOL_SEED", False))
    try:
        for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                  "PLACEMENT_DOOR_DENSE_WIRING"):
            setattr(P, n, False)
        FE.apply_recipe()
        for k, v in FE.matcher_flags(float(shipped_weight())).items():
            setattr(P, k, v)
        P.PLACEMENT_POOL_SEED = True
        img, graph, _side = FE.cell(IMG, "corepair")
        built = PM.build_side(graph, img)
        from matching import placement_side_cache as SC
        cached, hit = SC.get_or_build(img, PM._switch_digest(), None, False,
                                      lambda: PM.build_side(graph, img))
        yield img, built, cached, bool(hit)
    finally:
        P.PLACEMENT_POOL_SEED = old


def test_the_side_carries_a_population_per_placed_node(side_pair):
    _img, built, _cached, _hit = side_pair
    assert len(built.pool) > 100, len(built.pool)
    assert set(built.pool) <= set(built.place_of_node)
    for node, pop in list(built.pool.items())[:20]:
        assert all(abs(sum(ax) - 1.0) < 1e-6 for ax in pop), (node, pop)
    assert all(0.0 <= float(c) <= 1.0 for c in list(built.pool_cover.values())[:20])


def test_the_stored_payload_returns_the_same_reading(side_pair):
    _img, built, cached, hit = side_pair
    assert hit, "the second build must come from the disk payload"
    assert cached.pool == built.pool
    assert cached.pool_cover == built.pool_cover


def test_the_stored_reading_is_exactly_the_live_one(side_pair):
    from matching import placement_pool as PP
    img, built, _cached, _hit = side_pair
    live = PP.place_populations(built, img)
    assert live == built.pool


def test_flag_off_pools_nothing(side_pair):
    from matching import placement_frontend as FE
    from matching import placement_matcher as PM
    img, _built, _cached, _hit = side_pair
    P.PLACEMENT_POOL_SEED = False
    try:
        plain = PM.build_side(FE.cell(IMG, "corepair")[1], img)
    finally:
        P.PLACEMENT_POOL_SEED = True
    assert plain.pool == {} and plain.pool_cover == {}
