"""[Phase 3.2(b)] provisional-pop flood gate
(``provisional_pop_is_flood`` in
``mechanisms.attention_memory.provisional_seeds``).

Background: pre-bank provisional pops on unp_cat5 flood in two
modes (measured on the trace): sparse clustered seeds leak
through stripped exterior walls to 0.43-0.79 frame coverage, and
the dense enclosure-fallback proposal (150 seeds spread over the
frame) floods to ~0.60.  Legit provisional pops stay <= 0.293
frame fraction on that trace; scored GT fractions across clips
top out at 0.42 (white).  The gate abstains a provisional pop
when maskfrac > 0.45, or maskfrac > 0.35 with seed-dilation
coverage < 0.06 (sparse support under a big mask).

Pins (helper level; the runner hollowing is exercised by the
post-fix trace re-score): contained legit pop passes; tight
seed cluster under a big mask trips the joint rule; dense seeds
over a huge mask trip the absolute cap; a white-like legit big
object with spread seeds passes; small masks never trip.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechanisms.attention_memory.provisional_seeds import (  # noqa: E402
    PROVISIONAL_MASK_FRAC_MAX,
    provisional_pop_is_flood,
)

H = W = 128


def _rect(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_contained_legit_pop_passes():
    m = _rect(20, 80, 20, 90)
    pts = np.array([[30., 30.], [60., 40.], [80., 70.],
                    [40., 70.], [70., 30.]])
    flood, info = provisional_pop_is_flood(m, pts, 12.0)
    assert flood is False
    assert info["mask_frac"] < 0.35


def test_sparse_cluster_big_mask_trips_joint_rule():
    # maskfrac ~0.44 (below the absolute cap) but the kept seeds
    # are one tight cluster: support coverage < 0.06 (t84-class).
    m = _rect(0, 68, 0, 105)
    pts = np.array([[8., 8.], [9., 8.], [8., 9.]])
    flood, info = provisional_pop_is_flood(m, pts, 12.0)
    assert info["mask_frac"] < PROVISIONAL_MASK_FRAC_MAX
    assert info["seed_cov"] < 0.06
    assert flood is True


def test_dense_seeds_huge_mask_trips_absolute_cap():
    # t20-class: 127 seeds spread frame-wide, mask 0.61.
    m = _rect(0, 100, 0, 100)
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 127, (127, 2))
    flood, info = provisional_pop_is_flood(m, pts, 12.0)
    assert info["mask_frac"] > PROVISIONAL_MASK_FRAC_MAX
    assert flood is True


def test_white_like_big_object_spread_seeds_passes():
    # GT-frac-scale object (0.42) with seeds spread over it.
    m = _rect(10, 85, 10, 102)
    assert 0.40 < float(m.mean()) < PROVISIONAL_MASK_FRAC_MAX
    pts = np.array([[20., 20.], [20., 90.], [90., 20.], [90., 90.],
                    [55., 55.], [35., 70.], [75., 40.], [65., 80.]])
    flood, info = provisional_pop_is_flood(m, pts, 12.0)
    assert info["seed_cov"] >= 0.06
    assert flood is False


def test_small_mask_never_trips_and_empty_safe():
    m = _rect(0, 20, 0, 20)
    flood, _ = provisional_pop_is_flood(
        m, np.array([[2., 2.]]), 12.0)
    assert flood is False
    flood, info = provisional_pop_is_flood(
        np.zeros((H, W), bool), np.zeros((0, 2)), 12.0)
    assert flood is False
    assert info["mask_frac"] == 0.0
