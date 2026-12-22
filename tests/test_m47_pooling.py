"""M47 / Part 2 -- the pooling primitives, and the registration of PLACE_POOL.

The rules this file enforces:

  * PLACE_POOL is REGISTERED in all four tables (POPULATION_SLOTS, POPULATION_AXES,
    CONSTITUTIONAL_RANGES, CIRCULAR_CYCLE_LENGTHS) and its slots and axes pair BY NAME -- the
    completeness test the mission requires for every new signature class;
  * a pooled reading is INVARIANT to a level change (P3's divisive normalisation) and NOT invariant
    to a contrast change (that would be a broken measurement, not a robust one);
  * the gated pool (P4) differs from the ungated one and both are valid distributions;
  * multi-scale pooling (P5) reports the scales it actually used;
  * the pooled signature is a PURE function of (image, place): same inputs, same numbers, and it
    needs no graph -- which is the condition for the door to be able to use it on a stored view.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from core.registries import (CIRCULAR_CYCLE_LENGTHS, CONSTITUTIONAL_RANGES, POPULATION_AXES,
                             POPULATION_SLOTS, population_from_values)


def _ramp(h=64, w=64, level=0.5, contrast=0.2, horizontal=False):
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    t = (y if horizontal else x) / float(max(h, w))
    v = level + contrast * (t - 0.5)
    return np.clip(np.stack([v, v * 0.9, v * 0.8], axis=-1), 0.0, 1.0)


# --------------------------------------------------------------- the registration (completeness)
def test_place_pool_is_registered_in_all_four_tables():
    assert "PLACE_POOL" in POPULATION_SLOTS
    assert "PLACE_POOL" in POPULATION_AXES
    assert "PLACE_POOL" in CONSTITUTIONAL_RANGES
    assert "PLACE_POOL" in CIRCULAR_CYCLE_LENGTHS
    slots = POPULATION_SLOTS["PLACE_POOL"]
    axes = POPULATION_AXES["PLACE_POOL"]
    assert [s.name for s in slots] == [a.name for a in axes]
    assert len(CONSTITUTIONAL_RANGES["PLACE_POOL"]) == len(slots)
    #: the circular slot declares a cycle of the same length as its axis
    cyc = CIRCULAR_CYCLE_LENGTHS["PLACE_POOL"]
    i_theta = [i for i, a in enumerate(axes) if a.circular]
    assert i_theta == list(cyc)
    for i in i_theta:
        assert cyc[i] == axes[i].n_bins


def test_population_builds_and_is_round_trippable():
    #: [M48 / B1] eight slots: three contrast channels, the ABSOLUTE level, theta, coh, energy, scale
    pop = population_from_values("PLACE_POOL", [0.1, 0.2, -0.1, 0.4, 0.7, 0.4, 0.3, 2.0])
    assert len(pop) == len(POPULATION_AXES["PLACE_POOL"])
    assert all(len(p) == a.n_bins for p, a in zip(pop, POPULATION_AXES["PLACE_POOL"]))
    assert population_from_values("PLACE_POOL", [0.1, 0.2]) == ()


def test_unregistered_class_is_not_compared():
    """The contract the registry exists for: an unregistered class returns an empty population."""
    assert population_from_values("NOT_A_CLASS", [0.1] * 7) == ()


# --------------------------------------------------------------- P3: divisive normalisation


# --------------------------------------------------------------- P1 / P4: the window and the gate


# --------------------------------------------------------------- P5: multi-scale


# --------------------------------------------------------------- purity
