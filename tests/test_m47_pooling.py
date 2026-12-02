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
from perception import pooling as PL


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
def test_level_invariance_and_contrast_sensitivity():
    a = _ramp(level=0.5, contrast=0.2)
    b = _ramp(level=0.9, contrast=0.2)          # a LEVEL change: the same pattern, brighter
    c = _ramp(level=0.5, contrast=0.5)          # a CONTRAST change
    pa = PL._to_grey(a)
    pb = PL._to_grey(b)
    pc = PL._to_grey(c)
    place = {"x": 32.0, "y": 32.0, "scale": 8.0, "theta": 0.0}
    sa = PL.pooled_signature(pa, place)
    sb = PL.pooled_signature(pb, place)
    sc = PL.pooled_signature(pc, place)
    assert sa and sb and sc
    from core import population as POP
    sim_level, _cov = POP.population_similarity_measured(sa["population"], sb["population"],
                                                         POPULATION_AXES["PLACE_POOL"])
    sim_contrast, _cov2 = POP.population_similarity_measured(sa["population"], sc["population"],
                                                             POPULATION_AXES["PLACE_POOL"])
    assert sim_level is not None and sim_contrast is not None
    assert sim_level > sim_contrast, (sim_level, sim_contrast)


def test_weber_moves_nothing_on_a_constant_patch():
    v = np.full(16, 0.5)
    assert np.allclose(PL.weber(v), 0.0, atol=1e-12)


# --------------------------------------------------------------- P1 / P4: the window and the gate
def test_gaussian_window_is_normalised_and_symmetric():
    w = PL.gaussian_weights(5)
    assert w.shape == (11, 11)
    assert abs(float(w.sum()) - 1.0) < 1e-12
    assert np.allclose(w, w[::-1, :]) and np.allclose(w, w[:, ::-1])
    assert w[5, 5] == w.max()


def test_interior_gate_downweights_background():
    w = PL.gaussian_weights(4)
    interior = np.zeros(w.shape)
    interior[4:, :] = 1.0                       # the lower half is "object"
    plain = PL.gate(w, None)
    gated = PL.gate(w, interior)
    assert abs(float(gated.sum()) - 1.0) < 1e-12
    assert gated[4:, :].sum() > gated[:4, :].sum()
    #: an all-ones interior is a no-op up to the floor
    ones = PL.gate(w, np.ones(w.shape))
    assert np.allclose(ones, plain, atol=1e-12)


# --------------------------------------------------------------- P5: multi-scale
def test_multi_scale_reports_the_scales_it_used():
    planes = PL._to_grey(_ramp())
    place = {"x": 20.0, "y": 20.0, "scale": 6.0}
    one = PL.pooled_signature(planes, place, scales=(1.0,))
    three = PL.pooled_signature(planes, place, scales=PL.POOL_SCALES)
    assert one["scales"] == 1 and three["scales"] == 3
    assert one["population"] != three["population"]


# --------------------------------------------------------------- purity
def test_signature_is_a_pure_function_of_image_and_place():
    planes = PL._to_grey(_ramp())
    place = {"x": 30.0, "y": 30.0, "scale": 5.0}
    a = PL.pooled_signature(planes, place)
    b = PL.pooled_signature(planes, dict(place))
    assert a == b
    #: and a point near the frame's edge is still measurable (the patch is edge-padded)
    edge = PL.pooled_signature(planes, {"x": 0.0, "y": 0.0, "scale": 5.0})
    assert edge and edge["scales"] >= 1


def test_place_pool_bag_is_a_unit_vector():
    import numpy as np
    img = _ramp()
    places = [{"x": 16.0, "y": 16.0, "scale": 5.0}, {"x": 40.0, "y": 40.0, "scale": 7.0}]
    bag = PL.place_pool_bag(img, places)
    assert bag.size == 8 * 8
    assert abs(float(np.linalg.norm(bag)) - 1.0) < 1e-9
    assert float(bag.max()) > 0.0
