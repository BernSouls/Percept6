"""M47 / Part 1 -- the repaired dense place vector: populations, not bin indices.

The M46 vector averaged `signature.quantized` (seven integer bin indices) and compared the means by
an uncentred cosine.  These tests pin the three properties that defect could not have:

  * the CIRCULAR axis wraps: a node at theta 0 and a node at theta ~11/12*pi are NEIGHBOURS, and
    their mean is not "bin 5.5" (the opposite orientation);
  * a FLAT axis (an unmeasured value, encoded as the uniform population) is EXCLUDED, not scored --
    M39B's rule -- and the pair's coverage says so;
  * the comparison is CHANCE CORRECTED: a place is 1.0 against itself and ~0 against an unrelated
    place, where the uncentred cosine over integer bins sat at ~0.65 for unrelated pairs.

The numpy kernel is also required to agree with `core.population.population_similarity_measured`,
the module that defines the arithmetic, so the fast path cannot drift from the declared one.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from core import population as POP
from core.registries import POPULATION_AXES, population_from_values
from matching import joint_mcs as J

AXES = POPULATION_AXES["DENSE_FIELD"]


def _pop(theta=0.0, coh=0.5, energy=0.5, lum=0.5, rg=0.0, by=0.0, sigma=0.5):
    """One dense node's registered population from named values (the real signature path)."""
    got = population_from_values("DENSE_FIELD", [theta, coh, energy, lum, rg, by, sigma])
    assert len(got) == len(AXES)
    return got


def _place(*nodes):
    """A place's population: the node populations summed (what `_dense_place_vectors` builds)."""
    acc = [np.zeros(a.n_bins) for a in AXES]
    for p in nodes:
        for i, v in enumerate(p):
            acc[i] = acc[i] + np.asarray(v)
    return (len(nodes), acc)


# ------------------------------------------------------------------ the circular axis wraps
def test_theta_wraps_across_bin_zero():
    """The theta axis is AXIAL (0..pi, 12-cycle, doubled angle): the cycle wraps at both ends.

    theta just below pi is bin 11, adjacent to bin 0, and must read HIGHER on that axis than the
    perpendicular orientation (pi/2, bin 6).  Under bin-index averaging the pair (0, 11) averages
    to 5.5 -- the perpendicular -- which is the defect stated in `_dense_place_vectors`.
    """
    zero = _pop(theta=0.0)
    near = _pop(theta=math.pi * 11.0 / 12.0)
    perp = _pop(theta=math.pi / 2.0)
    s_near = POP.axis_similarity_measured(zero[0], near[0])
    s_perp = POP.axis_similarity_measured(zero[0], perp[0])
    assert s_near is not None and s_perp is not None
    assert s_near > 0.2, s_near
    assert s_perp == 0.0, s_perp
    #: and through the repaired kernel: the same ordering on the full population
    sim, measured = J._pop_matrix([_place(zero)], [_place(near), _place(perp)], AXES)
    assert measured[0, 0] and measured[0, 1]
    assert sim[0, 0] > sim[0, 1], (sim[0, 0], sim[0, 1])


def test_bin_index_average_would_have_said_the_opposite():
    """The defect, stated as a number: the mean of bins 0 and 11 is 5.5, the opposite of both."""
    a = population_from_values("DENSE_FIELD", [0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5])
    b = population_from_values("DENSE_FIELD", [math.pi * 11.0 / 12.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5])
    bin_a = POP.population_centre_bins(a[0], AXES[0])
    bin_b = POP.population_centre_bins(b[0], AXES[0])
    #: the centre convention wraps 0 and 12 together, so a node at theta 0 reads 12
    assert min(abs(bin_a - 0.0), abs(bin_a - 12.0)) < 1e-9
    assert min(abs(bin_b - 11.0), abs(bin_b - 11.0 + 12.0)) < 1e-6
    assert abs((0.0 + 11.0) / 2.0 - 5.5) < 1e-9             # what M46 averaged: the perpendicular
    merged = _place(a, b)
    centre = POP.population_centre_bins(merged[1][0], AXES[0])
    assert min(abs(centre - 0.0), abs(centre - 12.0)) < 1.0  # the population says "near 0"


# ------------------------------------------------------------------ the flat axis abstains
def test_flat_axis_is_excluded_not_scored():
    """A node whose coh is unmeasured carries the uniform activity; that axis must drop out."""
    a = _place(_pop(coh=None))              # None -> uniform population on the coh axis
    b = _place(_pop(coh=0.9))
    sim, measured = J._pop_matrix([a], [b], AXES)
    assert measured[0, 0]
    axis_coh = [i for i, ax in enumerate(AXES) if ax.name == "coh"][0]
    assert not POP._informative(a[1][axis_coh])
    #: the reading ignores the flat axis entirely: it is the reading of the OTHER six axes, which
    #: agree here, so the pair reads 1.0 -- a flat axis neither helps nor hurts
    assert abs(sim[0, 0] - 1.0) < 1e-9


def test_everything_flat_is_no_measurement():
    flat = [tuple([1.0 / ax.n_bins] * ax.n_bins) for ax in AXES]
    sim, measured = J._pop_matrix([(1, list(flat))], [(1, list(flat))], AXES)
    assert not measured[0, 0]
    assert sim[0, 0] == 0.0


# ------------------------------------------------------------------ chance correction
def test_self_similarity_is_one_and_unrelated_is_near_zero():
    a = _place(_pop(theta=0.3, coh=0.8, energy=0.9, lum=0.2, rg=0.5, by=-0.4, sigma=0.2))
    b = _place(_pop(theta=0.3, coh=0.8, energy=0.9, lum=0.2, rg=0.5, by=-0.4, sigma=0.2))
    c = _place(_pop(theta=2.5, coh=0.1, energy=0.2, lum=0.9, rg=-0.7, by=0.6, sigma=0.9))
    sim, _ = J._pop_matrix([a], [b], AXES)
    assert abs(sim[0, 0] - 1.0) < 1e-9
    unrelated, _ = J._pop_matrix([a], [c], AXES)
    assert unrelated[0, 0] < 0.05, unrelated[0, 0]


def test_matches_the_declared_arithmetic():
    """`_pop_matrix` must equal `core.population.population_similarity_measured`, cell for cell."""
    rnd = random.Random(20261118)
    pa, pb = [], []
    for _ in range(12):
        def r():
            return None if rnd.random() < 0.12 else rnd.random()
        pa.append(_place(_pop(theta=rnd.random() * math.pi, coh=r(), energy=r(),
                              lum=r(), rg=(rnd.random() * 2 - 1), by=(rnd.random() * 2 - 1),
                              sigma=r())))
        pb.append(_place(_pop(theta=rnd.random() * math.pi, coh=r(), energy=r(),
                              lum=r(), rg=(rnd.random() * 2 - 1), by=(rnd.random() * 2 - 1),
                              sigma=r())))
    sim, measured = J._pop_matrix(pa, pb, AXES)
    for i in range(len(pa)):
        for j in range(len(pb)):
            ref, cov = POP.population_similarity_measured(pa[i][1], pb[j][1], AXES)
            if ref is None:
                assert not measured[i, j]
                continue
            assert measured[i, j]
            assert abs(sim[i, j] - ref) < 1e-9, (i, j, sim[i, j], ref)


# ------------------------------------------------------------------ the boost itself
def test_boost_is_zero_where_a_place_carries_nothing():
    class _G:
        pass
    sigs = {1: ("DENSE_FIELD", type("S", (), {"population": _pop(theta=0.1)})()),
            2: ("DENSE_FIELD", type("S", (), {"population": _pop(theta=0.2)})())}
    dense_a = _G()
    dense_b = _G()
    J._PJ_OWNERS = None
    from matching import placement_join as PJ
    own_a = {1: 10, 2: 10}
    own_b = {1: 20, 3: 21}
    J._orig_owners = J.__dict__.get("_owners_backup")
    try:
        PJ._owners = lambda g: own_a if g is dense_a else own_b
        sigs2 = dict(sigs)
        sigs2[3] = ("DENSE_FIELD", type("S", (), {"population": _pop(theta=1.2)})())
        got = J._dense_match_boost(dense_a, dense_b, [10, 11], [20, 21], sigs, sigs2)
        assert got is not None
        boost, cov = got
        assert boost.shape == (2, 2)
        assert boost[0].max() > 0.0                     # place 10 has dense content
        assert boost[1].max() == 0.0                    # place 11 carries nothing -> untouched
        assert boost[:, 1].max() == 0.0                 # place 21 likewise
        assert 0.0 <= float(boost.min()) and float(boost.max()) <= 1.0
        assert 0.0 < cov <= 1.0
    finally:
        if J._orig_owners is not None:
            PJ._owners = J._orig_owners
        else:
            import importlib
            importlib.reload(PJ)


def test_flag_off_by_default():
    import parameters as P
    assert P.PLACEMENT_DENSE_IN_MATCH is False
    assert 0.0 < float(P.PLACEMENT_DENSE_MATCH_ALPHA) <= 1.0
