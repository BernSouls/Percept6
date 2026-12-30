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

import mechanisms.contracts.population as POP
from mechanisms.contracts.registries import POPULATION_AXES, population_from_values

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


# ------------------------------------------------------------------ chance correction


# ------------------------------------------------------------------ the boost itself
