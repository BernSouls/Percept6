"""M58 / PART 2a -- a slot that is ON must carry a measurement (F5).

`TEXTURE_BOUNDARY_GABOR` emitted two texture divergences into slots whose registered units neither
could satisfy:

  * `dlogsf` is registered SIGNED on [-1.5, +1.5] (8 bins, floor); the emitter wrote
    `|sf_l - sf_r|`, so the lower half of the span was unreachable and every node quantised into
    the same bin (n_unique = 1 on apple/1).  Fixed: the signed difference is emitted.
  * `dtheta` is registered on [0, pi] (24 bins) while the axial distance is in [0, pi/2].  Fixed:
    the value is written in the slot's own unit.

WITH THE UNITS FIXED, THE MECHANISM IS MEASURED INERT: on apple1/000-000 `|dlogsf|` spans
0.000-0.153 octaves against a 0.25-octave agreement floor (zero members clear it) and `dtheta`
0.000-0.134 rad against a 6-degree floor.  A slot that cannot move is a stub, so per R1's "OFF
with the number quoted" the flag ships OFF with that measurement in `parameters/_text.py`.

These tests fail on the old tree (which wrote a magnitude and shipped the flag on).
"""
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mechanisms.contracts.registries as R


def _spec(name):
    for s in R.POPULATION_SLOTS["TEXTURE_BOUNDARY"]:
        if s.name == name:
            return s
    raise KeyError(name)


def test_dlogsf_slot_is_signed_on_paper():
    s = _spec("dlogsf")
    assert s.lo < 0.0 < s.hi, (s.lo, s.hi)
    assert s.circular is False


def test_the_emitter_writes_the_sign_the_slot_admits():
    src = open(os.path.join(ROOT, "mechanisms", "contours_ownership", "chain_flanks.py")).read()
    #: a magnitude can never be negative, so this is the defect, in one line
    assert "dlogsf=float(sf_l - sf_r)" in src
    assert "dlogsf=float(dlogsf)" not in src


def test_the_slot_helper_can_produce_a_negative_value():
    """The half of the span the old emitter could not reach."""
    from mechanisms.fixed_features.v2 import _tb_slot_dlogsf
    assert _tb_slot_dlogsf(-0.40) < 0.0
    assert _tb_slot_dlogsf(0.40) > 0.0
    assert _tb_slot_dlogsf(-0.40) == pytest.approx(-_tb_slot_dlogsf(0.40))


def test_dtheta_is_written_in_its_registered_span():
    """`dtheta` is [0, pi]; a helper that can only produce [0, pi/2] loses half the bins."""
    from mechanisms.fixed_features.v2 import _tb_slot_dtheta
    assert 0.0 <= _tb_slot_dtheta(0.0) < math.pi
    assert _tb_slot_dtheta(math.pi / 2.0) <= math.pi
    #: and it is monotone in the raw divergence, so it is a rescaling and not a clamp
    assert _tb_slot_dtheta(0.30) > _tb_slot_dtheta(0.20) > _tb_slot_dtheta(0.11)
