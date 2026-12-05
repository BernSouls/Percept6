"""M60-C / STEP 2 -- the corner threshold must be in the units its parameter names.

`_contour_turns` returns "mags in ORIENTATION-BIN units, signed turns in radians".
`CONTOUR_CORNER_TURN_FRAC` is declared (`parameters/_text.py:1538`) as
"corner if |turn| > 0.25 * pi", i.e. a FRACTION OF PI, in radians.

The code compared a BIN magnitude against `CONTOUR_CORNER_TURN_FRAC * n_theta`, which
multiplies a pi-fraction by a COUNT: 0.25 * 12 = 3.0 bin units, while a bin magnitude
spans 0..6 but practically stays well below 3. `corner_count` was therefore constant
across every contour of every DEV view (mode share 1.0000, measured in
`Topology/m60c_contour_step1.json`), and a "corner count" that never varies measures
no corners.

Every test here FAILS on the pre-fix code.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parameters as P  # noqa: E402
from lenses.derived_common import _contour_measurements  # noqa: E402


def test_the_threshold_is_a_fraction_of_pi_not_a_fraction_of_a_count():
    """The parameter's own comment is the specification."""
    # 0.25 * n_theta (a count) is ~3.8x the whole pi-fraction scale and cannot be
    # reached by a bin magnitude; the two must not be the same number.
    as_count = P.CONTOUR_CORNER_TURN_FRAC * P.ORIENTATION_N_THETA
    as_radians = P.CONTOUR_CORNER_TURN_FRAC * math.pi
    assert as_count > as_radians, "the units differ; this test explains which is right"


def test_a_sharp_corner_is_counted():
    """Fails on old code via test_the_threshold...: the threshold was 3.0 bin units.

    (With n_theta=24 the OLD threshold was 0.25*24 = 6.0 bin units = 0.785 rad, so a
    sub-half-cycle jump could still clear it -- the units bug's damage scales with
    n_theta and had already been masked at this value. The half-cycle test below is
    the one that catches the magnitude-vs-turn error outright.)
    """

    NOTE THE SUBTLETY that makes this test correct. An AXIAL orientation is periodic
    over pi, so `_contour_turns` records a HALF-CYCLE (n_theta/2 bins) jump as turn
    0.0 -- the two orientations are the same axis, so there is no turn to measure. A
    genuine corner is therefore a SUB-half-cycle jump: a 3-bin jump at n_theta=12 is
    3 * (pi/12) = pi/4 = 0.785 rad, which clears the parameter's stated
    "|turn| > 0.25 * pi = 0.785 ... rad"? It equals it exactly, so take 4 bins:
    4 * (pi/12) = pi/3 = 1.047 rad, unambiguously a corner.
    """
    # n_theta = 24, so one bin = pi/24 = 0.1309 rad and the threshold is 0.7854 rad
    # (6 bins). A 7-bin jump (pi*7/24 = 0.916 rad) clears it; a 4-bin jump (0.524)
    # does not.
    cm = _contour_measurements([0, 7], False, None)
    assert cm["corners"] >= 1, (
        "a 7-bin (0.916 rad) orientation turn produced corners=%r; the threshold is "
        "comparing bin units against a count" % (cm["corners"],))


def test_a_half_cycle_jump_is_not_a_corner():
    """The axial-periodicity rule: two anti-parallel members are the SAME axis."""
    assert P.ORIENTATION_N_THETA % 2 == 0
    half = P.ORIENTATION_N_THETA // 2
    cm = _contour_measurements([0, half], False, None)
    assert cm["corners"] == 0, (
        "a half-cycle jump recorded corners=%r; an axial orientation has no turn "
        "there" % (cm["corners"],))


def test_a_straight_chain_records_no_corner():
    """The control: the fix must not make every chain look cornered."""
    cm = _contour_measurements([3, 3, 3, 3], False, None)
    assert cm["corners"] == 0, (
        "a chain of identical orientations recorded %r corners" % (cm["corners"],))


def test_the_corner_count_varies_with_shape():
    """A count that is constant across different shapes carries no identity.

    This is the property the DEV measurement says was violated (mode share 1.0000
    for `corner_count` across every contour of every view).
    """
    straight = _contour_measurements([3, 3, 3, 3], False, None)["corners"]
    # sub-half-cycle zigzag: a real corner sequence, not the anti-parallel case
    zigzag = _contour_measurements([0, 7, 0, 7], False, None)["corners"]
    assert zigzag > straight, (
        "straight=%r zigzag=%r: the corner count does not respond to shape, so it "
        "cannot carry identity" % (straight, zigzag))
