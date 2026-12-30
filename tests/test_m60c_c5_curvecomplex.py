"""M60-C / C5 -- CurveComplex: the grouping rule was unreachable, not unhelpful.

THE DEFECT. `_geometric_components` builds each Contour's ends with
`perception.complex_links.contour_ends(nid, pts, theta)`, where `pts` come from

    pts = [q for q in (_xy(pos, a) for a in _members(det)) if q is not None]

`_members` returns the detection's role anchors as TUPLES -- (anchor id, surface,
region, label) -- while the position map is keyed by the ANCHOR ID ALONE.
MEASURED on apple/1: the map has 649 keys, every one an `int`; `contour_ends` was
called 40 times, received ZERO points every time, and returned None 40/40. So
`group()` received `(0 contours, 0 junctions)` and linked nothing. Every contour
fell into `alone`, and the complexes that DID appear came from the weight-based
component walk, not from the rule.

The consequence was invisible in the node COUNT: because `alone` and the
weight-based components produced the same number of complexes, `CurveComplex`
looked identical whether the rule ran or not -- it was byte-identical on apple/1.
That is the worst kind of dead code: correct, gated on, and measuring nothing.

These tests fail on the pre-C5 code.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechanisms.contracts._text as P
from mechanisms.fixed_features.v4 import _member_anchor


def test_the_anchor_is_unwrapped_from_the_role_tuple():
    """The one-line cause: a role tuple must be looked up by its anchor id."""
    assert _member_anchor((205, 9, 0, "simple")) == 205
    # a plain key keeps working, so a map keyed by the tuple is unaffected
    assert _member_anchor(205) == 205
    assert _member_anchor(("a", 1)) == ("a", 1)
    assert _member_anchor(None) is None
