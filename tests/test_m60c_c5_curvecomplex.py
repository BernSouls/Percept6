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
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P  # noqa: E402
from lenses.v4 import _member_anchor  # noqa: E402


def test_the_anchor_is_unwrapped_from_the_role_tuple():
    """The one-line cause: a role tuple must be looked up by its anchor id."""
    assert _member_anchor((205, 9, 0, "simple")) == 205
    # a plain key keeps working, so a map keyed by the tuple is unaffected
    assert _member_anchor(205) == 205
    assert _member_anchor(("a", 1)) == "a"
    assert _member_anchor(None) is None


def test_an_anchor_id_is_a_key_of_the_position_map():
    """Fails on old code: the tuple was looked up and never found.

    This is the whole defect in one assertion -- the anchor id resolves, the
    tuple does not.
    """
    import numpy as np
    from PIL import Image
    import m58_labels as LB
    import lenses.v4 as V4
    from perception.attachment import _members, _xy

    p = Path(LB.image_path(str(ROOT / "data" / "ETH-80-master"), "apple/1",
                           view="000-000"))
    if not p.exists():
        pytest.skip("corpus not fetched")

    seen = {}

    orig = V4.CurveComplexLens.step

    def spy(self, t, cg, sp, pos, vel, cd, extraction_scale=0.0):
        for det in cd.get("Contour", [])[:1]:
            mem = _members(det)
            if mem:
                seen["tuple_miss"] = _xy(pos, mem[0])
                seen["id_hit"] = _xy(pos, _member_anchor(mem[0]))
        return orig(self, t, cg, sp, pos, vel, cd, extraction_scale)

    V4.CurveComplexLens.step = spy
    try:
        from eth80_frontend import build_graph
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        build_graph(img, "m60c_c5_anchor")
    finally:
        V4.CurveComplexLens.step = orig
    assert seen, "no Contour detection reached the lens"
    assert seen["id_hit"] is not None, (
        "the anchor id does not resolve either; the position map is keyed "
        "differently than assumed")
    # the historical failure: the tuple itself is not a key
    assert seen["tuple_miss"] is None, (
        "the role tuple IS a key now; the unwrap is no longer the reason the "
        "rule works and this test should be revisited")


def test_the_link_rule_receives_contours():
    """Fails on old code: group() was called with (0 contours, 0 junctions)."""
    import numpy as np
    from PIL import Image
    import m58_labels as LB
    import perception.complex_links as cl

    p = Path(LB.image_path(str(ROOT / "data" / "ETH-80-master"), "apple/1",
                           view="000-000"))
    if not p.exists():
        pytest.skip("corpus not fetched")

    cap = {}
    orig = cl.group

    def spy(contours, junctions, scale, **kw):
        comps, stats = orig(contours, junctions, scale, **kw)
        cap["n_c"] = len(contours)
        cap["n_j"] = len(junctions)
        cap.update(stats)
        return comps, stats

    cl.group = spy
    prev = P.GRAPH_STAGE6_RELATIONS
    P.GRAPH_STAGE6_RELATIONS = True
    try:
        from eth80_frontend import build_graph
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        build_graph(img, "m60c_c5_group")
    finally:
        cl.group = orig
        P.GRAPH_STAGE6_RELATIONS = prev

    assert cap.get("n_c", 0) > 0, (
        "the link rule still receives zero contours: every contour is falling "
        "into `alone`, so the grouping rule is unreachable")
    assert cap.get("links", 0) > 0, "contours reached the rule but nothing linked"


def test_the_grouping_changes_the_complexes():
    """If the rule works, the complexes it produces are NOT the all-alone ones.

    On apple/1 the pre-C5 output was byte-identical with the flag on and off,
    which is what a rule that never runs looks like.
    """
    import numpy as np
    from PIL import Image
    import m58_labels as LB
    from eth80_frontend import build_graph

    p = Path(LB.image_path(str(ROOT / "data" / "ETH-80-master"), "apple/1",
                           view="000-000"))
    if not p.exists():
        pytest.skip("corpus not fetched")
    img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)

    prev = P.GRAPH_STAGE6_RELATIONS
    try:
        P.GRAPH_STAGE6_RELATIONS = False
        g_off = build_graph(img, "m60c_c5_off")
        P.GRAPH_STAGE6_RELATIONS = True
        g_on = build_graph(img, "m60c_c5_on")
    finally:
        P.GRAPH_STAGE6_RELATIONS = prev

    n_off = sum(1 for v in g_off.sigs.values() if v[0] == "CurveComplex")
    n_on = sum(1 for v in g_on.sigs.values() if v[0] == "CurveComplex")
    assert n_on > 0, "no CurveComplex nodes with the rule on"
    assert n_on != n_off, (
        "the grouping produced the identical complex count (%d vs %d): the rule "
        "is still not doing anything" % (n_on, n_off))
    # merging contours into complexes can only REDUCE the complex count
    assert n_on <= n_off, (
        "grouping contours raised the complex count (%d -> %d); a link rule "
        "merges, it does not split" % (n_off, n_on))
