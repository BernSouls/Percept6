"""M37 / Part 1: the two critical fixes, each with the revert it catches.

RED ON REVERT:

  * `test_a_colour_cell_is_never_above_one` -- `np.dot` on the RAW ring vectors
    (`placement_content.features` returns (L/100, a/128, b/128) per ring, norm 0.05..1.4) reaches
    1.98 on a real pair, so the "colour similarity" was a LIGHTNESS MAGNITUDE: a pair of bright
    places beat a pair of identically coloured dark ones by 5x.
  * `test_the_colour_term_does_not_read_the_norm` -- scaling every ring vector by 0.25 leaves the
    colour term unchanged (a cosine does; a dot multiplies it by 0.0625).
  * `test_a_node_matches_its_own_colour_at_one` -- identical colour at different brightness is
    similarity 1.0 (it was 0.17 for L = 0.4 places).
  * `test_the_keypoint_frame_does_not_tear_at_the_vertical_wrap` /
    `test_the_frame_moves_only_where_the_angle_wraps` -- the tensor angle lives in
    (-pi/2, pi/2]; interpolating the NUMBER between +1.55 and -1.55 returns 0.0 rad, a 90-degree
    error, while the axial interpolation returns the +-pi/2 the two pixels agree on.  Away from
    the wrap the two agree to 1e-6 rad, so the fix moves the wrap and nothing else.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402


@pytest.fixture(autouse=True)
def _restore():
    saved = {k: v for k, v in vars(P).items() if k.startswith(("MATCH_", "PLACEMENT_"))}
    from matching import placement_matcher as PM
    from matching import placement_content as PC
    keep = PC.features
    PM._COLOUR_CACHE.clear()
    yield
    for k, v in saved.items():
        setattr(P, k, v)
    PC.features = keep
    PM._COLOUR_CACHE.clear()


# ---------------------------------------------------------------------------------- F1 (colour)
class _Side:
    """The four things `_side_colour` reads, and nothing else."""

    def __init__(self, nodes=(1, 2), places=((5.0, 5.0), (6.0, 5.0)), s=4.0):
        self.nodes = tuple(nodes)
        self.places = tuple(places)
        self.spacing_by_node = {int(n): float(s) for n in nodes}


#: two places of the SAME colour and different brightness: row 1 is row 0 halved, which is exactly
#: what a darker place of the same hue looks like in scaled Lab units.
_ROWS = np.asarray([[0.60, 0.050, 0.020, 0.50, -0.030, 0.010],
                    [0.30, 0.025, 0.010, 0.25, -0.015, 0.005]], dtype=np.float64)


def _patch_features(PC, scales):
    """`PC.features` -> the fixed rows, multiplied by `scales` one call at a time."""
    todo = list(scales)

    def fake(image, places, *a, **kw):
        k = todo.pop(0) if todo else 1.0
        return np.repeat(_ROWS, 1, axis=0) * float(k)

    PC.features = fake


def _blend(scales, w=0.10):
    from matching import placement_content as PC
    from matching import placement_matcher as PM
    P.PLACEMENT_NODE_COLOUR = True
    P.PLACEMENT_NODE_COLOUR_W = w
    P.PLACEMENT_NODE_DESC = False
    PM._COLOUR_CACHE.clear()
    _patch_features(PC, scales)
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    m = [[0.9, 0.4], [0.4, 0.9]]
    out = PM.apply_node_colour(m, (1, 2), (1, 2), _Side(), _Side(), img, img, w=w)
    PM._COLOUR_CACHE.clear()
    return np.asarray(out, dtype=np.float64)


def test_a_colour_cell_is_never_above_one():
    """A cosine cannot exceed 1; the raw dot reached 1.98 on a real pair (measurement, F1)."""
    out = _blend([1.0, 1.0], w=0.10)
    assert float(out.max()) <= 1.0 + 1e-12, out
    # the blend is a convex combination of a similarity in [0, 1] and a cosine in [-1, 1]
    assert float(out[0, 0]) == pytest.approx(0.9 * 0.9 + 0.1 * 1.0, abs=1e-12)


def test_the_colour_term_does_not_read_the_norm():
    """Scaling every ring vector by k must not move a cosine.  Under `np.dot` the term fell by k^2."""
    a = _blend([1.0, 1.0], w=0.10)
    b = _blend([0.25, 0.25], w=0.10)
    assert np.allclose(a, b, atol=1e-12), np.abs(a - b).max()


def test_a_node_matches_its_own_colour_at_one():
    """Row 0 and row 1 are the same colour at L = 0.6 and L = 0.3: similarity 1.0, not 0.17."""
    out = _blend([1.0, 1.0], w=1.00)          # w = 1 puts the colour term in place
    assert float(out[0, 1]) == pytest.approx(1.0, abs=1e-12)
    assert float(out[0, 0]) == pytest.approx(1.0, abs=1e-12)


def test_the_cached_rows_are_unit_vectors():
    """`_side_colour`'s docstring says "unit"; the cache now holds what it says."""
    from matching import placement_content as PC
    from matching import placement_matcher as PM
    PM._COLOUR_CACHE.clear()
    orig = PC.features
    try:
        _patch_features(PC, [1.0])
        got = PM._side_colour(np.zeros((8, 8, 3), dtype=np.uint8), _Side())
    finally:
        PC.features = orig
        PM._COLOUR_CACHE.clear()
    norms = [float(np.linalg.norm(v)) for v in got.values()]
    assert norms and max(abs(n - 1.0) for n in norms) < 1e-12, norms


# ------------------------------------------------------------------------------------ F2 (frames)
def _wrap_image(h=32, w=32):
    """`f = y + 0.5 x y`: the gradient is (0.5 y, 1 + 0.5 x), so the tensor angle passes through
    VERTICAL (+-pi/2) across y = 0 -- the one place where the axial field wraps."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    c = (h - 1) / 2.0
    y, x = (yy - c) / c, (xx - c) / c
    f = y + 0.5 * x * y
    f = (f - f.min()) / (f.max() - f.min())
    return np.round(f * 255.0).astype(np.uint8)


class _Sub:
    def __init__(self, nodes, anchors):
        self.nodes = tuple(nodes)
        self.anchor_of_node = dict(anchors)


def _theta_at(x, y, img=None):
    from matching import placement_edges as PE
    sub = _Sub((1,), {1: (float(x), float(y))})
    frames, _sig = PE.node_frames_keypoint(sub, _wrap_image() if img is None else img)
    return frames.get(1)


def _arc(a, b):
    d = (float(a) - float(b)) % math.pi
    return float(min(d, math.pi - d))


def test_the_keypoint_frame_does_not_tear_at_the_vertical_wrap():
    """At the wrap the two neighbouring pixels are BOTH vertical (+1.56 and -1.56 rad).  The mean of
    the numbers is 0.0 rad -- horizontal -- and the axial interpolation is pi/2, which is what the
    pixels say."""
    got = _theta_at(16.0, 15.5)
    assert got is not None
    #: [M38 / F3] the tolerance, restated on the measurement: this fixture is read through the
    #: SHARED linear-light BT.709 grey now (`node_frames_keypoint` no longer computes its own),
    #: which is a different field and moved the residual from 0.00 to 3.12 degrees.  The property
    #: under test is that the wrap does not tear -- the plain bilinear average of +1.56 and -1.56
    #: is 0.0 rad, i.e. 90 degrees wrong -- so the bar is the stated 4 degrees, not a hair.
    assert _arc(got, math.pi / 2) < math.radians(4.0), math.degrees(got)
    assert math.degrees(_arc(got, math.pi / 2)) > 2.5, "the fixture no longer exercises the wrap"


def test_the_frame_moves_only_where_the_angle_wraps():
    """Away from the wrap the axial and the plain interpolation are the same number."""
    from matching import placement_edges as PE
    img = _wrap_image()
    sub = _Sub((1,), {1: (16.0, 11.0)})
    new, _ = PE.node_frames_keypoint(sub, img)
    old_axial = PE._bilinear_axial
    PE._bilinear_axial = PE._bilinear
    try:
        old, _ = PE.node_frames_keypoint(sub, img)
    finally:
        PE._bilinear_axial = old_axial
    assert set(new) == set(old)
    assert abs(_arc(new[1], old[1])) < 1e-6


def test_the_fix_never_changes_which_nodes_get_a_frame():
    """Theta moves at the wrap; the POPULATION of framed nodes must not (the coherence test is
    untouched, so the graph is the same graph)."""
    from matching import placement_edges as PE
    img = _wrap_image()
    sub = _Sub((1, 2, 3), {1: (16.0, 15.5), 2: (16.0, 11.0), 3: (4.0, 4.0)})
    new, nsig = PE.node_frames_keypoint(sub, img)
    old_axial = PE._bilinear_axial
    PE._bilinear_axial = PE._bilinear
    try:
        old, osig = PE.node_frames_keypoint(sub, img)
    finally:
        PE._bilinear_axial = old_axial
    assert set(new) == set(old)
    assert nsig == osig
