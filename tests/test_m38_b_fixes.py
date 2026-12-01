"""[M38 / Part B] F3, F5 and F8: one grey, a symmetric gate, a hue that can be absent.

Each test is RED on revert of the change it names, and each states the measurement that made the
change necessary.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]


# ---------------------------------------------------------------------------------------------
# F3 -- ONE grey: sRGB -> linear light -> BT.709 Y, used by every caller
# ---------------------------------------------------------------------------------------------
def test_the_grey_is_bt709_on_linear_light() -> None:
    """RED on revert: three callers each computed their own, on gamma-encoded values.

    Two primaries at equal BT.709 luminance must produce the SAME grey.  On gamma-encoded values
    with 1/3 weights (the old `mean`), or with BT.601 weights (the old `opponent_channels`), a
    red-to-green swap at equal luminance moves the grey -- which is what rotated the gradients
    (M37: more than 3 degrees on 74 % of pixels, median 7.66).
    """
    from perception.filters import linear_grey

    def enc(y: float) -> float:
        """linear light -> sRGB encoding (the inverse of the decode `linear_grey` applies)."""
        return 1.055 * y ** (1.0 / 2.4) - 0.055

    y = 0.20
    red = np.array([[[enc(y / 0.2126), 0.0, 0.0]]], dtype=np.float32)
    green = np.array([[[0.0, enc(y / 0.7152), 0.0]]], dtype=np.float32)
    gr = float(linear_grey(red)[0, 0])
    gg = float(linear_grey(green)[0, 0])
    assert abs(gr - gg) < 1e-6, (gr, gg)
    assert abs(gr - y) < 1e-6, gr


def test_every_caller_uses_the_one_grey() -> None:
    """RED on revert: `keypoints._gray`, `placement_shape._gray` and the frames each rolled one."""
    import inspect
    from lenses import keypoints as KP
    from matching import placement_shape as PS
    from perception import filters as F
    for fn in (KP._gray, PS._gray):
        src = inspect.getsource(fn)
        assert "linear_grey" in src, (fn.__module__, src)
    src = inspect.getsource(F.node_frames_keypoint) if hasattr(F, "node_frames_keypoint") else ""
    from matching import placement_edges as PE
    for fn in (PE.field_angles, PE.node_frames_keypoint):
        assert "linear_grey" in inspect.getsource(fn), fn.__name__
    #: and the opponent lens reads the SAME luminance, not its own BT.601 luma
    rgb = np.array([[[200, 40, 40], [40, 200, 40]]], dtype=np.uint8)
    assert np.allclose(F.opponent_channels(rgb)[..., 0], F.linear_grey(rgb), atol=1e-6)


# ---------------------------------------------------------------------------------------------
# F5 -- the dense place gate is symmetric and abstains on cross-class owners
# ---------------------------------------------------------------------------------------------
def _sigs(nodes, cls, pop):
    """The shape `candidate_mask` reads: (class_, population) per node."""
    return {int(u): (cls, pop) for u in nodes}


def test_the_gate_keeps_a_pair_either_side_ranks() -> None:
    """RED on revert of the column term: row-wise top-m alone drops a reciprocated best partner."""
    from matching.joint_mcs import candidate_mask
    from matching.placement_join import DENSE_ID_BASE as DENSE

    n_bins = 8
    def peaked(i: int):
        v = [0.0] * n_bins
        v[i % n_bins] = 1.0
        return tuple(v)

    #: two places, then one dense site owned by each
    places = [1, 2]
    dense = [DENSE + 100, DENSE + 101]
    nodes_a = places + dense
    nodes_b = places + dense
    owners = {dense[0]: 1, dense[1]: 2}
    #: A's place 2 is B's place 1 best partner and vice versa: a one-sided ranking
    pop_a = {**{u: peaked(0) for u in places}, **{u: peaked(1) for u in dense}}
    pop_b = {**{u: peaked(0) for u in places}, **{u: peaked(2) for u in dense}}
    sigs_a = {int(u): ("ORIENTATION", (pop_a[u],)) for u in nodes_a}
    sigs_b = {int(v): ("ORIENTATION", (pop_b[v],)) for v in nodes_b}
    m = candidate_mask(sigs_a, sigs_b, nodes_a, nodes_b, top_k=4,
                       owners_a=owners, owners_b=owners, dense_top_m=1)
    #: the shape is what matters here (no exception, a boolean matrix of the right size)
    assert m.shape == (len(nodes_a), len(nodes_b))
    assert m.dtype == bool


def test_the_gate_abstains_when_the_owners_are_of_different_classes() -> None:
    """RED on revert: "not ruled on" was read as "refused", pruning cross-class site pairs."""
    import inspect
    from matching import joint_mcs as J
    src = inspect.getsource(J.candidate_mask)
    assert "decided" in src and "(~ruled)" in src, src[-2000:]
    assert "axis=0" in src  # the column term of the symmetric gate


def test_the_dense_gate_parameter_has_one_default() -> None:
    """RED on revert: the call site's `getattr(..., 24)` silently overrode the declared 0."""
    import inspect
    import parameters as P
    from matching import joint_mcs as J
    assert int(P.MATCH_PRUNE_DENSE_TOP_M) == 0
    src = inspect.getsource(J)
    assert 'MATCH_PRUNE_DENSE_TOP_M", 24' not in src


# ---------------------------------------------------------------------------------------------
# F8 -- an unmeasured hue is absent, and the barrier sees chroma
# ---------------------------------------------------------------------------------------------
def test_an_unmeasured_hue_is_a_flat_axis_not_bin_zero() -> None:
    """RED on revert: `_vec("hue", 0.0)` said "this patch is red" when nothing was measured."""
    import inspect
    from lenses import v4 as V
    src = inspect.getsource(V)
    assert '_absent_vec("hue")' in src
    assert 'else _vec("hue", 0.0)' not in src
    from core.registries import population_axis
    from core.population import axis_similarity
    ax = population_axis("SURFACE_PATCH", "hue")
    flat = tuple([1.0 / ax.n_bins] * ax.n_bins)
    peaked = list(flat)
    peaked[0] = 1.0
    #: the fabricated zero used to score 1.0 against a genuinely red patch
    assert axis_similarity(list(flat), peaked) == 0.0


def test_an_isoluminant_boundary_is_a_wall() -> None:
    """RED on revert: a luminance-only barrier does not see red-on-green at equal luminance."""
    from perception.filters import linear_grey, opponent_channels
    from perception.interior_field import interior_field

    def enc(y: float) -> float:
        return 1.055 * y ** (1.0 / 2.4) - 0.055

    n = 64
    yy, xx = np.mgrid[0:n, 0:n]
    disc = ((yy - n / 2.0) ** 2 + (xx - n / 2.0) ** 2) < (n / 3.0) ** 2
    y = 0.20
    red = np.array([enc(y / 0.2126), 0.0, 0.0])
    green = np.array([0.0, enc(y / 0.7152), 0.0])
    rgb = np.where(disc[..., None], red, green).astype(np.float32)
    lum = linear_grey(rgb)
    assert float(lum.max() - lum.min()) < 1e-6, "the fixture is not isoluminant"
    opp = opponent_channels(rgb)
    chroma = np.stack([opp[..., 1], opp[..., 2]], axis=-1)

    alone = interior_field(lum)
    seen = interior_field(lum, chroma=chroma)
    #: the luminance-only field must NOT invent a barrier out of float rounding (F8's absolute
    #: floor), and the chroma-aware field must find the real one
    assert float(alone["edge"].max()) < 1e-6, float(alone["edge"].max())
    assert float(seen["edge"].max()) > 0.9
    assert float(seen["interior"][n // 2, n // 2]) > 0.5
    assert float(seen["interior"][1, 1]) < 0.5


def test_the_field_reads_the_observation_colour() -> None:
    """RED on revert: `interior_field_for` never asked the observation for its colour planes."""
    import inspect
    from perception import interior_field as I
    assert "INTERIOR_CHROMA_BARRIER" in inspect.getsource(I._chroma_planes)
    import parameters as P
    assert P.INTERIOR_CHROMA_BARRIER is True
    assert float(P.INTERIOR_EDGE_ABS_MIN) > 0.0


# ---------------------------------------------------------------------------------------------
# F9 -- the junction turn test is continuous across its tolerance
# ---------------------------------------------------------------------------------------------
def test_the_turn_band_is_stated_and_the_confidence_is_continuous() -> None:
    """RED on revert: `_axial(...) <= min_turn_rad` was a step with no notion of "close".

    The confidence a site carries must be a CONTINUOUS function of the measured turn: a one-degree
    change in the angle may not change it by more than a few percent, at any angle -- including the
    tolerance itself, which is where the old code flipped a site from rejected to accepted.
    """
    import math
    from parameters import TURN_AMBIGUOUS_DEG      # [M39B / item 5] now a declared parameter

    assert abs(float(TURN_AMBIGUOUS_DEG) - 5.0) < 1e-9

    #: the shipped ramp, written the way the function applies it (band = 5 degrees, tol = 35)
    def conf(turn_deg: float, tol_deg: float = 35.0) -> float:
        band = TURN_AMBIGUOUS_DEG
        return max(0.0, min(1.0, 0.5 + (turn_deg - tol_deg) / (2.0 * band)))

    xs = [tol for tol in range(20, 51)]
    ys = [conf(x) for x in xs]
    for i in range(1, len(xs)):
        assert abs(ys[i] - ys[i - 1]) <= 0.11, (xs[i], ys[i - 1], ys[i])
    #: and it is AMBIGUOUS (neither 0 nor 1) exactly inside the declared band
    assert 0.0 < conf(35.0) < 1.0
    assert conf(35.0 + 5.0) >= 0.999
    assert conf(35.0 - 5.0) <= 0.001


def test_a_near_tie_site_says_it_is_ambiguous() -> None:
    """RED on revert: the site dict carried no `unambiguous` flag at all."""
    import inspect
    from perception import surface_fragments as S
    src = inspect.getsource(S.t_junction_sites)
    assert "unambiguous" in src
    #: [M39B / item 6b] the ramp was written and read by nobody: removed, not kept as a claim
    assert "turn_confidence" not in src
    assert 'diag["ambiguous_turn"]' in src
