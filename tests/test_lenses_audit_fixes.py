"""Audit fixes in lenses/ (from fa7f6a6): fold-bin centring, illusory
strength clamping, polarity span clamp, open-polyline curvature
endpoints, SurfaceLens pooled precedence, JunctionLens arity guard,
ContourLens figure-ground tangent resolution, EndStopped plateau /
energy-masked argmax, and keypoint NMS scale precomputation.

Each test pins the FIXED behaviour; several are false on the old code
(noted per test).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts.registries import POPULATION_SLOTS
from contracts.types import Detection, TypedSignature


def _det(k, class_, quantized, alpha, z=1.0, relation="X", population=(),
         rho=()):
    return Detection(
        k=k, source_layer=1, scale=0,
        sigma=TypedSignature(kind="CANONICAL", class_=class_,
                               relation=relation, quantized=tuple(quantized),
                               population=tuple(population)),
        alpha=alpha, z=z, t=0, rho=tuple(rho))


class _Graph:
    """Minimal concept-graph stub: counts node creations."""
    def __init__(self):
        self.calls = 0

    def get_or_create_pattern_node(self, *a, **k):
        self.calls += 1
        return 4242

    def get_outgoing_edges(self, n):
        return []

    def get_incoming_edges(self, n):
        return []


# ---------------------------------------------------------------- A1 fold
def test_region_shape_fold_population_uses_bin_centre():
    """Behavioural: a square ring has fold_bin 3 (contour_self_symmetry);
    the emitted REGION_SHAPE fold population must be the bump for the
    bin CENTRE 3.5 -- not the old edge-scaled 3/5*6 = 3.6 -- and its
    readout centre must stay inside the declared span (0, 6).
    (population_centre_bins is a lossy readout on a 6-bin axis, so the
    exact-value assertion is bump-vector equality with the reference
    bump for 3.5, plus inequality with the bump for 3.6.)"""
    from contracts.population import population_centre_bins
    from contracts.registries import POPULATION_SLOTS, population_axis, population_for_slot_value
    from fixed_features.derived_common import contour_self_symmetry
    from fixed_features.v4 import RegionShapeLens

    sq = [(30.0, 30.0), (70.0, 30.0), (70.0, 70.0), (30.0, 70.0)]
    _sym, _axis, fold_bin = contour_self_symmetry(sq)
    assert fold_bin == 3.0
    anchors = [10 ** 9 + i for i in range(1, 5)]
    pos = {a: p for a, p in zip(anchors, sq)}
    chain = _det("PEAK_CHAIN", "PEAK_CHAIN", (0.0, 0.0, 0.0, 1.0),
                 10 ** 9 + 10 ** 5 + 3,
                 rho=tuple(("member", a, i, "+")
                           for i, a in enumerate(anchors)))
    out = RegionShapeLens().step(0, None, None, pos, None,
                                 {"PEAK_CHAIN": [chain]}, 1.0, None,
                                 NS(image_shape=(100, 100)))
    assert len(out) == 1
    d = out[0]
    assert d.sigma.quantized[-1] == fold_bin          # lookup key unchanged
    names = [getattr(s, "name", None) for s in POPULATION_SLOTS["REGION_SHAPE"]]
    fold_vec = d.sigma.population[names.index("fold")]
    want = population_for_slot_value("REGION_SHAPE", "fold", fold_bin + 0.5)
    assert np.allclose(fold_vec, want, atol=1e-12)
    old = population_for_slot_value("REGION_SHAPE", "fold",
                                    fold_bin / 5.0 * 6.0)
    assert not np.allclose(fold_vec, old, atol=1e-9)
    centre = population_centre_bins(
        fold_vec, population_axis("REGION_SHAPE", "fold"))
    assert 0.0 < centre < 6.0


# ---------------------------------------------------------------- A2 illusory
def _illusory(z_pair, dist=3.0):
    from fixed_features.v4 import IllusoryContourLens
    es = lambda a, z: _det("EndStopped", "ENDSTOPPED", (0.0, 0.0, 0.0), a, z=z)
    return IllusoryContourLens().step(
        0, None, None, {101: (0.0, 0.0), 202: (dist, 0.0)}, None,
        {"EndStopped": [es(101, z_pair), es(202, z_pair)]}, 1.0)


def test_illusory_strength_is_clamped_before_bin_and_population():
    """strength_norm (min(1, strength)) was computed then ignored: the bin
    and the population both consumed the RAW strength, so a pair with
    strength 2.4 saturated the bin but pushed the graded bump past the
    axis.  After the fix any over-range strength behaves EXACTLY as
    strength == 1."""
    over = _illusory(2.0)          # raw strength = 4 * exp(-0.5) > 1
    assert over, "no illusory pair emitted"
    # strength exactly 1: z^2 * exp(-3/6) == 1  ->  z = exp(0.25)
    exact = _illusory(math.exp(0.25))
    assert exact
    assert over[0].sigma.quantized == exact[0].sigma.quantized
    for a, b in zip(over[0].sigma.population, exact[0].sigma.population):
        assert np.allclose(a, b, atol=1e-12)
    # and the bin is the top level, not beyond it
    assert over[0].sigma.quantized[-1] == 7.0


# ---------------------------------------------------------------- A3 polarity
def test_anchor_polarity_clamps_to_declared_span():
    """The POLARITY axis is declared [-1, 1]; the |even|-weighted mean
    over the unweighted rms can exceed it on spiky arrays, and a
    hand-built polarity_split need not be in range.  Old code returned
    the raw ratio (e.g. 1.7) as the continuous population value."""
    from fixed_features.base import PolarityLens
    even = np.array([10.0] + [-0.01] * 99, dtype=np.float32)
    cls, signed = PolarityLens._anchor_polarity(
        {"simple": even.reshape(1, 100, 1)})
    assert cls == 2 and signed == 1.0
    base = {"simple": np.array([1.0, -1.0], dtype=np.float32).reshape(1, 2, 1)}
    assert PolarityLens._anchor_polarity({**base, "polarity_split": 1.7}) == (2, 1.0)
    assert PolarityLens._anchor_polarity({**base, "polarity_split": -2.3}) == (0, -1.0)
    # in-range and empty inputs are unchanged
    assert PolarityLens._anchor_polarity({**base, "polarity_split": 0.3}) == (1, 0.3)
    assert PolarityLens._anchor_polarity({}) == (1, 0.0)


def test_anchor_polarity_non_finite_split_abstains():
    """[Audit-2] min/max clamping turns NaN into -1.0 (strong OFF) and
    +inf into +1.0 (strong ON) -- a non-finite or bool split is NO
    measurement and must read balanced (1, 0.0), never a verdict."""
    from fixed_features.base import PolarityLens
    base = {"simple": np.array([1.0, -1.0], dtype=np.float32).reshape(1, 2, 1)}
    for bad in (float("nan"), float("inf"), float("-inf"), True, False):
        assert PolarityLens._anchor_polarity(
            {**base, "polarity_split": bad}) == (1, 0.0), bad
    # a NaN sample in the fallback array abstains the same way
    nanarr = np.array([np.nan, 1.0], dtype=np.float32).reshape(1, 2, 1)
    assert PolarityLens._anchor_polarity({"simple": nanarr}) == (1, 0.0)


# ---------------------------------------------------------------- A4 curvature endpoints
def test_open_polyline_endpoints_do_not_pollute_curvature_histogram():
    """On an open polyline the clamped endpoints have a zero neighbour
    vector, so their turn is 0 by construction (mid bin).  Their arc
    weight used to land in the mid bin as fabricated straightness.
    Old code: mid bin (index 8 of 16) > 0 for this elbow walk."""
    from fixed_features.derived_common import polyline_shape_descriptor
    poly = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    hist_bins, *_rest = polyline_shape_descriptor(
        poly, NS(image_shape=(10, 10)), closed=False)
    assert hist_bins[8] == 0.0            # theta == 0 bin: endpoints excluded
    assert max(hist_bins) > 0.0           # the real turns are still counted
    # a closed ring keeps every vertex (periodic neighbours are real)
    ring_bins, *_ = polyline_shape_descriptor(
        poly, NS(image_shape=(10, 10)), closed=True)
    assert max(ring_bins) > 0.0 and ring_bins[8] == 0.0


# ---------------------------------------------------------------- A5 surface precedence
def _color_det_lum0():
    return _det("Color", "COLOR", (0.0, 0.0, 0.0, 0.0, 0.0), 555)


def _surface(c_det, flank, pooled_planes):
    from fixed_features.v4 import SurfaceLens
    anchor = 777
    interior = {"interior": np.ones((21, 21))} if pooled_planes else None
    return SurfaceLens()._emit_one(
        0, anchor, 1.0, [], c_det, None, flank, {}, None,
        {anchor: (10.0, 10.0)}, interior, pooled_planes)


def test_surface_pooled_material_overrides_colour_in_bins():
    """The enclosure-pooled override was trapped inside `if not c_q:`,
    so with BOTH a colour detection and pooled planes the bins read
    COLOR while the population read pooled.  Old code: lum bin 0.0
    (the colour det).  Fixed: pooled lum 0.875 -> bin 7.0."""
    from contracts.slots import slot_value
    planes = {"lum": np.full((21, 21), 0.875), "sat": np.zeros((21, 21)),
              "hue_cos": np.ones((21, 21)), "hue_sin": np.zeros((21, 21)),
              "tex": np.zeros((21, 21))}
    d = _surface(_color_det_lum0(), None, planes)
    assert slot_value(d.sigma, "SURFACE_PATCH", "lum") == 7.0
    # without pooled planes the colour detection still governs (unchanged)
    d2 = _surface(_color_det_lum0(), None, None)
    assert slot_value(d2.sigma, "SURFACE_PATCH", "lum") == 0.0


def test_surface_degraded_fallback_abstains_flat_on_absent_slots(monkeypatch):
    """[Audit-3] when `_surface_population` returns () the bins fallback
    must ABSTAIN (flat uniform vector) on ABSENT slots, not put a sharp
    bump at bin 0.  The stored quantized keeps ABSENT; the population
    vectors for the unmeasured material axes are flat."""
    import fixed_features.v4 as V4
    from contracts.registries import ABSENT, population_slot_vector
    monkeypatch.setattr(V4, "_surface_population", lambda **k: ())
    d = _surface(None, None, None)   # source-less: lum/sat/hue ABSENT
    assert d.sigma.quantized[1] == ABSENT   # lum
    assert d.sigma.quantized[2] == ABSENT   # hue
    assert d.sigma.quantized[3] == ABSENT   # sat
    for name, n_bins in (("lum", 8), ("hue", 16), ("sat", 8)):
        vec = population_slot_vector(d.sigma.population,
                                     "SURFACE_PATCH", name)
        assert len(vec) == n_bins
        assert all(v == pytest.approx(1.0 / n_bins) for v in vec), name


def test_surface_partial_pooled_unpopulated_colour_agrees_with_bins(monkeypatch):
    """[Audit-3, as amended by B7/FF-16 + R5] partial pooled (lum only)
    + colour det WITH bins but population=() + flank present: both
    readings must AGREE -- pooled for lum, c_q for sat.  Hue is the
    B7 carve-out: a pooled-None hue abstains (ABSENT/flat) in both
    readings instead of substituting the neighbouring colour det's
    hue, because the enclosed material measured no hue (neighbour
    hue would fabricate it).  `_surface_population` bails to () and
    the bins fallback rebuilds the population from the same
    quantized the lookup key carries.  (R5.6 attribution: this test
    passed pre-B7 and was stale against B7's deliberate, probed
    semantics -- updated here, behaviour unchanged.)"""
    import fixed_features.v4 as V4
    from contracts.registries import ABSENT, is_absent, population_for_bins, population_slot_vector
    from contracts.slots import slot_value

    c_det = _det("Color", "COLOR", (0.0, 0.0, 0.0, 4.0, 8.0), 555,
                 population=())   # bins present, no graded vectors
    flank = {"mean_lum_left": 0.25, "mean_sat_contrast": 0.75,
             "mean_hue": 1.0, "lum_variance": 0.0, "members": ()}
    monkeypatch.setattr(
        V4, "_enclosure_pooled_material",
        lambda *a, **k: {"lum": 0.875, "sat": None, "hue": None, "tex": 0.0})
    planes = {"lum": np.zeros((21, 21)), "sat": np.zeros((21, 21)),
              "hue_cos": np.ones((21, 21)), "hue_sin": np.zeros((21, 21)),
              "tex": np.zeros((21, 21))}
    d = _surface(c_det, flank, planes)
    assert slot_value(d.sigma, "SURFACE_PATCH", "lum") == 7.0   # pooled
    assert slot_value(d.sigma, "SURFACE_PATCH", "sat") == 4.0   # c_q, not flank 6
    # [B7/FF-16] pooled-None hue abstains -- NOT c_q 8, NOT flank ~3
    assert slot_value(d.sigma, "SURFACE_PATCH", "hue") == ABSENT
    # population is exactly the bins fallback of the same quantized,
    # rebuilt with _emit_one's Audit-2 idiom: ABSENT bins sanitize to
    # 0.0 for the bump call, then abstained axes are flattened to the
    # uniform abstention (population_for_bins itself does not check
    # is_absent -- R5.6: the previous bare rebuild compared peaked
    # bin-0 bumps against correct flat abstentions once B7 made the
    # hue bin ABSENT here).
    want = population_for_bins(
        "SURFACE_PATCH",
        tuple(0.0 if is_absent(_q) else _q for _q in d.sigma.quantized))
    want = tuple(
        tuple([1.0 / len(_vec)] * len(_vec)) if is_absent(_q) else _vec
        for _q, _vec in zip(d.sigma.quantized, want))
    for got_vec, want_vec in zip(d.sigma.population, want):
        assert np.allclose(got_vec, want_vec, atol=1e-12)
    for name in ("lum", "sat"):
        vec = population_slot_vector(d.sigma.population,
                                     "SURFACE_PATCH", name)
        assert max(vec) > 2.0 / len(vec)   # peaked (measured), not flat
    hue_vec = population_slot_vector(d.sigma.population,
                                     "SURFACE_PATCH", "hue")
    assert all(v == pytest.approx(1.0 / 16.0) for v in hue_vec)  # B7 abstain


def test_surface_full_pooled_unpopulated_colour_still_governs(monkeypatch):
    """[Audit-3 guard] the bail above must NOT fire when pooled supplies
    all three axes: pooled governs even with an unpopulated colour det
    (sat bin 2 from pooled 0.25, not the colour det's 4)."""
    import fixed_features.v4 as V4
    from contracts.slots import slot_value
    c_det = _det("Color", "COLOR", (0.0, 0.0, 0.0, 4.0, 8.0), 555,
                 population=())
    monkeypatch.setattr(
        V4, "_enclosure_pooled_material",
        lambda *a, **k: {"lum": 0.875, "sat": 0.25, "hue": math.pi,
                         "tex": 0.0})
    planes = {"lum": np.zeros((21, 21)), "sat": np.zeros((21, 21)),
              "hue_cos": np.ones((21, 21)), "hue_sin": np.zeros((21, 21)),
              "tex": np.zeros((21, 21))}
    d = _surface(c_det, None, planes)
    assert slot_value(d.sigma, "SURFACE_PATCH", "lum") == 7.0
    assert slot_value(d.sigma, "SURFACE_PATCH", "sat") == 2.0
    assert slot_value(d.sigma, "SURFACE_PATCH", "hue") == 8.0


def test_surface_flank_none_hue_abstains_on_both_paths():
    """[Audit-2] flank mean_hue None (unmeasured): the bins carry the
    ABSENT sentinel on the hue slot (never fed to qi_circ, never the
    fabricated RED 0.0) and the population hue vector is the flat
    abstention -- the two readings agree that hue was not measured.
    The measured flank axes are unaffected."""
    from contracts.registries import ABSENT, population_slot_vector
    from contracts.slots import slot_value
    flank = {"mean_lum_left": 0.5, "mean_sat_contrast": 0.25,
             "mean_hue": None, "lum_variance": 0.0, "members": ()}
    d = _surface(None, flank, None)
    assert d.sigma.quantized[2] == ABSENT
    assert slot_value(d.sigma, "SURFACE_PATCH", "lum") == 4.0
    hue_vec = population_slot_vector(d.sigma.population, "SURFACE_PATCH", "hue")
    assert len(hue_vec) == 16
    assert all(v == pytest.approx(1.0 / 16.0) for v in hue_vec)


def test_surface_partial_pooled_falls_back_per_axis_to_colour(monkeypatch):
    """[Audit-2 contract as amended by B3 + B7; R5.6] pooled axis >
    colour axis > flank axis > abstain on BOTH readings, EXCEPT hue
    under an active pooled branch abstains on pooled-None (B7/FF-16
    carve-out) and the grad axes abstain with no ownership field
    (B3/FF-3).  Partial pooled (lum measured, sat/hue None) with a
    colour detection present: lum reads pooled, sat reads COLOUR in
    bins AND population, hue abstains in both readings."""
    import fixed_features.v4 as V4
    from contracts.population import population_centre_bins
    from contracts.registries import ABSENT, population_axis, population_from_values, population_slot_vector
    from contracts.slots import slot_value

    cpop = population_from_values("COLOR", (-0.875, 0.0, 0.0, 0.4375, math.pi))
    c_det = _det("Color", "COLOR", (0.0, 0.0, 0.0, 4.0, 8.0), 555,
                 population=cpop)
    monkeypatch.setattr(
        V4, "_enclosure_pooled_material",
        lambda *a, **k: {"lum": 0.875, "sat": None, "hue": None, "tex": 0.0})
    planes = {"lum": np.zeros((21, 21)), "sat": np.zeros((21, 21)),
              "hue_cos": np.ones((21, 21)), "hue_sin": np.zeros((21, 21)),
              "tex": np.zeros((21, 21))}
    d = _surface(c_det, None, planes)
    # bins: lum pooled (0.875 -> 7), sat colour level (4), hue
    # abstains (B7 pooled-governs-hue carve-out)
    assert slot_value(d.sigma, "SURFACE_PATCH", "lum") == 7.0
    assert slot_value(d.sigma, "SURFACE_PATCH", "sat") == 4.0
    assert slot_value(d.sigma, "SURFACE_PATCH", "hue") == ABSENT
    # quantized layout (shape, lum, hue, sat, tex, grad_mag, grad_side):
    # measured axes are never ABSENT; hue (B7) and grad axes (B3, no
    # ownership fixture) abstain deliberately.
    _q = d.sigma.quantized
    assert _q[1] != ABSENT and _q[3] != ABSENT and _q[4] != ABSENT
    assert _q[2] == ABSENT and _q[5] == ABSENT and _q[6] == ABSENT
    # population: same sources per axis (sat = colour vector verbatim)
    got = population_slot_vector(d.sigma.population,
                                 "SURFACE_PATCH", "sat")
    want = population_slot_vector(cpop, "COLOR", "sat")
    assert np.allclose(got, want, atol=1e-12), "sat"
    hue_vec = population_slot_vector(d.sigma.population,
                                     "SURFACE_PATCH", "hue")
    assert all(v == pytest.approx(1.0 / 16.0) for v in hue_vec)  # B7 abstain
    lum_vec = population_slot_vector(d.sigma.population,
                                     "SURFACE_PATCH", "lum")
    lum_centre = population_centre_bins(
        lum_vec, population_axis("SURFACE_PATCH", "lum"))
    assert lum_centre > 5.0   # pooled lum, not the colour det's bin 0


# ---------------------------------------------------------------- A6 junction arity
def test_junction_lens_rejects_two_slot_rows():
    """The representatives guard was <3; the node-building pass was <2.
    Every spine-family class has arity >= 3 and nothing downstream
    reads quantized[2] here, so a 2-slot row is malformed.  Old code
    created a graph node for it (calls == 1)."""
    from fixed_features.v2 import JunctionLens
    pos = {777: (0.0, 0.0)}
    g = _Graph()
    out = JunctionLens().step(0, g, None, pos, None,
                              {"Orientation": [_det("Orientation", "ORIENTATION",
                                                    (1.0, 2.0), 777)]},
                              1.0, None, None)
    assert out == [] and g.calls == 0
    # a well-formed 3-slot row still passes the gate
    g3 = _Graph()
    JunctionLens().step(0, g3, None, pos, None,
                        {"Orientation": [_det("Orientation", "ORIENTATION",
                                              (1.0, 2.0, 3.0), 777)]},
                        1.0, None, None)
    assert g3.calls == 1


# ---------------------------------------------------------------- B8 tangent / FG gate
def _chain(members, closed, alpha=10 ** 9 + 10 ** 5 + 9):
    det = _det("PEAK_CHAIN", "PEAK_CHAIN",
               (0.0, 0.0, 0.0, 1.0 if closed else 0.0), alpha)
    object.__setattr__(det, "rho",
                       tuple(("member", m, i, "+")
                             for i, m in enumerate(members)))
    return det


def test_contour_tangent_is_local_and_ring_aware():
    """Old code returned the whole-chain chord pts[-1]-pts[0]: ~0 (None)
    on a closed ring and direction-blind on an open chain.  Fixed:
    local central difference, wrapping iff the chain is closed."""
    from fixed_features.v2 import _contour_tangent
    p1, p2, p3 = 10 ** 9 + 1, 10 ** 9 + 2, 10 ** 9 + 3
    pos = {p1: (0.0, 0.0), p2: (10.0, 0.0), p3: (10.0, 10.0)}
    open_chain = _chain([p1, p2, p3], closed=False)
    # interior member: diagonal of its two neighbours
    t = _contour_tangent(NS(alpha=p2), pos, [open_chain])
    assert t == pytest.approx((2 ** -0.5, 2 ** -0.5))
    # open end: one-sided
    assert _contour_tangent(NS(alpha=p3), pos, [open_chain]) == (0.0, 1.0)
    # closed ring vertex at p1: wrap to p3 -> straight down
    ring = _chain([p1, p2, p3], closed=True)
    assert _contour_tangent(NS(alpha=p1), pos, [ring]) == (0.0, -1.0)
    # a REGION anchor (the old call's argument) matches no member: None,
    # which is exactly why the FG pruning was dead.
    assert _contour_tangent(NS(alpha=37), pos, [open_chain]) is None


def test_ownership_contradiction_helper():
    from fixed_features.v2 import _ownership_contradicts
    # figure claimed LEFT of travel (+x): neighbour below (-y) contradicts
    assert _ownership_contradicts(1.0, (1.0, 0.0), 0.0, -5.0) is True
    assert _ownership_contradicts(1.0, (1.0, 0.0), 0.0, 5.0) is False
    assert _ownership_contradicts(-1.0, (1.0, 0.0), 0.0, 5.0) is True
    # ambiguous ownership / longitudinal neighbour never contradict
    assert _ownership_contradicts(0.2, (1.0, 0.0), 0.0, -5.0) is False
    assert _ownership_contradicts(1.0, (1.0, 0.0), 5.0, 0.0) is False


def test_contour_tangent_ring_matches_travel_members():
    """[Audit-2] on a closed ring the tangent must use the SAME travel
    order fragment_ownership._travel_members derives (the producer of
    the ownership sign): met whether rho is CCW, reversed, or
    scrambled.  Old code used raw rho order / the whole-chain chord."""
    from fixed_features.v2 import _contour_tangent
    from contours_ownership.fragment_ownership import _travel_members
    p1, p2, p3, p4 = [10 ** 9 + i for i in (1, 2, 3, 4)]
    rpos = {p1: (0.0, 0.0), p2: (10.0, 0.0), p3: (10.0, 10.0), p4: (0.0, 10.0)}
    for order in ([p1, p2, p3, p4], [p1, p4, p3, p2], [p2, p4, p1, p3]):
        ch = _chain(order, closed=True)
        anchors_t, pos_t, _i, closed_t = _travel_members(ch, rpos)
        assert closed_t
        i2 = anchors_t.index(p2)
        n = len(pos_t)
        ex = pos_t[(i2 + 1) % n][0] - pos_t[(i2 - 1) % n][0]
        ey = pos_t[(i2 + 1) % n][1] - pos_t[(i2 - 1) % n][1]
        m = math.hypot(ex, ey)
        got = _contour_tangent(NS(alpha=p2), rpos, [ch])
        assert got == pytest.approx((ex / m, ey / m)), order


def test_contour_tangent_hairpin_one_sided_fallback():
    """[Audit-2] interior vertex whose neighbours coincide (hairpin):
    the central difference is zero; the one-sided fallback through the
    member itself yields a unit tangent instead of None (the old
    fallback recomputed the same zero vector)."""
    from fixed_features.v2 import _contour_tangent
    h1, h2, h3 = [10 ** 9 + i for i in (11, 12, 13)]
    hpos = {h1: (-10.0, 0.0), h2: (0.0, 0.0), h3: (-10.0, 0.0)}
    ch = _chain([h1, h2, h3], closed=False)
    assert _contour_tangent(NS(alpha=h2), hpos, [ch]) == (1.0, 0.0)


def test_contour_tangent_malformed_ordinal_skipped():
    """[Audit-2] a non-int role ordinal skips that role instead of
    raising; the remaining members still resolve a tangent."""
    from fixed_features.v2 import _contour_tangent
    h1, h2, h3, h4 = [10 ** 9 + i for i in (21, 22, 23, 24)]
    hpos = {h1: (-10.0, 0.0), h2: (0.0, 5.0), h3: (0.0, 0.0), h4: (10.0, 0.0)}
    ch = _det("PEAK_CHAIN", "PEAK_CHAIN", (0.0, 0.0, 0.0, 0.0),
              10 ** 9 + 10 ** 5 + 21,
              rho=(("member", h1, 0, "+"), ("member", h2, "x", "+"),
                   ("member", h3, 2, "+"), ("member", h4, 3, "+")))
    assert _contour_tangent(NS(alpha=h3), hpos, [ch]) == (1.0, 0.0)
    # the malformed member itself simply has no tangent (no raise)
    assert _contour_tangent(NS(alpha=h2), hpos, [ch]) is None


class _EdgeGraph:
    """Pattern-node stub: distinct node per (kind, signature hash, alpha),
    continuity edges laid down explicitly."""
    def __init__(self):
        self._nids = {}
        self._edges = {}

    def get_or_create_pattern_node(self, k, h, signature=None):
        if h not in self._nids:
            self._nids[h] = 1000 + len(self._nids)
        return self._nids[h]

    def nid_for(self, d):
        from contracts.hashing import _node_signature_hash
        from contracts.place_key import salted_sig_hash
        h = salted_sig_hash(d.k, _node_signature_hash(d.sigma), d.alpha)
        return self.get_or_create_pattern_node(d.k, h, signature=d.sigma)

    def link(self, a, b):
        from contracts.types import EdgeType
        self._edges.setdefault(a, []).append(NS(
            edge_type=EdgeType.ORIENTATION_CONTINUITY, parent=a, child=b,
            observed_at=0, pending_signal=1.0, weight=1.0))

    def get_outgoing_edges(self, n):
        return list(self._edges.get(n, []))

    def get_incoming_edges(self, n):
        return []


def _contour_step(chain_pts, u_pos, v_pos, bo_u_bin, bo_v_bin,
                  bo_u_peak_idx=1):
    """One ContourLens.step over two Orientation instances u(37)/v(38)
    linked by a continuity edge, an open PEAK_CHAIN along chain_pts,
    and optional FIGURE_SIDE_FIELD BorderOwnership rows (signed bins:
    7 -> +0.875, 0 -> -0.875, 3 -> -0.125 ambiguous). bo_u_peak_idx is
    the chain index whose peak carries u's BO row."""
    from fixed_features.v2 import ContourLens
    peaks = [10 ** 9 + i for i in range(1, len(chain_pts) + 1)]
    chain = _det("PEAK_CHAIN", "PEAK_CHAIN", (0.0, 0.0, 0.0, 0.0),
                 10 ** 9 + 10 ** 5 + 9,
                 rho=tuple(("member", p, i, "+")
                           for i, p in enumerate(peaks)))
    u = _det("Orientation", "ORIENTATION", (0.0, 0.0, 0.0), 37)
    v = _det("Orientation", "ORIENTATION", (0.0, 0.0, 0.0), 38)
    pos = {37: u_pos, 38: v_pos}
    pos.update({p: pt for p, pt in zip(peaks, chain_pts)})
    dets = {"Orientation": [u, v], "PEAK_CHAIN": [chain],
            "BorderOwnership": []}
    if bo_u_bin is not None:
        dets["BorderOwnership"].append(_det(
            "BorderOwnership", "BORDER_OWNERSHIP",
            (0.0, float(bo_u_bin), 0.0, 0.0), peaks[bo_u_peak_idx],
            relation="FIGURE_SIDE_FIELD"))
    if bo_v_bin is not None:
        dets["BorderOwnership"].append(_det(
            "BorderOwnership", "BORDER_OWNERSHIP",
            (0.0, float(bo_v_bin), 0.0, 0.0), peaks[2],
            relation="FIGURE_SIDE_FIELD"))
    g = _EdgeGraph()
    g.link(g.nid_for(u), g.nid_for(v))
    return ContourLens().step(0, g, None, pos, None, dets, 10.0, None, None)


def _members(out):
    return [[r[1] for r in d.rho if r[0] == "member"] for d in out]


def test_contourlens_fg_gate_drops_u_contradicted_edge():
    """End-to-end (real bo_for_region resolution): u's fragment claims
    figure LEFT (+0.875) of +x travel, but v lies BELOW the line
    (y=-5): the u->v edge is pruned, both instances end singleton, no
    Contour is emitted.  The consistent-sign control keeps the edge."""
    straight = [(-10.0, 0.0), (0.0, 0.0), (10.0, 0.0)]
    out = _contour_step(straight, (0.0, 0.0), (10.0, -5.0), 7, None)
    assert out == []
    out_ok = _contour_step(straight, (0.0, 0.0), (10.0, -5.0), 0, None)
    assert _members(out_ok) == [[37, 38]]


def test_contourlens_fg_gate_drops_v_only_contradicted_edge():
    """End-to-end: u's ownership is ambiguous (cannot contradict), but
    v's fragment (diagonal tangent at its peak, signed -0.875) places
    u on the wrong side: the edge is dropped from the v side alone --
    the old u-only loop kept it by index order."""
    bent = [(-10.0, 0.0), (0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    out = _contour_step(bent, (0.0, 0.0), (10.0, 0.0), 3, 0)
    assert out == []
    out_ok = _contour_step(bent, (0.0, 0.0), (10.0, 0.0), 3, 7)
    assert _members(out_ok) == [[37, 38]]


def test_contourlens_fg_gate_measures_from_bo_anchor_position():
    """[Audit-2] the displacement is measured from the BO anchor's own
    position (peak at y=2), not the region anchor (y=0): v at y=1 is
    consistent from the region anchor but contradicted from the peak
    where tang/signed were evaluated -- the edge is dropped."""
    raised = [(-10.0, 2.0), (0.0, 2.0), (10.0, 2.0)]
    out = _contour_step(raised, (0.0, 0.0), (10.0, 1.0), 7, None)
    assert out == []


# ---------------------------------------------------------------- B9 endstopped
def test_endstopped_flat_plateau_emits_nothing():
    """win == 0 on a flat plateau satisfied >= the max filter, emitting
    z=0 detections with no terminator contrast.  Old code emitted."""
    from fixed_features.derived_base import EndStoppedLens
    Eg = np.ones((2, 2, 32, 32), dtype=np.float32)
    obs = NS(_gabor_complex=Eg, _gabor_thetas=[0.0, math.pi / 2],
             _gabor_sfs=[0.1, 0.2])
    out = EndStoppedLens().step(0, None, None, {}, None, {}, 0.0, None, obs)
    assert out == []


def test_endstopped_argmax_ignores_low_energy_channels(monkeypatch):
    """The per-pixel channel argmax read raw rel_best: a low-energy
    channel with a higher suppression ratio won over the channel the
    energy mask had selected.  Old code: sf slot 0 (the low-energy
    channel).  Fixed: sf slot 7, strength from the qualified channel."""
    import fixed_features.derived_base as DB
    nt, nsf, H, W = 1, 2, 16, 16
    Eg = np.zeros((nt, nsf, H, W), dtype=np.float32)
    Eg[0, 0] = 0.1     # below ENDSTOP_ENERGY_FRAC * gmax
    Eg[0, 1] = 1.0
    rel_s = np.zeros_like(Eg)
    rel_d = np.zeros_like(Eg)
    rel_d[0, 0, 8, 8] = 0.9    # tempting but unqualified
    rel_d[0, 1, 8, 8] = 0.3    # the qualified channel
    side = np.zeros(Eg.shape, dtype=np.int8)

    def fake_map(Eg_, thetas, sfs, kappa=1.5):
        return rel_s, rel_d, side

    monkeypatch.setattr(DB, "compute_endstopped_map", fake_map)
    obs = NS(_gabor_complex=Eg, _gabor_thetas=[0.0], _gabor_sfs=[0.1, 0.2])
    out = DB.EndStoppedLens().step(0, None, None, {}, None, {}, 0.0, None, obs)
    assert len(out) == 1
    q = out[0].sigma.quantized
    assert q[1] == 7.0     # sf: index 1 of 2 -> top bin (qualified channel)
    assert q[3] == 2.0     # strength 0.3 -> bin 2, not the 0.9 channel's 7


# ---------------------------------------------------------------- C10 nms
def test_keypoint_nms_matches_reference_algorithm():
    """_nms precomputes log2(scale) per keypoint; the kept set must be
    identical to the ratio form (the ladder scales are powers of two,
    so the subtraction comparison is exact there)."""
    from fixed_features.keypoints import Keypoint, _nms, SCALE_OCTAVES

    def kp(x, y, scale, resp):
        return Keypoint(kind="corner", x=x, y=y, scale=scale, theta=0.0,
                        coherence=1.0, resp=resp, var_x=1.0, var_y=1.0, dim=2)

    pts = [kp(0, 0, 1.0, 3.0), kp(1, 0, 1.0, 2.0), kp(1, 0, 2.0, 2.5),
           kp(50, 50, 4.0, 1.0), kp(51, 50, 1.0, 0.5), kp(52, 50, 8.0, 0.4)]

    def reference(points, min_sep):
        keep = []
        for p in sorted(points, key=lambda q: (-q.resp, q.kind, q.x, q.y, q.scale)):
            clash = any(abs(p.x - q.x) <= min_sep and abs(p.y - q.y) <= min_sep
                        and abs(math.log2(p.scale / q.scale)) <= SCALE_OCTAVES
                        for q in keep)
            if not clash:
                keep.append(p)
        return keep

    got = _nms(list(pts), 2.0)
    want = reference(pts, 2.0)
    assert [(p.x, p.y, p.scale) for p in got] == \
           [(p.x, p.y, p.scale) for p in want]
    assert len(got) == 5


def test_keypoint_nms_non_positive_scales_do_not_produce_nan():
    """[Audit-2] log2 of a non-positive scale is -inf; two of those
    used to compute -inf - -inf = NaN, which never passes <= the
    octave gate, so co-located invalid points never clashed.  Now
    both -inf reads as the same scale (clash), one -inf as a
    different scale regime (no clash)."""
    from fixed_features.keypoints import Keypoint, _nms

    def kp(x, y, scale, resp):
        return Keypoint(kind="corner", x=x, y=y, scale=scale, theta=0.0,
                        coherence=1.0, resp=resp, var_x=1.0, var_y=1.0, dim=2)

    # two non-positive scales at one spot: the weaker is suppressed
    got = _nms([kp(0, 0, 0.0, 3.0), kp(0, 0, -2.0, 2.0)], 2.0)
    assert [p.resp for p in got] == [3.0]
    # one non-positive vs a valid scale: no scale clash, both survive
    got2 = _nms([kp(0, 0, 0.0, 3.0), kp(0, 0, 1.0, 2.0)], 2.0)
    assert [p.resp for p in got2] == [3.0, 2.0]


def test_chain_clip_bin_rejects_bool_and_degenerate_span():
    """[Audit-2] chain_lens._clip_bin: bool (an int subclass) and a
    degenerate hi <= lo span both return 0, matching
    corner_lens._clip_bin; ordinary values bin as before."""
    from fixed_features.chain_lens import _clip_bin
    assert _clip_bin(True, 10) == 0
    assert _clip_bin(False, 10) == 0
    assert _clip_bin(0.5, 10, 1.0, 1.0) == 0
    assert _clip_bin(0.5, 10, 2.0, 1.0) == 0
    assert _clip_bin(0.5, 10) == 5
    assert _clip_bin(0.0, 10) == 0
    assert _clip_bin("x", 10) == 0
