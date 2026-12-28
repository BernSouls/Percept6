"""Audit fixes in lenses/ (from fa7f6a6): fold-bin centring, illusory
strength clamping, polarity span clamp, open-polyline curvature
endpoints, SurfaceLens pooled precedence, JunctionLens arity guard,
ContourLens figure-ground tangent resolution, EndStopped plateau /
energy-masked argmax, and keypoint NMS scale precomputation.

Each test pins the FIXED behaviour; several are false on the old code
(noted per test).
"""
from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.registries import POPULATION_SLOTS  # noqa: E402
from core.types import Detection, TypedSignature  # noqa: E402


def _det(k, class_, quantized, alpha, z=1.0, relation="X", population=()):
    return Detection(
        k=k, source_layer=1, scale=0,
        sigma=TypedSignature(kind="CANONICAL", class_=class_,
                               relation=relation, quantized=tuple(quantized),
                               population=tuple(population)),
        alpha=alpha, z=z, t=0, rho=())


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
    """The fold slot spans 0..6 in 6 bins; the graded reading of bin k is
    its CENTRE k+0.5.  The old k/5*6 pinned bin 5 on the span EDGE (6.0)
    and spread the rest to edges 0, 1.2, ..., 6.0."""
    from lenses import v4 as V4
    src = inspect.getsource(V4.RegionShapeLens.step)
    assert "float(fold_bin) + 0.5" in src
    assert "/ 5.0 * 6.0" not in src
    # the mapping itself: centres 0.5..5.5 stay inside the span
    for k in range(6):
        assert 0.0 < k + 0.5 < 6.0


# ---------------------------------------------------------------- A2 illusory
def _illusory(z_pair, dist=3.0):
    from lenses.v4 import IllusoryContourLens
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
    from lenses.base import PolarityLens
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


# ---------------------------------------------------------------- A4 curvature endpoints
def test_open_polyline_endpoints_do_not_pollute_curvature_histogram():
    """On an open polyline the clamped endpoints have a zero neighbour
    vector, so their turn is 0 by construction (mid bin).  Their arc
    weight used to land in the mid bin as fabricated straightness.
    Old code: mid bin (index 8 of 16) > 0 for this elbow walk."""
    from lenses.derived_common import polyline_shape_descriptor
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
    from lenses.v4 import SurfaceLens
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
    from core.slots import slot_value
    planes = {"lum": np.full((21, 21), 0.875), "sat": np.zeros((21, 21)),
              "hue_cos": np.ones((21, 21)), "hue_sin": np.zeros((21, 21)),
              "tex": np.zeros((21, 21))}
    d = _surface(_color_det_lum0(), None, planes)
    assert slot_value(d.sigma, "SURFACE_PATCH", "lum") == 7.0
    # without pooled planes the colour detection still governs (unchanged)
    d2 = _surface(_color_det_lum0(), None, None)
    assert slot_value(d2.sigma, "SURFACE_PATCH", "lum") == 0.0


def test_surface_flank_none_hue_never_raises_or_uses_absent():
    """A flank record whose mean_hue is None (unmeasured) must keep the
    0.0 hue level -- never raise in float(None) and never feed the
    ABSENT sentinel into the hue cycle."""
    from core.slots import slot_value
    flank = {"mean_lum_left": 0.5, "mean_sat_contrast": 0.25,
             "mean_hue": None, "lum_variance": 0.0, "members": ()}
    d = _surface(None, flank, None)
    assert slot_value(d.sigma, "SURFACE_PATCH", "hue") == 0.0
    assert slot_value(d.sigma, "SURFACE_PATCH", "lum") == 4.0


# ---------------------------------------------------------------- A6 junction arity
def test_junction_lens_rejects_two_slot_rows():
    """The representatives guard was <3; the node-building pass was <2.
    Every spine-family class has arity >= 3 and nothing downstream
    reads quantized[2] here, so a 2-slot row is malformed.  Old code
    created a graph node for it (calls == 1)."""
    from lenses.v2 import JunctionLens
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
    from lenses.v2 import _contour_tangent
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
    from lenses.v2 import _ownership_contradicts
    # figure claimed LEFT of travel (+x): neighbour below (-y) contradicts
    assert _ownership_contradicts(1.0, (1.0, 0.0), 0.0, -5.0) is True
    assert _ownership_contradicts(1.0, (1.0, 0.0), 0.0, 5.0) is False
    assert _ownership_contradicts(-1.0, (1.0, 0.0), 0.0, 5.0) is True
    # ambiguous ownership / longitudinal neighbour never contradict
    assert _ownership_contradicts(0.2, (1.0, 0.0), 0.0, -5.0) is False
    assert _ownership_contradicts(1.0, (1.0, 0.0), 5.0, 0.0) is False


# ---------------------------------------------------------------- B9 endstopped
def test_endstopped_flat_plateau_emits_nothing():
    """win == 0 on a flat plateau satisfied >= the max filter, emitting
    z=0 detections with no terminator contrast.  Old code emitted."""
    from lenses.derived_base import EndStoppedLens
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
    import lenses.derived_base as DB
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
    from lenses.keypoints import Keypoint, _nms, SCALE_OCTAVES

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
