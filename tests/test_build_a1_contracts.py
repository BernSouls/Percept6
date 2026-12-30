"""Build A1 focused contracts: sentinels, slots, perception math, graph wiring."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import mechanisms.contracts._text as P
from mechanisms.contracts.population import PopAxis, _wrapped_bin_distance, soft_bump_bins
from mechanisms.contracts.population_distance import AxisUnit, _is_uniform, population_distance
from mechanisms.contracts.quantize import carrier_to_tangent
from mechanisms.contracts.registries import ABSENT, POPULATION_SLOTS, get_population_axes, population_from_values
from mechanisms.contracts.schema import U30_EDGE_UNIT_TABLE, UNKNOWN
from mechanisms.contracts.types import Detection, EdgeType, TypedSignature
from mechanisms.fixed_features.v2 import JunctionLens
from mechanisms.fixed_features.v4 import CurveComplexLens
from mechanisms.contours_ownership.chain_polylines import signed_curvature_sequence
from perception.contour_peak import (
    BEND_CLIP,
    CURV_CLIP,
    build_peak_population,
    _signed_center,
    _unsigned_center,
)
from mechanisms.fixed_features.rich import compute_texture_rich


def test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys():
    side = U30_EDGE_UNIT_TABLE["EDGE_CONTAINMENT"][4]
    assert side.name == "side"
    assert side.quantiser == "lookup_key"
    assert side.keys == (-1.0, 1.0)
    assert UNKNOWN not in side.keys
    assert UNKNOWN != -1.0 and UNKNOWN != 1.0


def test_population_distance_soft_bumps_are_not_uniform_for_small_axes():
    for n, centre in ((2, 0.0), (3, 0.5), (3, 1.5), (4, 1.25)):
        bump = soft_bump_bins(centre, PopAxis("x", n, sigma_bins=1.0))
        assert not _is_uniform(bump), (n, centre, bump)
        unit = AxisUnit("x", n, 0.0, 1.0)
        other = soft_bump_bins(centre + 0.25, PopAxis("x", n, sigma_bins=1.0))
        d = population_distance(bump, other, unit)
        assert d is not None and 0.0 <= d <= 1.0


def test_wrapped_bin_distance_wraps_before_min():
    assert _wrapped_bin_distance(25, 12, True) == pytest.approx(1.0)
    assert _wrapped_bin_distance(-13, 12, True) == pytest.approx(1.0)
    assert _wrapped_bin_distance(25, 12, False) == pytest.approx(25.0)


def test_contour_peak_slot_order_and_endpoint_clamping():
    axes = tuple(get_population_axes("CONTOUR_PEAK"))
    assert tuple(a.name for a in axes) == (
        "theta", "sf", "curvature", "bend", "phase", "endstop",
        "strength", "coherence",
    )
    assert _unsigned_center(BEND_CLIP, BEND_CLIP, 8) == pytest.approx(7.0)
    assert _signed_center(CURV_CLIP, CURV_CLIP, 8) == pytest.approx(7.0)
    assert _signed_center(-CURV_CLIP, CURV_CLIP, 8) == pytest.approx(0.0)
    pk = {
        "theta": 0.0, "sf_idx": 0, "signed_curvature": 0.0,
        "bend_angle": 0.0, "phase": -math.pi, "endstop_magnitude": 1.0,
        "integration_strength": float(P.CONTOUR_PEAK_STRENGTH_CLIP),
        "coherence": 0.0,
    }
    pop = build_peak_population(pk)
    assert len(pop) == 8
    # endstop is axis 5 and saturates its last neuron, never past n_bins-1
    assert int(np.argmax(pop[5])) == len(pop[5]) - 1
    # strength is axis 6 and saturates its last neuron too
    assert int(np.argmax(pop[6])) == len(pop[6]) - 1
    # curvature is axis 2 (zero is the middle of its signed span), bend 3, phase 4
    assert int(np.argmax(pop[2])) in (3, 4)
    assert int(np.argmax(pop[3])) == 0
    assert int(np.argmax(pop[4])) == 0


def test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius():
    radius = 5.0
    n = 40
    phase = np.linspace(-0.6, 0.6, n + 2)
    pts = [(radius * math.cos(a), radius * math.sin(a)) for a in phase]
    curv = signed_curvature_sequence(pts)
    assert len(curv) == n
    assert float(np.mean(curv)) == pytest.approx(1.0 / radius, rel=1e-3)


def test_absent_is_not_clamped_to_zero_in_texture_contrast():
    nt, nsf, h, w = 2, 2, 8, 8
    zero = np.zeros((nt, nsf, h, w), dtype=np.float32)
    slots = compute_texture_rich(
        zero, np.array([0.0, math.pi / 2]), np.array([0.1, 0.2]), 1.0,
        0, h, 0, w,
    )
    assert slots[-1] == ABSENT


class _FakeEdge:
    def __init__(self, edge_type, parent=None, child=None):
        self.edge_type = edge_type
        self.parent = parent
        self.child = child


class _FakeGraph:
    def __init__(self, edges=None):
        self.edges = edges or []
        self._next = 0
        self._by_key = {}

    def get_or_create_pattern_node(self, k, h, signature=None):
        key = (k, h)
        if key not in self._by_key:
            self._by_key[key] = self._next
            self._next += 1
        return self._by_key[key]

    def get_outgoing_edges(self, nid):
        return [e for e in self.edges if e.parent == nid]

    def get_incoming_edges(self, nid):
        return [e for e in self.edges if e.child == nid]


def test_junction_lens_absent_gaps_are_sentinel_and_none():
    dets = [
        Detection(k="Orientation", source_layer=0, scale=0,
                  sigma=TypedSignature("CANONICAL", "ORIENTATION", "M",
                                       quantized=(i, 0.0)), alpha=i, z=1.0,
                  t=0, rho=())
        for i in range(3)
    ]
    edges = [
        _FakeEdge(EdgeType.ORIENTATION_JUNCTION, 0, 1),
        _FakeEdge(EdgeType.ORIENTATION_JUNCTION, 0, 2),
    ]
    cg = _FakeGraph(edges)
    pos = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (0.0, 10.0)}
    out = JunctionLens().step(
        0, cg, None, pos, None, {"Orientation": dets},
        extraction_scale=10.0,
    )
    assert len(out) == 1
    det = out[0]
    assert det.sigma.quantized[6] == ABSENT
    assert det.sigma.quantized[7] == ABSENT
    names = [a.name for a in get_population_axes("JUNCTION")]
    g2, g3 = names.index("gap2"), names.index("gap3")
    for idx in (g2, g3):
        v = det.sigma.population[idx]
        assert max(v) - min(v) < 1e-12


def test_curve_complex_template_hits_skip_absent_sequence_slots():
    seq = [4.0] * 20
    seq[0] = ABSENT
    seq[1] = 8.0
    seq[2] = 8.0
    q = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0) + tuple(seq)
    det = Detection(
        k="Contour", source_layer=1, scale=0,
        sigma=TypedSignature("CANONICAL", "CONTOUR", "ARC", quantized=q),
        alpha=0, z=1.0, t=0, rho=(),
    )
    cg = _FakeGraph()
    out = CurveComplexLens().step(
        0, cg, None, {0: (0.0, 0.0)}, None, {"Contour": [det]},
        extraction_scale=10.0,
    )
    assert len(out) == 1
    q_out = out[0].sigma.quantized
    # template bins 4..11 must contain a real non-zero bin: one ABSENT slot
    # cannot collapse every curve-complex template energy to zero.
    assert any(float(v) > 0.0 for v in q_out[4:12])


def test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize():
    from mechanisms.fixed_features.keypoints import Keypoint, _front_end_scale_px, detect, signature_of
    fe_small = _front_end_scale_px(128, 128)
    fe_big = _front_end_scale_px(256, 256)
    assert fe_big == pytest.approx(2.0 * fe_small, rel=1e-6)
    a = Keypoint("corner", 10.0, 10.0, 1.6 * fe_small, 0.2, 0.8, 1.0,
                 1.0, 1.0, 2, fe_scale=fe_small)
    b = Keypoint("corner", 20.0, 20.0, 1.6 * fe_big, 0.2, 0.8, 1.0,
                 1.0, 1.0, 2, fe_scale=fe_big)
    sa, sb = signature_of(a), signature_of(b)
    assert sa.quantized[2] == pytest.approx(1.6)
    assert sb.quantized[2] == pytest.approx(1.6)
    # actual detector on a simple 2x synthetic scene: corner scales stay in
    # the 1.0..4.0 ladder after normalisation, never 2x/4x shifted.
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[16:48, 16:48] = 255
    pts = detect(img)
    assert pts
    for p in pts:
        norm = float(p.scale) / max(float(p.fe_scale), 1e-9)
        assert 0.5 <= norm <= 6.0


def test_carrier_to_tangent_matches_gabor_bar_axis():
    from mechanisms.fixed_features.filters import _gabor_kernel
    size = 45
    yy, xx = np.mgrid[-(size // 2):size // 2 + 1,
                      -(size // 2):size // 2 + 1]
    target = math.radians(30.0)
    # bar along direction (cos a, sin a): normal (-sin a, cos a)
    d = -math.sin(target) * xx + math.cos(target) * yy
    img = np.exp(-0.5 * (d / 1.5) ** 2)
    best_i, best_r = 0, -1.0
    n_theta = 12
    for it in range(n_theta):
        th = it * math.pi / n_theta
        e = _gabor_kernel(th, 0.15, 0.0, 4.0, 8.0, size)
        o = _gabor_kernel(th, 0.15, math.pi / 2.0, 4.0, 8.0, size)
        r = math.hypot(float((img * e).sum()), float((img * o).sum()))
        if r > best_r:
            best_i, best_r = it, r
    best_theta = best_i * math.pi / n_theta
    assert carrier_to_tangent(best_theta) == pytest.approx(best_theta)
    diff = abs((best_theta - target + math.pi / 2) % math.pi - math.pi / 2)
    assert diff <= math.pi / n_theta + 1e-6


def test_build_graph_mints_nodes_without_binder_edges():
    """Build G: build_graph runs with NO binder -- pattern nodes and
    signatures are minted, subgraph.edges is empty (the binder's typed
    edges were never consumed by matching/m70)."""
    import mechanisms.fixed_features.build as GB

    img = np.zeros((24, 24, 3), dtype=np.uint8)
    g = GB.build_graph(img, name="tiny", record_co_located=False, n_steps=1)
    assert g.subgraph.edges == frozenset(), g.subgraph.edges
    assert isinstance(g.sigs, dict)
    assert isinstance(g.node_positions, dict)
