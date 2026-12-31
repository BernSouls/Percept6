"""Commit D pins (F15 continuous directed frame, F17 tracked frame
prior + provenance + dense-sample exclusion, F24 border-gate
hysteresis + grey-backdrop doc, drift cap).

Behavioural where callable.  Pre-fix discrimination (stash-verified
at commit time): the F15 continuity band, hysteresis stickiness,
drift-cap staling, frame-prior blend and objectness-graph origin
all fail on d873e1d-era code.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

import fixed_features.frontend as frontend
import channels_placemap.placemap as PM
from channels_placemap.placemap_frame import figure_weight_map
from channels_placemap.placemap_readouts import _directed_frame
from motion_ego_rigidity.tracking_view import tracked_view_input


# ------------------------------------------------------------------ F15
def test_F15_directed_frame_continuous_in_coherence():
    #: no hard jump across the old 0.30 coherence gate: outputs at
    #: coh 0.29 vs 0.31 (same geometry) are close (pre-fix: 0.0 vs
    #: ~0.93 rad -- a full polarity flip from noise).
    a = _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.10,
                        polarity=1.0, coherence=0.29)
    b = _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.10,
                        polarity=1.0, coherence=0.31)
    d = abs(a - b) % (2 * math.pi)
    d = min(d, 2 * math.pi - d)
    assert d < 0.15, (a, b)
    #: legacy endpoints preserved
    assert _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.05,
                           polarity=1.0, coherence=0.8) == pytest.approx(1.0)
    assert _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.05,
                           polarity=1.0, coherence=0.1) == pytest.approx(0.0)
    assert _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.4,
                           polarity=1.0, coherence=0.9) == pytest.approx(0.0)


def test_F15_antipodal_midpoint_perpendicular_slerp():
    #: [Remediation R1] polarity exactly opposite radial at
    #: w_pol=0.5: the vector-sum blend vanished there and the old
    #: <0.05 deadband abstained to radial -- but sweeping w_pol
    #: across 0.52->0.53 still snapped 180deg.  The blend is now a
    #: shortest-arc slerp: the antipodal midpoint frames
    #: PERPENDICULAR (the continuous path), pinned by the full
    #: sweep test in test_remediationR1_readouts.py.  Deliberate
    #: pin update (was: radial abstention at the single point).
    got = _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.15,
                          polarity=math.pi, coherence=1.0)
    d = abs(got - 1.5 * math.pi) % (2 * math.pi)
    assert min(d, 2 * math.pi - d) < 1e-9, got


# ------------------------------------------------------------------ F24
def test_F24_border_gate_hysteresis_band():
    img = np.full((40, 40, 3), 200, dtype=np.uint8)
    #: [Remediation R3/F6] outliers must be VALID pixels (white 255 is
    #: clipped -> excluded from the gate sample post-F6, which would
    #: push the inlier fraction to 1.0 and out of the hysteresis band)
    img[0, :] = 60                        # ~8% of border pixels far outliers
    img[0, :24] = 60
    img[0, 24:] = 200
    # border (bw=2): 304 px, 24 outliers -> inlier ~0.92 (inside band)
    _, v_none = figure_weight_map(img)
    _, v_prev_false = figure_weight_map(img, prev_uniform=False)
    _, v_prev_true = figure_weight_map(img, prev_uniform=True)
    assert v_none is True                 # inlier >= 0.90 fresh verdict
    assert v_prev_false is False          # hysteresis keeps previous
    assert v_prev_true is True


# --------------------------------------------------------------- drift cap
def _graph():
    anch = {0: (10.0, 10.0), 1: (20.0, 10.0), 2: (60.0, 60.0)}
    return types.SimpleNamespace(
        subgraph=types.SimpleNamespace(
            nodes=frozenset({0, 1, 2}), anchor_of_node=dict(anch)),
        node_positions=dict(anch),
        t_junction_positions=[], vertex_junction_positions=[])


def test_drift_cap_stales_teleporting_tracks():
    img = np.zeros((128, 128, 3), np.uint8)
    v = tracked_view_input(_graph(), img, {0: (11.0, 11.0)},
                           support_radius=16.0)
    assert v.graph.subgraph.anchor_of_node[0] == (11.0, 11.0)   # small move ok
    v2 = tracked_view_input(_graph(), img, {0: (120.0, 10.0)},
                            support_radius=16.0)
    #: 110px jump > 2*16 cap -> stale, anchor removed (no teleport)
    assert 0 not in v2.graph.subgraph.anchor_of_node


# ------------------------------------------------------------- F17 builds
def _fake_view(img, n_dense=True):
    h, w = img.shape[:2]
    anchors, sigs, u = {}, {}, 0
    for y in range(2, h - 1):
        for x in range(2, w - 1):
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            u += 1
    nodes = []
    if n_dense:
        for y in range(8, h - 4, 10):
            for x in range(8, w - 4, 10):
                nodes.append(types.SimpleNamespace(
                    x=float(x), y=float(y), activity=0.5, theta=0.2,
                    coh=0.7, scale_index=0, chroma=(0.0, 0.0)))
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def _synthetic_img(cluttered=False):
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), (220, 210, 190), dtype=np.uint8)
    obj = ((xx - 48) ** 2 + (yy - 48) ** 2) <= 30 ** 2
    img[obj] = (60, 120, 180)
    if cluttered:
        #: [Remediation R3/F6] clutter colours must be VALID pixels:
        #: pure black/white are shadow/clip-invalid and are excluded
        #: from the border gate sample post-F6 (the measurable border
        #: then reads uniform and the cluttered path is not taken).
        img[0, :] = (180, 40, 40)
        img[-1, :] = (40, 80, 200)
        img[:, 0] = (180, 40, 40)
        img[:, -1] = (40, 80, 200)
    return img


def test_F17_frame_prior_blends_and_provenance_reported():
    img = _synthetic_img()
    pm1 = PM.build_place_map("unused", view_id="d1:0", object_id="o/1",
                             view_input=_fake_view(img))
    assert pm1.frame_origin in ("pixel", "weighted", "graph",
                                "objectness", "objectness-graph")
    assert -0.0 <= pm1.frame_anisotropy <= 1.0
    assert isinstance(pm1.border_uniform, bool)
    prior_xy = np.asarray([p.anchor for p in pm1.places], dtype=float)
    prior_phi = np.asarray([p.frame_angle for p in pm1.places]) + 0.5
    pm2 = PM.build_place_map(
        "unused", view_id="d1:0", object_id="o/1",
        view_input=_fake_view(img),
        frame_prior=(prior_xy, prior_phi))

    def _angdiff(a, b):
        d = (np.asarray(a) - np.asarray(b)) % (2 * np.pi)
        return np.minimum(d, 2 * np.pi - d)

    f1 = np.asarray([p.frame_angle for p in pm1.places])
    f2 = np.asarray([p.frame_angle for p in pm2.places])
    assert len(f1) == len(f2) > 0
    #: frames move TOWARD the (rotated) prior vs the no-prior build
    assert float(np.mean(_angdiff(f2, prior_phi))) < \
        float(np.mean(_angdiff(f1, prior_phi)))


def test_F17_objectness_excludes_dense_samples_on_cluttered_border():
    img = _synthetic_img(cluttered=True)
    pm = PM.build_place_map("unused", view_id="d2:0", object_id="o/1",
                            view_input=_fake_view(img),
                            frame_source="objectness")
    #: dense grid samples excluded from the cluttered-border fallback
    assert pm.frame_origin == "objectness-graph"
    assert pm.border_uniform is False
