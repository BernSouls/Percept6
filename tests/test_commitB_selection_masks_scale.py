"""Commit B pins (F1/F2/F3/F4/F5/F6/F7/F8/F10/F13/F14/F16/F20/F22/F23).

Behavioural where the seam is callable; source pins only for the
inline selection block in build_place_map (documented per test).
Pre-fix behaviour was verified by stash (see commit message): the
source pins fail on HEAD~1 by construction, the behavioural pins
measure the exact quantities the fixes change (shadow bleed,
clip gradient erasure, extent scaling, emitter gates).
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

import contracts.contracts as C
import channels_placemap.continuity as CT
import channels_placemap.placemap as PM
import fixed_features.frontend as frontend
from channels_placemap.placemap_frame import _place_figure_weight  # noqa: F401  (F13 covered in l7 file)
from channels_placemap.placemap_readouts import (
    _readouts_for, _sample, isophote_curvature, smoothed_grey_grad,
    surface_activity_map)
from channels_placemap.placemap_v2_precompute import _rgb_to_lab, colour_fields


# ---------------------------------------------------------------- F1
def _fake_view(img, n_anchors=10000):
    h, w = img.shape[:2]
    anchors, sigs, u = {}, {}, 0
    for y in range(2, h - 1):
        for x in range(2, w - 1):
            if u >= n_anchors:
                break
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            u += 1
        if u >= n_anchors:
            break
    nodes = []
    for y in range(8, h - 4, 10):
        for x in range(8, w - 4, 10):
            nodes.append(types.SimpleNamespace(
                x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7,
                scale_index=0, chroma=(0.0, 0.0)))
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def test_F1_ranked_selection_prefers_landmarks_and_dead_block_gone():
    src = open("channels_placemap/placemap.py").read()
    #: the dead ranking block (computed every build, consulted by
    #: nothing) is gone; the live per-site ranked search is present.
    assert "dense_ids.sort" not in src
    assert "_cand_activity" in src
    assert "dist <= spacing" in src
    assert "empty site: the ladder below fills it" in src
    #: behavioural: candidates alternate Corner/Blob per pixel, so a
    #: blind nearest-to-site pass seats ~50% corners; the ranked
    #: (family, activity, distance) search seats corners whenever one
    #: is within one lattice spacing of the site.
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), (220, 210, 190), dtype=np.uint8)
    obj = ((xx - 48) ** 2 + (yy - 48) ** 2) <= 30 ** 2
    img[obj] = (60, 120, 180)
    pm = PM.build_place_map("unused", view_id="b1:0", object_id="o/1",
                            view_input=_fake_view(img))
    assert len(pm.places) >= 100                      # PLACE_MIN recheck (F8)
    fams = [p.landmark for p in pm.places]
    corner_frac = sum(f == "corner" for f in fams) / len(fams)
    assert corner_frac > 0.7, corner_frac
    assert all(math.isfinite(float(v)) for r in pm.readouts
               for ch in (r.boundary, r.colour, r.surface, r.structure)
               for v in ch)


# ------------------------------------------------------------- F2/F3/F20
def test_F2F3_masked_smoothing_no_shadow_bleed_clip_keeps_gradients():
    img = np.full((64, 96, 3), 128, dtype=np.uint8)
    img[:, :24] = 0                                   # pure shadow block
    xs = np.arange(96)
    img[:, 56:] = (250 + 5 * np.sin(xs[56:] / 3.0)).astype(np.uint8)[None, :, None]
    grey, sm, gx, gy, mag = smoothed_grey_grad(img, 32.0)
    #: no -9.21 log-floor bleed ramp inside the bright region
    assert float(np.abs(gx[:, 30:44]).mean()) < 0.01
    #: clipped-highlight texture keeps its gradients (the old strict
    #: SNR mask zeroed them)
    assert float(np.abs(gx[:, 60:90]).mean()) > 0.005
    #: shadow interior itself carries no gradient
    assert float(np.abs(gx[:, 4:16]).mean()) < 0.01


def test_F20_surface_activity_masked_background():
    sm = np.full((32, 32), -1.0)
    sm[:, 16:] = -2.0
    valid = np.zeros((32, 32), dtype=bool)
    valid[:, 16:] = True
    act = surface_activity_map(sm, 8.0, valid=valid)
    assert np.all(act[:, :16] == 0.0)                 # outside valid: abstain
    #: deep inside the valid half the masked background equals the
    #: constant level -> no activity; the legacy unmasked path shows
    #: the smoothing-bleed ramp there instead (the F20 defect).
    assert np.allclose(act[:, 24:], 0.0, atol=1e-9)
    legacy = surface_activity_map(sm, 8.0)             # no mask: legacy path
    assert float(legacy[:, 20].mean()) > 0.05


# ------------------------------------------------------------------- F6
def test_F6_single_border_gate_verdict():
    h = w = 40
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), (225, 205, 175), dtype=np.uint8)
    obj = ((xx - 20) ** 2 + (yy - 20) ** 2) <= 8 ** 2
    img[obj] = (70, 130, 190)
    L0, A0, B0 = _rgb_to_lab(img)
    #: caller verdict "non-uniform" -> NO correction even though the
    #: border itself is uniform (one gate per view, F6)
    Lg, Ag, Bg = colour_fields(img, "border_illuminant", uniform_gate=False)
    assert np.allclose(Lg, L0) and np.allclose(Ag, A0) and np.allclose(Bg, B0)
    #: caller verdict "uniform" -> correction applied
    Lc, Ac, Bc = colour_fields(img, "border_illuminant", uniform_gate=True)
    assert not np.allclose(Ac, A0)


# ------------------------------------------------------------------- F8
def test_F8_guards_rgb_push_sample():
    gray2d = (np.arange(100, dtype=np.uint8).reshape(10, 10) * 2)
    L, A, B = _rgb_to_lab(gray2d)                     # no crash, neutral chroma
    assert np.allclose(A, 0.0, atol=1e-3) and np.allclose(B, 0.0, atol=1e-3)  # ~1e-5 matrix residue
    out = []
    CT._push(out, float("inf"), 0, 1, "x", 0.0, 0.1)
    CT._push(out, float("nan"), 0, 1, "x", 0.0, 0.1)
    CT._push(out, 2.0, 0, 1, "x", 0.0, 0.1)
    assert math.isnan(out[0][0]) and math.isnan(out[1][0])
    assert out[2][0] == 1.0                           # finite still clamped
    arr = np.arange(16, dtype=float).reshape(4, 4)
    v = _sample(arr, np.array([-1.0, 1.5, 9.0]), np.array([1.0, 1.5, 1.0]),
                nan_off_frame=True)
    assert math.isnan(v[0]) and math.isnan(v[2]) and math.isfinite(v[1])
    src = open("channels_placemap/placemap.py").read()
    assert "selection accepted only" in src           # PLACE_MIN recheck


# ------------------------------------------------------------------ F14
def _fields():
    h = w = 40
    yy, xx = np.mgrid[0:h, 0:w]
    grey = np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * 6.0 ** 2))
    gy, gx = np.gradient(grey)
    gyy, gyx = np.gradient(gy)
    gxy, gxx = np.gradient(gx)
    A = 30.0 * np.tanh((xx - w / 2) / 3.0)
    B = 10.0 * np.tanh((yy - h / 2) / 3.0)
    gya, gxa = np.gradient(A)
    gyb, gxb = np.gradient(B)
    return grey, gx, gy, (gxa, gya, gxb, gyb), (gxx, 0.5 * (gxy + gyx), gyy), A, B


def _readout_extent(extent):
    grey, gx, gy, chroma, hess, A, B = _fields()
    place = C.Place('p', 'v', 'o', 'sample', (20.0, 20.0), (20.0, 20.0),
                    float(extent), 0.0, 0.0, 0.0, 0.0, 3, 8)
    return _readouts_for(
        place=place, grey=grey, grad_mag=np.hypot(gx, gy),
        L=grey * 100.0, A=A, B=B, act_map=np.zeros_like(grey),
        g=types.SimpleNamespace(sigs={}), gids=[], nodes=[],
        graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=10.0, gx=gx, gy=gy, chroma_grad=chroma, hess=hess)


def test_F14_per_place_scale_not_view_extent():
    r40 = _readout_extent(40.0)
    r400 = _readout_extent(400.0)
    #: sector magnitudes, surface[30], structure[28] must NOT scale
    #: with the view extent (pre-fix they differed 10x here)
    assert np.allclose(r40.boundary[:24], r400.boundary[:24])
    assert r40.surface[30] == pytest.approx(r400.surface[30])
    assert r40.structure[28] == pytest.approx(r400.structure[28])
    assert float(np.max(np.abs(r40.boundary[:24]))) > 0.0   # non-degenerate


# ------------------------------------------------------------------ F16
def test_F16_curvature_soft_saturation_and_floor():
    pos = isophote_curvature(1.0, 0.0, -1.0, 0.0, -1.0, 0.9, 32.0)
    neg = isophote_curvature(1.0, 0.0, 1.0, 0.0, 1.0, 0.9, 32.0)
    assert pos == pytest.approx(5.0, abs=1e-3) and neg == pytest.approx(-pos)  # saturates signed
    small = isophote_curvature(1.0, 0.0, -0.01, 0.0, -0.01, 0.9, 32.0)
    assert 0.0 < small < pos                                # ordering kept
    med = isophote_curvature(1.0, 0.0, -0.1, 0.0, -0.1, 0.9, 32.0)
    assert small < med < pos
    assert isophote_curvature(1e-9, 0.0, 1.0, 0.0, 1.0, 0.9, 32.0) == 0.0
    #: deprecated extent= alias still works (existing call sites)
    assert isophote_curvature(1.0, 0.0, -0.01, 0.0, -0.01, 0.9,
                              extent=32.0) == pytest.approx(small)


# ------------------------------------------------------------------- F4
def test_F4_emit_colour_valid_col_guard_and_abstain():
    #: wiring pin: build_channel_geometries passes the precompute
    #: valid_col mask + computes a real abstention (pre-fix both were
    #: stubbed: valid_col never passed, abst all-False).
    src = open("channels_placemap/continuity.py").read()
    assert 'valid_col=_pc.get("valid_col")' in src
    assert "abst[_ai] = True" in src
    n = 2
    anchors = np.array([[10.0, 10.0], [20.0, 10.0]])
    labs = np.array([[50.0, 5.0, 5.0], [50.0, 5.0, 5.0]])
    L = np.full((32, 32), 50.0)
    A = np.full((32, 32), 5.0)
    B = np.full((32, 32), 5.0)
    z = np.zeros((2, C.READOUT_DIMS["COLOUR"]))
    out_ok, out_bad, out_abst = [], [], []
    CT._emit_colour(out_ok, 0, 1, 0.5, 0.0, 0.1, anchors, labs, L, A, B, z,
                    10.0, "per_dim", abstain=np.zeros(2, bool),
                    valid_col=np.ones((32, 32), dtype=bool))
    CT._emit_colour(out_bad, 0, 1, 0.5, 0.0, 0.1, anchors, labs, L, A, B, z,
                    10.0, "per_dim", abstain=np.zeros(2, bool),
                    valid_col=np.zeros((32, 32), dtype=bool))
    CT._emit_colour(out_abst, 0, 1, 0.5, 0.0, 0.1, anchors, labs, L, A, B, z,
                    10.0, "per_dim", abstain=np.array([True, False]),
                    valid_col=None)
    assert [r[3] for r in out_ok] == ["colour_smooth"]
    assert out_bad == [] and out_abst == []           # unobserved chord abstains


# ------------------------------------------------------- F5/F7/F13/F22
def _z(ch):
    return np.zeros((2, C.READOUT_DIMS[ch]))


def test_F7_parallel_both_endpoints_and_cocircular_chord_required():
    z = _z("BOUNDARY")
    coh = np.ones(2)
    kw = dict(term=np.zeros(2), t_junc=np.zeros(2), border_own=np.zeros(2),
              vertex_junc=np.zeros(2))
    out = []
    #: chord = 0 (east); tangents both perpendicular -> parallel_edge
    CT._emit_boundary(out, 0, 1, 0.5, 0.0, 0.1, 0.0,
                      np.array([math.pi / 2, math.pi / 2]), coh,
                      np.zeros(2), np.zeros(2), np.zeros(2), z, "per_dim", **kw)
    assert "parallel_edge" in [r[3] for r in out]
    out = []
    #: only endpoint i perpendicular -> NO parallel_edge (F7)
    CT._emit_boundary(out, 0, 1, 0.5, 0.0, 0.1, 0.0,
                      np.array([math.pi / 2, 0.0]), coh,
                      np.zeros(2), np.zeros(2), np.zeros(2), z, "per_dim", **kw)
    kinds = [r[3] for r in out]
    assert "parallel_edge" not in kinds
    out = []
    #: tangents agree with each other (mutual=1) but not the chord ->
    #: NO cocircular (F7 chord condition required)
    CT._emit_boundary(out, 0, 1, 0.5, 0.0, 0.1, 0.0,
                      np.array([0.9, 0.9]), coh,
                      np.zeros(2), np.zeros(2), np.zeros(2), z, "per_dim", **kw)
    assert "contour_cocircular" not in [r[3] for r in out]


def test_F22_amodal_requires_tangent_chord_alignment():
    z = _z("BOUNDARY")
    coh = np.ones(2)
    kw = dict(term=np.zeros(2), t_junc=np.ones(2),
              border_own=np.array([0.5, -0.5]), vertex_junc=np.zeros(2))
    out = []
    CT._emit_boundary(out, 0, 1, 0.5, 0.0, 0.1, 0.0,
                      np.array([math.pi / 2, math.pi / 2]), coh,
                      np.zeros(2), np.zeros(2), np.zeros(2), z, "per_dim", **kw)
    assert "amodal_link" not in [r[3] for r in out]
    out = []
    CT._emit_boundary(out, 0, 1, 0.5, 0.0, 0.1, 0.0,
                      np.array([0.0, 0.0]), coh,
                      np.zeros(2), np.zeros(2), np.zeros(2), z, "per_dim", **kw)
    assert "amodal_link" in [r[3] for r in out]


def test_F13_fold_step_normal_agree_only_when_coherent():
    z = _z("SURFACE")
    rough = np.zeros(2)
    act = np.array([0.0, 1.0])                        # activity step
    out = []
    CT._emit_surface(out, 0, 1, 0.5, 0.0, 0.1, z, rough, act,
                     np.zeros(2), np.zeros(2), 1.0, 0.05, "per_dim")
    assert out and out[0][3] == "fold_step"
    assert "normal_agree" not in dict(out[0][6])      # no fabricated agree=1
    out = []
    CT._emit_surface(out, 0, 1, 0.5, 0.0, 0.1, z, rough, act,
                     np.array([0.0, math.pi / 2]), np.ones(2), 1.0, 0.05,
                     "per_dim")
    assert out and out[0][3] == "surface_fold"
    assert "normal_agree" in dict(out[0][6])


def test_F5_mirror_candidates_radius_filter_before_truncation():
    src = open("channels_placemap/continuity.py").read()
    assert "abs(float(rs[_j]) - float(rs[_i])) <= 0.05" in src


# ------------------------------------------------------------- F10/F23
def _place(pid, x, y):
    return C.Place(pid, "v", "o", "sample", (x, y), (50.0, 50.0),
                   100.0, 0.0, 0.0, 0.0, 0.0, 3, 8)


def _reads(pid, vj=0.0):
    b = [0.0] * 58
    b[29] = float(vj)                                 # vertex_junction flag
    return C.PlaceReadouts(place_id=pid, boundary=tuple(b),
                           colour=tuple([1.0] * 61), surface=tuple([0.0] * 33),
                           structure=tuple([0.0] * 29))


def test_F10F23_form_cues_from_readout_slot_with_dedup():
    places = [_place("p1", 20.0, 20.0), _place("p2", 22.0, 20.0),
              _place("p3", 80.0, 80.0), _place("p4", 85.0, 20.0)]
    reads = [_reads("p1", 1.0), _reads("p2", 1.0), _reads("p3", 1.0)]
    pm = types.SimpleNamespace(places=places, readouts=reads,
                               support_radius=10.0)
    cues = CT.extract_form_cues(pm, {})[0]
    bnd = cues["BOUNDARY"]
    #: p1+p2 share one support cell -> 2 distinct junctions / 4 places
    assert bnd["vertex_junction_density"] == pytest.approx(0.5)
    #: p4 has no readout -> measured colour-valid fraction 3/4, not 1.0
    assert cues["COLOUR"]["colour_valid_frac"] == pytest.approx(0.75)
    #: no readouts at all -> abstain None, never a fabricated 0.0
    pm0 = types.SimpleNamespace(places=places, readouts=[],
                                support_radius=10.0)
    cues0 = CT.extract_form_cues(pm0, {})[0]
    assert cues0["BOUNDARY"]["vertex_junction_density"] is None
    assert cues0["COLOUR"]["colour_valid_frac"] is None
