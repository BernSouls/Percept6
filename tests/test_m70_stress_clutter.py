"""Adversarial clutter / numerical stress tests for the Pack 1 modules.

No repository writes.  Repo-backed differential tests skip cleanly when
``matching`` is not importable (run from the repo root to enable).
"""
from dataclasses import dataclass, replace
from math import hypot
from types import SimpleNamespace as NS
import json
import pathlib
import sys
import time

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import bundle3d as b                          # noqa: E402
from matching.m70 import query_weighting as qw                  # noqa: E402
from matching.m70 import salience as s                          # noqa: E402
from matching.m70.bounded_knobs import decide_knob, SecondaryEvidence  # noqa: E402
from matching.m70.query_weighting import query_weights          # noqa: E402
from work.tools import m70_diagnostics as d                     # noqa: E402

try:
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS, CHANNELS
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.contracts'):
        raise
    from matching.m70.bundle3d import PlaceReadouts, READOUT_DIMS, CHANNELS

    @dataclass(frozen=True)
    class Place:
        place_id: str
        view_id: str
        object_id: str
        landmark: str
        anchor: tuple
        centroid: tuple
        extent: float
        frame_angle: float
        r_norm: float
        theta: float
        curvature_norm: float
        n_rings: int
        n_sectors: int
        z: float = 0.
        sigma_z: float = 0.

    @dataclass(frozen=True)
    class PlaceMap:
        view_id: str
        object_id: str
        centroid: tuple
        extent: float
        support_radius: float
        places: tuple
        readouts: tuple

METRICS = {}


def card(pid):
    return PlaceReadouts(pid, *(tuple([.1] * READOUT_DIMS[ch]) for ch in CHANNELS))


def make_pm(points, center=(64., 64.), view='000-000', extent=100.):
    ps = tuple(Place(f'p{i:03}', view, 'obj', 'corner', tuple(map(float, pt)),
                     center, extent, 0., .1, 0., .1, 3, 8) for i, pt in enumerate(points))
    return PlaceMap(view, 'obj', center, extent, extent * .25, ps,
                    tuple(card(p.place_id) for p in ps))


def metric(name, value):
    METRICS[name] = value


# ---------------------------------------------------------------- salience
def _clutter_cues(shape=(160, 160), target=(102, 62, 30), clutter_frac=.65):
    h, w = shape
    y, x = np.indices(shape, dtype=float)
    rng = np.random.default_rng(7)
    contrast = np.zeros(shape)
    contour = np.zeros(shape)
    # Bright distracting border strips on top and right (clutter).
    contrast[:16, :] = .55
    contour[:16, :] = .45
    contrast[:, :int(w * clutter_frac)] = np.maximum(
        contrast[:, :int(w * clutter_frac)],
        .35 + .25 * ((np.indices((h, int(w * clutter_frac))).sum(0) % 2)))
    contour[:, :int(w * clutter_frac)] = np.maximum(
        contour[:, :int(w * clutter_frac)],
        .3 + .15 * rng.random((h, int(w * clutter_frac))))
    cx, cy, side = target
    x0, x1 = cx - side // 2, cx + side // 2
    y0, y1 = cy - side // 2, cy + side // 2
    contrast[y0:y1, x0:x1] = .95
    contour[y0:y1, x0:x1] = 1.0
    return dict(contrast=contrast, contour=contour)


def test_heavy_clutter_centroid():
    cues = _clutter_cues()
    smap = s.build_salience_map(cue_layers=cues)
    circles = s.propose_circles(smap)
    # Mixed map: 12 true target anchors + 60 clutter anchors across the frame.
    rng = np.random.default_rng(3)
    true_pts = [(102 + rng.uniform(-10, 10), 62 + rng.uniform(-10, 10)) for _ in range(12)]
    clutter_pts = [(rng.uniform(0, 105), rng.uniform(20, 159)) for _ in range(60)]
    pts = true_pts + clutter_pts
    pm = make_pm(pts, center=tuple(np.mean(pts, axis=0)))
    c = circles[0]
    g = s.circle_geometry(pm, c, smap)
    assert g.observable
    true_c = np.array([102., 62.])
    geo_err = float(np.linalg.norm(np.subtract(g.centroid, true_c)))
    global_err = float(np.linalg.norm(np.subtract(pm.centroid, true_c)))
    metric('clutter_circle_centroid_err_px', round(geo_err, 3))
    metric('clutter_global_centroid_err_px', round(global_err, 3))
    metric('clutter_n_members', len(g.member_place_ids))
    assert geo_err < global_err


def test_speckle_does_not_steal_slots():
    contrast = np.zeros((120, 160))
    contour = np.zeros((120, 160))
    contrast[45:75, 65:95] = .8
    contour[45:75, 65:95] = .8
    rng = np.random.default_rng(11)
    n1 = n2 = 0
    for _ in range(18):
        y = int(rng.integers(2, 114))
        x = int(rng.integers(2, 154))
        if 40 <= y <= 80 and 60 <= x <= 100:
            continue
        if y % 3 == 0 and y < 118:
            # 2x2 peak speckle
            contrast[y:y + 2, x:x + 2] = 1.0
            contour[y:y + 2, x:x + 2] = 1.0
            n2 += 1
        else:
            contrast[y, x] = 1.0
            contour[y, x] = 1.0
            n1 += 1
    smap = s.build_salience_map(cue_layers=dict(contrast=contrast, contour=contour))
    cs = s.propose_circles(smap)
    first = cs[0]
    err = hypot(first.center[0] - 80., first.center[1] - 60.)
    metric('speckle_first_circle_err_px', round(err, 3))
    metric('speckle_types', dict(px1=n1, px2=n2))
    assert err < 3., 'speckle stole the first attention circle'
    assert all(hypot(c.center[0] - 80., c.center[1] - 60.) < 25. for c in cs)


def test_illumination_gradient_and_occlusion():
    h, w = 96, 160
    y, x = np.indices((h, w), dtype=float)
    ramp = .08 + .42 * (x / (w - 1))
    img = np.broadcast_to(ramp, (h, w)).copy()
    # Textured target block, right 40% occluded by the ramp background.
    img[32:64, 52:84] = .92
    img[34:38, 54:80] = .55
    img[44:46, 54:80] = .55
    img[32:64, 74:84] = ramp[32:64, 74:84]
    smap = s.build_salience_map(img)
    before = smap.values.copy()
    c = s.propose_circles(smap)[0]
    pts = [(52 + i * 4, 34 + (i % 5) * 5) for i in range(12)]
    pm = make_pm(pts, center=(62., 46.))
    g = s.circle_geometry(pm, c, smap)
    assert g.observable
    err = float(np.linalg.norm(np.subtract(g.centroid, (62., 46.))))
    metric('occlusion_centroid_err_px', round(err, 3))
    assert np.array_equal(smap.values, before)
    assert g.extent is not None and g.support_radius > 0
    assert c.center[0] > 40 and c.radius < 60


def test_ior_distractor_loop_and_firewall():
    a = np.zeros((80, 160))
    for x in (25, 105):
        a[30:50, x:x + 20] = .9
    smap = s.build_salience_map(cue_layers=dict(contrast=a, contour=a))
    cs = s.propose_circles(smap)
    assert len(cs) == 2
    first = cs[0]
    pm = make_pm([(28, 36), (34, 42), (112, 38), (118, 44)], center=(30., 40.))
    before = tuple(json.dumps(r.to_dict(), sort_keys=True) for r in pm.readouts)
    scores = dict.fromkeys(CHANNELS, 1.0)
    scores_before = dict(scores)
    state = s.IORState().damp(smap, first, factor=.25)
    damped = state.apply(smap)
    nxt = s.propose_circles(damped)[0]
    assert nxt.center[0] > 90
    rec = state.recover().apply(smap)
    assert .25 < rec.values[40, 30] < 1
    assert np.array_equal(state.recover(1).apply(smap).values, smap.values)
    assert s.IORState().damp(smap, first).apply(smap).values[40, 30] == pytest.approx(smap.values[40, 30] * .25)
    assert before == tuple(json.dumps(r.to_dict(), sort_keys=True) for r in pm.readouts)
    assert scores == scores_before
    metric('ior_attention_shift_x', [round(first.center[0], 2), round(nxt.center[0], 2)])


def test_extreme_aspect_ratio():
    contrast = np.zeros((100, 200))
    contour = np.zeros((100, 200))
    x0, x1, y0, y1 = 30, 150, 46, 66  # 120 x 20 = 6:1
    contrast[y0:y1, x0:x1] = .95
    contour[y0:y1, x0:x1] = .95
    smap = s.build_salience_map(cue_layers=dict(contrast=contrast, contour=contour))
    c = s.propose_circles(smap)[0]
    true_half_major = (x1 - x0) / 2
    ratio = c.radius / true_half_major
    furthest = hypot((x1 - x0) / 2, (y1 - y0) / 2)
    bbox_area = (x1 - x0) * (y1 - y0)
    area_ratio = float(np.pi * c.radius ** 2 / bbox_area)
    cap = .5 * hypot(100, 200) / 2
    metric('aspect_radius_over_half_major', round(ratio, 4))
    metric('aspect_circle_area_over_bbox', round(area_ratio, 3))
    metric('aspect_covers_corners', bool(c.radius >= furthest))
    metric('aspect_final_radius_cap', round(c.radius, 4))
    assert c.radius <= cap + 1e-9
    assert c.radius == pytest.approx(cap)
    assert c.radius < furthest  # final cap strictly limits blob inflation
    assert area_ratio < 10.  # bounded inflation


def test_robustness_determinism_and_speed():
    zero = s.build_salience_map(np.zeros((32, 32)))
    fb = s.propose_circles(zero)[0]
    assert fb.fallback and len(s.propose_circles(zero)) == 1
    with pytest.raises(ValueError):
        s.build_salience_map(np.full((8, 8), np.nan))
    tiny = s.build_salience_map(np.zeros((4, 4)))
    assert len(s.propose_circles(tiny)) == 1
    rng = np.random.default_rng(5)
    big = s.build_salience_map(cue_layers=dict(
        contrast=rng.random((512, 512)) * .3,
        contour=rng.random((512, 512)) * .3))
    t0 = time.perf_counter()
    runs = [s.propose_circles(big) for _ in range(2)]
    dt = time.perf_counter() - t0
    metric('salience_512x512_two_runs_s', round(dt, 4))
    assert runs[0] == runs[1]
    small = np.zeros((60, 90))
    small[20:35, 30:50] = .95
    sm = s.build_salience_map(cue_layers=dict(contrast=small, contour=small))
    assert s.propose_circles(sm) == s.propose_circles(sm)
    assert dt < 3.0


def test_common_fate_socket_cases():
    assert s.CommonFateSocket.from_scene().reason == 'static_no_motion'
    ap = NS(field=NS(samples=(
        NS(place_id='a', state='aperture_1d', confidence=.1, coherence=.9),
        NS(place_id='b', state='unmeasurable', confidence=0, coherence=0))),
        geometry=NS(edges=()))
    sock = s.CommonFateSocket.from_scene(ap)
    assert not sock.flow_observable and sock.reason == 'unobservable_flow'
    assert dict(sock.coherence_by_id) == {}
    static = NS(field=NS(samples=(
        NS(place_id='a', state='measured', confidence=.9, coherence=.6),
        NS(place_id='b', state='measured', confidence=.8, coherence=.5))),
        geometry=NS(edges=()))
    sock = s.CommonFateSocket.from_scene(static)
    assert sock.flow_observable and sock.reason == 'ok'
    assert sock.hinge_place_ids == () and set(sock.coherence_by_id) == {'a', 'b'}
    opp = NS(field=NS(samples=(
        NS(place_id='a', state='measured', confidence=.9, coherence=.6),
        NS(place_id='b', state='measured', confidence=.9, coherence=.6))),
        geometry=NS(edges=(NS(kind='motion_opposition', a='b', b='a'),
                           NS(kind='common_fate', a='a', b='b'))))
    sock = s.CommonFateSocket.from_scene(opp)
    assert sock.hinge_place_ids == ('a', 'b')


# ------------------------------------------------------------ diagnostics
def test_diagnostics_pre_gate_differential(monkeypatch):
    params = pytest.importorskip('parameters')
    retrieval = pytest.importorskip('matching.m70.retrieval')
    monkeypatch.setattr(params, 'MATCH_M70_ENABLED', True, raising=False)
    rng = np.random.default_rng(17)
    for case in range(50):
        n = int(rng.integers(1, 90))
        dim = int(rng.integers(2, 9))
        c = rng.normal(size=(n, dim)) * rng.uniform(.1, 10.)
        if case % 5 == 0:
            c[:, 0] = 3.7  # near-constant dim, sd ~ 0
        if case % 7 == 0 and n > 2:
            c[1] = c[0]  # exact tie
        q = rng.normal(size=dim) * rng.uniform(.1, 10.)
        if case % 6 == 0:
            q = c[0] * 2.0  # collinear / hub-like
        top, _ = retrieval.pre_gate(q, c, top_m=n)
        mine = d._cosine_z_order(q, c)
        assert np.array_equal(mine, top), f'case {case} order mismatch'


def test_diagnostics_affine_differential(monkeypatch):
    params = pytest.importorskip('parameters')
    corr = pytest.importorskip('matching.m70.correspondence')
    monkeypatch.setattr(params, 'MATCH_M70_ENABLED', True, raising=False)
    rng = np.random.default_rng(23)
    pts = rng.normal(size=(8, 2)) * 20. + 60.
    A = np.array([[1.12, .31], [.07, .88]])
    t = np.array([5.5, -3.25])
    ca = np.array([60., 60.])
    pts_b = corr._warp(pts, A, t, ca)
    rot, sx, sy = corr._decompose(A)
    pm_a = make_pm(pts, center=tuple(ca))
    pm_b = make_pm(pts_b, center=tuple(ca))
    pairs = tuple(zip(pm_a.place_ids, pm_b.place_ids))
    align = NS(rotation=rot, scale_x=sx, scale_y=sy, translation=tuple(t), pairs=pairs)
    exact = d.post_affine_residual_report(pm_a, pm_b, align, a_matrix=A)
    assert exact['px']['max'] < 1e-9
    legacy = d.post_affine_residual_report(pm_a, pm_b, align)
    assert legacy['reconstructed_without_shear'] and not exact['reconstructed_without_shear']
    assert legacy['reason'] == 'ok' and legacy['px']['max'] > 0.05
    metric('shear_missing_residual_max_px', round(legacy['px']['max'], 4))
    metric('shear_raw_affine_residual_max_px', round(exact['px']['max'], 9))


# ------------------------------------------------------- query weighting
def _cohort(n):
    return {str(i): {ch: float(v) for ch, v in zip(CHANNELS, (i, i * i, -i, i % 2))}
            for i in range(n)}


REL = dict.fromkeys(CHANNELS, 1.0)


def test_query_view_imbalance_and_extremes(monkeypatch):
    base = query_weights(_cohort(10), REL)
    row0 = dict(_cohort(10)['0'])
    big = {k: v for k, v in _cohort(10).items() if k != '0'}
    big.update({('0', f'view{i}'): row0 for i in range(50)})
    assert query_weights(big, REL) == base and not base.abstained
    scaled = {o: {ch: 1e6 * v for ch, v in row.items()} for o, row in _cohort(12).items()}
    w = query_weights(scaled, REL)
    assert w.reason == 'ok' and all(.25 <= x <= 2.5 for x in w.weights.values())
    assert query_weights(_cohort(9), REL).reason == 'insufficient_cohort'
    assert not query_weights(_cohort(10), REL).abstained
    tiny = {str(i): {ch: float((i % 2) * 1e-13) for ch in CHANNELS}
            for i in range(12)}
    assert query_weights(tiny, REL).reason == 'zero_spread'
    rel_one = {ch: (1. if ch == CHANNELS[0] else 0.) for ch in CHANNELS}
    one = query_weights(_cohort(12), rel_one)
    assert one.reason == 'ok' and one.weights['BOUNDARY'] <= 2.5
    try:
        params = pytest.importorskip('parameters')
        vs = pytest.importorskip('matching.m70.variable_similarity')
        monkeypatch.setattr(params, 'MATCH_M70_ENABLED', True, raising=False)
    except pytest.skip.Exception:
        return
    rel = vs.reliability_from_auc({'BOUNDARY': .91, 'COLOUR': .68, 'SURFACE': .5, 'STRUCTURE': .82})
    assert set(rel) == set(CHANNELS)
    r = query_weights(_cohort(12), rel)
    assert r.reason == 'ok' and abs(np.mean(list(r.weights.values())) - 1) < 1e-9


def test_query_weight_fuzz_1000():
    rng = np.random.default_rng(29)
    checked = 0
    for _ in range(1000):
        n = int(rng.integers(10, 34))
        alpha = float(rng.uniform(0, 1))
        llrs = {}
        for i in range(n):
            llrs[f'o{i}'] = {ch: float(rng.normal(0, 10 ** rng.uniform(-2, 4)))
                             for ch in CHANNELS}
        rel = {ch: float(10 ** rng.uniform(-4, 2) if rng.random() < .8 else 0.)
               for ch in CHANNELS}
        r = query_weights(llrs, rel, alpha=alpha)
        if r.abstained:
            continue
        checked += 1
        w = np.array(list(r.weights.values()))
        assert .25 - 1e-12 <= w.min() <= w.max() <= 2.5 + 1e-12
        assert abs(w.mean() - 1.0) < 1e-9
    assert checked > 900
    metric('query_fuzz_nonabstained', checked)


# ---------------------------------------------------------------- bundle3d
def _cam(e, a):
    e, a = np.deg2rad((e, a))
    return np.array([[np.cos(a), 0., np.sin(a)],
                     [np.sin(e) * np.sin(a), np.cos(e), -np.sin(e) * np.cos(a)],
                     [-np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]])


def test_centroid_shift_miss_rate():
    rng = np.random.default_rng(31)
    shifts = (5., 10., 15.)
    misses = {}
    for va, vb in (('000-000', '045-000'), ('000-000', '066-000')):
        R = _cam(*map(float, vb.split('-'))) @ _cam(*map(float, va.split('-'))).T
        ca = (80., 80.)
        true_center_b = (80., 80.)
        cloud = [np.array([rng.uniform(-35, 35), rng.uniform(-35, 35), rng.uniform(-20, 20)])
                 for _ in range(80)]
        for shift in shifts:
            shifted_centroid_b = (80. + shift, 80. + shift * .3)
            for frac in (None, .15):
                hit = 0
                total = 0
                for p in cloud:
                    a_anchor = (ca[0] + p[0], ca[1] + p[1])
                    # Self-occlusion shifts map_b.centroid, anchors stay put.
                    pb = (R @ p)[:2] + true_center_b
                    band = b.epipolar_search_band(
                        a_anchor, ca, shifted_centroid_b, va, vb,
                        z_range=(-50., 50.), extent=100.,
                        band_half_width_px=4., width_extent_frac=frac)
                    hit += b.in_band(pb, band)
                    total += 1
                key = f'{va.split("-")[0]}-{vb.split("-")[0]} shift{int(shift)} frac={frac}'
                metric('centroid_shift_miss_' + key, round(1 - hit / total, 4))
                misses[(va, vb, shift, frac)] = 1 - hit / total
    fixed = [v for key, v in misses.items() if key[3] is None and key[2] >= 10]
    scaled = [v for key, v in misses.items() if key[3] == .15 and key[2] >= 10]
    assert max(fixed) > .2
    assert max(scaled) < max(fixed)


def test_outlier_depth_sensitivity_and_guard():
    def depth(z, sigma):
        return NS(place_id='p', z=z, sigma_z=sigma, observable=True, reason='ok',
                  rigidity_err=0.)

    obs = [depth(5., 1.), depth(5.1, 1.), depth(4.9, 1.), depth(1000., .01)]
    raw = b.fuse_depths(obs)
    metric('outlier_raw_fused_z', round(raw.z, 4))
    metric('outlier_raw_sigma_z', round(raw.sigma_z, 6))
    assert raw.z > 100.
    # Opt-in guard, exact IVW kept when consistent.
    guarded = b.fuse_depths(obs, consistency_k=4.0)
    assert guarded.observable and abs(guarded.z - 5.) < .1 and guarded.n_valid == 3
    clean = b.fuse_depths(obs[:3], consistency_k=4.0)
    exact = b.fuse_depths(obs[:3])
    assert clean == exact
    rigid = [depth(5., 1.), depth(5.1, 1.),
             NS(place_id='p', z=5., sigma_z=1., observable=True,
                reason='ok', rigidity_err=9.), depth(5.05, 1.)]
    g2 = b.fuse_depths(rigid, max_rigidity_err=3.0)
    assert g2.n_valid == 3 and any(r[1] == 'high_rigidity_residual'
                                   for r in g2.rejected)


def test_bundle_freshness_and_views():
    r = card('p')
    pin = b.PlaceBundle3D.from_readouts(r, pin_id='p', object_id='obj', x=1., y=2.,
            z=None, sigma_z=None, observable_z=False, observable_mask=(True,) * 4,
            provenance=('baseline',), rep_count=4,
            distinct_view_ids=('000-000', '000-360', '045-000', '045-000'))
    assert pin.distinct_view_count == 2
    variants = [
        replace(pin, pin_id='q'), replace(pin, object_id='other'),
        replace(pin, x=9.), replace(pin, y=-1.),
        replace(pin, boundary=(.2,) * 39), replace(pin, colour=(.3,) * 57),
        replace(pin, surface=(.4,) * 33), replace(pin, structure=(.5,) * 5),
        replace(pin, observable_mask=(False, True, True, True)),
        replace(pin, provenance=('aux',)), replace(pin, rep_count=5),
        replace(pin, distinct_view_ids=('000-000', '066-000')),
        replace(pin, summary_sig=pin.summary_sig[:-1] + (9.,)),
        replace(pin, summary_version=99),
    ]
    assert b.is_summary_fresh(pin)
    assert all(not b.is_summary_fresh(v) for v in variants)
    depth_pin = b.recompute_summary(replace(pin, z=2., sigma_z=.5, observable_z=True))
    assert b.is_summary_fresh(depth_pin)
    with pytest.raises(ValueError):
        replace(pin, observable_mask=(False, True, True, True)).as_readouts()
    with pytest.raises(ValueError):
        replace(pin, observable_z=True, z=1., sigma_z=None)


# ------------------------------------------------------------ bounded knobs
def test_knob_adversarial_and_stack_guard(monkeypatch):
    p = NS(structure_gain=.5)
    cue = SecondaryEvidence('SURFACE', .9, modulated=False)
    base = dict(modulated_channel='BOUNDARY', secondary_cue_channel='SURFACE',
                secondary_threshold=.8, params=p)
    assert decide_knob(.5, secondary_cue_score=
                       SecondaryEvidence('SURFACE', 1.5), **base).reason == 'invalid_secondary_cue'
    assert decide_knob(.5, secondary_cue_score=
                       SecondaryEvidence('SURFACE', -.5), **base).reason == 'invalid_secondary_cue'
    for bad in (float('nan'), float('inf')):
        assert decide_knob(.5, secondary_cue_score=
                           SecondaryEvidence('SURFACE', bad), **base).reason == 'invalid_secondary_cue'
    assert decide_knob(.5, secondary_cue_score=None, **base).reason == 'no_secondary_cue'
    for gain in (0., 1.):
        d0 = decide_knob(.5, gain=gain, modulated_channel='BOUNDARY',
                         secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                         secondary_threshold=.8)
        assert d0.accepted and .8 <= d0.scale <= 1.25
    with pytest.raises(ValueError):
        decide_knob(.5, gain=1.5, modulated_channel='BOUNDARY',
                    secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                    secondary_threshold=.8)
    widened = decide_knob(.5, gain=1.5, max_gain=2., modulated_channel='BOUNDARY',
                          secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                          secondary_threshold=.8)
    assert widened.accepted and widened.log['gain'] == 1.5
    for c in (0., .5, 1.):
        d0 = decide_knob(c, secondary_cue_score=cue, **base)
        expected = min(1.25, max(.8, 1. + .5 * (2. * c - 1.)))
        assert d0.accepted and d0.log['proposed'] == pytest.approx(expected)
        assert d0.scale == pytest.approx(expected)
    for c in (-.1, 1.1, 2.):
        bad = decide_knob(c, secondary_cue_score=cue, **base)
        assert not bad.accepted and bad.reason == 'invalid_confidence' and bad.scale == 1.
    raw = decide_knob(.5, secondary_cue_score=.9, **base)
    assert raw.reason == 'unverified_secondary_provenance' and raw.scale == 1.
    assert decide_knob(.5, secondary_cue_score=.9, require_unmodulated=False,
                       **base).accepted
    mod = decide_knob(.5, secondary_cue_score=SecondaryEvidence('SURFACE', .9, True), **base)
    assert mod.reason == 'modulated_secondary_cue' and not mod.accepted
    failed = decide_knob(1., secondary_cue_score=SecondaryEvidence('SURFACE', .5),
                         failure_mode='tighten', failure_scale=.9, **base)
    assert failed.reason == 'secondary_cue_failed' and failed.scale == .9
    stacked = decide_knob(.5, secondary_cue_score=cue, already_modulated=True, **base)
    assert not stacked.accepted and stacked.scale == 1.
    assert stacked.reason == 'already_structure_modulated'
    for threshold in (-.1, 1.1):
        with pytest.raises(ValueError):
            decide_knob(.5, secondary_cue_score=cue, **dict(base, secondary_threshold=threshold))
    tagged = decide_knob(.5, secondary_cue_score=cue, pin_id='pin', place_id='pl',
                         query_id='q', **base)
    assert tagged.log['pin_id'] == 'pin' and tagged.log['place_id'] == 'pl'
    assert tagged.log['query_id'] == 'q'
    try:
        params = pytest.importorskip('parameters')
        vs = pytest.importorskip('matching.m70.variable_similarity')
        monkeypatch.setattr(params, 'MATCH_M70_ENABLED', True, raising=False)
    except pytest.skip.Exception:
        return
    vp = vs.default_params()
    vp = vs.VariableSimilarity(**{**vp.as_dict(), 'mode': 'structure_modulated',
                                 'structure_gain': .4})
    for c in (0., .25, .5, .75, 1.):
        mod = vs.modulation_scale(c, vp)
        got = decide_knob(c, gain=vp.structure_gain, modulated_channel='BOUNDARY',
                          secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                          secondary_threshold=.8, tau_min=vp.min_scale,
                          tau_max=vp.max_scale).scale
        assert got == pytest.approx(mod, abs=1e-12)
        assert decide_knob(c, secondary_cue_score=cue,
                           modulated_channel='BOUNDARY', secondary_cue_channel='SURFACE',
                           secondary_threshold=.8, params=vp).scale == pytest.approx(mod)


def test_salience_targeted_fixes():
    # Soft IOR: damped candidate below threshold still exists, only reordered.
    a = np.zeros((80, 160))
    a[20:40, 20:40] = .7
    a[20:40, 100:120] = .55
    smap = s.build_salience_map(cue_layers=dict(contrast=a, contour=a))
    first = s.propose_circles(smap)[0]
    assert abs(first.center[0] - 30.) < 1.
    state = s.IORState().damp(smap, first, factor=.25)
    assert state.apply(smap).values[30, 30] < .2
    reordered = s.propose_circles(smap, ior=state)
    xs = [c.center[0] for c in reordered]
    assert any(abs(x - 30.) < 2 for x in xs) and any(abs(x - 110.) < 2 for x in xs)
    assert reordered[0].center[0] > 90
    # Dark uint8 with max==1 stays dark (integer means 0..255).
    img = np.zeros((40, 40), dtype=np.uint8)
    img[10:20, 10:20] = 1
    dark = s.build_salience_map(img)
    assert float(dark.values.max()) < .2
    # Isoluminant red/green opponent patches pop out.
    def inv(y):
        return np.where(y <= .0031308, y * 12.92, 1.055 * y ** (1. / 2.4) - .055)
    def lin(x):
        return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
    L = .15
    gray = float(inv(L))
    r_ch = float(inv(L / .2126))
    g_ch = float(inv(L / .7152))
    rgb = np.full((80, 120, 3), gray)
    rgb[20:55, 15:45] = (r_ch, 0., 0.)
    rgb[20:55, 70:100] = (0., g_ch, 0.)
    assert np.allclose(lin(rgb[30, 20]) @ [.2126, .7152, .0722],
                       lin(rgb[30, 80]) @ [.2126, .7152, .0722], atol=1e-3)
    sm = s.build_salience_map(rgb)
    assert 'red_green' in sm.cue_layers and 'blue_yellow' in sm.cue_layers
    assert 'contrast' in sm.cue_layers and 'contour' in sm.cue_layers
    assert float(sm.cue_layers['contrast'].max()) > .3
    cs = s.propose_circles(sm)
    assert not cs[0].fallback and float(sm.values.max()) > .2
    # Merged clutter blob radius is capped by max_radius_frac.
    contrast = np.zeros((120, 120))
    contour = np.zeros((120, 120))
    contrast[10:110, 10:110] = .9
    contour[10:110, 10:110] = .9
    cm = s.build_salience_map(cue_layers=dict(contrast=contrast, contour=contour))
    frac = .15
    capped = s.propose_circles(cm, max_radius_frac=frac)[0]
    cap = frac * hypot(120, 120) / 2
    assert capped.radius <= cap + 1e-9
    assert capped.radius == pytest.approx(cap)
    # circle_geometry centre-vs-edge taper with equal salience.
    uniform = np.ones((100, 100))
    usmap = s.build_salience_map(cue_layers=dict(contrast=uniform, contour=uniform))
    circ = s.AttentionCircle(0, (50., 50.), 20., 40., 1., {}, (50., 50., 40.), False)
    tpm = make_pm([(50., 50.), (68., 50.)], center=(50., 50.))
    g = s.circle_geometry(tpm, circ, usmap)
    assert g.observable and len(g.member_place_ids) == 2
    assert g.centroid[0] < 55.  # equal salience: centre place gets higher weight


def test_bundle_fixed_summary_and_frames():
    r = card('p')
    pin_full = b.PlaceBundle3D.from_readouts(
        r, pin_id='p', object_id='obj', x=1., y=2., z=3., sigma_z=.5,
        observable_z=True, observable_mask=(True,) * 4, provenance=('v1',),
        rep_count=1, distinct_view_ids=('000-000',), z_frame_view_id='f1')
    pin_part = b.PlaceBundle3D.from_readouts(
        r, pin_id='q', object_id='obj', x=1., y=2., z=None, sigma_z=None,
        observable_z=False, observable_mask=(False, True, True, True),
        provenance=('v1',), rep_count=1, distinct_view_ids=('000-000',))
    assert len(pin_full.summary_sig) == 8 and len(pin_part.summary_sig) == 8
    assert pin_part.summary_sig[:2] == (0., 0.)
    assert pin_part.summary_mask == (False, True, True, True)
    assert np.vstack([pin_full.summary_sig, pin_part.summary_sig]).shape == (2, 8)
    assert b.is_summary_fresh(pin_full) and b.is_summary_fresh(pin_part)
    assert not b.is_summary_fresh(replace(pin_part, observable_mask=(True,) * 4))
    assert pin_full.z_frame_view_id == 'f1'
    rt = b.PlaceBundle3D.from_dict(json.loads(json.dumps(pin_full.to_dict())))
    assert rt == pin_full

    def depth(z, sigma):
        return NS(place_id='p', z=z, sigma_z=sigma, observable=True, reason='ok',
                  rigidity_err=0.)
    d = depth(5., 1.)
    for obs in ([('a', d, 'f1'), ('b', d, 'f2')], [('a', d, 'f1'), ('b', d)]):
        with pytest.raises(ValueError, match='mixed_z_frames'):
            b.fuse_depths(obs)
    fused = b.fuse_depths([('a', d, 'f1'), ('b', d, 'f1')])
    assert fused.z_frame_view_id == 'f1'
    framed = NS(place_id='p', z=5., sigma_z=1., observable=True, reason='ok',
                rigidity_err=0., frame_view_id='f2')
    assert b.fuse_depths([framed]).z_frame_view_id == 'f2'

    # Tight accurate point survives a sloppy median.
    tight = depth(5., .05)
    sloppy = [depth(v, 5.) for v in (9., 9.4, 9.8)]
    guarded = b.fuse_depths([('tight', tight)] + [(f's{i}', x)
                                                  for i, x in enumerate(sloppy)],
                            consistency_k=2.)
    assert guarded.observable
    assert ('tight', 'consistency_outlier') not in guarded.rejected
    assert guarded.n_valid == 4
    # All inputs inconsistent -> bimodal_conflict.
    conflicted = b.fuse_depths([depth(v, 1.) for v in (0., 1., 2., 3.)],
                               consistency_k=0.001)
    assert not conflicted.observable and conflicted.reason == 'bimodal_conflict'
    # Correlated pair tags sharing any view ID inflate sigma_z.
    pair = [('aux:000-000/022-000', depth(5., 1.)),
            ('aux:000-000/045-000', depth(5., 1.))]
    plain = b.fuse_depths(pair)
    inflated = b.fuse_depths(pair, overlap_inflation=2.)
    assert inflated.sigma_z == pytest.approx(2. * plain.sigma_z)
    disjoint = [('aux:000-000/022-000', depth(5., 1.)),
                ('aux:045-000/090-000', depth(5., 1.))]
    assert b.fuse_depths(disjoint, overlap_inflation=2.).sigma_z == pytest.approx(
        b.fuse_depths(disjoint).sigma_z)
    with pytest.raises(ValueError):
        b.fuse_depths(pair, overlap_inflation=.5)


def test_query_cohort_scaling():
    A = {ch: v for ch, v in zip(CHANNELS, (0., 0., 0., 1.))}
    B = {ch: v for ch, v in zip(CHANNELS, (1., 1., 1., -1.))}
    rel = {ch: v for ch, v in zip(CHANNELS, (.2, .9, .5, .7))}

    def pair_cohort(n):
        return {str(i): dict(A if i % 2 == 0 else B) for i in range(n)}

    small = query_weights(pair_cohort(10), rel, alpha=.9, alpha_mode='cohort_scaled',
                          shrink_k=10.)
    large = query_weights(pair_cohort(100), rel, alpha=.9, alpha_mode='cohort_scaled',
                          shrink_k=10.)
    fixed = query_weights(pair_cohort(10), rel, alpha=.9)
    assert not small.abstained and not large.abstained and not fixed.abstained
    dev = lambda w: max(abs(x - 1.) for x in w.weights.values())
    assert dev(small) == pytest.approx(0.)  # alpha_eff = 0 at n == N_min
    assert dev(small) < dev(large) < dev(fixed)
    with pytest.raises(ValueError):
        query_weights(pair_cohort(10), rel, alpha_mode='bad')
    with pytest.raises(ValueError):
        query_weights(pair_cohort(10), rel, alpha_mode='cohort_scaled', shrink_k=-1.)


def test_metrics_summary():
    lines = ' | '.join(f'{k}={v}' for k, v in sorted(METRICS.items()))
    print('STRESS_METRICS ' + lines)
    assert METRICS
