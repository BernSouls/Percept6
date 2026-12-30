"""Milestone-2 home of the Pack 1 contract tests (originally held at the
repo root as ``test_pack1.py`` before the Pack 1 move).

Run with ``python -m pytest -q tests/test_m70_pack1.py``.  No repository
writes required.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS
from math import cos, sin, hypot
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechanisms.geometry_3d.bundle3d as b
import mechanisms.similarity_scoring.salience as s
from mechanisms.similarity_scoring.bounded_knobs import decide_knob, SecondaryEvidence
from mechanisms.similarity_scoring.query_weighting import query_weights
from mechanisms.diagnostics_eval.diagnostics import stage1_recall_report, post_affine_residual_report

try:
    from mechanisms.contracts.contracts import Place, PlaceMap, PlaceReadouts, READOUT_DIMS, CHANNELS
except ModuleNotFoundError as exc:
    if exc.name not in ('mechanisms', 'mechanisms.contracts', 'mechanisms.contracts.contracts'):
        raise
    from mechanisms.geometry_3d.bundle3d import PlaceReadouts, READOUT_DIMS, CHANNELS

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


def card(k):
    return PlaceReadouts(k, *(tuple([.1]*READOUT_DIMS[ch]) for ch in CHANNELS))


def pm(points, center=(20., 20.), view='000-000'):
    places = tuple(Place(f'p{i:03}', view, 'obj', 'corner', tuple(map(float, pt)),
                         center, 100., 0., .1, 0., .1, 3, 8) for i, pt in enumerate(points))
    return PlaceMap(view, 'obj', center, 100., 25., places,
                    tuple(card(p.place_id) for p in places))


def roundtrip(obj):
    return type(obj).from_dict(json.loads(json.dumps(obj.to_dict())))


def test_contracts():
    assert CHANNELS == ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')
    assert b.PlaceReadouts is PlaceReadouts
    r = card('p')
    assert [len(getattr(r, c.lower())) for c in CHANNELS] == [58, 61, 33, 29]  # [1D.5a]
    assert roundtrip(r) == r
    assert r.to_dict()['schema'] == 'm70-readouts-v7'  # [1D.5a]
    with pytest.raises(ValueError):
        type(r).from_dict(replace(r, structure=(.1,)).to_dict())
    m = pm([(1., 2.)])
    if hasattr(m, 'to_dict'):
        assert roundtrip(m).to_dict() == m.to_dict()


def test_small_gallery():
    r = stage1_recall_report([[0.]], [[0.], [.1], [.2], [.3]], ['b'], ['a', 'a', 'b', 'b'])
    assert r['stage1_bypassed_by_gate'] and '64' in r['note']
    assert r['object_recall'][1] == 0 and r['object_recall'][3] == 1
    assert r['view_recall'][3] == .5 and r['view_hit_rate'][3] == 1
    assert not stage1_recall_report([[1]], [], ['a'], [])['observable']


def test_affine_twist():
    x = np.array([[20., 20.], [23., 20.], [27., 20.], [32., 20.], [40., 20.]])
    a = pm(x)
    t = .42
    pairs = tuple((p.place_id, p.place_id) for p in a.places)
    align = NS(rotation=t, scale_x=1.2, scale_y=.8, translation=(4., 2.), pairs=pairs)
    y = (x*[1.2, .8]) @ [[cos(t), sin(t)], [-sin(t), cos(t)]] + (4, 2)
    r = post_affine_residual_report(a, pm(y), align)
    assert r['px']['max'] < 1e-10
    angle = .03*(x[:, 0]-20)
    y += (x[:, :1]-20)*np.column_stack((np.cos(angle)-1, np.sin(angle)))
    r = post_affine_residual_report(a, pm(y), align)
    assert r['normalized']['frac_gt_threshold'] > 0
    assert r['correlations']['norm']['radius']['value'] > .9
    align.pairs = pairs[:2]
    assert post_affine_residual_report(a, pm(y), align)['reason'] == 'insufficient_pairs'


def test_stage1_metric():
    q = [[1.5, 0.2]]
    c = [[1., 0.], [0., 1.], [2., 2.], [-1., 0.], [.3, .1]]
    ids = ['a', 'b', 'c', 'd', 'e']
    r = stage1_recall_report(q, c, ['e'], ids, ks=(1, 2, 3, 5))
    assert r['metric'] == 'cosine_z' and r['reason'] == 'ok'
    # pre_gate z-cosine order is [a, c, e, d, b]; Euclidean is [a, e, b, c, d].
    assert r['object_recall'][2] == 0 and r['object_recall'][3] == 1
    assert r['view_recall'][2] == 0 and r['view_hit_rate'][3] == 1
    e = stage1_recall_report(q, c, ['e'], ids, ks=(1, 2, 3, 5), metric='euclidean')
    assert e['metric'] == 'euclidean' and e['object_recall'][2] == 1
    assert e['view_recall'][2] == 1
    with pytest.raises(ValueError):
        stage1_recall_report(q, c, ['e'], ids, metric='raw')


def test_affine_shear():
    x = np.array([[20., 20.], [23., 20.], [27., 20.], [32., 20.], [40., 20.]])
    center = (20., 20.)
    a = pm(x, center=center)
    A = np.array([[1.1, .3], [.05, .9]])
    t = np.array([4., 2.])
    y = (x - center) @ A.T + t
    pairs = tuple((p.place_id, p.place_id) for p in a.places)
    align = NS(rotation=0., scale_x=1.1, scale_y=.9, translation=tuple(t), pairs=pairs)
    exact = post_affine_residual_report(a, pm(y), align, a_matrix=A)
    assert not exact['reconstructed_without_shear'] and exact['px']['max'] < 1e-10
    assert exact['reason'] == 'ok'
    legacy = post_affine_residual_report(a, pm(y), align)
    assert legacy['reconstructed_without_shear'] and legacy['px']['max'] > .1
    absolute = post_affine_residual_report(a, pm(x @ A.T + t), align, a_matrix=A, centered=False)
    assert absolute['px']['max'] < 1e-10
    assert post_affine_residual_report(a, pm(y), align, a_matrix='bad')['reason'] == 'invalid_geometry'


def targets():
    a = np.zeros((64, 160))
    for i, x in enumerate((10, 50, 90, 130)):
        a[20:30, x:x+10] = 1-i*.1
    return s.build_salience_map(cue_layers=dict(contrast=a, contour=a))


def test_contours():
    image = np.zeros((80, 160, 3))
    image[25:55, 15:45, 0] = 1
    image[25:55, 105:135] = (np.indices((30, 30)).sum(0) % 2)[:, :, None]
    assert s.propose_circles(s.build_salience_map(image))[0].center[0] > 90


def test_proposals_and_fallback():
    smap = targets()
    cs = s.propose_circles(smap)
    assert len(cs) == 3 and len(s.propose_circles(smap, max_circles=5)) == 4
    for i, c in enumerate(cs):
        assert c.radius == pytest.approx(1.3 * c.cues['estimated_object_radius'])
        assert 1.3 * 4 < c.radius < 1.3 * 7 and c.region == (*c.center, c.extent)
        for d in cs[:i]:
            assert hypot(*np.subtract(c.center, d.center)) >= .6*(c.radius+d.radius)
    assert len(s.propose_circles(smap, radius_scale=10)) == 2
    fallback, = s.propose_circles(s.build_salience_map(np.zeros((20, 30))))
    assert fallback.fallback and fallback.radius >= hypot(14.5, 9.5)


def test_ior_firewall_and_local_geometry():
    original = targets()
    c = s.propose_circles(original)[0]
    m = pm([(13, 24), (16, 25)] + [(90+i, 24) for i in range(8)])
    before = tuple(r.to_dict() for r in m.readouts)
    g = s.circle_geometry(m, c, original)
    assert g.observable and len(g.member_place_ids) == 2
    assert np.allclose(g.centroid, c.center) and g.support_radius > 0
    state = s.IORState().damp(original, c)
    damped = state.apply(original)
    assert original.values[24, 14] == 1 and damped.values[24, 14] == .25
    assert s.propose_circles(damped)[0].center[0] > 40
    assert .25 < state.recover().apply(original).values[24, 14] < 1
    assert np.array_equal(state.recover(1).apply(original).values, original.values)
    assert before == tuple(r.to_dict() for r in m.readouts)
    assert not s.should_stop_early(.95, .01, pass_threshold=.9, min_margin=.1)
    assert s.should_stop_early(.95, .2, pass_threshold=.9, min_margin=.1)


def test_socket():
    assert s.CommonFateSocket.from_scene().reason == 'static_no_motion'
    scene = NS(field=NS(samples=(NS(place_id='a', state='measured', confidence=.9, coherence=.8),
                                 NS(place_id='b', state='aperture_1d'))), geometry=NS(edges=()))
    assert s.CommonFateSocket.from_scene(scene).coherence_by_id == {'a': .8}


REL = dict.fromkeys(CHANNELS, 1.)


def cohort(n):
    return {str(i): dict(zip(CHANNELS, (i, i*i, -i, i%2))) for i in range(n)}


def test_abstentions():
    w = query_weights(cohort(9), REL)
    assert w.abstained and w.reason == 'insufficient_cohort' and w.weights == REL
    assert query_weights(dict.fromkeys(range(10), REL), REL).reason == 'zero_spread'
    assert query_weights(cohort(10), dict.fromkeys(CHANNELS, -1)).reason == 'invalid_reliability'
    broken = cohort(10)
    del broken['0']['COLOUR']
    assert query_weights(broken, REL).reason == 'invalid_llr'
    mixed = cohort(10)
    mixed[('0', 'view1')] = mixed['0']
    assert query_weights(mixed, REL).reason == 'invalid_cohort'


def test_distinct_objects():
    c = cohort(10)
    expected = query_weights(c, REL)
    row0 = dict(c.pop('0'))
    c.update({('0', f'view{i}'): row0 for i in range(81)})
    actual = query_weights(c, REL)
    assert not actual.abstained and actual == expected == roundtrip(actual)
    assert actual.n_objects == 10


def test_capped_weights():
    for alpha in (.5, .9, 1.):
        r = query_weights(cohort(12), dict(zip(CHANNELS, (0, 0, 0, 10))), alpha=alpha)
        w = list(r.weights.values())
        assert not r.abstained and .25 <= min(w) <= max(w) <= 2.5
        assert abs(np.mean(w)-1) < 1e-9 and w[-1] == 2.5


def test_affine_report_roundtrip_edge():
    x = np.array([[0., 0.], [1., 0.], [0., 1.]])
    a = pm(x)
    align = NS(rotation=0., scale_x=1., scale_y=1., translation=(0., 0.),
               pairs=(('p000', 'p000'), ('p001', 'p001'), ('p999', 'p999')))
    r = post_affine_residual_report(a, a, align)
    assert r['reason'] == 'unknown_place' and r['reconstructed_without_shear']


def test_bundle():
    r = card('p')
    pin = b.PlaceBundle3D.from_readouts(r, pin_id='p', object_id='obj', x=1., y=2.,
            z=None, sigma_z=None, observable_z=False, observable_mask=(True,)*4,
            provenance=('baseline',), rep_count=4,
            distinct_view_ids=('000-000', '000-360', '045-000', '045-000'))
    assert pin.as_readouts() == r and pin.retrieval_only and roundtrip(pin) == pin
    assert pin.rep_count == 4 and pin.distinct_view_count == 2
    assert b.is_summary_fresh(pin) and not b.is_summary_fresh(replace(pin, x=9.))
    stale = replace(pin, boundary=(.2,)*58)
    assert not b.is_summary_fresh(stale)
    new = b.recompute_summary(stale)
    assert b.is_summary_fresh(new) and new.summary_sig != pin.summary_sig
    assert b.is_summary_fresh(new.updated(rep_count=5))


def test_projection():
    # Independent closed-form camera matrix for nonzero elevation AND azimuth.
    def camera(e, a):
        e, a = np.deg2rad((e, a))
        return np.array([[cos(a), 0., sin(a)], [sin(e)*sin(a), cos(e), -sin(e)*cos(a)],
                         [-cos(e)*sin(a), sin(e), cos(e)*cos(a)]])
    va, vb = '066-117', '066-243'
    R = camera(66, 243) @ camera(66, 117).T
    a = pm([(23, 25)], view=va)
    center = (30., 40.)
    def project(z):
        return (R @ [3, 5, z])[:2] + center
    band = b.epipolar_search_band((23, 25), a.centroid, center, va, vb, z_range=(-10, 10))
    assert np.allclose([band.p_min, band.p_max], [project(-10), project(10)])
    assert b.in_band(project(2.), band) and not b.in_band((500, 500), band)
    far = pm([(500, 500)], center, vb)
    assert b.filter_candidates(a, far, va, vb) == {'p000': ()}
    try:
        from mechanisms.motion_ego_rigidity.dorsal import orbit_depth
    except ModuleNotFoundError as exc:
        if exc.name not in ('mechanisms', 'mechanisms.motion_ego_rigidity', 'mechanisms.motion_ego_rigidity.dorsal'):
            raise
    else:
        pair = NS(pairs=(('p000', 'p000'),))
        _, depths, meta = orbit_depth(a, pm([project(2.)], center, vb), pair, va, vb)
        assert np.allclose(meta['R'], R) and depths[0].observable
        assert depths[0].z == pytest.approx(2.)


def test_depths():
    def depth(z, sigma):
        return NS(place_id='p', z=z, sigma_z=sigma, observable=True, reason='ok')
    d = b.fuse_depths([('aux:022', depth(2., 1.)), ('baseline:045', depth(7., 2.))])
    assert d.observable and d.z == pytest.approx(3.) and d.sigma_z == pytest.approx(np.sqrt(.8))
    assert d.provenance == ('aux:022', 'baseline:045')
    for sigma in (0, -1, np.nan, np.inf):
        d = b.fuse_depths([depth(1., sigma)])
        assert not d.observable and d.z is None and d.rejected[0][1] == 'invalid_sigma_z'
    assert not b.fuse_depths([]).observable


def test_knob():
    cue = SecondaryEvidence('SURFACE', .9, modulated=False)
    args = dict(modulated_channel='BOUNDARY', secondary_cue_channel='SURFACE',
                secondary_cue_score=cue, secondary_threshold=.8,
                params=NS(structure_gain=.5))
    for c, scale in ((0., .8), (.4, .9), (.5, 1.), (.6, 1.1), (1., 1.25)):
        d = decide_knob(c, **args)
        assert d.accepted and d.reason == 'verified_bounded_step' and .8 <= d.scale <= 1.25
        assert d.scale == pytest.approx(scale) and d == decide_knob(c, **args)
    assert decide_knob(None, **args).reason == 'insufficient_confidence'
    assert decide_knob(-.1, **args).reason == 'invalid_confidence'
    assert decide_knob(1.1, **args).reason == 'invalid_confidence'
    assert decide_knob(1, **dict(args, secondary_cue_score=None)).reason == 'no_secondary_cue'
    no_cue = decide_knob(1., failure_mode='tighten', **dict(args, secondary_cue_score=None))
    assert no_cue.reason == 'no_secondary_cue' and no_cue.scale == 1.
    invalid_tight = decide_knob(1.5, failure_mode='tighten', failure_scale=.9, **args)
    assert invalid_tight.reason == 'invalid_confidence' and invalid_tight.scale == 1.
    assert decide_knob(.5, **dict(args, secondary_cue_score=.9)).reason == 'unverified_secondary_provenance'
    legacy = decide_knob(.5, **dict(args, secondary_cue_score=.9, require_unmodulated=False))
    assert legacy.accepted and legacy.scale == pytest.approx(1.)
    modulated = decide_knob(.5, **dict(args, secondary_cue_score=SecondaryEvidence(
        'SURFACE', .9, modulated=True)))
    assert modulated.reason == 'modulated_secondary_cue' and not modulated.accepted
    same = dict(args, secondary_cue_channel='BOUNDARY',
                secondary_cue_score=SecondaryEvidence('BOUNDARY', .9))
    d = decide_knob(1, **same)
    assert not d.accepted and d.scale == 1 and d.log['proposed'] == 1.25
    failed = dict(args, secondary_cue_channel='COLOUR',
                  secondary_cue_score=SecondaryEvidence('COLOUR', .7))
    assert decide_knob(1, **failed).reason == 'secondary_cue_failed'
    assert decide_knob(0, **failed).scale == 1
    assert decide_knob(0, failure_mode='tighten', **failed).scale == .8
    tightened = decide_knob(1., failure_mode='tighten', failure_scale=.9, **failed)
    assert tightened.reason == 'secondary_cue_failed' and tightened.scale == .9
    with pytest.raises(ValueError):
        decide_knob(.5, tau_max=1.3, **args)
    with pytest.raises(ValueError):
        decide_knob(.5, **dict(args, secondary_threshold=1.5))
    with pytest.raises(ValueError):
        decide_knob(.5, gain=1.5, modulated_channel='BOUNDARY',
                    secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                    secondary_threshold=.8)
    tagged = decide_knob(.5, pin_id='pin1', place_id='p1', query_id='q1', **args)
    assert (tagged.log['pin_id'], tagged.log['place_id'], tagged.log['query_id']) == (
        'pin1', 'p1', 'q1')


def test_dorsal_fixes():
    import mechanisms.motion_ego_rigidity.dorsal as dorsal
    m = pm([(1., 2.)])
    prior = replace(m.places[0], z=7., sigma_z=.4)
    m_prior = replace(m, places=(prior,))
    lifted, _ = dorsal._lift(m_prior, (dorsal.Depth('p000', reason='weak_disparity'),))
    assert lifted.places[0].z == 0. and lifted.places[0].sigma_z == 0.
    #: [M2] unmeasured clears depth to 0.0/0.0 sentinel, gate False
    assert lifted.places[0].observable_z is False
    observable = dorsal.Depth('p000', z=2., sigma_z=.3, observable=True)
    lifted, _ = dorsal._lift(m_prior, (observable,))
    assert lifted.places[0].z == 2. and lifted.places[0].sigma_z == .3
    #: [Pack 1] measured flips the observability gate True
    assert lifted.places[0].observable_z is True
    assert dorsal.Flow('p', vx=1., vy=0., coherence=1.7, confidence=.5).coherence == 1.
    assert dorsal.Flow('p', vx=1., vy=0., coherence=-.2, confidence=.5).coherence == 0.
    edge = dorsal.GeometryEdge('p', 'q', 'common_fate', .5, .2, .1)
    assert dorsal.GeometryEdge.schema == 'm70-geometry-edge-v2'
    assert edge.to_dict()['schema'] == 'm70-geometry-edge-v2'
    r = dorsal.PlaceReadouts('p', *(tuple([.1] * READOUT_DIMS[ch]) for ch in CHANNELS))
    assert [len(getattr(r, ch.lower())) for ch in CHANNELS] == [58, 61, 33, 29]  # [1D.5a]
    a = pm([(1., 2.), (3., 4.), (5., 6.)], view='000-000')
    b = pm([(2., 3.), (4., 5.), (6., 7.)], view='045-000')
    pairs = (('p000', 'p000'), ('p001', 'p001'), ('p002', 'p002'))
    align = NS(pairs=pairs)
    _, d0, meta0 = dorsal.orbit_depth(a, b, align, '000-000', '045-000',
                                      max_rigidity_px=1000.)
    assert meta0['alignment_scale'] == (1., 1.) and 'scale_warning' not in meta0
    foreshortened = NS(pairs=pairs, scale_x=1.2, scale_y=.8)
    _, d1, meta1 = dorsal.orbit_depth(a, b, foreshortened, '000-000', '045-000',
                                      max_rigidity_px=1000.)
    assert meta1['alignment_scale'] == (1.2, .8) and 'scale_warning' not in meta1
    assert [d.z for d in d1] == [d.z for d in d0]
    severe = NS(pairs=pairs, scale_x=2., scale_y=2.)
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter('always')
        _, d2, meta2 = dorsal.orbit_depth(a, b, severe, '000-000', '045-000',
                                          max_rigidity_px=1000.)
    #: [Pack 1] the isotropic scale-drift RuntimeWarning is GONE: exact
    #: epipolar-residual propagation (hypot(sigma_px, err) / s) replaced it,
    #: and alignment_scale stays informational metadata only.
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert meta2['alignment_scale'] == (2., 2.)
    assert 'scale_warning' not in meta2
    assert [d.z for d in d2] == [d.z for d in d0]
    nonfinite = NS(pairs=pairs, scale_x=float('inf'), scale_y=1.)
    with _warnings.catch_warnings(record=True) as caught3:
        _warnings.simplefilter('always')
        _, _, meta3 = dorsal.orbit_depth(a, b, nonfinite, '000-000', '045-000',
                                         max_rigidity_px=1000.)
    assert not [w for w in caught3 if issubclass(w.category, RuntimeWarning)]
    assert meta3['alignment_scale'] == (float('inf'), 1.)
    assert 'scale_warning' not in meta3
