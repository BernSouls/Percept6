import json
import math
from collections import Counter
from dataclasses import replace, FrozenInstanceError
import numpy as np
import pytest
import dorsal as d


def places(points):
    ps = tuple(d.Place(place_id=f'p{i:03}', view_id='v', object_id='scene', landmark='sample',
                       anchor=tuple(map(float, pt)), centroid=(64., 64.), extent=8., frame_angle=0.,
                       r_norm=0., theta=0., curvature_norm=0., n_rings=2, n_sectors=8)
               for i, pt in enumerate(points))
    return d.PlaceMap(view_id='v', object_id='scene', centroid=(64., 64.), extent=128.,
                      support_radius=8., places=ps,
                      readouts=tuple(d.PlaceReadouts(place_id=p.place_id) for p in ps))


def align(a, b, n=None):
    return d.SharedAlignment(pairs=tuple(zip(a.place_ids[:n], b.place_ids[:n])), rotation=0.,
                             scale_x=1., scale_y=1., translation=(0., 0.), tilt_deg=0.)


def texture(x, y):
    return .5+.16*np.sin(.37*x+.11*y)+.16*np.cos(.49*y-.08*x)+.1*np.cos(.27*(x-y))


Y, X = np.indices((128, 128), dtype=float)
A = texture(X, Y)
PM = places([(x, y) for y in (36, 56, 84) for x in (36, 68, 88)])


def field(pm, values):
    return d.tracked(pm, dict(zip(pm.place_ids, values)))


def vectors(m):
    return np.array([(f.vx, f.vy) for f in m.samples])


def test_static():
    m = d.image_flow(PM, A, A)
    assert all(f.speed == 0 and f.confidence > 0 and f.observable and
               (f.state, f.reason) == ('measured', 'measured_zero') for f in m.samples)
    cam = d.CameraMotion(500., (.1, 0.), PM.place_ids)
    lifted, meta = d.lift_places_3d(PM, m, camera_motion=cam)
    assert lifted == PM and all(not z.observable and z.reason == 'weak_disparity' for z in meta)
    assert d.analyze(PM, m).global_motion.ttc is None


def test_static_background_object():
    pm = places([(x, y) for y in (20, 40, 60) for x in (25, 60, 95)] +
                [(x, 100) for x in (48, 64, 80)])
    b = np.where(Y >= 80, texture(X-3, Y), A)
    image = d.image_flow(pm, A, b, levels=1, iterations=18)
    tracks = field(pm, [(0, 0)]*9+[(3, 0)]*3)
    for m in (image, tracks):
        assert all(f.reason == 'measured_zero' and f.observable and f.confidence > 0
                   for f in m.samples[:9])
        np.testing.assert_allclose(vectors(m)[9:], [[3, 0]]*3, atol=.15)
        scene = d.analyze(pm, m)
        assert scene.global_motion.confidence > 0
        np.testing.assert_allclose(scene.global_motion.translation, [0, 0], atol=1e-10)
        assert [c.place_ids for c in scene.components] == [pm.place_ids[9:]]


def test_textureless():
    m = d.image_flow(PM, A*0, A*0+.2)
    assert all(not (f.observable or f.speed or f.normal_only) and f.reason == 'low_texture'
               and f.state == 'unmeasurable' for f in m.samples)
    assert d.image_flow(places([(129, 20)]), A, A).samples[0].reason == 'oob'
    assert d.image_flow(PM, A, A+5, levels=1, iterations=1).samples[0].reason == 'high_residual'


@pytest.mark.parametrize('delta', [(3, -2), (-4, 1)])
def test_translation(delta):
    m = d.image_flow(PM, A, texture(X-delta[0], Y-delta[1]))
    assert all(f.observable and f.reason == 'ok' for f in m.samples)
    assert np.max(np.linalg.norm(vectors(m)-delta, axis=1)) < .22
    for f in m.samples:
        assert f.speed == pytest.approx(math.hypot(*delta), abs=.22)
        assert f.direction == pytest.approx(math.atan2(*delta[::-1]) % math.tau, abs=.08)


def test_rotation():
    theta = -.043
    c, s = math.cos(theta), math.sin(theta)
    b = texture(64+c*(X-64)+s*(Y-64), 64-s*(X-64)+c*(Y-64))
    m = d.image_flow(PM, A, b)
    expected = (np.array([p.anchor for p in PM.places])-64) @ np.array([[c-1, s], [-s, c-1]])
    assert np.mean(np.linalg.norm(vectors(m)-expected, axis=1)) < .16
    for f, (x, y) in zip(m.samples, expected):
        assert f.observable and 0 <= f.direction < math.tau
        assert abs(math.remainder(f.direction-math.atan2(y, x), math.tau)) < .35
    g = d.dominant(PM, m)
    assert g.curl == pytest.approx(2*s, abs=.01)
    assert all(not z.observable and z.reason == 'no_baseline' for z in d.analyze(PM, m).depths)


def test_aperture():
    pm = places([(64, 64)])
    edge = .5+.5*np.tanh((X-64)/2)
    corner = edge*(.5+.5*np.tanh((Y-64)/2))

    def move(a):
        return d.image_flow(pm, a, np.roll(a, (1, 2), axis=(0, 1))).samples[0]
    e, c = move(edge), move(corner)
    assert e.normal_only and not e.observable and e.coherence > .99
    assert e.state == e.reason == 'aperture_1d'
    assert e.confidence <= .1 and e.vx == pytest.approx(2, abs=.15) and abs(e.vy) < 1e-4
    assert c.observable and c.confidence > .5 and not c.normal_only
    np.testing.assert_allclose([c.vx, c.vy], [2, 1], atol=.2)


def opposing():
    pm = places([(x, y) for y in (10, 118) for x in (10, 45, 80, 115)] +
                [(x, y) for x in (50, 78) for y in (52, 64, 76)])
    return pm, field(pm, [(1, -1)]*8 + [(4, -1)]*3 + [(-2, -1)]*3)


def test_opposition():
    pm, m = opposing()
    scene = d.analyze(pm, m)
    np.testing.assert_allclose(scene.global_motion.translation, [1, -1], atol=1e-9)
    assert [c.place_ids for c in scene.components] == [pm.place_ids[8:11], pm.place_ids[11:]]
    np.testing.assert_allclose(vectors(scene.residual)[8:, 0], [3]*3+[-3]*3)
    edges = scene.geometry.edges
    assert sum(e.kind == 'common_fate' for e in edges) == 6
    assert any((e.a, e.b, e.kind) == ('p008', 'p011', 'motion_opposition') for e in edges)
    assert not any(e.kind == 'depth_order' for e in edges)


def test_looming():
    m = field(PM, [(.05*(p.anchor[0]-64), .05*(p.anchor[1]-64)) for p in PM.places])
    scene = d.analyze(PM, m)
    assert scene.global_motion.divergence == pytest.approx(.1)
    assert scene.global_motion.ttc == pytest.approx(20)
    assert any(e.kind == 'looming_pair' for e in scene.geometry.edges)
    assert not any(z.observable for z in scene.depths)


def test_parallax():
    pm = places([(20, 20), (40, 20), (60, 20), (80, 20), (95, 20)])
    cam = d.CameraMotion(400., (.1, 0.), pm.place_ids[:-1], .1)
    m = field(pm, [(-2, 0), (-8, 0), (-.2, 0), (-5, 1), (-5, 0)])
    lifted, z = d.lift_places_3d(pm, m, camera_motion=cam)
    assert z[1].z == 5 < z[0].z == 20
    assert z[1].sigma_z == pytest.approx(.0625) and z[0].sigma_z == pytest.approx(1.)
    assert lifted.places[1].z == 5 and pm.places[1].z == 0 and lifted.readouts == pm.readouts
    assert not any(a.observable for a in z[2:])
    assert [a.reason for a in z] == ['ok', 'ok', 'weak_disparity', 'high_cross_error', 'not_static']
    edges = d.analyze(pm, m, camera_motion=cam).geometry.edges
    assert [(e.a, e.b) for e in edges if e.kind == 'depth_order'] == [('p001', 'p000')]
    assert d.lift_places_3d(lifted, m, camera_motion=replace(cam, baseline=(0, 0)))[0] == pm
    assert d.lift_places_3d(pm, field(pm, []), camera_motion=cam)[1][0].reason == 'unmatched'


def test_adapters():
    class Provider:
        def get_velocity(self, u):
            return {'p000': [2, -1, 5.]}[u]
    m = d.tracked(PM, Provider())
    assert m.samples[0].observable and m.samples[0].confidence == 1
    assert not m.samples[1].observable and m.samples[1].reason == 'missing'
    target = places([(x+2, y-1) for x, y in (p.anchor for p in PM.places)])
    alignment = replace(align(PM, target), translation=(2., -1.))
    tracks = d.tracked(PM, target, alignment)
    assert tracks == d.tracked(PM, target)
    assert d.tracked(PM, target, alignment, confidence={('p000', 'p000'): .3}).samples[0].confidence == .3
    scene = d.analyze(PM, tracks)
    rows = d.proposals(PM, scene, target, radius=.1)
    assert all(ids == (k,) for k, ids in rows)
    assert rows == d.proposals(PM, scene, target, radius_px=.1)
    offset = places([(43, 35)])
    assert not d.proposals(PM, scene, offset)[0][1]
    assert d.proposals(replace(PM, extent=256.), scene, offset)[0][1] == ('p000',)
    assert d.SharedAlignment.from_dict(json.loads(json.dumps(alignment.to_dict()))) == alignment


def test_roundtrip():
    pm, m = opposing()
    scene = d.analyze(pm, m)
    assert d.CHANNELS == ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')
    for obj in (pm, m, scene, scene.geometry, scene.global_motion, d.CameraMotion(100., (1., 0.), pm.place_ids)):
        assert type(obj).from_dict(json.loads(json.dumps(obj.to_dict(), allow_nan=False))) == obj
    assert pm.place_ids == m.place_ids == scene.geometry.place_ids == scene.residual.place_ids
    assert tuple(z.place_id for z in scene.depths) == pm.place_ids
    assert all(0 <= e.bearing < math.tau and 0 <= e.weight <= 1 for e in scene.geometry.edges)
    assert all(0 <= f.direction < math.tau for f in scene.residual.samples)
    assert d.angle(-1e-30, 1.) < math.tau and d.angle(-1, 0) == 1.5*math.pi
    with pytest.raises(FrozenInstanceError):
        scene.components = ()
    with pytest.raises(ValueError):
        d.analyze(pm, d.MotionField(m.samples[::-1]))
    with pytest.raises(ValueError):
        d.DorsalGeometry('v', ('b', 'a'), ())
    assert_schema(scene)


def assert_schema(scene):
    data = json.loads(json.dumps(scene.to_dict(), allow_nan=False))
    g = data['geometry']
    assert g['channel'] == 'DORSAL' and g['schema'] == 'm70-dorsal-geometry-v1'
    assert g['edges'] and all(e['schema'] for e in g['edges'])
    assert tuple(map(d.GeometryEdge.from_dict, g['edges'])) == scene.geometry.edges
    assert d.Scene.from_dict(data) == scene


def test_native_contracts():
    native = pytest.importorskip('matching.m70.contracts')
    for name in ('Place', 'PlaceMap', 'PlaceReadouts', 'SharedAlignment', 'GeometryEdge', 'CHANNELS'):
        assert getattr(d, name) is getattr(native, name)
    scene = d.analyze(*opposing())
    assert not isinstance(scene.geometry, native.ChannelGeometry)
    assert_schema(scene)


def test_directed_frame():
    pm, m = opposing()
    delta = 1.2
    rotated = replace(pm, places=tuple(replace(p, frame_angle=delta) if i == 8 else p
                                       for i, p in enumerate(pm.places)))
    before, after = (d.analyze(p, m).geometry.edges for p in (pm, rotated))
    assert any(e.a == 'p008' for e in before)
    assert len(before) == len(after)
    for e, f in zip(before, after):
        assert (e.a, e.b, e.kind) == (f.a, f.b, f.kind)
        assert f.bearing == pytest.approx((e.bearing-(delta if e.a == 'p008' else 0)) % math.tau)


def test_edge_cap():
    pm = places([(10+7*i, 10+7*j) for i in range(15) for j in range(10)])
    m = field(pm, [(-2-i % 4, 0) for i in range(150)])
    cam = d.CameraMotion(400., (.1, 0.), pm.place_ids)
    edges = d.analyze(pm, m, camera_motion=cam).geometry.edges
    assert 0 < len(edges) <= 1200
    assert max(Counter(e.a for e in edges).values()) <= 8
    assert max(Counter(e.a for e in edges if e.kind == 'spatial_anchor').values()) <= 2
    assert {'depth_order', 'motion_opposition'} <= {e.kind for e in edges}
    assert not d.analyze(pm, m, top_k=0).geometry.edges


def test_confidence_and_reasons():
    samples = field(PM, [(0., 0., 5.), (np.nan, 0), (1, 0, np.inf), (1, 2, -4),
                         {'vx': 1, 'vy': 0, 'confidence': .4}, ((1, 2), .3)]).samples
    assert [f.reason for f in samples[:7]] == ['measured_zero', 'nonfinite', 'nonfinite',
                                               'zero_confidence', 'ok', 'ok', 'missing']
    assert [f.confidence for f in samples[:6]] == [1, 0, 0, 0, .4, .3]
    assert d.GlobalMotion((0, 0), confidence=5).confidence == 1
    assert d.GlobalMotion((0, 0), confidence=-5).confidence == 0
    assert d.Flow('x', confidence=5).confidence == 1
    assert d.Flow('x', confidence=-5).confidence == 0


def test_weighted_collinear_refit():
    pm = places([(64+i*10, 64) for i in range(-3, 4)])
    vs = [(2., 0.)]*7
    vs[3] = (2.3, 0.)
    plain = d.dominant(pm, field(pm, vs))
    vs[3] = (2.3, 0., .01)
    weighted = d.dominant(pm, field(pm, vs))
    assert weighted.confidence > 0
    assert weighted.translation[0] == pytest.approx(2+.003/6.01)
    assert abs(weighted.translation[0]-2) < abs(plain.translation[0]-2)


def test_subpixel(monkeypatch):
    grid = np.array([[0., 1.], [2., 3.]])
    normal = np.zeros_like(grid, dtype=bool)
    monkeypatch.setattr(d, '_dense', lambda *args: (grid, -grid, grid/4, normal, 1-grid/5,
                                                     np.zeros_like(grid, dtype=int)))
    pm = places([(.25, .5)])
    f = d.image_flow(pm, A, A).samples[0]
    np.testing.assert_allclose([f.vx, f.vy, f.coherence, f.confidence], [1.25, -1.25, .3125, .75])
    normal[1, 1] = True
    f = d.image_flow(pm, A, A).samples[0]
    assert f.normal_only and not f.observable and f.confidence <= .1


CLOUD = np.array([[-21, -12, 3], [11, -14, -4], [20, 8, 8], [-10, 18, -7]], float)


def project(cloud, elev, azim):
    # Independent forward projection in two scalar steps.
    e, a = np.deg2rad([elev, azim])
    x, y, z = cloud.T
    xx = np.cos(a)*x+np.sin(a)*z
    zz = np.cos(a)*z-np.sin(a)*x
    return np.column_stack((xx, np.cos(e)*y-np.sin(e)*zz, np.sin(e)*y+np.cos(e)*zz))


def orbit(cloud, angle=22.5, noise=0.):
    a = places(64+cloud[:, :2])
    xy = 64+project(cloud, 0, angle)[:, :2]
    xy += noise*np.array([[1, -1], [-1, .5], [.5, 1], [-.5, -.5]])
    b = places(xy)
    return a, b, align(a, b)


def test_orbit_plane():
    plane = CLOUD.copy()
    plane[:, 2] = 0
    a, b, match = orbit(plane)
    lifted, ds, meta = d.orbit_depth(a, b, match, '000-000', '000-022.5')
    assert lifted.readouts is a.readouts
    assert all(z.observable and z.reason == 'ok' and z.rigidity_err < 1e-12 for z in ds)
    np.testing.assert_allclose([z.z for z in ds], 0, atol=1e-12)
    assert meta['sin_angle'] == pytest.approx(math.sin(math.pi/8))


@pytest.mark.parametrize('noise', [0., .5, 1.])
def test_orbit_cloud(noise):
    a, b, match = orbit(CLOUD, noise=noise)
    sigma = noise or .5
    lifted, ds, meta = d.orbit_depth(a, b, match, (0, 0), (0, 22.5), sigma_px=sigma)
    assert tuple(z.place_id for z in ds) == a.place_ids
    for p, z, truth in zip(lifted.places, ds, CLOUD[:, 2]):
        assert z.observable and z.reason == 'ok' and z.rigidity_err <= noise+1e-12
        assert z.sigma_z == pytest.approx(sigma/math.sin(math.pi/8))
        assert abs(z.z-truth) <= noise/meta['sin_angle']+1e-12
        assert (p.z, p.sigma_z) == (z.z, z.sigma_z)
    assert all(p.z == p.sigma_z == 0 for p in a.places)


def test_orbit_wrong_match():
    a, b, match = orbit(CLOUD)
    match = replace(match, pairs=(('p000', 'p002'), ('p001', 'p001')))
    lifted, ds, _ = d.orbit_depth(a, b, match, '000-000', '000-022.5')
    assert ds[0].rigidity_err > 3 and ds[0].reason == 'high_rigidity_residual'
    assert ds[1].observable and ds[2].reason == ds[3].reason == 'unmatched'
    for i in (0, 2, 3):
        assert not ds[i].observable and lifted.places[i].z == lifted.places[i].sigma_z == 0


@pytest.mark.parametrize('angle', [0, .01])
def test_orbit_degenerate(angle):
    a, b, match = orbit(CLOUD, angle)
    lifted, ds, _ = d.orbit_depth(a, b, match, (0, 0), (0, angle))
    assert lifted == a and all(not z.observable and z.reason == 'low_sin_angle' for z in ds)


def test_orbit_two_axes():
    first, second = project(CLOUD, 45, 30), project(CLOUD, 66, 63)
    a, b = places(64+first[:, :2]), places(64+second[:, :2])
    _, ds, meta = d.orbit_depth(a, b, align(a, b), '045-030', '066-063')
    assert abs(meta['R'][1][2]) > .01
    assert all(z.observable and z.rigidity_err < 1e-12 for z in ds)
    np.testing.assert_allclose([z.z for z in ds], first[:, 2], atol=1e-12, rtol=0)
