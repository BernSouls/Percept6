"""End-to-end dry-run smoke for Pack 1 + read-only repo contracts.

Run from the repo root (``python -m pytest -q tests/test_m70_wiring_smoke.py``).
The M70 flag is enabled only inside this test process (monkeypatch) and
restored automatically; repo files are untouched.
"""
from pathlib import Path
from math import hypot
from types import SimpleNamespace as NS
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip('parameters')
from matching.m70 import CHANNELS, contracts, continuity, correspondence, retrieval  # noqa: E402
from matching.m70 import variable_similarity as vsim             # noqa: E402
from matching.m70 import attention_wiring as wa                  # noqa: E402
from matching.m70 import salience                                # noqa: E402


@pytest.fixture(autouse=True)
def m70_on(monkeypatch):
    params = pytest.importorskip('parameters')
    monkeypatch.setattr(params, 'MATCH_M70_ENABLED', True, raising=False)
    from matching.m70 import enabled
    assert enabled()


def _readout_rows(ids, seed=5):
    rng = np.random.default_rng(seed)
    cache = {}
    for pid in ids:
        cache[pid] = {ch: tuple(float(v) for v in rng.uniform(.05, .3, contracts.READOUT_DIMS[ch]))
                      for ch in CHANNELS}
    return cache


def _ro(pid, rows):
    return contracts.PlaceReadouts(pid, *(rows[pid][ch] for ch in CHANNELS))


def _pm(pts, ids, center, rows, view='000-000', extent=80.):
    places = tuple(contracts.Place(
        pid, view, 'obj', 'corner', tuple(map(float, pt)), tuple(center), extent,
        0., .3, 0., .1, 3, 8) for pid, pt in zip(ids, pts))
    readouts = tuple(_ro(pid, rows) for pid in ids)
    return contracts.PlaceMap(view, 'obj', tuple(center), extent, extent * .125,
                              places, readouts)


def _geoms(pm):
    kind = {'BOUNDARY': 'contour_collinear', 'COLOUR': 'colour_smooth',
            'SURFACE': 'texture_consistent', 'STRUCTURE': 'radial_layout'}
    anchors = {p.place_id: p.anchor for p in pm.places}
    ids = pm.place_ids
    out = {}
    for ch in CHANNELS:
        edges = []
        for i, a in enumerate(ids[:-1]):
            b = ids[i + 1]
            ax, ay = anchors[a]
            bx, by = anchors[b]
            dist = hypot(bx - ax, by - ay) / pm.extent
            bearing = (np.arctan2(by - ay, bx - ax) % (2 * np.pi)) % (2 * np.pi)
            edges.append(contracts.GeometryEdge(a, b, kind[ch], .8, float(bearing),
                                                float(dist), ()))
        out[ch] = contracts.ChannelGeometry(ch, pm.view_id, ids, tuple(edges))
    return out


def test_pack1_end_to_end_smoke():
    # Clutter image -> salience -> circles -> ROI.
    h, w = 110, 150
    y, x = np.indices((h, w), dtype=float)
    contrast = .25 * (np.indices((h, w)).sum(0) % 2) + .05
    contour = .1 * (np.cos(x * .2) * np.cos(y * .17) + 1.) + .05
    contrast[40:70, 60:90] = .9
    contour[40:70, 60:90] = .95
    smap = salience.build_salience_map(cue_layers=dict(contrast=contrast, contour=contour))
    circles = salience.propose_circles(smap)
    circle = circles[0]
    region = wa.circle_region(circle)
    assert region == tuple(circle.region) and region[2] > 0

    # Synthetic PlaceMaps near the circle center, affine relation.
    rng = np.random.default_rng(41)
    center = np.array([circle.center[0], circle.center[1]])
    pts = center + rng.uniform(-6, 6, size=(12, 2))
    ids = tuple(f'p{i:03d}' for i in range(12))
    rows = _readout_rows(ids)
    pm_a = _pm(pts, ids, center, rows, view='000-000')
    A = np.array([[.97, -.22], [.18, 1.03]])
    t = np.array([4.0, -2.5])
    pts_b = correspondence._warp(pts, A, t, center)
    pm_b = _pm(pts_b, ids, np.median(pts_b, axis=0), rows, view='045-000')
    geoms_a, geoms_b = _geoms(pm_a), _geoms(pm_b)

    geom = salience.circle_geometry(pm_a, circle, smap)
    assert geom.observable and geom.member_place_ids

    # coarse_gate + Stage-1 report wrapper.
    top, scores = wa.coarse_gate_with_circle(pm_a, [pm_b, pm_a], circle, top_m=1)
    assert len(scores) == 2 and top[0] in (0, 1)
    # coarse_gate uses global summary only above 64 candidates; direct report wraps both.
    stage1 = wa.stage1_with_report(pm_a, [pm_b], cand_objects=['obj'])
    assert stage1['top'].tolist() == [0]
    assert stage1['report']['metric'] == 'cosine_z'

    # match_pair + residual report (falls back cleanly to SharedAlignment).
    matched = wa.match_with_residual(
        pm_a, pm_b, circle=circle, geoms_a=geoms_a, geoms_b=geoms_b)
    alignment = matched['alignment']
    report = matched['residual']
    assert alignment.pairs and report['observable'] and report['reason'] == 'ok'
    # [M70 Pack 1 / WIRING_PLAN §1] match_pair NOW exports a_matrix/translation/
    # a_center, so match_with_residual takes the exact-affine path (raw A, any
    # shear kept) and the flag flips -- the plan pins the fallback as True
    # "until these keys exist".  The SharedAlignment fallback itself stays
    # pinned True in test_m70_pack1.py (exact vs legacy) and stress:319.
    assert matched['result']['a_matrix'].shape == (2, 2)
    assert np.asarray(matched['result']['translation']).shape == (2,)
    assert np.asarray(matched['result']['a_center']).shape == (2,)
    assert report['reconstructed_without_shear'] is False
    assert report['px']['max'] >= 0.

    # Real reliability_from_auc + query_weights.
    llrs = {f'obj{i}': {ch: float(i % 3 - 1) for ch in CHANNELS} for i in range(12)}
    qw = wa.query_weights_with_auc(
        llrs, loo_aucs={'BOUNDARY': .91, 'COLOUR': .72, 'SURFACE': .55, 'STRUCTURE': .84})
    assert qw.reason == 'ok' and abs(np.mean(list(qw.weights.values())) - 1) < 1e-9
    for ch in CHANNELS:
        assert .25 <= qw.weights[ch] <= 2.5

    # PlaceBundle3D, epipolar band, fused depths.
    ou = wa.optional_orbit_depth(pm_a, pm_b, alignment, '000-000', '045-000')
    depths = ou[1] if ou is not None else None
    bundles = wa.place_bundles(pm_a, depths, provenance=('smoke',),
                               source_views=('000-000', '045-000'))
    assert len(bundles) == len(pm_a.places) and bundles[0].as_readouts().place_id == 'p000'
    band = wa.epipolar_band(pm_a.places[0].anchor, pm_a, pm_b, '000-000', '045-000',
                            width_extent_frac=.15)
    assert band.band_half_width_px == pytest.approx(.15 * pm_a.extent)
    obs = [(f'aux:{i}', NS(place_id='p000', z=5. + .05 * i, sigma_z=1., observable=True,
                           reason='ok', rigidity_err=0.)) for i in range(3)]
    fused = wa.fuse_depths(obs, consistency_k=4.)
    assert fused.observable and fused.n_valid == 3

    # Bounded knob from real VariableSimilarity, including stack refusal.
    from matching.m70 import bounded_knobs
    vp = vsim.default_params()
    vp = vsim.VariableSimilarity(**{**vp.as_dict(), 'mode': 'structure_modulated',
                                    'structure_gain': .4})
    cue = bounded_knobs.SecondaryEvidence('SURFACE', .9, modulated=False)
    kd = wa.knob_from_vsim(.8, vp, modulated_channel='BOUNDARY',
                           secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                           secondary_threshold=.8)
    assert kd.accepted and kd.reason == 'verified_bounded_step' and .8 <= kd.scale <= 1.25
    # tau_min=0.8 lock even when the profile says min_scale=0.75.
    vp_wide = vsim.VariableSimilarity(**{**vp.as_dict(), 'min_scale': .75})
    low = wa.knob_from_vsim(0., vp_wide, modulated_channel='BOUNDARY',
                            secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                            secondary_threshold=.8)
    assert low.accepted and low.scale == pytest.approx(.8)
    overridden = wa.knob_from_vsim(0., vp_wide, modulated_channel='BOUNDARY',
                                   secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                                   secondary_threshold=.8, tau_min=.75)
    assert overridden.accepted and overridden.scale == pytest.approx(.75)
    modulated = wa.knob_from_vsim(.8, vp, modulated_channel='BOUNDARY',
                                  secondary_cue_channel='SURFACE',
                                  secondary_cue_score=bounded_knobs.SecondaryEvidence(
                                      'SURFACE', .9, modulated=True),
                                  secondary_threshold=.8)
    assert modulated.reason == 'modulated_secondary_cue' and not modulated.accepted
    assert wa.knob_from_vsim(.8, vp, modulated_channel='BOUNDARY',
                             secondary_cue_channel='SURFACE', secondary_cue_score=.9,
                             secondary_threshold=.8).reason == 'unverified_secondary_provenance'
    stacked = wa.knob_from_vsim(.8, vp, modulated_channel='BOUNDARY',
                                secondary_cue_channel='SURFACE', secondary_cue_score=cue,
                                secondary_threshold=.8, already_structure_modulated=True)
    assert not stacked.accepted and stacked.reason == 'already_structure_modulated'


def test_adapter_foveated_center_and_channel_mask(monkeypatch):
    rows = _readout_rows(('p0', 'p1', 'p2', 'p3', 'p4', 'p5'))
    pts = np.array([[0., 0.], [4., 0.], [0., 4.], [100., 100.], [140., 100.], [100., 140.]])
    ids = ('p0', 'p1', 'p2', 'p3', 'p4', 'p5')
    pm_a = _pm(pts, ids, (0., 0.), rows)
    region = (0., 0., 20.)
    inside = np.array([p.anchor for p in pm_a.places
                       if hypot(p.anchor[0], p.anchor[1]) <= 10.])
    expected_center = np.median(inside, axis=0)
    A = np.array([[1.0, .2], [-.1, .9]])
    t = np.array([3., -2.])
    pts_b = (pts - expected_center) @ A.T + t
    pm_b = _pm(pts_b, ids, tuple(np.median(pts_b, axis=0)), rows)
    pairs = tuple(zip(ids, ids))
    align = NS(pairs=pairs, rotation=0., scale_x=1., scale_y=1.,
               translation=tuple(t))
    monkeypatch.setattr(correspondence, 'match_pair',
                        lambda a, b, **kw: {'alignment': align, 'a_matrix': A,
                                            'translation': t})
    out = wa.match_with_residual(pm_a, pm_b, region=region)
    report = out['residual']
    assert report['observable'] and report['reason'] == 'ok'
    assert report['px']['max'] < 1e-9
    from matching.m70 import diagnostics as m70_diagnostics
    direct = m70_diagnostics.post_affine_residual_report(
        pm_a, pm_b, align, a_matrix=A, translation=t,
        source_center=tuple(expected_center))
    assert direct['px']['max'] < 1e-9
    full_mask = wa.place_bundles(pm_a, provenance=('smoke',))
    assert all(pin.observable_mask == (True,) * 4 for pin in full_mask)
    by_id = {pid: (False, True, True, True) for pid in ids}
    masked = wa.place_bundles(pm_a, provenance=('smoke',), channel_valid=by_id)
    assert all(pin.observable_mask == (False, True, True, True) for pin in masked)
    called = wa.place_bundles(
        pm_a, provenance=('smoke',),
        channel_valid=lambda p: {'BOUNDARY': p.place_id != 'p0', 'COLOUR': True,
                                 'SURFACE': True, 'STRUCTURE': p.place_id != 'p5'})
    assert called[0].observable_mask == (False, True, True, True)
    assert called[-1].observable_mask == (True, True, True, False)


def test_dorsal_geometry_edge_schema_matches_repo():
    from matching.m70 import dorsal
    from matching.m70 import contracts
    edge = dorsal.GeometryEdge('p', 'q', 'common_fate', .5, .2, .1)
    assert contracts.SCHEMA_EDGE == 'm70-geometry-edge-v2'
    assert dorsal.GeometryEdge.schema == contracts.SCHEMA_EDGE
    assert edge.to_dict()['schema'] == contracts.SCHEMA_EDGE
    assert dorsal.GeometryEdge.from_dict(edge.to_dict()) == edge


def test_optional_eth80_tiny_smoke():
    root = Path(__file__).resolve().parents[1] / 'data' / 'ETH-80-master'
    base = sorted(root.glob('*/*/*-000-000.png'))[:1] if root.is_dir() else []
    if not base:
        pytest.skip('ETH-80 corpus absent (read-only optional smoke)')
    path_a = base[0]
    path_b = path_a.with_name(path_a.name.replace('-000-000.png', '-045-000.png'))
    if not path_b.is_file():
        pytest.skip('000-000 / 045-000 pair absent')
    from matching.m70.frontend import load_fields
    from matching.m70 import placemap
    object_id = path_a.name.rsplit('-', 2)[0]
    pm_a = placemap.build_place_map(str(path_a), view_id='000-000', object_id=object_id)
    pm_b = placemap.build_place_map(str(path_b), view_id='045-000', object_id=object_id)
    img = load_fields(str(path_a)).image
    smap = salience.build_salience_map(img)
    circle = salience.propose_circles(smap)[0]
    geom = salience.circle_geometry(pm_a, circle, smap)
    shift = float(np.linalg.norm(np.subtract(geom.centroid, pm_a.centroid))) \
        if geom.observable else None
    geoms_a = continuity.build_channel_geometries(pm_a, str(path_a))
    geoms_b = continuity.build_channel_geometries(pm_b, str(path_b))
    matched = wa.match_with_residual(pm_a, pm_b, geoms_a=geoms_a, geoms_b=geoms_b)
    residual = matched['residual']
    print('REAL_ETH80_SMOKE', object_id, 'pairs', len(matched['alignment'].pairs),
          'circle_centroid_shift_px', None if shift is None else round(shift, 3),
          'residual_observable', residual.get('observable'),
          'residual_median_px', (round(residual['px']['median'], 3)
                                 if residual.get('observable') else None),
          'residual_max_px', (round(residual['px']['max'], 3)
                              if residual.get('observable') else None),
          'reconstructed_without_shear', residual.get('reconstructed_without_shear'))
    assert pm_a.places and pm_b.places
    assert residual.get('observable')
