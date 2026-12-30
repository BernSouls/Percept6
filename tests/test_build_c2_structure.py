"""Focused checks for structural edge coexistence and motif coverage."""
from types import SimpleNamespace

import numpy as np
import pytest

import mechanisms.channels_placemap.continuity as CT
import mechanisms.contracts.contracts as C
import mechanisms.similarity_scoring.motifs as M
from mechanisms.channels_placemap.placemap_readouts import _readouts_for


def test_structure_relations_coexist_and_cover_middle_gap():
    z = np.zeros((2, C.READOUT_DIMS['STRUCTURE']))
    edges = []
    CT._emit_structure(edges, 0, 1, 0.2, 0.0, 0.4,
                       [0.5, 0.51], [-0.1, 0.1], z)
    assert {e[3] for e in edges} >= {'bilateral_symmetry', 'radial_layout', 'adjacency'}
    edges.clear()
    CT._emit_structure(edges, 0, 1, 0.7, 0.0, 0.4,
                       [0.25, 0.8], [0.0, 1.3], z)
    assert {e[3] for e in edges} == {'part_offset'}


def test_motif_score_counts_distinct_query_centers(monkeypatch):
    monkeypatch.setattr(M, 'motif_similarity', lambda q, c, _: float(q.key == c.key))
    a = SimpleNamespace(key=('a',), center_id='one')
    b = SimpleNamespace(key=('b',), center_id='two')
    model = M.MotifModel({a.key: 1.0, b.key: 1.0})
    assert model.match_score([a, a, b], [a]) == pytest.approx(0.5)
    assert model.match_score([a, a, b], [a, b]) == pytest.approx(1.0)


def test_canonical_readout_quarter_turn():
    import mechanisms.channels_placemap.placemap as PM

    xy = np.array([30.0, 24.0])
    centroid = np.array([24.0, 24.0])
    points = xy + np.array([[2., 0.], [1., 2.], [-3., 1.], [0., -2.]])
    flat = np.zeros((49, 49))
    graph = SimpleNamespace(sigs={})

    def read(x, ps, theta, axis):
        place = C.Place('p', 'v', 'o', 'sample', tuple(x), tuple(centroid),
                        40., theta, .15, theta, 0., 1, 8.)
        return np.array(_readouts_for(
            place=place, grey=flat, grad_mag=flat, L=flat, A=flat, B=flat,
            act_map=flat, g=graph, gids=list(range(len(ps))), nodes=[],
            graph_pts=ps, dense_pts=np.empty((0, 2)), support_r=8.,
            structure_mode='canonical_moments', canonical_orientation=axis).structure)

    rotation = np.array([[0., -1.], [1., 0.]])
    rotate = lambda ps: (ps - centroid) @ rotation.T + centroid
    base = read(xy, points, 0., .3)
    turned = read(rotate(xy), rotate(points), np.pi / 2, .3 - np.pi / 2)
    np.testing.assert_allclose(base[[1, 2, 5, 6]], turned[[1, 2, 5, 6]])
    assert not np.allclose(base[5:7], read(xy, points[:1], 0., .3)[5:7])


def test_explicit_query_weights_change_fusion_not_channel_scores():
    from dataclasses import replace
    import mechanisms.similarity_scoring.correspondence as COR
    import mechanisms.similarity_scoring.query_weighting as QW
    from test_build_b3_wiring_eval import _coords, _map, _reads

    coords = _coords()
    a = _map('q', 'q', coords, [_reads(f'q:p{i:03}') for i in range(len(coords))])
    delta = C.READOUT_SCALES['COLOUR'][0] * np.sqrt(
        -np.log(.75) * C.READOUT_TEMPERATURE['COLOUR'])
    reads = [_reads(f'b:p{i:03}') for i in range(len(coords))]
    reads = [replace(r, colour=tuple(x + delta * s / C.READOUT_SCALES['COLOUR'][0]
                                      for x, s in zip(r.colour, C.READOUT_SCALES['COLOUR'])))
             for r in reads]
    b = _map('b', 'b', coords, reads)
    q = QW.query_self_weights(a, None)
    scores = []
    for w in (.5, 1.5):
        weights = {ch: 1. for ch in C.CHANNELS}
        weights.update(COLOUR=w, BOUNDARY=.5)
        result = COR.match_pair(a, b, query_self=replace(q, channel_weights=weights),
                                coverage_mode='separate', vsim_mode='fixed')
        assert result['query_weights']['channel_weights']['COLOUR'] == w
        scores.append(result['scores'])
    assert scores[0]['by_channel']['BOUNDARY'] == pytest.approx(1.)
    for s in scores:
        assert s['by_channel']['COLOUR'] == pytest.approx(.75)
    assert scores[0]['combined'] > scores[1]['combined']
