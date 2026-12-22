"""Focused checks for structural edge coexistence and motif coverage."""
from types import SimpleNamespace

import numpy as np
import pytest

from matching.m70 import continuity as CT, contracts as C, motifs as M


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
