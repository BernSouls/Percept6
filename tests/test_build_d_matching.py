"""Proposal protection and center pairing are independent of raw evidence."""
from types import SimpleNamespace

import numpy as np
import pytest

from matching.m70 import correspondence as COR, motifs as M


def test_proposals_trim_one_channel_without_changing_evidence():
    scores = np.array([.8, .8, .001, .8]).reshape(4, 1, 1)
    original = scores.copy()
    joint = np.prod(scores, axis=0) ** .25
    assert COR._proposal_matrix(scores, joint, 'joint') is joint
    assert COR._proposal_matrix(scores, joint, 'trimmed')[0, 0] == pytest.approx(.8)
    np.testing.assert_array_equal(scores, original)


def test_motifs_require_the_correct_shared_pair(monkeypatch):
    monkeypatch.setattr(M, 'motif_similarity', lambda q, c, _: float(q.key == c.key))
    a = SimpleNamespace(key=('a',), center_id='qa')
    b = SimpleNamespace(key=('b',), center_id='qb')
    x = SimpleNamespace(key=('a',), center_id='x')
    y = SimpleNamespace(key=('b',), center_id='y')
    model = M.MotifModel({a.key: 1., b.key: 1.})
    assert model.match_score([a, b], [x, y], pair_map={'qa': 'y', 'qb': 'x'}) == 0.
    assert model.match_score([a, b], [x, y], pair_map={'qa': 'x'}) == .5
    assert model.match_score([a, b], [x, y], pair_map={'qa': 'x', 'qb': 'y'}) == 1.
