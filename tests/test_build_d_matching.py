"""Proposal protection and center pairing are independent of raw evidence."""
from types import SimpleNamespace

import numpy as np
import pytest

import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.similarity_scoring.motifs as M
from mechanisms.similarity_scoring.correspondence_proposals import _proposal_matrix


def test_proposals_trim_one_channel_without_changing_evidence():
    scores = np.array([.8, .8, .001, .8]).reshape(4, 1, 1)
    original = scores.copy()
    joint = np.prod(scores, axis=0) ** .25
    assert _proposal_matrix(scores, joint, 'joint') is joint
    assert _proposal_matrix(scores, joint, 'trimmed')[0, 0] == pytest.approx(.8)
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


def test_evaluation_reports_abstentions_without_inventing_scores(monkeypatch):
    import mechanisms.diagnostics_eval.evaluation as EV

    ids = ('eth_1_a', 'eth_2_b')
    views = {oid: {'base': SimpleNamespace(places=oid, channels={})} for oid in ids}

    def match(q, c, **kwargs):
        if q != c:
            raise COR.NoCorrespondence('insufficient pose evidence')
        return {'scores': {'combined': .75}}

    monkeypatch.setattr(COR, 'match_pair', match)
    monkeypatch.setattr(EV, 'bag_score', lambda q, c, ch: float(q == c))
    res = EV.evaluate_confirm(None, None, views, ids,
                              arms={'control': ('base', None, None, 'joint', 'multiply')})
    m = res['m70']['control']
    assert m['n_neg'] == m['abstain_neg'] == 2
    assert m['negative_mean'] is None and m['margin'] is None
    assert m['positive_mean'] == .75 and m['top1_accuracy'] == 1.
    assert 'NA' in EV.format_table(res)
