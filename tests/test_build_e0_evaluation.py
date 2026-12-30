"""Expanded benchmark protocol without constructing hundreds of view graphs."""
from PIL import Image
import pytest

import mechanisms.diagnostics_eval.evaluation as EV


def test_expanded_eth80_excludes_maps_and_freezes_fit(tmp_path, monkeypatch):
    store = tmp_path / 'eth'
    for category in range(1, 9):
        for obj in range(1, 11):
            folder = store / str(category) / str(obj)
            folder.mkdir(parents=True)
            for name in ('000-000', '090-022'):
                Image.new('RGB', (4, 4)).save(folder / f'object-{name}.png')
        maps = store / str(category) / 'maps' / '1'
        maps.mkdir(parents=True)
        Image.new('L', (4, 4)).save(maps / 'mask.png')
    monkeypatch.setattr(EV, 'find_eth80', lambda: store)
    monkeypatch.setattr(EV, '_build_vg', lambda *args: args[1:3])
    bench = EV.build_eth80_views(tmp_path / 'out', size=16, expanded=True)
    assert bench['fit_ids'] == [f'eth_{c}_1' for c in range(1, 9)]
    assert len(bench['confirm_ids']) == 72
    assert not set(bench['fit_ids']) & set(bench['confirm_ids'])
    assert all(set(v) == {'base', 'rot90', 'warm', 'clutter'}
               for v in bench['views']['confirm'].values())
    pairs = EV._balanced_distractors(bench['confirm_ids'])
    assert len(set(a for a, _ in pairs.values())) == 72
    assert all(q != a and q.split('_')[1] == a.split('_')[1] != b.split('_')[1]
               for q, (a, b) in pairs.items())


def test_auc_and_means_omit_abstentions_and_give_ties_half_credit():
    result = EV._score_summary([.75, None], [.25, .75, None], [True, False], .05)
    assert result['roc_auc'] == .75
    assert result['positive_mean'] == .75
    assert result['negative_mean'] == .5
    assert result['abstain_pos'] == result['abstain_neg'] == 1
    assert result['top1_accuracy'] == .5
    assert result['ms_per_pair'] == pytest.approx(10)
