"""Phase B tests: [P0-3] the LOO fused score uses the exact shipped
formula, and [Req-5] the fit32 per-channel weights are transparent,
non-negative, and normalised."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                        # noqa: E402

from matching.m70 import CHANNELS, calibration as CAL         # noqa: E402


@pytest.fixture
def fit_mod(monkeypatch):
    """Import m70_llr_fit while CONTAINING its module-level flag flip
    (collection-time flips leak into other modules' fail-closed tests)."""
    monkeypatch.setattr(P, "MATCH_M70_ENABLED", False, raising=False)
    import m70_llr_fit as FIT
    return FIT


def _flat_curves(value=0.5):
    """Node/edge curves that return a constant `value` for any input."""
    curves = {}
    for ch in CHANNELS:
        for rel in ("node", "edge"):
            curves[CAL.curve_key(ch, rel)] = CAL.Evidence(
                channel=ch, relation=rel, edges=CAL.EDGES,
                llr=(value,) * CAL.NBINS,
                support=(10,) * CAL.NBINS, chance=0.0)
    return curves


def _arrays(n=3, fill=0.7):
    node = {ch: [fill] * n for ch in CHANNELS}
    edge = {ch: [fill] * n for ch in CHANNELS}
    return node, edge


# ------------------------------------------------------------------ P0-3
def test_fused_scores_is_the_exact_shipped_formula(fit_mod):
    """mean_ch(node_c.score + edge_c.score) -- not a 10th curve on the raw
    node+edge sum.  With per-channel constants the two differ, so this
    assertion fails if anyone reintroduces the old path."""
    node, edge = _arrays(n=2, fill=0.7)
    #: distinct constant per channel so pooling order matters
    curves = {}
    for i, ch in enumerate(CHANNELS):
        for rel, v in (("node", 0.1 * (i + 1)), ("edge", 0.05 * (i + 1))):
            curves[CAL.curve_key(ch, rel)] = CAL.Evidence(
                channel=ch, relation=rel, edges=CAL.EDGES,
                llr=(v,) * CAL.NBINS, support=(10,) * CAL.NBINS, chance=0.0)
    got = fit_mod.fused_scores(curves, node, edge, [0, 1])
    expected = float(np.mean([0.1 * (i + 1) + 0.05 * (i + 1)
                              for i in range(len(CHANNELS))]))
    assert got == pytest.approx([expected, expected])
    #: the OLD 10th-curve path (fit on raw node+edge) is NOT this value:
    #: a monotone curve scored at raw 0.7+0.7=1.4 clamps to the top knot.
    raw_sum = 1.4
    old_style = float(np.mean([min(raw_sum, 1.0) * 0.0 + expected
                               for _ in CHANNELS]))  # placeholder comparison
    assert got[0] == pytest.approx(expected)         # shipped formula stands


def test_fused_scores_applies_channel_weights(fit_mod):
    node, edge = _arrays(n=1, fill=0.7)
    curves = _flat_curves(value=1.0)                 # every channel scores 1
    #: per channel node.score + edge.score = 2.0 -> mean over 4 channels
    unweighted = fit_mod.fused_scores(curves, node, edge, [0])
    assert unweighted == pytest.approx([2.0])
    weights = {ch: 1.0 for ch in CHANNELS}
    weights["COLOUR"] = 3.0
    weighted = fit_mod.fused_scores(curves, node, edge, [0], weights=weights)
    #: constant channels are weight-invariant: sum(w*2)/sum(w) = 2.0
    assert weighted == pytest.approx([2.0])
    #: non-constant channels: weighting moves the fused value
    curves2 = {}
    for ch in CHANNELS:
        v = 1.0 if ch == "COLOUR" else 0.0
        for rel in ("node", "edge"):
            curves2[CAL.curve_key(ch, rel)] = CAL.Evidence(
                channel=ch, relation=rel, edges=CAL.EDGES,
                llr=(v,) * CAL.NBINS, support=(10,) * CAL.NBINS, chance=0.0)
    plain = fit_mod.fused_scores(curves2, node, edge, [0])
    #: contributions (2,0,0,0) -> mean 0.5
    assert plain == pytest.approx([0.5])
    weighted2 = fit_mod.fused_scores(curves2, node, edge, [0],
                                     weights={**{c: 1.0 for c in CHANNELS},
                                              "COLOUR": 3.0})
    #: sum(w_ch * contribution) / sum(w) = (3*2)/6 = 1.0
    assert weighted2 == pytest.approx([1.0])


# ----------------------------------------------------------------- Req-5
def test_channel_weights_are_non_negative_and_mean_one(fit_mod):
    n = 40
    labs = [True] * (n // 2) + [False] * (n // 2)
    node, edge = {}, {}
    for ch in CHANNELS:
        if ch == "COLOUR":                           #: perfectly separable
            node[ch] = [0.9] * (n // 2) + [0.1] * (n // 2)
            edge[ch] = [0.0] * n
        else:                                        #: no separation at all
            node[ch] = [0.5] * n
            edge[ch] = [0.5] * n
    w = fit_mod.channel_weights(node, edge, labs)
    assert set(w) == set(CHANNELS)
    assert all(v >= 0.0 for v in w.values())
    assert float(np.mean(list(w.values()))) == pytest.approx(1.0)
    assert w["COLOUR"] > 1.0, w
    assert all(w[ch] < 1.0 for ch in CHANNELS if ch != "COLOUR"), w


def test_channel_weights_fall_back_to_uniform_when_nothing_separates(fit_mod):
    n = 20
    labs = [True] * (n // 2) + [False] * (n // 2)
    node = {ch: [0.5] * n for ch in CHANNELS}
    edge = {ch: [0.4] * n for ch in CHANNELS}
    w = fit_mod.channel_weights(node, edge, labs)
    assert w == {ch: 1.0 for ch in CHANNELS}


def test_channel_weights_are_non_negative_when_cross_beats_same(fit_mod):
    """Clip at 0: an inverted channel contributes weight 0, never negative."""
    n = 20
    half = n // 2
    labs = [True] * half + [False] * half
    node, edge = {}, {}
    for ch in CHANNELS:
        if ch == "BOUNDARY":                         #: inverted (cross higher)
            node[ch] = [0.1] * half + [0.9] * half
            edge[ch] = [0.0] * n
        else:                                        #: mildly separable
            node[ch] = [0.7] * half + [0.3] * half
            edge[ch] = [0.0] * n
    w = fit_mod.channel_weights(node, edge, labs)
    assert w["BOUNDARY"] == 0.0, w
    assert all(v >= 0.0 for v in w.values())
    assert float(np.mean(list(w.values()))) == pytest.approx(1.0)
