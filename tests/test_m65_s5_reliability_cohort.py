"""M65 / STAGE 5 -- unit pinning for the Step 1 reliability factor and the cohort gate.

What is pinned (Stage 5 math is NOT changed by these tests; they only lock it):

  * `MATCH_S5_CHANNEL_RELIABILITY` OFF is Stage 4 bit-for-bit: every PRESENT channel has
    reliability 1.0, absent channels have 0.0 (and stay out of `utilities`);
  * ON: `r_c = max(floor, positive_evidence(s_c, mu_c) ** alpha)` for a present channel;
    a present channel at/below its null has positive evidence 0.0 and therefore reliability
    == floor (kept > 0 so it stays in the fused denominators); an ABSENT channel stays 0.0;
  * alpha / floor constants are read from the parameter table at call time
    (`channel_reliability_params`), default alpha 0.5, floor 0.05;
  * `MATCH_COHORT_SIGNAL_GATE` / `MATCH_COHORT_SHRINK_FLOOR` are read by `cohort_refuse`
    (`cohort_gate_params`, defaults 0.25 / 0.20): a cohort whose channel max utility sits
    below the signal gate gets the normalized priors (spread 0.0); above the gate the channel's
    spread enters the weights; the parameters move the result exactly as `cohort_score` says.
"""
from __future__ import annotations

import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402
import matching.channel_graphs as CG                                         # noqa: E402
from matching import channel_fusion as CF                                    # noqa: E402


@pytest.fixture(autouse=True)
def _restore():
    names = ("MATCH_S5_CHANNEL_RELIABILITY", "MATCH_S5_CHANNEL_RELIABILITY_ALPHA",
             "MATCH_S5_CHANNEL_RELIABILITY_FLOOR", "MATCH_COHORT_CONTRAST",
             "MATCH_COHORT_SIGNAL_GATE", "MATCH_COHORT_SHRINK_FLOOR",
             "MATCH_S6_COHORT_LIVE", "MATCH_S6_COHORT_RAW_EVIDENCE",
             "MATCH_MULTIVIEW")
    old = {n: getattr(P, n) for n in names}
    try:
        yield
    finally:
        for n, v in old.items():
            setattr(P, n, v)


def _res(score, n=3, present=True):
    return {"score": score, "preclip": score, "n_a": n, "n_b": n, "present": present}


def _results(scores=None, nulls=0.2):
    scores = scores or {}
    out = {}
    for ch in CG.CHANNELS:
        if ch in scores and scores[ch] is None:
            out[ch] = _res(None, n=0, present=False)
        elif ch in scores:
            out[ch] = _res(scores[ch])
        else:
            out[ch] = _res(0.0)
    return out


NULLS = {c: 0.2 for c in CG.CHANNELS}


# ---------------------------------------------------------------------------------------------
# MATCH_S5_CHANNEL_RELIABILITY
# ---------------------------------------------------------------------------------------------
def test_reliability_defaults_are_off_and_documented_constants():
    assert P.MATCH_S5_CHANNEL_RELIABILITY is False
    assert float(P.MATCH_S5_CHANNEL_RELIABILITY_ALPHA) == 0.5
    assert float(P.MATCH_S5_CHANNEL_RELIABILITY_FLOOR) == 0.05
    assert CG.channel_reliability_enabled() is False
    assert CG.channel_reliability_params() == {"alpha": 0.5, "floor": 0.05}


def test_reliability_off_is_stage4_bit_identity():
    """OFF: present -> 1.0, absent -> 0.0, score == the equal-weight Stage 4 fusion."""
    P.MATCH_S5_CHANNEL_RELIABILITY = False
    res = _results({"BOUNDARY": 0.5, "COLOUR": None, "SURFACE": 0.4, "STRUCTURE": 0.3})
    on_out = CG.fused_pair_score(res, nulls=NULLS, raw_nulls=NULLS)
    assert on_out["reliabilities"] == {"BOUNDARY": 1.0, "COLOUR": 0.0,
                                       "SURFACE": 1.0, "STRUCTURE": 1.0}
    assert "COLOUR" not in on_out["utilities"]
    # the equal-weight reference: channel_fusion.pair_score with the same 1.0/0.0 reliabilities
    ref = CF.pair_score(
        {"BOUNDARY": 0.5, "COLOUR": 0.0, "SURFACE": 0.4, "STRUCTURE": 0.3}, NULLS,
        {"BOUNDARY": 1.0, "COLOUR": 0.0, "SURFACE": 1.0, "STRUCTURE": 1.0},
        preclip_scores={"BOUNDARY": 0.5, "COLOUR": 0.0, "SURFACE": 0.4, "STRUCTURE": 0.3},
        raw_nulls=NULLS, weights={c: 1.0 for c in CG.CHANNELS},
        beta=float(P.MATCH_CHANNEL_FUSION_BETA), lam=float(P.MATCH_CHANNEL_FUSION_LAMBDA),
        p=float(P.MATCH_CHANNEL_FUSION_P))
    assert on_out["score"] == pytest.approx(ref["score"], abs=1e-15)
    assert on_out["utilities"]["BOUNDARY"] == pytest.approx(1.0 * (0.5 - 0.2) / 0.8)


def test_reliability_on_is_positive_evidence_power_alpha_floored():
    """ON: r_c == max(floor, ev**alpha) for a present channel; absent stays 0.0."""
    P.MATCH_S5_CHANNEL_RELIABILITY = True
    P.MATCH_S5_CHANNEL_RELIABILITY_ALPHA = 0.5
    P.MATCH_S5_CHANNEL_RELIABILITY_FLOOR = 0.05
    res = _results({"BOUNDARY": 0.6, "COLOUR": None, "SURFACE": 0.25, "STRUCTURE": 0.2})
    out = CG.fused_pair_score(res, nulls=NULLS, raw_nulls=NULLS)
    rel = out["reliabilities"]
    # ev = (s - mu)/(1 - mu)
    ev_b = CF.positive_evidence(0.6, 0.2)
    ev_c = CF.positive_evidence(0.25, 0.2)
    assert rel["COLOUR"] == 0.0                      # absent
    assert rel["BOUNDARY"] == pytest.approx(max(0.05, ev_b ** 0.5), abs=1e-15)
    assert rel["SURFACE"] == pytest.approx(max(0.05, ev_c ** 0.5), abs=1e-15)
    # a present channel AT its null has ev == 0.0: reliability is the FLOOR, never 0.0
    assert rel["STRUCTURE"] == pytest.approx(0.05, abs=1e-15)
    assert rel["STRUCTURE"] > 0.0
    assert "STRUCTURE" in out["utilities"]
    # and its utility is floor * 0 == 0
    assert out["utilities"]["STRUCTURE"] == 0.0


def test_reliability_floor_and_alpha_are_read_from_the_parameter_table():
    P.MATCH_S5_CHANNEL_RELIABILITY = True
    res = _results({"BOUNDARY": 0.6})
    P.MATCH_S5_CHANNEL_RELIABILITY_ALPHA = 1.0
    P.MATCH_S5_CHANNEL_RELIABILITY_FLOOR = 0.30
    r1 = CG.fused_pair_score(res, nulls=NULLS, raw_nulls=NULLS)["reliabilities"]["BOUNDARY"]
    ev = CF.positive_evidence(0.6, 0.2)
    assert r1 == pytest.approx(max(0.30, ev ** 1.0), abs=1e-15)
    # floor clamps a weak channel hard
    P.MATCH_S5_CHANNEL_RELIABILITY_FLOOR = 0.90
    r2 = CG.fused_pair_score(res, nulls=NULLS, raw_nulls=NULLS)["reliabilities"]["BOUNDARY"]
    assert r2 == pytest.approx(0.90, abs=1e-15)


def test_reliability_on_changes_the_fused_score_from_off():
    res = _results({"BOUNDARY": 0.9, "SURFACE": 0.25, "STRUCTURE": 0.21, "COLOUR": 0.21})
    P.MATCH_S5_CHANNEL_RELIABILITY = False
    off = CG.fused_pair_score(res, nulls=NULLS, raw_nulls=NULLS)["score"]
    P.MATCH_S5_CHANNEL_RELIABILITY = True
    on = CG.fused_pair_score(res, nulls=NULLS, raw_nulls=NULLS)["score"]
    assert on != off
    assert 0.0 <= on <= 1.0


# ---------------------------------------------------------------------------------------------
# MATCH_COHORT_SIGNAL_GATE / MATCH_COHORT_SHRINK_FLOOR
# ---------------------------------------------------------------------------------------------
def test_cohort_gate_defaults_are_stage4_values():
    assert float(P.MATCH_COHORT_SIGNAL_GATE) == 0.25
    assert float(P.MATCH_COHORT_SHRINK_FLOOR) == 0.20
    assert CG.cohort_gate_params() == {"signal_gate": 0.25, "shrink_floor": 0.20}
    assert CG.cohort_contrast_enabled() is False


def _gallery(util_surface):
    """Four candidates of one query: SURFACE utilities `util_surface` (dict cand -> util)."""
    out = []
    for k, v in util_surface.items():
        f = CF.pair_score({"SURFACE": 0.2 + 0.8 * v}, {"SURFACE": 0.2},
                          {c: (1.0 if c == "SURFACE" else 0.0) for c in CG.CHANNELS},
                          preclip_scores={"SURFACE": 0.2 + 0.8 * v}, raw_nulls={"SURFACE": 0.2},
                          weights={c: 1.0 for c in CG.CHANNELS})
        out.append({"fused": f})
    return out


def test_cohort_gate_shuts_below_gate_and_reweights_above_it():
    """The signal gate is read from the parameter table by `cohort_refuse`."""
    P.MATCH_COHORT_CONTRAST = True
    low = _gallery({"a": 0.02, "b": 0.03, "c": 0.04, "d": 0.05})
    high = _gallery({"a": 0.05, "b": 0.10, "c": 0.50, "d": 0.90})
    P.MATCH_COHORT_SIGNAL_GATE = 0.10
    P.MATCH_COHORT_SHRINK_FLOOR = 0.05
    out_low = CG.cohort_refuse(low)
    out_high = CG.cohort_refuse(high)
    assert out_low["applied"] is True
    assert out_low["spread"]["SURFACE"] == 0.0        # every utility below the gate
    assert out_high["spread"]["SURFACE"] > 0.0
    # the gate is a threshold on the COHORT MAX utility: moving it above the max shuts it
    P.MATCH_COHORT_SIGNAL_GATE = 0.95
    out_high_shut = CG.cohort_refuse(high)
    assert out_high_shut["spread"]["SURFACE"] == 0.0
    assert out_high_shut["weights"]["SURFACE"] == pytest.approx(1.0)


def test_cohort_shrink_floor_moves_the_weights():
    P.MATCH_COHORT_CONTRAST = True
    P.MATCH_COHORT_SIGNAL_GATE = 0.10
    g = _gallery({"a": 0.05, "b": 0.15, "c": 0.55, "d": 0.95})
    # with ONE active channel the normalized weight is always 1.0 -- the floor is invisible
    P.MATCH_COHORT_SHRINK_FLOOR = 0.05
    assert CG.cohort_refuse(g)["weights"] == {"SURFACE": 1.0}
    P.MATCH_COHORT_SHRINK_FLOOR = 0.80
    assert CG.cohort_refuse(g)["weights"] == {"SURFACE": 1.0}
    # with TWO active channels the floor shifts weight toward the priors: `cohort_refuse`
    # passes `cohort_gate_params()` straight through to `channel_fusion.cohort_weights`.
    gallery = [{"fused": {"utilities": {"SURFACE": 0.05, "COLOUR": 0.05},
                          "reliabilities": {"SURFACE": 1.0, "COLOUR": 1.0}}},
               {"fused": {"utilities": {"SURFACE": 0.50, "COLOUR": 0.05},
                          "reliabilities": {"SURFACE": 1.0, "COLOUR": 1.0}}}]
    P.MATCH_COHORT_SHRINK_FLOOR = 0.05
    lo = CG.cohort_refuse(gallery)
    P.MATCH_COHORT_SHRINK_FLOOR = 0.80
    hi = CG.cohort_refuse(gallery)
    assert lo["weights"]["SURFACE"] > hi["weights"]["SURFACE"]
    assert lo["spread"]["COLOUR"] == 0.0 and hi["spread"]["COLOUR"] == 0.0
    assert lo["weights"]["SURFACE"] + lo["weights"]["COLOUR"] == pytest.approx(1.0)
    assert hi["weights"]["SURFACE"] + hi["weights"]["COLOUR"] == pytest.approx(1.0)
    # reference from channel_fusion directly, same gate/floor values
    priors = {c: 1.0 for c in CG.CHANNELS}
    g2 = [dict(c["fused"]) for c in gallery]
    ref = CF.cohort_weights(g2, priors, signal_gate=0.10, shrink_floor=0.80)
    assert hi["weights"]["SURFACE"] == pytest.approx(ref["weights"]["SURFACE"], abs=1e-15)


def test_s6_cohort_uses_raw_positive_evidence_for_spread():
    """Stage 6 cohort reads raw e+, not the reliability-compressed r*e+ utility."""
    P.MATCH_COHORT_CONTRAST = False
    P.MATCH_S6_COHORT_LIVE = True
    P.MATCH_S6_COHORT_RAW_EVIDENCE = True
    P.MATCH_COHORT_SIGNAL_GATE = 0.10
    P.MATCH_COHORT_SHRINK_FLOOR = 0.05
    rows = _gallery({"a": 0.10, "b": 0.20, "c": 0.60, "d": 0.90})
    for row in rows:
        f = row["fused"]
        f["reliabilities"]["SURFACE"] = 0.05
        f["utilities"] = {"SURFACE": 0.05 * f["raw_utilities"]["SURFACE"]}
    out = CG.cohort_refuse(rows)
    assert out["applied"] is True
    assert out["spread"]["SURFACE"] > 0.10


def test_s6_live_cohort_is_applied_once_after_multiview_best_selection(monkeypatch):
    P.MATCH_COHORT_CONTRAST = False
    P.MATCH_S6_COHORT_LIVE = True
    P.MATCH_S6_COHORT_RAW_EVIDENCE = True
    P.MATCH_MULTIVIEW = True
    calls = []
    def fake_mv(_qg, _qs, _qi, views, **_kwargs):
        idx = int(views[0][0])
        fused = {"score": 0.6 + idx * .01,
                 "utilities": {"SURFACE": 0.05 * (idx + 1)},
                 "raw_utilities": {"SURFACE": .2 + .2 * idx},
                 "reliabilities": {"SURFACE": 1.0}}
        recs = [{"fused": fused}, {"fused": {**fused, "score": fused["score"] - .1}}]
        return {"score": fused["score"], "view_index": 0, "views": recs}
    monkeypatch.setattr(CG, "multiview_pair_score", fake_mv)
    gallery = [[(0, None, None), (1, None, None)], [(2, None, None), (3, None, None)]]
    out = CG.multiview_cohort_score(None, None, None, gallery,
                                    priors={c: 1.0 for c in CG.CHANNELS})
    assert len(out["objects"]) == 2 and out["cohort"]["applied"] is True
    assert out["cohort"]["spread"]["SURFACE"] > 0.0
    assert [o["view_index"] for o in out["objects"]] == [0, 0]
    assert len(out["cohort"]["scores"]) == 2


def test_cohort_refuse_off_does_not_touch_scores():
    P.MATCH_COHORT_CONTRAST = False
    res = _results({"BOUNDARY": 0.5, "SURFACE": 0.4})
    f = CG.fused_pair_score(res, nulls=NULLS, raw_nulls=NULLS)
    out = CG.cohort_refuse([{"fused": f}, {"fused": f}])
    assert out["applied"] is False
    assert all(s["score"] == pytest.approx(f["score"]) for s in out["scores"])
    assert out["weights"] == {c: 1.0 for c in CG.CHANNELS}
