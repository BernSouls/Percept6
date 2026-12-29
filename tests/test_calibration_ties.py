"""[1C.1] calibrated top-bin tie-breaking, un-curved fallback scores,
and size-balanced split assignment.

Top-bin ties: LLRCurve.score flat-clamps beyond the end knot
midpoints, so every raw agreement in the top region maps to the
same LLR.  Ranking metrics fed only those LLRs collapse (the Audit C
COLOUR post-curve TPR 0.0000 while raw -d/T TPR was high).  The fix:
tpr_at_fpr breaks score ties lexicographically on the normalized
raw distance -d/T_c (higher = closer), AtomsFit.score2 returns
(llr, -d/T_c) and gives un-curved sparse fallback forms the neutral
0.0 LLR instead of abstaining.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.atoms import fit_artifacts as FA          # noqa: E402
from matching.atoms import tracks                       # noqa: E402
from matching.atoms import v3_basis as V3               # noqa: E402
from matching.m70 import calibration as CAL             # noqa: E402


def test_tpr_at_fpr_lexicographic_tie_break():
    # 4 positives tied at the top-bin LLR with raw ties 4,3,2,1;
    # 100 negatives (1% FPR budget = 1 FP): 4 tied at top with weak
    # raw ties, 96 clearly below.
    pos = [1.0] * 4
    pos_tie = [4.0, 3.0, 2.0, 1.0]
    neg = [1.0] * 4 + [0.0] * 96
    neg_tie = [0.5] * 4 + [0.0] * 96
    # legacy score-only: threshold 1.0 admits 4 FPs > budget -> 0.
    assert FA.tpr_at_fpr(pos, neg) == 0.0
    # lexicographic: every pos tie (1..4) beats every neg tie (0.5)
    # at the tied score -> threshold (1.0, 1.0) admits 0 FPs, all TPs.
    assert FA.tpr_at_fpr(pos, neg, pos_tie=pos_tie,
                         neg_tie=neg_tie) == pytest.approx(1.0)
    # sharper: neg ties at 3.5 interleave the positives -> only the
    # (1.0, 4.0) threshold fits the 1% budget -> TPR exactly 1/4.
    neg_tie2 = [3.5] * 4 + [0.0] * 96
    assert FA.tpr_at_fpr(pos, neg, pos_tie=pos_tie,
                         neg_tie=neg_tie2) == pytest.approx(0.25)
    # mismatched tie inputs fail loud
    with pytest.raises(ValueError):
        FA.tpr_at_fpr(pos, neg, pos_tie=pos_tie)
    with pytest.raises(ValueError):
        FA.tpr_at_fpr(pos, neg, pos_tie=[0.0], neg_tie=neg_tie)
    # clean separation stays 1.0 with and without ties
    assert FA.tpr_at_fpr([2.0, 1.0], [0.0, -1.0]) == 1.0
    assert FA.tpr_at_fpr([2.0, 1.0], [0.0, -1.0],
                         pos_tie=[0.0, 0.0], neg_tie=[0.0, 0.0]) == 1.0


def _colour_block(vals):
    return V3.V3Block(vec=tuple(float(v) for v in vals), valid=True,
                      valid_mask=(True,) * len(vals), dir_valid=True,
                      coherence=0.9, chroma_mean=10.0)


def _artifact(curves):
    return FA.AtomsFit(
        basis_version=V3.BASIS_VERSION, mode="raw-only",
        global_mean={f: (0.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
        global_spread={f: (1.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
        temperature_v3={f: 1.5 for f in FA.FORMS},
        kernel_temperature={f: 0.7 for f in FA.FORMS},
        min_dims=dict(V3.MIN_DIMS),
        curves_raw=curves)


def test_atomsfit_un_curved_fallback_and_score2():
    _cd = V3.FORM_DIMS["COLOUR"]  # [1D.5] 8
    a = _colour_block([0.0] * _cd)
    b = _colour_block([0.3] * _cd)
    forms_a = {f: _colour_block([0.0] * V3.FORM_DIMS[f])
               if f == "COLOUR" else None for f in FA.FORMS}
    forms_b = {f: (_colour_block([0.3] * _cd) if f == "COLOUR" else None)
               for f in FA.FORMS}
    forms_a = {k: v for k, v in forms_a.items() if v is not None}
    forms_b = {k: v for k, v in forms_b.items() if v is not None}
    # un-curved (curve None): neutral 0.0 LLR + raw tie, NOT abstain
    art = _artifact({f: None for f in FA.FORMS})
    r = art.score2("COLOUR", forms_a, forms_b)
    assert r is not None and r[0] == 0.0 and r[1] < 0.0
    assert art.score("COLOUR", forms_a, forms_b) == 0.0
    # identical blocks: raw tie is 0 (d == 0), still scored
    r0 = art.score2("COLOUR", forms_a, forms_a)
    assert r0 == (0.0, 0.0)
    # curved: llr from the curve, raw = -d/T with the same d
    curve = CAL.LLRCurve(channel="COLOUR", relation="raw", chance=0.0,
                         edges=(0.0, 0.5, 1.0), llr=(-2.0, 1.0),
                         support=(10, 10))
    art2 = _artifact({f: (curve if f == "COLOUR" else None)
                      for f in FA.FORMS})
    r2 = art2.score2("COLOUR", forms_a, forms_b)
    _f, d = art2.form_distance("COLOUR", forms_a, forms_b)
    assert r2[0] == pytest.approx(
        float(curve.score(FA.sim_cal(d, 1.5))))
    assert r2[1] == pytest.approx(-d / 1.5)
    # distance abstention still abstains (invalid block)
    bad = V3.V3Block(vec=(0.0,) * _cd, valid=False,
                     valid_mask=(False,) * _cd, dir_valid=True,
                     coherence=0.0, chroma_mean=10.0)
    assert art.score2("COLOUR", {"COLOUR": bad}, forms_b) is None
    assert art.score("COLOUR", {"COLOUR": bad}, forms_b) is None


def test_llr_curve_score2_breaks_top_bin_ties():
    curve = CAL.LLRCurve(channel="COLOUR", relation="raw", chance=0.0,
                         edges=(0.0, 0.5, 1.0), llr=(-2.0, 1.0),
                         support=(10, 10))
    lo, hi = curve.score2(0.8), curve.score2(0.95)
    # both in the flat top region: same LLR, raw value separates
    assert lo[0] == hi[0]
    assert hi[1] > lo[1]
    _neu = CAL.LLRCurve.neutral("COLOUR", "coverage")
    prof = CAL.CalibratedLLRProfile(channels={"COLOUR": curve},
                                    coverage=_neu, dustbin=_neu)
    assert prof.channel_llr("COLOUR", 0.9) == pytest.approx(lo[0])
    assert prof.channel_llr2("COLOUR", 0.95)[1] == pytest.approx(0.95)
    # zero-signal contract untouched: no curve -> exactly 0.0
    assert prof.channel_llr("SURFACE", 0.9) == 0.0


def test_assign_splits_size_balanced():
    metas = [("cat1", "cat1"), ("cat3", "cat3"), ("cat5", "cat5")]
    sizes = {"cat1": 22229, "cat3": 38126, "cat5": 4377}
    m = tracks.assign_splits(metas, sizes=sizes)
    # every split populated (no single-clip FIT strand), largest
    # group lands in fit by the greedy order
    assert set(m.values()) == {"fit", "dev", "test"}
    assert m["cat3"] == "fit"
    # smoke groups never reach test even under balancing
    m2 = tracks.assign_splits(metas, smoke_sessions={"cat5"},
                              sizes=sizes)
    assert m2["cat5"] in ("fit", "dev")
    assert set(m2.values()) == {"fit", "dev", "test"}
    # default (sizes=None) hash behaviour unchanged (pinned suite
    # covers stability; here just group isolation)
    m3 = tracks.assign_splits(metas)
    assert set(m3) == {"cat1", "cat3", "cat5"}


def test_tpr_at_fpr_heavy_ties_fast_and_exact():
    # [S2.2-10] one giant tie group (200k pos / 200k neg at a single
    # score, distinct ties): the sorted-searchsorted path is exact
    # and fast; the former per-threshold np.sum scans were
    # quadratic in the tie-group size.
    import time
    from matching.atoms import fit_artifacts as FA
    n = 200000
    rng = np.random.default_rng(7)
    pos = np.full(n, 1.0)
    neg = np.full(n, 1.0)
    pt = rng.permutation(n).astype(float)
    nt = np.arange(n, dtype=float)
    t0 = time.perf_counter()
    v = FA.tpr_at_fpr(pos, neg, fpr=0.01, pos_tie=pt, neg_tie=nt)
    dt = time.perf_counter() - t0
    # budget 2000 fp: best threshold admits neg ties >= n-2000
    # (2000 fp) and pos ties >= n-2000 (2000 tp) -> 2000/200000
    assert v == pytest.approx(2000 / 200000, rel=1e-9), v
    assert dt < 3.0, dt
