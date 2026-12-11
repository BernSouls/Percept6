"""M63 / D10 -- keep_zero MUST differ from off when abstentions exist.

Old bug: objective.py set `_keep_terms = list(terms)`, so score_keep_zero == score_off on every
row by construction. keep_zero is defined as: abstained nodes/edges earn ZERO credit, the
DENOMINATOR stays FULL, nothing is deleted.  This test scores one real CONFIRM pair (known to
produce abstentions) under charge="off" and charge="keep_zero" and requires keep_zero != off
whenever there are abstentions. It FAILS on the old code (keep_zero always == off).
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

from m62_harness import M62Harness
import m58_labels as LB

CORPUS = ROOT / "data" / "ETH-80-master"
#: a real CONFIRM pair known to produce abstentions (from m62_m5_confirm.json row 0)
Q_OBJ, Q_VIEW = "apple/10", "066-063"
C_OBJ, C_VIEW = "apple/10", "090-045"


def _paths():
    qp = LB.image_path(CORPUS, Q_OBJ, view=Q_VIEW)
    cp = LB.image_path(CORPUS, C_OBJ, view=C_VIEW)
    return qp, cp


def test_keep_zero_differs_from_off_when_abstentions_exist():
    qp, cp = _paths()
    h_off = M62Harness(matcher="on", charge="off")
    r_off = h_off.score_pair(qp, cp)
    h_kz = M62Harness(matcher="on", charge="keep_zero")
    r_kz = h_kz.score_pair(qp, cp)
    assert "error" not in r_off and "error" not in r_kz, (r_off.get("error"), r_kz.get("error"))
    off = r_off.get("score_off")
    de = r_off.get("score_delete")
    kz = r_kz.get("score_keep_zero")
    #: this pair MUST have abstentions (score_delete != score_off); if not, the test is vacuous
    assert off is not None and de is not None and abs(off - de) > 1e-9, (
        "pair produced no abstentions; test would be vacuous (off=%r delete=%r)" % (off, de))
    assert kz is not None, "keep_zero score missing"
    assert abs(kz - off) > 1e-9, (
        "keep_zero == off by construction (D10 bug): off=%r keep_zero=%r" % (off, kz))


def test_abstained_counts_recorded():
    """[D3] the harness MUST record the abstained counts, not None."""
    qp, cp = _paths()
    h = M62Harness(matcher="on", charge="off")
    r = h.score_pair(qp, cp)
    assert "error" not in r, r.get("error")
    #: with abstentions present, abstained (nodes) must be a positive int, not None
    assert r.get("abstained") is not None, "abstained count is None (D3: wrong key read)"
    assert r.get("abstained_kept") is not None, "abstained_kept count is None"
