"""[M66 audit fix 3 / plan 2.1] pin `m66_s6_dev._finalise`'s live cohort.

Two properties matter and both were bug-prone:
  1. the PARENT process must apply the arm flags before calling `cohort_refuse`
     (otherwise `MATCH_S6_COHORT_RAW_EVIDENCE` is off and the harness silently
     scores the compressed Stage-5 analytic cohort instead of the S6 RAW path);
  2. `final_score` is produced once per complete group, and a `nocohort` arm must
     fall through to the plain fused scores.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "m66_s6_dev_under_test", str(ROOT / "work" / "tools" / "m66_s6_dev.py"))
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")


def _fused(score: float, scale: float) -> dict:
    #: utilities deliberately sit BELOW the 0.10 signal gate while the raw
    #: evidence sits well ABOVE it -- the compressed and raw cohort paths
    #: therefore produce different scores, which is exactly what pins the mode.
    return {"score": float(score),
            "utilities": {ch: 0.03 * scale for ch in CHANNELS},
            "raw_utilities": {ch: 0.8 * scale for ch in CHANNELS},
            "reliabilities": {ch: 0.1 for ch in CHANNELS},
            "contradiction_factor": 1.0, "binding_factor": 1.0}


def _rows(arm: str) -> list:
    out = []
    for i, (cand, score) in enumerate((("q1", 0.9), ("x1", 0.4),
                                       ("x2", 0.5), ("x3", 0.6))):
        fused = _fused(score, 1.0 if i == 0 else 0.5)
        #: real rows carry slim_seg's shape: the fused record under "fused" plus a
        #: top-level "score" (see m65_s5_dev.score_dev_row)
        out.append({"arm": arm, "query": "q1", "cand": cand, "bin": "N",
                    "is_truth": i == 0,
                    "seg": {"fused": fused, "score": fused["score"]}})
    return out


def test_finalise_runs_raw_cohort_and_scores_complete_group():
    import matching.channel_graphs as CG
    from matching import channel_fusion as CF

    D.S5.configure_s5()
    rows = _rows("full")
    D._finalise("dev", "full", rows)
    assert all(r.get("final_score") is not None for r in rows)
    assert all(r.get("cohort_applied") for r in rows)
    for r in rows:
        assert 0.0 <= float(r["final_score"]) <= 1.0

    #: expected = the SAME raw cohort computed explicitly with the arm's flags
    #: (cohort_score takes the flat fused records; cohort_refuse unwraps {"fused": ...})
    D.apply_arm("full")
    grp = sorted(rows, key=lambda r: (not r.get("is_truth"), str(r["cand"])))
    gallery = [dict(r["seg"]["fused"]) for r in grp]
    fk, pr, cg = CG.fusion_kwargs(), CG.channel_priors(), CG.cohort_gate_params()
    res = CF.cohort_score(gallery, pr, beta=fk["beta"], lam=fk["lam"], p=fk["p"],
                          signal_gate=cg["signal_gate"], shrink_floor=cg["shrink_floor"],
                          raw_evidence=True)
    expected = [float(s["score"]) for s in res["scores"]]
    got = [float(r["final_score"]) for r in grp]
    assert got == pytest.approx(expected, abs=1e-12), (
        "_finalise did not run the RAW cohort path (compressed Stage-5 path "
        "would score utilities, which sit below the gate here)")


def test_finalise_nocohort_falls_back_to_fused_scores():
    D.S5.configure_s5()
    rows = _rows("nocohort")
    D._finalise("dev", "nocohort", rows)
    assert all(r.get("cohort_applied") is False for r in rows)
    for r in rows:
        assert float(r["final_score"]) == pytest.approx(float(r["seg"]["score"]))


def test_finalise_waits_for_complete_groups():
    D.S5.configure_s5()
    rows = _rows("full")[:2]                 # group incomplete (2 of 4)
    D._finalise("dev", "full", rows)
    assert all(r.get("final_score") is None for r in rows)


def test_gates_are_pinned_after_configure():
    D.S5.configure_s5()
    cg = D.require_gates()
    assert cg == {"signal_gate": 0.10, "shrink_floor": 0.05}
