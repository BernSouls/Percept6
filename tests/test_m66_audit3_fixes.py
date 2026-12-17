"""M66 audit-3 fixes: tau-collapse gates, weight-table precompute, profile cache,
prune index mapping, and the nocohort/null-routing declarations.

  * `select_tau` -- tightening needs a real margin AND non-collapse of positives
    (cell^4 can no longer win trivially); widening is allowed from base >= 1 under
    the impostor ceiling + substantial-gain gates, never from a base below 1 (A6).
  * `_PROFILE_CACHE` -- multi-entry LRU: alternating full/LOO paths never evict
    each other (the old `.clear()` re-parsed the profile on every switch).
  * `multiview_pair_score` -- after a prune, `view_index` is the ORIGINAL index in
    `views` (and `view_indices` maps recs back), never the pruned-list index.
  * `m66_s6_dev` -- `nocohort` reuses `full` rows (no re-align); the nofeature
    arm borrows S5 nulls under the explicit probe hatch (declared on every row).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matching.feature_evidence import (  # noqa: E402
    FeatureEvidenceProfile, load_feature_evidence_profile, select_tau,
    TAU_IMPOSTOR_CEILING,
)

dev = lambda c: (-math.log(c)) ** 0.5          # similarity cell -> deviance


# --------------------------------------------------------------------------- select_tau
def test_tightening_refuses_to_collapse_high_similarity_separators():
    """cell^4 would widen the raw gap of a weak 0.86/0.84 separator, but the
    transformed positives fall below the impostor mean + margin -> stay at 1.0."""
    r = select_tau([dev(0.86)] * 8, [dev(0.84)] * 8, base_tau=1.0)
    assert r["accepted"] is False and r["tau"] == 1.0


def test_tightening_accepts_a_real_separator_with_healthy_positives():
    """0.96 positives vs 0.50 impostors: tau 0.5 widens the margin to ~0.79 and
    the transformed positives (0.85) stay above every collapse gate."""
    r = select_tau([dev(0.96)] * 8, [dev(0.50)] * 8, base_tau=1.0)
    assert r["accepted"] and r["tau"] < 1.0
    assert r["positive_mean"] >= 0.8


def test_widening_from_base_one_is_allowed_under_the_impostor_ceiling():
    """Mid positives (cell 0.53) / near-zero impostors (cell 0.002): flattening
    lifts the positives far faster than the impostors, the gap grows well past the
    gain gate, and impostors stay under the ceiling -> a tau > 1 is selected."""
    r = select_tau([0.8] * 8, [2.5] * 8, base_tau=1.0)   # deviances
    assert r["accepted"] and r["tau"] > 1.0
    assert r["impostor_mean"] <= TAU_IMPOSTOR_CEILING


def test_widening_is_refused_when_impostors_approach_certainty():
    """Both means high and nearly equal: any flattening lifts impostors past the
    ceiling (and the gap gain is negligible) -> the base wins."""
    r = select_tau([dev(0.70)] * 8, [dev(0.68)] * 8, base_tau=1.0)
    assert r["accepted"] is False and r["tau"] == 1.0


def test_base_below_one_still_never_widens():
    """[A6 pinned] a tightened base must not widen back into the hole, even when
    the widened gap would beat the base separation."""
    r = select_tau([0.6, 0.6, 0.6], [3.0, 3.0, 3.0], base_tau=0.6)
    assert r["tau"] <= 0.6 + 1e-15 and r["accepted"] is False


# ----------------------------------------------------------------------- profile cache
def _mini_profile_doc(tag: str) -> dict:
    return {
        "schema": "m66-feature-evidence-v1", "learned_on": "fit32",
        "fit_object_ids": ["apple/3", "apple/4"],
        "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/4"],
                         "res16_used_for_fit": False, "conf16_used_for_fit": False,
                         "dev_impostor_overlap": [], "loo": False},
        "similarity": {"broad": {"COLOUR": {"Blob": 1.0}},
                       "patterns": {"COLOUR": {"motif:%s" % tag: 1.0}}},
        "weights": {"w_node": {"COLOUR": {"Blob": 1.0}}},
    }


def test_profile_cache_keeps_alternating_paths_resident(tmp_path):
    """full <-> LOO switching must not clear the other entry (the old .clear()
    re-parsed the whole JSON on every route_profile switch)."""
    import json
    p1 = tmp_path / "full.json"
    p2 = tmp_path / "loo.json"
    p1.write_text(json.dumps(_mini_profile_doc("a")))
    p2.write_text(json.dumps(_mini_profile_doc("b")))
    a1 = load_feature_evidence_profile(p1)
    b1 = load_feature_evidence_profile(p2)
    a2 = load_feature_evidence_profile(p1)     # must be the SAME object (hit)
    b2 = load_feature_evidence_profile(p2)
    assert a2 is a1 and b2 is b1


def test_compact_scalar_profile_roundtrips():
    """One float per entry is a first-class storage form: readers accept scalars,
    clamps validate them, and tau/weight resolve."""
    prof = FeatureEvidenceProfile.from_dict(_mini_profile_doc("s"))
    assert prof.tau("COLOUR", "motif:s") == 1.0
    assert prof.weight("w_node", "COLOUR", "Blob") == 1.0


# ------------------------------------------------------------------- multiview prune
def test_multiview_prune_reports_the_original_view_index(monkeypatch):
    """After pruning to a non-first view, `view_index` is the ORIGINAL index in
    `views` (docstring contract), and `view_indices` maps recs back to it."""
    import parameters as P
    import matching.channel_graphs as CG

    def fake_score(query_graph, gallery_graph, query_sigs, gallery_sigs, **kw):
        return {"fused": {"score": getattr(gallery_graph, "val", 0.0)},
                "channels": {}, "bridge": None, "presence": {}}

    monkeypatch.setattr(CG, "score_channel_pair", fake_score)
    monkeypatch.setattr(CG, "cheap_view_rank",
                        lambda q, imgs: [2, 0, 1])      # keep ONLY original index 2
    saved = (P.MATCH_MULTIVIEW, P.MATCH_S6_PRUNE, P.MATCH_S6_PRUNE_VIEWS)
    try:
        P.MATCH_MULTIVIEW = True
        P.MATCH_S6_PRUNE = True
        P.MATCH_S6_PRUNE_VIEWS = 1
        views = [(type("V", (), {"val": 0.1})(), {}, None),
                 (type("V", (), {"val": 0.2})(), {}, None),
                 (type("V", (), {"val": 0.9})(), {}, None)]
        out = CG.multiview_pair_score(object(), {}, None, views)
    finally:
        (P.MATCH_MULTIVIEW, P.MATCH_S6_PRUNE, P.MATCH_S6_PRUNE_VIEWS) = saved
    assert out["views_scored"] == 1
    assert out["view_index"] == 2              # NOT 0 (the pruned-list index)
    assert out["view_indices"] == [2]
    assert out["score"] == pytest.approx(0.9)


def test_multiview_cohort_locates_the_chosen_rec_after_a_prune(monkeypatch):
    """cohort selection must find the chosen record through `view_indices` when
    view_index (original) no longer equals the rec-list position."""
    import matching.channel_graphs as CG

    fused = {"score": 0.9, "utilities": {"SURFACE": 0.05},
             "raw_utilities": {"SURFACE": 0.4}, "reliabilities": {"SURFACE": 1.0}}
    rec = {"fused": fused}

    def fake_mv(*a, **kw):
        return {"score": 0.9, "view_index": 2, "views": [rec],
                "view_indices": [2], "applied": True,
                "pruned_from": 4, "views_scored": 1}

    monkeypatch.setattr(CG, "multiview_pair_score", fake_mv)
    out = CG.multiview_cohort_score(None, None, None, [[(0, None, None)] * 4],
                                    priors={c: 1.0 for c in CG.CHANNELS})
    obj = out["objects"][0]
    assert obj["view_index"] == 2
    assert obj["record"] is rec                 # was None before the mapping fix


# ------------------------------------------------------------- dev-tool declarations
def test_nocohort_arms_and_null_routing_declarations():
    """`nocohort` is declared as a reuse arm (never re-scored), `nofeature` routes
    to the S5 nulls under the probe hatch, `noswap` carries the mismatch note."""
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location(
        "m66_s6_dev_t", str(ROOT / "work" / "tools" / "m66_s6_dev.py"))
    dmod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(dmod)

    assert "nocohort" in dmod.ARMS and dmod.BASE_NULL_ARMS == frozenset({"nofeature"})
    # nocohort flips ONLY the cohort flags off
    flags = dmod.arm_flags("nocohort")
    assert flags["MATCH_S6_FEATURE_EVIDENCE"] is True
    assert flags["MATCH_S6_SWAP_COUNTER"] is True
    assert flags["MATCH_S6_COHORT_LIVE"] is False
    # null routing is read AFTER apply_arm, exactly as scoring does it
    dmod.apply_arm("nofeature")
    nf = dmod.null_routing("nofeature")
    assert "channel_null_profile_s5" in nf["null_profile_path"]
    assert "PROBE_ALLOW_BASE_NULLS" in nf["null_profile_note"]
    dmod.apply_arm("noswap")
    ns = dmod.null_routing("noswap")
    assert "channel_null_profile_s6" in ns["null_profile_path"]
    assert "calibration mismatch" in ns["null_profile_note"]
    dmod.apply_arm("full")
    full = dmod.null_routing("full")
    assert "channel_null_profile_s6" in full["null_profile_path"]
    assert "null_profile_note" not in full
