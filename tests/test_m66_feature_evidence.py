from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matching.feature_evidence import (  # noqa: E402
    FeatureEvidenceProfile, FeatureWeightScorer, estimate_weight, raw_distance,
    select_tau, similarity,
)


def _profile():
    return FeatureEvidenceProfile.from_dict({
        "schema": "m66-feature-evidence-v1", "learned_on": "fit32",
        "fit_object_ids": ["apple/3", "apple/4"],
        "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/4"],
                         "res16_used_for_fit": False, "conf16_used_for_fit": False},
        "similarity": {"broad": {"COLOUR": {"Blob": {"tau": 1.5}}},
                       "patterns": {"COLOUR": {"motif:spot": 2.0}}},
        "weights": {"w_node": {"COLOUR": {"Blob": 1.25}},
                    "w_motif": {"COLOUR": {"motif:spot": 2.5}}},
    })


def test_measurement_tolerance_and_weight_are_separate():
    assert raw_distance((0, 0), (3, 4)) == pytest.approx(math.sqrt(12.5))
    assert similarity(2.0, 2.0) == pytest.approx(math.exp(-1))
    scorer = FeatureWeightScorer(_profile())
    out = scorer.score("COLOUR", "Blob", 1.0)
    assert out["raw_distance"] == 1.0 and out["tau"] == 1.5 and out["weight"] == 1.25
    assert out["weighted_similarity"] == pytest.approx(math.exp(-(1 / 1.5) ** 2) * 1.25)
    assert _profile().tau("COLOUR", "motif:spot") == 2.0  # pattern overrides broad


def test_tau_widens_only_when_positive_minus_impostor_strictly_improves():
    good = select_tau([0.1, 0.2, 0.2], [1.5, 1.8, 2.0], base_tau=0.5)
    assert good["accepted"] and good["tau"] > 0.5
    bad = select_tau([1.0, 1.1], [0.05, 0.1], base_tau=1.0)
    assert bad["accepted"] is False and bad["tau"] == 1.0


def test_tau_is_clamped_and_impostor_similarity_must_not_increase_when_widening():
    r = select_tau([0.1, 0.2], [0.4, 0.5], base_tau=1.0)
    assert 0.5 <= r["tau"] <= 3.0
    if r["tau"] > 1.0:
        assert r["impostor_mean"] <= sum(similarity(x, 1.0) for x in (.4, .5)) / 2 + 1e-12


def test_jeffreys_wilson_weight_is_clamped_and_significance_gated():
    strong = estimate_weight(90, 10, 100, 100)
    assert strong["wilson_lcb_beats_chance"] and .05 <= strong["weight"] <= 3.0
    weak = estimate_weight(50, 50, 100, 100)
    assert not weak["wilson_lcb_beats_chance"] and weak["weight"] == .05


def test_profile_refuses_res16_conf16_and_wrong_schema():
    d = _profile().data.copy(); d["learned_on"] = "res16"
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)
    d = _profile().data.copy(); d["fit_manifest"] = {"res16_used_for_fit": True,
        "conf16_used_for_fit": False, "query_objects": [], "cand_objects": []}
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)
    d = _profile().data.copy(); d["schema"] = "bad"
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)
