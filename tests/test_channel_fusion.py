"""Numerical guards for bounded Stage 3 fusion."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matching.channel_fusion import (
    CHANNELS, cohort_score, cohort_weights, fuse_utilities, negative_evidence,
    normalized_soft_or, pair_score, positive_evidence,
)


def test_soft_or_and_holder_are_bounded_and_monotonic():
    w = {c: 1.0 for c in CHANNELS}
    weak = {c: 0.2 for c in CHANNELS}
    one_strong = {c: (1.0 if c == "BOUNDARY" else 0.0) for c in CHANNELS}
    two_strong = {c: (1.0 if c in CHANNELS[:2] else 0.0) for c in CHANNELS}
    three_strong = {c: (1.0 if c in CHANNELS[:3] else 0.0) for c in CHANNELS}
    all_strong = {c: 1.0 for c in CHANNELS}
    s_weak = fuse_utilities(weak, w)["score"]
    s_one = fuse_utilities(one_strong, w)["score"]
    s_two = fuse_utilities(two_strong, w)["score"]
    s_three = fuse_utilities(three_strong, w)["score"]
    s_all = fuse_utilities(all_strong, w)["score"]
    assert 0.0 <= s_weak < s_one < s_two < s_three < s_all <= 1.0
    assert s_all == pytest.approx(1.0)
    assert normalized_soft_or({}, active=()) == 0.0


def test_abstained_channels_drop_and_all_abstain_is_zero_safe():
    s = pair_score({"BOUNDARY": 1.0, "COLOUR": 1.0},
                   {"BOUNDARY": 0.0, "COLOUR": 0.0},
                   {"BOUNDARY": 1.0, "COLOUR": 0.0})
    only_boundary = pair_score({"BOUNDARY": 1.0}, {"BOUNDARY": 0.0},
                               {"BOUNDARY": 1.0})
    assert s["score"] == pytest.approx(only_boundary["score"])
    assert s["active_channels"] == ["BOUNDARY"]
    empty = pair_score({}, {}, {c: 0.0 for c in CHANNELS})
    assert empty["score"] == 0.0
    assert empty["active_channels"] == []


def test_cohort_noise_gate_preserves_priors_for_all_impostor_gallery():
    priors = {"BOUNDARY": 1.0, "COLOUR": 2.0, "SURFACE": 3.0, "STRUCTURE": 4.0}
    gallery = [{"utilities": {c: 0.1 for c in CHANNELS},
                "reliabilities": {c: 1.0 for c in CHANNELS}} for _ in range(8)]
    out = cohort_weights(gallery, priors)
    total = math.fsum(priors.values())
    assert out["weights"] == pytest.approx({c: priors[c] / total for c in CHANNELS})
    assert all(v == 0.0 for v in out["spread"].values())


def test_gamma_zero_and_binding_off_leave_intrinsic_score_unchanged():
    base = pair_score({"COLOUR": 0.8}, {"COLOUR": 0.2}, {"COLOUR": 1.0},
                      preclip_scores={"COLOUR": -0.2}, raw_nulls={"COLOUR": 0.3})
    assert base["contradiction_factor"] == 1.0
    assert base["binding_factor"] == 1.0


# --------------------------------------------------------------------------- Step 0B
def test_negative_evidence_applies_the_008_deadband():
    # rel = (0.5 - 0.47)/0.5 = 0.06 <= 0.08 -> inside the deadband -> exactly 0.0
    assert negative_evidence(0.47, 0.5) == 0.0
    # rel = (0.5 - 0.42)/0.5 = 0.16 -> (0.16 - 0.08)/(1 - 0.08) = 0.0869565...
    assert negative_evidence(0.42, 0.5) == pytest.approx((0.16 - 0.08) / 0.92, abs=1e-12)
    # rel = 0.5 -> (0.5 - 0.08) / 0.92
    assert negative_evidence(0.25, 0.5) == pytest.approx(0.42 / 0.92, abs=1e-12)
    # rel = 1.0 (score exactly 0) -> 1.0 ; negative raw scores clip at 1.0
    assert negative_evidence(0.0, 0.5) == 1.0
    assert negative_evidence(-1.0, 0.5) == 1.0
    # a slightly-above-null score is still zero
    assert negative_evidence(0.55, 0.5) == 0.0


def test_present_but_unmatched_channel_keeps_reliability_positive():
    """r_c = 0 is ONLY for absent/unmeasured; s_c <= mu_0 keeps r_c > 0, e_c^+ = 0."""
    out = pair_score({"BOUNDARY": 0.3, "COLOUR": 0.2},
                     {"BOUNDARY": 0.6, "COLOUR": 0.2},
                     {"BOUNDARY": 1.0, "COLOUR": 1.0})
    assert positive_evidence(0.3, 0.6) == 0.0
    assert positive_evidence(0.2, 0.2) == 0.0            # at null earns nothing
    assert out["reliabilities"]["BOUNDARY"] == 1.0
    assert out["reliabilities"]["COLOUR"] == 1.0
    assert out["utilities"] == {"BOUNDARY": 0.0, "COLOUR": 0.0}
    assert out["active_channels"] == ["BOUNDARY", "COLOUR"], (
        "a present-but-unmatched channel must remain in the fused denominators")
    assert out["score"] == 0.0


def test_cohort_score_uses_one_weight_vector_for_every_gallery_entry():
    priors = {"BOUNDARY": 1.0, "COLOUR": 1.0, "SURFACE": 1.0, "STRUCTURE": 1.0}
    # BOUNDARY spread is high -> up-weighted; others flat at the noise gate.
    gallery = [
        {"utilities": {"BOUNDARY": 0.9, "COLOUR": 0.1, "SURFACE": 0.1,
                       "STRUCTURE": 0.1},
         "reliabilities": {c: 1.0 for c in CHANNELS}},
        {"utilities": {"BOUNDARY": 0.1, "COLOUR": 0.1, "SURFACE": 0.1,
                       "STRUCTURE": 0.1},
         "reliabilities": {c: 1.0 for c in CHANNELS}},
    ]
    res = cohort_score(gallery, priors)
    assert len(res["scores"]) == len(gallery)
    assert res["weights"]["BOUNDARY"] > res["weights"]["COLOUR"]
    # the top entry (high BOUNDARY) must outscore the flat one
    assert res["scores"][0]["score"] > res["scores"][1]["score"]
    # each score equals fuse_utilities under the SAME w_tilde
    for g, s in zip(gallery, res["scores"]):
        direct = fuse_utilities(g["utilities"], res["weights"],
                                active=tuple(CHANNELS))["score"]
        assert s["score"] == pytest.approx(direct)


def test_cohort_score_all_impostor_reduces_to_prior_weighted_fusion():
    priors = {"BOUNDARY": 1.0, "COLOUR": 2.0, "SURFACE": 3.0, "STRUCTURE": 4.0}
    gallery = [{"utilities": {c: 0.1 for c in CHANNELS},
                "reliabilities": {c: 1.0 for c in CHANNELS}} for _ in range(4)]
    res = cohort_score(gallery, priors)
    total = math.fsum(priors.values())
    # all below the gate -> the normalized priors are used, score is flat across gallery
    assert res["weights"] == pytest.approx({c: priors[c] / total for c in CHANNELS})
    vals = [s["score"] for s in res["scores"]]
    assert max(vals) - min(vals) < 1e-15
    direct = fuse_utilities({c: 0.1 for c in CHANNELS},
                            {c: priors[c] / total for c in CHANNELS},
                            active=tuple(CHANNELS))["score"]
    assert vals[0] == pytest.approx(direct)


def test_cohort_score_absent_channel_is_omitted_by_reliability_zero():
    gallery = [
        {"utilities": {"BOUNDARY": 0.5, "COLOUR": 0.0},
         "reliabilities": {"BOUNDARY": 1.0, "COLOUR": 0.0}},
        {"utilities": {"BOUNDARY": 0.4, "COLOUR": 0.0},
         "reliabilities": {"BOUNDARY": 1.0, "COLOUR": 0.0}},
    ]
    res = cohort_score(gallery, {"BOUNDARY": 1.0, "COLOUR": 1.0})
    assert res["active_channels"] == ["BOUNDARY"]
    assert "COLOUR" not in res["weights"]
    assert res["scores"][0]["active_channels"] == ["BOUNDARY"]
    assert res["scores"][0]["score"] > res["scores"][1]["score"]


def test_cohort_score_preserves_pair_level_binding_and_contradiction_factors():
    """[Stage 4.1 fix 1.2] The pair score is fuse_utilities * contradiction_factor *
    binding_factor; the cohort re-fusion reuses the same utilities, so it MUST carry
    both factors through -- otherwise MATCH_COHORT_CONTRAST=True silently wipes out
    MATCH_CHANNEL_BINDING (eta_bind * kappa) and MATCH_CHANNEL_GAMMA (the negative
    evidence tail)."""
    priors = {c: 1.0 for c in CHANNELS}
    base = {"utilities": {c: 0.5 for c in CHANNELS},
            "reliabilities": {c: 1.0 for c in CHANNELS}}
    gallery = [dict(base, contradiction_factor=0.5, binding_factor=0.8),
               dict(base, contradiction_factor=1.0, binding_factor=1.0),
               dict(base)]                              # absent factors default to 1.0
    res = cohort_score(gallery, priors)
    plain = fuse_utilities(base["utilities"], res["weights"],
                           active=tuple(CHANNELS))["score"]
    assert res["scores"][0]["score"] == pytest.approx(plain * 0.5 * 0.8)
    assert res["scores"][0]["contradiction_factor"] == pytest.approx(0.5)
    assert res["scores"][0]["binding_factor"] == pytest.approx(0.8)
    assert res["scores"][1]["score"] == pytest.approx(plain)
    assert res["scores"][2]["score"] == pytest.approx(plain)


# --------------------------------------------------------------------------- multi-view
def test_multiview_best_takes_the_max_of_the_fused_view_scores():
    from matching.channel_fusion import multiview_best
    views = [
        pair_score({"BOUNDARY": 0.4, "SURFACE": 0.2}, {"BOUNDARY": 0.1, "SURFACE": 0.1},
                   {"BOUNDARY": 1.0, "SURFACE": 1.0}),
        pair_score({"BOUNDARY": 0.9, "SURFACE": 0.8}, {"BOUNDARY": 0.1, "SURFACE": 0.1},
                   {"BOUNDARY": 1.0, "SURFACE": 1.0}),
        pair_score({"BOUNDARY": 0.5, "SURFACE": 0.5}, {"BOUNDARY": 0.1, "SURFACE": 0.1},
                   {"BOUNDARY": 1.0, "SURFACE": 1.0}),
    ]
    out = multiview_best(views)
    assert out["view_index"] == 1
    assert out["score"] == pytest.approx(views[1]["score"])
    assert out["n_views"] == 3
    with pytest.raises(ValueError):
        multiview_best([])
