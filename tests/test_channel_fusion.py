"""Numerical guards for bounded Stage 3 fusion."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matching.channel_fusion import (
    CHANNELS, cohort_weights, fuse_utilities, normalized_soft_or,
    pair_score,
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
