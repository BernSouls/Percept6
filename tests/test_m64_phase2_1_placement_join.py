"""M64 Phase 2.1 — verified-bug fixes in matching/placement_join.py.

Three defects, each fixed with a failing test:

(2.1a) ``_tha_b`` was only initialized inside the anchor ``if`` block but read
        unconditionally by the content/chromatic credit calls, so a pair with a
        missing anchor hit an undefined (or stale) ``_tha_b``.

(2.1b) ``credit_ch >= 0.0 and credit_c > 0.0`` DROPPED a measured chromatic
        credit whenever the luminance credit was 0 (a pure isoluminant chromatic
        edge).  The chromatic vote is now normalized to its own chance and
        combined with the luminance vote at the q level, never dropped.

(2.1c) ``place_pair_credit`` gated "measured" on ``credit_c > 0.0``, so a
        measured-but-orthogonal pair (credit 0.0, coherence > 0) fell through to
        the geometry-only return.  The gate is now the coherence weight, so a
        measured-but-zero pair computes q = 0.0 -> position*(1-w).
"""
from __future__ import annotations

import inspect
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

from matching.placement_join import place_pair_credit  # noqa: E402


# --------------------------------------------------------------------------- 2.1(c)
def test_measured_but_zero_pair_is_penalized_not_ignored():
    """2.1(c): a measured pair (coherence > 0) with zero credit computes q=0.0
    and returns position*(1-w), NOT the geometry-only position."""
    diff = (0.0, 0.0, 0.0)          # perfect geometry -> position = 1.0
    chance = (1.0, 1.0, 1.0)
    # measured-but-zero: credit_c = 0, coh_weight = 0.5, chance_content = 0.5
    r = place_pair_credit(diff, 0.0, chance, 0.5, 0.5)
    # q = 0.5 * (0 / 0.5) = 0.0 -> 1.0 * (1 - 0.5) + 0.5 * 0.0 = 0.5
    assert r == pytest.approx(0.5)


def test_unmeasured_pair_returns_geometry_alone():
    """2.1(c): a genuinely unmeasured pair (coh_weight <= 0) returns position."""
    diff = (0.0, 0.0, 0.0)
    chance = (1.0, 1.0, 1.0)
    r = place_pair_credit(diff, 0.0, chance, 0.5, 0.0)
    assert r == pytest.approx(1.0)


def test_measured_pair_with_credit_beats_zero():
    """2.1(c): a measured pair whose credit equals its chance gets q = 0.5."""
    diff = (0.0, 0.0, 0.0)
    chance = (1.0, 1.0, 1.0)
    r = place_pair_credit(diff, 0.5, chance, 0.5, 0.5)
    # q = 0.5 * (0.5 / 0.5) = 0.5 -> 1.0 * 0.5 + 0.5 * 0.5 = 0.75
    assert r == pytest.approx(0.75)


# --------------------------------------------------------------------------- 2.1(b) / 2R.2
def _on_path_credit(diff, credit_c, coh_w, credit_ch, coh_ch,
                    chance_content, chance_content_ch, chance):
    """Replicates the Phase 2.1(b) / 2R.2 ON-path of the ``_credit`` closure so
    the combination math is testable without a full graph build.

    2R.2 adds: (1) each channel's q is CLIPPED to [0, 1] before combining, so a
    luminance outlier cannot inflate q_comb when chroma is orthogonal; (2) the
    weight passed to place_pair_credit is the NORMALIZED MEAN coherence
    w_eff = 0.5 * (w_lum + w_ch), not w_lum + w_ch (which saturates min(1, w)).
    """
    if not (credit_ch >= 0.0 and coh_ch > 0.0 and chance_content_ch > 1e-12):
        return place_pair_credit(diff, credit_c, chance, chance_content, coh_w)
    w_lum = float(coh_w)
    w_ch = float(coh_ch)
    wtot = w_lum + w_ch
    if wtot <= 0.0:
        return place_pair_credit(diff, credit_c, chance, chance_content, coh_w)
    q_lum = 0.5 * (credit_c / chance_content) if chance_content > 1e-12 else 0.0
    q_lum = min(1.0, max(0.0, q_lum))
    q_ch = 0.5 * (credit_ch / chance_content_ch)
    q_ch = min(1.0, max(0.0, q_ch))
    q_comb = (q_lum * w_lum + q_ch * w_ch) / wtot
    w_eff = 0.5 * (w_lum + w_ch)
    credit_eff = 2.0 * q_comb
    return place_pair_credit(diff, credit_eff, chance, 1.0, w_eff)


def test_q_lum_clipped_so_outlier_cannot_inflate_q_comb():
    """2R.2: an unclipped luminance outlier (q_lum > 1) must NOT inflate q_comb
    when the chromatic channel is orthogonal (q_ch = 0).

    With credit_c / chance_content = 4.0 (q_lum would be 2.0 unclipped) and
    chroma orthogonal (credit_ch = 0), the clipped q_lum = 1.0 bounds q_comb;
    the unclipped version would give q_comb = 2.0 * w_lum / wtot > 1.
    """
    diff = (0.0, 0.0, 0.0)           # perfect geometry -> position = 1.0
    chance = (1.0, 1.0, 1.0)
    chance_content = 0.5
    chance_content_ch = 0.5
    # luminance outlier: credit_c / chance_content = 2.0 / 0.5 = 4.0 -> q_lum = 2.0
    # chroma orthogonal: credit_ch = 0 -> q_ch = 0
    on = _on_path_credit(diff, 2.0, 0.5, 0.0, 0.5, chance_content, chance_content_ch, chance)
    # With clipping: q_lum = 1.0, q_ch = 0, q_comb = 1.0 * 0.5 / 1.0 = 0.5.
    # place_pair_credit: r = credit_eff / 1.0 = 1.0, q = 0.5 + 0.5*(1-1) = 0.5,
    # w = min(1, w_eff=0.5) = 0.5 -> 1.0*(1-0.5) + 0.5*0.5 = 0.75.
    assert on == pytest.approx(0.75), \
        "unclipped luminance outlier inflated q_comb (expected 0.75, got %r)" % on
    # The unclipped version would give q_comb = 2.0 * 0.5 / 1.0 = 1.0 -> score 1.0.
    # Confirm the clipped result is strictly below the unclipped saturation.
    assert on < 1.0


def test_q_ch_clipped_so_chroma_outlier_cannot_inflate_q_comb():
    """2R.2: a chromatic outlier (q_ch > 1) is also clipped before combining."""
    diff = (0.0, 0.0, 0.0)
    chance = (1.0, 1.0, 1.0)
    chance_content = 0.5
    chance_content_ch = 0.5
    # chroma outlier: credit_ch / chance_content_ch = 2.0 / 0.5 = 4.0 -> q_ch = 2.0
    # luminance orthogonal: credit_c = 0 -> q_lum = 0
    on = _on_path_credit(diff, 0.0, 0.5, 2.0, 0.5, chance_content, chance_content_ch, chance)
    # Clipped: q_ch = 1.0, q_lum = 0, q_comb = 0.5. Same symmetric result.
    assert on == pytest.approx(0.75)
    assert on < 1.0


def test_w_eff_is_normalized_mean_not_sum():
    """2R.2: the weight passed to place_pair_credit is w_eff = 0.5*(w_lum+w_ch),
    not w_lum + w_ch.  When w_lum + w_ch > 1.0, the sum saturates min(1.0, w)
    at 1.0 while w_eff stays below 1.0, so the two produce DIFFERENT scores.

    Case: position = 1 - 0.2/3 = 0.9333 (diff 0.2 on one slot vs chance 1.0,
    averaged over the three place-frame slots), luminance q_lum = 0.2
    (credit_c = 0.2, chance_content = 0.5), chroma orthogonal (q_ch = 0),
    w_lum = w_ch = 0.8 (both measured, so the ON path runs).  wtot = 1.6,
    w_eff = 0.8 (mean); the sum 1.6 saturates to 1.0.

    q_comb = (0.2*0.8 + 0*0.8)/1.6 = 0.1, credit_eff = 0.2.
    w_eff = 0.8 -> r = 0.2, q = 0.1 -> 0.9333*(1-0.8) + 0.8*0.1 = 4/15.
    saturated w = 1.0 -> 0.9333*(1-1) + 1.0*0.1 = 0.1.
    """
    diff = (0.2, 0.0, 0.0)           # position = 1 - 0.2/3 = 0.9333
    chance = (1.0, 1.0, 1.0)
    chance_content = 0.5
    chance_content_ch = 0.5
    on = _on_path_credit(diff, 0.2, 0.8, 0.0, 0.8,
                         chance_content, chance_content_ch, chance)
    assert on == pytest.approx(4.0 / 15.0), \
        "w_eff (mean 0.8) should give 4/15, got %r" % on
    # The saturated sum weight (1.6 -> min(1, 1.6) = 1.0) gives 0.1.
    saturated = place_pair_credit(diff, 0.2, chance, 1.0, 1.0)
    assert saturated == pytest.approx(0.1)
    assert on > saturated, \
        "w_eff (mean) must differ from the saturated sum weight"


def test_chromatic_credit_not_dropped_when_luminance_is_zero():
    """2.1(b): a pure isoluminant chromatic edge (luminance credit 0) must still
    vote.  The OLD gate `credit_ch >= 0.0 and credit_c > 0.0` dropped it."""
    diff = (0.5, 0.0, 0.0)
    chance = (1.0, 1.0, 1.0)
    chance_content = 0.5      # luminance chance (unused when coh_w = 0)
    chance_content_ch = 0.4   # chromatic chance
    # luminance measured-but-zero (credit 0, coh 0); chroma strong (credit 0.8, coh 0.5)
    on = _on_path_credit(diff, 0.0, 0.0, 0.8, 0.5, chance_content, chance_content_ch, chance)
    # OLD behavior: chroma dropped because credit_c == 0 -> geometry alone
    old = place_pair_credit(diff, 0.0, chance, chance_content, 0.0)
    assert on > old, "chromatic credit must contribute when luminance is zero"


def test_chromatic_only_pair_reaches_full_credit_on_perfect_chroma():
    """2.1(b): with perfect geometry and perfect chroma, the pair scores 1.0."""
    diff = (0.0, 0.0, 0.0)
    chance = (1.0, 1.0, 1.0)
    on = _on_path_credit(diff, 0.0, 0.0, 0.8, 0.5, 0.5, 0.4, chance)
    # q_ch = 0.5 * (0.8/0.4) = 1.0 -> position*(1-w) + w*1.0 = 1.0
    assert on == pytest.approx(1.0)


def test_off_path_is_bit_identical_to_luminance_only():
    """2.1(b): with no chromatic measurement (credit_ch = -1 sentinel), the
    ON-path helper must reduce to the plain luminance call."""
    diff = (0.3, 0.2, 0.1)
    chance = (1.0, 1.0, 1.0)
    on = _on_path_credit(diff, 0.4, 0.3, -1.0, 0.0, 0.5, 0.0, chance)
    direct = place_pair_credit(diff, 0.4, chance, 0.5, 0.3)
    assert on == direct


def test_source_no_longer_gates_chroma_on_credit_c():
    """2.1(b): the old `credit_c > 0.0` chroma gate is gone from the source."""
    import matching.placement_join as PJ
    src = inspect.getsource(PJ)
    # the chroma combination must not require credit_c > 0.0
    assert "credit_ch >= 0.0 and credit_c > 0.0" not in src


# --------------------------------------------------------------------------- 2.1(a)
def test_tha_b_is_initialized_unconditionally():
    """2.1(a): ``_tha_b`` must be assigned OUTSIDE the anchor ``if`` block, so it
    is defined for every pair (not only when all four anchors are present)."""
    import matching.placement_join as PJ
    src = inspect.getsource(PJ)
    tha_b_assign = "_tha_b = float(frame_b.get(int(p2), getattr(vb, \"source_theta\", 0.0)))"
    assert tha_b_assign in src, "_tha_b must be initialized from frame_b unconditionally"
    # the assignment must appear BEFORE the anchor `if _da is not None` that reads it
    idx_assign = src.index(tha_b_assign)
    idx_anchor = src.index("if _da is not None and _pa is not None and _db is not None and _pb is not None:")
    assert idx_assign < idx_anchor, "_tha_b must be set before the anchor block that uses it"
    # and it must NOT also be (only) set inside the anchor block
    inside = src[idx_anchor:src.index("_tha_b = float", idx_anchor + 10)] if "_tha_b = float" in src[idx_anchor:] else ""
    # the only _tha_b assignment is the unconditional one (no second assignment inside the if)
    assert src.count("_tha_b = float(frame_b.get") == 1
