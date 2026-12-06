"""M61 -- guards for the harness guards.

Each test reproduces the ACTUAL defect that appeared in this mission (or the one the guard exists
to catch) and requires the guard to raise.  A guard that cannot fail is decoration, so every guard
here is shown failing on a real input, not just passing on a good one.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "tools"))

import m61_harness_guard as G  # noqa: E402


# --------------------------------------------------------------------------------------
# GUARD 1 -- the loaded QUERY_VIEW must come from the source
# --------------------------------------------------------------------------------------
def test_guard1_rejects_a_stale_constant():
    """THE REAL DEFECT: a stale __pycache__ carried QUERY_VIEW='000-000' while the source said
    '090-022'.  Every pair became a self-comparison and the read looked like 0.875 top-1."""
    src = G._source_query_view(ROOT / "work" / "tools" / "m58_labels.py")
    with pytest.raises(G.HarnessGuardError, match="stale bytecode"):
        G.assert_query_view_from_source("000-000" if src != "000-000" else "090-022")


def test_guard1_accepts_the_source_value():
    src = G._source_query_view(ROOT / "work" / "tools" / "m58_labels.py")
    assert G.assert_query_view_from_source(src) == src


# --------------------------------------------------------------------------------------
# GUARD 2 -- the query image must not be one of its own candidates
# --------------------------------------------------------------------------------------
def test_guard2_rejects_a_query_in_its_own_candidate_set():
    q = "data/ETH-80-master/1/1/apple1-000-000.png"
    with pytest.raises(G.HarnessGuardError, match="itself"):
        G.assert_no_query_in_candidates([q], [q, "data/ETH-80-master/1/2/apple2-000-000.png"])


def test_guard2_passes_on_a_real_cross_view_pair():
    G.assert_no_query_in_candidates(
        ["data/ETH-80-master/1/1/apple1-090-022.png"],
        ["data/ETH-80-master/1/1/apple1-000-000.png"])


# --------------------------------------------------------------------------------------
# GUARD 3 -- the query view must not be a stored view
# --------------------------------------------------------------------------------------
def test_guard3_rejects_a_shared_view():
    with pytest.raises(G.HarnessGuardError, match="also a stored view"):
        G.assert_query_view_not_stored("000-000", ("000-000", "045-000"))


def test_guard3_passes_on_disjoint_views():
    G.assert_query_view_not_stored("090-022", ("000-000", "045-000", "066-117", "066-243"))


# --------------------------------------------------------------------------------------
# GUARD 4 -- the shipped RECIPE
# --------------------------------------------------------------------------------------
def test_guard4_rejects_a_changed_switch():
    shipped = {"FE_KEYPOINTS": True, "KP_GRADED_SIMILARITY": True}
    with pytest.raises(G.HarnessGuardError, match="shipped RECIPE"):
        G.assert_shipped_recipe({"FE_KEYPOINTS": False, "KP_GRADED_SIMILARITY": True}, shipped)


def test_guard4_passes_on_the_shipped_recipe():
    from matching.placement_frontend import RECIPE
    G.assert_shipped_recipe(dict(RECIPE), dict(RECIPE))


# --------------------------------------------------------------------------------------
# GUARD 5 -- the top-1 denominator is the RANKABLE count
# --------------------------------------------------------------------------------------
def test_guard5_rejects_dividing_by_all_queries():
    """THE REAL DEFECT: STEP 5b divided 5 hits by 8 queries and published it as if over 7
    rankable, i.e. 0.5714 where the truth was 5/7 = 0.7143."""
    with pytest.raises(G.HarnessGuardError, match="rankable"):
        G.assert_top1_denominator(denominator=8, rankable=7, queries=8)


def test_guard5_passes_on_the_rankable_count():
    G.assert_top1_denominator(denominator=7, rankable=7, queries=8)


# --------------------------------------------------------------------------------------
# GUARD 6 -- counts stated (R5)
# --------------------------------------------------------------------------------------
def test_guard6_rejects_a_bare_number():
    with pytest.raises(G.HarnessGuardError, match="R5"):
        G.assert_counts_stated({"top1": 0.7143})


def test_guard6_passes_on_a_full_report():
    G.assert_counts_stated({"classes": ["apple"], "objects": 37, "gallery": 8, "chance": 0.125})


# --------------------------------------------------------------------------------------
# the composite entry point the measurements call
# --------------------------------------------------------------------------------------
def test_check_run_verifies_a_good_instrument_and_returns_the_evidence():
    src = G._source_query_view(ROOT / "work" / "tools" / "m58_labels.py")
    facts = G.check_run(
        query_view=src,
        query_paths=["data/ETH-80-master/1/1/apple1-090-022.png"],
        candidate_paths=["data/ETH-80-master/1/1/apple1-000-000.png"],
        stored_views=("000-000", "045-000", "066-117", "066-243"))
    assert facts["query_view"] == src and facts["query_view_source"] == src


def test_check_run_raises_when_the_instrument_is_broken():
    with pytest.raises(G.HarnessGuardError):
        G.check_run(query_view="000-000",
                    query_paths=["a"], candidate_paths=["a"], stored_views=("000-000",))
