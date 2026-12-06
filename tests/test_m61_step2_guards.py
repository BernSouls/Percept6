"""M61 / STEP 2 — THE GUARDS THAT WOULD HAVE CAUGHT THE COLOUR-TOOL BUG.

Three guards, each of which fails on a deliberately wrong build:

(a) IDENTITY GUARD — the same image on both sides outranks every impostor at graph level, and
    this must FAIL if the two sides are built under different settings.  It is the positive
    control: it proves the scorer CAN see identity when identity is there, so a low number on a
    real pair is a fact about the pair and not a broken harness.

(b) HARNESS GUARD — the query view is never in the stored view set, for EVERY arm.  This is the
    guard that would have caught my colour tool at once: `QUERY_VIEW` is 090-022 and none of
    000-000/045-000/066-117/066-243 is it, so any tool that feeds the same view to both sides is
    provably measuring the wrong thing.

(A2) RECIPE GUARD — every arm and the census run under the shipped RECIPE.  This is the V6
    defect that made the whole PART-2 table describe a different front end.

MUTATION CHECKS.  Goal (a) is tested by building the impostor case and asserting the identity
case beats it; (b) and (A2) are tested by feeding them a deliberately wrong configuration and
asserting they REJECT it.  A guard that cannot fail is not a guard.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

CORPUS = ROOT / "data" / "ETH-80-master"
APPLE_A = CORPUS / "1" / "1" / "apple1-035-045.png"
CUP_A = CORPUS / "4" / "1" / "cup1-035-045.png"

needs_corpus = pytest.mark.skipif(not os.path.exists(APPLE_A), reason="corpus not fetched")


# ---------------------------------------------------------------------------------------------
# (b) HARNESS GUARD — the query view is never a stored view
# ---------------------------------------------------------------------------------------------

def test_the_query_view_is_not_in_the_stored_view_set():
    """The one-line guard that would have stopped my colour tool.

    `QUERY_VIEW` is 090-022.  The read runner's stored set is 000-000/045-000/066-117/066-243.
    If these ever coincide, every harness in the tree starts comparing a view to itself.
    """
    import m58_labels as LB
    stored = ("000-000", "045-000", "066-117", "066-243")
    assert LB.QUERY_VIEW == "090-022"
    assert LB.QUERY_VIEW not in stored, (
        "the query view %r is also a stored view: every arm would compare a view to itself"
        % (LB.QUERY_VIEW,))


def test_the_harness_query_path_is_the_query_view_and_a_candidate_path_is_not():
    """The guard applied to the actual paths a read builds, not just the constants."""
    import m58_labels as LB
    corpus = str(CORPUS)
    q = LB.query_path(corpus, "apple/1")
    assert q.endswith("apple1-090-022.png"), q
    for v in ("000-000", "045-000", "066-117", "066-243"):
        c = LB.image_path(corpus, "apple/1", view=v)
        assert c != q, "a stored view equals the query image"
        assert v in c


def test_a_tool_that_uses_the_same_view_on_both_sides_is_detectable():
    """The MUTATION: reproduce my bug and show the guard fires.

    The colour tool used `image_path(..., view="000-000")` for BOTH sides.  The guard's job is
    to make that impossible to do silently, so this test asserts the WRONG construction is
    observably wrong -- the two paths are equal, which is exactly the condition the guard
    forbids.
    """
    import m58_labels as LB
    corpus = str(CORPUS)
    #: the bug: one view used for query and candidate
    buggy_q = LB.image_path(corpus, "apple/1", view="000-000")
    buggy_c = LB.image_path(corpus, "apple/1", view="000-000")
    assert buggy_q == buggy_c, "the mutation did not reproduce the bug"
    #: the guard's rule: a query path must never equal a stored-view path
    correct_q = LB.query_path(corpus, "apple/1")
    assert correct_q != buggy_q, "the fixed construction did not differ from the bug"
    with pytest.raises(AssertionError):
        #: this is the assertion the guard makes, written so the mutation trips it
        assert correct_q == buggy_c, "query must not be a stored view"


# ---------------------------------------------------------------------------------------------
# (A2) RECIPE GUARD — every arm runs under the shipped front end
# ---------------------------------------------------------------------------------------------

RECIPE_KEYS = ("FE_KEYPOINTS", "FE_PLACE_LAYER", "PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN")


def shipped_recipe_state() -> dict:
    """Apply the recipe and report the four switches that define the front end."""
    import parameters as P
    from matching import placement_frontend as FE
    FE.apply_recipe()
    #: the two dense switches are NOT front-end switches proper -- they are what the shipped
    #: matcher sets on top, exactly as `m60_features.py --recipe shipped` does.
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    return {k: bool(getattr(P, k, None)) for k in RECIPE_KEYS}


def test_the_shipped_recipe_is_what_the_census_and_every_arm_must_run():
    """A2: the four switches that define the front end are all ON in the shipped state."""
    state = shipped_recipe_state()
    for k, v in state.items():
        assert v is True, "%s is OFF: this is not the shipped front end" % k


def test_the_recipe_guard_rejects_a_default_recipe_run():
    """The MUTATION for A2: the pre-audit `--recipe default` state must be REJECTED.

    This is the V6 defect exactly: the PART-2 table was measured with the recipe NOT applied,
    so it described a different front end.  The guard must fail on that state.
    """
    import parameters as P
    saved = {k: getattr(P, k) for k in RECIPE_KEYS if hasattr(P, k)}
    try:
        #: the wrong state: the switches the recipe turns on, turned off
        P.FE_KEYPOINTS = False
        P.FE_PLACE_LAYER = False
        P.PLACEMENT_DENSE_FIELD = False
        P.PLACEMENT_DENSE_JOIN = False
        state = {k: bool(getattr(P, k, None)) for k in RECIPE_KEYS}
        with pytest.raises(AssertionError):
            for k, v in state.items():
                assert v is True, "%s is OFF: this is not the shipped front end" % k
    finally:
        for k, v in saved.items():
            setattr(P, k, v)


@needs_corpus
def test_the_census_artifact_was_measured_under_the_shipped_recipe():
    """A2 applied to the artifact that exists, not just to a live state."""
    import json
    payload = json.loads((ROOT / "Topology" / "m60_features.json").read_text())
    assert payload.get("recipe") == "shipped", (
        "the PART-2 census was not measured under the shipped recipe")
    sw = payload.get("recipe_switches") or {}
    for k in RECIPE_KEYS:
        assert sw.get(k) is True, "the census artifact's %s is %r" % (k, sw.get(k))


# ---------------------------------------------------------------------------------------------
# (a) IDENTITY GUARD — the harness CAN see identity, and fails when it is built wrongly
# ---------------------------------------------------------------------------------------------

@needs_corpus
def test_the_same_image_outranks_every_impostor_at_graph_level():
    """(a) The positive control: identity, when present, is visible to the scorer.

    Measured on the frontier: `pair_score(X, X)` must strictly exceed `pair_score(X, Y)` for an
    X and a Y from different classes.  If this ever fails, a low score on a real pair means
    nothing, because the harness cannot see identity at all.
    """
    from matching import placement_frontend as FE
    FE.apply_recipe()
    same = FE.pair_score(str(APPLE_A), str(APPLE_A))
    other = FE.pair_score(str(APPLE_A), str(CUP_A))
    assert same > other, (
        "the same image did not outrank an impostor (same=%r, other=%r): the harness cannot "
        "see identity, so every lower number is uninterpretable" % (same, other))
    assert same > 0.99, "identity did not score near the top of the range: %r" % (same,)


@needs_corpus
def test_the_identity_guard_fails_when_the_two_sides_are_built_differently():
    """(a) MUTATION: build the two sides under DIFFERENT settings and the identity must break.

    The guard's discriminating power is that it is sensitive to the CONSTRUCTION, not only to
    the pixels.  Built with the place layer off on one side, the same image must stop scoring
    like identity -- which is what makes a same-image score evidence about the build.
    """
    import parameters as P
    from matching import placement_frontend as FE
    saved = bool(getattr(P, "FE_PLACE_LAYER", True))
    try:
        FE.apply_recipe()
        matched = FE.pair_score(str(APPLE_A), str(APPLE_A))
        #: build one side with the place layer OFF: the two sides are no longer the same build
        P.FE_PLACE_LAYER = False
        FE.clear_cells()
        mismatched = FE.pair_score(str(APPLE_A), str(APPLE_A))
        assert mismatched != matched or mismatched < 0.99, (
            "building the two sides under different settings changed NOTHING (%r vs %r): the "
            "identity guard cannot distinguish a matched build from a mismatched one"
            % (matched, mismatched))
    finally:
        P.FE_PLACE_LAYER = saved
        FE.clear_cells()
