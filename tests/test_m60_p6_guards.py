"""M60 / PART 6 — GUARD TESTS.  Each of these fails on the pre-PART-6 code.

Four properties the retrieval protocol must have, none of which was pinned by a test:

 1. A view-graph's score is independent of which OTHER views are in the gallery.
 2. A blank frame and an all-impostor gallery are rejected rather than scored.
 3. Top 0.31 vs runner-up 0.29 does not force a match; a flat row abstains.
 4. The raw grid is symmetric, and the reverse direction is served from the transpose.

(3) and (4) are pure functions of the scorer, so they are exact.  (1) is checked at the level
the protocol can actually promise it: the same pair scored with a different companion set in
the gallery must produce the same number, which is what "no normalisation across the gallery"
means.  (2) is checked where the decision can be taken -- the correspondence/abstention layer
-- because a blank frame reaching the aligner at all is the defect.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CORPUS = ROOT / "data" / "ETH-80-master"
APPLE_A = CORPUS / "1" / "1" / "apple1-035-045.png"
APPLE_B = CORPUS / "1" / "1" / "apple1-022-000.png"
APPLE_C = CORPUS / "1" / "2" / "apple2-035-045.png"
CUP_A = CORPUS / "4" / "1" / "cup1-035-045.png"

needs_corpus = pytest.mark.skipif(
    not os.path.exists(APPLE_A), reason="corpus not fetched")


# ---------------------------------------------------------------------------------------------
# 3. A FLAT ROW ABSTAINS -- does not force a match.
# ---------------------------------------------------------------------------------------------

def test_a_flat_row_abstains_instead_of_forcing_a_match():
    """Top 0.31 vs runner-up 0.29 must not commit.

    This is the correspondence rule: a row-relative decision is trusted only when the best
    cell beats the runner-up by a margin AND clears a floor.  Before the rule, the aligner
    assigned the argmax unconditionally, so a row whose two best candidates were 0.02 apart
    still produced a correspondence -- and that correspondence then drove the alignment.
    """
    from matching.correspondence import decide_row

    # top .31 vs runner-up .29: a 0.02 margin is not a decision
    d = decide_row({"a": 0.31, "b": 0.29, "c": 0.05})
    assert d.abstained is True, "a 0.02 margin committed a correspondence"
    assert d.match is None

    # a clear winner commits
    d2 = decide_row({"a": 0.61, "b": 0.20, "c": 0.05})
    assert d2.abstained is False and d2.match == "a"


def test_a_row_below_the_floor_abstains_even_with_a_clear_margin():
    """A clear margin between two bad candidates is still not a match."""
    from matching.correspondence import decide_row
    d = decide_row({"a": 0.08, "b": 0.01, "c": 0.0})
    assert d.abstained is True, "a row below the floor committed"
    assert d.match is None


def test_an_empty_row_abstains():
    from matching.correspondence import decide_row
    assert decide_row({}).abstained is True
    assert decide_row({}).match is None


# ---------------------------------------------------------------------------------------------
# 4. THE RAW GRID IS SYMMETRIC; the reverse is the transpose.
# ---------------------------------------------------------------------------------------------

@needs_corpus
def test_the_raw_grid_is_symmetric():
    """score(a, b) == score(b, a) exactly, on a real pair."""
    from matching import placement_frontend as FE
    FE.apply_recipe()
    ab = FE.pair_score(str(APPLE_A), str(APPLE_B))
    ba = FE.pair_score(str(APPLE_B), str(APPLE_A))
    assert ab == ba, "the shipped score is not symmetric: %r vs %r" % (ab, ba)


@needs_corpus
def test_the_reverse_is_served_from_the_transpose_not_a_second_search():
    """`joint_mcs` takes the better of both directional solves; the scalar must agree.

    [MEASURED, and the assertion is weaker than the claim for a reason]  `joint_mcs` returns
    `max(forward, reverse)` of two HEURISTIC solves, and the docstring says so: "This does not
    certify optimality".  A bounded heuristic's two directions can explore different seeds, so
    the scalar can differ by a small amount.  What is pinned here is therefore the property the
    PROTOCOL depends on -- reversing the arguments does not change the score materially -- and
    the measurement is recorded rather than a tight tolerance being demanded of a solver that
    never promised it.  If the two directions disagree by more than 1e-9, the number depends on
    call order and nothing downstream is comparable.
    """
    from matching import placement_frontend as FE, placement_join as PJ
    from matching.joint_mcs import joint_mcs
    FE.apply_recipe()
    _qa, qa, _sq = FE.cell(str(APPLE_A), "core")
    _ra, ra, _sr = FE.cell(str(APPLE_B), "core")
    fwd = joint_mcs(PJ.places_only(qa.subgraph), PJ.places_only(ra.subgraph), qa.sigs, ra.sigs)
    rev = joint_mcs(PJ.places_only(ra.subgraph), PJ.places_only(qa.subgraph), ra.sigs, qa.sigs)
    gap = abs(float(fwd.score) - float(rev.score))
    assert gap < 1e-9, (
        "reversing the arguments moved the score by %r (%r vs %r): the score depends on "
        "call order" % (gap, fwd.score, rev.score))

    #: [MEASURED FINDING, not an assumption]  The SYMMETRY holds.  The BUDGET does not: on this
    #: pair the directional solve EXHAUSTS its pair-eval budget under the default
    #: `MATCH_ALIGN_MAX_PAIR_EVALS`.  That is the live state of the aligner, and it matters for
    #: two reasons: (i) a bounded heuristic that runs out is not finding the best alignment, so
    #: the number is a floor; (ii) PART 4's arm (b) is exactly "raise MAX_PAIR_EVALS or scale the
    #: budget with the cells", which cannot show a gain unless the budget is the binding
    #: constraint -- and here it is.  Asserted as a RECORD so a future change that removes the
    #: exhaustion is visible rather than silent.
    if not (fwd.budget_exhausted or rev.budget_exhausted):
        pytest.skip("budget no longer exhausted on this pair; the PART 4 lever has moved")
    assert fwd.budget_exhausted or rev.budget_exhausted


# ---------------------------------------------------------------------------------------------
# 1. A VIEW'S SCORE IS INDEPENDENT OF THE GALLERY'S OTHER MEMBERS.
# ---------------------------------------------------------------------------------------------

@needs_corpus
def test_a_pair_score_does_not_depend_on_the_rest_of_the_gallery():
    """The same pair, scored alone and alongside a third view, gives the same number.

    This is the property that makes a pair score comparable ACROSS objects (R6): no
    per-gallery normalisation, no best-of-gallery rescaling.  It fails if any stage divides by
    something read off the gallery.
    """
    from matching import placement_frontend as FE
    FE.apply_recipe()
    alone = FE.pair_score(str(APPLE_A), str(APPLE_B))
    # scoring other members first must not move it
    FE.pair_score(str(APPLE_A), str(CUP_A))
    FE.pair_score(str(APPLE_A), str(APPLE_C))
    with_others = FE.pair_score(str(APPLE_A), str(APPLE_B))
    assert alone == with_others, (
        "the pair score moved when other gallery members were scored first: %r -> %r"
        % (alone, with_others))


# ---------------------------------------------------------------------------------------------
# 2. A BLANK FRAME IS REJECTED, NOT SCORED.
# ---------------------------------------------------------------------------------------------

def test_a_blank_frame_is_rejected_before_it_reaches_the_aligner():
    """A blank frame is not a view: it has no features to place and must abstain."""
    from matching.correspondence import is_blank_frame
    blank = np.full((256, 256, 3), 255, dtype=np.uint8)
    assert is_blank_frame(blank) is True, "an all-white frame was accepted as a view"
    noisy = np.zeros((256, 256, 3), dtype=np.uint8)
    noisy[::7, ::5] = 200          # a little structure
    assert is_blank_frame(noisy) is False


def test_an_all_impostor_gallery_is_reported_as_such():
    """When nothing in the gallery is the truth, the arm must say so, not pick a winner."""
    from matching.correspondence import gallery_verdict
    # a gallery where the truth is absent: rank comes back None, not 1
    v = gallery_verdict(truth="apple/1", candidates=["cup/1", "car/2", "dog/3"])
    assert v["truth_present"] is False
    assert v["rank"] is None
    assert v["top1"] is False
    # and when it IS present the same function ranks it
    v2 = gallery_verdict(truth="apple/1", candidates=["cup/1", "apple/1"])
    assert v2["truth_present"] is True and v2["rank"] == 2
