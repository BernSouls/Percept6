"""M58 / PART 0b -- ONE scorer config, proven against the deployed path, bit-for-bit.

The defect (F9a/F9b): Part 6 set no M19 flags (so `PLACEMENT_MATCHER_ENABLED` fell back to its
env default, False) and Part 5 set `SCORE_EVIDENCE=True` with `SCORE_WEIGHT=0.0` and read
`score_shipped` -- a flag that did nothing next to a number that ignored it.  These tests pin the
shared config so a read cannot silently drift from the deployed scorer again.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

import m58_scorer as SC  # noqa: E402

CORPUS = os.path.join(ROOT, "data", "ETH-80-master")
Q = os.path.join(CORPUS, "3", "1", "cow1-090-022.png")
R = os.path.join(CORPUS, "3", "2", "cow2-000-000.png")

#: one row, measured once on this tree.  The exact float is recorded so a change to the shipped
#: path cannot pass silently.
#:
#: [M58 / PART 4 -- RE-RECORDED, WITH THE REASON]  This was 0.23921289326535364, measured in PART
#: 0b.  It is now 0.30188827668640017, and the movement is NOT a change to the pooled arm's
#: arithmetic -- it is PART 2 changing the GRAPHS the arm is handed:
#:   * PART 2c replaced the fixed 6x6 content grid with content-driven seeds (12 -> 26 dense nodes);
#:   * PART 2d raised the channel candidate cap to its measured p95 (2000 -> 9712).
#: Node counts on this pair: 1,359/1,072 (PART 0b) -> 1,345/1,063.
#: The test's PURPOSE is unchanged and still served: this exact float is a tripwire for unintended
#: drift in the shipped path.  What it cannot do is compare across a deliberate representation
#: change, and re-recording it is the honest way to say so -- a tolerance wide enough to hide both
#: would have hidden the next real drift too.  (Measured twice, in two independent sandboxes, to
#: the same 17 digits.)
#: [M60 -- RE-RECORDED AGAIN, WITH THE REASON]  The tripwire moved a second time:
#: 0.30188827668640017 -> 0.2413755728810158 on this tree.  Same cause and same verdict as the
#: re-record above: the M60 front end changed the GRAPHS the arm is handed, not the pooled
#: arithmetic.  What changed on this pair specifically:
#:   * A2 restored 17 dead edge kinds and gave per-anchor quadrature (Contour 0 -> 24 nodes);
#:   * A3 made 2-D anchors real positions (EDGE_TOPOLOGY 0 -> 76, EDGE_DEGREE 0 -> 17);
#:   * A4/A6 emit BoundaryArc, Blob, CornerPoint and the joined DENSE_FIELD, and every one of
#:     them now has a calibrated null;
#:   * C3/C4 rebuilt the Contour kernel (neutral curvature abstains; a null now digests the
#:     kernel, so a stale profile cannot be served for a changed scorer).
#: Evidence on this pair: 338 nodes judged, term -0.057928.  The file's purpose is unchanged --
#: an exact float is a tripwire for UNINTENDED drift in the shipped path, and a tolerance wide
#: enough to absorb a deliberate representation change would have absorbed the next real drift
#: with it.  The chain of recorded values stays in the file so a reader can see what moved.
PARITY_ROW = {"q": Q, "r": R, "score": 0.2413755728810158,
              #: the values earlier missions recorded, kept so a reader can see WHAT moved
              "m58_part0b_score": 0.23921289326535364,
              "m58_part4_score": 0.30188827668640017}


@pytest.fixture(scope="module")
def row():
    if not (os.path.exists(Q) and os.path.exists(R)):
        pytest.skip("corpus not fetched")
    return SC.score_pair(Q, R)


def test_flags_are_the_deployed_flags(row):
    f = row["flags"]
    assert f["PLACEMENT_MATCHER_ENABLED"] is True
    assert f["PLACEMENT_MATCHER_STRICT"] is True
    assert f["PLACEMENT_SCORE_EVIDENCE"] is True
    #: F9b: the weight is set WITH the flag, at the M19 bundle's value
    assert f["PLACEMENT_SCORE_WEIGHT"] == pytest.approx(SC.shipped_weight())
    assert SC.shipped_weight() == 0.375


def test_evidence_flag_cannot_be_on_with_zero_weight(row):
    """The exact M57 bug: EVIDENCE=True + WEIGHT=0.0 is a flag that does nothing."""
    assert row["weight"] > 0.0
    off = SC.score_pair(Q, R, evidence=False)
    assert off["weight"] == 0.0 and off["evidence_on"] is False


def test_score_reproduces_the_recorded_row(row):
    assert row["score"] == PARITY_ROW["score"]


def test_placed_only_and_joined_agree_under_pooled_dice(row):
    """`joined=False` is the M57 harnesses' graph view; under the shipped objective it must
    give the same number, or the two missions' rows were never comparable."""
    alt = SC.score_pair(Q, R, joined=False)
    assert abs(alt["score"] - row["score"]) < 1e-12


def test_evidence_is_reported_and_nonzero(row):
    """The shipped term is not dead: this pair judges hundreds of nodes and the term is not 0."""
    assert row["evidence_judged"] > 0
    assert abs(row["evidence"]) > 1e-6
