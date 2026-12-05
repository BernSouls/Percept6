"""M58 / PART 4 + PART 5 -- the FRESH headline, and the rule that decides the default.

THE HEADLINE (B0 excluded per R6; with-B0 is a labelled leakage column only, because at gap 0 the
stored view IS the query view and scoring that as retrieval is scoring a coincidence):

    chance_m57  n=32  top-1 0.6250  AUC 0.8839   | B0 leak 1.0000 (n=8)
                bins B2 .750  B3 .625  B4 .500  B5 .625
    pooled_dice n=32  top-1 0.28125 AUC 0.7009   | B0 leak 1.0000 (n=8)
                bins B2 .500  B3 .125  B4 .250  B5 .250

THE PRE-REGISTERED RULE (PART 5), stated in `parameters/_text.py` BEFORE this read ran:
"the default changes only after a strict win".  Measured paired per-query delta on top-1:

    +0.34375   bootstrap CI [+0.15625, +0.53125]   n=32

The CI excludes zero with margin and the sign holds in every non-leak bin.

PER-TERM, POOLED OVER THE SAME 32 QUERIES (`m58_perterm.py`):
    chance_m57  score 0.884 | node_stored 0.871 | edge 0.826 | place 0.629 | node_query 0.621
    pooled_dice score 0.701
Two PART 3 claims did NOT survive the population and are corrected, not dropped: place 0.7619 on
three queries -> 0.629 pooled (the WEAKEST of four terms), and edge "actively misleading" (0.3810)
-> 0.826.  PART 3 said three queries is three queries; this is what that warning was for.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

REPORT = os.path.join(ROOT, "Topology", "m58_fresh_report_post_fix.json")
ROWS = os.path.join(ROOT, "Topology", "m58_read_rows.jsonl")


@pytest.mark.skipif(not os.path.exists(REPORT), reason="FRESH report not built")
def test_the_headline_excludes_b0_and_both_arms_are_complete():
    d = json.load(open(REPORT, encoding="utf-8"))
    for arm in ("chance_m57", "pooled_dice"):
        h = d["arms"][arm]["headline_no_b0"]
        assert h["n"] == 32, "%s headline has %r queries" % (arm, h["n"])
        assert h["missing"] == []
    assert d["arms"]["chance_m57"]["by_bin"]["B0"]["leak"] is True


@pytest.mark.skipif(not os.path.exists(REPORT), reason="FRESH report not built")
def test_the_two_arms_separate_by_the_recorded_margin():
    d = json.load(open(REPORT, encoding="utf-8"))
    a = d["arms"]["chance_m57"]["headline_no_b0"]["top1"]
    b = d["arms"]["pooled_dice"]["headline_no_b0"]["top1"]
    assert abs(a - 0.6250) < 1e-9, a
    assert abs(b - 0.28125) < 1e-9, b
    assert a - b > 0.30


@pytest.mark.skipif(not os.path.exists(ROWS), reason="rows not present")
def test_every_fresh_query_has_a_complete_row_in_both_arms():
    import m58_labels as LB
    need = set(LB.split_queries("fresh"))
    rows = [json.loads(l) for l in open(ROWS, encoding="utf-8") if l.strip()]
    for arm in ("chance_m57", "pooled_dice"):
        got = {r["query"] for r in rows if r.get("arm") == arm and r.get("n") == 8}
        assert not (need - got), "%s missing %r" % (arm, sorted(need - got))


@pytest.mark.skipif(not os.path.exists(ROWS), reason="rows not present")
def test_the_paired_delta_ci_excludes_zero():
    """PART 5's rule, computed here rather than trusted from a docstring."""
    import m58_report as R
    qs = list(json.load(open(os.path.join(ROOT, "Topology", "m57_splits.json"),
                             encoding="utf-8"))["fresh"])
    d = R.paired_delta(R.load_rows(ROWS), "chance_m57", "pooled_dice", qs)
    assert d["n"] == 32
    assert d["ci"][0] > 0.0, "the CI includes zero: the default must NOT change on this evidence"
    assert abs(d["delta"] - 0.34375) < 1e-9


def test_the_summariser_reads_both_row_shapes():
    """The defect that made a full read summarise to n=0: two harnesses, two row shapes."""
    import inspect
    import m58_report as R
    src = inspect.getsource(R._explode)
    assert '"candidates"' in src and '"candidate"' in src
    rows = [{"arm": "a", "query": "q", "candidates": {
        "x/1": {"score": 0.9}, "y/1": {"score": 0.1}}}]
    ex = R._explode(rows)
    assert len(ex) == 2 and {e["candidate"] for e in ex} == {"x/1", "y/1"}


def test_the_default_objective_is_the_one_the_rule_selected():
    """PART 5: the default follows the CI rule, and the parameter says what it was measured on."""
    import parameters as P
    assert P.MATCH_OBJECTIVE == "chance_corrected"
    src = open(os.path.join(ROOT, "parameters", "_text.py"), encoding="utf-8").read()
    i = src.index('MATCH_OBJECTIVE: str = "chance_corrected"')
    block = src[max(0, i - 2600):i]
    assert "PRE-REGISTERED RULE FIRED" in block
    assert "0.6250" in block and "0.28125" in block
    assert "+0.34375" in block and "[+0.15625, +0.53125]" in block
    #: [M60 / PART 1b] the block used to assert "SINGLE LOOK"; that claim was FALSE (FRESH was
    #: read several times) and is now corrected IN PLACE.  The block must still carry the
    #: measurement AND must now say the evidence is development, not confirmation.
    assert "DEVELOPMENT, NOT CONFIRMATION" in block
    assert "read SEVERAL times" in block


def test_the_rule_is_cited_and_not_paraphrased_after_the_fact():
    """The rule was in this comment BEFORE the read; the comment must still show it."""
    src = open(os.path.join(ROOT, "parameters", "_text.py"), encoding="utf-8").read()
    assert "changes only after a strict win" in src.replace("\n#: ", " ")
