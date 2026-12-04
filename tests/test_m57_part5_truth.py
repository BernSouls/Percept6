"""M57 / Part 5 -- the FRESH read's harness faults, each pinned by the artifact that exposed it.

These are regression tests for defects that produced a WRONG NUMBER rather than a crash, so
each one asserts the property the defect violated, on the rows that were actually written:

  * `truth` must be a statement about the OBJECT, not about the string.  A FRESH query is
    `class/instance-view`; its candidates are `class/instance`.  Comparing the two strings
    labelled every candidate of every FRESH query an impostor, and the read reported top-1
    0.0000 on both arms.
  * a resume must count a row as finished only when some line for it HOLDS A SCORE.  Counting
    every line made a killed row look done (never retried) and a scored row with a stale error
    line look unfinished (retried forever, 408 duplicate lines on disk).
  * a read with no truth-labelled row on any query must not report a top-1 at all.
  * `fresh_touched` must be true as soon as the look has STARTED, not when it finishes.

The tests read the shipped artifacts (`Topology/m57_part5_*.jsonl`), so they fail on the tree
that produced the bad numbers and pass on this one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "tools"))

import m57_part5 as P  # noqa: E402


def _rows(name):
    path = ROOT / "Topology" / name
    if not path.exists():
        pytest.skip("%s not present" % name)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_fresh_truth_is_about_the_object():
    """Every FRESH query must have EXACTLY ONE truth-labelled candidate per arm."""
    rows = [r for r in _rows("m57_part5_fresh.jsonl") if r.get("score") is not None]
    assert rows, "no scored FRESH rows"
    per = {}
    for r in rows:
        per.setdefault((r["combo"], r["query"]), []).append(r)
    for (combo, query), rr in per.items():
        truths = [r for r in rr if r.get("truth")]
        assert len(truths) == 1, (combo, query, [r["candidate"] for r in truths])
        #: and the label is the object rule, not the string rule
        assert truths[0]["candidate"] == P._object_of(query)


def test_object_of_strips_the_view_suffix():
    assert P._object_of("apple/2-090-180") == "apple/2"
    assert P._object_of("apple/2") == "apple/2"
    #: the string rule that shipped is wrong for exactly this pair
    assert not ("apple/2" == "apple/2-090-180")


def test_dev_relabel_is_a_noop_control():
    """CONTROL, passes on both trees by design: DEV's queries are `class/instance`, so the
    relabel must not touch a single DEV label.  It is the guard against "fixing" FRESH by
    quietly relabelling the split the choice was made on."""
    rows = [r for r in _rows("m57_part5_dev.jsonl") if r.get("score") is not None]
    bad = [r for r in rows if bool(r.get("truth")) != (r["candidate"] == r["query"])]
    assert not bad, bad[:3]


def test_resume_counts_a_row_finished_only_when_scored():
    """An error line is history, not a result; a scored key is never re-run."""
    scored = {"combo": "pooled_dice", "query": "a/1", "candidate": "a/1", "truth": True,
              "score": 0.9, "sec": 1.0}
    err = {"combo": "pooled_dice", "query": "a/2", "candidate": "a/1", "truth": False,
           "score": None, "error": "BrokenProcessPool('...')", "sec": 0.0}
    stale = dict(err, query="a/1")
    done = P._still_open([scored, err, stale])
    assert ("pooled_dice", "a/1", "a/1") in done          # scored once, stays done
    assert ("pooled_dice", "a/2", "a/1") not in done      # killed, still open


def test_summarise_refuses_an_all_impostor_read():
    """The exact shape that printed 0.0000 for both arms: scores, no truth rows."""
    rows = [{"combo": "pooled_dice", "query": "apple/2-000-000", "candidate": "apple/%d" % i,
             "truth": False, "score": 1.0 - i / 100.0, "sec": 1.0} for i in range(1, 9)]
    with pytest.raises(SystemExit):
        P.summarise(rows, ["pooled_dice"], ["apple/2-000-000"])


def test_choice_records_the_look_and_the_verdict():
    ch = json.loads((ROOT / "Topology" / "m57_part5_choice.json").read_text())
    #: the look has started, so no second look may run
    assert ch["fresh_touched"] is True
    fr = ch["fresh_result"]
    assert fr["complete"] is True and fr["missing_queries"] == {}
    #: the pre-registered rule, applied to a whole read
    assert fr["delta_winner_minus_pooled_dice"]["n"] == 40
    ci = fr["delta_winner_minus_pooled_dice"]["ci"]
    assert fr["default_changes"] is bool(ci[0] > 0.0)
    assert fr["default_changes"] is False      # CI includes zero => the default stays


#: ---------------------------------------------------------------- Part 6's one ladder

def test_part6_uses_the_frozen_gap_ladder():
    """Part 6 must not carry its own copy of the bins: the frozen ladder has a B1 ((0, 15]),
    and the inline rule it replaced had none, filing a one-degree gap as B2."""
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import m57_part6_read as R
    import m57_splits as S
    rows = [{"rank": 1, "gap": g} for g in (0.0, 1.0, 20.0, 44.0, 50.0, 70.0, 91.0)]
    got = sorted(R._by_gap(rows))
    want = sorted({S.gap_bin(g) for g in (0.0, 1.0, 20.0, 44.0, 50.0, 70.0, 91.0)})
    assert got == want, (got, want)
    assert "B1" in got
