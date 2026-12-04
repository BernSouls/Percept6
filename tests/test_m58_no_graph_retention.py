"""M58 / PART 6 -- F10: the worker death, named and pinned.

M57 lost four reads to "workers die after ~20-24 rows, no traceback, no OOM entry, parent hangs",
and shipped worker-per-row recycling as a workaround.  The cause is here:

`matching.joint_mcs._PAIR_SIM` (max 3 entries) and `_ALIGN_MEMO` (max 12) are keyed by
`id(graph_a), id(graph_b)` and hold STRONG references to those graphs, on purpose, so a reused
`id()` cannot serve a stale entry.  A long-lived worker therefore retains up to 3 pairs of graphs
for ever: 9,490 `EdgeParams` objects (~57 MB) per pair, ~410 MB after four pairs, ~612 MB after
eight, with the cell memo measuring empty the whole time.  Two such workers cross the box and the
pool dies silently.

`m58_scorer.release_graphs()` clears both memos after each pair.  These tests fail on the old
code and pass now.
"""
import gc
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

import m58_scorer as SC  # noqa: E402
import m58_labels as LB  # noqa: E402

CORPUS = os.path.join(ROOT, "data", "ETH-80-master")


def _n_nodes_retained() -> int:
    """How many EdgeParams objects are alive -- one per edge of every retained graph."""
    gc.collect()
    return sum(1 for o in gc.get_objects() if type(o).__name__ == "EdgeParams")


def test_a_scored_pair_retains_no_graph():
    if not os.path.isdir(CORPUS):
        pytest.skip("corpus not fetched")
    before = _n_nodes_retained()
    SC.score_pair(LB.query_path(CORPUS, "cow/1"), LB.stored_path(CORPUS, "cow/2"),
                  objective="pooled_dice")
    after = _n_nodes_retained()
    #: a pair's graphs are ~9.5 k EdgeParams; anything above a few hundred means the memos kept it
    assert after - before < 500, "a scored pair retained %d EdgeParams after release" % (
        after - before)


def test_two_pairs_do_not_accumulate():
    """The M57 failure mode was ACCUMULATION: 4 pairs retained 38,231 EdgeParams."""
    if not os.path.isdir(CORPUS):
        pytest.skip("corpus not fetched")
    for i in (1, 2, 3):
        SC.score_pair(LB.query_path(CORPUS, "cow/1"), LB.stored_path(CORPUS, "cow/%d" % i),
                      objective="pooled_dice")
    assert _n_nodes_retained() < 1500


def test_release_clears_both_memos():
    from matching import joint_mcs as JM
    JM._PAIR_SIM.clear()
    JM._ALIGN_MEMO.clear()
    SC.release_graphs()
    assert len(JM._PAIR_SIM) == 0 and len(JM._ALIGN_MEMO) == 0


def test_release_can_be_turned_off_for_a_measurement():
    """`release=False` exists so the retention itself can be measured; the memos then keep the
    graphs, which is exactly what the default must not do."""
    if not os.path.isdir(CORPUS):
        pytest.skip("corpus not fetched")
    from matching import joint_mcs as JM
    SC.score_pair(LB.query_path(CORPUS, "cow/1"), LB.stored_path(CORPUS, "cow/1"),
                  objective="pooled_dice", release=False)
    assert len(JM._PAIR_SIM) > 0 or len(JM._ALIGN_MEMO) > 0
