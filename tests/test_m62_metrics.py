"""M62 / M1b -- the metrics module MUST group by (query, bin), never by query alone.

F6: the M61 Stage A analyser grouped by query only for the "ALL" scope, pooling the three bins of
an object into one object-level number and mis-labelling it as per-query retrieval. These tests
pin the (query, bin) grouping and fail if it is ever relaxed to query-only.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import m62_metrics as M


def _rows(query, bin, truth_idx, n=8):
    """n candidates for (query, bin); the candidate at `truth_idx` is the truth."""
    out = []
    for i in range(n):
        out.append({"query": query, "bin": bin, "is_truth": i == truth_idx,
                    "score": 1.0 - i * 0.1})
    return out


def test_groups_by_query_and_bin_not_query_alone():
    """Two bins of the SAME query must be SEPARATE groups, not merged."""
    rows = _rows("apple/1", "N", 0) + _rows("apple/1", "M", 7)
    g = M.groups(rows, 8)
    assert ("apple/1", "N") in g and ("apple/1", "M") in g
    #: if grouping were by query alone, there would be ONE group of 16, not two of 8
    assert len(g) == 2, "grouping collapsed the two bins of one query into one group"
    assert all(len(v) == 8 for v in g.values())


def test_groups_asserts_candidate_count():
    """A group with the wrong candidate count must raise, not silently pass."""
    rows = _rows("apple/1", "N", 0, n=7)  # one short
    try:
        M.groups(rows, 8)
    except AssertionError:
        return
    raise AssertionError("groups() did NOT raise on a group with 7 candidates (expected 8)")


def test_per_group_separates_bins():
    """per_group must report one entry per (query, bin), with per-bin top-1."""
    rows = _rows("apple/1", "N", 0) + _rows("apple/1", "M", 7) + _rows("car/1", "N", 3)
    pg = M.per_group(rows, "score")
    keys = {(x["query"], x["bin"]) for x in pg}
    assert keys == {("apple/1", "N"), ("apple/1", "M"), ("car/1", "N")}
    #: the N bin of apple/1 has truth at rank 1 -> top1_rankable 1; M has truth at rank 8 -> 0
    n_entry = next(x for x in pg if x["query"] == "apple/1" and x["bin"] == "N")
    m_entry = next(x for x in pg if x["query"] == "apple/1" and x["bin"] == "M")
    assert n_entry["top1_rankable"] == 1
    assert m_entry["top1_rankable"] == 0


def test_aggregate_per_bin_not_pooled():
    """aggregate must report per-bin AUCs separately, not one pooled number."""
    rows = _rows("apple/1", "N", 0) + _rows("apple/1", "M", 7)
    agg = M.aggregate(rows, "score")
    assert set(agg["per_bin"]) == {"N", "M", "F"}
    assert agg["per_bin"]["N"]["auc"] == 1.0      # truth ranked first
    assert agg["per_bin"]["M"]["auc"] == 0.0      # truth ranked last
    #: the pooled mean must NOT be reported as a single per-query number
    assert agg["auc_mean"] is not None


def test_channel_auc_reads_four_channels():
    """channel_auc reads the four term channels; place None must not crash."""
    rows = []
    for i in range(8):
        rows.append({"query": "apple/1", "bin": "N", "is_truth": i == 0,
                     "score": 1.0 - i * 0.1, "node_query": 1.0 - i * 0.1,
                     "node_stored": 1.0 - i * 0.1, "edge": 1.0 - i * 0.1,
                     "place": None})
    for ch in ("node_query", "node_stored", "edge"):
        assert M.channel_auc(rows, ch) == 1.0
    assert M.channel_auc(rows, "place") is None
