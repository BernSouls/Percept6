"""Fast contract tests for the M55b failure label."""
from __future__ import annotations

from Topology.m55b_part1_autopsy_arms import _classify_failure


def _arms(**wins):
    names = ("pooled_all", "separate_term", "gamma_0.5", "gamma_0.0", "checkable",
             "per_side", "node_only", "presence_not_ev", "edge_only")
    return {name: {"truth_wins": bool(wins.get(name, False))} for name in names}


def test_only_thinning_separate_term_or_checkable_can_label_normalization():
    assert _classify_failure(False, _arms(node_only=True, per_side=True,
                                         **{"gamma_0.0": True}))[0] == "SIGNAL"
    assert _classify_failure(False, _arms(separate_term=True))[0] == "NORMALIZATION"
    assert _classify_failure(False, _arms(checkable=True))[0] == "NORMALIZATION"
    assert _classify_failure(True, _arms())[0] == "NORMALIZATION"


def test_diagnostic_only_flips_do_not_enter_normalization_flip_list():
    kind, flips, normalization_flips = _classify_failure(
        False, _arms(node_only=True, per_side=True, edge_only=True, pooled_all=True,
                     presence_not_ev=True,
                     **{"gamma_0.0": True, "gamma_0.5": True}))
    assert kind == "SIGNAL"
    assert set(flips) == {
        "pooled_all", "gamma_0.5", "gamma_0.0", "per_side", "node_only",
        "presence_not_ev", "edge_only",
    }
    assert normalization_flips == []
