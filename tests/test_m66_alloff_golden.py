"""[M66 / Step 1, done-criterion (a)] the all-OFF identity golden, 0/96.

`tests/golden/m66_alloff_a2f4cbb.json` was frozen from a CLEAN TEMP WORKTREE of
`a2f4cbb` (the commit that still had the pre-Step-1 swap pass: cands hoisted
outside the sweep loop + `swap_pass_index` rotation) running the plan-§5.1
worlds.  Step 1 restored the Stage-5 shape -- `_swap_candidates(mp)` recomputed
INSIDE every sweep on both paths -- so the CURRENT aligner must reproduce every
row: 16 seeds x 3 sizes x share {0.0, 0.10} = 96 rows, zero differences on
mapping / rounds_used / budget_exhausted.

The golden has teeth: the hoisted pre-Step-1 code differs from it on 25 of the
96 rows (measured when the golden was generated), so re-introducing the hoist
fails this test.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "golden")]

import parameters as P                                                       # noqa: E402
from matching.alignment import global_consistency_alignment as gca           # noqa: E402
from m66_alloff_world import run_one, GOLDEN_FIELDS                          # noqa: E402

GOLDEN = os.path.join(ROOT, "tests", "golden", "m66_alloff_a2f4cbb.json")

#: Everything that could move the all-OFF path out from under the golden: pinned
#: to the shipped defaults for the duration (the generator ran in a clean
#: process with exactly these values), restored afterwards so the rest of the
#: battery never sees this test's state.
_PINNED_DEFAULTS = {
    "MATCH_S6_SWAP_COUNTER": False,
    "MATCH_S6_SWAP_BUDGET_SHARE": 0.0,
    "MATCH_S6_FEATURE_EVIDENCE": False,
    "MATCH_S6_COHORT_LIVE": False,
    "MATCH_ALIGN_RELATIONAL_SEED": False,
    "MATCH_ALIGN_SPARSE": False,
    "MATCH_ALIGN_BUDGET_REFINEMENT_ONLY": True,
    "MATCH_DEGREE0_PAIR_USES_APPEARANCE": False,
    "MATCH_UNMATCHED_COST_DERIVED": False,
}


@contextlib.contextmanager
def _pinned_params():
    saved = {k: getattr(P, k, None) for k in _PINNED_DEFAULTS}
    for k, v in _PINNED_DEFAULTS.items():
        setattr(P, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(P, k, v)


def _load() -> dict:
    with open(GOLDEN) as f:
        return json.load(f)


def test_golden_freeze_is_the_complete_a2f4cbb_96():
    d = _load()
    assert d["schema"] == "m66-alloff-golden-v1"
    assert d["source_commit"].startswith("a2f4cbb")
    assert d["n_rows"] == 96 == len(d["rows"])
    keys = {(r["share"], r["n"], r["seed"]) for r in d["rows"]}
    assert len(keys) == 96, "duplicate or missing (share, n, seed) configs"
    for r in d["rows"]:
        assert set(GOLDEN_FIELDS) <= set(r)
        assert set(map(int, r["mapping"])) <= set(range(r["n"]))
        assert set(r["mapping"].values()) <= set(range(1000, 1000 + r["n"]))


def test_current_aligner_reproduces_the_a2f4cbb_golden_0_of_96():
    d = _load()
    diffs = []
    with _pinned_params():
        for g in d["rows"]:
            cur = run_one(gca, P, g["share"], (g["n"], g["ties"], g["budget"]),
                          g["seed"])
            for f in GOLDEN_FIELDS:
                if cur[f] != g[f]:
                    diffs.append((g["share"], g["n"], g["seed"], f,
                                  g[f], cur[f]))
    assert diffs == [], (
        "%d/288 field differences vs the a2f4cbb golden (Step 1 must keep the "
        "all-OFF path bit-identical to Stage 5): %s" % (len(diffs), diffs[:8]))
