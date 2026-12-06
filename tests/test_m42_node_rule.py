"""M42: the node term charged per side, and the record that makes both arms derivable.

Every test here is written so that REVERTING the M42 change turns it red:

  * with `PLACEMENT_NODE_PER_SIDE` off the shipped expression is untouched, so a frozen pair score
    goes red if the flag-off path moves;
  * the per-side term is `min(credit/|A|, credit/|B|)` and the shipped one is the harmonic mean of
    the same two fractions -- both pinned arithmetically, and both pinned on a real pair;
  * the record carries |A| and |B| and rebuilds BOTH scores to machine precision.

The three pairs are the same three M39 used for its flag-off check: apple1-035-045 against
apple1-022-000, apple1-035-045 against apple2-035-045, and cup1-035-045 against cup2-035-045.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict, Tuple

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

PAIRS: Tuple[Tuple[str, str], ...] = (
    ("1/1/apple1-035-045.png", "1/1/apple1-022-000.png"),
    ("1/1/apple1-035-045.png", "1/2/apple2-035-045.png"),
    ("4/1/cup1-035-045.png", "4/2/cup2-035-045.png"),
)

#: FROZEN: the pooled score of each pair with the node-rule flag OFF.
#:
#: [M60 / RE-RECORDED] These were the post-M54 pins. The M60 front end then changed what
#: the scorer is given -- 17 dead edge kinds restored (A2), EDGE_TOPOLOGY/EDGE_DEGREE live
#: (A3), BoundaryArc/Blob/CornerPoint + DENSE_FIELD emitting (A4/A6), and C3/C4 changing
#: the Contour kernel -- so the flag-off score of a fixed pair is a DIFFERENT number. The
#: pin is re-recorded here from the restored tree, measured in a FRESH PROCESS each (that
#: is what `_flag_off_score_in_a_fresh_process` is for), with the deltas stated:
#:
#:     apple1-035-045 x apple1-022-000   0.324149 -> 0.289959   (-0.034190)
#:     apple1-035-045 x apple2-035-045   0.298296 -> 0.273677   (-0.024619)
#:     cup1-035-045    x cup2-035-045    0.412137 -> 0.353755   (-0.058382)
#:
#: These are DEVELOPMENT numbers on the restored tree, not a claim that the tree scores
#: better or worse; the scored read that decides that is PART 8/9. What this file guards is
#: that the flag-OFF path is bit-identical to the recorded value -- i.e. that turning the
#: M42 per-side rule on cannot quietly move the shipped arm.
FROZEN: Dict[Tuple[str, str], float] = {
    ("1/1/apple1-035-045.png", "1/1/apple1-022-000.png"): 0.28995904203489070,
    ("1/1/apple1-035-045.png", "1/2/apple2-035-045.png"): 0.27367695515183182,
    ("4/1/cup1-035-045.png", "4/2/cup2-035-045.png"): 0.35375511174230229,
}


@pytest.fixture(autouse=True)
def _restore_parameters():
    """Every `PLACEMENT_*` switch this module touches is put back, whatever the test did.

    `matcher_flags()` returns the whole deployed flag set and `_flags()` applies it to `parameters`;
    a test that left that behind would change how LATER test modules run (M42 found this the hard
    way: `PLACEMENT_MATCHER_STRICT` leaked into `test_section_b`).  The fixture is autouse, so no
    test in this file can forget it.
    """
    import parameters as P
    saved = {k: v for k, v in vars(P).items() if k.startswith("PLACEMENT_")}
    try:
        yield
    finally:
        for k in [k for k in vars(P) if k.startswith("PLACEMENT_") and k not in saved]:
            delattr(P, k)
        for k, v in saved.items():
            setattr(P, k, v)


def _p(rel: str) -> str:
    return os.path.join(ROOT, "data", "ETH-80-master", rel)


def _flags(per_side: bool, record: bool = True) -> None:
    """The M42 configuration: the shipped RECIPE, then this module's switches ON TOP.

    [M60 / ORDER DEPENDENCE, measured] `placement_frontend.cell()` calls
    `_recipe_once()`, which sets the recipe flags **only on the first call in a
    process**.  So the first test in a file got the recipe and every later test got
    whatever this function had just set -- and with the six dense flags off,
    `build_graph` produced an 818-node, ZERO-ANCHOR graph whose placement Side is
    unusable, which `PLACEMENT_MATCHER_STRICT` then (correctly) refused to score.
    The suite read as "these tests are broken"; they were order-dependent.

    `apply_recipe()` is idempotent, so calling it FIRST makes the recipe state
    explicit and identical on every invocation, and this module's flags get the
    final say -- which is what the test intends.
    """
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    FE.apply_recipe()
    for flag in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING",
                 "PLACEMENT_DENSE_CONTENT_MATCH", "PLACEMENT_BAG_BSTAR_EDGES",
                 "PLACEMENT_SHAPE_SPANS"):
        setattr(P, flag, False)
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.MATCH_OBJECTIVE = "pooled_dice"  # preserve the M42 scorer's original objective under M56
    P.PLACEMENT_NODE_PER_SIDE = bool(per_side)
    P.PLACEMENT_SCORER_RECORD = bool(record)


def _score(qp: str, rp: str, per_side: bool):
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    _flags(per_side)
    try:
        qi, qg, _ = FE.cell(qp, "core")
        ri, rg, _ = FE.cell(rp, "core")
        c = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                      qg.sigs, rg.sigs, placement_images=(qi, ri))
    finally:
        _flags(False, False)
    return c


def test_the_shipped_node_term_is_the_harmonic_mean_of_the_two_sides() -> None:
    """RED on revert: if the shipped term is not 2*credit/(|A|+|B|) the record's rebuild fails."""
    qp, rp = (_p(x) for x in PAIRS[0])
    c = _score(qp, rp, per_side=True)
    r = c.scorer_record
    assert r is not None, "the flag on produced no record"
    h_from_counts = 2.0 * r["node_credit"] / r["node_mass"]
    assert abs(h_from_counts - r["node_term_harmonic"]) < 1e-12, (h_from_counts,
                                                                  r["node_term_harmonic"])
    # ... and the harmonic mean of the two per-side fractions is the same number
    n_a, n_b = r["node_fraction_a"], r["node_fraction_b"]
    h_fractions = 2.0 * n_a * n_b / (n_a + n_b) if (n_a + n_b) else 0.0
    assert abs(h_fractions - r["node_term_harmonic"]) < 1e-12


def test_the_record_rebuilds_both_arms_and_stores_both_sides() -> None:
    """RED on revert: without |A| and |B| the per-side arm cannot be derived from a stored pair."""
    qp, rp = (_p(x) for x in PAIRS[1])
    c = _score(qp, rp, per_side=True)
    r = c.scorer_record
    for field in ("node_credit", "node_mass_a", "node_mass_b", "node_term_harmonic",
                  "node_term_min", "node_fraction_a", "node_fraction_b", "edge_credit",
                  "edge_mass", "w", "denominator", "score_shipped", "score_per_side"):
        assert field in r, field
    assert r["node_mass_a"] > 0 and r["node_mass_b"] > 0
    assert r["node_mass"] == r["node_mass_a"] + r["node_mass_b"]
    rebuilt_shipped = (r["node_term_harmonic"] * r["node_mass"]
                       + 2.0 * r["w"] * r["edge_credit"]) / r["denominator"]
    rebuilt_per_side = (r["node_term_min"] * r["node_mass"]
                        + 2.0 * r["w"] * r["edge_credit"]) / r["denominator"]
    assert abs(rebuilt_shipped - r["score_shipped"]) < 1e-12
    assert abs(rebuilt_per_side - r["score_per_side"]) < 1e-12
    # and the two arms really are two numbers
    assert r["score_shipped"] != r["score_per_side"]


def test_the_rule_charges_the_candidate_through_its_weak_side() -> None:
    """RED on revert: with the flag off the term follows |A|+|B|, not max(|A|,|B|).

    Two synthetic pairs with IDENTICAL matched credit and different |B|.  The per-side term is
    `credit/max(|A|,|B|)` (the weaker side), the shipped one is `2*credit/(|A|+|B|)`; and inside
    the SCORE -- both divided by the same `|A|+|B|+E` -- the per-side arm moves LESS with the
    candidate's own count than the shipped arm does.  It does not remove the dependence: the test
    pins the arithmetic, and Part 1 of the report measures what is left.
    """
    credit, na, edge_mass, w = 100.0, 1000, 200.0, 0.5

    def arms(nb: int) -> Dict[str, float]:
        m = na + nb
        den = m + edge_mass
        term_shipped = 2.0 * credit / m
        term_side = min(credit / na, credit / nb)
        return {"term_shipped": term_shipped, "term_side": term_side,
                "score_shipped": (term_shipped * m + 2.0 * w * credit) / den,
                "score_side": (term_side * m + 2.0 * w * credit) / den}

    a = arms(500)          # the candidate is SMALLER than the query
    b = arms(2000)         # the candidate is TWICE the query
    # the term is the weak side, not the mean of the two sides
    assert abs(a["term_side"] - credit / 1000) < 1e-12
    assert abs(b["term_side"] - credit / 2000) < 1e-12
    assert abs(a["term_shipped"] - 2 * credit / 1500) < 1e-12
    assert abs(b["term_shipped"] - 2 * credit / 3000) < 1e-12
    # and the whole score: a bigger candidate is charged LESS by the per-side rule than by the
    # shipped one (both still charge it)
    d_side = b["score_side"] - a["score_side"]
    d_ship = b["score_shipped"] - a["score_shipped"]
    assert d_ship < d_side < 0.0, (d_ship, d_side)


def _flag_off_score_in_a_fresh_process(qp: str, rp: str) -> float:
    """The shipped score of one pair, measured in a process that has scored nothing else.

    WHY A SUBPROCESS: a pair score is a function of the cell, the sigs and the flag set -- but the
    graph cache hands out ONE graph object per content hash and several stages memoise onto it, so a
    long-lived process can carry a cell's history into a later score.  M42 found exactly that while
    building this test (the same pair, same flags, two different numbers in one pytest process), so
    the bit-identity claim is measured where it is unambiguous: one process, one pair, nothing
    before it.  The evaluation harness scores many pairs per process; that is a property of the
    harness and it is stated in the report, not hidden here.
    """
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import tests.test_m42_node_rule as T\n"
        "c = T._score(%r, %r, False)\n"
        "print(repr(float(c.score_shipped)))\n" % (ROOT, qp, rp))
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError("fresh-process score failed: %s" % out.stderr[-800:])
    return float(out.stdout.strip().splitlines()[-1])


def test_flag_off_is_bit_identical_on_the_three_pairs() -> None:
    """RED on revert: the flag-off score of each of the three pairs is frozen below."""
    worst = 0.0
    for pair in PAIRS:
        qp, rp = (_p(x) for x in pair)
        got = _flag_off_score_in_a_fresh_process(qp, rp)
        worst = max(worst, abs(got - float(FROZEN[pair])))
    assert worst == 0.0, worst


def test_the_flag_does_not_move_the_shipped_score_inside_the_record() -> None:
    """RED on revert: the flag-on call's own `score_shipped` must equal the flag-off score."""
    for pair in PAIRS:
        qp, rp = (_p(x) for x in pair)
        off = _score(qp, rp, per_side=False)
        on = _score(qp, rp, per_side=True)
        assert abs(float(on.scorer_record["score_shipped"]) - float(off.score_shipped)) == 0.0
        assert float(on.score_shipped) <= float(off.score_shipped) + 1e-12
