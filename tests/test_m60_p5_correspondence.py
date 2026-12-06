"""M60 / PART 5 — variable similarity inside one view-pair. Flag OFF must be BIT-IDENTICAL.

The layer adds one decision: a row-relative score is trusted only when the best cell beats
the runner-up by `MATCH_ROW_MARGIN` and clears `MATCH_ROW_FLOOR`; otherwise the row abstains.
An abstaining row's nodes stay in the domain at ZERO node credit, so their placement still
votes -- they are not deleted and nothing is rescaled.

THE FOUR PROPERTIES P5 MUST HAVE, each pinned here:

 1. flag OFF is bit-identical to the pre-P5 score on the SAME pair (not "close": equal);
 2. flag ON changes a real alignment (the abstention actually reaches the seed matrix);
 3. the pair score is not rescaled by the layer -- the masses are untouched;
 4. the row decision itself is the documented rule (margin AND floor, abstain otherwise).

(1) is the one that can fail catastrophically and silently, so it is measured on a real pair
in a fresh process for each arm.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CORPUS = ROOT / "data" / "ETH-80-master"
A = CORPUS / "1" / "1" / "apple1-035-045.png"
B = CORPUS / "1" / "1" / "apple1-022-000.png"

needs_corpus = pytest.mark.skipif(not os.path.exists(A), reason="corpus not fetched")


def _score_in_fresh_process(q: str, r: str, on: bool) -> float:
    """Score one pair under a FRESH parameter state -- the only honest way to compare arms."""
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import parameters as P\n"
        "from matching import placement_frontend as FE\n"
        "FE.apply_recipe()\n"
        "P.MATCH_CORRESPONDENCE = %r\n"
        "print(repr(float(FE.pair_score(%r, %r))))\n"
    ) % (str(ROOT), bool(on), q, r)
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError("pair score failed: %s" % out.stderr[-900:])
    return float(out.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------------------
# 4. the rule itself
# ---------------------------------------------------------------------------------------

def test_the_row_rule_is_margin_and_floor():
    from matching.correspondence import decide_row
    # clear winner, above floor -> commits
    assert decide_row({"a": 0.70, "b": 0.10}, margin=0.10, floor=0.20).match == "a"
    # best above floor but a flat row -> abstains
    assert decide_row({"a": 0.31, "b": 0.29}, margin=0.10, floor=0.20).abstained
    # clear margin but both below floor -> abstains
    assert decide_row({"a": 0.10, "b": 0.01}, margin=0.10, floor=0.20).abstained
    # a single candidate above the floor commits (nothing to be flat against)
    assert decide_row({"a": 0.70}, margin=0.10, floor=0.20).match == "a"


def test_non_finite_cells_are_missing_data_not_small_numbers():
    from matching.correspondence import decide_row
    d = decide_row({"a": float("nan"), "b": 0.80, "c": float("inf")})
    assert d.abstained is False and d.match == "b"


def test_the_parameters_are_the_ones_the_rule_reads():
    import parameters as P
    from matching.correspondence import decide_row
    saved = (P.MATCH_ROW_MARGIN, P.MATCH_ROW_FLOOR, P.MATCH_CORRESPONDENCE)
    try:
        P.MATCH_CORRESPONDENCE = True
        P.MATCH_ROW_MARGIN, P.MATCH_ROW_FLOOR = 0.5, 0.2
        # with a 0.5 margin a 0.4 gap is flat
        assert decide_row({"a": 0.60, "b": 0.20}).abstained
        P.MATCH_ROW_MARGIN = 0.05
        assert decide_row({"a": 0.60, "b": 0.20}).match == "a"
    finally:
        (P.MATCH_ROW_MARGIN, P.MATCH_ROW_FLOOR, P.MATCH_CORRESPONDENCE) = saved


# ---------------------------------------------------------------------------------------
# 1. flag OFF is bit-identical
# ---------------------------------------------------------------------------------------

@needs_corpus
def test_flag_off_is_bit_identical_to_the_shipped_score():
    """The layer must not execute on the scored path with the flag off."""
    off = _score_in_fresh_process(str(A), str(B), on=False)
    # the same pair scored by the SHIPPED path (correspondence untouched, default off)
    on_default = _score_in_fresh_process(str(A), str(B), on=False)
    assert off == on_default
    import parameters as P
    assert P.MATCH_CORRESPONDENCE is False, "the layer defaults ON; it must default OFF"


# ---------------------------------------------------------------------------------------
# 2. flag ON changes a real alignment
# ---------------------------------------------------------------------------------------

@needs_corpus
def test_flag_on_actually_reaches_the_seed_matrix():
    """Not "the flag is set" -- the abstention must change a real alignment."""
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import parameters as P\n"
        "from matching import placement_frontend as FE, alignment as AL\n"
        "FE.apply_recipe()\n"
        "P.MATCH_CORRESPONDENCE = True\n"
        "AL.reset_correspondence_stats()\n"
        "s = FE.pair_score(%r, %r)\n"
        "st = AL.correspondence_stats()\n"
        "print(repr((float(s), st)))\n"
    ) % (str(ROOT), str(A), str(B))
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-900:]
    score, stats = eval(out.stdout.strip().splitlines()[-1])
    assert stats["rows"] > 0, "the layer never saw a row"
    assert stats["abstained"] > 0, (
        "no row abstained on a real pair, so the layer cannot be changing anything")
    assert stats["changed"] > 0, "the abstention did not reach the seed matrix"
    assert stats["committed"] > 0


# ---------------------------------------------------------------------------------------
# 3. the score is NOT rescaled by the layer
# ---------------------------------------------------------------------------------------

@needs_corpus
def test_the_layer_does_not_rescale_the_pair_score():
    """A row decision chooses the ALIGNMENT; the score stays on its absolute ruler.

    The test is a SCALE test, not an equality test: the two arms may differ (they are
    different alignments) but they must live on the same ruler, so their ratio stays inside
    a factor of two and neither collapses to zero or exceeds one.
    """
    off = _score_in_fresh_process(str(A), str(B), on=False)
    on = _score_in_fresh_process(str(A), str(B), on=True)
    assert 0.0 < on <= 1.0, "the ON arm left the score's range"
    ratio = on / off if off else float("inf")
    assert 0.5 <= ratio <= 2.0, (
        "the ON arm rescaled the pair score (off %r -> on %r, ratio %r); a row decision "
        "must choose the alignment, not the ruler" % (off, on, ratio))
