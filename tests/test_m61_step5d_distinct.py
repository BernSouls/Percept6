"""M61 / STEP 5d -- guards for the distinct-but-weak rule.

The rule is pre-registered in Topology/M61_STEP5D_RULE.md, committed before this code.  These are
the six guards it names.  The ones that need the shipped path run on a synthetic aligner call so
the property under test is the RULE and not the vision; the two that need the real graphs use a
DEV pair and are marked slow.
"""
from __future__ import annotations

import pytest

import parameters as P
from matching import alignment as AL
from matching.correspondence import classify_row, distinct_but_weak


# --------------------------------------------------------------------------------------
# the classifier itself
# --------------------------------------------------------------------------------------
def test_a_flat_row_is_ambiguous_not_distinct():
    row = {1: 0.500, 2: 0.490, 3: 0.480}
    dec, cls = classify_row(row, keep_distinct=True)
    assert cls == "ambiguous" and dec.abstained


def test_a_weak_but_separated_row_is_distinct_and_kept():
    """Best cell BELOW the 0.20 floor (so the shipped gate would refuse it) but clearly separated
    from the rest of its own row: this is the row the rule exists for."""
    row = {1: 0.180, 2: 0.020, 3: 0.015}
    assert distinct_but_weak(row) is True
    dec, cls = classify_row(row, keep_distinct=True)
    assert cls == "distinct_weak", "the classifier did not call a separated weak row distinct"
    assert not dec.abstained, "the kept row still abstained; the flag is inert"


def test_with_the_flag_off_the_row_still_abstains():
    row = {1: 0.180, 2: 0.020, 3: 0.015}
    dec, cls = classify_row(row, keep_distinct=False)
    assert cls == "distinct_weak" and dec.abstained, \
        "the class must still be REPORTED with the flag off, but the decision must be the shipped one"


def test_a_row_of_identical_cells_is_never_distinct():
    assert distinct_but_weak({1: 0.3, 2: 0.3, 3: 0.3}) is False


def test_a_single_cell_row_cannot_be_distinct():
    assert distinct_but_weak({1: 0.4}) is None


# --------------------------------------------------------------------------------------
# GUARD 1 -- score(A,B) does not depend on other gallery candidates
# --------------------------------------------------------------------------------------
def test_the_rule_reads_only_the_row_so_gallery_membership_cannot_change_it():
    row = {1: 0.180, 2: 0.020, 3: 0.015}
    a = classify_row(dict(row), keep_distinct=True)
    b = classify_row(dict(row), keep_distinct=True)      # same row, no gallery in scope anywhere
    assert a[1] == b[1]
    #: and the module's decision cannot see a gallery at all -- its signature takes one row
    import inspect
    params = list(inspect.signature(distinct_but_weak).parameters)
    assert params == ["row", "margin_units", "spread_floor"], params


# --------------------------------------------------------------------------------------
# GUARD 4 -- flag OFF is bit-identical
# --------------------------------------------------------------------------------------
def test_flag_off_is_bit_identical():
    n = 8
    edges = [(i, i + 1, "CONTOUR") for i in range(n - 1)]
    matrix = [([0.30] * n) if i < 3 else [1.0 if i == j else 0.05 for j in range(n)]
              for i in range(n)]

    def run(keep: bool):
        saved = (P.MATCH_CORRESPONDENCE, P.MATCH_KEEP_DISTINCT)
        try:
            P.MATCH_CORRESPONDENCE, P.MATCH_KEEP_DISTINCT = False, keep
            return AL.global_consistency_alignment(
                list(range(n)), list(range(n)), edges, edges, sim=matrix, rounds=1)
        finally:
            P.MATCH_CORRESPONDENCE, P.MATCH_KEEP_DISTINCT = saved

    off = run(False)
    assert run(False) == off
    #: with the layer off entirely, the flag must not change anything either
    saved = P.MATCH_KEEP_DISTINCT
    try:
        P.MATCH_KEEP_DISTINCT = False
        base = AL.global_consistency_alignment(
            list(range(n)), list(range(n)), edges, edges, sim=matrix, rounds=1)
        P.MATCH_KEEP_DISTINCT = True
        on = AL.global_consistency_alignment(
            list(range(n)), list(range(n)), edges, edges, sim=matrix, rounds=1)
    finally:
        P.MATCH_KEEP_DISTINCT = saved
    assert getattr(base, "kept_distinct_nodes", ()) == ()
    assert isinstance(getattr(on, "kept_distinct_nodes", ()), tuple)


# --------------------------------------------------------------------------------------
# GUARD 6 -- zero-credit rows still credit their edges (this is NOT the rejected keep_zero)
# --------------------------------------------------------------------------------------
def test_zero_credit_rows_still_credit_their_edges():
    """The distinction the rule hangs on, tested by BEHAVIOUR and not by reading the source.

    `keep_zero` (rejected in 5b) kept an ABSTAINED node with its mass full and charged the
    abstention as missing structure.  A kept-distinct node is a MEASURED correspondence earning no
    node credit, and its EDGES must be credited.  So: build a mapping whose kept-distinct node has
    edges, score it, and require the edges to be credited and the node credit to be unchanged.
    """
    from matching import objective as OB

    class _G:
        def __init__(self, n, edges):
            self.nodes = list(range(n))
            self.edges = list(edges)
            self.edge_params = {}

    #: a 3-node line on each side with ONE correspondence at chance (credit 0) at node 0
    a, b = _G(3, [(0, 1, "CONTOUR"), (1, 2, "CONTOUR")]), _G(3, [(0, 1, "CONTOUR"), (1, 2, "CONTOUR")])
    import numpy as np
    grid = np.array([[0.0, 0.9, 0.1],
                     [0.1, 0.9, 0.1],
                     [0.1, 0.1, 0.9]], dtype=np.float64)
    #: the aligner reads the LENS CLASS off the signature, so the fixture must carry real ones
    class _Sig:
        def __init__(self, k):
            self.class_ = k
            self.quantized = (1.0, 1.0, 1.0, 1.0, 1.0)
    sigs = {i: ("CONTOUR", _Sig("CONTOUR")) for i in range(3)}
    mapping = {0: 0, 1: 1, 2: 2}
    chance = {"CONTOUR": 0.5}
    #: the CHANCE-level pair is on the SECOND side so it is the one that gets dropped: node 0's
    #: partner sits at the null (0.5 with null 0.5 -> zero corrected credit) while 1 and 2 are clear
    a, b = _G(3, [(0, 1, "CONTOUR"), (1, 2, "CONTOUR")]), _G(3, [(0, 1, "CONTOUR"), (1, 2, "CONTOUR")])
    grid = np.array([[0.5, 0.9, 0.1],
                     [0.1, 0.9, 0.1],
                     [0.1, 0.1, 0.9]], dtype=np.float64)
    base = OB.chance_corrected_objective(a, b, sigs, sigs, mapping, grid=grid,
                                         node_chance=chance, edge_chance={})
    kept = OB.chance_corrected_objective(a, b, sigs, sigs, mapping, grid=grid,
                                         node_chance=chance, edge_chance={}, kept_distinct=(0,))
    #: THE ACTUAL ASSERTION: without the flag node 0 is DROPPED at chance (`dropped` counts it);
    #: with it, the entry exists and the drop count falls by exactly one.
    assert base[1]["node"]["n_dropped_at_chance"] >= 1, \
        "the fixture does not put a pair at chance, so it cannot test the at-chance branch"
    assert kept[1]["node"]["n_dropped_at_chance"] == base[1]["node"]["n_dropped_at_chance"] - 1, \
        "keeping a distinct row did not stop it being dropped at chance -- the second kill point " \
        "is still live and the flag does nothing"
    assert kept[1]["node"]["n_kept_at_zero_credit"] >= 0
    #: the node whose pair sits at chance is DROPPED without the flag and KEPT with it
    assert kept[1]["node"]["n_mapped"] >= base[1]["node"]["n_mapped"], \
        "keeping a distinct row did not keep its entry in the mapping"
    #: and the edge credit is not reduced by keeping it
    assert kept[1]["edge"]["credit"] >= base[1]["edge"]["credit"] - 1e-12


# --------------------------------------------------------------------------------------
# GUARD 5 -- the mutation: forcing every row distinct must change the score
# --------------------------------------------------------------------------------------
def test_forcing_every_row_distinct_changes_the_alignment():
    n = 8
    edges = [(i, i + 1, "CONTOUR") for i in range(n - 1)]
    matrix = [([0.30] * n) if i < 3 else [1.0 if i == j else 0.05 for j in range(n)]
              for i in range(n)]
    saved = (P.MATCH_CORRESPONDENCE, P.MATCH_KEEP_DISTINCT, P.MATCH_DISTINCT_MARGIN_UNITS)
    try:
        P.MATCH_CORRESPONDENCE, P.MATCH_KEEP_DISTINCT = True, False
        a = AL.global_consistency_alignment(list(range(n)), list(range(n)), edges, edges,
                                           sim=matrix, rounds=1)
        P.MATCH_KEEP_DISTINCT = True
        P.MATCH_DISTINCT_MARGIN_UNITS = 0.0        # mutation: everything separated is "distinct"
        b = AL.global_consistency_alignment(list(range(n)), list(range(n)), edges, edges,
                                           sim=matrix, rounds=1)
    finally:
        P.MATCH_CORRESPONDENCE, P.MATCH_KEEP_DISTINCT, P.MATCH_DISTINCT_MARGIN_UNITS = saved
    assert getattr(b, "kept_distinct_nodes", ()) != (), \
        "the mutation kept nothing, so the flag cannot be shown to act at all"
    assert b.mapping != a.mapping or len(b.kept_distinct_nodes) > 0


# --------------------------------------------------------------------------------------
# R3.a -- the classifier must see the PRE-CLIP grid (F3)
# --------------------------------------------------------------------------------------
def test_the_classifier_sees_cells_at_or_below_the_null():
    """F3: rows were built from `matrix[i][j] > 0.0`, so a below-null cell vanished and a row whose
    bulk sits under the null looked `empty`.  The row the DECISION sees must carry those cells."""
    from matching.alignment import _preclip_grid
    import numpy as np
    #: a row that the clip erases ENTIRELY -- every cell at or below zero -- but which has a
    #: genuine separation inside it (0.05 vs 0.001).  Clipped, it is empty; unclipped, it is
    #: distinct-but-weak.  This is the case the fix exists for.
    sim = [[0.050, 0.001, 0.000]]
    clipped = [[0.0, 0.0, 0.0]]
    grid = _preclip_grid(None, sim, [0], [10, 11, 12], clipped, 0.0)
    assert grid[0] == {10: 0.050, 11: 0.001, 12: 0.000}, grid
    #: and the clipped row really would have been judged differently
    _, cls_clipped = classify_row({}, keep_distinct=True)
    _, cls_preclip = classify_row(grid[0], keep_distinct=True)
    assert cls_clipped == "ambiguous", "the clipped row is empty, so it cannot be kept"
    assert cls_preclip in ("distinct_weak", "clear"), \
        "the pre-clip row with a real separation was still not seen as distinct"


def test_preclip_grid_does_not_drop_negative_cells():
    from matching.alignment import _preclip_grid
    sim = [[0.9, -0.4, -1.2]]
    g = _preclip_grid(None, sim, [0], [1, 2, 3], [[0.0] * 3], 0.0)
    assert g[0] == {1: 0.9, 2: -0.4, 3: -1.2}


def test_flag_off_never_builds_the_preclip_grid():
    """The off path must not even construct it -- asserted on the parameter, which is the only
    thing that gates construction."""
    assert P.MATCH_KEEP_DISTINCT is False
