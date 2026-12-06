"""M61 / STEP 5b -- guards for the correspondence abstention charge.

The rule is PRE-REGISTERED in Topology/M61_STEP5B_RULE.md and was committed and pushed BEFORE
the implementation.  These tests pin the four guards the owner required, plus the bit-identity
R7 demands.

Two instruments, deliberately:

* `matching.charge_lab` re-scores ONE alignment under each charge.  Guards 2/3/4 use it because
  they are properties of the CHARGE, and the charge must be tested without an alignment possibly
  moving underneath it.
* a real DEV pair from the corpus is used for the two guards that need the shipped path
  (`off` bit-identical, and the mapping is never shrunk by abstention).
"""
from __future__ import annotations

import pytest

import parameters as P


DEV_PAIR = ("data/ETH-80-master/1/1/apple1-035-045.png",
            "data/ETH-80-master/1/1/apple1-022-000.png")


def _score_dev_pair(charge: str, layer: bool = True):
    """Score one real DEV pair under a charge, in the shipped recipe."""
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs

    FE.apply_recipe()
    saved = {}
    for k, v in (("MATCH_CORRESPONDENCE", layer),
                 ("MATCH_CORRESPONDENCE_CHARGE", charge)):
        saved[k] = getattr(P, k)
        setattr(P, k, v)
    try:
        qi, qg, _ = FE.cell(DEV_PAIR[0], "core")
        ri, rg, _ = FE.cell(DEV_PAIR[1], "core")
        return joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                         qg.sigs, rg.sigs)
    finally:
        for k, v in saved.items():
            setattr(P, k, v)


def _lab(charge: str, **kw):
    from matching.charge_lab import score_with_abstentions
    saved = P.MATCH_CORRESPONDENCE_CHARGE
    P.MATCH_CORRESPONDENCE_CHARGE = charge
    try:
        return score_with_abstentions(**kw)
    finally:
        P.MATCH_CORRESPONDENCE_CHARGE = saved


# --------------------------------------------------------------------------------------
# GUARD 0 (R7): the flag defaults OFF and the off path is bit-identical
# --------------------------------------------------------------------------------------
def test_charge_defaults_off():
    assert P.MATCH_CORRESPONDENCE_CHARGE == "off", "the charge defaults ON; it must default OFF"


def test_the_off_path_is_untouched_by_every_charge_name():
    """No abstentions means no charge: every name must give the shipped number exactly."""
    base = None
    for charge in ("off", "delete", "keep_zero", "exclude"):
        v = _lab(charge, abstain=())
        base = v if base is None else base
        assert v == base, "%s moved the score with no abstentions" % charge


# --------------------------------------------------------------------------------------
# GUARD 1: abstained entries are NEVER removed from the mapping
# --------------------------------------------------------------------------------------
def test_abstention_never_deletes_a_node_from_the_mapping():
    """The registered rule, rule 1: abstention is NEVER deletion.  Checked under EVERY charge
    name, because `delete` is still selectable and the historical layer really did delete.

    The instrument: flat rows (equal at 0.30, above the 0.20 floor, 0.0 margin) that the
    row-relative rule must abstain on, plus a fixture assertion that they DID abstain -- a guard
    whose fixture abstains on nothing proves nothing and passes whatever the code does.
    """
    from matching import alignment as AL

    n = 8
    edges = [(i, i + 1, "CONTOUR") for i in range(n - 1)]
    matrix = [([0.30] * n) if i < 3 else
              [1.0 if i == j else 0.05 for j in range(n)]
              for i in range(n)]

    def _run(correspondence: bool, charge: str):
        saved = (P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE)
        try:
            P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE = correspondence, charge
            return AL.global_consistency_alignment(
                list(range(n)), list(range(n)), edges, edges, sim=matrix, rounds=2)
        finally:
            P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE = saved

    off = _run(False, "off")
    assert len(off.mapping) == n, "the fixture did not match every node; the guard proves nothing"
    for charge in ("delete", "keep_zero", "exclude"):
        on = _run(True, charge)
        assert getattr(on, "abstained_nodes", ()), (
            "no row abstained under %s; this fixture proves nothing" % charge)
        lost = set(off.mapping) - set(on.mapping)
        assert not lost, (
            "charge %r DELETED nodes %s from the mapping; the registered rule says an abstention "
            "is the absence of a measurement and is never deletion" % (charge, sorted(lost)))
        assert on.mapping == off.mapping, (
            "charge %r changed the correspondence, not just its charge" % charge)


# --------------------------------------------------------------------------------------
# GUARD 2: MORE abstentions must not outscore FEWER -- this is what the measured share buys
# --------------------------------------------------------------------------------------
def test_more_abstentions_cannot_beat_fewer_under_exclude():
    few = _lab("exclude", abstain=(0,))
    many = _lab("exclude", abstain=(0, 1, 2))
    assert many <= few + 1e-12, (
        "abstaining on MORE rows raised the score (%.9f -> %.9f)" % (few, many))


def test_abstaining_on_unproductive_mass_cannot_raise_the_score():
    """THE TRAP THE SHARE EXISTS FOR, and the reason a bare monotonicity check is not enough.

    An abstained row that earned NOTHING still carries MASS.  Removing it from the numerator and
    the denominator therefore RAISES the base score -- refusing to judge would pay.  The measured
    share is what pulls it back.  Numbers: credit 6 node / 5 edge, mass 12 / 10, w 0.5, one
    abstained pair earning zero credit and touching no edge.

        off      2*(6+0.5*5)/22                = 0.772727
        base     2*(6+0.5*5)/21                = 0.809524  <- abstention PAYS
        shared   0.809524 * (11+5)/(12+5)      = 0.761905  <- it does not

    RED if `share` is pinned to 1.0, or if the node mass is not actually reduced.
    """
    from matching.charge_lab import charge_score

    kw = dict(node_credit=6.0, edge_credit=5.0, node_mass=12.0, edge_mass=10.0,
              lost_node=0.0, lost_edge=0.0, touch_a=0.0, touch_b=0.0, w=0.5,
              abstained_nodes=1, abstained_pairs=1)
    off, _ = charge_score("off", **kw)
    got, rec = charge_score("exclude", **kw)
    assert rec is not None and rec["measured_share"] < 1.0, \
        "the share is 1.0: the abstention was not treated as unmeasured mass"
    assert got < off, (
        "abstaining on zero-credit mass RAISED the score (%.9f -> %.9f); refusing to judge "
        "must not pay" % (off, got))


def test_abstaining_on_everything_scores_zero():
    """Rule 3's endpoint: a candidate that judges nothing cannot win by judging nothing."""
    from matching.charge_lab import charge_score

    got, rec = charge_score("exclude", node_credit=0.0, edge_credit=0.0, node_mass=12.0,
                            edge_mass=10.0, lost_node=0.0, lost_edge=0.0, touch_a=10.0,
                            touch_b=10.0, w=0.5, abstained_nodes=12, abstained_pairs=12)
    assert got == 0.0 and rec["measured_share"] == 0.0, (got, rec)


# --------------------------------------------------------------------------------------
# GUARD 3: score(A,B) does not depend on other gallery members
# --------------------------------------------------------------------------------------
def test_score_is_independent_of_gallery_members():
    alone = _lab("exclude", abstain=(0,), gallery=("X",))
    crowded = _lab("exclude", abstain=(0,), gallery=("X", "Y", "Z", "W", "V"))
    assert alone == crowded, "the pair score moved when other candidates were present"


# --------------------------------------------------------------------------------------
# GUARD 4: forward and reverse agree
# --------------------------------------------------------------------------------------
def test_forward_and_reverse_agree():
    fwd = _lab("exclude", abstain=(0,), reverse=False)
    rev = _lab("exclude", abstain=(0,), reverse=True)
    assert fwd == pytest.approx(rev, abs=1e-12), \
        "forward %.12f and reverse %.12f disagree" % (fwd, rev)


# --------------------------------------------------------------------------------------
# the rejected readings, pinned so nobody re-introduces them believing they are new
# --------------------------------------------------------------------------------------
def test_keep_zero_is_inert_which_is_why_it_was_rejected():
    """`keep_zero` keeps the mass full and the credit zero, so it reproduces the shipped
    number exactly.  That inertness is the recorded reason the owner rejected it."""
    assert _lab("keep_zero", abstain=(0, 1, 2)) == _lab("off", abstain=())


def test_delete_charges_abstention_as_missing_structure():
    """The other rejected reading: it lowers the score by DELETING, i.e. by charging an
    abstention as absence of structure.  Pinned so the difference from `exclude` is visible."""
    assert _lab("delete", abstain=(0, 1, 2)) < _lab("exclude", abstain=(0, 1, 2))


# --------------------------------------------------------------------------------------
# GUARD 5: THE CHARGE MUST BE VISIBLE IN THE NUMBER THE HARNESSES READ
# --------------------------------------------------------------------------------------
def test_the_charge_reaches_the_score_the_harnesses_read():
    """RED on the defect this mission actually hit, twice.

    First the charge was applied to the legacy pooled formula while the shipped objective is
    `chance_corrected`: the record said 0.088 and `score_shipped` returned 0.404, so the layer
    looked inert.  Then the objective computed only the SELECTED branch, so `delete` came out
    equal to `off`.  This pins both: `score_shipped` must MOVE under `exclude`, and the four
    arms must not collapse onto each other.
    """
    off = _score_dev_pair("off", layer=False)
    base = float(off.score_shipped)
    seen = {}
    for charge in ("keep_zero", "delete", "exclude"):
        r = _score_dev_pair(charge, layer=True)
        seen[charge] = float(r.score_shipped)
    assert seen["keep_zero"] == base, (
        "keep_zero moved the score (%.12f vs %.12f); it is the shipped number by definition"
        % (seen["keep_zero"], base))
    assert seen["exclude"] < base, (
        "the charge did not reach score_shipped (%.12f vs %.12f): it is being applied to a "
        "formula the harnesses do not read" % (seen["exclude"], base))
    assert len(set(seen.values())) == 3, (
        "the charge arms collapsed onto one another: %r -- a branch that is never computed "
        "reports another arm's number" % (seen,))
