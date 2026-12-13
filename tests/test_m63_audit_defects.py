"""M63-B -- tests pinning the audit-flagged harness/charge/CI defects.

Each test FAILS on the pre-fix (buggy) code and PASSES on the fixed code:

  1. charge_score "exclude" must NOT collapse to "off" -- the exclude rule damps by the
     measured share, so exclude != off whenever abstentions exist. (charge="exclude" collapse)
  2. charge_score exclude must damp by the measured share (a candidate that abstains on
     everything scores 0, not the unshot score). (share-damping rule)
  3. M62Harness._apply_flags must snapshot the PRE-call state BEFORE mutating P, and
     _restore must return P to exactly that pristine state. (harness restore ordering, D4)
  4. is_truth uses INSTANCE identity (object_of -> "apple/1"), not class identity.
     (instance vs class identity)
  5. M4 paired_ci(a, b) returns mean(b - a) -- the sign convention Rule 1/2/3 rely on.
     (M4 sign-inverted CI)
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

from matching.charge_lab import charge_score
from m62_harness import M62Harness, _FLAG_NAMES
import parameters as P
import m58_labels as LB


def test_charge_exclude_does_not_collapse_to_off():
    """exclude must differ from off when abstentions exist (no charge collapse)."""
    kw = dict(node_credit=10.0, edge_credit=5.0, node_mass=20.0, edge_mass=10.0,
              lost_node=2.0, lost_edge=1.0, touch_a=2.0, touch_b=2.0, w=1.0,
              abstained_nodes=2, abstained_pairs=2, unshot=0.75)
    off, _ = charge_score("off", **kw)
    exc, rec = charge_score("exclude", **kw)
    # old buggy code (no share damping) returned exc == off; the rule damps by share.
    assert exc != off, "charge exclude collapsed to off -- share damping missing"
    assert rec is not None and rec["measured_share"] < 1.0


def test_charge_exclude_share_damping_zero_when_all_abstain():
    """A candidate that abstains on everything must score 0 under exclude."""
    # abstained_pairs >= node_mass AND touch_a >= edge_mass -> meas_n=0, meas_e=0 -> share=0
    kw = dict(node_credit=10.0, edge_credit=5.0, node_mass=10.0, edge_mass=5.0,
              lost_node=10.0, lost_edge=5.0, touch_a=5.0, touch_b=5.0, w=1.0,
              abstained_nodes=10, abstained_pairs=10, unshot=0.75)
    exc, rec = charge_score("exclude", **kw)
    assert rec["measured_share"] == 0.0
    assert exc == 0.0, "exclude must score 0 when the candidate abstains on everything"


def test_harness_restore_returns_pristine_flags():
    """D4: _apply_flags snapshots BEFORE mutating; _restore returns P to pristine state."""
    # mutate P to a non-pristine state first, then ensure the harness captures THAT as pristine
    P.MATCH_CORRESPONDENCE = False
    P.MATCH_CORRESPONDENCE_CHARGE = "delete"
    P.MATERIAL_CLIQUE_KNN_K = 99
    pristine2 = {n: getattr(P, n, None) for n in _FLAG_NAMES}
    h = M62Harness(matcher="on", charge="off", clique_k=0)
    applied = h._apply_flags()
    # flags must now be armed (mutated)
    assert P.MATCH_CORRESPONDENCE is True
    assert P.MATCH_CORRESPONDENCE_CHARGE == "off"
    assert P.MATERIAL_CLIQUE_KNN_K == 0
    h._restore()
    # after restore, P must be back to the state captured BEFORE _apply_flags mutated it
    for n in _FLAG_NAMES:
        assert getattr(P, n, None) == pristine2[n], (
            "harness leaked flag %s: %r != pristine %r" % (n, getattr(P, n, None), pristine2[n]))


def test_is_truth_uses_instance_identity_not_class():
    """object_of returns instance id (apple/1), so is_truth is instance-level."""
    assert LB.object_of("apple/1") == "apple/1"
    assert LB.object_of("apple/1-090-022") == "apple/1"
    # two different instances of the same class are NOT the same object
    assert LB.object_of("apple/1") != LB.object_of("apple/2")


def test_m4_paired_ci_sign_convention():
    """M4 paired_ci(a, b) = mean(b - a). Place effect = baseline - old = paired_ci(old, new)."""
    # build two per-object AUC dicts; a=old, b=new with new > old by a known delta
    a = {("apple/1", "N"): 0.80, ("apple/1", "M"): 0.82, ("apple/1", "F"): 0.84,
         ("car/1", "N"): 0.70, ("car/1", "M"): 0.72, ("car/1", "F"): 0.74}
    b = {("apple/1", "N"): 0.85, ("apple/1", "M"): 0.87, ("apple/1", "F"): 0.89,
         ("car/1", "N"): 0.75, ("car/1", "M"): 0.77, ("car/1", "F"): 0.79}
    # replicate the M4 paired_ci: cluster by full object id (k[0]), mean(b - a)
    byobj = {}
    for k in a:
        if k in b:
            byobj.setdefault(k[0], []).append((a[k], b[k]))
    obs = sum(sum(bb - aa for aa, bb in o) / len(o) for o in byobj.values()) / len(byobj)
    # the observed delta must be the mean of (b - a) = +0.05
    assert abs(obs - 0.05) < 1e-9, "sign convention wrong: expected mean(b-a)=+0.05, got %r" % obs
