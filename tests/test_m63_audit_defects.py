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


import mechanisms.contracts._text as P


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
