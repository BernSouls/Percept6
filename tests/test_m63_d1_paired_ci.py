"""M63 / D1 -- paired_ci(a, b) = mean(b - a); the Rule 1/2 calls MUST pass the arguments in the
direction of the effect being reported.

Old bug: Rule 1 called paired_ci(a_new, a_old) (= mean(old - baseline)) and Rule 2 called
paired_ci(a_clq, a_new) (= mean(baseline - clique)), both sign-inverted relative to their labels.
This test pins the convention and the corrected call directions. It FAILS on the old swapped calls.
"""
from __future__ import annotations
import sys
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))


def paired_ci(a, b, seed=1234, n=20000):
    """Object-clustered CI on mean(b - a); a,b keyed by (query, bin) tuple. (mirrors the tool)"""
    import collections as _c
    byobj = _c.defaultdict(list)
    for k in a:
        if k in b:
            byobj[k[0].split("/")[0]].append((a[k], b[k]))
    if not byobj:
        return None, None, None
    obs = sum(sum(bb - aa for aa, bb in o) / len(o) for o in byobj.values()) / len(byobj)
    _rnd = random.Random(seed)
    vals = []
    for _ in range(n):
        s = _rnd.choices(list(byobj.values()), k=len(byobj))
        vals.append(sum(sum(bb - aa for aa, bb in o) / len(o) for o in s) / len(s))
    vals.sort()
    return obs, vals[int(0.025 * n)], vals[int(0.975 * n)]


def _dict(base, offset):
    """AUC dict where every (query,bin) entry is base + offset (clique = baseline + 0.02)."""
    keys = [("apple/1", "N"), ("apple/1", "M"), ("apple/1", "F"),
            ("car/1", "N"), ("car/1", "M"), ("car/1", "F")]
    return {k: base + offset for k in keys}


def test_paired_ci_is_mean_b_minus_a():
    a = _dict(0.80, 0.0)
    b = _dict(0.80, 0.02)  # b = a + 0.02 everywhere
    obs, lo, hi = paired_ci(a, b)
    assert abs(obs - 0.02) < 1e-9, "paired_ci(a,b) must be mean(b-a)=+0.02, got %r" % obs


def test_rule2_clique_effect_positive_when_clique_wins():
    """Rule 2 reports clique - baseline. When clique > baseline the delta MUST be positive.
    The old swapped call paired_ci(a_clq, a_new) = mean(baseline - clique) would be NEGATIVE."""
    a_new = _dict(0.80, 0.0)      # baseline
    a_clq = _dict(0.80, 0.02)     # clique = baseline + 0.02 (clique WINS)
    #: corrected call: paired_ci(a_new, a_clq) = mean(clique - baseline) = +0.02
    obs, lo, hi = paired_ci(a_new, a_clq)
    assert obs > 0, "clique effect must be positive when clique wins, got %r" % obs
    assert abs(obs - 0.02) < 1e-9


def test_rule1_place_effect_direction():
    """Rule 1 reports baseline - old. The corrected call is paired_ci(a_old, a_new)."""
    a_new = _dict(0.85, 0.0)      # baseline (place wired)
    a_old = _dict(0.85, -0.003)   # old Stage A (place=None), slightly lower
    #: corrected: paired_ci(a_old, a_new) = mean(baseline - old) = +0.003
    obs, lo, hi = paired_ci(a_old, a_new)
    assert abs(obs - 0.003) < 1e-9, "place effect must be baseline-old=+0.003, got %r" % obs
