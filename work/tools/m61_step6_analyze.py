"""M61 / STEP 6 v2 -- STAGE A analysis.

768 pairs (96 queries x 8), one alignment each.  Arms: the baseline (`off`) and the charge
variants (`delete`, `exclude`), plus `keep_zero` recorded as a rejected arm.  All from the SAME
alignment, so any difference is the charge, not an alignment difference.

Retirement rule (object-clustered): an arm ships only if within-query AUC improves with an
object-clustered CI excluding zero AND blank-frame / absent-truth rejection do not degrade.
A tie is a retirement.
"""
from __future__ import annotations
import collections
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = json.load(open(ROOT / "Topology" / "m61_step6_stagea.json"))["rows"]

ARMS = ("off", "delete", "keep_zero", "exclude")
ARMKEY = {"off": "score_off", "delete": "score_delete",
          "keep_zero": "score_keep_zero", "exclude": "score_exclude"}


def wauc(pairs, key):
    byq = collections.defaultdict(list)
    for r in pairs:
        if r.get("rejected") or "rejection" in r:
            continue
        v = r.get(key)
        if v is None:
            continue
        byq[r["query"]].append(r)
    out = {}
    for q, rs in byq.items():
        lab = [1 if r["is_truth"] else 0 for r in rs]
        if sum(lab) == 0 or sum(lab) == len(lab):
            continue
        s = sorted(rs, key=lambda r: r[key])
        ranks = {id(r): i + 1 for i, r in enumerate(s)}
        n1 = sum(lab); n0 = len(lab) - n1
        rsum = sum(ranks[id(r)] for r in rs if r["is_truth"])
        out[q] = (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def top1(pairs, key):
    byq = collections.defaultdict(list)
    for r in pairs:
        if r.get("rejected") or "rejection" in r:
            continue
        v = r.get(key)
        if v is None:
            continue
        byq[r["query"]].append(r)
    h_rk = n_rk = h_all = n_all = 0
    for q, rs in byq.items():
        if not rs:
            continue
        n_all += 1
        if max(rs, key=lambda r: r[key])["is_truth"]:
            h_all += 1
        cand = [r for r in rs if r["is_truth"]]
        if not cand:
            continue
        n_rk += 1
        if max(rs, key=lambda r: r[key])["is_truth"]:
            h_rk += 1
    return h_rk, n_rk, h_all, n_all


def ci_object(a, b, seed=1234, n=20000):
    """object-clustered CI on mean(b-a), resampled over objects.  a,b: query->auc."""
    byobj = collections.defaultdict(list)
    for q in a:
        if q in b:
            byobj[q.split("/")[0]].append((a[q], b[q]))
    if not byobj:
        return None, None, None
    obs = sum(sum(bb - aa for aa, bb in o) / len(o) for o in byobj.values()) / len(byobj)
    random.seed(seed)
    vals = []
    for _ in range(n):
        s = random.choices(list(byobj.values()), k=len(byobj))
        vals.append(sum(sum(bb - aa for aa, bb in o) / len(o) for o in s) / len(s))
    vals.sort()
    return obs, vals[int(0.025 * n)], vals[int(0.975 * n)]


print("=" * 78)
print("STAGE A: 768 pairs, 96 queries, 3 bins (N/M/F), arms off/delete/keep_zero/exclude")
print("=" * 78)

for scope, sub in [("ALL", rows)] + [(b, [r for r in rows if r["bin"] == b])
                                     for b in ("N", "M", "F")]:
    print("\n### %s  (n queries with truth: see top-1 rankable)" % scope)
    for arm in ARMS:
        key = ARMKEY[arm]
        a = wauc(sub, key)
        h, rk, ha, al = top1(sub, key)
        print("  %-10s AUC %.4f (n=%d)   top-1 %d/%d rankable=%.4f  all %d/%d=%.4f"
              % (arm, sum(a.values()) / len(a) if a else float("nan"), len(a),
                 h, rk, h / rk if rk else 0, ha, al, ha / al if al else 0))

# the retirement question: does any charge arm beat the baseline `off`?
print("\n" + "=" * 78)
print("RETIREMENT CHECK: each arm vs baseline `off` (object-clustered CI on the AUC delta)")
print("=" * 78)
for scope, sub in [("ALL", rows)] + [(b, [r for r in rows if r["bin"] == b])
                                     for b in ("N", "M", "F")]:
    base = wauc(sub, "score_off")
    print("\n### %s" % scope)
    for arm in ("delete", "keep_zero", "exclude"):
        a = wauc(sub, ARMKEY[arm])
        obs, lo, hi = ci_object(base, a)
        ships = "SHIPS" if (obs is not None and obs > 0 and lo > 0) else "retires/tie"
        print("  %-10s delta %+.4f  CI [%+.4f, %+.4f]  -> %s"
              % (arm, obs, lo, hi, ships))
