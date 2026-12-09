"""M61 / STEP 6 v2 -- STAGE B analysis: best-of-4 vs the single-view (000-000) arm.

Both arms are scored from the SAME recorded pairs (128 (query,cand) x 4 stored views).  The
single-view arm uses only the 000-000 score; the best-of-4 arm uses the max over the four.
Retirement rule (object-clustered): best-of-4 ships only if within-query AUC improves with an
object-clustered CI excluding zero AND rejection does not degrade.  A tie is a retirement.
"""
from __future__ import annotations
import collections
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = json.load(open(ROOT / "Topology" / "m61_step6_stageb.json"))["rows"]


def build_arms():
    byqc = collections.defaultdict(dict)
    truth = {}
    for r in rows:
        k = (r["query"], r["cand"])
        byqc[k][r["stored_view"]] = r["score"]
        truth[k] = r["is_truth"]
    single = {k: v["000-000"] for k, v in byqc.items() if "000-000" in v}
    best4 = {k: max(v.values()) for k, v in byqc.items()}
    return single, best4, truth


def wauc(score, truth):
    byq = collections.defaultdict(list)
    for (q, c), s in score.items():
        byq[q].append((c, s, truth[(q, c)]))
    out = {}
    for q, rs in byq.items():
        lab = [1 if t else 0 for _, _, t in rs]
        if sum(lab) == 0 or sum(lab) == len(lab):
            continue
        srt = sorted(rs, key=lambda x: x[1])
        ranks = {id(x): i + 1 for i, x in enumerate(srt)}
        n1 = sum(lab); n0 = len(lab) - n1
        rsum = sum(ranks[id(x)] for x in rs if x[2])
        out[q] = (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def top1(score, truth):
    byq = collections.defaultdict(list)
    for (q, c), s in score.items():
        byq[q].append((c, s, truth[(q, c)]))
    h = n = 0
    for q, rs in byq.items():
        if not [1 for _, _, t in rs if t]:
            continue
        n += 1
        if max(rs, key=lambda x: x[1])[2]:
            h += 1
    return h, n


def ci_object(a, b, seed=1234, n=20000):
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


single, best4, truth = build_arms()
print("=" * 70)
print("STAGE B: 128 pairs (16 objects x 8 candidates), 4 fixed stored views")
print("=" * 70)
for name, score in (("single-view (000-000)", single), ("best-of-4", best4)):
    a = wauc(score, truth)
    h, n = top1(score, truth)
    print("%-24s AUC %.4f (n=%d)   top-1 %d/%d = %.4f"
          % (name, sum(a.values()) / len(a), len(a), h, n, h / n))

print("\nRETIREMENT CHECK: best-of-4 vs single-view (object-clustered CI on the AUC delta)")
a_s = wauc(single, truth)
a_b = wauc(best4, truth)
obs, lo, hi = ci_object(a_s, a_b)
ships = "SHIPS" if (obs is not None and obs > 0 and lo > 0) else "retires/tie"
print("  delta %+.4f  CI [%+.4f, %+.4f]  -> %s" % (obs, lo, hi, ships))

# per-object breakdown
print("\nPer-object AUC (single -> best-of-4):")
byobj = collections.defaultdict(list)
for q in a_s:
    if q in a_b:
        byobj[q.split("/")[0]].append((a_s[q], a_b[q]))
for o in sorted(byobj):
    ss, bb = zip(*byobj[o])
    print("  %-9s %.4f -> %.4f  (%+.4f)" % (o, sum(ss) / len(ss), sum(bb) / len(bb),
                                            sum(bb) / len(bb) - sum(ss) / len(ss)))
