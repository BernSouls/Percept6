"""M61 / R5 -- analyse the K=6 4a-after read against the re-labelled pre-4a read.

All CIs cluster by OBJECT (R5). Nothing is compared by point estimate alone.
"""
from __future__ import annotations
import collections
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
pre = json.load(open(ROOT / "Topology" / "m61_r1e_channels.json"))["rows"]
post = json.load(open(ROOT / "Topology" / "m61_r5_k6.json"))["rows"]


def within_auc(rows):
    byq = collections.defaultdict(list)
    for r in rows:
        byq[r["query"]].append(r)
    out = {}
    for q, rs in byq.items():
        lab = [1 if r["is_truth"] else 0 for r in rs]
        if sum(lab) == 0 or sum(lab) == len(lab):
            continue
        # rank 1 = SMALLEST score; a truth candidate ranked #1 (highest score) gives AUC 1.0
        s = sorted(rs, key=lambda r: r["score"])
        ranks = {id(r): i + 1 for i, r in enumerate(s)}
        n1 = sum(lab)
        n0 = len(lab) - n1
        ranksum = sum(ranks[id(r)] for r in rs if r["is_truth"])
        out[q] = (ranksum - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def top1(rows):
    byq = collections.defaultdict(list)
    for r in rows:
        byq[r["query"]].append(r)
    hit = rk = 0
    misses = []
    for q, rs in byq.items():
        cand = [r for r in rs if r["is_truth"]]
        if not cand:
            continue
        rk += 1
        if max(rs, key=lambda r: r["score"])["is_truth"]:
            hit += 1
        else:
            misses.append(q)
    return hit, rk, misses


m = within_auc(pre)
m2 = within_auc(post)
common = sorted(set(m) & set(m2))
d = [m2[q] - m[q] for q in common]
print("within-query AUC   PRE %.4f   POST %.4f   delta %.4f   (n=%d queries)" % (
    sum(m[q] for q in common) / len(common),
    sum(m2[q] for q in common) / len(common),
    sum(d) / len(d), len(common)))

byq = collections.defaultdict(list)
for q in common:
    byq[q.split("/")[0]].append((m[q], m2[q]))
random.seed(1234)
vals = []
for _ in range(20000):
    s = random.choices(list(byq.values()), k=len(byq))
    vals.append(sum(sum(b - a for a, b in o) / len(o) for o in s) / len(s))
vals.sort()
lo = vals[int(0.025 * len(vals))]
hi = vals[int(0.975 * len(vals))]
print("object-clustered CI on the delta: [%.4f, %.4f]   excludes zero: %s"
      % (lo, hi, lo > 0 or hi < 0))

h1, n1, miss1 = top1(pre)
h2, n2, miss2 = top1(post)
print("top-1              PRE %d/%d=%.4f   POST %d/%d=%.4f"
      % (h1, n1, h1 / n1, h2, n2, h2 / n2))
print("door misses        PRE %d   POST %d" % (len(miss1), len(miss2)))
print("  PRE : %s" % ", ".join(miss1))
print("  POST: %s" % ", ".join(miss2))

print()
print("%-11s %11s %11s %11s" % ("term", "PRE", "POST", "delta"))
for k in ("score", "node_query", "node_stored", "edge", "n_mapped"):
    a = sum(r[k] for r in pre) / len(pre)
    b = sum(r[k] for r in post) / len(post)
    print("%-11s %11.4f %11.4f %11.4f" % (k, a, b, b - a))

# per-channel AUC, pre and post, both clustered by query
def channel_auc(rows, k):
    byq = collections.defaultdict(list)
    for r in rows:
        byq[r["query"]].append(r)
    out = {}
    for q, rs in byq.items():
        lab = [1 if r["is_truth"] else 0 for r in rs]
        if sum(lab) == 0 or sum(lab) == len(lab):
            continue
        s = sorted(rs, key=lambda r: r[k])
        ranks = {id(r): i + 1 for i, r in enumerate(s)}
        n1 = sum(lab)
        n0 = len(lab) - n1
        ranksum = sum(ranks[id(r)] for r in rs if r["is_truth"])
        out[q] = (ranksum - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


print()
for k in ("score", "node_query", "node_stored", "edge"):
    a = channel_auc(pre, k)
    b = channel_auc(post, k)
    cs = sorted(set(a) & set(b))
    print("AUC %-11s PRE %.4f   POST %.4f   (n=%d)"
          % (k, sum(a[q] for q in cs) / len(cs), sum(b[q] for q in cs) / len(cs), len(cs)))
