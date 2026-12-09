"""M61 / STEP 6 v2 -- STAGE B analysis: best-of-4 vs single-view (000-000).

For each (query object, candidate object) there are 4 recorded scores (one per fixed stored view).
best-of-4 = max over the 4; single-view = the 000-000 score.  Both are derived from the SAME pairs,
so the comparison is clean.  Per query: rank the 8 candidates by each, compute top-1 and within-query
AUC, then compare with an object-clustered CI.
"""
from __future__ import annotations
import collections
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = json.load(open(ROOT / "Topology" / "m61_step6_stageb.json"))["rows"]
STORED = ("000-000", "045-000", "066-117", "066-243")


def pair_scores(q, c):
    """{stored_view: score} for one (query, cand), skipping errors/rejects."""
    out = {}
    for r in rows:
        if r["query"] == q and r["cand"] == c:
            if "error" in r or "rejected" in r or "score" not in r:
                continue
            out[r["stored_view"]] = r["score"]
    return out


def rank_metrics(per_q):
    """per_q: query -> list of (cand, is_truth, score).  Returns top-1 and within-query AUC."""
    h = rk = 0
    aucs = []
    for q, rs in per_q.items():
        lab = [1 if t else 0 for _, t, _ in rs]
        if sum(lab) == 0 or sum(lab) == len(lab):
            continue
        s = sorted(rs, key=lambda x: x[2])
        ranks = {id(x): i + 1 for i, x in enumerate(s)}
        n1 = sum(lab); n0 = len(lab) - n1
        rsum = sum(ranks[id(x)] for x in rs if x[1])
        aucs.append((q, (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)))
        best = max(rs, key=lambda x: x[2])
        rk += 1
        if best[1]:
            h += 1
    return h, rk, aucs


def build(arm):
    """arm: 'best4' or 'single'.  Returns query -> [(cand,is_truth,score)]."""
    per_q = collections.defaultdict(list)
    seen = set()
    for q in sorted({r["query"] for r in rows}):
        for c in sorted({r["cand"] for r in rows if r["query"] == q}):
            ps = pair_scores(q, c)
            if not ps:
                continue
            if arm == "best4":
                sc = max(ps[sv] for sv in STORED if sv in ps)
            else:
                sc = ps.get("000-000")
                if sc is None:
                    continue
            is_truth = any(r["query"] == q and r["cand"] == c and r["is_truth"] for r in rows)
            per_q[q].append((c, is_truth, sc))
            seen.add((q, c))
    return per_q


best4 = build("best4")
single = build("single")

h4, rk4, auc4 = rank_metrics(best4)
h1, rk1, auc1 = rank_metrics(single)
print("STAGE B: 16 DEV objects, 4 fixed stored views, 512 alignments")
print("  best-of-4 : top-1 %d/%d=%.4f  AUC %.4f (n=%d)"
      % (h4, rk4, h4 / rk4, sum(a for _, a in auc4) / len(auc4), len(auc4)))
print("  single 000-000: top-1 %d/%d=%.4f  AUC %.4f (n=%d)"
      % (h1, rk1, h1 / rk1, sum(a for _, a in auc1) / len(auc1), len(auc1)))

# object-clustered CI on the per-query AUC delta (best4 - single)
m4 = dict(auc4); m1 = dict(auc1)
common = sorted(set(m4) & set(m1))
byobj = collections.defaultdict(list)
for q in common:
    byobj[q.split("/")[0]].append((m1[q], m4[q]))
diff = [m4[q] - m1[q] for q in common]
obs = sum(diff) / len(diff)
random.seed(1234)
vals = []
for _ in range(20000):
    s = random.choices(list(byobj.values()), k=len(byobj))
    vals.append(sum(sum(b - a for a, b in o) / len(o) for o in s) / len(s))
vals.sort()
lo = vals[int(0.025 * len(vals))]; hi = vals[int(0.975 * len(vals))]
print("  delta (best4 - single): %+.4f  object-clustered CI [%+.4f, %+.4f]  excludes zero: %s"
      % (obs, lo, hi, lo > 0 or hi < 0))

# per-view single-view AUC (each stored view alone)
print("\n  per-view single-view AUC (each stored view alone):")
for sv in STORED:
    per_q = collections.defaultdict(list)
    for q in sorted({r["query"] for r in rows}):
        for c in sorted({r["cand"] for r in rows if r["query"] == q}):
            ps = pair_scores(q, c)
            sc = ps.get(sv)
            if sc is None:
                continue
            is_truth = any(r["query"] == q and r["cand"] == c and r["is_truth"] for r in rows)
            per_q[q].append((c, is_truth, sc))
    h, rk, auc = rank_metrics(per_q)
    print("    %-8s top-1 %d/%d=%.4f  AUC %.4f"
          % (sv, h, rk, h / rk if rk else 0, sum(a for _, a in auc) / len(auc) if auc else 0))
