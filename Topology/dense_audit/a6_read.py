"""dense_audit / a6 -- the read's statistics, computed from a cells file and nothing else.

WHAT IT REPORTS, PER ARM (the list was fixed before the read; none of it is tuned afterwards):

  * n queries, n classes, n cells, and the chance level of the ranking it is measured on
  * top-1, top-5, MRR, AUC (each query's truth against every distractor in its own shortlist)
  * the exact (Clopper-Pearson) 95 % interval for the top-1 rate
  * the paired differences A-vs-B and A-vs-D, clustered by QUERY (one query = one object, so this is
    the object-clustered bootstrap the mission asked for): mean difference, 95 % interval, the number
    of discordant queries, and the minimum detectable effect 1.96*sqrt(discordant)/n

An arm ordering is only printed as a claim when n >= 16 queries AND >= 8 classes; below that the
script prints the numbers and says, in as many words, that no ordering may be claimed.

    python3 Topology/dense_audit/a6_read.py --cells .cache/m46_read/cells_k1.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

MIN_Q, MIN_C = 16, 8


def _rank(sc: Dict[str, float], q: str) -> int:
    order = sorted(sc, key=lambda s: (-sc[s], s))
    return order.index(q) + 1 if q in order else len(order) + 1


def _auc(sc: Dict[str, float], q: str) -> float:
    if q not in sc:
        return 0.5
    others = [v for s, v in sc.items() if s != q]
    if not others:
        return 0.5
    return sum(1.0 if sc[q] > v else (0.5 if sc[q] == v else 0.0) for v in others) / len(others)


def _load(path: str) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], List[str], List[str]]:
    by: Dict[str, Dict[str, Dict[str, float]]] = {}
    rows = [json.loads(l) for l in open(path)]
    for r in rows:
        #: a gallery of k views is the MAX over them -- the same aggregation the read uses; taking the
        #: last row instead would silently report one arbitrary view.
        d = by.setdefault(r["arm"], {}).setdefault(r["q"], {})
        d[r["s"]] = max(d.get(r["s"], float("-inf")), float(r["score"]))
    arms = sorted(by)
    qs = sorted({q for a in arms for q in by[a]})
    return by, arms, qs


def _cp(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    by, arms, qs = _load(a.cells)
    classes = sorted({q.split("/")[0] for q in qs})
    n_pool = max(len(v) for arm in arms for v in by[arm].values())
    print("cells file: %s" % a.cells)
    print("arms: %s   queries: %d   classes: %d %s   largest ranking: %d objects"
          % (arms, len(qs), len(classes), classes, n_pool))
    print("chance: top-1 %.4f on this ranking (1/%d); the mission's 0.025 is the 1/40 pool level"
          % (1.0 / n_pool, n_pool))
    per: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        ranks, mrrs, aucs, tops = {}, {}, {}, []
        for q, sc in by[arm].items():
            r = _rank(sc, q)
            ranks[q] = r
            mrrs[q] = 1.0 / r
            aucs[q] = _auc(sc, q)
        n = len(ranks)
        k1 = sum(1 for r in ranks.values() if r == 1)
        lo, hi = _cp(k1, n)
        per[arm] = {"n": n, "ranks": ranks, "mrr": mrrs, "auc": aucs,
                    "top1": k1 / n, "top1_ci": (lo, hi),
                    "top5": sum(1 for r in ranks.values() if r <= 5) / n,
                    "mrr_mean": sum(mrrs.values()) / n,
                    "auc_mean": sum(aucs.values()) / n}
        print("\n%-3s n=%2d  top-1 %.3f  95%% [%.3f, %.3f]  top-5 %.3f  MRR %.3f  AUC %.3f"
              % (arm, n, per[arm]["top1"], lo, hi, per[arm]["top5"],
                 per[arm]["mrr_mean"], per[arm]["auc_mean"]))
        for c in classes:
            rs = [v for q, v in ranks.items() if q.split("/")[0] == c]
            if rs:
                print("     %-8s n=%d top-1 %.2f MRR %.3f" % (c, len(rs),
                      sum(1 for r in rs if r == 1) / len(rs), sum(1.0 / r for r in rs) / len(rs)))

    #: paired, query-clustered.  A query is a whole object, so clustering by query IS clustering by
    #: object; the bootstrap resamples queries with replacement and recomputes the arm means.
    print("\npaired (query-clustered bootstrap, %d resamples):" % a.boot)
    random.seed(20261118)
    for other in [x for x in arms if x != "A"]:
        common = [q for q in qs if q in per["A"]["ranks"] and q in per[other]["ranks"]]
        if not common:
            continue
        for metric, table in (("top-1", "ranks"), ("MRR", "mrr")):
            diffs, disc = [], 0
            for q in common:
                if table == "ranks":
                    da = 1.0 if per["A"]["ranks"][q] == 1 else 0.0
                    db = 1.0 if per[other]["ranks"][q] == 1 else 0.0
                else:
                    da, db = per["A"]["mrr"][q], per[other]["mrr"][q]
                if abs(da - db) > 1e-12:
                    disc += 1
                diffs.append(da - db)
            n = len(diffs)
            mean = sum(diffs) / n
            boot = []
            for _ in range(a.boot):
                s = sum(diffs[random.randrange(n)] for _ in range(n)) / n
                boot.append(s)
            boot.sort()
            lo, hi = boot[int(0.025 * a.boot)], boot[int(0.975 * a.boot) - 1]
            mde = 1.96 * (disc ** 0.5) / n if disc else 0.0
            print("  A - %-2s %-5s  mean %+0.4f  95%% [%+0.4f, %+0.4f]  discordant %d/%d  "
                  "MDE %.4f  -> %s" % (other, metric, mean, lo, hi, disc, n, mde,
                                       "distinguishable" if lo > 0 or hi < 0 else "NOT distinguishable"))
    enough = len(qs) >= MIN_Q and len(classes) >= MIN_C
    print("\nordering claim: %s (need >= %d queries and >= %d classes; have %d / %d)"
          % ("ALLOWED" if enough else "NOT ALLOWED", MIN_Q, MIN_C, len(qs), len(classes)))
    json.dump({k: {kk: vv for kk, vv in v.items() if kk in
                   ("n", "top1", "top1_ci", "top5", "mrr_mean", "auc_mean", "ranks")}
               for k, v in per.items()},
              open(os.path.join(ROOT, "Topology", "dense_audit", "a6_read.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
