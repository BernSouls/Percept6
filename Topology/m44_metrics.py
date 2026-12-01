"""[M44 / 3] SCALE-FREE METRICS for the read.

WHY.  The M39 read reported "gaps" -- the mean same-object score minus the mean same-class and
cross-class scores -- and the dense layer halved every gap while changing no rank.  A gap is a
difference of scores in the matcher's own units, so it moves when the SCALE moves, and the dense
layer moves the scale (it changes the mass).  A number that is supposed to measure signal must not
be a function of the unit.  These are the metrics that are not:

  rank        the position of the true object in the query's own ordering (1 = found)
  top-1/top-5 whether the true object is first / in the first five
  MRR         the mean of 1/rank
  AUC         P(score of a same-object pair > score of a different-object pair), over every
              (same, different) combination for that query -- scale-free by construction, and the
              one metric here that uses the DIFFERENT-object scores as a distribution rather than
              a summary of it
  gap/spread  (mean same - mean different) / sd(different): the separation in units of the
              different-object spread, i.e. a d-prime.  It is reported BESIDE the raw gap so the
              reader can see which of the two moved.

Everything is computed per QUERY and averaged; the paired bootstrap in the read clusters on the
object, because a query contributes exactly one object.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple


def _mean(xs: Sequence[float]) -> float:
    xs = [float(x) for x in xs if x == x]
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _sd(xs: Sequence[float]) -> float:
    xs = [float(x) for x in xs if x == x]
    if len(xs) < 2:
        return float("nan")
    m = _mean(xs)
    return float((sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5)


def per_query(rows: Sequence[Dict[str, Any]], pool: Sequence[str], k: int,
              field: str = "score_wired", stored: Sequence[str] | None = None,
              topk: int | None = None,
              ) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """(arm, query) -> the metrics of that query, for the queries whose cells are all present.

    A query is COMPLETE only when every stored view of every pool object has a row: otherwise the
    best score would be an artefact of which cells happened to run.
    """
    from Topology import m39b_read as R
    sv = list(stored) if stored is not None else R.stored_views(k)
    #: [M44 / 4] THE SHORTLIST IS PART OF THE PLAN.  With `topk` set, a query is complete when every
    #: stored view of every SHORTLISTED object is present -- the objects the read intended to score
    #: -- and not when the whole pool is.  The shortlist is a pure function of the images, so the
    #: analysis recomputes it rather than trusting the run to have written it down.
    if topk is None:
        need_for = {str(q): {(str(s), str(v)) for s in pool for v in sv} for q in pool}
    else:
        from Topology import m44_read as RD
        need_for = {str(q): {(str(s), str(v)) for s in RD.shortlist(pool, q, k, topk) for v in sv}
                    for q in pool}
    seen: Dict[Tuple[str, str], Dict[Tuple[str, str], float]] = {}
    for r in rows:
        if str(r.get("s")) not in set(str(x) for x in pool):
            continue
        seen.setdefault((str(r["arm"]), str(r["q"])), {})[(str(r["s"]), str(r["sv"]))] = float(r[field])
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (arm, q), got in seen.items():
        if not need_for.get(str(q), set()).issubset(got.keys()):
            continue
        best: Dict[str, float] = {}
        for (s, _v), val in got.items():
            best[s] = max(best.get(s, float("-inf")), val)
        order = sorted(best, key=lambda s: (-best[s], s))
        rank = order.index(q) + 1 if q in order else len(order) + 1
        same = best.get(q, float("nan"))
        diff = [v for s, v in best.items() if s != q]
        #: AUC by counting: every same-object score against every different-object score
        wins = float("nan")
        if same == same and diff:
            wins = sum(1.0 if same > d else (0.5 if same == d else 0.0) for d in diff) / len(diff)
        out[(arm, q)] = {"rank": int(rank), "top1": float(rank == 1), "top5": float(rank <= 5),
                         "rr": 1.0 / rank, "mrr": 1.0 / rank, "same": same, "diff_mean": _mean(diff),
                         "diff_sd": _sd(diff), "auc": wins, "n_pool": len(best)}
    return out


def summarise(pq: Dict[Tuple[str, str], Dict[str, Any]], arm: str,
              pool_n: int) -> Dict[str, Any]:
    """The arm's numbers, per query and averaged."""
    qs = sorted(q for a, q in pq if a == arm)
    if not qs:
        return {"n_queries": 0}
    gap = [pq[(arm, q)]["same"] - pq[(arm, q)]["diff_mean"] for q in qs]
    #: the per-query d-prime: the same-object score above the different-object spread, per query
    dprime = [(pq[(arm, q)]["same"] - pq[(arm, q)]["diff_mean"]) / pq[(arm, q)]["diff_sd"]
              for q in qs if pq[(arm, q)]["diff_sd"] and pq[(arm, q)]["diff_sd"] == pq[(arm, q)]["diff_sd"]]
    return {"n_queries": len(qs), "chance_top1": 1.0 / max(pool_n, 1),
            "top1": _mean([pq[(arm, q)]["top1"] for q in qs]),
            "top5": _mean([pq[(arm, q)]["top5"] for q in qs]),
            "mrr": _mean([pq[(arm, q)]["rr"] for q in qs]),
            "auc": _mean([pq[(arm, q)]["auc"] for q in qs]),
            "mean_rank": _mean([pq[(arm, q)]["rank"] for q in qs]),
            "gap": _mean(gap), "spread": _mean([pq[(arm, q)]["diff_sd"] for q in qs]),
            "dprime": _mean(dprime), "queries": qs}


def auc_ci(pq: Dict[Tuple[str, str], Dict[str, Any]], arm: str, n_boot: int = 10000,
           seed: int = 20261118) -> Dict[str, Any]:
    """Object-clustered bootstrap CI for an arm's AUC (one object = one query)."""
    import random
    qs = sorted(q for a, q in pq if a == arm)
    vals = [pq[(arm, q)]["auc"] for q in qs if pq[(arm, q)]["auc"] == pq[(arm, q)]["auc"]]
    if len(vals) < 2:
        return {"auc": _mean(vals), "ci95": [float("nan"), float("nan")], "n": len(vals)}
    rng = random.Random(seed)
    boots = []
    for _ in range(int(n_boot)):
        boots.append(_mean([vals[rng.randrange(len(vals))] for _ in vals]))
    boots.sort()
    return {"auc": _mean(vals), "ci95": [boots[int(0.025 * len(boots))],
                                         boots[int(0.975 * len(boots)) - 1]], "n": len(vals)}


def paired(pq: Dict[Tuple[str, str], Dict[str, Any]], a: str, b: str, metric: str = "top1",
           n_boot: int = 10000, seed: int = 20261118) -> Dict[str, Any]:
    """Paired, object-clustered difference (a - b) with a CI and the discordance-based MDE.

    `mde` is computed from the OBSERVED discordance: with p = (queries where a and b disagree)/n, the
    standard error of the paired mean difference is sqrt(p/n) (the difference is 0 on every
    concordant query and +-1 on every discordant one), so the smallest effect this n could resolve
    at 95 % is 1.96*sqrt(p/n).  A difference smaller than its own MDE is not a result.
    """
    import math
    import random
    common = sorted(q for x, q in pq if x == a and (b, q) in pq)
    if not common:
        return {"n": 0}
    da = [pq[(a, q)][metric] - pq[(b, q)][metric] for q in common]
    diff = _mean(da)
    disc = sum(1 for d in da if d != 0.0)
    rng = random.Random(seed)
    boots = []
    for _ in range(int(n_boot)):
        boots.append(_mean([da[rng.randrange(len(da))] for _ in da]))
    boots.sort()
    #: the discordance formula is the paired-difference standard error for a BINARY metric; for a
    #: continuous one (AUC, MRR) there is no p_discordant and the CI is the report.
    binary = metric in ("top1", "top5")
    #: [M44 / 3] SE = sqrt(p/n) with p = discordant/n, i.e. sqrt(disc)/n.  The earlier formula in
    #: this tree was sqrt(disc/n), which is sqrt(n) too large: on the M39 L* arm (disc 2 of 10) it
    #: reported an MDE of 0.877 where the correct one is 0.277.
    se = (math.sqrt(disc) / len(common)) if (common and binary) else float("nan")
    return {"n": len(common), "delta": diff, "binary": binary,
            "ci95": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]],
            "discordant": disc, "p_discordant": disc / len(common),
            "se_from_discordance": se,
            "mde_1p96se": (1.96 * se) if binary else float("nan")}
