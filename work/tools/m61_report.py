"""M61 / STEP 5c -- THE ONE REPORTING FUNCTION.

Every M61 number that is a rank, a top-1, or an AUC is computed HERE and nowhere else.  It exists
because the same numbers were reported two different ways in STEP 5b and one of the two was
mislabelled: the "AUC" in the first table was a POOLED AUC over all pairs of all queries, which
measures whether scores are on a common scale ACROSS queries, not whether a query's own gallery is
ordered.  Both are useful; they are not the same number and must not share a name.

WHAT THIS MODULE REPORTS, AND WHY EACH ONE EXISTS

  top1_rankable   wins / rankable queries.  A query is RANKABLE when its truth object is in its
                  own candidate set.  The denominator is the rankable count, always reported.
  top1_all        wins / ALL queries, with the door-miss count beside it.  A truth the door never
                  shortlisted is a miss of the shipped system, not a failure of the scorer, so it
                  must be visible without being smuggled into the scorer's denominator.
  margin(k)       a win counts only if truth beats the best impostor by MORE than k.  Reported for
                  k = 0, 0.005, 0.01: a top-1 that survives a margin the file format cannot see is
                  a different claim from one that wins by 1e-4.
  auc_within      the AUC of the query's own gallery (truth vs its impostors), averaged over
                  queries.  This is the ordering claim.
  auc_pooled      the AUC over every (truth, impostor) pair of every query at once.  This is the
                  CROSS-QUERY SCALE CONSISTENCY claim and is labelled as such wherever it appears.
  gaps            truth score minus best impostor score, per query.  The sign of the gap is the
                  win; its size is how much of the win is real.
  baselines       the AUC of the mapped-pair count ALONE, and of the candidate node count ALONE,
                  computed the same way, so a score's AUC can be compared with what a raw quantity
                  would have achieved on its own.

AUC is computed by the rank-sum identity with ties counted 0.5, which equals the pairwise
definition P(positive > negative) + 0.5 P(tie) and is O(n log n) instead of O(n*m).
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

MARGINS = (0.0, 0.005, 0.01)


def auc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    """AUC by the rank-sum identity, ties 0.5.  None when either side is empty."""
    if not pos or not neg:
        return None
    values = [(float(v), 1) for v in pos] + [(float(v), 0) for v in neg]
    values.sort(key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1][0] == values[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if values[k][1] == 1:
                rank_sum += avg
        i = j + 1
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2.0) / float(n1 * n0)


def _rank_within(mine: List[Dict[str, Any]], key: Callable[[Dict[str, Any]], float]) -> List[Dict[str, Any]]:
    return sorted(mine, key=lambda r: (-key(r), str(r["cand"])))


def query_table(rows: Sequence[Dict[str, Any]], key: Callable[[Dict[str, Any]], float],
                margins: Sequence[float] = MARGINS) -> List[Dict[str, Any]]:
    """One record per query: rank, gap, margin-robust wins, within-query AUC.  No aggregation."""
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(str(r["query"]), []).append(r)
    out = []
    for q in sorted(by_q):
        mine = by_q[q]
        truth = [r for r in mine if r.get("is_truth")]
        imp = [r for r in mine if not r.get("is_truth")]
        order = _rank_within(mine, key)
        rank = next((i for i, r in enumerate(order, 1) if r.get("is_truth")), None)
        t_score = float(key(truth[0])) if truth else None
        b_imp = max((float(key(r)) for r in imp), default=None)
        gap = (t_score - b_imp) if (t_score is not None and b_imp is not None) else None
        rec = {"query": q, "rankable": bool(truth), "rank": rank,
               "truth_score": t_score, "best_impostor": b_imp, "gap": gap,
               "n_candidates": len(mine),
               "auc_within": (auc([float(key(truth[0]))], [float(key(r)) for r in imp])
                              if truth else None)}
        for m in margins:
            rec["win@%.3f" % m] = bool(gap is not None and gap > m)
        out.append(rec)
    return out


def summarise(rows: Sequence[Dict[str, Any]], key: Callable[[Dict[str, Any]], float],
              label: str = "", margins: Sequence[float] = MARGINS) -> Dict[str, Any]:
    """The full report for ONE arm.  `key` selects the score (or a baseline quantity)."""
    table = query_table(rows, key, margins)
    rankable = [r for r in table if r["rankable"]]
    all_q = table
    pos, neg = [], []
    for r in rows:
        if not any(x["query"] == r["query"] and x["rankable"] for x in table):
            continue
        (pos if r.get("is_truth") else neg).append(float(key(r)))
    within = [r["auc_within"] for r in rankable if r["auc_within"] is not None]
    rep: Dict[str, Any] = {
        "label": label,
        "classes": sorted({str(r["query"]).split("/")[0] for r in rows}),
        "objects": len({str(r["query"]) for r in rows} | {str(r["cand"]) for r in rows}),
        "queries": len(all_q),
        "gallery": max((r["n_candidates"] for r in table), default=0),
        "chance": (1.0 / max((r["n_candidates"] for r in table), default=1)),
        "rankable": len(rankable),
        "door_miss": len(all_q) - len(rankable),
        "top1_rankable": (sum(1 for r in rankable if r["rank"] == 1) / float(len(rankable))
                          if rankable else None),
        "top1_all": sum(1 for r in all_q if r["rank"] == 1) / float(len(all_q)),
        "auc_within": (statistics.fmean(within) if within else None),
        "auc_pooled": auc(pos, neg),
        "table": table,
    }
    for m in margins:
        k = "win@%.3f" % m
        rep["top1_margin_%.3f" % m] = (sum(1 for r in rankable if r[k]) / float(len(rankable))
                                       if rankable else None)
    return rep


def variant_key(arm: str) -> Callable[[Dict[str, Any]], float]:
    """The score of one charge arm, read from the row's own `variants`."""
    def key(r: Dict[str, Any]) -> float:
        v = (r.get("charge") or {}).get("variants") or {}
        return float(v.get(arm, r.get("score_off")))
    return key


def mapped_key(r: Dict[str, Any]) -> float:
    """BASELINE: the number of mapped pairs, alone."""
    return float((r.get("charge") or {}).get("n_mapped") or 0.0)


def nodecount_key(r: Dict[str, Any]) -> float:
    """BASELINE: the candidate's own node count, alone.

    `rows` do not store the candidate's node count as a separate field, so this reads the edge
    masses the charge record carries -- which are proportional to the candidate's size -- and
    documents that it is a SIZE proxy rather than pretending to be a node count.  The query-side
    mass is constant within a query, so it does not affect the ordering either way.
    """
    c = r.get("charge") or {}
    return float((c.get("full_edge_mass_a") or 0) + (c.get("full_edge_mass_b") or 0))


def sign_test(wins: int, n: int) -> float:
    """Two-sided exact sign test p-value.  Reported so a 2-vs-0 lead is not called a result."""
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def render(rep: Dict[str, Any]) -> str:
    def f(v, fmt="%.4f"):
        return "-" if v is None else (fmt % v)
    head = ("%s  classes %d  objects %d  queries %d  gallery %d  chance %.4f  rankable %d "
            "(door-miss %d)" % (rep["label"] or "arm", len(rep["classes"]), rep["objects"],
                                rep["queries"], rep["gallery"], rep["chance"],
                                rep["rankable"], rep["door_miss"]))
    rows = [
        head,
        "  top-1 over rankable %s   over ALL %.4f (door-miss %d)"
        % (f(rep["top1_rankable"]), rep["top1_all"], rep["door_miss"]),
        "  margin-robust top-1 (@0 %.4f, @0.005 %.4f, @0.01 %.4f)"
        % (rep["top1_margin_0.000"] or 0.0, rep["top1_margin_0.005"] or 0.0,
           rep["top1_margin_0.010"] or 0.0),
        "  AUC within-query %s   AUC pooled (cross-query scale consistency) %s"
        % (f(rep["auc_within"]), f(rep["auc_pooled"])),
    ]
    return "\n".join(rows)


def load(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def gap_table(rep: Dict[str, Any]) -> str:
    lines = ["  query        rank  truth   best-imp  gap"]
    for r in rep["table"]:
        lines.append("  %-11s %5s  %s  %s  %s"
                     % (r["query"], r["rank"] if r["rankable"] else "-",
                        "-" if r["truth_score"] is None else "%.6f" % r["truth_score"],
                        "-" if r["best_impostor"] is None else "%.6f" % r["best_impostor"],
                        "-" if r["gap"] is None else "%+.6f" % r["gap"]))
    return "\n".join(lines)
