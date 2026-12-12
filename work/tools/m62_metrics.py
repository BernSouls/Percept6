"""M62 -- ONE SHARED METRICS module for every read.

The critical rule: **group by (query, bin)**, never by query alone. The M61 Stage A analyser
grouped by query only for the "ALL" scope, which pooled the three bins of an object into one
object-level number and mis-labelled it as per-query retrieval (M62 / F6). Every metric here
groups by (query, bin) and asserts each group has exactly the candidate count.

A test (tests/test_m62_metrics.py) fails if grouping by query alone is used.
"""
from __future__ import annotations
import collections
import random
from typing import Any, Dict, List, Optional, Tuple


def groups(rows: List[Dict[str, Any]], cand_count: int = 8) -> Dict[Tuple[str, str], List[Dict]]:
    """Group rows by (query, bin). Asserts every group has exactly `cand_count` candidates."""
    out: Dict[Tuple[str, str], List[Dict]] = collections.defaultdict(list)
    for r in rows:
        if r.get("rejected") or r.get("error"):
            continue
        out[(r["query"], r["bin"])].append(r)
    bad = {k: len(v) for k, v in out.items() if len(v) != cand_count}
    if bad:
        raise AssertionError(
            "grouping by (query,bin) found %d groups with != %d candidates: %r"
            % (len(bad), cand_count, dict(list(bad.items())[:5])))
    return dict(out)


def _wauc(pairs: List[Dict], key: str) -> Optional[float]:
    lab = [1 if r["is_truth"] else 0 for r in pairs]
    if sum(lab) == 0 or sum(lab) == len(lab):
        return None
    vals = [r[key] for r in pairs if r.get(key) is not None]
    if len(vals) != len(pairs):
        return None
    #: [D6] AVERAGE-RANK TIES.  The old code assigned distinct sequential ranks
    #: (i+1) to tied scores, which breaks the Mann-Whitney U statistic whenever
    #: two candidates share a score.  Tied values get the mean of the ranks they
    #: would occupy -- equivalent to the pairwise (concordant + 0.5*ties)/(n1*n0)
    #: definition and invariant to permutation.
    srt = sorted(pairs, key=lambda r: r[key])
    ranks: Dict[int, float] = {}
    i = 0
    n = len(srt)
    while i < n:
        j = i
        v = srt[i][key]
        while j < n and srt[j][key] == v:
            j += 1
        avg = (i + 1 + j) / 2.0  # 1-based average of ranks i+1 .. j
        for k in range(i, j):
            ranks[id(srt[k])] = avg
        i = j
    n1 = sum(lab); n0 = len(lab) - n1
    rsum = sum(ranks[id(r)] for r in pairs if r["is_truth"])
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def top1(pairs: List[Dict], key: str) -> Tuple[int, int, int, int]:
    """(hit_rankable, n_rankable, hit_all, n_all).

    [D6] TIE-AWARE: a hit counts when the truth is AMONG the candidates sharing
    the maximum score (a tie at the top is a win, since a tie-break could pick
    the truth), not only when the first max happens to be the truth.
    """
    n_all = len(pairs)
    if not pairs:
        return 0, 0, 0, 0
    mx = max(r[key] for r in pairs)
    top = [r for r in pairs if r[key] == mx]
    hit = 1 if any(r["is_truth"] for r in top) else 0
    cand = [r for r in pairs if r["is_truth"]]
    if not cand:
        return 0, 0, hit, n_all
    return hit, 1, hit, n_all


def per_group(rows: List[Dict], key: str, cand_count: int = 8) -> List[Dict]:
    """Per-(query,bin) top-1 (rankable AND all) and within-query AUC for one arm."""
    out = []
    for (q, b), pairs in groups(rows, cand_count).items():
        h_rk, n_rk, h_all, n_all = top1(pairs, key)
        out.append({"query": q, "bin": b, "top1_rankable": h_rk, "n_rankable": n_rk,
                    "top1_all": h_all, "n_all": n_all, "auc": _wauc(pairs, key)})
    return out


def aggregate(rows: List[Dict], key: str, cand_count: int = 8) -> Dict[str, Any]:
    """Aggregate one arm over all bins and per bin."""
    pg = per_group(rows, key, cand_count)
    aucs = [x["auc"] for x in pg if x["auc"] is not None]
    all_top1 = sum(x["top1_rankable"] for x in pg)
    all_rk = sum(x["n_rankable"] for x in pg)
    per_bin: Dict[str, Dict] = {}
    for b in ("N", "M", "F"):
        sub = [x for x in pg if x["bin"] == b]
        ba = [x["auc"] for x in sub if x["auc"] is not None]
        per_bin[b] = {
            "auc": (sum(ba) / len(ba)) if ba else None,
            "top1_rankable": sum(x["top1_rankable"] for x in sub),
            "n_rankable": sum(x["n_rankable"] for x in sub),
            "n_groups": len(sub),
        }
    return {"auc_mean": (sum(aucs) / len(aucs)) if aucs else None,
            "top1_rankable": all_top1, "n_rankable": all_rk,
            "top1_rankable_rate": (all_top1 / all_rk) if all_rk else None,
            "n_groups": len(pg), "per_bin": per_bin, "per_group": pg}


def channel_auc(rows: List[Dict], channel: str, cand_count: int = 8) -> Optional[float]:
    """The AUC of one channel (node_query / node_stored / edge / place) pooled over groups."""
    aucs = []
    for (_q, _b), pairs in groups(rows, cand_count).items():
        a = _wauc(pairs, channel)
        if a is not None:
            aucs.append(a)
    return (sum(aucs) / len(aucs)) if aucs else None


def ci_object(a: Dict[str, float], b: Dict[str, float],
              seed: int = 1234, n: int = 20000) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Object-clustered CI on mean(b - a), resampled over OBJECTS. a,b: query -> value.

    [M63-B B2 FIX] Cluster by the FULL object id (e.g. "apple/1"), NOT the class
    (q.split("/")[0] -> "apple"). The old code clustered by class (8 clusters); the
    correct unit is the object instance (16 DEV / 32 CONFIRM). Every CI computed with
    the old code is class-clustered and must be relabelled/re-run."""
    byobj: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for q in a:
        if q in b:
            byobj[q].append((a[q], b[q]))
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


def paired_auc_ci(rows_a: List[Dict], rows_b: List[Dict], key_a: str, key_b: str,
                  cand_count: int = 8) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Object-clustered CI on the within-query-AUC delta between two arms on the SAME rows."""
    ga = groups(rows_a, cand_count)
    gb = groups(rows_b, cand_count)
    a = {k: _wauc(v, key_a) for k, v in ga.items()}
    b = {k: _wauc(v, key_b) for k, v in gb.items()}
    a = {k: v for k, v in a.items() if v is not None}
    b = {k: v for k, v in b.items() if v is not None}
    return ci_object(a, b)
