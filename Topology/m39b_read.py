"""M39B / step 7 -- THE READ.  One query view per object against a pool of stored view-graphs.

THE RULE, WRITTEN BEFORE A CELL IS SCORED.

  * Objects: the corpus's own 80 (DEV + FRESH), `m43_eval.all_keys()`.
  * Stored views: `placement_views.ladder(4)` -- four views per object.
  * Query view: the FIRST of `placement_views.QUERY_VIEWS`, which is the ladder's complement and is
    the view farthest from every stored view (the ladder is a maximal angular spread).
  * A query is scored against EVERY stored view of EVERY object in the pool, with the shipped
    matcher and nothing else; the object holding the best-scoring stored view is the answer.
    Chance is 1/|pool|.

  Arms (one matcher, one grid, the flags of the arm and nothing else):
    A  sparse only                     (dense layer off, graded populations off)
    B  sparse + dense joined           (the joined view-graph, populations still off)
    C  B + graded populations          (the M38/A1 representation)
    D  C with the perceptual L* grey   (GREY_FORM="lstar") -- the optional single flag

PRICE, MEASURED BEFORE THE RUN.  One cell is a graph build (cached per arm/object/view) plus one
`joint_mcs` call; measured over 400 finished cells it is **16.2 s/cell** (matcher 11-14 s, build
0.4 s warm).  The full grid -- 40 objects, k=4 -- is 40 x (39x4 + 4) = 6,400 cells per arm, i.e.
**28.8 h per arm and 115 h for four arms**.  That is why the committed read is `--pool 10 --k 1`
(100 cells/arm, 1 h 48 min for four arms; see Topology/M39_REPORT.md Part B), and why this runner
is resumable, incremental and reports a PARTIAL n with the exact cells it completed.

WRITES.  One JSON row per cell, appended and flushed as it finishes, to
`.cache/m39b_read/cells.jsonl`.  A row already present is skipped on restart, so the run can be
stopped and started again without losing or repeating work.

    python Topology/m39b_read.py --run --arms A,B,C,D --pool 0           (background)
    python Topology/m39b_read.py --analyse                               (reads the jsonl)
"""
from __future__ import annotations

import argparse
import json
import os
import math
import random
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

OUTDIR = os.path.join(ROOT, ".cache", "m39b_read")
CELLS = os.path.join(OUTDIR, "cells.jsonl")
SEED = 20261118
N_BOOT = 10000


# --------------------------------------------------------------------------- the plan
def _eval():
    from Topology import m43_eval as E
    return E


def pool_keys(n: int = 0) -> List[str]:
    """The pool: every object the corpus holds, in sorted key order (or its first `n`)."""
    ks = _eval().all_keys()
    return ks[:int(n)] if n else ks


def stored_views(k: int = 4) -> List[str]:
    from matching import placement_views as V
    return list(V.ladder(k))


def query_view() -> str:
    from matching import placement_views as V
    return str(V.QUERY_VIEWS[0])


def cells(pool: Sequence[str], arms: Sequence[str], k: int = 4) -> Iterable[Tuple[str, str, str, str]]:
    """(arm, query key, stored key, stored view) in the order the run should take them.

    Ordered so a QUERY finishes before the next one starts: a query row is only usable when every
    stored view of every pool object has been scored, so the cycle is
    arm -> query -> stored object -> stored view.
    """
    sv = stored_views(k)
    qv = query_view()
    for arm in arms:
        for q in pool:
            for s in pool:
                if s == q:
                    continue          # the true object is scored like any other, below
                for view in sv:
                    yield (arm, q, s, view)
            for view in sv:           # the true object's own views: the same-object cells
                yield (arm, q, q, view)


# --------------------------------------------------------------------------- the arm
def set_arm(arm: str) -> None:
    """The arm's flags and nothing else; the matcher's own speed path is identical in all arms."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    on = arm in ("B", "C", "D")
    P.PLACEMENT_DENSE_FIELD = on
    P.PLACEMENT_DENSE_JOIN = on
    P.PLACEMENT_DOOR_DENSE_WIRING = on
    P.PLACEMENT_GRADED_POPULATIONS = arm in ("C", "D")
    #: arm D is C with the perceptual grey: the ONE optional flag
    P.GREY_FORM = "lstar" if arm == "D" else "linear"
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.MATCH_PRUNE_BY_CONTENT = True
    P.MATCH_PRUNE_TOP_K = 8
    P.MATCH_ALIGN_SPARSE = True


def score_cell(store: Dict[Any, Any], arm: str, qkey: str, skey: str, sview: str) -> Dict[str, Any]:
    """One cell: the door's own configuration (`pair_score`, exactly), on this arm's graphs."""
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs

    t0 = time.time()
    ia, ga, _ = store.setdefault((arm, qkey), FE.cell(_eval()._paths(qkey, query_view()), "core"))
    ib, gb, _ = store.setdefault((arm, skey, sview), FE.cell(_eval()._paths(skey, sview), "core"))
    t1 = time.time()
    qa, qb = PJ.places_only(ga.subgraph), PJ.places_only(gb.subgraph)
    kw: Dict[str, Any] = {}
    if arm in ("B", "C", "D"):
        qj = getattr(qa, "pre_join", None) or ga.subgraph
        rj = getattr(qb, "pre_join", None) or gb.subgraph
        kw["dense_wiring"] = (qj, rj)
    c = joint_mcs(qa, qb, ga.sigs, gb.sigs, placement_images=(ia, ib), **kw)
    t2 = time.time()
    return {"arm": arm, "q": qkey, "s": skey, "sv": sview,
            "score": float(c.score_shipped), "score_wired": float(getattr(c, "score_wired", 0.0)),
            "mapped": len(c.mapping),
            "dense_matched": int((c.dense_record or {}).get("match", {}).get("n_matched", 0)),
            "build_s": round(t1 - t0, 2), "match_s": round(t2 - t1, 2)}


# --------------------------------------------------------------------------- the run
def run(arms: Sequence[str], pool_n: int = 0, k: int = 4, budget_s: float = 0.0,
        cells_file: str = CELLS) -> None:
    os.makedirs(os.path.dirname(cells_file), exist_ok=True)
    pool = pool_keys(pool_n)
    done = set()
    if os.path.exists(cells_file):
        with open(cells_file) as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                    done.add((d["arm"], d["q"], d["s"], d["sv"]))
                except Exception:
                    continue
    store: Dict[Any, Any] = {}
    t0 = time.time()
    n = 0
    with open(cells_file, "a") as fh:
        for arm in arms:
            set_arm(arm)
            for row in cells(pool, (arm,), k):
                if row in done:
                    continue
                _, q, s, view = row
                rec = score_cell(store, arm, q, s, view)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                n += 1
                if n % 10 == 0:
                    print("[%s] %d cells, %.1f s/cell, %.0f s elapsed"
                          % (arm, n, (time.time() - t0) / n, time.time() - t0), flush=True)
                if budget_s and (time.time() - t0) > budget_s:
                    print("budget reached after %d cells" % n, flush=True)
                    return


# --------------------------------------------------------------------------- the analysis
def _cls(key: str) -> str:
    return str(key).split("/")[0]


def load_cells(cells_file: str = CELLS) -> List[Dict[str, Any]]:
    out = []
    if not os.path.exists(cells_file):
        return out
    with open(cells_file) as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def per_query(rows: Sequence[Dict[str, Any]], pool: Sequence[str], k: int = 4,
              field: str = "score_wired") -> Dict[Tuple[str, str], Dict[str, Any]]:
    """(arm, query) -> {rank, top1, top5, gaps} for the queries that are COMPLETE.

    A query is complete only when every stored view of every pool object has a row: a partial row
    would make the best score an artefact of which cells happened to run.
    """
    need = {(s, v) for s in pool for v in stored_views(k)}
    seen: Dict[Tuple[str, str], Dict[Tuple[str, str], float]] = {}
    for r in rows:
        if r["s"] not in pool:
            continue
        seen.setdefault((r["arm"], r["q"]), {})[(r["s"], r["sv"])] = float(r[field])
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (arm, q), got in seen.items():
        if not need.issubset(got.keys()):
            continue
        best: Dict[str, float] = {}
        for (s, _v), val in got.items():
            best[s] = max(best.get(s, float("-inf")), val)
        order = sorted(best, key=lambda s: (-best[s], s))
        rank = order.index(q) + 1 if q in order else len(order) + 1
        same = best.get(q, float("nan"))
        same_cls = [best[s] for s in best if s != q and _cls(s) == _cls(q)]
        cross = [best[s] for s in best if _cls(s) != _cls(q)]
        out[(arm, q)] = {
            "rank": rank, "top1": float(rank == 1), "top5": float(rank <= 5),
            "same": same,
            "same_class": (sum(same_cls) / len(same_cls)) if same_cls else float("nan"),
            "cross": (sum(cross) / len(cross)) if cross else float("nan"),
            "n_pool": len(best),
        }
    return out


def analyse(cells_file: str = CELLS, pool_n: int = 0, k: int = 4,
            field: str = "score_wired") -> Dict[str, Any]:
    pool = pool_keys(pool_n)
    rows = load_cells(cells_file)
    pq = per_query(rows, pool, k, field)
    arms = sorted({a for a, _q in pq})
    rep: Dict[str, Any] = {"cells": len(rows), "pool": len(pool), "field": field, "arms": {}}
    for arm in arms:
        qs = sorted(q for a, q in pq if a == arm)
        if not qs:
            continue
        t1 = sum(pq[(arm, q)]["top1"] for q in qs) / len(qs)
        t5 = sum(pq[(arm, q)]["top5"] for q in qs) / len(qs)
        gaps = {name: [pq[(arm, q)][name] for q in qs] for name in ("same", "same_class", "cross")}
        rep["arms"][arm] = {
            "n_queries_complete": len(qs),
            "top1": t1, "top5": t5, "chance": 1.0 / max(len(pool), 1),
            "mean_gap_same_object": _mean(gaps["same"]),
            "mean_gap_same_class": _mean(gaps["same_class"]),
            "mean_gap_cross_class": _mean(gaps["cross"]),
            "queries": qs,
        }
    #: the paired comparison, object-clustered: each object contributes ONE query, so the
    #: bootstrap resamples objects, not cells.
    pairs = []
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            a, b = arms[i], arms[j]
            common = sorted(q for x, q in pq if x == a and (b, q) in pq)
            if not common:
                continue
            da = [pq[(a, q)]["top1"] - pq[(b, q)]["top1"] for q in common]
            diff = _mean(da)
            disc = sum(1 for d in da if d != 0.0)
            rng = random.Random(SEED)
            boots = []
            for _ in range(N_BOOT):
                sample = [da[rng.randrange(len(da))] for _ in da]
                boots.append(_mean(sample))
            boots.sort()
            lo = boots[int(0.025 * len(boots))]
            hi = boots[int(0.975 * len(boots)) - 1]
            rep.setdefault("paired", {})["%s-%s" % (a, b)] = {
                "n": len(common), "delta_top1": diff, "ci95": [lo, hi],
                "discordant": disc,
                #: [M44 / 3] SE = sqrt(p/n), p = discordant/n -> sqrt(disc)/n.  `sqrt(disc/n)`
                #: was sqrt(n) too large (0.877 instead of 0.277 on the L* arm).
                "se_from_discordance": (math.sqrt(disc) / len(common) if common else 0.0),
                "mde_1p96se": (1.96 * math.sqrt(disc) / len(common) if common else 0.0),
            }
    return rep


def _mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x == x]
    return float(sum(xs) / len(xs)) if xs else float("nan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="M39B step 7: the read")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--arms", default="A,B,C,D")
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--budget-s", type=float, default=0.0)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.run:
        run([x.strip() for x in a.arms.split(",") if x.strip()], a.pool, a.k, a.budget_s)
    if a.analyse:
        print(json.dumps(analyse(pool_n=a.pool, k=a.k), indent=1)[:6000])
