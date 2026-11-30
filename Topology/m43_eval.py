"""M43 / Part 5: does the direct matcher recognise held-out views, and do dense nodes help?

THE RULE, WRITTEN BEFORE A CELL IS SCORED.  Every query view is matched against EVERY stored
view-graph of EVERY object in the pool, with the shipped matcher and nothing else; the object that
owns the best-scoring stored view wins.  Two arms, SAME matcher, SAME pairs:

    A  the existing view-graph (no dense nodes): PLACEMENT_DENSE_FIELD/JOIN/DOOR_DENSE_WIRING off
    B  the joined view-graph (dense nodes ADDED, nothing removed): all three on

    python Topology/m43_eval.py --objects
    python Topology/m43_eval.py --plan
    python Topology/m43_eval.py --pairs --shard 0/2 --k 4
    python Topology/m43_eval.py --analyse

EVERYTHING IS RESUMABLE.  One JSONL per shard, appended as a cell finishes; a cell already present is
skipped.  Rows are sharded by (query object, query view), so two shards never touch the same row.

THE STATISTIC.  `F_NOTE`: the M35 statistic (top-1 within the candidate pool, and the rank of the
true object among all objects) applied to THIS mission's population -- an M35 number plus the
population-identity offset.  Chance is 1/|pool| = 0.1.  The paired interval is an object-clustered
bootstrap over objects (10,000 resamples, seed 20261118) of B - A.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

OUTDIR = os.path.join(ROOT, ".cache", "m43_eval")
SEED = 20261118
N_BOOT = 10000
#: the held-out pool: ten FRESH objects, the first ten by key -- FRESH was never a ROW in
#: M38-M42, so no object here was used to fit anything.  WRITTEN BEFORE ANY CELL.
POOL = ("apple/4", "apple/8", "car/2", "car/4", "cow/1",
        "cow/5", "cup/3", "cup/8", "dog/10", "dog/6")
#: the query views: the first two of `placement_views.QUERY_VIEWS`, fixed before scoring
N_QUERY_VIEWS = 1
F_NOTE = ("M35 statistic (top-1 within the pool, rank of the true object) on this mission's "
          "population: an M35 number plus the population-identity offset")


_OBJECTS: Dict[str, Any] = {}


def _object_index() -> Dict[str, Any]:
    """object key -> its split record.  The FILE NAME is not the key: `car/4` lives in `2/4` and its
    images are `car11-*`, so the path comes from the record's own reference image."""
    global _OBJECTS
    if _OBJECTS:
        return _OBJECTS
    from Topology import m38_views as M38
    for o in M38.M23.split_objects("DEV") + M38.M23.split_objects("FRESH"):
        _OBJECTS[str(o["key"])] = o
    return _OBJECTS


def all_keys() -> List[str]:
    """Every object the corpus holds (DEV + FRESH), sorted -- 80 keys, the Part D population."""
    return sorted(_object_index())


def set_pool(n: int = 0) -> List[str]:
    """Replace `POOL` with its first `n` keys (0 = all 80).  Deterministic, and printed."""
    global POOL
    ks = all_keys()
    if n and int(n) < len(ks):
        ks = ks[:int(n)]
    POOL = tuple(ks)
    return list(POOL)


def _paths(key: str, view: str) -> str:
    obj = _object_index()[key]
    ref = str(obj["ref"])
    label = os.path.basename(ref).split("-")[0]
    return os.path.join(os.path.dirname(ref) if os.path.isabs(ref) else os.path.join(ROOT, os.path.dirname(ref)),
                        "%s-%s.png" % (label, view))


def _query_views() -> List[str]:
    from matching import placement_views as V
    return list(V.QUERY_VIEWS)[:N_QUERY_VIEWS]


def _stored_views(k: int) -> List[str]:
    from matching import placement_views as V
    return list(V.ladder(k))


def _angles(qview: str, refs: Sequence[str]) -> float:
    from matching import placement_views as V
    return float(V.angle_to_nearest(qview, refs))


def plan(k: int) -> Dict[str, Any]:
    views = _stored_views(k)
    qs = _query_views()
    return {"pool": len(POOL), "stored_views": len(views), "query_views": len(qs),
            "queries": len(POOL) * len(qs),
            "cells_per_arm": len(POOL) * len(qs) * len(POOL) * len(views),
            "cells_both_arms": 2 * len(POOL) * len(qs) * len(POOL) * len(views),
            "chance": 1.0 / len(POOL), "stored": views, "queries": qs}


# ------------------------------------------------------------------------------------ the flags
def _set_arm(arm: str) -> None:
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    #: [M38 / Part D] THREE ARMS, one matcher:
    #:   A  the existing view-graph, sparse (dense layer off, populations off)
    #:   B  the joined view-graph, dense nodes ADDED (populations still off)
    #:   C  B plus the graded populations ON -- the M38/A1 representation
    on = arm in ("B", "C")
    P.PLACEMENT_DENSE_FIELD = on
    P.PLACEMENT_DENSE_JOIN = on
    P.PLACEMENT_DOOR_DENSE_WIRING = on
    P.PLACEMENT_GRADED_POPULATIONS = (arm == "C")
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    # the matcher's own speed path, identical in both arms
    P.MATCH_PRUNE_BY_CONTENT = True
    P.MATCH_PRUNE_TOP_K = 8
    P.MATCH_PRUNE_DENSE_TOP_M = int(getattr(P, "MATCH_PRUNE_DENSE_TOP_M", 0))
    P.MATCH_ALIGN_SPARSE = True


# ------------------------------------------------------------------------------------ one cell
def _cells() -> Dict[Tuple[str, str, str], Any]:
    """(arm, key, view) -> the built cell, kept for the life of the process."""
    return {}


def _cell(store, arm: str, key: str, view: str):
    k = (arm, key, view)
    hit = store.get(k)
    if hit is not None:
        return hit
    from matching import placement_frontend as FE
    p = _paths(key, view)
    if not os.path.exists(p):
        store[k] = (None, None, None)
        return store[k]
    img, g, side = FE.cell(p, "core")
    store[k] = (img, g, side)
    return store[k]


def score_cell(store, arm: str, qkey: str, qview: str, skey: str, sview: str) -> Dict[str, Any]:
    _set_arm(arm)
    import matching.joint_mcs as JM
    t0 = time.time()
    ia, ga, _ = _cell(store, arm, qkey, qview)
    ib, gb, _ = _cell(store, arm, skey, sview)
    t1 = time.time()
    if ga is None or gb is None:
        return {"arm": arm, "q": qkey, "qv": qview, "s": skey, "sv": sview,
                "score": float("nan"), "score_wired": float("nan"), "mapped": 0,
                "build_s": 0.0, "match_s": 0.0, "missing": True}
    c = JM.joint_mcs(ga.subgraph, gb.subgraph, ga.sigs, gb.sigs, placement_images=(ia, ib))
    t2 = time.time()
    return {"arm": arm, "q": qkey, "qv": qview, "s": skey, "sv": sview,
            "score": float(c.score_shipped), "score_wired": float(getattr(c, "score_wired", 0.0)),
            "mapped": len(c.mapping), "build_s": round(t1 - t0, 2), "match_s": round(t2 - t1, 2)}


def _row_shard(row: Tuple[str, ...]) -> int:
    """A DETERMINISTIC shard index: `hash()` is salted per process, so it cannot split rows."""
    import zlib
    return int(zlib.crc32(repr(row).encode())) % 1_000_003


def rows(k: int, arm: str) -> List[Tuple[str, str, str, str]]:
    out = []
    for qkey in POOL:
        for qview in _query_views():
            for skey in POOL:
                for sview in _stored_views(k):
                    out.append((arm, qkey, qview, skey, sview))
    return out


def run(k: int, shard: Tuple[int, int], arm: str | None = None) -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    i, n = shard
    fp = os.path.join(OUTDIR, "cells_k%d_shard%d.jsonl" % (k, i))
    done = set()
    if os.path.exists(fp):
        with open(fp) as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                    done.add((d["arm"], d["q"], d["qv"], d["s"], d["sv"]))
                except Exception:
                    pass
    progress = os.path.join(OUTDIR, "progress_k%d_shard%d.json" % (k, i))
    todo = []
    for arm in (("A", "B") if arm is None else (arm,)):
        # whole objects first: a query row is finished before the next one starts
        for row in rows(k, arm):
            if _row_shard(row) % n != i % n:
                continue
            if row in done:
                continue
            todo.append(row)
    store: Dict[Any, Any] = {}
    t_start = time.time()
    with open(fp, "a") as fh:
        for j, (arm, qkey, qview, skey, sview) in enumerate(todo):
            rec = score_cell(store, arm, qkey, qview, skey, sview)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if j % 5 == 0 or j == len(todo) - 1:
                el = time.time() - t_start
                with open(progress, "w") as ph:
                    json.dump({"k": k, "shard": i, "done": j + 1, "of": len(todo),
                               "elapsed_s": round(el, 1),
                               "s_per_cell": round(el / max(1, j + 1), 2)}, ph, indent=1)
    print(json.dumps({"k": k, "shard": i, "cells": len(todo),
                      "seconds": round(time.time() - t_start, 1)}, indent=1))


# ---------------------------------------------------------------------------------- the analysis
def _load(k: int) -> List[Dict[str, Any]]:
    out = []
    for i in range(0, 8):
        fp = os.path.join(OUTDIR, "cells_k%d_shard%d.jsonl" % (k, i))
        if not os.path.exists(fp):
            continue
        with open(fp) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    # de-duplicate (shards never overlap, but a resumed cell can be written twice)
    seen = {}
    for d in out:
        seen[(d["arm"], d["q"], d["qv"], d["s"], d["sv"])] = d
    return list(seen.values())


def _ranking(cells: List[Dict[str, Any]]) -> Dict[Tuple[str, str, str], List[Tuple[str, float]]]:
    """(arm, query object, query view) -> objects sorted by their best stored view."""
    best: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for d in cells:
        key = (d["arm"], d["q"], d["qv"])
        cur = best.setdefault(key, {})
        if d["s"] not in cur or d["score"] > cur[d["s"]]:
            cur[d["s"]] = d["score"]
    out = {}
    for key, per_obj in best.items():
        full = len(per_obj) == len(POOL)
        out[key] = (sorted(per_obj.items(), key=lambda t: (-t[1], t[0])), full)
    return out


def analyse(k: int) -> Dict[str, Any]:
    import numpy as np
    cells = _load(k)
    ranks = _ranking(cells)
    res: Dict[str, Any] = {"k": k, "cells": len(cells), "pool": list(POOL),
                           "chance": 1.0 / len(POOL), "f_note": F_NOTE, "by_arm": {}}
    for arm in ("A", "B"):
        top1, rk, n_rows, complete = [], [], 0, 0
        for (a, q, qv), (order, full) in sorted(ranks.items()):
            if a != arm:
                continue
            complete += int(full)
            n_rows += 1
            names = [o for o, _ in order]
            top1.append(1.0 if names[0] == q else 0.0)
            rk.append(names.index(q) + 1 if q in names else len(POOL) + 1)
        res["by_arm"][arm] = {"rows": n_rows, "complete_rows": complete,
                              "top1": float(np.mean(top1)) if top1 else None,
                              "mean_rank": float(np.mean(rk)) if rk else None,
                              "ranks": rk}
    # the paired, object-clustered interval for B - A on top-1 and on mean rank
    per_obj: Dict[str, Dict[str, List[float]]] = {}
    for (a, q, qv), (order, _full) in ranks.items():
        names = [o for o, _ in order]
        d = per_obj.setdefault(q, {})
        d.setdefault(a, []).append((1.0 if names[0] == q else 0.0,
                                    float(names.index(q) + 1 if q in names else len(POOL) + 1)))
    objs = sorted(o for o, d in per_obj.items() if "A" in d and "B" in d)
    rng = np.random.default_rng(SEED)
    boot_t1, boot_rk = [], []
    if objs:
        arr_t1 = {o: (float(np.mean([x for x, _ in per_obj[o]["B"]])) -
                      float(np.mean([x for x, _ in per_obj[o]["A"]]))) for o in objs}
        arr_rk = {o: (float(np.mean([y for _, y in per_obj[o]["B"]])) -
                      float(np.mean([y for _, y in per_obj[o]["A"]]))) for o in objs}
        for _ in range(N_BOOT):
            pick = rng.choice(len(objs), size=len(objs), replace=True)
            boot_t1.append(float(np.mean([arr_t1[objs[i]] for i in pick])))
            boot_rk.append(float(np.mean([arr_rk[objs[i]] for i in pick])))
        res["paired"] = {
            "objects": objs,
            "delta_top1": float(np.mean(list(arr_t1.values()))),
            "delta_top1_ci": [float(np.percentile(boot_t1, 2.5)),
                              float(np.percentile(boot_t1, 97.5))],
            "delta_mean_rank": float(np.mean(list(arr_rk.values()))),
            "delta_mean_rank_ci": [float(np.percentile(boot_rk, 2.5)),
                                   float(np.percentile(boot_rk, 97.5))],
            "n_boot": N_BOOT, "seed": SEED, "clusters": len(objs)}
    # the angle of every query to the nearest stored view of its own object
    stored = _stored_views(k)
    res["query_angles"] = {qv: _angles(qv, stored) for qv in _query_views()}
    fam = os.path.join(OUTDIR, "m43_analysis_k%d.json" % k)
    with open(fam, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--k", type=int, default=4)
    #: [M38 / Part D] how many objects the pool holds (0 = all eighty).  Chance is 1/pool, so the
    #: size is printed with every rate; a reduced pool is a reduced read, not a different one.
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--arm", default="")
    a = ap.parse_args()
    if a.pool:
        set_pool(a.pool)
    i, n = (int(x) for x in a.shard.split("/"))
    if a.objects:
        print(json.dumps({"pool": list(POOL), "chance": 1.0 / len(POOL),
                          "query_views": _query_views(), "k": [4, 8]}, indent=1))
    if a.plan:
        print(json.dumps({k: plan(k) for k in (4, 8)}, indent=1))
    if a.pairs:
        run(a.k, (i, n), arm=(a.arm or None))
    if a.analyse:
        print(json.dumps(analyse(a.k), indent=1))


if __name__ == "__main__":
    main()
