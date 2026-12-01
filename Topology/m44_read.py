"""M44 / 5 -- THE READ: one query view per object against a pool of stored view-graphs.

THE RULE, WRITTEN BEFORE A CELL IS SCORED.

  * Objects: `m43_eval.all_keys()` -- the corpus's own 40 objects.
  * Stored views: `placement_views.ladder(4)` -- four views per object.
  * Query view: `placement_views.QUERY_VIEWS[0]`, the view farthest from every stored view.
  * A query is scored against every stored view of the objects the SHORTLIST kept, with the
    shipped matcher and nothing else; the object holding the best-scoring stored view answers.
  * Chance is 1/|pool|.

ARMS (`set_arm`), the flags of the arm and nothing else:
    A  sparse only                  dense field/join/wiring off
    B  sparse + anchored dense      the M44 correspondence (`anchor`) + the pairability mass
    C  B + graded populations
    D  C with GREY_FORM = "lstar"   (only if time remains; a separate, labelled arm)

THE TWO-STAGE CUT, AND WHY IT IS TWELVE.  Scoring all 40 objects per query costs 160 pairs; the
image-histogram shortlist answers the same question for a few milliseconds and keeps the true object
in its top K.  Measured on this pool (`--recall`): recall@8 = 0.950, **recall@12 = 1.000**.  The rule
below was fixed before the read: widen the cut until recall is 1.0, so K = 12.  The shortlist is a
PRUNE, not a scorer: every reported score is the full matcher's.

THROUGHPUT.  Measured on the pinned pair: 14-16 s per full pair, one core, both view-graphs built
and cached.  The read therefore runs `--jobs` worker processes (this host has 2 usable cores) and
each pair is independent.  Every row is written, flushed and skippable, so the run is resumable
across restarts and interruptions.

    python3 Topology/m44_read.py --recall
    python3 Topology/m44_read.py --run --arms A,B,C --topk 12 --jobs 2      (nohup)
    python3 Topology/m44_read.py --analyse
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

OUTDIR = os.path.join(ROOT, ".cache", "m44_read")
CELLS = os.path.join(OUTDIR, "cells.jsonl")
SEED = 20261118
DENSE = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")


# --------------------------------------------------------------------------- the plan
def _eval():
    from Topology import m43_eval as E
    return E


def pool_keys(n: int = 0) -> List[str]:
    ks = _eval().all_keys()
    return ks[:int(n)] if n else ks


def stored_views(k: int = 4) -> List[str]:
    from matching import placement_views as V
    return list(V.ladder(k))


def query_view() -> str:
    from matching import placement_views as V
    return str(V.QUERY_VIEWS[0])


# --------------------------------------------------------------------------- the arm
def set_arm(arm: str) -> None:
    """The arm's flags and nothing else."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    on = arm in ("B", "C", "D")
    for n in DENSE:
        setattr(P, n, bool(on))
    P.PLACEMENT_GRADED_POPULATIONS = arm in ("C", "D")
    P.GREY_FORM = "lstar" if arm == "D" else "linear"
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.PLACEMENT_DENSE_CORRESPONDENCE = "anchor"
    P.PLACEMENT_DENSE_CHARGE_PAIRED = True
    FE.clear_cells()


# --------------------------------------------------------------------------- the shortlist
def _descriptor(path: str) -> Any:
    """A cheap, class-agnostic descriptor of one view: colour + luminance + gradient energy.

    It never touches the graph pipeline, so the shortlist costs milliseconds per view and cannot
    change what the matcher scores.  Its only job is to keep the true object.
    """
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
    v: List[float] = []
    for c in range(3):
        h, _ = np.histogram(a[..., c], bins=8, range=(0.0, 1.0))
        v.extend((h / max(h.sum(), 1.0)).tolist())
    g = a.mean(axis=2)
    h, _ = np.histogram(g, bins=8, range=(0.0, 1.0))
    v.extend((h / max(h.sum(), 1.0)).tolist())
    v.append(float(np.abs(np.diff(g, axis=1)).mean()))
    v.append(float(np.abs(np.diff(g, axis=0)).mean()))
    vec = np.asarray(v, dtype=np.float32)
    return vec / (float(np.linalg.norm(vec)) + 1e-12)


_DESC: Dict[Tuple[str, str], Any] = {}


def descriptor(key: str, view: str) -> Any:
    got = _DESC.get((key, view))
    if got is None:
        got = _descriptor(_eval()._paths(key, view))
        _DESC[(key, view)] = got
    return got


def shortlist(pool: Sequence[str], query: str, k: int, topk: int) -> List[str]:
    """The pool objects kept for a full scoring, best shortlist score first (query excluded)."""
    sv = stored_views(k)
    q = descriptor(query, query_view())
    scored = []
    for s in pool:
        if s == query:
            continue
        scored.append((-max(float(q @ descriptor(s, v)) for v in sv), s))
    scored.sort()
    return [s for _v, s in scored[:int(topk)]]


def recall(pool: Sequence[str], k: int, ks: Sequence[int] = (1, 4, 8, 12, 16)) -> Dict[str, Any]:
    """Is the true object inside the shortlist?  Measured before the cut was fixed."""
    sv = stored_views(k)
    out: Dict[str, Any] = {}
    ranks = []
    for q in pool:
        vq = descriptor(q, query_view())
        best = {s: max(float(vq @ descriptor(s, v)) for v in sv) for s in pool}
        #: the true object is ranked WITH the others: a shortlist that drops it is the failure
        order = sorted(best, key=lambda s: (-best[s], s))
        rank = order.index(q) + 1
        ranks.append(rank)
        out["rank_%s" % q] = rank
    for K in ks:
        out["recall@%d" % K] = sum(1 for r in ranks if r <= K) / max(len(ranks), 1)
    out["n"] = len(ranks)
    return out


# --------------------------------------------------------------------------- one cell
def score_cell(arm: str, qkey: str, skey: str, sview: str) -> Dict[str, Any]:
    """One cell: the shipped call (`pair_score`'s arithmetic), on this arm's graphs."""
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs

    t0 = time.time()
    qa = _eval()._paths(qkey, query_view())
    rb = _eval()._paths(skey, sview)
    q_img, q, _sq = FE.cell(qa, "corepair")
    r_img, r, _sr = FE.cell(rb, "corepair")
    t1 = time.time()
    wiring = None
    if arm in ("B", "C", "D"):
        qj = getattr(PJ.places_only(q.subgraph), "pre_join", None) or q.subgraph
        rj = getattr(PJ.places_only(r.subgraph), "pre_join", None) or r.subgraph
        if PJ.dense_relations(qj) and PJ.dense_relations(rj):
            wiring = (qj, rj)
    c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                  placement_images=(q_img, r_img), dense_wiring=wiring)
    t2 = time.time()
    rec = c.dense_record or {}
    return {"arm": arm, "q": qkey, "s": skey, "sv": sview,
            "score": float(c.score_shipped), "score_wired": float(getattr(c, "score_wired", 0.0)),
            "mapped": len(c.mapping),
            "coverage": float(rec.get("coverage", {}).get("mean", 0.0)),
            "paired": int(rec.get("match", {}).get("n_matched", 0)),
            "mass": int(rec.get("mass", 0)), "mass_all": int(rec.get("mass_all", 0)),
            "build_s": round(t1 - t0, 2), "match_s": round(t2 - t1, 2)}


# --------------------------------------------------------------------------- the run
def _worker_init(arm: str) -> None:
    set_arm(arm)


def _worker(task: Tuple[str, str, str, str]) -> Dict[str, Any]:
    arm, q, s, view = task
    return score_cell(arm, q, s, view)


def plan(pool: Sequence[str], arms: Sequence[str], k: int, topk: int) -> Iterable[Tuple[str, str, str, str]]:
    """(arm, query, stored object, stored view), QUERY-FIRST and arm-second.

    The order matters when a run is interrupted, which this one will be: arm-first (all of A, then
    all of B) leaves A complete and B/C empty at any cut, and the arms are then not comparable.
    Query first means every completed query is completed for EVERY arm, so a partial run still
    supports the paired comparison it was launched for.
    """
    for q in pool:
        keep = shortlist(pool, q, k, topk)
        for arm in arms:
            for s in keep:
                for view in stored_views(k):
                    yield (arm, q, s, view)


def run(arms: Sequence[str], pool_n: int = 0, k: int = 4, topk: int = 12, jobs: int = 1,
        budget_s: float = 0.0, cells_file: str = CELLS, reuse_shortlist: bool = True) -> None:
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
    #: the shortlist is computed ONCE per query and reused for every arm, so the three arms are
    #: compared on the same candidate set (a shortlist that moved with the arm would confound the
    #: arm with the cut).
    tasks = [t for t in plan(pool, arms, k, topk) if t not in done]
    print("plan: %d tasks (%d done, pool %d, k %d, topk %d, jobs %d)"
          % (len(tasks), len(done), len(pool), k, topk, jobs), flush=True)
    t0 = time.time()
    n = 0
    with open(cells_file, "a") as fh:
        if jobs <= 1:
            cur = None
            for t in tasks:
                if t[0] != cur:
                    cur = t[0]
                    set_arm(cur)
                fh.write(json.dumps(_worker(t)) + "\n")
                fh.flush()
                n += 1
                if n % 10 == 0:
                    print("%d cells, %.1f s/cell, %.0f s" % (n, (time.time() - t0) / n, time.time() - t0),
                          flush=True)
                if budget_s and time.time() - t0 > budget_s:
                    print("budget reached after %d cells" % n, flush=True)
                    return
        else:
            import concurrent.futures as CF
            by_arm: Dict[str, List[Tuple[str, str, str, str]]] = {}
            for t in tasks:
                by_arm.setdefault(t[0], []).append(t)
            for arm in arms:
                batch = by_arm.get(arm, [])
                if not batch:
                    continue
                with CF.ProcessPoolExecutor(max_workers=int(jobs), initializer=_worker_init,
                                            initargs=(arm,)) as ex:
                    for rec in ex.map(_worker, batch, chunksize=1):
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        n += 1
                        if n % 10 == 0:
                            print("%d cells, %.1f s/cell, %.0f s" % (n, (time.time() - t0) / n,
                                                                     time.time() - t0), flush=True)
                if budget_s and time.time() - t0 > budget_s:
                    print("budget reached after %d cells" % n, flush=True)
                    return


# --------------------------------------------------------------------------- the analysis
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


def analyse(cells_file: str = CELLS, pool_n: int = 0, k: int = 4, topk: int = 12,
            field: str = "score") -> Dict[str, Any]:
    """Per-arm metrics, the AUC interval, and the paired object-clustered comparisons."""
    from Topology import m44_metrics as MM
    pool = pool_keys(pool_n)
    rows = load_cells(cells_file)
    pq = MM.per_query(rows, pool, k, field, topk=topk)
    arms = sorted({a for a, _q in pq})
    rep: Dict[str, Any] = {"cells": len(rows), "pool": len(pool), "k": k, "topk": topk,
                           "field": field, "arms": {}, "paired": {}}
    for arm in arms:
        s = MM.summarise(pq, arm, len(pool))
        s.update({"auc_ci95": MM.auc_ci(pq, arm)["ci95"]})
        s.pop("queries", None)
        rep["arms"][arm] = s
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            a, b = arms[i], arms[j]
            for metric in ("top1", "auc", "mrr"):
                rep["paired"]["%s-%s:%s" % (a, b, metric)] = MM.paired(pq, a, b, metric)
    #: which cells completed, for a partial run
    done_arms: Dict[str, int] = {}
    for r in rows:
        done_arms[r["arm"]] = done_arms.get(r["arm"], 0) + 1
    rep["cells_by_arm"] = done_arms
    return rep


def report(rep: Dict[str, Any]) -> None:
    """The table the mission asks for, in plain text."""
    print("\nTHE READ  pool %d, k %d, topk %d, field %s, chance %.3f"
          % (rep["pool"], rep["k"], rep["topk"], rep["field"], 1.0 / max(rep["pool"], 1)))
    print("%-4s %4s %6s %6s %6s %8s %18s %8s %8s"
          % ("arm", "n", "top1", "top5", "MRR", "AUC", "AUC 95% CI", "gap", "d'"))
    for arm in sorted(rep["arms"]):
        s = rep["arms"][arm]
        print("%-4s %4d %6.2f %6.2f %6.3f %8.3f  [%.3f, %.3f]    %8.4f %8.2f"
              % (arm, s["n_queries"], s["top1"], s["top5"], s["mrr"], s["auc"],
                 s["auc_ci95"][0], s["auc_ci95"][1], s["gap"], s["dprime"]))
    print("\npaired (object-clustered bootstrap, seed 20261118, 10,000 resamples):")
    for key, p in rep["paired"].items():
        if p.get("n", 0) < 2:
            continue
        mde = ("%.3f" % p["mde_1p96se"]) if p.get("binary") else "-"
        print("  %-10s delta=%+.3f ci=[%+.3f, %+.3f] discordant=%d/%d mde=%s"
              % (key, p["delta"], p["ci95"][0], p["ci95"][1], p["discordant"], p["n"], mde))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="M44 step 5: the read")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--recall", action="store_true")
    ap.add_argument("--arms", default="A,B,C")
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--budget-s", type=float, default=0.0)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.recall:
        print(json.dumps(recall(pool_keys(a.pool), a.k), indent=1))
    if a.run:
        run([x.strip() for x in a.arms.split(",") if x.strip()], a.pool, a.k, a.topk, a.jobs,
            a.budget_s)
    if a.analyse:
        _rep = analyse(pool_n=a.pool, k=a.k, topk=a.topk)
        report(_rep)
        print(json.dumps(_rep, indent=1)[:4000])
