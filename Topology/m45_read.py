"""M45 / steps 3-5 -- the read: 40 objects, k=4 stored views, shortlist K=12, three arms.

WHAT CHANGED FROM M44, AND WHY IT IS ALLOWED.

  * M44 scored ONE ARM PER TASK and called `set_arm()`, which flips the dense flags and empties the
    cell cache.  Arms A, B and C each rebuilt the same two graphs and each paid its own alignment,
    and an arm-first plan left the arms unbalanced at a cut (the M44 run stopped with A 15, B 1, C 1).
  * M45 step 1 read the code and found that the dense layer cannot reach the sparse alignment:
    `placement_frontend.pair_score` scores `places_only` on both sides (`:332-333`),
    `placement_join.places_only` returns `subgraph.pre_join` (`:481-483`), the aligner's domain is
    `sorted(a.nodes)`/`sorted(b.nodes)`, and `dense_wiring` is first read AFTER the aligner returns
    (`joint_mcs.py:644` call, `:779-800` read).  So A and B ask the identical question and share
    ONE alignment (`MATCH_ALIGN_MEMO`).
  * Arm C is NOT shared: `PLACEMENT_GRADED_POPULATIONS` is part of the node signature, so C's
    alignment is a different question and gets its own.

A TASK IS THEREFORE A CELL -- one (query, stored object, stored view) -- and a cell returns all
three arms, from two configs (AB: dense + linear populations; C: dense + graded populations) and
two alignments.  A cut can no longer leave one arm ahead of another.

    python3 Topology/m45_read.py --recall                      # the shortlist, no scoring
    python3 Topology/m45_read.py --run --jobs 2 --budget 7200   # the read
    python3 Topology/m45_read.py --analyse                      # the table

Rows are appended and flushed as each cell finishes, so the run resumes; a cell is written only
when its three arms are known.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

CELLS = os.path.join(ROOT, ".cache", "m45_read", "cells.jsonl")
#: [M46] the arms of THIS read: A = sparse, B = the dense layer as it ships (wired credit blended
#: into the score), D = the fix (dense evidence in the seed matrix, no dense mass in the score).
ARMS = ("A", "B", "D")

#: how many built cells a worker keeps.  A query reuses its own graph 48 times and a stored view
#: recurs in several shortlists, so this is what makes the build amortise (measured: 2-3 s per
#: cell from the on-disk graph cache, 0 s from here).
CELL_CACHE_MAX = 24


def _set_config(name: str) -> None:
    """The flags of one arm.  "B" is the shipped dense arm, "D" the dense-in-match fix."""
    import parameters as P
    from matching import placement_frontend as FE
    R44().set_arm("C" if name == "C" else "B")
    if name == "D":
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        P.PLACEMENT_DENSE_IN_MATCH = True
    else:
        P.PLACEMENT_DENSE_IN_MATCH = False
    FE.apply_recipe()


def R44():
    from Topology import m44_read
    return m44_read


# --------------------------------------------------------------------------- the worker state
class _Worker:
    """The flags the last config left, and the cells this process has already built."""

    def __init__(self) -> None:
        self.cfg: Optional[str] = None
        self.cells: "OrderedDict[Tuple[str, str], Any]" = OrderedDict()

    def cell(self, cfg: str, path: str) -> Any:
        from matching import placement_frontend as FE
        key = (cfg, path)
        got = self.cells.get(key)
        if got is not None:
            self.cells.move_to_end(key)
            return got
        if self.cfg != cfg:
            _set_config(cfg)
            self.cfg = cfg
        out = FE.cell(path, "corepair")
        self.cells[key] = out
        while len(self.cells) > CELL_CACHE_MAX:
            self.cells.popitem(last=False)
        return out

    def score(self, cfg: str, qa: str, rb: str, *,
              wiring: bool) -> Tuple[float, float, Dict[str, Any], int]:
        """(score, seconds, dense record): the shipped arithmetic, one config, one alignment."""
        from matching import placement_join as PJ
        from matching.joint_mcs import joint_mcs
        q_img, q, _sq = self.cell(cfg, qa)
        r_img, r, _sr = self.cell(cfg, rb)
        joint = None
        if wiring:
            qj = getattr(PJ.places_only(q.subgraph), "pre_join", None) or q.subgraph
            rj = getattr(PJ.places_only(r.subgraph), "pre_join", None) or r.subgraph
            if PJ.dense_relations(qj) and PJ.dense_relations(rj):
                joint = (qj, rj)
        t0 = time.time()
        c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                      placement_images=(q_img, r_img), dense_wiring=joint)
        return float(c.score_shipped), time.time() - t0, (c.dense_record or {}), len(c.mapping)


_W_STATE: Optional[_Worker] = None


def _W() -> _Worker:
    global _W_STATE
    if _W_STATE is None:
        _W_STATE = _Worker()
    return _W_STATE


def _init() -> None:
    global _W_STATE
    _W_STATE = _Worker()


# --------------------------------------------------------------------------- one cell
def score_cell(qkey: str, skey: str, sview: str,
               arms: Sequence[str] = ARMS) -> List[Dict[str, Any]]:
    """One cell, the arms asked for -- A and B from ONE build and ONE alignment."""
    w = _W()
    R = R44()
    t0 = time.time()
    qa = R._eval()._paths(qkey, R.query_view())
    rb = R._eval()._paths(skey, sview)
    got: List[Tuple[str, float, float, Dict[str, Any], int]] = []
    if "A" in arms:
        a, ta, _ra, na_ = w.score("B", qa, rb, wiring=False)   # arm A: dense cells, no wiring
        got.append(("A", a, ta, {}, na_))
    if "B" in arms:
        b, tb, rB, nb_ = w.score("B", qa, rb, wiring=True)      # arm B: same cells AND alignment
        got.append(("B", b, tb, rB, nb_))
    if "D" in arms:
        d, td, rD, nd_ = w.score("D", qa, rb, wiring=True)
        got.append(("D", d, td, rD, nd_))
    if "C" in arms:
        c, tc, rC, nc_ = w.score("C", qa, rb, wiring=True)      # arm C: own graph and alignment
        got.append(("C", c, tc, rC, nc_))
    out = []
    for arm, s, t, rec, n_map in got:
        out.append({"arm": arm, "q": qkey, "s": skey, "sv": sview, "score": s,
                    "match_s": round(t, 2), "mapped": int(n_map),
                    "coverage": float(rec.get("coverage", {}).get("mean", 0.0)),
                    "paired": int(rec.get("match", {}).get("n_matched", 0)),
                    "mass": int(rec.get("mass", 0)), "mass_all": int(rec.get("mass_all", 0))})
    for row in out:
        row["cell_s"] = round(time.time() - t0, 2)
    return out


def _task(t: Tuple[str, str, str, Tuple[str, ...]]) -> List[Dict[str, Any]]:
    return score_cell(*t)


# --------------------------------------------------------------------------- the plan
#: [M45 / step 2] THE QUERY SET, WRITTEN DOWN BEFORE THE RUN.  Eight classes in the pool, five objects
#: each.  Stage 1 asks for TWO per class, so that every class is represented when the arms are
#: compared; apple and car already have two (10 and 2, from the first read), and the other six take
#: the LOWEST TWO IDS (`cow/1, cow/4`, `cup/3, cup/4`, `dog/5, dog/6`, `horse/1, horse/5`,
#: `pear/2, pear/3`, `tomato/1, tomato/2`).  Stage 2 is everything else, arms A and B only.
STAGE1 = ("apple/10", "apple/2", "car/10", "car/2",
          #: first pass -- every remaining class touched once
          "cow/1", "cup/3", "dog/5", "horse/1", "pear/2", "tomato/1",
          #: second pass -- the second query of each of those classes
          "cow/4", "cup/4", "dog/6", "horse/5", "pear/3", "tomato/2")
STAGE2_ARMS = ("A", "B")


def stage1(pool: Sequence[str]) -> List[str]:
    """The stage-1 queries, in the order they must run: a class is touched before any gets two."""
    have = [q for q in STAGE1 if q in pool]
    return have


def stage2(pool: Sequence[str]) -> List[str]:
    """Every pool object the stage-1 set does not cover, class-interleaved."""
    left = [q for q in pool if q not in STAGE1]
    by_class: Dict[str, List[str]] = {}
    for q in left:
        by_class.setdefault(q.split("/")[0], []).append(q)
    out: List[str] = []
    depth = max((len(v) for v in by_class.values()), default=0)
    for i in range(depth):
        for c in sorted(by_class):
            if i < len(by_class[c]):
                out.append(by_class[c][i])
    return out


def _cells_for(queries: Sequence[str], pool: Sequence[str], k: int, topk: int):
    R = R44()
    for q in queries:
        for s in R.shortlist(pool, q, k, topk):
            for view in R.stored_views(k):
                yield (q, s, view)
        for view in R.stored_views(k):
            yield (q, q, view)
def plan(pool: Sequence[str], k: int, topk: int) -> Iterable[Tuple[str, str, str]]:
    """(query, stored object, stored view), QUERY-FIRST: a query is all-or-nothing, all arms."""
    R = R44()
    for q in pool:
        for s in R.shortlist(pool, q, k, topk):
            for view in R.stored_views(k):
                yield (q, s, view)
        #: THE TRUTH IS A CELL TOO.  `shortlist` excludes the query (it is a candidate set), so a
        #: read that scored only the shortlist would never score the true object, and every arm
        #: would rank it last by construction.  Four cells per query -- the query against its own
        #: object's stored views, none of which is the view it is seen in -- put it in the ranking
        #: where it belongs.
        for view in R.stored_views(k):
            yield (q, q, view)


def _done(cells_file: str) -> Dict[Tuple[str, str, str], set]:
    """cell -> the arms it already has.  A stage-2 cell that has A and B is done even without C."""
    out: Dict[Tuple[str, str, str], set] = {}
    if not os.path.exists(cells_file):
        return out
    with open(cells_file) as fh:
        for line in fh:
            try:
                d = json.loads(line)
                out.setdefault((d["q"], d["s"], d["sv"]), set()).add(str(d["arm"]))
            except Exception:
                continue
    return out


def run(pool_n: int = 0, k: int = 4, topk: int = 12, jobs: int = 2, budget_s: float = 0.0,
        cells_file: str = CELLS, stage: int = 0) -> None:
    os.makedirs(os.path.dirname(cells_file), exist_ok=True)
    R = R44()
    pool = R.pool_keys(pool_n)
    done = _done(cells_file)
    if stage == 1:
        qs, arms = stage1(pool), ARMS
    elif stage == 2:
        qs, arms = stage2(pool), STAGE2_ARMS
    else:
        qs, arms = pool, ARMS
    tasks = []
    for cell in _cells_for(qs, pool, k, topk):
        missing = tuple(a for a in arms if a not in done.get(cell, set()))
        if missing:
            tasks.append((cell[0], cell[1], cell[2], missing))
    print("plan: stage %s, %d queries, arms %s, %d cells (%d cells in the file, pool %d, k %d, "
          "topk %d, jobs %d)" % (stage or "-", len(qs), "".join(arms), len(tasks), len(done),
                                 len(pool), k, topk, jobs), flush=True)
    t0 = time.time()
    n = 0
    with open(cells_file, "a") as fh:
        if jobs <= 1:
            it: Iterable[Any] = map(_task, tasks)
        else:
            import concurrent.futures as CF
            ex = CF.ProcessPoolExecutor(max_workers=int(jobs), initializer=_init)
            it = ex.map(_task, tasks, chunksize=1)
        try:
            for rows in it:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
                n += 1
                if n % 5 == 0 or n == 1:
                    print("%d cells, %.1f s/cell, %.0f s"
                          % (n, (time.time() - t0) / n, time.time() - t0), flush=True)
                if budget_s and time.time() - t0 > budget_s:
                    print("budget reached after %d cells" % n, flush=True)
                    break
        finally:
            if jobs > 1:
                ex.shutdown(wait=False, cancel_futures=True)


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


def main() -> None:
    ap = argparse.ArgumentParser(description="M45 steps 3-5: the read")
    ap.add_argument("--recall", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--stage", type=int, default=0,
                    help="1 = two queries per class, all three arms; 2 = the rest, A and B")
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--cells", default=CELLS)
    a = ap.parse_args()
    R = R44()
    if a.recall:
        print(json.dumps(R.recall(R.pool_keys(a.pool), a.k), indent=1))
    if a.run:
        run(a.pool, a.k, a.topk, a.jobs, a.budget, a.cells, a.stage)
    if a.analyse:
        rep = R.analyse(a.cells, a.pool, a.k, a.topk, field="score")
        R.report(rep)
        print(json.dumps({k: v for k, v in rep.items() if k != "paired"}, indent=1, default=str))


if __name__ == "__main__":
    main()
