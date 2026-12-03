"""M57 READ -- the full k=1 evaluation (80 queries x the shipped bag door's S=8 shortlist).

WHY THIS IS THE READ AND NOT A SAMPLE.  The mission's goal is a top-1 number on the ETH-80 k=1
evaluation, so the arm has to be scored on the same 80 queries and the same S=8 shortlists the
M54 CLOSE-D read used.  The baseline it is paired against is that read's own per-query record
(`Topology/m54_read_k1_scores.jsonl`, arm `REPAIRED`), which is the configuration named
`m57_historical` here.

RESUMABLE AND CACHED.  Each (arm, query, candidate) row is written through `m57_bench.score_pair`,
which stores it under a digest of the arm AND the front-end source tree: a killed run resumes,
and a code change invalidates rather than inherits.

Run:  .venv/bin/python work/topology/m57_read.py --arm m57_repaired --workers 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

SHORTLIST_JSON = ROOT / "Topology" / "m54_k1_door_shortlists.json"
BASELINE_JSONL = ROOT / "Topology" / "m54_read_k1_scores.jsonl"
OUT_DIR = ROOT / "Topology"


def _rows() -> List[Dict[str, Any]]:
    with SHORTLIST_JSON.open() as fh:
        return json.load(fh)["rows"]


def _job(payload: Tuple[str, str, List[str]]) -> Dict[str, Any]:
    """One query.  ONE PROCESS PER QUERY, so nothing accumulates across queries.

    Measured: two long-lived workers scoring queries back to back grow without bound (each query
    adds ~6.4 MB per candidate to `scipy`'s and numpy's arenas, and the cell memo is keyed on
    `id(graph)`), and at query 12 of 80 this job was OOM-killed with the whole pool.  A fresh
    interpreter per query makes the peak ONE query's footprint and costs one graph build, which
    the disk caches serve.
    """
    arm, q, cands = payload
    import m57_bench as B
    import gc
    t0 = time.time()
    scores: Dict[str, float] = {}
    detail: Dict[str, Any] = {}
    for c in cands:
        d = B.score_pair(arm, B.query_path(q), B.stored_view_path(c),
                         details=True, use_cache=True)
        scores[c] = float(d["score"])
        detail[c] = {"n_mapped": d["n_mapped"], "nA": d["nA"], "nB": d["nB"]}
    from matching import placement_frontend as FE
    FE.clear_cells()
    gc.collect()
    return {"arm": arm, "query": q, "scores": scores, "detail": detail,
            "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="m57_repaired")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out = OUT_DIR / f"m57_read_{a.arm}.jsonl"
    done: Dict[str, Any] = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[str(r["query"])] = r
    rows = _rows()
    if a.limit:
        rows = rows[:a.limit]
    todo = []
    for r in rows:
        q = str(r["query"])
        cands = list(r["shortlist"])
        if q not in cands and bool(r.get("in_s8")):
            # the M54 CLOSE-D read scored the truth object as an EXTRA cell for queries whose
            # truth is not in the door's eight (its jsonl carries eight OR nine keys per query).
            # Matching that exactly is what makes the two reads comparable cell for cell.
            cands = cands + [q]
        if q in done and set(done[q]["scores"]) >= set(cands):
            continue
        todo.append((a.arm, q, cands))
    print(f"M57 read arm={a.arm}: {len(done)} cached, {len(todo)} queries to score "
          f"(workers={a.workers})", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return
    t0 = time.time()
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx,
                             max_tasks_per_child=1) as ex:
        futs = {ex.submit(_job, j): j for j in todo}
        n = 0
        for f in as_completed(futs):
            got = f.result()
            n += 1
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(got) + "\n")
            ranked = sorted(got["scores"], key=lambda k: (-got["scores"][k], k))
            hit = ranked[0] == got["query"]
            print(f"[{n}/{len(todo)}] {got['query']:9s} truth_rank={ranked.index(got['query'])+1} "
                  f"{'HIT ' if hit else 'MISS'} ({got['elapsed_s']}s, "
                  f"total {(time.time()-t0)/60:.1f} min)", flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
