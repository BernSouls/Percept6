"""M64-A A2: build colour-ring content (+ shape) for the DEV/CONFIRM views the M32
record file does not carry.

`data/placement_records_m32.npz` has `content_*`/`shape_*` for ONLY four views
(000-000, 022-000, 035-045, 045-180).  The DEV (m62_m4_dev) and CONFIRM
(m62_m5_confirm) pair sets query + stored views across 21 views / 77 objects;
663 (obj, view) pairs are needed and 498 of them have NO colour content.  All
498 are graph-cache MISSES (the P0 chromatic wiring fix changed the front-end
source digest, so every cache key differs).

This script builds a FULL M32-style record for each missing (obj, view):
`FE.place_record(path, content='colour_rings')` (graph + places + colour) then
`PS.attach` (the nine graded shape columns the bag's `describe()` reads).  It
writes a self-contained npz `data/placement_records_m64_a2.npz` holding the
663 needed cells (165 reused from M32 + 498 freshly built), so the A2 colour
ranking and the A3 door record read ONE file.

    python work/tools/m64_a2_colour_build.py            # build missing, export
    python work/tools/m64_a2_colour_build.py --status   # what is on disk / cached

Resumable: each built cell is pickled under `.cache/m64_a2/records` before the
npz is written, so an interrupted run restarts only the unfinished cells.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

CACHE = os.path.join(ROOT, ".cache", "m64_a2", "records")
OUT = os.path.join(ROOT, "data", "placement_records_m64_a2.npz")
SRC = os.path.join(ROOT, "data", "placement_records_m32.npz")
PROGRESS = os.path.join(ROOT, "Topology", "results", "placement",
                        "m64_a2_colour_build_progress.json")


def _slug(obj_key: str, view: str) -> str:
    return "%s__%s.pkl" % (obj_key.replace("/", "-"), view)


def _cache_path(obj_key: str, view: str) -> str:
    return os.path.join(CACHE, _slug(obj_key, view))


def needed_pairs() -> List[Tuple[str, str]]:
    """The (obj, view) pairs DEV + CONFIRM + Stage B read, query and stored."""
    rows: List[Dict[str, Any]] = []
    for f in ("Topology/m62_m4_dev.json", "Topology/m62_m5_confirm.json",
              "Topology/m62_m5_stageb_a.json"):
        rows.extend(json.load(open(os.path.join(ROOT, f)))["rows"])
    need = set()
    for r in rows:
        need.add((r["query"], r["query_view"]))
        need.add((r["cand"], r.get("stored_label", r.get("stored_view", ""))))
    return sorted(need)


def _have_src(obj_key: str, view: str) -> bool:
    """Does the M32 file carry a cell for this (obj, view) WITH content?"""
    if not os.path.exists(SRC):
        return False
    from matching import placement_records as PR
    try:
        rec = PR.load_cell(SRC, obj_key, view)
    except Exception:
        return False
    return any(p.get("content") is not None for p in rec.get("places", []))


def _build_one(obj_key: str, view: str, path: str) -> Dict[str, Any]:
    """Build one full M32-style record (places + shape + colour)."""
    import matching.placement_frontend as FE
    from matching import placement_shape as PS
    FE.apply_recipe()
    FE.clear_cells()
    rec = FE.place_record(path, tag="m64a2", content="colour_rings")
    rec["obj"] = obj_key
    rec["view"] = view
    PS.attach(rec, FE.load_image(path))
    FE.clear_cells()
    return rec


def _job(arg: Tuple[str, str, str]) -> Tuple[str, str, float]:
    obj_key, view, path = arg
    out = _cache_path(obj_key, view)
    if os.path.exists(out):
        return obj_key, view, 0.0
    rec = _build_one(obj_key, view, path)
    os.makedirs(CACHE, exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh, protocol=4)
    os.replace(tmp, out)
    return obj_key, view, float(rec.get("sec", 0.0))


def status() -> Dict[str, Any]:
    pairs = needed_pairs()
    have_src = sum(1 for k, v in pairs if _have_src(k, v))
    have_cache = sum(1 for k, v in pairs if os.path.exists(_cache_path(k, v)))
    return {"needed": len(pairs), "in_m32_with_content": have_src,
            "built_in_cache": have_cache,
            "remaining": len(pairs) - have_src - have_cache}


def build(workers: int = 0) -> Dict[str, Any]:
    import multiprocessing as mp
    from matching.placement_records import placed_workers
    from Topology import m26_records as REC
    from Topology import placement_m23_eth80 as PM

    workers = int(workers) or placed_workers()
    pairs = needed_pairs()
    jobs: List[Tuple[str, str, str]] = []
    for obj_key, view in pairs:
        if _have_src(obj_key, view) or os.path.exists(_cache_path(obj_key, view)):
            continue
        obj = next(o for o in PM.all_objects() if o["key"] == obj_key)
        jobs.append((obj_key, view, REC.path_of(obj, view)))
    t0 = time.time()
    print("A2 colour build: %d cells to build, %d reusable"
          % (len(jobs), len(pairs) - len(jobs)), flush=True)
    done = 0
    spent = 0.0
    if jobs:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers, maxtasksperchild=2) as pool:
            for key, view, sec in pool.imap_unordered(_job, jobs, chunksize=1):
                done += 1
                spent += sec
                if done % 10 == 0:
                    print("  %d/%d  %.0fs wall  (%.0fs record)"
                          % (done, len(jobs), time.time() - t0, spent), flush=True)
                    _progress({"done": done, "total": len(jobs),
                               "seconds": round(time.time() - t0, 1)})
    _progress({"done": len(jobs), "total": len(jobs), "finished_build": True,
               "seconds": round(time.time() - t0, 1)})
    # export: reuse M32 cells where they carry content, else the fresh pickle.
    # PR.export requires a COMPLETE grid (every key x every view): it reshapes
    # the per-cell drop/pay/nodes rows to (len(keys), ...).  Pad missing (key,
    # view) combinations with an empty placeholder so the reshape holds.
    from matching import placement_records as PR
    cells_by_kv: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for obj_key, view in pairs:
        if _have_src(obj_key, view):
            cells_by_kv[(obj_key, view)] = PR.load_cell(SRC, obj_key, view)
        else:
            with open(_cache_path(obj_key, view), "rb") as fh:
                cells_by_kv[(obj_key, view)] = pickle.load(fh)
    keys = sorted({k for k, _ in pairs})
    views = sorted({v for _, v in pairs})
    empty = {"places": [], "dropped": {k: 0 for k in PR.DROP_REASONS},
             "n_payload": 0, "n_all_nodes": 0}
    cells: List[Tuple[str, str, Dict[str, Any]]] = [
        (k, v, cells_by_kv.get((k, v), dict(empty))) for k in keys for v in views]
    arrays = PR.export(cells, keys, views)
    PR.save(OUT, arrays)
    info = PR.peek(OUT)
    info.pop("shapes", None)
    info["cells"] = len(cells)
    info["built"] = done
    info["seconds"] = round(time.time() - t0, 1)
    info["source"] = os.path.basename(SRC)
    info["size_mb"] = round(os.path.getsize(OUT) / 1e6, 2)
    _progress({"done": len(jobs), "total": len(jobs), "finished_export": True, **info})
    print(json.dumps({k: v for k, v in info.items() if k != "environment"}, indent=1))
    return info


def _progress(d: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(PROGRESS), exist_ok=True)
    with open(PROGRESS, "w") as fh:
        json.dump(d, fh, indent=1, sort_keys=True, default=float)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.status:
        print(json.dumps(status(), indent=1))
        return 0
    if a.build:
        build(a.workers)
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
