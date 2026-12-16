"""M64 / STAGE 4.2 -- multi-view DEV (Finding 4): 4 canonical stored views per gallery object.

ONE SETTLED ARM.  `Phase 2R ON + MATERIAL_CLIQUE_KNN_K=6 + MATCH_SEGREGATED_CHANNELS=True`
over the JOINED graph (`work/tools/m64_stage4_seg_arm.py`) -- the Stage 4.1 `seg_default`
configuration.  The legacy OFF-flag (`shipped_k6`) and monolithic `phase2r_k6` baselines are
NOT re-run here: their recorded Stage 4.1 DEV numbers (shipped_k6 0.8819, phase2r_k6 0.8681,
seg_default 0.8958) are the comparison, per the Stage 4 scope directive.

PLAN.  The 16 DEV objects x 4 candidates (truth + 3 shortlist impostors) = 64 (query, cand)
pairs, each scored against the FOUR canonical stored views (000-000, 045-000, 066-117,
066-243) with the query view 066-063 (never a stored view).  Every (query, cand, stored_view)
triple goes through the segregated-channel path; the per-view rows are kept so best-of-k
(every subset), each single view alone, and the per-channel view-quality breakdown (Finding 4)
are all read from the same artifact.  Object-level multi-view is POST-FUSION max over views
(`v*(G) = argmax_v S_pair(Q, G_v)`), never a per-channel max_v.

SPEED.  One arm -> one process configuration (`SA.configure()` once per worker), the cell
memo is NOT cleared per pair (`FE._CELLS_MAX = 16`), and each worker memoises the image pack
(cell + joined graph + four channel subgraphs + bridge) by path, so the query subgraph and
the channel k-NN edges are built once and reused for all views of a pair.

RESUMABLE.  Atomic per-row JSON (`Topology/m64_stage4_multiview_dev42.json`), `--resume`,
`--workers 2` (spawn pool), `--batch-size N`, `--analyse`.

Usage:
  python work/tools/m64_stage4_multiview.py --workers 2 --batch-size 4
  python work/tools/m64_stage4_multiview.py --workers 2 --batch-size 4 --resume
  python work/tools/m64_stage4_multiview.py --analyse
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "work" / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "work" / "tools"))

import m64_stage4_seg_arm as SA  # noqa: E402

SCHEMA = "m64-stage4-multiview-dev42-v2"
OUT = ROOT / "Topology" / "m64_stage4_multiview_dev42.json"
SUMMARY = ROOT / "Topology" / "m64_stage4_multiview_dev42_summary.json"
FROZEN_PATH = SA.FROZEN_PATH

DEV_OBJS = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
            "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")
QUERY_VIEW = "066-063"
SHORTLIST_N = 8
N_IMPOSTORS = 3


def frozen() -> Dict[str, Any]:
    return SA.frozen()


def plan() -> List[Dict[str, Any]]:
    """The 64 (query, cand) pairs of the DEV multi-view plan (truth + 3 impostors per query)."""
    import m58_labels as LB
    out = []
    for q in DEV_OBJS:
        shortlist = list(LB.shortlist(q, SHORTLIST_N))
        impostors = [c for c in shortlist if c != q][:N_IMPOSTORS]
        if len(impostors) < N_IMPOSTORS:
            raise RuntimeError("query %s has fewer than %d impostors" % (q, N_IMPOSTORS))
        for c in [q] + impostors:
            out.append({"query": q, "cand": c, "query_view": QUERY_VIEW,
                        "is_truth": c == q})
    return out


def plan_digest(rows: List[Dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(
        [(r["query"], r["cand"], r["query_view"]) for r in rows],
        sort_keys=True).encode()).hexdigest()


def score_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Score one (query, cand) pair against the 4 canonical stored views (single arm)."""
    if not SA.configured():
        SA.configure()
    import matching.channel_graphs as CG

    rec: Dict[str, Any] = dict(row)
    nulls = CG.channel_nulls()
    raws = CG.channel_raw_nulls()
    t0 = time.perf_counter()
    qp = SA.pack(SA.image_path(row["query"], row["query_view"]))
    t_q = time.perf_counter() - t0
    views: List[Dict[str, Any]] = []
    for sv in STORED_VIEWS:
        t1 = time.perf_counter()
        cp = SA.pack(SA.image_path(row["cand"], sv))
        t_c = time.perf_counter() - t1
        t2 = time.perf_counter()
        vrec = SA.view_record(qp, cp, nulls=nulls, raw_nulls=raws)
        slim = SA.slim_view(vrec, raws)
        views.append({"stored_view": sv, "seg": slim,
                      "t_view": round(time.perf_counter() - t2, 2),
                      "t_graph": round(t_c, 2)})
    rec["views"] = views
    rec["t_q_graph"] = round(t_q, 2)
    return rec


def _worker_task(row: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        rec = score_row(row)
    except Exception as exc:                                  # pragma: no cover - reported
        rec = dict(row)
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pair_s"] = round(time.perf_counter() - t0, 2)
    rec["pid"] = os.getpid()
    #: NO per-pair FE.clear_cells(): the worker keeps its cell/pack memo across pairs.
    return rec


def _read() -> Dict[str, Any]:
    if not OUT.exists():
        return {"schema": SCHEMA, "rows": []}
    return json.loads(OUT.read_text(encoding="utf-8"))


def _atomic_write(obj: Dict[str, Any]) -> None:
    tmp = OUT.with_suffix(OUT.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, OUT)


def _key(r: Dict[str, Any]) -> Tuple[str, str]:
    return (r["query"], r["cand"])


def _complete(r: Dict[str, Any]) -> bool:
    return ("error" not in r and isinstance(r.get("views"), list)
            and len(r["views"]) == len(STORED_VIEWS)
            and all("seg" in v for v in r["views"]))


# ---------------------------------------------------------------------------------------------
# metrics / analysis
# ---------------------------------------------------------------------------------------------
def analyse(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from matching import channel_graphs as CG

    ok = [r for r in rows if _complete(r)]
    out: Dict[str, Any] = {"n_rows": len(rows), "n_complete": len(ok),
                           "frozen": frozen(), "arm": "seg_default"}
    if not ok:
        return out
    out["single_view"] = {v: SA.group_summary(ok, SA.view_get(v)) for v in STORED_VIEWS}
    subsets: List[Tuple[str, ...]] = []
    n = len(STORED_VIEWS)
    for mask in range(1, 1 << n):
        subsets.append(tuple(STORED_VIEWS[i] for i in range(n) if mask & (1 << i)))
    out["best_of_k"] = {"+".join(s): SA.group_summary(ok, SA.bestof_get(s))
                        for s in subsets}
    out["best_of_4"] = SA.group_summary(ok, SA.bestof_get(STORED_VIEWS))
    out["000000_alone"] = SA.group_summary(ok, SA.view_get("000-000"))
    out["066117_alone"] = SA.group_summary(ok, SA.view_get("066-117"))
    out["per_channel_view"] = SA.per_channel_view(ok, STORED_VIEWS, CG.CHANNELS)
    out["per_channel_best_of_4"] = SA.per_channel_bestof(ok, STORED_VIEWS, CG.CHANNELS)
    out["chosen_view_counts"] = SA.chosen_counts(ok, STORED_VIEWS)
    out["truth_impostor_per_view"] = SA.truth_impostor_per_view(ok, STORED_VIEWS)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    rows_plan = plan()
    digest = plan_digest(rows_plan)
    if a.analyse:
        data = _read()
        s = analyse(data["rows"])
        SUMMARY.write_text(json.dumps({"schema": SCHEMA + "-summary", "plan_digest": digest,
                                       "summary": s}, indent=1, sort_keys=True) + "\n",
                           encoding="utf-8")
        print(json.dumps(s, indent=1)[:8000])
        return 0

    data = _read()
    if data.get("rows") and data.get("plan_digest") not in (None, digest):
        raise SystemExit("stored rows belong to a different multi-view plan; refusing to merge")
    data["plan_digest"] = digest
    data["schema"] = SCHEMA
    data["frozen"] = frozen()
    rows = list(data.get("rows", []))
    done = {_key(r) for r in rows if _complete(r)}
    todo = [r for r in rows_plan if _key(r) not in done]
    print("plan=%d pairs x %d views; todo=%d pairs batch=%d workers=%d frozen=%s"
          % (len(rows_plan), len(STORED_VIEWS), len(todo), a.batch_size, a.workers,
             json.dumps(frozen(), sort_keys=True)), flush=True)
    batch = todo[:max(1, a.batch_size)]
    t_all = time.perf_counter()
    if a.workers > 1 and len(batch) > 1:
        import concurrent.futures as _cf
        import multiprocessing as _mp
        ctx = _mp.get_context("spawn")
        with _cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker_task, r) for r in batch]
            for i, fut in enumerate(_cf.as_completed(futs), 1):
                rec = fut.result()
                rows.append(rec)
                data["rows"] = rows
                _atomic_write(data)
                print("  [%d/%d] %s vs %s %.0fs%s"
                      % (i, len(batch), rec["query"], rec["cand"], rec["pair_s"],
                         (" ERROR " + rec["error"]) if "error" in rec else ""), flush=True)
    else:
        for i, r in enumerate(batch, 1):
            rec = _worker_task(r)
            rows.append(rec)
            data["rows"] = rows
            _atomic_write(data)
            print("  [%d/%d] %s vs %s %.0fs%s"
                  % (i, len(batch), rec["query"], rec["cand"], rec["pair_s"],
                     (" ERROR " + rec["error"]) if "error" in rec else ""), flush=True)
    print("batch done in %.1fs; rows=%d / %d complete=%d"
          % (time.perf_counter() - t_all, len(rows), len(rows_plan),
             sum(1 for r in rows if _complete(r))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
