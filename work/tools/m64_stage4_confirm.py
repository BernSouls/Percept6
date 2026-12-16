"""M64 / STAGE 4.3 -- CONFIRM ONCE with the FROZEN Stage 4 config (single settled arm).

ONE SETTLED ARM.  `Phase 2R ON + MATERIAL_CLIQUE_KNN_K=6 + MATCH_SEGREGATED_CHANNELS=True`
over the JOINED graph, with the switches of the written freeze (`Topology/
m64_stage4_frozen.json`, `work/tools/m64_stage4_seg_arm.py`).  CONFIRM REFUSES to run
without the written freeze: the freeze must precede the one look.  The legacy OFF-flag
(`shipped_k6`) and monolithic `phase2r_k6` baselines are NOT re-run: the Stage 4.1 DEV
numbers (0.8819 / 0.8681 / 0.8958) and the existing CONFIRM artifacts
(`Topology/m63_stagee_analysis.json` 0.8736 overall, N 0.9409 / M 0.8867 / F 0.7931;
`Topology/m62_m5_stageb_analysis.json`; `Topology/m64_a7_free.json`) are the comparison.

PLAN.  The 16 CONFIRM objects (the first two sorted per class of the confirm split in
`Topology/m61_split.json`: apple/10, apple/5, car/10, car/6, cow/5, cow/7, cup/10, cup/6,
dog/5, dog/6, horse/10, horse/7, pear/10, pear/7, tomato/5, tomato/6).  Per object:
4 candidates = truth + the first 3 non-self shortlist entries (the same protocol as the DEV
gate).  Query view = 066-063 (never a stored view).

Per (query, cand) pair the SIX stored views are scored: the three single-view gate bin
labels 090-045 (N), 090-090 (M), 045-000 (F) and the four canonical multi-view labels
000-000, 045-000, 066-117, 066-243 (045-000 is shared) -> 64 pairs x 6 views = 384
view-scores.

ANALYSIS READS (from the one artifact):
  * single-view 3-bin (N/M/F) AUC + top-1 + overall (the gate-comparable read);
  * single_view: all six views; best_of_4 (canonical); 000000_alone; 066117_alone;
    best_of_k (every subset of the canonical four); chosen_view_counts;
    truth_impostor_per_view; per_channel_view + per_channel_best_of_4 (Finding 4).

RESUMABLE: atomic rows in `Topology/m64_stage4_confirm.json`; `--resume`; `--workers 2`
(spawn pool, one configure per worker, per-worker cell/pack memo); `--batch-size N`;
`--analyse`.

Usage:
  python work/tools/m64_stage4_confirm.py --workers 2 --batch-size 4
  python work/tools/m64_stage4_confirm.py --workers 2 --batch-size 4 --resume
  python work/tools/m64_stage4_confirm.py --analyse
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

SCHEMA = "m64-stage4-confirm-v2"
OUT = ROOT / "Topology" / "m64_stage4_confirm.json"
SUMMARY = ROOT / "Topology" / "m64_stage4_confirm_summary.json"
FROZEN_PATH = SA.FROZEN_PATH

QUERY_VIEW = "066-063"
SHORTLIST_N = 8
N_IMPOSTORS = 3

BIN_STORED = {"N": "090-045", "M": "090-090", "F": "045-000"}
CANONICAL = ("000-000", "045-000", "066-117", "066-243")
VIEWS = ("090-045", "090-090", "045-000", "000-000", "066-117", "066-243")
BINS = ("N", "M", "F")


def confirm_objects() -> List[str]:
    """The 16 CONFIRM objects: first two sorted per class of the confirm split."""
    import m58_labels as LB
    split = json.loads((ROOT / "Topology" / "m61_split.json").read_text(encoding="utf-8"))
    smap = split["split"]
    conf = sorted(k for k, v in smap.items() if v == "confirm")
    bycls: Dict[str, List[str]] = defaultdict(list)
    for q in conf:
        bycls[LB.object_of(q).split("/")[0]].append(q)
    objs: List[str] = []
    for c in sorted(bycls):
        objs.extend(bycls[c][:2])
    return objs


def plan() -> List[Dict[str, Any]]:
    """64 (query, cand) pairs (truth + 3 impostors), independent of view."""
    import m58_labels as LB
    out = []
    for q in confirm_objects():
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


def frozen() -> Dict[str, Any]:
    """The FROZEN config; CONFIRM refuses to run without the written freeze file."""
    return SA.require_frozen_file()


def score_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Score one (query, cand) pair at all six stored views (single settled arm)."""
    if not SA.configured():
        SA.configure(SA.require_frozen_file())
    import matching.channel_graphs as CG

    rec: Dict[str, Any] = dict(row)
    nulls = CG.channel_nulls()
    raws = CG.channel_raw_nulls()
    t0 = time.perf_counter()
    qp = SA.pack(SA.image_path(row["query"], row["query_view"]))
    t_q = time.perf_counter() - t0
    views: List[Dict[str, Any]] = []
    for sv in VIEWS:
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
            and len(r["views"]) == len(VIEWS)
            and all("seg" in v for v in r["views"]))


# ---------------------------------------------------------------------------------------------
# metrics / analysis
# ---------------------------------------------------------------------------------------------
def analyse(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from matching import channel_graphs as CG

    ok = [r for r in rows if _complete(r)]
    out: Dict[str, Any] = {"n_rows": len(rows), "n_complete": len(ok),
                           "frozen": (frozen() if FROZEN_PATH.is_file() else None),
                           "arm": "seg_default"}
    if not ok:
        return out
    # single-view 3-bin (gate-comparable): the N/M/F stored views + overall mean of bins
    bins = {b: SA.group_summary(ok, SA.view_get(BIN_STORED[b])) for b in BINS}
    bin_aucs = [bins[b]["auc"] for b in BINS if bins[b]["auc"] is not None]
    bin_t1 = [bins[b]["top1"] for b in BINS if bins[b]["top1"] is not None]
    out["single_view_bins"] = {
        "bins": bins,
        "overall": {"auc": (sum(bin_aucs) / len(bin_aucs)) if bin_aucs else None,
                    "top1": (sum(bin_t1) / len(bin_t1)) if bin_t1 else None,
                    "n_bins": len(bin_aucs)},
    }
    out["single_view"] = {v: SA.group_summary(ok, SA.view_get(v)) for v in VIEWS}
    subsets: List[Tuple[str, ...]] = []
    n = len(CANONICAL)
    for mask in range(1, 1 << n):
        subsets.append(tuple(CANONICAL[i] for i in range(n) if mask & (1 << i)))
    out["best_of_k"] = {"+".join(s): SA.group_summary(ok, SA.bestof_get(s))
                        for s in subsets}
    out["best_of_4"] = SA.group_summary(ok, SA.bestof_get(CANONICAL))
    out["000000_alone"] = SA.group_summary(ok, SA.view_get("000-000"))
    out["066117_alone"] = SA.group_summary(ok, SA.view_get("066-117"))
    out["headline"] = {"best_of_4": out["best_of_4"],
                       "000000_alone": out["000000_alone"],
                       "066117_alone": out["066117_alone"]}
    out["chosen_view_counts"] = SA.chosen_counts(ok, CANONICAL)
    out["truth_impostor_per_view"] = SA.truth_impostor_per_view(ok, VIEWS)
    out["per_channel_view"] = SA.per_channel_view(ok, VIEWS, CG.CHANNELS)
    out["per_channel_best_of_4"] = SA.per_channel_bestof(ok, CANONICAL, CG.CHANNELS)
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

    fr = frozen()                           # requires the written freeze; raises otherwise
    data = _read()
    if data.get("rows") and data.get("plan_digest") not in (None, digest):
        raise SystemExit("stored rows belong to a different CONFIRM plan; refusing to merge")
    data["plan_digest"] = digest
    data["schema"] = SCHEMA
    data["frozen"] = fr
    rows = list(data.get("rows", []))
    done = {_key(r) for r in rows if _complete(r)}
    todo = [r for r in rows_plan if _key(r) not in done]
    print("CONFIRM plan=%d pairs x %d views; todo=%d batch=%d workers=%d frozen=%s"
          % (len(rows_plan), len(VIEWS), len(todo), a.batch_size, a.workers,
             json.dumps(fr, sort_keys=True)), flush=True)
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
    print("CONFIRM batch done in %.1fs; rows=%d / %d complete=%d"
          % (time.perf_counter() - t_all, len(rows), len(rows_plan),
             sum(1 for r in rows if _complete(r))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
