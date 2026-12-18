"""M65 / STAGE 5 -- DEV gate + multi-view DEV on the Stage 5 settled pipeline.

ONE ARM: the Stage 4 settled architecture (`SA.configure()`: Phase 2R ON, MATERIAL_CLIQUE_KNN_K=6,
MATCH_SEGREGATED_CHANNELS=True, DENSE_FIELD on, joined graph) PLUS the Stage 5 switches:

  * `MATCH_S5_SWAP_BUDGET_SHARE = 0.10`   -- the Step 3 aligner fix (swap pass may spend at most
    10% of the pair budget; the assignment refinement converges instead of the budget being
    consumed in sweep 0 of round 1).  The channel nulls are read from the SEPARATE
    `matching/channel_null_profile_s5.json` calibrated under this switch
    (`work/tools/m65_s5_channel_null.py`).
  * `MATCH_S5_CHANNEL_RELIABILITY = True` (alpha 0.5, floor 0.05) -- the Step 1 label-free
    per-pair channel reliability.
  * `MATCH_COHORT_SIGNAL_GATE = 0.10`, `MATCH_COHORT_SHRINK_FLOOR = 0.05` -- the Step 1 cohort
    gate thresholds (the cohort re-score is applied analytically from the stored fused records,
    exactly as Stage 4's gate did; `MATCH_COHORT_CONTRAST` records the flag state).

PLAN.  Identical to the Stage 4 gate:
  DEV: 16 DEV objects x 3 view bins x 4 candidates (truth + 3 shortlist impostors) = 192 pairs,
       query view 066-063, stored labels N=090-045, M=090-090, F=045-000.
  MV:  16 DEV objects x 4 candidates (truth + 3 impostors) = 64 pairs x 4 canonical stored
       views (000-000, 045-000, 066-117, 066-243).

RESUMABLE: atomic per-row JSON (`Topology/m65_s5_dev.json` / `Topology/m65_s5_multiview_dev.json`),
`--resume`, `--workers 2` (spawn pool), `--analyse`.

Usage:
  python work/tools/m65_s5_dev.py dev --workers 2 --batch-size 4
  python work/tools/m65_s5_dev.py dev --workers 2 --resume
  python work/tools/m65_s5_dev.py dev --analyse
  python work/tools/m65_s5_dev.py mv --workers 2 --batch-size 4 --resume
  python work/tools/m65_s5_dev.py mv --analyse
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
for _p in (str(ROOT), str(ROOT / "work" / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m64_stage4_seg_arm as SA  # noqa: E402

DEV_OUT = ROOT / "Topology" / "m65_s5_dev.json"
DEV_SUMMARY = ROOT / "Topology" / "m65_s5_dev_summary.json"
MV_OUT = ROOT / "Topology" / "m65_s5_multiview_dev.json"
MV_SUMMARY = ROOT / "Topology" / "m65_s5_multiview_dev_summary.json"
SCHEMA_DEV = "m65-s5-dev-v1"
SCHEMA_MV = "m65-s5-multiview-dev-v1"

DEV_OBJS = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
            "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
BINS = ("N", "M", "F")
BIN_STORED = {"N": "090-045", "M": "090-090", "F": "045-000"}
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")
QUERY_VIEW = "066-063"
SHORTLIST_N = 8
N_IMPOSTORS = 3

#: THE STAGE 5 SETTLED SWITCH SET (one place; written down before the run)
S5_FLAGS: Dict[str, Any] = {
    "MATCH_S5_SWAP_BUDGET_SHARE": 0.10,
    "MATCH_S5_CHANNEL_RELIABILITY": True,
    "MATCH_S5_CHANNEL_RELIABILITY_ALPHA": 0.5,
    "MATCH_S5_CHANNEL_RELIABILITY_FLOOR": 0.05,
    "MATCH_COHORT_CONTRAST": True,
    "MATCH_COHORT_SIGNAL_GATE": 0.10,
    "MATCH_COHORT_SHRINK_FLOOR": 0.05,
}


def configure_s5() -> Dict[str, Any]:
    """SA.configure() (Stage 4 settled arm) + the Stage 5 switches, once per process."""
    import parameters as P

    if not SA.configured():
        SA.configure()
    for k, v in S5_FLAGS.items():
        setattr(P, k, v)
    return dict(S5_FLAGS)


# ---------------------------------------------------------------------------------------------
# plans
# ---------------------------------------------------------------------------------------------
def dev_plan() -> List[Dict[str, Any]]:
    import m58_labels as LB
    out: List[Dict[str, Any]] = []
    for q in DEV_OBJS:
        shortlist = list(LB.shortlist(q, SHORTLIST_N))
        impostors = [c for c in shortlist if c != q][:N_IMPOSTORS]
        if len(impostors) < N_IMPOSTORS:
            raise RuntimeError("query %s has fewer than %d impostors" % (q, N_IMPOSTORS))
        for b in BINS:
            label = BIN_STORED[b]
            for c in [q] + impostors:
                out.append({"query": q, "cand": c, "bin": b, "query_view": QUERY_VIEW,
                            "stored_label": label, "is_truth": c == q})
    return out


def mv_plan() -> List[Dict[str, Any]]:
    import m58_labels as LB
    out: List[Dict[str, Any]] = []
    for q in DEV_OBJS:
        shortlist = list(LB.shortlist(q, SHORTLIST_N))
        impostors = [c for c in shortlist if c != q][:N_IMPOSTORS]
        if len(impostors) < N_IMPOSTORS:
            raise RuntimeError("query %s has fewer than %d impostors" % (q, N_IMPOSTORS))
        for c in [q] + impostors:
            out.append({"query": q, "cand": c, "query_view": QUERY_VIEW,
                        "is_truth": c == q})
    return out


def plan_digest(rows: List[Dict[str, Any]], keys: Tuple[str, ...]) -> str:
    return hashlib.sha256(json.dumps([[r[k] for k in keys] for r in rows],
                                     sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------
# per-pair scoring
# ---------------------------------------------------------------------------------------------
def _slim_seg(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The Storable channel record: same shape as the Stage 4 gate's `_slim_seg`."""
    from matching import channel_graphs as CG
    fused = dict(rec.get("fused") or {})
    out_ch: Dict[str, Any] = {}
    for ch in CG.CHANNELS:
        c = rec.get("channels", {}).get(ch) or {}
        out_ch[ch] = {k: c.get(k) for k in
                      ("score", "preclip", "n_a", "n_b", "n_mapped", "direction",
                       "budget_exhausted", "rounds_used", "swap_evals", "node_coverage", "edge_coverage",
                       #: [M66 / Step 1] swap-share diagnostics (share cap only --
                       #: never a plain budget exhaustion); absent on records that
                       #: predate them, so stored rows stay comparable key-for-key.
                       "swap_capped", "swap_cand_total", "swap_cand_evaluated",
                       "empty", "present")}
    br = rec.get("bridge") or None
    bridge = None
    if br is not None:
        bridge = {"kappa": br.get("kappa"), "mass": br.get("mass"),
                  "credit": br.get("credit"), "n_checkable": br.get("n_checkable")}
    pre = {ch: (out_ch.get(ch) or {}).get("preclip") for ch in out_ch}
    return {"fused": fused, "channels": out_ch, "bridge": bridge,
            "preclip": pre, "fused_preclip": dict(fused.get("preclip") or {}),
            "raw_nulls": CG.channel_raw_nulls(),
            "presence": rec.get("presence"), "t_align": rec.get("t_align")}


def score_dev_row(row: Dict[str, Any]) -> Dict[str, Any]:
    if not SA.configured():
        configure_s5()
    import matching.channel_graphs as CG

    rec: Dict[str, Any] = dict(row)
    nulls = CG.channel_nulls()
    raws = CG.channel_raw_nulls()
    qp = SA.pack(SA.image_path(row["query"], row["query_view"]))
    cp = SA.pack(SA.image_path(row["cand"], row["stored_label"]))
    vrec = SA.view_record(qp, cp, nulls=nulls, raw_nulls=raws)
    seg = _slim_seg(vrec)
    seg["score"] = float(vrec["fused"]["score"])
    rec["seg"] = seg
    return rec


def score_mv_row(row: Dict[str, Any]) -> Dict[str, Any]:
    if not SA.configured():
        configure_s5()
    import matching.channel_graphs as CG

    rec: Dict[str, Any] = dict(row)
    nulls = CG.channel_nulls()
    raws = CG.channel_raw_nulls()
    t0 = time.perf_counter()
    qp = SA.pack(SA.image_path(row["query"], row["query_view"]))
    rec["t_q_graph"] = round(time.perf_counter() - t0, 2)
    views: List[Dict[str, Any]] = []
    for sv in STORED_VIEWS:
        t1 = time.perf_counter()
        cp = SA.pack(SA.image_path(row["cand"], sv))
        t_graph = time.perf_counter() - t1
        t2 = time.perf_counter()
        vrec = SA.view_record(qp, cp, nulls=nulls, raw_nulls=raws)
        seg = _slim_seg(vrec)
        seg["score"] = float(vrec["fused"]["score"])
        views.append({"stored_view": sv, "seg": seg,
                      "t_view": round(time.perf_counter() - t2, 2),
                      "t_graph": round(t_graph, 2)})
    rec["views"] = views
    return rec


def _task_dev(row: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        rec = score_dev_row(row)
    except Exception as exc:                                # pragma: no cover - reported
        rec = dict(row)
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pair_s"] = round(time.perf_counter() - t0, 2)
    rec["pid"] = os.getpid()
    #: NO per-pair FE.clear_cells(): the worker keeps its cell/pack memo across pairs
    #: (same policy as the Stage 4 multi-view tool; the memo caps at SA.CELLS_MAX/PACK_MAX).
    return rec


def _task_mv(row: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        rec = score_mv_row(row)
    except Exception as exc:                                # pragma: no cover - reported
        rec = dict(row)
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pair_s"] = round(time.perf_counter() - t0, 2)
    rec["pid"] = os.getpid()
    return rec


# ---------------------------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------------------------
def _key_dev(r: Dict[str, Any]) -> Tuple[str, str, str]:
    return (str(r["query"]), str(r["cand"]), str(r["bin"]))


def _key_mv(r: Dict[str, Any]) -> Tuple[str, str]:
    return (str(r["query"]), str(r["cand"]))


def run(kind: str, args: argparse.Namespace) -> int:
    import multiprocessing as _mp
    import concurrent.futures as _cf

    path = DEV_OUT if kind == "dev" else MV_OUT
    schema = SCHEMA_DEV if kind == "dev" else SCHEMA_MV
    pl = dev_plan() if kind == "dev" else mv_plan()
    keyf = _key_dev if kind == "dev" else _key_mv
    keys_for_digest = (("query", "cand", "bin", "query_view", "stored_label") if kind == "dev"
                       else ("query", "cand", "query_view"))
    digest = plan_digest(pl, keys_for_digest)
    done: Dict[Tuple, Dict[str, Any]] = {}
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("plan_digest") not in (None, digest):
            raise SystemExit("stored rows belong to a different plan digest; refusing to merge")
        for r in old.get("rows") or []:
            if "error" not in r:
                done[keyf(r)] = r
    todo = [r for r in pl if keyf(r) not in done]
    if args.max_pairs is not None:
        todo = todo[:args.max_pairs]
    print("S5 %s: plan=%d done=%d todo=%d workers=%d"
          % (kind, len(pl), len(done), len(todo), args.workers), flush=True)

    def _save(rows: List[Dict[str, Any]]) -> None:
        rows = sorted(rows, key=lambda r: (keyf(r),))
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps({"schema": schema, "plan_digest": digest,
                                   "s5_flags": dict(S5_FLAGS), "rows": rows},
                                  indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    rows = list(done.values())
    taskf = _task_dev if kind == "dev" else _task_mv
    if todo:
        if args.workers > 1:
            ctx = _mp.get_context("spawn")
            with _cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                futs = [ex.submit(taskf, r) for r in todo]
                for i, fut in enumerate(_cf.as_completed(futs), 1):
                    rec = fut.result()
                    rows.append(rec)
                    _save(rows)
                    print("  [%d/%d] %s %s%s pair_s=%.1fs"
                          % (i, len(todo), rec.get("query"), rec.get("cand"),
                             ("/" + str(rec.get("bin"))) if kind == "dev" else "",
                             rec.get("pair_s", 0.0)), flush=True)
        else:
            for i, r in enumerate(todo, 1):
                rec = taskf(r)
                rows.append(rec)
                _save(rows)
                print("  [%d/%d] %s %s%s pair_s=%.1fs"
                      % (i, len(todo), rec.get("query"), rec.get("cand"),
                         ("/" + str(rec.get("bin"))) if kind == "dev" else "",
                         rec.get("pair_s", 0.0)), flush=True)
    else:
        _save(rows)
    return 0


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
def _wauc(pairs, get) -> Optional[float]:
    lab = [1 if r["is_truth"] else 0 for r in pairs]
    if sum(lab) == 0 or sum(lab) == len(lab):
        return None
    vals = []
    for r in pairs:
        v = get(r)
        if v is None:
            return None
        vals.append(float(v))
    srt = sorted(range(len(pairs)), key=lambda i: vals[i])
    ranks: Dict[int, float] = {}
    i = 0
    while i < len(srt):
        j = i
        while j < len(srt) and vals[srt[j]] == vals[srt[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[srt[k]] = avg
        i = j
    n1 = sum(lab)
    n0 = len(lab) - n1
    rsum = sum(ranks[i] for i in range(len(pairs)) if lab[i])
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def _top1(pairs, get) -> Optional[int]:
    vals = [get(r) for r in pairs]
    if any(v is None for v in vals):
        return None
    return 1 if any(r["is_truth"] and v == max(vals) for r, v in zip(pairs, vals)) else 0


def _gap(pairs, get) -> Optional[float]:
    t = [get(r) for r in pairs if r["is_truth"]]
    i = [get(r) for r in pairs if not r["is_truth"]]
    if not t or not i or any(v is None for v in t + i):
        return None
    return float(max(t) - max(i))


def _group_summary(rows, get, key="query") -> Dict[str, Any]:
    by_q: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_q[r[key]].append(r)
    aucs, t1s, gaps = [], [], []
    for g in by_q.values():
        if len(g) != 1 + N_IMPOSTORS:
            continue
        a = _wauc(g, get)
        if a is not None:
            aucs.append(a)
        t = _top1(g, get)
        if t is not None:
            t1s.append(t)
        gp = _gap(g, get)
        if gp is not None:
            gaps.append(gp)
    return {"auc": (sum(aucs) / len(aucs)) if aucs else None,
            "top1": (sum(t1s) / len(t1s)) if t1s else None,
            "gap_mean": (sum(gaps) / len(gaps)) if gaps else None,
            "n_groups": len(aucs)}


def _dev_summary(rows, get) -> Dict[str, Any]:
    by_b: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_b[r["bin"]].append(r)
    out: Dict[str, Any] = {}
    for b in BINS:
        out[b] = _group_summary(by_b.get(b, []), get)
    aucs = [out[b]["auc"] for b in BINS if out[b]["auc"] is not None]
    t1s = [out[b]["top1"] for b in BINS if out[b]["top1"] is not None]
    out["overall"] = {"auc": (sum(aucs) / len(aucs)) if aucs else None,
                      "top1": (sum(t1s) / len(t1s)) if t1s else None,
                      "n_bins": len(aucs)}
    return out


def _cohort_rescore_dev(rows, signal_gate: float, shrink_floor: float
                        ) -> Dict[Tuple[str, str, str], float]:
    from matching import channel_fusion as CF
    by_qb: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_qb[(r["query"], r["bin"])].append(r)
    out: Dict[Tuple[str, str, str], float] = {}
    for group in by_qb.values():
        gallery = []
        for r in group:
            f = (r.get("seg") or {}).get("fused") or {}
            gallery.append({"utilities": dict(f.get("utilities") or {}),
                            "reliabilities": dict(f.get("reliabilities") or {}),
                            "contradiction_factor": float(f.get("contradiction_factor", 1.0)),
                            "binding_factor": float(f.get("binding_factor", 1.0))})
        res = CF.cohort_score(gallery, {c: 1.0 for c in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")},
                              signal_gate=float(signal_gate), shrink_floor=float(shrink_floor))
        for r, s in zip(group, res["scores"]):
            out[_key_dev(r)] = float(s["score"])
    return out


def _cohort_rescore_mv(rows, sv: str, signal_gate: float, shrink_floor: float
                       ) -> Dict[Tuple[str, str], float]:
    from matching import channel_fusion as CF
    by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_q[r["query"]].append(r)
    out: Dict[Tuple[str, str], float] = {}
    for group in by_q.values():
        gallery = []
        members = []
        for r in group:
            v = next((v for v in (r.get("views") or []) if v["stored_view"] == sv), None)
            if v is None:
                continue
            f = (v.get("seg") or {}).get("fused") or {}
            gallery.append({"utilities": dict(f.get("utilities") or {}),
                            "reliabilities": dict(f.get("reliabilities") or {}),
                            "contradiction_factor": float(f.get("contradiction_factor", 1.0)),
                            "binding_factor": float(f.get("binding_factor", 1.0))})
            members.append(r)
        res = CF.cohort_score(gallery, {c: 1.0 for c in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")},
                              signal_gate=float(signal_gate), shrink_floor=float(shrink_floor))
        for r, s in zip(members, res["scores"]):
            out[_key_mv(r)] = float(s["score"])
    return out


def analyse_dev() -> int:
    data = json.loads(DEV_OUT.read_text(encoding="utf-8"))
    rows = [r for r in data["rows"] if "error" not in r and "seg" in r]
    print("S5 DEV rows ok=%d / %d" % (len(rows), len(data["rows"])))
    n_exh = defaultdict(int)
    n_tot = defaultdict(int)
    t_align = []
    for r in rows:
        t_align.append(float((r.get("seg") or {}).get("t_align") or 0.0))
        for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"):
            c = (r.get("seg") or {}).get("channels", {}).get(ch) or {}
            n_tot[ch] += 1
            if c.get("budget_exhausted"):
                n_exh[ch] += 1
    pair_get = lambda r: float((r.get("seg") or {}).get("score"))
    s_pair = _dev_summary(rows, pair_get)
    out: Dict[str, Any] = {
        "schema": SCHEMA_DEV + "-summary",
        "s5_flags": data.get("s5_flags"),
        "n_rows": len(rows),
        "pair_score": s_pair,
        "budget_exhausted": {ch: "%d/%d" % (n_exh[ch], n_tot[ch]) for ch in n_tot},
        "t_align": {"median": sorted(t_align)[len(t_align) // 2] if t_align else None,
                    "sum": round(sum(t_align), 1)},
        "channels": {},
        "cohort": {},
    }
    for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"):
        g = lambda r, ch=ch: ((r.get("seg") or {}).get("channels", {}).get(ch) or {}).get("score")
        out["channels"][ch] = _dev_summary(rows, g)
    for tag, gate, floor in (("gate_0.10_floor_0.05", 0.10, 0.05),
                             ("gate_0.25_floor_0.20", 0.25, 0.20)):
        cr = _cohort_rescore_dev(rows, gate, floor)
        out["cohort"][tag] = _dev_summary(rows, lambda r, cr=cr: cr.get(_key_dev(r)))
    DEV_SUMMARY.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"pair_score": s_pair["overall"],
                      "by_bin": {b: {k: s_pair[b][k] for k in ("auc", "top1")} for b in BINS},
                      "cohort_0.10_0.05": out["cohort"]["gate_0.10_floor_0.05"]["overall"],
                      "cohort_0.25_0.20": out["cohort"]["gate_0.25_floor_0.20"]["overall"],
                      "budget_exhausted": out["budget_exhausted"],
                      "t_align": out["t_align"]}, indent=1))
    return 0


def analyse_mv() -> int:
    data = json.loads(MV_OUT.read_text(encoding="utf-8"))
    rows = [r for r in data["rows"] if "error" not in r and len(r.get("views") or []) == 4]
    print("S5 MV rows ok=%d / %d" % (len(rows), len(data["rows"])))
    per_view: Dict[str, Any] = {}
    for sv in STORED_VIEWS:
        g = lambda r, sv=sv: (((next((v for v in r["views"] if v["stored_view"] == sv), {})
                                 .get("seg") or {}).get("fused") or {}).get("score"))
        per_view[sv] = _group_summary(rows, g)
    best4 = lambda r: max(float(((v.get("seg") or {}).get("fused") or {}).get("score"))
                          for v in r["views"])
    out: Dict[str, Any] = {"schema": SCHEMA_MV + "-summary", "s5_flags": data.get("s5_flags"),
                           "n_rows": len(rows), "per_view": per_view,
                           "best_of_4": _group_summary(rows, best4), "cohort": {}}
    for tag, gate, floor in (("gate_0.10_floor_0.05", 0.10, 0.05),
                             ("gate_0.25_floor_0.20", 0.25, 0.20)):
        cr_by_view = {sv: _cohort_rescore_mv(rows, sv, gate, floor) for sv in STORED_VIEWS}
        def best4c(r, cr=cr_by_view):
            return max(cr[sv][_key_mv(r)] for sv in STORED_VIEWS)
        out["cohort"][tag] = {
            "per_view": {sv: _group_summary(rows, lambda r, sv=sv, cr=cr_by_view:
                                            cr[sv].get(_key_mv(r))) for sv in STORED_VIEWS},
            "best_of_4": _group_summary(rows, best4c),
        }
    MV_SUMMARY.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"per_view": {k: {"auc": v["auc"], "top1": v["top1"]} for k, v in per_view.items()},
                      "best_of_4": out["best_of_4"],
                      "cohort_0.10_0.05_best4": out["cohort"]["gate_0.10_floor_0.05"]["best_of_4"],
                      "cohort_0.25_0.20_best4": out["cohort"]["gate_0.25_floor_0.20"]["best_of_4"]},
                     indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("dev", "mv"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    if args.analyse:
        return analyse_dev() if args.kind == "dev" else analyse_mv()
    return run(args.kind, args)


if __name__ == "__main__":
    raise SystemExit(main())
