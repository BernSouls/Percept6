"""M64 / STAGE 4.2 -- multi-view DEV (Finding 4): 4 canonical stored views per gallery object.

PLAN.  The 16 DEV objects x 4 candidates (truth + 3 shortlist impostors) = 64 (query,
cand) pairs, each scored against the FOUR canonical stored views (000-000, 045-000, 066-117,
066-243) with the query at the Stage 4 gate's query view 066-063.  The query view is not a
stored view (it never enters the stored pool).  Every (query, cand, stored_view) triple goes
through the FROZEN segmented-channel path:

    multiview_pair_score / score_channel_pair over the JOINED graphs (dense_wiring), Phase 2R
    ON, K=6, join_on; the object-level score is POST-FUSION max over views
    (v*(G) = argmax_v S_pair(Q, G_v)) -- `channel_fusion.multiview_best`, NEVER a per-channel
    max_v.  The per-view rows are kept so best-of-k (every subset of the four views),
    each single view alone, and the per-channel view-quality breakdown can all be read from
    the same artifact.

ARMS (all scored from the SAME per-view channel records, so no re-alignment is needed):
    frozen          = seg_default from Step 4.1 (equal priors 1,1,1,1, gamma 0, eta 0,
                      cohort off, colour-lab off, dense field on) WITH the frozen switches
                      carried in the `st.frozen` block below (read at analysis time from
                      Topology/m64_stage4_frozen.json when it exists; otherwise the Stage 4.1
                      seg_default reading -- the pre-freeze default, clearly labelled);
    phase2r_k6      = the monolithic Phase 2R ON score for the same view (same graphs);
    shipped_k6      = the monolithic Phase 2R OFF score for the same view (its own graphs).

The frozen config is ONE dict (FROZEN below); it is what the report writes down before the
CONFIRM run and it is stamped into the artifact.

RESUMABLE.  Atomic per-row JSON (`Topology/m64_stage4_multiview_dev42.json`), `--resume`,
`--workers 2` (spawn pool, FE.clear_cells() per task), `--batch-size N`, `--analyse`.

Usage:
  python work/tools/m64_stage4_multiview.py --workers 2 --batch-size 2
  python work/tools/m64_stage4_multiview.py --workers 2 --batch-size 2 --resume
  python work/tools/m64_stage4_multiview.py --analyse
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

SCHEMA = "m64-stage4-multiview-dev42-v1"
OUT = ROOT / "Topology" / "m64_stage4_multiview_dev42.json"
SUMMARY = ROOT / "Topology" / "m64_stage4_multiview_dev42_summary.json"
FROZEN_PATH = ROOT / "Topology" / "m64_stage4_frozen.json"

CORPUS = ROOT / "data" / "ETH-80-master"
DEV_OBJS = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
            "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")
QUERY_VIEW = "066-063"
SHORTLIST_N = 8
N_IMPOSTORS = 3
CLIQUE_K = 6

#: THE FROZEN STAGE 4 CONFIG (written before CONFIRM; re-read at CONFIRM).  The values are the
#: Stage 4.1 seg_default reading unless a DEV ablation in the report promotes one:
FROZEN: Dict[str, Any] = {
    "MATCH_SEGREGATED_CHANNELS": True,
    "MATCH_CHANNEL_DENSE_FIELD": True,
    "MATCH_CHANNEL_COLOUR_LAB": False,
    "MATCH_CHANNEL_BINDING": False,
    "MATCH_CHANNEL_BINDING_WEIGHT": 0.0,
    "MATCH_COHORT_CONTRAST": False,
    "MATCH_CHANNEL_GAMMA": 0.0,
    "MATCH_CHANNEL_WEIGHTS": "1,1,1,1",
    "MATCH_MULTIVIEW": True,
    "MATERIAL_CLIQUE_KNN_K": CLIQUE_K,
}


def frozen() -> Dict[str, Any]:
    """The frozen switches: the written file when present (Stage 4 freeze), else FROZEN."""
    if FROZEN_PATH.is_file():
        d = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("frozen"):
            return dict(d["frozen"])
    return dict(FROZEN)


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


def configure(phase2r: bool, tag: str) -> Dict[str, Any]:
    """Phase 2R ON/OFF at K=6 with the frozen channel switches applied."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight

    P.PLACEMENT_NODE_COLOUR = phase2r
    P.PLACEMENT_NODE_COLOUR_LAM_L = 0.0
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = phase2r
    P.POLARITY_RICH_FIELD_UNIFIED = phase2r
    P.EDGE_SURFACE_GROUPING_POST_TIER3 = phase2r
    P.RECURRENT_GROUPING_ENABLED = False
    P.RECURRENT_GROUPING_STEPS = 4
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    P.MATERIAL_CLIQUE_KNN_K = CLIQUE_K
    P.MATCH_OBJECTIVE = "chance_corrected"
    P.MATCH_CORRESPONDENCE = True
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    P.PLACEMENT_SCORE_EVIDENCE = True
    P.PLACEMENT_SCORE_WEIGHT = 0.0
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    #: NOTE: matcher_flags sets PLACEMENT_SCORE_WEIGHT = the shipped weight (0.375) LAST; it
    #: must stay there -- zeroing it would change the front-end switch digest and every graph
    #: cache entry would miss.
    FE.apply_recipe()
    fr = frozen()
    P.MATCH_SEGREGATED_CHANNELS = bool(fr.get("MATCH_SEGREGATED_CHANNELS", True))
    P.MATCH_CHANNEL_DENSE_FIELD = bool(fr.get("MATCH_CHANNEL_DENSE_FIELD", True))
    P.MATCH_CHANNEL_COLOUR_LAB = bool(fr.get("MATCH_CHANNEL_COLOUR_LAB", False))
    P.MATCH_CHANNEL_BINDING = bool(fr.get("MATCH_CHANNEL_BINDING", False))
    P.MATCH_CHANNEL_BINDING_WEIGHT = float(fr.get("MATCH_CHANNEL_BINDING_WEIGHT", 0.0))
    P.MATCH_COHORT_CONTRAST = bool(fr.get("MATCH_COHORT_CONTRAST", False))
    P.MATCH_CHANNEL_GAMMA = float(fr.get("MATCH_CHANNEL_GAMMA", 0.0))
    P.MATCH_CHANNEL_WEIGHTS = str(fr.get("MATCH_CHANNEL_WEIGHTS", "1,1,1,1"))
    P.MATCH_MULTIVIEW = bool(fr.get("MATCH_MULTIVIEW", True))
    P.MATCH_CHANNEL_NEG_DELTA = 0.08
    P.MATCH_CHANNEL_KNN_K = 12
    P.MATCH_CHANNEL_KNN_RADIUS_SCALES = 4.0
    P.MATCH_CHANNEL_BUDGET_DIVIDE = False
    P.MATCH_CHANNEL_MIN_PAIR_EVALS = 10000
    FE.clear_cells()
    return {"phase2r": bool(phase2r), "arm_tag": tag}


def _slim_view(rec: Dict[str, Any]) -> Dict[str, Any]:
    from matching import channel_graphs as CG
    fused = dict(rec.get("fused") or {})
    ch = {}
    for c in CG.CHANNELS:
        r = (rec.get("channels") or {}).get(c) or {}
        ch[c] = {k: r.get(k) for k in ("score", "preclip", "n_a", "n_b", "n_mapped",
                                       "direction", "budget_exhausted")}
    br = rec.get("bridge") or None
    return {"fused": fused, "channels": ch,
            "bridge": (None if br is None else {"kappa": br.get("kappa")}),
            "presence": rec.get("presence")}


def score_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Score one (query, cand) pair against all 4 stored views + the two monolithic arms."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    import matching.channel_graphs as CG
    import matching.joint_mcs as J
    import m58_labels as LB

    qp = LB.image_path(str(CORPUS), row["query"], view=row["query_view"])
    rec: Dict[str, Any] = dict(row)
    views: List[Dict[str, Any]] = []

    # ---------------------------------------------------------------- phase2r (+ frozen seg)
    configure(True, "m64-42-p2r")
    t0 = time.perf_counter()
    qimg, qg, _ = FE.cell(qp, "m64-42")
    t_q = time.perf_counter() - t0
    a = PJ.places_only(qg.subgraph)
    qj = getattr(a, "pre_join", None) or qg.subgraph
    for sv in STORED_VIEWS:
        cp = LB.image_path(str(CORPUS), row["cand"], view=sv)
        t0 = time.perf_counter()
        cimg, cg, _ = FE.cell(cp, "m64-42")
        t_c = time.perf_counter() - t0
        b = PJ.places_only(cg.subgraph)
        cj = getattr(b, "pre_join", None) or cg.subgraph
        wiring = (qj, cj) if PJ.join_on() else None
        #: the seg path on the JOINED graphs (channel_record carries the per-channel scores)
        P.MATCH_SEGREGATED_CHANNELS = True
        t0 = time.perf_counter()
        try:
            sres = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                               placement_images=(qimg, cimg), dense_wiring=wiring)
        finally:
            P.MATCH_SEGREGATED_CHANNELS = False
        seg = getattr(sres, "channel_record", None)
        if seg is None:
            raise RuntimeError("seg path returned no channel_record")
        slim = _slim_view(seg)
        slim["fused"]["raw_nulls"] = CG.channel_raw_nulls()
        #: the monolithic phase2r scores for this same view (one solve, both directions)
        t0b = time.perf_counter()
        mres = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                           placement_images=(qimg, cimg), dense_wiring=wiring)
        views.append({"stored_view": sv, "seg": slim,
                      "phase2r_k6": {"score": float(mres.score),
                                     "score_shipped": float(mres.score_shipped),
                                     "n_mapped": int(len(mres.mapping))},
                      "t_seg": round(t0b - t0, 2), "t_graph": round(t_c, 2)})

    # --------------------------------------------------------------------------- shipped_k6
    configure(False, "m64-42-ship")
    t0 = time.perf_counter()
    qimg2, qg2, _ = FE.cell(qp, "m64-42-ship")
    t_q2 = time.perf_counter() - t0
    a2 = PJ.places_only(qg2.subgraph)
    qj2 = getattr(a2, "pre_join", None) or qg2.subgraph
    for vw in views:
        sv = vw["stored_view"]
        cp = LB.image_path(str(CORPUS), row["cand"], view=sv)
        t0 = time.perf_counter()
        cimg2, cg2, _ = FE.cell(cp, "m64-42-ship")
        b2 = PJ.places_only(cg2.subgraph)
        cj2 = getattr(b2, "pre_join", None) or cg2.subgraph
        wiring2 = (qj2, cj2) if PJ.join_on() else None
        m2 = J.joint_mcs(a2, b2, qg2.sigs, cg2.sigs,
                         placement_images=(qimg2, cimg2), dense_wiring=wiring2)
        vw["shipped_k6"] = {"score": float(m2.score),
                            "score_shipped": float(m2.score_shipped),
                            "n_mapped": int(len(m2.mapping))}
        vw["t_graph_ship"] = round(time.perf_counter() - t0, 2)
    rec["views"] = views
    rec["t_q_graph"] = round(t_q + t_q2, 2)
    return rec


def _worker_task(row: Dict[str, Any]) -> Dict[str, Any]:
    rec = {}
    t0 = time.perf_counter()
    try:
        rec = score_row(row)
    except Exception as exc:                                  # pragma: no cover - reported
        rec = dict(row)
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pair_s"] = round(time.perf_counter() - t0, 2)
    rec["pid"] = os.getpid()
    try:
        from matching import placement_frontend as _FE
        _FE.clear_cells()
    except Exception:
        pass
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
            and len(r["views"]) == 4
            and all("seg" in v and "phase2r_k6" in v and "shipped_k6" in v for v in r["views"]))


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------
def _wauc(pairs: List[Dict[str, Any]], get) -> Optional[float]:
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


def _top1(pairs: List[Dict[str, Any]], get) -> Optional[int]:
    vals = [get(r) for r in pairs]
    if any(v is None for v in vals):
        return None
    mx = max(vals)
    return 1 if any(r["is_truth"] and v == mx for r, v in zip(pairs, vals)) else 0


def _group_summary(rows: List[Dict[str, Any]], get) -> Dict[str, Any]:
    by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_q[r["query"]].append(r)
    aucs, t1s = [], []
    for g in by_q.values():
        if len(g) != 1 + N_IMPOSTORS:
            continue
        a = _wauc(g, get)
        if a is not None:
            aucs.append(a)
        t = _top1(g, get)
        if t is not None:
            t1s.append(t)
    return {"auc": (sum(aucs) / len(aucs)) if aucs else None,
            "auc_per_query": aucs,
            "top1": (sum(t1s) / len(t1s)) if t1s else None,
            "top1_n": int(sum(t1s)), "n_queries": len(aucs)}


def _view_get(view: str, arm: str):
    def get(r):
        for v in r.get("views") or []:
            if v["stored_view"] == view:
                if arm == "frozen":
                    return ((v.get("seg") or {}).get("fused") or {}).get("score")
                return (v.get(arm) or {}).get("score")
        return None
    return get


def _bestof_get(views: Tuple[str, ...], arm: str):
    def get(r):
        vals = []
        for v in r.get("views") or []:
            if v["stored_view"] not in views:
                continue
            if arm == "frozen":
                s = ((v.get("seg") or {}).get("fused") or {}).get("score")
            else:
                s = (v.get(arm) or {}).get("score")
            if s is not None:
                vals.append(float(s))
        return max(vals) if vals else None
    return get


def _chan_get(view: str, ch: str, key: str):
    def get(r):
        for v in r.get("views") or []:
            if v["stored_view"] == view:
                seg = v.get("seg") or {}
                if key == "score":
                    return ((seg.get("channels") or {}).get(ch) or {}).get("score")
                if key == "utility":
                    return ((seg.get("fused") or {}).get("utilities") or {}).get(ch)
        return None
    return get


def analyse(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from matching import channel_graphs as CG
    ok = [r for r in rows if _complete(r)]
    out: Dict[str, Any] = {"n_rows": len(rows), "n_complete": len(ok),
                           "frozen": frozen()}
    if not ok:
        return out
    arms = ("frozen", "phase2r_k6", "shipped_k6")
    # 1. each single stored view alone, per arm
    out["single_view"] = {arm: {v: _group_summary(ok, _view_get(v, arm))
                                for v in STORED_VIEWS}
                          for arm in arms}
    # 2. best-of-k for all non-empty subsets of the four stored views, per arm
    subsets: List[Tuple[str, ...]] = []
    n = len(STORED_VIEWS)
    for mask in range(1, 1 << n):
        subsets.append(tuple(STORED_VIEWS[i] for i in range(n) if mask & (1 << i)))
    out["best_of_k"] = {arm: {"+".join(s): _group_summary(ok, _bestof_get(s, arm))
                              for s in subsets}
                        for arm in arms}
    # 3. the canonical arms: best-of-4 and 000-000-alone + 066-117-alone
    out["headline"] = {arm: {"best_of_4": _group_summary(ok, _bestof_get(STORED_VIEWS, arm)),
                            "000000_alone": _group_summary(ok, _view_get("000-000", arm)),
                            "066117_alone": _group_summary(ok, _view_get("066-117", arm))}
                       for arm in arms}
    # 4. Finding 4: per-channel view-quality breakdown (standalone AUC per view)
    out["per_channel_view"] = {
        ch: {v: {"standalone": _group_summary(ok, _chan_get(v, ch, "score")),
                 "utility": _group_summary(ok, _chan_get(v, ch, "utility"))}
             for v in STORED_VIEWS}
        for ch in CG.CHANNELS}
    # 5. the chosen-view distribution for best-of-4 (which view wins the argmax)
    chosen = {arm: defaultdict(int) for arm in arms}
    for r in ok:
        for arm in arms:
            best_v, best_s = None, None
            for v in r["views"]:
                if arm == "frozen":
                    s = ((v.get("seg") or {}).get("fused") or {}).get("score")
                else:
                    s = (v.get(arm) or {}).get("score")
                if s is not None and (best_s is None or float(s) > best_s):
                    best_v, best_s = v["stored_view"], float(s)
            if best_v:
                chosen[arm][best_v] += 1
    out["chosen_view_counts"] = {arm: dict(sorted(chosen[arm].items())) for arm in arms}
    # 6. truth-vs-impostor mean gap per view (the C6(c) table shape) for the frozen arm
    out["truth_impostor_per_view"] = {}
    for v in STORED_VIEWS:
        get = _view_get(v, "frozen")
        tt = [float(get(r)) for r in ok if r["is_truth"] and get(r) is not None]
        ii = [float(get(r)) for r in ok if (not r["is_truth"]) and get(r) is not None]
        out["truth_impostor_per_view"][v] = {
            "truth_mean": (sum(tt) / len(tt)) if tt else None,
            "imp_mean": (sum(ii) / len(ii)) if ii else None,
            "gap": ((sum(tt) / len(tt)) - (sum(ii) / len(ii))) if tt and ii else None}
    # 7. per-channel standalone best-of-4 for the frozen arm (context for the view breakdown)
    out["per_channel_best_of_4"] = {}
    for ch in CG.CHANNELS:
        def get_best(r, c=ch):
            vals = []
            for v in r.get("views") or []:
                s = (((v.get("seg") or {}).get("channels") or {}).get(c) or {}).get("score")
                if s is not None:
                    vals.append(float(s))
            return max(vals) if vals else None
        out["per_channel_best_of_4"][ch] = _group_summary(ok, get_best)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=2)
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
