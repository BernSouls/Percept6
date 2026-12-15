"""M64 / STAGE 4.1 -- the DEV gate for the segregated-channel matcher (shipped K=6 baseline).

WHAT IT MEASURES, on the stratified 192-pair DEV plan (identical to the Phase 2B gate plan:
16 DEV objects x 3 view bins x 4 candidates [truth + 3 impostors] = 192 pairs, 151 unique images;
query view 066-063; stored labels N=090-045, M=090-090, F=045-000).

Per pair, THREE pair scores plus the two pre-registered channel ablations:

  shipped_k6   Phase 2R OFF, MATERIAL_CLIQUE_KNN_K=6 (the SHIPPED default), monolithic joint_mcs.
  phase2r_k6   Phase 2R ON,  MATERIAL_CLIQUE_KNN_K=6, monolithic joint_mcs.
  seg_default  Phase 2R ON,  K=6, JOINED graphs, MATCH_SEGREGATED_CHANNELS=True, equal channel
               priors (1,1,1,1), gamma=0, eta_bind=0, cohort contrast OFF, colour-lab OFF:
               the Stage 3 four-channel partition + per-channel alignment + calibrated nulls.
  surface_nodense  the SURFACE channel re-aligned with MATCH_CHANNEL_DENSE_FIELD=False on the
               JOINED graphs (the ablation removes DENSE_FIELD from SURFACE; n_a is recorded so
               the drop is checkable and the places_only bug cannot repeat).
  colour_lab   the COLOUR channel re-aligned with MATCH_CHANNEL_COLOUR_LAB=True (raw-CIELAB
               kernel, scored against the lab-calibrated COLOUR null at analysis time).

FROM THE STORED ROWS (no re-alignment) the analysis computes:
  * within-query AUC, top-1, truth-minus-best-impostor gap for every arm and every bin;
  * per-channel standalone AUC / gap and per-channel utility gap for the seg arm;
  * BINDING sweep eta_bind in {0.1, 0.25}: score * ((1 - eta) + eta * kappa) from the stored
    fused score and bridge kappa;
  * COHORT CONTRAST ablation: channel_fusion.cohort_score re-run over each (query, bin)
    cohort from the stored per-candidate utilities / reliabilities / factors;
  * the REAL F-bin negative-evidence tail: negative_evidence(preclip_c, raw_null_c, delta=0.08)
    on truth vs impostor pairs per channel (this gates whether gamma > 0 is testable at all).

RESUMABILITY.  Rows are written to `Topology/m64_stage4_dev41.json` atomically (temp + rename)
after EVERY pair; `--resume` skips pairs already complete; `--batch-size N` bounds one
invocation; `--workers 2` runs a spawn pool (FE.clear_cells() per task; each task rebuilds the
cell for its own pair -- the graph + side disk caches serve the bytes).

Usage:
  python work/tools/m64_stage4_gate.py --workers 2 --batch-size 4
  python work/tools/m64_stage4_gate.py --workers 2 --batch-size 4 --resume
  python work/tools/m64_stage4_gate.py --analyse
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

SCHEMA = "m64-stage4-dev41-v1"
OUT = ROOT / "Topology" / "m64_stage4_dev41.json"
SUMMARY = ROOT / "Topology" / "m64_stage4_dev41_summary.json"

CORPUS = ROOT / "data" / "ETH-80-master"
DEV_OBJS = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
            "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
BINS = ("N", "M", "F")
BIN_STORED = {"N": "090-045", "M": "090-090", "F": "045-000"}
QUERY_VIEW = "066-063"
SHORTLIST_N = 8
N_IMPOSTORS = 3
CLIQUE_K = 6


def plan() -> List[Dict[str, Any]]:
    import m58_labels as LB
    out: List[Dict[str, Any]] = []
    for q in DEV_OBJS:
        shortlist = list(LB.shortlist(q, SHORTLIST_N))
        impostors = [c for c in shortlist if c != q][:N_IMPOSTORS]
        if len(impostors) < N_IMPOSTORS:
            raise RuntimeError("query %s has only %d non-self shortlist entries"
                               % (q, len(impostors)))
        for b in BINS:
            label = BIN_STORED[b]
            for c in [q] + impostors:
                out.append({"query": q, "cand": c, "bin": b, "query_view": QUERY_VIEW,
                            "stored_label": label, "is_truth": c == q})
    return out


def plan_digest(rows: List[Dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(
        [(r["query"], r["cand"], r["bin"], r["query_view"], r["stored_label"])
         for r in rows], sort_keys=True).encode()).hexdigest()


def unique_images(rows: List[Dict[str, Any]]) -> int:
    import m58_labels as LB
    imgs = set()
    for r in rows:
        imgs.add(LB.image_path(str(CORPUS), r["query"], view=r["query_view"]))
        imgs.add(LB.image_path(str(CORPUS), r["cand"], view=r["stored_label"]))
    return len(imgs)


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------
def configure(phase2r: bool, tag: str = "m64-s4", *, clear: bool = True) -> Dict[str, Any]:
    """Set one of the two graph configurations (Phase 2R ON or OFF) at the SHIPPED clique K.

    `clear=False` keeps the cell memo -- used to go back to a graph configuration already
    built in this process (the memo is keyed by path + dense flags + the arm tag, so a stale
    graph from the other arm is never served).
    """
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
    #: the two views the joins read (the JOINED graph is what the channel partition consumes)
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    #: THE SHIPPED CLIQUE K (M64-A shipped K=6; the Phase 2B gate ran at K=0, this gate does not)
    P.MATERIAL_CLIQUE_KNN_K = CLIQUE_K
    P.MATCH_OBJECTIVE = "chance_corrected"
    #: the matcher arm (identical to M62Harness(matcher="on"))
    P.MATCH_CORRESPONDENCE = True
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    P.PLACEMENT_SCORE_EVIDENCE = True
    P.PLACEMENT_SCORE_WEIGHT = 0.0
    w = float(shipped_weight())
    for k, v in FE.matcher_flags(w).items():
        setattr(P, k, v)
    #: NOTE: matcher_flags sets PLACEMENT_SCORE_WEIGHT = the shipped weight (0.375) LAST; it
    #: must stay there -- zeroing it would change the front-end switch digest and every graph
    #: cache entry would miss.
    FE.apply_recipe()
    #: the Stage 3/4 channel switches: this gate reads the OFF-default, equal-prior reading
    P.MATCH_SEGREGATED_CHANNELS = False
    P.MATCH_CHANNEL_DENSE_FIELD = True
    P.MATCH_CHANNEL_COLOUR_LAB = False
    P.MATCH_CHANNEL_BINDING = False
    P.MATCH_CHANNEL_BINDING_WEIGHT = 0.0
    P.MATCH_COHORT_CONTRAST = False
    P.MATCH_CHANNEL_GAMMA = 0.0
    P.MATCH_CHANNEL_NEG_DELTA = 0.08
    P.MATCH_CHANNEL_WEIGHTS = "1,1,1,1"
    P.MATCH_MULTIVIEW = False
    P.MATCH_CHANNEL_KNN_K = 12
    P.MATCH_CHANNEL_KNN_RADIUS_SCALES = 4.0
    P.MATCH_CHANNEL_BUDGET_DIVIDE = False
    #: the cell memo keys on path + dense flags + ARM TAG only, never on the graph switches,
    #: so a distinct tag per arm is what keeps a stale graph from the other arm out.
    if clear:
        FE.clear_cells()
    return {
        "phase2r": bool(phase2r),
        "arm_tag": tag,
        "MATERIAL_CLIQUE_KNN_K": int(P.MATERIAL_CLIQUE_KNN_K),
        "PLACEMENT_NODE_COLOUR": bool(P.PLACEMENT_NODE_COLOUR),
        "CHROMATIC_OPPONENT_COLOR_CONSTANCY": bool(P.CHROMATIC_OPPONENT_COLOR_CONSTANCY),
        "POLARITY_RICH_FIELD_UNIFIED": bool(P.POLARITY_RICH_FIELD_UNIFIED),
        "EDGE_SURFACE_GROUPING_POST_TIER3": bool(P.EDGE_SURFACE_GROUPING_POST_TIER3),
        "RECURRENT_GROUPING_ENABLED": bool(P.RECURRENT_GROUPING_ENABLED),
        "MATCH_OBJECTIVE": str(P.MATCH_OBJECTIVE),
        "MATCH_SEGREGATED_CHANNELS": bool(P.MATCH_SEGREGATED_CHANNELS),
    }


def _slim_terms(res: Any) -> Dict[str, Any]:
    sr = getattr(res, "scorer_record", None) or {}
    tr = sr.get("terms") or {}
    return {k: (None if v is None else float(v)) for k, v in tr.items()}


def _slim_seg(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The fusable record without the per-channel mappings (kept tiny for 192 rows)."""
    from matching import channel_graphs as CG
    fused = dict(rec.get("fused") or {})
    out_ch: Dict[str, Any] = {}
    for ch in CG.CHANNELS:
        c = rec.get("channels", {}).get(ch) or {}
        out_ch[ch] = {k: c.get(k) for k in
                      ("score", "preclip", "n_a", "n_b", "n_mapped", "direction",
                       "budget_exhausted", "rounds_used", "node_coverage", "edge_coverage",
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


def score_pair(row: Dict[str, Any]) -> Dict[str, Any]:
    """Score one DEV pair: phase2r_k6 + seg_default + the two channel ablations + shipped_k6."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    import matching.channel_graphs as CG
    import matching.joint_mcs as J
    import m58_labels as LB

    qp = LB.image_path(str(CORPUS), row["query"], view=row["query_view"])
    cp = LB.image_path(str(CORPUS), row["cand"], view=row["stored_label"])
    rec: Dict[str, Any] = {}

    # ------------------------------------------------------------ phase2r_k6 + seg + ablations
    configure(True, "m64-s4-p2r")
    t0 = time.perf_counter()
    qimg, qg, _ = FE.cell(qp, "m64-s4")
    cimg, cg, _ = FE.cell(cp, "m64-s4")
    t_graph = time.perf_counter() - t0
    a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
    qj = getattr(a, "pre_join", None) or qg.subgraph
    cj = getattr(b, "pre_join", None) or cg.subgraph
    wiring = (qj, cj) if PJ.join_on() else None

    t0 = time.perf_counter()
    res = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                      placement_images=(qimg, cimg), dense_wiring=wiring)
    rec["phase2r_k6"] = {"score": float(res.score), "score_shipped": float(res.score_shipped),
                         "n_mapped": int(len(res.mapping)), "terms": _slim_terms(res),
                         "align_s": round(time.perf_counter() - t0, 2)}

    # seg_default: the real joint_mcs path with the flag ON and the JOINED graphs wired
    P.MATCH_SEGREGATED_CHANNELS = True
    t0 = time.perf_counter()
    try:
        sres = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                           placement_images=(qimg, cimg), dense_wiring=wiring)
    finally:
        P.MATCH_SEGREGATED_CHANNELS = False
    seg_t = round(time.perf_counter() - t0, 2)
    crec = getattr(sres, "channel_record", None)
    if crec is None:
        raise RuntimeError("seg arm returned no channel_record")
    slim = _slim_seg(crec)
    slim["score"] = float(sres.score)
    slim["t_align"] = seg_t
    rec["seg"] = slim

    # the two channel ablations, on the SAME joined graphs (one partition call, reused)
    t0 = time.perf_counter()
    subs_a = CG.channel_subgraphs(qj, qg.sigs, image=qimg)
    subs_b = CG.channel_subgraphs(cj, cg.sigs, image=cimg)
    sa_nd = CG.channel_subgraphs(qj, qg.sigs, dense_field=False, image=qimg)
    sb_nd = CG.channel_subgraphs(cj, cg.sigs, dense_field=False, image=cimg)
    t_sub = time.perf_counter() - t0

    # SURFACE without DENSE_FIELD
    t0 = time.perf_counter()
    if (len(sa_nd["SURFACE"].nodes) > 0 and len(sb_nd["SURFACE"].nodes) > 0):
        r_nd = CG.align_channel_symmetric(sa_nd["SURFACE"], sb_nd["SURFACE"],
                                          qg.sigs, cg.sigs, "SURFACE",
                                          images=(qimg, cimg))
        rec["surface_nodense"] = {
            "score": r_nd.get("score"), "preclip": r_nd.get("preclip"),
            "n_a": len(sa_nd["SURFACE"].nodes), "n_b": len(sb_nd["SURFACE"].nodes),
            "n_mapped": r_nd.get("n_mapped"), "direction": r_nd.get("direction"),
            "align_s": round(time.perf_counter() - t0, 2)}
    else:
        rec["surface_nodense"] = {"score": None, "preclip": None,
                                  "n_a": len(sa_nd["SURFACE"].nodes),
                                  "n_b": len(sb_nd["SURFACE"].nodes),
                                  "n_mapped": 0, "direction": None,
                                  "align_s": round(time.perf_counter() - t0, 2)}
    # COLOUR on the raw-CIELAB kernel (the flag must be ON *before* channel_subgraphs
    # re-partitions or the grid is the kernel one: channel_subgraphs itself does not read the
    # lab flag -- only _node_grid does -- but the COLOUR subgraph's anchors matter, so rebuild)
    old_lab = bool(P.MATCH_CHANNEL_COLOUR_LAB)
    t0 = time.perf_counter()
    try:
        if (len(subs_a["COLOUR"].nodes) > 0 and len(subs_b["COLOUR"].nodes) > 0):
            P.MATCH_CHANNEL_COLOUR_LAB = True
            ca_lab = CG.channel_subgraphs(qj, qg.sigs, channels=("COLOUR",), image=qimg)
            cb_lab = CG.channel_subgraphs(cj, cg.sigs, channels=("COLOUR",), image=cimg)
            r_lab = CG.align_channel_symmetric(ca_lab["COLOUR"], cb_lab["COLOUR"],
                                               qg.sigs, cg.sigs, "COLOUR",
                                               images=(qimg, cimg))
            rec["colour_lab"] = {
                "score": r_lab.get("score"), "preclip": r_lab.get("preclip"),
                "n_a": len(ca_lab["COLOUR"].nodes), "n_b": len(cb_lab["COLOUR"].nodes),
                "n_mapped": r_lab.get("n_mapped"), "direction": r_lab.get("direction"),
                "align_s": round(time.perf_counter() - t0, 2)}
        else:
            rec["colour_lab"] = {"score": None, "preclip": None, "n_a": 0, "n_b": 0,
                                 "n_mapped": 0, "direction": None,
                                 "align_s": round(time.perf_counter() - t0, 2)}
    finally:
        P.MATCH_CHANNEL_COLOUR_LAB = old_lab
    rec["t_graph"] = round(t_graph, 2)
    rec["t_subs"] = round(t_sub, 2)
    # ------------------------------------------------------------------------------- shipped_k6
    #: configure() clears the cell memo (it is keyed by path + dense flags only, never by the
    #: graph switches), then the shipped cells are rebuilt from the DISK graph cache (the pkl
    #: keyed by pixels + switch digest + source digest, so the shipped graph is its own entry).
    configure(False, "m64-s4-ship")
    t0 = time.perf_counter()
    qimg2, qg2, _ = FE.cell(qp, "m64-s4-ship")
    cimg2, cg2, _ = FE.cell(cp, "m64-s4-ship")
    t_graph2 = time.perf_counter() - t0
    a2, b2 = PJ.places_only(qg2.subgraph), PJ.places_only(cg2.subgraph)
    qj2 = getattr(a2, "pre_join", None) or qg2.subgraph
    cj2 = getattr(b2, "pre_join", None) or cg2.subgraph
    wiring2 = (qj2, cj2) if PJ.join_on() else None
    t0 = time.perf_counter()
    res2 = J.joint_mcs(a2, b2, qg2.sigs, cg2.sigs,
                       placement_images=(qimg2, cimg2), dense_wiring=wiring2)
    rec["shipped_k6"] = {"score": float(res2.score),
                         "score_shipped": float(res2.score_shipped),
                         "n_mapped": int(len(res2.mapping)), "terms": _slim_terms(res2),
                         "t_graph": round(t_graph2, 2),
                         "align_s": round(time.perf_counter() - t0, 2)}
    return rec


# ---------------------------------------------------------------------------------------------
# worker pool
# ---------------------------------------------------------------------------------------------
def _worker_task(row: Dict[str, Any]) -> Dict[str, Any]:
    rec = dict(row)
    t0 = time.perf_counter()
    try:
        rec.update(score_pair(row))
    except Exception as exc:                                 # pragma: no cover - reported
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pair_s"] = round(time.perf_counter() - t0, 2)
    rec["pid"] = os.getpid()
    try:
        from matching import placement_frontend as _FE
        _FE.clear_cells()
    except Exception:
        pass
    return rec


# ---------------------------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------------------------
def _read() -> Dict[str, Any]:
    if not OUT.exists():
        return {"schema": SCHEMA, "rows": []}
    return json.loads(OUT.read_text(encoding="utf-8"))


def _atomic_write(obj: Dict[str, Any]) -> None:
    tmp = OUT.with_suffix(OUT.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, OUT)


def _key(r: Dict[str, Any]) -> Tuple[str, str, str]:
    return (r["query"], r["cand"], r["bin"])


def _complete(r: Dict[str, Any]) -> bool:
    return ("error" not in r and "seg" in r and "phase2r_k6" in r
            and "shipped_k6" in r and "surface_nodense" in r and "colour_lab" in r)


# ---------------------------------------------------------------------------------------------
# metrics + analysis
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


def _gap(pairs: List[Dict[str, Any]], get) -> Optional[float]:
    t = [get(r) for r in pairs if r["is_truth"]]
    i = [get(r) for r in pairs if not r["is_truth"]]
    if not t or not i or any(v is None for v in t + i):
        return None
    return float(max(t) - max(i))


def _summ_groups(rows: List[Dict[str, Any]], get) -> Dict[str, Any]:
    by_qb: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_qb[(r["query"], r["bin"])].append(r)
    out: Dict[str, Any] = {}
    for b in BINS:
        qb = {k: v for k, v in by_qb.items() if k[1] == b}
        aucs, t1s, gaps = [], [], []
        for g in qb.values():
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
        out[b] = {"auc_mean": (sum(aucs) / len(aucs)) if aucs else None,
                  "top1_rate": (sum(t1s) / len(t1s)) if t1s else None,
                  "gap_mean": (sum(gaps) / len(gaps)) if gaps else None,
                  "n_groups": len(aucs)}
    all_auc = [out[b]["auc_mean"] for b in BINS if out[b]["auc_mean"] is not None]
    out["overall"] = {"auc_mean": (sum(all_auc) / len(all_auc)) if all_auc else None,
                      "n_groups": sum(out[b]["n_groups"] for b in BINS)}
    return out


def _seg_fused_get(key: str):
    return lambda r: ((r.get("seg") or {}).get("fused") or {}).get(key)


def _seg_chan_get(ch: str, key: str):
    return lambda r: ((r.get("seg") or {}).get("channels", {}).get(ch) or {}).get(key)


def _score_with_binding(r: Dict[str, Any], eta: float) -> Optional[float]:
    f = (r.get("seg") or {}).get("fused") or {}
    s = f.get("score")
    br = (r.get("seg") or {}).get("bridge") or {}
    kappa = br.get("kappa")
    if s is None or kappa is None:
        return None
    return float(s) * ((1.0 - eta) + eta * float(kappa))


def _cohort_rescore(rows: List[Dict[str, Any]], priors: Dict[str, float]) -> Dict[Tuple[str, str, str], float]:
    from matching import channel_fusion as CF
    out: Dict[Tuple[str, str, str], float] = {}
    by_qb: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_qb[(r["query"], r["bin"])].append(r)
    for key, group in by_qb.items():
        gallery = []
        order = []
        for r in group:
            f = (r.get("seg") or {}).get("fused") or {}
            gallery.append({"utilities": dict(f.get("utilities") or {}),
                            "reliabilities": dict(f.get("reliabilities") or {}),
                            "contradiction_factor": float(f.get("contradiction_factor", 1.0)),
                            "binding_factor": float(f.get("binding_factor", 1.0))})
            order.append(_key(r))
        res = CF.cohort_score(gallery, priors)
        for k, s in zip(order, res["scores"]):
            out[k] = float(s["score"])
    return out


def _gamma_rescore(rows: List[Dict[str, Any]], gamma: float, delta: float = 0.08) -> Dict[Tuple[str, str, str], float]:
    out: Dict[Tuple[str, str, str], float] = {}
    for r in rows:
        f = (r.get("seg") or {}).get("fused") or {}
        s = f.get("score")
        if s is None:
            continue
        from matching import channel_fusion as CF
        rels = f.get("reliabilities") or {}
        pre = ((r.get("seg") or {}).get("fused_preclip")
               or f.get("preclip") or {})
        rn = (r.get("seg") or {}).get("raw_nulls") or {}
        priors = {c: 1.0 for c in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")}
        mass = 0.0
        for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"):
            if float(rels.get(ch, 0.0)) <= 0.0:
                continue
            p = pre.get(ch)
            mu = rn.get(ch)
            if p is None or mu is None:
                continue
            mass += (float(rels.get(ch, 0.0)) * float(priors.get(ch, 0.0))
                     * CF.negative_evidence(p, mu, delta=delta))
        out[_key(r)] = float(s) * math.exp(-gamma * mass)
    return out


def analyse(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from matching import channel_graphs as CG
    ok = [r for r in rows if _complete(r)]
    out: Dict[str, Any] = {"n_rows": len(rows), "n_complete": len(ok)}
    if not ok:
        return out
    arms = {
        "shipped_k6_score": lambda r: r["shipped_k6"]["score"],
        "shipped_k6_score_shipped": lambda r: r["shipped_k6"]["score_shipped"],
        "phase2r_k6_score": lambda r: r["phase2r_k6"]["score"],
        "phase2r_k6_score_shipped": lambda r: r["phase2r_k6"]["score_shipped"],
        "seg_default": lambda r: r["seg"]["fused"]["score"],
    }
    out["arms"] = {name: _summ_groups(ok, get) for name, get in arms.items()}

    # per-channel standalone + utility gap (seg arm)
    chans: Dict[str, Any] = {}
    for ch in CG.CHANNELS:
        chans[ch] = {
            "standalone": _summ_groups(ok, _seg_chan_get(ch, "score")),
            "utility": _summ_groups(ok, lambda r, c=ch: (((r.get("seg") or {}).get("fused")
                                                          or {}).get("utilities") or {}).get(c)),
        }
    out["channels"] = chans

    # ablations: SURFACE dense on vs off (from the seg record, dense on) and colour-lab
    out["ablations"] = {
        "surface_dense_on": _summ_groups(ok, _seg_chan_get("SURFACE", "score")),
        "surface_dense_off": _summ_groups(ok, lambda r: (r.get("surface_nodense") or {}).get("score")),
        "surface_nodes": {
            "mean_n_a_dense_on": _mean([(r["seg"]["channels"]["SURFACE"] or {}).get("n_a") for r in ok]),
            "mean_n_a_dense_off": _mean([(r.get("surface_nodense") or {}).get("n_a") for r in ok]),
        },
        "colour_kernel": _summ_groups(ok, _seg_chan_get("COLOUR", "score")),
        "colour_lab": _summ_groups(ok, lambda r: (r.get("colour_lab") or {}).get("score")),
    }

    # EXACT fused ablations (analytic re-fuse from the stored per-channel records)
    def _refuse(r: Dict[str, Any], replace: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
                null_override: Optional[Dict[str, float]] = None,
                raw_override: Optional[Dict[str, float]] = None) -> Optional[float]:
        """Re-fuse the stored seg pair with optional channel score/preclip replacements.

        Uses the recorded fused reliabilities and the fusion constants; this is the same
        arithmetic `fused_pair_score` ran (pair_score) so a replacement channel is fused
        exactly as the real path would fuse it.
        """
        from matching import channel_fusion as CF
        seg = r.get("seg") or {}
        f = seg.get("fused") or {}
        chans = seg.get("channels") or {}
        rels = dict(f.get("reliabilities") or {})
        if not rels:
            return None
        fk = CG.fusion_kwargs()
        nulls = CG.channel_nulls()
        raw = CG.channel_raw_nulls()
        if null_override:
            nulls.update(null_override)
        if raw_override:
            raw.update(raw_override)
        scores = {ch: float((chans.get(ch) or {}).get("score") or 0.0) for ch in CG.CHANNELS}
        pre = {ch: float((chans.get(ch) or {}).get("preclip") or 0.0) for ch in CG.CHANNELS}
        if replace:
            for ch, (sc, pc) in replace.items():
                if sc is not None:
                    scores[ch] = float(sc)
                if pc is not None:
                    pre[ch] = float(pc)
        out = CF.pair_score(scores, nulls, rels, preclip_scores=pre, raw_nulls=raw,
                            weights=CG.channel_priors(), beta=fk["beta"], lam=fk["lam"],
                            p=fk["p"], gamma=fk["gamma"],
                            eta_bind=(CG.binding_weight() if bool(getattr(__import__("parameters"), "MATCH_CHANNEL_BINDING", False)) else 0.0),
                            kappa_bind=(f.get("kappa_bind") if f.get("kappa_bind") is not None else None),
                            delta=fk["delta"])
        return float(out["score"])

    prof = CG.load_channel_null_profile()
    lab_null = prof.get("null_colour_lab")
    lab_raw = prof.get("raw_null_colour_lab")
    if isinstance(lab_null, dict):
        lab_null = lab_null.get("COLOUR")
    if isinstance(lab_raw, dict):
        lab_raw = lab_raw.get("COLOUR")
    fused_abl: Dict[str, Any] = {}
    fused_abl["seg_default_recheck"] = _summ_groups(ok, lambda r: _refuse(r))
    fused_abl["colour_lab_fused"] = _summ_groups(
        ok, lambda r: _refuse(r,
                              replace={"COLOUR": ((r.get("colour_lab") or {}).get("score"),
                                                  (r.get("colour_lab") or {}).get("preclip"))},
                              null_override=({"COLOUR": float(lab_null)} if lab_null is not None else None),
                              raw_override=({"COLOUR": float(lab_raw)} if lab_raw is not None else None)))
    fused_abl["surface_nodense_fused_whatif"] = _summ_groups(
        ok, lambda r: _refuse(r,
                              replace={"SURFACE": ((r.get("surface_nodense") or {}).get("score"),
                                                   (r.get("surface_nodense") or {}).get("preclip"))}))
    out["fused_ablations"] = fused_abl

    # BINDING sweep (analytic)
    out["binding_sweep"] = {
        ("eta_%.2f" % eta): _summ_groups(ok, lambda r, e=eta: _score_with_binding(r, e))
        for eta in (0.0, 0.1, 0.25)
    }

    # COHORT CONTRAST ablation (analytic from stored utilities/reliabilities/factors)
    priors = {c: 1.0 for c in CG.CHANNELS}
    try:
        co = _cohort_rescore(ok, priors)
        out["cohort_contrast"] = _summ_groups(ok, lambda r: co.get(_key(r)))
    except Exception as exc:                                  # pragma: no cover - reported
        out["cohort_contrast_error"] = "%s: %s" % (type(exc).__name__, exc)

    # REAL F-bin negative-evidence tail (truth vs impostor, per channel, delta=0.08)
    from matching import channel_fusion as CF
    def _neg(p: Any, mu: Any) -> Optional[float]:
        if p is None or mu is None:
            return None
        return float(CF.negative_evidence(float(p), float(mu), delta=0.08))
    tail: Dict[str, Any] = {}
    for ch in CG.CHANNELS:
        tt, ti = [], []
        for r in ok:
            if r["bin"] != "F":
                continue
            f = r["seg"]["fused"]
            p = ((r["seg"].get("fused_preclip") or {}).get(ch)
                 or (f.get("preclip") or {}).get(ch))
            mu = (r["seg"].get("raw_nulls") or {}).get(ch)
            v = _neg(p, mu)
            if v is None:
                continue
            (tt if r["is_truth"] else ti).append(v)
        tail[ch] = {"truth_mean": _mean(tt), "truth_max": (max(tt) if tt else None),
                    "truth_frac_pos": (sum(1 for x in tt if x > 0) / len(tt)) if tt else None,
                    "imp_mean": _mean(ti), "imp_max": (max(ti) if ti else None),
                    "imp_frac_pos": (sum(1 for x in ti if x > 0) / len(ti)) if ti else None,
                    "n_truth": len(tt), "n_imp": len(ti)}
    out["f_bin_negative_tail"] = tail
    # gamma sweep is reported only for reference; the decision uses the tail above
    for g in (0.5, 1.0, 2.0):
        gr = _gamma_rescore(ok, g)
        out["gamma_sweep"] = out.get("gamma_sweep", {})
        out["gamma_sweep"]["gamma_%.1f" % g] = _summ_groups(ok, lambda r, m=gr: m.get(_key(r)))
    return out


def _mean(vals: List[Any]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None]
    return (sum(xs) / len(xs)) if xs else None


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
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
        print(json.dumps(s, indent=1)[:6000])
        return 0

    data = _read()
    if data.get("rows") and data.get("plan_digest") not in (None, digest):
        raise SystemExit("stored rows belong to a different pair plan; refusing to merge")
    data["plan_digest"] = digest
    data["schema"] = SCHEMA
    data["n_unique_images"] = unique_images(rows_plan)
    data["clique_k"] = CLIQUE_K
    rows = list(data.get("rows", []))
    done = {_key(r) for r in rows if _complete(r)}
    todo = [r for r in rows_plan if _key(r) not in done]
    print("plan=%d pairs (%d unique images) todo=%d batch=%d workers=%d"
          % (len(rows_plan), data["n_unique_images"], len(todo), a.batch_size, a.workers),
          flush=True)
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
                print("  [%d/%d] %s vs %s bin=%s %.0fs %s"
                      % (i, len(batch), rec["query"], rec["cand"], rec["bin"], rec["pair_s"],
                         ("ERROR " + rec["error"]) if "error" in rec
                         else "seg=%.4f ph2r=%.4f ship=%.4f"
                              % ((rec.get("seg") or {}).get("score", 0.0),
                                 (rec.get("phase2r_k6") or {}).get("score", 0.0),
                                 (rec.get("shipped_k6") or {}).get("score", 0.0))),
                      flush=True)
    else:
        for i, r in enumerate(batch, 1):
            rec = _worker_task(r)
            rows.append(rec)
            data["rows"] = rows
            _atomic_write(data)
            print("  [%d/%d] %s vs %s bin=%s %.0fs %s"
                  % (i, len(batch), rec["query"], rec["cand"], rec["bin"], rec["pair_s"],
                     ("ERROR " + rec["error"]) if "error" in rec
                     else "seg=%.4f ph2r=%.4f ship=%.4f"
                          % ((rec.get("seg") or {}).get("score", 0.0),
                             (rec.get("phase2r_k6") or {}).get("score", 0.0),
                             (rec.get("shipped_k6") or {}).get("score", 0.0))),
                  flush=True)
    print("batch done in %.1fs; total rows=%d / %d complete=%d"
          % (time.perf_counter() - t_all, len(rows), len(rows_plan),
             sum(1 for r in rows if _complete(r))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
