"""M64-C / C6 -- DIAGNOSES of the F2-F4 DEV rows (representation-change investigation).

Three independent diagnoses, each answering a question the F2-F4 measurements raised.
NO representation change is made here: every number is a decomposition of the EXISTING
representation, read from existing artifacts or from the shipped matcher path.

  stage a  CROSS-CLASS FAILURES (F3).  Two levels:
    A1  (data, no reads) -- from the existing DEV (m63_staged_dev.json) and CONFIRM
        (m63_stagee_confirm.json) rows, every query-bin where an IMPOSTOR beats the truth:
        the winning impostor, its four measured terms (node_query, node_stored, edge, place),
        the same for the truth, and the term SHARES.  Aggregated cross-class vs same-class.
    A2  (fresh, instrumented) -- for the 12 CONFIRM cross-class winners, the pair score is
        decomposed PER NODE CLASS and PER EDGE KIND by re-running the shipped structural
        alignment (node_structural_alignment / edge_structural_alignment math, verbatim) on
        the places-only graphs.  Reports which query/stored classes and which edge kinds carry
        the impostor's score mass, and what a SHAPE-AWARE rep should have rejected (the
        impostor's high-mass classes/edge-kinds the truth does not share).

  stage b  COLOUR SURVIVAL (F2 histogram).  On the M32 000-000 gallery (80 objects, colour
        content intact) the colour-histogram AUC is decomposed:
        - reproduce the full colour AUC on the DEV protocol (query 000-000 vs 8-shortlist);
        - per-BLOCK AUC (ab1 / ab2 / L1) -- which colour channel carries the discrimination;
        - per-CLASS AUC (Blob / BoundaryArc / CornerPoint) -- how much of the histogram AUC
          the representation carries from each colour-bearing class;
        - colour PRESENCE per class (fraction of places with content, mean |colour|) -- where
          colour is lost / diluted to nothing.

  stage c  VIEW QUALITY (F4).  From the Stage B rows (m62_m5_stageb_a.json, 16 queries x 8
        candidates x 4 stored views) the per-view score is decomposed into the four terms for
        truth vs impostor pairs.  Answers why 066-117 alone matches best-of-4 while 000-000 is
        near chance: which term collapses at 000-000 and survives at 066-117.

Usage:
    python work/tools/m64_c6_diagnose.py --stage a [--no-fresh]
    python work/tools/m64_c6_diagnose.py --stage b
    python work/tools/m64_c6_diagnose.py --stage c
Outputs: Topology/m64_c6_crossclass.json, Topology/m64_c6_colour.json, Topology/m64_c6_view.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))


# ----------------------------------------------------------------------------- helpers
def _free_mb() -> int:
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return 0


def _term_shares(terms: Dict[str, Optional[float]]) -> Dict[str, float]:
    """Normalise the four measured terms to shares of their sum (0.0 when all null/zero)."""
    vals = {k: (0.0 if v is None else float(v)) for k, v in terms.items()}
    tot = sum(vals.values())
    if tot <= 0.0:
        return {k: 0.0 for k in vals}
    return {k: v / tot for k, v in vals.items()}


# ============================================================================= STAGE A1
def _a1_misses() -> Dict[str, Any]:
    """Every query-bin where an impostor beats the truth, from the existing DEV/CONFIRM rows."""
    out: Dict[str, Any] = {"DEV": [], "CONFIRM": []}
    for pool, path in (("DEV", "m63_staged_dev.json"), ("CONFIRM", "m63_stagee_confirm.json")):
        rows = json.load(open(str(ROOT / "Topology" / path)))["rows"]
        by_qb: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
        for r in rows:
            arm = r.get("baseline") or {}
            sc = arm.get("score_off")
            if sc is None:
                continue
            terms = {k: arm.get(k) for k in ("node_query", "node_stored", "edge", "place")}
            by_qb[(r["query"], r["bin"])].append(
                {"cand": r["cand"], "is_truth": r["is_truth"], "score": float(sc), "terms": terms})
        misses = []
        for (q, b), ps in by_qb.items():
            if not any(p["is_truth"] for p in ps):
                continue
            ranked = sorted(ps, key=lambda p: -p["score"])
            top = ranked[0]
            if top["is_truth"]:
                continue
            truth = next(p for p in ps if p["is_truth"])
            qcls = q.split("/")[0]
            icls = top["cand"].split("/")[0]
            tcls = truth["cand"].split("/")[0]
            rec = {
                "query": q, "bin": b,
                "impostor": top["cand"], "truth": truth["cand"],
                "cross_class": icls != qcls,
                "impostor_score": top["score"], "truth_score": truth["score"],
                "impostor_terms": top["terms"], "truth_terms": truth["terms"],
                "impostor_shares": _term_shares(top["terms"]),
                "truth_shares": _term_shares(truth["terms"]),
            }
            misses.append(rec)
        out[pool] = misses
        n_cross = sum(1 for m in misses if m["cross_class"])
        print("  A1 %s: %d misses (%d cross-class, %d same-class)"
              % (pool, len(misses), n_cross, len(misses) - n_cross), flush=True)
    return out


def _a1_aggregate(misses: List[Dict]) -> Dict[str, Any]:
    """Mean term shares for impostor vs truth, split cross-class / same-class."""
    def _mean_shares(group):
        if not group:
            return {}
        keys = ("node_query", "node_stored", "edge", "place")
        acc = {k: 0.0 for k in keys}
        for m in group:
            for k in keys:
                acc[k] += m["impostor_shares"][k]
        return {k: v / len(group) for k, v in acc.items()}
    cross = [m for m in misses if m["cross_class"]]
    same = [m for m in misses if not m["cross_class"]]
    return {
        "n": len(misses), "n_cross": len(cross), "n_same": len(same),
        "impostor_mean_shares_cross": _mean_shares(cross),
        "impostor_mean_shares_same": _mean_shares(same),
        "truth_mean_shares_cross": _mean_shares([{**m, "impostor_shares": m["truth_shares"]} for m in cross]),
        "truth_mean_shares_same": _mean_shares([{**m, "impostor_shares": m["truth_shares"]} for m in same]),
    }


# ============================================================================= STAGE A2
def _real_decomp(a, b, sigs_a, sigs_b, mapping: Dict[int, int]) -> Dict[str, Any]:
    """Per-class node credit + per-kind edge credit from the REAL matcher's own functions.

    Runs the shipped matcher's credit arithmetic (objective.py: node_similarity_grid,
    corrected_grid, node_null_levels, edge_chance_levels, corrected_credit, edge_pair_credit)
    over the mapping the real `joint_mcs` produced, GROUPED by lens class and edge type.  The
    math is the shipped matcher's -- nothing is re-derived, only attributed.  `a`/`b` are the
    EXACT graphs the aligner used (the places-only view), so the credit matches the shipped
    terms.  This replaces the earlier structural_similarity.py replication, which measured an
    uncalibrated topo_align (~0.013) that is NOT the shipped edge term (0.12-0.24).
    """
    import numpy as np
    from matching import objective as OB
    from matching.objective import (node_similarity_grid, corrected_grid, node_null_levels,
                                    edge_chance_levels, chargeable_types, corrected_credit,
                                    _edge_type_key)
    from matching.joint_mcs import edge_key, edge_pair_credit
    from core.types import UNDIRECTED_EDGE_TYPES
    from parameters import EPSILON

    na = sorted(int(n) for n in a.nodes)
    nb = sorted(int(n) for n in b.nodes)
    ka = [(sigs_a.get(n) or (None,))[0] for n in na]
    kb = [(sigs_b.get(n) or (None,))[0] for n in nb]
    grid = node_similarity_grid(na, nb, sigs_a, sigs_b)
    node_chance = node_null_levels(ka, kb)
    edge_chance = edge_chance_levels(a, b)
    cc = corrected_grid(grid, ka, kb, node_chance)
    ia = {n: i for i, n in enumerate(na)}
    ib = {n: j for j, n in enumerate(nb)}

    # ---- per-class node credit (the corrected-grid value of each kept pair, by lens class) --
    per_class: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"credit": 0.0, "count": 0})
    node_credit_total = 0.0
    for u, v in mapping.items():
        u, v = int(u), int(v)
        if u in ia and v in ib:
            c = float(cc[ia[u], ib[v]])
            if c > 0.0:
                lt = (sigs_a.get(u) or (None,))[0]
                per_class[lt]["credit"] += c
                per_class[lt]["count"] += 1
                node_credit_total += c

    # ---- per-kind edge credit (replicates edge_credit_and_mass, grouped by edge type) -------
    charge = chargeable_types(edge_chance)
    b_und = {(min(x, y), max(x, y), et) for x, y, et in b.edges if et in UNDIRECTED_EDGE_TYPES}
    b_dir = {(x, y, et) for x, y, et in b.edges if et not in UNDIRECTED_EDGE_TYPES}
    per_kind: Dict[Any, Dict[str, Any]] = defaultdict(
        lambda: {"credit": 0.0, "raw": 0.0, "n_preserved": 0, "n_a": 0})
    edge_credit_total = 0.0
    raw_total = 0.0
    n_preserved = 0
    incomparable = 0
    n_presence_only = 0
    for x, y, et in sorted(a.edges, key=edge_key):
        u, v = mapping.get(x), mapping.get(y)
        if u is None or v is None:
            continue
        if et in UNDIRECTED_EDGE_TYPES:
            target = (min(u, v), max(u, v), et)
            present = target in b_und
        else:
            target = (u, v, et)
            present = target in b_dir
        if not present:
            continue
        k = _edge_type_key(et)
        per_kind[k]["n_a"] += 1
        if k not in charge:
            n_presence_only += 1
            continue
        raw = edge_pair_credit(a, b, x, y, u, v, et)
        if raw is None:
            incomparable += 1
            continue
        n_preserved += 1
        credit = corrected_credit(float(raw), edge_chance.get(k))
        per_kind[k]["credit"] += credit
        per_kind[k]["raw"] += float(raw)
        per_kind[k]["n_preserved"] += 1
        edge_credit_total += credit
        raw_total += float(raw)
    mass_a = sum(1 for e in a.edges if _edge_type_key(e[2]) in charge) - incomparable
    mass_b = sum(1 for e in b.edges if _edge_type_key(e[2]) in charge) - incomparable

    node_share = {lt: d["credit"] / (node_credit_total + EPSILON) for lt, d in per_class.items()}
    edge_share = {str(k): d["credit"] / (edge_credit_total + EPSILON)
                  for k, d in per_kind.items() if d["credit"] > 0.0}
    return {
        "node_credit_total": node_credit_total,
        "edge_credit_total": edge_credit_total,
        "edge_raw_total": raw_total,
        "edge_mass_a": max(0, int(mass_a)), "edge_mass_b": max(0, int(mass_b)),
        "n_preserved": n_preserved, "n_incomparable": incomparable,
        "n_presence_only": n_presence_only,
        # JSON-safe keys: per_class is keyed by lens class (may be None when a
        # node carries no signature) and per_kind by the edge-type key (a tuple
        # from _edge_type_key).  Both are stringified so the record serializes.
        "per_class": {str(lt): {**d, "share": node_share[lt]} for lt, d in per_class.items()},
        "per_kind": {str(k): {**d, "share": edge_share.get(k, 0.0)} for k, d in per_kind.items()},
    }


def _cross_class_pairs() -> List[Dict]:
    """The 12 CONFIRM cross-class winners with their resolved image paths."""
    import m58_labels as LB
    d = json.load(open(str(ROOT / "Topology" / "m63_stagee_confirm.json")))
    rows = d["rows"]
    by_qb: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in rows:
        arm = r.get("baseline") or {}
        sc = arm.get("score_off")
        if sc is None:
            continue
        by_qb[(r["query"], r["bin"])].append(
            {"cand": r["cand"], "is_truth": r["is_truth"], "score": float(sc),
             "qv": r.get("query_view"), "sl": r.get("stored_label")})
    pairs = []
    for (q, b), ps in by_qb.items():
        if not any(p["is_truth"] for p in ps):
            continue
        ranked = sorted(ps, key=lambda p: -p["score"])
        top = ranked[0]
        if top["is_truth"]:
            continue
        truth = next(p for p in ps if p["is_truth"])
        if top["cand"].split("/")[0] == q.split("/")[0]:
            continue  # same-class winner: not the F3 cross-class target
        qp = LB.image_path(ROOT / "data" / "ETH-80-master", q, view=top["qv"])
        ip = LB.image_path(ROOT / "data" / "ETH-80-master", top["cand"], view=top["sl"])
        tp = LB.image_path(ROOT / "data" / "ETH-80-master", truth["cand"], view=top["sl"])
        pairs.append({"query": q, "bin": b, "impostor": top["cand"], "truth": truth["cand"],
                      "impostor_score": top["score"], "truth_score": truth["score"],
                      "q_view": top["qv"], "stored_view": top["sl"],
                      "q_path": str(qp), "impostor_path": str(ip), "truth_path": str(tp)})
    return pairs


def _a2_fresh(pairs: List[Dict]) -> List[Dict]:
    """Real-matcher per-class / per-kind decomposition for the cross-class winners.

    Runs the SHIPPED matcher path (joint_mcs with the chance_corrected objective + dense
    wiring, exactly as m58_scorer.score_pair does) so the node_query / node_stored / edge /
    place terms match Topology/m63_stagee_confirm.json, then attributes the node credit per
    lens class and the edge credit per edge kind via _real_decomp (the matcher's own
    functions, grouped).
    """
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    guard.activate()
    # activate() rebuilds sys.path and drops work/tools; re-add it so m58_scorer (a work/tools
    # module) is importable.  matching.* is on the ROOT path activate() provides.
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs

    out = []
    for idx, pr in enumerate(pairs, 1):
        rec = {k: pr[k] for k in ("query", "bin", "impostor", "truth",
                                  "impostor_score", "truth_score", "q_view", "stored_view")}
        for role, path in (("impostor", pr["impostor_path"]), ("truth", pr["truth_path"])):
            try:
                # the REAL matcher path, EXACTLY as M62Harness.score_pair: the aligner works on
                # the PLACES-ONLY view; the place channel gets the JOINED graphs as dense wiring;
                # FE.MATCHER_FLAGS are applied so the alignment (and thus the terms) match
                # Topology/m63_stagee_confirm.json.  MATCH_OBJECTIVE defaults to chance_corrected.
                saved = {n: getattr(P, n, None) for n in
                         ("MATCH_CORRESPONDENCE", "MATCH_CORRESPONDENCE_CHARGE",
                          "PLACEMENT_SCORE_EVIDENCE", "PLACEMENT_SCORE_WEIGHT",
                          "PLACEMENT_MATCHER_ENABLED", "PLACEMENT_MATCHER_STRICT",
                          "MATCH_KEEP_DISTINCT", "MATCH_DISTINCT_MARGIN_UNITS",
                          "MATCH_DISTINCT_SPREAD_FLOOR", "MATERIAL_CLIQUE_KNN_K",
                          "MATERIAL_DIVERGENCE_FLOOR")}
                P.MATCH_CORRESPONDENCE = True
                P.MATCH_CORRESPONDENCE_CHARGE = "off"
                P.PLACEMENT_SCORE_EVIDENCE = True
                P.PLACEMENT_SCORE_WEIGHT = 0.0
                P.MATERIAL_CLIQUE_KNN_K = 0
                from matching.placement_bundle import shipped_weight
                for k, v in FE.matcher_flags(float(shipped_weight())).items():
                    setattr(P, k, v)
                try:
                    FE.apply_recipe()
                    FE.clear_cells()
                    qi, qg, _ = FE.cell(pr["q_path"], "c6a")
                    ci, cg, _ = FE.cell(path, "c6a")
                    a = PJ.places_only(qg.subgraph)
                    b = PJ.places_only(cg.subgraph)
                    wiring = None
                    if PJ.field_on() and PJ.join_on():
                        qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
                        cj = getattr(PJ.places_only(cg.subgraph), "pre_join", None) or cg.subgraph
                        wiring = (qj, cj)
                    res = joint_mcs(a, b, qg.sigs, cg.sigs,
                                    placement_images=(qi, ci), dense_wiring=wiring)
                    recr = getattr(res, "scorer_record", None) or {}
                    terms = recr.get("terms", {})
                    mapping = recr.get("node", {}).get("mapping", {})
                    edge_info = recr.get("edge", {})
                    dec = _real_decomp(a, b, qg.sigs, cg.sigs, mapping)
                    rec[role + "_terms"] = {k: (None if v is None else float(v))
                                            for k, v in terms.items()}
                    rec[role + "_score_shipped"] = float(getattr(res, "score_shipped", 0.0))
                    rec[role + "_decomp"] = dec
                    rec[role + "_edge_info"] = {
                        "credit": edge_info.get("credit"), "raw_credit": edge_info.get("raw_credit"),
                        "mass_a": edge_info.get("mass_a"), "mass_b": edge_info.get("mass_b"),
                        "n_preserved": edge_info.get("n_preserved")}
                    if role == "impostor":
                        rec["_imp_classes"] = {lt: d["credit"] for lt, d in dec["per_class"].items()}
                    else:
                        rec["_tru_classes"] = {lt: d["credit"] for lt, d in dec["per_class"].items()}
                finally:
                    for n, v in saved.items():
                        if v is not None:
                            setattr(P, n, v)
                    try:
                        FE.clear_cells()
                    except Exception:
                        pass
            except Exception as e:  # noqa: BLE001
                rec[role + "_error"] = "%s: %s" % (type(e).__name__, e)
        # what a shape-aware rep should have rejected: impostor node credit on classes the
        # truth does not carry (truth credit near zero), plus the impostor's dominant edge kinds.
        imp_c = rec.get("_imp_classes", {})
        tru_c = rec.get("_tru_classes", {})
        reject = []
        for lt, credit in sorted(imp_c.items(), key=lambda x: -x[1]):
            tcredit = tru_c.get(lt, 0.0)
            if credit > 0.0 and tcredit < 0.5 * credit:
                reject.append({"class": lt, "impostor_credit": round(credit, 5),
                               "truth_credit": round(tcredit, 5),
                               "reason": "impostor node credit not matched by truth"})
        imp_edge = rec.get("impostor_decomp", {}).get("per_kind", {})
        top_edge = sorted(imp_edge.items(), key=lambda x: -x[1]["credit"])[:4]
        rec["shape_aware_reject"] = reject
        rec["impostor_top_edge_kinds"] = [
            {"kind": str(k), "credit": round(v["credit"], 5), "raw": round(v["raw"], 5),
             "n_preserved": v["n_preserved"], "n_a": v["n_a"], "share": round(v["share"], 4)}
            for k, v in top_edge]
        # node-credit similarity between impostor and truth (the discriminative power of nodes)
        common = set(imp_c) & set(tru_c)
        if common:
            diffs = [abs(imp_c[lt] - tru_c[lt]) for lt in common]
            rec["node_credit_mean_abs_diff"] = round(sum(diffs) / len(diffs), 6)
            rec["node_credit_max_diff"] = round(max(diffs), 6)
        rec.pop("_imp_classes", None)
        rec.pop("_tru_classes", None)
        out.append(rec)
        it = rec.get("impostor_terms", {})
        print("  A2 [%d/%d] %s/%s impostor=%s: node_q=%.4f node_s=%.4f edge=%.4f place=%s  "
              "edgeCredit=%.3f reject=%d"
              % (idx, len(pairs), rec["query"], rec["bin"], rec["impostor"],
                 it.get("node_query", float("nan")), it.get("node_stored", float("nan")),
                 it.get("edge", float("nan")),
                 ("%.4f" % it["place"]) if it.get("place") is not None else "-",
                 rec.get("impostor_decomp", {}).get("edge_credit_total", float("nan")),
                 len(reject)), flush=True)
    return out


def stage_a(fresh: bool) -> Dict[str, Any]:
    print("== C6 STAGE A: cross-class failures ==", flush=True)
    t0 = time.time()
    a1 = _a1_misses()
    out: Dict[str, Any] = {
        "a1": {"DEV": a1["DEV"], "CONFIRM": a1["CONFIRM"],
               "DEV_agg": _a1_aggregate(a1["DEV"]),
               "CONFIRM_agg": _a1_aggregate(a1["CONFIRM"])},
    }
    if fresh:
        pairs = _cross_class_pairs()
        print("  A2: %d cross-class CONFIRM pairs, instrumented (2 graph builds each)"
              % len(pairs), flush=True)
        print("  projected ~%.1f min at ~40 s/pair; free memory %d MB"
              % (len(pairs) * 2 * 40 / 60.0, _free_mb()), flush=True)
        out["a2"] = _a2_fresh(pairs)
    out["sec"] = round(time.time() - t0, 1)
    (ROOT / "Topology" / "m64_c6_crossclass.json").write_text(json.dumps(out, indent=1, default=str))
    print("wrote Topology/m64_c6_crossclass.json in %.0f s" % out["sec"])
    return out


# ============================================================================= STAGE B
M32_VIEWS = ("000-000", "022-000", "035-045", "045-180")
QUERY_VIEWS = ("022-000", "035-045", "045-180")  # cross-view: gallery always 000-000


def _load_m32_colour() -> Dict[Tuple[str, str], Dict]:
    from matching import placement_records as PR
    recs = PR.load_cells(str(ROOT / "data" / "placement_records_m32.npz"), list(M32_VIEWS))
    return recs


def _colour_blocks(rec, edges) -> Dict[str, Any]:
    """The colour feature vectors (ab1, ab2, L1) AND the per-class colour content."""
    import numpy as np
    from matching import placement_bag as BAG
    feats = BAG.describe(rec, edges)
    col = {b: feats[b] for b in ("ab1", "ab2", "L1")}
    # per-class colour content: re-read the places' content grouped by lens
    from matching.placement_bag import _content, _keys
    C = _content(rec)
    lens, _ = _keys(rec)
    per_class = {}
    for lt in sorted(set(int(x) for x in lens)):
        m = lens == lt
        if m.any():
            per_class[lt] = C[m]
    return {"blocks": col, "per_class_content": per_class, "lens_names": None}


def _colour_auc(score_fn, rows) -> float:
    import m62_metrics as M
    aucs = []
    for (q, b), ps in rows.items():
        ps_s = [{"score": score_fn(q, c), "is_truth": t} for c, t in ps]
        a = M._wauc(ps_s, "score")
        if a is not None:
            aucs.append(a)
    return float(sum(aucs) / len(aucs)) if aucs else float("nan")


def stage_b() -> Dict[str, Any]:
    print("== C6 STAGE B: colour survival (M32 cross-view, gallery 000-000) ==", flush=True)
    t0 = time.time()
    import numpy as np
    import m58_labels as LB
    from matching import placement_bag as BAG

    edges = BAG.load_edges()
    recs = _load_m32_colour()
    lens_names = {}
    try:
        from matching.placement_bag import LENSES
        lens_names = {i: n for i, n in enumerate(LENSES)}
    except Exception:
        pass

    queries = LB.split_queries("dev")
    # DEV protocol: each query at a cross-view, candidates (8-shortlist) at 000-000.
    # The truth is the query object itself read at the gallery view 000-000 -- a DIFFERENT
    # image from the query, so no self-match (the trap that made the 000-000 query AUC 1.0).
    rows: Dict[Tuple[str, str], List[Tuple[str, bool]]] = {}
    for q in queries:
        for c in LB.shortlist(q, 8):
            rows.setdefault((q, "N"), []).append((c, c == q))

    feats = {}
    per_class_content = {}
    for k, rec in recs.items():
        if not rec.get("places"):
            continue
        f = _colour_blocks(rec, edges)
        feats[k] = f["blocks"]
        per_class_content[k] = f["per_class_content"]

    def score_full(qv):
        def fn(q, c):
            qf, cf = feats[(q, qv)], feats[(c, "000-000")]
            return float(np.mean([qf[b] @ cf[b] for b in ("ab1", "ab2", "L1")]))
        return fn

    def score_block(qv, bk):
        def fn(q, c):
            qf, cf = feats[(q, qv)], feats[(c, "000-000")]
            return float(qf[bk] @ cf[bk])
        return fn

    out: Dict[str, Any] = {
        "protocol": "DEV 16 queries at cross-view {022,035,045} vs 8-shortlist at 000-000 (M32 gallery)",
        "note": "cross-view: query and gallery are different images, so the truth is never a self-match"}
    out["per_query_view"] = {}
    for qv in QUERY_VIEWS:
        gap = LB.view_gap("000-000", qv)
        vout: Dict[str, Any] = {"gap_deg": gap}
        vout["full_auc"] = _colour_auc(score_full(qv), rows)
        vout["per_block_auc"] = {bk: _colour_auc(score_block(qv, bk), rows) for bk in ("ab1", "ab2", "L1")}
        print("  query %s (gap %.0f): full %.4f  ab1 %.4f ab2 %.4f L1 %.4f"
              % (qv, gap, vout["full_auc"], vout["per_block_auc"]["ab1"],
                 vout["per_block_auc"]["ab2"], vout["per_block_auc"]["L1"]), flush=True)

        # per-class AUC: colour histogram built from ONLY one lens class's places, using the
        # SAME full-pool edges, for both the query view and the gallery view.
        vout["per_class_auc"] = {}
        all_lidx = sorted(set().union(*[set(v.keys()) for v in per_class_content.values()]))
        for lidx in all_lidx:
            name = lens_names.get(lidx, str(lidx))

            def make_class_feats(view):
                cf = {}
                for obj in set([q for q, _ in rows] + [c for ps in rows.values() for c, _ in ps]):
                    pc = per_class_content.get((obj, view), {})
                    if lidx not in pc or len(pc[lidx]) == 0:
                        cf[obj] = {b: np.zeros(BAG.BLOCKS[b]) for b in ("ab1", "ab2", "L1")}
                        continue
                    arr = np.asarray(pc[lidx], dtype=float)
                    q = edges["q"]
                    eb1 = q.get("ab1_b") or q["ab"][0]
                    eb2 = q.get("ab2_b") or q["ab"][1]
                    cf[obj] = {
                        "ab1": BAG._hellinger(BAG._h2d(arr[:, 1], arr[:, 2], q["ab"][0], eb1)),
                        "ab2": BAG._hellinger(BAG._h2d(arr[:, 4], arr[:, 5], q["ab"][1], eb2)),
                        "L1": BAG._hellinger(BAG._hist(arr[:, 0], q["L1"])),
                    }
                return cf
            cq = make_class_feats(qv)
            cg = make_class_feats("000-000")

            def score_class(q, c):
                qf, cf = cq[q], cg[c]
                return float(np.mean([qf[b] @ cf[b] for b in ("ab1", "ab2", "L1")]))
            vout["per_class_auc"][name] = _colour_auc(score_class, rows)
        print("    per-class: " + "  ".join(
            "%s %.3f" % (n, a) for n, a in vout["per_class_auc"].items()), flush=True)
        out["per_query_view"][qv] = vout

    # colour presence per class (gallery 000-000): where colour is lost / diluted to nothing.
    out["per_class_presence"] = {}
    for lidx in sorted(set().union(*[set(v.keys()) for v in per_class_content.values()])):
        name = lens_names.get(lidx, str(lidx))
        mags = []
        for k, pc in per_class_content.items():
            if k[1] == "000-000" and lidx in pc and len(pc[lidx]):
                arr = np.asarray(pc[lidx], dtype=float)
                mags.append(float(np.mean(np.linalg.norm(arr, axis=1))))
        out["per_class_presence"][name] = {
            "fraction_with_colour": 1.0 if mags else 0.0,
            "mean_colour_magnitude": float(np.mean(mags)) if mags else 0.0,
        }
    print("  presence: " + "  ".join(
        "%s %.3f" % (n, d["mean_colour_magnitude"]) for n, d in out["per_class_presence"].items()),
        flush=True)

    out["sec"] = round(time.time() - t0, 1)
    (ROOT / "Topology" / "m64_c6_colour.json").write_text(json.dumps(out, indent=1))
    print("wrote Topology/m64_c6_colour.json in %.0f s" % out["sec"])
    return out


# ============================================================================= STAGE C
def stage_c() -> Dict[str, Any]:
    print("== C6 STAGE C: view quality (Stage B per-view decomposition) ==", flush=True)
    t0 = time.time()
    rows = json.load(open(str(ROOT / "Topology" / "m62_m5_stageb_a.json")))["rows"]
    views = ("000-000", "045-000", "066-117", "066-243")
    by_view: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        by_view[r["stored_view"]].append(r)

    out: Dict[str, Any] = {"views": list(views)}
    for v in views:
        rs = by_view.get(v, [])
        truth_terms = defaultdict(list)
        imp_terms = defaultdict(list)
        truth_scores, imp_scores = [], []
        for r in rs:
            for key, tgt in (("node_query", truth_terms), ("node_stored", truth_terms),
                             ("edge", truth_terms), ("place", truth_terms)):
                pass
            if r["is_truth"]:
                for key in ("node_query", "node_stored", "edge", "place"):
                    val = r.get(key)
                    if val is not None:
                        truth_terms[key].append(float(val))
                truth_scores.append(float(r["score"]))
            else:
                for key in ("node_query", "node_stored", "edge", "place"):
                    val = r.get(key)
                    if val is not None:
                        imp_terms[key].append(float(val))
                imp_scores.append(float(r["score"]))

        def _mean(d):
            return {k: (float(sum(v) / len(v)) if v else None) for k, v in d.items()}
        out[v] = {
            "n_pairs": len(rs), "n_truth": len(truth_scores), "n_imp": len(imp_scores),
            "truth_score_mean": float(sum(truth_scores) / len(truth_scores)) if truth_scores else None,
            "imp_score_mean": float(sum(imp_scores) / len(imp_scores)) if imp_scores else None,
            "truth_terms_mean": _mean(truth_terms),
            "imp_terms_mean": _mean(imp_terms),
        }
        gap = (out[v]["truth_score_mean"] or 0.0) - (out[v]["imp_score_mean"] or 0.0)
        out[v]["truth_minus_imp"] = gap
        print("  %-8s truth %.4f  imp %.4f  gap %+.4f   terms(truth) %s"
              % (v, out[v]["truth_score_mean"] or -1, out[v]["imp_score_mean"] or -1, gap,
                 {k: round(x, 3) if x is not None else None for k, x in out[v]["truth_terms_mean"].items()}),
              flush=True)

    # the 066-117 vs 000-000 contrast: which term collapses at 000-000
    contrast = {}
    for key in ("node_query", "node_stored", "edge", "place"):
        t000 = out["000-000"]["truth_terms_mean"].get(key)
        t066 = out["066-117"]["truth_terms_mean"].get(key)
        i000 = out["000-000"]["imp_terms_mean"].get(key)
        i066 = out["066-117"]["imp_terms_mean"].get(key)
        contrast[key] = {"truth_000": t000, "truth_066": t066, "imp_000": i000, "imp_066": i066,
                         "gap_000": (t000 - i000) if (t000 is not None and i000 is not None) else None,
                         "gap_066": (t066 - i066) if (t066 is not None and i066 is not None) else None}
    out["contrast_066_vs_000"] = contrast
    out["sec"] = round(time.time() - t0, 1)
    (ROOT / "Topology" / "m64_c6_view.json").write_text(json.dumps(out, indent=1))
    print("wrote Topology/m64_c6_view.json in %.0f s" % out["sec"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("a", "b", "c"))
    ap.add_argument("--no-fresh", action="store_true",
                    help="stage a: skip the instrumented per-class runs (A1 data only)")
    a = ap.parse_args()
    if a.stage == "a":
        stage_a(fresh=not a.no_fresh)
    elif a.stage == "b":
        stage_b()
    else:
        stage_c()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
