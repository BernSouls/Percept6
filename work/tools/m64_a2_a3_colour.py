"""M64-A / A2+A3 -- REAL COLOUR BASELINE + DOOR RECORD.

A2: colour-histogram ranking (the bag door's quantile-binned colour Bhattacharyya,
    `matching/placement_bag.py` COLOUR arm: ab1, ab2, L1 Hellinger histograms, dot
    product) on the same query/stored views / 8 candidates of every DEV and CONFIRM
    query-bin.  Reports within-query AUC + top-1 with object-clustered CIs.
    Stage B: best-of-4 colour vs 000-000 colour.

A3: the corrected door record.  The old "87/87" was rankable-only; report
    87/96 = 0.906 @ S=8 (9 absent-truth bins counted).  Plus recall@S for
    S=8,12,16,32 from colour-bag ranking over ALL non-null objects, overall +
    per class.  Removes "the door never misses".

Reads the colour records built by `work/tools/m64_a2_colour_build.py`
(data/placement_records_m64_a2.npz) plus the M32 000-000 gallery (all 80 objects).
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

A2_NPZ = str(ROOT / "data" / "placement_records_m64_a2.npz")
M32_NPZ = str(ROOT / "data" / "placement_records_m32.npz")
EDGES = str(ROOT / "matching" / "placement_bag_edges.json")


def _load_records() -> Dict[Tuple[str, str], Dict[str, Any]]:
    """All colour records: m64_a2 (needed views) + M32 (000-000 gallery, all 80)."""
    from matching import placement_records as PR
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    # M32: 000-000 for all 80 objects (the A3 ALL-objects gallery)
    if os.path.exists(M32_NPZ):
        for k, v in PR.load_cells(M32_NPZ, ["000-000"]).items():
            out[k] = v
    # m64_a2: the 663 needed DEV/CONFIRM cells.  Skip the grid-padding empty
    # placeholders (no places / no content) so they do NOT overwrite the real
    # M32 000-000 gallery records loaded above.
    if os.path.exists(A2_NPZ):
        for k, v in PR.load_cells(A2_NPZ).items():
            if v.get("places") and any(p.get("content") for p in v["places"]):
                out[k] = v
    return out


def _colour_feat(rec: Dict[str, Any], edges: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """The COLOUR-arm feature vector of one record (ab1, ab2, L1 only)."""
    from matching import placement_bag as BAG
    f = BAG.describe(rec, edges)
    return {b: f[b] for b in ("ab1", "ab2", "L1")}


def _colour_score(qf: Dict[str, np.ndarray],
                  gf: Dict[str, np.ndarray]) -> float:
    """The door's COLOUR-arm score: mean of the three block dot products."""
    return float(np.mean([qf[b] @ gf[b] for b in ("ab1", "ab2", "L1")]))


def _obj_ci_auc(auc_by_obj: Dict[str, List[float]],
                seed: int = 1234, n: int = 20000) -> Dict[str, float]:
    """Object-clustered CI on the mean of per-object AUCs."""
    import random
    obj_means = {o: float(np.mean(v)) for o, v in auc_by_obj.items() if v}
    if not obj_means:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n_objects": 0}
    rng = random.Random(seed)
    olist = list(obj_means)
    vals = []
    for _ in range(n):
        s = rng.choices(olist, k=len(olist))
        vals.append(float(np.mean([obj_means[o] for o in s])))
    vals.sort()
    return {"mean": float(np.mean(list(obj_means.values()))),
            "lo": vals[int(0.025 * n)], "hi": vals[int(0.975 * n)],
            "n_objects": len(obj_means)}


def _top1_auc(rows_by_qb: Dict[Tuple[str, str], List[Dict]],
              key: str = "score") -> Dict[str, Any]:
    """Within-query AUC + top-1 over 8-candidate query-bins."""
    import m62_metrics as M
    aucs_by_obj: Dict[str, List[float]] = defaultdict(list)
    top1_hits = 0
    n_rankable = 0
    top1_all_hits = 0
    n_all = 0
    per_bin: Dict[str, Dict[str, Any]] = {"N": {"hits": 0, "n": 0, "aucs": []},
                                          "M": {"hits": 0, "n": 0, "aucs": []},
                                          "F": {"hits": 0, "n": 0, "aucs": []}}
    for (q, b), pairs in rows_by_qb.items():
        ps = [{"query": q, "bin": b, "cand": r["cand"],
               "is_truth": r["is_truth"], "score": r[key]} for r in pairs]
        a = M._wauc(ps, "score")
        if a is not None:
            aucs_by_obj[q].append(a)
        h, rk, h_all, n_all_g = M.top1(ps, "score")
        if rk:
            top1_hits += h
            n_rankable += 1
            per_bin[b]["hits"] += h
            per_bin[b]["n"] += 1
        top1_all_hits += h_all
        n_all += 1
        if a is not None:
            per_bin[b]["aucs"].append(a)
    ci = _obj_ci_auc(aucs_by_obj)
    per_bin_out = {}
    for b in ("N", "M", "F"):
        ba = per_bin[b]["aucs"]
        per_bin_out[b] = {
            "auc": float(np.mean(ba)) if ba else None,
            "top1": per_bin[b]["hits"], "n": per_bin[b]["n"],
            "top1_rate": per_bin[b]["hits"] / per_bin[b]["n"] if per_bin[b]["n"] else None,
        }
    return {"auc_mean": ci["mean"], "auc_lo": ci["lo"], "auc_hi": ci["hi"],
            "n_objects": ci["n_objects"],
            "top1_rankable": top1_hits, "n_rankable": n_rankable,
            "top1_rankable_rate": top1_hits / n_rankable if n_rankable else None,
            "top1_all": top1_all_hits, "n_all": n_all,
            "top1_all_rate": top1_all_hits / n_all if n_all else None,
            "per_bin": per_bin_out}


def _load_dev_confirm() -> Dict[str, List[Dict]]:
    """DEV + CONFIRM rows: query, bin, cand, is_truth, query_view, stored_label."""
    out: Dict[str, List[Dict]] = {}
    for name, path in (("DEV", "m62_m4_dev.json"), ("CONFIRM", "m62_m5_confirm.json")):
        rows = []
        for r in json.load(open(str(ROOT / "Topology" / path)))["rows"]:
            rows.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                         "is_truth": r["is_truth"], "query_view": r["query_view"],
                         "stored_label": r["stored_label"]})
        out[name] = rows
    return out


def a2_ranking(records: Dict[Tuple[str, str], Dict],
               edges: Dict[str, Any]) -> Dict[str, Any]:
    """A2: colour-bag ranking on DEV + CONFIRM 8-candidate query-bins."""
    import m62_metrics as M
    data = _load_dev_confirm()
    out: Dict[str, Any] = {}
    for pool_name, rows in data.items():
        # pre-compute colour features for every (obj, view) touched
        need_views = sorted({(r["query"], r["query_view"]) for r in rows}
                            | {(r["cand"], r["stored_label"]) for r in rows})
        feats: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
        missing = []
        for kv in need_views:
            if kv in records:
                feats[kv] = _colour_feat(records[kv], edges)
            else:
                missing.append(kv)
        if missing:
            raise RuntimeError("A2: %d records missing colour content: %r"
                               % (len(missing), missing[:5]))
        # score every (query, candidate) pair
        scored: List[Dict] = []
        for r in rows:
            qf = feats[(r["query"], r["query_view"])]
            gf = feats[(r["cand"], r["stored_label"])]
            sc = _colour_score(qf, gf)
            scored.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                           "is_truth": r["is_truth"], "score": sc})
        by_qb = M.groups(scored, 8)
        res = _top1_auc(by_qb)
        out[pool_name] = res
        print("== A2 %s colour ranking (%d rows, %d query-bins) == AUC %.4f "
              "CI [%.4f, %.4f] n_obj=%d | top-1 rankable %d/%d=%.4f ==="
              % (pool_name, len(scored), len(by_qb), res["auc_mean"],
                 res["auc_lo"], res["auc_hi"], res["n_objects"],
                 res["top1_rankable"], res["n_rankable"],
                 res["top1_rankable_rate"] or 0), flush=True)
    return out


def a2_stageb(records: Dict[Tuple[str, str], Dict],
              edges: Dict[str, Any]) -> Dict[str, Any]:
    """A2 Stage B: best-of-4 colour vs 000-000 colour (m62_m5_stageb_a.json)."""
    import m62_metrics as M
    rows = json.load(open(str(ROOT / "Topology" / "m62_m5_stageb_a.json")))["rows"]
    stored_views = ("000-000", "045-000", "066-117", "066-243")
    # colour features for every (obj, view)
    need = sorted({(r["query"], r["query_view"]) for r in rows}
                  | {(r["cand"], r["stored_view"]) for r in rows})
    feats: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    missing = []
    for kv in need:
        if kv in records:
            feats[kv] = _colour_feat(records[kv], edges)
        else:
            missing.append(kv)
    if missing:
        raise RuntimeError("A2 StageB: %d records missing: %r" % (len(missing), missing[:5]))
    # per (query, cand): colour score for each stored view
    by_qc: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)
    for r in rows:
        qf = feats[(r["query"], r["query_view"])]
        gf = feats[(r["cand"], r["stored_view"])]
        by_qc[(r["query"], r["cand"])][r["stored_view"]] = _colour_score(qf, gf)

    def _eval(scores: Dict[Tuple[str, str], float]) -> Dict[str, Any]:
        qrows = [{"query": q, "cand": c, "is_truth": q == c, "score": sc}
                 for (q, c), sc in scores.items()]
        by_q = defaultdict(list)
        for r_ in qrows:
            by_q[r_["query"]].append(r_)
        # instance-level: AUC + top-1 per query
        aucs_by_obj: Dict[str, List[float]] = defaultdict(list)
        top1_hits = 0
        n_q = 0
        for q, pairs in by_q.items():
            a = M._wauc(pairs, "score")
            if a is not None:
                aucs_by_obj[q].append(a)
            h, rk, _, _ = M.top1(pairs, "score")
            if rk:
                top1_hits += h
            n_q += 1
        ci = _obj_ci_auc(aucs_by_obj)
        return {"auc_mean": ci["mean"], "auc_lo": ci["lo"], "auc_hi": ci["hi"],
                "n_objects": ci["n_objects"],
                "top1": top1_hits, "n_queries": n_q,
                "top1_rate": top1_hits / n_q if n_q else None}

    # best-of-4: max over the 4 stored views
    best4 = {qc: max(vs.values()) for qc, vs in by_qc.items()}
    # 000-000 only
    only000 = {qc: vs["000-000"] for qc, vs in by_qc.items() if "000-000" in vs}
    ev_best4 = _eval(best4)
    ev_000 = _eval(only000)
    print("\n== A2 Stage B: best-of-4 colour vs 000-000 colour ==", flush=True)
    print("  best-of-4: AUC %.4f CI [%.4f, %.4f] n=%d | top-1 %d/%d=%.4f"
          % (ev_best4["auc_mean"], ev_best4["auc_lo"], ev_best4["auc_hi"],
             ev_best4["n_objects"], ev_best4["top1"], ev_best4["n_queries"],
             ev_best4["top1_rate"] or 0), flush=True)
    print("  000-000:   AUC %.4f CI [%.4f, %.4f] n=%d | top-1 %d/%d=%.4f"
          % (ev_000["auc_mean"], ev_000["auc_lo"], ev_000["auc_hi"],
             ev_000["n_objects"], ev_000["top1"], ev_000["n_queries"],
             ev_000["top1_rate"] or 0), flush=True)
    return {"best_of_4": ev_best4, "only_000_000": ev_000}


def a3_door_record(records: Dict[Tuple[str, str], Dict],
                   edges: Dict[str, Any]) -> Dict[str, Any]:
    """A3: corrected door record + recall@S over ALL non-null objects."""
    import m62_metrics as M
    from Topology import placement_m23_eth80 as PM
    objs = PM.all_objects()
    keys = [o["key"] for o in objs]
    cls_of = {o["key"]: o.get("cls", o["key"].split("/")[0]) for o in objs}

    # gallery: all 80 objects at 000-000 (M32 content)
    gallery_keys = [k for k in keys if (k, "000-000") in records]
    gallery_feats = {k: _colour_feat(records[(k, "000-000")], edges)
                     for k in gallery_keys}

    # CONFIRM queries: rank ALL gallery objects, recall@S
    conf = _load_dev_confirm()["CONFIRM"]
    # group by query (each query has 3 bins; rank over all objects per query)
    by_query: Dict[str, List[Dict]] = defaultdict(list)
    for r in conf:
        by_query[r["query"]].append(r)

    recall_overall: Dict[int, Dict[str, Any]] = {}
    recall_per_class: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    ranks_by_obj: Dict[str, List[int]] = defaultdict(list)

    for q, qrows in by_query.items():
        query_view = qrows[0]["query_view"]
        if (q, query_view) not in records:
            continue
        qf = _colour_feat(records[(q, query_view)], edges)
        # score against every gallery object
        scores = []
        for gk in gallery_keys:
            sc = _colour_score(qf, gallery_feats[gk])
            scores.append((gk, sc))
        # rank descending; truth = q itself
        scores.sort(key=lambda x: -x[1])
        rank_of_truth = None
        for i, (gk, _) in enumerate(scores):
            if gk == q:
                rank_of_truth = i
                break
        if rank_of_truth is None:
            continue
        ranks_by_obj[q].append(rank_of_truth)
        cl = cls_of.get(q, q.split("/")[0])
        for S in (8, 12, 16, 32):
            recall_overall.setdefault(S, {"hits": 0, "n": 0})
            recall_overall[S]["n"] += 1
            recall_overall[S]["hits"] += int(rank_of_truth < S)
            recall_per_class[cl].setdefault(S, {"hits": 0, "n": 0})
            recall_per_class[cl][S]["n"] += 1
            recall_per_class[cl][S]["hits"] += int(rank_of_truth < S)

    # the corrected 8-candidate DOOR record: 87/96 = 0.906 @ S=8.  The door is
    # the FULL bag (all arms), not the colour arm alone -- the full-door numbers
    # come from the Stage E CONFIRM analysis (m63_stagee_analysis.json): 87/87
    # rankable hits + 9 absent-truth bins counted as misses = 87/96.  The
    # colour-arm-only 8-candidate recall is kept as a SUPPLEMENTARY number,
    # clearly labelled -- it is NOT the door record.
    stagee = json.load(open(str(ROOT / "Topology" / "m63_stagee_analysis.json")))
    dr8 = stagee.get("door_recall", {}).get("8", {})
    both = stagee.get("door_recall_both_denominators", {})
    door_hits = int(dr8.get("hit", 0))
    door_rankable = int(both.get("rankable_n_qb", dr8.get("tot", 0)))
    door_all = int(both.get("all_n_qb", 0))
    absent_truth = int(both.get("absent_truth", 0))

    # supplementary: colour-arm-ONLY recall@8 over the 8-candidate CONFIRM bins
    conf_scored = []
    for r in conf:
        qf = _colour_feat(records[(r["query"], r["query_view"])], edges)
        gf = _colour_feat(records[(r["cand"], r["stored_label"])], edges)
        conf_scored.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                            "is_truth": r["is_truth"], "score": _colour_score(qf, gf)})
    by_qb = M.groups(conf_scored, 8)
    colour_arm8_hits = 0
    colour_arm8_n = 0
    colour_arm_absent = 0
    for (q, b), pairs in by_qb.items():
        has_truth = any(p["is_truth"] for p in pairs)
        if not has_truth:
            colour_arm_absent += 1
        h, rk, _, _ = M.top1(pairs, "score")
        colour_arm8_n += 1
        colour_arm8_hits += h

    out = {"door_record": {
        "hits": door_hits, "n": door_all,
        "rate": door_hits / door_all if door_all else None,
        "rankable_bins": door_rankable,
        "absent_truth_bins": absent_truth,
        "note": "87/96 = 0.906 @ S=8 -- full door (all arms); 9 absent-truth "
                "bins counted as misses (the old 87/87 was rankable-only)"},
        "door_recall_rankable": {
            "hits": door_hits, "n": door_rankable,
            "rate": door_hits / door_rankable if door_rankable else None,
            "note": "rankable-only denominator (the misleading 87/87=1.0)"},
        "colour_arm_only_8candidate_recall8": {
            "hits": colour_arm8_hits, "n": colour_arm8_n,
            "rate": colour_arm8_hits / colour_arm8_n if colour_arm8_n else None,
            "absent_truth_bins": colour_arm_absent,
            "note": "SUPPLEMENTARY: colour arm alone on 8-candidate bins -- "
                    "NOT the door record"},
        "recall_overall": {}, "recall_per_class": {}}
    for S in (8, 12, 16, 32):
        d = recall_overall[S]
        out["recall_overall"][str(S)] = {
            "hits": d["hits"], "n": d["n"],
            "rate": d["hits"] / d["n"] if d["n"] else None}
    for cl, ds in recall_per_class.items():
        out["recall_per_class"][cl] = {}
        for S, d in ds.items():
            out["recall_per_class"][cl][str(S)] = {
                "hits": d["hits"], "n": d["n"],
                "rate": d["hits"] / d["n"] if d["n"] else None}
    print("\n== A3 door record ==", flush=True)
    print("  DOOR (full bag) recall@8: %d/%d = %.4f (%d rankable, %d absent-truth "
          "bins counted as misses)"
          % (door_hits, door_all, door_hits / door_all if door_all else 0,
             door_rankable, absent_truth), flush=True)
    print("  rankable-only (old, misleading): %d/%d = %.4f"
          % (door_hits, door_rankable,
             door_hits / door_rankable if door_rankable else 0), flush=True)
    print("  SUPPLEMENTARY colour-arm-only @8: %d/%d = %.4f (NOT the door record)"
          % (colour_arm8_hits, colour_arm8_n,
             colour_arm8_hits / colour_arm8_n if colour_arm8_n else 0), flush=True)
    for S in (8, 12, 16, 32):
        d = out["recall_overall"][str(S)]
        print("  ALL-objects recall@%d: %d/%d = %.4f"
              % (S, d["hits"], d["n"], d["rate"] or 0), flush=True)
    return out


def main() -> int:
    from matching import placement_bag as BAG
    edges = json.load(open(EDGES))
    records = _load_records()
    print("A2/A3: %d colour records loaded, %d edges"
          % (len(records), edges.get("objects", 0)), flush=True)
    out: Dict[str, Any] = {}
    out["a2"] = a2_ranking(records, edges)
    out["a2_stageb"] = a2_stageb(records, edges)
    out["a3"] = a3_door_record(records, edges)
    json.dump(out, open(str(ROOT / "Topology" / "m64_a2_a3_colour.json"), "w"),
              indent=1, default=float)
    print("\nwrote Topology/m64_a2_a3_colour.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
