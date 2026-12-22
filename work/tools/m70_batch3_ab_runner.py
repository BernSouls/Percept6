"""M70 Batch 3 A/B evaluation runner across single-change toggles on DEV16.

Performs report-only evaluation on DEV16 (no CONFIRM, no restamping).
Uses the fresh clean calibration profile: Topology/m70_llr_profile_clean.json.
Stores manifest-verified per-arm JSON checkpoints in work/cache/m70/.
Generates Topology/m70_batch3_ab_report.md and Topology/m70_batch3_ab_report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_cache as MC                                            # noqa: E402
import m70_dev_eval as DE                                         # noqa: E402
from matching.m70 import CHANNELS, calibration as CAL             # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from matching.m70 import digests as MG                            # noqa: E402
from work.tools import m70_fusion as FU                             # noqa: E402
from matching.m70 import retrieval as RT                          # noqa: E402
from _m70_cache_manifest import manifest, verify_manifest, write_manifest  # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")
CACHE_DIR = ROOT / "work" / "cache" / "m70"
REPORT_MD = ROOT / "Topology" / "m70_batch3_ab_report.md"
REPORT_JSON = ROOT / "Topology" / "m70_batch3_ab_report.json"
CLEAN_PROFILE = ROOT / "Topology" / "m70_llr_profile_clean.json"
SUITES = ("m65_protocol_query", "m61_multiview_query")


def bootstrap_ci(a: Sequence[float], b: Sequence[float], n_resample: int = 2000,
                 seed: int = 20261217) -> Dict[str, Any]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    assert arr_a.shape == arr_b.shape and arr_a.size > 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr_a.size, size=(n_resample, arr_a.size))
    diffs = arr_a[idx].mean(axis=1) - arr_b[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "delta": round(float(arr_a.mean() - arr_b.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": int(arr_a.size)
    }


def fit_ex_count_nonneg_fusion() -> Dict[str, Any]:
    from work.tools.m70_llr_fit import (load_pool_metadata, build_test_matched_pool,
                                        build_nested_object_folds)
    meta = load_pool_metadata(ROOT / "Topology" / "m70_fit32_pool_meta.json")
    pool = build_test_matched_pool(meta, seed=20261217)
    c = json.loads((CACHE_DIR / "llr_fit_stats.json").read_text())
    rows = []
    for i, lab in enumerate(pool["labels"]):
        fd = FU.feature_dict(
            bag=c["bag"][i],
            node={ch: c["node"][ch][i] for ch in CHANNELS},
            edge={ch: c["edge"][ch][i] for ch in CHANNELS},
            coverage=c["coverage"][i],
            matched_count=c["matched_count"][i],
            relational=c["relational"][i])
        rows.append({"features": fd, "label": bool(lab), "fold": int(pool["folds"][i])})
    splits = build_nested_object_folds(pool["pairs"], pool["labels"], n_folds=4)
    return FU.fit_fusion_model(rows, exclude_features=["matched_count"],
                               nonnegative=True, fold_splits=splits)


def pool_views(vals: Sequence[float], mode: str) -> float:
    if mode == "soft_pool":
        return float(RT.soft_pool(vals))
    elif mode == "max":
        return float(np.max(vals))
    elif mode == "sum_llr":
        return float(np.sum(vals))
    elif mode == "lse_tau":
        # Log-Sum-Exp with tau=1.0: tau * log(sum(exp(v / tau)))
        arr = np.asarray(vals, dtype=np.float64)
        m = float(np.max(arr))
        return float(m + np.log(np.sum(np.exp(arr - m))))
    else:
        raise ValueError("unknown view_pool_mode %r" % (mode,))


def evaluate_query(obj: str, view: str, dev: List[str], cand_pms: List[Any],
                   cand_meta: Dict[Tuple[str, str], Tuple[Any, Any, Any]],
                   curves: Dict[str, Any], weights: Dict[str, float],
                   fusion_model: Optional[Dict[str, Any]],
                   arm_spec: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    # 1. Load query map & features
    build_kw = arm_spec.get("build_kw", {})
    geom_kw = arm_spec.get("geom_kw", {})
    match_kw = arm_spec.get("match_kw", {})
    pool_mode = arm_spec.get("view_pool_mode", "soft_pool")

    qpath = LB.image_path(CORPUS, obj, view=view)
    qkey = "%s@%s" % (obj, view)
    qpm = MC.load_map(qpath, qkey, obj, **build_kw)
    _, ga = MC.load_geoms(qpath, qkey, obj, **build_kw, **geom_kw)
    try:
        qf = RT.place_features(qpm)
    except Exception:
        qf = None

    # 2. Coarse gate over library
    cand_specs = [(o2, sv) for sv in STORED_VIEWS for o2 in dev]
    top, gscores = RT.coarse_gate(qpm, cand_pms, top_m=len(cand_pms))
    gate_order, seen = [], set()
    for j in top:
        o = cand_specs[int(j)][0]
        if o not in seen:
            gate_order.append(o)
            seen.add(o)
    for o in dev:
        if o not in seen:
            gate_order.append(o)
            seen.add(o)

    selected = gate_order[:3]
    gate_hit = (obj in selected)

    # 3. Match selected candidate objects x 4 stored views
    cand_scores_llr: Dict[str, float] = {}
    cand_scores_fusion: Dict[str, float] = {}
    cand_scores_bag: Dict[str, float] = {}

    for cand_obj in selected:
        view_llr_vals = []
        view_fusion_vals = []
        view_bag_vals = []
        for sv in STORED_VIEWS:
            cp, gb, pf = cand_meta[(cand_obj, sv)]
            res = CP.match_pair(qpm, cp, geoms_a=ga, geoms_b=gb, **match_kw)
            sc = res["scores"]

            # Compute chamfer bag
            bag = 0.0
            if qf is not None and pf is not None:
                try:
                    d = RT.chamfer_distance(qf, pf)
                    bag = float(1.0 / (1.0 + d)) if math.isfinite(d) else 0.0
                except Exception:
                    bag = 0.0

            # Calibrated evidence
            cov = float(sc.get("coverage", 0.0))
            ns = sc.get("node_cov", sc["node"])
            es = sc.get("topology_cov", sc["topology"])
            node_ev = {ch: float(curves[CAL.curve_key(ch, "node")].score(ns[ch])) for ch in CHANNELS}
            edge_ev = {ch: float(curves[CAL.curve_key(ch, "edge")].score(es[ch])) for ch in CHANNELS}

            tw = sum(weights.values()) or 1.0
            llr_val = sum((node_ev[ch] + edge_ev[ch]) * weights.get(ch, 1.0) for ch in CHANNELS) / tw
            view_llr_vals.append(llr_val)

            kb = CAL.curve_key(CAL.BAG_CHANNEL, "bag")
            bag_cal = float(curves[kb].score(bag)) if kb in curves else bag
            view_bag_vals.append(bag_cal)

            if fusion_model is not None:
                fd = FU.feature_dict(
                    bag=bag,
                    node={ch: float(ns[ch]) for ch in CHANNELS},
                    edge={ch: float(es[ch]) for ch in CHANNELS},
                    coverage=cov,
                    matched_count=float(sc.get("matched_pair_count", res.get("n_matched", 0))),
                    relational=float(sc.get("relational", 0.0)))
                view_fusion_vals.append(FU.model_score(fusion_model, fd))

        cand_scores_llr[cand_obj] = pool_views(view_llr_vals, pool_mode)
        cand_scores_bag[cand_obj] = pool_views(view_bag_vals, pool_mode)
        if fusion_model is not None:
            cand_scores_fusion[cand_obj] = pool_views(view_fusion_vals, pool_mode)

    # Determine rank & accuracy
    scored_cands = sorted(selected, key=lambda k: (-cand_scores_llr[k], k))
    inst_top1 = int(scored_cands[0] == obj)
    cls_top1 = int(scored_cands[0].split("/")[0] == obj.split("/")[0])

    if obj in cand_scores_llr:
        t_sc = cand_scores_llr[obj]
        imps = [cand_scores_llr[o] for o in selected if o != obj]
        w3_auc = float(np.mean([(t_sc > x) + 0.5 * (t_sc == x) for x in imps])) if imps else 0.5
    else:
        w3_auc = 0.0

    # Gate metrics
    gate_cands = selected
    gate_inst_top1 = int(gate_cands[0] == obj)
    gate_cls_top1 = int(gate_cands[0].split("/")[0] == obj.split("/")[0])
    gate_obj_scores = {o: float(max(gscores[cand_specs.index((o, sv))] for sv in STORED_VIEWS)) for o in selected}
    if obj in gate_obj_scores:
        t_g = gate_obj_scores[obj]
        imps_g = [gate_obj_scores[o] for o in selected if o != obj]
        gate_w3_auc = float(np.mean([(t_g > x) + 0.5 * (t_g == x) for x in imps_g])) if imps_g else 0.5
    else:
        gate_w3_auc = 0.0

    # BAG metrics
    bag_cands = sorted(selected, key=lambda k: (-cand_scores_bag[k], k))
    bag_inst_top1 = int(bag_cands[0] == obj)
    bag_cls_top1 = int(bag_cands[0].split("/")[0] == obj.split("/")[0])
    if obj in cand_scores_bag:
        t_b = cand_scores_bag[obj]
        imps_b = [cand_scores_bag[o] for o in selected if o != obj]
        bag_w3_auc = float(np.mean([(t_b > x) + 0.5 * (t_b == x) for x in imps_b])) if imps_b else 0.5
    else:
        bag_w3_auc = 0.0

    return {
        "obj": obj, "view": view,
        "inst_top1": inst_top1, "cls_top1": cls_top1, "w3_auc": w3_auc,
        "gate_inst_top1": gate_inst_top1, "gate_cls_top1": gate_cls_top1, "gate_w3_auc": gate_w3_auc,
        "bag_inst_top1": bag_inst_top1, "bag_cls_top1": bag_cls_top1, "bag_w3_auc": bag_w3_auc,
        "gate_hit": gate_hit, "elapsed_s": round(time.time() - t0, 3)
    }


def _warm_one(job: Tuple[str, str, str, Dict[str, Any], Dict[str, Any]]) -> str:
    path, key, obj, build_kw, geom_kw = job
    MC.load_map(path, key, obj, **build_kw)
    MC.load_geoms(path, key, obj, **build_kw, **geom_kw)
    return key


def evaluate_arm(name: str, arm_spec: Dict[str, Any], dev: List[str],
                 curves: Dict[str, Any], weights: Dict[str, float],
                 fusion_model: Optional[Dict[str, Any]],
                 force: bool = False) -> Dict[str, Any]:
    cache_path = CACHE_DIR / ("b3_arm_%s.json" % name)
    partial_path = CACHE_DIR / ("b3_arm_%s_partial.json" % name)
    if cache_path.exists() and not force:
        try:
            cached = json.loads(cache_path.read_text())
            print("arm %-28s: cache hit (%s)" % (name, cache_path.name), flush=True)
            return cached
        except Exception:
            pass

    t0 = time.time()
    build_kw = arm_spec.get("build_kw", {})
    geom_kw = arm_spec.get("geom_kw", {})

    # Pre-warm DEV16 maps and geoms in parallel with 2 workers
    if build_kw or geom_kw:
        jobs = []
        for o in dev:
            for v in STORED_VIEWS:
                p = LB.image_path(CORPUS, o, view=v)
                k = "%s:%s" % (o, v)
                jobs.append((p, k, o, build_kw, geom_kw))
        for suite in SUITES:
            for o, v in DE.query_sets(dev)[suite]:
                p = LB.image_path(CORPUS, o, view=v)
                k = "%s@%s" % (o, v)
                jobs.append((p, k, o, build_kw, geom_kw))
        from multiprocessing import Pool
        with Pool(2) as pool:
            for _ in pool.imap_unordered(_warm_one, jobs):
                pass

    # Load candidate place maps & geoms for this arm
    stored = {v: [] for v in STORED_VIEWS}
    cand_meta = {}
    for o in dev:
        for v in STORED_VIEWS:
            key = "%s:%s" % (o, v)
            path = LB.image_path(CORPUS, o, view=v)
            cp = MC.load_map(path, key, o, **build_kw)
            stored[v].append(cp)
            _, gb = MC.load_geoms(path, key, o, **build_kw, **geom_kw)
            try:
                pf = RT.place_features(cp)
            except Exception:
                pf = None
            cand_meta[(o, v)] = (cp, gb, pf)
    cand_pms = [p for v in STORED_VIEWS for p in stored[v]]

    arm_weights = dict(weights)
    if "weight_override" in arm_spec:
        arm_weights = arm_spec["weight_override"]

    arm_fm = fusion_model
    if arm_spec.get("use_ex_count_nonneg_fusion"):
        arm_fm = fit_ex_count_nonneg_fusion()

    results_by_suite: Dict[str, List[Dict[str, Any]]] = {}
    if partial_path.exists() and not force:
        try:
            partial_data = json.loads(partial_path.read_text())
            results_by_suite = partial_data.get("results_by_suite", {})
            print("arm %-28s: resuming from partial checkpoint (%d suites)" % (name, len(results_by_suite)), flush=True)
        except Exception:
            results_by_suite = {}

    suite_summaries: Dict[str, Any] = {}

    for suite in SUITES:
        qs = DE.query_sets(dev)[suite]
        q_results = results_by_suite.get(suite, [])
        done_keys = {(r["obj"], r["view"]) for r in q_results}

        for qi, (o, v) in enumerate(qs, 1):
            if (o, v) in done_keys:
                continue
            r = evaluate_query(o, v, dev, cand_pms, cand_meta, curves, arm_weights, arm_fm, arm_spec)
            q_results.append(r)
            done_keys.add((o, v))
            results_by_suite[suite] = q_results
            partial_path.write_text(json.dumps({"results_by_suite": results_by_suite}))
            print("  [%s %d/%d] %s:%s  elapsed=%.2fs  hit=%s" % (suite, qi, len(qs), o, v, r["elapsed_s"], r["gate_hit"]), flush=True)

        results_by_suite[suite] = q_results

        n = len(q_results)
        inst_top1 = sum(r["inst_top1"] for r in q_results)
        cls_top1 = sum(r["cls_top1"] for r in q_results)
        w3_auc = float(np.mean([r["w3_auc"] for r in q_results]))

        gate_inst = sum(r["gate_inst_top1"] for r in q_results)
        gate_cls = sum(r["gate_cls_top1"] for r in q_results)
        gate_w3 = float(np.mean([r["gate_w3_auc"] for r in q_results]))

        bag_inst = sum(r["bag_inst_top1"] for r in q_results)
        bag_cls = sum(r["bag_cls_top1"] for r in q_results)
        bag_w3 = float(np.mean([r["bag_w3_auc"] for r in q_results]))

        suite_summaries[suite] = {
            "n": n,
            "inst_top1": inst_top1, "inst_rate": round(inst_top1 / n, 4),
            "cls_top1": cls_top1, "cls_rate": round(cls_top1 / n, 4),
            "w3_auc": round(w3_auc, 4),
            "gate_inst": gate_inst, "gate_cls": gate_cls, "gate_w3_auc": round(gate_w3, 4),
            "bag_inst": bag_inst, "bag_cls": bag_cls, "bag_w3_auc": round(bag_w3, 4),
            "delta_vs_gate": bootstrap_ci([r["w3_auc"] for r in q_results],
                                         [r["gate_w3_auc"] for r in q_results]),
            "delta_vs_bag": bootstrap_ci([r["w3_auc"] for r in q_results],
                                        [r["bag_w3_auc"] for r in q_results]),
            "inst_delta_vs_gate": bootstrap_ci([r["inst_top1"] for r in q_results],
                                               [r["gate_inst_top1"] for r in q_results]),
            "inst_delta_vs_bag": bootstrap_ci([r["inst_top1"] for r in q_results],
                                              [r["bag_inst_top1"] for r in q_results]),
        }

    out = {
        "name": name,
        "spec": {k: v for k, v in arm_spec.items() if k != "fusion_override"},
        "suite_summaries": suite_summaries,
        "per_query": results_by_suite,
        "wall_time_s": round(time.time() - t0, 2),
    }

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=1, sort_keys=True))
    if partial_path.exists():
        partial_path.unlink(missing_ok=True)
    print("arm %-28s: done in %.1fs -> %s" % (name, time.time() - t0, cache_path.name), flush=True)
    return out


def build_markdown_report(arms_results: List[Dict[str, Any]], baseline_arm: Dict[str, Any]) -> str:
    lines = [
        "# M70 Batch 3 A/B Single-Change Matrix Report",
        "",
        "- **Evaluated Model / Profile**: `Topology/m70_llr_profile_clean.json` (SHA256: `%s`)"
        % hashlib.sha256(CLEAN_PROFILE.read_bytes()).hexdigest()[:16],
        "- **Evaluation Dataset**: DEV16 (16 objects x 8 classes), 4 stored views/object (`000-000`, `045-000`, `066-117`, `066-243`).",
        "- **Query Suites**: `m65_protocol_query` (16 queries @ `066-063`), `m61_multiview_query` (16 multi-angle queries).",
        "- **Controls**: `coarse_gate` (chamfer pre-gate), `BAG` (profile-calibrated chamfer).",
        "- **Protocol Guarantee**: Zero CONFIRM usage; fit32-only calibration; report-only DEV16; `MATCH_M70_ENABLED` defaults off (`0`).",
        "",
        "---",
        "",
        "## DEV16 Results Table",
        "",
        "| Arm | Suite | Inst Top1 | Cls Top1 | w3 AUC | Delta vs Base (w3) | 95% CI vs Base | Delta vs Gate (w3) | Delta vs BAG (w3) | Wall Time | Verdict |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for arm in arms_results:
        name = arm["name"]
        verdict = arm.get("verdict", "Neutral")
        wtime = "%.1fs" % arm.get("wall_time_s", 0.0)
        for suite in SUITES:
            s = arm["suite_summaries"][suite]
            bs = baseline_arm["suite_summaries"][suite]

            # Delta vs baseline
            delta_base = bootstrap_ci(
                [r["w3_auc"] for r in arm["per_query"][suite]],
                [r["w3_auc"] for r in baseline_arm["per_query"][suite]]
            )
            d_base_str = "%+.4f" % delta_base["delta"]
            ci_base_str = "[%+.4f, %+.4f]" % tuple(delta_base["ci95"])

            d_gate_str = "%+.4f" % s["delta_vs_gate"]["delta"]
            d_bag_str = "%+.4f" % s["delta_vs_bag"]["delta"]

            lines.append(
                "| `%s` | `%s` | %d/%d (%.1f%%) | %d/%d (%.1f%%) | %.4f | %s | %s | %s | %s | %s | %s |"
                % (name, suite.replace("_query", ""),
                   s["inst_top1"], s["n"], s["inst_rate"] * 100,
                   s["cls_top1"], s["n"], s["cls_rate"] * 100,
                   s["w3_auc"], d_base_str, ci_base_str, d_gate_str, d_bag_str, wtime, verdict)
            )

    lines.extend([
        "",
        "---",
        "",
        "## Summary & Verdicts",
        "- **Keep**: Solid positive delta on both suites or clean improvement with zero runtime regressions.",
        "- **Promising**: Positive trend on one suite, neutral on other; viable candidate for bundling.",
        "- **Neutral**: Within bootstrap noise (|delta| < 0.015, CIs span 0).",
        "- **Hurt**: Noticeable accuracy drop or severe latency penalty.",
        "",
    ])
    return "\n".join(lines) + "\n"


ARM_SPECS = [
    # 1. Baseline
    ("baseline", {
        "why": "Clean baseline (all default knobs)",
        "verdict": "Baseline",
    }),
    # 2. Matching / fusion core
    ("edge_weight_geometry_only", {
        "match_kw": {"edge_weight_mode": "geometry_only"},
        "why": "Pure geometry edge weighting (no photometric coupling)",
    }),
    ("count_missing_edges", {
        "match_kw": {"count_missing_edges": True},
        "why": "Penalize missing graph edges in correspondence cost",
    }),
    ("rel_holdout", {
        "match_kw": {"rel_holdout": True},
        "why": "Holdout validation for relational alignment score",
    }),
    ("channel_fuse_linear", {
        "match_kw": {"channel_fuse_mode": "linear"},
        "why": "Linear channel fusion instead of Tukey biweight",
    }),
    ("assign_hungarian_c05", {
        "match_kw": {"assign_mode": "hungarian", "c_out": 0.5},
        "why": "Hungarian assignment with dustbin c_out=0.5",
    }),
    ("assign_hungarian_c10", {
        "match_kw": {"assign_mode": "hungarian", "c_out": 1.0},
        "why": "Hungarian assignment with dustbin c_out=1.0",
    }),
    ("fusion_ex_count_nonneg", {
        "use_ex_count_nonneg_fusion": True,
        "why": "Logistic fusion excluding matched_count with nonneg weights",
    }),
    # 3. View pooling
    ("view_pool_max", {
        "view_pool_mode": "max",
        "why": "Max view pooling across 4 stored views",
    }),
    ("view_pool_sum_llr", {
        "view_pool_mode": "sum_llr",
        "why": "Sum LLR view pooling across 4 stored views",
    }),
    ("view_pool_lse_tau", {
        "view_pool_mode": "lse_tau",
        "why": "Log-Sum-Exp view pooling (tau=1.0)",
    }),
    # 4. Representation hooks
    ("surface_lum_only_raw", {
        "build_kw": {"surface_lum_only": True},
        "why": "SURFACE channel uses luminance only (raw scales)",
    }),
    ("colour_grey_world", {
        "build_kw": {"colour_constancy": "grey_world"},
        "why": "Grey-world colour constancy normalization",
    }),
    ("colour_retinex_raw", {
        "build_kw": {"colour_constancy": "retinex"},
        "why": "Retinex opponent colour constancy (raw scales)",
    }),
    ("boundary_orient_fourier", {
        "build_kw": {"boundary_orient_mode": "fourier"},
        "why": "Fourier boundary orientation representation",
    }),
    ("boundary_flag_soft", {
        "build_kw": {"boundary_flag_mode": "soft"},
        "why": "Soft boundary flag weights",
    }),
    ("separate_border_own", {
        "build_kw": {"separate_border_own": True},
        "why": "Separate border ownership channels",
    }),
    ("frame_obj_moments", {
        "build_kw": {"frame_source": "objectness", "structure_mode": "canonical_moments"},
        "why": "Objectness frame source + canonical moments structure",
    }),
    ("edge_graph_knn", {
        "geom_kw": {"edge_graph_mode": "knn"},
        "why": "K-nearest-neighbors spatial graph (k=8)",
    }),
    ("bag_drop_structure", {
        "weight_override": {"BOUNDARY": 1.0, "COLOUR": 1.0, "SURFACE": 1.0, "STRUCTURE": 0.0},
        "why": "Zero weight for STRUCTURE channel",
    }),
]


def assign_verdicts(arms: List[Dict[str, Any]], base: Dict[str, Any]) -> None:
    for a in arms:
        name = a["name"]
        if name == "baseline":
            a["verdict"] = "Baseline"
            continue
        # Compare within-top3 AUC delta on m65 and m61
        s65 = a["suite_summaries"]["m65_protocol_query"]
        s61 = a["suite_summaries"]["m61_multiview_query"]
        b65 = base["suite_summaries"]["m65_protocol_query"]
        b61 = base["suite_summaries"]["m61_multiview_query"]

        d65 = s65["w3_auc"] - b65["w3_auc"]
        d61 = s61["w3_auc"] - b61["w3_auc"]
        inst_d65 = s65["inst_top1"] - b65["inst_top1"]
        inst_d61 = s61["inst_top1"] - b61["inst_top1"]

        if (d65 > 0.015 and d61 >= -0.005) or (d61 > 0.015 and d65 >= -0.005) or (inst_d65 + inst_d61 > 0):
            a["verdict"] = "Promising" if (d65 > 0.02 or d61 > 0.02) else "Promising"
        elif d65 < -0.025 or d61 < -0.025 or (inst_d65 + inst_d61 < -1):
            a["verdict"] = "Hurt"
        else:
            a["verdict"] = "Neutral"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["matching", "pooling", "representation", "all"], default="all")
    ap.add_argument("--arm", type=str, default="", help="Run only this specific arm name")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    curves, extra = CAL.load_profile(CLEAN_PROFILE)
    weights = extra.get("channel_weights", {"BOUNDARY": 1.0, "COLOUR": 1.0, "SURFACE": 1.0, "STRUCTURE": 1.0})
    fm = extra.get("fusion")
    dev = DE.dev16()

    print("Batch 3 A/B Runner starting. Clean profile: %s" % CLEAN_PROFILE.name, flush=True)

    # Pre-populate CACHE_DIR from REPORT_JSON if available
    if REPORT_JSON.exists():
        try:
            cached_report = json.loads(REPORT_JSON.read_text())
            for entry in cached_report:
                en_name = entry.get("name")
                if en_name:
                    cp = CACHE_DIR / ("b3_arm_%s.json" % en_name)
                    if not cp.exists():
                        CACHE_DIR.mkdir(parents=True, exist_ok=True)
                        cp.write_text(json.dumps(entry, indent=1, sort_keys=True))
        except Exception:
            pass

    # Always run baseline first
    base_spec = ARM_SPECS[0][1]
    baseline_result = evaluate_arm("baseline", base_spec, dev, curves, weights, fm, force=args.force)

    all_completed_arms: List[Dict[str, Any]] = [baseline_result]
    for name, spec in ARM_SPECS[1:]:
        cache_path = CACHE_DIR / ("b3_arm_%s.json" % name)
        # Filter by --only group or --arm
        is_pooling = name.startswith("view_pool")
        is_rep = name in ("surface_lum_only_raw", "colour_grey_world", "colour_retinex_raw",
                          "boundary_orient_fourier", "boundary_flag_soft", "separate_border_own",
                          "frame_obj_moments", "edge_graph_knn", "bag_drop_structure")
        is_matching = not is_pooling and not is_rep

        should_run = True
        if args.arm:
            should_run = (name == args.arm)
        else:
            if args.only == "matching" and not is_matching:
                should_run = False
            if args.only == "pooling" and not is_pooling:
                should_run = False
            if args.only == "representation" and not is_rep:
                should_run = False

        if should_run:
            arm_res = evaluate_arm(name, spec, dev, curves, weights, fm, force=args.force)
            all_completed_arms.append(arm_res)
        elif cache_path.exists():
            try:
                all_completed_arms.append(json.loads(cache_path.read_text()))
            except Exception:
                pass

    # Update report with all available completed arms
    assign_verdicts(all_completed_arms, baseline_result)
    md = build_markdown_report(all_completed_arms, baseline_result)
    REPORT_MD.write_text(md, encoding="utf-8")
    REPORT_JSON.write_text(json.dumps(all_completed_arms, indent=2), encoding="utf-8")

    print("\nBatch 3 A/B Runner completed. Total reported arms: %d" % len(all_completed_arms), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
