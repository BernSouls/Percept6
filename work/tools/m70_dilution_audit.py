"""M70 dilution + calibration audit (exp/m70-dilution-audit).

Produces ``Topology/m70_dilution_audit.md`` and compact
``Topology/m70_dilution_audit.json``.  All fits/AUCs use fit32 only; DEV16 is
report-only; CONFIRM is never touched.  Reuses the local-assign 600-pair
stats cache (``work/cache/m70/v231_gate_stats_1.json``) for the feature and
ablation tables, and refits three temperature profiles through
``work/tools/m70_llr_fit.py --assign-mode local --workers 4``.

Run: python work/tools/m70_dilution_audit.py [--workers 4] [--force]
"""
from __future__ import annotations

import copy
import json
import math
import os
import stat
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                                # noqa: E402
P.MATCH_M70_ENABLED = True

import numpy as np                                                    # noqa: E402
import m70_dev_eval as DE                                             # noqa: E402
import m70_llr_fit as FIT                                             # noqa: E402
import m70_v231_experiments as EX                                     # noqa: E402
from matching.m70 import CHANNELS, calibration as CAL                 # noqa: E402
from matching.m70 import fusion as FU                                 # noqa: E402
from matching.m70 import retrieval as RT                              # noqa: E402
from matching.m70.contracts import READOUT_TEMPERATURE                # noqa: E402

CACHE = ROOT / "work" / "cache" / "m70"
OUT_JSON = ROOT / "Topology" / "m70_dilution_audit.json"
OUT_MD = ROOT / "Topology" / "m70_dilution_audit.md"
BASE_PROFILE = ROOT / "Topology" / "m70_llr_profile.json"
TUNED_TEMPS = ROOT / "Topology" / "m70_tuned_temps_v23.json"
QUADS = ("dog", "horse", "cow")
AW: Dict[str, Any] = {}


# --------------------------------------------------------------- fit32 data
def load_fit32() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    meta = FIT.load_pool_metadata(ROOT / "Topology" / "m70_fit32_pool_meta.json")
    pool = FIT.build_test_matched_pool(meta, max_pairs=600)
    sp = CACHE / "v231_gate_stats_1.json"
    raw = json.loads(sp.read_text())
    stats = raw.get("stats", raw)
    assert len(pool["pairs"]) == len(stats["bag"]) == 600
    return pool, stats


def build_rows(pool: Mapping[str, Any], stats: Mapping[str, Any]
               ) -> List[Dict[str, Any]]:
    rows = []
    for i, lab in enumerate(pool["labels"]):
        fd = FU.feature_dict(
            bag=stats["bag"][i],
            node={ch: stats["node"][ch][i] for ch in CHANNELS},
            edge={ch: stats["edge"][ch][i] for ch in CHANNELS},
            coverage=stats["coverage"][i],
            matched_count=stats["matched_count"][i],
            relational=stats["relational"][i])
        rows.append({"features": fd, "label": bool(lab),
                     "fold": int(pool["folds"][i])})
    return rows


def feature_matrix(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return FU.matrix_from_dicts([r["features"] for r in rows],
                                list(FU.FEATURE_NAMES))


def loo21_univariate_auc(col: np.ndarray, labs: Sequence[bool],
                         oa: Sequence[str], ob: Sequence[str],
                         l2: float = 0.1) -> Optional[float]:
    y = np.asarray(labs, dtype=bool)
    aucs = []
    for held in CAL.LOO_OBJECTS:
        keep = [i for i, (a, b) in enumerate(zip(oa, ob))
                if held not in (a, b)]
        keep_set = set(keep)
        here = [i for i in range(len(oa)) if i not in keep_set]
        if not keep or not here:
            continue
        same_i = [i for i in here if y[i]]
        cross_i = [i for i in here if not y[i]]
        if not same_i or not cross_i:
            continue
        xtr = col[keep]
        mu, sd = float(xtr.mean()), float(xtr.std())
        sd = sd if sd >= 1e-9 else 1.0
        m = FU.fit_logistic(((xtr - mu) / sd)[:, None], y[keep],
                            l2=l2, standardize=False)
        if not m.get("converged"):
            continue
        w = float(m["coef"][0])
        bb = float(m["intercept"])
        def pred(i):
            return float(FU._sigmoid(np.asarray(
                [((col[i] - mu) / sd) * w + bb]))[0])
        pos = [pred(i) for i in same_i]
        neg = [pred(i) for i in cross_i]
        pos_a = np.asarray(pos)[:, None]
        neg_a = np.asarray(neg)[None, :]
        aucs.append(float(((pos_a > neg_a).sum()
                           + 0.5 * (pos_a == neg_a).sum())
                          / (len(pos) * len(neg))))
    return round(float(np.mean(aucs)), 4) if aucs else None


def single_feature_table(rows: Sequence[Dict[str, Any]],
                         pool: Mapping[str, Any]) -> Dict[str, Any]:
    X = feature_matrix(rows)
    y = np.asarray([r["label"] for r in rows], dtype=bool)
    oa = [p[0] for p in pool["pairs"]]
    ob = [p[2] for p in pool["pairs"]]
    out = {}
    for j, name in enumerate(FU.FEATURE_NAMES):
        m = FU.fit_fusion_model(rows, include_features=[name],
                                standardize=True)
        raw_auc = FU._auc(y, X[:, j])
        loo = loo21_univariate_auc(X[:, j], y, oa, ob, l2=0.1)
        out[name] = {"oof_auc": m["oof_auc"], "loo21_auc": loo,
                     "raw_auc": round(float(raw_auc), 4) if raw_auc else None,
                     "coef": round(float(m["coef"][0]), 4),
                     "l2": m["l2"], "fold_aucs": m["fold_aucs"]}
    corr = np.corrcoef(X, rowvar=False)
    corr_rows = {FU.FEATURE_NAMES[i]:
                 {FU.FEATURE_NAMES[j]: round(float(corr[i, j]), 4)
                  for j in range(len(FU.FEATURE_NAMES))}
                 for i in range(len(FU.FEATURE_NAMES))}
    md = X[:, FU.FEATURE_NAMES.index("matched_count")]
    cv = X[:, FU.FEATURE_NAMES.index("coverage")]
    diff = float(np.max(np.abs(md - 150.0 * cv)))
    return {"features": out, "correlation": corr_rows,
            "matched_count_minus_150coverage_max_abs": diff,
            "correlation_matched_count_coverage": round(
                float(corr[FU.FEATURE_NAMES.index("matched_count"),
                           FU.FEATURE_NAMES.index("coverage")]), 6)}


# ----------------------------------------------------------- blocks
BLOCK_SPECS = [
    ("full", None, None),
    ("no_matched_count", None, ["matched_count"]),
    ("no_STRUCTURE", None, ["STRUCTURE"]),
    ("no_edges", None, ["edges"]),
    ("no_STRUCTURE_no_edges", None, ["STRUCTURE", "edges"]),
    ("no_relational", None, ["relational"]),
    ("no_BAG", None, ["BAG"]),
    ("nodes_only", ["nodes", "coverage"], None),
    ("BAG_plus_nodes_no_STRUCTURE",
     ["BAG", "BOUNDARY:node", "COLOUR:node", "SURFACE:node", "coverage"],
     None),
]


def fit_blocks(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for name, inc, exc in BLOCK_SPECS:
        m = FU.fit_fusion_model(rows, standardize=True,
                                include_features=inc,
                                exclude_features=exc)
        FU.validate_model(m)
        out[name] = {
            "feature_names": m["feature_names"],
            "coef": [round(float(x), 6) for x in m["coef"]],
            "intercept": round(float(m["intercept"]), 6),
            "l2": m["l2"], "oof_auc": m["oof_auc"],
            "fold_aucs": m["fold_aucs"],
            "include_features": inc, "exclude_features": exc,
        }
    return out


# -------------------------------------------------- DEV capture one-pass
def _dev_init(payload: Mapping[str, Any]) -> None:
    DE._reset_cfg()
    DE.CFG.update(payload["cfg"])
    curves, extra = CAL.load_profile(Path(payload["profile_path"]))
    fm = extra.get("fusion")
    dev = DE.dev16()
    stored = {v: [] for v in DE.STORED_VIEWS}
    cand_meta = {}
    for o in dev:
        for v in DE.STORED_VIEWS:
            key = "%s:%s" % (o, v)
            path = DE.LB.image_path(DE.CORPUS, o, view=v)
            cp = DE._load_map(path, key, o)
            stored[v].append(cp)
            _, gb = DE._load_geoms(path, key, o)
            try:
                pf = DE.RT.place_features(cp)
            except Exception:
                pf = None
            cand_meta[(o, v)] = (cp, gb, pf)
    cand_pms = [p for v in DE.STORED_VIEWS for p in stored[v]]
    query_meta = {}
    for _suite, qs in DE.query_sets(dev).items():
        for o, v in qs:
            if (o, v) in query_meta:
                continue
            qkey = "%s@%s" % (o, v)
            path = DE.LB.image_path(DE.CORPUS, o, view=v)
            qpm = DE._load_map(path, qkey, o)
            _, ga = DE._load_geoms(path, qkey, o)
            try:
                qf = DE.RT.place_features(qpm)
            except Exception:
                qf = None
            query_meta[(o, v)] = (qpm, ga, qf)
    AW.clear()
    AW.update({"dev": dev, "cand_pms": cand_pms, "cand_meta": cand_meta,
               "query_meta": query_meta, "curves": curves,
               "weights": extra.get("channel_weights"), "fm": fm})


def _dev_task(task: Tuple[str, str, str]) -> Tuple[str, str, Any]:
    suite, obj, view = task
    key = "%s@%s" % (obj, view)
    cap: Dict[str, Dict[str, Dict[str, float]]] = {}
    try:
        row = DE.eval_query(
            obj, view, AW["cand_pms"], AW["dev"], AW["curves"],
            weights=AW["weights"], fusion_model=AW["fm"],
            cand_meta=AW["cand_meta"], query_meta=AW["query_meta"],
            capture_features=cap)
        return suite, key, row
    except Exception as exc:
        return suite, key, {"key": key,
                            "error": "%s: %s" % (type(exc).__name__, exc),
                            "trace": traceback.format_exc()}


def capture_dev(profile: Path, workers: int, force: bool = False
                ) -> Dict[str, Any]:
    cp = CACHE / "dilution_dev_capture.json"
    if cp.exists() and not force:
        d = json.loads(cp.read_text())
        if d.get("profile_path") == str(profile):
            return d
    cfg = dict(DE.DEFAULT_CFG)
    cfg["assign_mode"] = "local"
    dev = DE.dev16()
    suites = DE.query_sets(dev)
    tasks = [(s, o, v) for s, qs in suites.items() for (o, v) in qs]
    payload = {"profile_path": str(profile), "cfg": cfg}
    res: Dict[str, Dict[str, Any]] = {s: {} for s in suites}
    t0 = time.time()
    with Pool(workers, initializer=_dev_init, initargs=(payload,)) as pool:
        for suite, key, row in pool.imap_unordered(_dev_task, tasks):
            res[suite][key] = row
            print("  dev %s %s %s" % (suite, key,
                                      "ERR" if "error" in row else "ok"),
                  flush=True)
    errs = [r for rs in res.values() for r in rs.values() if "error" in r]
    if errs:
        raise RuntimeError("DEV capture errors: %s" % errs[:2])
    out = {"profile_path": str(profile), "wall_s": round(time.time() - t0, 1),
           "rows": res}
    cp.write_text(json.dumps(out))
    print("DEV capture wall %.1fs" % out["wall_s"], flush=True)
    return out


def eval_blocks_on_capture(capture: Mapping[str, Any],
                           blocks: Mapping[str, Any],
                           full_model: Mapping[str, Any]) -> Dict[str, Any]:
    rows_by_suite = capture["rows"]
    # sanity: cap-derived full model scores match eval_query logistic scores
    max_chk = 0.0
    for suite, rs in rows_by_suite.items():
        for key, row in rs.items():
            cap = row["captured_features"]
            for o in row["selected"]:
                vals = [FU.model_score(full_model, cap[o][sv])
                        for sv in DE.STORED_VIEWS]
                sc = RT.soft_pool(vals)
                base = float(row["scorers"]["logistic_soft"][o])
                max_chk = max(max_chk, abs(sc - base))
    assert max_chk < 1e-12, max_chk
    out = {"capture_check_max_abs": max_chk, "blocks": {}}
    for bname, spec in blocks.items():
        model = dict(spec)
        model["schema"] = FU.SCHEMA
        model["standardize"] = True
        # reconstruct train_mean/train_std from the fitted model isn't in
        # blocks; refit quickly from fit32 rows before calling model_score.
        # Instead callers pass a full fitted model mapping in fit_blocks_ext.
        raise RuntimeError("unused")


def block_dev_eval(capture: Mapping[str, Any],
                   fitted_models: Mapping[str, Mapping[str, Any]],
                   blocks: Mapping[str, Any],
                   raw_model: Optional[Mapping[str, Any]] = None
                   ) -> Dict[str, Any]:
    out = {"suites": {}, "blocks": {}}
    # sanity check on captured features vs the raw profile model that
    # actually produced the capture rows (standardized fit has different
    # probabilities because L2 acts in standardized units).
    max_chk = 0.0
    rows_by_suite = capture["rows"]
    if raw_model is not None:
        for suite, rs in rows_by_suite.items():
            for key, row in rs.items():
                cap = row["captured_features"]
                for o in row["selected"]:
                    sc = RT.soft_pool([FU.model_score(raw_model, cap[o][sv])
                                       for sv in DE.STORED_VIEWS])
                    max_chk = max(max_chk, abs(
                        sc - float(row["scorers"]["logistic_soft"][o])))
        assert max_chk < 1e-12, max_chk
    out["capture_check_max_abs"] = max_chk
    for bname, model in fitted_models.items():
        out["blocks"][bname] = {}
        for suite in rows_by_suite:
            rows2 = []
            for key, row0 in rows_by_suite[suite].items():
                row = copy.deepcopy(row0)
                cap = row.pop("captured_features")
                sc = {}
                for o in row["selected"]:
                    vals = [FU.model_score(model, cap[o][sv])
                            for sv in DE.STORED_VIEWS]
                    sc[o] = float(RT.soft_pool(vals))
                row["scorers"] = dict(row["scorers"])
                row["scorers"]["logistic_soft"] = sc
                rows2.append(row)
            summ = DE.summarise(rows2, suite=suite)
            lm = summ["scorers_table"]["logistic_soft"]
            d = summ["deltas_vs_gate"]["logistic_soft"]
            out["blocks"][bname][suite] = {
                "inst_top1": lm["instance_top1"],
                "cls_top1": lm["class_top1"],
                "w3_auc": lm["within_top3_auc"],
                "n": lm["n"],
                "delta_top1_vs_coarse_gate": d["top1_vs_gate"],
                "delta_w3_vs_coarse_gate": d["within_top3_auc_vs_gate"],
                "misses": lm["misses"],
            }
    return out


# ------------------------------------------------------- temperature refit
def run_refit_profile(name: str, extra_args: Sequence[str], workers: int,
                      force: bool = False) -> Tuple[Path, Dict[str, Any]]:
    out = CACHE / ("refit_%s.json" % name)
    log = CACHE / ("refit_%s.log" % name)
    if not out.exists() or force:
        cmd = [sys.executable, str(ROOT / "work" / "tools" / "m70_llr_fit.py"),
               "--assign-mode", "local", "--workers", str(workers),
               "--max-pairs", "600",
               "--tuned-temps", str(TUNED_TEMPS), "--out", str(out),
               *extra_args]
        print("REFIT:", " ".join(cmd), flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            subprocess.run(cmd, cwd=str(ROOT), stdout=fh,
                           stderr=subprocess.STDOUT, check=True)
        print("REFIT %s done %.1fs" % (name, time.time() - t0), flush=True)
    curves, extra = CAL.load_profile(out)
    fit = extra.get("fit") or {}
    return out, {"profile_path": str(out.relative_to(ROOT)),
                 "ablation": extra.get("ablation"),
                 "llo": extra.get("loo21"),
                 "channel_weights": extra.get("channel_weights"),
                 "fusion": {k: v for k, v in (extra.get("fusion") or {}).items()
                            if k not in ("oof_predictions", "train_mean",
                                         "train_std")},
                 "fit": {k: fit.get(k) for k in
                         ("n_same", "n_cross", "pair_mode", "ablation")}}


# ------------------------------------------- per_channel BAG vs coarse_gate
def bag_vs_coarse(capture: Mapping[str, Any], curves: Mapping[str, Any],
                  base_arm: Mapping[str, Any]) -> Dict[str, Any]:
    out = {}
    for suite, rs in capture["rows"].items():
        flips = []
        per_q = {}
        for key, row in rs.items():
            o, view = key.split("@")
            selected = row["selected"]
            cg = {x: float(row["scorers"]["coarse_gate"][x])
                  for x in selected}
            # per_channel['BAG']: BAG LLR curve score pooled over 4 views
            kb = CAL.curve_key(CAL.BAG_CHANNEL, "bag")
            cap = row["captured_features"]
            bag_sc = {}
            for x in selected:
                vals = [curves[kb].score(float(cap[x][sv]["BAG"]))
                        for sv in DE.STORED_VIEWS]
                bag_sc[x] = float(RT.soft_pool(vals))
            cg_top = sorted(cg, key=lambda k: (-cg[k], k))[0]
            bag_top = sorted(bag_sc, key=lambda k: (-bag_sc[k], k))[0]
            per_q[key] = {"truth": o, "coarse_gate_top1": cg_top,
                          "bag_top1": bag_top,
                          "coarse_gate_scores": cg,
                          "bag_scores": bag_sc}
            if cg_top != bag_top:
                flips.append({"query": key, "truth": o,
                              "coarse_gate_top1": cg_top,
                              "bag_top1": bag_top,
                              "coarse_gate_scores": cg,
                              "bag_scores": bag_sc})
        out[suite] = {"flips": flips, "queries": per_q}
    return out


# ------------------------------------------------------- quadruped errors
def _pair_channel_evidence(stats: Mapping[str, Any], curves: Mapping[str, Any],
                           idx: int) -> Dict[str, float]:
    d = {}
    for ch in CHANNELS:
        d[ch] = float(curves[CAL.curve_key(ch, "node")].score(
            stats["node"][ch][idx])
            + curves[CAL.curve_key(ch, "edge")].score(
                stats["edge"][ch][idx]))
    d["BAG"] = float(curves[CAL.curve_key(CAL.BAG_CHANNEL, "bag")].score(
        stats["bag"][idx]))
    return d


def quadruped_fit32(pool: Mapping[str, Any], stats: Mapping[str, Any],
                    curves: Mapping[str, Any], full_model: Mapping[str, Any]
                    ) -> Dict[str, Any]:
    pairs = pool["pairs"]
    labs = pool["labels"]
    X = np.asarray([[FU.feature_dict(
        bag=stats["bag"][i],
        node={ch: stats["node"][ch][i] for ch in CHANNELS},
        edge={ch: stats["edge"][ch][i] for ch in CHANNELS},
        coverage=stats["coverage"][i],
        matched_count=stats["matched_count"][i],
        relational=stats["relational"][i])[n] for n in FU.FEATURE_NAMES]
        for i in range(len(pairs))], dtype=np.float64)
    scores = FU.predict_proba(full_model, X)
    ev = {i: _pair_channel_evidence(stats, curves, i)
          for i in range(len(pairs))}
    same_idx = [i for i, l in enumerate(labs) if l]
    med_same = float(np.median([scores[i] for i in same_idx]))
    med_ev = {ch: float(np.median([ev[i][ch] for i in same_idx]))
              for ch in list(CHANNELS) + ["BAG"]}
    def cls(o):
        return str(o).split("/")[0]
    cross_quad = []
    for i, (oa, va, ob, vb) in enumerate(pairs):
        if labs[i]:
            continue
        if cls(oa) not in QUADS or cls(ob) not in QUADS:
            continue
        e = ev[i]
        sep = [ch for ch in e if e[ch] > med_ev[ch] + 1e-9]
        conf = [ch for ch in e if e[ch] < med_ev[ch] - 1e-9]
        cross_quad.append({
            "pair": [oa, va, ob, vb], "score": round(float(scores[i]), 4),
            "same_class": cls(oa) == cls(ob),
            "above_median_same": bool(scores[i] >= med_same),
            "channels": {ch: round(float(e[ch]), 4) for ch in e},
            "channels_above_same_median": sep,
            "channels_below_same_median": conf})
    cross_quad.sort(key=lambda r: -r["score"])
    quad_objects = sorted({p[0] for p in pairs if cls(p[0]) in QUADS})
    per_obj = {}
    for qo in quad_objects:
        same_p = [i for i, p in enumerate(pairs)
                  if labs[i] and qo in (p[0], p[2])]
        cross_p = [i for i, p in enumerate(pairs)
                   if (not labs[i]) and qo in (p[0], p[2])
                   and cls(p[0]) in QUADS and cls(p[2]) in QUADS]
        if not same_p or not cross_p:
            continue
        same_mean = float(np.mean([scores[i] for i in same_p]))
        cross_mean = float(np.mean([scores[i] for i in cross_p]))
        worst = max(cross_p, key=lambda i: scores[i])
        e_same = np.mean([[ev[i][ch] for ch in ev[i]] for i in same_p],
                         axis=0)
        e_worst = [ev[worst][ch] for ch in ev[worst]]
        ch_names = list(ev[worst].keys())
        per_obj[qo] = {
            "n_same": len(same_p), "n_cross_quad": len(cross_p),
            "same_mean_score": round(same_mean, 4),
            "cross_quad_mean_score": round(cross_mean, 4),
            "margin": round(same_mean - cross_mean, 4),
            "worst_cross_pair": list(pairs[worst]),
            "worst_cross_score": round(float(scores[worst]), 4),
            "separated_channels": [ch for ch, a, b in zip(
                ch_names, e_same, e_worst) if a > b],
            "confused_channels": [ch for ch, a, b in zip(
                ch_names, e_same, e_worst) if a <= b],
        }
    return {"median_same_score": round(med_same, 4),
            "same_median_channel": {k: round(v, 4)
                                    for k, v in med_ev.items()},
            "top_cross_quad": cross_quad[:8],
            "per_object": per_obj}


def quadruped_dev(capture: Mapping[str, Any], curves: Mapping[str, Any],
                  full_model: Mapping[str, Any]) -> Dict[str, Any]:
    out = {}
    for suite, rs in capture["rows"].items():
        misses = []
        for key, row in rs.items():
            o, view = key.split("@")
            if str(o).split("/")[0] not in QUADS:
                continue
            selected = row["selected"]
            cap = row["captured_features"]
            # pooled per-channel LLR evidence for each selected object
            ch_scores = {}
            logistics = {}
            for x in selected:
                fd_list = [cap[x][sv] for sv in DE.STORED_VIEWS]
                chv = {ch: float(RT.soft_pool([
                    curves[CAL.curve_key(ch, "node")].score(fd["%s:node" % ch])
                    + curves[CAL.curve_key(ch, "edge")].score(fd["%s:edge" % ch])
                    for fd in fd_list])) for ch in CHANNELS}
                chv["BAG"] = float(RT.soft_pool([
                    curves[CAL.curve_key(CAL.BAG_CHANNEL, "bag")].score(
                        fd["BAG"]) for fd in fd_list]))
                ch_scores[x] = chv
                logistics[x] = float(RT.soft_pool([
                    FU.model_score(full_model, fd) for fd in fd_list]))
            pred = sorted(logistics, key=lambda k: (-logistics[k], k))[0]
            if pred == o:
                continue
            sep = [ch for ch in ch_scores[o]
                   if ch_scores[o][ch] > ch_scores[pred][ch]]
            conf = [ch for ch in ch_scores[o]
                    if ch_scores[o][ch] <= ch_scores[pred][ch]]
            misses.append({
                "query": key, "truth": o, "pred": pred,
                "truth_class": str(o).split("/")[0],
                "pred_class": str(pred).split("/")[0],
                "same_class": str(o).split("/")[0] == str(pred).split("/")[0],
                "logistic_scores": {k: round(v, 4)
                                    for k, v in logistics.items()},
                "channel_scores_truth": {k: round(v, 4)
                                         for k, v in ch_scores[o].items()},
                "channel_scores_pred": {k: round(v, 4)
                                        for k, v in ch_scores[pred].items()},
                "separated_channels": sep, "confused_channels": conf})
        out[suite] = misses
    return out


# ------------------------------------------------------------- report
def _metric(summary: Mapping[str, Any], scorer: str) -> Tuple:
    t = summary["scorers_table"][scorer]
    return (t["instance_top1"], t["class_top1"], t["within_top3_auc"])


def _fmt(t: Tuple) -> str:
    return "%s/%s/%s" % (t[0], t[1], "-" if t[2] is None else
                         ("%.4f" % t[2]))


def write_report(audit: Mapping[str, Any]) -> None:
    L: List[str] = []
    L.append("# M70 dilution + calibration audit (fit32 and DEV16 only)\n")
    L.append("Branch `exp/m70-dilution-audit`; baseline "
             "`v231_baseline_local_rerun`. No CONFIRM data was touched. "
             "Fit32 pair pool: 600 test-matched pairs, "
             "`assign_mode='local'`, default temperatures. DEV16 is "
             "report-only.\n")

    L.append("## 1. Single-feature AUCs (fit32, same folds / LOO-21)\n")
    L.append("2-fold OOF AUC uses the fusion folds with a fold-local "
             "standardized univariate logistic model (same L2 grid as "
             "fusion). LOO-21 mean AUC trains the same univariate model on "
             "pairs not touching each held-out object and scores that "
             "object's own same-vs-cross pairs.\n")
    L.append("| feature | 2-fold OOF AUC | LOO-21 mean AUC | raw rank AUC | coef |")
    L.append("|---|---|---|---|---|")
    for name in FU.FEATURE_NAMES:
        f = audit["single_features"]["features"][name]
        L.append("| %s | %s | %s | %s | %.4f |"
                 % (name, f["oof_auc"], f["loo21_auc"], f["raw_auc"],
                    f["coef"]))
    sf = audit["single_features"]
    L.append("\n`matched_count - 150 * coverage`: max abs = "
             "`%s`; correlation = `%s`."
             % (sf["matched_count_minus_150coverage_max_abs"],
                sf["correlation_matched_count_coverage"]))
    drop = audit["blocks"]["no_matched_count"]
    full = audit["blocks"]["full"]
    L.append("Dropping `matched_count`: full OOF AUC `%s` -> no_matched_count "
             "`%s`; coefficient max abs change on shared features `%.6f`."
             % (full["oof_auc"], drop["oof_auc"],
                audit["matched_count_drop_coef_maxdiff"]))
    L.append("\nFull feature correlation matrix is stored in "
             "`Topology/m70_dilution_audit.json`; highest correlations:\n")
    corr = sf["correlation"]
    pairs = []
    names = list(FU.FEATURE_NAMES)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append((abs(corr[names[i]][names[j]]), names[i], names[j],
                          corr[names[i]][names[j]]))
    pairs.sort(reverse=True)
    L.append("| feature A | feature B | correlation |")
    L.append("|---|---|---|")
    for _a, a, b, c in pairs[:10]:
        L.append("| %s | %s | %.4f |" % (a, b, c))

    L.append("\n## 2. Feature-block ablations\n")
    L.append("### Fit32 OOF AUC and DEV16 logistic_soft\n")
    L.append("DEV cells are `inst_top1/cls_top1/w3_auc`; deltas are paired "
             "bootstrap vs `coarse_gate` (top-1 delta / w3 delta, CI95).\n")
    L.append("| block | #features | fit32 OOF AUC | m65 | m65 Δ top1 / w3 | "
             "m61 | m61 Δ top1 / w3 |")
    L.append("|---|---|---|---|---|---|---|")
    for bname in [b[0] for b in BLOCK_SPECS]:
        b = audit["blocks"][bname]
        d = audit["block_dev"]["blocks"][bname]
        def _ci(suite):
            x = d[suite]
            t = x["delta_top1_vs_coarse_gate"]
            w = x["delta_w3_vs_coarse_gate"]
            return ("%+.4f[%+.4f,%+.4f] / %+.4f[%+.4f,%+.4f]"
                    % (t["delta"], t["ci95"][0], t["ci95"][1],
                       w["delta"], w["ci95"][0], w["ci95"][1]))
        L.append("| %s | %d | %s | %s | %s | %s | %s |"
                 % (bname, len(b["feature_names"]), b["oof_auc"],
                    _fmt((d["m65_protocol_query"]["inst_top1"],
                          d["m65_protocol_query"]["cls_top1"],
                          d["m65_protocol_query"]["w3_auc"])),
                    _ci("m65_protocol_query"),
                    _fmt((d["m61_multiview_query"]["inst_top1"],
                          d["m61_multiview_query"]["cls_top1"],
                          d["m61_multiview_query"]["w3_auc"])),
                    _ci("m61_multiview_query")))
    L.append("\n### Standardized coefficients per arm\n")
    L.append("| block | " + " | ".join(FU.FEATURE_NAMES) + " | intercept |")
    L.append("|---" * (len(FU.FEATURE_NAMES) + 2) + "|")
    for bname in [b[0] for b in BLOCK_SPECS]:
        b = audit["blocks"][bname]
        mp = {n: c for n, c in zip(b["feature_names"], b["coef"])}
        L.append("| %s | %s | %.4f |"
                 % (bname, " | ".join(
                     "-" if n not in mp else "%.4f" % mp[n]
                     for n in FU.FEATURE_NAMES), b["intercept"]))

    L.append("\n## 3. Temperature REFIT A/B (`assign_mode='local'`)\n")
    L.append("Each arm refits fit32 curves and fusion with `m70_llr_fit.py "
             "--assign-mode local --workers 4 --tuned-temps "
             "Topology/m70_tuned_temps_v23.json` and fresh stats cache; "
             "the old-temperature profile is not reused.\n")
    L.append("| arm | suite | llr_soft | llrw_soft | logistic_soft |")
    L.append("|---|---|---|---|---|")
    for arm_name in ("baseline", "temps_sharp1", "temps_sharp0p5",
                     "temps_sharp1_structbase"):
        arm = audit["refit"][arm_name]
        for suite in ("m65_protocol_query", "m61_multiview_query"):
            s = arm["suites"][suite]
            L.append("| %s | %s | %s | %s | %s |"
                     % (arm_name, suite, _fmt(_metric(s, "llr_soft")),
                        _fmt(_metric(s, "llrw_soft")),
                        _fmt(_metric(s, "logistic_soft"))))
    L.append("\n### Per-channel DEV16 top1 / w3_auc\n")
    L.append("| arm | suite | " + " | ".join(
        list(CHANNELS) + ["BAG", "fused"]) + " |")
    L.append("|---" * (len(CHANNELS) + 4) + "|")
    for arm_name in ("baseline", "temps_sharp1", "temps_sharp0p5",
                     "temps_sharp1_structbase"):
        arm = audit["refit"][arm_name]
        for suite in ("m65_protocol_query", "m61_multiview_query"):
            pc = arm["suites"][suite]["per_channel"]
            cells = []
            for ch in list(CHANNELS) + ["BAG", "fused"]:
                v = pc.get(ch)
                cells.append("-" if not v else
                             "%s/%.4f" % (v["top1"], v["within_top3_auc"]))
            L.append("| %s | %s | %s |"
                     % (arm_name, suite, " | ".join(cells)))

    L.append("\n## 4. Why per_channel['BAG'] beats coarse_gate on m61\n")
    bc = audit["bag_vs_coarse"]
    L.append("Exact formulas:\n")
    L.append("- `coarse_gate`: for each of the 64 candidate views, "
             "`dist = chamfer_distance(query_features, candidate_features)` "
             "with one-sided nearest-neighbour `1 - mean_ch mean_d "
             "exp(-dz^2/T_ch)`, then `sim = 1/(1+dist)`, divisively "
             "normalized over all 64 candidates. Each object gets the "
             "maximum over its 4 stored views; within the top-3 selected "
             "objects the top-1 is the largest raw gate score (same order "
             "as the smallest distance).\n")
    L.append("- `per_channel['BAG']`: for the already-selected top-3 "
             "objects, the same one-sided `bag = 1/(1+dist)` is computed per "
             "stored view, mapped through the calibrated monotone `BAG:bag` "
             "LLR curve, then combined across the 4 views with "
             "`soft_pool` (`tau = POOL_TAU`, log-sum-exp). It can reorder "
             "objects because it uses the nonlinear LLR curve and smooth "
             "average instead of the max of raw distances.\n")
    L.append("Flip queries on `m61_multiview_query`:")
    flips = bc["m61_multiview_query"]["flips"]
    if not flips:
        L.append("None.")
    for f in flips:
        L.append("- `%s` (truth `%s`): coarse_gate top1 = `%s`; "
                 "per_channel BAG top1 = `%s`."
                 % (f["query"], f["truth"], f["coarse_gate_top1"],
                    f["bag_top1"]))
        L.append("  coarse_gate scores: `%s`; BAG pooled LLR scores: `%s`."
                 % (json.dumps(f["coarse_gate_scores"], sort_keys=True),
                    json.dumps(f["bag_scores"], sort_keys=True)))

    L.append("\n## 5. Quadruped subset (`dog`/`horse`/`cow`) errors\n")
    qf = audit["quadruped"]["fit32"]
    L.append("### Fit32\n")
    L.append("Median same-object fusion score: `%s`. Channels above/below "
             "that median are listed for the top cross-quadruped negatives."
             % qf["median_same_score"])
    L.append("\n| pair | score | same class | above median | channels above median | channels below median |")
    L.append("|---|---|---|---|---|---|")
    for r in qf["top_cross_quad"]:
        L.append("| %s | %.4f | %s | %s | %s | %s |"
                 % (" vs ".join(str(x) for x in r["pair"]), r["score"],
                    r["same_class"], r["above_median_same"],
                    ",".join(r["channels_above_same_median"]),
                    ",".join(r["channels_below_same_median"])))
    L.append("\nPer-object fit32 quadruped margins (same vs cross-quad "
             "pairs):\n")
    L.append("| object | same mean | cross-quad mean | margin | separated channels | confused channels |")
    L.append("|---|---|---|---|---|---|")
    for o, r in sorted(qf["per_object"].items()):
        L.append("| %s | %.4f | %.4f | %+.4f | %s | %s |"
                 % (o, r["same_mean_score"], r["cross_quad_mean_score"],
                    r["margin"], ",".join(r["separated_channels"]),
                    ",".join(r["confused_channels"])))
    L.append("\n### DEV16 quadruped misses\n")
    for suite in ("m65_protocol_query", "m61_multiview_query"):
        ms = audit["quadruped"]["dev"][suite]
        L.append("\n**%s** — %d miss(es)\n" % (suite, len(ms)))
        if not ms:
            L.append("None.")
            continue
        L.append("| query | truth | pred | same class | separated channels | confused channels |")
        L.append("|---|---|---|---|---|---|")
        for m in ms:
            L.append("| %s | %s | %s | %s | %s | %s |"
                     % (m["query"], m["truth"], m["pred"], m["same_class"],
                        ",".join(m["separated_channels"]),
                        ",".join(m["confused_channels"])))

    L.append("\n## 6. Instrumentation and tests\n")
    L.append("- `correspondence.match_pair` now returns "
             "`vote_conflict: None` unless `vote_mode == 'per_channel'`; "
             "`m70_dev_eval` ignores `None` and reports `mean_vote_conflict: "
             "None` when no pair measured it.\n")
    L.append("- `fusion.active_feature_names` / `fit_fusion_model` accept "
             "`include_features` and `exclude_features` (exact names, channel "
             "names, `nodes`, `edges`); defaults preserve the baseline "
             "12-feature model.\n")
    L.append("- Full tests status is recorded in the final report; "
             "`test_same_beats_cross_on_fit_objects` is checked against "
             "baseline separately.\n")

    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT_MD, flush=True)


# --------------------------------------------------------------- main
def main() -> int:
    argv = list(sys.argv[1:])
    workers = 4
    if "--workers" in argv:
        workers = int(argv[argv.index("--workers") + 1])
    force = "--force" in argv
    CACHE.mkdir(parents=True, exist_ok=True)
    # Ensure current code digest for the base profile working copy.
    base_work = EX.restamp_profile(BASE_PROFILE, CACHE / "dilution_profile_base.json")
    curves, prof_extra = CAL.load_profile(base_work)
    pool, stats = load_fit32()
    rows = build_rows(pool, stats)

    print("single-feature AUCs...", flush=True)
    single = single_feature_table(rows, pool)
    print("blocks fit...", flush=True)
    blocks = fit_blocks(rows)
    # full fitted models with train stats for model_score
    fitted_models: Dict[str, Dict[str, Any]] = {}
    for bname, inc, exc in BLOCK_SPECS:
        m = FU.fit_fusion_model(rows, standardize=True,
                                include_features=inc,
                                exclude_features=exc)
        FU.validate_model(m)
        fitted_models[bname] = m
    # matched_count drop comparison
    full, nomd = blocks["full"], blocks["no_matched_count"]
    shared = set(full["feature_names"]) & set(nomd["feature_names"])
    fm_c = dict(zip(full["feature_names"], full["coef"]))
    nm_c = dict(zip(nomd["feature_names"], nomd["coef"]))
    maxdiff = max(abs(fm_c[n] - nm_c[n]) for n in shared)

    print("DEV capture one pass...", flush=True)
    capture = capture_dev(base_work, workers, force=force)
    print("block DEV evaluation...", flush=True)
    raw_model = prof_extra.get("fusion") or None
    block_dev = block_dev_eval(capture, fitted_models, blocks,
                               raw_model=raw_model)

    # refits
    refit_specs = [
        ("temps_sharp1", ["--sharpening", "1.0"]),
        ("temps_sharp0p5", ["--sharpening", "0.5"]),
        ("temps_sharp1_structbase",
         ["--sharpening", "1.0", "--keep-structure-baseline"]),
    ]
    refits: Dict[str, Any] = {}
    cfg_local = dict(DE.DEFAULT_CFG)
    cfg_local["assign_mode"] = "local"
    base_arm_cache = CACHE / "v231_arm_v231_baseline_local_rerun.json"
    base_arm = json.loads(base_arm_cache.read_text()) if base_arm_cache.exists() else None
    if base_arm is None:
        # fallback: use previous Topology results summary
        prev = json.loads((ROOT / "Topology" / "m70_v231_results.json").read_text())
        for a in prev.get("arms", []):
            if a["name"] == "v231_baseline_local_rerun":
                base_arm = {"name": "baseline", "suite_summaries": a["suite_summaries"]}
                break
    refits["baseline"] = {
        "profile_path": str(BASE_PROFILE.relative_to(ROOT)),
        "suites": base_arm["suite_summaries"]}
    for rname, extra_args in refit_specs:
        prof_path, meta = run_refit_profile(rname, extra_args, workers,
                                            force=force)
        arm_name = "refit_" + rname
        arm = EX.run_arm(arm_name, prof_path, cfg_local, workers=workers,
                         force=force)
        refits[rname] = {"profile_path": meta["profile_path"],
                         "ablation": meta["ablation"],
                         "channel_weights": meta["channel_weights"],
                         "fusion": meta["fusion"],
                         "suites": arm["suite_summaries"]}
        print("refit arm %s done" % rname, flush=True)

    print("per-channel BAG vs coarse_gate analysis...", flush=True)
    bvc = bag_vs_coarse(capture, curves, base_arm)
    print("quadruped analysis...", flush=True)
    qfit = quadruped_fit32(pool, stats, curves, fitted_models["full"])
    qdev = quadruped_dev(capture, curves, fitted_models["full"])

    compact_summaries = {}
    for k, v in refits.items():
        compact_summaries[k] = {
            "profile_path": v.get("profile_path"),
            "ablation": v.get("ablation"),
            "channel_weights": v.get("channel_weights"),
            "fusion": v.get("fusion"),
            "suites": {
                s: {
                    "scorers_table": sm.get("scorers_table"),
                    "deltas_vs_gate": sm.get("deltas_vs_gate"),
                    "per_channel": sm.get("per_channel"),
                    "mean_in_gate_frac": sm.get("mean_in_gate_frac"),
                    "mean_co_present_frac": sm.get("mean_co_present_frac"),
                    "runtime": sm.get("runtime"),
                } for s, sm in v["suites"].items()},
        }
    audit = {
        "schema": "m70-dilution-audit-v1",
        "single_features": single,
        "blocks": blocks,
        "matched_count_drop_coef_maxdiff": round(float(maxdiff), 8),
        "block_dev": block_dev,
        "refit": compact_summaries,
        "bag_vs_coarse": bvc,
        "quadruped": {"fit32": qfit, "dev": qdev},
    }
    OUT_JSON.write_text(json.dumps(audit, indent=1, sort_keys=True))
    write_report(audit)
    print("wrote", OUT_JSON, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
