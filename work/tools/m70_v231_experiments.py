"""M70 v2.3.1 high-ROI experiments: temperatures, standardized fusion,
GATE_FRAC sweep, and the side-by-side arms report.

Everything here is report-only on DEV16 (fit stays fit32-only).  Profiles are
read through restamped working copies under ``work/cache/m70/`` so the frozen
v2.3 baseline JSON artifacts are never rewritten.  Usage (Windows-safe spawn):

  python work/tools/m70_v231_experiments.py [--workers 4] [--force]
         [--only eval|gate|report]
"""
from __future__ import annotations

import json
import os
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

import m70_dev_eval as DE                                             # noqa: E402
import m70_llr_fit as FIT                                             # noqa: E402
from matching.m70 import CHANNELS, calibration as CAL                 # noqa: E402
from matching.m70 import digests as MG                                # noqa: E402
from matching.m70 import fusion as FU                                 # noqa: E402

CACHE = ROOT / "work" / "cache" / "m70"
OUT_JSON = ROOT / "Topology" / "m70_v231_results.json"
OUT_MD = ROOT / "Topology" / "m70_arms_v231.md"
BASE_PROFILE = ROOT / "Topology" / "m70_llr_profile.json"
TUNED_TEMPS = {
    "BOUNDARY": 0.243812,
    "COLOUR": 0.953169,
    "SURFACE": 0.139615,
    "STRUCTURE": 2.52,
}
GATE_FACTORS = (1.0, 0.7, 0.5, 0.35)
WORKER: Dict[str, Any] = {}


# --------------------------------------------------------------- profiles
def restamp_profile(src: Path, dst: Path,
                    fusion_override: Optional[Mapping[str, Any]] = None) -> Path:
    """Copy a frozen profile with current provenance (+ optional fusion)."""
    CAL._cook_recipe()
    data = json.loads(Path(src).read_text())
    if fusion_override is not None:
        data["fusion"] = dict(fusion_override)
    data["provenance"] = MG.provenance(kind="code")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, indent=1, sort_keys=True))
    return dst


def fusion_rows_for_cache(cache_path: Path, pool: Mapping[str, Any],
                          use_bag: bool, use_relational: bool
                          ) -> List[Dict[str, Any]]:
    c = json.loads(Path(cache_path).read_text())
    assert len(c["pairs"]) == len(pool["pairs"]), (len(c["pairs"]),
                                                   len(pool["pairs"]))
    rows = []
    for i, lab in enumerate(pool["labels"]):
        fd = FU.feature_dict(
            bag=c["bag"][i],
            node={ch: c["node"][ch][i] for ch in CHANNELS},
            edge={ch: c["edge"][ch][i] for ch in CHANNELS},
            coverage=c["coverage"][i], matched_count=c["matched_count"][i],
            relational=c["relational"][i])
        rows.append({"features": fd, "label": bool(lab),
                     "fold": int(pool["folds"][i])})
    return rows


def fit_fusion_profiles() -> Dict[str, Any]:
    """Fit raw + standardized fusion for profile, nobag and vsim caches."""
    meta = FIT.load_pool_metadata(ROOT / "Topology" / "m70_fit32_pool_meta.json")
    pool = FIT.build_test_matched_pool(meta, max_pairs=600)
    specs = {
        "profile": (BASE_PROFILE, CACHE / "llr_fit_stats.json", True, True),
        "nobag": (ROOT / "Topology" / "m70_llr_nobag.json",
                  CACHE / "llr_fit_stats_b99aa03549.json", False, False),
        "vsim": (ROOT / "Topology" / "m70_llr_vsim.json",
                 CACHE / "llr_fit_stats_57f233505e.json", True, True),
    }
    out: Dict[str, Any] = {}
    for name, (prof_path, cache_path, use_bag, use_rel) in specs.items():
        rows = fusion_rows_for_cache(cache_path, pool, use_bag, use_rel)
        raw = FU.fit_fusion_model(rows, use_bag=use_bag,
                                  use_relational=use_rel, standardize=False)
        std = FU.fit_fusion_model(rows, use_bag=use_bag,
                                  use_relational=use_rel, standardize=True)
        FU.validate_model(raw)
        FU.validate_model(std)
        prof = json.loads(Path(prof_path).read_text())["fusion"]
        diff = max(abs(float(a) - float(b))
                   for a, b in zip(raw["coef"], prof["coef"]))
        assert diff < 1e-12, (name, diff)
        out[name] = {
            "profile_path": str(Path(prof_path).relative_to(ROOT)),
            "profile_fusion": prof,
            "raw_fit": {k: v for k, v in raw.items()
                        if k != "oof_predictions"},
            "std_fit": {k: v for k, v in std.items()
                        if k != "oof_predictions"},
            "raw_profile_coef_maxdiff": diff,
            "raw_oof_auc": raw["oof_auc"],
            "std_oof_auc": std["oof_auc"],
        }
    return out


# --------------------------------------------------------- DEV eval pool
def _worker_init(payload: Mapping[str, Any]) -> None:
    DE._reset_cfg()
    DE.CFG.update(payload["cfg"])
    curves, extra = CAL.load_profile(Path(payload["profile_path"]))
    fm = payload.get("fusion_override") or extra.get("fusion")
    weights = extra.get("channel_weights")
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
    WORKER.clear()
    WORKER.update({"dev": dev, "cand_pms": cand_pms,
                   "cand_meta": cand_meta, "query_meta": query_meta,
                   "curves": curves, "weights": weights, "fm": fm,
                   "overrides": payload.get("overrides") or {}})


def _worker_task(task: Tuple[str, str, str]) -> Tuple[str, str, Any]:
    suite, obj, view = task
    key = "%s@%s" % (obj, view)
    try:
        row = DE.eval_query(
            obj, view, WORKER["cand_pms"], WORKER["dev"],
            WORKER["curves"], weights=WORKER["weights"],
            fusion_model=WORKER["fm"],
            cand_meta=WORKER["cand_meta"],
            match_overrides=WORKER["overrides"],
            query_meta=WORKER["query_meta"])
        return suite, key, row
    except Exception as exc:
        return suite, key, {"key": key,
                            "error": "%s: %s" % (type(exc).__name__, exc),
                            "trace": traceback.format_exc()}


def run_arm(name: str, profile: Path, cfg: Mapping[str, Any],
            overrides: Optional[Mapping[str, Any]] = None,
            fusion_override: Optional[Mapping[str, Any]] = None,
            workers: int = 4, force: bool = False) -> Dict[str, Any]:
    cache_path = CACHE / ("v231_arm_%s.json" % name)
    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text())
        if (cached.get("profile_path") == str(profile)
                and cached.get("cfg") == dict(cfg)
                and cached.get("overrides") == dict(overrides or {})
                and cached.get("fusion_sha") == (
                    json.dumps(fusion_override, sort_keys=True)
                    if fusion_override is not None else None)):
            print("arm %s: cache hit" % name, flush=True)
            return cached
    dev = DE.dev16()
    suites = DE.query_sets(dev)
    tasks = [(s, o, v) for s, qs in suites.items() for (o, v) in qs]
    payload = {"profile_path": str(profile), "cfg": dict(cfg),
               "overrides": dict(overrides or {}),
               "fusion_override": fusion_override}
    t0 = time.time()
    results: Dict[str, Dict[str, Any]] = {s: {} for s in suites}
    with Pool(workers, initializer=_worker_init, initargs=(payload,)) as pool:
        for suite, key, row in pool.imap_unordered(_worker_task, tasks):
            results[suite][key] = row
            print("  %s %s %s" % (suite, key,
                                  "ERR" if "error" in row else "ok"),
                  flush=True)
    summaries = {}
    for suite in suites:
        rows = list(results[suite].values())
        errs = [r for r in rows if "error" in r]
        if errs:
            for e in errs:
                print("ARM ERROR", name, e.get("key"), e.get("error"),
                      e.get("trace", ""), flush=True)
            raise RuntimeError("arm %s had %d errors" % (name, len(errs)))
        summaries[suite] = DE.summarise(rows, suite=suite)
    wall = round(time.time() - t0, 1)
    record = {
        "name": name,
        "profile_path": str(profile),
        "cfg": dict(cfg),
        "overrides": dict(overrides or {}),
        "fusion_sha": (json.dumps(fusion_override, sort_keys=True)
                       if fusion_override is not None else None),
        "wall_s": wall,
        "suite_summaries": summaries,
        "rows": results,
    }
    cache_path.write_text(json.dumps(record, indent=1, sort_keys=True))
    print("arm %s done wall=%.1fs" % (name, wall), flush=True)
    return record


# ---------------------------------------------------------- gate sweep
def gate_edge_loo(workers: int = 4, force: bool = False) -> Dict[str, Any]:
    meta = FIT.load_pool_metadata(ROOT / "Topology" / "m70_fit32_pool_meta.json")
    pool = FIT.build_test_matched_pool(meta, max_pairs=600)
    pairs = pool["pairs"]
    labs = pool["labels"]
    oa = [p[0] for p in pairs]
    ob = [p[2] for p in pairs]
    out: Dict[str, Any] = {}
    for factor in GATE_FACTORS:
        tag = ("%g" % factor).replace(".", "p")
        cache_path = CACHE / ("v231_gate_stats_%s.json" % tag)
        gf = None if factor == 1.0 else round(1.5 * factor, 6)
        if cache_path.exists() and not force:
            c = json.loads(cache_path.read_text())
            if c.get("factor") == factor and c.get("gate_frac") == gf:
                stats = c["stats"]
                elapsed = c.get("elapsed_s")
                print("gate stats %s: cache hit (%.1fs)"
                      % (tag, elapsed or 0.0), flush=True)
            else:
                c = None
        else:
            c = None
        if c is None:
            cfg = dict(FIT.ABLATION_DEFAULTS)
            cfg["assign_mode"] = "local"
            if gf is not None:
                cfg["gate_frac"] = gf
            t0 = time.time()
            stats = FIT.stats_for(pairs, cfg, None, "raw_node_topology",
                                  workers=workers)
            elapsed = round(time.time() - t0, 1)
            c = {"factor": factor, "gate_frac": gf,
                 "effective_gate_frac": gf if gf is not None else 1.5,
                 "elapsed_s": elapsed, "stats": stats}
            cache_path.write_text(json.dumps(c))
            print("gate stats %s: %.1fs" % (tag, elapsed), flush=True)
        loo = FIT.loo_report(stats["node"], stats["edge"], stats["geom"], labs,
                             oa, ob, CAL.LOO_OBJECTS, bag=stats["bag"])
        edge = {ch: (loo.get(CAL.curve_key(ch, "edge")) or {}).get("mean_auc")
                for ch in CHANNELS}
        out[tag] = {
            "factor": factor,
            "gate_frac": gf,
            "effective_gate_frac": gf if gf is not None else 1.5,
            "stats_elapsed_s": elapsed,
            "edge_loo_auc": edge,
            "fused_loo_auc": (loo.get("fused") or {}).get("mean_auc"),
            "fused_weighted_loo_auc":
                (loo.get("fused_weighted") or {}).get("mean_auc"),
            "loo_all": loo,
        }
    return out


# -------------------------------------------------------------- report
def _fmt_score(t: Optional[Mapping[str, Any]]) -> str:
    if not t:
        return "-"
    w3 = t.get("within_top3_auc")
    return "%s/%s/%s" % (t.get("instance_top1", t.get("top1", "-")),
                         t.get("class_top1", "-"),
                         "-" if w3 is None else ("%.4f" % float(w3)))


def _baseline_stub(rel_path: str, arm_label: str, source: str
                   ) -> Tuple[str, Dict[str, Any]]:
    doc = json.loads((ROOT / rel_path).read_text())
    return arm_label, {
        "source": source,
        "frozen": True,
        "wall_s": round(float(doc.get("seconds", 0.0)), 1),
        "suite_summaries": doc["suites"],
    }


def build_report(results: Mapping[str, Any], gate: Mapping[str, Any]) -> None:
    arms: List[Tuple[str, Dict[str, Any]]] = []
    existing = [
        ("v2.3_baseline_union_best", "Topology/m70_dev_eval_v23.json",
         "frozen a6f1429 union_best"),
        ("v2.3_baseline_local", "Topology/m70_dev_eval_v23_local.json",
         "frozen a6f1429 assign_mode=local"),
        ("v2.3_baseline_nobag", "Topology/m70_dev_eval_v23_nobag.json",
         "frozen a6f1429 --no-bag --no-relational"),
        ("v2.3_baseline_vsim_static",
         "Topology/m70_dev_eval_v23_vsim_static.json",
         "frozen a6f1429 vsim_static"),
    ]
    for label, rel, src in existing:
        arms.append(_baseline_stub(rel, label, src))
    for rec in results.get("arms", []):
        arms.append((rec["name"], {"source": "v2.3.1 runner",
                                   "frozen": False,
                                   "wall_s": rec.get("wall_s"),
                                   "overrides": rec.get("overrides") or {},
                                   "suite_summaries":
                                       rec["suite_summaries"]}))

    lines: List[str] = []
    lines.append("# M70 v2.3.1 arms — side-by-side scorers "
                 "(DEV16, 64-view library)\n")
    lines.append("Generated by `work/tools/m70_v231_experiments.py`. "
                 "Frozen reference: tag `v2.3-baseline` (`a6f1429`). "
                 "DEV16 is report-only; all calibration/fusion fits use "
                 "fit32 only. Scorer cells are "
                 "`instance_top1/class_top1/w3_auc`. `co_present_frac`, "
                 "`in_gate_frac` and `mean_matched_pair_count` are matching "
                 "diagnostics averaged over the 16 queries in the suite; "
                 "runtime is the suite `runtime.total_s` (sum of per-query "
                 "match seconds).\n")
    header = ("| arm | suite | coarse_gate | llr_soft | llrw_soft | "
              "logistic_soft | co_present_frac | in_gate_frac | "
              "matched_pairs | runtime_s |")
    sep = "|---|---|---|---|---|---|---|---|---|---|"
    for suite_name in ("m65_protocol_query", "m61_multiview_query"):
        lines.append("\n## %s\n" % suite_name)
        lines.append(header)
        lines.append(sep)
        for label, rec in arms:
            s = (rec["suite_summaries"] or {}).get(suite_name)
            if not s:
                continue
            st = s.get("scorers_table") or {}
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                         % (label, suite_name,
                            _fmt_score(st.get("coarse_gate")),
                            _fmt_score(st.get("llr_soft")),
                            _fmt_score(st.get("llrw_soft")),
                            _fmt_score(st.get("logistic_soft")),
                            s.get("mean_co_present_frac", "-"),
                            s.get("mean_in_gate_frac", "-"),
                            s.get("mean_matched_pair_count", "-"),
                            (s.get("runtime") or {}).get("total_s", "-")))

    # Standardized vs unstandardized fusion summary + coefficients
    lines.append("\n## Logistic fusion — standardized vs unstandardized\n")
    lines.append("| profile | fit | l2 | OOF AUC | fold AUCs | coef space |")
    lines.append("|---|---|---|---|---|---|")
    for pname in ("profile", "nobag", "vsim"):
        pf = (results.get("fusion") or {}).get(pname)
        if not pf:
            continue
        for tag, key in (("unstandardized", "raw_fit"),
                         ("standardized", "std_fit")):
            m = pf[key]
            lines.append("| %s | %s | %s | %s | %s | %s |"
                         % (pname, tag, m.get("l2"), m.get("oof_auc"),
                            json.dumps(m.get("fold_aucs"), sort_keys=True),
                            m.get("coef_space", "raw")))
    lines.append("\n### Learned fusion coefficients (all LLR profiles)\n")
    feature_order: List[str] = []
    for pname in ("profile", "nobag", "vsim"):
        pf = (results.get("fusion") or {}).get(pname)
        if not pf:
            continue
        for nme in pf["raw_fit"]["feature_names"]:
            if nme not in feature_order:
                feature_order.append(nme)
    lines.append("| feature | profile raw | nobag raw | vsim raw | "
                 "profile standardized | nobag standardized | "
                 "vsim standardized |")
    lines.append("|---|---|---|---|---|---|---|")

    def _coef(pname: str, key: str) -> Dict[str, float]:
        pf = (results.get("fusion") or {}).get(pname) or {}
        m = pf.get(key) or {}
        return {n: float(c) for n, c in zip(m.get("feature_names") or [],
                                            m.get("coef") or [])}
    for nme in feature_order:
        cells = []
        for pname in ("profile", "nobag", "vsim"):
            cells.append(_coef(pname, "raw_fit").get(nme))
        for pname in ("profile", "nobag", "vsim"):
            cells.append(_coef(pname, "std_fit").get(nme))
        lines.append("| %s | %s |" % (
            nme, " | ".join("-" if v is None else "%.4f" % v
                            for v in cells)))
    # Intercepts
    lines.append("| intercept | %s |" % " | ".join(
        "%.4f" % float((((results.get("fusion") or {}).get(p) or {})
                        .get("raw_fit") or {}).get("intercept", 0.0))
        + " / %.4f" % float((((results.get("fusion") or {}).get(p) or {})
                             .get("std_fit") or {}).get("intercept", 0.0))
        for p in ("profile", "nobag", "vsim")))

    # Gate sweep
    lines.append("\n## GATE_FRAC sweep (assign_mode=local)\n")
    lines.append("Default `GATE_FRAC = 1.5`; factors multiply that value. "
                 "Per-channel edge LOO AUCs come from fit32 600-pair stats "
                 "recomputed for the same gate factor; DEV16 metrics come "
                 "from the matching arms table above (current = "
                 "`v231_baseline_local_rerun`).\n")
    lines.append("| factor | gate_frac | BOUNDARY edge LOO AUC | "
                 "COLOUR edge | SURFACE edge | STRUCTURE edge | fused | "
                 "fused_weighted | stats_s |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for factor in GATE_FACTORS:
        tag = ("%g" % factor).replace(".", "p")
        g = (gate or {}).get(tag)
        if not g:
            continue
        e = g.get("edge_loo_auc") or {}
        lines.append("| %g | %s | %s | %s | %s | %s | %s | %s | %s |"
                     % (factor, g.get("effective_gate_frac"),
                        e.get("BOUNDARY"), e.get("COLOUR"),
                        e.get("SURFACE"), e.get("STRUCTURE"),
                        g.get("fused_loo_auc"),
                        g.get("fused_weighted_loo_auc"),
                        g.get("stats_elapsed_s")))
    # Gate DEV sweep rows only
    gate_arm_names = ["v231_baseline_local_rerun", "gate_0.7x_local",
                      "gate_0.5x_local", "gate_0.35x_local"]
    for suite_name in ("m65_protocol_query", "m61_multiview_query"):
        lines.append("\n### GATE_FRAC DEV16 — %s\n" % suite_name)
        lines.append(header)
        lines.append(sep)
        for gname in gate_arm_names:
            for rec in results.get("arms", []):
                if rec["name"] != gname:
                    continue
                s = (rec["suite_summaries"] or {}).get(suite_name)
                if not s:
                    continue
                st = s.get("scorers_table") or {}
                lines.append(
                    "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                    % (gname, suite_name,
                       _fmt_score(st.get("coarse_gate")),
                       _fmt_score(st.get("llr_soft")),
                       _fmt_score(st.get("llrw_soft")),
                       _fmt_score(st.get("logistic_soft")),
                       s.get("mean_co_present_frac", "-"),
                       s.get("mean_in_gate_frac", "-"),
                       s.get("mean_matched_pair_count", "-"),
                       (s.get("runtime") or {}).get("total_s", "-")))
    lines.append("\n## Notes\n")
    lines.append("- Frozen baseline files under `Topology/m70_dev_eval_v23*."
                 "json` and `Topology/m70_llr_profile.json` are unchanged. "
                 "Experiment runs loaded restamped copies under "
                 "`work/cache/m70/` because the v2.3.1 code digest differs "
                 "from the baseline stamp.\n")
    lines.append("- Tuned temperatures are applied via `temperature_override` "
                 "(read-only override of `READOUT_TEMPERATURE`); "
                 "`sharpening=0.5` is applied only in the combined arm. "
                 "Frozen curve coefficients were fit under the baseline "
                 "temperatures, so this is a clean single-change eval A/B.\n")
    lines.append("- Standardized fusion uses fold-local train-only mean/std "
                 "inside cross-fit selection; OOF AUC is unchanged vs raw "
                 "because standardization is a reparameterization, but the "
                 "learned coefficients are balanced and DEV logistic_soft "
                 "is measured explicitly.\n")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT_MD, flush=True)


# --------------------------------------------------------------- main
def main() -> int:
    argv = list(sys.argv[1:])
    workers = 4
    if "--workers" in argv:
        workers = int(argv[argv.index("--workers") + 1])
    force = "--force" in argv
    only = None
    if "--only" in argv:
        only = argv[argv.index("--only") + 1]
    do_eval = only in (None, "eval")
    do_gate = only in (None, "gate")
    do_report = only in (None, "report")

    CACHE.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    if OUT_JSON.exists():
        try:
            results = json.loads(OUT_JSON.read_text())
        except Exception:
            results = {}
    if "fusion" not in results or do_eval or force:
        print("fitting raw/standardized fusion for profile/nobag/vsim...",
              flush=True)
        results["fusion"] = fit_fusion_profiles()
        for pname, pf in results["fusion"].items():
            print("  %-7s raw_oof=%s std_oof=%s l2=%s"
                  % (pname, pf["raw_oof_auc"], pf["std_oof_auc"],
                     pf["std_fit"]["l2"]), flush=True)
    std_profile = CACHE / "v231_profile_std.json"
    restamp_profile(BASE_PROFILE, std_profile,
                    fusion_override=results["fusion"]["profile"]["std_fit"]) \
        if "profile" in results["fusion"] else None
    base_work = CACHE / "v231_profile_base.json"
    restamp_profile(BASE_PROFILE, base_work)

    arms_by_name = {a["name"]: a for a in results.get("arms", [])}
    if do_eval:
        cfg_local = dict(DE.DEFAULT_CFG)
        cfg_local["assign_mode"] = "local"
        arm_specs = [
            ("v231_baseline_local_rerun", base_work, cfg_local, {}, None),
            ("temps_only_local", base_work, cfg_local,
             {"temperature_override": TUNED_TEMPS, "sharpening": 1.0}, None),
            ("temps_sharp0.5_local", base_work, cfg_local,
             {"temperature_override": TUNED_TEMPS, "sharpening": 0.5}, None),
            ("std_logistic_local", std_profile, cfg_local, {},
             results["fusion"]["profile"]["std_fit"]),
            ("gate_0.7x_local", base_work, cfg_local,
             {"gate_frac": round(1.5 * 0.7, 6)}, None),
            ("gate_0.5x_local", base_work, cfg_local,
             {"gate_frac": round(1.5 * 0.5, 6)}, None),
            ("gate_0.35x_local", base_work, cfg_local,
             {"gate_frac": round(1.5 * 0.35, 6)}, None),
        ]
        for name, prof, cfg, ov, fm in arm_specs:
            rec = run_arm(name, prof, cfg, overrides=ov,
                          fusion_override=fm, workers=workers, force=force)
            arms_by_name[name] = rec
            results["arms"] = list(arms_by_name.values())
            OUT_JSON.write_text(json.dumps(results, indent=1,
                                           sort_keys=True))
    if do_gate:
        results["gate_sweep"] = gate_edge_loo(workers=workers, force=force)
        OUT_JSON.write_text(json.dumps(results, indent=1, sort_keys=True))
    if do_report:
        # Reload arms cache if only report was requested.
        if not results.get("arms"):
            loaded = []
            for name in ("v231_baseline_local_rerun", "temps_only_local",
                         "temps_sharp0.5_local", "std_logistic_local",
                         "gate_0.7x_local", "gate_0.5x_local",
                         "gate_0.35x_local"):
                p = CACHE / ("v231_arm_%s.json" % name)
                if p.exists():
                    loaded.append(json.loads(p.read_text()))
            results["arms"] = loaded
        if "gate_sweep" not in results:
            try:
                results["gate_sweep"] = gate_edge_loo(workers=workers,
                                                      force=False)
            except Exception:
                results["gate_sweep"] = {}
        results["gate_sweep"] = results.get("gate_sweep") or {}
        OUT_JSON.write_text(json.dumps(results, indent=1, sort_keys=True))
        build_report(results, results["gate_sweep"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
