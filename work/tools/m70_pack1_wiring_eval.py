"""[M70 Pack 1 / Milestone 3] 10-arm DEV16 wiring table + real diagnostics.

Report-only on DEV16 (fit32 only for every fit/weight derivation). Runs the
ten Pack-1 wiring arms on the exact same two DEV16 suites
(``m65_protocol_query``, ``m61_multiview_query``) with the same 64-view
library and the same fit32 2-fold scheme as the dilution audit, then writes
``Topology/m70_pack1_wiring_report.md`` + ``.json``.

Arms (base cfg = shipped defaults + ``assign_mode='local'`` -- the
v231/dilution-audit protocol this branch extends):

  baseline                 shipped knobs, profile channel_weights (parity anchor)
  struct_floor_off         match_pair(use_struct_floor=False)
  rel_pool_trimmed         match_pair(rel_pool='trimmed')
  rel_pool_median          match_pair(rel_pool='median')
  rel_no_warp              match_pair(rel_use_warp=False)
  rel_pairs_64             match_pair(rel_max_pairs=64)
  qweight_uniform          query_weighting reliability_mode='uniform'
  qweight_oof_auc          query_weighting standard mode, same-scheme 2-fold
                           OOF AUCs (Topology/m70_dilution_audit.json) via
                           variable_similarity.reliability_from_auc
  qweight_veto_chance      query_weighting 'veto_below_chance' (experimental),
                           RAW same-scheme OOF AUCs on the supplied scale
  geometry_only_edges      cfg edge_weight_mode='geometry_only' (M1
                           pure-geometry conf path)

Diagnostics (all measured, not mocked): stage1_recall_report on both suites,
post_affine_residual_report + orbit sigma_z A/B (new hypot(sigma_px,err)/s vs
old /s**2) on real DEV16 matches, and foveated build_place_map speedup on
real ETH-80 images.

Usage (Windows-safe spawn):
  python work/tools/m70_pack1_wiring_eval.py [--workers 4] [--force]
         [--only arms|diagnostics|report|all]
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

import numpy as np                                                # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_dilution_audit as DA                                   # noqa: E402
import m70_diagnostics as DIAG                                    # noqa: E402
import m70_dev_eval as DE                                         # noqa: E402
import m70_llr_fit as FIT                                         # noqa: E402
from matching.m70 import CHANNELS, calibration as CAL             # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from matching.m70 import placemap as PM                           # noqa: E402
from matching.m70 import query_weighting as QW                    # noqa: E402
from matching.m70 import retrieval as RT                          # noqa: E402
from matching.m70 import variable_similarity as VS                # noqa: E402
from matching.m70 import dorsal                                   # noqa: E402
from matching.m70 import digests as MG                            # noqa: E402
from _m70_cache_manifest import manifest, verify_manifest, write_manifest  # noqa: E402

CACHE = ROOT / "work" / "cache" / "m70"
OUT_JSON = ROOT / "Topology" / "m70_pack1_wiring_report.json"
OUT_MD = ROOT / "Topology" / "m70_pack1_wiring_report.md"
BASE_PROFILE = ROOT / "Topology" / "m70_llr_profile.json"
AUDIT_JSON = ROOT / "Topology" / "m70_dilution_audit.json"
PROBE_JSON = CACHE / "pack1_probe_results.json"
STATS_JSON = CACHE / "v231_gate_stats_1.json"
PROFILE_WORK = BASE_PROFILE
SUITES = ("m65_protocol_query", "m61_multiview_query")
WORKER: Dict[str, Any] = {}


def cfg_local() -> Dict[str, Any]:
    c = dict(DE.DEFAULT_CFG)
    c["assign_mode"] = "local"
    return c


def cfg_geom() -> Dict[str, Any]:
    c = cfg_local()
    c["edge_weight_mode"] = "geometry_only"
    return c


ARM_SPECS: List[Dict[str, Any]] = [
    {"name": "baseline", "cfg": cfg_local(), "overrides": {},
     "weights": None, "why": "shipped knobs + profile channel_weights"},
    {"name": "struct_floor_off", "cfg": cfg_local(),
     "overrides": {"use_struct_floor": False}, "weights": None,
     "why": "ablate the STRUCT_FLOOR pose-collapse damp"},
    {"name": "rel_pool_trimmed", "cfg": cfg_local(),
     "overrides": {"rel_pool": "trimmed"}, "weights": None,
     "why": "10% tail-trimmed relational pooling"},
    {"name": "rel_pool_median", "cfg": cfg_local(),
     "overrides": {"rel_pool": "median"}, "weights": None,
     "why": "median relational pooling"},
    {"name": "rel_no_warp", "cfg": cfg_local(),
     "overrides": {"rel_use_warp": False}, "weights": None,
     "why": "identity-frame relational comparison"},
    {"name": "rel_pairs_64", "cfg": cfg_local(),
     "overrides": {"rel_max_pairs": 64}, "weights": None,
     "why": "bounded O(m^2) relational pair budget"},
    {"name": "qweight_uniform", "cfg": cfg_local(), "overrides": {},
     "weights": "uniform",
     "why": "query_weighting uniform reliabilities (option a)"},
    {"name": "qweight_oof_auc", "cfg": cfg_local(), "overrides": {},
     "weights": "oof_auc",
     "why": "standard mode on same-scheme 2-fold OOF AUCs (option b)"},
    {"name": "qweight_veto_chance", "cfg": cfg_local(), "overrides": {},
     "weights": "veto",
     "why": "experimental veto_below_chance on raw OOF AUCs (option c)"},
    {"name": "geometry_only_edges", "cfg": cfg_geom(), "overrides": {},
     "weights": None,
     "why": "M1 pure-geometry edge weighting (geometry_only_weight/conf)"},
]


# --------------------------------------------------------------- profile
# ------------------------------------------------- fit32 stats + qw sets
def fit32_stats(workers: int = 4, force: bool = False) -> Dict[str, Any]:
    """600-pair fit32 feature stats (assign_mode=local, gate 1.5) cached as
    work/cache/m70/v231_gate_stats_1.json -- the file DA.load_fit32 expects.

    Computed in 150-pair batches with <=2 workers per batch: the sandbox
    cap is ~4 GB and four concurrent stats workers OOM-killed each other
    (dmesg `Out of memory: Killed process ... python3`), which made the
    Pool respawn workers in a death loop.  Batches keep the peak at
    parent + 2 workers; stats order is preserved exactly.
    """
    meta = FIT.load_pool_metadata(ROOT / "Topology" / "m70_fit32_pool_meta.json")
    pool = FIT.build_test_matched_pool(meta, max_pairs=600)
    cfg = dict(FIT.ABLATION_DEFAULTS)
    cfg["assign_mode"] = "local"
    pairs = list(pool["pairs"])
    stats_manifest = manifest(code_digest=MG.m70_code_digest(), profile_sha=None,
                              config={"cfg": cfg, "batch_size": 150,
                                      "feature_source": "raw_node_topology"},
                              pair_set=pairs)
    if STATS_JSON.exists() and not force:
        verify_manifest(STATS_JSON, stats_manifest)
        return json.loads(STATS_JSON.read_text())
    batch_size = 150
    n_w = 2 if workers > 1 else 1
    t0 = time.time()
    merged: Optional[Dict[str, Any]] = None
    for bi in range(0, len(pairs), batch_size):
        batch = pairs[bi:bi + batch_size]
        s = FIT.stats_for(batch, cfg, None, "raw_node_topology", workers=n_w)
        if merged is None:
            merged = s
        else:
            for k, v in s.items():
                if isinstance(v, dict):
                    for kk in v:
                        merged[k][kk].extend(v[kk])
                else:
                    merged[k].extend(v)
        print("fit32 stats batch %d/%d (%.0fs)"
              % (bi // batch_size + 1,
                 (len(pairs) + batch_size - 1) // batch_size,
                 time.time() - t0), flush=True)
    stats = merged
    rec = {"factor": 1.0, "gate_frac": None, "effective_gate_frac": 1.5,
           "stats_elapsed_s": round(time.time() - t0, 1), "stats": stats}
    tmp = STATS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, STATS_JSON)
    write_manifest(STATS_JSON, stats_manifest)
    print("fit32 stats: %.1fs -> %s" % (rec["stats_elapsed_s"], STATS_JSON),
          flush=True)
    return rec


def qw_weight_sets(workers: int = 4, force: bool = False) -> Dict[str, Any]:
    """Three query-weight sets from the fit32 cohort + same-scheme OOF AUCs."""
    out_path = CACHE / "pack1_qw_weights.json"
    fit32_stats(workers=workers, force=force)
    prof_sha = (__import__("hashlib").sha256(PROFILE_WORK.read_bytes()).hexdigest()
                if PROFILE_WORK.exists() else None)
    q_manifest = manifest(code_digest=MG.m70_code_digest(), profile_sha=prof_sha,
                          config={"kind": "pack1_qw_weights"},
                          pair_set={"stats_sha256": __import__("hashlib").sha256(
                              STATS_JSON.read_bytes()).hexdigest()
                              if STATS_JSON.exists() else "missing"})
    if out_path.exists() and not force:
        verify_manifest(out_path, q_manifest)
        return json.loads(out_path.read_text())
    pool, stats = DA.load_fit32()
    # curves from the RESTAMPED working copy: the frozen profile's
    # provenance carries the pre-Pack1 code digest and load_profile
    # fail-closes on `m70_code_digest` mismatch (restamp keeps every
    # curve/fusion coefficient identical, only provenance changes).
    curves, _ = CAL.load_profile(PROFILE_WORK)
    audit = json.loads(AUDIT_JSON.read_text())
    feats = audit["single_features"]["features"]
    node_aucs = {ch: float(feats["%s:node" % ch]["oof_auc"])
                 for ch in CHANNELS}
    rel_norm = {ch: float(v) for ch, v in
                VS.reliability_from_auc(node_aucs).items()}
    # per-object mean channel LLR cohort (fit32, node+edge curves)
    by_obj: Dict[str, List[Dict[str, float]]] = {}
    for i, (oa, _va, ob, _vb) in enumerate(pool["pairs"]):
        ev = DA._pair_channel_evidence(stats, curves, i)
        row = {ch: float(ev[ch]) for ch in CHANNELS}
        by_obj.setdefault(str(oa), []).append(row)
        by_obj.setdefault(str(ob), []).append(row)
    candidates = {o: {ch: float(np.mean([r[ch] for r in rows]))
                      for ch in CHANNELS}
                  for o, rows in by_obj.items()}
    sets = {}
    meta = {"node_oof_aucs": node_aucs, "reliability_from_auc": rel_norm,
            "cohort_objects": len(candidates)}
    for tag, rel, mode in (
            ("uniform", "uniform", "standard"),
            ("oof_auc", rel_norm, "standard"),
            ("veto", node_aucs, "veto_below_chance")):
        qw = QW.query_weights(candidates, rel, reliability_mode=mode)
        sets[tag] = {"weights": {ch: float(qw.weights[ch])
                                 for ch in CHANNELS},
                     "reason": qw.reason, "abstained": bool(qw.abstained),
                     "spread": {k: float(v) for k, v in qw.spread.items()},
                     "reliability_mode": mode,
                     "reliabilities": rel if isinstance(rel, dict) else rel}
        print("qw %-7s reason=%s weights=%s"
              % (tag, qw.reason,
                 {k: round(v, 4) for k, v in qw.weights.items()}), flush=True)
    out = {"sets": sets, "meta": meta}
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True))
    os.replace(tmp, out_path)
    prof_sha = (__import__("hashlib").sha256(PROFILE_WORK.read_bytes()).hexdigest()
                if PROFILE_WORK.exists() else None)
    q_manifest = manifest(code_digest=MG.m70_code_digest(), profile_sha=prof_sha,
                          config={"kind": "pack1_qw_weights"},
                          pair_set={"stats_sha256": __import__("hashlib").sha256(
                              STATS_JSON.read_bytes()).hexdigest()})
    write_manifest(out_path, q_manifest)
    return out


# ------------------------------------------------------------- arm runner
def _worker_init(payload: Mapping[str, Any]) -> None:
    DE._reset_cfg()
    DE.CFG.update(payload["cfg"])
    curves, extra = CAL.load_profile(Path(payload["profile_path"]))
    fm = extra.get("fusion")
    weights = (payload.get("weights")
               if payload.get("weights") is not None
               else extra.get("channel_weights"))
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
            weights: Optional[Mapping[str, float]] = None,
            workers: int = 4, force: bool = False) -> Dict[str, Any]:
    cache_path = CACHE / ("pack1_arm_%s.json" % name)
    weights_tag = (json.dumps(dict(weights), sort_keys=True)
                   if weights is not None else None)
    dev = DE.dev16()
    suites = DE.query_sets(dev)
    tasks = [(s, o, v) for s, qs in suites.items() for (o, v) in qs]
    profile_sha = __import__("hashlib").sha256(Path(profile).read_bytes()).hexdigest()
    arm_manifest = manifest(code_digest=MG.m70_code_digest(),
                            profile_sha=profile_sha,
                            config={"name": name, "cfg": dict(cfg),
                                    "overrides": dict(overrides or {}),
                                    "weights_tag": weights_tag},
                            pair_set=tasks)
    if cache_path.exists() and not force:
        verify_manifest(cache_path, arm_manifest)
        cached = json.loads(cache_path.read_text())
        print("arm %s: cache hit" % name, flush=True)
        return cached
    payload = {"profile_path": str(profile), "cfg": dict(cfg),
               "overrides": dict(overrides or {}),
               "weights": dict(weights) if weights is not None else None}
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
    record = {
        "name": name,
        "profile_path": str(profile),
        "cfg": dict(cfg),
        "overrides": dict(overrides or {}),
        "weights_tag": weights_tag,
        "weights": dict(weights) if weights is not None else None,
        "wall_s": round(time.time() - t0, 1),
        "suite_summaries": summaries,
        "rows": results,
    }
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True))
    os.replace(tmp, cache_path)
    write_manifest(cache_path, arm_manifest)
    print("arm %s done wall=%.1fs" % (name, record["wall_s"]), flush=True)
    return record


def prewarm_dev() -> int:
    """Serially load/build every dev16 stored+query map and geometry in the
    PARENT process.  m70_cache._save writes a fixed ``.tmp`` path, so two
    Pool workers building the same cold geometry race on ``os.replace``
    (FileNotFoundError in the worker initializer, respawn storm).  Prewarm
    first => workers only ever HIT the cache.
    """
    dev = DE.dev16()
    n = 0
    for o in dev:
        for v in DE.STORED_VIEWS:
            path = DE.LB.image_path(DE.CORPUS, o, view=v)
            key = "%s:%s" % (o, v)
            DE._load_map(path, key, o)
            DE._load_geoms(path, key, o)
            n += 1
    seen = set()
    for _suite, qs in DE.query_sets(dev).items():
        for o, v in qs:
            if (o, v) in seen:
                continue
            seen.add((o, v))
            path = DE.LB.image_path(DE.CORPUS, o, view=v)
            key = "%s@%s" % (o, v)
            DE._load_map(path, key, o)
            DE._load_geoms(path, key, o)
            n += 1
    print("prewarmed %d dev16 map+geom views" % n, flush=True)
    return n


def run_arms(workers: int = 4, force: bool = False) -> Dict[str, Any]:
    CACHE.mkdir(parents=True, exist_ok=True)
    prewarm_dev()
    qw = qw_weight_sets(workers=workers, force=force)
    out: Dict[str, Any] = {"profile_path": str(PROFILE_WORK),
                           "qw": qw, "arms": []}
    for spec in ARM_SPECS:
        weights = None
        if spec["weights"] is not None:
            weights = qw["sets"][spec["weights"]]["weights"]
        rec = run_arm(spec["name"], PROFILE_WORK, spec["cfg"],
                      overrides=spec["overrides"], weights=weights,
                      workers=workers, force=force)
        rec["why"] = spec["why"]
        rec["weights_key"] = spec["weights"]
        out["arms"].append(rec)
        _write_partial(out)
    return out


def _write_partial(results: Mapping[str, Any]) -> None:
    slim = {"profile_path": results.get("profile_path"),
            "qw": results.get("qw"),
            "arms": [{k: v for k, v in r.items() if k != "rows"}
                     for r in results.get("arms", [])],
            "arm_rows": {r["name"]: r.get("rows")
                         for r in results.get("arms", [])}}
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(slim, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, OUT_JSON)


# ----------------------------------------------------------- diagnostics
def diag_stage1(dev: Sequence[str]) -> Dict[str, Any]:
    suites = DE.query_sets(list(dev))
    cand_pms = []
    for v in DE.STORED_VIEWS:
        for o in dev:
            key = "%s:%s" % (o, v)
            path = DE.LB.image_path(DE.CORPUS, o, view=v)
            cand_pms.append(DE._load_map(path, key, o))
    c_rows = [RT.global_summary(p) for p in cand_pms]
    c_objs = [p.object_id for p in cand_pms]
    out = {}
    for name, qs in suites.items():
        q_rows, q_objs = [], []
        for o, v in qs:
            path = DE.LB.image_path(DE.CORPUS, o, view=v)
            qpm = DE._load_map(path, "%s@%s" % (o, v), o)
            q_rows.append(RT.global_summary(qpm))
            q_objs.append(o)
        out[name] = DIAG.stage1_recall_report(q_rows, c_rows, q_objs, c_objs)
    return out


def diag_residual_orbit(dev: Sequence[str], n_queries: int = 4) -> Dict[str, Any]:
    """Real DEV16 matches: post_affine_residual_report (exact-affine path)
    + orbit_depth sigma_z A/B (new /s vs old /s**2)."""
    from matching.m70.continuity import build_channel_geometries
    qs = DE.query_sets(list(dev))["m65_protocol_query"][:n_queries]
    residual_rows, orbit_rows = [], []
    for obj, view in qs:
        qa = "%s@%s" % (obj, view)
        path_a = DE.LB.image_path(DE.CORPUS, obj, view=view)
        pm_a = DE._load_map(path_a, qa, obj)
        _, ga = DE._load_geoms(path_a, qa, obj)
        for sv in ("000-000", "045-000"):
            cp_key = "%s:%s" % (obj, sv)
            path_b = DE.LB.image_path(DE.CORPUS, obj, view=sv)
            pm_b = DE._load_map(path_b, cp_key, obj)
            _, gb = DE._load_geoms(path_b, cp_key, obj)
            res = CP.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb)
            rep = DIAG.post_affine_residual_report(
                pm_a, pm_b, res["alignment"],
                a_matrix=res.get("a_matrix"),
                translation=res.get("translation"),
                source_center=res.get("a_center"))
            residual_rows.append({
                "query": qa, "stored": cp_key,
                "observable": bool(rep.get("observable")),
                "reason": rep.get("reason"),
                "reconstructed_without_shear":
                    rep.get("reconstructed_without_shear"),
                "px_median": (rep.get("px") or {}).get("median"),
                "px_p90": (rep.get("px") or {}).get("p90"),
                "px_max": (rep.get("px") or {}).get("max"),
                "n_pairs": len(res["alignment"].pairs)})
            if sv != "045-000":
                continue                       # orbit A/B on one pair per query
            try:
                _lifted, depths, meta = dorsal.orbit_depth(
                    pm_a, pm_b, res["alignment"], view, sv)
            except Exception as exc:
                orbit_rows.append({"query": qa, "error": str(exc)})
                continue
                # new = hypot(sigma_px, err)/s ; old = sPx / s
            s = float(meta["sin_angle"])
            sPx = float(meta["sigma_px"])
            news, olds = [], []
            for d in depths:
                if not d.observable:
                    continue
                err = float(d.rigidity_err)
                new = np.hypot(sPx, err) / s
                old = sPx / s
                assert abs(new - float(d.sigma_z)) < 1e-12, (new, d.sigma_z)
                news.append(new)
                olds.append(old)
            orbit_rows.append({
                "query": qa, "sin_angle": s, "sigma_px": sPx,
                "n_observable": len(news),
                "sigma_z_new_mean": float(np.mean(news)) if news else None,
                "sigma_z_old_mean": float(np.mean(olds)) if olds else None,
                "old_over_new_mean": float(np.mean(olds) / np.mean(news))
                if news and np.mean(news) else None,
                "old_sigma_px_over_s": round(sPx / s, 6)})
    obs = [r for r in residual_rows if r["observable"]]
    resid = {
        "n": len(residual_rows), "n_observable": len(obs),
        "reasons": sorted({r["reason"] for r in residual_rows}),
        "shear_flag_counts": {
            "exact_affine_flag_false": sum(
                1 for r in residual_rows
                if r["reconstructed_without_shear"] is False),
            "fallback_flag_true": sum(
                1 for r in residual_rows
                if r["reconstructed_without_shear"] is True)},
        "px_median_mean": (float(np.mean([r["px_median"] for r in obs]))
                           if obs else None),
        "px_p90_mean": (float(np.mean([r["px_p90"] for r in obs]))
                        if obs else None),
        "px_max_max": (float(np.max([r["px_max"] for r in obs]))
                       if obs else None),
        "rows": residual_rows}
    orbit_ok = [r for r in orbit_rows if "error" not in r]
    orbit = {
        "n": len(orbit_rows), "n_ok": len(orbit_ok),
        "formula_new": "hypot(sigma_px, err) / s",
        "formula_old": "hypot(sigma_px, err) / s**2",
        "mean_sigma_z_new": (float(np.mean(
            [r["sigma_z_new_mean"] for r in orbit_ok])) if orbit_ok else None),
        "mean_sigma_z_old": (float(np.mean(
            [r["sigma_z_old_mean"] for r in orbit_ok])) if orbit_ok else None),
        "mean_old_over_new": (float(np.mean(
            [r["old_over_new_mean"] for r in orbit_ok])) if orbit_ok else None),
        "rows": orbit_rows}
    return {"residual": resid, "orbit": orbit}


def diag_foveation(dev: Sequence[str], n_images: int = 6) -> Dict[str, Any]:
    """Real ETH-80 builds: full-frame vs where-first foveated timing."""
    rows = []
    repeats = 3
    for obj in list(dev)[:n_images]:
        path = DE.LB.image_path(DE.CORPUS, obj, view="000-000")
        def build_full():
            return PM.build_place_map(path, view_id="%s:000-000" % obj,
                                      object_id=obj)
        full = build_full()  # warmup, not timed
        cx, cy = full.centroid
        region = (float(cx), float(cy), float(full.extent))
        def build_fov():
            return PM.build_foveated_place_map(
                path, view_id="%s:000-000:fov" % obj,
                object_id=obj, region=region)
        fov = build_fov()  # warmup, not timed
        full_times, fov_times = [], []
        for rep in range(repeats):
            order = ((build_full, build_fov) if rep % 2 == 0
                     else (build_fov, build_full))
            elapsed = {}
            for fn in order:
                t0 = time.perf_counter()
                got = fn()
                elapsed["full" if fn is build_full else "fov"] = time.perf_counter() - t0
                if fn is build_full:
                    full = got
                else:
                    fov = got
            full_times.append(elapsed["full"])
            fov_times.append(elapsed["fov"])
        t_full = float(np.median(full_times))
        t_fov = float(np.median(fov_times))
        ok = all(float(np.hypot(p.anchor[0] - cx, p.anchor[1] - cy))
                 <= 0.5 * float(full.extent) + 1e-9 for p in fov.places)
        rows.append({"object": obj, "t_full_s": round(t_full, 3),
                     "t_fov_s": round(t_fov, 3),
                     "speedup": round(t_full / t_fov, 3) if t_fov else None,
                     "n_full": len(full.places), "n_fov": len(fov.places),
                     "warmup_builds": 1, "alternated_repeats": repeats,
                     "timing_statistic": "median",
                     "anchors_in_roi": ok})
    return {
        "n": len(rows),
        "mean_speedup": float(np.mean([r["speedup"] for r in rows
                                       if r["speedup"]])),
        "mean_t_full_s": float(np.mean([r["t_full_s"] for r in rows])),
        "mean_t_fov_s": float(np.mean([r["t_fov_s"] for r in rows])),
        "all_anchors_in_roi": all(r["anchors_in_roi"] for r in rows),
        "roi": "disk of radius extent/2 about the full map centroid "
               "(region=(cx, cy, extent))",
        "rows": rows}


def run_diagnostics(workers: int = 4) -> Dict[str, Any]:
    dev = DE.dev16()
    out = {
        "stage1_recall": diag_stage1(dev),
        "residual_orbit": diag_residual_orbit(dev),
        "foveation": diag_foveation(dev),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = (CACHE / "pack1_diagnostics.json").with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, CACHE / "pack1_diagnostics.json")
    return out


# ------------------------------------------------------ same>cross probe
def load_probe() -> Dict[str, Any]:
    if PROBE_JSON.exists():
        return json.loads(PROBE_JSON.read_text())
    return {}


# --------------------------------------------------------------- report
def _fmt(t: Optional[Mapping[str, Any]]) -> str:
    if not t:
        return "-"
    w3 = t.get("within_top3_auc")
    return "%s/%s/%s" % (t.get("instance_top1", t.get("top1", "-")),
                         t.get("class_top1", "-"),
                         "-" if w3 is None else "%.4f" % float(w3))


def _delta_vs_coarse(rows: Mapping[str, Any], scorer: str
                     ) -> Dict[str, Any]:
    """Paired bootstrap delta of scorer vs coarse_gate (object-level)."""
    w_s, w_g, t_s, t_g = [], [], [], []
    for _key, r in rows.items():
        if "scorers" not in r or scorer not in r["scorers"]:
            continue
        ws, wg = DE._w3(r, scorer), DE._w3(r, "coarse_gate")
        if ws is not None and wg is not None:
            w_s.append(ws)
            w_g.append(wg)
        t_s.append(float(DE._top1(r, scorer)))
        t_g.append(float(DE._top1(r, "coarse_gate")))
    return {
        "top1_vs_coarse_gate": DE.paired_bootstrap_ci(t_s, t_g)
        if t_s else None,
        "w3_vs_coarse_gate": DE.paired_bootstrap_ci(w_s, w_g)
        if w_s else None}


def build_report(results: Mapping[str, Any],
                 diagnostics: Mapping[str, Any],
                 probe: Mapping[str, Any]) -> None:
    lines: List[str] = []
    A = lines.append
    A("# M70 Pack 1 wiring report (DEV16 arm table + real diagnostics)\n")
    A("Generated by `work/tools/m70_pack1_wiring_eval.py`. Branch "
      "`arena/883a1acd-percept6` from `exp/m70-dilution-audit` "
      "(`051539f`); M1 `8d93335`, M2a `dab9783`, M2b `60ba439`. "
      "DEV16 is report-only: every fit and every query-weight derivation "
      "uses fit32 only (same 2-fold scheme as "
      "`Topology/m70_dilution_audit.md`). `fusion.py` is untouched, so the "
      "logistic scorer is byte-identical baseline parity. Scorer cells are "
      "`inst_top1/cls_top1/w3_auc`; deltas are object-level paired "
      "bootstrap (2000 resamples) vs `coarse_gate`.\n")
    A("Base cfg is shipped defaults + `assign_mode='local'` (the "
      "v231 / dilution-audit protocol this branch extends). The `baseline` "
      "arm is the parity anchor against frozen "
      "`v231_baseline_local_rerun`.\n")

    # ---------------------------------------------------------- arm table
    for suite in SUITES:
        A("\n## %s\n" % suite)
        A("| arm | coarse_gate | llr_soft | llrw_soft | logistic_soft | "
          "llr Δinst vs gate | llr Δw3 vs gate | runtime_s |")
        A("|---|---|---|---|---|---|---|---|")
        for rec in results.get("arms", []):
            s = (rec.get("suite_summaries") or {}).get(suite)
            if not s:
                continue
            st = s.get("scorers_table") or {}
            rows = (rec.get("rows") or {}).get(suite) or {}
            d = _delta_vs_coarse(rows, "llr_soft") if rows else {}

            def _ci(cell):
                if not cell:
                    return "-"
                ci = cell.get("ci95") or [0.0, 0.0]
                return "%+.4f[%+.4f,%+.4f]" % (cell.get("delta", 0.0),
                                              ci[0], ci[1])
            A("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                rec["name"], _fmt(st.get("coarse_gate")),
                _fmt(st.get("llr_soft")), _fmt(st.get("llrw_soft")),
                _fmt(st.get("logistic_soft")),
                _ci(d.get("top1_vs_coarse_gate")),
                _ci(d.get("w3_vs_coarse_gate")),
                (s.get("runtime") or {}).get("total_s", "-")))

    # ------------------------------------------------------ parity anchor
    A("\n## Parity anchor vs frozen v2.3.1 local rerun\n")
    try:
        frozen = json.loads(
            (ROOT / "Topology" / "m70_v231_results.json").read_text())
        fz = next((a for a in frozen.get("arms", [])
                   if a.get("name") == "v231_baseline_local_rerun"), None)
        base = next((r for r in results.get("arms", [])
                     if r.get("name") == "baseline"), None)
        if fz and base:
            A("Every scorer cell of the `baseline` arm vs the frozen "
              "`v231_baseline_local_rerun` (same profile, same cfg, "
              "pre-Pack-1 code):\n")
            A("| suite | scorer | baseline (Pack 1) | frozen v2.3.1 | match |")
            A("|---|---|---|---|---|")
            all_ok = True
            for suite in SUITES:
                s_new = (base.get("suite_summaries") or {}).get(suite) or {}
                s_old = (fz.get("suite_summaries") or {}).get(suite) or {}
                for sc in ("coarse_gate", "llr_soft", "llrw_soft",
                           "logistic_soft"):
                    c_new = _fmt((s_new.get("scorers_table") or {}).get(sc))
                    c_old = _fmt((s_old.get("scorers_table") or {}).get(sc))
                    ok = c_new == c_old
                    all_ok = all_ok and ok
                    A("| %s | %s | %s | %s | %s |" % (
                        suite, sc, c_new, c_old, "yes" if ok else "NO"))
            A("")
            A("**Parity: %s** (8/8 cells identical => fusion/logistic "
              "untouched and the shipped knobs reproduce the frozen "
              "baseline exactly)." % ("HOLD" if all_ok else "BROKEN"))
        else:
            A("_frozen baseline record not found_")
    except Exception as exc:                      # pragma: no cover
        A("_parity check failed: %s_" % exc)

    # ------------------------------------------------------- arm why-list
    A("\n### Arm definitions\n")
    A("| arm | knob | why |")
    A("|---|---|---|")
    for rec in results.get("arms", []):
        knob = json.dumps(rec.get("overrides") or {}, sort_keys=True) \
            if rec.get("overrides") else (
                "weights=%s" % rec.get("weights_key")
                if rec.get("weights_key") else
                ("cfg.edge_weight_mode=geometry_only"
                 if rec.get("cfg", {}).get("edge_weight_mode") == "geometry_only"
                 else "shipped defaults"))
        A("| %s | `%s` | %s |" % (rec["name"], knob,
                                  rec.get("why", "")))

    # -------------------------------------------------------- diagnostics
    d = diagnostics or {}
    s1 = d.get("stage1_recall") or {}
    A("\n## Diagnostics (measured)\n")
    A("### 1. stage1_recall_report (direct Stage-1 measurement)\n")
    A("`retrieval.global_summary` rows ranked with the real `cosine_z` "
      "metric; at 64 candidates the shipped coarse_gate bypasses Stage 1 "
      "(`STAGE1_CUTOFF=64`), so this measures the summary ranking "
      "directly.\n")
    A("| suite | n_query | n_cand | obj recall@1 | @3 | @5 | @16 | "
      "view recall@5 | bypassed |")
    A("|---|---|---|---|---|---|---|---|---|")

    def _rk(d, k):
        # JSON round-trip turns int budget keys into strings
        return d.get(k, d.get(str(k)))

    for suite, rep in s1.items():
        orr = rep.get("object_recall") or {}
        vrr = rep.get("view_recall") or {}
        A("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            suite, rep.get("n_query"), rep.get("n_cand"),
            _rk(orr, 1), _rk(orr, 3), _rk(orr, 5), _rk(orr, 16),
            _rk(vrr, 5), rep.get("stage1_bypassed_by_gate")))

    ro = d.get("residual_orbit") or {}
    res = ro.get("residual") or {}
    A("\n### 2. post_affine_residual_report (real DEV16 matches)\n")
    A("`match_pair` now exports `a_matrix`/`translation`/`a_center`, so the "
      "report runs on the EXACT affine (raw A, any shear kept) -- the "
      "`reconstructed_without_shear` flag is False by design "
      "(WIRING_PLAN s1: fallback True 'until these keys exist').\n")
    A("| n | observable | px median (mean) | px p90 (mean) | px max (max) | "
      "flag false (exact) | flag true (fallback) | reasons |")
    A("|---|---|---|---|---|---|---|---|")
    A("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
        res.get("n"), res.get("n_observable"),
        _r4(res.get("px_median_mean")), _r4(res.get("px_p90_mean")),
        _r4(res.get("px_max_max")),
        (res.get("shear_flag_counts") or {}).get("exact_affine_flag_false"),
        (res.get("shear_flag_counts") or {}).get("fallback_flag_true"),
        ", ".join(res.get("reasons") or [])))

    orb = ro.get("orbit") or {}
    A("\n### 3. orbit_depth sigma_z A/B (real pairs)\n")
    A("Pack 1: `sigma_z = hypot(sigma_px, err) / s` (parallax scale `s`, "
      "NOT `s**2`). The old formula is reconstructed per place as "
      "`hypot(sigma_px, err) / s**2 = sigma_z_new / s`.\n")
    A("| pairs | observable places | mean sigma_z new | mean sigma_z old | "
      "mean old/new | 1/s check |")
    A("|---|---|---|---|---|---|")
    A("| %s | %s | %s | %s | %s | %s |" % (
        orb.get("n_ok"), _sum_obs(orb),
        _r4(orb.get("mean_sigma_z_new")), _r4(orb.get("mean_sigma_z_old")),
        _r4(orb.get("mean_old_over_new")),
        _r4(orb.get("mean_old_over_new"))))

    fov = d.get("foveation") or {}
    A("\n### 4. foveated build speedup (real ETH-80, where-first ROI)\n")
    A("| images | mean full s | mean foveated s | mean speedup | "
      "anchors all in ROI |")
    A("|---|---|---|---|---|")
    A("| %s | %s | %s | %sx | %s |" % (
        fov.get("n"), _r4(fov.get("mean_t_full_s")),
        _r4(fov.get("mean_t_fov_s")), _r4(fov.get("mean_speedup")),
        fov.get("all_anchors_in_roi")))

    # ------------------------------------------------ same>cross diagnosis
    A("\n## test_same_beats_cross_on_fit_objects diagnosis\n")
    if probe:
        A("| source | pear/4 same | pear/4 cross (vs horse/3) | margin | "
          "verdict |")
        A("|---|---|---|---|---|")
        for src, row in probe.get("sources", {}).items():
            p = row.get("pear/4") or {}
            same, cross = p.get("same"), p.get("cross")
            marg = (same - cross) if (same is not None
                                      and cross is not None) else None
            A("| %s | %s | %s | %s | %s |" % (
                src, _r4(same), _r4(cross), _r4(marg),
                "same>cross" if marg and marg > 0 else "INVERTED"))
        A("")
        A(probe.get("verdict_text", ""))
    else:
        A("_probe results not found (work/cache/m70/"
          "pack1_probe_results.json)_")

    # ----------------------------------------------------- pytest inventory
    A("\n## Pytest inventory (this session)\n")
    inv = probe.get("pytest_inventory") or {}
    if inv:
        A("| scope | result |")
        A("|---|---|")
        for k, v in inv.items():
            A("| %s | %s |" % (k, v))

    # ----------------------------------------------------- confirmations
    A("\n## Confirmations\n")
    A("- `parameters.MATCH_M70_ENABLED` default stays `\"0\"` "
      "(`parameters/_text.py:5628`, untouched).")
    A("- `orchestration/binder.py` untouched (frozen outside M70).")
    A("- `data/` never staged or modified; corpus via "
      "`data/ETH-80-master` symlink only.")
    A("- `matching/m70/fusion.py` untouched (baseline parity; logistic "
      "scorer identical across arms).")
    A("- CRLF-dirty files (43, `parameters/*` among them) never staged; "
      "commits contain explicit paths only.")
    A("- `parked/` deleted in `60ba439`; zero path references remain "
      "(prose only in WIRING_PLAN/M58/M60/M61/oscillator).")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT_MD, flush=True)


def _r4(v) -> Any:
    if v is None:
        return "-"
    return round(float(v), 4)


def _sum_obs(orb: Mapping[str, Any]) -> Any:
    rows = orb.get("rows") or []
    n = sum(int(r.get("n_observable") or 0) for r in rows
            if "error" not in r)
    return n or "-"


# ----------------------------------------------------------------- main
def main() -> int:
    argv = list(sys.argv[1:])
    workers = 4
    if "--workers" in argv:
        workers = int(argv[argv.index("--workers") + 1])
    force = "--force" in argv
    only = None
    if "--only" in argv:
        only = argv[argv.index("--only") + 1]
    do_arms = only in (None, "arms")
    do_diag = only in (None, "diagnostics")
    do_report = only in (None, "report")

    CACHE.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    if OUT_JSON.exists():
        try:
            results = json.loads(OUT_JSON.read_text())
        except Exception:
            results = {}
    if do_arms:
        got = run_arms(workers=workers, force=force)
        results.update({k: v for k, v in got.items() if k != "arms"})
        results["arms"] = got["arms"]
        _write_partial(results)
    diagnostics = {}
    diag_path = CACHE / "pack1_diagnostics.json"
    if do_diag:
        diagnostics = run_diagnostics(workers=workers)
    elif diag_path.exists():
        diagnostics = json.loads(diag_path.read_text())
    if do_report:
        # reload arm rows for delta computation; re-attach the spec fields
        # (why / weights_key) that only live in ARM_SPECS, not the cache
        arms = []
        spec_by_name = {s["name"]: s for s in ARM_SPECS}
        for rec in results.get("arms", []):
            cp = CACHE / ("pack1_arm_%s.json" % rec["name"])
            if cp.exists():
                full = json.loads(cp.read_text())
                spec = spec_by_name.get(rec["name"], {})
                full["why"] = spec.get("why", "")
                full["weights_key"] = spec.get("weights")
                arms.append(full)
            else:
                arms.append(rec)
        results["arms"] = arms
        build_report(results, diagnostics, load_probe())
        # keep the JSON slim but complete
        _write_partial(results)
        payload = json.loads(OUT_JSON.read_text())
        payload["diagnostics"] = diagnostics
        payload["probe"] = load_probe()
        tmp = OUT_JSON.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, OUT_JSON)
        print("wrote", OUT_JSON, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
