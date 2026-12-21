"""M70 Pack-1 follow-up M1: TRUE per-query query_weighting (DEV16, report-only).

Fixes the static-fit32 mistake of `m70_pack1_wiring_eval.py` (weights derived
once on fit32, reused for every query).  Here EVERY one of the 16 candidate
objects is matched per query (64 views/query, cached) and each query derives
its OWN QueryWeights from its OWN 16-object calibrated channel-LLR matrix --
never fit32 labels, never another query's matrix.

Phases (run separately; capture needs warm map+geom caches):

    python3 work/tools/m70_true_qweight_eval.py --only capture --tag base
    python3 work/tools/m70_true_qweight_eval.py --only capture --tag geo
    python3 work/tools/m70_true_qweight_eval.py --only capture --tag geo_rel
    python3 work/tools/m70_true_qweight_eval.py --only report

    base    shipped cfg (assign_mode=local)            -- weights arms
    geo     + geometry_only_edges                     -- M1 point 4
    geo_rel + geometry_only_edges + _rel_pool=median  -- M1 point 4

Outputs (compact -- summary tables + per-query flips/vectors only, no raw
arm dumps): work/cache/m70/trueq_<tag>.json (captures) and
Topology/m70_true_qweight_results.json (report).

Hard rules: MATCH_M70_ENABLED defaults "0" (set True here only, in-process);
never touches data/ or orchestration/binder.py; no CONFIRM.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m70_dev_eval as DE                                         # noqa: E402
import m70_pack1_wiring_eval as WE                                # noqa: E402
from matching.m70 import CHANNELS, calibration as CAL             # noqa: E402
from matching.m70 import digests as MG                            # noqa: E402
from _m70_cache_manifest import manifest, verify_manifest, write_manifest  # noqa: E402
from matching.m70 import query_weighting as QW                    # noqa: E402
from matching.m70 import retrieval as RT                          # noqa: E402
from matching.m70 import variable_similarity as VS                # noqa: E402

CACHE = ROOT / "work" / "cache" / "m70"
OUT_JSON = ROOT / "Topology" / "m70_true_qweight_results.json"
AUDIT_JSON = ROOT / "Topology" / "m70_dilution_audit.json"
WIRING_REPORT = ROOT / "Topology" / "m70_pack1_wiring_report.json"
PROFILE_PATH = (ROOT / "Topology" / "m70_llr_profile_clean.json"
                if (ROOT / "Topology" / "m70_llr_profile_clean.json").exists()
                else WE.PROFILE_WORK)

#: capture tags -> cfg additions + match_overrides (same mechanism as
#: m70_pack1_wiring_eval ARM_SPECS: geometry_only rides CFG
#: edge_weight_mode, rel_pool rides match_overrides)
CAPTURE_SPECS: Dict[str, Dict[str, Any]] = {
    "base":    {"cfg": {}, "overrides": {},
                "why": "shipped cfg (assign_mode=local)"},
    "geo":     {"cfg": {"edge_weight_mode": "geometry_only"},
                "overrides": {},
                "why": "M1 point 4: pure-geometry edge weighting"},
    "geo_rel": {"cfg": {"edge_weight_mode": "geometry_only"},
                "overrides": {"rel_pool": "median"},
                "why": "M1 point 4: geometry_only + relational pool median"},
}

#: alpha grid for M1 point 2 (alpha_mode fixed/cohort_scaled).
ALPHA_GRID = (0.25, 0.5, 0.75, 1.0)
ALPHA_MODES = ("fixed", "cohort_scaled")

TAGS = ("base", "geo", "geo_rel")
SUITES = ("m65_protocol_query", "m61_multiview_query")


# ------------------------------------------------------------ capture phase
_W: Dict[str, Any] = {}


def _cap_init(payload: Mapping[str, Any]) -> None:
    """Per-worker: shipped cfg + restamped profile + all 64 cand views."""
    DE._reset_cfg()
    DE.CFG.update(payload["cfg"])
    curves, extra = CAL.load_profile(Path(payload["profile_path"]))
    _W["curves"] = curves
    _W["fm"] = extra.get("fusion")
    dev = DE.dev16()
    cand: Dict[Tuple[str, str], Tuple[Any, Any, Any]] = {}
    for o in dev:
        for v in DE.STORED_VIEWS:
            key = "%s:%s" % (o, v)
            path = DE.LB.image_path(DE.CORPUS, o, view=v)
            cp = DE._load_map(path, key, o)
            _, gb = DE._load_geoms(path, key, o)
            try:
                pf = DE.RT.place_features(cp)
            except Exception:
                pf = None
            cand[(o, v)] = (cp, gb, pf)
    _W["cand"] = cand
    _W["dev"] = dev


def _cap_query(task: Tuple[str, str, str, str]) -> Tuple[str, Dict[str, Any]]:
    """Match ONE query against ALL 16 objects x 4 stored views; keep the
    per-channel calibrated evidence (weights applied later, on the fly)."""
    tag, suite, o, v = task
    spec = CAPTURE_SPECS[tag]
    cfg = dict(DE.CFG)
    cfg.update(spec["cfg"])
    mkw = dict(spec["overrides"])
    key = "%s:%s" % (o, v)
    path = DE.LB.image_path(DE.CORPUS, o, view=v)
    qpm = DE._load_map(path, key, o)
    ga = DE._load_geoms(path, key, o)[1]
    qf = DE.RT.place_features(qpm)
    #: cand order must match DE.eval_query EXACTLY (view-major) or gate
    #: index tie-breaks diverge: for sv in STORED_VIEWS for o in dev.
    cand_pms, cand_specs = [], []
    for cv in DE.STORED_VIEWS:
        for co in _W["dev"]:
            cand_pms.append(_W["cand"][(co, cv)][0])
            cand_specs.append((co, cv))
    # gate: coarse_gate over all 64 views (scorers for gate/coarse_gate)
    top, gscores = DE.RT.coarse_gate(qpm, cand_pms, top_m=len(cand_pms))
    gate_order, seen = [], set()
    for j in top:
        co = cand_specs[int(j)][0]
        if co not in seen:
            gate_order.append(co)
            seen.add(co)
    for co in _W["dev"]:
        if co not in seen:
            gate_order.append(co)
    gate_score = {co: float(max(gscores[i] for i, sp in enumerate(cand_specs)
                                if sp[0] == co))
                  for co in _W["dev"]}
    selected = gate_order[:3]
    objs: Dict[str, Any] = {}
    for co in _W["dev"]:
        per_view: Dict[str, Any] = {}
        for cv in DE.STORED_VIEWS:
            cp, gb, pf = _W["cand"][(co, cv)]
            #: exact kwarg set + bag semantics of DE.eval_query
            res = DE.CP.match_pair(
                qpm, cp, geoms_a=ga, geoms_b=gb,
                vote_mode=cfg["vote_mode"],
                edge_weight_mode=cfg["edge_weight_mode"],
                refine_mode=cfg["refine_mode"],
                kind_mode=cfg["kind_mode"],
                assign_mode=cfg.get("assign_mode", "union_best"),
                vsim=None, vsim_mode=cfg["vsim_mode"], **mkw)
            sc = res["scores"]
            bag = None
            if qf is not None:
                if pf is None:
                    bag = 0.0
                else:
                    bag = 1.0 / (1.0 + DE.RT.chamfer_distance(qf, pf))
            # weights=None -> per_ch holds the RAW calibrated channel LLRs;
            # our own weight vector is applied later (fused_w = sum w*ch/sum w).
            ev = DE.view_evidence(
                res, _W["curves"], None, False, bag=bag,
                coverage=float(sc.get("coverage", 0.0)),
                matched_count=float(sc.get("matched_pair_count",
                                           res.get("n_matched", 0))),
                relational=float(sc.get("relational", 0.0)),
                fusion_model=_W["fm"])
            per_view[cv] = {
                "ch": {ch: float(ev[ch]) for ch in CHANNELS},
                "logistic": (None if ev.get("logistic") is None
                             else float(ev["logistic"])),
                "bag": None if bag is None else float(bag),
            }
        objs[co] = per_view
    return "%s|%s@%s" % (suite, o, v), {
        "tag": tag, "suite": suite, "query": "%s@%s" % (o, v),
        "cfg": {k: cfg[k] for k in ("edge_weight_mode", "assign_mode",
                                    "vote_mode", "refine_mode", "kind_mode")
                if k in cfg},
        "overrides": mkw,
        "gate_order": gate_order, "selected": selected,
        "gate": gate_score, "objs": objs,
    }


def capture(tag: str, workers: int = 2, force: bool = False) -> Path:
    out_path = CACHE / ("trueq_%s.json" % tag)
    assert tag in CAPTURE_SPECS, tag
    suites = DE.query_sets(DE.dev16())
    tasks = [(tag, suite, o, v)
             for suite in SUITES for (o, v) in suites[suite]]
    profile_sha = __import__("hashlib").sha256(PROFILE_PATH.read_bytes()).hexdigest()
    capture_manifest = manifest(
        code_digest=MG.m70_code_digest(), profile_sha=profile_sha,
        config={"tag": tag, "cfg": CAPTURE_SPECS[tag]["cfg"]},
        pair_set=tasks)
    if out_path.exists() and not force:
        verify_manifest(out_path, capture_manifest)
        print("capture %s: manifest-verified cache hit" % tag, flush=True)
        return out_path
    CACHE.mkdir(parents=True, exist_ok=True)
    #: M3 baseline cfg = cfg_local(): DEFAULT_CFG + assign_mode local
    #(DEFAULT alone is union_best -- that slipped into run #1).
    eff_cfg = {"assign_mode": "local", **CAPTURE_SPECS[tag]["cfg"]}
    payload = {"cfg": eff_cfg, "profile_path": str(PROFILE_PATH)}
    t0 = time.time()
    out: Dict[str, Any] = {"tag": tag,
                           "why": CAPTURE_SPECS[tag]["why"],
                           "cfg": eff_cfg,
                           "overrides": CAPTURE_SPECS[tag]["overrides"],
                           "profile_path": str(PROFILE_PATH),
                           "rows": {}}
    with Pool(workers, initializer=_cap_init, initargs=(payload,)) as pool:
        for i, (k, row) in enumerate(
                pool.imap_unordered(_cap_query, tasks, chunksize=1), 1):
            out["rows"][k] = row
            print("  [%d/%d] %s" % (i, len(tasks), k), flush=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, sort_keys=True))
    os.replace(tmp, out_path)
    write_manifest(out_path, capture_manifest)
    print("capture %s: %d queries in %.1fs -> %s"
          % (tag, len(out["rows"]), time.time() - t0, out_path), flush=True)
    return out_path


# ------------------------------------------------------------- report phase
def _load_capture(tag: str) -> Dict[str, Any]:
    path = CACHE / ("trueq_%s.json" % tag)
    assert path.exists(), "missing capture %s (run --only capture)" % path
    return json.loads(path.read_text())


def _static_sets() -> Dict[str, Dict[str, float]]:
    """Static fit32 weight sets from the committed M3 report (control)."""
    doc = json.loads(WIRING_REPORT.read_text())
    return {k: {ch: float(w) for ch, w in v["weights"].items()}
            for k, v in doc["qw"]["sets"].items()}


def _reliabilities() -> Tuple[Dict[str, float], Dict[str, float]]:
    """(rel_norm, node_aucs) from the committed dilution audit (fit32
    same-scheme 2-fold OOF AUCs -- never per-query, never LOO-21)."""
    audit = json.loads(AUDIT_JSON.read_text())
    feats = audit["single_features"]["features"]
    node_aucs = {ch: float(feats["%s:node" % ch]["oof_auc"])
                 for ch in CHANNELS}
    rel_norm = {ch: float(v)
                for ch, v in VS.reliability_from_auc(node_aucs).items()}
    return rel_norm, node_aucs


def per_query_weights(cand: Dict[str, Dict[str, float]],
                      rel_norm: Dict[str, float],
                      node_aucs: Dict[str, float],
                      static: Dict[str, Dict[str, float]]
                      ) -> Dict[str, Dict[str, float]]:
    """All M1 weight variants for ONE query's own 16-object matrix."""
    out: Dict[str, Dict[str, float]] = {}
    out["qw_per_query_uniform"] = {
        ch: float(QW.query_weights(cand, "uniform").weights[ch])
        for ch in CHANNELS}
    oof = QW.query_weights(cand, rel_norm)
    out["qw_per_query_oof_auc"] = {ch: float(oof.weights[ch])
                                   for ch in CHANNELS}
    for a in ALPHA_GRID:
        for m in ALPHA_MODES:
            qw = QW.query_weights(cand, rel_norm, alpha=a, alpha_mode=m)
            out["qw_grid_a%g_%s" % (a, m)] = {ch: float(qw.weights[ch])
                                              for ch in CHANNELS}
    veto = QW.query_weights(cand, node_aucs,
                            reliability_mode="veto_below_chance")
    out["qw_per_query_veto"] = {ch: float(veto.weights[ch])
                                for ch in CHANNELS}
    out["qw_static_fit32"] = dict(static["oof_auc"])
    return out


def _fused_w(row: Mapping[str, Any], w: Mapping[str, float]) -> float:
    den = sum(w.values())
    return float(sum(w[ch] * row["ch"][ch] for ch in CHANNELS) / den)


def _soft(vals: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return float(RT.soft_pool(vals))


def _obj_scores(ev: Mapping[str, Any],
                w: Optional[Mapping[str, float]]) -> Dict[str, Any]:
    """One scorer's object scores over ALL 16 objects (full cohort)."""
    scores: Dict[str, Any] = {}
    for o, per_view in ev["objs"].items():
        if w is None:                      # unweighted fused LLR
            vals = [float(np.mean([per_view[v]["ch"][ch]
                                   for ch in CHANNELS]))
                    for v in DE.STORED_VIEWS]
        else:
            vals = [_fused_w(per_view[v], w) for v in DE.STORED_VIEWS]
        scores[o] = _soft(vals)
    return scores


def _pool_ev(ev: Mapping[str, Any], field: str) -> Dict[str, Any]:
    """Soft-pooled per-view auxiliary scores (logistic / bag)."""
    return {o: _soft([per_view[v].get(field)
                      for v in DE.STORED_VIEWS])
            for o, per_view in ev["objs"].items()}


def _slice(scores: Mapping[str, Any], truth: str,
           selected: List[str]) -> Dict[str, Any]:
    """Top_m=3 slice cells (M3 semantics): prediction among gate top-3,
    w3 = within-top-3 AUC over the selected impostors."""
    scd = {k: v for k, v in scores.items()
           if k in selected and v is not None}
    if not scd:
        return {"inst": 0, "cls": 0, "w3": None, "pred": None}
    #: same tie-break as DE.eval_query predictions: (-score, key)
    pred = sorted(scd, key=lambda k: (-scd[k], k))[0]
    cls = int(pred.split("/")[0] == truth.split("/")[0])
    if truth in scd:
        t = scd[truth]
        imps = [scd[o] for o in selected if o != truth and o in scd]
        w3 = (float(np.mean([(t > x) + 0.5 * (t == x) for x in imps]))
              if imps else None)
    else:
        w3 = None
    return {"inst": int(pred == truth), "cls": cls, "w3": w3, "pred": pred}


def _full16(scores: Mapping[str, Any], truth: str,
            gate_order: List[str]) -> Dict[str, Any]:
    rank, _auc, n = DE.rank_metrics(scores, truth, gate_order)
    return {"rank": rank, "mrr": (None if not rank else 1.0 / rank),
            "top1": int(rank == 1), "n_scored": n}


def report(workers_note: str = "") -> Dict[str, Any]:
    curves, extra = CAL.load_profile(PROFILE_PATH)
    static = _static_sets()
    rel_norm, node_aucs = _reliabilities()
    caps = {t: _load_capture(t) for t in TAGS}
    # BAG_only comparator: calibrate the captured raw chamfer bag through
    # the profile's BAG curve (falls back to raw when the curve is absent).
    kb = CAL.curve_key(CAL.BAG_CHANNEL, "bag")
    bag_calibrated = kb in curves
    if bag_calibrated:
        for cap in caps.values():
            for row in cap["rows"].values():
                for per_view in row["objs"].values():
                    for cell in per_view.values():
                        if cell.get("bag") is not None:
                            cell["bag"] = float(
                                curves[kb].score(cell["bag"]))
    m3 = json.loads(WIRING_REPORT.read_text())
    # M3 baseline cells (profile weights) for the parity line
    m3_cells = {}
    for rec in m3.get("arms", []):
        if rec.get("name") == "baseline":
            for suite, s in (rec.get("suite_summaries") or {}).items():
                m3_cells[suite] = (s.get("scorers_table") or {}).get(
                    "llrw_soft")

    out: Dict[str, Any] = {
        "meta": {
            "what": "M70 Pack-1 M1: TRUE per-query query_weighting",
            "report_only_dev16": True,
            "n_queries": {s: len(DE.query_sets(DE.dev16())[s])
                          for s in SUITES},
            "candidates_per_query": 16,
            "views_per_object": 4,
            "matches_per_query": 64,
            "static_control_from": str(WIRING_REPORT.name),
            "reliabilities": "fit32 same-scheme 2-fold OOF AUCs "
                             "(Topology/m70_dilution_audit.json)",
            "bag_only": ("soft-pool of profile BAG-curve calibrated "
                         "chamfer bag" if bag_calibrated
                         else "soft-pool of raw 1/(1+chamfer)"),
            "profile": str(PROFILE_PATH.name),
            "tags": {t: CAPTURE_SPECS[t]["why"] for t in TAGS},
            "workers_note": workers_note,
        },
        "parity": {},
        "cells": {},
        "deltas": {},
        "flips": {},
        "weight_variation": {},
        "weight_vectors": {},
        "veto_renorm": {},
    }

    for tag in TAGS:
        out["cells"][tag] = {}
        out["deltas"][tag] = {}
        out["flips"][tag] = {}
        for suite in SUITES:
            queries = DE.query_sets(DE.dev16())[suite]
            capsuite = {k: v for k, v in caps[tag]["rows"].items()
                        if k.startswith(suite + "|")}
            assert len(capsuite) == len(queries), (tag, suite,
                                                   len(capsuite))
            # per-query variants + scores
            per_q = []
            for (o, v) in queries:
                key = "%s|%s@%s" % (suite, o, v)
                row = capsuite[key]
                truth = o
                cand = {co: {ch: float(np.mean(
                    [row["objs"][co][sv]["ch"][ch]
                     for sv in DE.STORED_VIEWS]))
                    for ch in CHANNELS}
                    for co in row["objs"]}
                wvars = per_query_weights(cand, rel_norm, node_aucs, static)
                scorer_scores = {
                    "coarse_gate": dict(row["gate"]),
                    "bag_only": _pool_ev(row, "bag"),
                    "logistic_soft": _pool_ev(row, "logistic"),
                    "llr_unweighted": _obj_scores(row, None),
                }
                for vname, w in wvars.items():
                    scorer_scores[vname] = _obj_scores(row, w)
                per_q.append({"query": "%s@%s" % (o, v), "truth": truth,
                              "selected": row["selected"],
                              "gate_order": row["gate_order"],
                              "weights": wvars,
                              "scores": scorer_scores})

            # baseline = profile channel_weights (M3 baseline arm)
            baseline = "qw_profile_baseline"
            pw = {ch: float(extra["channel_weights"][ch])
                  for ch in CHANNELS}
            for r in per_q:
                row = capsuite["%s|%s" % (suite, r["query"])]
                r["scores"][baseline] = _obj_scores(row, pw)

            variant_names = ([baseline, "qw_per_query_uniform",
                             "qw_per_query_oof_auc", "qw_per_query_veto",
                             "qw_static_fit32"]
                            + ["qw_grid_a%g_%s" % (a, m)
                               for a in ALPHA_GRID for m in ALPHA_MODES]
                            + ["llr_unweighted", "bag_only",
                               "logistic_soft", "coarse_gate"])
            # de-dup (grid a0.5 fixed == oof_auc by construction)
            seen, vnames = set(), []
            for n in variant_names:
                if n not in seen:
                    seen.add(n)
                    vnames.append(n)

            cells: Dict[str, Any] = {}
            per_query_cells: Dict[str, List[Dict[str, Any]]] = {}
            for vname in vnames:
                sl = {"inst": 0, "cls": 0, "w3s": []}
                f16 = {"top1": 0, "mrrs": [], "ranks": []}
                pc = []
                for r in per_q:
                    s = r["scores"].get(vname)
                    if s is None:
                        continue
                    a = _slice(s, r["truth"], r["selected"])
                    b = _full16(s, r["truth"], r["gate_order"])
                    sl["inst"] += a["inst"]
                    sl["cls"] += a["cls"]
                    if a["w3"] is not None:
                        sl["w3s"].append(a["w3"])
                    f16["top1"] += b["top1"]
                    if b["mrr"] is not None:
                        f16["mrrs"].append(b["mrr"])
                    if b["rank"] is not None:
                        f16["ranks"].append(b["rank"])
                    pc.append({"query": r["query"], "truth": r["truth"],
                               "preds": {vname: a["pred"]},
                               "inst": a["inst"], "cls": a["cls"],
                               "w3": a["w3"], "rank": b["rank"],
                               "mrr": b["mrr"]})
                n = len(pc)
                cells[vname] = {
                    "slice": {"inst": sl["inst"], "cls": sl["cls"],
                              "n": n,
                              "w3": (round(float(np.mean(sl["w3s"])), 4)
                                     if sl["w3s"] else None)},
                    "full16": {"top1": f16["top1"], "n": n,
                               "mrr": (round(float(np.mean(f16["mrrs"])), 4)
                                       if f16["mrrs"] else None),
                               "mean_rank": (round(float(np.mean(
                                   f16["ranks"])), 3)
                               if f16["ranks"] else None)},
                }
                per_query_cells[vname] = {r["query"]: r for r in pc}
            out["cells"][tag][suite] = cells

            # ---- paired bootstrap deltas (slice inst/w3 + full16 top1)
            qorder = ["%s@%s" % (o, v) for (o, v) in queries]

            def series(vname: str, field: str) -> List[float]:
                d = per_query_cells[vname]
                return [(d[q].get(field) if q in d else None)
                        if (q in d and d[q].get(field) is not None)
                        else np.nan
                        for q in qorder]

            def bs(a: List[float], b: List[float]) -> Dict[str, Any]:
                a = np.asarray(a, dtype=float)
                b = np.asarray(b, dtype=float)
                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() == 0:
                    return {"delta": None, "ci95": None}
                return DE.paired_bootstrap_ci(a[m], b[m])

            deltas: Dict[str, Any] = {}
            for vname in vnames:
                if vname in ("coarse_gate",):
                    continue
                deltas[vname] = {
                    "slice_inst_vs_coarse_gate": bs(
                        series(vname, "inst"),
                        series("coarse_gate", "inst")),
                    "slice_w3_vs_coarse_gate": bs(
                        series(vname, "w3"),
                        series("coarse_gate", "w3")),
                    "slice_inst_vs_baseline": bs(
                        series(vname, "inst"),
                        series(baseline, "inst")),
                    "slice_w3_vs_baseline": bs(
                        series(vname, "w3"),
                        series(baseline, "w3")),
                    "full16_top1_vs_coarse_gate": bs(
                        series(vname, "top1"),
                        series("coarse_gate", "top1")),
                    "full16_top1_vs_baseline": bs(
                        series(vname, "top1"),
                        series(baseline, "top1")),
                }
            out["deltas"][tag][suite] = deltas

            # ---- flips vs baseline / bag_only / coarse_gate (slice preds)
            flips: Dict[str, Any] = {}
            for vname in vnames:
                if vname in (baseline, "coarse_gate", "bag_only"):
                    continue
                f = {}
                for comp in (baseline, "bag_only", "coarse_gate"):
                    lst = []
                    mine_d, ref_d = per_query_cells[vname], per_query_cells[comp]
                    assert set(mine_d) == set(ref_d), (vname, comp)
                    for qk in sorted(mine_d):
                        mine, ref = mine_d[qk], ref_d[qk]
                        if mine["preds"][vname] != ref["preds"][comp]:
                            lst.append({"query": qk,
                                        "mine": mine["preds"][vname],
                                        "ref": ref["preds"][comp],
                                        "mine_ok": mine["inst"],
                                        "ref_ok": ref["inst"]})
                    if lst:
                        f[comp] = lst
                if f:
                    flips[vname] = f
            out["flips"][tag][suite] = flips

            # ---- weight variation proof (across the 16 queries)
            if tag == "base":
                var: Dict[str, Any] = {}
                vecs: Dict[str, Any] = {}
                for vname in [n for n in vnames
                              if n.startswith("qw_") and n != baseline]:
                    mat = np.asarray([[r["weights"][vname][ch]
                                       for ch in CHANNELS]
                                      for r in per_q], dtype=float)
                    var[vname] = {
                        ch: {"min": round(float(mat[:, i].min()), 4),
                             "max": round(float(mat[:, i].max()), 4),
                             "std": round(float(mat[:, i].std()), 4),
                             "mean": round(float(mat[:, i].mean()), 4)}
                        for i, ch in enumerate(CHANNELS)}
                    vecs[vname] = {
                        r["query"]: {ch: round(r["weights"][vname][ch], 4)
                                     for ch in CHANNELS}
                        for r in per_q}
                out["weight_variation"][suite] = var
                out["weight_vectors"][suite] = vecs

                # ---- veto renormalisation check (M1 point 5)
                vr: Dict[str, Any] = {}
                for r in per_q:
                    w = r["weights"]["qw_per_query_veto"]
                    mean_w = float(np.mean([w[ch] for ch in CHANNELS]))
                    w2 = {ch: w[ch] / mean_w for ch in CHANNELS}
                    s1 = _obj_scores(capsuite["%s|%s" % (suite,
                                                         r["query"])], w)
                    s2 = _obj_scores(capsuite["%s|%s" % (suite,
                                                         r["query"])], w2)
                    a1 = _slice(s1, r["truth"], r["selected"])
                    a2 = _slice(s2, r["truth"], r["selected"])
                    assert (a1["pred"] == a2["pred"]
                            and a1["inst"] == a2["inst"]
                            and a1["cls"] == a2["cls"]), (r["query"],
                                                          a1, a2)
                    if a1["w3"] is None or a2["w3"] is None:
                        assert a1["w3"] == a2["w3"], (r["query"], a1, a2)
                    else:
                        assert abs(a1["w3"] - a2["w3"]) < 1e-9, (
                            r["query"], a1, a2)
                means = [float(np.mean([r["weights"]["qw_per_query_veto"][ch]
                                        for ch in CHANNELS]))
                         for r in per_q]
                vr["mean_weight_range"] = [round(min(means), 4),
                                           round(max(means), 4)]
                vr["renormalised_cells_identical"] = True
                vr["note"] = ("no veto_below_chance renormalisation in "
                              "query_weighting; fused_w = sum w*ch / sum w "
                              "is scale-invariant, so cells are identical "
                              "either way (asserted)")
                out["veto_renorm"][suite] = vr

            # ---- parity line vs M3 baseline arm (llrw top-3 slice)
            if tag == "base":
                b = cells[baseline]
                m3c = m3_cells.get(suite)
                out["parity"][suite] = {
                    "m1_baseline_slice": b["slice"],
                    "m3_baseline_llrw": m3c,
                    "match": (m3c is not None
                              and b["slice"]["inst"]
                              == m3c.get("instance_top1")
                              and b["slice"]["cls"]
                              == m3c.get("class_top1")
                              and b["slice"]["w3"]
                              == m3c.get("within_top3_auc")),
                }

    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, OUT_JSON)
    print("report -> %s (%d bytes)"
          % (OUT_JSON, OUT_JSON.stat().st_size), flush=True)
    _print_summary(out)
    return out


def _print_summary(out: Mapping[str, Any]) -> None:
    print("\n=== M1 true per-query query_weighting (DEV16) ===", flush=True)
    for suite in SUITES:
        print("\n-- %s (n=16)" % suite, flush=True)
        cells = out["cells"]["base"][suite]
        print("%-26s %-16s %-16s" % ("variant", "slice inst/cls/w3",
                                     "full16 top1/mrr/rank"), flush=True)
        for name, c in cells.items():
            s, f = c["slice"], c["full16"]
            print("%-26s %-16s %-16s"
                  % (name,
                     "%d/%d/%s" % (s["inst"], s["cls"], s["w3"]),
                     "%d/%s/%s" % (f["top1"], f["mrr"],
                                   f["mean_rank"])), flush=True)
        wv = out.get("weight_variation", {}).get(suite, {})
        if wv:
            print("weight variation across 16 queries "
                  "(min/max/std per channel):", flush=True)
            for name, chans in wv.items():
                parts = ["%s %.3f/%.3f/%.3f"
                         % (ch[:4], c["min"], c["max"], c["std"])
                         for ch, c in chans.items()]
                print("  %-24s %s" % (name, "  ".join(parts)), flush=True)
        par = out.get("parity", {}).get(suite)
        if par:
            print("parity vs M3 baseline: %s (%s vs %s)"
                  % ("MATCH" if par["match"] else "MISMATCH",
                     par["m1_baseline_slice"], par["m3_baseline_llrw"]),
                  flush=True)
        vr = out.get("veto_renorm", {}).get(suite)
        if vr:
            print("veto renorm: mean-weight range %s; cells identical=%s"
                  % (vr["mean_weight_range"],
                     vr["renormalised_cells_identical"]), flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = None
    if "--only" in argv:
        only = argv[argv.index("--only") + 1]
    tag = "base"
    if "--tag" in argv:
        tag = argv[argv.index("--tag") + 1]
    force = "--force" in argv
    if only in (None, "capture"):
        capture(tag, workers=2, force=force)
    if only in (None, "report"):
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
