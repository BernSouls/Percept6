"""[M70 Item 7] full-pipeline DEV evaluation (DEV only -- never CONFIRM).

Pipeline per query: coarse pre-gate over the 64-view library
(dev16 x 4 STORED_VIEWS) -> top-3 OBJECT selection (PRE_GATE_TOP_M) ->
shared correspondence on each selected object's 4 stored views ->
typed continuity inside match_pair -> Item-6 calibrated LLR Evidence
(raw node/edge/aspect agreements scored by the fit32 curves) -> soft
multi-view pooling (soft_pool, POOL_TAU) over an object's view evidence
-> object ranking.

Suites (same protocol as work/tools/m70_dev_gate_views.py):
  m65_protocol_query : dev16 queries at view 066-063 (m65 protocol)
  m61_multiview_query: m61_r2_views_dev per-object multi-angle queries

Metrics per suite: top-1, top-3, AUC (object-level, unscored objects
rank below scored ones in gate order), per-channel vs fused, runtime,
misses, gate recall (truth inside the selected top-3), and an OFF-mode
fail-closed regression check.

Resumable: Topology/m70_dev_eval.partial.json (atomic, never fatal).
Writes Topology/m70_dev_eval.json.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_cache as MC                                            # noqa: E402
from matching.m70 import CHANNELS, calibration as CAL             # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from matching.m70 import retrieval as RT                          # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")
M65_QUERY = "066-063"
OUT = ROOT / "Topology" / "m70_dev_eval.json"
PARTIAL = ROOT / "Topology" / "m70_dev_eval.partial.json"
PROFILE = ROOT / "Topology" / "m70_llr_profile.json"


def dev16() -> list:
    """[M8] the canonical dev16 list, read from the committed JSON manifest.

    (Previously a regex over ``m64_phase2r_recurrent_probe.py`` -- an
    implicit coupling that broke silently if that file's literal moved.)
    """
    doc = json.loads((ROOT / "Topology" / "m70_dev16_manifest.json").read_text())
    assert doc.get("schema") == "m70-dev16-manifest-v1", doc.get("schema")
    objs = list(doc["dev_objects"])
    assert len(objs) == 16 and len(set(objs)) == 16, objs
    return objs


def query_sets(dev):
    m65 = [(o, M65_QUERY) for o in dev]
    m61 = json.loads((ROOT / "Topology" / "m61_r2_views_dev.json")
                     .read_text())
    seen, out = set(), []
    for row in m61["rows"]:
        key = (row["query"], row["query_view"])
        if row["query"] in set(dev) and key not in seen:
            out.append(key)
            seen.add(key)
    return {"m65_protocol_query": m65, "m61_multiview_query": out}


# ------------------------------------------------------------------ evidence
def view_evidence(res, curves):
    """Raw match stats -> calibrated evidence scalars (raw stays raw:
    Evidence consumes the agreement, never a cohort-normalised score)."""
    sc = res["scores"]
    per_ch = {}
    for ch in CHANNELS:
        n = curves[CAL.curve_key(ch, "node")].score(sc["node"][ch])
        e = curves[CAL.curve_key(ch, "edge")].score(sc["topology"][ch])
        per_ch[ch] = float(n + e)
    sx, sy = res["global_scale"]
    g = min(1.0, abs(np.log(sx / sy)) / np.log(2.0))
    per_ch[CAL.GEOM_CHANNEL] = curves[CAL.curve_key(CAL.GEOM_CHANNEL,
                                                    "geom")].score(g)
    #: fused = mean over the FOUR channels' evidence.  GEOM is reported as
    #: its own row but stays out of the channel fusion: its LOO-21 AUC
    #: (0.3664) shows the aspect term does not generalise -- recorded as
    #: a diagnostic, not averaged into the product score.
    per_ch["fused"] = float(np.mean([per_ch[ch] for ch in CHANNELS]))
    return per_ch


def rank_metrics(scores, truth, gate_order):
    """Object scores (None = unscored by the gate) -> rank + AUC.
    Unscored objects rank below all scored ones, in gate order."""
    scored = {k: v for k, v in scores.items() if v is not None}
    floor = (min(scored.values()) - 1.0) if scored else 0.0
    unscored = [k for k in gate_order if k not in scored]
    final = dict(scored)
    for i, k in enumerate(unscored):
        final[k] = floor - 0.001 * (i + 1)
    ordered = sorted(final, key=lambda k: -final[k])
    rank = ordered.index(truth) + 1 if truth in ordered else None
    if not scored:
        auc = None
    else:
        t = final[truth]
        imps = [final[k] for k in final if k != truth]
        auc = float(np.mean([(t > x) + 0.5 * (t == x) for x in imps]))
    return rank, auc, len(scored)


# --------------------------------------------------------------------- query
def eval_query(obj, view, cand_pms, dev, curves, gate_top_m=3):
    qkey = "%s@%s" % (obj, view)
    qpm = MC.load_map(LB.image_path(CORPUS, obj, view=view), qkey, obj)
    top, gscores = RT.coarse_gate(qpm, cand_pms, top_m=len(cand_pms))
    assert gscores.shape == (len(cand_pms),)
    #: [M7] explicit (object, stored_view) specs aligned with cand_pms
    #: (view-major build in main()) -- replaces the fragile dev[j % len].
    cand_specs = [(o2, sv) for sv in STORED_VIEWS for o2 in dev]
    assert len(cand_specs) == len(cand_pms)
    # object order by best gate view (first appearance in ranked top)
    gate_order, seen = [], set()
    for j in top:
        o = cand_specs[int(j)][0]
        if o not in seen:
            gate_order.append(o)
            seen.add(o)
    for o in dev:                          # objects with no survivor view
        if o not in seen:
            gate_order.append(o)
    selected = gate_order[:gate_top_m]
    gate_hit = obj in selected

    t0 = time.time()
    #: [audit] query geoms are per-QUERY: build once, not per pair.
    _, ga = MC.load_geoms(LB.image_path(CORPUS, obj, view=view), qkey, obj)
    pair_s, view_ev = [], []
    for o in selected:
        evs = []
        for sv in STORED_VIEWS:
            cp = MC.load_map(LB.image_path(CORPUS, o, view=sv),
                             "%s:%s" % (o, sv), o)
            _, gb = MC.load_geoms(LB.image_path(CORPUS, o, view=sv),
                               "%s:%s" % (o, sv), o)
            res = CP.match_pair(qpm, cp, geoms_a=ga, geoms_b=gb)
            pair_s.append(float(res["seconds"]))
            evs.append(view_evidence(res, curves))
        view_ev.append((o, evs))

    pooled, pooled_ch = {}, {ch: {} for ch in list(CHANNELS) + [CAL.GEOM_CHANNEL,
                                                                "fused"]}
    for o, evs in view_ev:
        pooled[o] = float(RT.soft_pool([e["fused"] for e in evs]))
        for ch in pooled_ch:
            pooled_ch[ch][o] = float(RT.soft_pool([e[ch] for e in evs]))

    truth_rank, truth_auc, n_scored = rank_metrics(pooled, obj, gate_order)
    def within_top3(scores):
        """[audit] AUC among the gate-selected objects only -- the honest
        number: with gate recall 16/16 the full AUC carries a0.9333
        random baseline (13 unscored rank below the3 survivors)."""
        if obj not in scores:
            return None
        t = scores[obj]
        imps = [scores[o] for o in selected if o != obj and o in scores]
        if not imps:
            return None
        return float(np.mean([(t > x) + 0.5 * (t == x) for x in imps]))
    w3 = within_top3(pooled)
    per_ch = {}
    for ch, sc in pooled_ch.items():
        r, a, _ = rank_metrics(sc, obj, gate_order)
        per_ch[ch] = {"rank": r, "auc": a, "within_top3_auc": within_top3(sc)}
    return {"key": qkey, "gate_hit": gate_hit, "rank": truth_rank,
            "auc": truth_auc, "within_top3_auc": w3, "n_scored": n_scored,
            "per_channel": per_ch,
            "seconds": round(time.time() - t0, 1),
            "pair_seconds": pair_s}


def summarise(results):
    ranks = [r["rank"] for r in results if r["rank"] is not None]
    aucs = [r["auc"] for r in results if r["auc"] is not None]
    allpair = [s for r in results for s in r["pair_seconds"]]
    per_ch = {}
    for ch in list(CHANNELS) + [CAL.GEOM_CHANNEL, "fused"]:
        rr = [r["per_channel"][ch]["rank"] for r in results
              if r["per_channel"][ch]["rank"] is not None]
        aa = [r["per_channel"][ch]["auc"] for r in results
              if r["per_channel"][ch]["auc"] is not None]
        ww = [r["per_channel"][ch]["within_top3_auc"] for r in results
              if r["per_channel"][ch].get("within_top3_auc") is not None]
        per_ch[ch] = {"top1": sum(x == 1 for x in rr), "top3": sum(x <= 3 for x in rr),
                      "within_top3_auc": round(float(np.mean(ww)), 4)
                      if ww else None,
                      "auc_full_reference": round(float(np.mean(aa)), 4)
                      if aa else None,
                      "n": len(rr)}
    w3s = [r["within_top3_auc"] for r in results
           if r.get("within_top3_auc") is not None]
    out = {
        "n": len(results),
        "top1": sum(x == 1 for x in ranks),
        "top3": sum(x <= 3 for x in ranks),
        #: [audit] headline metrics: top-1 + within-top-3 AUC.  Full AUC
        #: is kept for reference ONLY: with gate_top_m=3 its random
        #: baseline is 0.9333 (13 unscored objects rank below the3).
        "within_top3_auc": round(float(np.mean(w3s)), 4) if w3s else None,
        "within_top3_n": len(w3s),
        "auc_full_reference": round(float(np.mean(aucs)), 4) if aucs else None,
        "auc_full_random_baseline": 0.9333,
        "gate_recall_top3": sum(r["gate_hit"] for r in results),
        "p50_rank": float(np.median(ranks)) if ranks else None,
        "misses": sorted(r["key"] for r in results
                         if r["rank"] is None or r["rank"] > 3),
        "per_channel": per_ch,
        "runtime": {"total_s": round(sum(r["seconds"] for r in results), 1),
                    "n_pairs": len(allpair),
                    "per_pair_median_s": round(statistics.median(allpair), 3)
                    if allpair else None},
    }
    return out


def alloff_check() -> dict:
    P.MATCH_M70_ENABLED = False
    try:
        MC.load_map(LB.image_path(CORPUS, "apple/1", view=M65_QUERY),
                    "apple/1:%s" % M65_QUERY, "apple/1")
        refused, err = False, None
    except RuntimeError as e:
        refused, err = True, str(e)[:120]
    finally:
        P.MATCH_M70_ENABLED = True
    return {"off_refuses": refused, "error": err,
            "golden_alloff": "tests/test_m66_s6_alloff.py (suite)"}


def run_suite(name, queries, dev, cand_pms, curves, state):
    t_wall = time.time()
    for i, (o, v) in enumerate(queries):
        key = "%s@%s" % (o, v)
        if key in state:
            continue
        try:
            state[key] = eval_query(o, v, cand_pms, dev, curves)
        except Exception as e:                      # reported, never fatal
            state[key] = {"key": key, "error": "%s: %s" % (type(e).__name__, e)}
        if (i + 1) % 16 == 0:                       # 16-row checkpoint
            try:
                tmp = PARTIAL.with_suffix(".tmp")
                tmp.write_text(json.dumps({"suite": name, "rows": state},
                                          indent=1, sort_keys=True))
                os.replace(tmp, PARTIAL)
            except Exception:
                pass
            print("  %s %d/%d" % (name, i + 1, len(queries)), flush=True)
    rows = [r for r in state.values() if "error" not in r]
    errs = [r for r in state.values() if "error" in r]
    summ = summarise(rows)
    summ["errors"] = errs
    summ["wall_s"] = round(time.time() - t_wall, 1)
    return summ


def main() -> int:
    dev = dev16()
    curves, prof_extra = CAL.load_profile(PROFILE)
    stored = {v: [] for v in STORED_VIEWS}
    for o in dev:
        for v in STORED_VIEWS:
            stored[v].append(MC.load_map(
                LB.image_path(CORPUS, o, view=v), "%s:%s" % (o, v), o))
    cand_pms = [p for v in STORED_VIEWS for p in stored[v]]
    assert len(cand_pms) == 64
    #: [M7 identity] cand_pms must be view-major (object varies fastest) --
    #: every cand_specs[j] lookup above depends on it.
    assert all(pm.object_id == o and pm.view_id == "%s:%s" % (o, sv)
               for pm, (o, sv) in zip(
                   cand_pms, [(o2, v2) for v2 in STORED_VIEWS for o2 in dev]))

    suites = query_sets(dev)
    out = {
        "schema": "m70-dev-eval-v1",
        "protocol": ("dev16 x 4 STORED_VIEWS library (64 candidate views); "
                     "coarse_gate -> top-3 objects (PRE_GATE_TOP_M) -> "
                     "match_pair on each selected object's 4 stored views -> "
                     "Item-6 fit32 LLR Evidence -> soft_pool(POOL_TAU) "
                     "object pooling; unscored objects rank below scored "
                     "ones in gate order"),
        "stored_views": list(STORED_VIEWS),
        "profile": str(PROFILE.relative_to(ROOT)),
        "profile_fit": prof_extra.get("fit"),
        "baselines_note": ("S5 baselines (DEV AUC 0.9028 / Top-1 0.7917, MV "
                           "0.9375/0.9375) are truth+3 stored-label ROW "
                           "protocols; this eval is the 64-view library "
                           "object-level protocol (same as the 2E gate) -- "
                           "compared honestly as a different protocol."),
        "suites": {},
    }
    t_all = time.time()
    for name, queries in suites.items():
        print("suite %s (%d queries)" % (name, len(queries)), flush=True)
        state = {}
        if PARTIAL.exists():
            try:
                prev = json.loads(PARTIAL.read_text())
                if prev.get("suite") == name:
                    state = prev.get("rows") or {}
            except Exception:
                state = {}
        out["suites"][name] = run_suite(name, queries, dev, cand_pms,
                                        curves, state)
        try:
            tmp = PARTIAL.with_suffix(".tmp")
            tmp.write_text(json.dumps({"suite": name, "rows": state},
                                      indent=1, sort_keys=True))
            os.replace(tmp, PARTIAL)
        except Exception:
            pass
        s = out["suites"][name]
        print("%s: top1 %d/%d top3 %d/%d within_top3_auc=%s "
              "auc_full=%s (baseline 0.9333) gate=%d misses=%s "
              "(%.0fs, %d pairs)"
              % (name, s["top1"], s["n"], s["top3"], s["n"],
                 s["within_top3_auc"], s["auc_full_reference"],
                 s["gate_recall_top3"], s["misses"],
                 s["runtime"]["total_s"], s["runtime"]["n_pairs"]),
              flush=True)

    out["alloff"] = alloff_check()
    out["seconds"] = round(time.time() - t_all, 1)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, OUT)
    print("wrote", OUT, "alloff:", out["alloff"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
