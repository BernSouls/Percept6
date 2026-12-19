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

Resumable: work/cache/m70/m70_dev_eval.partial.json (gitignored, atomic,
never fatal).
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
#: [v2] resumable scratch lives under the GITIGNORED cache dir (the old
#: Topology/m70_dev_eval.partial.json was committed by mistake in 93658fa).
PARTIAL = ROOT / "work" / "cache" / "m70" / "m70_dev_eval.partial.json"
PROFILE = ROOT / "Topology" / "m70_llr_profile.json"
VSIM_PROFILE = ROOT / "Topology" / "m70_vsim_profile.json"

#: [v2] ablation knobs (CLI --<name> value; defaults keep the shipped modes).
DEFAULT_CFG = {
    "pool_mode": "point", "frame_mode": "radial",
    "vote_mode": "joint", "edge_weight_mode": "coupled",
    "refine_mode": "robust", "kind_mode": "strict",
    "emit_mode": "hard",
    "vsim_mode": "fixed", "vsim_profile": None,
}
CFG = dict(DEFAULT_CFG)
CLI_LIST = ("pool_mode", "frame_mode", "vote_mode", "edge_weight_mode",
            "refine_mode", "kind_mode", "emit_mode", "vsim_mode",
            "vsim_profile")
#: [v2 fix] per-flag allowed values; unknown values fail loudly (SystemExit)
#: instead of silently doing nothing.
ALLOWED = {
    "pool_mode": ("point", "area"),
    "frame_mode": ("radial", "polarity_gated"),
    "vote_mode": ("joint", "per_channel"),
    "edge_weight_mode": ("coupled", "geometry_only"),
    "refine_mode": ("robust", "ls"),
    "kind_mode": ("strict", "soft"),
    "emit_mode": ("hard", "top2"),
    "vsim_mode": ("fixed", "learned_static", "structure_modulated"),
}
#: mutable path knobs (not part of CFG so ABLATION_DEFAULTS stays equal)
PATHS = {"llr_profile": PROFILE, "out": OUT}


def _parse_cfg(argv):
    """Parse ``--flag value`` options.  Accepts hyphen AND underscore spellings
    (``--vote-mode`` and ``--vote_mode``)."""
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--") and i + 1 < len(argv):
            key = a[2:].replace("-", "_")
            v = argv[i + 1]
            if key in CLI_LIST:
                if key == "vsim_profile":
                    CFG[key] = None if v == "none" else v
                else:
                    if v not in ALLOWED[key]:
                        raise SystemExit("bad value for %s: %r (allowed %s)"
                                         % (a, v, ", ".join(ALLOWED[key])))
                    CFG[key] = v
                i += 2
                continue
            if key in ("llr_profile", "out"):
                p = Path(v)
                PATHS[key] = p if p.is_absolute() else ROOT / p
                i += 2
                continue
        i += 1


def file_sha1(path):
    """SHA-1 of a file for cache tags (None when absent/unset)."""
    import hashlib
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha1(p.read_bytes()).hexdigest()


def active_feature_source(vsim, mode):
    """Feature source the active evaluation will consume in view_evidence."""
    if vsim is None or mode == "fixed":
        return "raw_node_topology"
    if mode == "structure_modulated":
        return "vsim_node_mod+vsim_edge"
    return "vsim_node+vsim_edge"


def check_profile_source(prof_extra, vsim, mode):
    """Fail loudly when the LLR profile was fit on different features than
    the active vsim mode consumes.  Legacy profiles without the key were fit
    on raw node/topology and are only valid for the raw path."""
    active = active_feature_source(vsim, mode)
    prof_src = (prof_extra or {}).get("feature_source", "raw_node_topology")
    if prof_src != active:
        raise ValueError(
            "LLR profile feature_source=%r does not match active %r "
            "(vsim_mode=%r); refit with m70_llr_fit.py --out <profile> "
            "--vsim-profile ... --vsim-mode %s"
            % (prof_src, active, mode, mode))
    return active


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
def view_evidence(res, curves, weights=None, use_vsim=False):
    """Raw match stats -> calibrated evidence scalars (raw stays raw:
    Evidence consumes the agreement, never a cohort-normalised score).

    [Req-5] ``fused_w`` applies the fit32 per-channel weights (transparent,
    stored in the profile) as a normalised weighted mean; ``fused`` stays
    the unweighted shipped mean.  GEOM stays out of both.

    [v2] with ``use_vsim=True`` and vsim scores present, the LLR curves are
    scored on the compound's explicit vsim outputs: ``vsim_node_mod``
    (tolerance-modulated node similarity) and ``vsim_edge`` (4-term edge
    similarity), while the raw ``node``/``topology`` are left untouched.
    ``vsim_node`` / ``vsim_edge`` / ``vsim_combined`` are also returned as
    raw diagnostic rows.
    """
    sc = res["scores"]
    has_vsim = ("vsim_node" in sc and "vsim_node_mod" in sc
                and "vsim_edge" in sc)
    node_src = (sc["vsim_node_mod"] if (use_vsim and has_vsim)
                else sc["node"])
    edge_src = (sc["vsim_edge"] if (use_vsim and has_vsim)
                else sc["topology"])
    per_ch = {}
    for ch in CHANNELS:
        n = curves[CAL.curve_key(ch, "node")].score(node_src[ch])
        e = curves[CAL.curve_key(ch, "edge")].score(edge_src[ch])
        per_ch[ch] = float(n + e)
    sx, sy = res["global_scale"]
    #: [GEOM polarity] raw stat = aspect MISMATCH; the calibrated curve is
    #: fit on MATCHNESS (1 - mismatch) so score the same transform
    g = 1.0 - min(1.0, abs(np.log(sx / sy)) / np.log(2.0))
    per_ch[CAL.GEOM_CHANNEL] = curves[CAL.curve_key(CAL.GEOM_CHANNEL,
                                                    "geom")].score(g)
    #: fused = mean over the FOUR channels' evidence.  GEOM is reported as
    #: its own row but stays out of the channel fusion: after the Phase-B
    #: GEOM polarity fix its LOO-21 AUC is ~0.52 (the old 0.3664 was the
    #: polarity bug) and it still does not beat the four channels -- kept
    #: as a diagnostic, not averaged into the product score.
    per_ch["fused"] = float(np.mean([per_ch[ch] for ch in CHANNELS]))
    w = {ch: float((weights or {}).get(ch, 1.0)) for ch in CHANNELS}
    tw = sum(w.values()) or 1.0
    per_ch["fused_w"] = float(sum(w[ch] * per_ch[ch] for ch in CHANNELS) / tw)
    if has_vsim:
        per_ch["vsim_node"] = float(np.mean([sc["vsim_node"][ch]
                                             for ch in CHANNELS]))
        per_ch["vsim_edge"] = float(np.mean([sc["vsim_edge"][ch]
                                             for ch in CHANNELS]))
        per_ch["vsim_combined"] = float(sc["combined"])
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
def _load_map(path, key, obj):
    return MC.load_map(path, key, obj, pool_mode=CFG["pool_mode"],
                       frame_mode=CFG["frame_mode"])


def _load_geoms(path, key, obj):
    return MC.load_geoms(path, key, obj, pool_mode=CFG["pool_mode"],
                         frame_mode=CFG["frame_mode"],
                         emit_mode=CFG["emit_mode"])


def eval_query(obj, view, cand_pms, dev, curves, gate_top_m=3,
               weights=None, vsim=None):
    qkey = "%s@%s" % (obj, view)
    qpm = _load_map(LB.image_path(CORPUS, obj, view=view), qkey, obj)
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
    _, ga = _load_geoms(LB.image_path(CORPUS, obj, view=view), qkey, obj)
    use_vsim = bool(vsim is not None and CFG["vsim_mode"] != "fixed")
    pair_s, view_ev, raw_view = [], [], {}
    conflict_s, copres_s = [], []
    for o in selected:
        evs, rws = [], []
        for sv in STORED_VIEWS:
            cp = _load_map(LB.image_path(CORPUS, o, view=sv),
                           "%s:%s" % (o, sv), o)
            _, gb = _load_geoms(LB.image_path(CORPUS, o, view=sv),
                               "%s:%s" % (o, sv), o)
            res = CP.match_pair(
                qpm, cp, geoms_a=ga, geoms_b=gb,
                vote_mode=CFG["vote_mode"],
                edge_weight_mode=CFG["edge_weight_mode"],
                refine_mode=CFG["refine_mode"], kind_mode=CFG["kind_mode"],
                vsim=vsim, vsim_mode=CFG["vsim_mode"])
            pair_s.append(float(res["seconds"]))
            evs.append(view_evidence(res, curves, weights,
                                     use_vsim=use_vsim))
            rws.append(float(res["scores"]["combined"]))
            conflict_s.append(float(res.get("vote_conflict", 0.0)))
            cpf = res["scores"].get("co_present_frac") or {}
            if cpf:
                copres_s.append(float(np.mean(list(cpf.values()))))
        view_ev.append((o, evs))
        raw_view[o] = rws

    ch_keys = list(CHANNELS) + [CAL.GEOM_CHANNEL, "fused"]
    for _o, evs in view_ev:
        for e in evs:
            for k in e:
                if k not in ch_keys:
                    ch_keys.append(k)          #: vsim_node / vsim_edge / vsim_combined
    pooled, pooled_ch = {}, {k: {} for k in ch_keys}
    for o, evs in view_ev:
        pooled[o] = float(RT.soft_pool([e["fused"] for e in evs]))
        for k in pooled_ch:
            if all(k in e for e in evs):
                pooled_ch[k][o] = float(RT.soft_pool([e[k] for e in evs]))
            elif k == "fused":
                pooled_ch[k][o] = pooled[o]

    #: [C4] every side-by-side scorer's object scores (soft/mean/sum view
    #: pooling x unweighted/fit32-weighted LLR + raw + gate baseline)
    def _pool(vals, how):
        if how == "soft":
            return float(RT.soft_pool(vals))
        if how == "mean":
            return float(np.mean(vals))
        if how == "sum":
            return float(np.sum(vals))
        raise KeyError(how)

    scorers = {"raw_combined": {}, "gate": {}}
    for how in ("soft", "mean", "sum"):
        scorers["llr_%s" % how] = {}
        scorers["llrw_%s" % how] = {}
    for o, evs in view_ev:
        scorers["raw_combined"][o] = _pool(raw_view[o], "soft")
        for how in ("soft", "mean", "sum"):
            scorers["llr_%s" % how][o] = _pool([e["fused"] for e in evs], how)
            scorers["llrw_%s" % how][o] = _pool([e["fused_w"] for e in evs], how)
        if all("vsim_combined" in e for e in evs):
            scorers.setdefault("vsim_combined", {})[o] = _pool(
                [e["vsim_combined"] for e in evs], "soft")
    #: gate: best stored-view gate score per object (all 64 candidates
    #: scored by coarse_gate; specs are view-major, M7)
    for o in dev:
        scorers["gate"][o] = float(max(
            gscores[cand_specs.index((o, sv))] for sv in STORED_VIEWS))

    #: [C4/v2] gate_plus_llr = REFERENCE DIAGNOSTIC ONLY, never a contender.
    #: The old math (z-score across the 3 gate-selected objects) divided by
    #: a 3-point std: razor-thin margins exploded and the row scored worse
    #: than either input on m61.  Replaced by a bounded [0, 1] mean of
    #: min-max ranks over the same selected objects, with no fitted weights.
    #: It still must never hide the standalone gate / llr rows.
    def _unit(d):
        vals = [d[o] for o in selected]
        lo, hi = float(min(vals)), float(max(vals))
        if hi - lo <= 1e-12:
            return {o: 0.5 for o in selected}
        return {o: (d[o] - lo) / (hi - lo) for o in selected}
    ug, ul = _unit(scorers["gate"]), _unit(scorers["llr_soft"])
    scorers["gate_plus_llr"] = {o: 0.5 * (ug[o] + ul[o]) for o in selected}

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
        if not sc:
            continue
        r, a, _ = rank_metrics(sc, obj, gate_order)
        per_ch[ch] = {"rank": r, "auc": a, "within_top3_auc": within_top3(sc)}
    return {"key": qkey, "gate_hit": gate_hit, "rank": truth_rank,
            "auc": truth_auc, "within_top3_auc": w3, "n_scored": n_scored,
            "per_channel": per_ch,
            "gate_order": list(gate_order), "selected": list(selected),
            "diagnostic_only": ["gate_plus_llr"],
            "use_vsim_features": use_vsim,
            "mean_vote_conflict": round(float(np.mean(conflict_s)), 4)
            if conflict_s else None,
            "mean_co_present_frac": round(float(np.mean(copres_s)), 4)
            if copres_s else None,
            "scorers": {k: {o: float(v) for o, v in d.items()}
                        for k, d in scorers.items()},
            "seconds": round(time.time() - t0, 1),
            "pair_seconds": pair_s}


#: [C4] the side-by-side scorer set (soft/mean/sum pools x unweighted/
#: fit32-weighted monotone LLR + raw + gate).  soft = soft-max LSE pooling.
SCORER_ORDER = ["gate", "raw_combined",
                "llr_soft", "llr_mean", "llr_sum",
                "llrw_soft", "llrw_mean", "llrw_sum",
                "gate_plus_llr"]


def _scorer_names(results):
    """Active scorer order: adds vsim_combined before gate_plus_llr when the
    rows carry it (vsim active), so paired bootstrap deltas include it."""
    names = list(SCORER_ORDER)
    if any("vsim_combined" in (r.get("scorers") or {}) for r in results):
        names.insert(names.index("gate_plus_llr"), "vsim_combined")
    return names

#: [C4] reference misses of the shipped fused-LLR scorer AT 97a4e5c (the
#: audit run) -- flipped-miss reporting compares against these.
REF_MISSES = {
    "m65_protocol_query": ["apple/2@066-063", "cow/1@066-063",
                           "cow/2@066-063", "cup/2@066-063",
                           "dog/1@066-063", "dog/2@066-063",
                           "horse/1@066-063", "horse/2@066-063"],
    "m61_multiview_query": ["apple/2@066-153", "car/2@035-135",
                            "cow/1@066-063", "cup/1@035-045",
                            "dog/1@066-063", "dog/2@066-153",
                            "horse/2@035-135"],
}


def paired_bootstrap_ci(a, b, n_resample=2000, seed=20261217):
    """[S4.8] object-level PAIRED bootstrap: 95% CI of mean(a) - mean(b).

    The same resampled query indices are used for both scorers (paired),
    so the CI is on the DELTA, not on two independent means.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.size > 0, (a.shape, b.shape)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_resample, a.size))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta": round(float(a.mean() - b.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n_resample": int(n_resample), "n": int(a.size)}


def _w3(r, name):
    """Within-top-3 AUC of one scorer on one query row (None if absent)."""
    sc = (r.get("scorers") or {}).get(name)
    if sc is None:
        return None
    truth = r["key"].split("@")[0]
    if truth not in sc:
        return None
    sel = r["selected"]
    t = sc[truth]
    imps = [sc[o] for o in sel if o != truth and o in sc]
    if not imps:
        return None
    return float(np.mean([(t > x) + 0.5 * (t == x) for x in imps]))


def _top1(r, name):
    sc = (r.get("scorers") or {}).get(name)
    if sc is None:
        return 0
    truth = r["key"].split("@")[0]
    scored = {o: sc[o] for o in r["selected"] if o in sc}
    if not scored:
        return 0
    ordered = sorted(scored, key=lambda k: -scored[k])
    return 1 if ordered[0] == truth else 0


def scorer_table(results):
    """[C4] top-1 / within_top3_auc / full AUC (labeled, baseline 0.9333)
    for every side-by-side scorer, per suite."""
    out = {}
    for name in _scorer_names(results):
        if not all(name in (r.get("scorers") or {}) for r in results):
            continue
        w3s, aucs, misses = [], [], []
        top1 = 0
        for r in results:
            top1 += _top1(r, name)
            w = _w3(r, name)
            if w is not None:
                w3s.append(w)
            if _top1(r, name) == 0:
                misses.append(r["key"])
            rank, auc_full, _ = rank_metrics(r["scorers"][name],
                                             r["key"].split("@")[0],
                                             r["gate_order"])
            if auc_full is not None:
                aucs.append(auc_full)
        out[name] = {
            "top1": top1, "n": len(results),
            "within_top3_auc": round(float(np.mean(w3s)), 4) if w3s else None,
            "auc_full_reference": round(float(np.mean(aucs)), 4)
            if aucs else None,
            "auc_full_random_baseline": 0.9333,
            "misses": sorted(misses),
        }
    return out


def deltas_vs_gate(results):
    """[S4.8 + C4] paired-bootstrap deltas of every scorer vs the gate
    baseline on top-1 and within_top3_auc (object-level, 2000 resamples)."""
    out = {}
    for name in _scorer_names(results):
        if name in ("gate", "gate_plus_llr"):
            continue
        if not all(name in (r.get("scorers") or {}) for r in results):
            continue
        w_s, w_g, t_s, t_g = [], [], [], []
        for r in results:
            ws, wg = _w3(r, name), _w3(r, "gate")
            if ws is not None and wg is not None:
                w_s.append(ws)
                w_g.append(wg)
            t_s.append(float(_top1(r, name)))
            t_g.append(float(_top1(r, "gate")))
        out[name] = {
            "within_top3_auc_vs_gate": paired_bootstrap_ci(w_s, w_g)
            if w_s else None,
            "top1_vs_gate": paired_bootstrap_ci(t_s, t_g) if t_s else None,
        }
    return out


def miss_flips(results, suite):
    """[C4] misses fixed/new vs the 97a4e5c reference (llr fused soft)."""
    ref = set(REF_MISSES.get(suite, []))
    now = set()
    for r in results:
        if _top1(r, "llr_soft") == 0:
            now.add(r["key"])
    return {"reference_97a4e5c": sorted(ref),
            "now_llr_soft": sorted(now),
            "fixed": sorted(ref - now),
            "new": sorted(now - ref)}


def summarise(results, suite=None):
    ranks = [r["rank"] for r in results if r["rank"] is not None]
    aucs = [r["auc"] for r in results if r["auc"] is not None]
    allpair = [s for r in results for s in r["pair_seconds"]]
    per_ch = {}
    ch_names = list(CHANNELS) + [CAL.GEOM_CHANNEL, "fused"]
    for r in results:
        for k in r.get("per_channel", {}):
            if k not in ch_names:
                ch_names.append(k)              #: vsim_node / vsim_edge / vsim_combined
    for ch in ch_names:
        if not all(ch in r.get("per_channel", {}) for r in results):
            continue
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
    #: [v2 Batch2] per-query paired metrics for m70_compare_arms + query
    #: key parity checks across arms
    pnames = _scorer_names(results)
    per_query = {}
    for r in results:
        per_query[r["key"]] = {
            nm: {"top1": int(_top1(r, nm)), "w3": _w3(r, nm)}
            for nm in pnames if nm in (r.get("scorers") or {})}
    out = {
        "n": len(results),
        "query_keys": sorted(r["key"] for r in results),
        "per_query": per_query,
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
        "mean_vote_conflict": round(float(np.mean([
            r["mean_vote_conflict"] for r in results
            if r.get("mean_vote_conflict") is not None])), 4)
        if any(r.get("mean_vote_conflict") is not None for r in results)
        else None,
        "mean_co_present_frac": round(float(np.mean([
            r["mean_co_present_frac"] for r in results
            if r.get("mean_co_present_frac") is not None])), 4)
        if any(r.get("mean_co_present_frac") is not None for r in results)
        else None,
        #: [C4] side-by-side scorers + [S4.8] paired-bootstrap deltas vs gate
        "scorers_table": scorer_table(results),
        "deltas_vs_gate": deltas_vs_gate(results),
        "miss_flips_vs_97a4e5c": miss_flips(results, suite)
        if suite else None,
        "pool_labels": {"llr_soft": "soft-max LSE view pooling (M12)",
                        "llr_mean": "arithmetic mean over 4 stored views",
                        "llr_sum": "unnormalised sum over 4 stored views",
                        "llrw_*": "same pools with fit32 channel weights",
                        "vsim_combined": ("vsim fused raw similarity "
                                          "(combined), soft-pooled views; "
                                          "present only when vsim is active"),
                        "gate_plus_llr": ("REFERENCE DIAGNOSTIC ONLY: "
                                          "bounded [0,1] mean of min-max "
                                          "scaled gate + llr_soft over the "
                                          "selected objects (3-point "
                                          "z-scoring replaced, it was "
                                          "unstable); never a replacement "
                                          "for the standalone rows")},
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


def run_suite(name, queries, dev, cand_pms, curves, state, weights=None,
              vsim=None, tag=None):
    t_wall = time.time()
    for i, (o, v) in enumerate(queries):
        key = "%s@%s" % (o, v)
        if key in state:
            continue
        try:
            state[key] = eval_query(o, v, cand_pms, dev, curves,
                                    weights=weights, vsim=vsim)
        except Exception as e:                      # reported, never fatal
            state[key] = {"key": key, "error": "%s: %s" % (type(e).__name__, e)}
        if (i + 1) % 16 == 0:                       # 16-row checkpoint
            try:
                tmp = PARTIAL.with_suffix(".tmp")
                tmp.write_text(json.dumps({"suite": name, "tag": tag,
                                           "rows": state},
                                          indent=1, sort_keys=True))
                os.replace(tmp, PARTIAL)
            except Exception:
                pass
            print("  %s %d/%d" % (name, i + 1, len(queries)), flush=True)
    rows = [r for r in state.values() if "error" not in r]
    errs = [r for r in state.values() if "error" in r]
    summ = summarise(rows, suite=name)
    summ["errors"] = errs
    summ["wall_s"] = round(time.time() - t_wall, 1)
    return summ


def validate_vsim_cfg(cfg=None):
    """Fail loudly when a non-fixed vsim mode has no profile to load."""
    cfg = CFG if cfg is None else cfg
    if cfg["vsim_mode"] != "fixed" and not cfg["vsim_profile"]:
        raise SystemExit("--vsim-mode %s requires --vsim-profile <path>"
                         % cfg["vsim_mode"])
    return True


def _reset_cfg():
    """Fresh defaults for each main() call (repeated in-process runs must
    never inherit flags/profile paths from an earlier arm)."""
    CFG.clear()
    CFG.update(DEFAULT_CFG)
    PATHS["llr_profile"] = PROFILE
    PATHS["out"] = OUT


def main() -> int:
    _reset_cfg()
    _parse_cfg(sys.argv[1:])
    validate_vsim_cfg()
    dev = dev16()
    profile_path = PATHS["llr_profile"]
    out_path = PATHS["out"]
    curves, prof_extra = CAL.load_profile(profile_path)
    vsim = None
    if CFG["vsim_profile"]:
        from m70_fit_vsim import load_profile as _load_vsim
        vsim, _ = _load_vsim(CFG["vsim_profile"])
        if CFG["vsim_mode"] == "fixed":
            CFG["vsim_mode"] = vsim.mode
    active_src = check_profile_source(prof_extra, vsim, CFG["vsim_mode"])
    try:
        prof_label = str(Path(profile_path).relative_to(ROOT))
    except ValueError:
        prof_label = str(profile_path)
    #: [P1 fix] PARTIAL rows are only resumable for the EXACT same arm
    #: (ablation cfg + llr profile + feature source); back-to-back arms
    #: never mix rows.
    partial_tag = {"ablation_cfg": dict(CFG),
                   "llr_profile": str(profile_path),
                   "llr_profile_sha1": file_sha1(profile_path),
                   "vsim_profile": str(CFG["vsim_profile"])
                   if CFG["vsim_profile"] else None,
                   "vsim_profile_sha1": file_sha1(CFG["vsim_profile"]),
                   "feature_source": active_src}
    print("dev_eval: llr_profile=%s feature_source=%s ablation=%s"
          % (prof_label, active_src, json.dumps(CFG, sort_keys=True)),
          flush=True)
    stored = {v: [] for v in STORED_VIEWS}
    for o in dev:
        for v in STORED_VIEWS:
            stored[v].append(_load_map(
                LB.image_path(CORPUS, o, view=v), "%s:%s" % (o, v), o))
    cand_pms = [p for v in STORED_VIEWS for p in stored[v]]
    assert len(cand_pms) == 64
    #: [M7 identity] cand_pms must be view-major (object varies fastest) --
    #: every cand_specs[j] lookup above depends on it.
    assert all(pm.object_id == o and pm.view_id == "%s:%s" % (o, sv)
               for pm, (o, sv) in zip(
                   cand_pms, [(o2, v2) for v2 in STORED_VIEWS for o2 in dev]))

    suites = query_sets(dev)
    weights = prof_extra.get("channel_weights") or None   #: [Req-5]
    out = {
        "schema": "m70-dev-eval-v2",
        "protocol": ("dev16 x 4 STORED_VIEWS library (64 candidate views); "
                     "coarse_gate -> top-3 objects (PRE_GATE_TOP_M) -> "
                     "match_pair on each selected object's 4 stored views -> "
                     "Item-6 fit32 LLR Evidence -> soft_pool(POOL_TAU) "
                     "object pooling; unscored objects rank below scored "
                     "ones in gate order"),
        "stored_views": list(STORED_VIEWS),
        "dev16": list(dev),
        "profile": prof_label,
        "feature_source": active_src,
        "profile_fit": prof_extra.get("fit"),
        "ablation_cfg": {k: v for k, v in CFG.items()},
        "diagnostic_only": ["gate_plus_llr"],
        "channel_weights": weights,
        "bootstrap": {"n_resample": 2000, "kind":
                      "object-level paired bootstrap (S4.8)"},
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
                if (prev.get("suite") == name
                        and prev.get("tag") == partial_tag):
                    state = prev.get("rows") or {}
                elif prev.get("suite") == name:
                    print("  partial cache tag mismatch -> fresh suite "
                          "(old arm rows ignored)", flush=True)
            except Exception:
                state = {}
        out["suites"][name] = run_suite(name, queries, dev, cand_pms,
                                        curves, state, weights=weights,
                                        vsim=vsim, tag=partial_tag)
        try:
            tmp = PARTIAL.with_suffix(".tmp")
            tmp.write_text(json.dumps({"suite": name, "tag": partial_tag,
                                       "rows": state},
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
        #: [C4] side-by-side table + [S4.8] paired-bootstrap deltas vs gate
        st = s.get("scorers_table") or {}
        if st:
            print("  side-by-side (%s):" % name)
            order = list(SCORER_ORDER)
            if "vsim_combined" in st:
                order.insert(order.index("gate_plus_llr"), "vsim_combined")
            for nm in order:
                if nm not in st:
                    continue
                t = st[nm]
                d = (s.get("deltas_vs_gate") or {}).get(nm) or {}
                wd = d.get("within_top3_auc_vs_gate") or {}
                ci = ("delta=%+.4f CI95=[%+.4f, %+.4f]"
                      % (wd.get("delta", 0.0), *(wd.get("ci95") or [0, 0]))
                      if wd else "delta=ref")
                print("    %-12s top1 %2d/%d  w3=%.4f  full=%s  %s"
                      % (nm, t["top1"], t["n"],
                         t["within_top3_auc"] or 0.0,
                         t["auc_full_reference"], ci))
            mf = s.get("miss_flips_vs_97a4e5c") or {}
            print("    miss flips vs 97a4e5c: fixed=%s new=%s"
                  % (mf.get("fixed"), mf.get("new")))

    out["alloff"] = alloff_check()
    out["seconds"] = round(time.time() - t_all, 1)
    tmp = out_path.with_suffix(".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, out_path)
    print("wrote", out_path, "alloff:", out["alloff"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
