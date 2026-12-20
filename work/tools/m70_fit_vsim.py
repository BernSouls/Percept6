"""[M70 v2 / Requirements 5 & 6] fit per-feature variable similarity on fit32.

usage:
  python work/tools/m70_fit_vsim.py            # fit + write profile
  python work/tools/m70_fit_vsim.py --verify   # reload + check contracts

Pairs: the SAME fit32 same (96) + seeded cross (96) pairs as m70_llr_fit
(seed 20261217).  For each pair the shared correspondence runs with
``diagnostics=True`` and returns the per-dimension mean squared z-difference
on the matched Places (feature_mse) plus the edge terms.  We fit the
variable-similarity model on NEGATED mse (higher = more similar) so same
pairs sit above cross pairs in every column:

  * per-dimension weights & tolerances: smoothed Cohen's d, shrunk toward
    uniform with SHRINK pseudo-counts (low-support features stay uniform);
  * object-level LOO-21: for each held-out object the model is refit WITHOUT
    any pair touching it, then that object's own pairs are scored -> per
    channel AUC; channel reliabilities = reliability_from_auc(LOO AUCs),
    bounded and normalised (no hardcoded channel exemption);
  * zero-signal contract: with no positives / no negatives / < MIN_SUPPORT
    objects the fitter returns the exact uniform model (chance == 0.0);
    the fitted profile is also scored on res16 TRUE-UNSEEN cross pairs
    (residual minus the 16 objects overlapping fit32) below;
  * [v2 Arena] the same ablation CLI flags as m70_dev_eval/m70_llr_fit
    (--pool-mode --frame-mode --vote-mode --edge-weight-mode --refine-mode
    --kind-mode --vsim-profile --vsim-mode) select the correspondence that
    extracts the feature_mse; the stats cache is keyed by pairs + flags;
  * [v2 discrimination] 4-channel 32-object LOO-21 AUC (including
    STRUCTURE) is reported per channel AND fused (uniform mean of the
    four channel scores under the fold params).  The old 5-object
    cross_view_discrimination test stays a fast smoke test only.

Contract notes (v1):
  * ``edge_weights`` / ``edge_tolerances`` are FITTED (v2 Batch 2) by
    ``fit_edge_parameters`` from the per-pair edge terms (bearing,
    distance_ratio, extra, co_present_frac) with the same bounded, shrunk
    Cohen's d; geometric terms exclude rows with co_present_frac == 0; both
    are refit inside every LOO-21 fold; LOO also reports ``edge`` and
    ``fused`` (node + edge) AUCs;
  * zero-signal / res16: ``fit_variable_similarity`` returns the exact
    uniform model when there are no positives, no negatives, or fewer than
    MIN_SUPPORT distinct objects, and the stored profile stores chance == 0.0.
    ``cmd_fit`` also scores the fitted profile on res16 TRUE-UNSEEN cross
    pairs (residual minus the 16 fit32-overlap objects) and stores the
    per-channel + fused distribution under ``res16_unseen``.

Writes Topology/m70_vsim_profile.json (kind='code' provenance).  FIT32 ONLY
-- never DEV, never CONFIRM.  Requires ETH-80 and the m70 map cache.
"""
from __future__ import annotations

import json
import math
import os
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
import m70_llr_fit as FIT                                         # noqa: E402
from matching.m70 import CHANNELS, digests as MG                  # noqa: E402
from matching.m70 import calibration as CAL                       # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from matching.m70 import variable_similarity as VS                # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
OUT = ROOT / "Topology" / "m70_vsim_profile.json"
SCHEMA = "m70-vsim-profile-v1"


def _edge_matrix(extras):
    """Per-pair edge-term tensor (n, len(CHANNELS), len(EDGE_TERMS)).

    ``_pair_features`` already collects ``scores["edge_terms"][ch]`` (bearing,
    distance_ratio, extra, co_present_frac); this keeps that signal instead
    of discarding it.  A pair-channel with no evaluated edges has
    co_present_frac == 0 and zero geometric terms.
    """
    T = len(VS.EDGE_TERMS)
    out = np.zeros((len(extras), len(CHANNELS), T), dtype=np.float64)
    for i, ex in enumerate(extras):
        for ci, ch in enumerate(CHANNELS):
            d = (ex or {}).get(ch) or {}
            for ti, term in enumerate(VS.EDGE_TERMS):
                out[i, ci, ti] = float(d.get(term, 0.0))
    return out


def _edge_channel_score(edge_row, params, ci):
    terms = {term: float(edge_row[ci, ti])
             for ti, term in enumerate(VS.EDGE_TERMS)}
    return VS.edge_similarity(terms, params)


def _pair_features_full(pairs, cfg=None):
    """Per-pair feature matrix (n, len(FEATURE_LAYOUT)) = -mean squared diff,
    the edge-term tensor, and the per-matched-Place dz^2 rows per channel.

    [v2.3 Block B] ``dz_pairs[i][ch]`` is a list of matched-Place per-dim
    dz^2 vectors; scoring averages ``mean_d exp(-dz^2/T)`` over those rows,
    exactly matching runtime ``variable_similarity.channel_similarity``.
    """
    cfg = cfg or dict(FIT.ABLATION_DEFAULTS)
    kw = FIT.match_cfg(cfg, None)
    kw.update(vsim=None, vsim_mode="fixed", diagnostics=True)
    rows, extra, dz_pairs = [], [], []
    t0 = time.time()
    for k, (oa, va, ob, vb) in enumerate(pairs):
        pa = FIT.load_map(LB.image_path(CORPUS, oa, view=va),
                          "%s:%s" % (oa, va), oa, cfg)
        pb = FIT.load_map(LB.image_path(CORPUS, ob, view=vb),
                          "%s:%s" % (ob, vb), ob, cfg)
        _, ga = FIT.load_geoms(LB.image_path(CORPUS, oa, view=va),
                               "%s:%s" % (oa, va), oa, cfg)
        _, gb = FIT.load_geoms(LB.image_path(CORPUS, ob, view=vb),
                               "%s:%s" % (ob, vb), ob, cfg)
        res = CP.match_pair(pa, pb, geoms_a=ga, geoms_b=gb, **kw)
        sc = res["scores"]
        row = []
        for ch in CHANNELS:
            row.extend(-float(v) for v in sc["feature_mse"][ch])
        rows.append(row)
        extra.append(sc.get("edge_terms", {}))
        dz_pairs.append({ch: sc.get("feature_mse_pairs", {}).get(ch, [])
                         for ch in CHANNELS})
        if (k + 1) % 24 == 0:
            print("  pairs %d/%d (%.0fs)" % (k + 1, len(pairs),
                                             time.time() - t0), flush=True)
    return (np.asarray(rows, dtype=np.float64),
            _edge_matrix(extra), dz_pairs)


def _pair_features(pairs, cfg=None):
    """Backward-compatible wrapper returning (X, edges) only."""
    X, edges, _dz = _pair_features_full(pairs, cfg)
    return X, edges


def _channel_score(mse_row, params, ch):
    """Scalar per-channel similarity from a -mse row under fitted params.

    Rows store v = -mse <= 0, so the non-negative MSE is ``-v``.  Uses the
    SAME ``VS.similarity_from_mse`` kernel as runtime scoring: per-dimension
    ``mean_d exp(-dz_d^2 / (T_ch * tol^2))``.  NEVER exp(-mean(dz^2)/scale).
    """
    off = sum(len(params.weights[c]) for c in CHANNELS[:CHANNELS.index(ch)])
    dim = len(params.weights[ch])
    v = np.asarray(mse_row[off:off + dim], dtype=np.float64)
    mse = np.maximum(-v, 0.0)
    return VS.similarity_from_mse(mse, params, ch)


def _channel_score_pairs(dz_rows, params, ch):
    """Runtime-parity score: mean over matched Place pairs of the per-dim
    kernel ``mean_d exp(-dz_d^2 / (T_ch * tol^2))``."""
    if not dz_rows:
        return 0.0
    vals = [VS.similarity_from_mse(np.asarray(row, dtype=np.float64),
                                   params, ch)
            for row in dz_rows]
    return float(np.mean(vals))


def fit(X, edges, labels, oa, ob, held_list, dz_pairs=None):
    """Fit node + edge parameters; LOO-21 refits BOTH inside every fold.

    Per-channel LOO keys are node similarity; ``edge`` is the mean channel
    edge_similarity and ``fused`` is mean_ch((node + edge)/2) -- both under
    the fold parameters, so no held-out object leaks into fitting.
    When ``dz_pairs`` is supplied, node scores use the runtime-parity
    per-matched-Place kernel average.
    """
    objs_all = list(oa) + list(ob)
    params = VS.fit_variable_similarity(X, labels, objs_all)
    edge_w, edge_t = VS.fit_edge_parameters(edges, labels, objs_all)
    loo_aucs = {}
    per_curve = {}
    ys = {ch: [] for ch in CHANNELS}
    cs = {ch: [] for ch in CHANNELS}
    ye, ce, yf, cf = [], [], [], []
    for held in held_list:
        keep = [i for i, (a, b) in enumerate(zip(oa, ob))
                if held not in (a, b)]
        here = [i for i in range(len(oa)) if i not in set(keep)]
        if not here:
            continue
        keep_labels = [labels[i] for i in keep]
        fold = VS.fit_variable_similarity(
            X[keep], keep_labels,
            [oa[i] for i in keep] + [ob[i] for i in keep])
        fw, ft = VS.fit_edge_parameters(
            edges[keep], keep_labels,
            [oa[i] for i in keep] + [ob[i] for i in keep])
        fold = VS.VariableSimilarity(
            weights=fold.weights, tolerances=fold.tolerances,
            edge_weights=fw, edge_tolerances=ft,
            channel_weights=fold.channel_weights, mode=fold.mode,
            structure_gain=fold.structure_gain)
        for i in here:
            ss = [(_channel_score_pairs(dz_pairs[i].get(ch), fold, ch)
                   if dz_pairs is not None
                   else _channel_score(X[i], fold, ch))
                  for ch in CHANNELS]
            es = [_edge_channel_score(edges[i], fold, ci)
                  for ci in range(len(CHANNELS))]
            for ch, s in zip(CHANNELS, ss):
                (ys[ch] if labels[i] else cs[ch]).append(s)
            (ye if labels[i] else ce).append(float(np.mean(es)))
            (yf if labels[i] else cf).append(
                float(np.mean([0.5 * (a + b) for a, b in zip(ss, es)])))
    for ch in CHANNELS:
        a = FIT.auc(ys[ch], cs[ch])
        per_curve[ch] = round(float(a), 4) if a is not None else None
        loo_aucs[ch] = float(a) if a is not None else 0.5
    ae = FIT.auc(ye, ce)
    per_curve["edge"] = round(float(ae), 4) if ae is not None else None
    af = FIT.auc(yf, cf)
    per_curve["fused"] = round(float(af), 4) if af is not None else None
    reliab = VS.reliability_from_auc(loo_aucs)
    params = VS.VariableSimilarity(
        weights=params.weights, tolerances=params.tolerances,
        edge_weights=edge_w, edge_tolerances=edge_t,
        channel_weights=reliab, mode="learned_static",
        structure_gain=0.25)
    return params, loo_aucs, per_curve, reliab


def save_profile(path, params, extra):
    CAL._cook_recipe()
    payload = {"schema": SCHEMA, "chance": 0.0,
               "vsim": params.as_dict(),
               "provenance": dict(MG.provenance(kind="code"))}
    payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    os.replace(tmp, path)


def load_profile(path):
    CAL._cook_recipe()
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError("unexpected vsim schema %r" % (doc.get("schema"),))
    if doc.get("chance") != 0.0:
        raise ValueError("vsim profile chance must be 0.0")
    MG.verify(doc.get("provenance") or {}, kind="code")
    return VS.VariableSimilarity.from_dict(doc["vsim"]), doc


def cmd_fit() -> int:
    objs = FIT.fit_objects()
    assert len(objs) == 32, len(objs)
    same = FIT.same_pairs(objs)
    cross = FIT.cross_pairs(objs, np.random.default_rng(FIT.SEED))
    pairs = same + cross
    labs = [True] * len(same) + [False] * len(cross)
    oa = [p[0] for p in pairs]
    ob = [p[2] for p in pairs]
    print("vsim fit: same=%d cross=%d (seed %d)"
          % (len(same), len(cross), FIT.SEED), flush=True)
    #: [v2 Arena] ablation flags (fit-relevant ones key the stats cache).
    cfg = FIT.parse_ablation(sys.argv[1:])
    if cfg.get("vsim_profile"):
        print("note: --vsim-profile accepted for CLI parity; fit_vsim fits "
              "raw feature_mse and does not consume a profile", flush=True)
    fit_key = json.dumps({k: cfg[k] for k in
                          ("pool_mode", "frame_mode", "vote_mode",
                           "edge_weight_mode", "refine_mode", "kind_mode",
                           "emit_mode")},
                         sort_keys=True)
    print("ablation:", fit_key, flush=True)

    #: res16 TRUE-UNSEEN cross pairs (residual minus fit32 overlap 16)
    r16 = FIT.res16_objects()
    fit_set = set(objs)
    unseen = sorted(set(r16) - fit_set)
    assert len(set(r16) & fit_set) == 16, "res16/fit32 overlap must be 16"
    r_pairs = FIT.cross_pairs(unseen, np.random.default_rng(FIT.SEED + 1))[:48]

    #: [P2 fix] non-default ablation flags hash the stats cache like
    #: m70_llr_fit.py (default keeps the un-hashed name).
    fit_cfg = json.loads(fit_key)
    is_default = (fit_cfg == {k: FIT.ABLATION_DEFAULTS[k] for k in fit_cfg})
    if is_default:
        CACHE = ROOT / "work" / "cache" / "m70" / "vsim_fit_stats.json"
    else:
        import hashlib
        h = hashlib.sha1(fit_key.encode()).hexdigest()[:10]
        CACHE = (ROOT / "work" / "cache" / "m70"
                 / ("vsim_fit_stats_%s.json" % h))
    #: [v2 Batch2] stats cache schema 2 stores edge_terms too; older caches
    #: (schema missing / != 2) miss cleanly and rebuild.
    STATS_SCHEMA = 3
    X = rX = edges = redges = dz_pairs = r_dz_pairs = None
    if "--refit" not in sys.argv and CACHE.exists():
        try:
            c = json.loads(CACHE.read_text())
            if c.get("pairs") == [list(p) for p in pairs] \
                    and c.get("r_pairs") == [list(p) for p in r_pairs] \
                    and c.get("ablation") == fit_key \
                    and c.get("stats_schema") == STATS_SCHEMA:
                X = np.asarray(c["X"], dtype=np.float64)
                rX = np.asarray(c["r_X"], dtype=np.float64)
                edges = np.asarray(c["edges"], dtype=np.float64)
                redges = np.asarray(c["r_edges"], dtype=np.float64)
                dz_pairs = c.get("dz_pairs")
                r_dz_pairs = c.get("r_dz_pairs")
                print("stats: cache hit (%s)" % CACHE.name, flush=True)
            else:
                print("stats: cache miss (schema/pairs/ablation changed)",
                      flush=True)
        except Exception as e:                      # pragma: no cover
            print("stats cache unusable: %s" % e, flush=True)
    if X is None:
        t0 = time.time()
        X, edges, dz_pairs = _pair_features_full(pairs, cfg)
        rX, redges, r_dz_pairs = _pair_features_full(r_pairs, cfg)
        print("stats: %.0fs (cached -> %s)" % (time.time() - t0, CACHE),
              flush=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(
            {"stats_schema": STATS_SCHEMA,
             "pairs": [list(p) for p in pairs],
             "r_pairs": [list(p) for p in r_pairs],
             "ablation": fit_key,
             "X": X.tolist(), "r_X": rX.tolist(),
             "edges": edges.tolist(), "r_edges": redges.tolist(),
             "dz_pairs": dz_pairs, "r_dz_pairs": r_dz_pairs}))
    #: [v2.3 Block B] dump per-pair per-dim dz^2 for the temperature tuner.
    if "--dump-dz2" in sys.argv:
        di = sys.argv.index("--dump-dz2")
        if di + 1 < len(sys.argv):
            import m70_tune_temps as TT
            doc = TT.make_dz2_doc(dz_pairs or [], labs, oa, ob)
            TT.write_dz2_doc(doc, sys.argv[di + 1])
            print("dz2 dump:", sys.argv[di + 1], flush=True)
    params, loo_aucs, per_curve, reliab = fit(X, edges, labs, oa, ob,
                                              CAL.LOO_OBJECTS,
                                              dz_pairs=dz_pairs)
    print("channel_weights:", json.dumps(reliab, sort_keys=True), flush=True)
    print("LOO-21 AUC (4 channels + fused):",
          json.dumps(per_curve, sort_keys=True), flush=True)

    #: res16 TRUE-UNSEEN check: fitted profile on unseen cross pairs.  These
    #: are RAW [0, 1] vsim similarities (NOT 0-centred LLRs), so there is no
    #: "chance == 0.0" claim here -- only the empirical distribution.
    res16_ch = {}
    def _r_node(i, ch):
        if r_dz_pairs is not None:
            return _channel_score_pairs(r_dz_pairs[i].get(ch), params, ch)
        return _channel_score(rX[i], params, ch)
    for ch in CHANNELS:
        vals = np.asarray([_r_node(i, ch)
                           for i in range(len(r_pairs))], dtype=np.float64)
        res16_ch[ch] = {"mean": round(float(vals.mean()), 4),
                        "std": round(float(vals.std()), 4),
                        "median": round(float(np.median(vals)), 4),
                        "n": int(vals.size)}
    fvals = np.asarray([float(np.mean([_r_node(i, ch) for ch in CHANNELS]))
                        for i in range(len(r_pairs))], dtype=np.float64)
    #: [v2 batch3] edge term on res16 too: mean_ch edge_similarity under the
    #: fitted edge_weights/edge_tolerances (node-only stats above stay as-is).
    evals = np.asarray([float(np.mean([_edge_channel_score(redges[i],
                                                          params, ci)
                                       for ci in range(len(CHANNELS))]))
                        for i in range(len(r_pairs))], dtype=np.float64)
    res16 = {"n_pairs": len(r_pairs), "n_objects": len(unseen),
             "overlap16_excluded": True,
             "scale": "raw [0, 1] vsim similarity distribution "
                      "(NOT a 0-centred LLR; no chance==0.0 claim)",
             "objects_source": "Topology/m58_null_reserved.json residual "
                               "minus fit32 overlap (16)",
             "per_channel": res16_ch,
             "fused": {"mean": round(float(fvals.mean()), 4),
                       "std": round(float(fvals.std()), 4),
                       "median": round(float(np.median(fvals)), 4),
                       "n": int(fvals.size)},
             "edge": {"mean": round(float(evals.mean()), 4),
                      "std": round(float(evals.std()), 4),
                      "median": round(float(np.median(evals)), 4),
                      "n": int(evals.size),
                      "scale": "mean_ch raw [0, 1] edge_similarity"}}
    print("res16 TRUE-UNSEEN cross pairs (n=%d, %d objects):"
          % (len(r_pairs), len(unseen)), flush=True)
    for ch in sorted(res16_ch):
        r = res16_ch[ch]
        print("  %-10s mean=%8.4f std=%8.4f median=%8.4f"
              % (ch, r["mean"], r["std"], r["median"]), flush=True)
    print("  %-10s mean=%8.4f std=%8.4f median=%8.4f"
          % ("edge", res16["edge"]["mean"], res16["edge"]["std"],
             res16["edge"]["median"]), flush=True)

    save_profile(OUT, params, {
        "fit": {"n_same": len(same), "n_cross": len(cross),
                "seed": FIT.SEED, "fit_objects": objs,
                "ablation": json.loads(fit_key),
                "feature_source": "feature_mse negated (diagnostics=True)"},
        "ablation": json.loads(fit_key),
        "feature_source": "feature_mse negated (diagnostics=True)",
        "edge_fit": {"edge_weights": list(params.edge_weights),
                     "edge_tolerances": list(params.edge_tolerances),
                     "terms": list(VS.EDGE_TERMS)},
        "loo21_auc": per_curve,
        "res16_unseen": res16,
        "notes": {
            "features": "feature_mse negated; per-dim mean squared z-diff "
                        "on matched Places (fit32 only)",
            "edge_params": ("FITTED by fit_edge_parameters: per-term "
                            "smoothed Cohen's d shrunk toward uniform, "
                            "bounded weights/tolerances, refit inside every "
                            "LOO-21 fold; geometric terms (bearing, "
                            "distance_ratio, extra) use ONLY rows with "
                            "co_present_frac > 0 so missing edges never "
                            "bias them, while co_present_frac uses ALL "
                            "rows (0 is its missing-edge value); zero-"
                            "signal / < MIN_SUPPORT objects -> uniform 1.0"),
            "zero_signal": "fit returns exact uniform on no positives / no "
                           "negatives / < MIN_SUPPORT objects; chance==0.0 "
                           "stored (the profile-level zero-signal contract); "
                           "res16_unseen scores the fitted profile on "
                           "true-unseen cross pairs and reports RAW [0, 1] "
                           "similarity statistics only (not a 0-centred LLR)",
            "discrimination": "4-channel 32-object discrimination incl. "
                              "STRUCTURE = LOO-21 per-channel node AUCs plus "
                              "edge (mean channel edge_similarity) and fused "
                              "(mean_ch((node+edge)/2)) under fold params "
                              "(node AND edge parameters refit per fold); "
                              "old 5-object cross_view_discrimination stays "
                              "a fast smoke test",
            "weights": "smoothed Cohen's d, shrunk toward uniform; bounded "
                       "[%g, %g]" % (VS.WEIGHT_MIN, VS.WEIGHT_MAX),
            "tolerances": "bounded [%g, %g]" % (VS.TOL_MIN, VS.TOL_MAX),
            "modulation": "structure_gain=0.25; bounded [%g, %g]; default "
                          "mode learned_static (structure_modulated is "
                          "opt-in)" % (VS.MOD_MIN_SCALE, VS.MOD_MAX_SCALE),
        },
    })
    print("wrote", OUT, flush=True)
    return 0


def cmd_verify() -> int:
    params, doc = load_profile(OUT)
    la = doc.get("loo21_auc") or {}
    assert set(la) == set(CHANNELS) | {"fused", "edge"}, sorted(la)
    ef = doc.get("edge_fit") or {}
    assert len(ef.get("edge_weights") or []) == len(VS.EDGE_TERMS)
    assert len(ef.get("edge_tolerances") or []) == len(VS.EDGE_TERMS)
    assert list(params.edge_weights) == ef["edge_weights"]
    assert all(0.0 <= v <= VS.CHANNEL_WEIGHT_MAX
               for v in params.channel_weights.values())
    unseen = doc.get("res16_unseen") or {}
    assert unseen.get("n_pairs", 0) > 0 and unseen.get("overlap16_excluded"), \
        unseen
    assert "chance" not in unseen and "raw [0, 1]" in unseen.get("scale", ""), \
        "res16_unseen is a raw similarity distribution, not a 0-centred LLR"
    assert set(unseen.get("per_channel") or {}) == set(CHANNELS)
    assert math.isfinite(unseen["fused"]["mean"])
    assert "ablation" in doc and "feature_source" in doc, sorted(doc)
    notes = doc.get("notes") or {}
    assert "discrimination" in notes, sorted(notes)
    print("verify OK: vsim mode=%s channel_weights=%s"
          % (params.mode, json.dumps(params.channel_weights, sort_keys=True)))
    print("  LOO-21 AUC:", json.dumps(la, sort_keys=True))
    return 0


def main() -> int:
    if "--verify" in sys.argv:
        return cmd_verify()
    return cmd_fit()


if __name__ == "__main__":
    raise SystemExit(main())
