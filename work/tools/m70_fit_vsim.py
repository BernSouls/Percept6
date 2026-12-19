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
    objects the fitter returns the exact uniform model (chance == 0.0).

Contract notes (v1):
  * ``edge_weights`` / ``edge_tolerances`` are UNIFORM PLACEHOLDERS v1 -- the
    fitter does not fit them yet (edge terms stay unweighted in this pass;
    marked explicitly in the profile notes);
  * zero-signal / res16: ``fit_variable_similarity`` returns the exact
    uniform model when there are no positives, no negatives, or fewer than
    MIN_SUPPORT distinct objects, and the stored profile stores chance == 0.0.
    The fitted model should still be scored on the res16 true-unseen cross
    pairs by Arena as a chance check (not computed here because it needs
    ETH-80).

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


def _pair_features(pairs):
    """Per-pair feature matrix (n, len(FEATURE_LAYOUT)) = -mean squared diff."""
    rows, extra = [], []
    t0 = time.time()
    for k, (oa, va, ob, vb) in enumerate(pairs):
        pa = MC.load_map(LB.image_path(CORPUS, oa, view=va),
                         "%s:%s" % (oa, va), oa)
        pb = MC.load_map(LB.image_path(CORPUS, ob, view=vb),
                         "%s:%s" % (ob, vb), ob)
        _, ga = MC.load_geoms(LB.image_path(CORPUS, oa, view=va),
                              "%s:%s" % (oa, va), oa)
        _, gb = MC.load_geoms(LB.image_path(CORPUS, ob, view=vb),
                              "%s:%s" % (ob, vb), ob)
        res = CP.match_pair(pa, pb, geoms_a=ga, geoms_b=gb, diagnostics=True)
        sc = res["scores"]
        row = []
        for ch in CHANNELS:
            row.extend(-float(v) for v in sc["feature_mse"][ch])
        rows.append(row)
        extra.append(sc.get("edge_terms", {}))
        if (k + 1) % 24 == 0:
            print("  pairs %d/%d (%.0fs)" % (k + 1, len(pairs),
                                             time.time() - t0), flush=True)
    return np.asarray(rows, dtype=np.float64), extra


def _channel_score(mse_row, params, ch):
    """Scalar per-channel similarity from a -mse row under fitted params.

    Rows store v = -mse <= 0, so the non-negative MSE is ``-v``.  Uses the
    SAME ``VS.similarity_from_mse`` kernel as runtime scoring (temperature
    included): exp(-mse / (READOUT_TEMPERATURE[ch] * tol^2)).  [fix] the old
    ``np.exp(-max(v, 0)/t^2)`` was exp(0) == 1.0 for every pair -> all LOO
    AUCs collapsed to 0.5000.
    """
    off = sum(len(params.weights[c]) for c in CHANNELS[:CHANNELS.index(ch)])
    dim = len(params.weights[ch])
    v = np.asarray(mse_row[off:off + dim], dtype=np.float64)
    mse = np.maximum(-v, 0.0)
    return VS.similarity_from_mse(mse, params, ch)


def fit(X, labels, oa, ob, held_list):
    params = VS.fit_variable_similarity(X, labels, list(oa) + list(ob))
    loo_aucs = {}
    per_curve = {}
    for ch in CHANNELS:
        ys, cs = [], []
        for held in held_list:
            keep = [i for i, (a, b) in enumerate(zip(oa, ob))
                    if held not in (a, b)]
            here = [i for i in range(len(oa)) if i not in set(keep)]
            if not here:
                continue
            fold = VS.fit_variable_similarity(
                X[keep], [labels[i] for i in keep],
                [oa[i] for i in keep] + [ob[i] for i in keep])
            for i in here:
                s = _channel_score(X[i], fold, ch)
                (ys if labels[i] else cs).append(s)
        a = FIT.auc(ys, cs)
        per_curve[ch] = round(float(a), 4) if a is not None else None
        loo_aucs[ch] = float(a) if a is not None else 0.5
    reliab = VS.reliability_from_auc(loo_aucs)
    params = VS.VariableSimilarity(
        weights=params.weights, tolerances=params.tolerances,
        edge_weights=params.edge_weights,
        edge_tolerances=params.edge_tolerances,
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
    X, _edges = _pair_features(pairs)
    params, loo_aucs, per_curve, reliab = fit(X, labs, oa, ob,
                                              CAL.LOO_OBJECTS)
    print("channel_weights:", json.dumps(reliab, sort_keys=True), flush=True)
    print("LOO-21 per-channel AUC:", json.dumps(per_curve, sort_keys=True),
          flush=True)
    save_profile(OUT, params, {
        "fit": {"n_same": len(same), "n_cross": len(cross),
                "seed": FIT.SEED, "fit_objects": objs},
        "loo21_auc": per_curve,
        "notes": {
            "features": "feature_mse negated; per-dim mean squared z-diff "
                        "on matched Places (fit32 only)",
            "edge_params": "UNIFORM PLACEHOLDERS v1 -- edge_weights and "
                           "edge_tolerances are NOT fitted in this pass; "
                           "all 1.0 (neutral) until a later fit32 fit",
            "zero_signal": "fit returns exact uniform on no positives / no "
                           "negatives / < MIN_SUPPORT objects; chance==0.0 "
                           "stored; res16 true-unseen chance check left to "
                           "Arena (needs ETH-80)",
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
    assert set(doc.get("loo21_auc") or {}) == set(CHANNELS)
    assert all(0.0 <= v <= VS.CHANNEL_WEIGHT_MAX
               for v in params.channel_weights.values())
    print("verify OK: vsim mode=%s channel_weights=%s"
          % (params.mode, json.dumps(params.channel_weights, sort_keys=True)))
    return 0


def main() -> int:
    if "--verify" in sys.argv:
        return cmd_verify()
    return cmd_fit()


if __name__ == "__main__":
    raise SystemExit(main())
