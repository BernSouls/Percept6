"""[M70 Item 6] fit the calibrated LLR Evidence curves on FIT32 only.

usage:
  python work/tools/m70_llr_fit.py            # fit + write profile
  python work/tools/m70_llr_fit.py --verify   # reload + check contracts

Pairs (seed 20261217):
  same  : each fit32 object x its 3 view pairs among
          (090-022, 000-000, 045-000)            = 96 pairs
  cross : seeded partner/views per fit object     = 96 pairs
  res16 : seeded cross-only pairs from the m58 residual objects --
          fitted with NO positives -> must be EXACTLY neutral
          (max |llr| == 0.0, chance == 0.0): the zero-signal contract.

Curves: 4 channels x {node, edge} + GEOM:geom (aspect MATCHNESS =
1 - min(1, |log(sx/sy)| / log 2) from match_pair's global_scale; polarity
fixed so the non-decreasing calibrator is correct -- raw mismatch made the
curve flat/always-positive).  LOO-21: for each
held-out fit object, refit without any pair touching it, then score that
object's own same-vs-cross pairs -> per-curve AUC.

Phase B: [P0-3] the held-out FUSED LOO uses the exact shipped formula
mean_ch(node_c.score + edge_c.score) on the train-fitted curves (no 10th
curve on raw node+edge); [Req-5] a transparent fit32-only per-channel
weight vector is fitted, stored in the profile, and the LOO-21 reports
unweighted vs fit32-weighted fused side by side.

Writes Topology/m70_llr_profile.json (stamped kind='code' provenance).
FIT32 only -- never DEV, never CONFIRM.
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
from matching.m70 import CHANNELS, calibration as CAL             # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
VIEWS = ("090-022", "000-000", "045-000")
SEED = 20261217
OUT = ROOT / "Topology" / "m70_llr_profile.json"


def fit_objects():
    m = json.loads((ROOT / "Topology" / "m66_s6_fit_manifest.json").read_text())
    return sorted(m["fit_objects"])


def res16_objects():
    return sorted(set(json.loads(
        (ROOT / "Topology" / "m58_null_reserved.json").read_text())["residual"]))


def same_pairs(objs):
    out = []
    for o in objs:
        for i in range(len(VIEWS)):
            for j in range(i + 1, len(VIEWS)):
                out.append((o, VIEWS[i], o, VIEWS[j]))
    return out


def cross_pairs(objs, rng):
    out = []
    for o in objs:
        others = [x for x in objs if x != o]
        for _ in range(3):                    # 3 cross pairs per object = 96
            partner = others[int(rng.integers(len(others)))]
            va = VIEWS[int(rng.integers(len(VIEWS)))]
            vb = VIEWS[int(rng.integers(len(VIEWS)))]
            # canonical direction: lexicographic (object, view) first
            a, b = sorted([(o, va), (partner, vb)])
            out.append((a[0], a[1], b[0], b[1]))
    return out


def stats_for(pairs):
    """Run the shared correspondence once per pair; return raw stats."""
    node = {ch: [] for ch in CHANNELS}
    edge = {ch: [] for ch in CHANNELS}
    geom = []
    t0 = time.time()
    for k, (oa, va, ob, vb) in enumerate(pairs):
        pa = MC.load_map(LB.image_path(CORPUS, oa, view=va), "%s:%s" % (oa, va), oa)
        pb = MC.load_map(LB.image_path(CORPUS, ob, view=vb), "%s:%s" % (ob, vb), ob)
        _, ga = MC.load_geoms(LB.image_path(CORPUS, oa, view=va), "%s:%s" % (oa, va), oa)
        _, gb = MC.load_geoms(LB.image_path(CORPUS, ob, view=vb), "%s:%s" % (ob, vb), ob)
        res = CP.match_pair(pa, pb, geoms_a=ga, geoms_b=gb)
        sc = res["scores"]
        for ch in CHANNELS:
            node[ch].append(float(sc["node"][ch]))
            edge[ch].append(float(sc["topology"][ch]))
        sx, sy = res["global_scale"]
        geom.append(float(min(1.0, abs(math.log(sx / sy)) / math.log(2.0))))
        if (k + 1) % 24 == 0:
            print("  pairs %d/%d (%.0fs)" % (k + 1, len(pairs),
                                             time.time() - t0), flush=True)
    return node, edge, geom


def auc(same_vals, cross_vals):
    """P(same > cross) + 0.5 ties; None when either side is empty."""
    if not same_vals or not cross_vals:
        return None
    s = np.asarray(same_vals, dtype=np.float64)
    c = np.asarray(cross_vals, dtype=np.float64)
    return float(((s[:, None] > c[None, :]).sum()
                  + 0.5 * (s[:, None] == c[None, :]).sum()) / (len(s) * len(c)))


def fit_all(node, edge, geom, labs, oa, ob, root=None):
    curves = {}
    for ch in CHANNELS:
        curves[CAL.curve_key(ch, "node")] = CAL.fit_evidence(
            node[ch], labs, oa, ob, ch, "node", root=root)
        curves[CAL.curve_key(ch, "edge")] = CAL.fit_evidence(
            edge[ch], labs, oa, ob, ch, "edge", root=root)
    curves[CAL.curve_key(CAL.GEOM_CHANNEL, "geom")] = CAL.fit_evidence(
        geom, labs, oa, ob, CAL.GEOM_CHANNEL, "geom", root=root)
    return curves


def fused_scores(curves, node, edge, idxs, weights=None):
    """[P0-3] the EXACT shipped fused formula: for pair i,
    mean_ch(node_curve.score(node[ch][i]) + edge_curve.score(edge[ch][i])),
    optionally channel-weighted (Req-5: weights normalised by their sum).
    GEOM is excluded (diagnostic-only curve)."""
    w = {ch: float((weights or {}).get(ch, 1.0)) for ch in CHANNELS}
    tw = sum(w.values()) or 1.0
    out = []
    for i in idxs:
        acc = 0.0
        for ch in CHANNELS:
            acc += w[ch] * (curves[CAL.curve_key(ch, "node")].score(node[ch][i])
                            + curves[CAL.curve_key(ch, "edge")].score(edge[ch][i]))
        out.append(acc / tw)
    return out


def channel_weights(node, edge, labs):
    """[Req-5 step 1] transparent non-negative per-channel weights, fit on
    fit32 ONLY: d_ch = mean(same raw node+edge) - mean(cross raw node+edge),
    clipped at 0, normalised to mean weight 1.  All-non-positive -> uniform.
    Re-computed inside each LOO fold from that fold's TRAIN pairs (the
    held-out object never influences its own weights)."""
    sep = {}
    n = len(labs)
    for ch in CHANNELS:
        same_v = [node[ch][i] + edge[ch][i] for i in range(n) if labs[i]]
        cross_v = [node[ch][i] + edge[ch][i] for i in range(n) if not labs[i]]
        sep[ch] = max(0.0, float(np.mean(same_v)) - float(np.mean(cross_v)))
    tot = sum(sep.values())
    if tot <= 0.0:
        return {ch: 1.0 for ch in CHANNELS}
    return {ch: 4.0 * sep[ch] / tot for ch in CHANNELS}


def loo_report(node, edge, geom, labs, oa, ob, held_list, tag=""):
    """Per-curve + fused LOO-21 AUCs (held-out object's own pairs).

    [P0-3] the held-out fused score is the EXACT shipped formula
    ``fused_scores`` applied to the TRAIN-fitted node/edge curves -- not a
    10th curve fit on raw node+edge.  [Req-5] both the unweighted fused
    and the fit32-weighted fused (weights re-fit on each fold's TRAIN
    pairs via ``channel_weights``) are reported side by side.
    """
    keys = [CAL.curve_key(ch, r) for ch in CHANNELS for r in ("node", "edge")]
    keys.append(CAL.curve_key(CAL.GEOM_CHANNEL, "geom"))
    per_key = {k: [] for k in keys + ["fused", "fused_weighted"]}
    for held in held_list:
        keep = [i for i, (a, b) in enumerate(zip(oa, ob)) if held not in (a, b)]
        here = [i for i in range(len(oa)) if i not in set(keep)]
        if not here:
            continue
        same_i = [i for i in here if labs[i]]
        cross_i = [i for i in here if not labs[i]]
        fitted = {}
        for ch in CHANNELS:
            for rel, arr in (("node", node[ch]), ("edge", edge[ch])):
                k = CAL.curve_key(ch, rel)
                ev = CAL.fit_evidence([arr[i] for i in keep],
                                      [labs[i] for i in keep],
                                      [oa[i] for i in keep], [ob[i] for i in keep],
                                      ch, rel)
                fitted[k] = ev
                a = auc([ev.score(arr[i]) for i in same_i],
                        [ev.score(arr[i]) for i in cross_i])
                if a is not None:
                    per_key[k].append(a)
        evg = CAL.fit_evidence([geom[i] for i in keep], [labs[i] for i in keep],
                               [oa[i] for i in keep], [ob[i] for i in keep],
                               CAL.GEOM_CHANNEL, "geom")
        ag = auc([evg.score(geom[i]) for i in same_i],
                 [evg.score(geom[i]) for i in cross_i])
        if ag is not None:
            per_key[CAL.curve_key(CAL.GEOM_CHANNEL, "geom")].append(ag)
        #: [P0-3] fused from the SAME fitted node/edge curves (shipped formula)
        fh = fused_scores(fitted, node, edge, here)
        af = auc([fh[j] for j, i in enumerate(here) if labs[i]],
                 [fh[j] for j, i in enumerate(here) if not labs[i]])
        if af is not None:
            per_key["fused"].append(af)
        #: [Req-5] weighted variant: weights fit on this fold's TRAIN pairs
        w_fold = channel_weights(
            {ch: [node[ch][i] for i in keep] for ch in CHANNELS},
            {ch: [edge[ch][i] for i in keep] for ch in CHANNELS},
            [labs[i] for i in keep])
        fw = fused_scores(fitted, node, edge, here, weights=w_fold)
        aw = auc([fw[j] for j, i in enumerate(here) if labs[i]],
                 [fw[j] for j, i in enumerate(here) if not labs[i]])
        if aw is not None:
            per_key["fused_weighted"].append(aw)
    out = {}
    for k, v in per_key.items():
        if v:
            out[k] = {"mean_auc": round(float(np.mean(v)), 4),
                      "n": len(v), "min": round(float(np.min(v)), 4),
                      "max": round(float(np.max(v)), 4)}
    print("LOO%s:" % tag, json.dumps(out, indent=1, sort_keys=True), flush=True)
    return out


def cmd_fit() -> int:
    objs = fit_objects()
    assert len(objs) == 32, len(objs)
    same = same_pairs(objs)
    rng = np.random.default_rng(SEED)
    cross = cross_pairs(objs, rng)
    pairs = same + cross
    labs = [True] * len(same) + [False] * len(cross)
    oa = [p[0] for p in pairs]
    ob = [p[2] for p in pairs]
    print("same=%d cross=%d (seed %d)" % (len(same), len(cross), SEED), flush=True)

    #: res16 TRUE-UNSEEN cross pairs (residual minus the 16 objects that
    #: overlap fit32) -- scored by the FITTED fit32 curves below.  The
    #: empty-positive (cross-only fit -> neutral) contract is a unit test
    #: in tests/test_m70_calibration.py, not this check.
    r16 = res16_objects()
    fit_set = set(objs)
    unseen = sorted(set(r16) - fit_set)
    assert len(set(r16) & fit_set) == 16, "res16/fit32 overlap must be 16"
    rng16 = np.random.default_rng(SEED + 1)
    r_pairs = cross_pairs(unseen, rng16)[:48]

    CACHE = ROOT / "work" / "cache" / "m70" / "llr_fit_stats.json"
    node = edge = geom = r_node = r_edge = r_geom = None
    if "--refit" not in sys.argv and CACHE.exists():
        try:
            c = json.loads(CACHE.read_text())
            if c.get("pairs") == [list(p) for p in pairs] \
                    and c.get("r_pairs") == [list(p) for p in r_pairs]:
                node, edge, geom = c["node"], c["edge"], c["geom"]
                r_node, r_edge, r_geom = c["r_node"], c["r_edge"], c["r_geom"]
                print("stats: cache hit (%s)" % CACHE.name, flush=True)
        except Exception as e:                      # pragma: no cover
            print("stats cache unusable: %s" % e, flush=True)
    if node is None:
        t0 = time.time()
        node, edge, geom = stats_for(pairs)
        r_node, r_edge, r_geom = stats_for(r_pairs)
        print("stats: %.0fs (cached -> %s)" % (time.time() - t0, CACHE),
              flush=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(
            {"pairs": [list(p) for p in pairs],
             "r_pairs": [list(p) for p in r_pairs],
             "node": node, "edge": edge, "geom": geom,
             "r_node": r_node, "r_edge": r_edge, "r_geom": r_geom}))
    #: [GEOM polarity bugfix] the raw stat is aspect MISMATCH (0 = same,
    #: 1 = 2x mismatch) but PAVA is non-decreasing -- fit/score GEOM on
    #: MATCHNESS = 1 - mismatch so high LLR means "same aspect".  The
    #: stats cache keeps the raw mismatch; this is the single transform
    #: point, so fit, LOO and res16 scoring all see the same polarity.
    geom = [1.0 - g for g in geom]
    r_geom = [1.0 - g for g in r_geom]
    curves = fit_all(node, edge, geom, labs, oa, ob)
    weights = channel_weights(node, edge, labs)      #: [Req-5] fit32 only
    print("channel_weights:", json.dumps(weights, sort_keys=True), flush=True)
    for k, ev in curves.items():
        print("curve %-22s max|llr|=%.4f chance=%s" % (k, ev.max_abs, ev.chance),
              flush=True)

    # ---- score the FITTED curves on true-unseen res16 cross pairs ----
    def _arr(d, e, g, key):
        ch, rel = key.split(":")
        return d[ch] if rel == "node" else (e[ch] if rel == "edge" else g)
    res16_report = {}
    n_r = len(r_pairs)
    for k, ev in curves.items():
        vals = [ev.score(v) for v in _arr(r_node, r_edge, r_geom, k)]
        assert all(math.isfinite(v) for v in vals)
        res16_report[k] = {"mean": round(float(np.mean(vals)), 4),
                           "std": round(float(np.std(vals)), 4),
                           "median": round(float(np.median(vals)), 4),
                           "n": n_r, "chance": ev.chance}
    fused_r = [float(np.mean([curves[CAL.curve_key(ch, "node")].score(r_node[ch][i])
                              + curves[CAL.curve_key(ch, "edge")].score(r_edge[ch][i])
                              for ch in CHANNELS])) for i in range(n_r)]
    res16_report["fused_4ch"] = {"mean": round(float(np.mean(fused_r)), 4),
                                 "std": round(float(np.std(fused_r)), 4),
                                 "median": round(float(np.median(fused_r)), 4),
                                 "n": n_r, "chance": 0.0}
    print("res16 TRUE-UNSEEN cross pairs (n=%d, %d objects, overlap16 excluded),"
          " fitted-curve LLR:" % (n_r, len(unseen)), flush=True)
    for k in sorted(res16_report):
        r = res16_report[k]
        print("  %-22s mean=%8.4f std=%8.4f median=%8.4f"
              % (k, r["mean"], r["std"], r["median"]), flush=True)

    # ---- LOO-21 ----
    loo = loo_report(node, edge, geom, labs, oa, ob, CAL.LOO_OBJECTS)

    CAL.save_profile(OUT, curves, extra={
        "fit": {"n_same": len(same), "n_cross": len(cross), "seed": SEED,
                "views": list(VIEWS), "fit_objects": objs},
        "channel_weights": weights,
        "channel_weights_method": (
            "clip0(mean same (node+edge) - mean cross (node+edge)) per "
            "channel on fit32 pairs, normalised to mean weight 1; "
            "re-fit inside each LOO fold on TRAIN pairs only"),
        "notes": {
            "M10": ("fit32 view overlap: READOUT_SCALES / "
                    "READOUT_TEMPERATURE and the LLR curves are all fitted "
                    "on the same fit32 objects/views -- correlated reuse, "
                    "disclosed, no cross-fitting claimed"),
            "M11": ("READOUT_SCALES used the first [:100] salience-ranked "
                    "Places per view while runtime matching uses up to 200 "
                    "Places -- subset mismatch, disclosed"),
        },
        "loo21": loo,
        "res16_unseen": {"n_pairs": n_r, "n_objects": len(unseen),
                         "overlap16_excluded": True,
                         "objects_source":
                             "Topology/m58_null_reserved.json residual minus "
                             "fit32 overlap (16)",
                         "per_curve": res16_report},
    })
    print("wrote", OUT, flush=True)
    return 0


def cmd_verify() -> int:
    curves, extra = CAL.load_profile(OUT)
    assert all(ev.chance == 0.0 for ev in curves.values())
    assert len(curves) == 2 * len(CHANNELS) + 1, sorted(curves)
    unseen = extra.get("res16_unseen") or {}
    assert unseen.get("n_pairs", 0) > 0 and unseen.get("overlap16_excluded"), \
        unseen
    for k, r in (unseen.get("per_curve") or {}).items():
        assert math.isfinite(r["mean"]) and r["chance"] == 0.0, (k, r)
    loo = extra.get("loo21") or {}
    w = extra.get("channel_weights") or {}
    assert set(w) == set(CHANNELS) and all(v >= 0.0 for v in w.values()), w
    assert "fused" in loo and "fused_weighted" in loo, sorted(loo)
    notes = extra.get("notes") or {}
    assert "M10" in notes and "M11" in notes, sorted(notes)
    print("verify OK: %d curves, chance all 0.0, res16 unseen n=%s"
          % (len(curves), unseen.get("n_pairs")))
    print("  channel_weights:", json.dumps(w, sort_keys=True))
    for k in sorted(loo):
        print("  LOO %-22s mean_auc=%.4f n=%d"
              % (k, loo[k]["mean_auc"], loo[k]["n"]))
    return 0


def main() -> int:
    if "--verify" in sys.argv:
        return cmd_verify()
    return cmd_fit()


if __name__ == "__main__":
    raise SystemExit(main())
