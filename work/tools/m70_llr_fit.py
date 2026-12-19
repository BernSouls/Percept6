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

Curves: 4 channels x {node, edge} + GEOM:geom (aspect mismatch
|log(sx/sy)| / log 2 from match_pair's global_scale).  LOO-21: for each
held-out fit object, refit without any pair touching it, then score that
object's own same-vs-cross pairs -> per-curve AUC.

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


def fused_values(node, edge, geom):
    out = []
    for i in range(len(geom)):
        vals = [node[ch][i] for ch in CHANNELS] + [edge[ch][i] for ch in CHANNELS]
        out.append(float(np.mean(vals + [geom[i]])))
    return out


def loo_report(node, edge, geom, labs, oa, ob, held_list, tag=""):
    """Per-curve + fused LOO-21 AUCs (held-out object's own pairs)."""
    keys = [CAL.curve_key(ch, r) for ch in CHANNELS for r in ("node", "edge")]
    keys.append(CAL.curve_key(CAL.GEOM_CHANNEL, "geom"))
    per_key = {k: [] for k in keys + ["fused"]}
    for held in held_list:
        keep = [i for i, (a, b) in enumerate(zip(oa, ob)) if held not in (a, b)]
        here = [i for i in range(len(oa)) if i not in set(keep)]
        if not here:
            continue
        same_i = [i for i in here if labs[i]]
        cross_i = [i for i in here if not labs[i]]
        for ch in CHANNELS:
            for rel, arr in (("node", node[ch]), ("edge", edge[ch])):
                k = CAL.curve_key(ch, rel)
                ev = CAL.fit_evidence([arr[i] for i in keep],
                                      [labs[i] for i in keep],
                                      [oa[i] for i in keep], [ob[i] for i in keep],
                                      ch, rel)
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
        fused = fused_values(node, edge, geom)
        evf = CAL.fit_evidence([fused[i] for i in keep], [labs[i] for i in keep],
                               [oa[i] for i in keep], [ob[i] for i in keep],
                               "FUSED", "mean")
        af = auc([evf.score(fused[i]) for i in same_i],
                 [evf.score(fused[i]) for i in cross_i])
        if af is not None:
            per_key["fused"].append(af)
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

    t0 = time.time()
    node, edge, geom = stats_for(pairs)
    print("stats: %.0fs" % (time.time() - t0), flush=True)
    curves = fit_all(node, edge, geom, labs, oa, ob)
    for k, ev in curves.items():
        print("curve %-22s max|llr|=%.4f chance=%s" % (k, ev.max_abs, ev.chance),
              flush=True)

    # ---- res16 zero-signal: cross-only, must be EXACTLY neutral ----
    r16 = res16_objects()
    rng16 = np.random.default_rng(SEED + 1)
    r_pairs = cross_pairs(r16, rng16)[:48]
    r_node, r_edge, r_geom = stats_for(r_pairs)
    r_labs = [False] * len(r_pairs)
    r_oa = [p[0] for p in r_pairs]
    r_ob = [p[2] for p in r_pairs]
    r_curves = fit_all(r_node, r_edge, r_geom, r_labs, r_oa, r_ob)
    null_max = max(ev.max_abs for ev in r_curves.values())
    null_chance = {ev.chance for ev in r_curves.values()}
    assert null_max == 0.0 and null_chance == {0.0}, (null_max, null_chance)
    print("res16 zero-signal: max|llr|=%.1f chance=%s (n=%d cross-only)"
          % (null_max, null_chance, len(r_pairs)), flush=True)

    # ---- LOO-21 ----
    loo = loo_report(node, edge, geom, labs, oa, ob, CAL.LOO_OBJECTS)

    CAL.save_profile(OUT, curves, extra={
        "fit": {"n_same": len(same), "n_cross": len(cross), "seed": SEED,
                "views": list(VIEWS), "fit_objects": objs},
        "loo21": loo,
        "res16_null": {"max_abs_llr": null_max, "chance": 0.0,
                       "n_pairs": len(r_pairs), "objects_source":
                           "Topology/m58_null_reserved.json residual"},
    })
    print("wrote", OUT, flush=True)
    return 0


def cmd_verify() -> int:
    curves, extra = CAL.load_profile(OUT)
    assert all(ev.chance == 0.0 for ev in curves.values())
    assert len(curves) == 2 * len(CHANNELS) + 1, sorted(curves)
    null = extra.get("res16_null") or {}
    assert null.get("max_abs_llr") == 0.0, null
    assert null.get("chance") == 0.0, null
    loo = extra.get("loo21") or {}
    print("verify OK: %d curves, chance all 0.0, res16 null exact"
          % len(curves))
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
