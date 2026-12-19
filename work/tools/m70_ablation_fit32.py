"""[P0-6] fit32 ablation of the pair-selection / coverage variants.

Runs the SAME fit32 same/cross pairs as m70_llr_fit under three variants:
  (a) shipped      : blended selection + coverage multiplied (from the
                     P0-4-rescored llr_fit stats cache)
  (b) geom_first   : geometry+typed-edges-first selection, readout as
                     tie-break only
  (c) cov_sep      : blended selection, coverage reported separately
                     (never multiplied into the similarity)

Reports same-vs-cross AUC of the raw combined score per variant, overall
and for the round-object (apple/tomato) subset.  FIT32 only -- never DEV,
never CONFIRM.  Raw scores need no LOO (no fitting); the calibrated
curves' LOO-21 lives in m70_llr_fit.

Writes Topology/m70_ablation_fit32.json.
"""
from __future__ import annotations

import json
import math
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
from matching.m70 import correspondence as CP                     # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
OUT = ROOT / "Topology" / "m70_ablation_fit32.json"
CACHE = ROOT / "work" / "cache" / "m70" / "llr_fit_stats.json"
ROUND = ("apple", "tomato")


def score_pairs(pairs, selection="blended", coverage_mode="multiply"):
    """Raw combined score per pair under one variant."""
    out = []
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
        res = CP.match_pair(pa, pb, geoms_a=ga, geoms_b=gb,
                            selection=selection,
                            coverage_mode=coverage_mode)
        out.append(float(res["scores"]["combined"]))
        if (k + 1) % 24 == 0:
            print("  %s %d/%d (%.0fs)" % (selection + "/" + coverage_mode,
                                          k + 1, len(pairs),
                                          time.time() - t0), flush=True)
    return out


def subset_mask(pairs, labs):
    """Round-object mask: a pair counts if EITHER endpoint is apple/tomato."""
    return [(a.split("/")[0] in ROUND or b.split("/")[0] in ROUND)
            for a, _va, b, _vb in pairs]


def main() -> int:
    objs = FIT.fit_objects()
    same = FIT.same_pairs(objs)
    rng = np.random.default_rng(FIT.SEED)
    cross = FIT.cross_pairs(objs, rng)
    pairs = same + cross
    labs = [True] * len(same) + [False] * len(cross)
    assert len(pairs) == 192, len(pairs)

    if not CACHE.exists():
        print("ERROR: run m70_llr_fit.py first (stats cache missing):",
              CACHE, flush=True)
        return 2
    stats = json.loads(CACHE.read_text())
    assert stats.get("pairs") == [list(p) for p in pairs], \
        "stats cache pairs differ -- rerun m70_llr_fit --refit"
    shipped = ([float(v) for v in stats["combined"]]
               if "combined" in stats else None)
    if shipped is None:
        #: P0-4 stats cache stores node/edge arrays; raw combined is not
        #: stored -- recompute (a) live so all three variants are measured
        #: under the SAME code path.
        print("stats cache has no combined field -- scoring variant (a) live",
              flush=True)
        shipped = score_pairs(pairs)

    variants = {
        "a_shipped_blend_cov_mult": shipped,
        "b_geom_first": score_pairs(pairs, selection="geom_first"),
        "c_blend_cov_sep": score_pairs(pairs, coverage_mode="separate"),
    }
    mask = subset_mask(pairs, labs)
    same_l = [i for i, x in enumerate(labs) if x]
    cross_l = [i for i, x in enumerate(labs) if not x]
    round_idx = [i for i, m in enumerate(mask) if m]

    report = {
        "schema": "m70-ablation-fit32-v1",
        "protocol": ("fit32 same(96)+cross(96) pairs, seed %d, raw combined "
                     "score, same-vs-cross AUC; variants are pure "
                     "match_pair knobs (no tuning)" % FIT.SEED),
        "variants": {},
        "round_objects": sorted(ROUND),
    }
    for name, vals in variants.items():
        a_all = FIT.auc([vals[i] for i in same_l], [vals[i] for i in cross_l])
        rs = [i for i in same_l if i in set(round_idx)]
        rc = [i for i in cross_l if i in set(round_idx)]
        a_round = FIT.auc([vals[i] for i in rs], [vals[i] for i in rc])
        report["variants"][name] = {
            "auc_all": round(float(a_all), 4),
            "auc_round_objects": round(float(a_round), 4) if a_round else None,
            "n_same": len(same_l), "n_cross": len(cross_l),
            "n_round_same": len(rs), "n_round_cross": len(rc),
        }
        print("%-26s auc_all=%.4f auc_round=%.4f"
              % (name, a_all, a_round if a_round else float("nan")),
              flush=True)

    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    import os
    os.replace(tmp, OUT)
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
