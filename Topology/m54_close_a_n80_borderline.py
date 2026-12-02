"""M54 CLOSE-A — Power the 4 borderline axes at n=80 queries (40 objects x 2 query views:
090-022 and 045-000 vs stored 000-000) under M54_repaired_plus_FIX2 baseline.

Borderline axes (sc_40 > 0.55, CI_lo <= 0.50):
  idx 3  : DENSE_FIELD.lum      (n=40: 0.5650 [0.45, 0.66])
  idx 8  : PLACE_POOL.rg_con    (n=40: 0.5641 [0.46, 0.70])
  idx 9  : PLACE_POOL.by_con    (n=40: 0.5600 [0.50, 0.72])
  idx 30 : JUNCTION.ref_theta   (n=40: 0.5869 [0.49, 0.67])

Rule UNCHANGED: licensed iff sc_AUC > 0.55 AND CI_lo > 0.50 (200 shuffles, 2000-resample bootstrap).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from core import registries as R
from core.population import population_similarity_measured
from matching import placement_frontend as FE
from Topology.m52_c2_c4_axis_licensing import _auc, _img_path
from Topology.m54_close5_relicense import _extract_33_bag_repaired

CACHE_PATH = os.path.join(ROOT, ".cache", "m54_fix1_bags.json")
BORDERLINE = [
    (3, "a", "DENSE_FIELD", "lum"),
    (8, "b", "PLACE_POOL", "rg_con"),
    (9, "b", "PLACE_POOL", "by_con"),
    (30, "e", "JUNCTION", "ref_theta"),
]


def _eval_axis_n80(q_list: List[Tuple[int, int, str]], g_objs: List[Tuple[int, int]],
                   bags: Dict[str, List[List[float]]], ax_idx: int, ax,
                   rng: np.random.Generator) -> Dict[str, Any]:
    sc_s, sc_l = [], []
    per_q_sc = []
    for (qc, qi, qv_name) in q_list:
        qv = tuple(bags[f"{qc}/{qi}/{qv_name}"][ax_idx])
        row_s, row_l = [], []
        for (gc, gi) in g_objs:
            if qc != gc:
                continue
            gv = tuple(bags[f"{gc}/{gi}/000-000"][ax_idx])
            s = population_similarity_measured((qv,), (gv,), (ax,))
            if isinstance(s, tuple):
                s = s[0]
            val = float(s) if (s is not None and np.isfinite(s)) else 0.0
            lbl = 1 if qi == gi else 0
            sc_s.append(val)
            sc_l.append(lbl)
            row_s.append(val)
            row_l.append(lbl)
        per_q_sc.append(_auc(np.asarray(row_s), np.asarray(row_l)))

    sc_s_arr, sc_l_arr = np.asarray(sc_s), np.asarray(sc_l)
    sc_auc = _auc(sc_s_arr, sc_l_arr)
    sc_shuf = float(np.mean([_auc(sc_s_arr, rng.permutation(sc_l_arr)) for _ in range(200)]))
    pq = np.asarray(per_q_sc, dtype=np.float64)
    boots = np.mean(rng.choice(pq, size=(2000, len(pq)), replace=True), axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "sc_80": round(sc_auc, 4),
        "ci_lo_80": round(ci_lo, 4),
        "ci_hi_80": round(ci_hi, 4),
        "hw_80": round(0.5 * (ci_hi - ci_lo), 4),
        "shuf_80": round(sc_shuf, 4),
        "chance": 0.5,
        "licensed_80": bool(sc_auc > 0.55 and ci_lo > 0.50),
    }


def main() -> int:
    t0 = time.time()
    FE.apply_recipe()
    objs = [(c, inst) for c in range(1, 9) for inst in range(1, 6)]
    bags: Dict[str, List[List[float]]] = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as fh:
            bags = json.load(fh)

    todo = [(c, inst, "045-000") for (c, inst) in objs if f"{c}/{inst}/045-000" not in bags]
    print(f"M54 CLOSE-A — 4 borderline axes at n=80 queries | cached={len(bags)} todo={len(todo)} | "
          f"projected ~{len(todo)*14/60:.1f} min", flush=True)
    for i, (c, inst, v) in enumerate(todo, 1):
        bags[f"{c}/{inst}/{v}"] = _extract_33_bag_repaired(_img_path(c, inst, v))
        if i % 5 == 0 or i == len(todo):
            with open(CACHE_PATH, "w") as fh:
                json.dump(bags, fh)
            print(f"  extracted {i}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    q80 = [(c, inst, v) for (c, inst) in objs for v in ("090-022", "045-000")]
    rng = np.random.default_rng(20261118)
    ps_axes = R.POPULATION_AXES["PLACE_SIG"]
    rows = []
    print("\n" + "=" * 96)
    print("M54 CLOSE-A — 4 BORDERLINE AXES AT n=80 QUERIES (M54_repaired_plus_FIX2)")
    print("=" * 96)
    print(f"{'idx':>3s} | {'c':1s} | {'source_class':13s} | {'source_axis':12s} | {'sc_80':>6s} | {'95%CI_80':>11s} | {'hw80':>5s} | {'shuf':>6s} | {'lic80':>5s}")
    print("-" * 96)
    for idx, comp, src_cls, src_ax in BORDERLINE:
        res = _eval_axis_n80(q80, objs, bags, idx, ps_axes[idx], rng)
        rows.append({"idx": idx, "comp": comp, "source_class": src_cls, "source_axis": src_ax, **res})
        ci = f"[{res['ci_lo_80']:.2f},{res['ci_hi_80']:.2f}]"
        print(f"{idx:3d} | {comp} | {src_cls:13s} | {src_ax:12s} | {res['sc_80']:6.4f} | {ci:>11s} | "
              f"{res['hw_80']:5.3f} | {res['shuf_80']:6.4f} | {'YES' if res['licensed_80'] else 'no':>5s}")

    out_path = os.path.join(ROOT, "Topology", "m54_close_a_results.json")
    with open(out_path, "w") as fh:
        json.dump({"rows": rows, "baseline": "M54_repaired_plus_FIX2",
                   "seconds": round(time.time() - t0, 1)}, fh, indent=2)
    print(f"Wrote {out_path} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
