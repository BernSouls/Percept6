"""M54 FIX-1 & FIX-2c — Power-analysed licensing at n=40 queries (40 objects, 090-022 vs 000-000)
after FIX-2 (enclosure-pooled SurfaceLens priority).

Pre-registered power analysis:
  - At n=16 held-out queries, 95% query-clustered bootstrap CI half-width was ~0.16.
  - Scaling as 1/sqrt(n):
      n=40 queries -> projected half-width ~0.16 * sqrt(16/40) = 0.101 (resolves AUC >= 0.60 vs 0.50).
      n=80 queries -> projected half-width ~0.16 * sqrt(16/80) = 0.072 (resolves AUC >= 0.57 vs 0.50).
  - Rule UNCHANGED: licensed iff sc_AUC > 0.55 AND CI_lo > 0.50 (200 shuffles, 2000-resample bootstrap).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from core import registries as R
from matching import placement_frontend as FE
from Topology.m52_c2_c4_axis_licensing import PLACE_SIG_SPEC, _eval_axis, _img_path
from Topology.m54_close5_relicense import _extract_33_bag_repaired

CACHE_PATH = os.path.join(ROOT, ".cache", "m54_fix1_bags.json")
OLD_CACHE_PATH = os.path.join(ROOT, ".cache", "m54_close5_bags.json")


def main() -> int:
    t0 = time.time()
    print("=" * 112)
    print("M54 FIX-1 PRE-REGISTERED POWER ANALYSIS")
    print("  n=16 observed half-width ~0.16 -> n=40 projected half-width ~0.101 -> n=80 projected ~0.072")
    print("  Running n=40 queries (40 objects, k=1 stored 000-000 vs query 090-022) under M54_repaired + FIX-2")
    print("=" * 112, flush=True)

    FE.apply_recipe()
    objs = [(c, inst) for c in range(1, 9) for inst in range(1, 6)]  # 40 objects
    keys = [(c, inst, v) for (c, inst) in objs for v in ("000-000", "090-022")]

    bags: Dict[str, List[List[float]]] = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as fh:
            bags = json.load(fh)

    todo = [k for k in keys if f"{k[0]}/{k[1]}/{k[2]}" not in bags]
    print(f"Views: 80 total | cached={len(bags)} todo={len(todo)} | projected ~{len(todo)*14/60:.1f} min", flush=True)

    for idx, (c, inst, v) in enumerate(todo, 1):
        k = f"{c}/{inst}/{v}"
        bags[k] = _extract_33_bag_repaired(_img_path(c, inst, v))
        if idx % 5 == 0 or idx == len(todo):
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            with open(CACHE_PATH, "w") as fh:
                json.dump(bags, fh)
            print(f"  extracted {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    q16 = [(c, inst) for c in range(1, 9) for inst in (4, 5)]
    q40 = list(objs)
    rng = np.random.default_rng(20261118)
    ps_axes = R.POPULATION_AXES["PLACE_SIG"]

    rows = []
    for idx, comp, src_cls, src_ax in PLACE_SIG_SPEC:
        r16 = _eval_axis(q16, objs, bags, idx, ps_axes[idx], rng)
        r40 = _eval_axis(q40, objs, bags, idx, ps_axes[idx], rng)
        hw16 = round(0.5 * (r16["sc_ci_hi"] - r16["sc_ci_lo"]), 4)
        hw40 = round(0.5 * (r40["sc_ci_hi"] - r40["sc_ci_lo"]), 4)
        lic16 = bool(r16["sc_auc"] > 0.55 and r16["sc_ci_lo"] > 0.50)
        lic40 = bool(r40["sc_auc"] > 0.55 and r40["sc_ci_lo"] > 0.50)
        rows.append({
            "idx": idx, "comp": comp, "source_class": src_cls, "source_axis": src_ax,
            "sc_16": r16["sc_auc"], "hw_16": hw16, "lic_16": lic16,
            "sc_40": r40["sc_auc"], "ci_lo_40": r40["sc_ci_lo"], "ci_hi_40": r40["sc_ci_hi"],
            "hw_40": hw40, "shuf_40": r40["sc_shuf"], "lic_40": lic40,
        })

    print("\n" + "=" * 116)
    print("M54 FIX-1 & FIX-2c — LICENSING AT n=16 vs n=40 QUERIES (M54_repaired + FIX-2 baseline)")
    print("=" * 116)
    print(f"{'idx':>3s} | {'c':1s} | {'source_class':13s} | {'source_axis':12s} | {'sc_16':>6s} | {'hw16':>5s} | {'sc_40':>6s} | {'95%CI_40':>11s} | {'hw40':>5s} | {'shuf':>6s} | {'l16':>3s} | {'l40':>3s}")
    print("-" * 116)
    for r in rows:
        ci = f"[{r['ci_lo_40']:.2f},{r['ci_hi_40']:.2f}]"
        print(f"{r['idx']:3d} | {r['comp']} | {r['source_class']:13s} | {r['source_axis']:12s} | "
              f"{r['sc_16']:6.4f} | {r['hw_16']:5.3f} | {r['sc_40']:6.4f} | {ci:>11s} | {r['hw_40']:5.3f} | "
              f"{r['shuf_40']:6.4f} | {'YES' if r['lic_16'] else 'no':>3s} | {'YES' if r['lic_40'] else 'no':>3s}")

    n16 = sum(1 for r in rows if r["lic_16"])
    n40 = sum(1 for r in rows if r["lic_40"])
    mean_hw16 = float(np.mean([r["hw_16"] for r in rows]))
    mean_hw40 = float(np.mean([r["hw_40"] for r in rows]))
    new_mask = tuple(r["lic_40"] for r in rows)
    print(f"\nLicensed count: n=16 -> {n16}/33 (mean hw={mean_hw16:.3f}) | n=40 -> {n40}/33 (mean hw={mean_hw40:.3f})")
    print(f"Reconciled PLACE_SIG_MATCHED_MASK = {new_mask}")

    out_path = os.path.join(ROOT, "Topology", "m54_fix1_results.json")
    with open(out_path, "w") as fh:
        json.dump({"rows": rows, "n_lic_16": n16, "n_lic_40": n40,
                   "mean_hw_16": round(mean_hw16, 4), "mean_hw_40": round(mean_hw40, 4),
                   "new_mask": list(new_mask), "baseline": "M54_repaired_plus_FIX2",
                   "seconds": round(time.time() - t0, 1)}, fh, indent=2)
    print(f"Wrote {out_path} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
