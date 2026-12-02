"""M54 CLOSE-5 — Post-repair 40-object k=1 re-licensing of all 33 PLACE_SIG axes.

Baseline: M54 shipped defaults (all 6 front-end fixes/capabilities ON + fixed interior_field_for).
Protocol (unchanged from C2/C4):
  - 40 objects (instances 1..5 of all 8 ETH-80 classes), k=1 stored 000-000 vs query 090-022.
  - Held-out 16 queries (instances 4..5) vs 40-object gallery (4 same-class distractors, 39 total).
  - 200-permutation shuffle control, chance = 0.500, 2000-resample query-clustered bootstrap 95% CI.
  - Decision rule (unchanged): licensed iff held-out SAME-CLASS AUC > 0.55 AND CI_lo > 0.50.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from core import population as POP, registries as R
from matching import placement_frontend as FE, placement_pool as PP
from perception import local_difference as LD, pooling as PL
from perception.interior_field import interior_field_for
from Topology.m52_c2_c4_axis_licensing import (
    CLASS_NAMES, PLACE_SIG_SPEC, _eval_axis, _img_path, _soft_bag,
)

CACHE_PATH = os.path.join(ROOT, ".cache", "m54_close5_bags.json")
PRE_PATH = os.path.join(ROOT, "Topology", "m52_c2_c4_results.json")


def _weighted_soft_bag(pops: Sequence[Tuple[Tuple[float, ...], ...]],
                       weights: Sequence[float], axes) -> List[List[float]]:
    if not pops:
        return [[1.0 / a.n_bins] * a.n_bins for a in axes]
    out = []
    for k, ax in enumerate(axes):
        acc = np.zeros(ax.n_bins, dtype=np.float64)
        for p, w in zip(pops, weights):
            if w > 1e-4 and k < len(p) and len(p[k]) == ax.n_bins:
                acc += float(w) * np.asarray(p[k], dtype=np.float64)
        s = float(acc.sum())
        if s > 0.0:
            acc /= s
        else:
            acc[:] = 1.0 / ax.n_bins
        out.append([float(x) for x in acc])
    return out


def _extract_33_bag_repaired(path: str) -> List[List[float]]:
    img, cell, side = FE.cell(path, "corepair")
    h, w = img.shape[:2]

    # Repaired interior field (luminance + chroma + texture barrier)
    res_if = interior_field_for(None, luminance=img)
    interior = np.asarray(res_if["interior"], dtype=np.float32) if (isinstance(res_if, dict) and "interior" in res_if) else None

    # (a) DENSE_FIELD (now with CHROMATIC_ORIENTED_BANK=True AND interior-field gating!)
    df_axes = R.POPULATION_AXES["DENSE_FIELD"]
    df_slots = R.POPULATION_SLOTS["DENSE_FIELD"]
    df = LD.dense_field(img)
    df_pops, df_w = [], []
    for dn in df.nodes:
        pop = tuple(
            POP.soft_bump_from_value(float(dn.values[k]), float(df_slots[k].lo),
                                     float(df_slots[k].hi), df_axes[k])
            for k in range(len(df_axes))
        )
        df_pops.append(pop)
        if interior is not None:
            yi = max(0, min(h - 1, int(round(dn.y))))
            xi = max(0, min(w - 1, int(round(dn.x))))
            df_w.append(float(max(0.0, interior[yi, xi])))
        else:
            df_w.append(1.0)
    b_df = _weighted_soft_bag(df_pops, df_w, df_axes)

    # (b) CONTEXT (PLACE_POOL, max-pooled + interior-gated)
    planes = PL._to_grey(img)
    mapping = dict(getattr(side, "place_of_node", {}) or {})
    spacing = getattr(side, "spacing_by_node", {}) or {}
    fallback = float(getattr(side, "spacing_median", 4.0) or 4.0)
    if not np.isfinite(fallback) or fallback <= 0.0:
        fallback = 4.0
    pp_pops = []
    for node in sorted(mapping):
        xy = mapping[node]
        sc = float(spacing.get(int(node), fallback) or fallback)
        if not np.isfinite(sc) or sc <= 0.0:
            sc = fallback
        sig = PL.pooled_signature(planes, {"x": float(xy[0]), "y": float(xy[1]), "scale": sc},
                                  interior=interior, combine="max")
        if sig and sig.get("population"):
            pp_pops.append(sig["population"])
    b_ctx = _soft_bag(pp_pops, R.POPULATION_AXES["PLACE_POOL"])

    # (c), (d), (e) SURFACE_PATCH, CURVE_COMPLEX, JUNCTION from cell.sigs (repaired!)
    by_cls: Dict[str, List[Any]] = {"SURFACE_PATCH": [], "CURVE_COMPLEX": [], "JUNCTION": []}
    for _nid, (_tag, ts) in cell.sigs.items():
        c = getattr(ts, "class_", None)
        if c in by_cls and getattr(ts, "population", None):
            by_cls[c].append(ts.population)
    b_surf = _soft_bag(by_cls["SURFACE_PATCH"], R.POPULATION_AXES["SURFACE_PATCH"])
    cc_idx = PP._axis_indices_by_name("CURVE_COMPLEX", PP._CC_AXIS_NAMES)
    b_cc_full = _soft_bag(by_cls["CURVE_COMPLEX"], R.POPULATION_AXES["CURVE_COMPLEX"])
    b_cc = [b_cc_full[i] for i in cc_idx]
    rel_idx = PP._axis_indices_by_name("JUNCTION", PP._REL_AXIS_NAMES)
    b_rel_full = _soft_bag(by_cls["JUNCTION"], R.POPULATION_AXES["JUNCTION"])
    b_rel = [b_rel_full[i] for i in rel_idx]

    return b_df + b_ctx + b_surf + b_cc + b_rel


def main() -> int:
    t0 = time.time()
    FE.apply_recipe()
    objs = [(c, inst) for c in range(1, 9) for inst in range(1, 6)]  # 40 objects
    keys = [(c, inst, v) for (c, inst) in objs for v in ("000-000", "090-022")]

    bags: Dict[str, List[List[float]]] = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as fh:
            bags = json.load(fh)

    todo = [k for k in keys if f"{k[0]}/{k[1]}/{k[2]}" not in bags]
    print(f"M54 CLOSE-5 (post-repair baseline) — 40 objects x 2 views = 80 views | cached={len(bags)} todo={len(todo)} | "
          f"projected ~{len(todo)*18/60:.1f} min", flush=True)

    for idx, (c, inst, v) in enumerate(todo, 1):
        k = f"{c}/{inst}/{v}"
        bags[k] = _extract_33_bag_repaired(_img_path(c, inst, v))
        if idx % 5 == 0 or idx == len(todo):
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            with open(CACHE_PATH, "w") as fh:
                json.dump(bags, fh)
            print(f"  extracted {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    pre_rows = {}
    if os.path.exists(PRE_PATH):
        with open(PRE_PATH) as fh:
            for r in json.load(fh)["rows"]:
                pre_rows[r["idx"]] = r

    held_q = [(c, inst) for c in range(1, 9) for inst in (4, 5)]
    rng = np.random.default_rng(20261118)
    ps_axes = R.POPULATION_AXES["PLACE_SIG"]
    rows = []
    for idx, comp, src_cls, src_ax in PLACE_SIG_SPEC:
        res = _eval_axis(held_q, objs, bags, idx, ps_axes[idx], rng)
        licensed = bool(res["sc_auc"] > 0.55 and res["sc_ci_lo"] > 0.50)
        pre_sc = pre_rows.get(idx, {}).get("sc_auc", float("nan"))
        pre_lic = pre_rows.get(idx, {}).get("licensed", False)
        rows.append({
            "idx": idx, "comp": comp, "source_class": src_cls, "source_axis": src_ax,
            "place_sig_axis": ps_axes[idx].name,
            "pre_sc_auc": pre_sc, "pre_licensed": pre_lic,
            **res, "licensed": licensed,
        })

    print("\n" + "=" * 112)
    print("M54 CLOSE-5 — BEFORE (pre-repair, 2/33) vs AFTER (M54 repaired baseline) — 40-obj k=1, 090-022 vs 000-000")
    print("=" * 112)
    print(f"{'idx':>3s} | {'c':1s} | {'source_class':13s} | {'source_axis':12s} | {'pre_sc':>6s} | {'new_sc':>6s} | {'delta':>7s} | {'new_95%CI':>11s} | {'shuf':>6s} | {'pre':>3s} | {'new':>3s}")
    print("-" * 112)
    for r in rows:
        ci = f"[{r['sc_ci_lo']:.2f},{r['sc_ci_hi']:.2f}]"
        d = r["sc_auc"] - r["pre_sc_auc"] if np.isfinite(r["pre_sc_auc"]) else 0.0
        print(f"{r['idx']:3d} | {r['comp']} | {r['source_class']:13s} | {r['source_axis']:12s} | "
              f"{r['pre_sc_auc']:6.4f} | {r['sc_auc']:6.4f} | {d:+7.4f} | {ci:>11s} | {r['sc_shuf']:6.4f} | "
              f"{'YES' if r['pre_licensed'] else 'no':>3s} | {'YES' if r['licensed'] else 'no':>3s}")

    n_lic = sum(1 for r in rows if r["licensed"])
    new_mask = tuple(r["licensed"] for r in rows)
    print(f"\nLicensed count: BEFORE 2/33 -> AFTER {n_lic}/33")
    print(f"New PLACE_SIG_MATCHED_MASK = {new_mask}")

    out_path = os.path.join(ROOT, "Topology", "m54_close5_results.json")
    with open(out_path, "w") as fh:
        json.dump({"rows": rows, "n_licensed": n_lic, "new_mask": list(new_mask),
                   "baseline": "M54_repaired_defaults", "seconds": round(time.time() - t0, 1)}, fh, indent=2)
    print(f"Wrote {out_path} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
