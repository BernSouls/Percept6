"""M52 C2 & C4 — 40-object k=1 same-class vs any-object per-axis licensing (including DENSE_FIELD).

Protocol (C2):
  - 40 objects (instances 1..5 of all 8 ETH-80 classes), k=1 stored view 000-000 vs query 090-022.
  - Resumable per-view bag cache in .cache/m52_c2_bags.json.
  - FIT queries: instances 1..3 (24 queries) vs 40-object gallery.
  - HELD-OUT queries: instances 4..5 (16 queries) vs 40-object gallery (4 same-class distractors,
    39 total distractors per query).
  - Tests ALL 33 axes of PLACE_SIG (including DENSE_FIELD 7 axes encoded via soft_bump_from_value).
  - Decision rule (fixed): an axis is LICENSED for PLACE_SIG_MATCHED_MASK iff
    held-out SAME-CLASS AUC > 0.55 AND its 95% query-bootstrap CI lower bound > 0.50.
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
from core.population import population_similarity_measured
from matching import placement_frontend as FE, placement_pool as PP
from perception import local_difference as LD, pooling as PL

DATA = os.path.join(ROOT, "data", "ETH-80-master")
CACHE_PATH = os.path.join(ROOT, ".cache", "m52_c2_bags.json")
CLASS_NAMES = {1: "apple", 2: "car", 3: "cow", 4: "cup", 5: "dog", 6: "horse", 7: "pear", 8: "tomato"}

# Projection rule for PLACE_SIG (33 axes):
#   0..6   (a) DENSE_FIELD   : all 7 axes of DENSE_FIELD
#   7..14  (b) CONTEXT       : all 8 axes of PLACE_POOL
#   15..21 (c) SURFACE       : all 7 axes of SURFACE_PATCH
#   22..28 (d) CURVE_COMPLEX : 7-axis summary of 44-axis CURVE_COMPLEX:
#                              4 global structural axes (n_contours, n_junctions, extent, closure)
#                              + top 3 Step-1 discriminative shape/curvature axes (shape0, arc_curv9, arc_curv17)
#   29..32 (e) RELATIONS     : 4 core topology/geometry axes of 19-axis JUNCTION
#                              (degree, ref_theta, topo, spread)
PLACE_SIG_SPEC: List[Tuple[int, str, str, str]] = [
    # (idx, comp, source_class, source_axis_name)
    (0, "a", "DENSE_FIELD", "theta"),
    (1, "a", "DENSE_FIELD", "coh"),
    (2, "a", "DENSE_FIELD", "energy"),
    (3, "a", "DENSE_FIELD", "lum"),
    (4, "a", "DENSE_FIELD", "rg"),
    (5, "a", "DENSE_FIELD", "by"),
    (6, "a", "DENSE_FIELD", "sigma"),
    (7, "b", "PLACE_POOL", "lum_con"),
    (8, "b", "PLACE_POOL", "rg_con"),
    (9, "b", "PLACE_POOL", "by_con"),
    (10, "b", "PLACE_POOL", "lum_abs"),
    (11, "b", "PLACE_POOL", "theta"),
    (12, "b", "PLACE_POOL", "coh"),
    (13, "b", "PLACE_POOL", "energy"),
    (14, "b", "PLACE_POOL", "scale"),
    (15, "c", "SURFACE_PATCH", "shape"),
    (16, "c", "SURFACE_PATCH", "lum"),
    (17, "c", "SURFACE_PATCH", "hue"),
    (18, "c", "SURFACE_PATCH", "sat"),
    (19, "c", "SURFACE_PATCH", "tex"),
    (20, "c", "SURFACE_PATCH", "grad_mag"),
    (21, "c", "SURFACE_PATCH", "grad_side"),
    (22, "d", "CURVE_COMPLEX", "n_contours"),
    (23, "d", "CURVE_COMPLEX", "n_junctions"),
    (24, "d", "CURVE_COMPLEX", "extent"),
    (25, "d", "CURVE_COMPLEX", "closure"),
    (26, "d", "CURVE_COMPLEX", "shape0"),
    (27, "d", "CURVE_COMPLEX", "arc_curv9"),
    (28, "d", "CURVE_COMPLEX", "arc_curv17"),
    (29, "e", "JUNCTION", "degree"),
    (30, "e", "JUNCTION", "ref_theta"),
    (31, "e", "JUNCTION", "topo"),
    (32, "e", "JUNCTION", "spread"),
]


def _img_path(cls_id: int, inst: int, view: str) -> str:
    d = os.path.join(DATA, str(cls_id), str(inst))
    suffix = f"-{view}.png"
    for fn in sorted(os.listdir(d)):
        if fn.endswith(suffix) and not fn.endswith("-map.png"):
            return os.path.join(d, fn)
    raise FileNotFoundError(f"No *{suffix} in {d}")


def _soft_bag(pops: Sequence[Tuple[Tuple[float, ...], ...]], axes) -> List[List[float]]:
    if not pops:
        return [[1.0 / a.n_bins] * a.n_bins for a in axes]
    out = []
    for k, ax in enumerate(axes):
        acc = np.zeros(ax.n_bins, dtype=np.float64)
        for p in pops:
            if k < len(p) and len(p[k]) == ax.n_bins:
                acc += np.asarray(p[k], dtype=np.float64)
        s = float(acc.sum())
        if s > 0.0:
            acc /= s
        else:
            acc[:] = 1.0 / ax.n_bins
        out.append([float(x) for x in acc])
    return out


def _extract_33_bag(path: str) -> List[List[float]]:
    img, cell, side = FE.cell(path, "corepair")

    # (a) DENSE_FIELD via soft_bump_from_value on DenseNode.values
    df_axes = R.POPULATION_AXES["DENSE_FIELD"]
    df_slots = R.POPULATION_SLOTS["DENSE_FIELD"]
    df = LD.dense_field(img)
    df_pops = [
        tuple(POP.soft_bump_from_value(float(dn.values[k]), float(df_slots[k].lo),
                                       float(df_slots[k].hi), df_axes[k])
              for k in range(len(df_axes)))
        for dn in df.nodes
    ]
    b_df = _soft_bag(df_pops, df_axes)

    # (b) CONTEXT (PLACE_POOL, max-pooled)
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
                                  combine="max")
        if sig and sig.get("population"):
            pp_pops.append(sig["population"])
    b_ctx = _soft_bag(pp_pops, R.POPULATION_AXES["PLACE_POOL"])

    # (c), (d), (e) SURFACE_PATCH, CURVE_COMPLEX, JUNCTION from cell.sigs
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


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _eval_axis(q_objs: List[Tuple[int, int]], g_objs: List[Tuple[int, int]],
               bags: Dict[str, List[List[float]]], ax_idx: int, ax,
               rng: np.random.Generator) -> Dict[str, Any]:
    # Precompute similarity matrix (nq x ng)
    nq, ng = len(q_objs), len(g_objs)
    sim_mat = np.zeros((nq, ng), dtype=np.float64)
    for i, (qc, qi) in enumerate(q_objs):
        qv = tuple(bags[f"{qc}/{qi}/090-022"][ax_idx])
        for j, (gc, gi) in enumerate(g_objs):
            gv = tuple(bags[f"{gc}/{gi}/000-000"][ax_idx])
            s = population_similarity_measured((qv,), (gv,), (ax,))
            if isinstance(s, tuple):
                s = s[0]
            sim_mat[i, j] = float(s) if (s is not None and np.isfinite(s)) else 0.0

    # Any-object AUC & same-class AUC (and per-query AUCs for bootstrap CI)
    any_s, any_l = [], []
    sc_s, sc_l = [], []
    per_q_sc = []
    per_cls_sc: Dict[str, List[float]] = {}
    for i, (qc, qi) in enumerate(q_objs):
        row_sc_s, row_sc_l = [], []
        for j, (gc, gi) in enumerate(g_objs):
            is_same_obj = 1 if (qc == gc and qi == gi) else 0
            any_s.append(sim_mat[i, j])
            any_l.append(is_same_obj)
            if qc == gc:
                sc_s.append(sim_mat[i, j])
                sc_l.append(is_same_obj)
                row_sc_s.append(sim_mat[i, j])
                row_sc_l.append(is_same_obj)
        q_auc = _auc(np.asarray(row_sc_s), np.asarray(row_sc_l))
        per_q_sc.append(q_auc)
        per_cls_sc.setdefault(CLASS_NAMES[qc], []).append(q_auc)

    any_s_arr, any_l_arr = np.asarray(any_s), np.asarray(any_l)
    sc_s_arr, sc_l_arr = np.asarray(sc_s), np.asarray(sc_l)
    any_auc = _auc(any_s_arr, any_l_arr)
    sc_auc = _auc(sc_s_arr, sc_l_arr)

    # 200-permutation shuffle controls
    any_shuf = float(np.mean([_auc(any_s_arr, rng.permutation(any_l_arr)) for _ in range(200)]))
    sc_shuf = float(np.mean([_auc(sc_s_arr, rng.permutation(sc_l_arr)) for _ in range(200)]))

    # Query-clustered bootstrap 95% CI for same-class AUC (2000 resamples)
    pq = np.asarray(per_q_sc, dtype=np.float64)
    boots = np.mean(rng.choice(pq, size=(2000, len(pq)), replace=True), axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    return {
        "any_auc": round(any_auc, 4),
        "any_shuf": round(any_shuf, 4),
        "sc_auc": round(sc_auc, 4),
        "sc_shuf": round(sc_shuf, 4),
        "sc_ci_lo": round(ci_lo, 4),
        "sc_ci_hi": round(ci_hi, 4),
        "chance": 0.5,
        "per_class_sc": {k: round(float(np.mean(v)), 4) for k, v in sorted(per_cls_sc.items())},
    }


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
    print(f"M52 C2/C4 — 40 objects x 2 views = 80 views | cached={len(bags)} todo={len(todo)} | "
          f"projected ~{len(todo)*12/60:.1f} min", flush=True)

    for idx, (c, inst, v) in enumerate(todo, 1):
        k = f"{c}/{inst}/{v}"
        bags[k] = _extract_33_bag(_img_path(c, inst, v))
        if idx % 5 == 0 or idx == len(todo):
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            with open(CACHE_PATH, "w") as fh:
                json.dump(bags, fh)
            print(f"  extracted {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate all 33 PLACE_SIG axes on HELD-OUT queries (inst 4, 5 -> 16 queries vs 40 gallery)
    held_q = [(c, inst) for c in range(1, 9) for inst in (4, 5)]
    rng = np.random.default_rng(20261118)
    ps_axes = R.POPULATION_AXES["PLACE_SIG"]
    rows = []
    for idx, comp, src_cls, src_ax in PLACE_SIG_SPEC:
        res = _eval_axis(held_q, objs, bags, idx, ps_axes[idx], rng)
        licensed = bool(res["sc_auc"] > 0.55 and res["sc_ci_lo"] > 0.50)
        rows.append({
            "idx": idx, "comp": comp, "source_class": src_cls, "source_axis": src_ax,
            "place_sig_axis": ps_axes[idx].name,
            **res,
            "licensed": licensed,
            "was_in_mask": bool(PP.PLACE_SIG_MATCHED_MASK[idx]),
        })

    print("\n" + "=" * 105)
    print("M52 C4 & C2 — 33-AXIS RECONCILED TABLE (40-object k=1, query 090-022 vs 000-000, HELD-OUT)")
    print("=" * 105)
    print(f"{'idx':>3s} | {'c':1s} | {'source_class':13s} | {'source_axis':12s} | {'any_AUC':>7s} | {'sc_AUC':>7s} | {'sc_95%CI':>13s} | {'sc_shuf':>7s} | {'lic':>3s} | {'old':>3s}")
    print("-" * 105)
    for r in rows:
        ci = f"[{r['sc_ci_lo']:.2f},{r['sc_ci_hi']:.2f}]"
        print(f"{r['idx']:3d} | {r['comp']} | {r['source_class']:13s} | {r['source_axis']:12s} | "
              f"{r['any_auc']:7.4f} | {r['sc_auc']:7.4f} | {ci:>13s} | {r['sc_shuf']:7.4f} | "
              f"{'YES' if r['licensed'] else 'no':>3s} | {'YES' if r['was_in_mask'] else 'no':>3s}")

    n_lic = sum(1 for r in rows if r["licensed"])
    new_mask = tuple(r["licensed"] for r in rows)
    print(f"\nReconciliation: 33 stored axes | {n_lic} licensed (sc_AUC > 0.55 & CI_lo > 0.50) | new_mask={new_mask}")
    out_path = os.path.join(ROOT, "Topology", "m52_c2_c4_results.json")
    with open(out_path, "w") as fh:
        json.dump({"rows": rows, "new_mask": list(new_mask), "seconds": round(time.time() - t0, 1)}, fh, indent=2)
    print(f"Wrote {out_path} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
