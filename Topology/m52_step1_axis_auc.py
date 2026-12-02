"""M52 STEP 1 — Per-axis discrimination (DENSE_FIELD, PLACE_POOL, SURFACE_PATCH, CURVE_COMPLEX, JUNCTION).

Cap: 16 objects (2 per class x 8 classes) x 2 views (query 022-000 vs gallery 035-045) = 32 images,
well below the 40-object k=1 bag pass cap.
FIT split: instance 1 of each class (8 objects).
HELD-OUT split: instance 2 of each class (8 objects).
Decision rule (fixed before running): held-out AUC <= 0.55 EXCLUDES the axis from the MATCHED
signature; it stays in the record for diagnostics.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from core import registries as R
from core.population import population_similarity_measured
from matching import placement_frontend as FE
from perception import local_difference as LD
from perception import pooling as PL

DATA = os.path.join(ROOT, "data", "ETH-80-master")
CLASS_NAMES = {
    1: "apple", 2: "car", 3: "cow", 4: "cup",
    5: "dog", 6: "horse", 7: "pear", 8: "tomato",
}
CLASSES = ["DENSE_FIELD", "PLACE_POOL", "SURFACE_PATCH", "CURVE_COMPLEX", "JUNCTION"]


def _img_path(cls_id: int, inst: int, view: str) -> str:
    cname = CLASS_NAMES[cls_id]
    return os.path.join(DATA, str(cls_id), str(inst), f"{cname}{inst}-{view}.png")


def _soft_bag(pops: Sequence[Tuple[Tuple[float, ...], ...]], axes) -> Tuple[Tuple[float, ...], ...]:
    """Soft population sum (never argmax-and-count). Empty -> flat (abstaining) population."""
    if not pops:
        return tuple(tuple(1.0 / a.n_bins for _ in range(a.n_bins)) for a in axes)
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
        out.append(tuple(float(x) for x in acc))
    return tuple(out)


def _extract_view_bags(path: str) -> Dict[str, Tuple[Tuple[float, ...], ...]]:
    img, cell, side = FE.cell(path, "corepair")
    bags: Dict[str, Tuple[Tuple[float, ...], ...]] = {}

    # 1. SURFACE_PATCH, CURVE_COMPLEX, JUNCTION from cell.sigs
    by_cls: Dict[str, List[Tuple[Tuple[float, ...], ...]]] = {
        "SURFACE_PATCH": [], "CURVE_COMPLEX": [], "JUNCTION": [],
    }
    for _nid, (_tag, ts) in cell.sigs.items():
        c = getattr(ts, "class_", None)
        if c in by_cls and getattr(ts, "population", None):
            by_cls[c].append(ts.population)
    for c in ("SURFACE_PATCH", "CURVE_COMPLEX", "JUNCTION"):
        bags[c] = _soft_bag(by_cls[c], R.POPULATION_AXES[c])

    # 2. DENSE_FIELD from local_difference
    df = LD.dense_field(img)
    df_pops = [n.population for n in df.nodes if getattr(n, "population", None)]
    bags["DENSE_FIELD"] = _soft_bag(df_pops, R.POPULATION_AXES["DENSE_FIELD"])

    # 3. PLACE_POOL from pooling.pooled_signature on side's places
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
    bags["PLACE_POOL"] = _soft_bag(pp_pops, R.POPULATION_AXES["PLACE_POOL"])
    return bags


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U with ties = 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _eval_axis(q_vecs: List[Tuple[float, ...]], g_vecs: List[Tuple[float, ...]],
               ax, rng: np.random.Generator, n_perm: int = 200) -> Dict[str, float]:
    n = len(q_vecs)
    scores = np.zeros(n * n, dtype=np.float64)
    labels = np.zeros(n * n, dtype=np.int32)
    idx = 0
    for i in range(n):
        for j in range(n):
            sim = population_similarity_measured((q_vecs[i],), (g_vecs[j],), (ax,))
            if isinstance(sim, tuple):
                sim = sim[0]
            scores[idx] = float(sim) if (sim is not None and np.isfinite(sim)) else 0.0
            labels[idx] = 1 if i == j else 0
            idx += 1
    auc = _auc(scores, labels)
    shuf = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        shuf[p] = _auc(scores, rng.permutation(labels))
    return {
        "auc": round(auc, 4),
        "chance": 0.5,
        "shuffle_mean": round(float(shuf.mean()), 4),
        "shuffle_p95": round(float(np.percentile(shuf, 95)), 4),
    }


def main() -> int:
    print("M52 STEP 1 — Per-axis discrimination")
    print("Cap: 16 objects (8 FIT + 8 HELD-OUT) x 2 views = 32 images (under 40-object k=1 cap)")
    t0 = time.time()
    FE.apply_recipe()
    fit_objs = [(c, 1) for c in range(1, 9)]
    held_objs = [(c, 2) for c in range(1, 9)]

    def load_split(objs):
        qs, gs = [], []
        for c, inst in objs:
            qs.append(_extract_view_bags(_img_path(c, inst, "022-000")))
            gs.append(_extract_view_bags(_img_path(c, inst, "035-045")))
        return qs, gs

    q_fit, g_fit = load_split(fit_objs)
    q_held, g_held = load_split(held_objs)
    print(f"Extracted 32 views in {time.time() - t0:.1f}s")

    rng = np.random.default_rng(20261118)
    results = []
    for cls in CLASSES:
        axes = R.POPULATION_AXES[cls]
        for k, ax in enumerate(axes):
            r_fit = _eval_axis([b[cls][k] for b in q_fit], [b[cls][k] for b in g_fit], ax, rng)
            r_held = _eval_axis([b[cls][k] for b in q_held], [b[cls][k] for b in g_held], ax, rng)
            keep = r_held["auc"] > 0.55
            results.append({
                "class": cls,
                "axis_idx": k,
                "axis": ax.name,
                "n_bins": ax.n_bins,
                "fit_auc": r_fit["auc"],
                "held_auc": r_held["auc"],
                "chance": 0.5,
                "held_shuffle_mean": r_held["shuffle_mean"],
                "held_shuffle_p95": r_held["shuffle_p95"],
                "keep": keep,
            })

    results.sort(key=lambda r: (-r["held_auc"], r["class"], r["axis_idx"]))
    out_path = os.path.join(ROOT, "Topology", "m52_step1_axis_auc.json")
    with open(out_path, "w") as fh:
        json.dump({"results": results, "seconds": round(time.time() - t0, 1)}, fh, indent=2)

    kept = [r for r in results if r["keep"]]
    excl = [r for r in results if not r["keep"]]
    print(f"\nTotal axes: {len(results)} | KEPT (held_auc > 0.55): {len(kept)} | EXCLUDED (<= 0.55): {len(excl)}")
    print("\nTop 15 axes by held-out AUC:")
    for r in results[:15]:
        print(f"  {r['class']:14s}.{r['axis']:16s} held={r['held_auc']:.4f} (fit={r['fit_auc']:.4f}, shuf={r['held_shuffle_mean']:.4f}, p95={r['held_shuffle_p95']:.4f}) {'KEEP' if r['keep'] else 'EXCL'}")
    print("\nPer-class summary (kept / total):")
    for cls in CLASSES:
        sub = [r for r in results if r["class"] == cls]
        k_sub = [r for r in sub if r["keep"]]
        print(f"  {cls:14s}: {len(k_sub):2d}/{len(sub):2d} kept | best={max(r['held_auc'] for r in sub):.4f} | kept axes={[r['axis'] for r in k_sub[:8]]}")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
