# CONTEXT BUNDLE — 13_diagnostics_eval

HEAD: c149511c8863c607efe988f14752681112862099  (commit date 2026-12-30)

## Owned files (primary ownership)

- `mechanisms/diagnostics_eval/__init__.py` (0 lines)
- `mechanisms/diagnostics_eval/diagnostics.py` (168 lines)
- `mechanisms/diagnostics_eval/evaluation.py` (664 lines)
- `scripts/analyze_2_5b_phaseE.py` (374 lines)
- `scripts/build_atoms_fit.py` (740 lines)
- `scripts/build_wiring_bundles.py` (537 lines)
- `scripts/co3d_eval_adapter.py` (537 lines)
- `scripts/diag_atoms_curves.py` (202 lines)
- `scripts/eval_figure_iou.py` (584 lines)
- `scripts/inspect_channels.py` (1403 lines)
- `scripts/inspect_memory.py` (1797 lines)
- `scripts/make_iou_masks.py` (57 lines)
- `scripts/make_traces_z8b.py` (123 lines)
- `scripts/make_traces_z95.py` (230 lines)
- `scripts/make_xray_2_5b.py` (298 lines)
- `scripts/make_xray_z8b.py` (537 lines)
- `scripts/make_z95_scoreboard.py` (127 lines)
- `scripts/mine_atom_tracks.py` (400 lines)
- `scripts/pc_eval_build_f.py` (829 lines)
- `scripts/pc_eval_build_h.py` (1310 lines)
- `scripts/pc_eval_build_i.py` (876 lines)
- `scripts/pc_eval_build_k.py` (1003 lines)
- `scripts/pc_eval_build_m.py` (1036 lines)
- `scripts/pc_eval_video.py` (1000 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:mechanisms/diagnostics_eval/__init__.py`
- block 3: `owned:mechanisms/diagnostics_eval/diagnostics.py`
- block 4: `owned:mechanisms/diagnostics_eval/evaluation.py`
- block 5: `owned:scripts/analyze_2_5b_phaseE.py`
- block 6: `owned:scripts/build_atoms_fit.py`
- block 7: `owned:scripts/build_wiring_bundles.py`
- block 8: `owned:scripts/co3d_eval_adapter.py`
- block 9: `owned:scripts/diag_atoms_curves.py`
- block 10: `owned:scripts/eval_figure_iou.py`
- block 11: `owned:scripts/inspect_channels.py`
- block 12: `owned:scripts/inspect_memory.py`
- block 13: `owned:scripts/make_iou_masks.py`
- block 14: `owned:scripts/make_traces_z8b.py`
- block 15: `owned:scripts/make_traces_z95.py`
- block 16: `owned:scripts/make_xray_2_5b.py`
- block 17: `owned:scripts/make_xray_z8b.py`
- block 18: `owned:scripts/make_z95_scoreboard.py`
- block 19: `owned:scripts/mine_atom_tracks.py`
- block 20: `owned:scripts/pc_eval_build_f.py`
- block 21: `owned:scripts/pc_eval_build_h.py`
- block 22: `owned:scripts/pc_eval_build_i.py`
- block 23: `owned:scripts/pc_eval_build_k.py`
- block 24: `owned:scripts/pc_eval_build_m.py`
- block 25: `owned:scripts/pc_eval_video.py`
- block 26: `ext:mechanisms/attention_memory/memory_attention.py:AttentionConfig`
- block 27: `ext:mechanisms/attention_memory/memory_attention.py:MemoryAttention`
- block 28: `ext:mechanisms/channels_placemap/continuity.py:build_channel_geometries`
- block 29: `ext:mechanisms/channels_placemap/placemap.py:build_place_map`
- block 30: `ext:mechanisms/channels_placemap/placemap_readouts.py:_sig_family`
- block 31: `ext:mechanisms/channels_placemap/placemap_readouts.py:smoothed_grey_grad`
- block 32: `ext:mechanisms/channels_placemap/placemap_v2_precompute.py:OBJECT_CORE_FRAC`
- block 33: `ext:mechanisms/channels_placemap/placemap_v2_precompute.py:PLACE_MIN`
- block 34: `ext:mechanisms/channels_placemap/placemap_v2_precompute.py:_rgb_to_lab`
- block 35: `ext:mechanisms/channels_placemap/placemap_v2_precompute.py:_view_precompute`
- block 36: `ext:mechanisms/consensus/consensus.py:CAUSE_COLOUR_ONLY`
- block 37: `ext:mechanisms/consensus/consensus.py:CAUSE_LUMINANCE_ONLY`
- block 38: `ext:mechanisms/consensus/consensus.py:CAUSE_MOTION_ONLY`
- block 39: `ext:mechanisms/consensus/consensus.py:CAUSE_MULTI`
- block 40: `ext:mechanisms/consensus/consensus.py:CAUSE_TEXTURE_ONLY`
- block 41: `ext:mechanisms/consensus/consensus.py:cause_summary`
- block 42: `ext:mechanisms/consensus/consensus.py:compute_boundary_layers`
- block 43: `ext:mechanisms/contracts/contracts.py:CHANNELS`
- block 44: `ext:mechanisms/contracts/contracts.py:Place`
- block 45: `ext:mechanisms/contracts/contracts.py:PlaceMap`
- block 46: `ext:mechanisms/contracts/contracts.py:PlaceReadouts`
- block 47: `ext:mechanisms/contracts/contracts.py:READOUT_DIMS_V1`
- block 48: `ext:mechanisms/enclosure/enclosure.py:_diffuse_enclosure`
- block 49: `ext:mechanisms/enclosure/enclosure.py:_enclosure_map`
- block 50: `ext:mechanisms/figure/figure.py:FigureConfig`
- block 51: `ext:mechanisms/figure/figure.py:SeedFilterConfig`
- block 52: `ext:mechanisms/figure/figure.py:TemporalFigurePersistence`
- block 53: `ext:mechanisms/figure/figure.py:border_appearance_modes`
- block 54: `ext:mechanisms/figure/figure.py:build_figure`
- block 55: `ext:mechanisms/figure/figure.py:filter_seed_points`
- block 56: `ext:mechanisms/figure/figure.py:mask_bbox`
- block 57: `ext:mechanisms/figure/figure.py:place_capture_rate`
- block 58: `ext:mechanisms/figure/figure.py:rasterize_depth_order`
- block 59: `ext:mechanisms/figure/figure.py:seeds_from_points`
- block 60: `ext:mechanisms/fixed_features/filters.py:linear_grey`
- block 61: `ext:mechanisms/geometry_3d/camera_adapter.py:CameraTable`
- block 62: `ext:mechanisms/geometry_3d/camera_adapter.py:build_frame_graph`
- block 63: `ext:mechanisms/geometry_3d/camera_adapter.py:normalize_scale`
- block 64: `ext:mechanisms/motion_ego_rigidity/accumulate.py:Evidence`
- block 65: `ext:mechanisms/motion_ego_rigidity/deform.py:DeformGraph`
- block 66: `ext:mechanisms/motion_ego_rigidity/deform.py:fit_similarity_2d`
- block 67: `ext:mechanisms/motion_ego_rigidity/dorsal.py:Flow`
- block 68: `ext:mechanisms/motion_ego_rigidity/dorsal.py:GlobalMotion`
- block 69: `ext:mechanisms/motion_ego_rigidity/dorsal.py:MotionField`
- block 70: `ext:mechanisms/motion_ego_rigidity/dorsal.py:motion_parallax_order`
- block 71: `ext:mechanisms/motion_ego_rigidity/dorsal.py:tracked`
- block 72: `ext:mechanisms/motion_ego_rigidity/ego.py:EgoRegime`
- block 73: `ext:mechanisms/motion_ego_rigidity/ego.py:classify_ego_regime`
- block 74: `ext:mechanisms/motion_ego_rigidity/fg_split.py:_spread_cells`
- block 75: `ext:mechanisms/motion_ego_rigidity/fg_split.py:split_bg_fg`
- block 76: `ext:mechanisms/orchestrator/runner.py:Stage1Runner`
- block 77: `ext:mechanisms/orchestrator/runner.py:build_tracked_map`
- block 78: `ext:mechanisms/similarity_scoring/calibration.py:fit_evidence`
- block 79: `ext:mechanisms/similarity_scoring/correspondence.py:NoCorrespondence`
- block 80: `ext:mechanisms/similarity_scoring/correspondence.py:match_pair`
- block 81: `ext:mechanisms/similarity_scoring/pipeline.py:StoredObject`
- block 82: `ext:mechanisms/similarity_scoring/query_weighting.py:query_weights`
- block 83: `ext:mechanisms/similarity_scoring/recognition.py:ViewGraph`
- block 84: `ext:mechanisms/similarity_scoring/retrieval.py:STAGE1_CUTOFF`
- block 85: `caller:mechanisms/attention_memory/attention_wiring.py:31`
- block 86: `caller:mechanisms/attention_memory/attention_wiring.py:81`
- block 87: `__PINS__`

### `mechanisms/diagnostics_eval/__init__.py:1-0`

```python

```

### `mechanisms/diagnostics_eval/diagnostics.py:1-168`

```python
"""Measurement-only diagnostics for Percept6 / M70.

Measure Stage-1 recall and spatial residuals after affine alignment.
No changes to retrieval, matching, or evidence.
"""
from __future__ import annotations

from math import cos, sin

import numpy as np

from mechanisms.similarity_scoring.retrieval import STAGE1_CUTOFF


def _cosine_z_order(q, c):
    """Match M70 Stage 1 (retrieval.pre_gate): cohort z-scored cosine.

    Per-dim candidate mean/std, clip z to [-4, 4], cosine similarity, then
    rank by similarity (rounded to 12 decimals) with candidate index as a
    deterministic tie-break.  Replicated here so diagnostics stay readable
    while the M70 feature flag is off.
    """
    mu = c.mean(axis=0)
    sd = c.std(axis=0) + 1e-9
    cz = np.clip((c - mu) / sd, -4.0, 4.0)
    qz = np.clip((q - mu) / sd, -4.0, 4.0)
    cn = np.linalg.norm(cz, axis=1) + 1e-12
    qn = float(np.linalg.norm(qz)) + 1e-12
    sims = (cz @ qz) / (cn * qn)
    return np.lexsort((np.arange(sims.size), -np.round(sims, 12)))


def stage1_recall_report(query_summaries, cand_summaries,
                         query_objects, cand_objects,
                         ks=(1, 3, 5, 10, 16, 32), metric='cosine_z'):
    """Rank summary vectors directly, even for small galleries.

    Default ``cosine_z`` matches real M70 Stage 1 (retrieval.pre_gate):
    cohort z-scored cosine clipped to [-4, 4].  ``metric='euclidean'`` is
    an optional reference mode using raw Euclidean distance.

    Object recall: hit among K distinct objects ranked by best view.
    View recall: fraction of relevant gallery views in the first K rows.
    Also report any-hit at a budget of K views. Macro-average over
    queries with gallery positives. No exact target view IDs are assumed.
    """
    if metric not in ('cosine_z', 'euclidean'):
        raise ValueError("metric must be 'cosine_z' or 'euclidean'")
    ids = tuple(cand_objects)
    queries = tuple(query_objects)
    ks = tuple(ks)
    n = len(ids)
    if n != len(cand_summaries) or len(queries) != len(query_summaries):
        raise ValueError('summary and label counts differ')
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError('expected positive integer budgets')
    report = dict(n_cand=n, n_query=len(queries), metric=metric,
                  stage1_bypassed_by_gate=n <= STAGE1_CUTOFF,
                  note=('coarse_gate skips Stage 1 at n_cand <= '
                        f'{STAGE1_CUTOFF}; measured directly' if n <= STAGE1_CUTOFF
                        else 'direct Stage-1 measurement'))
    def matrix(rows):
        a = np.asarray(rows, dtype=float)
        if not np.isfinite(a).all() or not a.size:
            raise ValueError('expected finite nonempty vectors')
        return a.reshape(len(rows), -1)

    counts = {k: np.zeros(3) for k in ks}
    used = 0
    if n and queries:
        q, c = matrix(query_summaries), matrix(cand_summaries)
        if q.shape[1] != c.shape[1]:
            raise ValueError('summary dimension mismatch')
        for row, label in zip(q, queries):
            positives = ids.count(label)
            if not positives:
                continue
            used += 1
            if metric == 'cosine_z':
                order = _cosine_z_order(row, c)
            else:
                order = np.argsort(np.linalg.norm(c - row, axis=1), kind='stable')
            views = [ids[i] for i in order]
            objects = list(dict.fromkeys(views))
            for k in counts:
                hits = views[:k].count(label)
                counts[k] += (label in objects[:k], hits / positives, hits > 0)
    report.update(observable=bool(used), n_evaluated=used,
                  n_excluded=len(queries)-used,
                  reason='ok' if used else 'no_evaluable_queries')
    for i, key in enumerate(('object_recall', 'view_recall', 'view_hit_rate')):
        report[key] = {k: float(v[i]/used) if used else None for k, v in counts.items()}
    return report


def post_affine_residual_report(pm_a, pm_b, alignment, *, a_matrix=None,
                                translation=None, centered=None, source_center=None):
    """Pixel residuals of the shared alignment fit, plus optional raw A.

    When ``a_matrix`` is given (the correspondence ``best['A']``, shape 2x2),
    the prediction uses the exact affine and keeps any shear that the
    SharedAlignment polar decomposition drops.  Real M70 correspondence
    uses the centroid-centered form ``x_b = A @ (x_a - pm_a.centroid) + t``,
    which is the default here when ``a_matrix`` is supplied (override with
    ``centered=False``).  ``translation`` defaults to alignment.translation.
    ``source_center`` sets the exact centering point (the real match_pair uses
    the median of map A's anchors, not pm_a.centroid).

    With only a SharedAlignment, the transform is reconstructed as
    ``R @ diag(scale_x, scale_y)`` and the report flags
    ``reconstructed_without_shear=True``.  Fixed diagnostic threshold:
    5 percent of destination extent.
    """
    flag = {'reconstructed_without_shear': a_matrix is None}
    pairs = tuple(alignment.pairs)
    if len(pairs) < 3:
        return dict(flag, observable=False, reason='insufficient_pairs', n_pairs=len(pairs))
    a, b = ({p.place_id: p.anchor for p in pm.places} for pm in (pm_a, pm_b))
    if any(i not in a or j not in b for i, j in pairs):
        return dict(flag, observable=False, reason='unknown_place')
    x = np.array([a[i] for i, _ in pairs], float)
    y = np.array([b[j] for _, j in pairs], float)
    shift = np.zeros(2)
    t = np.asarray(alignment.translation if translation is None else translation, float)
    if source_center is not None:
        shift = np.asarray(source_center, float)
        if shift.shape != (2,) or not np.isfinite(shift).all():
            return dict(flag, observable=False, reason='invalid_geometry')
    if a_matrix is None:
        c, s = cos(alignment.rotation), sin(alignment.rotation)
        A = np.array([[c, -s], [s, c]]) @ np.diag((alignment.scale_x, alignment.scale_y))
        if source_center is None and centered is True:
            shift = np.asarray(pm_a.centroid, float)
    else:
        try:
            A = np.asarray(a_matrix, float)
        except (TypeError, ValueError):
            return dict(flag, observable=False, reason='invalid_geometry')
        if A.shape != (2, 2) or not np.isfinite(A).all():
            return dict(flag, observable=False, reason='invalid_geometry')
        if source_center is None and centered is not False:
            shift = np.asarray(pm_a.centroid, float)
    delta = y - ((x - shift) @ A.T + t)
    extent = float(pm_b.extent)
    if not np.isfinite(delta).all() or not np.isfinite(extent) or extent <= 0:
        return dict(flag, observable=False, reason='invalid_geometry')
    norm = np.linalg.norm(delta, axis=1)
    radius = np.linalg.norm(x - pm_a.centroid, axis=1)

    def stats(v, threshold):
        return dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)),
                    max=float(v.max()), threshold=threshold,
                    frac_gt_threshold=float(np.mean(v > threshold)))

    def corr(u, v):
        if min(np.ptp(u), np.ptp(v)) <= 1e-12:
            return dict(value=None, reason='constant_input')
        return dict(value=float(np.corrcoef(u, v)[0, 1]), reason='ok')

    correlations = {name: {axis: corr(v, pos) for axis, pos in
                            zip(('x', 'y', 'radius'), (*x.T, radius))}
                    for name, v in zip(('dx', 'dy', 'norm'), (*delta.T, norm))}
    rows = tuple(dict(pair=p, vector_px=tuple(d), norm_px=float(r),
                      vector_normalized=tuple(d/extent), norm_normalized=float(r/extent))
                 for p, d, r in zip(pairs, delta, norm))
    return dict(flag, observable=True, reason='ok', n_pairs=len(rows), pairs=rows,
                px=stats(norm, .05*extent), normalized=stats(norm/extent, .05),
                correlations=correlations)

```

### `mechanisms/diagnostics_eval/evaluation.py:1-664`

```python
"""Build B3: clean evaluation runner + plain patch-matching BAG baseline.

Default clean measurement plus an opt-in proposal/illuminant comparison.

* ETH-80 is used when a real dataset directory is reachable.
* Otherwise an explicit >=128x128 multi-object, multi-view synthetic benchmark
  is generated from RGB images; generated object masks are kept ONLY for
  evaluation-side checks and are never passed to perception/matching.

Fit and confirm are object-level disjoint: variable-similarity and motif
weights are fitted on FIT objects only, then scored on CONFIRM.
"""
from __future__ import annotations

import argparse
import json
import os
from time import perf_counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from mechanisms.contracts.contracts import CHANNELS
import mechanisms.contracts.contracts as CT
import mechanisms.channels_placemap.continuity as CON
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.fixed_features.frontend as frontend
import mechanisms.similarity_scoring.motifs as MO
import mechanisms.channels_placemap.placemap as PM
import mechanisms.similarity_scoring.retrieval as RT
import mechanisms.similarity_scoring.variable_similarity as VS
from mechanisms.channels_placemap.placemap_v2_precompute import PLACE_MIN

SIZE = 128
FIT_OBJECTS = ("fit_ellipse", "fit_oval", "fit_square", "fit_triangle",
               "fit_cross", "fit_tall")
CONFIRM_OBJECTS = ("confirm_triangle", "confirm_cross")
SPECS: Dict[str, dict] = {
    "fit_ellipse": dict(shape="ellipse", base=(62, 104, 188), spot=(214, 76, 48),
                        nspots=4, amp=15.0, phase=0.2, seed=11),
    "fit_oval": dict(shape="ellipse", base=(188, 112, 56), spot=(50, 190, 210),
                     nspots=3, amp=12.0, phase=1.1, seed=12),
    "fit_square": dict(shape="square", base=(70, 156, 82), spot=(232, 206, 62),
                       nspots=5, amp=18.0, phase=0.7, seed=13),
    "fit_triangle": dict(shape="triangle", base=(128, 76, 172), spot=(235, 236, 240),
                         nspots=3, amp=14.0, phase=1.8, seed=14),
    "fit_cross": dict(shape="cross", base=(44, 148, 156), spot=(204, 70, 176),
                      nspots=4, amp=16.0, phase=0.4, seed=15),
    "fit_tall": dict(shape="square", base=(132, 90, 42), spot=(60, 120, 220),
                     nspots=4, amp=13.0, phase=2.2, seed=16, aspect=1.4),
    "confirm_triangle": dict(shape="triangle", base=(178, 62, 72),
                             spot=(236, 212, 84), nspots=3, amp=15.0,
                             phase=1.4, seed=21),
    "confirm_cross": dict(shape="cross", base=(52, 88, 164),
                          spot=(232, 228, 228), nspots=5, amp=17.0,
                          phase=0.9, seed=22),
}

# Independent renders with different textures, palettes and placements.
for index in range(10):
    shape = ("triangle", "cross", "square", "ellipse")[index % 4]
    oid = f"confirm_{shape}_{index}"
    rng = np.random.default_rng(500 + index)
    SPECS[oid] = dict(shape=shape, seed=500 + index, nspots=3 + index % 4,
                     amp=12.0 + index, phase=index * 0.61,
                     base=tuple(rng.integers(40, 185, size=3)),
                     spot=tuple(rng.integers(55, 235, size=3)))
    CONFIRM_OBJECTS += (oid,)

ETH80_ENV = "ETH80_PATH"
ETH80_CANDIDATES = (
    "ETH-80-master", "../ETH-80-master", "../ETH-80-master.gitlink.bak",
    "data/ETH-80", "datasets/ETH-80", "../datasets/ETH-80",
)


def find_eth80() -> Optional[Path]:
    """Return a real ETH-80 directory if reachable, else None."""
    vals = [os.environ.get(ETH80_ENV)] + list(ETH80_CANDIDATES)
    for v in vals:
        if not v:
            continue
        p = Path(v)
        if p.is_dir() and any(p.rglob("*.png")):
            return p
    return None


# --------------------------------------------------------------- synthetic
def _shape_mask(spec: dict, size: int) -> np.ndarray:
    h = w = int(size)
    yy, xx = np.mgrid[0:h, 0:w]
    cx = cy = (size - 1) / 2.0
    r = 0.39 * size
    shape = spec["shape"]
    ax = r * (1.0 if spec.get("aspect") is None else 1.0)
    ay = r * (1.0 / float(spec.get("aspect", 1.0)))
    if shape == "ellipse":
        return (((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2) <= 1.0
    if shape == "square":
        return (np.abs(xx - cx) <= ax * 0.82) & (np.abs(yy - cy) <= ay * 0.82)
    if shape == "triangle":
        top = cy - ay
        bot = cy + ay
        half = ax * 0.95
        return ((yy >= top) & (yy <= bot)
                & (np.abs(xx - cx) <= (yy - top) / (bot - top) * half))
    if shape == "cross":
        return (((np.abs(xx - cx) <= ax * 0.34) & (np.abs(yy - cy) <= ay))
                | ((np.abs(yy - cy) <= ay * 0.34) & (np.abs(xx - cx) <= ax)))
    raise ValueError(shape)


def render_scene(spec: dict, variant: str = "base", size: int = SIZE,
                 clutter: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Render a 128x128 RGB object image + evaluation-only mask."""
    h = w = int(size)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = _shape_mask(spec, size)
    rng = np.random.default_rng(int(spec["seed"]))
    background = np.full((h, w, 3), 236.0, dtype=np.float64)
    if clutter or variant == "clutter":
        background += rng.normal(0.0, 10.0, (h, w, 3))
        for k in range(12):
            gx, gy = rng.integers(2, w - 2), rng.integers(2, h - 2)
            sx, sy = rng.integers(3, 8), rng.integers(3, 8)
            col = rng.integers(35, 225, 3).astype(np.float64)
            background[max(0, gy - sy):min(h, gy + sy),
                       max(0, gx - sx):min(w, gx + sx)] = col
    tex = spec["amp"] * (np.sin(0.32 * xx + 0.23 * yy + spec["phase"])
                         * np.cos(0.27 * yy - 0.18 * xx + spec["phase"]))
    base = np.asarray(spec["base"], dtype=np.float64)[None, None, :]
    img = background.copy()
    img[mask] = base + tex[mask][:, None] * 0.7
    # deterministic internal spots tied to the object geometry
    srng = np.random.default_rng(int(spec["seed"]) * 97 + 5)
    ys, xs = np.nonzero(mask)
    for k in range(int(spec["nspots"])):
        pick = int(srng.integers(0, len(xs)))
        px, py = float(xs[pick]), float(ys[pick])
        rr = max(2.0, 0.055 * size)
        spot = ((xx - px) ** 2 + (yy - py) ** 2) <= rr * rr
        img[spot & mask] = np.asarray(spec["spot"], dtype=np.float64)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if variant == "rot90":
        img = np.ascontiguousarray(np.rot90(img, 1))
    elif variant == "dim07":
        img = np.clip(img.astype(np.float64) * 0.7, 0, 255).astype(np.uint8)
    elif variant == "warm":
        img = np.clip(img.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                      0, 255).astype(np.uint8)
    return img, mask


def build_synthetic_views(root: Path, *, size: int = SIZE) -> dict:
    """Build fit/confirm view graphs from generated >=128px images."""
    views = {"fit": {}, "confirm": {}}
    masks = {"fit": {}, "confirm": {}}
    root.mkdir(parents=True, exist_ok=True)
    for split, names in (("fit", FIT_OBJECTS), ("confirm", CONFIRM_OBJECTS)):
        for oid in names:
            spec = SPECS[oid]
            masks[split][oid] = {}
            views[split][oid] = {}
            variants = (("base", "base", False), ("rot90", "rot90", False),
                        ("warm", "warm", False), ("clutter", "clutter", True))
            for vname, kind, clutter in variants:
                if split == "fit" and vname == "clutter":
                    continue
                img, mask = render_scene(spec, kind, size, clutter=clutter)
                views[split][oid][vname] = _build_vg(root, oid, vname, img)
                masks[split][oid][vname] = mask
    return {"views": views, "masks": masks, "size": int(size)}


# ------------------------------------------------------------ BAG & helpers
def bag_score(query_pm: PM.PlaceMap, cand_pm: PM.PlaceMap,
              keep_channels: Optional[Sequence[str]] = None) -> float:
    """Plain patch-matching baseline: bag-of-Places chamfer similarity."""
    version = CT.descriptor_version_of_readouts(query_pm.readouts)
    if CT.descriptor_version_of_readouts(cand_pm.readouts) != version:
        raise ValueError("descriptor version mismatch in bag_score")
    fa = RT.place_features(query_pm)
    fb = RT.place_features(cand_pm)
    kq = RT.PRE_GATE_KQ
    q = fa[:int(kq)] if kq is not None and len(fa) > int(kq) else fa
    c = fb
    dims = CT.readout_dims_for(version)
    slices = []
    off = 0
    for ch in CHANNELS:
        dim = int(dims[ch])
        if keep_channels is None or ch in keep_channels:
            slices.append((off, off + dim, dim))
        off += dim
    if not slices:
        return 0.0
    diff2 = (q[:, None, :] - c[None, :, :]) ** 2
    sim_sum = np.zeros(diff2.shape[:2], dtype=np.float64)
    sim_cnt = np.zeros(diff2.shape[:2], dtype=np.float64)
    for s, e, dim in slices:
        part = np.exp(-diff2[:, :, s:e] * float(dim))
        #: [Build G] abstained COLOUR rows are NaN blocks by design
        #: (retrieval.place_features): exclude non-finite channel slices
        #: from this pair's channel mean instead of poisoning the score.
        #: Identical numerics when no slice is non-finite.
        fin = np.isfinite(part)
        cnt = fin.sum(axis=2)
        m = np.where(fin, part, 0.0).sum(axis=2) / np.maximum(cnt, 1)
        ok = cnt > 0
        sim_sum += np.where(ok, m, 0.0)
        sim_cnt += ok
    sim = sim_sum / np.maximum(sim_cnt, 1.0)
    return float(sim.max(axis=1).mean())


def _feature_row(scores: dict) -> np.ndarray:
    fm = scores.get("feature_mse")
    if fm is None:
        raise ValueError("diagnostics missing feature_mse")
    parts = []
    try:
        version = CT.descriptor_version_for_dims(
            {ch: len(fm[ch]) for ch in CHANNELS})
        temps = CT.readout_temperature_for(version)
    except (ValueError, KeyError):
        temps = CT.READOUT_TEMPERATURE
    for ch in CHANNELS:
        m = np.asarray(fm[ch], dtype=np.float64)
        T = float(temps[ch])
        parts.append(np.exp(-m / max(T, 1e-9)))
    return np.concatenate(parts)


def _edge_row(scores: dict) -> np.ndarray:
    et = scores.get("edge_terms")
    if isinstance(et, dict):
        rows = []
        for ch in CHANNELS:
            v = et[ch]
            if isinstance(v, dict):
                rows.append([float(v.get(term, 0.0)) for term in VS.EDGE_TERMS])
            else:
                rows.append([float(x) for x in np.asarray(v).ravel()])
        return np.asarray(rows, dtype=np.float64)
    arr = np.asarray(et, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == len(CHANNELS):
        return arr
    if arr.ndim == 2 and arr.shape[1] == len(CHANNELS):
        return arr.T
    return np.ones((len(CHANNELS), len(VS.EDGE_TERMS)), dtype=np.float64)


def fit_profile(fit_views: dict,
                fit_ids: Sequence[str] = FIT_OBJECTS
                ) -> Tuple[VS.VariableSimilarity, MO.MotifModel, dict]:
    """Fit variable similarity + motif recurrence on FIT objects only."""
    pairs = []
    for oid in fit_ids:
        v = fit_views[oid]
        pairs.append((oid, True, oid, "base",
                      "rot90" if "rot90" in v else "base"))
        if "warm" in v:
            pairs.append((oid, True, oid, "base", "warm"))
    for a in fit_ids:
        for b in fit_ids:
            if a < b:
                pairs.append((a, False, b, "base",
                              "rot90" if "rot90" in fit_views[b]
                              else "base"))
    X, E, y, objs = [], [], [], []
    for oid, lab, other, va, vb in pairs:
        qa = fit_views[oid][va]
        cb = fit_views[other][vb]
        try:
            res = COR.match_pair(qa.places, cb.places, geoms_a=qa.channels,
                                 geoms_b=cb.channels, diagnostics=True,
                                 vsim_mode="fixed", repetition_weighting=False,
                                 query_weighting=False, motif_max_edges=2)
        except COR.NoCorrespondence:
            continue
        sc = res["scores"]
        X.append(_feature_row(sc))
        E.append(_edge_row(sc))
        y.append(bool(lab))
        objs.append(oid)
    profile = VS.fit_m70_similarity(
        np.asarray(X, dtype=np.float64), y, objs,
        edge_matrix=np.asarray(E, dtype=np.float64),
        min_support=3, mode=VS.ACTIVE_VSIM_MODE)
    motif_items = []
    for oid in fit_ids:
        for vname, vg in fit_views[oid].items():
            motif_items.append((oid, vg.places.view_id, vg.places, vg.channels))
    motif_model = MO.MotifModel.fit(motif_items, min_views=2, vsim=profile,
                                    max_edges_per_center=2)
    info = {"fit_pairs": len(X), "fit_abstentions": len(pairs) - len(X),
            "fit_objects": list(fit_ids),
            "motif_weights": len(motif_model.weights),
            "vsim_mode": profile.mode}
    return profile, motif_model, info


# ---------------------------------------------------------- confirm runner
def _score_summary(pos, neg, wins, elapsed):
    p = np.asarray([x for x in pos if x is not None])
    n = np.asarray([x for x in neg if x is not None])
    pm = float(p.mean()) if len(p) else None
    nm = float(n.mean()) if len(n) else None
    # Empirical ROC-AUC on observed scores, with half credit for ties.
    auc = float(((p[:, None] > n) + .5 * (p[:, None] == n)).mean()) if len(p) and len(n) else None
    return dict(n_pos=len(pos), n_neg=len(neg), abstain_pos=len(pos)-len(p),
                abstain_neg=len(neg)-len(n), positive_mean=pm, negative_mean=nm,
                margin=pm-nm if pm is not None and nm is not None else None,
                roc_auc=auc, top1_accuracy=float(np.mean(wins)) if wins else None,
                ms_per_pair=1000 * elapsed / (len(pos)+len(neg)))


def _balanced_distractors(ids):
    groups = {}
    for oid in ids:
        groups.setdefault(oid.split('_')[1], []).append(oid)
    categories = sorted(groups)
    if len(categories) < 2 or min(map(len, groups.values())) < 2:
        raise ValueError("stratified evaluation needs multiple objects per category")
    result = {}
    for k, cat in enumerate(categories):
        group = groups[cat]
        for j, oid in enumerate(group):
            other = groups[categories[(k + 1 + j % (len(categories)-1)) % len(categories)]]
            result[oid] = (group[(j+1) % len(group)], other[j % len(other)])
    return result


def evaluate_confirm(profile: VS.VariableSimilarity,
                     motif_model: MO.MotifModel,
                     confirm_views: dict,
                     confirm_ids: Sequence[str] = CONFIRM_OBJECTS, *,
                     arms: Optional[dict] = None,
                     stratified: bool = False,
                     ) -> dict:
    """Evaluate the untouched CONFIRM objects: M70 vs BAG."""
    conditions = {"M70_full": ("rot90", None, motif_model),
                  "M70_no_motif": ("rot90", None, None),
                  "uniform_backdrop": ("base", None, motif_model),
                  "warm_cast": ("warm", None, motif_model),
                  "cluttered_backdrop": ("clutter", None, motif_model)}
    for ch in CHANNELS:
        conditions[f"leave_out_{ch.lower()}"] = (
            "rot90", tuple(c for c in CHANNELS if c != ch), None)
        conditions[f"single_{ch.lower()}"] = ("rot90", (ch,), None)
    if arms is None:
        arms = {name: (*spec, "trimmed", "multiply") for name, spec in conditions.items()}
    out = {"m70": {}, "bag": {}, "objects": {"confirm": list(confirm_ids)}}
    category = lambda oid: oid.split("_")[1]
    distractors = _balanced_distractors(confirm_ids) if stratified else None
    for name, (variant, channels, motifs, pool, coverage) in arms.items():
        totals = {method: ([], [], []) for method in ("m70", "bag")}
        elapsed = dict.fromkeys(totals, 0.)
        groups = {m: {g: ([], [], [], []) for g in ("within", "cross")} for m in totals}
        for oid in confirm_ids:
            q = confirm_views[oid]["base"]
            same = [o for o in confirm_ids if o != oid and category(o) == category(oid)]
            cross = [o for o in confirm_ids if category(o) != category(oid)]
            negatives = (same[:1] + cross[:1]) or [o for o in confirm_ids if o != oid][:1]
            if distractors is not None:
                negatives = list(distractors[oid])
            scores = {method: [] for method in totals}
            timings = {method: [] for method in totals}
            for other in [oid] + negatives:
                cand = confirm_views[other][variant]
                start = perf_counter()
                try:
                    r = COR.match_pair(q.places, cand.places, geoms_a=q.channels,
                                       geoms_b=cand.channels, vsim=profile,
                                       motif_model=motifs, query_weighting=True,
                                       active_channels=channels, motif_max_edges=2,
                                       proposal_pool=pool, coverage_mode=coverage)
                    scores["m70"].append(float(r["scores"]["combined"]))
                except COR.NoCorrespondence:
                    scores["m70"].append(None)
                timings["m70"].append(perf_counter() - start)
                start = perf_counter()
                scores["bag"].append(bag_score(q.places, cand.places, channels))
                timings["bag"].append(perf_counter() - start)
            for method, (pos, neg, wins) in totals.items():
                p, *ns = scores[method]
                pos.append(p)
                neg.extend(ns)
                # Abstentions have no numeric evidence. For ranking only,
                # an observed score ranks ahead of an abstention.
                wins.append(p is not None and all(n is None or p > n for n in ns))
                elapsed[method] += sum(timings[method])
                if stratified:
                    for j, (group, n) in enumerate(zip(groups[method], ns), 1):
                        pp, nn, ww, times = groups[method][group]
                        pp.append(p)
                        nn.append(n)
                        ww.append(p is not None and (n is None or p > n))
                        times.append(timings[method][0] + timings[method][j])
        for method, (pos, neg, wins) in totals.items():
            summary = _score_summary(pos, neg, wins, elapsed[method])
            if stratified:
                summary["strata"] = {g: _score_summary(p, n, w, sum(times))
                                     for g, (p, n, w, times) in groups[method].items()}
            out[method][name] = summary
    out["positive_pairs"] = next(iter(out["m70"].values()))["n_pos"]
    out["negative_pairs"] = next(iter(out["m70"].values()))["n_neg"]
    return out


def format_table(result: dict) -> str:
    lines = ["condition                    method  n_pos n_neg  abs_pos abs_neg  pos_mean neg_mean   margin  top1"]
    def fmt(value, spec):
        return format(value, spec) if value is not None else "NA"

    for name in result["m70"]:
        for method in ("m70", "bag"):
            m = result[method][name]
            lines.append(f"{name:28s} {method:6s} {m['n_pos']:5d} {m['n_neg']:5d}"
                         f"  {m['abstain_pos']:7d} {m['abstain_neg']:7d}"
                         f"  {fmt(m['positive_mean'], '.4f'):>8s} {fmt(m['negative_mean'], '.4f'):>8s}"
                         f"  {fmt(m['margin'], '+.4f'):>7s}  {m['top1_accuracy']:.3f}")
    return "\n".join(lines)


@lru_cache(maxsize=160)
def _cached_view(root, label, vname, shape, pixels, target, edge_mode,
                 colour_constancy, surface_lum_only=True,
                 descriptor_version="v1"):
    from mechanisms.similarity_scoring.recognition import ViewGraph
    path = root / f"{label}_{vname}.png"
    Image.fromarray(np.frombuffer(pixels, dtype=np.uint8).reshape(shape)).save(path)
    view = frontend.load_view(path)
    pm = PM.build_place_map(str(path), view_id=f"{label}:{vname}",
                            object_id=f"obj/{label}", view_input=view, target=target,
                            colour_constancy=colour_constancy,
                            surface_lum_only=surface_lum_only,
                            descriptor_version=descriptor_version)
    return ViewGraph(pm, CON.build_channel_geometries(
        pm, str(path), edge_graph_mode=edge_mode, view_fields=view.fields))


def _build_vg(root: Path, label: str, vname: str, img: np.ndarray,
              colour_constancy: Optional[str] = None,
              surface_lum_only: bool = True,
              descriptor_version: str = "v1") -> Any:
    return _cached_view(root, label, vname, img.shape, img.tobytes(), PLACE_MIN,
                        "hybrid", colour_constancy, surface_lum_only,
                        descriptor_version)


def build_eth80_views(root: Path, size: int = SIZE, *, fit_only: bool = False,
                      colour_constancy: Optional[str] = None,
                      confirm_variants: Optional[Sequence[str]] = None,
                      expanded: bool = False, surface_lum_only: bool = True,
                      descriptor_version: str = "v1") -> dict:
    """Load a deterministic object-level subset of real ETH-80 images."""
    eth = find_eth80()
    if eth is None:
        raise FileNotFoundError("ETH-80 directory not reachable")
    by_category: Dict[str, List[Path]] = {}
    for png in sorted(eth.rglob("*.png")):
        rel = png.relative_to(eth)
        # Only camera images at category/object/image.png. The mirror also
        # contains segmentation maps nested under category/maps/object/.
        if len(rel.parts) != 3 or rel.parts[1].lower() == "maps":
            continue
        by_category.setdefault(rel.parts[0], []).append(png.parent)
    fit_ids, confirm_ids = [], []
    views = {"fit": {}, "confirm": {}}
    fit_pairs, confirm_pairs = [], []
    for cat, paths in sorted(by_category.items()):
        folders = sorted(set(paths))
        if len(folders) < 4:
            continue
        if expanded and (len(folders) != 10 or folders[0].name != "1"):
            raise ValueError(f"expected 10 camera objects and FIT folder 1 for {cat}")
        pairs = [(f"eth_{cat}_{folder.name}", folder)
                 for folder in (folders if expanded else folders[:4])]
        fit_pairs.extend(pairs[:1])
        confirm_pairs.extend(pairs[1:])
    if expanded and (len(fit_pairs), len(confirm_pairs)) != (8, 72):
        raise ValueError("expanded ETH-80 requires exactly 8 FIT and 72 CONFIRM objects")
    if len(confirm_pairs) < 24:
        raise ValueError("ETH-80 needs at least 24 disjoint confirm object folders")
    fit_ids = [l for l, _ in fit_pairs]
    confirm_ids = [l for l, _ in confirm_pairs]
    root.mkdir(parents=True, exist_ok=True)
    splits = [("fit", fit_pairs)]
    if not fit_only:
        splits.append(("confirm", confirm_pairs))
    for split, pairs in splits:
        for label, folder in pairs:
            files = sorted(folder.glob("*.png"))
            base_path = next((f for f in files if "-000-000" in f.name),
                             files[0])
            rot_path = next((f for f in files if f.stem.endswith("-090-022")), None)
            if expanded and (not base_path.stem.endswith("-000-000") or rot_path is None):
                raise ValueError(f"missing required real viewpoints for {label}")
            with Image.open(base_path) as im:
                base = np.asarray(im.convert("RGB").resize((size, size)))
            if rot_path is not None:
                with Image.open(rot_path) as im:
                    rot = np.asarray(im.convert("RGB").resize((size, size)))
            else:
                rot = np.ascontiguousarray(np.rot90(base, 1))
            warm = np.clip(base.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                           0, 255).astype(np.uint8)
            rng = np.random.default_rng(sum(ord(c) for c in label) % (2 ** 31))
            clutter = base.copy()
            bg = np.median(base.reshape(-1, 3)[::97], axis=0)
            obj_mask = np.abs(base.astype(np.float64) - bg).max(axis=2) > 25
            for k in range(16):
                gx, gy = int(rng.integers(0, size)), int(rng.integers(0, size))
                half = int(rng.integers(2, max(3, size // 20)))
                x0, x1 = max(0, gx - half), min(size, gx + half)
                y0, y1 = max(0, gy - half), min(size, gy + half)
                patch = obj_mask[y0:y1, x0:x1]
                col = rng.integers(20, 235, 3).astype(np.uint8)
                clutter[y0:y1, x0:x1][~patch] = col
            variants = [("base", base), ("rot90", rot), ("warm", warm)]
            if split == "confirm":
                variants.append(("clutter", clutter))
            for vname, img in variants:
                if split == "confirm" and confirm_variants is not None and vname not in confirm_variants:
                    continue
                views[split].setdefault(label, {})[vname] = _build_vg(
                    root, label, vname, img, colour_constancy, surface_lum_only,
                    descriptor_version)
    return {"views": views, "size": int(size), "fit_ids": fit_ids,
            "confirm_ids": confirm_ids}


def run_clean_measurement(size: int = SIZE, seed_note: str = "",
                          dataset: str = "auto") -> dict:
    """One clean fit-on-fit / evaluate-on-confirm measurement."""
    eth = find_eth80()
    use_eth = (dataset == "eth80") or (dataset == "auto" and eth is not None)
    if dataset == "eth80" and eth is None:
        raise FileNotFoundError("ETH-80 directory not reachable")
    with TemporaryDirectory() as td:
        root = Path(td)
        if use_eth:
            bench = build_eth80_views(root, size=size)
            fit_ids = bench["fit_ids"]
            confirm_ids = bench["confirm_ids"]
            ds_name = "ETH-80 (real images, resized to >=128px)"
        else:
            bench = build_synthetic_views(root, size=size)
            fit_ids = list(FIT_OBJECTS)
            confirm_ids = list(CONFIRM_OBJECTS)
            ds_name = "ETH-80 absent; synthetic >=128px benchmark used"
        if set(fit_ids) & set(confirm_ids):
            raise ValueError("FIT and CONFIRM must be object-disjoint")
        profile, motif_model, fit_info = fit_profile(
            bench["views"]["fit"], fit_ids)
        confirm = evaluate_confirm(profile, motif_model,
                                   bench["views"]["confirm"], confirm_ids)
        confirm["objects"]["fit"] = list(fit_ids)
    return {
        "dataset": ds_name,
        "eth80_path": str(eth) if eth is not None else None,
        "resolution": int(size),
        "fit": fit_info,
        "profile": profile.as_dict(),
        "confirm": confirm,
        "note": seed_note,
    }


def run_proposal_comparison(size: int = SIZE) -> dict:
    """Predeclared one-factor comparisons over the same disjoint ETH-80 split."""
    results = {"m70": {}, "bag": {}}
    with TemporaryDirectory() as td:
        for mode in ("none", "grey_world", "retinex"):
            bench = build_eth80_views(Path(td), size, colour_constancy=mode,
                                      confirm_variants=("base", "rot90", "warm") if mode == "none"
                                      else ("base", "warm"),
                                      surface_lum_only=True)
            if set(bench["fit_ids"]) & set(bench["confirm_ids"]):
                raise ValueError("FIT and CONFIRM must be object-disjoint")
            profile, motifs, _ = fit_profile(bench["views"]["fit"], bench["fit_ids"])
            arms = {}
            if mode == "none":
                for v in ("rot90", "warm"):
                    arms[f"{v}_joint"] = (v, None, motifs, "joint", "multiply")
                    arms[f"{v}_trimmed"] = (v, None, motifs, "trimmed", "multiply")
                    arms[f"{v}_separate"] = (v, None, motifs, "trimmed", "separate")
                    arms[f"{v}_no_motif"] = (v, None, None, "trimmed", "multiply")
            else:
                arms[f"warm_{mode}"] = ("warm", None, motifs, "trimmed", "multiply")
            scores = evaluate_confirm(profile, motifs, bench["views"]["confirm"],
                                      bench["confirm_ids"], arms=arms)
            for method in results:
                results[method].update(scores[method])
            print(f"Completed ETH-80 proposal comparison: {mode}", flush=True)
    return results


def run_expanded_baseline(size: int = SIZE) -> None:
    """E0 sequential profiles; print each complete block before the next."""
    with TemporaryDirectory() as td:
        for mode, lum in (("none", False), ("grey_world", False),
                          ("retinex", False), ("none", True)):
            bench = build_eth80_views(Path(td), size, expanded=True,
                                      colour_constancy=mode, surface_lum_only=lum)
            fit, confirm = bench["fit_ids"], bench["confirm_ids"]
            if set(fit) & set(confirm):
                raise ValueError("FIT and CONFIRM must be object-disjoint")
            profile, motifs, info = fit_profile(bench["views"]["fit"], fit)
            print(json.dumps(dict(colour_constancy=mode, surface_lum_only=lum,
                                  fit=info, confirm=confirm)), flush=True)
            settings = [("joint", "separate")]
            if mode == "none" and not lum:
                settings.extend((("joint", "multiply"), ("trimmed", "separate")))
            for pool, coverage in settings:
                for variant in ("rot90", "warm", "clutter", "base"):
                    name = f"{mode}/lum={lum}/{pool}/{coverage}/{variant}"
                    metrics = evaluate_confirm(profile, motifs, bench["views"]["confirm"],
                                               confirm, stratified=True,
                                               arms={name: (variant, None, motifs, pool, coverage)})
                    print(json.dumps({m: metrics[m] for m in ("m70", "bag")}), flush=True)
            del bench
            _cached_view.cache_clear()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--dataset", choices=("auto", "synthetic", "eth80"),
                    default="auto")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--proposal-comparison", action="store_true")
    ap.add_argument("--expanded-baseline", action="store_true")
    args = ap.parse_args(argv)
    if args.expanded_baseline:
        if args.dataset == "synthetic" or args.proposal_comparison:
            ap.error("--expanded-baseline requires ETH-80 and its own run")
        run_expanded_baseline(args.size)
        return 0
    if args.proposal_comparison:
        if args.dataset == "synthetic":
            ap.error("--proposal-comparison requires ETH-80")
        comparison = run_proposal_comparison(args.size)
        print(json.dumps(comparison, indent=2) if args.json else format_table(comparison))
        return 0
    res = run_clean_measurement(size=args.size, dataset=args.dataset)
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print("dataset:", res["dataset"])
        print("resolution:", res["resolution"])
        print("fit:", res["fit"])
        print(format_table(res["confirm"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

### `scripts/analyze_2_5b_phaseE.py:1-374`

```python
#!/usr/bin/env python3
"""[Phase E] 2.5b hardening analysis on the --full artifact:

  * Wilson 95% CIs for TPR@1%FPR (raw distances, production-gated
    lists) per form x split, plus rec-cluster bootstrap CIs
    (pairs sharing a positive/negative record are not independent;
    Wilson alone is anti-conservative -- both reported, bootstrap
    is the headline).
  * Abstention breakdown by cause per form x split:
    block_invalid / achromatic_pair / mask_overlap_lt_min_dims /
    scored (replicating dz2_vector's gates on the selected form).
  * BOUNDARY-collapsed d~0 diagnosis: negative/positive distance
    mass at exactly 0 / <1e-6 / <1e-3, quantiles, and the raw
    (mean_mag_inner, mean_mag_outer) vectors of near-zero pairs.
  * sim_cal vs sim_inv parity + dspace behaviour read from the
    --full report variants (verification, no recomputation).

Reads atoms_mining/atoms_fit_full.{json,report.json} (build via
build_atoms_fit.py --full after mine_atom_tracks.py).  Writes
docs/verification/xray_2_5b/phaseE_analysis.json and prints tables.
tier_agreement is NOT wired (report-only, unchanged).

[Phase 3.3] bootstrap honesty fix.  The legacy "cluster" bootstrap
resampled POSITIVE recs only, with the 1%-quantile threshold fixed
at its full-sample value, and rec ids were bare per-stem indices
(colliding across stems in the fit split).  Worse, in dev/test
every scored rec contributes exactly one pos per form
(n_pos_clusters == n_pos_scored), so it was exactly i.i.d.  Now:
rec keys are stem-prefixed; Option A = legacy method (pos-only
resample, fixed thr) kept for continuity as tpr_boot95_A_legacy;
Option B = real rec-cluster bootstrap (headline
tpr_cluster_boot95): recs resampled JOINTLY over their pos+neg
distances with the threshold recomputed per replicate.  A
stem-level bootstrap is reported infeasible (dev/test have one
stem, fit has two).  The diagnostic also carries the exact
FP-budget threshold rule (production tpr_at_fpr semantics:
FP <= 1% * n_neg) next to the interpolated-quantile rule -- at
n_neg=33 the budget is 0 FP while the quantile rule admits 1
(FPR 0.0303), which reconciles TEST BOUNDARY-collapsed
0.78125 (report) vs 0.8125 (quantile rule).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "build_atoms_fit", ROOT / "scripts" / "build_atoms_fit.py")
BAF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BAF)
import mechanisms.learned_atoms.fit_artifacts as FA
import mechanisms.learned_atoms.v3_basis as V3

# [Phase 3.3] endpoint-cache compat: /tmp/atoms_endpoints_cache
# pickles predate the Phase-2 cutover and name the V3 block class
# via matching.atoms.v3_basis.  Alias that module path to the
# moved class (same class object; one-time bridge, no repo shim).
import types as _types_sa
for _pkg in ("matching", "matching.atoms"):
    if _pkg not in sys.modules:
        _stub = _types_sa.ModuleType(_pkg)
        _stub.__path__ = []
        sys.modules[_pkg] = _stub
if "matching.atoms.v3_basis" not in sys.modules:
    _alias_v3 = _types_sa.ModuleType("matching.atoms.v3_basis")
    _alias_v3.__dict__.update(vars(V3))
    sys.modules["matching.atoms.v3_basis"] = _alias_v3

MINING = ROOT / "atoms_mining"
OUT = ROOT / "docs" / "verification" / "xray_2_5b" / "phaseE_analysis.json"
SPLIT_MAP = {"cat3": "fit", "cat1": "fit", "cat5": "dev", "white": "test"}
VIDEOS = {"cat1": ROOT / "cat1.mov", "cat3": ROOT / "cat3.mov",
          "cat5": ROOT / "cat5.mov",
          "white": ROOT / "zds_32c2f85789855cc883a8483279c75f99.mp4"}
CACHE = "/tmp/atoms_endpoints_cache"
SEED = 20261223


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, cen - half)), float(min(1.0, cen + half)))


def classify_abstain(artifact, form, fa, fb):
    """Replicate dz2_vector gates for the selected form's blocks."""
    blk_a = fa.get(form) if hasattr(fa, "get") else None
    blk_b = fb.get(form) if hasattr(fb, "get") else None
    if blk_a is None or blk_b is None:
        return "block_missing"
    if not (blk_a.valid and blk_b.valid):
        return "block_invalid"
    if (blk_a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
            and blk_b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
        return "achromatic_pair"
    both = sum(1 for x, y in zip(blk_a.valid_mask, blk_b.valid_mask)
               if x and y)
    if both < int(V3.MIN_DIMS[form]):
        return "mask_overlap_lt_min_dims"
    return "scored"


def _group_flat(vals, recs):
    """(unique keys, values grouped by key, key index per entry)."""
    vals = np.asarray(vals, float)
    recs = np.asarray(recs, dtype=object)
    uniq, inv = np.unique(recs, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return uniq, vals[order], inv[order]


def _boot_ci(boots):
    if not boots:
        return None
    return [float(np.quantile(boots, 0.025)),
            float(np.quantile(boots, 0.975))]


def _draw_counts(rng, n):
    return np.bincount(rng.integers(0, n, size=n), minlength=n)


def exact_budget_stats(pos, neg, fpr=0.01):
    """Production tpr_at_fpr semantics in distance space: largest
    threshold with FP <= fpr * n_neg (strict <), returned as
    (thr, tpr, fpr_actual, fp_budget).  At small n_neg the budget
    is 0 FP -- the interpolated-quantile rule silently admits
    1 FP instead (FPR 0.0303 at n_neg=33)."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    max_fp = int(fpr * len(neg))
    thr = float(np.sort(neg)[max_fp])
    return (thr, float((pos < thr).mean()),
            float((neg < thr).mean()), int(max_fp))


def boot_tpr_option_a(pos, pos_rec, thr, rng, n_boot=1000):
    """[Phase 3.3 Option A, legacy] resample POSITIVE rec-clusters
    only; threshold fixed at the full-sample quantile.  Negative
    (threshold) uncertainty is ignored -- anti-conservative."""
    uniq, flat, inv = _group_flat(pos, pos_rec)
    if not len(uniq):
        return None
    boots = []
    for _ in range(n_boot):
        samp = np.repeat(flat, _draw_counts(rng, len(uniq))[inv])
        if len(samp):
            boots.append(float((samp < thr).mean()))
    return _boot_ci(boots)


def boot_tpr_option_b(pos, pos_rec, neg, neg_rec, rng, n_boot=1000):
    """[Phase 3.3 Option B, headline] real rec-cluster bootstrap:
    resample recs JOINTLY over pos+neg (pairs share the rec key),
    recompute the 1%-quantile threshold per replicate."""
    p_uniq, p_flat, p_inv = _group_flat(pos, pos_rec)
    n_uniq, n_flat, n_inv = _group_flat(neg, neg_rec)
    keys = sorted(set(p_uniq.tolist()) | set(n_uniq.tolist()))
    if not keys:
        return None
    kmap = {k: j for j, k in enumerate(keys)}
    p_grp = np.asarray([kmap[k] for k in p_uniq], int)[p_inv]
    n_grp = np.asarray([kmap[k] for k in n_uniq], int)[n_inv]
    boots = []
    for _ in range(n_boot):
        cnt = _draw_counts(rng, len(keys))
        neg_b = np.repeat(n_flat, cnt[n_grp])
        if not len(neg_b):
            continue
        thr_b = float(np.quantile(neg_b, 0.01))
        pos_b = np.repeat(p_flat, cnt[p_grp])
        if len(pos_b):
            boots.append(float((pos_b < thr_b).mean()))
    return _boot_ci(boots)


def main():
    artifact = FA.AtomsFit.load(str(MINING / "atoms_fit_full.json"))
    report = json.loads((MINING / "atoms_fit_full.report.json")
                        .read_text())
    assert report["split_map"] == SPLIT_MAP
    rng = np.random.default_rng(SEED)
    sessions, negs = {}, {}
    for stem in sorted(VIDEOS):
        recs = BAF._load_pairs(str(MINING), stem)
        negs[stem] = BAF._make_negatives(recs, rng)
        sessions[stem] = (recs, BAF._extract_session(
            str(VIDEOS[stem]), recs, cache_dir=CACHE))
    print("sessions extracted", file=sys.stderr)

    # Per (form, split): distance lists WITH rec ids + abstain causes.
    data = {}
    for split in ("dev", "test", "fit"):
        forms = {f: {"pos": [], "neg": [], "pos_rec": [], "neg_rec": [],
                     "abs_pos": {}, "abs_neg": {}}
                 for f in FA.FORMS}
        for stem in sorted(VIDEOS):
            if SPLIT_MAP[stem] != split:
                continue
            recs, sess = sessions[stem]
            for i, r in enumerate(recs):
                if not r.get("use_for_identity"):
                    continue
                for ch in (r.get("channels") or ()):
                    fa, fb = BAF._endpoints_of(sess, r, None, recs)
                    form, d = artifact.form_distance(ch, fa, fb)
                    if d is not None and artifact.curves_raw.get(form) is not None:
                        forms[form]["pos"].append(float(d))
                        forms[form]["pos_rec"].append(f"{stem}:{i}")
                    elif d is not None:
                        forms[form]["abs_pos"]["unfitted_curve_gate"] = \
                            forms[form]["abs_pos"].get("unfitted_curve_gate", 0) + 1
                    else:
                        c = classify_abstain(artifact, form, fa, fb)
                        forms[form]["abs_pos"][c] = \
                            forms[form]["abs_pos"].get(c, 0) + 1
                    j = negs[stem].get(i)
                    if j is not None:
                        fa2, fb2 = BAF._endpoints_of(sess, r, j, recs)
                        form2, d2 = artifact.form_distance(ch, fa2, fb2)
                        if d2 is not None and artifact.curves_raw.get(form2) is not None:
                            forms[form2]["neg"].append(float(d2))
                            forms[form2]["neg_rec"].append(f"{stem}:{i}")
                        elif d2 is not None:
                            forms[form2]["abs_neg"]["unfitted_curve_gate"] = \
                                forms[form2]["abs_neg"].get("unfitted_curve_gate", 0) + 1
                        else:
                            c = classify_abstain(artifact, form2, fa2, fb2)
                            forms[form2]["abs_neg"][c] = \
                                forms[form2]["abs_neg"].get(c, 0) + 1
        data[split] = forms

    out = {"split_map": SPLIT_MAP, "forms": {}}
    boot_rng = np.random.default_rng(7)
    for split, forms in data.items():
        out["forms"][split] = {}
        for form, fd in forms.items():
            pos = np.asarray(fd["pos"], float)
            neg = np.asarray(fd["neg"], float)
            entry = {
                "n_pos_scored": int(len(pos)), "n_neg_scored": int(len(neg)),
                "abstain_pos_causes": fd["abs_pos"],
                "abstain_neg_causes": fd["abs_neg"],
            }
            if len(pos) and len(neg):
                thr = float(np.quantile(neg, 0.01))
                tp = int((pos < thr).sum())
                fp = int((neg < thr).sum())
                entry["thr_at_1pct_fpr"] = thr
                entry["tpr"] = tp / len(pos)
                entry["fpr"] = fp / len(neg)
                entry["tpr_wilson95"] = wilson(tp, len(pos))
                entry["fpr_wilson95"] = wilson(fp, len(neg))
                # [Phase 3.3] exact FP-budget rule (production
                # tpr_at_fpr semantics): largest threshold with
                # FP <= 1% * n_neg, strict < in distance space.
                thr_ex, _tpr_ex, _fpr_ex, max_fp = exact_budget_stats(
                    pos, neg)
                entry["fp_budget"] = int(max_fp)
                entry["thr_exact_budget"] = thr_ex
                entry["tpr_exact_budget"] = _tpr_ex
                entry["fpr_exact_budget"] = _fpr_ex
                # [Phase 3.3] Option A (legacy pos-only, fixed thr)
                # vs Option B (joint rec-cluster, thr recomputed;
                # headline tpr_cluster_boot95).  Rec keys are
                # stem-prefixed (legacy collided across stems).
                entry["tpr_boot95_A_legacy"] = boot_tpr_option_a(
                    pos, fd["pos_rec"], thr, boot_rng)
                entry["tpr_cluster_boot95"] = boot_tpr_option_b(
                    pos, fd["pos_rec"], neg, fd["neg_rec"], boot_rng)
                entry["n_pos_clusters"] = int(
                    len(np.unique(fd["pos_rec"])))
                entry["n_neg_clusters"] = int(
                    len(np.unique(fd["neg_rec"])))
                entry["n_pos_clusters_legacy_collided"] = int(len(
                    {int(r.split(":")[1]) for r in fd["pos_rec"]}))
            out["forms"][split][form] = entry

    # d~0 diagnosis for BOUNDARY-collapsed (dev+test negatives)
    diag = {}
    for split in ("dev", "test"):
        fd = data[split]["BOUNDARY-collapsed"]
        neg = np.asarray(fd["neg"], float)
        pos = np.asarray(fd["pos"], float)
        if len(neg):
            diag[split] = {
                "neg_frac_d_eq_0": float((neg == 0).mean()),
                "neg_frac_d_lt_1e-6": float((neg < 1e-6).mean()),
                "neg_frac_d_lt_1e-3": float((neg < 1e-3).mean()),
                "neg_quantiles": {str(q): float(np.quantile(neg, q))
                                  for q in (0.01, 0.05, 0.25, 0.5)},
                "pos_frac_d_lt_1e-3": float((pos < 1e-3).mean()) if len(pos) else None,
                "pos_quantiles": {str(q): float(np.quantile(pos, q))
                                  for q in (0.01, 0.05, 0.25, 0.5)} if len(pos) else None,
            }
    out["boundary_collapsed_d0"] = diag

    # [Phase 3.3] Option A/B diagnostic: CI widths under the legacy
    # pos-only fixed-threshold bootstrap vs the real joint clustered
    # bootstrap, plus the quantile-vs-exact-budget threshold rules.
    # Stem-level resampling is infeasible here (dev/test: 1 stem,
    # fit: 2 stems) -- recs are the viable cluster unit.
    stems_per_split = {sp: sum(1 for st in VIDEOS
                               if SPLIT_MAP[st] == sp)
                       for sp in ("dev", "test", "fit")}
    ab = {"stems_per_split": stems_per_split,
          "stem_level_bootstrap":
              "infeasible (need >>4 stems; dev/test have 1, fit 2)",
          "forms": {}}
    for split, forms in out["forms"].items():
        ab["forms"][split] = {}
        for form, e in forms.items():
            if "tpr" not in e:
                continue
            ci_a, ci_b = e.get("tpr_boot95_A_legacy"), e.get(
                "tpr_cluster_boot95")
            w_a = (ci_a[1] - ci_a[0]) if ci_a else None
            w_b = (ci_b[1] - ci_b[0]) if ci_b else None
            ab["forms"][split][form] = {
                "n_pos": e["n_pos_scored"], "n_neg": e["n_neg_scored"],
                "n_pos_clusters": e["n_pos_clusters"],
                "n_neg_clusters": e["n_neg_clusters"],
                "n_pos_clusters_legacy_collided":
                    e["n_pos_clusters_legacy_collided"],
                "clusters_eq_scored":
                    bool(e["n_pos_clusters"] == e["n_pos_scored"]),
                "width_A_legacy": w_a, "width_B_clustered": w_b,
                "width_ratio_B_over_A":
                    (w_b / w_a) if (w_a and w_b is not None) else None,
                "tpr_quantile_rule": e["tpr"],
                "fpr_quantile_rule": e["fpr"],
                "tpr_exact_budget": e["tpr_exact_budget"],
                "fpr_exact_budget": e["fpr_exact_budget"],
                "fp_budget": e["fp_budget"],
            }
    out["option_ab_diagnostic"] = ab

    # variant parity straight from the --full report
    out["report_variants"] = report.get("variants", {})
    out["report_verdicts"] = report.get("verdicts", {})
    out["report_counts"] = report.get("counts", {})
    OUT.write_text(json.dumps(out, indent=1))
    print(f"WROTE {OUT}")

    for split in ("dev", "test"):
        print(f"== {split} ({'cat5' if split == 'dev' else 'white'}) ==")
        for form, e in out["forms"][split].items():
            if "tpr" in e:
                _bA = e.get("tpr_boot95_A_legacy")
                _bB = e.get("tpr_cluster_boot95")
                print(f"{form:22s} TPR={e['tpr']:.4f} "
                      f"(exactBudget {e['tpr_exact_budget']:.4f}@{e['fpr_exact_budget']:.4f}) "
                      f"Wilson[{e['tpr_wilson95'][0]:.3f},{e['tpr_wilson95'][1]:.3f}] "
                      f"bootB[{_bB[0]:.3f},{_bB[1]:.3f}] "
                      f"bootA[{_bA[0]:.3f},{_bA[1]:.3f}] "
                      f"n_pos={e['n_pos_scored']} n_neg={e['n_neg_scored']} "
                      f"abs_pos={e['abstain_pos_causes']} abs_neg={e['abstain_neg_causes']}")
            else:
                print(f"{form:22s} unscored n_pos={e['n_pos_scored']} "
                      f"abs={e['abstain_pos_causes']}")
    print("== BOUNDARY-collapsed d~0 ==")
    print(json.dumps(diag, indent=1))


if __name__ == "__main__":
    main()

```

### `scripts/build_atoms_fit.py:1-740`

```python
#!/usr/bin/env python3
"""Build frozen Learned Atoms FIT artifacts (Part 2.5a raw mode).

Reads mined pair JSONL from ``scripts/mine_atom_tracks.py`` plus the
source videos, extracts v3 forms at every pair endpoint, and fits
pair endpoint, and fits - on the FIT split ONLY (instance_group
disjoint splits via ``tracks.assign_splits``, fail-closed hygiene):

* per-form ``global_mean`` / ``global_spread`` over FIT blocks
  (unlabelled FIT sessions contribute globals/view-spread only),
* per-form kernel temperatures ``T_dim`` + ``READOUT_TEMPERATURE_V3``
  (label-free bisections on FIT negatives),
* per-form raw LLR curves ``L_c^raw`` over the bounded-kernel
  distance (abstain < 200 pos + 200 neg).

Negatives are deterministic within-session mismatches: for each
positive pair, one endpoint-matched other point (same frame pair +
radius tier, spatially > 2.5 radii away), seeded RNG.  Objects for
calibration support are ``session:point_id``.

[Part 3] Arm A (the placemap v2 calibration comparison,
``B >= A - 1.0pt`` DEV floor) was deleted with the v2
descriptor; DEV reports the atoms basis (Arm B) alone.
[2.5a audit] abstained pairs are EXCLUDED from scored
lists and reported as coverage (never folded to 0.0 LLR).
Zero masks throughout (enforced by the library).

Usage:
    python scripts/build_atoms_fit.py --mining atoms_mining \
        --video cat1=cat1.mov --video cat3=cat3.mov \
        --video cat5=cat5.mov --out atoms_mining/atoms_fit_raw.json

``--full`` (Part 2.5b) runs the same FIT, then evaluates TEST,
compares the three curve-input transforms (sim_cal / d-space /
sim_inv) on FIT-fitted curves over dev+test, and prints per-form
raw-floor GO/STOP verdicts (see _full_report).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

import cv2  # scripts-only
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

import mechanisms.learned_atoms.fit_artifacts as FA
import mechanisms.learned_atoms.tracks as tracks
import mechanisms.learned_atoms.v3_basis as V3
import mechanisms.channels_placemap.placemap as PM
from mechanisms.channels_placemap.placemap_readouts import smoothed_grey_grad
from mechanisms.channels_placemap.placemap_v2_precompute import _view_precompute
from mechanisms.similarity_scoring.calibration import fit_evidence
#: [Part 3] Arm A (placemap v2 readouts + READOUT_SCALES_V2/
#: READOUT_TEMPERATURE_V2 agreement) deleted with the v2
#: descriptor; this script fits/evaluates the atoms v3
#: basis (Arm B) only.


# ------------------------------------------------------------------ io
def _load_pairs(mining_dir: str, stem: str) -> List[dict]:
    path = os.path.join(mining_dir, "%s_pairs.jsonl" % stem)
    if not os.path.exists(path):
        raise SystemExit("pairs file not found: %s" % path)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _pair_records(recs: List[dict]) -> List[tracks.PairRecord]:
    out = []
    for r in recs:
        d = dict(r)
        d["channels"] = tuple(d.get("channels") or ())
        out.append(tracks.PairRecord(**d))
    return out


# --------------------------------------------------------------- negatives
def _make_negatives(recs: List[dict], rng: np.random.Generator
                    ) -> Dict[int, int]:
    """positive index -> negative partner index (deterministic).

    Partner: another positive in the same (frame_a, frame_b, radius)
    group, different point, endpoint > 2.5 radii from this pair's
    a-endpoint (avoids near-duplicate overlapping patches)."""
    groups: Dict[Tuple, List[int]] = {}
    for i, r in enumerate(recs):
        groups.setdefault((int(r["frame_a"]), int(r["frame_b"]),
                           float(r["radius"])), []).append(i)
    out: Dict[int, int] = {}
    for i, r in enumerate(recs):
        grp = groups[(int(r["frame_a"]), int(r["frame_b"]),
                      float(r["radius"]))]
        cands = [j for j in grp
                 if j != i
                 and int(recs[j]["point_id"]) != int(r["point_id"])
                 and float(np.hypot(recs[j]["x_a"] - r["x_a"],
                                    recs[j]["y_a"] - r["y_a"]))
                 > 2.5 * float(r["radius"])]
        if cands:
            out[i] = cands[int(rng.integers(0, len(cands)))]
    return out


# ------------------------------------------------------------- extraction
class _SessionData:
    """Per-endpoint cache: v3 forms."""

    def __init__(self) -> None:
        # key -> (forms,)  [Part 3: v2 triples deleted]
        self.endpoints: Dict[Tuple[int, float, float, float], Tuple] = {}

    @staticmethod
    def key(frame, x, y, radius):
        return (int(frame), float(x), float(y), float(radius))

    def forms(self, frame, x, y, radius):
        return self.endpoints[self.key(frame, x, y, radius)][0]



def _extract_session(video_path: str, recs: List[dict],
                     cache_dir: Optional[str] = None) -> _SessionData:
    wanted: Dict[int, List[Tuple[float, float, float]]] = {}
    for r in recs:
        for fr, x, y in ((r["frame_a"], r["x_a"], r["y_a"]),
                         (r["frame_b"], r["x_b"], r["y_b"])):
            lst = wanted.setdefault(int(fr), [])
            item = (float(x), float(y), float(r["radius"]))
            if item not in lst:
                lst.append(item)
    data = _SessionData()
    #: [2.5b] optional endpoint memoization (default OFF, production
    #: path unchanged): extraction is full-frame precompute per
    #: (frame, radius); the cache key covers the video identity +
    #: the exact requested endpoint set, and stores the plain
    #: endpoints dict (V3Blocks pickle by their stable module path).
    _cache_file = None
    if cache_dir:
        import hashlib, pickle as _pickle
        _h = hashlib.md5()
        _st = os.stat(video_path)
        _h.update(os.path.basename(video_path).encode())
        _h.update(str((_st.st_size, _st.st_mtime_ns)).encode())
        for _fr in sorted(wanted):
            for _item in sorted(wanted[_fr]):
                _h.update(repr((_fr, _item)).encode())
        _cache_file = os.path.join(cache_dir, _h.hexdigest() + ".pkl")
        if os.path.exists(_cache_file):
            with open(_cache_file, "rb") as _fh:
                data.endpoints = _pickle.load(_fh)
            return data
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit("cannot open video %r" % video_path)
    try:
        frame_idx = -1
        while wanted:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            pts = wanted.pop(frame_idx, None)
            if pts is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            by_radius: Dict[float, List[Tuple[float, float]]] = {}
            for (x, y, rad) in pts:
                by_radius.setdefault(rad, []).append((x, y))
            for rad, xy_list in by_radius.items():
                grey, _s, _x, _y, _gm = smoothed_grey_grad(
                    rgb, rad)
                pre = _view_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    key = data.key(frame_idx, x, y, rad)

                    data.endpoints[key] = (forms,)
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    if _cache_file:
        import pickle as _pickle
        os.makedirs(cache_dir, exist_ok=True)
        with open(_cache_file, "wb") as _fh:
            _pickle.dump(data.endpoints, _fh)
    return data


def _endpoints_of(data: _SessionData, r: dict, neg_idx: Optional[int],
                  recs: List[dict]):
    """(forms_a, forms_b) for a positive or negative pair."""
    rad = float(r["radius"])
    fa = data.forms(r["frame_a"], r["x_a"], r["y_a"], rad)
    if neg_idx is None:
        fb = data.forms(r["frame_b"], r["x_b"], r["y_b"], rad)
    else:
        s = recs[neg_idx]
        fb = data.forms(s["frame_b"], s["x_b"], s["y_b"], rad)
    return fa, fb


def _obj(session: str, point_id) -> str:
    return "%s:%s" % (session, int(point_id))


def build(mining_dir: str, videos: Dict[str, str], smoke: List[str],
          seed: int, out_path: str,
          split_overrides=None, cache_dir=None, full=False,
          report_path=None) -> FA.AtomsFit:
    stems = sorted(videos)
    rng = np.random.default_rng(int(seed))
    sessions: Dict[str, Tuple[List[dict], _SessionData]] = {}
    negs: Dict[str, Dict[int, int]] = {}
    metas, all_records = [], []
    pair_sizes: Dict[str, int] = {}
    for stem in stems:
        recs = _load_pairs(mining_dir, stem)
        if not recs:
            raise SystemExit("no pairs in %s" % stem)
        group = recs[0].get("instance_group")
        metas.append((stem, group))
        all_records.extend(_pair_records(recs))
        #: [1A.1 fix] 4455453 deleted this assignment with Arm A,
        #: leaving negs={} -> KeyError at both FIT (:280) and DEV
        #: (:380) consumption sites.  Restored verbatim.
        negs[stem] = _make_negatives(recs, rng)
        pair_sizes[stem] = len(recs)
        sessions[stem] = (recs, _extract_session(videos[stem], recs,
                                                 cache_dir=cache_dir))
        print("[%s] %d pairs, %d endpoints extracted"
              % (stem, len(recs), len(sessions[stem][1].endpoints)),
              file=sys.stderr)
    #: [1C.1] size-balanced splits (no more cat5-only FIT by hash
    #: luck; --split-override still pins explicitly when given).
    split_map = tracks.assign_splits(metas, smoke_sessions=smoke,
                                     sizes=pair_sizes)
    # [Part 2A2] operator rebalance: hash splits can strand a tiny
    # clip as the whole FIT split; --split-override STEM=SPLIT pins
    # a balanced assignment (validated, then hygiene-checked).
    for _ov in (split_overrides or ()):
        _stem, _eq, _sp = _ov.partition("=")
        if not _eq or _sp not in ("fit", "dev", "test") \
                or _stem not in split_map:
            raise SystemExit("bad --split-override %r (want STEM=fit|dev|test)"
                             % (_ov,))
        split_map[_stem] = _sp
    # [Audit B] hygiene over ALL session metadata (incl. zero-pair /
    # globals-only sessions), then the pair-level check.
    tracks.assert_session_hygiene(metas, split_map,
                                  smoke_sessions=smoke)
    tracks.assert_split_hygiene(all_records, split_map,
                                smoke_sessions=smoke)
    # [Audit C] hashed splits can leave a split tiny (md5 made the
    # 1.9k-pair clip the whole FIT split last run, starving curves):
    # always print the balance before fitting on it.
    _sess_ct: Dict[str, int] = {}
    for _stem, _split in split_map.items():
        _sess_ct[_split] = _sess_ct.get(_split, 0) + 1
    _pair_ct: Dict[str, int] = {}
    for _r in all_records:
        _sp = split_map.get(getattr(_r, "session_id", None))
        if _sp:
            _pair_ct[_sp] = _pair_ct.get(_sp, 0) + 1
    print("split balance: sessions=%s pairs=%s"
          % (_sess_ct, _pair_ct), file=sys.stderr)
    for _sp in ("fit", "dev", "test"):
        if _sess_ct.get(_sp, 0) == 0:
            print("  [warn] split %r has NO sessions" % _sp,
                  file=sys.stderr)
        elif _pair_ct.get(_sp, 0) < 400:
            print("  [warn] split %r has only %d pairs - curves/"
                  "globals will be starved" % (_sp, _pair_ct.get(_sp, 0)),
                  file=sys.stderr)
    print("splits: %s" % split_map, file=sys.stderr)

    # ---- FIT globals (all FIT sessions; identity + view-spread) ----
    blocks_by_form: Dict[str, List[V3.V3Block]] = {f: [] for f in FA.FORMS}
    fit_identity_rows: List[Tuple[str, int]] = []
    for stem in stems:
        if split_map[stem] != "fit":
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            for (fr, x, y) in ((r["frame_a"], r["x_a"], r["y_a"]),
                               (r["frame_b"], r["x_b"], r["y_b"])):
                forms = data.forms(fr, x, y, float(r["radius"]))
                for f in FA.FORMS:
                    blocks_by_form[f].append(forms[f])
            if r.get("use_for_identity"):
                fit_identity_rows.append((stem, i))
    mean, spread = FA.compute_globals(blocks_by_form)

    # ---- FIT dz2 per form (identity pairs only) ----
    dz_pos: Dict[str, List[Optional[np.ndarray]]] = {f: [] for f in FA.FORMS}
    o_pos: Dict[str, List[Tuple[str, str]]] = {f: [] for f in FA.FORMS}
    dz_neg: Dict[str, List[Optional[np.ndarray]]] = {f: [] for f in FA.FORMS}
    o_neg: Dict[str, List[Tuple[str, str]]] = {f: [] for f in FA.FORMS}
    abstain: Dict[str, int] = {f: 0 for f in FA.FORMS}
    for (stem, i) in fit_identity_rows:
        recs, data = sessions[stem]
        r = recs[i]
        for ch in (r.get("channels") or ()):
            fa, fb = _endpoints_of(data, r, None, recs)
            form = FA.select_form(ch, fa, fb)
            z = FA.dz2_vector(fa[form], fb[form], spread[form],
                              V3.MIN_DIMS[form])
            if z is None:
                abstain[form] += 1
            dz_pos[form].append(z)
            o_pos[form].append((_obj(stem, r["point_id"]),
                                _obj(stem, r["point_id"])))
            j = negs[stem].get(i)
            if j is not None:
                fa2, fb2 = _endpoints_of(data, r, j, recs)
                form2 = FA.select_form(ch, fa2, fb2)
                z2 = FA.dz2_vector(fa2[form2], fb2[form2],
                                   spread[form2], V3.MIN_DIMS[form2])
                if z2 is None:
                    abstain[form2] += 1
                dz_neg[form2].append(z2)
                o_neg[form2].append(
                    (_obj(stem, r["point_id"]),
                     _obj(stem, recs[j]["point_id"])))
            else:
                dz_neg[form].append(None)
                o_neg[form].append((_obj(stem, r["point_id"]),
                                    _obj(stem, r["point_id"])))

    kernel_temp = {f: FA.fit_kernel_temperature(
        [z for z in dz_neg[f] if z is not None]) for f in FA.FORMS}
    d_pos = {f: [FA.kernel_distance(z, kernel_temp[f])
                 if z is not None else None for z in dz_pos[f]]
             for f in FA.FORMS}
    d_neg = {f: [FA.kernel_distance(z, kernel_temp[f])
                 if z is not None else None for z in dz_neg[f]]
             for f in FA.FORMS}
    temperature = {f: FA.fit_temperature(
        [d for d in d_neg[f] if d is not None]) for f in FA.FORMS}
    curves, counts = {}, {}
    for f in FA.FORMS:
        curves[f] = FA.fit_form_curve(f, d_pos[f], o_pos[f], d_neg[f],
                                      o_neg[f], temperature[f])
        counts[f] = {
            "n_pos": sum(1 for d in d_pos[f] if d is not None),
            "n_neg": sum(1 for d in d_neg[f] if d is not None),
            "n_abstain": int(abstain[f]),
            "fitted": curves[f] is not None,
        }
    artifact = FA.AtomsFit(
        basis_version=V3.BASIS_VERSION,
        mode="full" if full else "raw-only",
        global_mean=mean, global_spread=spread,
        temperature_v3=temperature, kernel_temperature=kernel_temp,
        min_dims=dict(V3.MIN_DIMS),
        curves_raw=curves, counts=counts, split_map=dict(split_map))
    artifact.save(out_path)
    print("wrote %s" % out_path, file=sys.stderr)
    for f in FA.FORMS:
        c = counts[f]
        print("  %-18s pos=%-6d neg=%-6d abstain=%-5d Tk=%.4f T=%.4f "
              "curve=%s"
              % (f, c["n_pos"], c["n_neg"], c["n_abstain"],
                 kernel_temp[f], temperature[f],
                 "FITTED" if c["fitted"] else "ABSTAIN"))

    # ---- DEV evaluation -------------------------------------------
    _evaluate_dev(artifact, stems, sessions, negs, split_map)
    if full:
        # [2.5b] full mode: variant report + TEST eval + floor
        # verdicts.  Curves/globals are the production sim_cal fit
        # (diagnostic (a) kept sim_cal: dspace score-only collapses,
        # sim_inv ties sim_cal exactly); --full adds measurement,
        # it does not change the fitted artifact's scoring path.
        _report = _full_report(artifact, stems, sessions, negs,
                               split_map, d_pos, o_pos, d_neg, o_neg)
        _print_full_report(_report)
        if report_path:
            with open(report_path, "w") as _fh:
                json.dump(_report, _fh, indent=1, sort_keys=True)
                _fh.write("\n")
            print("wrote %s" % report_path, file=sys.stderr)
    return artifact


def _evaluate_dev(artifact, stems, sessions, negs, split_map) -> None:
    """DEV diagnostics for the fitted atoms artifact (Arm B only).

    [Part 3] Arm A (v2 placemap calibration) comparison deleted with
    the v2 descriptor; the B>=A floor verdict went with it.  Per-channel
    coverage/TPR and the raw-distance diagnostic are unchanged."""
    dev_rows = [(stem, i) for stem in stems if split_map[stem] == "dev"
                for i, r in enumerate(sessions[stem][0])
                if r.get("use_for_identity")]
    print("\nDEV evaluation (atoms v3 basis, L_c^raw):")
    print("  abstained pairs are excluded from scored lists; coverage "
          "= scored/total positives")
    if not dev_rows:
        print("  (no dev pairs)")
        return
    print("  %-9s %6s %6s | %-18s | %-22s | %s"
          % ("channel", "npos", "nneg", "cov/TPR", "raw covTPR (all)", "floor"))
    for ch in ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT"):
        sb, nb = [], []
        sb_tie, nb_tie = [], []
        # raw (pre-curve) diagnostic PER FORM over the curve-eligible
        # subset, scores normalized by T_c so pooling across forms
        # (BOUNDARY-full vs -collapsed) is scale-aligned.
        raw_p: Dict[str, list] = {}
        raw_n: Dict[str, list] = {}
        raw_tot_p: Dict[str, int] = {}
        raw_tot_n: Dict[str, int] = {}
        tot_p = tot_n = 0
        for (stem, i) in dev_rows:
            recs, data = sessions[stem]
            r = recs[i]
            if ch not in (r.get("channels") or ()):
                continue
            fa, fb = _endpoints_of(data, r, None, recs)
            _frm, _d = artifact.form_distance(ch, fa, fb)
            raw_tot_p[_frm] = raw_tot_p.get(_frm, 0) + 1
            if _d is not None and artifact.curves_raw.get(_frm) is not None:
                raw_p.setdefault(_frm, []).append(
                    -float(_d) / artifact.temperature_v3[_frm])
            tot_p += 1
            #: [1C.1] score2: calibrated LLR + raw tie-break so
            #: top-bin ties cannot zero the post-curve TPR.
            _s2 = artifact.score2(ch, fa, fb)
            if _s2 is not None:
                sb.append(_s2[0])
                sb_tie.append(_s2[1])
            j = negs[stem].get(i)
            if j is not None:
                tot_n += 1
                fa2, fb2 = _endpoints_of(data, r, j, recs)
                _s22 = artifact.score2(ch, fa2, fb2)
                if _s22 is not None:
                    nb.append(_s22[0])
                    nb_tie.append(_s22[1])
                _frm2, _d2 = artifact.form_distance(ch, fa2, fb2)
                raw_tot_n[_frm2] = raw_tot_n.get(_frm2, 0) + 1
                if _d2 is not None and artifact.curves_raw.get(_frm2) is not None:
                    raw_n.setdefault(_frm2, []).append(
                        -float(_d2) / artifact.temperature_v3[_frm2])
        if tot_p == 0 or tot_n == 0:
            print("  %-9s  no dev pairs" % ch)
            continue
        cov_b = len(sb) / tot_p
        tpr_b = FA.tpr_at_fpr(sb, nb, pos_tie=sb_tie, neg_tie=nb_tie)
        all_b = tpr_b * cov_b          # all-pair recall (abstain=miss)
        _rp_all = [v for vs in raw_p.values() for v in vs]
        _rn_all = [v for vs in raw_n.values() for v in vs]
        tpr_raw = FA.tpr_at_fpr(_rp_all, _rn_all) \
            if _rp_all and _rn_all else float("nan")
        _raw_tot_p_all = sum(raw_tot_p.values()) or 1
        all_raw = tpr_raw * (len(_rp_all) / _raw_tot_p_all) \
            if _rp_all and _rn_all else float("nan")
        def _per_form_lines():
            out = []
            for _f in sorted(raw_tot_p):
                _ps, _ns = raw_p.get(_f, []), raw_n.get(_f, [])
                _cov = len(_ps) / max(1, raw_tot_p[_f])
                _t = FA.tpr_at_fpr(_ps, _ns) if _ps and _ns else float("nan")
                out.append("%s cov %.3f covTPR %.4f allTPR %.4f"
                           % (_f, _cov, _t, _t * _cov))
            return " | ".join(out)
        print("  %-9s %6d %6d | %.3f/%-12.4f | %.4f (all %.4f)      "
              "| ArmB only" % (ch, tot_p, tot_n, cov_b, tpr_b,
                               tpr_raw, all_raw))
        if len(raw_tot_p) > 1:
            print("    raw-per-form: %s [ArmB all-pair %.4f]"
                  % (_per_form_lines(), all_b))



def _variant_transforms(T):
    """[2.5b-a] the three curve-input transforms under comparison:
    production sim_cal, d-space (-d/T), sim_inv (exp(-d/T))."""
    return {
        "sim_cal": lambda d: FA.sim_cal(d, T),
        "dspace": lambda d: -float(d) / T,
        "sim_inv": lambda d: FA.sim_inv(d, T),
    }


def _fit_variant_curve(form, d_pos, o_pos, d_neg, o_neg, xf):
    """fit_evidence on transformed distances (mirrors
    FA.fit_form_curve guards); None when a class is below
    MIN_PAIRS_PER_CURVE or the calibrator returns neutral."""
    import math as _math
    from mechanisms.similarity_scoring.calibration import fit_evidence as _fe
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and _math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and _math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = _fe([v for v, _ in vp + vn],
                [True] * len(vp) + [False] * len(vn),
                [o for _, o in vp + vn], [o for _, o in vp + vn],
                form, FA.RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None
    return curve


def _split_form_lists(artifact, stems, sessions, negs, split_map, split):
    """Per-form scored distance lists + totals and per-channel
    score2 lists for one split (production selection via
    artifact.form_distance; raw lists gated on the production
    curve exactly like _evaluate_dev)."""
    per_form = {f: ([], []) for f in FA.FORMS}
    per_form_tot = {f: [0, 0] for f in FA.FORMS}
    per_chan = {c: ([], [], [], [])
                for c in ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")}
    per_chan_tot = {c: [0, 0] for c in per_chan}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get("use_for_identity"):
                continue
            for ch in (r.get("channels") or ()):
                fa, fb = _endpoints_of(data, r, None, recs)
                form, d = artifact.form_distance(ch, fa, fb)
                per_form_tot[form][0] += 1
                per_chan_tot[ch][0] += 1
                if d is not None and artifact.curves_raw.get(form) is not None:
                    per_form[form][0].append(float(d))
                _s2 = artifact.score2(ch, fa, fb)
                if _s2 is not None:
                    per_chan[ch][0].append(_s2[0])
                    per_chan[ch][2].append(_s2[1])
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2 = _endpoints_of(data, r, j, recs)
                    form2, d2 = artifact.form_distance(ch, fa2, fb2)
                    per_form_tot[form2][1] += 1
                    per_chan_tot[ch][1] += 1
                    if d2 is not None \
                            and artifact.curves_raw.get(form2) is not None:
                        per_form[form2][1].append(float(d2))
                    _s22 = artifact.score2(ch, fa2, fb2)
                    if _s22 is not None:
                        per_chan[ch][1].append(_s22[0])
                        per_chan[ch][3].append(_s22[1])
    return per_form, per_form_tot, per_chan, per_chan_tot


def _full_report(artifact, stems, sessions, negs, split_map,
                 d_pos_fit, o_pos, d_neg_fit, o_neg):
    """[2.5b] structured full-mode report: per-form raw/post-curve
    TPR@1%FPR for the three curve variants on dev+test, production
    per-channel score2 lines, and raw-floor GO/STOP verdicts."""
    report = {
        "mode": "full",
        "schema": FA.SCHEMA,
        "basis_version": artifact.basis_version,
        "split_map": dict(split_map),
        "counts": artifact.counts,
        "temperature_v3": {f: float(artifact.temperature_v3[f])
                           for f in FA.FORMS},
        "kernel_temperature": {f: float(artifact.kernel_temperature[f])
                               for f in FA.FORMS},
        "report_floor_tpr": FA.REPORT_FLOOR_TPR,
        "variants": {},
        "production": {},
        "verdicts": {},
        "tier_agreement": {
            "ablated": False,
            "reason": ("measurement-only blocks "
                       "(v3_basis.MultiScaleV3.tier_agreement) carry "
                       "no registered FORM_DIMS/schema entries and "
                       "mining records carry a single radius per "
                       "endpoint; wiring needs a basis-dim change + "
                       "multi-tier extraction (Step 2.3 candidate), "
                       "and the raw-failing forms (BOUNDARY-"
                       "collapsed/LAYOUT-ax) are not among its "
                       "pair-forms"),
        },
    }
    var_curves = {}
    for f in FA.FORMS:
        var_curves[f] = {}
        for name, xf in _variant_transforms(
                float(artifact.temperature_v3[f])).items():
            var_curves[f][name] = _fit_variant_curve(
                f, d_pos_fit[f], o_pos[f], d_neg_fit[f], o_neg[f], xf)
    for split in ("dev", "test"):
        per_form, per_form_tot, per_chan, per_chan_tot = \
            _split_form_lists(artifact, stems, sessions, negs,
                              split_map, split)
        rep_split = {}
        for f in FA.FORMS:
            T = float(artifact.temperature_v3[f])
            dp, dn = per_form[f]
            tp, tn = per_form_tot[f]
            entry = {"n_pos_total": tp, "n_neg_total": tn,
                     "coverage": (len(dp) / tp if tp else None)}
            if dp and dn:
                raw_p = [-d / T for d in dp]
                raw_n = [-d / T for d in dn]
                entry["raw_tpr"] = FA.tpr_at_fpr(raw_p, raw_n)
                entry["variants"] = {}
                for name, xf in _variant_transforms(T).items():
                    curve = var_curves[f][name]
                    if curve is None:
                        entry["variants"][name] = None
                        continue
                    sp = [float(curve.score(xf(d))) for d in dp]
                    sn = [float(curve.score(xf(d))) for d in dn]
                    entry["variants"][name] = {
                        "bins": len(curve.edges) - 1,
                        "post_score_only": FA.tpr_at_fpr(sp, sn),
                        "post_tiebroken": FA.tpr_at_fpr(
                            sp, sn, pos_tie=raw_p, neg_tie=raw_n),
                    }
            rep_split[f] = entry
        report["variants"][split] = rep_split
        prod = {}
        for ch in ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT"):
            sb, nb, sbt, nbt = per_chan[ch]
            tp, tn = per_chan_tot[ch]
            if tp and tn and sb and nb:
                cov = len(sb) / tp
                tpr = FA.tpr_at_fpr(sb, nb, pos_tie=sbt, neg_tie=nbt)
                prod[ch] = {"coverage": cov, "tpr": tpr,
                            "all_tpr": tpr * cov,
                            "n_pos": tp, "n_neg": tn}
            else:
                prod[ch] = {"coverage": None, "tpr": None,
                            "all_tpr": None, "n_pos": tp, "n_neg": tn}
        report["production"][split] = prod
    for f in FA.FORMS:
        rd = report["variants"]["dev"][f].get("raw_tpr")
        rt = report["variants"]["test"][f].get("raw_tpr")
        ok = (rd is not None and rt is not None
              and rd >= FA.REPORT_FLOOR_TPR
              and rt >= FA.REPORT_FLOOR_TPR)
        report["verdicts"][f] = "GO" if ok else "STOP"
    return report


def _print_full_report(report):
    print("\nFULL (2.5b) report: raw / post-curve TPR@1%FPR per form")
    print("  (post = score-only/tie-broken; floor raw >= %.2f on "
          "dev AND test)" % report["report_floor_tpr"])
    for split in ("dev", "test"):
        print("  [%s]" % split)
        for f in FA.FORMS:
            e = report["variants"][split][f]
            if "raw_tpr" not in e:
                print("  %-18s no scored pairs" % f)
                continue
            parts = []
            for name in ("sim_cal", "dspace", "sim_inv"):
                v = e["variants"].get(name)
                parts.append("%s ABSTAIN" % name if v is None else
                             "%s %.4f/%.4f" % (name,
                                               v["post_score_only"],
                                               v["post_tiebroken"]))
            print("  %-18s cov=%.3f raw=%.4f | %s | %s" % (
                f, e["coverage"] or 0.0, e["raw_tpr"],
                " | ".join(parts), report["verdicts"][f]))
        for ch, p in report["production"][split].items():
            if p["tpr"] is None:
                print("  prod %-9s no scored pairs" % ch)
            else:
                print("  prod %-9s cov=%.3f TPR=%.4f all=%.4f"
                      % (ch, p["coverage"], p["tpr"], p["all_tpr"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mining", required=True,
                    help="directory holding STEM_pairs.jsonl files")
    ap.add_argument("--video", action="append", default=[],
                    metavar="STEM=PATH",
                    help="video for a stem (repeatable; default STEM.mov)")
    ap.add_argument("--out", default=None,
                    help="artifact JSON path (default: <mining>/atoms_fit_raw.json)")
    ap.add_argument("--smoke", action="append", default=[],
                    help="stem treated as smoke clip (never test)")
    ap.add_argument("--seed", type=int, default=20261223)
    mode = ap.add_mutually_exclusive_group()
    ap.add_argument("--split-override", action="append", default=[],
                    metavar="STEM=SPLIT",
                    help="pin a session's split (repeatable; rebalance "
                         "hash assignment, e.g. --split-override cat3=fit)")
    mode.add_argument("--raw-only", action="store_true",
                      help="Part 2.5a raw curves (default)")
    mode.add_argument("--full", action="store_true",
                      help="Part 2.5b full mode: production fit + "
                           "curve-variant report + TEST eval + "
                           "floor verdicts (JSON via --report)")
    ap.add_argument("--report", default=None,
                    help="full-mode report JSON path (default: "
                         "<out>.report.json)")
    ap.add_argument("--endpoint-cache", default=None,
                    help="optional endpoint extraction cache dir "
                         "(memoization only; default off)")
    args = ap.parse_args(argv)
    videos: Dict[str, str] = {}
    for item in args.video:
        if "=" not in item:
            ap.error("--video expects STEM=PATH, got %r" % item)
        k, v = item.split("=", 1)
        videos[k.strip()] = v.strip()
    if not videos:
        ap.error("at least one --video STEM=PATH is required")
    if args.out:
        out = args.out
    elif args.full:
        out = os.path.join(args.mining, "atoms_fit_full.json")
    else:
        out = os.path.join(args.mining, "atoms_fit_raw.json")
    report_path = None
    if args.full:
        report_path = args.report or (
            os.path.splitext(out)[0] + ".report.json")
    build(args.mining, videos, list(args.smoke or ()), args.seed, out,
          split_overrides=list(args.split_override or ()),
          cache_dir=args.endpoint_cache, full=bool(args.full),
          report_path=report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

### `scripts/build_wiring_bundles.py:1-537`

```python
#!/usr/bin/env python3
"""[Stage 1] Build self-contained audit bundles for docs/mechanisms/.

Pure-Python AST tooling (no imports of repo code, so it runs on a
bare clone).  Reads docs/mechanisms/manifest.json (folder -> owned
files + line-range slices + allowlist) and generates, per folder:

  CONTEXT_BUNDLE.md            (or _part1/_part2... when > ~115 KB,
                                part1 carries the table of contents)
  ATTACH_LIST.txt

Bundle contents: stamped header (git SHA + HEAD commit date),
owned files verbatim (or declared slices), 1-hop external symbols
referenced by owned code (verbatim, path:start-end), external
caller snippets from importing files, and a pin-test index.

CLI:
  (default)   regenerate all bundles + attach lists (LF, deterministic)
  --check     exit 1 if any bundle/attach list is missing or stale
  --export NN_name --out DIR
              copy owned files/slices, WIRING.md, CONTEXT_BUNDLE*.md
              and pin tests into DIR (repo-relative layout)
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MECH = ROOT / "docs" / "mechanisms"
MANIFEST_PATH = MECH / "manifest.json"
MAX_PART_BYTES = 115_000
SNIPPET_CTX = 14
MAX_SNIPPETS_PER_FOLDER = 70


# ---------------------------------------------------------------- git
def git_head():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True,
                             timeout=20).stdout.strip() or "unknown"
        date = subprocess.run(["git", "log", "-1", "--format=%cs"],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=20).stdout.strip() or "unknown"
        return sha, date
    except Exception:
        return "unknown", "unknown"


# ---------------------------------------------------------------- repo index
def live_py_files():
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT,
                         capture_output=True, text=True,
                         timeout=30).stdout.split()
    files = {p for p in out if not p.startswith("tests/")}
    # This builder (and its manifest) may be untracked on first run;
    # index everything the manifest/tests reference from disk too.
    try:
        man = json.loads((ROOT / "docs" / "mechanisms" / "manifest.json")
                         .read_text(encoding="utf-8"))
        for spec in man["folders"].values():
            files.update(spec["files"])
    except (OSError, ValueError, KeyError):
        pass
    files.add("scripts/build_wiring_bundles.py")
    return sorted(files)


class SrcFile:
    """Parsed repo file: lines + top-level symbol index + imports."""

    def __init__(self, rel):
        self.rel = rel
        self.path = ROOT / rel
        self.text = self.path.read_text(encoding="utf-8", errors="replace")
        self.lines = self.text.splitlines()
        self.n_lines = len(self.lines)
        try:
            self.tree = ast.parse(self.text)
        except SyntaxError:
            self.tree = None
        self.symbols = {}   # name -> (start, end, kind)
        self.imports = []   # (resolved_rel_or_None, module_dotted, [names], level)
        if self.tree is not None:
            for node in self.tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.symbols[node.name] = (node.lineno,
                                               node.end_lineno, "def")
                elif isinstance(node, ast.ClassDef):
                    self.symbols[node.name] = (node.lineno,
                                               node.end_lineno, "class")
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.symbols[t.id] = (node.lineno,
                                                  node.end_lineno, "const")
                elif isinstance(node, ast.AnnAssign) \
                        and isinstance(node.target, ast.Name):
                    end = node.end_lineno or node.lineno
                    self.symbols[node.target.id] = (node.lineno, end,
                                                    "const")
            for node in ast.walk(self.tree):
                if isinstance(node, ast.ImportFrom):
                    self.imports.append((node.module or "", node.level,
                                         [a.name for a in node.names]))
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        self.imports.append((a.name, 0, []))

    def extract(self, start, end):
        return "\n".join(self.lines[start - 1:end])


def resolve_module(from_rel, module, level, index):
    """Resolve an import in file `from_rel` to a repo-relative .py path."""
    if level:
        parts = Path(from_rel).parent.parts
        base = parts[:len(parts) - level + 1] if level <= len(parts) \
            else ()
        cands = ["/".join(base + tuple(module.split(".")))] if module \
            else ["/".join(base)]
    else:
        cands = [module.replace(".", "/")]
    for c in cands:
        for cand in (c + ".py", c + "/__init__.py"):
            if cand in index:
                return cand
    return None


class Repo:
    def __init__(self):
        self.files = {}
        for rel in live_py_files():
            try:
                self.files[rel] = SrcFile(rel)
            except FileNotFoundError:
                pass
        self.tests = {}
        for rel in sorted((ROOT / "tests").rglob("*.py")):
            r = rel.relative_to(ROOT).as_posix()
            self.tests[r] = SrcFile(r)

    def importers_of(self, target_rel):
        """Files (live) that import from target_rel's module."""
        out = []
        for rel, sf in self.files.items():
            if rel == target_rel:
                continue
            for (mod, level, _names) in sf.imports:
                if resolve_module(rel, mod, level, self.files) == target_rel:
                    out.append(rel)
                    break
        return sorted(out)


# ---------------------------------------------------------------- manifest
def load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def unassigned(manifest, repo):
    owned = set()
    for spec in manifest["folders"].values():
        owned.update(spec.get("files", []))
    allow = set(manifest.get("allowlist", {}))
    return sorted(set(repo.files) - owned - allow)


def folder_of(manifest, rel):
    for name, spec in manifest["folders"].items():
        if rel in spec.get("files", []):
            return name
    return None


# ---------------------------------------------------------------- bundle parts
def referenced_external_symbols(repo, manifest, folder, owned_rels):
    """1-hop external symbols used by owned code: from-imports of repo
    modules (symbol-level verbatim) + transitive parameters/_text.py
    constants referenced by owned code or by those symbols."""
    owned_set = set(owned_rels)
    wanted = {}   # (rel, sym) -> (start, end, kind)
    text_refs = set()
    for rel in owned_rels:
        sf = repo.files[rel]
        for (mod, level, names) in sf.imports:
            tgt = resolve_module(rel, mod, level, repo.files)
            if tgt is None or tgt in owned_set:
                continue
            tsf = repo.files[tgt]
            for nm in names:
                if nm in tsf.symbols:
                    wanted[(tgt, nm)] = tsf.symbols[nm]
        # names mentioned anywhere in owned source (for _text pull-in)
        text_refs.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sf.text))
    # transitive: parameters/_text.py constants referenced by name
    trel = "mechanisms/contracts/_text.py"
    if trel in repo.files and trel not in owned_set:
        tsf = repo.files[trel]
        for nm, rng in tsf.symbols.items():
            if nm in text_refs:
                wanted[(trel, nm)] = rng
    return sorted(wanted.items())


def caller_snippets(repo, manifest, folder, owned_rels, owned_set):
    """Snippets from NON-owned files that import an owned module and
    reference one of its top-level symbols (20-40 lines context)."""
    cand = []  # (priority, rel, start, end, sym)
    sym_by_file = {}
    for rel in owned_rels:
        sym_by_file[rel] = set(repo.files[rel].symbols)
    importers = set()
    for rel in owned_rels:
        importers.update(repo.importers_of(rel))
    importers -= owned_set
    prio = lambda r: (0 if r == "mechanisms/orchestrator/runner.py" else
                      1 if r.startswith("scripts/inspect") else
                      2 if r.startswith("scripts/") else 3)
    for rel in sorted(importers, key=lambda r: (prio(r), r)):
        sf = repo.files[rel]
        refs = set()
        for (mod, level, names) in sf.imports:
            tgt = resolve_module(rel, mod, level, repo.files)
            if tgt in sym_by_file:
                refs.update(n for n in names if n in sym_by_file[tgt])
                # module-attribute usage: search owned symbols textually
                refs.update(sym_by_file[tgt])
        if not refs:
            continue
        hits = []
        for sym in sorted(refs):
            for m in re.finditer(r"\b" + re.escape(sym) + r"\b", sf.text):
                ln = sf.text.count("\n", 0, m.start()) + 1
                hits.append((ln, sym))
        hits.sort()
        used = []
        for ln, sym in hits:
            if any(abs(ln - u) <= 2 * SNIPPET_CTX for u, _ in used):
                continue
            used.append((ln, sym))
            if len(used) >= 3:
                break
        for ln, sym in used:
            cand.append((prio(rel), rel,
                         max(1, ln - SNIPPET_CTX),
                         min(sf.n_lines, ln + SNIPPET_CTX), sym))
    cand.sort()
    return cand[:MAX_SNIPPETS_PER_FOLDER]


def pin_tests_for(repo, owned_rels):
    stems = set()
    for rel in owned_rels:
        p = Path(rel)
        stems.add(p.stem)
        stems.add(rel)
    out = []
    for trel in sorted(repo.tests):
        sf = repo.tests[trel]
        if any(s in sf.text for s in stems):
            fns = sorted(n for n, (_a, _b, k) in sf.symbols.items()
                         if n.startswith("test_"))
            out.append((trel, fns))
    return out


def build_folder(repo, manifest, name, sha, date):
    spec = manifest["folders"][name]
    owned = sorted(spec.get("files", []))
    slices = spec.get("slices", [])
    owned_set = set(owned)
    blocks = []  # (title, body)

    hdr = [f"# CONTEXT BUNDLE — {name}", "",
           f"HEAD: {sha}  (commit date {date})", "",
           "## Owned files (primary ownership)", ""]
    for rel in owned:
        hdr.append(f"- `{rel}` ({repo.files[rel].n_lines} lines)")
    for sl in slices:
        hdr.append(f"- slice `{sl['path']}:{sl['start']}-{sl['end']}`"
                   f" — {sl.get('label', '')}")
    hdr += ["", "This bundle is self-contained: owned code verbatim first,"
            " then 1-hop external symbols, external caller snippets,"
            " and the pin-test index. Pair with WIRING.md."]
    blocks.append(("__HEADER__", "\n".join(hdr)))

    for rel in owned:
        sf = repo.files[rel]
        body = f"### `{rel}:1-{sf.n_lines}`\n\n```python\n{sf.text}\n```"
        blocks.append((f"owned:{rel}", body))
    for sl in slices:
        sf = repo.files[sl["path"]]
        seg = sf.extract(sl["start"], sl["end"])
        body = (f"### `{sl['path']}:{sl['start']}-{sl['end']}`"
                f" — {sl.get('label', '')}\n\n```python\n{seg}\n```")
        blocks.append((f"slice:{sl['path']}:{sl['start']}", body))

    ext = referenced_external_symbols(repo, manifest, name, owned)
    for (rel, sym), (a, b, kind) in ext:
        seg = repo.files[rel].extract(a, b)
        body = f"### `{rel}:{a}-{b}` — {kind} `{sym}`\n\n```python\n{seg}\n```"
        blocks.append((f"ext:{rel}:{sym}", body))

    for (_p, rel, a, b, sym) in caller_snippets(repo, manifest, name,
                                                owned, owned_set):
        seg = repo.files[rel].extract(a, b)
        body = (f"### caller `{rel}:{a}-{b}` (references `{sym}`)"
                f"\n\n```python\n{seg}\n```")
        blocks.append((f"caller:{rel}:{a}", body))

    pins = pin_tests_for(repo, owned)
    lines = ["## Pin tests (index only — bodies live in tests/)", ""]
    for trel, fns in pins:
        lines.append(f"- `{trel}`: " +
                     (", ".join(f"`{f}`" for f in fns) if fns else "(helpers)"))
    if not pins:
        lines.append("- (none discovered by module-stem reference)")
    blocks.append(("__PINS__", "\n".join(lines)))

    # ---- shard ------------------------------------------------------
    parts, cur, cur_bytes = [], [], 0
    rendered = []
    for title, body in blocks:
        rendered.append((title, body))
    toc_lines = ["", "## Table of contents", ""]
    for i, (title, _b) in enumerate(rendered):
        toc_lines.append(f"- block {i + 1}: `{title}`")
    toc = "\n".join(toc_lines)
    def _split_block(title, body):
        """Yield (sub-title, chunk) pieces each <= MAX_PART_BYTES,
        splitting oversized blocks at line boundaries (Stage-1 fix:
        a single huge owned file must not produce a 267 KB part)."""
        raw = body + "\n"
        if len(raw.encode("utf-8")) <= MAX_PART_BYTES:
            yield title, raw
            return
        buf, n = [], 0
        k = 0
        for line in raw.splitlines(keepends=True):
            ln = len(line.encode("utf-8"))
            if buf and n + ln > MAX_PART_BYTES:
                yield f"{title} (cont. {k})", "".join(buf)
                k += 1
                buf, n = [], 0
            buf.append(line)
            n += ln
        if buf:
            yield f"{title} (cont. {k})", "".join(buf)

    for title, body in rendered:
        for _st, chunk in _split_block(title, body):
            n = len(chunk.encode("utf-8"))
            if cur and cur_bytes + n > MAX_PART_BYTES:
                parts.append(cur)
                cur, cur_bytes = [], 0
            cur.append(chunk)
            cur_bytes += n
    if cur:
        parts.append(cur)
    # inject TOC into part 1 right after header block
    parts[0].insert(1, toc + "\n")
    names = []
    if len(parts) == 1:
        names = ["CONTEXT_BUNDLE.md"]
        contents = {"CONTEXT_BUNDLE.md": "\n".join(parts[0])}
    else:
        contents = {}
        for i, part in enumerate(parts, 1):
            nm = f"CONTEXT_BUNDLE_part{i}.md"
            names.append(nm)
            contents[nm] = "\n".join(part)

    attach = [f"# ATTACH_LIST for {name} — hand ALL of these to the AI "
              f"alongside WIRING.md", "# (owned files + pin tests)"]
    attach += owned
    for sl in slices:
        attach.append(f"{sl['path']}  # slice :{sl['start']}-{sl['end']}")
    for trel, _f in pins:
        attach.append(trel)
    attach.append(f"docs/mechanisms/{name}/WIRING.md")
    for nm in names:
        attach.append(f"docs/mechanisms/{name}/{nm}")
    return contents, "\n".join(attach) + "\n", pins


def folder_dir(name):
    return MECH / name


def generate(manifest, repo):
    sha, date = git_head()
    out = {}
    for name in sorted(manifest["folders"]):
        contents, attach, _pins = build_folder(repo, manifest, name,
                                               sha, date)
        out[name] = (contents, attach)
    return out


def write_all(manifest, repo):
    gen = generate(manifest, repo)
    changed = []
    for name, (contents, attach) in sorted(gen.items()):
        d = folder_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        # drop stale bundle parts from earlier shardings
        for old in d.glob("CONTEXT_BUNDLE*.md"):
            if old.name not in contents:
                old.unlink()
        for fname, text in sorted(contents.items()):
            p = d / fname
            data = text if text.endswith("\n") else text + "\n"
            if not p.exists() or p.read_text(encoding="utf-8") != data:
                p.write_text(data, encoding="utf-8", newline="\n")
                changed.append(f"{name}/{fname}")
        ap = d / "ATTACH_LIST.txt"
        if not ap.exists() or ap.read_text(encoding="utf-8") != attach:
            ap.write_text(attach, encoding="utf-8", newline="\n")
            changed.append(f"{name}/ATTACH_LIST.txt")
    return changed


def _normalize_stamp(text):
    # The HEAD stamp necessarily changes when the bundle itself is
    # committed; freshness is everything EXCEPT that one line.
    return re.sub(r"(?m)^HEAD: .*$", "HEAD: <stamp>", text)


def check_all(manifest, repo):
    gen = generate(manifest, repo)
    problems = []
    for name, (contents, attach) in sorted(gen.items()):
        d = folder_dir(name)
        for fname, text in sorted(contents.items()):
            p = d / fname
            want = text if text.endswith("\n") else text + "\n"
            if not p.exists():
                problems.append(f"missing {name}/{fname}")
            elif _normalize_stamp(
                    p.read_text(encoding="utf-8")) != _normalize_stamp(want):
                problems.append(f"stale {name}/{fname}")
        ap = d / "ATTACH_LIST.txt"
        if not ap.exists():
            problems.append(f"missing {name}/ATTACH_LIST.txt")
        elif ap.read_text(encoding="utf-8") != attach:
            problems.append(f"stale {name}/ATTACH_LIST.txt")
        for old in d.glob("CONTEXT_BUNDLE*.md"):
            if old.name not in contents:
                problems.append(f"unexpected stale shard {name}/{old.name}")
    un = unassigned(manifest, repo)
    if un:
        problems.append(f"unassigned live files: {un}")
    return problems


def do_export(manifest, repo, name, outdir):
    if name not in manifest["folders"]:
        # bare mechanism name alias (e.g. motion_ego_rigidity -> 06_motion_ego_rigidity)
        alias = [k for k in manifest["folders"] if k.split("_", 1)[-1] == name]
        if len(alias) == 1:
            name = alias[0]
        else:
            print(f"unknown folder {name}", file=sys.stderr)
            return 2
    spec = manifest["folders"][name]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    sha, date = git_head()
    contents, attach, pins = build_folder(repo, manifest, name, sha, date)
    for rel in spec.get("files", []):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())
    slice_notes = []
    for sl in spec.get("slices", []):
        dst = out / sl["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes((ROOT / sl["path"]).read_bytes())
        slice_notes.append(f"{sl['path']}:{sl['start']}-{sl['end']}"
                           f" — {sl.get('label', '')}")
    if slice_notes:
        (out / "SLICES.txt").write_text("\n".join(slice_notes) + "\n",
                                        encoding="utf-8", newline="\n")
    d = folder_dir(name)
    for fname, text in sorted(contents.items()):
        (out / fname).write_text(
            text if text.endswith("\n") else text + "\n",
            encoding="utf-8", newline="\n")
    w = d / "WIRING.md"
    if w.exists():
        (out / "WIRING.md").write_bytes(w.read_bytes())
    (out / "ATTACH_LIST.txt").write_text(attach, encoding="utf-8",
                                         newline="\n")
    (out / "manifest.json").write_text(
        json.dumps({"folders": {name: spec}}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    for trel, _f in pins:
        dst = out / trel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / trel).read_bytes())
    print(f"exported {name} -> {out}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    manifest = load_manifest()
    repo = Repo()
    if "--check" in argv:
        problems = check_all(manifest, repo)
        if problems:
            print("STALE/MISSING bundles:")
            for p in problems:
                print(" -", p)
            return 1
        print("all bundles fresh")
        return 0
    if "--export" in argv:
        i = argv.index("--export")
        name = argv[i + 1]
        j = argv.index("--out")
        return do_export(manifest, repo, name, argv[j + 1])
    changed = write_all(manifest, repo)
    print(f"regenerated ({len(changed)} changed):")
    for c in changed:
        print(" -", c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```
