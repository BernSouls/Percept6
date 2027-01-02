# CONTEXT BUNDLE — 13_diagnostics_eval

HEAD: 08dd86e8e248e5fa1be417f994f983bea42455f7  (commit date 2027-01-02)

## Owned files (primary ownership)

- `diagnostics_eval/__init__.py` (0 lines)
- `diagnostics_eval/diagnostics.py` (168 lines)
- `diagnostics_eval/evaluation.py` (664 lines)
- `docs/tensor_frame_eval_harness.py` (133 lines)
- `scripts/analyze_2_5b_phaseE.py` (574 lines)
- `scripts/bench_atoms_latency.py` (208 lines)
- `scripts/build_atoms_fit.py` (1302 lines)
- `scripts/build_wiring_bundles.py` (537 lines)
- `scripts/co3d_eval_adapter.py` (537 lines)
- `scripts/diag_atoms_curves.py` (202 lines)
- `scripts/eval_figure_iou.py` (645 lines)
- `scripts/eval_learned_atoms.py` (1055 lines)
- `scripts/f1_probe.py` (361 lines)
- `scripts/f3_ablate.py` (86 lines)
- `scripts/inspect_channels.py` (1500 lines)
- `scripts/inspect_memory.py` (1796 lines)
- `scripts/make_iou_masks.py` (57 lines)
- `scripts/make_traces_z8b.py` (124 lines)
- `scripts/make_traces_z95.py` (239 lines)
- `scripts/make_xray_2_5b.py` (298 lines)
- `scripts/make_xray_z8b.py` (541 lines)
- `scripts/make_z95_scoreboard.py` (144 lines)
- `scripts/mine_atom_tracks.py` (400 lines)
- `scripts/pc_eval_build_f.py` (829 lines)
- `scripts/pc_eval_build_h.py` (1310 lines)
- `scripts/pc_eval_build_i.py` (876 lines)
- `scripts/pc_eval_build_k.py` (1003 lines)
- `scripts/pc_eval_build_m.py` (1036 lines)
- `scripts/pc_eval_video.py` (1007 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:diagnostics_eval/__init__.py`
- block 3: `owned:diagnostics_eval/diagnostics.py`
- block 4: `owned:diagnostics_eval/evaluation.py`
- block 5: `owned:docs/tensor_frame_eval_harness.py`
- block 6: `owned:scripts/analyze_2_5b_phaseE.py`
- block 7: `owned:scripts/bench_atoms_latency.py`
- block 8: `owned:scripts/build_atoms_fit.py`
- block 9: `owned:scripts/build_wiring_bundles.py`
- block 10: `owned:scripts/co3d_eval_adapter.py`
- block 11: `owned:scripts/diag_atoms_curves.py`
- block 12: `owned:scripts/eval_figure_iou.py`
- block 13: `owned:scripts/eval_learned_atoms.py`
- block 14: `owned:scripts/f1_probe.py`
- block 15: `owned:scripts/f3_ablate.py`
- block 16: `owned:scripts/inspect_channels.py`
- block 17: `owned:scripts/inspect_memory.py`
- block 18: `owned:scripts/make_iou_masks.py`
- block 19: `owned:scripts/make_traces_z8b.py`
- block 20: `owned:scripts/make_traces_z95.py`
- block 21: `owned:scripts/make_xray_2_5b.py`
- block 22: `owned:scripts/make_xray_z8b.py`
- block 23: `owned:scripts/make_z95_scoreboard.py`
- block 24: `owned:scripts/mine_atom_tracks.py`
- block 25: `owned:scripts/pc_eval_build_f.py`
- block 26: `owned:scripts/pc_eval_build_h.py`
- block 27: `owned:scripts/pc_eval_build_i.py`
- block 28: `owned:scripts/pc_eval_build_k.py`
- block 29: `owned:scripts/pc_eval_build_m.py`
- block 30: `owned:scripts/pc_eval_video.py`
- block 31: `ext:attention_memory/memory_attention.py:AttentionConfig`
- block 32: `ext:attention_memory/memory_attention.py:MemoryAttention`
- block 33: `ext:attention_memory/provisional_seeds.py:provisional_pop_is_flood`
- block 34: `ext:channels_placemap/continuity.py:build_channel_geometries`
- block 35: `ext:channels_placemap/placemap.py:build_place_map`
- block 36: `ext:channels_placemap/placemap_readouts.py:_sig_family`
- block 37: `ext:channels_placemap/placemap_readouts.py:smoothed_grey_grad`
- block 38: `ext:channels_placemap/placemap_v2_precompute.py:OBJECT_CORE_FRAC`
- block 39: `ext:channels_placemap/placemap_v2_precompute.py:PLACE_MIN`
- block 40: `ext:channels_placemap/placemap_v2_precompute.py:RING_RADII`
- block 41: `ext:channels_placemap/placemap_v2_precompute.py:SECTOR_CENTERS`
- block 42: `ext:channels_placemap/placemap_v2_precompute.py:_rgb_to_lab`
- block 43: `ext:channels_placemap/placemap_v2_precompute.py:_view_precompute`
- block 44: `ext:consensus/consensus.py:CAUSE_COLOUR_ONLY`
- block 45: `ext:consensus/consensus.py:CAUSE_LUMINANCE_ONLY`
- block 46: `ext:consensus/consensus.py:CAUSE_MOTION_ONLY`
- block 47: `ext:consensus/consensus.py:CAUSE_MULTI`
- block 48: `ext:consensus/consensus.py:CAUSE_TEXTURE_ONLY`
- block 49: `ext:consensus/consensus.py:cause_summary`
- block 50: `ext:consensus/consensus.py:compute_boundary_layers`
- block 51: `ext:contracts/_text.py:INTERIOR_DS_PCTILE`
- block 52: `ext:contracts/contracts.py:CHANNELS`
- block 53: `ext:contracts/contracts.py:Place`
- block 54: `ext:contracts/contracts.py:PlaceMap`
- block 55: `ext:contracts/contracts.py:PlaceReadouts`
- block 56: `ext:contracts/contracts.py:READOUT_DIMS_V1`
- block 57: `ext:contracts/digests.py:settings_digest`
- block 58: `ext:contracts/digests.py:source_digest`
- block 59: `ext:contracts/m70_digests.py:m70_code_digest`
- block 60: `ext:enclosure/enclosure.py:_diffuse_enclosure`
- block 61: `ext:enclosure/enclosure.py:_enclosure_map`
- block 62: `ext:figure/figure.py:FigureConfig`
- block 63: `ext:figure/figure.py:SeedFilterConfig`
- block 64: `ext:figure/figure.py:TemporalFigurePersistence`
- block 65: `ext:figure/figure.py:border_appearance_modes`
- block 66: `ext:figure/figure.py:build_figure`
- block 67: `ext:figure/figure.py:clip_seed_stamp`
- block 68: `ext:figure/figure.py:filter_seed_points`
- block 69: `ext:figure/figure.py:lab_gate_trim`
- block 70: `ext:figure/figure.py:mask_bbox`
- block 71: `ext:figure/figure.py:place_capture_rate`
- block 72: `ext:figure/figure.py:rasterize_depth_order`
- block 73: `ext:figure/figure.py:resolve_store_mask`
- block 74: `ext:figure/figure.py:seeds_from_points`
- block 75: `ext:figure/figure.py:strong_typed_wall`
- block 76: `ext:fixed_features/filters.py:linear_grey`
- block 77: `ext:geometry_3d/camera_adapter.py:CameraTable`
- block 78: `ext:geometry_3d/camera_adapter.py:build_frame_graph`
- block 79: `ext:geometry_3d/camera_adapter.py:normalize_scale`
- block 80: `ext:motion_ego_rigidity/accumulate.py:Evidence`
- block 81: `ext:motion_ego_rigidity/deform.py:DeformGraph`
- block 82: `ext:motion_ego_rigidity/deform.py:fit_similarity_2d`
- block 83: `ext:motion_ego_rigidity/dorsal.py:Flow`
- block 84: `ext:motion_ego_rigidity/dorsal.py:GlobalMotion`
- block 85: `ext:motion_ego_rigidity/dorsal.py:MotionField`
- block 86: `ext:motion_ego_rigidity/dorsal.py:motion_parallax_order`
- block 87: `ext:motion_ego_rigidity/dorsal.py:tracked`
- block 88: `ext:motion_ego_rigidity/ego.py:EgoRegime`
- block 89: `ext:motion_ego_rigidity/ego.py:classify_ego_regime`
- block 90: `ext:motion_ego_rigidity/fg_split.py:_spread_cells`
- block 91: `ext:motion_ego_rigidity/fg_split.py:split_bg_fg`
- block 92: `ext:orchestrator/runner.py:Stage1Runner`
- block 93: `ext:orchestrator/runner.py:build_tracked_map`
- block 94: `ext:similarity_scoring/calibration.py:fit_evidence`
- block 95: `ext:similarity_scoring/correspondence.py:NoCorrespondence`
- block 96: `ext:similarity_scoring/correspondence.py:match_pair`
- block 97: `ext:similarity_scoring/pipeline.py:StoredObject`
- block 98: `ext:similarity_scoring/query_weighting.py:query_weights`
- block 99: `ext:similarity_scoring/recognition.py:ViewGraph`
- block 100: `ext:similarity_scoring/retrieval.py:STAGE1_CUTOFF`
- block 101: `caller:attention_memory/attention_wiring.py:31`
- block 102: `caller:attention_memory/attention_wiring.py:81`
- block 103: `__PINS__`

### `diagnostics_eval/__init__.py:1-0`

```python

```

### `diagnostics_eval/diagnostics.py:1-168`

```python
"""Measurement-only diagnostics for Percept6 / M70.

Measure Stage-1 recall and spatial residuals after affine alignment.
No changes to retrieval, matching, or evidence.
"""
from __future__ import annotations

from math import cos, sin

import numpy as np

from similarity_scoring.retrieval import STAGE1_CUTOFF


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

### `diagnostics_eval/evaluation.py:1-664`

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

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import channels_placemap.placemap as PM
import similarity_scoring.retrieval as RT
import similarity_scoring.variable_similarity as VS
from channels_placemap.placemap_v2_precompute import PLACE_MIN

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
    from similarity_scoring.recognition import ViewGraph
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

### `docs/tensor_frame_eval_harness.py:1-133`

```python
"""Upgrade #3 harness v3: argv synthetic|video. Sub-pixel transforms,
position-match jumps + readout-NN TPR. dphi for rot25 = -25deg (cv2).
[Commit H note] the "tensor"/"tensor_pol" modes were removed when the
candidate was dropped (Upgrade #3), so this script now runs the radial
mode only unless the wiring is restored from commit 168efea^.
[Post-H fixup] docstring close repaired (a premature triple-quote
from the H-note insertion made lines 1-6 a SyntaxError); one valid
docstring now.
"""
import math, os, sys, tempfile
os.environ.setdefault("PERCEPT_GRAPH_CACHE", "/tmp/u3_cache")
import cv2
import numpy as np
sys.path.insert(0, "/home/user/Percept6")
from channels_placemap.placemap import build_place_map
import contracts.contracts as CT

TMP = os.environ.get("U3_TMP", tempfile.mkdtemp(prefix="u3c_"))
def build(img, view, mode):
    p = os.path.join(TMP, f"{view}_{mode}.png")
    if not os.path.exists(p):
        cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return build_place_map(p, view_id=view, object_id="o", frame_mode=mode)

def scene(seed):
    rng = np.random.default_rng(seed)
    img = np.full((240, 240, 3), 205, np.uint8)
    yy, xx = np.mgrid[0:240, 0:240]
    for _ in range(14):
        cx, cy = rng.uniform(30, 210, 2); rx, ry = rng.uniform(8, 34, 2)
        th = rng.uniform(0, math.pi)
        u = np.cos(th)*(xx-cx) + np.sin(th)*(yy-cy)
        v = -np.sin(th)*(xx-cx) + np.cos(th)*(yy-cy)
        img[(u/rx)**2 + (v/ry)**2 <= 1.0] = rng.integers(30, 200, 3)
    for _ in range(10):
        x0, y0 = rng.integers(10, 220, 2)
        img[y0:y0+3, x0:x0+rng.integers(8, 40)] = rng.integers(0, 255)
    return img

def wrap(d): return (d + math.pi) % (2*math.pi) - math.pi

def scaled_vec(r):
    out = []
    for ch, attr in (("BOUNDARY","boundary"), ("COLOUR","colour"),
                     ("SURFACE","surface"), ("STRUCTURE","structure")):
        v = np.asarray(getattr(r, attr), float)
        s = np.array(CT.READOUT_SCALES[ch][:len(v)])
        out.append(v / np.maximum(s, 1e-9))
    return np.concatenate(out)

def evaluate(pa, pb, tf_xy, dphi, tol):
    B = np.array([p.anchor for p in pb.places])
    VB = np.array([scaled_vec(r) for r in pb.readouts])
    devs, hits, tot = [], 0, 0
    for i, p in enumerate(pa.places):
        q = np.array(tf_xy(*p.anchor))
        d = np.hypot(B[:,0]-q[0], B[:,1]-q[1])
        k = int(np.argmin(d))
        if d[k] > tol: continue
        tot += 1
        devs.append(abs(wrap(pb.places[k].frame_angle - p.frame_angle - dphi)))
        va = scaled_vec(pa.readouts[i])
        j = int(np.argmin(np.sum((VB - va)**2, axis=1)))
        hits += int(j == k)
    if not tot: return None
    return tot, float(np.mean([x > math.radians(45) for x in devs])), hits/tot

MODES = ["radial", "tensor", "tensor_pol"]
if sys.argv[1] == "synthetic":
    H = W = 240
    def tf_subpix(im):
        M = np.float32([[1,0,2.3],[0,1,-1.7]])
        return cv2.warpAffine(im, M, (W,H), borderValue=(205,205,205))
    def tf_rot25(im):
        M = cv2.getRotationMatrix2D((W/2,H/2), 25, 1.0)
        return cv2.warpAffine(im, M, (W,H), borderValue=(205,205,205))
    c, s = math.cos(math.radians(25)), math.sin(math.radians(25))
    #: [Commit H correction] cv2.getRotationMatrix2D(+25deg) moves points
    #: by -25deg in atan2(dy,dx) image convention (verified by probe:
    #: (80,50)->(77,37) about (50,50)).  The original harness paired
    #: R(+25) tf_xy with dphi=+25 (self-consistent but mirrored vs cv2,
    #: so rot25 position matches were spurious).  Correct transform:
    #: R(-25) offsets, dphi=-25deg.
    TRANSFORMS = [
        ("subpix", tf_subpix, lambda x,y: (x+2.3, y-1.7), 0.0),
        ("rot25", tf_rot25, lambda x,y: (c*(x-W/2)+s*(y-H/2)+W/2, -s*(x-W/2)+c*(y-H/2)+H/2), -math.radians(25)),
        ("invert", lambda im: 255-im, lambda x,y: (x,y), 0.0),
    ]
    agg = {}
    for seed in (1, 2, 3):
        img = scene(seed)
        bases = {m: build(img, "a", m) for m in MODES}
        for tname, timg, txy, dphi in TRANSFORMS:
            img2 = timg(img)
            for mode in MODES:
                try:
                    pb = build(img2, "b", mode)
                except Exception as e:
                    print("FAIL", seed, tname, mode, type(e).__name__, str(e)[:70], flush=True); continue
                r = evaluate(bases[mode], pb, txy, dphi, tol=4.0)
                if r:
                    a = agg.setdefault((tname, mode), [0, 0.0, 0.0])
                    a[0] += r[0]; a[1] += r[1]*r[0]; a[2] += r[2]*r[0]
                    print(f"s{seed} {tname:7s} {mode:11s} n={r[0]:4d} jumps={r[1]:.3f} TPR={r[2]:.3f}", flush=True)
    print("\n=== AGG synthetic ===")
    for tname, *_ in TRANSFORMS:
        s_ = f"{tname:8s}"
        for mode in MODES:
            n, jw, tw = agg.get((tname, mode), [0,0,0])
            s_ += f" | {mode}: n={n} jumps={jw/max(n,1):.3f} TPR={tw/max(n,1):.3f}"
        print(s_)
else:
    cap = cv2.VideoCapture("/home/user/Percept6/cat1.mov")
    frames = []
    while len(frames) < 7:
        ok, fr = cap.read()
        if not ok: break
        fr = cv2.resize(fr, (480, 270))
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    print(f"video frames: {len(frames)}", flush=True)
    for mode in MODES:
        pms = []
        for i, fr in enumerate(frames):
            try: pms.append(build(fr, f"v{i}", mode))
            except Exception as e:
                print("VFAIL", mode, i, type(e).__name__, str(e)[:60], flush=True); pms.append(None)
        n = jw = tw = 0
        for i in range(len(pms)-1):
            if pms[i] is None or pms[i+1] is None: continue
            r = evaluate(pms[i], pms[i+1], lambda x,y: (x,y), 0.0, tol=12.0)
            if r: n += r[0]; jw += r[1]*r[0]; tw += r[2]*r[0]
        print(f"{mode:11s} n={n} jumps={jw/max(n,1):.3f} TPR={tw/max(n,1):.3f}", flush=True)

```

### `scripts/analyze_2_5b_phaseE.py:1-574`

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
import learned_atoms.fit_artifacts as FA
import learned_atoms.v3_basis as V3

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


def _bc_ratio(vec, mask):
    """Contrast-normalized magnitude ratio (inner-outer)/(inner+outer)
    for one BOUNDARY-collapsed endpoint; None unless both rings are
    valid and the magnitude sum is positive."""
    if not (mask[0] and mask[1]):
        return None
    mi, mo = float(vec[0]), float(vec[1])
    den = mi + mo
    if den <= 0.0:
        return None
    return (mi - mo) / den


def _bc_metrics(pos, pos_rec, neg, neg_rec, rng):
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    base = {"n_pos": int(len(pos)), "n_neg": int(len(neg))}
    if not len(pos) or not len(neg):
        return base
    thr = float(np.quantile(neg, 0.01))
    thr_ex, tpr_ex, fpr_ex, max_fp = exact_budget_stats(pos, neg)
    base.update({
        "thr_at_1pct_fpr": thr,
        "tpr_at_1pct_fpr": float((pos < thr).mean()),
        "fpr_at_1pct_fpr": float((neg < thr).mean()),
        "tpr_exact_budget": tpr_ex,
        "fpr_exact_budget": fpr_ex,
        "fp_budget": int(max_fp),
        "tpr_cluster_boot95_option_b": boot_tpr_option_b(
            pos, pos_rec, neg, neg_rec, rng),
    })
    return base


def _boundary_collapsed_diagnostic(artifact, bc_cap, out, rng):
    """[3.3(c)] BOUNDARY-collapsed on DEV (test secondary): baseline
    vs (a) contrast-normalized magnitude-ratio dim added vs
    (b) abstain when both endpoints' mags sit below the trace floor.
    Read-only over captured endpoint blocks; v3_basis untouched."""
    form = "BOUNDARY-collapsed"
    spread = tuple(artifact.global_spread[form])
    tdim = float(artifact.kernel_temperature[form])
    min_dims = int(artifact.min_dims[form])
    fitted = artifact.curves_raw.get(form) is not None
    trace_floor = float(V3.TRACE_FLOOR)
    # FIT ratio spread, mirroring compute_globals (valid blocks only,
    # ddof=1 std with the relative floor).
    rats = []
    for lab in ("pos", "neg"):
        for row in bc_cap["fit"][lab]:
            for vec, msk, okk in ((row[1], row[2], row[3]),
                                  (row[4], row[5], row[6])):
                if okk:
                    r = _bc_ratio(vec, msk)
                    if r is not None:
                        rats.append(r)
    rats = np.asarray(rats, float)
    if len(rats) > 1:
        g3 = max(float(rats.std(ddof=1)),
                 FA.SPREAD_FLOOR_REL * (1.0 + abs(float(rats.mean()))),
                 1e-12)
    else:
        g3 = 1.0

    def dist_a(row):
        _rec, va, ma, _oka, vb, mb, _okb, _d = row
        dz2 = []
        for j in (0, 1):
            if ma[j] and mb[j]:
                dz2.append(((float(va[j]) - float(vb[j])) / spread[j]) ** 2)
        ra, rb = _bc_ratio(va, ma), _bc_ratio(vb, mb)
        if ra is not None and rb is not None:
            dz2.append(((ra - rb) / g3) ** 2)
        if len(dz2) < min_dims:
            return None
        return FA.kernel_distance(dz2, tdim)

    def dimless(vec, msk):
        vals = [float(vec[j]) for j in (0, 1) if msk[j]]
        return bool(vals) and all(v < trace_floor for v in vals)

    result = {
        "form": form,
        "trace_floor": trace_floor,
        "spread_baseline": [float(v) for v in spread],
        "kernel_temperature": tdim,
        "min_dims": min_dims,
        "curve_fitted": bool(fitted),
        "ratio_spread_g3_from_fit": g3,
        "n_fit_ratio_blocks": int(len(rats)),
        "option_a_def": ("3rd dim r=(mag_in-mag_out)/(mag_in+mag_out) per "
                         "endpoint (both rings valid, sum>0), dz2 term "
                         "((ra-rb)/g3)^2 with g3 the FIT std; kernel "
                         "temperature unchanged"),
        "option_b_def": ("abstain pair iff BOTH endpoints have all valid "
                         "ring mags < TRACE_FLOOR (pair rule, mirroring "
                         "the achromatic-pair abstention); either-side "
                         "counts reported for context"),
        "splits": {},
    }
    for split in ("dev", "test"):
        pos_rows = [r for r in bc_cap[split]["pos"]
                    if r[7] is not None and fitted]
        neg_rows = [r for r in bc_cap[split]["neg"]
                    if r[7] is not None and fitted]
        prod = out["forms"][split][form]
        chk = None
        if pos_rows and "tpr" in prod:
            chk = bool(abs(float(np.mean(
                [r[7] < prod["thr_at_1pct_fpr"] for r in pos_rows]))
                - prod["tpr"]) < 1e-12)
        a_pos = [(r[0], dist_a(r)) for r in pos_rows]
        a_neg = [(r[0], dist_a(r)) for r in neg_rows]
        a_pos = [(c, d) for c, d in a_pos if d is not None]
        a_neg = [(c, d) for c, d in a_neg if d is not None]
        b_pos = [r for r in pos_rows
                 if not (dimless(r[1], r[2]) and dimless(r[4], r[5]))]
        b_neg = [r for r in neg_rows
                 if not (dimless(r[1], r[2]) and dimless(r[4], r[5]))]
        mags = []
        for lab in ("pos", "neg"):
            for r in bc_cap[split][lab]:
                for vec, msk, okk in ((r[1], r[2], r[3]), (r[4], r[5], r[6])):
                    if okk:
                        mags += [float(vec[j]) for j in (0, 1) if msk[j]]
        mags = np.asarray(mags, float)
        attempted_pos = len(bc_cap[split]["pos"])
        attempted_neg = len(bc_cap[split]["neg"])
        result["splits"][split] = {
            "baseline_reproduces_production_tpr": chk,
            "baseline": _bc_metrics([r[7] for r in pos_rows],
                                    [r[0] for r in pos_rows],
                                    [r[7] for r in neg_rows],
                                    [r[0] for r in neg_rows], rng),
            "option_a_ratio_dim": _bc_metrics(
                [d for _c, d in a_pos], [c for c, _d in a_pos],
                [d for _c, d in a_neg], [c for c, _d in a_neg], rng),
            "option_a_dropped_pos": len(pos_rows) - len(a_pos),
            "option_a_dropped_neg": len(neg_rows) - len(a_neg),
            "option_b_trace_floor_abstain": _bc_metrics(
                [r[7] for r in b_pos],
                [r[0] for r in b_pos],
                [r[7] for r in b_neg],
                [r[0] for r in b_neg], rng),
            "option_b_abstained_pos": len(pos_rows) - len(b_pos),
            "option_b_abstained_neg": len(neg_rows) - len(b_neg),
            "option_b_either_side_pos": int(sum(
                1 for r in pos_rows
                if dimless(r[1], r[2]) or dimless(r[4], r[5]))),
            "option_b_either_side_neg": int(sum(
                1 for r in neg_rows
                if dimless(r[1], r[2]) or dimless(r[4], r[5]))),
            "attempted_collapsed_pairs": {"pos": attempted_pos,
                                          "neg": attempted_neg},
            "coverage_vs_attempted_baseline_pos":
                (len(pos_rows) / attempted_pos) if attempted_pos else None,
            "coverage_vs_attempted_option_b_pos":
                (len(b_pos) / attempted_pos) if attempted_pos else None,
            "coverage_vs_attempted_option_b_neg":
                (len(b_neg) / attempted_neg) if attempted_neg else None,
            "mag_quantiles_valid_blocks":
                ({str(q): float(np.quantile(mags, q))
                  for q in (0.01, 0.05, 0.25, 0.5)} if len(mags) else {}),
            "frac_valid_mags_below_trace_floor":
                float((mags < trace_floor).mean()) if len(mags) else None,
        }
    return result


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boundary-diagnostic", action="store_true",
                    help="[3.3(c)] BOUNDARY-collapsed baseline vs "
                         "option-(a) ratio-dim vs option-(b) trace-floor "
                         "abstain diagnostic on DEV (read-only; does not "
                         "mutate v3_basis or summary defaults)")
    args = ap.parse_args(argv)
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
    # [3.3(c)] BOUNDARY-collapsed block captures (diagnostic only).
    bc_cap = {sp: {"pos": [], "neg": []} for sp in ("dev", "test", "fit")}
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
                    if form == "BOUNDARY-collapsed":
                        ba, bb = fa[form], fb[form]
                        bc_cap[split]["pos"].append(
                            (f"{stem}:{i}", tuple(ba.vec), tuple(ba.valid_mask),
                             ba.valid, tuple(bb.vec), tuple(bb.valid_mask),
                             bb.valid, d))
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
                        if form2 == "BOUNDARY-collapsed":
                            ba2, bb2 = fa2[form2], fb2[form2]
                            bc_cap[split]["neg"].append(
                                (f"{stem}:{i}", tuple(ba2.vec),
                                 tuple(ba2.valid_mask), ba2.valid,
                                 tuple(bb2.vec), tuple(bb2.valid_mask),
                                 bb2.valid, d2))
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

    if args.boundary_diagnostic:
        out["boundary_collapsed_diagnostic"] = _boundary_collapsed_diagnostic(
            artifact, bc_cap, out, boot_rng)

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
    if args.boundary_diagnostic:
        print("== BOUNDARY-collapsed baseline vs (a) ratio-dim vs "
              "(b) trace-floor abstain ==")
        print(json.dumps(out["boundary_collapsed_diagnostic"], indent=1))


if __name__ == "__main__":
    main()

```

### `scripts/bench_atoms_latency.py:1-208`

```python
#!/usr/bin/env python3
"""[Part 4] Learned Atoms latency benchmark (scripts-only).

Single-thread CPU benchmark of the production comparison path -
v3 form extraction + coarse vocabulary assignment + masked
mixture comparison - at short sides 128px and 512px.  No LK
tracking anywhere (extraction is per-frame detection, outside
pytest).  Reports mean/p50 ms per component per frame plus
per-anchor / per-pair costs, the named CPU, and whether the
per-frame (extract+assign+compare) total meets the Part 4
budgets (<= 33 ms @ 128px, <= 100 ms @ 512px).  Numbers are
measured, never aspirational.

Usage:
    python scripts/bench_atoms_latency.py --video cat1.mov \
        --fit atoms_mining/atoms_fit_full.json --frames 10
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # scripts-only
cv2.setNumThreads(1)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import learned_atoms.detector as detector
import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.vocab as VO
import learned_atoms.v3_basis as V3
from channels_placemap.placemap_readouts import smoothed_grey_grad

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
TARGETS_MS = {128: 33.0, 512: 100.0}


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine() or "unknown"


def _resize_short(frame_bgr, short_side):
    h, w = frame_bgr.shape[:2]
    s = float(short_side) / float(min(h, w))
    if abs(s - 1.0) < 1e-9:
        return frame_bgr
    return cv2.resize(frame_bgr, (int(round(w * s)), int(round(h * s))),
                      interpolation=cv2.INTER_AREA)


def _summ(xs):
    return {"mean_ms": round(float(statistics.mean(xs)), 3) if xs else None,
            "p50_ms": round(float(np.percentile(xs, 50)), 3) if xs else None,
            "n": len(xs)}


def bench_size(video, fit, vocab, metric, short_side, n_frames,
               anchors_per_tier, max_pairs):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("cannot open video %r" % video)
    t_detect, t_extract, t_assign, t_compare = [], [], [], []
    n_anchors = n_pairs = n_scored = 0
    prev = None  # tier radius -> list of (xy, forms)
    used = 0
    try:
        while used < int(n_frames):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            used += 1
            frame = _resize_short(frame_bgr, short_side)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            grey_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            t0 = time.perf_counter()
            by_tier = detector.detect_by_tier(grey_u8)
            t_detect.append((time.perf_counter() - t0) * 1e3)

            radii = sorted(by_tier, reverse=True)
            cur = {}
            for r in radii:
                grey_sm = smoothed_grey_grad(rgb, r)[0]
                ms = V3.MultiScaleV3(grey_sm, rgb)
                lst = []
                for det in by_tier[r][: int(anchors_per_tier)]:
                    lst.append(((det.x, det.y), ms.forms((det.x, det.y), r)))
                cur[float(r)] = lst
            t_extract.append((time.perf_counter() - t0) * 1e3
                             - t_detect[-1])
            n_anchors += sum(len(v) for v in cur.values())

            # coarse assignment over every extracted anchor/form
            t0 = time.perf_counter()
            if vocab is not None:
                for lst in cur.values():
                    for _xy, forms in lst:
                        for f in FA.FORMS:
                            vocab.assign(forms[f], f, VO.LEVEL_COARSE)
            t_assign.append((time.perf_counter() - t0) * 1e3)

            # nearest-anchor consecutive-frame comparisons (coarse)
            t0 = time.perf_counter()
            scored_here = 0
            if prev is not None:
                made = 0
                for r, lst in cur.items():
                    prev_list = prev.get(r, [])
                    if not prev_list or made >= int(max_pairs):
                        continue
                    parr = np.array([xy for xy, _f in prev_list])
                    for xy, forms in lst:
                        if made >= int(max_pairs):
                            break
                        d = np.hypot(parr[:, 0] - xy[0], parr[:, 1] - xy[1])
                        j = int(np.argmin(d))
                        if float(d[j]) > 2.0 * r:
                            continue
                        made += 1
                        n_pairs += 1
                        for ch in CHANNELS:
                            res = metric.compare(
                                ch, prev_list[j][1], forms, ME.MODE_COARSE)
                            if res is not None and res.llr is not None:
                                scored_here += 1
            t_compare.append((time.perf_counter() - t0) * 1e3)
            n_scored += scored_here
            prev = cur
    finally:
        cap.release()

    def per(xs, denom):
        return round(float(statistics.mean(xs)) / denom, 4) \
            if xs and denom else None

    total = [(a + b + c) for a, b, c in
             zip(t_extract, t_assign, t_compare)]
    return {
        "short_side": int(short_side), "frames": used,
        "anchors": n_anchors, "pairs": n_pairs,
        "channel_scores_nonabstain": n_scored,
        "detect": _summ(t_detect),
        "extract": _summ(t_extract),
        "coarse_assign": _summ(t_assign),
        "compare": _summ(t_compare),
        "extract_assign_compare_total": _summ(total),
        "per_anchor_extract_assign_ms": per(
            [a + b for a, b in zip(t_extract, t_assign)],
            max(1, n_anchors // max(1, used))),
        "per_pair_compare_ms": per(t_compare, max(1, n_pairs // max(1, used - 1))) if used > 1 else None,
        "target_ms": TARGETS_MS.get(int(short_side)),
        "meets_target": (bool(total)
                         and float(statistics.mean(total))
                         <= TARGETS_MS.get(int(short_side), float("inf"))),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="cat1.mov")
    ap.add_argument("--fit", default="atoms_mining/atoms_fit_full.json")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--anchors-per-tier", type=int, default=60)
    ap.add_argument("--max-pairs-per-frame", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    fit = FA.AtomsFit.load(args.fit)
    vocab = VO.HierarchicalVocab.from_dict(fit.vocab) if fit.vocab else None
    metric = ME.MixtureMetric(fit, vocab=vocab)
    report = {
        "video": args.video, "fit": args.fit,
        "basis_version": fit.basis_version,
        "cpu": platform.processor() or _cpu_name(),
        "cpu_count": os.cpu_count(),
        "opencv_threads": 1,
        "anchors_per_tier_cap": int(args.anchors_per_tier),
        "sizes": {},
    }
    for short_side in (128, 512):
        report["sizes"][str(short_side)] = bench_size(
            args.video, fit, vocab, metric, short_side, args.frames,
            args.anchors_per_tier, args.max_pairs_per_frame)
    print(json.dumps(report, indent=1, sort_keys=True))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1,
                                             sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```
