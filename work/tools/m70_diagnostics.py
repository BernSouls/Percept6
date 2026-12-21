"""Measurement-only diagnostics for Percept6 / M70.

Measure Stage-1 recall and spatial residuals after affine alignment.
No changes to retrieval, matching, or evidence.
"""
from __future__ import annotations

from math import cos, sin

import numpy as np

try:
    from matching.m70.retrieval import STAGE1_CUTOFF
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.retrieval'):
        raise
    STAGE1_CUTOFF = 64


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
