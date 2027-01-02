### `similarity_scoring/correspondence_refine.py:1-825`

```python
"""Alignment refinement incl. assignment stage (extracted Step 4).

Verbatim move: anisotropic params, robust affine fits, feature/
agreement matrices, pair topology and _refine (whose final stage
is the Hungarian dustbin assignment). Zero behaviour change."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import similarity_scoring.variable_similarity as VS
import similarity_scoring.query_weighting as QW
from channels_placemap.placemap import _in_region
from channels_placemap.continuity import KIND_FAMILY, _normed, _wrap, _wrap_signed_pi, W_MIN, dim_agreement, geometry_only_weight, kind_affinity
from contracts.contracts import CHANNELS, KERNEL_MODE, KERNEL_MODES, READOUT_TEMPERATURE, ChannelGeometry, GeometryEdge, PlaceMap, SharedAlignment
from similarity_scoring.correspondence_proposals import TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND
from similarity_scoring.correspondence_proposals import _warp
from similarity_scoring.correspondence_assign import _pose_ratio, _typed_indexes, _typed_target_indexes
from similarity_scoring.correspondence_score import _edge_agreement
def _aniso_params(meta):
    """[L11] Validate one anisotropy side-car tuple
    ``(theta, var_across, var_along, dim)`` (``theta`` = NORMAL
    angle; ``n = (cos, sin)``, ``t = (-sin, cos)``).  Returns
    ``((nx, ny), (tx, ty), ratio)`` or None (isotropic fallback:
    missing/malformed, non-finite or negative variance, ``dim``
    not in (1, 2)).  ``ratio = 1/sqrt(10)`` for dim 1, else
    ``clip(sqrt(var_across / max(eps, var_along)), 1/sqrt(10), 1.0)``
    -- the lower clamp matches the dim-1 ratio so a degenerate
    ``var_across = 0`` corner cannot claim a 1000x discount; the
    same law as ``p6ext.deform._aniso_params`` (kept local so
    this layer never imports the runner stack)."""
    if meta is None:
        return None
    try:
        theta, var_across, var_along, dim = meta
    except (TypeError, ValueError):
        return None
    if isinstance(dim, bool) or dim not in (1, 2):
        return None
    # [Audit] bools are ints: float(True) == 1.0 would pass the
    # finite/variance guards below as a degenerate angle of 1
    # (same guard as p6ext.memory_attention/deform _aniso_params).
    if isinstance(theta, bool) or isinstance(var_across, bool) \
            or isinstance(var_along, bool):
        return None
    try:
        theta = float(theta)
        var_across = float(var_across)
        var_along = float(var_along)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(theta) and math.isfinite(var_across)
            and math.isfinite(var_along)):
        return None
    if var_across < 0.0 or var_along < 0.0:
        return None
    if dim == 1:
        ratio = 1.0 / math.sqrt(10.0)
    else:
        ratio = min(1.0, max(1.0 / math.sqrt(10.0), math.sqrt(
            var_across / max(1e-12, var_along))))
    c, s = math.cos(theta), math.sin(theta)
    return ((c, s), (-s, c), ratio)


def _aniso_d_tilde(delta, meta):
    """[L11] Anisotropic displacement magnitude in PIXEL units for
    one displacement vector ``delta``: ``sqrt(d_n^2 + (ratio*d_t)^2)``
    with ``d_n``/``d_t`` the projections on the keypoint's
    (normal, tangent) axes.  NO sigma normalisation anywhere: a
    huge ``var_across`` must not shrink a real displacement toward
    zero.  Rows without valid metadata keep the Euclidean length.
    """
    delta = np.asarray(delta, dtype=np.float64)
    prm = _aniso_params(meta)
    if prm is None:
        return float(np.linalg.norm(delta))
    (nx, ny), (tx, ty), ratio = prm
    dn = float(delta[0]) * nx + float(delta[1]) * ny
    dt = float(delta[0]) * tx + float(delta[1]) * ty
    return float(math.sqrt(dn * dn + (ratio * dt) ** 2))


def _aligned_kp_meta(kp_meta_a, ids_a):
    """[L11] Normalise ``kp_meta_a`` to a per-row list aligned with
    ``pm_a`` places: a sequence is taken row-aligned (padded with
    None); a mapping is looked up by place id.  Anything else (or a
    length-0 input) yields all-None rows -- every row then keeps
    its Euclidean distance."""
    n = len(ids_a)
    if kp_meta_a is None:
        return [None] * n
    if isinstance(kp_meta_a, Mapping):
        out = []
        for pid in ids_a:
            try:
                out.append(kp_meta_a.get(pid))
            except Exception:
                out.append(None)
        return out
    try:
        seq = list(kp_meta_a)
    except TypeError:
        return [None] * n
    return (seq + [None] * n)[:n]


def _affine_within_bounds(A: np.ndarray) -> bool:
    """[v2 / section 4.6] reject degenerate/skewed affine steps.

    cond(A) = smax/smin <= MAX_AFFINE_COND and the symmetric-stretch shear
    angle atan(|P01| / sqrt(P00 P11)) <= MAX_SHEAR_DEG (P = sqrt(A^T A)).
    """
    sv = np.linalg.svd(A, compute_uv=False)
    smin, smax = float(sv.min()), float(sv.max())
    if not math.isfinite(smax) or smin <= 1e-9 or smax / smin > MAX_AFFINE_COND:
        return False
    U, S, Vt = np.linalg.svd(A)
    P = Vt.T @ (S[:, None] * Vt)
    denom = math.sqrt(max(float(P[0, 0]) * float(P[1, 1]), 1e-18))
    shear = math.degrees(math.atan(abs(float(P[0, 1])) / denom))
    return shear <= MAX_SHEAR_DEG


def _robust_affine(X: np.ndarray, Y: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Row-wise Huber IRLS affine fit: [x, y, 1] -> [x', y'].

    Starts from the plain least-squares fit, then downweights outlier pairs
    (Huber psi with MAD scale) for IRLS_ITERS iterations.  Deterministic;
    falls back to the plain LS fit when weights collapse or non-finite.
    """
    sol, *_ = np.linalg.lstsq(X, Y, rcond=None)
    A = sol[:2, :].T
    t = sol[2, :]
    n = len(X)
    if n <= 3:
        return A, t
    for _ in range(max(int(IRLS_ITERS), 0)):
        pred = X @ sol
        res = np.linalg.norm(pred - Y, axis=1)
        med = float(np.median(res))
        scale = max(1.4826 * med, 1e-9)
        u = res / scale
        w = np.where(u <= IRLS_DELTA, 1.0, IRLS_DELTA / np.maximum(u, 1e-12))
        sw = np.sqrt(w)[:, None]
        try:
            sol2, *_ = np.linalg.lstsq(X * sw, Y * sw, rcond=None)
        except np.linalg.LinAlgError:                  # pragma: no cover
            break
        if not np.isfinite(sol2).all():
            break
        sol = sol2
        A = sol[:2, :].T
        t = sol[2, :]
    return A, t


def _agreement_matrices(za, zb, kernel_mode: str = KERNEL_MODE,
                        temperatures: Optional[Mapping[str, float]] = None,
                        col_abst_a: Optional[np.ndarray] = None,
                        col_abst_b: Optional[np.ndarray] = None):
    """Vectorized channel matrices, feature matrix and vote matrix.

    Uses NumPy broadcasting over the feature dimension (no per-dimension
    Python loop) and preserves both kernel semantics exactly:
      * per_dim: channel = mean_d exp(-dz^2 / T); feature = mean_ch channel;
        vote = geometric mean of the four channel agreements (1e-6 floor).
      * legacy: channel = exp(-mean_d dz^2 / T); feature = mean_ch channel;
        vote = exp(-mean_ch mean_d dz^2 / T).

    [Build F3b] ``col_abst_a`` / ``col_abst_b`` are OPTIONAL RAW v2 COLOUR
    abstention masks (``colour[7] > 0.5`` on the un-normalized readouts --
    never inferred from normalized ``za["COLOUR"][:, 7]``; see F3 #2).
    For any pair (i, j) touching an abstained row,
    ``ch_mats[COLOUR, i, j]`` is NaN and ``feat_mat`` / ``comb_mat`` are
    computed over the remaining valid channels only.  With no masks the
    matrices are bit-identical to the pre-F3b computation.
    """
    chans = tuple(CHANNELS)
    first = chans[0]
    n_a = int(za[first].shape[0])
    n_b = int(zb[first].shape[0])
    ch_mats = np.zeros((len(chans), n_a, n_b), dtype=np.float64)
    if n_a == 0 or n_b == 0:
        z = np.zeros((n_a, n_b), dtype=np.float64)
        return ch_mats, z, z.copy()
    # [Audit] version is resolved unconditionally: the COLOUR v2
    # metadata dims [6, 7] (conf/abstain) are excluded from the
    # agreement math below even when temperatures are passed in.
    try:
        _ver = CT.descriptor_version_for_dims(
            {ch: int(np.asarray(za[ch]).shape[1]) for ch in chans})
    except (ValueError, KeyError):
        _ver = "v1"
    if temperatures is None:
        try:
            temps = CT.readout_temperature_for(_ver)
        except (ValueError, KeyError):
            temps = READOUT_TEMPERATURE
    else:
        temps = temperatures
    _has_mask = (col_abst_a is not None or col_abst_b is not None)
    _col_ci = chans.index("COLOUR") if "COLOUR" in chans else -1
    _pair_abst = None
    if _has_mask and _col_ci >= 0:
        _aa = (np.zeros(n_a, dtype=bool) if col_abst_a is None
               else np.asarray(col_abst_a, dtype=bool))
        _bb = (np.zeros(n_b, dtype=bool) if col_abst_b is None
               else np.asarray(col_abst_b, dtype=bool))
        _pair_abst = _aa[:, None] | _bb[None, :]
    legacy_q_sum = (np.zeros((n_a, n_b), dtype=np.float64)
                    if kernel_mode == "legacy" and _pair_abst is None
                    else None)
    legacy_qs = [] if (kernel_mode == "legacy"
                       and _pair_abst is not None) else None
    for ci, ch in enumerate(chans):
        a = np.asarray(za[ch], dtype=np.float64)
        b = np.asarray(zb[ch], dtype=np.float64)
        #: [Part 2C-IND / Part 3] metadata slots (v1 BOUNDARY
        #: strength, v1 COLOUR anchor LAB + coarse chroma) never
        #: enter d2: slice full-schema rows to feature dims whenever
        #: the width still matches the schema.  (The v2 COLOUR
        #: feature_dim_slice path died with the v2 descriptor.)
        _fd = CT.feature_dims(ch)
        if a.ndim == 2 and a.shape[0] and len(_fd) != a.shape[1] \
                and a.shape[1] == int(CT.READOUT_DIMS_V1[ch]):
            a = a[:, list(_fd)]
            b = b[:, list(_fd)]
        t = float(temps[ch])
        diff = a[:, None, :] - b[None, :, :]
        d2 = diff * diff
        if kernel_mode == "legacy":
            q = (np.sum(d2, axis=2) / max(a.shape[1], 1)) / t
            ch_mats[ci] = np.exp(-q)
            if legacy_qs is not None:
                legacy_qs.append(q)
            else:
                legacy_q_sum += q
        else:
            ch_mats[ci] = np.mean(np.exp(-d2 / t), axis=2)
    if _pair_abst is not None:
        #: [Build F3b] abstained COLOUR pairs: NaN channel cell; feature
        #: and vote matrices average the remaining valid channels only.
        ch_mats[_col_ci][_pair_abst] = np.nan
        finite = np.isfinite(ch_mats)
        cnt = finite.sum(axis=0)
        feat_mat = np.where(cnt > 0,
                            np.where(finite, ch_mats, 0.0).sum(axis=0)
                            / np.maximum(cnt, 1), 0.0)
        if kernel_mode == "legacy":
            q_stack = np.stack(legacy_qs, axis=0)
            q_stack[_col_ci][_pair_abst] = np.nan
            q_fin = np.isfinite(q_stack)
            q_cnt = q_fin.sum(axis=0)
            comb_mat = np.where(
                q_cnt > 0,
                np.exp(-(np.where(q_fin, q_stack, 0.0).sum(axis=0)
                         / np.maximum(q_cnt, 1))), 0.0)
        else:
            logs = np.where(finite, np.log(np.maximum(ch_mats, 1e-6)), 0.0)
            comb_mat = np.where(cnt > 0,
                                np.exp(logs.sum(axis=0)
                                       / np.maximum(cnt, 1)), 0.0)
        return ch_mats, feat_mat, comb_mat
    feat_mat = np.mean(ch_mats, axis=0)
    if kernel_mode == "legacy":
        comb_mat = np.exp(-(legacy_q_sum / float(len(chans))))
    else:
        comb_mat = np.exp(np.mean(np.log(np.maximum(ch_mats, 1e-6)), axis=0))
    return ch_mats, feat_mat, comb_mat


def _feature_matrix(za, zb, kernel_mode: str = KERNEL_MODE,
                    temperatures: Optional[Mapping[str, float]] = None,
                    col_abst_a: Optional[np.ndarray] = None,
                    col_abst_b: Optional[np.ndarray] = None
                    ) -> np.ndarray:
    """[v2.3 Block D] Full vectorized A x B feature-agreement matrix.

    Entry (i, j) = mean_ch mean_d exp(-dz_d^2 / T_ch) (or the legacy
    channel form), computed once per view pair.  [Build F3b] optional
    raw COLOUR abstention masks exclude the COLOUR channel per pair.
    """
    return _agreement_matrices(za, zb, kernel_mode, temperatures,
                               col_abst_a=col_abst_a,
                               col_abst_b=col_abst_b)[1]


def _pair_topology(i: int, j: int, match_ids: Dict[str, str],
                   ids_a, ids_b, idx_a, idx_b, ratio: float,
                   kind_mode: str = "strict",
                   target_b: Optional[Dict[str, Dict[Any, Any]]] = None,
                   edge_cache: Optional[Dict[Any, float]] = None
                   ) -> float:
    """[0, 1] typed-edge consistency of a CANDIDATE pair (i, j) under the
    previous-round match: A edges i->t must have compatible B edges j->M(t)
    (kind family, pose-aware bearing, distance ratio, extras)."""
    if idx_a is None or idx_b is None or not match_ids:
        return 0.0
    pid, pjd = str(ids_a[int(i)]), str(ids_b[int(j)])
    tot = 0.0
    n = 0
    #: [Part 2C-GEO] per-channel topology averaging: each channel's
    #: mean over ITS OWN typed edges, then averaged over channels
    #: that have at least one matched edge.  The previous flat pool
    #: let a channel with many (weak) edges dominate the mean.
    _ch_means = []
    for ch in CHANNELS:
        _ctot = 0.0
        _cn = 0
        for ea in idx_a[ch].get(pid, ()):
            x = match_ids.get(ea.b)
            #: [M1] unmatched A-edge: no corresponding B edge can exist --
            #: skipped exactly like _score, never counted as a 0.
            if x is None:
                continue
            best = 0.0
            if target_b is not None:
                cands = target_b[ch].get((pjd, x), ())
            else:
                cands = (eb for eb in idx_b[ch].get(pjd, ())
                         if eb.b == x)
            for eb in cands:
                if edge_cache is not None:
                    ck = (id(ea), id(eb), ratio, kind_mode)
                    ag = edge_cache.get(ck, -1.0)
                    if ag < 0.0:
                        ag = _edge_agreement(ea, eb, ratio=ratio,
                                             kind_mode=kind_mode)
                        edge_cache[ck] = ag
                else:
                    ag = _edge_agreement(ea, eb, ratio=ratio,
                                         kind_mode=kind_mode)
                if ag > best:
                    best = ag
            _ctot += best
            _cn += 1
        if _cn:
            _ch_means.append(_ctot / _cn)
            tot += _ctot
            n += _cn
    if _ch_means:
        return float(sum(_ch_means) / len(_ch_means))
    return tot / max(n, 1)


def _refine(pm_a, pm_b, A, t, ca, pb_xy, *, geoms_a=None, geoms_b=None,
            selection: str = "blended", refine_mode: str = "robust",
            kind_mode: str = "strict", kernel_mode: str = KERNEL_MODE,
            assign_mode: str = "hungarian", c_out: float = 0.5,
            dustbin_llr=None,
            feature_mat: Optional[np.ndarray] = None,
            allowed: Optional[np.ndarray] = None,
            idx_a=None, idx_b=None, target_b=None,
            edge_cache: Optional[Dict[Any, float]] = None,
            gate_frac: Optional[float] = None,
            diag_out: Optional[Dict[str, float]] = None,
            local_consistency: bool = True,
            keep_a: Optional[np.ndarray] = None,
            keep_b: Optional[np.ndarray] = None,
            kp_meta_a=None
            ) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    """Greedy gated assignment <-> least-squares affine, REFINE_ROUNDS times.

    [v2.3 Block D] ``assign_mode="union_best"`` (default) adds each A
    Place's mutual best-by-feature partner to the candidate set even when
    it lies outside the geometric gate, so a feature-matched counterpart
    displaced by out-of-plane rotation is not silently dropped.
    ``assign_mode="local"`` preserves the old gate-only behavior.
    """
    if dustbin_llr is not None:
        #: calibrated dustbin LLR is always evaluated at its zero-crossing
        c_out = 0.0
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    za = {ch: _normed(pm_a.readouts, ch) for ch in CHANNELS}
    zb = {ch: _normed(pm_b.readouts, ch) for ch in CHANNELS}
    if feature_mat is None:
        feature_mat = _feature_matrix(za, zb, kernel_mode)
    feat_mat = np.asarray(feature_mat, dtype=np.float64)
    if allowed is not None:
        #: [Build I] hard pose-known gate: out-of-band pairs are NaN here
        #: and explicitly skipped below (mutual-best, row candidates,
        #: local consistency, assignment) -- never finite-zero scored
        #: against the dustbin.
        allowed = np.asarray(allowed, dtype=bool)
        feat_mat = np.where(allowed, feat_mat, np.nan)
    if keep_a is not None and keep_b is not None:
        #: [Build O] region restriction composed with the pose gate:
        #: out-of-region pairs become NaN + allowed=False here, so
        #: mutual-best, greedy stages and hungarian assignment all
        #: skip them (index masks only -- ids/geoms stay aligned).
        _kmask = (np.asarray(keep_a, dtype=bool)[:, None]
                  & np.asarray(keep_b, dtype=bool)[None, :])
        allowed = _kmask if allowed is None else (allowed & _kmask)
        feat_mat = np.where(allowed, feat_mat, np.nan)
    #: NaN-safe best lookups (argmax would otherwise treat NaN as maximal).
    feat_finite = np.where(np.isfinite(feat_mat), feat_mat, -np.inf)
    n_a = len(pm_a.places)
    n_b = len(pm_b.places)
    use_union = assign_mode == "union_best"
    mutual: Dict[int, int] = {}
    if use_union and n_a > 0 and n_b > 0:
        row_best = np.argmax(feat_finite, axis=1)
        col_best = np.argmax(feat_finite, axis=0)
        for i in range(n_a):
            j = int(row_best[i])
            if (int(col_best[j]) == i
                    and math.isfinite(float(feat_mat[i, j]))
                    and (allowed is None or bool(allowed[i, j]))):
                mutual[i] = j
    if idx_a is None:
        idx_a = _typed_indexes(geoms_a)
    if idx_b is None:
        idx_b = _typed_indexes(geoms_b)
    if target_b is None and geoms_b is not None:
        target_b = _typed_target_indexes(geoms_b)
    ids_a, ids_b = pm_a.place_ids, pm_b.place_ids
    pairs: List[Tuple[int, int]] = []
    last_in_gate = 0.0
    for _ in range(max(int(REFINE_ROUNDS), 0)):
        #: [audit 1C] exact inverse-affine gate: the OLD code divided B's
        #: (x, y) deltas by the SVD-sorted singular values, which swaps
        #: horizontal/vertical axes whenever sy > sx (or the pose is
        #: rotated).  ||inv(A) (pb - pred)|| is the true distance in A's
        #: own frame; singular A (det ~ 0) keeps the previous pairs.
        det = float(np.linalg.det(A))
        if not np.isfinite(det) or abs(det) < 1e-9:
            break
        A_inv = np.linalg.inv(A)
        pred = _warp(pa_xy, A, t, ca)
        #: previous round's match as place-id pairs (round-0: empty)
        prev_ids = {str(ids_a[int(i)]): str(ids_b[int(j)])
                    for i, j in pairs}
        prev_pairs = list(pairs)
        #: [Build A3] LOCAL-CONSISTENCY warp: in addition to the single
        #: global affine, a smooth local residual field estimated from the
        #: nearest matched pairs absorbs depth variation / out-of-plane
        #: rotation instead of misaligning the whole view under one warp.
        pred_use = pred
        if local_consistency and len(prev_pairs) >= 4:
            ii_p = np.asarray([p[0] for p in prev_pairs], dtype=int)
            jj_p = np.asarray([p[1] for p in prev_pairs], dtype=int)
            res_p = pb_xy[jj_p] - pred[ii_p]
            #: [Part 4] Build-G bounded warp deleted; the legacy field
            #: (sigma = 2R, elementwise +-4-sigma clip) is the sole path.
            sig = max(2.0 * float(pm_a.support_radius), 1e-9)
            corr = np.zeros_like(pred)
            pa_p = pa_xy[ii_p]
            for k in range(len(pa_xy)):
                d2 = ((pa_p - pa_xy[k]) ** 2).sum(axis=1)
                w = np.exp(-d2 / (2.0 * sig * sig))
                sw = float(w.sum())
                if sw <= 1e-9 or int((w > 1e-3).sum()) < 3:
                    continue
                #: local affine residual fit res(x) ~ c0 + c1*dx + c2*dy:
                #: extrapolates the local slope (e.g. depth scale) to the
                #: candidate anchor instead of only a translation residual.
                D = np.column_stack([np.ones(len(pa_p)),
                                     pa_p - pa_xy[k]])
                WD = D * w[:, None]
                M = D.T @ WD + np.eye(3) * 1e-6
                try:
                    c0 = np.linalg.solve(M, WD.T @ res_p)
                except np.linalg.LinAlgError:
                    continue
                corr[k] = c0[0]
            pred_use = pred + np.clip(corr, -4.0 * sig, 4.0 * sig)
        delta = (pb_xy[None, :, :] - pred_use[:, None, :]) @ A_inv.T
        gate = float(gate_frac if gate_frac is not None else GATE_FRAC)
        dist_px = np.sqrt((delta ** 2).sum(axis=2))
        if kp_meta_a is not None:  # [Part 4] meta presence is the switch
            #: [L11] per-row anisotropic distance in PIXEL units
            #: (d_tilde replaces the Euclidean length above; the
            #: gate normalisation below is unchanged, and no
            #: variance ever divides the distance).  Rows without
            #: attached/valid metadata keep the Euclidean length.
            for _i, _meta in enumerate(
                    _aligned_kp_meta(kp_meta_a, ids_a)):
                _prm = _aniso_params(_meta)
                if _prm is None:
                    continue
                (_nx, _ny), (_tx, _ty), _ratio = _prm
                _dn = delta[_i, :, 0] * _nx + delta[_i, :, 1] * _ny
                _dt = delta[_i, :, 0] * _tx + delta[_i, :, 1] * _ty
                dist_px[_i] = np.sqrt(_dn * _dn + (_ratio * _dt) ** 2)
        dnorm = (dist_px
                 / (gate * max(float(pm_a.support_radius), 1e-9)))
        #: [Audit] disallowed pairs must not consume bridge-sample
        #: slots or make a row look finite/in-gate: mask them to +inf
        #: for the top_js / row_finite / last_in_gate bookkeeping
        #: (the candidate loop below still filters `allowed` itself).
        dnorm_eff = (np.where(np.asarray(allowed, dtype=bool), dnorm,
                              np.inf)
                     if allowed is not None else dnorm)
        _, ratio = _pose_ratio(A, pm_a, pm_b)
        order = np.argsort(dnorm.min(axis=1), kind="stable")
        #: precompute each row's bridge-sample candidates once per round;
        #: shared by the union and local gate passes (identical to
        #: argsort(row)[:k], finite <= 1.0 gate filter, and feat lookup).
        top_js = np.argsort(dnorm_eff, axis=1,
                            kind="stable")[:, :BRIDGE_SAMPLE]
        row_finite = [bool(np.isfinite(dnorm_eff[ii]).any())
                      for ii in range(n_a)]
        row_cands: List[List[Tuple[int, float, float]]] = []
        for ii in range(n_a):
            row = dnorm[ii]
            cand: List[Tuple[int, float, float]] = []
            for jj in top_js[ii]:
                j = int(jj)
                #: [Build I] out-of-band candidates never enter _collect
                #: (their feat is NaN and would poison the stage-1 sort).
                if allowed is not None and not allowed[ii, j]:
                    continue
                dj = float(row[j])
                if math.isfinite(dj) and dj <= 1.0:
                    cand.append((j, dj, float(feat_mat[ii, j])))
            row_cands.append(cand)
        last_in_gate = float(np.mean(
            np.isfinite(dnorm).any(axis=1)
            & (np.where(np.isfinite(dnorm), dnorm, np.inf).min(axis=1) <= 1.0)
        )) if n_a else 0.0

        def _collect(add_union: bool) -> List[Tuple[int, int]]:
            out: List[Tuple[int, int]] = []
            used_b = set()
            for i in order:
                ii = int(i)
                if not row_finite[ii]:
                    continue
                #: stage 1: anisotropic distance + place-feature over the
                #: bridge sample (cheap); stage 2: typed-topology re-ranks
                #: the top 3 -- keeps the <=2 s per-pair gate while making
                #: the assignment structure-aware instead of unweighted NN.
                stage1: List[Tuple[float, float, int]] = []
                for j, dj, feat in row_cands[ii]:
                    if j in used_b:
                        continue
                    if selection == "geom_first":
                        #: [P0-6b] geometry (+ typed edges in stage 2) decides;
                        #: the readout is a pure lexicographic tie-break only
                        stage1.append((dj, -feat, j))
                    else:
                        #: shipped blended: distance - FEAT_LAMBDA * readout
                        stage1.append((dj - FEAT_LAMBDA * feat, 0.0, j))
                if add_union and use_union:
                    jf = mutual.get(ii)
                    if (jf is not None and jf not in used_b
                            and not any(j == jf for _c, _t, j in stage1)):
                        feat = float(feat_mat[ii, jf])
                        #: feature-led candidate outside the geometric gate
                        stage1.append((-FEAT_LAMBDA * feat, 0.0, jf))
                if not stage1:
                    continue
                stage1.sort()
                scored = [(c - (TOPO_COST_LAMBDA
                                * _pair_topology(ii, j, prev_ids, ids_a,
                                                 ids_b, idx_a, idx_b, ratio,
                                                 kind_mode=kind_mode,
                                                 target_b=target_b,
                                                 edge_cache=edge_cache)),
                           tie, j)
                          for c, tie, j in stage1[:3]]
                _, _, best_j = min(scored)
                if best_j is not None:
                    out.append((int(i), best_j))
                    used_b.add(best_j)
            return out

        quality_mat = np.zeros((n_a, n_b), dtype=np.float64)
        if assign_mode == "hungarian":
            if dustbin_llr is not None:
                if not math.isfinite(float(c_out)) or float(c_out) < 0.0:
                    raise ValueError("c_out must be finite and >= 0 with dustbin_llr")
            elif not (math.isfinite(float(c_out)) and float(c_out) > 0.0):
                raise ValueError("c_out must be finite and > 0")
            try:
                from scipy.optimize import linear_sum_assignment
            except ImportError as exc:
                raise ImportError("assign_mode='hungarian' requires scipy installed") from exc
            #: [Build A3] separate geometric feasibility (dnorm <= 1) from
            #: a NON-NEGATIVE assignment cost; never compare a mixed-sign
            #: (dj - FEAT_LAMBDA*feat) expression directly to c_out.
            #: Topology / local-consistency credit is integrated here too.
            big_val = float(c_out) + 1.0
            cost = np.full((n_a, n_b), big_val, dtype=np.float64)
            feasible = np.zeros((n_a, n_b), dtype=bool)
            #: [Build A3] local-consistency seed: mutual best feature pairs
            #: are allowed through the global gate (their local depth/warp
            #: residual can exceed one global affine), while unrelated
            #: occluded Places are not mutual and stay abstained.
            mutual_feat: Dict[int, int] = {}
            if local_consistency and n_a > 0 and n_b > 0:
                f_ok = np.where(np.isfinite(feat_mat), feat_mat, -np.inf)
                rb = np.argmax(f_ok, axis=1)
                cb_idx = np.argmax(f_ok, axis=0)
                f_sorted_col = np.sort(f_ok, axis=1)
                #: [Build O] geometric locality cap for mutual seeds:
                #: they exist to admit LOCAL warp/depth-offset pairs
                #: outside the global affine gate (dj <= 1.0).  Unbounded,
                #: a repetitive facade admits cross-image mutual-best
                #: aliases.  Cap at 40% of the larger map extent
                #: (support_radius is 10-15% of extent, so this allows
                #: several patch diameters of parallax, never a
                #: cross-image jump; cap disabled if extent ~ 0).
                #: [Build P] the cap applies to the PREDICTED-AFFINE
                #: residual ||A@(pa-ca)+t - pb|| in px (the _warp
                #: convention, line-identical to `pred` above), NOT
                #: raw anchor distance: raw distance rejects every
                #: true pair under a pure pan/translation > cap
                #: (video-like inputs) while admitting frame-aligned
                #: aliases; the affine residual is frame-free -- true
                #: pairs sit near 0 under the refined global affine
                #: regardless of pan, cross-repeat aliases sit ~one
                #: facade period away.
                _mut_cap = 0.4 * max(float(getattr(pm_a, "extent", 0.0) or 0.0),
                                     float(getattr(pm_b, "extent", 0.0) or 0.0))
                _pred_g = _warp(pa_xy, A, t, ca) if _mut_cap > 0.0 else None
                for ii in range(n_a):
                    jj = int(rb[ii])
                    f_self = float(f_ok[ii, jj])
                    #: require a real discriminative feature margin so a
                    #: flat/uninformative feature matrix never admits
                    #: arbitrary outside-gate pairs.
                    f_second = (float(f_sorted_col[ii, -2])
                                if f_sorted_col.shape[1] > 1 else -np.inf)
                    if (int(cb_idx[jj]) == ii
                            and math.isfinite(float(feat_mat[ii, jj]))
                            and (allowed is None or bool(allowed[ii, jj]))
                            and f_self > 0.0
                            and f_self - f_second > 0.05
                            and (_mut_cap <= 0.0 or float(np.linalg.norm(
                                _pred_g[ii] - pb_xy[jj])) <= _mut_cap)):
                        mutual_feat[ii] = jj
            for i in range(n_a):
                for j in range(n_b):
                    dj = (float(dnorm[i, j])
                          if row_finite[i] and np.isfinite(dnorm[i, j])
                          else float("inf"))
                    feat = float(feat_mat[i, j])
                    if not math.isfinite(feat):
                        continue
                    if allowed is not None and not allowed[i, j]:
                        continue  #: [Build I] hard pose-known gate
                    is_mut = (local_consistency
                              and mutual_feat.get(i) == j)
                    if not is_mut and (not math.isfinite(dj) or dj > 1.0):
                        continue
                    topo = (_pair_topology(i, j, prev_ids, ids_a, ids_b,
                                           idx_a, idx_b, ratio,
                                           kind_mode=kind_mode,
                                           target_b=target_b,
                                           edge_cache=edge_cache)
                            if prev_ids else 0.0)
                    #: bounded non-negative cost in [0, 1]: geometric
                    #: feasibility (dnorm <= 1) is a separate hard gate;
                    #: feature/topology are bounded adjustments, compared
                    #: to c_out only after this normalization.
                    has_topo = bool(prev_ids) and idx_a is not None and idx_b is not None
                    #: [Build F2] with a calibrated dustbin LLR the cost is
                    #: pure -LLR(pair_q) vs c_out=0; the uncalibrated 0.25
                    #: topology penalty is disabled (zero) so no arbitrary
                    #: heuristic is mixed into the LLR.
                    topo_pen = (0.0 if dustbin_llr is not None else
                                (0.25 * (1.0 - topo) if has_topo else 0.0))
                    #: bounded pair quality: geometric gate closeness + feature
                    q_geom = max(0.0, 1.0 - min(dj, 1.0)) if math.isfinite(dj) else 0.0
                    q_feat = max(0.0, min(1.0, feat))
                    pair_q = 0.5 * q_geom + 0.5 * q_feat
                    quality_mat[i, j] = pair_q
                    if dustbin_llr is not None:
                        #: [Build F2] calibrated dustbin cost: pure additive
                        #: LLR over pair quality vs c_out=0; no arbitrary
                        #: weights and no uncalibrated topology penalty.
                        cv = -float(dustbin_llr.score(pair_q))
                    else:
                        dj_term = (0.5 * min(dj, 1.0) if math.isfinite(dj)
                                   else 0.25)
                        if selection == "geom_first":
                            cv = ((dj_term if math.isfinite(dj) and dj <= 1.0
                                   else 0.25) + topo_pen
                                  + 1e-3 * (1.0 - feat))
                        else:
                            cv = (dj_term if (math.isfinite(dj) and dj <= 1.0)
                                  else 0.25) + 0.25 * (1.0 - feat) + topo_pen
                    if math.isfinite(cv):
                        cost[i, j] = cv
                        feasible[i, j] = True
            c_half = 0.5 * float(c_out)
            big = np.full((n_a + n_b, n_b + n_a), big_val * 10.0,
                          dtype=np.float64)
            big[:n_a, :n_b] = cost
            for i in range(n_a):
                big[i, n_b + i] = c_half
            for j in range(n_b):
                big[n_a + j, j] = c_half
            big[n_a:, n_b:] = 0.0
            r_ind, c_ind = linear_sum_assignment(big)
            pairs = [(int(r), int(c)) for r, c in zip(r_ind, c_ind)
                     if (r < n_a and c < n_b and feasible[r, c]
                         and cost[r, c] <= float(c_out))]
            pairs.sort()
            candidates = [pairs] if len(pairs) >= 3 else []
        else:
            pairs = _collect(use_union)
            candidates = [pairs] if len(pairs) >= 3 else []
            if use_union:
                #: [v2.3 Block D] if feature-led union candidates poison the pose
                #: refit (e.g. unrelated random maps), fall back to the
                #: geometric-gate assignment at the same pose instead of
                #: discarding all correspondences.  ``assign_mode='local'``
                #: skips this extra pass entirely.
                local_pairs = _collect(False)
                if len(local_pairs) >= 3 and local_pairs != pairs:
                    candidates.append(local_pairs)
        if not candidates:                                          # pragma: no cover
            pairs = prev_pairs                  #: [v2 fix] keep pairs synced
            break
        accepted = False
        for cand_pairs in candidates:
            ii = np.asarray([p[0] for p in cand_pairs])
            jj = np.asarray([p[1] for p in cand_pairs])
            X = np.hstack([pa_xy[ii] - ca, np.ones((len(ii), 1))])
            Y = pb_xy[jj]
            if refine_mode == "robust":
                A_new, t_new = _robust_affine(X, Y)      #: [v2 4.6] Huber IRLS
            else:
                sol, *_ = np.linalg.lstsq(X, Y, rcond=None)
                A_new = sol[:2, :].T
                t_new = sol[2, :]
            #: [audit 1C / v2 4.6] mirror flip (det <= 0), non-finite fit,
            #: and degenerate or over-sheared affine steps are all rejected;
            #: the last valid affine + its pairs are kept.
            if (not np.isfinite(A_new).all() or not np.isfinite(t_new).all()
                    or float(np.linalg.det(A_new)) <= 0.0
                    or not _affine_within_bounds(A_new)):
                continue
            A, t = A_new, t_new
            pairs = cand_pairs
            accepted = True
            break
        if not accepted:
            #: [v2 fix] rejected affine step: restore the previous round's
            #: pairs so the returned pairs ALWAYS match the returned (A, t).
            pairs = prev_pairs
            break
    if diag_out is not None:
        chosen, best_avail, margins = [], [], []
        for i, j in pairs:
            row = feat_mat[int(i)]
            #: [Build L / #2] feat_mat rows can carry NaN (abstained v2
            #: COLOUR features): a plain np.max poisons best_avail,
            #: margins and assignment_efficiency with NaN downstream.
            #: Mask to finite entries (0.0 when a row has none).
            _fin = np.isfinite(row)
            _ch = float(row[int(j)]) if _fin[int(j)] else 0.0
            chosen.append(_ch)
            if n_b > 0:
                best_avail.append(
                    float(np.nanmax(row)) if _fin.any() else 0.0)
            #: [M70 Pack 1] uniqueness margin: best_feat - second_best_feat
            #: over the SAME A row (the assigned j excluded), so a 1-vs-1
            #: decisive match scores high and an ambiguous row scores ~0
            #: (or negative when the geometric gate forced a non-best j).
            if row.size > 1:
                jj = int(j)
                off = np.concatenate((row[:jj], row[jj + 1:]))
                off_fin = off[np.isfinite(off)]
                second = float(off_fin.max()) if off_fin.size else 0.0
                margins.append(_ch - second)
            else:
                margins.append(_ch)
        mean_ch = float(np.mean(chosen)) if chosen else 0.0
        mean_best = float(np.mean(best_avail)) if best_avail else 0.0
        eff = (mean_ch / mean_best) if mean_best > 1e-12 else 0.0
        diag_out["assignment_efficiency"] = float(np.clip(eff, 0.0, 1.0))
        diag_out["in_gate_frac"] = float(np.clip(last_in_gate, 0.0, 1.0))
        diag_out["n_matched"] = float(len(pairs))
        #: [Build L / #17] warp_* diagnostics measure the FINAL accepted
        #: pairs (recomputed from the last round's pred/corr), not the
        #: prev_pairs of the round in which they were first recorded.
        if "warp_median_disp_px" in diag_out and pairs:
            try:
                _ii = np.asarray([int(i) for i, _j in pairs], dtype=int)
                _jj = np.asarray([int(j) for _i, j in pairs], dtype=int)
                _dn = np.linalg.norm(corr[_ii], axis=1)
                diag_out["warp_median_disp_px"] = float(np.median(_dn))
                diag_out["warp_max_disp_px"] = float(np.max(_dn))
                diag_out["warp_median_residual_px"] = float(np.median(
                    np.linalg.norm(pb_xy[_jj]
                                   - (pred[_ii] + corr[_ii]), axis=1)))
                diag_out["warp_median_global_residual_px"] = float(
                    np.median(np.linalg.norm(pb_xy[_jj] - pred[_ii],
                                             axis=1)))
            except (NameError, IndexError, ValueError):
                pass
        diag_out["uniqueness_margin_mean"] = (
            float(np.mean(margins)) if margins else 0.0)
        diag_out["uniqueness_margin_min"] = (
            float(np.min(margins)) if margins else 0.0)
        #: [Build L / #2] non-finite qualities (NaN feat rows) read as
        #: 0.0 — diag_out must never carry NaN into fit32 consumers.
        diag_out["pair_qualities"] = [
            float(quality_mat[int(i), int(j)])
            if math.isfinite(float(quality_mat[int(i), int(j)])) else 0.0
            for i, j in pairs]
        #: [Build F3 / #9] EVERY feasible candidate pair's quality (the
        #: full feasible mask of the final refinement round), so the
        #: dustbin LLR can be fitted on the candidate distribution the
        #: assignment actually faced -- not only the Hungarian survivors.
        try:
            diag_out["candidate_qualities"] = [
                float(v) if math.isfinite(float(v)) else 0.0
                for v in quality_mat[feasible]]
        except (NameError, IndexError):
            diag_out["candidate_qualities"] = []
    return pairs, A, t



```

### `similarity_scoring/correspondence_score.py:1-1256`

```python
"""Channel scoring at the shared alignment (extracted Step 4).

Verbatim move: _score plus typed edge-agreement primitives,
relational term, unified channel sum and geometry-only confidence.
Zero behaviour change."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import similarity_scoring.variable_similarity as VS
import similarity_scoring.query_weighting as QW
from channels_placemap.placemap import _in_region
from channels_placemap.continuity import KIND_FAMILY, _normed, _wrap, _wrap_signed_pi, W_MIN, dim_agreement, geometry_only_weight, kind_affinity
from contracts.contracts import CHANNELS, KERNEL_MODE, KERNEL_MODES, READOUT_TEMPERATURE, ChannelGeometry, GeometryEdge, PlaceMap, SharedAlignment
from similarity_scoring.correspondence_proposals import TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND
from similarity_scoring.correspondence_proposals import _warp
from similarity_scoring.correspondence_assign import _decompose, _pose_ratio, _typed_indexes, _typed_target_indexes
def _kinds_compatible(kind_a: str, kind_b: str) -> bool:
    if kind_a == kind_b:
        return True
    fa = KIND_FAMILY.get(kind_a)
    return fa is not None and fa == KIND_FAMILY.get(kind_b)


def _bearing_agreement(bearing_a: float, bearing_b: float) -> float:
    """Wrapped angular agreement of frame-relative bearings.

    [audit 1A] Place-frame bearings are already rotation-invariant (the
    frame rotates with the place under a global rotation), so only the
    direct wrapped difference is compared.  The old ``min(d1, d2)`` with a
    ``bearing_a + rot`` shift was a loophole: a wrong bearing could pass by
    matching under the shifted convention.  [M2] the vestigial ``rot``
    parameter (explicitly unused since that fix) is removed.
    """
    d = abs(_wrap_signed_pi(bearing_a, bearing_b))
    return float(math.exp(-((d / BEARING_TOL) ** 2)))


def _ratio_agreement(dist_a: float, dist_b: float, ratio: float) -> float:
    """Continuous distance-ratio agreement: under the anisotropic pose a
    corresponding edge's normalized length scales by `ratio`
    (= g * extent_a / extent_b)."""
    if dist_a <= 0.0 or ratio <= 0.0:
        return 1.0
    r = float(dist_b) / (float(dist_a) * float(ratio))
    if r <= 0.0:
        return 0.0
    return float(math.exp(-((math.log(r) / RATIO_TOL) ** 2)))


_EXTRA_AGREE_CACHE: Dict[Any, float] = {}


def _extra_agreement(extra_a, extra_b) -> float:
    """Sign agreement on signed keys, tolerance-scaled closeness on magnitude
    keys; keys present on one side only are skipped.

    Accepts either mappings (tests / callers) or GeometryEdge.extra tuples
    without copying both sides into dicts.

    [Finding Q] zero shared keys never AWARDS a free 1.0:
    * both sides keyless -> 1.0 (genuinely nothing to compare: neutral skip);
    * evidence asserted on at least one side but nothing comparable on the
      other -> 0.0 (the extra structure cannot be confirmed)."""
    if not extra_a and not extra_b:
        return 1.0
    if not extra_a or not extra_b:
        return 0.0
    # [Speedup Step 3] content memo: _extra_agreement is a pure
    # function of the two extras (the ratio-independent part of
    # _edge_agreement, re-evaluated every refine round under a
    # fresh ratio-keyed edge cache).  Tuple extras are hashable by
    # content; dict/other inputs skip the cache.  Bounded like
    # _EXTRA_DICT_CACHE (pure memo, results bit-identical).
    _mkey = None
    try:
        _mkey = (extra_a, extra_b)
        _hit = _EXTRA_AGREE_CACHE.get(_mkey)
    except TypeError:
        _mkey = None
        _hit = None
    if _hit is not None:
        return _hit
    items_a = extra_a.items() if hasattr(extra_a, "items") else extra_a
    if hasattr(extra_b, "get"):
        get_b = extra_b.get
    else:
        db = _EXTRA_DICT_CACHE.get(extra_b)
        if db is None:
            # [Build Z9.5 F22] bounded cache (4096): evict the
            # oldest quarter instead of clearing everything
            # (pure memo -- results bit-identical either way).
            if len(_EXTRA_DICT_CACHE) >= 4096:
                for _old in list(_EXTRA_DICT_CACHE)[:1024]:
                    _EXTRA_DICT_CACHE.pop(_old, None)
            db = dict(extra_b)
            _EXTRA_DICT_CACHE[extra_b] = db
        get_b = db.get
    # [Speedup Step 3] bound hot globals to locals (133k calls /
    # 10 frames); arithmetic and iteration order unchanged.
    _keys = EXTRA_AGREEMENT_KEYS
    _flags = _EXTRA_FLAG_KEYS
    _signed = SIGNED_EDGE_KEYS
    _tols = EDGE_MAGNITUDE_TOLS
    _exp = math.exp
    vals: List[float] = []
    _append = vals.append
    for k, v in items_a:
        if k not in _keys and k not in _flags:
            continue  #: [Build F3 / #6] derived extras never compared
        w = get_b(k)
        if w is None:
            continue
        vf, wf = float(v), float(w)
        if k in _flags and vf == 0.0 and wf == 0.0:
            continue  #: both-absent flag is not agreement evidence
        if k in ("d_opponent_a", "d_opponent_b"):
            if abs(vf) < OPPONENT_DEADBAND or abs(wf) < OPPONENT_DEADBAND:
                _append(0.5)
            else:
                _append(1.0 if (vf >= 0.0) == (wf >= 0.0) else 0.0)
        elif k in _signed:
            #: [Audit] a zero on either side is UNINFORMATIVE for the
            #: signed keys with a neutral value (bend_sign, and the
            #: border_own_i/j ownership sides just added above): 0.5
            #: instead of a hard sign verdict.
            if k in ("bend_sign", "border_own_i", "border_own_j") \
                    and (vf == 0.0 or wf == 0.0):
                _append(0.5)
            else:
                _append(1.0 if (vf >= 0.0) == (wf >= 0.0) else 0.0)
        else:
            tol = _tols.get(k, 1.0)
            dv = vf - wf
            if k == "d_theta":
                #: [Audit] d_theta is an ANGLE (tol pi/4): wrap the
                #: difference circularly first, so -pi+eps vs pi-eps
                #: agree instead of reading as maximally different.
                dv = (dv + math.pi) % TWO_PI - math.pi
            _append(_exp(-((dv / tol) ** 2)))
    _res = float(sum(vals) / len(vals)) if vals else 0.0
    if _mkey is not None:
        if len(_EXTRA_AGREE_CACHE) >= 16384:
            for _old in list(_EXTRA_AGREE_CACHE)[:4096]:
                _EXTRA_AGREE_CACHE.pop(_old, None)
        _EXTRA_AGREE_CACHE[_mkey] = _res
    return _res


def _edge_affinity(kind_a: str, kind_b: str, kind_mode: str) -> float:
    if kind_mode == "soft":
        return float(kind_affinity(kind_a, kind_b))
    return 1.0 if _kinds_compatible(kind_a, kind_b) else 0.0


def _edge_agreement(ea: GeometryEdge, eb: GeometryEdge, *,
                    ratio: float, kind_mode: str = "strict") -> float:
    """[0, 1] agreement of two typed continuity edges: compatible kind,
    bearing consistency mod 2pi, continuous distance-ratio agreement, and
    the extra-structure terms.

    [P0-4] the ``min(w_a, w_b)`` salience product was REMOVED from here:
    the caller tracks it once per A-edge (``w_comp = max_eb min(w_a, w_b)``)
    and multiplies it into the realised sum, so a light B edge can no
    longer silently cap every candidate comparison before the best one is
    chosen."""
    aff = _edge_affinity(ea.kind, eb.kind, kind_mode)
    if aff <= 0.0:
        return 0.0
    return float(aff * _bearing_agreement(ea.bearing, eb.bearing)
                 * _ratio_agreement(ea.distance, eb.distance, ratio)
                 * _extra_agreement(ea.extra, eb.extra))


def _edge_parts(ea: GeometryEdge, eb: GeometryEdge, *,
                ratio: float, kind_mode: str = "strict") -> Dict[str, float]:
    """Component agreements of two typed edges: affinity, bearing,
    distance_ratio, extra, and their product ``agreement`` in [0, 1].

    [v2] separating the components lets ``_score`` expose the REAL per-term
    signals (bearing / distance_ratio / extra) for VS.edge_similarity instead
    of mislabeling the composite typed agreement as "extra".
    """
    aff = _edge_affinity(ea.kind, eb.kind, kind_mode)
    bearing = _bearing_agreement(ea.bearing, eb.bearing)
    dist = _ratio_agreement(ea.distance, eb.distance, ratio)
    extra = _extra_agreement(ea.extra, eb.extra)
    agreement = aff * bearing * dist * extra if aff > 0.0 else 0.0
    return {"affinity": float(aff), "bearing": float(bearing),
            "distance_ratio": float(dist), "extra": float(extra),
            "agreement": float(agreement)}


def _relational_term(pairs, pa_xy: np.ndarray, pb_xy: np.ndarray,
                     a_matrix: np.ndarray,
                     max_pairs: Optional[int] = None,
                     pool: str = "mean",
                     use_warp: bool = True) -> float:
    """[v2.3 Block E / v2.3.1 / M70 Pack 1] Direct pairwise relational
    agreement of matched Place pairs ``(i, j) <-> (i', j')``: the warped A
    inter-Place vector must agree with the B inter-Place vector in bearing
    and distance ratio.  Uses only the matched correspondences themselves,
    never a surviving B typed edge, and never ``sim(u) * sim(v)`` (no
    double-dip on node readouts).  Vectorized over ALL pair-of-pairs.

    [Pack 1] knobs (defaults preserve the shipped semantics except the cap):
    * ``max_pairs=None`` (default) -- the FULL pair set.  The old default
      of 64 subsampled the distance-sorted list with ``np.linspace``,
      violating the shared-pair invariant (pair-of-pairs were dropped
      asymmetrically).  An explicit int opts back into that cap.
    * ``pool`` -- "mean" (shipped), "trimmed" (drop REL_TRIM_FRAC from each
      tail before the mean; suppresses O(m^2) outlier blow-up), or
      "median".
    * ``use_warp=True`` -- rotate A's inter-place vector by the fitted
      linear part R; False compares in the identity frame (clean A/B).
    """
    if pool not in REL_POOLS:
        raise ValueError("unknown pool %r (expected one of %r)"
                         % (pool, REL_POOLS))
    if max_pairs is not None and int(max_pairs) < 2:
        raise ValueError("max_pairs must be >= 2 or None, got %r"
                         % (max_pairs,))
    m = len(pairs)
    if m < 2:
        return 0.0
    if max_pairs is not None and m > int(max_pairs):
        idx = np.linspace(0, m - 1, int(max_pairs)).astype(int)
        pairs = [pairs[int(k)] for k in idx]
        m = len(pairs)
    R = np.asarray(a_matrix, dtype=np.float64)[:2, :2]
    if not use_warp:
        R = np.eye(2, dtype=np.float64)
    arr = np.asarray(pairs, dtype=int)
    u, v = np.triu_indices(m, 1)
    pa2 = pa_xy[arr[:, 0]]
    pb2 = pb_xy[arr[:, 1]]
    va = (pa2[v] - pa2[u]) @ R.T
    vb = pb2[v] - pb2[u]
    na = np.hypot(va[:, 0], va[:, 1])
    nb = np.hypot(vb[:, 0], vb[:, 1])
    ok = (na > 1e-9) & (nb > 1e-9)
    if not np.any(ok):
        return 0.0
    va, vb = va[ok], vb[ok]
    na, nb = na[ok], nb[ok]
    ba = np.arctan2(va[:, 1], va[:, 0])
    bb = np.arctan2(vb[:, 1], vb[:, 0])
    d = np.abs((bb - ba + math.pi) % TWO_PI - math.pi)
    bear = np.exp(-((d / BEARING_TOL) ** 2))
    ratio = np.exp(-((np.log(nb / na) / RATIO_TOL) ** 2))
    vals = bear * ratio
    if pool == "median":
        return float(np.median(vals))
    if pool == "trimmed":
        k = int(math.floor(REL_TRIM_FRAC * vals.size))
        if k <= 0:
            return float(np.mean(vals))
        sv = np.sort(vals)
        return float(np.mean(sv[k:sv.size - k]))
    return float(np.mean(vals))


def _unified_channel_sum(by_channel, fuse_channels, channel_curves,
                         combo_weights, model_prior,
                         condition_confidence) -> float:
    """[Build J / L4] Single-multiplication unified channel evidence:

        S = sum_ch model_prior[ch] * condition_confidence[ch]
                 * combo_weight[ch] * LLR_ch(by_channel[ch])

    over ``fuse_channels`` only (abstained channels contribute nothing --
    never a fabricated 0.0 agreement penalized by its curve).  Missing
    prior/confidence/combo entries default to 1.0; a channel without a
    curve contributes 0.  This is the ONLY weighting in unified mode:
    vsim channel weights / query-self channel weights / knob scales are
    NOT multiplied on top (non-stacking contract, unit-tested).
    """
    total = 0.0
    prior_d = model_prior or {}
    conf_d = condition_confidence or {}
    combo_d = combo_weights or {}
    # [Build Z8a.1 #4] sign-split visibility: when the runner
    # supplies a geometric visibility fraction (condition_confidence
    # "_visibility" key, STRUCTURE conf already scaled by it), the
    # STRUCTURE term's negative part is attenuated by vis while its
    # positive part is restored to the unscaled (vis==1) weight.
    # Visibility therefore NEVER reduces a positive LLR and only
    # softens negatives; impostors (no "_visibility" key) are
    # untouched bit-identically.
    # [Build Z8d Part 1 #1] the restore now reads the carried
    # "_visibility_unscaled" sentinel directly (no division), so a
    # positive STRUCTURE LLR keeps its full vis==1 weight at EVERY
    # vis in [0, 1] including 0.0; legacy confs without the sentinel
    # fall back to the guarded w/vis restore.
    _vis = conf_d.get("_visibility")
    _vis_unscaled = conf_d.get("_visibility_unscaled")
    for ch in fuse_channels:
        curve = channel_curves.get(ch) if channel_curves else None
        if curve is None:
            continue
        llr = float(curve.score(float(by_channel[ch])))
        w = (float(prior_d.get(ch, 1.0)) * float(conf_d.get(ch, 1.0))
             * float(combo_d.get(ch, 1.0)))
        if ch == "STRUCTURE" and _vis is not None and llr > 0.0:
            if _vis_unscaled is not None:
                w = (float(prior_d.get(ch, 1.0))
                     * float(_vis_unscaled)
                     * float(combo_d.get(ch, 1.0)))
            else:
                _v = float(_vis)
                if 0.0 < _v < 1.0 and float(conf_d.get(ch, 1.0)) > 0.0:
                    w = w / _v      # restore unscaled positive weight
        total += w * llr
    return float(total)


def _geometry_only_conf(pm_a, pm_b, geoms_a, geoms_b,
                        kind_mode: str = "strict",
                        *, return_stats: bool = False):
    """[Build A3 / B1] Independent pure-geometry confidence pass.

    Runs its own geometry-only correspondence (normalized anchor layout,
    rotation estimated from geometry, dustbin c_out=0.5) and accumulates
    geometry_only_weight gated bearing*distance_ratio agreement.  It never
    reads node readouts or the readout-driven correspondence, so scrambling
    colour/surface features cannot change ``conf`` or the geometry-only
    ``r_geom``.  Returns 0.5 when no typed edges exist; with
    ``return_stats=True`` returns a dict also carrying ``r_geom``,
    ``rotation`` and ``n_pairs``.
    """
    def _pack(conf, rgeom=0.0, rot_val=0.0, n_pairs=0):
        if return_stats:
            return {"conf": float(conf), "r_geom": float(rgeom),
                    "rotation": float(rot_val), "n_pairs": int(n_pairs)}
        return float(conf)

    if geoms_a is None or geoms_b is None:
        return _pack(0.5)
    try:
        idx_a = _typed_indexes(geoms_a)
        idx_b = _typed_indexes(geoms_b)
        target_b = _typed_target_indexes(geoms_b)
    except (ValueError, TypeError, KeyError, AttributeError):
        return _pack(0.5)
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    n_a, n_b = len(pa_xy), len(pb_xy)
    if n_a == 0 or n_b == 0:
        return _pack(0.5)
    ext = max(float(getattr(pm_a, "extent", 1.0)),
              float(getattr(pm_b, "extent", 1.0)), 1e-9)
    da = (pa_xy - np.mean(pa_xy, axis=0)) / ext
    db = (pb_xy - np.mean(pb_xy, axis=0)) / ext
    c_out = 0.5
    #: [Build A3-patch] pure-geometry rotation estimate (no readouts):
    #: cross-correlate anchor polar angles around the centroid, then pick the
    #: candidate rotation with the smallest nearest-neighbour displacement.
    rot = 0.0
    if n_a >= 3 and n_b >= 3:
        ra = np.hypot(da[:, 0], da[:, 1])
        rb = np.hypot(db[:, 0], db[:, 1])
        aa = np.arctan2(da[:, 1], da[:, 0])
        ab = np.arctan2(db[:, 1], db[:, 0])
        diff = (ab[None, :] - aa[:, None] + math.pi) % TWO_PI - math.pi
        wgt = (ra[:, None] * rb[None, :]) + 1e-9
        n_bins = 72
        idx = np.clip(((diff + math.pi) / TWO_PI * n_bins).astype(int),
                      0, n_bins - 1)
        hist = np.bincount(idx.ravel(), weights=wgt.ravel(),
                           minlength=n_bins)
        #: smooth one bin on each side so a peak near a bin edge still wins
        hist_s = hist + 0.5 * (np.roll(hist, 1) + np.roll(hist, -1))
        top_bins = np.argsort(-hist_s, kind="stable")[:3]
        cand_rot = [float((int(b) + 0.5) * TWO_PI / n_bins - math.pi)
                    for b in top_bins] + [0.0]
        best_rot, best_score = 0.0, float("inf")
        for cr in cand_rot:
            c, s = math.cos(cr), math.sin(cr)
            R = np.array([[c, -s], [s, c]])
            dra = da @ R.T
            C = np.sqrt(((dra[:, None, :] - db[None, :, :]) ** 2).sum(axis=2))
            sc = float(np.mean(np.min(C, axis=1)))
            if sc < best_score - 1e-12:
                best_rot, best_score = cr, sc
        rot = best_rot
    c_, s_ = math.cos(rot), math.sin(rot)
    R_est = np.array([[c_, -s_], [s_, c_]])
    da_rot = da @ R_est.T
    cost = np.sqrt(((da_rot[:, None, :] - db[None, :, :]) ** 2).sum(axis=2))
    gpairs: List[Tuple[int, int]] = []
    try:
        from scipy.optimize import linear_sum_assignment
        c_half = 0.5 * c_out
        big = np.full((n_a + n_b, n_b + n_a), c_out * 10.0,
                      dtype=np.float64)
        big[:n_a, :n_b] = cost
        for i in range(n_a):
            big[i, n_b + i] = c_half
        for j in range(n_b):
            big[n_a + j, j] = c_half
        big[n_a:, n_b:] = 0.0
        r_ind, c_ind = linear_sum_assignment(big)
        gpairs = [(int(r), int(c)) for r, c in zip(r_ind, c_ind)
                  if r < n_a and c < n_b and cost[r, c] <= c_out]
    except (ImportError, ValueError, np.linalg.LinAlgError):
        used_b = set()
        for i in np.argsort(cost.min(axis=1), kind="stable"):
            j = int(np.argmin(cost[int(i)]))
            if j not in used_b and cost[int(i), j] <= c_out:
                gpairs.append((int(i), j))
                used_b.add(j)
    if not gpairs:
        return _pack(0.5, rot_val=rot)
    #: geometry-only alignment residual -> independent reliability r_geom
    gi = np.asarray([p[0] for p in gpairs], dtype=int)
    gj = np.asarray([p[1] for p in gpairs], dtype=int)
    _res_geo = np.linalg.norm(da_rot[gi] - db[gj], axis=1)
    _med_geo = float(np.median(_res_geo)) if len(_res_geo) else float("inf")
    _sr_geo = max(float(getattr(pm_a, "support_radius", 1.0)) / ext, 1e-9)
    r_geom_geo = (float(np.clip(math.exp(-_med_geo / _sr_geo), 0.0, 1.0))
                  if math.isfinite(_med_geo) else 0.0)
    ids_a = getattr(pm_a, "place_ids", None)
    ids_b = getattr(pm_b, "place_ids", None)
    if ids_a is None:
        for _g in geoms_a.values():
            if getattr(_g, "place_ids", None):
                ids_a = _g.place_ids
                break
    if ids_b is None:
        for _g in geoms_b.values():
            if getattr(_g, "place_ids", None):
                ids_b = _g.place_ids
                break
    if ids_a is None or ids_b is None:
        return _pack(0.5, r_geom_geo, rot, len(gpairs))
    match_ids = {str(ids_a[i]): str(ids_b[j]) for i, j in gpairs}
    pair_pids = [(str(ids_a[i]), str(ids_b[j])) for i, j in gpairs]
    typed_geom: Dict[str, float] = {}
    co_present_geom: Dict[str, float] = {}
    any_assert = False
    for ch in CHANNELS:
        tot = ceil = 0.0
        gn = asserted = 0
        for pid, pjd in pair_pids:
            for ea in idx_a[ch].get(pid, ()):
                x = match_ids.get(ea.b)
                if x is None:
                    continue
                asserted += 1
                any_assert = True
                best_geom = 0.0
                w_geom = 0.0
                cands = target_b[ch].get((pjd, x), () if target_b is not None
                                        else ())
                if target_b is None:
                    cands = (eb for eb in idx_b[ch].get(pjd, ())
                             if eb.b == x)
                for eb in cands:
                    parts = _edge_parts(ea, eb, ratio=1.0,
                                        kind_mode=kind_mode)
                    #: [1C.2 bearing-frame fix] GeometryEdge.bearing is
                    #: already canonical -- measured in the source
                    #: place's directed frame (continuity Directed
                    #: Frame Rule) -- so it is rotation-invariant and
                    #: must be compared DIRECTLY (audit 1A removed the
                    #: old `bearing + rot` loophole for exactly this
                    #: reason).  The former max(direct, eb.bearing-rot)
                    #: fallback double-rotated and let wrong bearings
                    #: pass whenever they matched under the shift.
                    #: `rot` still serves the anchor-cloud alignment
                    #: above; it must not touch edge bearings.
                    b_ag = float(parts["bearing"])
                    ag_geom = b_ag * parts["distance_ratio"]
                    if ag_geom > best_geom:
                        best_geom = ag_geom
                    wg = min(geometry_only_weight(ea),
                             geometry_only_weight(eb))
                    if wg > w_geom:
                        w_geom = wg
                if w_geom > 0.0:
                    tot += w_geom * best_geom
                    ceil += w_geom
                    gn += 1
        typed_geom[ch] = tot / max(ceil, 1e-9)
        co_present_geom[ch] = (gn / asserted) if asserted else 0.0
    if not any_assert:
        return _pack(0.5, r_geom_geo, rot, len(gpairs))
    conf_val = float(0.5 * (float(np.mean([co_present_geom[ch]
                                          for ch in CHANNELS]))
                            + float(np.mean([typed_geom[ch]
                                             for ch in CHANNELS]))))
    return _pack(conf_val, r_geom_geo, rot, len(gpairs))


def _alignment_reliability(pairs, pm_a, pm_b, A, t, ca) -> float:
    """[Build A3] Geometry reliability from the alignment residual itself.

    ``r_geom = exp(-median residual / support_radius)`` in [0, 1]: 1 when the
    fitted warp reproduces the matched anchors, dropping as residual grows.
    Replaces edge-count reliability (EDGE_SMOOTH = 10.0) in the topology
    blend and is reported explicitly on the result.
    """
    if A is None or not pairs:
        return 0.0
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    ii = np.asarray([p[0] for p in pairs], dtype=int)
    jj = np.asarray([p[1] for p in pairs], dtype=int)
    try:
        res = np.linalg.norm(_warp(pa_xy[ii], np.asarray(A, dtype=np.float64),
                                   np.asarray(t, dtype=np.float64),
                                   np.asarray(ca, dtype=np.float64)) - pb_xy[jj],
                             axis=1)
    except (ValueError, TypeError, IndexError, np.linalg.LinAlgError):
        return 0.0
    med = float(np.median(res)) if len(res) else float("inf")
    if not math.isfinite(med):
        return 0.0
    sr = max(float(getattr(pm_a, "support_radius", 1.0)), 1e-9)
    return float(np.clip(math.exp(-med / sr), 0.0, 1.0))


def _score(pairs, za, zb, pm_a, pm_b, geoms_a, geoms_b, a_matrix=None,
           coverage_mode: str = "multiply",
           edge_weight_mode: str = "coupled",
           kind_mode: str = "strict",
           vsim: Optional[VS.VariableSimilarity] = None,
           vsim_mode: str = "fixed",
           diagnostics: bool = False,
           kernel_mode: str = KERNEL_MODE,
           temperatures: Optional[Mapping[str, float]] = None,
           sharpening: float = 1.0,
           use_struct_floor: bool = False,
           coverage_llr=None,
           rel_pool: str = "mean",
           rel_use_warp: bool = True,
           rel_max_pairs: Optional[int] = None,
           count_missing_edges: bool = False,
           rel_holdout: bool = False,
           channel_fuse_mode: str = "linear",
           idx_a=None, idx_b=None, target_b=None,
           r_geom: Optional[float] = None,
           repetition_a: Optional[Mapping[str, float]] = None,
           repetition_b: Optional[Mapping[str, float]] = None,
           repetition_weighting: bool = False,
           query_self: Optional[QW.QuerySelfWeights] = None,
           motif_score: float = 0.0,
           motif_weight: float = 0.25,
           active_channels: Sequence[str] = CHANNELS,
           unified_fusion: bool = False,
           unified_coverage: bool = False,
           channel_curves=None,
           combo_weights=None,
           model_prior=None,
           condition_confidence=None,
           coverage_llr_weight: float = 1.0
           ) -> Dict[str, Any]:
    """[AUDIT 4] Combined separable similarity + TYPED continuity agreement at
    the SAME pairs, coverage-balanced.

    Typed topology: a matched A edge (i -> t) is compared against the B edge
    leaving j toward the matched partner M(t) -- kind family, bearing
    consistency mod 2pi (pose-aware), continuous distance-ratio agreement,
    lighter weight and extra-structure terms (sign/contrast/turn).  Never an
    untyped neighbour-ID set.

    Coverage: every channel score is multiplied by sqrt(cov_a * cov_b), so a
    few lucky pairs among 150 Places cannot masquerade as a high-quality
    match (4/150 coverage caps a channel at 0.16 even with perfect
    agreement).

    [audit 1A] node and typed terms are returned separately (``node`` /
    ``topology``) and blended with TOPO_LAMBDA (scaled by comparable-edge
    support) -- never max().  ``topology`` is the salience-REALISED typed
    agreement (sum of agreements / sum of asserted edge weights), which
    keeps light-edge channels from being capped by their own weights.
    """
    n_a = max(len(pm_a.places), 1)
    n_b = max(len(pm_b.places), 1)
    if r_geom is None:
        if a_matrix is not None and pairs:
            _pa_xy0 = np.asarray([p.anchor for p in pm_a.places],
                                 dtype=np.float64)
            _ca0 = np.median(_pa_xy0, axis=0)
            _t0 = np.zeros(2, dtype=np.float64)
            try:
                _pb_xy0 = np.asarray([p.anchor for p in pm_b.places],
                                     dtype=np.float64)
                _ii0 = np.asarray([p[0] for p in pairs], dtype=int)
                _jj0 = np.asarray([p[1] for p in pairs], dtype=int)
                _t0 = np.mean(_pb_xy0[_jj0]
                              - _warp(_pa_xy0[_ii0],
                                      np.asarray(a_matrix, dtype=np.float64),
                                      np.zeros(2), _ca0), axis=0)
            except (ValueError, TypeError, IndexError, np.linalg.LinAlgError):
                pass
            r_geom = _alignment_reliability(pairs, pm_a, pm_b,
                                            a_matrix, _t0, _ca0)
        else:
            r_geom = 1.0
    r_geom = float(np.clip(float(r_geom), 0.0, 1.0))
    ids_a = pm_a.place_ids
    ids_b = pm_b.place_ids
    match_ab = {int(i): int(j) for i, j in pairs}
    match_ids = {str(ids_a[int(i)]): str(ids_b[int(j)]) for i, j in pairs}
    pair_pids = [(str(ids_a[int(i)]), str(ids_b[int(j)])) for i, j in pairs]
    #: [Build A3-patch] per-pair figure weight = min(endpoint weights) so a
    #: low-weight backdrop match barely changes the score.  Cluttered-border
    #: abstention has weight 1.0 for every Place and is therefore unchanged.
    _fw_a = np.asarray([float(getattr(p, "figure_weight", 1.0))
                        for p in pm_a.places], dtype=np.float64)
    _fw_b = np.asarray([float(getattr(p, "figure_weight", 1.0))
                        for p in pm_b.places], dtype=np.float64)
    def _rep_vectors(rep, pm, n):
        """Per-channel repetition vectors (isolated; never cross-channel)."""
        if not repetition_weighting:
            return {ch: np.ones(n, dtype=np.float64) for ch in CHANNELS}
        if rep is None:
            by = QW.repetition_weights_by_channel(pm)
        elif isinstance(rep, Mapping) and rep and isinstance(
                next(iter(rep.values())), Mapping):
            by = rep
        elif isinstance(rep, Mapping):
            by = {ch: rep for ch in CHANNELS}
        else:
            by = QW.repetition_weights_by_channel(pm)
        return {ch: np.asarray(
            [float(by.get(ch, {}).get(p.place_id, 1.0))
             if isinstance(by.get(ch), Mapping) else 1.0
             for p in pm.places], dtype=np.float64) for ch in CHANNELS}

    _rep_by_a = _rep_vectors(repetition_a, pm_a, n_a)
    _rep_by_b = _rep_vectors(repetition_b, pm_b, n_b)
    _q_place = np.ones(n_a, dtype=np.float64)
    _q_node_by_ch = {ch: np.ones(n_a, dtype=np.float64) for ch in CHANNELS}
    if query_self is not None:
        _q_place = np.asarray([float(query_self.placement_weights.get(p.place_id, 1.0))
                               for p in pm_a.places], dtype=np.float64)
        _q_by = getattr(query_self, "node_weights_by_channel", None) or {}
        for ch in CHANNELS:
            src = _q_by.get(ch, query_self.node_weights)
            if not isinstance(src, Mapping):
                src = query_self.node_weights
            _q_node_by_ch[ch] = np.asarray(
                [float(src.get(p.place_id, 1.0)) for p in pm_a.places],
                dtype=np.float64)
    #: [Build F] figure_weight is derived from border/colour contrast.  It
    #: may weight COLOUR/foreground pooling only; non-colour channels use raw
    #: repetition/query weights so colour cannot leak into them.
    pair_fw = {}
    for ch in CHANNELS:
        if ch == "COLOUR":
            pair_fw[ch] = np.asarray([
                min(max(_fw_a[int(i)], 0.0) * _rep_by_a[ch][int(i)],
                    max(_fw_b[int(j)], 0.0) * _rep_by_b[ch][int(j)])
                * max(_q_node_by_ch[ch][int(i)], 0.0)
                * max(_q_place[int(i)], 0.0)
                for i, j in pairs], dtype=np.float64) if pairs else np.zeros(0)
        else:
            pair_fw[ch] = np.asarray([
                min(max(_rep_by_a[ch][int(i)], 0.0),
                    max(_rep_by_b[ch][int(j)], 0.0))
                * max(_q_node_by_ch[ch][int(i)], 0.0)
                for i, j in pairs], dtype=np.float64) if pairs else np.zeros(0)

    #: [Part 3] v1-only: COLOUR never abstains (the v2 colour[7]
    #: abstention mask and its mean-exclusion died with v2).
    _col_abst_a = np.zeros(n_a, dtype=bool)
    _col_abst_b = np.zeros(n_b, dtype=bool)
    _is_v2 = False
    _pair_col_ok = np.array(
        [not (_col_abst_a[int(i)] or _col_abst_b[int(j)])
         for i, j in pairs], dtype=bool) if pairs else np.zeros(0, bool)
    colour_abstained_frac = (float(1.0 - _pair_col_ok.mean())
                             if _pair_col_ok.size else 0.0)
    colour_pairs_n = int(_pair_col_ok.sum()) if _pair_col_ok.size else 0

    def _pair_mean(vals, ch=None) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        if not arr.size:
            return 0.0
        w = pair_fw.get(ch) if ch is not None else None
        if w is None:
            w = np.mean([pair_fw[c] for c in CHANNELS], axis=0)
        if ch == "COLOUR" and _is_v2 and _pair_col_ok.size == arr.size:
            #: [Build F3 / #2] denominator excludes abstained pairs
            w = np.asarray(w, dtype=np.float64) * _pair_col_ok.astype(float)
            arr = arr * _pair_col_ok.astype(float)
            wsum = float(w.sum()) if w.size == arr.size else 0.0
            if wsum > 1e-12:
                return float(np.sum(arr * w) / wsum)
            return 0.0
        wsum = float(w.sum()) if w.size == arr.size else 0.0
        if wsum > 1e-12:
            return float(np.sum(arr * w) / wsum)
        return float(np.mean(arr))

    cov_a = len(match_ab) / n_a
    cov_b = len(set(match_ab.values())) / n_b
    coverage = math.sqrt(cov_a * cov_b)
    if temperatures is None:
        try:
            _ver = CT.descriptor_version_for_dims(
                {ch: int(np.asarray(za[ch]).shape[1]) for ch in CHANNELS})
            temps = CT.readout_temperature_for(_ver)
        except (ValueError, KeyError):
            temps = READOUT_TEMPERATURE
    else:
        temps = temperatures
    sharp = float(sharpening)

    means: Dict[str, float] = {}
    vnode: Dict[str, float] = {}
    vsim_active = vsim is not None and vsim_mode != "fixed"
    for ch in CHANNELS:
        if not pairs:
            means[ch] = 0.0
            if vsim_active:
                vnode[ch] = 0.0
            continue
        #: [v2 fix] raw ``node`` stays the UNTOUCHED shipped kernel value in
        #: every mode; vsim node similarity is exposed separately below.
        #: [Build B2] query-only feature weights apply per dimension using
        #: only the query view's own reliability (target only supplies values).
        #: [Part 2C-IND / Part 3] agreement over feature dims only:
        #: metadata slots (v1 BOUNDARY strength, v1 COLOUR anchor LAB
        #: + coarse chroma) never enter the distance.  A full-width
        #: qfw is sliced to the same feature dims so its per-dimension
        #: query weights survive instead of silently falling back to
        # the unweighted dim_agreement.
        _fd = CT.feature_dims(ch)
        if za[ch].ndim == 2 and za[ch].shape[1] == int(CT.READOUT_DIMS_V1[ch]):
            _za_ch = za[ch][:, list(_fd)]
            _zb_ch = zb[ch][:, list(_fd)]
        else:
            _za_ch = za[ch]
            _zb_ch = zb[ch]
            _fd = None
        if query_self is not None:
            qfw = np.asarray(query_self.feature_weights.get(ch, ()),
                             dtype=np.float64)
            if _fd is not None and qfw.size == za[ch].shape[1]:
                qfw = qfw[list(_fd)]
            sw = float(qfw.sum()) if qfw.size else 0.0
            qvals = []
            for i, j in pairs:
                a = np.asarray(_za_ch[i], dtype=np.float64)
                b = np.asarray(_zb_ch[j], dtype=np.float64)
                d2 = (a - b) ** 2
                if qfw.size == d2.size and sw > 1e-12:
                    if kernel_mode == "legacy":
                        qv = math.exp(-float(np.dot(qfw, d2)) /
                                      (sw * float(temps[ch])))
                    else:
                        qv = float(np.dot(qfw, np.exp(-d2 / float(temps[ch]))) /
                                   sw)
                else:
                    qv = dim_agreement(a, b, temps[ch], kernel_mode)
                qvals.append(float(qv))
            mval = _pair_mean(qvals, ch)
        else:
            mval = _pair_mean([
                dim_agreement(_za_ch[i], _zb_ch[j], temps[ch], kernel_mode)
                for i, j in pairs], ch)
        if sharp != 1.0:
            mval = float(max(0.0, min(1.0, mval)) ** sharp)
        means[ch] = mval
        if vsim_active:
            #: [v2 / Req 5+6] per-dimension weighted, tolerance-scaled
            #: UNMODULATED vsim node agreement (vsim_node).
            #: [1B.1] feature-sliced rows (VS also slices internally
            #: as the choke point; this keeps the vnode path explicit).
            vnode[ch] = _pair_mean([
                VS.channel_similarity(_za_ch[i], _zb_ch[j], vsim, ch)
                for i, j in pairs], ch)

    typed = {ch: 0.0 for ch in CHANNELS}
    edge_n = {ch: 0 for ch in CHANNELS}
    edge_asserted = {ch: 0 for ch in CHANNELS}  # endpoint-matched assertions
    edge_asserted_total = {ch: 0 for ch in CHANNELS}
    edge_evaluated = {ch: 0 for ch in CHANNELS}  # best_parts updates
    #: [v2] per-channel mean geometry terms of the matched edges (the REAL
    #: bearing / distance_ratio / extra / co_present_frac signals fed to
    #: VS.edge_similarity; ``typed`` is the composite agreement, not "extra").
    edge_acc = {ch: {"bearing": 0.0, "distance_ratio": 0.0, "extra": 0.0}
                for ch in CHANNELS}
    #: [M70 Pack 1 / A5] PURE-GEOMETRY confidence accumulators, computed
    #: REGARDLESS of edge_weight_mode: edge weighting AND co-presence gating
    #: both use ``geometry_only_weight`` (never the readout-coupled
    #: ``min(ea.weight, eb.weight)``), and the agreement is
    #: ``bearing * distance_ratio`` ONLY -- zero node-readout weights, zero
    #: ``_extra_agreement`` readout keys (d_opponent_a/b, delta_e, ...).
    #: ``conf`` is therefore bit-identical when node readouts change and the
    #: coupled edge weights are recomputed on the same geometry.
    geom_tot = {ch: 0.0 for ch in CHANNELS}
    geom_ceil = {ch: 0.0 for ch in CHANNELS}
    geom_n = {ch: 0 for ch in CHANNELS}
    kind_acc = {ch: {} for ch in CHANNELS}
    if idx_a is None:
        idx_a = _typed_indexes(geoms_a)
    if idx_b is None:
        idx_b = _typed_indexes(geoms_b)
    if target_b is None and geoms_b is not None:
        target_b = _typed_target_indexes(geoms_b)
    if idx_a is not None and idx_b is not None and pairs:
        _, ratio = (_pose_ratio(a_matrix, pm_a, pm_b) if a_matrix is not None
                    else (0.0, 1.0))
        for ch in CHANNELS:
            a_out, b_out = idx_a[ch], idx_b[ch]
            tot = 0.0
            ceil = 0.0
            n_edges = 0
            n_asserted = 0
            n_asserted_all = 0
            n_evaluated = 0
            for pid, pjd in pair_pids:
                for ea in a_out.get(pid, ()):
                    n_asserted_all += 1
                    x = match_ids.get(ea.b)
                    if x is None:
                        #: [audit 1A] unmatched target endpoint: no
                        #: corresponding B edge can exist -- no signal,
                        #: so it is SKIPPED instead of counting 0.
                        continue
                    best = 0.0
                    best_parts = None
                    w_comp = 0.0
                    #: [M70 Pack 1 / A5] geometry-only gate + best pure-
                    #: geometric agreement, tracked INDEPENDENTLY of the
                    #: coupled w_comp above.
                    w_geom = 0.0
                    best_geom = 0.0
                    #: corresponding B edge leaves the matched partner j
                    #: toward the matched target x (typed, not ID-set)
                    if target_b is not None:
                        cands = target_b[ch].get((pjd, x), ())
                    else:
                        cands = (eb for eb in b_out.get(pjd, ())
                                 if eb.b == x)
                    saw_cand = False
                    for eb in cands:
                        saw_cand = True
                        parts = _edge_parts(ea, eb, ratio=ratio,
                                            kind_mode=kind_mode)
                        ag = parts["agreement"]
                        if ag > best:
                            best = ag
                            best_parts = parts
                        #: [M70 Pack 1 / A5] pure geometry: bearing and
                        #: distance_ratio only -- never the extra terms
                        #: (d_opponent_a/b, delta_e, ... are readout-
                        #: derived) and never any node agreement.
                        ag_geom = parts["bearing"] * parts["distance_ratio"]
                        if ag_geom > best_geom:
                            best_geom = ag_geom
                        wg = min(geometry_only_weight(ea),
                                 geometry_only_weight(eb))
                        if wg > w_geom:
                            w_geom = wg
                        #: [P0-4] salience pairing is tracked HERE, once
                        #: per A-edge: the strongest min(w_a, w_b) across
                        #: candidate B edges (a light B edge no longer
                        #: caps every comparison inside _edge_agreement).
                        #: [v2 / section 4.3] geometry_only drops the salience
                        #: weight entirely (weights embed node readout agr), so
                        #: edge geometry can be ablated without that coupling.
                        #: [v2 Batch3] geometry_only uses REAL geometry-only
                        #: weights (distance decay + geometric alignment,
                        #: zero readout affinity); coupled is unchanged.
                        w_b = (wg
                               if edge_weight_mode == "geometry_only"
                               else min(float(ea.weight), float(eb.weight)))
                        w_comp = max(w_comp, w_b)
                    #: matched target with no B edge stays 0 -- a genuine
                    #: typed mismatch (A asserts continuity, B has none);
                    #: an edge with no salience (w_comp <= 0) carries no
                    #: signal at all and is skipped entirely.
                    #: [honesty note] the skip means the realised typed
                    #: score measures agreement GIVEN CO-PRESENCE of a
                    #: salient B edge -- absent/zero-salience edges are
                    #: NOT counted as disagreements.  co_present_frac =
                    #: n_edges / n_asserted records how much was skipped.
                    n_asserted += 1
                    #: [M70 Pack 1 / A5] the PURE-GEOMETRY conf pass is
                    #: gated on geometry-only co-presence (w_geom > 0) and
                    #: runs BEFORE the coupled w_comp skip, so it never
                    #: inherits the readout-coupled gate.
                    if w_geom > 0.0:
                        geom_tot[ch] += w_geom * best_geom
                        geom_ceil[ch] += w_geom
                        geom_n[ch] += 1
                    if w_comp <= 0.0:
                        #: [v2 fix] a matched target with NO B edge is a
                        #: genuine missing-edge event, never scored into
                        #: ``typed``: co_present_frac is the single
                        #: missing-edge signal in EVERY edge_weight_mode.
                        if count_missing_edges:
                            w_miss = float(ea.weight) if edge_weight_mode != "geometry_only" else geometry_only_weight(ea)
                            if w_miss > 0.0:
                                ceil += w_miss
                                n_edges += 1
                        continue
                    tot += w_comp * best
                    ceil += w_comp
                    n_edges += 1
                    kind_acc[ch][ea.kind] = (kind_acc[ch].get(ea.kind, 0.0)
                                             + w_comp)
                    if best_parts is not None:
                        n_evaluated += 1
                        edge_acc[ch]["bearing"] += best_parts["bearing"]
                        edge_acc[ch]["distance_ratio"] += best_parts["distance_ratio"]
                        edge_acc[ch]["extra"] += best_parts["extra"]
                    elif saw_cand:
                        #: [Audit] candidate B edges existed (w_comp > 0
                        #: above) but EVERY agreement was 0.0, so
                        #: best_parts stayed None and the edge silently
                        #: vanished from the edge_acc means.  Count it as
                        #: evaluated with literal 0.0 terms -- do NOT
                        #: populate edge_acc from an (incompatible-kind)
                        #: candidate's parts.
                        n_evaluated += 1
                        edge_acc[ch]["bearing"] += 0.0
                        edge_acc[ch]["distance_ratio"] += 0.0
                        edge_acc[ch]["extra"] += 0.0
            typed[ch] = tot / max(ceil, 1e-9)
            edge_n[ch] = n_edges
            edge_asserted[ch] = n_asserted
            edge_asserted_total[ch] = n_asserted_all
            edge_evaluated[ch] = n_evaluated
            if n_evaluated:
                for k in edge_acc[ch]:
                    edge_acc[ch][k] /= float(n_evaluated)

    #: [audit 1A] node readout similarity and typed edge agreement are
    #: COMBINED (never max()): max() discarded the typed term whenever it
    #: fell below the node term -- which was nearly always, since
    #: unmatched endpoints used to be counted as 0.  The blend weight is
    #: TOPO_LAMBDA scaled smoothly by comparable-edge support, so a
    #: channel with no usable edges scores on its node readout alone.
    #: [M13] arithmetic mean of complementary channel evidence (see
    #: ``comb`` for why this differs from the proposal-vote geometric).
    co_present = {ch: (edge_n[ch] / edge_asserted[ch]
                       if edge_asserted[ch] else 0.0)
                  for ch in CHANNELS}
    edge_terms = {ch: {"bearing": edge_acc[ch]["bearing"],
                       "distance_ratio": edge_acc[ch]["distance_ratio"],
                       "extra": edge_acc[ch]["extra"],
                       "co_present_frac": co_present[ch]}
                  for ch in CHANNELS}
    #: B1 per-edge-kind parameters use the dominant evaluated kind per
    #: channel (ties broken deterministically by kind name).
    kind_choice = {
        ch: (max(kind_acc[ch].items(), key=lambda kv: (kv[1], kv[0]))[0]
             if kind_acc[ch] else None)
        for ch in CHANNELS}
    #: [M70 Pack 1 / A5] PURE-GEOMETRY structure confidence (exposed as
    #: ``conf``): 0.5 * (mean geometry-only co-presence + mean geometry-only
    #: typed agreement), where both sides are accumulated with
    #: ``geometry_only_weight`` gating/weighting and ``bearing *
    #: distance_ratio`` agreement only.  ZERO node-readout influence, ZERO
    #: ``_extra_agreement`` readout keys, independent of edge_weight_mode.
    #: 0.5 (neutral) when no typed edges exist at all.
    #: [Build A3] conf is computed by an INDEPENDENT geometry-only matching
    #: pass -- never from the readout-driven correspondence below.
    _geo_stats = (_geometry_only_conf(pm_a, pm_b, geoms_a, geoms_b,
                                      kind_mode=kind_mode, return_stats=True)
                  if geoms_a is not None and geoms_b is not None else None)
    conf = (_geo_stats["conf"] if _geo_stats is not None else 0.5)
    #: [Build B1] leakage invariant: r_geom used for scoring/modulation
    #: comes from the independent geometry-only pass when typed edges are
    #: present, so scrambling node readouts cannot change it.  Fall back to
    #: the caller's alignment residual only when no geometry-only match
    #: exists (e.g. edge-free unit tests).
    if _geo_stats is not None and _geo_stats.get("n_pairs", 0) > 0:
        r_geom = float(_geo_stats["r_geom"])
    #: [v2 design fix / B1] structure modulation uses INDEPENDENT relational
    #: evidence (pure-geometry ``conf`` above -- never the node readouts it
    #: would modulate, and never readout-coupled edges).  Tolerance changes
    #: are shared per feature-group channel and shrink smoothly toward 1.0
    #: when matched support is low.  Raw ``node``/``topology`` stay intact.
    if vsim_active and vsim_mode == "structure_modulated":
        mod_support = float(len(pairs))
        mod_means = {ch: _pair_mean([
            VS.channel_similarity(za[ch][i], zb[ch][j], vsim, ch,
                                  confidence=conf, support=mod_support)
            for i, j in pairs], ch) for ch in CHANNELS}
    elif vsim_active:
        mod_means = dict(vnode)
    else:
        mod_means = means
    by_channel: Dict[str, float] = {}
    blended: Dict[str, float] = {}
    es_ch: Dict[str, float] = {}
    #: [Build A3] topology blend scaled by explicit residual reliability
    #: r_geom (not the old EDGE_SMOOTH = 10.0 edge-count proxy).
    for ch in CHANNELS:
        lam = (TOPO_LAMBDA * r_geom * edge_n[ch] / (edge_n[ch] + 1.0)
               if idx_a is not None and idx_b is not None else 0.0)
        if query_self is not None:
            w = query_self.edge_weights.get(ch, 1.0)
            lam = w * lam / (1.0 - lam + w * lam)
        if vsim_active:
            #: [v2 fix] ALL FOUR real geometry terms (bearing, distance_ratio,
            #: extra, co_present_frac) enter edge_similarity cleanly.  The
            #: composite ``typed`` agreement is NOT mislabeled as "extra".
            es = VS.edge_similarity(edge_terms[ch], vsim,
                                    kind=kind_choice[ch])
            es_ch[ch] = es
            blended[ch] = (1.0 - lam) * mod_means[ch] + lam * es
        else:
            es_ch[ch] = typed[ch]
            blended[ch] = (1.0 - lam) * means[ch] + lam * typed[ch]
        if coverage_llr is not None or unified_fusion:
            #: [Build F2] calibrated coverage enters additively in logit
            #: space after fusion (no multiplicative veto / hard floor).
            #: [Build L / #9] unified fusion likewise NEVER multiplies
            #: by coverage (even with no coverage curve supplied):
            #: coverage would double-count pair survival against the
            #: per-channel LLRs.
            by_channel[ch] = blended[ch]
        elif coverage_mode == "multiply":
            by_channel[ch] = blended[ch] * coverage
        else:
            #: [P0-6c] coverage is a SEPARATE reported term -- never
            #: multiplied into the similarity (still in the result dict)
            by_channel[ch] = blended[ch]
    weights = {ch: (vsim.channel_weights.get(ch, 1.0) if vsim_active else 1.0)
               * (query_self.channel_weights.get(ch, 1.0) if query_self else 1.0)
               for ch in CHANNELS}
    #: [Build F3b] a fully-abstained v2 COLOUR (``colour_pairs_n == 0``
    #: over non-empty pairs) carries NO evidence: exclude it from fusion
    #: entirely instead of dragging ``final`` down with a fabricated 0.0.
    #: ``by_channel["COLOUR"]`` / ``node["COLOUR"]`` stay 0.0 diagnostics;
    #: ``abstained_channels`` records the exclusion.  If every active
    #: channel abstains, ``final`` is 0.0 (never a divide by zero).
    abstained_channels: List[str] = []
    fuse_channels = list(active_channels)
    if (_is_v2 and pairs and colour_pairs_n == 0
            and "COLOUR" in fuse_channels):
        fuse_channels.remove("COLOUR")
        abstained_channels.append("COLOUR")
    unified_sum = None
    if not pairs or not fuse_channels:
        final = 0.0
    elif unified_fusion:
        #: [Build J / L4] unified single-multiplication fusion.  The
        #: legacy ``weights`` dict (vsim x query-self) and
        #: robust_fuse_channels are deliberately NOT consulted here:
        #: stacking them on top of model_prior*conf*combo would
        #: double-count the same channel evidence (non-stacking).
        if not channel_curves:
            raise ValueError(
                "unified_fusion requires per-channel LLR curves")
        unified_sum = _unified_channel_sum(
            by_channel, fuse_channels, channel_curves, combo_weights,
            model_prior, condition_confidence)
        final = float(1.0 / (1.0 + math.exp(
            -max(min(unified_sum, 60.0), -60.0))))
    elif vsim_active or query_self is not None:
        final = VS.robust_fuse_channels(
            {ch: by_channel[ch] for ch in fuse_channels}, weights, channel_fuse_mode=(channel_fuse_mode if vsim_active
                                                   else "linear"))
    else:
        final = float(np.mean([by_channel[ch] for ch in fuse_channels]))
    coverage_base = float(final)
    if unified_fusion:
        if unified_coverage and coverage_llr is not None \
                and unified_sum is not None:
            #: ablation only: coverage LLR as one additive term inside
            #: the unified sum (off = Part 1A-affected path bypassed).
            _logit = max(min(unified_sum, 60.0), -60.0) \
                + float(coverage_llr_weight) \
                * float(coverage_llr.score(coverage))
            final = float(1.0 / (1.0 + math.exp(
                -max(min(_logit, 60.0), -60.0))))
    elif coverage_llr is not None:
        #: additive calibrated coverage LLR in log domain; chance at 0
        #: [Build J / Part 1A] ``coverage_llr_weight`` temperature-scales
        #: the term (default 1.0 = legacy bit-identical).  The warm-gap
        #: trace showed the unweighted term flips 7/24 warm queries:
        #: warm positives lose surviving pairs to the dustbin while a
        #: dense false candidate crosses the fitted curve's high-
        #: coverage cliff (+1.06 logit at coverage >= ~0.86) -- an
        #: intended penalty miscalibrated under corruption, ablated
        #: here (weight 0) and bypassed by unified fusion.
        p_cov = min(max(float(final), 1e-6), 1.0 - 1e-6)
        logit = math.log(p_cov / (1.0 - p_cov)) \
            + float(coverage_llr_weight) * float(coverage_llr.score(coverage))
        final = float(1.0 / (1.0 + math.exp(-max(min(logit, 60.0), -60.0))))
    #: [root-cause fix] a severe STRUCTURE collapse (an upside-down /
    #: antipodal pose) must not be averaged away by three saturated generic
    #: channels: below STRUCT_FLOOR the combined score damps toward 0.4x
    #: (at struct = 0), so an inverted match cannot outscore an upright one
    #: on uniform smooth objects.
    #: [Finding P] the floor tests the PRE-coverage blend: coverage already
    #: lives in by_channel, so a pose-valid match at 50% coverage used to
    #: be damped as if its STRUCTURE had collapsed.
    #: [M70 Pack 1] ``use_struct_floor=False`` ablates the damp entirely
    #: (default True keeps the audited baseline byte-for-byte).
    struct = blended["STRUCTURE"]
    #: [Build L / #9] post-sigmoid modifiers (struct floor, motif boost)
    #: are BYPASSED under unified fusion — the unified sum is the final
    #: score by definition; re-modifying it would stack a second
    #: weighting on top of prior*conf*combo*LLR.
    if use_struct_floor and not unified_fusion \
            and "STRUCTURE" in active_channels and struct < STRUCT_FLOOR:
        #: [Build F] Legacy opt-in ONLY; default False so STRUCTURE cannot
        #: veto the other three channels down to 0.4x.
        final *= (0.4 + 0.6 * struct / STRUCT_FLOOR)
    #: [Build B2] optional fitted 3-Place motif evidence blended into the
    #: final score only (never overwrites raw node/topology evidence).
    _motif_s = float(np.clip(float(motif_score), 0.0, 1.0))
    _motif_w = float(np.clip(float(motif_weight), 0.0, 1.0))
    if _motif_s > 0.0 and _motif_w > 0.0 and not unified_fusion:
        #: bounded additive boost: a high motif score helps weak/ambiguous
        #: matches without lowering an already-perfect match.
        final = final + _motif_w * _motif_s * (1.0 - final)
    #: [M3] co_present_frac = positive-weight evaluated edges / endpoint-
    #: matched asserted A-edges. Assertions whose target endpoint is not
    #: matched are reported separately as edge_asserted_total minus
    #: edge_endpoint_matched. `edge_evaluated` exactly counts best_parts
    #: updates, the denominator of the diagnostic edge-geometry means.
    #: [v2.3 Block E] direct pairwise relational term between matched Place
    #: pairs: bearing consistency + distance ratio, WITHOUT needing any
    #: surviving typed B edge.
    rel = 0.0
    if a_matrix is not None and len(pairs) >= 2:
        pa_xy_r = np.asarray([p.anchor for p in pm_a.places],
                             dtype=np.float64)
        pb_xy_r = np.asarray([p.anchor for p in pm_b.places],
                             dtype=np.float64)
        if rel_holdout:
            if len(pairs) >= 6:
                fit_p = pairs[::2]
                eval_p = pairs[1::2]
                ii = np.asarray([p[0] for p in fit_p])
                jj = np.asarray([p[1] for p in fit_p])
                ca_h = np.median(pa_xy_r[ii], axis=0)
                X = np.hstack([pa_xy_r[ii] - ca_h, np.ones((len(ii), 1))])
                if np.linalg.matrix_rank(X) >= 3:
                    sol, *_ = np.linalg.lstsq(X, pb_xy_r[jj], rcond=None)
                    A_half = sol[:2, :].T
                    if np.isfinite(A_half).all() and float(np.linalg.det(A_half)) > 0.0:
                        rel = _relational_term(eval_p, pa_xy_r, pb_xy_r, A_half,
                                               max_pairs=rel_max_pairs, pool=rel_pool,
                                               use_warp=rel_use_warp)
                    else:
                        rel = 0.0
                else:
                    rel = 0.0
            else:
                rel = 0.0
        else:
            rel = _relational_term(pairs, pa_xy_r, pb_xy_r, a_matrix,
                                   max_pairs=rel_max_pairs, pool=rel_pool,
                                   use_warp=rel_use_warp)
    #: [v2.3 Block E] coverage-aware node/edge stats for calibration/evidence
    #: (raw node/topology stay untouched for backward diagnostics).
    node_cov = {ch: float(means[ch] * coverage) for ch in CHANNELS}
    topology_cov = {ch: float(typed[ch] * coverage) for ch in CHANNELS}
    out = {"by_channel": by_channel, "node": dict(means),
           "topology": typed, "edge_n": dict(edge_n),
           "edge_asserted": dict(edge_asserted),
           "edge_asserted_total": dict(edge_asserted_total),
           "edge_endpoint_matched": dict(edge_asserted),
           "edge_evaluated": dict(edge_evaluated),
           "co_present_frac": co_present,
           #: [Build A3] independent geometry-only confidence + explicit
           #: alignment-residual reliability (not edge-count EDGE_SMOOTH).
           "conf": float(conf),
           "r_geom": float(r_geom),
           "node_cov": node_cov, "topology_cov": topology_cov,
           "matched_pair_count": int(len(pairs)),
           "relational": float(rel),
           "coverage": coverage,            "combined": final,
           #: [Build F3 / #2] abstention diagnostics (v2 COLOUR)
           "colour_abstained_frac": colour_abstained_frac,
           "colour_pairs_n": colour_pairs_n,
           #: [Build F3b] channels excluded from fusion (fully abstained)
           "abstained_channels": list(abstained_channels),
           "fuse_channels": list(fuse_channels),
           "coverage_base": coverage_base,
           "coverage_llr_applied": bool(coverage_llr is not None),
           "coverage_mode": ("llr" if coverage_llr is not None else coverage_mode),
           "edge_weight_mode": edge_weight_mode,
           "kind_mode": kind_mode, "vsim_mode": vsim_mode,
           "kernel_mode": kernel_mode,
           "edge_terms": edge_terms,
           "repetition_weighting": bool(repetition_weighting),
           "query_weighting": bool(query_self is not None),
           "motif_score": _motif_s,
           "motif_weight": _motif_w,
           "modulated": bool(vsim_active
                            and vsim_mode == "structure_modulated"),
           #: [Build J / L4] unified-fusion audit fields (additive only)
           "unified_fusion": bool(unified_fusion),
           "unified_coverage": bool(unified_fusion and unified_coverage),
           "unified_sum": (None if unified_sum is None
                           else float(unified_sum)),
           "coverage_llr_weight": float(coverage_llr_weight)}
    if vsim_active:
        #: [v2] explicit vsim outputs (raw ``node``/``topology`` stay untouched
        #: for LLR calibration): unmodulated vsim node, tolerance-modulated
        #: vsim node (== unmodulated when mode is learned_static), and the
        #: edge-similarity scalar per channel.
        out["vsim_node"] = dict(vnode)
        out["vsim_node_mod"] = dict(mod_means)
        out["vsim_edge"] = dict(es_ch)
    if diagnostics:
        #: [v2] per-dimension READOUT mean squared z-difference on matched
        #: pairs -- the feature matrix the variable-similarity fitter needs
        #: for per-feature tolerances/weights.  Same pair set as ``node``.
        #: [v2.3 Block B] also exposes every MATCHED PLACE pair's per-dim
        #: dz^2 so the fitter/tuner can score mean_place mean_d exp(-dz^2/T),
        #: exactly matching runtime instead of exp(-mean(dz^2)/T).
        mse = {}
        pair_dz: Dict[str, List[List[float]]] = {}
        for ch in CHANNELS:
            if not pairs:
                mse[ch] = [0.0] * za[ch].shape[1]
                pair_dz[ch] = []
                continue
            #: [Build L / #3a] abstained-COLOUR pairs (~_pair_col_ok,
            #: v2 colour[7] > 0.5 on either side) carry saturated
            #: placeholder features ((1/0.05)^2 = 400 spikes, fake 0.0
            #: matches): exclude them from COLOUR feature_mse entirely
            #: so they cannot pollute the vsim_v2 fit.  Other channels
            #: keep every pair (abstention is COLOUR-only by design).
            _keep = list(range(len(pairs)))
            if ch == "COLOUR" and _is_v2 and _pair_col_ok.size == len(pairs):
                _keep = [k for k in range(len(pairs)) if _pair_col_ok[k]]
                if not _keep:
                    mse[ch] = [0.0] * za[ch].shape[1]
                    pair_dz[ch] = []
                    continue
            acc = np.zeros(za[ch].shape[1], dtype=np.float64)
            rows_ch: List[List[float]] = []
            for k in _keep:
                i, j = pairs[k]
                d = (za[ch][i] - zb[ch][j]) ** 2
                acc += d
                rows_ch.append([float(v) for v in d])
            mse[ch] = [float(v) for v in (acc / len(_keep))]
            pair_dz[ch] = rows_ch
        out["feature_mse"] = mse
        out["feature_mse_pairs"] = pair_dz
    return out



```
