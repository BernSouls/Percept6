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

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)
from .correspondence_proposals import (TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND)
from .correspondence_proposals import _warp
from .correspondence_assign import (_pose_ratio, _typed_indexes,
                                    _typed_target_indexes)
from .correspondence_score import _edge_agreement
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


