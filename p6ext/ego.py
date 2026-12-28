"""L0: camera-free background motion. Never fits a transform to noise."""
import numpy as np
from .deform import fit_similarity_2d


def _spread(p, wh, grid=3, cells=4):
    c = np.clip((p / np.asarray(wh) * grid).astype(int), 0, grid - 1)
    return len({tuple(x) for x in c}) >= cells


def estimate_ego(prev, cur, background, image_wh, noise=0.35, min_n=12,
                 min_frac=0.3, iters=100, seed=0):
    """Returns ('static'|'moving'|'unobservable', (s,R,t) or None)."""
    ok = background & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    none = ("unobservable", None)
    if len(p) < min_n or not _spread(p, image_wh):
        return none

    def good(m):
        return m.sum() >= min_n and m.mean() >= min_frac and _spread(p[m], image_wh)

    mag = np.linalg.norm(c - p, axis=1)
    if np.median(mag) < noise:
        return ("static", (1.0, np.eye(2), np.zeros(2))) if good(mag <= 3 * noise) else none

    def inliers(T):
        s, R, t = T
        return np.linalg.norm(s * p @ R.T + t - c, axis=1) <= 3 * noise

    rng, best = np.random.default_rng(seed), np.zeros(len(p), bool)
    for _ in range(iters):
        i = rng.choice(len(p), 2, replace=False)
        T = fit_similarity_2d(p[i], c[i])
        if T is not None and 0.5 < T[0] < 2 and inliers(T).sum() > best.sum():
            best = inliers(T)
    if not good(best):
        return none
    T = fit_similarity_2d(p[best], c[best])
    if T is None or not good(inliers(T)):
        return none
    s, R, t = T
    q = p[inliers(T)]
    if np.median(np.linalg.norm(s * q @ R.T + t - q, axis=1)) < noise:
        return none
    return "moving", T
# ---- L0: ego regime, track masking and splitting ----
# [Build Z] appended from the cue-code draft; _ransac hardened against
# degenerate/collinear minimal samples (LinAlgError / non-finite models
# skip the sample instead of crashing the classifier).
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, Optional, Tuple


class EgoRegime(Enum):
    STATIC = 1
    PLANAR_2D = 2
    TRANSLATION_PARALLAX = 3
    UNOBSERVABLE = 4


@dataclass(frozen=True)
class EgoObs:
    regime: EgoRegime
    observable: bool
    transform_2d: Optional[tuple] = None        # (s, R, t); coarse only under parallax
    drift_valid: bool = False
    parallax_observable: bool = False
    parallax_score: float = 0.0
    confidence: float = 0.0
    abstain_reason: str = "ok"
    foe_xy: Optional[Tuple[float, float]] = None


def _ego_abstain(reason):
    return EgoObs(EgoRegime.UNOBSERVABLE, False, abstain_reason=reason)


def _hom(p):
    return np.c_[p, np.ones(len(p))]


def _hartley(p):
    c = p.mean(0)
    k = np.sqrt(2) / max(np.linalg.norm(p - c, axis=1).mean(), 1e-9)
    T = np.array([[k, 0, -k * c[0]], [0, k, -k * c[1]], [0, 0, 1.0]])
    return _hom(p) @ T.T, T


def _fit_h(a, b):
    na, Ta = _hartley(a)
    nb, Tb = _hartley(b)
    O = np.zeros_like(na)
    A = np.vstack([np.hstack([-na, O, nb[:, :1] * na]),
                   np.hstack([O, -na, nb[:, 1:2] * na])])
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    return np.linalg.inv(Tb) @ H @ Ta


def _err_h(H, a, b):
    q = _hom(a) @ H.T
    w = q[:, 2:]
    valid = np.abs(w[:, 0]) > 1e-12
    err = np.full(len(a), np.inf)
    err[valid] = np.linalg.norm(q[valid, :2] / w[valid] - b[valid], axis=1)
    return err


def _fit_f(a, b):
    na, Ta = _hartley(a)
    nb, Tb = _hartley(b)
    A = (nb[:, :, None] * na[:, None, :]).reshape(len(a), 9)
    U, S, Vt = np.linalg.svd(np.linalg.svd(A)[2][-1].reshape(3, 3))
    S[2] = 0
    return Tb.T @ (U @ np.diag(S) @ Vt) @ Ta


def _err_f(F, a, b):
    ha, hb = _hom(a), _hom(b)
    Fa, Fb = ha @ F.T, hb @ F
    den = (Fa[:, :2] ** 2).sum(1) + (Fb[:, :2] ** 2).sum(1)
    return np.abs((hb * Fa).sum(1)) / np.sqrt(np.maximum(den, 1e-18))


def _ransac(fit, err, a, b, k, thr, iters, rng):
    # [Build Z fix] degenerate/collinear minimal samples (singular
    # SVD, zero Hartley norm, non-finite model) skip cleanly.
    best_model, best = None, np.zeros(len(a), bool)
    for _ in range(iters):
        i = rng.choice(len(a), k, replace=False)
        try:
            model = fit(a[i], b[i])
            if model is None or not np.all(np.isfinite(model)):
                continue
            inl = err(model, a, b) <= thr
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        if inl.sum() > best.sum():
            best_model, best = model, inl
    if best.sum() >= k:
        try:
            model = fit(a[best], b[best])
            if model is not None and np.all(np.isfinite(model)):
                inl = err(model, a, b) <= thr
                if inl.sum() >= best.sum():
                    best_model, best = model, inl
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            pass
    return best_model, best


def classify_ego_regime(prev, cur, background, image_wh, *, noise_px=0.35, min_n=12,
                        min_frac=0.3, min_cells=4, iters=100, seed=0,
                        parallax_norm_px=8.0, gyro_omega=None) -> EgoObs:
    """gyro_omega is reserved: derotation needs a focal length, which is not an input."""
    prev, cur = np.asarray(prev, float), np.asarray(cur, float)
    ok = np.asarray(background, bool) & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    if len(p) < max(min_n, 8):
        return _ego_abstain("insufficient_background_tracks")
    if not _spread(p, image_wh, cells=min_cells):
        return _ego_abstain("insufficient_spread")

    state, T = estimate_ego(prev, cur, background, image_wh, noise=noise_px, min_n=min_n,
                            min_frac=min_frac, iters=iters, seed=seed)
    thr = 3 * noise_px
    # [Build Z8a L1] a successful similarity fit no longer
    # short-circuits unconditionally: a two-depth scene under a
    # lateral pan fits ONE similarity to the dominant plane with
    # frac well below 0.9, and the old code stamped PLANAR_2D and
    # never reached the H/F parallax test.  Short-circuit only on
    # a near-perfect fit (frac >= 0.9 AND median residual below
    # 2*noise); otherwise fall through to H/F and the STATIC/PLANAR
    # observation below survives as the fallback when F cannot
    # prove structured parallax (e.g. a tilted planar wall, whose
    # off-similarity residuals H absorbs -- never abstain there).
    fallback = None
    if state != "unobservable":
        s, R, t = T
        resid = np.linalg.norm(s * p @ R.T + t - c, axis=1)
        frac = float((resid <= thr).mean())
        regime = EgoRegime.STATIC if state == "static" else EgoRegime.PLANAR_2D
        # [Build Z9.5 F6] drift_valid only under the near-perfect
        # criterion: the fallback below survives as a REGIME LABEL
        # when H/F are inconclusive (Z8a L1), but stamping
        # drift_valid=True on a frac<<0.9 similarity made the
        # runner adopt it as THE ego transform (drift compensation
        # + dorsal drift residuals) -- a poor fit trusted as drift.
        _sim_trusted = bool(frac >= 0.9
                            and float(np.median(resid)) < 2 * noise_px)
        fallback = EgoObs(regime, True, T, drift_valid=_sim_trusted,
                          confidence=frac)
        if _sim_trusted:
            return fallback

    rng = np.random.default_rng(seed)
    n_iter = max(iters, 300)
    H, h_in = _ransac(_fit_h, _err_h, p, c, 4, thr, n_iter, rng)
    if H is None:
        return fallback if fallback is not None else _ego_abstain(
            "no_consistent_motion_model")
    if h_in.mean() >= 0.9:          # plane or pure rotation: depth is not observable
        return fallback if fallback is not None else _ego_abstain(
            "planar_or_rotation_degenerate")
    F, f_in = _ransac(_fit_f, _err_f, p, c, 8, thr, n_iter, rng)
    off = f_in & (_err_h(H, p, c) > thr)
    # A degenerate F (plane + a few outliers) cannot collect this many off-plane inliers.
    if F is None or f_in.mean() < 0.7 or off.sum() < max(8, int(0.15 * len(p))):
        return fallback if fallback is not None else _ego_abstain(
            "no_structured_parallax")

    score = float(min(1.0, np.median(_err_h(H, p[off], c[off])) / parallax_norm_px))
    e = np.linalg.svd(F.T)[2][-1]
    foe = (float(e[0] / e[2]), float(e[1] / e[2])) if abs(e[2]) > 1e-6 else None
    # [Build Z9.5 F6] coarse similarity from the F-INLIER set, not
    # all background points: under parallax the LSQ fit over both
    # planes is a mush intermediate; consumers (common-fate ego
    # compensation) need the dominant-plane motion.
    return EgoObs(EgoRegime.TRANSLATION_PARALLAX, True,
                  fit_similarity_2d(p[f_in], c[f_in]),
                  drift_valid=False, parallax_observable=True, parallax_score=score,
                  confidence=float(f_in.mean() * score), foe_xy=foe)


def _inside(mask, xy):
    finite = np.isfinite(xy).all(1)
    q = np.round(np.where(finite[:, None], xy, -1)).astype(int)
    ok = finite & (q >= 0).all(1) & (q[:, 0] < mask.shape[1]) & (q[:, 1] < mask.shape[0])
    out = np.zeros(len(xy), bool)
    out[ok] = mask[q[ok, 1], q[ok, 0]]
    return out


def _dilate(mask, r):
    out = mask.copy()
    for _ in range(r):
        p = np.pad(out, 1)
        out = np.logical_or.reduce([p[i:i + mask.shape[0], j:j + mask.shape[1]]
                                    for i in range(3) for j in range(3)])
    return out


class TrackSet(NamedTuple):
    prev_xy: np.ndarray
    cur_xy: np.ndarray
    bg_mask: np.ndarray
    tracked_ids: tuple
    keep_index: np.ndarray


def filter_tracks_by_mask(prev_xy, cur_xy, bg_mask, tracked_ids, fg_mask, *,
                          margin_px=2.0, reassign_outside_to_bg=False) -> TrackSet:
    """fg_mask refers to the current frame. All inputs are row-aligned.

    [Build Z9.5] mask-consistency filter (drops rows contaminated
    by a caller fg_mask), NOT a splitter; canonical splitter is
    `p6ext.fg_split.split_bg_fg`."""
    prev, cur = np.asarray(prev_xy, float), np.asarray(cur_xy, float)
    bg, ids = np.array(bg_mask, bool), tuple(tracked_ids)
    if not len(prev) == len(cur) == len(bg) == len(ids):
        raise ValueError("track arrays must be row-aligned")
    keep = np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    if fg_mask is not None and np.any(fg_mask):       # an empty mask is a failed mask
        near = _inside(_dilate(np.asarray(fg_mask, bool), int(np.ceil(margin_px))), cur)
        outside_fg = ~bg & ~near
        keep &= ~(bg & near)                          # would contaminate ego estimation
        if reassign_outside_to_bg:
            bg = bg | outside_fg
        else:
            keep &= ~outside_fg
    i = np.flatnonzero(keep)
    return TrackSet(prev[i], cur[i], bg[i], tuple(ids[k] for k in i), i)


def split_tracks_bg_fg(prev_xy, cur_xy, image_wh, *, noise_px=0.35, fg_mask=None, min_bg=12):
    """Returns (bg_mask, reason). All-False bg_mask means the split abstained.

    [Build Z9.5] LEGACY/test-only splitter -- NOT canonical.  The
    canonical production bg/fg split is `p6ext.fg_split.split_bg_fg`
    (aged-track hypothesis compare, border-texture turntable guard,
    age==1 classification, empty-bg abstain contract).  This helper
    survives only for test_new_cues coverage; do not wire new code
    to it."""
    prev, cur = np.asarray(prev_xy, float), np.asarray(cur_xy, float)
    finite = np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    if fg_mask is not None:
        m = np.asarray(fg_mask, bool)
        fg = _inside(m, cur) if m.ndim == 2 else m    # image mask or per-track mask
        return finite & ~fg, "caller_mask"
    none = np.zeros(len(prev), bool)
    state, T = estimate_ego(prev, cur, finite, image_wh, noise=noise_px, min_n=min_bg,
                            min_frac=0.5)             # background must be the majority
    if state == "unobservable":
        return none, "no_dominant_background_motion"
    s, R, t = T
    res = np.linalg.norm(s * prev @ R.T + t - cur, axis=1)
    bg = finite & (res <= 3 * noise_px)
    return (bg, "ok") if bg.sum() >= min_bg else (none, "too_few_background_tracks")
