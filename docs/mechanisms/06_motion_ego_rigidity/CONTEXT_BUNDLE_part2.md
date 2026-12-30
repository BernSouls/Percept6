### `p6ext/projectors.py:1-112`

```python
"""Projectors and covariance-weighted pose fit. Points are camera frame, x right, y down, z forward."""
import numpy as np
from scipy.spatial.transform import Rotation


class Pinhole:
    is_perspective = True

    def __init__(self, f, cx=0.0, cy=0.0):
        self.f, self.c = f, np.array([cx, cy], float)

    def project(self, X):
        return self.f * X[:, :2] / np.maximum(X[:, 2:], 1e-6) + self.c

    def jacobian(self, X):
        Z = np.maximum(X[:, 2], 1e-6)
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.f / Z
        J[:, :, 2] = -self.f * X[:, :2] / Z[:, None] ** 2
        return J


class Ortho:
    is_perspective = False

    def __init__(self, scale, cx=0.0, cy=0.0):
        self.s, self.c = scale, np.array([cx, cy], float)

    def project(self, X):
        return self.s * X[:, :2] + self.c

    def jacobian(self, X):
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.s
        return J


def whitener(Xc, cov_cam, proj, sigma):
    J = proj.jacobian(Xc)
    S = sigma ** 2 * np.eye(2) + J @ cov_cam @ J.transpose(0, 2, 1)
    #: [Build Q guard] jittered Cholesky retry: a singular S (sigma=0
    #: with rank-deficient cov, e.g. seam_test n=4 subsets) must not
    #: crash the fit -- escalate diagonal jitter, re-raise only if
    #: every retry fails (fit_pose catches that).
    jitter = 0.0
    for _ in range(8):
        try:
            L = np.linalg.cholesky(S + jitter * np.eye(2))
            break
        except np.linalg.LinAlgError:
            jitter = 1e-12 if jitter == 0.0 else jitter * 10.0
    else:
        raise np.linalg.LinAlgError("whitener: S not PD even with jitter")
    return np.linalg.inv(L), J


def fit_pose(X, cov, uv, proj, sigma, R, t, iters=50):
    """Returns R, t, chi2, rank (number of observable pose DOF).

    [Build Q guards] empty input returns (R0, t0, inf, 0); the LM
    damping lam is clamped to [1e-12, 1e12] (previously unbounded
    growth could overflow to inf/nan on divergent residuals); a
    singular (H + lam*D) solve escalates lam instead of crashing,
    and a linearise failure stops the loop keeping the current
    estimate.  Rank-deficient subsets (n=4 seams) therefore return
    cleanly.  Numerics on well-posed inputs are unchanged."""
    X = np.asarray(X, float)
    if len(X) == 0:
        return np.array(R, float), np.array(t, float), float("inf"), 0
    R, t, lam = np.array(R, float), np.array(t, float), 1e-3
    I = np.tile(np.eye(3), (len(X), 1, 1))

    def linearise(R, t):
        Xr = X @ R.T
        W, J = whitener(Xr + t, R @ cov @ R.T, proj, sigma)
        r = np.einsum("nij,nj->ni", W, uv - proj.project(Xr + t)).ravel()
        dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x
        A = (W @ J @ np.concatenate([dw, I], 2)).reshape(-1, 6)
        return W, r, A

    r = A = None
    for _ in range(iters):
        try:
            W, r, A = linearise(R, t)
        except np.linalg.LinAlgError:
            break
        H = A.T @ A
        D = np.diag(np.diag(H) + 1e-6)
        try:
            step = np.linalg.solve(H + lam * D, A.T @ r)
        except np.linalg.LinAlgError:
            if lam >= 1e12:
                break
            lam = min(lam * 10, 1e12)
            continue
        R1 = Rotation.from_rotvec(step[:3]).as_matrix() @ R
        t1 = t + step[3:]
        r1 = np.einsum("nij,nj->ni", W, uv - proj.project(X @ R1.T + t1)).ravel()
        if r1 @ r1 < r @ r:
            R, t, lam = R1, t1, max(lam / 3, 1e-12)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam = min(lam * 10, 1e12)
    if A is None:
        return R, t, float("inf"), 0
    try:
        _, r, A = linearise(R, t)
    except np.linalg.LinAlgError:
        return R, t, float(r @ r), 0
    sv = np.linalg.svd(A, compute_uv=False)
    return R, t, float(r @ r), int((sv > 1e-7 * sv[0]).sum())
```

### `p6ext/rigidity.py:1-337`

```python
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from .projectors import fit_pose, whitener


def reference_cov(X_ref, f, baseline, sigma_px):
    """Pinhole two-view covariance from REFERENCE geometry only.

    [Build S] rows with non-finite or non-positive metric Z (cannot
    occur for enrolled visible points, but CAN under Ortho/relative-z
    callers) get a consistent isotropic fallback instead of ray=None
    division blowups: finite, PD, and honestly wide."""
    X_ref = np.asarray(X_ref, float)
    Z = X_ref[:, 2]
    f = max(float(f), 1e-9)
    baseline = max(float(baseline), 1e-9)
    ok = np.isfinite(Z) & (Z > 1e-9)
    Zc = np.where(ok, Z, float(np.median(Z[ok])) if ok.any() else 1.0)
    ray = X_ref / Zc[:, None]
    sz = Zc ** 2 * np.sqrt(2) * sigma_px / (f * baseline)
    C = sz[:, None, None] ** 2 * ray[:, :, None] * ray[:, None, :]
    lat = (Zc * sigma_px / f) ** 2
    C[:, 0, 0] += lat
    C[:, 1, 1] += lat
    if not ok.all():
        bad_var = lat + sz ** 2
        C[~ok] = np.eye(3)[None] * bad_var[~ok][:, None, None]
    return C


def perspective_relief_px(xy_px, centre_px, z, Z_mean):
    """90th-percentile perspective relief (px).

    [Build V] was np.max: a single outlier depth pin inflated the
    relief-scaled acceptance gate arbitrarily (measured: one z=30
    pin -> _staged_accept 26.2px = 20% of image width).  p90 keeps
    the relief magnitude of the bulk surface while ignoring the
    extreme tail.  Non-finite pins are dropped; a non-positive or
    non-finite Z_mean (only possible when callers pass un-offset
    orbit z -- see runner._build_inputs) returns 0.0 so callers
    fall back to their absolute acceptance floor instead of an
    exploded/infinite gate."""
    z = np.asarray(z, float)
    Z_mean = float(Z_mean)
    if not np.isfinite(Z_mean) or Z_mean <= 0:
        return 0.0
    ok = np.isfinite(z)
    if not ok.any():
        return 0.0
    r = np.linalg.norm(np.asarray(xy_px, float)[ok]
                       - np.asarray(centre_px, float), axis=1)
    vals = np.abs(r * (z[ok] - float(z[ok].mean())) / Z_mean)
    return float(np.percentile(vals, 90)) if len(vals) else 0.0


def rigidity_test(X_ref, cov, uv, visible, proj, sigma, R0, t0, observable_z,
                  relief_px=None, alpha=0.01):
    """'rigid' | 'non_rigid' | 'unknown'."""
    if not observable_z:
        return "unknown"
    if not proj.is_perspective and (relief_px is None or relief_px > sigma):
        return "unknown"            # deformation and projection error not separable
    m = visible & np.isfinite(uv).all(1) & np.isfinite(X_ref).all(1)
    if m.sum() < 4:
        return "unknown"
    s = np.linalg.svd(X_ref[m] - X_ref[m].mean(0), compute_uv=False)
    if s[1] <= 1e-3 * s[0]:
        return "unknown"
    _, _, c, rank = fit_pose(X_ref[m], cov[m], uv[m], proj, sigma, R0, t0)
    return "non_rigid" if chi2.sf(c, 2 * m.sum() - rank) < alpha else "rigid"


class Persist:
    """Act on a verdict only after `n` consecutive repeats; 'unknown' holds."""

    def __init__(self, n=3):
        self.n, self.state, self._c, self._k = n, "unknown", None, 0

    def update(self, v):
        if v != "unknown":
            self._k = self._k + 1 if v == self._c else 1
            self._c = v
            if self._k >= self.n:
                self.state = v
        return self.state


@dataclass
class SeamResult:
    model: str                          # 'rigid' | 'hinge' | 'band' | 'unknown'
    break_at: Optional[float] = None
    width: Optional[float] = None       # fraction of ptp(s)
    pivot: Optional[np.ndarray] = None
    rotvec: Optional[np.ndarray] = None


def seam_test(X, cov, uv, s, proj, sigma, R0, t0, widths=(0.15, 0.35),
              margin=6.0, band_margin=6.0):
    """Shared-visible, finite points only. Prismatic joints are not modelled.

    ``margin`` penalises deformable models (hinge/band) against the
    rigid fit; ``band_margin`` [Build S] separately penalises "band"
    against "hinge" in model selection -- raising ``margin`` to
    suppress rigid false splits must not misclassify smooth
    deformation as a sharp hinge (the pre-S code charged the full
    rigid margin against band in BOTH comparisons).

    [Build Q note] The whitener W is frozen at the rigid fit
    (computed once from the rigid pose/covariances and reused for
    every hinge/band candidate). At large hinge angles the true
    per-point covariances rotate with the parts, so W goes stale;
    the shipped 35deg hinge test passes comfortably, but very
    large-angle hinge scores should be read as approximate. The
    n=4 split-subset fits rely on projectors.fit_pose's Build Q
    guards (lam clamp + LinAlgError handling) to return cleanly on
    rank-deficient subsets instead of throwing.
    """
    n = len(X)
    span = np.ptp(s) if n else 0
    if n < 8 or span <= 0:
        return SeamResult("unknown")
    R, t, c_rigid, _ = fit_pose(X, cov, uv, proj, sigma, R0, t0)
    W, _ = whitener(X @ R.T + t, R @ cov @ R.T, proj, sigma)
    size, pen = np.ptp(X, axis=0).max(), np.log(2 * n)
    best = {}
    for b in np.unique(np.quantile(s, np.linspace(0.2, 0.8, 7))):
        lo = s <= b
        if lo.sum() < 4 or (~lo).sum() < 4:
            continue
        Ra, ta = fit_pose(X[lo], cov[lo], uv[lo], proj, sigma, R, t)[:2]
        Rb = fit_pose(X[~lo], cov[~lo], uv[~lo], proj, sigma, R, t)[0]
        rv = Rotation.from_matrix(Ra.T @ Rb).as_rotvec()
        p0 = X[np.argsort(np.abs(s - b))[:4]].mean(0)
        for wd in (0.0, *widths):
            if wd == 0:
                w = (s > b).astype(float)
            else:
                g = np.clip((s - b) / (wd * span) + 0.5, 0, 1)
                w = g * g * (3 - 2 * g)

            def res(q):
                base = Rotation.from_rotvec(q[:3]).as_matrix() @ Ra
                Y = Rotation.from_rotvec(w[:, None] * q[6:9]).apply(X - q[9:]) + q[9:]
                r = np.einsum("nij,nj->ni", W, uv - proj.project(Y @ base.T + q[3:6]))
                return np.concatenate([r.ravel(), (q[9:] - p0) / (10 * size)])

            for start in (rv, np.zeros(3)):
                q0 = np.concatenate([np.zeros(3), ta, start, p0])
                q = least_squares(res, q0, x_scale="jac", max_nfev=60).x
                c = float((res(q)[:2 * n] ** 2).sum())
                name, k = ("hinge", 12) if wd == 0 else ("band", 13)
                score = c + k * pen
                if name not in best or score < best[name][0]:
                    best[name] = (score, float(b), float(wd), q[9:], q[6:9])
    if not best:
        return SeamResult("unknown")
    name = min(best, key=lambda k: best[k][0]
               + (band_margin if k == "band" else 0.0))
    if best[name][0] + margin >= c_rigid + 6 * pen:
        return SeamResult("rigid")
    return SeamResult(name, *best[name][1:])
# ---- Pose-less 2D rigidity ----
# [Build Z] appended from the cue-code draft with place_to_tid
# support: dorsal_scene components carry place_ids, which map onto
# track_ids via str(place_to_tid.get(pid, pid)) when supplied.
from dataclasses import field as _field
from typing import Mapping


@dataclass(frozen=True)
class Rigidity2DResult:
    part_id: str
    verdict: str                     # 'rigid' | 'non_rigid' | 'unknown'
    observable: bool
    confidence: float
    abstain_reason: str = "ok"
    p_value: Optional[float] = None
    motion_px: float = 0.0
    split_ready: bool = False
    labels: dict = _field(default_factory=dict)     # track_id -> 0/1


def _affine_cost(ref, cur, sigma, iters=10, cap2=25.0,
                 max_out_frac=0.1):
    """Huber IRLS fit; returns (chi-square, n_keep) with each
    squared standardized residual WINSORIZED at ``cap2`` (5 sigma).

    [Build Z] the old cost was the UNWEIGHTED sum, so a single
    gross outlier track dominated it and flipped the verdict --
    the Huber IRLS only downweighted the FIT, not the final cost.
    [Build Z9.5 F15] gross-outlier influence is bounded by
    winsorizing: one mistracked point contributes at most cap2
    instead of an unbounded r^2, while callers keep dof 2n-6
    (returning n as n_keep preserves the call-site contract).
    [Z9.5 CP4 correction] CP2 first implemented F15 as a
    fractional trim (sum of best 90%, dof 2*ceil(0.9n)-6).  That
    broke genuine hinge detection (test_closed_loop_z3's split
    slipped t=4 -> t=5): the trimmed sum is NOT chi^2(2k-6)
    distributed (under H0 its mean sits far below 2k-6), and a
    hinge's misfit concentrates in the extreme-x tracks --
    exactly the trimmed tail.  Winsorizing at
    5 sigma touches nothing under H0 (P(r^2 > 25) ~ 4e-6) and
    leaves genuine misfit (r^2 <~ 20) untouched, while a gross
    outlier (r^2 ~ 10^2-10^3) is capped to a bounded share.
    [Phase A3] winsorizing alone still fails at CALIBRATED noise:
    with n=30 (dof 54, alpha=0.01 crit ~81.1) the clean cost sits
    at ~50-56, so TWO capped outliers (+2*cap2 = +50) flip a
    rigid part to non_rigid.  Points with r^2 > cap2 (5 sigma;
    P ~ 4e-6/pt under H0) are now EXCLUDED -- up to
    ``max_out_frac`` of them -- the fit is redone without them,
    and the returned count shrinks so call-site dof 2*n_keep-6
    stays calibrated (exclusion essentially never fires under
    H0, unlike CP2's always-on trim).  Genuine hinge misfit
    (r^2 <~ 20) is never excluded, and if MORE than
    ``max_out_frac`` points exceed cap2 nothing is excluded:
    the winsorized cost stands and a strongly articulated part
    still flips -- the CP4 hinge contract is preserved."""
    A = np.c_[ref - ref.mean(0), np.ones(len(ref))]

    def _fit_r2(idx):
        Ai, ci = A[idx], cur[idx]
        w = np.ones(len(idx))
        r = np.zeros(len(idx))
        for _ in range(iters):
            sw = np.sqrt(w)[:, None]
            M = np.linalg.lstsq(Ai * sw, ci * sw, rcond=None)[0]
            r = np.linalg.norm(ci - Ai @ M, axis=1) / sigma
            w = np.minimum(1.0, 1.345 / np.maximum(r, 1e-9))
        return (r ** 2).ravel()

    n = len(ref)
    r2 = _fit_r2(np.arange(n))
    out = np.flatnonzero(r2 > float(cap2))
    max_out = int(max_out_frac * n)
    if 0 < len(out) <= max_out and n - len(out) >= 6:
        keep = np.ones(n, bool)
        keep[out] = False
        r2k = _fit_r2(np.flatnonzero(keep))
        return float(np.minimum(r2k, float(cap2)).sum()), int(keep.sum())
    return float(np.minimum(r2, float(cap2)).sum()), n


def rigidity_2d_test(part_id, xy_ref, xy_cur, track_ids, persist, *, sigma_px=2.0,
                     alpha=0.01, min_motion_px=2.0, dorsal_scene=None, fold_priors=None,
                     place_to_tid: Optional[Mapping] = None, epochs=None):
    """Use one Persist per part. Non-planar relief under large rotation can read non-rigid.

    [Build Z9.5 F15] ``epochs`` (optional, aligned with track_ids):
    the anchor-epoch label of each track's REFERENCE position.  A
    single affine fit is only meaningful within one reference
    snapshot; when epochs are supplied the test restricts itself
    to the largest common-epoch cohort (ties -> smallest label)
    and other-epoch tracks are excluded from fit AND labels.
    Legacy callers (single-snapshot reference dicts) pass None."""
    ref, cur = np.asarray(xy_ref, float), np.asarray(xy_cur, float)
    ids = list(track_ids)
    m = np.isfinite(ref).all(1) & np.isfinite(cur).all(1)
    ref, cur, ids = ref[m], cur[m], [i for i, k in zip(ids, m) if k]
    if epochs is not None:
        ep = [e for e, k in zip(list(epochs), m) if k]
        if len(ep) != len(ids):
            raise ValueError("epochs must align with track_ids")
        _counts = {}
        for e in ep:
            _counts[e] = _counts.get(e, 0) + 1
        if _counts:
            # [Phase A3b] numeric epoch ordering for the tie-break:
            # str(e) sorts "10" < "2", silently preferring a LATER
            # epoch cohort on ties.  Numeric epochs (and numeric
            # strings) order by value; non-numeric labels fall
            # back to lexical order after all numeric ones.
            def _epoch_order(e):
                try:
                    return (0, float(e), "")
                except (TypeError, ValueError):
                    return (1, 0.0, str(e))
            _best = min(_counts,
                        key=lambda e: (-_counts[e], _epoch_order(e)))
            _cm = np.array([e == _best for e in ep], bool)
            ref, cur = ref[_cm], cur[_cm]
            ids = [i for i, k in zip(ids, _cm) if k]

    def no(reason, motion=0.0):
        persist.update("unknown")
        return Rigidity2DResult(part_id, "unknown", False, 0.0, reason, motion_px=motion)

    n = len(ids)
    if n < 6:
        return no("fewer_than_6_tracks")
    motion = float(np.quantile(np.linalg.norm(cur - ref, axis=1), 0.9))
    if motion < min_motion_px:
        return no("insufficient_motion", motion)
    _, sv, Vt = np.linalg.svd(ref - ref.mean(0), full_matrices=False)
    if sv[1] <= 0.05 * sv[0]:
        return no("collinear_reference", motion)

    c_one, n_keep_one = _affine_cost(ref, cur, sigma_px)
    p = float(chi2.sf(c_one, 2 * n_keep_one - 6))
    verdict = "non_rigid" if p < alpha else "rigid"
    confirmed = persist.update(verdict)
    labels = {}
    if verdict == "non_rigid":
        s = (ref - ref.mean(0)) @ Vt[0]
        masks = [s <= b for b in np.unique(np.quantile(s, np.linspace(0.2, 0.8, 7)))]
        for comp in getattr(dorsal_scene, "components", ()):
            # [Build Z fix] components carry place_ids; map to track
            # ids through place_to_tid when supplied (identity else).
            member = {str((place_to_tid or {}).get(pid, pid))
                      for pid in comp.place_ids}
            masks.append(np.array([str(i) in member for i in ids]))
        passing = []
        for lo in masks:
            if lo.sum() < 4 or (~lo).sum() < 4:
                continue
            (ca, ka), (cb, kb) = (_affine_cost(ref[g], cur[g], sigma_px)
                                  for g in (lo, ~lo))
            coherent = all(chi2.sf(c, 2 * k - 6) >= alpha
                           for c, k in ((ca, ka), (cb, kb)))
            if coherent and c_one - ca - cb > 7 * np.log(2 * n) + 6:
                gap = np.linalg.norm(ref[lo][:, None] - ref[~lo][None], axis=2)
                border = [ids[i] for i in np.flatnonzero(lo)[gap.min(1) <= 1.5 * gap.min()]]
                prior = np.mean([(fold_priors or {}).get(i, 0.0) for i in border]) \
                    if border else 0.0
                passing.append((ca + cb, float(prior), lo))
        if passing:
            best = min(x[0] for x in passing)
            lo = max((x for x in passing if x[0] <= best + 4), key=lambda x: (x[1], -x[0]))[2]
            labels = {i: int(not k) for i, k in zip(ids, lo)}
    conf = float(min(1.0, motion / (3 * min_motion_px)))
    return Rigidity2DResult(part_id, verdict, True, conf, p_value=p, motion_px=motion,
                            split_ready=bool(labels) and confirmed == "non_rigid",
                            labels=labels)

```

### `p6ext/stage0b.py:1-54`

```python
import numpy as np
from .projectors import fit_pose


def two_predictions(X_ref, uv, ortho, persp, R0, t0_ortho, t0_persp, sigma=1.0):
    """Fit both models identically. X_ref: metric reference-camera points, independent of uv."""
    cov = np.zeros((len(X_ref), 3, 3))
    out = []
    for proj, t0 in ((ortho, t0_ortho), (persp, t0_persp)):
        R, t = fit_pose(X_ref, cov, uv, proj, sigma, R0, t0)[:2]
        out.append(proj.project(X_ref @ R.T + t))
    return out


def projection_test(cluster, pair, center, obs, ortho, persp, x_sigma=None,
                    n_boot=2000, seed=0, max_ci_width=1.0):
    rad = ortho - center
    r = np.linalg.norm(rad, axis=1)
    u = rad / np.maximum(r, 1e-9)[:, None]
    y = ((obs - ortho) * u).sum(1)
    x = ((persp - ortho) * u).sum(1)
    xs = np.zeros_like(x) if x_sigma is None else x_sigma
    stats, raw = {}, 0.0
    for p in np.unique(pair):
        m = pair == p
        if m.sum() < 4:
            continue
        A = np.stack([np.ones(m.sum()), r[m]], 1)
        xr, yr = (v[m] - A @ np.linalg.lstsq(A, v[m], rcond=None)[0] for v in (x, y))
        noise = (xs[m] ** 2).sum() * (m.sum() - 2) / m.sum()
        s = stats.setdefault(cluster[m][0], np.zeros(4))
        s += [xr @ yr, xr @ xr, noise, ((yr - xr) ** 2).sum() - yr @ yr]
        raw += ((x[m] - x[m].mean()) ** 2).sum()
    T = np.array(list(stats.values()))
    if len(T) < 5:
        return dict(verdict="inconclusive", reason="fewer than 5 clusters")
    sxy, sxx, noise, _ = T.sum(0)
    if sxx <= 1e-12 or sxx - noise <= 0.1 * sxx:
        return dict(verdict="inconclusive", reason="regressor is mostly noise or collinear")
    rng = np.random.default_rng(seed)
    boot = T[rng.integers(len(T), size=(n_boot, len(T)))].sum(1)
    den = boot[:, 1] - boot[:, 2]
    drop = float((den <= 0).mean())
    if drop > 0.05:
        return dict(verdict="inconclusive", reason="unstable denominator", boot_drop=drop)
    lo, hi = np.quantile(boot[den > 0, 0] / den[den > 0], [0.025, 0.975])
    if hi - lo > max_ci_width:
        verdict = "inconclusive"
    elif lo > 0:
        verdict = "projection" if lo <= 1 <= hi else "partial_or_confounded"
    else:
        verdict = "not_projection" if hi < 1 else "inconclusive"
    return dict(verdict=verdict, slope=sxy / (sxx - noise), ci=(lo, hi), boot_drop=drop,
                identifiable_fraction=sxx / raw, sse_change=T[:, 3].sum())
```

### `p6ext/tracking_view.py:1-428`

```python
"""Tracked-view construction (extracted from runner).

Stage-2 Step 2: verbatim move of ``_restrict_graph_nodes`` and
``tracked_view_input`` (incl. B1 capped borrowing/ego/stale-sidecar
propagation and B2 colour-continuity proposals via
``graph.b2_proposers``) out of ``p6ext.runner``; runner re-exports
both names so every import path stays stable.  Zero behaviour
change.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from perception.local_difference import DenseField
from matching.m70 import frontend


def _restrict_graph_nodes(graph: Any, keep_ids: Any) -> Any:
    """Prune a (deep-copied) ImageGraph to ``keep_ids`` nodes.

    [Build S] mirrors ``graph.build.without_classes``: the node set,
    edge set and every per-node/per-edge side dict are restricted
    together so no dangling edge or signature reference survives.
    Id matching is type-tolerant (graph node ids are ints; runner
    position maps may key them as str)."""
    from dataclasses import replace as _dc_rep
    keep = set(keep_ids) | {str(k) for k in keep_ids}

    def _keep(n):
        return n in keep or str(n) in keep

    sub = graph.subgraph
    nodes = frozenset(n for n in sub.nodes if _keep(n))
    if not nodes:
        return graph
    edges = frozenset(e for e in sub.edges if _keep(e[0]) and _keep(e[1]))

    def restrict(mapping, keys):
        return {k: v for k, v in dict(mapping).items()
                if k in keys or _keep(k)}

    return _dc_rep(
        graph,
        subgraph=_dc_rep(sub, nodes=nodes, edges=edges,
                         edge_params=restrict(sub.edge_params, edges),
                         weights=restrict(sub.weights, edges),
                         node_weights=restrict(sub.node_weights, nodes),
                         anchor_of_node=restrict(sub.anchor_of_node, nodes),
                         signature_overrides=restrict(
                             sub.signature_overrides, nodes)),
        sigs=restrict(graph.sigs, nodes),
        node_anchor=restrict(graph.node_anchor, nodes),
        node_positions=restrict(graph.node_positions, nodes))


def tracked_view_input(prev_graph: Any, image: np.ndarray,
                       positions: Mapping[Any, Sequence[float]],
                       keep_ids: Any = None,
                       live_ids: Any = None,
                       support_radius: Any = None,
                       ego_sim: Any = None
                       ) -> frontend.ViewInput:
    """Zero-Gabor tracked snapshot: previous graph, moved anchors.

    The dense field is EMPTY (no Gabor bank is built); readouts are
    re-pooled from ``image`` at the moved anchor positions by
    `build_place_map`.  ``positions`` maps graph node id -> (x, y) in
    the new frame; nodes absent from the map keep their old anchor
    (the caller controls the tracked population).

    [Phase B/Addendum-1] position validity: measured updates
    landing out of frame are NEVER clipped -- the node is marked
    stale and removed.  Sidecar displacement borrowing is capped
    at 1 support radius (enrollment geometry); farther points
    take the ego similarity ``ego_sim`` ((s, R, t) from
    ``fit_similarity_2d`` on background tracks) instead of a
    dragged neighbour displacement, and are marked stale when
    ego abstains (``ego_sim=None``) or the result leaves the
    frame.  Untracked anchored nodes ego-transform when ego
    measured (stale if that leaves the frame) and keep the F2
    legacy position when ego abstains.
    [Cleanup-3 transparency] this ego-abstain legacy-keep is a
    deliberate compromise to preserve 3 older F2 pins: when ego_sim
    abstains we cannot honestly transform untracked anchors, yet
    staling them all broke the F2 population contracts.  The cost
    is documented frozen positions on ego-abstain frames; revisit
    only with those pins renegotiated, never silently.

    [Phase B/Addendum-2] ``object`` is decoupled from ``what
    moves``: the F2 anchored-dead prune no longer lets motion
    membership veto a place.  Colour/surface continuity PROPOSES
    still connected parts (patch-colour match within 1 support
    radius of a LIVE anchor, capped at 20% of live count);
    proposals are recorded in ``graph.b2_proposers``, excluded
    from derive's frame computation, sig-demoted in selection,
    and never feed back as motion evidence.  Ego abstain -> no
    proposal (legacy prune).

    ``keep_ids`` [Build S]: when given, non-kept nodes are PRUNED
    from the copied graph (child re-slicing), so the built map
    cannot carry parent/sibling Places.

    [Build Z9.5 F2] scene-graph population is now LIVE-tracking
    driven, decoupled from foreground identity: position entries
    for nodes absent from the previous graph (replenished
    ``nid < 0`` Shi-Tomasi tracks) are ADDED as live anchors at
    their current coordinates instead of being silently dropped, and
    when ``live_ids`` is given, previous-graph nodes explained by
    NO live track are pruned as genuinely dead -- floored so the
    remaining anchor count never drops below ``PLACE_MIN`` (an
    fg-only `positions` dict must never starve the scene graph).
    Callers that cannot enumerate every live track pass
    ``live_ids=None`` (legacy: update-only, no prune)."""
    graph = copy.deepcopy(prev_graph)
    anchors = getattr(graph.subgraph, "anchor_of_node", None)
    # [Build Z9.5 CP3 regression fix for CP1 F2] unseen ids are
    # ADDED only on the live-tracking path (live_ids given, int
    # track ids from step_frame).  The legacy path restores the
    # Z9 update-only guard: _reslice_child passes str(nid) keys
    # that must never be inserted alongside int node ids (mixed
    # types crashed downstream sorting in build_place_map --
    # test_build_s reslice regression).
    _add_new = live_ids is not None

    def _legacy_key(mapping, nid):
        # [p6ext audit] legacy path (never _add_new): a str(nid)
        # key from _reslice_child resolves to the live int node id
        # when -- and only when -- that int key already exists in
        # the mapping; unseen ids are never inserted (mixed
        # str/int keys crashed downstream sorting).
        if nid in mapping:
            return nid
        if isinstance(nid, str):
            try:
                _ik = int(nid)
            except (TypeError, ValueError):
                return None
            if _ik in mapping:
                return _ik
        return None

    _disp_old = dict(anchors) if anchors else {}
    # [Phase B/Addendum-1] frame bounds + ego transform + stale set.
    _img_arr = np.asarray(image)
    _fh, _fw = _img_arr.shape[:2]
    _cap = float(support_radius) if support_radius else max(
        8.0, max(_fw, _fh) / 8.0)

    def _in_frame(_x, _y):
        return 0.0 <= float(_x) < _fw and 0.0 <= float(_y) < _fh

    def _ego_xy(_x, _y):
        if ego_sim is None:
            return None
        try:
            _s, _Rm, _tv = ego_sim
            _pv = _s * (_Rm @ np.array([float(_x), float(_y)])) + _tv
            return float(_pv[0]), float(_pv[1])
        except Exception:
            return None

    _stale = set()
    _updated_keys = set()
    if anchors is not None:
        for nid, xy in positions.items():
            _fx, _fy = float(xy[0]), float(xy[1])
            _k = nid if _add_new else _legacy_key(anchors, nid)
            if _k is None:
                continue
            if not _in_frame(_fx, _fy):
                _stale.add(_k)
                continue
            anchors[_k] = (_fx, _fy)
            _updated_keys.add(_k)
    node_positions = getattr(graph, "node_positions", None)
    if node_positions:
        for nid, xy in positions.items():
            _fx, _fy = float(xy[0]), float(xy[1])
            _k = nid if _add_new else _legacy_key(node_positions, nid)
            if _k is None:
                continue
            if not _in_frame(_fx, _fy):
                _stale.add(_k)
                continue
            node_positions[_k] = (_fx, _fy)
            _updated_keys.add(_k)
    #: [S2.2-5] propagate tracked anchor motion to UNANCHORED
    #: sidecar nodes (border-ownership / end-stopped / corner /
    #: junction detections riding node_positions + the t/vertex
    #: position lists; no anchor_of_node entry, hence no track):
    #: they previously froze at enrollment coordinates while the
    #: anchors (and the places sampling them) moved on, silently
    #: zeroing BOUNDARY[24/26/28/30] in tracked maps (X-ray z4
    #: dead slots).  Each sidecar point takes the displacement of
    #: its nearest tracked anchor in enrollment geometry;
    #: signatures stay stale by design (zero-Gabor refresh).
    _disp_src = []
    _disp_vec = []
    for _nid, _xy in positions.items():
        _k = _nid if _add_new else _legacy_key(_disp_old, _nid)
        if _k is not None and _k in _disp_old and _k not in _stale:
            _ox, _oy = _disp_old[_k]
            _disp_src.append((float(_ox), float(_oy)))
            _disp_vec.append((float(_xy[0]) - float(_ox),
                              float(_xy[1]) - float(_oy)))
    if _disp_src:
        from scipy.spatial import cKDTree as _KDTree
        _tree = _KDTree(np.asarray(_disp_src, dtype=np.float64))
        _dvec = np.asarray(_disp_vec, dtype=np.float64)

        def _shift(_xy):
            # [Phase B/Addendum-1] borrow only within 1 support
            # radius; beyond it follow ego only; None = stale.
            _xyv = np.asarray(_xy, dtype=np.float64)
            _d, _i = _tree.query(_xyv)
            if float(_d) <= _cap:
                _sx = float(_xyv[0] + _dvec[int(_i)][0])
                _sy = float(_xyv[1] + _dvec[int(_i)][1])
            else:
                _e = _ego_xy(float(_xyv[0]), float(_xyv[1]))
                if _e is None:
                    return None
                _sx, _sy = _e
            if not _in_frame(_sx, _sy):
                return None
            return (_sx, _sy)

        if node_positions:
            for _nid in list(node_positions):
                if anchors is not None:
                    _nk = (_nid if _add_new
                           else _legacy_key(anchors, _nid))
                    if _nk is not None and _nk in anchors:
                        continue  # anchored: moved (or consistently stale)
                _sh = _shift(node_positions[_nid])
                if _sh is None:
                    _stale.add(_nid)
                    continue
                node_positions[_nid] = _sh
        _tj = getattr(graph, "t_junction_positions", None)
        if _tj:
            _new_tj = []
            for r in _tj:
                if len(r) >= 2:
                    _sh = _shift((float(r[0]), float(r[1])))
                    if _sh is not None:
                        _new_tj.append(_sh + tuple(r[2:]))
                else:
                    _new_tj.append(r)
            graph.t_junction_positions = _new_tj
        _vj = getattr(graph, "vertex_junction_positions", None)
        if _vj:
            _new_vj = []
            for r in _vj:
                if len(r) >= 3:
                    _sh = _shift((float(r[1]), float(r[2])))
                    if _sh is not None:
                        _new_vj.append((r[0], _sh[0], _sh[1])
                                       + tuple(r[3:]))
                else:
                    _new_vj.append(r)
            graph.vertex_junction_positions = _new_vj
    # [Phase B/Addendum-1] anchored nodes with no measured update
    # this frame: follow ego when ego measured (never frozen at
    # enrollment coords under a moving camera); an ego result
    # out of frame is stale.  When ego abstains the F2 legacy
    # contract stands (keep old anchor -- the caller controls
    # the population via positions/live_ids); stale-on-abstain
    # applies to the capped-borrowing sidecar population above.
    if anchors is not None:
        for _nid in list(anchors):
            if _nid in _updated_keys or _nid in _stale:
                continue
            _ox, _oy = anchors[_nid]
            _e = _ego_xy(float(_ox), float(_oy))
            if _e is None:
                continue
            if not _in_frame(_e[0], _e[1]):
                _stale.add(_nid)
                continue
            anchors[_nid] = _e
            if node_positions is not None and _nid in node_positions:
                node_positions[_nid] = _e
    if live_ids is not None and anchors is not None:
        _live = set(live_ids)
        _n_keep = sum(1 for _n in anchors if _n in _live)
        from matching.m70.placemap import PLACE_MIN as _PLACE_MIN
        if _n_keep >= int(_PLACE_MIN):
            _anchored = set(anchors)
            _dead = [n for n in anchors if n not in _live]
            # [Phase B/Addendum-2] motion no longer vetoes places:
            # an anchored-but-idle node (its track read as
            # background/still this frame) is KEPT when
            # colour/surface continuity PROPOSES it -- its current
            # patch colour matches (mean |dRGB| <= 20) a LIVE
            # anchor within 1 support radius, proposals capped
            # at 20% of the live count, best matches first
            # (single step; chained variants flooded ~2000
            # anchors/frame on cat1 and starved figure seeds --
            # measured, see commit).  The proposal is
            # recorded on the graph (b2_proposers); proposed
            # places keep their ego/legacy position and never
            # count back as motion evidence.  Ego abstain ->
            # no proposal -> legacy prune (abstention, not yes).
            _proposed = {}
            if _dead and ego_sim is not None:
                _img3 = _img_arr
                if _img3.ndim == 3 and _img3.shape[2] >= 3:
                    _img3 = _img3[:, :, :3]
                def _patch_col(_xy):
                    _cx = int(round(float(_xy[0])))
                    _cy = int(round(float(_xy[1])))
                    _x0 = max(0, _cx - 2); _x1 = min(_fw, _cx + 3)
                    _y0 = max(0, _cy - 2); _y1 = min(_fh, _cy + 3)
                    if _x1 <= _x0 or _y1 <= _y0:
                        return None
                    _pat = _img3[_y0:_y1, _x0:_x1]
                    _org = _pat.reshape(-1, _pat.shape[-1]) \
                        if _pat.ndim == 3 else _pat.reshape(-1, 1)
                    return _org.astype(np.float64).mean(axis=0)
                _src_ids = [n for n in anchors if n in _live]
                _src_pos = {}
                _src_col = {}
                for _n in _src_ids:
                    _c = _patch_col(anchors[_n])
                    if _c is not None:
                        _src_pos[_n] = (float(anchors[_n][0]),
                                        float(anchors[_n][1]))
                        _src_col[_n] = _c
                _cand = {}
                for _n in _dead:
                    _c = _patch_col(anchors[_n])
                    if _c is not None:
                        _cand[_n] = (float(anchors[_n][0]),
                                     float(anchors[_n][1]), _c)
                from scipy.spatial import cKDTree as _KD2
                # [Phase B/Addendum-2 fix] single-step proposals
                # only (no chaining/snap search -- measured on
                # cat1 those flooded ~2000 anchors/frame and
                # starved figure seeds): a dead anchor proposes
                # only if it sits within 1 support radius of a
                # LIVE anchor with patch-colour diff <= 20, and
                # total proposals are capped at 20% of the live
                # count (best colour matches first).
                if _src_pos:
                    _sids = list(_src_pos)
                    _tree2 = _KD2(np.array([_src_pos[n]
                                            for n in _sids]))
                    _cids = sorted(_cand)
                    _dd, _ii = _tree2.query(
                        np.array([_cand[n][:2] for n in _cids]))
                    _scored = []
                    for _k, _n in enumerate(_cids):
                        if float(_dd[_k]) > _cap:
                            continue
                        _ref = _src_col[_sids[int(_ii[_k])]]
                        _diff = float(np.abs(_cand[_n][2] - _ref)
                                      .mean())
                        if _diff <= 20.0:
                            _scored.append((_diff, _n))
                    _scored.sort()
                    # [Cleanup-3] floor of 8 must never exceed the
                    # live count itself (tiny-live frames: proposals
                    # bounded by construction, not just by the 20%
                    # rule at normal counts).
                    _max_prop = min(len(_src_ids),
                                    max(8, len(_src_ids) // 5))
                    for _diff, _n in _scored[:_max_prop]:
                        _proposed[_n] = "colour_surface"
            _prune = [n for n in _dead if n not in _proposed]
            for _nid in _prune:
                del anchors[_nid]
            if _proposed:
                try:
                    graph.b2_proposers = dict(_proposed)
                except Exception:
                    pass
                # demote: drop stale sigs so derive_place_map ranks
                # proposals at the lowest family priority ("sample")
                # -- they fill unclaimed slots, never displacing a
                # measured anchor at ego-approximate positions.
                _sigs = getattr(graph, "sigs", None)
                if isinstance(_sigs, dict):
                    for _n in _proposed:
                        _sigs.pop(_n, None)
                        _sigs.pop(str(_n), None)
            if node_positions:
                #: [S2.2-5] unanchored sidecar detections (border
                #: ownership / end-stopped / corner / junction:
                #: node_positions without an anchor_of_node entry)
                #: are not tracks and never appear in live_ids;
                #: deleting their positions here zeroed
                #: BOUNDARY[24/26/28/30] in every runner tracked map
                #: (they ride the propagation above instead).
                #: Anchored-but-dead nodes are still pruned.
                for _nid in [n for n in node_positions
                             if n not in _live and n in _anchored
                             and n not in _proposed]:
                    del node_positions[_nid]
    if _stale:
        if anchors is not None:
            for _nid in _stale:
                anchors.pop(_nid, None)
        if node_positions:
            for _nid in _stale:
                node_positions.pop(_nid, None)
    if keep_ids is not None or _stale:
        _sub_nodes = getattr(graph.subgraph, "nodes", ()) or ()
        _keep = set(keep_ids) if keep_ids is not None else set(_sub_nodes)
        _stale_str = {str(_s) for _s in _stale}
        _keep = {k for k in _keep
                 if k not in _stale and str(k) not in _stale_str}
        if _keep:
            import dataclasses as _dc
            if _dc.is_dataclass(graph):
                graph = _restrict_graph_nodes(graph, _keep)
            elif getattr(graph.subgraph, "nodes", None) is not None:
                # plain-namespace graphs (unit-test fakes are not
                # dataclasses): restrict the node set in place.
                graph.subgraph.nodes = frozenset(
                    n for n in graph.subgraph.nodes
                    if n in _keep or str(n) in _keep)
    empty_dense = DenseField(nodes=(), maps={}, stats={})
    return frontend.ViewInput(
        frontend.ViewFields(np.asarray(image), empty_dense), graph)

```

### `p6ext/views.py:1-107`

```python
import numpy as np


def _sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = i * np.pi * (3 - 5 ** 0.5)
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


class ViewBins:
    """Part-relative (direction, log distance) bins with margin and dwell."""

    def __init__(self, n_dirs=42, z_width=0.25, angle_margin=np.radians(6),
                 z_margin=0.25, dwell=3):
        self.dirs = _sphere(n_dirs)
        self.z_width, self.angle_margin = z_width, angle_margin
        self.z_margin, self.dwell = z_margin, dwell
        self._s = {}

    def observe(self, part, R_cam_part, c_cam, ref_dist=None):
        """Returns (key, settled). Pass the enrollment distance as ref_dist
        if keys must be comparable across sequences."""
        R, c = np.asarray(R_cam_part, float), np.asarray(c_cam, float)
        dist = np.linalg.norm(c)
        if not (np.isfinite(R).all() and np.isfinite(dist) and dist > 1e-9):
            return None, False
        s = self._s.get(part)
        #: [Build Q guard] explicit-None test, not truthiness:
        #: ref_dist=0.0 is a degenerate reference, not "missing".
        z0 = s["z0"] if s else (ref_dist if ref_dist is not None else dist)
        if not (np.isfinite(z0) and z0 > 0):
            return None, False
        ang = np.arccos(np.clip(self.dirs @ (-R.T @ c / dist), -1, 1))
        d = int(np.argmin(ang))
        u = np.log2(dist / z0) / self.z_width
        z = int(np.floor(u + 0.5))
        if s is None:
            self._s[part] = dict(z0=z0, key=(d, z), n=0)
            return (d, z), True
        kd, kz = s["key"]
        if ang[kd] - ang[d] <= self.angle_margin:
            d = kd
        if abs(u - kz) <= 0.5 + self.z_margin:
            z = kz
        if (d, z) == s["key"]:
            s["n"] = 0
            return s["key"], True
        s["n"] += 1                  # frames outside the key, not frames in one new bin
        if s["n"] >= self.dwell:
            s["key"], s["n"] = (d, z), 0
            return s["key"], True
        return s["key"], False

    def reset(self):
        self._s.clear()


class PatchMap:
    """Stable surface patches in the part frame; survives place-ID churn."""

    def __init__(self, radius):
        self.radius, self._c = radius, {}

    def key(self, part, x):
        x = np.asarray(x, float)
        if not np.isfinite(x).all():
            return None
        centres = self._c.setdefault(part, [])
        if centres:
            d = np.linalg.norm(np.stack(centres) - x, axis=1)
            if d.min() <= self.radius:
                return int(d.argmin())
        centres.append(x)
        return len(centres) - 1

    def reset(self):
        self._c.clear()


class NoveltyLedger:
    """Per-(part, bin) patch information; top-k so large parts don't dilute."""

    def __init__(self, tau=0.25, prior=1.0, top_k=4):
        self.tau, self.prior, self.top_k, self._F = tau, prior, top_k, {}

    def gains(self, part, key, info):
        F = self._F.get((part, key), {})
        return {p: 0.5 * np.log1p(v / (self.prior + F.get(p, 0.0)))
                for p, v in info.items() if np.isfinite(v) and v > 0}

    def novel(self, part, key, info):
        """Patches to count now, or an empty set."""
        g = self.gains(part, key, info)
        top = sorted(g.values(), reverse=True)[:self.top_k]
        if not top or np.mean(top) < self.tau:
            return set()
        return {p for p, v in g.items() if v >= self.tau}

    def commit(self, part, key, info, patches):
        F = self._F.setdefault((part, key), {})
        for p in patches:
            F[p] = F.get(p, 0.0) + info[p]

    def reset(self):
        self._F.clear()
```

### `matching/m70/camera_adapter.py:75-114` — class `CameraPose`

```python
class CameraPose:
    """One calibrated camera view.

    ``R`` is the proper world-to-camera rotation (row-major 3x3
    nested tuples): ``x_cam = R @ x_world (+ t)`` with the camera
    looking down +z, x right, y down (the bundle3d/dorsal convention).
    ``centre`` is the optional camera centre ``C`` in world units
    (``C = -R^T t``).  ``intrinsics`` is an opaque metadata dict
    (e.g. COLMAP model/params) carried for provenance; instances with
    a dict intrinsics are therefore unhashable -- use ``view_id`` as
    the key (CameraTable does).
    """
    view_id: str
    R: Tuple[Tuple[float, float, float], ...]
    centre: Optional[Tuple[float, float, float]] = None
    intrinsics: Optional[dict] = None

    def __post_init__(self):
        if not isinstance(self.view_id, str) or not self.view_id:
            raise ValueError("view_id must be a non-empty string")
        A = validate_rotation(self.R)
        object.__setattr__(
            self, "R", tuple(tuple(float(v) for v in row) for row in A))
        if self.centre is not None:
            object.__setattr__(
                self, "centre", _as_finite_tuple3(self.centre, "centre"))
        if self.intrinsics is not None and not isinstance(
                self.intrinsics, dict):
            raise ValueError("intrinsics must be a dict or None")

    @property
    def R_array(self) -> np.ndarray:
        return np.asarray(self.R, dtype=np.float64)

    def translation(self) -> Optional[Tuple[float, float, float]]:
        """COLMAP-style ``t = -R @ C`` (x_cam = R x_world + t)."""
        if self.centre is None:
            return None
        t = -(self.R_array @ np.asarray(self.centre, dtype=float))
        return tuple(float(x) for x in t)
```

### `matching/m70/camera_adapter.py:44-64` — def `validate_rotation`

```python
def validate_rotation(R, *, tol: float = _ROT_TOL) -> np.ndarray:
    """Return ``R`` as a float64 (3, 3) array after validating it is a
    finite proper rotation: orthonormal within ``tol`` and det = +1.
    Raises ValueError otherwise (loudly -- a reflection or NaN pose
    must never silently enter the geometry path)."""
    A = np.asarray(R, dtype=np.float64)
    if A.shape != (3, 3):
        raise ValueError("rotation must be 3x3, got shape %r" % (A.shape,))
    if not np.isfinite(A).all():
        raise ValueError("rotation contains non-finite values")
    err = float(np.max(np.abs(A @ A.T - np.eye(3))))
    if err > tol:
        raise ValueError(
            "rotation not orthonormal (max |R R^T - I| = %.3g > %g)"
            % (err, tol))
    det = float(np.linalg.det(A))
    if abs(det - 1.0) > tol:
        raise ValueError(
            "rotation determinant must be +1 (got %.6g); reflections "
            "and scalings are rejected" % det)
    return A
```

### `matching/m70/contracts.py:502-552` — class `GeometryEdge`

```python
class GeometryEdge:
    """One typed continuity relation between two Places of the SAME view.

    All frame-to-frame quantities obey the Directed Frame Rule: ``bearing`` is
    the signed mod-2pi bearing of ``b`` measured in ``a``'s directed frame
    (canonical [0, 2*pi)), ``distance`` is a continuous normalized length
    (r/extent, never floored).  [M3] ``scale_ratio`` was removed (schema v2):
    within a single view's map it could only ever be the dead constant 0.0.
    """
    a: str
    b: str
    kind: str                      # channel-specific typed relation (see ChannelGeometry)
    weight: float                  # graded, continuous in [0, 1]
    bearing: float                 # signed mod-2pi bearing of b in a's frame
    distance: float                # continuous normalized distance, >= 0
    extra: Tuple[Tuple[str, float], ...] = ()   # kind-specific scalars

    def __post_init__(self) -> None:
        for name in ("a", "b", "kind"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        w = _finite(self.weight, "weight")
        if not (0.0 <= w <= 1.0):
            raise ValueError("weight must be in [0, 1], got %r" % (w,))
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "bearing", _mod2pi(self.bearing, "bearing"))
        d = _finite(self.distance, "distance")
        if d < 0.0:
            raise ValueError("distance must be >= 0, got %r" % (d,))
        object.__setattr__(self, "distance", d)
        extra = tuple(self.extra or ())
        for pair in extra:
            if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
                raise ValueError("extra entries must be (name, float): %r" % (pair,))
        object.__setattr__(self, "extra",
                           tuple((str(k), _finite(v, "extra.%s" % k))
                                 for k, v in extra))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EDGE, "a": self.a, "b": self.b, "kind": self.kind,
                "weight": self.weight, "bearing": self.bearing,
                "distance": self.distance,
                "extra": [list(p) for p in self.extra]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GeometryEdge":
        _schema(d, SCHEMA_EDGE)
        return cls(a=d["a"], b=d["b"], kind=d["kind"], weight=d["weight"],
                   bearing=d["bearing"], distance=d["distance"],
                   extra=tuple(tuple(p) for p in d.get("extra", ())))
```

### `matching/m70/contracts.py:328-447` — class `Place`

```python
class Place:
    """One local Patch-Place in one view (Item 2's unit of shared identity)."""
    place_id: str
    view_id: str                    # f"{object_id}:{view_index}"
    object_id: str
    landmark: str                   # one of LANDMARK_FAMILIES
    anchor: Tuple[float, float]     # pixel (x, y) in the view image
    centroid: Tuple[float, float]   # perception-derived object centroid (pixel)
    extent: float                   # active-object extent scale (px), > 0
    frame_angle: float              # DIRECTED frame axis, canonical [0, 2*pi)
    r_norm: float                   # object-centered radius, r/extent, >= 0
    theta: float                    # object-centered angle in the directed frame, [0, 2*pi)
    curvature_norm: float           # scale-normalized supporting curvature
    n_rings: int                    # polar rings in the patch support
    n_sectors: int                  # angular sectors per ring
    #: [v2 / future fovea+3D hook] optional depth slot for the planned
    #: motion-grouped sparse constellation (x, y, z, sigma_z).  Defaults are
    #: inert 0.0: no 2D readout reads them yet, and no 3D machinery exists.
    #:
    #: [M70 Pack 1] ``observable_z`` is the observability gate for those
    #: slots.  HAZARD: ``z = 0.0`` alone is a SENTINEL for "never lifted",
    #: never a measurement of zero depth -- a reader MUST gate on
    #: ``observable_z`` (set True only by a lift whose Depth.observable was
    #: True) before trusting ``z`` / ``sigma_z``.  The default False keeps
    #: every pre-Pack-1 dict / JSON / frozen artifact loading unchanged
    #: (``from_dict`` reads the key with a False fallback, schema unchanged).
    z: float = 0.0
    sigma_z: float = 0.0
    observable_z: bool = False
    #: [Build A2] mask-free soft figure-ground weight in [0, 1].  1.0 means
    #: the figure gate abstained (cluttered / non-uniform backdrop) or the
    #: Place is fully figure; 0.0 means backdrop. Never a hard delete.
    figure_weight: float = 1.0
    #: [Build F2] boundary side-car flags carried on the Place for v2 edges
    #: (corner/junction/border_own/t_junction/vertex_junction/termination).
    #: Empty for v1 so the v1 serialized schema is byte-identical.
    edge_flags: Tuple[Tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ("place_id", "view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        if self.landmark not in LANDMARK_FAMILIES:
            raise ValueError("landmark %r not in %r" % (self.landmark, LANDMARK_FAMILIES))
        object.__setattr__(self, "anchor", _f2(self.anchor, "anchor"))
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "frame_angle", _mod2pi(self.frame_angle, "frame_angle"))
        r = _finite(self.r_norm, "r_norm")
        if r < 0.0:
            raise ValueError("r_norm must be >= 0, got %r" % (r,))
        object.__setattr__(self, "r_norm", r)
        object.__setattr__(self, "theta", _mod2pi(self.theta, "theta"))
        object.__setattr__(self, "curvature_norm", _finite(self.curvature_norm,
                                                           "curvature_norm"))
        z = _finite(self.z, "z")
        sz = _finite(self.sigma_z, "sigma_z")
        if sz < 0.0:
            raise ValueError("sigma_z must be >= 0, got %r" % (sz,))
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_z", sz)
        if not isinstance(self.observable_z, bool):
            raise ValueError("observable_z must be a JSON boolean")
        if self.observable_z and (not math.isfinite(z) or not math.isfinite(sz)
                                  or sz <= 0.0):
            raise ValueError("observable depth requires finite z and sigma_z > 0")
        fw = _finite(self.figure_weight, "figure_weight")
        if fw < 0.0 or fw > 1.0:
            raise ValueError("figure_weight must be in [0, 1], got %r" % (fw,))
        object.__setattr__(self, "figure_weight", fw)
        flags = tuple((str(k), _finite(v, "edge_flags"))
                      for k, v in (self.edge_flags or ()))
        object.__setattr__(self, "edge_flags", flags)
        for name in ("n_rings", "n_sectors"):
            n = int(getattr(self, name))
            if n < 1:
                raise ValueError("%s must be >= 1, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, n)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA_PLACE, "place_id": self.place_id, "view_id": self.view_id,
            "object_id": self.object_id, "landmark": self.landmark,
            "anchor": list(self.anchor), "centroid": list(self.centroid),
            "extent": self.extent, "frame_angle": self.frame_angle,
            "r_norm": self.r_norm, "theta": self.theta,
            "curvature_norm": self.curvature_norm,
            "n_rings": self.n_rings, "n_sectors": self.n_sectors,
            "z": self.z, "sigma_z": self.sigma_z,
            "observable_z": self.observable_z,
            "figure_weight": self.figure_weight,
        }
        #: v1 keeps the exact old serialization; v2 side-car flags are added
        #: only when present (atomic v2 metadata, no v1 schema break).
        if self.edge_flags:
            out["edge_flags"] = [[k, float(v)] for k, v in self.edge_flags]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Place":
        _schema(d, SCHEMA_PLACE)
        return cls(place_id=d["place_id"], view_id=d["view_id"], object_id=d["object_id"],
                   landmark=d["landmark"], anchor=tuple(d["anchor"]),
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   frame_angle=d["frame_angle"], r_norm=d["r_norm"], theta=d["theta"],
                   curvature_norm=d["curvature_norm"], n_rings=int(d["n_rings"]),
                   n_sectors=int(d["n_sectors"]), z=float(d.get("z", 0.0)),
                   sigma_z=float(d.get("sigma_z", 0.0)),
                   #: Older schema-v3 artifacts may omit this field.
                   observable_z=(d.get("observable_z", False)
                                 if isinstance(d.get("observable_z", False), bool)
                                 else (_ for _ in ()).throw(ValueError(
                                     "observable_z must be a JSON boolean"))),
                   figure_weight=float(d.get("figure_weight", 1.0)),
                   edge_flags=tuple((str(k), float(v)) for k, v in
                                    (d.get("edge_flags") or ())))
```

### `matching/m70/contracts.py:770-856` — class `PlaceMap`

```python
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"))
```

### `matching/m70/contracts.py:451-498` — class `PlaceReadouts`

```python
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_READOUTS, "place_id": self.place_id,
                **{c.lower(): list(getattr(self, c.lower())) for c in CHANNELS}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out
```

### `matching/m70/contracts.py:627-711` — class `SharedAlignment`

```python
class SharedAlignment:
    """THE one shared Place A -> Place B correspondence for a view pair.

    Pose carries anisotropic x/y scale and bounded tilt so 45-90 degree
    out-of-plane ETH-80 views are representable without a rigid-2D rejection.
    ``channel_scores`` are evaluated at THIS SAME pair (per channel, no
    per-channel re-alignment).
    """
    query_view: str
    stored_view: str
    pairs: Tuple[Tuple[str, str], ...]      # (place_a, place_b), sorted by a, one-to-one
    rotation: float                         # canonical [0, 2*pi)
    scale_x: float                          # > 0
    scale_y: float                          # > 0
    translation: Tuple[float, float]
    tilt_deg: float                         # out-of-plane tilt, [-90, 90]
    combined_score: float                   # shared-reference score, finite
    channel_scores: Tuple[Tuple[str, float], ...]   # sorted by channel, finite

    def __post_init__(self) -> None:
        for name in ("query_view", "stored_view"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        pairs = tuple(tuple(p) for p in self.pairs)
        seen = set()
        seen_b = set()
        last = None
        for p in pairs:
            if len(p) != 2 or not all(isinstance(s, str) and s for s in p):
                raise ValueError("pairs entries must be (place_id, place_id): %r" % (p,))
            if p[0] in seen:
                raise ValueError("duplicate query place in shared pairs: %r" % (p[0],))
            #: [Finding A] one-to-one means BOTH sides: a duplicate stored
            #: place would silently alias two query Places onto one target.
            if p[1] in seen_b:
                raise ValueError("duplicate stored place in shared pairs: %r" % (p[1],))
            seen.add(p[0])
            seen_b.add(p[1])
            if last is not None and p[0] < last:
                raise ValueError("pairs must be sorted by query place")
            last = p[0]
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "rotation", _mod2pi(self.rotation, "rotation"))
        for name in ("scale_x", "scale_y"):
            s = _finite(getattr(self, name), name)
            if s <= 0.0:
                raise ValueError("%s must be > 0, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, s)
        object.__setattr__(self, "translation", _f2(self.translation, "translation"))
        tilt = _finite(self.tilt_deg, "tilt_deg")
        if not (-90.0 <= tilt <= 90.0):
            raise ValueError("tilt_deg must be in [-90, 90], got %r" % (tilt,))
        object.__setattr__(self, "tilt_deg", tilt)
        object.__setattr__(self, "combined_score", _finite(self.combined_score,
                                                           "combined_score"))
        scores = tuple((str(c), _finite(s, "channel_score")) for c, s in
                       tuple(self.channel_scores or ()))
        got = [c for c, _ in scores]
        if len(set(got)) != len(got) or any(c not in CHANNELS for c in got):
            raise ValueError("channel_scores must be unique M70 channels: %r" % (got,))
        object.__setattr__(self, "channel_scores", tuple(sorted(scores)))

    @property
    def place_pairs(self) -> Tuple[Tuple[str, str], ...]:
        return self.pairs

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_ALIGNMENT, "query_view": self.query_view,
                "stored_view": self.stored_view,
                "pairs": [list(p) for p in self.pairs],
                "rotation": self.rotation, "scale_x": self.scale_x,
                "scale_y": self.scale_y, "translation": list(self.translation),
                "tilt_deg": self.tilt_deg, "combined_score": self.combined_score,
                "channel_scores": [list(s) for s in self.channel_scores]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SharedAlignment":
        _schema(d, SCHEMA_ALIGNMENT)
        return cls(query_view=d["query_view"], stored_view=d["stored_view"],
                   pairs=tuple(tuple(p) for p in d["pairs"]),
                   rotation=d["rotation"], scale_x=d["scale_x"], scale_y=d["scale_y"],
                   translation=tuple(d["translation"]), tilt_deg=d["tilt_deg"],
                   combined_score=d["combined_score"],
                   channel_scores=tuple(tuple(s) for s in d.get("channel_scores", ())))
```

### `matching/m70/geometry_ops.py:24-44` — def `size_ratio`

```python
def size_ratio(parent_scale: float, child_scale: float,
               parent_extent: Optional[float] = None,
               child_extent: Optional[float] = None) -> Optional[float]:
    """log2(child / parent) from declared scales, else measured extents.

    Two positive declared scales win.  Otherwise two positive measured
    extents are used.  If neither pair is available the ratio is ``None``
    (missing measurement), never log2(1) = 0.
    """
    try:
        ps, cs = float(parent_scale), float(child_scale)
    except (TypeError, ValueError):
        ps = cs = 0.0
    if math.isfinite(ps) and math.isfinite(cs) and ps > 0.0 and cs > 0.0:
        return math.log2(cs / ps)
    if (parent_extent is not None and child_extent is not None
            and math.isfinite(float(parent_extent))
            and math.isfinite(float(child_extent))
            and float(parent_extent) > 0.0 and float(child_extent) > 0.0):
        return math.log2(float(child_extent) / float(parent_extent))
    return None
```

### `matching/m70/placemap.py:64-64` — const `PLACE_MIN`

```python
PLACE_MIN: int = 100
```

### `matching/m70/salience.py:275-293` — class `CommonFateSocket`

```python
class CommonFateSocket:
    place_ids: tuple
    flow_observable: bool
    coherence_by_id: Mapping
    hinge_place_ids: tuple
    reason: str

    @classmethod
    def from_scene(cls, scene=None):
        if scene is None:
            return cls((), False, MappingProxyType({}), (), 'static_no_motion')
        flows = scene.field.samples
        valid = {f.place_id: f.coherence for f in flows if f.state == 'measured'
                 and f.confidence > 0 and isfinite(f.coherence)}
        # Opposition endpoints are hinge candidates, not inferred joints.
        hinges = {i for e in scene.geometry.edges if e.kind == 'motion_opposition'
                  and e.a in valid and e.b in valid for i in (e.a, e.b)}
        return cls(tuple(f.place_id for f in flows), bool(valid), MappingProxyType(valid),
                   tuple(sorted(hinges)), 'ok' if valid else 'unobservable_flow')
```

### `perception/local_difference.py:170-177` — class `DenseField`

```python
class DenseField:
    """The field of one image: its nodes plus the maps they were read from."""

    nodes: Tuple[DenseNode, ...]
    #: per-scale (activity, energy, coherence) maps, for the measurements in
    #: `coverage`/`stability` and for a test that wants to look at the field.
    maps: Dict[str, Any] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)
```

### caller `p6ext/runner.py:1-17` (references `Evidence`)

```python
"""Build Q Stage 1: opt-in sequential runner wiring p6ext to the live
M70 contracts (L0 ego guard, L1 tracked-frame placemap, L2 Phase A/B
tracking, L4<->L5 glue via adapters + KeyframeController + Evidence).

OPT-IN ONLY: nothing in live code imports this module and every live
default is unchanged.  Stage 2 (``p6ext.rigidity``) is wired behind
``enable_stage2``; Stage 3 (``p6ext.partgraph``) behind
``enable_stage3`` [Build S] with scores kept in a separate
``partgraph_*`` namespace (never stacked into L5 evidence).
``p6ext.stage0b`` remains unwired.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
```

### caller `p6ext/runner.py:21-49` (references `Evidence`)

```python
from matching.m70 import frontend
from matching.m70 import query_weighting as QW
from matching.m70.camera_adapter import validate_rotation
from matching.m70 import bundle3d as _bundle3d
from matching.m70 import dorsal as _dorsal
from matching.m70.continuity import build_channel_geometries, extract_form_cues
from matching.m70.contracts import CHANNELS, PlaceMap
from matching.m70.correspondence import NoCorrespondence, _unified_channel_sum, match_pair
from matching.m70.placemap import build_place_map
from matching.m70.verify3d import (cloud_depth_order_edges,
                                   depth_order_agreement, planar_twin,
                                   verify_cloud)
from perception.local_difference import DenseField

from .accumulate import Evidence
from .adapters import require_frame, verify_anchor
from .deform import DeformGraph, fit_similarity_2d
from .ego import EgoRegime, classify_ego_regime, estimate_ego
from .keyframe import (AnchorResult, KeyframeController, PartObs, Ports,
                       Status, TopDownBelief)
from .projectors import Ortho, Pinhole, fit_pose
from .rigidity import (Persist, reference_cov, rigidity_2d_test,
                       rigidity_test, seam_test, perspective_relief_px)
from . import partgraph as _partgraph
from .memory_attention import (AttentionConfig, AttentionVerdict,
                               MemoryAttention, try_snapshot)
from .attention_cfg import get_attn
from .ego_cohort import (_ego_similarity_2d, _epoch_order,  # noqa: F401
                       _founding_cohort)  # noqa: F401
```

### caller `p6ext/runner.py:89-117` (references `Lifecycle`)

```python
    except Exception:
        return None, None, None


# --------------------------------------------------------------- track map
class TrackIDMap:
    """Persistent ``track_id <-> place_id`` for one sequence.

    Live `Place.place_id` is re-minted per rebuild
    (`placemap.py:1221`), so cross-frame identity lives HERE, assigned
    by correspondence propagation (`inherit`), never on the frozen
    PlaceMap.  Place ids embed their view_id, so they are unique
    across frames of one runner; a place with no predecessor mints a
    fresh track id, and a track whose place vanishes simply stops
    being observed (the controller's Lifecycle ages it out).
    """

    def __init__(self) -> None:
        self._by_pid: Dict[str, str] = {}
        self._by_track: Dict[str, str] = {}
        self._n = 0

    def _mint(self) -> str:
        self._n += 1
        return "t%05d" % self._n

    def bind(self, track_id: str, place_id: str) -> str:
        prev = self._by_track.get(track_id)
        if prev is not None and prev != place_id:
```

### caller `scripts/inspect_channels.py:147-175` (references `Evidence`)

```python
        if g is None:
            continue
        counts[ch] = dict(Counter(e.kind for e in g.edges))
        lst = []
        for e in g.edges:
            if e.a in idx_of and e.b in idx_of:
                lst.append((idx_of[e.a], idx_of[e.b], e.kind, float(e.weight)))
        out[ch] = lst
    return out, counts


def run_capture(tag, frames, targets, tmp_root, z5=False):
    """Z4 closed-loop run; lightweight capture every frame, rich at targets."""
    import pc_eval_video as PEV
    from p6ext.accumulate import Evidence
    from p6ext.runner import Stage1Runner
    _enr = {}
    if z5:
        _enr = dict(coverage_fill=True)  # [Part 4] typed/additive/colour sole path
    stored, view0 = PEV.enroll(frames, tag, tmp_root, **_enr)
    _z5kw = {}  # [Part 4] Z5 sole path
    r = Stage1Runner(
        [stored], llr_profile=PEV.harness_profile(),
        enable_ego_gate=True, enable_rigidity_2d=True,
        allow_ordinal_depth_edges=True, enable_top_down_feedback=True, **_z5kw)
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks()
    tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    tmax = min(max(targets) + 1, len(frames) - 1)
```

### caller `scripts/inspect_memory.py:1-20` (references `Evidence`)

```python
"""Memory X-ray inspector (READ-ONLY): see what Percept6 holds per frame.

Runs the exact Build-Z3 closed-loop setup of
``scripts/pc_eval_cues_video.py`` (``closed_loop_on``: ego gate +
rigidity-2D + ordinal depth edges + top-down feedback + a SEPARATE
``accumulate_2d`` Evidence sink; strict 2D contract
``depths=None, R_cam_part=None, c_cam=None, fg_mask=None``) over a
video, snapshots the runner's live holdings after every frame as
plain data, then renders:

  * a full multi-panel X-ray PNG (real frame + L0 tracks/ego,
    front-end DenseField lenses + ImageGraph, PlaceMap + boundary
    flags, the 4 segregated channels BOUNDARY/COLOUR/SURFACE/
    STRUCTURE, motion/common-fate/ordinal depth, rigidity/parts/
    TopDownBelief + every cue's abstain reason, and a standalone
    black-background "Pure Memory" panel next to the real frame),
  * a 2-panel Real | Pure Memory comparison PNG,
  * a compact animated MP4 (GIF fallback) over the most active
    contiguous window.

```

### caller `scripts/inspect_memory.py:49-77` (references `Evidence`)

```python
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

import pc_eval_video as PEV  # noqa: E402
from p6ext.accumulate import Evidence  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402

try:
    from scipy.spatial import ConvexHull
except Exception:  # pragma: no cover
    ConvexHull = None

DPI_FULL = 150
CUE_COLORS = {"motion_parallax": "#4db8ff", "occlusion": "#ffb84d",
              "texture_gradient": "#7dff6a"}
COMP_COLORS = ["#ff6b6b", "#4db8ff", "#ffd166", "#7dff6a", "#c792ff",
               "#ff9f43", "#54a0ff", "#5f27cd"]


```

### caller `scripts/inspect_memory.py:1624-1652` (references `Evidence`)

```python
    stored, view0 = PEV.enroll(frames, tag, tmp_root, **_z5_enroll)
    static = _extract_static(view0)
    print(f"[{tag}] dense maps: {sorted(static['maps'])}; graph nodes="
          f"{static['graph_n_nodes']} edges={len(static['graph_edges'])}", flush=True)
    # exact closed_loop_on setup from pc_eval_cues_video.py
    z4_kw = {}
    if args.enable_z4 or args.enable_z5:
        z4_kw = dict()
    # [Part 4] enable_z5_fixes removed: Z5 bundle is unconditional.
    runner = Stage1Runner(
        [stored], llr_profile=PEV.harness_profile(),
        enable_ego_gate=True, enable_rigidity_2d=True,
        allow_ordinal_depth_edges=True, enable_top_down_feedback=True,
        **z4_kw)
    evidence2d = Evidence(runner._score)
    runner.controller.ports.accumulate_2d = evidence2d
    tracker = PEV.LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays = [PEV._track_gray(f) for f in frames]
    tracks_by_t = [None] * len(frames)
    for t in range(1, len(frames)):
        tracks_by_t[t] = tracker.step(grays[t - 1], grays[t])

    snaps, crashes = [], 0
    t0 = time.time()
    for t, fr in enumerate(frames):
        if t == 0:
            ids, prev_xy = [], np.zeros((0, 2))
            cur_xy = np.zeros((0, 2)); bg_mask = np.zeros(0, bool)
```

### caller `scripts/make_traces_z8b.py:6-34` (references `Evidence`)

```python
(incl. Z8a.1 #5/#6 seed_points / border_app / par_hard counters
when the running code records them).
Saves per-frame figure/verdict/freeze/snapshot captures to pkl.
Usage: python scripts/make_traces_z8b.py <tag> [<tag> ...]
Output prefix: $Z8B_TRACE_PREFIX (default /tmp/z8b_trace_)."""
import sys, os, pickle, tempfile, time, traceback
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2; cv2.setNumThreads(1)
import numpy as np
from inspect_channels import load_frames
import pc_eval_video as PEV
from p6ext.accumulate import Evidence
import p6ext.runner as R

T = {'t': -1}
SNAPS = {}
_orig_try = R.try_snapshot
def _try_wrap(pm, gated, cfg):
    snap = _orig_try(pm, gated, cfg)
    if snap is not None:
        SNAPS.setdefault(T['t'], []).append(snap)
    return snap
R.try_snapshot = _try_wrap

WINDOWS = {'cat1': 59, 'cat5': 245, 'cat3': 101, 'white': 121}
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
```

### caller `scripts/make_traces_z8b.py:35-63` (references `Evidence`)

```python
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}

def run(tag):
    frames = load_frames(PATHS[tag], stride=1, width=128)
    tmax = min(WINDOWS[tag], len(frames))
    tmp = tempfile.mkdtemp(prefix=f'z8af_trace_{tag}_')
    stored, view0 = PEV.enroll(frames, tag, tmp, coverage_fill=True)
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                     enable_ego_gate=True, enable_rigidity_2d=True,
                     allow_ordinal_depth_edges=True,
                     enable_top_down_feedback=True,
                     # [Build Z9 Part 0.1] production default: L10
                     )  # [Part 4] L10 ego exclusion unconditional
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks(); tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    figs, verdicts, freeze_log, places_log = {}, {}, {}, {}
    SNAPS.clear()
    crashes = 0; t0 = time.time()
    for t in range(tmax):
        T['t'] = t
        fr = frames[t]
        if t == 0:
            prev_xy = cur_xy = np.zeros((0,2)); bg = np.zeros(0, bool); fg = []
        else:
            ids, prev_xy, cur_xy, ages = tr.step(PEV._track_gray(frames[t-1]), PEV._track_gray(fr))
            bt, _ = PEV._border_textured(PEV._track_gray(fr))
            if len(ids):
                bg, _m = PEV.split_bg_fg(prev_xy, cur_xy, ages, (fr.shape[1], fr.shape[0]),
```

### caller `scripts/make_traces_z95.py:20-48` (references `Evidence`)

```python
import sys
import tempfile
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2  # noqa: E402
cv2.setNumThreads(1)
import numpy as np  # noqa: E402
from inspect_channels import load_frames  # noqa: E402
import pc_eval_video as PEV  # noqa: E402
from p6ext.accumulate import Evidence  # noqa: E402
import p6ext.runner as R  # noqa: E402

MODE = os.environ.get('Z95_MODE', 'unp')
ABLATE = os.environ.get('ABLATE', '')

if MODE == 'boff':
    import p6ext.figure as _fig
    _fig.border_appearance_modes = lambda *a, **k: None

if ABLATE == 'F1':
    def _legacy_greedy(pred_pts, anchors, radius):
        """Pre-F1 assignment: nearest anchor per row, many-to-one,
        unbounded (radius ignored)."""
        out = {}
```

### caller `scripts/make_traces_z95.py:98-126` (references `Evidence`)

```python


def run(tag):
    frames = load_frames(PATHS[tag], stride=1, width=128)
    tmax = min(WINDOWS[tag], len(frames))
    gt = _gt_masks(tag, frames[0].shape[:2]) if MODE == 'pro' else {}
    gt_ts = sorted(gt)
    tmp = tempfile.mkdtemp(prefix=f'z95_trace_{MODE}_{tag}_')
    stored, view0 = PEV.enroll(frames, tag, tmp, coverage_fill=True)
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                     enable_ego_gate=True, enable_rigidity_2d=True,
                     allow_ordinal_depth_edges=True,
                     enable_top_down_feedback=True)
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks()
    tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    figs, verdicts, freeze_log, places_log = {}, {}, {}, {}
    SNAPS.clear()
    crashes = 0
    t0 = time.time()
    frozen = False
    for t in range(tmax):
        T['t'] = t
        fr = frames[t]
        if t == 0:
            prev_xy = cur_xy = np.zeros((0, 2))
            bg = np.zeros(0, bool)
            fg = []
```

### caller `scripts/make_xray_z8b.py:284-312` (references `EgoObs`)

```python
        'motion_parallax_observable_frames': sum(
            1 for t in range(lo,hi+1)
            if int((((figs.get(t,{}).get('seed_info') or {}).get('cue_edges', {}) or {}).get('motion_parallax', 0) or 0)) > 0),
        'dord_figs': sum(1 for t in range(lo,hi+1) if figs.get(t,{}).get('depth_order_present')),
        'par_hard': {
            'par_hard_px_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_hard_px', 0) or 0) for t in range(lo,hi+1)),
            'par_frontier_vetoes_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_frontier_vetoes', 0) or 0) for t in range(lo,hi+1)),
            'par_stripped_px_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_stripped_px', 0) or 0) for t in range(lo,hi+1)),
            'frames_with_par_report': sum(1 for t in range(lo,hi+1) if 'par_hard_px' in (figs.get(t,{}).get('seed_info') or {}))}}
    print(f'  clip {tag} t{lo}-{hi}: popped {pop}/{hi-lo+1} {dict(src_c)}')
    return stats

def render_parallax_strip():
    """[Build Z8a.1 #1] synthetic parallax honesty strip:
    (a) lateral two-plane pan + VERIFIED EgoObs -> parallel flow
    ABSTAINS yaw_translation_ambiguity, 0 edges (the Z8a shortcut
    is closed: ego fit alone cannot witness no-rotation);
    (b) same flow + independent gyro witness -> observable,
    near>far sign-correct (raster shown);
    (c) convergent radial two-plane flow -> observable sign-
    correct WITHOUT any gyro witness (FOE branch);
    (d) pure yaw -> ego PLANAR_2D, dorsal abstains (0 false edges)."""
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts
    from matching.m70.dorsal import MotionField, Flow, GlobalMotion, motion_parallax_order, tracked
    from p6ext.ego import EgoRegime, classify_ego_regime
    from p6ext.figure import build_figure, rasterize_depth_order, seeds_from_points
    rng = np.random.default_rng(7)
    near = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    far = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
```

### caller `scripts/make_xray_z8b.py:326-354` (references `tracked`)

```python
    cue_bare = motion_parallax_order(pm, field, GlobalMotion((320., 240.)), EgoRegime.TRANSLATION_PARALLAX, fg_weights=fw0)
    def _sign(cue):
        ok = tot = 0
        for e in cue.ordinal_edges:
            i, j = int(e.near_id[1:]), int(e.far_id[1:]); tot += 1; ok += int(i < 30 and j >= 30)
        return ok, tot
    ok_g, tot_g = _sign(cue_gyro)
    dord = rasterize_depth_order(cue_gyro, pm.places, (480, 640), support_radius=30.) if cue_gyro.observable else None
    # (c) convergent radial two-plane flow about the centre
    cen = np.array([320., 240.])
    cur_r = prev.copy()
    cur_r[:30] = cen + 1.05 * (prev[:30] - cen)
    cur_r[30:] = cen + 1.015 * (prev[30:] - cen)
    cur_r += rng.normal(0, 0.08, cur_r.shape)
    field_r = tracked(pm, {ids[i]: tuple(cur_r[i]-prev[i]) for i in range(60)})
    cue_rad = motion_parallax_order(pm, field_r, GlobalMotion((320., 240.)), obs, fg_weights=fw0)
    ok_r, tot_r = _sign(cue_rad)
    dord_r = rasterize_depth_order(cue_rad, pm.places, (480, 640), support_radius=30.) if cue_rad.observable else None
    # (d) pure yaw
    th = 0.02; Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    prev_y = prev[:40].copy()
    cur_y = (prev_y-cen)@Rm.T + cen + np.array([2., 0.]) + rng.normal(0, 0.08, prev_y.shape)
    obs_y = classify_ego_regime(prev_y, cur_y, np.ones(40, bool), (640, 480), noise_px=0.35)
    ids_y = [f"p{i}" for i in range(40)]
    pm_y = PlaceMap("v", "o", (320., 240.), 200., 30., places[:40], ro[:40])
    field_y = tracked(pm_y, {ids_y[i]: tuple(cur_y[i]-prev_y[i]) for i in range(40)})
    cue_y = motion_parallax_order(pm_y, field_y, GlobalMotion((320., 240.)), obs_y, fg_weights={p: 0.0 for p in ids_y})
    fig, axs = plt.subplots(1, 4, figsize=(19, 5))
    axs[0].set_facecolor("black")
```

### caller `scripts/pc_eval_cues_video.py:7-35` (references `Evidence`)

```python
pyramidal-LK + Shi-Tomasi replenishment machinery as
pc_eval_video.py (imported, not duplicated; pc_eval_video.py itself
is untouched).

Modes:
  --cues off   strict legacy runner (all Build Z/Z2 flags False)
  --cues on    enable_ego_gate + enable_rigidity_2d +
               allow_ordinal_depth_edges (optional --ablate <cue>)
  --cues both  run off then on per video (combined JSON)

Per-run stats: ego regime counts, tracked-map/drift-valid frames,
ref2d refreshes, rigidity_2d verdicts + top abstain reasons,
common-fate observability (incl. static_object_hold), per-cue
observable frames + mean edges (motion_parallax / occlusion /
texture_gradient / fused), L5 Evidence totals, crash count.

In OFF mode the ego-regime counts come from a driver-side
classify_ego_regime diagnostic on the same track arrays (read-only;
the runner's gate stays False and untouched).  In ON mode they come
from runner.last_ego_obs.

Usage:
  .venv/bin/python scripts/pc_eval_cues_video.py \
      --videos cat1.mov cat3.mov cat5.mov --cues both \
      --out docs/verification/z2-cat-results.json
"""
from __future__ import annotations

import argparse
```

### caller `scripts/pc_eval_cues_video.py:37-65` (references `Evidence`)

```python
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pc_eval_video as PEV  # noqa: E402
from p6ext.accumulate import Evidence  # noqa: E402
from p6ext.ego import EgoRegime, classify_ego_regime  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402

CUE_NAMES = ("motion_parallax", "occlusion", "texture_gradient",
             "common_fate")


def load_video(path, width, max_frames, stride):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    frames, idx, total = [], 0, 0
    while True:
        ok, fr = cap.read()
```

### caller `scripts/pc_eval_cues_video.py:88-116` (references `Evidence`)

```python
    tag = Path(path).stem
    tmp_root = tempfile.mkdtemp(prefix="z3_cues_")
    stored, view0 = PEV.enroll(frames, tag, tmp_root)
    kw = {}
    if cues_on:
        kw = dict(enable_ego_gate=True, enable_rigidity_2d=True,
                  allow_ordinal_depth_edges=True,
                  ablate_cues=(ablate,) if ablate else ())
        if mode == "closed_loop_on":
            kw["enable_top_down_feedback"] = True
    runner = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                          **kw)
    evidence2d = None
    if mode == "closed_loop_on":
        # [Build Z3] SEPARATE 2D Evidence sink: REFRESHED_2D keyframe
        # activity is logged here, never in 3D Evidence.totals().
        evidence2d = Evidence(runner._score)
        runner.controller.ports.accumulate_2d = evidence2d
    tracker = PEV.LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays = [PEV._track_gray(f) for f in frames]
    tracks_by_t = [None] * len(frames)
    for t in range(1, len(frames)):
        tracks_by_t[t] = tracker.step(grays[t - 1], grays[t])

    ego_counts = Counter({r.name: 0 for r in EgoRegime})
    legacy_ego = Counter()
    drift_valid_frames = 0
    tracked_map_frames = 0
```

### caller `scripts/pc_eval_video.py:45-73` (references `DeformGraph`)

```python
import cv2
cv2.setNumThreads(1)  # [Build Z7a determinism] threaded LK/flow reductions are scheduling-dependent; single-thread for reproducible traces
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import frontend  # noqa: E402
from matching.m70.placemap import build_place_map  # noqa: E402
from matching.m70.pipeline import StoredObject  # noqa: E402
from matching.m70.recognition import ViewGraph  # noqa: E402
from matching.m70.continuity import build_channel_geometries  # noqa: E402
from p6ext.deform import DeformGraph, fit_similarity_2d  # noqa: E402
from p6ext.fg_split import _spread_cells, split_bg_fg  # noqa: E402,F401  [Z9 Part 2] moved; re-exported for harness compatibility
import p6ext.runner as R  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402
from dataclasses import replace as _dc_replace  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from matching.m70 import dorsal as _DOR  # noqa: E402
from matching.m70 import bundle3d as _B3D  # noqa: E402
from matching.m70 import camera_adapter as _CA  # noqa: E402
from matching.m70.correspondence import match_pair as _match_pair  # noqa: E402
from matching.m70.correspondence import NoCorrespondence as _NoCorr  # noqa: E402


def harness_profile():
    """Same construction as tests/dense_harness.profile() (the shared
```

### caller `scripts/pc_eval_video.py:574-602` (references `fit_similarity_2d`)

```python
    Pprev = np.array([pos_prev[i] for i in ids_prev], float)
    match_of = {}
    for pl in pm_prev.places:
        d2 = np.linalg.norm(Pprev - np.asarray(pl.anchor, float), axis=1)
        k = int(np.argmin(d2))
        if float(d2[k]) > match_tol:
            continue
        tid = ids_prev[k]
        if tid in pos_next:
            match_of[pl.place_id] = tid
    if len(match_of) < 4:
        return None, [], match_of, None
    _mp = np.array([pos_prev[match_of[pid]] for pid in match_of], float)
    _mc = np.array([pos_next[match_of[pid]] for pid in match_of], float)
    _sim = fit_similarity_2d(_mp, _mc)
    syn_places, syn_reads, pairs = [], [], []
    for pl, rd in zip(pm_prev.places, pm_prev.readouts):
        syn_id = f"syn:{pl.place_id}"
        if pl.place_id in match_of:
            b_xy = tuple(map(float, pos_next[match_of[pl.place_id]]))
            pairs.append((pl.place_id, syn_id))
        elif _sim is not None:
            _s, _R, _t = _sim
            b_xy = tuple(map(float, _s * (_R @ np.asarray(pl.anchor, float)) + _t))
        else:
            continue
        syn_places.append(_dc_replace(pl, place_id=syn_id, view_id=view_id,
                                      anchor=b_xy))
        syn_reads.append(_dc_replace(rd, place_id=syn_id))
```

### caller `scripts/pc_eval_video.py:666-694` (references `DeformGraph`)

```python
    pm0 = build_place_map(str(p0), view_id="stored:0", object_id=tag,
                          descriptor_version="v1", view_input=view,  # [Part 3] was "v2"
                          coverage_fill=bool(coverage_fill))
    geoms0 = build_channel_geometries(pm0, str(p0), view_fields=view.fields)
    stored = StoredObject(tag, (ViewGraph(pm0, geoms0),))
    return stored, view


def run_sequence(frames, tag, *, stage2=False, stage3=False, focal=None,
                 seed=0, bg_disp_px=1.0, verbose=True, geom=None,
                 extra_frames=None, extra_tag=None, lift_idx=(0, 1, 2, 3),
                 causal=False):
    from collections import Counter
    diag = {"verify": [], "channels": [], "deform": []}
    _vs, _cu, _dg = R.Stage1Runner._verify_staged, R._unified_channel_sum, DeformGraph.step

    def vs_wrap(self, cloud, corr, **kw):
        r = _vs(self, cloud, corr, **kw)
        diag["verify"].append({
            "accepted": bool(r.accepted), "reason": r.reason,
            "med": (None if r.median_residual_px is None
                    else float(r.median_residual_px)),
            "det": (None if r.pose is None else float(r.pose.det)),
            "do": list(r.depth_order), "fdo": list(r.flipped_depth_order),
            "nvis": int(r.n_visible), "nvis_m": int(r.n_visible_matched)})
        return r

    def cu_wrap(by_channel, fuse_channels, curves, combo, weights, conf):
        s = _cu(by_channel, fuse_channels, curves, combo, weights, conf)
```

### caller `scripts/pc_eval_w_trackA_bonn.py:477-505` (references `fit_similarity_2d`)

```python
                    ages=[age_hist[t].get(i,0) for i in ids]
                    wh=(fr.shape[1],fr.shape[0])
                    _bt,_bstd=_border_textured(grays[t])
                    if len(ids):
                        bg_mask,split_mode=split_bg_fg(prev_xy,cur_xy,ages,wh,bg_disp_px=1.0,seed=t,border_textured=_bt,return_mode=True)
                    else:
                        bg_mask=np.zeros(0,bool); split_mode="empty"
                    fg_ids=[i for i,b in zip(ids,bg_mask) if not b]
                    if isinstance(split_mode, str) and split_mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
                depths=None;depth_diag={}
                R_cam=recs[t].R_wc; c_cam=R_cam@(-recs[t].C); ref_dist=float(np.linalg.norm(recs[t].C))
                if t>=1 and runner.current_map is not None:
                    t2=(t-2) if causal else min(t+1,n-1)
                    if t2>=0 and t2!=t-1 and t2<len(pos_hist):
                        from p6ext.deform import fit_similarity_2d
                        pm_cur=runner.current_map
                        # [Build Y] identity-based association.
                        # pm_cur places live at epoch t-1: match them
                        # to tracks AT t-1 (nearest <=3px, same epoch,
                        # so the threshold is honest), then follow the
                        # SAME track id to pos_hist[t2] (LKTracks ids
                        # persist across the stride steps; pos_hist is
                        # one tracker stepped frame by frame).  Was:
                        # pm_cur matched directly against pos_hist[t2]
                        # by raw image distance -- at stride 20 the
                        # t-1->t2 motion is >>3px, so nearly every
                        # place was rejected -- and `continue` then
                        # SKIPPED runner.step_frame entirely, silently
                        # dropping frames from the runner sequence.
```

### caller `scripts/pc_eval_w_trackA_bonn.py:584-609` (references `DeformGraph`)

```python
    out={"stride":a.stride,"n_frames":n,"first_wh":list(first_wh),
         "focal_px":float(0.5*(K[0,0]+K[1,1])),
         "frame0_depth_m":{"min":float(v0.min()),"median":float(np.median(v0)),"max":float(v0.max()),"n_valid":int(len(v0))},
         "intrinsics":{"fx":FX,"fy":FY,"cx":CX,"cy":CY,"dist":DIST.tolist()},
         "reprojection":rep,
         "case_diagnostic":diag,
         "enrollment":{"n_places0":len(pm0.places),"n_fused":len(fused),"n_lifted":n_lifted,"n_obs":n_obs,
                       "a0":a0,"b0":b0,"fit_n":fit_n},
         "runs":results}
    Path(a.out).write_text(json.dumps(out,indent=1,default=str))
    print("wrote",a.out,flush=True)

_deform_step_log=[]
def _make_wrapped_deform_step():
    _orig=_defmod.DeformGraph.step
    def _wrapped(self, obs):
        res=_orig(self, obs)
        info=res[1] if isinstance(res,tuple) and len(res)>1 else {}
        M=len(getattr(self,"G",[]))
        _deform_step_log.append({"n_obs":info.get("n_obs"),"prior_driven_frac":info.get("prior_driven_frac"),"M":M})
        return res
    return _wrapped
_defmod.DeformGraph.step=_make_wrapped_deform_step()

if __name__=="__main__":
    main()
```

### caller `p6ext/adapters.py:1-17` (references `AnchorResult`)

```python
"""Glue to your repo. Functions are injected, so nothing here imports it."""
import numpy as np
from .keyframe import AnchorResult, Status
from .projectors import Ortho


def ortho_from_pose(pose, sample_points):
    """OrthographicPose -> (Ortho, R, t3). Checks the assumed xy = s*(R X)[:2] + t."""
    R = np.array(pose.R, float)
    t = np.r_[np.array(pose.t, float) / pose.scale, 0.0]
    proj = Ortho(pose.scale)
    X = np.asarray(sample_points, float)
    if not np.allclose(proj.project(X @ R.T + t), pose.project(X)[0], atol=1e-6):
        raise ValueError("OrthographicPose.project convention differs from adapter")
    return proj, R, t


```

### caller `p6ext/adapters.py:23-51` (references `AnchorResult`)

```python


def verify_anchor(verify_cloud, build_inputs, refresh_2d=None,
                  min_correspondences=4, **verify_kwargs):
    """build_inputs(obs, reasons, allow_3d) -> None, or
    (cloud, correspondences, depth_order_edges, inlier_ids(result)).
    Edges must be in the target view's frame."""
    def anchor(obs, reasons, allow_3d):
        #: [Build Q guard] allow_3d is enforced HERE, not delegated:
        #: with allow_3d=False the 3D verification never runs (no
        #: cloud build, no verify_cloud) -- fall back to the 2D
        #: refresh on drift, else abstain.
        if not allow_3d:
            if refresh_2d and "drift" in reasons and refresh_2d(obs):
                return AnchorResult(Status.REFRESHED_2D)
            return AnchorResult(Status.ABSTAINED)
        inputs = build_inputs(obs, reasons, allow_3d)
        if inputs is None:
            if refresh_2d and "drift" in reasons and refresh_2d(obs):
                return AnchorResult(Status.REFRESHED_2D)
            return AnchorResult(Status.ABSTAINED)
        cloud, corr, edges, inlier_ids = inputs
        r = verify_cloud(cloud, corr, depth_order_edges=edges,
                         min_correspondences=min_correspondences, **verify_kwargs)
        if r.n_correspondences < min_correspondences:
            return AnchorResult(Status.ABSTAINED)
        if not r.accepted:
            return AnchorResult(Status.REJECTED)
        return AnchorResult(Status.ACCEPTED, tuple(inlier_ids(r)))
```
