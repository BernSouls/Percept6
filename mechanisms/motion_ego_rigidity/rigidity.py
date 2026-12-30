from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from mechanisms.motion_ego_rigidity.projectors import fit_pose, whitener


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
