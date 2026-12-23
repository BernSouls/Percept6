"""Coarse-to-fine 3D geometric verification [Build I, Step 3].

Pipeline position: appearance shortlist first (``summary_sig``,
retrieval-only -- Step 1), then 3D verification of a candidate gallery
cloud against a query view.  Nothing here blends appearance into the
geometric score, and geometric scores are reported separately from BAG
in evaluation.

Conventions (matching ``bundle3d`` / ``dorsal``): camera x right, y
down, z INTO the image; world-to-camera ``C(elev, azim) = Rx @ Ry``.
A query point is ``x = s * (R X)[0:2] + t``.

Pose: FIXED-scale orthographic, 5 DOF (rotation 3 + translation 2) --
three non-collinear points over-determine it, but the robustness floor
here is ``>= 4`` non-collinear correspondences.  ``det(R) = +1`` is
enforced by construction (rows orthonormalised, third row = cross
product).  The reflection / depth-sign twin (third row negated,
``det = -1``) projects identically, so it is resolved by depth-order
agreement (dorsal ``depth_order`` edges, plus any caller-supplied
signed border-ownership near/far pairs), never by point count alone;
the returned pose always has ``det = +1``.

Visibility: cloud pins are projected under the pose; a pin is predicted
occluded when a strictly nearer pin projects within ``radius_px``.
Predicted-visible pins must correspond; predicted-occluded pins abstain.
The visibility-conditioned dustbin is OPT-IN (``visibility_dustbin``):
with it, unmatched predicted-occluded pins are neutral while unmatched
predicted-visible pins pay the calibrated dustbin LLR at ``pair_q = 0``;
the default (off) keeps the previous behaviour -- every unmatched pin
pays -- intact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "OrthographicPose", "VerificationResult", "estimate_orthographic_pose",
    "flipped_pose", "predict_points", "predict_visible",
    "depth_order_agreement", "cloud_depth_order_edges", "verify_cloud",
]


@dataclass(frozen=True)
class OrthographicPose:
    """Fixed-scale orthographic pose: ``x = scale * (R X)[0:2] + t``."""

    R: tuple          # 3x3 rows, world-to-camera rotation
    t: tuple          # 2-vector translation (px)
    scale: float = 1.0

    @property
    def det(self) -> float:
        return float(np.linalg.det(np.asarray(self.R, dtype=float)))

    def project(self, points3d):
        X = np.asarray(points3d, dtype=float)
        cam = X @ np.asarray(self.R, dtype=float).T
        xy = self.scale * cam[:, :2] + np.asarray(self.t, dtype=float)
        return xy, self.scale * cam[:, 2]


def _orthonormal_rows(m):
    """Project two row vectors onto the first two rows of a rotation."""
    n1 = float(np.linalg.norm(m[0]))
    if not (math.isfinite(n1) and n1 > 0):
        raise ValueError("degenerate pose rows")
    u1 = m[0] / n1
    w = m[1] - float(m[1] @ u1) * u1
    n2 = float(np.linalg.norm(w))
    if not (math.isfinite(n2) and n2 > 0):
        raise ValueError("degenerate pose rows")
    u2 = w / n2
    u3 = np.cross(u1, u2)
    return np.array([u1, u2, u3])


def _expm_so3(w):
    """Rotation matrix for rotation-vector ``w`` (Rodrigues)."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + np.array([[0.0, -w[2], w[1]],
                                     [w[2], 0.0, -w[0]],
                                     [-w[1], w[0], 0.0]])
    k = np.asarray(w, dtype=float) / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _huber_rho(resid_norms, delta_px):
    """Sum of Huber rho (quadratic below ``delta_px``, linear above)."""
    rn = np.asarray(resid_norms, dtype=float)
    d = float(delta_px)
    return float(np.sum(np.where(rn <= d, 0.5 * rn ** 2,
                                 d * (rn - 0.5 * d))))


def _residual_norms(R, t, X, x, scale):
    pred = scale * (X @ np.asarray(R, dtype=float).T)[:, :2] \
        + np.asarray(t, dtype=float)
    return np.linalg.norm(pred - x, axis=1)


def _refine_pose(R, t, X, x, scale, *, huber_px: float = 4.0,
                 max_iter: int = 50):
    """Levenberg-Marquardt on (rotation-vector increment, translation)
    at FIXED scale, minimising the Huber-robust reprojection cost.

    The orthonormalised affine rows are only an initializer: for
    (near-)planar clouds the min-norm lstsq rows are distorted
    off-plane, so reprojection error is minimised directly on SO(3).
    Updates ``R <- expm(w) R`` keep det = +1 exactly.

    [Build J / Part 1B] every step is ACCEPTED ONLY when it strictly
    decreases the robust cost; otherwise the damping ``lam`` grows and
    the step is retried/rejected.  The returned pose therefore never
    has a larger Huber reprojection cost than the initializer (the
    plain Gauss-Newton version always accepted its step, which could
    diverge on outlier-contaminated or near-degenerate inputs)."""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(X)
    if not (math.isfinite(huber_px) and huber_px > 0):
        raise ValueError("huber_px must be finite and > 0")
    E = np.eye(3)
    best_cost = _huber_rho(_residual_norms(R, t, X, x, scale), huber_px)
    best_R, best_t = R.copy(), t.copy()
    lam = 1e-3
    for _ in range(int(max_iter)):
        V = X @ best_R.T
        pred = scale * V[:, :2] + best_t
        rn = np.linalg.norm(pred - x, axis=1)
        if float(rn @ rn) < 1e-24:
            break
        w_pt = np.where(rn <= huber_px, 1.0,
                        huber_px / np.maximum(rn, 1e-300))
        sw = np.repeat(np.sqrt(w_pt), 2)
        r = (pred - x).reshape(-1) * sw
        J = np.zeros((2 * n, 5))
        for k in range(3):
            J[0::2, k] = scale * (np.cross(E[k], V))[:, 0]
            J[1::2, k] = scale * (np.cross(E[k], V))[:, 1]
        J[0::2, 3] = 1.0
        J[1::2, 4] = 1.0
        Jw = J * sw[:, None]
        A = Jw.T @ Jw
        gvec = Jw.T @ r
        diag = np.maximum(np.diag(A), 1e-12)
        accepted = False
        for _try in range(30):
            try:
                delta = np.linalg.solve(A + lam * np.diag(diag), -gvec)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if not np.isfinite(delta).all():
                lam *= 10.0
                continue
            cand_R = _expm_so3(delta[:3]) @ best_R
            cand_t = best_t + delta[3:]
            cand_cost = _huber_rho(
                _residual_norms(cand_R, cand_t, X, x, scale), huber_px)
            if cand_cost < best_cost:
                tiny = float(np.linalg.norm(delta)) < 1e-12
                best_cost, best_R, best_t = cand_cost, cand_R, cand_t
                lam = max(lam / 3.0, 1e-9)
                accepted = True
                if tiny:
                    return best_R, best_t
                break
            lam *= 10.0
            if lam > 1e9:
                break
        if not accepted:
            break
    return best_R, best_t


def _affine_pose(X, x, scale):
    """Orthonormalised affine-rows pose from one point set (no refine).

    Returns ``(R, t, s)``; raises ValueError on degenerate rows/scale.
    With ``scale=None`` the scale is the mean affine row norm."""
    xm = X.mean(axis=0)
    ym = x.mean(axis=0)
    sol, *_ = np.linalg.lstsq(X - xm, x - ym, rcond=None)
    m = sol.T                                    # 2x3
    if scale is None:
        s = 0.5 * (float(np.linalg.norm(m[0]))
                   + float(np.linalg.norm(m[1])))
        if not (math.isfinite(s) and s > 0):
            raise ValueError("degenerate pose scale")
    else:
        s = float(scale)
    if not (math.isfinite(s) and s > 0):
        raise ValueError("invalid pose scale")
    R = _orthonormal_rows(m / s)
    t = ym - s * (R @ xm)[:2]
    return R, t, s


def estimate_orthographic_pose(points3d, points2d, *, scale=None,
                               huber_px: float = 4.0,
                               ransac_trials: int = 512,
                               ransac_seed: int = 12345):
    """Fixed-scale orthographic pose from >= 4 non-collinear pairs.

    ``scale`` is FIXED when supplied (the caller passes the gallery/query
    extent ratio).  When ``scale=None`` it is estimated from the mean row
    norm of the unconstrained affine fit -- a documented fallback only.

    [Build J / Part 1B] the initializer is DETERMINISTIC RANSAC over
    4-point subsets (exhaustive when C(n,4) fits the trial budget,
    otherwise a fixed-seed sample), scored by the Huber-robust
    reprojection cost over ALL points; the winner is refit on its
    inliers (residual <= 3*``huber_px``) and polished by the
    step-rejecting LM refiner.  Correspondence sets from the matcher
    carry a heavy-tailed error floor (Build I Step 2: median 2.50px,
    p90 8.51px, p99 16.23px), so the plain whole-set lstsq initializer
    could be dragged by a minority of gross mismatches; with exact
    inputs every subset is exact and recovery is unchanged."""
    X = np.asarray(points3d, dtype=float)
    x = np.asarray(points2d, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or x.shape != (X.shape[0], 2):
        raise ValueError("need (n,3) points and (n,2) image points")
    n = len(X)
    if n < 4:
        raise ValueError("need >= 4 correspondences (robustness floor)")
    if not (np.isfinite(X).all() and np.isfinite(x).all()):
        raise ValueError("non-finite pose inputs")
    if not (math.isfinite(huber_px) and huber_px > 0):
        raise ValueError("huber_px must be finite and > 0")
    if scale is not None and not (math.isfinite(float(scale))
                                  and float(scale) > 0):
        raise ValueError("invalid pose scale")
    Xc = X - X.mean(axis=0)
    sv = np.linalg.svd(Xc, compute_uv=False)
    if sv[0] <= 0 or sv[1] <= 1e-9 * sv[0]:
        raise ValueError("collinear points do not determine a pose")

    def _subset_non_collinear(idx):
        s = np.linalg.svd(X[idx] - X[idx].mean(axis=0), compute_uv=False)
        return s[0] > 0 and s[1] > 1e-9 * s[0]

    from itertools import combinations
    if n == 4:
        subsets = [np.arange(4)]
    elif math.comb(n, 4) <= int(ransac_trials):
        subsets = [np.array(c) for c in combinations(range(n), 4)]
    else:
        rng = np.random.default_rng(int(ransac_seed))
        subsets = [rng.choice(n, size=4, replace=False)
                   for _ in range(int(ransac_trials))]
    best = None                                   # (cost, R, t, s, resid)
    for idx in subsets:
        if not _subset_non_collinear(idx):
            continue
        try:
            R_i, t_i, s_i = _affine_pose(X[idx], x[idx], scale)
        except ValueError:
            continue
        resid = _residual_norms(R_i, t_i, X, x, s_i)
        cost = _huber_rho(resid, huber_px)
        if best is None or cost < best[0]:
            best = (cost, R_i, t_i, s_i, resid)
    if best is None:
        # every minimal subset degenerate: whole-set initializer (the
        # pre-J behaviour); raises ValueError if truly degenerate.
        R, t, s = _affine_pose(X, x, scale)
        R, t = _refine_pose(R, t, X, x, s, huber_px=huber_px)
        scale = s
    else:
        _, R, t, s, resid = best
        inl = np.nonzero(resid <= 3.0 * float(huber_px))[0]
        if len(inl) >= 4 and _subset_non_collinear(inl):
            #: iterated MAD re-gating: a gross mismatch can land INSIDE
            #: the first gate (<= 3*huber) and still bias the refit, so
            #: re-gate on each refined pose at 5*MAD-sigma of the current
            #: inliers and refit on the survivors.  Candidates compete
            #: on the full-set Huber cost (the RANSAC objective), so a
            #: collapsing gate can never make the answer worse.
            cands = [(best[0], R, t, s)]
            cur = inl
            for _pass in range(3):
                try:
                    Rc, tc, sc = _affine_pose(X[cur], x[cur], scale)
                except ValueError:
                    break
                Rc, tc = _refine_pose(Rc, tc, X[cur], x[cur], sc,
                                      huber_px=huber_px)
                resid_c = _residual_norms(Rc, tc, X, x, sc)
                cands.append((_huber_rho(resid_c, huber_px), Rc, tc, sc))
                sigma = 1.4826 * float(np.median(resid_c[cur]))
                gate = max(5.0 * sigma, 1e-9)
                nxt = np.nonzero(resid_c <= gate)[0]
                if (len(nxt) < 4 or len(nxt) == len(cur)
                        or not _subset_non_collinear(nxt)):
                    break
                cur = nxt
            _, R, t, s = min(cands, key=lambda c: c[0])
        else:
            R, t = _refine_pose(R, t, X, x, s, huber_px=huber_px)
        scale = s
    pose = OrthographicPose(
        R=tuple(tuple(float(v) for v in row) for row in R),
        t=tuple(map(float, t)), scale=scale)
    if abs(pose.det - 1.0) > 1e-9:               # pragma: no cover
        raise ValueError("pose determinant is not +1")
    return pose


def flipped_pose(pose: OrthographicPose) -> OrthographicPose:
    """Depth-sign twin: third row negated (det = -1).  Projects to the
    identical image points; only depth ordering / ownership differs."""
    R = [list(map(float, pose.R[0])), list(map(float, pose.R[1])),
         [-float(v) for v in pose.R[2]]]
    return OrthographicPose(R=tuple(tuple(r) for r in R), t=pose.t,
                            scale=pose.scale)


def predict_points(pose: OrthographicPose, points3d):
    """(xy_px, z_px) of cloud points under ``pose``."""
    return pose.project(points3d)


def predict_visible(xy, z, *, radius_px=None):
    """Predicted visibility under a pose: a pin is occluded when a
    strictly nearer pin projects within ``radius_px`` of it."""
    xy = np.asarray(xy, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(xy)
    if radius_px is None or n == 0:
        return np.ones(n, dtype=bool)
    if not (math.isfinite(radius_px) and radius_px >= 0):
        raise ValueError("invalid visibility radius")
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)
    nearer = z[None, :] < z[:, None] - 1e-9
    occluded = ((d2 <= float(radius_px) ** 2) & nearer).any(axis=1)
    return ~occluded


def cloud_depth_order_edges(points_by_id, pin_pairs, *, pose=None,
                            min_dz: float = 0.0):
    """LIVE depth-order edges from triangulated cloud depth differences.

    ``pin_pairs``: iterable of (pin_a, pin_b) candidate adjacencies
    (e.g. neighbouring pins in an enrolled view).  For each pair present
    in ``points_by_id`` the NEARER pin is the one with smaller camera z
    under ``pose`` when a pose is supplied (pose-transported ordering:
    the enrolled view nearest the query supplies the ordering, which is
    then tested under the fitted query pose); with ``pose=None`` the
    canonical cloud z orders the pair.  Pairs with |dz| <= ``min_dz``
    are dropped as uninformative.  Returns [(near_id, far_id), ...] in
    deterministic (sorted-pair) order.  This replaces the Build I eval's
    dorsal-``analyze`` edges, which were vacuous ([0, 0]) because
    ``lift_places_3d`` without camera motion yields no observable depths.
    """
    pairs = sorted({(a, b) if a <= b else (b, a) for a, b in pin_pairs})
    usable = [(a, b) for a, b in pairs
              if a in points_by_id and b in points_by_id and a != b]
    if not usable:
        return []
    if pose is not None:
        _, z = predict_points(pose, [points_by_id[a] for a, _ in usable])
        _, zb = predict_points(pose, [points_by_id[b] for _, b in usable])
        dz = np.asarray(z) - np.asarray(zb)
    else:
        dz = np.array([float(points_by_id[a][2])
                       - float(points_by_id[b][2]) for a, b in usable])
    out = []
    for (a, b), d in zip(usable, dz):
        if abs(float(d)) <= float(min_dz):
            continue
        out.append((a, b) if d < 0 else (b, a))
    return out


def depth_order_agreement(pose: OrthographicPose, points_by_id,
                          edges) -> Tuple[int, int]:
    """(agreements, total) over ``(near_id, far_id)`` edges: the near
    pin must project strictly in front (smaller camera z)."""
    pairs = [(a, b) for a, b in edges
             if a in points_by_id and b in points_by_id]
    near = [a for a, _ in pairs]
    far = [b for _, b in pairs]
    if not near:
        return (0, 0)
    _, z = predict_points(pose, [points_by_id[k] for k in near])
    _, zf = predict_points(pose, [points_by_id[k] for k in far])
    return (int((np.asarray(z) < np.asarray(zf)).sum()), len(near))


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    pose: Optional[OrthographicPose]
    residuals_px: tuple
    median_residual_px: Optional[float]
    n_cloud: int
    n_correspondences: int
    visible: tuple
    n_visible: int
    n_visible_matched: int
    n_visible_unmatched: int
    n_occluded_unmatched: int
    score: float
    depth_order: tuple          # (agree, total) for the returned pose
    flipped_depth_order: tuple  # (agree, total) for the det=-1 twin
    reason: str


def _cloud_arrays(cloud):
    if isinstance(cloud, Mapping):
        ids = list(cloud.keys())
        pts = [cloud[k] for k in ids]
    else:
        ids = [pid for pid, _ in cloud]
        pts = [p for _, p in cloud]
    X = np.asarray(pts, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or len(set(ids)) != len(ids):
        raise ValueError("cloud must be unique (pin_id, xyz) triples")
    return ids, X


def verify_cloud(cloud, correspondences, query_pm=None, *, dustbin_llr=None,
                 visibility_dustbin: bool = False, scale=None,
                 visibility_radius_px=None, gate_px=None,
                 accept_median_px: float = 2.0, min_correspondences: int = 4,
                 min_visible_fraction: float = 0.5,
                 pose_huber_px: Optional[float] = None,
                 depth_order_edges: Sequence = ()):
    """Verify a gallery cloud against a query view.

    ``cloud``: pin_id -> (x, y, z) (canonical ref frame) or (pin_id, xyz)
    pairs.  ``correspondences``: pin_id -> query anchor (x, y), OR
    pin_id -> query place_id when ``query_pm`` is supplied (anchors are
    resolved from it).  ``dustbin_llr``: optional calibrated curve;
    matched pins score ``LLR(pair_q)``, unmatched penalties use
    ``LLR(0)`` (visibility-conditioned only when the opt-in flag is on).
    """
    ids, X = _cloud_arrays(cloud)
    by_id = {pid: X[i] for i, pid in enumerate(ids)}
    if query_pm is not None:
        anchors = {p.place_id: p.anchor for p in query_pm.places}
        corr = {k: anchors[v] for k, v in correspondences.items()
                if k in by_id and v in anchors}
    else:
        corr = {k: v for k, v in correspondences.items() if k in by_id}
    if gate_px is None:
        gate_px = float(max(1.0, 0.25 * (X.max() - X.min())))
    if not (math.isfinite(gate_px) and gate_px > 0
            and math.isfinite(accept_median_px) and accept_median_px >= 0
            and isinstance(min_correspondences, int)
            and min_correspondences >= 4
            and 0.0 <= min_visible_fraction <= 1.0):
        raise ValueError("invalid verification controls")
    if len(corr) < min_correspondences:
        return VerificationResult(
            False, None, (), None, len(ids), len(corr),
            tuple([True] * len(ids)), len(ids), 0, len(ids), 0, -math.inf,
            (0, 0), (0, 0), "too_few_correspondences")
    paired_ids = [pid for pid in ids if pid in corr]
    Xp = np.array([by_id[pid] for pid in paired_ids], dtype=float)
    xp = np.array([corr[pid] for pid in paired_ids], dtype=float)
    try:
        pose = estimate_orthographic_pose(
            Xp, xp, scale=scale,
            **({} if pose_huber_px is None
               else {"huber_px": float(pose_huber_px)}))
    except ValueError as exc:
        return VerificationResult(
            False, None, (), None, len(ids), len(corr),
            tuple([True] * len(ids)), len(ids), 0, len(ids), 0, -math.inf,
            (0, 0), (0, 0), "pose_failed:%s" % exc)
    xy_pred, _ = pose.project(Xp)
    residuals = np.linalg.norm(xp - xy_pred, axis=1)
    xy_all, z_all = pose.project(X)
    visible = predict_visible(xy_all, z_all, radius_px=visibility_radius_px)
    matched = np.array([pid in corr for pid in ids])
    vis_matched = int((visible & matched).sum())
    vis_unmatched = int((visible & ~matched).sum())
    occ_unmatched = int((~visible & ~matched).sum())
    agree = depth_order_agreement(pose, by_id, depth_order_edges)
    agree_flip = depth_order_agreement(flipped_pose(pose), by_id,
                                       depth_order_edges)

    def _llr(q):
        return float(dustbin_llr.score(q)) if dustbin_llr is not None \
            else None

    score = 0.0
    for r in residuals:
        q = min(1.0, max(0.0, 1.0 - float(r) / gate_px))
        v = _llr(q)
        score += v if v is not None else -float(r)
    penalty = _llr(0.0)
    if penalty is None:
        penalty = -float(gate_px)
    score += penalty * vis_unmatched
    if not visibility_dustbin:
        score += penalty * occ_unmatched
    median_resid = float(np.median(residuals))
    frac = vis_matched / max(1, int(visible.sum()))
    accepted = bool(median_resid <= accept_median_px
                    and vis_matched >= min_correspondences
                    and frac >= min_visible_fraction)
    return VerificationResult(
        accepted, pose, tuple(map(float, residuals)), median_resid,
        len(ids), len(corr), tuple(bool(v) for v in visible),
        int(visible.sum()), vis_matched, vis_unmatched, occ_unmatched,
        float(score), agree, agree_flip,
        "ok" if accepted else "rejected")
