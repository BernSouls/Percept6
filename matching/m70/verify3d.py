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
    "depth_order_agreement", "verify_cloud",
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


def _refine_pose(R, t, X, x, scale):
    """Gauss-Newton on (rotation-vector increment, translation) at FIXED
    scale.  The orthonormalised affine rows are only an initializer:
    for (near-)planar clouds the min-norm lstsq rows are distorted
    off-plane, so reprojection error is minimised directly on SO(3).
    Updates ``R <- expm(w) R`` keep det = +1 exactly."""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(X)
    E = np.eye(3)
    for _ in range(25):
        V = X @ R.T
        pred = scale * V[:, :2] + t
        r = (pred - x).reshape(-1)
        if float(r @ r) < 1e-24:
            break
        J = np.zeros((2 * n, 5))
        for k in range(3):
            J[0::2, k] = scale * (np.cross(E[k], V))[:, 0]
            J[1::2, k] = scale * (np.cross(E[k], V))[:, 1]
        J[0::2, 3] = 1.0
        J[1::2, 4] = 1.0
        A = J.T @ J + 1e-12 * np.eye(5)
        delta = np.linalg.solve(A, -(J.T @ r))
        R = _expm_so3(delta[:3]) @ R
        t = t + delta[3:]
        if float(np.linalg.norm(delta)) < 1e-12:
            break
    return R, t


def estimate_orthographic_pose(points3d, points2d, *, scale=None):
    """Fixed-scale orthographic pose from >= 4 non-collinear pairs.

    ``scale`` is FIXED when supplied (the caller passes the gallery/query
    extent ratio).  When ``scale=None`` it is estimated from the mean row
    norm of the unconstrained affine fit -- a documented fallback only.
    """
    X = np.asarray(points3d, dtype=float)
    x = np.asarray(points2d, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or x.shape != (X.shape[0], 2):
        raise ValueError("need (n,3) points and (n,2) image points")
    if len(X) < 4:
        raise ValueError("need >= 4 correspondences (robustness floor)")
    if not (np.isfinite(X).all() and np.isfinite(x).all()):
        raise ValueError("non-finite pose inputs")
    xm = X.mean(axis=0)
    ym = x.mean(axis=0)
    Xc = X - xm
    xc = x - ym
    sv = np.linalg.svd(Xc, compute_uv=False)
    if sv[0] <= 0 or sv[1] <= 1e-9 * sv[0]:
        raise ValueError("collinear points do not determine a pose")
    # unconstrained affine camera rows (3x2), then project to SO(3)
    sol, *_ = np.linalg.lstsq(Xc, xc, rcond=None)
    m = sol.T                                    # 2x3
    if scale is None:
        scale = 0.5 * (float(np.linalg.norm(m[0]))
                       + float(np.linalg.norm(m[1])))
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError("degenerate pose scale")
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError("invalid pose scale")
    R = _orthonormal_rows(m / scale)
    t = ym - scale * (R @ xm)[:2]
    R, t = _refine_pose(R, t, X, x, scale)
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
        pose = estimate_orthographic_pose(Xp, xp, scale=scale)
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
