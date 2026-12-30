"""Glue to your repo. Functions are injected, so nothing here imports it."""
import numpy as np
from mechanisms.motion_ego_rigidity.keyframe import AnchorResult, Status
from mechanisms.motion_ego_rigidity.projectors import Ortho


def ortho_from_pose(pose, sample_points):
    """OrthographicPose -> (Ortho, R, t3). Checks the assumed xy = s*(R X)[:2] + t."""
    R = np.array(pose.R, float)
    t = np.r_[np.array(pose.t, float) / pose.scale, 0.0]
    proj = Ortho(pose.scale)
    X = np.asarray(sample_points, float)
    if not np.allclose(proj.project(X @ R.T + t), pose.project(X)[0], atol=1e-6):
        raise ValueError("OrthographicPose.project convention differs from adapter")
    return proj, R, t


def require_frame(depths, view_id):
    bad = [d.place_id for d in depths if d.frame_view_id != view_id]
    if bad:
        raise ValueError(f"depths not in frame {view_id}: {bad[:3]}")
    return [d for d in depths if d.observable]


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
    return anchor