"""Build Y gates: follow-up audit fixes (docs/verification/y-summary.md).

 1 _assemble_part_obs honours the Build X Drift abstention: tids
   absent from _drift_by_tid (ego unobservable / no head place)
   stay absent from PartObs.drift_residual_px instead of falling
   back to the post-L2 residual r (which negated the abstention
   at runner.py:1271-1276 and understated drift on unobservable
   streaks).
 2 _build_inputs feeds verify_cloud a weak-perspective-consistent
   cloud X=(u-cx)*zbar/f, Y=(v-cy)*zbar/f, Z=z (identity
   reprojection exact) instead of per-point perspective
   backprojection (u-cx)*z/f, whose radial error
   (u-cx)*(z/zbar-1) gave median_resid 4.6px at ZERO motion with
   exact depths -- rejecting true anchors on deep relief.  The
   verifier itself stays orthographic (pinhole-first NO-GO
   unchanged); only the feed is made consistent with it.
"""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from mechanisms.geometry_3d.verify3d import verify_cloud
from mechanisms.motion_ego_rigidity.keyframe import Drift
from mechanisms.orchestrator.runner import Stage1Runner


def test_drift_abstention_honoured_in_assemble():
    r = Stage1Runner([], enable_stage2=True)
    r._drift_by_tid = {"t_ok": np.array([0.5, 0.0])}
    # t_bad abstained upstream (not in _drift_by_tid); its rec
    # residual r is the post-L2 residual, which must NOT leak in.
    recs = [("t_ok", 1.0, np.array([9.0, 0.0]), None),
            ("t_bad", 1.0, np.array([3.0, 0.0]), None)]
    obs = r._assemble_part_obs(recs, "part", None, None, 0.0, None)
    assert len(obs) == 1
    drift = obs[0].drift_residual_px
    assert set(drift) == {"t_ok"}
    assert np.allclose(drift["t_ok"], [0.5, 0.0])
    # downstream: Drift.update sees only the abstention-surviving tid
    d = Drift(alpha=1.0, min_n=1)
    d.update(drift)
    assert set(d.m) == {"t_ok"}


def _rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def test_build_inputs_weak_perspective_feed():
    rng = np.random.default_rng(3)
    f = 108.56
    cx0, cy0 = 63.5, 47.5
    n = 40
    anchors = [(float(rng.uniform(8, 120)), float(rng.uniform(8, 88)))
               for _ in range(n)]
    zs = [float(z) for z in rng.uniform(1.46, 3.73, n)]
    places = [NS(place_id=f"s{i}", anchor=anchors[i], z=zs[i],
                 observable_z=True) for i in range(n)]
    view_pm = NS(places=places, centroid=(64.0, 48.0), extent=110.0,
                 view_id="stored:0")
    r = Stage1Runner([], enable_stage2=True, focal_px=f,
                     accept_median_px=2.0)
    r._image = np.zeros((96, 128, 3), np.uint8)
    r.stored = [NS(object_id="o", views=[NS(places=view_pm)])]
    r._pm = NS(place_ids=[f"c{i}" for i in range(n)],
               view_id="tracked:0", extent=110.0)
    r._depths = []
    pairs = [(f"c{i}", f"s{i}") for i in range(n)]
    r._pass1 = lambda v, pm=None: {"alignment": NS(pairs=pairs),
                                   "scores": {}}
    out = r._build_inputs(NS(), [], True)
    assert out is not None
    cloud, _corr, _edges, _inl = out
    zbar = float(np.mean(zs))
    # exact weak-perspective embedding (the old perspective feed
    # differs by (u-cx)*(z/zbar-1): up to ~20px here)
    for i in range(n):
        ex = (anchors[i][0] - cx0) * zbar / f
        ey = (anchors[i][1] - cy0) * zbar / f
        assert abs(cloud[f"s{i}"][0] - ex) < 1e-12
        assert abs(cloud[f"s{i}"][1] - ey) < 1e-12
        assert abs(cloud[f"s{i}"][2] - zs[i]) < 1e-12
    assert abs(r._staged_scale - f / zbar) < 1e-12
    # identity verification is EXACT under the consistent feed
    corr_id = {f"s{i}": anchors[i] for i in range(n)}
    res = verify_cloud(cloud, corr_id, scale=r._staged_scale,
                       accept_median_px=2.0)
    assert res.accepted and res.median_residual_px < 1e-6
    # 6.3deg rotation: weak-perspective model error only (~0.8px),
    # accepted at the 2.0px gate (perspective feed: ~4.6px, rejected)
    P = np.array([[(anchors[i][0] - cx0) / f * zs[i],
                   (anchors[i][1] - cy0) / f * zs[i], zs[i]]
                  for i in range(n)])
    Pb = P @ _rot([0.3, 1.0, 0.1], np.deg2rad(6.3)).T
    corr_rot = {f"s{i}": (float(f * Pb[i, 0] / Pb[i, 2] + cx0),
                          float(f * Pb[i, 1] / Pb[i, 2] + cy0))
                for i in range(n)}
    res2 = verify_cloud(cloud, corr_rot, scale=r._staged_scale,
                        accept_median_px=2.0)
    assert res2.accepted and res2.median_residual_px < 2.0
