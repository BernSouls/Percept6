import numpy as np
from scipy.spatial.transform import Rotation as Rot
from mechanisms.motion_ego_rigidity.keyframe import *
from mechanisms.motion_ego_rigidity.projectors import Pinhole, fit_pose
from mechanisms.motion_ego_rigidity.rigidity import reference_cov, rigidity_test, seam_test
from mechanisms.motion_ego_rigidity.deform import DeformGraph
from mechanisms.motion_ego_rigidity.ego import estimate_ego
from mechanisms.attention_memory.partgraph import build, match
from mechanisms.motion_ego_rigidity.stage0b import projection_test


def test_pose_fit_recovers_rotation():
    X = np.random.default_rng(0).uniform(-1, 1, (20, 3)) + [0, 0, 5]
    R = Rot.from_rotvec([0.2, -0.3, 0.25]).as_matrix()
    t = np.array([0.3, -0.2, 0.4])
    proj = Pinhole(500)
    Re, te, c, rank = fit_pose(X, np.zeros((20, 3, 3)), proj.project(X @ R.T + t),
                               proj, 1.0, np.eye(3), np.zeros(3))
    assert np.allclose(Re, R, atol=1e-5) and np.allclose(te, t, atol=1e-4) and rank == 6


def test_static_camera_moving_lid_reaches_l5():
    hits = []
    ports = Ports(lambda o, *_: AnchorResult(Status.ACCEPTED, tuple(o.info)),
                  lambda p, k, i: hits.append(k), lambda why: None)
    c = KeyframeController(ports, sigma_px=1.0, patch_radius=0.1)
    info = {str(i): 1.0 for i in range(6)}
    canon = {str(i): np.array([i, 0, 0.0]) for i in range(6)}
    for angle in [0] * 5 + [90] * 8:
        R = Rot.from_euler("x", angle, degrees=True).as_matrix()
        c.step([PartObs("lid", info, R_cam_part=R, c_cam=np.array([0, 0, 5.0]), canon=canon)])
    assert len(hits) == 2 and hits[0] != hits[1]


def test_lifecycle_and_liveness():
    life = Lifecycle()
    life.born("a"); life.anchor(["a"]); life.born("b", "a"); life.born("c", "b")
    assert life.state["b"] is Birth.PROVISIONAL and life.state["c"] is Birth.UNATTACHED
    live = Liveness()
    assert not any(live.update(3, 0, 3, 0) for _ in range(20))
    live.update(5, 0, 5, 0)
    assert [live.update(3, 0, 3, 0) for _ in range(3)][-1] == "anchors lost"


def _scene(hinge_deg):
    rng = np.random.default_rng(1)
    x = np.r_[np.linspace(-1, -0.1, 20), np.linspace(0.1, 1, 20)]
    X = np.c_[x, rng.uniform(-1, 1, 40), 4 + rng.uniform(-0.4, 0.4, 40)]
    cov = reference_cov(X, 500, 0.5, 0.5)
    Y = X + np.stack([rng.multivariate_normal(np.zeros(3), C) for C in cov])
    c = np.array([0, 0, 4.0])
    H = Rot.from_euler("y", hinge_deg, degrees=True).as_matrix()
    Y[x > 0] = (Y[x > 0] - c) @ H.T + c
    R = Rot.from_euler("y", 15, degrees=True).as_matrix()
    Y = (Y - c) @ R.T + c
    return X, cov, Pinhole(500).project(Y) + rng.normal(0, 0.5, (40, 2)), x


def test_rigid_vs_hinge():
    for deg, rigid, model in [(0, "rigid", "rigid"), (35, "non_rigid", "hinge")]:
        X, cov, uv, s = _scene(deg)
        args = (Pinhole(500), 0.5, np.eye(3), np.zeros(3))
        assert rigidity_test(X, cov, uv, np.ones(40, bool), *args, True, alpha=1e-3) == rigid
        assert seam_test(X, cov, uv, s, *args).model == model


def test_sparse_deformation_follows_translation():
    X = np.random.default_rng(0).uniform(-1, 1, (60, 3)) * [1, 1, 0.3] + [0, 0, 5]
    proj = Pinhole(500)
    g = DeformGraph(proj, spacing_frac=0.6)
    g.build({i: x for i, x in enumerate(X)})
    assert len(g.G) < len(X) / 2
    uv = proj.project(X + [0.05, 0, 0])
    pos, _ = g.step({i: (uv[i], 1.0) for i in range(60)})
    est = proj.project(np.array([pos[i] for i in range(60)]))
    assert np.median(np.linalg.norm(est - uv, axis=1)) < 1.5


def test_ego_static():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 128, (40, 2))
    state, _ = estimate_ego(p, p + rng.normal(0, 0.1, p.shape), np.ones(40, bool), (128, 128))
    assert state == "static"


def test_polarity_separates_legs_from_spokes():
    g = np.linspace(-1.5, 1.5, 8)
    top = np.array([[a, b, 0.001 * a * b] for a in g for b in g])
    def rod(x, y, z):
        t = np.linspace(-0.5, 0.5, 20)
        return np.c_[x + 0.01 * np.sin(20 * t), y + 0.01 * np.cos(20 * t), z + t]
    xy = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    legs = build([top] + [rod(x, y, -0.6) for x, y in xy], top=0)
    spokes = build([top] + [rod(x, y, s) for (x, y), s in zip(xy, [-.6, .6, -.6, .6])], top=0)
    assert len(match(legs, legs, 0.2)[1]) == 5
    assert match(legs, legs, 0.2)[0] > match(legs, spokes, 0.2)[0]


def test_stage0b_recovers_known_slope():
    rng = np.random.default_rng(0)
    n = 1800
    pair = np.repeat(np.arange(60), 30)
    XY, dz = rng.uniform(-0.6, 0.6, (n, 2)), rng.uniform(-0.3, 0.3, n)
    ortho, persp = 100 * XY, 100 * XY / (1 + dz / 3)[:, None]
    out = projection_test(pair, pair, np.zeros((n, 2)),
                          persp + rng.normal(0, 5, (n, 2)), ortho, persp)
    assert abs(out["slope"] - 1) < 0.25 and out["ci"][0] > 0