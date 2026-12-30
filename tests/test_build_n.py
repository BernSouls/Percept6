"""Build N regression tests.

Covers the four adapter fixes of Build N:

1. ``build_frame_graph`` angle cap (theta <= 90deg) + optical-axis
   hemisphere clause (dot > 0): 150-degree flips and opposite-
   hemisphere axis pairs must be rejected even though their
   sin(theta) lies inside the parallax band; roll-only pairs are
   rejected by the axis clause; genuine 20--35deg neighbours kept.
2. CO3D annotations: ``focal_length`` / ``principal_point`` parsed as
   scalar-or-[fx, fy] pairs with finite-positive validation; R/T
   resolved with explicit ``is None`` checks (ndarray-safe);
   ``convention="pytorch3d"`` converts row-vector PyTorch3D
   viewpoints to OpenCV world-to-camera exactly.
3. ``co3d_eval_adapter._build_member_anchor`` keyed by
   ``(view_id, place_id)`` tuples (3-view overlapping-place_id
   regression: no correspondence silently dropped).
4. CLI defaults (scale-mode unit, pytorch3d convention for CO3D
   source), pose-known/fallback counters in the summary, clean JSON.

Plus standing hygiene: binder deleted, STRUCTURE temperature pinned,
verify3d tag-free.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent

import mechanisms.contracts.contracts as C
from mechanisms.geometry_3d.camera_adapter import CameraPose, CameraTable, build_frame_graph


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _rx(deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rz(deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _pose(vid, R):
    return CameraPose(view_id=vid, R=np.asarray(R, dtype=float).tolist())


def _table(*poses):
    return CameraTable(list(poses))


# ----------------------------------------------------------------------
# 1. frame graph: angle cap + hemisphere clause
# ----------------------------------------------------------------------

def test_frame_graph_keeps_20_and_35deg_neighbors():
    g = build_frame_graph(_table(
        _pose("a", np.eye(3)), _pose("b", _ry(20)), _pose("c", _ry(35))))
    assert "b" in g["a"] and "c" in g["a"]
    assert "a" in g["b"] and "c" in g["b"]  # 15deg pair also in band


def test_frame_graph_rejects_150deg_flip():
    #: sin(150deg) = 0.5 is inside the default [0.2, 0.6] band and the
    #: optical axes are 150deg apart (axis_sin = 0.5 >= sin_min too):
    #: ONLY the theta <= pi/2 cap rejects this pair.
    g = build_frame_graph(_table(_pose("a", np.eye(3)), _pose("x", _ry(150))))
    assert g["a"] == [] and g["x"] == []


def test_frame_graph_rejects_opposite_hemisphere_axes():
    #: 150deg about X flips the optical axis into the opposite
    #: hemisphere (dot(Ra[2], Rb[2]) = cos(150deg) < 0).
    g = build_frame_graph(_table(_pose("a", np.eye(3)), _pose("x", _rx(150))))
    assert g["a"] == [] and g["x"] == []


def test_frame_graph_dot_clause_isolated_at_90deg():
    #: theta = 90deg passes the cap, sin = 1.0 is in-band under
    #: sin_max=1.0 and axis_sin = 1.0 passes; dot(a_z, b_z) = 0 is
    #: NOT > 0, so the hemisphere clause alone rejects.  Control:
    #: 80deg (dot = cos80 > 0) is kept under the same band.  (Exact
    #: Rx(90) matrix: cos(90deg) evaluated in floats is +6e-17 > 0,
    #: which would -- correctly -- pass the strict clause.)
    rx90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    g = build_frame_graph(
        _table(_pose("a", np.eye(3)), _pose("x", rx90)),
        sin_min=0.2, sin_max=1.0)
    assert g["a"] == []
    g2 = build_frame_graph(
        _table(_pose("a", np.eye(3)), _pose("x", _ry(80))),
        sin_min=0.2, sin_max=1.0)
    assert g2["a"] == ["x"]


def test_frame_graph_rejects_roll_only_pair():
    #: 30deg about the optical axis: theta in-band, dot = 1 > 0, but
    #: zero parallax (axis_sin = 0) -- the axis clause rejects it.
    g = build_frame_graph(_table(_pose("a", np.eye(3)), _pose("r", _rz(30))))
    assert g["a"] == [] and g["r"] == []


def test_frame_graph_rejects_duplicate_and_keys_every_view():
    g = build_frame_graph(_table(_pose("a", np.eye(3)), _pose("a2", np.eye(3))))
    assert set(g.keys()) == {"a", "a2"}
    assert g["a"] == [] and g["a2"] == []


# ----------------------------------------------------------------------
# 2. CO3D annotation parsing
# ----------------------------------------------------------------------

def _rec(view_id="v0", R=None, T=(1.0, 2.0, 3.0), **vp_extra):
    vp = {"R": np.eye(3).tolist() if R is None else R,
          "T": list(T)}
    vp.update(vp_extra)
    return {"view_id": view_id, "viewpoint": vp}


def test_co3d_focal_pair_and_principal_point():
    t = CameraTable.from_co3d_annotations([_rec(
        focal_length=[500.0, 501.0], principal_point=[320.0, 240.0])])
    intr = t["v0"].intrinsics
    assert intr["focal_length"] == [500.0, 501.0]
    assert intr["principal_point"] == [320.0, 240.0]
    # colmap convention centre: C = -R^T T = -(1, 2, 3)
    assert t["v0"].centre == (-1.0, -2.0, -3.0)


def test_co3d_scalar_focal_expands_to_pair():
    t = CameraTable.from_co3d_annotations([_rec(focal_length=500.0)])
    assert t["v0"].intrinsics["focal_length"] == [500.0, 500.0]


@pytest.mark.parametrize("bad", [
    -500.0, 0.0, float("inf"), float("nan"),
    [-500.0, 500.0], [500.0, 0.0], [500.0, float("inf")], [500.0],
    [500.0, 501.0, 502.0],
])
def test_co3d_rejects_bad_focal_length(bad):
    with pytest.raises(ValueError):
        CameraTable.from_co3d_annotations([_rec(focal_length=bad)])


@pytest.mark.parametrize("bad_pp", [
    [320.0, -1.0], [0.0, 240.0], [float("nan"), 240.0], [320.0, float("inf")],
])
def test_co3d_rejects_bad_principal_point(bad_pp):
    with pytest.raises(ValueError):
        CameraTable.from_co3d_annotations([_rec(principal_point=bad_pp)])


def test_co3d_ndarray_R_T_records():
    #: regression: `or`-chain resolution raised "truth value of an
    #: array is ambiguous" on ndarray R/T; explicit None checks load.
    rec = {"view_id": "v0", "R": np.eye(3), "T": np.array([4.0, 0.0, 0.0])}
    t = CameraTable.from_co3d_annotations([rec])
    assert t["v0"].centre == (-4.0, 0.0, 0.0)
    np.testing.assert_allclose(t["v0"].R_array, np.eye(3))


def test_co3d_pytorch3d_convention_exact():
    #: PyTorch3D row-vector viewpoint X_cam = X @ R_p3d + T with axes
    #: +x left / +y up / +z fwd must convert to OpenCV exactly:
    #: R_cv = D R_p3d^T, t_cv = D T, C = -R_p3d T, D = diag(-1,-1,1).
    R_p3d = _ry(28.64788975654116)  # 0.5 rad
    T = np.array([1.0, 2.0, 3.0])
    X = np.array([2.0, -1.0, 5.0])
    D = np.diag([-1.0, -1.0, 1.0])
    t = CameraTable.from_co3d_annotations(
        [_rec(R=R_p3d.tolist(), T=T)], convention="pytorch3d")
    pose = t["v0"]
    R_cv = pose.R_array
    assert abs(float(np.linalg.det(R_cv)) - 1.0) < 1e-9
    np.testing.assert_allclose(R_cv, D @ R_p3d.T, atol=1e-12)
    np.testing.assert_allclose(np.asarray(pose.centre), -R_p3d @ T, atol=1e-12)
    np.testing.assert_allclose(np.asarray(pose.translation()), D @ T, atol=1e-12)
    #: world point -> camera coords identical under both conventions
    cam_cv = R_cv @ X + np.asarray(pose.translation())
    cam_p3d_as_cv = D @ (X @ R_p3d + T)
    np.testing.assert_allclose(cam_cv, cam_p3d_as_cv, atol=1e-12)


def test_co3d_unknown_convention_rejected():
    with pytest.raises(ValueError):
        CameraTable.from_co3d_annotations([_rec()], convention="opengl")


# ----------------------------------------------------------------------
# 3. member_anchor tuple keying (adapter)
# ----------------------------------------------------------------------

def _load_adapter_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "co3d_eval_adapter", REPO / "scripts" / "co3d_eval_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_member_anchor_three_view_overlapping_place_ids():
    #: place_id 0 exists in all three views and chains A-B-C into one
    #: pin; place_id 1 chains A-B into another.  Keying the inner
    #: dict by bare place_id (the Build M bug) collapses key 0 and
    #: silently drops correspondences; tuple keys must keep all five.
    mod = _load_adapter_module()
    A, B, Cv = "va", "vb", "vc"
    matches = {(A, B): {0: 0, 1: 1}, (B, Cv): {0: 0}}
    uf = mod._UnionFind()
    for (p, v), pairs in matches.items():
        for a, b in pairs.items():
            uf.union((p, a), (v, b))
    ma = mod._build_member_anchor(matches, uf)
    assert len(ma) == 2
    all_keys = set()
    for pin, members in ma.items():
        for k, val in members.items():
            assert isinstance(k, tuple) and len(k) == 2
            assert k == val
            all_keys.add(k)
    assert all_keys == {(A, 0), (B, 0), (Cv, 0), (A, 1), (B, 1)}
    chained = [m for m in ma.values() if (Cv, 0) in m]
    assert len(chained) == 1
    assert set(chained[0].keys()) == {(A, 0), (B, 0), (Cv, 0)}


# ----------------------------------------------------------------------
# 4. CLI defaults / counters / clean JSON
# ----------------------------------------------------------------------

def _run_cli(*argv):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "co3d_eval_adapter.py"),
         *argv], cwd=str(REPO), capture_output=True, text=True, timeout=300)


def test_cli_help_shows_build_n_defaults():
    r = _run_cli("--help")
    assert r.returncode == 0
    out = r.stdout
    assert "pytorch3d" in out          # --co3d-convention default
    assert "unit = 1.0" in out         # --scale-mode default


def test_cli_nochain_summary_defaults_and_counters(tmp_path):
    frames = []
    for i, deg in enumerate((0.0, 20.0, 35.0)):
        frames.append({
            "image": {"path": "seq/f%d.png" % i},
            "viewpoint": {
                "R": _ry(deg).tolist(),
                "T": [5.0 * i, 0.0, 0.0],
                "focal_length": [500.0, 501.0],
                "principal_point": [320.0, 240.0],
            },
        })
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps({"frames": frames}), "utf-8")
    out = tmp_path / "out.json"
    r = _run_cli("--source", "co3d", "--annotations", str(ann),
                 "--no-chain", "--out", str(out))
    assert r.returncode == 0, r.stderr[-2000:]
    text = out.read_text("utf-8")
    assert "NaN" not in text and "Infinity" not in text  # clean JSON
    s = json.loads(text)
    assert s["chained"] is False
    assert s["convention"] == "pytorch3d"   # CO3D source default
    assert s["scale_mode"] == "unit"        # Build N default (scale 1.0)
    assert s["n_pose_known"] == 0           # no chaining -> no matches yet
    assert s["n_fallback_unconstrained"] == 0
    assert s["n_frame_edges"] == 3          # 20deg, 35deg, 15deg pairs
    assert math.isfinite(s["scale"]) and s["scale"] > 0
    assert len(s["view_ids"]) == 3


# ----------------------------------------------------------------------
# 3b. Build N-fix: parent-frame lift in the chaining loop + pixel
#     threshold scaling with working width
# ----------------------------------------------------------------------

def test_lift_edge_obs_parent_frame_exact_pins():
    #: Regression for the Herz-Jesu frame-mismatch bug: orbit_depth
    #: returns depths in the PARENT (map_a) frame keyed by the parent's
    #: place_id with frame_view_id == map_a.view_id.  _lift_edge_obs
    #: must reframe with the parent's anchor/centroid/pose -- the child
    #: view (here a wildly different Ry(35) pose with absurd anchors)
    #: must not enter the computation at all.
    from types import SimpleNamespace
    import mechanisms.motion_ego_rigidity.dorsal as DOR
    mod = _load_adapter_module()
    ga = SimpleNamespace(places=SimpleNamespace(
        view_id="va:frame", centroid=(100.0, 100.0),
        places=[SimpleNamespace(place_id=0, anchor=(110.0, 90.0)),
                SimpleNamespace(place_id=1, anchor=(80.0, 120.0))]))
    depths = [
        DOR.Depth(place_id=0, z=5.0, sigma_z=1.0, rigidity_err=0.1,
                  observable=True, reason="ok", frame_view_id="va:frame"),
        DOR.Depth(place_id=1, z=-3.0, sigma_z=2.0, rigidity_err=0.0,
                  observable=True, reason="ok", frame_view_id="va:frame"),
        DOR.Depth(place_id=1, observable=False, reason="low_sin_angle",
                  frame_view_id="va:frame"),  # skipped: unobservable
    ]
    pose_p = _pose("vp", _ry(20))
    root_pose = _pose("vroot", np.eye(3))
    uf = mod._UnionFind()
    uf.union(("vp", 0), ("vc", 7))
    uf.union(("vp", 1), ("vc", 3))
    obs = mod._lift_edge_obs(ga, "vp", depths, pose_p, root_pose,
                             (50.0, 60.0), uf.find)
    assert set(obs.keys()) == {uf.find(("vp", 0)), uf.find(("vp", 1))}
    # independent expectation: M = R_root @ R_p^T transports the
    # centroid-relative parent point (anchor - centroid, z) to root.
    # [Build O] the helper now returns full ChainedObservations
    # (point_ref + cov_ref) for information-form fusion downstream.
    for place_id, src in ((0, (10.0, -10.0, 5.0)),
                          (1, (-20.0, 20.0, -3.0))):
        expect = _ry(20).T @ np.array(src)
        got = obs[uf.find(("vp", place_id))]
        assert len(got) == 1
        np.testing.assert_allclose(
            got[0].point_ref,
            (expect[0] + 50.0, expect[1] + 60.0, expect[2]), atol=1e-9)
        cov = np.asarray(got[0].cov_ref, dtype=float)
        assert cov.shape == (3, 3) and np.isfinite(cov).all()
        assert float(np.linalg.det(cov)) > 0.0


def test_lift_edge_obs_asserts_parent_frame():
    #: A depth stamped with any other frame (e.g. the child view's, the
    #: Build N corruption) must be refused loudly, not reframed.
    from types import SimpleNamespace
    import mechanisms.motion_ego_rigidity.dorsal as DOR
    mod = _load_adapter_module()
    ga = SimpleNamespace(places=SimpleNamespace(
        view_id="va:frame", centroid=(0.0, 0.0),
        places=[SimpleNamespace(place_id=0, anchor=(1.0, 2.0))]))
    bad = DOR.Depth(place_id=0, z=1.0, sigma_z=1.0, observable=True,
                    reason="ok", frame_view_id="vb:frame")
    uf = mod._UnionFind()
    with pytest.raises(AssertionError):
        mod._lift_edge_obs(ga, "vp", [bad], _pose("vp", np.eye(3)),
                           _pose("vroot", np.eye(3)), (0.0, 0.0), uf.find)


def test_cli_nochain_px_thresholds_scale_with_size(tmp_path):
    #: Pixel thresholds are tuned at 128px; --size 384 must report the
    #: 3x-scaled values (3.0px at 128 == 9.0px at 384).
    frames = [{
        "image": {"path": "seq/f%d.png" % i},
        "viewpoint": {"R": _ry(10.0 * i).tolist(), "T": [5.0 * i, 0.0, 0.0],
                      "focal_length": 500.0},
    } for i in range(2)]
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps({"frames": frames}), "utf-8")

    def run_extra(*extra):
        out = tmp_path / "out.json"
        r = _run_cli("--source", "co3d", "--annotations", str(ann),
                     "--no-chain", "--out", str(out), *extra)
        assert r.returncode == 0, r.stderr[-2000:]
        return json.loads(out.read_text("utf-8"))

    s128 = run_extra()
    assert s128["px_scale"] == 1.0
    assert s128["accept_median_px"] == 3.0
    assert s128["max_rigidity_px"] == 3.0
    s384 = run_extra("--size", "384")
    assert s384["px_scale"] == 3.0
    assert s384["accept_median_px"] == 9.0
    assert s384["max_rigidity_px"] == 9.0


# ----------------------------------------------------------------------
# 6. standing hygiene
# ----------------------------------------------------------------------

def test_binder_module_deleted():
    assert not (REPO / "orchestration" / "binder.py").exists()


def test_structure_temperature_pinned():
    #: [Part 3] v1 STRUCTURE temperature (v2 table deleted with v2).
    assert C.READOUT_TEMPERATURE["STRUCTURE"] == 0.3593578805181601
    assert not hasattr(C, "READOUT_TEMPERATURE_V2")


def test_verify3d_is_tag_free():
    text = (REPO / "mechanisms" / "geometry_3d" / "verify3d.py").read_text("utf-8")
    assert "camera_adapter" not in text
    assert "_degrees" not in text
