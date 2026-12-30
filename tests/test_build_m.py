"""Build M tests.

Part 3 adapter: tag <-> CameraPose bit-identical equivalence across
bundle3d/dorsal/correspondence (incl. the pose_known hard gate and
JSON-safe diagnostics), COLMAP/CO3D loaders, scale normalization,
parallax frame graph, synthetic end-to-end chaining + verify3d with
opaque IDs.  Part 2 fusion helper contract.  Hygiene invariants.
"""
import gzip
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import mechanisms.geometry_3d.bundle3d as B3D
import mechanisms.contracts.contracts as C
from mechanisms.geometry_3d.camera_adapter import CameraPose, CameraTable, build_frame_graph, normalize_scale, quaternion_to_R, validate_rotation

ROOT = Path(__file__).resolve().parents[1]


def _pose_from_tag(view_id, tag):
    return CameraPose(view_id=view_id,
                      R=tuple(map(tuple, B3D._camera_from_tag(tag))))


def _rot_axis(axis, deg):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * (K @ K)


def _pose_from_centre(view_id, centre):
    C = np.asarray(centre, dtype=float)
    zc = -C / np.linalg.norm(C)
    up = np.array([0.0, 1.0, 0.0])
    xc = np.cross(up, zc)
    if np.linalg.norm(xc) < 1e-9:
        xc = np.cross(np.array([1.0, 0.0, 0.0]), zc)
    xc = xc / np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])
    return CameraPose(view_id=view_id, R=tuple(map(tuple, R)),
                      centre=tuple(float(x) for x in C))


# ---------------------------------------------------------------- builders
#: [Part 3] v1 widths (58/60/33/29).
def _v1_readout(pid, vals):
    return C.PlaceReadouts(
        place_id=pid, boundary=tuple(vals[0]), colour=tuple(vals[1]),
        surface=tuple(vals[2]), structure=tuple(vals[3]))


def _placemap(view, anchors, vals_list, *, centroid=(64.0, 64.0),
              extent=100.0):
    places, reads = [], []
    for k, ((x, y), vals) in enumerate(zip(anchors, vals_list)):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(
            place_id=pid, view_id=view, object_id="o/x",
            landmark="sample", anchor=(float(x), float(y)),
            centroid=centroid, extent=extent, frame_angle=0.0,
            r_norm=0.1, theta=0.0, curvature_norm=0.0,
            n_rings=3, n_sectors=8))
        reads.append(_v1_readout(pid, vals))
    return C.PlaceMap(view_id=view, object_id="o/x", centroid=centroid,
                      extent=extent, support_radius=26.0,
                      places=tuple(places), readouts=tuple(reads))


def _vals_for(k):
    return (tuple(0.05 + 0.005 * ((k + d) % 7) for d in range(58)),
            tuple(6.0 + 0.4 * ((k + 2 * d) % 5) for d in range(61)),
            tuple(0.05 + 0.02 * ((k + d) % 4) for d in range(33)),
            tuple(0.02 + 0.008 * ((k + 3 * d) % 6) for d in range(29)))


def _orbit_pair(k_star=10, offset_px=6.0):
    """5x5 grid, B under a 90-deg azimuth turn; B's mate of a:p010
    removed, replaced by an identical-readout distractor offset
    perpendicular to the epipolar band (build_i Step-0 fixture)."""
    R = B3D._camera_from_tag("000-090") @ B3D._camera_from_tag("000-000").T
    anchors_a, anchors_b, vals = [], [], []
    k = 0
    for gy in range(5):
        for gx in range(5):
            x, y = 34.0 + 15.0 * gx, 34.0 + 15.0 * gy
            z = 0.35 * (x - 64.0) + 0.1 * (y - 64.0)
            pb = R[:2] @ np.array([x - 64.0, y - 64.0, z]) \
                + np.array([64.0, 64.0])
            anchors_a.append((x, y))
            anchors_b.append((float(pb[0]), float(pb[1])))
            vals.append(_vals_for(k))
            k += 1
    d = R[:2, 2]
    perp = np.array([-d[1], d[0]])
    perp = perp / np.linalg.norm(perp)
    distr = np.asarray(anchors_b[k_star]) + perp * offset_px
    anchors_b2 = [anchors_b[i] for i in range(25) if i != k_star]
    vals_b2 = [vals[i] for i in range(25) if i != k_star]
    anchors_b2.append((float(distr[0]), float(distr[1])))
    vals_b2.append(vals[k_star])
    pm_a = _placemap("a:000-000", anchors_a, vals)
    pm_b = _placemap("b:000-090", anchors_b2, vals_b2)
    return pm_a, pm_b, "b:000-090:p024", R


def _synthetic_llr_profile():
    from mechanisms.similarity_scoring.calibration import COVERAGE_CHANNEL, COVERAGE_RELATION, DUSTBIN_CHANNEL, DUSTBIN_RELATION, LLRCurve
    edges = (0.0, 0.15, 0.30, 0.45, 0.60, 1.0)
    support = (50,) * 5
    return {
        "coverage": LLRCurve(channel=COVERAGE_CHANNEL,
                             relation=COVERAGE_RELATION, edges=edges,
                             llr=(-0.5, -0.1, 0.2, 0.8, 1.5),
                             support=support, chance=0.0),
        "dustbin": LLRCurve(channel=DUSTBIN_CHANNEL,
                            relation=DUSTBIN_RELATION, edges=edges,
                            llr=(-1.5, -0.6, 0.3, 1.2, 2.0),
                            support=support, chance=0.0)}


# ------------------------------------------------------------- equivalence
@pytest.mark.parametrize("ta,tb", [("000-000", "000-090"),
                                   ("030-045", "060-120"),
                                   ("090-000", "000-000"),
                                   ("045-180", "045-225")])
def test_tag_pose_equivalence_bundle3d(ta, tb):
    pa = _pose_from_tag("camA", ta)
    pb = _pose_from_tag("camB", tb)
    assert np.allclose(B3D._camera(ta), B3D._camera(pa))
    assert np.allclose(B3D._camera_from_tag(ta), pa.R_array)
    assert np.allclose(B3D._resolve_camera(pb), pb.R_array)
    assert np.allclose(B3D._rotation_between(ta, tb),
                       B3D._rotation_between(pa, pb))
    b1 = B3D.epipolar_search_band((10., 20.), (50., 50.), (55., 50.),
                                  ta, tb, extent=100.)
    b2 = B3D.epipolar_search_band((10., 20.), (50., 50.), (55., 50.),
                                  pa, pb, extent=100.)
    assert b1 == b2
    cov = ((1., 0, 0), (0, 2., 0), (0, 0, 3.))
    assert B3D.rotate_covariance(cov, ta, tb) == \
        B3D.rotate_covariance(cov, pa, pb)
    o1 = B3D.reframe_observation("p", (10., 20.), (50., 50.), 5., 1.,
                                 ta, tb)
    o2 = B3D.reframe_observation("p", (10., 20.), (50., 50.), 5., 1.,
                                 pa, pb)
    assert o1.point_ref == o2.point_ref and o1.cov_ref == o2.cov_ref
    assert o2.frame_view_id == "camB" and o2.src_view_id == "camA"
    assert o1.frame_view_id == tb  # legacy label behaviour unchanged
    d = NS(place_id="p", z=5.0, sigma_z=1.0, observable=True,
           reason="ok", rigidity_err=0.1)
    r1 = B3D.reframe_depth(d, (10., 20.), (50., 50.), ta, tb)
    r2 = B3D.reframe_depth(d, (10., 20.), (50., 50.), pa, pb)
    assert r1.point_ref == r2.point_ref and r1.z == r2.z


def test_filter_candidates_equivalence():
    rng = np.random.default_rng(0)
    pa = [NS(anchor=(float(x), float(y)), place_id="a%d" % i)
          for i, (x, y) in enumerate(rng.uniform(0, 100, (8, 2)))]
    pb = [NS(anchor=(float(x), float(y)), place_id="b%d" % i)
          for i, (x, y) in enumerate(rng.uniform(0, 100, (8, 2)))]
    ma = NS(places=pa, centroid=(50., 50.), extent=100.)
    mb = NS(places=pb, centroid=(52., 48.), extent=100.)
    t1 = B3D.filter_candidates(ma, mb, "030-045", "060-120",
                               width_extent_frac=0.05)
    t2 = B3D.filter_candidates(ma, mb, _pose_from_tag("x", "030-045"),
                               _pose_from_tag("y", "060-120"),
                               width_extent_frac=0.05)
    assert t1 == t2


def test_orbit_depth_equivalence_and_arbitrary_pose():
    import mechanisms.motion_ego_rigidity.dorsal as DOR
    rng = np.random.default_rng(4)
    X = np.column_stack([rng.uniform(-30, 30, 14),
                         rng.uniform(-25, 25, 14),
                         rng.uniform(-12, 12, 14)])
    Ca = np.array([0., 0., -120.])
    Cb = np.array([55., -20., -100.])
    pa = _pose_from_centre("viewA", Ca)
    pb = _pose_from_centre("viewB", Cb)
    # tag-equivalent poses: build tags with same R via _camera_from_tag
    # is impossible for arbitrary centres; instead compare tag path vs
    # pose path on a pure turntable rotation.
    Ra = B3D._camera_from_tag("000-000")
    Rb = B3D._camera_from_tag("000-030")
    cen = (64., 64.)
    anch_a = [(float((Ra @ x)[0] + 64), float((Ra @ x)[1] + 64))
              for x in X]
    anch_b = [(float((Rb @ x)[0] + 64), float((Rb @ x)[1] + 64))
              for x in X]
    va = [_vals_for(i) for i in range(14)]
    ma = _placemap("ma", anch_a, va, centroid=cen)
    mb = _placemap("mb", anch_b, va, centroid=cen)
    al = NS(pairs=[(ma.places[i].place_id, mb.places[i].place_id)
                   for i in range(14)])
    _, d_tag, _ = DOR.orbit_depth(ma, mb, al, "000-000", "000-030")
    _, d_pose, _ = DOR.orbit_depth(ma, mb, al,
                                   _pose_from_tag("A", "000-000"),
                                   _pose_from_tag("B", "000-030"))
    _, d_mat, _ = DOR.orbit_depth(ma, mb, al, Ra, Rb)
    for x, y, z in zip(d_tag, d_pose, d_mat):
        assert (x.z, x.sigma_z, x.observable) == (y.z, y.sigma_z,
                                                  y.observable)
        assert (x.z, x.sigma_z) == (z.z, z.sigma_z)
    # arbitrary off-turntable poses work and recover exact A-frame z
    # orbit_depth z is relative to the object-centre plane in A
    za = ((pa.R_array @ (X - Ca).T).T[:, 2]
          - float((pa.R_array @ (0.0 - Ca))[2]))
    anch_a2 = [tuple((pa.R_array @ (x - Ca))[:2] + 64) for x in X]
    anch_b2 = [tuple((pb.R_array @ (x - Cb))[:2] + 64) for x in X]
    ma2 = _placemap("m2a", anch_a2, va, centroid=cen)
    mb2 = _placemap("m2b", anch_b2, va, centroid=cen)
    al2 = NS(pairs=[(ma2.places[i].place_id, mb2.places[i].place_id)
                    for i in range(14)])
    _, d2, _ = DOR.orbit_depth(ma2, mb2, al2, pa, pb)
    assert all(d.observable for d in d2)
    assert np.allclose([d.z for d in d2], za, atol=1e-9)


def test_match_pair_pose_known_camera_pose_gate():
    import mechanisms.similarity_scoring.correspondence as COR
    pm_a, pm_b, distractor_pid, _R = _orbit_pair()
    prof = _synthetic_llr_profile()
    r_tag = COR.match_pair(pm_a, pm_b, llr_profile=prof,
                           pose_known_views=("000-000", "000-090"),
                           pose_band_width_extent_frac=0.05)
    pa = _pose_from_tag("camA", "000-000")
    pb = _pose_from_tag("camB", "000-090")
    r_pose = COR.match_pair(pm_a, pm_b, llr_profile=prof,
                            pose_known_views=(pa, pb),
                            pose_band_width_extent_frac=0.05)
    assert dict(r_tag["alignment"].pairs) == \
        dict(r_pose["alignment"].pairs)
    # hard gate: the out-of-band distractor is never matched, either way
    assert distractor_pid not in dict(r_pose["alignment"].pairs).values()
    # JSON-safe diagnostics with opaque view_id strings
    diag = r_pose["pose_known"]
    assert diag["view_a"] == "camA" and diag["view_b"] == "camB"
    json.dumps(diag)
    assert r_tag["pose_known"]["view_a"] == "000-000"
    # opaque ids: identical pairs (geometry comes from R, not strings)
    pa2 = CameraPose(view_id="opaque/one", R=pa.R)
    pb2 = CameraPose(view_id="opaque/two", R=pb.R)
    r_op = COR.match_pair(pm_a, pm_b, llr_profile=prof,
                          pose_known_views=(pa2, pb2),
                          pose_band_width_extent_frac=0.05)
    assert dict(r_op["alignment"].pairs) == \
        dict(r_tag["alignment"].pairs)
    assert r_op["pose_known"]["view_a"] == "opaque/one"


def test_resolve_camera_rejects_bad_inputs():
    with pytest.raises(ValueError):
        B3D._resolve_camera(np.diag([1., 1., -1.]))
    with pytest.raises(ValueError):
        B3D._resolve_camera("not-a-tag")
    with pytest.raises(ValueError):
        B3D._resolve_camera(((float("nan"), 0, 0), (0, 1, 0), (0, 0, 1)))
    # tuple tag path unchanged
    assert np.allclose(B3D._resolve_camera((30, 45)),
                       B3D._camera_from_tag((30, 45)))


# ------------------------------------------------------------------- loaders
def test_colmap_loader(tmp_path):
    q = quaternion_to_R(0.9238795325112867, 0.0, 0.3826834323650898, 0.0)
    t = np.array([1.5, -2.0, 0.25])
    cams = tmp_path / "cameras.txt"
    cams.write_text("# Camera list\n1 SIMPLE_PINHOLE 640 480 500.0 320 240\n")
    imgs = tmp_path / "images.txt"
    imgs.write_text(
        "# Image list\n"
        "1 0.9238795325112867 0.0 0.3826834323650898 0.0 "
        "1.5 -2.0 0.25 1 frame0001.jpg\n"
        "10.0 20.0 1\n"
        "2 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 frame0002.jpg\n"
        "\n")
    tab = CameraTable.from_colmap_txt(imgs, cams)
    assert set(tab.view_ids) == {"frame0001.jpg", "frame0002.jpg"}
    p1 = tab["frame0001.jpg"]
    assert np.allclose(p1.R_array, q, atol=1e-12)
    assert p1.centre == pytest.approx(tuple(-(q.T @ t)), abs=1e-12)
    assert p1.translation() == pytest.approx(tuple(t), abs=1e-12)
    assert p1.intrinsics["model"] == "SIMPLE_PINHOLE"
    assert tab["frame0002.jpg"].centre == (0.0, 0.0, 0.0)
    # non-finite quaternion rejected loudly
    bad = tmp_path / "bad.txt"
    bad.write_text("1 nan 0.0 0.0 0.0 0 0 0 1 x.jpg\n0 0 1\n")
    with pytest.raises(ValueError):
        CameraTable.from_colmap_txt(bad)
    bad2 = tmp_path / "bad2.txt"
    bad2.write_text("1 1.0 0.0 0.0\n")  # truncated header
    with pytest.raises(ValueError):
        CameraTable.from_colmap_txt(bad2)


def _co3d_frame(vid, R, t):
    return {"view_id": vid, "image": {"path": vid + ".jpg"},
            "viewpoint": {"R": np.asarray(R).tolist(),
                          "T": np.asarray(t, dtype=float).tolist(),
                          "focal_length": 800.0}}


def test_co3d_loader_dicts_and_gz(tmp_path):
    R0 = _rot_axis([1, 2, 3], 37)
    t0 = np.array([3.0, -1.0, 2.0])
    frames = [_co3d_frame("v0", R0, t0),
              {"image": {"path": "dir/v1.jpg"},
               "camera_R": np.eye(3).ravel().tolist(),
               "camera_t": [0.0, 0.0, 0.0]}]
    tab = CameraTable.from_co3d_annotations({"frames": frames})
    assert set(tab.view_ids) == {"v0", "dir/v1.jpg"}
    p0 = tab["v0"]
    assert np.allclose(p0.R_array, R0, atol=1e-12)
    # world-to-camera convention: centre C = -R^T T and x_cam = R X + T
    assert p0.centre == pytest.approx(tuple(-(R0.T @ t0)), abs=1e-12)
    X = np.array([1.0, 2.0, 3.0])
    assert np.allclose(p0.R_array @ X + np.array(t0),
                       p0.R_array @ (X - np.asarray(p0.centre)))
    assert np.linalg.det(p0.R_array) == pytest.approx(1.0, abs=1e-12)
    # gzipped JSON round-trip (.jgz)
    gz = tmp_path / "ann.jgz"
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        json.dump({"frames": frames}, f)
    tab2 = CameraTable.from_co3d_annotations(gz)
    assert tab2.view_ids == tab.view_ids
    assert np.allclose(tab2["v0"].R_array, p0.R_array)
    # malformed records rejected
    with pytest.raises(ValueError):
        CameraTable.from_co3d_annotations(
            [{"view_id": "x", "viewpoint": {"R": [[1, 0, 0]]}}])
    with pytest.raises(ValueError):
        CameraTable.from_co3d_annotations(
            [{"view_id": "x", "camera_R": [[1, 0, 0], [0, 1, 0],
                                           [0, 0, -1]],
              "camera_t": [0, 0, 0]}])
    with pytest.raises(ValueError):
        CameraTable.from_co3d_annotations(
            [{"viewpoint": {"R": np.eye(3).tolist(), "T": [0, 0, 0]}}])


def test_camera_pose_validation():
    R = _rot_axis([0.3, -1.0, 2.0], 71)
    p = CameraPose(view_id="any/opaque-id", R=tuple(map(tuple, R)),
                   centre=(1, 2, 3))
    assert p.translation() is not None
    for bad_R in (((1, 0, 0), (0, 1, 0), (0, 0, -1)),          # reflection
                  ((float("nan"), 0, 0), (0, 1, 0), (0, 0, 1)),
                  ((2, 0, 0), (0, 2, 0), (0, 0, 2)),            # scaled
                  ((1, 0, 0), (0, 1, 0))):                       # wrong shape
        with pytest.raises(ValueError):
            CameraPose(view_id="x", R=bad_R)
    with pytest.raises(ValueError):
        CameraPose(view_id="", R=tuple(map(tuple, R)))
    validate_rotation(R)  # sanity: proper rotation passes


# ------------------------------------------------------- scale + frame graph
def _turntable_table():
    poses = []
    for az in (0, 10, 20, 35, 90):
        poses.append(_pose_from_tag("az%03d" % az, "000-%03d" % az))
    poses.append(CameraPose(view_id="roll30",
                            R=tuple(map(tuple,
                                        _rot_axis([0, 0, 1], 30)
                                        @ B3D._camera_from_tag("000-000")))))
    poses.append(CameraPose(view_id="dup0",
                            R=_pose_from_tag("az000", "000-000").R))
    return CameraTable(poses)


def test_normalize_scale_invariance():
    tab = _turntable_table()
    # give every pose a synthetic centre on a 100-unit orbit
    from dataclasses import replace
    centred = []
    for i, p in enumerate(tab.values()):
        ang = math.radians(40 * i)
        centred.append(replace(p, centre=(100 * math.cos(ang),
                                          30 * math.sin(ang), 50.0)))
    tab_c = CameraTable(centred)
    n1, s1 = normalize_scale(tab_c)
    scaled = CameraTable([replace(p, centre=tuple(7.3 * x
                                                  for x in p.centre))
                          for p in tab_c.values()])
    n2, s2 = normalize_scale(scaled)
    assert s2 == pytest.approx(7.3 * s1, rel=1e-12)
    for vid in tab_c.view_ids:
        assert n1[vid].centre == pytest.approx(n2[vid].centre, abs=1e-9)
    assert build_frame_graph(n1) == build_frame_graph(n2)
    # pin_depths path: median of positives, scale applied identically
    n3, s3 = normalize_scale(tab_c, pin_depths=[10.0, 20.0, 600.0])
    assert s3 == 20.0
    assert n3["az000"].centre[0] == pytest.approx(
        tab_c["az000"].centre[0] / 20.0)
    with pytest.raises(ValueError):
        normalize_scale(tab_c, pin_depths=[0.0, -1.0])
    with pytest.raises(ValueError):
        normalize_scale(tab)  # no centres anywhere


def test_frame_graph_band_and_determinism():
    tab = _turntable_table()
    g = build_frame_graph(tab)
    assert g["az000"] == ["az020", "az035"]     # sin20=.34, sin35=.57 in band
    assert "az090" not in g["az000"]            # sin90 = 1 > sin_max
    assert "roll30" not in g["az000"]           # roll-only: zero parallax
    assert "dup0" not in g["az000"]             # duplicate rotation
    assert "az010" not in g["az000"]            # sin10 = .17 < sin_min
    for a, nbrs in g.items():                   # symmetric, deterministic
        for b in nbrs:
            assert a in g[b]
    assert build_frame_graph(tab) == g
    g1 = build_frame_graph(tab, max_neighbors=1)
    assert g1["az000"] == ["az020"]
    with pytest.raises(ValueError):
        build_frame_graph(tab, sin_min=0.9, sin_max=0.2)


# ------------------------------------------------------------------- e2e
def test_end_to_end_synthetic_scene():
    import mechanisms.motion_ego_rigidity.dorsal as DOR
    import mechanisms.geometry_3d.verify3d as V3
    rng = np.random.default_rng(9)
    X = np.column_stack([rng.uniform(-28, 28, 16),
                         rng.uniform(-24, 24, 16),
                         rng.uniform(-14, 14, 16)])
    centres = {"viewA": (0., 10., -120.), "viewB": (65., -15., -95.),
               "viewC": (-30., 45., -105.)}
    poses = {vid: _pose_from_centre(vid, c) for vid, c in centres.items()}
    table = CameraTable(list(poses.values()))
    table, _scale = normalize_scale(table)
    graph = build_frame_graph(table)
    assert graph["viewA"] and graph["viewB"] and graph["viewC"]
    cen = (64., 64.)
    vals = [_vals_for(i) for i in range(16)]
    pms, anch = {}, {}
    for vid, p in poses.items():
        C = np.asarray(centres[vid]) / _scale
        a = [tuple((p.R_array @ (x - C))[:2] + 64) for x in X]
        anch[vid] = a
        pms[vid] = _placemap(vid, a, vals, centroid=cen)

    def align(va, vb):
        return NS(pairs=[(pms[va].places[i].place_id,
                          pms[vb].places[i].place_id)
                         for i in range(16)])

    # depths A<-B and B<-C (orbit_depth solves z in the FIRST frame)
    _, d_ab, _ = DOR.orbit_depth(pms["viewA"], pms["viewB"],
                                  align("viewA", "viewB"),
                                  table["viewA"], table["viewB"])
    _, d_bc, _ = DOR.orbit_depth(pms["viewB"], pms["viewC"],
                                  align("viewB", "viewC"),
                                  table["viewB"], table["viewC"])
    assert all(d.observable for d in d_ab + d_bc)
    cloud = {}
    for i in range(16):
        from dataclasses import replace as _dc_replace
        _pin = "pin%02d" % i
        obs = [
            _dc_replace(B3D.reframe_depth(d_ab[i], anch["viewA"][i], cen,
                                          table["viewA"], table["viewA"]),
                        place_id=_pin),
            _dc_replace(B3D.reframe_depth(d_bc[i], anch["viewB"][i], cen,
                                          table["viewB"], table["viewA"]),
                        place_id=_pin),
        ]
        fused = B3D.fuse_depths(obs)
        assert fused.observable, fused.reason
        mx = float(np.mean([o.point_ref[0] for o in obs])) + cen[0]
        my = float(np.mean([o.point_ref[1] for o in obs])) + cen[1]
        cloud["pin%02d" % i] = (mx, my, float(fused.z))
    _Ca = np.asarray(centres["viewA"]) / _scale
    _za_rel = ((poses["viewA"].R_array @ (X - _Ca).T).T[:, 2]
               - float((poses["viewA"].R_array @ (0.0 - _Ca))[2]))
    assert np.allclose([cloud["pin%02d" % i][2] for i in range(16)],
                       _za_rel, atol=1e-6)
    corr = {"pin%02d" % i: anch["viewC"][i] for i in range(16)}
    # depth edges are defined in the TEST camera (viewC) frame: near =
    # smaller camera z under the true A->C pose (t is irrelevant to
    # ordering).  Canonical cloud-z ordering would be geometrically
    # wrong here -- z-order legitimately flips between views.
    _R_true = table["viewC"].R_array @ table["viewA"].R_array.T
    _pose_true = V3.OrthographicPose(
        R=tuple(map(tuple, _R_true)), t=(0.0, 0.0), scale=1.0)
    edges = V3.cloud_depth_order_edges(
        cloud, [("pin%02d" % i, "pin%02d" % (i + 1)) for i in range(15)],
        pose=_pose_true, min_dz=0.5)
    vr = V3.verify_cloud(cloud, corr, scale=1.0,
                         depth_order_edges=edges)
    assert vr.accepted, vr.reason
    assert max(vr.residuals_px) < 1e-6
    assert vr.depth_order == (len(edges), len(edges))
    R_expect = table["viewC"].R_array @ table["viewA"].R_array.T
    assert np.allclose(np.asarray(vr.pose.R), R_expect, atol=1e-6)


# ---------------------------------------------------------------- fusion
def test_fusion_helper_contract():
    spec = importlib.util.spec_from_file_location(
        "pc_eval_build_m", str(ROOT / "scripts" / "pc_eval_build_m.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    import inspect
    params = [p for p in inspect.signature(
        M.fit_fusion_weights).parameters if p != "self"]
    assert params[:2] == ["feats", "labels"]  # no CONFIRM peeking possible
    rng = np.random.default_rng(1)
    feats, labs = [], []
    for i in range(240):
        yv = i % 2 == 0
        feats.append([rng.normal(1.4 if yv else -1.0, 0.7),
                      rng.normal(1.1 if yv else -0.7, 0.7)])
        labs.append(yv)
    feats[0] = [float("inf"), 0.0]      # dropped, not poison
    w = M.fit_fusion_weights(feats, labs)
    assert w["success"] and w["n_dropped_nonfinite"] == 1
    assert w["w_verify"] > 0 and w["w_bag"] > 0
    # responds to BOTH terms (regression vs the Build L scalar bug)
    assert M.fusion_score(w, 2.0, 0.8) > M.fusion_score(w, 0.0, 0.8)
    assert M.fusion_score(w, 0.0, 0.9) > M.fusion_score(w, 0.0, 0.5)
    with pytest.raises(ValueError):
        M.fit_fusion_weights(feats, [True] * len(feats))


def test_fusion_gated_ranking_direction():
    spec = importlib.util.spec_from_file_location(
        "pc_eval_build_m2", str(ROOT / "scripts" / "pc_eval_build_m.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    rows = {"q": {"q": {"s": 1.0, "acc": True},
                  "bad": {"s": 10.0, "acc": False}}}
    plain = M._arm_ranks(rows, ["q"], lambda r: r["s"], None)
    gated = M._arm_ranks(rows, ["q"], lambda r: r["s"],
                         lambda r: r["acc"])
    assert plain == [2]   # unaccepted high score wins plain
    assert gated == [1]   # accepted tier first when gated


# ------------------------------------------------------------------ hygiene
def test_hygiene_invariants():
    # binder stays deleted: no file, and (if the parent package is
    # importable at all) find_spec must not resolve it.
    assert not (ROOT / "orchestration" / "binder.py").exists()
    try:
        found = importlib.util.find_spec("orchestration.binder")
    except (ModuleNotFoundError, ValueError):
        found = None
    assert found is None
    #: [Part 3] v1 temps only (V2 table deleted); V2 name absent.
    assert C.READOUT_TEMPERATURE["STRUCTURE"] == 0.3593578805181601
    assert not hasattr(C, "READOUT_TEMPERATURE_V2")
    v3d = (ROOT / "mechanisms" / "geometry_3d" / "verify3d.py").read_text()
    assert "camera_adapter" not in v3d
    assert "_degrees" not in v3d
    assert "CameraTable" not in v3d
