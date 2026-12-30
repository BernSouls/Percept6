"""Build O regression tests (verified-bug fixes A1-A4, B5-B7).

Covers:
  A1 continuity: SURFACE edges never abstain (v1 + v2); v2 surface
     step floors pinned (ROUGH 0.10 / ACT 0.15), v1 unchanged;
     windowed luminance near-coherence; chromatic (opponent-only)
     gradient signal present at isoluminant edges (any-channel
     Di Zenzo gate input).
  A2 placemap: v2 main build path routes through the masked
     precompute surface maps (spy on _readouts_v2_for kwargs);
     masked surface maps are exactly 0 at invalid (clipped) pixels.
  A3 correspondence: mutual-feature displacement cap rejects a
     readout-identical pair displaced far beyond 0.4 * extent;
     region mask keeps every returned pair inside the disk on
     BOTH sides (index masks, places never sliced).
  A4 pipeline/query_weighting: asymmetric-tanh enrollment weights
     bounded in [0.25, 2.5], exact mean-1 projection, ordering by
     evidence gap, no exact-1.0 defaults for evidenced channels;
     cohort matrix preserves None as NaN per channel (no row drop,
     no fabricated 0.0); cohort colmax ignores NaN.
  B5 verify3d: affine tilt candidates (0.9I -> 0deg,
     diag(0.9, 0.45) -> ~62deg); gross depth-order inversion
     rejected only when total >= 8 AND agree < agree_flip; correct
     edges and empty edges never reject on depth order.
  B6 camera_adapter: COLMAP two-line parser state machine --
     comments, blanks, non-monotonic ids; malformed records raise.
  B7 adapter/fusion: fuse_chained_points information-form weighting
     with scalar/unweighted fallbacks; adapter _load_places wires
     channel geometries via load_or_build_view; _fit_view_pose
     recovers a rotated target view's pose (per-view depth edges,
     never pose_root alone).
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent

import mechanisms.contracts.contracts as C
import mechanisms.channels_placemap.continuity as CT
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.fixed_features.frontend as frontend
import mechanisms.channels_placemap.placemap as PM
import mechanisms.similarity_scoring.query_weighting as QW
import mechanisms.geometry_3d.verify3d as V3
import mechanisms.geometry_3d.bundle3d as B3D
import mechanisms.geometry_3d.camera_adapter as CA
from mechanisms.similarity_scoring.pipeline import fit_channel_weights_from_scores
from mechanisms.channels_placemap.placemap_readouts import _polarity_and_coherence
from mechanisms.channels_placemap.placemap_v2_precompute import _view_precompute


# ---------------------------------------------------------------- helpers
def _fake_view(img):
    """ViewInput with grid anchors/nodes over ``img`` (F-test pattern)."""
    h, w = img.shape[:2]
    anchors, sigs, nodes = {}, {}, []
    u = 0
    for y in range(8, h - 4, 10):
        for x in range(8, w - 4, 10):
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            nodes.append(types.SimpleNamespace(
                x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7,
                scale_index=0, chroma=(0.0, 0.0)))
            u += 1
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def _vf(img):
    return frontend.ViewFields(
        img, types.SimpleNamespace(nodes=(), maps={}))


def _edge_image(dark=30, bright=220):
    img = np.full((96, 128, 3), bright, dtype=np.uint8)
    img[:, :64] = dark
    return img


def _reads(pid, seed, version="v1"):
    dims = C.readout_dims_for(version)
    #: [Part 3] structured per-seed levels (was iid normals): at v1
    #: temps/scales iid noise leaves non-mate agreement diffuse
    #: (~0.3), flooding vote cells with garbage families.  Distinct
    #: levels per seed (step >> temperature in z units) keep mates
    #: identical and non-mates ~0, as the v2-width fixture enjoyed.
    _step = {"BOUNDARY": 1.5, "COLOUR": 30.0, "SURFACE": 0.35,
             "STRUCTURE": 0.2}
    vals = {ch: tuple(float(seed * _step[ch]) for _ in range(dims[ch]))
            for ch in C.CHANNELS}
    return C.PlaceReadouts(pid, *(vals[ch] for ch in C.CHANNELS))


def _mkmap(view, coords, seeds, extent=20.0, version="v1"):
    places, rds = [], []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, "o/1", "sample",
                              (float(x), float(y)), (50.0, 50.0), extent,
                              0.0, 0.0, 0.0, 0.0, 3, 8))
        rds.append(_reads(pid, seeds[k], version))
    return C.PlaceMap(view, "o/1", (50.0, 50.0), extent, 20.0,
                      tuple(places), tuple(rds))


def _adapter_module():
    spec = importlib.util.spec_from_file_location(
        "co3d_eval_adapter_o", REPO / "scripts" / "co3d_eval_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ A1
def test_surface_step_floors_pinned_v1_only():
    #: [Part 3] v2 floors deleted with v2; v1 floors bit-identical to
    #: pre-Build-O values.
    assert not hasattr(CT, "SURFACE_ROUGH_STEP_MIN_V2")
    assert not hasattr(CT, "SURFACE_ACT_STEP_MIN_V2")
    assert CT.SURFACE_ROUGH_STEP_MIN == 0.10
    assert CT.SURFACE_ACT_STEP_MIN == 0.05


@pytest.mark.parametrize("version", ["v1"])  # [Part 3] v2 deleted
def test_surface_edges_never_abstain(version):
    """[A1] SURFACE emit no longer propagates the shared abstain flag:
    a strong luminance step yields SURFACE edges, none abstaining."""
    img = np.full((96, 128, 3), 255, dtype=np.uint8)  # clipped half
    img[:, :64] = 30
    pm = PM.build_place_map("unused", view_id="s:0", object_id="o/1",
                            view_input=_fake_view(img),
                            descriptor_version=version)
    geoms = CT.build_channel_geometries(pm, "unused", view_fields=_vf(img))
    srf = geoms["SURFACE"].edges
    assert len(srf) >= 1
    # [A1] pre-fix, SURFACE agreement edges touching an abstained
    # (clipped-half) place collapsed to weight exactly 0.0 via
    # _agr(abstain=...); genuine graded weights must appear instead.
    assert all(e.weight > 0.0 for e in srf)
    assert max(e.weight for e in srf) > 0.2


def test_near_coherence_windowed_luminance():
    """[A1] near_coh comes from the windowed luminance structure
    tensor (_polarity_and_coherence), not a rank-1 single-pixel
    tensor: constant direction -> coherence ~1; rotating direction
    over the window -> low coherence."""
    h = w = 41
    gx = np.ones((h, w))
    gy = np.zeros((h, w))
    _pol, coh = _polarity_and_coherence(gx, gy, 20.0, 20.0, 6.0)
    assert coh > 0.9
    yy, xx = np.mgrid[0:h, 0:w]
    th = xx * 0.35  # direction rotates across the window
    _pol2, coh2 = _polarity_and_coherence(
        np.cos(th), np.sin(th), 20.0, 20.0, 6.0)
    assert coh2 < 0.5
    assert coh2 < coh


def test_chromatic_edge_opponent_signal_present():
    """[A1] any-channel Di Zenzo gate input: at an isoluminant edge
    (luminance gradient ~0) the opponent gradients are large, so
    the edge is real evidence rather than skipped."""
    h, w = 64, 128
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:, :64] = (200, 50, 50)    # sRGB L ~ 105
    img[:, 64:] = (50, 144, 50)    # sRGB L ~ 105 (isoluminant)
    from mechanisms.fixed_features.filters import linear_grey
    grey = linear_grey(img)        # build-path convention: linearized
    pc = _view_precompute(grey, img, 10.0)
    band = slice(58, 70)
    lum = float(np.hypot(pc["gx_lg"], pc["gy_lg"])[:, band].max())
    chr_ = float((np.hypot(pc["gx_o1"], pc["gy_o1"])
                  + np.hypot(pc["gx_o2"], pc["gy_o2"]))[:, band].max())
    assert chr_ > 10.0 * max(lum, 1e-12), (chr_, lum)
    assert np.isfinite(pc["ang0"][:, band]).all()


# ------------------------------------------------------------------ A2
def test_view_precompute_surface_maps_masked_at_clipped_pixels():
    """[A2] masked surface maps are exactly 0 where pixels are
    invalid (clipped white), instead of bleeding raw log-steps."""
    h, w = 48, 96
    grey = np.full((h, w), 180.0)
    grey[:, 64:] = 255.0  # clipped region -> invalid
    rgb = np.repeat(grey[:, :, None], 3, axis=2)
    pc = _view_precompute(grey, rgb, 8.0)
    sm = pc["surface_maps"][0]
    assert np.abs(sm[:, 72:90]).max() == 0.0
    # valid side is finite
    assert np.isfinite(sm[:, 8:40]).all()


# ------------------------------------------------------------------ A3
def _probe_pair():
    img = np.full((160, 160, 3), 128, dtype=np.uint8)
    vf = _vf(img)
    #: [Part 3] 8 places (was 4): the mutual-feat displacement cap
    #: only bites when the affine is OVERdetermined (>= 4 mate
    #: pairs); with 3 mates an affine fits the far identical pair
    #: exactly (residual 0) and the cap never fires.  B mirrors A's
    #: anchors identically except seed 7's mate is displaced to
    #: (45, 45) -- 21px from A:p002 (cap = 0.4 * extent = 8px) --
    #: and one extra seed-3 place sits at (25, 25).
    _anchors_a = [(10, 10), (20, 12), (30, 30), (12, 28),
                  (40, 10), (10, 40), (40, 40), (25, 15)]
    _anchors_b = [(45, 45), (20, 12), (25, 25), (12, 28),
                  (40, 10), (10, 40), (40, 40), (25, 15)]
    pm_a = _mkmap("A", _anchors_a, [1, 2, 7, 4, 5, 6, 8, 9])
    pm_b = _mkmap("B", _anchors_b, [7, 2, 3, 4, 5, 6, 8, 9])
    ga = CT.build_channel_geometries(pm_a, "unused",
                                     edge_graph_mode="all_pairs",
                                     view_fields=vf)
    gb = CT.build_channel_geometries(pm_b, "unused",
                                     edge_graph_mode="all_pairs",
                                     view_fields=vf)
    return pm_a, pm_b, ga, gb


def test_mutual_feat_displacement_cap_rejects_far_identical():
    """[A3] readout-identical places displaced ~141px (cap is
    0.4 * extent = 8px here) must not match; near identical pairs do."""
    pm_a, pm_b, ga, gb = _probe_pair()
    res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb)
    pairs = dict(res["alignment"].pairs)
    assert ("A:p002", "B:p000") not in set(pairs.items())
    assert pairs.get("A:p001") == "B:p001"
    assert pairs.get("A:p003") == "B:p003"


def test_region_mask_keeps_all_pairs_inside_disk():
    """[A3] region=(cx, cy, extent) disk: every returned pair has
    BOTH anchors inside the disk (radius extent/2); an identical-
    readout pair with BOTH anchors outside must not appear."""
    img = np.full((160, 160, 3), 128, dtype=np.uint8)
    vf = _vf(img)
    pm_a = _mkmap("A", [(10, 10), (20, 12), (12, 28), (22, 14),
                        (30, 30), (60, 60)], [1, 2, 4, 3, 9, 10])
    pm_b = _mkmap("B", [(11, 11), (21, 13), (13, 29), (23, 15),
                        (90, 90), (30, 30)], [1, 2, 4, 3, 11, 9])
    ga = CT.build_channel_geometries(pm_a, "unused",
                                     edge_graph_mode="all_pairs",
                                     view_fields=vf)
    gb = CT.build_channel_geometries(pm_b, "unused",
                                     edge_graph_mode="all_pairs",
                                     view_fields=vf)
    res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb,
                         region=(17.0, 17.0, 30.0))
    pairs = dict(res["alignment"].pairs)
    pa = {p.place_id: p.anchor for p in pm_a.places}
    pb = {p.place_id: p.anchor for p in pm_b.places}

    def inside(xy):
        return (xy[0] - 17.0) ** 2 + (xy[1] - 17.0) ** 2 <= 15.0 ** 2

    assert pairs, "region matching returned no pairs at all"
    for ka, kb in pairs.items():
        assert inside(pa[ka]), (ka, pa[ka])
        assert inside(pb[kb]), (kb, pb[kb])
    # readout-identical outside/outside pair (seed 9) gated out
    assert ("A:p004", "B:p005") not in set(pairs.items())


def test_region_degenerate_fallback_keeps_matching_alive():
    """[A3] a region keeping < 4 places on a side (degenerate for
    that side; the pipeline passes one query-frame region for
    both maps) falls back to non-restrictive on that side instead
    of raising NoCorrespondence."""
    pm_a, pm_b, ga, gb = _probe_pair()
    base = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb)
    far = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb,
                         region=(1000.0, 1000.0, 10.0))
    assert dict(far["alignment"].pairs) == dict(base["alignment"].pairs)


# ------------------------------------------------------------------ A4
def test_tanh_enrollment_bounds_ordering_mean_one():
    """[A4] asymmetric tanh enrollment: weights bounded to
    [0.25, 2.5], exact mean-1 projection, monotone in the evidence
    gap d, evidenced channels not pinned at exactly 1.0."""
    rng = np.random.default_rng(0)
    pos = np.tile([0.9, 0.5, 0.1, 0.3], (40, 1)) \
        + rng.normal(0, 0.01, (40, 4))
    neg = np.tile([0.4, 0.5, 0.55, 0.45], (40, 1)) \
        + rng.normal(0, 0.01, (40, 4))
    w = fit_channel_weights_from_scores(pos, neg, enroll_mode="tanh")
    vals = list(w.values())
    assert all(0.25 <= v <= 2.5 for v in vals)
    assert abs(float(np.mean(vals)) - 1.0) < 1e-9
    # d order: BOUNDARY (+0.5) > COLOUR (0) > STRUCTURE (-0.15) > SURFACE (-0.45)
    assert w["BOUNDARY"] > w["COLOUR"] > w["SURFACE"]
    assert w["COLOUR"] > w["STRUCTURE"] > w["SURFACE"] or \
        w["STRUCTURE"] >= w["SURFACE"]
    assert w["SURFACE"] < 1.0 and w["BOUNDARY"] > 1.0
    assert all(v != 1.0 for v in vals)
    # legacy clip mode still available and bounded
    w_clip = fit_channel_weights_from_scores(pos, neg,
                                             enroll_mode="clip")
    assert all(0.25 <= v <= 2.5 for v in w_clip.values())


def test_tanh_enrollment_extreme_negative_gap_floored():
    """[A4] d = -3-scale gap: weight approaches but never crosses
    the 0.25 floor; no negative weights anywhere."""
    rng = np.random.default_rng(3)
    pos = np.tile([0.95, 0.7, 0.5, 0.05], (60, 1)) \
        + rng.normal(0, 0.005, (60, 4))
    neg = np.tile([0.3, 0.5, 0.5, 0.9], (60, 1)) \
        + rng.normal(0, 0.005, (60, 4))
    w = fit_channel_weights_from_scores(pos, neg, enroll_mode="tanh")
    assert all(v >= 0.25 for v in w.values())
    assert w["STRUCTURE"] == min(w.values())
    # both positive-gap channels saturate high and equalise under the
    # exact mean-1 projection; the negative-gap channel stays strict low
    assert w["STRUCTURE"] < w["COLOUR"] <= w["BOUNDARY"]


def test_cohort_matrix_none_becomes_nan_rows_kept():
    """[A4] cohort rows with a None (abstained/absent) channel keep
    the row; the entry is NaN, never a fabricated 0.0."""
    rows = [
        {"BOUNDARY": 1.0, "COLOUR": 2.0, "SURFACE": 3.0,
         "STRUCTURE": 4.0},
        {"BOUNDARY": 5.0, "COLOUR": None, "SURFACE": 7.0,
         "STRUCTURE": 8.0},
        {"BOUNDARY": None, "COLOUR": 10.0, "SURFACE": None,
         "STRUCTURE": 13.0},
    ]
    m = QW._cohort_matrix(rows)
    assert m.shape == (3, 4)
    idx = {ch: i for i, ch in enumerate(QW.CHANNELS)}
    assert np.isnan(m[1, idx["COLOUR"]])
    assert np.isnan(m[2, idx["BOUNDARY"]])
    assert np.isnan(m[2, idx["SURFACE"]])
    assert m[1, idx["SURFACE"]] == 7.0
    assert m[2, idx["STRUCTURE"]] == 13.0
    # per-channel max ignores NaN; all-NaN column -> fill
    cmax = QW._cohort_colmax(m)
    assert cmax[idx["COLOUR"]] == 10.0
    assert cmax[idx["BOUNDARY"]] == 5.0
    all_nan = np.full((2, 4), np.nan)
    assert (QW._cohort_colmax(all_nan, fill=0.0) == 0.0).all()
    assert np.isinf(QW._cohort_colmax(all_nan, fill=-np.inf)).all()


# ------------------------------------------------------------------ B5
def _tilt_deg(R):
    return float(np.degrees(np.arccos(
        np.clip(abs(float(R[2][2])), -1.0, 1.0))))


def test_verify3d_affine_tilt_candidates():
    """[B5] tilt from the affine candidates: isotropic shrink is a
    fronto-parallel plane (0deg); anisotropic diag(0.9, 0.45) is a
    strongly tilted plane (~62deg)."""
    X = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                  [2, 1, 0], [1, 2, 0]])
    cands = V3._affine_pose_candidates(X, 0.9 * X[:, :2], scale=1.0)
    assert cands
    for R, _t, _s, _sign in cands:
        assert _tilt_deg(R) < 1.0
    cands2 = V3._affine_pose_candidates(
        X, X[:, :2] @ np.diag([0.9, 0.45]), scale=1.0)
    assert cands2
    for R, _t, _s, _sign in cands2:
        assert _tilt_deg(R) > 55.0


def _slope_cloud():
    cloud, corr = {}, {}
    for j, y in enumerate((0.0, 10.0, 20.0)):
        for i, x in enumerate((0.0, 10.0, 20.0, 30.0)):
            pid = "p%d_%d" % (i, j)
            cloud[pid] = (x, y, x)  # z grows with x
            corr[pid] = (x, y)      # identity orthographic view
    return cloud, corr


def test_verify3d_gross_depth_inversion_rejected():
    """[B5] non-planar cloud (pose pinned by residuals -- no planar
    twin tie for the fitter to exploit): edges inverted vs the true
    pose give agree << agree_flip with total >= 8 -> rejected as
    depth_order_inverted; the true edges verify clean."""
    th = np.radians(25.0)
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0.0, 1.0, 0.0],
                   [-np.sin(th), 0, np.cos(th)]])
    ph = np.radians(10.0)
    Rx = np.array([[1.0, 0, 0], [0, np.cos(ph), -np.sin(ph)],
                   [0, np.sin(ph), np.cos(ph)]])
    R = Ry @ Rx
    pose_true = V3.OrthographicPose(
        R=tuple(tuple(float(v) for v in row) for row in R),
        t=(5.0, 7.0), scale=1.0)
    cloud = {}
    for j, y in enumerate((0.0, 10.0, 20.0, 30.0)):
        for i, x in enumerate((0.0, 10.0, 20.0, 30.0, 40.0)):
            z = 0.02 * (x - 20.0) ** 2 + 0.03 * (y - 15.0) ** 2
            cloud["p%d_%d" % (i, j)] = (x, y, float(z))
    ids = sorted(cloud)
    xy, _z = V3.predict_points(pose_true, [cloud[q] for q in ids])
    corr = {pid: tuple(map(float, xy[k])) for k, pid in enumerate(ids)}
    pairs = [("p%d_%d" % (i, j), "p%d_%d" % (i + 1, j))
             for j in range(4) for i in range(4)]
    good = V3.cloud_depth_order_edges(cloud, pairs, pose=pose_true,
                                      min_dz=0.5)
    assert len(good) >= 8, len(good)
    inverted = [(b, a) for a, b in good]
    vr = V3.verify_cloud(cloud, corr, depth_order_edges=inverted,
                         accept_median_px=2.0)
    assert not vr.accepted
    assert vr.reason == "depth_order_inverted"
    assert vr.depth_order[1] >= 8
    assert vr.depth_order[0] < vr.flipped_depth_order[0]
    vr_ok = V3.verify_cloud(cloud, corr, depth_order_edges=good,
                            accept_median_px=2.0)
    assert vr_ok.accepted and vr_ok.reason == "ok"


def test_verify3d_correct_and_empty_edges_never_reject():
    """[B5] correct depth order and the empty-edges path both pass
    the depth-order gate (empty edges unchanged behaviour)."""
    cloud, corr = _slope_cloud()
    ok_edges = []
    for j in range(3):
        for i in range(3):
            ok_edges.append(("p%d_%d" % (i, j), "p%d_%d" % (i + 1, j)))
    vr = V3.verify_cloud(cloud, corr, depth_order_edges=ok_edges,
                         accept_median_px=2.0)
    assert vr.accepted and vr.reason == "ok"
    vr2 = V3.verify_cloud(cloud, corr, depth_order_edges=(),
                          accept_median_px=2.0)
    assert vr2.accepted and vr2.reason == "ok"
    assert vr2.depth_order == (0, 0)


# ------------------------------------------------------------------ B6
def _write_colmap(tmp_path, text):
    p = tmp_path / "images.txt"
    p.write_text(text, "utf-8")
    return p


def test_colmap_txt_comments_blanks_nonmonotonic(tmp_path):
    """[B6] two-line state machine: comments/blanks skipped,
    exactly one points line per header, ids need not be monotonic."""
    p = _write_colmap(tmp_path, """# COLMAP images
# exported

7 1 0 0 0 0 0 0 1 img7.png
100.0 100.0 5.0 255 0 0 1.0 1 0 0

3 0.7071068 0 0 0.7071068 1 2 3 2 img3.png
50.0 60.0 3.0 128 128 128 1.0 0

""")
    table = CA.CameraTable.from_colmap_txt(str(p))
    assert "img7.png" in table and "img3.png" in table
    R7 = np.asarray(table["img7.png"].R, dtype=float)
    np.testing.assert_allclose(R7, np.eye(3), atol=1e-6)
    R3 = np.asarray(table["img3.png"].R, dtype=float)
    assert abs(R3[0][0]) < 0.01 and abs(abs(R3[0][1]) - 1.0) < 0.01


def test_colmap_txt_malformed_raises(tmp_path):
    """[B6] header at EOF without its points line, short headers,
    and non-numeric headers are hard errors (no silent misparse)."""
    p1 = _write_colmap(tmp_path,
                       "7 1 0 0 0 0 0 0 1 img7.png\n")
    with pytest.raises(ValueError):
        CA.CameraTable.from_colmap_txt(str(p1))
    p2 = _write_colmap(tmp_path, "7 1 0 0 0 img7.png\n1 2 3\n")
    with pytest.raises(ValueError):
        CA.CameraTable.from_colmap_txt(str(p2))
    p3 = _write_colmap(tmp_path,
                       "x 1 0 0 0 0 0 0 1 img7.png\n1 2 3\n")
    with pytest.raises(ValueError):
        CA.CameraTable.from_colmap_txt(str(p3))


# ------------------------------------------------------------------ B7
def _obs(point, cov_scale, sigma_z):
    return types.SimpleNamespace(
        point_ref=tuple(point),
        cov_ref=tuple(tuple(float(cov_scale) if i == j else 0.0
                            for j in range(3)) for i in range(3)),
        sigma_z=float(sigma_z))


def test_fuse_chained_points_information_form():
    """[B7] full-covariance information fusion: the precise
    observation (cov 0.01I) dominates 100:1 over cov I."""
    o1 = _obs((0.0, 0.0, 0.0), 1.0, 1.0)
    o2 = _obs((10.0, 4.0, -6.0), 0.01, 0.1)
    point, cov = B3D.fuse_chained_points([o1, o2])
    assert abs(point[0] - 1000.0 / 101.0) < 1e-9
    assert abs(point[1] - 400.0 / 101.0) < 1e-9
    assert cov is not None
    assert abs(cov[0][0] - 1.0 / 101.0) < 1e-12


def test_fuse_chained_points_fallbacks():
    """[B7] singular covariance -> inverse-variance on sigma_z;
    no usable sigma -> plain mean; empty input raises."""
    bad = _obs((0.0, 0.0, 0.0), 0.0, 1.0)     # zero cov: singular
    good = _obs((10.0, 0.0, 0.0), 0.0, 0.1)   # zero cov: singular
    point, cov = B3D.fuse_chained_points([bad, good])
    assert cov is None
    assert abs(point[0] - 1000.0 / 101.0) < 1e-9
    z1 = _obs((0.0, 0.0, 0.0), 0.0, 0.0)
    z2 = _obs((10.0, 2.0, 4.0), 0.0, 0.0)
    point2, cov2 = B3D.fuse_chained_points([z1, z2])
    assert cov2 is None
    assert point2 == (5.0, 1.0, 2.0)
    with pytest.raises(ValueError):
        B3D.fuse_chained_points([])


def test_adapter_load_places_wires_geoms(tmp_path, monkeypatch):
    """[B7] _load_places routes through load_or_build_view so the
    returned object carries channel geometries (geoms never None
    on the real match path)."""
    mod = _adapter_module()
    (tmp_path / "view1").write_bytes(b"")
    sentinel = types.SimpleNamespace(
        places=types.SimpleNamespace(places=()),
        channels={"SURFACE": object(), "BOUNDARY": object()})
    seen = {}

    def fake_load(cache_dir, pth, label, mode, size=None,
                  descriptor_version=None, load_size=None):
        seen.update(cache_dir=cache_dir, pth=pth, label=label,
                    mode=mode, size=size,
                    descriptor_version=descriptor_version)
        return sentinel

    monkeypatch.setattr(mod.H, "load_or_build_view", fake_load)
    out = mod._load_places(tmp_path, tmp_path, "view1", 128)
    assert out is sentinel
    assert out.channels, "geoms must be wired"
    assert seen["size"] == 128
    assert seen["descriptor_version"] == "v1"  # [Part 3] was "v2"


def test_adapter_fit_view_pose_rotated_target():
    """[B7] per-view pose fit: a target rotated 42deg from the
    canonical frame yields a fitted pose with |R[2][2]| ~ cos(42),
    not the root pose; underdetermined anchors fall back."""
    mod = _adapter_module()
    th = np.radians(42.0)
    Ry = np.array([[np.cos(th), 0, np.sin(th)],
                   [0.0, 1.0, 0.0],
                   [-np.sin(th), 0, np.cos(th)]])
    cloud, anch = {}, {}
    k = 0
    for y in (0.0, 15.0, 30.0):
        for x in (0.0, 15.0, 30.0, 45.0):
            p3 = Ry @ np.array([x, y, 0.05 * x])
            pid = "q%02d" % k
            cloud[pid] = tuple(p3)
            anch[pid] = (x, y)
            k += 1
    fallback = object()
    pose = mod._fit_view_pose(cloud, anch, fallback, 1.0)
    assert pose is not fallback
    R = np.asarray(pose.R, dtype=float)
    assert abs(abs(R[2][2]) - np.cos(th)) < 0.08
    few = {pid: anch[pid] for pid in list(anch)[:3]}
    assert mod._fit_view_pose(cloud, few, fallback, 1.0) is fallback


def test_shading_continuity_abstains_on_zero_coherence():
    # [S2.2-2] chromatic-only / flat endpoints (near_coh == 0,
    # near_th == 0 defaults) must NOT emit shading_continuity or
    # texture_consistent: cos(0)**2 == 1.0 fabricated agreement.
    # _near_ok (min coherence >= 0.1) gates the fallthrough emission.
    import mechanisms.channels_placemap.continuity as CT
    z = np.full((2, 33), 0.1)  # identical nonzero rows -> agr == 1.0
    base = dict(i=0, j=1, gap_n=1.0, bearing=0.0, dist=10.0, z_srf=z,
                rough=np.array([0.05, 0.05]), act=np.array([0.2, 0.2]),
                thr_rgh=0.10, thr_acd=0.15)
    # zero coherence, aligned defaults: pre-fix emits shading_continuity
    out = []
    CT._emit_surface(out, near_th=np.array([0.0, 0.0]),
                     near_coh=np.array([0.0, 0.0]), **base)
    assert out == [], out
    # zero coherence, orthogonal defaults: pre-fix emits
    # texture_consistent (agree == 0 < 0.5)
    out = []
    CT._emit_surface(out, near_th=np.array([0.0, np.pi / 2]),
                     near_coh=np.array([0.0, 0.0]), **base)
    assert out == [], out
    # positive control: coherent aligned pair still emits
    out = []
    CT._emit_surface(out, near_th=np.array([0.0, 0.0]),
                     near_coh=np.array([0.9, 0.9]), **base)
    assert [e[3] for e in out] == ["shading_continuity"], out
    # coherent orthogonal pair still emits texture_consistent
    out = []
    CT._emit_surface(out, near_th=np.array([0.0, np.pi / 2]),
                     near_coh=np.array([0.9, 0.9]), **base)
    assert [e[3] for e in out] == ["texture_consistent"], out


def test_pooled_tensor_not_gated_by_flat_anchor_pixel():
    # [S2.2-9] pooling is unconditional: places whose ANCHOR pixel
    # is flat but whose support disk contains a horizontal edge
    # must take their tangent from the pooled tensor (collinear
    # along the edge), not the fabricated atan2(0,0)+pi/2 default
    # (which emitted parallel_edge).  The single-pixel any-channel
    # energy gate previously skipped pooling for such places.
    import types as _types
    import mechanisms.channels_placemap.continuity as CT
    import mechanisms.fixed_features.frontend as _FE
    img = np.full((81, 121, 3), 60, dtype=np.uint8)
    img[40:, :, :] = 200  # horizontal edge at row 40
    vf = _FE.ViewFields(img, _types.SimpleNamespace(nodes=(), maps={}))
    coords = [(30.0, 28.0), (50.0, 28.0)]  # flat anchors, disk r=15 hits edge
    places, reads = [], []
    for k, (x, y) in enumerate(coords):
        pid = "v:p%03d" % k
        places.append(C.Place(pid, "v", "o/1", "sample", (x, y),
                              (40.0, 40.0), 80.0, 0.0, 0.0, 0.0, 0.0, 3, 8))
        reads.append(C.PlaceReadouts(pid, (0.1,) * 58, (0.1,) * 61,
                                     (0.1,) * 33, (0.1,) * 29))
    pm = C.PlaceMap("v", "o/1", (40.0, 40.0), 80.0, 15.0,
                    tuple(places), tuple(reads))
    g = CT.build_channel_geometries(pm, "unused", view_fields=vf,
                                    edge_graph_mode="hybrid")
    kinds = [e.kind for e in g["BOUNDARY"].edges]
    assert "contour_collinear" in kinds, kinds
    assert "parallel_edge" not in kinds, kinds
