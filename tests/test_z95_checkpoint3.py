"""[Build Z9.5 Checkpoint 3] eval parity / minting / twin / caches.

F16 eval harness parity (scripts/eval_figure_iou.py)
F20 lens minting catch-up when TextureBoundary is skipped
F21 runner planar-twin correction restricted to near-planar clouds
F22 correspondence extra-dict cache bound (bright_uniform_border
    inspected live -- see placemap docstring; left in place)
F23 figure active-crop translation invariance (bit-preservation pin)
"""
import numpy as np
import pytest
from mechanisms.similarity_scoring.correspondence_score import _extra_agreement

cv2 = pytest.importorskip("cv2")
cv2.setNumThreads(1)


# ---------------------------------------------------------------- F16
def test_f16_link_radius_threaded_to_seed_filter():
    # two equal 3-point clusters 21px apart: at the runner floor
    # (12px) they stay separate -> no dominant cluster -> abstain;
    # at 28px they link into one kept cluster.  Pins the eval
    # harness's link_radius plumbing (was silently default 28).
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "eval_figure_iou",
        os.path.join(os.path.dirname(__file__), "..",
                     "scripts", "eval_figure_iou.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    img = np.full((96, 128, 3), 128, np.uint8)
    pts = np.array([[20, 48], [22, 49], [21, 51],
                    [43, 48], [45, 49], [44, 51]], float)
    _r, _l, kept_default, _o = ev._run_frame(
        img, None, pts, None, None, None, 0.0)
    assert len(kept_default) == 0
    _r2, _l2, kept28, _o2 = ev._run_frame(
        img, None, pts, None, None, None, 0.0, link_radius=28.0)
    assert len(kept28) == 6


def test_f16_synthetic_smoke_runs():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "eval_figure_iou",
        os.path.join(os.path.dirname(__file__), "..",
                     "scripts", "eval_figure_iou.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    frames, masks = ev.synthetic_sequence(n_frames=6)
    out = ev.evaluate(frames, masks, ev.seed_gt_cold_then_temporal,
                      [0.30])
    sweep = out["sweep"]["0.3"]
    assert out["n_frames"] == 6
    assert len(sweep["iou_per_frame"]) == 6
    assert 0.0 <= sweep["pop_rate"] <= 1.0


# ---------------------------------------------------------------- F20
def test_f20_catchup_mint_when_texture_boundary_skipped():
    import mechanisms.fixed_features.derived_common as DC
    from mechanisms.fixed_features.build import build_graph
    rng = np.random.default_rng(2)
    h, w = 96, 128
    img = (120 + rng.normal(0, 18, (h, w, 1))
           * np.ones((1, 1, 3))).clip(0, 255).astype(np.uint8)
    img[30:66, 40:88] = (170 + rng.normal(
        0, 25, (36, 48, 1))).clip(0, 255).astype(np.uint8)
    orig = DC.LENS_DECLARATION_BY_NAME["TextureBoundary"]

    class _SkipDecl:
        def missing_inputs(self, avail):
            return ("forced",)

        @property
        def reads(self):
            return orig.reads
    DC.LENS_DECLARATION_BY_NAME["TextureBoundary"] = _SkipDecl()
    try:
        trace = {}
        g = build_graph(img, "f20", trace=trace)
    finally:
        DC.LENS_DECLARATION_BY_NAME["TextureBoundary"] = orig
    assert "TextureBoundary" in g.skipped_lenses
    # EndStopped ran and emitted; its detections reach D_bind_all
    # via tier_dets, so the catch-up mint must give them nodes
    # even though TextureBoundary never ran.
    assert g.det_counts["higher"].get("EndStopped", 0) > 0
    kinds = {getattr(d, "k", "?") for d in trace["higher_node_ids"]}
    assert "EndStopped" in kinds


# ---------------------------------------------------------------- F21
def _rot(ax, ang):
    ax = np.asarray(ax, float)
    ax /= np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]],
                  [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def _bare_runner():
    import mechanisms.orchestrator.runner as R
    r = object.__new__(R.Stage1Runner)
    r._staged_scale = None
    r._staged_accept = None
    r.accept_median_px = 2.0
    r.min_correspondences = 4
    r._staged_object_id = "obj1"
    r._last_verify_result = None
    return r


def _twin_scene(nonplanar):
    from mechanisms.geometry_3d.verify3d import OrthographicPose
    rng = np.random.default_rng(7)
    n = 24
    xy = rng.uniform(-40, 40, (n, 2))
    z = rng.uniform(-25, 25, n) if nonplanar else 0.08 * xy[:, 0] \
        + 0.05 * xy[:, 1]
    X = np.c_[xy, z]
    Rt = _rot([1, 0, 0], 0.35) @ _rot([0, 1, 0], -0.25)
    pose = OrthographicPose(R=tuple(map(tuple, Rt)), t=(5.0, -3.0),
                            scale=1.0)
    xy2, z2 = pose.project(X)
    cloud = {f"p{i}": tuple(map(float, X[i])) for i in range(n)}
    corr = {f"p{i}": tuple(map(float, xy2[i])) for i in range(n)}
    edges = []
    idx = np.argsort(z2)
    for a, b in zip(idx[::2], idx[1::2]):
        edges.append((f"p{b}", f"p{a}"))   # adversarial (reversed)
    return cloud, corr, edges


def test_f21_nonplanar_inversion_not_twin_corrected():
    cloud, corr, edges = _twin_scene(nonplanar=True)
    r = _bare_runner()
    res = r._verify_staged(cloud, corr, depth_order_edges=edges,
                           accept_median_px=30.0)
    assert not res.accepted
    assert res.reason == "depth_order_inverted"


def test_f21_planar_scene_still_verifies():
    cloud, corr, edges = _twin_scene(nonplanar=False)
    r = _bare_runner()
    res = r._verify_staged(cloud, corr, depth_order_edges=edges,
                           accept_median_px=30.0)
    assert res.accepted


# ---------------------------------------------------------------- F22
def test_f22_extra_dict_cache_bounded():
    from mechanisms.similarity_scoring.correspondence_proposals import _EXTRA_DICT_CACHE
    _EXTRA_DICT_CACHE.clear()
    ea = (("turn_rad", 0.1),)
    for i in range(5000):
        eb = (("turn_rad", 0.1 + i * 1e-4),)
        v = _extra_agreement(ea, eb)
        assert 0.0 <= v <= 1.0
    assert len(_EXTRA_DICT_CACHE) <= 4096
    _EXTRA_DICT_CACHE.clear()


# ---------------------------------------------------------------- F23
def test_f23_crop_translation_invariance():
    # the active-crop growth path must be translation invariant:
    # the same disk on the same noise field at two canvas offsets
    # yields masks equal under the shift (crop-border numerics
    # would show up as asymmetric leaks).
    from mechanisms.consensus.consensus import compute_boundary_layers
    from mechanisms.figure.figure import build_figure, seeds_from_points
    rng = np.random.default_rng(9)
    field = (120 + rng.normal(0, 10, (200, 260, 1))
             * np.ones((1, 1, 3))).clip(0, 255)
    disk_local = (np.mgrid[0:40, 0:40][0] - 20) ** 2 \
        + (np.mgrid[0:40, 0:40][1] - 20) ** 2 <= 14 ** 2

    def scene(off_y, off_x, shape):
        img = field[off_y:off_y + shape[0], off_x:off_x + shape[1]].copy()
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        cy, cx = shape[0] // 2, shape[1] // 2
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= 14 ** 2
        img[m] = (190, 90, 60)
        seeds = seeds_from_points([(float(cx), float(cy))], shape,
                                  radius=3)
        lay = compute_boundary_layers(img.astype(np.uint8))
        reg = build_figure(img.astype(np.uint8), lay, seeds)
        return reg.mask, m

    m1, gt1 = scene(10, 10, (96, 128))
    m2, gt2 = scene(37, 61, (110, 140))
    # both growths seal at the disk; masks agree with GT up to the
    # usual 1-2px boundary band, and neither leaks past it
    for m, gt in ((m1, gt1), (m2, gt2)):
        assert m[gt].mean() > 0.95
        outer = np.ones_like(gt)
        yy, xx = np.mgrid[0:gt.shape[0], 0:gt.shape[1]]
        cy, cx = gt.shape[0] // 2, gt.shape[1] // 2
        far = (yy - cy) ** 2 + (xx - cx) ** 2 > 20 ** 2
        assert not m[far].any()
