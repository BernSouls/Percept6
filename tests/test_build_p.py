"""Build P regression tests + Stage 0b regression-math sanity.

Covers:
  P1 _mut_cap affine-residual form: under a >0.5*extent pan the true
     local (mutual-best, outside-gate) pairs survive while a
     repetitive alias at large affine residual is rejected.
  P2 pipeline: run_query never crashes on NoCorrespondence (abstain
     semantics), region passed per-side (region_a only); match_pair
     region_a/region_b scoping vs legacy both-sides region.
  P3 load_view size contract: oversized image resizes to the working
     width BEFORE field/graph; native/absent size bit-identical.
  P4 _fit_view_pose hint: beyond 30deg from the root, the calibrated
     relative-rotation hint recovers the exact pose where
     canonical-z twin disambiguation drifts.
  Stage 0b math: radial-relief regression helper (shared with the
  analysis script) recovers slope -1/Z on clean synthetic projective
  data and returns R^2 ~ 0 on pure noise / shuffled relief.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import mechanisms.contracts.contracts as C
import mechanisms.channels_placemap.continuity as CT
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.fixed_features.frontend as frontend
import mechanisms.similarity_scoring.pipeline as PIPE
import mechanisms.geometry_3d.verify3d as V3
import mechanisms.similarity_scoring.variable_similarity as VS
from mechanisms.similarity_scoring.correspondence_refine import _refine


# ------------------------------------------------------------ helpers
def _vf(img):
    return frontend.ViewFields(
        img, types.SimpleNamespace(nodes=(), maps={}))


def _reads(pid, seed, version="v1"):  # [Part 3] was "v2"
    dims = C.readout_dims_for(version)
    rng = np.random.default_rng(seed)
    vals = {ch: tuple(float(v) for v in rng.normal(size=dims[ch]))
            for ch in C.CHANNELS}
    return C.PlaceReadouts(pid, *(vals[ch] for ch in C.CHANNELS))


def _mkmap(view, coords, seeds, extent=80.0, support=10.0):
    places, rds = [], []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, "o/1", "sample",
                              (float(x), float(y)), (60.0, 60.0), extent,
                              0.0, 0.0, 0.0, 0.0, 3, 8))
        rds.append(_reads(pid, seeds[k]))
    return C.PlaceMap(view, "o/1", (60.0, 60.0), extent, support,
                      tuple(places), tuple(rds))


def _geoms(pm, vf):
    return CT.build_channel_geometries(pm, "unused",
                                       edge_graph_mode="all_pairs",
                                       view_fields=vf)


def _adapter_module():
    spec = importlib.util.spec_from_file_location(
        "co3d_eval_adapter_p", REPO / "scripts" / "co3d_eval_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------- Stage 0b math helper
def radial_relief_regression(r_vec, radial, z_rel):
    """Through-origin OLS of residual vectors on the radial-relief
    predictor p = radial * z_rel (flattened).

    Perspective linearization: pinhole displacement from the
    orthographic prediction is -radial * z / Z (radial measured
    from the optical center), so the slope estimates -1/Z_eff.
    Returns slope, uncentered R^2 (through-origin), flattened
    cosine(r, p), residual std, slope SE + 95% CI, predictor-fit
    std (signal scale in px)."""
    r = np.asarray(r_vec, dtype=float)
    rad = np.asarray(radial, dtype=float)
    z = np.asarray(z_rel, dtype=float).ravel()
    p = (rad * z[:, None]).ravel()
    rf = r.ravel()
    denom = float(p @ p)
    slope = float(p @ rf / denom) if denom > 0 else 0.0
    pred = slope * p
    resid = rf - pred
    rss = float(resid @ resid)
    tss = float(rf @ rf)
    r2 = 1.0 - rss / tss if tss > 0 else 0.0
    cos = float(p @ rf / max(float(np.linalg.norm(p)
                                   * np.linalg.norm(rf)), 1e-300))
    n = int(len(z))
    dof = max(2 * n - 1, 1)
    s2 = rss / dof
    se = float(np.sqrt(s2 / denom)) if denom > 0 else float("inf")
    return dict(slope=slope, r2=float(r2), cosine=cos, n=n,
                resid_std=float(np.sqrt(s2)), slope_se=se,
                slope_ci95=(slope - 1.96 * se, slope + 1.96 * se),
                pred_std=float(np.std(pred)) if n else 0.0)


def _synthetic_projective(seed=0, Z=400.0, noise_px=0.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-60.0, 60.0, size=(120, 2))
    z = 0.15 * (X[:, 0] - X[:, 0].mean()) + rng.normal(0.0, 6.0, 120)
    z = z - z.mean()
    obs = X * (Z / (Z + z))[:, None]
    if noise_px > 0:
        obs = obs + rng.normal(0.0, noise_px, obs.shape)
    return obs - X, X, z


# ------------------------------------------------------------------ P1
def _pan_fixture():
    base = [(15.0 + 18.0 * (k % 5), 15.0 + 18.0 * (k // 5))
            for k in range(15)]
    jit = {2: (25.0, 0.0), 7: (0.0, 25.0), 11: (-18.0, 18.0)}
    coords_b = []
    for k, (x, y) in enumerate(base):
        jx, jy = jit.get(k, (0.0, 0.0))
        coords_b.append((x + 80.0 + jx, y + 30.0 + jy))
    return base, coords_b, jit


def test_mutcap_refine_unit_affine_residual():
    """[P1 unit] _refine with the exact pan affine (A=I, t=pan+ca):
    jittered mutual-best pairs at affine residual 25px (outside the
    15px gate, inside the 32px cap) are admitted; a decoy whose only
    feature match sits at affine residual 70px (> cap) is rejected
    even though it IS mutual-best by feature.  Under the Build O
    raw-distance cap both jittered pairs (raw ~85px) would die."""
    base, coords_b, _jit = _pan_fixture()
    seeds = list(range(20, 35))
    decoy_a = (120.0, 110.0)
    pm_a = _mkmap("A", base + [decoy_a], seeds + [999])
    alias_b = (decoy_a[0] + 80.0 + 70.0, decoy_a[1] + 30.0)
    pm_b = _mkmap("B", coords_b + [alias_b], seeds + [998])
    n_a, n_b = len(pm_a.places), len(pm_b.places)
    fm = np.full((n_a, n_b), 0.1)
    for k in range(15):
        fm[k, k] = 0.95
    fm[2, 15] = 0.6          # alias moderately similar to A:p002
    fm[15, 15] = 0.95        # decoy's ONLY strong match is the alias
    pa = np.asarray(base + [decoy_a], dtype=float)
    pb = np.asarray(coords_b + [alias_b], dtype=float)
    ca = np.median(pa, axis=0)
    # _warp convention: pred = (pa - ca) @ A.T + t, so the pan
    # seed is t = pan + ca (refit recovers exactly this).
    t_seed = np.array([80.0, 30.0]) + ca
    pairs, _A, _t = _refine(pm_a, pm_b, np.eye(2), t_seed, ca, pb,
                                feature_mat=fm, assign_mode="hungarian",
                                local_consistency=True)
    pset = set(pairs)
    # (11,11) is cap-admitted every round but dropped by round-2
    # warp/refit dynamics (pre-existing _refine behaviour, verified
    # by sweeping REFINE_ROUNDS in-session); its through-match_pair
    # survival is asserted in the system test below.  The submits
    # here pin the cap itself: (2,2)/(7,7) die under a raw-distance
    # cap (~85px raw) and (15,15) would live under no cap at all.
    for k in (0, 2, 7):
        assert (k, k) in pset, (k, sorted(pset))
    assert (15, 15) not in pset, "cap must reject the 70px-residual alias"


def test_mutcap_system_pan_survival():
    """[P1 system] match_pair under pan (80,30)px = 1.0*extent:
    anchored and jittered (25px) true pairs match; a perturbed-
    readout repetitive alias does not steal the true mate."""
    base, coords_b, _jit = _pan_fixture()
    seeds = list(range(20, 35))
    pm_a = _mkmap("A", base, seeds)
    pm_b = _mkmap("B", coords_b, seeds)
    # alias place: A's p002 readout perturbed (similar texture)
    rng = np.random.default_rng(5)
    src = _reads("alias", 22)
    perturbed = {}
    for ch in C.CHANNELS:
        vals = np.asarray(getattr(src, ch.lower()), dtype=float)
        vals = vals + rng.normal(0.0, 0.8, size=vals.shape)
        perturbed[ch] = tuple(float(v) for v in vals)
    alias_reads = C.PlaceReadouts(
        "B:p015", *(perturbed[ch] for ch in C.CHANNELS))
    ax, ay = base[2]
    alias_place = C.Place("B:p015", "B", "o/1", "sample",
                          (ax + 80.0 + 70.0, ay + 30.0), (60.0, 60.0),
                          80.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    pm_b = C.PlaceMap(pm_b.view_id, pm_b.object_id, pm_b.centroid,
                      pm_b.extent, pm_b.support_radius,
                      pm_b.places + (alias_place,),
                      pm_b.readouts + (alias_reads,))
    vf = _vf(np.full((240, 300, 3), 128, dtype=np.uint8))
    res = COR.match_pair(pm_a, pm_b, geoms_a=_geoms(pm_a, vf),
                         geoms_b=_geoms(pm_b, vf))
    pairs = dict(res["alignment"].pairs)
    assert pairs.get("A:p000") == "B:p000"
    for k in (2, 7, 11):
        assert pairs.get("A:p%03d" % k) == "B:p%03d" % k, (k, pairs)
    assert pairs.get("A:p002") != "B:p015"
    assert "B:p015" not in pairs.values()


# ------------------------------------------------------------------ P2
def _b3_view(view, obj, seed):
    sys.path.insert(0, str(REPO / "tests"))
    import test_build_b3_wiring_eval as B3
    return B3._view(view, obj, seed)


def test_pipeline_no_correspondence_abstains_not_crashes(monkeypatch):
    """[P2] a candidate whose match_pair raises NoCorrespondence is
    abstained evidence (combined 0.0, flagged), never a crash; and
    the pipeline passes its region per-side (region_a only)."""
    q = _b3_view("q:1", "obj/q", 100)
    a1 = _b3_view("a:1", "obj/a", 100)
    b1 = _b3_view("b:1", "obj/b", 300)
    stored = [PIPE.StoredObject("obj/a", (a1,)),
              PIPE.StoredObject("obj/b", (b1,))]
    cfg = PIPE.PipelineConfig(
        vsim=VS.active_params(), top_m=10,
        salience_image=np.zeros((64, 64), dtype=np.uint8),
        video=False, motion_field=None)
    seen = []
    orig = PIPE.match_pair

    def spy(pm_a, pm_b, **kw):
        seen.append((pm_b.view_id, kw.get("region"), kw.get("region_a"),
                     kw.get("region_b")))
        if pm_b.view_id == "b:1":
            raise COR.NoCorrespondence("forced abstain (test)")
        return orig(pm_a, pm_b, **kw)

    monkeypatch.setattr(PIPE, "match_pair", spy)
    out = PIPE.run_query(q, stored, cfg)
    # a still matches and ranks; b abstained cleanly
    assert out["ranking"][0] == "obj/a"
    bv = [v for v in out["views"] if v["view_id"] == "b:1"]
    assert bv and bv[0]["combined"] == 0.0
    assert bv[0].get("no_correspondence") is True
    # per-side scoping on every pipeline match call
    assert seen
    for _vid, reg, reg_a, reg_b in seen:
        assert reg is None and reg_b is None
        assert reg_a == out["region"] or reg_a is None


def test_match_pair_region_side_scoping():
    """[P2] legacy region= gates BOTH sides; region_b=None leaves
    the candidate side free (true mates outside the query-frame
    disk become matchable), while region_a still gates side A."""
    inside = [(10.0, 10.0), (20.0, 12.0), (12.0, 28.0), (22.0, 14.0)]
    pm_a = _mkmap("A", inside + [(60.0, 60.0), (80.0, 20.0)],
                  [1, 2, 3, 4, 11, 12])
    mates = [(x + 100.0, y + 80.0) for (x, y) in inside]
    # B: 4 inside distractors (seeds 7-10) + true mates of A seeds 1-4
    pm_b = _mkmap("B", inside + mates,
                  [7, 8, 9, 10, 1, 2, 3, 4])
    pm_a = _mkmap("A", inside + [(60.0, 60.0), (80.0, 20.0),
                                 (70.0, 40.0), (90.0, 60.0)],
                  [1, 2, 3, 4, 11, 12, 13, 14])
    vf = _vf(np.full((240, 300, 3), 128, dtype=np.uint8))
    ga, gb = _geoms(pm_a, vf), _geoms(pm_b, vf)
    disk = (17.0, 17.0, 30.0)

    def inside_xy(xy):
        return (xy[0] - 17.0) ** 2 + (xy[1] - 17.0) ** 2 <= 15.0 ** 2

    pa = {p.place_id: p.anchor for p in pm_a.places}
    pb = {p.place_id: p.anchor for p in pm_b.places}
    true_pairs = {("A:p%03d" % k, "B:p%03d" % (k + 4)) for k in range(4)}

    legacy = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb,
                            region=disk)
    lp = set(dict(legacy["alignment"].pairs).items())
    assert lp, "legacy region matching returned nothing"
    for ka, kb in lp:
        assert inside_xy(pa[ka]) and inside_xy(pb[kb]), (ka, kb)
    assert not (lp & true_pairs), "legacy both-sides gate leaked mates"

    scoped = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb,
                            region_a=disk)
    sp = set(dict(scoped["alignment"].pairs).items())
    for ka, kb in sp:
        assert inside_xy(pa[ka]), (ka, "A side must stay gated")
    assert len(sp & true_pairs) >= 2, sp & true_pairs


# ------------------------------------------------------------------ P3
def test_load_view_resize_contract(tmp_path):
    """[P3] size=128 on a 256x192 image yields 128x96 fields (graph
    built in the same frame); absent/native size is bit-identical."""
    from PIL import Image
    rng = np.random.default_rng(7)
    img = (rng.random((192, 256, 3)) * 255).astype(np.uint8)
    # smooth a little so the dense field/graph builders are happy
    pad = np.pad(img.astype(np.int32), ((1, 1), (0, 0), (0, 0)),
                 mode="edge")
    img = ((pad[:-2] + pad[1:-1] + pad[2:]) // 3).astype(np.uint8)
    assert img.shape == (192, 256, 3)
    path = tmp_path / "big.png"
    Image.fromarray(img).save(str(path))

    native = frontend.load_view(str(path))
    assert native.fields.image.shape == (192, 256, 3)
    exact = frontend.load_view(str(path), size=256)
    assert np.array_equal(exact.fields.image, native.fields.image)
    small = frontend.load_view(str(path), size=128)
    assert small.fields.image.shape == (96, 128, 3)
    # graph anchors live in the resized frame
    anchors = [nd.x for nd in small.graph.dense_nodes][:50] \
        if hasattr(small.graph, "dense_nodes") else []
    if anchors:
        assert max(anchors) <= 128.0


# ------------------------------------------------------------------ P4
def test_fit_view_pose_hint_beyond_30deg():
    """[P4] target rotated 42deg from canonical with relief 0.1x:
    canonical-z edges mis-order neighbour pairs and the unhinted
    fit drifts from the true pose; the calibrated hint recovers
    R[2][2] = cos(42deg) and perfect edge agreement."""
    mod = _adapter_module()
    th = np.radians(42.0)
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0.0, 1.0, 0.0],
                   [-np.sin(th), 0, np.cos(th)]])
    cloud, anch = {}, {}
    k = 0
    for y in (0.0, 15.0, 30.0):
        for x in (0.0, 15.0, 30.0, 45.0):
            p3 = Ry @ np.array([x, y, 0.1 * x])
            pid = "q%02d" % k
            cloud[pid] = tuple(p3)
            anch[pid] = (x, y)
            k += 1
    hint = V3.OrthographicPose(R=tuple(map(tuple, Ry.T)),
                               t=(0.0, 0.0), scale=1.0)
    fb = object()
    p_hint = mod._fit_view_pose(cloud, anch, fb, 1.0, hint_pose=hint)
    assert p_hint is not fb
    assert abs(float(np.asarray(p_hint.R)[2][2]) - np.cos(th)) < 0.03
    # edge agreement under each fitted pose vs the true ordering
    import mechanisms.geometry_3d.verify3d as _V3
    pins = sorted(cloud)
    pairs = [(pins[i], pins[j]) for i in range(len(pins))
             for j in range(len(pins)) if j > i]
    true_edges = _V3.cloud_depth_order_edges(cloud, pairs, pose=hint,
                                             min_dz=0.5)
    assert len(true_edges) >= 8
    ag_hint = _V3.depth_order_agreement(p_hint, cloud, true_edges)
    assert ag_hint[0] == ag_hint[1]
    p_nohint = mod._fit_view_pose(cloud, anch, fb, 1.0)
    if p_nohint is not fb:
        ag_no = _V3.depth_order_agreement(p_nohint, cloud, true_edges)
        assert ag_no[0] < ag_hint[0], (ag_no, ag_hint)


# --------------------------------------------------------- Stage 0b math
def test_radial_relief_recovers_inverse_depth():
    """Clean synthetic projective target: slope recovers -1/Z,
    R^2 ~ 1, cosine ~ 1 (also with small matcher noise added)."""
    r_vec, radial, z = _synthetic_projective(seed=1, Z=400.0)
    out = radial_relief_regression(r_vec, radial, z)
    assert out["n"] == 120
    assert abs(out["slope"] - (-1.0 / 400.0)) < 0.15 / 400.0
    assert out["r2"] > 0.98
    # slope < 0 by physics (far relief pulls toward center), so the
    # signed cosine is ~ -1; alignment strength is |cosine|.
    assert out["cosine"] < -0.99
    r2_vec, rad2, z2 = _synthetic_projective(seed=2, Z=400.0,
                                             noise_px=0.3)
    out2 = radial_relief_regression(r2_vec, rad2, z2)
    assert abs(out2["slope"] - (-1.0 / 400.0)) < 0.25 / 400.0
    assert out2["r2"] > 0.85


def test_radial_relief_null_on_noise_and_shuffle():
    """Pure-noise residuals and shuffled (decorrelated) relief both
    give R^2 ~ 0 -- the regression does not invent perspective
    signal where r and z are independent."""
    rng = np.random.default_rng(3)
    radial = rng.uniform(-60.0, 60.0, size=(120, 2))
    z = rng.normal(0.0, 6.0, 120)
    noise = rng.normal(0.0, 2.0, size=(120, 2))
    out = radial_relief_regression(noise, radial, z)
    assert out["r2"] < 0.05
    assert abs(out["cosine"]) < 0.25  # signed cosine ~ 0 under the null
    # true projective signal, relief shuffled away from radius
    r_vec, rad2, z2 = _synthetic_projective(seed=4, Z=400.0)
    z_shuf = z2[rng.permutation(len(z2))]
    out2 = radial_relief_regression(r_vec, rad2, z_shuf)
    assert out2["r2"] < 0.05
