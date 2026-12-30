"""Build J tests.

Part 1A: warm-gap regression (added with the diagnosis verdict).
Part 1B: robust pose (deterministic RANSAC + LM step rejection),
         live cloud depth-order edges, multi-view verification.
Part 2:  variable-similarity v2 (L1), per-channel LLR curves + combo
         weights (L2), StoredObject channel weights (L3), unified
         non-stacking fusion (L4).
"""
import math

import numpy as np
import pytest
from mechanisms.similarity_scoring.correspondence_score import _score, _unified_channel_sum


def _synthetic_cloud(n=40, seed=7, noise=0.0):
    """Cloud + exact query anchors under a known pose (scale 1.1)."""
    import mechanisms.geometry_3d.bundle3d as B3D
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-45, 45, n), rng.uniform(-45, 45, n),
                         rng.uniform(-30, 30, n)])
    cloud = {"pin%02d" % i: tuple(map(float, X[i])) for i in range(n)}
    R = B3D._camera("045-060") @ B3D._camera("090-000").T
    s, t = 1.1, np.array([128.0, 120.0])
    xy = s * (X @ R.T)[:, :2] + t
    if noise:
        xy = xy + rng.normal(0.0, noise, xy.shape)
    corr = {"pin%02d" % i: tuple(map(float, xy[i])) for i in range(n)}
    return cloud, corr, R, s, t


# --------------------------------------------------------------- Part 1B
def test_ransac_recovers_pose_with_gross_outliers():
    """Deterministic RANSAC: 35% gross mismatches must not drag the
    pose (plain whole-set lstsq did).  Recovery on inliers is exact,
    det(R)=+1, and repeated calls are bit-identical (determinism)."""
    import mechanisms.geometry_3d.verify3d as V
    cloud, corr, R_true, s_true, _ = _synthetic_cloud(n=40)
    rng = np.random.default_rng(99)
    ids = sorted(corr)
    bad = rng.choice(ids, size=14, replace=False)
    corr_bad = dict(corr)
    for pid in bad:                       # gross: >= 40px from truth
        while True:
            cand = (float(corr[pid][0] + rng.uniform(-150, 150)),
                    float(corr[pid][1] + rng.uniform(-150, 150)))
            if math.hypot(cand[0] - corr[pid][0],
                          cand[1] - corr[pid][1]) >= 40.0:
                corr_bad[pid] = cand
                break
    X = [cloud[k] for k in ids]
    x = [corr_bad[k] for k in ids]
    pose1 = V.estimate_orthographic_pose(X, x, scale=s_true)
    pose2 = V.estimate_orthographic_pose(X, x, scale=s_true)
    assert pose1.R == pose2.R and pose1.t == pose2.t
    assert abs(pose1.det - 1.0) < 1e-9
    assert np.allclose(np.asarray(pose1.R), R_true, atol=1e-6)
    # inlier median residual ~ 0 (exact synthetic inliers)
    good = [k for k in ids if k not in set(bad.tolist())]
    xy, _ = pose1.project([cloud[k] for k in good])
    resid = np.linalg.norm(xy - np.array([corr[k] for k in good]), axis=1)
    assert float(np.median(resid)) < 1e-6


def test_ransac_recovers_at_matcher_noise_floor():
    """Noise at the Build I matcher floor (radial p90 = 8.51px ->
    per-axis sigma ~ 3.97px) still recovers the pose: rotation error
    small, median residual at noise level, det=+1."""
    import mechanisms.geometry_3d.verify3d as V
    sigma_axis = 8.51 / math.sqrt(2.0 * math.log(10.0))   # Rayleigh p90
    cloud, corr, R_true, s_true, _ = _synthetic_cloud(n=60, seed=11,
                                                      noise=sigma_axis)
    ids = sorted(corr)
    pose = V.estimate_orthographic_pose([cloud[k] for k in ids],
                                        [corr[k] for k in ids],
                                        scale=s_true)
    assert abs(pose.det - 1.0) < 1e-9
    R_rec = np.asarray(pose.R)
    cosang = (np.trace(R_rec @ R_true.T) - 1.0) / 2.0
    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
    assert ang_deg < 3.0, ang_deg
    xy, _ = pose.project([cloud[k] for k in ids])
    resid = np.linalg.norm(xy - np.array([corr[k] for k in ids]), axis=1)
    assert float(np.median(resid)) < 8.51


def test_lm_refine_never_increases_robust_cost():
    """Step rejection: the LM refiner returns a pose whose Huber
    reprojection cost is <= the initializer's, even from a perturbed
    start with outliers present (plain GN always accepted its step)."""
    import mechanisms.geometry_3d.verify3d as V
    cloud, corr, R_true, s_true, t_true = _synthetic_cloud(n=30, seed=3)
    ids = sorted(corr)
    X = np.array([cloud[k] for k in ids], dtype=float)
    x = np.array([corr[k] for k in ids], dtype=float)
    x[::5] += np.array([60.0, -40.0])          # gross outliers
    rng = np.random.default_rng(5)
    w = rng.normal(0.0, 0.05, 3)
    R0 = V._expm_so3(w) @ R_true
    t0 = t_true + np.array([7.0, -5.0])
    c0 = V._huber_rho(V._residual_norms(R0, t0, X, x, s_true), 4.0)
    R1, t1 = V._refine_pose(R0, t0, X, x, s_true, huber_px=4.0)
    c1 = V._huber_rho(V._residual_norms(R1, t1, X, x, s_true), 4.0)
    assert c1 <= c0 + 1e-9
    assert c1 < c0                              # and it did improve
    assert abs(float(np.linalg.det(R1)) - 1.0) < 1e-9


def test_pose_floors_unchanged():
    """Robust path keeps the contract: <4 raises, collinear raises,
    exactly-4 works, scale=None fallback works."""
    import mechanisms.geometry_3d.verify3d as V
    with pytest.raises(ValueError):
        V.estimate_orthographic_pose([(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                                     [(0, 0), (1, 0), (0, 1)])
    collinear = [(float(i), 0.0, 0.0) for i in range(6)]
    with pytest.raises(ValueError):
        V.estimate_orthographic_pose(collinear,
                                     [(float(i), 1.0) for i in range(6)])
    ok4 = V.estimate_orthographic_pose(
        [(0, 0, 0), (10, 0, 0), (0, 10, 0), (10, 10, 5)],
        [(0, 0), (10, 0), (0, 10), (10, 10)])
    assert abs(ok4.det - 1.0) < 1e-9


def test_cloud_depth_order_edges_live_and_pose_transported():
    """Live edges: canonical-z ordering with pose=None; pose-transported
    ordering under a rotated pose; min_dz filtering; agreement with the
    true pose is total, with the flipped twin is zero."""
    import mechanisms.geometry_3d.verify3d as V
    cloud, corr, R_true, s_true, t_true = _synthetic_cloud(n=12, seed=4)
    pairs = [("pin00", "pin01"), ("pin02", "pin03"), ("pin04", "pin05"),
             ("pin06", "pin07"), ("pin08", "pin09")]
    edges = V.cloud_depth_order_edges(cloud, pairs)
    assert len(edges) == 5
    # canonical: nearer = smaller cloud z
    for a, b in edges:
        assert cloud[a][2] < cloud[b][2]
    # pose-transported under the TRUE pose: agrees with that pose...
    pose_true = V.OrthographicPose(
        R=tuple(tuple(map(float, r)) for r in R_true),
        t=tuple(map(float, t_true)), scale=s_true)
    edges_t = V.cloud_depth_order_edges(cloud, pairs, pose=pose_true)
    agree, total = V.depth_order_agreement(pose_true, cloud, edges_t)
    assert total == len(edges_t) and agree == total
    # ...and disagrees (mostly) with the flipped twin.
    agree_f, total_f = V.depth_order_agreement(
        V.flipped_pose(pose_true), cloud, edges_t)
    assert total_f == total and agree_f <= total - agree_f
    # min_dz drops near-ties
    edges_big = V.cloud_depth_order_edges(cloud, pairs, min_dz=1e9)
    assert edges_big == []


def test_verify_accepts_correspondences_from_nonref_view():
    """Multi-view mechanism (library level): correspondences obtained
    by matching the query against a NON-reference enrolled view still
    verify the canonical cloud (pin identity is view-independent)."""
    import mechanisms.geometry_3d.verify3d as V
    cloud, corr, R_true, s_true, _ = _synthetic_cloud(n=30, seed=6)
    res = V.verify_cloud(cloud, corr, scale=s_true,
                         accept_median_px=1.0)
    assert res.accepted and res.median_residual_px < 1e-6
    assert abs(res.pose.det - 1.0) < 1e-9


# ------------------------------------------------------------- Part 1A
def test_part1a_coverage_cliff_flip_and_ablation():
    """Part 1A regression (warm gap): the coverage-LLR term flips a
    ranking when a false candidate crosses the fitted curve's high-
    coverage cliff (+2 logit) while the true candidate's coverage sits
    on the plateau -- exactly the Build I Step 6 mechanism (7/24 warm
    flips, all to eth_6_5).  coverage_llr_weight=0 recovers the
    by_channel ranking; weight=1 is the legacy identity; negative
    weights are refused."""
    import mechanisms.similarity_scoring.calibration as CAL
    import mechanisms.similarity_scoring.correspondence as COR

    pm_a, pm_b = _fake_pm_pair(4)
    dims = {"BOUNDARY": 58, "COLOUR": 61, "SURFACE": 33, "STRUCTURE": 29}  # [Part 3] v1
    za = {ch: np.zeros((4, d)) for ch, d in dims.items()}
    # true candidate: 2 surviving pairs, closer readouts
    zb_true = {ch: np.full((4, d), 0.25) for ch, d in dims.items()}
    # false candidate: 4 surviving pairs, somewhat worse readouts
    zb_false = {ch: np.full((4, d), 0.32) for ch, d in dims.items()}
    for zb in (zb_true, zb_false):
        zb["COLOUR"][:, 7] = 0.0
    curve = CAL.LLRCurve(channel="COVERAGE", relation="score",
                         edges=(0.0, 0.5, 0.75, 1.0),
                         llr=(0.0, 0.0, 2.0), support=(1, 1, 1),
                         chance=0.0)
    pairs_true = [(0, 0), (1, 1)]                       # coverage 0.5
    pairs_false = [(0, 0), (1, 1), (2, 2), (3, 3)]      # coverage 1.0

    def run(pairs, zb, w):
        return _score(pairs, za, zb, pm_a, pm_b, None, None,
                          coverage_llr=curve, coverage_llr_weight=w)

    t1, f1 = run(pairs_true, zb_true, 1.0), run(pairs_false, zb_false, 1.0)
    assert t1["coverage"] == 0.5 and f1["coverage"] == 1.0
    assert t1["coverage_base"] > f1["coverage_base"]     # true wins fusion
    assert f1["combined"] > t1["combined"]               # ...but cliff flips
    t0, f0 = run(pairs_true, zb_true, 0.0), run(pairs_false, zb_false, 0.0)
    assert t0["combined"] > f0["combined"]               # ablation recovers
    assert abs(t0["combined"] - t0["coverage_base"]) < 1e-9
    assert abs(f0["combined"] - f0["coverage_base"]) < 1e-9
    assert t0["coverage_llr_weight"] == 0.0
    # legacy identity at weight 1
    for r in (t1, f1):
        p = min(max(r["coverage_base"], 1e-6), 1.0 - 1e-6)
        logit = math.log(p / (1.0 - p)) + float(curve.score(r["coverage"]))
        expect = 1.0 / (1.0 + math.exp(-max(min(logit, 60.0), -60.0)))
        assert abs(r["combined"] - expect) < 1e-12
    with pytest.raises(ValueError):
        COR.match_pair(pm_a, pm_b, coverage_llr_weight=-1.0)


# ------------------------------------------------------------------- L1
def _fit_matrix(version, n_same=60, n_cross=60, seed=0):
    """Labelled feature matrix: same pairs have SMALLER mse (distance
    contract, higher_is_more_similar=False) with per-dim signal."""
    import mechanisms.contracts.contracts as CT
    import mechanisms.similarity_scoring.variable_similarity as VS
    dims = CT.readout_dims_for(version)
    total = sum(dims.values())
    rng = np.random.default_rng(seed)
    # dim 0 of BOUNDARY strongly discriminative; all other dims null
    Xs = rng.normal(0.20, 0.05, (n_same, total))
    Xc = rng.normal(0.20, 0.05, (n_cross, total))
    Xs[:, 0] = rng.normal(0.02, 0.01, n_same)
    Xc[:, 0] = rng.normal(0.50, 0.01, n_cross)
    X = np.vstack([Xs, Xc])
    y = [True] * n_same + [False] * n_cross
    objs = (["o%d" % (i % 8) for i in range(n_same)]
            + ["o%d" % (i % 8) for i in range(n_cross)])
    assert len(VS.feature_layout_for(version)) == total
    return X, y, objs


def test_vsim_v1_fit_and_eval():
    """L1: fit on v1-width (181) FIT-style pairs yields a v1 profile
    with v1 dims; the discriminative dim gets the largest weight /
    smallest tolerance; channel_similarity evaluates v1 vectors.
    [Part 3: was the v2-width (59) form; v2 deleted.]"""
    import mechanisms.similarity_scoring.variable_similarity as VS
    X, y, objs = _fit_matrix("v1")
    p = VS.fit_variable_similarity(X, y, objs,
                                   higher_is_more_similar=False,
                                   descriptor_version="v1")
    assert p.descriptor_version == "v1"
    assert len(p.weights["BOUNDARY"]) == 58
    assert len(p.weights["COLOUR"]) == 61  # [1D.5a]
    assert len(p.weights["SURFACE"]) == 33
    assert len(p.weights["STRUCTURE"]) == 29
    # dim 0 (strong signal) outweighs a noise dim and is less tolerant
    assert p.weights["BOUNDARY"][0] > p.weights["BOUNDARY"][1]
    assert p.tolerances["BOUNDARY"][0] < p.tolerances["BOUNDARY"][1]
    # width inference agrees
    p_inf = VS.fit_variable_similarity(X, y, objs,
                                       higher_is_more_similar=False)
    assert p_inf.descriptor_version == "v1"
    assert p_inf.weights == p.weights
    # evaluation path
    s_same = VS.channel_similarity([0.0] * 58, [0.05] * 58, p, "BOUNDARY")
    s_diff = VS.channel_similarity([0.0] * 58, [0.9] * 58, p, "BOUNDARY")
    assert 0.0 <= s_diff < s_same <= 1.0
    s_mse = VS.similarity_from_mse([0.0025] * 58, p, "BOUNDARY")
    assert abs(s_mse - VS.channel_similarity([0.05] * 58, [0.0] * 58,
                                             p, "BOUNDARY")) < 1e-12


def test_vsim_bad_dims_fail_loud():
    """L1: mixed/bad dims raise ValueError everywhere -- constructor,
    fit width, and evaluation against the wrong version's vectors."""
    import mechanisms.similarity_scoring.variable_similarity as VS
    p1 = VS.default_params("v1")
    p2 = p1  # [Part 3] v2 profiles no longer exist; v1 is the only version
    # wrong-length vector against a profile
    with pytest.raises(ValueError):
        VS.channel_similarity([0.0] * 17, [0.0] * 17, p1, "BOUNDARY")
    with pytest.raises(ValueError):
        VS.similarity_from_mse([0.0] * 17, p2, "BOUNDARY")
    # garbage length
    with pytest.raises(ValueError):
        VS.channel_similarity([0.0] * 13, [0.0] * 13, p2, "BOUNDARY")
    # constructor: v1 version with a v2-length channel
    bad_w = {ch: tuple(p2.weights[ch]) for ch in p2.weights}
    bad_w["COLOUR"] = (1.0,) * 8
    with pytest.raises(ValueError):
        VS.VariableSimilarity(
            weights=bad_w, tolerances=dict(p2.tolerances),
            edge_weights=p2.edge_weights,
            edge_tolerances=p2.edge_tolerances,
            channel_weights=dict(p2.channel_weights), mode="fixed",
            descriptor_version="v1")
    # unknown version
    with pytest.raises(ValueError):
        VS.VariableSimilarity(
            weights=dict(p2.weights), tolerances=dict(p2.tolerances),
            edge_weights=p2.edge_weights,
            edge_tolerances=p2.edge_tolerances,
            channel_weights=dict(p2.channel_weights), mode="fixed",
            descriptor_version="v9")
    # fit with wrong explicit version / bad width
    X2, y2, o2 = _fit_matrix("v1")
    with pytest.raises(ValueError):
        VS.fit_variable_similarity(X2, y2, o2, descriptor_version="v9")
    with pytest.raises(ValueError):
        VS.fit_variable_similarity(np.zeros((10, 61)), [True] * 5
                                   + [False] * 5, ["a"] * 10)


def test_vsim_v1_bit_identical_and_roundtrip():
    """L1 backward compat: v1 default/fit values unchanged; dict
    round-trip preserves version; pre-J dicts (no version key) load
    as v1."""
    import mechanisms.similarity_scoring.variable_similarity as VS
    p = VS.default_params()
    assert p.descriptor_version == "v1"
    assert all(v == (1.0,) * len(v) for v in p.weights.values())
    X, y, objs = _fit_matrix("v1")
    p1 = VS.fit_variable_similarity(X, y, objs,
                                    higher_is_more_similar=False)
    assert p1.descriptor_version == "v1"
    assert len(p1.weights["BOUNDARY"]) == 58
    # uniform v1 reproduces the fixed temperature kernel exactly
    import mechanisms.contracts.contracts as CT
    mse = [0.01] * 58
    expect = math.exp(-0.01 / CT.READOUT_TEMPERATURE["BOUNDARY"])
    got = VS.similarity_from_mse(mse, VS.default_params(), "BOUNDARY")
    assert abs(got - expect) < 1e-12
    # round-trips
    for prof in (p1, VS.default_params("v1")):  # [Part 3] was "v2"
        back = VS.VariableSimilarity.from_dict(prof.as_dict())
        assert back.descriptor_version == prof.descriptor_version
        assert back.weights == prof.weights
        assert back.tolerances == prof.tolerances
    legacy = dict(p1.as_dict())
    legacy.pop("descriptor_version")
    assert VS.VariableSimilarity.from_dict(
        legacy).descriptor_version == "v1"
    # zero-signal v1 returns the exact v1 uniform model [Part 3: was v2]
    pz = VS.fit_variable_similarity(np.zeros((0, 181)), [], [],  # [1D.5a] 58+61+33+29
                                    descriptor_version="v1")
    assert pz.descriptor_version == "v1"
    assert pz.weights == VS.default_params("v1").weights


# ------------------------------------------------------------------- L2
def _llr_fit_data(n_same=120, n_cross=120, seed=0):
    """FIT-style channel agreements: BOUNDARY/SURFACE strongly (and
    mutually correlated) discriminative, COLOUR weak, STRUCTURE dead
    (identical distributions)."""
    rng = np.random.default_rng(seed)
    z = np.concatenate([rng.normal(2.0, 1.0, n_same),
                        rng.normal(-1.0, 1.0, n_cross)])
    dup = z + rng.normal(0.0, 0.3, len(z))          # corr ~0.95 duplicate
    def agree(llr):
        return 1.0 / (1.0 + np.exp(-llr))
    vals = {
        "BOUNDARY": agree(z),
        "SURFACE": agree(dup),
        "COLOUR": agree(0.3 * z + rng.normal(0, 1, len(z))),
        "STRUCTURE": rng.uniform(0.3, 0.7, len(z)),  # dead: no signal
    }
    y = [True] * n_same + [False] * n_cross
    objs = (["o%d" % (i % 10) for i in range(n_same)]
            + ["o%d" % (i % 10) for i in range(n_cross)])
    return vals, y, objs


def test_channel_llr_curves_fit_dead_channel_flat():
    """L2: per-channel PAVA curves fit on FIT; the dead channel's curve
    is (near-)flat with LLR ~ 0; chance stays exactly 0.0; curves are
    monotone and score same > cross on average for live channels."""
    import mechanisms.similarity_scoring.calibration as CAL
    vals, y, objs = _llr_fit_data()
    curves = CAL.fit_channel_llrs(vals, y, objs, objs)
    for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"):
        c = curves[ch]
        assert c.chance == 0.0
        assert all(b >= a - 1e-9 for a, b in zip(c.llr, c.llr[1:]))
    dead = curves["STRUCTURE"]
    assert dead.max_abs < 0.5, dead.max_abs        # ~0 evidence
    live = curves["BOUNDARY"]
    ps = [live.score(v) for v, t in zip(vals["BOUNDARY"], y) if t]
    pc = [live.score(v) for v, t in zip(vals["BOUNDARY"], y) if not t]
    #: [Part 4] smoothed sole-path fit: stronger shrinkage + support
    #: cap shrink the live curve's magnitude (same-mean ~0.17, not the
    #: legacy >0.5 cliff); the ordering contract is same > cross.
    assert float(np.mean(ps)) > 0.0 > float(np.mean(pc))
    assert float(np.mean(ps)) - float(np.mean(pc)) > 0.1


def test_llr_profile_roundtrip_and_legacy_backcompat():
    """L2: channel curves + combo weights survive as_dict/from_dict;
    a legacy F2 dict (coverage/dustbin only) loads with empty channels
    and serializes back WITHOUT the new keys (byte-level legacy)."""
    import mechanisms.similarity_scoring.calibration as CAL
    vals, y, objs = _llr_fit_data()
    curves = CAL.fit_channel_llrs(vals, y, objs, objs)
    prof = CAL.CalibratedLLRProfile(
        CAL.LLRCurve.neutral("COVERAGE", "score"),
        CAL.LLRCurve.neutral("DUSTBIN", "quality"),
        channels=curves,
        combo_weights={"BOUNDARY": 0.8, "COLOUR": 0.4,
                       "SURFACE": 0.8, "STRUCTURE": 0.0})
    back = CAL.CalibratedLLRProfile.from_dict(prof.as_dict())
    assert set(back.channels) == set(curves)
    for ch in curves:
        assert np.allclose(back.channels[ch].llr, curves[ch].llr,
                           atol=1e-5)      # as_dict rounds knots to 6dp
        assert abs(back.channel_llr(ch, 0.5)
                   - prof.channel_llr(ch, 0.5)) < 1e-5
    assert back.combo_weights["SURFACE"] == 0.8
    legacy = {"coverage": CAL.LLRCurve.neutral(
        "COVERAGE", "score").as_dict(),
              "dustbin": CAL.LLRCurve.neutral(
                  "DUSTBIN", "quality").as_dict()}
    lp = CAL.CalibratedLLRProfile.from_dict(legacy)
    assert lp.channels == {} and lp.combo_weights == {}
    assert lp.channel_llr("BOUNDARY", 0.9) == 0.0
    assert set(lp.as_dict()) == {"coverage", "dustbin"}
    # validation fails loud
    with pytest.raises(ValueError):
        CAL.CalibratedLLRProfile(
            lp.coverage, lp.dustbin,
            combo_weights={"BOUNDARY": 99.0})
    with pytest.raises(ValueError):
        CAL.CalibratedLLRProfile(
            lp.coverage, lp.dustbin,
            channels={"NOPE": curves["BOUNDARY"]})


def test_combo_weights_do_not_double_count_correlated_duplicate():
    """L2: with BOUNDARY == SURFACE (exact duplicate LLR), the ridge
    fit splits the evidence: w_B + w_S ~= the single-copy weight, NOT
    2x it.  Zero-signal input returns uniform 1.0."""
    import mechanisms.similarity_scoring.calibration as CAL
    rng = np.random.default_rng(1)
    n = 200
    y = np.array([True] * (n // 2) + [False] * (n // 2))
    z = np.where(y, rng.normal(2.0, 1.0, n), rng.normal(-1.0, 1.0, n))
    noise = rng.normal(0.0, 1.0, (n, 2))
    X_dup = np.column_stack([z, noise[:, 0], z, noise[:, 1]])
    w_dup = CAL.fit_combo_weights(X_dup, y)
    X_single = np.column_stack([z, noise[:, 0], noise[:, 1],
                                noise[:, 1]])
    w_single = CAL.fit_combo_weights(X_single, y)
    single_w = w_single["BOUNDARY"]
    assert single_w > 0.3
    pair_sum = w_dup["BOUNDARY"] + w_dup["SURFACE"]
    assert pair_sum <= 1.35 * single_w, (pair_sum, single_w)
    assert abs(w_dup["BOUNDARY"] - w_dup["SURFACE"]) < 0.35 * pair_sum
    # shrinkage toward uniform: weights stay in bounds and finite
    assert all(0.0 <= v <= CAL.COMBO_WEIGHT_MAX
               for v in w_dup.values())
    # zero-signal -> uniform
    w0 = CAL.fit_combo_weights(np.zeros((10, 4)), [True] * 10)
    assert w0 == {ch: 1.0 for ch in
                  ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")}


# ------------------------------------------------------------------- L3
def test_stored_object_weights_enrollment_only_and_shrunk():
    """L3: weights fitted from enrolled-view consistency vs enrolled
    hard negatives ONLY (fake scorer sees nothing else); shrunk toward
    the prior under weak signal; zero-signal returns the prior; bounds
    enforced; a query can never enter the fit (no such parameter)."""
    import inspect
    from types import SimpleNamespace as NS
    import mechanisms.similarity_scoring.pipeline as PL
    sig = inspect.signature(PL.fit_stored_object_weights)
    assert not any("quer" in p or "test" in p or "label" in p
                   for p in sig.parameters)
    seen = []

    def scorer(a, b):
        seen.append((a.tag, b.tag))
        same = a.owner == b.owner
        base = 0.8 if same else 0.3
        return {"BOUNDARY": base, "COLOUR": base if same else 0.25,
                "SURFACE": base, "STRUCTURE": 0.5}   # STRUCTURE: no signal

    def V(owner, tag):
        return NS(owner=owner, tag=tag)

    obj = PL.StoredObject("o1", (V("o1", "a"), V("o1", "b"), V("o1", "c")))
    neg = PL.StoredObject("o2", (V("o2", "a"), V("o2", "b")))
    fitted = PL.fit_stored_object_weights(obj, [neg], scorer=scorer)
    assert fitted.channel_weights is not None
    assert obj.channel_weights is None          # frozen input untouched
    for ch, w in fitted.channel_weights.items():
        assert PL.ENROLL_WEIGHT_MIN <= w <= PL.ENROLL_WEIGHT_MAX
    # scorer only ever saw enrolled gallery views of obj/negatives
    assert all(t[0] in ("a", "b", "c") for t in seen)
    # discriminative channels upweighted, dead STRUCTURE ~ prior (1.0)
    assert fitted.channel_weights["BOUNDARY"] > 1.0
    assert abs(fitted.channel_weights["STRUCTURE"] - 1.0) < 0.35
    # zero-signal scorer -> prior copy
    prior = {"BOUNDARY": 1.4, "COLOUR": 1.0, "SURFACE": 1.0,
             "STRUCTURE": 0.8}
    z = PL.fit_stored_object_weights(obj, [neg], scorer=lambda a, b: None,
                                     prior=prior)
    assert z.channel_weights == prior
    # StoredObject validates bounds loudly
    with pytest.raises(ValueError):
        PL.StoredObject("o3", (), channel_weights={"BOUNDARY": 99.0})


# ------------------------------------------------------------------- L4
def _fake_pm_pair(n=4):
    from types import SimpleNamespace as NS
    places_a = [NS(anchor=(10.0 * i, 5.0 * i), place_id="a%d" % i,
                   figure_weight=1.0) for i in range(n)]
    places_b = [NS(anchor=(10.0 * i + 1.0, 5.0 * i), place_id="b%d" % i,
                   figure_weight=1.0) for i in range(n)]
    ro_a = _fake_readouts(n)
    ro_b = _fake_readouts(n)
    for r in ro_a + ro_b:
        r.colour = np.asarray(r.colour, dtype=float)
        r.colour[7] = 0.0                    # [Part 3] slot 7 now ordinary (was v2 measured flag)
    pm_a = NS(places=places_a, place_ids=[p.place_id for p in places_a],
              readouts=ro_a, extent=100.0)
    pm_b = NS(places=places_b, place_ids=[p.place_id for p in places_b],
              readouts=ro_b, extent=100.0)
    return pm_a, pm_b


def _fake_readouts(n=4):
    rng = np.random.default_rng(0)
    dims = {"boundary": 58, "colour": 61, "surface": 33, "structure": 29}  # [Part 3] v1
    return [type("R", (), {k: rng.normal(size=d)
                            for k, d in dims.items()})()
            for _ in range(n)]


def test_unified_sum_formula_and_nonstacking():
    """L4: unified score = sigmoid(sum prior*conf*combo*LLR) EXACTLY,
    and legacy channel weights (vsim.channel_weights x query-self
    channel_weights) cannot move it (non-stacking invariant)."""
    from types import SimpleNamespace as NS
    import mechanisms.similarity_scoring.calibration as CAL
    import mechanisms.similarity_scoring.correspondence as COR
    import mechanisms.similarity_scoring.query_weighting as QW
    import mechanisms.similarity_scoring.variable_similarity as VS

    curves = {ch: CAL.fit_channel_llr(
        [0.1 + 0.05 * i for i in range(10)] + [0.6 + 0.04 * i
                                               for i in range(10)],
        [False] * 10 + [True] * 10,
        ["o%d" % i for i in range(10)] * 2,
        ["o%d" % i for i in range(10)] * 2, ch)
        for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")}
    pm_a, pm_b = _fake_pm_pair()
    rng = np.random.default_rng(3)
    dims = {"BOUNDARY": 58, "COLOUR": 61, "SURFACE": 33, "STRUCTURE": 29}  # [Part 3] v1
    za = {ch: rng.normal(size=(4, d)) for ch, d in dims.items()}
    zb = {ch: za[ch] + rng.normal(0, 0.3, size=(4, d))
          for ch, d in dims.items()}
    zb["COLOUR"][:, 7] = 0.0                       # [Part 3] ordinary slot (was v2 measured flag)
    pairs = [(i, i) for i in range(4)]
    prior = {"BOUNDARY": 1.5, "COLOUR": 0.5, "SURFACE": 1.0,
             "STRUCTURE": 0.7}
    conf = {"BOUNDARY": 0.9, "COLOUR": 0.4, "SURFACE": 0.8,
            "STRUCTURE": 1.0}
    combo = {"BOUNDARY": 0.6, "COLOUR": 1.2, "SURFACE": 0.6,
             "STRUCTURE": 0.9}

    def run(vsim=None, qw=None):
        return _score(pairs, za, zb, pm_a, pm_b, None, None,
                          vsim=vsim, query_self=qw,
                          vsim_mode=("learned_static" if vsim is not None
                                     else "fixed"),
                          unified_fusion=True, channel_curves=curves,
                          combo_weights=combo, model_prior=prior,
                          condition_confidence=conf)

    base = run()
    expect_s = _unified_channel_sum(
        base["by_channel"], base["fuse_channels"], curves, combo, prior,
        conf)
    assert abs(base["unified_sum"] - expect_s) < 1e-12
    expect_final = 1.0 / (1.0 + math.exp(-expect_s))
    assert abs(base["combined"] - expect_final) < 1e-12
    assert base["unified_fusion"] is True

    # non-stacking: vsim with wildly different CHANNEL weights (same
    # per-dim params -> identical by_channel) cannot move the score.
    p_a = VS.default_params("v1")  # [Part 3] was "v2"
    p_b = VS.VariableSimilarity(
        weights=p_a.weights, tolerances=p_a.tolerances,
        edge_weights=p_a.edge_weights,
        edge_tolerances=p_a.edge_tolerances,
        channel_weights={"BOUNDARY": 4.0, "COLOUR": 0.0,
                         "SURFACE": 4.0, "STRUCTURE": 0.0},
        mode="fixed", descriptor_version="v1")  # [Part 3] was "v2"
    s_a = run(vsim=p_a)
    s_b = run(vsim=p_b)
    assert s_a["by_channel"] == s_b["by_channel"]
    assert s_a["combined"] == s_b["combined"]
    # ...while the same vsim DOES move the legacy score (control: the
    # knob is live in legacy mode, dead in unified mode).
    leg_a = _score(pairs, za, zb, pm_a, pm_b, None, None, vsim=p_a,
                       vsim_mode="learned_static")
    leg_b = _score(pairs, za, zb, pm_a, pm_b, None, None, vsim=p_b,
                       vsim_mode="learned_static")
    assert leg_a["combined"] != leg_b["combined"] or \
        leg_a["by_channel"] != leg_b["by_channel"]

    # query-self channel weights likewise cannot stack on top.
    def fake_qw(cwmap):
        from dataclasses import replace as _rep
        qw0 = QW._neutral_self_weights(pm_a, "test")
        return _rep(qw0, channel_weights=dict(cwmap),
                    reliability=dict(conf))
    s_q1 = run(qw=fake_qw({ch: 4.0 for ch in dims}))
    s_q2 = run(qw=fake_qw({ch: 0.25 for ch in dims}))
    assert s_q1["combined"] == s_q2["combined"] == base["combined"]


def test_condition_confidence_signed_llr_suppression():
    """L4: real signed-LLR agreement_scaled suppresses a channel that
    never goes positive cohort-wide (warm COLOUR); all-collapsed ->
    all-zero abstention; visibility scales STRUCTURE only."""
    import mechanisms.similarity_scoring.query_weighting as QW
    rel = {ch: 0.8 for ch in ("BOUNDARY", "COLOUR", "SURFACE",
                               "STRUCTURE")}
    cohort = [
        {"BOUNDARY": 2.0, "COLOUR": -1.5, "SURFACE": 1.0,
         "STRUCTURE": 0.5},
        {"BOUNDARY": 0.5, "COLOUR": -0.2, "SURFACE": 0.3,
         "STRUCTURE": 0.1},
    ]
    conf = QW.condition_confidence(rel, cohort_llrs=cohort)
    assert conf["COLOUR"] == 0.0                       # suppressed
    assert conf["BOUNDARY"] > conf["SURFACE"] > 0.0
    assert conf["STRUCTURE"] > 0.0
    dead = QW.condition_confidence(
        rel, cohort_llrs=[{ch: -1.0 for ch in rel}])
    assert all(v == 0.0 for v in dead.values())        # abstention
    vis = QW.condition_confidence(rel, visibility_fraction=0.4)
    assert abs(vis["STRUCTURE"] - 0.8 * 0.4) < 1e-12
    assert vis["COLOUR"] == 0.8


def test_decide_channel_scales_all_channels_and_guard():
    """L4/BK: per-channel scales for all 4 channels; an already-modulated
    channel is refused at scale 1.0; scales stay in [0.75, 1.25]."""
    import mechanisms.similarity_scoring.bounded_knobs as BK
    import mechanisms.similarity_scoring.variable_similarity as VS
    params = VS.active_params("v1")      # [Part 3] was "v2"; structure_gain 0.25
    conf = {"BOUNDARY": 0.9, "COLOUR": 0.2, "SURFACE": 0.8,
            "STRUCTURE": 0.7}
    dec = BK.decide_channel_scales(conf, params=params,
                                   already_modulated={"SURFACE"})
    assert set(dec) == {"BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"}
    assert dec["SURFACE"].scale == 1.0
    assert dec["SURFACE"].reason == "already_structure_modulated"
    for d in dec.values():
        assert 0.75 <= d.scale <= 1.25


def test_pipeline_unified_wiring_bypasses_knob(tmp_path):
    """L4 pipeline: unified mode passes the candidate's OWN weights +
    condition confidence + profile to match_pair, bypasses the legacy
    knob mutation, and leaves query weights untouched; legacy mode
    passes none of it."""
    from types import SimpleNamespace as NS
    import mechanisms.similarity_scoring.pipeline as PL
    import mechanisms.similarity_scoring.query_weighting as QW

    pm_q = NS(places=[NS(place_id="q%d" % i) for i in range(4)],
              readouts=_fake_readouts(), view_id="q")
    pm_g = NS(places=[NS(place_id="g%d" % i) for i in range(4)],
              readouts=_fake_readouts(), view_id="g")
    vg_q = NS(places=pm_q, channels=None)
    vg_g = NS(places=pm_g, channels=None)
    wts_a = {"BOUNDARY": 1.5, "COLOUR": 0.5, "SURFACE": 1.0,
             "STRUCTURE": 1.2}
    wts_b = {"BOUNDARY": 0.6, "COLOUR": 1.8, "SURFACE": 0.9,
             "STRUCTURE": 0.5}
    stored = [PL.StoredObject("objA", (vg_g,), channel_weights=wts_a),
              PL.StoredObject("objB", (vg_g,), channel_weights=wts_b)]

    import mechanisms.attention_memory.attention_wiring as AW
    orig_gate = AW.coarse_gate_with_circle
    orig_mp = PL.match_pair
    calls = []

    def fake_gate(qpm, cand_pms, circle=None, region=None, top_m=None):
        return [0, 1], [0.5, 0.4]

    _CHS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")

    def fake_mp(pm_a, pm_b, **kw):
        calls.append(kw)
        return {"scores": {"combined": 0.5,
                           "by_channel": {ch: 0.5 for ch in _CHS},
                           "fuse_channels": list(_CHS)},
                "motif_score": 0.0, "query_weights": None}

    class _Prof:
        #: [Build L / #7] single-pass: profile supplies pass-1 cohort
        #: LLRs (channel_llr) and empty curves/combo here, so the
        #: unified sum is 0 and combined == sigmoid(0) == 0.5.
        channels = {}
        combo_weights = {}

        @staticmethod
        def channel_llr(ch, x):
            return 0.0

    try:
        AW.coarse_gate_with_circle = fake_gate
        PL.match_pair = fake_mp
        cfg = PL.PipelineConfig(unified_fusion=True, llr_profile=_Prof(),
                                query_weighting=True)
        out = PL.run_query(vg_q, stored, cfg)
    finally:
        AW.coarse_gate_with_circle = orig_gate
        PL.match_pair = orig_mp
    #: [Build L / #7] SINGLE pass-1 match_pair per candidate: unified
    #: kwargs are NOT forwarded (cohort/confidence computed in
    #: pipeline from pass-1 terms; candidate prior enters the
    #: pipeline-side unified sum, not the correspondence call).
    assert len(calls) == 2
    assert calls[0]["unified_fusion"] is False
    assert calls[0].get("model_channel_weights") is None
    assert calls[0].get("condition_confidence") is None
    assert calls[0]["llr_profile"] is not None
    st2 = [s for s in out["stages"]
           if s["stage"] == "query_weighting_bounded_knobs"][0]
    assert st2["unified_fusion"] is True and st2["knob_bypassed"] is True
    assert set(st2["condition_confidence"]) == {
        "BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"}
    assert st2["cohort_n"] == 2
    assert all(v["combined"] == 0.5 for v in out["views"])
    # legacy contrast: no unified kwargs content
    calls.clear()
    try:
        AW.coarse_gate_with_circle = fake_gate
        PL.match_pair = fake_mp
        out_l = PL.run_query(vg_q, stored,
                             PL.PipelineConfig(unified_fusion=False))
    finally:
        AW.coarse_gate_with_circle = orig_gate
        PL.match_pair = orig_mp
    assert calls[0]["unified_fusion"] is False
    assert calls[0]["model_channel_weights"] is None
    st2l = [s for s in out_l["stages"]
            if s["stage"] == "query_weighting_bounded_knobs"][0]
    assert "knob_bypassed" not in st2l
