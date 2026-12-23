"""Build L tests (Part A audit fixes).

#1/#15/#16 verify3d: exact planar +-tilt candidates, depth-order twin
selection, finiteness rejection, analytic-only RANSAC scoring.
#2/#3a/#9/#17 correspondence: finite diag_out, abstained-COLOUR
exclusion from feature_mse, unified skips *coverage and legacy
post-sigmoid modifiers, warp diags on final pairs.
#3b variable_similarity: COLOUR v2 metadata slots [6, 7] masked in
_eval_mse and zeroed by the fitter (v1 bit-identical).
#4 calibration: bounded L-BFGS-B combo fit (no post-clip inflation).
#5/#10/#18 query_weighting + bounded_knobs finite guards and the
COLOUR reliability <2-valid guard.
#6/#7 pipeline: mean_normalize default True; single-pass
run_query(unified_fusion=True) forwarding condition_mode with
pass-1 cohort LLRs.
#13 hygiene: chain_formation Any import, ring-cache link_order key.
"""
import math
import typing
from types import SimpleNamespace as NS

import numpy as np
import pytest

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")


# ---------------------------------------------------------------- verify3d
def _rand_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _pose_dist(p, q):
    return float(np.linalg.norm(np.asarray(p.R) - np.asarray(q.R))
                 + np.linalg.norm(np.asarray(p.t) - np.asarray(q.t)))


def _project(R, t, s, X):
    return s * (X @ R.T)[:, :2] + np.asarray(t, dtype=float)


def test_verify3d_planar_z0_recovers_and_depth_disambiguates():
    from matching.m70 import verify3d as V
    rng = np.random.default_rng(7)
    # planar z=0 cloud (the wide_delta90 single-view enrollment shape)
    X = np.column_stack([rng.uniform(-40, 40, 18),
                         rng.uniform(-30, 30, 18), np.zeros(18)])
    R_true = _rand_rotation(rng)
    t_true, s = (12.0, -4.0), 1.1
    x = _project(R_true, t_true, s, X)
    pose_true = V.OrthographicPose(
        R=tuple(map(tuple, R_true)), t=t_true, scale=s)
    # both twins project identically on a planar cloud...
    twin = V.flipped_pose(pose_true)
    assert np.max(np.abs(_project(np.asarray(twin.R), twin.t, twin.scale, X)
                         - x)) < 1e-9
    # ...so depth-order edges (from the true pose) must select it
    by_id = {"p%02d" % i: tuple(X[i]) for i in range(18)}
    adj = [("p%02d" % i, "p%02d" % (i + 1)) for i in range(17)]
    edges = V.cloud_depth_order_edges(by_id, adj, pose=pose_true)
    assert edges
    pose = V.estimate_orthographic_pose(X, x, scale=s,
                                        depth_order_edges=edges,
                                        points_by_id=by_id)
    assert abs(pose.det - 1.0) < 1e-9
    assert _pose_dist(pose, pose_true) < 1e-6
    assert V.depth_order_agreement(pose, by_id, edges) == (len(edges),
                                                           len(edges))
    # without edges the projection is still exact (either twin)
    pose0 = V.estimate_orthographic_pose(X, x, scale=s)
    assert np.max(np.abs(_project(np.asarray(pose0.R), pose0.t,
                                  pose0.scale, X) - x)) < 1e-8


def test_verify3d_tilted_arbitrary_plane_recovers():
    from matching.m70 import verify3d as V
    rng = np.random.default_rng(11)
    # plane through (10, -5, 20) with diagonal normal -- NOT z=0, NOT
    # through the origin: the old axis-aligned code path could not
    # represent this cloud's pose exactly.
    p0 = np.array([10.0, -5.0, 20.0])
    n = np.array([1.0, 2.0, 3.0])
    n = n / np.linalg.norm(n)
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    uv = rng.uniform(-30, 30, (16, 2))
    X = p0 + uv[:, :1] * e1 + uv[:, 1:] * e2
    R_true = _rand_rotation(rng)
    t_true, s = (-6.0, 9.0), 1.2
    x = _project(R_true, t_true, s, X)
    pose_true = V.OrthographicPose(
        R=tuple(map(tuple, R_true)), t=t_true, scale=s)
    by_id = {"q%02d" % i: tuple(X[i]) for i in range(16)}
    adj = [("q%02d" % i, "q%02d" % (i + 1)) for i in range(15)]
    edges = V.cloud_depth_order_edges(by_id, adj, pose=pose_true)
    pose = V.estimate_orthographic_pose(X, x, scale=s,
                                        depth_order_edges=edges,
                                        points_by_id=by_id)
    assert abs(pose.det - 1.0) < 1e-9
    assert _pose_dist(pose, pose_true) < 1e-6
    assert V.depth_order_agreement(pose, by_id, edges) == (len(edges),
                                                           len(edges))
    # verify_cloud end-to-end accepts with full depth agreement
    corr = {pid: tuple(x[i]) for i, pid in enumerate(by_id)}
    res = V.verify_cloud(by_id, corr, scale=s,
                         depth_order_edges=tuple(edges))
    assert res.accepted
    assert res.depth_order == (len(edges), len(edges))


def test_verify3d_rejects_nonfinite_cloud():
    from matching.m70 import verify3d as V
    cloud = {"a": (0.0, 0.0, 0.0), "b": (1.0, 0.0, float("nan")),
             "c": (0.0, 1.0, 0.0), "d": (1.0, 1.0, 0.0),
             "e": (2.0, 1.0, 0.0)}
    corr = {"a": (0.0, 0.0), "c": (0.0, 1.0), "d": (1.0, 1.0),
            "e": (2.0, 1.0)}
    with pytest.raises(ValueError, match="finite"):
        V.verify_cloud(cloud, corr, scale=1.0)
    cloud["b"] = (1.0, 0.0, float("inf"))
    with pytest.raises(ValueError, match="finite"):
        V.verify_cloud(cloud, corr, scale=1.0)


# ------------------------------------------------- correspondence fixtures
def _score_fixture(abstain_b0=False):
    """K-style _score fixture: 4 pairs, COLOUR width 8 (v2)."""
    from matching.m70 import calibration as CAL

    curves = {ch: CAL.fit_channel_llr(
        [0.1 + 0.05 * i for i in range(10)] + [0.6 + 0.04 * i
                                               for i in range(10)],
        [False] * 10 + [True] * 10,
        ["o%d" % i for i in range(10)] * 2,
        ["o%d" % i for i in range(10)] * 2, ch, smooth=True)
        for ch in CHANNELS}
    n = 4
    dims = {"BOUNDARY": 17, "COLOUR": 8, "SURFACE": 10, "STRUCTURE": 24}
    rng = np.random.default_rng(3)
    za = {ch: rng.normal(size=(n, d)) for ch, d in dims.items()}
    zb = {ch: za[ch] + rng.normal(0, 0.3, size=(n, d))
          for ch, d in dims.items()}

    def ro_list(abstain_first):
        out = []
        for k in range(n):
            col = np.zeros(8)
            col[6] = 0.1
            if abstain_first and k == 0:
                col[7] = 1.0
            out.append(NS(colour=col))
        return out

    places_a = [NS(anchor=(10.0 * i, 5.0 * i), place_id="a%d" % i,
                   figure_weight=1.0) for i in range(n)]
    places_b = [NS(anchor=(10.0 * i + 1.0, 5.0 * i), place_id="b%d" % i,
                   figure_weight=1.0) for i in range(n)]
    pm_a = NS(readouts=ro_list(False), places=places_a, extent=100.0,
              place_ids=[p.place_id for p in places_a])
    pm_b = NS(readouts=ro_list(abstain_b0), places=places_b, extent=100.0,
              place_ids=[p.place_id for p in places_b])
    pairs = [(i, i) for i in range(n)]
    return curves, za, zb, pm_a, pm_b, pairs


def test_score_diagnostics_exclude_abstained_colour_pairs():
    """#3a: an abstained COLOUR pair (placeholder far away) must not
    inject (1/0.05)^2 = 400 spikes into feature_mse["COLOUR"]."""
    from matching.m70 import correspondence as COR
    curves, za, zb, pm_a, pm_b, pairs = _score_fixture(abstain_b0=True)
    # abstained pair's b-side chromatic values are wildly displaced
    zb["COLOUR"][0, :6] += 20.0
    zb["COLOUR"][0, 7] = 1.0
    za["COLOUR"][:, 7] = 0.0
    out = COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                     diagnostics=True, unified_fusion=True,
                     channel_curves=curves,
                     combo_weights={ch: 1.0 for ch in CHANNELS},
                     model_prior={ch: 1.0 for ch in CHANNELS},
                     condition_confidence={ch: 0.6 for ch in CHANNELS})
    mse_col = out["feature_mse"]["COLOUR"]
    assert all(math.isfinite(v) for v in mse_col)
    assert max(mse_col) < 5.0            # the 400-spike is gone
    assert len(out["feature_mse_pairs"]["COLOUR"]) == 3   # pair 0 excluded
    # other channels keep all 4 pairs
    assert len(out["feature_mse_pairs"]["BOUNDARY"]) == 4


def test_unified_skips_coverage_multiply_and_modifiers():
    """#9/#17: under unified_fusion, *coverage is never applied (even
    with no coverage curve) and the legacy struct-floor / motif
    post-sigmoid modifiers are bypassed."""
    from matching.m70 import correspondence as COR
    curves, za, zb, pm_a, pm_b, pairs = _score_fixture()
    kw = dict(channel_curves=curves,
              combo_weights={ch: 1.0 for ch in CHANNELS},
              model_prior={ch: 1.0 for ch in CHANNELS},
              condition_confidence={ch: 0.6 for ch in CHANNELS})

    pairs3 = pairs[:3]   # 3 of 4 places matched -> coverage < 1

    def run(**over):
        k = dict(kw)
        k.update(over)
        return COR._score(pairs3, za, zb, pm_a, pm_b, None, None, **k)

    out_u = run(unified_fusion=True, coverage_mode="multiply",
                coverage_llr=None)
    out_s = run(unified_fusion=False, coverage_mode="separate",
                coverage_llr=None)
    out_m = run(unified_fusion=False, coverage_mode="multiply",
                coverage_llr=None)
    # unified by_channel == unmultiplied (separate-mode) by_channel
    for ch in CHANNELS:
        assert out_u["by_channel"][ch] == pytest.approx(
            out_s["by_channel"][ch], abs=1e-12)
    # legacy multiply really does scale by coverage (< 1 here) --
    # proving the skip above is a real behavioural change, not a no-op
    assert out_m["coverage"] < 0.999
    assert out_m["by_channel"]["BOUNDARY"] < out_u["by_channel"]["BOUNDARY"]
    # struct floor + motif cannot move the unified combined
    base = out_u["combined"]
    assert run(unified_fusion=True, use_struct_floor=True)["combined"] \
        == base
    assert run(unified_fusion=True, motif_score=0.95,
               motif_weight=0.5)["combined"] == base


def test_pose_known_diag_out_finite_and_efficient():
    """#2: pose-known matching reports finite diag values (no NaNs
    from empty assignment rows) and positive assignment efficiency."""
    from matching.m70 import correspondence as COR
    from matching.m70 import contracts as C
    from matching.m70.calibration import (
        COVERAGE_CHANNEL, COVERAGE_RELATION, DUSTBIN_CHANNEL,
        DUSTBIN_RELATION, LLRCurve)

    def placemap(view, anchors, vals_list):
        places, reads = [], []
        for k, ((x, y), vals) in enumerate(zip(anchors, vals_list)):
            pid = "%s:p%03d" % (view, k)
            places.append(C.Place(
                place_id=pid, view_id=view, object_id="o/x",
                landmark="sample", anchor=(float(x), float(y)),
                centroid=(50.0, 50.0), extent=100.0, frame_angle=0.0,
                r_norm=0.1, theta=0.0, curvature_norm=0.0,
                n_rings=3, n_sectors=8))
            reads.append(C.PlaceReadouts(
                place_id=pid, boundary=tuple(vals[0]),
                colour=tuple(vals[1]), surface=tuple(vals[2]),
                structure=tuple(vals[3])))
        return C.PlaceMap(view_id=view, object_id="o/x",
                          centroid=(50.0, 50.0), extent=100.0,
                          support_radius=26.0, places=tuple(places),
                          readouts=tuple(reads))

    anchors = [(25.0 + 11.0 * (k % 6), 30.0 + 13.0 * (k // 6))
               for k in range(18)]
    va, vb = [], []
    for k in range(18):
        rng = np.random.default_rng(100 + k)
        va.append((tuple(rng.normal(0, 0.05, 17)),
                   tuple(rng.normal(0, 0.5, 6)) + (0.1, 0.0),
                   tuple(rng.normal(0, 0.05, 10)),
                   tuple(rng.normal(0, 0.05, 24))))
        vb.append(va[-1])   # identical mates -> clean assignment
    pm_a = placemap("qa:000-000", anchors, va)
    pm_b = placemap("cb:000-000", anchors, vb)
    edges = (0.0, 0.15, 0.30, 0.45, 0.60, 1.0)
    support = (50,) * 5
    prof = {"coverage": LLRCurve(
                channel=COVERAGE_CHANNEL, relation=COVERAGE_RELATION,
                edges=edges, llr=(-0.5, -0.1, 0.2, 0.8, 1.5),
                support=support, chance=0.0),
            "dustbin": LLRCurve(
                channel=DUSTBIN_CHANNEL, relation=DUSTBIN_RELATION,
                edges=edges, llr=(-1.5, -0.6, 0.3, 1.2, 2.0),
                support=support, chance=0.0)}
    res = COR.match_pair(pm_a, pm_b, llr_profile=prof,
                         pose_known_views=("000-000", "000-000"))
    # every numeric diag surfaced in the result is finite
    for key in ("assignment_efficiency", "warp_median_disp_px",
                "warp_max_disp_px", "warp_median_residual_px",
                "warp_median_global_residual_px", "in_gate_frac"):
        if key in res:
            assert math.isfinite(float(res[key])), key
    assert res["assignment_efficiency"] > 0.0
    assert all(math.isfinite(float(v)) for v in
               (res.get("scores") or {}).get("by_channel", {}).values())


# ------------------------------------------------------ variable similarity
def test_vsim_colour_v2_masks_metadata_slots():
    """#3b: _eval_mse masks [6, 7] for COLOUR v2 only; v1 unchanged."""
    from matching.m70 import variable_similarity as VS
    p2 = VS.default_params("v2")
    mse_clean = np.zeros(8)
    mse_dirty = np.zeros(8)
    mse_dirty[6] = 25.0
    mse_dirty[7] = 400.0
    assert VS._eval_mse(mse_clean, p2, "COLOUR") == \
        VS._eval_mse(mse_dirty, p2, "COLOUR")
    # chromatic displacement still moves the score
    mse_chrom = np.zeros(8)
    mse_chrom[0] = 9.0
    assert VS._eval_mse(mse_chrom, p2, "COLOUR") < \
        VS._eval_mse(mse_clean, p2, "COLOUR")
    # other channels unaffected by the mask
    p2b = p2
    assert VS._eval_mse(np.array([0.0] * 17), p2b, "BOUNDARY") == 1.0
    # v1 (COLOUR width 57): no masking concept -- every slot counts,
    # so displacing the LAST slot still moves the score (in v2 it
    # would not).
    p1 = VS.default_params("v1")
    mse1 = np.zeros(57)
    mse1[-1] = 5.0
    assert VS._eval_mse(mse1, p1, "COLOUR") < \
        VS._eval_mse(np.zeros(57), p1, "COLOUR")


def test_vsim_fit_zeroes_colour_metadata_slots():
    """#3b: the fitter zeroes w[6:8] for COLOUR v2 (length stays 8)."""
    from matching.m70 import variable_similarity as VS
    rng = np.random.default_rng(5)
    n_pos, n_neg = 120, 240
    X = rng.normal(0.5, 0.2, (n_pos + n_neg, 59))
    X[:n_pos] += 0.35        # positives more similar everywhere
    labels = [True] * n_pos + [False] * n_neg
    objects = ["o%02d" % (i % 24) for i in range(n_pos + n_neg)]
    params = VS.fit_variable_similarity(
        X, labels, objects, higher_is_more_similar=True,
        descriptor_version="v2")
    w = np.asarray(params.weights["COLOUR"], dtype=float)
    assert w.shape == (8,)
    assert w[6] == 0.0 and w[7] == 0.0
    assert np.all(w[:6] > 0)


# ---------------------------------------------------------------- combo fit
def test_fit_combo_weights_bounded_lbfgsb():
    """#4: steep collinear +-3 LLRs converge under bounds during the
    fit -- weights in [0, cap], interior optimum (no post-clip slam),
    and strictly better summed NLL than uniform. """
    from matching.m70 import calibration as CAL
    rng = np.random.default_rng(2)
    base = np.concatenate([np.full(60, 3.0), np.full(60, -3.0)])
    X = np.repeat(base[:, None], 4, axis=1) + rng.normal(0, 0.4, (120, 4))
    y = np.array([True] * 60 + [False] * 60)
    w = CAL.fit_combo_weights(X, y, ridge=1.0)
    assert set(w) == set(CHANNELS)
    assert all(0.0 <= w[ch] <= CAL.COMBO_WEIGHT_MAX for ch in CHANNELS)
    assert all(math.isfinite(w[ch]) for ch in CHANNELS)
    # interior optimum: NOT every weight pinned at the cap (the old
    # Newton+post-clip failure mode on steep separable data)
    assert any(w[ch] < CAL.COMBO_WEIGHT_MAX - 1e-6 for ch in CHANNELS)
    assert sum(w.values()) > 0.5
    # NLL beats the all-zero (intercept-only-ish) uniform baseline
    def nll(weights):
        z = X @ np.array([weights[ch] for ch in CHANNELS])
        return float(np.sum(np.logaddexp(0, z) - y * z))
    assert nll(w) < nll({ch: 0.0 for ch in CHANNELS})
    assert nll(w) < nll({ch: 0.25 for ch in CHANNELS})


# ------------------------------------------------------------- query weights
def _pm_with_readouts(colours, chromatic_var=False):
    """PlaceMap-double with n>=4 readouts; colour rows as given."""
    n = len(colours)
    readouts = []
    for k in range(n):
        rng = np.random.default_rng(50 + k)
        col = np.asarray(colours[k], dtype=float).copy()
        if chromatic_var:
            col[:6] += rng.normal(0, 2.0, 6)
        readouts.append(NS(
            boundary=tuple(rng.normal(0, 1.0, 17)),
            colour=tuple(col),
            surface=tuple(rng.normal(0, 1.0, 10)),
            structure=tuple(rng.normal(0, 1.0, 24))))
    places = [NS(place_id="p%d" % k, figure_weight=1.0) for k in range(n)]
    return NS(places=places, readouts=readouts)


def test_query_self_weights_colour_view_guard():
    """#5: <2 measured Places -> rel["COLOUR"] == 0.0 exactly; conf
    slot [6] dispersion never counts as colour reliability."""
    from matching.m70 import query_weighting as QW
    base = np.array([10.0, 20.0, 30.0, 5.0, 15.0, 25.0, 0.8, 0.0])
    # 0 valid (all abstained with dispersed placeholders)
    cols = []
    for k in range(6):
        c = base.copy()
        c[:6] += 30.0 * k
        c[7] = 1.0
        cols.append(c)
    qw = QW.query_self_weights(_pm_with_readouts(cols))
    assert qw.reliability["COLOUR"] == 0.0
    # exactly 1 valid
    cols[0][7] = 0.0
    qw = QW.query_self_weights(_pm_with_readouts(cols))
    assert qw.reliability["COLOUR"] == 0.0
    # >=2 valid, chromatic identical, only conf slot varies -> 0.0
    cols = []
    for k in range(6):
        c = base.copy()
        c[6] = 0.1 * k
        cols.append(c)
    qw = QW.query_self_weights(_pm_with_readouts(cols))
    # chromatic stds are zero up to float noise (~1e-16); the conf
    # slot's real dispersion contributes NOTHING
    assert qw.reliability["COLOUR"] < 1e-12
    # chromatic dispersion present -> positive reliability
    qw = QW.query_self_weights(_pm_with_readouts(cols,
                                                 chromatic_var=True))
    assert qw.reliability["COLOUR"] > 0.0


def test_condition_confidence_finite_guards():
    """#10: NaN knob scales are ignored; NaN visibility clamps to 0."""
    from matching.m70 import query_weighting as QW
    rel = {ch: 0.5 for ch in CHANNELS}
    clean = QW.condition_confidence(
        rel, knob_scales={"COLOUR": float("nan"), "BOUNDARY": 0.5},
        mode="cohort")
    ref = QW.condition_confidence(
        rel, knob_scales={"BOUNDARY": 0.5}, mode="cohort")
    assert clean == ref
    assert all(math.isfinite(v) for v in clean.values())
    dirty = QW.condition_confidence(rel, visibility_fraction=float("nan"))
    assert dirty["STRUCTURE"] == 0.0
    ok = QW.condition_confidence(rel, visibility_fraction=0.25)
    assert ok["STRUCTURE"] == pytest.approx(rel["STRUCTURE"] * 0.25)


def test_decide_channel_scales_finite_filter():
    """#18: NaN confidences are missing before the secondary max()."""
    from matching.m70 import bounded_knobs as BK
    conf = {"BOUNDARY": 0.9, "COLOUR": float("nan"),
            "SURFACE": 0.2, "STRUCTURE": float("inf")}
    out = BK.decide_channel_scales(conf, gain=0.1)
    assert set(out) == set(CHANNELS)
    assert all(math.isfinite(float(d.scale)) for d in out.values())


# ----------------------------------------------------------------- pipeline
def _channel_scores(profile, n, seed, sigma=0.15):
    rng = np.random.default_rng(seed)
    return [{ch: float(np.clip(rng.normal(mu, sigma), 0, 1))
             for ch, mu in profile.items()} for _ in range(n)]


def test_fit_channel_weights_default_mean_normalized():
    """#6: mean_normalize=True is the DEFAULT (bounded mean-1.0);
    explicit False reproduces the legacy raw behaviour."""
    from matching.m70 import pipeline as PL
    pos = _channel_scores({ch: 0.85 for ch in CHANNELS}, 40, 30)
    neg = _channel_scores({"BOUNDARY": 0.67, "COLOUR": 0.79,
                           "SURFACE": 0.79, "STRUCTURE": 0.79}, 40, 31)
    w_def = PL.fit_channel_weights_from_scores(pos, neg)
    w_leg = PL.fit_channel_weights_from_scores(pos, neg,
                                               mean_normalize=False)
    assert abs(float(np.mean(list(w_def.values()))) - 1.0) < 0.02
    assert all(PL.ENROLL_WEIGHT_MIN <= v <= PL.ENROLL_WEIGHT_MAX
               for v in w_def.values())
    assert abs(float(np.mean(list(w_leg.values()))) - 1.0) > 0.02


def test_run_query_single_pass_unified():
    """#7: one match_pair per candidate; condition_mode forwarded;
    cohort from pass-1 by_channel; combined == sigmoid of the single
    unified sum over pass-1 terms (strict non-stacking)."""
    from matching.m70 import pipeline as PL
    import matching.m70.attention_wiring as AW

    class _Curve:
        @staticmethod
        def score(x):
            return 2.0 * float(x) - 1.0

    class _Prof:
        channels = {ch: _Curve() for ch in CHANNELS}
        combo_weights = {ch: 1.0 for ch in CHANNELS}

        @staticmethod
        def channel_llr(ch, x):
            return 2.0 * float(x) - 1.0

    def fake_readouts(n=6):
        rng = np.random.default_rng(0)
        dims = {"boundary": 17, "colour": 8, "surface": 10,
                "structure": 24}
        return [NS(**{k: tuple(rng.normal(size=d))
                      for k, d in dims.items()}) for _ in range(n)]

    pm_q = NS(places=[NS(place_id="q%d" % i, figure_weight=1.0)
                      for i in range(6)],
              readouts=fake_readouts(), view_id="q")
    for r in pm_q.readouts:
        c = np.asarray(r.colour, dtype=float)
        c[7] = 0.0
        r.colour = tuple(c)
    vg_q = NS(places=pm_q, channels=None)
    stored = []
    by_view = {}
    for tag, wts, v in (("objA", {"BOUNDARY": 1.5, "COLOUR": 0.5,
                                  "SURFACE": 1.0, "STRUCTURE": 1.2}, 0.8),
                        ("objB", {"BOUNDARY": 0.6, "COLOUR": 1.8,
                                  "SURFACE": 0.9, "STRUCTURE": 0.5}, 0.3)):
        pm_g = NS(places=[NS(place_id="g%d" % i, figure_weight=1.0)
                          for i in range(6)],
                  readouts=fake_readouts(), view_id=tag)
        vg_g = NS(places=pm_g, channels=None)
        stored.append(PL.StoredObject(tag, (vg_g,), channel_weights=wts))
        by_view[tag] = (wts, v)

    calls = []

    def fake_mp(pm_a, pm_b, **kw):
        calls.append((pm_b.view_id, kw))
        v = by_view[pm_b.view_id][1]
        return {"scores": {"combined": 0.5,
                           "by_channel": {ch: v for ch in CHANNELS},
                           "fuse_channels": list(CHANNELS)},
                "motif_score": 0.0, "query_weights": None}

    def fake_gate(qpm, cand_pms, circle=None, region=None, top_m=None):
        return [0, 1], [0.5, 0.4]

    orig_gate, orig_mp = AW.coarse_gate_with_circle, PL.match_pair
    try:
        AW.coarse_gate_with_circle = fake_gate
        PL.match_pair = fake_mp
        cfg = PL.PipelineConfig(unified_fusion=True, llr_profile=_Prof(),
                                query_weighting=True,
                                condition_mode="reliability_only")
        out = PL.run_query(vg_q, stored, cfg)
    finally:
        AW.coarse_gate_with_circle = orig_gate
        PL.match_pair = orig_mp
    # exactly one call per candidate, pass-1 form
    assert [c[0] for c in calls] == ["objA", "objB"]
    assert all(c[1].get("unified_fusion") in (False, None) for c in calls)
    assert all(c[1].get("condition_confidence") is None for c in calls)
    st = [s for s in out["stages"]
          if s["stage"] == "query_weighting_bounded_knobs"][0]
    assert st["condition_mode"] == "reliability_only"
    assert st["cohort_n"] == 2
    conf = st["condition_confidence"]
    for view in out["views"]:
        wts, v = by_view[view["object_id"]]
        expect_sum = sum(wts[ch] * conf[ch] * (2.0 * v - 1.0)
                         for ch in CHANNELS)
        expect = 1.0 / (1.0 + math.exp(-expect_sum))
        assert view["combined"] == pytest.approx(expect, abs=1e-12)


# ------------------------------------------------------------------- hygiene
def test_chain_formation_type_hints_resolve():
    """#19: _chain_endstop_keep annotations resolve (Any imported)."""
    from perception.chain_formation import _chain_endstop_keep
    hints = typing.get_type_hints(_chain_endstop_keep)
    assert hints  # non-empty and no NameError


def test_ring_order_cache_keys_link_order():
    """#13: geometry-only and link-order traversals of identical
    geometry must not cross-serve from the memo cache."""
    from perception.chain_polylines import _RING_ORDER_CACHE, \
        order_ring_positions
    pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    _RING_ORDER_CACHE.clear()
    geom = order_ring_positions(pts)
    link = order_ring_positions(pts, link_order=[0, 3, 2, 1])
    assert link == [0, 3, 2, 1]
    assert order_ring_positions(pts) == geom
    assert order_ring_positions(pts, link_order=[0, 3, 2, 1]) == link
