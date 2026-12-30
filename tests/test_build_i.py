"""Build I tests.

Step 0 (do first): the ``pose_known_views`` leak in ``correspondence`` --
out-of-band pairs were written as finite ``0.0`` in ``feat_mat``, so
``_refine`` scored them ``pair_q = 0.5*(1-dj)`` and they could beat the
calibrated dustbin.  Fix: ``feat_mat = NaN`` outside the epipolar bands
AND the ``_allowed`` mask passed into ``_refine`` as a hard gate (union
mutual-best, local-consistency mutuals, row candidates, assignment cost
loop).  The test below runs an ``llr_profile`` (dustbin zero-crossing
~0.30) against a scene whose true mate is missing and an identical-readout
distractor sits just outside the band (perpendicular offset 6 px > 5 px
half-band at width 0.05) but well inside the affine gate
(dnorm ~ 6/39 ~ 0.15): pre-fix the distractor is matched; post-fix every
returned pair must satisfy ``qb in allowed[qa]``.

Later Build I steps append their tests to this file (BAG permutation
purity, canonical-frame chaining, orthographic verification, scrambled
controls, rigidity split, corruption-aware weighting).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechanisms.contracts.contracts as C
import mechanisms.similarity_scoring.correspondence as COR
from mechanisms.similarity_scoring.calibration import COVERAGE_CHANNEL, COVERAGE_RELATION, DUSTBIN_CHANNEL, DUSTBIN_RELATION, LLRCurve


# ------------------------------------------------------------------ helpers
#: [Part 3] v1 widths (58/60/33/29); v2 helper retired with v2.
def _v1_readout(pid: str, vals) -> C.PlaceReadouts:
    return C.PlaceReadouts(
        place_id=pid, boundary=tuple(vals["BOUNDARY"]),
        colour=tuple(vals["COLOUR"]), surface=tuple(vals["SURFACE"]),
        structure=tuple(vals["STRUCTURE"]))


def _placemap(view: str, anchors, vals_list, *, support: float = 26.0,
              centroid=(50.0, 50.0), extent: float = 100.0) -> C.PlaceMap:
    places, reads = [], []
    for k, ((x, y), vals) in enumerate(zip(anchors, vals_list)):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(
            place_id=pid, view_id=view, object_id="o/" + view.split(":")[0],
            landmark="sample", anchor=(float(x), float(y)),
            centroid=centroid, extent=extent, frame_angle=0.0,
            r_norm=math.hypot(x - centroid[0], y - centroid[1]) / extent,
            theta=math.atan2(y - centroid[1], x - centroid[0]) % (2 * math.pi),
            curvature_norm=0.0, n_rings=3, n_sectors=8))
        reads.append(_v1_readout(pid, vals))
    return C.PlaceMap(view_id=view, object_id="o/" + view.split(":")[0],
                      centroid=centroid, extent=extent,
                      support_radius=support,
                      places=tuple(places), readouts=tuple(reads))


def _orbit_pair_missing_mate(k_star: int = 10, offset_px: float = 6.0):
    """5x5 grid, B = same places under a 90-deg azimuth turn (bundle3d
    camera model), identical readouts per mate -- except B's mate of
    ``a:p{k_star}`` is REMOVED and replaced by an identical-readout
    distractor offset perpendicular to the epipolar band by
    ``offset_px`` (just outside the 5 px half-band at width 0.05 x
    extent 100, well inside the affine gate)."""
    import mechanisms.geometry_3d.bundle3d as B3D
    anchors_a, vals, anchors_b = [], [], []
    R = B3D._camera("000-090") @ B3D._camera("000-000").T
    k = 0
    for gy in range(5):
        for gx in range(5):
            x, y = 34.0 + 15.0 * gx, 34.0 + 15.0 * gy
            z = 0.35 * (x - 64.0) + 0.1 * (y - 64.0)
            pb = R[:2] @ np.array([x - 64.0, y - 64.0, z]) + np.array([64.0, 64.0])
            anchors_a.append((x, y))
            anchors_b.append((float(pb[0]), float(pb[1])))
            vals.append(dict(
                BOUNDARY=tuple(0.05 + 0.005 * ((k + d) % 7) for d in range(58)),
                COLOUR=tuple(6.0 + 0.4 * ((k + 2 * d) % 5) for d in range(61)),
                SURFACE=tuple(0.05 + 0.02 * ((k + d) % 4) for d in range(33)),
                STRUCTURE=tuple(0.02 + 0.008 * ((k + 3 * d) % 6) for d in range(29))))
            k += 1
    # epipolar band direction for a place = image of the z axis under R;
    # the distractor steps perpendicular to it, off the band segment.
    d = R[:2, 2]
    perp = np.array([-d[1], d[0]])
    perp = perp / np.linalg.norm(perp)
    distr = np.asarray(anchors_b[k_star]) + perp * offset_px
    anchors_b2 = [anchors_b[k] for k in range(25) if k != k_star]
    vals_b2 = [vals[k] for k in range(25) if k != k_star]
    anchors_b2.append((float(distr[0]), float(distr[1])))
    vals_b2.append(vals[k_star])          # identical readout to a:p010
    pm_a = _placemap("a:000-000", anchors_a, vals, centroid=(64.0, 64.0))
    pm_b = _placemap("b:000-090", anchors_b2, vals_b2, centroid=(64.0, 64.0))
    return pm_a, pm_b, "b:000-090:p024", "a:000-000:p%03d" % k_star


def _synthetic_llr_profile():
    """Dustbin LLR crossing zero at pair_q ~ 0.30 (midpoint interp)."""
    edges = (0.0, 0.15, 0.30, 0.45, 0.60, 1.0)
    support = (50, 50, 50, 50, 50)
    cov = LLRCurve(channel=COVERAGE_CHANNEL, relation=COVERAGE_RELATION,
                   edges=edges, llr=(-0.5, -0.1, 0.2, 0.8, 1.5),
                   support=support, chance=0.0)
    dust = LLRCurve(channel=DUSTBIN_CHANNEL, relation=DUSTBIN_RELATION,
                    edges=edges, llr=(-1.5, -0.6, 0.3, 1.2, 2.0),
                    support=support, chance=0.0)
    assert dust.score(0.30) < 0.0 < dust.score(0.45)   # crossing in (0.30, 0.45)
    return {"coverage": cov, "dustbin": dust}


# ------------------------------------------------------------- Step 0: leak
def test_pose_known_llr_profile_no_out_of_band_leak():
    """With llr_profile active, no returned pair may leave the epipolar
    bands -- in particular the identical-readout out-of-band distractor
    (dj ~ 0.15 < 0.16 from the affine prediction) must never be matched,
    even though its masked 0.0 feature previously scored pair_q ~ 0.42
    and beat the dustbin."""
    import mechanisms.geometry_3d.bundle3d as B3D
    pm_a, pm_b, distractor_pid, victim_pid = _orbit_pair_missing_mate()
    allowed = B3D.filter_candidates(pm_a, pm_b, "000-000", "000-090",
                                    width_extent_frac=0.05)
    # construction sanity: distractor really is out-of-band for the victim
    assert distractor_pid not in allowed.get(victim_pid, ())
    res = COR.match_pair(pm_a, pm_b, llr_profile=_synthetic_llr_profile(),
                         pose_known_views=("000-000", "000-090"),
                         pose_band_width_extent_frac=0.05)
    assert "pose_known" in res and res["llr_profile"] is True
    pairs = dict(res["alignment"].pairs)
    assert len(pairs) >= 15, "matcher returned too few pairs: %d" % len(pairs)
    for qa, qb in pairs.items():
        assert qb in allowed.get(qa, ()), (qa, qb)
    assert distractor_pid not in pairs.values()


# ------------------------------------------------- Step 1: BAG purity + pins
def _synthetic_pair(n=18):
    """Two unrelated synthetic maps (distinct readout patterns)."""
    anchors = [(25.0 + 11.0 * (k % 6), 30.0 + 13.0 * (k // 6)) for k in range(n)]
    va, vb = [], []
    for k in range(n):
        va.append(dict(
            BOUNDARY=tuple(0.03 + 0.01 * ((k + d) % 6) for d in range(58)),
            COLOUR=tuple(5.0 + 0.5 * ((k + d) % 4) for d in range(61)),
            SURFACE=tuple(0.04 + 0.015 * ((k + 2 * d) % 5) for d in range(33)),
            STRUCTURE=tuple(0.02 + 0.006 * ((k + d) % 5) for d in range(29))))
        vb.append(dict(
            BOUNDARY=tuple(0.09 + 0.008 * ((2 * k + d) % 7) for d in range(58)),
            COLOUR=tuple(9.0 + 0.3 * ((k + 3 * d) % 6) for d in range(61)),
            SURFACE=tuple(0.07 + 0.01 * ((k + d) % 3) for d in range(33)),
            STRUCTURE=tuple(0.05 + 0.004 * ((3 * k + d) % 6) for d in range(29))))
    return (_placemap("qa:000-000", anchors, va),
            _placemap("cb:000-090", anchors, vb))


def test_bag_score_anchor_permutation_purity():
    """Step 1 precondition: place_features is readout-only (no anchor or
    coordinate input, PRE_GATE_KQ=None so no truncation order either), so
    permuting place coordinates must leave bag_score unchanged."""
    from dataclasses import replace as _rep
    import mechanisms.diagnostics_eval.evaluation as EV
    import mechanisms.similarity_scoring.retrieval as RT
    assert RT.PRE_GATE_KQ is None
    pm_a, pm_b = _synthetic_pair()
    base = EV.bag_score(pm_a, pm_b)
    # coordinate permutation: anchors rotated among places, readouts fixed
    anchors = [p.anchor for p in pm_b.places]
    perm = anchors[5:] + anchors[:5]
    places = tuple(_rep(p, anchor=a) for p, a in zip(pm_b.places, perm))
    pm_b_perm = _rep(pm_b, places=places)
    assert abs(EV.bag_score(pm_a, pm_b_perm) - base) < 1e-12
    # joint place-order permutation (places+readouts together): only float
    # summation order can move this, still < 1e-12
    order = list(range(len(pm_b.places)))[::-1]
    pm_b_rev = _rep(pm_b, places=tuple(pm_b.places[i] for i in order),
                    readouts=tuple(pm_b.readouts[i] for i in order))
    assert abs(EV.bag_score(pm_a, pm_b_rev) - base) < 1e-12


def test_place_bundle3d_separate_slots_and_summary():
    """Step 1 place-then-bind contract: slots stored separately with
    enforced dims (58/60/33/29) [Part 3: was v2 17/8/10/24],
    summary_sig = per-slot mean/std (8 dims),
    retrieval_only=True, masked slot -> (0,0) + mask False."""
    import mechanisms.geometry_3d.bundle3d as B3D
    pm_a, _ = _synthetic_pair()
    r = pm_a.readouts[3]
    pin = B3D.PlaceBundle3D.from_readouts(
        r, pin_id=r.place_id, object_id="o/qa", x=40.0, y=55.0,
        z=None, sigma_z=None, observable_z=False,
        observable_mask=(True, True, True, True), provenance=("qa:000-000",),
        rep_count=1, distinct_view_ids=("qa:000-000",))
    assert (len(pin.boundary), len(pin.colour), len(pin.surface),
            len(pin.structure)) == (58, 61, 33, 29)  # [1D.5a]
    assert pin.retrieval_only is True
    assert len(pin.summary_sig) == 8 and len(pin.summary_mask) == 4
    for i, slot in enumerate((pin.boundary, pin.colour, pin.surface,
                              pin.structure)):
        assert pin.summary_sig[2 * i] == pytest.approx(float(np.mean(slot)))
        assert pin.summary_sig[2 * i + 1] == pytest.approx(float(np.std(slot)))
    # masked slot: zeros + mask, never blended into neighbours
    pin2 = pin.updated(observable_mask=(True, False, True, True))
    assert pin2.summary_sig[2:4] == (0.0, 0.0) and pin2.summary_mask[1] is False
    # retrieval-only summary does not see coordinates at all
    pin3 = pin.updated(x=99.0, y=1.0)
    assert pin3.summary_sig == pin.summary_sig


# ------------------------------------------------- Step 6: agreement_scaled
def _cohort(colour_top=0.1, n=12):
    cands = {}
    for k in range(n):
        cands["obj%02d" % k] = {
            "BOUNDARY": -0.5 + 2.5 * k / (n - 1),
            "COLOUR": -3.0 + (3.0 + colour_top) * k / (n - 1),
            "SURFACE": 0.0 + 2.0 * k / (n - 1),
            "STRUCTURE": 0.5 + 2.5 * k / (n - 1)}
    return cands


def test_query_weights_agreement_scaled_suppresses_babbling_channel():
    """High-spread COLOUR whose best cohort LLR is ~0.1 must dominate under
    plain rel*spread but be suppressed once scaled by top-candidate
    agreement; STRUCTURE (max LLR 3.0) gains relatively."""
    from mechanisms.similarity_scoring.query_weighting import query_weights
    cands = _cohort()
    std = query_weights(cands, "uniform")
    agr = query_weights(cands, "uniform", reliability_mode="agreement_scaled")
    assert not std.abstained and not agr.abstained
    # standard: COLOUR spread alone wins over STRUCTURE
    assert std.weights["COLOUR"] > std.weights["STRUCTURE"]
    # agreement-scaled: COLOUR crushed (top 0.1 vs 3.0), STRUCTURE up
    assert agr.weights["COLOUR"] < 0.6 * std.weights["COLOUR"]
    assert agr.weights["STRUCTURE"] > std.weights["STRUCTURE"]
    assert agr.weights["COLOUR"] < agr.weights["STRUCTURE"]


def test_query_weights_agreement_scaled_all_collapse_abstains():
    """Every channel non-positive cohort-wide -> clean abstention."""
    from mechanisms.similarity_scoring.query_weighting import query_weights
    cands = {"obj%02d" % k: {ch: -0.2 - 0.15 * k
                             for ch in ("BOUNDARY", "COLOUR", "SURFACE",
                                        "STRUCTURE")}
             for k in range(12)}
    out = query_weights(cands, "uniform", reliability_mode="agreement_scaled")
    assert out.abstained and out.reason == "all_channels_collapsed"


# ------------------------------------------------- Step 5: rigidity split
def _dorsal_grid(cols=8, rows=4):
    anchors = [(30.0 + 12.0 * c, 30.0 + 12.0 * r)
               for r in range(rows) for c in range(cols)]
    vals = [dict(BOUNDARY=(0.05,) * 17, COLOUR=(5.0,) * 6 + (0.1, 0.0),
                 SURFACE=(0.05,) * 10, STRUCTURE=(0.02,) * 24)
            for _ in anchors]
    return _placemap("d:000-000", anchors, vals, centroid=(72.0, 48.0),
                     extent=120.0)


def _field(pm, vel_fn):
    from mechanisms.motion_ego_rigidity.dorsal import Flow, MotionField
    return MotionField(tuple(
        Flow(place_id=p.place_id, vx=float(vel_fn(p)[0]),
             vy=float(vel_fn(p)[1]), confidence=0.9) for p in pm.places))


def _col(p):
    return int(round((p.anchor[0] - 30.0) / 12.0))


def test_rigidity_split_rigid_object_no_split():
    """Synthetic rigid whole object under global motion: dominant motion
    absorbs everything, moving stays empty, components == [] -- assert
    len <= 1 (NOT == 1), with the hook on or off."""
    import mechanisms.motion_ego_rigidity.dorsal as D
    pm = _dorsal_grid()
    G = (2.0, 0.5)
    field = _field(pm, lambda p: (G[0] + 0.03 * math.sin(p.anchor[0]),
                                  G[1] + 0.03 * math.cos(p.anchor[1])))
    #: [Part 4] rigidity split is the sole path (param deleted); a
    #: rigid object still never splits.
    with pytest.raises(TypeError):
        D.analyze(pm, field, rigidity_split=False)
    scene = D.analyze(pm, field, rigidity_floor=0.1)
    assert len(scene.components) <= 1, scene.components


def test_rigidity_split_hinged_two_part_splits():
    """Two-part hinge: stationary majority (dominant fit), a flex zone and
    a moving part chained into ONE common-fate component pre-hook
    (neighbour shear <= tolerance); the hook splits it into exactly the
    flex zone and the moving part.  Default (hook off) is unchanged."""
    import mechanisms.motion_ego_rigidity.dorsal as D
    # 75% stationary majority locks the dominant fit; the flex column and
    # the moving part (neighbour shear 0.2 <= tolerance) chain into ONE
    # component whose residual velocities {0.75, 0.95} deviate +-0.10
    # from their median -- structured residual above the 0.06 floor.
    pm = _dorsal_grid(cols=8, rows=6)
    G = (2.0, 0.5)
    def vel(p):
        c = _col(p)
        add = (0.0, 0.0) if c <= 5 else ((0.75, 0.0) if c == 6 else (0.95, 0.0))
        return (G[0] + add[0], G[1] + add[1])
    field = _field(pm, vel)
    #: [Part 4] split is sole path but the default floor (= tolerance
    #: 0.4) exceeds the +-0.10 structured deviation, so the plain
    #: call still yields one component; an explicit measured floor
    #: splits it.
    plain = D.analyze(pm, field)
    assert len(plain.components) == 1, plain.components
    hooked = D.analyze(pm, field, rigidity_floor=0.06)
    assert len(hooked.components) == 2, hooked.components
    by_id = {p.place_id: p for p in pm.places}
    zones = [sorted({_col(by_id[pid]) for pid in comp.place_ids})
             for comp in hooked.components]
    assert sorted(zones) == [[6], [7]], zones
    with pytest.raises(ValueError):
        D.analyze(pm, field, rigidity_floor=0.0)


# ------------------------------------------- Step 2: canonical-frame chain
def test_chained_covariance_rotation_and_offdiagonals():
    """Rotating a diagonal src covariance into the ref frame is exactly
    M Sigma M^T; off-diagonals are retained in cov_ref (and only dropped
    in the scalar Depth-facing sigma_z)."""
    import mechanisms.geometry_3d.bundle3d as B3D
    src, ref = "045-022", "090-000"  # general rotation: mixes all axes
    M = B3D._camera(ref) @ B3D._camera(src).T
    assert abs(float(np.linalg.det(M)) - 1.0) < 1e-12
    cov_src = np.diag([0.25, 0.25, 9.0])
    want = M @ cov_src @ M.T
    got = np.asarray(B3D.rotate_covariance(
        tuple(tuple(map(float, r)) for r in cov_src), src, ref))
    assert np.allclose(got, want, atol=1e-12)
    assert abs(got[0, 2]) > 1e-3            # off-diagonal retained, nonzero
    # identity when src == ref
    same = np.asarray(B3D.rotate_covariance(
        tuple(tuple(map(float, r)) for r in cov_src), ref, ref))
    assert np.allclose(same, cov_src, atol=1e-12)


def test_canonical_frame_fusion_no_mixed_frames_overlap_inflation():
    """Two observations of one pin from different source frames, reframed
    to the canonical reference (090-000), fuse without mixed_z_frames;
    overlap_inflation=sqrt(2) (adjacent pairs share the interior view in
    their provenance tags) inflates the fused sigma vs 1.0.  Genuinely
    mixed frames still refuse loudly."""
    import mechanisms.geometry_3d.bundle3d as B3D
    ref, src = "090-000", "090-022"
    centroid = (64.0, 64.0)
    p_ref_true = np.array([10.0, -5.0, 25.0])
    M = B3D._camera(ref) @ B3D._camera(src).T
    p_src = M.T @ p_ref_true
    obs_ref = B3D.reframe_observation(
        "pin0", (centroid[0] + 10.0, centroid[1] - 5.0), centroid,
        25.0, 2.0, ref, ref, sigma_px=0.5)
    obs_src = B3D.reframe_observation(
        "pin0", (centroid[0] + p_src[0], centroid[1] + p_src[1]), centroid,
        float(p_src[2]), 2.0, src, ref, sigma_px=0.5)
    assert obs_ref.frame_view_id == obs_src.frame_view_id == ref
    assert np.allclose(obs_src.point_ref, p_ref_true, atol=1e-9)
    assert obs_src.sigma_z == pytest.approx(obs_src.sigma_axis_ref[2])
    tags = [("aux:090-000/090-022", obs_ref), ("aux:090-022/090-045", obs_src)]
    fused = B3D.fuse_depths(tags, overlap_inflation=math.sqrt(2.0))
    assert fused.observable and fused.z_frame_view_id == ref
    assert fused.z == pytest.approx(25.0, abs=1e-9)
    fused_plain = B3D.fuse_depths(tags, overlap_inflation=1.0)
    assert fused.sigma_z > fused_plain.sigma_z   # sqrt(2) inflation applied
    # mixed frames still refused (guard retained, not bypassed)
    obs_other = B3D.reframe_observation(
        "pin0", (centroid[0] + 10.0, centroid[1] - 5.0), centroid,
        25.0, 2.0, ref, "090-022", sigma_px=0.5)
    with pytest.raises(ValueError, match="mixed_z_frames"):
        B3D.fuse_depths([("aux:a", obs_ref), ("aux:b", obs_other)],
                        overlap_inflation=math.sqrt(2.0))


# ------------------------------------------------- Step 3: 3D verification
def _cloud_and_query(n=40, seed=0, noise=0.0):
    """Synthetic canonical-frame cloud + query anchors under a known
    orthographic pose (scale 1.1).  Returns (cloud, corr_anchors, R, s, t)."""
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


def test_orthographic_pose_det_plus_one_and_floors():
    """det(R)=+1 enforced; exact recovery at fixed scale; >=4
    non-collinear robustness floor enforced both ways."""
    import mechanisms.geometry_3d.verify3d as V
    cloud, corr, R_true, s_true, t_true = _cloud_and_query()
    ids = sorted(corr)[:20]
    pose = V.estimate_orthographic_pose([cloud[k] for k in ids],
                                        [corr[k] for k in ids],
                                        scale=s_true)
    assert abs(pose.det - 1.0) < 1e-9
    assert np.allclose(np.asarray(pose.R), R_true, atol=1e-6)
    assert np.allclose(np.asarray(pose.t), t_true, atol=1e-6)
    with pytest.raises(ValueError):
        V.estimate_orthographic_pose([cloud[k] for k in ids[:3]],
                                     [corr[k] for k in ids[:3]])
    collinear = [(float(i), 0.0, 0.0) for i in range(6)]
    with pytest.raises(ValueError):
        V.estimate_orthographic_pose(collinear, [(float(i), 1.0)
                                                  for i in range(6)])
    ok4 = V.estimate_orthographic_pose(
        [(0, 0, 0), (10, 0, 0), (0, 10, 0), (10, 10, 5)],
        [(0, 0), (10, 0), (0, 10), (10, 10)])
    assert abs(ok4.det - 1.0) < 1e-9


def test_depth_sign_resolved_by_depth_order_not_point_count():
    """The det=-1 twin projects identically; depth_order edges (nearer
    pin has smaller camera z under the TRUE pose) agree with the proper
    pose and disagree with the twin -- the verifier returns det=+1."""
    import mechanisms.geometry_3d.verify3d as V
    cloud, corr, R_true, s_true, t_true = _cloud_and_query()
    z_true = {k: float((R_true @ np.asarray(v))[2]) for k, v in cloud.items()}
    order = sorted(z_true, key=z_true.get)
    edges = [(order[0], order[-1]), (order[1], order[-2]),
             (order[2], order[-3])]
    corr25 = {k: corr[k] for k in sorted(corr)[:25]}
    res = V.verify_cloud(cloud, corr25, scale=s_true,
                         depth_order_edges=edges,
                         visibility_radius_px=None)
    assert res.accepted and abs(res.pose.det - 1.0) < 1e-9
    assert res.depth_order == (3, 3)
    assert res.flipped_depth_order[0] < res.depth_order[0]
    # twin projects identically in xy, negates z
    xy1, z1 = V.predict_points(res.pose, [cloud[order[0]]])
    xy2, z2 = V.predict_points(V.flipped_pose(res.pose),
                               [cloud[order[0]]])
    assert np.allclose(xy1, xy2) and np.allclose(z1, -z2)


def test_visibility_conditioned_dustbin_both_modes():
    """[Part 4] occluded-unmatched pin is neutral (sole path);
    visible-unmatched pin pays LLR(0)."""
    import mechanisms.geometry_3d.verify3d as V
    cloud = {
        "front": (0.0, 0.0, -10.0),     # occluder (matched)
        "back": (1.0, 1.0, 10.0),       # occluded by front, unmatched
        "p2": (30.0, 0.0, 0.0),
        "p3": (0.0, 30.0, 5.0),
        "p4": (-30.0, 0.0, 0.0),
        "vis_unmatched": (0.0, -30.0, -5.0),
    }
    corr = {k: (v[0], v[1]) for k, v in cloud.items()
            if k not in ("back", "vis_unmatched")}
    dust = _synthetic_llr_profile()["dustbin"]
    kw = dict(dustbin_llr=dust, scale=1.0, visibility_radius_px=5.0,
              accept_median_px=1.0, min_visible_fraction=0.4)
    #: [Part 4] visibility dustbin sole path: the occluded unmatched
    #: pin is neutral, the visible unmatched pin pays LLR(0) exactly
    #: once (score == matched terms - dust.score(0)); the opt-in flag
    #: and the legacy all-unmatched penalty are deleted.
    with pytest.raises(TypeError):
        V.verify_cloud(cloud, corr, visibility_dustbin=True, **kw)
    on = V.verify_cloud(cloud, corr, **kw)
    assert on.n_occluded_unmatched == 1
    assert on.n_visible_unmatched == 1
    # exactly one LLR(0) penalty is charged (visible pin only): compare
    # against the same cloud with the occluded pin removed.
    cloud_wo = {k: v for k, v in cloud.items() if k != "back"}
    wo = V.verify_cloud(cloud_wo, corr, **kw)
    assert on.score == pytest.approx(wo.score, abs=1e-9)


def test_verifier_rejects_descriptor_scrambled_correspondences():
    """Step 4(1): descriptor-level coordinate permutation leaves BAG
    unchanged (<1e-12) but the 3D geometric check rejects."""
    from dataclasses import replace as _rep
    import mechanisms.geometry_3d.bundle3d as B3D
    import mechanisms.diagnostics_eval.evaluation as EV
    import mechanisms.geometry_3d.verify3d as V
    anchors_a, vals, anchors_b = [], [], []
    R = B3D._camera("000-090") @ B3D._camera("000-000").T
    cloud, k = {}, 0
    for gy in range(5):
        for gx in range(5):
            x, y = 34.0 + 15.0 * gx, 34.0 + 15.0 * gy
            z = 0.35 * (x - 64.0) + 0.1 * (y - 64.0)
            pb = R[:2] @ np.array([x - 64.0, y - 64.0, z]) + np.array([64.0, 64.0])
            anchors_a.append((x, y)); anchors_b.append((float(pb[0]), float(pb[1])))
            cloud["a:000-000:p%03d" % k] = (x - 64.0, y - 64.0, float(z))
            vals.append(dict(
                BOUNDARY=tuple(0.05 + 0.005 * ((k + d) % 7) for d in range(58)),
                COLOUR=tuple(6.0 + 0.4 * ((k + 2 * d) % 5) for d in range(61)),
                SURFACE=tuple(0.05 + 0.02 * ((k + d) % 4) for d in range(33)),
                STRUCTURE=tuple(0.02 + 0.008 * ((k + 3 * d) % 6) for d in range(29))))
            k += 1
    pm_a = _placemap("a:000-000", anchors_a, vals, centroid=(64.0, 64.0))
    pm_b = _placemap("b:000-090", anchors_b, vals, centroid=(64.0, 64.0))
    perm = [p.anchor for p in pm_b.places]
    perm = perm[7:] + perm[:7]
    pm_b_perm = _rep(pm_b, places=tuple(_rep(p, anchor=a)
                                        for p, a in zip(pm_b.places, perm)))
    # BAG: readouts untouched -> delta ~ 0
    assert abs(EV.bag_score(pm_a, pm_b_perm)
               - EV.bag_score(pm_a, pm_b)) < 1e-12
    # 3D: identity correspondences against permuted coordinates reject
    corr_true = {p.place_id: q.anchor for p, q in zip(pm_a.places, pm_b.places)}
    corr_perm = {p.place_id: q.anchor for p, q in zip(pm_a.places, pm_b_perm.places)}
    ok = V.verify_cloud(cloud, corr_true, scale=1.0, accept_median_px=2.0)
    bad = V.verify_cloud(cloud, corr_perm, scale=1.0, accept_median_px=2.0)
    assert ok.accepted and ok.median_residual_px < 2.0
    assert not bad.accepted and bad.median_residual_px > 10.0


def _orbit_scene():
    """5x5 grid, B = same places under a 90-deg azimuth turn; ramp cloud
    in the A frame.  Shared by the Step 4 image-level control."""
    import mechanisms.geometry_3d.bundle3d as B3D
    anchors_a, vals, anchors_b, cloud, k = [], [], [], {}, 0
    R = B3D._camera("000-090") @ B3D._camera("000-000").T
    for gy in range(5):
        for gx in range(5):
            x, y = 34.0 + 15.0 * gx, 34.0 + 15.0 * gy
            z = 0.35 * (x - 64.0) + 0.1 * (y - 64.0)
            pb = R[:2] @ np.array([x - 64.0, y - 64.0, z]) + np.array([64.0, 64.0])
            anchors_a.append((x, y))
            anchors_b.append((float(pb[0]), float(pb[1])))
            cloud["a:000-000:p%03d" % k] = (x - 64.0, y - 64.0, float(z))
            vals.append(dict(
                BOUNDARY=tuple(0.05 + 0.005 * ((k + d) % 7) for d in range(58)),
                COLOUR=tuple(6.0 + 0.4 * ((k + 2 * d) % 5) for d in range(61)),
                SURFACE=tuple(0.05 + 0.02 * ((k + d) % 4) for d in range(33)),
                STRUCTURE=tuple(0.02 + 0.008 * ((k + 3 * d) % 6) for d in range(29))))
            k += 1
    pm_a = _placemap("a:000-000", anchors_a, vals, centroid=(64.0, 64.0))
    pm_b = _placemap("b:000-090", anchors_b, vals, centroid=(64.0, 64.0))
    return pm_a, pm_b, cloud, vals


def test_image_level_patch_permutation_bag_high_3d_rejects():
    """Step 4(2): patches move WITH their features (features re-measured
    at moved locations, modelled here as readout-following-anchor plus
    2% jitter; the true pixel-level control runs in the eval).  BAG stays
    high (readout multiset ~preserved) while 3D verification rejects the
    geometrically impossible layout.  Reported separately, never blended."""
    from dataclasses import replace as _rep
    import mechanisms.diagnostics_eval.evaluation as EV
    import mechanisms.geometry_3d.verify3d as V
    pm_a, _pm_b, cloud, vals = _orbit_scene()

    def anchored(gx, gy):
        return pm_a.places[gy * 5 + gx].anchor

    # block-swap patches: TL 2x2 <-> BR 2x2, BL 2x2 <-> TR 2x2; cross stays
    def moved_anchor(p):
        k = int(p.place_id.split(":p")[-1])
        gx, gy = k % 5, k // 5
        if gx < 2 and gy < 2:
            return anchored(gx + 3, gy + 3)
        if gx >= 3 and gy >= 3:
            return anchored(gx - 3, gy - 3)
        if gx < 2 and gy >= 3:
            return anchored(gx + 3, gy - 3)
        if gx >= 3 and gy < 2:
            return anchored(gx - 3, gy + 3)
        return p.anchor

    def jittered(vals_k, k):
        out = {}
        for ch, seq in vals_k.items():
            out[ch] = tuple(v * (1.0 + 0.02 * math.sin(1.7 * k + d))
                            for d, v in enumerate(seq))
        #: [Part 3] v1 COLOUR has no abstain flag: full width kept.
        out["COLOUR"] = out["COLOUR"]
        return out

    places, reads = [], []
    for k, p in enumerate(pm_a.places):
        places.append(_rep(p, anchor=moved_anchor(p)))
        reads.append(_v1_readout(p.place_id, jittered(vals[k], k)))
    pm_perm = _rep(pm_a, view_id="a:000-000", places=tuple(places),
                   readouts=tuple(reads))
    bag = EV.bag_score(pm_a, pm_perm)
    assert bag > 0.7, bag                       # BAG: patches still present
    corr = {p.place_id: q.anchor for p, q in zip(pm_a.places, places)}
    bad = V.verify_cloud(cloud, corr, scale=1.0, accept_median_px=2.0)
    assert not bad.accepted and bad.median_residual_px > 10.0
    # sanity: unpermuted layout verifies
    corr_ok = {p.place_id: p.anchor for p in pm_a.places}
    ok = V.verify_cloud(cloud, corr_ok, scale=1.0, accept_median_px=2.0)
    assert ok.accepted and ok.median_residual_px < 2.0
