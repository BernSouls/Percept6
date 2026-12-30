"""Learned Atoms Part 2 (spec v11.0): detector + tracks rules.

Structural/behavioural tests over synthetic sessions driven
through ``tracks.SessionBuilder`` (no cv2 anywhere: LK endpoints
are fabricated with known motion + noise, exactly the protocol
``scripts/mine_atom_tracks.py`` feeds it).  Verifies: independent
(no-self-track) affine compensation, photometric COLOUR/SURFACE
positives, zero pairs on identical frames / pure pans, carried
exclusion from support/pairs, unlabelled-session isolation, and
fail-closed mask rejection.
"""
import dataclasses
import inspect
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

import mechanisms.learned_atoms.detector as detector
import mechanisms.learned_atoms.tracks as tracks
from mechanisms.learned_atoms.detector import Detection
from mechanisms.learned_atoms.tracks import PairRecord, TrackRow

R = 14.0


def _lattice(spacing=20, margin=30, w=320, h=240):
    return [(float(x), float(y))
            for y in range(margin, h - margin + 1, spacing)
            for x in range(margin, w - margin + 1, spacing)]


def _dets(pts, radius=R, kind="grid"):
    return [Detection(x, y, radius, kind, 1.0) for (x, y) in pts]


def _affine_fn(rot_deg=0.0, scale=1.0, around=(160.0, 120.0),
               shift=(0.0, 0.0)):
    th = math.radians(rot_deg)
    M = scale * np.array([[math.cos(th), -math.sin(th)],
                          [math.sin(th), math.cos(th)]])
    c = np.array(around, dtype=np.float64)
    t = np.array(shift, dtype=np.float64)
    A = np.zeros((2, 3))
    A[:, :2] = M
    A[:, 2] = c + t - M @ c

    def f(p):
        p = np.array(p, dtype=np.float64)
        return tuple(M @ p + A[:, 2])

    return f, A


def _two_keyframes(builder, pts, aff_fn, *, fb=0.3, photo=0.0,
                   noise=0.0, seed=1, drop_dets=(), fb_overrides=None,
                   endpoint_overrides=None, kind="harris"):
    """kf0 anchors at pts; kf1 endpoints = aff(pts)+noise, detections
    at the same affine positions (minus ``drop_dets`` point ids)."""
    rng = np.random.RandomState(seed)
    builder.add_keyframe(0, _dets(pts, kind=kind))
    inc, photo_deltas = {}, {}
    for pid, p in enumerate(pts):
        ex, ey = aff_fn(p)
        if noise:
            ex, ey = ex + rng.normal(0, noise), ey + rng.normal(0, noise)
        inc[pid] = (ex, ey, fb)
        photo_deltas[pid] = photo
    for pid, v in (fb_overrides or {}).items():
        inc[pid] = (inc[pid][0], inc[pid][1], v)
    for pid, v in (endpoint_overrides or {}).items():
        inc[pid] = (v[0], v[1], inc[pid][2])
    dets1 = _dets([aff_fn(p) for i, p in enumerate(pts)
                   if i not in set(drop_dets)], kind=kind)
    builder.add_keyframe(8, dets1, incoming=inc,
                         photo_deltas=photo_deltas)
    return builder.finalize()


# ------------------------------------------------------------ schema/detector
def test_trackrow_schema_fields_exact():
    names = [f.name for f in dataclasses.fields(TrackRow)]
    assert names == ["session_id", "instance_group", "frame", "point_id",
                     "x", "y", "radius", "independent_affine",
                     "step_fb_err", "affine_keyframe_fb_err", "carried",
                     "is_grid", "kind"]


def test_detector_tiers_structure_determinism():
    from mechanisms.learned_atoms.v3_basis import radii_for_shape
    rng = np.random.RandomState(0)
    grey = rng.rand(240, 320)
    d1 = detector.detect(grey)
    d2 = detector.detect(grey)
    assert d1 == d2                                   # deterministic
    assert sorted({d.radius for d in d1}) == \
        [float(r) for r in radii_for_shape(grey.shape)]
    assert {d.kind for d in d1} <= {"harris", "grid"}
    assert any(d.kind == "grid" for d in d1)
    # NMS spacing: same-tier corners well separated
    for r in sorted({d.radius for d in d1}):
        corns = np.array([(d.x, d.y) for d in d1
                          if d.radius == r and d.kind == "harris"])
        if len(corns) > 1:
            d2mat = np.linalg.norm(corns[:, None] - corns[None], axis=2)
            np.fill_diagonal(d2mat, np.inf)
            assert d2mat.min() >= 0.6 * r


def test_detector_flat_image_grid_only():
    grey = np.full((120, 160), 0.5)
    dets = detector.detect(grey)
    assert dets and all(d.kind == "grid" for d in dets)
    assert all(d.radius in (3.0, 5.0, 7.0) for d in dets)


def test_detector_rejects_3d_grey():
    with pytest.raises(ValueError):
        detector.detect(np.zeros((10, 10, 3)))


# ------------------------------------------------- independent affine (LOO)
def test_independent_affine_compensation_rejects_drift():
    pts = _lattice()
    aff, A_true = _affine_fn(rot_deg=12.0, scale=1.05, shift=(10.0, -6.0))
    bad_pid = 5
    bad_true = aff(pts[bad_pid])
    bad_drift = (bad_true[0] + 25.0, bad_true[1])
    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("s1", "cat1"), pts, aff,
        endpoint_overrides={bad_pid: bad_drift},
        fb_overrides={7: 2.0})
    paired_ids = {p.point_id for p in pairs}
    assert len(pairs) > 50
    assert bad_pid not in paired_ids            # drift rejected
    assert 7 not in paired_ids                  # step_fb gate fired
    bad_row = [r for r in rows
               if r.point_id == bad_pid and r.frame == 8][0]
    assert bad_row.affine_keyframe_fb_err > 1.5
    # the row's independent_affine comes from NEIGHBOURS, never the
    # point's own (drifted) track: applied to its anchor it lands on
    # the TRUE affine destination, far from the corrupted endpoint.
    A_used = np.array(bad_row.independent_affine).reshape(2, 3)
    pred = tracks.apply_affine(A_used, np.array([pts[bad_pid]]))[0]
    assert np.linalg.norm(pred - np.array(bad_true)) < 1.5
    assert np.linalg.norm(pred - np.array(bad_drift)) > 10.0
    # geometric change -> BOUNDARY/LAYOUT positives present
    assert all("BOUNDARY" in p.channels for p in pairs[:5])
    assert pairs[0].geometric_change is True


# ---------------------------------------------- photometric-only positives
def test_photometric_positives_colour_surface_only():
    pts = _lattice()
    aff, _A = _affine_fn(shift=(15.0, 4.0))     # pure translation
    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("s1", "cat1"), pts, aff, photo=0.35)
    assert len(pairs) > 50
    for p in pairs:
        assert p.channels == ("COLOUR", "SURFACE")
        assert p.geometric_change is False
        assert p.photometric_change is True


def test_nonrigid_deformation_is_geometric():
    # LOCALIZED deformation (moving body part against a rigid scene):
    # a Gaussian bump displacement at the anchor neighbourhood.
    pts = _lattice()
    def aff(p):
        x, y = p
        g = math.exp(-(((x - 160.0) ** 2 + (y - 110.0) ** 2)
                       / (2 * 35.0 ** 2)))
        return (x + 10.0 + 6.0 * g, y + 3.0 * g)
    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("s1", "cat1"), pts, aff)
    assert pairs
    central = [p for p in pairs if abs(p.x_a - 160) < 40
               and abs(p.y_a - 110) < 40]
    assert central
    assert all(p.geometric_change for p in central)
    assert all("BOUNDARY" in p.channels for p in central)


# ------------------------------------------------------- zero-pair regimes
def test_zero_pairs_identical_frames_50():
    rng = np.random.RandomState(3)
    grey = rng.rand(200, 260)
    dets = detector.detect(grey)
    b = tracks.SessionBuilder("still", "cat1")
    b.add_keyframe(0, dets)
    prev = [r for r in b.rows if r.frame == 0]
    for f in range(8, 50, 8):                    # frames 0..49 total
        inc = {r.point_id: (r.x, r.y, 0.0) for r in prev}
        prev = b.add_keyframe(f, dets, incoming=inc,
                              photo_deltas={r.point_id: 0.0
                                            for r in prev})
    rows, pairs = b.finalize()
    assert rows and len(rows) > 100
    assert pairs == []
    assert not any(r.carried for r in rows)


def test_zero_pairs_pure_pan():
    pts = _lattice()
    aff, _A = _affine_fn(shift=(24.0, 0.0))
    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("pan", "cat1"), pts, aff,
        noise=0.1, seed=5)
    assert rows
    assert pairs == []


# ------------------------------------------------------------- carried rule
def test_carried_excluded_from_support_and_pairs():
    pts = _lattice()
    aff, _A = _affine_fn(rot_deg=10.0, shift=(5.0, 3.0))
    dropped = (3, 40, 90)
    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("s1", "cat1"), pts, aff,
        drop_dets=dropped)
    carried_rows = [r for r in rows if r.carried]
    assert {r.point_id for r in carried_rows} == set(dropped)
    assert all(r.frame == 8 for r in carried_rows)
    # support counts detected rows only
    assert tracks.support_count(rows) == \
        sum(1 for r in rows if not r.carried)
    assert tracks.support_count(rows) == len(rows) - len(carried_rows)
    # carried endpoints never appear in positive pairs
    assert not ({p.point_id for p in pairs} & set(dropped))
    assert len(pairs) > 50                        # others unaffected


# ------------------------------------------------- unlabelled-session rules
def test_unlabelled_session_isolation():
    pts = _lattice()
    aff, _A = _affine_fn(rot_deg=12.0, shift=(10.0, -6.0))
    _r1, lab_pairs = _two_keyframes(
        tracks.SessionBuilder("lab", "cat1"), pts, aff)
    _r2, unl_pairs = _two_keyframes(
        tracks.SessionBuilder("unl", None), pts, aff)
    assert lab_pairs and unl_pairs
    assert all(p.use_for_identity for p in lab_pairs)
    assert all(not p.use_for_identity and p.use_for_view_spread
               for p in unl_pairs)
    metas = [("unl", None), ("lab", "cat1"), ("cat3s", "cat3"),
             ("cat5s", "cat5")]
    split_map = tracks.assign_splits(metas)
    assert split_map["unl"] == "fit"              # never dev/test
    tracks.assert_split_hygiene(lab_pairs + unl_pairs, split_map)
    bad_map = dict(split_map, unl="dev")
    with pytest.raises(AssertionError):
        tracks.assert_split_hygiene(unl_pairs, bad_map)


# ------------------------------------------------------------ yield reports
def _pair(session, pid, channels):
    return PairRecord(session_id=session, instance_group="g",
                      point_id=pid, frame_a=0, frame_b=8, x_a=0.0,
                      y_a=0.0, x_b=1.0, y_b=1.0, radius=R, is_grid=True,
                      kind="grid", channels=tuple(channels),
                      step_fb_err=0.1, affine_keyframe_fb_err=0.2,
                      geometric_change=True, photometric_change=False,
                      photo_delta=0.0, use_for_identity=True,
                      use_for_view_spread=True)


def test_yield_reporting():
    all4 = tracks.CHANNELS
    pairs = ([_pair("s1", i, all4) for i in range(100)]
             + [_pair("s2", i, all4) for i in range(40)]
             + [_pair("s2", 1000 + i, ("COLOUR", "SURFACE"))
               for i in range(10)])
    counts = tracks.channel_yield(pairs, ["s1", "s2", "s3"])
    assert counts[("s1", "BOUNDARY")] == 100
    assert counts[("s2", "BOUNDARY")] == 40
    assert counts[("s2", "COLOUR")] == 50
    assert counts[("s3", "LAYOUT")] == 0           # zeros included
    med = tracks.median_channel_yield(pairs, ["s1", "s2", "s3"])
    assert med["BOUNDARY"] == 40.0
    assert med["COLOUR"] == 50.0
    rep = tracks.yield_report(pairs, ["s1", "s2", "s3"])
    assert rep.medians == med and rep.counts == counts


# --------------------------------------------------------- mask fail-closed
def test_fail_closed_mask_rejection():
    grey = np.random.RandomState(0).rand(80, 100)
    m = np.ones((80, 100), dtype=bool)
    with pytest.raises(ValueError):
        detector.detect(grey, fg_mask=m)
    with pytest.raises(ValueError):
        detector.detect_by_tier(grey, gt_mask=m)
    with pytest.raises(ValueError):
        tracks.SessionBuilder("s", "g", mask=m)
    b = tracks.SessionBuilder("s", "g")
    with pytest.raises(ValueError):
        b.add_keyframe(0, [], roi_mask=m)
    # no public signature exposes a mask parameter at all
    for fn in (detector.detect, detector.detect_by_tier,
               tracks.SessionBuilder.__init__,
               tracks.SessionBuilder.add_keyframe):
        params = inspect.signature(fn).parameters
        assert not any("mask" in p.lower() for p in params)
    # and the row schema has no mask field (dataclass check above)
    assert not any("mask" in f.name.lower()
                   for f in dataclasses.fields(TrackRow))


def test_fit_affine_ls_matches_lstsq():
    rng = np.random.RandomState(11)
    for n in (3, 5, 40):
        src = rng.rand(n, 2) * 500.0
        A_true = np.array([[1.1, 0.05, 12.0], [-0.04, 0.9, -7.0]])
        dst = src @ A_true[:, :2].T + A_true[:, 2] \
            + rng.normal(0, 0.01, (n, 2))
        A = tracks.fit_affine_ls(src, dst)
        resid = np.linalg.norm(
            src @ A[:, :2].T + A[:, 2] - dst, axis=1)
        assert resid.max() < 0.1
        # collinear points: singular centred scatter -> lstsq fallback
    src = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    dst = src + np.array([3.0, -2.0])
    A = tracks.fit_affine_ls(src, dst)
    assert np.allclose(src @ A[:, :2].T + A[:, 2], dst, atol=1e-8)


# ------------------------------------------- audit regressions (Phase A)
def test_assign_splits_group_isolation_and_smoke():
    metas = [("cat1_a", "cat1"), ("cat1_b", "cat1"), ("cat3_a", "cat3"),
             ("cat5_a", "cat5"), ("unl", None)]
    m = tracks.assign_splits(metas)
    # [Audit] hash-based: group cohesion + unlabelled fit-only are
    # the invariants (exact split per group is hash-determined, and
    # stable under group addition - see the dedicated test below)
    assert m["cat1_a"] == m["cat1_b"]
    assert m["unl"] == "fit"
    # smoke group barred from test
    m2 = tracks.assign_splits(metas, smoke_sessions={"cat5_a"})
    assert m2["cat5_a"] in ("fit", "dev")
    assert m2["cat1_a"] == m2["cat1_b"]
    # hygiene rejects a fractured group and smoke-in-test
    p1 = dataclasses.replace(_pair("cat1_a", 1, tracks.CHANNELS),
                             instance_group="cat1")
    p2 = dataclasses.replace(_pair("cat1_b", 2, tracks.CHANNELS),
                             instance_group="cat1")
    fractured = dict(m, cat1_a="fit", cat1_b="test")
    with pytest.raises(AssertionError):
        tracks.assert_split_hygiene([p1, p2], fractured)
    p5 = dataclasses.replace(_pair("cat5_a", 1, tracks.CHANNELS),
                             instance_group="cat5")
    with pytest.raises(AssertionError):
        tracks.assert_split_hygiene([p5], dict(m, cat5_a="test"),
                                    smoke_sessions={"cat5_a"})
    tracks.assert_split_hygiene([p1, p2], m)      # clean map passes


def test_pan_jitter_08px_no_geometric_pairs():
    # 0.8px endpoint jitter on a pure pan must NOT classify as
    # geometric change (noise-adaptive floors).  Seed 6 was the
    # worst offender under fixed floors.
    pts = _lattice()
    aff, _A = _affine_fn(shift=(24.0, 0.0))
    _rows, pairs = _two_keyframes(
        tracks.SessionBuilder("pan", "cat1"), pts, aff,
        noise=0.8, seed=6)
    assert pairs == []


def _lattice15():
    return [(float(x), float(y))
            for y in range(30, 211, 15) for x in range(30, 291, 15)]


def test_carried_chains_excluded_from_consensus_voting():
    pts = _lattice15()
    idx = {p: i for i, p in enumerate(pts)}
    aff2, _A = _affine_fn(rot_deg=12.0, scale=1.05, shift=(10.0, -6.0))
    R, Q1, Q2 = (150.0, 105.0), (150.0, 90.0), (165.0, 105.0)

    def aff_shift(p):
        e = aff2(p)
        return (e[0] + 2.2, e[1] + 1.4) if p in (Q1, Q2) else e

    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("s1", "cat1"), pts, aff_shift,
        drop_dets=(idx[Q1], idx[Q2]))
    qrows = [r for r in rows if r.point_id in (idx[Q1], idx[Q2])
             and r.frame == 8]
    assert qrows and all(r.carried for r in qrows)
    pids = {p.point_id for p in pairs}
    assert idx[R] in pids                          # neighbour unaffected
    assert idx[Q1] not in pids and idx[Q2] not in pids
    # R's independent affine is the CLEAN consensus (carried votes
    # excluded): predicts the true destination ~exactly.
    rrow = [r for r in rows if r.point_id == idx[R] and r.frame == 8][0]
    A = np.array(rrow.independent_affine).reshape(2, 3)
    pred = tracks.apply_affine(A, np.array([R]))[0]
    assert np.linalg.norm(pred - np.array(aff2(R))) < 0.3


def test_high_fb_chains_excluded_from_consensus_voting():
    pts = _lattice15()
    idx = {p: i for i, p in enumerate(pts)}
    aff2, _A = _affine_fn(rot_deg=12.0, scale=1.05, shift=(10.0, -6.0))
    R, S1, S2 = (150.0, 105.0), (150.0, 90.0), (165.0, 105.0)

    def aff_shift(p):
        e = aff2(p)
        return (e[0] + 2.2, e[1] + 1.4) if p in (S1, S2) else e

    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("s1", "cat1"), pts, aff_shift,
        fb_overrides={idx[S1]: 2.0, idx[S2]: 2.0})
    pids = {p.point_id for p in pairs}
    assert idx[S1] not in pids and idx[S2] not in pids   # own FB gate
    assert idx[R] in pids
    rrow = [r for r in rows if r.point_id == idx[R] and r.frame == 8][0]
    A = np.array(rrow.independent_affine).reshape(2, 3)
    pred = tracks.apply_affine(A, np.array([R]))[0]
    assert np.linalg.norm(pred - np.array(aff2(R))) < 0.3


def test_same_radius_matching_only():
    P, E = (100.0, 100.0), (120.0, 100.0)
    b = tracks.SessionBuilder("s", "g")
    b.add_keyframe(0, [Detection(P[0], P[1], 14.0, "harris", 1.0)])
    rows = b.add_keyframe(
        8, [Detection(E[0] + 2.0, E[1], 20.0, "harris", 1.0),
            Detection(E[0] + 4.0, E[1], 14.0, "harris", 1.0)],
        incoming={0: (E[0], E[1], 0.2)})
    r = [x for x in rows if x.point_id == 0][0]
    assert not r.carried
    assert (r.x, r.y) == (E[0] + 4.0, E[1])      # same tier, not closer other-tier
    b2 = tracks.SessionBuilder("s", "g")
    b2.add_keyframe(0, [Detection(P[0], P[1], 14.0, "harris", 1.0)])
    rows2 = b2.add_keyframe(
        8, [Detection(E[0] + 1.0, E[1], 20.0, "harris", 1.0)],
        incoming={0: (E[0], E[1], 0.2)})
    r2 = [x for x in rows2 if x.point_id == 0][0]
    assert r2.carried and (r2.x, r2.y) == E      # other-tier det ignored


def test_kf_err_evaluated_at_emitted_point():
    # LK endpoint drifts 3.2px but the re-detection sits at the true
    # destination: kf consistency is judged at the EMITTED point.
    pts = _lattice()
    aff, _A = _affine_fn(rot_deg=12.0, scale=1.05, shift=(10.0, -6.0))
    target = pts.index((150.0, 110.0))
    tx, ty = aff(pts[target])
    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("s1", "cat1"), pts, aff,
        endpoint_overrides={target: (tx + 3.0, ty + 1.0)},
        kind="harris")
    row = [r for r in rows if r.point_id == target and r.frame == 8][0]
    assert not row.carried
    assert row.affine_keyframe_fb_err < 1.5
    assert target in {p.point_id for p in pairs}


def test_pooled_noise_sigma_ignores_deformed_fits():
    # [2.5a audit] sigma pooling must use RIGID fits only: on a scene
    # with widespread non-rigid motion, deformed fits carry large
    # resid_ss and would inflate sigma_e (and with it the rotation
    # floors), suppressing legitimate moderate rotations.
    def fake(deform, resid_ss, n_inliers=8):
        return tracks.ConsensusResult(
            affine=np.eye(2, 3), n_neighbors=n_inliers, inlier_frac=1.0,
            deform_px=deform, used_local=True, n_inliers=n_inliers,
            resid_ss=resid_ss)

    dof = 2 * 8 - 6
    med_chi2 = dof * (1.0 - 2.0 / (9.0 * dof)) ** 3
    rigid_var = 0.09                      # sigma_e = 0.3 px
    rigid = [fake(0.5, rigid_var * med_chi2) for _ in range(6)]
    deformed = [fake(6.0, 25.0 * med_chi2) for _ in range(6)]
    got = tracks._pooled_noise_sigma(rigid + deformed)
    assert got == pytest.approx(0.3, abs=1e-9)
    # 3-inlier fits (dof 0) never pool; all-deformed falls back to all
    tiny = [fake(0.1, 1.0, n_inliers=3)]
    assert tracks._pooled_noise_sigma(tiny) == 0.0
    assert tracks._pooled_noise_sigma(deformed) == pytest.approx(5.0)


def test_builder_rejects_unknown_pid_and_frame_reuse():
    b = tracks.SessionBuilder("s", "g")
    b.add_keyframe(0, _dets([(50.0, 50.0)]))
    with pytest.raises(ValueError):
        b.add_keyframe(8, [], incoming={99: (1.0, 1.0, 0.0)})
    b2 = tracks.SessionBuilder("s", "g")
    b2.add_keyframe(0, [])
    with pytest.raises(ValueError):
        b2.add_keyframe(0, [])


# ------------------------------------------------------------- Audit B
def test_grid_chain_keeps_lk_endpoint_not_lattice_node():
    # [Audit B4 + Part 1.3] grid chains emit the LK ENDPOINT, never
    # the lattice node's fixed coordinates; kf1 detections stay at
    # the ORIGINAL lattice.  Harris voters (first half) provide the
    # consensus under which grid rows validate (carried=False).
    pts = _lattice()
    n_h = len(pts) // 2
    aff, _A = _affine_fn(shift=(4.0, 0.0))
    b = tracks.SessionBuilder("gridfix", "cat1")
    b.add_keyframe(0, _dets(pts[:n_h], kind="harris")
                   + _dets(pts, kind="grid"))
    inc = {}
    for pid, p in enumerate(pts[:n_h] + pts):
        ex, ey = aff(p)
        inc[pid] = (ex, ey, 0.3)
    rows = b.add_keyframe(8, _dets(pts[:n_h], kind="harris")
                          + _dets(pts, kind="grid"),
                          incoming=inc,
                          photo_deltas={pid: 0.0 for pid in inc})
    kf1 = [r for r in rows if r.frame == 8 and r.is_grid]
    assert kf1
    for r in kf1:
        assert r.carried is False
        ex, ey, _fb = inc[r.point_id]
        assert (r.x, r.y) == (ex, ey)          # endpoint, NOT node


def test_redetect_requires_matching_kind():
    # [Audit B5] a lost corner chain 4px from a GRID detection must
    # NOT claim it: the row stays carried.
    pts = _lattice()
    aff, _A = _affine_fn(shift=(4.0, 0.0))
    b = tracks.SessionBuilder("kindfix", "cat1")
    dets0 = _dets(pts, kind="harris")
    b.add_keyframe(0, dets0)
    inc = {}
    for pid, p in enumerate(pts):
        ex, ey = aff(p)
        inc[pid] = (ex, ey, 0.3)
    rows = b.add_keyframe(8, _dets(pts, kind="grid"), incoming=inc,
                          photo_deltas={pid: 0.0 for pid in inc})
    kf1 = [r for r in rows if r.frame == 8]
    assert kf1
    orig = {r.point_id for r in kf1 if r.point_id < len(pts)}
    assert orig == set(range(len(pts)))
    assert all(r.carried for r in kf1 if r.point_id < len(pts))


def test_assign_splits_stable_under_group_addition():
    # [Audit] hash-based splits: adding a new group must not move
    # existing sessions' splits.
    metas = [("s1", "g1"), ("s2", "g2"), ("s3", "g3"), ("s4", "g4"),
             ("s5", "g5"), ("s6", "g6")]
    base = tracks.assign_splits(metas)
    more = tracks.assign_splits(metas + [("s7", "g7"), ("s8", "g8")])
    for s, _g in metas:
        assert more[s] == base[s]
    # hygiene over ALL metadata passes for the hash assignment
    tracks.assert_session_hygiene(metas, base, smoke_sessions=())


# ------------------------------------------------------------- Audit C
def test_clean_local_deformation_fires_geometric():
    # [Audit C1] 3px median neighbour deformation fires even when
    # the neighbourhood's own residuals are large (pooled-noise
    # floor only); with large POOLED noise it does not.
    A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    g = tracks.geometric_change_metrics(
        A, 3.0, 0.02, noise_sigma_px=0.0, n_inliers=12, resid_ss=400.0)
    assert g.changed and g.deform_px == 3.0
    g2 = tracks.geometric_change_metrics(
        A, 3.0, 0.02, noise_sigma_px=2.0, n_inliers=12, resid_ss=400.0)
    assert not g2.changed


def test_translated_clip_consecutive_noncarried_grid_rows():
    # [Audit C2 + Part 1.3] translated grid chains stay non-carried
    # across consecutive keyframes (no lattice node required) as
    # long as Harris voter consensus validates their endpoints.
    pts = _lattice()
    n_h = len(pts) // 2
    b = tracks.SessionBuilder("gridclip", "cat1")
    b.add_keyframe(0, _dets(pts[:n_h], kind="harris")
                   + _dets(pts, kind="grid"))
    allpts = pts[:n_h] + pts
    cur = list(allpts)
    for kf, f in enumerate((8, 16), start=1):
        cur = [(x + 6.0, y + 2.0) for (x, y) in cur]
        inc = {pid: (x, y, 0.3) for pid, (x, y) in enumerate(cur)}
        rows = b.add_keyframe(f, _dets(cur[:n_h], kind="harris"),
                              incoming=inc,
                              photo_deltas={pid: 0.0 for pid in inc})
        grows = [r for r in rows if r.is_grid]
        assert grows
        assert all(not r.carried for r in grows)


def test_isolated_point_gets_no_local_consensus():
    # [Audit C3] a point far from all voters gets no LOCAL
    # consensus (kNN capped at 4r) and therefore no pair, while
    # the cluster pairs normally under the same rotation+photo.
    pts = _lattice()
    isolated = (600.0, 600.0)
    allpts = pts + [isolated]
    aff, _A = _affine_fn(rot_deg=20.0, shift=(5.0, 3.0))
    rows, pairs = _two_keyframes(
        tracks.SessionBuilder("iso", "cat1"), allpts, aff, photo=0.35)
    paired = {p.point_id for p in pairs}
    assert len(pairs) > 20
    assert (len(allpts) - 1) not in paired     # isolated pid never pairs


def test_flat_grid_chain_retires_after_bad_streak():
    # [Part 1.3a] zero-flow grid chains on flat interiors confirm
    # against Harris voter consensus as inconsistent (kf_err) every
    # keyframe: rows go carried and the chain RETIRES after
    # GRID_MAX_BAD_STREAK bad rows instead of lingering forever.
    pts = _lattice()
    n_h = len(pts) // 2
    b = tracks.SessionBuilder("flatret", "cat1")
    b.add_keyframe(0, _dets(pts[:n_h], kind="harris")
                   + _dets(pts, kind="grid"))
    allpts = pts[:n_h] + pts
    active = {r.point_id: (r.x, r.y) for r in b.rows}
    grid_pids = set(range(n_h, n_h + len(pts)))
    harris_cur = {pid: allpts[pid] for pid in range(n_h)}
    retired_at = None
    for kf, f in enumerate((8, 16, 24, 32), start=1):
        inc = {}
        for pid in range(n_h):
            x, y = harris_cur[pid]
            harris_cur[pid] = (x + 6.0, y)      # voters translate
            inc[pid] = (x + 6.0, y, 0.3)
        for pid in grid_pids:
            if pid in active:
                inc[pid] = (active[pid][0], active[pid][1], 0.0)  # zero flow
        rows = b.add_keyframe(
            f, _dets([harris_cur[pid] for pid in range(n_h)],
                     kind="harris"),
            incoming=inc, photo_deltas={pid: 0.0 for pid in inc})
        active = {r.point_id: (r.x, r.y) for r in rows}
        grows = [r for r in rows if r.is_grid]
        if grows:
            assert all(r.carried for r in grows)
        elif retired_at is None:
            retired_at = kf
    assert retired_at is not None and retired_at <= tracks.GRID_MAX_BAD_STREAK + 1
    assert not (grid_pids & set(active))


def test_interior_grid_pairs_via_global_consensus():
    # [Part 1.3a] a grid point far from all Harris voters (no local
    # consensus) still pairs when the global voter consensus
    # validates it (kf_err + majority inliers), unlike a Harris
    # point in the same position (test_isolated_...).
    pts = _lattice()
    lone = (600.0, 600.0)
    b = tracks.SessionBuilder("intgrid", "cat1")
    b.add_keyframe(0, _dets(pts, kind="harris")
                   + _dets([lone], kind="grid"))
    aff, _A = _affine_fn(rot_deg=15.0, shift=(5.0, 3.0))
    allpts = pts + [lone]
    inc = {}
    for pid, p in enumerate(allpts):
        ex, ey = aff(p)
        inc[pid] = (ex, ey, 0.3)
    rows = b.add_keyframe(
        8, _dets([aff(p) for p in pts], kind="harris"), incoming=inc,
        photo_deltas={pid: 0.35 for pid in inc})
    _rows, pairs = b.finalize()
    lone_pid = len(pts)
    assert lone_pid in {p.point_id for p in pairs}
    assert len(pairs) > 20


def test_grid_cell_corner_endpoint_claims_node_no_duplicate():
    # [Part 1.3b] endpoint at a lattice-cell corner (0.62r, 0.62r -
    # distance 0.88r < 0.9r tol) claims its nearest node: no
    # duplicate anchor chain spawns for that node at kf1.
    pts = _lattice()
    b = tracks.SessionBuilder("corner", "cat1")
    b.add_keyframe(0, _dets(pts, kind="grid"))
    aff, _A = _affine_fn(shift=(0.0, 0.0))
    inc = {}
    for pid, p in enumerate(pts):
        if pid == 0:
            inc[pid] = (p[0] + 0.62 * R, p[1] + 0.62 * R, 0.3)
        else:
            inc[pid] = (p[0], p[1], 0.3)
    rows = b.add_keyframe(8, _dets(pts, kind="grid"), incoming=inc,
                          photo_deltas={pid: 0.0 for pid in inc})
    kf1_pids = {r.point_id for r in rows if r.frame == 8}
    assert kf1_pids == set(range(len(pts)))   # no duplicate anchors
