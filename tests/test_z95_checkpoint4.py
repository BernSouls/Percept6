"""[Build Z9.5 Checkpoint 4] regression pins for the two CP1/CP2
split-path regressions surfaced by the CP4 full-suite run.

1. F15 winsorize (p6ext/rigidity._affine_cost): CP2's fractional
   trim (best 90%, dof 2*ceil(0.9n)-6) broke genuine hinge
   detection (test_closed_loop_z3 split slipped t=4 -> t=5;
   trimmed sum is not chi2(2k-6) and a hinge's misfit lives in
   the trimmed tail).  Replaced by winsorizing r^2 at 25 (5
   sigma): gross outliers bounded, genuine misfit untouched.

2. Stage2 founding-cohort + honest sigma (p6ext/runner):
   CP1's wider candidate admission + track-current anchors
   collapsed Stage-2 hinge detection (test_build_v articulated
   + test_build_r hinge never split): late-enrolled pins carry
   bent-epoch canon diluting the chi2, and the sigma=2.0 floor
   (calibrated to Z9 anchor-lag jitter ~1.6px; current jitter
   ~0.3px) deflated whitened residuals.  Fixes: test cohort =
   founding-epoch pins (_founding_cohort, the Stage-2 analogue
   of F15 epochs); sigma floor 2.0 -> 1.0 with the enrollment
   cov_ref lateral / baseline conventions aligned to 1.0 (1.4 was
   tried and starved the 30-frame hinge gate -- see runner).
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
cv2.setNumThreads(1)


# ---------------------------------------------------------- F15 winsorize
def test_f15_winsorize_preserves_hinge_power():
    from mechanisms.motion_ego_rigidity.rigidity import Persist, rigidity_2d_test
    rng = np.random.default_rng(0)
    x = np.r_[np.linspace(-50, -3, 15), np.linspace(3, 50, 15)]
    base = np.c_[x, rng.uniform(-20, 20, 30)] + 64.0

    def bent(k):
        pts = base.copy()
        pts[15:, 0] += 8.0 * k
        return pts

    # k=2 (16px relative drift): untrimmed p ~ 3e-5 (CP1 semantics);
    # CP2's fractional trim read rigid (p=0.21) -- the regression.
    out = rigidity_2d_test("part", bent(0), bent(2),
                           [f"t{i}" for i in range(30)], Persist(1))
    assert out.verdict == "non_rigid"
    # small drift stays rigid (winsorize did not inflate power).
    out1 = rigidity_2d_test("part", bent(0), bent(1),
                            [f"t{i}" for i in range(30)], Persist(1))
    assert out1.verdict == "rigid"


def test_f15_winsorize_bounds_gross_outliers():
    from mechanisms.motion_ego_rigidity.rigidity import _affine_cost
    rng = np.random.default_rng(0)
    ref = rng.uniform(0, 100, (30, 2))
    cur = ref + rng.normal(0, 0.3, ref.shape)
    c0, n0 = _affine_cost(ref, cur, 2.0)
    cur[0] += 80.0            # one gross outlier track
    c1, n1 = _affine_cost(ref, cur, 2.0)
    # [Phase A3a] contract change: a gross outlier (r^2 > cap2) is
    # EXCLUDED (<=10% of tracks) and n_keep shrinks so call-site
    # dof 2*n_keep-6 stays calibrated -- keeping n=30 here is
    # exactly what let two capped outliers (+50) flip rigid parts
    # at calibrated noise.  The cost stays bounded either way.
    assert n0 == 30 and n1 == 29
    assert c1 - c0 <= 40.0
    # >10% gross outliers: nothing excluded (winsorized cost
    # stands, CP4 hinge contract) and each adds at most cap2.
    cur2 = cur.copy()
    cur2[1:7] += 80.0
    c2, n2 = _affine_cost(ref, cur2, 2.0)
    assert n2 == 30
    assert c2 - c0 <= 6 * 25.0 + 40.0


# ------------------------------------------------- founding cohort helper
def test_founding_cohort_restriction():
    from mechanisms.motion_ego_rigidity.ego_cohort import _founding_cohort
    tids = [f"t{i}" for i in range(12)] + [f"u{i}" for i in range(10)]
    ep = {**{f"t{i}": 1 for i in range(12)},
          **{f"u{i}": 20 for i in range(10)}}
    c = _founding_cohort(tids, ep, 1, min_n=8)
    assert len(c) == 12 and all(t.startswith("t") for t in c)
    # founding group too small -> chronological expansion to >= 8.
    ep2 = {"a": 1, "b": 1, "c": 2, "d": 2, "e": 2,
           "f": 3, "g": 3, "h": 3, "i": 3, "j": 3, "k": 3, "l": 3}
    c2 = _founding_cohort(list(ep2), ep2, 1, min_n=8)
    # [Phase A3d] fold cap: founding + next epoch ONLY (2 + 3);
    # reaching min_n across 3 epochs silently re-mixed epochs.
    assert set(c2) == {"a", "b", "c", "d", "e"}
    ep3 = {"a": 1, "b": 1, "c": 2, "d": 2, "e": 2, "f": 2, "g": 2,
           "h": 2, "i": 9}
    c3 = _founding_cohort(list(ep3), ep3, 1, min_n=8)
    assert set(c3) == {"a", "b", "c", "d", "e", "f", "g", "h"}
    # no epoch info -> legacy all-pins; split-child same-epoch -> all.
    assert _founding_cohort(tids, {}, None) == tids
    ep4 = {t: 25 for t in tids}
    assert len(_founding_cohort(tids, ep4, 25)) == len(tids)
    assert _founding_cohort([], {}, None) == []


# ------------------------------------------- _stage2_test_part cohort+sigma
def _fake_runner_with_part(n_found=10, n_late=10):
    from types import SimpleNamespace as NS
    from mechanisms.orchestrator.runner import Stage1Runner
    from mechanisms.motion_ego_rigidity.rigidity import Persist
    r = Stage1Runner([], enable_stage2=True)
    r.controller.step = lambda obs_list: "t"
    r.focal_px = 110.0
    r._image = np.zeros((128, 128, 3), np.uint8)
    rng = np.random.default_rng(1)
    canon, epochs, meas, rec = {}, {}, {}, {}
    for i in range(n_found + n_late):
        tid = f"t{i}"
        X = np.array([-0.8 + 1.6 * (i % 10) / 9.0,
                      -0.6 + 1.2 * (i // 10) / 1.0, 3.4])
        canon[tid] = X
        epochs[tid] = 1 if i < n_found else 20
        uv = (64.0 + 30.0 * X[0], 64.0 + 30.0 * X[1])
        meas[tid] = (NS(anchor=uv), 3.4, None)
        rec[tid] = (1.0, np.array([0.1, 0.0]))   # small tracker resid
    r._parts["part"] = {"canon": canon, "persist": Persist(3),
                        "canon_epoch": epochs, "_founded_at": 1,
                        "baseline": 1.0}
    pm = NS(centroid=(64.0, 64.0), extent=2.0)
    return r, meas, rec, pm


def test_stage2_test_part_uses_founding_cohort_and_sigma_floor():
    r, meas, rec, pm = _fake_runner_with_part()
    tids = list(meas)
    r._stage2_test_part("part", tids, meas, rec, pm)
    rig = [e for e in r.stage2_log if e.get("kind") == "rigidity"]
    assert rig
    last = rig[-1]
    assert last["n_all"] == 20
    # [Phase A3d] the fake founding cohort is a single bottom row
    # (y-span 0 of 1.2): the hinge-coverage guard extends it to
    # the full part (logged) instead of testing one-sided blind.
    # Cohort purity itself is pinned directly on _founding_cohort
    # in test_founding_cohort_restriction above.
    assert any(e.get("why") == "cohort_coverage_expand" for e in rig)
    assert last["n"] == 20
    assert last["sigma"] == 1.0            # recalibrated floor


def test_stage2_enroll_records_epoch():
    from types import SimpleNamespace as NS
    from mechanisms.orchestrator.runner import Stage1Runner
    r = Stage1Runner([], enable_stage2=True)
    r.controller.step = lambda obs_list: "t"
    r._image = np.zeros((128, 128, 3), np.uint8)
    r.focal_px = 110.0
    r.frame_log = [{}] * 7                 # pretend frame 7
    place = NS(anchor=(64.0, 64.0))
    r._stage2_enroll("tk", place, 3.4, "tracked:7", sigma_z=None)
    part = r._parts["part"]
    assert "tk" in part["canon"]
    assert part["canon_epoch"]["tk"] == 7
    assert part["_founded_at"] == 7
