"""Build Z8a.1 bug fixes (Step 2 of the Z8b programme):

1. dorsal.py parallel-flow shortcut CLOSED (no_rotation only via
   gyro witness); the adversarial translate+yaw scene abstains.
2. runner.py common_fate decoupled from drift_valid (planar/2D
   fallback + real transform under TRANSLATION_PARALLAX);
   drift_residual_px stays abstained under TRANSLATION_PARALLAX.
3. runner.py PlaceMap matching on cur_xy (_cv), not prev_xy.
4. visibility: geometric fraction (n_visible/n_cloud), sign-split
   attenuation in query_weighting/correspondence -- positive
   STRUCTURE LLR never reduced by visibility<1; negative softened;
   impostors (no visibility key) untouched.
"""

import numpy as np
import pytest

import mechanisms.motion_ego_rigidity.dorsal as dorsal
from mechanisms.contracts.contracts import CHANNELS, Place, PlaceMap, PlaceReadouts
from mechanisms.similarity_scoring.correspondence_score import _unified_channel_sum
from mechanisms.similarity_scoring.calibration import LLRCurve
from mechanisms.motion_ego_rigidity.dorsal import Flow, GlobalMotion, MotionField, motion_parallax_order
import mechanisms.similarity_scoring.query_weighting as QW
from mechanisms.motion_ego_rigidity.ego import EgoObs, EgoRegime
import mechanisms.orchestrator.runner as _runner_mod


# ------------------------------------------------------------------ #1

def _pm(anchors, extent=50.0):
    ids = [f"p{i}" for i in range(len(anchors))]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)),
                         (64.0, 64.0), extent, 0.0, 0.5, 0.0, 0.0, 3, 8)
                   for i, a in zip(ids, anchors))
    ro = tuple(PlaceReadouts(i, (0.0,) * 17, (0.0,) * 8, (0.0,) * 10,
                             (0.0,) * 24) for i in ids)
    return PlaceMap("v", "o", (64.0, 64.0), extent, extent, places, ro)


def _flow(pm, V):
    return MotionField(tuple(
        Flow(p.place_id, float(V[int(p.place_id[1:])][0]),
             float(V[int(p.place_id[1:])][1]), confidence=1.0)
        for p in pm.places))


def _two_plane(n=15, seed=0):
    rng = np.random.default_rng(seed)
    near = rng.uniform(48, 80, (n, 2))          # centred near subject
    far = rng.uniform(10, 118, (n, 2))
    anchors = np.vstack([near, far])
    inv = np.array([0.08] * n + [0.02] * n)    # near = high rho
    return _pm(anchors), anchors, inv, n


def test_z8a1_1_parallel_flow_abstains_without_gyro_witness():
    pm, anchors, inv, n = _two_plane()
    gm = GlobalMotion((64.0, 64.0))
    obs = EgoObs(EgoRegime.TRANSLATION_PARALLAX, True,
                 (0.99, np.eye(2), np.array([6.0, 0.0])),
                 parallax_observable=True, drift_valid=False)
    # pure lateral translation (parallel flow), depth-dependent rho
    out = motion_parallax_order(
        pm, _flow(pm, np.c_[100 * inv, np.zeros(len(anchors))]), gm, obs)
    assert not out.observable
    assert out.abstain_reason == "yaw_translation_ambiguity"
    assert out.ordinal_edges == ()


def test_z8a1_1_translate_plus_yaw_centred_near_never_inverts():
    pm, anchors, inv, n = _two_plane()
    gm = GlobalMotion((64.0, 64.0))
    obs = EgoObs(EgoRegime.TRANSLATION_PARALLAX, True,
                 (0.99, np.eye(2), np.array([6.0, 0.0])),
                 parallax_observable=True, drift_valid=False)
    # yaw component (~uniform 6px shift) + radial translation parallax
    V = (anchors - 64) * inv[:, None] + np.array([6.0, 0.0])
    out = motion_parallax_order(pm, _flow(pm, V), gm, obs)
    # correct (convergent branch) or clean abstain -- NEVER naive
    # edges with inverted near/far (the pre-Z8a.1 failure mode)
    if out.observable:
        frac_correct = np.mean([
            int(e.near_id[1:]) < n and int(e.far_id[1:]) >= n
            for e in out.ordinal_edges])
        assert frac_correct > 0.8
    else:
        assert out.ordinal_edges == ()


def test_z8a1_1_gyro_witness_recovers_correct_edges():
    pm, anchors, inv, n = _two_plane()
    gm = GlobalMotion((64.0, 64.0))
    obs = EgoObs(EgoRegime.TRANSLATION_PARALLAX, True,
                 (0.99, np.eye(2), np.array([6.0, 0.0])),
                 parallax_observable=True, drift_valid=False)
    out = motion_parallax_order(
        pm, _flow(pm, np.c_[100 * inv, np.zeros(len(anchors))]), gm, obs,
        gyro_omega=(0.0, 0.0))
    assert out.observable and out.ordinal_edges
    frac = np.mean([int(e.near_id[1:]) < n and int(e.far_id[1:]) >= n
                    for e in out.ordinal_edges])
    assert frac == 1.0


# ------------------------------------------------------------------ #4

def _curve():
    return LLRCurve("STRUCTURE", "same", (0.0, 0.5, 1.0),
                    (-2.0, 2.0), (10, 10), 0.0,
                    provenance={"test": "z8a1"})


def test_z8a1_4_visibility_never_reduces_positive_llr():
    rel = {ch: 1.0 for ch in CHANNELS}
    base = QW.condition_confidence(rel)
    vis = QW.condition_confidence(rel, visibility_fraction=0.4)
    assert vis["STRUCTURE"] == pytest.approx(0.4)     # scaled conf
    assert vis["_visibility"] == pytest.approx(0.4)
    curve = _curve()
    by_pos = {"STRUCTURE": 0.9}                       # LLR > 0
    by_neg = {"STRUCTURE": 0.1}                       # LLR < 0
    s_base_pos = _unified_channel_sum(by_pos, ("STRUCTURE",),
                                      {"STRUCTURE": curve}, {}, {}, base)
    s_vis_pos = _unified_channel_sum(by_pos, ("STRUCTURE",),
                                     {"STRUCTURE": curve}, {}, {}, vis)
    s_base_neg = _unified_channel_sum(by_neg, ("STRUCTURE",),
                                      {"STRUCTURE": curve}, {}, {}, base)
    s_vis_neg = _unified_channel_sum(by_neg, ("STRUCTURE",),
                                     {"STRUCTURE": curve}, {}, {}, vis)
    assert s_base_pos > 0 and s_vis_pos == pytest.approx(s_base_pos)
    assert s_base_neg < 0 and s_vis_neg == pytest.approx(0.4 * s_base_neg)
    # impostor path (no _visibility key): bit-identical to base
    imp = dict(base)
    s_imp = _unified_channel_sum(by_pos, ("STRUCTURE",),
                                 {"STRUCTURE": curve}, {}, {}, imp)
    assert s_imp == pytest.approx(s_base_pos)


def test_z8a1_4_visibility_nan_clamps_zero_and_stays_finite():
    rel = {ch: 0.5 for ch in CHANNELS}
    dirty = QW.condition_confidence(rel, visibility_fraction=float("nan"))
    assert dirty["STRUCTURE"] == 0.0
    assert dirty["_visibility"] == 0.0
    assert all(np.isfinite(v) for v in dirty.values())


# --------------------------------------------------------------- #2/#3

def test_z8a1_2_common_fate_not_gated_on_drift_valid():
    src = open(_runner_mod.__file__).read()
    block = src[src.index("field = _dorsal.tracked(pm, disp)"):
                src.index("# motion parallax on RAW flow")]
    assert "drift_valid" not in block.split("_cf_ok =")[0].split("results = []")[-1] \
        or "_cf_ok = ego_obs is not None" in block
    assert "_cf_ok = ego_obs is not None" in block
    assert "if _cf_ok:" in block
    # TRANSLATION_PARALLAX passes the real transform, planar fallback
    # identity (None) -- drift_valid is never the gate any more.
    assert "EgoRegime.TRANSLATION_PARALLAX" in block


def test_z8a1_3_place_matching_uses_cur_xy():
    src = open(_runner_mod.__file__).read()
    i = src.index("_d2 = float(np.linalg.norm(_anc - _cv))")
    assert i > 0
    # the old prev-based match is gone from the bg-anchor loop
    assert "_anc - _pv" not in src[i - 2000:i + 200]


# ------------------------------------------------------------------ #6

from mechanisms.figure.figure import filter_seed_points


def _border_scene(n_subj=3, n_bord=6):
    rng = np.random.default_rng(0)
    subj = np.c_[rng.uniform(95, 115, n_subj), rng.uniform(95, 115, n_subj)]
    bord = np.c_[rng.uniform(15, 30, n_bord), rng.uniform(15, 30, n_bord)]
    pts = np.vstack([subj, bord])
    lab = np.vstack([np.tile([30.0, 25.0, 20.0], (n_subj, 1)),
                     np.tile([62.0, 2.0, -1.0], (n_bord, 1))])
    return pts, lab, n_subj


_MODES = [(np.array([60.0, 0.0, 0.0]), 0.45),
          (np.array([80.0, -5.0, 5.0]), 0.30)]


def test_z8a1_6_border_app_rejects_dominant_border_seeds():
    pts, lab, n_subj = _border_scene()
    kept, info = filter_seed_points(pts, None, lab, border_modes=_MODES)
    assert info["border_app"] == "applied"
    assert info["n_border_app_rejected"] == 6
    assert len(kept) == n_subj
    assert np.all(kept[:, 0] > 90)          # only subject cluster kept
    assert info["seed_points"] == [[float(x), float(y)] for x, y in kept]


def test_z8a1_6_border_app_abstains_subject_fills_frame():
    # one dominant mode covering most of the strip AND matching
    # most survivors -> that mode may BE the subject -> abstain.
    pts, lab, n_subj = _border_scene(n_subj=2, n_bord=8)
    modes = [(np.array([60.0, 0.0, 0.0]), 0.85)]
    kept, info = filter_seed_points(pts, None, lab, border_modes=modes)
    assert info["border_app"] == "abstained_subject_fills_frame"
    assert info["n_border_app_rejected"] == 0
    assert np.all(kept[:, 0] < 40)          # majority cluster unharmed


def test_z8a1_6_border_app_fallback_keeps_all_matching_subject():
    # subject appearance == border appearance (white subject on
    # white surround): witness must NOT empty the seed set.
    pts, lab, n_subj = _border_scene(n_subj=5, n_bord=0)
    lab = np.tile([62.0, 2.0, -1.0], (5, 1))
    kept, info = filter_seed_points(pts, None, lab, border_modes=_MODES)
    assert info["border_app"] == "applied_fallback_kept"
    assert len(kept) == 5


def test_z8a1_6_border_app_absent_without_modes():
    pts, lab, n_subj = _border_scene()
    kept, info = filter_seed_points(pts, None, lab)
    assert info["border_app"] == "absent"
    assert info["n_border_app_rejected"] == 0


def test_z8a1_6_border_app_applies_at_plurality_share():
    # cat1-t53-like: top mode plurality (0.51 of strip) with a
    # background-majority candidate pool must NOT trip the
    # fills-frame guard (threshold is 0.75 dominance).
    pts, lab, n_subj = _border_scene(n_subj=3, n_bord=6)
    modes = [(np.array([60.0, 0.0, 0.0]), 0.51),
             (np.array([80.0, -5.0, 5.0]), 0.22)]
    kept, info = filter_seed_points(pts, None, lab, border_modes=modes)
    assert info["border_app"] == "applied"
    assert len(kept) == n_subj
