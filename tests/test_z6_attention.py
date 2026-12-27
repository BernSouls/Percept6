"""[Build Z6] memory-verified attention tests.

Covers: (1) pause-hold multi-cue incl. one-cue abstention,
(2) single-cue corruption cannot falsely relax/hold,
(3) false-lock rejection with margin + anti-poisoning,
(4) pose keyframe admitted -> continues holding,
(5) full occlusion/departure -> honest relax/abstain,
(6) common-fate border-outlier cluster split (cat1 t26 pattern),
(7) non-cat synthetic object.  Plus the runner memory-verified
seeding expansion (cat1 t19 defect mechanism) and config hygiene.

Cue cosines are engineered exactly (per-row rotation toward an
orthogonalised neighbour) so medians land on designed values.
"""
from types import SimpleNamespace as _NS

import numpy as np
import pytest

from p6ext.memory_attention import (ALL_CUES, AttentionConfig,
                                    MemoryAttention, PlaceSnapshot,
                                    score_against)


def _rng_rows(rng, n, d):
    v = rng.normal(0, 1, (n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _toward(ref_rows, cos_t):
    """Rows with exact per-row cosine ``cos_t`` to ref_rows."""
    n = len(ref_rows)
    out = np.empty_like(ref_rows)
    for i in range(n):
        r = ref_rows[i]
        q = ref_rows[(i + 1) % n].copy()
        q = q - (q @ r) * r
        nq = np.linalg.norm(q)
        q = q / nq if nq > 1e-9 else r.copy()
        out[i] = cos_t * r + np.sqrt(max(0.0, 1.0 - cos_t ** 2)) * q
    return out


def _grid(cx=100.0, cy=100.0, nx=8, ny=5, step=14.0):
    return np.array([(cx + (i - (nx - 1) / 2) * step,
                      cy + (j - (ny - 1) / 2) * step)
                     for j in range(ny) for i in range(nx)], float)


def _snap(anchors, mats, sup=28.0, gated=True):
    return PlaceSnapshot(np.asarray(anchors, float),
                         {c: np.asarray(m, float) for c, m in mats.items()},
                         float(sup), bool(gated))


def _bank_with(ref_mats, anchors, sup=28.0):
    ma = MemoryAttention()
    assert ma.freeze_anchor(_snap(anchors, ref_mats, sup))
    return ma


def _cand(ref_anchors, ref_mats, cue_cos, matched_frac=1.0, sup=28.0,
          gated=True):
    """Candidate snapshot with designed per-cue cosines; anchors of
    the unmatched tail are shifted far away (coverage control)."""
    n = len(ref_anchors)
    k = int(round(matched_frac * n))
    anch = np.array(ref_anchors, float).copy()
    anch[k:] += np.array([1000.0, 0.0])
    mats = {c: _toward(ref_mats[c], cue_cos[c]) for c in ref_mats}
    return _snap(anch, mats, sup, gated)


HEALTHY = {"COLOUR": 0.91, "SURFACE": 0.91, "BOUNDARY": 0.91,
           "STRUCTURE": 0.91}
WRONG = {"COLOUR": 0.95, "SURFACE": 0.83, "BOUNDARY": 0.56,
         "STRUCTURE": 0.38}   # cat5 t238 trace values, verbatim


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(11)
    anch = _grid()
    mats = {c: _rng_rows(rng, len(anch), 24)
            for c in ("COLOUR", "SURFACE", "BOUNDARY", "STRUCTURE")}
    return anch, mats


# --------------------------------------------------------------- (1)
def test_pause_hold_multicue_with_one_cue_abstention(scene):
    anch, mats = scene
    ma = _bank_with(mats, anch)
    cand = _cand(anch, mats, HEALTHY)
    v = ma.verify(cand)
    assert v.action == "hold" and v.reason == "verified"
    assert v.median_score > 0.85 and v.n_matched >= 8
    # STRUCTURE abstains honestly (zero rows -> no measurable cosine)
    mats2 = dict(mats)
    cand2_mats = {c: cand.mats[c].copy() for c in cand.mats}
    cand2_mats["STRUCTURE"][:] = 0.0
    cand2 = _snap(cand.anchors, cand2_mats)
    v2 = ma.verify(cand2)
    assert v2.cue_scores["STRUCTURE"] is None
    assert v2.action == "hold"


# --------------------------------------------------------------- (2)
def test_single_cue_corruption_cannot_flip_decision(scene):
    anch, mats = scene
    ma = _bank_with(mats, anch)
    for cue in ("COLOUR", "SURFACE", "BOUNDARY", "STRUCTURE"):
        bad = dict(HEALTHY); bad[cue] = 0.0
        v = ma.verify(_cand(anch, mats, bad))
        assert v.action == "hold", (cue, v)
        badw = dict(WRONG); badw[cue] = 0.0
        vw = ma.verify(_cand(anch, mats, badw, matched_frac=0.6))
        # corrupted wrong lock must never be held (relax or veto)
        assert vw.action in ("relax", "veto"), (cue, vw)
    # coverage corruption: healthy keeps holding, wrong keeps relaxing
    vh = ma.verify(_cand(anch, mats, HEALTHY, matched_frac=0.5))
    assert vh.action == "hold"
    vw = ma.verify(_cand(anch, mats, WRONG, matched_frac=0.25))
    assert vw.action in ("relax", "veto")
    # abstention corruption (cue unreadable) never fabricates a verdict
    zero = {c: np.zeros_like(m) for c, m in mats.items()}
    vz = ma.verify(_snap(anch, zero))
    assert vz.action == "abstain"


# --------------------------------------------------------------- (3)
def test_false_lock_rejection_margin_and_antipoison(scene):
    anch, mats = scene
    cfg = AttentionConfig()
    ma = _bank_with(mats, anch)
    wrong = _cand(anch, mats, WRONG, matched_frac=0.6)
    v = ma.verify(wrong)
    assert v.action == "relax"
    assert v.median_score < cfg.tau_relax_median
    healthy_v = ma.verify(_cand(anch, mats, HEALTHY))
    assert healthy_v.median_score > cfg.tau_relax_median
    # sway-like frame: verifies moderately (0.75) and is layout-distinct,
    # but below the admission bar -> never enters the bank
    sway_cos = {c: 0.75 for c in HEALTHY}
    sway = _cand(anch, mats, sway_cos, matched_frac=0.7)
    ok, sv, distinct = ma.consider_admission(sway)
    assert ok is False and ma.bank_size == 1
    assert sv.median_score < cfg.admit_median_min
    # and the wrong lock is still caught afterwards (no poisoning)
    assert ma.verify(wrong).action == "relax"


# --------------------------------------------------------------- (4)
def test_pose_keyframe_admitted_then_holds(scene):
    anch, mats = scene
    ma = _bank_with(mats, anch)
    # pose-2: 70% of the anchor layout re-selected nearby (identical
    # descriptors -> verifies strongly), 30% new far region carrying
    # new descriptors (distinctness source).
    rng = np.random.default_rng(23)
    n = len(anch)
    k = int(0.7 * n)
    new_anch = anch.copy()
    new_anch[:k] += np.array([3.0, -2.0])
    far = anch[: n - k] + np.array([260.0, 190.0])
    pose2_anch = np.vstack([new_anch[:k], far])
    new_mats = {c: _rng_rows(rng, n - k, 24) for c in mats}
    pose2_mats = {c: np.vstack([mats[c][:k], new_mats[c]])
                  for c in mats}
    pose2 = _snap(pose2_anch, pose2_mats)
    ok, v, distinct = ma.consider_admission(pose2)
    assert ok is True and ma.bank_size == 2
    assert distinct >= ma.cfg.admit_distinct_min
    # candidate living only in the new pose region: the anchor alone
    # cannot verify it, the admitted keyframe holds it.
    cand3 = _snap(far + np.array([2.0, 1.0]),
                  {c: new_mats[c] for c in mats})
    v_full = ma.verify(cand3)
    assert v_full.action == "hold" and v_full.best_kf == 1
    ma_anchor_only = _bank_with(mats, anch)
    v_anchor = ma_anchor_only.verify(cand3)
    assert v_anchor.action != "hold"


# --------------------------------------------------------------- (5)
def test_occlusion_and_departure_honest(scene):
    anch, mats = scene
    ma = _bank_with(mats, anch)
    # departure: candidate anchors nowhere near the bank -> abstain
    far_anch = anch + np.array([900.0, 700.0])
    v = ma.verify(_snap(far_anch, mats))
    assert v.action == "abstain" and v.reason == "too_few_pairs"
    # full occlusion: occluder descriptors at remembered locations
    occ_cos = {c: 0.0 for c in HEALTHY}
    v2 = ma.verify(_cand(anch, mats, occ_cos))
    assert v2.action in ("relax", "veto")
    # no bank yet -> abstain, never a fabricated hold
    v3 = MemoryAttention().verify(_cand(anch, mats, HEALTHY))
    assert v3.action == "abstain" and v3.reason == "no_bank"
    # [Build Z7e regime contract] cross-regime candidate with
    # identical patch-local descriptors VERIFIES on the comparable
    # cues (STRUCTURE abstains cross-regime; verdict stays honest
    # via regime_guarded).  Wholesale regime abstention was the bug
    # that forced harness-side snapshot-flag flips: live ungated
    # builds are a legitimate production regime.
    v4 = ma.verify(_cand(anch, mats, HEALTHY, gated=False))
    assert v4.action == "hold" and v4.regime_guarded
    assert v4.cue_scores.get("STRUCTURE") is None
    assert v4.cue_scores.get("COLOUR") is not None
    # ...but genuinely different descriptors still never verify,
    # cross-regime or not (no fabricated matches).
    v5 = ma.verify(_cand(anch, mats, {c: 0.0 for c in HEALTHY},
                         gated=False))
    assert v5.action != "hold"


# --------------------------------------------------------------- (6)
def test_common_fate_border_outlier_cluster_split():
    from matching.m70.dorsal import Component, _rigidity_split
    pts, vels, ids = [], [], []
    # head cluster A: tight grid, coherent velocity 2.0
    for j in range(3):
        for i in range(4):
            pts.append((50.0 + 8 * i, 46.0 + 8 * j)); vels.append(2.0)
            ids.append(f"A{len(ids)}")
    # gradual chain descending the frame, velocity ramping 1.8 -> 0.4
    for k in range(8):
        pts.append((58.0, 84.0 + 16 * k)); vels.append(1.8 - 0.2 * k)
        ids.append(f"C{k}")
    # border outlier cluster B at the frame bottom edge, slow velocity
    for i in range(4):
        pts.append((30.0 + 18 * i, 224.0)); vels.append(0.3)
        ids.append(f"B{i}")
    residual = [_NS(vx=v, vy=0.0) for v in vels]
    comp = Component(tuple(ids), (50.0, 120.0), (0.0, 0.0, 100.0, 228.0),
                     (1.0, 0.0))
    out = _rigidity_split([comp], pts, residual, ids, floor=0.75)
    a_ids = {i for i in ids if i.startswith("A")}
    b_ids = {i for i in ids if i.startswith("B")}
    for c in out:
        assert not (set(c.place_ids) & a_ids
                    and set(c.place_ids) & b_ids), c.place_ids
    assert len(out) >= 2


# --------------------------------------------------------------- (7)
def test_noncat_synthetic_object():
    rng = np.random.default_rng(5)
    anch = _grid(cx=500.0, cy=380.0, nx=5, ny=4, step=22.0)
    mats = {c: _rng_rows(rng, len(anch), 16)
            for c in ("COLOUR", "SURFACE", "BOUNDARY", "STRUCTURE")}
    ma = _bank_with(mats, anch, sup=12.0)
    v = ma.verify(_cand(anch, mats, HEALTHY, sup=12.0))
    assert v.action == "hold"
    v2 = ma.verify(_cand(anch, mats, WRONG, matched_frac=0.6, sup=12.0))
    assert v2.action == "relax"


# ------------------------------------------------- runner integration
def _stub_pm(anchors, mats_rows, support=28.0):
    places = [_NS(anchor=tuple(map(float, a)), place_id=f"p{i}")
              for i, a in enumerate(anchors)]
    readouts = [_NS(structure=tuple(map(float, mats_rows["STRUCTURE"][i])),
                    colour=tuple(map(float, mats_rows["COLOUR"][i])),
                    surface=tuple(map(float, mats_rows["SURFACE"][i])),
                    boundary=tuple(map(float, mats_rows["BOUNDARY"][i])))
                for i in range(len(anchors))]
    return _NS(places=places, readouts=readouts,
               support_radius=float(support))


def test_runner_memory_expansion_widens_seed_region(scene):
    """Defect-2 mechanism: belief points only on the moving paw must
    not plunge the seeded region; bank-verified places widen it."""
    from p6ext.memory_attention import AttentionConfig, try_snapshot
    from p6ext.runner import Stage1Runner
    anch, mats = scene
    r = Stage1Runner([], enable_motion_gated_places=True,
                     enable_z5_fixes=True)
    r._pm = _stub_pm(anch, mats)
    r._z5_pm_gated = True
    snap = try_snapshot(r._pm, True, AttentionConfig())
    # [Build Z7f] runner attn carries floor + warm-up: drive the
    # identical snapshot through the 3-frame streak.
    _attn = r._get_attn()
    assert snap is not None and any(
        _attn.freeze_anchor(snap) for _ in range(3))
    paw = [(float(88 + (i % 4) * 8), float(132 + (i // 4) * 3))
           for i in range(12)]
    r.last_top_down_belief = _NS(active=True, expected_fg_points=paw)
    r._z4_last_region = None
    r._z4_gate_calls = 0
    r._z4_max_extent = 300.0
    r._z4_region_extent = 90.0
    region, _fgm, _g = r._z4_motion_gate(None)
    assert region is not None
    # grid centre y=100; paw-only seeding would centre near y=135.
    assert region[1] < 115.0, region
    assert r.last_attention_verdict is not None
    assert r.last_attention_verdict.action == "hold"


def test_config_carries_all_thresholds():
    cfg = AttentionConfig()
    assert cfg.tau_relax_median == 0.62
    assert cfg.tau_veto_median == 0.55
    assert cfg.max_keyframes == 5
    assert cfg.coast_horizon_calls == 90
    assert {c for c, _ in cfg.warn_floors} == set(ALL_CUES)
    rng = np.random.default_rng(3)
    anch = _grid()
    mats = {c: _rng_rows(rng, len(anch), 24) for c in HEALTHY}
    ps = score_against(_snap(anch, mats), _snap(anch, mats), cfg)
    assert ps.median == pytest.approx(1.0)
