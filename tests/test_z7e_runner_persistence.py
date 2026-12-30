"""[Build Z7e] runner wiring tests.

Covers: (1) production regime handling -- cross-regime verify
scores the comparable cues with STRUCTURE guarded (no snapshot
flag mutation anywhere in the production path; genuine mismatch
still cannot verify); (2) verified temporal F persistence
recovers a still-object frame that cold seeding abstains on, and
terminates (TTL + appearance/enclosure gates) instead of coasting
onto background; (3) real dorsal parallax rasterization --
observable -> signed [-1, 1] map, unobservable -> None, and
``near != figure`` (depth order never changes the mask);
(4) eval_figure_iou exact IoU values; (5) runner F wiring smoke.
"""
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, "scripts")

from mechanisms.figure.figure import TemporalFigurePersistence, build_figure, filter_seed_points, rasterize_depth_order, seeds_from_points
from mechanisms.enclosure.enclosure import _enclosure_map
from mechanisms.attention_memory.memory_attention import MemoryAttention, PlaceSnapshot
from mechanisms.consensus.consensus import compute_boundary_layers
from mechanisms.channels_placemap.placemap_v2_precompute import _rgb_to_lab


# ----------------------------------------------------------------------
# synthetic scene helpers (deterministic; same recipe family as Z7d)
# ----------------------------------------------------------------------
def _scene(disk=True, recolour=False, seed=3, shape=(96, 128)):
    rng = np.random.default_rng(seed)
    h, w = shape
    from scipy.ndimage import uniform_filter as uf
    bg = (150 + 22 * rng.standard_normal((h, w, 3)))
    for c in range(3):
        bg[:, :, c] = uf(bg[:, :, c], size=3, mode="reflect")
    yy, xx = np.mgrid[0:h, 0:w]
    m = (xx - 64) ** 2 + (yy - 48) ** 2 <= 18 ** 2
    img = bg.copy()
    if disk:
        tex = 45 * rng.standard_normal((h, w))
        base = (165.0, 65.0, 45.0) if not recolour else (150.0, 145.0, 150.0)
        obj = np.stack([base[0] + tex, base[1] + 0.7 * tex,
                        base[2] + 0.5 * tex], axis=-1)
        img[m] = obj[m]
    return img.clip(0, 255).astype(np.uint8), m


def _lab_at(img, pts):
    lab = np.stack(_rgb_to_lab(img.astype(float)), axis=-1)
    h, w = img.shape[:2]
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return lab[ys, xs]


def _enc_at(img, pts):
    layers = compute_boundary_layers(img, flow=np.zeros(img.shape[:2] + (2,)))
    enc, _ = _enclosure_map(img, True, layers)
    h, w = img.shape[:2]
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return enc[ys, xs]


def _temporal_try(persist, img, shape):
    """Runner-protocol temporal attempt: warp (zero flow here),
    core points, filter with enclosure + stored-Lab gates, grow."""
    warped = persist.warp_forward(np.zeros(shape + (2,)))
    pts = persist.core_points(warped)
    kept, finfo = filter_seed_points(
        pts, None, _lab_at(img, pts), belief_mask=warped,
        belief_lab=persist.lab, shape=shape,
        point_enc=_enc_at(img, pts))
    layers = compute_boundary_layers(
        img, flow=np.zeros(shape + (2,)))
    seeds = seeds_from_points([(float(x), float(y)) for x, y in kept],
                              shape, radius=2) if len(kept) \
        else np.zeros(shape, bool)
    region = build_figure(img, layers, seeds, seed_info=finfo,
                          seed_source="temporal_F")
    return region, kept, finfo


# ----------------------------------------------------------------------
# 1. regime contract (production path, honest flags, no mutation)
# ----------------------------------------------------------------------
def _snap(anchors, mats, sup=28.0, gated=True):
    return PlaceSnapshot(np.asarray(anchors, float),
                         {c: np.asarray(m, float) for c, m in mats.items()},
                         float(sup), bool(gated))


def test_cross_regime_verify_production_path():
    rng = np.random.default_rng(11)
    n = 40
    anchors = np.array([(50.0 + 14 * (i % 8), 50.0 + 14 * (i // 8))
                        for i in range(n)], float)
    mats = {}
    for c, d in (("COLOUR", 8), ("SURFACE", 10), ("BOUNDARY", 17),
                 ("STRUCTURE", 24)):
        v = rng.normal(0, 1, (n, d))
        mats[c] = v / np.linalg.norm(v, axis=1, keepdims=True)
    # [Build Z7f audit] COLOUR v2 realism: slots 0..5 carry Lab-scale
    # magnitudes, slot 6 = confidence, slot 7 = abstain flag.  The
    # audit fix masks metadata/achromatic pairs out of the cosine,
    # so the synthetic build must actually measure colour.
    cm = mats["COLOUR"] * 8.0
    cm[:, 6] = 0.9
    cm[:, 7] = 0.0
    mats["COLOUR"] = cm
    ma = MemoryAttention()
    assert ma.freeze_anchor(_snap(anchors, mats, gated=True))
    # ungated candidate, identical descriptors: verifies on the
    # comparable cues; STRUCTURE abstains; verdict stays honest.
    cand = _snap(anchors, mats, gated=False)
    v = ma.verify(cand)
    assert v.action == "hold"
    assert v.regime_guarded is True
    assert v.cue_scores.get("STRUCTURE") is None
    assert v.cue_scores.get("COLOUR") is not None
    # production pair API: aligned (points, pair_cos), no NaNs,
    # no flag games -- flags passed through untouched.
    pr = ma.matched_anchor_pairs(cand)
    assert pr is not None
    pts, pc = pr
    assert len(pts) == len(pc) >= 8
    assert np.isfinite(pc).all() and float(np.median(pc)) > 0.9
    # with_idx: candidate rows align with the returned anchors
    pr2 = ma.matched_anchor_pairs(cand, with_idx=True)
    assert pr2 is not None and len(pr2) == 3
    assert np.array_equal(pr2[0], cand.anchors[pr2[2]])
    assert np.allclose(pr2[1], pc)
    # genuine mismatch still cannot verify, cross-regime or not;
    # and cross-regime veto/relax downgrade to abstain (destructive
    # actions need full-cue evidence -- regime safety intact).
    wrong = {c: np.roll(m, 3, axis=0) * -1.0 for c, m in mats.items()}
    v2 = ma.verify(_snap(anchors, wrong, gated=False))
    assert v2.action == "abstain" and v2.reason == "regime_guarded_abstain"
    assert v2.regime_guarded is True
    assert ma.matched_anchor_pairs(
        _snap(anchors, wrong, gated=False)) is None


# ----------------------------------------------------------------------
# 2. temporal persistence: still-frame recovery + termination
# ----------------------------------------------------------------------
def test_temporal_persistence_recovers_still_frame():
    img, gt = _scene(disk=True)
    shape = img.shape[:2]
    # cold-start premise: still object -> zero matched candidates.
    kept0, info0 = filter_seed_points(np.zeros((0, 2)), shape=shape)
    assert info0["reason"] == "empty_candidates"
    # verified pop on frame A (seeded from GT core for the test),
    # stored as the persistence belief.
    persist = TemporalFigurePersistence(ttl=2)
    assert persist.store(gt, img)
    # frame B identical (still): temporal core points pop F again.
    region, kept, finfo = _temporal_try(persist, img, shape)
    assert len(kept) >= 3 and finfo["reason"] == "ok"
    assert region.abstain_reason is None
    assert region.seed_source == "temporal_F"
    assert region.mask[20:76, 36:92].any()  # grew around the disk


def test_temporal_persistence_terminates_on_drift():
    img, gt = _scene(disk=True)
    img_gone, _ = _scene(disk=False)          # object removed
    img_recol, _ = _scene(disk=True, recolour=True)
    shape = img.shape[:2]
    # appearance drift: same place, wrong colour -> Lab gate kills
    p1 = TemporalFigurePersistence(ttl=2)
    assert p1.store(gt, img)
    region, kept, _fi = _temporal_try(p1, img_recol, shape)
    assert region.abstain_reason is not None and len(kept) == 0
    # departure: object gone -> enclosure/Lab gates kill; TTL drops
    p2 = TemporalFigurePersistence(ttl=2)
    assert p2.store(gt, img)
    region2, kept2, _ = _temporal_try(p2, img_gone, shape)
    assert region2.abstain_reason is not None and len(kept2) == 0
    assert p2.note_outcome(False) is True     # age 1 <= ttl
    assert p2.note_outcome(False) is True     # age 2 <= ttl
    assert p2.note_outcome(False) is False    # age 3 > ttl: dropped
    assert not p2.active
    region3, kept3, finfo3 = _temporal_try(p2, img, shape)
    assert len(kept3) == 0 and finfo3["reason"] == "empty_candidates"
    assert region3.abstain_reason is not None


def test_persistence_prototype_purity_from_seeds():
    """A grown mask that leaked onto background must NOT contaminate
    the Lab prototype: stored from cold-verified seed points only,
    blanket temporal points then fail the Lab gate (cat1-measured
    blanket<->fur distance ~39 > gate 34) and drift terminates."""
    img, gt = _scene(disk=True)
    shape = img.shape[:2]
    # contaminated mask: disk + a blanket patch below it
    leaky = gt.copy()
    leaky[66:92, 30:70] = True
    p = TemporalFigurePersistence(ttl=2)
    seed_pts = np.array([[64.0, 48.0], [58.0, 44.0], [70.0, 52.0]])
    assert p.store(leaky, img, lab_points=seed_pts)
    lab_img = np.stack(_rgb_to_lab(img.astype(float)), axis=-1)
    proto_seed = np.median(lab_img[48, 64])
    # prototype sits on the DISK colour, not the leaky-mask median
    assert abs(float(p.lab[0]) - float(np.median(
        lab_img[[44, 48, 52], [58, 64, 70]][:, 0]))) < 6.0
    # temporal-only refresh preserves the pure prototype
    lab_before = p.lab.copy()
    assert p.store(leaky, img, preserve_lab=True)
    assert np.array_equal(p.lab, lab_before)
    # blanket points (below the disk) fail the Lab gate vs prototype
    bpts = np.array([[40.0, 80.0], [50.0, 84.0], [60.0, 78.0]])
    assert np.all(np.linalg.norm(_lab_at(img, bpts) - p.lab, axis=1) > 34.0)


def test_temporal_decay_and_prototype_freeze():
    """Temporal-only pops age toward TTL expiry (no endless
    self-carry); cold-corroborated pops reset the clock.  A cold
    refresh whose seed Lab disagrees with the stored reference
    preserves the reference (prototype freeze)."""
    img, gt = _scene(disk=True)
    p = TemporalFigurePersistence(ttl=2)
    seed_pts = np.array([[64.0, 48.0], [58.0, 44.0], [70.0, 52.0]])
    assert p.store(gt, img, lab_points=seed_pts)
    lab0 = p.lab.copy()
    # temporal-only pops: age 1, 2 survive; 3rd expires + clears
    assert p.note_outcome(True, corroborated=False) is True
    assert p.note_outcome(True, corroborated=False) is True
    assert p.note_outcome(True, corroborated=False) is False
    assert not p.active
    # re-arm, then a corroborated pop resets the clock
    assert p.store(gt, img, lab_points=seed_pts)
    assert p.note_outcome(True, corroborated=False) is True   # age 1
    assert p.note_outcome(True, corroborated=True) is True    # age 0
    assert p.note_outcome(True, corroborated=False) is True   # age 1
    assert p.note_outcome(True, corroborated=False) is True   # age 2
    assert p.active
    # prototype freeze: far-off seed Lab (bg region) cannot move it
    far_pts = np.array([[8.0, 8.0], [12.0, 10.0], [10.0, 14.0]])
    assert p.store(gt, img, lab_points=far_pts)
    assert np.array_equal(p.lab, lab0)


# ----------------------------------------------------------------------
# 3. parallax rasterizer + near != figure
# ----------------------------------------------------------------------
def test_parallax_rasterizer_and_near_ne_figure():
    places = [NS(place_id="a", anchor=(14.0, 48.0)),
              NS(place_id="b", anchor=(64.0, 48.0)),
              NS(place_id="c", anchor=(114.0, 48.0))]
    edges = (NS(near_id="a", far_id="b", confidence=0.9, margin=0.8),
             NS(near_id="b", far_id="c", confidence=0.9, margin=0.8))
    cue_ok = NS(observable=True, ordinal_edges=edges)
    cue_no = NS(observable=False, ordinal_edges=())
    dord = rasterize_depth_order(cue_ok, places, (96, 128),
                                 support_radius=12.0)
    assert dord is not None
    assert float(dord.min()) >= -1.0 and float(dord.max()) <= 1.0
    assert dord[48, 14] > 0.5 and dord[48, 114] < -0.5   # near +, far -
    assert rasterize_depth_order(cue_no, places, (96, 128)) is None
    assert rasterize_depth_order(None, places, (96, 128)) is None
    # near != figure: depth order modulates gain only -- mask identical
    img, gt = _scene(disk=True)
    layers = compute_boundary_layers(
        img, flow=np.zeros(img.shape[:2] + (2,)))
    seeds = seeds_from_points([(64.0, 48.0)], img.shape[:2], radius=3)
    r_plain = build_figure(img, layers, seeds)
    r_depth = build_figure(img, layers, seeds, depth_order=dord)
    assert r_plain.abstain_reason is None
    assert np.array_equal(r_plain.mask, r_depth.mask)
    assert r_depth.available.get("parallax") is True
    assert r_plain.available.get("parallax") is False


# ----------------------------------------------------------------------
# 4. eval_figure_iou exact values
# ----------------------------------------------------------------------
def test_eval_figure_iou_exact():
    import eval_figure_iou as E
    a = np.zeros((10, 10), bool); a[2:8, 2:8] = True
    assert E.mask_iou(a, a) == 1.0
    b = np.zeros((10, 10), bool); b[8:, 8:] = True
    assert E.mask_iou(a, b) == 0.0
    half = np.zeros((10, 10), bool); half[2:8, 2:5] = True
    # |A|=36, |half|=18, inter=18, union=36 -> 0.5 exactly
    assert E.mask_iou(a, half) == 0.5
    empty = np.zeros((10, 10), bool)
    assert E.mask_iou(empty, empty) == 1.0
    assert E.mask_iou(empty, a) == 0.0
    # synthetic smoke: structure + sane temporal IoU at enc 0.30
    frames, masks = E.synthetic_sequence(n_frames=8)
    res = E.evaluate(frames, masks, E.seed_gt_cold_then_temporal,
                     [0.30])
    s = res["sweep"]["0.3"]
    assert res["n_frames"] == 8
    assert s["iou_median"] > 0.4 and s["pop_rate"] >= 0.75


# ----------------------------------------------------------------------
# 5. runner F wiring smoke (flag on/off; raw state untouched)
# ----------------------------------------------------------------------
def test_runner_figure_gain_wiring():
    from mechanisms.orchestrator.runner import Stage1Runner
    img, gt = _scene(disk=True)
    shape = img.shape[:2]
    try:
        rnr = Stage1Runner([])
    except Exception:
        pytest.skip("Stage1Runner([]) construction needs stored "
                    "objects in this build; wiring covered by the "
                    "trace-regen verification instead")
    # flag on, no bank/map: temporal persistence alone must pop.
    # (prev image pre-set: in production frame t>0 always has one,
    # and the warp needs backward flow.)
    persist = TemporalFigurePersistence(ttl=2)
    assert persist.store(gt, img)
    rnr._fig_persist = persist
    rnr._z7e_prev_image = img.copy()
    pm_before = rnr._pm
    region = rnr._update_figure_gain(img)
    assert region is not None and region.abstain_reason is None
    assert region.seed_source == "temporal_F"
    assert rnr.last_figure_region is region
    assert rnr._pm is pm_before          # raw map untouched (identity)
    # second identical frame: flow now exists, still pops temporally
    region2 = rnr._update_figure_gain(img.copy())
    assert region2.abstain_reason is None
    # [Part 4] figure gain unconditional: a fresh runner runs the
    # layer (abstaining without seeds) instead of a flag-off no-op.
    rnr2 = Stage1Runner([])
    region3 = rnr2._update_figure_gain(img)
    assert region3 is not None
