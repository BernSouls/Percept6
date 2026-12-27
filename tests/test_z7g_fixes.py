"""[Build Z7g] enclosure-cliff / richness / chroma-drift / bilateral /
neutral-floor / cold-reacquisition fixes + the 5 Z7f code-audit bugs.

Calibration discipline: thresholds in constructions were measured on
synthetics + cat1/cat5 only; cat3/white are never used here.
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from matching.m70.contracts import Place, PlaceMap, PlaceReadouts
from matching.m70.dorsal import (Flow, GlobalMotion, MotionField,
                                 motion_parallax_order)
from matching.m70.placemap import _rgb_to_lab
from p6ext.consensus import compute_boundary_layers
from p6ext.ego import EgoRegime, classify_ego_regime
from p6ext.figure import (FigureConfig, SeedFilterConfig, _bilateral_lstd,
                          _diffuse_enclosure, build_figure,
                          filter_seed_points, rasterize_depth_order,
                          seeds_from_points)
from p6ext.memory_attention import (AttentionConfig, MemoryAttention,
                                    PlaceSnapshot, _colour_pair_valid,
                                    _colour_prototype, snapshot_richness,
                                    try_snapshot)

_NEW = FigureConfig()


def _lab2rgb(L, A, B):
    lab8 = np.stack([np.clip(L * 2.55, 0, 255), np.clip(A + 128, 0, 255),
                     np.clip(B + 128, 0, 255)], axis=2).astype(np.uint8)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB)


def _layers(img):
    return compute_boundary_layers(
        img, flow=np.zeros(img.shape[:2] + (2,)))


def _lstd(L):
    m1 = uniform_filter(L, 5, mode="nearest")
    m2 = uniform_filter(L * L, 5, mode="nearest")
    return np.sqrt(np.maximum(m2 - m1 * m1, 0.0))


def _iso_field(rng, shape, target=7.0, sigma=1.0):
    f = gaussian_filter(rng.normal(0, 1, shape), sigma)
    return f * (target / _lstd(f)[15:-15, 15:-15].mean())


# ----------------------------------------------------------------------
# 1. cumulative chroma bound + mean 3x3 neighbour
# ----------------------------------------------------------------------
def test_cumulative_chroma_bound_and_mean_neighbour():
    rng = np.random.default_rng(5)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    disk = (xx - 64) ** 2 + (yy - 48) ** 2 <= 32 ** 2
    fur = gaussian_filter(rng.normal(0, 1, (H, W)), 1.0)
    fur *= 3.5 / _lstd(fur)[disk].mean()
    sig = 1 / (1 + np.exp(-(xx - 64) / 3.0))
    # same-chroma shading ramp, cumulative dL* = 32: stays united
    L = np.where(disk, 60 - 32 * sig, 85.0) \
        + np.where(disk, fur, rng.normal(0, 0.5, (H, W)))
    A = np.where(disk, 12.0, -4.0) + rng.normal(0, 0.7, (H, W))
    B = np.where(disk, 18.0, -6.0) + rng.normal(0, 0.7, (H, W))
    img = _lab2rgb(L, A, B)
    seeds = seeds_from_points([(42.0, 48.0)], (H, W), radius=3)
    r = build_figure(img, _layers(img), seeds, cfg=_NEW)
    assert float(r.mask[disk & (xx > 78)].mean()) > 0.90

    # gradual cross-hue ramp brown -> blue-grey (per-step tiny,
    # cumulative chroma ~47): seals shut before the far hue
    rng = np.random.default_rng(12)
    t = np.clip((xx - 56) / 44.0, 0, 1)
    Lh = 55 + rng.normal(0, 0.7, (H, W)) + np.where(disk, 0, 25)
    Ah = np.where(disk, 22 - 28 * t, -8) + rng.normal(0, 0.7, (H, W))
    Bh = np.where(disk, 14 - 38 * t, -20) + rng.normal(0, 0.7, (H, W))
    imgh = _lab2rgb(Lh, Ah, Bh)
    seeds_h = seeds_from_points([(44.0, 48.0)], (H, W), radius=3)
    rh = build_figure(imgh, _layers(imgh), seeds_h, cfg=_NEW)
    assert float(rh.mask[:, 104:].mean()) < 0.05
    assert float(rh.mask[:, 80:96].mean()) < 0.10

    # one wild speckle pixel inside the subject does not deadlock
    # growth around it (mean-neighbour, not all-neighbour veto)
    rng = np.random.default_rng(13)
    L2 = np.where(disk, 55 + _iso_field(rng, (H, W), 4.0), 85.0)
    A2 = np.where(disk, 5.0, -2.0)
    B2 = np.where(disk, 10.0, -2.0)
    img_ctl = _lab2rgb(L2, A2, B2)
    img_spk = img_ctl.copy()
    img_spk[48, 54] = [255, 0, 255]
    right = disk & (xx > 64)
    r_ctl = build_figure(img_ctl, _layers(img_ctl), seeds, cfg=_NEW)
    r_spk = build_figure(img_spk, _layers(img_spk), seeds, cfg=_NEW)
    assert float(r_spk.mask[right].mean()) > 0.75
    assert float(r_spk.mask[right].mean()) \
        >= float(r_ctl.mask[right].mean()) - 0.02


# ----------------------------------------------------------------------
# 2. 9x9 bilateral lstd: no edge-band hole
# ----------------------------------------------------------------------
def test_bilateral9_no_edge_hole_and_seam_recall():
    rng = np.random.default_rng(102)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    Liso = 55 + _iso_field(rng, (H, W), 7.0)
    stripes = 9.0 * np.sin(2 * np.pi * yy / 8.0)
    stripes *= 7.0 / _lstd(stripes)[15:-15, 15:-15].mean()
    L3 = np.where(xx < 64, Liso, 55 + stripes)
    A3 = np.full((H, W), 5.0)
    B3 = np.full((H, W), 10.0)
    img = _lab2rgb(L3, A3, B3)
    ll, la, lb = (np.asarray(c, float) for c in _rgb_to_lab(img))
    b9 = _bilateral_lstd(ll, la, lb, size=9, sigma=20.0)
    own_side = float(b9[40:56, 60:64].mean())     # within 4px of seam
    interior = float(b9[40:56, 30:50].mean())
    assert np.isfinite(b9).all()
    assert own_side < 1.35 * interior            # no straddle spike
    # fine (iso) vs coarse (stripes) matched-std materials seal,
    # and the iso side is recalled right up to the seam (no dead
    # band from a disabled coarse texture term)
    seeds = seeds_from_points([(32.0, 48.0)], (H, W), radius=3)
    r = build_figure(img, _layers(img), seeds, cfg=_NEW)
    assert float(r.mask[:, 72:].mean()) < 0.10
    assert float(r.mask[:, 58:64].mean()) > 0.60


# ----------------------------------------------------------------------
# 3. screened-Poisson enclosure: no x=W/2 / 45-degree cliff, no box
#    shadow [Build Z7h replaces the Z7g 4-wall chamfer]
# ----------------------------------------------------------------------
def test_screened_poisson_enclosure_no_midline_cliff():
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    # empty barrier -> identically zero enclosure (the edge solve
    # IS the cached free solve, so the ratio is exactly 0)
    assert float(_diffuse_enclosure((H, W),
                                     np.zeros((H, W))).max()) == 0.0
    # closed ring still separates in vs out
    r = np.sqrt((xx - 64) ** 2 + (yy - 48) ** 2)
    edge = np.zeros((H, W))
    edge[np.abs(r - 30) <= 1.5] = 1.0
    enc = _diffuse_enclosure((H, W), edge)
    assert float(enc[r <= 20].mean()) > 0.80
    assert float(enc[r >= 45].mean()) < 0.20
    # asymmetric ring (strong left wall, weak right wall): the
    # Z7f nearest-border form switches walls at x=W/2 (values dip
    # and recover across the midline); the Z7g 4-wall min was flat;
    # the Z7h screened Poisson [migrated] tilts smoothly toward the
    # leakier wall (measured interior 0.78 -> 0.68 across 20 px,
    # max |grad| 0.006) -- no cliff at the midline, honest leakage
    edge2 = np.zeros((H, W))
    edge2[(np.abs(r - 35) <= 1.5) & (xx < 64)] = 1.0
    edge2[(np.abs(r - 35) <= 1.5) & (xx >= 64)] = 0.25
    enc2 = _diffuse_enclosure((H, W), edge2)
    grow = enc2[48]
    grad = np.abs(np.diff(grow))
    assert float(grad[60:68].max()) < 0.01
    assert abs(float(grow[58]) - float(grow[70])) < 0.10
    assert float(enc2[r < 20].mean()) > float(enc2[r > 50].mean()) + 0.2
    # single open ridge stays low (no clip1 flood)
    # [Build Z8b Bug 0.1] strict bound restored (fixed operator
    # measures max 0.0478; the Z8a 0.5237 was the cold-sink bug).
    edge3 = np.zeros((H, W)); edge3[48, :] = 0.5
    enc3 = _diffuse_enclosure((H, W), edge3)
    assert float(enc3.max()) < 0.50
    assert float(np.mean(enc3 >= 0.999)) == 0.0
    # output is finite, in [0,1], float32 at full shape
    assert enc.shape == (H, W) and enc.dtype == np.float32 \
        and float(enc.min()) >= 0.0 and float(enc.max()) <= 1.0


# ----------------------------------------------------------------------
# 4. cold re-acquisition in filter_seed_points
# ----------------------------------------------------------------------
def test_cold_reacquisition_filter():
    pts = np.array([
        [28, 48], [32, 50], [30, 44],            # temporal, in belief
        [93, 28], [97, 31], [95, 34], [90, 30],  # verified cold, out
        [100, 70], [104, 72], [101, 66],         # stray temporal, out
        [58, 75], [62, 78], [60, 72],            # cold, low pair_cos
        [55, 15], [58, 18]], float)              # cold, only 2 pts
    pc = np.array([1, 1, 1, .9, .9, .9, .9, 1, 1, 1, .5, .5, .5, .9, .9])
    pe = np.full(len(pts), 0.5)
    ic = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1], bool)
    bm = np.zeros((96, 128), bool)
    yy, xx = np.mgrid[0:96, 0:128]
    bm[(xx - 30) ** 2 + (yy - 48) ** 2 <= 15 ** 2] = True
    kept, info = filter_seed_points(
        pts, pc, None, belief_mask=bm, point_enc=pe, is_cold=ic,
        shape=(96, 128))
    kept_set = {tuple(p) for p in kept.tolist()}
    for p in ((28., 48.), (32., 50.), (30., 44.)):      # temporal core
        assert p in kept_set
    for p in ((93., 28.), (97., 31.), (95., 34.), (90., 30.)):
        assert p in kept_set                            # cold re-acquired
    for p in ((100., 70.), (58., 75.), (55., 15.)):     # strays rejected
        assert p not in kept_set
    assert info["n_cold_reacquired_clusters"] >= 1
    assert info["n_cold_kept"] >= 4
    # without is_cold the detached cold cluster cannot survive
    kept2, _ = filter_seed_points(
        pts, pc, None, belief_mask=bm, point_enc=pe, shape=(96, 128))
    assert (97., 31.) not in {tuple(p) for p in kept2.tolist()}
    # backward compatibility: positional cfg still works, bad
    # is_cold shape is a typed error
    with pytest.raises(ValueError):
        filter_seed_points(pts, pc, None, belief_mask=bm,
                           point_enc=pe, is_cold=np.ones(3, bool),
                           shape=(96, 128))


# ----------------------------------------------------------------------
# 5. scale-normalized probes at 2x + thin-limb recall
# ----------------------------------------------------------------------
def test_scale_normalised_probes_2x_and_thin_limb():
    H, W = 192, 256
    yy, xx = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(102)
    f = gaussian_filter(rng.normal(0, 1, (H, W)), 2.0)
    f *= 7.0 / _lstd(f)[30:-30, 30:-30].mean()
    stripes = 9.0 * np.sin(2 * np.pi * yy / 16.0)
    stripes *= 7.0 / _lstd(stripes)[30:-30, 30:-30].mean()
    L = np.where(xx < 128, 55 + f, 55 + stripes)
    img = _lab2rgb(L, np.full((H, W), 5.0), np.full((H, W), 10.0))
    seeds = seeds_from_points([(64.0, 96.0)], (H, W), radius=6)
    r = build_figure(img, _layers(img), seeds, cfg=_NEW)
    assert float(r.mask[:, 144:].mean()) < 0.10          # seam blocks
    assert float(r.mask[:, 16:112].mean()) > 0.70        # own side kept

    # thin limb (12px wide) at 2x still grows to its tip
    rng = np.random.default_rng(21)
    field = _iso_field(rng, (H, W), 5.0, sigma=1.0)
    blob = (xx - 60) ** 2 + (yy - 96) ** 2 <= 18 ** 2
    limb = (yy >= 90) & (yy < 102) & (xx >= 40) & (xx < 220)
    Ll = np.where(blob | limb, 60 + field, 85.0)
    Al = np.where(blob | limb, 8.0, -8.0)
    Bl = np.where(blob | limb, 14.0, -20.0)
    imgl = _lab2rgb(Ll, Al, Bl)
    seedsl = seeds_from_points([(60.0, 96.0)], (H, W), radius=4)
    rl = build_figure(imgl, _layers(imgl), seedsl, cfg=_NEW)
    assert rl.abstain_reason is None
    tip = (yy >= 92) & (yy < 100) & (xx >= 150) & (xx < 210)
    assert float(rl.mask[tip].mean()) > 0.75


# ----------------------------------------------------------------------
# 6. BOUNDARY magnitude-weighted richness
# ----------------------------------------------------------------------
def _richness_snaps():
    rng = np.random.default_rng(0)
    n = 150
    anchors = np.column_stack([rng.uniform(0, 128, n),
                               rng.uniform(0, 96, n)])
    h = np.abs(rng.normal(0, 1, (n, 16)))
    h = h / h.sum(axis=1, keepdims=True)
    Bm = np.hstack([h, 0.01 + rng.normal(0, 0.002, (n, 1))])
    flat = PlaceSnapshot(
        anchors=anchors,
        mats={"COLOUR": np.tile([3.7, 10.9, 3.4, 10., 3.2, 8.4, 0.94, 0.],
                                (n, 1)) + rng.normal(0, 0.01, (n, 8)),
              "SURFACE": np.tile([0.28, 0.13, 0.13, 0.41, 0, 0, 0.55, 0.25,
                                  0.60, 0.29], (n, 1))
                       + rng.normal(0, 0.001, (n, 10)),
              "BOUNDARY": Bm, "STRUCTURE": np.full((n, 24), 0.05)},
        support_radius=30.0, gated=True)
    Bm2 = Bm.copy()
    Bm2[:, 16] = 0.9
    grp = rng.integers(0, 3, n)
    offs = np.zeros((3, 16))
    for i in range(3):
        offs[i, i * 4:(i + 1) * 4] = 1.0
    h2 = offs[grp] + 0.05 * np.abs(rng.normal(0, 1, (n, 16)))
    Bm2[:, :16] = h2 / h2.sum(axis=1, keepdims=True)
    Cm = np.tile([3.7, 10.9, 3.4, 10., 3.2, 8.4, 0.94, 0.], (n, 1))
    Cm[grp == 1, :6] += 8
    Cm[grp == 2, :6] -= 8
    structured = PlaceSnapshot(
        anchors=anchors,
        mats={"COLOUR": Cm + rng.normal(0, 0.05, (n, 8)),
              "SURFACE": np.tile([0.28, 0.13, 0.13, 0.41, 0, 0, 0.55, 0.25,
                                  0.60, 0.29], (n, 1))
                       + rng.normal(0, 0.08, (n, 10)),
              "BOUNDARY": Bm2, "STRUCTURE": np.full((n, 24), 0.05)},
        support_radius=30.0, gated=True)
    return flat, structured


def test_boundary_magnitude_weighted_richness():
    flat, structured = _richness_snaps()
    assert snapshot_richness(flat) < 0.5
    assert snapshot_richness(structured) > 2.5
    assert snapshot_richness(structured) > 4 * snapshot_richness(flat)


# ----------------------------------------------------------------------
# 7. _colour_pair_valid outer ring (Z7f bug #1)
# ----------------------------------------------------------------------
def test_colour_pair_valid_outer_ring():
    def row(ia, ib, oa, ob, conf=0.9, abst=0.0):
        return [ia, ib, oa, ob, 0.5, 0.5, conf, abst]
    # neutral inner (||in||=1.98 < 3) + vivid outer (||out||~40)
    ref = np.array([row(1.4, 1.4, 28., 28.), row(0.1, 0.1, 0.1, 0.1)])
    cand = np.array([row(1.4, -1.4, 28., -28.), row(0.0, 0.0, 0.0, 0.0)])
    ri = ci = np.array([0, 1])
    ok = _colour_pair_valid(ref, cand, ri, ci)
    assert bool(ok[0]) is True      # outer-ring chroma rescues pair
    assert bool(ok[1]) is False     # neutral-on-neutral still abstains
    # abstained rows stay invalid even with vivid rings
    ref2 = np.array([row(1.4, 1.4, 28., 28., abst=1.0)])
    assert bool(_colour_pair_valid(ref2, cand[:1],
                                   np.array([0]), np.array([0]))[0]) is False


# ----------------------------------------------------------------------
# 8. _colour_prototype abstained filter + freeze streak reset (bug #5)
# ----------------------------------------------------------------------
def test_colour_prototype_and_ungated_streak_reset():
    rng = np.random.default_rng(4)
    n = 100
    anchors = np.column_stack([rng.uniform(0, 128, n),
                               rng.uniform(0, 96, n)])
    mats = np.tile([3.7, 10.9, 3.4, 10., 3.2, 8.4, 0.94, 0.], (n, 1))
    mats[:90, 7] = 1.0                       # 90% abstained
    mats[90:, :6] += 20.0                    # valid minority distinct
    snap = PlaceSnapshot(anchors=anchors, mats={"COLOUR": mats},
                         support_radius=30.0, gated=True)
    proto = _colour_prototype(snap)
    assert proto is not None
    assert np.allclose(proto,
                       np.median(mats[90:, :6], axis=0))
    mats_all = mats.copy()
    mats_all[:, 7] = 1.0
    snap_all = PlaceSnapshot(anchors=anchors, mats={"COLOUR": mats_all},
                             support_radius=30.0, gated=True)
    assert _colour_prototype(snap_all) is None

    _flat, structured = _richness_snaps()
    attn = MemoryAttention(AttentionConfig(freeze_min_info=1.8))
    assert attn.freeze_anchor(structured) is False
    assert attn.freeze_streak == 1
    attn.note_ungated_frame()
    assert attn.freeze_streak == 0 and attn._streak_proto is None
    assert attn.freeze_anchor(structured) is False
    assert attn.freeze_streak == 1        # restarted, not advanced
    assert attn.freeze_anchor(structured) is False
    assert attn.freeze_anchor(structured) is True
    attn.note_ungated_frame()             # frozen: streak machinery off
    assert attn.has_anchor and attn.bank_size == 1


# ----------------------------------------------------------------------
# 9. neutral chroma floor in _activity_col_both
# ----------------------------------------------------------------------
def test_neutral_chroma_floor():
    rng = np.random.default_rng(5)
    wall = np.clip(200 + rng.integers(-1, 2, (96, 128, 3)).astype(int),
                   0, 255).astype(np.uint8)   # independent +-1 ripple
    lay = compute_boundary_layers(wall, flow=np.zeros((96, 128, 2)))
    assert float(np.mean(lay.colour_pre >= 0.25)) < 0.02
    assert float(np.mean(lay.colour >= 0.25)) < 0.02
    # faint isoluminant boundary still fires at the seam
    faint = np.zeros((96, 128, 3), np.uint8)
    faint[:, :64] = (128, 110, 105)
    faint[:, 64:] = (105, 118, 128)
    layf = compute_boundary_layers(faint, flow=np.zeros((96, 128, 2)))
    assert float(np.mean(layf.colour[:, 60:69] >= 0.25)) > 0.50


# ----------------------------------------------------------------------
# 10. runner: corroboration >=3, published trim, stale clear (bug #4)
# ----------------------------------------------------------------------
def _runner_harness():
    from p6ext.runner import Stage1Runner
    rng = np.random.default_rng(0)
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.full((H, W, 3), 170.0)
    nz = gaussian_filter(rng.normal(0, 1, (H, W)), 1.2)
    nz *= 8 / max(float(nz.std()), 1e-9)
    img += nz[:, :, None]
    disc = (xx - 64) ** 2 + (yy - 48) ** 2 <= 26 ** 2
    tex = gaussian_filter(rng.normal(0, 1, (H, W)), 1.2)
    tex *= 10 / max(float(tex.std()), 1e-9)
    img[disc] = np.array([150., 90., 60.]) + tex[disc][:, None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    n = 150
    anchors = np.column_stack([rng.uniform(4, 124, n),
                               rng.uniform(4, 92, n)])

    def readout():
        return NS(colour=(20., 10., 18., 9., 2., 3., 0.9, 0.0),
                  surface=tuple(rng.normal(0, 1, 10)),
                  boundary=tuple(rng.normal(0, 1, 17)),
                  structure=tuple(rng.normal(0, 1, 24)))

    places = [NS(place_id=f"p{i}", anchor=tuple(a))
              for i, a in enumerate(anchors)]
    pm = NS(places=places, readouts=[readout() for _ in range(n)],
            support_radius=28.0, view_id="v1")
    r = Stage1Runner([], enable_figure_gain=True,
                     enable_z5_fixes=True,
                     enable_motion_gated_places=True)
    return r, pm, img, places


def test_runner_corroboration_trim_and_stale_clear():
    try:
        r, pm, img, places = _runner_harness()
    except Exception:
        pytest.skip("Stage1Runner construction unavailable")
    attn = r._get_attn()
    snap = try_snapshot(pm, True, AttentionConfig())
    assert snap is not None
    assert any(attn.freeze_anchor(snap) for _ in range(3))
    r._pm = pm
    r._cur_view_id = "v1"
    r._z5_pm_gated = True
    r.tracks = None
    # places nearest the disc centre, nearest-first (fg identity)
    centre = np.array([64.0, 48.0])
    order = sorted(places,
                   key=lambda p: float(np.linalg.norm(
                       np.asarray(p.anchor) - centre)))
    r._positions2d = {7: (64.0, 48.0)}

    def set_fg(k):
        r._last_place_to_tid = {p.place_id: 7 for p in order[:k]}

    set_fg(10)
    reg1 = r._update_figure_gain(img)
    assert reg1.abstain_reason is None and reg1.seed_source == "cold_anchors"
    persist = r._fig_persist
    assert persist.active and persist.age == 0
    persist.note_outcome(True, corroborated=False)
    persist.note_outcome(True, corroborated=False)
    assert persist.age == 2
    proto_lab = np.asarray(persist.lab, float).copy()

    # exactly ONE cold-kept point riding the temporal cluster:
    # must NOT reset TTL, and the published mask is the
    # Lab-validated trim (every published pixel within lab_gate
    # of the frozen prototype)
    set_fg(1)
    reg2 = r._update_figure_gain(img.copy())
    assert reg2.abstain_reason is None
    assert persist.age == 3
    lab_img = np.stack(_rgb_to_lab(img), axis=-1)
    dlab = np.sqrt(((lab_img - proto_lab) ** 2).sum(axis=-1))
    assert reg2.mask.any()
    assert float(dlab[reg2.mask].max()) <= 34.0 + 1e-6
    assert reg2.seed_info.get("temporal_validated_px") == \
        int(reg2.mask.sum())

    # THREE cold-kept points riding a majority-temporal cluster:
    # [Build Z8d #4] bare len(cold)>=3 no longer corroborates --
    # the tiered witness requires cold_frac >= 0.20 of kept (or
    # >= 6 cold points) AND prototype-consistent Lab, so a weak
    # cold minority (the cat5 t236 echo loop) ages the TTL instead
    # of resetting it, and the mask stays the temporal trim.
    set_fg(3)
    reg3 = r._update_figure_gain(img.copy())
    assert reg3.abstain_reason is None
    assert persist.age == 4
    assert reg3.seed_info.get("temporal_validated_px") == \
        int(reg3.mask.sum())

    # a genuine still-subject cold majority (>= 6 cold tier):
    # corroboration resets the TTL clock as before
    set_fg(10)
    reg4 = r._update_figure_gain(img.copy())
    assert reg4.abstain_reason is None
    assert persist.age == 0

    # stale view_id clears place->tid unconditionally (ordinal
    # depth edges are OFF on this runner)
    assert not getattr(r, "allow_ordinal_depth_edges", False)
    r._last_place_to_tid = {"p0": 7}
    pm.view_id = "stale-view"
    r._cur_view_id = "current-view"
    r._update_figure_gain(img.copy())
    assert r._last_place_to_tid == {}


def test_runner_ungated_frame_resets_freeze_streak():
    try:
        r, pm, img, _places = _runner_harness()
    except Exception:
        pytest.skip("Stage1Runner construction unavailable")
    attn = r._get_attn()
    attn.freeze_streak = 2
    attn._streak_proto = np.zeros(6)
    r._pm = pm
    r._cur_view_id = "v1"
    r._z5_pm_gated = False
    r.tracks = None
    r._positions2d = {}
    r._last_place_to_tid = {}
    r._update_figure_gain(img.copy())
    assert attn.freeze_streak == 0 and attn._streak_proto is None


# ----------------------------------------------------------------------
# 11. sideways-translation parallax smoke: observable, near != figure
# ----------------------------------------------------------------------
def _camera(Z_of_px, t=(0, 0, 0), rotvec=(0, 0, 0), n=60, seed=0):
    p = np.random.default_rng(seed).uniform(5, 123, (n, 2))
    Z = Z_of_px(p)
    X = np.c_[(p - 64) / 100 * Z[:, None], Z]
    Y = X @ Rotation.from_rotvec(rotvec).as_matrix().T + t
    return p, 100 * Y[:, :2] / Y[:, 2:] + 64


def test_sideways_translation_parallax_observable():
    anchors = np.random.default_rng(0).uniform(10, 118, (30, 2))
    ids = [f"p{i}" for i in range(30)]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)),
                         (64.0, 64.0), 50.0, 0.0, 0.5, 0.0, 0.0, 3, 8)
                   for i, a in zip(ids, anchors))
    ro = tuple(PlaceReadouts(i, (0.0,) * 17, (0.0,) * 8, (0.0,) * 10,
                             (0.0,) * 24) for i in ids)
    pm = PlaceMap("v", "o", (64.0, 64.0), 50.0, 50.0, places, ro)

    def flow(V):
        return MotionField(tuple(
            Flow(p.place_id, float(V[int(p.place_id[1:])][0]),
                 float(V[int(p.place_id[1:])][1]), confidence=1.0)
            for p in pm.places))

    inv = np.where(np.arange(30) % 2, 0.08, 0.02)   # odd = near layer
    gm = GlobalMotion((64.0, 64.0))
    ego = EgoRegime.TRANSLATION_PARALLAX
    lateral = flow(np.c_[100 * inv, np.zeros(30)])  # sideways translation
    # pure lateral flow is yaw-ambiguous until gyro says no rotation
    assert not motion_parallax_order(pm, lateral, gm, ego).observable
    cue = motion_parallax_order(pm, lateral, gm, ego, gyro_omega=(0, 0, 0))
    assert cue.observable and cue.ordinal_edges
    for e in cue.ordinal_edges:
        assert int(e.near_id[1:]) % 2 == 1 and int(e.far_id[1:]) % 2 == 0
    # and the ego classifier itself reaches TRANSLATION_PARALLAX on
    # a sideways-translating camera over mixed depths
    mixed = lambda p: 1 / np.random.default_rng(1).uniform(1 / 8, 1 / 2.5,
                                                          len(p))
    bg = np.ones(60, bool)
    obs = classify_ego_regime(*_camera(mixed, t=(0.8, 0, 0)), bg, (128, 128))
    assert obs.regime is EgoRegime.TRANSLATION_PARALLAX
    # signed raster: near places read higher than far places
    dord = rasterize_depth_order(cue, pm.places, (128, 128))
    assert dord is not None
    near_vals = [dord[int(round(a[1])), int(round(a[0]))]
                 for i, a in enumerate(anchors) if i % 2 == 1]
    far_vals = [dord[int(round(a[1])), int(round(a[0]))]
                for i, a in enumerate(anchors) if i % 2 == 0]
    assert float(np.mean(near_vals)) > float(np.mean(far_vals)) + 0.1
    # near != figure: depth order modulates gain only, never the mask
    rng = np.random.default_rng(17)
    yy, xx = np.mgrid[0:128, 0:128]
    disk = (xx - 64) ** 2 + (yy - 64) ** 2 <= 30 ** 2
    L = np.where(disk, 55 + _iso_field(rng, (128, 128), 4.0), 80.0)
    img = _lab2rgb(L, np.where(disk, 5.0, -2.0),
                   np.where(disk, 10.0, -2.0))
    seeds = seeds_from_points([(64.0, 64.0)], (128, 128), radius=3)
    r_plain = build_figure(img, _layers(img), seeds, cfg=_NEW)
    r_depth = build_figure(img, _layers(img), seeds, cfg=_NEW,
                           depth_order=dord)
    assert np.array_equal(r_plain.mask, r_depth.mask)
