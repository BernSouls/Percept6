"""Build Z8d (Phase 3) tests.

Part 1 (Z8b polish):
1. visibility vis==0.0: positive STRUCTURE LLR keeps exact vis==1
   score (sentinel restore, no division); negative scales to 0;
   impostors untouched.
3. border-appearance strip assembly counts corners once.
4. corroboration_ok: weak/mismatched 3-point cold corroboration
   rejected (no TTL reset); genuine still-cat persistence kept;
   uncorroborated drift expires at TTL.
(L2b threshold tests appended with the Part 1 #2 measurement.)
"""

import numpy as np
import pytest

import mechanisms.similarity_scoring.query_weighting as QW
from mechanisms.similarity_scoring.calibration import LLRCurve
from mechanisms.contracts.contracts import CHANNELS
from mechanisms.similarity_scoring.correspondence_score import _unified_channel_sum
from mechanisms.figure.figure import SeedFilterConfig, TemporalFigurePersistence, border_appearance_modes, corroboration_ok


# ------------------------------------------------------------------ #1

def _curve():
    return LLRCurve("STRUCTURE", "same", (0.0, 0.5, 1.0),
                    (-2.0, 2.0), (10, 10), 0.0,
                    provenance={"test": "z8d"})


def test_p1_vis_zero_positive_llr_keeps_full_weight():
    rel = {ch: 1.0 for ch in CHANNELS}
    base = QW.condition_confidence(rel)
    vis0 = QW.condition_confidence(rel, visibility_fraction=0.0)
    assert vis0["STRUCTURE"] == 0.0
    assert vis0["_visibility"] == 0.0
    assert vis0["_visibility_unscaled"] == pytest.approx(
        base["STRUCTURE"])
    curve = _curve()
    by_pos = {"STRUCTURE": 0.9}                       # LLR > 0
    by_neg = {"STRUCTURE": 0.1}                       # LLR < 0
    s_base = _unified_channel_sum(by_pos, ("STRUCTURE",),
                                  {"STRUCTURE": curve}, {}, {}, base)
    s_vis0 = _unified_channel_sum(by_pos, ("STRUCTURE",),
                                  {"STRUCTURE": curve}, {}, {}, vis0)
    assert s_base > 0
    assert s_vis0 == pytest.approx(s_base)            # exact vis==1
    s_neg0 = _unified_channel_sum(by_neg, ("STRUCTURE",),
                                  {"STRUCTURE": curve}, {}, {}, vis0)
    assert s_neg0 == 0.0                              # scaled to zero
    # impostor path (no visibility keys): untouched
    s_imp = _unified_channel_sum(by_pos, ("STRUCTURE",),
                                 {"STRUCTURE": curve}, {}, {},
                                 dict(base))
    assert s_imp == pytest.approx(s_base)


# ------------------------------------------------------------------ #3

def test_p1_border_modes_corners_counted_once():
    # 100x100 Lab, strip width 2.  All border colour A except the
    # four 2x2 corners colour B.  Deduped strip = 10000-96*96=784
    # px, A share = 768/784.  (Old concatenation double-counted
    # corners: 800 px, A share 0.96.)
    lab = np.zeros((100, 100, 3))
    lab[:] = (50.0, 0.0, 30.0)
    for ys in (slice(0, 2), slice(-2, None)):
        for xs in (slice(0, 2), slice(-2, None)):
            lab[ys, xs] = (90.0, 40.0, -20.0)
    modes = border_appearance_modes(lab, (100, 100), SeedFilterConfig())
    assert modes is not None and len(modes) == 1
    med, share = modes[0]
    assert share == pytest.approx(768 / 784, abs=1e-9)
    assert np.allclose(med, [50.0, 0.0, 30.0])


# ------------------------------------------------------------------ #4

def test_p1_corroboration_rejects_weak_cold_minority():
    # cat5 t236 shape: 3 cold of 27 kept (11%) -> no TTL reset.
    pts3 = np.zeros((3, 2))
    assert not corroboration_ok(pts3, 27, [50, 0, 0], [50, 0, 0], 34.0)
    assert not corroboration_ok(np.zeros((2, 2)), 10)      # < min_cold
    # lab-mismatched cold majority -> no reset (drifted surface)
    assert not corroboration_ok(np.zeros((20, 2)), 30,
                                [90, 40, 0], [40, 0, 0], 34.0)
    # tier-C strong count: 6 cold of 51 kept (12%, cat5 t99 shape:
    # temporal-dominated still-cat pop) corroborates; 5 does not
    assert corroboration_ok(np.zeros((6, 2)), 51,
                            [50, 0, 0], [50, 0, 0], 34.0)
    assert not corroboration_ok(np.zeros((5, 2)), 51,
                                [50, 0, 0], [50, 0, 0], 34.0)
    # genuine still-cat: on-prototype cold majority -> reset
    assert corroboration_ok(np.zeros((20, 2)), 68,
                            [50, 0, 0], [50, 0, 0], 34.0)
    # no stored prototype yet: fraction rule alone
    assert corroboration_ok(np.zeros((20, 2)), 68, None, None, 34.0)


def test_p1_uncorroborated_drift_expires_at_ttl():
    p = TemporalFigurePersistence(ttl=5)
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    img = np.full((40, 40, 3), 120, np.uint8)
    assert p.store(mask, img, lab_points=np.array([[20., 20.]] * 5))
    ref = p.lab.copy()
    # drifted pops (3 cold of 51, lab far): ages, never resets
    for _ in range(6):
        ok = corroboration_ok(np.zeros((3, 2)), 51,
                              ref + np.array([60.0, 0, 0]), ref, 34.0)
        assert not ok
        p.note_outcome(True, corroborated=ok)
    assert not p.active                      # expired at TTL
    # still-cat poverty of cold points must not spuriously CLEAR a
    # fresh track either: corroborated pops hold age at 0
    p2 = TemporalFigurePersistence(ttl=5)
    assert p2.store(mask, img, lab_points=np.array([[20., 20.]] * 5))
    for _ in range(12):
        ok = corroboration_ok(np.zeros((20, 2)), 40,
                              p2.lab, p2.lab, 34.0)
        assert ok
        assert p2.note_outcome(True, corroborated=ok)
        assert p2.age == 0
    assert p2.active


# ------------------------------------------------------------------ #2

def _structured(seed, blur, amp, shape=(96, 96), base=140.0):
    from scipy.ndimage import gaussian_filter
    r2 = np.random.default_rng(seed)
    n = gaussian_filter(r2.normal(0, 1, shape), blur, mode="nearest")
    return np.clip(base + n / n.std() * amp, 0, 255)


def _gmr_runner(f_prev, f_cur, t_e=(0.0, 0.0)):
    """Runner L2b formula (runner.py): ego-compensated backward-flow
    residual grad-norm.  NOTE: tests/test_z8b_phase2a.py's _gmr
    subtracts an absolute position from a displacement field and
    saturates at 1.0 everywhere (wiring test only); the production
    formula here is displacement-based."""
    import cv2
    from scipy.ndimage import gaussian_filter
    g = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    fb = cv2.calcOpticalFlowFarneback(g(f_cur), g(f_prev), None,
                                      0.5, 3, 15, 3, 5, 1.2, 0).astype(float)
    v = fb + np.asarray(t_e, float)          # pred_bwd = -t_e (s=1,R=I)
    vx = gaussian_filter(v[..., 0], 1.0, mode="nearest")
    vy = gaussian_filter(v[..., 1], 1.0, mode="nearest")
    gy1, gx1 = np.gradient(vx)
    gy2, gx2 = np.gradient(vy)
    return np.clip(np.hypot(np.hypot(gx1, gy1), np.hypot(gx2, gy2)), 0, 1)


def _seeds(cx, cy, r=4, shape=(96, 96)):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.hypot(xx - cx, yy - cy) <= r


def test_p1_parallax_hard_025_seals_moving_disk():
    """Production threshold (runner parallax_hard=0.25): strong
    relative motion seals, incl. the disk's diagonal boundary arcs;
    with the witness off the same appearance gates leak."""
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(1)
    from scipy.ndimage import binary_dilation, binary_erosion
    from mechanisms.consensus.consensus import compute_boundary_layers
    from mechanisms.figure.figure import FigureConfig, build_figure
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    bg = _structured(5, 2.0, 25)
    f0 = np.stack([bg] * 3, axis=-1).astype(np.uint8)
    shifted = np.roll(bg, (1, 5), axis=(0, 1))
    disk0 = np.hypot(xx - 38, yy - 48) <= 13
    f1arr = bg.copy()
    f1arr[disk0] = shifted[disk0]
    f1 = np.roll(np.stack([f1arr] * 3, axis=-1).astype(np.uint8), 2, axis=1)
    disk1 = np.roll(disk0, 2, axis=1)
    lay = compute_boundary_layers(f1)
    par = _gmr_runner(f0, f1, t_e=(2.0, 0.0))
    eroded = binary_erosion(disk1, iterations=2)
    outside = ~binary_dilation(disk1, iterations=2)
    outside[:, :4] = False
    cfg = FigureConfig(parallax_hard=0.25)
    reg = build_figure(f1, lay, _seeds(40, 48, shape=(h, w)), cfg=cfg,
                       parallax=par, parallax_eroded_mask=eroded,
                       parallax_corroborated=np.zeros((h, w), bool))
    assert reg.abstain_reason is None
    assert float(reg.mask[outside].mean()) < 0.25
    reg_off = build_figure(f1, lay, _seeds(40, 48, shape=(h, w)), cfg=cfg)
    assert float(reg_off.mask[outside].mean()) > 0.5


def test_p1_parallax_hard_025_seals_diagonal_boundary():
    """Straight 45-degree motion boundary: 3x3 8-connected growth
    must not step diagonally across it at the production threshold
    (why bare 1-px NMS thinning is banned), while the seed side is
    still covered."""
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(1)
    from scipy.ndimage import binary_dilation, binary_erosion
    from mechanisms.consensus.consensus import compute_boundary_layers
    from mechanisms.figure.figure import FigureConfig, build_figure
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    bg = _structured(11, 2.0, 25)
    f0 = np.stack([bg] * 3, axis=-1).astype(np.uint8)
    side = (xx + yy) >= 96                      # diagonal half-plane
    shifted = np.roll(bg, (1, 5), axis=(0, 1))
    f1arr = bg.copy()
    f1arr[side] = shifted[side]
    f1 = np.roll(np.stack([f1arr] * 3, axis=-1).astype(np.uint8), 2, axis=1)
    side1 = np.roll(side, 2, axis=1)
    lay = compute_boundary_layers(f1)
    par = _gmr_runner(f0, f1, t_e=(2.0, 0.0))
    eroded = binary_erosion(~side1, iterations=2)
    far_side = binary_dilation(side1, iterations=2)
    far_side[:, :4] = False
    cfg = FigureConfig(parallax_hard=0.25)
    reg = build_figure(f1, lay, _seeds(24, 24, shape=(h, w)), cfg=cfg,
                       parallax=par, parallax_eroded_mask=eroded,
                       parallax_corroborated=np.zeros((h, w), bool))
    assert reg.abstain_reason is None
    assert float(reg.mask[far_side].mean()) < 0.10
    near_seed = binary_erosion(~side1, iterations=6)
    assert float(reg.mask[near_seed].mean()) > 0.5


# ------------------------------------------------- do-not-connect pins

def _two_region_scene():
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(7)
    h = w = 96
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :48] = (110, 70, 45)
    img[:, 48:] = (70, 95, 140)
    img = np.clip(img.astype(float)
                  + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return img


def test_p1_raw_specialist_maps_never_mutated():
    """Raw L*, layers.luminance/texture/motion/shadow and enc_map
    are bit-identical after build_figure + filter_seed_points."""
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(1)
    from mechanisms.consensus.consensus import compute_boundary_layers
    from mechanisms.figure.figure import _rgb_to_lab, FigureConfig, build_figure, filter_seed_points
    from mechanisms.enclosure.enclosure import _enclosure_map
    img = _two_region_scene()
    h, w = img.shape[:2]
    flow = np.zeros((h, w, 2))
    layers = compute_boundary_layers(img, flow=flow)
    enc_map, _ = _enclosure_map(img, True, layers, texture_ridge=True)
    snap = {k: (None if getattr(layers, k) is None
                else np.array(getattr(layers, k)))
            for k in ("luminance", "texture", "motion", "shadow",
                      "colour", "strength", "cause")}
    enc0 = enc_map.copy()
    img0 = img.copy()
    lab0 = np.stack(_rgb_to_lab(img), axis=-1)
    lab_img = lab0.copy()
    yy, xx = np.mgrid[0:h, 0:w]
    seeds = np.hypot(xx - 24, yy - 48) <= 5
    par = np.clip(np.abs(xx - 48) / 48.0, 0, 1)
    dord = np.where(xx < 48, 0.8, -0.8)
    reg = build_figure(img, layers, seeds, cfg=FigureConfig(),
                       enclosure=enc_map, parallax=par, depth_order=dord)
    assert reg.abstain_reason is None
    pts = np.array([[24., 48.], [30., 40.], [20., 60.]])
    pe = enc_map[pts[:, 1].astype(int), pts[:, 0].astype(int)]
    filter_seed_points(pts, point_enc=pe, shape=(h, w))
    for k, v in snap.items():
        cur = getattr(layers, k)
        assert (cur is None and v is None) or np.array_equal(cur, v), k
    assert np.array_equal(enc_map, enc0)
    assert np.array_equal(img, img0)
    assert np.array_equal(np.stack(_rgb_to_lab(img), axis=-1), lab_img)


def test_p1_depth_order_never_alters_binary_mask():
    """dord is gain-only: identical binary mask with/without it."""
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(1)
    from mechanisms.consensus.consensus import compute_boundary_layers
    from mechanisms.figure.figure import FigureConfig, build_figure
    img = _two_region_scene()
    h, w = img.shape[:2]
    layers = compute_boundary_layers(img)
    yy, xx = np.mgrid[0:h, 0:w]
    seeds = np.hypot(xx - 24, yy - 48) <= 5
    cfg = FigureConfig()
    r_none = build_figure(img, layers, seeds, cfg=cfg, depth_order=None)
    r_dord = build_figure(
        img, layers, seeds, cfg=cfg,
        depth_order=np.where((xx // 8 + yy // 8) % 2, 1.0, -1.0))
    assert r_none.abstain_reason is None and r_dord.abstain_reason is None
    assert np.array_equal(r_none.mask, r_dord.mask)


def test_p1_temporal_only_support_never_resets_ttl():
    """Only cold-corroborated pops reset the TTL clock; pops whose
    support is temporal-only (the stored mask carrying itself) age
    the state exactly like failures."""
    p = TemporalFigurePersistence(ttl=5)
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    img = np.full((40, 40, 3), 120, np.uint8)
    assert p.store(mask, img, lab_points=np.array([[20., 20.]] * 5))
    assert p.note_outcome(True, corroborated=False) and p.age == 1
    assert p.note_outcome(True, corroborated=False) and p.age == 2
    assert p.note_outcome(False, corroborated=False) and p.age == 3
    # even a popped frame with temporal-only support never rewinds
    assert p.note_outcome(True, corroborated=False) and p.age == 4
    assert p.note_outcome(True, corroborated=True) and p.age == 0


def test_p1_guardrail_lines_untouched():
    """consensus.py both_achroma->0 and contracts.py STRUCTURE LLR
    calibration stay verbatim (do-not-touch pins)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    cons = (root / "mechanisms" / "consensus" / "consensus.py").read_text()
    assert "np.where(both_achroma, 0.0, part1)" in cons
    contracts = (root / "mechanisms" / "contracts" / "contracts.py").read_text()
    #: [Part 3] was the v2 STRUCTURE temperature 0.0241346, deleted
    #: with the v2 tables; the surviving v1 calibration is the pin.
    assert '"STRUCTURE": 0.3593578805181601' in contracts


# ------------------------------------------------------------------ L7

def _snap_stub(rng, n=100, gated=True):
    from mechanisms.attention_memory.memory_attention import PlaceSnapshot
    col = np.tile([20., 10., 18., 9., 2., 3., 0.9, 0.0], (n, 1)) \
        + rng.normal(0, 0.5, (n, 8))
    col[:, 4] = np.abs(col[:, 4])
    col[:, 5] = np.abs(col[:, 5])
    mats = {"COLOUR": col, "SURFACE": rng.normal(0, 1, (n, 10)),
            "BOUNDARY": rng.normal(0, 1, (n, 17)),
            "STRUCTURE": rng.normal(0, 1, (n, 24))}
    grid = np.array([(10 + 14 * (i % 10), 10 + 14 * (i // 10))
                     for i in range(n)], float)
    return PlaceSnapshot(anchors=grid, mats=mats,
                         support_radius=28.0, gated=gated)


def test_l7_low_enc_contrast_defers_freeze():
    from mechanisms.attention_memory.memory_attention import AttentionConfig, MemoryAttention
    rng = np.random.default_rng(2)
    snap = _snap_stub(rng)
    attn = MemoryAttention(AttentionConfig(freeze_min_enc_contrast=0.05))
    assert attn.freeze_anchor(snap, enc_contrast=0.01) is False
    assert attn.deferred_low_enc == 1
    assert attn.last_freeze_enc == pytest.approx(0.01)
    assert not attn.has_anchor
    assert attn.freeze_anchor(snap, enc_contrast=0.20) is True
    assert attn.last_freeze_enc == pytest.approx(0.20)


def test_l7_unmeasured_or_disabled_never_defers():
    from mechanisms.attention_memory.memory_attention import AttentionConfig, MemoryAttention
    rng = np.random.default_rng(3)
    snap = _snap_stub(rng)
    # witness absent (None) -> never defers
    attn = MemoryAttention(AttentionConfig(freeze_min_enc_contrast=0.05))
    assert attn.freeze_anchor(snap, enc_contrast=None) is True
    assert attn.last_freeze_enc is None
    # library default floor 0.0 -> legacy behaviour bit-for-bit
    attn2 = MemoryAttention(AttentionConfig())
    assert attn2.freeze_anchor(_snap_stub(np.random.default_rng(4)),
                               enc_contrast=0.0) is True
    assert attn2.deferred_low_enc == 0


def test_l7_enc_deferral_resets_warmup_streak():
    from mechanisms.attention_memory.memory_attention import AttentionConfig, MemoryAttention
    rng = np.random.default_rng(5)
    attn = MemoryAttention(AttentionConfig(
        freeze_min_info=1.8, freeze_warmup_frames=3,
        freeze_proto_gate=15.0, freeze_min_enc_contrast=0.05))
    mk = lambda: _snap_stub(np.random.default_rng(6))
    assert attn.freeze_anchor(mk(), enc_contrast=0.5) is False   # streak 1
    assert attn.freeze_anchor(mk(), enc_contrast=0.5) is False   # streak 2
    assert attn.freeze_anchor(mk(), enc_contrast=0.01) is False  # reset
    assert attn.freeze_streak == 0 and attn.deferred_low_enc == 1
    assert attn.freeze_anchor(mk(), enc_contrast=0.5) is False   # streak 1
    assert attn.freeze_anchor(mk(), enc_contrast=0.5) is False   # streak 2
    assert attn.freeze_anchor(mk(), enc_contrast=0.5) is True    # frozen


def test_l7_runner_contrast_same_frame_and_cached():
    """Runner witness: enclosed-disc anchors score positive
    contrast, border anchors ~0; enc computed once per frame
    (identity cache)."""
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(1)
    from mechanisms.orchestrator.runner import Stage1Runner
    yy, xx = np.mgrid[0:96, 0:96]
    img = np.full((96, 96, 3), 200, np.uint8)
    img[np.hypot(xx - 48, yy - 48) <= 20] = (70, 70, 70)
    img[np.hypot(xx - 48, yy - 48) <= 22] = (70, 70, 70)
    r = object.__new__(Stage1Runner)
    r._image = img
    r._enc_cache = None
    from types import SimpleNamespace

    def snap_at(pts):
        return SimpleNamespace(anchors=np.asarray(pts, float))
    inside = r._freeze_enc_contrast(snap_at([(48, 48), (44, 52), (52, 44)]))
    border = r._freeze_enc_contrast(snap_at([(1, 1), (94, 2), (2, 94)]))
    assert inside is not None and border is not None
    assert inside > border
    assert abs(border) < 0.15   # [Build Z9 Part 0.3] real check vs 0.0
    enc1 = r._frame_enc_map(img)
    enc2 = r._frame_enc_map(img)
    assert enc1 is enc2
    # absent witnesses never raise / never defer
    r2 = object.__new__(Stage1Runner)
    r2._image = None
    r2._enc_cache = None
    assert r2._freeze_enc_contrast(snap_at([(1, 1)])) is None


# ------------------------------------------------------------------ L9

def test_l9_static_matched_witness_never_resets_ttl():
    """Bank-matched places inside active F_{t-1} with no fg track
    are recorded as static_matched association, but the witness
    never resets TTL: with the cold fg pool Lab-rejected, the pop
    is temporal-only and the persist age advances (2 -> 3)."""
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(1)
    from types import SimpleNamespace
    from mechanisms.attention_memory.memory_attention import AttentionConfig, MemoryAttention, PlaceSnapshot
    from mechanisms.orchestrator.runner import Stage1Runner
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), 215, np.uint8)
    disc = np.hypot(xx - 30, yy - 48) <= 18
    img[disc] = (60, 55, 50)
    rng = np.random.default_rng(9)
    static_pts = [(30 + dx, 48 + dy) for dx, dy in
                  [(0, 0), (6, 0), (-6, 0), (0, 6), (0, -6),
                   (5, 5), (-5, -5), (5, -5)]]
    fg_pts = [(72 + 3 * i, 24 + 7 * i) for i in range(8)]
    out_pts = [(6, 6), (90, 8), (8, 90), (90, 90),
               (48, 6), (48, 90), (6, 48), (90, 48)]
    all_pts = static_pts + fg_pts + out_pts
    n = len(all_pts)
    col = np.tile([20., 10., 18., 9., 2., 3., 0.9, 0.0], (n, 1)) \
        + rng.normal(0, 0.5, (n, 8))
    col[:, 4] = np.abs(col[:, 4])
    col[:, 5] = np.abs(col[:, 5])
    mats = {"COLOUR": col, "SURFACE": rng.normal(0, 1, (n, 10)),
            "BOUNDARY": rng.normal(0, 1, (n, 17)),
            "STRUCTURE": rng.normal(0, 1, (n, 24))}
    bank = PlaceSnapshot(
        anchors=np.asarray(all_pts, float),
        mats={k: v.copy() for k, v in mats.items()},
        support_radius=10.0, gated=True)
    attn = MemoryAttention(AttentionConfig())
    attn._bank = [bank]
    places = [SimpleNamespace(place_id=f"p{i}", anchor=tuple(p))
              for i, p in enumerate(all_pts)]
    readouts = [SimpleNamespace(colour=mats["COLOUR"][i],
                                 surface=mats["SURFACE"][i],
                                 boundary=mats["BOUNDARY"][i],
                                 structure=mats["STRUCTURE"][i])
                for i in range(n)]
    pm = SimpleNamespace(places=places, readouts=readouts,
                         view_id="v:1", support_radius=10.0,
                         object_id="cat")
    fg_ids = {f"p{i}" for i in range(8, 16)}
    r = object.__new__(Stage1Runner)
    r._attn = attn
    r._pm = pm
    r._z5_pm_gated = True
    r._z5_seed_pending = False
    r._cur_view_id = "v:1"
    r._cur_part_id = "part"
    r._z7e_prev_image = img.copy()
    r._enc_cache = None
    r._last_place_to_tid = {}
    r._parts2d = {}
    r._static_matched_pts = np.zeros((0, 2))
    r._ordinal_pairs = ()
    r.last_ordinal_conf = {}
    r._last_ego_T = None
    r.tracks = SimpleNamespace(
        track_of=lambda pid: ("trk" + pid[1:]) if pid in fg_ids else None)
    r._lk_by_track2d = {f"trk{i}": 200 + i for i in range(8, 16)}
    r._positions2d = {200 + i: all_pts[i] for i in range(8, 16)}
    persist = TemporalFigurePersistence(ttl=5)
    assert persist.store(disc, img,
                         lab_points=np.asarray(static_pts, float))
    persist.age = 2
    r._fig_persist = persist
    out = r._update_figure_gain(img)
    assert out is not None
    # static witness: the 8 untracked places inside the disc
    assert len(r._static_matched_pts) == 8
    ent = r._parts2d.get("static_matched:part")
    assert ent is not None and ent["kind"] == "static_matched"
    assert len(ent["points"]) == 8
    # non-TTL-resetting: temporal-only pop ages the state
    assert persist.active and persist.age == 3
    # association: a track on a static place keeps the part label
    r._positions2d[999] = static_pts[0]
    assert r._part_label_for_tid(999) == "part"
    r._positions2d[999] = (90, 90)
    r._cur_part_id = "other"
    assert r._part_label_for_tid(999) == "other"


# ------------------------------------------------------------------ L10

def _l10_runner(exclude):
    from mechanisms.figure.figure import TemporalFigurePersistence
    from mechanisms.orchestrator.runner import Stage1Runner
    img = np.full((96, 96, 3), 180, np.uint8)
    yy, xx = np.mgrid[0:96, 0:96]
    disc = np.hypot(xx - 30, yy - 48) <= 16
    img[disc] = (80, 80, 80)
    # [Part 4] L10 persist ego-exclusion is unconditional; the
    # ``exclude`` knob (kept for helper signature compat) is ignored.
    _ = exclude
    r = Stage1Runner([])
    persist = TemporalFigurePersistence(ttl=5)
    assert persist.store(disc, img)
    r._fig_persist = persist
    r._z7e_prev_image = img.copy()
    return r, img, disc


def test_l10_excludes_persist_interior_from_ego_witnesses():
    # 30 spread bg points (camera pan +2x) + 10 inside F_{t-1}
    # (still object: zero displacement, mislabelled bg rows).
    outside = np.array([(6 + 12 * (i % 8), 8 + 11 * (i // 8))
                        for i in range(30)], float) + np.array([40., 20.])
    inside = np.array([(30 + dx, 48 + dy) for dx, dy in
                       [(0, 0), (5, 0), (-5, 0), (0, 5), (0, -5),
                        (4, 4), (-4, -4), (4, -4), (-4, 4), (8, 0)]], float)
    prev_xy = np.vstack([outside, inside])
    cur_xy = prev_xy.copy()
    cur_xy[:30] += (2.0, 0.0)
    bg = np.ones(len(prev_xy), bool)

    r, img, disc = _l10_runner(True)
    r.step_frame(image=img, prev_xy=prev_xy, cur_xy=cur_xy, bg_mask=bg,
                 tracked_ids=[], view_id="v:1", object_id="x",
                 depths=None, prev_graph=None, fg_mask=None,
                 R_cam_part=None, c_cam=None, ref_dist=None,
                 part_id="part")
    bg_eff = r._last_bg_tracks[2]
    assert r._l10_last_excluded == 10
    assert bg_eff[:30].all() and not bg_eff[30:].any()

    # [Part 4] exclusion is unconditional: the legacy flag-off
    # behaviour is deleted (abstention when the witness set would
    # collapse is covered by the next test).


def test_l10_abstains_when_witness_set_would_collapse():
    # only 14 bg rows, 10 inside F: exclusion would leave 4 (<12)
    # -> original bg_eff kept untouched.
    outside = np.array([(8, 8), (88, 8), (8, 88), (88, 88)], float)
    inside = np.array([(30 + dx, 48 + dy) for dx, dy in
                       [(0, 0), (5, 0), (-5, 0), (0, 5), (0, -5),
                        (4, 4), (-4, -4), (4, -4), (-4, 4), (8, 0)]], float)
    prev_xy = np.vstack([outside, inside])
    cur_xy = prev_xy + (1.0, 0.0)
    bg = np.ones(len(prev_xy), bool)
    r, img, _ = _l10_runner(True)
    r.step_frame(image=img, prev_xy=prev_xy, cur_xy=cur_xy, bg_mask=bg,
                 tracked_ids=[], view_id="v:1", object_id="x",
                 depths=None, prev_graph=None, fg_mask=None,
                 R_cam_part=None, c_cam=None, ref_dist=None,
                 part_id="part")
    assert r._last_bg_tracks[2].all()
    assert r._l10_last_excluded == 0
