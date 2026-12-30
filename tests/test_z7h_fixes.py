"""[Build Z7h] screened-Poisson enclosure (replacing the Z7g 4-wall
chamfer), single-diffuse runner wiring, temporal_validation_empty
stale-prob clear, and the <2-valid-row colour-prototype abstention.

Calibration discipline: every threshold below was measured on
synthetics only (probe table in docs/verification/xray_z7h/
findings.md); cat3/white are never used here.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import uniform_filter as _uf

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import mechanisms.figure.figure as FIG
from mechanisms.consensus.consensus import compute_boundary_layers
from mechanisms.figure.figure import TemporalFigurePersistence, build_figure, seeds_from_points
from mechanisms.enclosure.enclosure import _diffuse_enclosure
from mechanisms.attention_memory.memory_attention import PlaceSnapshot, _colour_prototype
from mechanisms.orchestrator.runner import Stage1Runner

H, W = 96, 128
_YY, _XX = np.mgrid[0:H, 0:W]
_R = np.sqrt((_XX - 64) ** 2 + (_YY - 48) ** 2)


def _ring(cx, cy, rad, val=1.0, gap=None):
    rr = np.sqrt((_XX - cx) ** 2 + (_YY - cy) ** 2)
    e = np.zeros((H, W))
    m = np.abs(rr - rad) <= 1.5
    if gap is not None:
        ang = np.degrees(np.arctan2(_YY - cy, _XX - cx))
        m &= ~((ang > gap[0]) & (ang < gap[1]))
    e[m] = val
    return e


def _scene(base, seed=3, shape=(96, 128)):
    """z7e-recipe synthetic: textured disk on noisy background."""
    rng = np.random.default_rng(seed)
    h, w = shape
    bg = (150 + 22 * rng.standard_normal((h, w, 3)))
    for c in range(3):
        bg[:, :, c] = _uf(bg[:, :, c], size=3, mode="reflect")
    yy, xx = np.mgrid[0:h, 0:w]
    m = (xx - 64) ** 2 + (yy - 48) ** 2 <= 18 ** 2
    tex = 45 * rng.standard_normal((h, w))
    obj = np.stack([base[0] + tex, base[1] + 0.7 * tex,
                    base[2] + 0.5 * tex], axis=-1)
    img = bg.copy()
    img[m] = obj[m]
    return img.clip(0, 255).astype(np.uint8), m


# ----------------------------------------------------------------------
# 1. screened-Poisson enclosure probe table (synthetics only)
# ----------------------------------------------------------------------
def test_screened_poisson_probe_table():
    yy, xx, r = _YY, _XX, _R
    # empty barrier -> identically zero
    enc0 = _diffuse_enclosure((H, W), np.zeros((H, W)))
    assert float(enc0.max()) == 0.0

    # single bars: no wake behind the bar (the Z7g chamfer painted
    # axis-aligned box shadows here on live frames)
    bar_h = np.zeros((H, W)); bar_h[48, 40:89] = 1.0
    enc_bh = _diffuse_enclosure((H, W), bar_h)
    behind_h = enc_bh[(yy >= 68) & (xx >= 40) & (xx < 89) & (yy < 88)]
    assert float(np.percentile(behind_h, 95)) < 0.01
    # [Build Z8b Bug 0.1] strict bound restored: with the top/left
    # Dirichlet folds restored the whole-frame p95 reads 0.0035
    # (the Z8a build's 0.302 was the cold-sink artifact).
    assert float(np.percentile(enc_bh, 95)) < 0.01
    bar_v = np.zeros((H, W)); bar_v[24:73, 64] = 1.0
    enc_bv = _diffuse_enclosure((H, W), bar_v)
    behind_v = enc_bv[(xx >= 84) & (yy >= 24) & (yy < 73) & (xx < 124)]
    assert float(np.percentile(behind_v, 95)) < 0.01

    # closed rings: flat high plateau, ~0 outside
    # [Build Z8b Bug 0.1] strict Z7h bounds restored (fixed
    # operator measures out_max 0.0000 at all radii; the Z8a
    # build's outer shadow was the dropped-fold artifact).
    closed_in = {}
    for rad, lo in ((6, 0.55), (15, 0.70), (28, 0.70)):
        enc = _diffuse_enclosure((H, W), _ring(64, 48, rad))
        inn = enc[r <= rad * 0.5]
        spread = float(np.percentile(inn, 95) - np.percentile(inn, 5))
        assert float(inn.mean()) > lo
        assert spread <= 0.15
        assert float(enc[r >= rad + 8].max()) < 0.02
        closed_in[rad] = float(inn.mean())

    # off-centre ring: flat plateau, quiet exterior
    ro = np.sqrt((xx - 32) ** 2 + (yy - 32) ** 2)
    enc_off = _diffuse_enclosure((H, W), _ring(32, 32, 15))
    inn = enc_off[ro <= 7]
    assert float(inn.mean()) > 0.70
    assert float(np.percentile(inn, 95) - np.percentile(inn, 5)) <= 0.15
    out = enc_off[ro >= 23]
    # [Build Z8b Bug 0.1] strict bounds restored (measured
    # out-mean 0.0035, out-p95 0.0213 under the fixed operator).
    assert float(out.mean()) < 0.02
    assert float(np.percentile(out, 95)) < 0.05

    # open C (60-degree gap): clearly below the closed ring, smooth
    enc_open = _diffuse_enclosure((H, W), _ring(64, 48, 15, gap=(-30, 30)))
    open_in = float(enc_open[r <= 5].mean())
    assert 0.30 < open_in < closed_in[15] - 0.10

    # soft rings: clear positive contrast at e=0.5 and e=0.25
    for val, lo in ((0.5, 0.40), (0.25, 0.25)):
        enc_s = _diffuse_enclosure((H, W), _ring(64, 48, 15, val=val))
        contrast = float(enc_s[r <= 7].mean() - enc_s[r >= 23].mean())
        assert contrast > lo

    # 3px gap in the ring: honest partial enclosure, below closed
    e_gap = _ring(64, 48, 15)
    e_gap[32:35, 63:66] = 0.0
    enc_gap = _diffuse_enclosure((H, W), e_gap)
    gap_in = float(enc_gap[r <= 7].mean())
    assert 0.40 < gap_in < closed_in[15]

    # ring touching the border: still encloses, no box/cliff blow-up
    rb = np.sqrt((xx - 18) ** 2 + (yy - 18) ** 2)
    enc_bt = _diffuse_enclosure((H, W), _ring(18, 18, 18))
    assert np.isfinite(enc_bt).all()
    assert float(enc_bt[rb <= 8].mean()) > 0.40

    # speckle clutter (e=0.15-0.30) must not inflate the background
    rng = np.random.default_rng(0)
    e_cl = np.zeros((H, W))
    for _ in range(40):
        y, x = rng.integers(4, 92), rng.integers(4, 124)
        ln = int(rng.integers(2, 7))
        v = float(rng.uniform(0.15, 0.30))
        if rng.random() < 0.5:
            e_cl[y, x:x + ln] = v
        else:
            e_cl[y:y + ln, x] = v
    enc_cl = _diffuse_enclosure((H, W), e_cl)
    # [Build Z8b Bug 0.1] strict bounds restored (measured
    # mean 0.0181 / p95 0.0599 / max 0.1263 under the fixed
    # operator, matching the Z7h probe table).
    assert float(enc_cl.mean()) < 0.04
    assert float(np.percentile(enc_cl, 95)) < 0.10
    assert float(enc_cl.max()) < 0.25


# ----------------------------------------------------------------------
# 2. build_figure precomputed-enclosure parity + validation
# ----------------------------------------------------------------------
def test_build_figure_precomputed_enclosure_bit_parity(monkeypatch):
    img, disk = _scene((165., 65., 45.))
    layers = compute_boundary_layers(
        img, flow=np.zeros(img.shape[:2] + (2,)))
    pts = [(float(x), float(y)) for y in range(40, 57, 4)
           for x in range(56, 73, 4)]
    seeds = seeds_from_points(pts, img.shape[:2], radius=2)

    calls = {"n": 0}
    orig = FIG._enclosure_map

    def counting(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(FIG, "_enclosure_map", counting)
    reg_none = build_figure(img, layers, seeds)
    assert calls["n"] == 1                      # internally computed
    reg_pre = build_figure(img, layers, seeds,
                           enclosure=reg_none.enclosure)
    assert calls["n"] == 1                      # NOT recomputed

    assert reg_none.abstain_reason is None      # exercised the pop path
    assert np.array_equal(reg_pre.mask, reg_none.mask)
    assert np.array_equal(reg_pre.prob, reg_none.prob)
    assert np.array_equal(np.asarray(reg_pre.ownership),
                          np.asarray(reg_none.ownership))
    assert np.array_equal(reg_pre.enclosure, reg_none.enclosure)
    # production enc-contrast definition (in-mean - out-mean over the
    # published mask) is exactly the contrib bookkeeping [Build Z7h R4]
    enc = reg_pre.enclosure
    m = reg_pre.mask
    expect = float(enc[m].mean() - enc[~m].mean())
    assert abs(reg_pre.contributions["enclosure_contrast"]
               - expect) < 1e-6
    assert abs(reg_pre.contributions["enclosure_mean_out_mask"]
               - float(enc[~m].mean())) < 1e-6

    # validation: wrong shape / non-finite raise like parallax does
    with pytest.raises(ValueError):
        build_figure(img, layers, seeds,
                     enclosure=np.zeros((8, 8), np.float32))
    bad = reg_none.enclosure.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        build_figure(img, layers, seeds, enclosure=bad)


# ----------------------------------------------------------------------
# 3. runner: _enclosure_map runs exactly once per _update_figure_gain
#    (i.e. once per step_frame, its only caller)
# ----------------------------------------------------------------------
def _stub_runner():
    r = Stage1Runner.__new__(Stage1Runner)
    return r


def test_runner_enclosure_exactly_once(monkeypatch):
    img, _ = _scene((165., 65., 45.))
    calls = {"n": 0}
    orig = FIG._enclosure_map

    def counting(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(FIG, "_enclosure_map", counting)
    r = _stub_runner()
    r._update_figure_gain(img)
    assert calls["n"] == 1
    assert r.last_figure_region is not None
    # second call on the SAME frame array still diffuses only once
    # [Build Z8d L7]: the per-frame enc_map is identity-cached and
    # shared between the freeze witness and _update_figure_gain --
    # it is computed exactly once per distinct frame array, never
    # recomputed inside build_figure, and a new frame array (a copy)
    # always misses and diffuses exactly once more.
    r._update_figure_gain(img)
    assert calls["n"] == 1
    r._update_figure_gain(img.copy())
    assert calls["n"] == 2
    # [Build Z9 Part 0.2] step_frame CLEARS the cache at entry:
    # same-frame reuse holds inside one step_frame, but the next
    # step_frame recomputes even when the caller mutates and
    # reuses the SAME ndarray buffer (no stale t-1 enc_map).
    r2 = Stage1Runner([])
    _kw = dict(prev_xy=np.zeros((0, 2)), cur_xy=np.zeros((0, 2)),
               bg_mask=np.zeros(0, bool), tracked_ids=[],
               object_id="x", prev_graph=None, fg_mask=None,
               part_id="part")
    _buf = img.copy()
    _n0 = calls["n"]
    r2.step_frame(image=_buf, view_id="z9v0", **_kw)
    assert calls["n"] == _n0 + 1          # fresh compute, frame 1
    r2._update_figure_gain(_buf)
    assert calls["n"] == _n0 + 1          # same-frame reuse
    _buf[5:15, 5:15] = (10, 230, 10)      # mutate same buffer
    r2.step_frame(image=_buf, view_id="z9v1", **_kw)
    assert calls["n"] == _n0 + 2          # entry clear -> fresh


# ----------------------------------------------------------------------
# 4. temporal_validation_empty clears stale prob/ownership
# ----------------------------------------------------------------------
def test_temporal_validation_empty_clears_prob_and_ownership(monkeypatch):
    img1, mask = _scene((165., 65., 45.))
    img2, _ = _scene((45., 80., 180.))       # same geometry, new colour
    persist = TemporalFigurePersistence()
    persist.store(mask, img1)
    assert persist.active and persist.lab is not None

    # seed filter without the belief-Lab gate (the state in which the
    # temporal seeds survive but the validated trim rejects the whole
    # grown mask against the stored prototype)
    orig_fsp = FIG.filter_seed_points

    def wrap_fsp(pts, pc, plab=None, *a, **kw):
        kw["belief_lab"] = None
        return orig_fsp(pts, pc, plab, *a, **kw)

    monkeypatch.setattr(FIG, "filter_seed_points", wrap_fsp)
    r = _stub_runner()
    r._fig_persist = persist
    r._z7e_prev_image = img1.copy()
    r._update_figure_gain(img2)
    reg = r.last_figure_region
    assert reg.abstain_reason == "temporal_validation_empty"
    # stale fused prob of the rejected pop must not survive: zeroed,
    # dtype preserved (float32, matching build_figure._abstain)
    assert reg.prob is not None
    assert reg.prob.dtype == np.float32
    assert float(np.abs(reg.prob).max()) == 0.0
    assert reg.ownership is None
    assert int(reg.mask.sum()) == 0 and reg.mask_pixels == 0
    assert not reg.contour.any()


# ----------------------------------------------------------------------
# 5. _colour_prototype abstains below two valid rows [Build Z7h]
# ----------------------------------------------------------------------
def test_colour_prototype_requires_two_valid_rows():
    valid = [3.7, 10.9, 3.4, 10., 3.2, 8.4, 0.94, 0.]
    abst = [3.7, 10.9, 3.4, 10., 3.2, 8.4, 0.94, 1.0]
    lowconf = [3.7, 10.9, 3.4, 10., 3.2, 8.4, 0.10, 0.]

    def snap(rows):
        m = np.array(rows, float)
        anchors = np.column_stack([np.arange(len(rows)) * 10.,
                                   np.zeros(len(rows))])
        return PlaceSnapshot(anchors=anchors, mats={"COLOUR": m},
                             support_radius=30.0, gated=True)

    # exactly one valid row -> None (was: a 1-row "median")
    assert _colour_prototype(snap([valid] + [abst] * 5)) is None
    # one valid + rest low-confidence -> None
    assert _colour_prototype(snap([valid] + [lowconf] * 5)) is None
    # two valid rows -> median over exactly those rows
    v2 = [8.7, 12.9, 5.4, 11., 4.2, 9.4, 0.94, 0.]
    proto = _colour_prototype(snap([valid, v2] + [abst] * 4))
    assert proto is not None
    assert np.allclose(proto,
                       np.median(np.array([valid, v2])[:, :6], axis=0))
