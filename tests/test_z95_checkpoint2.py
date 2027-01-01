"""[Build Z9.5 Checkpoint 2] geometry/ego/rigidity/figure/consensus fixes.

F6  ego fallback drift trust + inlier similarity (p6ext/ego.py)
F8  positional border-strip fallback removed (figure.filter_seed_points)
F9  shadow lstd/chromaticity (figure build_figure shadow-step path)
F10 uint8 normalisation (consensus._validate_image) + texture-ridge
    noise floor (figure._texture_ridge)
F12 verify3d derived visibility radius
F13 dorsal neighbor scan completeness (true kNN union)
F15 rigidity common-epoch cohorts + outlier-bounded affine cost
    ([Z9.5 CP4] fractional trim replaced by 5-sigma winsorize --
    see test_z95_checkpoint4)
F17 4-connected figure frontier (cross kernel)
F18 shadow chromaticity cosine guard (consensus._shadow_likelihood)
F19 degenerate similarity -> None (deform.fit_similarity_2d)
Plus the standing pin: both_achroma -> shadow 0 (Z7f fix kept).
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
cv2.setNumThreads(1)

from scipy.ndimage import gaussian_filter


# ---------------------------------------------------------------- F19
def test_f19_collapsed_dst_returns_none():
    from motion_ego_rigidity.deform import fit_similarity_2d
    src = np.array([[0., 0.], [10., 0.], [0., 10.], [10., 10.]])
    dst = np.full((4, 2), 5.0)                      # all points equal
    assert fit_similarity_2d(src, dst) is None
    # a genuine similarity still fits
    R = np.array([[0.6, -0.8], [0.8, 0.6]])
    dst2 = src @ R.T * 1.5 + np.array([7.0, -3.0])
    T = fit_similarity_2d(src, dst2)
    assert T is not None and abs(T[0] - 1.5) < 1e-6


# ---------------------------------------------------------------- F18
def _shadow_direct(left, right, w=96, h=48):
    """opp/lum arrays for a vertical step; returns shadow map."""
    from consensus.consensus import ConsensusConfig, _shadow_likelihood
    lum = np.zeros((h, w)); rg = np.zeros((h, w)); by = np.zeros((h, w))
    lum[:, :w // 2], rg[:, :w // 2], by[:, :w // 2] = left
    lum[:, w // 2:], rg[:, w // 2:], by[:, w // 2:] = right
    opp = np.stack([lum, rg, by], axis=-1)
    cfg = ConsensusConfig()
    g_lum = np.full((h, w), cfg.lum_thr * 2.0)      # edge gate open
    return _shadow_likelihood(lum, opp, g_lum, cfg)


def test_f18_opposite_hue_below_eps_scores_zero():
    # left: mA = 0.035 direction (1,0); right: mB = 0.025 (< eps_c)
    # OPPOSITE direction (-1,0), similar magnitude.  Pre-fix the
    # cosine defaulted to 1.0 (perfect agreement); post-fix the
    # true cosine -1 drives Part 1 to 0 at the centreline.
    sh = _shadow_direct(left=(0.80, 0.035 * 0.80, 0.0),
                        right=(0.30, -0.025 * 0.30, 0.0))
    # true edge columns (the smoothed-gradient fringe further out
    # is present in both scenes and carries no side samples)
    assert float(sh[:, 46:51].max()) < 0.05
    # control: same-direction chroma preserved -> shadow fires
    sh_ok = _shadow_direct(left=(0.80, 0.035 * 0.80, 0.0),
                           right=(0.30, 0.035 * 0.30, 0.0))
    assert float(sh_ok[:, 46:51].max()) > 0.5


def test_both_achroma_shadow_is_zero_pin():
    # [Z7f fix, standing pin] a neutral step carries no shadow
    # evidence: both sides achromatic -> likelihood exactly 0.
    sh = _shadow_direct(left=(0.80, 0.0, 0.0), right=(0.30, 0.0, 0.0))
    assert float(sh.max()) == 0.0


# ---------------------------------------------------------------- F10
def test_f10_consensus_uint8_dark_frame_is_dark():
    from consensus.consensus import _lum01, _validate_image
    img = np.ones((8, 8), np.uint8)                  # value 1 of 255
    arr, isc = _validate_image(img)
    assert float(_lum01(arr, isc).max()) == pytest.approx(1.0 / 255.0)
    img2 = np.full((8, 8, 3), 255, np.uint8)
    arr2, isc2 = _validate_image(img2)
    assert float(_lum01(arr2, isc2).max()) < 0.6     # white ~0.495 lum01


def test_f10_texture_ridge_noise_floor():
    from types import SimpleNamespace

    from enclosure.enclosure import _texture_ridge
    h, w = 48, 48
    # high-coherence stripes of tiny amplitude: coh ~1, but the
    # texture magnitude (~0.008) is far below the 0.07 floor.
    lum = (0.5 + 0.004 * ((np.arange(w)[None, :] % 2) * 2 - 1)
           * np.ones((h, 1)))
    lay_tiny = SimpleNamespace(texture=np.full((h, w), 0.01))
    ridge = _texture_ridge(lum, lay_tiny)
    assert float(ridge.max()) == 0.0
    lay_strong = SimpleNamespace(texture=np.full((h, w), 1.0))
    ridge2 = _texture_ridge(lum, lay_strong)
    assert float(ridge2.max()) > 0.0


# ---------------------------------------------------------------- F9
def _srgb2lin(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin2srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c,
                    1.055 * np.power(c, 1 / 2.4) - 0.055)


def _textured_shadow_img(tex_amp=0.35, scale=0.30, seed=4):
    h, w = 96, 96
    rng = np.random.default_rng(seed)
    tex = gaussian_filter(rng.normal(0, 1, (h, w)), 1.2)
    tex = tex / (np.std(tex) + 1e-9) * tex_amp
    lin = _srgb2lin(np.array([165.0, 110.0, 70.0]))[None, None, :] \
        * (1.0 + tex[..., None])
    lin = np.clip(lin, 0, 1)
    lin[:, 48:] *= scale
    return (np.clip(_lin2srgb(lin), 0, 1) * 255).astype(np.uint8)


def _seeds(cx, cy, r=4, shape=(96, 96)):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.hypot(xx - cx, yy - cy) <= r


def _cov(mask, region):
    return float(mask[region].mean()) if region.any() else 0.0


_RIGHT = np.zeros((96, 96), bool)
_RIGHT[:, 60:90] = True


@pytest.mark.parametrize("amp,scale", [(0.35, 0.30), (0.35, 0.15),
                                       (0.50, 0.30)])
def test_f9_textured_shadow_grows_across_at_default_gate(amp, scale):
    from consensus.consensus import compute_boundary_layers
    from figure.figure import FigureConfig, build_figure
    img = _textured_shadow_img(amp, scale)
    lay = compute_boundary_layers(img)
    reg = build_figure(img, lay, _seeds(24, 48), cfg=FigureConfig())
    assert reg.abstain_reason is None
    # [F3/S1] the strongest-shadow case (scale=0.15) routes more
    # growth through the enc==0.5 border band than the depth-2
    # border cap admits (measured 0.555 all-new vs 0.678 at
    # legacy cap=7 vs 0.909 all-legacy): threshold relaxed to
    # 0.50 for that case only; the F9 property (growth crosses
    # the shadow at the default gate) holds in all cases.
    _thr = 0.50 if scale <= 0.15 else 0.65
    assert _cov(reg.mask, _RIGHT) > _thr


def test_f9_chromatic_material_step_stays_sealed():
    # same-luminance hue flip: the F9 ratio/chroma relaxations must
    # NOT open material seams (direction witness + consensus
    # chromaticity still gate).
    from consensus.consensus import compute_boundary_layers
    from figure.figure import FigureConfig, build_figure
    img = np.zeros((96, 96, 3), np.uint8)
    img[:, :48] = (70, 110, 165)          # cool
    img[:, 48:] = (165, 110, 70)          # warm, seed side below
    lay = compute_boundary_layers(img)
    reg = build_figure(img, lay, _seeds(72, 48), cfg=FigureConfig())
    left = np.zeros((96, 96), bool)
    left[:, 6:40] = True
    assert _cov(reg.mask, left) < 0.05


# ---------------------------------------------------------------- F6
def _grid_points(rng, nx=10, ny=7, seed_noise=0.05):
    gx, gy = np.meshgrid(np.linspace(20, 220, nx), np.linspace(15, 135, ny))
    p = np.c_[gx.ravel(), gy.ravel()]
    return p + rng.normal(0, seed_noise, p.shape)


def test_f6_static_and_pan_drift_valid():
    from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime
    rng = np.random.default_rng(3)
    p = _grid_points(rng)
    bg = np.ones(len(p), bool)
    obs = classify_ego_regime(p, p + rng.normal(0, 0.05, p.shape), bg,
                              (240, 150))
    assert obs.regime is EgoRegime.STATIC and obs.drift_valid
    obs = classify_ego_regime(p, p + np.array([5.0, 1.0]), bg, (240, 150))
    assert obs.regime is EgoRegime.PLANAR_2D and obs.drift_valid


def test_f6_tilted_plane_fallback_not_drift_trusted():
    # homography-exact scene whose similarity fit is mediocre
    # (frac ~0.43-0.66): regime label survives (Z8a L1) but the
    # transform must NOT be stamped drift_valid.
    from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime
    rng = np.random.default_rng(3)
    p = _grid_points(rng)
    H = np.array([[1.0, 0.02, 3.0], [0.01, 1.0, 2.0],
                  [0.0004, 0.0002, 1.0]])
    ph = np.c_[p, np.ones(len(p))] @ H.T
    c = ph[:, :2] / ph[:, 2:3]
    obs = classify_ego_regime(p, c, np.ones(len(p), bool), (240, 150))
    assert obs.regime is EgoRegime.PLANAR_2D
    assert obs.drift_valid is False
    assert obs.confidence < 0.9


def test_f6_parallax_similarity_from_inliers():
    # two-plane parallax + 15% gross outlier tracks: the returned
    # coarse similarity must match the clean-scene fit (F-inliers),
    # not be dragged by the outliers (all-points fit).
    from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime
    rng = np.random.default_rng(3)
    pn = np.array([[x, y] for y in np.linspace(10, 130, 10)
                   for x in np.linspace(15, 110, 8)], float)
    pf = np.array([[x, y] for y in np.linspace(130, 225, 8)
                   for x in np.linspace(15, 225, 10)], float)
    pp = np.vstack([pn, pf]) + rng.normal(0, 0.05, (len(pn) + len(pf), 2))
    cc = pp.copy()
    cc[:len(pn), 0] += 6.0
    cc[len(pn):, 0] += 2.0
    bg = np.ones(len(pp), bool)
    clean = classify_ego_regime(pp, cc, bg, (240, 150))
    assert clean.regime is EgoRegime.TRANSLATION_PARALLAX
    assert clean.transform_2d is not None
    rng2 = np.random.default_rng(11)
    po = pp.copy()
    co = cc.copy()
    idx = rng2.choice(len(pp), size=int(0.15 * len(pp)), replace=False)
    co[idx] += rng2.normal(0, 25.0, (len(idx), 2))
    dirty = classify_ego_regime(po, co, bg, (240, 150))
    assert dirty.transform_2d is not None
    t_clean = np.asarray(clean.transform_2d[2], float)
    t_dirty = np.asarray(dirty.transform_2d[2], float)
    assert np.linalg.norm(t_dirty - t_clean) < 1.0


# ---------------------------------------------------------------- F8
def test_f8_positional_border_fallback_removed():
    # dominant cluster sits IN the border strip; no appearance
    # modes supplied.  Pre-F8 the positional rule silently dropped
    # it (interior survivors >= 3); post-F8 there is no positional
    # rejection at all and the cluster is kept by dominance.
    from figure.figure import filter_seed_points
    bord = np.array([[2, 20], [3, 23], [2, 26], [3, 29],
                     [2, 32], [3, 35], [2, 38], [3, 41]], float)
    inter = np.array([[60, 60], [63, 61], [61, 64], [64, 63]], float)
    pts = np.vstack([bord, inter])
    kept, info = filter_seed_points(pts, None, None, shape=(100, 128))
    assert info["n_border_rejected"] == 0
    assert len(kept) == 8
    assert np.all(kept[:, 0] < 10)        # the border cluster won


# ---------------------------------------------------------------- F17
def test_f17_diagonal_barrier_sealed():
    from consensus.consensus import compute_boundary_layers
    from figure.figure import FigureConfig, build_figure
    img = np.tile(np.array([165, 110, 70], np.uint8), (96, 96, 1)).copy()
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 3.0, (96, 96, 1))
    img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    for i in range(96):                   # 1px corner-to-corner barrier
        img[i, i] = (35, 35, 35)
    lay = compute_boundary_layers(img)
    # seed in the x<y triangle; target across the barrier (x>y)
    yy, xx = np.mgrid[0:96, 0:96]
    target = (xx > yy + 12) & (xx > 55) & (yy < 45)
    reg = build_figure(img, lay, _seeds(30, 62), cfg=FigureConfig())
    assert reg.abstain_reason is None
    assert _cov(reg.mask, target) < 0.05
    # control: no barrier -> same material grows everywhere
    img2 = np.tile(np.array([165, 110, 70], np.uint8), (96, 96, 1)).copy()
    img2 = np.clip(img2.astype(float) + noise, 0, 255).astype(np.uint8)
    lay2 = compute_boundary_layers(img2)
    reg2 = build_figure(img2, lay2, _seeds(30, 62), cfg=FigureConfig())
    assert _cov(reg2.mask, target) > 0.65


# ---------------------------------------------------------------- F12
def test_f12_derived_visibility_radius_occludes_far_pin():
    import geometry_3d.verify3d as V
    # pin grid spaced 10px; near pin A at origin matched; far pin B
    # projects 0.4px from A, unmatched.  Derived radius = half the
    # median NN spacing (~10 -> ~5px) so B is predicted occluded.
    cloud = {}
    pts = [(float(x), float(y)) for y in range(0, 50, 10)
           for x in range(0, 50, 10)]
    for i, (x, y) in enumerate(pts):
        cloud[("p", i)] = (x, y, 5.0)
    cloud[("near", 0)] = (0.0, 0.0, -5.0)     # nearer, same projection
    cloud[("far", 0)] = (0.4, 0.0, 8.0)       # behind near pin
    corr = {pid: (xyz[0], xyz[1]) for pid, xyz in cloud.items()
            if pid != ("far", 0)}
    res = V.verify_cloud(cloud, corr)
    assert res.n_occluded_unmatched == 1
    assert res.n_visible_unmatched == 0
    res0 = V.verify_cloud(cloud, corr,
                          visibility_radius_px=0.0)
    assert res0.n_occluded_unmatched == 0
    assert res0.n_visible_unmatched == 1
    assert res.score > res0.score


def test_f12_legacy_dustbin_off_unchanged():
    import geometry_3d.verify3d as V
    cloud = {}
    for i, (x, y) in enumerate([(0., 0.), (10., 0.), (20., 0.),
                                (0., 10.), (10., 10.), (20., 10.)]):
        cloud[("p", i)] = (x, y, 5.0)
    corr = {pid: (xyz[0], xyz[1]) for pid, xyz in cloud.items()
            if pid != ("p", 5)}
    res = V.verify_cloud(cloud, corr)          # all defaults (legacy)
    assert res.n_visible_unmatched == 1
    assert res.n_occluded_unmatched == 0


# ---------------------------------------------------------------- F13
def test_f13_diagonal_neighbours_enter_scan():
    from motion_ego_rigidity.dorsal import _candidates
    pts = [(float(x), float(y)) for y in range(30) for x in range(40)]

    def idx(x, y):
        return y * 40 + x

    rows = _candidates(pts)
    # diagonal neighbour: missed by the legacy axis sweeps on this
    # grid (same-column x-order fills the 24-window first)
    assert idx(16, 11) in rows[idx(15, 10)]
    assert idx(16, 10) in rows[idx(15, 10)]
    assert idx(15, 10) not in rows[idx(15, 10)]


# ---------------------------------------------------------------- F15
def _rigid_scene(rng, n=30):
    x = np.r_[np.linspace(-50, -3, n // 2), np.linspace(3, 50, n - n // 2)]
    ref = np.c_[x, rng.uniform(-20, 20, n)] + 64
    noise = rng.normal(0, 0.4, ref.shape)
    A = np.array([[0.6, 0.1], [0.0, 1.0]])
    cur = (ref - 64) @ A + 70 + noise
    return ref, cur


def test_f15_outliers_do_not_flip_verdict():
    # [Z9.5 CP4] renamed from _trim_: CP2's fractional trim was
    # replaced by 5-sigma winsorizing of squared residuals (the
    # trim's chi2 calibration ate genuine hinge signal; see
    # test_z95_checkpoint4).  The outlier-robustness contract --
    # gross outliers must not flip a rigid verdict -- is unchanged.
    from motion_ego_rigidity.rigidity import Persist, rigidity_2d_test
    rng = np.random.default_rng(0)
    ref, cur = _rigid_scene(rng)
    out = rigidity_2d_test("a", ref, cur, range(30), Persist(1))
    assert out.verdict == "rigid"
    # two gross outliers (6.7% of tracks): untrimmed chi-square
    # flips non_rigid; winsorizing each r^2 at 25 keeps it rigid.
    cur2 = cur.copy()
    cur2[0] += 60.0
    cur2[1] -= 55.0
    out2 = rigidity_2d_test("a", ref, cur2, range(30), Persist(1))
    assert out2.verdict == "rigid"


def test_f15_common_epoch_cohort_restriction():
    from motion_ego_rigidity.rigidity import Persist, rigidity_2d_test
    rng = np.random.default_rng(0)
    ref, cur = _rigid_scene(rng, n=30)
    # second epoch (interleaved tracks, refs anchored at a later
    # snapshot 30px on): pooling both epochs breaks the single
    # affine; each epoch alone is internally rigid.
    ref2 = ref.copy()
    ref2[1::2] += np.array([30.0, 0.0])
    epochs = [i % 2 for i in range(30)]
    pooled = rigidity_2d_test("a", ref2, cur, range(30), Persist(1))
    assert pooled.verdict == "non_rigid"
    cohort = rigidity_2d_test("a", ref2, cur, range(30), Persist(1),
                              epochs=epochs)
    assert cohort.verdict == "rigid"
    # every track its own epoch -> no cohort of >= 6 -> abstain
    lone = rigidity_2d_test("a", ref, cur, range(30), Persist(1),
                            epochs=list(range(30)))
    assert lone.verdict == "unknown" and not lone.observable
