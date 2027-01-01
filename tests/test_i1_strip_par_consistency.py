"""[I1b] strip/grow parallax consistency (H3b waiver reconciliation).

Live mechanism (I1a measured on cat1 t15 / cat3 t15 / white t30):
growth waives the par_hard veto inside strong enclosure
(figure.py:1668, `_par_eroded | enc>0.85`) but the post-closing
strip used `~_par_eroded | _par_corr` only (1795-1800).  On
coldstart frames the eroded belief is EMPTY, so the strip removed
every uncorroborated par_hard filled px -- 251 truly-removed
torso px on cat1 t15 that growth had deliberately admitted
(631/882 stripped px were no-ops via the `region` union) --
fragmenting hole-fill additions the waiver exists to protect.

Fix under test: the strip uses the SAME inside-definition as
growth (`_par_eroded | enclosure>0.85`), so corroborated depth
edges block both paths and uncorroborated in-enclosure par_hard
is treated identically by grow and strip.  Pins:
A. leaking enclosure + uncorroborated par ridge: growth crosses
   (H3b intact) and strip removes NOTHING (par_stripped_px==0).
B. corroborated ridge: growth AND strip both block.
C. enclosed hole with par band across it: hole-fill additions
   on par_hard px inside the enclosure are retained.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter as gf

from consensus.consensus import compute_boundary_layers
from figure.figure import FigureConfig, build_figure, seeds_from_points

H, W = 96, 128
_CFG = FigureConfig(parallax_hard=0.25)


def _lab2rgb(L, A, B):
    lab8 = np.stack([np.clip(L * 2.55, 0, 255), np.clip(A + 128, 0, 255),
                     np.clip(B + 128, 0, 255)], axis=2).astype(np.uint8)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB)


def _layers(img):
    return compute_boundary_layers(img, flow=np.zeros(img.shape[:2] + (2,)))


def _uniform_scene(seed=3):
    rng = np.random.default_rng(seed)
    L = 60.0 + rng.normal(0, 0.7, (H, W))
    A = 12.0 + rng.normal(0, 0.7, (H, W))
    B = 18.0 + rng.normal(0, 0.7, (H, W))
    return _lab2rgb(L, A, B)


def _ridge_scene(corroborated):
    img = _uniform_scene()
    layers = _layers(img)
    seeds = seeds_from_points([(30.0, 48.0)], (H, W), radius=3)
    par = np.zeros((H, W))
    par[:, 79:82] = 0.9
    enc = np.full((H, W), 0.95, np.float32)  # leaking enclosure everywhere
    empty_eroded = np.zeros((H, W), bool)    # coldstart, as live
    corr_kw = {}
    if corroborated:
        corr = np.zeros((H, W), bool)
        corr[:, 79:82] = True
        corr_kw["parallax_corroborated"] = corr
    return build_figure(img, layers, seeds, parallax=par, cfg=_CFG,
                        enclosure=enc,
                        parallax_eroded_mask=empty_eroded, **corr_kw)


def test_strip_agrees_with_waiver_growth_no_strip_inside_enclosure():
    r = _ridge_scene(corroborated=False)
    assert r.abstain_reason is None
    # H3b waiver intact: growth crosses the uncorroborated ridge
    assert float(r.mask[:, 84:].mean()) > 0.85
    # I1b: strip uses the same inside-definition -> removes nothing
    assert r.seed_info["par_stripped_px"] == 0


def test_corroborated_ridge_blocks_growth_and_strip():
    r = _ridge_scene(corroborated=True)
    assert r.abstain_reason is None
    assert float(r.mask[:, :76].mean()) > 0.85
    # corroboration blocks growth across the ridge ...
    assert float(r.mask[:, 84:].mean()) < 0.02
    # filled never crosses either (closing rind is blocked at the
    # same ridge by the component rule), so the strip is a no-op
    # here -- the growth block above is the safety property.
    assert r.seed_info["par_stripped_px"] == 0


def test_hole_fill_par_px_inside_enclosure_retained():
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:H, 0:W]
    d2 = (xx - 64) ** 2 + (yy - 48) ** 2
    ring = (d2 > 20 ** 2) & (d2 <= 34 ** 2)
    hole = d2 <= 20 ** 2
    fur = gf(rng.normal(0, 1, (H, W)), 1.0)
    m1 = gf(fur, 5, mode="nearest")
    lstd = np.sqrt(np.maximum(gf(fur * fur, 5, mode="nearest") - m1 * m1, 0))
    fur *= 3.5 / max(lstd[ring].mean(), 1e-9)
    # ring: subject material w/ fur; hole: smooth far-colour patch
    # (both colour and texture claims fail -> growth rejects, so
    # hole px enter only as closing/hole-fill additions)
    L = np.where(ring, 60.0 + fur, np.where(hole, 150.0, 85.0))
    A = np.where(ring, 12.0, np.where(hole, -45.0, -4.0)) \
        + rng.normal(0, 0.7, (H, W))
    B = np.where(ring, 18.0, np.where(hole, -45.0, -6.0)) \
        + rng.normal(0, 0.7, (H, W))
    img = _lab2rgb(L, A, B)
    layers = _layers(img)
    seeds = seeds_from_points([(37.0, 48.0), (91.0, 48.0),
                               (64.0, 21.0), (64.0, 75.0)], (H, W), radius=3)
    par = np.zeros((H, W))
    par[:, 60:68] = 0.9          # par band crossing the hole
    enc = np.full((H, W), 0.95, np.float32)
    empty_eroded = np.zeros((H, W), bool)
    r = build_figure(img, layers, seeds, parallax=par, cfg=_CFG,
                     enclosure=enc, parallax_eroded_mask=empty_eroded)
    assert r.abstain_reason is None
    in_hole_band = hole & (xx >= 60) & (xx < 68)
    # hole-fill additions on par_hard px retained (strip agrees
    # with the enclosure-inside definition used by growth)
    assert float(r.mask[in_hole_band].mean()) > 0.85
    # [F3.4 refinement] enc>=0.85 exemption: ring coverage back
    # above the original 0.85 (literal strength-only gate: 0.835).
    assert float(r.mask[ring].mean()) > 0.85
