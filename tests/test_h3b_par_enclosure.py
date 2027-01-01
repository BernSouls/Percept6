"""[H3b] cat1 t15 stall fixture: parallax veto inside a closed enclosure.

Live mechanism (H3a/H3b replay A/B on recorded production inputs):
cat1 t15 enclosure>0.85 covers 9219px but the mask stalls at 0.0681
because par_hard (motion residual >= parallax_hard) fires INSIDE the
enclosure (11.7% of enc>0.85 vs 4.1% outside; 164/508 seed px are
par_hard) -- nonrigid subject motion, not a depth edge -- and the
eroded-belief mask passed by the runner is EMPTY on coldstart frames,
so the arbitration vetoes unconditionally.  Ablating parallax grows
the mask to 0.415; every colour/texture/depth gate variant stalls.

Fix under test: strong-enclosure interior (enc>0.85) counts as
"inside" for the parallax arbitration (veto there then requires the
corroboration map or a colour-step rejection, as inside the eroded
belief).  The exterior depth-edge seal must NOT weaken: a par ridge
outside the enclosure (or in enc<0.85) still vetoes unconditionally.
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


def _scene(seed=5):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    disk = (xx - 64) ** 2 + (yy - 48) ** 2 <= 32 ** 2
    fur = gf(rng.normal(0, 1, (H, W)), 1.0)
    m1 = gf(fur, 5, mode="nearest")
    lstd = np.sqrt(np.maximum(gf(fur * fur, 5, mode="nearest") - m1 * m1, 0))
    fur *= 3.5 / max(lstd[disk].mean(), 1e-9)
    L = np.where(disk, 60.0, 85.0) + np.where(disk, fur,
                                               rng.normal(0, 0.5, (H, W)))
    A = np.where(disk, 12.0, -4.0) + rng.normal(0, 0.7, (H, W))
    B = np.where(disk, 18.0, -6.0) + rng.normal(0, 0.7, (H, W))
    return _lab2rgb(L, A, B), disk, xx, yy


def _layers(img):
    return compute_boundary_layers(img, flow=np.zeros(img.shape[:2] + (2,)))


def test_interior_par_blob_no_longer_stalls_growth_inside_enclosure():
    img, disk, xx, yy = _scene()
    layers = _layers(img)
    seeds = seeds_from_points([(42.0, 48.0)], (H, W), radius=3)
    # interior nonrigid-motion blob straddling the growth path from
    # the left-side seeds to the right half of the torso
    par = np.zeros((H, W))
    par[14:82, 54:76] = 0.6  # full barrier band: no around-the-ends path
    # coldstart: runner passes an EMPTY eroded-belief mask (cat1 t15
    empty_eroded = np.zeros((H, W), bool)
    r = build_figure(img, layers, seeds, parallax=par, cfg=_CFG,
                     parallax_eroded_mask=empty_eroded)
    assert r.abstain_reason is None
    # right half of the enclosed torso is claimed despite the blob
    # [F3.4 refinement] the wall gate exempts deep-enclosure
    # (enc>=0.85) px; measured right 0.904 / disk 0.941 with the
    # refined gate (literal strength-only gate measured
    # 0.785/0.883 -- rejected, see figure.py F3.4 note).
    right = disk & (xx > 78)
    assert float(r.mask[right].mean()) > 0.85
    assert float(r.mask[disk].mean()) > 0.90


def test_exterior_par_ridge_still_seals_outside_enclosure():
    # uniform material everywhere: only the parallax ridge separates
    # the seeded region from the right-hand region; enclosure is
    # strong only on the seeded side.
    rng = np.random.default_rng(3)
    L = 60.0 + rng.normal(0, 0.7, (H, W))
    A = 12.0 + rng.normal(0, 0.7, (H, W))
    B = 18.0 + rng.normal(0, 0.7, (H, W))
    img = _lab2rgb(L, A, B)
    layers = _layers(img)
    seeds = seeds_from_points([(30.0, 48.0)], (H, W), radius=3)
    par = np.zeros((H, W))
    par[:, 79:82] = 0.9  # depth-edge ridge
    enc = np.full((H, W), 0.1, np.float32)
    enc[:, :76] = 0.95
    empty_eroded = np.zeros((H, W), bool)
    r = build_figure(img, layers, seeds, parallax=par, cfg=_CFG,
                     enclosure=enc, parallax_eroded_mask=empty_eroded)
    assert r.abstain_reason is None
    assert float(r.mask[:, :76].mean()) > 0.85
    # nothing crosses the ridge into the low-enclosure region
    assert float(r.mask[:, 84:].mean()) < 0.02
