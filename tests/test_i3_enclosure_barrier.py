"""[I3] enclosure barrier characterization (report-only pin).

Live mechanism (I3 measured on production frames): the screened-
Poisson enclosure barrier is max(e_lum, e_chroma, ridge) with each
source globally normalised (median+2*1.4826*MAD floor).  Where the
subject outline is soft and the background carries strong texture
(cat3 rug/blinds, cat5 floor), the texture sets the normalisation
floor/scale, so the subject's own boundary px land near-zero in
EVERY source -- leak px exist where no rescale/weighting/completion
of the existing fields can separate them.  Ten offline variants
(no-ridge, global-p50, local-p90, typed cause weighting, oriented
closing 9/15, sqrt/pow0.35, bridge-only closing, strength-typed)
were replayed bit-identically against production captures in
/tmp/ab_i3.py (I3 report, DELTA postAudit2); all either inflated
the enclosure globally or fragmented cat3.  No variant adopted.

This fixture pins the leak CLASS on synthetic scenes through the
production `compute_boundary_layers` + `_enclosure_map` path:

A. clean control (flat bg, soft disk): enclosure forms
   (enc@center > 0.9, component ~= disk, not merged to border).
B. striped bg + textured annulus, closed: encloses despite stripes.
C. striped bg + smooth ramp gap arc in the annulus: enclosure
   degrades measurably (enc@center drops >= 0.05, component shrinks
   >= 15%) -- the documented weak-boundary leak class.
D. barrier anatomy: median barrier inside the gap sector annulus
   is >= 0.2 below the closed annulus (gap px weak in all sources).
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter as gf, label

from consensus.consensus import compute_boundary_layers
import enclosure.enclosure as ENC
from enclosure.interior_field import _normalise_magnitude
from contours_ownership.chain_flanks import planes_from_rgb

H = W = 160
CY = CX = 80


def _scene(stripes=True, annulus=True, gap_arc=False, clean=False):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    d = np.hypot(xx - CX, yy - CY)
    ang = np.arctan2(yy - CY, xx - CX)
    if clean:
        soft = 1.0 / (1.0 + np.exp(-(34.0 - d) / 2.2))
        L = soft * 16.0 + (1.0 - soft) * 68.0
        A = soft * 26.0 + (1.0 - soft) * (-10.0)
        B = soft * (-18.0) + (1.0 - soft) * 8.0
        disk = d <= 34
    else:
        Lbg = 68.0 + (20.0 * np.sin(yy * 2 * np.pi / 11.0) if stripes
                      else np.zeros_like(yy))
        tex = gf(rng.normal(0, 1, (H, W)), 0.7, mode="nearest")
        tex = tex / max(np.abs(tex).max(), 1e-9) * 30.0
        hann = (d > 34) & (d < 46)
        L = Lbg.copy()
        if annulus:
            L = np.where(hann, 42.0 + tex, L)
        disk = d <= 34
        L = np.where(disk, 16.0, L)
        A = np.where(disk, 26.0, -10.0) + rng.normal(0, 0.6, (H, W))
        B = np.where(disk, -18.0, 8.0) + rng.normal(0, 0.6, (H, W))
        if annulus:
            A = np.where(hann & ~disk, 5.0, A)
            B = np.where(hann & ~disk, -2.0, B)
        if gap_arc:
            t = np.clip((d - 30.0) / 16.0, 0.0, 1.0)
            gm_ = (np.abs(ang) < 0.7) & (d < 48.0)
            L = np.where(gm_, (1 - t) * 16.0 + t * Lbg, L)
            A = np.where(gm_, (1 - t) * 26.0 + t * (-10.0), A)
            B = np.where(gm_, (1 - t) * (-18.0) + t * 8.0, B)
    lab8 = np.stack([np.clip(L * 2.55, 0, 255),
                     np.clip(A + 128, 0, 255),
                     np.clip(B + 128, 0, 255)], axis=2).astype(np.uint8)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB), disk


def _enclosure(img):
    layers = compute_boundary_layers(
        img, flow=np.zeros(img.shape[:2] + (2,)))
    enc, _ = ENC._enclosure_map(img, True, layers, texture_ridge=True)
    return enc, layers


def _center_comp(enc):
    lab, _ = label(enc > 0.85)
    cid = lab[CY, CX]
    area = int((lab == cid).sum()) if cid > 0 else 0
    merged_top = bool(cid > 0 and lab[6, CX] == cid)
    return area, merged_top


def _barrier(img, layers):
    pl = planes_from_rgb(img, linear_chroma=True)
    lum = np.asarray(pl["lum"], float)
    sm = gf(lum, 1.0, mode="nearest")
    gy, gx = np.gradient(sm)
    gm = np.hypot(gx, gy)
    act = (layers.colour_pre if getattr(layers, "colour_pre", None)
           is not None else layers.colour)
    ridge = ENC._texture_ridge(img, layers)
    e_lum = _normalise_magnitude(gm)
    e_col = _normalise_magnitude(np.asarray(act, float))
    return np.maximum(np.maximum(e_lum, e_col), ridge)


def test_clean_control_encloses():
    img, disk = _scene(clean=True)
    enc, _ = _enclosure(img)
    area, merged_top = _center_comp(enc)
    assert enc[CY, CX] > 0.9
    assert 0.8 * int(disk.sum()) <= area <= 1.3 * int(disk.sum())
    assert not merged_top


def test_striped_closed_annulus_encloses():
    img, disk = _scene(stripes=True, annulus=True, gap_arc=False)
    enc, _ = _enclosure(img)
    area, merged_top = _center_comp(enc)
    assert enc[CY, CX] > 0.9
    assert area >= int(disk.sum())
    assert not merged_top


def test_gap_arc_degrades_enclosure():
    img_c, _ = _scene(stripes=True, annulus=True, gap_arc=False)
    img_g, _ = _scene(stripes=True, annulus=True, gap_arc=True)
    enc_c, _ = _enclosure(img_c)
    enc_g, _ = _enclosure(img_g)
    area_c, _ = _center_comp(enc_c)
    area_g, _ = _center_comp(enc_g)
    assert float(enc_c[CY, CX]) - float(enc_g[CY, CX]) >= 0.05
    assert area_g <= 0.85 * area_c


def test_gap_sector_barrier_is_weak():
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    d = np.hypot(xx - CX, yy - CY)
    ang = np.arctan2(yy - CY, xx - CX)
    annulus = (d > 34) & (d < 46)
    gap_sector = annulus & (np.abs(ang) < 0.4)
    closed_sector = annulus & (np.abs(ang - np.pi) < 0.4)
    img_c, _ = _scene(stripes=True, annulus=True, gap_arc=False)
    _, layers_c = _enclosure(img_c)
    b_c = _barrier(img_c, layers_c)
    img_g, _ = _scene(stripes=True, annulus=True, gap_arc=True)
    _, layers_g = _enclosure(img_g)
    b_g = _barrier(img_g, layers_g)
    assert float(np.median(b_g[gap_sector])) <= \
        float(np.median(b_c[closed_sector])) - 0.2
