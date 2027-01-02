"""Stage C targeted tests: DS percentile toggle physics.

NOTE: production default REVERTED to 75.0 by the Stage-1
bisect (DS50 caused the cat1 t40 flood; see
 docs/verification/stage1_bisect.md).  The 50-vs-75 mass
direction tests below remain valid ablation physics.

Synthetic fixture (192x256): cluttered-noise background flanking
a smooth low-contrast disc.  ds50 must cut far-clutter enclosure
mass materially vs ds75 (the Stage C ablation direction), the
production default must be the declared 50.0, and toggling the
parameter must not serve a stale cached field.
"""
import cv2
import numpy as np

import contracts._text as P
from consensus.consensus import compute_boundary_layers
from enclosure.enclosure import _enclosure_map


def _scene():
    H, W = 192, 256
    yy, xx = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(7)
    L = 70 + rng.normal(0, 10, (H, W))
    A = rng.normal(0, 8, (H, W)); B = rng.normal(0, 8, (H, W))
    disc = (xx - 128) ** 2 + (yy - 96) ** 2 <= 44 ** 2
    L[disc] = 62 + rng.normal(0, 1.5, int(disc.sum()))
    A[disc] = 5; B[disc] = 5
    lab8 = np.stack([np.clip(L * 2.55, 0, 255),
                     np.clip(A + 128, 0, 255),
                     np.clip(B + 128, 0, 255)], axis=2).astype(np.uint8)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB), disc


def _mass(pct):
    P.INTERIOR_DS_PCTILE = pct
    try:
        img, disc = _scene()
        layers = compute_boundary_layers(img)
        enc, _ = _enclosure_map(img, True, layers, texture_ridge=True)
        e = np.asarray(enc, float)
        dil = cv2.dilate(disc.astype(np.uint8),
                         np.ones((15, 15), np.uint8)) > 0
        far = (~disc) & (~dil)
        return float(e[far].sum()), float(e[disc].mean())
    finally:
        P.INTERIOR_DS_PCTILE = 75.0


def test_stageC_ds75_default_declared_after_revert():
    assert P.INTERIOR_DS_PCTILE == 75.0


def test_stageC_ds50_cuts_clutter_mass_vs_ds75():
    clutter75, _ = _mass(75.0)
    clutter50, _ = _mass(50.0)     # also proves no stale-cache serve
    assert clutter50 < 0.75 * clutter75


def test_stageC_ds_toggle_not_stale_cached():
    c75, _ = _mass(75.0)
    c50, _ = _mass(50.0)
    c75b, _ = _mass(75.0)
    assert c50 < c75
    assert abs(c75b - c75) < 1e-6
