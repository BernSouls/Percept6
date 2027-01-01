"""Stage D2: opt-in hue veto in the disputed wall gate.

- Fixture: chromatic seeds growing into a same-hue region A
  (admitted both-pass) vs an opposite-hue region B across a
  disputed boundary.  With hue_wall_override ON, B is vetoed;
  OFF (legacy) B may be entered.
- White-safe: low-chroma fields abstain (veto map all-False).
- A scene where the veto changes nothing when OFF (hue fields
  None -> toggle inert).
"""
import numpy as np
from dataclasses import replace

from consensus.consensus import compute_boundary_layers
from figure.figure import build_figure, FigureConfig


def _scene(hue_b):
    h, w = 48, 96
    img = np.empty((h, w, 3))
    img[:, :32] = (190, 60, 40)          # red seeds
    img[:, 32:64] = (180, 70, 50)        # region A: same hue
    img[:, 64:] = hue_b                  # region B
    seeds = np.zeros((h, w), bool)
    seeds[20:28, 6:14] = True
    return img, seeds


def test_d2_hue_veto_blocks_opposite_hue_region():
    img, seeds = _scene((40, 90, 200))   # blue B: opposite hue
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers, seeds,
                     cfg=replace(FigureConfig(), hue_wall_override=True))
    assert F.mask is not None
    b_coverage = float(F.mask[:, 72:].mean())
    # veto blocks disputed entry into B (some boundary bleed ok)
    assert b_coverage < 0.25


def test_d2_hue_agreement_never_vetoes():
    img, seeds = _scene((170, 75, 55))   # B same hue as A
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers, seeds,
                     cfg=replace(FigureConfig(), hue_wall_override=True))
    assert F.mask is not None
    assert float(F.mask[:, 72:].mean()) > 0.5  # entered A/B chain


def test_d2_low_chroma_abstains():
    # grey scene: hue fields are 0 -> veto map empty -> identical
    # growth regardless of the toggle.
    h, w = 48, 96
    img = np.empty((h, w, 3))
    img[:, :32] = (120, 120, 120)
    img[:, 32:64] = (150, 150, 150)
    img[:, 64:] = (200, 200, 200)
    seeds = np.zeros((h, w), bool)
    seeds[20:28, 6:14] = True
    layers = compute_boundary_layers(img)
    F_off = build_figure(img, layers, seeds,
                         cfg=replace(FigureConfig(),
                                     hue_wall_override=False))
    F_on = build_figure(img, layers, seeds,
                        cfg=replace(FigureConfig(),
                                    hue_wall_override=True))
    assert F_off.mask is not None and F_on.mask is not None
    assert np.array_equal(F_off.mask, F_on.mask)
