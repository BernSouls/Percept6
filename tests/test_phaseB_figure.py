"""[Phase B/Addendum-4] figure growth: separate colour/texture
claims; disagreements arbitrated by the enclosure third witness.

Scene: torso + head share one fur texture field; the head's base
colour is shifted beyond the colour gates (colour claim NO,
texture claim YES -> disputed).  Without a wall between them the
enclosure witness (same enclosed side) admits the head; with a
dark seam wall the head is never reached / stays out.  The
existing z7b same-colour-different-texture separation test is the
mirror guardrail (texture NO / colour YES across a texture wall
must still separate).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter as gf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p6ext.consensus import compute_boundary_layers  # noqa: E402
from p6ext.figure import build_figure, seeds_from_points  # noqa: E402


def _scene(wall=False):
    h, w = 64, 96
    rng = np.random.default_rng(4)
    img = np.full((h, w, 3), (170, 170, 175.0))
    fur = gf(rng.normal(0, 1, (h, w)), 1.2)
    fur = (fur - fur.mean()) / fur.std() * 12
    img[20:50, 15:56] = np.array([150., 100, 60]) \
        + fur[20:50, 15:56][:, :, None]
    img[24:44, 56:82] = np.array([105., 70, 45]) \
        + fur[24:44, 56:82][:, :, None]
    if wall:
        img[24:44, 54:56] = (30, 30, 30)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_disputed_head_admitted_by_enclosure_witness():
    img = _scene(wall=False)
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers,
                     seeds_from_points([(35, 35)], img.shape[:2],
                                       radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[20:50, 15:56].mean()) > 0.9    # torso
    assert float(F.mask[24:44, 56:82].mean()) > 0.8    # disputed head in
    assert F.seed_info.get("dispute_admitted_px", 0) > 0


def test_wall_blocks_disputed_head():
    img = _scene(wall=True)
    layers = compute_boundary_layers(img)
    F = build_figure(img, layers,
                     seeds_from_points([(35, 35)], img.shape[:2],
                                       radius=3))
    assert F.abstain_reason is None
    assert float(F.mask[20:50, 15:56].mean()) > 0.8
    assert float(F.mask[24:44, 56:82].mean()) < 0.05   # head stays out
