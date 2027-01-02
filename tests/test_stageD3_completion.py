"""Stage D3: hue veto in the completion wall cap (same toggle).

- F9 guardrail: textured cast-shadow growth still crosses with
  hue_wall_override ON (shadow px exempt; measured baseline
  coverage 0.555 at the strongest shadow, threshold 0.50).
- Enclosed opposite-hue island inside the grown figure still
  survives hole-fill with the toggle ON (near-exterior geometry
  protection, same as typed walls; interior hue texture is
  never carved by completion).
- D2 growth fixtures unchanged (suite re-run separately).
"""
import numpy as np
import pytest
from dataclasses import replace
from scipy.ndimage import gaussian_filter

from consensus.consensus import compute_boundary_layers
from figure.figure import FigureConfig, build_figure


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


def _disc(cx, cy, r=4, shape=(96, 96)):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.hypot(xx - cx, yy - cy) <= r


_RIGHT = np.zeros((96, 96), bool)
_RIGHT[:, 60:90] = True


@pytest.mark.parametrize("amp,scale", [(0.35, 0.30), (0.35, 0.15),
                                       (0.50, 0.30)])
def test_d3_f9_textured_shadow_crosses_with_hue_on(amp, scale):
    img = _textured_shadow_img(amp, scale)
    lay = compute_boundary_layers(img)
    reg = build_figure(img, lay, _disc(24, 48),
                       cfg=replace(FigureConfig(),
                                   hue_wall_override=True))
    assert reg.abstain_reason is None
    _thr = 0.50 if scale <= 0.15 else 0.65
    assert float(np.asarray(reg.mask, bool)[_RIGHT].mean()) > _thr


def test_d3_enclosed_island_survives_fill_with_hue_on():
    h, w = 64, 96
    img = np.empty((h, w, 3))
    img[:, :] = (40, 90, 200)            # blue exterior
    img[12:52, 12:60] = (190, 60, 40)    # red subject block
    img[24:40, 24:44] = (60, 100, 190)   # enclosed blue island
    seeds = np.zeros((h, w), bool)
    seeds[16:22, 16:22] = True
    lay = compute_boundary_layers(img)
    reg = build_figure(img, lay, seeds,
                       cfg=replace(FigureConfig(),
                                   hue_wall_override=True))
    assert reg.mask is not None
    m = np.asarray(reg.mask, bool)
    # hole-fill keeps the enclosed island (near-exterior cap does
    # not reach it) -- completion never carves interior hue texture
    assert float(m[24:40, 24:44].mean()) > 0.9
