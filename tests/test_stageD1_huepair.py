"""Stage D1: read-only hue_disagree / chroma_pair_strength export.

Export semantics (no gating change):
- cast-shadow step (F9 fixture family): |du| tiny (measured
  0.0056 at x2, 0.0250 at x1.78 gamma-ish) -- hue survives the
  gamma multiply on this fixture, well under figure's 0.12
  shadow-step allowance.  Measured, not assumed.
- material hue step: |du| large (1.84 brown->blue).
- achromatic step: both flanks C=0 < cmin -> abstain (0/0).
- greyscale input: fields None.
- raw maps (cause/strength) untouched by the export.
"""
import numpy as np

from consensus.consensus import compute_boundary_layers

H, W = 48, 64


def _vstep(left, right, h=H, w=W):
    img = np.empty((h, w, 3))
    img[:, :w // 2] = left
    img[:, w // 2:] = right
    return img


def _centre(bl, field):
    f = getattr(bl, field)
    assert f is not None
    return np.asarray(f, float)[:, W // 2 - 2:W // 2 + 2]


def test_d1_cast_shadow_hue_stable():
    bl = compute_boundary_layers(_vstep((90, 60, 40), (180, 120, 80)))
    hd = _centre(bl, "hue_disagree")
    assert float(np.median(hd)) < 0.12        # shadow-step allowance
    assert float(np.median(_centre(bl, "chroma_pair_strength"))) >= 5.0


def test_d1_gamma_cast_shadow_hue_stable():
    bl = compute_boundary_layers(_vstep((90, 60, 40), (160, 105, 70)))
    assert float(np.median(_centre(bl, "hue_disagree"))) < 0.12


def test_d1_material_hue_step_disagrees():
    bl = compute_boundary_layers(_vstep((150, 100, 60), (60, 90, 170)))
    assert float(np.median(_centre(bl, "hue_disagree"))) > 0.25


def test_d1_achromatic_step_abstains():
    bl = compute_boundary_layers(_vstep((60, 60, 60), (170, 170, 170)))
    assert float(np.abs(_centre(bl, "hue_disagree")).max()) == 0.0
    assert float(np.abs(_centre(bl, "chroma_pair_strength")).max()) == 0.0


def test_d1_greyscale_fields_none():
    img = np.empty((H, W))
    img[:, :W // 2] = 90.0
    img[:, W // 2:] = 180.0
    bl = compute_boundary_layers(img)
    assert bl.hue_disagree is None
    assert bl.chroma_pair_strength is None
    assert bl.available["hue_disagree"] is False


def test_d1_low_chroma_side_abstains():
    # one side chromatic, other near-grey: pair abstains (0)
    bl = compute_boundary_layers(_vstep((200, 60, 40), (150, 148, 150)))
    hd = _centre(bl, "hue_disagree")
    assert float(np.median(hd)) == 0.0


def test_d1_winning_axis_pair_consistency():
    # [Stage2 fix] du and strength must come from the SAME flank
    # pair.  Vivid red (high chroma) | muted opposite-hue grey:
    # across the vertical boundary the x-pair disagrees strongly
    # but its strength is capped by the muted side (~cmin scale),
    # while the y-pair (uniform red) has du~0 at full strength.
    # Independent maxima would fabricate (du~1.9, strength~40);
    # winning-axis selection must report the x-pair's own
    # strength (small).
    img = np.empty((48, 96, 3))
    img[:, :48] = (205, 60, 40)
    img[:, 48:] = (105, 110, 125)
    bl = compute_boundary_layers(img)
    hd = np.asarray(bl.hue_disagree, float)
    cps = np.asarray(bl.chroma_pair_strength, float)
    cen_hd = hd[16:32, 46:50]
    cen_cps = cps[16:32, 46:50]
    interior_cps = float(np.median(cps[16:32, 10:30]))
    assert float(np.median(cen_hd)) > 0.25          # x-pair disagrees
    assert float(np.median(cen_cps)) < 0.5 * interior_cps  # but weak pair
