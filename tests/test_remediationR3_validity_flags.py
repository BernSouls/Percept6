"""Remediation R3 pins: F6 validity masking, F20 masked coarse/shade
fields, F10 edge_flags consumers migrated to readout slots.

Every pin here passes post-fix and FAILED pre-fix (verified by
stashing the touched production files)."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------- F6 unit
def test_f6_border_inlier_abstains_without_valid_pixels():
    """_border_inlier_frac(..., valid=): <50% valid border pixels ->
    inlier 0.0 (cluttered verdict), matching _uniform_border_stats.
    valid=None must stay bit-identical to the legacy call."""
    from channels_placemap.placemap_v2_precompute import (
        _border_inlier_frac, _border_mask)
    rng = np.random.default_rng(0)
    L = rng.normal(50, 5, (40, 40)); A = rng.normal(0, 3, (40, 40))
    B = rng.normal(0, 3, (40, 40)); m = _border_mask(40, 40)
    legacy = _border_inlier_frac(L, A, B, m)
    all_valid = _border_inlier_frac(L, A, B, m,
                                    valid=np.ones((40, 40), bool))
    assert all_valid == legacy  # bit-identical legacy path
    none_valid = _border_inlier_frac(L, A, B, m,
                                     valid=np.zeros((40, 40), bool))
    assert none_valid == (0.0, 0.0, 0.0, 0.0)
    # 40% valid also abstains (< 50% of border pixels measurable)
    v40 = np.zeros((40, 40), bool); v40[:, :16] = True
    assert _border_inlier_frac(L, A, B, m, valid=v40)[0] == 0.0


def test_f6_figure_weight_map_valid_only_border():
    """A border that is 60% valid backdrop + 40% clipped white must
    read as UNIFORM post-fix (valid-only inliers); pre-fix the clipped
    pixels diluted the inlier fraction below 0.90 -> cluttered ones."""
    from channels_placemap.placemap_frame import figure_weight_map
    img = np.full((40, 40, 3), (150, 160, 170), dtype=np.uint8)
    bd = np.zeros((40, 40), bool)
    bd[0, :] = bd[-1, :] = True; bd[:, 0] = bd[:, -1] = True
    idx = np.argwhere(bd)
    clip = idx[:int(0.4 * len(idx))]
    img[clip[:, 0], clip[:, 1]] = (255, 255, 255)  # clipped -> invalid
    img[16:24, 16:24] = (200, 90, 60)              # figure block
    w, uni = figure_weight_map(img)
    assert uni is True
    assert w[2, 2] == 0.0      # backdrop pixel
    assert w[20, 20] == 1.0    # figure pixel


# ---------------------------------------------------------------- F20 e2e
def _half_valid_pm(kind):
    import cv2
    import channels_placemap.placemap as PM
    img = np.zeros((96, 128, 3), dtype=np.uint8)
    if kind == "tint":
        img[:, 52:] = (200, 90, 60)
        img[:, 52:] = img[:, 52:] + np.random.default_rng(0).integers(
            0, 3, (96, 76, 3), dtype=np.uint8)
    else:  # ramp
        ramp = np.clip(110 + np.arange(76), 0, 210).astype(np.uint8)
        img[:, 52:] = ramp[None, :, None]
    tmp = Path(tempfile.mkdtemp(prefix="r3pin_"))
    p = str(tmp / "h.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return PM.build_place_map(p, view_id="half:r3pin", object_id="half")


def test_f20_coarse_chroma_masked():
    """COLOUR[56] (coarse chroma) inside the invalid half must read
    the neighbouring VALID tint (masked Gaussian), not the diluted
    zero-filled value: pre-fix invalid-side rows sat at ~0.11 vs a
    ~1.06 valid reference; post-fix they match it."""
    pm = _half_valid_pm("tint")
    rods = {r.place_id: r for r in pm.readouts}
    sup = pm.support_radius
    # invalid-side rows whose kernel reaches the valid tint; rows
    # deeper than ~1 support have no valid pixels in-kernel and
    # legitimately abstain toward 0 in both versions.
    inv = [rods[p.place_id].colour[56] for p in pm.places
           if 52 - sup < p.anchor[0] < 52]
    ref = [rods[p.place_id].colour[56] for p in pm.places
           if p.anchor[0] > 52 + sup]
    assert inv and ref
    assert float(np.mean(inv)) >= 0.75 * float(np.median(ref))


def test_f20_shade_gradient_abstains_deep_invalid():
    """SURFACE[30] (shade-gradient magnitude) must abstain (== 0)
    for places whose support pool lies entirely inside the invalid
    region: the gradient field is zeroed on the eroded-valid mask.
    Pre-fix the boundary step leaked in (max ~247 vs 0.0 post)."""
    pm = _half_valid_pm("ramp")
    rods = {r.place_id: r for r in pm.readouts}
    sup = pm.support_radius
    inv = [rods[p.place_id].surface[30] for p in pm.places
           if p.anchor[0] < 52 - sup - 6]
    assert inv
    assert max(abs(v) for v in inv) == 0.0


# ------------------------------------------------------------------ F10
def _synthetic_pm():
    from contracts.contracts import Place, PlaceReadouts, readout_dims_for
    dims = readout_dims_for()

    def place(pid, x):
        return Place(place_id=pid, view_id="v:0", object_id="v",
                     landmark="sample", anchor=(float(x), 10.0),
                     centroid=(0.0, 0.0), extent=50.0, frame_angle=0.0,
                     r_norm=0.2, theta=0.0, curvature_norm=0.0,
                     n_rings=3, n_sectors=8)

    def rod(pid, bo):
        b = np.zeros(dims["BOUNDARY"])
        b[24] = 0.7; b[26] = bo; b[28] = 0.5; b[30] = 0.3
        return PlaceReadouts(place_id=pid, boundary=tuple(b),
                             colour=tuple(np.zeros(dims["COLOUR"])),
                             surface=tuple(np.zeros(dims["SURFACE"])),
                             structure=tuple(np.zeros(dims["STRUCTURE"])))

    return NS(places=[place("a", 10), place("b", 30)],
              readouts=[rod("a", 0.9), rod("b", -0.9)],
              centroid=(0.0, 0.0), extent=50.0, support_radius=12.0,
              view_id="v:0")


def test_f10_dorsal_occlusion_reads_readout_slots():
    """With edge_flags empty (as the builder leaves them), the dorsal
    occlusion cue must still fire from BOUNDARY[26] (+0.9 owner vs
    -0.9 other); pre-fix it abstained on every real map."""
    from motion_ego_rigidity.dorsal import occlusion_order_cue
    pm = _synthetic_pm()
    bg = NS(edges=[NS(a="a", b="b", kind="border_ownership", weight=1.0)])
    r = occlusion_order_cue(pm, bg, bo_sign=1.0)
    assert r.observable is True
    assert r.confidence == pytest.approx(0.9)
    assert [(e.near_id, e.far_id) for e in r.ordinal_edges] == [("a", "b")]


def test_f10_inspect_flags_from_readout_slots():
    """readout_matrices flag panels derive from BOUNDARY slots
    corner24/junction25/border_own26/t_junction28/vertex29/
    termination30; pre-fix flags came only from edge_flags (empty)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "inspect_channels",
        str(Path(__file__).resolve().parent.parent
            / "scripts" / "inspect_channels.py"))
    insp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(insp)
    out = insp.readout_matrices(_synthetic_pm())
    assert list(out["flags"]["corner"]) == pytest.approx([0.7, 0.7])
    assert list(out["flags"]["border_own"]) == pytest.approx([0.9, -0.9])
    assert list(out["flags"]["t_junction"]) == pytest.approx([0.5, 0.5])
    assert list(out["flags"]["termination"]) == pytest.approx([0.3, 0.3])
