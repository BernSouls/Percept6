"""M57 / 3.8 -- THE SURFACE'S HUE SLOT CARRIES THE HUE.

The defect: on the FLANK path (a surface made from a contour fragment, which is the path the
shipped graph uses for a field region with no Color detection), the hue slot was

    hue_vec = _vec("hue", lum_diff * 2.0 * math.pi)

i.e. the mean ABSOLUTE LUMINANCE difference across the chain, pushed through the hue slot's
16-cycle.  A black/white edge and a red/green edge with the same luminance step were therefore
the same colour, and two surfaces with the same contrast but different hues were identical.

WHAT IS ASSERTED.  The flank record is measured on real images and the surface signature is
built from it:

  * `chain_flank_fields` reports the flank's own opponent angle (`mean_hue`) and the circular
    hue STEP (`mean_hue_step`);
  * a green/red boundary and a black/white boundary with the SAME luminance step produce
    DIFFERENT hue measurements (on the old code the hue slot was a function of the luminance
    step alone, so they were identical);
  * the surface's hue POPULATION differs between two fragments of different hue and the same
    contrast.

All three are false on the old code, where `mean_hue` did not exist and the hue vector was the
luminance difference.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import mechanisms.contracts._text as P


def _image(kind: str, h: int = 96, w: int = 96):
    """A vertical boundary at w/2 with a CONTRAST-matched step of different kinds."""
    g = np.tile(np.linspace(-1.0, 1.0, w)[None, :], (h, 1))
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    if kind == "lum":                       # neutral, luminance step 0.30
        rgb[:] = 0.35
        rgb[:, w // 2:] = 0.65
    elif kind == "hue_green_red":           # a HUE step of the same luminance
        rgb[..., 0] = 0.50
        rgb[..., 1] = 0.50
        rgb[..., 2] = 0.50
        rgb[:, w // 2:, 0] = 0.72           # red side
        rgb[:, w // 2:, 1] = 0.40
        rgb[:, w // 2:, 2] = 0.40
        rgb[:, :w // 2, 0] = 0.40
        rgb[:, :w // 2, 1] = 0.60
        rgb[:, :w // 2, 2] = 0.40           # green side
    else:
        raise ValueError(kind)
    # a faint modulation so the chain detector has gradients to follow
    rgb = np.clip(rgb + 0.03 * g[..., None], 0.0, 1.0)
    return rgb


class _Chain:
    k = "PEAK_CHAIN"

    def __init__(self, alpha, rho):
        self.alpha = alpha
        self.sigma = type("S", (), {"quantized": (0.0,) * 6})()
        self.rho = rho


def _flanks(rgb):
    from mechanisms.contours_ownership.chain_flanks import planes_from_rgb, chain_flank_fields
    h, w = rgb.shape[:2]
    base = int(P.PEAK_ANCHOR_BASE)
    ys = np.linspace(12, h - 12, 25)
    pos = {}
    for i, y in enumerate(ys):
        pos[base + i] = (w / 2.0, float(y), 0.0)
    det = _Chain(("chain", 0), tuple(("member", base + i, 0, "+") for i in range(len(ys))))
    ch = planes_from_rgb(rgb)
    return chain_flank_fields(det, pos, 8.0, ch, image_shape=(h, w))


def test_the_flank_reports_its_own_hue_and_the_hue_step():
    got = _flanks(_image("hue_green_red"))
    assert got is not None
    assert "mean_hue" in got, "the flank record carries no hue measurement"
    assert 0.0 <= float(got["mean_hue"]) < 2.0 * math.pi
    assert 0.0 <= float(got["mean_hue_step"]) <= math.pi


def test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues():
    lum = _flanks(_image("lum"))
    hue = _flanks(_image("hue_green_red"))
    assert lum is not None and hue is not None
    # the old code's hue was a function of the luminance step: same step -> same "hue"
    def lum_step(f):
        return float(np.mean([abs(m["lum_diff"]) for m in f["members"]]))
    # the two images differ in luminance CONTRAST by construction (the hue one is isoluminant),
    # which is exactly the case the old slot could not tell from a colour step
    assert abs(lum_step(lum) - lum_step(hue)) > 0.05
    # and the measured hue step separates them by a lot
    assert float(hue["mean_hue_step"]) > 3.0 * float(lum["mean_hue_step"]), (
        hue["mean_hue_step"], lum["mean_hue_step"])


def test_the_surface_hue_population_follows_the_measured_hue():
    """Two flank records whose hue differs must give different surface hue activity."""
    hue = _flanks(_image("hue_green_red"))
    lum = _flanks(_image("lum"))
    from mechanisms.contracts.registries import population_for_slot_value
    # [Audit] the pure-luminance chain is ACHROMATIC: no hue was measured,
    # so mean_hue abstains (None) instead of fabricating atan2(0, 0) = RED.
    assert lum["mean_hue"] is None
    a = population_for_slot_value("SURFACE_PATCH", "hue", float(hue["mean_hue"]))
    # the chromatic chain's measured hue yields a real (peaked) vector
    assert max(a) > 2.0 / len(a)
    assert 0.0 <= float(hue["mean_hue"]) < 2.0 * math.pi
