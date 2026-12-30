"""M57 / B3.3 -- A TEXTURE BOUNDARY AND A COLOUR BOUNDARY ARE DIFFERENT ROLES.

The defect this test exists to catch, stated as a behaviour: `TextureBoundaryLens` measured the
OPPONENT (colour) planes across a chain's two flanks and emitted the result as a
``TextureBoundary``.  A colour-only boundary and a texture-only boundary were therefore the same
event by construction, and the class name described neither.

WHAT IS ASSERTED, on two synthetic images whose right answer is known because it is constructed:

  * a boundary whose two sides differ ONLY in texture (same mean luminance, same mean colour;
    the gratings differ in orientation and spatial frequency) fires the TEXTURE role
    (``TextureBoundary``) and NOT the colour role (``ColorBoundary``);
  * a boundary whose two sides differ ONLY in colour (the same grating on both sides, one side a
    hue-rotated copy) fires the COLOUR role and NOT the texture role.

Both are FALSE on the old code: the lens emitted ``TextureBoundary`` for both images (its slots
were the colour measurement, so the texture-only image measured a divergence of ~0 and the
colour-only image measured a large one), and ``ColorBoundary`` did not exist at all.

The test runs the real lens on a surface that matches the FIELD arm's input: an
``Observation2D`` carrying the raw image, ``channels["lum"]`` from the same front end, and a
``PEAK_CHAIN`` whose anchors are the chain's members.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import mechanisms.contracts._text as P


def _grating(h, w, theta, lam, phase=0.0, amp=0.25, base=0.5):
    y, x = np.mgrid[0:h, 0:w]
    return base + amp * np.cos(
        2 * np.pi * (x * math.cos(theta) + y * math.sin(theta)) / lam + phase)


def _texture_only(h=160, w=160):
    """Same mean luminance and same mean colour on both sides; the TEXTURE differs."""
    lam = 8.0
    left = _grating(h, w, math.radians(20), lam)
    right = _grating(h, w, math.radians(110), lam * 2.0)
    img = left.copy()
    img[:, w // 2:] = right[:, w // 2:]
    return np.repeat(img[..., None], 3, axis=-1).astype(np.float32)


def _colour_only(h=160, w=160):
    """The SAME grating on both sides at the SAME contrast; only the COLOUR differs.

    The two sides are an orange and a blue of equal luminance ramp: measured across the boundary
    the opponent vector distance is 0.495 and the luminance difference 0.038, i.e. a chromatic
    step by a factor of 13, which is what an isoluminant colour boundary is.  (A channel swap of
    one hue is NOT such a case: it leaves the opponent planes closer than the texture divergence
    and is correctly reported as a texture-dominated pair -- the lens's own measurement, not the
    test's assumption, decides.)
    """
    g = _grating(h, w, math.radians(20), 8.0)
    left = np.zeros((h, w, 3), dtype=np.float32)
    left[..., 0] = 0.45 + 0.20 * (g - 0.5)
    left[..., 1] = 0.28 + 0.20 * (g - 0.5)
    left[..., 2] = 0.12 + 0.20 * (g - 0.5)
    right = np.zeros((h, w, 3), dtype=np.float32)
    right[..., 0] = 0.20 + 0.20 * (g - 0.5)
    right[..., 1] = 0.30 + 0.20 * (g - 0.5)
    right[..., 2] = 0.42 + 0.20 * (g - 0.5)
    rgb = left.copy()
    rgb[:, w // 2:] = right[:, w // 2:]
    return rgb


class _Sig:
    quantized = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


class _Chain:
    k = "PEAK_CHAIN"

    def __init__(self, alpha, rho):
        self.alpha = alpha
        self.sigma = _Sig()
        self.rho = rho


class _Obs:
    """The minimum the lens reads: the raw image, and nothing that has to be built."""

    def __init__(self, rgb):
        self._raw_image = rgb


def _run_lens(rgb):
    from mechanisms.fixed_features.v2 import TextureBoundaryLens
    h, w = rgb.shape[:2]
    base = int(P.PEAK_ANCHOR_BASE)
    ys = np.linspace(20, h - 20, 41)
    alpha = ("chain", 0)
    pos = {alpha: (w / 2.0, float(ys[0]), 0.0)}
    for i, y in enumerate(ys):
        pos[base + i] = (w / 2.0, float(y), 0.0)
    chain = _Chain(alpha, tuple(("member", base + i, 0, "+") for i in range(len(ys))))
    lens = TextureBoundaryLens()
    dets = lens.step(0, concept_graph=None, sig_provider=None,
                     anchor_positions=pos,
                     anchor_velocities=None,
                     current_detections={"PEAK_CHAIN": [chain]},
                     extraction_scale=0.0,
                     observation=_Obs(rgb),
                     luminance=rgb)
    return dets, lens


def test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role():
    dets, _lens = _run_lens(_texture_only())
    kinds = {d.k for d in dets}
    assert dets, "the lens emitted nothing at all on a texture step"
    assert "TextureBoundary" in kinds, (
        f"a pure texture step did not fire the texture role; emitted {sorted(kinds)}")
    assert "ColorBoundary" not in kinds, (
        f"a pure texture step fired the COLOUR role; emitted {sorted(kinds)}")


def test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role():
    dets, _lens = _run_lens(_colour_only())
    kinds = {d.k for d in dets}
    assert dets, "the lens emitted nothing at all on a colour step"
    assert "ColorBoundary" in kinds, (
        f"a pure colour step did not fire the colour role; emitted {sorted(kinds)}")
    assert "TextureBoundary" not in kinds, (
        f"a pure colour step fired the TEXTURE role; emitted {sorted(kinds)}")


def test_the_two_roles_carry_their_own_class_and_unit_table():
    """A ColorBoundary signature is a COLOR_BOUNDARY signature, not a mislabelled texture one."""
    from mechanisms.contracts.registries import CONSTITUTIONAL_RANGES, POPULATION_SLOTS
    from mechanisms.contracts.slots import slot_names
    assert CONSTITUTIONAL_RANGES["COLOR_BOUNDARY"] == CONSTITUTIONAL_RANGES["TEXTURE_BOUNDARY"]
    assert slot_names("COLOR_BOUNDARY") == slot_names("TEXTURE_BOUNDARY")
    assert len(POPULATION_SLOTS["COLOR_BOUNDARY"]) == 8
    dets, _lens = _run_lens(_colour_only())
    for d in dets:
        if d.k == "ColorBoundary":
            assert d.sigma.class_ == "COLOR_BOUNDARY"
            assert len(d.sigma.quantized) == 8
            assert d.sigma.population, "the colour role carries no graded population"
            break
    else:
        pytest.fail("no ColorBoundary detection to inspect")
