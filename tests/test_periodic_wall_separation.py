"""[Phase 3 Item 2] periodic suppression separated from wall
evidence between ``mechanisms.consensus.consensus`` and
``mechanisms.figure.figure`` (incl. the runner's parallax
corroboration consumer).

Background: Cleanup-4's periodic-field suppression scales the
luminance response where >= ``periodic_min_groups`` ridge groups
line the signal gradient.  Measured hazard: enabling it at 0.85
flooded figure growth (cat1 mean IoU 0.542 -> 0.340) because the
suppressed fur responses are load-bearing MULTI wall pixels in
figure's exterior wall cap.  The fix exports the UNSUPPRESSED
typing (``BoundaryLayers.cause_raw`` / ``strength_raw`` plus the
``periodic_mask`` discriminator) so evidence consumers (wall cap,
parallax corroboration) read raw while display typing stays
suppressed.  Default ``periodic_strength=0.0`` exports nothing
and is bit-identical to the legacy path.

Pins:
* default-off: raw exports are None; cause/strength identical to
  an explicit strength=0 run (and to a negative-strength run).
* suppression-on (stripes): periodic_mask marks the field, typed
  cause differs from raw somewhere, and cause_raw/strength_raw
  are bit-identical to the default-off typing.
* isolated step: suppression does not fire; typing untouched.
* wall evidence: the figure wall set computed from raw typing
  equals the default-off wall set exactly, while the typed
  (suppressed) wall set is demoted.
* figure integration: build_figure mask with suppression enabled
  and separation active is identical to the default-off mask.
* legacy layers (no raw exports): figure falls back to the typed
  maps without crashing.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechanisms.consensus.consensus import (  # noqa: E402
    CAUSE_COLOUR_ONLY,
    CAUSE_MULTI,
    ConsensusConfig,
    compute_boundary_layers,
)
from mechanisms.figure.figure import FigureConfig, build_figure  # noqa: E402

OFF = ConsensusConfig(periodic_strength=0.0)
ON = ConsensusConfig(periodic_strength=0.85)
FIG = FigureConfig(step_l_gate=15.0, shade_l_gate=35.0,
                   texture_coh_hi=0.75, texture_coh_min=0.35,
                   parallax_hard=0.25)


def _grey_stripes(p=12):
    x = np.arange(128)
    col = ((x // p) % 2) * 180 + 30
    return np.repeat(
        np.repeat(col[None, :], 128, axis=0)[:, :, None], 3,
        axis=2).astype(np.uint8)


def _step():
    im = np.full((128, 128), 60.0)
    im[:, 64:] = 210.0
    return np.repeat(im[:, :, None], 3, axis=2).astype(np.uint8)


def _colour_disk_scene():
    """Coloured stripe field (MULTI walls) + uniform grey disk."""
    x = np.arange(128)
    col = (x // 12) % 2
    img = np.zeros((128, 128, 3), np.uint8)
    img[:, col == 0] = (205, 60, 60)
    img[:, col == 1] = (60, 165, 65)
    yy, xx = np.mgrid[0:128, 0:128]
    disk = (yy - 64) ** 2 + (xx - 64) ** 2 <= 26 ** 2
    img[disk] = (150, 150, 150)
    seeds = binary_erosion(disk, iterations=3)
    return img, disk, seeds


def _walls(layers):
    """Figure exterior wall-cap evidence set (figure.py): MULTI /
    COLOUR_ONLY typing at/above strength_norm, not shadow."""
    cause = layers.cause_raw if layers.cause_raw is not None \
        else layers.cause
    strength = layers.strength_raw if layers.strength_raw is not None \
        else layers.strength
    shadow = np.zeros(layers.cause.shape, float) \
        if layers.shadow is None else np.asarray(layers.shadow, float)
    return (np.isin(cause, (CAUSE_MULTI, CAUSE_COLOUR_ONLY))
            & (np.asarray(strength, float) >= 2.0)
            & (shadow < 0.5))


def test_default_off_exports_none_and_bitidentical():
    for img in (_grey_stripes(), _step()):
        L_def = compute_boundary_layers(img)
        L_off = compute_boundary_layers(img, cfg=OFF)
        assert L_def.cause_raw is None
        assert L_def.strength_raw is None
        assert L_def.periodic_mask is None
        assert np.array_equal(L_def.cause, L_off.cause)
        assert np.array_equal(np.asarray(L_def.strength),
                              np.asarray(L_off.strength))
        # negative strength behaves as off (no export)
        L_neg = compute_boundary_layers(
            img, cfg=ConsensusConfig(periodic_strength=-0.5))
        assert L_neg.cause_raw is None
        assert L_neg.periodic_mask is None
        assert np.array_equal(L_neg.cause, L_off.cause)


def test_suppressed_exports_raw_bitidentical_to_off():
    img = _grey_stripes()
    L_off = compute_boundary_layers(img, cfg=OFF)
    L_on = compute_boundary_layers(img, cfg=ON)
    assert L_on.periodic_mask is not None
    assert float(L_on.periodic_mask.mean()) > 0.3
    assert L_on.cause_raw is not None
    assert L_on.strength_raw is not None
    # raw typing is exactly the default-off typing
    assert np.array_equal(L_on.cause_raw, L_off.cause)
    assert np.array_equal(np.asarray(L_on.strength_raw),
                          np.asarray(L_off.strength, np.float32))
    # suppression actually scaled the typed luminance response
    # (grey-stripes typing itself is texture-held, so cause alone
    # cannot show it -- see the colour-scene pin below)
    assert not np.array_equal(np.asarray(L_on.luminance),
                              np.asarray(L_off.luminance))
    f_off = float((L_off.luminance >= 0.25).mean())
    f_on = float((L_on.luminance >= 0.25).mean())
    assert f_on < 0.4 * f_off


def test_isolated_step_untouched():
    img = _step()
    L_off = compute_boundary_layers(img, cfg=OFF)
    L_on = compute_boundary_layers(img, cfg=ON)
    assert float(L_on.periodic_mask.mean()) < 0.02
    assert np.array_equal(L_on.cause, L_off.cause)
    assert np.array_equal(L_on.cause, L_on.cause_raw)


def test_wall_evidence_raw_equals_off_typed_demoted():
    img, _, _ = _colour_disk_scene()
    L_off = compute_boundary_layers(img, cfg=OFF)
    L_on = compute_boundary_layers(img, cfg=ON)
    w_off = _walls(L_off)
    w_raw = _walls(L_on)
    assert np.array_equal(w_raw, w_off)
    # on the colour scene suppression really does demote typing
    assert (L_on.cause != L_on.cause_raw).any()
    # typed (suppressed) typing alone would demote wall evidence
    w_typed = (np.isin(L_on.cause, (CAUSE_MULTI, CAUSE_COLOUR_ONLY))
               & (np.asarray(L_on.strength, float) >= 2.0)
               & (np.asarray(L_on.shadow, float) < 0.5
                  if L_on.shadow is not None
                  else np.ones(L_on.cause.shape, bool)))
    assert int(w_typed.sum()) < int(w_off.sum())


def test_figure_mask_identical_with_suppression_separated():
    img, disk, seeds = _colour_disk_scene()
    L_off = compute_boundary_layers(img, cfg=OFF)
    L_on = compute_boundary_layers(img, cfg=ON)
    # separation is actually active (exports present) -- otherwise
    # this pin would pass vacuously on the typed-walls path
    assert L_on.cause_raw is not None
    assert L_on.periodic_mask is not None
    r_off = build_figure(img, L_off, seeds, cfg=FIG)
    r_on = build_figure(img, L_on, seeds, cfg=FIG)
    assert r_off is not None and r_on is not None
    assert r_off.abstain_reason is None
    assert r_on.abstain_reason is None
    assert np.array_equal(np.asarray(r_on.mask), np.asarray(r_off.mask))
    # sanity: the grown region is the disk, contained by the walls
    assert float((r_off.mask & disk).sum()) / float(disk.sum()) > 0.95


def test_legacy_layers_without_raw_fallback():
    img, _, seeds = _colour_disk_scene()
    L_on = compute_boundary_layers(img, cfg=ON)
    legacy = replace(L_on, cause_raw=None, strength_raw=None)
    # figure must fall back to typed maps, not crash
    r = build_figure(img, legacy, seeds, cfg=FIG)
    assert r is not None
    assert r.abstain_reason is None
    assert np.asarray(r.mask).any()
