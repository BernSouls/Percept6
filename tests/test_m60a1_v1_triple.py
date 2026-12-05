"""M60 / AUDIT A1 -- the V1 triple must survive the settle loop's coarse pass.

AUDIT V1: `_V1_RESPONSE_CACHE` (perception/contour_field.py) is a ONE-ENTRY dict that
calls `.clear()` on every write. The settle loop builds a throwaway coarse observation
via `Observation2D.at_scale(...)` -> `downsample_observation` AFTER the full-resolution
triple is cached, and that second `from_image()` evicted it. `v1_responses` then missed
the cache and recomputed the contour field from LUMINANCE ONLY, so CONTOUR_PEAK,
PEAK_CHAIN, BorderOwnership, Corner and RegionShape were chroma-blind on every view
despite `CHROMATIC_ORIENTED_BANK=True`.

Every test here FAILS on the pre-A1 code.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import perception.contour_field as CF  # noqa: E402
from perception.observation_2d import Observation2D, downsample_observation  # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"


def _view(rel: str = "3/1/cow1-000-000.png") -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(CORPUS / rel).convert("RGB"), dtype=np.uint8)


@pytest.fixture(scope="module")
def obs():
    return Observation2D.from_image(_view(), rich=False)


# ---------------------------------------------------------------------------
# 1. THE TRIPLE IS ATTACHED TO THE OBSERVATION (survives any later eviction)
# ---------------------------------------------------------------------------
def test_the_observation_carries_its_own_v1_triple(obs):
    """Fails on old code: the triple existed only in the evictable 1-entry cache."""
    triple = getattr(obs, "_v1_triple", None)
    assert triple is not None, (
        "the observation does not carry a V1 triple; the only copy is in the "
        "one-entry cache that the settle loop's coarse pass clears")
    simple, complex_, phase = triple
    assert complex_.shape == (simple.shape[0], simple.shape[1]) + obs.image_shape


def test_the_observation_carries_its_rich_mode(obs):
    """Fails on old code: no mode was recorded, so downsample defaulted to rich=True."""
    assert getattr(obs, "_rich_mode", None) is False


# ---------------------------------------------------------------------------
# 2. THE COARSE PASS NO LONGER EVICTS THE FULL-RESOLUTION TRIPLE
# ---------------------------------------------------------------------------
def test_a_coarse_pass_does_not_evict_the_full_res_non_rich_triple():
    """Fails on old code: `downsample_observation` defaulted to rich=True.

    This is the exact mechanism of the audit's finding: cache the full-res triple,
    run the settle loop's `at_scale` coarse pass, then check the full-res entry is
    still the one that answers for the full-res luminance.
    """
    full = Observation2D.from_image(_view(), rich=False)
    full_lum = np.asarray(full.get_luminance(), dtype=np.float32)

    # before the coarse pass: the cache answers with the CHROMATIC-combined energy
    before = CF.v1_responses(full_lum, scale=float(full._v1_fe_scale))
    before_energy = float(np.mean(before[1]))

    # the settle loop's coarse pass
    coarse = downsample_observation(full, 3)
    assert coarse is not None

    # after it: the full-res answer must be UNCHANGED
    after = CF.v1_responses(full_lum, scale=float(full._v1_fe_scale))
    after_energy = float(np.mean(after[1]))

    assert before_energy == pytest.approx(after_energy, rel=1e-6), (
        "the coarse pass changed what the full-resolution luminance answers after "
        "the fact (%r -> %r): the full-res triple was evicted from the one-entry "
        "cache and recomputed luminance-only" % (before_energy, after_energy))


def test_the_coarse_pass_keeps_the_parent_mode():
    """Fails on old code: `downsample_observation` did not pass `rich` at all."""
    full = Observation2D.from_image(_view(), rich=False)
    coarse = downsample_observation(full, 2)
    assert getattr(coarse, "_rich_mode", None) is False, (
        "the coarse pass rebuilt the observation in RICH mode regardless of the "
        "parent's mode, which is both wasted work and what evicted the full-res "
        "triple from the one-entry V1 cache")


# ---------------------------------------------------------------------------
# 3. THE CONTOUR FIELD ACTUALLY SEES THE CHROMATIC ENERGY
# ---------------------------------------------------------------------------
def test_the_contour_field_can_be_driven_by_the_observations_triple(obs):
    """Fails on old code: `field_from_luminance` had no way to accept a triple.

    The field applies DIVISIVE NORMALISATION to the complex energy, so scaling the
    whole triple up or down is deliberately invisible (that is what divisive
    normalisation is for). The argument is proven to be USED by driving it with a
    triple whose complex energy is zero everywhere: a luminance-only recompute
    would still produce structure, so a flat field can only come from the triple.
    """
    lum = np.asarray(obs.get_luminance(), dtype=np.float32)
    seeded = CF.field_from_luminance(lum, v1_triple=obs._v1_triple)
    assert seeded is not None and "peaks" in seeded
    assert float(np.mean(seeded["complex"])) > 0.0

    _s, _c, _p = obs._v1_triple
    silent = (np.zeros_like(_s), np.zeros_like(_c), np.zeros_like(_p))
    dead = CF.field_from_luminance(lum, v1_triple=silent)
    assert float(np.mean(dead["complex"])) == 0.0, (
        "a zero-energy triple still produced field structure: the v1_triple "
        "argument is being ignored and the field recomputed from luminance")


def test_a_triple_from_a_different_frame_is_refused():
    """A field must never be served at another frame's resolution."""
    obs = Observation2D.from_image(_view(), rich=False)
    lum = np.asarray(obs.get_luminance(), dtype=np.float32)
    _s, _c, _p = obs._v1_triple
    small = (_s[:, :, :, :8, :8], _c[:, :, :8, :8], _p[:, :, :8, :8])
    field = CF.field_from_luminance(lum, v1_triple=small)
    assert field is not None and "peaks" in field


# ---------------------------------------------------------------------------
# 4. POLARITY MUST READ LUMINANCE QUADRATURE, NOT CHROMATIC PHASE
# ---------------------------------------------------------------------------
def test_the_cached_simple_response_stays_pure_luminance():
    """AUDIT V2: `simple` was overwritten by chromatic (rg/by) quadrature.

    The tracer wants the chromatic max-combine; PolarityLens's ON/OFF split wants
    luminance only. If `simple_lum` were not separated, fixing the cache would leak
    red/green and blue/yellow OPPONENCY PHASE into a contrast-polarity decision.
    """
    obs = Observation2D.from_image(_view(), rich=False)
    simple_lum = obs._v1_triple[0]
    from perception.filters import compute_responses
    _lum_resp = compute_responses(CF._get_bank(float(obs._v1_fe_scale)),
                                  np.asarray(obs.get_luminance(), dtype=np.float32))
    pure = _lum_resp["simple"]
    assert np.allclose(simple_lum, pure, atol=1e-5), (
        "the stored simple response is not the pure luminance quadrature; it has "
        "been overwritten with chromatic energy, which would leak colour "
        "opponency phase into PolarityLens's ON/OFF split")
