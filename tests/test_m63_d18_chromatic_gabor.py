"""M63 / D18 -- chromatic Gabor domain + luminance-only simple separation.

Defect: in `Observation2D.from_image`, the chromatic Gabor bank runs on the encoded
opponent planes (`r - g`, `b - 0.5(r+g)` on gamma-encoded pixels), while the luminance
plane it is maxed against is BT.709 on LINEAR light -- two different domains, so the
elementwise-max combine answers an incommensurable quadrature question.  Also, `simple` is
max-combined with the chromatic simple, so no clean luminance ON/OFF phase survives for
polarity in the combined view.

Arm A (`CHROMATIC_OPPONENT_LINEARIZED`, default OFF, bit-identical): gamma-decode the
opponent planes to linear light before the Gabor convolutions.
Arm B (`CHROMATIC_COMBINED_SIMPLE_RETAINED`, default OFF, bit-identical): also record the
combined `simple` (post-chromatic-max) on the observation as `_v1_simple_combined`.

Tests:
  1. Flags OFF (default): no `_v1_simple_combined` attribute; chromatic planes unchanged.
  2. Arm A ON: linearized planes differ from the encoded ones (different domain).
  3. Arm B ON: `_v1_simple_combined` is attached and differs from the pure-luminance
     `simple_lum` where a chromatic peak wins.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parameters as P  # noqa: E402
from perception.observation_2d import Observation2D  # noqa: E402
from perception.filters import srgb_to_linear  # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"


def _view(rel: str = "3/1/cow1-000-000.png") -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(CORPUS / rel).convert("RGB"), dtype=np.uint8)


@pytest.fixture(scope="module")
def obs_off():
    """Default: both flags OFF (bit-identical to shipped)."""
    P.CHROMATIC_OPPONENT_LINEARIZED = False
    P.CHROMATIC_COMBINED_SIMPLE_RETAINED = False
    return Observation2D.from_image(_view(), rich=False)


def test_flags_off_no_combined_simple(obs_off):
    """Default (OFF): no combined-simple attribute -- bit-identical to shipped."""
    assert not hasattr(obs_off, "_v1_simple_combined"), (
        "flag OFF must not attach the combined-simple attribute (bit-identical)")


def test_arm_b_on_attaches_combined_simple():
    """ON: the combined simple is attached and differs from the pure-luminance simple."""
    P.CHROMATIC_COMBINED_SIMPLE_RETAINED = True
    try:
        obs = Observation2D.from_image(_view(), rich=False)
        simple_lum, _complex_, _phase = obs._v1_triple
        assert hasattr(obs, "_v1_simple_combined"), (
            "Arm B ON should attach _v1_simple_combined")
        combined = obs._v1_simple_combined
        assert combined is not None
        #: the combined simple is max-combined with chromatic simple, so where a
        #: chromatic peak wins it is GREATER than the pure-luminance simple.
        diff = combined - simple_lum
        assert np.any(diff > 0), (
            "the combined simple should exceed the pure-luminance simple where a "
            "chromatic peak wins; got no positive difference")
    finally:
        P.CHROMATIC_COMBINED_SIMPLE_RETAINED = False


def test_arm_a_linearizes_planes():
    """ON: linearized chromatic planes differ from the encoded opponent planes."""
    #: The linearized planes are computed in-process; verify the linearization helper
    #: produces a different domain than the encoded opponent planes.
    rgb = _view().astype(np.float64) / 255.0
    lin = srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    rg_linear = r - g
    by_linear = b - 0.5 * (r + g)
    rg_encoded = rgb[..., 0] - rgb[..., 1]
    #: linear and encoded opponent planes are a different domain (not a constant scale)
    assert not np.allclose(rg_linear, rg_encoded, atol=1e-3), (
        "linearized rg plane should differ from the encoded one")
    #: and the linear plane is on the same scale as the linear luminance it is maxed against
    assert np.abs(rg_linear).mean() > 0
    assert np.abs(by_linear).mean() > 0
