"""M63 / D14 -- elongation veto drops hypercolumn regions; ARM: emit ABSENT elongation slot.

Defect: in `LensExecutor._run_orientation_gabor`, when `obs.get_elongation(u)` returns None
(elongation not measured), the code `continue`s, dropping the ENTIRE peak -- both the complex
and simple emissions. Hypercolumn regions whose elongation is absent are starved.

ARM: `ORIENTATION_ELONG_ABSENT_EMIT` (default OFF, bit-identical). When ON, the peak is emitted
with an ABSENT elongation bin; the null reader skips ABSENT slots, so the unmeasured axis
contributes no fabricated agreement.

This test verifies:
  1. Flag OFF (default): a peak with unmeasured elongation is DROPPED (bit-identical to old).
  2. Flag ON: the peak is EMITTED with an ABSENT elongation bin.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np
import parameters as P
from core.registries import ABSENT
from lenses.base import LensExecutor


class _MockS:
    def __init__(self, indices):
        self.entity_indices = indices


class _MockObs:
    """Minimal observation: one entity, one Gabor peak, elongation unmeasured."""
    def __init__(self, elongation=None):
        #: 2D complex array (n_theta=4, n_sf=3) with a clear peak at (1, 1)
        complex_ = np.zeros((4, 3), dtype=np.float32)
        complex_[1, 1] = 1.0
        self._g = {
            "complex": complex_,
            "complex_pooled": np.zeros((4, 3), dtype=np.float32),
            #: 3D simple array (n_theta, n_sf, n_phase=2)
            "simple": np.zeros((4, 3, 2), dtype=np.float32),
        }
        self._elong = elongation

    def get_gabor_responses(self, u):
        return self._g

    def get_elongation(self, u):
        return self._elong


def _run(flag_on):
    P.ORIENTATION_ELONG_ABSENT_EMIT = flag_on
    P.ORIENTATION_MIN_RESPONSE = 0.1
    P.ORIENTATION_N_CONTRAST = 8
    P.ORIENTATION_N_ELONG = 5
    P.DIVISIVE_W_SPATIAL = 1.0
    P.DIVISIVE_W_CROSS = 1.0
    P.DIVISIVE_SIGMA = 1.0
    P.SIMPLE_SNR_FLOOR = 1.0
    P.SIMPLE_PHASE_SNR_MIN = 0.0
    P.ORIENTATION_PHASE_BINS = 24
    P.ORIENTATION_C50 = 1.0
    P.ORIENTATION_CONTRAST_BINS = 8
    P.SIMPLE_CELL_GAIN = 1.0
    lens = LensExecutor()
    obs = _MockObs(elongation=None)
    out = lens._run_orientation_gabor(_MockS([0]), obs, {0: (0.0, 0.0)})
    return out


def test_flag_off_drops_unmeasured_elongation_peak():
    """Default (OFF): a peak with unmeasured elongation is dropped -- bit-identical to old."""
    out = _run(flag_on=False)
    assert out == [], (
        "flag OFF should drop the peak (bit-identical), got %d emissions" % len(out))


def test_flag_on_emits_peak_with_absent_elongation():
    """ON: the peak is emitted, and the elongation bin (slot 4) is ABSENT."""
    out = _run(flag_on=True)
    assert len(out) > 0, "flag ON should emit the peak, got nothing"
    #: the ORIENTATION_GABOR bins are (theta, sf, phase, contrast, elong, type, asym)
    #: elongation is slot 4; it must be ABSENT
    for d in out:
        q = d.sigma.quantized
        if len(q) > 4:
            assert q[4] == ABSENT, (
                "elongation bin should be ABSENT when unmeasured, got %r" % q[4])
