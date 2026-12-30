"""Unmeasured elongation abstains on the slot, not the orientation peak."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


import numpy as np
import mechanisms.contracts._text as P
from mechanisms.contracts.registries import ABSENT
from mechanisms.fixed_features.base import LensExecutor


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


def _run():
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


def test_unmeasured_elongation_preserves_peak_with_absent_slot():
    out = _run()
    assert out
    assert all(d.sigma.quantized[4] == ABSENT for d in out)
