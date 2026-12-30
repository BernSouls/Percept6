"""[Phase A3c] one shared frozen sigma convention.

reference_cov (legacy-pin rows) must consume the SAME frozen
SIGMA_FLOOR_PX convention as enrollment baseline calibration
(_b) and the cov_ref lateral term (_lat) -- not the live
tracker sigma.  Pre-fix, at live sigma=3px the legacy rows'
reference variance inflated 9x relative to cov_ref rows.
The live sigma must still reach the whitener unchanged.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechanisms.orchestrator.runner as R
from mechanisms.motion_ego_rigidity.rigidity import Persist, reference_cov


def _fake(resid=3.0):
    from types import SimpleNamespace as NS
    r = R.Stage1Runner([], enable_stage2=True)
    r.controller.step = lambda obs_list: "t"
    r.focal_px = 110.0
    r._image = np.zeros((128, 128, 3), np.uint8)
    canon, epochs, meas, rec = {}, {}, {}, {}
    for i in range(10):
        tid = f"t{i}"
        X = np.array([-0.8 + 1.6 * i / 9.0, -0.6 + 0.12 * i, 3.4])
        canon[tid] = X
        epochs[tid] = 1
        uv = (64.0 + 30.0 * X[0], 64.0 + 30.0 * X[1])
        meas[tid] = (NS(anchor=uv), 3.4, None)
        rec[tid] = (1.0, np.array([resid, 0.0]))
    r._parts["part"] = {"canon": canon, "persist": Persist(3),
                        "canon_epoch": epochs, "_founded_at": 1,
                        "baseline": 1.0}
    pm = NS(centroid=(64.0, 64.0), extent=2.0)
    return r, meas, rec, pm


def test_reference_cov_uses_frozen_floor_not_live_sigma(monkeypatch):
    r, meas, rec, pm = _fake(resid=3.0)
    seen = {}

    def _cap(X_ref, cov, uv, mask, proj, sigma, *a, **k):
        seen["X"] = np.array(X_ref, float)
        seen["cov"] = np.array(cov, float)
        seen["sigma"] = float(sigma)
        return "rigid"

    monkeypatch.setattr(R, "rigidity_test", _cap)
    r._stage2_test_part("part", list(meas), meas, rec, pm)
    # live sigma still reaches the whitener (median residual 3.0)
    assert seen["sigma"] == 3.0
    # reference rows follow the FROZEN floor convention...
    expected = reference_cov(seen["X"], 110.0, 1.0, R.SIGMA_FLOOR_PX)
    assert np.allclose(seen["cov"], expected)
    # ...not the live-sigma inflation (9x variance at sigma=3)
    inflated = reference_cov(seen["X"], 110.0, 1.0, 3.0)
    assert not np.allclose(seen["cov"], inflated)


def test_sigma_floor_constant_value():
    assert R.SIGMA_FLOOR_PX == 1.0
