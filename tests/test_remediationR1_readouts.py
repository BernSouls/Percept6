"""Remediation R1 pins (audit of Commits B-F):
F16 slot51 sign vs slot27 + absolute den floor, F15 slerp sweep
continuity, F23 signature/sidecar dedup inside _graph_flags.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from channels_placemap.placemap_readouts import (
    _boundary_extended, _directed_frame, _graph_flags, isophote_curvature)


def _circ_diff(a, b):
    d = abs(a - b) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


# ------------------------------------------------------------------ F15
def test_R1_F15_sweep_continuous_antipodal_and_generic():
    # sweep w_pol 0->1 via coherence at r_norm=0.06 (rad_w = 1):
    # successive frames must never jump (pre-fix vector-sum snapped
    # 180deg just outside its <0.05 deadband for antipodal polarity)
    for pol in (math.pi, 1.0, 5.0):
        prev = None
        for k in range(101):
            coh = 0.15 + 0.35 * k / 100.0
            got = _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.06,
                                  polarity=pol, coherence=coh)
            if prev is not None:
                assert _circ_diff(got, prev) < 0.1, (pol, k, prev, got)
            prev = got
    # endpoints preserved: full polarity at w=1, radial at w=0
    assert _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.06,
                           polarity=1.0, coherence=0.8) == pytest.approx(1.0)
    assert _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.06,
                           polarity=1.0, coherence=0.15) == pytest.approx(0.0)


# ------------------------------------------------------------------ F16
def _const_fields(gx_v, gy_v, gxx_v, gxy_v, gyy_v, shape=(64, 64)):
    gx = np.full(shape, gx_v); gy = np.full(shape, gy_v)
    grey = np.full(shape, 0.5)
    hess = (np.full(shape, gxx_v), np.full(shape, gxy_v),
            np.full(shape, gyy_v))
    return gx, gy, grey, hess


def test_R1_F16_slot51_sign_matches_slot27_both_contrasts():
    # constant-field disk: extended imbalance (out[12] -> BOUNDARY[51])
    # must carry the SAME sign as isophote_curvature (slot 27) --
    # gradient+Hessian flip together under contrast inversion and
    # both signs flip, so their product stays positive either way.
    for sgn in (1.0, -1.0):
        gx, gy, grey, hess = _const_fields(sgn * 0.8, sgn * 0.3,
                                           sgn * 0.05, sgn * 0.01,
                                           sgn * -0.04)
        out = _boundary_extended(gx, gy, grey, 32.0, 32.0, 16.0, 0.0,
                                 hess=hess)
        imb = float(out[12])
        k27 = isophote_curvature(sgn * 0.8, sgn * 0.3, sgn * 0.05,
                                 sgn * 0.01, sgn * -0.04, 1.0, 16.0,
                                 grad_min=0.0)
        assert imb != 0.0 and k27 != 0.0
        assert imb * k27 > 0, (sgn, imb, k27)


def test_R1_F16_den_floor_rejects_flat_noise():
    # pure-noise gradients (den median ~1e-6) with large Hessians:
    # curvature moments must abstain (all zero), not admit noise.
    rng = np.random.default_rng(0)
    shape = (64, 64)
    gx = rng.normal(0, 1e-3, shape); gy = rng.normal(0, 1e-3, shape)
    grey = np.full(shape, 0.5)
    hess = tuple(rng.normal(0, 1.0, shape) for _ in range(3))
    out = _boundary_extended(gx, gy, grey, 32.0, 32.0, 16.0, 0.0,
                             hess=hess)
    assert out[9] == 0.0 and out[10] == 0.0 and out[11] == 0.0 \
        and out[12] == 0.0, out[9:13]


# ------------------------------------------------------------------ F23
def _sig(k):
    return (k, types.SimpleNamespace(class_="JUNCTION", quantized=(0,) * 8))


def test_R1_F23_graph_flags_dedup_signature_sidecar():
    g = types.SimpleNamespace(
        sigs={5: _sig("T"), 6: _sig("Y")},
        node_positions={5: (10.0, 10.0), 6: (12.0, 10.0)},
        t_junction_positions=[(10.5, 10.0, 0.9), (30.0, 30.0, 0.9)],
        vertex_junction_positions=[("Y", 11.0, 10.0, 0.9),
                                   ("Y", 35.0, 35.0, 0.9)])
    fl = _graph_flags(g, [5, 6], flag_mode="soft",
                      place_xy=(22.0, 22.0), support_r=40.0)
    # T: signature (cell (0,0)) + far sidecar (30,30) = 2, same-cell
    # sidecar skipped (pre-fix double-counted -> 3)
    assert fl["t_junction"] == pytest.approx(1.0 - math.exp(-0.25 * 2))
    # vertex: signature + far sidecar = 2 (same-cell sidecar skipped)
    assert fl["vertex_junction"] == pytest.approx(1.0 - math.exp(-0.25 * 2))
