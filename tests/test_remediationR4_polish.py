"""Remediation R4 pins (F9/U4 polish):
1. hist8_soft bin centres aligned with hard hist8 (the -0.5 shift);
2. BOUNDARY[27] validity also gated on CURVATURE_COHERENCE_MIN
   (mirroring isophote_curvature's second gate);
3. SURFACE[30] validity False when shade_grad is None;
4. _emit_structure sym gated on jointly-valid slots [0,3,4];
5a. _boundary_extended slot-12 validity False when meanabs <= 1e-12;
5b. SURFACE[24:30] validity cleared on the lum-only path when the
    gx/gy tensor is absent or zero-trace.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import contracts.contracts as C
from channels_placemap.placemap_readouts import (
    _boundary_extended, _oriented_energy_hist, _readouts_for)


def _place(x=10.0, y=10.0):
    return C.Place(place_id="v:p000", view_id="o/1:0", object_id="o/1",
                   landmark="sample", anchor=(x, y), centroid=(50.0, 50.0),
                   extent=100.0, frame_angle=0.0, r_norm=0.0, theta=0.0,
                   curvature_norm=0.0, n_rings=3, n_sectors=8)


def _const_field(theta, n=31):
    return (np.full((n, n), math.cos(theta)),
            np.full((n, n), math.sin(theta)))


def _readouts(gx, gy, **kw):
    z = np.zeros_like(gx) if gx is not None else np.zeros((21, 21))
    return _readouts_for(
        place=_place(), grey=np.full((21, 21), 100.0),
        grad_mag=np.hypot(gx, gy) if gx is not None else z,
        L=z, A=z, B=z, act_map=None, g=SimpleNamespace(sigs={}), gids=[],
        nodes=[], graph_pts=np.zeros((0, 2)), dense_pts=np.zeros((0, 2)),
        support_r=5.0, gx=gx, gy=gy, **kw)


# --------------------------------------------------------------- R4-1
def test_soft_centres_align_with_hard_bins():
    """An angle exactly at hard bin 0's centre (pi/16) lands wholly
    in soft bin 0; angle 0 (equidistant bin7/bin0 centres) splits
    50/50.  Pre-R4 the soft centres sat half a bin off."""
    soft_c = _oriented_energy_hist(*_const_field(math.pi / 16.0),
                                   15.0, 15.0, 8.0, mode="hist8_soft")
    assert soft_c[0] > 0.99
    soft_0 = _oriented_energy_hist(*_const_field(0.0),
                                   15.0, 15.0, 8.0, mode="hist8_soft")
    assert soft_0[0] == pytest.approx(0.5, abs=0.05)
    assert soft_0[7] == pytest.approx(0.5, abs=0.05)
    hard_c = _oriented_energy_hist(*_const_field(math.pi / 16.0),
                                   15.0, 15.0, 8.0, mode="hist8")
    assert hard_c[0] == pytest.approx(1.0)


# --------------------------------------------------------------- R4-2
def test_boundary27_validity_gated_on_coherence():
    """Strong centre gradient but isotropic local tensor
    (coherence ~0 < CURVATURE_COHERENCE_MIN) -> BOUNDARY[27]
    invalid; coherent field -> valid."""
    yy, xx = np.mgrid[0:21, 0:21].astype(np.float64)
    ang = (xx + yy) * (math.pi / 2.0)
    gx_rot, gy_rot = np.cos(ang), np.sin(ang)
    r_iso = _readouts(gx_rot, gy_rot)
    assert r_iso.boundary_valid[27] is False or \
        r_iso.boundary_valid[27] == False  # noqa: E712
    r_coh = _readouts(np.ones((21, 21)), np.zeros((21, 21)))
    assert bool(r_coh.boundary_valid[27]) is True


# --------------------------------------------------------------- R4-3
def test_surface30_validity_gated_on_shade_presence():
    gx = np.ones((21, 21)); gy = np.zeros((21, 21))
    r_none = _readouts(gx, gy, shade_grad=None)
    assert bool(r_none.surface_valid[30]) is False
    r_present = _readouts(
        gx, gy,
        shade_grad=(np.ones((21, 21)), np.zeros((21, 21))))
    assert bool(r_present.surface_valid[30]) is True


# --------------------------------------------------------------- R4-4
def test_structure_sym_requires_jointly_valid_slots():
    """Identical shape rows score sym=1.0 legacy; with slots
    [0,3,4] abstained (e.g. <3 landmarks -> slot 4 invalid) the
    bilateral_symmetry edge must not fire."""
    import channels_placemap.continuity as CT
    z = np.zeros((2, 29)); z[0] = np.linspace(0.1, 1.0, 29); z[1] = z[0]
    rs = np.array([0.5, 0.5]); thetas = np.array([0.1, -0.1])

    def kinds(valid_rows):
        out = []
        CT._emit_structure(out, 0, 1, 0.1, 0.0, 10.0, rs, thetas, z,
                           valid_rows=valid_rows)
        return [e[3] for e in out]

    assert "bilateral_symmetry" in kinds(None)          # legacy path
    vr_all = np.ones((2, 29), dtype=bool)
    assert "bilateral_symmetry" in kinds(vr_all)
    vr_bad = np.ones((2, 29), dtype=bool)
    vr_bad[:, [0, 3, 4]] = False
    assert "bilateral_symmetry" not in kinds(vr_bad)
    vr_slot4 = np.ones((2, 29), dtype=bool)
    vr_slot4[1, 4] = False                              # <3 landmarks
    assert "bilateral_symmetry" not in kinds(vr_slot4)


# --------------------------------------------------------------- R4-5a
def test_extended_slot12_invalid_when_meanabs_zero():
    """Zero Hessian -> kk == 0 -> meanabs 0: out[12] is the 0.0
    sentinel and must be invalid (slots 9-11 stay valid)."""
    n = 21
    gx = np.ones((n, n)); gy = np.zeros((n, n))
    hess = (np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n)))
    out, valid = _boundary_extended(
        gx, gy, np.full((n, n), 100.0), 10.0, 10.0, 5.0, 0.0,
        hess=hess, want_valid=True)
    assert out[12] == 0.0
    assert bool(valid[12]) is False
    assert bool(valid[9]) is True and bool(valid[10]) is True \
        and bool(valid[11]) is True


# --------------------------------------------------------------- R4-5b
def test_surface_lum_block_cleared_without_tensor():
    """surface_lum_only with a zero gx/gy tensor (or no gx/gy at
    all) abstains on SURFACE[24:30]; a real tensor keeps them."""
    r_zero = _readouts(np.zeros((21, 21)), np.zeros((21, 21)))
    assert not any(r_zero.surface_valid[24:30])
    r_none = _readouts(None, None)
    assert not any(r_none.surface_valid[24:30])
    r_live = _readouts(np.ones((21, 21)), np.zeros((21, 21)))
    assert all(r_live.surface_valid[24:30])
