"""Upgrade #4 (F18/F19) pins: circular-disk area pooling and
circular soft orientation binning, adopted as defaults after the
+-2px / +-10deg perturbation falsification (margin improved in
every cell without shrinking same/different discrimination;
area same-agreement +0.024..+0.037, soft margin +0.0002..+0.0021
never negative)."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import inspect
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from channels_placemap.placemap_readouts import (
    _oriented_energy_hist, _sample_area)


def test_sample_area_is_circular_disk_not_box():
    """F18: the disk mask excludes box corners (dx,dy)=(2,2) at
    r=2 (box included them at full weight, grid-angle dependent)."""
    arr = np.zeros((11, 11)); arr[7, 7] = 12.0     # (+2,+2) corner
    v = _sample_area(arr, np.array([5.0]), np.array([5.0]), 2.0)
    assert v[0] == 0.0
    arr2 = np.zeros((11, 11)); arr2[5, 5] = 13.0   # centre: all 13 disk px
    v2 = _sample_area(arr2, np.array([5.0]), np.array([5.0]), 2.0)
    assert v2[0] == pytest.approx(1.0)


def _const_field(theta, n=31):
    gx = np.full((n, n), math.cos(theta))
    gy = np.full((n, n), math.sin(theta))
    return gx, gy


def test_soft_binning_wraps_at_seam():
    """F19: an axial angle just below pi splits between the LAST
    and FIRST bins circularly (hard binning puts it all in last)."""
    gx, gy = _const_field(math.pi - 0.01)
    soft = _oriented_energy_hist(gx, gy, 15.0, 15.0, 8.0,
                                 mode="hist8_soft")
    hard = _oriented_energy_hist(gx, gy, 15.0, 15.0, 8.0, mode="hist8")
    _, ok = _oriented_energy_hist(gx, gy, 15.0, 15.0, 8.0,
                                  mode="hist8_soft", want_valid=True)
    #: [Remediation R4] centres aligned with hard bins: pi-0.01 sits
    #: 0.4745 of the way from bin7's centre to bin0's, so the wrap
    #: still splits across the seam (both bins substantial).
    assert ok and soft[7] > 0.45 and soft[0] > 0.4
    assert hard[0] == 0.0 and hard[7] == pytest.approx(1.0)
    assert soft.sum() == pytest.approx(1.0)


def test_soft_binning_continuous_across_bin_edge():
    """F19: straddling a hard bin edge by +-0.01 rad flips the hard
    histogram entirely (L1 = 2) but moves the soft one smoothly."""
    edge = math.pi / 8.0
    eps = 0.01
    hs_m = _oriented_energy_hist(*_const_field(edge - eps), 15.0, 15.0,
                                 8.0, mode="hist8_soft")
    hs_p = _oriented_energy_hist(*_const_field(edge + eps), 15.0, 15.0,
                                 8.0, mode="hist8_soft")
    hh_m = _oriented_energy_hist(*_const_field(edge - eps), 15.0, 15.0,
                                 8.0, mode="hist8")
    hh_p = _oriented_energy_hist(*_const_field(edge + eps), 15.0, 15.0,
                                 8.0, mode="hist8")
    assert float(np.abs(hs_m - hs_p).sum()) < 0.2
    assert float(np.abs(hh_m - hh_p).sum()) > 1.5


def test_defaults_are_area_and_soft():
    """The falsification winners are the shipped defaults, and a
    default build matches the explicit-mode build bit-for-bit."""
    import channels_placemap.placemap as PM
    sig = inspect.signature(PM.build_place_map).parameters
    assert sig["pool_mode"].default == "area"
    assert sig["boundary_orient_mode"].default == "hist8_soft"

    import cv2
    img = np.full((160, 160, 3), 140, dtype=np.uint8)
    img[:, 80:] = (200, 90, 60)
    img[40:120, 40:120] = (80, 160, 90)
    tmp = Path(tempfile.mkdtemp(prefix="u4pin_"))
    p = str(tmp / "i.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pm_def = PM.build_place_map(p, view_id="d:0", object_id="d")
    pm_exp = PM.build_place_map(p, view_id="d:0", object_id="d",
                                pool_mode="area",
                                boundary_orient_mode="hist8_soft")
    assert len(pm_def.places) == len(pm_exp.places) > 0
    for r0, r1 in zip(pm_def.readouts, pm_exp.readouts):
        assert r0.boundary == pytest.approx(r1.boundary)
        assert r0.colour == pytest.approx(r1.colour)
        assert r0.surface == pytest.approx(r1.surface)
