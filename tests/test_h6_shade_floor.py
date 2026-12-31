"""[H6] SURFACE[30] shade floor calibrated on the place-q statistic.

Pre-H6 the frame shade floor pooled the signed shade gradient with
a SQUARE box of side round(support_r) (area support_r^2), while a
place's q is |signed mean| over the support DISK (area
pi*support_r^2, polar-site quadrature).  The floor therefore
described a different-area mean than the quantity it gates.
Measured on live builds (white t15 retained build, cat1 builds):
disk pooling moves the floor x1.18 on white (sparse smooth
shading: the larger footprint spreads real gradient over more
pixels, raising MAD) and x0.89 on cat1 (fur: more cancellation
over the larger area); the place-population floor agrees with the
disk floor to ~2-4% on cat1.  k=1.25 and med+k*MAD unchanged.

Pins (directions measured live, reproduced synthetically):
* cancelling texture: disk floor << box floor (0.58x measured);
* sparse smooth shading (localised blob on flat field): disk
  floor > box floor (1.12x synthetic, 1.18x live white);
* form: floor == med + 1.25*MAD of the returned field;
* constant field: floor == the constant (MAD 0); blank: 0.0.
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, uniform_filter

from channels_placemap.placemap import _shade_floor_disk

H = W = 128
SR = 12.0


def _box_floor(gx, gy, sr=SR):
    """Replica of the pre-H6 box-pooled floor (side = round(sr))."""
    r = max(1, int(round(sr)))
    f = np.hypot(uniform_filter(gx, size=r, mode="nearest"),
                 uniform_filter(gy, size=r, mode="nearest"))
    med = float(np.median(f))
    mad = float(np.median(np.abs(f - med)))
    return med + 1.25 * mad


def test_cancelling_texture_disk_floor_below_box():
    rng = np.random.default_rng(0)
    gx = gaussian_filter(rng.normal(size=(H, W)), 1.5, mode="nearest")
    gy = gaussian_filter(rng.normal(size=(H, W)), 1.5, mode="nearest")
    fd, _ = _shade_floor_disk(gx, gy, SR)
    assert fd < 0.75 * _box_floor(gx, gy)


def test_sparse_smooth_shading_disk_floor_above_box():
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    L = 128 + 50 * np.exp(-(((xx - 64) ** 2 + (yy - 64) ** 2)
                            / (2 * 18.0 ** 2)))
    gy, gx = np.gradient(L)
    fd, _ = _shade_floor_disk(gx, gy, SR)
    assert fd > 1.05 * _box_floor(gx, gy)


def test_floor_form_med_plus_1p25_mad():
    rng = np.random.default_rng(1)
    gx = gaussian_filter(rng.normal(size=(H, W)), 2.0, mode="nearest")
    gy = gaussian_filter(rng.normal(size=(H, W)), 2.0, mode="nearest")
    fd, field = _shade_floor_disk(gx, gy, SR)
    med = float(np.median(field))
    mad = float(np.median(np.abs(field - med)))
    assert fd == med + 1.25 * mad


def test_constant_and_blank_fields():
    fd, _ = _shade_floor_disk(np.full((64, 64), 0.7),
                              np.zeros((64, 64)), 10.0)
    assert fd == pytest.approx(0.7, abs=1e-9)
    fd0, _ = _shade_floor_disk(np.zeros((64, 64)), np.zeros((64, 64)), 10.0)
    assert fd0 == 0.0
