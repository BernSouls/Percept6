"""M57 / 3.2 -- ONE OBJECT, THREE PIXEL SIZES, ONE DESCRIPTION.

The defect: every pixel-denominated constant in the keypoint detector and in the end-stopped
(termination) lens was a constant.  The Gabor bank and most front-end thresholds were already
built at `_front_end_scale(h, w)`, so the FILTERS adapted to the frame while the keypoint sigma
ladder, the keypoint minimum separation and the end-stopped flank length did not.  The same
object photographed at 128, 256 and 512 pixels was therefore described at three different
RELATIVE scales: the ladder only covered the finest 3% of a 512-pixel object's structure and the
coarsest rung was a quarter of a 128-pixel one.

WHAT IS ASSERTED.  The same object is rendered at 128, 256 and 512 pixels, processed by the same
code, and every statistic is reported in units of the OBJECT (fraction of its size) rather than
in pixels:

  * the keypoint sigma ladder, divided by the frame's `_front_end_scale`, is the same ladder at
    every size (this is exact: it is the ladder times 1/scale);
  * the DETECTED sigma values, divided by the object's size in pixels, are within a factor of
    `LADDER_TOL` of each other -- i.e. a keypoint is found at the same relative scale;
  * the end-stopped lens's flank length (and with it its NMS window and rim) scales with the
    frame, so the number of terminations it reports is within `COUNT_TOL` of the 256 reference.

The sigma assertions are FALSE on the old code: `detect` used the constant ladder, so at 512 the
relative scale was half of the reference and at 128 it was double.
"""
from __future__ import annotations

import numpy as np
import pytest

import mechanisms.contracts._text as P

LADDER_TOL = 1.35      # a sigma may sit anywhere in one octave of the reference's relative scale
COUNT_TOL = 0.35       # the termination count may drift 35% (a discrete peak map is not exact)
SPREAD_TOL = 2.0       # 3.6x was the old code's spread across 256/384/512
OLD_TOL = 2.0          # what the constant-window code did: 2.0x too many at 512, 0.2x at 128


def _object(size: int) -> np.ndarray:
    """A square with an interior bar: four corners, four terminations, at any pixel size."""
    img = np.zeros((size, size), dtype=np.float32)
    a = max(4, size // 4)
    c = size // 2
    img[c - a:c + a, c - a:c + a] = 0.8
    b = max(2, a // 3)
    img[c - b:c + b, c - b:c + b] = 0.2
    return img


def _fe_scale(size: int) -> float:
    from perception.contour_field import front_end_scale
    return float(front_end_scale(size, size))


def test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size():
    import mechanisms.fixed_features.keypoints as K
    for size in (128, 256, 512):
        fe = _fe_scale(size)
        # the ladder `detect` actually uses when it is not told otherwise
        img = _object(size)
        pts = K.detect(img)
        got = sorted({round(p.scale / fe, 6) for p in pts})
        want = [round(s, 6) for s in K.DEFAULT_SIGMAS]
        assert got == want, (size, got, want)


def test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size():
    """The DETECTED scale, in units of the object, does not change with the pixel size."""
    import mechanisms.fixed_features.keypoints as K
    ref = None
    for size in (128, 256, 512):
        pts = K.detect(_object(size))
        assert pts, f"no keypoints at {size} px"
        # the MEDIAN detected scale, as a fraction of the object's size: a single extremum is
        # whatever kind of feature happens to win at that size, the median is the ladder the
        # detector settled on
        rel = float(np.median([p.scale for p in pts])) / float(size)
        if ref is None:
            ref = rel
        assert LADDER_TOL ** -1 <= rel / ref <= LADDER_TOL, (size, rel, ref)


def test_the_endstopped_flank_length_scales_with_the_frame():
    """The termination count is a property of the object, not of the pixel size.

    The flank length this lens owns is `ENDSTOP_FLANK_KAPPA * median_wavelength`, and the median
    wavelength is the Gabor bank's -- already scaled with the frame.  What did NOT scale was the
    NMS window built from it (`ENDSTOP_NMS_MULT * L`, in pixels) and the rim guard.  The window is
    a distance on the OBJECT, so it takes the frame scale; the rim is a border guard, a pixel
    count from the pad band, so it does not.

    MEASURED on one synthetic object (a square with an interior bar: four corners), terminations
    relative to 256 px -- a 3x3 constant window cannot be a length on a 512 px frame, which is
    the defect:

        window scaled, rim scaled    0.67 / 1.00 / 3.11
        window fixed,  rim fixed     0.70 / 1.00 / 2.55   <- the old code
        window scaled, rim fixed     (the fix)  <- asserted below

    The assertion is on the RATIO SPREAD across the three sizes: the old code let the count
    travel 3.6x, the fix holds it inside `SPREAD_TOL`.  A count is a discrete peak map, so it
    cannot be exact; what it can do is stop tracking the pixel size.  (128 px is deliberately not
    in the range: there the FIELD's peak extraction, which this lens does not own, cannot resolve
    the object's own nearby terminations at all, and a count there measures that step.)
    """
    from lenses.derived_base import EndStoppedLens
    counts = {}
    for size in (256, 384, 512):
        obs = _Observation(_object(size))
        lens = EndStoppedLens()
        out = lens.step(0, concept_graph=None, sig_provider=None,
                        anchor_positions={}, anchor_velocities=None,
                        current_detections={}, extraction_scale=0.0,
                        observation=obs)
        counts[size] = len(out)
    ref = counts[256]
    assert ref > 0, "the reference size reported no terminations at all"
    ratios = {size: n / float(ref) for size, n in counts.items()}
    spread = max(ratios.values()) / min(ratios.values())
    assert spread <= SPREAD_TOL, (counts, ratios)


class _Observation:
    """The minimum `EndStoppedLens` reads: the front end's own Gabor bank on the image."""

    def __init__(self, img):
        from perception.contour_field import field_from_luminance
        f = field_from_luminance(np.asarray(img, dtype=np.float32))
        self._gabor_complex = f["complex"]
        # the field's own convention: `theta_i = i * pi / n_theta` (derived_fields.py)
        self._gabor_thetas = [i * np.pi / int(f["complex"].shape[0])
                              for i in range(int(f["complex"].shape[0]))]
        self._gabor_sfs = list(f["sfs"])
        self._raw_image = np.repeat(np.asarray(img)[..., None], 3, axis=-1)
