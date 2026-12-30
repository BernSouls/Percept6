"""[M70 / Item 2] The master Place map: gates on real FIT-adjacent views.

Unit layer (synthetic): fail-closed flag, object frame, Directed-Frame radial
axis, polar rings x sectors layout, CIELAB, bilinear sampling, coverage and
count-variation math, the fixed READOUT_DIMS contract.

Real-view layer (ETH-80, one object, two views): map size in [100, 200],
coverage >= 90% of active perception/dense-field anchors, per-object Place
count variation <= +/-20% across views, readout dims, directed frames,
PlaceMap round-trip.  Skips when the corpus symlink is absent.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parameters as P                                                          # noqa: E402
from matching.m70 import contracts as C                                         # noqa: E402
from matching.m70 import placemap as PM                                         # noqa: E402
from matching.m70.placemap_frame import count_variation, coverage, object_frame
from matching.m70.placemap_readouts import _directed_frame, _family, _nearest_dense_chroma, _polar_offsets, _sample
from matching.m70.placemap_v2_precompute import N_RINGS, N_SECTORS, PLACE_MAX, PLACE_MIN, RING_RADII, SUPPORT_FRAC, _rgb_to_lab, _view_precompute, colour_fields


TWO_PI = 2.0 * math.pi


def test_readout_dims_and_scales_are_pinned():
    #: [AUDIT 3] COLOUR carries the circular chroma triplet; SURFACE the two
    #: circular fold slots.
    #: [Part 4 extended] BOUNDARY 58 / COLOUR 60 / STRUCTURE 29; [+1D.5a slot 60 -> COLOUR 61]
    assert C.READOUT_DIMS == {"BOUNDARY": 58, "COLOUR": 61,
                               "SURFACE": 33, "STRUCTURE": 29}
    for ch, dim in C.READOUT_DIMS.items():
        assert len(C.READOUT_SCALES[ch]) == dim, ch
        assert all(s > 0.0 for s in C.READOUT_SCALES[ch]), ch
    assert N_RINGS * N_SECTORS == 24
    assert 0.10 <= SUPPORT_FRAC <= 0.15                  # spec: 10-15% extent
    assert PLACE_MIN == 100 and PLACE_MAX == 200


def test_directed_frame_prefers_coherent_polarity_near_the_centroid():
    #: inside the unstable-radius zone with a coherent polarity -> polarity
    got = _directed_frame(5.1, 5.0, 5.0, 5.0, r_norm=0.05,
                             polarity=1.0, coherence=0.8)
    assert got == pytest.approx(1.0)
    #: low coherence inside the zone falls back to the radial axis
    got = _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.05,
                             polarity=1.0, coherence=0.1)
    assert got == pytest.approx(0.0)
    #: outside the zone the outward radial always wins (polarity ignored)
    got = _directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.4,
                             polarity=1.0, coherence=0.9)
    assert got == pytest.approx(0.0)
    #: degenerate radial at the centroid falls back to polarity
    got = _directed_frame(5.0, 5.0, 5.0, 5.0, r_norm=0.0,
                             polarity=2.5, coherence=0.0)
    assert got == pytest.approx(2.5)


def test_chroma_and_fold_slots_are_circularly_encoded():
    """[Finding G] chroma is AXIAL in [0, pi) (local_difference emits
    0.5*atan2 % pi); the stored encoding must be the double angle
    (cos 2th, sin 2th) or the 0/pi seam fakes a sign flip."""
    for th in (0.05, 1.0, math.pi - 0.05, math.pi - 1e-9):
        node = type("N", (), {"chroma": (th, 0.7)})()
        cos, sin, coh = _nearest_dense_chroma(np.array([[0.0, 0.0]]),
                                                 [node], 0.5, 0.5)
        assert cos == pytest.approx(math.cos(2.0 * th))
        assert sin == pytest.approx(math.sin(2.0 * th))
        assert coh == pytest.approx(0.7)
    #: axial seam wraparound: 0.05 and pi - 0.05 are 0.1 rad apart as
    #: orientation LINES (doubled-angle dot = cos 0.2 > 0.9).  The old
    #: single-angle encoding gave dot ~ -1 there -- a false flip.
    a = _nearest_dense_chroma(np.array([[0.0, 0.0]]),
                                 [type("N", (), {"chroma": (0.05, 1.0)})()],
                                 0.5, 0.5)
    b = _nearest_dense_chroma(np.array([[0.0, 0.0]]),
                                 [type("N", (), {"chroma": (math.pi - 0.05,
                                                            1.0)})()],
                                 0.5, 0.5)
    assert a[0] * b[0] + a[1] * b[1] == pytest.approx(math.cos(0.2))
    assert a[0] * b[0] + a[1] * b[1] > 0.9
    #: absent sentinel
    assert _nearest_dense_chroma(np.zeros((0, 2)), [], 0.0, 0.0) == (0.0, 0.0, 0.0)
    assert _family("t") == "junction"
    assert _family("Y") == "junction"
    assert _family("Arrow") == "junction"
    assert _family("RegionShape") == "blob"
    assert _family("region_shape") == "blob"


def test_object_frame_is_median_based_and_robust():
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0],
                    [500.0, 500.0]])                        # far outlier
    c, extent, core = object_frame(pts)
    assert np.allclose(c, [10.0, 10.0])                     # median, not mean
    assert extent >= 8.0
    assert core > 0.0


def test_directed_frame_is_radial_and_never_mod_pi():
    #: east of centroid -> 0; north (smaller y in image coords) -> 3*pi/2
    assert _directed_frame(10.0, 5.0, 5.0, 5.0) == pytest.approx(0.0)
    assert _directed_frame(5.0, 0.0, 5.0, 5.0) == pytest.approx(TWO_PI - math.pi / 2)
    assert _directed_frame(5.0, 5.0, 5.0, 5.0) == 0.0     # degenerate anchor
    for a in (_directed_frame(1.0, 2.0, 3.0, 4.0),
              _directed_frame(-7.0, -2.0, 0.0, 0.0)):
        assert 0.0 <= a < TWO_PI


def test_polar_offsets_are_rings_by_sectors_in_the_directed_frame():
    ring, sect, (dx, dy) = _polar_offsets(0.0)
    assert len(ring) == 24 and len(sect) == 24
    assert sorted(set(sect.tolist())) == list(range(8))
    assert sorted(set(ring.tolist())) == list(range(3))
    d = np.hypot(dx, dy)
    for i in range(3):
        want = RING_RADII[i]                             # unit disk fractions
        assert np.allclose(d[ring == i], want, atol=1e-12)
    # sector 0 centre ray points +x when the frame is 0 (+45deg/step)
    j0 = int(np.flatnonzero((ring == 0) & (sect == 0))[0])
    assert math.atan2(dy[j0], dx[j0]) == pytest.approx(
        (0 + 0.5) * TWO_PI / 8, abs=1e-9)


def test_rgb_to_lab_known_values():
    L, A, B = _rgb_to_lab(np.array([[[255.0, 0.0, 0.0],
                                        [255.0, 255.0, 255.0],
                                        [0.0, 0.0, 0.0]]]))
    assert L[0, 0] == pytest.approx(53.24, abs=0.5)
    assert A[0, 0] == pytest.approx(80.09, abs=1.0)
    assert B[0, 0] == pytest.approx(67.20, abs=1.0)
    assert L[0, 1] == pytest.approx(100.0, abs=0.1)
    assert abs(A[0, 1]) < 0.5 and abs(B[0, 1]) < 0.5         # white -> a=b~0
    assert L[0, 2] == pytest.approx(0.0, abs=0.1)


def test_bilinear_sample_is_exact_on_ramps_and_constants():
    const = np.full((5, 7), 3.25)
    xs = np.array([0.0, 3.4, 6.9])
    ys = np.array([0.0, 2.2, 4.1])
    assert np.allclose(_sample(const, xs, ys), 3.25)
    yy, xx = np.mgrid[0:5, 0:7]
    ramp = (2.0 * xx + 3.0 * yy)
    got = _sample(ramp, np.array([1.5, 4.25]), np.array([2.5, 0.75]))
    assert np.allclose(got, [2 * 1.5 + 3 * 2.5, 2 * 4.25 + 3 * 0.75])


def test_coverage_and_count_variation_math():
    anchors = np.array([[0.0, 0.0], [1.0, 0.0], [50.0, 50.0]])
    pm = C.PlaceMap(view_id="v:0", object_id="o/1", centroid=(0.0, 0.0),
                    extent=10.0, support_radius=2.0,
                    places=(C.Place(place_id="v:0:p000", view_id="v:0",
                                    object_id="o/1", landmark="sample",
                                    anchor=(0.5, 0.0), centroid=(0.0, 0.0),
                                    extent=10.0, frame_angle=0.0, r_norm=0.05,
                                    theta=0.0, curvature_norm=0.0,
                                    n_rings=3, n_sectors=8),),
                    readouts=(C.PlaceReadouts(place_id="v:0:p000", boundary=(),
                                              colour=(), surface=(), structure=()),))
    assert coverage(pm, anchors) == pytest.approx(2.0 / 3.0)
    assert count_variation([150, 150, 150]) == 0.0
    assert count_variation([150, 120]) == pytest.approx(1.0 / 9.0)   # 15/135
    assert count_variation([150, 180]) == pytest.approx(1.0 / 11.0)  # 15/165
    assert count_variation([100, 200]) == pytest.approx(1.0 / 3.0)


def PLACE_IDS_OK(pm) -> bool:
    ids = pm.place_ids
    return len(set(ids)) == len(ids) and all(
        p.view_id == pm.view_id and p.object_id == pm.object_id for p in pm.places)


def test_border_illuminant_mask_excludes_saturated_dark():
    # [S2.2-15] ONE shared validity definition for the border-
    # illuminant estimate (`_illuminant_valid_mask`): BT.709 linear
    # luminance above the shadow floor AND no channel clipped.
    # _rgb_to_lab's former max-channel-only `_gvalid` admitted
    # saturated dark pixels (one bright channel, luminance below
    # the floor) into the gain sample, skewing gains on tinted
    # borders; colour_fields/_view_precompute now share the mask
    # (and a single linearization) with _rgb_to_lab.
    def _frame(blue_block):
        img = np.full((60, 60, 3), 128, np.uint8)   # uniform mid grey
        if blue_block:
            img[:6, :30] = (0, 0, 40)   # dark saturated blue border block
        return img
    for fn in (lambda im: colour_fields(im, "border_illuminant"),
               lambda im: _rgb_to_lab(im, border_illuminant=True)):
        _L, A0, B0 = fn(_frame(False))
        _L, A1, B1 = fn(_frame(True))
        # interior grey pixel untouched by the excluded block:
        # gains identical -> Lab identical, exactly neutral
        assert abs(float(A1[30, 30])) < 0.1 and abs(float(B1[30, 30])) < 0.1
        assert abs(float(A1[30, 30] - A0[30, 30])) < 0.1
        assert abs(float(B1[30, 30] - B0[30, 30])) < 0.1


def test_constancy_unified_m70_v3_clipped_border_robust():
    # [S2.2-4] ONE colour-constancy rule for m70 (colour_fields) and
    # v3 (_view_precompute): shared uniform-border gate over VALID
    # border pixels only + shared multiplicative linear gains.
    # The former v3 subtractive smoothed-Lab rule gated on
    # mask-filled planes ignoring valid_col and diverged from m70;
    # clipped border pixels poisoned both estimates.
    from perception.filters import linear_grey

    def _frame(clipped):
        img = np.full((96, 96, 3), (200, 150, 100), dtype=np.uint8)
        img[36:60, 36:60] = (120, 60, 180)  # solid purple patch
        if clipped:
            img[:, :48] = (255, 255, 255)  # left half clipped away
        return img

    def _probe(img):
        grey = np.asarray(linear_grey(img), dtype=np.float64)
        L, A, B = colour_fields(img, "border_illuminant")
        pre = _view_precompute(grey, img, 10.0)
        strip = (slice(0, 6), slice(60, 92))  # right border (valid)
        _Lr, Ar, _Br = _rgb_to_lab(img)
        return (float(np.median(np.abs(A[strip]))),
                float(np.median(np.abs(B[strip]))),
                float(A[48, 48]), float(B[48, 48]),
                float(pre["a_s"][48, 48]), float(pre["b_s"][48, 48]),
                float(Ar[48, 48]))

    bA, bB, cA, cB, vA, vB, rawA = _probe(_frame(False))
    # correction fired and neutralised the tinted border
    assert bA < 1.0 and bB < 1.0, (bA, bB)
    assert abs(cA - rawA) > 5.0  # gains actually applied
    # m70 and v3 agree on the same frame (same rule; v3 smooths
    # over a locally constant patch, so identity at the centre)
    assert abs(vA - cA) < 1.0 and abs(vB - cB) < 1.0, (vA, cA, vB, cB)
    # clipped half-border cannot skew the estimate: identical
    # neutralisation from the valid border pixels alone
    bA2, bB2, cA2, cB2, vA2, vB2, _r = _probe(_frame(True))
    assert bA2 < 1.0 and bB2 < 1.0, (bA2, bB2)
    assert abs(cA2 - cA) < 1.0 and abs(cB2 - cB) < 1.0
    assert abs(vA2 - cA2) < 1.0 and abs(vB2 - cB2) < 1.0
