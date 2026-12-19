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
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                                          # noqa: E402
from matching.m70 import contracts as C                                         # noqa: E402
from matching.m70 import placemap as PM                                         # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"
HAS_CORPUS = (CORPUS / "1" / "3").is_dir()
requires_corpus = pytest.mark.skipif(
    not HAS_CORPUS, reason="ETH-80 corpus not fetched")

TWO_PI = 2.0 * math.pi


@pytest.fixture()
def m70_on():
    old = P.MATCH_M70_ENABLED
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


def test_build_fails_closed_without_the_flag():
    old = P.MATCH_M70_ENABLED
    try:
        P.MATCH_M70_ENABLED = False
        with pytest.raises(RuntimeError, match="M70 is disabled"):
            PM.build_place_map("/nonexistent.png", view_id="v", object_id="o")
    finally:
        P.MATCH_M70_ENABLED = old


def test_readout_dims_and_scales_are_pinned():
    #: [AUDIT 3] COLOUR carries the circular chroma triplet; SURFACE the two
    #: circular fold slots.
    assert PM.READOUT_DIMS == {"BOUNDARY": 31, "COLOUR": 57,
                               "SURFACE": 30, "STRUCTURE": 5}
    for ch, dim in PM.READOUT_DIMS.items():
        assert len(PM.READOUT_SCALES[ch]) == dim, ch
        assert all(s > 0.0 for s in PM.READOUT_SCALES[ch]), ch
    assert PM.N_RINGS * PM.N_SECTORS == 24
    assert 0.10 <= PM.SUPPORT_FRAC <= 0.15                  # spec: 10-15% extent
    assert PM.PLACE_MIN == 100 and PM.PLACE_MAX == 200


def test_directed_frame_prefers_coherent_polarity_near_the_centroid():
    #: inside the unstable-radius zone with a coherent polarity -> polarity
    got = PM._directed_frame(5.1, 5.0, 5.0, 5.0, r_norm=0.05,
                             polarity=1.0, coherence=0.8)
    assert got == pytest.approx(1.0)
    #: low coherence inside the zone falls back to the radial axis
    got = PM._directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.05,
                             polarity=1.0, coherence=0.1)
    assert got == pytest.approx(0.0)
    #: outside the zone the outward radial always wins (polarity ignored)
    got = PM._directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.4,
                             polarity=1.0, coherence=0.9)
    assert got == pytest.approx(0.0)
    #: degenerate radial at the centroid falls back to polarity
    got = PM._directed_frame(5.0, 5.0, 5.0, 5.0, r_norm=0.0,
                             polarity=2.5, coherence=0.0)
    assert got == pytest.approx(2.5)


def test_chroma_and_fold_slots_are_circularly_encoded():
    """[Finding G] chroma is AXIAL in [0, pi) (local_difference emits
    0.5*atan2 % pi); the stored encoding must be the double angle
    (cos 2th, sin 2th) or the 0/pi seam fakes a sign flip."""
    for th in (0.05, 1.0, math.pi - 0.05, math.pi - 1e-9):
        node = type("N", (), {"chroma": (th, 0.7)})()
        cos, sin, coh = PM._nearest_dense_chroma(np.array([[0.0, 0.0]]),
                                                 [node], 0.5, 0.5)
        assert cos == pytest.approx(math.cos(2.0 * th))
        assert sin == pytest.approx(math.sin(2.0 * th))
        assert coh == pytest.approx(0.7)
    #: axial seam wraparound: 0.05 and pi - 0.05 are 0.1 rad apart as
    #: orientation LINES (doubled-angle dot = cos 0.2 > 0.9).  The old
    #: single-angle encoding gave dot ~ -1 there -- a false flip.
    a = PM._nearest_dense_chroma(np.array([[0.0, 0.0]]),
                                 [type("N", (), {"chroma": (0.05, 1.0)})()],
                                 0.5, 0.5)
    b = PM._nearest_dense_chroma(np.array([[0.0, 0.0]]),
                                 [type("N", (), {"chroma": (math.pi - 0.05,
                                                            1.0)})()],
                                 0.5, 0.5)
    assert a[0] * b[0] + a[1] * b[1] == pytest.approx(math.cos(0.2))
    assert a[0] * b[0] + a[1] * b[1] > 0.9
    #: absent sentinel
    assert PM._nearest_dense_chroma(np.zeros((0, 2)), [], 0.0, 0.0) == (0.0, 0.0, 0.0)
    assert PM._family("t") == "junction"
    assert PM._family("Y") == "junction"
    assert PM._family("Arrow") == "junction"
    assert PM._family("RegionShape") == "blob"
    assert PM._family("region_shape") == "blob"


def test_object_frame_is_median_based_and_robust():
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0],
                    [500.0, 500.0]])                        # far outlier
    c, extent, core = PM.object_frame(pts)
    assert np.allclose(c, [10.0, 10.0])                     # median, not mean
    assert extent >= 8.0
    assert core > 0.0


def test_directed_frame_is_radial_and_never_mod_pi():
    #: east of centroid -> 0; north (smaller y in image coords) -> 3*pi/2
    assert PM._directed_frame(10.0, 5.0, 5.0, 5.0) == pytest.approx(0.0)
    assert PM._directed_frame(5.0, 0.0, 5.0, 5.0) == pytest.approx(TWO_PI - math.pi / 2)
    assert PM._directed_frame(5.0, 5.0, 5.0, 5.0) == 0.0     # degenerate anchor
    for a in (PM._directed_frame(1.0, 2.0, 3.0, 4.0),
              PM._directed_frame(-7.0, -2.0, 0.0, 0.0)):
        assert 0.0 <= a < TWO_PI


def test_polar_offsets_are_rings_by_sectors_in_the_directed_frame():
    ring, sect, (dx, dy) = PM._polar_offsets(0.0)
    assert len(ring) == 24 and len(sect) == 24
    assert sorted(set(sect.tolist())) == list(range(8))
    assert sorted(set(ring.tolist())) == list(range(3))
    d = np.hypot(dx, dy)
    for i in range(3):
        want = PM.RING_RADII[i]                             # unit disk fractions
        assert np.allclose(d[ring == i], want, atol=1e-12)
    # sector 0 centre ray points +x when the frame is 0 (+45deg/step)
    j0 = int(np.flatnonzero((ring == 0) & (sect == 0))[0])
    assert math.atan2(dy[j0], dx[j0]) == pytest.approx(
        (0 + 0.5) * TWO_PI / 8, abs=1e-9)


def test_rgb_to_lab_known_values():
    L, A, B = PM._rgb_to_lab(np.array([[[255.0, 0.0, 0.0],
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
    assert np.allclose(PM._sample(const, xs, ys), 3.25)
    yy, xx = np.mgrid[0:5, 0:7]
    ramp = (2.0 * xx + 3.0 * yy)
    got = PM._sample(ramp, np.array([1.5, 4.25]), np.array([2.5, 0.75]))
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
    assert PM.coverage(pm, anchors) == pytest.approx(2.0 / 3.0)
    assert PM.count_variation([150, 150, 150]) == 0.0
    assert PM.count_variation([150, 120]) == pytest.approx(1.0 / 9.0)   # 15/135
    assert PM.count_variation([150, 180]) == pytest.approx(1.0 / 11.0)  # 15/165
    assert PM.count_variation([100, 200]) == pytest.approx(1.0 / 3.0)


@requires_corpus
def test_master_map_gates_on_two_views_of_one_fit_object(m70_on):
    import m58_labels as LB
    from matching.m70 import digests as D

    paths = [LB.image_path(str(CORPUS), "apple/3", view=v)
             for v in ("000-000", "090-022")]
    for p in paths:
        assert os.path.isfile(p), p
    maps = []
    for view, p in zip(("apple/3:000-000", "apple/3:090-022"), paths):
        pm = PM.build_place_map(p, view_id=view, object_id="apple/3")
        gates = PM.map_gates(pm, PM.active_anchors(p))
        assert gates["size_ok"], gates
        assert gates["coverage_ok"], gates          # >= 90% active anchors
        assert gates["dims_ok"], gates
        assert gates["frame_directed_ok"], gates
        assert PLACE_IDS_OK(pm)
        #: four separable slots + fixed dims on every Place
        for r in pm.readouts:
            assert r.dims == PM.READOUT_DIMS
            for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"):
                vec = r.channel(ch)
                assert len(vec) == PM.READOUT_DIMS[ch]
                assert all(math.isfinite(v) for v in vec)
        #: round-trip through dict AND json survives the real payload
        back = C.PlaceMap.from_dict(json.loads(json.dumps(pm.to_dict())))
        assert back == pm
        maps.append(pm)
    #: per-object Place-count variation <= +/-20% across FIT views
    assert PM.count_variation([len(m.places) for m in maps]) <= \
        PM.COUNT_VARIATION_MAX + 1e-12
    #: provenance keys stay coherent while M70 code is live
    #: (2026-12-18: + frontend_digest, Finding S)
    prov = D.provenance()
    assert sorted(prov) == ["flag_digest", "frontend_digest", "kernel_digest",
                            "m70_code_digest"]


def PLACE_IDS_OK(pm) -> bool:
    ids = pm.place_ids
    return len(set(ids)) == len(ids) and all(
        p.view_id == pm.view_id and p.object_id == pm.object_id for p in pm.places)
