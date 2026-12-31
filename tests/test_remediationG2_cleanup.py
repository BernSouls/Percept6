"""[Commit G2] cleanup pins: F31 geometry promotion aliases, F33 Di
Zenzo helper parity, F29 dead symbols gone, F32 normalize-once
equivalence.  Behaviour is bit-identical (hash-verified chart/cat1
PM+edges); these pins lock the public surface that replaced them."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import channels_placemap.continuity as CT
import channels_placemap.geometry as G
import channels_placemap.placemap_frame as PF


# ------------------------------------------------------------------ F31
def test_geometry_aliases_are_the_promoted_bodies():
    assert CT._wrap is G.wrap_angle
    assert CT._wrap_signed_pi is G.wrap_signed_pi
    assert CT._normed is G.normed_readouts
    assert PF._in_region is G.in_region


def test_wrap_semantics_preserved():
    assert G.wrap_angle(-0.5) == pytest.approx(2 * math.pi - 0.5)
    assert G.wrap_signed_pi(0.0, 3 * math.pi) == pytest.approx(-math.pi)
    assert G.wrap_signed_pi(1.0, 1.0 + 0.25) == pytest.approx(0.25)


def test_in_region_disk_semantics():
    pts = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    m = G.in_region(pts, (0.0, 0.0, 10.0))  # radius extent/2 = 5
    assert list(m) == [True, True, False]
    assert G.in_region(pts, None).all()
    with pytest.raises(ValueError):
        G.in_region(pts, (0.0, 0.0))


# ------------------------------------------------------------------ F33
def test_structure_tensor_stats_scalar_parity():
    for jxx, jyy, jxy in ((2.0, 1.0, 0.3), (1.0, 1.0, 0.0), (0.0, 0.0, 0.0),
                          (0.5, 2.5, -1.2), (3.0, 0.25, 0.0)):
        tr, disc, coh, ang = G.structure_tensor_stats(jxx, jyy, jxy)
        etr = jxx + jyy
        edisc = math.sqrt(max((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
        ecoh = float(min(max(edisc / etr, 0.0), 1.0)) if etr > 0 else 0.0
        eang = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
        assert (tr, disc, coh, ang) == (etr, edisc, ecoh, eang)


def test_structure_tensor_stats_array_parity():
    rng = np.random.default_rng(7)
    jxx = rng.random((9, 11)) + 0.1
    jyy = rng.random((9, 11)) + 0.1
    jxy = rng.normal(size=(9, 11))
    tr, disc, coh, ang = G.structure_tensor_stats(jxx, jyy, jxy)
    edisc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    np.testing.assert_array_equal(disc, edisc)
    np.testing.assert_array_equal(ang, 0.5 * np.arctan2(2.0 * jxy, jxx - jyy))
    assert np.all((coh >= 0.0) & (coh <= 1.0))


def test_pooled_tensor_uses_shared_tail():
    zx = np.zeros((20, 20))
    tang, coh, e = CT._pooled_tensor_coherence(
        np.ones((20, 20)), zx, zx, zx, zx, zx, 10.0, 10.0, 5.0)
    assert coh == 1.0 and e == pytest.approx(1.0)


# ------------------------------------------------------------------ F29
def test_dead_symbols_gone():
    import channels_placemap.placemap_v2_precompute as V
    assert not hasattr(V, "RADIAL_R_NORM_MAX")
    assert not hasattr(V, "GRID_MAX_NODES")
    assert not hasattr(V, "_luminance_snr_conf")
    assert ("contour", "axis") not in CT._FAMILY_AFFINITY
    # no kind maps to an "axis" family, so the entry was unreachable
    assert "axis" not in set(CT.KIND_FAMILY.values())


def test_coverage_fill_param_removed():
    import inspect
    import channels_placemap.placemap as PM
    assert "coverage_fill" not in inspect.signature(
        PM.build_place_map).parameters
    with pytest.raises(TypeError):
        PM.build_place_map("x.png", view_id="g2:0", object_id="g2",
                           coverage_fill=True)


# ------------------------------------------------------------------ F32
def test_normalize_once_matches_per_pair_scores(tmp_path):
    import cv2
    import channels_placemap.placemap as PM
    img = np.full((160, 160, 3), 120, np.uint8)
    yy, xx = np.mgrid[0:160, 0:160]
    img[:, :80] = ((((xx[:, :80] // 8) % 2) * 120 + 60).astype(np.uint8))[:, :, None]
    img[80:, 80:] = (220, 160, 90)
    p = str(tmp_path / "n.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pm_a = PM.build_place_map(p, view_id="a:0", object_id="a")
    pm_b = PM.build_place_map(p, view_id="b:0", object_id="b")
    za = {ch: CT._normed(pm_a.readouts, ch) for ch in CT.CHANNELS}
    zb = {ch: CT._normed(pm_b.readouts, ch) for ch in CT.CHANNELS}
    for i, j in ((0, 0), (3, 7), (10, 2)):
        s1 = CT.place_channel_scores(pm_a, i, pm_b, j)
        s2 = CT.place_channel_scores(pm_a, i, pm_b, j,
                                     normed_a=za, normed_b=zb)
        assert s1 == s2
    out = CT.cross_view_discrimination(pm_a, pm_b)
    assert out["n_sampled"] > 0 and "pass" in out
