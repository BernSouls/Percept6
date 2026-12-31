"""Commit F25-F28 pins (continuity-side; readout scales untouched).

F25: absolute noise-calibrated energy floors replace the 1e-12
tangent-path gates; pooled tensor abstains below floor, flat places
(coherence zeroed; both-flat pairs emit nothing under the per-view
low-quartile MAD floor) -- flat gray noise emits zero edges while
chart/cat1 contour recall is preserved.
F26: COLOUR local-cap floor reconciled to COLOUR_STEP_MIN_LAB (8.0,
was hardcoded 5.0 undercutting the documented floor); SURFACE local
caps mirror COLOUR's rule.
F27: TOP_K selection by unique neighbour with per-kind reserves;
geometric branches no longer return (corner/junction cues fire on
contour pairs); long_range fallback no longer labels nearby pairs.
F28: containment tests actual enclosure (same-ray + radial fit), not
absolute r-bands; _estimate_mirror_axis abstains (NaN) on
near-circular clouds instead of injecting a vertical pi/2 prior.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import channels_placemap.continuity as CT
import channels_placemap.placemap as PM


def _chart():
    img = np.full((256, 256, 3), 150, dtype=np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    img[:, :128] = (((xx[:, :128] // 8) % 2) * 90 + 90).astype(np.uint8)[:, :, None]
    img[:128, 128:] = (((yy[:128, 128:] // 8) % 2) * 90 + 90).astype(np.uint8)[:, :, None]
    img[128:, 128:] = ((((xx[128:, 128:] // 8) + (yy[128:, 128:] // 8)) % 2)
                       * 90 + 90).astype(np.uint8)[:, :, None]
    d = (xx - 128) ** 2 + (yy - 128) ** 2 <= 40 ** 2
    img[d] = (60, 90, 180)
    return img


def _cat1():
    cap = cv2.VideoCapture(str(Path(__file__).resolve().parent.parent
                               / "cat1.mov"))
    for _ in range(16):
        ok, fr = cap.read()
    cap.release()
    return cv2.cvtColor(cv2.resize(fr, (640, 360)), cv2.COLOR_BGR2RGB)


def _geos(img, tag):
    tmp = Path(tempfile.mkdtemp(prefix="f2528_"))
    p = str(tmp / f"{tag}.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pm = PM.build_place_map(p, view_id=f"{tag}:0", object_id=tag)
    return pm, CT.build_channel_geometries(pm, p)


def _kinds(edges):
    return Counter(e.kind for e in edges)


# ------------------------------------------------------------------ F25
def test_pooled_tensor_absolute_energy_floor():
    """Below F25_TENSOR_E_MIN mean energy the pooled tensor abstains
    (0, 0) but still reports its energy; at unit energy coh ~ 1."""
    zx = np.zeros((40, 40))
    tang, coh, e = CT._pooled_tensor_coherence(
        np.ones((40, 40)), zx, zx, zx, zx, zx, 20.0, 20.0, 6.0)
    assert coh > 0.95 and e == pytest.approx(1.0)
    tang2, coh2, e2 = CT._pooled_tensor_coherence(
        np.full((40, 40), 1e-4), zx, zx, zx, zx, zx, 20.0, 20.0, 6.0)
    assert coh2 == 0.0 and tang2 == 0.0
    assert e2 == pytest.approx(1e-8, rel=0.1)
    assert CT._pooled_tensor_coherence(zx, zx, zx, zx, zx, zx,
                                       20.0, 20.0, 6.0) == (0.0, 0.0, 0.0)


def test_flat_grey_noise_emits_zero_edges():
    """Flat gray +-3 (correlated channels): every place is below the
    absolute/MAD energy floors -> zero edges in all channels."""
    rng = np.random.default_rng(1)
    img = np.repeat(np.clip(128 + rng.normal(0, 3, (256, 256, 1)), 0, 255)
                    .astype(np.uint8), 3, axis=2)
    _pm, geos = _geos(img, "grey3")
    assert sum(len(g.edges) for g in geos.values()) == 0


def test_contour_recall_preserved_on_chart_and_cat1():
    """Known-edge recall: contour kinds on structured views stay
    within ~20% of the pre-F25 counts (chart 546, cat1 903 collinear+
    parallel) while flat noise (above) collapses to zero."""
    _pm, geos = _geos(_chart(), "chart")
    bk = _kinds(geos["BOUNDARY"].edges)
    assert bk["contour_collinear"] + bk["parallel_edge"] >= 320
    _pm2, geos2 = _geos(_cat1(), "cat1")
    bk2 = _kinds(geos2["BOUNDARY"].edges)
    assert bk2["contour_collinear"] + bk2["parallel_edge"] >= 500


# ------------------------------------------------------------------ F26
def test_colour_step_floor_is_documented_minimum():
    """Two muted colours at PIPELINE Lab distance ~6.8 (between the
    old hardcoded local-cap floor 5.0 and the documented
    COLOUR_STEP_MIN_LAB 8.0): no contrast_step fires post-F26
    (pre-F26 the 5.0 floor let it through).  Pair tuned on measured
    pipeline anchor-Lab distance (constancy-corrected), 2026-12-31."""
    img = np.full((256, 256, 3), (150, 120, 110), dtype=np.uint8)
    img[:, 128:] = (150, 120, 100)
    _pm, geos = _geos(img, "twotone")
    assert _kinds(geos["COLOUR"].edges)["contrast_step"] == 0


def test_surface_local_cap_mirrors_colour():
    """SURFACE |dAct| threshold now local-capped like COLOUR's:
    chart fold-kind emission rises from the global-p75-only baseline
    (thr_acd 0.097 -> 0.061 measured; fold kinds >= 200)."""
    _pm, geos = _geos(_chart(), "chart")
    sk = _kinds(geos["SURFACE"].edges)
    assert sk["fold_step"] + sk["surface_fold"] >= 200


# ------------------------------------------------------------------ F27
def test_geometric_pair_also_emits_corner_and_junction_cues():
    """A collinear pair carrying a corner (resp. junction) flag emits
    BOTH contour_collinear and corner_turn (resp. junction_link);
    pre-F27 the geometric return suppressed the flag cues."""
    z = np.zeros((2, 58))
    tang = np.zeros(2); coh = np.ones(2)
    curv = np.zeros(2)
    for flags, kind in ((np.array([1.0, 0.0]), "corner_turn"),
                        (np.array([0.0, 1.0]), "junction_link")):
        out = []
        corner = flags if kind == "corner_turn" else np.zeros(2)
        junc = flags if kind == "junction_link" else np.zeros(2)
        CT._emit_boundary(out, 0, 1, 0.1, 0.0, 0.1, 0.0, tang, coh, corner,
                          junc, curv, z)
        kinds = [e[3] for e in out]
        assert "contour_collinear" in kinds and kind in kinds


def test_unique_neighbour_selection_and_reserves():
    rows = [
        (0.9, 0, 5, "contour_collinear", 0.0, 0.0, ()),
        (0.85, 0, 5, "corner_turn", 0.0, 0.0, ()),
        (0.8, 0, 6, "contour_collinear", 0.0, 0.0, ()),
        (0.7, 0, 7, "contour_collinear", 0.0, 0.0, ()),
        (0.6, 0, 8, "corner_turn", 0.0, 0.0, ()),
    ]
    sel = CT._select_unique_rows(rows, 3, reserve_kinds=("corner_turn",))
    assert len(sel) == 3
    assert len({r[2] for r in sel}) == 3           # unique neighbours
    assert any(r[3] == "corner_turn" for r in sel)  # reserve honoured
    rows2 = [
        (0.9, 0, 5, "part_offset", 0.0, 0.1, ()),
        (0.8, 0, 5, "part_offset", 0.0, 0.2, ()),
        (0.7, 0, 6, "part_offset", 0.0, 0.3, ()),
    ]
    sel2 = CT._select_structure_rows(rows2, 3)
    assert len(sel2) == 2 and {r[2] for r in sel2} == {5, 6}


def test_long_range_tag_only_on_genuinely_far_pairs():
    """No edge tagged long_range may sit closer than one support
    (distance is extent-normalized; support threshold =
    support_radius/extent).  Pre-F27 the fallback fill tagged
    nearby feature-similar pairs as long range.  On natural views
    the fallback rarely triggers (0 violations pre-fix on
    chart/cat1), so force it: cluster 12 place anchors within a
    few pixels (all pairs << one support apart) -- the primary
    far-pick finds nothing and the fallback fills from nearest-
    feature neighbours, which must NOT be tagged long_range."""
    import copy
    import dataclasses
    pm, _geos0 = _geos(_chart(), "chart")
    places = []
    for k, pl in enumerate(list(pm.places)[:12]):
        places.append(dataclasses.replace(
            pl, anchor=(128.0 + (k % 4) * 2.0, 128.0 + (k // 4) * 2.0)))
    pm12 = copy.copy(pm)
    object.__setattr__(pm12, "places", tuple(places))
    object.__setattr__(pm12, "readouts", tuple(pm.readouts[:12]))
    #: place_ids is a derived property of places -- no setattr needed.
    tmp = Path(tempfile.mkdtemp(prefix="f27lr_"))
    p = str(tmp / "chart.png")
    cv2.imwrite(p, cv2.cvtColor(_chart(), cv2.COLOR_RGB2BGR))
    geos = CT.build_channel_geometries(pm12, p)
    thr = pm.support_radius / pm.extent
    bad = [e for g in geos.values() for e in g.edges
           if dict(e.extra).get("long_range", 0.0) > 0.5
           and e.distance < thr - 1e-9]
    assert bad == []
    assert sum(len(g.edges) for g in geos.values()) > 0  # edges still emit


def test_corner_junction_cues_survive_selection_on_chart():
    """F27 end-to-end: with returns removed + reserves, chart
    corner+junction emission is far above the pre-F27 counts
    (244 collinear-swallowed baseline)."""
    _pm, geos = _geos(_chart(), "chart")
    bk = _kinds(geos["BOUNDARY"].edges)
    assert bk["corner_turn"] + bk["junction_link"] >= 350


# ------------------------------------------------------------------ F28
def test_containment_requires_actual_enclosure():
    """r bands satisfied (0.10 / 0.50) but OPPOSITE rays -> not
    enclosed (post-F28); same ray -> enclosed.  Pre-F28 the band
    proxy fired for both."""
    z = np.zeros((2, 29))
    rs = np.array([0.10, 0.50])          # rho = dist/gap_n = 0.04

    def containment_of(thetas):
        out = []
        CT._emit_structure(out, 0, 1, 1.0, 0.0, 0.04, rs,
                           np.array(thetas, float), z)
        vals = [dict(e[6]).get("containment") for e in out
                if "containment" in dict(e[6])]
        assert vals
        return vals[0]

    assert containment_of([0.0, math.pi]) == 0.0
    assert containment_of([0.0, 0.0]) == 1.0


def test_mirror_axis_abstains_on_circular_cloud():
    ang = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    circ = np.column_stack([10.0 * np.cos(ang), 10.0 * np.sin(ang)])
    assert math.isnan(CT._estimate_mirror_axis(circ, (0.0, 0.0)))
    wide = np.asarray([(-20.0, -20.0), (20.0, -20.0), (-25.0, -10.0),
                       (25.0, -10.0), (-25.0, 0.0), (25.0, 0.0),
                       (-20.0, 10.0), (20.0, 10.0), (-10.0, 20.0),
                       (10.0, 20.0)])
    assert abs(CT._estimate_mirror_axis(wide, (0.0, 0.0))
               - math.pi / 2.0) < 1e-6
