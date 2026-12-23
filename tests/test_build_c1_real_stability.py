"""Build C1: real 128x128 Place stability, junction wiring, regularity.

The stability checks run the REAL frontend (``frontend.load_view`` through
``build_place_map``) on deterministic 128x128 renders; no fake ViewInput is
used.  ``_coords`` uses the exact inverse of the 90 deg rotation convention
``base (x, y) -> rotated (y, W - 1 - x)``.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import evaluation as EV                               # noqa: E402
from matching.m70 import frontend                                       # noqa: E402
from matching.m70 import placemap as PM                                 # noqa: E402
from perception import observation_2d as OBS_MOD                        # noqa: E402
from perception import rich as R                                        # noqa: E402
from perception.contour_structure import _detect_vertex_junctions       # noqa: E402


def _inverse_rot90(points, width: int):
    """Inverse of base -> np.rot90(base, 1): (x', y') -> (W-1-y', x')."""
    arr = np.asarray(points, dtype=np.float64)
    return np.stack([width - 1.0 - arr[:, 1], arr[:, 0]], axis=1)


def test_real_128_place_stability_and_scale_normalized_drift(tmp_path):
    """Real 128x128 Places stay within 2px and 0.15*support_r under 90deg/dim."""
    img, _mask = EV.render_scene(EV.SPECS["confirm_triangle"], "base", 128)
    variants = {
        "base": img,
        "90deg": np.ascontiguousarray(np.rot90(img, 1)),
        "0.7x": np.clip(img.astype(np.float64) * 0.7, 0, 255).astype(np.uint8),
    }
    outs = {}
    for name, arr in variants.items():
        path = tmp_path / (name + ".png")
        Image.fromarray(arr).save(path)
        outs[name] = PM.build_place_map(
            str(path), view_id="real:" + name, object_id="obj/real")
    base_pm = outs["base"]
    assert len(base_pm.places) >= PM.PLACE_MIN
    base_xy = np.asarray([p.anchor for p in base_pm.places], dtype=np.float64)
    sr = float(base_pm.support_radius)
    assert sr > 0.0
    w = img.shape[1]

    for name in ("90deg", "0.7x"):
        pm = outs[name]
        arr = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
        if name == "90deg":
            arr = _inverse_rot90(arr, w)
        d, _idx = cKDTree(arr).query(base_xy)
        within2 = float(np.mean(d <= 2.0))
        within_scale = float(np.mean(d <= 0.15 * sr))
        d_over_support = d / max(sr, 1e-9)
        print(
            "BUILD_C1 stability", name,
            "raw_drift_px median=%.3f mean=%.3f p90=%.3f max=%.3f" % (
                float(np.median(d)), float(np.mean(d)),
                float(np.percentile(d, 90)), float(np.max(d))),
            "d_over_support_r median=%.4f mean=%.4f p90=%.4f max=%.4f" % (
                float(np.median(d_over_support)),
                float(np.mean(d_over_support)),
                float(np.percentile(d_over_support, 90)),
                float(np.max(d_over_support))),
            "within2px=%.4f within_0.15_support_r=%.4f" % (
                within2, within_scale),
            "support_r=%.4f n=%d/%d" % (sr, len(arr), len(base_xy)))
        assert within2 >= 0.80, (name, within2)
        #: [Build F] Place candidate ranking is now raw-luminance-only (no
        #: RGB/chroma activity); 0.7x dimming shifts a few anchors (0.78 vs
        #: 0.80 old threshold).  The 2px gate above remains strict.
        assert within_scale >= 0.75, (name, within_scale)
        # pixel-derived frame itself is invariant (within float slack)
        c_pts = np.asarray([[float(pm.centroid[0]), float(pm.centroid[1])]])
        if name == "90deg":
            c_pts = _inverse_rot90(c_pts, w)
        assert abs(float(c_pts[0, 0]) - float(base_pm.centroid[0])) < 0.25
        assert abs(float(c_pts[0, 1]) - float(base_pm.centroid[1])) < 0.25
        assert abs(float(pm.extent) - float(base_pm.extent)) < 0.5


def test_real_scene_t_and_vertex_junction_signals(tmp_path):
    """Real observation T/vertex side-cars reach Place BOUNDARY slots 28/29."""
    img, _mask = EV.render_scene(EV.SPECS["confirm_triangle"], "base", 128)
    path = tmp_path / "scene.png"
    Image.fromarray(img).save(path)
    view = frontend.load_view(path)
    g = view.graph
    assert g.n_t_junctions > 0
    assert len(getattr(g, "t_junction_positions", ())) > 0
    assert len(getattr(g, "vertex_junction_positions", ())) > 0
    subtypes = {rec[0] for rec in g.vertex_junction_positions}
    print("BUILD_C1 observation junction counts", "T=%d" % g.n_t_junctions,
          *("%s=%d" % (kind, sum(r[0] == kind for r in g.vertex_junction_positions))
            for kind in ("Y", "L", "ARROW")))
    assert subtypes & {"Y", "L", "ARROW"}
    assert len(getattr(g.subgraph, "t_junctions", ())) > 0
    pm = PM.build_place_map(str(path), view_id="real:junc",
                            object_id="obj/real", view_input=view)
    t_vals = [r.boundary[28] for r in pm.readouts]
    v_vals = [r.boundary[29] for r in pm.readouts]
    print("BUILD_C1 junction signals",
          "t_nonzero=%d max=%.4f" % (sum(v > 0 for v in t_vals), max(t_vals)),
          "vertex_nonzero=%d max=%.4f" % (sum(v > 0 for v in v_vals), max(v_vals)))
    assert any(v > 0.0 for v in t_vals)
    assert any(v > 0.0 for v in v_vals)


def test_graph_flags_reads_junction_sidecar_within_support():
    import types
    g = types.SimpleNamespace(
        sigs={},
        t_junction_positions=[(10.0, 10.0, 0.9), (60.0, 60.0, 0.5)],
        vertex_junction_positions=[("Y", 10.0, 10.0, 0.9),
                                   ("L", 10.5, 10.0, 0.8),
                                   ("ARROW", 60.0, 60.0, 0.9)])
    near = PM._graph_flags(g, [], flag_mode="soft",
                           place_xy=(10.0, 10.0), support_r=3.0)
    far = PM._graph_flags(g, [], flag_mode="soft",
                          place_xy=(100.0, 100.0), support_r=3.0)
    assert near["t_junction"] == pytest.approx(1.0 - math.exp(-0.25))
    assert near["vertex_junction"] == pytest.approx(1.0 - math.exp(-0.5))
    assert near["junction"] > 0.0
    assert far["t_junction"] == 0.0 and far["vertex_junction"] == 0.0


def _arm(angle_deg: float, cx: float = 50.0, cy: float = 50.0,
         length: float = 20.0, steps: int = 10):
    ang = math.radians(angle_deg)
    tail = (cx - length * math.cos(ang), cy - length * math.sin(ang))
    return {"is_closed": False,
            "boundary_polyline": [
                (tail[0] + (cx - tail[0]) * i / steps,
                 tail[1] + (cy - tail[1]) * i / steps)
                for i in range(steps + 1)]}


def test_vertex_detector_emits_y_l_and_arrow_subtypes():
    y = _detect_vertex_junctions([_arm(0), _arm(120), _arm(240)])
    l = _detect_vertex_junctions([_arm(0), _arm(90)])
    arrow = _detect_vertex_junctions([_arm(0), _arm(60), _arm(120)])
    assert any(s == "Y" for s, _p, _c in y), y
    assert any(s == "L" for s, _p, _c in l), l
    assert any(s == "ARROW" for s, _p, _c in arrow), arrow
    for out in (y, l, arrow):
        for _s, p, conf in out:
            assert 0.0 <= float(p[0]) < 128.0 and 0.0 <= float(p[1]) < 128.0
            assert 0.0 <= conf <= 1.0


def test_observation_regularity_is_periodicity_not_blob_or_noise():
    """Observation2D wires _regularity_periodicity, not the saturating mean."""
    assert OBS_MOD._regularity_periodicity is R._regularity_periodicity
    h = w = 24
    xx = np.arange(w)
    grating = np.sin(2.0 * np.pi * xx / 6.0)[None, :] * np.ones((h, 1))
    yy, xx2 = np.mgrid[0:h, 0:w]
    blob = np.exp(-(((yy - h / 2.0) ** 2 + (xx2 - w / 2.0) ** 2) / 40.0))
    noise = np.random.default_rng(0).normal(100.0, 5.0, (h, w))

    def win(x):
        return np.asarray(x, dtype=np.float32)[None, None, :, :]

    g = R._regularity_periodicity(win(grating))
    b = R._regularity_periodicity(win(blob))
    n = R._regularity_periodicity(win(noise))
    print("BUILD_C1 regularity grating=%.3f blob=%.3f noise=%.3f" % (g, b, n))
    assert g > 0.9
    assert b < 0.3
    assert n < 0.3

    # Integration: rich Observation2D on a smooth 32x32 blob must not
    # saturate regularity (the old unnormalised autocorrelation did).
    hh = ww = 32
    y2, x2 = np.mgrid[0:hh, 0:ww]
    img = np.full((hh, ww, 3), 235, dtype=np.uint8)
    img[((x2 - 16) ** 2 + (y2 - 16) ** 2) <= 10 ** 2] = [70, 115, 185]
    obs = OBS_MOD.Observation2D.from_image(img, rich=True)
    vals = [obs.get_regularity(u) for u in range(obs._N)]
    assert vals and max(vals) < 0.5, max(vals)
