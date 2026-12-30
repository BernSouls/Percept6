"""Build A2 synthetic checks: figure weight, Place stability, canonical frame.

These tests use the real placemap builder with a deterministic synthetic
ViewInput (RGB image + anchor/dense populations).  They are mask-free inside
the pipeline; the masks live only in the assertions.
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechanisms.fixed_features.frontend as frontend
import mechanisms.channels_placemap.placemap as PM
from mechanisms.channels_placemap.placemap_frame import figure_weight_map
from mechanisms.channels_placemap.placemap_v2_precompute import PLACE_MIN


def _synthetic_image(h: int = 96, w: int = 96):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - w / 2.0) / 26.0) ** 2 + ((yy - h / 2.0) / 30.0) ** 2 <= 1.0
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    tex = rng.normal(0.0, 10.0, (h, w, 3))
    base = np.array([70.0, 115.0, 185.0])[None, None, :] + tex
    img[mask] = np.clip(base[mask], 0, 255).astype(np.uint8)
    for cx, cy, rr in ((38, 38, 4), (58, 38, 4), (42, 58, 5),
                       (56, 58, 5), (48, 48, 3)):
        spot = (xx - cx) ** 2 + (yy - cy) ** 2 <= rr ** 2
        img[spot] = np.array([205, 75, 55], dtype=np.uint8)
    return img, mask


def _view(img: np.ndarray):
    h, w = img.shape[:2]
    anchors = {}
    sigs = {}
    u = 0
    for y in range(5, h - 4, 6):
        for x in range(5, w - 4, 6):
            anchors[u] = (float(x), float(y))
            cls = ("Corner" if (x + y) % 3 == 0 else
                   "Junction" if (x + y) % 3 == 1 else "Blob")
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            u += 1
    nodes = []
    rng = np.random.default_rng(11)
    for y in range(6, h - 4, 7):
        for x in range(6, w - 4, 7):
            nodes.append(types.SimpleNamespace(
                x=float(x), y=float(y),
                activity=float(0.4 + 0.6 * rng.random()),
                theta=float((x + 2.0 * y) % 180.0 * math.pi / 180.0),
                coh=float(0.3 + 0.5 * rng.random()),
                chroma=(float((x - y) % 180.0 * math.pi / 180.0), 0.7)))
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def _build(img: np.ndarray, **kw):
    return PM.build_place_map("unused.png", view_id="v:0", object_id="obj/1",
                              view_input=_view(img), **kw)


def _transform_view(view: frontend.ViewInput, *, rotate: bool,
                    img: np.ndarray):
    """Apply an exact coordinate transform to the fake view populations."""
    h, w = view.fields.image.shape[:2]
    if rotate:
        delta = -0.5 * math.pi

        def pt(x, y):
            return float(y), float(w - 1 - x)
    else:
        delta = 0.0

        def pt(x, y):
            return float(x), float(y)

    anchors = {u: pt(*p)
               for u, p in view.graph.subgraph.anchor_of_node.items()}
    nodes = []
    for n in view.fields.dense.nodes:
        nx, ny = pt(n.x, n.y)
        nodes.append(types.SimpleNamespace(
            x=nx, y=ny, activity=n.activity,
            theta=(n.theta + delta) % math.pi,
            coh=n.coh,
            chroma=(((n.chroma[0] + delta) % math.pi), n.chroma[1])))
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=view.graph.sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def _coords(pm, *, rotate=False, h=96, w=96):
    if not rotate:
        return np.asarray([p.anchor for p in pm.places], dtype=np.float64)
    #: inverse of base -> rotated (x, y) -> (y, w - 1 - x)
    return np.asarray([(w - 1 - p.anchor[1], p.anchor[0])
                       for p in pm.places], dtype=np.float64)


def test_a2_uniform_border_soft_figure_weight_prefers_object():
    img, mask = _synthetic_image()
    wmap, uniform = figure_weight_map(img)
    assert uniform is True
    assert float(wmap[mask].mean()) > 0.75
    # border pixels are the backdrop itself
    assert float(np.mean(wmap[0, :])) < 0.05
    pm = _build(img)
    support = pm.support_radius
    ys, xs = np.nonzero(mask)
    mask_pts = np.stack([xs, ys], axis=1).astype(np.float64)
    weighted = [p for p in pm.places if p.figure_weight > 0.5]
    assert weighted, "expected object-weighted Places"
    hit = 0
    for p in weighted:
        d = np.hypot(mask_pts[:, 0] - p.anchor[0],
                     mask_pts[:, 1] - p.anchor[1]).min()
        if d <= support + 1.0:
            hit += 1
    frac = hit / len(weighted)
    print("A2 figure overlap synthetic:", round(frac, 4),
          "weighted", len(weighted), "of", len(pm.places))
    assert frac >= 0.90
    # backdrop-only Places are down-weighted but never deleted
    assert len(pm.places) >= PLACE_MIN
    assert min(p.figure_weight for p in pm.places) < 0.5


def test_a2_cluttered_border_abstains_with_weight_one():
    img, _ = _synthetic_image()
    rng = np.random.default_rng(5)
    border = 6
    img[:border, :] = rng.integers(0, 256, (border, img.shape[1], 3),
                                   dtype=np.uint8)
    img[-border:, :] = rng.integers(0, 256, (border, img.shape[1], 3),
                                    dtype=np.uint8)
    img[:, :border] = rng.integers(0, 256, (img.shape[0], border, 3),
                                   dtype=np.uint8)
    img[:, -border:] = rng.integers(0, 256, (img.shape[0], border, 3),
                                    dtype=np.uint8)
    wmap, uniform = figure_weight_map(img)
    assert uniform is False
    assert np.allclose(wmap, 1.0)
    pm = _build(img)
    assert all(p.figure_weight == 1.0 for p in pm.places)


def test_a2_place_stability_under_rotation_and_brightness():
    img, _ = _synthetic_image()
    base_view = _view(img)
    base = PM.build_place_map("unused.png", view_id="v:0",
                              object_id="obj/1", view_input=base_view)
    base_xy = _coords(base)

    variants = []
    rot_img = np.ascontiguousarray(np.rot90(img, 1))
    rot_pm = PM.build_place_map(
        "unused.png", view_id="r:0", object_id="obj/1",
        view_input=_transform_view(base_view, rotate=True, img=rot_img))
    variants.append(("90deg", rot_pm, _coords(rot_pm, rotate=True)))
    dim_img = np.clip(img.astype(np.float64) * 0.7, 0, 255).astype(np.uint8)
    dim_pm = _build(dim_img)
    variants.append(("0.7x", dim_pm, _coords(dim_pm)))
    warm_img = np.clip(
        img.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
        0, 255).astype(np.uint8)
    warm_pm = _build(warm_img)
    variants.append(("warm", warm_pm, _coords(warm_pm)))

    for name, pm2, arr in variants:
        d, _ = cKDTree(arr).query(base_xy)
        frac = float(np.mean(d <= 2.0))
        print("A2 stability", name, "within2px", round(frac, 4),
              "median", round(float(np.median(d)), 3),
              "n", len(pm2.places), "of", len(base.places))
        if name in ("90deg", "0.7x"):
            assert frac >= 0.80, (name, frac)


def test_a2_real_pipeline_place_stability(tmp_path):
    """Real front-end pipeline stability (no fake ViewInput)."""
    from PIL import Image

    h = w = 32
    rng = np.random.default_rng(17)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = (xx - 15.5) ** 2 + (yy - 15.5) ** 2 <= 10.0 ** 2
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    tex = rng.normal(0.0, 8.0, (h, w, 3))
    base = np.array([70.0, 115.0, 185.0])[None, None, :] + tex
    img[mask] = np.clip(base[mask], 0, 255).astype(np.uint8)
    for cx, cy, rr in ((11, 11, 2), (21, 11, 2), (16, 21, 2)):
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= rr ** 2] = [205, 75, 55]

    outs = {}
    paths = {}
    paths["base"] = tmp_path / "base.png"
    Image.fromarray(img).save(paths["base"])
    rot = np.ascontiguousarray(np.rot90(img, 1))
    paths["90deg"] = tmp_path / "rot90.png"
    Image.fromarray(rot).save(paths["90deg"])
    dim = np.clip(img.astype(np.float64) * 0.7, 0, 255).astype(np.uint8)
    paths["0.7x"] = tmp_path / "dim07.png"
    Image.fromarray(dim).save(paths["0.7x"])
    warm = np.clip(img.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                   0, 255).astype(np.uint8)
    paths["warm"] = tmp_path / "warm.png"
    Image.fromarray(warm).save(paths["warm"])
    for name, path in paths.items():
        outs[name] = PM.build_place_map(str(path), view_id="real:" + name,
                                        object_id="obj/real", view_input=None)
    base_pm = outs["base"]
    base_xy = np.asarray([p.anchor for p in base_pm.places], dtype=np.float64)
    assert len(base_xy) >= 20
    for name, arr in (
        ("90deg", np.asarray([(w - 1 - p.anchor[1], p.anchor[0])
                              for p in outs["90deg"].places], dtype=np.float64)),
        ("0.7x", np.asarray([p.anchor for p in outs["0.7x"].places], dtype=np.float64)),
        ("warm", np.asarray([p.anchor for p in outs["warm"].places], dtype=np.float64)),
    ):
        d, _ = cKDTree(arr).query(base_xy)
        frac = float(np.mean(d <= 2.0))
        print("A2 REAL stability", name, "within2px", round(frac, 4),
              "median", round(float(np.median(d)), 3),
              "n", len(arr), "of", len(base_xy))
        if name in ("90deg", "0.7x"):
            assert frac >= 0.80, (name, frac)


def test_a2_canonical_frame_surface_and_colour_invariant_to_90deg():
    img, _ = _synthetic_image()
    base_view = _view(img)
    base = PM.build_place_map("unused.png", view_id="v:0",
                              object_id="obj/1", view_input=base_view)
    rot_img = np.ascontiguousarray(np.rot90(img, 1))
    rot_view = _transform_view(base_view, rotate=True, img=rot_img)
    rot = PM.build_place_map("unused.png", view_id="r:0",
                             object_id="obj/1", view_input=rot_view)
    # transformed base anchors in the rotated image coordinates
    base_xy = np.asarray([(p.anchor[1], img.shape[0] - 1 - p.anchor[0])
                          for p in base.places], dtype=np.float64)
    rot_xy = np.asarray([p.anchor for p in rot.places], dtype=np.float64)
    tree = cKDTree(rot_xy)
    dist, idx = tree.query(base_xy)
    reads_b = {r.place_id: r for r in base.readouts}
    reads_r = {r.place_id: r for r in rot.readouts}
    compared = 0
    surf_err = []
    col_err = []
    for k, (p, d) in enumerate(zip(base.places, dist)):
        if d > 0.5:
            continue
        q = rot.places[int(idx[k])]
        rb = reads_b[p.place_id]
        rr = reads_r[q.place_id]
        sb = np.asarray(rb.surface[28:30], dtype=np.float64)
        sr = np.asarray(rr.surface[28:30], dtype=np.float64)
        cb = np.asarray(rb.colour[48:50], dtype=np.float64)
        cr = np.asarray(rr.colour[48:50], dtype=np.float64)
        surf_err.append(float(np.abs(sb - sr).max()))
        col_err.append(float(np.abs(cb - cr).max()))
        compared += 1
    assert compared >= 20
    print("A2 canonical 90deg compared", compared,
          "surface max", max(surf_err), "colour max", max(col_err))
    assert max(surf_err) <= 1e-3
    assert max(col_err) <= 1e-3
