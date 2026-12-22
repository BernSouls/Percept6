"""Build B3: clean evaluation runner + plain patch-matching BAG baseline.

One runner, one clean measurement, no multi-arm sweeps.

* ETH-80 is used when a real dataset directory is reachable.
* Otherwise an explicit >=128x128 multi-object, multi-view synthetic benchmark
  is generated from RGB images; generated object masks are kept ONLY for
  evaluation-side checks and are never passed to perception/matching.

Fit and confirm are object-level disjoint: variable-similarity and motif
weights are fitted on fit-split objects only; confirm objects are first read
inside :func:`evaluate_confirm`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from matching.m70 import CHANNELS
from matching.m70 import contracts as CT
from matching.m70 import continuity as CON
from matching.m70 import correspondence as COR
from matching.m70 import frontend
from matching.m70 import motifs as MO
from matching.m70 import placemap as PM
from matching.m70 import query_weighting as QW
from matching.m70 import retrieval as RT
from matching.m70 import variable_similarity as VS

SIZE = 128
FIT_OBJECTS = ("fit_ellipse", "fit_oval", "fit_square", "fit_triangle",
               "fit_cross", "fit_tall")
CONFIRM_OBJECTS = ("confirm_triangle", "confirm_cross")
SPECS: Dict[str, dict] = {
    "fit_ellipse": dict(shape="ellipse", base=(62, 104, 188), spot=(214, 76, 48),
                        nspots=4, amp=15.0, phase=0.2, seed=11),
    "fit_oval": dict(shape="ellipse", base=(188, 112, 56), spot=(50, 190, 210),
                     nspots=3, amp=12.0, phase=1.1, seed=12),
    "fit_square": dict(shape="square", base=(70, 156, 82), spot=(232, 206, 62),
                       nspots=5, amp=18.0, phase=0.7, seed=13),
    "fit_triangle": dict(shape="triangle", base=(128, 76, 172), spot=(235, 236, 240),
                         nspots=3, amp=14.0, phase=1.8, seed=14),
    "fit_cross": dict(shape="cross", base=(44, 148, 156), spot=(204, 70, 176),
                      nspots=4, amp=16.0, phase=0.4, seed=15),
    "fit_tall": dict(shape="square", base=(132, 90, 42), spot=(60, 120, 220),
                     nspots=4, amp=13.0, phase=2.2, seed=16, aspect=1.4),
    "confirm_triangle": dict(shape="triangle", base=(178, 62, 72),
                             spot=(236, 212, 84), nspots=3, amp=15.0,
                             phase=1.4, seed=21),
    "confirm_cross": dict(shape="cross", base=(52, 88, 164),
                          spot=(232, 228, 228), nspots=5, amp=17.0,
                          phase=0.9, seed=22),
}

ETH80_ENV = "ETH80_PATH"
ETH80_CANDIDATES = (
    "ETH-80-master", "../ETH-80-master", "../ETH-80-master.gitlink.bak",
    "data/ETH-80", "datasets/ETH-80", "../datasets/ETH-80",
)


def find_eth80() -> Optional[Path]:
    """Return a real ETH-80 directory if reachable, else None."""
    vals = [os.environ.get(ETH80_ENV)] + list(ETH80_CANDIDATES)
    for v in vals:
        if not v:
            continue
        p = Path(v)
        if p.is_dir() and any(p.rglob("*.png")):
            return p
    return None


# --------------------------------------------------------------- synthetic
def _shape_mask(spec: dict, size: int) -> np.ndarray:
    h = w = int(size)
    yy, xx = np.mgrid[0:h, 0:w]
    cx = cy = (size - 1) / 2.0
    r = 0.39 * size
    shape = spec["shape"]
    ax = r * (1.0 if spec.get("aspect") is None else 1.0)
    ay = r * (1.0 / float(spec.get("aspect", 1.0)))
    if shape == "ellipse":
        return (((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2) <= 1.0
    if shape == "square":
        return (np.abs(xx - cx) <= ax * 0.82) & (np.abs(yy - cy) <= ay * 0.82)
    if shape == "triangle":
        top = cy - ay
        bot = cy + ay
        half = ax * 0.95
        return ((yy >= top) & (yy <= bot)
                & (np.abs(xx - cx) <= (yy - top) / (bot - top) * half))
    if shape == "cross":
        return (((np.abs(xx - cx) <= ax * 0.34) & (np.abs(yy - cy) <= ay))
                | ((np.abs(yy - cy) <= ay * 0.34) & (np.abs(xx - cx) <= ax)))
    raise ValueError(shape)


def render_scene(spec: dict, variant: str = "base", size: int = SIZE,
                 clutter: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Render a 128x128 RGB object image + evaluation-only mask."""
    h = w = int(size)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = _shape_mask(spec, size)
    rng = np.random.default_rng(int(spec["seed"]))
    background = np.full((h, w, 3), 236.0, dtype=np.float64)
    if clutter or variant == "clutter":
        background += rng.normal(0.0, 10.0, (h, w, 3))
        for k in range(12):
            gx, gy = rng.integers(2, w - 2), rng.integers(2, h - 2)
            sx, sy = rng.integers(3, 8), rng.integers(3, 8)
            col = rng.integers(35, 225, 3).astype(np.float64)
            background[max(0, gy - sy):min(h, gy + sy),
                       max(0, gx - sx):min(w, gx + sx)] = col
    tex = spec["amp"] * (np.sin(0.32 * xx + 0.23 * yy + spec["phase"])
                         * np.cos(0.27 * yy - 0.18 * xx + spec["phase"]))
    base = np.asarray(spec["base"], dtype=np.float64)[None, None, :]
    img = background.copy()
    img[mask] = base + tex[mask][:, None] * 0.7
    # deterministic internal spots tied to the object geometry
    srng = np.random.default_rng(int(spec["seed"]) * 97 + 5)
    ys, xs = np.nonzero(mask)
    for k in range(int(spec["nspots"])):
        pick = int(srng.integers(0, len(xs)))
        px, py = float(xs[pick]), float(ys[pick])
        rr = max(2.0, 0.055 * size)
        spot = ((xx - px) ** 2 + (yy - py) ** 2) <= rr * rr
        img[spot & mask] = np.asarray(spec["spot"], dtype=np.float64)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if variant == "rot90":
        img = np.ascontiguousarray(np.rot90(img, 1))
    elif variant == "dim07":
        img = np.clip(img.astype(np.float64) * 0.7, 0, 255).astype(np.uint8)
    elif variant == "warm":
        img = np.clip(img.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                      0, 255).astype(np.uint8)
    return img, mask


def _fake_view(img: np.ndarray, *, rot90: bool = False,
               base_view: Optional[frontend.ViewInput] = None
               ) -> frontend.ViewInput:
    """Deterministic mask-free ViewInput driven by the generated image."""
    import types
    h, w = img.shape[:2]
    gray = img.astype(np.float64).mean(axis=2)
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)

    def pt(x: float, y: float) -> Tuple[float, float]:
        if rot90:
            return float(y), float(w - 1 - x)
        return float(x), float(y)

    if base_view is not None:
        anchors = {u: pt(*p)
                   for u, p in base_view.graph.subgraph.anchor_of_node.items()}
        nodes = []
        for n in base_view.fields.dense.nodes:
            nx, ny = pt(n.x, n.y)
            nodes.append(types.SimpleNamespace(
                x=nx, y=ny, activity=n.activity,
                theta=(n.theta + (-0.5 * math.pi if rot90 else 0.0)) % math.pi,
                coh=n.coh,
                chroma=(((n.chroma[0] + (-0.5 * math.pi if rot90 else 0.0))
                         % math.pi), n.chroma[1])))
        field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
        graph = types.SimpleNamespace(
            subgraph=types.SimpleNamespace(anchor_of_node=anchors),
            sigs=base_view.graph.sigs, node_positions={})
        return frontend.ViewInput(frontend.ViewFields(img, field), graph)

    anchors = {}
    sigs = {}
    u = 0
    step = 8
    for y in range(4, h - 3, step):
        for x in range(4, w - 3, step):
            anchors[u] = (float(x), float(y))
            cls = ("Corner" if (x + y) % 3 == 0 else
                   "Junction" if (x + y) % 3 == 1 else "Blob")
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            u += 1
    nodes = []
    for y in range(4, h - 3, step):
        for x in range(4, w - 3, step):
            ix, iy = int(min(max(x, 0), w - 1)), int(min(max(y, 0), h - 1))
            iy0, iy1 = max(0, iy - 2), min(h, iy + 3)
            ix0, ix1 = max(0, ix - 2), min(w, ix + 3)
            act = float(mag[iy0:iy1, ix0:ix1].mean() / 30.0)
            theta = float((math.atan2(gy[iy, ix], gx[iy, ix]) + math.pi)
                          % math.pi)
            chroma = float(np.std(img[iy0:iy1, ix0:ix1].astype(np.float64)) / 80.0)
            nodes.append(types.SimpleNamespace(
                x=float(x), y=float(y),
                activity=float(np.clip(0.2 + act, 0.0, 1.5)),
                theta=theta, coh=float(np.clip(0.2 + act, 0.0, 1.0)),
                chroma=((ix * 0.11 + iy * 0.07) % math.pi,
                        float(np.clip(chroma, 0.0, 1.0)))))
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def build_synthetic_views(root: Path, *, size: int = SIZE) -> dict:
    """Build fit/confirm view graphs from generated >=128px images."""
    views = {"fit": {}, "confirm": {}}
    masks = {"fit": {}, "confirm": {}}
    for split, names in (("fit", FIT_OBJECTS), ("confirm", CONFIRM_OBJECTS)):
        for oid in names:
            spec = SPECS[oid]
            base_img, base_mask = render_scene(spec, "base", size)
            base_fake = _fake_view(base_img)
            masks[split][oid] = {}
            views[split][oid] = {}
            variants = (("base", "base", False), ("rot90", "rot90", False),
                        ("warm", "warm", False), ("clutter", "clutter", True))
            for vname, kind, clutter in variants:
                if split == "fit" and vname == "clutter":
                    continue
                img, mask = render_scene(spec, kind, size, clutter=clutter)
                path = root / f"{oid}_{vname}.png"
                Image.fromarray(img).save(path)
                fake = (_fake_view(img, rot90=True, base_view=base_fake)
                        if vname == "rot90" else _fake_view(img, base_view=base_fake))
                pm = PM.build_place_map(str(path), view_id=f"{oid}:{vname}",
                                        object_id=f"obj/{oid}",
                                        view_input=fake, target=PM.PLACE_MIN)
                geoms = CON.build_channel_geometries(
                    pm, str(path), edge_graph_mode="hybrid",
                    view_fields=fake.fields)
                from matching.m70.recognition import ViewGraph
                views[split][oid][vname] = ViewGraph(pm, geoms)
                masks[split][oid][vname] = mask
    return {"views": views, "masks": masks, "size": int(size)}


# ------------------------------------------------------------ BAG & helpers
def bag_score(query_pm: PM.PlaceMap, cand_pm: PM.PlaceMap,
              keep_channels: Optional[Sequence[str]] = None) -> float:
    """Plain patch-matching baseline: bag-of-Places chamfer similarity."""
    fa = RT.place_features(query_pm)
    fb = RT.place_features(cand_pm)
    kq = RT.PRE_GATE_KQ
    q = fa[:int(kq)] if kq is not None and len(fa) > int(kq) else fa
    c = fb
    slices = []
    off = 0
    for ch in CHANNELS:
        dim = int(CT.READOUT_DIMS[ch])
        if keep_channels is None or ch in keep_channels:
            slices.append((off, off + dim, dim))
        off += dim
    if not slices:
        return 0.0
    diff2 = (q[:, None, :] - c[None, :, :]) ** 2
    sim = np.zeros(diff2.shape[:2], dtype=np.float64)
    for s, e, dim in slices:
        sim += np.exp(-diff2[:, :, s:e] * float(dim)).mean(axis=2)
    sim /= float(len(slices))
    return float(sim.max(axis=1).mean())


def _channel_subset_self(query_pm: PM.PlaceMap, keep: Sequence[str]
                         ) -> QW.QuerySelfWeights:
    q = QW.query_self_weights(query_pm, None)
    cw = {ch: (1.0 if ch in keep else 0.0) for ch in CHANNELS}
    return replace(q, channel_weights=cw)


def _feature_row(scores: dict) -> np.ndarray:
    fm = scores.get("feature_mse")
    if fm is None:
        raise ValueError("diagnostics missing feature_mse")
    parts = []
    for ch in CHANNELS:
        m = np.asarray(fm[ch], dtype=np.float64)
        T = float(CT.READOUT_TEMPERATURE[ch])
        parts.append(np.exp(-m / max(T, 1e-9)))
    return np.concatenate(parts)


def _edge_row(scores: dict) -> np.ndarray:
    et = scores.get("edge_terms")
    if isinstance(et, dict):
        rows = []
        for ch in CHANNELS:
            v = et[ch]
            if isinstance(v, dict):
                rows.append([float(v.get(term, 0.0)) for term in VS.EDGE_TERMS])
            else:
                rows.append([float(x) for x in np.asarray(v).ravel()])
        return np.asarray(rows, dtype=np.float64)
    arr = np.asarray(et, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == len(CHANNELS):
        return arr
    if arr.ndim == 2 and arr.shape[1] == len(CHANNELS):
        return arr.T
    return np.ones((len(CHANNELS), len(VS.EDGE_TERMS)), dtype=np.float64)


def fit_profile(fit_views: dict,
                fit_ids: Sequence[str] = FIT_OBJECTS
                ) -> Tuple[VS.VariableSimilarity, MO.MotifModel, dict]:
    """Fit variable similarity + motif recurrence on FIT objects only."""
    pairs = []
    for oid in fit_ids:
        v = fit_views[oid]
        pairs.append((oid, True, oid, "base",
                      "rot90" if "rot90" in v else "base"))
        if "warm" in v:
            pairs.append((oid, True, oid, "base", "warm"))
    for a in fit_ids:
        for b in fit_ids:
            if a < b:
                pairs.append((a, False, b, "base",
                              "rot90" if "rot90" in fit_views[b]
                              else "base"))
    X, E, y, objs = [], [], [], []
    for oid, lab, other, va, vb in pairs:
        qa = fit_views[oid][va]
        cb = fit_views[other][vb]
        res = COR.match_pair(qa.places, cb.places, geoms_a=qa.channels,
                             geoms_b=cb.channels, diagnostics=True,
                             vsim_mode="fixed", repetition_weighting=False,
                             query_weighting=False, motif_max_edges=2)
        sc = res["scores"]
        X.append(_feature_row(sc))
        E.append(_edge_row(sc))
        y.append(bool(lab))
        objs.append(oid)
    profile = VS.fit_m70_similarity(
        np.asarray(X, dtype=np.float64), y, objs,
        edge_matrix=np.asarray(E, dtype=np.float64),
        min_support=3, mode=VS.ACTIVE_VSIM_MODE)
    motif_items = []
    for oid in fit_ids:
        for vname, vg in fit_views[oid].items():
            motif_items.append((oid, vg.places.view_id, vg.places, vg.channels))
    motif_model = MO.MotifModel.fit(motif_items, min_views=2, vsim=profile,
                                    max_edges_per_center=2)
    info = {"fit_pairs": len(pairs), "fit_objects": list(fit_ids),
            "motif_weights": len(motif_model.weights),
            "vsim_mode": profile.mode}
    return profile, motif_model, info


# ---------------------------------------------------------- confirm runner
def evaluate_confirm(profile: VS.VariableSimilarity,
                     motif_model: MO.MotifModel,
                     confirm_views: dict,
                     confirm_ids: Sequence[str] = CONFIRM_OBJECTS
                     ) -> dict:
    """Evaluate the untouched CONFIRM objects: M70 vs BAG."""
    a, b = confirm_ids[0], confirm_ids[1]
    conditions = [("rotated_views", None), ("uniform_backdrop", None),
                  ("cluttered_backdrop", "clutter")]
    for ch in CHANNELS:
        conditions.append((f"leave_out_{ch.lower()}",
                           ("remove", tuple(c for c in CHANNELS if c != ch))))
        conditions.append((f"single_{ch.lower()}",
                           ("keep", (ch,))))
    out = {"m70": {}, "bag": {}, "positive_pairs": 2, "negative_pairs": 2,
           "objects": {"confirm": list(confirm_ids)}}
    for name, cond in conditions:
        m70_pos, m70_neg, bag_pos, bag_neg = [], [], [], []
        for oid in confirm_ids:
            other = b if oid == a else a
            if name == "uniform_backdrop":
                qv, pv, nv = "base", "base", "base"
            elif name == "cluttered_backdrop":
                qv, pv, nv = "base", "clutter", "clutter"
            else:
                qv, pv, nv = "base", "rot90", "rot90"
            q = confirm_views[oid][qv]
            pos = confirm_views[oid][pv]
            neg = confirm_views[other][nv]
            if cond is None or not isinstance(cond, tuple):
                qw = QW.query_self_weights(q.places, q.channels)
                bw = None
            else:
                kind, chs = cond
                qw = _channel_subset_self(q.places, chs)
                bw = chs
            for cand, bucket in ((pos, m70_pos), (neg, m70_neg)):
                r = COR.match_pair(
                    q.places, cand.places, geoms_a=q.channels,
                    geoms_b=cand.channels, vsim=profile,
                    motif_model=motif_model, query_weighting=True,
                    query_self=qw, repetition_weighting=True,
                    motif_max_edges=2)
                bucket.append(float(r["scores"]["combined"]))
            for cand, bucket in ((pos, bag_pos), (neg, bag_neg)):
                bucket.append(bag_score(q.places, cand.places, bw))
        out["m70"][name] = {
            "positive_mean": float(np.mean(m70_pos)),
            "negative_mean": float(np.mean(m70_neg)),
            "margin": float(np.mean(m70_pos) - np.mean(m70_neg)),
            "top1_accuracy": float(sum(p > n for p, n in zip(m70_pos, m70_neg))
                                   / max(len(m70_pos), 1)),
        }
        out["bag"][name] = {
            "positive_mean": float(np.mean(bag_pos)),
            "negative_mean": float(np.mean(bag_neg)),
            "margin": float(np.mean(bag_pos) - np.mean(bag_neg)),
            "top1_accuracy": float(sum(p > n for p, n in zip(bag_pos, bag_neg))
                                   / max(len(bag_pos), 1)),
        }
    return out


def format_table(result: dict) -> str:
    lines = ["condition                     M70 margin/acc      BAG margin/acc"]
    for name in result["m70"]:
        m = result["m70"][name]
        g = result["bag"][name]
        lines.append(f"{name:28s}  {m['margin']:.4f} / {m['top1_accuracy']:.2f}"
                     f"       {g['margin']:.4f} / {g['top1_accuracy']:.2f}")
    return "\n".join(lines)


def _build_vg(root: Path, label: str, vname: str, img: np.ndarray) -> Any:
    from matching.m70.recognition import ViewGraph
    path = root / f"{label}_{vname}.png"
    Image.fromarray(img).save(path)
    fake = _fake_view(img)
    pm = PM.build_place_map(str(path), view_id=f"{label}:{vname}",
                            object_id=f"obj/{label}", view_input=fake,
                            target=PM.PLACE_MIN)
    geoms = CON.build_channel_geometries(pm, str(path),
                                         edge_graph_mode="hybrid",
                                         view_fields=fake.fields)
    return ViewGraph(pm, geoms)


def build_eth80_views(root: Path, size: int = SIZE) -> dict:
    """Load a deterministic object-level subset of real ETH-80 images."""
    eth = find_eth80()
    if eth is None:
        raise FileNotFoundError("ETH-80 directory not reachable")
    by_category: Dict[str, List[Path]] = {}
    for png in sorted(eth.rglob("*.png")):
        rel = png.relative_to(eth)
        if len(rel.parts) < 3:
            continue
        by_category.setdefault(rel.parts[0], []).append(png.parent)
    fit_ids, confirm_ids = [], []
    views = {"fit": {}, "confirm": {}}
    chosen_cats = sorted(by_category)[:8]
    all_ids = []
    for ci, cat in enumerate(chosen_cats):
        folder = sorted(set(by_category[cat]))[0]
        label = f"eth_{cat}_{folder.name}"
        all_ids.append((label, folder))
    fit_pairs = all_ids[:6]
    confirm_pairs = all_ids[6:8]
    fit_ids = [l for l, _ in fit_pairs]
    confirm_ids = [l for l, _ in confirm_pairs]
    for split, pairs in (("fit", fit_pairs), ("confirm", confirm_pairs)):
        for label, folder in pairs:
            files = sorted(folder.glob("*.png"))
            base_path = next((f for f in files if "-000-000" in f.name),
                             files[0])
            rot_path = next((f for f in files if "-090." in f.name), None)
            with Image.open(base_path) as im:
                base = np.asarray(im.convert("RGB").resize((size, size)))
            if rot_path is not None:
                with Image.open(rot_path) as im:
                    rot = np.asarray(im.convert("RGB").resize((size, size)))
            else:
                rot = np.ascontiguousarray(np.rot90(base, 1))
            warm = np.clip(base.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                           0, 255).astype(np.uint8)
            rng = np.random.default_rng(sum(ord(c) for c in label) % (2 ** 31))
            clutter = base.copy()
            bg = np.median(base.reshape(-1, 3)[::97], axis=0)
            obj_mask = np.abs(base.astype(np.float64) - bg).max(axis=2) > 25
            for k in range(16):
                gx, gy = int(rng.integers(0, size)), int(rng.integers(0, size))
                half = int(rng.integers(2, max(3, size // 20)))
                x0, x1 = max(0, gx - half), min(size, gx + half)
                y0, y1 = max(0, gy - half), min(size, gy + half)
                patch = obj_mask[y0:y1, x0:x1]
                col = rng.integers(20, 235, 3).astype(np.uint8)
                clutter[y0:y1, x0:x1][~patch] = col
            for vname, img in (("base", base), ("rot90", rot),
                               ("warm", warm), ("clutter", clutter)):
                views[split].setdefault(label, {})[vname] = _build_vg(
                    root, label, vname, img)
    return {"views": views, "size": int(size), "fit_ids": fit_ids,
            "confirm_ids": confirm_ids}


def run_clean_measurement(size: int = SIZE, seed_note: str = "",
                          dataset: str = "auto") -> dict:
    """One clean fit-on-fit / evaluate-on-confirm measurement."""
    eth = find_eth80()
    use_eth = (dataset == "eth80") or (dataset == "auto" and eth is not None)
    if dataset == "eth80" and eth is None:
        raise FileNotFoundError("ETH-80 directory not reachable")
    with TemporaryDirectory() as td:
        root = Path(td)
        if use_eth:
            bench = build_eth80_views(root, size=size)
            fit_ids = bench["fit_ids"]
            confirm_ids = bench["confirm_ids"]
            ds_name = "ETH-80 (real images, resized to >=128px)"
        else:
            bench = build_synthetic_views(root, size=size)
            fit_ids = list(FIT_OBJECTS)
            confirm_ids = list(CONFIRM_OBJECTS)
            ds_name = "ETH-80 absent; synthetic >=128px benchmark used"
        profile, motif_model, fit_info = fit_profile(
            bench["views"]["fit"], fit_ids)
        confirm = evaluate_confirm(profile, motif_model,
                                   bench["views"]["confirm"], confirm_ids)
        confirm["objects"]["fit"] = list(fit_ids)
    return {
        "dataset": ds_name,
        "eth80_path": str(eth) if eth is not None else None,
        "resolution": int(size),
        "fit": fit_info,
        "profile": profile.as_dict(),
        "confirm": confirm,
        "note": seed_note,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--dataset", choices=("auto", "synthetic", "eth80"),
                    default="auto")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    res = run_clean_measurement(size=args.size, dataset=args.dataset)
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print("dataset:", res["dataset"])
        print("resolution:", res["resolution"])
        print("fit:", res["fit"])
        print(format_table(res["confirm"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
