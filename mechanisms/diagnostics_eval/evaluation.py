"""Build B3: clean evaluation runner + plain patch-matching BAG baseline.

Default clean measurement plus an opt-in proposal/illuminant comparison.

* ETH-80 is used when a real dataset directory is reachable.
* Otherwise an explicit >=128x128 multi-object, multi-view synthetic benchmark
  is generated from RGB images; generated object masks are kept ONLY for
  evaluation-side checks and are never passed to perception/matching.

Fit and confirm are object-level disjoint: variable-similarity and motif
weights are fitted on FIT objects only, then scored on CONFIRM.
"""
from __future__ import annotations

import argparse
import json
import os
from time import perf_counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from mechanisms.contracts.contracts import CHANNELS
import mechanisms.contracts.contracts as CT
import mechanisms.channels_placemap.continuity as CON
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.fixed_features.frontend as frontend
import mechanisms.similarity_scoring.motifs as MO
import mechanisms.channels_placemap.placemap as PM
import mechanisms.similarity_scoring.retrieval as RT
import mechanisms.similarity_scoring.variable_similarity as VS
from mechanisms.channels_placemap.placemap_v2_precompute import PLACE_MIN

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

# Independent renders with different textures, palettes and placements.
for index in range(10):
    shape = ("triangle", "cross", "square", "ellipse")[index % 4]
    oid = f"confirm_{shape}_{index}"
    rng = np.random.default_rng(500 + index)
    SPECS[oid] = dict(shape=shape, seed=500 + index, nspots=3 + index % 4,
                     amp=12.0 + index, phase=index * 0.61,
                     base=tuple(rng.integers(40, 185, size=3)),
                     spot=tuple(rng.integers(55, 235, size=3)))
    CONFIRM_OBJECTS += (oid,)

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


def build_synthetic_views(root: Path, *, size: int = SIZE) -> dict:
    """Build fit/confirm view graphs from generated >=128px images."""
    views = {"fit": {}, "confirm": {}}
    masks = {"fit": {}, "confirm": {}}
    root.mkdir(parents=True, exist_ok=True)
    for split, names in (("fit", FIT_OBJECTS), ("confirm", CONFIRM_OBJECTS)):
        for oid in names:
            spec = SPECS[oid]
            masks[split][oid] = {}
            views[split][oid] = {}
            variants = (("base", "base", False), ("rot90", "rot90", False),
                        ("warm", "warm", False), ("clutter", "clutter", True))
            for vname, kind, clutter in variants:
                if split == "fit" and vname == "clutter":
                    continue
                img, mask = render_scene(spec, kind, size, clutter=clutter)
                views[split][oid][vname] = _build_vg(root, oid, vname, img)
                masks[split][oid][vname] = mask
    return {"views": views, "masks": masks, "size": int(size)}


# ------------------------------------------------------------ BAG & helpers
def bag_score(query_pm: PM.PlaceMap, cand_pm: PM.PlaceMap,
              keep_channels: Optional[Sequence[str]] = None) -> float:
    """Plain patch-matching baseline: bag-of-Places chamfer similarity."""
    version = CT.descriptor_version_of_readouts(query_pm.readouts)
    if CT.descriptor_version_of_readouts(cand_pm.readouts) != version:
        raise ValueError("descriptor version mismatch in bag_score")
    fa = RT.place_features(query_pm)
    fb = RT.place_features(cand_pm)
    kq = RT.PRE_GATE_KQ
    q = fa[:int(kq)] if kq is not None and len(fa) > int(kq) else fa
    c = fb
    dims = CT.readout_dims_for(version)
    slices = []
    off = 0
    for ch in CHANNELS:
        dim = int(dims[ch])
        if keep_channels is None or ch in keep_channels:
            slices.append((off, off + dim, dim))
        off += dim
    if not slices:
        return 0.0
    diff2 = (q[:, None, :] - c[None, :, :]) ** 2
    sim_sum = np.zeros(diff2.shape[:2], dtype=np.float64)
    sim_cnt = np.zeros(diff2.shape[:2], dtype=np.float64)
    for s, e, dim in slices:
        part = np.exp(-diff2[:, :, s:e] * float(dim))
        #: [Build G] abstained COLOUR rows are NaN blocks by design
        #: (retrieval.place_features): exclude non-finite channel slices
        #: from this pair's channel mean instead of poisoning the score.
        #: Identical numerics when no slice is non-finite.
        fin = np.isfinite(part)
        cnt = fin.sum(axis=2)
        m = np.where(fin, part, 0.0).sum(axis=2) / np.maximum(cnt, 1)
        ok = cnt > 0
        sim_sum += np.where(ok, m, 0.0)
        sim_cnt += ok
    sim = sim_sum / np.maximum(sim_cnt, 1.0)
    return float(sim.max(axis=1).mean())


def _feature_row(scores: dict) -> np.ndarray:
    fm = scores.get("feature_mse")
    if fm is None:
        raise ValueError("diagnostics missing feature_mse")
    parts = []
    try:
        version = CT.descriptor_version_for_dims(
            {ch: len(fm[ch]) for ch in CHANNELS})
        temps = CT.readout_temperature_for(version)
    except (ValueError, KeyError):
        temps = CT.READOUT_TEMPERATURE
    for ch in CHANNELS:
        m = np.asarray(fm[ch], dtype=np.float64)
        T = float(temps[ch])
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
        try:
            res = COR.match_pair(qa.places, cb.places, geoms_a=qa.channels,
                                 geoms_b=cb.channels, diagnostics=True,
                                 vsim_mode="fixed", repetition_weighting=False,
                                 query_weighting=False, motif_max_edges=2)
        except COR.NoCorrespondence:
            continue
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
    info = {"fit_pairs": len(X), "fit_abstentions": len(pairs) - len(X),
            "fit_objects": list(fit_ids),
            "motif_weights": len(motif_model.weights),
            "vsim_mode": profile.mode}
    return profile, motif_model, info


# ---------------------------------------------------------- confirm runner
def _score_summary(pos, neg, wins, elapsed):
    p = np.asarray([x for x in pos if x is not None])
    n = np.asarray([x for x in neg if x is not None])
    pm = float(p.mean()) if len(p) else None
    nm = float(n.mean()) if len(n) else None
    # Empirical ROC-AUC on observed scores, with half credit for ties.
    auc = float(((p[:, None] > n) + .5 * (p[:, None] == n)).mean()) if len(p) and len(n) else None
    return dict(n_pos=len(pos), n_neg=len(neg), abstain_pos=len(pos)-len(p),
                abstain_neg=len(neg)-len(n), positive_mean=pm, negative_mean=nm,
                margin=pm-nm if pm is not None and nm is not None else None,
                roc_auc=auc, top1_accuracy=float(np.mean(wins)) if wins else None,
                ms_per_pair=1000 * elapsed / (len(pos)+len(neg)))


def _balanced_distractors(ids):
    groups = {}
    for oid in ids:
        groups.setdefault(oid.split('_')[1], []).append(oid)
    categories = sorted(groups)
    if len(categories) < 2 or min(map(len, groups.values())) < 2:
        raise ValueError("stratified evaluation needs multiple objects per category")
    result = {}
    for k, cat in enumerate(categories):
        group = groups[cat]
        for j, oid in enumerate(group):
            other = groups[categories[(k + 1 + j % (len(categories)-1)) % len(categories)]]
            result[oid] = (group[(j+1) % len(group)], other[j % len(other)])
    return result


def evaluate_confirm(profile: VS.VariableSimilarity,
                     motif_model: MO.MotifModel,
                     confirm_views: dict,
                     confirm_ids: Sequence[str] = CONFIRM_OBJECTS, *,
                     arms: Optional[dict] = None,
                     stratified: bool = False,
                     ) -> dict:
    """Evaluate the untouched CONFIRM objects: M70 vs BAG."""
    conditions = {"M70_full": ("rot90", None, motif_model),
                  "M70_no_motif": ("rot90", None, None),
                  "uniform_backdrop": ("base", None, motif_model),
                  "warm_cast": ("warm", None, motif_model),
                  "cluttered_backdrop": ("clutter", None, motif_model)}
    for ch in CHANNELS:
        conditions[f"leave_out_{ch.lower()}"] = (
            "rot90", tuple(c for c in CHANNELS if c != ch), None)
        conditions[f"single_{ch.lower()}"] = ("rot90", (ch,), None)
    if arms is None:
        arms = {name: (*spec, "trimmed", "multiply") for name, spec in conditions.items()}
    out = {"m70": {}, "bag": {}, "objects": {"confirm": list(confirm_ids)}}
    category = lambda oid: oid.split("_")[1]
    distractors = _balanced_distractors(confirm_ids) if stratified else None
    for name, (variant, channels, motifs, pool, coverage) in arms.items():
        totals = {method: ([], [], []) for method in ("m70", "bag")}
        elapsed = dict.fromkeys(totals, 0.)
        groups = {m: {g: ([], [], [], []) for g in ("within", "cross")} for m in totals}
        for oid in confirm_ids:
            q = confirm_views[oid]["base"]
            same = [o for o in confirm_ids if o != oid and category(o) == category(oid)]
            cross = [o for o in confirm_ids if category(o) != category(oid)]
            negatives = (same[:1] + cross[:1]) or [o for o in confirm_ids if o != oid][:1]
            if distractors is not None:
                negatives = list(distractors[oid])
            scores = {method: [] for method in totals}
            timings = {method: [] for method in totals}
            for other in [oid] + negatives:
                cand = confirm_views[other][variant]
                start = perf_counter()
                try:
                    r = COR.match_pair(q.places, cand.places, geoms_a=q.channels,
                                       geoms_b=cand.channels, vsim=profile,
                                       motif_model=motifs, query_weighting=True,
                                       active_channels=channels, motif_max_edges=2,
                                       proposal_pool=pool, coverage_mode=coverage)
                    scores["m70"].append(float(r["scores"]["combined"]))
                except COR.NoCorrespondence:
                    scores["m70"].append(None)
                timings["m70"].append(perf_counter() - start)
                start = perf_counter()
                scores["bag"].append(bag_score(q.places, cand.places, channels))
                timings["bag"].append(perf_counter() - start)
            for method, (pos, neg, wins) in totals.items():
                p, *ns = scores[method]
                pos.append(p)
                neg.extend(ns)
                # Abstentions have no numeric evidence. For ranking only,
                # an observed score ranks ahead of an abstention.
                wins.append(p is not None and all(n is None or p > n for n in ns))
                elapsed[method] += sum(timings[method])
                if stratified:
                    for j, (group, n) in enumerate(zip(groups[method], ns), 1):
                        pp, nn, ww, times = groups[method][group]
                        pp.append(p)
                        nn.append(n)
                        ww.append(p is not None and (n is None or p > n))
                        times.append(timings[method][0] + timings[method][j])
        for method, (pos, neg, wins) in totals.items():
            summary = _score_summary(pos, neg, wins, elapsed[method])
            if stratified:
                summary["strata"] = {g: _score_summary(p, n, w, sum(times))
                                     for g, (p, n, w, times) in groups[method].items()}
            out[method][name] = summary
    out["positive_pairs"] = next(iter(out["m70"].values()))["n_pos"]
    out["negative_pairs"] = next(iter(out["m70"].values()))["n_neg"]
    return out


def format_table(result: dict) -> str:
    lines = ["condition                    method  n_pos n_neg  abs_pos abs_neg  pos_mean neg_mean   margin  top1"]
    def fmt(value, spec):
        return format(value, spec) if value is not None else "NA"

    for name in result["m70"]:
        for method in ("m70", "bag"):
            m = result[method][name]
            lines.append(f"{name:28s} {method:6s} {m['n_pos']:5d} {m['n_neg']:5d}"
                         f"  {m['abstain_pos']:7d} {m['abstain_neg']:7d}"
                         f"  {fmt(m['positive_mean'], '.4f'):>8s} {fmt(m['negative_mean'], '.4f'):>8s}"
                         f"  {fmt(m['margin'], '+.4f'):>7s}  {m['top1_accuracy']:.3f}")
    return "\n".join(lines)


@lru_cache(maxsize=160)
def _cached_view(root, label, vname, shape, pixels, target, edge_mode,
                 colour_constancy, surface_lum_only=True,
                 descriptor_version="v1"):
    from mechanisms.similarity_scoring.recognition import ViewGraph
    path = root / f"{label}_{vname}.png"
    Image.fromarray(np.frombuffer(pixels, dtype=np.uint8).reshape(shape)).save(path)
    view = frontend.load_view(path)
    pm = PM.build_place_map(str(path), view_id=f"{label}:{vname}",
                            object_id=f"obj/{label}", view_input=view, target=target,
                            colour_constancy=colour_constancy,
                            surface_lum_only=surface_lum_only,
                            descriptor_version=descriptor_version)
    return ViewGraph(pm, CON.build_channel_geometries(
        pm, str(path), edge_graph_mode=edge_mode, view_fields=view.fields))


def _build_vg(root: Path, label: str, vname: str, img: np.ndarray,
              colour_constancy: Optional[str] = None,
              surface_lum_only: bool = True,
              descriptor_version: str = "v1") -> Any:
    return _cached_view(root, label, vname, img.shape, img.tobytes(), PLACE_MIN,
                        "hybrid", colour_constancy, surface_lum_only,
                        descriptor_version)


def build_eth80_views(root: Path, size: int = SIZE, *, fit_only: bool = False,
                      colour_constancy: Optional[str] = None,
                      confirm_variants: Optional[Sequence[str]] = None,
                      expanded: bool = False, surface_lum_only: bool = True,
                      descriptor_version: str = "v1") -> dict:
    """Load a deterministic object-level subset of real ETH-80 images."""
    eth = find_eth80()
    if eth is None:
        raise FileNotFoundError("ETH-80 directory not reachable")
    by_category: Dict[str, List[Path]] = {}
    for png in sorted(eth.rglob("*.png")):
        rel = png.relative_to(eth)
        # Only camera images at category/object/image.png. The mirror also
        # contains segmentation maps nested under category/maps/object/.
        if len(rel.parts) != 3 or rel.parts[1].lower() == "maps":
            continue
        by_category.setdefault(rel.parts[0], []).append(png.parent)
    fit_ids, confirm_ids = [], []
    views = {"fit": {}, "confirm": {}}
    fit_pairs, confirm_pairs = [], []
    for cat, paths in sorted(by_category.items()):
        folders = sorted(set(paths))
        if len(folders) < 4:
            continue
        if expanded and (len(folders) != 10 or folders[0].name != "1"):
            raise ValueError(f"expected 10 camera objects and FIT folder 1 for {cat}")
        pairs = [(f"eth_{cat}_{folder.name}", folder)
                 for folder in (folders if expanded else folders[:4])]
        fit_pairs.extend(pairs[:1])
        confirm_pairs.extend(pairs[1:])
    if expanded and (len(fit_pairs), len(confirm_pairs)) != (8, 72):
        raise ValueError("expanded ETH-80 requires exactly 8 FIT and 72 CONFIRM objects")
    if len(confirm_pairs) < 24:
        raise ValueError("ETH-80 needs at least 24 disjoint confirm object folders")
    fit_ids = [l for l, _ in fit_pairs]
    confirm_ids = [l for l, _ in confirm_pairs]
    root.mkdir(parents=True, exist_ok=True)
    splits = [("fit", fit_pairs)]
    if not fit_only:
        splits.append(("confirm", confirm_pairs))
    for split, pairs in splits:
        for label, folder in pairs:
            files = sorted(folder.glob("*.png"))
            base_path = next((f for f in files if "-000-000" in f.name),
                             files[0])
            rot_path = next((f for f in files if f.stem.endswith("-090-022")), None)
            if expanded and (not base_path.stem.endswith("-000-000") or rot_path is None):
                raise ValueError(f"missing required real viewpoints for {label}")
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
            variants = [("base", base), ("rot90", rot), ("warm", warm)]
            if split == "confirm":
                variants.append(("clutter", clutter))
            for vname, img in variants:
                if split == "confirm" and confirm_variants is not None and vname not in confirm_variants:
                    continue
                views[split].setdefault(label, {})[vname] = _build_vg(
                    root, label, vname, img, colour_constancy, surface_lum_only,
                    descriptor_version)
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
        if set(fit_ids) & set(confirm_ids):
            raise ValueError("FIT and CONFIRM must be object-disjoint")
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


def run_proposal_comparison(size: int = SIZE) -> dict:
    """Predeclared one-factor comparisons over the same disjoint ETH-80 split."""
    results = {"m70": {}, "bag": {}}
    with TemporaryDirectory() as td:
        for mode in ("none", "grey_world", "retinex"):
            bench = build_eth80_views(Path(td), size, colour_constancy=mode,
                                      confirm_variants=("base", "rot90", "warm") if mode == "none"
                                      else ("base", "warm"),
                                      surface_lum_only=True)
            if set(bench["fit_ids"]) & set(bench["confirm_ids"]):
                raise ValueError("FIT and CONFIRM must be object-disjoint")
            profile, motifs, _ = fit_profile(bench["views"]["fit"], bench["fit_ids"])
            arms = {}
            if mode == "none":
                for v in ("rot90", "warm"):
                    arms[f"{v}_joint"] = (v, None, motifs, "joint", "multiply")
                    arms[f"{v}_trimmed"] = (v, None, motifs, "trimmed", "multiply")
                    arms[f"{v}_separate"] = (v, None, motifs, "trimmed", "separate")
                    arms[f"{v}_no_motif"] = (v, None, None, "trimmed", "multiply")
            else:
                arms[f"warm_{mode}"] = ("warm", None, motifs, "trimmed", "multiply")
            scores = evaluate_confirm(profile, motifs, bench["views"]["confirm"],
                                      bench["confirm_ids"], arms=arms)
            for method in results:
                results[method].update(scores[method])
            print(f"Completed ETH-80 proposal comparison: {mode}", flush=True)
    return results


def run_expanded_baseline(size: int = SIZE) -> None:
    """E0 sequential profiles; print each complete block before the next."""
    with TemporaryDirectory() as td:
        for mode, lum in (("none", False), ("grey_world", False),
                          ("retinex", False), ("none", True)):
            bench = build_eth80_views(Path(td), size, expanded=True,
                                      colour_constancy=mode, surface_lum_only=lum)
            fit, confirm = bench["fit_ids"], bench["confirm_ids"]
            if set(fit) & set(confirm):
                raise ValueError("FIT and CONFIRM must be object-disjoint")
            profile, motifs, info = fit_profile(bench["views"]["fit"], fit)
            print(json.dumps(dict(colour_constancy=mode, surface_lum_only=lum,
                                  fit=info, confirm=confirm)), flush=True)
            settings = [("joint", "separate")]
            if mode == "none" and not lum:
                settings.extend((("joint", "multiply"), ("trimmed", "separate")))
            for pool, coverage in settings:
                for variant in ("rot90", "warm", "clutter", "base"):
                    name = f"{mode}/lum={lum}/{pool}/{coverage}/{variant}"
                    metrics = evaluate_confirm(profile, motifs, bench["views"]["confirm"],
                                               confirm, stratified=True,
                                               arms={name: (variant, None, motifs, pool, coverage)})
                    print(json.dumps({m: metrics[m] for m in ("m70", "bag")}), flush=True)
            del bench
            _cached_view.cache_clear()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--dataset", choices=("auto", "synthetic", "eth80"),
                    default="auto")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--proposal-comparison", action="store_true")
    ap.add_argument("--expanded-baseline", action="store_true")
    args = ap.parse_args(argv)
    if args.expanded_baseline:
        if args.dataset == "synthetic" or args.proposal_comparison:
            ap.error("--expanded-baseline requires ETH-80 and its own run")
        run_expanded_baseline(args.size)
        return 0
    if args.proposal_comparison:
        if args.dataset == "synthetic":
            ap.error("--proposal-comparison requires ETH-80")
        comparison = run_proposal_comparison(args.size)
        print(json.dumps(comparison, indent=2) if args.json else format_table(comparison))
        return 0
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
