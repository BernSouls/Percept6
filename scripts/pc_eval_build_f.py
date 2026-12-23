#!/usr/bin/env python3
"""Build F PC handoff runner: heavy ETH-80 evaluation, disk-cached views.

This script is intended for a non-time-limited PC run.  It is a single
self-contained runner that:

1. Fits v2 descriptor scales/temperatures on FIT-only objects
   (eth_1_1..eth_8_1; no CONFIRM/EVAL outcome is touched).
2. Compares v1 (39/57/33/7) vs v2 (17/6/10/24) same-category matching on real
   ETH-80 objects, with at least 2-3 objects per category by default.
3. Tests clutter-gated colour constancy: none vs grey_world vs retinex on
   uniform base, warm cast, and cluttered frames.
4. Compares coverage_mode multiply vs separate (low-coverage false positives
   on same-category pairs).
5. Compares proposal_pool joint vs trimmed, vote_mode joint vs per_channel,
   and MotifModel on/off margin on v2.
6. Documents where to add the global-affine-vs-local-warp follow-up on
   3D out-of-plane turns (000-000 -> 090-022).

All image-derived views and geometries are cached on disk under
``--cache-dir`` (JSON view caches + resized PNG images), so repeated runs or
opened follow-up experiments do not rebuild the frontend.

Example (from the repository root):

    python scripts/pc_eval_build_f.py --cache-dir pc_eval_build_f_cache \
        --size 128 --per-category 3

Optional flags:
    --eth-path PATH       explicit ETH-80 directory (else ETH80_PATH/auto)
    --refit-v2            refit FIT-only v2 scales even if fit_v2.json exists
    --skip-constancy      skip the constancy block
    --skip-motif          skip the motif/proposal block
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as CT                   # noqa: E402
from matching.m70 import continuity as CON                          # noqa: E402
from matching.m70 import correspondence as COR                      # noqa: E402
from matching.m70 import evaluation as EV                           # noqa: E402
from matching.m70 import frontend                                   # noqa: E402
from matching.m70 import motifs as MO                               # noqa: E402
from matching.m70 import placemap as PM                             # noqa: E402
from matching.m70.recognition import ViewGraph                      # noqa: E402

FIT_FOLDER = "1"
CONFIRM_FOLDERS = ("2", "3", "4", "5", "6", "7", "8", "9", "10")
DEFAULT_SIZE = 128


# --------------------------------------------------------------- utilities
def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def _json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", default="pc_eval_build_f_cache",
                    help="disk cache directory for resized images and views")
    ap.add_argument("--out", default=None,
                    help="results JSON (default: <cache-dir>/results.json)")
    ap.add_argument("--eth-path", default=None,
                    help="ETH-80 directory (default: ETH80_PATH/auto)")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--per-category", type=int, default=3,
                    help="confirm objects per category for v1/v2 comparison "
                         "(must be >= 2; default 3)")
    ap.add_argument("--constancy-per-category", type=int, default=2)
    ap.add_argument("--max-cross", type=int, default=2,
                    help="cross-category pairs sampled per category pair")
    ap.add_argument("--refit-v2", action="store_true")
    ap.add_argument("--skip-constancy", action="store_true")
    ap.add_argument("--skip-motif", action="store_true")
    return ap.parse_args(argv)


# ------------------------------------------------------- ETH-80 discovery
def _find_eth80(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return p
        raise FileNotFoundError("--eth-path not found: %s" % explicit)
    p = EV.find_eth80()
    if p is None:
        raise FileNotFoundError(
            "ETH-80 not reachable; pass --eth-path or set ETH80_PATH")
    return Path(p)


def _category_folders(eth: Path, cat: str) -> List[Path]:
    d = eth / cat
    folders = [f for f in d.iterdir()
               if f.is_dir() and f.name.lower() != "maps"
               and any(f.glob("*.png"))]
    return sorted(folders, key=lambda p: int(p.name)
                  if p.name.isdigit() else 999)


def _split_selection(eth: Path, per_category: int
                     ) -> Tuple[Dict[str, Path], Dict[str, List[Path]]]:
    fit: Dict[str, Path] = {}
    confirm: Dict[str, List[Path]] = {}
    cats = sorted(c.name for c in eth.iterdir()
                  if c.is_dir() and _category_folders(eth, c.name))
    for cat in cats:
        folders = _category_folders(eth, cat)
        fit_folder = next((f for f in folders if f.name == FIT_FOLDER), None)
        if fit_folder is None:
            raise ValueError("missing FIT folder %s/%s" % (cat, FIT_FOLDER))
        fit["eth_%s_%s" % (cat, fit_folder.name)] = fit_folder
        picks = [f for f in folders if f.name in CONFIRM_FOLDERS]
        if len(picks) < per_category:
            raise ValueError("category %s has only %d confirm folders"
                             % (cat, len(picks)))
        confirm[cat] = picks[:per_category]
    return fit, confirm


# ------------------------------------------------------- image/view cache
def _variant_image(eth: Path, cat: str, folder: Path, variant: str,
                   size: int, cache_dir: Path) -> Tuple[Path, str]:
    """Create (or reuse) a resized PNG for a label/variant; return path,label."""
    label = "eth_%s_%s" % (cat, folder.name)
    img_dir = cache_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    path = img_dir / ("%s_%s_%dx%d.png" % (label, variant, size, size))
    if path.exists():
        return path, label
    files = sorted(folder.glob("*.png"))
    base_path = next((f for f in files if "-000-000" in f.name), files[0])
    rot_path = next((f for f in files if f.stem.endswith("-090-022")), None)
    with Image.open(base_path) as im:
        base = np.asarray(im.convert("RGB").resize((size, size)))
    if variant == "base":
        img = base
    elif variant == "rot90":
        if rot_path is not None:
            with Image.open(rot_path) as im:
                img = np.asarray(im.convert("RGB").resize((size, size)))
        else:
            img = np.ascontiguousarray(np.rot90(base, 1))
    elif variant == "warm":
        img = np.clip(base.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                      0, 255).astype(np.uint8)
    elif variant == "clutter":
        rng = np.random.default_rng(sum(ord(c) for c in label) % (2 ** 31))
        img = base.copy()
        bg = np.median(base.reshape(-1, 3)[::97], axis=0)
        obj_mask = np.abs(base.astype(np.float64) - bg).max(axis=2) > 25
        for _k in range(16):
            gx, gy = int(rng.integers(0, size)), int(rng.integers(0, size))
            half = int(rng.integers(2, max(3, size // 20)))
            x0, x1 = max(0, gx - half), min(size, gx + half)
            y0, y1 = max(0, gy - half), min(size, gy + half)
            patch = obj_mask[y0:y1, x0:x1]
            col = rng.integers(20, 235, 3).astype(np.uint8)
            img[y0:y1, x0:x1][~patch] = col
    else:
        raise ValueError("unknown variant %r" % (variant,))
    Image.fromarray(img).save(path)
    return path, label


def _places_cache_key(label: str, variant: str, size: int,
                      colour_constancy: str, surface_lum_only: bool,
                      descriptor_version: str) -> str:
    return _sha1(dict(label=label, variant=variant, size=size,
                      colour_constancy=colour_constancy,
                      surface_lum_only=bool(surface_lum_only),
                      descriptor_version=descriptor_version))


def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: str = "none",
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1") -> PM.PlaceMap:
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path))
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PM.PLACE_MIN, colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    _json_write(fp, pm.to_dict())
    return pm


def load_or_build_view(cache_dir: Path, path: Path, label: str,
                       variant: str, *, size: int,
                       colour_constancy: str = "none",
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1") -> ViewGraph:
    pm = load_or_build_places(
        cache_dir, path, label, variant, size=size,
        colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    scales = CT.readout_scales_for(descriptor_version)
    temps = CT.readout_temperature_for(descriptor_version)
    key = _sha1(dict(label=label, variant=variant, size=size,
                     colour_constancy=colour_constancy,
                     surface_lum_only=bool(surface_lum_only),
                     descriptor_version=descriptor_version,
                     scales=scales, temps=temps))
    fp = cache_dir / "geoms" / (key + ".json")
    if fp.exists():
        raw = json.loads(fp.read_text("utf-8"))
        geoms = {ch: CT.ChannelGeometry.from_dict(raw["channels"][ch])
                 for ch in CHANNELS}
        return ViewGraph(pm, geoms)
    view = frontend.load_view(str(path))
    geoms = CON.build_channel_geometries(
        pm, str(path), edge_graph_mode="hybrid", view_fields=view.fields)
    _json_write(fp, {"channels": {ch: geoms[ch].to_dict()
                                  for ch in CHANNELS}})
    return ViewGraph(pm, geoms)


# -------------------------------------------- FIT-only v2 calibration
def _dim_agreement_mean(d2: np.ndarray, temp: float) -> float:
    return float(np.mean(np.exp(-d2 / max(temp, 1e-12))))


def calibrate_v2_fit(eth: Path, cache_dir: Path, size: int,
                     fit: Dict[str, Path], refit: bool) -> Dict[str, Any]:
    fp = cache_dir / "fit_v2.json"
    if fp.exists() and not refit:
        data = json.loads(fp.read_text("utf-8"))
        _apply_v2_fit(data)
        print("[fit] loaded FIT-only v2 calibration from %s" % fp)
        return data
    # Build raw v2 readouts on FIT objects only (base + rot90).
    mats: Dict[Tuple[str, str], np.ndarray] = {}
    for label, folder in sorted(fit.items()):
        cat = label.split("_")[1]
        for vname in ("base", "rot90"):
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            pm = load_or_build_places(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v2")
            mats[(label, vname)] = {
                ch: np.asarray([getattr(r, ch.lower())
                                for r in pm.readouts], dtype=np.float64)
                for ch in CHANNELS}
    labels = sorted(fit)
    scales: Dict[str, List[float]] = {}
    temps: Dict[str, float] = {}
    target = math.exp(-1.0)
    for ch in CHANNELS:
        dim = CT.READOUT_DIMS_V2[ch]
        all_vals = np.concatenate(
            [mats[(lb, v)][ch].reshape(-1, dim)
             for lb in labels for v in ("base", "rot90")], axis=0)
        std = np.std(all_vals, axis=0)
        floors = CT.READOUT_SCALE_FLOORS_V2.get(ch, {})
        sc = np.asarray([max(float(std[k]), float(floors.get(k, 0.05)),
                            1e-6) for k in range(dim)], dtype=np.float64)
        scales[ch] = [float(v) for v in sc]
        # Cross-object random-place pairs (label-free distance statistics).
        cross_d2 = []
        for i, a in enumerate(labels):
            A = mats[(a, "base")][ch] / sc
            for b in labels[i + 1:]:
                B = mats[(b, "base")][ch] / sc
                d2 = (A[:, None, :] - B[None, :, :]) ** 2
                if d2.shape[0] * d2.shape[1] > 40000:
                    rng = np.random.default_rng(0)
                    ai = rng.integers(0, d2.shape[0], 200)
                    bi = rng.integers(0, d2.shape[1], 200)
                    d2 = d2[ai, bi]
                cross_d2.append(d2.reshape(-1, dim))
        d2_all = np.concatenate(cross_d2, axis=0)
        lo, hi = 1e-4, 1.0
        while _dim_agreement_mean(d2_all, hi) < target and hi < 1e4:
            hi *= 2.0
        if _dim_agreement_mean(d2_all, hi) < target:
            temps[ch] = float(hi)
        elif _dim_agreement_mean(d2_all, lo) > target:
            temps[ch] = float(lo)
        else:
            for _ in range(48):
                mid = math.sqrt(lo * hi)
                if _dim_agreement_mean(d2_all, mid) < target:
                    lo = mid
                else:
                    hi = mid
            temps[ch] = float(math.sqrt(lo * hi))
    out = dict(status="fit_only_calibrated", fit_objects=labels,
               fit_folders=[str(fit[k]) for k in labels],
               scales=scales, temps=temps,
               note="FIT-only (eth_*_1); no CONFIRM/EVAL outcomes used")
    _json_write(fp, out)
    _apply_v2_fit(out)
    print("[fit] wrote FIT-only v2 calibration to %s (temps=%s)"
          % (fp, {k: round(v, 4) for k, v in temps.items()}))
    return out


def _apply_v2_fit(fit: Dict[str, Any]) -> None:
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS_V2.get(ch, {})
        vals = []
        for k, raw in enumerate(fit["scales"][ch]):
            vals.append(max(float(raw), float(floors.get(k, 0.0)), 1e-6))
        CT.READOUT_SCALES_V2[ch] = tuple(vals)
        CT.READOUT_TEMPERATURE_V2[ch] = float(fit["temps"][ch])


# ----------------------------------------------------- pair evaluation
def _selected_views(cache_dir: Path, eth: Path, confirm: Dict[str, List[Path]],
                    size: int, variants: Sequence[str], *,
                    descriptor_version: str, colour_constancy: str = "none",
                    surface_lum_only: bool = True) -> Dict[str, Dict[str, ViewGraph]]:
    out: Dict[str, Dict[str, ViewGraph]] = {}
    for cat, folders in confirm.items():
        for folder in folders:
            label = "eth_%s_%s" % (cat, folder.name)
            out.setdefault(label, {})
            for variant in variants:
                path, _ = _variant_image(eth, cat, folder, variant, size,
                                         cache_dir)
                out[label][variant] = load_or_build_view(
                    cache_dir, path, label, variant, size=size,
                    colour_constancy=colour_constancy,
                    surface_lum_only=surface_lum_only,
                    descriptor_version=descriptor_version)
    return out


def _make_pairs(confirm: Dict[str, List[Path]], max_cross: int
                ) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    same: List[Tuple[str, str]] = []
    by_cat: Dict[str, List[str]] = {}
    for cat, folders in confirm.items():
        labels = ["eth_%s_%s" % (cat, f.name) for f in folders]
        by_cat[cat] = labels
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                same.append((labels[i], labels[j]))
    cross: List[Tuple[str, str]] = []
    cats = sorted(by_cat)
    for i, c1 in enumerate(cats):
        for c2 in cats[i + 1:]:
            a_labels = by_cat[c1]
            b_labels = by_cat[c2]
            taken = 0
            for a in a_labels:
                for b in b_labels:
                    if taken >= max_cross:
                        break
                    cross.append((a, b))
                    taken += 1
                if taken >= max_cross:
                    break
    return same, cross


def _summarize(pos: List[Optional[float]], neg: List[Optional[float]]) -> dict:
    p = np.asarray([x for x in pos if x is not None], dtype=float)
    n = np.asarray([x for x in neg if x is not None], dtype=float)
    auc = None
    if len(p) and len(n):
        auc = float(((p[:, None] > n) + 0.5 * (p[:, None] == n)).mean())
    return dict(n_pos=len(pos), n_neg=len(neg),
                abstain_pos=len(pos) - len(p), abstain_neg=len(neg) - len(n),
                positive_mean=float(p.mean()) if len(p) else None,
                negative_mean=float(n.mean()) if len(n) else None,
                margin=(float(p.mean() - n.mean())
                        if len(p) and len(n) else None),
                roc_auc=auc)


def _match_score(q: ViewGraph, cand: ViewGraph, **kw) -> Tuple[
        Optional[float], Dict[str, float], float]:
    try:
        r = COR.match_pair(q.places, cand.places,
                           geoms_a=q.channels, geoms_b=cand.channels, **kw)
    except COR.NoCorrespondence:
        return None, {}, 0.0
    sc = r["scores"]
    by = {ch: float(sc.get("by_channel", {}).get(ch, 0.0))
          for ch in CHANNELS}
    return float(sc["combined"]), by, float(sc.get("coverage", 0.0))


def _pair_metrics(views: Dict[str, Dict[str, ViewGraph]],
                  same: List[Tuple[str, str]], cross: List[Tuple[str, str]],
                  qvar: str, cvar: str, **kw) -> Tuple[dict, dict]:
    """Evaluate same-cat pos and cross-cat neg pairs; return metrics/by_channel."""
    pos, neg = [], []
    pos_by = {ch: [] for ch in CHANNELS}
    neg_by = {ch: [] for ch in CHANNELS}
    low_pos, low_neg = [], []
    cov_all = []
    for pair_list, store, by_store, low_store in (
            (same, pos, pos_by, low_pos), (cross, neg, neg_by, low_neg)):
        for a, b in pair_list:
            score, by, cov = _match_score(
                views[a][qvar], views[b][cvar], **kw)
            store.append(score)
            cov_all.append(cov)
            for ch in CHANNELS:
                by_store[ch].append(by.get(ch))
            if cov < 0.5:
                low_store.append(score)
    metrics = _summarize(pos, neg)
    per_ch = {ch: _summarize(pos_by[ch], neg_by[ch]) for ch in CHANNELS}
    metrics["low_coverage_same_mean"] = (
        float(np.mean([x for x in low_pos if x is not None]))
        if any(x is not None for x in low_pos) else None)
    metrics["low_coverage_cross_mean"] = (
        float(np.mean([x for x in low_neg if x is not None]))
        if any(x is not None for x in low_neg) else None)
    metrics["low_coverage_same_n"] = len(low_pos)
    metrics["low_coverage_cross_n"] = len(low_neg)
    metrics["mean_coverage"] = float(np.mean(cov_all)) if cov_all else 0.0
    return metrics, per_ch


# ----------------------------------------------------- result blocks
def run_v1_v2(cache_dir: Path, eth: Path, confirm: Dict[str, List[Path]],
              size: int, per_category: int, max_cross: int) -> dict:
    same, cross = _make_pairs(confirm, max_cross)
    out: Dict[str, Any] = {"pairs": {"same": len(same), "cross": len(cross)}}
    for version in ("v1", "v2"):
        views = _selected_views(cache_dir, eth, confirm, size,
                                ("base", "rot90"),
                                descriptor_version=version)
        combined, per_channel = _pair_metrics(
            views, same, cross, "base", "rot90")
        arms: Dict[str, dict] = {"combined": combined}
        for ch in CHANNELS:
            m, _ = _pair_metrics(
                views, same, cross, "base", "rot90",
                active_channels=(ch,))
            arms["single_" + ch] = m
        out[version] = {
            "dims": CT.readout_dims_for(version),
            "combined": arms["combined"],
            "by_channel_joint": per_channel,
            "single_channel": {ch: arms["single_" + ch] for ch in CHANNELS},
            "bag_reference": None,
        }
        print("[v1/v2] %s done: pos=%.4f neg=%.4f margin=%.4f auc=%s"
              % (version,
                 arms["combined"]["positive_mean"] or float("nan"),
                 arms["combined"]["negative_mean"] or float("nan"),
                 arms["combined"]["margin"] or float("nan"),
                 arms["combined"]["roc_auc"]), flush=True)
    out["comparison"] = {
        "v1_minus_v2_combined_margin": (
            (out["v1"]["combined"]["margin"] or 0.0)
            - (out["v2"]["combined"]["margin"] or 0.0)),
        "note": ("v2 removes v1 corner/junction node flags, shading/fold "
                 "channels, curvature slots and spatial a*/b* detail; "
                 "use single_channel blocks to see which channel pays."),
    }
    return out


def run_constancy(cache_dir: Path, eth: Path, confirm: Dict[str, List[Path]],
                  size: int, per_category: int, max_cross: int) -> dict:
    # Use the first N objects per category (default 2 -> >= 2/category).
    sub = {cat: folders[:max(2, per_category)]
           for cat, folders in confirm.items()}
    same, cross = _make_pairs(sub, max_cross)
    out: Dict[str, Any] = {}
    for mode in ("none", "grey_world", "retinex"):
        views = _selected_views(cache_dir, eth, sub, size,
                                ("base", "warm", "clutter"),
                                descriptor_version="v2",
                                colour_constancy=mode)
        # Record whether clutter gating abstained on cluttered frames.
        eff = {}
        for label, vv in views.items():
            for v in ("base", "warm", "clutter"):
                vg = vv[v]
                eff.setdefault(v, {})
                c = str(getattr(vg.places, "colour_constancy", "?"))
                eff[v][c] = eff[v].get(c, 0) + 1
        block = {"effective_constancy_counts": eff}
        for vname in ("base", "warm", "clutter"):
            block[vname] = _pair_metrics(
                views, same, cross, "base", vname,
                proposal_pool="trimmed")[0]
        out[mode] = block
        print("[constancy] %s done" % mode, flush=True)
    return out


def run_coverage_proposal(cache_dir: Path, eth: Path,
                          confirm: Dict[str, List[Path]], size: int,
                          max_cross: int) -> dict:
    same, cross = _make_pairs(confirm, max_cross)
    views = _selected_views(cache_dir, eth, confirm, size,
                            ("base", "rot90"), descriptor_version="v2")
    out: Dict[str, Any] = {}
    # coverage_mode comparison
    cov = {}
    for mode in ("multiply", "separate"):
        m, _ = _pair_metrics(views, same, cross, "base", "rot90",
                             proposal_pool="trimmed", coverage_mode=mode)
        cov[mode] = m
    out["coverage_mode"] = cov
    # proposal_pool x vote_mode
    pv = {}
    for pool in ("trimmed", "joint"):
        for vote in ("joint", "per_channel"):
            m, _ = _pair_metrics(views, same, cross, "base", "rot90",
                                 proposal_pool=pool, vote_mode=vote)
            pv["%s/%s" % (pool, vote)] = m
    out["proposal_vote"] = pv
    print("[coverage/proposal] done", flush=True)
    return out


def run_motif(cache_dir: Path, eth: Path,
              fit: Dict[str, Path],
              confirm: Dict[str, List[Path]], size: int,
              max_cross: int) -> dict:
    # Fit MotifModel on FIT objects only, v2 geometry.
    items = []
    for label, folder in sorted(fit.items()):
        cat = label.split("_")[1]
        for vname in ("base", "rot90", "warm"):
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            vg = load_or_build_view(cache_dir, path, label, vname, size=size,
                                    descriptor_version="v2")
            items.append((label, "%s:%s" % (label, vname),
                          vg.places, vg.channels))
    motif_model = MO.MotifModel.fit(
        items, min_views=2, vsim=None, max_edges_per_center=2)
    same, cross = _make_pairs(confirm, max_cross)
    views = _selected_views(cache_dir, eth, confirm, size,
                            ("base", "rot90"), descriptor_version="v2")
    off, _ = _pair_metrics(views, same, cross, "base", "rot90",
                           proposal_pool="trimmed")
    on, _ = _pair_metrics(views, same, cross, "base", "rot90",
                          proposal_pool="trimmed", motif_model=motif_model,
                          motif_max_edges=2)
    return {
        "motif_weights": len(motif_model.weights),
        "motif_off": off,
        "motif_on": on,
        "margin_delta": ((on["margin"] or 0.0) - (off["margin"] or 0.0)),
    }


# --------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.per_category < 2:
        raise SystemExit("--per-category must be >= 2 (same-category check "
                         "requires more than one object per category)")
    size = int(args.size)
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else cache_dir / "results.json"
    eth = _find_eth80(args.eth_path)
    fit, confirm = _split_selection(eth, args.per_category)
    print("[setup] ETH-80=%s fit=%d confirm=%d categories=%d"
          % (eth, len(fit), sum(len(v) for v in confirm.values()), len(confirm)),
          flush=True)

    fit_info = calibrate_v2_fit(eth, cache_dir, size, fit, args.refit_v2)
    results: Dict[str, Any] = {
        "build": "F",
        "eth_path": str(eth),
        "size": size,
        "fit_objects": sorted(fit),
        "confirm_objects": {c: [f.name for f in fs]
                            for c, fs in confirm.items()},
        "v2_fit": fit_info,
        "v1_v2": run_v1_v2(cache_dir, eth, confirm, size,
                           args.per_category, args.max_cross),
        "coverage_proposal": run_coverage_proposal(
            cache_dir, eth, confirm, size, args.max_cross),
    }
    if not args.skip_constancy:
        results["constancy"] = run_constancy(
            cache_dir, eth, confirm, size, args.constancy_per_category,
            args.max_cross)
    if not args.skip_motif:
        results["motif_v2"] = run_motif(
            cache_dir, eth, fit, confirm, size, args.max_cross)
    results["followup_hook"] = {
        "note": ("After v2 settles, compare global 2D affine assignment "
                 "(assign_mode='hungarian') vs soft/local non-rigid matching "
                 "(sinkhorn / local warp) on 3D out-of-plane turns "
                 "000-000 -> 090-022.")
    }
    _json_write(out_path, results)
    print("[done] wrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
