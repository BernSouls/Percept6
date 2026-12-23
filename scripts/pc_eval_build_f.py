#!/usr/bin/env python3
"""Build F2 PC handoff runner: one atomic FIT-only v2 calibration + 2 fast
diagnostics + compact same-category smoke check.

This script is intentionally compact and disk-cached.  It does NOT run
multi-axis sweeps.  A non-time-limited PC run does exactly:

1. ONE atomic v2 FIT-only calibration on ``eth_1_1..eth_8_1`` (strictly
   disjoint from CONFIRM): fits ``READOUT_SCALES_V2`` and
   ``READOUT_TEMPERATURE_V2``, then fits weighted-PAVA ``LLR(coverage)`` and
   ``LLR(dustbin)`` at ``c_out = 0`` from same-category + cross-category FIT
   pairs and writes ``fit_v2.json``.
2. Phase 3 Diagnostic #1 -- Motif ``|LLR|`` distribution fitted on FIT;
   recommends parking motifs if ``|LLR| ~ 0``.
3. Phase 3 Diagnostic #2 -- post-affine residual distribution on confirm
   same-object 000-000 -> 090-022 turns: quantifies plane vs smooth depth vs
   occlusion discontinuity residuals to size ``dorsal.orbit_depth`` / bounded
   local warp follow-up.
4. Compact same-category smoke check (``--per-category 3``): per-channel +
   combined correlation matrix (COLOUR<->SURFACE and BOUNDARY<->STRUCTURE
   decorrelation) and ``vote_conflict`` rate.

Example (from the repository root):

    python scripts/pc_eval_build_f.py --cache-dir pc_eval_build_f_cache \
        --size 128 --per-category 3

All image-derived views and geometries are cached under ``--cache-dir``;
repeated runs reuse them and reuse ``fit_v2.json`` unless ``--refit-v2``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as CT                   # noqa: E402
from matching.m70 import calibration as CAL                          # noqa: E402
from matching.m70 import continuity as CON                           # noqa: E402
from matching.m70 import correspondence as COR                      # noqa: E402
from matching.m70 import diagnostics as DIAG                        # noqa: E402
from matching.m70 import evaluation as EV                           # noqa: E402
from matching.m70 import frontend                                   # noqa: E402
from matching.m70 import motifs as MO                               # noqa: E402
from matching.m70 import digests as DG                               # noqa: E402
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
                    help="disk cache directory for images, views and fit_v2.json")
    ap.add_argument("--out", default=None,
                    help="results JSON (default: <cache-dir>/results.json)")
    ap.add_argument("--eth-path", default=None,
                    help="ETH-80 directory (default: ETH80_PATH/auto)")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--per-category", type=int, default=3,
                    help="confirm objects per category for smoke check "
                         "(default 3; must be >= 2)")
    ap.add_argument("--max-pairs", type=int, default=64,
                    help="deterministic cap on same-category smoke pairs")
    ap.add_argument("--refit-v2", action="store_true",
                    help="refit FIT-only v2 calibration even if fit_v2.json exists")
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
    if per_category < 2:
        raise ValueError("--per-category must be >= 2")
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
    else:
        raise ValueError("unknown variant %r" % (variant,))
    Image.fromarray(img).save(path)
    return path, label


def _code_digests() -> Dict[str, str]:
    """[Build F3 / #9] live code provenance digests for cache keys.

    ``digests.provenance`` stamps settings + frontend + the artifact-kind
    code digest.  Cache entries keyed WITHOUT these (the old behaviour)
    were silently reused after perception/placemap/continuity edits --
    the exact stale-cache failure mode that makes a PC run lie.
    """
    try:
        return dict(DG.provenance(kind="code"))
    except Exception:
        return {"m70_code_digest": DG.m70_code_digest()}


def _places_cache_key(label: str, variant: str, size: int,
                      colour_constancy: Optional[str],
                      surface_lum_only: bool,
                      descriptor_version: str,
                      code_digests: Optional[Dict[str, str]] = None) -> str:
    return _sha1(dict(label=label, variant=variant, size=size,
                      colour_constancy=colour_constancy,
                      surface_lum_only=bool(surface_lum_only),
                      descriptor_version=descriptor_version,
                      code_digests=(code_digests
                                    if code_digests is not None
                                    else _code_digests())))


def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: Optional[str] = None,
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
                       colour_constancy: Optional[str] = None,
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1") -> ViewGraph:
    pm = load_or_build_places(
        cache_dir, path, label, variant, size=size,
        colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    scales = CT.readout_scales_for(descriptor_version)
    temps = CT.readout_temperature_for(descriptor_version)
    #: [Build F3 / #9] geoms key carries the edge-graph mode + descriptor
    #: version + code digests (was: scales/temps only -- stale geometries
    #: survived continuity/perception edits).
    key = _sha1(dict(label=label, variant=variant, size=size,
                     edge_graph_mode="hybrid",
                     colour_constancy=colour_constancy,
                     surface_lum_only=bool(surface_lum_only),
                     descriptor_version=descriptor_version,
                     scales=scales, temps=temps,
                     code_digests=_code_digests()))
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


def _apply_v2_fit(fit: Dict[str, Any]) -> CAL.CalibratedLLRProfile:
    scales = fit.get("scales", fit.get("READOUT_SCALES_V2"))
    temps = fit.get("temps", fit.get("READOUT_TEMPERATURE_V2"))
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS_V2.get(ch, {})
        vals = []
        for k, raw in enumerate(scales[ch]):
            vals.append(max(float(raw), float(floors.get(k, 0.0)), 1e-6))
        CT.READOUT_SCALES_V2[ch] = tuple(vals)
        CT.READOUT_TEMPERATURE_V2[ch] = float(temps[ch])
    cov = fit.get("coverage_llr")
    dust = fit.get("dustbin_llr")
    if not isinstance(cov, dict) or not isinstance(dust, dict):
        raise ValueError("fit_v2.json missing PAVA coverage_llr/dustbin_llr")
    return CAL.CalibratedLLRProfile.from_dict(
        {"coverage": cov, "dustbin": dust})


# ------------------------------------------- 1. FIT-only v2 calibration
def _dim_agreement_mean(d2: np.ndarray, temp: float) -> float:
    return float(np.mean(np.exp(-d2 / max(temp, 1e-12))))


def _match_v2_pair(ga: ViewGraph, gb: ViewGraph, *,
                   llr_profile=None) -> Optional[Dict[str, Any]]:
    try:
        return COR.match_pair(
            ga.places, gb.places, geoms_a=ga.channels, geoms_b=gb.channels,
            vote_mode="per_channel", llr_profile=llr_profile,
            c_out=(0.0 if llr_profile is not None else None))
    except COR.NoCorrespondence:
        return None


def calibrate_v2_fit(eth: Path, cache_dir: Path, size: int,
                     fit: Dict[str, Path], refit: bool) -> Dict[str, Any]:
    fp = cache_dir / "fit_v2.json"
    _fit_key = dict(size=int(size), code_digests=_code_digests())
    if fp.exists() and not refit:
        try:
            data = json.loads(fp.read_text("utf-8"))
            #: [Build F3 / #9] a stored fit is reusable ONLY for the same
            #: (size, code) key it was written under.
            if data.get("cache_key") != _fit_key:
                raise ValueError("fit_v2.json cache_key mismatch")
            _apply_v2_fit(data)
            print("[fit] loaded FIT-only v2 calibration from %s" % fp)
            return data
        except (ValueError, KeyError):
            print("[fit] stale/incomplete %s -> refitting" % fp)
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
    base_fit = {"scales": scales, "temps": temps}
    # Apply scales/temps before building scored FIT geometries.
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS_V2.get(ch, {})
        CT.READOUT_SCALES_V2[ch] = tuple(
            max(float(x), float(floors.get(k, 0.0)), 1e-6)
            for k, x in enumerate(scales[ch]))
        CT.READOUT_TEMPERATURE_V2[ch] = float(temps[ch])

    # Build FIT views (base/rot90/warm) with the fitted scales/temps.
    views: Dict[Tuple[str, str], ViewGraph] = {}
    for label, folder in sorted(fit.items()):
        cat = label.split("_")[1]
        for vname in ("base", "rot90", "warm"):
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            views[(label, vname)] = load_or_build_view(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v2")
    # Same-category FIT pairs = same FIT object across views; cross-object
    # FIT pairs = different FIT objects.  Never uses CONFIRM/EVAL.
    pair_specs: List[Tuple[str, str, str, str, bool]] = []
    for label in labels:
        pair_specs.append((label, "base", label, "rot90", True))
        pair_specs.append((label, "base", label, "warm", True))
        pair_specs.append((label, "rot90", label, "warm", True))
    #: [Build F3 / #9] symmetric cross-object pairing over ALL view
    #: combinations (was base-base only): the coverage/dustbin negative
    #: class must see rot90/warm view effects too.
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            for va in ("base", "rot90", "warm"):
                for vb in ("base", "rot90", "warm"):
                    pair_specs.append((a, va, b, vb, False))

    cov_vals: List[float] = []
    cov_labels: List[bool] = []
    cov_oa: List[str] = []
    cov_ob: List[str] = []
    q_vals: List[float] = []
    q_labels: List[bool] = []
    q_oa: List[str] = []
    q_ob: List[str] = []
    n_same = n_cross = 0
    for la, va, lb, vb, same in pair_specs:
        res = _match_v2_pair(views[(la, va)], views[(lb, vb)])
        if res is None:
            continue
        scores = res["scores"]
        cov_vals.append(float(scores["coverage"]))
        cov_labels.append(bool(same))
        cov_oa.append(la)
        cov_ob.append(lb)
        if same:
            n_same += 1
        else:
            n_cross += 1
        #: [Build F3 / #9] dustbin LLR is fitted on ALL FEASIBLE candidate
        #: pairs (the assignment's candidate distribution), not only the
        #: Hungarian survivors (`pair_qualities`) -- fitting on survivors
        #: truncates the negative class at exactly the dustbin's job.
        _cand = res.get("candidate_qualities") or res.get("pair_qualities", ())
        for q in _cand:
            q_vals.append(float(q))
            q_labels.append(bool(same))
            q_oa.append(la)
            q_ob.append(lb)
    if not cov_vals or n_same == 0 or n_cross == 0:
        raise RuntimeError("FIT LLR calibration needs same and cross FIT pairs")
    coverage_curve = CAL.fit_coverage_llr(
        cov_vals, cov_labels, cov_oa, cov_ob)
    dustbin_curve = CAL.fit_dustbin_llr(
        q_vals, q_labels, q_oa, q_ob) if q_vals else CAL.LLRCurve.neutral(
            CAL.DUSTBIN_CHANNEL, CAL.DUSTBIN_RELATION)
    out = dict(
        cache_key=_fit_key,
        status="fit_only_calibrated_atomic_v2",
        fit_objects=labels,
        fit_folders=[str(fit[k]) for k in labels],
        fit_scope="eth_1_1..eth_8_1 (strictly disjoint from CONFIRM)",
        descriptor_dims=dict(CT.READOUT_DIMS_V2),
        scales=scales, temps=temps,
        READOUT_SCALES_V2=scales, READOUT_TEMPERATURE_V2=temps,
        c_out=0.0,
        coverage_llr=coverage_curve.as_dict(),
        dustbin_llr=dustbin_curve.as_dict(),
        calibration_pairs=dict(
            same_category_fit_pairs=n_same,
            cross_category_fit_pairs=n_cross,
            coverage_values=len(cov_vals),
            dustbin_candidate_values=len(q_vals),
            dustbin_statistic_source=("all feasible candidate pairs "
                                      "(candidate_qualities)"),
            same_category_definition=("same FIT object across base/rot90/warm "
                                      "views; FIT has one object/category"),
            cross_category_definition="different FIT objects/categories"),
        dustbin=dict(c_out=0.0, statistic="pair_quality in [0,1]",
                     cost="-LLR(pair_quality) at c_out=0; no uncalibrated "
                          "topology penalty"),
        coverage_hook="logit(base) + LLR(coverage) after fusion; no multiply/floor",
        provisional_on_same_category_lookalikes=True,
        same_category_caveat=(
            "FIT has one object per category: same-category pairs are same "
            "FIT-object view pairs (base<->rot90/warm), cross-category pairs "
            "are different FIT objects. Treat this first fit_v2.json as "
            "provisional until recalibrated on multi-object same-category "
            "pairs (e.g. apple1 vs apple2)."),
        note="FIT-only (eth_*_1); no CONFIRM/EVAL outcomes used")
    _json_write(fp, out)
    print("[fit] wrote FIT-only atomic v2 calibration to %s (temps=%s)"
          % (fp, {k: round(v, 4) for k, v in temps.items()}))
    return out


# ----------------------------------- 2. Phase 3 Diagnostic #1: motifs
def _quantiles(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray([float(v) for v in vals if np.isfinite(float(v))],
                   dtype=np.float64)
    if not a.size:
        return dict(n=0, median=0.0, p90=0.0, p95=0.0, max=0.0)
    return dict(n=int(a.size), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)),
                p95=float(np.percentile(a, 95)),
                max=float(a.max()))


def motif_pair_llr(keys_by_view: Dict[Tuple[str, str], Any], *,
                   views: Sequence[str] = ("base", "rot90", "warm")
                   ) -> Dict[str, Any]:
    """Real motif LLR from FIT same-object vs different-object pairs.

    For every FIT pair compute motif-key Jaccard agreement in [0,1], then fit
    a calibrated PAVA LLR curve with ``calibration.fit_evidence``.  Generic
    motifs present in all objects give no same-vs-different separation, so
    the curve stays near zero (unlike a recurrence-weight log-odds proxy).
    """
    labels = sorted({lab for lab, _v in keys_by_view})
    specs: List[Tuple[str, str, str, str, bool]] = []
    for label in labels:
        present = [v for v in views if (label, v) in keys_by_view]
        for va, vb in combinations(present, 2):
            specs.append((label, va, label, vb, True))
    #: [Build F3 / #9] SYMMETRIC cross-object pairing: every ordered
    #: (va, vb) view combination across different objects (was base-base
    #: only, so the negative class never saw rot90/warm view effects).
    if all((lab, "base") in keys_by_view for lab in labels):
        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                for va in views:
                    for vb in views:
                        if (a, va) in keys_by_view and (b, vb) in keys_by_view:
                            specs.append((a, va, b, vb, False))
    vals: List[float] = []
    labs: List[bool] = []
    oa: List[str] = []
    ob: List[str] = []
    same_vals: List[float] = []
    diff_vals: List[float] = []
    for la, va, lb, vb, same in specs:
        ka = set(keys_by_view[(la, va)])
        kb = set(keys_by_view[(lb, vb)])
        union = ka | kb
        val = (len(ka & kb) / float(len(union))) if union else 0.0
        vals.append(float(val))
        labs.append(bool(same))
        oa.append(la)
        ob.append(lb)
        (same_vals if same else diff_vals).append(float(val))
    if not vals or not same_vals or not diff_vals:
        curve = CAL.LLRCurve.neutral("MOTIF", "pair_key_jaccard")
    else:
        curve = CAL.fit_evidence(vals, labs, oa, ob,
                                 "MOTIF", "pair_key_jaccard")
    q = _quantiles([abs(float(x)) for x in curve.llr])
    by_viewpair: Dict[str, Dict[str, Any]] = {}
    for (la, va, lb, vb, same), val in zip(specs, vals):
        bk = "%s:%s|%s" % (va, vb, "same" if same else "cross")
        by_viewpair.setdefault(bk, []).append(float(val))
    breakdown = {k: dict(n=len(v), mean=float(np.mean(v)))
                 for k, v in sorted(by_viewpair.items())}
    return dict(
        llr_curve=curve.as_dict(),
        abs_llr_distribution=q,
        n_same_pairs=int(len(same_vals)),
        n_cross_pairs=int(len(diff_vals)),
        jaccard_by_viewpair=breakdown,
        mean_motif_jaccard_same=(float(np.mean(same_vals))
                                 if same_vals else None),
        mean_motif_jaccard_cross=(float(np.mean(diff_vals))
                                  if diff_vals else None),
        n_pairs=int(len(vals)))


def diagnose_motif_llr(eth: Path, cache_dir: Path, size: int,
                       fit: Dict[str, Path],
                       fit_data: Dict[str, Any]) -> Dict[str, Any]:
    """Diagnostic #1: real FIT same-vs-different motif LLR distribution."""
    fit_views = []
    keys_by_view: Dict[Tuple[str, str], Any] = {}
    for label, folder in sorted(fit.items()):
        cat = label.split("_")[1]
        for vname in ("base", "rot90", "warm"):
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            vg = load_or_build_view(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v2")
            fit_views.append((label, "%s:%s" % (label, vname),
                              vg.places, vg.channels))
            motifs = MO.extract_motifs(vg.places, vg.channels)
            keys_by_view[(label, vname)] = {m.key for m in motifs}
    model = MO.MotifModel.fit(fit_views, min_views=2)
    #: [Build F3 / #9] the LLR is over the keys the MotifModel actually
    #: carries (recurrence-weight > 0), not every extracted key --
    #: unfiltered keys include single-view flukes the model never uses.
    _live = {k for k, w in model.weights.items() if float(w) > 0.0}
    keys_by_view = {kk: (vv & _live) for kk, vv in keys_by_view.items()}
    stats = motif_pair_llr(keys_by_view)
    q = stats["abs_llr_distribution"]
    recommend_park = (q["n"] == 0 or q["p95"] <= 0.05
                      or q["max"] <= 0.10)
    return dict(
        diagnostic="phase3_motif_llr_on_FIT",
        source="MotifModel.fit + calibration.fit_evidence on FIT "
               "base/rot90/warm pairs",
        n_motif_keys=int(len(model.weights)),
        motif_pair_llr=stats,
        n_same_pairs=stats["n_same_pairs"],
        n_cross_pairs=stats["n_cross_pairs"],
        mean_motif_jaccard_same=stats["mean_motif_jaccard_same"],
        mean_motif_jaccard_cross=stats["mean_motif_jaccard_cross"],
        llr_curve=stats["llr_curve"],
        abs_llr_distribution=q,
        llr_definition=("calibration.fit_evidence PAVA LLR of FIT "
                        "same-object vs different-object motif key Jaccard"),
        recommend_park_motif=bool(recommend_park),
        interpretation=("|LLR| ~ 0: park motif wiring"
                        if recommend_park else
                        "non-trivial FIT same-vs-different motif |LLR|: "
                        "keep wiring"))


# --------------------------- 3. Phase 3 Diagnostic #2: residual distributions
def _smoke_views(cache_dir: Path, eth: Path,
                 confirm: Dict[str, List[Path]], size: int
                 ) -> Dict[Tuple[str, str], ViewGraph]:
    views: Dict[Tuple[str, str], ViewGraph] = {}
    for cat, folders in confirm.items():
        for folder in folders:
            label = "eth_%s_%s" % (cat, folder.name)
            for variant in ("base", "rot90"):
                path, _ = _variant_image(eth, cat, folder, variant, size,
                                         cache_dir)
                views[(label, variant)] = load_or_build_view(
                    cache_dir, path, label, variant, size=size,
                    descriptor_version="v2")
    return views


def _classify_residual(norm_vals: Sequence[float]) -> str:
    a = np.asarray(norm_vals, dtype=np.float64)
    if not a.size:
        return "unobservable"
    p90 = float(np.percentile(a, 90))
    mx = float(a.max())
    if p90 <= 0.02:
        return "plane"
    if p90 <= 0.10 and mx <= 0.25:
        return "smooth_depth"
    return "occlusion_discontinuity"


def diagnose_post_affine_residual(views: Dict[Tuple[str, str], ViewGraph],
                                  labels: Sequence[str], *,
                                  llr_profile=None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Diagnostic #2 on confirm same-object base -> rot90 turns."""
    rows: List[Dict[str, Any]] = []
    all_norms: List[float] = []
    counts = {"plane": 0, "smooth_depth": 0, "occlusion_discontinuity": 0,
              "unobservable": 0}
    match_cache: List[Dict[str, Any]] = []
    for label in labels:
        if (label, "base") not in views or (label, "rot90") not in views:
            continue
        res = _match_v2_pair(views[(label, "base")],
                             views[(label, "rot90")],
                             llr_profile=llr_profile)
        if res is None:
            counts["unobservable"] += 1
            continue
        rep = DIAG.post_affine_residual_report(
            views[(label, "base")].places, views[(label, "rot90")].places,
            res["alignment"], a_matrix=res.get("a_matrix"),
            translation=res.get("translation"),
            source_center=res.get("a_center"))
        if not rep.get("observable"):
            counts["unobservable"] += 1
            rows.append(dict(label=label, observable=False,
                             reason=rep.get("reason")))
            continue
        norms = [float(r["norm_normalized"]) for r in rep["pairs"]]
        all_norms.extend(norms)
        cls = _classify_residual(norms)
        counts[cls] += 1
        rows.append(dict(
            label=label, observable=True, residual_class=cls,
            n_pairs=int(rep["n_pairs"]),
            median_norm=float(rep["normalized"]["median"]),
            p90_norm=float(rep["normalized"]["p90"]),
            max_norm=float(rep["normalized"]["max"]),
            frac_gt_5pct=float(rep["normalized"]["frac_gt_threshold"])))
        match_cache.append(res)
    n_obs = sum(counts[k] for k in ("plane", "smooth_depth",
                                    "occlusion_discontinuity"))
    frac = {k: (float(counts[k]) / n_obs if n_obs else 0.0)
            for k in counts}
    rec = []
    if frac["smooth_depth"] > 0.20:
        rec.append("wire bounded local warp / smooth depth residual")
    if frac["occlusion_discontinuity"] > 0.10:
        rec.append("wire dorsal.orbit_depth for discontinuity residual")
    if not rec:
        rec.append("global affine adequate on FIT/CONFIRM turns; defer "
                   "orbit_depth / local warp")
    out = dict(
        diagnostic="phase3_post_affine_residual_distribution",
        scope="confirm same-object 000-000 -> 090-022 turns",
        n_pairs_observable=int(n_obs),
        class_counts=counts,
        class_fractions=frac,
        residual_norm_distribution=_quantiles(all_norms),
        per_pair=rows,
        recommendation=rec)
    return out, match_cache


# --------------------------- 4. compact same-category smoke check
def _sample_pairs(seq: Sequence[Any], cap: int) -> List[Any]:
    if cap <= 0 or len(seq) <= cap:
        return list(seq)
    idx = np.linspace(0, len(seq) - 1, int(cap)).astype(int)
    return [seq[int(i)] for i in idx]


def smoke_same_category(views: Dict[Tuple[str, str], ViewGraph],
                        confirm: Dict[str, List[Path]], *,
                        max_pairs: int,
                        llr_profile=None) -> Dict[str, Any]:
    labels = ["eth_%s_%s" % (cat, f.name)
              for cat, fs in confirm.items() for f in fs]
    specs: List[Tuple[str, str, str, str]] = []
    for cat, folders in confirm.items():
        cats_labels = ["eth_%s_%s" % (cat, f.name) for f in folders]
        for i, la in enumerate(cats_labels):
            for lb in cats_labels[i + 1:]:
                for va, vb in (("base", "base"), ("base", "rot90"),
                               ("rot90", "base"), ("rot90", "rot90")):
                    specs.append((la, va, lb, vb))
    specs = _sample_pairs(specs, max_pairs)
    names = list(CHANNELS) + ["COMBINED"]
    vecs: Dict[str, List[float]] = {n: [] for n in names}
    conflicts: List[float] = []
    n_ok = 0
    for la, va, lb, vb in specs:
        res = _match_v2_pair(views[(la, va)], views[(lb, vb)],
                             llr_profile=llr_profile)
        if res is None:
            continue
        sc = res["scores"]
        for ch in CHANNELS:
            vecs[ch].append(float(sc["by_channel"][ch]))
        vecs["COMBINED"].append(float(sc["combined"]))
        #: [Build F3 / #9] vote_conflict is already a raw [0, 1] fraction
        #: (differing channels / all channels); average it RAW.
        conflicts.append(float(res.get("vote_conflict") or 0.0))
        n_ok += 1
    mat = np.zeros((len(names), len(names)), dtype=np.float64)
    for i in range(len(names)):
        for j in range(len(names)):
            a = np.asarray(vecs[names[i]], dtype=np.float64)
            b = np.asarray(vecs[names[j]], dtype=np.float64)
            if a.size >= 2 and float(np.std(a)) > 1e-12 and float(np.std(b)) > 1e-12:
                mat[i, j] = float(np.corrcoef(a, b)[0, 1])
            else:
                mat[i, j] = 1.0 if i == j else 0.0
    idx = {n: k for k, n in enumerate(names)}
    checks = {
        "COLOUR_vs_SURFACE_abs_corr": abs(float(mat[idx["COLOUR"], idx["SURFACE"]])),
        "BOUNDARY_vs_STRUCTURE_abs_corr": abs(float(mat[idx["BOUNDARY"], idx["STRUCTURE"]])),
        "COLOUR_vs_SURFACE_decorrelated": abs(float(mat[idx["COLOUR"], idx["SURFACE"]])) < 0.5,
        "BOUNDARY_vs_STRUCTURE_decorrelated": abs(float(mat[idx["BOUNDARY"], idx["STRUCTURE"]])) < 0.5,
    }
    return dict(
        smoke="same_category_confirm",
        per_category=int(len(next(iter(confirm.values())))) if confirm else 0,
        n_objects=len(labels),
        n_pairs_requested=len(specs),
        n_pairs_matched=n_ok,
        correlation_labels=names,
        correlation_matrix=np.round(mat, 4).tolist(),
        decorrelation_checks=checks,
        vote_conflict_rate=(float(np.mean(conflicts)) if conflicts else None),
        vote_conflict_median=(float(np.median(conflicts))
                              if conflicts else None),
        vote_conflict_count=int(sum(1 for c in conflicts if c > 0)),
        vote_conflict_sum=float(sum(conflicts)),
        llr_profile_applied=bool(llr_profile is not None),
        c_out=(0.0 if llr_profile is not None else 0.5))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    eth = _find_eth80(args.eth_path)
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out) if args.out else cache_dir / "results.json"
    fit, confirm = _split_selection(eth, args.per_category)
    print("[setup] ETH-80=%s FIT=%d confirm_categories=%d per_category=%d"
          % (eth, len(fit), len(confirm), args.per_category))

    fit_data = calibrate_v2_fit(eth, cache_dir, args.size, fit, args.refit_v2)
    profile = _apply_v2_fit(fit_data)
    print("[fit] coverage LLR |knots|=%d dustbin LLR |knots|=%d c_out=0"
          % (len(fit_data["coverage_llr"]["llr"]),
             len(fit_data["dustbin_llr"]["llr"])))

    motif_diag = diagnose_motif_llr(eth, cache_dir, args.size, fit, fit_data)
    print("[diag1] motif |LLR| median=%.4f p95=%.4f max=%.4f park=%s"
          % (motif_diag["abs_llr_distribution"]["median"],
             motif_diag["abs_llr_distribution"]["p95"],
             motif_diag["abs_llr_distribution"]["max"],
             motif_diag["recommend_park_motif"]))

    views = _smoke_views(cache_dir, eth, confirm, args.size)
    confirm_labels = ["eth_%s_%s" % (cat, f.name)
                      for cat, fs in confirm.items() for f in fs]
    residual_diag, _ = diagnose_post_affine_residual(
        views, confirm_labels, llr_profile=profile)
    print("[diag2] post-affine residual classes=%s norm_median=%.4f "
          "norm_p90=%.4f"
          % (residual_diag["class_fractions"],
             residual_diag["residual_norm_distribution"]["median"],
             residual_diag["residual_norm_distribution"]["p90"]))

    smoke = smoke_same_category(views, confirm, max_pairs=args.max_pairs,
                                llr_profile=profile)
    print("[smoke] pairs=%d vote_conflict_rate=%s COLOUR-SURFACE=%.3f "
          "BOUNDARY-STRUCTURE=%.3f"
          % (smoke["n_pairs_matched"], smoke["vote_conflict_rate"],
             smoke["decorrelation_checks"]["COLOUR_vs_SURFACE_abs_corr"],
             smoke["decorrelation_checks"]["BOUNDARY_vs_STRUCTURE_abs_corr"]))

    out = dict(
        schema="pc_eval_build_f2_v1",
        engine=dict(descriptor_version="v2", dims=dict(CT.READOUT_DIMS_V2),
                    c_out_for_profile=0.0,
                    fit_v2_path=str(cache_dir / "fit_v2.json")),
        fit_calibration=fit_data,
        diagnostic_1_motif_llr=motif_diag,
        diagnostic_2_post_affine_residual=residual_diag,
        smoke_same_category=smoke)
    _json_write(out_path, out)
    print("[done] wrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
