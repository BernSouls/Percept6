#!/usr/bin/env python3
"""Build H PC runner: warm dilution fix, pose-known oracle, decouple check.

Reuses the Build G disjoint split (FIT objects 1-3, CONFIRM objects 4-6,
size=128) and the G FIT calibration (refit automatic on code-digest
change; STRUCTURE temperature is never touched -- see contracts).

On CONFIRM objects only, single clean arms (no knob sweeps):
  A. camera-free v2 (query_weighting=False) -- baseline + correlations.
  B. camera-free v2 + query_weighting=True (query_self_weights) -- the
     warm-dilution before/after.
  C. B + bounded local warp (inplane/oop).
  D. POSE-KNOWN ORACLE upper bound (clearly labelled, NEVER the headline):
     bundle3d.filter_candidates upstream + local warp + orbit_depth on
     000-000 -> 090-022.  In-plane rot90 has no elev-azim camera pose
     (roll is outside the model), so D is oop-only by construction.
  E. SURFACE[4:7]-neutralized diagnostic (scales -> inf for dims 4:7):
     within-class BOUNDARY<->SURFACE correlation + SURFACE top-1 check.

Also reports: warm effective_constancy counts, per-arm query channel
weights, pose-known allowed-pair statistics, orbit observable fractions.

Example:
    python scripts/pc_eval_build_h.py --eth-path /tmp/ETH-80-master \
        --cache-dir /tmp/pc_eval_h_cache --size 128 --workers 2
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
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

# [Build G] strictly disjoint multi-object split: FIT objects 1-3,
# CONFIRM objects 4-6 (per-category count still caps CONFIRM),
# objects 7-10 untouched.  "maps/" dirs are excluded by _category_folders.
FIT_FOLDERS = ("1", "2", "3")
CONFIRM_FOLDERS = ("4", "5", "6", "7", "8", "9", "10")
VARIANTS = ("base", "warm", "inplane", "oop")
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
                    help="confirm objects per category (objects 4..) "
                         "(default 3; must be >= 2)")
    ap.add_argument("--workers", type=int, default=2,
                    help="processes for parallel match scoring (1 = serial)")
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
    """[Build G] FIT = objects 1,2,3 per category; CONFIRM = 4,5,6,...

    Strictly disjoint: no folder appears on both sides.  ``maps/`` dirs are
    excluded by ``_category_folders``.  Exact object IDs are recorded in
    the results (fit_calibration.fit_objects / confirm_objects).
    """
    if per_category < 2:
        raise ValueError("--per-category must be >= 2")
    fit: Dict[str, Path] = {}
    confirm: Dict[str, List[Path]] = {}
    cats = sorted(c.name for c in eth.iterdir()
                  if c.is_dir() and _category_folders(eth, c.name))
    for cat in cats:
        folders = _category_folders(eth, cat)
        by_name = {f.name: f for f in folders}
        for fname in FIT_FOLDERS:
            if fname not in by_name:
                raise ValueError("missing FIT folder %s/%s" % (cat, fname))
            fit["eth_%s_%s" % (cat, fname)] = by_name[fname]
        picks = [by_name[n] for n in CONFIRM_FOLDERS if n in by_name]
        if len(picks) < per_category:
            raise ValueError("category %s has only %d confirm folders"
                             % (cat, len(picks)))
        confirm[cat] = picks[:per_category]
    # disjointness is structural (folder names differ); assert it anyway
    fit_names = {"%s/%s" % (lab.split("_")[1], lab.split("_")[2]) for lab in fit}
    conf_names = {"%s/%s" % (cat, f.name) for cat, fs in confirm.items() for f in fs}
    assert not (fit_names & conf_names), (fit_names & conf_names)
    return fit, confirm


# ------------------------------------------------------- image/view cache
def _variant_image(eth: Path, cat: str, folder: Path, variant: str,
                   size: int, cache_dir: Path) -> Tuple[Path, str]:
    """Variants: base (000-000), warm (synthetic cast of base), inplane
    (true in-plane 90-degree rotation of base), oop (the -090-022
    out-of-plane file; falls back to in-plane rotation when absent)."""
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
    elif variant == "oop":
        if rot_path is not None:
            with Image.open(rot_path) as im:
                img = np.asarray(im.convert("RGB").resize((size, size)))
        else:
            img = np.ascontiguousarray(np.rot90(base, 1))
    elif variant == "inplane":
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
                      code_digests: Optional[Dict[str, str]] = None,
                      load_size: Optional[int] = None) -> str:
    _d = dict(label=label, variant=variant, size=size,
              colour_constancy=colour_constancy,
              surface_lum_only=bool(surface_lum_only),
              descriptor_version=descriptor_version,
              code_digests=(code_digests
                            if code_digests is not None
                            else _code_digests()))
    if load_size is not None:
        #: [Build P] resized pixels are different evidence: the key
        #: must distinguish them (omitted when None so historical
        #: cache keys -- and ETH-80 behaviour -- are untouched).
        _d["load_size"] = int(load_size)
    return _sha1(_d)


def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: Optional[str] = None,
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1",
                         load_size: Optional[int] = None) -> PM.PlaceMap:
    #: [Build P] `load_size` (opt-in): resize pixels at load_view
    #: time.  Default None = historical native-res path, so ETH-80
    #: eval callers stay bit-identical; the CO3D adapter passes
    #: load_size=size to bound native-res memory.
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version,
                            load_size=load_size)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path), size=load_size)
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
                       descriptor_version: str = "v1",
                       load_size: Optional[int] = None) -> ViewGraph:
    pm = load_or_build_places(
        cache_dir, path, label, variant, size=size,
        colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version,
        load_size=load_size)
    scales = CT.readout_scales_for(descriptor_version)
    temps = CT.readout_temperature_for(descriptor_version)
    #: [Build F3 / #9] geoms key carries the edge-graph mode + descriptor
    #: version + code digests (was: scales/temps only -- stale geometries
    #: survived continuity/perception edits).
    _gd = dict(label=label, variant=variant, size=size,
               edge_graph_mode="hybrid",
               colour_constancy=colour_constancy,
               surface_lum_only=bool(surface_lum_only),
               descriptor_version=descriptor_version,
               scales=scales, temps=temps,
               code_digests=_code_digests())
    if load_size is not None:
        _gd["load_size"] = int(load_size)
    key = _sha1(_gd)
    fp = cache_dir / "geoms" / (key + ".json")
    if fp.exists():
        raw = json.loads(fp.read_text("utf-8"))
        geoms = {ch: CT.ChannelGeometry.from_dict(raw["channels"][ch])
                 for ch in CHANNELS}
        return ViewGraph(pm, geoms)
    view = frontend.load_view(str(path), size=load_size)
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


#: [Build H] epipolar band half-width as an extent fraction for the
#: pose-known oracle arm.  Calibrated on FIT same-object pairs: the
#: smallest width containing geometrically-consistent camera-free pairs
#: (containment -> 1.00 on eth_3_3/eth_4_3/eth_4_6); narrower (0.05)
#: excludes true mates through percept-centroid shift (top1 0.167).
POSE_WIDTH_EXTENT_FRAC = 0.2


def _match_v2_pair(ga: ViewGraph, gb: ViewGraph, *,
                   llr_profile=None, local_warp: bool = False,
                   orbit_views=None, query_weighting: bool = False,
                   pose_known_views=None) -> Optional[Dict[str, Any]]:
    try:
        return COR.match_pair(
            ga.places, gb.places, geoms_a=ga.channels, geoms_b=gb.channels,
            vote_mode="per_channel", llr_profile=llr_profile,
            c_out=(0.0 if llr_profile is not None else None),
            local_warp=bool(local_warp), orbit_views=orbit_views,
            query_weighting=bool(query_weighting),
            pose_known_views=pose_known_views,
            pose_band_width_extent_frac=POSE_WIDTH_EXTENT_FRAC)
    except COR.NoCorrespondence:
        return None


# ------------------------------------------------- parallel pair scoring
# Workers inherit the views/profile through fork globals (set below before
# Pool creation).  Tasks are (label_a, variant_a, label_b, variant_b,
# local_warp, orbit_views); records are plain dicts of floats/lists.
_WORKER_VIEWS: Dict[Tuple[str, str], ViewGraph] = {}
_WORKER_PROFILE = None


def _score_one(task) -> Dict[str, Any]:
    (la, va, lb, vb, warp, orbit_views, pose_views, qw) = task
    ga = _WORKER_VIEWS[(la, va)]
    gb = _WORKER_VIEWS[(lb, vb)]
    prof = _WORKER_PROFILE
    res = _match_v2_pair(ga, gb, llr_profile=prof, local_warp=bool(warp),
                         orbit_views=orbit_views,
                         query_weighting=bool(qw),
                         pose_known_views=pose_views)
    if res is None:
        return dict(ok=False)
    sc = res["scores"]
    rec: Dict[str, Any] = dict(
        ok=True,
        combined=float(sc["combined"]),
        coverage=float(sc.get("coverage", 0.0)),
        by_channel={ch: float(sc["by_channel"][ch]) for ch in CHANNELS},
        bag=float(EV.bag_score(ga.places, gb.places)),
        vote_conflict=(None if res.get("vote_conflict") is None
                       else float(res["vote_conflict"])),
        abstained_channels=list(sc.get("abstained_channels") or ()),
        candidate_qualities=[float(q) for q in
                             (res.get("candidate_qualities")
                              or res.get("pair_qualities") or ())],
        n_matched=int(res.get("n_matched", 0)))
    try:
        repd = DIAG.post_affine_residual_report(
            ga.places, gb.places, res["alignment"],
            a_matrix=res.get("a_matrix"), translation=res.get("translation"),
            source_center=res.get("a_center"))
        rec["residual_observable"] = bool(repd.get("observable"))
        rec["residual_median_norm"] = (
            float(repd["normalized"]["median"]) if repd.get("observable")
            else None)
    except Exception:
        rec["residual_observable"] = False
        rec["residual_median_norm"] = None
    lw = res.get("local_warp")
    rec["warp"] = (None if not lw else {
        k: lw.get(k) for k in ("median_disp_px", "max_disp_px",
                               "median_warped_residual_px",
                               "median_global_residual_px", "budget_px")})
    od = res.get("orbit_depth")
    rec["orbit"] = (None if not od else {
        "observable_frac": float(od.get("observable_frac", 0.0)),
        "n_observable": int(od.get("n_observable", 0))})
    qw = res.get("query_weights")
    _qwmap = (qw.get("channel_weights") or qw.get("weights") or {}) if qw else {}
    rec["query_weights"] = (None if not _qwmap else {
        ch: float(_qwmap.get(ch, 1.0)) for ch in CHANNELS})
    rec["pose_known"] = res.get("pose_known")
    return rec


def _score_tasks(tasks, views, profile, workers: int) -> List[Dict[str, Any]]:
    global _WORKER_VIEWS, _WORKER_PROFILE
    _WORKER_VIEWS = views
    _WORKER_PROFILE = profile
    if workers and int(workers) > 1 and len(tasks) > 1 \
            and mp.get_start_method() == "fork":
        with mp.Pool(processes=int(workers)) as pool:
            return pool.map(_score_one, list(tasks), chunksize=4)
    return [_score_one(t) for t in tasks]


def calibrate_v2_fit(eth: Path, cache_dir: Path, size: int,
                     fit: Dict[str, Path], refit: bool,
                     workers: int = 1) -> Dict[str, Any]:
    """[Build G] Multi-object FIT calibration (objects 1-3 per category).

    Positives: same-object cross-view pairs (all variant pairs).
    Hard negatives: same-category DIFFERENT-object pairs (the lookalike
    class the F3b single-object fit never saw).  Cross negatives: seeded
    cross-category pairs.  CONFIRM objects are never touched.
    """
    fp = cache_dir / "fit_v2.json"
    _fit_key = dict(size=int(size), code_digests=_code_digests(),
                    fit_folders=list(FIT_FOLDERS),
                    confirm_folders=list(CONFIRM_FOLDERS[:3]))
    if fp.exists() and not refit:
        try:
            data = json.loads(fp.read_text("utf-8"))
            if data.get("cache_key") != _fit_key:
                raise ValueError("fit_v2.json cache_key mismatch")
            _apply_v2_fit(data)
            print("[fit] loaded FIT-only v2 calibration from %s" % fp)
            return data
        except (ValueError, KeyError):
            print("[fit] stale/incomplete %s -> refitting" % fp)
    labels = sorted(fit)
    cat_of = {lab: lab.split("_")[1] for lab in labels}
    mats: Dict[Tuple[str, str], np.ndarray] = {}
    for label, folder in sorted(fit.items()):
        cat = cat_of[label]
        for vname in ("base", "oop"):
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            pm = load_or_build_places(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v2")
            mats[(label, vname)] = {
                ch: np.asarray([getattr(r, ch.lower())
                                for r in pm.readouts], dtype=np.float64)
                for ch in CHANNELS}
    scales: Dict[str, List[float]] = {}
    temps: Dict[str, float] = {}
    target = math.exp(-1.0)
    for ch in CHANNELS:
        dim = CT.READOUT_DIMS_V2[ch]
        all_vals = np.concatenate(
            [mats[(lb, v)][ch].reshape(-1, dim)
             for lb in labels for v in ("base", "oop")], axis=0)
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
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS_V2.get(ch, {})
        CT.READOUT_SCALES_V2[ch] = tuple(
            max(float(x), float(floors.get(k, 0.0)), 1e-6)
            for k, x in enumerate(scales[ch]))
        CT.READOUT_TEMPERATURE_V2[ch] = float(temps[ch])

    views: Dict[Tuple[str, str], ViewGraph] = {}
    for label, folder in sorted(fit.items()):
        cat = cat_of[label]
        for vname in VARIANTS:
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            views[(label, vname)] = load_or_build_view(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v2")
    specs: List[Tuple[str, str, str, str, bool, str]] = []
    for label in labels:
        for va, vb in combinations(VARIANTS, 2):
            specs.append((label, va, label, vb, True, "same_instance"))
    hard_combos = (("base", "base"), ("base", "oop"), ("oop", "base"),
                   ("warm", "warm"))
    for cat in sorted(set(cat_of.values())):
        labs = [l for l in labels if cat_of[l] == cat]
        for la, lb in combinations(labs, 2):
            for va, vb in hard_combos:
                specs.append((la, va, lb, vb, False,
                              "same_category_diff_object"))
    rng = np.random.default_rng(20261223)
    seen = set()
    n_cross_target = 192
    cross_specs: List[Tuple[str, str, str, str, bool, str]] = []
    while len(cross_specs) < n_cross_target:
        la = labels[int(rng.integers(0, len(labels)))]
        lb = labels[int(rng.integers(0, len(labels)))]
        if la == lb or cat_of[la] == cat_of[lb]:
            continue
        va = VARIANTS[int(rng.integers(0, len(VARIANTS)))]
        vb = VARIANTS[int(rng.integers(0, len(VARIANTS)))]
        key = (la, va, lb, vb)
        if key in seen:
            continue
        seen.add(key)
        cross_specs.append((la, va, lb, vb, False, "cross_category"))
    specs.extend(cross_specs)

    tasks = [(la, va, lb, vb, False, None, None, False)
             for la, va, lb, vb, _s, _t in specs]
    records = _score_tasks(tasks, views, None, workers)
    cov_vals: List[float] = []
    cov_labels: List[bool] = []
    cov_oa: List[str] = []
    cov_ob: List[str] = []
    q_vals: List[float] = []
    q_labels: List[bool] = []
    q_oa: List[str] = []
    q_ob: List[str] = []
    strata_counts: Dict[str, int] = {}
    for (la, va, lb, vb, same, stratum), rec in zip(specs, records):
        if not rec.get("ok"):
            continue
        strata_counts[stratum] = strata_counts.get(stratum, 0) + 1
        cov_vals.append(float(rec["coverage"]))
        cov_labels.append(bool(same))
        cov_oa.append(la)
        cov_ob.append(lb)
        for q in rec.get("candidate_qualities") or ():
            q_vals.append(float(q))
            q_labels.append(bool(same))
            q_oa.append(la)
            q_ob.append(lb)
    if not cov_vals or not any(cov_labels) or all(cov_labels):
        raise RuntimeError("FIT LLR calibration needs same and cross FIT pairs")
    coverage_curve = CAL.fit_coverage_llr(cov_vals, cov_labels, cov_oa, cov_ob)
    dustbin_curve = CAL.fit_dustbin_llr(
        q_vals, q_labels, q_oa, q_ob) if q_vals else CAL.LLRCurve.neutral(
            CAL.DUSTBIN_CHANNEL, CAL.DUSTBIN_RELATION)
    out = dict(
        cache_key=_fit_key,
        status="fit_only_calibrated_atomic_v2_build_g",
        fit_objects=labels,
        fit_folders=[str(fit[k]) for k in labels],
        fit_scope=("objects 1,2,3 of every category (24 objects), strictly "
                   "disjoint from CONFIRM objects 4,5,6"),
        descriptor_dims=dict(CT.READOUT_DIMS_V2),
        scales=scales, temps=temps,
        READOUT_SCALES_V2=scales, READOUT_TEMPERATURE_V2=temps,
        c_out=0.0,
        coverage_llr=coverage_curve.as_dict(),
        dustbin_llr=dustbin_curve.as_dict(),
        calibration_pairs=dict(
            strata_counts=strata_counts,
            coverage_values=len(cov_vals),
            dustbin_candidate_values=len(q_vals),
            dustbin_statistic_source=("all feasible candidate pairs "
                                      "(candidate_qualities)"),
            positive_definition=("same FIT object across view variants "
                                 "(base/warm/inplane/oop)"),
            hard_negative_definition=("same category, DIFFERENT FIT object "
                                      "(apple1 vs apple2): labelled NOT-same "
                                      "so the LLRs learn instance identity "
                                      "against real lookalikes"),
            cross_definition="different FIT objects in different categories (seeded sample)",
            label_semantics=("coverage/dustbin LLRs calibrate SAME-INSTANCE "
                             "vs different-instance; same-category "
                             "different-object pairs are hard negatives")),
        dustbin=dict(c_out=0.0, statistic="pair_quality in [0,1]",
                     cost="-LLR(pair_quality) at c_out=0; no uncalibrated "
                          "topology penalty"),
        coverage_hook="logit(base) + LLR(coverage) after fusion; no multiply/floor",
        provisional_on_same_category_lookalikes=False,
        same_category_caveat=(
            "Resolved in Build G: FIT now contains 3 objects/category and "
            "same-category different-object pairs enter as hard negatives."),
        note="FIT-only (objects 1-3 per category); no CONFIRM outcomes used")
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
                   views: Sequence[str] = ("base", "inplane", "oop")
                   ) -> Dict[str, Any]:
    """Real motif LLR from FIT same-instance vs different-object pairs,
    with strata.  Classes: same_instance (same object, different views),
    samecat_diffobj (same category, different object), crosscat.
    LLR fitting labels same_instance=True vs everything else=False.
    Per-stratum |LLR| stats are reported so the ROTATED question can be
    answered directly: does base->inplane / base->oop same-instance
    Jaccard (and |LLR|) beat cross-object base->base?
    """
    labels = sorted({lab for lab, _v in keys_by_view})
    cat_of = {lab: lab.split("_")[1] for lab in labels}

    def _cls(la: str, lb: str) -> str:
        if la == lb:
            return "same_instance"
        return "samecat_diffobj" if cat_of[la] == cat_of[lb] else "crosscat"

    specs: List[Tuple[str, str, str, str, str]] = []
    for label in labels:
        present = [v for v in views if (label, v) in keys_by_view]
        for va, vb in combinations(present, 2):
            specs.append((label, va, label, vb, "same_instance"))
    if all((lab, "base") in keys_by_view for lab in labels):
        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                for va in views:
                    for vb in views:
                        if (a, va) in keys_by_view and (b, vb) in keys_by_view:
                            specs.append((a, va, b, vb, _cls(a, b)))
    vals: List[float] = []
    labs: List[bool] = []
    oa: List[str] = []
    ob: List[str] = []
    strata_vals: Dict[str, List[float]] = {}
    for la, va, lb, vb, cls in specs:
        ka = set(keys_by_view[(la, va)])
        kb = set(keys_by_view[(lb, vb)])
        union = ka | kb
        val = (len(ka & kb) / float(len(union))) if union else 0.0
        vals.append(float(val))
        labs.append(cls == "same_instance")
        oa.append(la)
        ob.append(lb)
        strata_vals.setdefault("%s|%s" % ("%s:%s" % (va, vb), cls),
                               []).append(float(val))
    same_vals = [v for v, s in zip(vals, labs) if s]
    diff_vals = [v for v, s in zip(vals, labs) if not s]
    if not vals or not same_vals or not diff_vals:
        curve = CAL.LLRCurve.neutral("MOTIF", "pair_key_jaccard")
    else:
        curve = CAL.fit_evidence(vals, labs, oa, ob,
                                 "MOTIF", "pair_key_jaccard")
    strata: Dict[str, Any] = {}
    for key in sorted(strata_vals):
        vv = strata_vals[key]
        llrs = [abs(float(curve.score(float(x)))) for x in vv]
        strata[key] = dict(
            n=len(vv), mean_jaccard=float(np.mean(vv)),
            median_jaccard=float(np.median(vv)),
            abs_llr_median=float(np.median(llrs)) if llrs else 0.0,
            abs_llr_mean=float(np.mean(llrs)) if llrs else 0.0)
    q = _quantiles([abs(float(x)) for x in curve.llr])
    return dict(
        llr_curve=curve.as_dict(),
        abs_llr_distribution=q,
        n_same_pairs=int(len(same_vals)),
        n_cross_pairs=int(len(diff_vals)),
        strata=strata,
        jaccard_by_viewpair={k: dict(n=v["n"], mean=v["mean_jaccard"])
                             for k, v in strata.items()},
        mean_motif_jaccard_same=(float(np.mean(same_vals))
                                 if same_vals else None),
        mean_motif_jaccard_cross=(float(np.mean(diff_vals))
                                  if diff_vals else None),
        n_pairs=int(len(vals)))


def diagnose_motif_llr(eth: Path, cache_dir: Path, size: int,
                       fit: Dict[str, Path],
                       fit_data: Dict[str, Any]) -> Dict[str, Any]:
    """Diagnostic #1: FIT motif LLR + rotated-only verdict (Build G)."""
    fit_views = []
    keys_by_view: Dict[Tuple[str, str], Any] = {}
    motif_views = ("base", "inplane", "oop")
    for label, folder in sorted(fit.items()):
        cat = label.split("_")[1]
        for vname in motif_views:
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            vg = load_or_build_view(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v2")
            fit_views.append((label, "%s:%s" % (label, vname),
                              vg.places, vg.channels))
            motifs = MO.extract_motifs(vg.places, vg.channels)
            keys_by_view[(label, vname)] = {m.key for m in motifs}
    model = MO.MotifModel.fit(fit_views, min_views=2)
    _live = {k for k, w in model.weights.items() if float(w) > 0.0}
    keys_by_view = {kk: (vv & _live) for kk, vv in keys_by_view.items()}
    stats = motif_pair_llr(keys_by_view, views=motif_views)
    q = stats["abs_llr_distribution"]
    recommend_park = (q["n"] == 0 or q["p95"] <= 0.05 or q["max"] <= 0.10)
    # --- rotated-only verdict ---------------------------------------------
    st = stats["strata"]
    def _mj(key: str):
        v = st.get(key)
        return None if v is None else v["mean_jaccard"]
    def _ma(key: str):
        v = st.get(key)
        return None if v is None else v["abs_llr_median"]
    cross_base = _mj("base:base|crosscat")
    if cross_base is None:
        cross_base = _mj("base:base|samecat_diffobj")
    rot_same_inplane = _mj("base:inplane|same_instance")
    rot_same_oop = _mj("base:oop|same_instance")
    rot_abs = [x for x in (_ma("base:inplane|same_instance"),
                           _ma("base:inplane|crosscat"),
                           _ma("base:inplane|samecat_diffobj"),
                           _ma("base:oop|same_instance"),
                           _ma("base:oop|crosscat"),
                           _ma("base:oop|samecat_diffobj")) if x is not None]
    rot_abs_median = float(np.median(rot_abs)) if rot_abs else 0.0
    rotated_fails = (
        (rot_same_inplane is not None and cross_base is not None
         and rot_same_inplane <= cross_base)
        or rot_abs_median <= 0.05)
    return dict(
        diagnostic="phase3_motif_llr_on_FIT_build_g",
        source="MotifModel.fit + calibration.fit_evidence on FIT "
               "base/inplane/oop pairs (24 objects)",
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
        rotated_verdict=dict(
            base_base_cross_mean_jaccard=cross_base,
            base_inplane_same_mean_jaccard=rot_same_inplane,
            base_oop_same_mean_jaccard=rot_same_oop,
            rotated_abs_llr_median=rot_abs_median,
            rotated_same_beats_cross_base_base=bool(
                rot_same_inplane is not None and cross_base is not None
                and rot_same_inplane > cross_base),
            park_rotated_motifs=bool(rotated_fails)),
        recommend_park_rotated_motif=bool(rotated_fails),
        interpretation=(
            ("ROTATED motifs fail (base->inplane same-instance Jaccard does "
             "not beat cross-object base->base, or rotated |LLR| ~ 0): "
             "PARK rotated motifs out of default scoring"
             if rotated_fails else
             "rotated motifs separate: keep wiring")
            + ("; overall curve also ~0: park motifs entirely"
               if recommend_park else "")))


def _confirm_views(cache_dir: Path, eth: Path,
                   confirm: Dict[str, List[Path]], size: int
                   ) -> Dict[Tuple[str, str], ViewGraph]:
    views: Dict[Tuple[str, str], ViewGraph] = {}
    for cat, folders in confirm.items():
        for folder in folders:
            label = "eth_%s_%s" % (cat, folder.name)
            for variant in VARIANTS:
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
    """Diagnostic #2 on confirm same-object base -> 090-022 (oop) turns."""
    rows: List[Dict[str, Any]] = []
    all_norms: List[float] = []
    counts = {"plane": 0, "smooth_depth": 0, "occlusion_discontinuity": 0,
              "unobservable": 0}
    match_cache: List[Dict[str, Any]] = []
    for label in labels:
        if (label, "base") not in views or (label, "oop") not in views:
            continue
        res = _match_v2_pair(views[(label, "base")],
                             views[(label, "oop")],
                             llr_profile=llr_profile)
        if res is None:
            counts["unobservable"] += 1
            continue
        rep = DIAG.post_affine_residual_report(
            views[(label, "base")].places, views[(label, "oop")].places,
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
        scope="confirm same-object 000-000 -> 090-022 (oop) turns",
        n_pairs_observable=int(n_obs),
        class_counts=counts,
        class_fractions=frac,
        residual_norm_distribution=_quantiles(all_norms),
        per_pair=rows,
        recommendation=rec)
    return out, match_cache


# --------------------------- 4. top-1 retrieval + label-conditioned correlations
def _corr_matrix(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """4x4 channel-score correlation over records with finite by_channel."""
    names = list(CHANNELS)
    vecs = {ch: [float(r["by_channel"][ch]) for r in records
                 if r.get("ok") and r.get("by_channel")] for ch in names}
    mat = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            a = np.asarray(vecs[names[i]], dtype=np.float64)
            b = np.asarray(vecs[names[j]], dtype=np.float64)
            if a.size >= 3 and float(np.std(a)) > 1e-12 \
                    and float(np.std(b)) > 1e-12:
                mat[i, j] = float(np.corrcoef(a, b)[0, 1])
            else:
                mat[i, j] = 1.0 if i == j else 0.0
    idx = {n: k for k, n in enumerate(names)}
    def _c(a: str, b: str) -> float:
        return abs(float(mat[idx[a], idx[b]]))
    return dict(
        n_pairs=int(len(vecs[names[0]])),
        labels=names,
        matrix=np.round(mat, 4).tolist(),
        checks=dict(
            COLOUR_vs_SURFACE_abs_corr=_c("COLOUR", "SURFACE"),
            BOUNDARY_vs_STRUCTURE_abs_corr=_c("BOUNDARY", "STRUCTURE"),
            BOUNDARY_vs_SURFACE_abs_corr=_c("BOUNDARY", "SURFACE"),
            COLOUR_vs_SURFACE_decorrelated=_c("COLOUR", "SURFACE") < 0.5,
            BOUNDARY_vs_STRUCTURE_decorrelated=_c("BOUNDARY", "STRUCTURE") < 0.5,
            BOUNDARY_vs_SURFACE_decorrelated=_c("BOUNDARY", "SURFACE") < 0.5))


def _colour_abstain_frac(pm) -> float:
    if not pm.readouts or len(pm.readouts[0].colour) != 8:
        return 0.0
    return float(np.mean([r.colour[7] > 0.5 for r in pm.readouts]))


def evaluate_top1(views: Dict[Tuple[str, str], ViewGraph],
                  confirm: Dict[str, List[Path]], *,
                  profile, workers: int,
                  warp: bool,
                  conditions: Sequence[str],
                  query_weighting: bool = False,
                  pose_known: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Object-level top-1 retrieval per turn condition (Build G).

    Query = base view of each CONFIRM object; candidates = every CONFIRM
    object in the turn variant.  Positive = same object; negatives split
    into same-category-different-object and cross-category strata.
    Methods: v2 combined, each channel (by_channel at the shared
    alignment), and the BAG baseline -- all scored from ONE match per pair.
    With warp=True the arm is bounded local warp (+ orbit_depth wiring:
    oop gets the true orbit pair, inplane gets the degenerate same-view
    pair and must abstain).
    """
    labels = sorted({lab for lab, _v in views})
    cat_of = {lab: lab.split("_")[1] for lab in labels}
    abstain_by_view = {k: _colour_abstain_frac(vg.places)
                       for k, vg in views.items()}
    all_records: List[Dict[str, Any]] = []
    out_conditions: Dict[str, Any] = {}
    methods = ["COMBINED"] + list(CHANNELS) + ["BAG"]

    def _score_of(rec, method):
        if not rec or not rec.get("ok"):
            return None
        if method == "COMBINED":
            return float(rec["combined"])
        if method == "BAG":
            return float(rec["bag"])
        return float(rec["by_channel"][method])

    for cond in conditions:
        if warp and cond == "oop":
            orbit_views = ("000-000", "090-022")
        elif warp and cond == "inplane":
            orbit_views = ("000-000", "000-000")
        else:
            orbit_views = None
        pose_views = (("000-000", "090-022")
                      if (pose_known and cond == "oop") else None)
        tasks = [(q, "base", c, cond, bool(warp), orbit_views,
                  pose_views, bool(query_weighting))
                 for q in labels for c in labels]
        recs = _score_tasks(tasks, views, profile, workers)
        score: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for (q, _va, c, _vb, _w, _o, _p, _qw), rec in zip(tasks, recs):
            relation = ("same_instance" if q == c else
                        "samecat_diffobj" if cat_of[q] == cat_of[c]
                        else "crosscat")
            enriched = dict(rec)
            enriched.update(condition=cond, q=q, c=c, relation=relation,
                            q_cat=cat_of[q], c_cat=cat_of[c])
            score[(q, c)] = enriched
            all_records.append(enriched)
        cond_out: Dict[str, Any] = {}
        for method in methods:
            wins, wins_same, wins_cross = [], [], []
            margins, top1_margins = [], []
            pos_scores, neg_scores = [], []
            for q in labels:
                pos = _score_of(score.get((q, q)), method)
                same_neg = [_score_of(score.get((q, c)), method)
                            for c in labels
                            if c != q and cat_of[c] == cat_of[q]]
                cross_neg = [_score_of(score.get((q, c)), method)
                             for c in labels if cat_of[c] != cat_of[q]]
                negs = same_neg + cross_neg
                pos_ok = [x for x in negs if x is not None]
                if pos is not None:
                    pos_scores.append(pos)
                    neg_scores.extend(x for x in pos_ok if x is not None)
                    wins.append(all(pos > x for x in pos_ok))
                    wins_same.append(
                        all(pos > x for x in same_neg if x is not None))
                    wins_cross.append(
                        all(pos > x for x in cross_neg if x is not None))
                    if pos_ok:
                        margins.append(pos - float(np.mean(pos_ok)))
                        top1_margins.append(pos - float(np.max(pos_ok)))
                else:
                    wins.append(False)
                    wins_same.append(False)
                    wins_cross.append(False)
            cond_out[method] = dict(
                n_queries=len(labels),
                n_pos_observed=len(pos_scores),
                top1_accuracy=float(np.mean(wins)) if wins else None,
                top1_vs_samecat_negatives=float(np.mean(wins_same))
                if wins_same else None,
                top1_vs_crosscat_negatives=float(np.mean(wins_cross))
                if wins_cross else None,
                pos_mean=float(np.mean(pos_scores)) if pos_scores else None,
                neg_mean=float(np.mean(neg_scores)) if neg_scores else None,
                margin_mean=(float(np.mean(pos_scores)
                                   - np.mean(neg_scores))
                             if pos_scores and neg_scores else None),
                margin_per_query_mean=(float(np.mean(margins))
                                       if margins else None),
                top1_margin_mean=(float(np.mean(top1_margins))
                                  if top1_margins else None))
        # residuals / warp / orbit over positive pairs
        pos_recs = [score[(q, q)] for q in labels]
        res_norms = [r["residual_median_norm"] for r in pos_recs
                     if r.get("ok") and r.get("residual_median_norm") is not None]
        warp_res = [r["warp"]["median_warped_residual_px"]
                    for r in pos_recs if r.get("ok") and r.get("warp")]
        warp_glob = [r["warp"]["median_global_residual_px"]
                     for r in pos_recs if r.get("ok") and r.get("warp")]
        warp_disp = [r["warp"]["max_disp_px"]
                     for r in pos_recs if r.get("ok") and r.get("warp")]
        cand_extent = float(np.median(
            [views[(q, cond)].places.extent for q in labels]))
        orbit_fracs = [r["orbit"]["observable_frac"] for r in pos_recs
                       if r.get("ok") and r.get("orbit")]
        conflicts = [r["vote_conflict"] for r in pos_recs
                     if r.get("ok") and r.get("vote_conflict") is not None]
        all_conflicts = [r["vote_conflict"] for r in score.values()
                         if r.get("ok") and r.get("vote_conflict") is not None]
        cond_out["_pairs"] = dict(
            n_pairs=len(tasks),
            n_ok=int(sum(1 for r in score.values() if r.get("ok"))),
            pos_residual_median_norm_median=(
                float(np.median(res_norms)) if res_norms else None),
            pos_residual_median_norm_mean=(
                float(np.mean(res_norms)) if res_norms else None),
            warp_median_residual_px_median=(
                float(np.median(warp_res)) if warp_res else None),
            warp_global_residual_px_median=(
                float(np.median(warp_glob)) if warp_glob else None),
            warp_median_residual_norm_median=(
                float(np.median(warp_res)) / cand_extent
                if warp_res and cand_extent > 0 else None),
            warp_global_residual_norm_median=(
                float(np.median(warp_glob)) / cand_extent
                if warp_glob and cand_extent > 0 else None),
            warp_max_disp_px_median=(
                float(np.median(warp_disp)) if warp_disp else None),
            orbit_observable_frac_pos_mean=(
                float(np.mean(orbit_fracs)) if orbit_fracs else None),
            vote_conflict_pos_mean=(float(np.mean(conflicts))
                                    if conflicts else None),
            vote_conflict_all_mean=(float(np.mean(all_conflicts))
                                    if all_conflicts else None),
            colour_abstained_frac_pairs=float(np.mean([
                1.0 if "COLOUR" in (r.get("abstained_channels") or ())
                else 0.0 for r in score.values() if r.get("ok")] or [0.0])),
            query_weights_mean_channels={
                ch: (float(np.mean([r["query_weights"][ch] for r in pos_recs
                                    if r.get("ok") and r.get("query_weights")]))
                     if any(r.get("ok") and r.get("query_weights")
                            for r in pos_recs) else None)
                for ch in CHANNELS},
            pose_known_allowed_frac_mean=(
                float(np.mean([r["pose_known"]["allowed_frac"]
                               for r in score.values()
                               if r.get("ok") and r.get("pose_known")]))
                if any(r.get("ok") and r.get("pose_known")
                       for r in score.values()) else None),
            pose_known_mean_candidates_per_query=(
                float(np.mean([r["pose_known"]["mean_candidates_per_query"]
                               for r in score.values()
                               if r.get("ok") and r.get("pose_known")]))
                if any(r.get("ok") and r.get("pose_known")
                       for r in score.values()) else None))
        out_conditions[cond] = cond_out
        print("[top1%s] cond=%s COMBINED top1=%s margin=%s" % (
            ("+warp" if warp else "") + ("+pose_known" if pose_known else "")
            + ("+qw" if query_weighting else ""), cond,
            cond_out["COMBINED"]["top1_accuracy"],
            cond_out["COMBINED"]["margin_mean"]))
    abstention = {}
    for variant in VARIANTS:
        vals = [abstain_by_view.get((lab, variant), 0.0) for lab in labels]
        abstention[variant] = dict(
            colour_abstained_frac_mean=float(np.mean(vals)) if vals else None,
            colour_abstained_frac_max=float(np.max(vals)) if vals else None)
    summary = dict(
        warp=bool(warp), query_weighting=bool(query_weighting),
        pose_known=bool(pose_known),
        conditions=out_conditions,
        colour_abstained_frac_by_variant=abstention,
        n_queries_per_condition=len(labels),
        query_variant="base",
        candidate_definition=("every CONFIRM object in the turn variant; "
                              "positive = same object"))
    return summary, all_records


def label_conditioned_correlations(records: Sequence[Dict[str, Any]],
                                   views: Dict[Tuple[str, str], ViewGraph],
                                   basebase_pos: Sequence[Dict[str, Any]],
                                   confirm_labels: Sequence[str]
                                   ) -> Dict[str, Any]:
    """[Build G] Leakage test done right: correlations conditioned on the
    ground-truth label, plus base->warm per-channel shifts."""
    def _pool(relation: str):
        return [r for r in records if r.get("relation") == relation
                and r.get("condition") in ("inplane", "warm", "oop")]
    same_recs = _pool("same_instance")
    cross_recs = _pool("crosscat")
    samecat_recs = _pool("samecat_diffobj")
    all_cross = cross_recs + samecat_recs
    # --- base -> warm shifts ----------------------------------------------
    warm_pos = {r["q"]: r for r in records
                if r.get("condition") == "warm"
                and r.get("relation") == "same_instance"}
    base_pos = {r["q"]: r for r in basebase_pos if r.get("ok")}
    score_shift: Dict[str, Any] = {}
    for ch in CHANNELS:
        diffs = []
        for q in confirm_labels:
            if q in warm_pos and q in base_pos and warm_pos[q].get("ok"):
                diffs.append(float(warm_pos[q]["by_channel"][ch])
                             - float(base_pos[q]["by_channel"][ch]))
        score_shift[ch] = dict(
            n=int(len(diffs)),
            mean_shift=(float(np.mean(diffs)) if diffs else None),
            mean_abs_shift=(float(np.mean(np.abs(diffs))) if diffs else None))
    scales = CT.READOUT_SCALES_V2
    readout_shift: Dict[str, Any] = {}
    for ch in CHANNELS:
        per_obj = []
        for lab in confirm_labels:
            mb = views[(lab, "base")].places
            mw = views[(lab, "warm")].places
            vb = np.mean([getattr(r, ch.lower()) for r in mb.readouts], axis=0)
            vw = np.mean([getattr(r, ch.lower()) for r in mw.readouts], axis=0)
            sc = np.asarray(scales[ch], dtype=np.float64)
            per_obj.append(float(np.mean(np.abs(vw - vb)
                                         / np.maximum(sc, 1e-9))))
        readout_shift[ch] = dict(
            mean_normalized_abs_shift=(float(np.mean(per_obj))
                                       if per_obj else None),
            per_object_median=(float(np.median(per_obj))
                               if per_obj else None))
    mats = dict(
        same_instance=_corr_matrix(same_recs),
        cross_category=_corr_matrix(cross_recs),
        samecat_diff_object=_corr_matrix(samecat_recs),
        all_cross=_corr_matrix(all_cross))
    verdict = {}
    for name, m in mats.items():
        c = m["checks"]
        verdict[name] = {
            "COLOUR_SURFACE_leak": c["COLOUR_vs_SURFACE_abs_corr"] >= 0.5,
            "BOUNDARY_STRUCTURE_leak":
                c["BOUNDARY_vs_STRUCTURE_abs_corr"] >= 0.5,
            "BOUNDARY_SURFACE_leak": c["BOUNDARY_vs_SURFACE_abs_corr"] >= 0.5}
    return dict(
        definition=("channel-score correlations conditioned on the true "
                    "pair label (same-instance / cross-category / "
                    "same-category-different-object), pooled over the "
                    "inplane/warm/oop turn conditions of the baseline "
                    "top-1 run.  Within-label |corr| >= 0.5 is leakage."),
        matrices=mats,
        leakage_verdict_by_matrix=verdict,
        base_vs_warm=dict(
            score_level_shift_per_channel=score_shift,
            readout_level_shift_per_channel=readout_shift,
            readout_definition=("mean |mean-readout(warm) - mean-readout(base)| "
                                "per dim, normalized by fitted v2 scales, "
                                "averaged over CONFIRM objects")))


def _bnd_surf_samecat(records, conditions_):
    pool = [r for r in records
            if r.get("relation") == "samecat_diffobj"
            and r.get("condition") in conditions_ and r.get("ok")]
    m = _corr_matrix(pool)
    return dict(
        n_pairs=m["n_pairs"],
        BOUNDARY_SURFACE_abs_corr=m["checks"]["BOUNDARY_vs_SURFACE_abs_corr"],
        COLOUR_SURFACE_abs_corr=m["checks"]["COLOUR_vs_SURFACE_abs_corr"],
        matrix=m["matrix"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    eth = _find_eth80(args.eth_path)
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out) if args.out else cache_dir / "results.json"
    fit, confirm = _split_selection(eth, args.per_category)
    print("[setup] ETH-80=%s FIT=%d confirm_categories=%d per_category=%d workers=%d"
          % (eth, len(fit), len(confirm), args.per_category, args.workers))

    fit_data = calibrate_v2_fit(eth, cache_dir, args.size, fit,
                                args.refit_v2, workers=args.workers)
    profile = _apply_v2_fit(fit_data)
    print("[fit] coverage LLR |knots|=%d dustbin LLR |knots|=%d c_out=0 "
          "temps=%s"
          % (len(fit_data["coverage_llr"]["llr"]),
             len(fit_data["dustbin_llr"]["llr"]),
             {k: round(v, 4) for k, v in fit_data["temps"].items()}))

    views = _confirm_views(cache_dir, eth, confirm, args.size)
    confirm_labels = sorted({lab for lab, _v in views})
    const_counts = {}
    for (lab, variant), vg in sorted(views.items()):
        if variant == "warm":
            const_counts[vg.places.colour_constancy] = \
                const_counts.get(vg.places.colour_constancy, 0) + 1
    print("[warm] effective_constancy counts on CONFIRM warm views: %s"
          % const_counts)

    # Arm A: camera-free baseline (qw off)
    top1_a, recs_a = evaluate_top1(
        views, confirm, profile=profile, workers=args.workers, warp=False,
        conditions=("inplane", "warm", "oop"), query_weighting=False)
    bb_tasks = [(q, "base", q, "base", False, None, None, False)
                for q in confirm_labels]
    bb_recs_raw = _score_tasks(bb_tasks, views, profile, args.workers)
    basebase_pos = []
    for (q, _a, _c, _b, _w, _o, _p, _qw), rec in zip(bb_tasks, bb_recs_raw):
        r = dict(rec)
        r["q"] = q
        basebase_pos.append(r)
    corr_a = label_conditioned_correlations(recs_a, views, basebase_pos,
                                            confirm_labels)
    # Arm B: query_weighting=True
    top1_b, recs_b = evaluate_top1(
        views, confirm, profile=profile, workers=args.workers, warp=False,
        conditions=("inplane", "warm", "oop"), query_weighting=True)
    # Arm C: qw + bounded local warp (camera-free)
    top1_c, _recs_c = evaluate_top1(
        views, confirm, profile=profile, workers=args.workers, warp=True,
        conditions=("inplane", "oop"), query_weighting=True)
    # Arm D: POSE-KNOWN ORACLE (oop only; rot90 has no elev-azim pose)
    top1_d, _recs_d = evaluate_top1(
        views, confirm, profile=profile, workers=args.workers, warp=True,
        conditions=("oop",), query_weighting=True, pose_known=True)
    # Arm E: SURFACE[4:7] neutralized (scales -> inf); qw off, warm+inplane
    surf_before = CT.READOUT_SCALES_V2["SURFACE"]
    CT.READOUT_SCALES_V2["SURFACE"] = tuple(
        (1e9 if i in (4, 5, 6) else float(v))
        for i, v in enumerate(surf_before))
    try:
        top1_e, recs_e = evaluate_top1(
            views, confirm, profile=profile, workers=args.workers, warp=False,
            conditions=("warm", "inplane"), query_weighting=False)
    finally:
        CT.READOUT_SCALES_V2["SURFACE"] = surf_before
    surf_check = dict(
        definition=("SURFACE dims 4:7 (log-luminance structure tensor over "
                    "BOUNDARY's disk) neutralized by infinite scale "
                    "(similarity-equivalent to zeroing the dims); same maps, "
                    "same FIT, qw off; correlations restricted to the "
                    "warm+inplane same-category-different-object pool."),
        before=_bnd_surf_samecat(recs_a, ("warm", "inplane")),
        after=_bnd_surf_samecat(recs_e, ("warm", "inplane")),
        surface_top1_before={
            cond: top1_a["conditions"][cond]["SURFACE"]["top1_accuracy"]
            for cond in ("warm", "inplane")},
        surface_top1_after={
            cond: top1_e["conditions"][cond]["SURFACE"]["top1_accuracy"]
            for cond in ("warm", "inplane")})

    out = dict(
        schema="pc_eval_build_h_v1",
        engine=dict(descriptor_version="v2", dims=dict(CT.READOUT_DIMS_V2),
                    c_out_for_profile=0.0,
                    fit_v2_path=str(cache_dir / "fit_v2.json")),
        split=dict(
            fit_objects=sorted(fit),
            confirm_objects=confirm_labels,
            fit_folders=list(FIT_FOLDERS),
            confirm_folders_used=list(CONFIRM_FOLDERS[:args.per_category]),
            note="strictly disjoint; maps/ excluded; objects 7-10 unused"),
        fit_calibration=fit_data,
        warm_effective_constancy_counts=const_counts,
        arm_A_camera_free_qw_off=top1_a,
        arm_B_camera_free_qw_on=top1_b,
        arm_C_qw_on_local_warp=top1_c,
        arm_D_pose_known_oracle=dict(
            top1=top1_d,
            note=("ORACLE UPPER BOUND ONLY: known camera angles restrict "
                  "candidates upstream via bundle3d.filter_candidates. "
                  "oop-only: in-plane rot90 is a camera roll, outside the "
                  "elev-azim model, so no pose_known arm exists for it.")),
        arm_E_surface47_neutralized=top1_e,
        surface47_check=surf_check,
        correlations_label_conditioned_armA=corr_a)
    _json_write(out_path, out)
    print("[done] wrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
