"""M70 Pack-1 follow-up M2: honest re-benchmarks (warmup-controlled
foveation timing + the REAL pre-Pack-1 sigma_z A/B).

Part 1 -- Foveation timing (fixes the b5ba90c slip where n_full=n_fov=150
yet 6x faster: the first `full` call paid the cold start).  Protocol per
image: 1 discarded warmup full build, then alternate (full, fov) x3 and
report MEDIANS, on 6 real ETH-80 images, for

    (a) full-object ROI   region=(cx, cy, extent)      [radius extent/2]
    (b) tight 0.5 x extent and 0.35 x extent
    (c) a synthetic clutter-padded canvas so n_fov < n_full can genuinely
        occur (object pasted into seeded noise; ROI centred on the object)

PLACE_MIN refusals (<100 in-core candidates) are caught and reported as a
result, not hidden.

Part 2 -- sigma_z A/B vs the ACTUAL pre-Pack-1 formula `sigma_px / s`
(b5ba90c wrongly used hypot(sigma_px, err)/s**2 as "old").  Same real aux
pairs (m65 queries x {000-000, 045-000} orbit pairs): per-pair and per-pin
err, s, sigma_px/s, hypot(sigma_px,err)/s, ratio new/old, and the resulting
fuse_depths IVW weight shift (how much real epipolar residual widens
sigma_z).

    python3 work/tools/m70_honest_benchmarks.py --only foveation
    python3 work/tools/m70_honest_benchmarks.py --only sigma_z
    python3 work/tools/m70_honest_benchmarks.py            # both

Output: work/cache/m70/honest_benchmarks.json (compact; the final
report embeds its summary tables).  No CONFIRM; data/ untouched.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402
from PIL import Image                                             # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m70_dev_eval as DE                                         # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from matching.m70 import dorsal                                   # noqa: E402
from matching.m70 import placemap as PM                           # noqa: E402
from matching.m70 import bundle3d                                 # noqa: E402

CACHE = ROOT / "work" / "cache" / "m70"
OUT_JSON = CACHE / "honest_benchmarks.json"

REPEATS = 3                       # alternating full/fov pairs (protocol)
CLUTTER_SEED = 20261221
CANVAS = 512                      # clutter canvas edge (object 256 native)
PASTE = (CANVAS - 256) // 2       # object top-left on the canvas


# ----------------------------------------------------------- part 1: fov
def _median(xs: Sequence[float]) -> Optional[float]:
    return round(float(statistics.median(xs)), 4) if xs else None


def _timed_pair(path: str, view_id: str, object_id: str,
                region: Optional[Tuple[float, float, float]],
                tag: str) -> Dict[str, Any]:
    """One alternating (full, fov) pair; returns times + counts."""
    vid = "%s:%s" % (view_id, tag)
    t0 = time.perf_counter()
    full = PM.build_place_map(path, view_id=vid + ":full",
                              object_id=object_id)
    t_full = time.perf_counter() - t0
    rec: Dict[str, Any] = {"t_full_s": round(t_full, 4),
                           "n_full": len(full.places)}
    if region is None:
        rec["t_fov_s"] = None
        return rec
    t0 = time.perf_counter()
    try:
        fov = PM.build_foveated_place_map(path, view_id=vid + ":fov",
                                          object_id=object_id,
                                          region=region)
    except ValueError as exc:
        rec["refused"] = str(exc)
        rec["t_fov_s"] = None
        return rec
    rec["t_fov_s"] = round(time.perf_counter() - t0, 4)
    rec["n_fov"] = len(fov.places)
    cx, cy = region[0], region[1]
    rec["anchors_in_roi"] = all(
        float(np.hypot(p.anchor[0] - cx, p.anchor[1] - cy))
        <= 0.5 * float(region[2]) + 1e-9 for p in fov.places)
    return rec


def _run_variant(path: str, view_id: str, object_id: str,
                 region: Tuple[float, float, float], tag: str
                 ) -> Dict[str, Any]:
    """1 discarded warmup full, then alternate (full, fov) x REPEATS."""
    _timed_pair(path, view_id, object_id, None, tag + ":warmup")  # discard
    pairs = [_timed_pair(path, view_id, object_id, region,
                         "%s:%d" % (tag, i)) for i in range(REPEATS)]
    refused = next((p.get("refused") for p in pairs if p.get("refused")),
                   None)
    out: Dict[str, Any] = {"variant": tag, "region_extent": region[2]}
    if refused is not None:
        out.update(refused=refused,
                   n_full=pairs[0].get("n_full"),
                   t_full_s=_median([p["t_full_s"] for p in pairs]))
        return out
    out.update(
        n_full=pairs[0]["n_full"], n_fov=pairs[-1]["n_fov"],
        t_full_s=_median([p["t_full_s"] for p in pairs]),
        t_fov_s=_median([p["t_fov_s"] for p in pairs]),
        anchors_in_roi=all(p.get("anchors_in_roi") for p in pairs),
        pairs=pairs)
    if out["t_fov_s"]:
        out["speedup"] = round(out["t_full_s"] / out["t_fov_s"], 3)
    return out


def foveation(n_images: int = 6) -> Dict[str, Any]:
    dev = DE.dev16()
    ckpt_path = CACHE / "foveation_checkpoint.json"
    rows: List[Dict[str, Any]] = []
    clutter_rows: List[Dict[str, Any]] = []
    if ckpt_path.exists():
        try:
            cached_ckpt = json.loads(ckpt_path.read_text())
            rows = cached_ckpt.get("rows", [])
            clutter_rows = cached_ckpt.get("clutter_rows", [])
        except Exception:
            pass

    done_objs = {r["object"] for r in rows}
    for obj in list(dev)[:n_images]:
        if obj in done_objs:
            print("fov %-8s (resumed from ckpt)" % (obj,), flush=True)
            continue
        path = DE.LB.image_path(DE.CORPUS, obj, view="000-000")
        vid = "%s:000-000" % obj
        # anchor stats from a full build (centroid + extent define the ROIs)
        base = PM.build_place_map(path, view_id=vid + ":anchor",
                                  object_id=obj)
        cx, cy = float(base.centroid[0]), float(base.centroid[1])
        ext = float(base.extent)
        rec: Dict[str, Any] = {"object": obj, "view": "000-000",
                               "centroid": [round(cx, 1), round(cy, 1)],
                               "extent": round(ext, 1), "variants": {}}
        for tag, param in (("full_object", ext),
                           ("tight_0.5x", 0.5 * ext),
                           ("tight_0.35x", 0.35 * ext)):
            rec["variants"][tag] = _run_variant(
                path, vid, obj, (cx, cy, param), tag)
        rows.append(rec)
        CACHE.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(json.dumps({"rows": rows, "clutter_rows": clutter_rows}))
        print("fov %-8s %s" % (obj, json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "pairs"}
             for k, v in rec["variants"].items()})), flush=True)

    # ---- (c) synthetic clutter-padded canvas --------------------------
    done_clutter = {r["object"] for r in clutter_rows}
    rng = np.random.default_rng(CLUTTER_SEED)
    for obj in list(dev)[:n_images]:
        if obj in done_clutter:
            print("clutter %-8s (resumed from ckpt)" % (obj,), flush=True)
            continue
        src = Image.open(DE.LB.image_path(DE.CORPUS, obj,
                                          view="000-000")).convert("RGB")
        noise = rng.integers(0, 256, (CANVAS, CANVAS, 3), dtype=np.uint8)
        canvas_img = Image.fromarray(noise, "RGB")
        canvas_img.paste(src, (PASTE, PASTE))
        cpath = str(CACHE / ("clutter_%s.png" % obj.replace("/", "_")))
        CACHE.mkdir(parents=True, exist_ok=True)
        canvas_img.save(cpath)
        # object ROI in canvas coordinates (same pixels, shifted by PASTE)
        base = PM.build_place_map(DE.LB.image_path(DE.CORPUS, obj,
                                                   view="000-000"),
                                  view_id="%s:000-000:objanchor" % obj,
                                  object_id=obj)
        ox = float(base.centroid[0]) + PASTE
        oy = float(base.centroid[1]) + PASTE
        oext = float(base.extent)
        rec = {"object": obj, "canvas": CANVAS, "paste": PASTE,
               "variants": {}}
        for tag, param in (("full_object", oext),
                           ("tight_0.5x", 0.5 * oext)):
            rec["variants"][tag] = _run_variant(
                cpath, "%s:clutter" % obj, obj, (ox, oy, param),
                "clutter_" + tag)
        clutter_rows.append(rec)
        CACHE.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(json.dumps({"rows": rows, "clutter_rows": clutter_rows}))
        print("clutter %-8s %s" % (obj, json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "pairs"}
             for k, v in rec["variants"].items()})), flush=True)

    # ---- summary ------------------------------------------------------
    def agg(tag: str, src: List[Dict[str, Any]]) -> Dict[str, Any]:
        cells = [r["variants"][tag] for r in src]
        ok = [c for c in cells if c.get("t_fov_s")]
        refused = [c for c in cells if c.get("refused")]
        return {
            "n_images": len(cells),
            "n_measured": len(ok),
            "n_refused": len(refused),
            "refusals": [{"object": r["object"],
                          "msg": r["variants"][tag]["refused"]}
                         for r in src if r["variants"][tag].get("refused")],
            "n_full_values": [c.get("n_full") for c in cells],
            "n_fov_values": [c.get("n_fov") for c in cells],
            "n_fov_lt_n_full": sum(
                1 for c in ok
                if c.get("n_fov") is not None
                and c["n_fov"] < c.get("n_full", 0)),
            "median_t_full_s": _median([c["t_full_s"] for c in ok]),
            "median_t_fov_s": _median([c["t_fov_s"] for c in ok]),
            "median_speedup": _median([c["speedup"] for c in ok
                                       if c.get("speedup")]),
            "all_anchors_in_roi": all(c.get("anchors_in_roi")
                                      for c in ok),
        }

    summary = {
        "protocol": ("1 discarded warmup full build, then alternate "
                     "full,fov x %d per variant; MEDIAN times; 6 real "
                     "ETH-80 images (dev16[0:6], view 000-000) + seeded "
                     "clutter canvas %dpx (seed %d)"
                     % (REPEATS, CANVAS, CLUTTER_SEED)),
        "roi_contract": ("region=(cx,cy,extent) is a disk of radius "
                         "extent/2; full_object passes extent (=2*p90 "
                         "anchor radius), tight passes 0.5x/0.35x"),
        "real_images": {t: agg(t, rows)
                        for t in ("full_object", "tight_0.5x",
                                  "tight_0.35x")},
        "clutter_canvas": {t: agg(t, clutter_rows)
                           for t in ("full_object", "tight_0.5x")},
        "rows": rows,
        "clutter_rows": clutter_rows,
    }
    return summary


# --------------------------------------------------------- part 2: sigma
def _view_rot(view: str) -> np.ndarray:
    elev, azim = (float(x) for x in view.split("-"))
    e, a = np.radians(elev), np.radians(azim)
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(e), -np.sin(e)],
                   [0, np.sin(e), np.cos(e)]])
    Ry = np.array([[np.cos(a), 0, np.sin(a)],
                   [0, 1, 0],
                   [-np.sin(a), 0, np.cos(a)]])
    return Rx @ Ry


def view_gap_deg(va: str, vb: str) -> float:
    R = _view_rot(va) @ _view_rot(vb).T
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def sigma_z_ab(n_queries: int = 16) -> Dict[str, Any]:
    """Real m65 aux pairs: new hypot(sigma_px,err)/s vs the ACTUAL old
    formula sigma_px/s (+ the b5ba90c-reported /s**2 for reference), plus
    the fuse_depths IVW weight shift per pin across both aux views."""
    dev = DE.dev16()
    qs = DE.query_sets(dev)["m65_protocol_query"][:n_queries]
    pair_rows: List[Dict[str, Any]] = []
    # pin -> {sv: [Depth...]}
    by_pin: Dict[str, Dict[str, List[Any]]] = {}
    for obj, view in qs:
        qa = "%s@%s" % (obj, view)
        path_a = DE.LB.image_path(DE.CORPUS, obj, view=view)
        pm_a = DE._load_map(path_a, qa, obj)
        _, ga = DE._load_geoms(path_a, qa, obj)
        for sv in ("000-000", "045-000"):
            cp_key = "%s:%s" % (obj, sv)
            path_b = DE.LB.image_path(DE.CORPUS, obj, view=sv)
            pm_b = DE._load_map(path_b, cp_key, obj)
            _, gb = DE._load_geoms(path_b, cp_key, obj)
            res = CP.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb)
            try:
                _lifted, depths, meta = dorsal.orbit_depth(
                    pm_a, pm_b, res["alignment"], view, sv)
            except Exception as exc:
                pair_rows.append({"query": qa, "stored": sv,
                                  "error": "%s: %s" % (type(exc).__name__,
                                                      exc)})
                continue
            s = float(meta["sin_angle"])
            sPx = float(meta["sigma_px"])
            errs, ratios, news, olds_real, olds_b5 = [], [], [], [], []
            for d in depths:
                if not d.observable:
                    continue
                err = float(d.rigidity_err)
                new = float(d.sigma_z)
                old_real = sPx / s                      # ACTUAL pre-Pack1
                old_b5 = float(np.hypot(sPx, err) / (s * s))  # b5ba90c
                assert abs(new - float(np.hypot(sPx, err) / s)) < 1e-12
                errs.append(err)
                ratios.append(new / old_real)
                news.append(new)
                olds_real.append(old_real)
                olds_b5.append(old_b5)
                by_pin.setdefault(d.place_id, {}).setdefault(sv, []).append(
                    (d, old_real, err, qa, sv))
            pair_rows.append({
                "query": qa, "stored": sv,
                "gap_deg": round(view_gap_deg(view, sv), 2),
                "sin_angle": round(s, 6), "sigma_px": round(sPx, 6),
                "n_observable": len(news),
                "err_mean": round(float(np.mean(errs)), 4) if errs else None,
                "err_max": round(float(np.max(errs)), 4) if errs else None,
                "sigma_z_new_mean": (round(float(np.mean(news)), 4)
                                     if news else None),
                "sigma_z_old_real_mean": (round(float(np.mean(olds_real)), 4)
                                          if olds_real else None),
                "sigma_z_old_b5_mean": (round(float(np.mean(olds_b5)), 4)
                                        if olds_b5 else None),
                "ratio_new_over_old_real_mean": (
                    round(float(np.mean(ratios)), 4) if ratios else None),
                "ratio_new_over_old_real_max": (
                    round(float(np.max(ratios)), 4) if ratios else None),
            })
            print("orbit %-16s %s gap=%.1f s=%.4f sigma_px=%.4f "
                  "ratio_mean=%.3f"
                  % (qa, sv, view_gap_deg(view, sv), s, sPx,
                     float(np.mean(ratios)) if ratios else float("nan")),
                  flush=True)

    # ---- per-pin fuse_depths IVW: new vs ACTUAL-old sigma -------------
    pin_rows: List[Dict[str, Any]] = []
    for pin, svmap in sorted(by_pin.items()):
        items_new, items_old = [], []
        for sv, entries in svmap.items():
            for d, old_real, err, qa, svt in entries:
                items_new.append(("aux:%s/%s" % (qa, svt), d))
                items_old.append(("aux:%s/%s" % (qa, svt),
                                  dataclasses.replace(d,
                                                      sigma_z=old_real)))
        if len(items_new) < 2:
            continue                       # single obs: IVW trivial
        fn = bundle3d.fuse_depths(list(items_new), consistency_k=4)
        fo = bundle3d.fuse_depths(list(items_old), consistency_k=4)

        def shares(items: List[Tuple[str, Any]]) -> List[float]:
            sig = [d.sigma_z for _t, d in items if d.observable
                   and d.sigma_z and np.isfinite(d.sigma_z)]
            if not sig:
                return []
            smin = min(sig)
            w = [(smin / s) ** 2 for s in sig]
            tot = sum(w)
            return [x / tot for x in w]

        sn, so = shares(items_new), shares(items_old)
        pin_rows.append({
            "pin": pin, "n_obs": len(items_new),
            "n_valid_new": fn.n_valid, "n_valid_old": fo.n_valid,
            "weight_share_new": [round(x, 4) for x in sn],
            "weight_share_old_real": [round(x, 4) for x in so],
            "max_abs_weight_shift": (round(float(np.max(
                np.abs(np.asarray(sn) - np.asarray(so)))), 4)
                if sn and so and len(sn) == len(so) else None),
            "z_new": (round(float(fn.z), 5) if fn.observable else None),
            "z_old_real": (round(float(fo.z), 5) if fo.observable else None),
            "sigma_z_new": (round(float(fn.sigma_z), 5)
                            if fn.observable else None),
            "sigma_z_old_real": (round(float(fo.sigma_z), 5)
                                 if fo.observable else None),
            "reason_new": fn.reason, "reason_old": fo.reason,
        })

    ok_pairs = [r for r in pair_rows if "error" not in r]
    shifts = [p["max_abs_weight_shift"] for p in pin_rows
              if p["max_abs_weight_shift"] is not None]
    zshifts = [abs(p["z_new"] - p["z_old_real"]) for p in pin_rows
               if p["z_new"] is not None and p["z_old_real"] is not None]
    sig_ratios = [(p["sigma_z_new"] / p["sigma_z_old_real"])
                  for p in pin_rows
                  if p["sigma_z_new"] and p["sigma_z_old_real"]]
    return {
        "protocol": ("all %d m65_protocol_query queries x aux pairs "
                     "{000-000, 045-000} orbit_depth, shipped match; "
                     "new = hypot(sigma_px,err)/s (shipped), "
                     "old_real = sigma_px/s (ACTUAL pre-Pack-1), "
                     "old_b5 = hypot/s**2 (b5ba90c's reported 'old', "
                     "never the real formula)"
                     % len(qs)),
        "n_pairs": len(pair_rows), "n_pairs_ok": len(ok_pairs),
        "n_pins_fused": len(pin_rows),
        "ratio_new_over_old_real_mean": (
            round(float(np.mean([r["ratio_new_over_old_real_mean"]
                                 for r in ok_pairs
                                 if r["ratio_new_over_old_real_mean"]])), 4)
            if ok_pairs else None),
        "ratio_new_over_old_real_max": (
            round(float(np.max([r["ratio_new_over_old_real_max"]
                                for r in ok_pairs
                                if r["ratio_new_over_old_real_max"]])), 4)
            if ok_pairs else None),
        "ivw_max_abs_weight_shift_mean": (
            round(float(np.mean(shifts)), 4) if shifts else None),
        "ivw_max_abs_weight_shift_max": (
            round(float(np.max(shifts)), 4) if shifts else None),
        "fused_z_shift_mean": (round(float(np.mean(zshifts)), 5)
                               if zshifts else None),
        "fused_z_shift_max": (round(float(np.max(zshifts)), 5)
                              if zshifts else None),
        "fused_sigma_ratio_mean": (round(float(np.mean(sig_ratios)), 4)
                                   if sig_ratios else None),
        "pair_rows": pair_rows,
        "pin_rows": pin_rows,
    }


def _write(out: Mapping[str, Any]) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, OUT_JSON)
    print("wrote %s (%d bytes)" % (OUT_JSON, OUT_JSON.stat().st_size),
          flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = None
    if "--only" in argv:
        only = argv[argv.index("--only") + 1]
    out: Dict[str, Any] = {}
    if OUT_JSON.exists():
        out = json.loads(OUT_JSON.read_text())
    if only in (None, "foveation"):
        out["foveation"] = foveation()
        _write(out)
    if only in (None, "sigma_z"):
        out["sigma_z"] = sigma_z_ab()
        _write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
