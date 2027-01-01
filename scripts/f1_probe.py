"""[F1] Baseline floor-spill attribution probe.

Drives the REAL runner via scripts/inspect_channels.run_capture
(bit-exact parity by construction) with figure.figure.build_figure
wrapped to pass the F1 ``debug_out`` hook, plus a passthrough
recorder on orchestrator.runner.provisional_seed_points.

Parity gate: for white + cat1 the capture is run twice (hook OFF
vs ON) and figure masks/probs/seed_info at targets must be
identical. Metrics are then computed from the ON run.

Outputs: docs/verification/f1_baseline.json + f1_baseline.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import figure.figure as FF  # noqa: E402
import orchestrator.runner as RUN  # noqa: E402
import inspect_channels as IC  # noqa: E402
from attention_memory.provisional_seeds import provisional_pop_is_flood  # noqa: E402

REAL_BUILD = FF.build_figure
REAL_PROV = RUN.provisional_seed_points
LINK_RADIUS = float(FF.SeedFilterConfig().link_radius)
COLOUR_GATE = float(FF.FigureConfig().colour_gate)

BUILD_RECS = []
PROV_RECS = []


def wrapped_build(*args, **kwargs):
    dbg = {}
    kwargs["debug_out"] = dbg
    out = REAL_BUILD(*args, **kwargs)
    rec = dict(dbg)
    layers = kwargs.get("layers", args[1] if len(args) > 1 else None)
    rec["_layers"] = None
    if layers is not None:
        rec["_layers"] = {
            k: np.asarray(getattr(layers, k)).copy()
            for k in ("cause", "strength", "shadow") if hasattr(layers, k)}
    rec["_mask"] = np.asarray(out.mask, bool).copy()
    rec["_seed_info"] = dict(out.seed_info or {})
    BUILD_RECS.append(rec)
    return out


def wrapped_prov(bg_tracks, enc_map, w, h):
    out = REAL_PROV(bg_tracks, enc_map, w, h)
    rec = {"result": None if out is None else np.asarray(out, float).copy(),
           "bg_tracks": None, "w": w, "h": h}
    if bg_tracks is not None:
        try:
            rec["bg_tracks"] = tuple(
                np.asarray(x).copy() for x in list(bg_tracks)[:3])
        except Exception:
            rec["bg_tracks"] = None
    rec["frame_idx"] = len(BUILD_RECS)
    PROV_RECS.append(rec)
    return out


def run_tag(tag, path, targets, hook):
    BUILD_RECS.clear()
    PROV_RECS.clear()
    FF.build_figure = wrapped_build if hook else REAL_BUILD
    RUN.provisional_seed_points = wrapped_prov if hook else REAL_PROV
    try:
        frames = IC.load_frames(str(path), stride=CAPTURE_STRIDE)
        caps, _v0, _r = IC.run_capture(
            tag, frames, targets, f"/tmp/f1_{tag}_{'on' if hook else 'off'}")
    finally:
        FF.build_figure = REAL_BUILD
        RUN.provisional_seed_points = REAL_PROV
    return caps, list(BUILD_RECS), list(PROV_RECS)


def prov_metrics(rec, mask):
    try:
        if rec is None:
            return {"note": "provisional_seed_points not called this frame"}
        if rec.get("result") is None:
            return {"n_pts": 0, "note": "provisional_seed_points returned None"}
        pts = rec["result"]
        m = {"n_pts": int(len(pts))}
        bt = rec.get("bg_tracks")
        if bt is not None and len(bt) >= 3:
            _cv = np.asarray(bt[1], float)
            _bgv = np.asarray(bt[2], bool)
            if _bgv.ndim == 2 and len(_cv):
                _mx = np.clip(np.round(_cv[:, 0]).astype(int), 0, _bgv.shape[1] - 1)
                _my = np.clip(np.round(_cv[:, 1]).astype(int), 0, _bgv.shape[0] - 1)
                m["bgv_frac_finite_rows"] = float(_bgv[_my, _mx].mean())
                if len(pts):
                    _mm = np.linalg.norm(pts[:, None, :] - _cv[None, :, :], axis=2)
                    m["bgv_frac_returned_pts"] = float(
                        _bgv[_my, _mx][_mm.argmin(1)].mean())
            elif _bgv.ndim == 1 and len(_bgv) == len(_cv):
                _fin = np.isfinite(_cv).all(1)
                m["bgv_frac_finite_rows"] = float(_bgv[_fin].mean()) if _fin.any() else None
        if len(pts) >= 2:
            d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            np.fill_diagonal(d, np.inf)
            nn = d.min(1)
            m["dup_ratio_nn_le_1px"] = float((nn <= 1.0).mean())
            m["median_nn_dist_px"] = float(np.median(nn))
        try:
            _flood, info = provisional_pop_is_flood(mask, pts, LINK_RADIUS)
            m["seed_cov"] = info.get("seed_cov")
            m["prov_mask_frac"] = info.get("mask_frac")
            m["link_radius"] = LINK_RADIUS
        except Exception as e:  # noqa: BLE001
            m["seed_cov_error"] = str(e)
        return m
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# [Stage3/N6] capture stride: IC.load_frames defaults to stride=2,
# so target index t is a CAPTURE index (frames[t] = source 2t) while
# iou_masks files are named by SOURCE index.  GT lookup must use
# t * CAPTURE_STRIDE (white k30 -> t0060, cat1 k26 -> t0052); the
# legacy t-as-source lookup silently missed (white) or read the
# wrong frame (cat1 t0026 for capture 26).
CAPTURE_STRIDE = 2


def target_metrics(tag, t, cap_fr, rec, prov_rec):
    mask = np.asarray(cap_fr["mask"], bool)
    enc = cap_fr.get("enclosure")
    si = cap_fr.get("seed_info") or {}
    out = {"tag": tag, "t": int(t),
           "mask_frac": float(mask.mean()),
           "mask_pixels": int(mask.sum()),
           "seed_pixels": cap_fr.get("seed_pixels"),
           "place_capture_rate": si.get("place_capture_rate"),
           "seed_source": cap_fr.get("seed_source"),
           "abstain_reason": cap_fr.get("abstain_reason"),
           "dispute_colour_only_px": si.get("dispute_colour_only_px"),
           "dispute_enc_only_px": si.get("dispute_texture_only_px"),
           }
    if enc is not None:
        enc = np.asarray(enc, float)
        out["enc_mean_in"] = float(enc[mask].mean()) if mask.any() else None
        out["enc_mean_out"] = float(enc[~mask].mean()) if (~mask).any() else None
        if out["enc_mean_in"] is not None and out["enc_mean_out"] is not None:
            out["enc_contrast"] = out["enc_mean_in"] - out["enc_mean_out"]
    # GT IoU where an exact-frame mask exists ([Stage3/N6]:
    # capture index -> source index via CAPTURE_STRIDE).
    _gt_t = int(t) * CAPTURE_STRIDE
    out["gt_frame"] = _gt_t
    gt_path = ROOT / "docs/verification/iou_masks" / tag / f"t{_gt_t:04d}.png"
    if gt_path.exists():
        gt = np.asarray(Image.open(gt_path).convert("L")) > 127
        if gt.shape != mask.shape:
            gt = np.asarray(Image.fromarray((gt * 255).astype(np.uint8)).resize(
                (mask.shape[1], mask.shape[0]), Image.NEAREST)) > 127
        inter = int((mask & gt).sum())
        union = int((mask | gt).sum())
        out["iou"] = inter / union if union else None
        out["gt_mask_frac"] = float(gt.mean())
    else:
        out["iou"] = None
    if rec is not None and "disp_mask" in rec:
        parh = rec.get("par_hard")
        parh = np.zeros_like(mask) if parh is None else np.asarray(parh, bool)
        disp = np.asarray(rec["disp_mask"], bool)
        seedm = np.asarray(rec["seed_mask"], bool)
        admitted = mask & ~seedm
        out["attribution"] = {
            "dispute_colour_only_enc_ge_065": rec.get(
                "dispute_colour_only_enc_ge_065"),
            "dispute_colour_only_enc_eq_050": rec.get(
                "dispute_colour_only_enc_eq_050"),
            "par_waived_by_enc_gt_085_counter": rec.get(
                "par_waived_by_enc_gt_085"),
            "depth_resets": rec.get("depth_resets"),
            "depth_resets_surrounded_by_disputed": rec.get(
                "depth_resets_surrounded_by_disputed"),
            "disputed_crossing_strong_wall_counter": rec.get(
                "disputed_crossing_strong_wall"),
            "disp_depth_max": int(np.asarray(rec["disp_depth"]).max()),
            "disp_mask_px": int(disp.sum()),
            "par_hard_px": int(parh.sum()),
            "par_hard_inside_mask_px": int((parh & mask).sum()),
            "seed_mask_px": int(seedm.sum()),
            "seed_on_par_hard_px": int((seedm & parh).sum()),
            "disputed_on_par_hard_px": int((disp & mask & parh).sum()),
            "region_pre_fill_px": int(np.asarray(
                rec["region_pre_fill"], bool).sum()),
            "fill_growth_px": int((mask & ~np.asarray(
                rec["region_pre_fill"], bool)).sum()),
            "warmfloor_globalok_not_shade_px": int((
                admitted & np.asarray(rec["global_ok"], bool)
                & ~np.asarray(rec["shade_dir_ok"], bool)).sum()),
            "admitted_near_ok_px": int((
                admitted & np.asarray(rec["near_ok"], bool)).sum()),
            "admitted_global_only_px": int((
                admitted & np.asarray(rec["global_ok"], bool)
                & ~np.asarray(rec["near_ok"], bool) & ~disp).sum()),
            "disputed_admitted_dglob_le_gate_px": int((
                mask & disp
                & (np.asarray(rec["d_glob"], float) <= COLOUR_GATE)).sum()),
        }
        if enc is not None:
            waived = parh & (enc > 0.85) & mask
            out["attribution"]["par_waived85_in_mask_px"] = int(waived.sum())
            out["attribution"]["par_waived85_clean_px"] = int(
                (waived & ~disp).sum())
        layers = rec.get("_layers") or {}
        if "shadow" in layers and "strength" in layers:
            sh = np.asarray(layers["shadow"], float)
            st = np.asarray(layers["strength"], float)
            out["attribution"]["layers_shapes"] = {
                "shadow": list(sh.shape), "strength": list(st.shape)}
            if sh.shape == mask.shape and st.shape == mask.shape:
                out["attribution"]["disputed_strong_unshadowed_px"] = int((
                    disp & mask & parh & (sh < 0.5) & (st > 0)).sum())
    if rec is not None and "disp_mask" not in rec:
        out["attribution"] = {"note": "abstain/early-return: no field copies",
                              "counters_present": sorted(
                                  k for k in rec if not k.startswith("_"))}
    out["provisional"] = prov_metrics(prov_rec, mask)
    return out


def match_record(recs, mask):
    for rec in recs:
        if rec["_mask"].shape == mask.shape and bool(
                (rec["_mask"] == mask).all()):
            return rec
    return None


def main():
    import os as _os
    plan = [("white", ROOT / "zds_32c2f85789855cc883a8483279c75f99.mp4", [15, 30]),
            ("cat1", ROOT / "cat1.mov", [15, 26]),
            ("cat3", ROOT / "cat3.mov", [15, 25]),
            ("cat5", ROOT / "cat5.mov", [15, 51])]
    _only = _os.environ.get("F1_ONLY")
    if _only:
        plan = [t for t in plan if t[0] in _only.split(",")]
    results = {"parity": {}, "targets": {}}
    for tag, path, targets in plan:
        t0 = time.time()
        import os
        _prev = {}
        _pf = ROOT / "docs/verification/f1_baseline.json"
        if _pf.exists():
            try:
                _prev = json.loads(_pf.read_text()).get("parity", {})
            except Exception:
                _prev = {}
        if tag in ("white", "cat1") and not (
                os.environ.get("SKIP_PARITY") and tag in _prev):
            caps_off, _, _ = run_tag(tag, path, targets, hook=False)
            caps_on, recs, provs = run_tag(tag, path, targets, hook=True)
            par = {}
            for t in targets:
                a = caps_off[t].get("figure_region")
                b = caps_on[t].get("figure_region")
                if a is None or b is None:
                    par[str(t)] = {"both_none": a is None and b is None}
                    continue
                par[str(t)] = {
                    "mask_bit_exact": bool(np.array_equal(a["mask"], b["mask"])),
                    "prob_bit_exact": bool(np.array_equal(a["prob"], b["prob"])),
                    "seed_info_equal": a["seed_info"] == b["seed_info"],
                }
            results["parity"][tag] = par
            caps = caps_on
        elif tag in ("white", "cat1"):
            results["parity"][tag] = _prev[tag]
            caps, recs, provs = run_tag(tag, path, targets, hook=True)
        else:
            caps, recs, provs = run_tag(tag, path, targets, hook=True)
        (ROOT / "docs/verification/f1_baseline.json").write_text(
            json.dumps(results, indent=1, default=str) + "\n")
        print(f"[{tag}] captures done in {time.time()-t0:.1f}s "
              f"build_recs={len(recs)} prov_recs={len(provs)}", flush=True)
        prov_by_index = {}
        for _pr in provs:
            prov_by_index.setdefault(_pr.get("frame_idx"), _pr)
        for t in targets:
            cap_fr = caps[t].get("figure_region")
            if cap_fr is None:
                results["targets"][f"{tag}:t{t}"] = {
                    "tag": tag, "t": t, "figure_region": None}
                continue
            rec = match_record(recs, np.asarray(cap_fr["mask"], bool))
            # [Audit fix] align provisional recs by BUILD-REC index
            # (prov frame_idx = BUILD_RECS length at call time), not
            # by absolute frame t: frames where _update_figure_gain
            # is skipped/abstained desync the two counters.
            _rec_idx = next((i for i, r in enumerate(recs)
                             if r is rec), None) if rec is not None else None
            prov_rec = prov_by_index.get(_rec_idx) \
                if _rec_idx is not None else None
            try:
                results["targets"][f"{tag}:t{t}"] = target_metrics(
                    tag, t, cap_fr, rec, prov_rec)
            except Exception as e:  # noqa: BLE001
                import traceback; traceback.print_exc()
                results["targets"][f"{tag}:t{t}"] = {
                    "tag": tag, "t": t, "error": f"{type(e).__name__}: {e}"}
    out_json = ROOT / "docs/verification/f1_baseline.json"
    out_json.write_text(json.dumps(results, indent=1, default=str) + "\n")
    # markdown summary
    lines = ["# F1 baseline telemetry (floor-spill attribution)",
             "",
             "Parity (hook OFF vs ON, live runner):",
             ]
    for tag, par in results["parity"].items():
        for t, p in par.items():
            lines.append(f"- {tag} t{t}: mask_bit_exact={p.get('mask_bit_exact')} "
                         f"prob_bit_exact={p.get('prob_bit_exact')} "
                         f"seed_info_equal={p.get('seed_info_equal')}")
    lines += ["",
              "| tag:t | mask_frac | place_cap | enc_in | enc_out | "
              "enc_contrast | dispute_co | co≥.65 | co==.5 | par_waive85 | "
              "depth_resets(surr) | disp_strong_wall | seed_on_par | "
              "warmfloor | IoU |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, m in results["targets"].items():
        if m.get("figure_region") is None and "mask_frac" not in m:
            lines.append(f"| {key} | no figure_region | | | | | | | | | | | | | |")
            continue
        a = m.get("attribution") or {}
        def f(v, nd=4):
            return "-" if v is None else f"{float(v):.{nd}f}"
        lines.append(
            f"| {key} | {f(m.get('mask_frac'))} | {f(m.get('place_capture_rate'))} "
            f"| {f(m.get('enc_mean_in'),3)} | {f(m.get('enc_mean_out'),3)} "
            f"| {f(m.get('enc_contrast'),3)} | {m.get('dispute_colour_only_px')} "
            f"| {a.get('dispute_colour_only_enc_ge_065')} "
            f"| {a.get('dispute_colour_only_enc_eq_050')} "
            f"| {a.get('par_waived_by_enc_gt_085_counter')} "
            f"| {a.get('depth_resets')}({a.get('depth_resets_surrounded_by_disputed')}) "
            f"| {a.get('disputed_crossing_strong_wall_counter')} "
            f"| {a.get('seed_on_par_hard_px')} "
            f"| {a.get('warmfloor_globalok_not_shade_px')} | {f(m.get('iou'),3)} |")
    lines += ["",
              "Full per-target attribution + provisional (S8/S10) numbers: "
              "`f1_baseline.json`.",
              ""]
    (ROOT / "docs/verification/f1_baseline.md").write_text("\n".join(lines))
    print("WROTE", out_json, flush=True)


if __name__ == "__main__":
    main()
