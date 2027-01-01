### `scripts/eval_figure_iou.py:1-584`

```python
#!/usr/bin/env python3
"""[Build Z7e] Cross-dataset mask-IoU evaluation for the read-only
figure layer F (``p6ext/figure.py``).

Scoreboards are STRICTLY SEPARATE: this script reports SegTrackv2 /
Bonn-balloon / synthetic mask IoU only -- never mix these numbers
with the cat1/cat3/cat5 X-ray diagnostics, ETH-80 rotation, or
Stage-0b perspective results.

Modes
-----
--synthetic
    Deterministic built-in sequence (textured background, moving
    textured disk, exact GT masks).  Cold start seeded ONCE from the
    first GT mask's eroded core (labelled GT-seeded), then the
    production temporal-persistence protocol (warped previous
    verified F, enclosure + Lab gates).  Readiness smoke test.

--dir IMAGES MASKS
    Per-frame ORACLE seeding: seeds are the eroded core of that
    frame's GT mask (upper-bound diagnostic for the growth rule,
    NOT deployable performance -- always reported as "oracle").
    Drop-in for any directory of ``<stem>.png`` images with
    same-stem binary GT masks (SegTrackv2 layout on disk).

--trace PKL --video MOV --masks DIR
    Realistic protocol replaying a recorded runner trace (snapshots
    + gated bank, honest regime flags since Z7e): cold seeds from
    memory-matched anchor pairs through ``filter_seed_points`` plus
    verified-F temporal persistence.  Frame indices in the trace
    must line up with ``<index>.png`` masks in MASKS.

All modes sweep ``SeedFilterConfig.enc_min`` (default
0.15/0.25/0.30/0.40) and report per-frame IoU, median/IQR, pop rate,
and median enclosure contrast (mean_in_mask - mean_out_of_mask).

[Build Z9.5 F16] parity notes: seed filter + growth run the
runner's FigureConfig/SeedFilterConfig bindings (support-bound
link_radius, texture-ridge enclosure, eroded belief core).
Residual divergences needing live runner state, deliberately NOT
replayed: the ego-compensated parallax veto maps, the fused
depth-order gain raster, and the static_matched seed pool.
Trace-mode link_radius uses the recorded snapshot's
support_radius (runner uses the current map's).

Examples (PC agent, SegTrackv2 on disk)::

    python scripts/eval_figure_iou.py --dir <SegTrackv2_frames_dir> <SegTrackv2_masks_dir> --json segtrackv2_iou.json
    python scripts/eval_figure_iou.py --synthetic

Bonn RGB-D balloon has pose/depth GT but no instance masks in this
repo's copy, so it cannot be scored here until masks exist::

    python scripts/eval_figure_iou.py --dir <balloon_rgb_dir> <balloon_mask_dir> --json bonn_balloon_iou.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from consensus.consensus import compute_boundary_layers
from figure.figure import SeedFilterConfig, TemporalFigurePersistence, build_figure, filter_seed_points, seeds_from_points
from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from enclosure.enclosure import _enclosure_map


# ----------------------------------------------------------------------
# IoU core (pure functions -- unit tested exactly)
# ----------------------------------------------------------------------
def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-union of two binary masks.  Two empty
    masks score 1.0 (perfect agreement on absence); empty vs
    non-empty scores 0.0."""
    p = np.asarray(pred, bool)
    g = np.asarray(gt, bool)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    union = int((p | g).sum())
    if union == 0:
        return 1.0
    return float((p & g).sum()) / float(union)


def _iqr(xs) -> float:
    if len(xs) < 2:
        return 0.0
    q1, q3 = np.percentile(np.asarray(xs, float), (25.0, 75.0))
    return float(q3 - q1)


def _load_image(path):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _load_mask(path):
    import cv2
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"cannot read mask {path}")
    return m > 127


def _sample(field, pts, shape):
    h, w = shape
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return field[ys, xs]


def _run_frame(image, flow, cand_pts, cand_pc, belief_mask, belief_lab,
               enc_min, origins=None, link_radius=None):
    """One F frame through the production seed filter + growth.
    Returns the FigureRegion (abstains honestly on empty seeds)."""
    layers = compute_boundary_layers(image, flow=flow)
    shape = image.shape[:2]
    kept = np.zeros((0, 2), float)
    finfo = {"reason": "empty_candidates"}
    if cand_pts is not None and len(cand_pts):
        # [Build Z9.5 F16] production parity: the runner's frame
        # enclosure is computed WITH the texture ridge
        # (runner._frame_enc_map); the eval previously used the
        # unridged map, so seed-filter enclosure gating replayed
        # a different F than production.
        enc_map, _ = _enclosure_map(image, image.ndim == 3, layers,
                                    texture_ridge=True)
        penc = _sample(enc_map, cand_pts, shape)
        plab = None
        if image.ndim == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab_img = np.stack(_rgb_to_lab(image), axis=-1)
            plab = _sample(lab_img, cand_pts, shape)
        # [Build Z7g] production parity: cold-origin candidates
        # carry is_cold into the filter (cold re-acquisition).
        _is_cold = None
        if origins is not None:
            _org_arr = np.asarray(origins, dtype=object)
            if len(_org_arr) == len(np.asarray(cand_pts)):
                _is_cold = np.asarray(_org_arr == "cold", bool)
        # [Build Z8a.1 #6] production parity: same dominant-border
        # appearance modes the runner feeds the seed filter.
        _bmodes = None
        if image.ndim == 3:
            try:
                from figure.figure import border_appearance_modes
                _bmodes = border_appearance_modes(
                    lab_img, shape,
                    SeedFilterConfig(enc_min=float(enc_min)))
            except Exception:
                _bmodes = None
        # [Build Z9.5 F16] production parity: the runner binds
        # link_radius to the current map's support radius
        # (floor 12px, Z7f audit fix); the eval silently used the
        # 28px library default.  Trace mode threads the recorded
        # snapshot's support_radius; oracle/synthetic modes have
        # no place map and take the runner floor.
        _lr = 12.0 if link_radius is None else max(12.0, float(link_radius))
        kept, finfo = filter_seed_points(
            np.asarray(cand_pts, float), cand_pc, plab,
            belief_mask=belief_mask, belief_lab=belief_lab,
            shape=shape, point_enc=penc, is_cold=_is_cold,
            border_modes=_bmodes,
            cfg=SeedFilterConfig(enc_min=float(enc_min),
                                 link_radius=_lr))
    seeds = seeds_from_points([(float(x), float(y)) for x, y in kept],
                              shape, radius=2) if len(kept) \
        else np.zeros(shape, bool)
    # [Build Z9.5 F16] production parity: runner FigureConfig
    # (runner._update_figure_gain) -- enc_texture_ridge=True is
    # the active difference (library default False); the other
    # constants duplicate the runner's explicit values so future
    # runner tuning drifts visibly here.  Residual divergences
    # (no parallax/depth-order maps, no static_matched pool --
    # both need live runner state) are documented in the module
    # docstring.
    from figure.figure import FigureConfig as _FigureConfig
    region = build_figure(
        image, layers, seeds, seed_info=finfo,
        cfg=_FigureConfig(step_l_gate=15.0, shade_l_gate=35.0,
                          texture_coh_hi=0.75, texture_coh_min=0.35,
                          parallax_hard=0.25))
    # [Build Z7f audit fix] recover each kept point's pool of origin
    # by exact-coordinate match (kept rows are verbatim input rows;
    # cold wins collisions, mirroring the runner) so the caller can
    # apply production persistence semantics.
    kept_origins = None
    if origins is not None and len(kept):
        _lut = {}
        for (_x, _y), _o in zip(np.asarray(cand_pts, float), origins):
            _k = (round(float(_x), 6), round(float(_y), 6))
            if _o == "cold" or _k not in _lut:
                _lut[_k] = _o
        kept_origins = np.array([
            _lut.get((round(float(x), 6), round(float(y), 6)), "cold")
            for x, y in kept])
    return region, layers, kept, kept_origins


def _contrast(region) -> float:
    if region.enclosure is None or region.abstain_reason is not None \
            or not region.mask.any() or region.mask.all():
        return float("nan")
    enc = np.asarray(region.enclosure, float)
    return float(enc[region.mask].mean() - enc[~region.mask].mean())


def evaluate(frames, gt_masks, seed_source, enc_sweep):
    """Run a sequence under each enclosure_min in the sweep.

    ``seed_source(t, ctx, persist)`` returns
    ``(points, pair_cos, belief_mask, belief_lab)`` for frame t,
    where ctx carries the previous frame image / predicted mask.
    Returns the summary dict (also printed by main)."""
    out = {"seed_mode": seed_source.__name__ if hasattr(
        seed_source, "__name__") else str(seed_source),
        "n_frames": len(frames), "sweep": {}}
    flows = [None]
    for t in range(1, len(frames)):
        import cv2
        g0 = cv2.cvtColor(frames[t - 1], cv2.COLOR_RGB2GRAY) \
            if np.ndim(frames[t - 1]) == 3 else frames[t - 1]
        g1 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY) \
            if np.ndim(frames[t]) == 3 else frames[t]
        flows.append(np.asarray(cv2.calcOpticalFlowFarneback(
            g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0), float))
    for enc_min in enc_sweep:
        persist = TemporalFigurePersistence()
        prev_pred = None
        prev_img = None
        ious, pops, contrasts, reasons = [], 0, [], {}
        for t, (img, gt) in enumerate(zip(frames, gt_masks)):
            _ss = seed_source(
                t, {"prev_pred": prev_pred, "prev_img": prev_img,
                    "gt": gt, "persist": persist,
                    "flow_bwd": _bwd_flow(frames, t)})
            pts, pc, bmask, blab = _ss[0], _ss[1], _ss[2], _ss[3]
            origins = _ss[4] if len(_ss) > 4 else None
            _link_radius = _ss[5] if len(_ss) > 5 else None
            region, _layers, kept, kept_origins = _run_frame(
                img, flows[t], pts, pc, bmask, blab, enc_min,
                origins=origins, link_radius=_link_radius)
            ious.append(mask_iou(region.mask, gt))
            if region.abstain_reason is None:
                pops += 1
                # [Build Z7f audit fix] production persistence
                # semantics (was a bare store(mask, img), which
                # let temporal-only pops re-anchor the prototype
                # onto the grown mask and never reported outcomes):
                # cold-kept points refresh the pure prototype;
                # temporal-only pops preserve it; outcomes reported
                # so TTL/corraboration match the runner exactly.
                if kept_origins is not None and len(kept):
                    _cold = np.asarray(kept)[kept_origins == "cold"]
                elif kept_origins is None and len(kept):
                    _cold = np.asarray(kept)   # unlabelled: all cold
                else:
                    _cold = np.zeros((0, 2), float)
                # [Build Z7g] runner parity: corroboration needs
                # >= 3 cold-kept points to reset the TTL clock.
                if len(_cold) >= 3:
                    persist.store(region.mask, img, lab_points=_cold)
                    persist.note_outcome(True, corroborated=True)
                else:
                    persist.store(region.mask, img, preserve_lab=True)
                    persist.note_outcome(True, corroborated=False)
                c = _contrast(region)
                if np.isfinite(c):
                    contrasts.append(c)
            else:
                persist.note_outcome(False)
                reasons[region.abstain_reason] = \
                    reasons.get(region.abstain_reason, 0) + 1
            prev_pred = region.mask
            prev_img = img
        out["sweep"][str(enc_min)] = {
            "iou_median": float(np.median(ious)) if ious else 0.0,
            "iou_iqr": _iqr(ious),
            "iou_min": float(np.min(ious)) if ious else 0.0,
            "pop_rate": pops / max(1, len(frames)),
            "enclosure_contrast_median": float(np.median(contrasts))
            if contrasts else None,
            "abstain_reasons": reasons,
            "iou_per_frame": [round(float(x), 4) for x in ious],
        }
    return out


def _bwd_flow(frames, t):
    if t == 0 or np.shape(frames[t - 1]) != np.shape(frames[t]):
        return None
    import cv2
    g1 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY) \
        if np.ndim(frames[t]) == 3 else frames[t]
    g0 = cv2.cvtColor(frames[t - 1], cv2.COLOR_RGB2GRAY) \
        if np.ndim(frames[t - 1]) == 3 else frames[t - 1]
    return np.asarray(cv2.calcOpticalFlowFarneback(
        g1, g0, None, 0.5, 3, 15, 3, 5, 1.2, 0), float)


# ----------------------------------------------------------------------
# seed-source protocols
# ----------------------------------------------------------------------
def synthetic_sequence(n_frames=24, size=(96, 128), seed=7):
    """Deterministic textured-bg moving-disk sequence + exact GT."""
    rng = np.random.default_rng(seed)
    h, w = size
    bg = (105 + 28 * rng.standard_normal((h, w, 3))).clip(0, 255)
    from scipy.ndimage import uniform_filter as _uf
    for c in range(3):
        bg[:, :, c] = _uf(bg[:, :, c], size=3, mode="reflect")
    frames, masks = [], []
    yy, xx = np.mgrid[0:h, 0:w]
    for t in range(n_frames):
        cx = 26 + 2.2 * t
        cy = 48 + 6 * np.sin(t / 4.0)
        r = 16
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        img = bg.copy()
        tex = 55 + 30 * rng.standard_normal((h, w))
        obj = np.stack([np.full((h, w), 150.0) + tex,
                        np.full((h, w), 70.0) + 0.6 * tex,
                        np.full((h, w), 60.0) + 0.4 * tex], axis=-1)
        img[m] = obj[m]
        frames.append(img.clip(0, 255).astype(np.uint8))
        masks.append(m)
    return frames, masks


def seed_gt_cold_then_temporal(t, ctx):
    """--synthetic protocol: GT-eroded core seeds the FIRST frame
    only; afterwards production temporal persistence (warped
    previous verified F core points, enclosure + Lab gated)."""
    persist = ctx["persist"]
    if t == 0:
        pts = persist.core_points(np.asarray(ctx["gt"], bool))
        return pts, None, None, None, np.full(len(pts), "cold")
    if persist.active and ctx["flow_bwd"] is not None:
        warped = persist.warp_forward(ctx["flow_bwd"])
        if warped is not None and warped.any():
            pts = persist.core_points(warped)
            # [Build Z9.5 F16] belief mask = 2px-eroded warped
            # core (runner + trace-mode parity; raw warped was
            # passed here).
            from scipy.ndimage import binary_erosion as _erode_syn
            _core_syn = _erode_syn(warped, structure=np.ones((3, 3), bool),
                                   iterations=2)
            _bmask_syn = _core_syn if _core_syn.any() else warped
            return pts, None, _bmask_syn, persist.lab, \
                np.full(len(pts), "temporal")
    return np.zeros((0, 2), float), None, None, None, \
        np.zeros((0,), dtype=object)


def seed_oracle_gt(t, ctx):
    """--dir protocol: per-frame GT-eroded core (ORACLE upper bound)."""
    pts = ctx["persist"].core_points(np.asarray(ctx["gt"], bool))
    return pts, None, None, None, np.full(len(pts), "cold")


def make_seed_trace_mode(snaps_by_t, bank, frames_by_t):
    """--trace protocol factory: cold matched-anchor pairs from the
    recorded snapshots (honest regime flags) + temporal persistence."""
    from attention_memory.memory_attention import AttentionConfig, MemoryAttention

    def seed_trace(t, ctx):
        persist = ctx["persist"]
        snap = snaps_by_t.get(t)
        pts_list, pc_list = [], []
        origins = []
        if snap is not None and bank:
            attn = MemoryAttention(AttentionConfig())
            attn._bank = list(bank)
            pr = attn.matched_anchor_pairs(snap)
            if pr is not None and len(pr[0]):
                pts_list.append(pr[0])
                pc_list.append(pr[1])
                origins.append("cold")
        warped = None
        if persist.active and ctx["flow_bwd"] is not None:
            warped = persist.warp_forward(ctx["flow_bwd"])
            if warped is not None and warped.any():
                tp = persist.core_points(warped)
                if len(tp):
                    pts_list.append(tp)
                    pc_list.append(np.full(len(tp), 1.0))
                    origins.append("temporal")
        if not pts_list:
            return np.zeros((0, 2), float), None, None, None, \
                np.zeros((0,), dtype=object)
        pts = np.vstack(pts_list)
        pc = np.concatenate(pc_list)
        _org = np.concatenate([
            np.full(len(p), o) for p, o in zip(pts_list, origins)])
        # [Build Z7g] belief mask = ERODED core of the warped
        # mask (production runner parity), not the raw warped
        # mask: the 2px erosion keeps frontier-band drift out of
        # the core-interior test; fall back to raw warped when
        # erosion empties a thin mask.
        bmask = None
        if persist.active and warped is not None:
            from scipy.ndimage import binary_erosion as _erode_ev
            _core_ev = _erode_ev(warped, structure=np.ones((3, 3), bool),
                                 iterations=2)
            bmask = _core_ev if _core_ev.any() else warped
        blab = persist.lab if persist.active else None
        # [Build Z9.5 F16] runner binds link_radius to the CURRENT
        # map's support radius; the recorded snapshot's support
        # is the closest trace-available equivalent.
        _sup = float(getattr(snap, "support_radius", 0.0) or 0.0) \
            if snap is not None else 0.0
        return pts, pc, bmask, blab, _org, _sup

    seed_trace.__name__ = "trace_cold_plus_temporal"
    return seed_trace


# ----------------------------------------------------------------------
def _print_summary(res, label):
    print(f"== {label} (seed_mode={res['seed_mode']}, "
          f"n={res['n_frames']})")
    for enc_min in sorted(res["sweep"], key=float):
        s = res["sweep"][enc_min]
        print(f"  enc_min={enc_min}: IoU med={s['iou_median']:.3f} "
              f"IQR={s['iou_iqr']:.3f} min={s['iou_min']:.3f} "
              f"pop={s['pop_rate']:.2f} "
              f"enc_contrast={s['enclosure_contrast_median']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true",
                    help="built-in synthetic smoke sequence")
    ap.add_argument("--dir", nargs=2, metavar=("IMAGES", "MASKS"),
                    help="image dir + GT mask dir (same stems)")
    ap.add_argument("--trace", metavar="PKL",
                    help="recorded runner trace pkl (snapshots+bank)")
    ap.add_argument("--fig-iou", metavar="PKL",
                    help="[Build Z8a.1 #6] direct IoU of the trace's "
                         "PRODUCTION figure masks vs hand masks in "
                         "--masks dir (tNNNN.png); no replay")
    ap.add_argument("--video", metavar="MOV",
                    help="video frames for --trace mode")
    ap.add_argument("--masks", metavar="DIR",
                    help="GT mask dir for --trace mode (<index>.png)")
    ap.add_argument("--enc-sweep", nargs="+", type=float,
                    default=[0.15, 0.25, 0.30, 0.40])
    ap.add_argument("--json", metavar="PATH", dest="json_out")
    args = ap.parse_args(argv)

    if args.fig_iou:
        # [Build Z8a.1 #6] direct production-figure IoU: the masks
        # the runner actually emitted in the trace vs hand masks.
        # Abstentions score IoU 0 with their reason (honest: a
        # blanket lock and a clean abstain are different failures
        # and the per-row status keeps them apart).
        if not args.masks:
            print("--fig-iou needs --masks DIR", file=sys.stderr)
            return 2
        import pickle
        data = pickle.load(open(args.fig_iou, "rb"))
        figs = data.get("figures") or {}
        rows = []
        for mp in sorted(os.listdir(args.masks)):
            if not mp.lower().endswith(".png"):
                continue
            stem = mp.rsplit(".", 1)[0]
            try:
                t = int(stem.lstrip("t"))
            except ValueError:
                continue
            gt = _load_mask(os.path.join(args.masks, mp))
            f = figs.get(t)
            if f is None:
                rows.append({"t": t, "status": "no_figure", "iou": 0.0,
                             "gt_frac": float(gt.mean())})
                continue
            si = f.get("seed_info") or {}
            if f.get("abstain_reason") is not None:
                rows.append({"t": t,
                             "status": f"abstain:{f['abstain_reason']}",
                             "iou": 0.0, "frac": 0.0,
                             "gt_frac": float(gt.mean()),
                             "border_app": si.get("border_app")})
                continue
            pred = np.asarray(f["mask"], bool)
            rows.append({"t": t, "status": "popped",
                         "iou": float(mask_iou(pred, gt)),
                         "frac": float(pred.mean()),
                         "gt_frac": float(gt.mean()),
                         "border_app": si.get("border_app"),
                         "n_border_app_rejected":
                             si.get("n_border_app_rejected")})
        ious = [r["iou"] for r in rows]
        # [Build Z8d Part 1 #5] label aggregations explicitly:
        # "all_frames" scores abstentions as IoU 0 (end-to-end
        # production behaviour); "popped_only" averages only
        # popped frames (ablation-from-stored-seeds probes live
        # in the latter world and must never be quoted as the
        # former).
        _pop = [r["iou"] for r in rows if r["status"] == "popped"]
        res = {"mode": "fig_direct", "trace": args.fig_iou,
               "masks": args.masks, "n": len(rows),
               "aggregation": "all_frames",
               "iou_mean": float(np.mean(ious)) if ious else 0.0,
               "iou_median": float(np.median(ious)) if ious else 0.0,
               "iou_mean_popped_only":
                   float(np.mean(_pop)) if _pop else 0.0,
               "n_popped": len(_pop),
               "rows": rows}
        print(f"== fig-direct IoU on {args.fig_iou} vs {args.masks} "
              f"(n={len(rows)} mean={res['iou_mean']:.3f} "
              f"median={res['iou_median']:.3f})")
        for r in rows:
            print(f"  t={r['t']:04d} {r['status']:<28s} "
                  f"IoU={r['iou']:.3f} frac={r.get('frac', 0.0):.3f} "
                  f"gt={r.get('gt_frac', 0.0):.3f} "
                  f"border={r.get('border_app')}")
        if args.json_out:
            with open(args.json_out, "w") as fh:
                json.dump(res, fh, indent=1)
        return 0

    if args.synthetic:
        frames, masks = synthetic_sequence()
        res = evaluate(frames, masks, seed_gt_cold_then_temporal,
                       args.enc_sweep)
        label = "synthetic (GT-seeded cold start, then temporal)"
    elif args.dir:
        idir, mdir = args.dir
        stems = sorted(f.rsplit(".", 1)[0]
                       for f in os.listdir(idir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg")))
        frames, masks = [], []
        for s in stems:
            ip = next(p for p in os.listdir(idir)
                      if p.rsplit(".", 1)[0] == s)
            mp = next((p for p in os.listdir(mdir)
                       if p.rsplit(".", 1)[0] == s), None)
            if mp is None:
                continue
            frames.append(_load_image(os.path.join(idir, ip)))
            masks.append(_load_mask(os.path.join(mdir, mp)))
        if not frames:
            print("no matched image/mask pairs found", file=sys.stderr)
            return 2
        res = evaluate(frames, masks, seed_oracle_gt, args.enc_sweep)
        label = f"oracle GT-core seeding on {idir}"
    elif args.trace and args.video and args.masks:
        import pickle
        from inspect_channels import load_frames
        data = pickle.load(open(args.trace, "rb"))
        snaps = data["snapshots"]
        bank = data.get("bank") or []
        frames_all = load_frames(args.video, stride=1, width=128)
        ts = sorted(snaps.keys())
        frames = [frames_all[t] for t in ts]
        masks = [_load_mask(os.path.join(args.masks, f"{t:04d}.png"))
                 for t in ts]
        snaps_by_t = {t: snaps[t] for t in ts}
        seed_fn = make_seed_trace_mode(snaps_by_t, bank, frames_all)
        res = evaluate(frames, masks, seed_fn, args.enc_sweep)
        label = f"trace-replay protocol on {args.video}"
    else:
        ap.error("one of --synthetic | --dir IMAGES MASKS | "
                 "--trace PKL --video MOV --masks DIR is required")
    _print_summary(res, label)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"label": label, **res}, f, indent=1)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

### `scripts/inspect_channels.py:1-1500`

```python
#!/usr/bin/env python3
"""Build Z5 visual-layers audit (read-only): what the front-end lenses,
nodes and the four segregated channels actually produce on cat1/cat5,
and how zero-Gabor tracked rebuilds (t>0) differ from the full front-end
(t=0) on the exact same frame.  Mirrors scripts/inspect_memory.py's
runner setup exactly (enroll + Stage1Runner closed loop, strict 2D),
with the five Z4 flags ON; additionally builds, per target frame, the
FULL front-end place map (frontend.load_view + build_place_map) and a
legacy ungated zero-Gabor tracked map for drift isolation.

Outputs (docs/verification/xray_channels by default):
  lenses_<tag>_t*.png        every DenseField map, large, with stats
  nodes_<tag>_t*.png         dense/graph funnel + baseline-vs-Z4 places
  channel_<ch>_<tag>_t*.png  per-channel reconstructions on the real image
  t0_vs_tracked_<tag>_t*.png full vs zero-Gabor tracked, same frame
  channel_stats.json         dead/flat/saturated + separation + drift
  index.html
Nothing here feeds back into production; no numbers are hidden.
"""
import argparse
import datetime
import json
import math
import os
import sys
import tempfile
import textwrap
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
CH_ATTR = {"BOUNDARY": "boundary", "COLOUR": "colour",
           "SURFACE": "surface", "STRUCTURE": "structure"}
import contracts.contracts as _CT
from channels_placemap.placemap_v2_precompute import (
    RING_RADII, SECTOR_CENTERS)
DIMS = {ch: int(_CT.READOUT_DIMS[ch]) for ch in CHANNELS}
TARGETS = {"cat1": [15, 19, 22, 26, 38, 54, 81],
           "cat5": [51, 238, 239], "cat3": [25, 100, 200],
           "white": [10, 30, 50]}
#: [Phase D] clip file per tag (white's file is a content hash).
CLIP_FILES = {"white": "zds_32c2f85789855cc883a8483279c75f99.mp4"}
EDGE_COLORS = {
    "contour_collinear": "#2ca02c", "contour_cocircular": "#17becf",
    "corner_turn": "#d62728", "parallel_edge": "#9467bd",
    "termination": "#e377c2", "amodal_link": "#7f7f7f",
    "border_ownership": "#ff7f0e", "junction_link": "#8c564b",
    "colour_smooth": "#7fb069", "colour_continues": "#4d908e",
    "contrast_step": "#d62728",
    "texture_consistent": "#2ca02c", "shading_continuity": "#1f77b4",
    "fold_step": "#e377c2", "texture_boundary": "#ff7f0e",
    "surface_fold": "#d62728",
    "bilateral_symmetry": "#17becf", "containment": "#2ca02c",
    "part_offset": "#ff7f0e", "radial_layout": "#7f7f7f",
    "adjacency": "#bcbd22",
}
CHANNEL_KINDS = {
    "BOUNDARY": ("contour_collinear", "contour_cocircular", "corner_turn",
                 "parallel_edge", "termination", "amodal_link",
                 "border_ownership", "junction_link"),
    "COLOUR": ("colour_smooth", "colour_continues", "contrast_step"),
    "SURFACE": ("texture_consistent", "shading_continuity", "fold_step",
                "texture_boundary", "surface_fold"),
    "STRUCTURE": ("part_offset", "radial_layout", "bilateral_symmetry",
                  "adjacency", "containment"),
}


def r6(x):
    try:
        v = float(x)
    except Exception:
        return None
    return None if not math.isfinite(v) else round(v, 6)


# --------------------------------------------------------------- frame io
def load_frames(path, stride=2, width=128):
    import cv2
    cv2.setNumThreads(1)  # [Build Z7a determinism] see pc_eval_video.py
    cap = cv2.VideoCapture(path)
    frames, idx = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            h, w = fr.shape[:2]
            frames.append(cv2.resize(
                fr, (width, max(1, round(h * width / w))),
                interpolation=cv2.INTER_AREA))
        idx += 1
    cap.release()
    return frames


# --------------------------------------------------------------- captures
def readout_matrices(pm, surface_lum_only=True):
    """pm -> per-channel (n, dim) float arrays + place metadata.

    ``surface_lum_only`` must match the mode the map was BUILT with
    (production default True: build_place_map/build_tracked_map);
    panel_surface labels SURFACE[26]/[27] from it (Commit A)."""
    rods = {r.place_id: r for r in pm.readouts}
    n = len(pm.places)
    mats = {}
    for ch in CHANNELS:
        attr = CH_ATTR[ch]
        m = np.zeros((n, DIMS[ch]), dtype=np.float64)
        for i, p in enumerate(pm.places):
            v = np.asarray(getattr(rods[p.place_id], attr, ()), float)
            k = min(DIMS[ch], len(v))
            if k:
                m[i, :k] = v[:k]
        mats[ch] = m
    #: [Remediation R3/F10] flags derived from the REAL BOUNDARY
    #: readout slots (edge_flags is never populated by the builder,
    #: so the X-ray flag markers silently never fired); any extra
    #: legacy edge_flags names keep their old behaviour.
    _BND_FLAG_SLOTS = {"corner": 24, "junction": 25, "border_own": 26,
                       "t_junction": 28, "vertex_junction": 29,
                       "termination": 30}
    flags = {}
    for _nm, _idx in _BND_FLAG_SLOTS.items():
        _col = []
        for _p in pm.places:
            _rod = rods.get(_p.place_id)
            _b = getattr(_rod, "boundary", None) if _rod is not None else None
            _col.append(float(_b[_idx])
                        if (_b is not None and len(_b) > _idx) else 0.0)
        flags[_nm] = np.array(_col, float)
    for _nm in sorted({k for p in pm.places for k, _ in p.edge_flags}
                      - set(flags)):
        flags[_nm] = np.array(
            [dict(p.edge_flags).get(_nm, 0.0) for p in pm.places], float)
    return {
        "mats": mats,
        "anchors": np.array([p.anchor for p in pm.places], float).reshape(-1, 2),
        "frame_angle": np.array([p.frame_angle for p in pm.places], float),
        "place_ids": [p.place_id for p in pm.places],
        "landmarks": [str(p.landmark) for p in pm.places],
        "fw": np.array([p.figure_weight for p in pm.places], float),
        "flags": flags,
        "centroid": tuple(map(float, pm.centroid)),
        "extent": float(pm.extent),
        "support": float(pm.support_radius),
        "view_id": str(pm.view_id),
        "surface_lum_only": bool(surface_lum_only),
    }


def geom_edges(geoms, idx_of):
    out, counts = {}, {}
    if not geoms:
        return out, counts
    for ch in CHANNELS:
        g = geoms.get(ch)
        if g is None:
            continue
        counts[ch] = dict(Counter(e.kind for e in g.edges))
        lst = []
        for e in g.edges:
            if e.a in idx_of and e.b in idx_of:
                lst.append((idx_of[e.a], idx_of[e.b], e.kind, float(e.weight)))
        out[ch] = lst
    return out, counts


def run_capture(tag, frames, targets, tmp_root, z5=False):
    """Z4 closed-loop run; lightweight capture every frame, rich at targets."""
    import pc_eval_video as PEV
    from motion_ego_rigidity.accumulate import Evidence
    from orchestrator.runner import Stage1Runner
    _enr = {}  # [Commit G2/F29] coverage_fill kwarg removed (sole path)
    stored, view0 = PEV.enroll(frames, tag, tmp_root, **_enr)
    _z5kw = {}  # [Part 4] Z5 sole path
    r = Stage1Runner(
        [stored], llr_profile=PEV.harness_profile(),
        enable_ego_gate=True, enable_rigidity_2d=True,
        allow_ordinal_depth_edges=True, enable_top_down_feedback=True, **_z5kw)
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks()
    tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    tmax = min(max(targets) + 1, len(frames) - 1)
    caps = {}
    for t in range(tmax + 1):
        fr = frames[t]
        if t == 0:
            prev_xy = cur_xy = np.zeros((0, 2))
            bg = np.zeros(0, bool)
            fg = []
            ids = []
        else:
            ids, prev_xy, cur_xy, ages = tr.step(
                PEV._track_gray(frames[t - 1]), PEV._track_gray(fr))
            bt, _ = PEV._border_textured(PEV._track_gray(fr))
            if len(ids):
                bg, _m = PEV.split_bg_fg(
                    prev_xy, cur_xy, ages, (fr.shape[1], fr.shape[0]),
                    bg_disp_px=1.0, seed=t, border_textured=bt,
                    return_mode=True)
            else:
                bg = np.zeros(0, bool)
            fg = [i for i, b in zip(ids, bg) if not b]
            if isinstance(_m, str) and _m.startswith("abstain"): fg = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
        r.step_frame(image=fr, prev_xy=prev_xy, cur_xy=cur_xy, bg_mask=bg,
                     tracked_ids=fg, bg_tracked_ids=list(ids),
                     view_id=f"tracked:{t}", object_id=tag,
                     depths=None, prev_graph=view0.graph if t == 0 else None,
                     fg_mask=None, R_cam_part=None, c_cam=None,
                     ref_dist=None, part_id="part")
        pm = r.current_map
        bel = r.last_top_down_belief
        cap = {"t": t, "tracked_fresh": bool(pm is not None
                                             and pm.view_id == f"tracked:{t}"),
               "belief": {
                   "active": bool(bel.active) if bel else False,
                   "bbox": (tuple(map(float, bel.expected_fg_bbox))
                            if bel is not None and bel.expected_fg_bbox
                            else None),
                   "n_points": len(bel.expected_fg_points) if bel else 0,
                   "fg_tids": sorted(set(
                       list((bel.part_labels or {}).keys())
                       + list(bel.suppress_from_ego or ())), key=str)
                   if bel else [],
                   "confidence": float(bel.confidence) if bel else 0.0},
               "place_to_tid": {str(k): v for k, v in
                                (getattr(r, "_last_place_to_tid", {})
                                 or {}).items()}}
        _av = getattr(r, "last_attention_verdict", None)
        cap["verdict"] = None if _av is None else {
            "action": _av.action, "reason": _av.reason,
            "median": (None if _av.median_score is None
                       else round(float(_av.median_score), 4)),
            "cues": {k: (None if v is None else round(float(v), 3))
                     for k, v in (_av.cue_scores or {}).items()}}
        if pm is not None:
            cap["pm"] = readout_matrices(pm)
            cap["idx_of"] = {p.place_id: i for i, p in enumerate(pm.places)}
        if t in targets:
            cap["image"] = fr.copy()
            cap["prev_graph"] = r._prev_graph
            cap["positions2d"] = dict(r._positions2d or {})
            # [Phase B/Addendum-7] REAL runner figure captured at
            # this frame (panel_figure renders this, never a toy).
            _fr = getattr(r, "last_figure_region", None)
            if _fr is not None:
                cap["figure_region"] = {
                    "mask": np.asarray(_fr.mask, bool).copy(),
                    "prob": np.asarray(_fr.prob, np.float32).copy(),
                    "contour": np.asarray(_fr.contour, bool).copy(),
                    "enclosure": (None if _fr.enclosure is None else
                                  np.asarray(_fr.enclosure,
                                             np.float32).copy()),
                    "abstain_reason": _fr.abstain_reason,
                    "seed_source": _fr.seed_source,
                    "seed_info": dict(_fr.seed_info or {}),
                    "available": dict(_fr.available or {}),
                    "contributions": dict(_fr.contributions or {}),
                    "seed_pixels": int(_fr.seed_pixels),
                    "mask_pixels": int(_fr.mask_pixels),
                }
            else:
                cap["figure_region"] = None
            cap["edges"], cap["kind_counts"] = geom_edges(
                r.current_geoms, cap.get("idx_of", {}))
        caps[t] = cap
        print(f"[{tag}] capture t={t} fresh={cap['tracked_fresh']} "
              f"belief={cap['belief']['active']}", flush=True)
    return caps, view0, r


def full_build(image, tag, t, tmpdir, z5=False):
    import fixed_features.frontend as frontend
    from channels_placemap.continuity import build_channel_geometries
    from channels_placemap.placemap import build_place_map
    pth = Path(tmpdir) / f"{tag}_full_{t}.png"
    Image.fromarray(image).save(pth)
    view = frontend.load_view(str(pth))
    pm = build_place_map(str(pth), view_id=f"{tag}:full{t}", object_id=tag,
                         descriptor_version="v1", view_input=view)  # [Part 3] was "v2"
    #: [Part 4] sole path (z5 flag kept only for CLI compatibility).
    geoms = build_channel_geometries(pm, str(pth), view_fields=view.fields)
    return view, pm, geoms


_Z5_FLAG = False  # set by main() (--enable-z5); legacy_tracked honours it


def _tracked_mode():
    #: [Build Z7a] actual active tracked-build mode name for titles
    #: (was a hardcoded "Z4 tracked map" even under --enable-z5).
    #: [Build Z7b] every title/label derives from this single source
    #: (no hardcoded "Z6"/"Z4" strings in panels).
    return "Z6 tracked map" if _Z5_FLAG else "Z4 tracked map"


def _tracked_short():
    #: [Build Z7b] short form ("Z6"/"Z4") for compact labels.
    return "Z6" if _Z5_FLAG else "Z4"


def legacy_tracked(cap, tag, t):
    from orchestrator.runner import build_tracked_map
    _kw = {}  # [Commit G2/F29] coverage_fill kwarg removed (sole path)
    pm, geoms, _reused = build_tracked_map(
        cap["prev_graph"], cap["image"], cap["positions2d"],
        view_id=f"{tag}:legacy{t}", object_id=tag, **_kw)
    return pm, geoms


# --------------------------------------------------------------- statistics
def map_stats(arr):
    a = np.asarray(arr)
    out = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.dtype == bool:
        out["n_true"] = int(a.sum())
        out["pct_true"] = r6(100.0 * float(a.mean()))
        out["pct_zero"] = r6(100.0 * float((~a).mean()))
        out["min"] = int(a.min()) if a.size else None
        out["max"] = int(a.max()) if a.size else None
        out["mean"] = r6(float(a.mean())) if a.size else None
        out["std"] = r6(float(a.std())) if a.size else None
        out["pct_mode"] = r6(100.0 * max(float(a.mean()),
                                         1.0 - float(a.mean()))) if a.size else None
        return out
    f = a.astype(np.float64)
    out.update({
        "min": r6(float(f.min())), "mean": r6(float(f.mean())),
        "median": r6(float(np.median(f))), "p95": r6(float(np.percentile(f, 95))),
        "std": r6(float(f.std())), "max": r6(float(f.max())),
        "pct_zero": r6(100.0 * float((f == 0).mean())),
        "pct_nan": r6(100.0 * float(np.isnan(f).mean())),
        "pct_at_max": r6(100.0 * float((f == f.max()).mean())),
    })
    if f.size:
        vals, cnts = np.unique(f, return_counts=True)
        out["pct_mode"] = r6(100.0 * float(cnts.max()) / f.size)
        out["mode"] = r6(float(vals[int(np.argmax(cnts))]))
    return out


def slot_stats(mat):
    rows = []
    for j in range(mat.shape[1]):
        c = mat[:, j].astype(np.float64)
        mx = float(c.max()) if c.size else 0.0
        rows.append({
            "slot": j, "min": r6(float(c.min())), "median": r6(float(np.median(c))),
            "p95": r6(float(np.percentile(c, 95))), "std": r6(float(c.std())),
            "pct_zero": r6(100.0 * float((c == 0).mean())),
            "pct_at_max": r6(100.0 * float((c == mx).mean())) if c.size else None,
            "pct_nan": r6(100.0 * float(np.isnan(c).mean())),
        })
    return rows


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= 0 or nb <= 0:
        return None
    return float(np.dot(a, b) / (na * nb))


def match_places(anchors_a, anchors_b, radius):
    """Greedy unique nearest matching within radius. Returns (i, j, d)."""
    if not len(anchors_a) or not len(anchors_b):
        return []
    A = np.asarray(anchors_a, float)
    B = np.asarray(anchors_b, float)
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    cand = [(float(d[i, j]), i, j) for i in range(len(A)) for j in range(len(B))
            if d[i, j] <= radius]
    cand.sort()
    used_a, used_b, out = set(), set(), []
    for dist, i, j in cand:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j, dist))
    return out


def drift_report(mats_full, mats_other, pairs):
    rep = {}
    for ch in CHANNELS:
        A, B = mats_full[ch], mats_other[ch]
        cos, lratio, ldiff, skipped = [], [], [], 0
        for i, j, _d in pairs:
            a, b = A[i], B[j]
            c = cosine(a, b)
            if c is None:
                skipped += 1
                continue
            cos.append(c)
            na = np.linalg.norm(a)
            lratio.append(float(np.linalg.norm(b) / na) if na > 0 else None)
            ldiff.append(float(np.linalg.norm(a - b)))
        lr = [v for v in lratio if v is not None]
        rep[ch] = {
            "n_pairs": len(cos), "n_skipped_zero_norm": skipped,
            "cosine_mean": r6(float(np.mean(cos))) if cos else None,
            "cosine_median": r6(float(np.median(cos))) if cos else None,
            "l2_ratio_median": r6(float(np.median(lr))) if lr else None,
            "l2_diff_mean": r6(float(np.mean(ldiff))) if ldiff else None,
        }
    return rep


def separation_report(mats, inside):
    """Cat-proxy (inside belief bbox) vs background readout separation."""
    inside = np.asarray(inside, bool)
    out = {}
    n_in, n_out = int(inside.sum()), int((~inside).sum())
    for ch in CHANNELS:
        M = mats[ch]
        if n_in < 3 or n_out < 3:
            out[ch] = {"n_in": n_in, "n_out": n_out, "note": "too few places"}
            continue
        mi, mo = M[inside].mean(axis=0), M[~inside].mean(axis=0)
        si, so = M[inside].std(axis=0), M[~inside].std(axis=0)
        pooled = np.sqrt(0.5 * (si ** 2 + so ** 2)) + 1e-12
        d = np.abs(mi - mo) / pooled
        top = np.argsort(-d)[:5]
        denom = max(np.linalg.norm(mi), np.linalg.norm(mo), 1e-12)
        out[ch] = {
            "n_in": n_in, "n_out": n_out,
            "cosine_mean_vectors": r6(cosine(mi, mo)),
            "l2_mean_diff_rel": r6(float(np.linalg.norm(mi - mo) / denom)),
            "mean_norm_in": r6(float(np.linalg.norm(mi))),
            "mean_norm_out": r6(float(np.linalg.norm(mo))),
            "top_slots_by_effect": [
                {"slot": int(k), "cohen_d": r6(float(d[k])),
                 "mean_in": r6(float(mi[k])), "mean_out": r6(float(mo[k]))}
                for k in top],
            "median_slot_effect": r6(float(np.median(d))),
        }
    return out


def stability_report(caps, t):
    """t -> t+1 per-channel descriptor stability, cat-proxy vs background tids."""
    a, b = caps.get(t), caps.get(t + 1)
    if a is None or b is None or "pm" not in a or "pm" not in b:
        return {"note": "missing capture"}
    fg = set(map(str, a["belief"]["fg_tids"])) | set(map(str, b["belief"]["fg_tids"]))
    tid2idx_a = {str(tid): i for i, tid in
                 enumerate([a["place_to_tid"].get(pid) for pid in a["pm"]["place_ids"]])}
    # invert place_to_tid: place_id -> tid
    p2t_a = {str(k): str(v) for k, v in a["place_to_tid"].items()
             if str(v) != "None"}
    p2t_b = {str(k): str(v) for k, v in b["place_to_tid"].items()
             if str(v) != "None"}
    idx_a = {str(pid): i for i, pid in enumerate(a["pm"]["place_ids"])}
    idx_b = {str(pid): i for i, pid in enumerate(b["pm"]["place_ids"])}
    by_tid_b = {}
    for pid, tid in p2t_b.items():
        if pid in idx_b:
            by_tid_b.setdefault(tid, idx_b[pid])
    pairs_cat, pairs_bg = [], []
    for pid, tid in p2t_a.items():
        if pid not in idx_a or tid not in by_tid_b:
            continue
        (pairs_cat if tid in fg else pairs_bg).append((idx_a[pid], by_tid_b[tid]))
    rep = {}
    for ch in CHANNELS:
        A, B = a["pm"]["mats"][ch], b["pm"]["mats"][ch]
        def agg(pairs):
            cs, ld = [], []
            for i, j in pairs:
                c = cosine(A[i], B[j])
                if c is not None:
                    cs.append(c)
                    ld.append(float(np.linalg.norm(A[i] - B[j])))
            return {"n": len(cs),
                    "cosine_median": r6(float(np.median(cs))) if cs else None,
                    "l2_median": r6(float(np.median(ld))) if ld else None}
        rep[ch] = {"cat_proxy": agg(pairs_cat), "background": agg(pairs_bg)}
    rep["_n_pairs"] = {"cat_proxy": len(pairs_cat), "background": len(pairs_bg)}
    return rep


# --------------------------------------------------------------- rendering
def _base(ax, img, title):
    ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    # [Phase D] lock to frame bounds: manual limits disable
    # autoscale, so negative-x / out-of-frame anchors and sticks
    # can no longer inflate the axes into blank white strips.
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)


def _oob_markers(ax, anch, img):
    """[Phase D] out-of-frame anchors as clipped red edge markers
    + count annotation (never silent axis inflation)."""
    anch = np.asarray(anch, float)
    if not len(anch):
        return 0
    h, w = img.shape[:2]
    oob = ((anch[:, 0] < 0) | (anch[:, 0] > w)
           | (anch[:, 1] < 0) | (anch[:, 1] > h))
    n = int(oob.sum())
    if n:
        ex = np.clip(anch[oob, 0], 1.5, w - 1.5)
        ey = np.clip(anch[oob, 1], 1.5, h - 1.5)
        ax.scatter(ex, ey, marker=">", s=55, c="red", lw=0.5, zorder=6)
        ax.text(0.99, 0.03, f"OOB anchors: {n}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="red",
                bbox=dict(facecolor="black", alpha=0.62,
                          edgecolor="none", boxstyle="round,pad=0.3"))
    return n


def _text(ax, txt, x=0.02, y=0.98, size=8.5):
    ax.text(x, y, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=size, family="monospace",
            bbox=dict(facecolor="black", alpha=0.62, edgecolor="none",
                      boxstyle="round,pad=0.3"), color="white")


def _heat(ax, anchors, vals, img, title, cmap="inferno", s=26):
    _base(ax, img, title)
    v = np.asarray(vals, float)
    if len(v) and np.isfinite(v).any():
        lo, hi = np.nanpercentile(v, 2), np.nanpercentile(v, 98)
        if hi <= lo:
            hi = lo + 1e-9
        ax.scatter(anchors[:, 0], anchors[:, 1], c=np.clip(v, lo, hi),
                   cmap=cmap, vmin=lo, vmax=hi, s=s, edgecolors="none")
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)


def _draw_edges(ax, anchors, edges, kinds_colors, default_alpha=0.75, lw=0.8,
                cap=400):
    for kind, (color, alpha) in kinds_colors.items():
        es = [(i, j, w) for (i, j, k, w) in edges if k == kind][:cap]
        for i, j, w in es:
            p, q = anchors[i], anchors[j]
            ax.plot([p[0], q[0]], [p[1], q[1]], color=color,
                    alpha=alpha * default_alpha, lw=lw)


def _support_circles(ax, anchors, r, color="white", alpha=0.25):
    for x, y in anchors[::1]:
        ax.add_patch(Circle((x, y), r, fill=False, edgecolor=color,
                            alpha=alpha, lw=0.5))


def _bbox_rect(ax, bbox):
    if bbox:
        x0, y0, x1, y1 = bbox
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               edgecolor="#ff00ff", lw=2.0))


def _hsv_color(a, b):
    from matplotlib.colors import hsv_to_rgb
    ang = np.arctan2(b, a) / (2 * np.pi) % 1.0
    sat = np.clip(np.hypot(a, b) / 50.0, 0, 1)
    hsv = np.stack([ang, sat, np.full_like(np.asarray(ang, float), 0.92)], axis=-1)
    return hsv_to_rgb(hsv.reshape(-1, 3)).reshape(np.shape(a) + (3,))


# --------------------------------------------------------------- panels
def panel_lenses(view, stats_out, tag, t, outdir):
    maps = view.fields.dense.maps
    keys = (["activity_lum_%d" % s for s in (0, 2, 4)]
            + ["activity_col_%d" % s for s in (0, 2, 4)]
            + ["activity_%d" % s for s in (0, 2, 4)]
            + ["mask_%d" % s for s in (0, 2, 4)])
    keys = [k for k in keys if k in maps]
    extra = sorted(set(maps) - set(keys))
    keys += extra
    fig, axes = plt.subplots(4, 3, figsize=(17, 15), dpi=170)
    fig.suptitle(f"{tag} t={t}: front-end DenseField maps (full Gabor build on this frame)\n"
                 f"nodes by scale: " + ", ".join(
                     f"s{s['scale_index']} n={s['n_nodes']} (sigma {s['sigma_px']}px)"
                     for s in view.fields.dense.stats.get("scales", [])),
                 fontsize=15)
    for ax, key in zip(axes.ravel(), keys):
        arr = maps[key]
        st = map_stats(arr)
        stats_out.setdefault(f"{tag}_t{t:04d}", {})[key] = st
        if arr.dtype == bool:
            ax.imshow(arr.astype(float), cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
            ttl = (f"{key}  {st['shape']} {st['dtype']}\n"
                   f"True={st['n_true']} ({st['pct_true']}%)  zeros={st['pct_zero']}%")
        else:
            f = arr.astype(float)
            lo, hi = np.percentile(f, 1), np.percentile(f, 99)
            ax.imshow(np.clip(f, lo, hi), cmap="viridis", interpolation="nearest")
            ttl = (f"{key}  {st['shape']} {st['dtype']}\n"
                   f"min={st['min']} med={st['median']} p95={st['p95']} max={st['max']}\n"
                   f"mean={st['mean']} std={st['std']} %0={st['pct_zero']} %mode={st['pct_mode']}")
            if hi <= lo:
                ttl += "\nCONSTANT"
        ax.set_title(ttl, fontsize=9, family="monospace")
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = Path(outdir) / f"lenses_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


def panel_nodes(view, pm_full, cap, stats_out, tag, t, outdir):
    from channels_placemap.placemap_v2_precompute import OBJECT_CORE_FRAC
    from channels_placemap.placemap_readouts import _sig_family
    img = cap["image"]
    field = view.fields.dense
    graph = view.graph
    sub = graph.subgraph
    anchors_map = dict(getattr(sub, "anchor_of_node", {}) or {})
    g_nodes = list(getattr(sub, "nodes", ()) or ())
    g_edges = list(getattr(sub, "edges", ()) or ())
    g_anch = np.array([anchors_map.get(u, anchors_map.get(str(u)))
                       for u in g_nodes if (u in anchors_map or str(u) in anchors_map)],
                      dtype=float).reshape(-1, 2) if g_nodes else np.zeros((0, 2))
    fam_counter = Counter()
    for u in g_nodes:
        s = graph.sigs.get(u) if hasattr(graph, "sigs") else None
        try:
            fam_counter[_sig_family(s)] += 1
        except Exception:
            fam_counter["none"] += 1
    dense_by_scale = Counter(int(n.scale_index) for n in field.nodes)
    stats_out["nodes"][f"{tag}_t{t:04d}"] = {
        "dense_nodes_total": len(field.nodes),
        "dense_nodes_by_scale": {str(k): int(v) for k, v in sorted(dense_by_scale.items())},
        "graph_nodes": len(g_nodes), "graph_edges": len(g_edges),
        "graph_anchors": int(len(g_anch)),
        "graph_sig_families": dict(fam_counter),
        "graph_has_sigs": bool(getattr(graph, "sigs", None)),
        "graph_has_node_positions": bool(getattr(graph, "node_positions", None)),
        "graph_has_node_anchor": bool(getattr(graph, "node_anchor", None)),
    }
    # in-core anchors (placemap core: dist <= extent/2 * OBJECT_CORE_FRAC to centroid)
    cx, cy = pm_full.centroid
    core_r = 0.5 * float(pm_full.extent) * float(OBJECT_CORE_FRAC)
    in_core = np.zeros(len(g_anch), bool)
    if len(g_anch):
        in_core = np.hypot(g_anch[:, 0] - cx, g_anch[:, 1] - cy) <= core_r
    # [H4b] use the CARRIED-BACK bbox (bbox_used, computed by main()
    # via bbox_at(t) for every panel incl. figure) -- the raw
    # cap["belief"]["bbox"] is None whenever expected_fg_bbox is None
    # at t (cat3/cat5/white t15), which silently drew no box and
    # reported in-bbox=0 in the funnel stats.
    bbox = cap["belief"].get("bbox_used", cap["belief"].get("bbox"))
    def in_bbox(xy):
        if not bbox or not len(xy):
            return np.zeros(len(xy), bool)
        x0, y0, x1, y1 = bbox
        return ((xy[:, 0] >= x0) & (xy[:, 0] <= x1)
                & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))
    full_anch = np.array([p.anchor for p in pm_full.places], float)
    z4 = cap.get("pm")
    z4_anch = z4["anchors"] if z4 else np.zeros((0, 2))
    stats_out["funnel"][f"{tag}_t{t:04d}"] = {
        "core_r_px": r6(core_r),
        "anchors_total": int(len(g_anch)), "anchors_in_core": int(in_core.sum()),
        "full_places": int(len(full_anch)),
        "full_places_in_bbox": int(in_bbox(full_anch).sum()),
        "z4_places": int(len(z4_anch)),
        "z4_places_in_bbox": int(in_bbox(z4_anch).sum()),
        "belief_bbox": bbox,
        "belief_bbox_raw": cap["belief"].get("bbox"),
        "belief_bbox_from_t": cap["belief"].get("bbox_from_t"),
    }
    dense_xy = np.array([(float(n.x), float(n.y)) for n in field.nodes],
                        float).reshape(-1, 2)
    dense_sc = np.array([int(n.scale_index) for n in field.nodes], int)
    fig, axes = plt.subplots(1, 3, figsize=(18, 9), dpi=170)
    fig.suptitle(f"{tag} t={t}: node funnel — dense field → graph anchors → places",
                 fontsize=15)
    ax = axes[0]
    _base(ax, img, f"all dense nodes (n={len(field.nodes)}) by scale")
    for s, c in ((0, "#1f77b4"), (2, "#ff7f0e"), (4, "#d62728")):
        m = dense_sc == s
        if m.any():
            ax.scatter(dense_xy[m, 0], dense_xy[m, 1], s=3, c=c, alpha=0.8)
    if len(g_anch):
        ax.scatter(g_anch[:, 0], g_anch[:, 1], s=1.5, c="#888888", alpha=0.5)
    _text(ax, "\n".join(
        [f"dense nodes: {len(field.nodes)} " +
         ", ".join(f"s{s}={dense_by_scale.get(s, 0)}" for s in (0, 2, 4)),
         f"graph nodes={len(g_nodes)} edges={len(g_edges)} anchors={len(g_anch)}",
         "families: " + ", ".join(f"{k}={v}" for k, v in fam_counter.most_common())]))
    ax = axes[1]
    _base(ax, img, f"graph anchors: in-core (orange) vs all (grey)\n"
                   f"core r={core_r:.0f}px around full-build centroid")
    if len(g_anch):
        ax.scatter(g_anch[~in_core, 0], g_anch[~in_core, 1], s=2,
                   c="#888888", alpha=0.45)
        ax.scatter(g_anch[in_core, 0], g_anch[in_core, 1], s=3,
                   c="#ff7f0e", alpha=0.85)
    _text(ax, f"anchors total={len(g_anch)} in-core={int(in_core.sum())}\n"
              f"core centre=({cx:.0f},{cy:.0f}) r={core_r:.0f}px")
    ax = axes[2]
    _base(ax, img, f"places: baseline uniform (full) vs {_tracked_short()} gated (tracked)")
    # left half = full places (offset visual only via two scatter sets on same axes
    # is confusing; instead draw full in blue, Z4 in red on the same image)
    ax.scatter(full_anch[:, 0], full_anch[:, 1], s=14, c="#1f77b4", alpha=0.75,
               label="full")
    if len(z4_anch):
        ax.scatter(z4_anch[:, 0], z4_anch[:, 1], s=14, c="#d62728", alpha=0.75,
                   label=_tracked_short().lower())
    _bbox_rect(ax, bbox)
    _oob_markers(ax, full_anch, img)
    _text(ax, f"full places={len(full_anch)} in-bbox={int(in_bbox(full_anch).sum())}\n"
              f"{_tracked_short()} places={len(z4_anch)} in-bbox={int(in_bbox(z4_anch).sum())}\n"
              f"magenta = {_tracked_short()} belief bbox (proxy)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = Path(outdir) / f"nodes_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


def _kind_counts_text(counts, ch):
    lines = [f"{ch} edges total={sum(counts.get(ch, {}).values())}"]
    for k in CHANNEL_KINDS[ch]:
        lines.append(f"  {k}: {counts.get(ch, {}).get(k, 0)}")
    return "\n".join(lines)


def panel_boundary(pm_z4, edges, counts, bbox, tag, t, outdir):
    img = pm_z4["image"]
    anch, B = pm_z4["anchors"], pm_z4["mats"]["BOUNDARY"]
    r = pm_z4["support"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=170)
    fig.suptitle(f"{tag} t={t}: BOUNDARY (58 = v1: [0:24] 3 rings x 8 sector grad densities\n"
                 f"+ [24:31] corner/junction/border_own/curvature/t_junc/vertex/termination + [31:39] axial hist8\n"
                 f"+ [39:58] extended chroma/curvature-moments/entropy — READOUT_DIMS_V1) — {_tracked_mode()}",
                 fontsize=12)
    ax = axes[0, 0]
    _base(ax, img, "oriented sticks (3 rings x 8 sectors at production "
                   "sector centers (k+0.5)*45deg) + edge flags")
    fa = pm_z4["frame_angle"]
    # [truth fix] production geometry (placemap_v2_precompute):
    # ring i at RING_RADII[i]*R, sector j at frame_angle + SECTOR_CENTERS[j],
    # slot i*8+j.  (Was: 2 rings at 0.35/0.62 r, angles k*pi/8.)
    _ring_colors = ("#ff7f0e", "#17becf", "#bcbd22")
    for ring in range(len(RING_RADII)):
        rad0 = RING_RADII[ring] * r
        sub = B[:, ring * 8:(ring + 1) * 8]
        scale = np.percentile(sub, 95) if sub.size else 1.0
        scale = scale if scale > 0 else 1.0
        for i in range(len(anch)):
            for k in range(8):
                v = sub[i, k] / scale
                if v <= 0.02:
                    continue
                ang = fa[i] + SECTOR_CENTERS[k]
                dx, dy = math.cos(ang), math.sin(ang)
                L = v * 0.3 * r
                x0 = anch[i, 0] + dx * rad0
                y0 = anch[i, 1] + dy * rad0
                ax.plot([x0, x0 + dx * L], [y0, y0 + dy * L],
                        color=_ring_colors[ring], lw=1.0,
                        alpha=0.85)
    flags = pm_z4["flags"]
    def mark(name, marker, color, s=40):
        if name in flags:
            m = flags[name] > 0.2
            if m.any():
                ax.scatter(anch[m, 0], anch[m, 1], marker=marker, c=color, s=s,
                           label=name)
    mark("t_junction", "^", "orange", 60)
    mark("vertex_junction", "x", "red", 60)
    mark("termination", ".", "cyan", 90)
    mark("corner", "s", "white", 22)
    mark("junction", "P", "yellow", 26)
    if "border_own" in flags:
        bo = flags["border_own"]
        ax.scatter(anch[bo > 0.2, 0], anch[bo > 0.2, 1], s=110, facecolors="none",
                   edgecolors="#00ff88", lw=1.4)
        ax.scatter(anch[bo < -0.2, 0], anch[bo < -0.2, 1], s=110, facecolors="none",
                   edgecolors="#ff4466", lw=1.4)
    _bbox_rect(ax, bbox)
    _oob_markers(ax, anch, img)
    leg = [f"{k}={int((flags[k] > 0.2).sum())}" for k in
           ("t_junction", "vertex_junction", "termination",
            "corner", "junction") if k in flags]
    # [H4b] border_own is SIGNED in [-1,+1] (green ring >0.2, red ring
    # <-0.2 above): the uniform >0.2 count hid every negative site
    # (white reported border_own=4 vs 92 border_ownership edges).
    # Report the sign split explicitly.
    if "border_own" in flags:
        _bo = flags["border_own"]
        leg.append(f"bo+={int((_bo > 0.2).sum())}")
        leg.append(f"bo-={int((_bo < -0.2).sum())}")
    fig_txt = "flags: " + (", ".join(leg) if leg else "none")
    # [Z5-fix] the banner is Figure-positioned (below the suptitle) so
    # a long flag list can never overflow the left subplot again.
    # [Build Z6] wrapped to two lines max: the single-line banner
    # still overflowed figure width on long flag lists.
    fig = ax.figure
    _banner = "\n".join(textwrap.wrap("BOUNDARY flags: " + fig_txt,
                                      width=118))
    fig.text(0.015, 0.948, _banner, fontsize=6.5,
             ha="left", va="top", color="#d6e2f0",
             bbox=dict(facecolor="#10233b", alpha=0.85, edgecolor="none",
                       pad=2.0))  # BOUNDARY panel
    _text(ax, "")
    ax = axes[0, 1]
    _base(ax, img, "BOUNDARY typed edges")
    _draw_edges(ax, anch, edges.get("BOUNDARY", []),
                {k: (EDGE_COLORS[k], 0.8) for k in CHANNEL_KINDS["BOUNDARY"]})
    _text(ax, _kind_counts_text(counts, "BOUNDARY"))
    ax = axes[1, 0]
    _heat(ax, anch, np.linalg.norm(B[:, :24], axis=1), img, "boundary sector-norm strength heat")  # [Part 3] v1 (was slot16)
    ax = axes[1, 1]
    ax.axis("off")
    st = slot_stats(B)
    dead = [s["slot"] for s in st if (s["std"] or 0) < 1e-9 or (s["pct_zero"] or 0) >= 99]
    ax.text(0.02, 0.98,
            "slot dead/near-const: " + (", ".join(map(str, dead)) if dead else "none")
            + "\n\n" + _kind_counts_text(counts, "BOUNDARY")
            + "\n\ncorner[24]: med="
            + str(st[24]["median"]) + " p95=" + str(st[24]["p95"])
            + " %0=" + str(st[24]["pct_zero"]),
            transform=ax.transAxes, va="top", fontsize=10, family="monospace")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = Path(outdir) / f"channel_boundary_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


def panel_colour(pm_z4, edges, counts, bbox, tag, t, outdir):
    """COLOUR panel (v1 layout).

    [Part 3] was the v2 layout (inner/outer a*,b* slots 0:4, spread
    4:6, SNR conf [6], abstain [7]); v1 COLOUR is 48 interleaved
    sector a/b slots + axial orientation [48:51] + anchor Lab
    [51:54] (a*=[52], b*=[53]) + coarse chroma [54:57].  No
    abstention exists in v1 -- every Place carries colour.
    """
    img = pm_z4["image"]
    anch, C = pm_z4["anchors"], pm_z4["mats"]["COLOUR"]
    r = pm_z4["support"]
    a_star, b_star = C[:, 52], C[:, 53]
    chroma_anchor = np.hypot(a_star, b_star)
    sector_chroma = np.hypot(C[:, 0:48:2].mean(axis=1),
                             C[:, 1:48:2].mean(axis=1))
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=170)
    fig.suptitle(f"{tag} t={t}: COLOUR v1 (48 sector a/b + orientation [48:51] + anchor Lab[51:54] + coarse [54:57] + centre-surround/edge-sided [57:61]) \u2014 {_tracked_mode()}\n"
                 f"dot hue = anchor chroma angle atan2(b*,a*), saturation = |chroma|/50 (encoding disclosed, not true Lab)",
                 fontsize=13)
    ax = axes[0, 0]
    _base(ax, img, "anchor chroma (dot); ring = sector-mean chroma")
    anchor_rgb = _hsv_color(a_star, b_star)
    sector_rgb = _hsv_color(C[:, 0:48:2].mean(axis=1), C[:, 1:48:2].mean(axis=1))
    for i in range(len(anch)):
        ax.add_patch(Circle(anch[i], 0.55 * r, fill=False,
                            edgecolor=tuple(sector_rgb[i]), lw=1.6))
        ax.scatter([anch[i, 0]], [anch[i, 1]], s=26,
                   c=[tuple(anchor_rgb[i])], edgecolors="black", lw=0.4)
    _bbox_rect(ax, bbox)
    _oob_markers(ax, anch, img)
    _text(ax, f"places: {len(anch)} (v1 61 slots: every Place carries colour)")
    ax = axes[0, 1]
    _base(ax, img, "COLOUR typed edges")
    _draw_edges(ax, anch, edges.get("COLOUR", []),
                {k: (EDGE_COLORS[k], 0.85) for k in CHANNEL_KINDS["COLOUR"]})
    _text(ax, _kind_counts_text(counts, "COLOUR"))
    ax = axes[1, 0]
    _heat(ax, anch, chroma_anchor, img, "anchor |chroma| heat")
    ax = axes[1, 1]
    ax.axis("off")
    txt = (f"places: {len(anch)}\n"
           f"anchor chroma |(a*,b*)|: med={np.median(chroma_anchor):.2f} "
           f"p95={np.percentile(chroma_anchor, 95):.2f} "
           f"max={chroma_anchor.max():.2f}\n"
           f"sector-mean chroma: med={np.median(sector_chroma):.2f} "
           f"p95={np.percentile(sector_chroma, 95):.2f}\n\n"
           + _kind_counts_text(counts, "COLOUR"))
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", fontsize=10.5,
            family="monospace")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p = Path(outdir) / f"channel_colour_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p, {"sep_median": r6(float(np.median(sector_chroma))) if len(anch) else None,
               "pct_abstained": 0.0}

def panel_surface(pm_z4, edges, counts, bbox, tag, t, outdir):
    img = pm_z4["image"]
    anch, S = pm_z4["anchors"], pm_z4["mats"]["SURFACE"]
    r = pm_z4["support"]
    fa = pm_z4["frame_angle"]
    fig, axes = plt.subplots(2, 4, figsize=(19, 10), dpi=170)
    # [truth fix] actual v1 SURFACE layout (placemap_readouts):
    # [0:24] sector dense activity, [24] roughness, [25] isotropy,
    # [26]/[27] MODE-DEPENDENT, [28,29] canonical fold (cos2th,
    # sin2th), [30:33] shading gradient (mag * extent, lx/q, ly/q).
    # (Was: mislabeled DoG bands [0..2] / contrast [3] / sticks [4..6].)
    # [Commit A] on the default surface_lum_only=True path the
    # lum-only branch writes [26]=structure-tensor TRACE (jxx+jyy)
    # and [27]=tensor STRENGTH (hypot(c2,s2)); only the
    # surface_lum_only=False path writes mean activity / mean
    # coherence there.  Labels follow the recorded build mode.
    _lum = bool(pm_z4.get("surface_lum_only", True))
    #: [Commit C/F11] [26] is mean activity on BOTH paths now; only
    #: [27] remains mode-conditional (strength vs mean coherence).
    _s2627 = ("[26] mean activity + [27] tensor strength "
              "(surface_lum_only=True)") if _lum else (
              "[26] mean activity + [27] mean coherence "
              "(surface_lum_only=False)")
    fig.suptitle(f"{tag} t={t}: SURFACE (33 = v1: [0:24] sector dense activity + [24] roughness + [25] isotropy\n"
                 f"+ {_s2627} + [28,29] canonical fold + [30:33] shading gradient — READOUT_DIMS_V1) — {_tracked_mode()}",
                 fontsize=12)
    _heat(axes[0, 0], anch, S[:, 26], img,
          "mean activity [26]")
    _heat(axes[0, 1], anch, S[:, 24], img, "roughness [24]")
    _heat(axes[0, 2], anch, S[:, 25], img, "isotropy [25] (1=isotropic)")
    _heat(axes[0, 3], anch, S[:, 27], img,
          "tensor strength [27] (lum-only)" if _lum else "mean coherence [27]")
    ax = axes[1, 0]
    _base(ax, img, "canonical fold sticks\nframe_angle + 0.5*atan2([29],[28]), len \u221d strength")
    fold = np.hypot(S[:, 28], S[:, 29])
    for i in range(len(anch)):
        if fold[i] <= 0.02:
            continue
        ang = fa[i] + 0.5 * math.atan2(S[i, 29], S[i, 28])
        dx, dy = math.cos(ang), math.sin(ang)
        L = fold[i] * 0.55 * r
        ax.plot([anch[i, 0] - dx * L, anch[i, 0] + dx * L],
                [anch[i, 1] - dy * L, anch[i, 1] + dy * L],
                color="#ffcc00", lw=1.1, alpha=0.9)
    _bbox_rect(ax, bbox)
    ax = axes[1, 1]
    _base(ax, img, "shading gradient arrows\nframe_angle + atan2([32],[31]), len \u221d mag [30]")
    for i in range(len(anch)):
        if S[i, 30] <= 0.02:
            continue
        ang = fa[i] + math.atan2(S[i, 32], S[i, 31])
        dx, dy = math.cos(ang), math.sin(ang)
        L = min(1.0, S[i, 30]) * 0.55 * r
        ax.plot([anch[i, 0], anch[i, 0] + dx * L],
                [anch[i, 1], anch[i, 1] + dy * L],
                color="#1f77b4", lw=1.1, alpha=0.9)
    _bbox_rect(ax, bbox)
    ax = axes[1, 2]
    _base(ax, img, "SURFACE typed edges")
    _draw_edges(ax, anch, edges.get("SURFACE", []),
                {k: (EDGE_COLORS[k], 0.85) for k in CHANNEL_KINDS["SURFACE"]},
                cap=250)
    ax = axes[1, 3]
    ax.axis("off")
    st = slot_stats(S)
    dead = [s["slot"] for s in st if (s["std"] or 0) < 1e-9 or (s["pct_zero"] or 0) >= 99]
    ax.text(0.02, 0.98,
            "slot dead/near-const: " + (", ".join(map(str, dead)) if dead else "none")
            + "\n\n" + _kind_counts_text(counts, "SURFACE")
            + f"\n\nfold strength: med={float(np.median(fold)):.3f} p95={float(np.percentile(fold, 95)):.3f}"
            + f"\nroughness[24]: med={st[24]['median']} p95={st[24]['p95']}"
            + f"\nshading mag[30]: med={st[30]['median']} p95={st[30]['p95']}",
            transform=ax.transAxes, va="top", fontsize=10, family="monospace")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = Path(outdir) / f"channel_surface_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


def panel_structure(pm_z4, edges, counts, bbox, tag, t, outdir):
    img = pm_z4["image"]
    anch, ST = pm_z4["anchors"], pm_z4["mats"]["STRUCTURE"]
    norms = np.linalg.norm(ST, axis=1)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=170)
    fig.suptitle(f"{tag} t={t}: STRUCTURE (29 = v1: 3 rings x 4 axial contour hist + chroma contour hists + annulus valid-frac/energy) — {_tracked_mode()}",
                 fontsize=13)
    ax = axes[0, 0]
    _heat(ax, anch, norms, img, "STRUCTURE readout norm heat")
    ax = axes[0, 1]
    _base(ax, img, "STRUCTURE typed edges (all kinds)")
    _draw_edges(ax, anch, edges.get("STRUCTURE", []),
                {k: (EDGE_COLORS[k], 0.9) for k in CHANNEL_KINDS["STRUCTURE"]},
                cap=350)
    # [Build Z7a] shortened + smaller: the long parenthetical
    # overflowed past the figure edge (channel_structure_cat5_t0239).
    _text(ax, _kind_counts_text(counts, "STRUCTURE")
          + "\n(zero-count kinds drawn nowhere)", size=7.5)
    ax = axes[1, 0]
    _base(ax, img, "places + belief bbox proxy")
    ax.scatter(anch[:, 0], anch[:, 1], s=22, c="#ffcc00", alpha=0.85,
               edgecolors="black", lw=0.3)
    _bbox_rect(ax, bbox)
    _oob_markers(ax, anch, img)
    ax = axes[1, 1]
    ax.axis("off")
    st = slot_stats(ST)
    dead = [s["slot"] for s in st if (s["std"] or 0) < 1e-9 or (s["pct_zero"] or 0) >= 99]
    ax.text(0.02, 0.98,
            "slot dead/near-const: " + (", ".join(map(str, dead)) if dead else "none")
            + "\n\n" + _kind_counts_text(counts, "STRUCTURE")
            + f"\n\nnorm: med={r6(float(np.median(norms)))} "
              f"p95={r6(float(np.percentile(norms, 95)))} "
              f"max={r6(float(norms.max())) if len(norms) else None}"
            + "\nSTRUCTURE is annulus-beyond-support: with a gated small\n"
              "support it reads the object-scale layout around the place.",
            transform=ax.transAxes, va="top", fontsize=10, family="monospace")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = Path(outdir) / f"channel_structure_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


def panel_t0_vs_tracked(img, pm_full_m, pm_z4, edges_z4, counts_z4,
                        drift_z4, leg_note, tag, t, outdir):
    fig, axes = plt.subplots(2, 4, figsize=(19, 10), dpi=170)
    fig.suptitle(f"{tag} t={t}: SAME FRAME — full front-end (t=0 style, top) vs {_tracked_mode()} (bottom)\n"
                 f"cell = per-channel readout norm at places; titles give drift vs full "
                 f"(legacy ungated tracked: {leg_note})", fontsize=13)
    mats_full = pm_full_m["mats"]
    rows = [(mats_full, pm_full_m["anchors"], "FULL"),
            (pm_z4["mats"], pm_z4["anchors"],
             "Z6 tracked" if _Z5_FLAG else "Z4 tracked")]
    for row, (mats, anch, label) in enumerate(rows):
        for ci, ch in enumerate(CHANNELS):
            ax = axes[row, ci]
            norms = np.linalg.norm(mats[ch], axis=1)
            d = drift_z4.get(ch, {})
            ttl = (f"{label} · {ch} norm" +
                   (f"\ncos={d.get('cosine_median')} L2ratio={d.get('l2_ratio_median')}"
                    f" n={d.get('n_pairs')}" if row == 1 and d else ""))
            _heat(ax, anch, norms, img, ttl, s=20)
            if row == 1:
                _draw_edges(ax, anch, edges_z4.get(ch, []),
                            {k: (EDGE_COLORS[k], 0.5)
                             for k in CHANNEL_KINDS[ch]}, cap=120)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p = Path(outdir) / f"t0_vs_tracked_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


# --------------------------------------------------------------- main
def panel_consensus(pm_z4, img, prev_img, verdict, bbox, stats_out,
                    tag, t, outdir):
    """[Build Z7a] dense typed B(x,y) next to the 150-place coverage
    web.  The two objects are DIFFERENT: B is a per-pixel typed
    boundary layer (p6ext.consensus); the web is the sparse PlaceMap
    sampling.  Side-by-side rendering never implies the web IS B."""
    from consensus.consensus import CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY, CAUSE_MOTION_ONLY, CAUSE_MULTI, CAUSE_TEXTURE_ONLY, compute_boundary_layers, cause_summary
    flow = None
    flow_bwd = None
    if prev_img is not None:
        import cv2
        cv2.setNumThreads(1)

        def _gray(im):
            a = np.asarray(im)
            if a.dtype != np.uint8:
                a = np.clip(a, 0, 255).astype(np.uint8)
            return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) \
                if a.ndim == 3 else a

        flow = cv2.calcOpticalFlowFarneback(
            _gray(prev_img), _gray(img), None, 0.5, 3, 15, 3, 5, 1.2, 0)
        # [Cleanup-2] backward flow so the panel reflects the REAL
        # FB consistency check (was silently skipped: 0 flow_bwd
        # occurrences in this script).
        flow_bwd = cv2.calcOpticalFlowFarneback(
            _gray(img), _gray(prev_img), None, 0.5, 3, 15, 3, 5, 1.2, 0)
    layers = compute_boundary_layers(img, flow=flow, flow_bwd=flow_bwd)
    cause, strength = layers.cause, layers.strength
    colours = {CAUSE_LUMINANCE_ONLY: (1.0, 0.65, 0.17),
               CAUSE_COLOUR_ONLY: (0.0, 0.78, 1.0),
               CAUSE_TEXTURE_ONLY: (0.49, 1.0, 0.30),
               CAUSE_MOTION_ONLY: (1.0, 0.30, 1.0),
               CAUSE_MULTI: (1.0, 1.0, 1.0)}
    base = np.asarray(img, float)
    if base.max() > 1.5:
        base = base / 255.0
    bimg = base * 0.35
    alpha = np.clip(strength / 3.0, 0.35, 1.0)
    for code, col in colours.items():
        m = cause == code
        if m.any():
            bimg[m] = ((1 - alpha[m])[:, None] * bimg[m]
                       + alpha[m][:, None] * np.array(col))
    anch, r = pm_z4["anchors"], pm_z4["support"]
    fig, axes = plt.subplots(2, 4, figsize=(19, 10), dpi=170)
    fig.suptitle(
        f"{tag} t={t}: dense typed B(x,y) vs 150-place coverage web — "
        f"two different objects\n"
        f"B = per-pixel typed causes (p6ext.consensus) · web = sparse "
        f"PlaceMap anchors (NOT B) · {_tracked_mode()}", fontsize=13)
    ax = axes[0, 0]
    _base(ax, img, "150-place coverage web (PlaceMap + support)")
    _support_circles(ax, anch, r, alpha=0.16)
    ax.scatter(anch[:, 0], anch[:, 1], s=10, c="white", edgecolors="none")
    _bbox_rect(ax, bbox)
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax = axes[0, 1]
    _base(ax, np.clip(bimg, 0, 1), "dense typed B(x,y)")
    summ = cause_summary(layers)
    _text(ax, "\n".join(f"{k}={v}" for k, v in summ.items() if v))
    ax = axes[0, 2]
    ax.imshow((cause == CAUSE_MULTI).astype(float), cmap="gray",
              vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("multi_cue only (≥2 cues agree)", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[0, 3]
    ax.imshow(np.clip(strength / 3.0, 0, 1), cmap="inferno",
              interpolation="nearest")
    ax.set_title("B strength (summed capped cue ratios)", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    for ax, code, name in (
            (axes[1, 0], CAUSE_LUMINANCE_ONLY, "luminance_only (shadow cand.)"),
            (axes[1, 1], CAUSE_COLOUR_ONLY, "colour_only (reflectance)"),
            (axes[1, 2], CAUSE_TEXTURE_ONLY, "texture_only (material)")):
        ax.imshow((cause == code).astype(float), cmap="gray",
                  vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    ax = axes[1, 3]
    if flow is not None:
        ax.imshow((cause == CAUSE_MOTION_ONLY).astype(float), cmap="gray",
                  vmin=0, vmax=1, interpolation="nearest")
        ax.set_title("motion_only (depth/occlusion)", fontsize=11)
    else:
        ax.imshow(base * 0.35, interpolation="nearest")
        ax.set_title("motion_only — flow absent", fontsize=11)
        _text(ax, "motion cue ABSTAINED\n(flow not supplied -> None)")
    ax.set_xticks([]); ax.set_yticks([])
    if verdict:
        vs = (f"AttentionVerdict: {verdict['action']}/{verdict['reason']} "
              f"median={verdict['median']}  "
              + "  ".join(f"{k}={v}" for k, v in verdict["cues"].items()))
    else:
        vs = "AttentionVerdict: none recorded"
    fig.text(0.01, 0.005, vs, fontsize=9, family="monospace")
    fig.text(0.55, 0.005,
             "legend: amber=luminance_only  cyan=colour_only  "
             "lime=texture_only  magenta=motion_only  white=multi_cue",
             fontsize=9, family="monospace")
    stats_out[f"{tag}_t{t:04d}"] = {
        "summary": summ,
        "motion_available": bool(layers.available["motion"]),
        "verdict": verdict}
    out = Path(outdir) / f"consensus_{tag}_t{t:04d}.png"
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out)
    plt.close(fig)
    return out


def panel_figure(pm_z4, img, prev_img, bbox, stats_out, tag, t, outdir,
                 fig_region=None):
    """[Build Z7b; Phase B/Addendum-7] object-level figure F(x,y)
    rendered from the REAL runner (Stage1Runner.last_figure_region
    captured in run_capture at this frame -- bank/temporal/
    provisional seeds through the production seed filter and
    growth).  The previous toy harness (farthest-point motion
    seeds + offline build_figure) is DELETED: it never matched
    the runner's figure and must never be judged as it.  When the
    runner abstained (or produced no region) the panel shows the
    honest abstention.  The 150-place web is read-only (capture
    rate reported)."""
    from figure.figure import mask_bbox, place_capture_rate
    anch = pm_z4["anchors"]
    if fig_region is None:
        class _FR:  # minimal abstention record (runner had no region)
            mask = np.zeros(img.shape[:2], bool)
            prob = np.zeros(img.shape[:2], np.float32)
            contour = np.zeros(img.shape[:2], bool)
            enclosure = None
            abstain_reason = "no_runner_region"
            seed_source = "none"
            seed_info = {}
            available = {}
            contributions = {}
            seed_pixels = 0
            mask_pixels = 0
        F = _FR()
        seed_pts = []
    else:
        class _FR2:
            pass
        F = _FR2()
        F.mask = fig_region["mask"]
        F.prob = fig_region["prob"]
        F.contour = fig_region["contour"]
        F.enclosure = fig_region["enclosure"]
        F.abstain_reason = fig_region["abstain_reason"]
        F.seed_source = fig_region["seed_source"]
        F.seed_info = fig_region["seed_info"]
        F.available = fig_region["available"]
        F.contributions = fig_region["contributions"]
        F.seed_pixels = fig_region["seed_pixels"]
        F.mask_pixels = fig_region["mask_pixels"]
        seed_pts = [(float(x), float(y)) for x, y in
                    (F.seed_info.get("seed_points") or [])]
    capture = place_capture_rate(anch, F.mask)
    fig, axes = plt.subplots(1, 5, figsize=(19, 5.2), dpi=150)
    fig.suptitle(
        f"{tag} t={t}: REAL runner figure F(x,y) — "
        f"seed_source={F.seed_source} ({len(seed_pts)} kept seed pts) "
        f"· {_tracked_mode()}", fontsize=13)
    ax = axes[0]
    _base(ax, img, "RGB + F silhouette contour (red)")
    if F.contour.any():
        ys, xs = np.nonzero(F.contour)
        ax.scatter(xs, ys, s=2, c="red", alpha=0.8)
    for (px, py) in seed_pts:
        ax.scatter([px], [py], s=60, marker="x", c="cyan")
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax = axes[1]
    ax.imshow(F.mask.astype(float), cmap="gray", vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_title("F mask (binary region)", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax = axes[2]
    ax.imshow(F.prob, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("F soft prob in [0,1]", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax = axes[3]
    if F.enclosure is not None:
        ax.imshow(F.enclosure, cmap="magma", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_title("runner enclosure interior field", fontsize=11)
    else:
        ax.imshow(np.asarray(img, float) / 255.0, interpolation="nearest")
        ax.set_title("enclosure unavailable", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax = axes[4]
    _base(ax, img, "F mask + 150-place web (capture audit)")
    if F.mask.any():
        ys, xs = np.nonzero(F.contour)
        ax.scatter(xs, ys, s=2, c="red", alpha=0.8)
    ax.scatter(anch[:, 0], anch[:, 1], s=14, c="white", alpha=0.85)
    _bbox_rect(ax, bbox)
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    if F.abstain_reason:
        _text(ax, f"F ABSTAINED: {F.abstain_reason}\n"
                  f"seed_source: {F.seed_source}")
    else:
        _text(ax, f"mask frac={float(F.mask.mean()):.3f} "
                  f"bbox={mask_bbox(F.mask)}\n"
                  f"place capture={capture:.3f} ({len(anch)} places)")
    contrib = "; ".join(f"{k}={v:.3f}" for k, v in
                        F.contributions.items())
    fig.text(0.01, 0.005,
             f"contributions: {contrib}",
             fontsize=8, family="monospace")
    key = f"{tag}_t{t:04d}"
    #: [H2] figure growth diagnostics from build_figure's seed_info
    #: (G1 per-gate counters + G5/CF-14 fill cap), wired for ALL tags
    #: incl. white.  On coldstart-flooded frames the runner empties
    #: the mask but seed_info (incl. coldstart_gate) survives, and
    #: contributions carry the pre_cap_* relabels -- both recorded
    #: here so flooded frames stay fully auditable in stats.
    #: NB: contributions['filled_hole_pixels'] (= n_filled =
    #: |mask & ~region|: closing rind + hole-fill additions that
    #: survived) is NOT fill_additions_px (= |filled & ~closed|,
    #: the pure hole-fill additions the CF-14 cap checks, before
    #: closing-rind and par-strip effects).  Both are reported.
    _si = F.seed_info or {}
    _DIAG_KEYS = ("dispute_admitted_px", "dispute_colour_only_px",
                  "dispute_texture_only_px", "frontier_evals",
                  "rej_colour_px", "rej_texture_px", "rej_both_px",
                  "rej_witness_px", "rej_ridge_px", "fill_additions_px",
                  "fill_rejected", "par_hard_px", "par_frontier_vetoes",
                  "par_stripped_px", "coldstart_gate")
    stats_out[key] = {
        "abstain_reason": F.abstain_reason,
        "seed_source": F.seed_source,
        "mask_frac": float(F.mask.mean()),
        "bbox": mask_bbox(F.mask),
        "place_capture_rate": capture,
        "n_places": int(len(anch)),
        "n_seed_points": len(seed_pts),
        "seed_pixels": int(F.seed_pixels),
        "available": F.available,
        "contributions": {k: float(v) for k, v in F.contributions.items()},
        "figure_diag": {k: _si.get(k) for k in _DIAG_KEYS},
    }
    out = Path(outdir) / f"figure_{tag}_t{t:04d}.png"
    fig.tight_layout(rect=[0, 0.06, 1, 0.92])
    fig.savefig(out)
    plt.close(fig)
    return out


def _git_sha() -> str:
    """Short HEAD SHA for stats provenance ('unknown' off-repo)."""
    import subprocess
    try:
        _r = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True, timeout=10)
        _sha = (_r.stdout or "").strip()
        return _sha or "unknown"
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="docs/verification/xray_channels")
    ap.add_argument("--tags", default="cat1,cat5")
    ap.add_argument("--enable-z5", action="store_true",
                    help="Build-Z5: z5 fixes on enroll + captures + full builds")
    args = ap.parse_args()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    from contracts.contracts import READOUT_DIMS_V1
    global _Z5_FLAG
    _Z5_FLAG = bool(args.enable_z5)
    stats = {"meta": {
        #: [S2.2-11] dynamic provenance (was a hardcoded stale date)
        "date": datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%d"),
        "git_sha": _git_sha(),
        "head": (f"{_tracked_mode()} "
                                      f"(z5_fixes={'on' if args.enable_z5 else 'off'}; "
                                      f"consensus=activity-cue B, figure=F)"),
        "z5_enabled": bool(args.enable_z5),
        "proxy_disclosure": "active-cat region = " + _tracked_short() + " end-of-frame belief bbox "
                            "(perceptual proxy, NOT ground truth); "
                            "separation computed on the FULL uniform place map",
        "targets": TARGETS,
        "drift_match": "greedy unique nearest-anchor within full-build support_radius",
    },
        "lenses": {}, "slots_full": {}, "slots_z4": {}, "dead_slots": [],
        "cat_vs_bg": {}, "t0_vs_tracked": {}, "stability": {},
        "nodes": {}, "funnel": {}, "colour_separation": {},
        "consensus": {}}
    files = []
    tmp_root = tempfile.mkdtemp(prefix="z5chan_")
    for tag in [s.strip() for s in args.tags.split(",") if s.strip()]:
        targets = TARGETS.get(tag, [])
        frames = load_frames(CLIP_FILES.get(tag, f"{tag}.mov"))
        caps, view0, _runner = run_capture(tag, frames, targets, tmp_root,
                                           z5=bool(args.enable_z5))
        # belief bbox proxy with carryback if None at t
        def bbox_at(t):
            for tt in range(t, -1, -1):
                b = caps.get(tt, {}).get("belief", {}).get("bbox")
                if b:
                    return b, tt
            return None, None
        for t in targets:
            cap = caps[t]
            img = cap["image"]
            view, pm_full, geoms_full = full_build(img, tag, t, tmp_root,
                                                   z5=bool(args.enable_z5))
            full_m = readout_matrices(pm_full)
            idx_full = {p.place_id: i for i, p in enumerate(pm_full.places)}
            edges_full, counts_full = geom_edges(geoms_full, idx_full)
            pm_leg, geoms_leg = legacy_tracked(cap, tag, t)
            leg_m = readout_matrices(pm_leg) if pm_leg is not None else None
            if cap.get("pm") is None:
                # [Phase D] honest skip: runner produced no place
                # map at this frame (e.g. blank white frames) --
                # record and continue, never crash the regen.
                stats.setdefault("skipped", {})[f"{tag}_t{t:04d}"] = \
                    "no_place_map"
                continue
            z4 = cap["pm"]
            z4_full = dict(z4)
            z4_full["image"] = img
            bbox, bbox_t = bbox_at(t)
            cap["belief"]["bbox_used"] = bbox
            cap["belief"]["bbox_from_t"] = bbox_t
            # --- lens stats + panel
            p = panel_lenses(view, stats["lenses"], tag, t, outdir)
            files.append(p.name)
            # --- nodes panel
            p = panel_nodes(view, pm_full, cap, stats, tag, t, outdir)
            files.append(p.name)
            # --- slot diagnostics (full + z4)
            for ch in CHANNELS:
                stats["slots_full"].setdefault(f"{tag}_t{t:04d}", {})[ch] = \
                    slot_stats(full_m["mats"][ch])
                stats["slots_z4"].setdefault(f"{tag}_t{t:04d}", {})[ch] = \
                    slot_stats(z4["mats"][ch])
                for src, mat in (("full", full_m["mats"][ch]),
                                 ("z4", z4["mats"][ch])):
                    for srow in stats[f"slots_{src}"][f"{tag}_t{t:04d}"][ch]:
                        if (srow["std"] or 0) < 1e-9 or (srow["pct_zero"] or 0) >= 99.0:
                            stats["dead_slots"].append({
                                "tag_t": f"{tag}_t{t:04d}", "build": src,
                                "channel": ch, "slot": srow["slot"],
                                "std": srow["std"], "pct_zero": srow["pct_zero"]})
            # --- cat-vs-bg separation on FULL map
            if bbox:
                x0, y0, x1, y1 = bbox
                inside = ((full_m["anchors"][:, 0] >= x0)
                          & (full_m["anchors"][:, 0] <= x1)
                          & (full_m["anchors"][:, 1] >= y0)
                          & (full_m["anchors"][:, 1] <= y1))
            else:
                inside = np.zeros(len(full_m["anchors"]), bool)
            stats["cat_vs_bg"][f"{tag}_t{t:04d}"] = {
                "bbox": bbox, "bbox_from_t": bbox_t,
                **separation_report(full_m["mats"], inside)}
            # [H4b] signed boundary-flag counts (bo+/bo- split for
            # border_own; pos/neg for every flag, full + z4 builds).
            stats.setdefault("boundary_flags", {})[f"{tag}_t{t:04d}"] = {
                _src: {k: {"pos": int((np.asarray(v, float) > 0.2).sum()),
                           "neg": int((np.asarray(v, float) < -0.2).sum())}
                       for k, v in _fm["flags"].items()}
                for _src, _fm in (("full", full_m), ("z4", z4))}
            # --- drift full vs tracked (Z4 + legacy)
            rad = float(pm_full.support_radius)
            pairs_z4 = match_places(full_m["anchors"], z4["anchors"], rad)
            drift_z4 = drift_report(full_m["mats"], z4["mats"], pairs_z4)
            drift_leg = None
            if leg_m is not None:
                pairs_leg = match_places(full_m["anchors"], leg_m["anchors"], rad)
                drift_leg = drift_report(full_m["mats"], leg_m["mats"], pairs_leg)
            stats["t0_vs_tracked"][f"{tag}_t{t:04d}"] = {
                "match_radius_px": r6(rad),
                "full_vs_z4tracked": drift_z4,
                "full_vs_legacytracked": drift_leg,
                "full_places": len(full_m["anchors"]),
                "z4_places": len(z4["anchors"]),
                "legacy_places": len(leg_m["anchors"]) if leg_m else None,
                "full_support": r6(float(pm_full.support_radius)),
                "z4_support": r6(z4["support"])}
            leg_note = ("unavailable" if drift_leg is None else
                        ", ".join(f"{ch} cos={drift_leg[ch]['cosine_median']}"
                                  for ch in CHANNELS))
            # --- channel panels (Z4 tracked map)
            p = panel_boundary(z4_full, cap["edges"], cap["kind_counts"],
                               bbox, tag, t, outdir); files.append(p.name)
            p, col_extra = panel_colour(z4_full, cap["edges"], cap["kind_counts"],
                                        bbox, tag, t, outdir); files.append(p.name)
            stats["colour_separation"][f"{tag}_t{t:04d}"] = col_extra
            p = panel_surface(z4_full, cap["edges"], cap["kind_counts"],
                              bbox, tag, t, outdir); files.append(p.name)
            p = panel_structure(z4_full, cap["edges"], cap["kind_counts"],
                                bbox, tag, t, outdir); files.append(p.name)
            # --- [Build Z7a] dense typed B(x,y) vs coverage web
            prev_img = frames[t - 1] if t > 0 else None
            p = panel_consensus(z4, img, prev_img, cap.get("verdict"),
                                bbox, stats["consensus"], tag, t, outdir)
            files.append(p.name)
            # --- [Build Z7b] object-level figure F(x,y)
            p = panel_figure(z4, img, prev_img, bbox,
                             stats.setdefault("figure", {}), tag, t, outdir,
                             fig_region=cap.get("figure_region"))
            files.append(p.name)
            # --- t0 vs tracked panel (only t=26 / t=51 per spec)
            if t in (26, 51):
                p = panel_t0_vs_tracked(img, full_m, z4, cap["edges"],
                                        cap["kind_counts"], drift_z4,
                                        leg_note, tag, t, outdir)
                files.append(p.name)
            # --- stability t-1->t and t->t+1
            stats["stability"][f"{tag}:{t-1}->{t}"] = stability_report(caps, t - 1)
            stats["stability"][f"{tag}:{t}->{t+1}"] = stability_report(caps, t)
            print(f"[{tag}] t={t} panels done; drift z4 cos medians: " +
                  ", ".join(f"{ch}={drift_z4[ch]['cosine_median']}" for ch in CHANNELS),
                  flush=True)
        # [Phase D] flush stats per tag so a later-tag crash can
        # never lose earlier tags (white crash lost cat1/3/5 stats).
        (outdir / "channel_stats.json").write_text(
            json.dumps(stats, indent=1))
        print(f"[{tag}] stats flushed ({len(files)} files so far)",
              flush=True)
    # COIL/Herz reference search (conditional deliverable)
    ref_hits = []
    for pat in ("*coil*", "*herz*", "*jesu*"):
        ref_hits += [str(x) for x in Path(".").glob(f"**/{pat}")
                     if ".venv" not in str(x) and ".git" not in str(x)]
    stats["meta"]["coil_herz_reference_in_repo"] = sorted(set(ref_hits))
    # index.html
    items = "\n".join(
        f'<li><a href="{f}">{f}</a></li>' for f in sorted(set(files)))
    (outdir / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Percept6 verification panels</title>"
        f"<h1>Percept6 verification panels ({_tracked_mode()}: lenses / nodes / channels / consensus B / figure F / t=0 vs tracked)</h1>"
        f"<p>Stats: <a href=channel_stats.json>channel_stats.json</a> · "
        f"verdicts: findings.md</p><ul>{items}</ul>")
    (outdir / "channel_stats.json").write_text(json.dumps(stats, indent=1))
    print("WROTE", outdir / "channel_stats.json")
    print("FILES:", len(set(files)))


if __name__ == "__main__":
    main()

```
