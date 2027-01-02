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
from figure.figure import SeedFilterConfig, TemporalFigurePersistence, build_figure, clip_seed_stamp, filter_seed_points, lab_gate_trim, resolve_store_mask, seeds_from_points, strong_typed_wall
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
    # [F4/S3] an empty belief mask is belief-ABSENT (runner
    # parity): never pass an empty gating belief.
    if belief_mask is not None and not np.asarray(belief_mask).any():
        belief_mask = None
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
    # [F4/S6 + Stage1/N2,N7] boundary-aware stamp (runner parity):
    # clip stamp px on the strong typed wall (raw typing via
    # strong_typed_wall); centres preserved.  The eval has no
    # parallax map, so the typed wall is the only wall (as on
    # runner parallax-absent frames).
    _fig_cfg_ev = None
    if len(kept) and layers is not None:
        from figure.figure import FigureConfig as _FC_ev
        _fig_cfg_ev = _FC_ev(step_l_gate=15.0, shade_l_gate=35.0,
                             texture_coh_hi=0.75, texture_coh_min=0.35,
                             parallax_hard=0.25)
        _sw = strong_typed_wall(
            layers, float(_fig_cfg_ev.strength_norm))
        if _sw.any():
            seeds = clip_seed_stamp(seeds, kept, _sw)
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
        cfg=_fig_cfg_ev if _fig_cfg_ev is not None else _FigureConfig(
            step_l_gate=15.0, shade_l_gate=35.0,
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
                # [F4/S2] runner parity: the stored mask is the
                # seed-connected Lab-gate trim; the trimmed mask
                # is also published on the reported region.
                _smask = region.mask
                _trim_empty_ev = False
                if persist.lab is not None and img.ndim == 3:
                    _lab_ev = np.stack(_rgb_to_lab(img), axis=-1)
                    # [Audit fix] connectivity from the S6-clipped
                    # stamp (recomputed from _run_frame's layers),
                    # not a fresh unclipped stamp.
                    _stamp_ev = seeds_from_points(
                        [(float(x), float(y)) for x, y in kept],
                        img.shape[:2], radius=2) if len(kept) \
                        else np.zeros(img.shape[:2], bool)
                    if _layers is not None and len(kept):
                        # [Stage2 parity] explicit strength_norm,
                        # matching _run_frame's runner-parity
                        # construction above (no reliance on the
                        # helper's implicit default).
                        from figure.figure import FigureConfig as _FC_par
                        _sw_ev = strong_typed_wall(
                            _layers, float(_FC_par().strength_norm))
                        if _sw_ev.any():
                            _stamp_ev = clip_seed_stamp(
                                _stamp_ev, kept, _sw_ev)
                    _trim_ev = lab_gate_trim(
                        region.mask, _lab_ev, persist.lab,
                        float(SeedFilterConfig().lab_gate),
                        _stamp_ev)
                    _smask = resolve_store_mask(region.mask,
                                                _trim_ev)
                    if _smask is None:
                        _trim_empty_ev = True
                    elif _trim_ev is not None and _trim_ev.any():
                        region.mask = _smask.copy()
                        region.mask_pixels = int(_smask.sum())
                if _trim_empty_ev:
                    # [Audit fix S2] empty validated trim: store
                    # nothing (never the untrimmed mask), abstain.
                    region.mask = np.zeros_like(region.mask)
                    region.mask_pixels = 0
                    persist.note_outcome(False)
                elif len(_cold) >= 3:
                    persist.store(_smask, img, lab_points=_cold)
                    persist.note_outcome(True, corroborated=True)
                else:
                    persist.store(_smask, img, preserve_lab=True)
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
        # [Stage3 belief_lab audit] runner parity: never hand over
        # a belief Lab with no belief mask (persist.lab alone gated
        # candidates after a failed warp -- the filter now also
        # ignores it callee-side, recorded as
        # belief_lab_no_mask_ignored).
        blab = persist.lab if (persist.active
                               and bmask is not None) else None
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
