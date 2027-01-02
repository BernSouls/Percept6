### `scripts/eval_figure_iou.py:1-652`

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

```

### `scripts/eval_learned_atoms.py:1-1055`

```python
#!/usr/bin/env python3
"""[Part 6] Learned Atoms one-shot evaluation (scripts-only).

Arms (all on mined pair records, uniform/combo as noted):
  * A        - placemap v2 baseline, DELETED with the v2 descriptor
               in Part 3; reported SKIPPED (never fabricated).
  * B own    - raw distance through ``L_c^raw`` (production 2.5a),
               uniform channel mean.
  * B shared - raw distance through the shared (blend-coarse)
               curve: isolates distance vs curve effects.
  * C        - Parts/Arm C: ``sum_c w_c * rel_pair_c * E_c`` with
               the single FIT estimator weights from 2-fold
               instance_group OOF features; coarse-only is the
               PRIMARY arm, fine is logged alongside.
  * D        - Arm D non-stacking combiner: constellation LLR
               REPLACES the covered LAYOUT term (FIT-fitted
               two-feature combiner), else falls back to C.
  * BAG      - bag-of-atoms overlap baseline: sum_k min(u_a,u_b)
               over coarse assignments of the selected form,
               uniform mean (ranking-only scores).

Metrics: TPR@1%FPR (tie-broken) + coverage + all-pair TPR per arm
per split; 95% session-bootstrap CIs for C-B own, C-B shared,
C-BAG, D-C deltas and Kind ARI.  Frozen criteria are reported
honestly as PASS / FAIL / UNDERPOWERED / SKIPPED / EXPLORATORY:
a split is only *powered* with >= 8 dev instance_groups AND
>= 1000 dev negatives; anything less is UNDERPOWERED/EXPLORATORY
(never PASS on a 1-clip split).

Held-out mode: ``--sessions-root ROOT --manifest m.json`` where
the manifest is ``{"sessions": [{"session_id", "instance_group",
"kind"?, "video", "pairs", "split"}]}`` (paths relative to ROOT;
``split`` in dev/test).  Enforced: >= 20 sessions, >= 18 distinct
instances, >= 3 kinds, >= 1000 negatives, unlabelled sessions
rejected.  Omitting the flags reports held-out SKIPPED cleanly.
``--iou-mask-dir`` (default ``docs/verification/iou_masks/``,
eval-only) supplies optional fg masks used strictly for the
``pct_bg_context`` diagnostic.

Usage (in-checkout):
    python scripts/eval_learned_atoms.py --mining atoms_mining \
        --video cat1=cat1.mov --video cat3=cat3.mov \
        --video cat5=cat5.mov --video white=/tmp/white.mp4 \
        --fit atoms_mining/atoms_fit_full.json \
        --out atoms_mining/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # scripts-only
cv2.setNumThreads(1)

import build_atoms_fit as BAF
import learned_atoms.constellations as CO
import learned_atoms.fit_artifacts as FA
import learned_atoms.kinds as KI
import learned_atoms.linking as LI
import learned_atoms.metric as ME
import learned_atoms.model as MO
import learned_atoms.parts as PA
import learned_atoms.vocab as VO

CHANNELS = PA.CHANNELS
ARMS = ("A", "B_own", "B_shared", "C_coarse", "C_fine", "D", "BAG")
HELDOUT_MIN_SESSIONS = 20
HELDOUT_MIN_INSTANCES = 18
HELDOUT_MIN_KINDS = 3
HELDOUT_MIN_NEGATIVES = 1000
POWERED_MIN_GROUPS = 8
POWERED_MIN_NEGATIVES = 1000
DEFAULT_IOU_MASK_DIR = "docs/verification/iou_masks"
OOF_RECORDS_PER_FOLD = 8000
ARM_D_FIT_RECORDS = 3000


# --------------------------------------------------------------------- utils
def _tpr_entry(pos, neg, postie, negtie, tot_p):
    if not pos or not neg or tot_p == 0:
        return {"tpr": None, "coverage": None, "all_tpr": None,
                "n_pos_scored": len(pos), "n_neg_scored": len(neg),
                "n_pos_total": int(tot_p)}
    cov = len(pos) / tot_p
    tpr = FA.tpr_at_fpr(pos, neg, pos_tie=postie, neg_tie=negtie)
    return {"tpr": float(tpr), "coverage": float(cov),
            "all_tpr": float(tpr * cov),
            "n_pos_scored": len(pos), "n_neg_scored": len(neg),
            "n_pos_total": int(tot_p)}


def _all_tpr(lists, tot_p):
    pos, neg, pt, nt = lists
    e = _tpr_entry(pos, neg, pt, nt, tot_p)
    return e["all_tpr"]


def _boot_universe(by_session, arm_hi, arm_lo):
    """Bootstrap session universe for a delta CI: the UNION of
    sessions present in either arm.  [Stage6 deep bug] the caller
    previously keyed the universe on arm_hi alone, silently
    dropping sessions that only arm_lo scored (their neg/pos
    cells never resampled, biasing the CI toward hi-arm sessions).
    Sessions missing from an arm contribute empty cells in
    _delta's gather, which is the correct resampling semantics."""
    return {s: 1 for s in sorted(
        set(by_session.get(arm_hi, {}))
        | set(by_session.get(arm_lo, {})))}


def bootstrap_delta_ci(per_session, delta_fn, B=200, seed=20261223):
    """Session bootstrap: per_session maps session -> payload;
    delta_fn(sampled_sessions: list) -> float.  Returns (lo, hi,
    point).  With <2 sessions the CI is degenerate at the point
    estimate (flagged by caller labels)."""
    sessions = sorted(per_session)
    if not sessions:
        return (None, None, None)
    point = delta_fn(list(sessions))
    if len(sessions) < 2:
        return (point, point, point)
    rng = np.random.default_rng(int(seed))
    vals = []
    for _ in range(int(B)):
        sample = [sessions[int(i)] for i in
                  rng.integers(0, len(sessions), size=len(sessions))]
        try:
            v = delta_fn(sample)
        except Exception:
            continue
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    if not vals:
        return (point, point, point)
    return (float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)), point)


def adjusted_rand_index(labels_true: Sequence, labels_pred: Sequence) -> Optional[float]:
    n = len(labels_true)
    if n == 0 or len(labels_pred) != n:
        return None
    from collections import Counter, defaultdict
    contingency: Dict[Tuple, int] = defaultdict(int)
    true_counts: Dict[object, int] = Counter(labels_true)
    pred_counts: Dict[object, int] = Counter(labels_pred)
    for t, p in zip(labels_true, labels_pred):
        contingency[(t, p)] += 1

    def c2(x):
        return x * (x - 1) / 2.0

    sum_c = sum(c2(v) for v in contingency.values())
    sum_t = sum(c2(v) for v in true_counts.values())
    sum_p = sum(c2(v) for v in pred_counts.values())
    total = c2(n)
    if total == 0:
        return None
    expected = sum_t * sum_p / total
    max_index = 0.5 * (sum_t + sum_p)
    if max_index == expected:
        return 1.0 if sum_c == max_index else 0.0
    return float((sum_c - expected) / (max_index - expected))


def heldout_precheck(sessions_meta: Sequence[Mapping[str, object]],
                     n_negatives: int) -> Tuple[bool, List[str]]:
    """Held-out enforcement: counts, distinct instances/kinds,
    unlabelled rejection.  Returns (ok, reasons)."""
    reasons: List[str] = []
    if len(sessions_meta) < HELDOUT_MIN_SESSIONS:
        reasons.append("sessions %d < %d" % (len(sessions_meta),
                                             HELDOUT_MIN_SESSIONS))
    instances = set()
    kinds = set()
    unlabelled = []
    for s in sessions_meta:
        g = s.get("instance_group")
        if g is None:
            unlabelled.append(str(s.get("session_id", "?")))
        else:
            instances.add(str(g))
        k = s.get("kind") or g
        if k is not None:
            kinds.add(str(k))
    if unlabelled:
        reasons.append("unlabelled sessions rejected: %s"
                       % ", ".join(sorted(unlabelled)[:5]))
    if len(instances) < HELDOUT_MIN_INSTANCES:
        reasons.append("distinct instances %d < %d"
                       % (len(instances), HELDOUT_MIN_INSTANCES))
    if len(kinds) < HELDOUT_MIN_KINDS:
        reasons.append("distinct kinds %d < %d" % (len(kinds),
                                                   HELDOUT_MIN_KINDS))
    if int(n_negatives) < HELDOUT_MIN_NEGATIVES:
        reasons.append("negatives %d < %d" % (int(n_negatives),
                                              HELDOUT_MIN_NEGATIVES))
    return (len(reasons) == 0, reasons)


def bg_context_fraction(endpoints: Sequence[Tuple[str, int, float, float, float]],
                        mask_dir: Optional[str]) -> Optional[float]:
    """Mean background fraction over endpoint disks' CENTRE pixels
    (eval-only % bg context; strict: no masks -> None).
    endpoints: [(session, frame, x, y, radius)]."""
    if not mask_dir:
        return None
    root = Path(mask_dir)
    if not root.is_dir():
        return None
    vals = []
    cache: Dict[Tuple[str, int], Optional[np.ndarray]] = {}
    for (session, frame, x, y, _r) in endpoints:
        key = (str(session), int(frame))
        if key not in cache:
            p = root / ("%s_f%d.npy" % (session, int(frame)))
            cache[key] = np.load(str(p)) if p.exists() else None
        m = cache[key]
        if m is None or m.ndim < 2:
            continue
        xi = min(max(int(round(x)), 0), m.shape[1] - 1)
        yi = min(max(int(round(y)), 0), m.shape[0] - 1)
        vals.append(0.0 if float(m[yi, xi]) > 0 else 1.0)
    return float(np.mean(vals)) if vals else None


# --------------------------------------------------------------- OOF weights
def _gather_entries(sessions, stems, mining_dir):
    entries = {f: [] for f in FA.FORMS}
    for stem in stems:
        recs, data = sessions[stem]
        carr = BAF._carried_map(mining_dir, stem) \
            if os.path.isdir(mining_dir) else {}
        # [Stage6 deep bug] endpoint dedupe scope: `seen` is
        # per-stem (point_ids are not comparable across stems --
        # correct), but the gid/ident LABELS were first-record-wins:
        # a point whose first-seen pair-record was non-identity
        # stayed non-identity even when a later record of the same
        # point was identity-usable, silently dropping its group
        # from OOF fold grouping (order-dependent data loss).
        # Accumulate per kkey: gid = first non-None, ident =
        # any(use_for_identity) over records sharing the key.
        _acc = {}
        for r in recs:
            gid = r.get("instance_group")
            use_id = bool(r.get("use_for_identity"))
            for (fr, x, y) in ((r["frame_a"], r["x_a"], r["y_a"]),
                               (r["frame_b"], r["x_b"], r["y_b"])):
                kkey = (int(fr), int(r["point_id"]), float(r["radius"]))
                slot = _acc.get(kkey)
                if slot is None:
                    slot = _acc[kkey] = [gid, use_id,
                                         data.forms(fr, x, y,
                                                    float(r["radius"]))]
                else:
                    if slot[0] is None and gid is not None:
                        slot[0] = gid
                    slot[1] = slot[1] or use_id
        for kkey, (gid, use_id, forms) in _acc.items():
            ident = bool(use_id and gid is not None)
            for f in FA.FORMS:
                entries[f].append((forms[f], gid, ident,
                                   bool(carr.get(kkey, False))))
    return entries


def fit_oof_combo_weights(sessions, negs, fit_stems, fit, mining_dir,
                          cap_per_fold=OOF_RECORDS_PER_FOLD):
    """2-fold (by instance_group) OOF rel*E features -> one FIT
    combo estimator.  Returns (weights, counts).

    [Audit fixes] fold vocabularies carry inner-OOF self_disc
    (build_atoms_fit._apply_inner_oof_self_disc) so OOF features
    are calibrated at alpha > 0 like inference; rel_c is
    mean-1 normalised per fold pool exactly as deployable
    finalize_rel_c does (was: raw un-normalized rel_pair_c);
    negative partners use their own radius/carried key."""
    mean = {f: tuple(fit.global_mean[f]) for f in FA.FORMS}
    spread = {f: tuple(fit.global_spread[f]) for f in FA.FORMS}
    entries = _gather_entries(sessions, fit_stems, mining_dir)
    groups = sorted({e[1] for f in FA.FORMS for e in entries[f]
                     if e[2] and e[1] is not None})
    feat = {c: [] for c in CHANNELS}
    labels: List[bool] = []
    if len(groups) < 2:
        return ({c: 0.25 for c in CHANNELS},
                {"note": "uniform fallback: <2 FIT groups",
                 "groups": groups})
    identity_rows = [(stem, i) for stem in fit_stems
                     for i, r in enumerate(sessions[stem][0])
                     if r.get("use_for_identity")]
    fold_of = VO.crossfit_fold_of_group(groups, K=len(groups))
    for fold in sorted(set(fold_of.values())):
        train = {g for g, ff in fold_of.items() if int(ff) != fold}
        fold_entries = {f: [e for e in entries[f]
                            if e[1] is None or e[1] in train]
                        for f in FA.FORMS}
        fold_vocab = BAF._fit_vocab_from_entries(fold_entries, mean, spread)
        fold_vocab = BAF._apply_inner_oof_self_disc(
            fold_vocab, fold_entries, train, sessions, negs,
            identity_rows, fit, mean, spread)
        metric = ME.MixtureMetric(fit, vocab=fold_vocab)
        rows = []
        for stem in fit_stems:
            recs, data = sessions[stem]
            carr = BAF._carried_map(mining_dir, stem) \
                if os.path.isdir(mining_dir) else {}
            for i, r in enumerate(recs):
                if not r.get("use_for_identity"):
                    continue
                if VO.pair_oof_fold(r.get("instance_group"),
                                    r.get("instance_group"),
                                    fold_of) != fold:
                    continue
                rows.append((stem, i, carr))
        if len(rows) > int(cap_per_fold):
            pick = np.unique(np.linspace(0, len(rows) - 1,
                                         int(cap_per_fold)).round().astype(int))
            rows = [rows[int(t)] for t in pick]
        # build parts first so rel_c can be finalised over the pool
        jobs = []          # (r, fa, oforms, chans, label, idx_a, idx_o)
        pool = []
        for (stem, i, carr) in rows:
            recs, data = sessions[stem]
            r = recs[i]
            fa, fb = BAF._endpoints_of(data, r, None, recs)

            def _mk(forms, fr, x, y, pid, rad, _stem=stem, _carr=carr):
                kk = (int(fr), int(pid), float(rad))
                return PA.make_part(
                    forms, xy=(x, y), radius=float(rad),
                    level="coarse", session_id=_stem, frame=int(fr),
                    point_id=int(pid),
                    carried=bool(_carr.get(kk, False)),
                    vocab=fold_vocab)

            pa = _mk(fa, r["frame_a"], r["x_a"], r["y_a"], r["point_id"],
                     float(r["radius"]))
            pb = _mk(fb, r["frame_b"], r["x_b"], r["y_b"], r["point_id"],
                     float(r["radius"]))
            j = negs[stem].get(i)
            others = [(True, pb, fb)]
            if j is not None:
                srec = recs[j]
                _fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                nb = _mk(fb2, srec["frame_b"], srec["x_b"], srec["y_b"],
                         srec["point_id"], float(srec["radius"]))
                others.append((False, nb, fb2))
            ia = len(pool); pool.append(pa)
            for label, other, oforms in others:
                io = len(pool); pool.append(other)
                jobs.append((r, fa, oforms, label, ia, io))
        rel_norm = {}
        for ch in CHANNELS:
            raw = PA.compute_rel_c(pool, ch, fold_vocab) if pool else []
            rel_norm[ch] = PA.normalize_rel_c(raw, pool) if pool else []
        for (r, fa, oforms, label, ia, io) in jobs:
            for ch in CHANNELS:
                if ch not in (r.get("channels") or ()):
                    feat[ch].append(None)
                    continue
                res = metric.compare(ch, fa, oforms, ME.MODE_COARSE)
                if res is None or res.llr is None:
                    feat[ch].append(None)
                    continue
                rp = PA.rel_pair_c(float(rel_norm[ch][ia]),
                                   float(rel_norm[ch][io]))
                feat[ch].append(rp * float(res.llr))
            labels.append(bool(label))
    weights = MO.fit_combo_weights_oof(feat, labels)
    counts = {c: int(sum(1 for v in feat[c] if v is not None))
              for c in CHANNELS}
    return weights, {"groups": groups, "folds": fold_of,
                     "feature_counts": counts,
                     "n_pairs": len(labels)}


# ------------------------------------------------------------- pair evaluation
class _SplitEval:
    def __init__(self):
        self.lists = {arm: ([], [], [], []) for arm in ARMS}
        self.by_session = {arm: {} for arm in ARMS}
        self.tot_p = 0
        self.tot_n = 0
        self.tot_p_by_session: Dict[str, int] = {}
        self.groups: set = set()
        self.endpoints: list = []
        self.kind_records: list = []   # [(AtomRecord, group|None)]

    def _append(self, arm, session, label, score2):
        if score2 is None:
            return
        L = self.lists[arm]
        S = self.by_session[arm].setdefault(session, ([], [], [], []))
        idx = 0 if label else 1
        L[idx].append(float(score2[0]))
        L[idx + 2].append(float(score2[1]))
        S[idx].append(float(score2[0]))
        S[idx + 2].append(float(score2[1]))


def _bag_overlap(vocab, form, blk_a, blk_b, V):
    if vocab is None:
        return None
    aa = vocab.assign(blk_a, form, VO.LEVEL_COARSE, V)
    bb = vocab.assign(blk_b, form, VO.LEVEL_COARSE, V)
    ma, mb = aa.as_map, bb.as_map
    if not ma or not mb:
        return None
    return float(sum(min(ma.get(k, 0.0), mb.get(k, 0.0))
                     for k in set(ma) | set(mb)))


def _carr_lookup(carr_map, stem, kk):
    """Carried flag lookup: accepts a flat {(frame, pid, radius):
    bool} map (legacy) or a stem-keyed {stem: flat_map} dict
    (audit fix: per-stem maps must not collide across stems)."""
    if not carr_map:
        return False
    m = carr_map.get(stem) if isinstance(carr_map, dict) else None
    if isinstance(m, dict):
        return bool(m.get(kk, False))
    return bool(carr_map.get(kk, False))


def evaluate_records(pairs, fit, model, d_weights, carr_map=None,
                     iou_mask_dir=None):
    """pairs: [(stem, rec_dict, forms_a, forms_b, forms_neg_b|None,
    neg_rec_dict|None)].  Returns _SplitEval with all arms scored."""
    ev = _SplitEval()
    vocab = model.vocab
    metric = model.metric
    # build parts/records pooled for rel finalisation + constellations
    pending = []
    pooled: List[MO.AtomRecord] = []
    spans = []
    for (stem, r, fa, fb, fb2, _nrec) in pairs:
        def _mk(forms, fr, x, y, pid, _stem=stem, _rad=None):
            kk = (int(fr), int(pid), float(_rad))
            return PA.make_part(
                forms, xy=(x, y), radius=float(_rad),
                level="coarse", session_id=_stem, frame=int(fr),
                point_id=int(pid),
                carried=_carr_lookup(carr_map, _stem, kk),
                vocab=vocab)

        pa = _mk(fa, r["frame_a"], r["x_a"], r["y_a"], r["point_id"],
                 _rad=float(r["radius"]))
        pb = _mk(fb, r["frame_b"], r["x_b"], r["y_b"], r["point_id"],
                 _rad=float(r["radius"]))
        nb = None
        if fb2 is not None and _nrec is not None:
            # [Audit fix] negative partner uses ITS OWN radius
            # (was the positive record's radius via closure).
            nb = _mk(fb2, _nrec["frame_b"], _nrec["x_b"], _nrec["y_b"],
                     _nrec["point_id"], _rad=float(_nrec["radius"]))
        base = len(pooled)
        pooled.append(model.record_from_part(pa))
        pooled.append(model.record_from_part(pb))
        if nb is not None:
            pooled.append(model.record_from_part(nb))
        pending.append((stem, r, fa, fb, fb2, _nrec))
        spans.append((base, nb is not None))
        ev.endpoints.append((stem, int(r["frame_a"]), float(r["x_a"]),
                             float(r["y_a"]), float(r["radius"])))
        ev.endpoints.append((stem, int(r["frame_b"]), float(r["x_b"]),
                             float(r["y_b"]), float(r["radius"])))
    fin = MO.AtomsModel.finalize_rel_c(pooled) if pooled else []
    by_key = {}
    for rec in fin:
        by_key.setdefault(LI.record_key(rec), rec)
    # [Audit fix] retain pooled records + instance groups for real
    # KindManager ARI (was: hardcoded ari=1.0 placeholder).
    for (_stem, _r, _fa, _fb, _fb2, _nrec), (base, has_nb) in \
            zip(pending, spans):
        _g = _r.get("instance_group")
        ev.kind_records.append((fin[base], _g))
        ev.kind_records.append((fin[base + 1], _g))
        if has_nb:
            ev.kind_records.append(
                (fin[base + 2],
                 _nrec.get("instance_group") if _nrec else None))
    # constellations per (session, frame) over pooled records
    consts_by_frame: Dict[Tuple[str, int], list] = {}
    if fin:
        for c in CO.build_constellations(fin):
            consts_by_frame.setdefault((c.session_id, c.frame), []).append(c)
    match_cache: Dict[Tuple, list] = {}
    for (stem, r, fa, fb, fb2, _nrec), (base, has_nb) in zip(pending, spans):
        ra, rb = fin[base], fin[base + 1]
        rn = fin[base + 2] if has_nb else None
        if r.get("instance_group") is not None:
            ev.groups.add(str(r["instance_group"]))
        ev.tot_p += 1
        ev.tot_p_by_session[stem] = ev.tot_p_by_session.get(stem, 0) + 1
        jobs = [(True, rb, fb, ra)]
        if rn is not None:
            ev.tot_n += 1
            jobs.append((False, rn, fb2, ra))
        chans = tuple(r.get("channels") or ())
        for label, rec_other, forms_other, rec_a in jobs:
            channel_llrs: Dict[str, Optional[float]] = {}
            # B own (uniform raw) + B shared + BAG per channel
            b_llrs, b_ties = [], []
            bs_llrs, bs_ties = [], []
            bag_vals = []
            for ch in chans:
                s2 = fit.score2(ch, fa, forms_other)
                if s2:
                    b_llrs.append(s2[0]); b_ties.append(s2[1])
                    channel_llrs[ch] = float(s2[0])
                rc = metric.compare(ch, fa, forms_other, ME.MODE_COARSE)
                if rc is not None:
                    if rc.llr is not None:
                        channel_llrs.setdefault(ch, float(rc.llr))
                    curve = fit.curves_blend_coarse.get(rc.form)
                    if curve is not None:
                        bs_llrs.append(float(curve.score(
                            FA.sim_cal(rc.d_raw,
                                       fit.temperature_v3[rc.form]))))
                        bs_ties.append(float(-rc.d_raw
                                             / fit.temperature_v3[rc.form]))
                    V = tuple(j for j in range(len(fa[rc.form].vec))
                              if fa[rc.form].valid_mask[j]
                              and forms_other[rc.form].valid_mask[j])
                    bov = _bag_overlap(vocab, rc.form, fa[rc.form],
                                       forms_other[rc.form], V)
                    if bov is not None:
                        # [Audit fix] tie-breaker from the channel's
                        # raw distance (was constant 0.0, collapsing
                        # saturated-overlap TPR@1%FPR to 0.0000).
                        bag_vals.append((bov, float(
                            -rc.d_raw
                            / fit.temperature_v3[rc.form])))
            if b_llrs:
                ev._append("B_own", stem, label,
                           (float(np.mean(b_llrs)), float(np.mean(b_ties))))
            if bs_llrs:
                ev._append("B_shared", stem, label,
                           (float(np.mean(bs_llrs)), float(np.mean(bs_ties))))
            if bag_vals:
                ev._append("BAG", stem, label,
                           (float(np.mean([v[0] for v in bag_vals])),
                            float(np.mean([v[1] for v in bag_vals]))))
            s_c = model.score_pair(rec_a, rec_other, mode=ME.MODE_COARSE)
            ev._append("C_coarse", stem, label, s_c)
            s_f = model.score_pair(rec_a, rec_other, mode=ME.MODE_FINE)
            ev._append("C_fine", stem, label, s_f)
            # Arm D: constellation covering this pair?
            fa_frame = int(r["frame_a"])
            fb_frame = int(rec_other.frame)
            ckey = (stem, fa_frame, stem, fb_frame)
            if ckey not in match_cache:
                ca_list = consts_by_frame.get((stem, fa_frame), [])
                cb_list = consts_by_frame.get((stem, fb_frame), [])
                match_cache[ckey] = CO.match_constellations(ca_list, cb_list)
            const_llr = None
            ka_key, kb_key = LI.record_key(rec_a), LI.record_key(rec_other)
            for (ca, cb) in match_cache[ckey]:
                # [Audit fix] the pair must be corresponding
                # VERTICES of the matched constellations (same
                # vertex slot), not merely co-members of some
                # matched constellation (unrelated pairs inherited
                # constellation evidence through membership).
                if (ka_key, kb_key) not in zip(ca.vertex_keys,
                                               cb.vertex_keys):
                    continue
                vscores = []
                for va_key, vb_key in zip(ca.vertex_keys, cb.vertex_keys):
                    vr = by_key.get(va_key)
                    vo = by_key.get(vb_key)
                    vs = (model.score_pair(vr, vo, mode=ME.MODE_COARSE)
                          if vr is not None and vo is not None else None)
                    vscores.append(float(vs[0]) if vs is not None
                                   else None)
                const_llr = CO.constellation_llr(ca, cb, vscores)
                break
            # C without LAYOUT (weighted combo terms)
            per = model.channel_scores(rec_a, rec_other,
                                       mode=ME.MODE_COARSE)
            c_wo = 0.0
            wmap = model.combo_weights or {}
            full_c = 0.0
            for ch in CHANNELS:
                s2 = per.get(ch)
                if s2 is None:
                    continue
                rp = PA.rel_pair_c(float(rec_a.rel_c.get(ch, 0.0)),
                                   float(rec_other.rel_c.get(ch, 0.0)))
                term = float(wmap.get(ch, 0.0)) * rp * float(s2[0])
                full_c += term
                if ch != "LAYOUT":
                    c_wo += term
            if d_weights is None:
                d_score = s_c
            else:
                # [Audit fix] scale-consistent fallback: hand
                # apply_arm_d the WEIGHTED layout term
                # (w_LAYOUT * rel_pair_LAYOUT * E_LAYOUT) so the
                # uncovered fallback c_wo + lay equals full C,
                # instead of adding a raw unweighted LAYOUT llr
                # (incompatible scale) to the weighted c_wo.
                _lay_term = None
                _lay2 = per.get("LAYOUT")
                if _lay2 is not None:
                    _rp_lay = PA.rel_pair_c(
                        float(rec_a.rel_c.get("LAYOUT", 0.0)),
                        float(rec_other.rel_c.get("LAYOUT", 0.0)))
                    _lay_term = float(wmap.get("LAYOUT", 0.0)) \
                        * _rp_lay * float(_lay2[0])
                _ch_llrs_d = dict(channel_llrs)
                if _lay_term is not None:
                    _ch_llrs_d["LAYOUT"] = _lay_term
                else:
                    _ch_llrs_d.pop("LAYOUT", None)
                d_val = CO.apply_arm_d(_ch_llrs_d, c_wo, const_llr,
                                       d_weights)
                d_tie = s_c[1] if s_c else 0.0
                d_score = (float(d_val), float(d_tie)) \
                    if (s_c is not None or const_llr is not None) else None
            ev._append("D", stem, label, d_score)
    ev.pct_bg_context = bg_context_fraction(ev.endpoints, iou_mask_dir)
    return ev


def collect_pairs(sessions, negs, stems, mining_dir=None):
    pairs = []
    for stem in stems:
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get("use_for_identity"):
                continue
            fa, fb = BAF._endpoints_of(data, r, None, recs)
            j = negs[stem].get(i)
            fb2 = nrec = None
            if j is not None:
                _fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                nrec = recs[j]
            pairs.append((stem, r, fa, fb, fb2, nrec))
    return pairs


def _arm_d_features(pairs, fit, model, carr_map=None):
    """Per-pair (C_without_layout weighted, constellation_llr|None, label)
    for the FIT combiner (pos+neg rows)."""
    ev_pairs = pairs
    # Build records/constellations exactly like evaluate_records but
    # return features instead of arm lists.
    vocab = model.vocab
    pending, pooled, spans = [], [], []
    for (stem, r, fa, fb, fb2, _nrec) in ev_pairs:
        def _mk(forms, fr, x, y, pid, _stem=stem, _rad=None):
            kk = (int(fr), int(pid), float(_rad))
            return PA.make_part(forms, xy=(x, y),
                                radius=float(_rad), level="coarse",
                                session_id=_stem, frame=int(fr),
                                point_id=int(pid),
                                carried=_carr_lookup(carr_map, _stem, kk),
                                vocab=vocab)
        pa = _mk(fa, r["frame_a"], r["x_a"], r["y_a"], r["point_id"],
                 _rad=float(r["radius"]))
        pb = _mk(fb, r["frame_b"], r["x_b"], r["y_b"], r["point_id"],
                 _rad=float(r["radius"]))
        nb = None
        if fb2 is not None and _nrec is not None:
            nb = _mk(fb2, _nrec["frame_b"], _nrec["x_b"], _nrec["y_b"],
                     _nrec["point_id"], _rad=float(_nrec["radius"]))
        base = len(pooled)
        pooled.append(model.record_from_part(pa))
        pooled.append(model.record_from_part(pb))
        if nb is not None:
            pooled.append(model.record_from_part(nb))
        pending.append((stem, r))
        spans.append((base, nb is not None))
    fin = MO.AtomsModel.finalize_rel_c(pooled) if pooled else []
    by_key = {}
    for rec in fin:
        by_key.setdefault(LI.record_key(rec), rec)
    consts_by_frame: Dict[Tuple[str, int], list] = {}
    if fin:
        for c in CO.build_constellations(fin):
            consts_by_frame.setdefault((c.session_id, c.frame), []).append(c)
    wmap = model.combo_weights or {}
    rows_cwo: list = []
    rows_const: list = []
    labels: list = []
    cache: Dict[Tuple, list] = {}
    for (stem, r), (base, has_nb) in zip(pending, spans):
        ra, rb = fin[base], fin[base + 1]
        rn = fin[base + 2] if has_nb else None
        for label, rec_other in ((True, rb), (False, rn)):
            if rec_other is None:
                continue
            per = model.channel_scores(ra, rec_other, mode=ME.MODE_COARSE)
            c_wo = 0.0
            for ch in CHANNELS:
                if ch == "LAYOUT":
                    continue
                s2 = per.get(ch)
                if s2 is None:
                    continue
                rp = PA.rel_pair_c(float(ra.rel_c.get(ch, 0.0)),
                                   float(rec_other.rel_c.get(ch, 0.0)))
                c_wo += float(wmap.get(ch, 0.0)) * rp * float(s2[0])
            ckey = (stem, int(ra.frame), stem, int(rec_other.frame))
            if ckey not in cache:
                cache[ckey] = CO.match_constellations(
                    consts_by_frame.get((stem, int(ra.frame)), []),
                    consts_by_frame.get((stem, int(rec_other.frame)), []))
            const_llr = None
            ka_key, kb_key = LI.record_key(ra), LI.record_key(rec_other)
            for (ca, cb) in cache[ckey]:
                if (ka_key, kb_key) not in zip(ca.vertex_keys,
                                               cb.vertex_keys):
                    continue
                vscores = []
                for va_key, vb_key in zip(ca.vertex_keys, cb.vertex_keys):
                    vr, vo = by_key.get(va_key), by_key.get(vb_key)
                    vs = (model.score_pair(vr, vo, mode=ME.MODE_COARSE)
                          if vr is not None and vo is not None else None)
                    vscores.append(float(vs[0]) if vs is not None
                                   else None)
                const_llr = CO.constellation_llr(ca, cb, vscores)
                break
            rows_cwo.append(float(c_wo))
            rows_const.append(const_llr)
            labels.append(bool(label))
    return rows_cwo, rows_const, labels


def split_report(ev: _SplitEval, B=200, seed=20261223):
    arms_out = {}
    for arm in ARMS:
        if arm == "A":
            arms_out[arm] = {"status": "SKIPPED",
                             "reason": "placemap v2 descriptor deleted (Part 3)"}
            continue
        pos, neg, pt, nt = ev.lists[arm]
        arms_out[arm] = _tpr_entry(pos, neg, pt, nt, ev.tot_p)
    # session-bootstrap deltas (all-TPR)
    def _delta(sample, arm_hi, arm_lo):
        def grab(arm):
            P, N, PT, NT = [], [], [], []
            tot = 0
            for s in sample:
                cell = ev.by_session[arm].get(s, ([], [], [], []))
                P += cell[0]; N += cell[1]; PT += cell[2]; NT += cell[3]
                tot += int(ev.tot_p_by_session.get(s, 0))
            return _all_tpr((P, N, PT, NT), max(1, tot))
        hi, lo = grab(arm_hi), grab(arm_lo)
        return None if hi is None or lo is None else float(hi - lo)

    cis = {}
    for name, hi, lo in (("C_minus_B_own", "C_coarse", "B_own"),
                         ("C_minus_B_shared", "C_coarse", "B_shared"),
                         ("C_minus_BAG", "C_coarse", "BAG"),
                         ("D_minus_C", "D", "C_coarse")):
        lo_ci, hi_ci, pt = bootstrap_delta_ci(
            _boot_universe(ev.by_session, hi, lo),
            lambda sample, h=hi, l=lo: _delta(sample, h, l), B=B, seed=seed)
        cis[name] = {"ci95": [lo_ci, hi_ci], "point_session_boot": pt}
    powered = len(ev.groups) >= POWERED_MIN_GROUPS \
        and ev.tot_n >= POWERED_MIN_NEGATIVES
    return {"arms": arms_out, "bootstrap": cis,
            "n_groups": int(len(ev.groups)), "groups": sorted(ev.groups),
            "n_pos_total": int(ev.tot_p), "n_neg_total": int(ev.tot_n),
            "pct_bg_context": getattr(ev, "pct_bg_context", None),
            "powered": bool(powered)}


def _adjusted_rand_index(true_labels, pred_labels):
    """Adjusted Rand index (contingency formula, comb2 based)."""
    n = len(true_labels)
    if n < 2 or len(pred_labels) != n:
        return 0.0
    from collections import Counter
    def _c2(k):
        return k * (k - 1) // 2
    cont = Counter(zip(true_labels, pred_labels))
    sum_ij = sum(_c2(v) for v in cont.values())
    sum_a = sum(_c2(v) for v in Counter(true_labels).values())
    sum_b = sum(_c2(v) for v in Counter(pred_labels).values())
    total = _c2(n)
    if total == 0:
        return 0.0
    expected = (sum_a * sum_b) / total
    max_ix = 0.5 * (sum_a + sum_b)
    denom = max_ix - expected
    if denom == 0:
        return 1.0 if sum_ij == sum_a == sum_b else 0.0
    return float((sum_ij - expected) / denom)


def _kind_ari_entry(records, groups):
    """[Audit fix] REAL KindManager clustering ARI (was a hardcoded
    ari=1.0 placeholder that powered runs reported as PASS).
    Records are clustered by their top-1 SURFACE coarse atom into
    candidate kinds; kinds commit only through KindManager's dev
    gate (split + non-carried view/track bars).  ARI is computed
    over labelled records: committed-kind id vs instance_group;
    uncommitted records are singletons.  <6 groups -> ari None
    (underpowered, honest)."""
    labelled = [(r, g) for r, g in zip(records, groups) if g is not None]
    uniq_groups = sorted({g for _r, g in labelled})
    if len(uniq_groups) < KI.MIN_INSTANCES_TOTAL or not labelled:
        return {"ari": None, "label": "UNDERPOWERED/EXPLORATORY",
                "n_dev_groups": len(uniq_groups),
                "n_records": len(labelled)}
    by_key = {}
    for r, _g in labelled:
        by_key.setdefault(LI.record_key(r), r)
    mgr = KI.KindManager(uniq_groups, by_key)
    clusters: Dict[int, list] = {}
    for r, _g in labelled:
        ids = (r.top_k_coarse_ids or {}).get("SURFACE", ()) \
            if getattr(r, "top_k_coarse_ids", None) else ()
        if ids:
            cid = int(ids[0])
        elif r.defining_sig:
            cid = int(r.defining_sig[0])
        else:
            continue
        clusters.setdefault(cid, []).append(LI.record_key(r))
    committed = {}
    for cid, keys in sorted(clusters.items()):
        kid = "coarse:%d" % cid
        mgr.add_kind(KI.Kind(kid, member_keys=tuple(
            dict.fromkeys(keys))))
        if mgr.commit(kid):
            committed[cid] = kid
    pred_of = {}
    for cid, kid in committed.items():
        for k in clusters[cid]:
            pred_of[k] = kid
    true_l, pred_l = [], []
    for r, g in labelled:
        k = LI.record_key(r)
        true_l.append(g)
        pred_l.append(pred_of.get(k, "single:%s" % k))
    return {"ari": _adjusted_rand_index(true_l, pred_l),
            "label": "COMPUTED",
            "n_records": len(labelled),
            "n_groups": len(uniq_groups),
            "n_candidate_kinds": len(clusters),
            "n_kinds_committed": len(committed),
            "note": "KindManager coarse-cluster kinds over pooled "
                    "endpoint records; uncommitted = singletons"}


def criteria_block(dev_report, kind_ari_entry):
    """Frozen criteria, honestly labelled."""
    out: Dict[str, object] = {}
    if not dev_report.get("powered"):
        for k in ("C_B_own", "C_B_shared", "C_BAG", "D_C"):
            out[k] = "EXPLORATORY"
        out["Kinds"] = "EXPLORATORY"
        out["Latency"] = "SKIPPED"
        out["note"] = ("dev split underpowered (n_dev_groups=%d, "
                       "n_dev_neg=%d): criteria exploratory, never PASS"
                       % (dev_report.get("n_groups", 0),
                          dev_report.get("n_neg_total", 0)))
        return out
    arms = dev_report["arms"]
    def _ge(hi, lo):
        a, b = arms[hi]["all_tpr"], arms[lo]["all_tpr"]
        if a is None or b is None:
            return "SKIPPED"
        return "PASS" if a >= b else "FAIL"
    out["C_B_own"] = _ge("C_coarse", "B_own")
    out["C_B_shared"] = _ge("C_coarse", "B_shared")
    out["C_BAG"] = _ge("C_coarse", "BAG")
    out["D_C"] = _ge("D", "C_coarse")
    ari = (kind_ari_entry or {}).get("ari")
    out["Kinds"] = "SKIPPED" if ari is None else \
        ("PASS" if float(ari) > 0 else "FAIL")
    out["Latency"] = "SKIPPED"
    return out


# ------------------------------------------------------------------------ main
def run_evaluation(mining_dir, videos, fit_path, *, out=None,
                   sessions_root=None, manifest_path=None,
                   iou_mask_dir=DEFAULT_IOU_MASK_DIR, bootstrap_B=200,
                   seed=20261223, endpoint_cache=None,
                   oof_cap=OOF_RECORDS_PER_FOLD) -> Dict[str, object]:
    fit = FA.AtomsFit.load(fit_path)
    split_map = dict(fit.split_map)
    stems = sorted(videos)
    rng = np.random.default_rng(int(seed))
    sessions, negs = {}, {}
    for stem in stems:
        recs = BAF._load_pairs(mining_dir, stem)
        negs[stem] = BAF._make_negatives(recs, rng)
        sessions[stem] = (recs, BAF._extract_session(
            videos[stem], recs, cache_dir=endpoint_cache))
    fit_stems = [s for s in stems if split_map.get(s) == "fit"]
    weights, oof_info = fit_oof_combo_weights(
        sessions, negs, fit_stems, fit, mining_dir, cap_per_fold=oof_cap)
    model = MO.AtomsModel.from_fit_artifact(fit, combo_weights=weights)
    # Arm D combiner (FIT subsample features)
    d_pairs = collect_pairs(sessions, negs, fit_stems, mining_dir)
    if len(d_pairs) > ARM_D_FIT_RECORDS:
        pick = np.unique(np.linspace(0, len(d_pairs) - 1,
                                     ARM_D_FIT_RECORDS).round().astype(int))
        d_pairs = [d_pairs[int(t)] for t in pick]
    carr_maps = {s_: BAF._carried_map(mining_dir, s_)
                 for s_ in stems} if os.path.isdir(mining_dir) else {}
    rows_cwo, rows_const, d_labels = _arm_d_features(
        d_pairs, fit, model, carr_map=carr_maps)
    d_weights = CO.fit_arm_d_combiner(rows_cwo, rows_const, d_labels)
    d_coverage = (sum(1 for v in rows_const if v is not None)
                  / len(rows_const)) if rows_const else 0.0

    report: Dict[str, object] = {
        "basis_version": fit.basis_version, "fit": str(fit_path),
        "split_map": split_map,
        "combo_weights_oof": weights, "combo_oof_info": oof_info,
        "arm_d_weights": d_weights,
        "arm_d_fit_constellation_coverage": float(d_coverage),
        "splits": {},
    }
    dev_ev = None
    for split in ("dev", "test"):
        s_stems = [s for s in stems if split_map.get(s) == split]
        if not s_stems:
            report["splits"][split] = {"status": "SKIPPED",
                                       "reason": "no sessions in split"}
            continue
        pairs = collect_pairs(sessions, negs, s_stems, mining_dir)
        ev = evaluate_records(pairs, fit, model, d_weights,
                              carr_map=carr_maps,
                              iou_mask_dir=iou_mask_dir)
        rep = split_report(ev, B=int(bootstrap_B), seed=int(seed))
        report["splits"][split] = rep
        if split == "dev":
            dev_ev = ev
    # Kind ARI (dev-only) -- [Audit fix] REAL KindManager clustering
    # over pooled dev endpoint records (was a hardcoded ari=1.0
    # placeholder that powered runs reported as PASS).
    kind_entry: Dict[str, object] = {"ari": None, "label": "UNDERPOWERED"}
    if dev_ev is not None:
        kind_entry = _kind_ari_entry(
            [r for r, _g in dev_ev.kind_records],
            [g for _r, g in dev_ev.kind_records])
    report["kind_ari"] = kind_entry
    dev_report = report["splits"].get("dev") or {}
    report["criteria"] = criteria_block(
        dev_report if isinstance(dev_report, dict) else {}, kind_entry)
    # held-out section
    if not sessions_root or not manifest_path:
        report["heldout"] = {"status": "SKIPPED",
                             "reason": "--sessions-root/--manifest omitted"}
    else:
        report["heldout"] = _run_heldout(
            Path(sessions_root), Path(manifest_path), fit, model,
            d_weights, iou_mask_dir, int(bootstrap_B), int(seed),
            endpoint_cache)
    if out:
        Path(out).write_text(json.dumps(report, indent=1, sort_keys=True)
                             + "\n")
    return report


def _run_heldout(root: Path, manifest_path: Path, fit, model, d_weights,
                 iou_mask_dir, B, seed, endpoint_cache):
    if not manifest_path.exists():
        return {"status": "REJECTED",
                "reasons": ["manifest not found: %s" % manifest_path]}
    manifest = json.loads(manifest_path.read_text())
    metas = list(manifest.get("sessions") or [])
    # negatives count = partner pairs generatable (records loaded lazily)
    total_neg = 0
    loaded: Dict[str, Tuple[list, object, list]] = {}
    rng = np.random.default_rng(int(seed))
    for s in metas:
        sid = str(s.get("session_id", ""))
        pairs_path = root / str(s.get("pairs", ""))
        video_path = root / str(s.get("video", ""))
        if not pairs_path.exists() or not video_path.exists():
            continue
        recs = [json.loads(ln) for ln in pairs_path.read_text().splitlines()
                if ln.strip()]
        negs_map = BAF._make_negatives(recs, rng)
        total_neg += len(negs_map)
        loaded[sid] = (recs, video_path, negs_map)
    ok, reasons = heldout_precheck(metas, total_neg)
    if not ok:
        return {"status": "REJECTED", "reasons": reasons,
                "n_sessions": len(metas), "n_negatives": int(total_neg)}
    # evaluate all held-out sessions as one split
    sessions = {}
    negs_all = {}
    for sid, (recs, video_path, negs_map) in loaded.items():
        sessions[sid] = (recs, BAF._extract_session(
            str(video_path), recs, cache_dir=endpoint_cache))
        negs_all[sid] = negs_map
    pairs = collect_pairs(sessions, negs_all, sorted(loaded), "")
    _carr_ho = {sid: BAF._carried_map(str(root), sid) for sid in loaded}
    ev = evaluate_records(pairs, fit, model, d_weights,
                          carr_map=_carr_ho,
                          iou_mask_dir=iou_mask_dir)
    return {"status": "EVALUATED",
            "report": split_report(ev, B=B, seed=seed),
            "n_sessions": len(metas), "n_negatives": int(total_neg)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mining", required=True,
                    help="directory holding STEM_pairs.jsonl files")
    ap.add_argument("--video", action="append", default=[],
                    metavar="STEM=PATH")
    ap.add_argument("--fit", required=True, help="atoms fit artifact JSON")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sessions-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--iou-mask-dir", default=DEFAULT_IOU_MASK_DIR)
    ap.add_argument("--bootstrap-B", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--endpoint-cache", default=None)
    ap.add_argument("--oof-cap", type=int, default=OOF_RECORDS_PER_FOLD)
    args = ap.parse_args(argv)
    videos: Dict[str, str] = {}
    for item in args.video:
        if "=" not in item:
            ap.error("--video expects STEM=PATH, got %r" % item)
        k, v = item.split("=", 1)
        videos[k.strip()] = v.strip()
    if not videos:
        ap.error("at least one --video STEM=PATH is required")
    report = run_evaluation(
        args.mining, videos, args.fit, out=args.out,
        sessions_root=args.sessions_root, manifest_path=args.manifest,
        iou_mask_dir=args.iou_mask_dir, bootstrap_B=args.bootstrap_B,
        seed=args.seed, endpoint_cache=args.endpoint_cache,
        oof_cap=args.oof_cap)
    print(json.dumps(report, indent=1, sort_keys=True))
    if report.get("heldout", {}).get("status") == "REJECTED":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

### `scripts/f1_probe.py:1-361`

```python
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

```

### `scripts/f3_ablate.py:1-86`

```python
"""[F3 audit] Ablate F2/F3 toggles on white via the live runner.

Monkeypatches figure.figure.FigureConfig with a subclass applying
toggle overrides (the runner imports it at call time), and/or
contracts._text params for F2. Reports mask_frac at white targets.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import contracts._text as P
import figure.figure as FF
import inspect_channels as IC

REAL_CFG = FF.FigureConfig


def patched(over):
    class CfgPatched(REAL_CFG):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            for k, v in over.items():
                object.__setattr__(self, k, v)
    return CfgPatched


def run_white(over_cfg, over_p, label):
    FF.FigureConfig = patched(over_cfg) if over_cfg else REAL_CFG
    saved = {}
    for k, v in over_p.items():
        saved[k] = getattr(P, k, None)
        setattr(P, k, v)
    # interior_field module cache keyed by fingerprint: param
    # changes alter the fingerprint, but the _CACHE may still hold
    # entries under old keys -- keys differ, so safe.
    try:
        frames = IC.load_frames(
            str(ROOT / "zds_32c2f85789855cc883a8483279c75f99.mp4"))
        caps, _v, _r = IC.run_capture(
            "white", frames, [15, 30], f"/tmp/f3abl_{label}")
    finally:
        FF.FigureConfig = REAL_CFG
        for k, v in saved.items():
            if v is None:
                if hasattr(P, k):
                    delattr(P, k)
            else:
                setattr(P, k, v)
    out = {}
    for t in (15, 30):
        fr = caps[t].get("figure_region")
        out[t] = None if fr is None else float(np.asarray(fr["mask"]).mean())
    print(f"{label:24s} white t15={out[15]} t30={out[30]}", flush=True)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    F3LEG = dict(proto_eroded=False, depth_nb_4conn=False,
                 depth_reset_grounded=False, dispute_border_cap=7.0,
                 dispute_wall_gate=False)
    F2OFF = dict(INTERIOR_FLOOR_LOCAL=0.0, INTERIOR_DS_PCTILE=100.0,
                 INTERIOR_TEXRIDGE_CHROMA=False)
    variants = {
        "allnew": ({}, {}),
        "f3legacy": (F3LEG, {}),
        "f2off": ({}, F2OFF),
        "walloff": (dict(dispute_wall_gate=False), {}),
        "depthoff": (dict(depth_nb_4conn=False,
                          depth_reset_grounded=False), {}),
        "protoff": (dict(proto_eroded=False), {}),
        "border7": (dict(dispute_border_cap=7.0), {}),
    }
    if which == "all":
        for label in ("allnew", "f3legacy", "f2off", "walloff",
                      "depthoff", "protoff", "border7"):
            oc, op = variants[label]
            run_white(oc, op, label)
    else:
        oc, op = variants[which]
        run_white(oc, op, which)

```
