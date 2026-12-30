"""Build R dense-validation harness (Stage-1 synthetic sequences).

Deterministic hinged-book renderer with real relief + GT tracks/depths/
masks (``make_sequence``), case builder (frame-0 enrollment + anchor->GT
flow assignment) and the Stage1Runner driver (``run_sequence``) with
the Build Q chained-residual protocol.  Shared by
``tests/test_build_r.py`` and the Part-A validation script.
"""
from __future__ import annotations

import math
import numpy as np

W = H = 128
F_PX = 110.0
CX = CY = 64.0
CAM_R = 3.4
CAM_EL = math.radians(10.0)


def _tex(x, y, seed_kind=0):
    """Procedural vertex colour from object coords (deterministic)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    checker = ((np.floor((x + 1.2) * 6) + np.floor((y + 1.0) * 6)) % 2) * 70 + 90
    stripes = 40 * np.sin(9.0 * x + 3.0 * np.sin(5 * y))
    blotch = 30 * np.sin(4.0 * x - 2.0 * y) * np.cos(3.0 * y + 1.0)
    v = checker + stripes + blotch
    r = np.clip(v, 20, 240)
    g = np.clip(v * 0.82 + 25 * np.sin(7 * y), 20, 240)
    b = np.clip(255 - v * 0.9, 20, 240)
    if seed_kind == 1:  # busy clutter texture
        h = np.sin(x * 39.7 + y * 17.3) * np.cos(x * 11.1 - y * 43.7)
        h2 = np.sin(x * 91.0 - y * 57.0)
        r = np.clip(120 + 110 * h, 15, 245)
        g = np.clip(120 + 110 * h2, 15, 245)
        b = np.clip(120 + 110 * np.sin(x * 23.0 + y * 71.0), 15, 245)
    return np.stack([r, g, b], axis=-1)


def _relief(x, y):
    return (0.055 * np.sin(3.1 * x + 1.7) * np.cos(2.3 * y)
            + 0.04 * np.sin(6.7 * x - 4.1 * y + 0.5)
            + 0.03 * np.cos(9.3 * y + 2.2 * x))


def _page_grid(x0, x1, ny=8, nx=10):
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(-0.8, 0.8, ny)
    X, Y = np.meshgrid(xs, ys)
    Z = _relief(X, Y)
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    cols = _tex(pts[:, 0], pts[:, 1], seed_kind=0)
    idx = np.arange(ny * nx).reshape(ny, nx)
    tris = []
    for i in range(ny - 1):
        for j in range(nx - 1):
            a, b = idx[i, j], idx[i, j + 1]
            c, d = idx[i + 1, j], idx[i + 1, j + 1]
            tris.append((a, b, c)); tris.append((b, d, c))
    return pts, cols, np.array(tris), idx


def _hinge(pts, angle_deg):
    """Rotate right-page points about the spine (y axis at x=0)."""
    th = math.radians(angle_deg)
    x, y, z = pts[:, 0].copy(), pts[:, 1].copy(), pts[:, 2].copy()
    xr = x * math.cos(th) + z * math.sin(th)
    zr = -x * math.sin(th) + z * math.cos(th)
    return np.stack([xr, y, zr], axis=1)


def _hinge_band(pts, angle_deg, width):
    """Smooth bend [Build S]: per-point angle ramped by smoothstep in
    x/width across the spine (x=0), so deformation concentrates in a
    band instead of a sharp crease."""
    g = np.clip(pts[:, 0] / max(float(width), 1e-9), 0.0, 1.0)
    g = g * g * (3.0 - 2.0 * g)
    th = math.radians(angle_deg) * g
    x, y, z = pts[:, 0].copy(), pts[:, 1].copy(), pts[:, 2].copy()
    xr = x * np.cos(th) + z * np.sin(th)
    zr = -x * np.sin(th) + z * np.cos(th)
    return np.stack([xr, y, zr], axis=1)


def _bg_plane(clutter, offset):
    g = np.linspace(-7, 7, 13)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel() + offset, Y.ravel(), np.full(X.size, 3.5)], axis=1)
    if clutter:
        cols = _tex(pts[:, 0] * 0.7, pts[:, 1] * 0.7, seed_kind=1)
    else:
        cols = np.full((len(pts), 3), [150.0, 150.0, 155.0])
    idx = np.arange(169).reshape(13, 13)
    tris = []
    for i in range(12):
        for j in range(12):
            a, b = idx[i, j], idx[i, j + 1]
            c, d = idx[i + 1, j], idx[i + 1, j + 1]
            tris.append((a, b, c)); tris.append((b, d, c))
    return pts, cols, np.array(tris)


def _camera(az_deg):
    az = math.radians(az_deg)
    C = CAM_R * np.array([math.sin(az) * math.cos(CAM_EL),
                          math.sin(CAM_EL),
                          -math.cos(az) * math.cos(CAM_EL)])
    fwd = -C / np.linalg.norm(C)
    r = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    r = r / np.linalg.norm(r)
    d = np.cross(fwd, r)
    R_wc = np.stack([r, d, fwd])          # rows: right, down, forward
    return C, R_wc


def _project(pts_cam):
    z = np.maximum(pts_cam[:, 2], 1e-6)
    uv = np.stack([F_PX * pts_cam[:, 0] / z + CX,
                   F_PX * pts_cam[:, 1] / z + CY], axis=1)
    return uv, pts_cam[:, 2]


def _rasterize(tris_uv, tris_z, tris_col, shape=(H, W), clear=(150.0, 150.0, 155.0)):
    img = np.tile(np.asarray(clear, dtype=float), shape + (1,))
    zbuf = np.full(shape, np.inf)
    owner = np.full(shape, -1, np.int32)
    for ti in range(len(tris_uv)):
        uv = tris_uv[ti]; zz = tris_z[ti]; cc = tris_col[ti]
        x0 = int(max(0, math.floor(uv[:, 0].min())))
        x1 = int(min(shape[1] - 1, math.ceil(uv[:, 0].max())))
        y0 = int(max(0, math.floor(uv[:, 1].min())))
        y1 = int(min(shape[0] - 1, math.ceil(uv[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        p = np.stack([gx.ravel().astype(float), gy.ravel().astype(float)], axis=1)
        v0, v1, v2 = uv
        den = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((v1[1] - v2[1]) * (p[:, 0] - v2[0]) + (v2[0] - v1[0]) * (p[:, 1] - v2[1])) / den
        w1 = ((v2[1] - v0[1]) * (p[:, 0] - v2[0]) + (v0[0] - v2[0]) * (p[:, 1] - v2[1])) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        z_here = w0 * zz[0] + w1 * zz[1] + w2 * zz[2]
        col = w0[:, None] * cc[0] + w1[:, None] * cc[1] + w2[:, None] * cc[2]
        yy, xx = p[:, 1].astype(int), p[:, 0].astype(int)
        lin = yy * shape[1] + xx
        better = inside & (z_here < zbuf.ravel()[lin])
        if better.any():
            zbuf.ravel()[lin[better]] = z_here[better]
            img.reshape(-1, 3)[lin[better]] = col[better]
            owner.ravel()[lin[better]] = ti
    return img, zbuf, owner


def render_frame(az_deg, hinge_deg=0.0, clutter=False, bg_offset=0.0,
                 band_width=0.0):
    """Returns dict(image uint8, fg_mask bool, obj_pts_cam, pages...)."""
    C, R_wc = _camera(az_deg)
    Lp, Lc, Lt, _ = _page_grid(-1.1, 0.0)
    Rp, Rc, Rt, _ = _page_grid(0.0, 1.1)
    Rp_h = (_hinge_band(Rp, hinge_deg, band_width) if band_width
              else _hinge(Rp, hinge_deg))
    Bp, Bc, Bt = _bg_plane(clutter, bg_offset)
    obj_pts = np.vstack([Lp, Rp_h])
    obj_col = np.vstack([Lc, Rc])
    obj_tris = np.vstack([Lt, Rt + len(Lp)])
    def render(pts, col, tris):
        pc = (pts - C) @ R_wc.T
        uv, z = _project(pc)
        return uv[tris], z[tris], col[tris]
    # background first (painter via z-buffer anyway), then object with owner ids offset
    buv, bz, bcol = render(Bp, Bc, Bt)
    ouv, oz, ocol = render(obj_pts, obj_col, obj_tris)
    img_b, zb_b, _ = _rasterize(buv, bz, bcol)
    img, zbuf, owner = _rasterize(np.vstack([buv, ouv]), np.vstack([bz, oz]),
                                  np.vstack([bcol, ocol]))
    n_bg = len(Bt)
    fg = owner >= n_bg
    pc_obj = (obj_pts - C) @ R_wc.T
    uv_obj, z_obj = _project(pc_obj)
    pc_bg = (Bp - C) @ R_wc.T
    uv_bg, z_bg = _project(pc_bg)
    return dict(image=np.clip(img, 0, 255).astype(np.uint8), fg_mask=fg,
                zbuf=zbuf, C=C, R_wc=R_wc,
                obj_uv=uv_obj, obj_z=z_obj, obj_world=obj_pts,
                bg_uv=uv_bg, bg_z=z_bg)


def visible_mask(uv, z, zbuf, shape=(H, W)):
    xi = np.clip(np.rint(uv[:, 0]).astype(int), 0, shape[1] - 1)
    yi = np.clip(np.rint(uv[:, 1]).astype(int), 0, shape[0] - 1)
    inb = (uv[:, 0] >= 1) & (uv[:, 0] <= shape[1] - 2) \
        & (uv[:, 1] >= 1) & (uv[:, 1] <= shape[0] - 2) & (z > 0.3)
    return inb & (z <= zbuf[yi, xi] + 0.05)


def make_sequence(n_frames=40, step_deg=1.5, az0=-30.0, clutter=False,
                  hinge_schedule=None, band_width=0.0):
    """Returns list of frame dicts with GT. hinge_schedule(t)->deg."""
    frames = []
    for t in range(n_frames):
        az = az0 + step_deg * t
        hd = hinge_schedule(t) if hinge_schedule else 0.0
        off = 0.18 * math.sin(0.11 * t) if clutter else 0.0
        fr = render_frame(az, hd, clutter=clutter, bg_offset=off,
                          band_width=band_width)
        fr["az"] = az; fr["hinge"] = hd; fr["t"] = t
        fr["obj_vis"] = visible_mask(fr["obj_uv"], fr["obj_z"], fr["zbuf"])
        fr["bg_vis"] = visible_mask(fr["bg_uv"], fr["bg_z"], fr["zbuf"])
        frames.append(fr)
    # keep object tracks visible in >=90% frames (fixed population)
    vis = np.stack([f["obj_vis"] for f in frames])
    keep = vis.mean(axis=0) >= 0.9
    return frames, keep


# ------------------------------------------------------------- driver
import copy, math, sys, time
import numpy as np
from PIL import Image
from dataclasses import replace as _replace

import mechanisms.fixed_features.frontend as frontend
import mechanisms.channels_placemap.placemap as PM
import mechanisms.similarity_scoring.calibration as CAL
from mechanisms.channels_placemap.continuity import build_channel_geometries
from mechanisms.motion_ego_rigidity.dorsal import Depth
from mechanisms.similarity_scoring.pipeline import StoredObject
from mechanisms.similarity_scoring.recognition import ViewGraph
import mechanisms.geometry_3d.verify3d as V3
from mechanisms.similarity_scoring.correspondence import match_pair, NoCorrespondence
from mechanisms.orchestrator.runner import Stage1Runner
from mechanisms.motion_ego_rigidity.deform import fit_similarity_2d


def profile():
    def curve(ch):
        return CAL.LLRCurve(channel=ch, relation="agreement",
                            edges=(0.0, 0.5, 1.0), llr=(-0.5, 1.5),
                            support=(10, 10), chance=0.0)
    return CAL.CalibratedLLRProfile(
        coverage=CAL.LLRCurve.neutral(CAL.COVERAGE_CHANNEL, CAL.COVERAGE_RELATION),
        dustbin=CAL.LLRCurve.neutral(CAL.DUSTBIN_CHANNEL, CAL.DUSTBIN_RELATION),
        channels={ch: curve(ch) for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")},
        combo_weights={"BOUNDARY": 1.0, "COLOUR": 1.0, "SURFACE": 1.0, "STRUCTURE": 1.0})


def build_case(frames, keep, tag):
    f0 = frames[0]
    Image.fromarray(f0["image"]).save(f"/tmp/r_{tag}_frame0.png")
    view = frontend.load_view(f"/tmp/r_{tag}_frame0.png")
    pm0 = PM.build_place_map(f"/tmp/r_{tag}_frame0.png", view_id="stored:0",
                             object_id="book",  # [Part 3] v1 default (was "v2")
                             view_input=view)
    # lift stored places with GT depth (nearest GT obj point)
    lifted = []
    for p in pm0.places:
        xi = int(np.clip(round(p.anchor[0]), 0, 127))
        yi = int(np.clip(round(p.anchor[1]), 0, 127))
        z = float(f0["zbuf"][yi, xi])
        if np.isfinite(z) and f0["fg_mask"][yi, xi]:
            lifted.append(_replace(p, z=z, sigma_z=0.02 * z + 0.01,
                                   observable_z=True))
        else:
            lifted.append(p)
    pm0 = _replace(pm0, places=tuple(lifted))
    geoms0 = build_channel_geometries(pm0, f"/tmp/r_{tag}_frame0.png",
                                      view_fields=view.fields)
    stored = StoredObject("book", (ViewGraph(pm0, geoms0),),
                          channel_weights={"BOUNDARY": 1.2, "COLOUR": 1.0,
                                           "SURFACE": 1.0, "STRUCTURE": 1.0})
    # anchor -> GT flow assignment at frame 0.
    # fg anchors (inside GT mask): flow of nearest object surface point.
    # bg anchors: exact ray/plane flow -- back-project the anchor ray
    # onto the world bg plane (z=3.5), reproject per frame.
    anchors = view.graph.subgraph.anchor_of_node
    aids = sorted(anchors)
    axy = np.array([anchors[a] for a in aids], float)
    C0, R0 = f0["C"], f0["R_wc"]
    rays = np.stack([(axy[:, 0] - 64.0) / 110.0,
                     (axy[:, 1] - 64.0) / 110.0,
                     np.ones(len(axy))], axis=1) @ R0  # world dirs (row x R)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (3.5 - C0[2]) / rays[:, 2]
    Pw = C0[None, :] + rays * lam[:, None]
    xi = np.clip(np.rint(axy[:, 0]).astype(int), 0, 127)
    yi = np.clip(np.rint(axy[:, 1]).astype(int), 0, 127)
    is_fg = f0["fg_mask"][yi, xi] & np.isfinite(Pw).all(axis=1)
    d_obj = np.linalg.norm(axy[:, None, :] - f0["obj_uv"][None, :, :], axis=2)
    k_obj = np.argmin(d_obj, axis=1)
    d_near_fg = d_obj[np.arange(len(aids)), k_obj]
    # bg reliability: plane point in front + in frame >=90% of frames
    def _proj_uv(P, fr):
        pc = (P - fr["C"]) @ fr["R_wc"].T
        z = pc[:, 2]
        uv = np.stack([110.0 * pc[:, 0] / np.maximum(z, 1e-9) + 64.0,
                       110.0 * pc[:, 1] / np.maximum(z, 1e-9) + 64.0], axis=1)
        return uv, z
    vis_count = np.zeros(len(aids))
    for fr in frames:
        uv_t, z_t = _proj_uv(Pw, fr)
        vis_count += ((z_t > 0.5) & (uv_t[:, 0] >= 1) & (uv_t[:, 0] <= 126)
                      & (uv_t[:, 1] >= 1) & (uv_t[:, 1] <= 126))
    bg_ok = (~is_fg) & (vis_count >= 0.9 * len(frames))
    keep_i = is_fg | bg_ok
    idx = np.flatnonzero(keep_i)
    aids_k = [aids[i] for i in idx]
    is_fg_k = is_fg[idx]; k_obj_k = k_obj[idx]
    Pw_k = Pw[idx]; d_near_k = d_near_fg[idx]
    order = np.argsort(~is_fg_k, kind="stable")  # bg first
    return dict(view=view, pm0=pm0, geoms0=geoms0, stored=stored,
                aids=[aids_k[i] for i in order], is_fg=is_fg_k[order],
                k_obj=k_obj_k[order], Pw=Pw_k[order],
                d_near=d_near_k[order])


def _bg_flow(Pw, frames):
    """(T, N, 2) uv + (T, N) z for world bg points under each frame cam."""
    UV = np.full((len(frames), len(Pw), 2), np.nan)
    ZZ = np.full((len(frames), len(Pw)), np.nan)
    for t, fr in enumerate(frames):
        pc = (Pw - fr["C"]) @ fr["R_wc"].T
        z = pc[:, 2]
        uv = np.stack([110.0 * pc[:, 0] / np.maximum(z, 1e-9) + 64.0,
                       110.0 * pc[:, 1] / np.maximum(z, 1e-9) + 64.0], axis=1)
        uv[z < 0.5] = np.nan
        UV[t] = uv; ZZ[t] = z
    return UV, ZZ


def run_sequence(frames, keep, tag, *, fg_mask_mode=None, stage2_kw=None,
                 verbose=True):
    case = build_case(frames, keep, tag)
    runner = Stage1Runner([case["stored"]], llr_profile=profile(),
                          focal_px=F_PX, **(stage2_kw or {}))
    aids, is_fg = case["aids"], case["is_fg"]
    k_obj = case["k_obj"]
    bg_mask = ~is_fg
    fg_ids = [a for a, f in zip(aids, is_fg) if f]
    bg_uv_all, bg_z_all = _bg_flow(case["Pw"], frames)
    def uvs(t):
        fr = frames[t]
        uv = np.where(is_fg[:, None],
                      fr["obj_uv"][k_obj], bg_uv_all[t]).astype(float)
        zz = np.where(is_fg, fr["obj_z"][k_obj], bg_z_all[t])
        uv[zz < 0.5] = np.nan   # behind-camera: a real tracker drops these
        return uv
    pms, geoms_seq = [], []
    phaseA_res = []
    t_start = time.time()
    for t in range(len(frames)):
        fr = frames[t]
        cur = uvs(t)
        prev = uvs(t - 1) if t > 0 else cur.copy()
        if t > 0:
            sim = fit_similarity_2d(prev[is_fg], cur[is_fg])
            if sim is not None:
                s_, R_, t_ = sim
                pred = s_ * prev[is_fg] @ R_.T + t_
                phaseA_res.append(float(np.median(
                    np.linalg.norm(cur[is_fg] - pred, axis=1))))
        depths = None
        pm_prev = runner.current_map
        if pm_prev is not None and t > 0:
            fprev = frames[t - 1]
            depths = []
            for p in pm_prev.places:
                xi = int(np.clip(round(p.anchor[0]), 0, 127))
                yi = int(np.clip(round(p.anchor[1]), 0, 127))
                z = float(fprev["zbuf"][yi, xi])
                if np.isfinite(z) and fprev["fg_mask"][yi, xi]:
                    depths.append(Depth(p.place_id, z=z, sigma_z=0.02 * z + 0.01,
                                        observable=True,
                                        frame_view_id=pm_prev.view_id))
        fgmask = None
        if fg_mask_mode == "gt":
            fgmask = fr["fg_mask"]
        why = runner.step_frame(
            image=fr["image"], prev_xy=prev, cur_xy=cur, bg_mask=bg_mask,
            tracked_ids=fg_ids, view_id=f"tracked:{t}", object_id="book",
            depths=depths, prev_graph=case["view"].graph if t == 0 else None,
            fg_mask=fgmask, R_cam_part=fr["R_wc"],
            c_cam=fr["R_wc"] @ (-fr["C"]), ref_dist=float(np.linalg.norm(fr["C"])))
        if runner.current_map is not None:
            pms.append(runner.current_map); geoms_seq.append(runner.current_geoms)
        if verbose and (t % 10 == 0 or t == len(frames) - 1):
            fl = runner.frame_log[-1] if runner.frame_log else {}
            print(f"[{tag}] t={t} az={fr['az']:.1f} hinge={fr['hinge']:.1f} "
                  f"ego={fl.get('ego')} resid={fl.get('residual_med_px')} "
                  f"par={np.degrees(fl.get('parallax_rad', 0)):.2f}deg "
                  f"why={why}")
    # chained match_pair + ortho residuals (Build Q protocol)
    chained = []
    for a, b, ga, gb in zip(pms[:-1], pms[1:], geoms_seq[:-1], geoms_seq[1:]):
        try:
            res = match_pair(a, b, geoms_a=ga, geoms_b=gb)
        except NoCorrespondence:
            continue
        pairs = res["alignment"].pairs
        pa, pb = a.by_id, b.by_id
        X = np.array([[*pa[i].anchor, pa[i].z if pa[i].observable_z else 0.0]
                      for i, j in pairs])
        x = np.array([pb[j].anchor for i, j in pairs])
        pose = V3.estimate_orthographic_pose(
            X, x, scale=b.extent / a.extent)
        xy, _ = pose.project(X)
        chained.extend(np.linalg.norm(x - xy, axis=1).tolist())
    chained = np.asarray(chained) if chained else np.zeros(0)
    resid_med = [f["residual_med_px"] for f in runner.frame_log
                 if f.get("residual_med_px") is not None]
    out = dict(tag=tag, n_frames=len(frames), seconds=time.time() - t_start,
               pms=pms, geoms_seq=geoms_seq, runner=runner, case=case,
               phaseA_resid_med=phaseA_res,
               runner_resid_med=resid_med,
               chained_n=int(len(chained)),
               chained_std=float(chained.std()) if len(chained) else None,
               chained_median=float(np.median(chained)) if len(chained) else None,
               counters=copy.deepcopy(runner.counters),
               evidence_log=list(runner.evidence.log),
               evidence_totals=runner.totals(),
               anchor_jitter_med=float(np.median(case["d_near"][case["is_fg"]])),
               reinit_reasons=list(runner.reinit_reasons))
    if verbose:
        print(f"[{tag}] DONE in {out['seconds']:.0f}s chained n={out['chained_n']} "
              f"std={out['chained_std']} med={out['chained_median']}")
        print(f"[{tag}] runner resid med-of-med={np.median(resid_med) if resid_med else None} "
              f"phaseA GT med={np.median(phaseA_res) if phaseA_res else None} "
              f"anchor jitter med={out['anchor_jitter_med']:.2f}px")
        print(f"[{tag}] counters={out['counters']} evidence={out['evidence_totals']} "
              f"reinit={out['reinit_reasons']}")
    return out
