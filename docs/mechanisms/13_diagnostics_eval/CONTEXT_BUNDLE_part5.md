### `scripts/inspect_memory.py:1-1796`

```python
"""Memory X-ray inspector (READ-ONLY): see what Percept6 holds per frame.

Runs the exact Build-Z3 closed-loop setup (the former
``scripts/pc_eval_cues_video.py`` harness, deleted Phase 1;
``closed_loop_on``: ego gate +
rigidity-2D + ordinal depth edges + top-down feedback + a SEPARATE
``accumulate_2d`` Evidence sink; strict 2D contract
``depths=None, R_cam_part=None, c_cam=None, fg_mask=None``) over a
video, snapshots the runner's live holdings after every frame as
plain data, then renders:

  * a full multi-panel X-ray PNG (real frame + L0 tracks/ego,
    front-end DenseField lenses + ImageGraph, PlaceMap + boundary
    flags, the 4 segregated channels BOUNDARY/COLOUR/SURFACE/
    STRUCTURE, motion/common-fate/ordinal depth, rigidity/parts/
    TopDownBelief + every cue's abstain reason, and a standalone
    black-background "Pure Memory" panel next to the real frame),
  * a 2-panel Real | Pure Memory comparison PNG,
  * a compact animated MP4 (GIF fallback) over the most active
    contiguous window.

Zero production edits: this script only IMPORTS the stack and reads
public runner state after ``step_frame``.  ``cv2``/``PIL``/
``matplotlib`` are used strictly inside this script (never in
``p6ext/`` or ``matching/m70/``).

DenseField map names are inspected dynamically from
``ViewInput.fields.dense.maps`` at enrollment (never guessed).
Tracked rebuilds use a zero-Gabor view (empty dense field), so the
lenses panel honestly shows the enrollment (frame-0) maps/graph.

Usage:
  .venv/bin/python scripts/inspect_memory.py --video cat1.mov \\
      --stride 2 --width 128 --out-dir docs/verification/xray
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import textwrap
import time
import traceback
from collections import Counter
from pathlib import Path

import cv2
cv2.setNumThreads(1)  # [Build Z7a determinism] see pc_eval_video.py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

import pc_eval_video as PEV  # noqa: E402
from motion_ego_rigidity.accumulate import Evidence
from orchestrator.runner import Stage1Runner

try:
    from scipy.spatial import ConvexHull
except Exception:  # pragma: no cover
    ConvexHull = None

DPI_FULL = 150
CUE_COLORS = {"motion_parallax": "#4db8ff", "occlusion": "#ffb84d",
              "texture_gradient": "#7dff6a"}
COMP_COLORS = ["#ff6b6b", "#4db8ff", "#ffd166", "#7dff6a", "#c792ff",
               "#ff9f43", "#54a0ff", "#5f27cd"]


# ---------------------------------------------------------------- helpers
def _f(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _fmt_counts(counts, keys=None, total=None):
    """Short two-line counts string (never overflows a panel)."""
    if not counts:
        return "edges=none"
    ks = [k for k in (keys or counts.keys()) if k in counts]
    parts = [f"{k.split('_')[-1][:4] if '_' in k else k}={counts[k]}" for k in ks]
    out = " ".join(parts)
    if total is not None:
        out += f" tot={total}"
    return out[:118]


def lab_to_rgb01(L, a, b):
    """CIELAB (D65) -> sRGB in [0,1]; vectorised, approximation for display."""
    L = np.asarray(L, float); a = np.asarray(a, float); b = np.asarray(b, float)
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    def finv(f):
        cube = f ** 3
        return np.where(cube > 0.008856, cube, (f - 16.0 / 116.0) / 7.787)
    X = 0.95047 * finv(fx); Z = 1.08883 * finv(fz)
    Y = np.where(L > 903.3 * 0.008856, fy ** 3, L / 903.3)
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g = -0.9689 * X + 1.8760 * Y + 0.0415 * Z
    bl = 0.0557 * X - 0.2040 * Y + 1.0570 * Z
    def gamma(c):
        return np.where(c <= 0.0031308, 12.92 * c,
                        1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(np.stack([gamma(r), gamma(g), gamma(bl)], axis=-1), 0, 1)


def _hull(ax, pts, fc, alpha=0.18, ec=None, lw=1.2):
    pts = np.asarray(pts, float)
    if len(pts) >= 3 and ConvexHull is not None:
        try:
            hull = ConvexHull(pts)
            poly = Polygon(pts[hull.vertices], closed=True, facecolor=fc,
                           alpha=alpha, edgecolor=ec or fc, lw=lw)
            ax.add_patch(poly)
            return
        except Exception:
            pass
    if len(pts):
        x0, y0 = pts.min(0); x1, y1 = pts.max(0)
        ax.add_patch(Rectangle((x0, y0), max(x1 - x0, 2), max(y1 - y0, 2),
                               facecolor=fc, alpha=alpha,
                               edgecolor=ec or fc, lw=lw))


def _hull_coherent(ax, pts, support, fc, alpha=0.18):
    """[Build Z6] alpha-shape (concave) rendering of a common-fate
    component: Delaunay triangles whose circumradius exceeds
    0.75*support are dropped, so the filled region follows the
    component's actual point support.  A percolated component
    (velocity-homogeneous chain from the head cluster to frame-edge
    places, cat1 t26) therefore renders as its true sparse support
    instead of a convex hull coning translucent fill across empty
    frame regions; a compact component still renders as one filled
    blob.  The grouping-side fixes in dorsal.analyze (recursive
    rigidity split + MST-gap split) handle the separable cases;
    this keeps the picture honest for the percolated remainder."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        _hull(ax, pts, fc, alpha=alpha)
        return
    if support and support > 0:
        # 0.75*support: triangles bridging sparse chain gaps (the
        # cat1 t26 strip: circumradii ~1-1.5x support) stay unfilled,
        # while intra-cluster triangles (spacing/support ~0.5) fill.
        r_max = 0.75 * float(support)
    else:
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        r_max = 1.5 * float(np.median(d.min(axis=1)))
    try:
        from scipy.spatial import Delaunay
        tri = Delaunay(pts)
    except Exception:
        _hull(ax, pts, fc, alpha=alpha)
        return
    kept = 0
    for simplex in tri.simplices:
        p = pts[simplex]
        la = float(np.linalg.norm(p[1] - p[2]))
        lb = float(np.linalg.norm(p[0] - p[2]))
        lc = float(np.linalg.norm(p[0] - p[1]))
        det = abs(float(np.cross(p[1] - p[0], p[2] - p[0])))
        if det < 1e-9:
            continue
        if la * lb * lc / (2.0 * det) <= r_max:
            ax.add_patch(Polygon(p, closed=True, facecolor=fc,
                                 alpha=alpha, edgecolor="none", lw=0))
            kept += 1
    if not kept:
        _hull(ax, pts, fc, alpha=alpha)


def _seg_lines(ax, xy_a, xy_b, color, lw=1.0, alpha=0.6, style="solid",
               zorder=3):
    if len(xy_a) == 0:
        return
    segs = np.stack([np.asarray(xy_a, float), np.asarray(xy_b, float)],
                    axis=1)
    lc = LineCollection(segs, colors=color, linewidths=lw, alpha=alpha,
                        linestyles=style, zorder=zorder)
    ax.add_collection(lc)


def _img_ax(ax, snap, title, bg="#000000"):
    h, w = snap["shape"]
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_facecolor(bg)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#444444")
    ax.set_title(title, color="#e8e8e8", fontsize=10, loc="left", pad=6)


def _text_box(ax, x, y, s, size=8, color="#dddddd", ha="left"):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=size, color=color,
            ha=ha, va="top", family="monospace",
            bbox=dict(facecolor="#000000", alpha=0.55, edgecolor="#333333",
                      boxstyle="round,pad=0.3"), zorder=20)


# ------------------------------------------------------------ snapshotting
def _geom_subset(geoms, idx_of):
    """Panel-relevant edge subsets (by place INDEX) + full kind counts."""
    keep = {
        "BOUNDARY": {"contour_collinear": 600, "contour_cocircular": 600,
                     "amodal_link": 600, "border_ownership": 600},
        "COLOUR": {"colour_smooth": 400, "contrast_step": 100000},
        "SURFACE": {"surface_fold": 300},
        "STRUCTURE": {"bilateral_symmetry": 100000, "containment": 100000,
                      "part_offset": 300},
    }
    out = {}
    if not geoms:
        return out
    for ch, caps in keep.items():
        g = geoms.get(ch)
        if g is None:
            continue
        counts = Counter(e.kind for e in g.edges)
        by_kind = {}
        for kind, cap in caps.items():
            es = [e for e in g.edges if e.kind == kind
                  and e.a in idx_of and e.b in idx_of]
            es.sort(key=lambda e: -e.weight)
            es = es[:cap]
            if es:
                by_kind[kind] = (
                    np.array([idx_of[e.a] for e in es], np.int32),
                    np.array([idx_of[e.b] for e in es], np.int32),
                    np.array([e.weight for e in es], np.float32))
        out[ch] = {"edges": by_kind, "counts": dict(counts),
                   "n_total": len(g.edges)}
    return out


def _extract_static(view0):
    """Enrollment lenses + ImageGraph, inspected dynamically."""
    maps = {}
    for k, v in (view0.fields.dense.maps or {}).items():
        a = np.asarray(v)
        maps[str(k)] = a.copy()
    graph = view0.graph
    anchors = graph.subgraph.anchor_of_node or {}
    sigs = graph.sigs or {}
    xy, lens = [], []
    for nid, p in anchors.items():
        try:
            xy.append((float(p[0]), float(p[1])))
        except Exception:
            continue
        s = sigs.get(nid)
        lens.append(str(s[0]) if s else "?")
    edges = [(int(a), int(b)) for a, b in (graph.subgraph.edges or ())]
    return {
        "maps": maps,
        "frame0_image": np.asarray(view0.fields.image).copy(),
        "graph_xy": (np.array(xy, float).reshape(-1, 2) if xy
                     else np.zeros((0, 2))),
        "graph_lens": lens,
        "graph_edges": edges,
        "graph_n_nodes": len(graph.subgraph.nodes or ()),
        "graph_n_positions": len(graph.node_positions or {}),
        "det_counts": {k: dict(v) for k, v in
                       (graph.det_counts or {}).items()},
        "t_junctions": list(graph.t_junction_positions or ()),
        "vertex_junctions": list(graph.vertex_junction_positions or ()),
    }


def _extract_snap(runner, evidence2d, t, fr, ids, prev_xy, cur_xy,
                  bg_mask, split_mode):
    snap = {"t": t, "image": np.asarray(fr).copy(),
            "shape": (int(fr.shape[0]), int(fr.shape[1])),
            "ids": [int(i) for i in ids] if len(ids) else [],
            "prev": np.asarray(prev_xy, float).copy(),
            "cur": np.asarray(cur_xy, float).copy(),
            "bg": np.asarray(bg_mask, bool).copy(),
            "split_mode": str(split_mode), "crash": None}
    fl = runner.frame_log[-1] if runner.frame_log else {}
    snap["tracked"] = bool(fl.get("tracked_map"))
    snap["frame_log"] = {k: str(v) for k, v in fl.items()}
    # ego
    obs = getattr(runner, "last_ego_obs", None)
    if obs is None:
        snap["ego"] = None
    else:
        tr = getattr(obs, "transform_2d", None)
        snap["ego"] = {
            "regime": getattr(obs.regime, "name", str(obs.regime)),
            "observable": bool(getattr(obs, "observable", False)),
            "confidence": _f(getattr(obs, "confidence", 0.0)),
            "abstain": str(getattr(obs, "abstain_reason", "")),
            "drift_valid": bool(getattr(obs, "drift_valid", False)),
            "parallax_score": _f(getattr(obs, "parallax_score", 0.0)),
            "transform": None if tr is None else (
                _f(tr[0]), np.asarray(tr[1], float).tolist(),
                np.asarray(tr[2], float).tolist()),
        }
    # placemap + readouts
    pm = runner.current_map
    geoms = runner.current_geoms
    idx_of = {}
    if pm is None:
        snap["pm"] = None; snap["geoms"] = {}; snap["idx_of"] = {}
    else:
        idx_of = {p.place_id: i for i, p in enumerate(pm.places)}
        rods = {r.place_id: r for r in pm.readouts}
        flag_names = sorted({k for p in pm.places for k, _ in p.edge_flags})
        flags = {name: np.array([dict(p.edge_flags).get(name, 0.0)
                                 for p in pm.places], np.float32)
                 for name in flag_names}
        def col(name, j, d=0.0):
            return np.array([_f(getattr(rods[p.place_id], name, ())[j], d)
                             if len(getattr(rods[p.place_id], name, ())) > j
                             else d for p in pm.places], np.float32)
        colour = np.zeros((len(pm.places), 8), np.float32)
        surface = np.zeros((len(pm.places), 10), np.float32)
        for i, p in enumerate(pm.places):
            ro = rods[p.place_id]
            c = np.asarray(ro.colour, float); s = np.asarray(ro.surface, float)
            colour[i, :min(8, len(c))] = c[:8]
            surface[i, :min(10, len(s))] = s[:10]
        snap["pm"] = {
            "view_id": str(pm.view_id),
            "centroid": tuple(map(float, pm.centroid)),
            "extent": _f(pm.extent), "support": _f(pm.support_radius),
            "anchors": np.array([p.anchor for p in pm.places],
                                float).reshape(-1, 2),
            "fw": np.array([p.figure_weight for p in pm.places], np.float32),
            "frame_angle": np.array([p.frame_angle for p in pm.places],
                                     np.float32),
            "landmarks": [str(p.landmark) for p in pm.places],
            "flags": flags,
            "b_strength": col("boundary", 16),
            "b_dim": len(pm.readouts[0].boundary) if pm.readouts else 0,
            "colour": colour, "surface": surface,
            "struct_norm": np.array(
                [float(np.linalg.norm(np.asarray(rods[p.place_id].structure,
                                                  float)))
                 for p in pm.places], np.float32),
        }
        snap["geoms"] = _geom_subset(geoms, idx_of)
        snap["idx_of"] = idx_of
    # place_to_tid (current)
    snap["place_to_tid"] = {str(k): v for k, v in
                            (getattr(runner, "_last_place_to_tid", {})
                             or {}).items()}
    # cues
    cues = []
    for c in getattr(runner, "last_cue_results", ()) or ():
        edges = []
        for e in getattr(c, "ordinal_edges", ()) or ():
            edges.append((str(e.near_id), str(e.far_id), str(e.source_cue),
                          _f(e.confidence), _f(getattr(e, "margin", 0.0)),
                          idx_of.get(str(e.near_id), -1),
                          idx_of.get(str(e.far_id), -1)))
        vals = {}
        for k, v in dict(getattr(c, "values", {}) or {}).items():
            vals[str(k)] = (float(v) if isinstance(v, (int, float))
                            and np.isfinite(float(v)) else str(v)[:40])
        pw_i, pw_w = [], []
        if c.source_cue == "common_fate":
            for pid, w in dict(getattr(c, "place_weights", {}) or {}).items():
                if str(pid) in idx_of:
                    pw_i.append(idx_of[str(pid)]); pw_w.append(_f(w))
        cues.append({"source": str(c.source_cue),
                     "observable": bool(c.observable),
                     "confidence": _f(c.confidence),
                     "abstain": str(c.abstain_reason),
                     "regime": str(getattr(c, "regime", "") or ""),
                     "values": vals, "edges": edges,
                     "pw_idx": np.array(pw_i, np.int32),
                     "pw_w": np.array(pw_w, np.float32)})
    snap["cues"] = cues
    # dorsal scene
    sc = getattr(runner, "last_dorsal_scene", None)
    if sc is None:
        snap["scene"] = None
    else:
        comps = []
        for comp in sc.components:
            comps.append({
                "idx": [idx_of[p] for p in comp.place_ids if p in idx_of],
                "centroid": tuple(map(float, comp.centroid)),
                "bounds": tuple(map(float, comp.bounds)),
                "velocity": tuple(map(float, comp.velocity)),
                "n_ids": len(comp.place_ids)})
        gedges = {}
        gcounts = Counter(e.kind for e in sc.geometry.edges)
        for kind in ("motion_opposition", "looming_pair", "common_fate"):
            es = [e for e in sc.geometry.edges if e.kind == kind
                  and e.a in idx_of and e.b in idx_of]
            if es:
                gedges[kind] = (
                    np.array([idx_of[e.a] for e in es], np.int32),
                    np.array([idx_of[e.b] for e in es], np.int32),
                    np.array([e.weight for e in es], np.float32))
        ri, rv, rc = [], [], []
        for s in sc.residual.samples:
            if str(s.place_id) in idx_of and _f(s.confidence) > 0:
                ri.append(idx_of[str(s.place_id)])
                rv.append((_f(s.vx), _f(s.vy))); rc.append(_f(s.confidence))
        gm = sc.global_motion
        snap["scene"] = {
            "components": comps, "edges": gedges,
            "edge_counts": dict(gcounts),
            "resid_idx": np.array(ri, np.int32),
            "resid_v": (np.array(rv, float).reshape(-1, 2) if rv
                        else np.zeros((0, 2))),
            "resid_conf": np.array(rc, np.float32),
            "global": {"translation": tuple(map(float, gm.translation)),
                       "expansion": _f(gm.expansion), "spin": _f(gm.spin),
                       "confidence": _f(gm.confidence),
                       "center": tuple(map(float, gm.center))}}
    # ordinal fusion
    snap["ordinal_pairs"] = [(str(a), str(b)) for a, b in
                             (getattr(runner, "_ordinal_pairs", ()) or ())]
    snap["ordinal_conf"] = [(str(a), str(b), _f(v)) for (a, b), v in
                            dict(getattr(runner, "last_ordinal_conf", {})
                                 or {}).items()]
    snap["ord_consistency"] = dict(getattr(runner,
                                           "last_ordinal_consistency", {})
                                   or {})
    # rigidity + ref2d + positions
    rig = getattr(runner, "last_rigidity_2d", None)
    snap["rigidity"] = None if rig is None else {
        "verdict": str(rig.verdict), "observable": bool(rig.observable),
        "confidence": _f(rig.confidence), "abstain": str(rig.abstain_reason),
        "split_ready": bool(rig.split_ready), "motion_px": _f(rig.motion_px),
        "p_value": (None if rig.p_value is None else _f(rig.p_value)),
        "labels": [(k, int(v)) for k, v in dict(rig.labels or {}).items()]}
    ref = (getattr(runner, "_ref2d", {}) or {}).get("part", {}) or {}
    snap["ref2d"] = {"tids": list(ref.keys()),
                     "xy": (np.array([ref[k] for k in ref], float)
                            .reshape(-1, 2) if ref else np.zeros((0, 2))),
                     "age": int((getattr(runner, "_ref2d_age", {})
                                 or {}).get("part", 0))}
    pos = getattr(runner, "_positions2d", {}) or {}
    snap["positions"] = {"tids": list(pos.keys()),
                         "xy": (np.array([pos[k] for k in pos], float)
                                .reshape(-1, 2) if pos else np.zeros((0, 2)))}
    # belief
    bel = getattr(runner, "last_top_down_belief", None)
    snap["belief"] = None if bel is None else {
        "active": bool(bel.active), "source": str(bel.source),
        "confidence": _f(bel.confidence),
        "bbox": (tuple(map(float, bel.expected_fg_bbox))
                 if bel.expected_fg_bbox else None),
        "points": (np.array([tuple(map(float, p))
                             for p in bel.expected_fg_points], float)
                   .reshape(-1, 2)
                   if bel.expected_fg_points else np.zeros((0, 2))),
        "n_labels": len(bel.part_labels or {}),
        "suppress": list(bel.suppress_from_ego or ())}
    snap["stage3_2d_scores"] = {str(k): _f(v) for k, v in
                                dict(getattr(runner, "stage3_2d_scores", {})
                                     or {}).items()}
    snap["stage3_2d_matches"] = int(sum(
        1 for e in (getattr(runner, "stage3_log", []) or [])
        if isinstance(e, dict) and e.get("kind") == "stage3_2d"))
    snap["acc2d_n"] = int(evidence2d.n_total) if evidence2d else 0
    snap["parts2d"] = sorted((getattr(runner, "_parts2d", {}) or {}).keys())
    om = getattr(runner, "last_object_model_2d", None)
    if om is None:
        snap["obj2d"] = None
    else:
        fw = dict(getattr(om, "fg_weights", {}) or {})
        snap["obj2d"] = {
            "parts": list(getattr(om, "parts", ()) or ()),
            "fg_bbox": (tuple(map(float, om.fg_bbox)) if om.fg_bbox else None),
            "n_ordinal": len(getattr(om, "ordinal_pairs", ()) or ()),
            "n_fw": len(fw),
            "stale_fw": int(sum(1 for k in fw if str(k) not in idx_of))}
    g2 = getattr(runner, "last_graph_2d", None)
    snap["graph2d"] = None if g2 is None else {
        "nodes": np.array(g2.nodes, float).copy(),
        "edges": np.array(g2.edges, float).copy()}
    fs = getattr(runner, "last_form_summary", None)
    snap["form_summary"] = (None if fs is None else
                            {k: _f(v) for k, v in vars(fs).items()})
    av = getattr(runner, "last_attention_verdict", None)
    if av is None:
        snap["attention"] = None
    else:
        snap["attention"] = {
            "action": str(av.action), "reason": str(av.reason),
            "combined": (None if av.combined_score is None
                         else _f(av.combined_score)),
            "median": (None if av.median_score is None
                       else _f(av.median_score)),
            "n_matched": int(av.n_matched),
            "kf_count": int(av.active_kf_count),
            "best_kf": av.best_kf,
            "cues": {k: (None if v is None else _f(v))
                     for k, v in (av.cue_scores or {}).items()}}
    return snap


# ------------------------------------------------------------------ panels
def _draw_tracks(ax, snap, with_ego=True):
    prev, cur, bg, ids = snap["prev"], snap["cur"], snap["bg"], snap["ids"]
    bel = snap.get("belief") or {}
    suppress = set(bel.get("suppress", ()) or ())
    if len(cur):
        step = max(1, len(cur) // 600)
        _seg_lines(ax, prev[::step], cur[::step], "#8899aa", lw=0.5,
                   alpha=0.35, zorder=2)
        is_sup = np.array([i in suppress for i in ids], bool) \
            if suppress else np.zeros(len(ids), bool)
        if (~bg & ~is_sup).any():
            ax.scatter(cur[~bg & ~is_sup, 0], cur[~bg & ~is_sup, 1], s=9,
                       c="#ff9f43", edgecolors="k", linewidths=0.3, zorder=4)
        if (bg & ~is_sup).any():
            ax.scatter(cur[bg & ~is_sup, 0], cur[bg & ~is_sup, 1], s=4,
                       c="#4dd0e1", edgecolors="none", alpha=0.8, zorder=4)
        if is_sup.any():
            ax.scatter(cur[is_sup, 0], cur[is_sup, 1], s=55, marker="x",
                       c="#ff4dff", linewidths=1.2, zorder=5)
    ego = snap.get("ego") or {}
    tr = ego.get("transform")
    if with_ego and tr:
        s_, R_, t_ = tr[0], np.asarray(tr[1], float), np.asarray(tr[2], float)
        h, w = snap["shape"]
        gx, gy = np.meshgrid(np.linspace(8, w - 8, 6),
                             np.linspace(8, h - 8, 8))
        P = np.stack([gx.ravel(), gy.ravel()], axis=1)
        D = (s_ * P @ R_.T + t_) - P
        ax.quiver(P[:, 0], P[:, 1], D[:, 0] * 3, D[:, 1] * 3,
                  color="#7dff6a", scale=1, scale_units="xy", width=0.004,
                  alpha=0.9, zorder=6)
    n_sup = int(sum(1 for i in ids if i in suppress)) if suppress else 0
    txt = (f"ego={ego.get('regime','?')} conf={ego.get('confidence',0):.2f} "
           f"({ego.get('abstain','?')})\n"
           f"tracks={len(ids)} bg={int(snap['bg'].sum()) if len(ids) else 0} "
           f"fg={len(ids)-int(snap['bg'].sum()) if len(ids) else 0} "
           f"supp={n_sup}\n"
           f"split={snap.get('split_mode','?')}"
           + (" (ego field x3)" if (with_ego and tr) else ""))
    _text_box(ax, 0.02, 0.98, txt, size=8)


def _draw_places(ax, snap, s_min=18, s_max=150):
    pm = snap.get("pm")
    if not pm:
        return "no PlaceMap this frame"
    xy, fw = pm["anchors"], pm["fw"]
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=s_min + (s_max - s_min) * fw,
                    c=fw, cmap="plasma", vmin=0, vmax=1, alpha=0.75,
                    edgecolors="#111111", linewidths=0.4, zorder=5)
    return (f"places={len(xy)} fw[min/mean/max]={fw.min():.2f}/{fw.mean():.2f}/{fw.max():.2f}\n"
            f"extent={pm['extent']:.0f}px supp={pm['support']:.0f}px "
            f"cent=({pm['centroid'][0]:.0f},{pm['centroid'][1]:.0f})")


def _draw_pure_memory(ax, snap):
    ax.set_facecolor("#000000")
    pm = snap.get("pm")
    if not pm:
        ax.text(0.5, 0.5, "pure memory: NO PlaceMap\nthis frame",
                transform=ax.transAxes, color="#888888", ha="center",
                va="center", fontsize=11, family="monospace")
        return
    xy = pm["anchors"]
    idx_of = snap["idx_of"]
    # common-fate blobs (components)
    sc = snap.get("scene")
    if sc:
        for ci, comp in enumerate(sc["components"]):
            if comp["idx"]:
                _hull_coherent(ax, xy[comp["idx"]], pm.get("support"),
                               COMP_COLORS[ci % len(COMP_COLORS)],
                               alpha=0.15)
    # contours (BOUNDARY subset)
    geoms = snap.get("geoms") or {}
    bnd = (geoms.get("BOUNDARY") or {}).get("edges") or {}
    for kind, col in (("contour_collinear", "#9db8d2"),
                      ("contour_cocircular", "#6fa8dc"),
                      ("amodal_link", "#ff9f43"),
                      ("border_ownership", "#ffd166")):
        if kind in bnd:
            ai, bi, w = bnd[kind]
            _seg_lines(ax, xy[ai], xy[bi], col, lw=0.7, alpha=0.38)
    # symmetry links
    st = (geoms.get("STRUCTURE") or {}).get("edges") or {}
    if "bilateral_symmetry" in st:
        ai, bi, w = st["bilateral_symmetry"]
        _seg_lines(ax, xy[ai], xy[bi], "#4dd0e1", lw=1.2, alpha=0.8)
    # texture sticks
    surf = pm["surface"]
    if surf.shape[1] >= 7:
        energy = surf[:, 0] + surf[:, 1] + surf[:, 2]
        hi = np.percentile(energy, 90) if len(energy) else 1.0
        inten = np.clip(energy / max(hi, 1e-9), 0.15, 1.0)
        phi = 0.5 * np.arctan2(surf[:, 5], surf[:, 4]) + pm["frame_angle"]
        ln = 4.0 + 10.0 * np.clip(surf[:, 6], 0, 1)
        dx, dy = np.cos(phi) * ln / 2, np.sin(phi) * ln / 2
        segs = np.stack([np.stack([xy[:, 0] - dx, xy[:, 1] - dy], axis=1),
                         np.stack([xy[:, 0] + dx, xy[:, 1] + dy], axis=1)],
                        axis=1)
        cols = np.stack([inten, inten * 0.85,
                         1.0 - 0.6 * inten], axis=1)
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.1,
                                         zorder=4))
    # chroma dots (inner a*,b*)
    col = pm["colour"]
    h, w = snap["shape"]
    img = snap["image"]
    gx = np.clip(xy[:, 0].astype(int), 0, w - 1)
    gy = np.clip(xy[:, 1].astype(int), 0, h - 1)
    lum = img[gy, gx].astype(float).mean(axis=1) / 255.0 * 100.0
    rgb = lab_to_rgb01(lum, col[:, 0], col[:, 1])
    ok = col[:, 7] <= 0.5
    if ok.any():
        ax.scatter(xy[ok, 0], xy[ok, 1], s=26, c=rgb[ok],
                   edgecolors="#eeeeee", linewidths=0.5, zorder=6)
    if (~ok).any():
        ax.scatter(xy[~ok, 0], xy[~ok, 1], s=26, marker="s",
                   facecolors="none", edgecolors="#666666", zorder=6)
    # split seam hulls ([Build Z6] alpha-shape: rigidity labels are
    # a principal-axis spatial bisection, so one label can wrap from
    # the head to frame-edge tracks -- cat1 t26 cone was THIS hull,
    # not the common-fate component hull)
    rig = snap.get("rigidity") or {}
    pos = snap.get("positions") or {}
    if rig.get("labels") and len(pos.get("tids", ())):
        pmap = {t: i for i, t in enumerate(pos["tids"])}
        for lab, c in ((0, "#4db8ff"), (1, "#ffb84d")):
            pts = [pos["xy"][pmap[t]] for t, v in rig["labels"]
                   if v == lab and t in pmap]
            if pts:
                _hull_coherent(ax, np.array(pts), pm.get("support"), c,
                               alpha=0.13)
                ax.scatter([p[0] for p in pts], [p[1] for p in pts],
                           s=14, c=c, alpha=0.9, zorder=7)
    # fused ordinal arrows
    fused = snap.get("ordinal_pairs") or []
    drawn = 0
    for (n_, f_) in fused[:80]:
        if n_ in idx_of and f_ in idx_of:
            a = FancyArrowPatch(xy[idx_of[n_]], xy[idx_of[f_]],
                                arrowstyle="-|>", mutation_scale=11,
                                color="#ffffff", lw=1.6, alpha=0.9,
                                zorder=8)
            ax.add_patch(a); drawn += 1
    # belief
    bel = snap.get("belief") or {}
    if bel.get("bbox"):
        x0, y0, x1, y1 = bel["bbox"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               edgecolor="#ff4dff", lw=1.8, zorder=9))
        if len(bel.get("points", ())):
            ax.scatter(bel["points"][:, 0], bel["points"][:, 1], s=18,
                       c="#ff4dff", marker="D", zorder=9)
    # place outlines (figure weight)
    ax.scatter(xy[:, 0], xy[:, 1], s=9 + 60 * pm["fw"], facecolors="none",
               edgecolors="#ffffff", alpha=0.35, linewidths=0.4, zorder=5)


def _ordinal_arrows(ax, xy, idx_of, snap, max_n=140):
    """Cue edges (thin, colour by cue) + fused (thick white) + conflicts."""
    fused = {(a, b) for a, b in snap.get("ordinal_pairs") or ()}
    conf_map = {(a, b): c for a, b, c in snap.get("ordinal_conf") or ()}
    cand = []
    for c in snap.get("cues") or ():
        for (n_, f_, cue, cf_, _m, ni, fi) in c["edges"]:
            cand.append((cf_, n_, f_, cue, ni, fi))
    cand.sort(reverse=True)
    conflicts = 0
    for cf_, n_, f_, cue, ni, fi in cand[:max_n]:
        if ni < 0 or fi < 0:
            continue
        if (f_, n_) in fused:
            conflicts += 1
            mid = (xy[ni] + xy[fi]) / 2
            ax.text(mid[0], mid[1], "✕", color="#ff3355", fontsize=10,
                    ha="center", va="center", zorder=12)
            continue
        ar = FancyArrowPatch(xy[ni], xy[fi], arrowstyle="-|>",
                             mutation_scale=9, color=CUE_COLORS.get(
                                 cue, "#cccccc"), lw=1.0,
                             alpha=0.35 + 0.6 * min(cf_, 1.0), zorder=8)
        ax.add_patch(ar)
    for (n_, f_) in list(fused)[:max_n]:
        if n_ in idx_of and f_ in idx_of:
            cf_ = conf_map.get((n_, f_), 0.5)
            ar = FancyArrowPatch(xy[idx_of[n_]], xy[idx_of[f_]],
                                 arrowstyle="-|>", mutation_scale=13,
                                 color="#ffffff", lw=2.0,
                                 alpha=0.4 + 0.6 * min(cf_, 1.0), zorder=9)
            ax.add_patch(ar)
    return conflicts, len(cand)


def _abstain_lines(snap):
    lines = []
    ego = snap.get("ego")
    if ego:
        lines.append(f"ego: {ego['regime']} obs={ego['observable']} "
                     f"conf={ego['confidence']:.2f} reason={ego['abstain']}")
    else:
        lines.append("ego: (none)")
    for c in snap.get("cues") or ():
        lines.append(f"{c['source']}: obs={c['observable']} "
                     f"conf={c['confidence']:.2f} n_edges={len(c['edges'])} "
                     f"reason={c['abstain']}")
    rig = snap.get("rigidity")
    if rig:
        lines.append(f"rigidity2d: {rig['verdict']} obs={rig['observable']} "
                     f"conf={rig['confidence']:.2f} split={rig['split_ready']} "
                     f"reason={rig['abstain']}")
    oc = snap.get("ord_consistency") or {}
    lines.append(f"ordinal_consistency: checked={oc.get('checked',0)} "
                 f"agree={oc.get('agree',0)} frac={oc.get('frac')}")
    s3 = snap.get("stage3_2d_scores") or {}
    lines.append(f"stage3_2d: matches={snap.get('stage3_2d_matches',0)} "
                 f"scores={ {k: round(v,3) for k,v in list(s3.items())[:4]} }")
    lines.append(f"accumulate_2d_n={snap.get('acc2d_n',0)} (separate sink)")
    bel = snap.get("belief") or {}
    lines.append(f"belief: active={bel.get('active')} "
                 f"src={bel.get('source')} conf={bel.get('confidence',0):.2f} "
                 f"labels={bel.get('n_labels',0)} suppress={len(bel.get('suppress',()) or ())}")
    _fl = snap.get('frame_log') or {}
    lines.append(f"tracked={snap.get('tracked')} geoms_reused={_fl.get('geoms_reused')} "
                 f"resid_med={_fl.get('residual_med_px')}")
    if snap.get("crash"):
        lines.append(f"CRASH: {snap['crash']}")
    return lines


# panel drawers (each: ax, snap, static) ----------------------------------
def p_real_l0(ax, snap, static=None):
    ax.imshow(snap["image"])
    _draw_tracks(ax, snap, with_ego=True)
    info = _draw_places(ax, snap, s_min=6, s_max=42)
    _img_ax(ax, snap, "1 · Real + L0 tracks/ego\n(cyan bg · orange fg · ✕ suppressed)")
    _text_box(ax, 0.02, 0.30, info, size=7.5)


def p_pure(ax, snap, static=None):
    _draw_pure_memory(ax, snap)
    nfused = len(snap.get("ordinal_pairs") or ())
    _img_ax(ax, snap, f"PURE MEMORY — no photo\nfused near→far arrows={nfused}",
            bg="#000000")


def p_placemap(ax, snap, static=None):
    ax.imshow((snap["image"].astype(float) * 0.45).astype(np.uint8))
    pm = snap.get("pm")
    if not pm:
        _img_ax(ax, snap, "3 · PlaceMap + boundary flags — (none)")
        ax.text(0.5, 0.5, "no PlaceMap\n(tracked rebuild abstained)",
                transform=ax.transAxes, color="#cccccc", ha="center",
                va="center", fontsize=11, family="monospace")
        return
    xy = pm["anchors"]
    info = _draw_places(ax, snap)
    # boundary-flag markers (graded presence; threshold shown)
    TH = 0.5
    flags = pm["flags"]
    specs = [("t_junction", "^", "#ffd166"), ("vertex_junction", "D", "#ff6b6b"),
             ("termination", "x", "#7dff6a"), ("corner", "+", "#cccccc"),
             ("junction", "o", "#c792ff")]
    counts = {}
    for name, mk, c in specs:
        if name in flags:
            m = flags[name] > TH
            counts[name] = int(m.sum())
            if m.any():
                ax.scatter(xy[m, 0], xy[m, 1], s=70, marker=mk, c=c,
                           edgecolors="k", linewidths=0.5, zorder=7)
    # border_own signed ticks (bo_sign=+1: +value ticks +frame side)
    bo = flags.get("border_own")
    if bo is not None:
        pos = bo > 0.02; neg = bo < -0.02
        th = pm["frame_angle"]
        ux, uy = np.cos(th), np.sin(th)
        for mask, sgn, c in ((pos, 1, "#2eff8f"), (neg, -1, "#ff3355")):
            if mask.any():
                ln = 4.0 + 8.0 * np.minimum(np.abs(bo[mask]), 1.0)
                x0 = xy[mask, 0] + sgn * 2 * ux[mask]
                y0 = xy[mask, 1] + sgn * 2 * uy[mask]
                _seg_lines(ax, np.stack([x0, y0], 1),
                           np.stack([x0 + sgn * ln * ux[mask],
                                     y0 + sgn * ln * uy[mask]], 1),
                           c, lw=1.4, alpha=0.85, zorder=7)
        counts["border_own+"] = int(pos.sum()); counts["border_own-"] = int(neg.sum())
    cx, cy = pm["centroid"]
    ax.plot([cx], [cy], marker="+", ms=13, mew=2, color="#ffffff", zorder=8)
    _img_ax(ax, snap, "3 · PlaceMap + boundary flags\n"
                      "▲ t-jct ◆ vertex ✕ term · ticks=border_own")
    cs = " ".join(f"{k}={v}" for k, v in counts.items())
    # [Build Z6] wrap the flag list: a long single line overflowed
    # the panel banner (cat5 Panel 3 flags>0.5).
    _cs = "\n".join(textwrap.wrap(f"flags>{TH}: {cs}", width=52))
    _text_box(ax, 0.02, 0.98, info + "\n" + _cs, size=7.5)


def p_boundary(ax, snap, static=None):
    pm = snap.get("pm")
    ax.set_facecolor("#0a0a0a")
    if not pm:
        _img_ax(ax, snap, "4 · BOUNDARY — (no map)", bg="#0a0a0a"); return
    ax.imshow((snap["image"].astype(float) * 0.18).astype(np.uint8))
    xy = pm["anchors"]
    bnd = (snap.get("geoms") or {}).get("BOUNDARY") or {}
    for kind, col in (("contour_collinear", "#9db8d2"),
                      ("contour_cocircular", "#6fa8dc"),
                      ("amodal_link", "#ff9f43"),
                      ("border_ownership", "#ffd166")):
        if kind in (bnd.get("edges") or {}):
            ai, bi, w = bnd["edges"][kind]
            _seg_lines(ax, xy[ai], xy[bi], col, lw=0.8,
                       alpha=0.55, zorder=3)
    s = pm["b_strength"]
    ax.scatter(xy[:, 0], xy[:, 1], s=15 + 160 * np.clip(s / max(np.percentile(s, 95), 1e-9), 0, 1),
               c="#ffffff", alpha=0.5, edgecolors="none", zorder=4)
    counts = bnd.get("counts") or {}
    shown = {k: len(v[0]) for k, v in (bnd.get("edges") or {}).items()}
    _img_ax(ax, snap, "4 · BOUNDARY\ncontour/amodal/ownership + strength", bg="#0a0a0a")
    # [Build Z6] abbreviated + wrapped: the raw dict repr overflowed
    # the banner (cat5/cat1 BOUNDARY panel).
    _abr = {"contour_collinear": "coll", "contour_cocircular": "cocirc",
            "amodal_link": "amodal", "border_ownership": "bordown"}
    _shown = " ".join(f"{_abr.get(k, k)}={v}" for k, v in shown.items())
    _shown = "\n".join(textwrap.wrap("shown " + _shown, width=52))
    _text_box(ax, 0.02, 0.98,
              f"b[16] mean={s.mean():.3f} max={s.max():.3f} dim={pm['b_dim']}\n"
              + _fmt_counts(counts, ["contour_collinear","contour_cocircular",
                                    "amodal_link","border_ownership"],
                            bnd.get("n_total"))
              + "\n" + _shown, size=7)


def p_colour(ax, snap, static=None):
    pm = snap.get("pm")
    if not pm:
        _img_ax(ax, snap, "4 · COLOUR — (no map)", bg="#0a0a0a"); return
    xy = pm["anchors"]; col = pm["colour"]
    h, w = snap["shape"]; img = snap["image"]
    gx = np.clip(xy[:, 0].astype(int), 0, w - 1); gy = np.clip(xy[:, 1].astype(int), 0, h - 1)
    lum = img[gy, gx].astype(float).mean(axis=1) / 255.0 * 100.0
    rgb_i = lab_to_rgb01(lum, col[:, 0], col[:, 1])
    rgb_o = lab_to_rgb01(lum, col[:, 2], col[:, 3])
    ok = col[:, 7] <= 0.5
    geoms = snap.get("geoms") or {}
    ce = (geoms.get("COLOUR") or {}).get("edges") or {}
    if "colour_smooth" in ce:
        ai, bi, wt = ce["colour_smooth"]
        _seg_lines(ax, xy[ai], xy[bi], "#3d5a73", lw=0.6, alpha=0.5, zorder=2)
    if "contrast_step" in ce:
        ai, bi, wt = ce["contrast_step"]
        _seg_lines(ax, xy[ai], xy[bi], "#ff6b6b", lw=1.4, alpha=0.9, zorder=3)
    if ok.any():
        ax.scatter(xy[ok, 0], xy[ok, 1], s=55, c=rgb_o[ok], edgecolors="#000", linewidths=0.4, zorder=4)
        ax.scatter(xy[ok, 0], xy[ok, 1], s=22, c=rgb_i[ok], edgecolors="#fff", linewidths=0.5, zorder=5)
    if (~ok).any():
        ax.scatter(xy[~ok, 0], xy[~ok, 1], s=55, marker="s", facecolors="none",
                   edgecolors="#777777", linewidths=1.0, zorder=5)
        ax.scatter(xy[~ok, 0], xy[~ok, 1], s=30, marker="x", c="#777777", zorder=6)
    counts = (geoms.get("COLOUR") or {}).get("counts") or {}
    _img_ax(ax, snap, "4 · COLOUR (a*,b*→RGB approx)\ninner dot · outer ring · grey ✕=abstained", bg="#0a0a0a")
    _text_box(ax, 0.02, 0.98,
              f"valid={int(ok.sum())} abst={int((~ok).sum())} (c[7]>0.5)\n"
              f"c[6]={col[:,6].mean():.2f} " + _fmt_counts(
                  counts, ["colour_smooth","contrast_step","colour_continues"]), size=7)


def p_surface(ax, snap, static=None):
    pm = snap.get("pm")
    if not pm:
        _img_ax(ax, snap, "4 · SURFACE — (no map)", bg="#0a0a0a"); return
    xy = pm["anchors"]; surf = pm["surface"]
    geoms = snap.get("geoms") or {}
    fe = ((geoms.get("SURFACE") or {}).get("edges") or {})
    if surf.shape[1] >= 7:
        energy = surf[:, 0] + surf[:, 1] + surf[:, 2]
        hi = np.percentile(energy, 90) if len(energy) else 1.0
        inten = np.clip(energy / max(hi, 1e-9), 0.1, 1.0)
        phi = 0.5 * np.arctan2(surf[:, 5], surf[:, 4]) + pm["frame_angle"]
        ln = 3.0 + 11.0 * np.clip(surf[:, 6], 0, 1)
        dx, dy = np.cos(phi) * ln / 2, np.sin(phi) * ln / 2
        segs = np.stack([np.stack([xy[:, 0] - dx, xy[:, 1] - dy], axis=1),
                         np.stack([xy[:, 0] + dx, xy[:, 1] + dy], axis=1)], axis=1)
        cols = np.stack([inten, 1.0 - 0.5 * inten, 1.0 - inten], axis=1)
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.3, zorder=5))
    if "surface_fold" in fe:
        ai, bi, wt = fe["surface_fold"]
        _seg_lines(ax, xy[ai], xy[bi], "#ff9f43", lw=1.6, alpha=0.9, zorder=4)
    ax.scatter(xy[:, 0], xy[:, 1], s=8, c="#ffffff", alpha=0.6, zorder=6)
    counts = (geoms.get("SURFACE") or {}).get("counts") or {}
    _img_ax(ax, snap, "4 · SURFACE\nsticks len=s[6] colour=DoG · orange=fold", bg="#0a0a0a")
    _text_box(ax, 0.02, 0.98,
              f"s[6]={surf[:,6].mean():.2f} DoG={surf[:,:3].mean():.3f}\n"
              + _fmt_counts(counts, ["surface_fold","texture_boundary",
                                     "fold_step","texture_consistent",
                                     "shading_continuity"]), size=7)


def p_structure(ax, snap, static=None):
    pm = snap.get("pm")
    if not pm:
        _img_ax(ax, snap, "4 · STRUCTURE — (no map)", bg="#0a0a0a"); return
    xy = pm["anchors"]
    geoms = snap.get("geoms") or {}
    se = (geoms.get("STRUCTURE") or {}).get("edges") or {}
    for kind, col, lw in (("part_offset", "#54627a", 0.6),
                          ("containment", "#c792ff", 1.2),
                          ("bilateral_symmetry", "#4dd0e1", 1.5)):
        if kind in se:
            ai, bi, wt = se[kind]
            _seg_lines(ax, xy[ai], xy[bi], col, lw=lw, alpha=0.65, zorder=3)
    nrm = pm["struct_norm"]
    ax.scatter(xy[:, 0], xy[:, 1], s=20 + 120 * nrm / max(nrm.max(), 1e-9),
               c=nrm, cmap="viridis", alpha=0.9, edgecolors="#000", linewidths=0.3, zorder=5)
    counts = (geoms.get("STRUCTURE") or {}).get("counts") or {}
    _img_ax(ax, snap, "4 · STRUCTURE\ndot size=‖structure‖ readout", bg="#0a0a0a")
    _text_box(ax, 0.02, 0.98,
              f"norm={nrm.mean():.3f}/{nrm.max():.3f}\n"
              + _fmt_counts(counts, ["bilateral_symmetry","containment",
                                     "part_offset","radial_layout","adjacency"]), size=7)


def p_motion(ax, snap, static=None):
    pm = snap.get("pm")
    ax.imshow((snap["image"].astype(float) * 0.5).astype(np.uint8))
    if not pm:
        _img_ax(ax, snap, "5 · Motion / common-fate / ordinal — (no map)")
        return
    xy = pm["anchors"]
    sc = snap.get("scene")
    src_note = ""
    if sc and len(sc["resid_idx"]):
        ri, rv, rc = sc["resid_idx"], sc["resid_v"], sc["resid_conf"]
        ax.quiver(xy[ri, 0], xy[ri, 1], rv[:, 0] * 2, rv[:, 1] * 2,
                  rc, cmap="viridis", scale=1, scale_units="xy", width=0.005,
                  alpha=0.95, zorder=6)
        src_note = f"residual flow (dorsal scene, x2) n={len(ri)}"
    else:
        cur, prev, bg = snap["cur"], snap["prev"], snap["bg"]
        if len(cur) and (~bg).any():
            d = (cur - prev)[~bg]
            step = max(1, len(d) // 300)
            ax.quiver(cur[~bg][::step, 0], cur[~bg][::step, 1],
                      d[::step, 0] * 2, d[::step, 1] * 2, color="#ffb84d",
                      scale=1, scale_units="xy", width=0.005, alpha=0.8, zorder=6)
            src_note = "raw fg displacement (no dorsal scene)"
    if sc:
        for ci, comp in enumerate(sc["components"]):
            c = COMP_COLORS[ci % len(COMP_COLORS)]
            if comp["idx"]:
                _hull_coherent(ax, xy[comp["idx"]], pm.get("support"), c,
                               alpha=0.22)
            vx, vy = comp["velocity"]
            ax.annotate("", xy=(comp["centroid"][0] + vx * 3,
                                comp["centroid"][1] + vy * 3),
                        xytext=comp["centroid"],
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6),
                        zorder=7)
        for kind, col, ls in (("motion_opposition", "#ffb84d", (0, (4, 2))),
                              ("looming_pair", "#ff4dff", (0, (1, 1.5))),
                              ("common_fate", "#7dff6a", "solid")):
            if kind in sc["edges"]:
                ai, bi, wt = sc["edges"][kind]
                _seg_lines(ax, xy[ai], xy[bi], col, lw=1.3, alpha=0.8,
                           style=ls, zorder=5)
        gm = sc["global"]
        src_note += (f" | global t=({gm['translation'][0]:.1f},"
                     f"{gm['translation'][1]:.1f}) exp={gm['expansion']:.3f} "
                     f"spin={gm['spin']:.3f}")
    conflicts, ncand = _ordinal_arrows(ax, xy, snap["idx_of"], snap)
    # common-fate weights (current-view only)
    for c in snap.get("cues") or ():
        if c["source"] == "common_fate" and len(c["pw_idx"]):
            ax.scatter(xy[c["pw_idx"], 0], xy[c["pw_idx"], 1],
                       s=30 + 300 * np.clip(c["pw_w"], 0, 1), c=c["pw_w"],
                       cmap="autumn", alpha=0.55, edgecolors="#fff",
                       linewidths=0.3, zorder=4)
    _img_ax(ax, snap, "5 · Motion / common-fate / ordinal\n"
                      "hulls+velocity · fused=white cue=colour ✕=conflict")
    ec = (sc or {}).get("edge_counts") or {}
    _text_box(ax, 0.02, 0.98,
              f"{src_note}\n"
              + _fmt_counts(ec, ["motion_opposition","looming_pair",
                                 "common_fate","spatial_anchor"])
              + f"\ncue_edges={ncand} fused={len(snap.get('ordinal_pairs') or ())} "
                f"conflicts={conflicts}", size=7)


def p_rigidity(ax, snap, static=None):
    ax.imshow((snap["image"].astype(float) * 0.55).astype(np.uint8))
    rig = snap.get("rigidity") or {}
    verdict = rig.get("verdict", "?")
    tint = {"rigid": "#2eff8f", "non_rigid": "#ff4d6d"}.get(verdict, "#999999")
    ref, pos = snap.get("ref2d") or {}, snap.get("positions") or {}
    pmap = {t: i for i, t in enumerate(pos.get("tids", ()))}
    common = [t for t in ref.get("tids", ()) if t in pmap]
    step = max(1, len(common) // 500)
    shown = common[::step]
    if shown:
        rmap = {t: i for i, t in enumerate(ref["tids"])}
        ra = ref["xy"][[rmap[t] for t in shown]]
        cb = pos["xy"][[pmap[t] for t in shown]]
        _seg_lines(ax, ra, cb, tint, lw=0.7, alpha=0.5, zorder=3)
    labels = rig.get("labels") or []
    if labels and len(pos.get("tids", ())):
        for lab, c in ((0, "#4db8ff"), (1, "#ffb84d")):
            pts = np.array([pos["xy"][pmap[t]] for t, v in labels
                            if v == lab and t in pmap]).reshape(-1, 2)
            if len(pts):
                if rig.get("split_ready"):
                    _sup = (snap.get("pm") or {}).get("support")
                    _hull_coherent(ax, pts, _sup, c, alpha=0.20)
                ax.scatter(pts[:, 0], pts[:, 1], s=26, c=c, alpha=0.95,
                           edgecolors="k", linewidths=0.4, zorder=6)
        if rig.get("split_ready") and len(labels) >= 2:
            c0 = np.array([pos["xy"][pmap[t]] for t, v in labels
                           if v == 0 and t in pmap]).reshape(-1, 2)
            c1 = np.array([pos["xy"][pmap[t]] for t, v in labels
                           if v == 1 and t in pmap]).reshape(-1, 2)
            if len(c0) and len(c1):
                m0, m1 = c0.mean(0), c1.mean(0)
                mid = (m0 + m1) / 2
                d = m1 - m0; d = d / max(np.linalg.norm(d), 1e-9)
                perp = np.array([-d[1], d[0]])
                ax.plot([mid[0] - perp[0] * 90, mid[0] + perp[0] * 90],
                        [mid[1] - perp[1] * 90, mid[1] + perp[1] * 90],
                        color="#ffffff", lw=2, ls="--", zorder=8)
    bel = snap.get("belief") or {}
    if bel.get("bbox"):
        x0, y0, x1, y1 = bel["bbox"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               edgecolor="#ff4dff", lw=2, zorder=9))
        if len(bel.get("points", ())):
            ax.scatter(bel["points"][:, 0], bel["points"][:, 1], s=22,
                       c="#ff4dff", marker="D", zorder=9)
    _img_ax(ax, snap, f"6 · Rigidity2D ({verdict})\nref→cur lines · split seam · belief")
    _text_box(ax, 0.02, 0.98,
              f"motion={rig.get('motion_px',0):.1f}px ref_age={ref.get('age')}\n"
              f"ref_n={len(ref.get('tids',()))} shown={len(shown)} labels={len(labels)}\n"
              f"split={rig.get('split_ready')} parts2d={snap.get('parts2d')}\n"
              f"belief={bel.get('active')}@{bel.get('confidence',0):.2f} {bel.get('source')}",
              size=7.5)


def p_text(ax, snap, static=None):
    ax.set_facecolor("#0d0d0d")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#444444")
    ax.set_title("cue abstentions (live, every cue)", color="#e8e8e8",
                 fontsize=10, loc="left")
    body = "\n".join(_abstain_lines(snap))
    att = snap.get("attention")
    if att:
        def _fmt(v):
            return "  ·" if v is None else f"{v:.2f}"
        cues = att.get("cues") or {}
        head = (f"attention: {att['action']} kf={att['kf_count']} "
                f"best={att['best_kf']} matched={att['n_matched']}\n"
                f"  med={_fmt(att['median'])} "
                f"mean={_fmt(att['combined'])} "
                + " ".join(f"{k[:4]}={_fmt(cues.get(k))}" for k in
                           ("COLOUR", "SURFACE", "BOUNDARY",
                            "STRUCTURE", "COVERAGE"))
                + f"\n  reason={att['reason']}\n")
        body = head + body
    ax.text(0.03, 0.96, body, transform=ax.transAxes, fontsize=7.2,
            color="#dddddd", va="top", ha="left", family="monospace")
    # confidence bar (belief)
    bel = snap.get("belief") or {}
    conf = bel.get("confidence", 0.0)
    ax.add_patch(Rectangle((0.03, 0.02), 0.94, 0.05, transform=ax.transAxes,
                           facecolor="#222222", edgecolor="#555555",
                           clip_on=False))
    ax.add_patch(Rectangle((0.03, 0.02), 0.94 * min(conf, 1.0), 0.05,
                           transform=ax.transAxes,
                           facecolor="#ff4dff" if bel.get("active") else "#666666",
                           edgecolor="none", clip_on=False))
    ax.plot([0.03 + 0.94 * 0.6] * 2, [0.015, 0.075], transform=ax.transAxes,
            color="#ffffff", lw=1.2, clip_on=False)
    ax.text(0.03, 0.085, f"belief confidence={conf:.2f} (white tick=0.6 gate)",
            transform=ax.transAxes, fontsize=7, color="#bbbbbb", va="bottom")


PANEL_FUNCS = [("real", p_real_l0), ("pure", p_pure),
               ("placemap", p_placemap), ("boundary", p_boundary),
               ("colour", p_colour), ("surface", p_surface),
               ("structure", p_structure), ("motion", p_motion),
               ("rigidity", p_rigidity), ("text", p_text)]


def _draw_one(ax, fn, snap, static):
    try:
        fn(ax, snap, static)
    except Exception:
        ax.clear()
        h, w = snap["shape"]
        ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_aspect("equal")
        ax.text(0.5, 0.5, "PANEL ERROR\n" + traceback.format_exc()[-600:],
                transform=ax.transAxes, color="#ff8888", ha="center",
                va="center", fontsize=7, family="monospace")


def _lens_cmap(key):
    if "mask" in key:
        return "gray"
    if "_col_" in key:
        return "plasma"
    if "_lum_" in key:
        return "gray"
    return "inferno"


def render_full(snap, static, tag, out_path):
    """Aspect-true portrait layout: fig 19x30in @105dpi.

    R1: Real+L0 | Pure Memory | PlaceMap | ImageGraph(enrollment)
    R2: DenseField lenses (6x2 thumbs, shapes labeled)
    R3: BOUNDARY | COLOUR | SURFACE | STRUCTURE
    R4: Motion/ordinal | Rigidity | abstain text (wide)
    """
    fig = plt.figure(figsize=(19, 30), dpi=105)
    fig.patch.set_facecolor("#0d0d0d")
    gs = fig.add_gridspec(4, 4, height_ratios=[8.2, 3.6, 8.2, 8.6],
                          hspace=0.38, wspace=0.07,
                          left=0.025, right=0.99, top=0.955, bottom=0.015)
    ego = snap.get("ego") or {}
    rig = snap.get("rigidity") or {}
    bel = snap.get("belief") or {}
    fig.suptitle(
        f"MEMORY X-RAY · {tag} t={snap['t']} (strided) · ego={ego.get('regime')} "
        f"({ego.get('abstain')}) · tracked={snap['tracked']} · "
        f"fused={len(snap.get('ordinal_pairs') or ())} · rigidity={rig.get('verdict')} "
        f"split={rig.get('split_ready')} · belief={bel.get('active')}@{bel.get('confidence',0):.2f}",
        color="#ffffff", fontsize=14, y=0.99)
    fn = dict(PANEL_FUNCS)
    ax1 = fig.add_subplot(gs[0, 0]); _draw_one(ax1, fn["real"], snap, static)
    ax2 = fig.add_subplot(gs[0, 1]); _draw_one(ax2, fn["pure"], snap, static)
    ax3 = fig.add_subplot(gs[0, 2]); _draw_one(ax3, fn["placemap"], snap, static)
    # ImageGraph (enrollment frame0 image + nodes; edges as stored)
    axg = fig.add_subplot(gs[0, 3])
    try:
        im0 = static["frame0_image"]
        axg.imshow(im0)
        xy = static["graph_xy"]
        if len(xy):
            lens = static["graph_lens"]
            uniq = sorted(set(lens))
            cmap = plt.get_cmap("tab10")
            for li, ln in enumerate(uniq[:12]):
                m = np.array([x == ln for x in lens])
                if m.any():
                    axg.scatter(xy[m, 0], xy[m, 1], s=4, alpha=0.8,
                                color=cmap(li % 10), label=f"{ln}x{int(m.sum())}",
                                zorder=4)
            h0, w0 = im0.shape[:2]
            axg.set_xlim(0, w0); axg.set_ylim(h0, 0); axg.set_aspect("equal")
            axg.set_xticks([]); axg.set_yticks([])
            for sp in axg.spines.values():
                sp.set_color("#444444")
            axg.legend(fontsize=7, loc="lower left", facecolor="#000000",
                       labelcolor="#dddddd", framealpha=0.75)
        axg.set_title(f"2b · ImageGraph @ enrollment\n"
                      f"edges={len(static['graph_edges'])} nodes={static['graph_n_nodes']} "
                      f"anchors={len(xy)}", color="#e8e8e8", fontsize=10, loc="left")
        _text_box(axg, 0.02, 0.98,
                  f"t_jct={len(static['t_junctions'])} vertex={len(static['vertex_junctions'])}\n"
                  + "\n".join(f"{k}:{sum(v.values())}" for k, v in
                              list(static["det_counts"].items())[:3]), size=7.5)
    except Exception:
        axg.text(0.5, 0.5, "graph panel error\n" + traceback.format_exc()[-400:],
                 transform=axg.transAxes, color="#ff8888", ha="center",
                 fontsize=7, family="monospace")
    # Row 2: lenses with dedicated title strip
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    lens_outer = GridSpecFromSubplotSpec(2, 1, gs[1, 0:4],
                                         height_ratios=[0.55, 3.2], hspace=0.05)
    axt = fig.add_subplot(lens_outer[0, 0]); axt.axis("off")
    axt.text(0.0, 0.95, "2 · Front-end lenses — DenseField.maps @ enrollment view0 "
                        "(6x2 thumbs, aspect-squeezed; tracked rebuilds: zero-Gabor, dense empty)",
             transform=axt.transAxes, color="#e8e8e8", fontsize=11, va="top")
    keys = sorted(static["maps"].keys())
    if keys:
        n = len(keys); ncol = 6; nrow = int(np.ceil(n / ncol))
        inner = GridSpecFromSubplotSpec(nrow, ncol, lens_outer[1, 0],
                                        hspace=0.85, wspace=0.3)
        for i, k in enumerate(keys):
            a = np.asarray(static["maps"][k], float)
            m_ax = fig.add_subplot(inner[i // ncol, i % ncol])
            if a.dtype == bool:
                m_ax.imshow(a, cmap="gray", vmin=0, vmax=1, aspect="auto")
            else:
                lo, hi = np.nanpercentile(a, [2, 98])
                im = m_ax.imshow(np.clip(a, lo, hi), cmap=_lens_cmap(k),
                                 aspect="auto")
                try:
                    fig.colorbar(im, ax=m_ax, fraction=0.045, pad=0.02)
                except Exception:
                    pass
            m_ax.set_title(f"{k} {a.shape} [{np.nanmin(a):.2g},{np.nanmax(a):.2g}]",
                           fontsize=7.5, color="#cccccc")
            m_ax.set_xticks([]); m_ax.set_yticks([])
        for i in range(n, nrow * ncol):
            ax_ = fig.add_subplot(inner[i // ncol, i % ncol]); ax_.axis("off")
    else:
        fig.text(0.05, 0.62, "DenseField.maps EMPTY (inspected dynamically)",
                 color="#ff8888", fontsize=12)
    # Row 3: four channels
    for ci, name in enumerate(("boundary", "colour", "surface", "structure")):
        axx = fig.add_subplot(gs[2, ci]); _draw_one(axx, fn[name], snap, static)
    # Row 4: motion | rigidity | text(wide)
    ax8 = fig.add_subplot(gs[3, 0]); _draw_one(ax8, fn["motion"], snap, static)
    ax9 = fig.add_subplot(gs[3, 1]); _draw_one(ax9, fn["rigidity"], snap, static)
    ax10 = fig.add_subplot(gs[3, 2:4]); _draw_one(ax10, fn["text"], snap, static)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_compare(snap, out_path, tag=""):
    fig, axes = plt.subplots(1, 2, figsize=(11, 9.8), dpi=150)
    fig.patch.set_facecolor("#0d0d0d")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.88, bottom=0.04, wspace=0.08)
    ax = axes[0]
    ax.imshow(snap["image"])
    h, w = snap["shape"]
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("REAL FRAME (photo)", color="#ffffff", fontsize=13, pad=10)
    ax2 = axes[1]
    _draw_pure_memory(ax2, snap)
    ax2.set_xlim(0, w); ax2.set_ylim(h, 0); ax2.set_aspect("equal")
    ax2.set_xticks([]); ax2.set_yticks([])
    ego = (snap.get("ego") or {}).get("regime", "?")
    ax2.set_title(f"PURE MEMORY (no photo) · ego={ego}",
                  color="#ffffff", fontsize=13, pad=10)
    for a in axes:
        for sp in a.spines.values():
            sp.set_color("#444444")
    fig.suptitle(f"{tag} t={snap['t']}: real world  vs  Percept6 world",
                 color="#ffffff", fontsize=14, y=0.97)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_compact_frame(fig, axes, snap, static, tag):
    """1x4 portrait row: Real+L0 | Pure | Motion | Rigidity (+ bottom text strip)."""
    for ax in axes:
        ax.clear()
    short = ["real + L0 tracks/ego", "PURE MEMORY (no photo)",
             "motion / common-fate / ordinal", "rigidity2d / belief"]
    for ax, fn, ttl in zip(axes, (p_real_l0, p_pure, p_motion, p_rigidity),
                           short):
        _draw_one(ax, fn, snap, static)
        ax.set_title(ttl, color="#e8e8e8", fontsize=11, loc="left", pad=8)
    ego = (snap.get("ego") or {}).get("regime", "?")
    bel = snap.get("belief") or {}
    fig.suptitle(f"{tag} t={snap['t']}  ego={ego}  "
                 f"fused={len(snap.get('ordinal_pairs') or ())}  "
                 f"split={(snap.get('rigidity') or {}).get('split_ready')}  "
                 f"belief={bel.get('active')}@{bel.get('confidence',0):.2f}",
                 color="#ffffff", fontsize=13, y=0.985)
    strip = "  ·  ".join(_abstain_lines(snap)[:5])
    old = getattr(fig, "_xray_strip", None)
    if old is not None:
        try:
            old.remove()
        except Exception:
            pass
    fig._xray_strip = fig.text(0.01, 0.015, strip[:230], fontsize=8,
                               color="#cccccc", family="monospace",
                               va="bottom")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    return buf



# ------------------------------------------------------------- Z4 metrics
def compute_metrics(snap):
    """Unsupervised per-frame diagnostics (no GT): place concentration,
    belief bbox area, cf component sizes/spans, ordinal edge lengths."""
    h, w = snap["shape"]
    diag = float(np.hypot(w, h))
    pm = snap.get("pm")
    out = {"t": snap["t"], "n_places": 0, "place_fg_frac": None,
           "place_in_bbox_frac": None, "anchor_spread_frac": None,
           "fw_mean_in": None, "fw_mean_out": None, "fw_mass_share_in": None,
           "belief_bbox_area_frac": None,
           "cf_n_components": 0, "cf_component_median_size": None,
           "cf_component_max_span_frac": None, "cf_small_components": 0,
           "ordinal_median_len_frac": None, "ordinal_n": 0,
           "ref2d_n": len((snap.get("ref2d") or {}).get("tids", ()))}
    if pm:
        xy = pm["anchors"]; fw = np.asarray(pm["fw"], float)
        out["n_places"] = int(len(xy))
        if len(xy) >= 4:
            _axy = np.asarray(xy, float).reshape(-1, 2)
            _amed = np.median(_axy, axis=0)
            _ar = np.linalg.norm(_axy - _amed, axis=1)
            out["anchor_spread_frac"] = float(
                np.percentile(_ar, 90) / diag)
        fg_idx = None
        for c in snap.get("cues") or ():
            if c["source"] == "common_fate" and len(c.get("pw_idx", ())):
                fg_idx = np.array([i for i, ww in zip(c["pw_idx"], c["pw_w"])
                                   if ww >= 0.5], int)
                break
        if fg_idx is None or len(fg_idx) == 0:
            out["place_fg_frac"] = 0.0
        else:
            m = np.zeros(len(xy), bool); m[fg_idx] = True
            out["place_fg_frac"] = float(m.mean())
            out["fw_mean_in"] = float(fw[m].mean()) if m.any() else None
            out["fw_mean_out"] = float(fw[~m].mean()) if (~m).any() else None
            tot = float(fw.sum())
            out["fw_mass_share_in"] = float(fw[m].sum() / tot) if tot > 0 else None
    bel = snap.get("belief") or {}
    if bel.get("bbox"):
        x0, y0, x1, y1 = bel["bbox"]
        out["belief_bbox_area_frac"] = float(
            max(x1 - x0, 0) * max(y1 - y0, 0) / float(w * h))
        if pm is not None:
            _xy = np.asarray(pm["anchors"], float).reshape(-1, 2)
            if len(_xy):
                _in = ((_xy[:, 0] >= x0) & (_xy[:, 0] <= x1)
                       & (_xy[:, 1] >= y0) & (_xy[:, 1] <= y1))
                out["place_in_bbox_frac"] = float(_in.mean())
    sc = snap.get("scene")
    if sc and sc.get("components"):
        sizes = [len(c["idx"]) for c in sc["components"]]
        out["cf_n_components"] = int(len(sizes))
        out["cf_component_median_size"] = float(np.median(sizes))
        out["cf_small_components"] = int(sum(1 for v in sizes if v <= 3))
        spans = []
        for c in sc["components"]:
            b = c["bounds"]
            spans.append(float(np.hypot(b[2] - b[0], b[3] - b[1])) / diag)
        out["cf_component_max_span_frac"] = float(max(spans)) if spans else None
    idx_of = snap.get("idx_of") or {}
    pairs = snap.get("ordinal_pairs") or ()
    out["ordinal_n"] = int(len(pairs))
    if pm and pairs:
        xy = pm["anchors"]
        lens = [float(np.linalg.norm(xy[idx_of[a]] - xy[idx_of[b]])) / diag
                for a, b in pairs if a in idx_of and b in idx_of]
        if lens:
            out["ordinal_median_len_frac"] = float(np.median(lens))
    return out


def aggregate_metrics(rows):
    def med(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.median(vals)) if vals else None
    def mx(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(max(vals)) if vals else None
    act = [r for r in rows if (r.get("belief_bbox_area_frac") or 0) > 0]
    return {"frames": len(rows),
            "place_fg_frac_med": med("place_fg_frac"),
            "place_in_bbox_frac_med": med("place_in_bbox_frac"),
            "anchor_spread_frac_med": med("anchor_spread_frac"),
            "fw_mean_in_med": med("fw_mean_in"),
            "fw_mean_out_med": med("fw_mean_out"),
            "fw_mass_share_in_med": med("fw_mass_share_in"),
            "belief_bbox_area_frac_med_active": med(
                "belief_bbox_area_frac") if act else None,
            "belief_bbox_area_frac_max_active": mx(
                "belief_bbox_area_frac") if act else None,
            "belief_active_frames": len(act),
            "cf_component_median_size_med": med("cf_component_median_size"),
            "cf_component_max_span_frac_med": med("cf_component_max_span_frac"),
            "cf_small_components_med": med("cf_small_components"),
            "ordinal_median_len_frac_med": med("ordinal_median_len_frac"),
            "ordinal_median_len_frac_max": mx("ordinal_median_len_frac")}

# -------------------------------------------------------------- selection
def _cf_cue(snap):
    for c in snap.get("cues") or ():
        if c["source"] == "common_fate":
            return c
    return None


def _cf_score(snap):
    c = _cf_cue(snap)
    if c is None:
        return (0, 0.0, 0)
    return (1 if c["observable"] else 0, c["confidence"],
            int((c["pw_w"] > 0.5).sum()) if len(c["pw_w"]) else 0)


def _fused_score(snap):
    return (len(snap.get("ordinal_pairs") or ()),
            float(sum(v for _a, _b, v in snap.get("ordinal_conf") or ())))


def select_keys(snaps):
    keys = {}
    ok = [s for s in snaps if not s.get("crash")]
    # first tracked
    for s in ok:
        if s["tracked"]:
            keys["first_tracked"] = (s["t"], f"first tracked_map frame (places="
                                     f"{len((s.get('pm') or {}).get('anchors', []))})")
            break
    # peak common fate
    if ok:
        best = max(ok, key=lambda s: (_cf_score(s), -s["t"]))
        keys["peak_common_fate"] = (best["t"],
                                    f"cf observable={_cf_cue(best)['observable'] if _cf_cue(best) else '?'} "
                                    f"conf={_cf_score(best)[1]:.3f} strong_weights={_cf_score(best)[2]}")
    # split_ready (first)
    for s in ok:
        if (s.get("rigidity") or {}).get("split_ready"):
            keys["split_ready"] = (s["t"], "first split_ready frame")
            break
    # peak fused
    if ok:
        best = max(ok, key=lambda s: (_fused_score(s), -s["t"]))
        keys["peak_fused_ordinal"] = (best["t"], f"fused pairs={_fused_score(best)[0]} "
                                                 f"conf_sum={_fused_score(best)[1]:.2f}")
    # belief transition: first active->inactive, else first active, else max conf
    prev = False
    chosen = None
    for s in ok:
        act = bool((s.get("belief") or {}).get("active"))
        if prev and not act:
            chosen = (s["t"], "first active->inactive decay transition")
            break
        prev = act
    if chosen is None:
        for s in ok:
            if (s.get("belief") or {}).get("active"):
                chosen = (s["t"], "first belief-active frame (no decay transition in run)")
                break
    if chosen is None and ok:
        best = max(ok, key=lambda s: ((s.get("belief") or {}).get("confidence", 0), -s["t"]))
        chosen = (best["t"], "belief never active; max-confidence frame (fallback)")
    if chosen:
        keys["belief_transition"] = chosen
    # UNOBSERVABLE ego (prefer with PlaceMap, most places)
    unobs = [s for s in ok if (s.get("ego") or {}).get("regime") == "UNOBSERVABLE"]
    if unobs:
        withpm = [s for s in unobs if s.get("pm")]
        pool = withpm or unobs
        best = max(pool, key=lambda s: (len((s.get("pm") or {}).get("anchors", [])), -s["t"]))
        keys["ego_unobservable"] = (best["t"],
                                    f"UNOBSERVABLE ({(best.get('ego') or {}).get('abstain')}), "
                                    f"places={len((best.get('pm') or {}).get('anchors', []))}")
    return keys


def choose_window(snaps, W, forced_start=None):
    ok_idx = [i for i, s in enumerate(snaps) if not s.get("crash")]
    if not ok_idx:
        return (0, 0)
    if forced_start is not None:
        start = int(np.clip(forced_start, 0, max(len(snaps) - 1, 0)))
        return (start, min(len(snaps), start + max(W, 1)))
    def act(s):
        return (10.0 * bool((s.get("rigidity") or {}).get("split_ready"))
                + 2.0 * _cf_score(s)[0] + 0.3 * len(s.get("ordinal_pairs") or ())
                + 1.0 * bool((s.get("belief") or {}).get("active")))
    scores = np.array([act(s) for s in snaps])
    W = max(1, min(W, len(snaps)))
    csum = np.concatenate([[0], np.cumsum(scores)])
    sums = csum[W:] - csum[:-W] if len(snaps) >= W else np.array([0.0])
    best_i = int(np.argmax(sums)) if len(sums) else 0
    return (best_i, best_i + W)


# ------------------------------------------------------------------- main
def load_video(path, width, max_frames, stride):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    frames, idx, total = [], 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        total += 1
        if idx % stride == 0:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            h, w = fr.shape[:2]
            nh = max(1, round(h * width / w))
            frames.append(cv2.resize(fr, (width, nh),
                                     interpolation=cv2.INTER_AREA))
            if max_frames and len(frames) >= max_frames:
                break
        idx += 1
    cap.release()
    return frames, total


def write_video(frames_rgb, out_path, fps):
    """Try mp4v; validate by reopening; GIF fallback via PIL. Returns (path, kind)."""
    out_path = Path(out_path)
    if out_path.suffix.lower() == ".gif":
        gif_path = out_path
    else:
        gif_path = out_path.with_suffix(".gif")
        h, w = frames_rgb[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        ok_write = vw.isOpened()
        if ok_write:
            for f in frames_rgb:
                vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        if ok_write and out_path.exists() and out_path.stat().st_size > 10000:
            cap = cv2.VideoCapture(str(out_path))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
            if n >= max(1, len(frames_rgb) // 2):
                if out_path.stat().st_size <= 8_000_000:
                    return str(out_path), "mp4"
                small = [cv2.resize(f, (int(f.shape[1] * 0.75),
                                        int(f.shape[0] * 0.75)),
                                    interpolation=cv2.INTER_AREA)
                         for f in frames_rgb]
                vw2 = cv2.VideoWriter(str(out_path), fourcc, fps,
                                      (small[0].shape[1], small[0].shape[0]))
                if vw2.isOpened():
                    for f in small:
                        vw2.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                vw2.release()
                return str(out_path), "mp4-downscaled-75pct"
    # GIF fallback (downscaled, <=800px wide)
    pil = []
    for f in frames_rgb:
        im = Image.fromarray(f)
        if im.width > 800:
            im = im.resize((800, round(im.height * 800 / im.width)))
        pil.append(im)
    if pil:
        pil[0].save(str(gif_path), save_all=True, append_images=pil[1:],
                    duration=int(1000 / max(fps, 1)), loop=0)
        return str(gif_path), "gif"
    return str(gif_path), "gif-empty"


def regen_index(out_dir):
    out_dir = Path(out_dir)
    files = sorted(p.name for p in out_dir.iterdir()
                   if p.suffix.lower() in (".png", ".mp4", ".gif", ".json", ".md"))
    def sz(n):
        b = (out_dir / n).stat().st_size
        return f"{b/1024:.0f} KB" if b < 1024 * 1024 else f"{b/1024/1024:.1f} MB"
    rows = "\n".join(
        f'<div class="f"><a href="{n}">{n}</a> <span>{sz(n)}</span></div>'
        for n in files if not n.endswith("compare.png") or True)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Percept6 Memory X-Ray</title><style>
body{{background:#111;color:#ddd;font-family:system-ui,sans-serif;margin:24px}}
a{{color:#7dd3fc}} .f{{margin:4px 0}} span{{color:#888;font-size:.85em}}
video{{max-width:100%;border:1px solid #444}} .v{{margin:16px 0}}
</style></head><body><h1>Percept6 — Memory X-Ray gallery</h1>
<p>Read-only inspector renders. Full X-ray PNGs show all panels; <b>*_compare_*.png</b>
is Real Frame | Pure Memory (no photo). Videos are animated compact X-rays.</p>
{rows}
<h2>Regenerate</h2><pre>.venv/bin/python scripts/inspect_memory.py --video cat1.mov --stride 2 --width 128 --out-dir docs/verification/xray
.venv/bin/python scripts/inspect_memory.py --video cat5.mov --stride 2 --width 128 --out-dir docs/verification/xray</pre>
</body></html>"""
    (out_dir / "index.html").write_text(html)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="docs/verification/xray")
    ap.add_argument("--mp4", default=None,
                    help="MP4/GIF output path (default: <out-dir>/<tag>_xray.mp4)")
    ap.add_argument("--mp4-frames", type=int, default=75,
                    help="contiguous strided frames in the animated window (0=skip)")
    ap.add_argument("--window-start", type=int, default=None,
                    help="force animation window start (strided frame index)")
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--key-frames", dest="key_frames", action="store_true",
                    default=True, help="render 6 key-frame X-rays (default)")
    ap.add_argument("--no-key-frames", dest="key_frames", action="store_false")
    ap.add_argument("--enable-z4", action="store_true",
                    help="enable Build-Z4 opt-in runner fixes (cf smoothing, "
                         "robust belief bbox, local ordinal edges, ref2d "
                         "population, motion-gated places)")
    ap.add_argument("--enable-z5", action="store_true",
                    help="enable Build-Z5 fixes on top of Z4 (implies --enable-z4): "
                         "pinned support, object-region persistence, additive "
                         "boundary cues, typed STRUCTURE, local COLOUR steps, "
                         "coverage-fill place pool")
    ap.add_argument("--only-frame", type=int, default=None,
                    help="render only this strided frame index as key 'only_frame'")
    args = ap.parse_args()

    tag = Path(args.video).stem
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    frames, total_read = load_video(args.video, args.width,
                                    args.max_frames, args.stride)
    if not frames:
        raise SystemExit(f"no frames decoded from {args.video}")
    print(f"[{tag}] decoded {len(frames)} strided frames (file total {total_read})",
          flush=True)
    tmp_root = tempfile.mkdtemp(prefix="xray_")
    _z5_enroll = {}  # [Commit G2/F29] coverage_fill kwarg removed (sole path)
    stored, view0 = PEV.enroll(frames, tag, tmp_root, **_z5_enroll)
    static = _extract_static(view0)
    print(f"[{tag}] dense maps: {sorted(static['maps'])}; graph nodes="
          f"{static['graph_n_nodes']} edges={len(static['graph_edges'])}", flush=True)
    # exact closed_loop_on setup (ex-pc_eval_cues_video.py)
    z4_kw = {}
    if args.enable_z4 or args.enable_z5:
        z4_kw = dict()
    # [Part 4] enable_z5_fixes removed: Z5 bundle is unconditional.
    runner = Stage1Runner(
        [stored], llr_profile=PEV.harness_profile(),
        enable_ego_gate=True, enable_rigidity_2d=True,
        allow_ordinal_depth_edges=True, enable_top_down_feedback=True,
        **z4_kw)
    evidence2d = Evidence(runner._score)
    runner.controller.ports.accumulate_2d = evidence2d
    tracker = PEV.LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays = [PEV._track_gray(f) for f in frames]
    tracks_by_t = [None] * len(frames)
    for t in range(1, len(frames)):
        tracks_by_t[t] = tracker.step(grays[t - 1], grays[t])

    snaps, crashes = [], 0
    t0 = time.time()
    for t, fr in enumerate(frames):
        if t == 0:
            ids, prev_xy = [], np.zeros((0, 2))
            cur_xy = np.zeros((0, 2)); bg_mask = np.zeros(0, bool)
            fg_ids = []; split_mode = "init"
        else:
            ids, prev_xy, cur_xy, ages = tracks_by_t[t]
            wh = (fr.shape[1], fr.shape[0])
            _bt, _bstd = PEV._border_textured(grays[t])
            if len(ids):
                bg_mask, split_mode = PEV.split_bg_fg(
                    prev_xy, cur_xy, ages, wh, bg_disp_px=1.0,
                    seed=args.seed + t, border_textured=_bt,
                    return_mode=True)
                # split_bg_fg may return bare mask if return_mode unsupported
                if isinstance(bg_mask, np.ndarray) and isinstance(split_mode, np.ndarray):
                    split_mode = ""
            else:
                bg_mask = np.zeros(0, bool); split_mode = "empty"
            fg_ids = [i for i, b in zip(ids, bg_mask) if not b]
            if isinstance(split_mode, str) and split_mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
        try:
            runner.step_frame(
                image=fr, prev_xy=prev_xy, cur_xy=cur_xy, bg_mask=bg_mask,
                tracked_ids=fg_ids, bg_tracked_ids=list(ids),
                view_id=f"tracked:{t}", object_id=tag,
                depths=None, prev_graph=view0.graph if t == 0 else None,
                fg_mask=None, R_cam_part=None, c_cam=None, ref_dist=None,
                part_id="part")
        except Exception as e:
            crashes += 1
            snap = {"t": t, "image": np.asarray(fr).copy(),
                    "shape": (int(fr.shape[0]), int(fr.shape[1])),
                    "ids": [], "prev": np.zeros((0, 2)),
                    "cur": np.zeros((0, 2)), "bg": np.zeros(0, bool),
                    "split_mode": str(split_mode),
                    "crash": f"{type(e).__name__}: {e}", "tracked": False,
                    "frame_log": {}, "ego": None, "pm": None, "geoms": {},
                    "idx_of": {}, "cues": [], "scene": None}
            snaps.append(snap)
            continue
        snaps.append(_extract_snap(runner, evidence2d, t, fr, ids,
                                   prev_xy, cur_xy, bg_mask, split_mode))
        if (t + 1) % 50 == 0 or t == len(frames) - 1:
            print(f"[{tag}] t={t} elapsed={time.time()-t0:.0f}s "
                  f"crashes={crashes}", flush=True)

    by_t = {s["t"]: s for s in snaps}
    keys = select_keys(snaps)
    if args.only_frame is not None:
        keys = {"only_frame": (int(args.only_frame), "explicit --only-frame")}
    manifest = []
    if args.key_frames:
        for label, (t, why) in keys.items():
            snap = by_t.get(t)
            if snap is None:
                continue
            full = out_dir / f"{tag}_xray_{label}_t{t:04d}.png"
            comp = out_dir / f"{tag}_compare_{label}_t{t:04d}.png"
            render_full(snap, static, f"{tag} t={t}", str(full))
            render_compare(snap, str(comp), tag=tag)
            manifest += [full.name, comp.name]
            print(f"[{tag}] key {label} t={t}: {why}", flush=True)
    video_path = None
    win = None
    if args.mp4_frames and args.mp4_frames > 0:
        win = choose_window(snaps, args.mp4_frames, args.window_start)
        wsnaps = [s for s in snaps[win[0]:win[1]] if not s.get("crash")] \
            or snaps[win[0]:win[1]]
        fig, axes = plt.subplots(1, 4, figsize=(17, 8.2), dpi=100)
        fig.patch.set_facecolor("#0d0d0d")
        fig.subplots_adjust(left=0.008, right=0.995, top=0.90, bottom=0.13,
                            wspace=0.04)
        frames_rgb = []
        for s in wsnaps:
            frames_rgb.append(render_compact_frame(fig, axes, s,
                                                   static, tag))
        plt.close(fig)
        mp4_out = Path(args.mp4) if args.mp4 else out_dir / f"{tag}_xray.mp4"
        video_path, kind = write_video(frames_rgb, str(mp4_out), args.fps)
        print(f"[{tag}] animation window t={win[0]}..{win[1]-1} "
              f"({len(wsnaps)} frames) -> {video_path} ({kind})", flush=True)

    metric_rows = [compute_metrics(s) for s in snaps]
    metrics_agg = aggregate_metrics(metric_rows)
    stats = {
        "z4_enabled": bool(args.enable_z4 or args.enable_z5),
        "z5_enabled": bool(args.enable_z5),
        "z4_metrics_agg": metrics_agg,
        "z4_metrics_per_frame": metric_rows,
        "runner_counters": {
            "ref2d_refreshes": int(getattr(runner, "ref2d_refreshes", 0)),
            "ref2d_grace_hits": int(getattr(runner, "ref2d_grace_hits", 0)),
            "top_down_decay_events": int(getattr(
                runner, "top_down_decay_events", 0)),
            "stage3_2d_matches": int(sum(
                1 for e in getattr(runner, "stage3_log", [])
                if isinstance(e, dict) and e.get("kind") == "stage3_2d")),
            "split_ready_frames": int(sum(
                1 for r in snaps
                if (r.get("rigidity") or {}).get("split_ready"))),
        },
        "video": str(args.video), "tag": tag, "stride": args.stride,
        "width": args.width, "frames_processed": len(frames),
        "frames_in_file_read": int(total_read),
        "seconds_run": round(time.time() - t0, 1), "crashes": crashes,
        "contract": "depths=None R_cam_part=None c_cam=None fg_mask=None; "
                    "closed_loop_on (ego gate + rigidity2d + ordinal edges "
                    "+ top-down + separate accumulate_2d)",
        "dense_map_keys": sorted(static["maps"].keys()),
        "dense_map_shapes": {k: list(np.asarray(v).shape)
                             for k, v in static["maps"].items()},
        "graph": {"n_nodes": static["graph_n_nodes"],
                  "n_anchors": len(static["graph_xy"]),
                  "n_edges": len(static["graph_edges"]),
                  "n_positions": static["graph_n_positions"]},
        "keys": {k: {"t": int(v[0]), "why": v[1]} for k, v in keys.items()},
        "animation_window": (None if win is None else
                             {"start": int(win[0]), "end_exclusive": int(win[1]),
                              "path": video_path}),
        "per_frame": [
            {"t": s["t"], "tracked": bool(s.get("tracked")),
             "ego": (s.get("ego") or {}).get("regime"),
             "ego_reason": (s.get("ego") or {}).get("abstain"),
             "n_places": len((s.get("pm") or {}).get("anchors", [])),
             "cf_observable": (_cf_cue(s) or {}).get("observable"),
             "cf_reason": (_cf_cue(s) or {}).get("abstain"),
             "fused": len(s.get("ordinal_pairs") or ()),
             "rigidity": (s.get("rigidity") or {}).get("verdict"),
             "split_ready": (s.get("rigidity") or {}).get("split_ready"),
             "belief_active": (s.get("belief") or {}).get("active"),
             "belief_conf": (s.get("belief") or {}).get("confidence"),
             "crash": s.get("crash")}
            for s in snaps],
        "files": manifest + ([Path(video_path).name] if video_path else []),
    }
    stats_path = out_dir / f"{tag}_xray_stats.json"
    stats_path.write_text(json.dumps(stats, indent=1, default=str))
    regen_index(out_dir)
    print(f"[{tag}] Z4 metrics agg: {json.dumps(metrics_agg, default=str)}",
          flush=True)
    print(json.dumps({"tag": tag, "frames": len(frames), "crashes": crashes,
                      "keys": {k: int(v[0]) for k, v in keys.items()},
                      "animation": video_path, "window": win,
                      "stats": str(stats_path)}, default=str), flush=True)


if __name__ == "__main__":
    main()

```

### `scripts/make_iou_masks.py:1-57`

```python
"""[Build Z9 Part 1] RETRACED cat figure masks (committed generator).
All 20 polygons redrawn against RGB frames (previous Z8a.1
polygons chopped dorsal backs / included perch-post-rug spikes
and missed heads; see docs/verification/xray_z9/findings.md).
Z8a.1 hand-drawn cat figure masks (committed generator).

Polygon vertices (native 128-wide trace coordinates) were read off
gridded frame tiles and refined against overlay renders (3 rounds).
cat1/cat5 masks are the TUNING set; cat3/white are REPORT-ONLY
(never used for thresholds).  Regenerate with: python
scripts/make_iou_masks.py  ->  docs/verification/iou_masks/<tag>/tNNNN.png
"""
import os

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
OUTROOT = os.path.join(_REPO, "docs", "verification", "iou_masks")

POLYS = {
('cat1',26): [(58,42),(46,37),(34,37),(24,35),(17,33),(11,44),(8,56),(7,72),(5,88),(5,100),(5,105),(8,116),(16,123),(22,116),(32,118),(36,126),(31,136),(26,145),(16,148),(11,136),(15,122),(24,117),(38,116),(56,115),(76,113),(96,110),(112,101),(121,88),(124,72),(120,43),(108,30),(92,22),(74,25),(63,29)],
('cat1',40): [(56,40),(44,35),(32,35),(22,33),(16,31),(10,42),(7,54),(6,70),(4,86),(4,98),(5,103),(10,114),(15,121),(21,114),(31,116),(35,124),(30,134),(24,143),(14,146),(10,134),(14,120),(23,115),(37,114),(55,113),(75,111),(95,108),(111,99),(120,86),(123,70),(119,41),(107,28),(91,20),(73,23),(62,27)],
('cat1',48): [(66,39),(56,48),(45,47),(34,48),(24,53),(14,62),(3,66),(10,74),(6,86),(5,98),(5,104),(9,116),(17,122),(23,114),(33,121),(40,129),(36,137),(29,141),(18,143),(20,157),(31,160),(37,149),(42,135),(47,129),(62,129),(82,131),(102,128),(117,120),(124,106),(127,88),(126,66),(117,38),(104,28),(90,24),(76,26)],
('cat1',52): [(66,37),(55,46),(43,45),(32,47),(22,52),(12,61),(2,63),(9,71),(5,83),(4,95),(5,102),(8,115),(16,121),(22,113),(32,120),(38,129),(33,138),(38,142),(34,155),(27,163),(19,156),(21,142),(29,134),(39,129),(54,128),(72,129),(92,130),(109,126),(120,116),(126,100),(127,80),(124,47),(113,34),(99,26),(84,24),(73,31)],
('cat1',53): [(63,35),(52,44),(41,43),(30,45),(20,51),(10,61),(4,65),(10,73),(6,85),(5,97),(5,102),(8,114),(16,120),(22,112),(32,119),(37,128),(33,136),(27,142),(16,143),(21,154),(27,156),(32,147),(38,134),(48,125),(66,124),(86,126),(105,122),(118,112),(124,96),(127,76),(123,44),(111,31),(97,23),(81,23),(70,31)],
('cat1',54): [(63,35),(52,44),(41,43),(30,45),(20,50),(10,60),(4,64),(10,72),(6,84),(5,96),(5,101),(8,113),(16,119),(22,111),(32,118),(37,127),(33,135),(28,141),(20,142),(23,154),(29,157),(34,148),(39,135),(49,126),(67,125),(87,127),(105,123),(117,113),(123,97),(127,78),(124,45),(112,31),(98,23),(82,23),(71,30)],
('cat1',56): [(63,33),(52,42),(41,41),(30,43),(20,49),(11,58),(8,62),(14,68),(9,80),(7,92),(5,102),(5,107),(9,118),(17,124),(23,116),(33,123),(38,132),(33,140),(27,145),(19,151),(23,158),(30,155),(35,143),(40,134),(50,127),(68,126),(87,128),(104,124),(117,114),(123,98),(126,78),(121,44),(109,29),(95,21),(80,19),(69,27)],
('cat1',58): [(63,35),(52,44),(41,43),(30,45),(20,51),(12,59),(9,62),(16,68),(10,80),(8,93),(8,99),(6,109),(9,121),(17,127),(24,119),(34,126),(39,135),(34,144),(28,149),(21,155),(24,163),(31,160),(36,148),(41,138),(51,133),(69,133),(88,134),(105,130),(118,120),(124,104),(126,84),(121,50),(109,35),(95,27),(80,26),(69,33)],
('cat3',50): [(122,48),(119,68),(110,90),(114,106),(127,120),(118,142),(98,150),(76,160),(58,170),(52,188),(48,208),(38,214),(31,204),(35,184),(28,174),(14,184),(0,192),(0,168),(8,152),(24,142),(40,132),(58,120),(76,110),(92,104),(97,94),(101,78),(108,60),(117,51)],
('cat3',100): [(8,132),(24,128),(48,124),(72,120),(96,116),(108,114),(114,102),(122,100),(127,112),(127,132),(118,152),(96,160),(72,164),(52,166),(42,168),(40,182),(32,194),(22,190),(22,172),(16,168),(6,180),(0,164),(2,146)],
('cat5',51): [(44,30),(58,37),(70,35),(82,38),(92,48),(104,64),(114,84),(121,104),(124,126),(120,148),(106,164),(90,168),(74,166),(56,164),(48,152),(44,132),(43,110),(43,86),(45,64)],
('cat5',100): [(38,16),(48,4),(62,2),(80,8),(98,18),(110,38),(114,64),(112,92),(116,118),(122,140),(112,158),(92,160),(72,162),(58,160),(44,156),(38,140),(36,116),(38,90),(42,64),(44,44),(36,30),(33,22)],
('cat5',150): [(112,12),(92,16),(74,24),(60,40),(50,58),(38,84),(30,112),(26,140),(22,168),(24,192),(34,208),(50,200),(54,180),(60,164),(72,158),(92,146),(104,122),(106,100),(100,80),(92,68),(104,62),(114,54),(112,36),(108,22)],
('cat5',180): [(120,32),(104,36),(84,40),(68,48),(54,64),(40,92),(28,124),(20,156),(10,186),(4,210),(22,222),(40,208),(48,188),(62,176),(80,172),(96,160),(104,138),(106,120),(102,98),(96,82),(110,74),(119,64),(116,48),(114,38)],
('cat5',210): [(123,38),(100,36),(84,40),(66,44),(50,52),(34,68),(20,92),(10,120),(6,148),(8,172),(4,196),(14,214),(24,198),(30,178),(48,170),(68,168),(88,160),(100,140),(102,122),(98,104),(94,92),(113,88),(125,82),(123,64),(127,50)],
('cat5',236): [(66,40),(42,52),(30,68),(18,92),(8,118),(6,142),(18,152),(42,150),(72,142),(76,124),(82,134),(98,130),(94,112),(84,100),(96,92),(106,82),(112,64),(108,48),(92,40),(76,38)],
('cat5',239): [(66,46),(42,58),(30,74),(16,98),(6,122),(6,144),(18,154),(44,152),(72,144),(78,126),(84,136),(100,132),(96,114),(86,102),(98,94),(110,84),(116,66),(110,50),(94,42),(78,42)],
('cat5',244): [(70,48),(44,58),(32,74),(18,98),(8,124),(6,146),(20,156),(58,154),(76,146),(84,130),(88,138),(102,136),(102,118),(92,106),(102,98),(114,88),(118,70),(112,52),(96,44),(80,44)],
('white',60): [(24,2),(34,4),(40,16),(42,28),(56,30),(72,32),(84,36),(100,28),(112,34),(120,44),(118,52),(108,58),(96,64),(100,70),(116,78),(112,86),(94,80),(86,72),(84,84),(76,90),(68,86),(70,72),(60,70),(62,72),(64,79),(54,80),(50,74),(46,70),(44,76),(42,83),(33,82),(31,74),(28,62),(26,44),(22,24),(20,10)],
('white',115): [(0,18),(18,22),(34,28),(52,26),(70,26),(84,28),(84,20),(96,22),(104,20),(112,34),(114,48),(104,58),(92,66),(94,80),(86,88),(74,86),(72,74),(62,72),(56,82),(48,87),(40,86),(32,87),(27,80),(26,62),(30,46),(16,42),(0,40)],
}


def main():
    for (tag, t), poly in sorted(POLYS.items()):
        h, w = (96, 128) if tag == "white" else (228, 128)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.array(poly, np.int32)], 255)
        d = os.path.join(OUTROOT, tag)
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"t{t:04d}.png"), m)
        print(tag, t, "mask px", int((m > 0).sum()))

if __name__ == "__main__":
    main()

```

### `scripts/make_traces_z8b.py:1-124`

```python
"""Build Z8b trace generator (committed): live runner (honest flags
+ figure gain + Z7g freeze floor/opt-ins via runner defaults) over
bounded windows.  Identical flags/windows to the Z7g/Z8a-fixed
captures; additionally stores the production enclosure map per
figure (Panel 4 renders the stored map) and the full seed_info
(incl. Z8a.1 #5/#6 seed_points / border_app / par_hard counters
when the running code records them).
Saves per-frame figure/verdict/freeze/snapshot captures to pkl.
Usage: python scripts/make_traces_z8b.py <tag> [<tag> ...]
Output prefix: $Z8B_TRACE_PREFIX (default /tmp/z8b_trace_)."""
import sys, os, pickle, tempfile, time, traceback
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2; cv2.setNumThreads(1)
import numpy as np
from inspect_channels import load_frames
import pc_eval_video as PEV
from motion_ego_rigidity.accumulate import Evidence
import orchestrator.runner as R

T = {'t': -1}
SNAPS = {}
_orig_try = R.try_snapshot
def _try_wrap(pm, gated, cfg):
    snap = _orig_try(pm, gated, cfg)
    if snap is not None:
        SNAPS.setdefault(T['t'], []).append(snap)
    return snap
R.try_snapshot = _try_wrap

WINDOWS = {'cat1': 59, 'cat5': 245, 'cat3': 101, 'white': 121}
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}

def run(tag):
    frames = load_frames(PATHS[tag], stride=1, width=128)
    tmax = min(WINDOWS[tag], len(frames))
    tmp = tempfile.mkdtemp(prefix=f'z8af_trace_{tag}_')
    stored, view0 = PEV.enroll(frames, tag, tmp, )
    from orchestrator.runner import Stage1Runner
    r = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                     enable_ego_gate=True, enable_rigidity_2d=True,
                     allow_ordinal_depth_edges=True,
                     enable_top_down_feedback=True,
                     # [Build Z9 Part 0.1] production default: L10
                     )  # [Part 4] L10 ego exclusion unconditional
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks(); tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    figs, verdicts, freeze_log, places_log = {}, {}, {}, {}
    SNAPS.clear()
    crashes = 0; t0 = time.time()
    for t in range(tmax):
        T['t'] = t
        fr = frames[t]
        if t == 0:
            prev_xy = cur_xy = np.zeros((0,2)); bg = np.zeros(0, bool); fg = []; ids = []
        else:
            ids, prev_xy, cur_xy, ages = tr.step(PEV._track_gray(frames[t-1]), PEV._track_gray(fr))
            bt, _ = PEV._border_textured(PEV._track_gray(fr))
            if len(ids):
                bg, _m = PEV.split_bg_fg(prev_xy, cur_xy, ages, (fr.shape[1], fr.shape[0]),
                                         bg_disp_px=1.0, seed=t, border_textured=bt, return_mode=True)
            else:
                bg = np.zeros(0, bool)
            fg = [i for i, b in zip(ids, bg) if not b]
            if isinstance(_m, str) and _m.startswith("abstain"): fg = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
        try:
            r.step_frame(image=fr, prev_xy=prev_xy, cur_xy=cur_xy, bg_mask=bg,
                         tracked_ids=fg, bg_tracked_ids=list(ids),
                         view_id=f'tracked:{t}', object_id=tag,
                         depths=None, prev_graph=view0.graph if t == 0 else None,
                         fg_mask=None, R_cam_part=None, c_cam=None, ref_dist=None, part_id='part')
        except Exception:
            crashes += 1
            print(f'[{tag}] t={t} CRASH', flush=True); traceback.print_exc()
        reg = getattr(r, 'last_figure_region', None)
        if reg is not None:
            figs[t] = {'mask': np.asarray(reg.mask, bool),
                       'prob': np.asarray(reg.prob, np.float32),
                       'enclosure': (np.asarray(reg.enclosure, np.float32)
                                     if reg.enclosure is not None else None),
                       'ownership_present': reg.ownership is not None,
                       'seed_source': reg.seed_source,
                       'abstain_reason': reg.abstain_reason,
                       'seed_info': dict(reg.seed_info or {}),
                       'available': dict(reg.available or {}),
                       'depth_order_present': getattr(r, 'last_depth_order', None) is not None}
        v = getattr(r, 'last_attention_verdict', None)
        if v is not None:
            verdicts[t] = {'action': v.action, 'reason': v.reason,
                           'regime_guarded': bool(v.regime_guarded),
                           'median': v.median_score}
        attn = getattr(r, '_attn', None)
        freeze_log[t] = {'info': getattr(attn, 'last_freeze_info', None) if attn else None,
                         'deferred': int(getattr(attn, 'deferred_low_info', 0) or 0) if attn else 0,
                         'deferred_warmup': int(getattr(attn, 'deferred_warmup', 0) or 0) if attn else 0,
                         'streak': int(getattr(attn, 'freeze_streak', 0) or 0) if attn else 0,
                         'bank': int(attn.bank_size) if attn else 0}
        pm = getattr(r, 'current_map', None)
        if pm is not None:
            try:
                places_log[t] = np.asarray([tuple(map(float, p.anchor)) for p in pm.places], float)
            except Exception:
                pass
        if t % 20 == 0:
            print(f'[{tag}] t={t} elapsed={time.time()-t0:.0f}s crashes={crashes}', flush=True)
    bank = list(getattr(r._attn, '_bank', [])) if getattr(r, '_attn', None) else []
    freeze_frame = next((t for t in sorted(freeze_log) if freeze_log[t]['bank'] > 0), None)
    out = {'tag': tag, 'frames_run': tmax, 'crashes': crashes,
           'l10_enabled': bool(os.environ.get('MAKE_TRACES_L10') == '1'),
           'freeze_frame': freeze_frame, 'figures': figs, 'verdicts': verdicts,
           'freeze_log': freeze_log, 'places': places_log,
           'snapshots': {t: s for t, s in SNAPS.items()}, 'bank': bank}
    _pfx = os.environ.get('Z8B_TRACE_PREFIX', '/tmp/z8b_trace_')
    pkl = f'{_pfx}{tag}.pkl'
    pickle.dump(out, open(pkl, 'wb'))
    print(f'[{tag}] DONE snaps={len(SNAPS)} figs={len(figs)} bank={len(bank)} freeze={freeze_frame} crashes={crashes} total={time.time()-t0:.0f}s -> {pkl}', flush=True)

if __name__ == '__main__':
    for tag in sys.argv[1:]:
        run(tag)
    print('ALL TRACES DONE', flush=True)

```

### `scripts/make_traces_z95.py:1-239`

```python
"""[Phase A2] Z9.5 scoreboard trace generator (reconstructed protocol).

Modeled on scripts/make_traces_z8b.py (identical runner flags,
windows, enrollment, LK/bg-fg split) with the Z9.5 stage variants:
  unp   unprompted (fg_mask=None)                      -> unp_{tag}.pkl
  pro   prompted: corrected GT mask (nearest sampled GT
        frame, docs/verification/iou_masks/<tag>/) as fg_mask
        from t0 until slot-0 freeze (bank non-empty),
        cap 60 frames, then unprompted                -> pro_{tag}.pkl
  boff  unprompted with border appearance modes
        monkeypatched OFF (witness absent)            -> boff_{tag}.pkl
Env: Z95_TRACE_PREFIX (default /tmp/z95_traces/),
     ABLATE=F1  legacy many-to-one unbounded nearest-place
     assignment replacing greedy_place_assignment (F1 site
     runner.py assignment only; lk prune kept -- see report).
Usage: python scripts/make_traces_z95.py <mode> <tag> [...]
"""
import os
import pickle
import sys
import tempfile
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2  # noqa: E402
cv2.setNumThreads(1)
import numpy as np  # noqa: E402
from inspect_channels import load_frames  # noqa: E402
import pc_eval_video as PEV  # noqa: E402
from motion_ego_rigidity.accumulate import Evidence
import orchestrator.runner as R

MODE = os.environ.get('Z95_MODE', 'unp')
ABLATE = os.environ.get('ABLATE', '')

if MODE == 'boff':
    import figure.figure as _fig
    _fig.border_appearance_modes = lambda *a, **k: None

if ABLATE == 'F1':
    def _legacy_greedy(pred_pts, anchors, radius):
        """Pre-F1 assignment: nearest anchor per row, many-to-one,
        unbounded (radius ignored)."""
        out = {}
        if not len(anchors) or not len(pred_pts):
            return out
        A = np.asarray(anchors, float)
        for k, pp in enumerate(pred_pts):
            d = np.hypot(A[:, 0] - float(pp[0]), A[:, 1] - float(pp[1]))
            out[k] = int(np.argmin(d))
        return out
    R.greedy_place_assignment = _legacy_greedy

T = {'t': -1}
SNAPS = {}
_orig_try = R.try_snapshot


def _try_wrap(pm, gated, cfg):
    snap = _orig_try(pm, gated, cfg)
    if snap is not None:
        SNAPS.setdefault(T['t'], []).append(snap)
    return snap


R.try_snapshot = _try_wrap

WINDOWS = {'cat1': 59, 'cat5': 245, 'cat3': 101, 'white': 121}
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}
GT_DIR = os.path.join(_REPO, 'docs', 'verification', 'iou_masks')


def _gt_masks(tag, shape):
    """{frame: bool mask at frame shape} from sampled GT masks."""
    out = {}
    d = os.path.join(GT_DIR, tag)
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith('.png'):
            continue
        try:
            t = int(fn.rsplit('.', 1)[0].lstrip('t'))
        except ValueError:
            continue
        m = cv2.imread(os.path.join(d, fn), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        m = cv2.resize(m, (shape[1], shape[0]),
                       interpolation=cv2.INTER_NEAREST)
        out[t] = m > 127
    return out


def run(tag):
    frames = load_frames(PATHS[tag], stride=1, width=128)
    tmax = min(WINDOWS[tag], len(frames))
    gt = _gt_masks(tag, frames[0].shape[:2]) if MODE == 'pro' else {}
    gt_ts = sorted(gt)
    tmp = tempfile.mkdtemp(prefix=f'z95_trace_{MODE}_{tag}_')
    stored, view0 = PEV.enroll(frames, tag, tmp, )
    from orchestrator.runner import Stage1Runner
    r = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                     enable_ego_gate=True, enable_rigidity_2d=True,
                     allow_ordinal_depth_edges=True,
                     enable_top_down_feedback=True)
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks()
    tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    figs, verdicts, freeze_log, places_log = {}, {}, {}, {}
    SNAPS.clear()
    crashes = 0
    t0 = time.time()
    frozen = False
    for t in range(tmax):
        T['t'] = t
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
            if isinstance(_m, str) and _m.startswith("abstain"):
                fg = []
        fg_mask = None
        if MODE == 'pro' and not frozen and t < 60 and gt_ts:
            nt = min(gt_ts, key=lambda g: (abs(g - t), g))
            fg_mask = gt[nt]
        try:
            r.step_frame(image=fr, prev_xy=prev_xy, cur_xy=cur_xy,
                         bg_mask=bg, tracked_ids=fg, bg_tracked_ids=ids,
                         view_id=f'tracked:{t}', object_id=tag,
                         depths=None,
                         prev_graph=view0.graph if t == 0 else None,
                         fg_mask=fg_mask, R_cam_part=None, c_cam=None,
                         ref_dist=None, part_id='part')
        except Exception:
            crashes += 1
            print(f'[{tag}] t={t} CRASH', flush=True)
            traceback.print_exc()
        reg = getattr(r, 'last_figure_region', None)
        if reg is not None:
            figs[t] = {'mask': np.asarray(reg.mask, bool),
                       'prob': np.asarray(reg.prob, np.float32),
                       'enclosure': (np.asarray(reg.enclosure, np.float32)
                                     if reg.enclosure is not None else None),
                       'ownership_present': reg.ownership is not None,
                       'seed_source': reg.seed_source,
                       'abstain_reason': reg.abstain_reason,
                       'seed_info': dict(reg.seed_info or {}),
                       'available': dict(reg.available or {}),
                       'depth_order_present':
                           getattr(r, 'last_depth_order', None) is not None}
        v = getattr(r, 'last_attention_verdict', None)
        if v is not None:
            verdicts[t] = {'action': v.action, 'reason': v.reason,
                           'regime_guarded': bool(v.regime_guarded),
                           'median': v.median_score}
        attn = getattr(r, '_attn', None)
        freeze_log[t] = {
            'info': getattr(attn, 'last_freeze_info', None) if attn else None,
            'deferred': int(getattr(attn, 'deferred_low_info', 0) or 0)
            if attn else 0,
            'deferred_warmup': int(getattr(attn, 'deferred_warmup', 0) or 0)
            if attn else 0,
            'streak': int(getattr(attn, 'freeze_streak', 0) or 0)
            if attn else 0,
            'bank': int(attn.bank_size) if attn else 0}
        if freeze_log[t]['bank'] > 0:
            frozen = True
        pm = getattr(r, 'current_map', None)
        if pm is not None:
            try:
                places_log[t] = np.asarray(
                    [tuple(map(float, p.anchor)) for p in pm.places], float)
            except Exception:
                pass
        if t % 20 == 0:
            print(f'[{tag}] t={t} elapsed={time.time() - t0:.0f}s '
                  f'crashes={crashes}', flush=True)
    bank = list(getattr(r._attn, '_bank', [])) \
        if getattr(r, '_attn', None) else []
    freeze_frame = next((t for t in sorted(freeze_log)
                         if freeze_log[t]['bank'] > 0), None)
    out = {'tag': tag, 'frames_run': tmax, 'crashes': crashes,
           'mode': MODE, 'ablate': ABLATE,
           # [Stage A] stats.json metadata provenance (was absent:
           # assembler defaults prompted=False/border=None/l10=None
           # on every row).  L10 ego-exclusion is the unconditional
           # sole path in runner.py ([Part 4] `if True:`), hence
           # True for every production trace this driver makes.
           'prompted': bool(MODE == 'pro'),
           'border_witness': bool(MODE != 'boff'),
           'l10_enabled': True,
           'freeze_frame': freeze_frame, 'figures': figs,
           'verdicts': verdicts, 'freeze_log': freeze_log,
           'places': places_log,
           'snapshots': {t: s for t, s in SNAPS.items()}, 'bank': bank}
    _pfx = os.environ.get('Z95_TRACE_PREFIX', '/tmp/z95_traces/')
    os.makedirs(_pfx, exist_ok=True)
    pkl = f'{_pfx}{MODE}_{tag}.pkl'
    pickle.dump(out, open(pkl, 'wb'))
    print(f'[{tag}] DONE mode={MODE} ablate={ABLATE} snaps={len(SNAPS)} '
          f'figs={len(figs)} bank={len(bank)} freeze={freeze_frame} '
          f'crashes={crashes} total={time.time() - t0:.0f}s -> {pkl}',
          flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('usage: make_traces_z95.py <unp|pro|boff> <tag> [...]',
              file=sys.stderr)
        raise SystemExit(2)
    MODE = sys.argv[1]
    assert MODE in ('unp', 'pro', 'boff'), MODE
    # re-apply mode patches that depend on argv (boff) in-process
    if MODE == 'boff':
        import figure.figure as _fig
        _fig.border_appearance_modes = lambda *a, **k: None
    for tag in sys.argv[2:]:
        run(tag)
    print('ALL TRACES DONE', flush=True)

```
