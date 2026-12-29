"""Build M: ready-to-run CO3D/COLMAP camera-table adapter CLI.

Usage (once a local CO3D sequence / COLMAP sparse reconstruction is
mounted):

  CO3D:
    .venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
        --annotations /path/to/<category>.json[.gz/.jgz] \
        --image-root /path/to/co3d_images \
        --out /tmp/co3d_out.json

  COLMAP:
    .venv/bin/python scripts/co3d_eval_adapter.py --source colmap \
        --annotations /path/to/sparse/0/images.txt \
        --cameras /path/to/sparse/0/cameras.txt \
        --image-root /path/to/images \
        --out /tmp/colmap_out.json

Pipeline: CameraTable -> per-sequence scale normalization ->
parallax-band frame graph -> place extraction per view (shared
frontend cache) -> pose-known matching along graph edges ->
orbit_depth + bundle3d reframing/chaining into the root frame ->
verify3d per non-root view.  View IDs are opaque strings throughout;
no "elev-azim" parsing happens on this path.

Smoke checks without a dataset:
  .venv/bin/python scripts/co3d_eval_adapter.py --help
  .venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
      --annotations <file> --out /tmp/out.json --no-chain
(the latter writes table/graph/scale metadata only).
"""
from __future__ import annotations

import argparse
import importlib.util
from dataclasses import replace as _dc_replace
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", str(ROOT / "scripts" / "pc_eval_build_h.py"))
H = importlib.util.module_from_spec(spec)
sys.modules["pc_eval_build_h"] = H
spec.loader.exec_module(H)

import numpy as np  # noqa: E402

from matching.m70 import bundle3d as B3D  # noqa: E402
from matching.m70 import correspondence as COR  # noqa: E402
from matching.m70 import dorsal as DOR  # noqa: E402
from matching.m70 import verify3d as V3  # noqa: E402
from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import variable_similarity as VS  # noqa: E402
from matching.m70.camera_adapter import (  # noqa: E402
    CameraTable, build_frame_graph, normalize_scale)
from matching.m70.recognition import ViewGraph  # noqa: E402


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _sanitize(view_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(view_id))
    return s[:100] or "view"


def _resolve_image(image_root: Path, view_id: str):
    cand = image_root / str(view_id)
    if cand.exists():
        return cand
    cand2 = image_root / Path(str(view_id)).name
    if cand2.exists():
        return cand2
    matches = sorted(image_root.rglob(Path(str(view_id)).name))
    return matches[0] if matches else None


def _load_places(cache_dir: Path, image_root: Path, view_id: str, size: int):
    pth = _resolve_image(image_root, view_id)
    if pth is None:
        return None
    #: [Build O] load_or_build_view (not _places): the returned
    #: ViewGraph carries channel geometries, which match_pair needs
    #: -- the Build N adapter passed geoms=None on every real match.
    #: [Build P] load_size=size: working images are pre-resized on
    #: disk for Herz-Jesu (identity there), but native-res inputs
    #: now resize at load instead of OOMing the dense field/graph.
    return H.load_or_build_view(cache_dir, pth, _sanitize(view_id),
                                "frame", size=size, load_size=size,
                                descriptor_version="v1")  # [Part 3] was "v2"


class _UnionFind:
    """Tiny union-find over (view_id, place_id) members [Build N helper]."""

    def __init__(self):
        self.uf = {}

    def find(self, x):
        uf = self.uf
        uf.setdefault(x, x)
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.uf[max(ra, rb)] = min(ra, rb)


def _build_member_anchor(matches, uf):
    """pin -> {(view_id, place_id): (view_id, place_id)} membership.

    [Build N regression] the inner dict MUST be keyed by the full
    (view_id, place_id) tuple: keying by bare local place_id lets
    identical local IDs from different views overwrite each other
    and silently drops correspondences at verify time."""
    member_anchor = {}
    for (p, v), pairs in matches.items():
        for a, b in pairs.items():
            member_anchor.setdefault(uf.find((p, a)), {})[(p, a)] = (p, a)
            member_anchor.setdefault(uf.find((v, b)), {})[(v, b)] = (v, b)
    return member_anchor

def _lift_edge_obs(ga, p, depths, pose_p, root_pose, root_centroid, find,
                 *, sigma_px=0.5):
    """Reframe one BFS edge's ``orbit_depth`` output into root-frame obs.

    [Build N-fix] ``dorsal.orbit_depth(map_a=ga, ...)`` measures depth
    in the PARENT frame (map_a == ga, pose table[p]): each
    ``d.place_id`` is a ga place, ``d.frame_view_id`` equals
    ``ga.places.view_id`` and ``d.z`` is relative to ga's centroid
    plane.  The anchor, centroid and source pose fed to
    ``reframe_depth`` must therefore come from ga/table[p] -- never
    from the child view (gb/table[v] pixels turn parent depth into a
    pin twisted by the full inter-view rotation).  The frame assert
    pins this contract; pin identity is ``find((p, d.place_id))``.
    """
    anchor_of = {pl.place_id: pl.anchor for pl in ga.places.places}
    out = {}
    for d in depths:
        if not getattr(d, "observable", False):
            continue
        assert getattr(d, "frame_view_id", None) == ga.places.view_id, (
            "depth for place %r measured in frame %r; expected parent "
            "frame %r" % (d.place_id,
                          getattr(d, "frame_view_id", None),
                          ga.places.view_id))
        anchor = anchor_of.get(d.place_id)
        if anchor is None:
            continue
        ref = B3D.reframe_depth(
            d, anchor, ga.places.centroid, pose_p, root_pose,
            sigma_px=sigma_px)
        pin = find((p, d.place_id))
        #: [Build O] keep the full ChainedObservation (point_ref +
        #: cov_ref) for information-form fusion in the caller; the
        #: root-centroid offset is a pure translation applied to
        #: point_ref now (covariance unchanged).
        ref = _dc_replace(ref, point_ref=(
            ref.point_ref[0] + float(root_centroid[0]),
            ref.point_ref[1] + float(root_centroid[1]),
            ref.point_ref[2]))
        out.setdefault(pin, []).append(ref)
    return out


def _knn_pairs(cloud, anchors_by_pin, k=4, max_dist=60.0):
    pins = [p for p in anchors_by_pin if p in cloud]
    if len(pins) < 2:
        return []
    arr = np.array([anchors_by_pin[p] for p in pins], dtype=float)
    pairs = []
    for i, pin in enumerate(pins):
        d = np.linalg.norm(arr - arr[i], axis=1)
        for j in np.argsort(d)[1:k + 1]:
            if d[int(j)] <= max_dist:
                pairs.append((pin, pins[int(j)]))
    return pairs


def _fit_view_pose(cloud, anch, fallback_pose, px_scale, *,
                 hint_pose=None):
    """Fit an orthographic pose for one target view from its anchors.

    [Build O] depth-order edges must be computed under the EVALUATED
    view's pose: edges ordered solely under pose_root (the root view)
    invert genuine camera-z order for targets rotated >30deg away
    (the synthetic 0007 case: 42.4deg from the root).  Mirrors the
    pose_root fit (canonical-z edges first disambiguate planar
    twins); falls back to `fallback_pose` when underdetermined.

    [Build P] `hint_pose` (optional): when the camera table is
    available, pass the relative-rotation pose R_v @ R_root^T so
    the twin-disambiguating edges are ordered under the TARGET
    view's true camera geometry instead of canonical root z.
    Canonical-z ordering inverts on most edges once the target is
    rotated >30deg from the root with strong relief, and the
    fitter then adopts the flipped twin (depth edges inverted
    downstream).  The hint is non-circular: it comes from the
    calibrated table, not from the fit.  Without a hint the
    canonical-z behavior (and its >30deg boundary) is unchanged.
    """
    pins = [pp for pp in anch if pp in cloud]
    if len(pins) < 4:
        return fallback_pose
    try:
        xs = [cloud[pp] for pp in pins]
        ys = [anch[pp] for pp in pins]
        knn = _knn_pairs(cloud, anch, max_dist=60.0 * px_scale)
        e0 = V3.cloud_depth_order_edges(
            cloud, knn, pose=hint_pose, min_dz=1.0 * px_scale)
        return V3.estimate_orthographic_pose(
            xs, ys, scale=1.0, depth_order_edges=e0 or None,
            points_by_id=cloud)
    except Exception:
        return fallback_pose


def run(args) -> dict:
    t0 = time.time()
    convention = (getattr(args, "co3d_convention", "pytorch3d")
                  if args.source == "co3d" else "colmap")
    if args.source == "co3d":
        table = CameraTable.from_co3d_annotations(
            args.annotations, convention=convention)
    else:
        table = CameraTable.from_colmap_txt(args.annotations,
                                            args.cameras)
    _log("camera table: %d views (%s)" % (len(table), args.source))
    table, scale = normalize_scale(table)
    _log("scale normalization: scale=%.6g" % scale)
    graph = build_frame_graph(table, max_neighbors=args.max_neighbors)
    n_edges = sum(len(v) for v in graph.values()) // 2
    _log("frame graph: %d undirected parallax edges" % n_edges)
    #: [Build N-fix] pixel thresholds were tuned at the 128px working
    #: width; scale them linearly with --size (which MUST equal the
    #: working image width -- load_view does not resize, so the
    #: contract is documented in --help and the applied values are
    #: reported in the summary).
    #: [Build O] optional fitted-profile wiring via CLI flags (never
    #: hardcoded paths): serialized VariableSimilarity /
    #: CalibratedLLRProfile dicts.
    _vsim = None
    if getattr(args, "vsim_json", None):
        _vsim = VS.VariableSimilarity.from_dict(
            json.loads(Path(args.vsim_json).read_text("utf-8")))
    _llr_profile = None
    if getattr(args, "llr_profile_json", None):
        _llr_profile = CAL.CalibratedLLRProfile.from_dict(
            json.loads(Path(args.llr_profile_json).read_text("utf-8")))
    _band = float(getattr(args, "pose_band_width", 0.2))
    _px_scale = max(float(getattr(args, "size", 128) or 128), 1.0) / 128.0
    summary = dict(
        source=args.source, n_views=len(table), scale=scale,
        convention=convention,
        scale_mode=getattr(args, "scale_mode", "unit"),
        px_scale=_px_scale,
        accept_median_px=3.0 * _px_scale,
        max_rigidity_px=3.0 * _px_scale,
        pose_band_width=_band,
        llr_profile=_llr_profile is not None,
        vsim=_vsim is not None,
        n_pose_known=0, n_fallback_unconstrained=0,
        n_frame_edges=n_edges,
        view_ids=table.view_ids,
        note="table/scale/graph built; chaining requires --image-root "
             "with images resolvable per view_id")
    if args.no_chain or not args.image_root:
        summary["chained"] = False
        if not args.image_root and not args.no_chain:
            summary["note"] = ("no --image-root given; table/scale/"
                               "graph only (pass --image-root to chain)")
        return summary

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_root = Path(args.image_root)
    view_ids = table.view_ids
    if args.max_views:
        view_ids = view_ids[:args.max_views]
    views = {}
    for vid in view_ids:
        vg = _load_places(cache_dir, image_root, vid, args.size)
        if vg is not None:
            views[vid] = vg
    _log("places extracted for %d/%d views" % (len(views), len(view_ids)))
    if len(views) < 2:
        summary["chained"] = False
        summary["note"] = ("fewer than 2 views resolved under "
                           "--image-root; place extraction skipped")
        return summary
    root = sorted(views.keys())[0]
    root_pm = views[root].places
    root_pose = table[root]
    # BFS over the parallax graph from the root (deterministic order)
    parent = {root: None}
    order = [root]
    for v in order:
        for nb in graph.get(v, []):
            if nb in views and nb not in parent:
                parent[nb] = v
                order.append(nb)
    _log("chaining BFS from %r reaches %d views" % (root, len(order)))

    # union-find over matched places + reframed observations in root frame
    _uf = _UnionFind()
    find = _uf.find
    union = _uf.union

    obs = {}   # pin -> list of root-frame (x, y, z) in root pixel coords
    matches = {}  # (va, vb) -> {place_a: place_b}
    for v in order[1:]:
        p = parent[v]
        ga, gb = views[p], views[v]
        res = None
        #: [Build O] mirror pc_eval_build_h._match_pair wiring:
        #: channel geometries unconditionally (load_or_build_view),
        #: per-channel voting, dustbin convention tied to the LLR
        #: profile, pose band 0.05 -> _band (default 0.2, matching
        #: Build H/I POSE_WIDTH_EXTENT_FRAC).
        _mkw = dict(geoms_a=ga.channels, geoms_b=gb.channels,
                    vote_mode="per_channel", llr_profile=_llr_profile,
                    c_out=(0.0 if _llr_profile is not None else None),
                    pose_band_width_extent_frac=_band)
        if _vsim is not None:
            _mkw["vsim"] = _vsim
        for _attempt, kwargs in enumerate(
                (dict(_mkw, pose_known_views=(table[p], table[v])),
                 dict(_mkw))):
            try:
                res = COR.match_pair(ga.places, gb.places, **kwargs)
                if _attempt == 0:
                    summary["n_pose_known"] += 1
                else:
                    #: pose-gate fallback must never be hidden [Build N]
                    summary["n_fallback_unconstrained"] += 1
                break
            except COR.NoCorrespondence:
                continue
        if res is None:
            _log("  no correspondence %r -> %r" % (p, v))
            continue
        pairs = dict(res["alignment"].pairs)
        matches[(p, v)] = pairs
        for a, b in pairs.items():
            union((p, a), (v, b))
        try:
            _lifted, depths, _meta = DOR.orbit_depth(
                ga.places, gb.places, res["alignment"],
                table[p], table[v], sigma_px=0.5 * _px_scale,
                max_rigidity_px=3.0 * _px_scale)
        except Exception as exc:  # pragma: no cover - defensive
            _log("  orbit_depth failed %r->%r: %s" % (p, v, exc))
            continue
        #: [Build N-fix] depths are parent-frame (ga/table[p]); see
        #: _lift_edge_obs.  (Build N reframed with the child gb
        #: anchor/centroid/table[v], twisting every pin by the
        #: inter-view rotation before verify3d ever saw it.)
        for pin, refs in _lift_edge_obs(
                ga, p, depths, table[p], root_pose,
                root_pm.centroid, find,
                sigma_px=0.5 * _px_scale).items():
            obs.setdefault(pin, []).extend(refs)
    #: [Build O] information-form fusion over cov_ref (clean scalar /
    #: unweighted fallbacks inside) -- replaces the unweighted mean.
    cloud = {str(pin): B3D.fuse_chained_points(ol)[0]
             for pin, ol in obs.items() if ol}
    _log("cloud pins: %d" % len(cloud))

    # per-view verification against the chained cloud
    member_anchor = _build_member_anchor(matches, _uf)
    # enrolled-view pose (root view): transports depth ordering into
    # the reference frame for every verify_cloud call below [Build N,
    # matching Build L/M].  Canonical-z edges first disambiguate the
    # root pose fit itself on near-planar clouds.
    pose_root = None
    try:
        _xs, _ys, _pins = [], [], []
        _root_anchor = {pl.place_id: pl.anchor
                        for pl in root_pm.places}
        for pin, members in member_anchor.items():
            if str(pin) not in cloud:
                continue
            for (mv, mpl) in members.values():
                if mv == root and mpl in _root_anchor:
                    _xs.append(cloud[str(pin)])
                    _ys.append(_root_anchor[mpl])
                    _pins.append(str(pin))
        if len(_xs) >= 4:
            _knn_root = _knn_pairs(
                cloud, dict(zip(_pins, _ys)),
                max_dist=60.0 * _px_scale)
            _edges0 = V3.cloud_depth_order_edges(
                cloud, _knn_root, pose=None, min_dz=1.0 * _px_scale)
            pose_root = V3.estimate_orthographic_pose(
                _xs, _ys, scale=1.0,
                depth_order_edges=_edges0 or None,
                points_by_id=cloud)
    except Exception as exc:  # pragma: no cover - defensive
        _log("  root pose fit failed (%s); canonical edges" % exc)
        pose_root = None
    verify_rows = []
    for vid in order[1:]:
        vg = views[vid]
        corr = {}
        anch = {}
        for pin, members in member_anchor.items():
            if str(pin) not in cloud:
                continue
            for _pid, (mv, mpl) in members.items():
                if mv == vid:
                    a = next(pl.anchor for pl in vg.places.places
                             if pl.place_id == mpl)
                    corr[str(pin)] = tuple(a)
                    anch[str(pin)] = a
        if len(corr) < 4:
            verify_rows.append(dict(view_id=vid, n_corr=len(corr),
                                    accepted=False, reason="too_few"))
            continue
        #: [Build O] edges under THIS view's fitted pose (pose_root
        #: only as fallback) -- never solely under the root pose.
        #: [Build P] twin disambiguation hinted by the calibrated
        #: relative rotation R_v @ R_root^T when the table has both.
        _hint = None
        try:
            _Rrel = (np.asarray(table[vid].R, dtype=float)
                     @ np.asarray(table[root].R, dtype=float).T)
            _hint = V3.OrthographicPose(
                R=tuple(tuple(float(x) for x in row) for row in _Rrel),
                t=(0.0, 0.0), scale=1.0)
        except Exception:
            _hint = None
        _pose_v = _fit_view_pose(cloud, anch, pose_root, _px_scale,
                                 hint_pose=_hint)
        edges = V3.cloud_depth_order_edges(
            cloud, _knn_pairs(cloud, anch, max_dist=60.0 * _px_scale),
            pose=_pose_v, min_dz=1.0 * _px_scale)
        _extent_ratio = float(vg.places.extent) / float(root_pm.extent)
        #: [Build N] default unit scale (Build M finding: extent_ratio
        #: has +-30-70% bbox outliers); --scale-mode extent ablates.
        _scale = 1.0 if getattr(args, "scale_mode", "unit") == "unit" \
            else _extent_ratio
        vr = V3.verify_cloud(
            cloud, corr, scale=_scale,
            depth_order_edges=edges,
            pose_huber_px=4.0 * _px_scale,
            accept_median_px=3.0 * _px_scale)
        verify_rows.append(dict(
            view_id=vid, n_corr=len(corr), accepted=bool(vr.accepted),
            score=float(vr.score), scale_used=float(_scale),
            extent_ratio=_extent_ratio,
            median_residual_px=vr.median_residual_px,
            depth_order=[int(x) for x in vr.depth_order],
            n_edges=int(len(edges))))
    summary.update(
        chained=True, root_view=root, n_cloud_pins=len(cloud),
        geoms_wired=True,
        verify=verify_rows, runtime_s=float(time.time() - t0))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="CO3D/COLMAP camera-table adapter: build a "
                    "CameraTable, normalize scale, select the "
                    "parallax frame graph, chain views and verify "
                    "with verify3d (opaque view IDs, no elev-azim "
                    "parsing).")
    ap.add_argument("--source", choices=["co3d", "colmap"], required=True,
                    help="annotation format")
    ap.add_argument("--annotations", required=True,
                    help="CO3D .json/.jsonl/.jgz file, or COLMAP "
                         "sparse images.txt")
    ap.add_argument("--cameras", default=None,
                    help="COLMAP cameras.txt (colmap source only)")
    ap.add_argument("--co3d-convention",
                    choices=["colmap", "pytorch3d"],
                    default="pytorch3d",
                    help="CO3D viewpoint convention (default "
                         "pytorch3d: raw CO3D v1/v2 files; use "
                         "colmap only for already-converted files)")
    ap.add_argument("--scale-mode", choices=["unit", "extent"],
                    default="unit",
                    help="verify3d scale: unit = 1.0 (default, "
                         "Build M finding), extent = bbox extent "
                         "ratio ablation")
    ap.add_argument("--pose-band-width", type=float, default=0.2,
                    help="match_pair pose_band_width_extent_frac "
                         "(default 0.2, matching Build H/I; the "
                         "Build M/N adapter silently used 0.05) "
                         "[Build O]")
    ap.add_argument("--vsim-json", default=None,
                    help="optional VariableSimilarity JSON dict path "
                         "(omit = version-correct neutral default) "
                         "[Build O]")
    ap.add_argument("--llr-profile-json", default=None,
                    help="optional CalibratedLLRProfile JSON dict "
                         "path (omit = raw agreement scoring) "
                         "[Build O]")
    ap.add_argument("--image-root", default=None,
                    help="root directory containing view images")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--cache-dir", default="/tmp/co3d_adapter_cache",
                    help="places frontend cache directory")
    ap.add_argument("--size", type=int, default=128,
                    help="frontend working size in px (default 128); "
                         "MUST equal the working image width: pixel "
                         "thresholds (rigidity/accept/KNN/min_dz) "
                         "scale as size/128 [Build N-fix]")
    ap.add_argument("--max-views", type=int, default=0,
                    help="limit to first N sorted views (0 = all)")
    ap.add_argument("--max-neighbors", type=int, default=None,
                    help="cap frame-graph neighbors per view")
    ap.add_argument("--no-chain", action="store_true",
                    help="only build table/scale/graph (no image "
                         "extraction or matching)")
    args = ap.parse_args(argv)
    summary = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=str), "utf-8")
    _log("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
