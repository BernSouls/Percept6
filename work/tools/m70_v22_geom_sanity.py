#!/usr/bin/env python3
"""Read-only M70 v2.2 real-image geometry sanity gate.

Builds PlaceMaps + the four typed continuity graphs for the first N fit
objects x first M views of ETH-80 and reports the structural invariants the
v2.2 follow-up promised:

  * pairwise undirected edge-set Jaccard overlap (diagnostic only);
  * collinear edge turn statistics (max turn MUST be <= COLLINEAR_TURN_MAX);
  * per-kind counts / fractions (termination, corner_turn, junction_link,
    contrast_step, texture_boundary, fold_step, bilateral_symmetry);
  * STRUCTURE part_offset edge distance dilution (median / max >= 0.50);
  * slot occupancy/std for the v2.2 slots.

Never writes caches and never touches CONFIRM.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np                                                # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"
VIEWS = ("090-022", "000-000")
KINDS = ("contour_collinear", "contour_cocircular", "corner_turn",
         "junction_link", "parallel_edge", "termination",
         "colour_smooth", "colour_continues", "contrast_step",
         "texture_consistent", "shading_continuity", "fold_step",
         "texture_boundary", "part_offset", "radial_layout",
         "bilateral_symmetry")


def _objects(corpus: Path, limit: int) -> List[str]:
    manifest = ROOT / "Topology" / "m66_s6_fit_manifest.json"
    if manifest.is_file():
        try:
            return list(json.loads(manifest.read_text())["fit_objects"])[:limit]
        except Exception:
            pass
    out: List[str] = []
    for cls in sorted(corpus.iterdir()) if corpus.is_dir() else []:
        if not cls.is_dir():
            continue
        for inst in sorted(cls.iterdir()):
            if inst.is_dir():
                out.append("%s/%s" % (cls.name, inst.name))
            if len(out) >= limit:
                return out
    return out[:limit]


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--limit-objects", type=int, default=8)
    ap.add_argument("--limit-views", type=int, default=2)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(list(argv))
    corpus = Path(args.corpus)
    if not (corpus / "1" / "3").is_dir():
        print("ETH-80 corpus not available at %s" % corpus)
        return 0
    import parameters as P
    if not bool(getattr(P, "MATCH_M70_ENABLED", False)):
        print("MATCH_M70_ENABLED is False -- set it to 1 for this audit.")
        return 2
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import m58_labels as LB
    from matching.m70 import continuity as CT
    from matching.m70 import placemap as PM
    from matching.m70.contracts import READOUT_DIMS, PlaceMap

    objs = _objects(corpus, args.limit_objects)
    views = VIEWS[:max(int(args.limit_views), 1)]
    kinds: Dict[str, int] = {k: 0 for k in KINDS}
    ch_edges: Dict[str, int] = {}
    collinear_turns: List[float] = []
    jacc: List[Dict[str, float]] = []
    part_dists: List[float] = []
    n_views = 0
    pms = []
    for obj in objs:
        for view in views:
            try:
                path = LB.image_path(str(corpus), obj, view=view)
            except FileNotFoundError:
                continue
            pm = PM.build_place_map(path, view_id="%s:%s" % (obj, view),
                                    object_id=obj)
            geoms = CT.build_channel_geometries(pm, path)
            pms.append(pm)
            n_views += 1
            jacc.append(CT.edge_overlap_diagnostics(geoms))
            for ch, g in geoms.items():
                ch_edges[ch] = ch_edges.get(ch, 0) + len(g.edges)
                for e in g.edges:
                    kinds[e.kind] = kinds.get(e.kind, 0) + 1
                    ex = dict(e.extra)
                    if e.kind == "contour_collinear" and "turn_rad" in ex:
                        collinear_turns.append(math.degrees(abs(float(ex["turn_rad"]))))
                    if e.kind == "part_offset":
                        part_dists.append(float(e.distance))

    mean_jacc = ({k: float(np.mean([j.get(k, 0.0) for j in jacc]))
                  for k in sorted({k for j in jacc for k in j})}
                 if jacc else {})
    max_jacc = ({k: float(np.max([j.get(k, 0.0) for j in jacc]))
                 for k in sorted({k for j in jacc for k in j})}
                if jacc else {})
    tot_kinds = sum(kinds.values())
    rep: Dict[str, Any] = {
        "n_views": n_views,
        "n_objects": len(objs),
        "views": list(views),
        "channels_edge_counts": ch_edges,
        "kind_counts": kinds,
        "kind_fractions": {k: (v / tot_kinds if tot_kinds else 0.0)
                           for k, v in kinds.items()},
        "collinear": {
            "n": len(collinear_turns),
            "max_turn_deg": (float(np.max(collinear_turns))
                             if collinear_turns else 0.0),
            "median_turn_deg": (float(np.median(collinear_turns))
                                if collinear_turns else 0.0),
            "turn_cap_deg": math.degrees(CT.COLLINEAR_TURN_MAX),
            "within_cap": all(t <= math.degrees(CT.COLLINEAR_TURN_MAX) + 1e-6
                              for t in collinear_turns),
        },
        "structure_part_offset": {
            "n": len(part_dists),
            "median_distance": (float(np.median(part_dists))
                                if part_dists else 0.0),
            "max_distance": (float(np.max(part_dists))
                             if part_dists else 0.0),
            "frac_ge_0_5": (float(np.mean([d >= 0.5 for d in part_dists]))
                            if part_dists else 0.0),
        },
        "edge_jaccard_mean": mean_jacc,
        "edge_jaccard_max": max_jacc,
    }

    #: v2.2 slot occupancy / std from the same views
    mats = {"BOUNDARY": [], "COLOUR": [], "SURFACE": [], "STRUCTURE": []}
    for pm in pms:
        for r in pm.readouts:
            for ch in mats:
                mats[ch].append(getattr(r, ch.lower()))
    slots: Dict[str, Any] = {}
    for ch, rows in mats.items():
        arr = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, READOUT_DIMS[ch]))
        idx = list(range(24, 39)) if ch == "BOUNDARY" else (
            list(range(54, 57)) if ch == "COLOUR" else (
                list(range(30, 33)) if ch == "SURFACE" else [3]))
        slots[ch] = {str(k): {"occupancy": float(np.mean(np.abs(arr[:, k]) > 1e-12)),
                              "mean": float(arr[:, k].mean()),
                              "std": float(arr[:, k].std()),
                              "min": float(arr[:, k].min()),
                              "max": float(arr[:, k].max())}
                     for k in idx if k < READOUT_DIMS[ch]}
    rep["slots"] = slots
    print(json.dumps(rep, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
