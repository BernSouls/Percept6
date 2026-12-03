"""M57 / B3.2 + B3.3 -- WHAT THE BINDER AND THE TEXTURE LENS ACTUALLY MEASURE.

Two questions, answered on the SAME graphs the shipped read builds, with and without each repair:

B3.2 (RegionShape in the material-discontinuity edge).  The edge compared a REGION_SHAPE tail
(..., area, elong, sym, axis, fold) slot-by-slot against a SURFACE_PATCH prefix
(shape, lum, hue_circ, sat) and a TEXTURE's (roughness, isotropy): slot 0 was read as a "texture
richness" and slot 1 as a "luminance", so the shape's SYMMETRY SCORE entered as a surface
roughness and its symmetry AXIS as a hue.  Reported here: the per-lens endpoint census of the
TEXTURE_BOUNDARY_EDGE channel, and the edge count of that channel, with the mapping OFF and ON.

B3.3 (the texture boundary measures colour).  Every `TextureBoundary` emission carries eight
slots; the two that were supposed to name a texture step (`dtheta`, `dlogsf`) were read from the
opponent planes -- `dtheta` was the DIRECTION OF THE COLOUR DIFFERENCE across the boundary and the
"scale" slot was the log ratio of the two flanks' LUMINANCE.  Reported here: the distribution of
those two slots, the share of emissions whose "texture" slots are in fact explained by colour,
and the same numbers under the repaired lens.

Run:  .venv/bin/python work/topology/m57_b32_b33_binder.py [--write]
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

import m57_bench as B

IMAGES = ("pear/2", "dog/5", "tomato/1", "car/10", "apple/1", "cup/2")


def _edge_class_counts(graph, edge_type: str) -> collections.Counter:
    """Endpoint lens classes of one edge channel, as (class_a, class_b) pairs.

    An `EdgeType` is an IntEnum, so `str(et)` is `"EdgeType.X"` and never the bare name; the
    comparison is made on `getattr(et, "name", str(et))` so either a name or an enum is accepted.
    """
    from core.types import EdgeType
    want = getattr(EdgeType, edge_type, None)
    sigs = getattr(graph, "sigs", {}) or {}
    sub = graph.subgraph if hasattr(graph, "subgraph") else graph
    cls = collections.Counter()
    for x, y, et in sub.edges:
        if want is None:
            if getattr(et, "name", str(et)) != edge_type:
                continue
        elif et != want:
            continue
        a = sigs.get(x)
        b = sigs.get(y)
        a = str(a[0]) if a else "?"
        b = str(b[0]) if b else "?"
        cls[tuple(sorted((a, b)))] += 1
    return cls


def _tb_slots(graph) -> dict:
    """The per-slot value histograms of every TextureBoundary node."""
    sigs = getattr(graph, "sigs", {}) or {}
    rows = []
    for n in sorted(sigs):
        ent = sigs[n]
        if not isinstance(ent, (tuple, list)) or len(ent) < 2:
            continue
        if str(ent[0]) != "TextureBoundary":
            continue
        q = getattr(ent[1], "quantized", ())
        if q and len(q) >= 8:
            rows.append([float(v) for v in q[:8]])
    return rows


def _describe(rows):
    import numpy as np
    if not rows:
        return {"n": 0}
    a = np.asarray(rows, dtype=float)
    names = ["arc_pos", "dtheta", "dlogsf", "d_contrast", "d_ori", "lum_dist",
             "conc_a", "conc_b"]
    out = {"n": int(a.shape[0])}
    for i, nm in enumerate(names):
        col = a[:, i]
        out[nm] = {"mean": float(col.mean()), "p50": float(np.percentile(col, 50)),
                   "p90": float(np.percentile(col, 90)),
                   "n_unique": int(len(set(col.tolist())))}
    # the diagnostic the mission names: does a "texture" measurement move with COLOUR?
    # dtheta/dlogsf are the two slots that are supposed to be texture; d_ori is the opponent
    # vector distance.  A texture boundary measured on colour shows dtheta ~ a constant (the
    # colour difference has one direction) and dlogsf tracking |luminance step|.
    out["dtheta_frac_below_1bin"] = float((a[:, 1] <= 1.0).mean())
    out["dlogsf_frac_below_1bin"] = float((a[:, 2] <= 1.0).mean())
    # A texture boundary must be able to exist WITHOUT a colour step: the share of emissions
    # whose colour vector distance (slot 4, `d_ori`) is at its floor while the shape-derived
    # slots are not.  `d_ori` is the opponent-vector distance across the boundary, in [0, 1];
    # under the historical arm that quantity was the ONLY thing the two divergence slots could
    # see, so the count of pure-texture emissions was structurally zero.
    out["n_colour_free"] = int((a[:, 4] <= 0.5).sum())
    out["n_colour_strong"] = int((a[:, 4] >= 3.0).sum())
    return out


def main() -> None:
    write = "--write" in sys.argv
    out = {"images": list(IMAGES), "arms": {}}
    for arm in ("m57_historical", "m57_repaired"):
        per_image = {}
        tot_edges = collections.Counter()
        all_rows = []
        for key in IMAGES:
            path = B.stored_view_path(key)
            img, g, _side = B._cook_graph(arm, path)
            cnt = _edge_class_counts(g, "TEXTURE_BOUNDARY_EDGE")
            tot_edges.update(cnt)
            rows = _tb_slots(g)
            all_rows.extend(rows)
            per_image[key] = {
                "nodes": int(len(g.subgraph.nodes)),
                "edges": int(len(g.subgraph.edges)),
                "texture_boundary_nodes": len(rows),
                "texture_boundary_edges": int(sum(cnt.values())),
                "region_shape_endpoint_edges": int(sum(
                    v for (a, b), v in cnt.items() if "RegionShape" in (a, b))),
                "tb_slots": _describe(rows),
            }
            print(f"{arm:15s} {key:9s} nodes={per_image[key]['nodes']:5d} "
                  f"TB_edges={per_image[key]['texture_boundary_edges']:4d} "
                  f"(RegionShape endpoints "
                  f"{per_image[key]['region_shape_endpoint_edges']:4d})", flush=True)
        out["arms"][arm] = {
            "per_image": per_image,
            "endpoint_pairs": {f"{a}|{b}": int(v) for (a, b), v in sorted(tot_edges.items())},
            "tb_slots_pooled": _describe(all_rows),
        }
    # the headline comparison
    h = out["arms"]["m57_historical"]
    r = out["arms"]["m57_repaired"]
    print("\n== B3.2: RegionShape as an endpoint of the material-discontinuity edge")
    print(f"   historical: {sum(v['region_shape_endpoint_edges'] for v in h['per_image'].values())} edges")
    print(f"   repaired  : {sum(v['region_shape_endpoint_edges'] for v in r['per_image'].values())} edges")
    print("\n== B3.3: the two 'texture' slots of every TextureBoundary emission")
    for arm, d in (("historical (colour flanks)", h["tb_slots_pooled"]),
                   ("repaired (oriented energy)", r["tb_slots_pooled"])):
        print(f"   {arm:28s} n={d['n']:4d}  dtheta p50={d['dtheta']['p50']:.2f} "
              f"(<=1 bin: {d['dtheta_frac_below_1bin']:.2f})  "
              f"dlogsf p50={d['dlogsf']['p50']:.2f} (<=1 bin: {d['dlogsf_frac_below_1bin']:.2f})")
    if write:
        p = ROOT / "Topology" / "m57_b32_b33_binder.json"
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
