"""M60 PART 2b -- does the family fix move Contour/Junction/CurveComplex off zero?

Measures, per DEV view: the three node counts, the three dead edge kinds' emitter
counts, and every other node/edge kind so a side-effect cannot hide.  Also counts
the orientation family so the admission rule is visible in the numbers.
"""
from __future__ import annotations
import collections, glob, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eth80_frontend import build_graph

WANT_NODES = ("Contour", "Junction", "CurveComplex", "Orientation", "OrientationPol")
DEAD_EDGES = ("CONTOUR_CONTINUITY", "ORIENTATION_JUNCTION", "CURVE_CONTAINMENT")


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "data/ETH-80-master/*/*/*-000-000.png")))
    rows = []
    on = collections.Counter(); oe = collections.Counter()
    for p in paths:
        g = build_graph(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), "p2b")
        cls = collections.Counter(v[0] for v in g.sigs.values())
        sg = g.subgraph
        ec = collections.Counter()
        for e in sg.edges:
            ep = sg.edge_params.get(e)
            if ep is not None:
                ec[str(ep.class_)] += 1
        r = {"view": Path(p).name,
             "nodes": {k: int(cls.get(k, 0)) for k in WANT_NODES},
             "dead_edges": {k: int(ec.get(k, 0)) for k in DEAD_EDGES},
             "n_nodes": len(g.sigs), "n_edges": len(sg.edges),
             "skipped_lenses": list(g.skipped_lenses or [])}
        rows.append(r)
        for k, v in cls.items(): on[k] += v
        for k, v in ec.items(): oe[k] += v
    out = {"views": rows,
           "all_node_kinds": dict(sorted(on.items(), key=lambda x: -x[1])),
           "all_edge_kinds": dict(sorted(oe.items(), key=lambda x: -x[1])),
           "verdict": {
               "contour_total": sum(r["nodes"]["Contour"] for r in rows),
               "junction_total": sum(r["nodes"]["Junction"] for r in rows),
               "curve_total": sum(r["nodes"]["CurveComplex"] for r in rows),
               "dead_edge_totals": {k: sum(r["dead_edges"][k] for r in rows) for k in DEAD_EDGES}}}
    (ROOT / "Topology" / "m60_part2b_after.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(r["view"], r["nodes"], r["dead_edges"], "skip=", r["skipped_lenses"], flush=True)
    print("\nVERDICT:", json.dumps(out["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
