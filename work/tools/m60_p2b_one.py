"""M60 PART 2b -- time ONE view's graph build under the family fix.

Run per view in its own process so a blow-up costs one view, not the sweep:

    python work/tools/m60_p2b_one.py <path> [timeout_s]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eth80_frontend import build_graph  # noqa: E402


def main() -> int:
    p = sys.argv[1]
    t0 = time.time()
    g = build_graph(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), "p2bone")
    el = time.time() - t0
    cls = {}
    for v in g.sigs.values():
        cls[v[0]] = cls.get(v[0], 0) + 1
    sg = g.subgraph
    ec = {}
    # [M60 / AUDIT A3] Count by EDGE TYPE, not by edge_params. edge_params only
    # carries the edges that have arrangement parameters, so a type present without
    # params (TOPOLOGY, DEGREE, CONTACT) counted as ZERO here while the subgraph
    # held it -- which is how a working channel looked dead during this audit.
    for src, dst, et in sg.edges:
        k = "EDGE_" + str(getattr(et, "name", et))
        ec[k] = ec.get(k, 0) + 1
    print(json.dumps({"view": Path(p).name, "sec": round(el, 1),
                      "n_nodes": len(g.sigs), "n_edges": len(sg.edges),
                      "nodes": cls, "edges": ec,
                      "skipped": list(g.skipped_lenses or [])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
