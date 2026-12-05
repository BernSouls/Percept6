"""M60 A3 -- count by EdgeType, not by edge_params (params cover only param-carrying edges)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eth80_frontend import build_graph

img = np.asarray(Image.open(ROOT/"data/ETH-80-master/3/1/cow1-000-000.png").convert("RGB"), dtype=np.uint8)
g = build_graph(img, "a3c")
sg = g.subgraph
by_type = {}
for src, dst, et in sg.edges:
    k = "EDGE_" + str(getattr(et, "name", et))
    by_type[k] = by_type.get(k, 0) + 1
print(json.dumps({"n_nodes": len(sg.nodes), "n_edges": len(sg.edges),
                  "TOPOLOGY": by_type.get("EDGE_TOPOLOGY", 0),
                  "DEGREE": by_type.get("EDGE_DEGREE", 0),
                  "CONTACT": by_type.get("EDGE_CONTACT", 0),
                  "n_edge_kinds": len(by_type)}, indent=1))
