"""M60 A4 -- does RECIPE change the census? One view, both modes."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import parameters as P
from eth80_frontend import build_graph

p = ROOT/"data/ETH-80-master/3/1/cow1-000-000.png"
img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)

def run(mode):
    if mode == "shipped":
        from matching.placement_frontend import RECIPE, RECIPE_EXTRA
        sw = dict(RECIPE); sw.update(RECIPE_EXTRA)
        sw["PLACEMENT_DENSE_FIELD"] = True; sw["PLACEMENT_DENSE_JOIN"] = True
        for k, v in sw.items():
            if hasattr(P, k): setattr(P, k, v)
    t0 = time.time()
    g = build_graph(img, "probe_"+mode)
    dt = time.time()-t0
    cls = {}
    for v in g.sigs.values(): cls[v[0]] = cls.get(v[0], 0)+1
    et = {}
    for _s,_d,e in g.subgraph.edges:
        k = "EDGE_"+str(getattr(e,"name",e)); et[k]=et.get(k,0)+1
    return {"mode": mode, "sec": round(dt,1), "n_nodes": len(g.sigs),
            "n_edges": len(g.subgraph.edges), "nodes": cls, "edges": et}

out = [run("shipped")]
print(json.dumps(out, indent=1))
