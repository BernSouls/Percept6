"""M37: the 40-cell structural digest, as a script anyone can re-run.

The same instrument M43 used (`nodes, edges, dense vectors per cell, flags at their shipped
values`), written down instead of living in one sandbox's `/tmp`: without it, "byte-identical on
the 40 cells" is a claim nobody can check, and a fix that moves a frame cannot be attributed.

WHAT IS RECORDED per cell, all of it a function of the shipped path only:

    nodes      the sorted pattern-node ids (`< DENSE_ID_BASE`) and their count
    edges      the sorted `(u, v, type)` triples of the view-graph and their count
    frames     `node_frames_keypoint` -> theta per node, rounded to 9 decimals, hashed -- the
               channel the M37/F2 fix moves
    dense      `place_record`'s dense layer: node count and a hash of the stacked vectors, or
               null when the layer is off

`--compare` prints the per-cell difference in the three channels separately, so a frame change
cannot hide inside a score change.

    python -m Topology.m37_digest --out /tmp/digest.json
    python -m Topology.m37_digest --compare /tmp/before.json /tmp/after.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

POOL = ("apple/4", "apple/8", "car/2", "car/4", "cow/1",
        "cow/5", "cup/3", "cup/8", "dog/10", "dog/6")
K_STORED = 4

_OBJECTS: Dict[str, Any] = {}


def _object_index() -> Dict[str, Any]:
    global _OBJECTS
    if _OBJECTS:
        return _OBJECTS
    from Topology import m38_views as M38
    for o in M38.M23.split_objects("DEV") + M38.M23.split_objects("FRESH"):
        _OBJECTS[str(o["key"])] = o
    return _OBJECTS


def _paths(key: str, view: str) -> str:
    obj = _object_index()[key]
    ref = str(obj["ref"])
    label = os.path.basename(ref).split("-")[0]
    d = os.path.dirname(ref)
    return os.path.join(d if os.path.isabs(d) else os.path.join(ROOT, d), "%s-%s.png" % (label, view))


def _stored_views(k: int = K_STORED) -> List[str]:
    from matching import placement_views as V
    return list(V.ladder(k))


def _hash_bytes(a: np.ndarray) -> str:
    return "%08x" % (zlib.crc32(np.ascontiguousarray(a).tobytes()) & 0xFFFFFFFF)


def _hash_objs(o: Any) -> str:
    return "%08x" % (zlib.crc32(repr(o).encode()) & 0xFFFFFFFF)


def cell_digest(key: str, view: str) -> Optional[Dict[str, Any]]:
    """One cell's three channels.  `None` when the image is not in the mirror."""
    from matching import placement_frontend as FE
    from matching import placement_edges as PE
    from matching.placement_join import DENSE_ID_BASE

    p = _paths(key, view)
    if not os.path.exists(p):
        return None
    img, g, side = FE.cell(p, "core")
    sub = g.subgraph
    nodes = sorted(int(n) for n in sub.nodes)
    pat = [n for n in nodes if n < int(DENSE_ID_BASE)]
    edges = sorted((int(u), int(v), str(t)) for (u, v, t) in sub.edges)
    frames, sig_of = PE.node_frames_keypoint(sub, img)
    rec = FE.place_record(p, "core")
    dense = rec.get("dense") or None
    out: Dict[str, Any] = {
        "key": "%s@%s" % (key, view),
        "n_nodes": len(nodes),
        "n_pattern": len(pat),
        "nodes": _hash_objs(pat),
        "n_edges": len(edges),
        "edges": _hash_objs(edges),
        "frames": _hash_objs({int(n): round(float(t), 9) for n, t in frames.items()}),
        "n_frames": len(frames),
        "dense": None,
    }
    if dense:
        vecs = np.asarray(dense.get("vectors", dense.get("v", ())), dtype=np.float64)
        out["dense"] = {"n": int(vecs.shape[0]) if vecs.ndim else 0,
                        "shape": list(vecs.shape), "hash": _hash_bytes(vecs)}
    return out


def run(out: str, dense: bool = False, limit: int = 0) -> Dict[str, Any]:
    from matching import placement_frontend as FE
    import parameters as P
    P.PLACEMENT_DENSE_FIELD = bool(dense)
    P.PLACEMENT_DENSE_JOIN = bool(dense)
    P.PLACEMENT_DOOR_DENSE_WIRING = bool(dense)
    FE.apply_recipe()
    cells: List[Dict[str, Any]] = []
    t0 = time.time()
    todo = [(k, v) for k in POOL for v in _stored_views()]
    if limit:
        todo = todo[:int(limit)]
    for i, (k, v) in enumerate(todo, 1):
        t = time.time()
        d = cell_digest(k, v)
        if d is not None:
            d["sec"] = round(time.time() - t, 2)
            cells.append(d)
        print("[%2d/%2d] %s@%s %s" % (i, len(todo), k, v,
                                      "missing" if d is None else
                                      "n=%d e=%d frames=%d"
                                      % (d["n_nodes"], d["n_edges"], d["n_frames"])),
              flush=True)
    res = {"cells": cells, "n": len(cells), "dense": bool(dense),
           "sec": round(time.time() - t0, 1)}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=0, sort_keys=True)
    print("wrote %s: %d cells in %.1f s" % (out, len(cells), res["sec"]))
    return res


def compare(a: str, b: str) -> Dict[str, Any]:
    A = {c["key"]: c for c in json.load(open(a))["cells"]}
    B = {c["key"]: c for c in json.load(open(b))["cells"]}
    keys = sorted(set(A) & set(B))
    diff: Dict[str, List[str]] = {"nodes": [], "edges": [], "frames": [], "dense": []}
    for k in keys:
        for ch in ("nodes", "edges", "frames"):
            if A[k][ch] != B[k][ch]:
                diff[ch].append(k)
        da, db = A[k].get("dense"), B[k].get("dense")
        if (None if not da else da.get("hash")) != (None if not db else db.get("hash")):
            diff["dense"].append(k)
    res = {"cells": len(keys), "only_a": sorted(set(A) - set(B)),
           "only_b": sorted(set(B) - set(A)),
           "diffs": {ch: {"n": len(v), "cells": v[:12]} for ch, v in diff.items()}}
    print(json.dumps(res, indent=2))
    return res


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--compare", nargs=2, default=None)
    a = ap.parse_args(argv)
    if a.compare:
        compare(a.compare[0], a.compare[1])
        return
    run(a.out or os.path.join(ROOT, ".cache", "m37_digest.json"), dense=a.dense, limit=a.limit)


if __name__ == "__main__":
    main()
