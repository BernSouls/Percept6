"""M40 Part 4: the flag-off structural digest, against the tip this mission branched from.

    python Topology/m40_digest.py --digest out.json     # hash every cell's structure

Ten objects x four views (the same 40 cells M34/M38/M39 hashed), built with EVERY M40 switch off
and hashed over
    the node count,
    every node's signature (class, hash, the quantised bins and the graded population),
    every edge with its class and its parameter bins,
    and the dense-layer census (0 rows flag-off).
Nothing here scores a pair: the digest is a fact about the cell, so it can be compared between two
trees without a number in between.

    git worktree add /tmp/wt_m40 229a808
    .venv/bin/python Topology/m40_digest.py --digest /tmp/m40_base.json            # in the worktree
    .venv/bin/python Topology/m40_digest.py --digest /tmp/m40_new.json             # here
    .venv/bin/python Topology/m40_digest.py --compare /tmp/m40_base.json /tmp/m40_new.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]


def _h(*parts: Any) -> str:
    m = hashlib.sha256()
    for p in parts:
        m.update(repr(p).encode())
    return m.hexdigest()


#: the digest set.  M34, M38 and M39 hashed TEN objects x FOUR views (40 cells); the same 40 are
#: hashed here so the string stays comparable across missions, and both trees hash the same 40.
N_OBJECTS = 10
N_VIEWS = 4


def _cells(n_objects: int = N_OBJECTS, n_views: int = N_VIEWS) -> List[Dict[str, Any]]:
    from Topology import m26_records as REC
    objs = list(REC.objects())[:int(n_objects)]
    views = list(REC.VIEWS)[:int(n_views)]
    return [{"key": str(o["key"]), "view": v, "path": REC.path_of(o, v)}
            for o in objs for v in views]


def digest_cell(path: str) -> Dict[str, Any]:
    """The cell's structure, hashed.  No score, no pair, no label."""
    import parameters as P
    from matching import placement_frontend as FE
    for flag in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING",
                 "PLACEMENT_DENSE_CONTENT_MATCH", "PLACEMENT_BAG_BSTAR_EDGES",
                 "PLACEMENT_SHAPE_SPANS"):
        try:
            setattr(P, flag, False)
        except Exception:                                     # pragma: no cover
            pass
    _img, g, _side = FE.cell(path, "m40digest")
    sub = g.subgraph
    nodes = sorted(int(n) for n in sub.nodes)
    sigs = []
    for n in nodes:
        ent = (g.sigs or {}).get(n)
        if ent is None:
            sigs.append((n, None))
            continue
        cls, sig = ent
        sigs.append((n, str(cls), str(getattr(sig, "hash_value", "")),
                     tuple(getattr(sig, "quantized", ()) or ()),
                     tuple(tuple(ax) for ax in (getattr(sig, "population", ()) or ()))))
    edges = []
    for x, y, et in sorted(sub.edges, key=lambda e: (int(e[0]), int(e[1]), str(getattr(e[2], "name", e[2])))):
        prm = (getattr(sub, "edge_params", {}) or {}).get((int(x), int(y), et))
        q = tuple(getattr(prm, "quantized", ()) or ()) if prm is not None else None
        edges.append((int(x), int(y), str(getattr(et, "name", et)), q))
    dense = int(len(getattr(sub, "dense_vectors", {}) or {}))
    return {"nodes": len(nodes), "edges": len(edges), "dense_vectors": dense,
            "digest": _h(nodes, sigs, edges, dense)[:16]}


def run(out_path: str, n_objects: int = N_OBJECTS, n_views: int = N_VIEWS) -> Dict[str, Any]:
    cells = _cells(n_objects, n_views)
    per: Dict[str, Any] = {}
    for i, c in enumerate(cells):
        d = digest_cell(c["path"])
        per["%s|%s" % (c["key"], c["view"])] = d
        if (i + 1) % 5 == 0:
            print(json.dumps({"done": i + 1, "of": len(cells)}), flush=True)
    agg = _h(*[(k, v["digest"]) for k, v in sorted(per.items())])[:16]
    out = {"cells": len(per), "digest": agg, "per_cell": {k: v["digest"] for k, v in per.items()},
           "structure": per}
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print(json.dumps({"cells": out["cells"], "digest": agg, "file": out_path}), flush=True)
    return out


def compare(a: str, b: str) -> Dict[str, Any]:
    A = json.load(open(a))
    B = json.load(open(b))
    diffs = [k for k in A["per_cell"] if A["per_cell"].get(k) != B["per_cell"].get(k)]
    out = {"base": {"cells": A["cells"], "digest": A["digest"]},
           "new": {"cells": B["cells"], "digest": B["digest"]},
           "diffs": len(diffs), "first": diffs[:5]}
    print(json.dumps(out, indent=1))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--digest", metavar="OUT")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "NEW"))
    ap.add_argument("--objects", type=int, default=N_OBJECTS)
    ap.add_argument("--views", type=int, default=N_VIEWS)
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.digest:
        run(a.digest, a.objects, a.views)
        return 0
    if a.compare:
        r = compare(*a.compare)
        return 0 if r["diffs"] == 0 else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
