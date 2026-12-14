"""M64-C / C0c -- RE-RUN the node and edge census on FRESH builds.

WHY.  The earlier arm results (D14 instrument, D18 shift, D21/D23) were measured
under the F5 cache-key defect: the arm flags were absent from
`_FRONTEND_SWITCHES`, so flipping them did NOT move the graph cache key, and a
cached graph built under one value was served under another.  F6 is the
symptom: D14's elongation veto fired 41,168 times, yet the node count stayed
identical (42,030) -- either a stale cached graph was served or something
downstream removes the peaks.  C0a/C0b fixed the key; this script re-runs the
census on FRESH builds (one cache dir per arm config, cleared before each) so
the arm's true effect on the graph is measured, not a stale cache hit.

ARMS (all default OFF, bit-identical to shipped):
  D14  ORIENTATION_ELONG_ABSENT_EMIT              (lenses/base.py)
  D18  CHROMATIC_OPPONENT_LINEARIZED               (perception/observation_2d.py)
      CHROMATIC_COMBINED_SIMPLE_RETAINED           (both flags -- "both arms")
  D21  CHROMATIC_WINNER_SYMMETRIC                  (structural arm)
  D23  CHROMATIC_WINNER_SYMMETRIC                  (same flag; D23 = NOT-A-BUG
                                                   conclusion that ON==OFF)

CONFIGS: BASELINE (all OFF), D14, D18, D21 (==D23).  For each of the 16 DEV
query objects, build a FRESH graph and record node count, edge count, and the
edge-kind breakdown.  DONE = census table before/after per arm; every earlier
arm result is marked "re-run".

    python work/tools/m64_c0c_census.py            # run all configs
    python work/tools/m64_c0c_census.py --status   # what is on disk

Resumable: each (config, obj) result is appended to the JSON as it completes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = str(ROOT / "Topology" / "m64_c0c_census.json")
CORPUS = ROOT / "data" / "ETH-80-master"

DEV_OBJS = ['apple/1', 'apple/2', 'car/1', 'car/2', 'cow/1', 'cow/2', 'cup/1', 'cup/2',
            'dog/1', 'dog/2', 'horse/1', 'horse/2', 'pear/1', 'pear/2', 'tomato/1', 'tomato/2']

#: The arm configurations.  Each is a dict of parameter-name -> value to set ON.
CONFIGS = {
    "BASELINE": {},
    "D14": {"ORIENTATION_ELONG_ABSENT_EMIT": True},
    "D18": {"CHROMATIC_OPPONENT_LINEARIZED": True,
            "CHROMATIC_COMBINED_SIMPLE_RETAINED": True},
    "D21": {"CHROMATIC_WINNER_SYMMETRIC": True},
    "D23": {"CHROMATIC_WINNER_SYMMETRIC": True},
}


def _image_path(obj: str) -> str:
    import m58_labels as LB
    return LB.image_path(CORPUS, obj, view="000-000")


def _edge_kinds(sg) -> Dict[str, int]:
    ec: Counter = Counter()
    for _src, _dst, et in sg.edges:
        ec["EDGE_" + str(getattr(et, "name", et))] += 1
    return dict(sorted(ec.items()))


def _build_one(config: str, obj: str, flags: Dict[str, bool]) -> Dict[str, Any]:
    """Build a FRESH graph for (config, obj) and return the census."""
    import parameters as P
    import eth80_frontend as FE
    import matching.placement_cache as GC
    import matching.placement_frontend as PFE

    # fresh cache dir per config so no stale entry is served
    cache = "/tmp/m64_c0c_%s" % config
    os.environ["PLACEMENT_GRAPH_CACHE"] = cache
    GC.CACHE_DIR = cache
    os.makedirs(cache, exist_ok=True)
    PFE.clear_cells()

    # set the arm flags
    saved = {k: getattr(P, k) for k in flags}
    for k, v in flags.items():
        setattr(P, k, v)

    # Phase 1.2(a): apply the shipped recipe so the census is authoritative
    # under RECIPE ON (the harness/matcher default).  The recipe reads the
    # flags just set above.
    PFE.apply_recipe()

    try:
        img = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(
            _image_path(obj)).convert("RGB"), dtype=np.uint8)
        t0 = time.time()
        g = FE.build_graph(img, "m64c0c_%s_%s" % (config, obj))
        sg = g.subgraph
        sec = time.time() - t0
        return {
            "config": config, "obj": obj,
            "n_nodes": len(sg.nodes), "n_edges": len(sg.edges),
            "edge_kinds": _edge_kinds(sg),
            "sec": round(sec, 1),
        }
    finally:
        for k, v in saved.items():
            setattr(P, k, v)
        PFE.clear_cells()


def run() -> Dict[str, Any]:
    out: Dict[str, Any] = {"configs": {}, "resumed_from": None}
    # resume: load existing
    if os.path.exists(OUT):
        try:
            out = json.load(open(OUT))
        except Exception:
            out = {"configs": {}}
        out.setdefault("configs", {})

    for config, flags in CONFIGS.items():
        done = out["configs"].setdefault(config, {"rows": {}, "done": False})
        for obj in DEV_OBJS:
            if obj in done["rows"]:
                continue
            r = _build_one(config, obj, flags)
            done["rows"][obj] = r
            print("  %-8s %-9s nodes=%-5d edges=%-5d %.1fs"
                  % (config, obj, r["n_nodes"], r["n_edges"], r["sec"]),
                  flush=True)
            _atomic(OUT, out)
        done["done"] = True
        _atomic(OUT, out)
        print("== %s done (%d objects) ==" % (config, len(done["rows"])), flush=True)

    # summary: per config, pooled node/edge totals + per-kind
    out["summary"] = {}
    for config, d in out["configs"].items():
        rows = d["rows"]
        if not rows:
            continue
        n_nodes = sum(r["n_nodes"] for r in rows.values())
        n_edges = sum(r["n_edges"] for r in rows.values())
        kinds: Counter = Counter()
        for r in rows.values():
            for k, v in r["edge_kinds"].items():
                kinds[k] += v
        out["summary"][config] = {
            "n_objects": len(rows),
            "pooled_nodes": n_nodes,
            "pooled_edges": n_edges,
            "pooled_edge_kinds": dict(sorted(kinds.items())),
        }
    _atomic(OUT, out)
    print("\n== SUMMARY (pooled over %d DEV objects) ==" % len(DEV_OBJS))
    for config, s in out["summary"].items():
        print("  %-8s nodes=%-6d edges=%-6d" % (config, s["pooled_nodes"], s["pooled_edges"]))
    return out


def _atomic(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=float)
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.status:
        if os.path.exists(OUT):
            d = json.load(open(OUT))
            for c, v in d.get("configs", {}).items():
                print("%s: %d/%d done" % (c, len(v.get("rows", {})), len(DEV_OBJS)))
        else:
            print("no census on disk")
        return 0
    run()
    return 0


if __name__ == "__main__":
    main()
