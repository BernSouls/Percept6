"""M43 / 2a: does dropping Boundary or Position cost the MARGIN?

The rule, written before the run: a same-view pair and a near-view pair (22 deg) are scored on the
same three objects with the classes KEPT and with them DROPPED, and the paired difference of the
margin (same-view minus near-view, and the margin to an impostor) is reported.  A class that carries
unique signal makes the margin FALL when it is dropped; one that carries none leaves it where it was.

    python Topology/m43_classdrop.py --run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

OUTDIR = os.path.join(ROOT, ".cache", "m43_fidelity")
OBJECTS = ("apple/4", "car/2", "cow/1", "cup/3", "dog/10")
IMPOSTOR = {"apple/4": "apple/8", "car/2": "car/4", "cow/1": "cow/5",
            "cup/3": "cup/8", "dog/10": "dog/6"}
CONDITIONS = ((), ("Boundary",), ("Position",), ("Onset", "Color"), ("Boundary", "Position"))


def _path(key: str, view: str) -> str:
    from Topology import m38_views as M38
    for o in M38.M23.split_objects("DEV") + M38.M23.split_objects("FRESH"):
        if str(o["key"]) == key:
            ref = str(o["ref"])
            label = os.path.basename(ref).split("-")[0]
            d = os.path.dirname(ref)
            return os.path.join(d if os.path.isabs(d) else os.path.join(ROOT, d),
                                "%s-%s.png" % (label, view))
    raise KeyError(key)


def run() -> None:
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    import matching.joint_mcs as JM
    os.makedirs(OUTDIR, exist_ok=True)
    fp = os.path.join(OUTDIR, "classdrop.jsonl")
    with open(fp, "w") as fh:
        for key in OBJECTS:
            for cond in CONDITIONS:
                P.VIEWGRAPH_DROP_CLASSES = tuple(cond)
                P.PLACEMENT_DENSE_FIELD = True
                P.PLACEMENT_DENSE_JOIN = True
                P.PLACEMENT_DOOR_DENSE_WIRING = True
                FE.apply_recipe()
                for k, v in FE.matcher_flags(float(shipped_weight())).items():
                    setattr(P, k, v)
                P.MATCH_PRUNE_BY_CONTENT = True
                P.MATCH_PRUNE_TOP_K = 8
                P.MATCH_PRUNE_DENSE_TOP_M = 0
                P.MATCH_ALIGN_SPARSE = True
                FE.clear_cells()
                ia, ga, _ = FE.cell(_path(key, "090-022"), "core")
                ib, gb, _ = FE.cell(_path(key, "090-000"), "core")
                ic, gc, _ = FE.cell(_path(IMPOSTOR[key], "090-022"), "core")

                def sc(g1, g2, i1, i2):
                    return float(JM.joint_mcs(g1.subgraph, g2.subgraph, g1.sigs, g2.sigs,
                                              placement_images=(i1, i2)).score_shipped)
                rec = {"object": key, "drop": list(cond),
                       "nodes": [len(ga.subgraph.nodes), len(gb.subgraph.nodes)],
                       "near_view": sc(ga, gb, ia, ib),        # 22 deg apart, same object
                       "same_view": sc(ga, ga, ia, ia),        # the view against itself
                       "impostor": sc(ga, gc, ia, ic)}
                rec["margin_same_minus_near"] = rec["same_view"] - rec["near_view"]
                rec["margin_true_minus_impostor"] = rec["near_view"] - rec["impostor"]
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(rec, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.run:
        run()


if __name__ == "__main__":
    main()
