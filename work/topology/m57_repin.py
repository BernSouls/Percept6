"""M57 RE-PIN -- the frozen pins the repair moves, re-measured rather than assumed.

Four shipped pins are bit-exact assertions on the same pair
(`apple1-035-045` x `apple1-022-000`, same object, 035-045 query view).  They were frozen under
the M54 configuration, and the whole point of an M57 repair is that the graph the matcher reads
changed, so those pins MUST move.  This script measures them under

    m57_historical   (the /255 chromatic bank, colour texture boundary, RegionShape as material)
    m57_repaired     (B3.1 + B3.2 + B3.3, the frame sigma unchanged)

and prints the values the test files have to carry, with the delta.  It does not touch the tests.

Also reports the node/edge census of the three pinned images, because a repair that changes no
node count cannot be the reason a pin moved.

Run:  .venv/bin/python work/topology/m57_repin.py [--write] [--pins-only]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

import m57_bench as B

#: the four pins, as the test files write them
PINS = {
    "shipped_same_object": ("data/ETH-80-master/1/1/apple1-035-045.png",
                            "data/ETH-80-master/1/1/apple1-022-000.png", 0.3241486437395313),
    "shipped_same_class": ("data/ETH-80-master/1/1/apple1-035-045.png",
                           "data/ETH-80-master/1/2/apple2-035-045.png", 0.2982956593527176),
    "shipped_cup_same_class": ("data/ETH-80-master/4/1/cup1-035-045.png",
                               "data/ETH-80-master/4/2/cup2-035-045.png", 0.41213716145792983),
}


def main() -> None:
    write = "--write" in sys.argv
    out = {"pins": {}, "census": {}}
    for name, (q, r, old) in PINS.items():
        row = {"paths": [q, r], "m54_pin": old}
        for arm in ("m57_historical", "m57_repaired"):
            got = B.score_pair(arm, str(ROOT / q), str(ROOT / r), details=True)
            row[arm] = {"score": float(got["score"]),
                        "nA": got["nA"], "nB": got["nB"],
                        "n_mapped": got["n_mapped"],
                        "node_credit": got["node_credit"],
                        "edge_credit": got["edge_credit"]}
            print(f"{name:24s} {arm:15s} {got['score']:.10f}  "
                  f"(M54 {old:.10f}, d={got['score']-old:+.6e})  "
                  f"nodes {got['nA']}/{got['nB']}  edges_credit {got['edge_credit']:.1f}",
                  flush=True)
        out["pins"][name] = row
        print(f"{name:24s} DELTA historical->repaired = "
              f"{row['m57_repaired']['score'] - row['m57_historical']['score']:+.6e}\n", flush=True)
    # census of the three images (graphs are cached by digest, so this is cheap after the above)
    if "--pins-only" not in sys.argv:
        for name, (q, r, _old) in PINS.items():
            cen = {}
            for arm in ("m57_historical", "m57_repaired"):
                img, g, _s = B._cook_graph(arm, str(ROOT / q))
                cen[arm] = {"nodes": int(len(g.subgraph.nodes)),
                            "edges": int(len(g.subgraph.edges))}
                print(f"census {name:24s} {arm:15s} nodes={cen[arm]['nodes']} "
                      f"edges={cen[arm]['edges']}", flush=True)
            out["census"][name] = cen
    if write:
        p = ROOT / "Topology" / "m57_repin.json"
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
