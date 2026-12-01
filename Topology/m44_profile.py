"""[M44 / 4] Where the 16 seconds of a pair go, with both view-graphs already built.

    python3 Topology/m44_profile.py            # profile the pinned same-object pair
    python3 Topology/m44_profile.py --pair 2   # any index into PAIRS

Stages timed separately: the cell lookup, the places-only view, the sparse alignment + its own
edge/node credit (one `joint_mcs` call), and the dense wiring credit with the mapping that call
produced.  Then a cProfile of the whole pair, top 18 by cumulative time.
"""
from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

DATA = os.path.join(ROOT, "data", "ETH-80-master")
PAIRS = [
    ("1/1/apple1-035-045.png", "1/1/apple1-022-000.png"),
    ("1/1/apple1-035-045.png", "1/2/apple2-035-045.png"),
    ("1/1/apple1-035-045.png", "4/1/cup1-035-045.png"),
]


def stages(qa: str, qb: str) -> dict:
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    t = {}
    t0 = time.time()
    qi, q, _sq = FE.cell(qa, "corepair")
    ri, r, _sr = FE.cell(qb, "corepair")
    t["cells (cached)"] = time.time() - t0
    t0 = time.time()
    qa_only, qb_only = PJ.places_only(q.subgraph), PJ.places_only(r.subgraph)
    t["places_only"] = time.time() - t0
    t0 = time.time()
    c = joint_mcs(qa_only, qb_only, q.sigs, r.sigs, placement_images=(qi, ri),
                  dense_wiring=(q.subgraph, r.subgraph))
    t["joint_mcs (sparse align + credit + wiring)"] = time.time() - t0
    t0 = time.time()
    PJ.dense_wiring_credit(q.subgraph, r.subgraph, dict(c.mapping))
    t["dense_wiring_credit (again, alone)"] = time.time() - t0
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, default=0)
    a = ap.parse_args()
    from matching import placement_frontend as FE
    from Topology import m39b_read as R
    R.set_arm("B")
    qa, qb = (os.path.join(DATA, p) for p in PAIRS[a.pair])
    FE.clear_cells()
    t0 = time.time()
    stages(qa, qb)                                   # cold: builds the two cells
    print("cold pair (both cells built): %.1f s" % (time.time() - t0))
    for k, v in stages(qa, qb).items():
        print("  %-46s %6.2f s" % (k, v))
    pr = cProfile.Profile()
    pr.enable()
    stages(qa, qb)
    pr.disable()
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(18)
    text = buf.getvalue().splitlines()
    print("\n".join(text[:34]))


if __name__ == "__main__":
    main()
