"""M48 / Step 3 -- THE VERTICAL SLICE, measured: does the pooled signature open candidate cells the
kernel's mask kept closed, and does opening them move a real pair score?

The seed is only meaningful if it changes the CANDIDATE SET the alignment sees, so the demo prints,
per pair: cells opened by the seed, how many of those the kernel had at zero, whether the alignment's
mapping changed, and the movement of `score_shipped`.  `--flag off` must be bit-identical to the
shipped pair score; `--flag on` is the slice.

    python3 Topology/m48_seed_demo.py --pairs pins --flag off
    python3 Topology/m48_seed_demo.py --pairs pins --flag on
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

DATA = os.path.join(ROOT, "data", "ETH-80-master")

PINS = [("1/1/apple1-035-045.png", "1/1/apple1-022-000.png", "same-object"),
        ("1/1/apple1-035-045.png", "1/2/apple2-035-045.png", "same-class"),
        ("4/1/cup1-035-045.png", "4/2/cup2-035-045.png", "same-class"),
        ("1/1/apple1-035-045.png", "4/1/cup1-035-045.png", "cross-class"),
        ("1/1/apple1-035-045.png", "2/1/car1-035-045.png", "cross-class")]


def _pair(qa: str, qb: str, seed: bool):
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import placement_matcher as PM
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight

    for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING"):
        setattr(P, n, False)
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.PLACEMENT_POOL_SEED = bool(seed)
    FE.clear_cells()
    before = dict(PM.FAILURES)
    t0 = time.time()
    q_img, q, _sq = FE.cell(qa, "corepair")
    r_img, r, _sr = FE.cell(qb, "corepair")
    c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                  placement_images=(q_img, r_img), dense_wiring=None)
    after = {k: v for k, v in PM.FAILURES.items()
             if int(v) != int(before.get(k, 0))}
    return float(c.score_shipped), after, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pins")
    ap.add_argument("--flag", default="off", choices=("off", "on"))
    a = ap.parse_args()
    seed = a.flag == "on"
    rows = []
    print("%-12s %-14s %-8s %-8s %-8s %s" % ("label", "score", "seeded", "pairs", "secs", "failures"))
    for pa, pb, label in PINS:
        sc, fail, t = _pair(os.path.join(DATA, pa), os.path.join(DATA, pb), seed)
        print("%-12s %.9f %-8s %-8s %.1f  %s"
              % (label, sc, fail.get("pool_seed_cells", 0), fail.get("pool_seed_pairs", 0), t,
                 {k: v for k, v in fail.items() if "seed" in k or k in ("rescored", "fell_back")}))
        rows.append({"pair": "%s x %s" % (pa, pb), "label": label, "seed": seed, "score": sc,
                     "failures": fail})
    out = os.path.join(ROOT, "Topology", "results", "m48_seed_demo_%s.json" % a.flag)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
