"""M45 / steps 1-2 -- the five pinned pairs: is one alignment enough, and what does a pair cost.

THE THREE CONFIGURATIONS, and why there are three.

  * `pin`   -- the shipped configuration the tests pin: the three dense flags OFF, everything else
               as shipped (the graded populations are part of the shipped recipe since M38).  This
               is the control that the harness is the shipped path: it must reproduce the pinned
               number bit for bit.
  * `dense` -- the dense layer ON, graded populations OFF.  Arms A and B share it: A is the same
               cells read through `places_only` with no wiring, B is the same cells with the wiring.
               (M44's `set_arm` gives arms A and B exactly these flags.)
  * `pop`   -- the dense layer ON and the graded populations ON (arm C).  Its own cells, because the
               population vector is part of the node signature, so C's alignment is a different
               question.

WHAT IS PROVEN HERE.  arm A == the pinned number on the dense cells would show the M37 invariant on
this configuration; arm B asked twice in one process shows the alignment memo (M45/1) returning the
same floats; and the timings say what a pair costs with and without the reuse.

    python3 Topology/m45_pins.py                (writes /tmp/m45_pins.json)
    python3 Topology/m45_pins.py --pairs 2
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
DENSE = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")

PINNED = [
    ("1/1/apple1-035-045.png", "1/1/apple1-022-000.png", 0.33252895308080127, "same-object"),
    ("1/1/apple1-035-045.png", "1/2/apple2-035-045.png", 0.30850684850618254, "same-class"),
    ("4/1/cup1-035-045.png", "4/2/cup2-035-045.png", 0.41282112801567261, "same-class"),
    ("1/1/apple1-035-045.png", "4/1/cup1-035-045.png", 0.2897981629342159, "cross-class"),
    ("1/1/apple1-035-045.png", "2/1/car1-035-045.png", 0.29666107423659804, "cross-class"),
]


def cells(qa: str, qb: str, *, dense: bool, populations: bool):
    """Build (or reuse) the two cells under one configuration, with the matcher flags pinned."""
    import parameters as P
    from matching import placement_frontend as FE
    for n in DENSE:
        setattr(P, n, bool(dense))
    P.PLACEMENT_GRADED_POPULATIONS = bool(populations)
    FE.clear_cells()
    q_img, q, _sq = FE.cell(qa, "corepair")
    r_img, r, _sr = FE.cell(qb, "corepair")
    flags = FE.matcher_flags(0.5)
    for k, v in flags.items():
        setattr(P, k, v)
    return (q_img, q, r_img, r)


def score(cellpair, *, wiring: bool):
    """One score from cells that are already built; returns (score, seconds, dense record)."""
    import parameters as P
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    q_img, q, r_img, r = cellpair
    joint = None
    if wiring:
        qj = getattr(PJ.places_only(q.subgraph), "pre_join", None) or q.subgraph
        rj = getattr(PJ.places_only(r.subgraph), "pre_join", None) or r.subgraph
        joint = (qj, rj)
    t0 = time.time()
    c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                  placement_images=(q_img, r_img), dense_wiring=joint)
    return float(c.score_shipped), time.time() - t0, (c.dense_record or {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=0)
    a = ap.parse_args()
    from matching import joint_mcs as JM
    rows = []
    for pa, pb, pin, label in (PINNED[:a.pairs] if a.pairs else PINNED):
        qa, qb = os.path.join(DATA, pa), os.path.join(DATA, pb)
        JM._ALIGN_MEMO.clear()
        JM._ALIGN_MEMO_STATS.update({"hits": 0, "misses": 0})
        # ---- the control: the shipped configuration, dense layer off
        cpin = cells(qa, qb, dense=False, populations=bool(__import__("parameters").PLACEMENT_GRADED_POPULATIONS))
        pin_score, t_pin, _ = score(cpin, wiring=False)
        # ---- arms A and B share these cells and this alignment
        cdense = cells(qa, qb, dense=True, populations=False)
        armA, tA, _ = score(cdense, wiring=False)
        armB_cold, tB_cold, rb = score(cdense, wiring=True)
        armB_warm, tB_warm, _ = score(cdense, wiring=True)
        # ---- arm C: its own cells (populations change the signatures)
        cpop = cells(qa, qb, dense=True, populations=True)
        armC, tC, rc = score(cpop, wiring=True)
        row = {"pair": "%s x %s" % (pa, pb), "label": label,
               "pin_control": pin_score, "pin_expected": pin,
               "pin_delta": pin_score - pin,
               "armA": armA, "armB": armB_cold, "armB_warm": armB_warm, "armC": armC,
               "t_pin": round(t_pin, 2), "t_armA": round(tA, 2),
               "t_armB_cold": round(tB_cold, 2), "t_armB_warm": round(tB_warm, 2),
               "t_armC": round(tC, 2),
               "coverage_B": round(float(rb.get("coverage", {}).get("mean", 0.0)), 4),
               "coverage_C": round(float(rc.get("coverage", {}).get("mean", 0.0)), 4)}
        print(json.dumps(row), flush=True)
        rows.append(row)
    json.dump({"rows": rows, "memo": dict(JM._ALIGN_MEMO_STATS)},
              open("/tmp/m45_pins.json", "w"), indent=1)
    print("\nmemo:", dict(JM._ALIGN_MEMO_STATS))
    print("pinned control reproduced bit for bit: %s"
          % all(r["pin_control"] == r["pin_expected"] for r in rows))
    print("arm B repeatable (memo warm == cold): %s"
          % all(r["armB_warm"] == r["armB"] for r in rows))
    print("mean pair time: armA %.2f s, armB cold %.2f s, armB warm %.2f s, armC %.2f s"
          % (sum(r["t_armA"] for r in rows) / len(rows),
             sum(r["t_armB_cold"] for r in rows) / len(rows),
             sum(r["t_armB_warm"] for r in rows) / len(rows),
             sum(r["t_armC"] for r in rows) / len(rows)))


if __name__ == "__main__":
    main()
