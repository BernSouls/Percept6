"""dense_audit / a4 -- the fixed dense arm, measured before and after.

THREE CONFIGURATIONS, all through the shipped door:

    A        sparse: no dense layer at all (the counts and the graph are the shipped ones)
    B_old    the dense layer as it ships: wired credit blended into the score, mass included
             (`PLACEMENT_DOOR_DENSE_WIRING = True`)
    B_new    the fix: the dense layer's evidence enters the SEED MATRIX of the alignment, the score
             is the sparse formula and no dense mass is charged
             (`PLACEMENT_DENSE_IN_MATCH = True`, `PLACEMENT_DOOR_DENSE_WIRING = False`)

WHAT MUST HOLD, stated before the run:

  * the shipped configuration (A and B_old) does not move: the five pinned sparse values stay
    bit-identical while `PLACEMENT_DENSE_IN_MATCH` is off.
  * for B_new, the pinned ORDERING must hold on the same-object query:
    same-object > same-class > best cross-class.
  * on the 13-cell set, the arm that ranks the true object higher is the better arm; ties are
    reported as ties.

    python3 dense_audit/a4_fix_eval.py --pins        (the five pinned pairs, three configs)
    python3 dense_audit/a4_fix_eval.py --cells 13    (A against B_new on the audit cells)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

DATA = os.path.join(ROOT, "data", "ETH-80-master")
OUT_PINS = os.path.join(ROOT, "Topology", "dense_audit", "a4_pins.json")
OUT_CELLS = os.path.join(ROOT, "Topology", "dense_audit", "a4_cells.jsonl")

PINNED = [
    ("1/1/apple1-035-045.png", "1/1/apple1-022-000.png", 0.33252895308080127, "same-object"),
    ("1/1/apple1-035-045.png", "1/2/apple2-035-045.png", 0.30850684850618254, "same-class"),
    ("4/1/cup1-035-045.png", "4/2/cup2-035-045.png", 0.41282112801567261, "same-class"),
    ("1/1/apple1-035-045.png", "4/1/cup1-035-045.png", 0.2897981629342159, "cross-class"),
    ("1/1/apple1-035-045.png", "2/1/car1-035-045.png", 0.29666107423659804, "cross-class"),
]


def _flags(dense: bool, wiring: bool, in_match: bool) -> None:
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN"):
        setattr(P, n, bool(dense))
    P.PLACEMENT_DOOR_DENSE_WIRING = bool(wiring)
    P.PLACEMENT_DENSE_IN_MATCH = bool(in_match)
    #: the graded populations are part of the SHIPPED recipe since M38: leaving them at their
    #: declared value is what makes this harness the pinned path (setting them off moves the sparse
    #: pinned score from 0.33252895308080127 to 0.33493856872818834).
    P.GREY_FORM = "linear"
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.PLACEMENT_DENSE_CORRESPONDENCE = "anchor"
    P.PLACEMENT_DENSE_CHARGE_PAIRED = True
    FE.clear_cells()


def _score(qa: str, rb: str, *, dense: bool, wiring: bool, in_match: bool):
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    _flags(dense, wiring, in_match)
    q_img, q, _sq = FE.cell(qa, "corepair")
    r_img, r, _sr = FE.cell(rb, "corepair")
    ga, gb = PJ.places_only(q.subgraph), PJ.places_only(r.subgraph)
    qj = getattr(ga, "pre_join", None) or q.subgraph
    rj = getattr(gb, "pre_join", None) or r.subgraph
    t0 = time.time()
    c = joint_mcs(ga, gb, q.sigs, r.sigs, placement_images=(q_img, r_img),
                  dense_wiring=(qj, rj) if (dense and (wiring or in_match)) else None)
    return float(c.score_shipped), time.time() - t0


def pins(a: argparse.Namespace) -> None:
    rows = []
    for pa, pb, pin, label in PINNED:
        qa, qb = os.path.join(DATA, pa), os.path.join(DATA, pb)
        sA, tA = _score(qa, qb, dense=False, wiring=False, in_match=False)
        sOld, tO = _score(qa, qb, dense=True, wiring=True, in_match=False)
        sNew, tN = _score(qa, qb, dense=True, wiring=False, in_match=True)
        row = {"pair": "%s x %s" % (pa, pb), "label": label, "pinned": pin,
               "A": sA, "B_old": sOld, "B_new": sNew,
               "A_exact": sA == pin, "dA_new": sNew - sA,
               "secs": [round(tA, 1), round(tO, 1), round(tN, 1)]}
        print(json.dumps({k: row[k] for k in ("pair", "label", "A_exact", "A", "B_old", "B_new")}),
              flush=True)
        rows.append(row)
    json.dump(rows, open(OUT_PINS, "w"), indent=1)
    print("\nsparse unmoved: %s" % all(r["A_exact"] for r in rows))
    same = [r for r in rows if r["label"] == "same-object"][0]
    #: the ordering the pins declare is measured on ONE query (apple1-035-045): the same-CLASS
    #: partner is apple2, and the two cross-class pairs are the ceiling it must beat.  The cup pair
    #: is a different query and is not part of that comparison (`m44_pins` does the same).
    scls = [r for r in rows if r["label"] == "same-class" and "apple2" in r["pair"]]
    xcls = [r for r in rows if r["label"] == "cross-class"]
    for arm in ("A", "B_old", "B_new"):
        ok = (same[arm] > min(r[arm] for r in scls)
              and min(r[arm] for r in scls) > max(r[arm] for r in xcls))
        print("  %-6s same-object %.6f  same-class %.6f..%.6f  cross max %.6f  ordering %s"
              % (arm, same[arm], min(r[arm] for r in scls), max(r[arm] for r in scls),
                 max(r[arm] for r in xcls), "HOLDS" if ok else "BROKEN"))


def cells(a: argparse.Namespace) -> None:
    from Topology import m44_read as R
    pool = R.pool_keys()
    stored = list(R.shortlist(pool, "apple/10", 4, 12)) + ["apple/10"]
    if a.cells:
        stored = stored[:a.cells]
    rows: List[Dict[str, Any]] = []
    with open(OUT_CELLS, "w") as fh:
        for skey in stored:
            qa = R._eval()._paths("apple/10", R.query_view())
            rb = R._eval()._paths(skey, "000-000")
            sA, tA = _score(qa, rb, dense=False, wiring=False, in_match=False)
            sN, tN = _score(qa, rb, dense=True, wiring=False, in_match=True)
            row = {"s": skey, "true": skey == "apple/10", "A": sA, "B_new": sN,
                   "secs": [round(tA, 1), round(tN, 1)]}
            rows.append(row)
            print(json.dumps(row), flush=True)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    tr = [r for r in rows if r["true"]][0]
    fa = [r for r in rows if not r["true"]]
    for arm in ("A", "B_new"):
        wins = sum(1.0 if tr[arm] > r[arm] else (0.5 if tr[arm] == r[arm] else 0.0) for r in fa)
        print("%-6s true %.6f  false mean %.6f  AUC %.3f  margin %+.4f"
              % (arm, tr[arm], sum(r[arm] for r in fa) / len(fa), wins / len(fa),
                 tr[arm] - sum(r[arm] for r in fa) / len(fa)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pins", action="store_true")
    ap.add_argument("--cells", type=int, default=0)
    a = ap.parse_args()
    if a.pins:
        pins(a)
    if a.cells:
        cells(a)


if __name__ == "__main__":
    main()
