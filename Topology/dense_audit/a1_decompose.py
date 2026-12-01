"""dense_audit / a1 -- DECOMPOSE one cell into every piece the wired score is made of.

WHAT THIS ANSWERS.  The audit claims the dense layer's credit is (i) mostly ownership
(`DENSE_IN_PLACE`, which the anchor rule guarantees) rather than relations, and (ii) at best a local
texture description, since dense<->dense edges are minted only INSIDE one place.  Before any of that
can be fixed it has to be measurable, so this script takes one cell at a time and records

    N  = places.node_credit      E  = places.edge_credit      w = places.w
    Dl = places.node_mass        Dm = places.edge_mass        (the sparse mass)
    Dc = dense_content.credit    Dm_c = dense_content.mass    (the dense NODE term)
    Wc = record["credit"]        Wm = record["mass"]          (the dense WIRING term)
    per relation type: n_rel_a, n_rel_b, n_credited, credit

and then rebuilds the two arms from those numbers alone:

    A = 2*(N + w*E) / (Dl + Dm)
    B = 2*((N + Dc) + w*(E + Wc)) / (Dl + Dm + Dm_c + Wm)

THE DECISION RULES, WRITTEN BEFORE THE RUN:

  * CLAIM 1 IS CONFIRMED only if every cell rebuilds both arms to < 1e-12.
  * DENSE-ONLY RATE is `2*(Dc + w*Wc)/(Dm_c + Wm)` -- the same formula on the dense pieces alone,
    i.e. what the score would say if the sparse layer contributed nothing.  Also its two halves:
    content-only `2*Dc/Dm_c` and wiring-only `2*w*Wc/Wm`.
  * CLAIM 2: "identity-blind" if the AUC of the dense-only rate over (true, distractor) pairs is
    within 0.15 of 0.5; "weighting problem" if that AUC is >= 0.65 while B < A.
  * WIRING vs OWNERSHIP: the share of `Wc` that comes from `DENSE_IN_PLACE` (ownership, which the
    anchor rule makes near-tautological) against `DENSE_PROXIMITY` (the only relation that carries
    an actual spatial statement).  If ownership dominates, the wiring term is not measuring
    topology.
  * DENSE PER PLACE: the number of dense nodes each owning place carries, and how many places own
    >= 2 (only those can mint a `DENSE_PROXIMITY` edge at all, per `placement_join:302-324`).

    python3 dense_audit/a1_decompose.py                # 13 cells, one view, one query
    python3 dense_audit/a1_decompose.py --pairs 13
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

OUT = os.path.join(ROOT, "Topology", "dense_audit", "a1_decompose.jsonl")

#: FIXED IN ADVANCE: one query, one stored view, the shortlist the read uses, plus the truth.
QUERY = "apple/10"
VIEW = "000-000"


def _setup() -> None:
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING"):
        setattr(P, n, True)
    P.PLACEMENT_GRADED_POPULATIONS = False
    P.GREY_FORM = "linear"
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.PLACEMENT_DENSE_CORRESPONDENCE = "anchor"
    P.PLACEMENT_DENSE_CHARGE_PAIRED = True
    FE.clear_cells()


def _cell(path: str):
    from matching import placement_frontend as FE
    return FE.cell(path, "corepair")


def _score(qa: str, rb: str) -> Dict[str, Any]:
    """One cell: arm A and arm B from ONE alignment, and every piece of the wired score."""
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    q_img, q, _sq = _cell(qa)
    r_img, r, _sr = _cell(rb)
    qa_g = PJ.places_only(q.subgraph)
    rb_g = PJ.places_only(r.subgraph)
    qj = getattr(qa_g, "pre_join", None) or q.subgraph
    rj = getattr(rb_g, "pre_join", None) or r.subgraph
    c_a = joint_mcs(qa_g, rb_g, q.sigs, r.sigs, placement_images=(q_img, r_img), dense_wiring=None)
    c_b = joint_mcs(qa_g, rb_g, q.sigs, r.sigs, placement_images=(q_img, r_img),
                    dense_wiring=(qj, rj))
    rec = c_b.dense_record or {}
    pl = rec.get("places", {})
    dc = rec.get("dense_content", {})
    pieces = {k: dict(v) for k, v in (rec.get("piece") or {}).items()}
    N = float(pl.get("node_credit", 0.0))
    E = float(pl.get("edge_credit", 0.0))
    w = float(pl.get("w", 0.0))
    Ml = float(pl.get("node_mass", 0.0))
    Me = float(pl.get("edge_mass", 0.0))
    Dc = float(dc.get("credit", 0.0))
    Mm = float(dc.get("mass", 0.0))
    Wc = float(rec.get("credit", 0.0))
    Wm = float(rec.get("mass", 0.0))
    A = 2.0 * (N + w * E) / (Ml + Me) if (Ml + Me) else 0.0
    B = (2.0 * ((N + Dc) + w * (E + Wc)) / (Ml + Me + Mm + Wm)
         if (Ml + Me + Mm + Wm) else 0.0)
    dense_only = (2.0 * (Dc + w * Wc) / (Mm + Wm)) if (Mm + Wm) else 0.0
    return {"A": float(c_a.score_shipped), "B": float(c_b.score_shipped),
            "B_wired_field": float(getattr(c_b, "score_wired", 0.0)),
            "A_rebuilt": A, "B_rebuilt": B, "dense_only": dense_only,
            "content_only": (2.0 * Dc / Mm) if Mm else 0.0,
            "wiring_only": (2.0 * w * Wc / Wm) if Wm else 0.0,
            "N": N, "E": E, "w": w, "node_mass": Ml, "edge_mass": Me,
            "Dc": Dc, "dense_node_mass": Mm, "Wc": Wc, "wiring_mass": Wm,
            "mass_all": int(rec.get("mass_all", 0)), "mass_paired": int(rec.get("mass_paired", 0)),
            "coverage": float((rec.get("coverage") or {}).get("mean", 0.0)),
            "n_credited": int(rec.get("n_credited", 0)), "n_absent": int(rec.get("n_absent", 0)),
            "n_unmapped": int(rec.get("n_unmapped", 0)), "n_reversed": int(rec.get("n_reversed", 0)),
            "pieces": {k: {"n_rel_a": int(v.get("n_rel_a", 0)), "n_rel_b": int(v.get("n_rel_b", 0)),
                           "n_credited": int(v.get("n_credited", 0)),
                           "credit": float(v.get("credit", 0.0))}
                       for k, v in pieces.items()},
            "dense_shape": _dense_shape(qj) + _dense_shape(rj)}


def _dense_shape(graph: Any) -> List[Dict[str, Any]]:
    """dense nodes per owning place: how many places own 0, 1, >=2 -- only >=2 can mint a proximity."""
    from matching import placement_join as PJ
    own = PJ._owners(graph)
    per = Counter(int(p) for p in own.values())
    hist = Counter(per.values())
    n_place = len(graph.nodes) - len(own)
    return [{"dense": len(own), "places_with_dense": len(per), "places_total": n_place,
             "hist": {int(k): int(v) for k, v in sorted(hist.items())},
             "places_ge2": int(sum(1 for v in per.values() if v >= 2)),
             "relations": {str(getattr(et, "name", et)): int(n) for et, n in
                           Counter(str(getattr(et, "name", et)) for _x, _y, et in PJ.dense_relations(graph)).items()}}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=0)
    a = ap.parse_args()
    from Topology import m44_read as R
    _setup()
    pool = R.pool_keys()
    keep = R.shortlist(pool, QUERY, 4, 12)
    stored = list(keep) + [QUERY]
    if a.pairs:
        stored = stored[:a.pairs]
    rows: List[Dict[str, Any]] = []
    with open(OUT, "w") as fh:
        for skey in stored:
            t0 = time.time()
            qa = R._eval()._paths(QUERY, R.query_view())
            rb = R._eval()._paths(skey, VIEW)
            rec = _score(qa, rb)
            rec.update({"q": QUERY, "s": skey, "sv": VIEW, "true": skey == QUERY,
                        "secs": round(time.time() - t0, 1)})
            rows.append(rec)
            print(json.dumps({k: rec[k] for k in ("s", "true", "A", "B", "dense_only",
                                                  "content_only", "wiring_only", "coverage", "secs")}),
                  flush=True)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            from matching import placement_frontend as FE
            FE.clear_cells()
    bad = [r for r in rows if abs(r["A"] - r["A_rebuilt"]) > 1e-12
           or abs(r["B"] - r["B_rebuilt"]) > 1e-12]
    print("\ncells %d, rebuild mismatches %d" % (len(rows), len(bad)))
    if bad:
        print("  first:", bad[0]["s"], bad[0]["A"], bad[0]["A_rebuilt"], bad[0]["B"], bad[0]["B_rebuilt"])
    tr = [r for r in rows if r["true"]]
    fa = [r for r in rows if not r["true"]]
    if tr and fa:
        t = tr[0]
        print("true pair: A %.6f B %.6f dense_only %.4f content_only %.4f wiring_only %.4f"
              % (t["A"], t["B"], t["dense_only"], t["content_only"], t["wiring_only"]))
        print("false pairs: dense_only mean %.4f  [min %.4f max %.4f]"
              % (sum(r["dense_only"] for r in fa) / len(fa),
                 min(r["dense_only"] for r in fa), max(r["dense_only"] for r in fa)))
        wins = sum(1.0 if t["dense_only"] > r["dense_only"] else
                   (0.5 if t["dense_only"] == r["dense_only"] else 0.0) for r in fa)
        print("dense-only AUC (1 true vs %d false): %.3f" % (len(fa), wins / len(fa)))
        print("dense mass share: true %.3f  false mean %.3f"
              % (t["dense_node_mass"] + t["wiring_mass"],
                 sum(r["dense_node_mass"] + r["wiring_mass"] for r in fa) / len(fa)))
        for r in [t] + fa[:2]:
            print("  %-10s piece credit: %s" % (r["s"],
                  {k: round(v["credit"], 1) for k, v in r["pieces"].items()}))


if __name__ == "__main__":
    main()
