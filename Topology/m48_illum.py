"""M48 / A(b) -- the movement of the illuminant fix, measured before it is allowed anything.

`PLACEMENT_ILLUMINANT_LINEAR` (parameters/_text.py) replaces BT.601 luma on sRGB-encoded values with
BT.709 luma on LINEAR light inside `perception/filters.illuminant_estimate`.  It is a declared bug
fix and it moves every cell, so the rule is fixed here, before the run:

  * on the five pinned pairs the SPARSE score must keep same-object > same-class > cross-class with
    the flag ON (a movement that breaks the ordering is not a fix);
  * the movement is stated as a number per pair (ON - OFF), never "unchanged";
  * on the 13 audit cells the truth's margin over the false mean must not fall.

    python3 Topology/m48_illum.py --pins
    python3 Topology/m48_illum.py --cells 13
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

DATA = os.path.join(ROOT, "data", "ETH-80-master")
QUERY, QVIEW = "apple/10", "090-022"


def _set(linear: bool) -> None:
    import parameters as P
    from matching import placement_frontend as FE
    P.PLACEMENT_ILLUMINANT_LINEAR = bool(linear)
    FE.clear_cells()
    try:
        from matching import placement_cache as GC
        getattr(GC, "_MEMO", {}).clear()
    except Exception:
        pass


def _score(qa: str, qb: str, dense: bool = False) -> Tuple[float, float]:
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight
    for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING"):
        setattr(P, n, bool(dense))
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    FE.clear_cells()
    t0 = time.time()
    q_img, q, _sq = FE.cell(qa, "corepair")
    r_img, r, _sr = FE.cell(qb, "corepair")
    c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                  placement_images=(q_img, r_img), dense_wiring=None)
    return float(c.score_shipped), time.time() - t0


PINNED = [("1/1/apple1-035-045.png", "1/1/apple1-022-000.png", 0.33252895308080127, "same-object"),
          ("1/1/apple1-035-045.png", "1/2/apple2-035-045.png", 0.30850684850618254, "same-class"),
          ("4/1/cup1-035-045.png", "4/2/cup2-035-045.png", 0.41282112801567261, "same-class"),
          ("1/1/apple1-035-045.png", "4/1/cup1-035-045.png", 0.2897981629342159, "cross-class"),
          ("1/1/apple1-035-045.png", "2/1/car1-035-045.png", 0.29666107423659804, "cross-class")]


def pins() -> None:
    rows = []
    print("%-12s %-18s %-18s %-10s" % ("label", "OFF", "ON", "movement"))
    for pa, pb, pin, label in PINNED:
        qa, qb = os.path.join(DATA, pa), os.path.join(DATA, pb)
        _set(False)
        off, t_off = _score(qa, qb)
        _set(True)
        on, t_on = _score(qa, qb)
        rows.append({"pair": "%s x %s" % (pa, pb), "label": label, "pin": pin,
                     "off": off, "on": on, "delta": on - off,
                     "off_matches_pin": abs(off - pin) < 1e-12})
        print("%-12s %.12f   %.12f   %+.6f  (off == pin: %s)"
              % (label, off, on, on - off, abs(off - pin) < 1e-12))
    #: THE ORDERING CLAIM, defined exactly: within the APPLE family the same-object pair must beat
    #: the apple same-class pair, and that pair must beat BOTH cross-class pairs.  (Comparing across
    #: families is not the claim -- cup's same-class pair sits at 0.41 on a different baseline.)
    def _get(tag, label, nth=0):
        got = [r[tag] for r in rows if r["label"] == label]
        return got[nth]

    for tag in ("off", "on"):
        so = _get(tag, "same-object")
        sc = _get(tag, "same-class", 0)                    # apple1 x apple2
        cross = [_get(tag, "cross-class", 0), _get(tag, "cross-class", 1)]
        ok = so > sc > max(cross)
        print("ordering (apple same-object %.6f > apple same-class %.6f > best cross %.6f): %s"
              % (so, sc, max(cross), ok))
    json.dump(rows, open(os.path.join(ROOT, "Topology", "results", "m48_illum_pins.json"), "w"),
              indent=1)


def cells(n: int) -> None:
    from Topology import m43_eval as E
    path = os.path.join(ROOT, "Topology", "dense_audit", "read_k1_cells.jsonl")
    pairs: List[Tuple[str, str]] = []
    seen = set()
    for line in open(path):
        d = json.loads(line)
        if d["q"] == QUERY and (d["q"], d["s"]) not in seen:
            seen.add((d["q"], d["s"]))
            pairs.append((d["q"], d["s"]))
    pairs = pairs[:int(n)]
    qa = E._paths(QUERY, QVIEW)
    out: Dict[str, Dict[str, float]] = {}
    for linear in (False, True):
        _set(linear)
        for q, s in pairs:
            got, t = _score(qa, E._paths(s, "000-000"))
            out.setdefault(s, {})["on" if linear else "off"] = got
            print("  %-10s %-6s %.12f (%.1f s)" % (s, "ON" if linear else "OFF", got, t), flush=True)
    tr = QUERY
    for tag in ("off", "on"):
        others = [v[tag] for s, v in out.items() if s != tr]
        t = out[tr][tag]
        auc = sum(1.0 if t > x else (0.5 if t == x else 0.0) for x in others) / len(others)
        print("%s: truth %.6f  false mean %.6f  margin %+.4f  AUC %.3f"
              % (tag, t, sum(others) / len(others), t - sum(others) / len(others), auc))
    moves = {s: out[s]["on"] - out[s]["off"] for s in out}
    print("movement: mean %+.6f  min %+.6f  max %+.6f  truth %+.6f"
          % (sum(moves.values()) / len(moves), min(moves.values()), max(moves.values()), moves[tr]))
    json.dump(out, open(os.path.join(ROOT, "Topology", "results", "m48_illum_cells.json"), "w"),
              indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pins", action="store_true")
    ap.add_argument("--cells", type=int, default=0)
    a = ap.parse_args()
    if a.pins:
        pins()
    if a.cells:
        cells(a.cells)


if __name__ == "__main__":
    main()
