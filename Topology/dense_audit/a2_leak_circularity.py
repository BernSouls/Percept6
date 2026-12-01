"""dense_audit / a2 -- the direction leak, and the circularity control.

CLAIM 5 (DIRECTION LEAK).  `joint_mcs` (matching/joint_mcs.py:1221) keeps
`forward if forward.score >= reverse.score else reverse`, and `forward.score` is the DIRECTIONAL
call's own score -- which, with `PLACEMENT_DOOR_DENSE_WIRING` on, is the WIRED score.  So the choice
of which direction's mapping is returned is made on a number that includes the dense wiring, and arm
A (wiring off) and arm B (wiring on) can return DIFFERENT mappings for the same pair.

HOW IT IS COUNTED (no proxy): the two directional results are memoised per pair, so the same four
calls are made here as inside `joint_mcs`, and the two selections are compared directly:

    choice_A = forward_unwired.score >= reverse_unwired.score
    choice_B = forward_wired.score   >= reverse_wired.score

A cell where the two booleans differ is a cell where the dense layer changed WHICH mapping the door
returned.  The decision rule, written before the run: the leak is REAL if it changes the choice on
any cell, and MATERIAL if it also changes the returned score.

CLAIM 3 (CIRCULARITY).  Inside the same matched place pairs, the dense content credit is computed
three ways: (a) the shipped anchor pairing, (b) five random one-to-one pairings inside the same
place groups (the same gate, random identity), (c) the mean over ALL candidate pairs in those
groups.  The rule, written before the run: if (a) - (b) is about the same for the true pair as for
the false pairs, the credit is a SELECTION ARTEFACT -- it measures the pairing rule, not identity.
If (c) is close to (b), the pairing rule is not adding information either.

    python3 dense_audit/a2_leak_circularity.py --cells 13
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

OUT = os.path.join(ROOT, "Topology", "dense_audit", "a2_leak.jsonl")
QUERY = "apple/10"
VIEW = "000-000"
SHUFFLES = 5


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


def _graphs(qa: str, rb: str):
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    q_img, q, _sq = FE.cell(qa, "corepair")
    r_img, r, _sr = FE.cell(rb, "corepair")
    ga, gb = PJ.places_only(q.subgraph), PJ.places_only(r.subgraph)
    qj = getattr(ga, "pre_join", None) or q.subgraph
    rj = getattr(gb, "pre_join", None) or r.subgraph
    return (q_img, q, qj), (r_img, r, rj), ga, gb


def _leak(qa: str, rb: str) -> Dict[str, Any]:
    import matching.joint_mcs as JM
    (q_img, q, qj), (r_img, r, rj), ga, gb = _graphs(qa, rb)
    imgs = (q_img, r_img)
    f_nw = JM._directional_joint_mcs(ga, gb, q.sigs, r.sigs, None, None, None, imgs, None)
    r_nw = JM._directional_joint_mcs(gb, ga, r.sigs, q.sigs, None, None, None,
                                     (r_img, q_img), None)
    f_w = JM._directional_joint_mcs(ga, gb, q.sigs, r.sigs, None, None, None, imgs, (qj, rj))
    r_w = JM._directional_joint_mcs(gb, ga, r.sigs, q.sigs, None, None, None,
                                    (r_img, q_img), (rj, qj))
    pick_a = f_nw.score >= r_nw.score
    pick_b = f_w.score >= r_w.score
    #: the mapping each arm actually returns (the read does the same comparison inside `joint_mcs`)
    map_a = f_nw.mapping if pick_a else {v: k for k, v in r_nw.mapping.items()}
    map_b = f_w.mapping if pick_b else {v: k for k, v in r_w.mapping.items()}
    return {"pick_A": bool(pick_a), "pick_B": bool(pick_b), "same_direction": bool(pick_a == pick_b),
            "same_mapping": bool(map_a == map_b),
            "score_A": float(max(f_nw.score, r_nw.score)),
            "score_B": float(max(f_w.score, r_w.score)),
            "n_map_a": len(map_a), "n_map_b": len(map_b)}


# ------------------------------------------------------------------ circularity
def _content(a: Any, b: Any, ext: Dict[int, int]) -> Tuple[float, int]:
    from matching import placement_join as PJ
    _c, st = PJ.dense_content_credit(a, b, ext)
    return float(st["credit"]), int(st["n_pairs"])


def _groups(ext: Dict[int, int], a: Any, b: Any) -> Dict[int, Tuple[List[int], List[int]]]:
    from matching import placement_join as PJ
    own_a, own_b = PJ._owners(a), PJ._owners(b)
    out: Dict[int, Tuple[List[int], List[int]]] = defaultdict(lambda: ([], []))
    for d, d2 in sorted(ext.items()):
        g = out[int(own_a[int(d)])]
        g[0].append(int(d))
        g[1].append(int(d2))
    return dict(out)


def _circularity(a: Any, b: Any, ext: Dict[int, int], rng: random.Random) -> Dict[str, Any]:
    from memory.cores import _sig_similarity
    shipped, n = _content(a, b, ext)
    groups = _groups(ext, a, b)
    shuf: List[float] = []
    for _ in range(SHUFFLES):
        perm: Dict[int, int] = {}
        for g, (ds_a, ds_b) in groups.items():
            pool = list(ds_b)
            rng.shuffle(pool)
            for d, d2 in zip(ds_a, pool):
                perm[d] = d2
        val, _n = _content(a, b, perm)
        shuf.append(val)
    #: (c) the mean over every candidate pair inside the same place groups
    sig_a = getattr(a, "sigs", {}) or {}
    sig_b = getattr(b, "sigs", {}) or {}
    tot, cnt = 0.0, 0
    for g, (ds_a, ds_b) in groups.items():
        for d in ds_a:
            x = sig_a.get(int(d))
            if x is None:
                continue
            for d2 in ds_b:
                y = sig_b.get(int(d2))
                if y is None or x[0] != y[0]:
                    continue
                tot += float(_sig_similarity(x[1], y[1]))
                cnt += 1
    return {"shipped": shipped, "shipped_pairs": n,
            "shuffle_mean": (sum(shuf) / len(shuf)) if shuf else 0.0,
            "shuffle_min": min(shuf) if shuf else 0.0, "shuffle_max": max(shuf) if shuf else 0.0,
            "all_pairs_mean": (tot / cnt) if cnt else 0.0, "all_pairs_n": cnt,
            "excess": (shipped - (sum(shuf) / len(shuf))) if shuf else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=0)
    a = ap.parse_args()
    from Topology import m44_read as R
    from matching import placement_join as PJ
    from matching import placement_frontend as FE
    _setup()
    pool = R.pool_keys()
    stored = list(R.shortlist(pool, QUERY, 4, 12)) + [QUERY]
    if a.cells:
        stored = stored[:a.cells]
    rng = random.Random(20261201)
    rows = []
    with open(OUT, "w") as fh:
        for skey in stored:
            qa = R._eval()._paths(QUERY, R.query_view())
            rb = R._eval()._paths(skey, VIEW)
            t0 = time.time()
            leak = _leak(qa, rb)
            (q_img, q, qj), (r_img, r, rj), ga, gb = _graphs(qa, rb)
            ext, _st = PJ.match_dense_anchor_one_to_one(_mapping(ga, gb, q, r, q_img, r_img), qj, rj)
            circ = _circularity(qj, rj, ext, rng)
            row = {"q": QUERY, "s": skey, "sv": VIEW, "true": skey == QUERY,
                   "secs": round(time.time() - t0, 1), **leak, **circ}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("s", "same_direction", "same_mapping",
                                                  "shipped", "shuffle_mean", "excess")}), flush=True)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            FE.clear_cells()
    diff = [r for r in rows if not r["same_direction"]]
    print("\ncells %d, direction differs on %d, mapping differs on %d"
          % (len(rows), len(diff), sum(1 for r in rows if not r["same_mapping"])))
    tr = [r for r in rows if r["true"]]
    fa = [r for r in rows if not r["true"]]
    if tr and fa:
        t = tr[0]
        print("circularity — true: shipped %.3f shuffle %.3f excess %+.3f all-pairs %.3f"
              % (t["shipped"], t["shuffle_mean"], t["excess"], t["all_pairs_mean"]))
        print("            false: shipped %.3f shuffle %.3f excess %+.3f all-pairs %.3f"
              % (sum(r["shipped"] for r in fa) / len(fa),
                 sum(r["shuffle_mean"] for r in fa) / len(fa),
                 sum(r["excess"] for r in fa) / len(fa),
                 sum(r["all_pairs_mean"] for r in fa) / len(fa)))


def _mapping(ga: Any, gb: Any, q: Any, r: Any, q_img: Any, r_img: Any) -> Dict[int, int]:
    """The places-only alignment of the pair (memoised, so this is the same object the door uses)."""
    from matching.joint_mcs import _directional_joint_mcs
    f = _directional_joint_mcs(ga, gb, q.sigs, r.sigs, None, None, None, (q_img, r_img), None)
    return dict(f.mapping)


if __name__ == "__main__":
    main()
