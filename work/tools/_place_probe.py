"""M57 / PART 4 DIAGNOSIS -- ON A TRUE PAIR, DO THE DENSE NODES INSIDE A MATCHED PLACE CORRESPOND?

The place term is near chance (0.571 on the 8 queries whose truth was scored, mass-weighted), and
the raw rows show the first thing to check: on the TRUE pair the term is computed over FEWER
place pairs with content than on an impostor (pear/2 x pear/2: 78 places, mass 388; x apple/8:
168 places, mass 872), and the per-pair credit is the same on both.  So the term is not
discriminating -- the correspondence inside a matched place is not better than chance.

This probe measures, on a true pair (query x itself, and query x a same-instance neighbour):

  1. the mapping: is it close to the identity in PLACE space?
  2. of the place pairs the mapping produces, how many carry dense content on both sides?
  3. inside each such pair, the DENSE-NODE correspondence in the place's own frame: the
     distribution of |bearing gap|, |distance gap| and |log-scale gap| for the greedy pairing the
     term uses, against the CHANCE distribution of the same gaps (the mean over all candidates);
  4. how many dense nodes have a partner with a gap of ZERO (the identity node) at all.

Run: .venv/bin/python work/tools/_place_probe.py pear/2
"""
from __future__ import annotations

import sys
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

import numpy as np


def main(q: str) -> None:
    import parameters as P
    import m57_bench as B
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import placement_matcher as PM
    from matching.joint_mcs import joint_mcs

    arm = "fix_sigma_matched"
    prev = B._cook(arm)
    old = {k: getattr(P, k, None) for k in
           ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")}
    try:
        P.PLACEMENT_DENSE_FIELD = True
        P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        img_q, gq, sq = FE.cell(B.query_path(q), "corepair")
        img_r, gr, sr = FE.cell(B.stored_view_path(q), "corepair")
        places_q = PJ.places_only(gq.subgraph)
        places_r = PJ.places_only(gr.subgraph)
        joined_q = getattr(places_q, "pre_join", None) or gq.subgraph
        joined_r = getattr(places_r, "pre_join", None) or gr.subgraph
        PM._SIDE_CACHE.clear()
        c = joint_mcs(places_q, places_r, gq.sigs, gr.sigs,
                      placement_images=(img_q, img_r), dense_wiring=None)
        mapping = {int(k): int(v) for k, v in dict(c.mapping).items()}
        print(f"{q} x {q}: mapping {len(mapping)} places")

        own_q = PJ._owners(joined_q)
        own_r = PJ._owners(joined_r)
        vec_q = PJ.in_place_vectors(joined_q)
        vec_r = PJ.in_place_vectors(joined_r)
        by_q, by_r = {}, {}
        for d, p in own_q.items():
            by_q.setdefault(int(p), []).append(int(d))
        for d, p in own_r.items():
            by_r.setdefault(int(p), []).append(int(d))

        ident = sum(1 for p, p2 in mapping.items() if p == p2)
        print(f"  identity place pairs: {ident}/{len(mapping)}")
        both = same_n = 0
        gaps_all, chance_all, zero = [], [], 0
        best_gap = []
        for p, p2 in sorted(mapping.items()):
            ds_a = sorted(d for d in by_q.get(p, []) if (p, d) in vec_q)
            ds_b = sorted(d for d in by_r.get(p2, []) if (p2, d) in vec_r)
            if not ds_a or not ds_b:
                continue
            both += 1
            if p == p2:
                same_n += 1
            cands = []
            for d in ds_a:
                va = vec_q[(p, d)]
                for d2 in ds_b:
                    vb = vec_r[(p2, d2)]
                    diff = PJ.dense_slot_diff(va, vb)
                    cands.append((float(diff[0] + diff[1] + diff[2]), d, d2, diff))
            cands.sort(key=lambda x: (x[0], min(x[1], x[2]), max(x[1], x[2])))
            chance_all.append([math.fsum(c2[3][s] for c2 in cands) / len(cands)
                               for s in range(3)])
            used_a, used_b = set(), set()
            pair_gaps = []
            for gap, d, d2, diff in cands:
                if d in used_a or d2 in used_b:
                    continue
                used_a.add(d)
                used_b.add(d2)
                pair_gaps.append(diff)
                if d == d2:
                    zero += 1
            if pair_gaps:
                best_gap.append((p, p == p2, len(ds_a), len(ds_b),
                                 [float(np.mean([g[s] for g in pair_gaps])) for s in range(3)]))
        print(f"  place pairs with content on both sides: {both} (same-id: {same_n})")
        print(f"  dense nodes that paired with THEMSELVES: {zero}")
        if chance_all:
            ch = np.mean(np.asarray(chance_all), axis=0)
            got = np.mean(np.asarray([g[4] for g in best_gap]), axis=0) if best_gap else None
            print(f"  chance gaps (bearing rad, distance, |dlog2 sf|): "
                  f"{ch[0]:.4f} {ch[1]:.4f} {ch[2]:.4f}")
            if got is not None:
                print(f"  chosen gaps:                                     "
                      f"{got[0]:.4f} {got[1]:.4f} {got[2]:.4f}")
                print(f"  ratio chosen/chance: "
                      + " ".join(f"{got[s] / max(ch[s], 1e-9):.3f}" for s in range(3)))
        term, rec = PJ.place_frame_scores(mapping, joined_q, joined_r)
        print(f"  place term {term}  mass {rec['mass']} places {rec['n_places_with_content']} "
              f"pairs {rec['n_dense_pairs']}")
        # the registered slots themselves: the distribution of the values being compared
        va = np.asarray([(v.direction, v.distance, v.log_scale) for v in vec_q.values()])
        print(f"  slot ranges A: bearing [{va[:, 0].min():.3f}, {va[:, 0].max():.3f}] "
              f"distance [{va[:, 1].min():.3f}, {va[:, 1].max():.3f}] "
              f"logsf [{va[:, 2].min():.3f}, {va[:, 2].max():.3f}]  n={len(va)}")
    finally:
        for k, v in old.items():
            if v is not None:
                setattr(P, k, v)
        B.restore(prev)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pear/2")
