"""M57 / PART 4 -- THE PLACE TERM'S CEILING, MEASURED AGAINST THE FRAME ITSELF.

A correspondence can only be as good as the frame it is expressed in.  The control for that is
the identity: the SAME frame on both sides, the same place set, the same dense nodes.  Any credit
lost there is the frames' own noise, and no matching improvement can recover it.

For every place with more than one dense node, pair its nodes one-to-one by the place term's own
rule (smallest total slot gap first, ties by id), and report the chosen gap against the chance gap
(the mean over all ordered pairs in that place) for each of the three registered slots.

Run: .venv/bin/python work/tools/_place_selfprobe.py pear/2
"""
from __future__ import annotations

import sys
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

    prev = B._cook("fix_sigma_matched")
    old = {k: getattr(P, k, None) for k in
           ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")}
    try:
        P.PLACEMENT_DENSE_FIELD = True
        P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        FE._CELLS.clear()
        img, g, _ = FE.cell(B.query_path(q), "corepair")
        j = getattr(PJ.places_only(g.subgraph), "pre_join", None) or g.subgraph
        own, vec = PJ._owners(j), PJ.in_place_vectors(j)
        by = {}
        for d, p in own.items():
            by.setdefault(int(p), []).append(int(d))
        per = [list(), list(), list()]
        n_places = 0
        for p, ds in sorted(by.items()):
            dsa = [d for d in ds if (p, d) in vec]
            if len(dsa) < 2:
                continue
            cands = []
            for a in dsa:
                for b in dsa:
                    if a == b:
                        continue
                    diff = PJ.dense_slot_diff(vec[(p, a)], vec[(p, b)])
                    cands.append((sum(diff), a, b, diff))
            if not cands:
                continue
            n_places += 1
            chance = [float(np.mean([c[3][s] for c in cands])) for s in range(3)]
            cands.sort(key=lambda t: (t[0], min(t[1], t[2]), max(t[1], t[2])))
            ua, ub, got = set(), set(), []
            for _g, a, b, diff in cands:
                if a in ua or b in ub:
                    continue
                ua.add(a)
                ub.add(b)
                got.append(diff)
            for s in range(3):
                per[s].append((float(np.mean([x[s] for x in got])), chance[s]))
        print(f"{q}: places with >1 dense node: {n_places}")
        for s, name in enumerate(("bearing", "distance", "log-scale")):
            a = np.asarray(per[s])
            if not len(a):
                continue
            print(f"  {name:9s} chosen {a[:, 0].mean():.4f}  chance {a[:, 1].mean():.4f}  "
                  f"ratio {a[:, 0].sum() / max(1e-9, a[:, 1].sum()):.3f}")
    finally:
        for k, v in old.items():
            if v is not None:
                setattr(P, k, v)
        B.restore(prev)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pear/2")
