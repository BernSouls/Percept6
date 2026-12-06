"""M61 / STEP 5c.d(2) -- WHAT DOES THE GATE ABSTAIN ON WHEN THE ANSWER IS KNOWN?

The identity pair (one image scored against itself) is the only place where the true
correspondence is exactly known: node i of A must map to node i of B, so the row's best cell can
be checked against the truth.  There, three questions are decidable and nowhere else:

  * of the rows the gate ABSTAINED on, what fraction had the CORRECT node as their best cell?
    (If most did, the gate is discarding right answers: `flat` is firing on rows that were
    distinct enough to be right.)
  * of the rows it COMMITTED on, what fraction were CORRECT?
  * is a `flat` row's best cell right more often than chance?

A row whose best cell is wrong and which abstains is the gate doing its job.  A row whose best
cell is RIGHT and which abstains because the runner-up was close is a row the gate could have won:
that is ambiguity, and it is what `flat` means.  Nothing here is a retrieval number and none of it
is reported as one.
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"
DEV = ["apple/1", "apple/3", "apple/4", "car/2"]


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    import m58_labels as LB
    guard.activate()
    import parameters as P
    from matching import placement_frontend as FE
    from matching import objective as OBJ
    from matching.correspondence import decide_row

    rows_out = []
    t0 = time.time()
    print("identity gate audit: %d pairs, projected ~%.1f min"
          % (len(DEV), len(DEV) * 25 / 60.0), flush=True)
    for q in DEV:
        p = LB.image_path(CORPUS, q, view="000-000")
        FE.apply_recipe()
        FE.clear_cells()
        _img, g, _ = FE.cell(p, "m22pair")
        a = b = g.subgraph
        na = sorted(int(n) for n in a.nodes)
        nb = sorted(int(n) for n in b.nodes)
        #: THE SAME GRID THE ALIGNER AND THE GATE READ (`joint_mcs.py`, the chance-corrected grid)
        grid = OBJ.node_similarity_grid(na, nb, g.sigs, g.sigs)
        ka = [(g.sigs.get(n) or (None,))[0] for n in na]
        kb = [(g.sigs.get(n) or (None,))[0] for n in nb]
        chance = OBJ.node_null_levels(ka, kb)
        cc = OBJ.corrected_grid(grid, ka, kb, chance)
        idx_b = {n: j for j, n in enumerate(nb)}
        tally = {"rows": 0, "abstained": 0, "abstained_right": 0, "abstained_wrong": 0,
                 "committed": 0, "committed_right": 0, "committed_wrong": 0,
                 "flat": 0, "flat_right": 0, "empty": 0, "empty_right": 0,
                 "below_floor": 0, "below_floor_right": 0}
        for i, u in enumerate(na):
            row = {nb[j]: float(cc[i, j]) for j in range(len(nb)) if float(cc[i, j]) > 0.0}
            dec = decide_row(row)
            tally["rows"] += 1
            #: the decision carries the CHOSEN key only when it committed; for an abstention the
            #: best CANDIDATE is the row's argmax, which is what we must audit.
            _best = row and max(row, key=lambda k: (row[k], -k))
            right = (_best is not None and idx_b.get(_best) == i)
            reason = str(dec.reason or "").split("(")[0]
            if dec.abstained:
                tally["abstained"] += 1
                tally["abstained_right" if right else "abstained_wrong"] += 1
                if reason in tally:
                    tally[reason] += 1
                    if right:
                        tally[reason + "_right"] += 1
            else:
                tally["committed"] += 1
                tally["committed_right" if right else "committed_wrong"] += 1
        tally["query"] = q
        #: chance level for "the best cell is the true partner" on a row of this width
        tally["row_width_median"] = int(np.median([len(na)]))
        rows_out.append(tally)
        print("  %-10s rows %d abst %d (%.1f%%)  right-in-abstained %.1f%%  right-in-committed %.1f%%"
              % (q, tally["rows"], tally["abstained"],
                 100.0 * tally["abstained"] / tally["rows"],
                 100.0 * tally["abstained_right"] / max(1, tally["abstained"]),
                 100.0 * tally["committed_right"] / max(1, tally["committed"])), flush=True)
        FE.clear_cells()

    (ROOT / "Topology" / "m61_step5c_ident.json").write_text(
        json.dumps({"pairs": rows_out, "sec": round(time.time() - t0, 1)}, indent=1))
    print("wrote Topology/m61_step5c_ident.json in %.0f s" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
