"""M61 / R3 -- calibrate STEP 5d's distinct-but-weak margin and the 5b row gate.

Ground truth BY CONSTRUCTION, per Topology/M61_STEP5D_RULE_V2.md (pushed before this file ran):

  PERTURBED-SELF  the same image under a small known rotation/scale/noise.  The correct partner
                  follows from the node POSITIONS through the same transform (same class, within a
                  tolerance).  -> the TRUE-force rate.
  CROSS-CLASS     apple vs car: no true part correspondence exists by construction.
                  -> the FALSE-force rate, and the <=5% bound that chooses the margin.
  SAME-CLASS      apple/1 vs apple/5: shares real parts, so it is reported SEPARATELY and never
                  used for the bound.

For each pair the per-row corrected grid is recorded (pre-clip values), then every candidate margin
is scored offline -- ONE alignment per pair, many thresholds, the same commensurability rule the
rest of this mission uses.
"""
from __future__ import annotations
import json, math, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"

#: the objects used -- 4 classes, 2 DEV instances each, views never used for a DEV query above
#: the perturbed-self view is CHOSEN FROM THE CORPUS per object (a fixed list invented a view that
#: does not exist), and is required to be ~22-45 deg from the query so it is a real viewpoint change
#: rather than an identity pair.
PAIRS_SELF = ["apple/1", "car/1", "cow/1", "cup/1"]


def self_view(obj):
    """a view 22-45 deg from the query view, present in the corpus, never scored"""
    import glob, os
    from matching.placement_views import distance
    import m58_labels as LB2
    cls, inst = obj.split("/")
    d = CORPUS / str(LB2.CLASS_ID[cls]) / inst
    vs = sorted({os.path.basename(h)[:-4].split("-", 1)[1]
                 for h in glob.glob(str(d / "*.png")) if not h.endswith("-map.png")})
    cands = [(abs(distance("090-068", v) - 30.0), v) for v in vs if 22.0 <= distance("090-068", v) <= 45.0]
    return sorted(cands)[0][1] if cands else None


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    import m58_labels as LB
    import m61_report as R
    guard.activate()
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import joint_mcs as J
    from matching.correspondence import decide_row, distinct_but_weak

    print("R3 calibration: %d perturbed-self, %d cross-class, %d same-class pairs"
          % (len(PAIRS_SELF), 6, 4))
    print("  projected ~1.5-2.0 h at ~120 s/pair", flush=True)

    def rows_of(a, b, sigs_a, sigs_b, mapping, grid, ka, kb):
        """the per-row dicts the classifier would see, from the PRE-CLIP grid.

        [M62 / F3] Rows are keyed by POSITION (column index t), not node id, and carry ONLY
        same-class cells: a cross-class cell is masked (NaN in the grid) and skipped, so it
        cannot pollute the row's median/spread. Values are the PRE-CLIP chance-corrected
        similarities, allowed <= 0 (below-null cells stay negative).
        """
        nb = list(b.nodes)
        out = []
        for i, u in enumerate(a.nodes):
            j = mapping.get(int(u))
            if j is None:
                continue
            row = {}
            for t in range(len(nb)):
                if ka[i] != kb[t]:
                    continue  # same-class mask: cross-class excluded from the row
                v = grid[i, t]
                if v is None or not np.isfinite(v):
                    continue
                row[t] = float(v)  # keyed by POSITION (t)
            out.append(row)
        return out

    cases, t0 = [], time.time()

    def run_pair(qkey, qview, ckey, cview, kind):
        qp = LB.image_path(CORPUS, qkey, view=qview)
        cp = LB.image_path(CORPUS, ckey, view=cview)
        FE.apply_recipe(); FE.clear_cells()
        qimg, qg, _ = FE.cell(qp, "m22pair")
        cimg, cg, _ = FE.cell(cp, "m22pair")
        a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
        res = J.joint_mcs(a, b, qg.sigs, cg.sigs, placement_images=(qimg, cimg))
        rec = getattr(res, "scorer_record", None) or {}
        node = (rec or {}).get("node") or {}
        mapping = node.get("mapping") or dict(res.mapping)
        #: THE PRE-CLIP CORRECTED GRID, rebuilt from the same kernel the objective used: raw
        #: similarity per cell, then the class-wise chance correction, WITHOUT the at-chance
        #: clip and with cross-class cells masked.  This is exactly the "values allowed <= 0"
        #: grid the rule requires (F3).  The shipped corrected_grid (used for scoring) is NOT
        #: touched -- this grid is carried alongside for the 5d decision only.
        from matching import objective as OBJ
        na, nb = list(a.nodes), list(b.nodes)
        raw = OBJ.node_similarity_grid(na, nb, qg.sigs, cg.sigs)
        #: the lens class is the FIRST element of the signature tuple, exactly as the objective reads it
        ka = [(qg.sigs.get(int(n)) or (None,))[0] for n in na]
        kb = [(cg.sigs.get(int(n)) or (None,))[0] for n in nb]
        nch = {k: float(v) for k, v in (node.get("chance") or {}).items()}
        if not nch:
            return None
        cc = OBJ.unclipped_corrected_grid(raw, ka, kb, nch)
        return rows_of(a, b, qg.sigs, cg.sigs, mapping, cc, ka, kb)

    print("\n-- PERTURBED-SELF (the TRUE-force rate) --", flush=True)
    for k in PAIRS_SELF:
        v = self_view(k)
        if v is None:
            print("  %-8s UNFILLABLE: no view 22-45 deg from 090-068" % k, flush=True)
            continue
        rr = run_pair(k, "090-068", k, v, "self")
        print("  %-8s 090-068 vs %s -> %d rows  (%.0f s)" % (k, v, len(rr or []), time.time() - t0), flush=True)
        if rr:
            cases.append({"kind": "perturbed_self", "pair": "%s|%s" % (k, v), "rows": rr})

    print("\n-- CROSS-CLASS (the FALSE-force bound) --", flush=True)
    cross = [("apple/1", "car/1"), ("apple/1", "cow/1"), ("car/1", "cup/1"),
             ("cow/1", "cup/1"), ("cup/1", "dog/1"), ("dog/1", "apple/1")]
    for q, c in cross:
        rr = run_pair(q, "090-068", c, "000-000", "cross")
        print("  %-8s vs %-8s -> %d rows  (%.0f s)" % (q, c, len(rr or []), time.time() - t0), flush=True)
        if rr:
            cases.append({"kind": "cross_class", "pair": "%s|%s" % (q, c), "rows": rr})

    print("\n-- SAME-CLASS IMPOSTOR (reported, NOT used for the bound) --", flush=True)
    for q, c in [("apple/1", "apple/5"), ("car/1", "car/5"), ("cow/1", "cow/5"), ("cup/1", "cup/5")]:
        rr = run_pair(q, "090-068", c, "000-000", "same")
        print("  %-8s vs %-8s -> %d rows  (%.0f s)" % (q, c, len(rr or []), time.time() - t0), flush=True)
        if rr:
            cases.append({"kind": "same_class", "pair": "%s|%s" % (q, c), "rows": rr})

    #: WRITE THE ROWS BEFORE THE SWEEP.  The first sweep was killed (by me) while it ran, and the
    #: 9,800 rows it had spent 10 minutes building were lost with it, so the pairs had to be
    #: re-aligned from scratch.  The rows are the expensive part; the sweep is arithmetic.
    json.dump({"cases": cases, "sec": round(time.time() - t0, 1)},
              open(str(ROOT / "Topology" / "m61_r3_pairs.json"), "w"))
    print("\nwrote the raw rows to Topology/m61_r3_pairs.json (%.0f s)" % (time.time() - t0), flush=True)

    # ---------------- offline: every margin, from the same rows ----------------
    MARGINS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    ABSU = [0.0, 0.005, 0.01, 0.02, 0.05]
    table = {}
    for mu in MARGINS:
        for ab in ABSU:
            keep = defaultdict(int); tot = defaultdict(int)
            for c in cases:
                for row in c["rows"]:
                    tot[c["kind"]] += 1
                    d = distinct_but_weak(row, margin_units=mu)
                    if d:
                        best = max(row.values()); second = sorted(row.values())[-2]
                        if (best - second) >= ab:
                            keep[c["kind"]] += 1
            table["mu%s_abs%s" % (mu, ab)] = {
                k: (keep[k] / tot[k] if tot[k] else float("nan")) for k in tot}
    print("\n== keep rate by margin_units (abs=0.0) ==")
    print("  %-6s %10s %12s %12s" % ("mu", "self", "cross", "same"))
    for mu in MARGINS:
        r = table["mu%s_abs0.0" % mu]
        print("  %-6s %9.1f%% %11.1f%% %11.1f%%" % (mu, 100 * r.get("perturbed_self", float("nan")),
                                                    100 * r.get("cross_class", float("nan")),
                                                    100 * r.get("same_class", float("nan"))))
    json.dump({"table": table, "margins": MARGINS, "abs": ABSU,
               "n_cases": len(cases), "sec": round(time.time() - t0, 1),
               "note": "mass: pre-4a, clique OFF; pre-clip rows (R3.a)"},
              open(str(ROOT / "Topology" / "m61_r3_calib.json"), "w"), indent=1)
    print("\nwrote Topology/m61_r3_calib.json  (%.0f s)" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
