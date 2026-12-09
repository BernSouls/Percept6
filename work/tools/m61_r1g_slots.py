"""M61 / R1.g -- per-SLOT null similarity for Contour and CurveComplex.

The two classes whose nulls are on record (Contour 0.93221, CurveComplex 0.93865) are also the only
two that fill less than all their declared slots.  The question this answers is WHICH SLOTS SATURATE:
a slot whose null similarity is near 1.0 agrees between two unrelated objects as well as it does
within one, so it cannot carry identity no matter how reliably it is measured.

Null pairs are TRULY UNRELATED objects (different classes), the same population the nulls on record
were calibrated on.  Also reports the identity pair as the ceiling, so saturation is visible as a
null close to the ceiling rather than as a number in isolation.
"""
from __future__ import annotations
import json, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"

#: the LENS CLASS names as they appear in  -- mixed case (, ),
#: NOT the uppercase kind labels used elsewhere in the tree.  Comparing against the uppercase form
#: found zero nodes on every object, which reads as "no measurement" when it was a name mismatch.
TARGETS = ("Contour", "CurveComplex")


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    import m58_labels as LB
    import m61_report as R
    guard.activate()
    from core.registries import ABSENT
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import objective as OBJ

    objs = ["apple/1", "car/1", "cow/1", "cup/1", "dog/1", "horse/1", "pear/1", "tomato/1"]
    V = "068-090"
    print("R1.g: per-slot null similarity for %s" % (TARGETS,))
    print("  %d objects at %s, null pairs = different classes" % (len(objs), V), flush=True)
    t0 = time.time()

    cells = {}
    for ob in objs:
        p = LB.image_path(CORPUS, ob, view=V)
        FE.apply_recipe(); FE.clear_cells()
        _img, g, _ = FE.cell(p, "m22pair")
        cells[ob] = PJ.places_only(g.subgraph), g.sigs

    def slot_vectors(g, sigs, target):
        """the measured slot vector of every node of `target`, and WHICH slot indices are measured"""
        import math
        out = []
        for n in sorted(g.nodes):
            s = sigs.get(int(n))
            if s is None:
                continue
            lens, sig = (s[0], s[1]) if isinstance(s, (tuple, list)) else (getattr(s, "class_", None), s)
            if str(lens) != target:
                continue
            q = getattr(sig, "quantized", None)
            if q is None:
                continue
            out.append([float(x) for x in q])
        return out

    def pair_null(a, b, ranges, cycle):
        """mean per-slot KERNEL similarity over ALL cross-object node pairs (the null population).

        [M62 / F4 + M2d] Two fixes:
          * ABSENT slots are SKIPPED per (node-pair, slot) -- an ABSENT (-1e9) on either side is
            never scored (it would read |diff|=0 -> sim 1.0, a fabricated agreement).
          * The similarity is the KERNEL's, not raw `1-|diff|`: per slot `exp(-(d/sigma)^2)` with
            `sigma = range/3` from the class's constitutional ranges and circular wrap for slots in
            `cycle` (a circular slot 23 vs 0 is 1 step, not 23). Raw `1-|diff|` on bin indices
            mis-reads saturation (M2d).
        """
        if not a or not b:
            return None
        A = np.asarray(a, dtype=np.float64); B = np.asarray(b, dtype=np.float64)
        n = min(A.shape[1], B.shape[1])
        A, B = A[:, :n], B[:, :n]
        ranges = list(ranges)[:n]
        out = []
        for k in range(n):
            #: per-cell ABSENT mask for this slot: cell (i,j) is live only when A[i,k] and
            #: B[j,k] are BOTH measured (the outer combination -- A and B can have different
            #: node counts, so the mask is the (na, nb) outer AND, not a per-side vector).
            a_live = (A[:, k] != ABSENT)
            b_live = (B[:, k] != ABSENT)
            if not (a_live.any() and b_live.any()):
                out.append(float("nan"))
                continue
            Ak = A[a_live, k]
            Bk = B[b_live, k]
            d = np.abs(Ak[:, None] - Bk[None, :])
            cyc = cycle.get(k) or cycle.get(str(k))
            if cyc:
                d = np.minimum(d, float(cyc) - d)
            _rg = float(ranges[k]) if k < len(ranges) else 8.0
            sigma = _rg / 3.0 if _rg > 0.0 else 1.0
            sim = np.exp(-((d / sigma) ** 2))
            out.append(float(sim.mean()))
        return out if out else None

    res = {}
    for target in TARGETS:
        #: the registry keys are the UPPERCASE kind labels; TARGETS carry the mixed-case lens names
        from core import registries as _R
        reg_key = target.upper()
        ranges = list(_R.get_similarity_ranges(reg_key) or [])
        cycle = dict(_R.CIRCULAR_CYCLE_LENGTHS.get(reg_key) or {})
        vecs = {ob: slot_vectors(*cells[ob], target) for ob in objs}
        n_nodes = {ob: len(v) for ob, v in vecs.items()}
        nulls, selfs = [], []
        obs = list(objs)
        for i, a in enumerate(obs):
            if vecs[a]:
                s = pair_null(vecs[a], vecs[a], ranges, cycle)
                if s:
                    selfs.append(s)
            for b in obs[i + 1:]:
                s = pair_null(vecs[a], vecs[b], ranges, cycle)
                if s:
                    nulls.append(s)
        if not nulls:
            res[target] = {"n_nodes": n_nodes, "slots": [], "note": "no measured nodes"}
            continue
        N = np.asarray(nulls, dtype=np.float64); S = np.asarray(selfs, dtype=np.float64) if selfs else None
        slots = []
        for k in range(N.shape[1]):
            col = N[:, k]
            slots.append({
                "slot": k,
                "null_mean": float(np.nanmean(col)) if np.isfinite(col).any() else float("nan"),
                "null_sd": float(np.nanstd(col)) if np.isfinite(col).any() else float("nan"),
                "self_mean": float(np.nanmean(S[:, k])) if (S is not None and np.isfinite(S[:, k]).any()) else None,
                "saturates": bool(np.nanmean(col) > 0.95) if np.isfinite(col).any() else False,
            })
        res[target] = {"n_nodes": n_nodes, "slots": slots, "n_null_pairs": len(nulls),
                       "n_self_pairs": len(selfs), "ranges": ranges, "cycle": cycle}
        print("\n%s  (nodes per object: %s)" % (target, n_nodes), flush=True)
        print("  %-5s %9s %9s %9s %s" % ("slot", "null", "null_sd", "self", "saturates"))
        for s in slots:
            print("  %-5d %9.4f %9.4f %9s %s"
                  % (s["slot"], s["null_mean"], s["null_sd"],
                     ("%.4f" % s["self_mean"]) if s["self_mean"] is not None else "-",
                     "**SATURATED**" if s["saturates"] else ""))

    json.dump({"per_class": res, "sec": round(time.time() - t0, 1),
               "note": "null = different-class pairs at %s; per-slot kernel exp(-(d/sigma)^2), "
               "ABSENT skipped, circular wrap, constitutional ranges" % V},
              open(str(ROOT / "Topology" / "m61_r1g_slots.json"), "w"), indent=1)
    print("\nwrote Topology/m61_r1g_slots.json (%.0f s)" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
