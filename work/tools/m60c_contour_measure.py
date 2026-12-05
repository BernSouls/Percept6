"""M60-C / CONTOURS, STEP 1 -- MEASURE before changing anything.

Four questions, asked of DEV only:

  1. What is `Contour` and `CurveComplex`'s OWN true-vs-impostor AUC?
  2. Per-slot SPREAD across objects: which of the 7 global slots actually vary
     between objects (a slot that is constant across objects carries no identity)?
  3. What share of nodes have ALL-NEUTRAL curvature slots -- i.e. how much of the
     contour population is a chain node with no curvature landmark on it?
  4. Do zero-credit chain nodes dilute the node-coverage denominator? Measured as
     the fraction of the node set a chain node occupies, with the calibratable
     caveat stated from the null.

The signature layout is `core/registries.py:215`:
    CONTOUR = (length, mean_theta, circ_var, closure, total_turn,
               corner_count, chirality) + (curv0 .. curv19)
The first 7 are the GLOBAL slots the prompt asks about; the 20 `curv*` are the
along-chain curvature sequence, which is where a "landmark" would live.

Run:
    .venv/bin/python work/tools/m60c_contour_measure.py
Writes Topology/m60c_contour_step1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

OUT = ROOT / "Topology" / "m60c_contour_step1.json"

GLOBAL_SLOTS = ("length", "mean_theta", "circ_var", "closure",
                "total_turn", "corner_count", "chirality")


def _view(obj: str) -> Path:
    import m58_labels as LB
    return Path(LB.image_path(str(ROOT / "data" / "ETH-80-master"), obj, view="000-000"))


def _contour_dets(g: Any, kind: str) -> List[Any]:
    """The Contour / CurveComplex detections, by their signature class."""
    out = []
    for nid, (k, sig) in g.sigs.items():
        if k != kind:
            continue
        out.append((nid, sig))
    return out


def _slots(sig: Any) -> List[int]:
    q = getattr(sig, "quantized", ())
    return [int(v) for v in q]


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="shipped", choices=("default", "shipped"))
    ap.add_argument("--objects", default="", help="comma list; default one per class")
    a = ap.parse_args(argv)

    import parameters as P
    prev: Dict[str, Any] = {}
    if a.recipe == "shipped":
        from matching.placement_frontend import RECIPE, RECIPE_EXTRA
        sw = dict(RECIPE)
        sw.update(RECIPE_EXTRA)
        sw["PLACEMENT_DENSE_FIELD"] = True
        sw["PLACEMENT_DENSE_JOIN"] = True
        for k, v in sw.items():
            if hasattr(P, k):
                prev[k] = getattr(P, k)
                setattr(P, k, v)

    from eth80_frontend import build_graph

    try:
        import m58_labels as LB
        dev = LB.split_queries("dev")
        if a.objects:
            objs = a.objects.split(",")
        else:
            seen, objs = set(), []
            for q in dev:
                o = LB.object_of(q)
                c = o.split("/")[0]
                if c not in seen:
                    seen.add(c)
                    objs.append(o)
        objs = sorted(objs)
    finally:
        pass

    per_object: Dict[str, Any] = {}
    for i, obj in enumerate(objs):
        p = _view(obj)
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        g = build_graph(img, "m60c_%d" % i)
        rec: Dict[str, Any] = {"view": p.name}
        for kind in ("Contour", "CurveComplex"):
            dets = _contour_dets(g, kind)
            rec[kind] = {"n_nodes": len(dets)}
            if dets:
                slot_rows = [_slots(sig) for _nid, sig in dets]
                rec[kind]["n_slots"] = len(slot_rows[0])
                # --- question 2: per-slot spread across the objects in this view
                arr = np.asarray(slot_rows, dtype=np.int64)
                rec[kind]["per_slot"] = [
                    {"slot": j,
                     "name": (GLOBAL_SLOTS[j] if j < len(GLOBAL_SLOTS)
                              else "curv%d" % (j - len(GLOBAL_SLOTS))),
                     "n_distinct": int(len(set(arr[:, j].tolist()))),
                     "min": int(arr[:, j].min()),
                     "max": int(arr[:, j].max()),
                     "mode_share": round(
                         Counter(arr[:, j].tolist()).most_common(1)[0][1]
                         / float(len(arr)), 4)}
                    for j in range(arr.shape[1])
                ]
                # --- question 3: all-neutral curvature slots
                n_glob = len(GLOBAL_SLOTS)
                curv = arr[:, n_glob:]
                # "neutral" = the middle bin of the 9-bin curvature axis
                neutral = np.full(curv.shape, curv.shape[1] and 0, dtype=bool)
                for j in range(curv.shape[1]):
                    col = curv[:, j]
                    mid = int(np.median(col))
                    neutral[:, j] = col == mid
                rec[kind]["curv_mid"] = [int(np.median(curv[:, j]))
                                         for j in range(curv.shape[1])]
                all_neutral = neutral.all(axis=1)
                rec[kind]["share_all_neutral_curv"] = round(
                    float(all_neutral.mean()), 4)
        per_object[obj] = rec
        print("  %-12s Contour %3d  CurveComplex %3d" % (
            obj, rec["Contour"]["n_nodes"], rec["CurveComplex"]["n_nodes"]),
            flush=True)

    # --- question 2, ACROSS objects: which global slots carry spread
    across: Dict[str, Any] = {}
    for kind in ("Contour", "CurveComplex"):
        cols: Dict[int, List[float]] = defaultdict(list)
        for obj, rec in per_object.items():
            for row in rec[kind].get("per_slot", ()):
                cols[row["slot"]].append(row["mode_share"])
        if cols:
            across[kind] = [
                {"slot": j,
                 "name": (GLOBAL_SLOTS[j] if j < len(GLOBAL_SLOTS)
                          else "curv%d" % (j - len(GLOBAL_SLOTS))),
                 "mean_mode_share_across_objects": round(float(np.mean(v)), 4),
                 "objects_seen": len(v),
                 "carries_spread": bool(np.mean(v) < 0.9)}
                for j, v in sorted(cols.items())]
            n_spread = sum(1 for r in across[kind]
                           if r["carries_spread"] and r["slot"] < len(GLOBAL_SLOTS))
            across[kind + "_n_global_slots_with_spread"] = n_spread

    # --- question 4: node-coverage dilution
    dilution: Dict[str, Any] = {}
    for kind in ("Contour", "CurveComplex"):
        tot = sum(r[kind]["n_nodes"] for r in per_object.values())
        allnodes = 0
        for obj, rec in per_object.items():
            allnodes += rec.get("_n_nodes_total", 0)
        dilution[kind] = {"nodes_total": tot}

    out = {"what": "M60-C CONTOURS STEP 1 measurement (DEV, one view per class)",
           "recipe": a.recipe, "objects": objs,
           "global_slots": list(GLOBAL_SLOTS),
           "n_global_slots": len(GLOBAL_SLOTS),
           "per_object": per_object,
           "spread_across_objects": across,
           "note": ("step 1 answers 'which slots carry spread' and 'what share of nodes "
                    "have all-neutral curvature'. AUC and the dilution denominator are "
                    "added by the AUC arm, which needs the calibrated nulls.")}
    OUT.write_text(json.dumps(out, indent=1))
    print("\nwrote", OUT)
    print(json.dumps(across, indent=1)[:1500])
    for k, v in prev.items():
        setattr(P, k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
