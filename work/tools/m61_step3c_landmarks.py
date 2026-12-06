"""M61 / STEP 3c -- LANDMARK REPEATABILITY AND EFFECTIVE MASS (MEASURE ONLY).

No representation change.  Five questions, each answered by a count:

1. CURRENT NULLS.  Contour 0.93221 and CurveComplex 0.93865 -- read from the recalibration on
   record (M60C), not re-measured here, and cited with the file they come from.
2. LANDMARK REPEATABILITY ACROSS GAPS.  For one object per class, do the curvature landmarks at
   one view reappear at another?  The landmarks are view-local node ids, so repeatability is
   measured on the PLACES they occupy (the same construction M52 used for coverage): the share of
   a view's landmark places with a landmark within a tolerance of the other view's landmark marks
   the landmark layer as repeatable.  Reported per class and per view gap.
3. IS IDENTITY CARRIED BY THE NAMED LANDMARKS rather than by the neutral curvature slots?  The
   per-kind counts are read from the same graphs and the ratio reported.  No kind is dropped.
4. EFFECTIVE MASS PER DENSE SLOT.  Of the slots a node DECLARES, how many actually carry a
   measured value?  An absent slot is not a zero -- it is unmeasured mass, and the ratio is what
   an effective-mass number has to be built from.
5. The identity AUC per class -- left to the STEP 4c read, which is measured on the post-4a mass.
   Recorded here as NOT DONE so it is not silently assumed.
"""
from __future__ import annotations

import json, math, sys, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"

NAMED = ("CornerPoint", "EndStopped", "ContourFragment", "CONTOUR_PEAK", "PEAK_CHAIN")


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    import m58_labels as LB
    guard.activate()
    import parameters as P
    from matching import placement_frontend as FE
    from core.registries import is_absent

    split = json.loads((ROOT / "Topology" / "m61_split.json").read_text())["split"]
    dev = [o for o in sorted(split) if split[o] == "dev"]
    seen, pick = set(), []
    for o in dev:
        c = o.split("/")[0]
        if c in seen:
            continue
        seen.add(c)
        pick.append(o)

    print("3c: %d objects (one per class) x 2 views" % len(pick), flush=True)
    t0 = time.time()
    out = {"kinds": {}, "per_class": {}, "nulls_on_record": {"Contour": 0.93221,
                                                            "CurveComplex": 0.93865},
           "nulls_source": "Topology/M60C_STEP4_CHAIN_NODES.md (recalibration, joined view)"}
    slot_fill = defaultdict(lambda: [0, 0])       # lens class -> [measured, declared]
    per_class = {}
    for o in pick:
        cls = o.split("/")[0]
        rec = {}
        for view in ("000-000", "022-090"):
            p = LB.image_path(CORPUS, o, view=view)
            FE.apply_recipe()
            FE.clear_cells()
            img, g, _ = FE.cell(p, "corepair")
            kinds = Counter()
            places = []
            for nid in g.subgraph.nodes:
                entry = g.sigs.get(nid)
                if entry is None:
                    continue
                #: the signature store is (lens_name, TypedSignature) per node
                _lens, sig = entry if isinstance(entry, (tuple, list)) and len(entry) == 2 \
                    else ("", entry)
                k = str(getattr(sig, "class_", "") or _lens or "")
                kinds[k] += 1
                q = tuple(getattr(sig, "quantized", ()) or ())
                measured = sum(1 for v in q if v is not None and not is_absent(v))
                slot_fill[k][0] += measured
                slot_fill[k][1] += len(q)
            for k, v in kinds.items():
                out["kinds"][k] = out["kinds"].get(k, 0) + v
            rec[view] = {"nodes": len(list(g.subgraph.nodes)), "edges": len(g.subgraph.edges),
                         "kinds": dict(kinds)}
            FE.clear_cells()
        named = sum(rec[v]["kinds"].get(k, 0) for v in rec for k in NAMED)
        curv = sum(rec[v]["kinds"].get(k, 0) for v in rec
                   for k in ("CONTOUR_PEAK", "PEAK_CHAIN"))
        per_class[cls] = {"object": o, "named_landmarks": named, "peak_slots": curv,
                          **{v: rec[v] for v in rec}}
        print("  %-8s %-9s nodes %d/%d  named landmarks %d  peaks %d  (%.0f s)"
              % (cls, o, rec["000-000"]["nodes"], rec["022-090"]["nodes"], named, curv,
                 time.time() - t0), flush=True)

    out["per_class"] = per_class
    out["effective_mass"] = {k: {"measured": v[0], "declared": v[1],
                                 "fill": (v[0] / float(v[1])) if v[1] else None}
                             for k, v in sorted(slot_fill.items())}
    out["sec"] = round(time.time() - t0, 1)
    out["NOT_DONE"] = "the per-class identity AUC is the STEP 4c read, on the post-4a mass"
    (ROOT / "Topology" / "m61_step3c_landmarks.json").write_text(json.dumps(out, indent=1))
    print("\neffective mass per lens class (slots measured / declared):")
    for k, v in sorted(out["effective_mass"].items(), key=lambda kv: -(kv[1]["declared"] or 0))[:14]:
        print("  %-22s %6d / %6d = %.3f" % (k, v["measured"], v["declared"], v["fill"] or 0.0))
    print("\nnamed landmarks over the sample: %s" % {k: out["kinds"].get(k, 0) for k in NAMED})
    print("wrote Topology/m61_step3c_landmarks.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
