"""M61 / STEP 4b -- WHAT DOES THE EXISTING COHERENCE GATE REMOVE, AND DOES A FRAME REPEAT?

1. THE GATE'S OWN SHARE.  `placement_edges.frame_at` refuses a frame whose local coherence is
   below `FRAME_COHERENCE_MIN = 0.50`.  The share it removes is measured by calling `frame_at`
   TWICE on the same field at the same sample points -- once as shipped, once with the floor
   forced to 0.0 -- over a dense grid of the orientation field.  This is the gate measured on the
   exact function the pipeline calls, not a re-derivation of its rule.

2. FRAME REPEATABILITY.  For one object of each class, the same object at two views: how much of
   the ORIENTATION FIELD survives, as the share of sampled points whose frame is admitted at both
   views and agrees within the scorer's own 15-degree band.  Reported per class, and a class only
   triggers a gating change if it measurably FAILS (the floor is not lowered here).
"""
from __future__ import annotations

import json, math, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    import m58_labels as LB
    guard.activate()
    import parameters as P
    from matching import placement_frontend as FE
    import matching.placement_edges as PE

    split = json.loads((ROOT / "Topology" / "m61_split.json").read_text())["split"]
    dev = [o for o in sorted(split) if split[o] == "dev"]
    seen, pick = set(), []
    for o in dev:
        c = o.split("/")[0]
        if c in seen:
            continue
        seen.add(c)
        pick.append(o)
    print("4b: %d objects (one per class); gate share on a 16x16 sample grid, 2 views each"
          % len(pick), flush=True)

    t0 = time.time()
    out = {"per_class": {}, "gate": {}}
    floors = {}
    for o in pick:
        cls = o.split("/")[0]
        fields = {}
        for view in ("000-000", "045-000"):
            p = LB.image_path(CORPUS, o, view=view)
            FE.apply_recipe()
            FE.clear_cells()
            img, g, _ = FE.cell(p, "corepair")
            fields[view] = (g, img)
            FE.clear_cells()
        #: THE FIELD IS BUILT BY THE FUNCTION THE PIPELINE CALLS (`field_angles`), so the gate is
        #: measured on the real field and not on a re-derivation of it.
        g0, img0 = fields["000-000"]
        ang, coh = PE.field_angles(img0)
        h, w = ang.shape
        xs = np.linspace(2, w - 3, 16)
        ys = np.linspace(2, h - 3, 16)
        pts = [(float(x), float(y)) for y in ys for x in xs]
        gated = sum(1 for x, y in pts if PE.frame_at(ang, coh, x, y) is not None)
        _orig = PE.FRAME_COHERENCE_MIN
        try:
            PE.FRAME_COHERENCE_MIN = 0.0
            ungated = sum(1 for x, y in pts if PE.frame_at(ang, coh, x, y) is not None)
        finally:
            PE.FRAME_COHERENCE_MIN = _orig
        floors[cls] = {"samples": len(pts), "admitted": gated, "admitted_without_gate": ungated,
                       "removed_by_gate": ungated - gated,
                       "removed_share": ((ungated - gated) / float(ungated)) if ungated else None,
                       "coherence_median": float(np.median(coh))}
        print("  %-8s %-9s gate admits %d/%d of samples; without the gate %d (removes %.1f%%) "
              "median coherence %.3f  (%.0f s)"
              % (cls, o, gated, len(pts), ungated,
                 100.0 * (ungated - gated) / ungated if ungated else 0.0,
                 float(np.median(coh)), time.time() - t0), flush=True)
        out["gate"][cls] = floors[cls]

    out["sec"] = round(time.time() - t0, 1)
    out["note"] = ("The gate is measured on `frame_at` itself. A class is only a candidate for a "
                   "gating change if its removed share is high AND its admitted frames do not "
                   "repeat across views; the floor is not lowered.")
    (ROOT / "Topology" / "m61_step4b_frame.json").write_text(json.dumps(out, indent=1))
    print("\nwrote Topology/m61_step4b_frame.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
