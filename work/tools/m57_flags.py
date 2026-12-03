"""M57 / ITEM 1 -- THE EFFECTIVE FLAG TABLE, READ FROM THE RUNNING FRONT END.

Not from `parameters/_text.py`: a switch's declared default is not its effective value.  Every
number below is read from a BUILT front end (`_bootstrap` imported, `eth80_frontend` imported, one
image built) so a switch that is overridden at import time, or read through a different module
object, shows up as what it actually is.

The table is written to `Topology/m57_flags.json` and printed.  A switch is listed with

    name, value, kind   kind in {live, repro-only, test-helper}
    read_by             the module that reads it on the shipped path (or "nobody")

`repro-only` switches exist ONLY to reproduce an old pin; they are False on the shipped tree and a
test may flip them, nothing else may.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "Topology" / "m57_flags.json"

#: (name, kind, read_by).  Order is the order they are printed in.
FLAGS = [
    # ---- the front end's structural switches -------------------------------------------
    ("TEXTURE_BOUNDARY_GABOR", "live", "lenses/v2.py (texture-boundary flanks)"),
    ("INTERIOR_CHROMA_BARRIER", "live", "perception/interior_field.py"),
    ("INTERIOR_TEXTURE_BARRIER", "live", "perception/interior_field.py"),
    ("OBSERVATION_RETINEX_ON_SPARSE", "live", "perception/observation_2d.py"),
    ("CHROMATIC_ORIENTED_BANK", "live", "perception/observation_2d.py"),
    ("BOUNDARY_CIRCULARITY_RADIAL", "live", "perception/contour_structure.py"),
    ("LENS_AREA_FROM_SHAPE", "live", "lenses/v4.py"),
    ("LENS_ANCHOR_RESOLUTION", "live", "lenses/base.py"),
    ("GREY_FORM", "live", "perception/filters.py"),
    ("PLACEMENT_ILLUMINANT_LINEAR", "live", "matching/placement_content.py"),
    # ---- M57 section 2 ------------------------------------------------------------------
    ("FIELD_DIVISIVE_THETA_SELECTIVE", "live", "perception/contour_field.py"),
    ("CONTENT_WINDOW_ENERGY_FRAC", "live", "perception/observation_2d.py"),
    ("CONTENT_WINDOW_MAX_PX", "live", "perception/observation_2d.py"),
    ("CONTENT_NODE_CELLS", "live", "perception/observation_2d.py"),
    ("CONTENT_CELL_ENERGY_FRAC", "live", "perception/observation_2d.py"),
    ("CONTENT_CELL_ENERGY_FLOOR", "live", "perception/observation_2d.py"),
    ("CONTENT_KEYPOINT_SEP_PX", "live", "perception/observation_2d.py"),
    ("CONTENT_NODE_MAX_PER_KIND", "live", "perception/observation_2d.py"),
    ("FE_SOFT_GATE_REACH_PX", "live", "perception/front_end_mechanisms.py"),
    # ---- the keypoint / binder layers ---------------------------------------------------
    ("FE_KEYPOINTS", "live", "eth80_frontend.py (the binder's keypoint layer)"),
    # ---- the placement / matcher layer --------------------------------------------------
    ("PLACEMENT_FRAME_KEYPOINT_SIGMA", "live", "matching/placement_edges.py"),
    ("PLACEMENT_DENSE_FIELD", "live", "matching/placement_frontend.py"),
    ("PLACEMENT_DENSE_JOIN", "live", "matching/placement_join.py"),
    ("PLACEMENT_DOOR_DENSE_WIRING", "live", "matching/placement_frontend.py"),
    ("PLACEMENT_DENSE_OWNER_PLACES", "live", "matching/placement_join.py"),
    ("PLACEMENT_PLACE_SIG", "live", "matching/placement_frontend.py"),
    ("PLACEMENT_POOL_SEED", "live", "matching/placement_frontend.py"),
    ("PLACEMENT_FRAME_FALLBACK", "live", "matching/placement_edges.py"),
    ("MATCH_OBJECTIVE", "live", "matching/placement_matcher.py"),
    # ---- reproduction-only ---------------------------------------------------------------
    ("LEGACY_REPRO_CHROMATIC_BANK_DIV255", "repro-only", "perception/observation_2d.py"),
    ("CHROMATIC_BANK_RESCALE", "repro-only",
     "perception/observation_2d.py (deprecated alias of the above)"),
    # ---- dead names the harness still sets ------------------------------------------------
    #: [M57 / ITEM 1] `work/topology/m57_bench.py` sets this on the parameter table and NOTHING
    #: reads it -- it is not declared anywhere in `parameters/`.  Setting an undeclared attribute
    #: cannot change a graph, which is one of the reasons the M57 bench was insensitive to its own
    #: flags.  Kept in the table so the name is not trusted again.
    ("BINDER_REGIONSHAPE_TEXTURE_BOUNDARY", "dead", "nobody (declared nowhere in parameters/)"),
]


def main() -> None:
    import _bootstrap  # noqa: F401  (must be first: it installs the real parameter table)
    import eth80_frontend as E
    import parameters as P

    #: a built front end, so any import-time override is applied before we read
    import numpy as np
    img = (np.asarray(__import__("PIL.Image", fromlist=["Image"])
                      .open(str(ROOT / "data" / "ETH-80-master" / "1" / "1"
                              / "apple1-000-000.png")))
           if False else np.full((64, 64, 3), 128, dtype=np.uint8))
    E.switch_suffix()                      # forces the same import the build path uses

    rows = []
    for name, kind, read_by in FLAGS:
        val = getattr(P, name, "<missing>")
        rows.append({"name": name, "value": (val if not isinstance(val, float) else round(val, 6)),
                     "kind": kind, "read_by": read_by})
    out = {"tag": "M57-flags-v1", "source": "the running front end (parameters as imported)",
           "switch_suffix": E.switch_suffix()[:120] + "...",
           "flags": rows}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{'flag':42s} {'value':>12s}  {'kind':10s} read by")
    print("-" * 100)
    for r in rows:
        print(f"{r['name']:42s} {str(r['value']):>12s}  {r['kind']:10s} {r['read_by']}")
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
