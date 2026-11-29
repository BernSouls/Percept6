"""M40 Part 1, item 4: build the b* axis' own bin edges, in a SEPARATE file.

    python Topology/m40_fixes.py --bstar-edges

The ruler is the one the committed file was built with: the REFERENCE view's own values, over the
same pool (80 objects at `000-000`, `data/placement_records_m32.npz`), label-free quantiles, no
class touched.  The only addition is the b* axis: `describe` had been binning b* with a*'s edges
(the two chromatic directions of the same plane, measured on different distributions), and that
is what `PLACEMENT_BAG_BSTAR_EDGES` switches away from.

The committed file `matching/placement_bag_edges.json` is NOT rewritten: this writes
`matching/placement_bag_edges_bstar.json` with the two b* keys and nothing else.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]


def bstar_edges() -> Dict[str, Any]:
    from matching import placement_bag as BAG
    from matching import placement_records as PR
    src = os.path.join(ROOT, "data", "placement_records_m32.npz")
    t0 = time.time()
    cells = PR.load_cells(src, [BAG.REF_VIEW])
    pool = [cells[k] for k in cells]
    built = BAG.edges_from(pool, bstar=True)
    out = {"version": 1, "ref_view": BAG.REF_VIEW, "bstar": True,
           "objects": built["objects"], "places": built["places"],
           "q": {k: built["q"][k] for k in ("ab1_b", "ab2_b")},
           "provenance": {"built": time.strftime("%Y-%m-%d"), "mission": "M40 item 4",
                          "objects": built["objects"], "places": built["places"],
                          "source": os.path.relpath(src, ROOT), "view": BAG.REF_VIEW,
                          "rule": "per-block quantiles of the REFERENCE view's own b* values, "
                                  "label-free; the same pool and the same rule as the committed "
                                  "a* ruler",
                          "seconds": round(time.time() - t0, 1)}}
    BAG.save_edges(out, BAG.BSTAR_EDGES_PATH)
    return {"file": os.path.relpath(BAG.BSTAR_EDGES_PATH, ROOT),
            "objects": out["objects"], "places": out["places"],
            "seconds": out["provenance"]["seconds"],
            "ab1_b": out["q"]["ab1_b"][:3], "ab1_a": BAG.load_edges()["q"]["ab"][0][:3]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bstar-edges", action="store_true")
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.bstar_edges:
        print(json.dumps(bstar_edges(), indent=1))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
