"""M61 / STEP 4a -- the edge mass as it stands, per kind, before any clique limiting.

Reuses the DEV rows already on disk where possible; where a per-kind breakdown is needed it reads
the graphs.  Prints the projection first (R4).
"""
from __future__ import annotations

import json, sys, time
from collections import Counter
from pathlib import Path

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

    print("edge census over the DEV pool: 32 objects x 1 view = 32 graph builds, ~3-5 min", flush=True)
    t0 = time.time()
    per_obj, kinds = {}, Counter()
    objs = sorted(json.loads((ROOT / "Topology" / "m61_split.json").read_text())["split"])
    dev = [o for o in objs if json.loads((ROOT / "Topology" / "m61_split.json").read_text())
           ["split"][o] == "dev"]
    for i, o in enumerate(dev, 1):
        p = LB.image_path(CORPUS, o, view="000-000")
        FE.apply_recipe()
        FE.clear_cells()
        _img, g, _ = FE.cell(p, "corepair")
        c = Counter(str(et) for _x, _y, et in g.subgraph.edges)
        per_obj[o] = dict(c)
        kinds.update(c)
        FE.clear_cells()
        if i % 8 == 0:
            print("  %d/%d objects, %.0f s" % (i, len(dev), time.time() - t0), flush=True)

    total = sum(kinds.values())
    order = sorted(kinds.items(), key=lambda kv: -kv[1])
    share = {k: v / float(total) for k, v in kinds.items()}
    print("\n%d edges over %d DEV objects; share of the edge term:" % (total, len(dev)))
    for k, v in order:
        print("  %-34s %7d  %5.1f%%" % (k, v, 100 * share[k]))
    out = {"objects": dev, "per_object": per_obj, "kinds": dict(kinds), "total": total,
           "share": share, "sec": round(time.time() - t0, 1)}
    (ROOT / "Topology" / "m61_step4a_before.json").write_text(json.dumps(out, indent=1))
    print("\nwrote Topology/m61_step4a_before.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
