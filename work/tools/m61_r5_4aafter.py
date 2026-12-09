"""M61 / R5 -- THE REAL 4a-AFTER: the same 32-object DEV read with the material clique ON.

Rule: Topology/M61_R5_RULE.md (pushed before this file).  Starts at K=6, divergence floor off.

Every channel and every edge kind is recorded per pair from ONE alignment, so the post-4a numbers
are commensurable with the pre-4a ones (R1's re-labelled read) and can be compared by
object-clustered CI rather than by eye.  Mass version is stamped in the output.
"""
from __future__ import annotations
import json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"
K = int(os.environ.get("M61_K", "6"))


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

    P.MATERIAL_CLIQUE_KNN_K = K
    P.MATERIAL_DIVERGENCE_FLOOR = 0.0
    assert int(P.MATERIAL_CLIQUE_KNN_K) == K, "the clique parameter did not take"
    dev = list(LB.split_queries("dev"))
    print("4a-AFTER: K=%d, floor=0.0, %d queries x 8 = %d pairs" % (K, len(dev), len(dev) * 8))
    print("  mass: POST-4a.  projected ~%.1f h at a measured 66 s/pair"
          % (len(dev) * 8 * 66 / 3600.0), flush=True)
    rows, t0 = [], time.time()
    for qi, q in enumerate(dev, 1):
        qp = LB.image_path(CORPUS, q, view=LB.QUERY_VIEW)
        for c in LB.shortlist(q, 8):
            cp = LB.image_path(CORPUS, c, view="000-000")
            FE.apply_recipe(); FE.clear_cells()
            qimg, qg, _ = FE.cell(qp, "m22pair")
            cimg, cg, _ = FE.cell(cp, "m22pair")
            a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
            res = J.joint_mcs(a, b, qg.sigs, cg.sigs, placement_images=(qimg, cimg))
            rec = getattr(res, "scorer_record", None) or {}
            nt = (rec or {}).get("terms") or {}
            by_kind = defaultdict(float); cnt = defaultdict(int)
            m = dict(res.mapping)
            for x, y, et in a.edges:
                u, v = m.get(x), m.get(y)
                if u is None or v is None:
                    continue
                # [M62 / M2e] removed the dead `w = rev.get(int(u))` line (w was never read);
                # `rev` is no longer needed here.
                c2 = J.edge_pair_credit(a, b, x, y, int(u), int(v), et)
                if c2:
                    by_kind[str(getattr(et, "name", et))] += float(c2)
                    cnt[str(getattr(et, "name", et))] += 1
            rows.append({"query": q, "cand": c, "is_truth": LB.object_of(q) == LB.object_of(c),
                         "score": float(res.score_shipped),
                         "node_query": nt.get("node_query"), "node_stored": nt.get("node_stored"),
                         "edge": nt.get("edge"), "place": nt.get("place"),
                         "n_mapped": int(len(m)),
                         "kinds": dict(by_kind), "kind_pairs": dict(cnt)})
        print("  [%d/%d] %-9s %5.0f s" % (qi, len(dev), q, time.time() - t0), flush=True)
    out = {"k": K, "mass": "POST-4a, clique ON K=%d, divergence floor 0.0" % K,
           "sec": round(time.time() - t0, 1), "rows": rows}
    json.dump(out, open(str(ROOT / "Topology" / ("m61_r5_k%d.json" % K)), "w"), indent=1)
    print("\nwrote Topology/m61_r5_k%d.json (%.0f s)" % (K, time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
