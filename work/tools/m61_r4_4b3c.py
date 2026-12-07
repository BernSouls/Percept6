"""M61 / R4 -- finish 4b and 3c.

4b(i) per class, the share of candidate SOURCE_FRAME_PLACEMENT edges whose source frame the
      coherence gate abstains on, counted at EMITTED NODES (not field samples);
4b(ii) frame-angle repeatability: for mapped node pairs in TRUE cross-view pairs vs IMPOSTOR
      pairs, the per-class frame-angle difference distribution -> fills `per_class`.
3c    landmark repeatability from MATCHED counts, true pair vs impostor, per node class.

One graph build per image; the matches come from one alignment per pair (mass: pre-4a, clique OFF).
"""
from __future__ import annotations
import json, math, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"


def _xy(sub, n):
    """A node's (x, y) from the graph's own `anchor_of_node`.  `subgraph.nodes` is a frozenset of
    ids, not a mapping of attributes -- reading it as a mapping is what broke the first attempt."""
    a = getattr(sub, "anchor_of_node", None) or {}
    p = a.get(int(n))
    if p is None:
        #: an anchorless node is UNMEASURED for this purpose, so the caller SKIPS it rather than
        #: inventing a position or dropping the whole pair (abstention over fabrication)
        return None
    return float(p[0]), float(p[1])


def ang_diff(a, b):
    d = (float(a) - float(b)) % math.pi
    return min(d, math.pi - d)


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
    from matching import placement_edges as PE

    #: one object per class, a TRUE cross-view pair and one IMPOSTOR pair
    objs = ["apple/1", "car/1", "cow/1", "cup/1", "dog/1", "horse/1", "pear/1", "tomato/1"]
    QVIEW, TRUTH_VIEW = "090-068", "068-090"
    print("R4: 4b/3c on %d objects; true pair = %s vs %s, impostor = vs another class at 000-000"
          % (len(objs), QVIEW, TRUTH_VIEW))
    print("  projected ~%.1f h at ~90 s/pair" % (len(objs) * 2 * 90 / 3600.0), flush=True)

    per_class, land, t0 = {}, {}, time.time()
    for ob in objs:
        cls = ob.split("/")[0]
        qp = LB.image_path(CORPUS, ob, view=QVIEW)
        tp = LB.image_path(CORPUS, ob, view=TRUTH_VIEW)
        #: an impostor from a DIFFERENT class -- no true correspondence exists
        imp = [o for o in objs if o.split("/")[0] != cls][0]
        ip = LB.image_path(CORPUS, imp, view="000-000")

        FE.apply_recipe(); FE.clear_cells()
        qimg, qg, _ = FE.cell(qp, "m22pair")
        timg, tg, _ = FE.cell(tp, "m22pair")
        iimg, ig, _ = FE.cell(ip, "m22pair")

        # ---- 4b(i): SOURCE_FRAME_PLACEMENT candidates and gate abstention AT EMITTED NODES ----
        def frame_census(g, img):
            #: SOURCE_FRAME_PLACEMENT is a PLACE->PLACE relation and exists only on the JOINED
            #: graph (`PLACEMENT_DENSE_JOIN` is on in the shipped recipe).  `places_only` strips
            #: the dense layer, so the dense-layer walk here reads `g.subgraph` directly.
            """The gate's abstention at EMITTED NODES: `frame_at(ang, coh, x, y)` returns None when
            the local coherence is below FRAME_COHERENCE_MIN, which is exactly the gate refusing a
            frame.  Every EMITTED node that SOURCES a SOURCE_FRAME_PLACEMENT edge is asked."""
            ang, coh = PE.field_angles(img)
            sfp = [e for e in g.subgraph.edges
                   if str(getattr(e[2], "name", e[2])) == "SOURCE_FRAME_PLACEMENT"]
            srcs = sorted({int(e[0]) for e in sfp})
            abst = 0
            for n in srcs:
                p = _xy(g.subgraph, n)
                if p is None or PE.frame_at(ang, coh, p[0], p[1]) is None:
                    abst += 1
            return len(sfp), len(srcs), abst

        n_sfp, n_src, n_abst = frame_census(qg, qimg)
        # ---- 4b(ii)/3c: mapped pairs, frame-angle difference by class ----
        def pair_stats(g_a, i_a, g_b, i_b):
            a, b = PJ.places_only(g_a.subgraph), PJ.places_only(g_b.subgraph)
            res = J.joint_mcs(a, b, g_a.sigs, g_b.sigs, placement_images=(i_a, i_b))
            m = dict(res.mapping)
            (ang_a, coh_a), (ang_b, coh_b) = PE.field_angles(i_a), PE.field_angles(i_b)
            by = defaultdict(list)
            for u, v in m.items():
                su, sv = g_a.sigs.get(int(u)), g_b.sigs.get(int(v))
                cu = (su or (None,))[0]; cv = (sv or (None,))[0]
                if cu is None or cu != cv:
                    continue
                pa, pb = _xy(g_a.subgraph, int(u)), _xy(g_b.subgraph, int(v))
                if pa is None or pb is None:
                    continue
                xa, ya = pa
                xb, yb = pb
                #: `frame_at` returns (angle, coherence) or None below the bar -- the ANGLE is
                #: element 0; taking the tuple itself silently made every difference a TypeError
                fa = PE.frame_at(ang_a, coh_a, xa, ya)
                fb = PE.frame_at(ang_b, coh_b, xb, yb)
                if fa is None or fb is None:
                    continue
                #: an AXIAL frame lives on [0, pi), so the difference is folded into pi/2-scale
                by[str(cu)].append(ang_diff(fa[0], fb[0]))
            return by, len(m)

        true_by, n_true = pair_stats(qg, qimg, tg, timg)
        imp_by, n_imp = pair_stats(qg, qimg, ig, iimg)

        pc = {}
        for c in sorted(set(true_by) | set(imp_by)):
            t = true_by.get(c, []); i = imp_by.get(c, [])
            pc[c] = {
                "true_n": len(t), "true_median_deg": float(np.degrees(np.median(t))) if t else None,
                "true_share_lt15": float(np.mean([x < math.radians(15) for x in t])) if t else None,
                "imp_n": len(i), "imp_median_deg": float(np.degrees(np.median(i))) if i else None,
                "imp_share_lt15": float(np.mean([x < math.radians(15) for x in i])) if i else None,
            }
        per_class[cls] = {"sfp_edges": n_sfp, "sfp_sources": n_src, "sfp_abstained": n_abst,
                          "sfp_abstain_share": (n_abst / n_src) if n_src else None,
                          "n_mapped_true": n_true, "n_mapped_imp": n_imp, "frames": pc}
        # ---- 3c landmark repeatability: matched-above-null counts per node class ----
        def matched_counts(g_a, g_b, m):
            out = defaultdict(lambda: [0, 0])
            for u, v in m.items():
                cu = (g_a.sigs.get(int(u)) or (None,))[0]
                cv = (g_b.sigs.get(int(v)) or (None,))[0]
                if cu is None or cu != cv:
                    continue
                out[str(cu)][1] += 1
            for cu, cnt in (( (g_a.sigs.get(int(u)) or (None,))[0], 0) for u in g_a.subgraph.nodes):
                if cu is not None:
                    out[str(cu)][0] += 1
            return {k: {"query_nodes": v[0], "matched": v[1]} for k, v in out.items()}

        ta, ba = PJ.places_only(qg.subgraph), PJ.places_only(tg.subgraph)
        r_t = J.joint_mcs(ta, ba, qg.sigs, tg.sigs, placement_images=(qimg, timg))
        ia2, ib2 = PJ.places_only(qg.subgraph), PJ.places_only(ig.subgraph)
        r_i = J.joint_mcs(ia2, ib2, qg.sigs, ig.sigs, placement_images=(qimg, iimg))
        land[cls] = {"true": matched_counts(qg, tg, dict(r_t.mapping)),
                     "imp": matched_counts(qg, ig, dict(r_i.mapping))}

        print("  %-8s sfp %5d edges / %5d srcs / %4d abstained (%.1f%%)  true_m %4d imp_m %4d  %.0f s"
              % (cls, n_sfp, n_src, n_abst, 100 * (n_abst / n_src if n_src else 0), n_true, n_imp,
                 time.time() - t0), flush=True)

    json.dump({"per_class": per_class, "landmarks": land,
               "sec": round(time.time() - t0, 1),
               "note": "mass: pre-4a, clique OFF; 4b(i) counted at EMITTED NODES; 4b(ii) fills per_class"},
              open(str(ROOT / "Topology" / "m61_r4_4b3c.json"), "w"), indent=1)

    print("\n== 4b(i) SOURCE_FRAME_PLACEMENT abstraction at EMITTED NODES ==")
    for c, v in per_class.items():
        print("  %-8s %5d/%5d = %5.1f%% of sources gated"
              % (c, v["sfp_abstained"], v["sfp_sources"], 100 * (v["sfp_abstain_share"] or 0)))
    print("\n== 4b(ii) frame-angle repeatability (median deg, true vs impostor) ==")
    for c, v in per_class.items():
        for k, f in list(v["frames"].items())[:2]:
            print("  %-8s %-18s true %5s (n=%d)  imp %5s (n=%d)"
                  % (c, k, f["true_median_deg"], f["true_n"], f["imp_median_deg"], f["imp_n"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
