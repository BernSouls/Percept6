"""M61 / STEP 6 v2 -- STAGE A (DEV), after the DISPOSITION (both re-alignment arms withdrawn).

96 queries (32 DEV objects x 3 bins N/M/F) x 8 candidates = 768 pairs.  ONE alignment per pair.
The baseline and every 5b charge variant are re-scored from that identical alignment (free);
`keep_zero` is recorded as a rejected arm.  No re-alignment arm runs (A-4a and A-5d withdrawn:
R5 retired the clique, R3 retired 5d).

Views come from R2's `Topology/m61_r2_views.json` (the per-query view rule): each row carries the
query_view and the stored_label, and the SAME stored_label is used for all 8 candidates.

Chunked: writes `Topology/m61_step6_stagea_<tag>.json` incrementally so a crash keeps the pairs done.

Usage: m61_step6_stagea.py [--tag NAME] [--start N] [--end N]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"


def _free_mb() -> int:
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=96)
    ap.add_argument("--views", default="m61_r2_views.json",
                    help="the view plan file (DEV or CONFIRM)")
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "Topology"))
    import m58_labels as LB
    import guard
    guard.activate()
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import joint_mcs as J

    #: the view plan produced by R2 (DEV) or STEP 7 (CONFIRM)
    plan = json.load(open(ROOT / "Topology" / a.views))["rows"]
    plan = plan[a.start:a.end]
    npairs = len(plan) * 8
    print("STEP 6 Stage A: %d queries x 8 = %d pairs (rows %d..%d), tag %s"
          % (len(plan), npairs, a.start, a.end, a.tag), flush=True)
    print("  mass: PRE-4a (clique retired, OFF).  baseline + charge variants from ONE alignment each")
    print("  free memory: %d MB" % _free_mb(), flush=True)

    #: harness guards, once, before any number
    _qpaths = [LB.image_path(CORPUS, r["query"], view=r["query_view"]) for r in plan]
    _cpaths = [LB.image_path(CORPUS, c, view=r["stored_label"])
               for r in plan for c in LB.shortlist(r["query"], 8)]
    import m61_harness_guard as G
    G.check_run(query_view=LB.QUERY_VIEW, query_paths=_qpaths, candidate_paths=_cpaths,
                stored_views=("000-000", "045-000", "066-117", "066-243"))
    print("  harness guards: OK", flush=True)

    out = ROOT / "Topology" / ("m61_step6_stagea_%s.json" % a.tag)
    rows, t0 = [], time.time()
    for rn, r in enumerate(plan, 1):
        q = r["query"]
        qp = LB.image_path(CORPUS, q, view=r["query_view"])
        slab = r["stored_label"]
        qobj = LB.object_of(q)
        truth_present = False
        for c in LB.shortlist(q, 8):
            cp = LB.image_path(CORPUS, c, view=slab)
            is_truth = LB.object_of(c) == qobj
            if is_truth:
                truth_present = True
            rec = {"query": q, "cand": c, "bin": r["bin"], "is_truth": is_truth,
                   "query_view": r["query_view"], "stored_label": slab, "gap": r["gap"]}
            if os.path.realpath(qp) == os.path.realpath(cp):
                rec["rejected"] = "identical_image"
                rows.append(rec)
                print("    REFUSED identical: %s x %s" % (q, c), flush=True)
                continue
            saved = (P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE,
                     P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT)
            P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE = True, "exclude"
            P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT = True, 0.0
            try:
                FE.apply_recipe(); FE.clear_cells()
                qimg, qg, _ = FE.cell(qp, "m22pair")
                cimg, cg, _ = FE.cell(cp, "m22pair")
                ga, gb = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
                res = J.joint_mcs(ga, gb, qg.sigs, cg.sigs, placement_images=(qimg, cimg))
                cr = getattr(res, "charge_record", None) or {}
                var = cr.get("variants") or {}
                tr = (getattr(res, "scorer_record", None) or {}).get("terms") or {}
                rec.update({
                    "score_off": var.get("off"), "score_delete": var.get("delete"),
                    "score_keep_zero": var.get("keep_zero"), "score_exclude": var.get("exclude"),
                    "n_mapped": len(res.mapping),
                    "node_query": tr.get("node_query"), "node_stored": tr.get("node_stored"),
                    "edge": tr.get("edge"), "place": tr.get("place"),
                    "abstained": cr.get("abstained"),
                })
            except Exception as e:  # a failed pair must not kill the chunk
                rec["error"] = "%s: %s" % (type(e).__name__, e)
            finally:
                (P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE,
                 P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT) = saved
                try:
                    FE.clear_cells()
                except Exception:
                    pass
            rows.append(rec)
        #: query-level rejection flags
        qrec = rows[-8:] if len(rows) >= 8 else rows[-len(rows):]
        if not truth_present:
            for x in qrec:
                x.setdefault("rejection", "absent_truth")
        out.write_text(json.dumps({"tag": a.tag, "rows": rows,
                                   "sec": round(time.time() - t0, 1)}, indent=1))
        print("  [%d/%d] %-9s bin %s gap %5.1f  %.0f s"
              % (rn, len(plan), q, r["bin"], r["gap"], time.time() - t0), flush=True)
    print("wrote %s (%.0f s, %d pairs)" % (out, time.time() - t0, len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
