"""M61 / STEP 5b -- the registered DEV read: the three charges, and the score/count correlation.

ONE alignment per (query, candidate).  All four charges are computed from that alignment inside
`joint_mcs` (rule 4 of Topology/M61_STEP5B_RULE.md), so no arm re-aligns and no difference
between arms can be an alignment difference wearing a charge's name.

R4: prints the projection and free memory before it starts, and runs alone.

Usage:  m61_step5b_dev.py [--queries N] [--candidates N] [--charges off,exclude,...]
"""
from __future__ import annotations

import argparse, json, os, sys, time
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
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--sec-per-pair", type=float, default=35.0)
    ap.add_argument("--out", default="Topology/m61_step5b_dev.json")
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    #: `activate()` REBUILDS sys.path and drops work/tools, so the harness modules must be
    #: imported BEFORE it runs or they are unreachable (this failed once already).
    import m58_labels as LB
    guard.activate()
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs

    #: [M61 / STEP 5c] THE HARNESS GUARDS RUN BEFORE ANY NUMBER IS PRODUCED.  This tool is the
    #: one that reported a self-match as 0.875 top-1, so it is the one that must be checked.
    import m61_harness_guard as G
    qs = LB.split_queries("dev")[:a.queries]
    _qpaths = [LB.image_path(CORPUS, q, view=LB.QUERY_VIEW) for q in qs]
    _cpaths = [LB.image_path(CORPUS, c, view="000-000")
               for q in qs for c in LB.shortlist(q, a.candidates)]
    G.check_run(query_view=LB.QUERY_VIEW, query_paths=_qpaths, candidate_paths=_cpaths,
                stored_views=("000-000", "045-000", "066-117", "066-243"))
    print("  harness guards: OK (query view %r, %d queries, %d candidate paths)"
          % (LB.QUERY_VIEW, len(_qpaths), len(_cpaths)), flush=True)
    per_pair = a.sec_per_pair
    npairs = len(qs) * a.candidates
    print("DEV read: %d queries x %d candidates = %d pairs, ONE alignment each"
          % (len(qs), a.candidates, npairs))
    print("  projected %.2f h at %.1f s/pair (%.1f min)" % (npairs * per_pair / 3600.0,
                                                            per_pair, npairs * per_pair / 60.0))
    print("  free memory: %d MB" % _free_mb(), flush=True)

    rows, t0 = [], time.time()
    for qn, q in enumerate(qs, 1):
        truth = LB.object_of(q)
        for c in LB.shortlist(q, a.candidates):
            #: THE VIEW IS FORCED, and the identity is CHECKED.  `LB.query_path` honours a
            #: per-query recorded view, which for these DEV queries is `000-000` -- the same view
            #: as every candidate.  That made the first run of this tool compare an image with
            #: ITSELF for 7 of 8 queries (apple/1 .. car/4 are their own top candidate), i.e. it
            #: reproduced exactly the self-match trap this mission exists to remove.  The read was
            #: voided and the instrument fixed: the query is read at the door's own query view
            #: (090-022), the candidate at the stored view (000-000), and ANY pair whose two
            #: resolved paths are identical is refused rather than scored.
            qp = LB.image_path(CORPUS, q, view=LB.QUERY_VIEW)
            cp = LB.image_path(CORPUS, c, view="000-000")
            if os.path.realpath(qp) == os.path.realpath(cp):
                print("    REFUSED identical image pair: %s x %s" % (q, c), flush=True)
                continue
            #: THE SHIPPED PATH, exactly as `Topology.placement_m22_eth80.pair_score_job` runs it:
            #: the recipe, the default objective (chance_corrected), the evidence term on.
            saved = (P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE,
                     P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT)
            P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE = True, "exclude"
            P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT = True, 0.0
            try:
                FE.apply_recipe()
                FE.clear_cells()
                qimg, qg, _sq = FE.cell(qp, "m22pair")
                ri, rg, _sr = FE.cell(cp, "m22pair")
                res = joint_mcs(qg.subgraph, rg.subgraph, qg.sigs, rg.sigs,
                                placement_images=(qimg, ri))
                score = float(res.score_shipped)
            finally:
                (P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE,
                 P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT) = saved
                try:
                    FE.clear_cells()
                except Exception:
                    pass
            line = getattr(res, "charge_record", None) or {}
            rows.append({"query": q, "cand": c, "truth": truth,
                         "is_truth": c == truth,
                         "score_off": score,
                         "charge": line})
            print("    %-9s %-9s off %.6f  excl %s  abst %s mapped %s"
                  % (q, c, score,
                     ("%.6f" % line["variants"]["exclude"]) if line else "-",
                     line.get("abstained", line.get("abstained_nodes", "-")),
                     (line.get("n_mapped", "-"))), flush=True)
        print("  [%d/%d] %.0f s" % (qn, len(qs), time.time() - t0), flush=True)

    out = {"queries": len(qs), "candidates_per_query": a.candidates, "pairs": npairs,
           "rows": rows, "sec": round(time.time() - t0, 1)}
    (ROOT / a.out).write_text(json.dumps(out, indent=1))
    print("wrote %s in %.0f s" % (a.out, time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
