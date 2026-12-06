"""M61 / STEP 5b -- the registered DEV read: the three charges, and the score/count correlation.

ONE alignment per (query, candidate).  All four charges are computed from that alignment inside
`joint_mcs` (rule 4 of Topology/M61_STEP5B_RULE.md), so no arm re-aligns and no difference
between arms can be an alignment difference wearing a charge's name.

R4: prints the projection and free memory before it starts, and runs alone.

Usage:  m61_step5b_dev.py [--queries N] [--candidates N] [--charges off,exclude,...]
"""
from __future__ import annotations

import argparse, json, sys, time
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

    import m58_labels as LB
    import m58_scorer as SC
    import parameters as P

    qs = LB.split_queries("dev")[:a.queries]
    per_pair = a.sec_per_pair
    npairs = len(qs) * a.candidates
    print("DEV read: %d queries x %d candidates = %d pairs, ONE alignment each"
          % (len(qs), a.candidates, npairs))
    print("  projected %.2f h at %.1f s/pair (%.1f min)" % (npairs * per_pair / 3600.0,
                                                            per_pair, npairs * per_pair / 60.0))
    print("  free memory: %d MB" % _free_mb(), flush=True)

    rows, t0 = [], time.time()
    for qi, q in enumerate(qs, 1):
        truth = LB.object_of(q)
        for c in LB.shortlist(q, a.candidates):
            qp, cp = LB.query_path(CORPUS, q), LB.image_path(CORPUS, c, view="000-000")
            saved = (P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE)
            P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE = True, "exclude"
            try:
                r = SC.score_pair(qp, cp, objective="pooled_dice", dense=False, evidence=True)
            finally:
                P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE = saved
            line = r.get("charge_record") or {}
            rows.append({"query": q, "cand": c, "truth": truth,
                         "is_truth": c == truth,
                         "score_off": float(r["score"]),
                         "charge": line})
            print("    %-9s %-9s off %.6f  excl %s  abst %s/%s"
                  % (q, c, float(r["score"]),
                     ("%.6f" % line["variants"]["exclude"]) if line else "-",
                     line.get("abstained", "-"), line.get("mapped", "-")), flush=True)
        print("  [%d/%d] %.0f s" % (qi, len(qs), time.time() - t0), flush=True)

    out = {"queries": len(qs), "candidates_per_query": a.candidates, "pairs": npairs,
           "rows": rows, "sec": round(time.time() - t0, 1)}
    (ROOT / a.out).write_text(json.dumps(out, indent=1))
    print("wrote %s in %.0f s" % (a.out, time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
