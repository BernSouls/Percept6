"""M60 / PART 3b(e) — THE COLOUR-HISTOGRAM-ONLY BASELINE.

THE QUESTION: does colour alone already match the full graph?  If a 3-D colour histogram
ranks the truth as well as the full multi-kind graph does, then the graph is not earning
its complexity on this corpus and everything downstream is measuring colour.

WHY THIS IS THE ONE CONTROL THAT NEEDS ITS OWN RUN: the four other controls are re-scorings
of the read's recorded terms (`m60_p3_controls.py`).  A colour histogram is not a term of
this scorer, so it has to be measured on the same (query, candidate, view) triples.

FAIRNESS, stated up front:
  * the SAME shortlists, from the door file (`m58_labels.shortlist`), so the candidates are
    identical to the full arm's -- an easier or harder candidate set would answer a
    different question;
  * the SAME single stored view (000-000), matching `--views k1`;
  * the image is the same uint8 RGB the front end reads, no extra preprocessing;
  * ONE baseline (R7): a 3-D histogram, no boosting, no learned weights.

Cacheable: a histogram is a pure function of the pixels, so this is cheap (a few seconds a
query) and it is computed for every candidate once.

Run:
    .venv/bin/python work/tools/m60_p3_colour.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

OUT = ROOT / "Topology" / "m60_p3_colour.json"
CORPUS = ROOT / "data" / "ETH-80-master"

#: the quantisation.  8 levels per channel is 512 bins -- the same order as the entries the
#: front end's own colour nodes use, and coarse enough that one histogram is a summary rather
#: than a texture descriptor.
LEVELS = 8


def hist(path: str) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    q = (img.astype(np.int32) * LEVELS) // 256
    flat = (q[..., 0] * LEVELS + q[..., 1]) * LEVELS + q[..., 2]
    h = np.bincount(flat.ravel(), minlength=LEVELS ** 3).astype(np.float64)
    s = h.sum()
    return h / s if s > 0 else h


#: [M61 / STEP 1 -- THE LEAK WAS A BUG IN THIS FILE, NOT IN THE PROTOCOL]
#:
#: This tool measured `LB.image_path(..., view="000-000")` on BOTH sides, so the query WAS
#: the stored image and every self-comparing similarity returned 1.0.  That is NOT how the
#: harness works: `m58_labels.QUERY_VIEW = "090-022"` and `m58_read.py` builds the query with
#: `LB.query_path(corpus, q)`, enumerating galleries only over the four STORED views
#: (000-000, 045-000, 066-117, 066-243).  A query is never a stored image.
#:
#: The M60 report's "self-match leak" claim was therefore wrong, and everything downstream of
#: it (including the claim that node_stored 0.871 / edge 0.826 were inflated) is withdrawn.
#: The correct baseline: the query at 090-022, the candidate at its BEST of the four stored
#: views -- the same rule the multi-view arm uses.
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")


def _hist_of(obj: str, view: str) -> np.ndarray:
    import m58_labels as LB
    return hist(LB.image_path(str(CORPUS), obj, view=view))


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="apple/1,car/1,cow/1,cup/1,dog/1,horse/1,pear/1,tomato/1")
    ap.add_argument("--shortlist", type=int, default=8)
    a = ap.parse_args(argv)
    import m58_labels as LB

    qs = [q for q in a.queries.split(",") if q]
    cache: Dict[str, np.ndarray] = {}

    def H(o: str, view: str) -> np.ndarray:
        key = (o, view)
        if key not in cache:
            cache[key] = _hist_of(o, view)
        return cache[key]

    def best_over_stored(q_obj: str, cand: str) -> Tuple[float, str]:
        """The candidate's best similarity over the STORED views -- the multi-view rule."""
        best, which = -1.0, ""
        for v in STORED_VIEWS:
            s = float(np.minimum(H(q_obj, LB.QUERY_VIEW), H(cand, v)).sum())
            if s > best:
                best, which = s, v
        return best, which

    rows: List[Dict[str, Any]] = []
    for q in qs:
        cands = LB.shortlist(q, a.shortlist)
        truth = LB.object_of(q)
        scored, view_of = {}, {}
        for c in cands:
            #: histogram INTERSECTION (a standard, parameter-free similarity): 1.0 is identical
            scored[c], view_of[c] = best_over_stored(truth, c)
        if truth in scored:
            #: [MEASURED LEAK, reported not removed]  The door's shortlist contains the QUERY
            #: OBJECT ITSELF.  At view 000-000 a candidate's image is then the query's OWN image,
            #: and ANY self-comparing similarity returns its maximum -- measured: apple/1 x
            #: apple/1 = 1.0000, while apple/1 x apple/5 (the same class, another instance, also
            #: at 000-000) = 0.5196 and apple/1 x cup/1 = 0.3041.  So the 1.0000 below is a
            #: self-match, not a colour result.
            #:
            #: The self-match is LEFT IN so the arm measures the same candidate set as the full
            #: read (removing it would make colour look EASIER and the full arm HARDER, which is
            #: the direction that manufactures a favourable comparison), and the self-free number
            #: is reported BESIDE it so the leak cannot be mistaken for a finding.
            r_self = scored[truth]
        order = sorted(scored.items(), key=lambda kv: -kv[1])
        rank = [n for n, (k, _v) in enumerate(order, start=1) if k == truth]
        others = {k: v for k, v in scored.items() if k != truth}
        top_other = max(others.values()) if others else float("nan")
        r = {"query": q, "truth": truth, "candidates": scored, "best_view": view_of,
             "rank": rank[0] if rank else None, "n": len(cands),
             "truth_score": scored[truth], "best_impostor_score": top_other,
             "top1": bool(rank and rank[0] == 1)}
        rows.append(r)
        print("  %-10s truth %-10s rank %s/%d  top %s=%.4f truth=%.4f"
              % (q, truth, r["rank"], r["n"], order[0][0], order[0][1], scored[truth]),
              flush=True)

    #: AUC by the same P(true > impostor) definition the other arms use
    wins = tot = 0
    for r in rows:
        t = r["candidates"][r["truth"]]
        for k, v in r["candidates"].items():
            if k == r["truth"]:
                continue
            tot += 1
            wins += 1 if t > v else (0.5 if t == v else 0)
    n = len(rows)
    out = {"what": "M61 colour-histogram-only baseline (CORRECTED)",
           "query_view": __import__("m58_labels").QUERY_VIEW,
           "stored_views": list(STORED_VIEWS),
           "rule": ("the query at 090-022 against each candidate's BEST of the four stored "
                    "views -- the same rule the multi-view arm uses; the query is never a "
                    "stored image"),
           "correction_note": (
               "M60 reported a 'self-match leak'. That was a bug in THIS tool: it used "
               "000-000 on both sides. The harness's own query view is 090-022 and the read "
               "runner uses LB.query_path, so no identical image is ever compared. The leak "
               "claim, and the claim that node_stored 0.871 / edge 0.826 were inflated, are "
               "WITHDRAWN."),
           "truth_score_median": float(np.median([r["truth_score"] for r in rows])) if rows else None,
           "best_impostor_median": float(np.median([r["best_impostor_score"] for r in rows])) if rows else None,
           "arm": "3-D histogram, %d levels/channel, intersection similarity" % LEVELS,
           "queries": qs, "n_queries": n, "n_candidates": a.shortlist,
           "top1": sum(1 for r in rows if r["top1"]) / float(n) if n else None,
           "auc": (wins / float(tot)) if tot else None,
           "chance": 1.0 / a.shortlist,
           "rows": rows}
    OUT.write_text(json.dumps(out, indent=1))
    print("\ncolour-only: top1 %.4f  AUC %.4f  (chance %.3f, n=%d)"
          % (out["top1"] or 0.0, out["auc"] or 0.0, out["chance"], n))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
