"""M57 / B3.5 -- THE PLACE TERM, MEASURED ON THE TASK IT HAS TO DO.

The mission's B3.5 target is stated as "place-term AUC > 0.55 on 32 queries" (currently 0.49).
That is a statement about ONE thing: on a query's shortlist, does the TRUE object's place term
come out above the impostors'?  So that is what is measured here, and nothing else.

THE TERM.  `matching.placement_join.place_frame_scores(mapping, joined_q, joined_r)` -- the
per-place dense content term of the rebuilt objective (M56): each matched place pair is scored in
the place's own frame on its own dense nodes, chance-corrected, and combined by the places' own
masses.  It needs the JOINED graphs, so this runner turns the dense layer on for the TERM ONLY
(the mapping it scores is the shipped matcher's own alignment, so the term is evaluated on the
correspondence the matcher actually produced).

THE STATISTIC.  For each query, every impostor in the S=8 shortlist is compared against the truth:
AUC = P(place_term(truth) > place_term(impostor)), with ties counting 1/2.  Reported per query and
pooled, with a query-clustered bootstrap CI, for each sigma rule under test.

Run:  .venv/bin/python work/topology/m57_place_auc.py --rules largest,matched --limit 32
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

import numpy as np

import m57_bench as B

OUT = ROOT / "Topology" / "m57_place_auc.jsonl"


def _joined_cell(arm: str, path: str):
    """(image, joined graph, places-only view) with the dense layer ON for this term."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    prev = B._cook(arm)
    old = {k: getattr(P, k, None) for k in
           ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")}
    try:
        P.PLACEMENT_DENSE_FIELD = True
        P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        FE._CELLS.clear()
        img, g, side = FE.cell(path, "corepair")
        places = PJ.places_only(g.subgraph)
        joined = getattr(places, "pre_join", None) or g.subgraph
        return img, g, places, joined
    finally:
        for k, v in old.items():
            if v is not None:
                setattr(P, k, v)
        B.restore(prev)


def _mapping_and_place(arm: str, qpath: str, cpath: str):
    """(matcher score, mapping length, place term) for one pair."""
    import parameters as P
    from matching import placement_matcher as PM
    from matching.joint_mcs import joint_mcs
    from matching import placement_join as PJ
    q_img, q, qplaces, q_joined = _joined_cell(arm, qpath)
    r_img, r, rplaces, r_joined = _joined_cell(arm, cpath)
    prev = B._cook(arm)
    try:
        PM._SIDE_CACHE.clear()
        c = joint_mcs(qplaces, rplaces, q.sigs, r.sigs,
                      placement_images=(q_img, r_img), dense_wiring=None)
        term, rec = PJ.place_frame_scores(dict(c.mapping), q_joined, r_joined)
        return {"score": float(c.score_shipped), "n_mapped": len(c.mapping),
                "place_term": (None if term is None else float(term)),
                "place_mass": int(rec.get("mass", 0)),
                "n_places_with_content": int(rec.get("n_places_with_content", 0)),
                "n_dense_pairs": int(rec.get("n_dense_pairs", 0))}
    finally:
        B.restore(prev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default="largest,matched")
    ap.add_argument("--limit", type=int, default=32)
    ap.add_argument("--queries", default="")
    a = ap.parse_args()
    short = B.shortlists()
    qs = [q for q in a.queries.split(",") if q] or list(B.AUTOPSY_QUERIES)
    if not a.queries:
        # the six failures first, then the rest of the door's own order, to `--limit`
        qs = list(B.AUTOPSY_QUERIES) + [q for q in sorted(short) if q not in B.AUTOPSY_QUERIES]
        qs = qs[:a.limit]
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["rule"], r["query"], r["candidate"]))
    for rule in [r for r in a.rules.split(",") if r]:
        arm = "m57_historical" if rule == "largest" else "fix_sigma_matched"
        if rule == "smallest":
            arm = "fix_sigma_finest"
        for q in qs:
            rec = short[q]
            cands = [c for c in rec["shortlist"] if c != q]
            if q in rec["shortlist"]:
                cands = cands + [q]        # the truth is scored too, wherever it sits
            t0 = time.time()
            for c in cands:
                if (rule, q, c) in done:
                    continue
                got = _mapping_and_place(arm, B.query_path(q), B.stored_view_path(c))
                got.update({"rule": rule, "arm": arm, "query": q, "candidate": c,
                            "is_truth": c == q, "elapsed_s": round(time.time() - t0, 1)})
                with OUT.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(got) + "\n")
                print(f"  {rule:9s} {q:9s} x {c:9s} place="
                      f"{'None' if got['place_term'] is None else format(got['place_term'], '.4f')} "
                      f"mass={got['place_mass']} ({got['elapsed_s']}s)", flush=True)
    _summarise()


def _summarise() -> None:
    if not OUT.exists():
        return
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_rule = {}
    for r in rows:
        by_rule.setdefault(r["rule"], {}).setdefault(r["query"], {})[r["candidate"]] = r
    print("\n== place-term AUC (P(term_truth > term_impostor), ties count 1/2)")
    summary = {}
    for rule, per_q in sorted(by_rule.items()):
        aucs, detail = [], []
        for q, cands in sorted(per_q.items()):
            tr = cands.get(q)
            if tr is None or tr["place_term"] is None:
                continue
            wins, n = 0.0, 0
            for c, row in cands.items():
                if c == q or row["place_term"] is None:
                    continue
                n += 1
                d = tr["place_term"] - row["place_term"]
                wins += 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
            if n:
                aucs.append(wins / n)
                detail.append({"query": q, "auc": wins / n, "n_impostors": n,
                               "truth_place": tr["place_term"]})
        if not aucs:
            continue
        rng = np.random.default_rng(42)
        arr = np.asarray(aucs)
        bs = arr[rng.integers(0, len(arr), size=(2000, len(arr)))].mean(axis=1)
        summary[rule] = {"n_queries": len(aucs), "auc": float(arr.mean()),
                         "ci95": [float(np.percentile(bs, 2.5)),
                                  float(np.percentile(bs, 97.5))],
                         "per_query": detail}
        print(f"  {rule:9s} n={len(aucs):2d} AUC={arr.mean():.4f} "
              f"CI95 [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]")
    p = ROOT / "Topology" / "m57_place_auc_summary.json"
    p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
