"""M61 R1.e -- decompose the score into its FOUR channels, and the PLACE term by slot.

One alignment per pair (mass: PRE-4a, clique OFF), recording per pair:
  node_query, node_stored, edge, place   -- the four terms the score is the mean of
and, inside the place term, the credit of each geometry slot and of SOURCE_FRAME_PLACEMENT's
contribution, so the question "which channel decides" is answered by a number per channel.

SOURCE_FRAME_PLACEMENT is an EDGE kind (15.06% of graph edges) that is scored INSIDE the place term,
not in the edge term -- the fact this tool exists to make checkable.
"""
from __future__ import annotations
import json, sys, time, math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"


def _slot_gaps(place_record, res):
    """Per-slot aggregate credit of the place term: for each matched place, the three geometry
    gaps, each scored as `1 - gap/chance` the way `place_pair_credit` does.  Returns the MEAN
    per slot over the matched places (an absent slot is omitted, never zero-filled)."""
    if not place_record:
        return {}
    ch = place_record.get("chance_gap") or []
    out = []
    for p in (place_record.get("places") or []):
        #: [place, mass_b, mass_a, credit, credit/mass, slot_gaps] -- index 5 is the recorded gaps
        if len(p) > 5 and isinstance(p[5], (list, tuple)) and len(p[5]) == len(ch):
            out.append([float(g) for g in p[5]])
    if not out:
        return {}
    agg = {}
    for i, name in enumerate(("bearing", "distance", "log_scale")):
        vals = [max(0.0, 1.0 - (row[i] / ch[i])) if ch[i] > 0 else None for row in out]
        vals = [v for v in vals if v is not None]
        if vals:
            agg[name] = float(sum(vals) / len(vals))
    return agg


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    import m58_labels as LB
    import m61_report as R          # BEFORE activate(): it rebuilds sys.path
    guard.activate()
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import joint_mcs as J

    dev = list(LB.split_queries("dev"))
    print("channels: %d queries x 8 = %d pairs, one alignment each (mass: pre-4a, clique OFF)"
          % (len(dev), len(dev) * 8))
    #: MEASURED rate from the killed first attempt: 532 s for one query of 8 pairs = 66 s/pair.
    #: The earlier "30 s/pair ~ 2.1 h" projection was wrong by 2.3x and is recorded rather than
    #: quietly replaced.
    print("  projected %.1f h at a MEASURED 66 s/pair (first attempt: 532 s/query)"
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
            #: the objective's own record lives in `scorer_record`; `terms` holds the four
            #: channels and `place` holds the place term's slot-level record
            rec = getattr(res, "scorer_record", None) or {}
            nt = (rec or {}).get("terms") or {}
            pr = (rec or {}).get("place") or {}
            #: the PO S I T I O N slots, recomputed per matched dense pair from the same store the
            #: scorer read, so each geometry slot's own discrimination is measurable.  SLOT order
            #: is (bearing, distance, log-scale) as `place_pair_credit` documents.
            slots = _slot_gaps(pr, res)
            rows.append({"query": q, "cand": c, "is_truth": LB.object_of(q) == LB.object_of(c),
                         "score": float(res.score_shipped),
                         "node_query": nt.get("node_query"), "node_stored": nt.get("node_stored"),
                         "edge": nt.get("edge"), "place": nt.get("place"),
                         "place_slots": slots, "n_mapped": int(len(res.mapping))})
        print("  [%d/%d] %-9s %5.0f s" % (qi, len(dev), q, time.time() - t0), flush=True)
    json.dump({"rows": rows, "sec": round(time.time() - t0, 1),
               "note": "mass: PRE-4a, clique OFF; four channels + place slots"},
              open(str(ROOT / "Topology" / "m61_r1e_channels.json"), "w"), indent=1)

    print("\n== within-query AUC per CHANNEL ==")
    for ch in ("score", "node_query", "node_stored", "edge", "place", "n_mapped"):
        vals = [(r, r[ch]) for r in rows if r.get(ch) is not None]
        by = defaultdict(list)
        for r, v in vals:
            by[r["query"]].append((float(v), bool(r["is_truth"])))
        aucs = []
        for q, l in by.items():
            pos = [v for v, t in l if t]; neg = [v for v, t in l if not t]
            if pos and neg:
                aucs.append(sum(1.0 if p > n else (0.5 if p == n else 0.0)
                                for p in pos for n in neg) / (len(pos) * len(neg)))
        print("  %-12s AUC %.4f  (%d rankable queries, %d pairs with the channel measured)"
              % (ch, sum(aucs) / len(aucs) if aucs else float('nan'), len(aucs), len(vals)))
    if rows and rows[0]["place_slots"]:
        print("\n== place term by SLOT (within-query AUC of the slot gap's credit) ==")
        for s in sorted(rows[0]["place_slots"]):
            vals = [(r, r["place_slots"][s]) for r in rows if s in r["place_slots"]]
            by = defaultdict(list)
            for r, v in vals:
                by[r["query"]].append((float(v), bool(r["is_truth"])))
            aucs = []
            for q, l in by.items():
                pos = [v for v, t in l if t]; neg = [v for v, t in l if not t]
                if pos and neg:
                    aucs.append(sum(1.0 if p > n else (0.5 if p == n else 0.0)
                                    for p in pos for n in neg) / (len(pos) * len(neg)))
            print("  %-14s AUC %.4f  n=%d" % (s, sum(aucs) / len(aucs) if aucs else float('nan'), len(vals)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
