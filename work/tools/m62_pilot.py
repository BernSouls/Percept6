"""M62 / M1c -- THE PILOT: 3 queries x 8 candidates (24 pairs), matcher OFF vs ON.

The whole point: with the shared harness passing dense_wiring, the place channel must NO LONGER be
None. This fails loudly if place is still None on <90% of pairs, and prints the place-term
distribution, per-pair time, and whether the matcher changed any mapping.

Usage: m62_pilot.py
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import m58_labels as LB
    import guard
    guard.activate()
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    from m62_harness import M62Harness

    plan = json.load(open(ROOT / "Topology" / "m61_r2_views.json"))["rows"]
    #: 3 distinct objects, bin N
    chosen = {}
    for r in plan:
        if r["bin"] == "N" and r["query"].split("/")[0] not in chosen:
            chosen[r["query"].split("/")[0]] = r
    queries = [chosen[c] for c in ("apple", "car", "cow")]
    print("PILOT: %d queries x 8 candidates = 24 pairs, matcher OFF vs ON" % len(queries))

    out = {}
    for arm in ("off", "on"):
        h = M62Harness(matcher=arm, charge="off")
        rows, t0 = [], time.time()
        for r in queries:
            q = r["query"]
            qp = LB.image_path(CORPUS, q, view=r["query_view"])
            for c in LB.shortlist(q, 8):
                cp = LB.image_path(CORPUS, c, view=r["stored_label"])
                rec = h.score_pair(qp, cp)
                rec.update({"query": q, "cand": c, "bin": r["bin"],
                            "is_truth": LB.object_of(c) == LB.object_of(q)})
                rows.append(rec)
        dt = time.time() - t0
        places = [x["place"] for x in rows if "place" in x and x.get("place") is not None]
        n_place = len(places)
        place_rate = n_place / len(rows) if rows else 0.0
        changed = sum(1 for x in rows if x.get("matcher_changed_mapping"))
        out[arm] = {"rows": rows, "sec": round(dt, 1), "n_pairs": len(rows),
                    "n_place_not_none": n_place, "place_rate": place_rate,
                    "matcher_changed_mapping": changed}
        print("\n=== matcher %s ===" % arm)
        print("  pairs %d, %.1f s (%.1f s/pair)" % (len(rows), dt, dt / max(1, len(rows))))
        print("  place not None: %d/%d = %.3f" % (n_place, len(rows), place_rate))
        if places:
            import statistics as st
            print("  place term: min %.4f  median %.4f  max %.4f"
                  % (min(places), st.median(places), max(places)))
        print("  matcher changed mapping on %d pairs" % changed)
        if place_rate < 0.90:
            print("  *** FAIL: place is None on %.1f%% of pairs (need >=90%%) ***"
                  % ((1 - place_rate) * 100))

    json.dump(out, open(ROOT / "Topology" / "m62_pilot.json", "w"), indent=1)
    #: the loud fail
    bad = [arm for arm in ("off", "on") if out[arm]["place_rate"] < 0.90]
    if bad:
        print("\nPILOT FAILED: place still None on <90%% for arm(s) %s" % bad)
        return 1
    print("\nPILOT PASSED: place is not None on >=90%% of pairs for both arms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
