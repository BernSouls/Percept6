"""M62 / M4 -- RE-MEASURE ON A DEV SUBSET, paired with the existing Stage A rows.

16 DEV objects (2 per class) x 3 bins (N/M/F) x 8 candidates = 384 pairs, on the OLD 066-063
single-view plan (query at 066-063, the bin's stored label) so the pairs are IDENTICAL to the
existing Stage A rows and the comparison is paired (same views, same candidates).

TWO arms per pair, each a full alignment through the shared M62Harness (place wired):
  1. BASELINE  -- MATERIAL_CLIQUE_KNN_K = 0 (shipped graph). Also records the charge variants
                  (delete / keep_zero / exclude) from the SAME alignment (no extra cost).
  2. CLIQUE K6 -- MATERIAL_CLIQUE_KNN_K = 6 with the M2a DISTANCE-RANKED prune.

The ship rule (pre-registered): clique K=6 SHIPS iff its AUC delta's object-clustered CI lower
bound > -0.03 AND its runtime is >= 1.3x faster than baseline. A tie (CI straddles or not faster
enough) is a RETIREMENT. The runtime is recorded per pair per arm.

Output: Topology/m62_m4_dev.json (one file, written incrementally per chunk so a kill loses only
the in-flight chunk). Each row carries the full config stamp from the harness.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"

#: 2 instances per class x 8 classes = 16 DEV objects (a stratified half of the 32 DEV)
DEV_SUBSET = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
              "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
BINS = [("N", "090-045"), ("M", "090-090"), ("F", "045-000")]  # OLD 066-063 plan stored labels
QUERY_VIEW = "066-063"
N_CAND = 8


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    guard.activate()
    #: guard.activate() rebuilds sys.path, wiping earlier inserts -- add work/tools AFTER it
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import m58_labels as LB
    from m62_harness import M62Harness, config_block

    #: the OLD plan: query at 066-063, candidates at the bin's stored label, same 8 as Stage A
    pairs = []
    for q in DEV_SUBSET:
        for name, label in BINS:
            cands = LB.shortlist(q, N_CAND)
            for c in cands:
                pairs.append({"query": q, "cand": c, "bin": name,
                              "query_view": QUERY_VIEW, "stored_label": label,
                              "is_truth": LB.object_of(q) == LB.object_of(c)})
    print("M4 DEV re-measure: %d pairs (16 objects x 3 bins x 8)" % len(pairs), flush=True)
    print("  arms: baseline (clique K=0) + clique K=6, place wired, ~70 s/alignment", flush=True)
    print("  projected ~15 h for the pairs + ~2 h for 5d = ~17 h total", flush=True)

    #: [RESUMABLE] if a previous run was killed (sandbox reset), resume from the last written
    #: chunk: skip pairs already completed. Keyed by (query, cand, bin).
    out_path = ROOT / "Topology" / "m62_m4_dev.json"
    done_keys = set()
    prev_rows = []
    if out_path.exists():
        try:
            prev = json.load(open(out_path))
            for r in prev.get("rows", []):
                if "baseline" in r and "clique_k6" in r and "error" not in (r.get("baseline") or {}):
                    done_keys.add((r["query"], r["cand"], r["bin"]))
                    prev_rows.append(r)
            if done_keys:
                print("  RESUME: %d pairs already done, skipping them" % len(done_keys), flush=True)
        except Exception as e:
            print("  (could not read previous output: %s; starting fresh)" % e, flush=True)

    t0 = time.time()
    #: [D5] MERGE the prior valid rows so a resumed run does not wipe finished pairs.
    rows = list(prev_rows)
    for i, p in enumerate(pairs, 1):
        key = (p["query"], p["cand"], p["bin"])
        if key in done_keys:
            continue
        qp = LB.image_path(CORPUS, p["query"], view=p["query_view"])
        cp = LB.image_path(CORPUS, p["cand"], view=p["stored_label"])
        row = {k: p[k] for k in ("query", "cand", "bin", "query_view", "stored_label", "is_truth")}
        # arm 1: baseline (clique OFF). charge="exclude" TRIGGERS the variants computation
        # (joint_mcs computes all four charge variants from the ONE alignment when a charge is
        # selected and there are abstentions); score_shipped (the "score" field) is still the
        # uncharged off score. This is how the Stage A rows carried the four variants for free.
        tb = time.time()
        # [D3] charge="off": the primary `score` is the UNCHARGED baseline; the objective still
        # records all four variants (score_off/delete/keep_zero/exclude) whenever abstentions exist.
        h_base = M62Harness(matcher="on", charge="off", clique_k=0)
        rec_b = h_base.score_pair(qp, cp)
        t_base = time.time() - tb
        row["baseline"] = rec_b
        row["t_baseline_s"] = round(t_base, 1)
        # arm 2: clique K=6 (place wired, distance-ranked prune). charge="exclude" so the arm
        # also carries score_off (the uncharged baseline) for a commensurable comparison.
        tb = time.time()
        # [D5] clique K=6 is a harness-owned flag (snapshotted + restored), not a bare P mutation.
        h_clq = M62Harness(matcher="on", charge="off", clique_k=6)
        rec_c = h_clq.score_pair(qp, cp)
        t_clq = time.time() - tb
        row["clique_k6"] = rec_c
        row["t_clique_s"] = round(t_clq, 1)
        rows.append(row)
        if i % 20 == 0 or i == len(pairs):
            print("  [%d/%d] %-9s %-3s %5.0f s  base=%.1fs clq=%.1fs"
                  % (i, len(pairs), p["query"], p["bin"], time.time() - t0,
                     t_base, t_clq), flush=True)
            #: incremental write so a kill loses only the in-flight chunk
            json.dump({"rows": rows, "sec": round(time.time() - t0, 1),
                       "config": config_block("on", "off", True, {})},
                      open(str(ROOT / "Topology" / "m62_m4_dev.json"), "w"), indent=1)

    json.dump({"rows": rows, "sec": round(time.time() - t0, 1),
               "config": config_block("on", "off", True, {}),
               "note": "M4 DEV re-measure: 384 pairs, baseline + clique K=6, place wired, OLD 066-063 plan"},
              open(str(ROOT / "Topology" / "m62_m4_dev.json"), "w"), indent=1)
    print("\nwrote Topology/m62_m4_dev.json (%.0f s)" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
