"""M63-B / STAGE D -- DEV READ (384 pairs) through the FIXED harness, paired with old M4 rows.

Re-runs the 384 DEV pairs (16 objects x 3 bins x 8 candidates, OLD 066-063 single-view plan)
through the current (fixed) M62Harness with TWO arms per pair:
  1. BASELINE  -- MATERIAL_CLIQUE_KNN_K = 0 (shipped graph), charge="off".
  2. CLIQUE K6 -- MATERIAL_CLIQUE_KNN_K = 6, distance-ranked prune.

Each new row is PAIRED with the old M4 row (same query/cand/bin) from
Topology/m62_m4_dev.json, which is loaded and stored as old_baseline / old_clique_k6.

Writes Topology/m63_staged_dev.json ATOMICALLY (temp + rename) every PAIR_WRITE pairs so a
kill or a mid-run commit never catches a half-written file. Resumable: skips pairs whose
(query, cand, bin) key is already present with both arms and no error.

Chunked: run with --start / --end to bound the pair index range (one chunk per launch).
Prints projected hours and free memory at start.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import m58_labels as LB  # noqa: E402
from m62_harness import M62Harness, config_block  # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"
OLD_M4 = ROOT / "Topology" / "m62_m4_dev.json"
OUT = ROOT / "Topology" / "m63_staged_dev.json"
PAIR_WRITE = 32  # atomic write cadence

DEV_SUBSET = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
              "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
BINS = [("N", "090-045"), ("M", "090-090"), ("F", "045-000")]
QUERY_VIEW = "066-063"
N_CAND = 8


def _free_mem_mb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _atomic_write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=384)
    args = ap.parse_args()

    #: build all 384 pairs (fixed order)
    pairs = []
    for q in DEV_SUBSET:
        for name, label in BINS:
            cands = LB.shortlist(q, N_CAND)
            for c in cands:
                pairs.append({"query": q, "cand": c, "bin": name,
                              "query_view": QUERY_VIEW, "stored_label": label,
                              "is_truth": LB.object_of(q) == LB.object_of(c)})
    lo, hi = args.start, args.end
    chunk = pairs[lo:hi]
    print("M63-B Stage D DEV read: chunk [%d:%d] = %d pairs (2 arms each)" % (lo, hi, len(chunk)), flush=True)
    print("  free memory before: %.0f MB" % _free_mem_mb(), flush=True)
    print("  ~%.1f h projected for this chunk (%.0f s/pair x 2 arms)"
          % (len(chunk) * 2 * 66.3 / 3600.0, 66.3), flush=True)

    #: load old M4 rows for pairing
    old_rows = {}
    if OLD_M4.exists():
        try:
            for r in json.load(open(OLD_M4)).get("rows", []):
                old_rows[(r["query"], r["cand"], r["bin"])] = r
        except Exception as e:
            print("  (could not load old M4 rows: %s)" % e, flush=True)

    #: resumable: skip already-done pairs
    rows = []
    done_keys = set()
    if OUT.exists():
        try:
            prev = json.load(open(OUT))
            for r in prev.get("rows", []):
                b = r.get("baseline") or {}
                c = r.get("clique_k6") or {}
                if "error" not in b and "error" not in c and b.get("score") is not None:
                    done_keys.add((r["query"], r["cand"], r["bin"]))
                    rows.append(r)
            if done_keys:
                print("  RESUME: %d pairs already done in %s, skipping" % (len(done_keys), OUT.name), flush=True)
        except Exception as e:
            print("  (could not read previous output: %s; starting fresh)" % e, flush=True)

    t0 = time.time()
    h_base = M62Harness(matcher="on", charge="off", clique_k=0)
    h_clq = M62Harness(matcher="on", charge="off", clique_k=6)
    n_done_chunk = 0
    for i, p in enumerate(chunk, 1):
        key = (p["query"], p["cand"], p["bin"])
        if key in done_keys:
            continue
        qp = LB.image_path(CORPUS, p["query"], view=p["query_view"])
        cp = LB.image_path(CORPUS, p["cand"], view=p["stored_label"])
        row = {k: p[k] for k in ("query", "cand", "bin", "query_view", "stored_label", "is_truth")}
        tb = time.time()
        rec_b = h_base.score_pair(qp, cp)
        row["baseline"] = rec_b
        row["t_baseline_s"] = round(time.time() - tb, 1)
        tb = time.time()
        rec_c = h_clq.score_pair(qp, cp)
        row["clique_k6"] = rec_c
        row["t_clique_s"] = round(time.time() - tb, 1)
        #: pair with old M4 row
        orow = old_rows.get(key)
        if orow:
            row["old_baseline"] = orow.get("baseline")
            row["old_clique_k6"] = orow.get("clique_k6")
            row["old_t_baseline_s"] = orow.get("t_baseline_s")
            row["old_t_clique_s"] = orow.get("t_clique_s")
        rows.append(row)
        n_done_chunk += 1
        if n_done_chunk % PAIR_WRITE == 0 or n_done_chunk == len(chunk):
            print("  [chunk %d/%d] %-9s %-3s  %.0f s  b=%.0fs c=%.0fs"
                  % (n_done_chunk, len(chunk), p["query"], p["bin"], time.time() - t0,
                     row["t_baseline_s"], row["t_clique_s"]), flush=True)
            _atomic_write(OUT, {"rows": rows, "sec": round(time.time() - t0, 1),
                               "config": config_block("on", "off", True, {})})

    elapsed = time.time() - t0
    _atomic_write(OUT, {"rows": rows, "sec": round(time.time() - t0, 1),
                       "config": config_block("on", "off", True, {})})
    print("  chunk complete: %d pairs in %.0f s (%.1f s/pair)" % (n_done_chunk, elapsed, elapsed / max(n_done_chunk, 1)), flush=True)
    print("  free memory after: %.0f MB" % _free_mem_mb(), flush=True)
    print("  total rows in %s: %d" % (OUT.name, len(rows)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
