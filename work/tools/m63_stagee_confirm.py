"""M63-B / STAGE E -- CONFIRM re-measure (SECOND LOOK) on the FIXED kernel.

Re-runs the 768 CONFIRM pairs (32 objects x 3 bins x 8 candidates, stratified view plan)
through the current (fixed) M62Harness with the baseline arm (clique K=0, charge=off), and
pairs each new row with the old M5 confirm row (same query/cand/bin) from
Topology/m62_m5_confirm.json.

Writes Topology/m63_stagee_confirm.json ATOMICALLY (temp + rename) every PAIR_WRITE pairs.
Resumable. Chunked: --start / --end bound the pair index range (one chunk per launch).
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
OLD_CONFIRM = ROOT / "Topology" / "m62_m5_confirm.json"
OUT = ROOT / "Topology" / "m63_stagee_confirm.json"
PAIR_WRITE = 32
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
    ap.add_argument("--end", type=int, default=768)
    args = ap.parse_args()

    #: the stratified CONFIRM view plan (8 distinct query views, M3)
    plan = json.load(open(str(ROOT / "Topology" / "m61_r2_views_confirm.json")))
    vmap = {(r["query"], r["bin"]): (r["query_view"], r["stored_label"]) for r in plan["rows"]}
    split = json.load(open(str(ROOT / "Topology" / "m61_split.json")))
    objs = sorted(k for k, v in split["split"].items() if v == "confirm")

    pairs = []
    for q in objs:
        for name in ("N", "M", "F"):
            qv, label = vmap[(q, name)]
            for c in LB.shortlist(q, N_CAND):
                pairs.append({"query": q, "cand": c, "bin": name,
                              "query_view": qv, "stored_label": label,
                              "is_truth": LB.object_of(q) == LB.object_of(c)})
    chunk = pairs[args.start:args.end]
    print("M63-B Stage E CONFIRM re-measure: chunk [%d:%d] = %d pairs (baseline, fixed kernel)"
          % (args.start, args.end, len(chunk)), flush=True)
    print("  free memory before: %.0f MB" % _free_mem_mb(), flush=True)
    print("  ~%.1f h projected for this chunk (%.0f s/pair)" % (len(chunk) * 66.3 / 3600.0, 66.3), flush=True)

    # load old M5 confirm rows for pairing
    old_rows = {}
    if OLD_CONFIRM.exists():
        try:
            for r in json.load(open(OLD_CONFIRM)).get("rows", []):
                old_rows[(r["query"], r["cand"], r["bin"])] = r
        except Exception as e:
            print("  (could not load old M5 confirm: %s)" % e, flush=True)

    rows = []
    done_keys = set()
    if OUT.exists():
        try:
            for r in json.load(open(OUT)).get("rows", []):
                b = r.get("baseline") or {}
                if "error" not in b and b.get("score") is not None:
                    done_keys.add((r["query"], r["cand"], r["bin"]))
                    rows.append(r)
            if done_keys:
                print("  RESUME: %d pairs already done, skipping" % len(done_keys), flush=True)
        except Exception as e:
            print("  (could not read previous: %s; starting fresh)" % e, flush=True)

    t0 = time.time()
    h = M62Harness(matcher="on", charge="off", clique_k=0)
    n_done = 0
    for i, p in enumerate(chunk, 1):
        key = (p["query"], p["cand"], p["bin"])
        if key in done_keys:
            continue
        qp = LB.image_path(CORPUS, p["query"], view=p["query_view"])
        cp = LB.image_path(CORPUS, p["cand"], view=p["stored_label"])
        tb = time.time()
        rec = h.score_pair(qp, cp)
        row = {k: p[k] for k in ("query", "cand", "bin", "query_view", "stored_label", "is_truth")}
        row["baseline"] = rec
        row["t_s"] = round(time.time() - tb, 1)
        orow = old_rows.get(key)
        if orow:
            ob = orow.get("baseline") or {}
            row["old_baseline"] = ob
            row["old_t_s"] = orow.get("t_s")
        rows.append(row)
        n_done += 1
        if n_done % PAIR_WRITE == 0 or n_done == len(chunk):
            print("  [chunk %d/%d] %-9s %-3s  %.0f s  score=%s"
                  % (n_done, len(chunk), p["query"], p["bin"], time.time() - t0,
                     rec.get("score_off")), flush=True)
            _atomic_write(OUT, {"rows": rows, "sec": round(time.time() - t0, 1),
                               "config": config_block("on", "off", True, {})})

    elapsed = time.time() - t0
    _atomic_write(OUT, {"rows": rows, "sec": round(elapsed, 1),
                       "config": config_block("on", "off", True, {})})
    print("  chunk complete: %d pairs in %.0f s (%.1f s/pair)" % (n_done, elapsed, elapsed / max(n_done, 1)), flush=True)
    print("  free memory after: %.0f MB" % _free_mem_mb(), flush=True)
    print("  total rows in %s: %d" % (OUT.name, len(rows)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
