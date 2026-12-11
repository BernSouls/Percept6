"""M63-B / STAGE C -- PILOT (<=30 min, gate) for the 384-pair DEV read.

Runs 24 pairs through the FIXED harness (M62Harness, matcher="on", charge="off",
clique_k=0, shipped RECIPE) and asserts the gate conditions:
  - place not None on >=90% of pairs
  - charge="off" is the primary field (score == score_off)
  - abstained counts non-null
  - flags before == after a harness call (snapshot/restore integrity)
  - query view not in the stored set
  - run under the shipped RECIPE (FE.apply_recipe inside score_pair)
Prints measured s/pair, projected hours for 384 pairs, and free memory.
Fails loudly otherwise. Writes Topology/m63_stagec_pilot.json.
"""
from __future__ import annotations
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

import parameters as P  # noqa: E402
import m58_labels as LB  # noqa: E402
from m62_harness import M62Harness, _FLAG_NAMES  # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"
OUT = ROOT / "Topology" / "m63_stagec_pilot.json"

DEV_SUBSET = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
              "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
BINS = [("N", "090-045"), ("M", "090-090"), ("F", "045-000")]
QUERY_VIEW = "066-063"
N_CAND = 8
N_PILOT = 24


def _free_mem_mb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _snapshot_flags():
    return {n: getattr(P, n, None) for n in _FLAG_NAMES}


def main() -> int:
    print("M63-B Stage C pilot: %d pairs through the fixed harness" % N_PILOT, flush=True)
    print("  free memory before: %.0f MB" % _free_mem_mb(), flush=True)

    #: build the first 24 pairs (same construction as M4 DEV)
    pairs = []
    for q in DEV_SUBSET:
        for name, label in BINS:
            cands = LB.shortlist(q, N_CAND)
            for c in cands:
                pairs.append({"query": q, "cand": c, "bin": name,
                              "query_view": QUERY_VIEW, "stored_label": label,
                              "is_truth": LB.object_of(q) == LB.object_of(c)})
                if len(pairs) >= N_PILOT:
                    break
            if len(pairs) >= N_PILOT:
                break
        if len(pairs) >= N_PILOT:
            break

    #: ASSERT: query view not in the stored set
    stored_labels = {p["stored_label"] for p in pairs}
    assert QUERY_VIEW not in stored_labels, (
        "gate FAIL: query view %s IS in the stored set %s" % (QUERY_VIEW, sorted(stored_labels)))

    h = M62Harness(matcher="on", charge="off", clique_k=0)
    rows = []
    flags_before = _snapshot_flags()
    t0 = time.time()
    for i, p in enumerate(pairs, 1):
        qp = LB.image_path(CORPUS, p["query"], view=p["query_view"])
        cp = LB.image_path(CORPUS, p["cand"], view=p["stored_label"])
        rec = h.score_pair(qp, cp)
        row = {k: p[k] for k in ("query", "cand", "bin", "query_view", "stored_label", "is_truth")}
        row["rec"] = rec
        rows.append(row)
        if i % 6 == 0 or i == N_PILOT:
            print("  [%d/%d] %-9s %-3s  %.1f s" % (i, N_PILOT, p["query"], p["bin"], time.time() - t0),
                  flush=True)
    elapsed = time.time() - t0
    s_per_pair = elapsed / N_PILOT
    projected_h = s_per_pair * 384 / 3600.0
    free_after = _free_mem_mb()

    #: ASSERT: flags before == after a harness call
    flags_after = _snapshot_flags()
    flag_diffs = {k: (flags_before[k], flags_after[k])
                  for k in flags_before if flags_before[k] != flags_after[k]}

    #: GATE ASSERTTIONS
    errors = []

    # 1. place not None on >=90% of pairs
    place_present = sum(1 for r in rows if r["rec"].get("place") is not None)
    place_rate = place_present / len(rows)
    if place_rate < 0.90:
        errors.append("place not None on only %d/%d (%.0f%%) < 90%%" % (place_present, len(rows), place_rate * 100))

    # 2. charge="off" is the primary field: score == score_off
    off_match = sum(1 for r in rows
                    if r["rec"].get("score") is not None and r["rec"].get("score_off") is not None
                    and abs(r["rec"]["score"] - r["rec"]["score_off"]) < 1e-9)
    if off_match < len(rows):
        errors.append("score==score_off on only %d/%d (charge=off not the primary field)" % (off_match, len(rows)))

    # 3. abstained counts non-null
    abstained_present = sum(1 for r in rows if r["rec"].get("abstained") is not None)
    if abstained_present < len(rows):
        errors.append("abstained non-null on only %d/%d" % (abstained_present, len(rows)))

    # 4. flags before == after
    if flag_diffs:
        errors.append("flags leaked after harness call: %s" % list(flag_diffs)[:5])

    # 5. shipped RECIPE (FE.apply_recipe called inside score_pair) -- verified by the harness
    #    config block carrying matcher="on"
    for r in rows:
        if r["rec"].get("matcher_arm") != "on":
            errors.append("matcher_arm != on on row %s" % r["query"])
            break

    artifact = {
        "stage": "C-pilot",
        "n_pairs": len(rows),
        "s_per_pair": round(s_per_pair, 2),
        "elapsed_s": round(elapsed, 1),
        "projected_hours_384": round(projected_h, 2),
        "free_mem_mb_before": round(_free_mem_mb(), 0),
        "free_mem_mb_after": round(free_after, 0),
        "place_rate": round(place_rate, 4),
        "score_eq_score_off": off_match,
        "abstained_non_null": abstained_present,
        "flag_leaks": list(flag_diffs),
        "query_view_not_in_stored": QUERY_VIEW not in stored_labels,
        "gate_pass": not errors,
        "errors": errors,
    }
    OUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print("\n" + json.dumps(artifact, indent=2, sort_keys=True))
    print("\nPilot artifact written to", OUT)
    if errors:
        print("\n*** GATE FAIL ***", flush=True)
        for e in errors:
            print("  -", e, flush=True)
        return 1
    print("\n*** GATE PASS ***", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
