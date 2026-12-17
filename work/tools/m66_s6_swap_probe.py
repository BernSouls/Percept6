"""Small Stage 6 dedicated-swap-share sweep on a fixed 16-row DEV slice.

Uses Stage 5's calibrated nulls only as a temporary probe reference. No scores from res16 or
conf16 are read; this script does not make a DEV/freeze decision and is not the full DEV gate.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "work" / "tools")]
import m65_s5_dev as S5
import m64_stage4_seg_arm as SA
import parameters as P

SHARES = (0.05, 0.10, 0.20, 0.35, 0.50)
OUT = ROOT / "Topology" / "m66_s6_swap_probe.json"

def main():
    S5.configure_s5()
    # The change is an alignment budget probe; use the already-calibrated S5 nulls temporarily.
    os.environ["MATCH_CHANNEL_NULL_PROFILE"] = str(ROOT / "matching/channel_null_profile_s5.json")
    plan = S5.dev_plan()
    queries = []
    for row in plan:
        if row["bin"] == "N" and row["query"] not in queries:
            queries.append(row["query"])
        if len(queries) == 4:
            break
    rows = [r for r in plan if r["bin"] == "N" and r["query"] in queries]
    if len(rows) != 16:
        raise RuntimeError("expected fixed 4-query x 4-candidate slice; got %d" % len(rows))
    results = []
    for share in SHARES:
        P.MATCH_S5_SWAP_BUDGET_SHARE = 0.10
        P.MATCH_S6_SWAP_COUNTER = True
        P.MATCH_S6_SWAP_BUDGET_SHARE = share
        arm = []
        for row in rows:
            t0 = time.perf_counter()
            scored = S5.score_dev_row(dict(row))
            seg = scored["seg"]
            arm.append({"query": row["query"], "cand": row["cand"],
                        "is_truth": row["is_truth"], "score": seg["fused"]["score"],
                        "channels": {c: {"score": v.get("score"),
                                         "budget_exhausted": v.get("budget_exhausted"),
                                         "rounds_used": v.get("rounds_used")}
                                     for c, v in seg["channels"].items()},
                        "wall_s": round(time.perf_counter() - t0, 3)})
            # Persist each completed pair: a stopped probe can resume without losing work.
            current = {"schema": "m66-s6-swap-probe-v1", "shares": list(SHARES),
                       "slice": {"bin": "N", "queries": queries, "rows_per_query": 4},
                       "completed": results + [{"share": share, "rows": arm}],
                       "status": "running"}
            OUT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        results.append({"share": share, "rows": arm})
    OUT.write_text(json.dumps({"schema": "m66-s6-swap-probe-v1", "shares": list(SHARES),
                              "slice": {"bin": "N", "queries": queries, "rows_per_query": 4},
                              "completed": results, "status": "complete",
                              "note": "Stage 5 null profile used for probe only; recalibrate S6 if score-moving."},
                             indent=2, sort_keys=True) + "\n")
    print("probe complete", OUT)

if __name__ == "__main__":
    main()
