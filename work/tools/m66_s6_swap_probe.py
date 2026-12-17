"""Small Stage 6 dedicated-swap-share sweep on a fixed 16-row DEV slice.

Uses Stage 5's calibrated nulls only as a temporary probe reference. No scores from res16 or
conf16 are read; this script does not make a DEV/freeze decision and is not the full DEV gate.

[M66 / B9] Under an S6 score-changing arm the shared loader refuses to borrow a lower-stage
null profile, so this probe sets the EXPLICIT probe-only escape
`MATCH_S6_PROBE_ALLOW_BASE_NULLS=1` beside the Stage 5 pointer -- a deliberate, recorded
override for a diagnostic run, never a path a scored gate can take silently.  Once
`matching/channel_null_profile_s6.json` is calibrated the gate reads it without any flag.
"""
from __future__ import annotations
import json, os, sys, time, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "work" / "tools")]
import m65_s5_dev as S5
import m64_stage4_seg_arm as SA
import parameters as P

SHARES = (0.05, 0.10, 0.20, 0.35, 0.50)
OUT = ROOT / "Topology" / "m66_s6_swap_probe_v2.json"

def _worker_init(share: float):
    S5.configure_s5()
    P.MATCH_S5_SWAP_BUDGET_SHARE = 0.10
    P.MATCH_S6_SWAP_COUNTER = True
    P.MATCH_S6_SWAP_BUDGET_SHARE = float(share)
    os.environ["MATCH_CHANNEL_NULL_PROFILE"] = str(ROOT / "matching/channel_null_profile_s5.json")
    os.environ["MATCH_S6_PROBE_ALLOW_BASE_NULLS"] = "1"   # [B9] explicit probe-only escape


def _worker(row):
    started = time.perf_counter()
    scored = S5.score_dev_row(dict(row))
    seg = scored["seg"]
    return {"query": row["query"], "cand": row["cand"],
            "is_truth": row["is_truth"], "score": seg["fused"]["score"],
            "channels": {c: {"score": v.get("score"),
                             "budget_exhausted": v.get("budget_exhausted"),
                             "swap_evals": v.get("swap_evals"),
                             "rounds_used": v.get("rounds_used")}
                         for c, v in seg["channels"].items()},
            "wall_s": round(time.perf_counter() - started, 3)}


def _push_checkpoint(share: float, n: int, status: str = "running"):
    rel = str(OUT.relative_to(ROOT))
    subprocess.run(["git", "add", rel], cwd=ROOT, check=True)
    subprocess.run(["git", "-c", "user.name=Arena Agent", "-c", "user.email=agent@arena.ai",
                    "commit", "-m", f"M66 S6 swap probe checkpoint: share {share:.2f}, {n}/16 {status}"],
                   cwd=ROOT, check=True)
    subprocess.run(["git", "push", "origin", "arena/d8442001-percept6"], cwd=ROOT, check=True)


def main():
    # The change is an alignment budget probe; use the already-calibrated S5 nulls temporarily
    # under the explicit B9 probe-only escape (see module docstring).
    os.environ["MATCH_CHANNEL_NULL_PROFILE"] = str(ROOT / "matching/channel_null_profile_s5.json")
    os.environ["MATCH_S6_PROBE_ALLOW_BASE_NULLS"] = "1"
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
    saved = json.loads(OUT.read_text()) if OUT.exists() else {"completed": []}
    completed = {float(a["share"]): list(a["rows"]) for a in saved.get("completed", [])}
    for share in SHARES:
        arm = completed.setdefault(share, [])
        done = {(r["query"], r["cand"]) for r in arm}
        pending = [r for r in rows if (r["query"], r["cand"]) not in done]
        with ProcessPoolExecutor(max_workers=2, initializer=_worker_init,
                                 initargs=(share,)) as pool:
            futures = [pool.submit(_worker, row) for row in pending]
            for future in as_completed(futures):
                arm.append(future.result())
                payload = {"schema": "m66-s6-swap-probe-v1", "shares": list(SHARES),
                           "slice": {"bin": "N", "queries": queries, "rows_per_query": 4},
                           "completed": [{"share": s, "rows": completed[s]}
                                         for s in SHARES if completed.get(s)],
                           "status": "running"}
                OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
                _push_checkpoint(share, len(arm))
        arm.sort(key=lambda r: (r["query"], r["cand"]))
    OUT.write_text(json.dumps({"schema": "m66-s6-swap-probe-v1", "shares": list(SHARES),
                              "slice": {"bin": "N", "queries": queries, "rows_per_query": 4},
                              "completed": [{"share": s, "rows": completed[s]} for s in SHARES],
                              "status": "complete",
                              "note": "Stage 5 null profile used for probe only; recalibrate S6 if score-moving."},
                             indent=2, sort_keys=True) + "\n")
    _push_checkpoint(SHARES[-1], 16, "complete")
    print("probe complete", OUT)

if __name__ == "__main__":
    main()
