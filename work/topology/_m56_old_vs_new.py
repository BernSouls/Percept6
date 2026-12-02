"""Read-only old-vs-M56 comparison: six historical failures and six passes.

For every query, old and new are both compared as truth vs the same impostor: the old pooled
winner for a prior MATCHER_RANK loss, and the strongest old-scoring impostor for a prior pass.
All pair scores are computed serially through the matcher entry point; the M54 JSON/JSONL is only
read. The report is a 12-row, 24-pair diagnostic, not a full gallery re-rank.
"""
from __future__ import annotations

import ctypes
import gc
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
M54_CLOSE_C = ROOT / "Topology" / "m54_close_c_localise_results.json"
M54_SHORTLISTS = ROOT / "Topology" / "m54_k1_door_shortlists.json"
M54_SCORES = ROOT / "Topology" / "m54_read_k1_scores.jsonl"
OUT_JSON = ROOT / "Topology" / "m56_objective_rank_table.json"
OUT_MD = ROOT / "Topology" / "m56_objective_rank_table.md"
CLASS_DIR = {
    "apple": "1", "car": "2", "cow": "3", "cup": "4",
    "dog": "5", "horse": "6", "pear": "7", "tomato": "8",
}
FAILURES = ("pear/2", "pear/3", "dog/5", "tomato/1", "tomato/2", "car/2")
# Completed, old-arm-correct controls across six classes; each was truth top-1 in the M54 S=8 read.
CONTROLS = ("apple/10", "car/6", "cow/9", "cup/1", "dog/3", "horse/2")


def stored_zero_path(key: str) -> str:
    cls, inst = key.split("/", 1)
    root = ROOT / "data" / "ETH-80-master" / CLASS_DIR[cls] / inst
    paths = sorted(glob.glob(str(root / "*-000-000.png")))
    if len(paths) != 1:
        raise RuntimeError(f"expected one stored 000-000 image for {key}, found {paths}")
    return paths[0]


def score_pair(qpath: str, rpath: str) -> float:
    """Score one pair using M56's shipped entry point, then release its working set."""
    from matching import placement_frontend as FE
    import parameters as P

    P.MATCH_OBJECTIVE = "chance_corrected"
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    P.PLACEMENT_DOOR_DENSE_WIRING = False
    FE.clear_cells()
    try:
        score = float(FE.pair_score(qpath, rpath, weight=0.5))
    finally:
        FE.clear_cells()
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
    return score


def _old_data() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, str]]:
    close_c = json.loads(M54_CLOSE_C.read_text(encoding="utf-8"))
    failures = {str(r["query"]): r for r in close_c["rows"]
                if r.get("stage_lost") == "MATCHER_RANK"}
    if set(failures) != set(FAILURES):
        raise RuntimeError(f"M54 failure set differs from the registered six: {sorted(failures)}")
    shortlist_data = json.loads(M54_SHORTLISTS.read_text(encoding="utf-8"))
    short_by_q = {str(r["query"]): r for r in shortlist_data["rows"]}
    read_by_q: Dict[str, Dict[str, Any]] = {}
    with M54_SCORES.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("arm") == "REPAIRED":
                    read_by_q[str(row["query"])] = row
    return failures, read_by_q, {q: str(r["qpath"]) for q, r in short_by_q.items()}


def _case_failure(q: str, old: Dict[str, Any], qpath: str) -> Dict[str, Any]:
    impostor = str(old["matcher_winner"])
    return {
        "group": "old_failure", "query": q, "impostor": impostor,
        "old_truth": float(old["truth_matcher_score"]),
        "old_impostor": float(old["matcher_winner_score"]),
        "qpath": qpath, "truth_path": stored_zero_path(q),
        "impostor_path": stored_zero_path(impostor),
        "old_source": "M54 CLOSE-C localization; pooled winner",
    }


def _case_control(q: str, read: Dict[str, Any], qpath: str) -> Dict[str, Any]:
    scores = {str(k): float(v) for k, v in read["scores"].items()}
    if q not in scores:
        raise RuntimeError(f"control truth {q} is absent from its M54 S=8 shortlist")
    impostors = {k: v for k, v in scores.items() if k != q}
    impostor = max(impostors, key=impostors.get)
    if scores[q] <= scores[impostor]:
        raise RuntimeError(f"registered pass control {q} is not old-arm top-1")
    return {
        "group": "old_pass_control", "query": q, "impostor": impostor,
        "old_truth": scores[q], "old_impostor": scores[impostor],
        "qpath": qpath, "truth_path": stored_zero_path(q),
        "impostor_path": stored_zero_path(impostor),
        "old_source": "M54 CLOSE-D REPAIRED S=8 scores; strongest pooled impostor",
    }


def main() -> None:
    failures, read_by_q, query_paths = _old_data()
    cases: List[Dict[str, Any]] = []
    for q in FAILURES:
        if q not in query_paths:
            raise RuntimeError(f"no M54 query path for failure {q}")
        cases.append(_case_failure(q, failures[q], query_paths[q]))
    for q in CONTROLS:
        if q not in read_by_q or q not in query_paths:
            raise RuntimeError(f"old-pass control {q} has no completed M54 REPAIRED score row")
        cases.append(_case_control(q, read_by_q[q], query_paths[q]))

    import parameters as P
    from matching import placement_frontend as FE

    old_state = {
        "MATCH_OBJECTIVE": getattr(P, "MATCH_OBJECTIVE", None),
        "PLACEMENT_DENSE_FIELD": getattr(P, "PLACEMENT_DENSE_FIELD", None),
        "PLACEMENT_DENSE_JOIN": getattr(P, "PLACEMENT_DENSE_JOIN", None),
        "PLACEMENT_DOOR_DENSE_WIRING": getattr(P, "PLACEMENT_DOOR_DENSE_WIRING", None),
    }
    measured: List[Dict[str, Any]] = []
    try:
        for idx, case in enumerate(cases, 1):
            new_truth = score_pair(case["qpath"], case["truth_path"])
            new_impostor = score_pair(case["qpath"], case["impostor_path"])
            row = {k: v for k, v in case.items() if not k.endswith("_path")}
            row.update({
                "old_truth_wins": bool(case["old_truth"] > case["old_impostor"]),
                "old_margin": float(case["old_truth"] - case["old_impostor"]),
                "new_truth": new_truth,
                "new_impostor": new_impostor,
                "new_truth_wins": bool(new_truth > new_impostor),
                "new_margin": float(new_truth - new_impostor),
            })
            measured.append(row)
            print(
                f"[{idx:02d}/12] {case['group']:16s} {case['query']:9s} vs {case['impostor']:9s} | "
                f"OLD truth={case['old_truth']:.12f} impostor={case['old_impostor']:.12f} "
                f"winner={'truth' if row['old_truth_wins'] else 'impostor'} | "
                f"NEW truth={new_truth:.12f} impostor={new_impostor:.12f} "
                f"winner={'truth' if row['new_truth_wins'] else 'impostor'}",
                flush=True,
            )
    finally:
        for name, value in old_state.items():
            if value is None:
                try:
                    delattr(P, name)
                except AttributeError:
                    pass
            else:
                setattr(P, name, value)
        FE.clear_cells()
        gc.collect()

    payload = {
        "baseline": "M54_repaired_plus_FIX2, MATCH_OBJECTIVE=pooled_dice",
        "new_objective": "M56 chance_corrected",
        "comparison": "6 historical MATCHER_RANK failures plus 6 old-arm top-1 controls",
        "scope": "truth vs a fixed impostor per row; two pairs per query; not a full S=8 rerank",
        "rows": measured,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# M54 pooled vs M56 chance-corrected: failures and old-arm passes",
        "",
        "Each row compares truth with a fixed impostor: the old pooled winner for failures, and the "
        "strongest old pooled impostor for controls. This is not a full S=8 rerank.",
        "",
        "| Group | Query | Impostor | Old truth | Old impostor | Old winner | New truth | New impostor | New winner |",
        "|---|---|---|---:|---:|:---:|---:|---:|:---:|",
    ]
    for r in measured:
        lines.append(
            f"| {r['group']} | {r['query']} | {r['impostor']} | {r['old_truth']:.12f} | "
            f"{r['old_impostor']:.12f} | {'truth' if r['old_truth_wins'] else 'impostor'} | "
            f"{r['new_truth']:.12f} | {r['new_impostor']:.12f} | "
            f"{'truth' if r['new_truth_wins'] else 'impostor'} |"
        )
    lines.extend(["", "Full margins, sources and exact values are in `m56_objective_rank_table.json`.", ""])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_MD} and {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
