"""M57 AUTOPSY -- the six named queries, every arm, the shipped bag door's S=8 shortlist.

For each query the row reports exactly what the mission asks for:

    door rank          the shipped bag door's rank of the truth object (M54's S=8 shortlist)
    matcher rank       the rank the MATCHER gives the truth inside that shortlist (+ truth)
    truth score        the matcher's score on (query, truth)
    impostor score     the matcher's score on the top-scoring impostor of that shortlist
    alignment fraction n_mapped / min(|A|, |B|)
    failure stage      WIN / MATCHER_RANK / DOOR_MISS

Every (arm, query, candidate) score is cached on disk under a digest of the arm AND of the
front-end source tree, so a rerun is free and a code change cannot inherit a stale row.

Run:  .venv/bin/python work/topology/m57_autopsy.py [--arms a,b] [--write]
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
sys.path.insert(0, str(ROOT / "work" / "topology"))

import m57_bench as B

OUT = ROOT / "Topology" / "m57_autopsy_results.jsonl"
AUTOPSY = B.AUTOPSY_QUERIES


def run(arms, queries, force: bool = False) -> None:
    short = B.shortlists()
    rows = []
    for arm in arms:
        for q in queries:
            rec = short[q]
            cands = list(rec["shortlist"])
            if q not in cands:
                cands = cands + [q]
            scores = {}
            detail = {}
            t0 = time.time()
            for c in cands:
                d = B.score_pair(arm, B.query_path(q), B.stored_view_path(c),
                                 details=True, use_cache=not force)
                scores[c] = float(d["score"])
                detail[c] = {"n_mapped": d["n_mapped"], "nA": d["nA"], "nB": d["nB"],
                             "node_credit": d["node_credit"], "edge_credit": d["edge_credit"],
                             "denominator": d["denominator"]}
                print(f"  {arm:15s} {q:9s} x {c:9s} {scores[c]:.6f} "
                      f"map={d['n_mapped']}/{min(d['nA'], d['nB'])}", flush=True)
            ranked = sorted(scores, key=lambda k: (-scores[k], k))
            winner = ranked[0]
            in_s8 = bool(rec["in_s8"])
            if in_s8:
                m_rank = ranked.index(q) + 1
                stage = "WIN" if m_rank == 1 else "MATCHER_RANK"
            else:
                m_rank = None
                stage = "DOOR_MISS"
            row = {
                "arm": arm,
                "query": q,
                "door_rank": int(rec["truth_rank"]),
                "in_s8": in_s8,
                "shortlist": cands,
                "scores": scores,
                "matcher_rank_in_s8": m_rank,
                "matcher_winner": winner,
                "matcher_winner_is_truth": bool(winner == q),
                "truth_score": float(scores[q]),
                "impostor_score": float(max((v for k, v in scores.items() if k != q),
                                            default=0.0)),
                "truth_margin_over_impostor": float(
                    scores[q] - max((v for k, v in scores.items() if k != q), default=0.0)),
                "align_frac": (detail[q]["n_mapped"] / max(1, min(detail[q]["nA"],
                                                                  detail[q]["nB"]))),
                "truth_detail": detail[q],
                "stage_lost": stage,
                "arm_params": B.arm_params(arm),
                "elapsed_s": round(time.time() - t0, 1),
            }
            rows.append(row)
            print(f"=> {arm:15s} {q:9s} door_rank={row['door_rank']:2d} in_S8={in_s8} "
                  f"m_rank={m_rank} truth={row['truth_score']:.4f} "
                  f"imp={row['impostor_score']:.4f} align={row['align_frac']:.2f} "
                  f"LOST_AT={stage} ({row['elapsed_s']}s)", flush=True)
    OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}  ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="m57_historical,m57_repaired")
    ap.add_argument("--queries", default=",".join(AUTOPSY))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run([s for s in a.arms.split(",") if s], [s for s in a.queries.split(",") if s],
        force=a.force)


if __name__ == "__main__":
    main()
