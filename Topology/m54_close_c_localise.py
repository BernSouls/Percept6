"""M54 CLOSE-C Part 1 — Loss Localisation on 7 queries (shipped bag door S=8).

Loads Topology/m54_k1_door_shortlists.json (already computed under M54_repaired_plus_FIX2).
Queries: pear/2, pear/3, dog/5, tomato/1, tomato/2, car/10 + car/2 (control).
Reports per query:
  door_rank, in_S8, matcher_rank_in_S8, truth_score vs winner_score,
  nA, nB, n_mapped, alignment fraction, node/edge/dense credit breakdown,
  and WHICH stage loses the truth (DOOR_MISS vs MATCHER_RANK vs WIN).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from typing import Any, Dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from matching import placement_frontend as PF
from matching import placement_join as PJ
from matching import placement_matcher as PM
from matching.joint_mcs import joint_mcs
from Topology.m52_c1_pins_and_ablation import _get_graph

DOOR_JSON = os.path.join(ROOT, "Topology", "m54_k1_door_shortlists.json")
REC_DIR = os.path.join(ROOT, ".cache", "m54_k1_records")
LOC_QUERIES = ["pear/2", "pear/3", "dog/5", "tomato/1", "tomato/2", "car/10", "car/2"]


def _score_pair_detailed(pa: str, pb: str) -> Dict[str, Any]:
    q_img, q = _get_graph(pa)
    r_img, r = _get_graph(pb)
    PM._SIDE_CACHE.clear()
    ga = PJ.places_only(q.subgraph)
    gb = PJ.places_only(r.subgraph)
    c = joint_mcs(ga, gb, q.sigs, r.sigs, placement_images=(q_img, r_img), dense_wiring=None)
    mapping = dict(getattr(c, "mapping", {}) or {})
    nA = len(ga.nodes)
    nB = len(gb.nodes)
    n_mapped = len(mapping)
    align_frac = n_mapped / max(1, min(nA, nB))
    return {
        "score": float(c.score_shipped),
        "nA": nA,
        "nB": nB,
        "n_mapped": n_mapped,
        "align_frac": align_frac,
        "node_credit": float(getattr(c, "node_credit", getattr(c, "node_score", 0.0))),
        "edge_credit": float(getattr(c, "edge_credit", getattr(c, "edge_score", 0.0))),
        "dense_credit": float(getattr(c, "dense_credit", 0.0)),
    }


def main() -> None:
    t0 = time.time()
    with open(DOOR_JSON) as fh:
        door_data = json.load(fh)
    by_q = {r["query"]: r for r in door_data["rows"]}
    stored_path = {}
    for r in door_data["rows"]:
        cls, inst = r["query"].split("/")
        with open(os.path.join(REC_DIR, f"{cls}_{inst}_000-000.pkl"), "rb") as fh:
            stored_path[r["query"]] = pickle.load(fh)["path"]

    print("=" * 84)
    print("M54 CLOSE-C Part 1 — LOSS LOCALISATION (7 queries, shipped bag door S=8, M54_repaired_plus_FIX2)")
    print("=" * 84)

    loc_rows = []
    for qkey in LOC_QUERIES:
        dr = by_q[qkey]
        qpath = dr["qpath"]
        cands = list(dr["shortlist"])
        cands_eval = cands if qkey in cands else cands + [qkey]
        cand_scores = {}
        truth_detail = None
        for ck in cands_eval:
            det = _score_pair_detailed(qpath, stored_path[ck])
            cand_scores[ck] = det["score"]
            if ck == qkey:
                truth_detail = det
        s8_ranked = sorted(dr["shortlist"], key=lambda k: cand_scores[k], reverse=True)
        winner = s8_ranked[0]
        if dr["in_s8"]:
            m_rank = s8_ranked.index(qkey) + 1
            stage = "WIN" if m_rank == 1 else "MATCHER_RANK"
        else:
            m_rank = None
            stage = "DOOR_MISS"
        row = {
            "query": qkey,
            "door_rank": dr["truth_rank"],
            "in_s8": dr["in_s8"],
            "door_top1": dr["top1_key"],
            "matcher_rank_in_s8": m_rank,
            "matcher_winner": winner,
            "matcher_winner_score": cand_scores[winner],
            "truth_matcher_score": cand_scores[qkey],
            "truth_detail": truth_detail,
            "stage_lost": stage,
        }
        loc_rows.append(row)
        print(
            f"  {qkey:9s} | door_rank={dr['truth_rank']:2d} (in_S8={str(dr['in_s8']):5s}) | "
            f"m_rank={str(m_rank):4s} truth={cand_scores[qkey]:.4f} win={winner}({cand_scores[winner]:.4f}) | "
            f"align={truth_detail['n_mapped']}/{min(truth_detail['nA'],truth_detail['nB'])} "
            f"({truth_detail['align_frac']:.2f}) | LOST_AT={stage}",
            flush=True,
        )

    out_path = os.path.join(ROOT, "Topology", "m54_close_c_localise_results.json")
    with open(out_path, "w") as fh:
        json.dump({"baseline": "M54_repaired_plus_FIX2", "rows": loc_rows}, fh, indent=2)
    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
