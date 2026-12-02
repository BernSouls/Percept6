"""M55b PART 1 — Honest Matcher Autopsy: real FG/BG, all existing arms, and edge-thinning cardinality control.

Pairs (Query 090-022 vs Truth 000-000 AND vs Winning Impostor 000-000):
  1. pear/2   (truth pear/2,   impostor pear/10)
  2. pear/3   (truth pear/3,   impostor pear/5)
  3. dog/5    (truth dog/5,    impostor cow/10)
  4. tomato/1 (truth tomato/1, impostor tomato/6)
  5. tomato/2 (truth tomato/2, impostor tomato/6)
  6. car/2    (truth car/2,    impostor car/5)

Saves Topology/m55b_part1_results.json.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import parameters._text as P
from matching import placement_join as PJ
from matching import placement_matcher as PM
from matching.joint_mcs import joint_mcs
from Topology.m52_c1_pins_and_ablation import _get_graph

DATA = os.path.join(ROOT, "data", "ETH-80-master")
CLASS_ID = {"apple": 1, "car": 2, "cow": 3, "cup": 4,
            "dog": 5, "horse": 6, "pear": 7, "tomato": 8}

FAILURES = [
    ("pear/2", "pear/10"),
    ("pear/3", "pear/5"),
    ("dog/5", "cow/10"),
    ("tomato/1", "tomato/6"),
    ("tomato/2", "tomato/6"),
    ("car/2", "car/5"),
]

ARMS: List[Tuple[str, Dict[str, Any]]] = [
    ("pooled_all", {}),
    ("separate_term", {"MATCH_SEPARATE_TERM_NORMALIZATION": True}),
    ("gamma_0.5", {"MATCH_COVERAGE_EXPONENT_GAMMA": 0.5}),
    ("gamma_0.0", {"MATCH_COVERAGE_EXPONENT_GAMMA": 0.0}),
    ("checkable", {"MATCH_EDGE_DENOMINATOR_MODE": "checkable"}),
    ("per_side", {"PLACEMENT_NODE_PER_SIDE": True, "MATCH_EDGE_DENOMINATOR_MODE": "per_side"}),
    ("node_only", {"MATCH_SEPARATE_TERM_NORMALIZATION": True, "MATCH_EDGE_WEIGHT": 0.0}),
    ("presence_not_ev", {"MATCH_PRESENCE_ONLY_EDGES_ARE_NOT_EVIDENCE": True}),
]


def _find_view(obj: str, view: str) -> str:
    cls, inst = obj.split("/")
    cid = CLASS_ID[cls]
    cands = [p for p in glob.glob(os.path.join(DATA, str(cid), str(inst), f"*-{view}.png"))
             if not p.endswith("-map.png")]
    return cands[0]


def _map_path(img_path: str) -> str:
    return os.path.join(
        os.path.dirname(img_path), "maps",
        os.path.basename(img_path).replace(".png", "-map.png"),
    )


def _real_fg_bg(img_path: str, side: Any, node_ids: List[int]) -> Tuple[int, int, int]:
    """Return (fg, bg, missing_pos) using real ETH-80 map and side.anchor_of_node."""
    mp = _map_path(img_path)
    if not os.path.exists(mp):
        raise FileNotFoundError(f"ETH-80 map not found: {mp}")
    m = np.asarray(Image.open(mp).convert("L")) > 127
    h, w = m.shape
    anc = getattr(side, "anchor_of_node", {}) or {}
    fg = bg = miss = 0
    for u in node_ids:
        pos = anc.get(u)
        if pos is None or len(pos) < 2:
            miss += 1
            continue
        x, y = float(pos[0]), float(pos[1])
        yi = max(0, min(h - 1, int(round(y))))
        xi = max(0, min(w - 1, int(round(x))))
        if m[yi, xi]:
            fg += 1
        else:
            bg += 1
    return fg, bg, miss


def _score_arm(ga, gb, q_sigs, r_sigs, q_img, r_img, overrides: Dict[str, Any]):
    saved = {k: getattr(P, k) for k in overrides if hasattr(P, k)}
    for k, v in overrides.items():
        setattr(P, k, v)
    try:
        PM._SIDE_CACHE.clear()
        return joint_mcs(ga, gb, q_sigs, r_sigs, placement_images=(q_img, r_img), dense_wiring=None)
    finally:
        for k, v in saved.items():
            setattr(P, k, v)


def _classify_failure(thin_wins: bool, arm_res: Dict[str, Dict[str, Any]]) -> Tuple[str, List[str], List[str]]:
    """NORMALIZATION needs a thinning flip or a flip in an eligible normalization arm.

    `node_only`, gamma sweeps and `per_side` are diagnostic arms, not evidence that the shipped
    pooled normalization caused a rank error. Only separate-term/checkable can establish that
    diagnosis when they reverse truth-vs-impostor; otherwise the case stays SIGNAL.
    """
    flips = [name for name, result in arm_res.items() if bool(result.get("truth_wins"))]
    allowed = {"separate_term", "checkable"}
    normalization_flips = [name for name in flips if name in allowed]
    kind = "NORMALIZATION" if bool(thin_wins) or normalization_flips else "SIGNAL"
    return kind, flips, normalization_flips


def _thin_edges(g, target_n_edges: int, seed: int = 42):
    edges = list(g.edges)
    if len(edges) <= target_n_edges:
        return g
    rng = random.Random(seed)
    kept = frozenset(rng.sample(edges, target_n_edges))
    return dataclasses.replace(g, edges=kept)


def main() -> None:
    t0 = time.time()
    print("=" * 108)
    print("M55b PART 1 — HONEST MATCHER AUTOPSY (real FG/BG, all existing arms, edge-thinning control)")
    print("=" * 108)

    rows = []
    for qobj, impobj in FAILURES:
        pq = _find_view(qobj, "090-022")
        pt = _find_view(qobj, "000-000")
        pi = _find_view(impobj, "000-000")

        q_img, q = _get_graph(pq)
        t_img, t = _get_graph(pt)
        i_img, im = _get_graph(pi)

        ga = PJ.places_only(q.subgraph)
        gt = PJ.places_only(t.subgraph)
        gi = PJ.places_only(im.subgraph)

        # 1a: Real FG/BG using anchor_of_node + ETH-80 maps/
        sq = PM.build_side_cached(ga, q_img)
        st = PM.build_side_cached(gt, t_img)
        si = PM.build_side_cached(gi, i_img)

        c_t0 = _score_arm(ga, gt, q.sigs, t.sigs, q_img, t_img, {})
        c_i0 = _score_arm(ga, gi, q.sigs, im.sigs, q_img, i_img, {})

        unm_a_t = [u for u in ga.nodes if u not in c_t0.mapping]
        unm_b_t = [u for u in gt.nodes if u not in set(c_t0.mapping.values())]
        fg_qa, bg_qa, _ = _real_fg_bg(pq, sq, list(ga.nodes))
        fg_tb, bg_tb, _ = _real_fg_bg(pt, st, list(gt.nodes))
        fg_ib, bg_ib, _ = _real_fg_bg(pi, si, list(gi.nodes))
        _, ubg_a, _ = _real_fg_bg(pq, sq, unm_a_t)
        _, ubg_t, _ = _real_fg_bg(pt, st, unm_b_t)

        # 1b: All existing arms + edge_only
        arm_res = {}
        for name, ov in ARMS:
            ct = c_t0 if not ov else _score_arm(ga, gt, q.sigs, t.sigs, q_img, t_img, ov)
            ci = c_i0 if not ov else _score_arm(ga, gi, q.sigs, im.sigs, q_img, i_img, ov)
            arm_res[name] = {
                "truth": float(ct.score_shipped),
                "imp": float(ci.score_shipped),
                "truth_wins": float(ct.score_shipped) > float(ci.score_shipped),
            }
        # edge_only from default run's edge_term
        arm_res["edge_only"] = {
            "truth": float(c_t0.edge_term),
            "imp": float(c_i0.edge_term),
            "truth_wins": float(c_t0.edge_term) > float(c_i0.edge_term),
        }

        # 1c: Cardinality control — thin Truth's edges to Impostor's edge count
        gt_thin = _thin_edges(gt, len(gi.edges), seed=42)
        c_thin = _score_arm(ga, gt_thin, q.sigs, t.sigs, q_img, t_img, {})
        thin_wins = float(c_thin.score_shipped) > float(c_i0.score_shipped)

        kind, flips, normalization_flips = _classify_failure(thin_wins, arm_res)

        row = {
            "query": qobj, "impostor": impobj,
            "fg_bg": {
                "q_total_bg": bg_qa, "q_total": len(ga.nodes),
                "t_total_bg": bg_tb, "t_total": len(gt.nodes),
                "i_total_bg": bg_ib, "i_total": len(gi.nodes),
                "t_unmatched_q_bg": ubg_a, "t_unmatched_t_bg": ubg_t,
            },
            "arms": arm_res,
            "thin_control": {
                "truth_edges_orig": len(gt.edges),
                "imp_edges": len(gi.edges),
                "truth_edges_thinned": len(gt_thin.edges),
                "truth_thinned_score": float(c_thin.score_shipped),
                "imp_score": float(c_i0.score_shipped),
                "truth_wins": thin_wins,
            },
            "flips": flips,
            "normalization_flips": normalization_flips,
            "classification": kind,
        }
        rows.append(row)

    # Print 1a FG/BG table
    print("\n--- PART 1a: REAL FIGURE/GROUND (ETH-80 maps/ + anchor_of_node) ---")
    for r in rows:
        fb = r["fg_bg"]
        print(f"  {r['query']:9s} vs {r['impostor']:8s} | Q_bg={fb['q_total_bg']:4d}/{fb['q_total']} "
              f"T_bg={fb['t_total_bg']:4d}/{fb['t_total']} I_bg={fb['i_total_bg']:4d}/{fb['i_total']} | "
              f"unm_bg=(Q:{fb['t_unmatched_q_bg']}, T:{fb['t_unmatched_t_bg']})")

    # Print 1b/1c/1d Summary Table
    arm_names = [a[0] for a in ARMS] + ["edge_only"]
    print("\n--- PART 1b/1c/1d: ALL ARMS + EDGE-THINNING CONTROL (T/I, * = Truth wins) ---")
    hdr = f"{'Query':9s} | " + " | ".join(f"{n[:11]:11s}" for n in arm_names) + " | ThinCtrl    | Class"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cells = []
        for n in arm_names:
            a = r["arms"][n]
            mark = "*" if a["truth_wins"] else " "
            cells.append(f"{a['truth']:.3f}/{a['imp']:.3f}{mark}"[:11])
        tc = r["thin_control"]
        tmark = "*" if tc["truth_wins"] else " "
        print(f"{r['query']:9s} | " + " | ".join(cells) + f" | {tc['truth_thinned_score']:.3f}/{tc['imp_score']:.3f}{tmark} | {r['classification']}")

    n_norm = sum(1 for r in rows if r["classification"] == "NORMALIZATION")
    n_sig = sum(1 for r in rows if r["classification"] == "SIGNAL")
    print(f"\nSUMMARY: {n_norm}/6 NORMALIZATION failures, {n_sig}/6 SIGNAL failures (elapsed {time.time()-t0:.1f}s)")

    out_path = os.path.join(ROOT, "Topology", "m55b_part1_results.json")
    with open(out_path, "w") as fh:
        json.dump({"rows": rows, "n_normalization": n_norm, "n_signal": n_sig}, fh, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
