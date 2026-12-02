"""M55 PART B — THE MATCHER AUTOPSY (Autopsies 1–5 on the 6 MATCHER_RANK failures).

Pairs (Query 090-022 vs Truth 000-000 AND vs Winning Impostor 000-000):
  1. pear/2   (truth pear/2,   impostor pear/10)
  2. pear/3   (truth pear/3,   impostor pear/5)
  3. dog/5    (truth dog/5,    impostor cow/10)
  4. tomato/1 (truth tomato/1, impostor tomato/6)
  5. tomato/2 (truth tomato/2, impostor tomato/6)
  6. car/2    (truth car/2,    impostor car/5)

Prints raw autopsy tables for Autopsies 1–5 and saves Topology/m55_autopsy_results.json.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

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


def _find_view(obj: str, view: str) -> str:
    cls, inst = obj.split("/")
    cid = CLASS_ID[cls]
    cands = [p for p in glob.glob(os.path.join(DATA, str(cid), str(inst), f"*-{view}.png"))
             if not p.endswith("-map.png")]
    return cands[0]


def _run_pair(pa: str, pb: str, denom_mode: str = "all") -> Dict[str, Any]:
    orig_mode = getattr(P, "MATCH_EDGE_DENOMINATOR_MODE", "all")
    P.MATCH_EDGE_DENOMINATOR_MODE = denom_mode
    try:
        q_img, q = _get_graph(pa)
        r_img, r = _get_graph(pb)
        PM._SIDE_CACHE.clear()
        ga = PJ.places_only(q.subgraph)
        gb = PJ.places_only(r.subgraph)
        c = joint_mcs(ga, gb, q.sigs, r.sigs, placement_images=(q_img, r_img), dense_wiring=None)
        mapping = dict(getattr(c, "mapping", {}) or {})
        na = len(ga.nodes)
        nb = len(gb.nodes)
        ea = len(ga.edges)
        eb = len(gb.edges)
        n_mapped = len(mapping)
        node_credit = float(c.node_credit)
        edge_credit = float(c.edge_credit)
        denom = float(c.denominator)
        node_mass = float(na + nb)
        edge_mass = denom - node_mass
        e_pres = int(getattr(c, "edges_preserved", getattr(c, "n_edges_matched", 0)))

        # Unmatched nodes figure/ground check using real ETH-80 maps/ and side.anchor_of_node.
        # Fails loudly if map or position is missing.
        def _fg_ratio(img_path: str, side: Any, node_ids: List[int]) -> Tuple[int, int]:
            map_path = os.path.join(
                os.path.dirname(img_path), "maps",
                os.path.basename(img_path).replace(".png", "-map.png"),
            )
            if not os.path.exists(map_path):
                raise FileNotFoundError(f"ETH-80 map missing: {map_path}")
            if not node_ids:
                return 0, 0
            from PIL import Image
            m = np.asarray(Image.open(map_path).convert("L")) > 127
            h, w = m.shape
            anc = getattr(side, "anchor_of_node", None)
            if not isinstance(anc, dict):
                raise ValueError(f"Side missing anchor_of_node dict for {img_path}")
            fg = 0
            bg = 0
            for nid in node_ids:
                pos = anc.get(nid)
                if pos is None or len(pos) < 2:
                    raise ValueError(f"Missing (x, y) anchor for node {nid} in {img_path}")
                x, y = float(pos[0]), float(pos[1])
                yi = max(0, min(h - 1, int(round(y))))
                xi = max(0, min(w - 1, int(round(x))))
                if m[yi, xi]:
                    fg += 1
                else:
                    bg += 1
            return fg, bg

        sa = PM.build_side_cached(ga, q_img)
        sb = PM.build_side_cached(gb, r_img)
        mapped_a = set(mapping.keys())
        mapped_b = set(mapping.values())
        unmatched_a = [n for n in ga.nodes if n not in mapped_a]
        unmatched_b = [n for n in gb.nodes if n not in mapped_b]
        ua_fg, ua_bg = _fg_ratio(pa, sa, unmatched_a)
        ub_fg, ub_bg = _fg_ratio(pb, sb, unmatched_b)
        all_a_fg, all_a_bg = _fg_ratio(pa, sa, list(ga.nodes))
        all_b_fg, all_b_bg = _fg_ratio(pb, sb, list(gb.nodes))

        return {
            "score": float(c.score_shipped),
            "na": na, "nb": nb, "ea": ea, "eb": eb,
            "n_mapped": n_mapped,
            "unmatched_a": len(unmatched_a), "unmatched_b": len(unmatched_b),
            "unmatched_a_fg": ua_fg, "unmatched_a_bg": ua_bg,
            "unmatched_b_fg": ub_fg, "unmatched_b_bg": ub_bg,
            "all_a_bg": all_a_bg, "all_b_bg": all_b_bg,
            "mean_node_sim": node_credit / max(1, n_mapped),
            "node_credit": node_credit,
            "node_mass": node_mass,
            "edges_preserved": e_pres,
            "mean_edge_sim": edge_credit / max(1, e_pres) if e_pres else 0.0,
            "edge_credit": edge_credit,
            "edge_mass": edge_mass,
            "node_term": float(c.node_term),
            "edge_term": float(c.edge_term),
            "denominator": denom,
            "w": float(P.MATCH_EDGE_WEIGHT),
            "mapping": mapping,
        }
    finally:
        P.MATCH_EDGE_DENOMINATOR_MODE = orig_mode


def main() -> None:
    t0 = time.time()
    print("=" * 100)
    print("M55 PART B — THE MATCHER AUTOPSY (6 MATCHER_RANK failures, M54_repaired_plus_FIX2)")
    print(f"Current defaults: MATCH_EDGE_WEIGHT={P.MATCH_EDGE_WEIGHT}, MATCH_EDGE_DENOMINATOR_MODE={getattr(P, 'MATCH_EDGE_DENOMINATOR_MODE', 'all')}")
    print("=" * 100)

    results = []
    for qobj, impobj in FAILURES:
        pq = _find_view(qobj, "090-022")
        pt = _find_view(qobj, "000-000")
        pi = _find_view(impobj, "000-000")

        t_all = _run_pair(pq, pt, "all")
        i_all = _run_pair(pq, pi, "all")
        t_ps = _run_pair(pq, pt, "per_side")
        i_ps = _run_pair(pq, pi, "per_side")

        # Autopsy 2: Weight sweep w in [0.0, 1.0] step 0.1
        sweep = []
        best_w = None
        best_margin = -1e9
        for k in range(11):
            w = round(0.1 * k, 1)
            st = 2.0 * (t_all["node_credit"] + w * t_all["edge_credit"]) / max(1e-9, t_all["denominator"])
            si = 2.0 * (i_all["node_credit"] + w * i_all["edge_credit"]) / max(1e-9, i_all["denominator"])
            m = st - si
            sweep.append({"w": w, "truth": st, "imp": si, "margin": m, "truth_wins": m > 0})
            if m > best_margin:
                best_margin = m
                best_w = w

        # Autopsy 4: Exclude background nodes from denominator mass
        t_denom_fg = t_all["denominator"] - (t_all["all_a_bg"] + t_all["all_b_bg"])
        i_denom_fg = i_all["denominator"] - (i_all["all_a_bg"] + i_all["all_b_bg"])
        w0 = t_all["w"]
        t_fg_score = 2.0 * (t_all["node_credit"] + w0 * t_all["edge_credit"]) / max(1e-9, t_denom_fg)
        i_fg_score = 2.0 * (i_all["node_credit"] + w0 * i_all["edge_credit"]) / max(1e-9, i_denom_fg)

        row = {
            "query": qobj, "impostor": impobj,
            "truth_all": {k: v for k, v in t_all.items() if k != "mapping"},
            "imp_all": {k: v for k, v in i_all.items() if k != "mapping"},
            "truth_per_side": t_ps["score"],
            "imp_per_side": i_ps["score"],
            "per_side_flips": t_ps["score"] > i_ps["score"],
            "weight_sweep": sweep,
            "any_w_wins": any(x["truth_wins"] for x in sweep),
            "best_w": best_w,
            "best_w_margin": best_margin,
            "fg_denom_truth_score": t_fg_score,
            "fg_denom_imp_score": i_fg_score,
            "fg_denom_flips": t_fg_score > i_fg_score,
        }
        results.append(row)

        print(f"\n--- {qobj} (TRUTH) vs {impobj} (IMPOSTOR) ---")
        print(f"  [AUTOPSY 1] TRUTH : score={t_all['score']:.6f} | |A|={t_all['na']} |B|={t_all['nb']} map={t_all['n_mapped']} "
              f"mean_nsim={t_all['mean_node_sim']:.4f} n_cred={t_all['node_credit']:.2f} | "
              f"|EA|={t_all['ea']} |EB|={t_all['eb']} e_cred={t_all['edge_credit']:.2f} e_mass={t_all['edge_mass']:.1f} | "
              f"denom={t_all['denominator']:.1f}")
        print(f"  [AUTOPSY 1] IMP   : score={i_all['score']:.6f} | |A|={i_all['na']} |B|={i_all['nb']} map={i_all['n_mapped']} "
              f"mean_nsim={i_all['mean_node_sim']:.4f} n_cred={i_all['node_credit']:.2f} | "
              f"|EA|={i_all['ea']} |EB|={i_all['eb']} e_cred={i_all['edge_credit']:.2f} e_mass={i_all['edge_mass']:.1f} | "
              f"denom={i_all['denominator']:.1f}")
        print(f"  [AUTOPSY 2] W-SWEEP: any_w_wins={row['any_w_wins']} | best_w={best_w} margin={best_margin:+.6f}")
        print(f"  [AUTOPSY 3] PER_SIDE: truth={t_ps['score']:.6f} vs imp={i_ps['score']:.6f} (flips={row['per_side_flips']})")
        print(f"  [AUTOPSY 4] FG/BG   : truth_unm_bg=({t_all['unmatched_a_bg']},{t_all['unmatched_b_bg']}) "
              f"all_bg=({t_all['all_a_bg']},{t_all['all_b_bg']}) | fg_denom: truth={t_fg_score:.6f} vs imp={i_fg_score:.6f} (flips={row['fg_denom_flips']})")

    out_path = os.path.join(ROOT, "Topology", "m55_autopsy_results.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
