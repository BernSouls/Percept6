"""M54 CLOSE-C (Part 2: Fusion) & CLOSE-D (THE READ: R1 PRE-REPAIR vs REPAIRED, R3 Door, R4 Fusion).

Primary comparison (R1):
  PRE-REPAIR front end (M53-era defaults, before CLOSE-1..4 shipped)
  vs
  REPAIRED front end (M54_repaired_plus_FIX2), BOTH with PLACE_SIG OFF.
R2 (PLACE_SIG ON): OMITTED — PLACE_SIG seed admission refuted (F6(b), TRUE/IMP/CROSS mat.max=1.0000).
R3: Shipped bag door alone (S=8).
R4: Door + Matcher fusion (RRF k=60; ships ON only if > +0.02 top-1 over door with paired CI excl. 0).

Resumable per whole query in Topology/m54_read_k1_scores.jsonl.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import beta as beta_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DOOR_JSON = os.path.join(ROOT, "Topology", "m54_k1_door_shortlists.json")
SCORES_JSONL = os.path.join(ROOT, "Topology", "m54_read_k1_scores.jsonl")
OUT_JSON = os.path.join(ROOT, "Topology", "m54_close_d_results.json")

PRE_REPAIR_FLAGS = {
    "OBSERVATION_RETINEX_ON_SPARSE": False,
    "INTERIOR_TEXTURE_BARRIER": False,
    "CHROMATIC_ORIENTED_BANK": False,
    "BOUNDARY_CIRCULARITY_RADIAL": False,
    "LENS_AREA_FROM_SHAPE": False,
    "LENS_ANCHOR_RESOLUTION": False,
    "PLACEMENT_DENSE_FIELD": False,
    "PLACEMENT_DENSE_JOIN": False,
    "PLACEMENT_PLACE_SIG": False,
    "PLACEMENT_POOL_SEED": False,
}

REPAIRED_FLAGS = {
    "PLACEMENT_PLACE_SIG": False,
    "PLACEMENT_POOL_SEED": False,
}


def _apply_flags(flags: Dict[str, Any]) -> None:
    import parameters._text as PT
    for k, v in flags.items():
        setattr(PT, k, v)


_WORKER_ARM = None
_WORKER_STORED: Dict[str, Any] = {}


def _score_query_arm(job: Tuple[str, str, str, List[Tuple[str, str]], Dict[str, Any]]) -> Dict[str, Any]:
    global _WORKER_ARM, _WORKER_STORED
    arm, qkey, qpath, cands, flags = job
    from matching import placement_join as PJ
    from matching import placement_matcher as PM
    from matching.joint_mcs import joint_mcs
    from Topology.m52_c1_pins_and_ablation import _get_graph, _GRAPH_MEMO

    if _WORKER_ARM != arm:
        _apply_flags(flags)
        _GRAPH_MEMO.clear()
        _WORKER_STORED.clear()
        _WORKER_ARM = arm

    t0 = time.time()
    # Build query graph without retaining it in _GRAPH_MEMO across queries
    _GRAPH_MEMO.pop(qpath, None)
    q_img, q = _get_graph(qpath)
    _GRAPH_MEMO.pop(qpath, None)
    ga = PJ.places_only(q.subgraph)

    scores = {}
    for ck, cpath in cands:
        if cpath not in _WORKER_STORED:
            _GRAPH_MEMO.pop(cpath, None)
            _WORKER_STORED[cpath] = _get_graph(cpath)
            _GRAPH_MEMO.pop(cpath, None)
        r_img, r = _WORKER_STORED[cpath]
        PM._SIDE_CACHE.clear()
        gb = PJ.places_only(r.subgraph)
        c = joint_mcs(ga, gb, q.sigs, r.sigs, placement_images=(q_img, r_img), dense_wiring=None)
        scores[ck] = float(c.score_shipped)
    return {
        "arm": arm,
        "query": qkey,
        "scores": scores,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _exact_binom_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _rank_auc(ranks: List[int], pool_size: int) -> float:
    # For a single true object among pool_size candidates, ROC-AUC = (pool_size - rank) / (pool_size - 1)
    return float(np.mean([(pool_size - r) / (pool_size - 1.0) for r in ranks]))


def _shuffle_auc(n: int, pool_size: int, seed: int = 42) -> float:
    rng = random.Random(seed)
    ranks = [rng.randint(1, pool_size) for _ in range(n)]
    return _rank_auc(ranks, pool_size)


def _paired_bootstrap(a: List[float], b: List[float], n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    diff = va - vb
    n = len(diff)
    obs = float(np.mean(diff))
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    win_a = int(np.sum(diff > 1e-12))
    win_b = int(np.sum(diff < -1e-12))
    disc = win_a + win_b
    mde = 1.96 * math.sqrt(disc) / n if n > 0 else 0.0
    return {
        "delta": obs,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "win_a": win_a,
        "win_b": win_b,
        "discordant": disc,
        "mde": mde,
    }


def _arm_metrics(rows: List[Dict[str, Any]], rank_key: str, pool_size: int = 80) -> Dict[str, Any]:
    n = len(rows)
    ranks = [r[rank_key] for r in rows]
    top1_k = sum(1 for r in ranks if r == 1)
    top5_k = sum(1 for r in ranks if r <= 5)
    mrr = float(np.mean([1.0 / r for r in ranks]))
    auc = _rank_auc(ranks, pool_size)
    ci_lo, ci_hi = _exact_binom_ci(top1_k, n)
    per_cls = {}
    for cls in sorted(set(r["cls"] for r in rows)):
        cr = [r[rank_key] for r in rows if r["cls"] == cls]
        per_cls[cls] = {
            "n": len(cr),
            "top1": sum(1 for x in cr if x == 1) / len(cr),
            "top5": sum(1 for x in cr if x <= 5) / len(cr),
            "mrr": float(np.mean([1.0 / x for x in cr])),
            "auc": _rank_auc(cr, pool_size),
        }
    return {
        "n": n,
        "top1_k": top1_k,
        "top1": top1_k / n,
        "top1_ci95": [ci_lo, ci_hi],
        "top5": top5_k / n,
        "mrr": mrr,
        "auc": auc,
        "chance_auc": 0.5,
        "shuffle_auc": _shuffle_auc(n, pool_size),
        "per_class": per_cls,
    }


def main() -> None:
    with open(DOOR_JSON) as fh:
        door_data = json.load(fh)
    door_rows = door_data["rows"]
    stored_paths = {}
    # Recover stored paths from .cache/m54_k1_records
    import pickle
    rec_dir = os.path.join(ROOT, ".cache", "m54_k1_records")
    for r in door_rows:
        cls, inst = r["query"].split("/")
        with open(os.path.join(rec_dir, f"{cls}_{inst}_000-000.pkl"), "rb") as fh:
            stored_paths[r["query"]] = pickle.load(fh)["path"]

    done = {}
    if os.path.exists(SCORES_JSONL):
        with open(SCORES_JSONL) as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    done[(d["arm"], d["query"])] = d

    jobs = []
    for arm, flags in [("REPAIRED", REPAIRED_FLAGS), ("PRE_REPAIR", PRE_REPAIR_FLAGS)]:
        for r in door_rows:
            qkey = r["query"]
            if (arm, qkey) in done:
                continue
            cands = [(ck, stored_paths[ck]) for ck in r["shortlist"]]
            jobs.append((arm, qkey, r["qpath"], cands, flags))

    total_jobs = len(door_rows) * 2
    print(f"M54 CLOSE-D Read (k=1, n=80, S=8): {len(done)}/{total_jobs} done, {len(jobs)} to run (workers=2)", flush=True)
    if jobs:
        t0 = time.time()
        completed = 0
        with ProcessPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_score_query_arm, j) for j in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                done[(res["arm"], res["query"])] = res
                with open(SCORES_JSONL, "a") as fh:
                    fh.write(json.dumps(res) + "\n")
                completed += 1
                if completed % 5 == 0 or completed == len(jobs):
                    el = time.time() - t0
                    rem = (len(jobs) - completed) / max(completed / max(el, 1e-6), 1e-6)
                    print(f"  [{len(done)}/{total_jobs}] {res['arm']:10s} {res['query']:9s} ({res['elapsed_s']:.1f}s) | "
                          f"elapsed={el/60:.1f}m rem~{rem/60:.1f}m", flush=True)

    # Assemble rankings for all 80 queries
    eval_rows = []
    for r in door_rows:
        qkey = r["query"]
        s8 = r["shortlist"]
        rep_s = done[("REPAIRED", qkey)]["scores"]
        pre_s = done[("PRE_REPAIR", qkey)]["scores"]

        # Door rank (out of 80)
        r_door = r["truth_rank"]

        # Matcher-only rank (within S=8 if in_s8, else door_rank since shortlist doesn't contain truth)
        if r["in_s8"]:
            rep_ord = sorted(s8, key=lambda k: rep_s[k], reverse=True)
            pre_ord = sorted(s8, key=lambda k: pre_s[k], reverse=True)
            r_rep = rep_ord.index(qkey) + 1
            r_pre = pre_ord.index(qkey) + 1
            # RRF Fusion (k=60) of door rank within S=8 and repaired matcher rank within S=8
            rrf_scores = {}
            for idx_d, ck in enumerate(s8, start=1):
                idx_m = rep_ord.index(ck) + 1
                rrf_scores[ck] = 1.0 / (60.0 + idx_d) + 1.0 / (60.0 + idx_m)
            fus_ord = sorted(s8, key=lambda k: rrf_scores[k], reverse=True)
            r_fus = fus_ord.index(qkey) + 1
        else:
            r_rep = r_door
            r_pre = r_door
            r_fus = r_door

        eval_rows.append({
            "query": qkey,
            "cls": r["cls"],
            "in_s8": r["in_s8"],
            "rank_door": r_door,
            "rank_repaired": r_rep,
            "rank_pre_repair": r_pre,
            "rank_fusion": r_fus,
        })

    m_door = _arm_metrics(eval_rows, "rank_door")
    m_rep = _arm_metrics(eval_rows, "rank_repaired")
    m_pre = _arm_metrics(eval_rows, "rank_pre_repair")
    m_fus = _arm_metrics(eval_rows, "rank_fusion")

    # Paired comparisons
    r1_top1 = _paired_bootstrap(
        [1.0 if r["rank_repaired"] == 1 else 0.0 for r in eval_rows],
        [1.0 if r["rank_pre_repair"] == 1 else 0.0 for r in eval_rows],
    )
    r1_mrr = _paired_bootstrap(
        [1.0 / r["rank_repaired"] for r in eval_rows],
        [1.0 / r["rank_pre_repair"] for r in eval_rows],
    )
    r4_vs_door_top1 = _paired_bootstrap(
        [1.0 if r["rank_fusion"] == 1 else 0.0 for r in eval_rows],
        [1.0 if r["rank_door"] == 1 else 0.0 for r in eval_rows],
    )
    r4_vs_door_mrr = _paired_bootstrap(
        [1.0 / r["rank_fusion"] for r in eval_rows],
        [1.0 / r["rank_door"] for r in eval_rows],
    )
    fusion_ships = bool(r4_vs_door_top1["delta"] > 0.02 and r4_vs_door_top1["ci_lo"] > 0.0)

    summary = {
        "baseline_repaired": "M54_repaired_plus_FIX2",
        "baseline_pre_repair": "M53_pre_repair_defaults",
        "k": 1,
        "n_queries": len(eval_rows),
        "shortlist": 8,
        "R2_place_sig": "OMITTED — F6(b) FAILED RULE (TRUE/IMP/CROSS mat.max = 1.0000)",
        "R3_door": m_door,
        "R1_pre_repair": m_pre,
        "R1_repaired": m_rep,
        "R4_fusion_rrf60": m_fus,
        "paired_R1_repaired_minus_pre_top1": r1_top1,
        "paired_R1_repaired_minus_pre_mrr": r1_mrr,
        "paired_R4_fusion_minus_door_top1": r4_vs_door_top1,
        "paired_R4_fusion_minus_door_mrr": r4_vs_door_mrr,
        "fusion_ships_on": fusion_ships,
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "=" * 84)
    print("M54 CLOSE-D — THE READ (k=1, n=80, shipped bag door S=8)")
    print("=" * 84)
    for label, m in [
        ("R3 Door alone (M54_repaired_plus_FIX2)", m_door),
        ("R1 PRE-REPAIR (M53 defaults, PLACE_SIG OFF)", m_pre),
        ("R1 REPAIRED   (M54_repaired_plus_FIX2, OFF)", m_rep),
        ("R4 Fusion RRF60 (Door + Repaired Matcher)", m_fus),
    ]:
        print(f"  {label:44s} | top1={m['top1']:.4f} [{m['top1_ci95'][0]:.3f},{m['top1_ci95'][1]:.3f}] "
              f"top5={m['top5']:.4f} MRR={m['mrr']:.4f} AUC={m['auc']:.4f} (ch=0.500, shuf={m['shuffle_auc']:.4f})")
    print("-" * 84)
    print(f"  R1 Paired (REPAIRED - PRE_REPAIR) top-1 : d={r1_top1['delta']:+.4f} CI=[{r1_top1['ci_lo']:+.4f},{r1_top1['ci_hi']:+.4f}] "
          f"disc={r1_top1['discordant']} (W={r1_top1['win_a']}/L={r1_top1['win_b']}) MDE={r1_top1['mde']:.4f}")
    print(f"  R1 Paired (REPAIRED - PRE_REPAIR) MRR   : d={r1_mrr['delta']:+.4f} CI=[{r1_mrr['ci_lo']:+.4f},{r1_mrr['ci_hi']:+.4f}] "
          f"disc={r1_mrr['discordant']}")
    print(f"  R4 Paired (FUSION - DOOR)         top-1 : d={r4_vs_door_top1['delta']:+.4f} CI=[{r4_vs_door_top1['ci_lo']:+.4f},{r4_vs_door_top1['ci_hi']:+.4f}] "
          f"disc={r4_vs_door_top1['discordant']} (W={r4_vs_door_top1['win_a']}/L={r4_vs_door_top1['win_b']}) MDE={r4_vs_door_top1['mde']:.4f} -> SHIPS={fusion_ships}")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
