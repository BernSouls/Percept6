"""M41: does the graph scorer carry anything the door does not?  READ-ONLY.

Everything here reads three files M40 already wrote and scores nothing:

    Topology/results/placement/m40_ranks.json      the door's per-view scores (40 objects x 16 views)
    Topology/results/placement/m40_plan.json       the 48 rows, their 5 candidates and the view
                                                   the matcher was handed per (row, candidate, k)
    .cache/placement_m40/pairs_{0,1}.json          the 599 pair scores and their credit records

The door's score for a candidate at k is the max of its per-view scores over the FIRST k stored
views -- the same views the matcher was given -- so both sides of every comparison see the same k.

    python Topology/m41_door_vs_scorer.py --hard       # Part B's rule, written FIRST, to disk
    python Topology/m41_door_vs_scorer.py --analyse    # A, B, C from the files above
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

RANKS = os.path.join(ROOT, "Topology", "results", "placement", "m40_ranks.json")
PLAN = os.path.join(ROOT, "Topology", "results", "placement", "m40_plan.json")
CACHE = os.path.join(ROOT, ".cache", "placement_m40")
OUTDIR = os.path.join(ROOT, "Topology", "results", "placement")

KS: Tuple[int, ...] = (2, 4, 8, 16)
SEED = 20261118
N_BOOT = 10000
BINS: Tuple[Tuple[float, float], ...] = ((0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 181))
HARD_N = 16
F_NOTE = ("M35 statistic (top-1 among the candidate set; the normalised margin "
          "(true - best impostor)/true) applied to this mission's population: an M35 number plus "
          "the population-identity offset")


def _write(name: str, obj: Any) -> str:
    os.makedirs(OUTDIR, exist_ok=True)
    fp = os.path.join(OUTDIR, "m41_%s.json" % name)
    with open(fp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
    return fp


def _memo() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for i in (0, 1):
        fp = os.path.join(CACHE, "pairs_%d.json" % i)
        if os.path.exists(fp):
            out.update(json.load(open(fp)))
    if not out:
        raise RuntimeError("no M40 pair memo on disk")
    return out


def _plan() -> Dict[str, Any]:
    return json.load(open(PLAN))


def _ranks() -> Dict[str, Any]:
    return json.load(open(RANKS))


def _bin_of(deg: float) -> Optional[List[float]]:
    for lo, hi in BINS:
        if lo <= deg < hi:
            return [lo, hi]
    return None


# --------------------------------------------------------------------------------- the door
def door_rows(k: int) -> List[Dict[str, Any]]:
    """The door's own ranking of the row's five candidates, from its per-view scores at k.

    NOTHING is scored: the per-view numbers were written by `m40_eval.py --ranks` before any pair
    score existed.  `views` is the first k of `dense_views(16)`, which is what the matcher was
    handed, so the door and the scorer see the same stored views.
    """
    rk = _ranks()
    pl = _plan()
    out: List[Dict[str, Any]] = []
    for row in pl["rows"]:
        key, qv = row["key"], row["qview"]
        r0 = rk["rows"]["%s|%s" % (key, qv)]
        pv = rk["per_view"]["%s|%s" % (key, qv)]
        cands = [key] + list(r0["impostors"])
        deg = float(row["per_k"][str(k)]["deg"])
        best = {c: float(max(pv[c][:k])) for c in cands}
        imp_key, imp_val = max(((c, best[c]) for c in r0["impostors"]), key=lambda t: (t[1], t[0]))
        rank = 1 + sum(1 for c in r0["impostors"] if best[c] > best[key])
        out.append({"key": key, "qview": qv, "k": k, "deg": deg, "bin": _bin_of(deg),
                    "cls": key.split("/")[0], "candidates": cands,
                    "true": best[key], "imp": imp_val, "imp_key": imp_key,
                    "margin": best[key] - imp_val,
                    "norm_margin": ((best[key] - imp_val) / best[key]) if best[key] > 0 else None,
                    "rank": int(rank), "top1": 1.0 if rank == 1 else 0.0,
                    "imp_same_class": imp_key.split("/")[0] == key.split("/")[0]})
    return out


def door_score_matrix(k: int) -> Dict[str, Any]:
    """The door's scores for ALL 40 held-out objects at k -- the ranking the 97.9 % comes from."""
    rk = _ranks()
    pl = _plan()
    out: Dict[str, Any] = {}
    for row in pl["rows"]:
        key, qv = row["key"], row["qview"]
        pv = rk["per_view"]["%s|%s" % (key, qv)]
        s = {c: float(max(v[:k])) for c, v in pv.items()}
        order = sorted(s, key=lambda c: (-s[c], c))
        out["%s|%s" % (key, qv)] = {"rank_true_of_40": int(order.index(key)),
                                    "top1_of_40": 1.0 if order.index(key) == 0 else 0.0,
                                    "n_above": int(order.index(key))}
    return out


# ------------------------------------------------------------------------------- the scorer
def scorer_rows(k: int) -> List[Dict[str, Any]]:
    """The places arm's ranking of the same five candidates, from the M40 pair memo."""
    memo = _memo()
    pl = _plan()
    out: List[Dict[str, Any]] = []
    for row in pl["rows"]:
        key, qv = row["key"], row["qview"]
        chosen = row["per_k"][str(k)]
        deg = float(chosen["deg"])
        held = {str(o["key"]): o for o in _held()}
        qp = _path(held[key], qv)
        best: Dict[str, float] = {}
        recs: Dict[str, Any] = {}
        missing = []
        for c in [key] + list(row["impostors"]):
            rp = _path(held[c], chosen["views"][c])
            got = memo.get("%s||%s" % (qp, rp))
            if got is None:
                missing.append(c)
                continue
            best[c] = float(got["places"])
            recs[c] = got["record"]["places_arm"]
        if missing:
            out.append({"key": key, "qview": qv, "k": k, "missing": missing})
            continue
        imp_key, imp_val = max(((c, best[c]) for c in row["impostors"]),
                               key=lambda t: (t[1], t[0]))
        rank = 1 + sum(1 for c in row["impostors"] if best[c] > best[key])
        out.append({"key": key, "qview": qv, "k": k, "deg": deg, "bin": _bin_of(deg),
                    "cls": key.split("/")[0], "true": best[key], "imp": imp_val,
                    "imp_key": imp_key, "margin": best[key] - imp_val,
                    "norm_margin": ((best[key] - imp_val) / best[key]) if best[key] > 0 else None,
                    "rank": int(rank), "top1": 1.0 if rank == 1 else 0.0,
                    "imp_same_class": imp_key.split("/")[0] == key.split("/")[0],
                    "rec_true": recs[key], "rec_imp": recs[imp_key]})
    return out


def _held() -> List[Dict[str, Any]]:
    from Topology import m40_eval as E40
    return E40.held_out()


def _path(obj: Dict[str, Any], view: str) -> str:
    from Topology import m26_records as REC
    return REC.path_of(obj, view)


def _score_terms(rec: Dict[str, Any]) -> Dict[str, float]:
    """The places arm's score as its own terms.  score = 2*(node + w*edge)/denom with
    denom = node_mass + edge_mass -- a per-pair denominator, so a credit difference is NOT a score
    difference.  `place_to_place` is the part of the edge term carried by the
    SOURCE_FRAME_PLACEMENT relations, `other_edges` the rest."""
    p = rec.get("places") or {}
    nm = float(p.get("node_mass") or 0.0)
    em = float(p.get("edge_mass") or 0.0)
    w = float(p.get("w") or 0.0)
    den = nm + em
    node_c = float(p.get("node_credit") or 0.0)
    edge_c = float(p.get("edge_credit") or 0.0)
    sf = float(((rec.get("piece") or {}).get("SOURCE_FRAME_PLACEMENT") or {}).get("credit", 0.0))
    if not den:
        return {"denom": 0.0, "node": 0.0, "edges": 0.0, "place_to_place": 0.0,
                "other_edges": 0.0, "node_credit": node_c, "edge_credit": edge_c, "sf": sf}
    return {"denom": den, "node": 2.0 * node_c / den, "edges": 2.0 * w * edge_c / den,
            "place_to_place": 2.0 * w * sf / den,
            "other_edges": 2.0 * w * (edge_c - sf) / den,
            "node_credit": node_c, "edge_credit": edge_c, "sf": sf}


def _boot_ci(v: np.ndarray, seed: int = SEED, n: int = N_BOOT) -> List[float]:
    if v.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n, v.size))
    means = v[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 6), round(float(np.percentile(means, 97.5)), 6)]


def _by_object(rows: Sequence[Dict[str, Any]], vals: Sequence[float]) -> np.ndarray:
    keys = sorted({r["key"] for r in rows})
    return np.asarray([np.mean([v for r, v in zip(rows, vals) if r["key"] == k]) for k in keys])


# ---------------------------------------------------------------------------------- Part B
def hard_rows() -> Dict[str, Any]:
    """PART B's rule, fixed and written to disk BEFORE any scorer number is read.

    HARD ROW = one of the 16 of the 48 rows with the SMALLEST DOOR MARGIN, the margin being the
    door's own score for the true object minus its own score for the best of the four impostors,
    both taken at k = 16 (all sixteen stored views: the door's best knowledge, and the view set the
    97.9 % retrieval number is computed over).  Ties are broken by (object key, query view) so the
    set is a function of the door's numbers alone.  Only `m40_ranks.json` is read here.
    """
    rows = door_rows(16)
    order = sorted(rows, key=lambda r: (r["margin"], r["key"], r["qview"]))
    hard = [{"key": r["key"], "qview": r["qview"], "door_margin": round(r["margin"], 9),
             "door_norm_margin": r["norm_margin"], "bin": r["bin"], "cls": r["cls"]}
            for r in order[:HARD_N]]
    out = {"rule": "the 16 of 48 rows with the smallest door margin at k=16 "
                   "(true door score - best impostor door score), ties by (key, qview)",
            "k": 16, "n_rows": len(rows), "n_hard": len(hard),
            "source": "Topology/results/placement/m40_ranks.json only",
            "hard": hard,
            "margin_of_17th": round(float(order[HARD_N]["margin"]), 9),
            "margin_of_16th": round(float(order[HARD_N - 1]["margin"]), 9)}
    _write("hard_rows", out)
    print(json.dumps({"n_hard": len(hard), "cut": [out["margin_of_16th"], out["margin_of_17th"]],
                      "written": "m41_hard_rows.json"}, indent=1))
    return out


# --------------------------------------------------------------------------------- analysis
def analyse() -> Dict[str, Any]:
    hard = json.load(open(os.path.join(OUTDIR, "m41_hard_rows.json")))
    hard_set = {(h["key"], h["qview"]) for h in hard["hard"]}
    out: Dict[str, Any] = {"statistic": F_NOTE, "n_rows": 48, "ks": list(KS),
                           "chance_top1_of_5": 0.2, "n_hard": len(hard_set),
                           "hard_rule": hard["rule"], "a1": {}, "a2": {}, "a3": {},
                           "b": {}, "c1": {}, "c2": {}}
    # ---- A1: which k is the 97.9 % at, and the door's own top-1 among the five, per k
    d16 = door_score_matrix(16)
    for k in KS:
        dm = door_score_matrix(k)
        same = sum(1 for r in d16 if dm[r]["rank_true_of_40"] == d16[r]["rank_true_of_40"])
        out["a1"].setdefault("rank_of_40", {})[str(k)] = {
            "top1_of_40": round(float(np.mean([v["top1_of_40"] for v in dm.values()])), 4),
            "mean_rank_of_40": round(float(np.mean([v["rank_true_of_40"] for v in dm.values()])), 3),
            "rows_same_rank_as_k16": int(same), "n": len(dm)}
        dr = door_rows(k)
        out["a1"].setdefault("among_5", {})[str(k)] = {
            "n": len(dr), "top1": round(float(np.mean([r["top1"] for r in dr])), 4),
            "door_margin_mean": round(float(np.mean([r["margin"] for r in dr])), 6),
            "rank_mean": round(float(np.mean([r["rank"] for r in dr])), 3),
            "norm_margin": round(float(np.mean([r["norm_margin"] or 0.0 for r in dr])), 4),
            "ci_top1": _boot_ci(_by_object(dr, [r["top1"] for r in dr])),
            "bins": [{"bin": list(b), "n": len([r for r in dr if r["bin"] == list(b)]),
                      "top1": round(float(np.mean([r["top1"] for r in dr
                                                   if r["bin"] == list(b)])), 4)}
                     for b in BINS if any(r["bin"] == list(b) for r in dr)]}
    # ---- A2: scorer vs door on the same five, paired, object-clustered
    for k in KS:
        dr = {(r["key"], r["qview"]): r for r in door_rows(k)}
        sr = {(r["key"], r["qview"]): r for r in scorer_rows(k)}
        keys = [q for q in dr if q in sr and "missing" not in sr[q]]
        d_t1 = np.asarray([sr[q]["top1"] - dr[q]["top1"] for q in keys])
        d_rk = np.asarray([dr[q]["rank"] - sr[q]["rank"] for q in keys])
        d_nm = np.asarray([(sr[q]["norm_margin"] or 0.0) - (dr[q]["norm_margin"] or 0.0)
                           for q in keys])
        rows_d = [dr[q] for q in keys]
        out["a2"][str(k)] = {
            "n": len(keys),
            "door": {"top1": round(float(np.mean([dr[q]["top1"] for q in keys])), 4),
                     "rank_mean": round(float(np.mean([dr[q]["rank"] for q in keys])), 3),
                     "norm_margin": round(float(np.mean([dr[q]["norm_margin"] or 0.0
                                                         for q in keys])), 4)},
            "scorer": {"top1": round(float(np.mean([sr[q]["top1"] for q in keys])), 4),
                       "rank_mean": round(float(np.mean([sr[q]["rank"] for q in keys])), 3),
                       "norm_margin": round(float(np.mean([sr[q]["norm_margin"] or 0.0
                                                           for q in keys])), 4)},
            "delta_top1_scorer_minus_door": round(float(d_t1.mean()), 4),
            "delta_top1_ci": _boot_ci(_by_object(rows_d, list(d_t1))),
            "delta_rank_door_minus_scorer": round(float(d_rk.mean()), 4),
            "delta_rank_ci": _boot_ci(_by_object(rows_d, list(d_rk))),
            "delta_norm_margin_ci": _boot_ci(_by_object(rows_d, list(d_nm)))}
    # ---- A3: the row-level 2x2, at k=16 and at every k
    for k in KS:
        dr = {(r["key"], r["qview"]): r for r in door_rows(k)}
        sr = {(r["key"], r["qview"]): r for r in scorer_rows(k)}
        table = {"door_right_scorer_wrong": [], "door_wrong_scorer_right": [],
                 "both_right": [], "both_wrong": []}
        for q, d in dr.items():
            s = sr.get(q)
            if s is None or "missing" in s:
                continue
            a, b = d["top1"] == 1.0, s["top1"] == 1.0
            cell = ("both_right" if a and b else "door_right_scorer_wrong" if a and not b
                    else "door_wrong_scorer_right" if b and not a else "both_wrong")
            table[cell].append({"key": d["key"], "qview": d["qview"], "deg": d["deg"],
                                "bin": d["bin"], "cls": d["cls"],
                                "imp_key": s["imp_key"], "imp_same_class": s["imp_same_class"],
                                "door_rank": d["rank"], "scorer_rank": s["rank"],
                                "door_norm_margin": d["norm_margin"],
                                "scorer_norm_margin": s["norm_margin"],
                                "hard": [d["key"], d["qview"]] in
                                        [[h["key"], h["qview"]] for h in hard["hard"]]})
        out["a3"][str(k)] = {c: {"n": len(v), "rows": v} for c, v in table.items()}
    # ---- B: the hard rows
    for k in KS:
        dr = {(r["key"], r["qview"]): r for r in door_rows(k)}
        sr = {(r["key"], r["qview"]): r for r in scorer_rows(k)}
        hard_rows_k = [q for q in dr if q in hard_set and q in sr and "missing" not in sr[q]]
        other = [q for q in dr if q not in hard_set and q in sr and "missing" not in sr[q]]
        def cell(qs: List[Tuple[str, str]]) -> Dict[str, Any]:
            if not qs:
                return {"n": 0}
            d_t1 = [dr[q]["top1"] for q in qs]
            s_t1 = [sr[q]["top1"] for q in qs]
            diff = np.asarray([s - d for s, d in zip(s_t1, d_t1)])
            rows_d = [dr[q] for q in qs]
            return {"n": len(qs),
                    "door_top1": round(float(np.mean(d_t1)), 4),
                    "scorer_top1": round(float(np.mean(s_t1)), 4),
                    "delta_scorer_minus_door": round(float(diff.mean()), 4),
                    "delta_ci": _boot_ci(_by_object(rows_d, list(diff))),
                    "door_rank_mean": round(float(np.mean([dr[q]["rank"] for q in qs])), 3),
                    "scorer_rank_mean": round(float(np.mean([sr[q]["rank"] for q in qs])), 3),
                    "door_norm_margin": round(float(np.mean([dr[q]["norm_margin"] or 0.0
                                                             for q in qs])), 4),
                    "scorer_norm_margin": round(float(np.mean([sr[q]["norm_margin"] or 0.0
                                                               for q in qs])), 4)}
        out["b"][str(k)] = {"hard": cell(hard_rows_k), "other": cell(other)}
    # ---- C1: per piece, does the true pair out-earn the best impostor pair?
    for k in KS:
        sr = {(r["key"], r["qview"]): r for r in scorer_rows(k)}
        qs = [q for q in sr if "missing" not in sr[q]]
        pieces = {"nodes": lambda rec: float((rec.get("places") or {}).get("node_credit", 0.0)),
                  "existing_edges": lambda rec: float((rec.get("places") or {}).get("edge_credit", 0.0)),
                  "place_to_place": lambda rec: float(((rec.get("piece") or {})
                                                       .get("SOURCE_FRAME_PLACEMENT") or {})
                                                      .get("credit", 0.0))}
        per: Dict[str, Any] = {}
        for name, fn in pieces.items():
            win = 0
            diffs = []
            for q in qs:
                t = fn(sr[q]["rec_true"])
                i = fn(sr[q]["rec_imp"])
                diffs.append(t - i)
                win += int(t > i)
            per[name] = {"n": len(qs), "true_above_impostor": int(win),
                         "share": round(win / max(1, len(qs)), 4), "chance": 0.5,
                         "mean_credit_true_minus_impostor": round(float(np.mean(diffs)), 4)}
        # the reconstructed score itself, as the composition check
        recon = []
        for q in qs:
            r = sr[q]["rec_true"]
            p = r.get("places") or {}
            nm, em, w = float(p.get("node_mass") or 0), float(p.get("edge_mass") or 0), float(p.get("w") or 0)
            denom = nm + em
            recon.append((2.0 * (float(p.get("node_credit") or 0)
                                 + w * float(p.get("edge_credit") or 0)) / denom) if denom else 0.0)
        err = max(abs(a - sr[q]["true"]) for a, q in zip(recon, qs)) if qs else 0.0
        # and the same three pieces as SCORE TERMS (per-pair denominator), which is what decides
        contrib = {}
        for name, idx_ in (("nodes", "node"), ("existing_edges", "edges"),
                           ("place_to_place", "place_to_place")):
            win = 0
            for q in qs:
                a = _score_terms(sr[q]["rec_true"])[idx_]
                b = _score_terms(sr[q]["rec_imp"])[idx_]
                win += int(a > b)
            contrib[name] = {"true_above_impostor": int(win),
                             "share": round(win / max(1, len(qs)), 4), "chance": 0.5}
        out["c1"][str(k)] = {"pieces": per, "as_score_terms": contrib, "n": len(qs),
                             "max_abs_rebuild_error": round(float(err), 12)}
    # ---- C2: on the rows the scorer loses to a SAME-CLASS impostor, which piece did it
    sr16 = {(r["key"], r["qview"]): r for r in scorer_rows(16)}
    losing = [q for q in sr16 if "missing" not in sr16[q] and sr16[q]["rank"] > 1
              and sr16[q]["imp_same_class"]]
    any_losing = [q for q in sr16 if "missing" not in sr16[q] and sr16[q]["rank"] > 1]
    _terms = _score_terms

    def break_down(qs: List[Tuple[str, str]]) -> Dict[str, Any]:
        rows = []
        for q in qs:
            r = sr16[q]
            t, i = _score_terms(r["rec_true"]), _score_terms(r["rec_imp"])
            dc = {"nodes": t["node_credit"] - i["node_credit"],
                  "existing_edges": t["edge_credit"] - i["edge_credit"],
                  "place_to_place": t["sf"] - i["sf"]}
            dt = {"nodes": t["node"] - i["node"],
                  "existing_edges": t["edges"] - i["edges"],
                  "place_to_place": t["place_to_place"] - i["place_to_place"],
                  "other_edges": t["other_edges"] - i["other_edges"]}
            worst_t = min(dt, key=lambda c: dt[c])
            rows.append({"key": r["key"], "qview": r["qview"], "cls": r["cls"],
                         "imp_key": r["imp_key"], "deg": r["deg"],
                         "credit_diff": {c: round(v, 4) for c, v in dc.items()},
                         "term_diff": {c: round(v, 6) for c, v in dt.items()},
                         "denom_true": round(t["denom"], 1), "denom_imp": round(i["denom"], 1),
                         "term_gap_total": round(t["node"] + t["edges"] - i["node"] - i["edges"], 6),
                         "largest_deficit_credit": min(dc, key=lambda c: dc[c]),
                         "largest_deficit_term": worst_t})
        tally_t: Dict[str, int] = {}
        tally_c: Dict[str, int] = {}
        for r in rows:
            tally_t[r["largest_deficit_term"]] = tally_t.get(r["largest_deficit_term"], 0) + 1
            tally_c[r["largest_deficit_credit"]] = tally_c.get(r["largest_deficit_credit"], 0) + 1
        return {"n": len(rows), "tally_largest_deficit_term": tally_t,
                "tally_largest_deficit_credit": tally_c, "rows": rows}
    out["c2"] = {"same_class": break_down(losing), "any": break_down(any_losing),
                 "n_rows_k16": len(sr16),
                 "n_losing_any": len(any_losing), "n_losing_same_class": len(losing)}
    _write("analysis", out)
    return out


def _print(out: Dict[str, Any]) -> None:
    print(json.dumps({"a1_among_5": {k: {x: v[x] for x in ("n", "top1", "rank_mean",
                                                            "norm_margin")}
                                     for k, v in out["a1"]["among_5"].items()}}, indent=1))
    print(json.dumps({"a1_of_40": out["a1"]["rank_of_40"]}, indent=1))
    for k in out["a2"]:
        a = out["a2"][k]
        print("A2 k=%-2s n=%d door %.3f/%.3f scorer %.3f/%.3f  dtop1 %+.3f %s  drank %+.3f %s"
              % (k, a["n"], a["door"]["top1"], a["door"]["rank_mean"], a["scorer"]["top1"],
                 a["scorer"]["rank_mean"], a["delta_top1_scorer_minus_door"],
                 a["delta_top1_ci"], a["delta_rank_door_minus_scorer"], a["delta_rank_ci"]))
    for k in out["a3"]:
        print("A3 k=%-2s " % k, {c: v["n"] for c, v in out["a3"][k].items()})
    for k in out["b"]:
        print("B  k=%-2s hard n=%d door %.3f scorer %.3f d %+.3f %s | other n=%d door %.3f "
              "scorer %.3f d %+.3f %s"
              % (k, out["b"][k]["hard"]["n"], out["b"][k]["hard"]["door_top1"],
                 out["b"][k]["hard"]["scorer_top1"],
                 out["b"][k]["hard"]["delta_scorer_minus_door"], out["b"][k]["hard"]["delta_ci"],
                 out["b"][k]["other"]["n"], out["b"][k]["other"]["door_top1"],
                 out["b"][k]["other"]["scorer_top1"],
                 out["b"][k]["other"]["delta_scorer_minus_door"], out["b"][k]["other"]["delta_ci"]))
    for k in out["c1"]:
        c = out["c1"][k]
        print("C1 k=%-2s n=%d rebuild_err=%.1e " % (k, c["n"], c["max_abs_rebuild_error"]),
              {p: (v["true_above_impostor"], v["share"]) for p, v in c["pieces"].items()})
    print("C2", {"n_rows": out["c2"]["n_rows_k16"], "losing_any": out["c2"]["n_losing_any"],
                 "losing_same_class": out["c2"]["n_losing_same_class"],
                 "tally_same_class_term": out["c2"]["same_class"]["tally_largest_deficit_term"],
                 "tally_same_class_credit": out["c2"]["same_class"]["tally_largest_deficit_credit"],
                 "tally_any_term": out["c2"]["any"]["tally_largest_deficit_term"]})


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.hard:
        hard_rows()
    if a.analyse:
        _print(analyse())
    if not (a.hard or a.analyse):
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
