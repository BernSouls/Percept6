"""M42: the node term charged per side, and an evaluation on objects M38-M41 never used as rows.

    python Topology/m42_eval.py --objects                     # who was used, who is new (proof)
    python Topology/m42_eval.py --part1 --shard 0/2           # rebuild the M40 k=16 records (8 rows)
    python Topology/m42_eval.py --gallery --shard 0/2         # the pool's cells (16 fresh x 16 views)
    python Topology/m42_eval.py --queries --shard 0/2          # the new rows' query cells
    python Topology/m42_eval.py --ranks                        # the door's retrieval on the pool
    python Topology/m42_eval.py --plan                         # the exact pair set
    python Topology/m42_eval.py --pairs --shard 0/2            # resumable, per-pair memo
    python Topology/m42_eval.py --analyse                      # bars, intervals, per-piece table

THE ONE THING THIS RUN CHANGES is `PLACEMENT_NODE_PER_SIDE` (M42 / 2a).  It is OFF everywhere in
`parameters`; the harness switches it on for one reading and off for the next, per pair, and the
record (M42 / 2b) carries both arms so nothing is ever scored twice for them.

EVERY RULE BELOW IS WRITTEN BEFORE A PAIR IS SCORED.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from Topology import m38_views as M38                                      # noqa: E402
from Topology import m40_eval as E40                                       # noqa: E402
from matching import placement_views as V                                  # noqa: E402

OUTDIR = os.path.join(ROOT, "Topology", "results", "placement")
CACHE = os.path.join(ROOT, ".cache", "placement_m42")
KS: Tuple[int, ...] = (8, 16)
QUERIES: Tuple[str, ...] = ("090-022", "066-153")      # 22.0 deg and 29.7 deg from the nearest
                                                       # stored view at k=16 (M40's distance table)
N_IMPOSTORS = 4
SEED = 20261118
N_BOOT = 10000
BINS: Tuple[Tuple[float, float], ...] = ((0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 181))
F_NOTE = ("M35 statistic (top-1 among the candidate set; the normalised margin "
          "(true - best impostor)/true) applied to this mission's population: an M35 number plus "
          "the population-identity offset")


def _write(name: str, obj: Any) -> str:
    os.makedirs(OUTDIR, exist_ok=True)
    fp = os.path.join(OUTDIR, "m42_%s.json" % name)
    with open(fp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
    return fp


def _path(obj: Dict[str, Any], view: str) -> str:
    from Topology import m26_records as REC
    return REC.path_of(obj, view)


# ------------------------------------------------------------------------------- who is new
def objects_report() -> Dict[str, Any]:
    """Every object M38-M41 touched, and the objects this mission's rows use.

    M38-M41's rows and candidate pools were `m38_views.held_out()` = DEV + FRESH (40 objects) and
    their rows were `eval_objects()` (one per class, min key).  So EVERY held-out object appeared
    as a candidate in M38-M41; the only objects never touched by them are FIT -- and the door was
    FITTED on FIT, which would give it a home advantage.  This mission therefore takes the FRESH
    half as its ROWS: no FRESH object was ever a ROW in M38-M41 (their rows are listed below), and
    the door was never fitted on FRESH.  The candidate pool stays the 16 FRESH objects, so a row's
    four impostors are the door's top four among the other fifteen.
    """
    dev = [str(o["key"]) for o in M38.M23.split_objects("DEV")]
    fresh = [str(o["key"]) for o in M38.M23.split_objects("FRESH")]
    fit = [str(o["key"]) for o in M38.M23.split_objects("FIT")]
    rows_m38_m41 = [str(o["key"]) for o in M38.eval_objects()]
    out = {"splits": {"FIT": len(fit), "DEV": len(dev), "FRESH": len(fresh)},
           "rows_used_by_M38_M39_M40_M41": rows_m38_m41,
           "fresh_rows_used_before": sorted(set(fresh) & set(rows_m38_m41)),
           "new_rows": [str(o["key"]) for o in rows()],
           "candidate_pool": sorted(fresh),
           "why": "FRESH objects were never rows in M38-M41 (intersection above is empty) and the "
                  "door was fitted on FIT, not on them; FIT is excluded because the door is fitted "
                  "on it, DEV because four of its objects were M38-M41 rows.",
           "n_queries_per_row": len(QUERIES), "ks": list(KS), "chance_top1": 1.0 / (N_IMPOSTORS + 1)}
    _write("objects", out)
    print(json.dumps({k: out[k] for k in ("splits", "rows_used_by_M38_M39_M40_M41",
                                         "fresh_rows_used_before", "new_rows")}, indent=1))
    return out


def fresh() -> List[Dict[str, Any]]:
    """The candidate POOL: all sixteen FRESH objects."""
    return M38.M23.split_objects("FRESH")


def rows() -> List[Dict[str, Any]]:
    """The ROWS: the twelve FRESH objects no M38-M41 row ever used.

    Four FRESH objects (car/2, cow/1, cup/3, horse/1) WERE M38-M41 rows -- `eval_objects()` picks
    them -- so they stay in the pool as impostors and are excluded from the rows.  The twelve that
    remain cover all eight classes (apple 2, car 1, cow 1, cup 1, dog 2, horse 1, pear 2, tomato 2).
    """
    used = {str(o["key"]) for o in M38.eval_objects()}
    return [o for o in fresh() if str(o["key"]) not in used]


def _flags_base() -> None:
    """Every M39/M40/M41 switch OFF: this mission reads the places arm and the node rule only."""
    import parameters as P
    for flag in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING",
                 "PLACEMENT_DENSE_CONTENT_MATCH", "PLACEMENT_BAG_BSTAR_EDGES",
                 "PLACEMENT_SHAPE_SPANS", "PLACEMENT_NODE_PER_SIDE", "PLACEMENT_SCORER_RECORD"):
        setattr(P, flag, False)


def _matcher() -> float:
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    w = float(shipped_weight())
    for k, v in FE.matcher_flags(w).items():
        setattr(P, k, v)
    return w


def cells(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    """The door's cells for the FRESH pool: `placement_joined.build_cells`, places population.

    The door reads a record's M32 enrichment and its colour content, so the cells are built the way
    M40 built them (content `colour_rings`, dense layer OFF) into M40's own per-cell cache -- the
    door's descriptor is then the same function of the same fields it was in M40.
    """
    from matching import placement_joined as JN
    _flags_base()
    _matcher()
    views = E40.stored_views(16)
    held = {str(o["key"]): o for o in fresh()}
    jobs = [(k, v, _path(held[k], v)) for k in sorted(held) for v in views]
    jobs += [(k, q, _path(held[k], q)) for k in sorted(held) for q in QUERIES]
    i, n = shard
    if n > 1:
        jobs = [j for jj, j in enumerate(jobs) if jj % n == i]
    t0 = time.time()
    info = JN.build_cells(jobs, "/tmp/m42_cells_%d.npz" % i, views_labels=list(views) + list(QUERIES),
                          content="colour_rings", cache_dir=E40.CELL_CACHE,
                          progress=os.path.join(CACHE, "cprogress_%d.json" % i))
    info["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(info, indent=1), flush=True)
    return info


# ------------------------------------------------------------------------------ one pair
SCORE_STATS: Dict[str, int] = {"pairs": 0, "refusals": 0}


def score_pair(qp: str, rp: str, fast: bool = False) -> Dict[str, Any]:
    """ONE alignment, THREE readings: shipped, per-side, and the record's pieces.

    The per-side reading is not a second alignment: `PLACEMENT_NODE_PER_SIDE` is switched on for a
    second call on the SAME cell pair (the cells are cached, the alignment is deterministic), and
    the record's `score_shipped` is cross-checked against the shipped call so a mismatch is a
    refusal rather than a silent number.
    """
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    _flags_base()
    w = _matcher()
    t0 = time.time()
    qi, qg, _ = FE.cell(qp, "core")
    ri, rg, _ = FE.cell(rp, "core")
    t_cells = time.time() - t0
    qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
    rj = getattr(PJ.places_only(rg.subgraph), "pre_join", None) or rg.subgraph
    if fast:
        # ONE alignment for both arms: the record carries `score_shipped` (the flag's off-branch is
        # not entered) and `score_per_side`.  The two-call cross-check is what the EVALUATION does;
        # this path is for the Part 1 diagnosis, where the record is the datum.
        P.PLACEMENT_NODE_PER_SIDE = True
        P.PLACEMENT_SCORER_RECORD = True
        try:
            t0 = time.time()
            c = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                          qg.sigs, rg.sigs, placement_images=(qi, ri))
            t_on = time.time() - t0
        finally:
            P.PLACEMENT_NODE_PER_SIDE = False
            P.PLACEMENT_SCORER_RECORD = False
        rec = c.scorer_record
        if rec is None:
            SCORE_STATS["refusals"] += 1
            raise RuntimeError("no scorer record: the flag did not reach the scorer")
        SCORE_STATS["pairs"] += 1
        return {"shipped": float(rec["score_shipped"]), "per_side": float(rec["score_per_side"]),
                "record": dict(rec),
                "seconds": {"cells": round(t_cells, 2), "shipped": round(t_on, 2), "per_side": 0.0}}
    t0 = time.time()
    c_off = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                      qg.sigs, rg.sigs, placement_images=(qi, ri))
    t_off = time.time() - t0
    P.PLACEMENT_NODE_PER_SIDE = True
    P.PLACEMENT_SCORER_RECORD = True
    try:
        t0 = time.time()
        c_on = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                         qg.sigs, rg.sigs, placement_images=(qi, ri))
        t_on = time.time() - t0
    finally:
        P.PLACEMENT_NODE_PER_SIDE = False
        P.PLACEMENT_SCORER_RECORD = False
    rec = c_on.scorer_record
    if rec is None:
        raise RuntimeError("no scorer record: the flag did not reach the scorer")
    SCORE_STATS["pairs"] += 1
    if abs(float(rec["score_shipped"]) - float(c_off.score_shipped)) > 0.0:
        SCORE_STATS["refusals"] += 1
        raise RuntimeError("shipped score moved when the flag was on: %.12f vs %.12f"
                           % (rec["score_shipped"], float(c_off.score_shipped)))
    return {"shipped": float(c_off.score_shipped), "per_side": float(c_on.score_shipped),
            "record": {k: (float(v) if isinstance(v, (int, float)) else v)
                       for k, v in rec.items()},
            "seconds": {"cells": round(t_cells, 2), "shipped": round(t_off, 2),
                        "per_side": round(t_on, 2)}}


def _pair_key(qp: str, rp: str) -> str:
    return "%s||%s" % (qp, rp)


# ---------------------------------------------------------------------------- Part 1 (read-only)
def part1(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    """Rebuild the M40 k=16 records for the 8 rows, then measure the place-count dependence.

    READ-ONLY IN THE SENSE THAT MATTERS: no new configuration is evaluated, no flag is changed for
    the measurement, and the pair set is exactly M40's (`m40_plan.json`, k=16, one stored view per
    (row, candidate)).  The sandbox lost `.cache` between M41 and this mission, so the credit
    records M41 read are rebuilt here from the same plan with the same code -- and `node_mass_a/b`
    (which M40's record did NOT carry) is what Part 1b needs.
    """
    pl = json.load(open(os.path.join(OUTDIR, "m40_plan.json")))
    held = {str(o["key"]): o for o in E40.held_out()}
    i, n = shard
    os.makedirs(CACHE, exist_ok=True)
    store = os.path.join(CACHE, "part1_%d.json" % i if n > 1 else "part1.json")
    memo: Dict[str, Any] = json.load(open(store)) if os.path.exists(store) else {}
    todo = []
    for j, row in enumerate(pl["rows"]):
        if n > 1 and j % n != i:
            continue
        chosen = row["per_k"]["16"]["views"]
        qp = _path(held[row["key"]], row["qview"])
        for ck in [row["key"]] + list(row["impostors"]):
            rp = _path(held[ck], chosen[ck])
            if _pair_key(qp, rp) not in memo:
                todo.append((row["key"], row["qview"], ck, qp, rp))
    print(json.dumps({"part1_this_shard": len(todo), "already": len(memo)}), flush=True)
    for j, (key, qv, ck, qp, rp) in enumerate(todo):
        memo[_pair_key(qp, rp)] = score_pair(qp, rp, fast=True)
        json.dump(memo, open(store, "w"))
        if j % 10 == 0:
            print(json.dumps({"done": j + 1, "of": len(todo)}), flush=True)
    return {"n": len(memo)}


# ----------------------------------------------------------------------------- Part 4 cells
def gallery(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    from matching import placement_frontend as FE
    _flags_base()
    _matcher()
    views = E40.stored_views(16)
    i, n = shard
    objs = fresh()
    jobs = [(str(o["key"]), v, _path(o, v)) for o in objs for v in views if
            (objs.index(o) * len(views) + views.index(v)) % n == i]
    t0 = time.time()
    for j, (key, v, p) in enumerate(jobs):
        FE.cell(p, "core")
        if (j + 1) % 10 == 0:
            print(json.dumps({"gallery_done": j + 1, "of": len(jobs),
                              "s": round(time.time() - t0, 1)}), flush=True)
    print(json.dumps({"gallery_shard_done": len(jobs), "s": round(time.time() - t0, 1)}), flush=True)
    return {"n": len(jobs)}


def queries(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    from matching import placement_frontend as FE
    _flags_base()
    _matcher()
    i, n = shard
    objs = rows()
    jobs = [(str(o["key"]), q, _path(o, q)) for o in objs for q in QUERIES
            if (objs.index(o) * len(QUERIES) + QUERIES.index(q)) % n == i]
    for key, q, p in jobs:
        FE.cell(p, "core")
        print(json.dumps({"query_cell": key, "view": q}), flush=True)
    return {"n": len(jobs)}


def ranks() -> Dict[str, Any]:
    """The door's retrieval over the FRESH pool: its best stored view per object, per query row."""
    import parameters as P
    from matching import placement_bag as BAG
    _flags_base()
    _matcher()
    views = E40.stored_views(16)
    objs = fresh()
    keys = [str(o["key"]) for o in objs]
    held = {str(o["key"]): o for o in objs}
    edges = BAG.load_edges()
    pop = "places"
    from matching import placement_frontend as FE
    gf = {(k, v): BAG.describe(E40.cell_record(k, v), edges, population=pop)
          for k in keys for v in views}
    qf = {(k, q): BAG.describe(E40.cell_record(k, q), edges, population=pop)
          for k in keys for q in QUERIES}
    flat = [gf[(k, v)] for k in keys for v in views]
    out: Dict[str, Any] = {"n_objects": len(keys), "n_views": len(views), "n_impostors": N_IMPOSTORS,
                           "queries": list(QUERIES), "rows": {}, "per_view": {}}
    for k in keys:
        for q in QUERIES:
            m = BAG.door_per_view(qf[(k, q)], flat, len(keys), len(views))
            obj_scores = m.max(axis=1)
            order = [keys[int(j)] for j in np.argsort(-np.asarray(obj_scores), kind="stable")]
            out["rows"]["%s|%s" % (k, q)] = {
                "ranking": order, "rank_true": int(order.index(k)),
                "impostors": [x for x in order if x != k][:N_IMPOSTORS],
                "best_view": {keys[j]: views[int(np.argmax(m[j]))] for j in range(len(keys))}}
            out["per_view"]["%s|%s" % (k, q)] = {
                keys[j]: [round(float(x), 9) for x in m[j]] for j in range(len(keys))}
    _write("ranks", out)
    ranks_of_true = [v["rank_true"] for v in out["rows"].values()]
    print(json.dumps({"rows": len(out["rows"]), "true_rank0": sum(1 for r in ranks_of_true if r == 0),
                      "n": len(ranks_of_true)}), flush=True)
    return out


def plan() -> Dict[str, Any]:
    rk = json.load(open(os.path.join(OUTDIR, "m42_ranks.json")))
    held = {str(o["key"]): o for o in fresh()}
    need: Dict[str, Any] = {}
    rowlist = []
    for key in [str(o["key"]) for o in rows()]:
        for q in QUERIES:
            r0 = rk["rows"]["%s|%s" % (key, q)]
            cands = [key] + list(r0["impostors"])
            row = {"key": key, "qview": q, "candidates": cands,
                   "impostors": list(r0["impostors"]), "rank_true_retrieval": int(r0["rank_true"]),
                   "per_k": {}}
            for k in KS:
                views = E40.stored_views(k)
                idx = [E40.stored_views(16).index(v) for v in views]
                chosen = {}
                for ck in cands:
                    sc = rk["per_view"]["%s|%s" % (key, q)][ck]
                    j = int(np.argmax([sc[i] for i in idx]))
                    chosen[ck] = views[j]
                    need[_pair_key(_path(held[key], q), _path(held[ck], chosen[ck]))] = 1
                row["per_k"][str(k)] = {"views": chosen,
                                        "deg": round(float(V.angle_to_nearest(q, views)), 2)}
            rowlist.append(row)
    out = {"n_rows": len(rowlist), "n_pairs": len(need), "ks": list(KS), "queries": list(QUERIES),
           "pairs": list(need), "rows": rowlist}
    _write("plan", out)
    print(json.dumps({k: out[k] for k in ("n_rows", "n_pairs")}), flush=True)
    return out


def pairs(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    pl = json.load(open(os.path.join(OUTDIR, "m42_plan.json")))
    i, n = shard
    os.makedirs(CACHE, exist_ok=True)
    store = os.path.join(CACHE, "pairs_%d.json" % i if n > 1 else "pairs.json")
    memo: Dict[str, Any] = json.load(open(store)) if os.path.exists(store) else {}
    todo = [p for j, p in enumerate(pl["pairs"]) if (n == 1 or j % n == i) and p not in memo]
    print(json.dumps({"pairs_in_plan": pl["n_pairs"], "already": len(memo),
                      "todo_this_shard": len(todo)}), flush=True)
    t0 = time.time()
    path_of = {}
    held = {str(o["key"]): o for o in fresh()}
    for key in held:
        for v in E40.stored_views(16):
            path_of[_path(held[key], v)] = (key, v)
        for q in QUERIES:
            path_of[_path(held[key], q)] = (key, q)
    for j, pk in enumerate(todo):
        qp, rp = pk.split("||")
        memo[pk] = score_pair(qp, rp)
        json.dump(memo, open(store, "w"))
        if j % 5 == 0:
            print(json.dumps({"done": j + 1, "of": len(todo), "memo": len(memo),
                              "s": round(time.time() - t0, 1),
                              "shipped": round(memo[pk]["shipped"], 6),
                              "per_side": round(memo[pk]["per_side"], 6)}), flush=True)
    print(json.dumps({"shard_done": len(memo), "of_plan": pl["n_pairs"]}), flush=True)
    return {"n": len(memo)}


# --------------------------------------------------------------------------------- analysis
def _boot_ci(v: np.ndarray, seed: int = SEED, n: int = N_BOOT) -> List[Optional[float]]:
    if v.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n, v.size))
    means = v[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 6), round(float(np.percentile(means, 97.5)), 6)]


def _by_object(rows: Sequence[Dict[str, Any]], vals: Sequence[float]) -> np.ndarray:
    keys = sorted({r["key"] for r in rows})
    return np.asarray([np.mean([v for r, v in zip(rows, vals) if r["key"] == k]) for k in keys])


def _spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(np.asarray(x, dtype=float)))
    ry = np.argsort(np.argsort(np.asarray(y, dtype=float)))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    return round(float((rx * ry).sum() / den), 4) if den else None


def part1_analyse() -> Dict[str, Any]:
    """Part 1: how much does a candidate's own place count decide its node term and its rank?"""
    memo: Dict[str, Any] = {}
    for name in ("part1.json", "part1_0.json", "part1_1.json"):
        fp = os.path.join(CACHE, name)
        if os.path.exists(fp):
            memo.update(json.load(open(fp)))
    pl = json.load(open(os.path.join(OUTDIR, "m40_plan.json")))
    held = {str(o["key"]): o for o in E40.held_out()}
    rows: List[Dict[str, Any]] = []
    for row in pl["rows"]:
        chosen = row["per_k"]["16"]["views"]
        qp = _path(held[row["key"]], row["qview"])
        cands = []
        for ck in [row["key"]] + list(row["impostors"]):
            got = memo.get(_pair_key(qp, _path(held[ck], chosen[ck])))
            if got is None:
                break
            r = got["record"]
            cands.append({"key": ck, "is_true": ck == row["key"],
                          "size_a": r["node_mass_a"], "size_b": r["node_mass_b"],
                          "node_credit": r["node_credit"],
                          "term_shipped": r["node_term_harmonic"],
                          "term_per_side": r["node_term_min"],
                          "score_shipped": got["shipped"], "score_per_side": got["per_side"]})
        if len(cands) != 5:
            continue
        for keyname in ("term_shipped", "term_per_side", "score_shipped"):
            order = sorted(cands, key=lambda c: (-c[keyname], c["key"]))
            for j, c in enumerate(order):
                c["rank_" + keyname] = j + 1
        rows.append({"key": row["key"], "qview": row["qview"], "candidates": cands})
    out: Dict[str, Any] = {"statistic": F_NOTE, "n_rows": len(rows), "n_candidates": 5,
                           "n_pairs_available": len(memo), "1a": {}, "1b": {}}
    obs = [(c, r) for r in rows for c in r["candidates"]]
    for label, sel in (("true", [o for o in obs if o[0]["is_true"]]),
                       ("impostor", [o for o in obs if not o[0]["is_true"]]),
                       ("all", obs)):
        if not sel:
            continue
        size_b = [c["size_b"] for c, _ in sel]
        out["1a"][label] = {
            "n": len(sel),
            "size_b_mean": round(float(np.mean(size_b)), 1),
            "size_b_min": int(min(size_b)), "size_b_max": int(max(size_b)),
            "rho_sizeb_vs_node_term_rank": _spearman(size_b, [c["rank_term_shipped"] for c, _ in sel]),
            "rho_sizeb_vs_final_rank": _spearman(size_b, [c["rank_score_shipped"] for c, _ in sel]),
            "rho_node_credit_vs_sizeb": _spearman([c["node_credit"] for c, _ in sel], size_b),
            "mean_node_term_rank": round(float(np.mean([c["rank_term_shipped"] for c, _ in sel])), 3)}
    # 1b: the per-side rule, applied offline to the SAME records
    flips = 0
    for r in rows:
        a = max(r["candidates"], key=lambda c: c["term_shipped"])["key"]
        b = max(r["candidates"], key=lambda c: c["term_per_side"])["key"]
        flips += int(a != b)
    best_size = [(max(r["candidates"], key=lambda c: c["term_shipped"]),
                  max(r["candidates"], key=lambda c: c["term_per_side"])) for r in rows]
    out["1b"] = {
        "note": "the per-side term is derivable from the record's |A|, |B| and credit; M40's record "
                "did NOT carry |A| and |B| separately, so on M40's stored data the per-side arm was "
                "NOT recoverable -- it is recovered here from a re-score of the same 240 "
                "candidate-pairs (the sandbox lost .cache between M41 and M42).",
        "rows_where_the_two_rules_pick_a_different_best_candidate": int(flips),
        "n_rows": len(rows),
        "term_per_side_over_term_shipped_mean": round(float(np.mean(
            [c["term_per_side"] / c["term_shipped"] for c, _ in obs if c["term_shipped"]])), 4),
        "size_dependence_left": {
            "rho_sizeb_vs_per_side_term_rank": _spearman(
                [c["size_b"] for c, _ in obs], [c["rank_term_per_side"] for c, _ in obs]),
            "rho_sizeb_vs_shipped_term_rank": _spearman(
                [c["size_b"] for c, _ in obs], [c["rank_term_shipped"] for c, _ in obs])},
        "best_candidate_changed_true_to_impostor": sum(
            1 for a, b in best_size if b["is_true"] and not a["is_true"]),
        "best_candidate_changed_impostor_to_true": sum(
            1 for a, b in best_size if a["is_true"] and not b["is_true"])}
    _write("part1_analysis", out)
    return out


def analyse() -> Dict[str, Any]:
    pl = json.load(open(os.path.join(OUTDIR, "m42_plan.json")))
    rk = json.load(open(os.path.join(OUTDIR, "m42_ranks.json")))
    memo: Dict[str, Any] = {}
    for name in ("pairs.json", "pairs_0.json", "pairs_1.json"):
        fp = os.path.join(CACHE, name)
        if os.path.exists(fp):
            memo.update(json.load(open(fp)))
    held = {str(o["key"]): o for o in fresh()}
    rows_out: List[Dict[str, Any]] = []
    for row in pl["rows"]:
        key, qv = row["key"], row["qview"]
        qp = _path(held[key], qv)
        entry: Dict[str, Any] = {"key": key, "qview": qv, "class": key.split("/")[0],
                                 "rank_true_retrieval": row["rank_true_retrieval"], "per_k": {}}
        pv = rk["per_view"]["%s|%s" % (key, qv)]
        for k in KS:
            views = E40.stored_views(k)
            idx = [E40.stored_views(16).index(v) for v in views]
            door = {c: float(max(pv[c][i] for i in idx)) for c in row["candidates"]}
            chosen = row["per_k"][str(k)]["views"]
            sc, ps = {}, {}
            recs = {}
            for c in row["candidates"]:
                got = memo.get(_pair_key(qp, _path(held[c], chosen[c])))
                if got is None:
                    sc = None
                    break
                sc[c] = float(got["shipped"])
                ps[c] = float(got["per_side"])
                recs[c] = got["record"]
            if sc is None:
                entry["per_k"][str(k)] = {"missing": True}
                continue
            arm_scores = {"door": door, "shipped": sc, "per_side": ps}
            arms = {}
            for arm, sco in arm_scores.items():
                imp_key, imp_val = max(((c, sco[c]) for c in row["impostors"]),
                                       key=lambda t: (t[1], t[0]))
                rank = 1 + sum(1 for c in row["impostors"] if sco[c] > sco[row["key"]])
                bt = sco[row["key"]]
                arms[arm] = {"top1": 1.0 if rank == 1 else 0.0, "rank": int(rank),
                             "margin": bt - imp_val,
                             "norm_margin": ((bt - imp_val) / bt) if bt > 0 else None,
                             "imp_key": imp_key}
            entry["per_k"][str(k)] = {"deg": row["per_k"][str(k)]["deg"], "views": chosen,
                                      "arms": arms, "rec_true": recs[row["key"]],
                                      "rec_imp": recs[arms["door"]["imp_key"]]}
        rows_out.append(entry)
    out: Dict[str, Any] = {"statistic": F_NOTE, "n_rows": len(rows_out), "ks": list(KS),
                           "arms": ["door", "shipped", "per_side"], "chance_top1": 0.2,
                           "n_pairs": len(memo), "new_rows": [str(o["key"]) for o in rows()],
                           "pool": [str(o["key"]) for o in fresh()],
                           "queries": list(QUERIES), "e1": {}, "e4": {}, "bars": {}, "pieces": {},
                           "refusals": 0}
    keys = sorted({r["key"] for r in rows_out})
    # the hard rows, by the door's own margin at k=16 (1/3 of the rows), rule fixed here
    d16 = [(r, r["per_k"]["16"]["arms"]["door"]["margin"]) for r in rows_out
           if "arms" in r["per_k"].get("16", {})]
    d16.sort(key=lambda t: (t[1], t[0]["key"], t[0]["qview"]))
    n_hard = max(1, len(d16) // 3)
    hard = {(r["key"], r["qview"]) for r, _ in d16[:n_hard]}
    out["hard_rule"] = {"n_hard": n_hard, "of": len(d16),
                        "rule": "the rows with the smallest DOOR margin at k=16 (true door score - "
                                "best impostor door score), one third of the rows, ties by "
                                "(key, qview); fixed before any scorer number was read",
                        "rows": sorted(["%s|%s" % h for h in hard])}
    for k in KS:
        kk = str(k)
        for arm in ("door", "shipped", "per_side"):
            sel = [(r["per_k"][kk]["arms"][arm], float(r["per_k"][kk]["deg"])) for r in rows_out
                   if "arms" in r["per_k"].get(kk, {})]
            t1 = np.asarray([a["top1"] for a, _ in sel])
            nm = np.asarray([(a["norm_margin"] or 0.0) for a, _ in sel])
            rows_arm = [r for r in rows_out if "arms" in r["per_k"].get(kk, {})]
            out["e1"].setdefault(kk, {})[arm] = {
                "n": int(t1.size), "top1": round(float(t1.mean()), 4), "ci_top1": _boot_ci(
                    _by_object(rows_arm, [r["per_k"][kk]["arms"][arm]["top1"] for r in rows_arm])),
                "rank_mean": round(float(np.mean([a["rank"] for a, _ in sel])), 3),
                "norm_margin": round(float(nm.mean()), 4),
                "ci_norm_margin": _boot_ci(_by_object(
                    rows_arm, [(r["per_k"][kk]["arms"][arm]["norm_margin"] or 0.0)
                               for r in rows_arm])),
                "bins": [{"bin": list(b), "n": len([1 for a, dg in sel if b[0] <= dg < b[1]]),
                          "top1": (round(float(np.mean([a["top1"] for a, dg in sel
                                                        if b[0] <= dg < b[1]])), 4)
                                   if any(b[0] <= dg < b[1] for _, dg in sel) else None)}
                         for b in BINS if any(b[0] <= dg < b[1] for _, dg in sel)]}
        # paired intervals: EVERY arm against places-only (`shipped`), and per-side against the door
        for arm, other in (("per_side", "shipped"), ("door", "shipped"), ("per_side", "door")):
            sel = [r for r in rows_out if "arms" in r["per_k"].get(kk, {})]
            d_t1 = np.asarray([r["per_k"][kk]["arms"][arm]["top1"]
                               - r["per_k"][kk]["arms"][other]["top1"] for r in sel])
            d_nm = np.asarray([(r["per_k"][kk]["arms"][arm]["norm_margin"] or 0.0)
                               - (r["per_k"][kk]["arms"][other]["norm_margin"] or 0.0)
                               for r in sel])
            out["e1"][kk][arm + "_minus_" + other] = {
                "n": int(d_t1.size), "delta_top1": round(float(d_t1.mean()), 4),
                "ci_top1": _boot_ci(_by_object(sel, list(d_t1))),
                "delta_norm_margin": round(float(d_nm.mean()), 6),
                "ci_norm_margin": _boot_ci(_by_object(sel, list(d_nm)))}
        # the bars
        diff_door = out["e1"][kk]["per_side_minus_door"]
        lo, hi = diff_door["ci_top1"]
        out["bars"][kk] = {
            "bar_i_interval_includes_0_or_positive": bool(lo is not None and lo <= 0.0),
            "delta_top1": diff_door["delta_top1"], "ci_top1": diff_door["ci_top1"],
            "n": diff_door["n"]}
        hard_rows = [r for r in rows_out if (r["key"], r["qview"]) in hard
                     and "arms" in r["per_k"].get(kk, {})]
        other_rows = [r for r in rows_out if (r["key"], r["qview"]) not in hard
                      and "arms" in r["per_k"].get(kk, {})]
        def cell(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not rs:
                return {"n": 0}
            d = np.asarray([r["per_k"][kk]["arms"]["per_side"]["top1"]
                            - r["per_k"][kk]["arms"]["door"]["top1"] for r in rs])
            return {"n": len(rs), "door_top1": round(float(np.mean(
                [r["per_k"][kk]["arms"]["door"]["top1"] for r in rs])), 4),
                "per_side_top1": round(float(np.mean(
                    [r["per_k"][kk]["arms"]["per_side"]["top1"] for r in rs])), 4),
                "delta": round(float(d.mean()), 4), "ci": _boot_ci(_by_object(rs, list(d)))}
        out["bars"][kk].update({"hard": cell(hard_rows), "other": cell(other_rows),
                                "bar_ii_point_estimate_not_negative":
                                    bool(cell(hard_rows)["n"] and cell(hard_rows)["delta"] >= 0.0)})
        # E4 / per-piece table
        rk_true = np.asarray([r["rank_true_retrieval"] for r in rows_out])
        out["e4"][kk] = {"n": int(rk_true.size),
                         "true_rank0_share": round(float((rk_true == 0).mean()), 4),
                         "max_rank": int(rk_true.max())}
        pieces = {"nodes": "node_credit", "existing_edges": "edge_credit"}
        sel = [r for r in rows_out if "arms" in r["per_k"].get(kk, {})]
        tbl: Dict[str, Any] = {}
        for arm in ("shipped", "per_side"):
            per: Dict[str, Any] = {}
            for name, fld in pieces.items():
                win = sum(1 for r in sel if r["per_k"][kk]["rec_true"][fld]
                          > r["per_k"][kk]["rec_imp"][fld])
                per[name] = {"n": len(sel), "true_above": int(win),
                             "share": round(win / max(1, len(sel)), 4), "chance": 0.5,
                             "mean_true": round(float(np.mean(
                                 [r["per_k"][kk]["rec_true"][fld] for r in sel])), 3),
                             "mean_imp": round(float(np.mean(
                                 [r["per_k"][kk]["rec_imp"][fld] for r in sel])), 3)}
            per["node_term_min"] = {
                "n": len(sel),
                "true_above": int(sum(1 for r in sel
                                      if r["per_k"][kk]["rec_true"]["node_term_min"]
                                      > r["per_k"][kk]["rec_imp"]["node_term_min"])),
                "mean_true": round(float(np.mean(
                    [r["per_k"][kk]["rec_true"]["node_term_min"] for r in sel])), 4),
                "mean_imp": round(float(np.mean(
                    [r["per_k"][kk]["rec_imp"]["node_term_min"] for r in sel])), 4)}
            per["node_term_min"]["share"] = round(
                per["node_term_min"]["true_above"] / max(1, len(sel)), 4)
            per["sizes"] = {"mean_size_a": round(float(np.mean(
                [r["per_k"][kk]["rec_true"]["node_mass_a"] for r in sel])), 1),
                "mean_size_b_true": round(float(np.mean(
                    [r["per_k"][kk]["rec_true"]["node_mass_b"] for r in sel])), 1),
                "mean_size_b_imp": round(float(np.mean(
                    [r["per_k"][kk]["rec_imp"]["node_mass_b"] for r in sel])), 1)}
            tbl[arm] = per
        out["pieces"][kk] = tbl
    out["refusals"] = int(SCORE_STATS.get("refusals", 0))
    out["pairs_scored"] = int(SCORE_STATS.get("pairs", 0))
    _write("analysis", out)
    return out


def _print_analysis(out: Dict[str, Any]) -> None:
    for k in out["e1"]:
        for arm in ("door", "shipped", "per_side"):
            e = out["e1"][k][arm]
            print("k=%-2s %-8s n=%d top1 %.3f %s rank %.3f nm %+.4f %s"
                  % (k, arm, e["n"], e["top1"], e["ci_top1"], e["rank_mean"], e["norm_margin"],
                     e["ci_norm_margin"]))
        for arm, other in (("per_side", "shipped"), ("door", "shipped"), ("per_side", "door")):
            d = out["e1"][k][arm + "_minus_" + other]
            print("   %-8s - %-7s dtop1 %+.4f %s  dnm %+.5f %s"
                  % (arm, other, d["delta_top1"], d["ci_top1"], d["delta_norm_margin"],
                     d["ci_norm_margin"]))
        b = out["bars"][k]
        print("   BAR i (k=%s): includes 0 or positive = %s | hard n=%d delta %+.4f %s (%s)"
              % (k, b["bar_i_interval_includes_0_or_positive"], b["hard"]["n"], b["hard"]["delta"],
                 b["hard"]["ci"], b["bar_ii_point_estimate_not_negative"]))
    print("refusals", out["refusals"], "pairs_scored", out["pairs_scored"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in ("objects", "cells", "part1", "gallery", "queries", "ranks", "plan", "pairs", "analyse",
              "part1-analyse"):
        ap.add_argument("--" + f, action="store_true")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    i, n = (int(x) for x in a.shard.split("/"))
    if a.objects:
        objects_report()
    if a.cells:
        cells((i, n))
    if a.gallery:
        gallery((i, n))
    if a.queries:
        queries((i, n))
    if a.part1:
        part1((i, n))
    if a.ranks:
        ranks()
    if a.plan:
        plan()
    if a.pairs:
        pairs((i, n))
    if a.part1_analyse:
        d = part1_analyse()
        print(json.dumps(d["1a"], indent=1))
        print(json.dumps(d["1b"], indent=1))
    if a.analyse:
        _print_analysis(analyse())
