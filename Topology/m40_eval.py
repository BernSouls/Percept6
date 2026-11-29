"""M40: the near-view regime, denser stored views, and THREE arms from one alignment.

    python Topology/m40_eval.py --cells   [--shard i --shards n]   # 40 held-out x 16 stored views
    python Topology/m40_eval.py --ranks                           # the door's retrieval stage
    python Topology/m40_eval.py --pairs   [--shard i --shards n]   # resumable, progress file
    python Topology/m40_eval.py --analyse                         # E1..E5 from the stored pairs

EVERY RULE BELOW WAS WRITTEN DOWN BEFORE A PAIR WAS SCORED.

THE STORED VIEWS (3b).  `matching.placement_views.ladder(k)`: k stored views per object, the first
pinned at 000-000, each further view the one farthest from those already stored (score-free, a
function of the grid alone, and nested: ladder(2) < ladder(4) < ladder(8) < ladder(16)).  k = 16 is
"many more of the dataset's views": sixteen of the grid's forty-one, twice the eight M39 stored.
The query view is HELD OUT of every stored set -- it is never a member of ladder(k) for any k the
run uses, so no row can answer a query with its own image.

THE QUERIES (six, identical for every object, chosen on the view grid and nothing else).  They are
chosen so the distance from the query to its NEAREST stored view spans the grid's whole range as k
grows -- the table is printed by `--distances`:

    view       k=2    k=4    k=8    k=16
    090-022    22.0   22.0   22.0   22.0
    090-112    90.0   22.0   22.0   22.0
    066-153    66.0   35.5   30.3   29.7
    066-243    66.0   65.5   35.5   29.7
    035-315    35.0   35.0   30.0   30.0
    068-270    68.0   68.0   22.0   22.0

THE CANDIDATES (unchanged from M39, so the population-identity offset is the one M39 stated): the
true object plus the shipped bag door's TOP FOUR other held-out objects, chance 1/5.

THE VIEW SCORED (Part 1 item 1).  For each (query, candidate, k) the door's OWN per-view scores
pick ONE stored view -- the object's best among ladder(k) -- and only that pair is scored, so the
pair count stays bounded.  The second-best view is NOT scored (stated: one view per row).

THE THREE ARMS (Part 5).  places-only (`score_shipped`), wired with the geometric correspondence
(`score_wired`), wired with the content-anchored correspondence (`score_wired_content`).  All three
come out of ONE `joint_mcs` call per pair: the same alignment, the same mass, the same formula.

THE STATISTIC, beside every number: top-1 among the five candidates and the normalised margin
(true - best impostor)/true are M35's statistic applied to this population -- an M35 number plus
the population-identity offset.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from Topology import m38_views as M38                                     # noqa: E402
from matching import placement_views as V                                 # noqa: E402

OUTDIR = os.path.join(ROOT, "Topology", "results", "placement")
GAL_NPZ = os.path.join(ROOT, "data", "placement_records_m40.npz")
M39_GAL = os.path.join(ROOT, "data", "placement_records_m39.npz")
M39_QRY = os.path.join(ROOT, "data", "placement_records_m39q.npz")
QRY_NPZ = os.path.join(ROOT, "data", "placement_records_m40q.npz")
CACHE = os.path.join(ROOT, ".cache", "placement_m40")
#: the PER-CELL record cache M39 filled: the 320 ladder-8 records are reused as they are, so the
#: 16-view gallery only pays for the 320 new cells.  (A cell is a function of its image and the
#: recipe; M40 changed neither.)
CELL_CACHE = os.path.join(ROOT, ".cache", "placement_m39")
KS: Tuple[int, ...] = (2, 4, 8, 16)
QUERY_VIEWS: Tuple[str, ...] = ("090-022", "090-112", "066-153", "066-243", "035-315", "068-270")
N_IMPOSTORS = 4
ARMS: Tuple[str, ...] = ("places", "wired", "wired_content")
#: the arm's name -> the block `_slim` writes for it
ARM_BLOCK = {"wired": "wired_arm", "wired_content": "content_arm"}

BINS: Tuple[Tuple[float, float], ...] = ((0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 181))

held_out = M38.held_out
eval_objects = M38.eval_objects
_path = M38._path


def stored_views(k: int) -> List[str]:
    """[3b] ladder(k) for the ks the M38 read used, and the same rule past it (k = 16)."""
    return list(V.dense_views(int(k)))


def _write(name: str, obj: Any) -> str:
    p = os.path.join(OUTDIR, "m40_%s.json" % name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    return p


def _flags_on() -> None:
    """The layer ON, the geometric AND the content correspondence built, the door as shipped."""
    import parameters as P
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    P.PLACEMENT_DOOR_DENSE_WIRING = False        # both wired arms come from the record
    P.PLACEMENT_DENSE_CONTENT_MATCH = True       # the third arm is built beside the second


def distances() -> Dict[str, Any]:
    out: Dict[str, Any] = {"ks": list(KS), "views": list(QUERY_VIEWS), "rows": {}}
    for v in QUERY_VIEWS:
        out["rows"][v] = {str(k): round(float(V.angle_to_nearest(v, stored_views(k))), 2)
                          for k in KS}
    _write("distances", out)
    return out


# --------------------------------------------------------------------------------- cells
def cells(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    from matching import placement_joined as JN
    _flags_on()
    views = stored_views(16)
    jobs = [(str(o["key"]), v, _path(o, v)) for o in held_out() for v in views]
    i, n = shard
    os.makedirs(CACHE, exist_ok=True)
    if n > 1:
        jobs = [j for k, j in enumerate(jobs) if k % n == i]
        out = os.path.join("/tmp", "m40_shard_%d.npz" % i)
        prog = os.path.join(CACHE, "progress_%d.json" % i)
    else:
        out, prog = GAL_NPZ, os.path.join(CACHE, "progress.json")
    info = JN.build_cells(jobs, out, views_labels=views, content="colour_rings",
                          cache_dir=CELL_CACHE, progress=prog)
    print(json.dumps(info, indent=1), flush=True)
    return info


def queries() -> Dict[str, Any]:
    from matching import placement_joined as JN
    _flags_on()
    views = list(QUERY_VIEWS)
    jobs = [(str(o["key"]), v, _path(o, v)) for o in eval_objects() for v in views]
    os.makedirs(CACHE, exist_ok=True)
    info = JN.build_cells(jobs, QRY_NPZ, views_labels=views, content="colour_rings",
                          cache_dir=CELL_CACHE, progress=os.path.join(CACHE, "qprogress.json"))
    print(json.dumps(info, indent=1), flush=True)
    return info


# --------------------------------------------------------------------------------- ranks
RANKS = os.path.join(OUTDIR, "m40_ranks.json")


def cell_record(key: str, view: str) -> Dict[str, Any]:
    """One cell's record, read from the PER-CELL cache `build_cells` wrote.

    The merged npz holds the same records, but materialising 640 of them at once is what killed
    the export on a 3.9 GB box (the run that built them was OOM-killed inside `placement_records
    .export`, with every per-cell file already on disk).  A descriptor is a function of ONE
    record, so the descriptor stages stream: one record in memory, its blocks out, the record
    dropped.
    """
    from matching.placement_joined import _slug
    fp = os.path.join(CELL_CACHE, _slug(key, view))
    if not os.path.exists(fp):
        raise RuntimeError("no cached cell for %r/%r: run --cells and --queries first" % (key, view))
    z = np.load(fp, allow_pickle=True)
    return json.loads(str(z["rec"]))


def _bag_feats(keys: Sequence[str], views: Sequence[str]) -> Dict[Tuple[str, str], Any]:
    """[M40 / item 2] the descriptor reads the population the flag names -- here, `joined`."""
    from matching import placement_bag as BAG
    edges = BAG.load_edges()
    pop = "joined" if _dense_on() else "places"
    out: Dict[Tuple[str, str], Any] = {}
    for k in keys:
        for v in views:
            out[(k, v)] = BAG.describe(cell_record(k, v), edges, population=pop)
    return out


def _dense_on() -> bool:
    import parameters as P
    return bool(getattr(P, "PLACEMENT_DENSE_FIELD", False))


def ranks() -> Dict[str, Any]:
    """The retrieval stage: the door's ranking of the 40 held-out objects for every (object, query)."""
    from matching import placement_bag as BAG
    _flags_on()
    views = stored_views(16)
    keys = [str(o["key"]) for o in held_out()]
    objs = eval_objects()
    gf = _bag_feats(keys, views)
    qf = _bag_feats([str(o["key"]) for o in objs], list(QUERY_VIEWS))
    flat = [gf[(kk, v)] for kk in keys for v in views]
    out: Dict[str, Any] = {"n_objects": len(keys), "n_views": len(views),
                           "population": "joined" if _dense_on() else "places",
                           "n_impostors": N_IMPOSTORS, "rows": {}, "per_view": {}}
    for o in objs:
        key = str(o["key"])
        for qv in QUERY_VIEWS:
            m = BAG.door_per_view(qf[(key, qv)], flat, len(keys), len(views))
            obj_scores = m.max(axis=1)
            order = [keys[int(j)] for j in np.argsort(-np.asarray(obj_scores), kind="stable")]
            best = {keys[j]: views[int(np.argmax(m[j]))] for j in range(len(keys))}
            out["rows"]["%s|%s" % (key, qv)] = {
                "ranking": order, "rank_true": int(order.index(key)),
                "impostors": [k2 for k2 in order if k2 != key][:N_IMPOSTORS],
                "best_view": best}
            out["per_view"]["%s|%s" % (key, qv)] = {
                keys[j]: [round(float(x), 9) for x in m[j]] for j in range(len(keys))}
    _write("ranks", out)
    print(json.dumps({"rows": len(out["rows"]), "population": out["population"]}), flush=True)
    return out


# --------------------------------------------------------------------------------- pairs
def _score_pair(qp: str, rp: str, w: float) -> Dict[str, Any]:
    """ONE alignment, THREE numbers: the door as shipped, wired-geometric, wired-content."""
    import parameters as P
    from matching import placement_frontend as FE, placement_join as PJ
    from matching.joint_mcs import joint_mcs
    old = {k: getattr(P, k, None) for k in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                                            "PLACEMENT_DOOR_DENSE_WIRING",
                                            "PLACEMENT_DENSE_CONTENT_MATCH")}
    had = {k: hasattr(P, k) for k in old}
    try:
        P.PLACEMENT_DENSE_FIELD = True
        P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        P.PLACEMENT_DENSE_CONTENT_MATCH = True
        flags = FE.matcher_flags(float(w))
        saved = {k: getattr(P, k, None) for k in flags}
        try:
            for k, v in flags.items():
                setattr(P, k, v)
            qi, qg, _ = FE.cell(qp, "core")
            ri, rg, _ = FE.cell(rp, "core")
            qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
            rj = getattr(PJ.places_only(rg.subgraph), "pre_join", None) or rg.subgraph
            c = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                          qg.sigs, rg.sigs, placement_images=(qi, ri), dense_wiring=(qj, rj))
            dense_record = c.dense_record
        finally:
            for k, v in saved.items():
                setattr(P, k, v)
        # MEMORY: `placement_frontend.cell` caps its own memo at `_CELLS_MAX` cells and clears the
        # matcher's side cache with it, so a long run does not grow per cell.  (The gallery EXPORT
        # is a different story: it materialises every record at once, which is why this mission
        # reads records one at a time -- see `cell_record`.)
        return {"places": float(c.score_shipped), "wired": float(c.score_wired),
                "wired_content": float(c.score_wired_content),
                "record": _slim(dense_record or {})}
    finally:
        for k, v in old.items():
            if had[k]:
                setattr(P, k, v)
            elif hasattr(P, k):
                delattr(P, k)


def _slim(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The pieces the analysis needs, per arm, without the raw credit lists."""
    if not rec:
        return {}

    def one(r: Dict[str, Any]) -> Dict[str, Any]:
        if not r:
            return {}
        dc = r.get("dense_content") or {}
        return {"mass": int(r.get("mass", 0)),
                "n_credited": int(r.get("n_credited", 0)),
                "n_unmapped": int(r.get("n_unmapped", 0)),
                "n_absent": int(r.get("n_absent", 0)),
                "n_reversed": int(r.get("n_reversed", 0)),
                "match": {k: r.get("match", {}).get(k) for k in
                          ("n_matched", "n_dense_a", "n_dense_b", "n_place_pairs",
                           "n_admissible", "n_no_sig")},
                "content": {"credit": round(float(dc.get("credit", 0.0)), 6),
                            "mass": int(dc.get("mass", 0)),
                            "n_pairs": int(dc.get("n_pairs", 0))},
                "piece": {k: {"n_rel_a": int(v.get("n_rel_a", 0)),
                              "n_rel_b": int(v.get("n_rel_b", 0)),
                              "n_credited": int(v.get("n_credited", 0)),
                              "credit": round(float(v.get("credit", 0.0)), 6)}
                          for k, v in (r.get("piece") or {}).items()},
                "places": {k: round(float(v), 6) for k, v in (r.get("places") or {}).items()}}
    return {"places_arm": one(rec), "wired_arm": one(rec),
            "content_arm": one(rec.get("content_arm") or {}),
            "score": rec.get("score") or {}}


def _pair_key(qp: str, rp: str) -> str:
    return "%s||%s" % (qp, rp)


def plan() -> Dict[str, Any]:
    """The exact pair set the run will score, from the door's stored per-view scores."""
    rk = json.load(open(RANKS))
    held = {str(o["key"]): o for o in held_out()}
    objs = eval_objects()
    pv = rk["per_view"]
    need: Dict[str, Any] = {}
    rows = []
    for o in objs:
        key = str(o["key"])
        for qv in QUERY_VIEWS:
            r0 = rk["rows"]["%s|%s" % (key, qv)]
            cands = [key] + list(r0["impostors"])
            row = {"key": key, "qview": qv, "candidates": cands,
                   "impostors": list(r0["impostors"]),
                   "rank_true_retrieval": int(r0["rank_true"]), "per_k": {}}
            for k in KS:
                views = stored_views(k)
                idx = [stored_views(16).index(v) for v in views]
                chosen = {}
                for ck in cands:
                    sc = pv["%s|%s" % (key, qv)][ck]
                    j = int(np.argmax([sc[i] for i in idx]))
                    chosen[ck] = views[j]
                    qp = _path(held[key], qv)
                    rp = _path(held[ck], chosen[ck])
                    need[_pair_key(qp, rp)] = {"q": qp, "r": rp}
                row["per_k"][str(k)] = {
                    "views": chosen,
                    "deg": round(float(V.angle_to_nearest(qv, views)), 2)}
            rows.append(row)
    out = {"n_rows": len(rows), "n_pairs": len(need), "ks": list(KS),
           "queries": list(QUERY_VIEWS), "pairs": list(need.values()), "rows": rows}
    _write("plan", out)
    return out


def pairs(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    from matching.placement_bundle import shipped_weight
    _flags_on()
    os.makedirs(CACHE, exist_ok=True)
    pl = plan()
    w = float(shipped_weight())
    i, n = shard
    # each shard owns its memo: two processes appending to one json file would clobber each other
    store = os.path.join(CACHE, "pairs_%d.json" % i if n > 1 else "pairs.json")
    memo: Dict[str, Any] = {}
    if os.path.exists(store):
        try:
            memo = dict(json.load(open(store)))
        except Exception:
            memo = {}
    # the shard assignment is a function of the PAIR'S INDEX IN THE PLAN, not of the remaining
    # list: two shards that start a second apart must still partition the same set, or they
    # duplicate each other's pairs (observed once; the numbers were identical, the time was not).
    todo = [p for j, p in enumerate(pl["pairs"])
            if (n == 1 or j % n == i) and _pair_key(p["q"], p["r"]) not in memo]
    print(json.dumps({"rows": pl["n_rows"], "pairs_in_plan": pl["n_pairs"],
                      "already": len(memo), "todo_this_shard": len(todo)}), flush=True)
    for j, p in enumerate(todo):
        k = _pair_key(p["q"], p["r"])
        got = _score_pair(p["q"], p["r"], w)
        memo[k] = got
        json.dump(memo, open(store, "w"))
        if j % 5 == 0:
            print(json.dumps({"done": j + 1, "of": len(todo), "memo": len(memo),
                              "pair": [os.path.basename(p["q"]), os.path.basename(p["r"])],
                              "places": round(got["places"], 6),
                              "wired": round(got["wired"], 6),
                              "wired_content": round(got["wired_content"], 6)}), flush=True)
    out = {"n_pairs_scored": len(memo), "n_in_plan": pl["n_pairs"]}
    print(json.dumps(out), flush=True)
    return out


# --------------------------------------------------------------------------------- analysis
def _boot_ci(v: np.ndarray, seed: int = 20261118, n: int = 10000) -> List[float]:
    v = np.asarray(v, dtype=np.float64)
    if v.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(int(n), v.size))
    means = v[idx].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 6), round(float(np.quantile(means, 0.975)), 6)]


def analyse() -> Dict[str, Any]:
    pl = json.load(open(os.path.join(OUTDIR, "m40_plan.json")))
    memo: Dict[str, Any] = {}
    for name in ("pairs.json", "pairs_0.json", "pairs_1.json"):
        fp = os.path.join(CACHE, name)
        if os.path.exists(fp):
            memo.update(json.load(open(fp)))
    rows_out: List[Dict[str, Any]] = []
    for r in pl["rows"]:
        held = {str(o["key"]): o for o in held_out()}
        qp = _path(held[r["key"]], r["qview"])
        row = {"key": r["key"], "qview": r["qview"], "impostors": r["impostors"],
               "rank_true_retrieval": r["rank_true_retrieval"], "per_k": {}}
        for k in pl["ks"]:
            chosen = r["per_k"][str(k)]["views"]
            deg = r["per_k"][str(k)]["deg"]
            best: Dict[str, Dict[str, float]] = {}
            recs: Dict[str, Any] = {}
            missing = []
            for ck in [r["key"]] + list(r["impostors"]):
                rp = _path(held[ck], chosen[ck])
                got = memo.get(_pair_key(qp, rp))
                if got is None:
                    missing.append(ck)
                    continue
                best[ck] = {a: float(got[a]) for a in ARMS}
                recs[ck] = got["record"]
            if missing:
                row["per_k"][str(k)] = {"deg": deg, "missing": missing}
                continue
            entry: Dict[str, Any] = {"deg": deg, "views": chosen, "arms": {}}
            for arm in ARMS:
                imp_key, imp_val = max(((ck, best[ck][arm]) for ck in r["impostors"]),
                                       key=lambda t: (t[1], t[0]))
                rank = 1 + sum(1 for ck in r["impostors"] if best[ck][arm] > best[r["key"]][arm])
                bt = best[r["key"]][arm]
                entry["arms"][arm] = {
                    "best": bt, "imp": imp_val, "imp_key": imp_key, "margin": bt - imp_val,
                    "norm_margin": ((bt - imp_val) / bt) if bt > 0 else None,
                    "rank": int(rank), "top1": 1.0 if rank == 1 else 0.0,
                    "rec": recs[r["key"]], "rec_imp": recs[imp_key]}
            row["per_k"][str(k)] = entry
        rows_out.append(row)
    out: Dict[str, Any] = {"n_rows": len(rows_out), "n_pairs": len(memo),
                           "ks": pl["ks"], "queries": pl["queries"], "arms": list(ARMS),
                           "chance_top1": 1.0 / (N_IMPOSTORS + 1),
                           "statistic": "M35's top-1 / normalised margin, plus the "
                                        "population-identity offset",
                           "e1": {}, "e3": {}, "e4": {}, "e5": {}, "reach": {},
                           "bins_requested": [list(b) for b in BINS],
                           "bins_empty": []}
    keys = sorted({r["key"] for r in rows_out})
    for k in pl["ks"]:
        kk = str(k)
        for arm in ARMS:
            sel = [(r["per_k"][kk]["arms"][arm], float(r["per_k"][kk]["deg"]))
                   for r in rows_out if "arms" in r["per_k"].get(kk, {})]
            if not sel:
                continue
            t1 = np.asarray([d["top1"] for d, _ in sel])
            nm = np.asarray([(d["norm_margin"] if d["norm_margin"] is not None else 0.0)
                             for d, _ in sel])
            per_t1 = np.asarray([np.mean([r["per_k"][kk]["arms"][arm]["top1"] for r in rows_out
                                          if r["key"] == o and "arms" in r["per_k"].get(kk, {})])
                                 for o in keys])
            per_nm = np.asarray([np.mean([(r["per_k"][kk]["arms"][arm]["norm_margin"] or 0.0)
                                          for r in rows_out
                                          if r["key"] == o and "arms" in r["per_k"].get(kk, {})])
                                 for o in keys])
            bins = []
            for lo, hi in BINS:
                b = [(d, dg) for d, dg in sel if lo <= dg < hi]
                if b:
                    bins.append({"bin": [lo, hi], "n": len(b),
                                 "top1": round(float(np.mean([d["top1"] for d, _ in b])), 4),
                                 "rank_mean": round(float(np.mean([d["rank"] for d, _ in b])), 3),
                                 "norm_margin": round(float(np.mean(
                                     [(d["norm_margin"] or 0.0) for d, _ in b])), 4)})
            out["e1"].setdefault(kk, {})[arm] = {
                "n": int(t1.size), "top1": round(float(t1.mean()), 4),
                "rank_mean": round(float(np.mean([d["rank"] for d, _ in sel])), 3),
                "norm_margin": round(float(nm.mean()), 4),
                "ci_top1": _boot_ci(per_t1), "ci_norm_margin": _boot_ci(per_nm), "bins": bins}
        for arm in ("wired", "wired_content"):
            dnm = np.asarray([(r["per_k"][kk]["arms"][arm]["norm_margin"] or 0.0)
                              - (r["per_k"][kk]["arms"]["places"]["norm_margin"] or 0.0)
                              for r in rows_out if "arms" in r["per_k"].get(kk, {})])
            dt1 = np.asarray([r["per_k"][kk]["arms"][arm]["top1"]
                              - r["per_k"][kk]["arms"]["places"]["top1"]
                              for r in rows_out if "arms" in r["per_k"].get(kk, {})])
            per_nm = np.asarray([np.mean([(r["per_k"][kk]["arms"][arm]["norm_margin"] or 0.0)
                                          - (r["per_k"][kk]["arms"]["places"]["norm_margin"] or 0.0)
                                          for r in rows_out
                                          if r["key"] == o and "arms" in r["per_k"].get(kk, {})])
                                 for o in keys])
            per_t1 = np.asarray([np.mean([r["per_k"][kk]["arms"][arm]["top1"]
                                          - r["per_k"][kk]["arms"]["places"]["top1"]
                                          for r in rows_out
                                          if r["key"] == o and "arms" in r["per_k"].get(kk, {})])
                                 for o in keys])
            ci_nm, ci_t1 = _boot_ci(per_nm), _boot_ci(per_t1)
            out["e3"].setdefault(kk, {})[arm] = {
                "norm_margin_diff": round(float(dnm.mean()), 6), "norm_margin_ci": ci_nm,
                "top1_diff": round(float(dt1.mean()), 4), "top1_ci": ci_t1,
                "excludes_zero_norm_margin": bool(ci_nm[0] > 0 or ci_nm[1] < 0),
                "excludes_zero_top1": bool(ci_t1[0] > 0 or ci_t1[1] < 0)}
        # E4: retrieval
        rk = np.asarray([r["rank_true_retrieval"] for r in rows_out])
        out["e4"][kk] = {"n": int(rk.size),
                         "true_rank0_share": round(float((rk == 0).mean()), 4),
                         "true_in_top4_share": round(float((rk < N_IMPOSTORS).mean()), 4),
                         "max_rank": int(rk.max())}
        # reach (2b / Part 5): the share of dense nodes the correspondence reaches
        for arm in ("wired", "wired_content"):
            vals = []
            for r in rows_out:
                e = r["per_k"].get(kk, {})
                if "arms" not in e:
                    continue
                for kind in ("rec", "rec_imp"):
                    rec = e["arms"][arm].get(kind) or {}
                    rec = rec.get(ARM_BLOCK.get(arm, arm + "_arm")) or {}
                    m = rec.get("match") or {}
                    na = m.get("n_dense_a") or 0
                    nmt = m.get("n_matched") or 0
                    if na:
                        vals.append((float(e["deg"]), float(nmt) / float(na)))
            if vals:
                bins = []
                for lo, hi in BINS:
                    b = [x for dg, x in vals if lo <= dg < hi]
                    if b:
                        bins.append({"bin": [lo, hi], "n": len(b),
                                     "reach": round(float(np.mean(b)), 4)})
                out["reach"].setdefault(arm, {})[kk] = {
                    "pooled": round(float(np.mean([x for _d, x in vals])), 4), "bins": bins}
        # E5: the credit record per arm, true vs the row's best impostor
        for arm, key_name in (("wired", "rec"), ("wired_content", "rec")):
            acc: Dict[str, Dict[str, List[float]]] = {"true": {}, "impostor": {}}
            for r in rows_out:
                e = r["per_k"].get(kk, {})
                if "arms" not in e:
                    continue
                for kind, fld in (("true", "rec"), ("impostor", "rec_imp")):
                    src = e["arms"][arm]
                    rec = src.get(fld) or {}
                    # the slim record carries one block per arm: `wired_arm` / `content_arm`
                    rec = rec.get(ARM_BLOCK.get(arm, arm + "_arm")) or {}
                    a = acc[kind]
                    a.setdefault("mass", []).append(float(rec.get("mass", 0)))
                    m = rec.get("match") or {}
                    a.setdefault("n_matched", []).append(float(m.get("n_matched") or 0))
                    a.setdefault("n_dense_a", []).append(float(m.get("n_dense_a") or 0))
                    c = rec.get("content") or {}
                    a.setdefault("content_credit", []).append(float(c.get("credit", 0.0)))
                    for name, pc in (rec.get("piece") or {}).items():
                        a.setdefault("credit:" + name, []).append(float(pc.get("credit", 0.0)))
                        a.setdefault("compared:" + name, []).append(float(pc.get("n_credited", 0)))
            out["e5"].setdefault(kk, {})[arm] = {
                kind: {k2: round(float(np.mean(v)), 6) for k2, v in d.items()}
                for kind, d in acc.items()}
    seen = set()
    for kk in out["e1"]:
        for arm in out["e1"][kk]:
            for b in out["e1"][kk][arm]["bins"]:
                seen.add(tuple(b["bin"]))
    out["bins_empty"] = {"n": 0, "why": "no row's nearest stored view is that near",
                         "bins": [list(b) for b in BINS if tuple(b) not in seen]}
    _write("analysis", out)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--queries", action="store_true")
    ap.add_argument("--ranks", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--distances", action="store_true")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args(argv)
    i, n = (int(x) for x in str(a.shard).split("/"))
    if a.distances:
        print(json.dumps(distances(), indent=1))
    if a.cells:
        cells((i, n))
    if a.queries:
        queries()
    if a.ranks:
        ranks()
    if a.plan:
        print(json.dumps({k: plan()[k] for k in ("n_rows", "n_pairs")}), flush=True)
    if a.pairs:
        pairs((i, n))
    if a.analyse:
        out = analyse()
        print(json.dumps({k: out[k] for k in ("n_rows", "n_pairs")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
