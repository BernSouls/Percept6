"""M39: does the dense layer's CONTENT and WIRING, actually compared, move a view's landing?

    python Topology/m39_landing.py --gallery [--shard i --shards n]   # 40 held-out x 8 ladder views
    python Topology/m39_landing.py --queries [--shard i --shards n]   # 8 eval objects x 5 reserved views
    python Topology/m39_landing.py --landing  [--shard i --shards n]  # E1..E5 (one run, resumable)
    python Topology/m39_landing.py --analyse                          # E1..E5 from the record

Every rule was written down before a number was taken: the storage ladder, the query set and
the metric live in `matching/placement_views.py`; the correspondence's tight limit lives in
`matching/placement_join.py` (`DENSE_MATCH_BIN_FRACTION`, half a bin per registered slot); the
candidate rule is written HERE, before the first row -- the true object plus the shipped bag
door's TOP FOUR other held-out objects, so chance is 1/5 and a near view has headroom.

`PLACEMENT_DENSE_FIELD` and `PLACEMENT_DENSE_JOIN` are ON for every record this file builds, so
the gallery carries the dense rows the wired arm's mass is charged on (M38's gallery carried
none: `n_dense_total: 0`).  The door's own flag `PLACEMENT_DOOR_DENSE_WIRING` stays OFF: both
arms are measured from one alignment, and only `score_wired` is read as the wired arm.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from Topology import m38_views as M38                                     # noqa: E402
from matching import placement_views as V                                 # noqa: E402

OUTDIR = os.path.join(ROOT, "Topology", "results", "placement")
GAL_NPZ = os.path.join(ROOT, "data", "placement_records_m39.npz")
QRY_NPZ = os.path.join(ROOT, "data", "placement_records_m39q.npz")
CACHE = os.path.join(ROOT, ".cache", "placement_m39")
KS = (1, 2, 4, 8)
N_IMPOSTORS = 4
#: fixed angle bins of the distance to the nearest stored view (degrees): the same bins M38's
#: E1 reported, so the two missions' curves are the same axis.
BINS: Tuple[Tuple[float, float], ...] = ((0, 10), (10, 20), (20, 30), (30, 45), (45, 60),
                                         (60, 90), (90, 181))
held_out = M38.held_out
eval_objects = M38.eval_objects
_path = M38._path


def _write(name: str, obj: Any) -> str:
    p = os.path.join(OUTDIR, "m39_%s.json" % name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    return p


def _dense_on() -> None:
    import parameters as P
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    P.PLACEMENT_DOOR_DENSE_WIRING = False      # both arms come from one alignment


def gallery(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    from matching import placement_joined as JN
    _dense_on()
    views = V.ladder(8)
    jobs = [(str(o["key"]), v, _path(o, v)) for o in held_out() for v in views]
    i, n = shard
    os.makedirs(CACHE, exist_ok=True)
    if n > 1:
        jobs = [j for k, j in enumerate(jobs) if k % n == i]
        out, prog = os.path.join("/tmp", "m39_shard_%d.npz" % i), os.path.join(CACHE, "progress_%d.json" % i)
    else:
        out, prog = GAL_NPZ, os.path.join(CACHE, "progress.json")
    info = JN.build_cells(jobs, out, views_labels=views, content="colour_rings",
                          cache_dir=CACHE, progress=prog)
    print(json.dumps(info, indent=1), flush=True)
    return info


def queries(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    from matching import placement_joined as JN
    _dense_on()
    views = list(V.QUERY_VIEWS)
    jobs = [(str(o["key"]), v, _path(o, v)) for o in eval_objects() for v in views]
    i, n = shard
    os.makedirs(CACHE, exist_ok=True)
    if n > 1:
        jobs = [j for k, j in enumerate(jobs) if k % n == i]
        out, prog = os.path.join("/tmp", "m39q_shard_%d.npz" % i), os.path.join(CACHE, "qprogress_%d.json" % i)
    else:
        out, prog = QRY_NPZ, os.path.join(CACHE, "qprogress.json")
    info = JN.build_cells(jobs, out, views_labels=views, content="colour_rings",
                          cache_dir=CACHE, progress=prog)
    print(json.dumps(info, indent=1), flush=True)
    return info


# ------------------------------------------------------------------------------- ranks
RANKS = os.path.join(OUTDIR, "m39_ranks.json")


def ranks() -> Dict[str, Any]:
    """The retrieval stage, run once: for every (object, query view), the bag door's ranking of
    the 40 held-out objects.  The landing then reads this file instead of holding the records
    (the record dicts are ~1 GB per process; two shards did not fit in 3.9 GB)."""
    from matching import placement_records as PR
    _dense_on()
    views8 = list(V.ladder(8))
    keys = [str(o["key"]) for o in held_out()]
    objs = eval_objects()
    gcells = PR.load_cells(GAL_NPZ, views8)
    qcells = PR.load_cells(QRY_NPZ, list(V.QUERY_VIEWS))
    gal_feats = _bag_features(gcells, keys, views8)
    q_feats = _bag_features(qcells, [str(o["key"]) for o in objs], list(V.QUERY_VIEWS))
    flat = [gal_feats[(kk2, v)] for kk2 in keys for v in views8]
    out: Dict[str, Any] = {"n_objects": len(keys), "n_views": len(views8),
                           "n_impostors": N_IMPOSTORS, "rows": {}}
    for o in objs:
        key = str(o["key"])
        for qv in V.QUERY_VIEWS:
            order = _ranked(q_feats[(key, qv)], flat, keys, len(views8))
            out["rows"]["%s|%s" % (key, qv)] = {
                "ranking": order,
                "rank_true": int(order.index(key)),
                "impostors": [k2 for k2 in order if k2 != key][:N_IMPOSTORS]}
    _write("ranks", out)
    print(json.dumps({"rows": len(out["rows"]), "file": RANKS}), flush=True)
    return out


# ------------------------------------------------------------------------------- 1e
def dense_rows_of(path: str) -> Dict[str, int]:
    """How many dense rows a record file carries -- 0 means the arm cannot be charged.

    The record's dense block is `dense_<view>` (one row per dense node, `DENSE_FIELDS`
    columns) paired with `denseobj_<view>` (which object the row belongs to).
    """
    d = np.load(path, allow_pickle=False)
    keys = [k for k in d.files if k.startswith("dense_")]
    n = int(sum(int(d[k].shape[0]) for k in keys))
    n_obj = int(sum(int(d[k].shape[0]) for k in d.files if k.startswith("denseobj_")))
    return {"fields": len(keys), "dense_rows": n, "denseobj_rows": n_obj,
            "has_dense": bool(keys and n and n_obj)}


# ------------------------------------------------------------------------------- bag door
def _bag_features(cells: Any, keys: Sequence[str], views: Sequence[str]) -> np.ndarray:
    return M38._bag_features(cells, keys, views)


def _ranked(qfeat: Any, gfeat: Any, keys: Sequence[str], n_views: int) -> List[str]:
    """The shipped bag door's ranking, best first -- object keys, not indices."""
    return list(M38._ranked(qfeat, gfeat, keys, n_views))


# ------------------------------------------------------------------------------- scoring
def _score_pair(qp: str, rp: str, w: float) -> Dict[str, Any]:
    """One pair, both arms from ONE alignment (the door stays as shipped)."""
    import parameters as P
    from matching import placement_frontend as FE, placement_join as PJ
    from matching.joint_mcs import joint_mcs
    old = {k: getattr(P, k, None) for k in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                                            "PLACEMENT_DOOR_DENSE_WIRING")}
    had = {k: hasattr(P, k) for k in old}
    try:
        P.PLACEMENT_DENSE_FIELD = True
        P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        flags = FE.matcher_flags(float(w))
        saved = {k: getattr(P, k, None) for k in flags}
        try:
            for k, v in flags.items():
                setattr(P, k, v)
            # the same tag the records were built with, so the cell comes from the disk cache
            # the gallery/query build already paid for (a cold cell is ~17 s, a cached one ~1 s)
            qi, qg, _ = FE.cell(qp, "core")
            ri, rg, _ = FE.cell(rp, "core")
            qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
            rj = getattr(PJ.places_only(rg.subgraph), "pre_join", None) or rg.subgraph
            c = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                          qg.sigs, rg.sigs,
                          placement_images=(qi, ri), dense_wiring=(qj, rj))
        finally:
            for k, v in saved.items():
                setattr(P, k, v)
        rec = c.dense_record or {}
        return {"places": float(c.score_shipped), "wired": float(c.score_wired),
                "record": rec}
    finally:
        for k, v in old.items():
            if had[k]:
                setattr(P, k, v)
            elif hasattr(P, k):
                delattr(P, k)


def _pair_key(qp: str, rp: str) -> str:
    return "%s||%s" % (qp, rp)


def landing(shard: Tuple[int, int] = (0, 1), limit_rows: int = 0) -> Dict[str, Any]:
    """E1..E5 rows: every eval object x its 5 query views x the candidate set."""
    from matching import placement_records as PR
    from matching.placement_bundle import shipped_weight
    _dense_on()
    views8 = list(V.ladder(8))
    if not (os.path.exists(GAL_NPZ) and os.path.exists(QRY_NPZ)):
        raise RuntimeError("records missing: build --gallery and --queries first")
    info = dense_rows_of(GAL_NPZ)
    if not info["has_dense"]:
        raise RuntimeError("refusing to evaluate: the gallery carries no dense rows (%r)" % info)
    if not os.path.exists(RANKS):
        raise RuntimeError("run `--ranks` first: the landing reads the stored retrieval stage")
    rk = json.load(open(RANKS))["rows"]
    held = held_out()
    objs = eval_objects()
    path_of = {(str(o["key"]), v): _path(o, v) for o in held for v in views8}
    q_path = {(str(o["key"]), v): _path(o, v) for o in objs for v in V.QUERY_VIEWS}
    w = float(shipped_weight())
    i_s, n_s = shard
    objs = [o for j, o in enumerate(objs) if (n_s == 1 or j % n_s == i_s)]
    os.makedirs(CACHE, exist_ok=True)
    store = os.path.join(CACHE, "landing_%d.json" % i_s if n_s > 1 else "landing.json")
    rows: List[Dict[str, Any]] = []
    if os.path.exists(store):
        try:
            rows = list(json.load(open(store)).get("rows") or [])
        except Exception:
            rows = []
    mstore = os.path.join(CACHE, "pairs_%d.json" % i_s)
    memo: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(mstore):
        try:
            memo = dict(json.load(open(mstore)))
        except Exception:
            memo = {}
    seen = {(r["key"], r["qview"]) for r in rows}
    n_new = 0

    def pair(qp: str, rp: str) -> Dict[str, Any]:
        nonlocal n_new
        k = _pair_key(qp, rp)
        if k not in memo:
            got = _score_pair(qp, rp, w)
            memo[k] = {"places": got["places"], "wired": got["wired"],
                       "record": _slim(got["record"])}
            n_new += 1
            json.dump(memo, open(mstore, "w"))
        return memo[k]

    stop = False
    for o in objs:
        key = str(o["key"])
        for qv in V.QUERY_VIEWS:
            if stop:
                break
            if (key, qv) in seen:
                continue
            qp = q_path[(key, qv)]
            r0 = rk["%s|%s" % (key, qv)]
            ranked_keys = list(r0["ranking"])
            impostors = list(r0["impostors"])
            cands = [key] + impostors
            per: Dict[str, Dict[str, Any]] = {}
            for ck in cands:
                per[ck] = {"scores": [], "records": []}
                for v in views8:
                    got = pair(qp, path_of[(ck, v)])
                    per[ck]["scores"].append([got["places"], got["wired"]])
                    per[ck]["records"].append(got["record"])
            row: Dict[str, Any] = {"key": key, "qview": qv, "candidates": cands,
                                   "impostors": impostors, "n_cand": len(cands),
                                   "rank_true_retrieval": int(r0["rank_true"])}
            for arm in ("places", "wired"):
                a = 1 if arm == "wired" else 0
                best = {ck: max(s[a] for s in per[ck]["scores"]) for ck in cands}
                imp = max((best[ck], ck) for ck in impostors)
                row["best_" + arm] = round(float(best[key]), 9)
                row["imp_" + arm] = round(float(imp[0]), 9)
                row["imp_key_" + arm] = imp[1]
                row["margin_" + arm] = round(float(best[key] - imp[0]), 9)
                row["norm_margin_" + arm] = (round(float((best[key] - imp[0]) / best[key]), 9)
                                             if best[key] > 0 else None)
                rank = 1 + sum(1 for ck in impostors if best[ck] > best[key])
                row["rank_" + arm] = int(rank)
                row["top1_" + arm] = 1.0 if rank == 1 else 0.0
                recs = per[key]["records"]
                row["rec_" + arm] = recs[int(np.argmax([s[a] for s in per[key]["scores"]]))] \
                    if recs else None
                recs_i = per[imp[1]]["records"]
                row["rec_imp_" + arm] = recs_i[int(np.argmax([s[a] for s in per[imp[1]]["scores"]]))] \
                    if recs_i else None
            row["deg_k"] = {str(k): round(float(V.angle_to_nearest(qv, V.ladder(k))), 2)
                            for k in KS}
            rows.append(row)
            if int(limit_rows) > 0 and len(rows) >= int(limit_rows):
                json.dump({"rows": rows, "pairs": len(memo)}, open(store, "w"))
                print("limit reached", flush=True)
                stop = True
                break
            json.dump({"rows": rows, "pairs": len(memo)}, open(store, "w"))
            print(json.dumps({k: row[k] for k in ("key", "qview", "rank_true_retrieval",
                                                  "rank_places", "rank_wired",
                                                  "margin_places", "margin_wired",
                                                  "norm_margin_places", "norm_margin_wired")}),
                  flush=True)
    out = {"n_rows": len(rows), "n_pairs": len(memo), "n_impostors": N_IMPOSTORS,
           "gallery_dense": info, "rows": rows}
    _write("landing_shard_%d" % i_s if n_s > 1 else "landing", out)
    return out


#: only the pieces the analysis needs; the record is stored per pair, so a row is small.
def _slim(rec: Dict[str, Any]) -> Dict[str, Any]:
    if not rec:
        return {}
    return {"mass": rec.get("mass", 0),
            "match": {k: rec.get("match", {}).get(k) for k in
                      ("n_dense_a", "n_dense_b", "n_matched", "n_unmatched_a", "n_unmatched_b")},
            "content": {"credit": round(float(rec.get("dense_content", {}).get("credit", 0.0)), 9),
                        "mass": int(rec.get("dense_content", {}).get("mass", 0)),
                        "n_pairs": int(rec.get("dense_content", {}).get("n_pairs", 0))},
            "piece": {k: {"n_rel_a": v.get("n_rel_a", 0), "n_rel_b": v.get("n_rel_b", 0),
                          "n_credited": v.get("n_credited", 0),
                          "credit": round(float(v.get("credit", 0.0)), 9)}
                      for k, v in (rec.get("piece") or {}).items()}}


# ------------------------------------------------------------------------------- analysis
def _boot_ci(vals: np.ndarray, resamples: int = 10000, seed: int = 20261118) -> List[float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, dtype=float)
    idx = rng.integers(0, v.size, size=(resamples, v.size))
    m = v[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 6), round(float(np.percentile(m, 97.5)), 6)]


def _rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    srcs = [os.path.join(OUTDIR, n) for n in ("m39_landing.json", "m39_landing_shard_0.json",
                                              "m39_landing_shard_1.json")]
    # the running shards' own checkpoints: a row is complete (all k) before it is written
    srcs += [os.path.join(CACHE, "landing_%d.json" % i) for i in (0, 1)]
    for fp in srcs:
        if os.path.exists(fp):
            try:
                rows.extend(json.load(open(fp))["rows"])
            except Exception:
                pass
    uniq: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        uniq[(r["key"], r["qview"])] = r
    return [uniq[k] for k in sorted(uniq)]


def rebuild_rows() -> Dict[str, Any]:
    """[1d] The rows RE-DERIVED from the pair memo at every k -- no pair is scored again.

    The ladder is nested, so one score per (query, stored view) is all the k-grid needs: the
    best of a candidate's FIRST k stored views.  The landing's own loop takes the max over all
    eight, which is the k=8 column; this rebuilds the other three columns from the same memo.
    """
    memo: Dict[str, Dict[str, Any]] = {}
    for i in (0, 1):
        fp = os.path.join(CACHE, "pairs_%d.json" % i)
        if os.path.exists(fp):
            memo.update(json.load(open(fp)))
    if not memo:
        raise RuntimeError("no pair memo: run --landing first")
    rk = json.load(open(RANKS))["rows"]
    views8 = list(V.ladder(8))
    held = held_out()
    objs = eval_objects()
    path_of = {(str(o["key"]), v): _path(o, v) for o in held for v in views8}
    q_path = {(str(o["key"]), v): _path(o, v) for o in objs for v in V.QUERY_VIEWS}
    rows: List[Dict[str, Any]] = []
    missing = 0
    for o in objs:
        key = str(o["key"])
        for qv in V.QUERY_VIEWS:
            r0 = rk["%s|%s" % (key, qv)]
            cands = [key] + list(r0["impostors"])
            qp = q_path[(key, qv)]
            per: Dict[str, List[Dict[str, Any]]] = {}
            for ck in cands:
                got = []
                for v in views8:
                    kk = _pair_key(qp, path_of[(ck, v)])
                    if kk not in memo:
                        missing += 1
                        got = None
                        break
                    got.append(memo[kk])
                if got is None:
                    break
                per[ck] = got
            if len(per) != len(cands):
                continue
            row: Dict[str, Any] = {"key": key, "qview": qv, "candidates": cands,
                                   "impostors": list(r0["impostors"]),
                                   "rank_true_retrieval": int(r0["rank_true"]),
                                   "deg_k": {str(k): round(float(V.angle_to_nearest(qv, V.ladder(k))), 2)
                                             for k in KS},
                                   "per_k": {}}
            for k in KS:
                for arm in ("places", "wired"):
                    best = {ck: max(p[arm] for p in per[ck][:k]) for ck in cands}
                    imp_key, imp_val = max(((ck, best[ck]) for ck in r0["impostors"]),
                                           key=lambda t: (t[1], t[0]))
                    rank = 1 + sum(1 for ck in r0["impostors"] if best[ck] > best[key])
                    js = per[key][:k]
                    bi = int(np.argmax([p[arm] for p in js]))
                    jsi = per[imp_key][:k]
                    bi2 = int(np.argmax([p[arm] for p in jsi]))
                    row["per_k"].setdefault(str(k), {})[arm] = {
                        "best": round(float(best[key]), 9),
                        "imp": round(float(imp_val), 9), "imp_key": imp_key,
                        "margin": round(float(best[key] - imp_val), 9),
                        "norm_margin": (round(float((best[key] - imp_val) / best[key]), 9)
                                        if best[key] > 0 else None),
                        "rank": int(rank), "top1": 1.0 if rank == 1 else 0.0,
                        "rec": js[bi]["record"], "rec_imp": jsi[bi2]["record"]}
            rows.append(row)
    out = {"n_rows": len(rows), "n_pairs_in_memo": len(memo), "missing_pairs": int(missing),
           "n_impostors": N_IMPOSTORS, "rows": rows}
    _write("landing_rows", out)
    print(json.dumps({k: out[k] for k in ("n_rows", "n_pairs_in_memo", "missing_pairs")}), flush=True)
    return out


def _rows() -> List[Dict[str, Any]]:
    fp = os.path.join(OUTDIR, "m39_landing_rows.json")
    if os.path.exists(fp):
        return json.load(open(fp))["rows"]
    return []


def analyse() -> Dict[str, Any]:
    rows = _rows()
    if not rows:
        raise RuntimeError("run `--rebuild-rows` first (it reads the pair memo, scores nothing)")
    out: Dict[str, Any] = {
        "n_rows": len(rows), "n_impostors": N_IMPOSTORS, "chance_top1": 1.0 / (N_IMPOSTORS + 1),
        "ks": list(KS), "bins": [list(b) for b in BINS],
        "statistic": "top-1 among the true object and the retrieval stage's top-4; M35's "
                     "statistic plus the population-identity offset",
        "e1": {}, "e2": {}, "e3": {}, "e4": {}, "e5": {}}
    for k in KS:
        kk = str(k)
        for arm in ("places", "wired"):
            sel = [(r["per_k"][kk][arm], float(r["deg_k"][kk])) for r in rows]
            top1 = np.asarray([d["top1"] for d, _ in sel], dtype=float)
            nm = np.asarray([(d["norm_margin"] if d["norm_margin"] is not None else 0.0)
                             for d, _ in sel], dtype=float)
            bins = []
            for lo, hi in BINS:
                b = [(d, dg) for d, dg in sel if lo <= dg < hi]
                if not b:
                    continue
                bins.append({"bin": [lo, hi], "n": len(b),
                             "deg_mean": round(float(np.mean([dg for _d, dg in b])), 2),
                             "top1": round(float(np.mean([d["top1"] for d, _ in b])), 4),
                             "rank_mean": round(float(np.mean([d["rank"] for d, _ in b])), 3),
                             "norm_margin": round(float(np.mean(
                                 [(d["norm_margin"] or 0.0) for d, _ in b])), 4)})
            keys = sorted({r["key"] for r in rows})
            per_obj_t1 = np.asarray([np.mean([r["per_k"][kk][arm]["top1"] for r in rows
                                              if r["key"] == o]) for o in keys])
            per_obj_nm = np.asarray([np.mean([(r["per_k"][kk][arm]["norm_margin"] or 0.0)
                                              for r in rows if r["key"] == o]) for o in keys])
            out["e1"].setdefault(kk, {})[arm] = {
                "n": int(top1.size), "top1": round(float(top1.mean()), 4),
                "rank_mean": round(float(np.mean([d["rank"] for d, _ in sel])), 3),
                "norm_margin": round(float(nm.mean()), 4),
                "ci_top1": _boot_ci(per_obj_t1), "ci_norm_margin": _boot_ci(per_obj_nm),
                "bins": bins}
            # E2: the largest angle at which the cumulative top-1 is still >= 0.5
            pts = sorted((dg, d["top1"]) for d, dg in sel)
            dd = np.asarray([p[0] for p in pts])
            yy = np.asarray([p[1] for p in pts], dtype=float)
            below = None
            for lo in sorted(set(np.round(dd, 2))):
                m = dd <= lo + 1e-9
                if m.sum() >= 3 and yy[m].mean() < 0.5:
                    below = float(lo)
                    break
            out["e2"].setdefault(kk, {})[arm] = {
                "deg_where_top1_falls_below_0.5": below,
                "smallest_deg_measured": float(dd.min()) if dd.size else None,
                "largest_deg_measured": float(dd.max()) if dd.size else None,
                "note": ("top-1 is still >= 0.5 at every distance the ladder produces for this k"
                         if below is None else "top-1 drops below 0.5 from this angle outward")}
        # E3: paired, object-clustered, on BOTH readings
        keys = sorted({r["key"] for r in rows})
        d_nm = np.asarray([(r["per_k"][kk]["wired"]["norm_margin"] or 0.0)
                           - (r["per_k"][kk]["places"]["norm_margin"] or 0.0) for r in rows], dtype=float)
        d_t1 = np.asarray([r["per_k"][kk]["wired"]["top1"] - r["per_k"][kk]["places"]["top1"]
                           for r in rows], dtype=float)
        per_nm = np.asarray([np.mean([(r["per_k"][kk]["wired"]["norm_margin"] or 0.0)
                                      - (r["per_k"][kk]["places"]["norm_margin"] or 0.0)
                                      for r in rows if r["key"] == o]) for o in keys])
        per_t1 = np.asarray([np.mean([r["per_k"][kk]["wired"]["top1"] - r["per_k"][kk]["places"]["top1"]
                                      for r in rows if r["key"] == o]) for o in keys])
        ci_nm, ci_t1 = _boot_ci(per_nm), _boot_ci(per_t1)
        out["e3"][kk] = {"n_rows": int(d_nm.size), "n_objects": len(keys),
                         "norm_margin_diff": round(float(d_nm.mean()), 6), "norm_margin_ci": ci_nm,
                         "top1_diff": round(float(d_t1.mean()), 4), "top1_ci": ci_t1,
                         "excludes_zero_norm_margin": bool(ci_nm[0] > 0 or ci_nm[1] < 0),
                         "excludes_zero_top1": bool(ci_t1[0] > 0 or ci_t1[1] < 0)}
        # E4: the retrieval stage
        rk = np.asarray([int(r["rank_true_retrieval"]) for r in rows])
        out["e4"][kk] = {
            "n": int(rk.size),
            "true_rank0_share_of_retrieval": round(float((rk == 0).mean()), 4),
            "true_in_top4_share_of_retrieval": round(float((rk < N_IMPOSTORS).mean()), 4),
            "median_rank_of_40": float(np.median(rk)), "max_rank_of_40": int(rk.max()),
            "mean_impostors_above_true_places": round(float(np.mean(
                [r["per_k"][kk]["places"]["rank"] - 1 for r in rows])), 3),
            "mean_impostors_above_true_wired": round(float(np.mean(
                [r["per_k"][kk]["wired"]["rank"] - 1 for r in rows])), 3)}
        # E5: the credit record, true pairs vs the row's best impostor pair
        for arm in ("places", "wired"):
            acc: Dict[str, Dict[str, List[float]]] = {"true": {}, "impostor": {}}
            for r in rows:
                for kind, key2 in (("true", "rec"), ("impostor", "rec_imp")):
                    rec = r["per_k"][kk][arm].get(key2) or {}
                    a = acc[kind]
                    a.setdefault("mass", []).append(float(rec.get("mass", 0)))
                    a.setdefault("n_matched", []).append(float((rec.get("match") or {}).get("n_matched", 0)))
                    c = rec.get("content") or {}
                    a.setdefault("content_credit", []).append(float(c.get("credit", 0.0)))
                    a.setdefault("content_pairs", []).append(float(c.get("n_pairs", 0)))
                    for name, pc in (rec.get("piece") or {}).items():
                        a.setdefault("credit:" + name, []).append(float(pc.get("credit", 0.0)))
                        a.setdefault("compared:" + name, []).append(float(pc.get("n_credited", 0)))
                        a.setdefault("rels:" + name, []).append(float(pc.get("n_rel_a", 0))
                                                                    + float(pc.get("n_rel_b", 0)))
            out["e5"].setdefault(kk, {})[arm] = {
                kind: {key3: round(float(np.mean(v)), 6) for key3, v in d.items()}
                for kind, d in acc.items()}
    _write("analysis", out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", action="store_true")
    ap.add_argument("--queries", action="store_true")
    ap.add_argument("--landing", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--limit-rows", type=int, default=0)
    ap.add_argument("--ranks", action="store_true")
    ap.add_argument("--rebuild-rows", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args(argv)
    sh = (int(a.shard), int(a.shards))
    if a.gallery:
        gallery(sh)
    if a.queries:
        queries(sh)
    if a.ranks:
        ranks()
    if a.landing:
        landing(sh, int(a.limit_rows))
    if a.rebuild_rows:
        rebuild_rows()
    if a.analyse:
        got = analyse()
        print(json.dumps({"n_rows": got["n_rows"],
                          "top1": {k: {arm: got["e1"][k][arm]["top1"] for arm in got["e1"][k]}
                                   for k in got["e1"]},
                          "norm_margin": {k: {arm: got["e1"][k][arm]["norm_margin"]
                                              for arm in got["e1"][k]} for k in got["e1"]},
                          "e3": {k: {"nm": got["e3"][k]["norm_margin_diff"],
                                     "nm_ci": got["e3"][k]["norm_margin_ci"],
                                     "t1": got["e3"][k]["top1_diff"],
                                     "t1_ci": got["e3"][k]["top1_ci"]} for k in got["e3"]}},
                         indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
