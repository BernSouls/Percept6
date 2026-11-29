"""M38: does the dense wiring help a view land on its stored view-graph?

    python Topology/m38_views.py --gallery [--shard i --shards n]   # 40 held-out objects x 8 views
    python Topology/m38_views.py --queries                          # 8 objects x 5 reserved views
    python Topology/m38_views.py --distance                         # 1c: angle to nearest stored
    python Topology/m38_views.py --landing                          # E1..E4 (one run)

Every rule used here was written down before a number was taken and lives in
`matching/placement_views.py` (the storage ladder, the query set, the metric) and
`matching/placement_join.py` / `matching/joint_mcs.py` (the dense wiring).  This file is a
driver: it builds no descriptor, defines no score, and holds no parameter the shipped path
does not read.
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

from Topology import placement_m23_eth80 as M23                        # noqa: E402
from matching import placement_views as V                             # noqa: E402

OUTDIR = os.path.join(ROOT, "Topology", "results", "placement")
GAL_NPZ = os.path.join(ROOT, "data", "placement_records_m38.npz")
QRY_NPZ = os.path.join(ROOT, "data", "placement_records_m38q.npz")
CACHE = os.path.join(ROOT, ".cache", "placement_m38")
KS = (1, 2, 4, 8)
#: the evaluation objects: the LOWEST-numbered held-out instance of each class, fixed here
#: before any score was taken, so the object set is not chosen by a result.
EVAL_CLASSES = ("apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato")


def _write(name: str, obj: Any) -> str:
    p = os.path.join(OUTDIR, "m38_%s.json" % name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    return p


def held_out() -> List[Dict[str, Any]]:
    """The held-out half (DEV + FRESH): the door was fitted on FIT, never on these."""
    return M23.split_objects("DEV") + M23.split_objects("FRESH")


def eval_objects(held: Sequence[Dict[str, Any]] | None = None) -> List[Dict[str, Any]]:
    held = list(held if held is not None else held_out())
    out = []
    for cls in EVAL_CLASSES:
        cand = [o for o in held if str(o["cls"]) == cls]
        if not cand:
            raise RuntimeError("no held-out object in class %r" % cls)
        out.append(min(cand, key=lambda o: (int(o["key"].split("/")[1]), o["key"])))
    return out


def _path(obj: Dict[str, Any], view: str) -> str:
    ref = str(obj["ref"])
    label = os.path.basename(ref).split("-")[0]
    return os.path.join(os.path.dirname(ref), "%s-%s.png" % (label, view))


# --------------------------------------------------------------------------------- gallery
def gallery(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    """Build (or resume) one record per (held-out object, ladder view) -- 40 x 8 = 320 cells."""
    from matching import placement_joined as JN
    held = held_out()
    views = V.ladder(8)
    jobs = [(str(o["key"]), v, _path(o, v)) for o in held for v in views]
    i, n = shard
    if n > 1:
        jobs = [j for k, j in enumerate(jobs) if k % n == i]
        out = os.path.join("/tmp", "m38_shard_%d.npz" % i)
        prog = os.path.join(CACHE, "progress_%d.json" % i)
    else:
        out, prog = GAL_NPZ, os.path.join(CACHE, "progress.json")
    os.makedirs(CACHE, exist_ok=True)
    info = JN.build_cells(jobs, out, views_labels=views, content="colour_rings",
                          cache_dir=CACHE, progress=prog)
    print(json.dumps(info, indent=1), flush=True)
    if n == 1:
        _write("gallery", info)
    return info


def queries(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    """Build the query records: 8 evaluation objects x the 5 reserved views."""
    from matching import placement_joined as JN
    objs = eval_objects()
    views = list(V.QUERY_VIEWS)
    jobs = [(str(o["key"]), v, _path(o, v)) for o in objs for v in views]
    i, n = shard
    if n > 1:
        jobs = [j for k, j in enumerate(jobs) if k % n == i]
        out, prog = os.path.join("/tmp", "m38q_shard_%d.npz" % i), \
            os.path.join(CACHE, "qprogress_%d.json" % i)
    else:
        out, prog = QRY_NPZ, os.path.join(CACHE, "qprogress.json")
    os.makedirs(CACHE, exist_ok=True)
    info = JN.build_cells(jobs, out, views_labels=views, content="colour_rings",
                          cache_dir=CACHE, progress=prog)
    print(json.dumps(info, indent=1), flush=True)
    if n == 1:
        _write("queries", info)
    return info


# -------------------------------------------------------------------------------- distance
def distance() -> Dict[str, Any]:
    """[1c] Every query's angle to the nearest stored view of ITS OWN object, and separately
    to the nearest stored view of each other object, for every k."""
    held = held_out()
    views_of = {str(o["key"]): list(V.ladder(8)) for o in held}
    out: Dict[str, Any] = {"unit": "degrees, great circle on the view grid",
                           "convention": "name = <polar>-<azimuth> in degrees; "
                                         "000-000 is the pole view",
                           "k": {}, "ladder": V.ladder_table(KS)}
    for k in KS:
        refs = V.ladder(k)
        per: Dict[str, Any] = {"views": refs, "queries": {}}
        for o in eval_objects():
            key = str(o["key"])
            for q in V.QUERY_VIEWS:
                own = [r for r in refs]
                a_own = V.angle_to_nearest(q, own)
                others = {}
                for o2 in held:
                    if str(o2["key"]) == key:
                        continue
                    others[str(o2["key"])] = round(V.angle_to_nearest(q, refs), 2)
                per["queries"]["%s|%s" % (key, q)] = {
                    "deg_own": round(a_own, 2),
                    "deg_other_min": float(min(others.values())) if others else None,
                    "deg_other_median": float(np.median(list(others.values()))) if others else None,
                }
        out["k"][str(k)] = per
    _write("distance", out)
    print(json.dumps({"k": {k: {"views": v["views"]} for k, v in out["k"].items()}}, indent=1),
          flush=True)
    return out


# ============================================================================== the landing
#: [M38] the query views the landing read uses: a fixed subset of `placement_views.QUERY_VIEWS`,
#: chosen before the read for angle coverage (nearest-stored angle at k = 1/2/4/8):
#:   090-022  90 / 22 / 22 / 22      090-112  90 / 90 / 22 / 22
#:   090-292  90 / 68 / 68 / 22      066-153  66 / 66 / 35.5 / 30.3
EVAL_QUERY_VIEWS: Tuple[str, ...] = ("090-022", "066-153")


def _bag_features(cells: Dict[Tuple[str, str], Dict[str, Any]], keys: Sequence[str],
                  views: Sequence[str]) -> Dict[Tuple[str, str], Dict[str, np.ndarray]]:
    """The shipped door's descriptor per (object, view), object-major in `keys`."""
    from matching import placement_bag as BAG
    edges = BAG.load_edges()
    out: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    for k in keys:
        for v in views:
            out[(k, v)] = BAG.describe(cells[(k, v)], edges)
    return out


def _ranked(q_feat: Dict[str, np.ndarray], feats: Sequence[Dict[str, np.ndarray]],
            keys: Sequence[str], n_views: int) -> List[str]:
    from matching import placement_bag as BAG
    sc = BAG.door_scores(q_feat, feats, len(keys), n_views)
    order = np.argsort(-np.asarray(sc), kind="stable")
    return [str(keys[int(j)]) for j in order]


def _score_pair(qpath: str, rpath: str, weight: float) -> Tuple[float, float, Dict[str, Any]]:
    """ONE alignment, TWO numbers: the door as shipped, and the door reading the wiring."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    q_img, q, _s = FE.cell(qpath, "corepair")          # the recipe builds the cells
    r_img, r, _s = FE.cell(rpath, "corepair")
    flags = FE.matcher_flags(weight)
    old = {k: getattr(P, k) for k in flags}
    try:
        for k, v in flags.items():
            setattr(P, k, v)
        qj = getattr(PJ.places_only(q.subgraph), "pre_join", None) or q.subgraph
        rj = getattr(PJ.places_only(r.subgraph), "pre_join", None) or r.subgraph
        wiring = None
        if _PJ_dense(PJ, qj) and _PJ_dense(PJ, rj):
            wiring = (qj, rj)
        c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph),
                      q.sigs, r.sigs, placement_images=(q_img, r_img), dense_wiring=wiring)
        diag = {"n_rel_a": len(PJ.dense_relations(qj)), "n_rel_b": len(PJ.dense_relations(rj)),
                "n_dense_a": len([n for n in q.subgraph.nodes if int(n) >= PJ.DENSE_ID_BASE]),
                "n_dense_b": len([n for n in r.subgraph.nodes if int(n) >= PJ.DENSE_ID_BASE])}
        return float(c.score_shipped), float(c.score_wired), diag
    finally:
        for k, v in old.items():
            setattr(P, k, v)


def _PJ_dense(PJ, graph) -> bool:
    return bool(PJ.dense_relations(graph))


def _angle(qview: str, refs: Sequence[str]) -> float:
    return float(V.angle_to_nearest(qview, refs))


def landing(limit_objects: int = 0, cache: str | None = None,
            shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    """E1..E4: does a view land on its stored view-graph, and does the wiring move it?"""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_records as PR
    from matching.placement_bundle import shipped_weight
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    P.PLACEMENT_DOOR_DENSE_WIRING = False          # the door stays as shipped; the wiring is read
    FE.clear_cells()
    held = held_out()
    keys = [str(o["key"]) for o in held]
    views8 = list(V.ladder(8))
    gcells = PR.load_cells(GAL_NPZ, views8)
    qcells = PR.load_cells(QRY_NPZ, list(V.QUERY_VIEWS))
    path_of = {(str(o["key"]), v): _path(o, v) for o in held for v in views8}
    q_path = {(str(o["key"]), v): _path(o, v) for o in eval_objects() for v in V.QUERY_VIEWS}
    gal_feats = _bag_features(gcells, keys, views8)
    q_feats = _bag_features(qcells, [str(o["key"]) for o in eval_objects()], list(V.QUERY_VIEWS))
    w = float(shipped_weight())

    objs = eval_objects()
    if int(limit_objects) > 0:
        objs = objs[:int(limit_objects)]
    i_s, n_s = shard
    if n_s > 1:
        objs = [o for j, o in enumerate(objs) if j % n_s == i_s]
    store = os.path.join(cache or CACHE, "landing_%d.json" % i_s if n_s > 1
                         else "landing.json")
    done: Dict[str, Any] = {}
    if os.path.exists(store):
        try:
            done = json.load(open(store))
        except Exception:
            done = {}
    mstore = os.path.join(cache or CACHE, "pairs_%d.json" % i_s)
    memo: Dict[Tuple[str, str], Tuple[float, float]] = {}
    if os.path.exists(mstore):
        try:
            memo = {tuple(k.split("|")): (float(v[0]), float(v[1]))
                    for k, v in json.load(open(mstore)).items()}
        except Exception:
            memo = {}
    rows: List[Dict[str, Any]] = list(done.get("rows") or [])
    part = os.path.join(OUTDIR, "m38_landing_partial_%d.json" % i_s)
    if not rows and os.path.exists(part):
        try:
            rows = list(json.load(open(part)).get("rows") or [])
        except Exception:
            rows = []
    seen = {(r["key"], r["qview"], int(r["k"])) for r in rows}
    n_pairs = 0

    def pair(qp: str, rp: str) -> Tuple[float, float]:
        nonlocal n_pairs
        if (qp, rp) not in memo:
            memo[(qp, rp)] = _score_pair(qp, rp, w)[:2]
            n_pairs += 1
            try:
                json.dump({"|".join(k): list(v) for k, v in memo.items()},
                          open(mstore, "w"))
            except Exception:
                pass
        return memo[(qp, rp)]

    for o in objs:
        key = str(o["key"])
        for qv in EVAL_QUERY_VIEWS:
            qpath = q_path[(key, qv)]
            qf = q_feats[(key, qv)]
            for k in KS:
                if (key, qv, k) in seen:
                    continue
                refs = V.ladder(k)
                # ---- E4: the retrieval stage AS SHIPPED (the bag door, max over the k views)
                order = _ranked(qf, [gal_feats[(kk, v)] for kk in keys for v in refs],
                                keys, len(refs))
                rank_true = int(order.index(key)) if key in order else len(order)
                imp = next((c for c in order if c != key), None)
                # ---- the scorer: the true object's k views against the impostor's k views,
                #      both arms out of the SAME alignment (one MCS per pair, two numbers)
                t_p = t_w = float("-inf")
                i_p = i_w = float("-inf")
                for v in refs:
                    a_p, a_w = pair(qpath, path_of[(key, v)])
                    b_p, b_w = pair(qpath, path_of[(imp, v)])
                    t_p, t_w = max(t_p, a_p), max(t_w, a_w)
                    i_p, i_w = max(i_p, b_p), max(i_w, b_w)
                row = {"key": key, "qview": qv, "k": int(k),
                       "deg": round(_angle(qv, refs), 2),
                       "rank_true": rank_true, "impostor": imp,
                       "places_true": round(float(t_p), 9), "places_imp": round(float(i_p), 9),
                       "wired_true": round(float(t_w), 9), "wired_imp": round(float(i_w), 9),
                       "land_places": float(t_p > i_p), "land_wired": float(t_w > i_w),
                       "margin_places": round(float(t_p - i_p), 9),
                       "margin_wired": round(float(t_w - i_w), 9)}
                rows.append(row)
                seen.add((key, qv, k))
                _write("landing_partial_%d" % i_s if n_s > 1 else "landing_partial",
                       {"rows": rows, "pairs": n_pairs})
                print(json.dumps(row), flush=True)
    _write("landing_shard_%d" % i_s if n_s > 1 else "landing",
           {"rows": rows, "pairs": int(n_pairs)})
    out = {"n_rows": len(rows), "n_pairs": int(n_pairs), "rows": rows,
           "note": "E1..E4: M35's statistic plus the population-identity offset; the door is the "
                   "shipped pair score, the wiring arm is the same alignment with the dense "
                   "relations charged and credited"}
    if n_s == 1:
        _write("landing", out)
    return out


# ------------------------------------------------------------------------------- analysis
BINS: Tuple[Tuple[float, float], ...] = ((0, 10), (10, 20), (20, 30), (30, 45), (45, 60),
                                         (60, 90), (90, 181))


def _boot_ci(vals: np.ndarray, resamples: int = 10000, seed: int = 20261118) -> List[float]:
    rng = np.random.default_rng(seed)
    n = vals.size
    idx = rng.integers(0, n, size=(resamples, n))
    m = vals[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def analyse() -> Dict[str, Any]:
    """E1..E4 from the landing rows (no scoring here: this only reads the result file)."""
    rows: List[Dict[str, Any]] = []
    srcs = []
    for name in ("m38_landing.json", "m38_landing_shard_0.json", "m38_landing_shard_1.json",
                 "m38_landing_partial_0.json", "m38_landing_partial_1.json"):
        fp = os.path.join(OUTDIR, name)
        if os.path.exists(fp):
            rows.extend(json.load(open(fp))["rows"])
            srcs.append(name)
    uniq: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for r in rows:
        uniq[(r["key"], r["qview"], int(r["k"]))] = r      # the partials are supersets
    rows = [uniq[k] for k in sorted(uniq)]
    out: Dict[str, Any] = {"n_rows": len(rows), "sources": srcs, "statistic": "top-1 landing of the true object "
                           "over its best impostor; M35's statistic plus the population-identity "
                           "offset", "e1": {}, "e2": {}, "e3": {}, "e4": {}}
    for k in KS:
        rk = [r for r in rows if int(r["k"]) == k]
        if not rk:
            continue
        for arm in ("places", "wired"):
            sel = [r for r in rk]
            landed = np.asarray([r["land_%s" % arm] for r in sel], dtype=float)
            marg = np.asarray([r["margin_%s" % arm] for r in sel], dtype=float)
            bins = []
            for lo, hi in BINS:
                b = [r for r in sel if lo <= float(r["deg"]) < hi]
                if not b:
                    continue
                bins.append({"bin": [lo, hi], "n": len(b),
                             "deg_mean": round(float(np.mean([float(r["deg"]) for r in b])), 1),
                             "top1": round(float(np.mean([r["land_%s" % arm] for r in b])), 4),
                             "margin": round(float(np.mean([r["margin_%s" % arm] for r in b])), 4)})
            out["e1"].setdefault(str(k), {})[arm] = {
                "top1": round(float(landed.mean()), 4), "n": int(landed.size),
                "margin_mean": round(float(marg.mean()), 4),
                "ci_top1": _boot_ci(landed), "bins": bins}
        # ---- E2: the angle at which top-1 falls below 0.5 (cumulative over the angle axis)
        for arm in ("places", "wired"):
            pts = sorted(((float(r["deg"]), float(r["land_%s" % arm])) for r in rk))
            d, y = np.asarray([p[0] for p in pts]), np.asarray([p[1] for p in pts])
            below = None
            for lo in sorted(set(np.round(d, 3))):
                m = d <= lo + 1e-9
                if m.sum() >= 3 and y[m].mean() < 0.5:
                    below = float(lo)
                    break
            out["e2"].setdefault(str(k), {})[arm] = {
                "deg_where_top1_below_0.5": below,
                "note": "the largest angle at which the cumulative top-1 rate is still >= 0.5"
                        if below is not None else "top-1 never falls below 0.5 up to this k's "
                                                  "largest distance"}
        # ---- E3: paired, object-clustered
        diff = np.asarray([float(r["land_wired"]) - float(r["land_places"]) for r in rk])
        keys = sorted({r["key"] for r in rk})
        per_obj = np.asarray([np.mean([float(r["land_wired"]) - float(r["land_places"])
                                       for r in rk if r["key"] == kk]) for kk in keys])
        mm = np.asarray([float(r["margin_wired"]) - float(r["margin_places"]) for r in rk])
        out["e3"].setdefault(str(k), {}).update({
            "n_rows": int(diff.size), "n_objects": len(keys),
            "top1_diff": round(float(diff.mean()), 4),
            "top1_diff_ci": _boot_ci(per_obj) if per_obj.size > 1 else None,
            "margin_diff": round(float(mm.mean()), 4),
            "margin_diff_ci": _boot_ci(mm) if mm.size > 1 else None})
        # ---- E4: the retrieval stage
        rank = np.asarray([int(r["rank_true"]) for r in rk])
        out["e4"][str(k)] = {
            "n": int(rank.size), "top1_share": round(float((rank == 0).mean()), 4),
            "top8_share": round(float((rank < 8).mean()), 4),
            "median_rank": float(np.median(rank)), "max_rank": int(rank.max())}
    for k, arms in out["e1"].items():
        a, b = arms["places"], arms["wired"]
        cross = None
        for i, (ba, bb) in enumerate(zip(a["bins"], b["bins"])):
            if ba["top1"] < bb["top1"] and i > 0 and a["bins"][i - 1]["top1"] >= b["bins"][i - 1]["top1"]:
                cross = b["bins"][i]["bin"]
                break
        out.setdefault("cross", {})[k] = cross
    _write("analysis", out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M38: view-based landing")
    for f in ("gallery", "queries", "distance", "landing", "analyse"):
        ap.add_argument("--" + f, action="store_true")
    ap.add_argument("--max-objects", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args(argv)
    sh = (int(a.shard), int(a.shards))
    if a.gallery:
        gallery(sh)
    if a.queries:
        queries(sh)
    if a.distance:
        distance()
    if a.landing:
        landing(limit_objects=int(a.max_objects), shard=sh)
    if a.analyse:
        res = analyse()
        print(json.dumps({"n_rows": res["n_rows"],
                          "e1": {k: {arm: [v[arm]["top1"], v[arm]["n"]]
                                     for arm in v} for k, v in res["e1"].items()},
                          "e2": res["e2"], "e3": res["e3"], "e4": res["e4"]},
                         indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
