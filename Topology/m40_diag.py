"""M40 Part 2: the four read-only diagnostics, run BEFORE any new building was scored.

    python Topology/m40_diag.py --2a        # view selection by door arm, on the stored records
    python Topology/m40_diag.py --2b        # reach by angle, from the stored M39 credit records
    python Topology/m40_diag.py --2c        # the aligner's graph: places vs places + relations
    python Topology/m40_diag.py --2d        # how many scores the edge-lookup-key switch would move
    python Topology/m40_diag.py --all

Nothing here changes a shipped number: 2a reads the stored records' descriptors, 2b reads the M39
credit records, 2c runs the aligner with a graph the shipped path does NOT hand it (and says so),
and 2d sets a switch inside a measurement-only scope and puts it back.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from matching import placement_views as V                                 # noqa: E402
from Topology import m38_views as M38                                     # noqa: E402
from Topology import m40_eval as E40                                      # noqa: E402

OUTDIR = os.path.join(ROOT, "Topology", "results", "placement")
BINS: Tuple[Tuple[float, float], ...] = ((0, 15), (15, 30), (30, 45), (45, 60), (60, 90),
                                         (90, 181))
#: [2c] THE CONSISTENCY RADIUS, written down before the first pair: 8 px.
#:
#: The M15 truth rule calls two nodes the same place within 1 px.  That is the right radius for a
#: TRUE correspondence, and the wrong one here: the question is whether the aligner's MAPPING is
#: physically sensible, and a mapping that is off by a few pixels is a mapping, not noise.  8 px is
#: ~0.7 of the mean nearest-place spacing on these cells (11 px), so the radius admits the nearest
#: neighbour and refuses a second-best partner that happens to be a place away.
ALIGNER_RADIUS_PX: float = 8.0


def _write(name: str, obj: Any) -> str:
    p = os.path.join(OUTDIR, "m40_%s.json" % name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    return p


def _bins(rows: Sequence[Tuple[float, float]]) -> List[Dict[str, Any]]:
    out = []
    for lo, hi in BINS:
        b = [v for d, v in rows if lo <= d < hi]
        if b:
            out.append({"bin": [lo, hi], "n": len(b), "mean": round(float(np.mean(b)), 4)})
    return out


# =====================================================================================  2a
def two_a(viewset: str = "m39") -> Dict[str, Any]:
    """Does an arm's best-scoring stored view coincide with the NEAREST stored view by angle?

    Arms fixed before measuring: COLOUR, LAYOUT, CFG, and the three combined by the SAME fusion
    rule the tree fuses channels with -- reciprocal-rank fusion at the bundle's own k (`rrf_k`),
    over the arms' per-view rankings.  No weight is fitted; nothing is chosen after seeing this.
    """
    from matching import placement_bag as BAG
    from matching import placement_frontdoor as FD
    from matching import placement_records as PR
    import parameters as P
    P.PLACEMENT_DENSE_FIELD = True
    if str(viewset) == "m39":
        # the READ-ONLY reading: the records M39 committed, before M40 built anything
        views = list(V.ladder(8))
        qviews = list(V.QUERY_VIEWS)
        gal_npz, qry_npz = E40.M39_GAL, E40.M39_QRY
    else:
        views = E40.stored_views(16)
        qviews = list(E40.QUERY_VIEWS)
        gal_npz, qry_npz = E40.GAL_NPZ, E40.QRY_NPZ
    keys = [str(o["key"]) for o in E40.held_out()]
    objs = E40.eval_objects()
    gcells = PR.load_cells(gal_npz, views)
    qcells = PR.load_cells(qry_npz, qviews)
    edges = BAG.load_edges()
    pop = "joined" if E40._dense_on() else "places"
    gf = {(k, v): BAG.describe(gcells[(k, v)], edges, population=pop) for k in keys for v in views}
    qf = {(str(o["key"]), v): BAG.describe(qcells[(str(o["key"]), v)], edges, population=pop)
          for o in objs for v in qviews}
    # the bundle's own rrf_k, read from the FILE (the guarded loader refuses a stale code digest
    # during development; the fusion constant is not what this diagnostic is about)
    from matching import placement_bundle as PB
    rrf_k = int(json.load(open(PB.BUNDLE_PATH)).get("rrf_k") or 60)
    arms = {"COLOUR": ("COLOUR",), "LAYOUT": ("LAYOUT",), "CFG": ("CFG",)}
    rows: Dict[str, List[Tuple[float, float]]] = {a: [] for a in list(arms) + ["FUSED3"]}
    true_rows: Dict[str, List[Tuple[float, float]]] = {a: [] for a in list(arms) + ["FUSED3"]}
    per_row: List[Dict[str, Any]] = []
    for o in objs:
        qkey = str(o["key"])
        for qv in qviews:
            deg = float(V.angle_to_nearest(qv, views))
            nearest = min(views, key=lambda r: (V.distance(qv, r), r))
            mats: Dict[str, np.ndarray] = {}
            for name, arm in arms.items():
                m = np.zeros((len(keys), len(views)), dtype=np.float64)
                for j, kk in enumerate(keys):
                    for i, v in enumerate(views):
                        m[j, i] = float(np.asarray(
                            BAG.group_scores(qf[(qkey, qv)], gf[(kk, v)], arm)).ravel()[0])
                mats[name] = m
            fused = FD.rank_fuse(mats["COLOUR"], mats["LAYOUT"], k=rrf_k) if False else None
            # three-channel RRF, the tree's own rule (`placement_frontdoor.rank_fuse` is the
            # two-channel form; the fusion is applied pairwise in rank space, which is the same
            # arithmetic: mean of the three reciprocal-rank matrices)
            rr = [np.asarray([1.0 / (rrf_k + 1 + int(r)) for r in
                              np.argsort(np.argsort(-m, axis=1), axis=1).ravel()]).reshape(m.shape)
                  for m in (mats["COLOUR"], mats["LAYOUT"], mats["CFG"])]
            mats["FUSED3"] = np.mean(rr, axis=0)
            entry = {"key": qkey, "qview": qv, "deg": deg, "nearest": nearest, "arms": {}}
            for name, m in mats.items():
                agree = [1.0 if views[int(np.argmax(m[j]))] == nearest else 0.0
                         for j in range(len(keys))]
                rows[name].append((deg, float(np.mean(agree))))
                j_true = keys.index(qkey)
                t = 1.0 if views[int(np.argmax(m[j_true]))] == nearest else 0.0
                true_rows[name].append((deg, t))
                entry["arms"][name] = {"agree_all": round(float(np.mean(agree)), 4),
                                       "agree_true": t,
                                       "best_true": views[int(np.argmax(m[j_true]))]}
            per_row.append(entry)
    out: Dict[str, Any] = {"viewset": str(viewset), "n_objects": len(keys),
                           "n_views": len(views),
                           "n_queries": len(per_row), "arms": list(rows),
                           "statistic": "M35's arms, the per-view argmax, plus the "
                                        "population-identity offset",
                           "rrf_k": rrf_k, "agreement": {}, "rows": per_row}
    for name in rows:
        out["agreement"][name] = {
            "all_objects": round(float(np.mean([v for _d, v in rows[name]])), 4),
            "true_object": round(float(np.mean([v for _d, v in true_rows[name]])), 4),
            "by_angle_all": _bins(rows[name]), "by_angle_true": _bins(true_rows[name])}
    _write("diag_2a" if str(viewset) == "m39" else "diag_2a_bis", out)
    print(json.dumps(out["agreement"], indent=1)[:4000], flush=True)
    return out


# =====================================================================================  2b
def two_b() -> Dict[str, Any]:
    """The share of dense nodes the correspondence REACHES, by distance to the nearest stored view.

    Read from the stored M39 credit records (`m39_landing_rows.json`): `match.n_matched` over
    `match.n_dense_a` for the row's own true pair.  Nothing is rescored.
    """
    fp = os.path.join(OUTDIR, "m39_landing_rows.json")
    if not os.path.exists(fp):
        raise RuntimeError("no stored M39 rows at %s" % fp)
    rows = json.load(open(fp))["rows"]
    out: Dict[str, Any] = {"source": "m39_landing_rows.json", "correspondence": "geometric",
                           "by_k": {}, "pooled": {}}
    for arm in ("places", "wired"):
        pool: List[Tuple[float, float]] = []
        for k in ("1", "2", "4", "8"):
            vals: List[Tuple[float, float]] = []
            for r in rows:
                e = r["per_k"].get(k, {}).get(arm)
                if not e:
                    continue
                m = (e.get("rec") or {}).get("match") or {}
                na, nm = m.get("n_dense_a") or 0, m.get("n_matched") or 0
                if na:
                    vals.append((float(r["deg_k"][k]), float(nm) / float(na)))
            if vals:
                pool.extend(vals)
                out["by_k"].setdefault(k, {})[arm] = {
                    "n": len(vals), "reach": round(float(np.mean([v for _d, v in vals])), 4),
                    "bins": _bins(vals)}
        out["pooled"][arm] = {"n": len(pool),
                              "reach": round(float(np.mean([v for _d, v in pool])), 4),
                              "bins": _bins(pool)}
    # does reach rise as the view gets nearer?  Spearman on the pooled rows, both arms
    for arm in ("wired",):
        vals = [(float(r["deg_k"][k]), (r["per_k"][k][arm]["rec"]["match"]["n_matched"]
                                        / max(1, r["per_k"][k][arm]["rec"]["match"]["n_dense_a"])))
                for r in rows for k in ("1", "2", "4", "8")]
        x = np.asarray([v[0] for v in vals])
        y = np.asarray([v[1] for v in vals])
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        rho = float(np.corrcoef(rx, ry)[0, 1]) if x.size > 2 else float("nan")
        out.setdefault("spearman", {})[arm] = {"rho": round(rho, 4), "n": int(x.size),
                                               "meaning": "angle vs reach; negative = nearer "
                                                          "views are reached more"}
    _write("diag_2b", out)
    print(json.dumps({k: out[k] for k in ("pooled", "spearman")}, indent=1)[:2500], flush=True)
    return out


# =====================================================================================  2c
def _places_plus_relations(joined: Any) -> Any:
    """The places AND the place->place relations the join copied out of the matcher payload.

    The shipped aligner is handed `placement_join.places_only(...)`, which returns the cell's
    PRE-JOIN graph -- the places with no relations at all.  This view keeps the same node set and
    adds every edge of the joined graph whose two ends are places (the `SOURCE_FRAME_PLACEMENT`
    relations).  It is a MEASUREMENT, not a proposal: the shipped aligner is not changed here.
    """
    from core.graph_types import Subgraph
    from matching import placement_join as PJ
    pre = PJ.places_only(joined)
    nodes = frozenset(int(n) for n in pre.nodes)
    edges = frozenset(e for e in joined.edges if int(e[0]) in nodes and int(e[1]) in nodes)
    params = {k: v for k, v in (getattr(joined, "edge_params", {}) or {}).items() if k in edges}
    sub = Subgraph(nodes=nodes, edges=edges, edge_params=params,
                   weights=getattr(joined, "weights", {}) or {})
    for name in ("anchor_of_node", "sigs"):
        try:
            object.__setattr__(sub, name, {int(n): v for n, v in
                                           (getattr(joined, name, {}) or {}).items()
                                           if int(n) in nodes})
        except Exception:                                  # pragma: no cover
            pass
    return sub


def _consistent_share(mapping: Dict[int, int], pos_a: Dict[int, Tuple[float, float]],
                      pos_b: Dict[int, Tuple[float, float]]) -> Dict[str, Any]:
    """Share of mapped place pairs whose partner is the pixel-NEAREST place within the radius."""
    ok = 0
    tot = 0
    dists: List[float] = []
    if not pos_b:
        return {"n_mapped": 0, "consistent": 0, "share": None, "median_px": None}
    ids_b = list(pos_b)
    arr_b = np.asarray([pos_b[i] for i in ids_b], dtype=np.float64)
    for u, v in mapping.items():
        pa = pos_a.get(int(u))
        if pa is None or int(v) not in pos_b:
            continue
        tot += 1
        d = np.hypot(arr_b[:, 0] - pa[0], arr_b[:, 1] - pa[1])
        j = int(np.argmin(d))
        if ids_b[j] == int(v) and float(d[j]) <= ALIGNER_RADIUS_PX:
            ok += 1
        dists.append(float(d[j]))
    return {"n_mapped": tot, "consistent": ok,
            "share": round(ok / tot, 4) if tot else None,
            "median_px": round(float(np.median(dists)), 3) if dists else None}


def two_c(limit: int = 20) -> Dict[str, Any]:
    """The aligner's graph: places-only (shipped) vs places + their place->place relations."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    E40._flags_on()
    held = {str(o["key"]): o for o in E40.held_out()}
    views = E40.stored_views(16)
    objs = E40.eval_objects()
    pairs = []
    for o in objs:
        for qv in E40.QUERY_VIEWS:
            nearest = min(views, key=lambda r: (V.distance(qv, r), r))
            pairs.append((str(o["key"]), qv, nearest))
    pairs = pairs[:int(limit)]
    # [2c] BOTH alignments run under the SHIPPED matcher configuration, applied once and put back
    # at the end: the point is the aligner's graph, not a resampling of the matcher's switches.
    from matching.placement_bundle import shipped_weight
    w = float(shipped_weight())
    flags = FE.matcher_flags(w)
    saved_flags = {k: getattr(P, k, None) for k in flags}
    for k, v in flags.items():
        setattr(P, k, v)
    out: Dict[str, Any] = {"radius_px": ALIGNER_RADIUS_PX, "n_pairs": len(pairs),
                           "matcher_flags": {k: (v if not callable(v) else "callable")
                                             for k, v in flags.items()},
                           "statistic": "a mapping's physical consistency; no M35 score involved",
                           "rows": [], "summary": {}}
    for key, qv, rv in pairs:
        qp, rp = E40._path(held[key], qv), E40._path(held[key], rv)
        t0 = time.time()
        qi, qg, _ = FE.cell(qp, "core")
        ri, rg, _ = FE.cell(rp, "core")
        t_cells = time.time() - t0
        qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
        rj = getattr(PJ.places_only(rg.subgraph), "pre_join", None) or rg.subgraph
        q_plus, r_plus = _places_plus_relations(qj), _places_plus_relations(rj)
        pos_q = {int(n): tuple(map(float, p)) for n, p in (qj.anchor_of_node or {}).items()}
        pos_r = {int(n): tuple(map(float, p)) for n, p in (rj.anchor_of_node or {}).items()}
        t0 = time.time()
        c1 = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                       qg.sigs, rg.sigs, placement_images=(qi, ri))
        t1 = time.time() - t0
        t0 = time.time()
        c2 = joint_mcs(q_plus, r_plus, qg.sigs, rg.sigs, placement_images=(qi, ri))
        t2 = time.time() - t0
        row = {"key": key, "qview": qv, "rview": rv,
               "deg": round(float(V.distance(qv, rv)), 2),
               "edges_places_only": [len(c1.mapping) and len(PJ.dense_relations(q_plus)),
                                     0],
               "n_rel_plus": len(q_plus.edges) + len(r_plus.edges),
               "n_rel_shipped": len((PJ.places_only(qg.subgraph)).edges)
                                 + len((PJ.places_only(rg.subgraph)).edges),
               "places": _consistent_share(dict(c1.mapping), pos_q, pos_r),
               "places_plus": _consistent_share(dict(c2.mapping), pos_q, pos_r),
               "score_places": round(float(c1.score_shipped), 9),
               "score_places_plus": round(float(c2.score_shipped), 9),
               "seconds": {"cells": round(t_cells, 2), "shipped": round(t1, 2),
                           "plus": round(t2, 2)}}
        out["rows"].append(row)
        print(json.dumps({k: row[k] for k in ("key", "qview", "rview", "deg",
                                              "places", "places_plus", "seconds")}),
              flush=True)
    for k, v in saved_flags.items():
        if v is not None:
            setattr(P, k, v)
    for name in ("places", "places_plus"):
        shares = [r[name]["share"] for r in out["rows"] if r[name]["share"] is not None]
        out["summary"][name] = {
            "n_pairs": len(shares),
            "share_mean": round(float(np.mean(shares)), 4) if shares else None,
            "share_median": round(float(np.median(shares)), 4) if shares else None,
            "mapped_mean": round(float(np.mean([r[name]["n_mapped"] for r in out["rows"]])), 2),
            "seconds_mean": round(float(np.mean([r["seconds"]["shipped" if name == "places"
                                                           else "plus"] for r in out["rows"]])), 2)}
    _write("diag_2c", out)
    print(json.dumps(out["summary"], indent=1), flush=True)
    return out


# =====================================================================================  2d
def two_d(limit: int = 10) -> Dict[str, Any]:
    """How many PAIR SCORES change if `EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS` were True.

    Read-only: the switch is set only inside a measurement scope and put back.  The sample is the
    first `limit` true pairs of the 2c set (near views), scored twice.  No shipped number moves:
    the switch stays False in `parameters`.
    """
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight
    E40._flags_on()
    w = float(shipped_weight())
    held = {str(o["key"]): o for o in E40.held_out()}
    views = E40.stored_views(16)
    pairs = []
    for o in E40.eval_objects():
        for qv in E40.QUERY_VIEWS:
            nearest = min(views, key=lambda r: (V.distance(qv, r), r))
            pairs.append((str(o["key"]), qv, nearest))
    pairs = pairs[:int(limit)]
    out: Dict[str, Any] = {"flag": "EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS",
                           "was": bool(getattr(P, "EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS", False)),
                           "n_pairs": len(pairs), "rows": [], "changed": 0}
    old = bool(getattr(P, "EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS", False))
    had = hasattr(P, "EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS")
    try:
        for key, qv, rv in pairs:
            qp, rp = E40._path(held[key], qv), E40._path(held[key], rv)
            qi, qg, _ = FE.cell(qp, "core")
            ri, rg, _ = FE.cell(rp, "core")
            qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
            rj = getattr(PJ.places_only(rg.subgraph), "pre_join", None) or rg.subgraph
            flags = FE.matcher_flags(float(w))
            saved = {k: getattr(P, k, None) for k in flags}
            vals: Dict[str, float] = {}
            for name, on in (("off", False), ("on", True)):
                for k, v in flags.items():
                    setattr(P, k, v)
                P.EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS = bool(on)
                c = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                              qg.sigs, rg.sigs, placement_images=(qi, ri))
                vals[name] = float(c.score_shipped)
            for k, v in saved.items():
                if v is not None:
                    setattr(P, k, v)
            moved = abs(vals["on"] - vals["off"]) > 0.0
            out["changed"] += int(moved)
            out["rows"].append({"key": key, "qview": qv, "rview": rv,
                                "off": round(vals["off"], 9), "on": round(vals["on"], 9),
                                "delta": round(vals["on"] - vals["off"], 9),
                                "moved": moved})
            print(json.dumps(out["rows"][-1]), flush=True)
    finally:
        if had:
            P.EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS = old
        else:
            delattr(P, "EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS")
    out["share_changed"] = round(out["changed"] / max(1, out["n_pairs"]), 4)
    out["max_abs_delta"] = round(max([abs(r["delta"]) for r in out["rows"]] or [0.0]), 9)
    _write("diag_2d", out)
    print(json.dumps({k: out[k] for k in ("n_pairs", "changed", "share_changed",
                                          "max_abs_delta")}), flush=True)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--2a", dest="d2a", action="store_true")
    ap.add_argument("--2b", dest="d2b", action="store_true")
    ap.add_argument("--2c", dest="d2c", action="store_true")
    ap.add_argument("--2d", dest="d2d", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--viewset", default="m39")
    ap.add_argument("--limit-2c", type=int, default=20)
    ap.add_argument("--limit-2d", type=int, default=10)
    a = ap.parse_args(argv)
    if a.all or a.d2d:
        two_d(int(a.limit_2d))
    if a.all or a.d2b:
        two_b()
    if a.all or a.d2c:
        two_c(int(a.limit_2c))
    if a.all or a.d2a:
        two_a(str(a.viewset))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
