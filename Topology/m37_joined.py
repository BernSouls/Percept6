"""M37: the joined-population evaluation.  Thin harness -- the descriptor and the layer live
in `matching/`, and nothing here defines a score the shipped path could not compute.

    python Topology/m37_joined.py --build     # 80 objects x 4 views, content + shape + dense
    python Topology/m37_joined.py --census    # before/after census (Builds 4, 5)
    python Topology/m37_joined.py --e1        # E1: joined vs places-alone class AUC
    python Topology/m37_joined.py --e2        # E2: thin objects
    python Topology/m37_joined.py --f1        # F1: quantile vs range bin edges
    python Topology/m37_joined.py --credited  # Build 8: the credited-edge share

Every rate carries n, chance and an object-clustered CI (10,000 resamples, seed 20261118).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from Topology import m26_records as REC                        # noqa: E402

OUT = os.path.join(ROOT, "data", "placement_records_m37.npz")
OUTDIR = os.path.join(ROOT, "Topology", "results", "placement")
REF = "000-000"
VIEWS = ("022-000", "035-045", "045-180")
HARD = ("035-045", "045-180")
SEED = 20261118
RESAMPLES = 10000


def _write(name: str, obj: Any) -> str:
    p = os.path.join(OUTDIR, "m37_%s.json" % name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    return p


def _set_dense(on: bool) -> None:
    import parameters as P
    from matching import placement_frontend as FE
    P.PLACEMENT_DENSE_FIELD = bool(on)
    P.PLACEMENT_DENSE_JOIN = bool(on)
    FE.clear_cells()


# ----------------------------------------------------------------------------------- build
def build(shard: Tuple[int, int] = (0, 1)) -> Dict[str, Any]:
    from matching import placement_joined as JN
    objs = REC.objects()
    jobs = [(str(o["key"]), v, REC.path_of(o, v)) for o in objs for v in (REF, *VIEWS)]
    _set_dense(True)
    i, n = shard
    if n > 1:
        jobs = [j for k, j in enumerate(jobs) if k % n == i]
        out = os.path.join("/tmp", "m37_shard_%d.npz" % i)
        prog = os.path.join(".cache", "placement_m37", "progress_%d.json" % i)
    else:
        out, prog = OUT, os.path.join(".cache", "placement_m37", "progress.json")
    info = JN.build_cells(jobs, out, views_labels=[REF, *VIEWS], progress=prog)
    print(json.dumps(info, indent=1))
    _write("build", info)
    return info


# ---------------------------------------------------------------------------------- census
def census() -> Dict[str, Any]:
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import placement_edges as PE
    frames = [REC.path_of(o, "035-045") for o in REC.objects()[:4]]
    rows = []
    for path in frames:
        _set_dense(False)
        img, g, side = FE.cell(path, "m37census")
        before = PJ.census(g.subgraph, g.sigs)
        before_deg = PJ._place_degree(g.subgraph, PJ.place_nodes(g.subgraph, g.sigs))
        _set_dense(True)
        img, g, side = FE.cell(path, "m37census")
        after = PJ.census(g.subgraph, g.sigs)
        extra = FE.cell_extra(path, "m37census")
        st = extra.get("join") or {}
        places = PJ.place_nodes(g.subgraph, g.sigs)
        pay = sorted({int(k[0]) for k in side.payload} | {int(k[1]) for k in side.payload})
        pos = {int(n): (float(a[0]), float(a[1])) for n, a in g.subgraph.anchor_of_node.items()
               if a}
        theta, _src = PE.node_frames_keypoint_then_field(g.subgraph, img)
        scales = PE.scale_map(g.subgraph)
        f = extra.get("field")
        zero = PJ.explain_zero_dense(g.subgraph, pay, pos, list(f.nodes), dict(theta),
                                     dict(scales))
        fr = [n for n in places if n not in theta]
        rows.append({
            "frame": os.path.basename(path),
            "before": {"n_nodes": before["n_nodes"], "n_edges": before["n_edges"],
                       "degree_zero": before["degree_zero"],
                       "place_degree": before_deg["all"],
                       "by_lens": before["by_lens"], "by_edge_type": before["by_edge_type"]},
            "after": {"n_nodes": after["n_nodes"], "n_edges": after["n_edges"],
                      "degree_zero": after["degree_zero"],
                      "by_lens": after["by_lens"], "by_edge_type": after["by_edge_type"],
                      "by_edge_class_pair": after["by_edge_class_pair"]},
            "place_degree_split": st.get("place_degree_split"),
            "n_place_place_edges": st.get("n_place_place_edges"),
            "n_dense": st.get("n_dense"),
            "place_lens_nodes": len(places),
            "payload_places": len(pay),
            "payload_missing": sorted(set(places) - set(pay)),
            "n_place_lens_without_frame": len(fr),
            "n_payload_missing_without_frame": len([n for n in set(places) - set(pay)
                                                    if n not in theta]),
            "zero_dense_explain": {k: v for k, v in zero.items() if k != "ids"},
            "refusals": {"no_place": st.get("n_refused_no_place"),
                         "no_frame": st.get("n_refused_no_frame")},
            "frame_sources": st.get("place_frame_sources"),
        })
        print(json.dumps({k: rows[-1][k] for k in ("frame", "payload_places", "place_lens_nodes",
                                                   "zero_dense_explain")}), flush=True)
    _write("census", {"frames": rows})
    return {"frames": rows}


# --------------------------------------------------------------------------------- packages
def _load(views: Sequence[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    from matching import placement_records as PR
    return PR.load_cells(OUT, list(views))


def _feats(keys, cells, view, edges, population) -> List[Dict[str, np.ndarray]]:
    from matching import placement_bag as BAG
    return [BAG.describe(cells[(k, view)], edges, population=population) for k in keys]


def _boot(diff: np.ndarray, resamples: int = RESAMPLES, seed: int = SEED) -> List[float]:
    rng = np.random.default_rng(seed)
    n = diff.size
    idx = rng.integers(0, n, size=(resamples, n))
    m = diff[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _class_auc(M: np.ndarray, cls: Sequence[str]) -> Tuple[float, np.ndarray]:
    """M35's own statistic, unchanged: per query, own object excluded, pairwise AUC."""
    n = M.shape[0]
    hits = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        same = np.asarray([j != i and cls[j] == cls[i] for j in range(n)])
        other = np.asarray([cls[j] != cls[i] for j in range(n)])
        if not same.any() or not other.any():
            continue
        v = M[i]
        r = np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(np.float64) + 1.0
        hits[i] = (r[same].mean() - (same.sum() + 1.0) / 2.0) / float(other.sum())
    ok = np.isfinite(hits)
    return float(hits[ok].mean()), hits


def _matrix(q, ref, arm, weighting) -> np.ndarray:
    from matching import placement_bag as BAG
    n = len(q)
    M = np.zeros((n, n))
    bs = BAG.blocks_of(arm) if weighting == "block" else None
    for i in range(n):
        for j in range(n):
            if bs is not None:
                M[i, j] = float(np.mean([q[i][b] @ ref[j][b] for b in bs]))
            else:
                M[i, j] = float(np.mean([np.mean([q[i][b] @ ref[j][b] for b in BAG.GROUPS[g]])
                                         for g in arm]))
    return M


def e1() -> Dict[str, Any]:
    from matching import placement_bag as BAG
    objs = REC.objects()
    keys = [str(o["key"]) for o in objs]
    cls = [str(o["cls"]) for o in objs]
    edges = BAG.load_edges()
    cells = _load([REF, *VIEWS])
    out: Dict[str, Any] = {"objects": len(keys), "chance_auc": 0.5, "views": {},
                          "edge_ruler": os.path.basename(BAG.EDGES_PATH)}
    for pop in ("places", "joined"):
        ref = _feats(keys, cells, REF, edges, pop)
        for v in VIEWS:
            q = _feats(keys, cells, v, edges, pop)
            per: Dict[str, Any] = {}
            for arm_name, arm in BAG.ARMS.items():
                w = BAG.WEIGHTING.get(arm_name, BAG.DEFAULT_WEIGHTING)
                M = _matrix(q, ref, arm, w)
                auc, hits = _class_auc(M, cls)
                per[arm_name] = {"auc": auc, "ci": _boot(hits[np.isfinite(hits)]),
                                 "n": int(np.isfinite(hits).sum())}
                print("  %-6s %-14s %-12s AUC %.4f CI[%.4f,%.4f]"
                      % (pop, v, arm_name, auc, per[arm_name]["ci"][0],
                         per[arm_name]["ci"][1]), flush=True)
            out["views"].setdefault(v, {})[pop] = per
    _write("e1", out)
    return out


def e2(thin: int = 40) -> Dict[str, Any]:
    from matching import placement_bag as BAG
    objs = REC.objects()
    keys = [str(o["key"]) for o in objs]
    cls = [str(o["cls"]) for o in objs]
    edges = BAG.load_edges()
    cells = _load([REF, *VIEWS])
    n_pl = np.asarray([len(cells[(k, "035-045")]["places"]) for k in keys])
    idx = np.flatnonzero(n_pl < int(thin))
    out: Dict[str, Any] = {"thin_threshold": int(thin), "n_thin": int(idx.size),
                          "n_all": len(keys), "places_min": int(n_pl.min()),
                          "places_median": float(np.median(n_pl)), "per_view": {}}
    if idx.size < 3:
        out["note"] = "fewer than 3 thin objects: no rate reported"
        _write("e2", out)
        return out
    sub_keys = [keys[i] for i in idx]
    sub_cls = [cls[i] for i in idx]
    for pop in ("places", "joined"):
        # the occupancy the mission asks for: what the descriptor SEES of a thin object.
        # before = places only (one node per place); after = places + dense nodes.
        ref0 = _feats(sub_keys, cells, REF, edges, pop)
        blocks = sorted(ref0[0])
        mass = np.asarray([[float(np.abs(f[b]).sum()) for b in blocks] for f in ref0])
        n_nodes = [len(cells[(k, REF)]["places"])
                   + (len(cells[(k, REF)].get("dense") or ()) if pop == "joined" else 0)
                   for k in sub_keys]
        out.setdefault("occupancy", {})[pop] = {
            "nodes_mean": float(np.mean(n_nodes)),
            "nodes_min": int(min(n_nodes)),
            "nodes_per_place": float(np.mean([n / max(len(cells[(k, REF)]["places"]), 1)
                                             for n, k in zip(n_nodes, sub_keys)])),
            "blocks_nonzero_mean": float(np.mean([(m > 0).sum() for m in mass])),
            "blocks_total": int(len(blocks)),
            "mass_mean": float(np.mean([m.sum() for m in mass])),
            "mass_per_node": float(np.mean([m.sum() for m in mass]) / max(np.mean(n_nodes), 1.0)),
        }
        ref = _feats(sub_keys, cells, REF, edges, pop)
        for v in HARD:
            q = _feats(sub_keys, cells, v, edges, pop)
            M = _matrix(q, ref, BAG.ARMS["ALL"], BAG.WEIGHTING.get("ALL", "block"))
            auc, hits = _class_auc(M, sub_cls)
            out["per_view"].setdefault(v, {})[pop] = {
                "auc": auc, "ci": _boot(hits[np.isfinite(hits)]),
                "n": int(np.isfinite(hits).sum())}
            print("  E2 %-6s %-10s AUC %.4f n=%d" % (pop, v, auc, idx.size), flush=True)
    _write("e2", out)
    return out


def f1() -> Dict[str, Any]:
    """F1: the joined population under RANGE bin edges instead of QUANTILE edges."""
    from matching import placement_bag as BAG
    objs = REC.objects()
    keys = [str(o["key"]) for o in objs]
    cls = [str(o["cls"]) for o in objs]
    q_edges = BAG.load_edges()
    edges = json.loads(json.dumps(q_edges))
    q = edges["q"]
    # the RANGE ruler: every block's edges become its own span, ten equal bins
    for name in ("L1", "scale", "radial", "d2"):
        e = np.asarray(q[name], dtype=float)
        q[name] = np.linspace(float(e[0]), float(e[-1]), len(e)).tolist()
    for name in ("ab",):
        for j in range(len(q[name])):
            e = np.asarray(q[name][j], dtype=float)
            q[name][j] = np.linspace(float(e[0]), float(e[-1]), len(e)).tolist()
    cells = _load([REF, *VIEWS])
    out: Dict[str, Any] = {"views": {}, "ruler": "range (equal-width over the quantile file's own span)"}
    for pop in ("places", "joined"):
        ref = _feats(keys, cells, REF, edges, pop)
        for v in HARD:
            qq = _feats(keys, cells, v, edges, pop)
            M = _matrix(qq, ref, BAG.ARMS["ALL"], BAG.WEIGHTING.get("ALL", "block"))
            auc, hits = _class_auc(M, cls)
            out["views"].setdefault(v, {})[pop] = {"auc": auc,
                                                  "ci": _boot(hits[np.isfinite(hits)])}
            print("  F1 %-6s %-10s AUC %.4f" % (pop, v, auc), flush=True)
    _write("f1", out)
    return out


# ------------------------------------------------------------------------------ Build 8
def credited() -> Dict[str, Any]:
    """How much of the door's credit went to edges that touch a dense node."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    from core.types import EdgeType

    pairs = [("data/ETH-80-master/1/1/apple1-035-045.png",
              "data/ETH-80-master/1/1/apple1-022-000.png"),
             ("data/ETH-80-master/1/1/apple1-035-045.png",
              "data/ETH-80-master/1/2/apple2-035-045.png"),
             ("data/ETH-80-master/4/1/cup1-035-045.png",
              "data/ETH-80-master/4/2/cup2-035-045.png")]
    out: List[Dict[str, Any]] = []
    for qp, rp in pairs:
        _set_dense(True)
        q_img, q, q_side = FE.cell(qp, "m37cred")
        r_img, r, r_side = FE.cell(rp, "m37cred")

        class _NoField(object):
            """a field with no nodes: the join adds the place<->place payload and nothing else."""
            nodes: tuple = ()
        from matching.placement_bundle import shipped_weight
        flags = FE.matcher_flags(shipped_weight())
        old = {k: getattr(P, k) for k in flags}
        try:
            for k, v in flags.items():
                setattr(P, k, v)
            joined = joint_mcs(q.subgraph, r.subgraph, q.sigs, r.sigs,
                               placement_images=(q_img, r_img))
            po = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph),
                           q.sigs, r.sigs, placement_images=(q_img, r_img))
        finally:
            for k, v in old.items():
                setattr(P, k, v)
        # the third arm the mission asks for: the joined graph with the dense nodes' edges
        # EXCLUDED -- the payload place<->place relations stay, the layer's edges go.
        nq, _ = PJ.join(PJ.places_only(q.subgraph), q_img, q.sigs, field_=_NoField(),
                        place_payload=q_side.payload)
        nr, _ = PJ.join(PJ.places_only(r.subgraph), r_img, r.sigs, field_=_NoField(),
                        place_payload=r_side.payload)
        excl = joint_mcs(nq, nr, q.sigs, r.sigs, placement_images=(q_img, r_img))
        mp = joined.mapping
        # the door's presence test, re-derived read-only: a relation is CREDITED if the same
        # (endpoint, endpoint, type) triple exists in the gallery under the mapping, in either
        # orientation.  Both orientations are indexed, so the share is an UPPER bound on the
        # directed types and exact for the undirected ones -- stated as an upper bound.
        b_index = set()
        for a1, b1, t1 in r.subgraph.edges:
            b_index.add((int(a1), int(b1), t1))
            b_index.add((int(b1), int(a1), t1))
        tot = 0
        dense_touched = 0
        by_type = {}
        for x, y, et in q.subgraph.edges:
            u, v = mp.get(x), mp.get(y)
            if u is None or v is None:
                continue
            if (int(u), int(v), et) not in b_index:
                continue
            tot += 1
            d = int(x) >= PJ.DENSE_ID_BASE or int(y) >= PJ.DENSE_ID_BASE
            dense_touched += int(d)
            key_t = str(getattr(et, "name", et))
            by_type.setdefault(key_t, [0, 0])
            by_type[key_t][0] += 1
            by_type[key_t][1] += int(d)
        out.append({"q": os.path.basename(qp), "r": os.path.basename(rp),
                    "score_joined_graph": float(joined.score_shipped),
                    "score_places_only": float(po.score_shipped),
                    "score_dense_edges_excluded": float(excl.score_shipped),
                    "delta": float(joined.score_shipped) - float(po.score_shipped),
                    "credited_edges": tot,
                    "credited_touching_dense": dense_touched,
                    "share_touching_dense": (float(dense_touched) / float(tot)) if tot else 0.0,
                    "by_type": {kk: {"credited": vv[0], "dense": vv[1]}
                                for kk, vv in sorted(by_type.items())}})
        print(json.dumps({k: out[-1][k] for k in ("q", "r", "score_joined_graph",
                                                  "score_places_only", "delta",
                                                  "share_touching_dense")}), flush=True)
    _write("credited", {"pairs": out})
    return {"pairs": out}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M37: the joined-population evaluation")
    for flag in ("build", "census", "e1", "e2", "f1", "credited"):
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args(argv)
    if a.build:
        build((int(a.shard), int(a.shards)))
    if a.census:
        census()
    if a.e1:
        e1()
    if a.e2:
        e2()
    if a.f1:
        f1()
    if a.credited:
        credited()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
