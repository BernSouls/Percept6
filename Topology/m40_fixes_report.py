"""M40: the two Part 1 items whose DONE-condition is a NUMBER, measured on the stored cells.

    python Topology/m40_fixes_report.py --bstar     # item 4: door recall and class AUC, old vs new
    python Topology/m40_fixes_report.py --shape     # item 5: the SHAPE group, old vs new

Read-only with respect to the shipped configuration: every switch is set inside a scope and put
back.  The cells are the committed M39 records (40 held-out objects x 8 stored views, the 8 eval
objects x 5 query views), which is the population M39's door read -- so the old and new numbers
are two readings of the SAME cells.

NO SWEEP: one setting each, the one the flag declares.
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

from matching import placement_views as V                                 # noqa: E402
from Topology import m38_views as M38                                     # noqa: E402
from Topology import m40_eval as E40                                      # noqa: E402

OUTDIR = os.path.join(ROOT, "Topology", "results", "placement")


def _write(name: str, obj: Any) -> str:
    p = os.path.join(OUTDIR, "m40_%s.json" % name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    return p


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a same-class score > a different-class score), ties counted half."""
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    p = pos[:, None]
    n = neg[None, :]
    return float(np.mean((p > n) + 0.5 * (p == n)))


def _cells() -> Dict[str, Any]:
    from matching import placement_records as PR
    views = list(V.ladder(8))
    g = PR.load_cells(E40.M39_GAL, views)
    q = PR.load_cells(E40.M39_QRY, list(V.QUERY_VIEWS))
    keys = [str(o["key"]) for o in E40.held_out()]
    objs = [str(o["key"]) for o in E40.eval_objects()]
    return {"g": g, "q": q, "views": views, "keys": keys, "objs": objs,
            "qviews": list(V.QUERY_VIEWS)}


def _object_scores(score_fn, cells) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """(per query: key -> (n_obj,) scores), class labels, and the true-object index per query."""
    out: Dict[str, Any] = {}
    labels = np.asarray([k.split("/")[0] for k in cells["keys"]])
    for qk in cells["objs"]:
        for qv in cells["qviews"]:
            s = np.asarray(score_fn(cells["q"][(qk, qv)]), dtype=np.float64)
            out["%s|%s" % (qk, qv)] = s
    return out, labels, np.asarray([cells["keys"].index(qk) for qk in cells["objs"]])


def _summarise(scores: Dict[str, Any], labels: np.ndarray, cells) -> Dict[str, Any]:
    pos: List[float] = []
    neg: List[float] = []
    recall8 = 0
    recall1 = 0
    n = 0
    for row, s in scores.items():
        qk, qv = row.split("|")
        j = cells["keys"].index(qk)
        order = np.argsort(-s, kind="stable")
        recall8 += int(j in list(order[:8]))
        recall1 += int(int(order[0]) == j)
        n += 1
        same = labels == labels[j]
        same[j] = False                     # the query's own object is not evidence
        pos.extend(s[same].tolist())
        neg.extend(s[~same].tolist())
    return {"n_queries": n, "recall@1": round(recall1 / max(1, n), 4),
            "recall@8": round(recall8 / max(1, n), 4),
            "class_auc": round(_auc(np.asarray(pos), np.asarray(neg)), 4),
            "n_pos": len(pos), "n_neg": len(neg)}


# ==================================================================================== item 4
def bstar() -> Dict[str, Any]:
    """The door's recall and class AUC, with a*'s edges for b* (old) vs b*'s own (new)."""
    import parameters as P
    from matching import placement_bag as BAG
    cells = _cells()
    keys, views = cells["keys"], cells["views"]

    def make(pop_bstar: bool):
        """The gallery's descriptors ONCE, then one score per query against them."""
        edges = BAG.load_edges(bstar=pop_bstar)
        gf = [BAG.describe(cells["g"][(k, v)], edges, population="places")
              for k in keys for v in views]

        def score(qrec):
            q = BAG.describe(qrec, edges, population="places")
            m = np.asarray([float(np.asarray(BAG.group_scores(q, f, BAG.DOOR_ARM)).ravel()[0])
                            for f in gf])
            return m.reshape(len(keys), len(views)).max(axis=1)
        return score

    out: Dict[str, Any] = {"cells": {"objects": len(keys), "views": len(views),
                                     "queries": len(cells["objs"]) * len(cells["qviews"])},
                           "arm": list(BAG.DOOR_ARM), "statistic":
                               "M35's door statistic (recall@8, class AUC) plus the "
                               "population-identity offset"}
    old_flag = getattr(P, BAG.BSTAR_FLAG, False)
    for name, on in (("old_a_star_edges", False), ("new_b_star_edges", True)):
        P.PLACEMENT_BAG_BSTAR_EDGES = bool(on)
        try:
            sc, labels, _ = _object_scores(make(bool(on)), cells)
            out[name] = _summarise(sc, labels, cells)
        finally:
            P.PLACEMENT_BAG_BSTAR_EDGES = old_flag
    out["delta"] = {k: round(out["new_b_star_edges"][k] - out["old_a_star_edges"][k], 4)
                    for k in ("recall@1", "recall@8", "class_auc")}
    _write("fix_bstar", out)
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1), flush=True)
    return out


# ==================================================================================== item 5
def shape(limit_queries: int = 8) -> Dict[str, Any]:
    """The SHAPE group old vs new, on the two channels that read `graded_matrix`/`curvature_matrix`.

    The shipped BAG door is COLOUR-ONLY and calls neither function, so it cannot move (its blocks
    are histograms).  What the flag moves is (a) the GRADED door's place-level shape similarity and
    (b) the CURVATURE channel the fused door reads.  Both are measured here, on the same cells.
    """
    import parameters as P
    from matching import placement_frontdoor as FD
    from matching import placement_shape as PS
    cells = _cells()
    keys, views, objs = cells["keys"], cells["views"], cells["objs"]
    gallery = [cells["g"][(k, v)] for k in keys for v in views]
    flat = list(gallery)
    out: Dict[str, Any] = {"cells": {"objects": len(keys), "views": len(views)},
                           "note": "the shipped bag door is COLOUR-only and reads neither "
                                   "function: it is unaffected by this flag",
                           "statistic": "M35's class AUC / recall on the shape channels, plus "
                                        "the population-identity offset"}
    old_flag = getattr(P, PS.SHAPE_SPANS_FLAG, False)
    for name, on in (("old", False), ("new", True)):
        P.PLACEMENT_SHAPE_SPANS = bool(on)
        try:
            cv: Dict[str, Any] = {}
            # ONE query view per object (8 queries, fixed order): the curvature channel is a
            # 320-object kernel per query, and the flag's effect is a property of the kernel, not
            # of how many queries read it.  Stated, not swept.
            nv = len(views)
            for qk in objs[:int(limit_queries)]:
                for qv in cells["qviews"][:1]:
                    # the curvature channel needs the records only; the graded door additionally
                    # needs the gallery's pooled PlaceIndex, which the records do not carry.
                    row = np.asarray(PS.curvature_matrix(gallery, [cells["q"][(qk, qv)]])[0],
                                     dtype=np.float64)
                    # `curvature_matrix` answers per GALLERY CELL (object x view); the M35 statistic
                    # is per object, so the object's score is the best of its stored views -- the
                    # same rule the bag door uses to rank objects.
                    per_obj = np.asarray([row[j * nv:(j + 1) * nv].max()
                                          for j in range(len(keys))], dtype=np.float64)
                    cv["%s|%s" % (qk, qv)] = per_obj
            labels = np.asarray([k.split("/")[0] for k in keys])
            out[name] = {"curvature": _summarise(cv, labels, cells)}
        finally:
            P.PLACEMENT_SHAPE_SPANS = old_flag
    out["delta"] = {"curvature_class_auc": round(out["new"]["curvature"]["class_auc"]
                                                 - out["old"]["curvature"]["class_auc"], 4),
                    "curvature_recall@8": round(out["new"]["curvature"]["recall@8"]
                                                - out["old"]["curvature"]["recall@8"], 4)}
    # and the graded place-level form, on the same places: the same-object mean similarity
    for name, on in (("old", False), ("new", True)):
        P.PLACEMENT_SHAPE_SPANS = bool(on)
        try:
            idx = [PS.FIELDS.index(x) for x in ("sharp_x", "sharp_y", "curv_x", "curv_y")]
            A = np.asarray([[float(p.get(f) or 0.0) for f in PS.FIELDS]
                            for r in flat for p in r.get("places", ())], dtype=np.float64)
            owner_all = (np.concatenate([[j] * len(r.get("places", ()))
                                         for j, r in enumerate(flat)]) if A.size
                         else np.zeros(0, dtype=int))
            if A.size:
                # the place-level form is a kernel over PLACES and the gallery holds 161,009 of
                # them; a full matrix is 193 GiB.  The measurement is the same-object gap, so it
                # is taken on a fixed seeded subsample of places (3,000) -- stated, not swept.
                rng0 = np.random.default_rng(20261118)
                keep = np.sort(rng0.choice(A.shape[0], size=min(3000, A.shape[0]), replace=False))
                sub = A[keep][:, idx]
                owner = owner_all[keep]
                # [M40 / 5] the NEW arm names the constitution columns the array holds; the OLD
                # arm keeps the shipped call, which reads the array as the FIELDS prefix
                M = (PS.graded_matrix(sub, sub, columns=idx) if on else PS.graded_matrix(sub, sub))
                same, diff = [], []
                rng = np.random.default_rng(20261118)
                ii = rng.integers(0, M.shape[0], size=200000)
                jj = rng.integers(0, M.shape[0], size=200000)
                v = M[ii, jj]
                same = v[owner[ii] == owner[jj]]
                diff = v[owner[ii] != owner[jj]]
                out.setdefault("place_level", {})[name] = {
                    "same_mean": round(float(np.mean(same)), 6),
                    "diff_mean": round(float(np.mean(diff)), 6),
                    "gap": round(float(np.mean(same) - np.mean(diff)), 6),
                    "n_same": int(same.size), "n_diff": int(diff.size)}
        finally:
            P.PLACEMENT_SHAPE_SPANS = old_flag
    pl = out.get("place_level", {})
    out["delta"]["place_level_gap"] = (round(pl["new"]["gap"] - pl["old"]["gap"], 6)
                                       if "new" in pl and "old" in pl else None)
    _write("fix_shape", out)
    print(json.dumps(out, indent=1), flush=True)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bstar", action="store_true")
    ap.add_argument("--shape", action="store_true")
    ap.add_argument("--limit-shape", type=int, default=8)
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.bstar:
        bstar()
    if a.shape:
        shape(int(a.limit_shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
