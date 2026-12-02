"""dense_audit / a8 -- the cheap gate: does pooling over a place's support beat the dense field?

No alignment, no matcher: every descriptor here is a BAG over one image, compared by cosine, with the
object's score the max over its stored views -- the a3 protocol, so the numbers are comparable with
the 0.639 that a3 measured for the dense bag at one view.

THE THREE DESCRIPTORS.

  dense_nodes   a3's own bag: one term per (class, slot, bin) of every DENSE_FIELD node.  The
                pipeline check -- it should reproduce a3's number.
  dense_places  the M47-REPAIRED dense vector at descriptor level: each PLACE's mean dense
                population (the Part-1 `_dense_place_vectors`), read at its argmax bin per axis.  This
                is "the repaired Part-1 dense bag" the S2 rule is written against.
  place_pool    S2: `perception.pooling.place_pool_bag` -- the place's own support window, pooled at
                three scales, Weber-normalised (P3), with the interior gate (P4) as an arm.

THE RULE, WRITTEN BEFORE THE RUN (the mission's S2 rule, unchanged): `place_pool` passes only if its
AUC at k=1 beats `dense_places` by MORE THAN +0.05.  The shuffle control is part of the report, not
an option: labels are permuted 200 times and the null AUC is printed beside every measured one.

    python3 Topology/dense_audit/a8_pool_gate.py --objects 40 --views 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

OUT = os.path.join(ROOT, "Topology", "dense_audit", "a8_pool_gate.json")
BINS = 8


def _setup() -> None:
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING"):
        setattr(P, n, True)
    P.PLACEMENT_GRADED_POPULATIONS = False
    P.GREY_FORM = "linear"
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    P.PLACEMENT_DENSE_CORRESPONDENCE = "anchor"
    P.PLACEMENT_DENSE_CHARGE_PAIRED = True
    P.PLACEMENT_DENSE_IN_MATCH = False
    FE.clear_cells()


def _bags(key: str, view: str, gate: bool) -> Dict[str, np.ndarray]:
    """The three descriptor vectors of one stored view."""
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    import matching.joint_mcs as JM
    from perception import pooling as PL
    from core.registries import POPULATION_AXES
    img, cell, side = FE.cell(_p(key, view), "corepair")
    sparse = PJ.places_only(cell.subgraph)
    joined = getattr(sparse, "pre_join", None) or cell.subgraph
    sigs = getattr(cell, "sigs", {}) or {}
    #: --- dense_nodes: a3's bag, unchanged
    dim = len(POPULATION_AXES["DENSE_FIELD"]) * BINS
    dn = np.zeros(dim, dtype=np.float64)
    dp = np.zeros(dim, dtype=np.float64)
    for nid, (_cls, sig) in sigs.items():
        q = getattr(sig, "quantized", None)
        if not q or _cls != "DENSE_FIELD":
            continue
        for i, b in enumerate(q):
            prov = getattr(sig, "population", None)
            nb = len(prov[i]) if prov else BINS
            dn[i * BINS + min(BINS - 1, int(round(float(b) * BINS / max(1, nb))))] += 1.0
    #: --- dense_places: the repaired per-place vector
    try:
        vec = JM._dense_place_vectors(joined, sigs, sorted(int(x) for x in sparse.nodes))
    except Exception:
        vec = {}
    for p, (n, axes) in vec.items():
        off = 0
        for i, ax in enumerate(POPULATION_AXES["DENSE_FIELD"]):
            v = np.asarray(axes[i], dtype=np.float64)
            c = int(np.argmax(v))
            dp[off + min(BINS - 1, int(round(c * BINS / max(1, ax.n_bins))))] += 1.0
            off += BINS
    #: --- place_pool: the place's own window at three scales (P3/P4)
    #: POSITIONS come from `side.places` (the graph's own place list); the largest table the tree
    #: keeps.  THE PLACE'S SCALE is its nearest-neighbour spacing in the place set -- the graph does
    #: not carry a per-place scale, `spacing_median` reads 0.0, and a fixed pixel box is exactly what
    #: S4 forbids.  Stated here because it is an input to every pooled reading below.
    pos = [tuple(map(float, xy)) for xy in (getattr(side, "places", ()) or ())]
    arr = np.asarray(pos, dtype=np.float64)
    nn = np.zeros(len(arr), dtype=np.float64)
    if len(arr) > 1:
        for i in range(len(arr)):
            d = np.hypot(arr[:, 0] - arr[i, 0], arr[:, 1] - arr[i, 1])
            d[i] = np.inf
            nn[i] = float(d.min())
    places = []
    for i, (x, y) in enumerate(pos):
        places.append({"x": x, "y": y, "scale": float(nn[i]) if nn[i] > 0 else 4.0})
    pp = PL.place_pool_bag(img, places) if places else np.zeros(7 * BINS)
    out = {}
    for name, v in (("dense_nodes", dn), ("dense_places", dp), ("place_pool", pp)):
        n = float(np.linalg.norm(v))
        out[name] = v / n if n > 0 else v
    return out


def _p(key: str, view: str) -> str:
    from Topology import m43_eval as E
    return E._paths(key, view)


def _metrics(scores: Dict[str, float], truth: str) -> Tuple[int, float, float]:
    order = sorted(scores, key=lambda s: (-scores[s], s))
    rank = order.index(truth) + 1 if truth in order else len(order) + 1
    others = [v for s, v in scores.items() if s != truth]
    auc = (sum(1.0 if scores[truth] > v else (0.5 if scores[truth] == v else 0.0)
               for v in others) / len(others)) if others else 0.5
    return rank, auc, 1.0 / rank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", type=int, default=20)
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--shuffles", type=int, default=200)
    a = ap.parse_args()
    _setup()
    from Topology import m43_eval as E
    pool = E.all_keys()[:int(a.objects)]
    views = ["000-000", "090-000"][:int(a.views)]
    print("pool %d objects, stored views %s, query view 090-022" % (len(pool), views), flush=True)
    t0 = time.time()
    qview = "090-022"
    bags: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for i, key in enumerate(pool):
        bags[key] = {qview: _bags(key, qview, False)}
        for v in views:
            bags[key][v] = _bags(key, v, False)
        if (i + 1) % 5 == 0:
            print("  %d/%d objects, %.1f s" % (i + 1, len(pool), time.time() - t0), flush=True)
    names = ("dense_nodes", "dense_places", "place_pool")
    res: Dict[str, Any] = {"pool": len(pool), "views": views,
                           "seconds": round(time.time() - t0, 1), "k": {}}
    for k in range(1, len(views) + 1):
        use = views[:k]
        print("\nk = %d" % k)
        res["k"][str(k)] = {}
        for name in names:
            top1 = mrr = auc_sum = 0.0
            aucs = []
            per_q: Dict[str, float] = {}
            for q in pool:
                sc = {}
                qb = bags[q][qview][name]
                for s in pool:
                    sc[s] = float(max(float(qb @ bags[s][v][name]) for v in use))
                rank, auc, rr = _metrics(sc, q)
                top1 += 1.0 if rank == 1 else 0.0
                mrr += rr
                auc_sum += auc
                aucs.append(auc)
                per_q[q] = auc
            n = len(pool)
            #: the shuffle control: the same score matrix, labels permuted
            rng = random.Random(20261118)
            null = []
            for _ in range(int(a.shuffles)):
                perm = list(pool)
                rng.shuffle(perm)
                vals = []
                for q, t in zip(pool, perm):
                    sc = {}
                    qb = bags[q][qview][name]
                    for s in pool:
                        sc[s] = float(max(float(qb @ bags[s][v][name]) for v in use))
                    if t in sc:
                        vals.append(_metrics(sc, t)[1])
                if vals:
                    null.append(sum(vals) / len(vals))
            null.sort()
            res["k"][str(k)][name] = {"top1": top1 / n, "mrr": mrr / n, "auc": auc_sum / n,
                                      "per_query_auc": per_q,
                                      "shuffle_mean": sum(null) / len(null) if null else None,
                                      "shuffle_p95": null[int(0.95 * (len(null) - 1))] if null else None}
            got = res["k"][str(k)][name]
            print("  %-13s top-1 %.3f  MRR %.3f  AUC %.3f   shuffle mean %s p95 %s"
                  % (name, got["top1"], got["mrr"], got["auc"],
                     None if got["shuffle_mean"] is None else round(got["shuffle_mean"], 3),
                     None if got["shuffle_p95"] is None else round(got["shuffle_p95"], 3)),
                  flush=True)
    base = res["k"]["1"]["dense_places"]["auc"]
    got = res["k"]["1"]["place_pool"]["auc"]
    #: paired, object-clustered bootstrap over the per-query AUCs
    pa = res["k"]["1"]["dense_places"]["per_query_auc"]
    pb = res["k"]["1"]["place_pool"]["per_query_auc"]
    qs = sorted(pa)
    diffs = [pb[q] - pa[q] for q in qs]
    rng = random.Random(20261118)
    boot = []
    for _ in range(4000):
        s = sum(diffs[rng.randrange(len(diffs))] for _ in range(len(diffs))) / len(diffs)
        boot.append(s)
    boot.sort()
    res["rule"] = {"base_dense_places_auc_k1": base, "place_pool_auc_k1": got,
                   "delta": got - base, "bar": 0.05, "passes": bool(got - base > 0.05),
                   "ci95": [boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]],
                   "n_objects": len(qs)}
    print("paired object bootstrap on the AUC difference: 95%% %s"
          % [round(x, 3) for x in res["rule"]["ci95"]])
    print("\nS2 rule (k=1): place_pool AUC %.3f vs dense_places %.3f -> delta %+.3f, bar +0.05: %s"
          % (got, base, got - base, "PASS" if got - base > 0.05 else "FAIL"))
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
