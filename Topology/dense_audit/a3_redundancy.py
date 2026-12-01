"""dense_audit / a3 -- is the dense layer's CONTENT redundant with the sparse places' content?

THE DESCRIPTORS (built from the stored graphs, nothing else -- no scores, no alignment):

    dense   a bag over the DENSE_FIELD nodes' own content: for every dense node, its signature's
            quantized slots, binned and counted into a vocabulary of (class, slot, bin).
    places  the same bag over every NON-dense node (the places: colour, luminance, texture,
            orientation, contours ...).
    both    the two bags concatenated.

Each image's vector is term-frequency, L2-normalised, and two images are compared by cosine.  An
object's score against a query is the MAX over its stored views (the read's own aggregation).

THE DECISION RULE, WRITTEN BEFORE THE RUN: if `dense` reaches the same top-1/MRR/AUC as `places` on
the same 40-object protocol (within the paired bootstrap interval of the difference), the dense layer
is REDUNDANT as content, and only its relations could justify it.  If `dense` is clearly worse than
`places` while `both` is no better than `places`, the dense content adds nothing at all.

    python3 dense_audit/a3_redundancy.py
    python3 dense_audit/a3_redundancy.py --objects 40 --views 1 0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

OUT = os.path.join(ROOT, "Topology", "dense_audit", "a3_redundancy.json")

#: the vocabulary is built from the pool itself, so no outside information enters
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
    FE.clear_cells()


def _terms(path: str) -> Tuple[List[Tuple[str, int, int]], List[Tuple[str, int, int]]]:
    """(dense terms, place terms) of one view: (class, slot, bin) per node signature slot."""
    from matching import placement_frontend as FE
    _img, cell, _side = FE.cell(path, "corepair")
    sigs = cell.sigs
    dense: List[Tuple[str, int, int]] = []
    places: List[Tuple[str, int, int]] = []
    for node, (kind, sig) in sigs.items():
        q = getattr(sig, "quantized", None)
        if not q:
            continue
        cls = str(getattr(sig, "class_", kind))
        for slot, val in enumerate(q):
            try:
                b = int(float(val) * BINS)
            except (TypeError, ValueError):
                continue
            b = 0 if b < 0 else (BINS - 1 if b >= BINS else b)
            (dense if str(kind) == "DENSE_FIELD" else places).append((cls, slot, b))
    return dense, places


def _vec(terms: Sequence[Tuple[str, int, int]], vocab: Dict[Any, int], n: int) -> List[float]:
    v = [0.0] * n
    for t in terms:
        i = vocab.get(t)
        if i is not None:
            v[i] += 1.0
    s = math.sqrt(sum(x * x for x in v))
    return [x / s for x in v] if s > 0 else v


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _metrics(scores: Dict[str, float], query: str, cls_of: Dict[str, str]) -> Dict[str, Any]:
    order = sorted(scores, key=lambda k: (-scores[k], k))
    rank = order.index(query) + 1
    others = [k for k in order if k != query]
    same = [k for k in others if cls_of[k] == cls_of[query]]
    diff = [k for k in others if cls_of[k] != cls_of[query]]

    def auc(pos: Sequence[str], neg: Sequence[str]) -> float:
        if not pos or not neg:
            return float("nan")
        w = 0.0
        for p in pos:
            for q2 in neg:
                w += 1.0 if scores[p] > scores[q2] else (0.5 if scores[p] == scores[q2] else 0.0)
        return w / (len(pos) * len(neg))

    return {"rank": rank, "rr": 1.0 / rank, "top1": float(rank == 1), "top5": float(rank <= 5),
            "auc": auc([query], others), "same_class_auc": auc(same, diff),
            "n_same_class": len(same)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", type=int, default=0)
    ap.add_argument("--views", type=int, default=2, help="how many stored views to MAX over")
    a = ap.parse_args()
    from Topology import m44_read as R
    from matching import placement_frontend as FE
    _setup()
    pool = R.pool_keys(a.objects)
    qv = R.query_view()
    sv = R.stored_views(4)[:max(1, a.views)]
    t0 = time.time()
    bags: Dict[Tuple[str, str], Tuple[Any, Any]] = {}
    for key in pool:
        for view in [qv] + sv:
            bags[(key, view)] = _terms(R._eval()._paths(key, view))
        FE.clear_cells()
    vocab: Dict[Any, int] = {}
    for dense, places in bags.values():
        for t in list(dense) + list(places):
            vocab.setdefault(t, len(vocab))
    n = len(vocab)
    vecs: Dict[Tuple[str, str, str], List[float]] = {}
    for (key, view), (dense, places) in bags.items():
        vecs[(key, view, "dense")] = _vec(dense, vocab, n)
        vecs[(key, view, "places")] = _vec(places, vocab, n)
        combo = [x + y for x, y in zip(vecs[(key, view, "dense")], vecs[(key, view, "places")])]
        s = math.sqrt(sum(x * x for x in combo))
        vecs[(key, view, "both")] = [x / s for x in combo] if s else combo
    cls_of = {k: k.split("/")[0] for k in pool}
    rep: Dict[str, Any] = {"objects": len(pool), "views": sv, "vocab": n,
                           "build_s": round(time.time() - t0, 1), "bags": {}}
    for kind in ("dense", "places", "both"):
        per: Dict[str, Dict[str, Any]] = {}
        for qk in pool:
            scores = {sk: max(_cos(vecs[(qk, qv, kind)], vecs[(sk, v, kind)]) for v in sv)
                      for sk in pool}
            per[qk] = _metrics(scores, qk, cls_of)
        def mean(f: str) -> float:
            vals = [per[k][f] for k in pool if per[k][f] == per[k][f]]
            return sum(vals) / len(vals) if vals else float("nan")
        rep["bags"][kind] = {"top1": mean("top1"), "top5": mean("top5"), "mrr": mean("rr"),
                             "auc": mean("auc"), "same_class_auc": mean("same_class_auc")}
        print("%-7s top1 %.3f  top5 %.3f  MRR %.3f  AUC %.3f  same-class AUC %.3f"
              % (kind, rep["bags"][kind]["top1"], rep["bags"][kind]["top5"],
                 rep["bags"][kind]["mrr"], rep["bags"][kind]["auc"],
                 rep["bags"][kind]["same_class_auc"]))
    #: the correlation between a dense node's slots and its OWNER place's slots -- the direct
    #: redundancy question, measured on the same content the bags use
    from matching import placement_join as PJ
    same, tot = 0.0, 0
    for key in pool[:12]:
        _img, cell, _side = FE.cell(R._eval()._paths(key, qv), "corepair")
        sigs = cell.sigs
        own = PJ._owners(getattr(cell.subgraph, "pre_join", cell.subgraph) or cell.subgraph)
        for d, p in list(own.items())[:400]:
            x, y = sigs.get(d), sigs.get(p)
            if not x or not y:
                continue
            qx, qy = getattr(x[1], "quantized", None), getattr(y[1], "quantized", None)
            if not qx or not qy or len(qx) != len(qy):
                continue
            num = sum(u * v for u, v in zip(qx, qy))
            dx = math.sqrt(sum(u * u for u in qx))
            dy = math.sqrt(sum(v * v for v in qy))
            if dx > 0 and dy > 0:
                same += num / (dx * dy)
                tot += 1
        FE.clear_cells()
    rep["owner_slot_cosine"] = {"mean": (same / tot) if tot else float("nan"), "n": tot}
    print("dense node vs its owner place, slot cosine: %.3f (n=%d)"
          % (rep["owner_slot_cosine"]["mean"], rep["owner_slot_cosine"]["n"]))
    json.dump(rep, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
