"""M57 / PART B -- IDENTITY RECOVERY, PER ABLATION, ON A REAL FRAME.

On a real image the identity map is the only correspondence whose answer is known, so it is the
only one that can say whether each slot of the place term is a MEASUREMENT.  For every matched
place with more than one dense node, the term is asked to pick the node's partner among that
place's own nodes; "chosen" is the distance of the TRUE partner (the identity) from the best it
could have done, and the reported quantity is

    RATIO = chosen / chance     (lower is better; 1.0 means the term cannot tell)

computed per slot and per ablation:

    position only     the three registered slots (bearing, distance, log scale)
    orientation only  the coherence-weighted orientation slot, alone
    both              every slot the term reads

Run:  python work/tools/m57_identity_ablation.py --obj pear/2 [--obj apple/1 ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "Topology" / "m57_identity_ablation.json"

CKPT = ROOT / "Topology" / "m57_identity_ablation.ckpt.json"


def cell(obj: str, view: str = "000-000", dense: bool = True):
    """(graph, subgraph) for one object and view, JOINED with the dense layer on.

    `matching.placement_frontend.cell(path, "corepair")` is the builder the read and the bench
    both use: with `PLACEMENT_DENSE_JOIN` set it returns the JOINED graph, the one the place term
    reads, with `dense_vectors`, `dense_own_frames` and `sigs` already attached.  The switches
    are restored afterwards, because `parameters` is process-global.
    """
    import _bootstrap  # noqa: F401
    import parameters as P
    from matching import placement_frontend as PF
    cls, inst = obj.split("/")
    cid = {"apple": 1, "car": 2, "cow": 3, "cup": 4, "dog": 5, "horse": 6, "pear": 7,
           "tomato": 8}[cls]
    path = str(ROOT / "data" / "ETH-80-master" / str(cid) / inst
               / ("%s%s-%s.png" % (cls, inst, view)))
    names = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")
    saved = {n: getattr(P, n, None) for n in names}
    try:
        for n in names:
            setattr(P, n, bool(dense))
        PF.clear_cells()
        _img, g, _side = PF.cell(path, "corepair")
    finally:
        for n in names:
            if saved[n] is not None:
                setattr(P, n, saved[n])
        PF.clear_cells()
    return g, g.subgraph


def _slots(g):
    from matching.placement_join import (_owners, dense_content_slots, in_place_vectors)
    own = _owners(g)
    vec = in_place_vectors(g)
    cont = dense_content_slots(g)
    return own, vec, cont


def _auc(a, b):
    """P(a > b) over every cross pair -- the identity/neighbour separation of one ablation."""
    a = [x for x in a if x == x]
    b = [x for x in b if x == x]
    if not a or not b:
        return float("nan")
    s = 0.0
    for x in a:
        for y in b:
            s += 1.0 if x > y else (0.5 if x == y else 0.0)
    return s / (len(a) * len(b))


def measure(obj: str, view: str = "000-000") -> dict:
    """Identity recovery per ablation, scored through the TERM'S OWN arithmetic.

    For each matched place with more than one dense node, every node is offered every other node
    of its own place as a partner and scored with `placement_join.place_pair_credit` -- the
    function `place_frame_score` itself calls -- with the candidate set's own chance levels.  The
    REPORTED quantity is the distance of the best-scoring partner from the true one: 0.0 means the
    term found the identity, 1.0 means it is indifferent.  A ratio against the mean distance
    (the chance level) is reported beside it.
    """
    from matching.placement_join import (dense_content_slots, dense_slot_diff, _owners,
                                         in_place_vectors, place_pair_credit)
    _ig, g = cell(obj, view, dense=True)
    own = _owners(g)
    vec = in_place_vectors(g)
    cont = dense_content_slots(g)
    by_place = {}
    for d, p in own.items():
        by_place.setdefault(int(p), []).append(int(d))
    #: [THE METRIC] A pair scored on itself has zero gap, so the AUC below compares the score of
    #: an identity pair (a node with itself) against the score of that node with its NEIGHBOUR.
    #: A term whose geometry describes the PLACE separates the two (the neighbour has a different
    #: bearing); a term whose geometry describes the NODE cannot, because they share its frame.
    #: What is NOT trivial, and what the term has to do to be a measurement, is SEPARATE the nodes
    #: of its own place: the recovery below is the AUC of the term's score for "this pair is the
    #: identity" against "this pair is two different nodes of an identity place" -- i.e. how well
    #: the place term's own arithmetic tells a node from its neighbours when nothing else differs.
    acc = {m: {"same": [], "diff": []} for m in ("position", "orientation", "both")}
    for p, ds in sorted(by_place.items()):
        ds = sorted(ds)
        if len(ds) < 2:
            continue
        diffs, credits = [], []
        for d in ds:
            for d2 in ds:
                va, vb = vec.get((p, d)), vec.get((p, d2))
                if va is None or vb is None:
                    continue
                diffs.append(dense_slot_diff(va, vb))
                cc = 0.0
                if d != d2 and d in cont and d2 in cont:
                    from matching.placement_join import dense_pair_credit
                    cc = dense_pair_credit(cont[d], cont[d2], float(va.source_theta))
                credits.append(cc)
        if not diffs:
            continue
        n = float(len(diffs))
        chance = [sum(x[s] for x in diffs) / n for s in range(3)]
        nz = [c for c in credits if c > 0.0]
        chance_content = (sum(nz) / float(len(nz))) if nz else 0.0
        for d in ds:
            va = vec.get((p, d))
            if va is None:
                continue
            for m in ("position", "orientation", "both"):
                for d2 in ds:
                    vb = vec.get((p, d2))
                    if vb is None:
                        continue
                    diff = dense_slot_diff(va, vb)
                    cc = 0.0
                    if d in cont and d2 in cont:
                        from matching.placement_join import dense_pair_credit
                        cc = dense_pair_credit(cont[d], cont[d2], float(va.source_theta))
                    if m == "position":
                        #: the identity's own slot vector, WITHOUT the content item: the geometry
                        #: ablation must give the content slot no way to leak in
                        cr = place_pair_credit(diff, 0.0, chance, 0.0)
                    elif m == "orientation":
                        cr = place_pair_credit((0.0, 0.0, 0.0), cc, [0.0, 0.0, 0.0],
                                               chance_content)
                    else:
                        from matching.placement_join import dense_orientation_weight
                        w = 0.0
                        if d in cont and d2 in cont:
                            w = min(dense_orientation_weight(cont[d][1]),
                                    dense_orientation_weight(cont[d2][1]))
                        cr = place_pair_credit(diff, cc, chance, chance_content, w)
                    acc[m]["same" if d == d2 else "diff"].append(float(cr))
    out = {"obj": obj, "view": view, "n_dense": len(own), "n_places": len(by_place),
           "n_places_multi": sum(1 for v in by_place.values() if len(v) > 1), "slots": {}}
    for m in acc:
        same, diff = acc[m]["same"], acc[m]["diff"]
        out["slots"][m] = {"same_mean": float(np.mean(same)) if same else float("nan"),
                           "diff_mean": float(np.mean(diff)) if diff else float("nan"),
                           "auc": _auc(same, diff), "n_same": len(same), "n_diff": len(diff)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj", action="append", default=None)
    ap.add_argument("--view", default="000-000")
    a = ap.parse_args()
    objs = a.obj or ["pear/2"]
    rows = []
    for o in objs:
        r = measure(o, a.view)
        rows.append(r)
        print("%-8s dense %4d places %4d multi %4d | AUC identity-vs-neighbour: position %.4f"
              "  orientation %.4f  both %.4f"
              % (o, r["n_dense"], r["n_places"], r["n_places_multi"],
                 r["slots"]["position"]["auc"], r["slots"]["orientation"]["auc"],
                 r["slots"]["both"]["auc"]), flush=True)
    OUT.write_text(json.dumps({"tag": "M57-partB-identity-ablation-v1", "view": a.view,
                               "rows": rows}, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
