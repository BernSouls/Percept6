"""M43 / 1e + Part 3: what the content prune does to the MATCHING, and the four controls.

    python Topology/m43_fidelity.py --survival --shard 0/1     # 1e(a)-(d), resumable
    python Topology/m43_fidelity.py --controls --shard 0/1     # C1-C4, resumable
    python Topology/m43_fidelity.py --analyse

WHAT 1e MEASURES, AND HOW.  For each pair: the UNPRUNED alignment (both flags off) gives the
reference mapping and score; then the candidate mask is built for a grid of (k, m) and, for every
matched pair, survival is read two ways -- STRICT (the mask holds the matched pair) and TIE-AWARE
(the mask holds it, or holds a partner whose graded similarity is at least the matched pair's, which
is the reading that does not punish the prune for choosing an equally good partner).  The pruned run
is then scored on the same pair, so the score difference and the seconds per pair are measured, not
inferred.

THE PAIRS ARE NOT THE EVALUATION SET.  They are DEV objects (apple/10, car/10, cow/10, pear/... ),
never a FRESH object, and the (k, m) written down in `parameters/_text.py` were fixed before this
script ran.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

OUTDIR = os.path.join(ROOT, ".cache", "m43_fidelity")

#: TUNING pairs: DEV objects, two views each, never a FRESH (evaluation) object.
PAIRS = (
    ("apple/10", "000-000", "apple/10", "022-000"),
    ("apple/10", "000-000", "apple/10", "090-045"),
    ("car/10", "000-000", "car/10", "022-000"),
    ("cow/10", "000-000", "cow/10", "035-045"),
    ("apple/10", "000-000", "car/10", "022-000"),
    ("apple/10", "000-000", "pear/2", "022-000"),
)
KS = (8,)
MS = (0, 24, 64, 128)


_OBJECTS: Dict[str, Any] = {}


def _object_index() -> Dict[str, Any]:
    global _OBJECTS
    if not _OBJECTS:
        from Topology import m38_views as M38
        for o in M38.M23.split_objects("DEV") + M38.M23.split_objects("FRESH"):
            _OBJECTS[str(o["key"])] = o
    return _OBJECTS


def _path(key: str, view: str) -> str:
    """The file for (object, view).  The key is not the file name (`car/4` is `car11-*`), so the
    path comes from the record's own reference image."""
    obj = _object_index()[key]
    ref = str(obj["ref"])
    label = os.path.basename(ref).split("-")[0]
    d = os.path.dirname(ref)
    return os.path.join(d if os.path.isabs(d) else os.path.join(ROOT, d), "%s-%s.png" % (label, view))


def _flags(dense: bool = True) -> None:
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    P.PLACEMENT_DENSE_FIELD = dense
    P.PLACEMENT_DENSE_JOIN = dense
    P.PLACEMENT_DOOR_DENSE_WIRING = dense
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)


def _run(a_key, a_view, b_key, b_view, *, prune: bool, k: int = 8, m: int = 24,
         sparse: bool = True):
    import parameters as P
    from matching import placement_frontend as FE
    import matching.joint_mcs as JM
    _flags(True)
    P.MATCH_PRUNE_BY_CONTENT = prune
    P.MATCH_PRUNE_TOP_K = k
    P.MATCH_PRUNE_DENSE_TOP_M = m
    P.MATCH_ALIGN_SPARSE = sparse
    ia, ga, _ = FE.cell(_path(a_key, a_view), "core")
    ib, gb, _ = FE.cell(_path(b_key, b_view), "core")
    t0 = time.time()
    c = JM.joint_mcs(ga.subgraph, gb.subgraph, ga.sigs, gb.sigs, placement_images=(ia, ib))
    dt = time.time() - t0
    return {"score": float(c.score_shipped), "mapping": {int(x): int(y) for x, y in c.mapping.items()},
            "seconds": round(dt, 2), "mapped": len(c.mapping),
            "nodes": [len(ga.subgraph.nodes), len(gb.subgraph.nodes)],
            "prune": JM.prune_stats() if prune else None, "_g": (ga, gb, ia, ib)}


def _node_sim(ga, gb, u: int, v: int) -> float:
    """The matcher's own node similarity for a pair (the number the prune ranks and scores with)."""
    from memory.cores import _sig_similarity
    x, y = ga.sigs.get(u), gb.sigs.get(v)
    if x is None or y is None or x[0] != y[0]:
        return 0.0
    return float(_sig_similarity(x[1], y[1]))


def survival(cells, mapping: Dict[int, int], k: int, m: int) -> Dict[str, Any]:
    """Strict and tie-aware survival of one mapping in one candidate mask."""
    import numpy as np
    import matching.joint_mcs as JM
    from matching.placement_join import _owners
    ga, gb = cells
    na = [int(n) for n in ga.subgraph.nodes]
    nb = [int(n) for n in gb.subgraph.nodes]
    mask = JM.candidate_mask(ga.sigs, gb.sigs, na, nb, k,
                             owners_a=_owners(ga.subgraph), owners_b=_owners(gb.subgraph),
                             dense_top_m=m)
    ia_i = {u: i for i, u in enumerate(na)}
    jb_j = {v: j for j, v in enumerate(nb)}
    strict = tie = 0
    for u, v in mapping.items():
        i, j = ia_i.get(u), jb_j.get(v)
        if i is None or j is None:
            continue
        if mask[i, j]:
            strict += 1
            tie += 1
            continue
        s = _node_sim(ga, gb, u, v)
        row = np.nonzero(mask[i])[0]
        best = 0.0
        for jj in row.tolist():
            val = _node_sim(ga, gb, u, nb[jj])
            if val > best:
                best = val
        if best >= s - 1e-12:
            tie += 1
    n = max(1, len(mapping))
    return {"n": len(mapping), "strict": strict / n, "tie": tie / n,
            "candidates": int(mask.sum()), "of_pairs": int(mask.size)}


def job_survival(shard: Tuple[int, int]) -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    i, n = shard
    fp = os.path.join(OUTDIR, "survival_shard%d.jsonl" % i)
    done = set()
    if os.path.exists(fp):
        with open(fp) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["pair_id"])
                except Exception:
                    pass
    with open(fp, "a") as fh:
        for idx, (a_key, a_view, b_key, b_view) in enumerate(PAIRS):
            if idx % n != i % n:
                continue
            pid = "%s %s vs %s %s" % (a_key, a_view, b_key, b_view)
            if pid in done:
                continue
            base = _run(a_key, a_view, b_key, b_view, prune=False)
            ga, gb, ia, ib = base.pop("_g")
            rec = {"pair_id": pid, "unpruned": {kk: base[kk] for kk in
                                                ("score", "seconds", "mapped", "nodes")}}
            for m in MS:
                for k in KS:
                    s = survival((ga, gb), base["mapping"], k, m)
                    s["k"], s["m"] = k, m
                    rec.setdefault("survival", []).append(s)
            pruned = _run(a_key, a_view, b_key, b_view, prune=True, k=KS[0], m=MS[0])
            rec["pruned_k8_m0"] = {kk: pruned[kk] for kk in ("score", "seconds", "mapped")}
            pruned = _run(a_key, a_view, b_key, b_view, prune=True, k=KS[0], m=24)
            rec["pruned_k8_m24"] = {kk: pruned[kk] for kk in ("score", "seconds", "mapped")}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(pid, "done", flush=True)


# ------------------------------------------------------------------------------- Part 3 controls
def controls(shard: Tuple[int, int]) -> None:
    """C1 topology permuted, C2 content corrupted, C3 same view wins, C4 self match is the maximum."""
    import parameters as P
    from matching import placement_frontend as FE
    import matching.joint_mcs as JM
    os.makedirs(OUTDIR, exist_ok=True)
    fp = os.path.join(OUTDIR, "controls.jsonl")
    objs = ("apple/4", "car/2", "cow/1", "cup/3", "dog/10")
    others = {"apple/4": "apple/8", "car/2": "car/4", "cow/1": "cow/5",
              "cup/3": "cup/8", "dog/10": "dog/6"}
    i, n = shard
    done = set()
    if os.path.exists(fp):
        with open(fp) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["object"])
                except Exception:
                    pass
    with open(fp, "a") as fh:
        for idx, key in enumerate(objs):
            if idx % n != i % n or key in done:
                continue
            _flags(True)
            P.MATCH_PRUNE_BY_CONTENT = True
            P.MATCH_PRUNE_TOP_K = 8
            P.MATCH_PRUNE_DENSE_TOP_M = 24
            P.MATCH_ALIGN_SPARSE = True
            ia, ga, _ = FE.cell(_path(key, "035-045"), "core")
            ib, gb, _ = FE.cell(_path(key, "045-090"), "core")
            ic, gc, _ = FE.cell(_path(others[key], "035-045"), "core")

            def sc(g1, g2, i1, i2):
                return float(JM.joint_mcs(g1.subgraph, g2.subgraph, g1.sigs, g2.sigs,
                                          placement_images=(i1, i2)).score_shipped)
            rec = {"object": key, "impostor": others[key]}
            rec["self"] = sc(ga, ga, ia, ia)
            rec["same_view_other_object"] = sc(gc, gc, ic, ic)
            rec["cross_view"] = sc(ga, gb, ia, ib)
            rec["cross_view_same_object"] = rec["cross_view"]
            rec["cross_object"] = sc(ga, gc, ia, ic)
            rec["topology_permuted"] = sc(_permute_topology(ga), gb, ia, ib)
            rec["content_corrupted"] = sc(_corrupt(ga), gb, ia, ib)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(key, rec, flush=True)


def _permute_topology(g):
    """C1: the same nodes and the same content per node id, with the node ids permuted inside the
    graph (so every relation and every anchor now sits on a different node).  Content is keyed by
    id and is NOT permuted: what moves is the topology."""
    import copy
    from types import SimpleNamespace
    import numpy as np
    old = sorted(int(x) for x in g.subgraph.nodes)
    rng = np.random.default_rng(20261118)
    order = rng.permutation(len(old))
    pi = {u: old[order[k]] for k, u in enumerate(old)}
    sg = copy.copy(g.subgraph)
    sg.nodes = frozenset(pi[u] for u in old)
    sg.edges = frozenset((pi[int(x)], pi[int(y)], t) for x, y, t in g.subgraph.edges)
    sg.edge_params = {(pi[int(x)], pi[int(y)], t): v
                      for (x, y, t), v in g.subgraph.edge_params.items()}
    sg.anchor_of_node = {pi[u]: v for u, v in g.subgraph.anchor_of_node.items() if u in pi}
    dv = getattr(g.subgraph, "dense_vectors", None)
    if dv:
        sg.dense_vectors = {(pi[int(x)], pi[int(y)], t): v for (x, y, t), v in dv.items()}
    return SimpleNamespace(subgraph=sg, sigs=g.sigs)


class _Overlay:
    """A signature that is the original in every field except its population."""

    def __init__(self, base: Any, population: Any):
        self._base = base
        self.population = population

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _corrupt(g, frac: float = 0.2):
    """C2: the content of a share of the nodes is replaced by its opposite; position and relations
    are untouched, so any score change is the CONTENT term."""
    from types import SimpleNamespace
    sigs = dict(g.sigs)
    keys = [u for u in sorted(sigs)
            if (getattr(sigs[u][1], "population", ()) or ())]
    n = max(1, int(len(keys) * frac))
    done = 0
    for u in keys[:n]:
        cls, sig = sigs[u]
        pop = tuple(tuple(1.0 - float(x) for x in slot) for slot in sig.population)
        sigs[u] = (cls, _Overlay(sig, pop))
        done += 1
    return SimpleNamespace(subgraph=g.subgraph, sigs=sigs, corrupted=done)


def corrupt_only(shard: Tuple[int, int]) -> None:
    """C2 on its own, for the objects the combined run got wrong (its corruption was a no-op)."""
    import parameters as P
    from matching import placement_frontend as FE
    import matching.joint_mcs as JM
    os.makedirs(OUTDIR, exist_ok=True)
    fp = os.path.join(OUTDIR, "controls_corrupt.jsonl")
    objs = ("apple/4", "car/2", "cow/1", "cup/3", "dog/10")
    i, n = shard
    with open(fp, "a") as fh:
        for idx, key in enumerate(objs):
            if idx % n != i % n:
                continue
            _flags(True)
            P.MATCH_PRUNE_BY_CONTENT = True
            P.MATCH_PRUNE_TOP_K = 8
            P.MATCH_PRUNE_DENSE_TOP_M = 0
            P.MATCH_ALIGN_SPARSE = True
            ia, ga, _ = FE.cell(_path(key, "035-045"), "core")
            ib, gb, _ = FE.cell(_path(key, "045-090"), "core")
            cor = _corrupt(ga)
            base = float(JM.joint_mcs(ga.subgraph, gb.subgraph, ga.sigs, gb.sigs,
                                      placement_images=(ia, ib)).score_shipped)
            cc = float(JM.joint_mcs(cor.subgraph, gb.subgraph, cor.sigs, gb.sigs,
                                    placement_images=(ia, ib)).score_shipped)
            fh.write(json.dumps({"object": key, "corrupted_nodes": cor.corrupted,
                                 "base": base, "corrupted": cc,
                                 "delta": cc - base}) + "\n")
            fh.flush()
            print(key, base, cc, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--survival", action="store_true")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--corrupt", action="store_true")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    i, n = (int(x) for x in a.shard.split("/"))
    if a.survival:
        job_survival((i, n))
    if a.controls:
        controls((i, n))
    if a.corrupt:
        corrupt_only((i, n))


if __name__ == "__main__":
    main()
