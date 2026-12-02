"""dense_audit / a7 -- the M46 audit numbers, redone PER PAIRED NODE with the repaired kernel.

THE TWO NUMBERS THAT WERE NOT COMPARABLE IN M46.

  * the "excess over shuffle" was a SUM over pairs (170.1 for the true pair, 309.8 for a false one),
    and the two pairs have different numbers of dense pairs, so the comparison was between a small
    number and a large one;
  * the dense-only AUC was computed from a CREDIT, which mixes the pairing rule with the content.

This script reports per-node quantities instead:

  node_sim   = the mean, over the DENSE PAIRS the anchor correspondence makes, of the chance-corrected
               population similarity of the two nodes (the repaired Part-1 kernel: centred cosine per
               axis, flat axes excluded);
  chance     = the same mean against FIVE random partners per node, drawn from the other graph's dense
               nodes whose owner place is DIFFERENT (so the shuffle cannot accidentally pair a
               neighbour);
  excess     = node_sim - chance, per node, then averaged -- a rate, not a sum;
  auc        = per query, the truth's `node_sim` against the twelve distractors' (the dense-only
               reading of that query, on a scale every cell shares).

The decision rule, written BEFORE the run: a per-node excess that is larger for the TRUE pair than for
the false pairs means the dense content carries identity; an excess that is the same (or larger for
the false pairs) means the credit is still a selection artefact and the repair did not reach it.

    python3 Topology/dense_audit/a7_nodes.py --queries 16 --jobs 1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]

OUT = os.path.join(ROOT, "Topology", "dense_audit", "a7_nodes.jsonl")
SHUFFLES = 5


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
    P.PLACEMENT_DENSE_IN_MATCH = False          #: the AUDIT reads the content directly; no seed boost
    FE.clear_cells()


def _paths(key: str, view: str) -> str:
    from Topology import m43_eval as E
    return E._paths(key, view)


def cell_row(q: str, s: str, view: str) -> Dict[str, Any]:
    """One cell: the anchor correspondence's dense pairs, their per-node similarity, and chance."""
    import matching.joint_mcs as JM
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from core import population as POP
    from core.registries import POPULATION_AXES
    axes = POPULATION_AXES["DENSE_FIELD"]
    q_img, qc, _sq = FE.cell(_paths(q, "090-022"), "corepair")
    r_img, rc, _sr = FE.cell(_paths(s, view), "corepair")
    ga, gb = PJ.places_only(qc.subgraph), PJ.places_only(rc.subgraph)
    qj = getattr(ga, "pre_join", None) or qc.subgraph
    rj = getattr(gb, "pre_join", None) or rc.subgraph
    f = JM._directional_joint_mcs(ga, gb, qc.sigs, rc.sigs, None, None, None,
                                  (q_img, r_img), None)
    mapping = dict(f.mapping)
    ext, _st = PJ.match_dense_anchor_one_to_one(mapping, qj, rj)
    own_a, own_b = PJ._owners(qj), PJ._owners(rj)
    rng = random.Random(hash((q, s)) & 0xFFFF)
    sims: List[float] = []
    chs: List[float] = []
    by_place: Dict[int, List[int]] = {}
    for d2, p2 in own_b.items():
        by_place.setdefault(int(p2), []).append(int(d2))
    sig_a = getattr(qc, "sigs", {}) or {}
    sig_b = getattr(rc, "sigs", {}) or {}
    for d, d2 in sorted(ext.items()):
        x = sig_a.get(int(d))
        y = sig_b.get(int(d2))
        if x is None or y is None:
            continue
        px = getattr(x[1], "population", None)
        py = getattr(y[1], "population", None)
        if not px or not py:
            continue
        got, _cov = POP.population_similarity_measured(px, py, axes)
        if got is None:
            continue
        sims.append(float(got))
        mine = int(own_b.get(int(d2), -1))
        pool = [m for p, ms in by_place.items() if p != mine for m in ms]
        if not pool:
            continue
        vals = []
        for _ in range(SHUFFLES):
            m = pool[rng.randrange(len(pool))]
            z = sig_b.get(int(m))
            pz = getattr(z[1], "population", None) if z is not None else None
            if not pz:
                continue
            g2, _c2 = POP.population_similarity_measured(px, pz, axes)
            if g2 is not None:
                vals.append(float(g2))
        if vals:
            chs.append(sum(vals) / len(vals))
    return {"q": q, "s": s, "sv": view, "n_pairs": len(sims), "n_chance": len(chs),
            "node_sim": (sum(sims) / len(sims)) if sims else None,
            "chance": (sum(chs) / len(chs)) if chs else None,
            "excess": ((sum(sims) / len(sims)) - (sum(chs) / len(chs)))
            if sims and chs else None}


def _task(args: Tuple[str, str, str]) -> Dict[str, Any]:
    try:
        return cell_row(*args)
    except Exception as exc:                                    # noqa: BLE001 - a refusal is data
        return {"q": args[0], "s": args[1], "sv": args[2], "error": "%s: %s"
                % (type(exc).__name__, exc)}


def analyse() -> None:
    """The per-node numbers, per query: AUC of the truth's node_sim against its distractors."""
    rows = [json.loads(l) for l in open(OUT)]
    rows = [r for r in rows if r.get("node_sim") is not None]
    by_q: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(r["q"], {})[r["s"]] = r
    print("%-10s %-5s %-8s %-8s %-8s %-6s" % ("query", "n", "truth", "false", "AUC", "AUC<.5"))
    aucs, ex_t, ex_f = [], [], []
    for q in sorted(by_q):
        cells = by_q[q]
        if q not in cells:
            continue
        others = [v for s, v in cells.items() if s != q]
        if not others:
            continue
        t = cells[q]
        auc = sum(1.0 if t["node_sim"] > v["node_sim"] else
                  (0.5 if t["node_sim"] == v["node_sim"] else 0.0) for v in others) / len(others)
        aucs.append(auc)
        ex_t.append(t["excess"])
        ex_f.extend(v["excess"] for v in others if v["excess"] is not None)
        print("%-10s %-5d %-8.3f %-8.3f %-8.3f %-6s"
              % (q, len(cells), t["node_sim"], sum(v["node_sim"] for v in others) / len(others),
                 auc, "yes" if auc < 0.5 else ""))
    if aucs:
        print("\nqueries %d   mean AUC %.3f   queries with AUC < 0.5: %d"
              % (len(aucs), sum(aucs) / len(aucs), sum(1 for x in aucs if x < 0.5)))
        print("per-node excess: true %.3f vs false %.3f  (n_true %d, n_false %d)"
              % (sum(ex_t) / max(1, len(ex_t)), sum(ex_f) / max(1, len(ex_f)),
                 len(ex_t), len(ex_f)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--queries", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--topk", type=int, default=12)
    a = ap.parse_args()
    if a.analyse:
        analyse()
        return
    _setup()
    from Topology import m45_read as M
    from Topology import m44_read as M44
    pool = M44.pool_keys(40)
    qs = M.stage1(pool)[:a.queries]
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                d = json.loads(line)
                done.add((d["q"], d["s"]))
            except Exception:
                continue
    #: THE CELLS ARE THE READ'S OWN CELLS (Topology/dense_audit/read_k1_cells.jsonl), so the audit
    #: and the read are comparable cell for cell -- no second shortlist is invented here.
    readcells = os.path.join(ROOT, "Topology", "dense_audit", "read_k1_cells.jsonl")
    pairs: List[Tuple[str, str]] = []
    seen = set()
    for line in open(readcells):
        d = json.loads(line)
        if d["q"] in qs and (d["q"], d["s"]) not in seen:
            seen.add((d["q"], d["s"]))
            pairs.append((d["q"], d["s"]))
    tasks = [(q, s, "000-000") for (q, s) in pairs if (q, s) not in done]
    print("plan: %d queries, %d cells outstanding (%d done)" % (len(qs), len(tasks), len(done)),
          flush=True)
    t0 = time.time()
    with open(OUT, "a") as fh:
        if a.jobs <= 1:
            it = map(_task, tasks)
        else:
            import concurrent.futures as CF
            ex = CF.ProcessPoolExecutor(max_workers=a.jobs, initializer=_setup)
            it = ex.map(_task, tasks, chunksize=1)
        n = 0
        for row in it:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            if n % 5 == 0:
                print("%d/%d cells, %.1f s/cell, %.0f s"
                      % (n, len(tasks), (time.time() - t0) / n, time.time() - t0), flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    _setup() if "--inline" in sys.argv else None
    main()
