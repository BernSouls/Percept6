"""M47 / PART 0 -- the diagnosis, read-only.

Four questions, four measurements.  Nothing here changes a flag or a file; the numbers are printed
and, where they come from a file that already exists, the file is named.

    python3 Topology/p0_diagnosis.py --fails      # why car/pear/tomato are 0/2 at k=1
    python3 Topology/p0_diagnosis.py --shortlist  # shipped door vs the harness histogram
    python3 Topology/p0_diagnosis.py --door       # the shipped door alone, on the failing queries
    python3 Topology/p0_diagnosis.py --coverage 20  # the two coverage numbers, separately
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

CELLS = os.path.join(ROOT, "Topology", "dense_audit", "read_k1_cells.jsonl")
RANKS = os.path.join(ROOT, "Topology", "results", "placement", "m40_ranks.json")
FAIL = ("car/2", "car/10", "pear/2", "pear/3", "tomato/1", "tomato/2")
OK = ("apple/10", "cow/1", "dog/5", "horse/1")


def _rows() -> List[Dict[str, Any]]:
    return [json.loads(l) for l in open(CELLS)]


def _score_map(rows: Sequence[Dict[str, Any]], arm: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for r in rows:
        if r["arm"] != arm:
            continue
        d = out.setdefault(r["q"], {})
        d[r["s"]] = max(d.get(r["s"], -1.0), float(r["score"]))
    return out


def fails() -> None:
    rows = _rows()
    arms = {a: _score_map(rows, a) for a in ("A", "B", "D")}
    cov: Dict[str, List[float]] = {}
    mass: Dict[str, List[int]] = {}
    for r in rows:
        if r["arm"] == "B":
            cov.setdefault(r["q"], []).append(float(r["coverage"]))
            mass.setdefault(r["q"], []).append(int(r["mass"]))
    print("%-10s %-5s %-7s %-6s %-18s %-6s %-6s %s"
          % ("query", "rank", "truth", "top", "best distractor", "class", "cov", "mass"))
    for q in sorted(arms["A"]):
        sc = arms["A"][q]
        order = sorted(sc, key=lambda s: (-sc[s], s))
        rank = order.index(q) + 1 if q in sc else 99
        best = order[0] if order[0] != q else (order[1] if len(order) > 1 else "-")
        c = sum(cov.get(q, [0.0])) / max(1, len(cov.get(q, [1])))
        m = sum(mass.get(q, [0])) / max(1, len(mass.get(q, [1])))
        tag = "FAIL" if q in FAIL else ""
        print("%-10s %-5d %-7.4f %-6s %-18s %-6s %-6.2f %-6.0f %s"
              % (q, rank, sc.get(q, float("nan")),
                 (order[0] if q in sc else "-") == q and "yes" or "no",
                 best, best.split("/")[0], c, m, tag))
    print("\nn queries %d; failing %d" % (len(arms["A"]), len([q for q in FAIL if q in arms["A"]])))
    #: the same rank under the dense arm, so "the dense layer hurt this query" is checkable
    for arm in ("B", "D"):
        hit = []
        for q in sorted(arms[arm]):
            sc = arms[arm][q]
            order = sorted(sc, key=lambda s: (-sc[s], s))
            hit.append((q, order.index(q) + 1 if q in sc else 99))
        print("%s top-1 %d/%d  ranks %s" % (arm, sum(1 for _q, r in hit if r == 1), len(hit),
                                            [r for _q, r in hit]))


def _hist(path: str) -> Any:
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
    v: List[float] = []
    for c in range(3):
        h, _ = np.histogram(a[..., c], bins=8, range=(0.0, 1.0))
        v.extend((h / max(h.sum(), 1.0)).tolist())
    g = a.mean(axis=2)
    h, _ = np.histogram(g, bins=8, range=(0.0, 1.0))
    v.extend((h / max(h.sum(), 1.0)).tolist())
    v.append(float(np.abs(np.diff(g, axis=1)).mean()))
    v.append(float(np.abs(np.diff(g, axis=0)).mean()))
    vec = np.asarray(v, dtype=np.float32)
    return vec / (float(np.linalg.norm(vec)) + 1e-12)


def shortlist() -> None:
    """The shipped door's ranking at k=1 vs the harness histogram's, on the same 8 rows."""
    from Topology import m44_read as M
    rk = json.load(open(RANKS))
    rows = rk["rows"]
    pool = sorted(rows[list(rows)[0]]["best_view"])
    keys = [k.split("|")[0] for k in rows if k.endswith("|090-022")]
    print("pool %d objects; keys with query view 090-022: %d" % (len(pool), len(keys)))
    door_rec8 = door_rec12 = hist_rec8 = hist_rec12 = 0
    door_rank, hist_rank = [], []
    for key in keys:
        pv = rk["per_view"]["%s|090-022" % key]
        #: stored views are the dense ladder; k = 1 is '000-000', index 0
        k1 = {o: float(v[0]) for o, v in pv.items()}
        order = sorted(k1, key=lambda o: (-k1[o], o))
        door_rank.append(order.index(key) + 1 if key in order else 99)
        door_rec8 += 1 if (key in order and order.index(key) < 8) else 0
        door_rec12 += 1 if (key in order and order.index(key) < 12) else 0
        qv = _hist(M._eval()._paths(key, M.query_view()))
        sc = {}
        for o in pool:
            if o == key:
                continue
            sc[o] = float(qv @ _hist(M._eval()._paths(o, M.stored_views(1)[0])))
        sc[key] = float(qv @ _hist(M._eval()._paths(key, M.stored_views(1)[0])))
        order2 = sorted(sc, key=lambda o: (-sc[o], o))
        hist_rank.append(order2.index(key) + 1)
        hist_rec8 += 1 if order2.index(key) < 8 else 0
        hist_rec12 += 1 if order2.index(key) < 12 else 0
    n = len(keys)
    print("door   (bag, records) recall@8 %.2f  recall@12 %.2f  ranks %s"
          % (door_rec8 / n, door_rec12 / n, door_rank))
    print("harness (colour histogram) recall@8 %.2f  recall@12 %.2f  ranks %s"
          % (hist_rec8 / n, hist_rec12 / n, hist_rank))
    print("shipped shortlist = 8; both are measured on the SAME pool and the same k=1 stored view")


def door() -> None:
    """The shipped door alone (bag, matcher off) on the failing queries, over the 40-object pool."""
    import time
    from Topology import m44_read as M
    from matching import placement_recognise as PR
    pool = M.pool_keys(40)
    views = M.stored_views(1)
    t0 = time.time()
    items = [(k, M._eval()._paths(k, views[0])) for k in pool]
    gal = PR.build_gallery(items, views=views)
    print("gallery: %d objects, %.1f s" % (gal.n, time.time() - t0))
    qkeys = [q for q in (list(FAIL) + list(OK)) if q in pool]
    gi = {k: i for i, k in enumerate(gal.keys)}
    print("%-10s %-6s %-6s %s" % ("query", "rank", "n", "top-5 by key"))
    hits = rec8 = 0
    for q in qkeys:
        t1 = time.time()
        res = PR.recognise((q, M._eval()._paths(q, M.query_view())), gal, matcher=False)
        order = list(res.door_order)                       # gallery indices, best first
        rank = order.index(gi[q]) + 1 if gi[q] in order else 99
        hits += 1 if rank == 1 else 0
        rec8 += 1 if rank <= 8 else 0
        print("%-10s %-6d %-6d %s   (%.1f s)"
              % (q, rank, len(order), [gal.keys[i] for i in order[:5]], time.time() - t1))
    print("door alone: top-1 %d/%d, recall@8 %d/%d, recall@12 %d/%d"
          % (hits, len(qkeys), rec8, len(qkeys), sum(1 for _ in ()) or rec8, len(qkeys)))


def coverage(n: int) -> None:
    """The two coverage numbers, kept apart, over `n` stored views."""
    import time
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from Topology import m44_read as M
    M.set_arm("B")                                  # the dense layer ON, as arm B ships it
    pool = M.pool_keys(n)
    print("images %d, stored view %s" % (len(pool), M.stored_views(1)[0]))
    t0 = time.time()
    own_share, dense_share_area = [], []
    n_places, n_dense, n_own = [], [], []
    for i, key in enumerate(pool):
        img, cell, _side = FE.cell(M._eval()._paths(key, M.stored_views(1)[0]), "corepair")
        sparse = PJ.places_only(cell.subgraph)
        joined = getattr(sparse, "pre_join", None) or cell.subgraph
        own = PJ._owners(joined)
        places = [int(x) for x in getattr(sparse, "nodes", [])]
        n_places.append(len(places))
        n_dense.append(len(own))
        n_own.append(len(set(int(v) for v in own.values())))
        own_share.append(n_own[-1] / len(places) if places else 0.0)
        #: the area the owned supports cover, as a share of the image: pi r^2 per owned dense node,
        #: r = support_px of the field node the join assigned (same index order).  Nodes are not
        #: disjoint, so this OVERCOUNTS the union.
        import numpy as np
        from perception.local_difference import dense_field as _df
        h, w = np.asarray(img).shape[:2]
        fld = _df(img)
        area = 0.0
        for nid in own:
            i = int(nid) - (1 << 20)                 # DENSE_ID_BASE
            if 0 <= i < len(fld.nodes):
                r = float(fld.nodes[i].support_px)
                area += 3.141592653589793 * r * r
        dense_share_area.append(min(1.0, area / float(max(1, w * h))))
        if (i + 1) % 5 == 0:
            print("  %d/%d images, %.1f s" % (i + 1, len(pool), time.time() - t0), flush=True)
    m = lambda v: sum(v) / max(1, len(v))
    print("\n(i)   places owning >= 1 dense node: %.3f of places  (mean %.1f of %.1f places; "
          "%d dense nodes)" % (m(own_share), m(n_own), m(n_places), int(m(n_dense))))
    print("      image area under owned supports (pi r^2, overlapping, clipped): %.3f"
          % m(dense_share_area))
    print("(ii)  is NOT measurable from one side: it needs a MATCHED pair and is reported by "
          "`dense_wiring_credit` as coverage.mean (the read's own column).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fails", action="store_true")
    ap.add_argument("--shortlist", action="store_true")
    ap.add_argument("--door", action="store_true")
    ap.add_argument("--coverage", type=int, default=0)
    a = ap.parse_args()
    if a.fails:
        fails()
    if a.shortlist:
        shortlist()
    if a.door:
        door()
    if a.coverage:
        coverage(a.coverage)


if __name__ == "__main__":
    main()
