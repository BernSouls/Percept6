"""M44 / step 1 -- ANCHORED DENSE PAIRING, read-only audit.

WHAT THIS SCRIPT IS FOR.  The owner's spec says a dense node is *carried by the place it attaches
to*: its identity comes from its anchor, not from its own repeatability.  This script asks, on one
pinned same-object pair and three different-object pairs, three questions the shipped code cannot
answer by itself:

  * how many dense nodes are PAIRED at all, and under which candidate rule,
  * how many relations have BOTH ends paired, and how many of those are PRESERVED (the partner
    graph really holds the relation the mapped endpoints name, or -- for `DENSE_PROXIMITY`, which
    is read by geometry -- can be read from the images' own positions),
  * and whether the same-object preservation rate is clearly higher than the different-object one.

THREE RULES, all on the same alignment:

  base   shipped: candidates are the dense nodes owned by each MATCHED place pair, content chooses
         (`match_dense_content_one_to_one`, the declared correspondence).
  ring   candidates are the partner place's dense nodes PLUS the dense nodes of its immediate
         neighbours in B's place graph; content chooses.  This is the spec's sentence read as
         written: a dense node rides on its anchor, and the anchor's partner is where it may land.
  gated  ring candidates, and a pair is admissible only if the two nodes sit within
         `dense_match_limits()` of each other IN THE ANCHOR'S OWN FRAME (bearing about the anchor,
         distance in anchor-scale units).  Kept here because it is the obvious reading of "its
         position compared in the anchor's own frame" and the numbers say why it cannot be used.

Usage:  python3 Topology/m44_anchor_audit.py            (writes /tmp/m44_anchor.json)
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

DENSE_ID = 1 << 20
CACHE = os.path.join(ROOT, ".cache", "m44_cells.pkl")

PAIRS = [
    ("same-object", "1/1/apple1-035-045.png", "1/1/apple1-022-000.png"),
    ("same-class", "1/1/apple1-035-045.png", "1/2/apple2-035-045.png"),
    ("cross-class", "1/1/apple1-035-045.png", "4/1/cup1-035-045.png"),
    ("cross-class", "1/1/apple1-035-045.png", "2/1/car1-035-045.png"),
]


def cell(rel: str):
    """(image, graph, side) for one corpus path, memoised across runs in `.cache/`."""
    from matching import placement_frontend as FE
    store = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    if rel in store:
        return store[rel]
    got = FE.cell(os.path.join(ROOT, "data", "ETH-80-master", rel), "core")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    store[rel] = got
    pickle.dump(store, open(CACHE, "wb"))
    return got


def place_ring(graph) -> dict:
    """One-ring adjacency over the place nodes, from the graph's own place->place edges."""
    adj: dict = {}
    for (u, v, _t) in graph.edges:
        u, v = int(u), int(v)
        if u < DENSE_ID and v < DENSE_ID:
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    return adj


def anchor_frames(graph) -> dict:
    """place -> (x, y, theta, scale): the frame a place's dense nodes are expressed in."""
    from matching import placement_join as PJ
    anchors = getattr(graph, "anchor_of_node", {}) or {}
    out = {}
    for (p, d), v in PJ.in_place_vectors(graph).items():
        xy = anchors.get(d)
        th, sc = getattr(v, "source_theta", None), getattr(v, "source_scale", None)
        if xy is None or th is None or sc is None or not (float(sc) > 0.0):
            continue
        out[int(p)] = (float(xy[0]), float(xy[1]), float(th), float(sc))
    return out


def in_frame(frame, xy):
    """(bearing, distance) of a point, in the given place's own frame."""
    from matching import placement_edges as PE
    x0, y0, th, sc = frame
    dx, dy = float(xy[0]) - x0, float(xy[1]) - y0
    return (PE.wrap_ax(math.atan2(dy, dx) - th), math.hypot(dx, dy) / sc)


def pair_up(a, b, mapping, mode: str):
    """The correspondence under one of the three rules; returns {dense_a: dense_b}."""
    from memory.cores import _sig_similarity
    from matching import placement_join as PJ
    own_a, own_b = PJ._owners(a), PJ._owners(b)
    adj = place_ring(b)
    frames = anchor_frames(a)
    ax_a = getattr(a, "anchor_of_node", {}) or {}
    ax_b = getattr(b, "anchor_of_node", {}) or {}
    by_a, by_b = {}, {}
    for d, p in own_a.items():
        by_a.setdefault(int(p), []).append(int(d))
    for d, p in own_b.items():
        by_b.setdefault(int(p), []).append(int(d))
    lim = PJ.dense_match_limits()
    cands = []
    for p, ds in sorted(by_a.items()):
        p2 = mapping.get(p)
        if p2 is None:
            continue
        ring = {int(p2)} if mode == "base" else ({int(p2)} | set(adj.get(int(p2), ())))
        got = [(q, d2) for q in sorted(ring) for d2 in sorted(by_b.get(q, []))]
        f = frames.get(p)
        for d in sorted(ds):
            x = a.sigs.get(d)
            pos = in_frame(f, ax_a[d]) if f and d in ax_a else None
            for _q, d2 in got:
                y = b.sigs.get(d2)
                if x is None or y is None or x[0] != y[0]:
                    continue
                val = float(_sig_similarity(x[1], y[1]))
                pos2 = in_frame(f, ax_b[d2]) if f and d2 in ax_b else None
                if pos is None or pos2 is None:
                    gap_b, gap_d = math.pi, 9.0
                else:
                    gap_b = abs((pos[0] - pos2[0] + math.pi) % (2.0 * math.pi) - math.pi)
                    gap_d = abs(pos[1] - pos2[1])
                if mode == "gated" and (gap_b > lim[0] or gap_d > lim[1]):
                    continue
                cands.append((-val, gap_b + gap_d, d, d2))
    cands.sort()
    out, used_a, used_b = {}, set(), set()
    for _v, _g, d, d2 in cands:
        if d in used_a or d2 in used_b:
            continue
        out[d] = d2
        used_a.add(d)
        used_b.add(d2)
    return out


def audit(a, b, mapping, ext):
    """(relations with a dense end, both ends paired, preserved) for one correspondence."""
    from matching import placement_join as PJ
    index_b = set()
    for x, y, et in PJ._distinct_relations(b):
        index_b.add((int(x), int(y), et))
        if str(getattr(et, "name", et)) not in PJ.DIRECTED_RELATION_TYPES:
            index_b.add((int(y), int(x), et))
    n = both = pres = 0
    for x, y, et in PJ._distinct_relations(a):
        if int(x) < DENSE_ID and int(y) < DENSE_ID:
            continue
        n += 1
        u = mapping.get(int(x)) if int(x) < DENSE_ID else ext.get(int(x))
        v = mapping.get(int(y)) if int(y) < DENSE_ID else ext.get(int(y))
        if u is None or v is None:
            continue
        both += 1
        name = str(getattr(et, "name", et))
        #: `DENSE_PROXIMITY` is READ BY GEOMETRY, so it is preserved wherever both endpoints are
        #: paired; `DENSE_IN_PLACE` must actually exist in B under the mapped ids.
        if name == "DENSE_PROXIMITY" or (int(u), int(v), et) in index_b:
            pres += 1
    return n, both, pres


def main() -> None:
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    from Topology import m39b_read as R

    R.set_arm("B")
    rows = []
    for label, pa, pb in PAIRS:
        ia, ga, _ = cell(pa)
        ib, gb, _ = cell(pb)
        qa, qb = PJ.places_only(ga.subgraph), PJ.places_only(gb.subgraph)
        c = joint_mcs(qa, qb, ga.sigs, gb.sigs, placement_images=(ia, ib),
                      dense_wiring=(ga.subgraph, gb.subgraph))
        mapping = dict(c.mapping)
        row = {"pair": label, "paths": [pa, pb], "places": [len(qa.nodes), len(qb.nodes)],
               "mapped_places": len(mapping), "score_wired": round(float(c.score_wired), 6)}
        for mode in ("base", "ring", "gated"):
            ext = pair_up(ga.subgraph, gb.subgraph, mapping, mode)
            n, both, pres = audit(ga.subgraph, gb.subgraph, mapping, ext)
            row[mode] = {"paired": len(ext), "relations": n, "both_ends": both,
                         "preserved": pres, "rate": round(pres / max(n, 1), 4)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = os.path.join("/tmp", "m44_anchor.json")
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
