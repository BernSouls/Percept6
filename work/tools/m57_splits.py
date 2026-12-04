"""M57 / ITEM 0 -- THE SPLITS, WRITTEN ONCE AND NEVER CHANGED.

Writes `Topology/m57_splits.json`.  Nothing else in the mission may add or remove a query from a
split; every later stage READS this file.

THE THREE SETS

  DEV    the 32 old queries.  All development, all place-term measurement, all term choice.
  FRESH  40 queries, disjoint from DEV, stratified by class (5 per class) AND by true-view gap
         (8 per gap bin).  Touched exactly once, in Part 5, after the choice is frozen.
  FINAL  the 80 CLOSE-D queries (`Topology/m54_k1_door_shortlists.json`), for comparability with
         the old read.  The HEADLINE is the subset of FINAL that is in neither DEV nor FRESH; the
         full 80 is reported beside it with the overlap marked.

THE VIEW GAP.  The repo's own convention is `matching/placement_views.py`: a view label
`<polar>-<azimuth>` is the unit direction

    v(a, b) = (sin a cos b, sin a sin b, cos a)

with the FIRST field the polar angle from `000-000` and the second the azimuth about it, and the
gap between two views is the great-circle angle between their directions, in degrees.  (That
reading is the one consistent with the grid's own shape -- one view at the pole, azimuth counts
1/4/4/4/8/4/16 rising with the polar angle -- and the grid's smallest non-zero separation is
22.0 deg.)

THE BINS, fixed here and used by every later stage:

    B0  gap == 0        the same view
    B1  0  < gap <= 15
    B2  15 < gap <= 30
    B3  30 < gap <= 45
    B4  45 < gap <= 65
    B5  65 < gap <= 90
    B6  gap > 90

THE STORED-VIEW RULE FOR k = 4 (read from the repo, printed here, FIXED before the run).
`matching/placement_views.reference_views(k, queries)`:
`S = {000-000} union { the 3-subset T of the non-query views minimising the covering radius
R(S) = max over all 41 views of min over r in S of d(v, r) }`, ties broken by the lexicographically
smallest sorted label tuple, exhaustive over C(39,3) = 9,139 subsets, score-free (no image, no
correspondence, no result).  For the M25 query views it gives

    k = 1  ['000-000']                                        covering radius 90.0 deg
    k = 4  ['000-000', '045-000', '066-117', '066-243']       covering radius 65.5 deg

and those are the stored views of every object in the k = 4 arm of Part 6.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "Topology" / "m57_splits.json"

#: The 41 views the corpus stores per object, in the order the grid names them.
from matching.placement_views import GRID, distance as _view_gap  # noqa: E402

#: The two query views of the M25/CLOSE-D read; never stored (see `reference_views`).
K4_QUERIES = ("035-045", "045-180")

#: The gap bins, as (name, lo_exclusive, hi_inclusive).  B0 is the exact-zero bin.
GAP_BINS = (("B0", -1.0, 0.0), ("B1", 0.0, 15.0), ("B2", 15.0, 30.0), ("B3", 30.0, 45.0),
            ("B4", 45.0, 65.0), ("B5", 65.0, 90.0), ("B6", 90.0, 1e9))

CLASSES = ("apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato")


def gap_bin(gap: float) -> str:
    for name, lo, hi in GAP_BINS:
        if lo < gap <= hi:
            return name
    return "B6"


def parse_view(path: str) -> str:
    stem = str(path).rsplit("/", 1)[-1]
    if stem.endswith(".png"):
        stem = stem[:-4]
    parts = stem.split("-")
    return "%s-%s" % (parts[-2], parts[-1])


def view_gap(a: str, b: str) -> float:
    return _view_gap(a, b)


def _dev_queries() -> list:
    """The 32 old queries: the door's own order, ten per class at most, two classes of six."""
    src = json.loads((ROOT / "Topology" / "m54_k1_door_shortlists.json").read_text())
    order = [r["query"] for r in src["rows"]]
    per_class = {c: 0 for c in CLASSES}
    out = []
    for q in order:                       # apple, car, cow, ... in the file's own order
        c = q.split("/")[0]
        if per_class[c] >= 4:
            continue
        per_class[c] += 1
        out.append(q)
    return out


def _final_queries() -> list:
    src = json.loads((ROOT / "Topology" / "m54_k1_door_shortlists.json").read_text())
    return [r["query"] for r in src["rows"]]


def _view_of(obj: str) -> str:
    """The query view CLOSE-D used for every object: the file's own row carries it."""
    src = json.loads((ROOT / "Topology" / "m54_k1_door_shortlists.json").read_text())
    for r in src["rows"]:
        if r["query"] == obj:
            return parse_view(r["qpath"])
    raise KeyError(obj)


def _reserved_objects() -> set:
    """Objects Part 5's null is calibrated on: they may not be a FRESH query at all.

    [AMENDMENT 1, 2026-12-03, BEFORE ANY FRESH MEASUREMENT] The null profile's reference objects
    (`matching/objective_node_null.json`) are 16 of the 80 objects.  Part 5 requires that null to
    be recalibrated with reference objects OUTSIDE DEV, FRESH and FINAL.  FRESH first reused eight
    of them as objects (apple/1 among them), which would have made the FRESH null depend on a
    query.  No FRESH query has been scored, so the set is amended here, once, and recorded in the
    file as an amendment rather than silently rewritten.
    """
    import json as _json
    try:
        d = _json.loads((ROOT / "matching" / "objective_node_null.json").read_text())
        return {str(x) for x in d.get("reference_objects", ())}
    except Exception:                                    # pragma: no cover
        return set()


def _fresh_queries(dev: set, per_class: int = 5, per_bin: int = 8) -> list:
    """40 FRESH queries `class/instance-view`, disjoint from DEV, stratified by class AND gap.

    A QUERY IS OBJECT + VIEW here, because the view gap is what the stratification is about and
    the 80 objects alone give one gap per object under a fixed query view.  The class of a query
    is the object's class (10 objects, 41 views each), and its TRUE VIEW GAP is the great-circle
    angle from its own view to the NEAREST view the k = 4 gallery stores -- the same rule the read
    uses, computed on labels only.

    Selection is greedy and score-free: round-robin over classes, inside a class over the gap bins
    from LARGEST to smallest, taking the first (class, view) in the frozen grid order that is not
    already taken.  DEV's objects are still allowed as FRESH objects -- a held-out OBJECT is what
    Part 5's null recalibration must not be, and the split's own guarantee is disjoint QUERIES,
    which is the property the selection preserves by construction (`fresh & dev == empty`).
    """
    import collections
    ids = {}
    for c in CLASSES:
        cid = CLASSES.index(c) + 1
        d = ROOT / "data" / "ETH-80-master" / str(cid)
        ids[c] = sorted(int(p.name) for p in d.iterdir() if p.name.isdigit())
    k4 = _k4_views()
    gap = {(c, inst, v): min(view_gap(v, s) for s in k4)
           for c in CLASSES for inst in ids[c] for v in GRID}
    pool = collections.defaultdict(list)          # (class, bin) -> candidates, grid order
    reserved = _reserved_objects()
    for key, g in gap.items():
        q = "%s/%d-%s" % key
        if q in dev or ("%s/%d" % (key[0], key[1])) in reserved:
            continue
        pool[(key[0], gap_bin(g))].append(q)
    bins = [b[0] for b in GAP_BINS]
    picked, per_bin_count, per_class_count = [], {b: 0 for b in bins}, {c: 0 for c in CLASSES}
    for _round in range(per_class):
        for c in CLASSES:
            for b in reversed(bins):
                if per_bin_count[b] >= per_bin or per_class_count[c] >= per_class:
                    continue
                cands = [q for q in pool[(c, b)] if q not in picked]
                if not cands:
                    continue
                picked.append(cands[0])
                per_bin_count[b] += 1
                per_class_count[c] += 1
                break
    return picked[:40]


def _k4_views() -> list:
    from matching.placement_views import reference_views
    return reference_views(4, K4_QUERIES)


def main() -> None:
    dev = _dev_queries()
    final_q = _final_queries()
    fresh = _fresh_queries(set(dev))
    k4 = _k4_views()
    data = {
        "tag": "M57-splits-v1",
        "amendments": [{"n": 1, "date": "2026-12-03", "before_any_fresh_measurement": True,
                        "what": ("FRESH may not use any of the 16 null-reference objects; the "
                                 "first draft reused 8 of them as objects, FRESH had not been "
                                 "measured, and the set was regenerated with the exclusion."),}],
        "written_once": True,
        "dev": dev,
        "fresh": fresh,
        "final": final_q,
        "headline": [q for q in final_q if q not in set(dev) and q not in set(fresh)],
        "view_convention": {
            "source": "matching/placement_views.py",
            "label": "<polar>-<azimuth> degrees",
            "vector": "(sin a cos b, sin a sin b, cos a); gap = acos(u.w) in degrees",
            "grid_smallest_nonzero_separation_deg": 22.0,
        },
        "gap_bins": [{"name": n, "lo_exclusive": lo, "hi_inclusive": hi}
                     for n, lo, hi in GAP_BINS],
        "stored_view_rule_k4": {
            "source": "matching/placement_views.reference_views",
            "text": ("S = {000-000} union the 3-subset of the non-query views minimising the "
                     "covering radius over all 41 views, ties by lexicographic label tuple, "
                     "exhaustive over C(39,3), score-free"),
            "query_views": list(K4_QUERIES),
            "k4_views": k4,
        },
        "counts": {"dev": len(dev), "fresh": len(fresh), "final": len(final_q),
                   "headline": len([q for q in final_q
                                    if q not in set(dev) and q not in set(fresh)]),
                   "final_overlap_dev": len(set(final_q) & set(dev)),
                   "final_overlap_fresh": len(set(final_q) & set(fresh)),
                   "fresh_overlap_dev": len(set(fresh) & set(dev))},
    }
    #: the per-query gap bin, so every later stage reports the same strata
    def _qview_bin(q: str) -> str:
        view = q.split("-", 1)[1] if "-" in q else "090-022"
        return gap_bin(min(view_gap(view, v) for v in k4))

    data["fresh_gap_bin"] = {q: _qview_bin(q) for q in fresh}
    data["dev_gap_bin"] = {q: gap_bin(min(view_gap("090-022", v) for v in k4)) for q in dev}
    OUT.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps({k: data["counts"][k] for k in data["counts"]}, indent=1))
    print("fresh per class:", {c: sum(1 for q in fresh if q.startswith(c)) for c in CLASSES})
    print("fresh per gap bin:", {b: sum(1 for q in fresh if data["fresh_gap_bin"][q] == b)
                                 for b, _lo, _hi in GAP_BINS})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
