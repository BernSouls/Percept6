"""M60 / PART 2a -- EVERY FEATURE KIND ACCOUNTED FOR, on DEV.

THE QUESTION.  A node class or edge type is part of the representation only if it is (i) EMITTED,
(ii) covered by the null so it can be scored at all, and (iii) actually REACHES a pair score.  A
class can fail any one of the three and still sit in the registries looking live: PART 2c found a
node class with a slot table, a quantiser, a population and a lens that emits ZERO nodes, and a
dense term that was computed and then omitted from the mean.  This table is the accounting.

WHAT IS MEASURED, per node class and per edge type, on the DEV population (R4: DEV only):

  emitted_views / views     on how many of the sampled views the class emits at least one node
  nodes_total               how many it emits in all
  null_covered              is the class in the null profile (calibrated) or explicitly uncalibrated
  reaches_score             does a pair's per-term record move when this class is present -- i.e. is
                            it inside a term the objective actually averages

[PART 2c CORRECTION] `scored-but-uncalibrated` was the WRONG label. An uncalibrated class gets the
sentinel null 1.0 (`node_null_levels`), and `corrected_grid` SKIPS any class whose null is
>= 1 - eps, leaving its block at the initialised ZERO. Measured at similarity 0.95, Onset and
Orientation earn exactly 0.00 credit while all 20 calibrated classes earn positive (evidence:
Topology/m60_part2c_credit.json). They are therefore EMITTED-BUT-UNSCORED: they occupy grid rows and
contribute nothing. Tests: tests/test_m60_part2c_uncalibrated.py.
  auc                       its OWN true-vs-impostor AUC: build the node set from this class ALONE
                            and ask whether the true object outranks the 7 same-class impostors

The AUC arm is the expensive one, so it is a SUBSET arms job: it reuses the calibrated nulls and
the shipped alignment, and only changes WHICH nodes are handed to the scorer.

Run:
    .venv/bin/python work/tools/m60_features.py --emit      # the emission + null columns (fast)
    .venv/bin/python work/tools/m60_features.py --auc       # + the per-class AUC arms (slow)
    .venv/bin/python work/tools/m60_features.py --edges     # + the per-edge-type columns
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

OUT = ROOT / "Topology" / "m60_features.json"
#: [M60 PART 2c] `--auc` writes its refusal HERE, not into the census table. It used
#: to overwrite `OUT`, which destroyed the PART 2a accounting every time the refusal
#: test ran -- a test that clobbers the artifact it is meant to protect is worse than
#: no test.
OUT_AUC = ROOT / "Topology" / "m60_auc_refusal.json"


def _view_path(obj: str, view: str = "000-000") -> str:
    import m58_labels as LB
    return LB.image_path(str(ROOT / "data" / "ETH-80-master"), obj, view=view)


RECIPE = "default"
"""[M60 / AUDIT A4] WHICH FRONT END THE CENSUS DESCRIBES.

The PART 2 census ran `build_graph` with the parameters module's DEFAULTS
(FE_KEYPOINTS=False, FE_PLACE_LAYER=False), which produce 0 Blob/BoundaryArc/
CornerPoint and 0 DENSE_FIELD nodes. The SHIPPED matcher does not run the
defaults: `matching/placement_frontend.py` applies RECIPE, which sets
FE_KEYPOINTS=True, FE_PLACE_LAYER=True and turns the dense field on. The census
therefore described a graph the matcher never scores.

`--recipe shipped` applies RECIPE (plus RECIPE_EXTRA and the dense switches) to
the parameters module before building, so the table describes the shipped graph.
"""

SHIPPED_SWITCHES: Dict[str, Any] = {}


def _apply_recipe(mode: str) -> Dict[str, Any]:
    """Set the front-end switches for `mode`; return the previous values."""
    import parameters as P
    prev: Dict[str, Any] = {}
    if mode not in ("default", "shipped"):
        raise SystemExit("unknown --recipe %r (want 'default' or 'shipped')" % (mode,))
    if mode == "shipped":
        from matching.placement_frontend import RECIPE, RECIPE_EXTRA
        switches = dict(RECIPE)
        switches.update(RECIPE_EXTRA)
        # the dense field / join are not "front-end switches proper" but the shipped
        # matcher reads them, so the census must too
        switches["PLACEMENT_DENSE_FIELD"] = True
        switches["PLACEMENT_DENSE_JOIN"] = True
        for k, v in switches.items():
            if hasattr(P, k):
                prev[k] = getattr(P, k)
                setattr(P, k, v)
    return prev


def _restore(prev: Dict[str, Any]) -> None:
    import parameters as P
    for k, v in prev.items():
        setattr(P, k, v)


def scan_emission(objs: List[str], view: str = "000-000") -> Dict[str, Any]:
    """Emit every view once and count node classes and edge types."""
    from eth80_frontend import build_graph
    import numpy as np
    from PIL import Image
    per_view_classes: Dict[str, Counter] = {}
    per_view_edges: Dict[str, Counter] = {}
    skipped: Counter = Counter()
    for i, o in enumerate(objs):
        p = _view_path(o, view)
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        g = build_graph(img, "m60feat_%d_%s" % (i, o.replace("/", "_")))
        cls = Counter(v[0] for v in g.sigs.values())
        per_view_classes[o] = cls
        for s in (g.skipped_lenses or []):
            skipped[str(s)] += 1
        sg = g.subgraph
        et = Counter()
        # [M60 / AUDIT A3] by EdgeType, not edge_params: a type without arrangement
        # params (TOPOLOGY/DEGREE/CONTACT) was counted as never-emitted.
        for _s, _d, _et in sg.edges:
            et["EDGE_" + str(getattr(_et, "name", _et))] += 1
        per_view_edges[o] = et
        print("  scanned %-10s nodes=%3d edges=%5d skipped=%s"
              % (o, len(g.sigs), len(sg.edges), g.skipped_lenses), flush=True)
    return {"classes": per_view_classes, "edges": per_view_edges, "skipped": skipped}


def null_coverage() -> Dict[str, Any]:
    """Which classes the null can score, from BOTH profiles (places-only and joined)."""
    out: Dict[str, Any] = {"calibrated": {}, "uncalibrated": {}, "schema": {}}
    for tag, name in (("places", "objective_node_null_m58.json"),
                      ("joined", "objective_node_null_m58_joined.json")):
        p = ROOT / "matching" / name
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        out["schema"][tag] = d.get("schema")
        out["calibrated"][tag] = dict(d.get("null_by_lens_class") or {})
        out["uncalibrated"][tag] = list(d.get("uncalibrated_lens_classes") or [])
    return out


def _auc(pos: List[float], neg: List[float]) -> Optional[float]:
    if not pos or not neg:
        return None
    s = 0.0
    for x in pos:
        for y in neg:
            s += 1.0 if x > y else (0.5 if x == y else 0.0)
    return s / (len(pos) * len(neg))


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--edges", action="store_true")
    ap.add_argument("--auc", action="store_true")
    ap.add_argument("--limit", type=int, default=8, help="DEV objects to scan for emission")
    ap.add_argument("--recipe", default="default", choices=("default", "shipped"),
                    help="front-end mode: 'default' (parameters module defaults) or "
                         "'shipped' (the matching/placement_frontend RECIPE the matcher runs)")
    a = ap.parse_args(argv)

    import m58_labels as LB
    dev = LB.split_queries("dev")
    #: one object per class keeps the emission scan fast; the AUC arms use the whole DEV set
    seen, objs = set(), []
    for q in dev:
        o = LB.object_of(q)
        c = o.split("/")[0]
        if c not in seen:
            seen.add(c)
            objs.append(o)
        if len(objs) >= a.limit:
            break

    res: Dict[str, Any] = {"dev_queries": len(dev), "scanned_objects": objs,
                           "view": "000-000", "t0": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    if a.auc:
        # [PART 2c] REFUSED, and the refusal is the finding.
        #
        # A "per-class true-vs-impostor AUC" asks: build the node set from THIS
        # class alone and see whether the true object outranks the 7 same-class
        # impostors. For a class the objective cannot charge, that number is not
        # a property of the class -- it is a property of an arm the shipped
        # scorer never runs. Measured (Topology/m60_part2c_credit.json): Onset
        # and Orientation receive the sentinel null 1.0 and corrected_grid
        # skips them, so at similarity 0.95 BOTH score exactly 0.00 while every
        # calibrated class scores positive. An AUC arm over them would be
        # measuring a scorer that does not exist.
        #
        # The honest statement for those two classes is the one PART 2c already
        # established by measurement: EMITTED, and worth exactly zero credit at
        # any similarity. Their "own AUC" is therefore UNDEFINED under the
        # shipped objective, and reporting a number would invent one.
        #
        # What IS defensible without a multi-hour read is the ordering the
        # null-free similarity gives, which is a representation property rather
        # than a scoring one. That is not what this switch promised, so it is
        # not silently substituted: the switch reports the refusal.
        res["auc"] = {
            "status": "refused-with-reason",
            "reason": ("per-class AUC is undefined for a class the objective gives "
                       "zero credit; Onset and Orientation are emitted-but-unscored "
                       "(Topology/m60_part2c_credit.json)"),
            "classes_with_undefined_auc": ["Onset", "Orientation"],
            "scored_classes": "use the shipped arm's own top-1/AUC; one baseline per "
                              "level (R7), no stacking",
        }
        OUT_AUC.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("\n--auc REFUSED WITH REASON:")
        print(json.dumps(res["auc"], indent=1))
        print("wrote", OUT_AUC)
        return 0
    if a.emit or a.edges or not any([a.emit, a.edges, a.auc]):
        _prev = _apply_recipe(a.recipe)
        res["recipe"] = a.recipe
        res["recipe_switches"] = {k: getattr(__import__("parameters"), k, None)
                                 for k in _prev}
        try:
            scan = scan_emission(objs)
        finally:
            _restore(_prev)
        classes = sorted({c for v in scan["classes"].values() for c in v})
        edges = sorted({e for v in scan["edges"].values() for e in v})
        res["classes"] = {}
        for c in classes:
            views = sum(1 for v in scan["classes"].values() if v.get(c, 0) > 0)
            total = sum(v.get(c, 0) for v in scan["classes"].values())
            res["classes"][c] = {"emitted_views": views, "views": len(objs),
                                 "nodes_total": total}
        res["edges"] = {}
        for e in edges:
            views = sum(1 for v in scan["edges"].values() if v.get(e, 0) > 0)
            total = sum(v.get(e, 0) for v in scan["edges"].values())
            res["edges"][e] = {"emitted_views": views, "views": len(objs), "count_total": total}
        res["skipped_lenses"] = dict(scan["skipped"])
        res["null"] = null_coverage()

        #: join the null columns onto the class rows
        cal = res["null"]["calibrated"]
        unc = set(res["null"]["uncalibrated"].get("joined", [])) | set(
            res["null"]["uncalibrated"].get("places", []))
        for c, row in res["classes"].items():
            covered = any(c in v for v in cal.values())
            row["null_covered"] = bool(covered)
            row["null_uncalibrated"] = bool(c in unc and not covered)
            row["null_value_joined"] = (cal.get("joined") or {}).get(c)
            if row["nodes_total"] == 0:
                row["status"] = "never-emitted"
            elif not covered:
                # [PART 2c] NOT "scored-but-uncalibrated": such a class earns
                # exactly zero credit at any similarity, because corrected_grid
                # skips null >= 1-eps and its block stays at zero. Proven at
                # similarity 0.95 in Topology/m60_part2c_credit.json.
                row["status"] = "emitted-but-unscored"
            else:
                row["status"] = "accounted"
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("\n%-22s %6s %6s %8s %10s %s"
              % ("NODE CLASS", "views", "nodes", "null?", "null val", "status"))
        for c, r in sorted(res["classes"].items(), key=lambda kv: -kv[1]["nodes_total"]):
            print("%-22s %3d/%-2d %6d %8s %10s %s"
                  % (c, r["emitted_views"], r["views"], r["nodes_total"],
                     "yes" if r["null_covered"] else ("uncal" if r["null_uncalibrated"] else "NO"),
                     ("%.4f" % r["null_value_joined"]) if r["null_value_joined"] is not None else "-",
                     r["status"]))
        print("\n%-26s %6s %8s" % ("EDGE TYPE", "views", "count"))
        for e, r in sorted(res["edges"].items(), key=lambda kv: -kv[1]["count_total"]):
            print("%-26s %3d/%-2d %8d" % (e, r["emitted_views"], r["views"], r["count_total"]))
        print("\nskipped lenses:", res["skipped_lenses"] or "none")
        print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
