"""M64 / PHASE 2B -- the DEV gate for the four-channel design (before Stage 3).

WHAT IT MEASURES, on the stratified 192-pair DEV set
====================================================
16 DEV objects x 3 view bins (N=090-045, M=090-090, F=045-000) x 4 candidates
(truth = the query object at the bin's stored label + the first 3 non-self shortlist impostors
from `Topology/m54_k1_door_shortlists.json`) = 192 pairs, 151 unique images
(16 query images at 066-063 + the stored images at the three bin labels).

Two arms per pair:
  SHIPPED BASELINE -- Phase 2R switches OFF (PLACEMENT_NODE_COLOUR=False,
    CHROMATIC_OPPONENT_COLOR_CONSTANCY=False, POLARITY_RICH_FIELD_UNIFIED=False,
    EDGE_SURFACE_GROUPING_POST_TIER3=False, RECURRENT_GROUPING_ENABLED=False), MATCHER_FLAGS ON,
    MATCH_OBJECTIVE=chance_corrected, charge off.
  PHASE 2R ON -- PLACEMENT_NODE_COLOUR=True, NODE_COLOUR_LAM_L=0.0,
    CHROMATIC_OPPONENT_COLOR_CONSTANCY=True, POLARITY_RICH_FIELD_UNIFIED=True,
    EDGE_SURFACE_GROUPING_POST_TIER3=True, RECURRENT_GROUPING_ENABLED=False (1-step).

FROM THE PHASE-2R-ON ALIGNMENT ONLY (no re-alignment) the per-channel standalone signal is
computed by restricting the alignment's credited terms to the nodes/edges of each channel:

  BOUNDARY : CONTOUR_PEAK, PEAK_CHAIN, Contour, ContourFragment, BorderOwnership, Boundary,
             BoundaryArc, Corner, CornerPoint, Junction, T, Y, L, Arrow, EndStopped, IllusoryContour
  COLOUR   : Color, ColorBoundary, Onset, DENSE_FIELD_CHROMA
  SURFACE  : Surface, SurfaceFragment, Texture, TextureBoundary, Orientation, OrientationPol,
             Polarity, DENSE_FIELD          (ablation: without DENSE_FIELD and TextureBoundary)
  STRUCTURE: RegionShape, CurveComplex, Position, Blob

Per channel the per-pair channel score is the chance-corrected objective restricted to that
channel's node classes / edges: node term per side over the channel's node mass, one edge term
`credit / max(mass_a, mass_b)`, arithmetic mean of the measured terms -- the shipped arithmetic
applied to a channel partition.

METRICS per channel x bin: within-query AUC (truth vs the 3 impostors, rank-tie aware), Top-1 over
the 4-candidate group, and the truth-minus-best-impostor gap.  Plus the whole-pair AUC/Top-1 for
both arms (score_shipped = the shipped number).

F-BIN TRUTH TAIL CHECK (gamma lock).
  `matching.objective.unclipped_corrected_grid` on the same alignment: the pre-clip
  chance-corrected values of the matched pairs per class; `P(preclip < 0 | truth, bin=F)` and
  `P(preclip < -0.08 | truth, bin=F)`.  gamma stays 0.0 unless F-bin truths NEVER trigger the tail.
  Foreshortened coverage: sqrt(cov_A * cov_B) per channel per pair (geometric mean of the channel
  node coverage on the two sides) -> mean per bin (F bin = foreshortened view).

RESUMABILITY.  Rows are appended to `Topology/m64_phase2b_gate.json` atomically after every pair
(temp + rename) so a kill can never lose more than one pair.  `--resume` skips pairs whose key is
already present.  `--batch-size` bounds one invocation and the tool prints one line per pair with
the elapsed seconds so a chunk can be planned.

Usage:
  python work/tools/m64_phase2b_gate.py --batch-size 8
  python work/tools/m64_phase2b_gate.py --batch-size 8 --resume
  python work/tools/m64_phase2b_gate.py --analyse            # summary from stored rows
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "work" / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "work" / "tools"))

SCHEMA = "m64-phase2b-gate-v1"
OUT = ROOT / "Topology" / "m64_phase2b_gate.json"
SUMMARY = ROOT / "Topology" / "m64_phase2b_gate_summary.json"

CORPUS = ROOT / "data" / "ETH-80-master"
DEV_OBJS = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
            "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
BINS = ("N", "M", "F")
BIN_STORED = {"N": "090-045", "M": "090-090", "F": "045-000"}
QUERY_VIEW = "066-063"
SHORTLIST_N = 8
N_IMPOSTORS = 3

#: THE CHANNEL PARTITION OF THE LENS CLASSES (Stage 3.1, pinned here for the gate).
CHANNEL_CLASSES: Dict[str, Tuple[str, ...]] = {
    "BOUNDARY": ("CONTOUR_PEAK", "PEAK_CHAIN", "Contour", "ContourFragment", "BorderOwnership",
                 "Boundary", "BoundaryArc", "Corner", "CornerPoint", "Junction", "T", "Y", "L",
                 "Arrow", "EndStopped", "IllusoryContour"),
    "COLOUR": ("Color", "ColorBoundary", "Onset", "DENSE_FIELD_CHROMA"),
    "SURFACE": ("Surface", "SurfaceFragment", "Texture", "TextureBoundary", "Orientation",
                "OrientationPol", "Polarity", "DENSE_FIELD"),
    "STRUCTURE": ("RegionShape", "CurveComplex", "Position", "Blob"),
}
#: SURFACE ablation: the dense field and the texture/colour step are the two non-surface-vocabulary
#: members (DENSE_FIELD is a per-place difference field owned by the join, TextureBoundary is the
#: material step) -> reported as separate channel rows, not a separate channel.
SURFACE_ABLATED = ("DENSE_FIELD", "TextureBoundary")
ABLATION_CLASSES: Dict[str, Tuple[str, ...]] = {
    "SURFACE_NO_DENSE": tuple(c for c in CHANNEL_CLASSES["SURFACE"] if c != "DENSE_FIELD"),
    "SURFACE_NO_TB": tuple(c for c in CHANNEL_CLASSES["SURFACE"] if c != "TextureBoundary"),
    "SURFACE_CORE": tuple(c for c in CHANNEL_CLASSES["SURFACE"]
                          if c not in SURFACE_ABLATED),
}


def _assert_partition() -> None:
    seen: Dict[str, str] = {}
    for ch, classes in CHANNEL_CLASSES.items():
        for c in classes:
            if c in seen:
                raise AssertionError("class %s in two channels: %s, %s" % (c, seen[c], ch))
            seen[c] = ch


_assert_partition()


# ---------------------------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------------------------
def plan() -> List[Dict[str, Any]]:
    import m58_labels as LB
    out: List[Dict[str, Any]] = []
    for q in DEV_OBJS:
        shortlist = list(LB.shortlist(q, SHORTLIST_N))
        #: the shortlist is ranked; the first 3 NON-SELF entries are the impostors.  For the
        #: truth row the query object itself is forced in -- `apple/2` is absent from its own
        #: shortlist (measured), and the gate must still ask "is the truth ranked first?".
        impostors = [c for c in shortlist if c != q][:N_IMPOSTORS]
        if len(impostors) < N_IMPOSTORS:
            raise RuntimeError("query %s has only %d non-self shortlist entries"
                               % (q, len(impostors)))
        for b in BINS:
            label = BIN_STORED[b]
            for c in [q] + impostors:
                out.append({"query": q, "cand": c, "bin": b, "query_view": QUERY_VIEW,
                            "stored_label": label, "is_truth": c == q})
    return out


def plan_digest(rows: List[Dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(
        [(r["query"], r["cand"], r["bin"], r["query_view"], r["stored_label"])
         for r in rows], sort_keys=True).encode()).hexdigest()


def unique_images(rows: List[Dict[str, Any]]) -> int:
    import m58_labels as LB
    imgs = set()
    for r in rows:
        imgs.add(LB.image_path(str(CORPUS), r["query"], view=r["query_view"]))
        imgs.add(LB.image_path(str(CORPUS), r["cand"], view=r["stored_label"]))
    return len(imgs)


# ---------------------------------------------------------------------------------------------
# arm configuration
# ---------------------------------------------------------------------------------------------
def configure(arm: str) -> Dict[str, Any]:
    """Set the arm's switches; return the switch values that key the graph cache."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight

    phase2r = arm == "phase2r"
    P.PLACEMENT_NODE_COLOUR = phase2r
    P.PLACEMENT_NODE_COLOUR_LAM_L = 0.0
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = phase2r
    P.POLARITY_RICH_FIELD_UNIFIED = phase2r
    P.EDGE_SURFACE_GROUPING_POST_TIER3 = phase2r
    P.RECURRENT_GROUPING_ENABLED = False
    P.RECURRENT_GROUPING_STEPS = 4
    #: matcher arm: the shipped M19 matcher flags (identical to M62Harness(matcher="on"))
    P.MATCH_CORRESPONDENCE = True
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    P.PLACEMENT_SCORE_EVIDENCE = True
    P.PLACEMENT_SCORE_WEIGHT = 0.0
    P.MATERIAL_CLIQUE_KNN_K = 0
    P.MATCH_OBJECTIVE = "chance_corrected"
    w = float(shipped_weight())
    for k, v in FE.matcher_flags(w).items():
        setattr(P, k, v)
    FE.apply_recipe()
    #: [CRITICAL] `FE.cell`'s memo is keyed by path + dense flags only, NOT by the graph
    #: switches -- so switching arms in one process would serve a graph built under the other
    #: arm.  Drop the memo (and the matcher's side cache) whenever the arm changes.
    FE.clear_cells()
    return {
        "PLACEMENT_NODE_COLOUR": bool(P.PLACEMENT_NODE_COLOUR),
        "PLACEMENT_NODE_COLOUR_LAM_L": float(P.PLACEMENT_NODE_COLOUR_LAM_L),
        "CHROMATIC_OPPONENT_COLOR_CONSTANCY": bool(P.CHROMATIC_OPPONENT_COLOR_CONSTANCY),
        "POLARITY_RICH_FIELD_UNIFIED": bool(P.POLARITY_RICH_FIELD_UNIFIED),
        "EDGE_SURFACE_GROUPING_POST_TIER3": bool(P.EDGE_SURFACE_GROUPING_POST_TIER3),
        "RECURRENT_GROUPING_ENABLED": bool(P.RECURRENT_GROUPING_ENABLED),
        "PLACEMENT_SCORE_WEIGHT": float(P.PLACEMENT_SCORE_WEIGHT),
    }


# ---------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------
def _class_of(sigs: Dict[int, Any], node: int) -> str:
    got = sigs.get(node)
    return "" if got is None else str(got[0])


def _channel_score(node_credit: Dict[str, float], node_mass_a: Dict[str, float],
                   node_mass_b: Dict[str, float],
                   edge_credit: Dict[str, float], edge_mass_a: Dict[str, float],
                   edge_mass_b: Dict[str, float],
                   classes: Tuple[str, ...]) -> Dict[str, Any]:
    """Channel score: arithmetic mean of the measured terms restricted to `classes`.

    Same arithmetic as the shipped `chance_corrected` objective: a node term per side
    (`credit / side_mass`), averaged over the sides with mass; one edge term
    (`credit / max(mass_a, mass_b)`).
    """
    cs = set(classes)
    nc = math.fsum(node_credit.get(c, 0.0) for c in cs)
    na = math.fsum(node_mass_a.get(c, 0.0) for c in cs)
    nb = math.fsum(node_mass_b.get(c, 0.0) for c in cs)
    ec = math.fsum(edge_credit.get(c, 0.0) for c in cs)
    ea = math.fsum(edge_mass_a.get(c, 0.0) for c in cs)
    eb = math.fsum(edge_mass_b.get(c, 0.0) for c in cs)
    terms: List[float] = []
    if na > 0:
        terms.append(nc / na)
    if nb > 0:
        terms.append(nc / nb)
    emax = max(ea, eb)
    if emax > 0:
        terms.append(ec / emax)
    score = (math.fsum(terms) / len(terms)) if terms else None
    return {"score": score, "node_credit": nc, "node_mass_a": na, "node_mass_b": nb,
            "edge_credit": ec, "edge_mass_a": ea, "edge_mass_b": eb,
            "measured_terms": len(terms)}


def _channel_terms(a: Any, b: Any, sigs_a: Any, sigs_b: Any, mapping: Dict[int, int],
                   grid: Any, node_chance: Dict[Any, float], edge_chance: Any
                   ) -> Dict[str, Dict[str, float]]:
    """Per-lens-class node credit/mass (both sides) and edge credit/mass (both sides).

    Node credit: `corrected_grid` value of each mapped pair whose corrected value is > 0
    (the shipped objective's rule: at-or-below chance earns 0 and leaves the mapping).
    Edge credit: the chance-corrected credit (`corrected_credit`) of each preserved edge of a
    chargeable type.  An edge whose two endpoints are in different lens classes has its credit and
    mass split evenly between the two classes, so the channel totals add up to the graph's.
    """
    from matching import objective as OBJ
    import matching.joint_mcs as J

    na = sorted(int(n) for n in a.nodes)
    nb = sorted(int(n) for n in b.nodes)
    ka = [_class_of(sigs_a, n) for n in na]
    kb = [_class_of(sigs_b, n) for n in nb]
    ia = {n: i for i, n in enumerate(na)}
    ib = {n: j for j, n in enumerate(nb)}
    cc = OBJ.corrected_grid(grid, ka, kb, node_chance)

    node_credit: Dict[str, float] = defaultdict(float)
    node_mass_a: Dict[str, float] = defaultdict(float)
    node_mass_b: Dict[str, float] = defaultdict(float)
    sa_keys, sb_keys = set(ka), set(kb)
    for n in na:
        c = _class_of(sigs_a, n)
        if c in sb_keys:
            node_mass_a[c] += 1.0
    for n in nb:
        c = _class_of(sigs_b, n)
        if c in sa_keys:
            node_mass_b[c] += 1.0
    for u, v in sorted(mapping.items()):
        u, v = int(u), int(v)
        if u not in ia or v not in ib:
            continue
        val = float(cc[ia[u], ib[v]])
        if val > 0.0:
            node_credit[_class_of(sigs_a, u)] += val

    edge_credit: Dict[str, float] = defaultdict(float)
    edge_mass_a: Dict[str, float] = defaultdict(float)
    edge_mass_b: Dict[str, float] = defaultdict(float)
    from core.types import UNDIRECTED_EDGE_TYPES
    from matching.objective import _edge_type_key, chargeable_types
    charge = chargeable_types(edge_chance)
    b_dir = {(x, y, et) for x, y, et in b.edges if et not in UNDIRECTED_EDGE_TYPES}
    b_und = {(min(x, y), max(x, y), et) for x, y, et in b.edges if et in UNDIRECTED_EDGE_TYPES}

    def _split(c1: str, c2: str) -> List[Tuple[str, float]]:
        if c1 == c2:
            return [(c1, 1.0)]
        return [(c1, 0.5), (c2, 0.5)]

    for x, y, et in sorted(a.edges, key=J.edge_key):
        if _edge_type_key(et) not in charge:
            continue
        cx, cy = _class_of(sigs_a, x), _class_of(sigs_a, y)
        for c, w in _split(cx, cy):
            edge_mass_a[c] += w
        u, v = mapping.get(x), mapping.get(y)
        if u is None or v is None:
            continue
        if et in UNDIRECTED_EDGE_TYPES:
            present = (min(u, v), max(u, v), et) in b_und
        else:
            present = (u, v, et) in b_dir
        if not present:
            continue
        credit = J.edge_pair_credit(a, b, x, y, u, v, et)
        if credit is None:
            continue
        corrected = OBJ.corrected_credit(float(credit), edge_chance.get(_edge_type_key(et)))
        for c, w in _split(cx, cy):
            edge_credit[c] += corrected * w
    for x, y, et in sorted(b.edges, key=J.edge_key):
        if _edge_type_key(et) not in charge:
            continue
        cx, cy = _class_of(sigs_b, x), _class_of(sigs_b, y)
        for c, w in _split(cx, cy):
            edge_mass_b[c] += w
    return {"node_credit": dict(node_credit), "node_mass_a": dict(node_mass_a),
            "node_mass_b": dict(node_mass_b), "edge_credit": dict(edge_credit),
            "edge_mass_a": dict(edge_mass_a), "edge_mass_b": dict(edge_mass_b)}


def _preclip_tails(a: Any, b: Any, sigs_a: Any, sigs_b: Any, mapping: Dict[int, int],
                   grid: Any, node_chance: Dict[Any, float], threshold: float = -0.08
                   ) -> Dict[str, Any]:
    """Pre-clip chance-corrected values of the matched pairs, per lens class.

    `unclipped_corrected_grid` = (raw - chance)/(1 - chance) with NO clip, NaN on cross-class
    cells and on classes with no usable chance.  The tail check asks whether a TRUTH pair's
    matched nodes sit below zero (P(preclip < 0)) or below the deadband (P(preclip < -0.08)).
    """
    from matching import objective as OBJ
    na = sorted(int(n) for n in a.nodes)
    nb = sorted(int(n) for n in b.nodes)
    ka = [_class_of(sigs_a, n) for n in na]
    kb = [_class_of(sigs_b, n) for n in nb]
    ia = {n: i for i, n in enumerate(na)}
    ib = {n: j for j, n in enumerate(nb)}
    ug = OBJ.unclipped_corrected_grid(grid, ka, kb, node_chance)
    by_class: Dict[str, List[float]] = defaultdict(list)
    for u, v in sorted(mapping.items()):
        u, v = int(u), int(v)
        if u not in ia or v not in ib:
            continue
        val = float(ug[ia[u], ib[v]])
        if not math.isfinite(val):
            continue
        by_class[_class_of(sigs_a, u)].append(val)
    out = {"n_matched": sum(len(v) for v in by_class.values()),
           "p_neg": {}, "p_tail": {}, "mean": {}, "min": {}}
    for cls, vals in by_class.items():
        out["p_neg"][cls] = sum(1 for x in vals if x < 0.0) / len(vals)
        out["p_tail"][cls] = sum(1 for x in vals if x < threshold) / len(vals)
        out["mean"][cls] = math.fsum(vals) / len(vals)
        out["min"][cls] = min(vals)
    return out


def _channel_coverage(mapping: Dict[int, int], sigs_a: Any, sigs_b: Any, a: Any, b: Any
                      ) -> Dict[str, float]:
    """sqrt(cov_A * cov_B) per channel: the symmetric geometric-mean node coverage.

    cov_side = (mapped nodes of the channel) / (nodes of the channel on that side).  The geometric
    mean penalises a channel that only exists on one side (a foreshortened view loses nodes).
    """
    mapped: Dict[str, int] = defaultdict(int)
    for u in mapping:
        mapped[_class_of(sigs_a, int(u))] += 1
    out = {}
    for ch, classes in CHANNEL_CLASSES.items():
        cs = set(classes)
        n_a = sum(1 for n in a.nodes if _class_of(sigs_a, int(n)) in cs)
        n_b = sum(1 for n in b.nodes if _class_of(sigs_b, int(n)) in cs)
        n_m = sum(v for c, v in mapped.items() if c in cs)
        if n_a <= 0 or n_b <= 0:
            out[ch] = 0.0
            continue
        cov_a = min(1.0, n_m / n_a)
        cov_b = min(1.0, n_m / n_b)
        out[ch] = math.sqrt(max(0.0, cov_a) * max(0.0, cov_b))
    return out


def _pair_grid(a: Any, b: Any, na: List[int], nb: List[int], sigs_a: Any, sigs_b: Any):
    try:
        import matching.joint_mcs as J
        grid, tr = J._pair_sim_grid(a, b, na, nb, sigs_a, sigs_b)
        if grid is not None:
            return grid, tr
    except Exception:
        pass
    from matching import objective as OBJ
    return OBJ.node_similarity_grid(na, nb, sigs_a, sigs_b), False


def default_channel_record(a: Any, b: Any, sigs_a: Any, sigs_b: Any, res: Any) -> Dict[str, Any]:
    """Per-channel standalone terms and the F-bin tail check from the returned alignment."""
    from matching import objective as OBJ
    na = sorted(int(n) for n in a.nodes)
    nb = sorted(int(n) for n in b.nodes)
    grid, _tr = _pair_grid(a, b, na, nb, sigs_a, sigs_b)
    node_chance, edge_chance = OBJ.pair_chance_levels(a, b, na, nb, sigs_a, sigs_b, grid=grid)
    mapping = {int(u): int(v) for u, v in dict(res.mapping).items()}
    terms = _channel_terms(a, b, sigs_a, sigs_b, mapping, grid, node_chance, edge_chance)
    out: Dict[str, Any] = {"channel": {}, "tail": {}, "coverage": {}}
    for ch, classes in CHANNEL_CLASSES.items():
        out["channel"][ch] = _channel_score(terms["node_credit"], terms["node_mass_a"],
                                            terms["node_mass_b"], terms["edge_credit"],
                                            terms["edge_mass_a"], terms["edge_mass_b"], classes)
    for ch, classes in ABLATION_CLASSES.items():
        out["channel"][ch] = _channel_score(terms["node_credit"], terms["node_mass_a"],
                                            terms["node_mass_b"], terms["edge_credit"],
                                            terms["edge_mass_a"], terms["edge_mass_b"], classes)
    out["tail"] = _preclip_tails(a, b, sigs_a, sigs_b, mapping, grid, node_chance)
    out["coverage"] = _channel_coverage(mapping, sigs_a, sigs_b, a, b)
    return out


def score_pair(row: Dict[str, Any], arm: str) -> Dict[str, Any]:
    """Score one pair under `arm`; returns the row record."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    import matching.joint_mcs as J
    import m58_labels as LB

    qp = LB.image_path(str(CORPUS), row["query"], view=row["query_view"])
    cp = LB.image_path(str(CORPUS), row["cand"], view=row["stored_label"])
    t0 = time.perf_counter()
    qimg, qg, _ = FE.cell(qp, "m64-phase2b")
    cimg, cg, _ = FE.cell(cp, "m64-phase2b")
    t_graph = time.perf_counter() - t0
    a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
    wiring = None
    if PJ.join_on():
        qj = getattr(a, "pre_join", None) or qg.subgraph
        cj = getattr(b, "pre_join", None) or cg.subgraph
        wiring = (qj, cj)
    t0 = time.perf_counter()
    res = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                      placement_images=(qimg, cimg), dense_wiring=wiring)
    t_align = time.perf_counter() - t0
    rec = {"score_shipped": float(res.score_shipped), "score": float(res.score),
           "n_mapped": len(res.mapping), "graph_or_cache_s": round(t_graph, 3),
           "alignment_s": round(t_align, 3)}
    #: the objective's own measured terms (node_query / node_stored / edge / place).  The `place`
    #: term is the DENSE content path -- the only way the dense layer enters the shipped score --
    #: so it is reported beside the sparse per-channel terms.
    sr = getattr(res, "scorer_record", None) or {}
    tr = sr.get("terms") or {}
    rec["terms"] = {k: (None if v is None else float(v)) for k, v in tr.items()}
    rec["place_measured"] = sr.get("terms", {}).get("place") is not None
    if arm == "phase2r":
        rec.update(default_channel_record(a, b, qg.sigs, cg.sigs, res))
    return rec


# ---------------------------------------------------------------------------------------------
# worker pool (each process keeps its own FE cell memo; arm switches clear it)
# ---------------------------------------------------------------------------------------------
_WORKER_ARM: Optional[str] = None


def _worker_task(task: Tuple[str, Dict[str, Any]]) -> Dict[str, Any]:
    global _WORKER_ARM
    arm, r = task
    if arm != _WORKER_ARM:
        configure(arm)
        _WORKER_ARM = arm
    rec = dict(r)
    rec["arm"] = arm
    t0 = time.perf_counter()
    try:
        rec.update(score_pair(r, arm))
    except Exception as exc:
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pair_s"] = round(time.perf_counter() - t0, 3)
    rec["pid"] = os.getpid()
    #: keep RSS bounded: drop the pair's cells/side cache before the next task
    try:
        from matching import placement_frontend as _FE
        _FE.clear_cells()
    except Exception:
        pass
    return rec


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------
def _wauc(pairs: List[Dict[str, Any]], get) -> Optional[float]:
    lab = [1 if r["is_truth"] else 0 for r in pairs]
    if sum(lab) == 0 or sum(lab) == len(lab):
        return None
    vals = []
    for r in pairs:
        v = get(r)
        if v is None:
            return None
        vals.append(float(v))
    srt = sorted(range(len(pairs)), key=lambda i: vals[i])
    ranks: Dict[int, float] = {}
    i = 0
    while i < len(srt):
        j = i
        while j < len(srt) and vals[srt[j]] == vals[srt[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[srt[k]] = avg
        i = j
    n1 = sum(lab)
    n0 = len(lab) - n1
    rsum = sum(ranks[i] for i in range(len(pairs)) if lab[i])
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def _top1(pairs: List[Dict[str, Any]], get) -> Optional[int]:
    vals = [get(r) for r in pairs]
    if any(v is None for v in vals):
        return None
    mx = max(vals)
    return 1 if any(r["is_truth"] and v == mx for r, v in zip(pairs, vals)) else 0


def _gap(pairs: List[Dict[str, Any]], get) -> Optional[float]:
    t = [get(r) for r in pairs if r["is_truth"]]
    i = [get(r) for r in pairs if not r["is_truth"]]
    if not t or not i or any(v is None for v in t + i):
        return None
    return float(max(t) - max(i))


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Metrics per arm x channel x bin + overall from the stored rows."""
    ok = [r for r in rows if "error" not in r and r.get("score_shipped") is not None]
    arms = sorted({r.get("arm") for r in rows if "arm" in r})
    out: Dict[str, Any] = {"arms": {}}
    for arm in arms:
        sub = [r for r in ok if r.get("arm") == arm]
        by_qb: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in sub:
            by_qb[(r["query"], r["bin"])].append(r)
        agg: Dict[str, Any] = {"n_pairs": len(sub), "n_groups": len(by_qb)}
        TERM_KEYS = ("node_query", "node_stored", "edge", "place")
        term_agg: Dict[str, Any] = {}
        for tk in TERM_KEYS:
            per_bin_t: Dict[str, Any] = {}
            for b in BINS:
                qb = {k: v for k, v in by_qb.items() if k[1] == b}
                aucs, gaps = [], []
                for g in qb.values():
                    if len(g) != 1 + N_IMPOSTORS:
                        continue
                    get = (lambda r, t=tk: (r.get("terms") or {}).get(t))
                    a_ = _wauc(g, get)
                    if a_ is not None:
                        aucs.append(a_)
                    gp = _gap(g, get)
                    if gp is not None:
                        gaps.append(gp)
                per_bin_t[b] = {"auc_mean": (sum(aucs) / len(aucs)) if aucs else None,
                                "gap_mean": (sum(gaps) / len(gaps)) if gaps else None,
                                "n_groups": len(aucs)}
            all_a = [per_bin_t[b]["auc_mean"] for b in BINS
                     if per_bin_t[b]["auc_mean"] is not None]
            term_agg[tk] = {"per_bin": per_bin_t,
                            "auc_mean": (sum(all_a) / len(all_a)) if all_a else None}
        agg["objective_terms"] = term_agg
        for key in ("score_shipped", "score"):
            aucs, t1s, gaps = [], [], []
            for g in by_qb.values():
                if len(g) != 1 + N_IMPOSTORS:
                    continue
                a = _wauc(g, lambda r, k=key: r.get(k))
                if a is not None:
                    aucs.append(a)
                t = _top1(g, lambda r, k=key: r.get(k))
                if t is not None:
                    t1s.append(t)
                gp = _gap(g, lambda r, k=key: r.get(k))
                if gp is not None:
                    gaps.append(gp)
            agg[key] = {"auc_mean": (sum(aucs) / len(aucs)) if aucs else None,
                        "top1_rate": (sum(t1s) / len(t1s)) if t1s else None,
                        "gap_mean": (sum(gaps) / len(gaps)) if gaps else None,
                        "n_groups": len(aucs)}
        if arm == "phase2r":
            chans = sorted({c for r in sub for c in (r.get("channel") or {})})
            agg["channels"] = {}
            for ch in chans:
                per_bin: Dict[str, Any] = {}
                for b in BINS:
                    qb = {k: v for k, v in by_qb.items() if k[1] == b}
                    aucs, t1s, gaps = [], [], []
                    for g in qb.values():
                        if len(g) != 1 + N_IMPOSTORS:
                            continue
                        get = (lambda r, c=ch: ((r.get("channel") or {}).get(c) or {}).get("score"))
                        a = _wauc(g, get)
                        if a is not None:
                            aucs.append(a)
                        t = _top1(g, get)
                        if t is not None:
                            t1s.append(t)
                        gp = _gap(g, get)
                        if gp is not None:
                            gaps.append(gp)
                    per_bin[b] = {"auc_mean": (sum(aucs) / len(aucs)) if aucs else None,
                                  "top1_rate": (sum(t1s) / len(t1s)) if t1s else None,
                                  "gap_mean": (sum(gaps) / len(gaps)) if gaps else None,
                                  "n_groups": len(aucs)}
                aucs = [per_bin[b]["auc_mean"] for b in BINS if per_bin[b]["auc_mean"] is not None]
                n_tot = sum(per_bin[b]["n_groups"] for b in BINS)
                t_tot = sum((per_bin[b]["top1_rate"] or 0.0) * per_bin[b]["n_groups"]
                            for b in BINS)
                agg["channels"][ch] = {
                    "per_bin": per_bin,
                    "auc_mean": (sum(aucs) / len(aucs)) if aucs else None,
                    "top1_rate": (t_tot / n_tot) if n_tot else None,
                    "n_groups": n_tot,
                }
            tail: Dict[str, Any] = {"n_truth_f": 0, "p_neg": defaultdict(list),
                                    "p_tail": defaultdict(list), "mean": defaultdict(list)}
            for r in sub:
                if r["bin"] != "F" or not r["is_truth"]:
                    continue
                tail["n_truth_f"] += 1
                t = r.get("tail") or {}
                for cls, v in (t.get("p_neg") or {}).items():
                    tail["p_neg"][cls].append(v)
                for cls, v in (t.get("p_tail") or {}).items():
                    tail["p_tail"][cls].append(v)
                for cls, v in (t.get("mean") or {}).items():
                    tail["mean"][cls].append(v)
            agg["f_truth_tail"] = {
                "n": tail["n_truth_f"],
                "p_neg": {k: sum(v) / len(v) for k, v in tail["p_neg"].items() if v},
                "p_tail": {k: sum(v) / len(v) for k, v in tail["p_tail"].items() if v},
                "mean": {k: sum(v) / len(v) for k, v in tail["mean"].items() if v},
            }
            cov = {}
            for ch in CHANNEL_CLASSES:
                cov[ch] = {}
                for b in BINS:
                    vals = [(r.get("coverage") or {}).get(ch) for r in sub if r["bin"] == b]
                    vals = [v for v in vals if v is not None]
                    cov[ch][b] = (sum(vals) / len(vals)) if vals else None
            agg["coverage_by_channel_bin"] = cov
        out["arms"][arm] = agg
    return out


# ---------------------------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------------------------
def _read() -> Dict[str, Any]:
    if not OUT.exists():
        return {"schema": SCHEMA, "rows": []}
    return json.loads(OUT.read_text(encoding="utf-8"))


def _atomic_write(obj: Dict[str, Any]) -> None:
    tmp = OUT.with_suffix(OUT.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, OUT)


def _key(r: Dict[str, Any]) -> Tuple[str, str, str, str]:
    return (r["arm"], r["query"], r["cand"], r["bin"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--arm", choices=("baseline", "phase2r"), default=None)
    ap.add_argument("--workers", type=int, default=1,
                    help="scoring processes (2 fits in 4 GB; each holds 1 pair's graphs)")
    a = ap.parse_args()

    rows_plan = plan()
    digest = plan_digest(rows_plan)
    if a.analyse:
        data = _read()
        s = summarise(data["rows"])
        SUMMARY.write_text(json.dumps({"schema": "m64-phase2b-gate-summary-v1",
                                       "plan_digest": digest, "summary": s},
                                      indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(s, indent=1)[:4000])
        return 0

    data = _read()
    if data.get("rows") and data.get("plan_digest") not in (None, digest):
        raise SystemExit("stored rows belong to a different pair plan; refusing to merge")
    data["plan_digest"] = digest
    data["n_unique_images"] = unique_images(rows_plan)
    data["schema"] = SCHEMA
    rows = list(data.get("rows", []))
    done = {_key(r) for r in rows if "error" not in r and r.get("score_shipped") is not None}

    todo = []
    for r in rows_plan:
        for arm in (("baseline", "phase2r") if a.arm is None else (a.arm,)):
            if (arm, r["query"], r["cand"], r["bin"]) in done:
                continue
            todo.append((arm, r))
    print("plan=%d pairs (%d unique images) todo=%d  batch=%d"
          % (len(rows_plan), data["n_unique_images"], len(todo), a.batch_size), flush=True)

    #: group the todo list by arm so a worker does not clear its cell memo on every task
    todo.sort(key=lambda t: (0 if t[0] == "baseline" else 1,
                             t[1]["query"], t[1]["bin"], t[1]["cand"]))
    batch = todo[:max(1, a.batch_size)]
    t_all = time.perf_counter()
    if a.workers > 1:
        import concurrent.futures as _cf
        import multiprocessing as _mp
        #: spawn: each worker starts from the same clean import state (the parent's parsed
        #: switches must not leak in through fork)
        ctx = _mp.get_context("spawn")
        with _cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
            futs = {ex.submit(_worker_task, t): t for t in batch}
            for i, fut in enumerate(_cf.as_completed(futs), 1):
                rec = fut.result()
                rows.append(rec)
                data["rows"] = rows
                _atomic_write(data)
                print("  [%d/%d] %s %s vs %s bin=%s %.1fs %s"
                      % (i, len(batch), rec["arm"], rec["query"], rec["cand"], rec["bin"],
                         rec["pair_s"],
                         ("ERROR " + rec["error"]) if "error" in rec else
                         "score=%.4f mapped=%d" % (rec.get("score_shipped", 0.0),
                                                    rec.get("n_mapped", 0))),
                      flush=True)
    else:
        cur_arm = None
        for i, (arm, r) in enumerate(batch, 1):
            if arm != cur_arm:
                arm_cfg = configure(arm)
                cur_arm = arm
                print("ARM", arm, arm_cfg, flush=True)
            rec = _worker_task((arm, r))
            rows.append(rec)
            data["rows"] = rows
            _atomic_write(data)
            print("  [%d/%d] %s %s vs %s bin=%s %.1fs %s"
                  % (i, len(batch), arm, r["query"], r["cand"], r["bin"], rec["pair_s"],
                     ("ERROR " + rec["error"]) if "error" in rec else
                     "score=%.4f mapped=%d" % (rec.get("score_shipped", 0.0),
                                                rec.get("n_mapped", 0))),
                  flush=True)
    print("batch done in %.1fs; total rows=%d" % (time.perf_counter() - t_all, len(rows)),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
