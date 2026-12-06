"""M58 / PART 0b -- ONE SCORER CONFIG, shared by every read in this mission.

THE DEFECT THIS REPLACES (verified, F9a / F9b).  Three harnesses scored the "same" pair three
different ways, and none of them ran the shipped configuration:

  * `work/tools/m57_part6_read.py` set **no** M19 matcher flags at all.  `PLACEMENT_MATCHER_ENABLED`
    and `PLACEMENT_MATCHER_STRICT` therefore fell back to `parameters/_text.py`'s env default,
    which is **False** -- the read measured a different code path from CLOSE-D, so its rows are
    not comparable with it (F9a).
  * `work/tools/m57_part5.py` set `PLACEMENT_SCORE_EVIDENCE = True` for the pooled arm but left
    `PLACEMENT_SCORE_WEIGHT` at its default **0.0**, then read `res.score_shipped`.  The flag was
    inert: `joint_mcs` computed the evidence term and multiplied it by zero, and the number
    reported was the pre-evidence score anyway (F9b).
  * the deployed path (`Topology/placement_m22_eth80.pair_score_job`) sets
    `MATCHER_ENABLED=True`, `EVIDENCE=True`, `WEIGHT=shipped_weight()` (**0.375**),
    `MATCHER_STRICT=True`, and scores `joint_mcs(q.subgraph, r.subgraph, ...)` -- the JOINED
    graphs, with `places_only()` applied inside `joint_mcs`, and no dense wiring.

THE CONTRACT HERE is narrow on purpose:

  `score_pair(qpath, rpath, objective=..., dense=...)` returns the shipped number together with
  every flag and graph view it was produced under, so a parity test can compare it to
  `pair_details()` field by field, and so a read can never again report a number whose
  configuration is not written next to it.

`score_deployed()` is the parity target: it reproduces `pair_score_job` exactly, in this process,
without touching the M22 caches.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

#: The flags the shipped pair score runs under.  `weight` is the M19 bundle's w (0.375), read at
#: call time from `matching/placement_score_params.json` -- never hard-coded.
_FLAG_NAMES = ("PLACEMENT_MATCHER_ENABLED", "PLACEMENT_SCORE_EVIDENCE",
               "PLACEMENT_SCORE_WEIGHT", "PLACEMENT_MATCHER_STRICT", "MATCH_OBJECTIVE",
               "PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")


def shipped_weight() -> float:
    from matching.placement_bundle import shipped_weight as _w
    return float(_w())


def deployed_flags() -> Dict[str, Any]:
    """The exact flags `pair_score_job` sets, as a dict (weight included)."""
    return {"PLACEMENT_MATCHER_ENABLED": True,
            "PLACEMENT_SCORE_EVIDENCE": True,
            "PLACEMENT_SCORE_WEIGHT": shipped_weight(),
            "PLACEMENT_MATCHER_STRICT": True}


def _apply(objective: str, dense: bool, evidence: bool, weight: Optional[float]) -> Dict[str, Any]:
    import parameters as P
    saved = {n: getattr(P, n, None) for n in _FLAG_NAMES}
    P.PLACEMENT_MATCHER_ENABLED = True
    P.PLACEMENT_MATCHER_STRICT = True
    P.PLACEMENT_SCORE_EVIDENCE = bool(evidence)
    #: [F9b] the weight is set WITH the flag: evidence on at weight 0 is a flag that does nothing,
    #: and a read that sets it must say so.  `evidence=False` pins the weight to 0 as well, so the
    #: two cannot disagree.
    P.PLACEMENT_SCORE_WEIGHT = (float(weight if weight is not None else shipped_weight())
                                if evidence else 0.0)
    P.MATCH_OBJECTIVE = objective
    P.PLACEMENT_DENSE_FIELD = bool(dense)
    P.PLACEMENT_DENSE_JOIN = bool(dense)
    P.PLACEMENT_DOOR_DENSE_WIRING = False
    return saved


def release_graphs() -> None:
    """Drop every module-level memo that holds a strong reference to a GRAPH.

    [M58 / PART 6 -- THE WORKER DEATH, NAMED]  `matching.joint_mcs._PAIR_SIM` is the node-similarity
    grid memo (`_PAIR_SIM_MAX = 3` entries) and `_ALIGN_MEMO` (`_ALIGN_MEMO_MAX = 12`) the
    alignment memo.  BOTH are keyed by `id(a), id(b)` and hold **strong references to the graphs**,
    deliberately, so an `id()` can never be reused under a live entry.  The effect on a long read
    is that a worker retains up to 3 pairs of graphs for good: measured on this tree, 9,490
    `EdgeParams` objects (~57 MB) per pair, 38,231 (~410 MB RSS) after four pairs, and 77,401
    (~612 MB) after eight -- with `cells=0 side=0` the whole time, so the cell memo was never the
    leak.  Two workers then cross the 3.9 GB box and the pool dies; the parent's `as_completed`
    never learns of it and the heartbeat still says "alive".  That is F10, and it is not an OOM
    in the scorer: it is a cache that was never released between pairs.

    Calling this after a pair is free -- the next pair would have missed those keys anyway (the
    memo is smaller than the working set) -- and it is the difference between a worker that grows
    to one pair's footprint and one that grows without bound.  `tests/test_m58_no_graph_retention`
    pins it.
    """
    import gc
    try:
        from matching import joint_mcs as JM
        for name in ("_PAIR_SIM", "_ALIGN_MEMO"):
            d = getattr(JM, name, None)
            if d is not None:
                d.clear()
    except Exception:                      # pragma: no cover - the module always exists here
        pass
    #: [M58 / PART 4b -- THE THIRD GRAPH-HOLDING MEMO]  `objective._CHANCE_MEMO` (4 entries) is
    #: keyed by `(id(a), id(b), sample, seed)` with value `(a, b, node_chance, edge_chance)` -- it
    #: holds the GRAPHS.  PART 6 found the two joint_mcs memos and clearing only those left the
    #: growth plainly measurable: three pairs in one process peaked 715 -> 844 -> 1009 MB.
    try:
        from matching import objective as OB
        d = getattr(OB, "_CHANCE_MEMO", None)
        if d is not None:
            d.clear()
    except Exception:                      # pragma: no cover
        pass
    #: [M58 / PART 4b -- GIVE IT BACK TO THE KERNEL]  Even with every memo cleared, glibc keeps the
    #: arenas: RSS 510 -> 627 -> 730 -> 790, and `malloc_trim(0)` after each pair returned
    #: 377 -> 482 -> 566 -> 629, i.e. ~130 MB a pair freed but never unmapped.
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:                      # pragma: no cover - not glibc
        pass
    gc.collect()


def _restore(saved: Dict[str, Any]) -> None:
    import parameters as P
    for k, v in saved.items():
        if v is not None:
            setattr(P, k, v)


def score_pair(qpath: str, rpath: str, objective: str = "pooled_dice", dense: bool = False,
               evidence: Optional[bool] = None, weight: Optional[float] = None,
               joined: bool = True, release: bool = True) -> Dict[str, Any]:
    """The shipped pair score, with its configuration recorded beside it.

    `objective="pooled_dice"` reproduces the deployed path bit-for-bit (see
    `tests/test_m58_scorer_parity.py`); `objective="chance_corrected"` runs the same graph views
    and flags with the recalibrated objective and the dense place wiring on.

    * `evidence=None` => ON for `pooled_dice` (that is what deployed does), OFF otherwise, because
      the chance-corrected record replaces the evidence term rather than adding it.
    * `dense` builds the dense place wiring and passes it to `joint_mcs`; under `pooled_dice` with
      `dense=False` the score is the deployed one.
    * `joined=True` passes the JOINED subgraphs, as `pair_score_job` does (`joint_mcs` applies
      `places_only` itself).  `joined=False` passes the places-only view directly -- the M57
      harnesses' choice -- and exists only to show that the two agree under `pooled_dice`.
    """
    import _bootstrap  # noqa: F401
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs

    if evidence is None:
        evidence = objective == "pooled_dice"
    saved = _apply(objective, dense, evidence, weight)
    try:
        FE.apply_recipe()
        #: [M58 / F10] THE CELL MEMO IS RELEASED BEFORE THE FIRST BUILD, not after.  `cell()`
        #: clears itself only when its dict is FULL (`len(_CELLS) >= _CELLS_MAX`, checked BEFORE
        #: the insert), so a two-image call never reaches the limit and the previous pair -- up
        #: to 4 graphs, 4 sides and 4 dense fields, ~100-360 MB -- is retained for good.  Measured
        #: on this tree: one process scoring 9 pairs grew 9 -> 1,161 MB; a process given a fresh
        #: memo per pair grows to its own peak and no further.
        FE.clear_cells()
        qi, qg, _ = FE.cell(qpath, "corepair")
        ci, cg, _ = FE.cell(rpath, "corepair")
        wiring = None
        if dense:
            qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
            cj = getattr(PJ.places_only(cg.subgraph), "pre_join", None) or cg.subgraph
            wiring = (qj, cj)
        if joined:
            a, b = qg.subgraph, cg.subgraph
        else:
            a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
        res = joint_mcs(a, b, qg.sigs, cg.sigs, placement_images=(qi, ci), dense_wiring=wiring)
        return {"score": float(res.score_shipped),
                "score_with_evidence": float(res.score),
                #: the shipped dataclass field is `placement_evidence`; reading `.evidence`
                #: silently returned 0.0 and made an active term look dead.
                "evidence": float(getattr(res, "placement_evidence", 0.0) or 0.0),
                "evidence_judged": int(getattr(res, "placement_judged", 0) or 0),
                "objective": objective, "dense": bool(dense), "joined": bool(joined),
                "evidence_on": bool(evidence),
                "weight": float(getattr(__import__("parameters"), "PLACEMENT_SCORE_WEIGHT", 0.0)),
                "flags": {k: getattr(__import__("parameters"), k, None) for k in _FLAG_NAMES},
                "nodes": {"q": len(getattr(a, "nodes", []) or []), "r": len(getattr(b, "nodes", []) or [])},
                "scorer_record": getattr(res, "scorer_record", None),
                #: [M61 / STEP 5b] the abstention charge of the direction that produced this
                #: score -- read off the RESULT, not a process-wide log, because `joint_mcs`
                #: scores both directions and only one of them is returned.
                "charge_record": getattr(res, "charge_record", None),
                #: [M58 / PART 4] THE PER-TERM VALUES, as the ONE scorer computed them.  PART 4 has
                #: to ask whether a term separates the true object from the impostors IN ITS OWN
                #: RIGHT, per gap bin; a combined score cannot answer that, and re-deriving the
                #: terms in the analysis tool would be a second implementation of the arithmetic.
                #: `None` for an unmeasured term, never 0.0.
                "terms": terms_of(res)}
    finally:
        #: and released after: the pair's graphs are dead the moment the score is read
        try:
            from matching import placement_frontend as _FE
            _FE.clear_cells()
        except Exception:                      # pragma: no cover
            pass
        if release:
            release_graphs()
        _restore(saved)


def terms_of(res: Any) -> Optional[Dict[str, Optional[float]]]:
    """The measured per-term values of one scored pair, or None if the path does not report them."""
    rec = getattr(res, "scorer_record", None)
    if isinstance(rec, dict) and isinstance(rec.get("terms"), dict):
        return {str(k): (None if v is None else float(v)) for k, v in rec["terms"].items()}
    rec = getattr(res, "record", None)
    if isinstance(rec, dict) and isinstance(rec.get("terms"), dict):
        return {str(k): (None if v is None else float(v)) for k, v in rec["terms"].items()}
    return None


def score_deployed(qpath: str, rpath: str) -> float:
    """The parity target: `pair_score_job`'s number, reproduced in this process."""
    return score_pair(qpath, rpath, objective="pooled_dice", dense=False, evidence=True,
                      weight=shipped_weight(), joined=True)["score"]
