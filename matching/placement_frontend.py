"""The front end the shipped system is measured under -- one place, in core (Mission 24).

Everything the shipped recogniser needs to turn an image into a *place record* lives here:

    apply_recipe()   set the front-end switches the record was built with
    load_image()     uint8 RGB
    cell()           (image, graph, side), memoised per process
    place_record()   the per-image record the door and the matcher read: one row per payload
                     place (content key, frozen configuration row + mask, frame) plus the
                     STANDARDISED per-place descriptors the deployed prefilter scores with

Why this file exists.  Until Mission 24 these three hundred lines were spread over
``Topology/placement_m20_eth80.py`` (the recipe and ``_cell``) and ``Topology/placement_m23_eth80.py``
(``image_job``), so the working system could only be run by experiment scripts.  A core package
may not import from ``Topology/``, so the code moved; the harnesses keep their own copies and a
test asserts the two recipes are IDENTICAL, which is what makes the moved copy trustworthy rather
than merely similar.

The recipe is not a set of knobs to tune here: it is the graph cache's identity.  ``RECIPE`` below
is the Mission-16/M20 recipe (the one the M19 matcher record was measured under), and it is folded
into the cache key through the front-end switch digest, so a record can never be served from
graphs built under a different recipe.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

#: The front end every shipped number is measured under (the M16 recipe, which is what the M19
#: record used).  Identical, key for key, to ``Topology.placement_m20_eth80.RECIPE``.
RECIPE: Dict[str, Any] = dict(FE_KEYPOINTS=True, FE_PLACE_LAYER=True, FE_SUBPIXEL_PEAK_POS=True,
                              FE_SUBPIXEL_GABOR_ANCHOR=True, PLACEMENT_FRAME_KEYPOINT=True,
                              # [M57 / B3.5] the place frame is read at the keypoint's own
                              # detection scale (see parameters/_text.py for the measurement).
                              PLACEMENT_FRAME_KEYPOINT_SIGMA="matched",
                              PLACEMENT_FRAME_FALLBACK="none", PLACEMENT_M15_PLACES=True,
                              KP_GRADED_SIMILARITY=True)

#: Switches the recipe implies but which are not front-end switches proper.
RECIPE_EXTRA: Dict[str, Any] = dict(KP_GRADED_POPULATION=True)

#: The keypoint class registration the payload lives under.
RECIPE_KEYPOINT_CLASS = "wide"

#: The deployed matcher's flags, exactly as ``placement_m22_eth80.pair_score_job`` sets them.
#: ``weight`` is read from the M19 bundle at call time (``matching/placement_score_params.json``).
MATCHER_FLAGS: Dict[str, Any] = dict(PLACEMENT_MATCHER_ENABLED=True,
                                     PLACEMENT_SCORE_EVIDENCE=True,
                                     PLACEMENT_MATCHER_STRICT=True)


def apply_recipe() -> None:
    """Set the front-end switches.  Idempotent; cheap; must precede any graph build.

    [M57 / PART C] It also RECORDS that the recipe has been applied, because `cell()` must not
    apply it a second time behind a caller's back -- see `_recipe_once`.
    """
    global _RECIPE_COOKED
    _RECIPE_COOKED = True
    import parameters as P
    for k, v in RECIPE.items():
        setattr(P, k, v)
    for k, v in RECIPE_EXTRA.items():
        setattr(P, k, v)
    from core import keypoint_classes as KPC
    KPC.unregister()
    KPC.register(RECIPE_KEYPOINT_CLASS)
    KPC.register_population()


def load_image(path: str) -> np.ndarray:
    """uint8 RGB, exactly as the harnesses load it."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


#: has the recipe been applied in this process?  See `_recipe_once`.
_RECIPE_COOKED: bool = False


def _recipe_once() -> None:
    """Apply the recipe ONCE per process, before the first graph build.

    [M57 / PART C -- THE HARNESS WAS BLIND BECAUSE OF THIS LINE, MEASURED.]  `cell()` used to call
    `apply_recipe()` on EVERY build.  `RECIPE` contains `PLACEMENT_FRAME_KEYPOINT_SIGMA="matched"`,
    so whatever a harness put on the parameter table was overwritten by the shipped value at the
    moment the graph was built.  Measured on pear/2 000-000: the arms `m57_historical`
    (sigma "largest"), `fix_sigma_matched` and `fix_sigma_finest` all produced the SAME graph,
    the same 389 `DENSE_IN_PLACE` vectors and the same vector digest -- three "rules" that were
    one rule measured three times, which is exactly why a before/after place-term AUC came out
    identical to every digit.

    A cold process still gets the recipe before its first build (that is what the callers rely
    on); a process that has DELIBERATELY set switches afterwards now keeps them, which is the
    contract every harness in `work/topology` states and none of them had.
    """
    if not _RECIPE_COOKED:
        apply_recipe()


#: per-process memo of (image, graph, side) -- see ``Topology.placement_m20_eth80._CELLS`` for the
#: measurement that made it necessary (without it the side cache never hits and a worker grows by
#: hundreds of MB per image).
_CELLS: Dict[str, Tuple[Any, Any, Any]] = {}
_CELLS_MAX = 4


def clear_cells() -> None:
    """Drop the memo AND the matcher's side cache (they are keyed on ``id(graph)``)."""
    from matching import placement_matcher as PM
    _CELLS.clear()
    PM._SIDE_CACHE.clear()


def _dense_flags() -> Tuple[bool, bool]:
    """(field in the record, dense nodes in the graph) as the parameters declare them."""
    from matching import placement_join as PJ
    return (bool(PJ.field_on()), bool(PJ.join_on()))


def cell(path: str, tag: str = "core") -> Tuple[Any, Any, Any]:
    """(image, graph, side) for one image, memoised per process.

    [M36/D1] With `PLACEMENT_DENSE_FIELD` set, the cell also measures the dense
    local-difference field once and keeps it; with `PLACEMENT_DENSE_JOIN` set as
    well, the graph this function returns is the JOINED one.  Both flags default
    to False, and the memo is keyed by the flag state, so a process that runs the
    shipped configuration and then the joined one cannot serve one the other's cell.
    The cached graph object itself is never mutated: the joined graph is a shallow
    copy, because `placement_cache` hands out one graph object per content hash.
    """
    want = _dense_flags()
    ent = _CELLS.get(path)
    if ent is not None and ent[3] == want:
        return ent[0], ent[1], ent[2]
    from matching import placement_matcher as PM
    from matching import placement_cache as GC
    from matching import placement_join as PJ
    _recipe_once()
    img = load_image(path)
    g = GC.get_or_build(img, tag + "|" + path)
    side = PM.build_side_cached(g, img)
    extra: Dict[str, Any] = {}
    if want[0] or want[1]:
        import perception.local_difference as LD
        f = LD.dense_field(img)
        extra["field"] = f
        if want[1]:
            # the places a dense node may be attached to are the PAYLOAD places: the
            # ones the record carries and the matcher reads, not every place-lens node.
            #: [M39B / item 1] WHO OWNS A DENSE NODE.  The payload names 457 of the 1,607 places
            #: on the audit pair, so "the nearest PAYLOAD place" is a place up to 30 px away that
            #: happened to be written down, not the place the node covers: the median offset is
            #: 10.06 px, against 3.73 px when the whole place population is the lattice.  The
            #: payload is the sparse RELATION set; the place population is the spatial one.
            import parameters as P
            pay_places = sorted({int(k[0]) for k in side.payload}
                                | {int(k[1]) for k in side.payload})
            if str(getattr(P, "PLACEMENT_DENSE_OWNER_PLACES", "all")).lower() != "payload":
                pay_places = None
            # the matcher side's own SOURCE_FRAME_PLACEMENT payload goes INTO the graph,
            # unchanged: same vectors, same frames, same endpoints (Build 4 / C2).
            sub, stats = PJ.join(g.subgraph, img, g.sigs, field_=f, places=pay_places,
                                 place_payload=side.payload)
            import copy as _copy
            g2 = _copy.copy(g)
            try:
                g2.subgraph = sub
            except Exception:             # pragma: no cover
                pass
            if getattr(sub, "sigs", None):
                sigs = dict(g.sigs)
                sigs.update(sub.sigs)
                try:
                    g2.sigs = sigs
                except Exception:         # pragma: no cover
                    pass
            g = g2
            extra["join"] = stats
    # [M43 / 2a] THE NO-POPULATION CLASSES LEAVE THE VIEW-GRAPH, behind a flag that is OFF by
    # default (the code stays: the classes are still built, then dropped here).  A node whose
    # signature carries no registered population cannot be ranked by the content kernel that ranks
    # every other node, so its presence is a population of one -- it can only be matched by the
    # signature fallback.  The list is a parameter, not a code change, so the item is measurable
    # with and without each class.
    import parameters as _PP
    _drop = tuple(getattr(_PP, "VIEWGRAPH_DROP_CLASSES", ()) or ())
    if _drop:
        g = _drop_classes(g, _drop)
        extra["dropped"] = list(_drop)
    ent = (img, g, side, want, extra)
    if len(_CELLS) >= _CELLS_MAX:
        clear_cells()
    _CELLS[path] = ent
    return img, g, side


def _drop_classes(g: Any, drop: Sequence[str]) -> Any:
    """[M43 / 2a] The same graph, with the nodes of the named classes taken out."""
    import copy as _copy
    want = {str(x) for x in drop}
    sigs = dict(getattr(g, "sigs", {}) or {})
    keep = {int(u) for u, s in sigs.items() if str(s[0]) not in want}
    sub = _copy.copy(g.subgraph)
    sub.nodes = frozenset(n for n in g.subgraph.nodes if int(n) in keep)
    sub.edges = frozenset((int(x), int(y), t) for x, y, t in g.subgraph.edges
                          if int(x) in keep and int(y) in keep)
    try:
        sub.edge_params = {(int(x), int(y), t): v
                           for (x, y, t), v in getattr(g.subgraph, "edge_params", {}).items()
                           if int(x) in keep and int(y) in keep}
    except Exception:                      # pragma: no cover
        pass
    try:
        sub.anchor_of_node = {int(u): v for u, v in getattr(g.subgraph, "anchor_of_node", {}).items()
                              if int(u) in keep}
    except Exception:                      # pragma: no cover
        pass
    g2 = _copy.copy(g)
    g2.subgraph = sub
    g2.sigs = {u: s for u, s in sigs.items() if u in keep}
    return g2


def cell_extra(path: str, tag: str = "core") -> Dict[str, Any]:
    """The dense field / join stats of a cell (empty when the flags are off)."""
    cell(path, tag)
    ent = _CELLS.get(path)
    return dict(ent[4]) if ent is not None and len(ent) > 4 else {}


def place_record(path: str, tag: str = "core",
                 content: Optional[str] = None) -> Dict[str, Any]:
    """One image -> the record every later stage reads.

    The body is ``Topology.placement_m23_eth80.image_job`` moved verbatim: same drops, same
    order of checks, same fields.  ``places`` is what the door indexes (content key + the frozen
    configuration row and its mask + the frame), ``std_all`` is every standardised descriptor
    channel the deployed prefilter differences (``D``, ``C``, ``S``, their mask and the node ids).
    Both come from ONE graph build, which is why this is one function and not two.
    """
    import time
    from matching import placement_prefilter as PF
    from matching import placement_edges as PE
    t0 = time.time()
    img, g, side = cell(path, tag)
    params = PF.load_params()
    # [M36/D1] PATTERN nodes only: `n_all_nodes` is the shipped count of the cell's own
    # nodes and stays byte-identical with the dense layer on or off.  Dense ids start at
    # `DENSE_ID_BASE`, so the filter is exact rather than a guess.
    from matching.placement_join import DENSE_ID_BASE as _DENSE_ID_BASE
    all_nodes = sorted(int(n) for n in g.subgraph.nodes if int(n) < int(_DENSE_ID_BASE))
    pay = sorted({int(k[0]) for k in side.payload} | {int(k[1]) for k in side.payload})
    bag_all = PF.bag_v2(side, all_nodes, params["K"])
    std_all = PF.standardize(bag_all, params)
    raw = PF.bag_v2(side, pay, params["K"])
    std = PF.standardize(raw, params)
    frames, _sig = PE.node_frames_keypoint(g.subgraph, img)
    sub = g.subgraph
    rows: List[Dict[str, Any]] = []
    dropped = {"no_sig": 0, "no_config": 0, "no_position": 0, "no_scale": 0}
    for r, n in enumerate(raw["ids"]):
        s = g.sigs.get(n)
        if s is None:
            dropped["no_sig"] += 1
            continue
        if float(std["M"][r].sum()) < 2:
            dropped["no_config"] += 1
            continue
        anchor = sub.anchor_of_node.get(n) if hasattr(sub, "anchor_of_node") else None
        if anchor is None:
            dropped["no_position"] += 1
            continue
        sp = side.spacing_by_node.get(n)
        if sp is None or not np.isfinite(sp) or sp <= 0:
            dropped["no_scale"] += 1
            continue
        lens, sig = s
        rows.append({"n": int(n), "lens": str(lens),
                     "key": (str(lens), tuple(float(x) for x in
                                              (getattr(sig, "quantized", ()) or ()))),
                     "Dz": [float(x) for x in std["D"][r]],
                     "Mz": [float(x) for x in std["M"][r]],
                     "x": float(anchor[0]), "y": float(anchor[1]), "s": float(sp),
                     "theta": (None if n not in frames else float(frames[n]))})
    rec: Dict[str, Any] = {"path": path, "places": rows, "dropped": dropped,
            "n_payload": len(pay), "n_all_nodes": len(all_nodes),
            # every channel `standardize` produces: `score_bags_v2` differences D, C and S
            "std_all": {k: np.asarray(std_all[k], dtype=np.float32)
                        for k in ("D", "C", "S", "M")}
            | {"ids": np.asarray(std_all["ids"], dtype=np.int64)},
            "sec": time.time() - t0}
    if content and content != "keypoint":
        # M28 item 6: the place's content beyond the keypoint signature, at the place's own
        # scale, behind the bundle value `content.kind`.  Default builds are untouched.
        from matching import placement_content as PC
        PC.attach(rec, img, content)
    # [M36/D1] THE DENSE LAYER IN THE RECORD.  `rec["dense"]` holds one row per dense
    # node -- its graph id, the place that OWNS it, its position, its support, its
    # activity and its seven registered slots -- so a records-only read sees the dense
    # content without a field being rebuilt.  Absent unless `PLACEMENT_DENSE_FIELD` is
    # set, so every shipped record keeps exactly its shipped shape.
    from matching import placement_join as PJ
    if PJ.field_on():
        f = cell_extra(path, tag).get("field")
        if f is not None:
            keep = {int(r["n"]) for r in rows}
            rec["dense"] = PJ.dense_rows(f, g.subgraph, keep=keep, image=img)
            rec["dense_owner_dropped"] = int(sum(1 for r in rec["dense"] if r["place"] < 0))
            rec["dense_census"] = PJ.census(g.subgraph, g.sigs) if PJ.join_on() else None
            rec["join"] = cell_extra(path, tag).get("join")
    return rec


def matcher_flags(weight: float) -> Dict[str, Any]:
    """The exact flag set the shipped pair score runs under (M22 ``pair_score_job``)."""
    out = dict(MATCHER_FLAGS)
    out["PLACEMENT_SCORE_WEIGHT"] = float(weight)
    return out


def pair_details(qpath: str, rpath: str, weight: Optional[float] = None) -> Any:
    """Return the shipped matcher's complete result for one (query, gallery) pair.

    The same graph views, matcher flags, and scoring path as ``pair_score`` are used. In
    particular ``score_shipped`` is the actual retrieval score and ``scorer_record`` contains
    the node-query, node-stored, edge, and place terms when the calibrated objective is active.
    Matcher flags are restored even if building or scoring the pair raises.
    """
    import parameters as P
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight
    w = shipped_weight() if weight is None else float(weight)
    # the ORDER matters: images and graphs first (the recipe is applied by `cell`), THEN the
    # matcher flags, exactly as `pair_score_job` does it. Building a cell under a differently
    # flagged `parameters` is not the configuration the record was measured in.
    q_img, q, _sq = cell(qpath, "corepair")
    r_img, r, _sr = cell(rpath, "corepair")
    flags = matcher_flags(w)
    old = {k: getattr(P, k) for k in flags}
    try:
        for k, v in flags.items():
            setattr(P, k, v)
        # The door aligns the places-only view. The joined graphs are passed alongside it so the
        # calibrated objective can score each matched place on its own dense content.
        from matching import placement_join as _PJ
        wiring = None
        _want_places = str(getattr(P, "MATCH_OBJECTIVE", "pooled_dice")) == "chance_corrected"
        if bool(getattr(P, "PLACEMENT_DOOR_DENSE_WIRING", False)) or _want_places:
            qj = getattr(_PJ.places_only(q.subgraph), "pre_join", None) or q.subgraph
            rj = getattr(_PJ.places_only(r.subgraph), "pre_join", None) or r.subgraph
            if _want_places and _PJ.field_on() and _PJ.join_on():
                # Report an empty place term as unmeasured; do not silently replace it with the
                # retired global wiring score.
                wiring = (qj, rj)
            elif _PJ.dense_relations(qj) and _PJ.dense_relations(rj):
                wiring = (qj, rj)
        return joint_mcs(_PJ.places_only(q.subgraph), _PJ.places_only(r.subgraph),
                         q.sigs, r.sigs, placement_images=(q_img, r_img), dense_wiring=wiring)
    finally:
        for k, v in old.items():
            setattr(P, k, v)


def pair_score(qpath: str, rpath: str, weight: Optional[float] = None) -> float:
    """The shipped retrieval score for one (query, gallery) pair."""
    return float(pair_details(qpath, rpath, weight=weight).score_shipped)
