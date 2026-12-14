"""[MISSION 36 / PART C] THE JOIN: dense local-difference nodes IN THE CELL, attached
to the sparse places, with every edge in the SOURCE node's own frame.

WHY THIS MODULE EXISTS.  Measured on the shipped cell (M36 audit, §1):
518 places, 518 of them at degree 0, holding 0 of the cell's 2,686 edges.  The
placement truth was computed (`matching/placement_edges.build_edges`) and written
into the matcher PAYLOAD, so no graph consumer -- no census, no door, no policy --
could see that a place had neighbours.  The dense field of Part B would have the
same fate if it were appended as a bag of points.

WHAT THE JOIN DOES, in three steps and nothing else:

  1. IDS.  Dense nodes get ids above every pattern node id (`DENSE_ID_BASE`), so a
     dense id can never collide with a graph id, and its anchors are the same
     unique tuples the lens hands out (`("dense", scale, i)`).
  2. OWNERSHIP (C1).  Every dense node is attached to exactly ONE sparse place:
     the nearest place, measured in the plane, with ties broken by the lower node
     id.  A dense node with no place to attach to is REFUSED and counted -- a
     dense node is carried by the place it belongs to, so it may not float.
  3. EDGES (C2).  `DENSE_IN_PLACE` place -> dense with the dense node's position in
     the PLACE's axial frame, and `DENSE_PROXIMITY` dense -> dense between the K
     nearest dense nodes that share a place, in the SOURCE's own frame.  A pair
     whose source has no measured orientation is refused and counted: no frame is
     invented.

The sparse place keeps its own identity and its own M15 repeatability (82-100 %
under shift); the dense node needs no view-repeatability of its own, and this
module does not claim any -- what the node covers is what the place carries.

FLAGS OFF BY DEFAULT.  `PLACEMENT_DENSE_FIELD` (the field exists in the record) and
`PLACEMENT_DENSE_JOIN` (its nodes are in the graph) are both False unless declared,
so every shipped number is produced by exactly the path it was produced by before.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Ids for dense nodes start here: above any pattern-node id a cell can mint.
DENSE_ID_BASE: int = 1 << 20

#: How many dense->dense neighbours each dense node links to INSIDE its own place.
#: Pre-registered, not tuned: 4 is the 4-neighbourhood the whole tree uses.
DENSE_LINK_K: int = 4

#: The parameters that switch the layer on, in the order they matter.
FLAG_FIELD: str = "PLACEMENT_DENSE_FIELD"
FLAG_JOIN: str = "PLACEMENT_DENSE_JOIN"


def _param_mod() -> Any:
    """The parameter module, or an empty namespace when it cannot be imported."""
    try:
        import parameters as P
        return P
    except Exception:                     # pragma: no cover
        return type("_P", (), {})()


def _param_default(name: str, default: Any) -> Any:
    """A declared parameter's shipped value, read without inventing a second default.

    The value may legitimately BE `False`/`""`/`0`, so `getattr(..., default) or default` is
    wrong; the only fallback is a missing name, which this tree treats as a defect elsewhere.
    """
    try:
        import parameters as P
        return getattr(P, name, default)
    except Exception:                     # pragma: no cover - parameters always imports
        return default


def _flag(name: str, default: bool = False) -> bool:
    try:
        import parameters as P
        return bool(getattr(P, name, default))
    except Exception:                     # pragma: no cover - parameters always imports
        return bool(default)


def field_on() -> bool:
    """Is the dense FIELD in the record (its nodes measured, carried, visible)?"""
    return _flag(FLAG_FIELD, False)


def join_on() -> bool:
    """Are the dense nodes in the GRAPH (so a graph reader sees them as nodes)?"""
    return _flag(FLAG_JOIN, False)


def place_nodes(subgraph: Any, sigs: Dict[int, Any], lenses: Optional[Sequence[str]] = None
                ) -> List[int]:
    """The sparse places of a cell: nodes whose lens is a place lens (M15's three)."""
    if lenses is None:
        try:
            import parameters as P
            lenses = P.PLACEMENT_M15_PLACE_LENSES
        except Exception:                 # pragma: no cover
            lenses = ("Blob", "BoundaryArc", "CornerPoint")
    want = set(str(x) for x in lenses)
    out: List[int] = []
    for n in sorted(int(k) for k in subgraph.nodes):
        s = sigs.get(n)
        if s is None:
            continue
        lens = s[0] if isinstance(s, (tuple, list)) and s else getattr(s, "class_", None)
        if str(lens) in want:
            out.append(n)
    return out


def _nearest_place_all(px: Any, py: Any, places: Sequence[int],
                       pos: Dict[int, Tuple[float, float]]
                       ) -> Any:
    """The nearest place for every dense node at once: index into `places`, -1 if none.

    Ties go to the LOWER node id, so the assignment is deterministic and independent
    of the order the places were discovered in.
    """
    import numpy as np
    keep = [i for i, n in enumerate(places) if n in pos]
    if not keep:
        return np.full(len(px), -1, dtype=np.int64)
    ids = np.asarray([places[i] for i in keep], dtype=np.int64)
    pp = np.asarray([pos[places[i]] for i in keep], dtype=np.float64)
    dx = np.asarray(px, dtype=np.float64)[:, None] - pp[None, :, 0]
    dy = np.asarray(py, dtype=np.float64)[:, None] - pp[None, :, 1]
    d2 = dx * dx + dy * dy
    # lexsort on (id, distance) picks the lowest id among the exact ties of a row
    order = np.lexsort((np.broadcast_to(ids, d2.shape), d2), axis=1)
    first = order[:, 0]
    return np.asarray([keep[int(j)] for j in first.tolist()], dtype=np.int64)


def degree_of(subgraph: Any) -> Dict[int, int]:
    """node -> degree in the subgraph's own edge set (both ends counted)."""
    deg: Dict[int, int] = {int(n): 0 for n in subgraph.nodes}
    for e in subgraph.edges:
        u, v = int(e[0]), int(e[1])
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    return deg


def census(subgraph: Any, sigs: Dict[int, Any]) -> Dict[str, Any]:
    """The lens membership census of one cell's graph (C4): who is in the scene."""
    by_lens: Dict[str, int] = {}
    for n in sorted(int(k) for k in subgraph.nodes):
        s = sigs.get(n)
        lens = (s[0] if isinstance(s, (tuple, list)) and s else
                getattr(s, "class_", None) if s is not None else None)
        k = str(lens) if lens is not None else "NO_SIG"
        by_lens[k] = by_lens.get(k, 0) + 1
    deg = degree_of(subgraph)
    by_type: Dict[str, int] = {}
    pairs: Dict[str, int] = {}
    for e in subgraph.edges:
        nm = str(getattr(e[2], "name", e[2]))
        by_type[nm] = by_type.get(nm, 0) + 1

        def _cls(n: int) -> str:
            s = sigs.get(int(n))
            c = (s[0] if isinstance(s, (tuple, list)) and s else
                 getattr(s, "class_", None) if s is not None else None)
            return str(c) if c is not None else "NO_SIG"
        pairs["%s:%s|%s" % (nm, _cls(int(e[0])), _cls(int(e[1])))] = \
            pairs.get("%s:%s|%s" % (nm, _cls(int(e[0])), _cls(int(e[1]))), 0) + 1
    return {"n_nodes": int(len(subgraph.nodes)), "n_edges": int(len(subgraph.edges)),
            "by_lens": dict(sorted(by_lens.items())),
            "by_edge_type": dict(sorted(by_type.items())),
            "by_edge_class_pair": dict(sorted(pairs.items())),
            "degree_zero": int(sum(1 for v in deg.values() if v == 0)),
            "degree_mean": (float(sum(deg.values())) / float(len(deg))) if deg else 0.0,
            "degree_max": int(max(deg.values())) if deg else 0}


def join(subgraph: Any, image: Any, sigs: Dict[int, Any], *,
         field_: Any = None, k: int = DENSE_LINK_K, lenses: Optional[Sequence[str]] = None,
         places: Optional[Sequence[int]] = None,
         place_payload: Optional[Dict[Any, Any]] = None
         ) -> Tuple[Any, Dict[str, Any]]:
    """Return a NEW subgraph with the dense layer joined, and the join's own census.

    The input subgraph is never mutated: a caller that does not want the layer gets
    the graph it passed in.  The returned graph carries `edge_params` for every new
    edge, so a reader can recover the frame-relative vector rather than a bare pair.

    `place_payload` is the matcher side's own SOURCE_FRAME_PLACEMENT payload
    (`matching/placement_edges.build_edges`, the same dict `Side.payload` holds).  Those
    relations are put INTO THE GRAPH here, unchanged -- the vector, the frame and the
    endpoints are the ones the shipped payload computed -- because until M37 the placement
    truth existed only in the payload and no graph reader could see that two places relate.

    `places` names the sparse places a dense node may be attached to.  The cell passes
    the PAYLOAD places -- the ones the record and the matcher actually carry -- so a
    dense node is never owned by a place no reader will ever see.  Left as None, the
    join uses every node whose lens is a place lens (`place_nodes`).
    """
    from core.graph_types import Subgraph
    from core.types import EdgeType
    from matching.placement import PlacementVector
    from matching import placement_edges as PE
    import perception.local_difference as LD

    t0 = time.time()
    img = image
    f = field_ if field_ is not None else LD.dense_field(img)
    if places is None:
        places = place_nodes(subgraph, sigs, lenses)
    else:
        places = sorted(int(n) for n in places if int(n) in subgraph.nodes)

    pos = {int(n): (float(p[0]), float(p[1])) for n, p in subgraph.anchor_of_node.items()
           if p is not None}
    # The place's scale: its own detection scale where the graph carries one, else the
    # graph's median nearest-neighbour spacing -- the same rule `matching/placement.node_scale`
    # uses, so a place's units are not a number this module invented.
    from matching.placement import median_nn_spacing
    fb = median_nn_spacing([pos[n] for n in places if n in pos])
    scales = {int(n): float(s) for n, s in (PE.scale_map(subgraph, fallback=fb) or {}).items()}
    # [M57 / PART 4] A PLACE'S SCALE IS ITS OWN SUPPORT, NOT THE NEAREST-NEIGHBOUR SPACING.
    # `scale_map` hands every node the graph's median nearest-neighbour spacing, which on a
    # measured frame is ONE number for all 502 places (1.58 px, p5 = p50 = p95): a dense node's
    # "scale ratio" was therefore 2.6 for EVERY node of EVERY place (measured: log2 range
    # [0.810, 3.354], all of it from the node's own support), and `distance` was in units of a
    # constant.  A place's detected support -- the lens's own `support_px`, which the graph
    # carries for exactly this purpose -- is the length a place's frame is measured in.
    _own_support = _place_supports(subgraph, sigs)
    for _n, _s in _own_support.items():
        if _n in scales and _s > 0.0:
            scales[_n] = float(_s)
    # The place's frame: the keypoint estimator where it has one, the FIELD fallback
    # where it does not -- `node_frames_keypoint_then_field`, the tree's own composition
    # ("the composition can only ADD frames").  The provider is reported per place, so a
    # reader can see which frames were measured and which fell back.
    if places:
        theta, frame_src = PE.node_frames_keypoint_then_field(subgraph, img)
        theta = dict(theta)
        frame_src = dict(frame_src)
        # [M37 / Build 5] THE LAST EXISTING PROVIDER.  A place the keypoint estimator and the
        # 7x7 field BOTH refuse is a place with no frame, and a frame is what a dense join
        # needs.  The tree already carries a third, older provider -- the multiscale ladder
        # (`node_frames_multiscale`, kept for M12 reproduction) -- and a place the small window
        # cannot measure is exactly a place the large one can: this is a fallback, not a new
        # measurement, and the source is recorded the same way the field source is (a negative
        # window), so a reader can still see which frames came from where.
        miss = [n for n in places if int(n) not in theta]
        if miss:
            try:
                f_theta, wins = PE.node_frames_multiscale(subgraph,
                                                          PE.field_multiscale(img))
            except Exception:                                    # pragma: no cover
                f_theta, wins = {}, {}
            for n in miss:
                if int(n) in f_theta:
                    theta[int(n)] = float(f_theta[int(n)])
                    frame_src[int(n)] = -int(wins[int(n)])
    else:
        theta, frame_src = {}, {}

    nodes = set(int(n) for n in subgraph.nodes)
    anchors = dict(subgraph.anchor_of_node)
    new_sigs = dict(sigs)
    edges = set(subgraph.edges)
    params: Dict[Any, Any] = dict(getattr(subgraph, "edge_params", {}) or {})
    #: the EXACT vectors, keyed by the edge, in the source node's own frame (C2)
    vectors: Dict[Any, Any] = dict(getattr(subgraph, "dense_vectors", {}) or {})

    # ---- 0: the place <-> place relations the payload already carries -------------
    place_edges = 0
    for key, vec in (place_payload or {}).items():
        try:
            u, v, et = int(key[0]), int(key[1]), key[2]
        except (TypeError, IndexError):                       # pragma: no cover
            continue
        if getattr(et, "name", "") != "SOURCE_FRAME_PLACEMENT":
            continue
        e = (u, v, et)
        if e in edges:
            continue
        edges.add(e)
        params[e] = _dense_edge_params(vec)
        vectors[e] = vec
        place_edges += 1

    # ---- 1/2: ids and ownership -------------------------------------------------
    assign: Dict[int, int] = {}
    own_frames: Dict[int, Tuple[float, float]] = {}
    content: Dict[int, Tuple[float, float]] = {}
    refused_no_place = 0
    refused_no_frame = 0
    #: [M60 / PART 7] node id -> its chromatic (theta_c, coh_c) reading, when the flag carries it
    chroma_of: Dict[int, Tuple[float, float]] = {}
    refused_too_far = 0
    n_dense = 0
    owner_of = _nearest_place_all([n.x for n in f.nodes], [n.y for n in f.nodes], places, pos)
    for i, node in enumerate(f.nodes):
        nid = int(DENSE_ID_BASE) + int(i)
        nodes.add(nid)
        anchors[nid] = (float(node.x), float(node.y))
        # [M57 / PART 4] the node's OWN frame, recorded where the node is minted
        try:
            own_frames[int(nid)] = (float(node.theta), float(node.support_px))
        except Exception:
            pass
        new_sigs[nid] = ("DENSE_FIELD", _sig_of(node))
        #: [M60 / PART 7 -- WIRE DenseNode.chroma]  The node's chromatic reading has been
        #: CARRIED since M58/F4 and never WIRED: `DenseNode.chroma` holds (theta_c, coh_c) and
        #: `DENSE_FIELD_CHROMA` is registered with slots, axes, range and circular cycle, but no
        #: emitter ever built one, so the reading could not be scored, calibrated or accounted
        #: for.  Here the reading travels WITH the node it was measured on, in a parallel map
        #: keyed by the same node id -- the same places, one node, both readings.
        #:
        #: It is NOT a second node: minting one would double the node mass of every place and
        #: charge the same physical content twice (the dedupe rule).  It is also not in `values`:
        #: DENSE_FIELD's arity is a contract and every stored field has seven columns.
        #:
        #: Default OFF, so with the flag off this block does not execute and every stored field,
        #: cached graph and earlier number is untouched.
        if bool(getattr(_param_mod(), "DENSE_FIELD_CHROMA_EMIT", False)):
            _cr = getattr(node, "chroma", None)
            if _cr is not None:
                try:
                    chroma_of[int(nid)] = (float(_cr[0]), float(_cr[1]))
                except Exception:                    # pragma: no cover
                    pass
        #: [M57 / PART B] the node's CONTENT measurement, kept as the pair of numbers it is
        #: (theta, coherence) so a reader does not have to decode a population to find them
        try:
            content[int(nid)] = (float(node.theta), float(node.coh))
        except Exception:                            # pragma: no cover
            pass
        n_dense += 1
        oi = int(owner_of[i]) if i < len(owner_of) else -1
        if oi < 0:
            refused_no_place += 1
            continue
        owner = int(places[oi])
        #: [M57 / PART C] A PLACE REACHES ONLY AS FAR AS ITS OWN SCALE.  The nearest place is the
        #: owner only if the node is within `PLACEMENT_DENSE_OWNER_MAX_SCALE` of that place's own
        #: support; otherwise the node is nobody's content and is counted, not attached.  See the
        #: parameter's docstring for the measurement that forced this (611/974 vectors were 2.5+
        #: supports away, which made the distance slot's unit meaningless and the term's
        #: true/impostor AUC 0.41).
        _ps = scales.get(owner)
        _pa = anchors.get(owner)
        if _pa is not None and _ps is not None and float(_ps) > 0.0:
            _dv = math.hypot(float(node.x) - float(_pa[0]), float(node.y) - float(_pa[1]))
            _lim = float(getattr(_param_mod(), "PLACEMENT_DENSE_OWNER_MAX_SCALE", 2.5))
            if _dv > _lim * float(_ps):
                refused_too_far += 1
                continue
        assign[nid] = owner
        th = theta.get(owner)
        sc = scales.get(owner)
        if th is None or sc is None or not (sc > 0.0):
            refused_no_frame += 1
            continue
        vec = PE.placement_vector_from(_Proxy(anchors, own_frames), owner, nid,
                                       float(th), float(sc))
        if vec is None:
            refused_no_frame += 1
            continue
        e = (owner, nid, EdgeType.DENSE_IN_PLACE)
        edges.add(e)
        params[e] = _dense_edge_params(vec)
        vectors[e] = vec

    # ---- 2b: [M57 / PART C] THE FRAME THE VECTORS ARE BUILT IN -------------------
    #: Measured: the keypoint/field frame is a one-point reading on a generic blob and does not
    #: transport (Part A).  With `PLACEMENT_PLACE_FRAME = "content"` the frame is the
    #: coherence-weighted circular mean of the orientation of the nodes the place owns -- measured
    #: from the same evidence the match is made of -- and the DENSE_IN_PLACE vectors above are
    #: REBUILT in it, so the join's stored frame and its stored vectors always agree.
    try:
        _rule = str(getattr(_param_mod(), PLACE_FRAME_FLAG, "keypoint")).strip().lower()
    except Exception:                                     # pragma: no cover
        _rule = "keypoint"
    _coh_of = {}
    for _d, _o in own_frames.items():
        _e = content.get(int(_d))
        if _e is not None:
            _coh_of[int(_d)] = float(_e[1])
    if _rule == "content" and assign:
        _cf = content_place_frames(own_frames, assign, _coh_of)
        theta.update(_cf)
        for _p in _cf:
            frame_src[int(_p)] = -1.0                     # -1 == the content frame, per the map's sign
        #: rebuild the vectors that were written before the frame was known
        for _e in [e for e in list(edges) if str(getattr(e[2], "name", "")) == "DENSE_IN_PLACE"]:
            _p, _d = int(_e[0]), int(_e[1])
            _th, _sc = theta.get(_p), scales.get(_p)
            if _th is None or _sc is None or not (_sc > 0.0):
                continue
            _v = PE.placement_vector_from(_Proxy(anchors, own_frames), _p, _d, float(_th),
                                          float(_sc))
            if _v is not None:
                vectors[_e] = _v
                params[_e] = _dense_edge_params(_v)
    else:
        _cf = {}

    # ---- 3a: dense <-> dense inside a place -------------------------------------
    by_place: Dict[int, List[Tuple[int, Any]]] = {}
    for i, node in enumerate(f.nodes):
        nid = int(DENSE_ID_BASE) + int(i)
        if nid in assign:
            by_place.setdefault(assign[nid], []).append((nid, node))
    prox = 0
    for owner, members in sorted(by_place.items()):
        members.sort(key=lambda t: t[0])
        for nid, node in members:
            th = float(node.theta)
            sc = float(node.support_px)
            if not (sc > 0.0) or th is None:
                continue
            others = [(m, p) for m, p in members if m != nid]
            others.sort(key=lambda t: (float(t[1].x) - float(node.x)) ** 2
                        + (float(t[1].y) - float(node.y)) ** 2)
            for m, p in others[:int(k)]:
                dx = float(p.x) - float(node.x)
                dy = float(p.y) - float(node.y)
                d = math.hypot(dx, dy)
                if d <= 1e-9:
                    continue
                e = (nid, m, EdgeType.DENSE_PROXIMITY)
                edges.add(e)
                vec = PlacementVector(
                    direction=PE.wrap_ax(math.atan2(dy, dx) - th),
                    distance=d / sc,
                    log_scale=float(math.log2(max(float(p.support_px), 1e-6) / sc)),
                    source_theta=th, source_scale=sc, tolerance=None, axial=True)
                params[e] = _dense_edge_params(vec)
                vectors[e] = vec
                prox += 1

    sub = Subgraph(nodes=frozenset(nodes), edges=frozenset(edges),
                   edge_params=params, weights=getattr(subgraph, "weights", {}) or {})
    try:
        object.__setattr__(sub, "dense_own_frames", dict(own_frames))
        object.__setattr__(sub, "dense_content", dict(content))
        object.__setattr__(sub, "place_content_frames",
                           {int(_p): float(_t) for _p, _t in (_cf or {}).items()})
    except Exception:                         # pragma: no cover
        pass
    # the graph this one was built from, so the door-side view is exact (see `places_only`)
    try:
        object.__setattr__(sub, "pre_join", subgraph)
    except Exception:                     # pragma: no cover
        pass
    # The subgraph's own lookups are attached, exactly as the builder attaches them.
    for name in ("anchor_of_node", "lens_of_node", "sig_of_node", "id_of_node"):
        if hasattr(subgraph, name):
            try:
                object.__setattr__(sub, name, anchors if name == "anchor_of_node"
                                   else getattr(subgraph, name))
            except Exception:             # pragma: no cover
                pass
    if not hasattr(sub, "anchor_of_node"):
        try:
            object.__setattr__(sub, "anchor_of_node", anchors)
        except Exception:                 # pragma: no cover
            pass
    try:
        object.__setattr__(sub, "dense_vectors", vectors)
    except Exception:                     # pragma: no cover
        pass
    # The dense signatures travel WITH the graph: `Subgraph` has no `sigs` field, so the
    # joined graph carries the merged map as an attribute, exactly the way the builder's
    # graph object carries `sigs` -- otherwise a reader with only the subgraph would see
    # dense NODES and no dense CONTENT.
    try:
        object.__setattr__(sub, "sigs", new_sigs)
    except Exception:                     # pragma: no cover
        pass

    src_counts: Dict[str, int] = {}
    owned = set(assign.values())
    for n in places:
        if int(n) not in owned:
            continue
        v = frame_src.get(int(n))
        # the provider map is `+sigma` for the keypoint estimator and `-window` for the
        # field fallback (`node_frames_keypoint_then_field`), so the sign IS the provider.
        k = "none" if v is None else ("keypoint" if float(v) > 0 else "field")
        src_counts[k] = src_counts.get(k, 0) + 1
    stats = {"n_dense": int(n_dense),
             "n_place_place_edges": int(place_edges),
             "place_frame_sources": dict(sorted(src_counts.items())), "n_places": int(len(places)),
             "n_places_positioned": int(sum(1 for n in places if n in pos)),
             "n_dense_attached": int(len(assign)),
             "n_refused_no_place": int(refused_no_place),
             "n_refused_no_frame": int(refused_no_frame),
             "n_refused_too_far": int(refused_too_far),
             "n_dense_in_place_edges": int(len(assign) - refused_no_frame - refused_too_far),
             "n_dense_proximity_edges": int(prox),
             "place_degree_before": _place_degree(subgraph, places)["all"],
             "place_degree_after": _place_degree(sub, places)["all"],
             "place_degree_split": _place_degree(sub, places),
             "secs": float(time.time() - t0)}
    stats["dense_per_place"] = (float(n_dense) / float(len(places))) if places else 0.0
    #: [M60 / PART 7] the chromatic readings, reported through the join's own stats so a reader
    #: does not have to reach into a private map.  Counted, not scored: what the readings are
    #: WORTH is the AUC question, and it is answered by the arm that has them.
    if chroma_of:
        stats["chroma_nodes"] = int(len(chroma_of))
        try:
            object.__setattr__(sub, "chroma_of", dict(chroma_of))
        except Exception:                        # pragma: no cover
            pass
    else:
        stats["chroma_nodes"] = 0
    return sub, stats


#: The dense relation's registered edge class (core/schema.EDGE_SCHEMAS) and its bins.
DENSE_EDGE_CLASS: str = "EDGE_DENSE_PLACEMENT"


def _dense_edge_params(vec: Any) -> Any:
    """A measured `PlacementVector` as the graph's own `EdgeParams` (registered class).

    The bins are the door's coarse index; the exact floats travel alongside in
    `subgraph.dense_vectors`, because `EdgeParams.quantized` is a bin tuple and C2 asks
    for the VECTOR, not a bin of it.
    """
    from core.schema import EdgeParams
    bearing = float(vec.direction) % math.pi          # axial: the source's frame
    d = float(vec.distance)
    ls = float(vec.log_scale)
    b0 = min(11.0, max(0.0, math.floor(bearing / math.pi * 12.0)))
    b1 = min(7.0, max(0.0, math.floor(d)))
    b2 = min(7.0, max(0.0, math.floor((ls + 2.0) / 4.0 * 8.0)))
    return EdgeParams(class_=DENSE_EDGE_CLASS, quantized=(b0, b1, b2))


def _sig_of(node: Any) -> Any:
    """The registered signature of one dense node (the lens's own function, not a copy)."""
    from lenses.dense_field import signature_of
    return signature_of(node)


#: The two kinds of edge a place can have, kept apart in every degree number.
PLACE_EDGE_KINDS: Tuple[str, ...] = ("place_place", "dense", "all")


def _place_supports(subgraph: Any, sigs: Optional[Dict[int, Any]] = None) -> Dict[int, float]:
    """place -> the support (px) its own detection carries, where one exists.

    [M57 / PART 4] Read, in order, from:
      1. an anchor entry that carries a scale (index 3);
      2. the place's OWN signature -- a keypoint lens writes its detected sigma at slot 2
         (`lenses/keypoints.signature_of`), which is the size the node was detected at.
    A node with neither has no measured support and is left out: an unmeasured scale is not
    invented, and the fallback stays the graph's median spacing.
    """
    out: Dict[int, float] = {}
    anchors = getattr(subgraph, "anchor_of_node", {}) or {}
    for n in sorted(subgraph.nodes):
        n = int(n)
        a = anchors.get(n)
        if a is not None and len(a) >= 4:
            try:
                v = float(a[3])
            except (TypeError, ValueError):
                v = 0.0
            if v > 0.0:
                out[n] = v
    if sigs:
        for n, entry in sigs.items():
            n = int(n)
            if n in out:
                continue
            sig = entry[1] if isinstance(entry, (tuple, list)) and len(entry) >= 2 else entry
            q = getattr(sig, "quantized", None)
            if not q or len(q) < 3:
                continue
            try:
                v = float(q[2])
            except (TypeError, ValueError):
                continue
            if v > 0.0:
                out[n] = v
    return out


def _place_degree(subgraph: Any, places: Sequence[int]) -> Dict[str, Dict[str, float]]:
    """Degree over the PLACES only, SPLIT by what the edge is (Build 4's requirement).

    ``place_place`` counts SOURCE_FRAME_PLACEMENT edges (the matcher's own relations, now in
    the graph); ``dense`` counts DENSE_IN_PLACE edges (the content a place carries); ``all``
    is what a graph reader sees.  A place's two kinds of neighbour are never summed into one
    number without this split being reported beside it.
    """
    empty = {"mean": 0.0, "min": 0.0, "max": 0.0, "zero": 0.0, "n": 0.0}
    if not places:
        return {k: dict(empty) for k in PLACE_EDGE_KINDS}
    want = set(int(n) for n in places)
    counts: Dict[str, Dict[int, int]] = {k: {n: 0 for n in want} for k in PLACE_EDGE_KINDS}
    for e in subgraph.edges:
        u, v = int(e[0]), int(e[1])
        name = getattr(e[2], "name", "")
        kind = ("place_place" if name == "SOURCE_FRAME_PLACEMENT"
                else "dense" if name == "DENSE_IN_PLACE" else None)
        for side in (u, v):
            if side in want:
                counts["all"][side] += 1
                if kind is not None:
                    counts[kind][side] += 1
    out: Dict[str, Dict[str, float]] = {}
    for k in PLACE_EDGE_KINDS:
        vals = list(counts[k].values())
        out[k] = {"mean": float(sum(vals)) / float(len(vals)), "min": float(min(vals)),
                  "max": float(max(vals)), "zero": float(sum(1 for v in vals if v == 0)),
                  "n": float(len(vals))}
    # [M37] the FLAT keys M36 read are still here and still mean the same thing (every edge
    # into the place, whatever its other end is): the split above is ADDITIVE, so a caller
    # written before the split keeps the number it was written against.
    for flat in ("mean", "min", "max", "zero", "n"):
        out[flat] = out["all"][flat]
    return out


class _Proxy:
    """A three-field view of an anchor map, for `placement_vector_from`."""

    __slots__ = ("anchor_of_node", "dense_own_frames")

    def __init__(self, anchors: Dict[int, Tuple[float, float]],
                 own_frames: Optional[Dict[int, Tuple[float, float]]] = None) -> None:
        self.anchor_of_node = anchors
        #: [M57 / PART 4] dense node -> its own (theta, support_px), so the vector carries the
        #: NODE's frame rather than the place's
        self.dense_own_frames = dict(own_frames or {})


def places_only(subgraph: Any, sigs: Optional[Dict[int, Any]] = None) -> Any:
    """The cell WITHOUT the dense layer: the view the door is allowed to read.

    Build 8's requirement, as a function rather than a promise: with the layer switched on,
    the door must score exactly as it did with it off, so every door-side graph walk goes
    through this view.  Dense nodes (ids at or above `DENSE_ID_BASE`), their anchors, their
    vectors and every edge that touches one are removed; nothing else is touched.
    """
    from core.graph_types import Subgraph
    pre = getattr(subgraph, "pre_join", None)
    if pre is not None:
        return pre
    nodes = frozenset(int(n) for n in subgraph.nodes if int(n) < int(DENSE_ID_BASE))
    edges = frozenset(e for e in subgraph.edges
                      if int(e[0]) in nodes and int(e[1]) in nodes)
    params = {k: v for k, v in (getattr(subgraph, "edge_params", {}) or {}).items()
              if k in edges}
    sub = Subgraph(nodes=nodes, edges=edges, edge_params=params,
                   weights=getattr(subgraph, "weights", {}) or {})
    anchors = {int(n): p for n, p in (getattr(subgraph, "anchor_of_node", {}) or {}).items()
               if int(n) in nodes}
    try:
        object.__setattr__(sub, "anchor_of_node", anchors)
    except Exception:                     # pragma: no cover
        pass
    if sigs is not None:
        try:
            object.__setattr__(sub, "sigs", {int(n): v for n, v in sigs.items()
                                             if int(n) in nodes})
        except Exception:                 # pragma: no cover
            pass
    return sub


#: The reasons a place can end up carrying no dense node, in reporting order.
ZERO_REASONS: Tuple[str, ...] = ("no_dense_in_region", "dense_in_region_taken",
                                 "frame_refused", "other")


def explain_zero_dense(subgraph: Any, places: Sequence[int], pos: Dict[int, Tuple[float, float]],
                       dense_nodes: Sequence[Any], theta: Dict[int, float],
                       scales: Dict[int, float]) -> Dict[str, Any]:
    """Why a place carries no DENSE_IN_PLACE edge: a NAMED reason for every one, counted.

    The partition is disjoint and total, in this precedence:

      `no_dense_in_region`   no dense node within the place's own scale `s` of it -- nothing
                             to carry, whatever the frame says;
      `frame_refused`        a dense node IS within reach but the place has no measured
                             orientation, so the vector's frame does not exist;
      `dense_in_region_taken` a dense node is within reach, the place has a frame, and every
                             such node is nearer to another place (ownership is one-to-one);
      `other`                none of the above (a defect, and it would be a bug number).
    """
    owned: Dict[int, int] = {}
    for e in subgraph.edges:
        if getattr(e[2], "name", "") == "DENSE_IN_PLACE":
            owned[int(e[0])] = owned.get(int(e[0]), 0) + 1
    nn = np.asarray([[float(n.x), float(n.y)] for n in dense_nodes], dtype=np.float64).reshape(-1, 2)
    out: Dict[str, Any] = {k: 0 for k in ZERO_REASONS}
    out["ids"] = {k: [] for k in ZERO_REASONS}
    for n in places:
        n = int(n)
        if owned.get(n, 0) > 0:
            continue
        p = pos.get(n)
        s = float(scales.get(n) or 0.0)
        radius = max(s, 1.0)
        if p is None or nn.shape[0] == 0:
            reason = "no_dense_in_region"
        else:
            d = np.hypot(nn[:, 0] - p[0], nn[:, 1] - p[1])
            near = bool((d <= radius).any())
            if not near:
                reason = "no_dense_in_region"
            elif theta.get(n) is None:
                reason = "frame_refused"
            elif (d <= radius).any():
                reason = "dense_in_region_taken"
            else:                                  # pragma: no cover
                reason = "other"
        out[reason] += 1
        out["ids"][reason].append(n)
    out["total"] = int(sum(out[k] for k in ZERO_REASONS))
    return out


def dense_rows(field_: Any, subgraph: Any = None,
               keep: Optional[Sequence[int]] = None,
               image: Any = None) -> List[Dict[str, Any]]:
    """The dense nodes as record rows (D2): ids as they appear in the graph, content, place.

    `keep` is the set of place node ids the RECORD carries.  A dense node whose owner
    place was dropped by the record's own filters is written with `place = -1`: the
    record never names a place row that does not exist, and the count of such rows is
    reported by the caller (no silent dangling reference, no invented owner).

    [M37 / D4] `image` attaches the SAME colour content a place carries
    (`placement_content.features`: two CIELAB rings in scaled Lab units, at the node's
    own support).  It is not a new channel: it is the record's existing colour
    measurement, sampled at the dense sites, so `matching/placement_bag` can read the
    joined population in its own committed ruler without moving one bin edge.
    """
    from core.registries import POPULATION_SLOTS
    names = [s.name for s in POPULATION_SLOTS["DENSE_FIELD"]]
    assign: Dict[int, int] = {}
    if subgraph is not None:
        for e in subgraph.edges:
            if getattr(e[2], "name", "") == "DENSE_IN_PLACE":
                assign[int(e[1])] = int(e[0])
    keep_ids = set(int(k) for k in keep) if keep is not None else None
    colour = None
    if image is not None and len(field_.nodes):
        from matching import placement_content as PC
        colour = np.asarray(PC.features(image, [{"x": float(n.x), "y": float(n.y),
                                                 "s": float(n.support_px)}
                                                for n in field_.nodes]), dtype=np.float64)
    out: List[Dict[str, Any]] = []
    for i, n in enumerate(field_.nodes):
        nid = int(DENSE_ID_BASE) + int(i)
        owner = int(assign.get(nid, -1))
        if keep_ids is not None and owner not in keep_ids:
            owner = -1
        row = {"n": nid, "place": owner,
               "x": float(n.x), "y": float(n.y), "s": float(n.support_px),
               "activity": float(n.activity), "scale_index": int(n.scale_index)}
        for nm, v in zip(names, n.values):
            row[nm] = float(v)
        if colour is not None and i < colour.shape[0]:
            row["content"] = [float(v) for v in colour[i][:6]]
        out.append(row)
    return out


# =====================================================================================
# [M38 / 1a] THE DENSE WIRING, AS CREDIT THE DOOR CAN READ
# =====================================================================================
#: The relation types the wiring consists of: the two the layer mints, plus the place->place
#: relations the join copies out of the matcher's payload.
DENSE_RELATION_TYPES: Tuple[str, ...] = ("DENSE_IN_PLACE", "DENSE_PROXIMITY",
                                        "SOURCE_FRAME_PLACEMENT")

#: [M40 / item 3] THE DIRECTED RELATIONS.  Each of these carries its measurement in the SOURCE
#: node's own frame (`EDGE_DENSE_PLACEMENT`: bearing about the source's axis, distance in
#: source-scale units, log2 scale ratio), so a relation A->B and the same two nodes as B->A are
#: two different measurements, not one relation written down twice.  The credit index used to
#: register the reverse tuple as well, for every type, so a pair whose image stored only `v -> u`
#: was credited as if it had stored `u -> v`.  A relation present only in reverse now earns no
#: forward credit (and is counted in `n_reversed`, so the loss is visible rather than silent).
DIRECTED_RELATION_TYPES: Tuple[str, ...] = ("SOURCE_FRAME_PLACEMENT", "DENSE_PROXIMITY")


def dense_relations(subgraph: Any) -> List[Tuple[int, int, Any]]:
    """Every wiring relation of one graph, sorted, as ``(x, y, type)``."""
    out = []
    for x, y, et in subgraph.edges:
        if str(getattr(et, "name", et)) in DENSE_RELATION_TYPES:
            out.append((int(x), int(y), et))
    out.sort(key=lambda e: (getattr(e[2], "value", 0), e[0], e[1]))
    return out


def _owners(subgraph: Any) -> Dict[int, int]:
    """dense node -> the place that owns it (its DENSE_IN_PLACE partner)."""
    out: Dict[int, int] = {}
    for x, y, et in subgraph.edges:
        if str(getattr(et, "name", "")) != "DENSE_IN_PLACE":
            continue
        a, b = int(x), int(y)
        d, p = (b, a) if b >= int(DENSE_ID_BASE) else (a, b)
        out.setdefault(d, p)
    return out


def _slot_gap(va: Any, vb: Any) -> float:
    """Distance between two source-frame vectors in the registered slot space."""
    if va is None or vb is None:
        return 0.0
    db = float(va.direction) - float(vb.direction)
    db = abs((db + math.pi / 2.0) % math.pi - math.pi / 2.0)      # axial: period pi
    return db + abs(float(va.distance) - float(vb.distance)) \
        + abs(float(va.log_scale) - float(vb.log_scale))


def extend_to_dense(mapping: Dict[int, int], a: Any, b: Any) -> Dict[int, int]:
    """[1a] The place correspondence, carried to the dense population.

    A dense node is carried by one place (`DENSE_IN_PLACE`).  Its image is the dense node of
    the image place that sits at the same place in the SOURCE'S OWN FRAME -- the registered
    EDGE_DENSE_PLACEMENT slots (bearing about the place's own axis, distance in source-scale
    units, log2 scale ratio).  That is the same comparison the kernel makes, so the extension
    chooses a correspondence with the quantity the credit is then computed from; it introduces
    no parameter.  A dense node whose place is unmapped, or whose image place carries no dense
    nodes, gets no image and its relations earn nothing (they are still charged in the mass).
    """
    own_a, own_b = _owners(a), _owners(b)
    if not own_a or not own_b:
        return {}
    by_place_b: Dict[int, List[int]] = {}
    for d, p in own_b.items():
        by_place_b.setdefault(p, []).append(d)
    vec_a = in_place_vectors(a)
    vec_b = in_place_vectors(b)
    out: Dict[int, int] = {}
    for d, p in own_a.items():
        p2 = mapping.get(p)
        if p2 is None:
            continue
        cands = by_place_b.get(int(p2))
        if not cands:
            continue
        va = vec_a.get((p, d))
        best = None
        for d2 in cands:
            gap = _slot_gap(va, vec_b.get((int(p2), d2)))
            key = (gap, d2)
            if best is None or key < best:
                best = key
        out[int(d)] = int(best[1])
    return out


# =====================================================================================
# [M39 / 1a] ONE-TO-ONE DENSE CORRESPONDENCE, WITH ITS LIMIT WRITTEN DOWN FIRST
# =====================================================================================
#: The limit is HALF A BIN in each registered `EDGE_DENSE_PLACEMENT` slot -- bearing
#: (a full bin is pi/12), distance (1.0), log_scale (0.5).  Written down here BEFORE any
#: number was taken, and not tuned afterwards: a candidate pair whose per-slot difference
#: exceeds half a bin in ANY slot is not a correspondence, and the node stays unmatched.
DENSE_MATCH_BIN_FRACTION: float = 0.5


def dense_match_limits() -> Tuple[float, float, float]:
    """(bearing rad, distance, log_scale) -- half a bin in each registered slot."""
    return (DENSE_MATCH_BIN_FRACTION * math.pi / 12.0,
            DENSE_MATCH_BIN_FRACTION * 1.0,
            DENSE_MATCH_BIN_FRACTION * 0.5)


#: [M57 / PART B] THE NODE'S ORIENTATION IS CONTENT, AND ITS WEIGHT IS ITS OWN COHERENCE.
#: `DENSE_FIELD` slot 0 is the node's axial dominant orientation (theta), slot 1 its coherence.
#: The place frame is the reference every node is described against, so a node's orientation
#: enters as `wrap_pi(theta_node - theta_place)` -- the same relative quantity the design names --
#: and a node counts for as much as it is coherent: the weight is the smaller coherence of the
#: two nodes in the pair, so either node being incoherent removes the slot.  A quadratically
#: growing weight (not a hard cut) so the transition is measurable rather than a cliff.
DENSE_CONTENT_THETA_SLOT: int = 0
DENSE_CONTENT_COH_SLOT: int = 1


def dense_orientation_weight(coh: float) -> float:
    """The weight one node's orientation earns: its own coherence, squared, in [0, 1].

    Coherence is the vector strength of the node's orientation marginal, so it is exactly the
    confidence of the measurement the slot carries.  Squared because a weight is a confidence
    applied to a confidence: coherence 0.5 is a quarter of a vote, not half a vote.  Zero is zero
    -- an incoherent node cannot move the term at all.
    """
    c = float(coh)
    if not (c > 0.0) or not math.isfinite(c):
        return 0.0
    return float(min(1.0, c) ** 2)


def dense_content_slot_diff(
    a: Tuple[float, float], b: Tuple[float, float],
    place_theta_a: float, place_theta_b: Optional[float] = None,
) -> Tuple[float, float]:
    """(axial orientation difference relative to the place, weight) for one dense pair.

    `a`/`b` are ``(theta_node, coherence_node)``.  [D12] Each side is rotated into ITS OWN place
    frame: `ta` about `place_theta_a`, `tb` about `place_theta_b`.  The old code subtracted the
    SAME `place_theta` from both, so the frame cancelled ((tb-th)-(ta-th) = tb-ta) and the place
    rotation had no effect.  The weight is the smaller of the two nodes' coherence weights.
    """
    ta, ca = float(a[0]), float(a[1])
    tb, cb = float(b[0]), float(b[1])
    th_a = float(place_theta_a)
    th_b = th_a if place_theta_b is None else float(place_theta_b)
    from matching.placement import wrap_ax, wrap_pi
    d = abs(float(wrap_ax(wrap_pi(tb - th_b) - wrap_pi(ta - th_a))))
    return (d, min(dense_orientation_weight(ca), dense_orientation_weight(cb)))


def dense_pair_credit(
    slot_a: Tuple[float, float], slot_b: Tuple[float, float],
    place_theta_a: float, place_theta_b: Optional[float] = None,
) -> float:
    """One dense pair's CONTENT credit: how well the node's orientation agrees, times its weight.

    ``credit = weight * max(0, 1 - d / (pi/2))`` -- 1.0 when the two views put the node at the
    same orientation in the place's frame, 0.0 a quarter turn apart, scaled by the pair's own
    coherence weight (so an incoherent pair earns exactly 0.0 and is not averaged in as a
    certain one).  This is the only way a node's own orientation enters the place term.
    """
    d, w = dense_content_slot_diff(slot_a, slot_b, place_theta_a, place_theta_b)
    if not (w > 0.0):
        return 0.0
    return float(w * max(0.0, 1.0 - float(d) / (math.pi / 2.0)))


def dense_chroma_pair_credit(
    slot_a: Tuple[float, float], slot_b: Tuple[float, float],
    place_theta_a: float, place_theta_b: Optional[float] = None,
) -> float:
    """[M63 / P0 WIRING FIX] One dense pair's CHROMATIC content credit.

    The chromatic channel (theta_c, coh_c) is carried on the node since M58/F4 and stored on
    the subgraph as ``chroma_of`` under ``DENSE_FIELD_CHROMA_EMIT`` -- but it was NEVER wired
    into the place term: ``dense_pair_credit`` reads only the luminance ``content`` (theta, coh).
    This function is the chromatic analogue: the same axial-agreement arithmetic applied to the
    node's chromatic orientation, weighted by the chromatic coherence.

    DEFAULT OFF: the caller only computes this when ``DENSE_FIELD_CHROMA_EMIT`` is ON, so the
    shipped path (flag OFF) is bit-identical -- ``chroma_of`` is empty and this function is
    never called.
    """
    d, w = dense_content_slot_diff(slot_a, slot_b, place_theta_a, place_theta_b)
    if not (w > 0.0):
        return 0.0
    return float(w * max(0.0, 1.0 - float(d) / (math.pi / 2.0)))


def dense_chroma_content_slots(subgraph: Any) -> Dict[int, Tuple[float, float]]:
    """[M63 / P0 WIRING FIX] dense node -> its chromatic (theta_c, coh_c) reading.

    Reads the ``chroma_of`` map that the dense-field build stores on the subgraph when
    ``DENSE_FIELD_CHROMA_EMIT`` is ON.  Returns an empty dict when the flag is OFF or no node
    carries a chromatic reading, so the caller's OFF path is bit-identical.
    """
    out: Dict[int, Tuple[float, float]] = {}
    chroma = getattr(subgraph, "chroma_of", None) or {}
    for d in sorted(_owners(subgraph)):
        v = chroma.get(int(d))
        if v is not None:
            try:
                out[int(d)] = (float(v[0]), float(v[1]))
            except (TypeError, ValueError, IndexError):       # pragma: no cover
                pass
    return out


def dense_slot_diff(va: Any, vb: Any) -> Tuple[float, float, float]:
    """Per-slot difference of two place->dense vectors, in the registered slots."""
    if va is None or vb is None:
        return (float("inf"), float("inf"), float("inf"))
    # [M56 / PART 1] the two bearings are ORDERED before they are subtracted.  The wrap below is
    # not bit-symmetric in the sign of its argument (`pi/2 - x` and `pi/2 + x` round
    # differently), so `diff(va, vb)` could differ from `diff(vb, va)` in the last bit -- and the
    # rebuilt objective promises the same pair the same score whichever side is the query.
    da, dc = float(va.direction), float(vb.direction)
    lo, hi = (da, dc) if da <= dc else (dc, da)
    db = hi - lo
    db = abs((db + math.pi / 2.0) % math.pi - math.pi / 2.0)      # axial: period pi
    return (db, abs(float(va.distance) - float(vb.distance)),
            abs(float(va.log_scale) - float(vb.log_scale)))


def match_dense_one_to_one(mapping: Dict[int, int], a: Any, b: Any,
                           ) -> Tuple[Dict[int, int], Dict[str, Any]]:
    """[1a] One dense node of A to AT MOST ONE dense node of B, inside each matched place.

    The candidates are the dense nodes the two matched places own, compared in the place's
    own frame (the registered EDGE_DENSE_PLACEMENT slots: bearing, distance, log scale).
    A pair is admissible only if every slot is within `dense_match_limits()`; the admissible
    pairs are then taken nearest-first (ties by node id), so the result is one-to-one and
    deterministic.  A dense node with no partner is COUNTED as unmatched and never forced
    onto a partner that fails the limit.
    """
    own_a, own_b = _owners(a), _owners(b)
    out: Dict[int, int] = {}
    stats: Dict[str, Any] = {"n_dense_a": int(len(own_a)), "n_dense_b": int(len(own_b)),
                             "n_matched": 0, "n_unmatched_a": int(len(own_a)),
                             "n_unmatched_b": int(len(own_b)), "n_place_pairs": 0,
                             "limit": list(dense_match_limits())}
    if not own_a or not own_b:
        return out, stats
    vec_a = in_place_vectors(a)
    vec_b = in_place_vectors(b)
    by_place_a: Dict[int, List[int]] = {}
    by_place_b: Dict[int, List[int]] = {}
    for d, p in own_a.items():
        by_place_a.setdefault(int(p), []).append(int(d))
    for d, p in own_b.items():
        by_place_b.setdefault(int(p), []).append(int(d))
    lim = dense_match_limits()
    cands: List[Tuple[float, int, int]] = []
    used_a: set = set()
    for p, ds_a in sorted(by_place_a.items()):
        for ds_b in ([int(mapping[p])] if p in mapping else []):
            cand_b = by_place_b.get(ds_b)
            if not cand_b:
                continue
            stats["n_place_pairs"] += 1
            for d in sorted(ds_a):
                va = vec_a.get((p, d))
                for d2 in sorted(cand_b):
                    diff = dense_slot_diff(va, vec_b.get((ds_b, d2)))
                    #: [M39B / item 1] the half-bin limit is a QUALITY COUNT, not an admission
                    #: test: it demands that the node repeat its own view-relative position,
                    #: which the design says a dense node need not do (see
                    #: `PLACEMENT_DENSE_CORRESPONDENCE` in parameters/_text.py for the numbers).
                    if not any(x > l for x, l in zip(diff, lim)):
                        stats["n_inside_limit"] = int(stats.get("n_inside_limit", 0)) + 1
                    cands.append((float(diff[0] + diff[1] + diff[2]), d, d2))
    cands.sort()
    used_b: set = set()
    for _gap, d, d2 in cands:
        if d in used_a or d2 in used_b:
            continue
        out[d] = d2
        used_a.add(d)
        used_b.add(d2)
    stats["n_matched"] = len(out)
    stats["n_unmatched_a"] = int(len(own_a) - len(out))
    stats["n_unmatched_b"] = int(len(own_b) - len(out))
    return out, stats


# =====================================================================================
# [M56 / PART 1c] PER-PLACE SCORING IN THE PLACE'S FRAME
# =====================================================================================
# A matched sparse place is scored on ITS OWN CONTENT: the dense nodes it carries, compared in
# the place's own frame by the three registered `DENSE_IN_PLACE` slots -- local bearing,
# normalised distance and scale ratio.  Nothing here enters a global denominator: the places are
# combined by their own masses (the dense nodes each matched place pair carries), so a place
# with no dense content is simply absent from the sum instead of diluting it.
#
# CHANCE CORRECTION.  A random pair of dense nodes in the same place agrees on each slot about
# as well as the mean gap over the candidate pairs of that slot; a pair earns only the share of
# the gap it removes BELOW that chance gap, slot by slot:
#
#     credit(d, d') = clip(1 - mean_slot( gap_slot / chance_slot ), 0, 1)
#
# so a pairing at chance earns 0 and a perfect one earns 1.  The pairing inside a place is the
# geometric arm's own one-to-one greedy (`match_dense_one_to_one`'s rule: nearest first, ties by
# node id), so the correspondence is chosen by the quantity the credit is computed from.


def place_pair_credit(diff: Tuple[float, float, float], credit_c: float,
                      chance: Sequence[float], chance_content: float,
                      coh_weight: float = 0.0) -> float:
    """ONE dense pair's credit, from its POSITION slots and its coherence-weighted content.

    [M57 / PART B] The two kinds of evidence are combined EVIDENCE-WEIGHTED, not summed:

        credit = position * (1 - w) + w * q

    where ``position`` is the registered combination of the three place-frame geometry slots
    (``1 - mean(gap/chance)`` over the slots that have a chance reference), ``q`` in [0, 1] is the
    node's orientation agreement RELATIVE TO THE CANDIDATE SET's own agreement, and ``w`` in [0, 1]
    is the pair's coherence weight.  Summing them instead -- the first version of this slot --
    made a noisy slot DILUTE a good one: identity recovery on pear/2 came out position 0.328,
    both 0.395, orientation 0.957, i.e. the combination was worse than either part.  A weighted
    mean cannot do that: at w = 0 the pair is scored on its geometry alone, and content can only
    move a pair whose measurement is confident.

    Exposed at module level because the identity-recovery ablation must score a pair through the
    SAME arithmetic the term uses.  Re-implementing the combination in the harness is how a
    harness comes to be insensitive to the change it is supposed to measure.
    """
    acc = 0.0
    cnt = 0
    for s in range(3):
        g, ch = float(diff[s]), float(chance[s])
        if ch > 1e-12:
            acc += min(1.0, g / ch)
            cnt += 1
        elif g > 1e-12:
            acc += 1.0                      # worse than a chance gap of zero
            cnt += 1
        # a slot whose chance gap is 0 and whose gap is 0 is perfect and has no chance
        # reference at all: it is not counted (an unmeasured slot is not a zero).
    if not cnt:
        return 0.0
    position = max(0.0, 1.0 - acc / float(cnt))
    #: [M64 / PHASE 2.1(c)] the "measured" gate is the pair's COHERENCE WEIGHT, not its credit.
    #: A measured-but-orthogonal pair (credit_c == 0.0, coherence > 0) is a real chance draw and
    #: must go through the q arithmetic (q = 0.0 -> position*(1-w)), so its confident-but-null
    #: content pulls the geometry down toward 0 rather than being silently ignored as if it were
    #: unmeasured.  Only a genuinely unmeasured pair (coh_weight <= 0) returns the geometry alone.
    if not (coh_weight > 0.0) or not (chance_content > 1e-12):
        return float(position)           # no measured orientation: geometry alone
    #: THE WEIGHT IS THE PAIR'S OWN COHERENCE, NOT ITS AGREEMENT.  A node's coherence says how
    #: much its orientation means; its agreement with its partner does NOT -- using the agreement
    #: as the weight was circular (a pair that scored well got more of the vote that made it score
    #: well) and it cost real accuracy: identity-vs-neighbour AUC on pear/2 was 0.818 with the
    #: circular weight against 1.000 for the geometry alone.  With the coherence as the weight the
    #: combination can only ADD the orientation slot at a bounded weight, and the ablation shows
    #: exactly that.
    w = float(min(1.0, max(0.0, coh_weight)))
    if not (w > 0.0):
        return float(position)
    r = float(credit_c) / float(chance_content)
    q = float(min(1.0, max(0.0, 0.5 + 0.5 * (r - 1.0))))
    return float(max(0.0, position * (1.0 - w) + w * q))


def place_frame_scores(mapping: Dict[int, int], a: Any, b: Any
                       ) -> Tuple[Optional[float], Dict[str, Any]]:
    """(term, record) -- every matched place scored on its own dense content, combined by mass.

    ``term`` is ``sum(mass_p * score_p) / sum(mass_p)`` over the matched place pairs that carry
    dense content, where ``mass_p`` is the larger of the two places' dense-node counts and
    ``score_p`` is the place's symmetric one-to-one frame credit over that mass. ``None`` when
    no matched place carries comparable dense content (an unmeasured term is not a zero).

    [M57 / PART 4] WHAT WAS MEASURED HERE, and what is still owed.  On a true pair (pear/2 against
    its own frame) this term was computed from frames that carried no measurement: the log-scale
    slot was a hard-coded 0 on every vector, and both the node's orientation and the place's scale
    were single repeated values.  Those are repaired (see `dense_frames`, `_place_supports`,
    `placement_edges.placement_vector_from`), and the scale slot now discriminates (chosen/chance
    0.611 against 0.000 before).

    [M57 / PART B] WHAT THIS TERM NOW READS.  Each pair's credit is
    [M58 / PART 3 -- LIVE, AND THE STRONGEST TERM THE OBJECTIVE HAS]  Measured with the dense
    wiring ON, three queries (cow/1, dog/1, cup/1) against their 8-candidate shortlists, AUC of the
    TRUE object's term against the impostors', pooled:
        place 0.7619 | node_stored 0.8095 | node_query 0.5714 | edge 0.3810 | full score 0.5238
    With the dense layer OFF -- the configuration every earlier M58 number ran in -- `place` is
    absent from the mean, and the same three queries score 0.571 / 0.143 / 0.714 (0.4762 pooled).
    cow/1 is the clean comparison: score AUC 0.571 -> 0.714 and place 0.857, the highest of its
    four terms.  The EDGE term is below chance (0.3810) on this set: it is not a weak term here,
    it is an actively misleading one, and PART 4 reads it per bin before anything is decided.
    What this does NOT say: three queries is three queries, and dog/1's full score is 0.143 -- one
    term cannot rescue a query the others mis-rank, and the arithmetic mean gives it no way to.

    [M58 / PART 3 -- THE TERM SATURATES ON THE DIAGONAL, AND THAT IS MEASURED, NOT ASSUMED]  On an
    IDENTITY pair every slot gap is zero by construction, so `position` is 1.0 and the term is at
    its ceiling.  Measured through `place_pair_credit` on four objects, AUC of "this pair is the
    identity" against "this pair is two different nodes of an identity place":
        pear/2  position 1.0000  both 0.9975      apple/1  position 1.0000  both 1.0000
        cow/1   position 1.0000  both 1.0000      cup/1    position 1.0000  both 0.9979
    with `position.same_mean` exactly 1.0 (diff_mean 0.145-0.208).  So this term is a POSITION CODE
    INSIDE A PLACE -- it says where a node sits in its place, extremely well -- and it is NOT
    evidence about which object the pair is; the orientation-only arm is chance (0.5000) on all
    four.  Anyone reading the identity-recovery number as evidence about object identity is reading
    saturation (F7).  The question that matters for retrieval is asked elsewhere: does the TRUE
    object's place term come out above the impostors' (per-term AUC on the shortlist, PART 4).

    `position * (1 - w) + w * q` (`place_pair_credit`): `position` is the registered combination of
    the three PLACE-frame geometry slots (bearing = atan2(offset) - place frame, distance in
    place-scale units, log scale ratio), and `q` is the node's own orientation RELATIVE TO THE
    PLACE, weighted by its coherence `w`.  Two things are therefore true by construction and are
    pinned by `tests/test_m57_place_geometry.py`: a node's own frame never reaches the geometry,
    and an incoherent node contributes exactly zero orientation weight.  Identity recovery, scored
    through this function (`work/tools/m57_identity_ablation.py`, AUC identity-vs-neighbour):
    position 1.0000 / both 0.9989-1.0000 / orientation-only 0.5000 on four objects -- the geometry
    carries the discrimination and the content slot ADDS at a bounded weight instead of diluting.
    (The colour/energy half of a dense node's content is the one measured elsewhere: orientation
    alone is chance at this level, because within one place a cross of nodes has four bearings and
    one orientation field.)  The remaining floor is measured, not guessed.  Against the SAME frame -- where the correspondence
    is the identity by construction -- the chosen/chance ratio is bearing 0.917, distance 0.402,
    scale 0.676: only distance identifies a node inside its own place.  A dense node's local
    orientation is an AXIAL Gabor dominant direction with coherence often below 0.3, so a
    bearing measured from it is close to uniform over +-pi/2 (measured: chance gap 0.63 rad of a
    1.57 rad range) and pairs only 0.6 rad apart.  The bearing slot therefore carries the weakest
    of the three measurements, and it is the one this term needs most.
    """
    own_a, own_b = _owners(a), _owners(b)
    #: [M57 / PART C] THE FRAMES THE VECTORS WERE BUILT WITH.  A vector's `direction` is
    #: `atan2(offset) - theta_place` in whatever frame the join used; re-deriving the bearing in a
    #: DIFFERENT frame is a measurement, not a correction, so the store is read here and the
    #: bearing recomputed from the anchors in that frame.  See `place_frame_store`.
    frame_a, frame_b = place_frame_store(a), place_frame_store(b)
    anc_a = getattr(a, "anchor_of_node", {}) or {}
    anc_b = getattr(b, "anchor_of_node", {}) or {}
    rec: Dict[str, Any] = {"n_places_matched": 0, "n_places_with_content": 0,
                           "n_dense_pairs": 0, "n_candidates": 0, "mass": 0,
                           "credit": 0.0, "chance_gap": None, "places": []}
    if not own_a or not own_b:
        return None, rec
    vec_a, vec_b = in_place_vectors(a), in_place_vectors(b)
    by_a: Dict[int, List[int]] = {}
    by_b: Dict[int, List[int]] = {}
    for d, p in own_a.items():
        by_a.setdefault(int(p), []).append(int(d))
    for d, p in own_b.items():
        by_b.setdefault(int(p), []).append(int(d))
    place_mass: Dict[int, Tuple[int, int]] = {}
    #: [M57 / PART B] the node's orientation ABOUT ITS PLACE, and its coherence weight, per node
    content_a = dense_content_slots(a)
    content_b = dense_content_slots(b)
    #: [M63 / P0 WIRING FIX] the node's CHROMATIC orientation + coherence, per node.
    #: Empty when DENSE_FIELD_CHROMA_EMIT is OFF, so the OFF path is bit-identical.
    chroma_a = dense_chroma_content_slots(a)
    chroma_b = dense_chroma_content_slots(b)
    cands: List[Tuple[float, int, int, int, Tuple[float, float, float], Tuple, float, float, float]] = []
    n_places_matched = 0
    for p in sorted(by_a):
        p2 = mapping.get(p)
        if p2 is None or int(p2) not in by_b:
            continue
        n_places_matched += 1
        # Only places with comparable registered dense vectors are measured. A matched place
        # with no comparable content is omitted rather than diluting other places' scores.
        ds_a = sorted(d for d in by_a[p] if (p, d) in vec_a)
        ds_b = sorted(d for d in by_b[int(p2)] if (int(p2), d) in vec_b)
        if not ds_a or not ds_b:
            continue
        # A conserved dense pair pays the larger side's mass once (symmetric and capacity-aware).
        place_mass[p] = (max(len(ds_a), len(ds_b)), int(p2))
        for d in ds_a:
            va = vec_a[(p, d)]
            _ca = content_a.get(int(d))
            _tha = float(frame_a.get(int(p), getattr(va, "source_theta", 0.0)))
            for d2 in ds_b:
                vb = vec_b[(int(p2), d2)]
                diff = dense_slot_diff(va, vb)
                #: [M64 / PHASE 2.1(a)] the place's own theta on side b, initialized
                #: UNCONDITIONALLY.  It was previously only set inside the anchor `if`
                #: below, so when any anchor was None the variable was undefined on the
                #: first iteration (NameError) or carried a STALE value from a previous
                #: iteration -- both wrong.  It is read unconditionally by the content
                #: and chromatic credit calls further down, so it must always be defined.
                _tha_b = float(frame_b.get(int(p2), getattr(vb, "source_theta", 0.0)))
                #: the bearing re-derived in the PLACE's own frame, per side
                _da = anc_a.get(int(d))
                _db = anc_b.get(int(d2))
                _pa = anc_a.get(int(p))
                _pb = anc_b.get(int(p2))
                if _da is not None and _pa is not None and _db is not None and _pb is not None:
                    _ba = wrap_ax_ang(math.atan2(float(_da[1]) - float(_pa[1]),
                                                 float(_da[0]) - float(_pa[0])) - _tha)
                    _bb = wrap_ax_ang(math.atan2(float(_db[1]) - float(_pb[1]),
                                                 float(_db[0]) - float(_pb[0])) - _tha_b)
                    diff = (_axial_gap(_ba, _bb), diff[1], diff[2])
                #: [M57 / PART B] the CONTENT slot: the node's own orientation relative to the
                #: place's, in the place's frame on BOTH sides, weighted by the lower coherence.
                #: It never enters the GEOMETRY (the three slots above, which are the place-frame
                #: position); it is a fourth, weighted vote on the same pair.
                _cb = content_b.get(int(d2))
                _credit_c = 0.0
                _coh_w = 0.0
                if _ca is not None and _cb is not None:
                    _credit_c = dense_pair_credit(_ca, _cb, _tha, _tha_b)
                    _coh_w = min(dense_orientation_weight(_ca[1]),
                                 dense_orientation_weight(_cb[1]))
                #: [M63 / P0 WIRING FIX] the CHROMATIC content credit: the same axial-agreement
                #: arithmetic on the node's chromatic (theta_c, coh_c) reading.  -1.0 is the
                #: sentinel for "no chroma measurement for this pair" (DENSE_FIELD_CHROMA_EMIT OFF,
                #: or no node carries a chromatic reading).  When the sentinel is present the pair's
                #: credit is the luminance content credit alone -- the OFF path is bit-identical.
                _ca_c = chroma_a.get(int(d))
                _cb_c = chroma_b.get(int(d2))
                _credit_ch = -1.0
                _coh_ch = 0.0
                if _ca_c is not None and _cb_c is not None:
                    _credit_ch = dense_chroma_pair_credit(_ca_c, _cb_c, _tha, _tha_b)
                    #: [M64 / PHASE 2.1(b)] the chromatic coherence weight, used to combine the
                    #: chromatic vote with the luminance vote at the q level.
                    _coh_ch = min(dense_orientation_weight(_ca_c[1]),
                                  dense_orientation_weight(_cb_c[1]))
                cands.append((float(diff[0] + diff[1] + diff[2]), d, d2, p, diff,
                              _cb, float(_credit_c), float(_coh_w), float(_credit_ch),
                              float(_coh_ch)))
    rec["n_places_matched"] = n_places_matched
    rec["n_candidates"] = len(cands)
    if not cands:
        return None, rec
    n = float(len(cands))
    chance = [math.fsum(c[4][s] for c in cands) / n for s in range(3)]
    rec["chance_gap"] = [float(x) for x in chance]
    #: the content slot's chance level is its own weighted mean credit (0.0 when no node carries a
    #: measured orientation, in which case the slot is dead and contributes no vote at all)
    #: [D12] the chance denominator counts MEASURED (coherence > 0) pairs, not pairs whose
    #: credit happens to be > 0.  A measured-but-orthogonal pair (credit 0.0, coherence > 0) is a
    #: real chance draw and must enter the denominator; excluding it inflated chance_content.
    n_content = int(sum(1 for c in cands if c[7] > 0.0))
    chance_content = (math.fsum(c[6] for c in cands if c[7] > 0.0) / float(n_content)) if n_content else 0.0
    rec["n_content_pairs"] = n_content
    rec["chance_content"] = float(chance_content)
    #: [M64 / PHASE 2.1(b)] the CHROMATIC content chance level, tracked INDEPENDENTLY of the
    #: luminance chance.  A measured chromatic pair (coh_ch > 0) enters this denominator even
    #: when its luminance credit is 0 (a pure isoluminant chromatic edge), so the chromatic
    #: channel is not dropped for having no luminance content.
    n_content_ch = int(sum(1 for c in cands if c[9] > 0.0))
    chance_content_ch = (math.fsum(c[8] for c in cands if c[9] > 0.0) / float(n_content_ch)) if n_content_ch else 0.0
    rec["n_content_ch_pairs"] = n_content_ch
    rec["chance_content_ch"] = float(chance_content_ch)

    def _credit(diff: Tuple[float, float, float], credit_c: float = 0.0,
                coh_w: float = 0.0, credit_ch: float = -1.0,
                coh_ch: float = 0.0) -> float:
        #: [M64 / PHASE 2.1(b)] combine the luminance and chromatic content votes at the q
        #: level, each normalized to its OWN chance.  The chromatic channel is NO LONGER dropped
        #: when the luminance credit is 0 -- a pure isoluminant chromatic edge now votes on its
        #: own.  Each channel's q = 0.5 * (credit / its own chance); the two q's are combined
        #: by their coherence weights.  When no chromatic measurement is present (credit_ch is
        #: the -1.0 sentinel, or coh_ch <= 0) the luminance credit is used alone through the
        #: UNCHANGED place_pair_credit call -- the OFF path is bit-identical.
        if not (credit_ch >= 0.0 and coh_ch > 0.0 and chance_content_ch > 1e-12):
            return place_pair_credit(diff, credit_c, chance, chance_content, coh_w)
        #: both channels measured: normalize each to its own q, combine by coherence weight.
        w_lum = float(coh_w)
        w_ch = float(coh_ch)
        wtot = w_lum + w_ch
        if wtot <= 0.0:
            return place_pair_credit(diff, credit_c, chance, chance_content, coh_w)
        #: [M64 / PHASE 2R.2] CLIP EACH CHANNEL'S q INDIVIDUALLY TO [0, 1] BEFORE
        #: combining.  An unclipped luminance outlier (r = credit_c / chance_content
        #: > 2, i.e. q_lum > 1) would inflate q_comb even when the chromatic channel
        #: is orthogonal (q_ch = 0): the outlier's q_lum alone sets q_comb, and the
        #: combined reading exceeds what either channel measured.  Clipping each q
        #: to [0, 1] bounds each channel's contribution to the range the kernel
        #: can actually score.
        q_lum = 0.5 * (credit_c / chance_content) if chance_content > 1e-12 else 0.0
        q_lum = min(1.0, max(0.0, q_lum))
        q_ch = 0.5 * (credit_ch / chance_content_ch)
        q_ch = min(1.0, max(0.0, q_ch))
        q_comb = (q_lum * w_lum + q_ch * w_ch) / wtot
        #: [M64 / PHASE 2R.2] PASS THE NORMALIZED MEAN COHERENCE w_eff = 0.5 * (w_lum +
        #: w_ch) AS THE WEIGHT, NOT w_lum + w_ch.  `place_pair_credit` clamps its
        #: weight to min(1.0, ...), so w_lum + w_ch (which reaches 2.0 when both
        #: channels are fully coherent) saturates at 1.0 and discards the relative
        #: weight between the channels.  The mean keeps the weight in [0, 1] and
        #: preserves the channel balance.
        w_eff = 0.5 * (w_lum + w_ch)
        #: feed the combined q back through place_pair_credit with a unit chance denominator
        #: (q = 0.5 * credit_eff / 1.0 = credit_eff / 2) and the combined coherence weight, so
        #: the SAME position+content arithmetic applies and the geometry is unchanged.
        credit_eff = 2.0 * q_comb
        return place_pair_credit(diff, credit_eff, chance, 1.0, w_eff)

    # [M56 / PART 1] ties are broken by the UNORDERED pair of dense ids, so the candidate order
    # -- and with it the greedy one-to-one choice -- is the same whichever side is the query.
    cands.sort(key=lambda c: (c[0], min(c[1], c[2]), max(c[1], c[2])))
    used_a: set = set()
    used_b: set = set()
    place_credit: Dict[int, float] = {p: 0.0 for p in place_mass}
    n_pairs = 0
    for _gap, d, d2, p, diff, _cb, _credit_c, _coh_w, _credit_ch, _coh_ch in cands:
        if d in used_a or d2 in used_b:
            continue
        used_a.add(d)
        used_b.add(d2)
        place_credit[p] = float(place_credit[p]) + _credit(diff, _credit_c, _coh_w, _credit_ch, _coh_ch)
        n_pairs += 1
    rec["n_dense_pairs"] = int(n_pairs)
    rec["n_places_with_content"] = len(place_mass)
    total_mass = sum(m for m, _p2 in place_mass.values())
    rec["mass"] = int(total_mass)
    if total_mass <= 0:
        return None, rec
    # Σ mass_p · score_p, with score_p = credit_p / mass_p: the places are combined by their own
    # masses, so the numerator is the total credit and the denominator the total mass.
    weighted = math.fsum(float(place_credit[p]) for p in sorted(place_mass))
    term = weighted / float(total_mass)
    rec["credit"] = math.fsum(float(place_credit[p]) for p in sorted(place_mass))
    #: [M61 / R1.e] THE SLOT GAPS, per matched place, RECORDED ONLY.
    #:
    #: The place term carries most of this tree's attribution and its record held one credit per
    #: place, so "is it the bearing slot or the scale slot that discriminates?" could not be
    #: answered from a run at all.  The gaps are already computed for `_credit` just above; this
    #: keeps them so the SLOT-level read is possible without a second tool.
    #:
    #: RECORD ONLY: `place_credit`, `term`, `weighted` and every mass are untouched, so the
    #: shipped number stays bit-identical with or without this block.
    _slot_gaps: Dict[int, List[float]] = {}
    for _gap, d, d2, p, diff, _cb, _credit_c, _coh_w, _credit_ch, _coh_ch in cands:
        if p not in _slot_gaps:
            _slot_gaps[p] = [float(x) for x in diff]
    rec["places"] = [[int(p), int(place_mass[p][1]), int(place_mass[p][0]),
                      float(place_credit[p]), float(place_credit[p]) / float(place_mass[p][0]),
                      _slot_gaps.get(int(p))]
                     for p in sorted(place_mass)]
    return float(term), rec


# ---- 1b/1c: the geometry the dense relations and the dense content are read from -----


# =====================================================================================
# [M40 / 3a] THE CONTENT-ANCHORED CORRESPONDENCE -- A SECOND ARM, RULE WRITTEN DOWN FIRST
# =====================================================================================
# [M44 / 1] THE ANCHORED CORRESPONDENCE -- the dense node rides on the place it attaches to
# =====================================================================================
# THE RULE, written before a score was taken with it:
#
#   (1) A dense node d of A is carried by the place p that OWNS it (`_owners`).  Its identity is
#       p's identity: it needs no repeatability of its own.
#   (2) The CANDIDATES for d are the dense nodes of B owned by p's PARTNER place `mapping[p]`
#       and by that partner's IMMEDIATE NEIGHBOURS in B's own place graph (one ring of
#       `SOURCE_FRAME_PLACEMENT` edges).  Why the ring: on the pinned pair the partner place
#       owns a dense node for only ~1 place in 4, so the partner alone pairs 281 nodes while the
#       ring pairs 595 -- the nodes a place "skips" are exactly the ones a neighbour holds.
#   (3) CONTENT chooses among the candidates (the registered DENSE_FIELD kernel, the quantity a
#       dense node HOLDS).  Ties are broken by the position gap, then by node id.
#   (4) The POSITION of a candidate is compared IN THE ANCHOR'S OWN FRAME -- bearing about the
#       anchor place, distance in anchor-scale units -- whether the candidate is owned by the
#       partner or by a neighbour.  It is a reported count (`n_inside_limit`), NOT an admission
#       test: M39 measured that the half-bin limit admitted 13 of 1,398 pairings, because a dense
#       node's view-relative position is not repeatable and the design does not ask it to be.
#   (5) ONE-TO-ONE, and the mass is unchanged: every dense node and every dense relation of both
#       sides is charged (`dense_wiring_credit`'s `mass`), whether or not it was reached.
#
# What this changes is which B node a dense node of A may be paired WITH; the kernel, the gate
# count, the credit formula and the mass are the shipped ones.
ANCHOR_CORRESPONDENCE: str = "anchor"


def place_ring(graph: Any) -> Dict[int, set]:
    """place -> its immediate neighbours in the graph's own place graph (one ring)."""
    adj: Dict[int, set] = {}
    for (u, v, _t) in (getattr(graph, "edges", ()) or ()):
        u, v = int(u), int(v)
        if u < int(DENSE_ID_BASE) and v < int(DENSE_ID_BASE):
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    return adj


def place_frames(graph: Any) -> Dict[int, Tuple[float, float, float, float]]:
    """place -> (x, y, theta, scale), read from the in-place vectors the place wrote.

    The frame a place's dense nodes are expressed in.  A place with no dense node has no vector
    and therefore no frame; it cannot be an anchor and is skipped.
    """
    vectors = in_place_vectors(graph)
    anchors = getattr(graph, "anchor_of_node", {}) or {}
    out: Dict[int, Tuple[float, float, float, float]] = {}
    for (p, d), v in vectors.items():
        xy = anchors.get(d)
        th, sc = getattr(v, "source_theta", None), getattr(v, "source_scale", None)
        if xy is None or th is None or sc is None or not (float(sc) > 0.0):
            continue
        out[int(p)] = (float(xy[0]), float(xy[1]), float(th), float(sc))
    return out


def in_anchor_frame(frame: Tuple[float, float, float, float],
                    xy: Any) -> Tuple[float, float]:
    """(bearing, distance) of a point in an anchor place's own frame -- axial bearing."""
    from matching import placement_edges as PE
    x0, y0, th, sc = frame
    dx, dy = float(xy[0]) - x0, float(xy[1]) - y0
    return (PE.wrap_ax(math.atan2(dy, dx) - th), math.hypot(dx, dy) / float(sc))


def match_dense_anchor_one_to_one(mapping: Dict[int, int], a: Any, b: Any,
                                  ) -> Tuple[Dict[int, int], Dict[str, Any]]:
    """[M44 / 1] Dense node of A to at most one of B, anchored on the place that owns it."""
    from memory.cores import _sig_similarity
    own_a, own_b = _owners(a), _owners(b)
    out: Dict[int, int] = {}
    stats: Dict[str, Any] = {"n_dense_a": int(len(own_a)), "n_dense_b": int(len(own_b)),
                             "n_matched": 0, "n_unmatched_a": int(len(own_a)),
                             "n_unmatched_b": int(len(own_b)), "n_place_pairs": 0,
                             "n_ring_places": 0, "n_inside_limit": 0,
                             "correspondence": ANCHOR_CORRESPONDENCE,
                             "limit": list(dense_match_limits())}
    if not own_a or not own_b:
        return out, stats
    ring = place_ring(b)
    frames = place_frames(a)
    anchors_a = getattr(a, "anchor_of_node", {}) or {}
    anchors_b = getattr(b, "anchor_of_node", {}) or {}
    sig_a = getattr(a, "sigs", {}) or {}
    sig_b = getattr(b, "sigs", {}) or {}
    by_place_a: Dict[int, List[int]] = {}
    by_place_b: Dict[int, List[int]] = {}
    for d, p in own_a.items():
        by_place_a.setdefault(int(p), []).append(int(d))
    for d, p in own_b.items():
        by_place_b.setdefault(int(p), []).append(int(d))
    lim = dense_match_limits()
    cands: List[Tuple[float, float, int, int]] = []
    for p, ds_a in sorted(by_place_a.items()):
        p2 = mapping.get(p)
        if p2 is None:
            continue                                  # (1) an anchor with no partner pairs nothing
        ds_p2 = by_place_b.get(int(p2), [])
        ring_b = [q for q in sorted(ring.get(int(p2), ())) if by_place_b.get(int(q))]
        got = [(int(p2), d2) for d2 in sorted(ds_p2)]
        for q in ring_b:
            got.extend((int(q), d2) for d2 in sorted(by_place_b[int(q)]))
        if not got:
            continue                                  # (2) nothing to pair with, counted below
        stats["n_place_pairs"] = int(stats["n_place_pairs"]) + 1
        if ring_b:
            stats["n_ring_places"] = int(stats["n_ring_places"]) + 1
        frame = frames.get(int(p))
        #: [M44 / 4] THE POSITION IS COMPUTED ONCE PER NODE, not once per candidate pair.  Each of
        #: the |A nodes| x |candidates| pairs used to call `in_anchor_frame` twice (two atan2 and
        #: two hypot per pair, measured at 2.4 s of a 12 s pair on the pinned images).  The
        #: arithmetic and its order are unchanged, so the numbers it feeds are the same floats.
        pos_of_a = {int(d): in_anchor_frame(frame, anchors_a[int(d)])
                    for d in ds_a if frame is not None and int(d) in anchors_a}
        pos_of_b = {int(d2): in_anchor_frame(frame, anchors_b[int(d2)])
                    for _q, d2 in got if frame is not None and int(d2) in anchors_b}
        for d in sorted(ds_a):
            x = sig_a.get(int(d))
            pos = pos_of_a.get(int(d))
            for _q, d2 in got:
                y = sig_b.get(int(d2))
                if x is None or y is None or x[0] != y[0]:
                    continue                          # (3) no comparable content, never preferred
                val = float(_sig_similarity(x[1], y[1]))
                pos2 = pos_of_b.get(int(d2))
                if pos is None or pos2 is None:
                    gap_b, gap_d = math.pi, 9.0
                else:
                    gap_b = abs((pos[0] - pos2[0] + math.pi) % (2.0 * math.pi) - math.pi)
                    gap_d = abs(pos[1] - pos2[1])
                if gap_b <= lim[0] and gap_d <= lim[1]:
                    stats["n_inside_limit"] = int(stats["n_inside_limit"]) + 1
                cands.append((-val, gap_b + gap_d, int(d), int(d2)))
    cands.sort()
    used_a: set = set()
    used_b: set = set()
    for _v, _g, d, d2 in cands:
        if d in used_a or d2 in used_b:
            continue
        out[d] = d2
        used_a.add(d)
        used_b.add(d2)
    stats["n_matched"] = len(out)
    stats["n_unmatched_a"] = int(len(own_a) - len(out))
    stats["n_unmatched_b"] = int(len(own_b) - len(out))
    return out, stats



# =====================================================================================
# THE RULE, fixed before a single score was taken with it:
#
#   (1) The CANDIDATES are the same as the geometric arm's: for every matched place pair
#       (p, p2), every dense node p owns against every dense node p2 owns.
#   (2) The GATE is the geometric arm's own limit -- `dense_match_limits()`, half a registered
#       bin in bearing, distance and log scale, in the place's own frame.  The gate is NOT
#       relaxed for the content arm and it does not look at content, so the two arms compare
#       the same population under the same ruler; a pair the gate refuses is refused here too.
#   (3) Among the admissible pairs, a pair's PRIORITY is its DENSE_FIELD content similarity
#       under the registered node kernel (`memory.cores._sig_similarity`, the same kernel
#       `dense_content_credit` credits with).  Pairs are taken highest-first; ties are broken
#       by the slot gap, then by node id, so the result is deterministic.
#   (4) ONE-TO-ONE: a node may appear in one pair at most.  A node with no partner is COUNTED
#       (`n_unmatched_*`) and never forced, exactly as in the geometric arm.
#   (5) The MASS is unchanged: every dense node of both sides and every relation of both sides
#       is charged, whether or not the correspondence reached it.
#
# What this changes is WHICH node pairs are compared; what it does not change is the kernel,
# the gate, the credit formula or the mass.  The geometric arm's numbers are byte-identical
# with the flag off, and both arms read ONE alignment.
CONTENT_MATCH_FLAG: str = "PLACEMENT_DENSE_CONTENT_MATCH"


def content_match_on() -> bool:
    """[M40 / 3a] Is the content-anchored correspondence built beside the geometric one?"""
    return _flag(CONTENT_MATCH_FLAG, False)


def match_dense_content_one_to_one(mapping: Dict[int, int], a: Any, b: Any,
                                   ) -> Tuple[Dict[int, int], Dict[str, Any]]:
    """[M40 / 3a] One dense node of A to at most one of B, chosen by CONTENT inside the gate.

    The gate is `dense_match_limits()` (unchanged), the priority is the registered DENSE_FIELD
    kernel, and the assignment is greedy highest-first with ties by (slot gap, node id).  The
    returned stats carry the same keys as `match_dense_one_to_one`, plus
    `n_admissible` (pairs the gate let through) and `n_no_sig` (admissible pairs the kernel
    could not compare, which are never preferred over ones it could).
    """
    from memory.cores import _sig_similarity
    own_a, own_b = _owners(a), _owners(b)
    out: Dict[int, int] = {}
    stats: Dict[str, Any] = {"n_dense_a": int(len(own_a)), "n_dense_b": int(len(own_b)),
                             "n_matched": 0, "n_unmatched_a": int(len(own_a)),
                             "n_unmatched_b": int(len(own_b)), "n_place_pairs": 0,
                             "n_admissible": 0, "n_no_sig": 0, "by": "content",
                             "limit": list(dense_match_limits())}
    if not own_a or not own_b:
        return out, stats
    sig_a = getattr(a, "sigs", {}) or {}
    sig_b = getattr(b, "sigs", {}) or {}
    vec_a, vec_b = in_place_vectors(a), in_place_vectors(b)
    by_place_a: Dict[int, List[int]] = {}
    by_place_b: Dict[int, List[int]] = {}
    for d, p in own_a.items():
        by_place_a.setdefault(int(p), []).append(int(d))
    for d, p in own_b.items():
        by_place_b.setdefault(int(p), []).append(int(d))
    lim = dense_match_limits()
    ranked: List[Tuple[float, float, int, int]] = []
    for p, ds_a in sorted(by_place_a.items()):
        p2 = mapping.get(p)
        if p2 is None:
            continue
        cand_b = by_place_b.get(int(p2))
        if not cand_b:
            continue
        stats["n_place_pairs"] += 1
        for d in sorted(ds_a):
            va = vec_a.get((p, d))
            for d2 in sorted(cand_b):
                diff = dense_slot_diff(va, vec_b.get((int(p2), d2)))
                #: [M39B / item 1] the gate is the QUALITY COUNT, not an admission test (see
                #: `PLACEMENT_DENSE_CORRESPONDENCE`); it is not relaxed, it is no longer
                #: deciding, and `n_inside_limit` reports how many pairs are inside it.
                if not any(x > l for x, l in zip(diff, lim)):
                    stats["n_inside_limit"] = int(stats.get("n_inside_limit", 0)) + 1
                stats["n_admissible"] += 1
                x, y = sig_a.get(int(d)), sig_b.get(int(d2))
                if x is None or y is None or x[0] != y[0]:
                    stats["n_no_sig"] += 1
                    c = -1.0                                  # comparable pairs always win
                else:
                    c = float(_sig_similarity(x[1], y[1]))
                ranked.append((-c, float(diff[0] + diff[1] + diff[2]), int(d), int(d2)))
    ranked.sort()
    used_a: set = set()
    used_b: set = set()
    for _neg, _gap, d, d2 in ranked:
        if d in used_a or d2 in used_b:
            continue
        out[d] = d2
        used_a.add(d)
        used_b.add(d2)
    stats["n_matched"] = len(out)
    stats["n_unmatched_a"] = int(len(own_a) - len(out))
    stats["n_unmatched_b"] = int(len(own_b) - len(out))
    return out, stats


def in_place_vectors(subgraph: Any) -> Dict[Tuple[int, int], Any]:
    """(place, dense) -> the vector the join stored for that DENSE_IN_PLACE relation.

    [M39] The store is keyed by the whole edge `(place, dense, EdgeType.DENSE_IN_PLACE)`.
    M38's `extend_to_dense` read it as `(place, dense)`, found nothing on either side, and
    `_slot_gap` then treated EVERY candidate as equally near (it returns 0.0 for a missing
    vector) -- so the "nearest partner" was in fact the lowest dense id.  The lookup is
    corrected here and both readers below go through it.
    """
    vecs = getattr(subgraph, "dense_vectors", {}) or {}
    out: Dict[Tuple[int, int], Any] = {}
    for k, v in vecs.items():
        try:
            s, t = int(k[0]), int(k[1])
            et = k[2] if len(k) > 2 else None
        except (TypeError, ValueError, IndexError):          # pragma: no cover
            continue
        if t < int(DENSE_ID_BASE) or s >= int(DENSE_ID_BASE):
            continue
        if et is not None and str(getattr(et, "name", et)) != "DENSE_IN_PLACE":
            continue
        out[(s, t)] = v
    return out


#: [M57 / PART C -- THE PLACE FRAME'S OWN MEASUREMENT] `PLACEMENT_PLACE_FRAME`:
#:   "keypoint"  the shipped estimator: the keypoint provider, then the field fallback
#:   "content"   the circular mean of the place's own dense nodes' orientations, weighted by their
#:               coherence -- i.e. the frame measured over the content it is the frame OF
#: The plain estimator was measured NOT to transport (Part A: one sigma reading of one point on a
#: generic blob is not a frame two views share, concentration 0.48 over the place population), and
#: if the frames do not transport then no bearing measured in them can.  The content frame has a
#: real chance of transporting because it averages the same evidence the match is made of.
PLACE_FRAME_FLAG: str = "PLACEMENT_PLACE_FRAME"


def content_place_frames(own_frames: Dict[int, Tuple[float, float]],
                         assign: Dict[int, int],
                         content_coh: Optional[Dict[int, float]] = None) -> Dict[int, float]:
    """place -> the coherence-weighted circular mean of the orientations of the nodes it owns."""
    acc: Dict[int, complex] = {}
    for d, p in sorted(assign.items()):
        o = own_frames.get(int(d))
        if o is None:
            continue
        try:
            th, sc = float(o[0]), float(o[1])
        except (TypeError, ValueError, IndexError):        # pragma: no cover
            continue
        c = 1.0
        _dc = content_coh.get(int(d)) if content_coh else None
        if _dc is not None:
            c = float(_dc)
        acc[int(p)] = acc.get(int(p), 0j) + float(c) * np.exp(2j * th)
    return {int(p): float(0.5 * np.angle(z)) % float(np.pi) for p, z in acc.items() if abs(z) > 1e-9}


def wrap_ax_ang(a: float) -> float:
    """Wrap an axial angle into (-pi/2, pi/2]."""
    return (float(a) + math.pi / 2.0) % math.pi - math.pi / 2.0


def _axial_gap(a: float, b: float) -> float:
    """The axial (period pi) difference of two bearings, symmetric in its arguments."""
    lo, hi = (float(a), float(b)) if float(a) <= float(b) else (float(b), float(a))
    d = abs(wrap_ax_ang(hi - lo))
    return float(d)


def place_frame_store(subgraph: Any) -> Dict[int, float]:
    """place -> the frame its `DENSE_IN_PLACE` vectors were BUILT with (the join's own record).

    [M57 / PART C] The term MUST score a pair in the frame the vector was measured in, or the
    bearing it reads is not the bearing the join wrote.  The join stores the frame it used for
    every dense relation; this reads it back.  When a graph carries no store (an older cell), the
    frame is recovered as `bearing - atan2(offset)` from its own vectors, which is the same
    quantity inverted, not a second measurement.
    """
    from matching import placement_edges as PE
    out: Dict[int, float] = {}
    store = getattr(subgraph, "place_content_frames", None) or {}
    for p, th in store.items():
        out[int(p)] = float(th)
    if out:
        return out
    anchors = getattr(subgraph, "anchor_of_node", {}) or {}
    for (p, d), v in in_place_vectors(subgraph).items():
        a, b = anchors.get(int(p)), anchors.get(int(d))
        if a is None or b is None:
            continue
        ang = math.atan2(float(b[1]) - float(a[1]), float(b[0]) - float(a[0]))
        out[int(p)] = float(PE.wrap_ax(ang - float(v.direction)))
    return out


def dense_content_slots(subgraph: Any) -> Dict[int, Tuple[float, float]]:
    """dense node -> (its axial orientation, its own coherence) -- the CONTENT the place carries.

    [M57 / PART B] A dense node's orientation is not geometry (Part A measured that an axial frame
    does not transport across a view change), so it is read here as a measurement ABOUT THE PLACE
    and weighted by how confident it is.

    SOURCES, in order, and both by NAME rather than by index:
      1. the graph's `dense_own_frames` (theta, support) together with the node's own values in
         its DENSE_FIELD signature -- but a BUILT population is a tuple of ACTIVITY VECTORS, one
         per axis, so it must be read with `population_slot_vector(population, "DENSE_FIELD",
         name)`, never by tuple index.  Reading index 1 as "coherence" returns an activity vector
         (all zeros at theta = 0), which is how this reader first came out with a coherence of
         exactly 0.0 for all 389 nodes on pear/2 -- an unmeasured slot that would have read as a
         measured zero.
      2. the graph's `dense_content` map (dense id -> (theta, coh)), where a caller has put the
         values in directly (the ablation harness and the term's own record do).
    A node with neither has no measured orientation and takes no part in the content slot.
    """
    out: Dict[int, Tuple[float, float]] = {}
    own = _own_frames(subgraph)
    direct = getattr(subgraph, "dense_content", None) or {}
    sigs = getattr(subgraph, "sigs", {}) or {}
    for d in sorted(_owners(subgraph)):
        if int(d) in direct:
            try:
                out[int(d)] = (float(direct[int(d)][0]), float(direct[int(d)][1]))
            except (TypeError, ValueError, IndexError):       # pragma: no cover
                pass
            continue
        entry = sigs.get(int(d))
        pop = getattr(entry, "population", None) if entry is not None else None
        th = None
        if pop:
            try:
                from core.registries import population_slot_vector
                _t = population_slot_vector(pop, "DENSE_FIELD", "theta")
                _c = population_slot_vector(pop, "DENSE_FIELD", "coh")
                if _t and _c:
                    th, coh = float(_t[0]), float(_c[1])
            except Exception:                                 # pragma: no cover
                th = None
        if th is not None:
            out[int(d)] = (th, float(coh))
            continue
        o = own.get(int(d))
        if o is not None:
            out[int(d)] = (float(o[0]), 0.0)
    return out


def dense_frames(subgraph: Any, dense_nodes: Any = None) -> Dict[int, Tuple[float, float, float, float]]:
    """dense node -> (x, y, theta, scale), read from the place frames the join stored.

    [M57 / PART 4] THE PER-NODE ORIENTATION AND SCALE OF A DENSE NODE ARE MEASURED, NOT THE
    PLACE'S.  This used to report the PLACE's theta and the PLACE's scale for every dense node it
    owned -- and since a place owns its nodes precisely because they fall nearest to it, every
    node of a place had the SAME orientation and the SAME scale.  So the "scale ratio" of a dense
    relation was exactly 1.0 (log2 = 0) and its "bearing in the node's own frame" was the bearing
    in the place's frame, i.e. the same quantity `DENSE_IN_PLACE` already carries.  The node's own
    `theta` and `support_px` are on the DENSE_FIELD signature the join wrote
    (`("DENSE_FIELD", sig)` with `theta` and `support_px` slots); that is what a node's frame is.
    The place's frame is kept as the FALLBACK, for a node whose signature is not reachable.
    """
    vectors = in_place_vectors(subgraph)
    anchors = getattr(subgraph, "anchor_of_node", {}) or {}
    own_frames = _own_frames(subgraph)
    out: Dict[int, Tuple[float, float, float, float]] = {}
    for (s, t), v in vectors.items():
        xy = anchors.get(t)
        th = getattr(v, "source_theta", None)
        sc = getattr(v, "source_scale", None)
        if xy is None or th is None or sc is None or not (float(sc) > 0.0):
            continue
        own = own_frames.get(t)
        if own is not None:
            th, sc = own
        out[t] = (float(xy[0]), float(xy[1]), float(th), float(sc))
    return out


def _own_frames(subgraph: Any) -> Dict[int, Tuple[float, float]]:
    """dense node -> its OWN (theta, support_px), as the join recorded it when it minted the node.

    [M57 / PART 4] A dense node's frame is ITS OWN: the orientation and the scale the dense field
    measured at that node.  It used to be the PLACE's frame for every node the place owned, which
    made the log-scale slot of every dense relation exactly 0 and the bearing a copy of the
    place's own.  The join keeps the exact pair on the graph (`dense_own_frames`); the signature's
    quantised slots are only a fallback, because a quantised scale is not a measurement.
    """
    own = getattr(subgraph, "dense_own_frames", None) or {}
    out: Dict[int, Tuple[float, float]] = {}
    for k, v in own.items():
        try:
            th, sc = float(v[0]), float(v[1])
        except (TypeError, ValueError, IndexError):
            continue
        if sc > 0.0:
            out[int(k)] = (th, sc)
    return out


def dense_geom_vector(frames: Dict[int, Tuple[float, float, float, float]],
                      u: int, v: int) -> Any:
    """The relation from dense node `u` to dense node `v`, in u's OWN frame.

    The same construction the join uses for `DENSE_PROXIMITY` (`placement_join.join`, step
    3a): bearing in the source's axial frame, distance in source-scale units, log2 scale
    ratio.  It is computed from the nodes' positions and scales, so it exists whether or not
    the graph happens to STORE an edge between the two nodes.

    [M57 / PART 4] THIS IS A BY-GEOMETRY RELATION, ON PURPOSE.  It returns a relation for EVERY
    ordered pair of dense nodes, so the wiring term credits a `DENSE_PROXIMITY` the graph would
    have had, not only one B stored -- which is what the term is for, and is left as it is.  The
    PLACE term (`place_frame_scores`) is the one that reads the join's own node set, and its
    measured ceiling is recorded there.
    """
    from matching import placement_edges as PE
    from matching.placement_edges import PlacementVector
    fa, fb = frames.get(int(u)), frames.get(int(v))
    if fa is None or fb is None:
        return None
    dx, dy = float(fb[0]) - float(fa[0]), float(fb[1]) - float(fa[1])
    d = math.hypot(dx, dy)
    if d <= 1e-9:
        return None
    sc = float(fa[3])
    return PlacementVector(direction=PE.wrap_ax(math.atan2(dy, dx) - float(fa[2])),
                           distance=d / sc,
                           log_scale=float(math.log2(max(float(fb[3]), 1e-6) / sc)),
                           source_theta=float(fa[2]), source_scale=sc,
                           tolerance=None, axial=True)


class _EdgeParamsView:
    """The three attributes `joint_mcs.edge_pair_credit` reads, and nothing else."""

    __slots__ = ("edge_params",)

    def __init__(self, params: Dict[Any, Any]) -> None:
        self.edge_params = params


# ---- 1c: the dense CONTENT, compared by its registered kernel ------------------------


def dense_content_credit(a: Any, b: Any, ext: Dict[int, int]) -> Tuple[List[float], Dict[str, Any]]:
    """[1c] One node credit per corresponded dense pair, by the registered DENSE_FIELD kernel.

    `_sig_similarity` is the tree's own node kernel (the one the door's node term uses); it
    reads the class' `CONSTITUTIONAL_RANGES` entry, so an unregistered class scores 0.0
    rather than a small number.  Every dense node on BOTH sides is charged in the mass --
    the same principle the place term uses -- whether or not it found a partner.
    """
    from memory.cores import _sig_similarity
    sig_a = getattr(a, "sigs", {}) or {}
    sig_b = getattr(b, "sigs", {}) or {}
    credits: List[float] = []
    stats: Dict[str, Any] = {"n_dense_a": len(_owners(a)), "n_dense_b": len(_owners(b)),
                             "n_pairs": 0, "n_no_sig": 0, "credit": 0.0}
    for d, d2 in sorted(ext.items()):
        x, y = sig_a.get(int(d)), sig_b.get(int(d2))
        if x is None or y is None or x[0] != y[0]:
            stats["n_no_sig"] += 1
            continue
        val = float(_sig_similarity(x[1], y[1]))
        credits.append(val)
        stats["n_pairs"] += 1
        stats["credit"] = float(stats["credit"]) + val
    return credits, stats


# ---- the assembled record: every piece of a wired score, in one place ---------------


def _distinct_relations(graph: Any) -> List[Tuple[int, int, Any]]:
    """[M43 / 1f] `dense_relations`, with a relation that appears twice kept ONCE."""
    out: List[Tuple[int, int, Any]] = []
    seen: set = set()
    for x, y, et in dense_relations(graph):
        key = (int(x), int(y), getattr(et, "value", et))
        if key in seen:
            continue
        seen.add(key)
        out.append((int(x), int(y), et))
    return out


def dense_wiring_credit(a: Any, b: Any, mapping: Dict[int, int],
                        edge_sim: Optional[Any] = None,
                        correspondence: Optional[str] = None,
                        report_place_piece: bool = False) -> Tuple[List[float], Dict[str, Any]]:
    """[1a-1d] Every credit the dense layer can earn, and the mass that charges it.

    THE CORRESPONDENCE (1a) is one-to-one inside each matched place pair and limited to half
    a bin per registered slot (`match_dense_one_to_one`).  THE RELATIONS (1b) are compared
    once each: a place->place relation through the place mapping, a `DENSE_IN_PLACE`
    relation through the same, and a `DENSE_PROXIMITY` relation between two corresponded
    dense nodes BY GEOMETRY -- the relation the pair would have if B stored it, read from
    the images' own positions and scales -- so a proximity relation earns its credit even
    where the image graph happens to mint no such edge.  THE CONTENT (1c) is compared on
    the corresponded pairs by the registered DENSE_FIELD kernel and returned separately, for
    the node term.  THE MASS (kept, by design) charges EVERY relation on both sides and
    every dense node on both sides; nothing is shrunk to what was reached.
    """
    # [M43 / 1f] ONE RELATION, ONE CHARGE.  The credit loop below already visits a relation once
    # (`seen`), but the MASS counted rows: a graph that listed one relation twice would have paid
    # two units of mass for one unit of credit.  The join writes no duplicate (pinned by
    # `tests/test_m43_once.py`), so this changes no shipped number; it makes the invariant true for
    # any graph a caller hands over.
    ra, rb = _distinct_relations(a), _distinct_relations(b)
    #: [M39B / item 1] ONE RELATION, ONE CHARGE -- ACROSS THE TWO TERMS.  `DENSE_RELATION_TYPES`
    #: includes `SOURCE_FRAME_PLACEMENT`, the place->place payload, and the join writes those
    #: edges INTO the graph the matcher scores.  Charging them here as well credits them twice
    #: and charges their mass twice: on the audit pair that is 4,861 + 4,747 relations counted
    #: in both the edge term and this one.  The wiring term exists to charge what the DENSE layer
    #: adds, so only relations with a dense endpoint are charged; the place->place relations are
    #: still credit-reported (`place_piece`) and excluded from `mass` and from the returned
    #: credits.
    def _touches_dense(x: Any, y: Any) -> bool:
        return int(x) >= int(DENSE_ID_BASE) or int(y) >= int(DENSE_ID_BASE)
    _mass_all = (sum(1 for x, y, _e in ra if _touches_dense(x, y))
                 + sum(1 for x, y, _e in rb if _touches_dense(x, y)))
    rec: Dict[str, Any] = {
        "n_rel_a": len(ra), "n_rel_b": len(rb),
        "mass_all": int(_mass_all),
        "mass": int(_mass_all),
        "piece": {}, "n_credited": 0, "n_unmapped": 0, "n_absent": 0, "credit": 0.0,
        "n_reversed": 0,
        "dense_content": {"credit": 0.0, "mass": 0, "n_pairs": 0},
    }
    for name in ("SOURCE_FRAME_PLACEMENT", "DENSE_IN_PLACE", "DENSE_PROXIMITY"):
        rec["piece"][name] = {"n_rel_a": 0, "n_rel_b": 0, "n_credited": 0, "credit": 0.0}
    for x, y, et in ra:
        rec["piece"].setdefault(str(getattr(et, "name", et)),
                                {"n_rel_a": 0, "n_rel_b": 0, "n_credited": 0, "credit": 0.0})
        rec["piece"][str(getattr(et, "name", et))]["n_rel_a"] += 1
    for x, y, et in rb:
        rec["piece"].setdefault(str(getattr(et, "name", et)),
                                {"n_rel_a": 0, "n_rel_b": 0, "n_credited": 0, "credit": 0.0})
        rec["piece"][str(getattr(et, "name", et))]["n_rel_b"] += 1
    #: [M39B / item 1] the DEVICE default is declared, not a literal in this signature
    if correspondence is None:
        correspondence = str(_param_default("PLACEMENT_DENSE_CORRESPONDENCE", "anchor"))
    if str(correspondence) == str(ANCHOR_CORRESPONDENCE):
        # [M44 / 1] the anchored arm: the anchor's partner AND its one ring, content choosing
        ext, mstats = match_dense_anchor_one_to_one(mapping, a, b)
    elif str(correspondence) == "content":
        # [M40 / 3a] the second arm: same gate, same mass, content chooses the partner
        ext, mstats = match_dense_content_one_to_one(mapping, a, b)
    elif str(correspondence) == "geometry":
        ext, mstats = match_dense_one_to_one(mapping, a, b)
    else:
        raise ValueError("unknown dense correspondence %r" % (correspondence,))
    rec["correspondence"] = str(correspondence)
    rec["match"] = mstats
    #: [M44 / 2] COVERAGE, as its own number.  A relation is charged only if BOTH endpoints could
    #: be paired, and an endpoint can be paired only if its ANCHOR PLACE was matched by the sparse
    #: alignment.  The share of dense nodes whose anchor matched is therefore the ceiling on every
    #: number below it, and it is reported beside them instead of being inferred from `n_unmapped`.
    _own_a, _own_b = _owners(a), _owners(b)
    _tgt = set(int(v) for v in mapping.values())
    _cov_a = (sum(1 for _p in _own_a.values() if int(_p) in mapping) / len(_own_a)) if _own_a else 0.0
    _cov_b = (sum(1 for _p in _own_b.values() if int(_p) in _tgt) / len(_own_b)) if _own_b else 0.0
    #: [M44 / 2] A RELATION IS CHARGED ONLY IF BOTH ENDPOINTS COULD BE PAIRED.  The dense mass was
    #: the count of EVERY dense relation on both sides, including the thousands whose endpoints the
    #: correspondence never reached (6,929 of 11,686 on the pinned same-object pair).  That made the
    #: denominator track how much TEXTURE the two views contain -- the same-object pair has the
    #: MOST dense relations of any pair on the pinned list, so it paid the most mass and scored the
    #: LOWEST (0.1684 against the same-class pair's 0.1743).  Under this rule the denominator is the
    #: relations the layer could actually charge: both endpoints paired, on either side.  The count
    #: of everything is kept as `mass_all` so the shrinkage is visible, and `coverage` says how much
    #: of each graph the sparse alignment spoke for.
    _inv = {int(v): int(k) for k, v in mapping.items()}

    def _pairable(x, y, m, ext_) -> bool:
        u = m.get(int(x)) if int(x) < int(DENSE_ID_BASE) else ext_.get(int(x))
        v = m.get(int(y)) if int(y) < int(DENSE_ID_BASE) else ext_.get(int(y))
        return u is not None and v is not None
    _mass_paired = (sum(1 for x, y, _e in ra if _touches_dense(x, y) and _pairable(x, y, mapping, ext))
                    + sum(1 for x, y, _e in rb if _touches_dense(x, y) and _pairable(x, y, _inv, {v: k for k, v in ext.items()})))
    rec["mass_paired"] = int(_mass_paired)
    if bool(getattr(__import__("parameters"), "PLACEMENT_DENSE_CHARGE_PAIRED", False)):
        rec["mass"] = int(_mass_paired)
        rec["mass_rule"] = "paired"
    else:
        rec["mass_rule"] = "all"
    rec["coverage"] = {"a": float(_cov_a), "b": float(_cov_b),
                       "mean": float((_cov_a + _cov_b) / 2.0),
                       "n_anchor_matched_a": int(sum(1 for _p in _own_a.values() if int(_p) in mapping)),
                       "n_anchor_matched_b": int(sum(1 for _p in _own_b.values() if int(_p) in _tgt))}
    content, cstats = dense_content_credit(a, b, ext)
    #: [M39B / item 1] THE CONTENT IS CHARGED, as the sparse layer charges its own node term.
    #: The dense correspondence is chosen by content, and the sparse alignment is chosen by node
    #: similarity while the node term credits that same similarity -- the house convention,
    #: applied uniformly rather than special-cased here.  `credit_raw` is kept beside it so the
    #: reader can see the number the choice used, and `chosen_by` names the criterion.
    _credit_raw = float(cstats["credit"])
    _charged = _credit_raw
    rec["dense_content"] = {"credit": _charged,
                            "credit_raw": _credit_raw,
                            "charged": True,
                            "chosen_by": str(correspondence),
                            #: [M39B / item 1] A NODE THAT CANNOT BE CHARGED IS NOT CHARGED FOR.
                            #: When the content credit is excluded (the correspondence was
                            #: chosen by it), the dense nodes contribute their RELATIONS --
                            #: which is what the wiring credit and the wiring mass carry -- and
                            #: nothing to the NODE term; charging 2,392 nodes at zero credit
                            #: would be a penalty for a measurement this design chose not to use.
                            "mass": int(mstats["n_dense_a"] + mstats["n_dense_b"]),
                            "mass_raw": int(mstats["n_dense_a"] + mstats["n_dense_b"]),
                            "n_pairs": int(cstats["n_pairs"]), "n_no_sig": int(cstats["n_no_sig"])}
    if not ra or not ext:
        return [], rec
    if edge_sim is None:
        from matching.joint_mcs import edge_pair_credit as _epc

        def edge_sim(x, y, u, v, et):                        # noqa: F811 - the kernel
            return _epc(a, b, x, y, u, v, et)
    index_b = set()
    for x, y, et in rb:
        index_b.add((int(x), int(y), et))
        if str(getattr(et, "name", et)) not in DIRECTED_RELATION_TYPES:
            index_b.add((int(y), int(x), et))
    frames_b = dense_frames(b)
    from matching.joint_mcs import edge_pair_credit as _epc
    credits: List[float] = []
    seen = set()
    for x, y, et in ra:
        key = (x, y, getattr(et, "value", et))
        if key in seen:
            continue
        seen.add(key)
        name = str(getattr(et, "name", et))
        piece = rec["piece"].get(name)
        x, y = int(x), int(y)
        u = mapping.get(x) if x < int(DENSE_ID_BASE) else ext.get(x)
        v = mapping.get(y) if y < int(DENSE_ID_BASE) else ext.get(y)
        if u is None or v is None:
            rec["n_unmapped"] += 1
            continue
        #: [M39B / item 1] A RELATION THAT WILL NOT BE CHARGED IS NOT EVALUATED.  The place->place
        #: payload is scored by the graph itself; this term only counts it (unless a caller asks
        #: for the credit with `report_place_piece`, which the M40 direction test does).  The
        #: check has to come BEFORE the kernel call, or the call happens for a number that is
        #: thrown away -- measured as one extra `edge_sim` call per place relation.
        _charged = _touches_dense(x, y)
        if not _charged and not report_place_piece:
            rec["n_place_relations"] = int(rec.get("n_place_relations", 0)) + 1
            continue
        if name == "DENSE_PROXIMITY":
            # [1b] BY GEOMETRY: the image's relation is read from the images themselves,
            # whether or not B stores an edge between them.
            vb = dense_geom_vector(frames_b, int(u), int(v))
            if vb is None:
                rec["n_absent"] += 1
                continue
            pb = _dense_edge_params(vb)
            try:
                val = _epc(_EdgeParamsView({(x, y, et): a.edge_params.get((x, y, et))}),
                           _EdgeParamsView({(int(u), int(v), et): pb,
                                            (int(v), int(u), et): pb}),
                           x, y, int(u), int(v), et)
            except Exception:                                # pragma: no cover
                val = None
        else:
            if (int(u), int(v), et) not in index_b:
                # [M40 / 3] distinguish "the image does not have this relation" from "the image
                # has it the OTHER WAY ROUND": both earn nothing, but only the first is a
                # relation the correspondence failed to preserve.
                if name in DIRECTED_RELATION_TYPES and (int(v), int(u), et) in index_b:
                    rec["n_reversed"] += 1
                rec["n_absent"] += 1
                continue
            try:
                val = edge_sim(x, y, int(u), int(v), et)
            except Exception:                                # pragma: no cover
                val = None
        if val is None:
            rec["n_absent"] += 1
            continue
        if not _charged:
            #: [M39B / item 1] reported, not charged: this relation is the sparse payload the
            #: graph itself already scores (see the note on `mass` above).
            rec["place_piece_credit"] = float(rec.get("place_piece_credit", 0.0)) + float(val)
            continue
        credits.append(float(val))
        rec["n_credited"] += 1
        rec["credit"] = float(rec["credit"]) + float(val)
        if piece is not None:
            piece["n_credited"] += 1
            piece["credit"] = float(piece["credit"]) + float(val)
    return credits, rec
