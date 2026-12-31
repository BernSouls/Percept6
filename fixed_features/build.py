"""Build one view graph without loading the episode or matching pipeline.

Build G: ``orchestration/binder.py`` is deleted.  The binder used to mint
pattern nodes AND emit ~500k candidate typed edges per view (~98% discarded);
``matching/m70/`` never consumed those edges -- it reads only

* ``subgraph.anchor_of_node`` (anchor positions of place-lens nodes),
* ``node_positions`` (the read-only side-car for higher-tier nodes), and
* ``sigs`` (landmark family + corner/junction/termination/border-ownership
  flags, via the signature provider).

This builder therefore keeps the binder's NODE-MINTING choreography exactly
(same detections, same order, same dedupe, same position gate -- so node ids,
anchors, positions and signatures are unchanged) and simply never builds
edges.  ``subgraph.edges`` / ``edge_params`` / ``weights`` come back empty.
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from contracts.graph_types import Subgraph


@dataclass
class ImageGraph:
    """One image's graph, in the exact types the matcher consumes."""

    name: str
    #: the pipeline's situation window (core.graph_types.Subgraph)
    subgraph: Subgraph
    #: node id -> (lens_type, TypedSignature)   (the SignatureProvider view)
    sigs: Dict[int, Tuple[str, Any]]
    #: node id -> observation anchor it was first bound from
    node_anchor: Dict[int, Any]
    #: [v2.2] node id -> (x, y) position recorded for EVERY graph node
    #: (including higher-tier detections that have no `anchor_of_node` entry).
    #: Read-only side-car: never mutates `subgraph.anchor_of_node`.
    node_positions: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    #: per-lens detection counts: raw V1, after surround suppression, higher
    det_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    #: the lenses of the higher tier that were skipped (empty declared input)
    skipped_lenses: List[str] = field(default_factory=list)
    #: number of T-junction sites the observation handed to the writer
    n_t_junctions: int = 0
    #: [Build C1] read-only observation geometry side-cars: T-junction contact
    #: points ``(x, y, confidence)`` and 3D-vertex / corner junctions
    #: ``(subtype, x, y, confidence)`` with subtype in {"Y","L","ARROW"}.
    t_junction_positions: List[Tuple[float, float, float]] = field(default_factory=list)
    vertex_junction_positions: List[Tuple[str, float, float, float]] = field(default_factory=list)
    n_vertex_junctions: int = 0
    #: (lens, anchor, z, Detection.scale) of every V1 detection kept after
    #: surround suppression -- the two Detection fields the old CO_LOCATED
    #: writer read (kept as a measurement side-car).
    v1_dets: List[Tuple[str, Any, float, Any]] = field(default_factory=list)
    seconds: float = 0.0


def _t_junction_sidecar(records: Sequence[Any]) -> List[Tuple[float, float, float]]:
    """Finite ``(x, y, confidence)`` contact points from observation T records."""
    out: List[Tuple[float, float, float]] = []
    for rec in records or ():
        try:
            if isinstance(rec, (tuple, list)) and len(rec) >= 3:
                pt = rec[2]
                conf = float(rec[3]) if len(rec) > 3 else 1.0
            else:
                continue
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(conf):
            out.append((x, y, conf))
    out.sort(key=lambda r: (round(r[1], 6), round(r[0], 6), -round(r[2], 9)))
    return out


def _vertex_junction_sidecar(records: Sequence[Any]
                             ) -> List[Tuple[str, float, float, float]]:
    """Finite ``(subtype, x, y, confidence)`` records from the observation."""
    out: List[Tuple[str, float, float, float]] = []
    for rec in records or ():
        try:
            if isinstance(rec, (tuple, list)) and len(rec) >= 3:
                subtype = str(rec[0]).upper()
                pt = rec[1]
                conf = float(rec[2])
            else:
                continue
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        if subtype not in ("Y", "L", "ARROW"):
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(conf):
            out.append((subtype, x, y, conf))
    out.sort(key=lambda r: (round(r[2], 6), round(r[1], 6),
                            r[0], -round(r[3], 9)))
    return out


def _remember_position(cg: Any, nid: int, det: Any,
                       positions: Optional[Dict[Any, Tuple[float, ...]]]) -> None:
    """Record ``det``'s (x, y) on node ``nid`` -- the old binder's gate, kept.

    A detection that measured its own place (``_place_pos``) wins.  Otherwise
    the step position map is consulted ONLY for place lenses while the place
    layer is on, so a folded attribute node (one signature class standing for
    dozens of locations) is never pinned to whichever anchor sorted first.
    First write wins downstream (ConceptGraph), exactly as before.
    """
    p = getattr(det, "_place_pos", None)
    if p is None:
        if positions is None:
            return
        from contracts.place_key import is_place_lens, place_layer_on
        k = str(getattr(det, "k", "") or "")
        if k and not (place_layer_on() and is_place_lens(k)):
            return
        p = positions.get(getattr(det, "alpha", None))
    if p is not None:
        cg.note_pattern_node_position(nid, p)


def build_graph(image: np.ndarray, name: str = "",
                record_co_located: bool = True, *,
                n_steps: int = 1,
                trace: Optional[Dict[str, Any]] = None) -> ImageGraph:
    """Observe, settle, suppress, mint pattern nodes, and read one view.

    ``n_steps`` [STAGE 6 / 0a] THE MULTI-STEP ROUTE.  With ``n_steps = N > 1``
    the SAME image is presented N times (t = 0 .. N-1) to ONE ConceptGraph /
    SettleLoop; between presentations the writer closes the step with
    ``ConceptGraph.step_28_update_edges`` (a no-op now that no edges are
    written, kept so the multi-step contract is unchanged).  The graph read
    out is the LAST presentation's window, exactly as the single-step route
    reads its one step.  ``n_steps = 1`` is the single-step route, unchanged.

    ``trace``: a dict the caller owns; filled with the last step's working
    objects (observation, concept graph, detections, the position maps, node
    ids).  Diagnostics only.  (The pre-Build-G ``binder`` / ``channels_by_step``
    trace keys are gone with the binder.)

    ``record_co_located`` is accepted for backward compatibility and ignored:
    the CO_LOCATED edge writer it instrumented was deleted with the binder;
    ``co_located_raw`` is no longer produced.
    """
    import contracts._text as P
    from contracts.concept_graph import ConceptGraph
    from contracts.hashing import _detection_sort_key
    from contracts.place_key import sig_hash_of
    from fixed_features.settle import SettleLoop
    from fixed_features.higher import HigherLensTier, _HIGHER_LENS_OUTPUT_SORTED
    from fixed_features.observation import derive_anchor_positions, derive_extraction_scale, make_signature_provider, observed_subgraph, surround_suppress
    from fixed_features.derived_common import LENS_DECLARATION_BY_NAME, declared_lens_order, junction_alias, missing_inputs_runs_empty
    from fixed_features.observation_2d import Observation2D

    t_start = time.time()
    n_steps = max(1, int(n_steps))
    t = 0
    cg = ConceptGraph()
    host = HigherLensTier(cg)

    t_junction_positions: List[Tuple[float, float, float]] = []
    vertex_junction_positions: List[Tuple[str, float, float, float]] = []

    # --- node minting (the binder's registration half, without its edges) ---
    # Per-step pattern-presence sets, mirroring the binder's lifecycle:
    #   * V1 patterns are minted for EVERY V1 detection (population folding
    #     per detection, as the binder's dict comprehension did);
    #   * higher-tier patterns are minted once per (lens, hash) per step and
    #     skipped when the pattern is already present as V1 or higher.
    v1_present: set = set()
    higher_present: set = set()
    v1_node_ids: Dict[Any, int] = {}
    higher_node_ids: Dict[Any, int] = {}

    def _mint_v1(dets_sorted, positions) -> Dict[Any, int]:
        node_ids: Dict[Any, int] = {}
        for d in dets_sorted:
            node_ids[d] = cg.get_or_create_pattern_node(
                d.k, sig_hash_of(d), signature=d.sigma)
        for d, nid in node_ids.items():
            cg.note_pattern_node_anchor(nid, d.alpha)
        # Delayed position pass (the binder assigned its step map only after
        # minting V1 nodes; capturing inline would read the previous step).
        for d, nid in node_ids.items():
            _remember_position(cg, nid, d, positions)
        return node_ids

    def _mint_higher(dets, positions) -> None:
        for d in tuple(sorted(set(dets), key=_detection_sort_key)):
            pat = (d.k, sig_hash_of(d))
            if pat in higher_present or pat in v1_present:
                continue
            nid = cg.get_or_create_pattern_node(d.k, pat[1], signature=d.sigma)
            higher_node_ids[d] = nid
            cg.note_pattern_node_anchor(nid, d.alpha)
            _remember_position(cg, nid, d, positions)
            higher_present.add(pat)

    try:
        # 1. observation (the same image at every presentation)
        obs = Observation2D.from_image(image, rich=False)
        # one settle loop for the whole run, as Pipeline keeps one
        loop = SettleLoop()
        for t in range(n_steps):
            if t > 0:
                # Close the previous presentation (weight EMA over edges;
                # no edges are written any more, so this is a no-op walk).
                cg.step_28_update_edges(t - 1)
            v1_present = set()
            higher_present = set()
            v1_node_ids = {}
            higher_node_ids = {}
            # 2. V1 lens tier through the settle route (Pipeline.step,
            #    "Step 2", raw-image branch; Pipeline._settle_loop_step).
            #    `_ap` is the caller-owned map the GABOR runner writes its
            #    tuple anchors into.
            _ap = derive_anchor_positions(obs)
            # [R2/A6 fix] snapshot BEFORE loop.step: step writes lens
            # anchors (Peak/Chain/Corner/EndStopped) into _ap, and
            # aliasing anchor_positions to _ap leaked them into the
            # region-only map (returned in trace, read by the illusory
            # inducer lookup).  derive is pure in obs, so the snapshot
            # equals the pre-A6 fresh derive without recomputing
            # gabor_place_positions.
            anchor_positions = dict(_ap)
            D_raw = loop.step(t, obs, anchor_positions=_ap)
            _lens_positions = _ap

            binder_positions = dict(anchor_positions)
            if _lens_positions:
                binder_positions.update(_lens_positions)
            t_junctions = obs.get_t_junctions()
            _get_vj = getattr(obs, "get_vertex_junctions", None)
            vertex_junctions = (_get_vj() if callable(_get_vj) else [])
            t_junction_positions = _t_junction_sidecar(t_junctions)
            vertex_junction_positions = _vertex_junction_sidecar(
                vertex_junctions)
            extraction_scale = derive_extraction_scale(obs)

            def _merged_positions() -> Dict[Any, Tuple[float, ...]]:
                # The binder's completed step map: the tier's registered
                # positions with the step's own map winning on conflict
                # (the old `note_tier_positions` merge under
                # BINDER_COMPLETE_POSITION_MAP=True).
                merged = dict(anchor_positions)
                merged.update(binder_positions)
                return merged

            # 3. surround suppression
            D_v1: FrozenSet = frozenset(D_raw)
            if P.HIGHER_LENS_ENABLED:
                D_v1 = surround_suppress(
                    frozenset(D_raw), binder_positions,
                    extraction_scale)
            D_bind = set(D_v1)

            # [MISSION 6 / STEP 2] THE TRUE-KEYPOINT PLACES.
            #
            # The layer is added AFTER surround suppression, so it cannot
            # be thinned by a rule written for the tiling lenses, and each
            # detection hands the writer both its own sub-pixel position and
            # its signature.  Dark by default: with FE_KEYPOINTS off nothing
            # below runs and the graph is bit-identical by construction.
            if bool(getattr(P, "FE_KEYPOINTS", False)):
                from fixed_features.keypoints import as_detections as _kp_dets
                _kpd, _kpp = _kp_dets(obs.image_u8 if hasattr(obs, "image_u8")
                                      else image, t=t)
                D_bind |= set(_kpd)
                binder_positions.update(_kpp)

            # 4. mint the V1 pattern nodes (no edges are emitted)
            _v1_sorted = tuple(sorted(D_bind, key=_detection_sort_key))
            v1_node_ids = _mint_v1(_v1_sorted, binder_positions)
            v1_present = {(d.k, sig_hash_of(d)) for d in _v1_sorted}

            # 5. higher lens tier (transcription of Pipeline.step's tier loop)
            tier_dets: Dict[str, List[Any]] = {}
            skipped: List[str] = []
            if P.HIGHER_LENS_ENABLED:
                by_k: Dict[str, List[Any]] = defaultdict(list)
                for d in sorted(D_bind, key=_detection_sort_key):
                    by_k[d.k].append(d)
                lens_dets: List[Any] = []
                for lens_name in declared_lens_order():
                    decl = LENS_DECLARATION_BY_NAME[lens_name]
                    if decl.missing_inputs(by_k):
                        skipped.append(lens_name)
                        tier_dets[lens_name] = []
                        continue
                    # [FIX-5/FF-2] Contour reads the MERGED position map
                    # (tier registrations + step map), not binder_positions
                    # alone: orientation anchors registered by the tier
                    # itself were invisible to the geometric fallbacks.
                    out = host._run_higher_lens(
                        lens_name, t, cg, None,
                        (binder_positions if lens_name == "Junction"
                         # [B1/FF-1] CurveComplex reads the same merged
                         # map as Contour: its member/footprint anchors
                         # are tier-registered CONTOUR_PEAK anchors that
                         # the step map alone does not carry.
                         else (_merged_positions() if lens_name in ("Contour", "CurveComplex")
                               else anchor_positions)),
                        by_k, extraction_scale, obs)
                    out = (out if not _HIGHER_LENS_OUTPUT_SORTED[lens_name]
                           else sorted(out, key=_detection_sort_key))
                    tier_dets[lens_name] = out
                    # [M60 / PART 2b] The POST-RUN half of the gate.  The
                    # declared-input check above cannot see a lens that ran on
                    # a populated kind and then discarded everything inside --
                    # which is exactly what Contour and Junction did while the
                    # mission believed only CurveComplex was skipped.  A lens
                    # that consumed input and emitted nothing is named here.
                    _ran_empty = missing_inputs_runs_empty(
                        {k: by_k.get(k, []) for k in decl.reads}, len(out))
                    if _ran_empty is not None:
                        skipped.append("%s:RAN_EMPTY" % lens_name)
                    if lens_name != "CurveComplex":
                        if lens_name == "Junction":
                            for d in out:
                                # [B8/FF-22b] a junction family's "Corner"
                                # kind must not enter by_k["Corner"]: that
                                # bucket is CornerLens' kind (class CORNER);
                                # these are class JUNCTION and already reach
                                # readers via the "Junction" alias bucket
                                # below.  Disambiguated at the bucket, not
                                # the kind string (persisted graph vocab;
                                # declarations never read "Corner").
                                if d.k not in ("Junction", "Corner"):
                                    by_k[d.k].append(d)
                            by_k["Junction"].extend(junction_alias(out))
                        else:
                            for d in out:
                                by_k[d.k].append(d)
                    if lens_name in ("EndStopped", "RegionShape", "Polarity",
                                     "TextureBoundary"):
                        lens_dets.extend(out)
                    # --- the mint choreography, per lens (the old binder's
                    # bind_intra_step call sites, minus edge emission) ---
                    if lens_name in ("BorderOwnership", "Surface"):
                        _mint_higher(out, _merged_positions())
                    elif lens_name == "Corner":
                        _mint_higher(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(out), _merged_positions())
                    elif lens_name == "TextureBoundary":
                        _mint_higher(lens_dets, _merged_positions())
                    elif lens_name == "IllusoryContour":
                        for d in out:
                            inds = [r for r in d.rho
                                    if r[0] in ("inducer_1", "inducer_2")]
                            pts = [anchor_positions.get(r[1]) for r in inds]
                            pts = [p for p in pts if p]
                            if len(pts) == 2:
                                anchor_positions[d.alpha] = (
                                    (pts[0][0] + pts[1][0]) / 2.0,
                                    (pts[0][1] + pts[1][1]) / 2.0,
                                    0.0)
                        _mint_higher(out, _merged_positions())
                        _mint_higher(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(tier_dets.get("Corner", []))
                            + list(out), _merged_positions())
                    elif lens_name == "CurveComplex":
                        _mint_higher(out, _merged_positions())
                # [Build Z9.5 F20] unconditional catch-up mint for
                # the accumulated lens_dets: above, they are minted
                # only when TextureBoundary itself runs.  A skipped
                # TextureBoundary (declared inputs missing) left
                # EndStopped/RegionShape/Polarity detections --
                # present in D_bind_all via tier_dets -- with NO
                # pattern nodes minted.  Idempotent via the
                # higher_present/v1_present guards, so the normal
                # path (TextureBoundary ran) is bit-identical.
                _mint_higher(lens_dets, _merged_positions())

        # D_bind_all, in the pipeline's fixed union order
        D_v2 = (list(tier_dets.get("Contour", []))
                + list(tier_dets.get("Junction", []))
                + list(tier_dets.get("Peak", []))
                + list(tier_dets.get("Chain", []))
                + list(tier_dets.get("Corner", []))
                + list(tier_dets.get("IllusoryContour", [])))
        # [A4] unconditional catch-up mint for the D_v2 tier (mirrors
        # the lens_dets catch-up above): pattern nodes for these
        # detections were minted only when their own lens ran in the
        # tier loop, so a skipped lens left Peak/Junction/Chain dets
        # in D_bind_all with no pattern nodes.  Idempotent via the
        # higher_present/v1_present guards in _mint_higher.  Placed
        # AFTER D_v2 is bound (not at the lens_dets catch-up site).
        _mint_higher(D_v2, _merged_positions())
        D_v4 = (list(tier_dets.get("CurveComplex", []))
                + list(tier_dets.get("EndStopped", []))
                + list(tier_dets.get("RegionShape", []))
                + list(tier_dets.get("Polarity", []))
                + list(tier_dets.get("TextureBoundary", []))
                + list(tier_dets.get("ColorBoundary", [])))
        D_bind_all = (set(D_bind)
                      .union(tier_dets.get("BorderOwnership", []))
                      .union(tier_dets.get("Surface", []))
                      .union(D_v2).union(D_v4))

        # 6. the pipeline's situation window
        subgraph = observed_subgraph(
            cg, D_bind_all)
        if t_junction_positions:
            subgraph = replace(
                subgraph,
                t_junctions=frozenset(
                    (round(x, 6), round(y, 6))
                    for x, y, _c in t_junction_positions))
        # [v2.2 fix] keep only LIVE subgraph nodes, exactly like node_anchor
        # above; a pruned/stale ConceptGraph node must not leak into M70.
        node_positions = {int(n): p
                          for n, p in cg.pattern_node_position_map().items()
                          if n in subgraph.nodes}
        # [v2.2 BUG FIX] The ConceptGraph position registry only holds nodes
        # whose minting detection carried its own measured place
        # (`Detection._place_pos`, keypoint/place lenses under
        # FE_PLACE_LAYER).  Fill the missing LIVE nodes from THIS step's own
        # position maps via the node -> anchor registry
        # (`cg.pattern_node_anchor_map()`): the tier-completed map first, then
        # the tier map, then the step map -- first source wins, like the
        # registry.  `subgraph.anchor_of_node` is never touched.
        if len(node_positions) < len(subgraph.nodes):
            _node_anchor = cg.pattern_node_anchor_map()
            _anchor_maps = (_merged_positions(),
                            anchor_positions, binder_positions)
            for _n in subgraph.nodes:
                if int(_n) in node_positions:
                    continue
                _a = _node_anchor.get(_n)
                if _a is None:
                    continue
                for _m in _anchor_maps:
                    _p = _m.get(_a)
                    if _p is not None and len(_p) >= 2:
                        node_positions[int(_n)] = (float(_p[0]), float(_p[1]))
                        break
        if trace is not None:
            trace.update({
                "obs": obs, "cg": cg, "t": t,
                "extraction_scale": extraction_scale,
                "anchor_positions": anchor_positions,
                "binder_positions": binder_positions,
                "step_positions": _merged_positions(),
                "node_positions": node_positions,
                "D_v1": D_v1, "tier_dets": tier_dets,
                "t_junction_positions": list(t_junction_positions),
                "vertex_junction_positions": list(vertex_junction_positions),
                "v1_node_ids": dict(v1_node_ids),
                "higher_node_ids": dict(higher_node_ids),
                "skipped": list(skipped),
            })
    finally:
        pass

    provider = make_signature_provider(cg)
    sigs: Dict[int, Tuple[str, Any]] = {}
    for nid in sorted(subgraph.nodes):
        info = provider(nid)
        if info is not None:
            sigs[nid] = info
    anchor_map = cg.pattern_node_anchor_map()

    counts: Dict[str, Dict[str, int]] = {
        "v1_raw": dict(Counter(d.k for d in D_raw)),
        "v1_kept": dict(Counter(d.k for d in D_v1)),
        "higher": {k: len(v) for k, v in tier_dets.items()},
    }
    return ImageGraph(
        name=name,
        subgraph=subgraph,
        sigs=sigs,
        node_anchor={n: anchor_map.get(n) for n in subgraph.nodes
                     if n in anchor_map},
        node_positions=node_positions,
        det_counts=counts,
        skipped_lenses=skipped,
        n_t_junctions=len(t_junctions or ()),
        t_junction_positions=t_junction_positions,
        vertex_junction_positions=vertex_junction_positions,
        n_vertex_junctions=len(vertex_junction_positions),
        v1_dets=sorted(((d.k, d.alpha, float(d.z), d.scale) for d in D_v1),
                       key=repr),
        seconds=time.time() - t_start,
    )


def without_classes(graph: ImageGraph, classes: Sequence[str]) -> ImageGraph:
    """Return a view with the named signature classes and their edges removed."""
    drop = set(classes)
    sub = graph.subgraph
    nodes = frozenset(n for n in sub.nodes
                      if n not in graph.sigs or graph.sigs[n][1].class_ not in drop)
    edges = frozenset(e for e in sub.edges if e[0] in nodes and e[1] in nodes)

    def restrict(mapping, keys):
        return {k: v for k, v in mapping.items() if k in keys}

    return replace(
        graph,
        subgraph=replace(sub, nodes=nodes, edges=edges,
                         edge_params=restrict(sub.edge_params, edges),
                         weights=restrict(sub.weights, edges),
                         node_weights=restrict(sub.node_weights, nodes),
                         anchor_of_node=restrict(sub.anchor_of_node, nodes),
                         signature_overrides=restrict(sub.signature_overrides, nodes)),
        sigs=restrict(graph.sigs, nodes),
        node_anchor=restrict(graph.node_anchor, nodes),
        node_positions=restrict(graph.node_positions, nodes),
    )
