"""Build one view graph without loading the episode or matching pipeline."""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from core.graph_types import Subgraph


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
    #: binder channel diagnostics (candidates / emitted / dropped per type)
    binder_diag: Dict[str, Dict[str, int]] = field(default_factory=dict)
    #: the lenses of the higher tier that were skipped (empty declared input)
    skipped_lenses: List[str] = field(default_factory=list)
    #: number of T-junction sites the observation handed to the binder
    n_t_junctions: int = 0
    #: [Build C1] read-only observation geometry side-cars: T-junction contact
    #: points ``(x, y, confidence)`` and 3D-vertex / corner junctions
    #: ``(subtype, x, y, confidence)`` with subtype in {"Y","L","ARROW"}.
    t_junction_positions: List[Tuple[float, float, float]] = field(default_factory=list)
    vertex_junction_positions: List[Tuple[str, float, float, float]] = field(default_factory=list)
    n_vertex_junctions: int = 0
    #: raw CO_LOCATED writer measurements (audit A); see ``build_graph``
    co_located_raw: List[Dict[str, Any]] = field(default_factory=list)
    #: (lens, anchor, z, Detection.scale) of every V1 detection handed to the
    #: binder -- the two Detection fields the CO_LOCATED writer reads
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


def _channel_snapshot(binder) -> Dict[str, Any]:
    """Per edge channel: the homeostatic state and the running counters."""
    d = binder.get_diagnostics()
    out = {}
    for et, st in d["channels"].items():
        name = getattr(et, "name", str(et))
        out[name] = {
            "theta": float(st["theta"]), "r_bar": float(st["r_bar"]),
            "candidates": int(d["candidates_by_type"].get(name, 0)),
            "emitted": int(d["emitted_by_type"].get(name, 0)),
        }
    return out


def build_graph(image: np.ndarray, name: str = "",
                record_co_located: bool = True, *,
                n_steps: int = 1,
                trace: Optional[Dict[str, Any]] = None) -> ImageGraph:
    """Observe, settle, suppress, bind and read one uint8 RGB view.

    ``n_steps`` [STAGE 6 / 0a] THE MULTI-STEP ROUTE.  With ``n_steps = N > 1``
    the SAME image is presented N times (t = 0 .. N-1) to ONE ConceptGraph /
    Binder / SettleLoop. Between presentations the writer closes the step in
    this order:
    ``ConceptGraph.step_28_update_edges`` (the weight EMA) and
    ``Binder.finalize_step``.  The graph read out is the LAST presentation's
    window, exactly as the single-step route reads its one step.
    ``n_steps = 1`` is the single-step route, unchanged.

    ``trace``: a dict the caller owns; filled with the last step's working
    objects (observation, concept graph, binder, detections, the position
    maps, node ids) and ``channels_by_step``, the binder's per-channel state
    after each presentation.  Diagnostics only.

    ``record_co_located`` wraps (does not replace) the binder's edge-params
    constructor for the duration of the call, to capture the CONTINUOUS values
    the CO_LOCATED writer hands it -- the instrument audit A reads.  The
    wrapper forwards its arguments untouched and returns the original result.
    """
    import parameters as P
    import orchestration.binder as binder_mod
    from concept_graph import ConceptGraph
    from core.hashing import _detection_sort_key
    from dynamics.settle import SettleLoop
    from graph.higher import HigherLensTier, _HIGHER_LENS_OUTPUT_SORTED
    from graph.observation import (
        derive_anchor_positions, derive_extraction_scale, make_signature_provider,
        observed_subgraph, surround_suppress,
    )
    from lenses.derived_common import (LENS_DECLARATION_BY_NAME,
                                       declared_lens_order, junction_alias,
                                       missing_inputs_runs_empty)
    from orchestration.binder import Binder
    from perception.observation_2d import Observation2D

    t_start = time.time()
    n_steps = max(1, int(n_steps))
    t = 0
    cg = ConceptGraph()
    binder = Binder(cg)
    host = HigherLensTier(cg)

    co_raw: List[Dict[str, Any]] = []
    t_junction_positions: List[Tuple[float, float, float]] = []
    vertex_junction_positions: List[Tuple[str, float, float, float]] = []
    orig_edge_params = binder_mod._edge_params

    def _recording_edge_params(class_name, values, *a, **kw):
        ep = orig_edge_params(class_name, values, *a, **kw)
        if class_name == "EDGE_CO_LOCATED":
            co_raw.append({
                "scale_ratio": values.get("scale_ratio"),
                "salience_ratio": values.get("salience_ratio"),
                "bins": tuple(ep.quantized),
            })
        return ep

    if record_co_located:
        binder_mod._edge_params = _recording_edge_params
    try:
        # 1. observation (the same image at every presentation)
        obs = Observation2D.from_image(image, rich=False)
        # one settle loop for the whole run, as Pipeline keeps one
        loop = SettleLoop()
        channels_by_step: List[Dict[str, Any]] = []
        for t in range(n_steps):
            v4_emitted = False
            v2_emitted = False
            if t > 0:
                # [STAGE 6 / 0a] close the previous presentation in
                # Pipeline.step's order: the weight EMA, then the binder.
                channels_by_step.append(_channel_snapshot(binder))
                cg.step_28_update_edges(t - 1)
                binder.finalize_step()
            binder.note_step_begin(t)
            # 2. V1 lens tier through the settle route (Pipeline.step,
            #    "Step 2", raw-image branch; Pipeline._settle_loop_step).
            #    `_ap` is the caller-owned map the GABOR runner writes its
            #    tuple anchors into.
            _ap = derive_anchor_positions(obs)
            D_raw = loop.step(t, obs, anchor_positions=_ap)
            _lens_positions = _ap

            anchor_positions = derive_anchor_positions(obs)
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
            # detection hands the binder both its own sub-pixel position and
            # its signature.  Dark by default: with FE_KEYPOINTS off nothing
            # below runs and the graph is bit-identical by construction.
            if bool(getattr(P, "FE_KEYPOINTS", False)):
                from lenses.keypoints import as_detections as _kp_dets
                _kpd, _kpp = _kp_dets(obs.image_u8 if hasattr(obs, "image_u8")
                                      else image, t=t)
                D_bind |= set(_kpd)
                binder_positions.update(_kpp)

            # 4. binder
            binder.step(
                t, frozenset(D_bind),
                anchor_positions=(binder_positions if binder_positions else None),
                t_junctions=t_junctions,
                extraction_scale=extraction_scale,
                structural_anchors=obs.get_structural_anchors(),
                surface_anchors=obs.get_surface_anchors(),
                contour_surface_contacts=obs.get_contour_surface_contacts(),
            )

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
                    out = host._run_higher_lens(
                        lens_name, t, cg, None,
                        (binder_positions
                         if (lens_name == "Junction"
                             or (lens_name == "Contour" and P.CONTOUR_SPINE_MAP))
                         else anchor_positions),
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
                                if d.k != "Junction":
                                    by_k[d.k].append(d)
                            by_k["Junction"].extend(junction_alias(out))
                        else:
                            for d in out:
                                by_k[d.k].append(d)
                    if lens_name in ("EndStopped", "RegionShape", "Polarity",
                                     "TextureBoundary"):
                        lens_dets.extend(out)
                    # [T4/PART0 root-cause fix] The lens tier's positions are
                    # written into `anchor_positions` by each _run_higher_lens
                    # call above. They must be merged into the binder's step
                    # map BEFORE any bind_intra_step mints a node, otherwise
                    # _remember_node_position finds nothing for tier-lens nodes
                    # (CONTOUR_PEAK, PEAK_CHAIN, EndStopped, ...) and they get
                    # zero positions -- the matcher then sees no geometry for
                    # them. Merging here, once per iteration, is idempotent
                    # (the binder's own entries always win) and complete.
                    binder.note_tier_positions(anchor_positions)
                    # --- the bind choreography, per lens ---
                    if lens_name in ("BorderOwnership", "Surface"):
                        binder.bind_intra_step(t, frozenset(out))
                    elif lens_name == "Corner":
                        binder.bind_intra_step(t, frozenset(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(out)))
                    elif lens_name == "TextureBoundary":
                        binder.bind_intra_step(t, frozenset(lens_dets))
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
                        binder.bind_intra_step(t, frozenset(out))
                        binder.bind_intra_step(t, frozenset(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(tier_dets.get("Corner", []))
                            + list(out)))
                        # [STAGE 6 / direction 1] as Pipeline.step: the tier
                        # registered positions after the binder's map was
                        # copied
                        binder.note_tier_positions(anchor_positions)
                        binder.emit_pending_edges("v2")
                        v2_emitted = True
                    elif lens_name == "CurveComplex":
                        binder.bind_intra_step(t, frozenset(out))
                        binder.note_tier_positions(anchor_positions)
                        binder.emit_pending_edges("v4")
                        v4_emitted = True
        if not v2_emitted:
            binder.emit_pending_edges("v2")
        if not v4_emitted:
            binder.emit_pending_edges("v4")

        # D_bind_all, in the pipeline's fixed union order
        D_v2 = (list(tier_dets.get("Contour", []))
                + list(tier_dets.get("Junction", []))
                + list(tier_dets.get("Peak", []))
                + list(tier_dets.get("Chain", []))
                + list(tier_dets.get("Corner", []))
                + list(tier_dets.get("IllusoryContour", [])))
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
        diag = binder.get_diagnostics()
        channels_by_step.append(_channel_snapshot(binder))
        # [v2.2 fix] keep only LIVE subgraph nodes, exactly like node_anchor
        # above; a pruned/stale ConceptGraph node must not leak into M70.
        node_positions = {int(n): p
                          for n, p in cg.pattern_node_position_map().items()
                          if n in subgraph.nodes}
        # [v2.2 BUG FIX] The ConceptGraph position registry only holds nodes
        # whose minting detection carried its own measured place
        # (`Detection._place_pos`, keypoint/place lenses under
        # FE_PLACE_LAYER) -- `Binder._remember_node_position` skips every
        # other lens type, so the higher-tier classes the side-car exists FOR
        # (BORDER_OWNERSHIP, ENDSTOPPED, JUNCTION, CORNER, CONTOUR_PEAK,
        # SURFACE_PATCH, COLOR_BOUNDARY, ...) were absent and
        # `placemap._sidecar_positions` returned an empty set on real images
        # (BOUNDARY slots 25/26/28/29/30 read constant 0.0).
        #
        # Fill the missing LIVE nodes from THIS step's own position maps via
        # the node -> anchor registry (`cg.pattern_node_anchor_map()`): the
        # same lookup `Binder._remember_node_position` performs, resolved
        # here in a read-only side-car.  `subgraph.anchor_of_node` and Stage
        # 4/5 outputs are never touched; first source wins, like the registry.
        if len(node_positions) < len(subgraph.nodes):
            _node_anchor = cg.pattern_node_anchor_map()
            _anchor_maps = (dict(binder._step_anchor_positions or {}),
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
                "obs": obs, "cg": cg, "binder": binder, "t": t,
                "extraction_scale": extraction_scale,
                "anchor_positions": anchor_positions,
                "binder_positions": binder_positions,
                "step_positions": dict(binder._step_anchor_positions or {}),
                "node_positions": node_positions,
                "D_v1": D_v1, "tier_dets": tier_dets,
                "t_junction_positions": list(t_junction_positions),
                "vertex_junction_positions": list(vertex_junction_positions),
                "v1_node_ids": dict(binder._v1_node_ids),
                "higher_node_ids": dict(binder._higher_node_ids),
                "skipped": list(skipped),
                "channels_by_step": channels_by_step,
            })
        binder.finalize_step()
    finally:
        binder_mod._edge_params = orig_edge_params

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
    binder_diag = {
        key: {str(k): int(v) for k, v in diag.get(key, {}).items() if v}
        for key in ("candidates_by_type", "emitted_by_type",
                    "dropped_below_threshold", "candidate_cap_hits",
                    "stage6_attachment")
        if key != "stage6_attachment" or diag.get(key)
    }
    return ImageGraph(
        name=name,
        subgraph=subgraph,
        sigs=sigs,
        node_anchor={n: anchor_map.get(n) for n in subgraph.nodes
                     if n in anchor_map},
        node_positions=node_positions,
        det_counts=counts,
        binder_diag=binder_diag,
        skipped_lenses=skipped,
        n_t_junctions=len(t_junctions or ()),
        t_junction_positions=t_junction_positions,
        vertex_junction_positions=vertex_junction_positions,
        n_vertex_junctions=len(vertex_junction_positions),
        co_located_raw=co_raw,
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
