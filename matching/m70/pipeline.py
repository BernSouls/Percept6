"""Build B3: clean ordered wiring for the M70 retrieval/match pipeline.

Order is explicit and auditable:

1. ``retrieval``  -- coarse pre-gate / soft pooling selects candidate views.
2. ``query_weighting`` + ``bounded_knobs`` -- query-only self weights and a
   bounded, non-stacking knob decision.
3. ``bundle3d`` -- 3D Place bundles for stored multi-view objects; dorsal
   motion is gated to video/motion inputs only (skipped for still images).
4. ``salience`` + ``attention`` -- spatial salience map, attention circle,
   and optional ROI region passed to the shared correspondence.
5. ``matching`` -- ONE shared correspondence per view pair using fitted vsim,
   motifs, repetition sharing, and query-only weights.

No masks are read here.  Missing inputs abstain with an explicit reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import attention_wiring as AW
from matching.m70 import bounded_knobs as BK
from matching.m70 import query_weighting as QW
from matching.m70 import retrieval as RT
from matching.m70 import salience as SAL
from matching.m70 import variable_similarity as VS
from matching.m70.correspondence import match_pair
from matching.m70.recognition import ViewGraph


@dataclass(frozen=True)
class StoredObject:
    object_id: str
    views: Tuple[ViewGraph, ...]


@dataclass(frozen=True)
class PipelineConfig:
    vsim: Optional[VS.VariableSimilarity] = None
    motif_model: Optional[Any] = None
    motif_weight: float = 0.25
    motif_max_edges: int = 8
    query_weighting: bool = True
    repetition_weighting: bool = True
    top_m: int = RT.PRE_GATE_TOP_M
    region: Optional[Tuple[float, float, float]] = None
    circle: Optional[Any] = None
    salience_image: Optional[np.ndarray] = None
    video: bool = False
    motion_field: Optional[Any] = None
    eye: Optional[Any] = None


def run_query(query: ViewGraph,
              stored: Sequence[StoredObject],
              config: PipelineConfig = PipelineConfig()) -> dict:
    """Run one query through retrieval -> weighting -> 3D -> attention -> match."""
    stages = []
    cand_refs = []
    cand_pms = []
    for obj in stored:
        for v in obj.views:
            cand_refs.append((obj, v))
            cand_pms.append(v.places)
    if not cand_pms:
        raise ValueError("stored gallery is empty")

    # ---- 1. retrieval: coarse pre-gate (with circle if caller supplied one)
    top_idx, retrieval_scores = AW.coarse_gate_with_circle(
        query.places, cand_pms, circle=config.circle, region=config.region,
        top_m=config.top_m)
    stages.append({"stage": "retrieval", "top": [int(i) for i in top_idx],
                   "n_candidates": len(cand_pms)})

    # ---- 2. query-only weighting + bounded knob (never peeks at target)
    qweights = QW.query_self_weights(query.places, query.channels)
    rel = qweights.reliability
    order_ch = sorted(rel, key=lambda c: (-float(rel[c]), c))
    mod_ch = order_ch[0]
    sec_ch = order_ch[1] if len(order_ch) > 1 else None
    params = config.vsim if config.vsim is not None else VS.active_params()
    already = bool(config.vsim is not None
                   and config.vsim.mode == "structure_modulated")
    confidence = float(np.mean(list(rel.values())))
    secondary = (BK.SecondaryEvidence(sec_ch, float(rel[sec_ch]), modulated=False)
                 if sec_ch is not None else None)
    knob = BK.decide_knob(confidence, modulated_channel=mod_ch,
                          secondary_cue_channel=sec_ch,
                          secondary_cue_score=secondary,
                          secondary_threshold=0.0,
                          params=params, already_modulated=already,
                          require_unmodulated=False)
    if knob.accepted and knob.scale != 1.0:
        cw = dict(qweights.channel_weights)
        cw[mod_ch] = float(np.clip(cw[mod_ch] * knob.scale, 0.25, 2.5))
        qweights = replace(qweights, channel_weights=cw)
    stages.append({"stage": "query_weighting_bounded_knobs",
                   "query_weights": qweights.to_dict(),
                   "knob_scale": float(knob.scale),
                   "knob_accepted": bool(knob.accepted),
                   "knob_reason": knob.reason})

    # ---- 3. 3D bundle for stored multi-view objects; dorsal video-only
    top_objects = []
    seen_obj = set()
    for idx in top_idx:
        obj = cand_refs[int(idx)][0]
        if obj.object_id not in seen_obj:
            seen_obj.add(obj.object_id)
            top_objects.append(obj)
    bundles = []
    for obj in top_objects:
        if len(obj.views) < 2:
            continue
        src_views = tuple(v.places.view_id for v in obj.views)
        for v in obj.views:
            bundles.extend(AW.place_bundles(
                v.places, provenance=(f"object:{obj.object_id}",),
                source_views=src_views))
    dorsal_state = {"used": False, "reason": "still_image_no_dorsal"}
    if config.video and config.motion_field is not None:
        from matching.m70 import dorsal
        scene = dorsal.analyze(query.places, config.motion_field)
        dorsal_state = {"used": True, "reason": "video_motion_path",
                        "scene": scene}
    elif config.video:
        dorsal_state = {"used": False, "reason": "video_without_motion_field"}
    stages.append({"stage": "bundle3d",
                   "n_bundles": len(bundles),
                   "multi_view_objects": [o.object_id for o in top_objects
                                          if len(o.views) >= 2],
                   "dorsal": {k: v for k, v in dorsal_state.items()
                              if k != "scene"}})

    # ---- 4. salience + attention
    circles = ()
    region = config.region
    if config.circle is not None:
        circles = (config.circle,)
        if region is None:
            region = AW.circle_region(config.circle)
    elif config.salience_image is not None:
        smap = SAL.build_salience_map(config.salience_image)
        circles = SAL.propose_circles(smap)
        if circles and region is None:
            region = AW.circle_region(circles[0])
    stages.append({"stage": "salience_attention",
                   "n_circles": len(circles),
                   "region": list(region) if region is not None else None})

    # ---- 5. ONE shared correspondence per surviving view pair
    per_view = []
    per_object = {}
    for idx in top_idx:
        obj, v = cand_refs[int(idx)]
        res = match_pair(
            query.places, v.places, geoms_a=query.channels,
            geoms_b=v.channels, region=region, vsim=config.vsim,
            motif_model=config.motif_model, motif_weight=config.motif_weight,
            motif_max_edges=config.motif_max_edges,
            query_weighting=config.query_weighting,
            query_self=qweights if config.query_weighting else None,
            repetition_weighting=config.repetition_weighting)
        sc = float(res["scores"]["combined"])
        per_view.append({"object_id": obj.object_id, "view_id": v.places.view_id,
                         "combined": sc,
                         "motif_score": float(res.get("motif_score", 0.0)),
                         "query_weights": res.get("query_weights")})
        per_object.setdefault(obj.object_id, []).append(sc)
    pooled = {oid: float(RT.soft_pool(vals)) for oid, vals in per_object.items()}
    ranking = sorted(pooled, key=lambda oid: (-round(pooled[oid], 12), oid))
    stages.append({"stage": "matching", "n_pairs": len(per_view)})
    return {
        "stages": stages,
        "stage_order": [s["stage"] for s in stages],
        "retrieval_scores": retrieval_scores,
        "query_weights": qweights,
        "bundles": tuple(bundles),
        "dorsal": dorsal_state,
        "attention_circles": circles,
        "region": region,
        "views": per_view,
        "object_scores": pooled,
        "ranking": ranking,
        "best_object_id": ranking[0] if ranking else None,
    }
