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

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

import mechanisms.attention_memory.attention_wiring as AW
import mechanisms.similarity_scoring.bounded_knobs as BK
import mechanisms.contracts.contracts as CT
import mechanisms.similarity_scoring.query_weighting as QW
import mechanisms.similarity_scoring.retrieval as RT
import mechanisms.similarity_scoring.salience as SAL
import mechanisms.similarity_scoring.variable_similarity as VS
from mechanisms.similarity_scoring.correspondence import NoCorrespondence, match_pair
from mechanisms.similarity_scoring.correspondence_score import _unified_channel_sum
from mechanisms.similarity_scoring.recognition import ViewGraph


#: [Build J / L3] enrollment channel-weight bounds (same caps as the
#: query-weighting weights they replace in unified mode).
ENROLL_WEIGHT_MIN = 0.25
ENROLL_WEIGHT_MAX = 2.5


@dataclass(frozen=True)
class StoredObject:
    object_id: str
    views: Tuple[ViewGraph, ...]
    #: [Build J / L3] per-model channel weights, learned AT ENROLLMENT
    #: (see :func:`fit_stored_object_weights`); None = uniform 1.0
    #: (legacy behaviour).  Test-time scoring uses the CANDIDATE's own
    #: weights -- the query's identity/labels are never read.
    channel_weights: Optional[Mapping[str, float]] = None
    #: Optional enrollment-time category tag used ONLY as a shrinkage
    #: prior source at enrollment; never guessed at test time.
    category: Optional[str] = None

    def __post_init__(self) -> None:
        if self.channel_weights is not None:
            cw: dict = {}
            for k, v in dict(self.channel_weights).items():
                if str(k) not in QW.CHANNELS:
                    raise ValueError("unknown channel weight %r" % (k,))
                fv = float(v)
                if not np.isfinite(fv) or not (
                        ENROLL_WEIGHT_MIN <= fv <= ENROLL_WEIGHT_MAX):
                    raise ValueError(
                        "stored channel weight %s=%r out of bounds"
                        % (k, fv))
                cw[str(k)] = fv
            object.__setattr__(self, "channel_weights", cw)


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
    #: [Build J / L2+L4] calibrated LLR profile (per-channel curves +
    #: combo weights) consumed ONLY by the unified fusion path.
    llr_profile: Optional[Any] = None
    #: [Build J / L4] opt-in unified single-multiplication fusion:
    #: score = sum_ch model_prior*condition_confidence*combo_weight*LLR_ch.
    #: Legacy weighting (vsim x query weights x knob) is NOT stacked on
    #: top when this is on.  Default False = pre-J behaviour exactly.
    unified_fusion: bool = False
    #: [Build K / L4-fix] condition-confidence mode for the unified
    #: path: "cohort" (Build J legacy), "reliability_only" (K3a) or
    #: "smoothed_agreement" (K3b) -- see
    #: query_weighting.condition_confidence.  Consumed ONLY when
    #: unified_fusion is on; validated in run_query.
    condition_mode: str = "cohort"


def _score_rows_to_matrix(rows) -> np.ndarray:
    """Per-pair channel agreements -> (n, 4) array in CHANNELS order."""
    out = []
    for r in rows:
        if isinstance(r, Mapping):
            out.append([float(r.get(ch, 0.0)) for ch in QW.CHANNELS])
        else:
            out.append([float(v) for v in r])
    return np.asarray(out, dtype=np.float64).reshape(len(out), 4)


def _normalize_mean_one(weights: Mapping[str, float]) -> dict:
    """[Build K / L3-fix] Rescale a weight dict to mean exactly ~1.0.

    [Build O] exact bounded projection via ``query_weighting._cap``
    (water-filling to sum == n_channels): the old 2-pass divide-and-
    clip only converged to mean 1.0 when no bound was active.  An
    all-equal
    vector (the Build J saturation case: every channel clipped at the
    same cap, blended to an identical constant) carries NO
    differentiation evidence, so it returns the exact uniform model
    instead of a fake ``c != 1`` constant shared by all objects.
    """
    vals = np.array([float(weights.get(ch, 1.0)) for ch in QW.CHANNELS],
                    dtype=np.float64)
    if not np.isfinite(vals).all() or float(vals.std()) < 1e-9:
        return {ch: 1.0 for ch in QW.CHANNELS}
    _m = float(vals.mean())
    if not (math.isfinite(_m) and _m > 0.0):
        return {ch: 1.0 for ch in QW.CHANNELS}
    vals = QW._cap(vals, ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX,
                   target_sum=float(len(vals)))
    return {ch: float(vals[j]) for j, ch in enumerate(QW.CHANNELS)}


def fit_channel_weights_from_scores(pos_scores, neg_scores, *,
                                    prior=None, shrink_k: float = 8.0,
                                    mean_normalize: bool = True,
                                    enroll_mode: str = "tanh"
                                    ) -> dict:
    """[Build J / L3] Shrunk per-model channel weights from agreements.

    ``pos_scores``: per-pair channel agreements for SAME-object enrolled
    view pairs (enrolled multi-view consistency).  ``neg_scores``: same
    for hard negatives (different-object enrolled views).  Per channel:
    smoothed Cohen's d (same > cross) shrunk by ``n/(n+shrink_k)`` toward
    0, mapped ``w = 1 + gain*tanh(d_shrunk/2)`` with asymmetric gains
    (MAX-1 above, 1-MIN below; [Build O] saturates at the bounds
    without hard-pinning the tail -- ``enroll_mode="clip"`` reproduces
    the legacy ``clip(1 + d)`` exactly), then blended toward
    ``prior`` (default uniform 1.0; a category prior learned from OTHER
    enrolled objects may be passed) with blend ``s = shrink_k /
    (min(n_pos, n_neg) + shrink_k)``.  Zero-signal (no pos or no neg)
    returns the prior unchanged.  Pure math on caller-supplied scores:
    no query, no test labels, nothing to leak.

    [Build K / L3-fix] ``mean_normalize=True`` rescales the blended
    weights to per-object mean 1.0 via :func:`_normalize_mean_one` so
    a model whose discriminative channels all saturate is no longer
    indistinguishable from one whose weights merely sit at a higher
    overall level.  [Build L / #6] it is now the DEFAULT (bounds
    [ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX] always applied): no caller
    can accidentally produce unnormalized per-candidate logit
    temperatures; pass ``mean_normalize=False`` only to reproduce the
    legacy raw-clip behaviour.
    """
    if enroll_mode not in ("tanh", "clip"):
        raise ValueError("enroll_mode must be 'tanh' or 'clip', got %r"
                         % (enroll_mode,))
    prior_d = {ch: 1.0 for ch in QW.CHANNELS}
    if prior:
        for ch, v in prior.items():
            if str(ch) in prior_d:
                prior_d[str(ch)] = float(np.clip(
                    float(v), ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX))
    P = _score_rows_to_matrix(pos_scores)
    N = _score_rows_to_matrix(neg_scores)
    if len(P) == 0 or len(N) == 0:
        return dict(prior_d)
    n_tot = float(len(P) + len(N))
    shrink = n_tot / (n_tot + float(shrink_k))
    n_eff = float(min(len(P), len(N)))
    blend = float(shrink_k) / (n_eff + float(shrink_k))
    out = {}
    for j, ch in enumerate(QW.CHANNELS):
        ms, mc = float(P[:, j].mean()), float(N[:, j].mean())
        pooled = math.sqrt(0.5 * (float(P[:, j].var())
                                  + float(N[:, j].var()))) + 1e-6
        d = (ms - mc) / pooled * shrink
        #: [Build O] asymmetric tanh replaces the hard pre-clip:
        #: clip(1+d) pinned every |d| beyond the bound at the cap, so
        #: after blending + mean-normalization whole objects collapsed
        #: to the exact uniform model (the Build J/L3 saturation
        #: uniforms).  Tanh preserves strict ordering in the tail
        #: while saturating at [MIN, MAX] (gains MAX-1 / 1-MIN).
        if enroll_mode == "tanh":
            if d >= 9.0:
                w_raw = float(ENROLL_WEIGHT_MAX)
            elif d <= -9.0:
                w_raw = float(ENROLL_WEIGHT_MIN)
            elif d >= 0.0:
                w_raw = 1.0 + (ENROLL_WEIGHT_MAX - 1.0) * math.tanh(d / 2.0)
            else:
                w_raw = 1.0 + (1.0 - ENROLL_WEIGHT_MIN) * math.tanh(d / 2.0)
        else:
            w_raw = float(np.clip(1.0 + d, ENROLL_WEIGHT_MIN,
                                  ENROLL_WEIGHT_MAX))
        w = (1.0 - blend) * w_raw + blend * prior_d[ch]
        out[ch] = float(np.clip(w, ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX))
    if mean_normalize:
        out = _normalize_mean_one(out)
    return out


def _by_channel_scorer(ga, gb):
    """Default enrollment scorer: match_pair raw by_channel agreements."""
    try:
        res = match_pair(ga.places, gb.places, geoms_a=ga.channels,
                         geoms_b=gb.channels)
    except (NoCorrespondence, ValueError):
        return None
    return {ch: float(res["scores"]["by_channel"][ch])
            for ch in QW.CHANNELS}


def _evenly_cap(rows, cap):
    if cap is None or len(rows) <= int(cap):
        return rows
    idx = np.linspace(0, len(rows) - 1, int(cap)).round().astype(int)
    return [rows[i] for i in sorted(set(idx.tolist()))]


def fit_stored_object_weights(obj: StoredObject,
                              hard_negative_objects: Sequence[StoredObject],
                              *, prior=None, shrink_k: float = 8.0,
                              scorer=None, max_neg_pairs: int = 30,
                              max_pos_pairs: int = 45,
                              mean_normalize: bool = True,
                              counts_out: Optional[dict] = None
                              ) -> StoredObject:
    """[Build J / L3] Learn ``obj``'s 4 channel weights AT ENROLLMENT.

    Positives: obj's own enrolled view pairs (multi-view consistency).
    Negatives: obj views vs hard-negative objects' enrolled views
    (other ENROLLED gallery objects -- enrollment-time data only).
    ``scorer(a, b) -> {channel: agreement}`` defaults to match_pair's
    raw by_channel.  Pair lists are capped deterministically (evenly
    spaced).  Returns a NEW StoredObject with channel_weights set; the
    input is untouched (frozen).  By construction this function cannot
    read any query or test label -- its inputs are gallery objects.

    [Build K / L3-fix] ``mean_normalize=True`` forwards to
    :func:`fit_channel_weights_from_scores` (per-object mean-1.0
    rescaling).  ``counts_out`` (an optional mutable dict) receives the
    ACTUAL scored counts ``n_pos``/``n_neg`` (after scorer abstentions)
    plus the enumerated ``n_pos_pairs``/``n_neg_pairs`` so callers can
    audit that no object was fitted on a tiny pair count -- e.g. build
    enrollment objects with more enrolled views (multi-view rings)
    instead of the 3-view minimum that saturated Build J's L3.
    """
    sc = scorer if scorer is not None else _by_channel_scorer
    views = list(obj.views)
    pos_pairs = [(views[i], views[j])
                 for i in range(len(views)) for j in range(i + 1, len(views))]
    pos_pairs = _evenly_cap(pos_pairs, max_pos_pairs)
    neg_pairs = [(a, b) for a in views
                 for other in hard_negative_objects for b in other.views]
    neg_pairs = _evenly_cap(neg_pairs, max_neg_pairs)
    pos = [s for s in (sc(a, b) for a, b in pos_pairs) if s is not None]
    neg = [s for s in (sc(a, b) for a, b in neg_pairs) if s is not None]
    if counts_out is not None:
        counts_out.update(n_pos=int(len(pos)), n_neg=int(len(neg)),
                          n_pos_pairs=int(len(pos_pairs)),
                          n_neg_pairs=int(len(neg_pairs)))
    weights = fit_channel_weights_from_scores(pos, neg, prior=prior,
                                              shrink_k=shrink_k,
                                              mean_normalize=mean_normalize)
    return replace(obj, channel_weights=weights)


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
    if config.unified_fusion and config.llr_profile is None:
        raise ValueError(
            "unified_fusion requires PipelineConfig.llr_profile with "
            "per-channel curves")
    if config.condition_mode not in ("cohort", "reliability_only",
                                     "smoothed_agreement"):
        raise ValueError("unknown condition_mode %r"
                         % (config.condition_mode,))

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
    #: [Build O] the vsim=None fallback takes the QUERY's descriptor
    #: version (active_params() defaults to v1 -- wrong dims/gain on
    #: v2 queries).
    params = config.vsim if config.vsim is not None else VS.active_params(
        descriptor_version=CT.descriptor_version_of_readouts(
            query.places.readouts))
    already = (params.mode == "structure_modulated")
    confidence = float(np.mean(list(rel.values())))
    secondary = (BK.SecondaryEvidence(sec_ch, float(rel[sec_ch]), modulated=False)
                 if sec_ch is not None else None)
    knob = BK.decide_knob(confidence, modulated_channel=mod_ch,
                          secondary_cue_channel=sec_ch,
                          secondary_cue_score=secondary,
                          secondary_threshold=0.0,
                          params=params, already_modulated=already,
                          require_unmodulated=False)
    cond_conf = None
    _knob_scales = None
    _unified_stage = None
    if config.unified_fusion:
        #: [Build J / L4] NON-STACKING: the legacy knob mutation of
        #: qweights.channel_weights is BYPASSED.  Per-channel bounded
        #: scales (decide_channel_scales, anti-stacking guard intact)
        #: fold into condition_confidence instead -- the single place
        #: query-side confidence enters the unified sum.
        #: [Build O audit] STRUCTURE-only guard stands: vsim's
        #: structure_modulated tolerance scaling is driven by the
        #: geometry confidence (structural signal), so re-scaling
        #: STRUCTURE by its own reliability would double-count that
        #: signal; other channels' reliability is independent.
        _already = (frozenset({"STRUCTURE"})
                    if (already and config.vsim is not None)
                    else frozenset())
        _dec = BK.decide_channel_scales(
            dict(rel), params=params, already_modulated=_already)
        _knob_scales = {ch: float(d.scale) for ch, d in _dec.items()}
        #: [Build L / #7] condition_confidence is computed in the
        #: matching stage from a SINGLE pass-1 match_pair per
        #: candidate (cohort LLRs from pass-1 by_channel), then the
        #: unified sum is scored once from those stored terms — no
        #: second match_pair call, and config.condition_mode is
        #: forwarded faithfully (never silently cohort).  The stage
        #: dict is appended NOW (stage order preserved) and its
        #: confidence/cohort entries filled in during matching.
        _unified_stage = {"stage": "query_weighting_bounded_knobs",
                          "query_weights": qweights.to_dict(),
                          "knob_scale": float(knob.scale),
                          "knob_accepted": bool(knob.accepted),
                          "knob_reason": knob.reason,
                          "unified_fusion": True,
                          "condition_mode": config.condition_mode,
                          "knob_bypassed": True,
                          "channel_knob_scales": dict(_knob_scales),
                          "channel_knob_reasons": {
                              ch: d.reason for ch, d in _dec.items()}}
        stages.append(_unified_stage)
    else:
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
        import mechanisms.motion_ego_rigidity.dorsal as dorsal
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
    if config.unified_fusion:
        #: [Build L / #7] SINGLE pass-1 match_pair per candidate
        #: (llr_profile attached so pairs/by_channel are identical to
        #: the unified call; its legacy combined is DISCARDED),
        #: cohort LLRs from pass-1 by_channel, ONE condition_confidence
        #: (config.condition_mode forwarded — reliability_only /
        #: smoothed_agreement survive intact), then the unified sum
        #: scored once from the stored pass-1 terms.  Strict
        #: non-stacking: prior*conf*combo*LLR is the only weighting.
        _pass1 = []
        _cohort_rows = []
        for idx in top_idx:
            obj, v = cand_refs[int(idx)]
            try:
                res1 = match_pair(
                    query.places, v.places, geoms_a=query.channels,
                    geoms_b=v.channels, region_a=region, region_b=None,
                    vsim=config.vsim,
                    motif_model=config.motif_model,
                    motif_weight=config.motif_weight,
                    motif_max_edges=config.motif_max_edges,
                    query_weighting=config.query_weighting,
                    query_self=qweights if config.query_weighting else None,
                    repetition_weighting=config.repetition_weighting,
                    llr_profile=config.llr_profile,
                    unified_fusion=False)
            except NoCorrespondence:
                #: [Build P] abstained candidate (no correspondence
                #: family survived): missing evidence downstream,
                #: never a crash of run_query.
                res1 = None
            _pass1.append((obj, v, res1))
            if res1 is None:
                _cohort_rows.append({})
                continue
            _sc1 = res1["scores"]
            _bc1 = _sc1.get("by_channel") or {}
            #: [Build O] absent channels propagate as None (absent
            #: evidence), never a fabricated 0.0 agreement; the cohort
            #: matrix masks them per channel instead of dropping rows.
            _cohort_rows.append({
                ch: (float(config.llr_profile.channel_llr(
                        ch, float(_bc1[ch])))
                     if _bc1.get(ch) is not None else None)
                for ch in _sc1.get("fuse_channels", ())})
        cond_conf = QW.condition_confidence(
            dict(rel), cohort_llrs=_cohort_rows,
            knob_scales=_knob_scales, mode=config.condition_mode)
        if _unified_stage is not None:
            _unified_stage["condition_confidence"] = dict(cond_conf)
            _unified_stage["cohort_n"] = int(len(_cohort_rows))
        _curves = getattr(config.llr_profile, "channels", {}) or {}
        _combo = getattr(config.llr_profile, "combo_weights", {}) or {}
        for obj, v, res1 in _pass1:
            if res1 is None:
                #: [Build P] pass-1 abstention: combined evidence 0.0.
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": 0.0,
                                 "motif_score": 0.0,
                                 "query_weights": None,
                                 "no_correspondence": True})
                per_object.setdefault(obj.object_id, []).append(0.0)
                continue
            _sc1 = res1["scores"]
            if "by_channel" not in _sc1:
                #: degenerate/abstain scores without channel terms:
                #: keep the legacy combined verbatim (never fabricate).
                sc = float(_sc1.get("combined", 0.0))
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": sc,
                                 "motif_score": float(res1.get("motif_score", 0.0)),
                                 "query_weights": res1.get("query_weights")})
                per_object.setdefault(obj.object_id, []).append(sc)
                continue
            _sum = _unified_channel_sum(
                _sc1["by_channel"], _sc1.get("fuse_channels", ()),
                _curves, _combo, obj.channel_weights, cond_conf)
            sc = float(1.0 / (1.0 + math.exp(-max(min(_sum, 60.0), -60.0))))
            per_view.append({"object_id": obj.object_id,
                             "view_id": v.places.view_id,
                             "combined": sc,
                             "motif_score": float(res1.get("motif_score", 0.0)),
                             "query_weights": res1.get("query_weights")})
            per_object.setdefault(obj.object_id, []).append(sc)
    else:
        for idx in top_idx:
            obj, v = cand_refs[int(idx)]
            try:
                res = match_pair(
                    query.places, v.places, geoms_a=query.channels,
                    geoms_b=v.channels, region_a=region, region_b=None,
                    vsim=config.vsim,
                    motif_model=config.motif_model,
                    motif_weight=config.motif_weight,
                    motif_max_edges=config.motif_max_edges,
                    query_weighting=config.query_weighting,
                    query_self=qweights if config.query_weighting else None,
                    repetition_weighting=config.repetition_weighting,
                    unified_fusion=False, model_channel_weights=None,
                    condition_confidence=None)
            except NoCorrespondence:
                #: [Build P] abstained candidate: missing evidence,
                #: never a crash of run_query.
                res = None
            if res is None:
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": 0.0,
                                 "motif_score": 0.0,
                                 "query_weights": None,
                                 "no_correspondence": True})
                per_object.setdefault(obj.object_id, []).append(0.0)
                continue
            sc = float(res["scores"]["combined"])
            per_view.append({"object_id": obj.object_id,
                             "view_id": v.places.view_id,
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
