"""Stateless dry-run wiring between the Pack 1 modules and repo M70.

Read-only access to ``matching.m70`` (repo is never modified).  Every helper
is pure: no globals, no disk writes, no caching.  M70 flag gating stays in
the repo functions; callers enable it only in a test process if needed.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from math import hypot, isfinite
import numpy as np

import mechanisms.similarity_scoring.bounded_knobs as bounded_knobs
import mechanisms.geometry_3d.bundle3d as bundle3d
import mechanisms.similarity_scoring.query_weighting as query_weighting
import mechanisms.diagnostics_eval.diagnostics as m70_diagnostics

from mechanisms.contracts.contracts import CHANNELS
import mechanisms.contracts.contracts as contracts
import mechanisms.similarity_scoring.correspondence as correspondence
import mechanisms.similarity_scoring.retrieval as retrieval
import mechanisms.similarity_scoring.variable_similarity as vsim


def circle_region(circle):
    """AttentionCircle.region -> validated (cx, cy, extent) for repo ROI APIs."""
    region = tuple(float(v) for v in circle.region)
    if len(region) != 3 or not all(map(isfinite, region)) or region[2] <= 0:
        raise ValueError('invalid attention region')
    return region


def coarse_gate_with_circle(query_pm, cand_pms, circle=None, *, region=None,
                            top_m=retrieval.PRE_GATE_TOP_M, **kwargs):
    """Wrap retrieval.coarse_gate; optional fovea ROI from an attention circle."""
    if region is None and circle is not None:
        region = circle_region(circle)
    return retrieval.coarse_gate(query_pm, cand_pms, top_m=top_m,
                                 region=region, **kwargs)


def stage1_with_report(query_pm, cand_pms, cand_objects=None, *, ks=(1, 3, 5, 10, 16, 32),
                       region=None, metric='cosine_z', cand_summaries=None):
    """Wrap global_summary + pre_gate + stage1_recall_report (same order/metric)."""
    q_sum = np.asarray(retrieval.global_summary(query_pm, region=region), float)
    if cand_summaries is None:
        c_sum = np.vstack([retrieval.global_summary(p) for p in cand_pms]) \
            if len(cand_pms) else np.zeros((0, q_sum.size))
    else:
        c_sum = np.atleast_2d(np.asarray(cand_summaries, float))
    n = len(cand_pms)
    top, scores = (retrieval.pre_gate(q_sum, c_sum, top_m=n) if n else
                   (np.zeros(0, dtype=int), np.zeros(0, dtype=float)))
    labels = tuple(cand_objects) if cand_objects is not None else \
        tuple(p.object_id for p in cand_pms)
    report = m70_diagnostics.stage1_recall_report(
        q_sum.reshape(1, -1), c_sum, (query_pm.object_id,), labels,
        ks=ks, metric=metric)
    return {'top': top, 'scores': scores, 'report': report}


def match_with_residual(pm_a, pm_b, *, circle=None, region=None, **match_kwargs):
    """Wrap correspondence.match_pair + post_affine_residual_report.

    Uses raw ``a_matrix`` / ``translation`` from the match result when the
    repo later exposes them; otherwise falls back to SharedAlignment (with
    ``reconstructed_without_shear=True``).
    """
    if region is None and circle is not None:
        region = circle_region(circle)
    if region is None and "region" in match_kwargs:
        region = match_kwargs.pop("region")
    #: [Build P] the circle region lives in map-A (query) pixel
    #: coordinates: scope it to side A only.  The candidate map may
    #: live in a centered/different frame (smoke fixtures warp B
    #: into centered coords), where a both-sides gate keeps 0
    #: places and relied on the degenerate-region fallback.
    match_kwargs.setdefault("region_a", region)
    result = correspondence.match_pair(pm_a, pm_b, **match_kwargs)
    alignment = result['alignment']
    a_matrix = result.get('a_matrix', result.get('A'))
    translation = result.get('translation', result.get('t'))
    # Real match_pair warps x_b = A @ (x_a - median(map A anchors)) + t.
    # With a fovea region, filter map A places to the ROI disk before median.
    anchors_list = [p.anchor for p in pm_a.places]
    if region is not None:
        cx, cy, extent = (float(v) for v in region)
        anchors_list = [a for a in anchors_list
                        if hypot(a[0] - cx, a[1] - cy) <= 0.5 * extent]
    anchors = np.asarray(anchors_list, dtype=float).reshape(-1, 2)
    source_center = result.get('a_center')
    if source_center is None:
        source_center = tuple(np.median(anchors, axis=0)) if len(anchors) else pm_a.centroid
    residual = m70_diagnostics.post_affine_residual_report(
        pm_a, pm_b, alignment, a_matrix=a_matrix, translation=translation,
        source_center=source_center)
    return {'result': result, 'alignment': alignment, 'residual': residual}


def query_weights_with_auc(llrs, *, loo_aucs=None, reliabilities=None, **kwargs):
    """variable_similarity.reliability_from_auc + query_weighting.query_weights."""
    if reliabilities is None:
        if loo_aucs is None:
            raise ValueError('supply reliabilities or loo_aucs')
        reliabilities = vsim.reliability_from_auc(loo_aucs)
    return query_weighting.query_weights(llrs, reliabilities, **kwargs)


def _channel_mask(value):
    if isinstance(value, Mapping):
        return tuple(bool(value.get(ch, False)) for ch in CHANNELS)
    flags = tuple(bool(v) for v in value)
    if len(flags) != len(CHANNELS):
        raise ValueError('channel mask must follow CHANNELS')
    return flags


def place_bundles(pm, depths=None, *, provenance=(), source_views=None,
                  channel_valid=None):
    """PlaceMap + readouts (+ optional dorsal/orbit depths) -> PlaceBundle3D tuple.

    ``channel_valid`` supplies per-place channel validity: a mapping keyed by
    place_id, or a callable(place) -> bool sequence / channel mapping.  Only
    when channel_valid is None (no validity info supplied) does this default
    to ``(True,) * len(CHANNELS)`` for every Place.
    """
    by_depth = {d.place_id: d for d in (depths or ())}
    readouts = pm.readout_by_id()
    views = tuple(source_views or (pm.view_id,))
    if not views:
        views = (pm.view_id,)
    rows = []
    for p in pm.places:
        r = readouts[p.place_id]
        d = by_depth.get(p.place_id)
        place_oz = bool(getattr(p, 'observable_z', False))
        if d is not None:
            depth_oz = bool(getattr(d, 'observable', False))
            if place_oz:
                if not depth_oz:
                    raise ValueError('conflicting depth observability for ' + p.place_id)
                z = float(d.z)
                sigma = float(d.sigma_z)
                if not math.isfinite(z) or not math.isfinite(sigma) or sigma <= 0:
                    raise ValueError('invalid explicit depth for ' + p.place_id)
                if float(p.z) != z or float(p.sigma_z) != sigma:
                    raise ValueError('conflicting Place and Depth values for ' + p.place_id)
                oz = True
            else:
                oz = depth_oz
                if oz:
                    z = float(d.z)
                    sigma = float(d.sigma_z)
                    if not math.isfinite(z) or not math.isfinite(sigma) or sigma <= 0:
                        raise ValueError('invalid explicit depth for ' + p.place_id)
                else:
                    z = sigma = None
        elif place_oz:
            oz = True
            z, sigma = float(p.z), float(p.sigma_z)
            if not math.isfinite(z) or not math.isfinite(sigma) or sigma <= 0:
                raise ValueError('invalid Place depth for ' + p.place_id)
        else:
            oz = False
            z = sigma = None
        if channel_valid is None:
            mask = (True,) * len(CHANNELS)
        else:
            if callable(channel_valid):
                mask = _channel_mask(channel_valid(p))
            elif isinstance(channel_valid, Mapping):
                if p.place_id not in channel_valid:
                    raise ValueError('missing channel_valid for ' + p.place_id)
                mask = _channel_mask(channel_valid[p.place_id])
            else:
                raise TypeError('channel_valid must be a mapping or callable')
        rows.append(bundle3d.PlaceBundle3D.from_readouts(
            r, pin_id=p.place_id, object_id=pm.object_id,
            x=float(p.anchor[0]), y=float(p.anchor[1]),
            z=z, sigma_z=sigma, observable_z=oz,
            observable_mask=mask, provenance=tuple(provenance),
            rep_count=len(views), distinct_view_ids=views))
    return tuple(rows)


def epipolar_band(anchor_a, pm_a, pm_b, view_a, view_b, **kwargs):
    """Wrap bundle3d.epipolar_search_band with map centroids/extent."""
    _ea, _eb = float(pm_a.extent), float(pm_b.extent)
    _scale = (_eb / _ea) if (_ea > 0 and _eb > 0) else 1.0
    return bundle3d.epipolar_search_band(
        anchor_a, pm_a.centroid, pm_b.centroid, view_a, view_b,
        extent=kwargs.pop('extent', pm_a.extent),
        scale=kwargs.pop('scale', _scale), **kwargs)


def filter_epipolar_candidates(pm_a, pm_b, view_a, view_b, **kwargs):
    return bundle3d.filter_candidates(pm_a, pm_b, view_a, view_b, **kwargs)


def fuse_depths(observations, **kwargs):
    return bundle3d.fuse_depths(observations, **kwargs)


def optional_orbit_depth(map_a, map_b, alignment, view_a, view_b, **kwargs):
    """Dorsal orbit depth (wired at matching.m70.dorsal since Pack 1 M2)."""
    import mechanisms.motion_ego_rigidity.dorsal as dorsal
    return dorsal.orbit_depth(map_a, map_b, alignment, view_a, view_b, **kwargs)


def knob_from_vsim(confidence, params, *, modulated_channel, secondary_cue_channel=None,
                   secondary_cue_score=None, secondary_threshold,
                   already_structure_modulated=False, failure_mode='reset',
                   tau_min=0.8, tau_max=None, failure_scale=None,
                   require_unmodulated=True, pin_id=None, place_id=None,
                   query_id=None):
    """VariableSimilarity + pre-modulation secondary score -> bounded KnobDecision.

    A5 lower bound is locked to tau_min=0.8 by default even when the
    VariableSimilarity profile has min_scale=0.75 (pass tau_min to override).
    Pass a `SecondaryEvidence(..., modulated=False)` as secondary_cue_score;
    provenance is enforced by default.  Pass already_structure_modulated=True
    when correspondence already ran with vsim_mode='structure_modulated';
    the step then refuses to stack.
    """
    return bounded_knobs.decide_knob(
        confidence, modulated_channel=modulated_channel,
        secondary_cue_channel=secondary_cue_channel,
        secondary_cue_score=secondary_cue_score,
        secondary_threshold=secondary_threshold, params=params,
        tau_min=tau_min, tau_max=tau_max, failure_scale=failure_scale,
        failure_mode=failure_mode, already_modulated=already_structure_modulated,
        require_unmodulated=require_unmodulated,
        pin_id=pin_id, place_id=place_id, query_id=query_id)
