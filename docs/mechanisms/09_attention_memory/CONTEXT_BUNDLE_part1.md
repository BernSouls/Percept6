# CONTEXT BUNDLE — 09_attention_memory

HEAD: c913afbd1ad3c35f9e75a7596b165e0bf8bb7dcb  (commit date 2027-01-01)

## Owned files (primary ownership)

- `attention_memory/__init__.py` (0 lines)
- `attention_memory/adapters.py` (52 lines)
- `attention_memory/attention_cfg.py` (32 lines)
- `attention_memory/attention_wiring.py` (234 lines)
- `attention_memory/freeze_witnesses.py` (159 lines)
- `attention_memory/memory_attention.py` (1202 lines)
- `attention_memory/partgraph.py` (160 lines)
- `attention_memory/provisional_seeds.py` (288 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:attention_memory/__init__.py`
- block 3: `owned:attention_memory/adapters.py`
- block 4: `owned:attention_memory/attention_cfg.py`
- block 5: `owned:attention_memory/attention_wiring.py`
- block 6: `owned:attention_memory/freeze_witnesses.py`
- block 7: `owned:attention_memory/memory_attention.py`
- block 8: `owned:attention_memory/partgraph.py`
- block 9: `owned:attention_memory/provisional_seeds.py`
- block 10: `ext:contracts/contracts.py:CHANNELS`
- block 11: `ext:motion_ego_rigidity/keyframe.py:AnchorResult`
- block 12: `ext:motion_ego_rigidity/keyframe.py:Status`
- block 13: `ext:motion_ego_rigidity/projectors.py:Ortho`
- block 14: `caller:orchestrator/runner.py:21`
- block 15: `caller:orchestrator/runner.py:320`
- block 16: `caller:orchestrator/runner.py:423`
- block 17: `caller:scripts/eval_figure_iou.py:413`
- block 18: `caller:scripts/f1_probe.py:1`
- block 19: `caller:scripts/f1_probe.py:62`
- block 20: `caller:scripts/f1_probe.py:103`
- block 21: `caller:similarity_scoring/pipeline.py:292`
- block 22: `caller:similarity_scoring/pipeline.py:385`
- block 23: `caller:similarity_scoring/pipeline.py:414`
- block 24: `__PINS__`

### `attention_memory/__init__.py:1-0`

```python

```

### `attention_memory/adapters.py:1-52`

```python
"""Glue to your repo. Functions are injected, so nothing here imports it."""
import numpy as np
from motion_ego_rigidity.keyframe import AnchorResult, Status
from motion_ego_rigidity.projectors import Ortho


def ortho_from_pose(pose, sample_points):
    """OrthographicPose -> (Ortho, R, t3). Checks the assumed xy = s*(R X)[:2] + t."""
    R = np.array(pose.R, float)
    t = np.r_[np.array(pose.t, float) / pose.scale, 0.0]
    proj = Ortho(pose.scale)
    X = np.asarray(sample_points, float)
    if not np.allclose(proj.project(X @ R.T + t), pose.project(X)[0], atol=1e-6):
        raise ValueError("OrthographicPose.project convention differs from adapter")
    return proj, R, t


def require_frame(depths, view_id):
    bad = [d.place_id for d in depths if d.frame_view_id != view_id]
    if bad:
        raise ValueError(f"depths not in frame {view_id}: {bad[:3]}")
    return [d for d in depths if d.observable]


def verify_anchor(verify_cloud, build_inputs, refresh_2d=None,
                  min_correspondences=4, **verify_kwargs):
    """build_inputs(obs, reasons, allow_3d) -> None, or
    (cloud, correspondences, depth_order_edges, inlier_ids(result)).
    Edges must be in the target view's frame."""
    def anchor(obs, reasons, allow_3d):
        #: [Build Q guard] allow_3d is enforced HERE, not delegated:
        #: with allow_3d=False the 3D verification never runs (no
        #: cloud build, no verify_cloud) -- fall back to the 2D
        #: refresh on drift, else abstain.
        if not allow_3d:
            if refresh_2d and "drift" in reasons and refresh_2d(obs):
                return AnchorResult(Status.REFRESHED_2D)
            return AnchorResult(Status.ABSTAINED)
        inputs = build_inputs(obs, reasons, allow_3d)
        if inputs is None:
            if refresh_2d and "drift" in reasons and refresh_2d(obs):
                return AnchorResult(Status.REFRESHED_2D)
            return AnchorResult(Status.ABSTAINED)
        cloud, corr, edges, inlier_ids = inputs
        r = verify_cloud(cloud, corr, depth_order_edges=edges,
                         min_correspondences=min_correspondences, **verify_kwargs)
        if r.n_correspondences < min_correspondences:
            return AnchorResult(Status.ABSTAINED)
        if not r.accepted:
            return AnchorResult(Status.REJECTED)
        return AnchorResult(Status.ACCEPTED, tuple(inlier_ids(r)))
    return anchor
```

### `attention_memory/attention_cfg.py:1-32`

```python
"""Runner attention-object construction (extracted from runner).

Stage-2 Step 2: verbatim move of ``Stage1Runner._get_attn``;
``runner._get_attn`` now delegates here.  Zero behaviour change.
"""
from attention_memory.memory_attention import AttentionConfig, MemoryAttention


def get_attn(runner):
    #: [Build Z6] lazily-created MemoryAttention (keyframe bank
    #: + multi-cue verdicts). [Part 4] Z5 bundle sole path: the
    #: attention object always exists (the disabled-Z5 None
    #: return and every ``enable_z5_fixes`` gate are deleted).
    attn = getattr(runner, "_attn", None)
    if attn is None:
        # [Build Z7b] borderline abstain band 0.04 around
        # tau_relax_median (library default stays 0.0 = disabled,
        # preserving the Z6 unit-test contract; the live runner
        # opts in).  Abstention never relaxes/vetoes on its own:
        # absence of evidence keeps the legacy coast.
        # [Build Z7f] freeze_min_info 1.8: the runner also opts
        # in to the bottom-up information-content floor for
        # slot-0 freezing (library default 0.0 = disabled),
        # with the audit's 3-frame coherent-prototype warm-up
        # (a single rich gated frame no longer freezes slot 0
        # permanently).  Evidence + rationale in AttentionConfig.
        attn = MemoryAttention(AttentionConfig(
            abstain_band=0.04, freeze_min_info=1.8,
            freeze_warmup_frames=3, freeze_proto_gate=15.0,
            freeze_min_enc_contrast=0.05))
        runner._attn = attn
    return attn

```

### `attention_memory/attention_wiring.py:1-234`

```python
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

import similarity_scoring.bounded_knobs as bounded_knobs
import geometry_3d.bundle3d as bundle3d
import similarity_scoring.query_weighting as query_weighting
import diagnostics_eval.diagnostics as m70_diagnostics

from contracts.contracts import CHANNELS
import contracts.contracts as contracts
import similarity_scoring.correspondence as correspondence
import similarity_scoring.retrieval as retrieval
import similarity_scoring.variable_similarity as vsim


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
    import motion_ego_rigidity.dorsal as dorsal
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

```

### `attention_memory/freeze_witnesses.py:1-159`

```python
"""Freeze witnesses for bank slot-0 (extracted from runner).

Stage-2 Step 2: verbatim moves of ``Stage1Runner._freeze_enc_contrast``
and ``._freeze_fg_motion_frac`` with the runner-state inputs made
explicit (``image``/``frame_enc_map``/``last_ego_T``); the runner
methods delegate.  Zero behaviour change.
"""
import math

import numpy as np


def freeze_enc_contrast(image, frame_enc_map, snap):
    """[Build Z8d L7] same-frame pre-pop enclosure contrast
    at candidate snapshot anchors: median enc_map at anchors
    minus the 2px frame-border median.  None (witness absent,
    never a deferral) when the current frame or anchors are
    unavailable or anything raises."""
    try:
        _arr = image
        if _arr is None or snap is None:
            return None
        _arr = np.asarray(_arr)
        _pts = np.asarray(getattr(snap, "anchors", None), float)
        if _pts.ndim != 2 or len(_pts) == 0:
            return None
        _enc = frame_enc_map(_arr)
        _xi = np.clip(_pts[:, 0].round().astype(int),
                      0, _enc.shape[1] - 1)
        _yi = np.clip(_pts[:, 1].round().astype(int),
                      0, _enc.shape[0] - 1)
        _border = np.concatenate([
            _enc[:2].ravel(), _enc[-2:].ravel(),
            _enc[:, :2].ravel(), _enc[:, -2:].ravel()])
        # [Cleanup-5] B5 border can't-tell is encoded as the
        # neutral 0.5 (exact float).  Both medians here were
        # abstain-dominated (border band is ALL abstain;
        # anchors near the border abstain too), collapsing
        # the contrast to exactly 0.0 and deferring slot-0
        # freeze forever (measured pro cat1: contrast 0.093
        # at t1 then 0.0 t3+; bank never formed vs baseline
        # freeze t5).  Exclude abstains from BOTH medians --
        # can't-tell is absent evidence, in EITHER term; a
        # side with no measured pixels returns None (witness
        # absent, never a deferral -- existing semantics).
        _avals = _enc[_yi, _xi]
        _avals = _avals[_avals != 0.5]
        _bvals = _border[_border != 0.5]
        if not len(_avals) or not len(_bvals):
            return None
        return float(np.median(_avals) - np.median(_bvals))
    except Exception:
        return None


def freeze_fg_motion_frac(snap, prev_pos=None, cur_pos=None,
                          last_ego_T=None):
    """[L7 audit] Fraction of snapshot anchors mapped to a
    track that ACTUALLY MOVED this frame (>= 0.5 px).

    Each anchor takes its nearest ``cur_pos`` track within
    the snapshot support radius; the anchor counts only when
    that track is present in BOTH ``prev_pos`` and
    ``cur_pos`` with displacement >= 0.5 px -- ego-compensated
    (``cur - (s*prev@R.T + t)``) when ``self._last_ego_T`` is
    valid, raw otherwise.  ``_last_ego_T`` is cleared at
    ``step_frame`` entry and stashed mid-frame, so a non-None
    value seen here (inside ``_update_ordinal_cues``, later
    the same frame) is this frame's transform -- never a
    stale t-1 ego.  Proximity alone NEVER counts: static
    tracks (0 px/frame) yield 0.0 and cannot rescue a low
    enclosure contrast.  Returns None (never rescues on
    unmeasured motion) when anchors are unavailable or
    ``prev_pos``/``cur_pos`` is missing/empty."""
    try:
        if snap is None:
            return None
        _pts = np.asarray(getattr(snap, "anchors", None), float)
        if _pts.ndim != 2 or len(_pts) == 0:
            return None
        if not prev_pos or not cur_pos:
            return None
        # Ego model (same parsing/validation as the L2b
        # parallax consumer): array (3, 2) -> (s, R, t), else
        # a (s, R, t) tuple.  Anything malformed/non-finite
        # falls back to raw displacement.
        _ego = None
        _T = last_ego_T
        if _T is not None:
            try:
                if isinstance(_T, np.ndarray) and _T.shape == (3, 2):
                    _s_e = float(np.linalg.norm(_T[0]))
                    _R_e = np.asarray(_T[:2], float) / max(_s_e, 1e-9)
                    _t_e = np.asarray(_T[2], float).reshape(-1)
                else:
                    _s_e = float(_T[0])
                    _R_e = np.asarray(_T[1], float)
                    _t_e = np.asarray(_T[2], float).reshape(-1)
                if (_s_e > 1e-6 and math.isfinite(_s_e)
                        and _R_e.shape == (2, 2)
                        and _t_e.shape == (2,)
                        and np.isfinite(_R_e).all()
                        and np.isfinite(_t_e).all()):
                    _ego = (_s_e, _R_e, _t_e)
            except (TypeError, ValueError, AttributeError,
                    IndexError):
                _ego = None
        # Per-track motion residual for tracks in BOTH dicts.
        _moving = {}
        for _tid in cur_pos:
            if _tid not in prev_pos:
                continue
            try:
                _pv = np.asarray(prev_pos[_tid], float).reshape(-1)
                _cv = np.asarray(cur_pos[_tid], float).reshape(-1)
                if _pv.size < 2 or _cv.size < 2:
                    continue
                _pv, _cv = _pv[:2], _cv[:2]
                if not (np.isfinite(_pv).all()
                        and np.isfinite(_cv).all()):
                    continue
                if _ego is not None:
                    _s_e, _R_e, _t_e = _ego
                    _res = float(np.linalg.norm(
                        _cv - (_s_e * (_pv @ _R_e.T) + _t_e)))
                else:
                    _res = float(np.linalg.norm(_cv - _pv))
                _moving[_tid] = _res >= 0.5
            except (TypeError, ValueError, AttributeError,
                    IndexError):
                continue
        # Current-frame track positions for anchor matching.
        _tids = []
        _txy = []
        for _tid, _xy in cur_pos.items():
            try:
                _v = np.asarray(_xy, float).reshape(-1)
                if _v.size < 2 or not np.isfinite(_v[:2]).all():
                    continue
                _tids.append(_tid)
                _txy.append(_v[:2])
            except (TypeError, ValueError, AttributeError,
                    IndexError):
                continue
        if not _tids:
            return None
        _txy = np.asarray(_txy, float)
        _sr = float(getattr(snap, "support_radius", 0.0) or 0.0)
        _tol = _sr if _sr > 0 else 28.0
        _d = np.linalg.norm(_pts[:, None, :] - _txy[None, :, :],
                            axis=2)
        _near = _d.argmin(axis=1)
        _hit = np.zeros(len(_pts), bool)
        for _i in range(len(_pts)):
            if float(_d[_i, _near[_i]]) <= _tol:
                _hit[_i] = bool(_moving.get(_tids[_near[_i]], False))
        return float(_hit.mean())
    except (TypeError, ValueError, AttributeError, IndexError):
        return None

```

### `attention_memory/memory_attention.py:1-1202`

```python
"""[Build Z6] Memory-verified attention: multi-cue verification
against a pose-safe keyframe bank.

Extracted from the Z5 single-channel checks that used to live in
``p6ext/runner.py`` (median STRUCTURE cosine vs one frozen seeded
reference, thresholds 0.66/0.50).  Z6 replaces that with:

* Independent per-cue scores -- COLOUR, SURFACE, BOUNDARY,
  STRUCTURE (median cosine over greedy proximity-matched place
  pairs) plus COVERAGE (Dice overlap of the two anchor sets at the
  enrollment support radius).  A cue that cannot be measured
  abstains as ``None``; it never votes 0.0.
* An inspectable combine rule calibrated offline (<1 s) on the
  saved cat1+cat5 Z5 traces over the 90 healthy coast decision
  points plus the cat5 t238/t239 false lock:

      relax  iff  median(cues) < tau_relax_median
               or (mean(cues) < tau_relax_mean and >= 2 cues
                   below their warn floors)
      veto   iff  median(cues) < tau_veto_median
               or (mean(cues) < tau_veto_mean and >= 2 cues
                   below their warn floors)

  Calibration result (see docs/verification/xray_z6/findings.md):
  on those decision points the Z5 STRUCTURE-only < 0.66 rule
  false-relaxes 14/90 healthy coast points (healthy STRUCTURE
  dips to 0.40 while the wrong lock's pre-build STRUCTURE is
  0.646 -- the advertised 0.014 margin), whereas the multi-cue
  rule false-relaxes 0/90 and still catches the wrong lock at
  the t239 gate (first gate scoring the wrong build; median
  0.61 vs healthy-coast median floor 0.63).  The median makes a
  single corrupted cue unable to move the decision either way
  (verified cue-by-cue on trace points); the mean+corroboration
  clause restores sensitivity when the corrupted cue was the
  already-weakest one.  STRUCTURE abstains when the candidate /
  reference descriptor regimes differ (gated vs ungated build):
  comparing across regimes would fabricate a mismatch.
* A bounded keyframe bank (``max_keyframes``, slot 0 = anchor
  frozen from the first verified motion-seeded build, never
  overwritten).  Further keyframes are admitted only when the
  candidate verifies clearly against the existing bank AND is
  sufficiently distinct in layout (fraction of candidate anchors
  with no bank anchor within one support radius).  Verification
  scores against every bank entry and keeps the best, so a
  genuine pose change holding its own keyframe keeps holding;
  a slot-0 floor stops a poisoned entry from vouching alone.
  Unverified sway/drift frames (cat5 t193-203: median ~0.73-0.79
  vs slot 0, distinctness ~0.00 by candidate anchors) fail both
  bars and never enter.

All thresholds live in :class:`AttentionConfig`; this module has
no knowledge of videos, coordinates, or runner state beyond the
place-map snapshots it is handed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover - scipy is a hard dep elsewhere
    cKDTree = None  # type: ignore[assignment]

DESCRIPTOR_CUES: Tuple[str, ...] = ("COLOUR", "SURFACE", "BOUNDARY",
                                    "STRUCTURE")
ALL_CUES: Tuple[str, ...] = DESCRIPTOR_CUES + ("COVERAGE",)
_CUE_ATTR = {"COLOUR": "colour", "SURFACE": "surface",
             "BOUNDARY": "boundary", "STRUCTURE": "structure"}


class SnapshotError(ValueError):
    """A place map could not be snapshotted (typed, expected)."""


@dataclass(frozen=True)
class AttentionConfig:
    """Every knob of the memory-attention rule (Z5 literals retired
    to here: relax 0.66 -> tau_relax_median, veto 0.50 ->
    tau_veto_median, coast horizon 90 stays a runner gate-age
    concern, pair floor 8 -> min_pairs)."""
    min_places: int = 8
    min_pairs: int = 8
    coast_horizon_calls: int = 90
    min_cues: int = 3
    tau_relax_median: float = 0.62
    tau_relax_mean: float = 0.645
    # [Build Z7b] half-width of the borderline abstain band around
    # tau_relax_median: entry medians inside
    # [tau_relax_median - abstain_band, tau_relax_median + abstain_band]
    # abstain ("borderline_band") instead of knife-edge relaxing or
    # blindly holding.  Default 0.0 = disabled (Z6 contract preserved
    # bit-for-bit); the runner enables 0.04.  Width evidence (Z7a
    # traces, slot-0-relative): healthy-hold minima cat1 0.706 /
    # cat5 0.655, historical wrong-pm point 0.61; untouched cat3 was
    # NOT used to tune this (its 0.607 minimum is a check, not a fit).
    abstain_band: float = 0.0
    # [Build Z7f] bottom-up information-content floor for slot-0
    # freezing: freeze_anchor defers (returns False, counted on
    # MemoryAttention.deferred_low_info) while the candidate gated
    # build's snapshot_richness is below this floor, instead of
    # permanently locking slot 0 onto the first gated build even
    # when it spans a flat, low-information uniform surface.
    # Default 0.0 = disabled (Z6/Z7e contract preserved bit-for-bit:
    # richness is below 0.0 never); the live runner opts in.
    # Threshold evidence (fitted on synthetic archetypes + cat1/
    # cat5 gated builds ONLY; cat3/white measured afterwards as
    # untouched checks): with the audit-revised metric (stripped
    # COLOUR MAD + local BOUNDARY variation) accepted freeze
    # builds score cat1 t41 3.43 / cat5 t5 3.24; full gated-series
    # minima 2.86 (cat1) / 2.44 (cat5).  The runner floor sits
    # between the textured-flat synthetic archetype and the
    # weakest gated cat build (see tests for the archetype values
    # under this metric).
    freeze_min_info: float = 0.0
    # [Build Z7f audit revision] provisional warm-up: when the
    # floor is enabled, slot 0 freezes only after this many
    # CONSECUTIVE gated, richness-clearing frames whose stripped-
    # COLOUR prototypes stay within freeze_proto_gate of the
    # streak's first frame (common-fate/fg coherence proxy from
    # existing mats).  A low-info gated frame or a prototype jump
    # restarts the streak.  [Build Z7g bug #5] an UNGATED frame
    # also resets it (note_ungated_frame, called by the runner):
    # Z7f's neutral ungated handling let non-consecutive gated
    # builds complete the streak.  Inert when freeze_min_info == 0
    # (legacy).
    # Consecutive-frame prototype distances on cat1/cat5 gated
    # series: median ~0.9, p90 ~4-5, max 13.7 -- gate 15.0 sits
    # just above the genuine-motion max.
    freeze_warmup_frames: int = 3
    freeze_proto_gate: float = 15.0
    # [Build Z8d L7] pre-pop enclosure-contrast floor for slot-0
    # freezing: when > 0, freeze_anchor additionally defers while
    # the same-frame enclosure contrast at the candidate snapshot
    # anchors (median enc_map at anchors minus frame-border
    # median, measured by the RUNNER on the current frame -- never
    # a stale t-1 map, never an F-mask enc-delta that cannot exist
    # before the first pop) is below this floor.  Default 0.0 =
    # disabled (legacy bit-for-bit); the live runner opts in at
    # 0.05, calibrated from measured freeze-attempt contrasts:
    # cat1 attempts 0.063-0.161 (its gated-snapshot contrast p50
    # is ~0.01, so any floor >= ~0.1 would block slot 0
    # indefinitely), cat5 >= 0.318, cat3 >= 0.485, white >= 0.912.
    # The witness only ever DEFERS (streak reset, counted on
    # deferred_low_enc); it never loosens the richness floor or
    # the gating/warm-up guards, and an unmeasured contrast
    # (None) never defers.
    freeze_min_enc_contrast: float = 0.0
    # [L7 completion; Part 4 split] the fg-motion enclosure rescue
    # and the 10-frame provisional revocation (note_slot0_verdict)
    # are UNCONDITIONAL.  The border-fraction deferral and the
    # periodic-regularity (``median_reg``/L5c) deferral are DELETED:
    # both blocked legitimate freezes (border-touching subjects;
    # tabby fur rating 0.99 periodic).
    tau_veto_median: float = 0.55
    tau_veto_mean: float = 0.60
    min_low_cues: int = 2
    warn_floors: Tuple[Tuple[str, float], ...] = (
        ("COLOUR", 0.80), ("SURFACE", 0.70), ("BOUNDARY", 0.60),
        ("STRUCTURE", 0.55), ("COVERAGE", 0.62))
    slot0_floor_median: float = 0.50
    nonanchor_hold_median: float = 0.72
    # keyframe bank
    max_keyframes: int = 5
    admit_median_min: float = 0.80
    admit_mean_min: float = 0.78
    admit_slot0_median_min: float = 0.65
    admit_distinct_min: float = 0.15
    # memory-verified region expansion (defect-2 repair)
    expand_min_median: float = 0.60
    expand_pair_structure_min: float = 0.30


@dataclass
class PlaceSnapshot:
    anchors: np.ndarray                      # (n, 2) float64
    mats: Dict[str, np.ndarray]              # cue -> (n, d) float64
    support_radius: float
    gated: bool
    #: [L11] optional per-anchor anisotropy side-car, row-aligned
    #: with ``anchors``: ``(theta, var_across, var_along, dim)`` or
    #: None per row.  Metadata ONLY -- never part of any descriptor
    #: matrix; None (the default) leaves scoring bit-identical.
    aniso_meta: Optional[Sequence[Optional[Tuple[float, float, float,
                                                  int]]]] = None

    @property
    def n(self) -> int:
        return int(self.anchors.shape[0])


@dataclass
class PairScore:
    cue_scores: Dict[str, Optional[float]]
    n_matched: int
    median: Optional[float]
    mean: Optional[float]
    cand_idx: np.ndarray                     # matched candidate rows
    ref_idx: np.ndarray                      # matched reference rows
    structure_cos: Optional[np.ndarray]      # aligned with pairs
    regime_guarded: bool


@dataclass
class AttentionVerdict:
    action: str                              # hold|relax|veto|abstain
    combined_score: Optional[float]          # mean over available cues
    median_score: Optional[float]
    cue_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    n_matched: int = 0
    active_kf_count: int = 0
    best_kf: Optional[int] = None
    slot0_median: Optional[float] = None
    regime_guarded: bool = False  # True only on regime_mismatch abstain (see score_against)
    reason: str = ""


def snapshot_from_pm(pm, gated: bool,
                     cfg: AttentionConfig) -> PlaceSnapshot:
    """Snapshot (anchors, per-cue readout matrices, support) from a
    place map.  Raises :class:`SnapshotError` with a typed reason on
    any shape/alignment problem (stub maps included); unexpected
    errors propagate so real bugs fail loudly."""
    try:
        anchors = np.asarray([tuple(map(float, p.anchor))
                              for p in pm.places], float)
    except (AttributeError, TypeError, ValueError, IndexError) as e:
        raise SnapshotError(f"anchors_unreadable:{e}") from e
    if anchors.ndim != 2 or anchors.shape[1:] != (2,) \
            or len(anchors) < cfg.min_places:
        raise SnapshotError("anchors_bad_shape")
    if not np.isfinite(anchors).all():
        raise SnapshotError("anchors_nonfinite")
    mats: Dict[str, np.ndarray] = {}
    for cue in DESCRIPTOR_CUES:
        attr = _CUE_ATTR[cue]
        try:
            readouts = pm.readouts
            mat = np.asarray([tuple(map(float, getattr(r, attr)))
                              for r in readouts], float)
        except (AttributeError, TypeError, ValueError, IndexError) as e:
            raise SnapshotError(f"readout_{attr}_unreadable:{e}") from e
        if mat.ndim != 2 or mat.shape[0] != len(anchors) \
                or mat.shape[1] < 1:
            raise SnapshotError(f"readout_{attr}_bad_shape")
        if not np.isfinite(mat).all():
            raise SnapshotError(f"readout_{attr}_nonfinite")
        mats[cue] = mat
    sup = float(getattr(pm, "support_radius", 0.0) or 0.0)
    return PlaceSnapshot(anchors=anchors, mats=mats,
                         support_radius=sup, gated=bool(gated))


def try_snapshot(pm, gated: bool,
                 cfg: AttentionConfig) -> Optional[PlaceSnapshot]:
    """Snapshot or None (abstain) on expected shape problems only."""
    if pm is None:
        return None
    try:
        return snapshot_from_pm(pm, gated, cfg)
    except SnapshotError:
        return None


def _aniso_params(meta):
    """[L11] Validate one anisotropy side-car tuple
    ``(theta, var_across, var_along, dim)`` (``theta`` = NORMAL
    angle; ``n = (cos, sin)``, ``t = (-sin, cos)``).  Returns
    ``((nx, ny), (tx, ty), ratio)`` or None (isotropic fallback:
    missing/malformed, non-finite or negative variance, ``dim``
    not in (1, 2)).  ``ratio = 1/sqrt(10)`` for dim 1, else
    ``clip(sqrt(var_across / max(eps, var_along)), 1/sqrt(10), 1.0)``
    -- the lower clamp matches the dim-1 ratio so a degenerate
    ``var_across = 0`` corner cannot claim a 1000x discount; the
    same law as ``p6ext.deform._aniso_params``."""
    if meta is None:
        return None
    try:
        theta, var_across, var_along, dim = meta
    except (TypeError, ValueError):
        return None
    if isinstance(dim, bool) or dim not in (1, 2):
        return None
    # [p6ext audit] bools are ints: float(True) == 1.0 would pass
    # the finite/variance guards below as a degenerate angle of 1.
    if isinstance(theta, bool) or isinstance(var_across, bool) \
            or isinstance(var_along, bool):
        return None
    try:
        theta = float(theta)
        var_across = float(var_across)
        var_along = float(var_along)
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(v) for v in (theta, var_across, var_along)):
        return None
    if var_across < 0.0 or var_along < 0.0:
        return None
    if dim == 1:
        ratio = 1.0 / np.sqrt(10.0)
    else:
        ratio = min(1.0, max(1.0 / np.sqrt(10.0), float(np.sqrt(
            var_across / max(1e-12, var_along)))))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    return ((c, s), (-s, c), float(ratio))


def _aniso_distance(delta, meta):
    """[L11] Anisotropic displacement magnitude in PIXEL units:
    ``sqrt(d_n^2 + (ratio*d_t)^2)`` for displacement ``delta``.
    No sigma normalisation: a huge ``var_across`` must not shrink
    a real displacement toward zero.  Without valid metadata the
    Euclidean length is returned."""
    prm = _aniso_params(meta)
    if prm is None:
        return float(np.linalg.norm(delta))
    (nx, ny), (tx, ty), ratio = prm
    dn = float(delta[0]) * nx + float(delta[1]) * ny
    dt = float(delta[0]) * tx + float(delta[1]) * ty
    return float(np.sqrt(dn * dn + (ratio * dt) ** 2))


def _greedy_pairs(ref_a: np.ndarray, cand_a: np.ndarray,
                  radius: float,
                  aniso_meta=None,
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one proximity matching (ascending distance,
    deterministic tie-break), vectorised via KD-tree ball query.

    [L11; Part 4 sole path] With ``aniso_meta``
    (row-aligned with ``ref_a``, in the ref frame), the sort
    distance of a pair is the pixel-unit anisotropic distance
    ``d_tilde`` instead of the Euclidean one.  The KD-tree ball
    radius is unchanged (``d_tilde <= euclid``, so
    ``{euclid <= r} ⊆ {d_tilde <= r}``: the unchanged Euclidean
    ball is a SUBSET of the anisotropic gate -- it drops long
    along-axis pairs where ``d_tilde <= r < euclid``, an accepted
    recall trade for the pixel-unit discount) and the (distance,
    i, j) sort/tie-break is unchanged."""
    if cKDTree is not None:
        ref_tree = cKDTree(ref_a)
        cand_tree = cKDTree(cand_a)
        raw = ref_tree.query_ball_tree(cand_tree, radius)
        cand_pairs = []
        for i, js in enumerate(raw):
            for j in js:
                cand_pairs.append(
                    (float(np.linalg.norm(ref_a[i] - cand_a[j])), i, j))
    else:  # pragma: no cover - scipy present in this repo
        d = np.linalg.norm(ref_a[:, None, :] - cand_a[None, :, :], axis=2)
        ii, jj = np.where(d <= radius)
        cand_pairs = [(float(d[i, j]), int(i), int(j))
                      for i, j in zip(ii, jj)]
    if aniso_meta is not None:  # [Part 4] meta presence is the switch
        _metas = list(aniso_meta)
        cand_pairs = [
            ((_aniso_distance(cand_a[j] - ref_a[i],
                               _metas[i] if i < len(_metas) else None)
              if _aniso_params(_metas[i] if i < len(_metas) else None)
              is not None else _dist),
             i, j)
            for _dist, i, j in cand_pairs]
    cand_pairs.sort()
    used_r, used_c = set(), set()
    ri, ci = [], []
    for _dist, i, j in cand_pairs:
        if i in used_r or j in used_c:
            continue
        used_r.add(i)
        used_c.add(j)
        ri.append(i)
        ci.append(j)
    return (np.asarray(ri, int), np.asarray(ci, int))


def _median_cosine(ref_m: np.ndarray, cand_m: np.ndarray,
                   ri: np.ndarray, ci: np.ndarray,
                   min_pairs: int,
                   use_cols: Optional[slice] = None,
                   pair_valid: Optional[np.ndarray] = None
                   ) -> Tuple[Optional[float],
                              Optional[np.ndarray]]:
    a = ref_m[ri]
    b = cand_m[ci]
    if use_cols is not None:
        a = a[:, use_cols]
        b = b[:, use_cols]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    ok = (na > 0) & (nb > 0)
    if pair_valid is not None:
        ok = ok & np.asarray(pair_valid, bool)
    cos = np.full(len(ri), np.nan)
    if ok.any():
        cos[ok] = np.einsum("ij,ij->i", a[ok], b[ok]) / (na[ok] * nb[ok])
    if int(ok.sum()) < min_pairs:
        return None, cos
    return float(np.median(cos[ok])), cos


def _colour_pair_valid(ref_m: np.ndarray, cand_m: np.ndarray,
                       ri: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """[Build Z7f audit fix] per-pair validity for COLOUR v2 cosine.

    The 8-slot COLOUR descriptor ends with metadata (slot 6 =
    confidence, slot 7 = abstain flag): scoring all 8 dims made
    two abstained places (identical flag vectors) and two neutral
    achromatic surfaces (black vs white, both ~zero chroma) score
    cosine +1.000 -- perfect agreement harvested from absence of
    evidence.  A pair counts only when BOTH patches actually
    measured colour (slot 7 < 0.5 abstain flag clear, slot 6 >=
    0.2 confidence) AND both are chromatic enough for a direction
    to exist (||(a*, b*)|| >= 3 Lab on the first pooled pair).
    Cosine itself is computed on slots :6 by the caller.  Mats
    without the v2 metadata tail (< 8 dims, legacy stubs) pass
    every pair -- no evidence was ever claimed there.
    [Phase A] this helper is v2-layout-only: the production v1
    COLOUR (61 dims) has NO conf/abstain slots -- slots 6/7 there
    are sector-3 (a*, b*), and every v1 row is a measured Lab
    mean (there is no abstained-row concept).  Mats of any width
    other than exactly 8 therefore pass every pair; the old
    `< 8` guard wrongly filtered v1-width mats on sector-3 Lab
    values whenever a caller reached this helper directly.

    [Build Z7g bug #1 fix] the chroma-existence test now also
    accepts a genuinely chromatic OUTER ring (slots 2:4) when the
    inner patch is neutral: a place centred on a grey surface
    next to a vivid coloured boundary carries real colour
    evidence in its outer ring, and the inner-only test dropped
    those pairs wholesale.  Neutral-on-neutral pairs (both rings
    achromatic, e.g. black vs white) still abstain."""
    a = ref_m[ri]
    b = cand_m[ci]
    # [p6ext audit] guard BOTH mats: a short/degenerate candidate
    # mat raised IndexError on b[:, 7] instead of passing pairs.
    # [Phase A] exactly-8 only (see docstring): wider mats (v1
    # 61-dim) have no metadata tail to test.
    if a.ndim != 2 or a.shape[1] != 8 or b.ndim != 2 or b.shape[1] != 8:
        return np.ones(len(ri), bool)
    ok = (a[:, 7] < 0.5) & (b[:, 7] < 0.5) \
        & (a[:, 6] >= 0.2) & (b[:, 6] >= 0.2) \
        & (np.maximum(np.hypot(a[:, 0], a[:, 1]),
                      np.hypot(a[:, 2], a[:, 3])) >= 3.0) \
        & (np.maximum(np.hypot(b[:, 0], b[:, 1]),
                      np.hypot(b[:, 2], b[:, 3])) >= 3.0)
    return ok


def score_against(ref: PlaceSnapshot, cand: PlaceSnapshot,
                  cfg: AttentionConfig) -> PairScore:
    """Score ``cand`` against one bank entry.  Abstentions are
    honest ``None`` per cue (never 0.0).

    [Build Z7a hygiene] ``regime_guarded`` (STRUCTURE abstains when
    the two snapshots' gated regimes differ) is defence-in-depth
    for direct ``score_against`` callers only.

    [Build Z7e regime contract] ``verify`` no longer abstains
    wholesale on a candidate/bank regime mismatch: bank entries
    remain gated-only (``freeze_anchor``/``consider_admission``
    require ``gated=True``), but live candidates are legitimately
    ungated whenever the motion gate abstains, and the patch-local
    cues stay comparable across that divide (measured same-image
    gated-vs-ungated: COLOUR 0.84 / SURFACE 1.00 / BOUNDARY 0.82;
    STRUCTURE is population/object-frame dependent and abstains).
    Cross-regime verdicts carry ``regime_guarded=True``.

    [L11; Part 4 sole path] the greedy pair matching is re-sorted by
    the ref snapshot's ``aniso_meta`` pixel-unit distances whenever
    the side-car is present; cue descriptors are never altered."""
    rad = float(cand.support_radius or ref.support_radius or 0.0)
    regime_guarded = bool(ref.gated != cand.gated)
    scores: Dict[str, Optional[float]] = {c: None for c in ALL_CUES}
    empty = PairScore(scores, 0, None, None,
                      np.zeros(0, int), np.zeros(0, int), None,
                      regime_guarded)
    if rad <= 0.0 or ref.n < cfg.min_places or cand.n < cfg.min_places:
        return empty
    #: [L11] the ref snapshot's anisotropy side-car (ref frame)
    #: re-sorts the greedy pairs by pixel-unit d_tilde; the
    #: descriptors/cues below are untouched either way.
    ri, ci = _greedy_pairs(ref.anchors, cand.anchors, rad,
                           aniso_meta=getattr(ref, "aniso_meta", None))
    if len(ri) < cfg.min_pairs:
        return empty
    struct_cos: Optional[np.ndarray] = None
    for cue in DESCRIPTOR_CUES:
        if regime_guarded and cue == "STRUCTURE":
            continue  # descriptors incomparable across regimes
        if cue == "COLOUR" and ref.mats[cue].shape[1] == 8:
            # [Build Z7f audit fix] v2 metadata slots (conf/abstain)
            # never enter the cosine, and pairs without a genuine
            # chromatic measurement on both sides abstain instead
            # of scoring +1.000 on flag agreement.
            # [Phase A] v2-stub-only branch: the compact v2
            # descriptor is deleted and production v1 COLOUR (61
            # dims, every slot appearance -- 48 sector Lab + 3
            # circular + anchor Lab + coarse + appended) has no
            # metadata tail to mask, so v1 always takes the plain
            # full-width cosine below.
            s, cos = _median_cosine(
                ref.mats[cue], cand.mats[cue], ri, ci, cfg.min_pairs,
                use_cols=slice(0, 6),
                pair_valid=_colour_pair_valid(ref.mats[cue],
                                              cand.mats[cue], ri, ci))
        else:
            s, cos = _median_cosine(ref.mats[cue], cand.mats[cue], ri, ci,
                                    cfg.min_pairs)
        scores[cue] = s
        if cue == "STRUCTURE":
            struct_cos = cos
    # [Build Z7f audit fix] asymmetric recall coverage when a
    # gated bank entry scores an ungated (foveal/still) candidate:
    # Dice penalises the candidate's smaller place count twice and
    # biases borderline medians into the abstain band.  Recall
    # (matched bank places / bank places) asks the production
    # question -- how much of the frozen reference did this build
    # re-observe?  Same-regime pairs keep symmetric Dice.
    if regime_guarded and ref.gated and not cand.gated:
        scores["COVERAGE"] = float(len(ri) / max(int(ref.n), 1))
    else:
        scores["COVERAGE"] = float(2.0 * len(ri) / (ref.n + cand.n))
    avail = [scores[c] for c in ALL_CUES if scores[c] is not None]
    med = float(np.median(avail)) if avail else None
    mean = float(np.mean(avail)) if avail else None
    return PairScore(scores, int(len(ri)), med, mean, ci, ri,
                     struct_cos, regime_guarded)


def _low_cue_count(scores: Dict[str, Optional[float]],
                   cfg: AttentionConfig) -> int:
    floors = dict(cfg.warn_floors)
    return sum(1 for c, f in floors.items()
               if scores.get(c) is not None and scores[c] < f)


def _classify(ps: PairScore, cfg: AttentionConfig) -> Tuple[str, str]:
    """(action, reason) for one scored entry (hold/relax/veto)."""
    if ps.median is None or ps.mean is None:
        return "abstain", "unscorable"
    if ps.median < cfg.tau_veto_median or (
            ps.mean < cfg.tau_veto_mean
            and _low_cue_count(ps.cue_scores, cfg) >= cfg.min_low_cues):
        return "veto", "multi_cue_veto"
    _band = float(getattr(cfg, "abstain_band", 0.0) or 0.0)
    if _band > 0.0 and abs(ps.median - cfg.tau_relax_median) <= _band:
        return "abstain", "borderline_band"
    if ps.median < cfg.tau_relax_median or (
            ps.mean < cfg.tau_relax_mean
            and _low_cue_count(ps.cue_scores, cfg) >= cfg.min_low_cues):
        return "relax", "multi_cue_mismatch"
    return "hold", "verified"


def _colour_stripped(mat: np.ndarray) -> np.ndarray:
    """COLOUR descriptor mat with v2 metadata slots removed: for
    exactly-8-dim mats (the production v2 layout) slots 6:8 are
    confidence/abstain bookkeeping, not appearance -- they must
    never contribute to richness or prototype coherence (a flat
    build's near-constant conf slot previously inflated/deflated
    the old global-std metric arbitrarily)."""
    m = np.asarray(mat, float)
    return m[:, :6] if m.ndim == 2 and m.shape[1] == 8 else m


def _colour_prototype(snap: PlaceSnapshot
                      ) -> Optional[np.ndarray]:
    """Median stripped-COLOUR descriptor over places (the build's
    dominant appearance); None when no COLOUR mat is available.

    [Build Z7g bug #5 fix] for v2 (exactly-8-dim) mats, abstained
    or low-confidence rows (slot 7 set / slot 6 < 0.2) are EXCLUDED
    before the median: a build with fewer than two valid rows
    must return None
    (no dominant appearance was measured) instead of a confident-
    looking median over flag vectors.  Legacy stub mats keep the
    unfiltered median.
    [Phase A] the row filter is v2-stub-only (== 8 dims): v1
    COLOUR rows are always measured Lab means with no abstain
    flag, so the v1 path takes the unfiltered median over all
    rows -- flag-like values in v1 slots 6/7 are sector-3 Lab
    appearance and must NOT exclude rows."""
    m = snap.mats.get("COLOUR") if snap.mats else None
    if m is None or getattr(m, "ndim", 0) != 2 or m.shape[0] < 1:
        return None
    mm = np.asarray(m, float)
    if mm.shape[1] == 8:
        keep = (mm[:, 7] < 0.5) & (mm[:, 6] >= 0.2)
        # [Build Z7h] a single valid row is not a measured dominant
        # appearance either: abstain below two valid rows.
        if int(keep.sum()) < 2:
            return None
        mm = mm[keep]
    return np.median(_colour_stripped(mm), axis=0)


def snapshot_richness(snap: PlaceSnapshot) -> float:
    """Bottom-up information content of a candidate anchor build.

    [Build Z7f audit revision] per-cue statistics are now robust
    and local, replacing the v1 global mean-std (which the audit
    showed is dominated by the fg/bg edge slab and includes COLOUR
    metadata slots):

    - COLOUR: mean per-slot MEDIAN ABSOLUTE DEVIATION across
      places over the stripped slots (v2 slots 6:8 removed),
      /3.0.  MAD tracks the typical place-to-place appearance
      spread without letting the edge slab's bimodality inflate it.
    - SURFACE: legacy mean per-slot std /0.12 (unchanged).
    - BOUNDARY: LOCAL variation -- per-place RMS descriptor
      difference to its 6 nearest anchor neighbours, summarised
      by (median + p75)/2, /0.12.  A build spanning one flat
      surface has near-zero local variation everywhere; a build
      crossing structured texture maintains it place-to-place,
      independent of how the global descriptor distribution is
      split by the subject edge.
    [Build Z7g] BOUNDARY slots 0:16 are unit-sum orientation
    histograms (two rings x 8 bins): on a flat JPEG-noise surface
    the histogram still varies place-to-place (noise picks a
    random dominant orientation per patch) while the edge
    magnitude slot 16 stays ~0 -- unweighted, that noise cleared
    the freeze floor (cat3 t5 measured 2.319 as a report-only
    check).  When the mat is exactly 17-dim the histogram slots
    are weighted by the magnitude slot before diffing, so flat
    noise blankets collapse toward zero while genuinely
    structured boundaries (magnitude ~1, varying histograms)
    stay high.  Archetype re-measurement (uniform / textured /
    structured synthetics) and cat1/cat5 gated builds only --
    cat3/white never tuned on.
    [Phase A] the 58-dim v1 layout has NO strength slot (slot 16
    is sector cell 16 of the 24 pooled gradient densities, which
    are already magnitude-scaled), but its axial histograms ARE
    unit-sum normalized (slots 31:39 lum, 39:47 chroma), so the
    same flat-noise jitter pathology is live there.  For
    exactly-58-dim mats those histogram slots are weighted by
    the mean sector density (slots 0:24) -- the v1 magnitude
    proxy, on the same scale family as the sector cells
    themselves.  The 17-dim legacy branch is unchanged.

    STRUCTURE is excluded as before (object-frame geometry, not
    photometric information).  Pure function of the snapshot's
    existing mats/anchors -- no new features.
    """
    if snap is None:
        return 0.0
    mats = snap.mats or {}
    total = 0.0
    m = mats.get("COLOUR")
    if m is not None and getattr(m, "ndim", 0) == 2 and m.shape[0] >= 2:
        # [Build Z9.5 F11] v2 abstained/low-valid rows (slot 7 set
        # or slot 6 < 0.2) are excluded before the MAD, matching
        # _colour_prototype: zero-flag rows otherwise fabricate
        # MAD spread and can clear the freeze richness floor on
        # an unmeasured build.  <2 valid rows -> COLOUR term 0.
        _mv = np.asarray(m, float)
        if _mv.shape[1] == 8:
            _keep = (_mv[:, 7] < 0.5) & (_mv[:, 6] >= 0.2)
            _mv = _mv[_keep] if int(_keep.sum()) >= 2 else None
        if _mv is not None and _mv.shape[0] >= 2:
            mm = _colour_stripped(_mv)
            mad = np.median(np.abs(mm - np.median(mm, axis=0)), axis=0)
            total += float(mad.mean()) / 3.0
    m = mats.get("SURFACE")
    if m is not None and getattr(m, "ndim", 0) == 2 and m.shape[0] >= 2:
        total += float(np.std(m, axis=0).mean()) / 0.12
    m = mats.get("BOUNDARY")
    if m is not None and getattr(m, "ndim", 0) == 2 and m.shape[0] >= 2:
        term = None
        m = np.asarray(m, float)
        if m.shape[1] == 17:
            # [Build Z7g] magnitude-weighted histograms (see the
            # docstring): slot 16 is the measured edge magnitude;
            # flat-noise orientation jitter at magnitude ~0 must
            # not read as information.
            _mw = m.copy()
            _mw[:, :16] = m[:, :16] * m[:, 16:17]
            m = _mw
        elif m.shape[1] == 58:
            # [Phase A] v1 restoration of Z7g: slots 31:39 (lum
            # axial hist8) and 39:47 (chroma axial hist8) are
            # unit-sum normalized, so flat-noise orientation
            # jitter reads as information exactly as in the v2
            # 17-dim pathology.  v1 has no strength slot (slot 16
            # is a sector cell); the magnitude proxy is the mean
            # sector density over slots 0:24 (pooled gradient
            # magnitudes -- measured 0.054 on flat sigma=1 noise
            # vs ~34 on strong stripes), which suppresses the
            # jitter on flat blankets and is ~neutral on
            # structured boundaries (sector cells already carry
            # that scale).  Presence/curvature slots 24:31 and
            # the extended slots 47:58 are not histograms and
            # are left untouched.
            _mw = m.copy()
            _mw[:, 31:47] = m[:, 31:47] * m[:, :24].mean(
                axis=1, keepdims=True)
            m = _mw
        anchors = snap.anchors
        if (cKDTree is not None and anchors is not None
                and getattr(anchors, "ndim", 0) == 2
                and anchors.shape[0] == m.shape[0] and m.shape[0] >= 4):
            try:
                k = min(7, m.shape[0])
                _d, idx = cKDTree(anchors).query(anchors, k=k)
                dif = m[:, None, :] - m[idx[:, 1:], :]
                lv = np.sqrt((dif ** 2).mean(axis=(1, 2)))
                term = float((np.median(lv)
                              + np.percentile(lv, 75.0)) / 2.0) / 0.12
            except Exception:
                term = None
        if term is None:
            term = float(np.std(m, axis=0).mean()) / 0.12
        total += term
    return total



class MemoryAttention:
    """Pose-safe keyframe bank + multi-cue verdicts."""

    def __init__(self, cfg: Optional[AttentionConfig] = None):
        self.cfg = cfg or AttentionConfig()
        self._bank: list = []
        # [Build Z7f] freeze-guard observability: last candidate
        # richness seen by freeze_anchor and how many gated
        # candidates were deferred as low-information.
        self.last_freeze_info: Optional[float] = None
        self.deferred_low_info: int = 0
        # [Build Z8d L7] enclosure-witness observability (mirror).
        self.last_freeze_enc: Optional[float] = None
        self.deferred_low_enc: int = 0
        # [Build Z7f audit revision] warm-up streak observability.
        self.freeze_streak: int = 0
        self.deferred_warmup: int = 0
        self._streak_proto: Optional[np.ndarray] = None
        # [Part 4] provisional-revocation state (slot-0 age in frames
        # since freeze, consecutive veto streak, revocation count).
        # (deferred_border_frac / deferred_periodic_reg counters
        # deleted with their guards.)
        self.revoked_provisional: int = 0
        self._slot0_age: int = 0
        self._slot0_veto_streak: int = 0

    # -- bank management -------------------------------------------------
    @property
    def bank_size(self) -> int:
        return len(self._bank)

    @property
    def has_anchor(self) -> bool:
        return bool(self._bank)

    def freeze_anchor(self, snap: PlaceSnapshot,
                      enc_contrast: Optional[float] = None, *,
                      fg_motion_frac: Optional[float] = None) -> bool:
        """Slot 0: frozen forever from the first verified seeded
        build; never overwritten (anti-ratchet).

        [Build Z7f] when ``cfg.freeze_min_info > 0`` the candidate
        must also clear the bottom-up information-content floor
        (:func:`snapshot_richness`): a low-information gated build
        (places spanning one flat uniform surface) is DEFERRED --
        counted on ``deferred_low_info``, richness recorded on
        ``last_freeze_info`` -- and slot 0 stays open for a later,
        richer seeded build instead of locking forever onto the
        blanket.  Default floor 0.0 disables the guard entirely
        (legacy behaviour bit-for-bit)."""
        if self._bank or snap is None or not snap.gated:
            return False
        _floor = float(getattr(self.cfg, "freeze_min_info", 0.0) or 0.0)
        _efloor = float(getattr(
            self.cfg, "freeze_min_enc_contrast", 0.0) or 0.0)
        _info = None
        if _floor > 0.0 or _efloor > 0.0:
            _info = snapshot_richness(snap)
            self.last_freeze_info = _info
        # [p6ext audit] _as_float hoisted above its first use so
        # enc_contrast gets the same bool/finite guard as the
        # other guard kwargs (was a raw float()).
        def _as_float(_v):
            # [Audit fix 4] bool is an int subclass (True -> 1.0
            # would spuriously defer/rescue) and inf/nan are not
            # measurements: both read as unmeasured (None).
            if _v is None or isinstance(_v, bool):
                return None
            try:
                _val = float(_v)
            except (TypeError, ValueError):
                return None
            return _val if math.isfinite(_val) else None

        _enc_f = _as_float(enc_contrast)
        if _enc_f is not None:
            self.last_freeze_enc = _enc_f
        # [Part 4] border-fraction and periodic-regularity (L5c)
        # deferrals DELETED (see AttentionConfig note).  Unparseable
        # guard kwargs read as unmeasured (None): they never rescue
        # and must not raise out of freeze_anchor.
        # [Build Z8d L7] independent enclosure witness: a
        # near-zero-contrast candidate (anchors in open,
        # unenclosed surface) defers slot 0 exactly like a
        # low-information one.  Unmeasured (None) never defers.
        # [L7 completion] OR-branch rescue: strong moving-foreground
        # anchor coverage (>= 0.40) overrides the enclosure deferral
        # (the candidate is anchored on the moving subject even
        # though the frame enclosure contrast is low).
        _enc_low = (_efloor > 0.0 and _enc_f is not None
                    and _enc_f < _efloor)
        _fmf = _as_float(fg_motion_frac)
        _enc_rescue = (_fmf is not None and _fmf >= 0.40)  # [Part 4] unconditional
        if _enc_low and not _enc_rescue:
            self.deferred_low_enc += 1
            self.freeze_streak = 0
            self._streak_proto = None
            return False
        if _floor > 0.0:
            if _info < _floor:
                self.deferred_low_info += 1
                self.freeze_streak = 0
                self._streak_proto = None
                return False
            # [Build Z7f audit revision] provisional warm-up:
            # require freeze_warmup_frames consecutive gated,
            # richness-clearing frames with coherent stripped-
            # COLOUR prototypes before the permanent freeze.
            _warm = int(getattr(self.cfg, "freeze_warmup_frames", 3)
                        or 0)
            if _warm > 1:
                _proto = _colour_prototype(snap)
                _pgate = float(getattr(self.cfg, "freeze_proto_gate",
                                       15.0))
                if (_proto is not None and self._streak_proto is not None
                        and float(np.linalg.norm(
                            _proto - self._streak_proto)) > _pgate):
                    # view changed under the streak: restart here
                    self._streak_proto = _proto
                    self.freeze_streak = 1
                else:
                    if self._streak_proto is None and _proto is not None:
                        self._streak_proto = _proto
                    self.freeze_streak += 1
                if self.freeze_streak < _warm:
                    self.deferred_warmup += 1
                    return False
        self._bank.append(snap)
        # [L7 completion] the provisional-revocation clock starts
        # at freeze (10 frames to prove slot 0, then permanent).
        self._slot0_age = 0
        self._slot0_veto_streak = 0
        return True

    def note_slot0_verdict(self, verdict) -> bool:
        """[L7 completion] once-per-frame slot-0 verdict ageing.

        The runner calls this AT MOST once per frame (never from
        code paths that can run 0-2x per frame).  While the bank
        is non-empty and the slot-0 age is under 10 frames, each
        call ages slot 0 by one frame; at age 10 slot 0 is
        permanent and verdicts have no effect.  Within the
        provisional window: three CONSECUTIVE vetoes revoke the
        provisional freeze (bank cleared, streak/age/proto reset,
        ``revoked_provisional`` incremented, True returned so the
        runner can drop dependent state immediately); a hold
        resets the veto streak; an abstain neither increments nor
        resets it (absence of evidence is not evidence either
        way).  Inert (False, no state change) when the bank is empty.
        [Part 4] unconditional (the L7 flag is deleted)."""
        if not self._bank:
            return False
        if self._slot0_age >= 10:
            return False                       # permanent after frame 10
        self._slot0_age += 1
        action = getattr(verdict, "action", None)
        if action == "veto":
            self._slot0_veto_streak += 1
            if self._slot0_veto_streak >= 3:
                self._bank.clear()
                self.freeze_streak = 0
                self._streak_proto = None
                self._slot0_age = 0
                self._slot0_veto_streak = 0
                self.revoked_provisional += 1
                return True
        elif action == "hold":
            self._slot0_veto_streak = 0
        # abstain / unknown: streak untouched, never revokes here
        return False

    def note_ungated_frame(self) -> None:
        """[Build Z7g bug #5 fix] reset the provisional freeze
        warm-up streak.  The warm-up requires CONSECUTIVE gated,
        richness-clearing frames; Z7f left ungated frames neutral
        (neither advancing nor resetting), so gated builds
        separated by ungated frames could still complete a
        'consecutive' streak.  The runner calls this on every
        ungated frame before slot 0 freezes.  Once the bank is
        frozen the streak is meaningless and untouched."""
        if not self._bank:
            self.freeze_streak = 0
            self._streak_proto = None

    def distinctness(self, cand: PlaceSnapshot) -> float:
        """Fraction of candidate anchors with no bank anchor within
        one support radius (0 when the bank is empty/unmeasured)."""
        if not self._bank or cKDTree is None:
            return 0.0
        sup = float(cand.support_radius
                    or self._bank[0].support_radius or 0.0)
        if sup <= 0.0:
            return 0.0
        bank_anchors = np.vstack([e.anchors for e in self._bank])
        tree = cKDTree(bank_anchors)
        dist, _ = tree.query(cand.anchors, distance_upper_bound=sup)
        return float((~np.isfinite(dist)).mean())

    def consider_admission(
            self, cand: PlaceSnapshot
    ) -> Tuple[bool, AttentionVerdict, float]:
        """Admit ``cand`` as a new keyframe iff it clearly verifies
        against the bank AND is sufficiently distinct in layout.
        Slot 0 must never be bypassed: with an empty bank this only
        freezes the anchor (via :meth:`freeze_anchor` callers)."""
        verdict = self.verify(cand)
        distinct = self.distinctness(cand)
        cfg = self.cfg
        ok = (cand.gated and self._bank
              and len(self._bank) < cfg.max_keyframes
              and verdict.median_score is not None
              and verdict.median_score >= cfg.admit_median_min
              and (verdict.combined_score or 0.0) >= cfg.admit_mean_min
              and (verdict.slot0_median is None
                   or verdict.slot0_median >= cfg.admit_slot0_median_min)
              and distinct >= cfg.admit_distinct_min)
        if ok:
            self._bank.append(cand)
        return bool(ok), verdict, distinct

    # -- verification ------------------------------------------------------
    def _score_bank(self, cand: PlaceSnapshot) -> list:
        return [score_against(entry, cand, self.cfg)
                for entry in self._bank]

    def verify(self, cand: Optional[PlaceSnapshot]) -> AttentionVerdict:
        """Best-entry multi-cue verdict for a candidate snapshot."""
        cfg = self.cfg
        base = AttentionVerdict(action="abstain", combined_score=None,
                                median_score=None,
                                cue_scores={c: None for c in ALL_CUES},
                                active_kf_count=len(self._bank))
        if cand is None:
            base.reason = "bad_snapshot"
            return base
        if not self._bank:
            base.reason = "no_bank"
            return base
        # [Build Z7e regime contract] A gated/ungated candidate
        # mismatch no longer abstains wholesale.  Bank entries are
        # frozen/admitted gated-only (descriptor regime pure), but
        # LIVE builds are legitimately ungated whenever the motion
        # gate abstains (cold start, still subject, caller fg mask)
        # -- that is a production regime, not an error, and the Z7d
        # harness's post-hoc snapshot-flag flips were papering over
        # exactly this.  score_against abstains per-cue where the
        # descriptor spaces genuinely differ (STRUCTURE: object
        # frame + landmark-population density), while the patch-local
        # cues (COLOUR/SURFACE/BOUNDARY) and COVERAGE remain
        # comparable -- measured on same-image gated-vs-ungated
        # builds: COLOUR 0.84 / SURFACE 1.00 / BOUNDARY 0.82.
        # The verdict still carries regime_guarded=True whenever the
        # surviving report was scored cross-regime, and min_cues /
        # min_pairs abstentions below still apply unchanged.
        # Cross-regime HOLDs are honoured; veto/relax downgrade to
        # abstain further below (destructive actions need full-cue
        # evidence).
        scored = self._score_bank(cand)
        slot0 = scored[0]
        best_i, best = 0, slot0
        for i, ps in enumerate(scored):
            if ps.median is not None and (
                    best.median is None or ps.median > best.median):
                best_i, best = i, ps
        avail = [best.cue_scores[c] for c in ALL_CUES
                 if best.cue_scores.get(c) is not None]
        base.cue_scores = dict(best.cue_scores)
        base.n_matched = best.n_matched
        base.best_kf = best_i if best.n_matched else None
        base.slot0_median = slot0.median
        base.regime_guarded = best.regime_guarded
        base.active_kf_count = len(self._bank)
        if best.n_matched < cfg.min_pairs:
            base.reason = "too_few_pairs"
            return base
        if len(avail) < cfg.min_cues:
            base.reason = "too_few_cues"
            return base
        # Anti-hostage combine across entries: the frozen anchor
        # holds on its own verdict.  A non-anchor keyframe may
        # rescue a pose the anchor no longer recognises only with
        # a STRONG match (median >= nonanchor_hold_median) and
        # only while the anchor does not egregiously disagree --
        # a merely-adequate extra entry (cat5 wrong lock vs the
        # legitimately admitted t49 keyframe: median 0.638 vs
        # slot-0 0.607) must not vouch for a false lock.  An
        # abstaining anchor (no measurable overlap, e.g. a rotated
        # pose) does not block a strong keyframe rescue.
        # [p6ext audit] an under-cued slot 0 (fewer available cues
        # than cfg.min_cues -- a cross-regime or partially scored
        # frozen anchor) abstains as too_few_cues without _classify:
        # it must neither hold on its own nor veto/block a valid
        # keyframe rescue via the floor-median test below.  A fully
        # cued slot 0 keeps the _classify verdict (and its veto).
        slot0_avail = [slot0.cue_scores[c] for c in ALL_CUES
                       if slot0.cue_scores.get(c) is not None]
        slot0_under_cued = len(slot0_avail) < cfg.min_cues
        if slot0_under_cued:
            slot0_action, slot0_reason = "abstain", "too_few_cues"
        else:
            slot0_action, slot0_reason = _classify(slot0, cfg)
        best_action, best_reason = _classify(best, cfg)
        report, report_i = best, best_i
        if slot0_action == "hold":
            action, reason = "hold", "verified"
            report, report_i = slot0, 0
        elif best_action == "hold" and best_i != 0 \
                and best.median is not None \
                and best.median >= cfg.nonanchor_hold_median \
                and (slot0_under_cued or slot0.median is None
                     or slot0.median >= cfg.slot0_floor_median):
            action, reason = "hold", "verified_keyframe"
        elif slot0_action == "veto" and best_action == "veto":
            action, reason = "veto", "multi_cue_veto"
        elif slot0_action == "abstain" and best_action == "abstain":
            if "borderline_band" in (slot0_reason, best_reason):
                # [Build Z7b] scored but borderline: keep the best
                # report (median/cues stay visible to consumers such
                # as memory-verified seeding expansion).
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "unscorable"
                report = None
        elif slot0_action == "abstain" and best_action == "hold":
            # [Build Z7a fix] unscorable anchor + merely-adequate
            # non-anchor entry: neither verifies nor refutes --
            # abstain honestly instead of falling through to relax.
            # [Build Z7b] a borderline (band) anchor abstention is
            # labelled as such rather than as unscorable.
            if slot0_reason == "borderline_band":
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "anchor_unscorable_weak_keyframe"
        elif slot0_action == "veto":
            # [Build Z7f audit fix] the frozen anchor vetoes and no
            # keyframe met the rescue bar above: the anchor's veto
            # stands.  (Previously this fell into the generic else
            # and emitted relax/"verified" -- _classify's hold
            # reason leaking through a veto override.)
            action, reason = "veto", "slot0_floor_failed"
        else:
            action, reason = "relax", best_reason
        # [Build Z7e regime contract, safety half] cross-regime
        # evidence may HOLD (positive match on the comparable cues)
        # but may not VETO or RELAX: those are the destructive /
        # region-releasing actions consumers act on (the motion
        # gate clears its coasted region on veto), and they must
        # rest on full-cue evidence.  A cross-regime veto/relax is
        # downgraded to an honest abstention (median/cues stay
        # visible for diagnostics; matched-anchor expansion is
        # separately gated on hold, see matched_anchors).
        if cand.gated != self._bank[0].gated \
                and action in ("veto", "relax"):
            action, reason = "abstain", "regime_guarded_abstain"
        if report is not None:
            base.cue_scores = dict(report.cue_scores)
            base.n_matched = report.n_matched
            base.best_kf = report_i if report.n_matched else None
            base.regime_guarded = report.regime_guarded
            base.median_score = report.median
            base.combined_score = report.mean
        else:
            base.median_score = None
            base.combined_score = None
        base.action = action
        base.reason = reason
        return base

    def matched_anchors(self, cand: Optional[PlaceSnapshot],
                        verdict: Optional[AttentionVerdict] = None
                        ) -> Optional[np.ndarray]:
        """Current-map anchors verified against the bank (best
        entry's greedy pairs, STRUCTURE-cosine gated when available)
        -- the memory-verified cloud for region seeding.  None when
        the candidate does not verify (never expand on faith)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z7e] cross-regime expansion requires an actual
        # hold (borderline-band medians stay visible for same-
        # regime consumers; cross-regime pairs have no STRUCTURE
        # gate, so the verdict itself must carry the verification).
        # [Build Z9.5 F4] hold required UNCONDITIONALLY: same-regime
        # pairs DO have a STRUCTURE gate, but a same-regime veto /
        # relax / abstain verdict means the bank entry contradicts
        # the candidate -- expanding on it seeds the figure from a
        # rejected snapshot (slot0 veto 0.301 must not expand kf1).
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
            idx = ps.cand_idx[keep]
        else:
            idx = ps.cand_idx
        if len(idx) < self.cfg.min_pairs:
            return None
        return cand.anchors[idx]

    def matched_anchor_pairs(
            self, cand: Optional[PlaceSnapshot],
            verdict: Optional[AttentionVerdict] = None,
            with_idx: bool = False
            ) -> Optional[Tuple]:
        """[Build Z7e] :meth:`matched_anchors` plus the per-pair
        multi-cue descriptor cosine (median over the cues that
        scored for that pair; STRUCTURE abstains cross-regime).

        Returns ``(anchors, pair_cos)`` aligned row-for-row (plus
        candidate-snapshot row indices when ``with_idx=True``, for
        callers that intersect the pairs with a per-place mask
        such as current-frame foreground identity), or ``None``
        exactly when :meth:`matched_anchors` would return ``None``
        (same verdict gates, same STRUCTURE pair gate).
        The figure seed filter consumes ``pair_cos`` as its
        appearance evidence (see ``figure.filter_seed_points``), so
        the production path computes it here instead of callers
        recomputing descriptor cosines ad hoc -- and, crucially,
        with honest snapshot regime flags (no flag mutation)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z9.5 F4] hold required unconditionally (see
        # matched_anchors); regime_guarded only affects cue gating.
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        ref = self._bank[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
        else:
            keep = np.ones(len(ps.cand_idx), bool)
        idx = np.flatnonzero(keep)
        if len(idx) < self.cfg.min_pairs:
            return None
        # per-pair median cosine over the scored descriptor cues
        cols = []
        for cue in DESCRIPTOR_CUES:
            if ps.regime_guarded and cue == "STRUCTURE":
                continue  # cross-regime: not comparable (see verify)
            if cue == "COLOUR" and ref.mats[cue].shape[1] == 8:
                # [Build Z7f audit fix] same v2 masking as
                # score_against: metadata slots excluded, pairs
                # without a chromatic measurement on both sides
                # contribute NaN (nanmedian over remaining cues).
                # [Phase A] v2-stub-only, as in score_against:
                # production v1 COLOUR (61 dims) has no metadata
                # tail and takes the plain full-width cosine.
                _, cos = _median_cosine(
                    ref.mats[cue], cand.mats[cue],
                    ps.ref_idx, ps.cand_idx, 1,
                    use_cols=slice(0, 6),
                    pair_valid=_colour_pair_valid(
                        ref.mats[cue], cand.mats[cue],
                        ps.ref_idx, ps.cand_idx))
            else:
                _, cos = _median_cosine(ref.mats[cue], cand.mats[cue],
                                        ps.ref_idx, ps.cand_idx, 1)
            cols.append(cos)
        if not cols:
            return None
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            pair_cos = np.nanmedian(np.vstack(cols), axis=0)
        pair_cos = np.where(np.isfinite(pair_cos), pair_cos, 0.0)
        sel = idx
        if with_idx:
            return (cand.anchors[ps.cand_idx[sel]], pair_cos[sel],
                    ps.cand_idx[sel])
        return cand.anchors[ps.cand_idx[sel]], pair_cos[sel]

```

### `attention_memory/partgraph.py:1-160`

```python
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

NODE_TAU = np.array([0.15, 0.15, 0.4])
EDGE_TAU = np.array([0.2, 0.5, 0.5])        # |axis dot|, offset, polarity


@dataclass
class Graph:
    nodes: np.ndarray      # (n,3)
    edges: np.ndarray      # (n,n,3), NaN = abstain


def build(clouds, top=None, plane_ratio=0.2, side_eps=0.05):
    """top: index of an identified parent top, else None."""
    c = np.stack([p.mean(0) for p in clouds])
    eig = [np.linalg.eigh(np.cov((p - p.mean(0)).T)) for p in clouds]
    ev = np.stack([np.maximum(e[0][::-1], 1e-12) for e in eig])
    L = float(np.median(np.sqrt(ev[:, 0])))
    n = len(clouds)
    axis = np.full((n, 3), np.nan)
    for i, (_, V) in enumerate(eig):
        if ev[i, 1] / ev[i, 0] < 0.3:
            axis[i] = V[:, 2]
        elif ev[i, 2] / ev[i, 1] < plane_ratio:
            axis[i] = V[:, 0]
    nodes = np.stack([ev[:, 1] / ev[:, 0], ev[:, 2] / ev[:, 0],
                      np.log(np.sqrt(ev[:, 0]) / L)], 1)
    E = np.full((n, n, 3), np.nan)
    E[..., 0] = np.abs(axis @ axis.T)
    E[..., 1] = np.linalg.norm(c[:, None] - c[None], axis=2) / L
    if top is not None and ev[top, 2] / ev[top, 1] < plane_ratio:
        side = np.tanh((c - c[top]) @ eig[top][1][:, 0] / (side_eps * L))
        E[..., 2] = np.outer(side, side)
        E[top, :, 2] = E[:, top, 2] = np.nan
    return Graph(nodes, E)


def _compat(a, b, tau):
    d = (a - b) / tau
    ok = np.isfinite(d)
    k = np.where(ok, np.clip(1 - np.where(ok, d, 0) ** 2, -1, 1), 0)
    return k.sum(-1) / np.maximum(ok.sum(-1), 1)


def _sinkhorn(S, z, eps, iters=100):
    M, N = S.shape
    K = np.full((M + 1, N + 1), z, float)
    K[:M, :N] = S
    K /= eps
    la = np.log(np.r_[np.ones(M), N])
    lb = np.log(np.r_[np.ones(N), M])
    v = np.zeros(N + 1)
    for _ in range(iters):
        u = la - logsumexp(K + v, axis=1)
        v = lb - logsumexp(K + u[:, None], axis=0)
    return np.exp(K + u[:, None] + v)


def _solve(U, C, z, gamma):
    M, N = U.shape
    P = np.zeros((M, N))
    for eps in np.geomspace(0.5, 0.05, 8):
        for _ in range(3):
            S = U + gamma * np.einsum("ikjl,kl->ij", C, P) / max(min(M, N) - 1, 1)
            full = _sinkhorn(S, z, eps)
            P = full[:M, :N]
    return full


def match(A, B, z, gamma=1.0):
    """Returns (score of the decoded assignment, [(i, j)])."""
    M, N = len(A.nodes), len(B.nodes)
    U = _compat(A.nodes[:, None], B.nodes[None], NODE_TAU)
    C = _compat(A.edges[:, :, None, None], B.edges[None, None], EDGE_TAU)
    # self terms (i==k in A, j==l in B) carry no compat evidence
    C[np.arange(M), np.arange(M)] = 0
    C[:, :, np.arange(N), np.arange(N)] = 0
    bonus, pairs = np.zeros((M, N)), []
    while len(pairs) < min(M, N):               # fix one pair, re-solve (breaks symmetry)
        full = _solve(U + bonus, C, z, gamma)
        P = full[:M, :N].copy()
        P[P.sum(1) <= full[:M, N]] = -1
        P[:, full[:M, :N].sum(0) <= full[M, :N]] = -1
        for i, j in pairs:
            P[i], P[:, j] = -1, -1
        i, j = np.unravel_index(P.argmax(), P.shape)
        if P[i, j] <= 1e-6:
            break
        pairs.append((int(i), int(j)))
        bonus[i], bonus[:, j] = -10, -10
        bonus[i, j] = 10
    score = sum(U[i, j] - z for i, j in pairs)
    # [Build S] edge-term denominator harmonised with _solve
    # (min(M, N) - 1): the decoded-pairs denominator made the greedy
    # decode optimise a different objective than the reported
    # score.  calibrate() stays self-consistent (pos and null both
    # go through match()).
    score += gamma * sum(C[i, k, j, l] for i, j in pairs for k, l in pairs) / max(min(M, N) - 1, 1)
    return float(score / max(M, N)), sorted(pairs)


def _scramble(E, rng):
    """Permutation null: each edge channel permuted independently
    over the upper triangle.

    [Build S honesty note] independent per-channel permutation
    destroys cross-channel structure, so the null is EASIER to beat
    than a structure-preserving graph null (thresholds optimistic).
    On symmetric graphs (equal leg offsets) this channel is
    invariant under permutation, so null ~= positive there and
    calibrate abstains (None) -- conservative, correct, but driven
    by isomorphism of the scrambled channel, not by evidence."""
    out = E.copy()
    i, j = np.triu_indices(len(E), 1)
    for c in range(E.shape[2]):
        v = rng.permutation(E[i, j, c])
        out[i, j, c] = out[j, i, c] = v
    return out


def calibrate(fit_pairs, z_grid, seed=0, n_perm=20, q=0.95):
    """FIT positive pairs only. Returns (z, accept_at) or None."""
    best = None
    for z in z_grid:
        rng = np.random.default_rng(seed)
        pos = [match(A, B, z)[0] for A, B in fit_pairs]
        null = [match(A, Graph(B.nodes, _scramble(B.edges, rng)), z)[0]
                for A, B in fit_pairs for _ in range(n_perm)]
        thr = float(np.quantile(null, q))
        margin = float(np.median(pos)) - thr
        if margin > 0 and (best is None or margin > best[0]):
            best = (margin, float(z), thr)
    return None if best is None else best[1:]
# ---- Pose-less 2D part graph ----
# [Build Z] appended from the cue-code draft (unchanged).


def build_2d(clouds_2d, plane_ratio=0.2) -> Graph:
    """Pose-less graph. plane_ratio is the elongation limit for defining an axis.
    Match only against other 2D graphs: projected shape is not 3D shape."""
    clouds = [np.asarray(p, float) for p in clouds_2d]
    if not clouds or any(len(p) < 3 or not np.isfinite(p).all() for p in clouds):
        raise ValueError("each part needs >= 3 finite 2D points")
    c = np.stack([p.mean(0) for p in clouds])
    eig = [np.linalg.eigh(np.cov((p - p.mean(0)).T)) for p in clouds]
    ev = np.stack([np.maximum(e[0][::-1], 1e-12) for e in eig])
    L = float(np.median(np.sqrt(ev[:, 0])))
    n = len(clouds)
    axis = np.full((n, 2), np.nan)
    for i, (_, V) in enumerate(eig):
        if ev[i, 1] / ev[i, 0] < plane_ratio:
            axis[i] = V[:, 1]
    nodes = np.stack([ev[:, 1] / ev[:, 0], np.full(n, np.nan),
                      np.log(np.sqrt(ev[:, 0]) / L)], 1)
    E = np.full((n, n, 3), np.nan)
    E[..., 0] = np.abs(axis @ axis.T)
    E[..., 1] = np.linalg.norm(c[:, None] - c[None], axis=2) / L
    return Graph(nodes, E)

```

### `attention_memory/provisional_seeds.py:1-288`

```python
"""Pre-bank provisional seed proposals (extracted from runner).

Stage-2 Step 2: verbatim move of the [Phase B/Addendum-3]
provisional-seed block out of ``Stage1Runner._update_figure_gain``.
The caller keeps the ``provisional_no_store`` guard at the persist
block in runner.py — visible, untouched.  Zero behaviour change.

[Phase 3.2(b)] ``provisional_pop_is_flood`` is the outcome gate
for provisional-only pops (see runner persist block): cold-start
growth that covers most of the frame from a handful of clustered
seeds is background leakage, not object evidence.
"""
import numpy as np

#: Provisional-pop credibility caps [Phase 3.2(b), measured on the
#: unp_cat5 trace: legit pops maskfrac <= 0.293 with seed-dilation
#: coverage mostly >= 0.06; floods maskfrac >= 0.428 (18 frames,
#: 0.43-0.79) with coverage <= 0.08 except the dense-seed t20
#: flood caught by the absolute cap.  Scored GT mask fractions
#: across all clips top out at 0.42 (white), hence the 0.45
#: absolute cap plus the joint sparse-support rule below it.
PROVISIONAL_MASK_FRAC_MAX = 0.45
PROVISIONAL_SPARSE_FRAC = 0.35
PROVISIONAL_SPARSE_COV_MAX = 0.06


def provisional_pop_is_flood(mask, kept_pts, link_radius):
    """(is_flood, info) for a provisional-source grown mask.

    Flood signature: the grown region covers a large frame
    fraction while the kept seed points support only a small part
    of it (seeds clustered on enclosed background; growth leaked
    through stripped exterior walls).  ``info`` carries the
    measured maskfrac + seed-coverage for seed_info reporting.
    """
    m = np.asarray(mask, bool)
    h, w = m.shape
    frac = float(m.mean()) if m.size else 0.0
    info = {"mask_frac": frac, "seed_cov": None}
    if frac <= PROVISIONAL_SPARSE_FRAC:
        return False, info
    cov = 0.0
    pts = np.asarray(kept_pts, float) if kept_pts is not None \
        else np.zeros((0, 2))
    if len(pts):
        from scipy.ndimage import binary_dilation
        sm = np.zeros((h, w), bool)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        sm[yi, xi] = True
        dil = binary_dilation(
            sm, iterations=max(1, int(round(float(link_radius)))))
        cov = float((m & dil).sum()) / max(int(m.sum()), 1)
    info["seed_cov"] = cov
    flood = bool(frac > PROVISIONAL_MASK_FRAC_MAX
                 or (frac > PROVISIONAL_SPARSE_FRAC
                     and cov < PROVISIONAL_SPARSE_COV_MAX))
    return flood, info


def _enc_ranked_rows(rows, enc_map, w, h):
    """Rows whose enclosure exceeds 0.5 STRICT (top-150 by
    enclosure) -- the [Cleanup-1] evidence bar shared by the fg
    enclosure fallback.  Empty in -> empty out."""
    rows = np.asarray(rows, float)
    if not len(rows) or enc_map is None:
        return np.zeros((0, 2))
    _rx = np.clip(np.round(rows[:, 0]).astype(int), 0, w - 1)
    _ry = np.clip(np.round(rows[:, 1]).astype(int), 0, h - 1)
    _ev = np.asarray(enc_map, float)[_ry, _rx]
    _keep = _ev > 0.5
    rows, _ev = rows[_keep], _ev[_keep]
    if len(rows) > 150:
        rows = rows[np.argsort(-_ev)[:150]]
    return rows.copy()

def provisional_seed_points(bg_tracks, enc_map, w, h):
    """Motion-proposed provisional seed points for cold start.

    Verbatim logic: fg rows whose displacement residual vs the
    frame median (ego proxy) is >= 1.5px (top-250); if fewer than
    3, fall back to fg rows ranked by enclosure (top-150, enc > 0.5
    STRICT — B5's neutral 0.5 abstain must not count as positive
    enclosure evidence [Cleanup-1]); if that also yields < 3 and an
    enclosure map exists, fall back further to ALL finite rows
    ranked by the same bar [Phase 3.2(c) starve rescue].  Returns
    the (N, 2) point set
    when >= 3 in-frame points survive, else None; any failure
    returns None (never raises), matching the original inline
    try/except-pass.
    """
    if bg_tracks is None:
        return None
    _lbt = bg_tracks
    try:
            _pv = np.asarray(_lbt[0], float)
            _cv = np.asarray(_lbt[1], float)
            _bgv = np.asarray(_lbt[2], bool)
            _fin = (np.isfinite(_pv).all(1)
                    & np.isfinite(_cv).all(1))
            if _fin.any() and len(_pv) == len(_cv):
                _disp = _cv - _pv
                _med = np.median(_disp[_fin], axis=0)
                _res = np.linalg.norm(_disp - _med, axis=1)
                _sel = _fin & (~_bgv) & (_res >= 1.5)
                _pts_p = _cv[_sel].copy()
                _res_p = _res[_sel]
                if len(_pts_p) > 250:
                    _top = np.argsort(-_res_p)[:250]
                    _pts_p = _pts_p[_top]
                _motion_pts = _pts_p.copy()
                if enc_map is not None and len(_pts_p) >= 3:
                    # [Phase 3.2(c) refinement] motion-selected fg
                    # rows can sit on open background (split
                    # mislabels, camera residual): cat3 t100 had
                    # 41 motion pts but only 1 passed the seed
                    # filter's enclosure gate.  Require enclosure
                    # support (STRICT > 0.5, the Cleanup-1 bar)
                    # when it exists; the fg/all-rows enclosure
                    # fallbacks below then engage, with the legacy
                    # motion set kept as last resort.
                    _mx = np.clip(np.round(
                        _pts_p[:, 0]).astype(int), 0, w - 1)
                    _my = np.clip(np.round(
                        _pts_p[:, 1]).astype(int), 0, h - 1)
                    _mev = np.asarray(enc_map, float)[_my, _mx]
                    _strong = _pts_p[_mev > 0.5]
                    if len(_strong) >= 3:
                        _pts_p = _strong
                    else:
                        _pts_p = _strong
                if len(_pts_p) < 3:
                    # [Phase B/Addendum-3 fix] no
                    # independent motion this frame (cat1
                    # t15: residuals ~0.06px -- the split
                    # abstained for the same reason).
                    # Motion's honest output is can't-tell:
                    # propose the fg rows by figure's OWN
                    # enclosure measurement (top-150 with
                    # enc > 0.5 STRICT; measured cat1 t15:
                    # GT tracks 94% >= 0.5 vs background
                    # 29%), still labelled provisional; the
                    # seed filter re-checks enclosure/
                    # border/Lab.  [Cleanup-1] STRICT >:
                    # B5 encodes border can't-tell as the
                    # neutral 0.5, which must NOT count as
                    # positive enclosure evidence here.
                    # (Proposing all rows flooded 79% of
                    # the frame -- measured, rejected.)
                    _rows = _cv[_fin & (~_bgv)]
                    if len(_rows) and enc_map is not None:
                        _rx = np.clip(np.round(
                            _rows[:, 0]).astype(int), 0, w - 1)
                        _ry = np.clip(np.round(
                            _rows[:, 1]).astype(int), 0, h - 1)
                        _ev = np.asarray(
                            enc_map, float)[_ry, _rx]
                        _keep_r = _ev > 0.5  # [Cleanup-1] excludes B5 0.5 abstain
                        _rows = _rows[_keep_r]
                        _ev = _ev[_keep_r]
                        if len(_rows) > 150:
                            _rows = _rows[
                                np.argsort(-_ev)[:150]]
                        _pts_p = _rows.copy()
                    else:
                        _pts_p = _rows.copy()
                #: [Commit A] the all-rows enclosure ranking is
                #: computed ONCE and shared by the minority union
                #: below and the starve rescue after it (was: two
                #: _enc_ranked_rows calls on the same rows).
                _ranked_all = (_enc_ranked_rows(_cv[_fin],
                                            enc_map, w, h)
                               if enc_map is not None
                               else None)
                # [H3c] enclosure-strong row count BEFORE the
                # top-150 cap: the minority-union trigger below is
                # documented ([Commit 3]) as "<1/3 of ALL
                # enclosure-strong rows", but compared against the
                # CAPPED sample (<=150), so a 132-point motion
                # selection over 1129 strong rows (cat3 t25, 12%)
                # never fired the union and motion-residual bias
                # (rug LK residuals >=1.5px; torso p50 0.73px) went
                # uncorrected.  Measure the minority uncapped.
                _n_strong = 0
                if enc_map is not None and _fin.any():
                    _sx = np.clip(np.round(_cv[_fin][:, 0]).astype(int),
                                  0, w - 1)
                    _sy = np.clip(np.round(_cv[_fin][:, 1]).astype(int),
                                  0, h - 1)
                    _strong_rows = _cv[_fin][np.asarray(
                        enc_map, float)[_sy, _sx] > 0.5]
                    # [I4] count UNIQUE points, not raw track rows:
                    # bg_tracks rows carry duplicated (prev, curr)
                    # pairs (measured raw/unique 1.44-1.65x, cat5),
                    # so the H3c "<1/3 of strong rows" trigger
                    # compared a point count against an inflated
                    # row count.
                    _n_strong = len({(round(float(_r[0]), 6),
                                      round(float(_r[1]), 6))
                                     for _r in _strong_rows})
                if enc_map is not None and len(_pts_p) >= 3:
                    # [Stage3/N5] unique-count the fg selection for
                    # the trigger below: _pts_p rows carry duplicated
                    # track rows (raw/unique 1.44-1.65x measured, cat5)
                    # while _n_strong was already I4-corrected to
                    # unique points -- comparing rows*3 against unique
                    # suppressed the minority union whenever the fg
                    # selection was duplication-heavy (probe: 40 rows /
                    # 10 unique fg pts vs 90 unique strong rows never
                    # fired; unique 10*3 < 90 fires).
                    _n_pts_u = len({(round(float(_r[0]), 6),
                                     round(float(_r[1]), 6))
                                    for _r in _pts_p})
                    # [Commit 3] decouple provisional support from
                    # the motion-defined fg split: cat1 t15's
                    # split labels only the moving head/front paw
                    # fg (the still body tracks ride the dominant
                    # background motion), so an fg-only selection
                    # seeds a head-sized pop (mask_frac 0.067,
                    # capture 0.33) while the enclosure-strong
                    # body tracks go unseeded.  When the fg
                    # selection is a small minority (<1/3) of ALL
                    # enclosure-strong rows, union the ranked
                    # all-rows set in -- still the STRICT >0.5
                    # enclosure bar, still top-150 ranked, and
                    # the runner's seed filter + cold-start
                    # flood gate downstream re-judge every point
                    # (the measured 79% flood was the UNRANKED
                    # all-rows dump, which stays rejected).  A
                    # sufficient fg selection (>=1/3 of strong
                    # rows) is unchanged (legacy pins).
                    if len(_ranked_all) >= 3 \
                            and _n_pts_u * 3 < _n_strong:
                        # [Commit A] deduplicate the union (fg rows are a
                        # subset of the all-rows ranking; duplicates
                        # inflated seed clusters downstream).
                        _comb = np.vstack([_pts_p, _ranked_all])
                        _seen = set()
                        _keep = []
                        for _ri, _row in enumerate(_comb):
                            _key = (round(float(_row[0]), 6),
                                    round(float(_row[1]), 6))
                            if _key not in _seen:
                                _seen.add(_key)
                                _keep.append(_ri)
                        _pts_p = _comb[np.asarray(_keep, int)]
                if len(_pts_p) < 3 and enc_map is not None:
                    # [Phase 3.2(c)] starve rescue: the fg identity
                    # can be empty while tracks exist (split
                    # abstained / no fg-matched overlap -- cat3
                    # t100 fg_empty with 48 matched places).
                    # Rank ALL finite rows by the same STRICT
                    # enclosure bar; seed filter + cold-start gate
                    # downstream re-check everything.  Only
                    # replaces a <3 fg selection (legacy fg path
                    # untouched when it yields >= 3).
                    if len(_ranked_all) > len(_pts_p):
                        _pts_p = _ranked_all
                if len(_pts_p) < 3:
                    # last resort: legacy motion set (enclosure
                    # alternatives starved; the seed filter still
                    # judges enclosure on its own).
                    _pts_p = _motion_pts
                if len(_pts_p):
                    # [I4] order-preserving dedup of the returned
                    # set: duplicated track rows otherwise survive
                    # as duplicate seed points (cat3 t15: 51 kept,
                    # 21 unique), inflating downstream cluster
                    # sizes in the cold-start dominance test
                    # without adding seed geometry.
                    _seen = set()
                    _keep = []
                    for _ri, _row in enumerate(_pts_p):
                        _key = (round(float(_row[0]), 6),
                                round(float(_row[1]), 6))
                        if _key not in _seen:
                            _seen.add(_key)
                            _keep.append(_ri)
                    _pts_p = _pts_p[np.asarray(_keep, int)]
                    _inb = ((_pts_p[:, 0] >= 0)
                            & (_pts_p[:, 0] < w)
                            & (_pts_p[:, 1] >= 0)
                            & (_pts_p[:, 1] < h))
                    _pts_p = _pts_p[_inb]
                if len(_pts_p) >= 3:
                    return _pts_p
    except Exception:
        return None

```

### `contracts/contracts.py:26-26` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")  # was matching/m70/__init__
```

### `motion_ego_rigidity/keyframe.py:140-142` — class `AnchorResult`

```python
class AnchorResult:
    status: Status
    anchored_ids: tuple = ()
```

### `motion_ego_rigidity/keyframe.py:15-19` — class `Status`

```python
class Status(Enum):
    ACCEPTED = 1
    REJECTED = 2
    ABSTAINED = 3       # not enough to judge
    REFRESHED_2D = 4    # 2D keyframe refresh; no L5
```

### `motion_ego_rigidity/projectors.py:23-35` — class `Ortho`

```python
class Ortho:
    is_perspective = False

    def __init__(self, scale, cx=0.0, cy=0.0):
        self.s, self.c = scale, np.array([cx, cy], float)

    def project(self, X):
        return self.s * X[:, :2] + self.c

    def jacobian(self, X):
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.s
        return J
```

### caller `orchestrator/runner.py:21-49` (references `require_frame`)

```python
import fixed_features.frontend as frontend
import similarity_scoring.query_weighting as QW
from geometry_3d.camera_adapter import validate_rotation
import geometry_3d.bundle3d as _bundle3d
import motion_ego_rigidity.dorsal as _dorsal
from channels_placemap.continuity import build_channel_geometries, extract_form_cues
from contracts.contracts import CHANNELS, PlaceMap
from similarity_scoring.correspondence import NoCorrespondence, match_pair
from similarity_scoring.correspondence_score import _unified_channel_sum
from channels_placemap.placemap import build_place_map
from geometry_3d.verify3d import cloud_depth_order_edges, depth_order_agreement, planar_twin, verify_cloud
from fixed_features.local_difference import DenseField

from motion_ego_rigidity.accumulate import Evidence
from attention_memory.adapters import require_frame, verify_anchor
from motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime, estimate_ego
from motion_ego_rigidity.keyframe import AnchorResult, KeyframeController, PartObs, Ports, Status, TopDownBelief
from motion_ego_rigidity.projectors import Ortho, Pinhole, fit_pose
from motion_ego_rigidity.rigidity import Persist, reference_cov, rigidity_2d_test, rigidity_test, seam_test, perspective_relief_px
import attention_memory.partgraph as _partgraph
from attention_memory.memory_attention import AttentionConfig, AttentionVerdict, MemoryAttention, try_snapshot
from attention_memory.attention_cfg import get_attn
from motion_ego_rigidity.ego_cohort import _ego_similarity_2d, _epoch_order, _founding_cohort
from attention_memory.freeze_witnesses import freeze_enc_contrast, freeze_fg_motion_frac
from attention_memory.provisional_seeds import provisional_seed_points
from motion_ego_rigidity.tracking_view import tracked_view_input

#: [Phase A3c] THE frozen sigma convention (px) shared by every
```

### caller `orchestrator/runner.py:320-348` (references `build_2d`)

```python
        return mask
    bbox = getattr(belief, "expected_fg_bbox", None)
    if bbox is None:
        return mask
    x0 = max(0, int(np.floor(float(bbox[0]) - pad_px)))
    y0 = max(0, int(np.floor(float(bbox[1]) - pad_px)))
    x1 = min(w, int(np.ceil(float(bbox[2]) + pad_px)) + 1)
    y1 = min(h, int(np.ceil(float(bbox[3]) + pad_px)) + 1)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
    return mask


def _is_2d_graph(g) -> bool:
    """True only for pose-less build_2d graphs (NaN node channel 1).

    Stage-3 2D matching must never compare a 2D Graph to a 3D Graph."""
    nodes = getattr(g, "nodes", None)
    return (nodes is not None and np.ndim(nodes) == 2
            and nodes.shape[1] >= 2 and bool(np.isnan(nodes[:, 1]).all()))


def _origin_lut(pts, origin):
    """Exact-coordinate origin lookup for kept seed points.

    [Build Z7f audit fix] kept rows are verbatim copies of input
    rows; recover each point's pool of origin by exact match.
    Exact-coordinate collisions keep "cold" priority: a temporal
    row at the same rounded coordinate must never overwrite the
```

### caller `orchestrator/runner.py:423-451` (references `require_frame`)

```python
        used_k.add(k)
        used_p.add(pi)
    return out


class Stage1Runner:
    """Sequential Stage-1 driver for ONE tracked part.

    Wiring (all opt-in):
      * L0: `ego.estimate_ego` on background tracks; "unobservable"
        frames submit an empty observation (liveness handles it).
      * L2: Phase A `fit_similarity_2d` residuals pre-parallax;
        Phase B `DeformGraph` once observable depth exists
        (`Place.observable_z` / `dorsal.Depth.observable` via
        `require_frame`).  No depth -> no 3D claim, ever.
      * L1: tracked-frame placemap (zero-Gabor, geom reuse guarded,
        optional fg_mask) via `build_tracked_map`.
      * L4<->L5: `adapters.verify_anchor` + `Evidence` +
        `KeyframeController`; the scorer applies model_prior and
        condition_confidence EXACTLY ONCE (pass-1 `match_pair` +
        one `_unified_channel_sum`, the pipeline.py:512 template).
        Anchor-time correspondences come from the SAME pass-1 cache
        (per-frame, keyed by map identity) — no stale pairs.
    """

    def __init__(self, stored_objects: Sequence[Any], *,
                 llr_profile: Any = None, sigma_px: float = 1.0,
                 patch_radius: float = 0.1, min_parallax_deg: float = 2.0,
                 accept_median_px: float = 2.0,
```

### caller `scripts/eval_figure_iou.py:413-441` (references `AttentionConfig`)

```python
                np.full(len(pts), "temporal")
    return np.zeros((0, 2), float), None, None, None, \
        np.zeros((0,), dtype=object)


def seed_oracle_gt(t, ctx):
    """--dir protocol: per-frame GT-eroded core (ORACLE upper bound)."""
    pts = ctx["persist"].core_points(np.asarray(ctx["gt"], bool))
    return pts, None, None, None, np.full(len(pts), "cold")


def make_seed_trace_mode(snaps_by_t, bank, frames_by_t):
    """--trace protocol factory: cold matched-anchor pairs from the
    recorded snapshots (honest regime flags) + temporal persistence."""
    from attention_memory.memory_attention import AttentionConfig, MemoryAttention

    def seed_trace(t, ctx):
        persist = ctx["persist"]
        snap = snaps_by_t.get(t)
        pts_list, pc_list = [], []
        origins = []
        if snap is not None and bank:
            attn = MemoryAttention(AttentionConfig())
            attn._bank = list(bank)
            pr = attn.matched_anchor_pairs(snap)
            if pr is not None and len(pr[0]):
                pts_list.append(pr[0])
                pc_list.append(pr[1])
                origins.append("cold")
```

### caller `scripts/f1_probe.py:1-20` (references `provisional_seed_points`)

```python
"""[F1] Baseline floor-spill attribution probe.

Drives the REAL runner via scripts/inspect_channels.run_capture
(bit-exact parity by construction) with figure.figure.build_figure
wrapped to pass the F1 ``debug_out`` hook, plus a passthrough
recorder on orchestrator.runner.provisional_seed_points.

Parity gate: for white + cat1 the capture is run twice (hook OFF
vs ON) and figure masks/probs/seed_info at targets must be
identical. Metrics are then computed from the ON run.

Outputs: docs/verification/f1_baseline.json + f1_baseline.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
```

### caller `scripts/f1_probe.py:62-90` (references `provisional_seed_points`)

```python
        try:
            rec["bg_tracks"] = tuple(
                np.asarray(x).copy() for x in list(bg_tracks)[:3])
        except Exception:
            rec["bg_tracks"] = None
    rec["frame_idx"] = len(BUILD_RECS)
    PROV_RECS.append(rec)
    return out


def run_tag(tag, path, targets, hook):
    BUILD_RECS.clear()
    PROV_RECS.clear()
    FF.build_figure = wrapped_build if hook else REAL_BUILD
    RUN.provisional_seed_points = wrapped_prov if hook else REAL_PROV
    try:
        frames = IC.load_frames(str(path), stride=CAPTURE_STRIDE)
        caps, _v0, _r = IC.run_capture(
            tag, frames, targets, f"/tmp/f1_{tag}_{'on' if hook else 'off'}")
    finally:
        FF.build_figure = REAL_BUILD
        RUN.provisional_seed_points = REAL_PROV
    return caps, list(BUILD_RECS), list(PROV_RECS)


def prov_metrics(rec, mask):
    try:
        if rec is None:
            return {"note": "provisional_seed_points not called this frame"}
```

### caller `scripts/f1_probe.py:103-131` (references `provisional_pop_is_flood`)

```python
                if len(pts):
                    _mm = np.linalg.norm(pts[:, None, :] - _cv[None, :, :], axis=2)
                    m["bgv_frac_returned_pts"] = float(
                        _bgv[_my, _mx][_mm.argmin(1)].mean())
            elif _bgv.ndim == 1 and len(_bgv) == len(_cv):
                _fin = np.isfinite(_cv).all(1)
                m["bgv_frac_finite_rows"] = float(_bgv[_fin].mean()) if _fin.any() else None
        if len(pts) >= 2:
            d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            np.fill_diagonal(d, np.inf)
            nn = d.min(1)
            m["dup_ratio_nn_le_1px"] = float((nn <= 1.0).mean())
            m["median_nn_dist_px"] = float(np.median(nn))
        try:
            _flood, info = provisional_pop_is_flood(mask, pts, LINK_RADIUS)
            m["seed_cov"] = info.get("seed_cov")
            m["prov_mask_frac"] = info.get("mask_frac")
            m["link_radius"] = LINK_RADIUS
        except Exception as e:  # noqa: BLE001
            m["seed_cov_error"] = str(e)
        return m
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# [Stage3/N6] capture stride: IC.load_frames defaults to stride=2,
# so target index t is a CAPTURE index (frames[t] = source 2t) while
# iou_masks files are named by SOURCE index.  GT lookup must use
# t * CAPTURE_STRIDE (white k30 -> t0060, cat1 k26 -> t0052); the
```

### caller `similarity_scoring/pipeline.py:292-320` (references `coarse_gate_with_circle`)

```python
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
```

### caller `similarity_scoring/pipeline.py:385-413` (references `place_bundles`)

```python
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
        import motion_ego_rigidity.dorsal as dorsal
        scene = dorsal.analyze(query.places, config.motion_field)
        dorsal_state = {"used": True, "reason": "video_motion_path",
                        "scene": scene}
    elif config.video:
        dorsal_state = {"used": False, "reason": "video_without_motion_field"}
    stages.append({"stage": "bundle3d",
                   "n_bundles": len(bundles),
                   "multi_view_objects": [o.object_id for o in top_objects
                                          if len(o.views) >= 2],
```
