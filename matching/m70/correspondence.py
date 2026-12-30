"""[M70 / Item 4] ONE shared Place A -> Place B correspondence for a view pair.

Sparse proposals vote pose families; the top families are refined into a
single shared alignment scored by combined separable Place similarity PLUS the
four typed continuity geometries; every channel is then scored at THAT SAME
shared pair set -- binding comes free, with no CrossChannelBridge and no
per-channel re-alignment.

Pose tolerance (the ETH-80 45-90 degree rule): the warp is a 6-parameter
affine (rotation + ANISOTROPIC x/y scale + bounded shear/translation), so
out-of-plane views compress one axis without being rejected by a rigid-2D
model.  ``SharedAlignment`` stores the decomposed rotation, sx/sy, translation
and a tilt estimate ``arccos(min/max scale)`` in degrees.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)

# --- Stage 2 Step 4: pass decomposition behind this facade. ---
# proposals/assign/score/refine live in correspondence_*.py;
# match_pair + NoCorrespondence stay here.  All pipeline names
# re-exported so `matching.m70.correspondence.<name>` is stable.
from .correspondence_proposals import (TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND)
from .correspondence_proposals import (
    _warp, _geometric_mean, _global_scale,
    _pose_bins_agree, _vote_conflict, _rot_scale,
    _place_feature, _proposal_matrix,
)
from .correspondence_assign import (
    _decompose, _pose_ratio, _typed_indexes,
    _typed_target_indexes,
)
from .correspondence_score import (
    _kinds_compatible, _bearing_agreement, _ratio_agreement,
    _extra_agreement, _edge_affinity, _edge_agreement,
    _edge_parts, _relational_term, _unified_channel_sum,
    _geometry_only_conf, _alignment_reliability, _score,
)
from .correspondence_refine import (
    _aniso_params, _aniso_d_tilde, _aligned_kp_meta,
    _affine_within_bounds, _robust_affine, _agreement_matrices,
    _feature_matrix, _pair_topology, _refine,
)


class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""


def _resolve_llr_profile(profile):
    """[Build F2] Accept CalibratedLLRProfile / dict / curve pair."""
    if profile is None:
        return None, None
    if isinstance(profile, CAL.CalibratedLLRProfile):
        return profile.coverage, profile.dustbin
    if isinstance(profile, Mapping):
        cov = profile.get("coverage", profile.get("coverage_llr"))
        dust = profile.get("dustbin", profile.get("dustbin_llr"))
    else:
        cov = getattr(profile, "coverage", None)
        dust = getattr(profile, "dustbin", None)
    def _coerce(obj, ch, rel):
        if obj is None:
            return None
        if isinstance(obj, CAL.LLRCurve):
            return obj
        if isinstance(obj, Mapping):
            return CAL.LLRCurve.from_dict(obj)
        if hasattr(obj, "score"):
            return obj
        raise ValueError("invalid LLR profile curve for %s" % ch)
    return (_coerce(cov, CAL.COVERAGE_CHANNEL, CAL.COVERAGE_RELATION),
            _coerce(dust, CAL.DUSTBIN_CHANNEL, CAL.DUSTBIN_RELATION))


def match_pair(pm_a: PlaceMap, pm_b: PlaceMap, *,
               geoms_a: Optional[Dict[str, ChannelGeometry]] = None,
               geoms_b: Optional[Dict[str, ChannelGeometry]] = None,
               selection: str = "blended",
               coverage_mode: str = "multiply",
               vote_mode: str = "per_channel",
               edge_weight_mode: str = "coupled",
               refine_mode: str = "robust",
               kind_mode: str = "strict",
               assign_mode: str = "hungarian",
               c_out: Optional[float] = 0.5,
               llr_profile=None,
               vsim: Optional[VS.VariableSimilarity] = None,
               vsim_mode: Optional[str] = None,
               diagnostics: bool = False,
               region: Optional[Sequence[float]] = None,
               region_a: Optional[Sequence[float]] = None,
               region_b: Optional[Sequence[float]] = None,
               kernel_mode: str = KERNEL_MODE,
               temperature_override: Optional[Dict[str, float]] = None,
               sharpening: float = 1.0,
               gate_frac: Optional[float] = None,
               use_struct_floor: bool = False,
               rel_pool: str = "mean",
               rel_use_warp: bool = True,
               rel_max_pairs: Optional[int] = None,
               count_missing_edges: bool = False,
               rel_holdout: bool = False,
               channel_fuse_mode: str = "linear",
               local_consistency: bool = True,
               repetition_weighting: bool = True,
               query_weighting: bool = False,
               query_self: Optional[QW.QuerySelfWeights] = None,
               motif_model: Optional[Any] = None,
               motif_weight: float = 0.25,
               motif_max_edges: int = 8,
               active_channels: Optional[Sequence[str]] = None,
               proposal_pool: str = "trimmed",
               orbit_views: Optional[Sequence[Any]] = None,
               pose_known_views: Optional[Sequence[Any]] = None,
               pose_band_width_extent_frac: float = 0.05,
               unified_fusion: bool = False,
               unified_coverage: bool = False,
               model_channel_weights=None,
               condition_confidence=None,
               coverage_llr_weight: float = 1.0,
               kp_meta_a=None
               ) -> Dict[str, Any]:
    """The one shared correspondence for (pm_a -> pm_b).

    [Build A3] default assignment is one-to-one Hungarian with dustbin
    ``c_out=0.5`` (abstains on occluded/infeasible Places).  ``selection":
    * ``selection="blended"`` -- non-negative cost = distance +
      FEAT_LAMBDA * (1 - readout feature) + topology mismatch; ``"geom_first"``
      -- geometry+typed edges decide the pair, readout is a tiny tie-break.
    ``active_channels`` limits score fusion AND proposal generation:
    pose-Hough votes and the refinement feature matrix are computed
    over the included channels only [1C.2]. Proper subsets disable
    cross-channel motif scoring.
    ``proposal_pool`` selects the proposal-vote matrix: ``"trimmed"``
    (build-F default; drops the single weakest channel per pair so one
    collapsed channel cannot veto proposals), ``"linear"`` (plain channel
    mean), or ``"joint"`` (legacy geometric mean, kept only for A/B).
    ``region=(cx, cy, extent)`` (fovea disk) restricts matching itself
    to in-region Places on both sides [Build O] (index masks into
    _refine; places/geoms are never sliced so ids stay aligned);
    ``region=None`` (default) keeps every Place a candidate.
    [Build P] ``region_a`` / ``region_b`` override the legacy
    both-sides ``region`` per side (a side's effective region is its
    ``region_*`` if given, else ``region``); pass ``region_a=region,
    region_b=None`` semantics via ``region=None, region_a=region``
    when the region lives in map A's frame only (pipeline).

    [Build H] ``pose_known_views=(view_a, view_b)`` (elev-azim specs) is an
    explicit ORACLE upper-bound diagnostic: candidate pairs are restricted
    upstream via ``bundle3d.filter_candidates`` (epipolar bands) before
    proposals/pose/assignment.  It is never part of the camera-free
    headline metric; invalid angles raise ``ValueError``.
    [Build M] each entry may instead be a ``camera_adapter.CameraPose``
    or raw 3x3 SO(3) matrix (arbitrary calibrated cameras, opaque
    string view IDs); the ``pairs ⊆ allowed`` hard gate is identical.

    [Build F] ``channel_fuse_mode="linear"`` and ``use_struct_floor=False"
    are the defaults: no Tukey outlier discard and no STRUCTURE hard veto.

    [P0-6] ablation knobs:
    * ``assign_mode`` may be set to ``"union_best"`` or ``"local"``.
    * ``coverage_mode="multiply"`` -- coverage multiplies every channel
      score (shipped).  ``"separate"`` -- coverage is reported only, never
      multiplied into the similarity.

    [M70 Pack 1] additive knobs (defaults preserve baseline):
    * ``use_struct_floor`` -- the STRUCT_FLOOR pose-collapse damp (default
      False; True opts back into the old hard veto ablation).
    * ``rel_pool`` -- pooling of ``_relational_term`` over pair-of-pairs:
      "mean" (shipped) | "trimmed" (10% each tail) | "median".
    * ``rel_use_warp`` -- True warps the A inter-place vector by the fitted
      rotation R (shipped); False compares in the identity frame.
    * ``rel_max_pairs`` -- None (shipped default) uses the FULL pair set;
      an int opts back into the explicit linspace cap.

    ``scores["conf"]`` is geometry-only **conditional on the correspondence
    selected by this match**: its metrics/weights do not use readout values,
    but changing readouts may change the selected pairs and hence the
    conditional statistic. It is not a marginal geometry-only re-match.
    """
    if selection not in ("blended", "geom_first"):
        raise ValueError("unknown selection %r" % (selection,))
    if coverage_mode not in ("multiply", "separate"):
        raise ValueError("unknown coverage_mode %r" % (coverage_mode,))
    if vote_mode not in ("joint", "per_channel"):
        raise ValueError("unknown vote_mode %r" % (vote_mode,))
    if edge_weight_mode not in ("coupled", "geometry_only"):
        raise ValueError("unknown edge_weight_mode %r" % (edge_weight_mode,))
    if refine_mode not in ("robust", "ls"):
        raise ValueError("unknown refine_mode %r" % (refine_mode,))
    if kind_mode not in ("strict", "soft"):
        raise ValueError("unknown kind_mode %r" % (kind_mode,))
    if assign_mode not in ("union_best", "local", "hungarian"):
        raise ValueError("unknown assign_mode %r" % (assign_mode,))
    #: [Build F2] calibrated PAVA hooks: a supplied dustbin LLR curve
    #: replaces the uncalibrated 0.5/0.25/0.25 cost against c_out=0.
    coverage_llr, dustbin_llr = _resolve_llr_profile(llr_profile)
    #: [Build J / L4] unified fusion consumes the profile's per-channel
    #: curves + combo weights; fail loud without them (no silent legacy
    #: fallback that would mask a misconfigured caller).
    _ch_curves, _combo_w = None, None
    if unified_fusion:
        _prof = llr_profile
        if isinstance(_prof, CAL.CalibratedLLRProfile):
            _ch_curves, _combo_w = _prof.channels, _prof.combo_weights
        elif isinstance(_prof, Mapping):
            _ch_curves = _prof.get("channels")
            _combo_w = _prof.get("combo_weights")
        elif _prof is not None:
            _ch_curves = getattr(_prof, "channels", None)
            _combo_w = getattr(_prof, "combo_weights", None)
        if not _ch_curves:
            raise ValueError(
                "unified_fusion requires an LLR profile with per-channel "
                "curves")
    if c_out is None:
        c_out = 0.5
    c_out = float(c_out)
    if not math.isfinite(c_out):
        raise ValueError("c_out must be finite")
    #: [Build F2] calibrated dustbin profile ALWAYS uses c_out = 0 (the
    #: LLR zero-crossing); a caller cannot silently keep the uncalibrated
    #: 0.5 threshold or another value.
    if dustbin_llr is not None:
        c_out = 0.0
    elif c_out <= 0.0:
        raise ValueError("c_out must be finite and > 0")
    if channel_fuse_mode not in ("tukey", "linear"):
        raise ValueError("unknown channel_fuse_mode %r" % (channel_fuse_mode,))
    if not (math.isfinite(float(coverage_llr_weight))
            and float(coverage_llr_weight) >= 0.0):
        raise ValueError("coverage_llr_weight must be finite and >= 0")
    if proposal_pool not in ("joint", "trimmed", "linear"):
        raise ValueError("unknown proposal_pool %r" % (proposal_pool,))
    # [Part 4] Build-G bounded local_warp DELETED (unused by the
    # runner; the legacy local_consistency residual field in _refine
    # -- sigma=2R, elementwise clip -- is the sole local warp).
    if orbit_views is not None and len(tuple(orbit_views)) != 2:
        raise ValueError("orbit_views must be a (view_a, view_b) pair")
    #: [Build H] pose-known candidate restriction (ORACLE diagnostic only,
    #: default OFF): known camera angles (elev-azim view specs) restrict
    #: the correspondence candidate set via bundle3d.filter_candidates
    #: BEFORE any proposal/pose step.  Invalid angles fail loudly here --
    #: an explicit opt-in must never silently degrade to unfiltered.
    _pose_known_diag: Optional[Dict[str, Any]] = None
    if pose_known_views is not None:
        _pk = tuple(pose_known_views)
        if len(_pk) != 2:
            raise ValueError("pose_known_views must be a (view_a, view_b) pair")
        _pw = float(pose_band_width_extent_frac)
        if not (math.isfinite(_pw) and _pw >= 0.0):
            raise ValueError("pose_band_width_extent_frac must be finite >= 0")
        from matching.m70 import bundle3d as _B3D
        #: [Build M] validate via the resolver: elev-azim tags take the
        #: verbatim legacy path; CameraPose / raw SO(3) matrices are
        #: accepted directly (opaque IDs only via CameraPose).
        _B3D._resolve_camera(_pk[0]); _B3D._resolve_camera(_pk[1])
    #: [Build B1] vsim=None stays backward-compatible (fixed kernel); a
    #: supplied fitted profile uses its own active mode unless the caller
    #: explicitly overrides vsim_mode.
    if vsim_mode is None:
        vsim_mode = vsim.mode if vsim is not None else "fixed"
    if vsim_mode not in VS.VSIM_MODES:
        raise ValueError("unknown vsim_mode %r" % (vsim_mode,))
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if not (math.isfinite(float(sharpening)) and float(sharpening) > 0.0):
        raise ValueError("sharpening must be finite and > 0")
    if gate_frac is not None and not (math.isfinite(float(gate_frac))
                                      and float(gate_frac) > 0.0):
        raise ValueError("gate_frac must be finite and > 0")
    if rel_pool not in REL_POOLS:
        raise ValueError("unknown rel_pool %r" % (rel_pool,))
    if rel_max_pairs is not None and int(rel_max_pairs) < 2:
        raise ValueError("rel_max_pairs must be >= 2 or None, got %r"
                         % (rel_max_pairs,))
    if temperature_override is not None:
        bad = [ch for ch, t in temperature_override.items()
               if ch not in CHANNELS or not (math.isfinite(float(t)) and float(t) > 0.0)]
        if bad:
            raise ValueError("invalid temperature override: %r" % (bad,))
    descriptor_version = CT.descriptor_version_of_readouts(pm_a.readouts)
    if CT.descriptor_version_of_readouts(pm_b.readouts) != descriptor_version:
        raise ValueError("descriptor version mismatch between views")
    version_temps = CT.readout_temperature_for(descriptor_version)
    temps = {ch: float((temperature_override or {}).get(
        ch, version_temps[ch])) for ch in CHANNELS}
    t0 = time.perf_counter()
    za = {ch: _normed(pm_a.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    zb = {ch: _normed(pm_b.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    #: [Build O] `region` (fovea disk) restricts MATCHING to in-region
    #: places on both sides via index masks threaded into _refine
    #: (pm places/geoms are never sliced, so place_ids and geoms keys
    #: stay aligned with the full anchor arrays).  It previously only
    #: moved _global_scale's percentiles.
    #: [Build P] per-side region resolution (see docstring).
    _reg_a = region_a if region_a is not None else region
    _reg_b = region_b if region_b is not None else region
    keep_a = _in_region(pa_xy, _reg_a) if _reg_a is not None else None
    keep_b = _in_region(pb_xy, _reg_b) if _reg_b is not None else None
    #: [Build O, clarified Build P] degenerate-region fallback: a
    #: side keeping fewer than 4 places cannot determine any
    #: correspondence family (4 is the codebase's pose/
    #: correspondence floor), so that side is non-restrictive
    #: instead of collapsing matching to NoCorrespondence.  Still
    #: triggers on the B3 fixture (2/6 kept: its 32x32 salience
    #: image is scale-mismatched to the synthetic placemap); after
    #: Build P's per-side scoping it no longer triggers on the
    #: wiring-smoke fixture (candidate side unrestricted).
    if keep_a is not None and int(keep_a.sum()) < 4:
        keep_a = np.ones(len(pa_xy), dtype=bool)
    if keep_b is not None and int(keep_b.sum()) < 4:
        keep_b = np.ones(len(pb_xy), dtype=bool)
    ca = (np.median(pa_xy[keep_a], axis=0) if (keep_a is not None
          and keep_a.any()) else np.median(pa_xy, axis=0))
    cb = (np.median(pb_xy[keep_b], axis=0) if (keep_b is not None
          and keep_b.any()) else np.median(pb_xy, axis=0))
    rs_a = np.asarray([p.r_norm for p in pm_a.places])
    rs_b = np.asarray([p.r_norm for p in pm_b.places])
    fam_a = [p.landmark for p in pm_a.places]
    fam_b = [p.landmark for p in pm_b.places]
    n_a, n_b = len(pm_a.places), len(pm_b.places)
    sx, sy = _global_scale(pm_a, pm_b, region_a=_reg_a, region_b=_reg_b)
    if vsim is not None and vsim_mode != "fixed" and vsim.mode != vsim_mode:
        #: [P0 fix] the EXPLICIT vsim_mode wins over the mode stored in the
        #: profile.  Without this, a learned_static profile passed with
        #: vsim_mode="structure_modulated" left params.mode="learned_static",
        #: so _dim_scale / modulation_scale silently returned 1.0 while
        #: scores reported modulated=True (silent no-op).
        from dataclasses import replace as _dc_replace
        vsim = _dc_replace(vsim, mode=vsim_mode)
    #: [Build O] the vsim=None default takes the INPUTS' descriptor
    #: version -- v1-dim params on v2 readouts silently mis-scored.
    P0 = VS.default_params(descriptor_version) \
        if vsim_mode == "fixed" else (
            vsim if vsim is not None
            else VS.default_params(descriptor_version))
    #: [Build B2] within-view repetition weights (fit-free, query/own view
    #: only), optional query-only weights, and optional fitted motif model.
    rep_a = (QW.repetition_weights_by_channel(pm_a)
             if repetition_weighting else None)
    rep_b = (QW.repetition_weights_by_channel(pm_b)
             if repetition_weighting else None)
    qw_self = (query_self if query_self is not None else
               QW.query_self_weights(pm_a, geoms_a)) if (query_weighting or query_self is not None) else None
    query_motifs, cand_motifs = (), ()
    # [1C.2] This is a scoring ablation: score fusion AND proposal
    # generation (pose-Hough votes + refinement feature matrix) are
    # restricted to `included`; the shared correspondence machinery
    # (families, refinement, assignment) is reused, not duplicated.
    included = tuple(CHANNELS if active_channels is None else active_channels)
    if not included or len(set(included)) != len(included) or set(included) - set(CHANNELS):
        raise ValueError("active_channels must be a nonempty subset of CHANNELS")
    if set(included) != set(CHANNELS):
        motif_model = None
    if motif_model is not None and geoms_a is not None and geoms_b is not None:
        from matching.m70 import motifs as MOT
        query_motifs = MOT.extract_motifs(pm_a, geoms_a,
                                          max_edges_per_center=motif_max_edges)
        cand_motifs = MOT.extract_motifs(pm_b, geoms_b,
                                         max_edges_per_center=motif_max_edges)

    # --- combined separable similarity (cached pairwise) --------------------
    def comb(i: int, j: int) -> float:
        """GEOMETRIC mean of temperature-scaled channel agreements.

        [root-cause fix] The arithmetic mean let three saturated generic
        channels (BOUNDARY/COLOUR on smooth green objects) drown a STRUCTURE
        collapse, flattening the proposal weights so the pose Hough had no
        signal and a noise/antipodal cell won.  exp(-mean_c(d_c / T_c))
        penalises any-channel disagreement, restoring true-pair dominance in
        the vote.

        [M13] WHY GEOMETRIC HERE BUT ARITHMETIC ELSEWHERE -- the means are
        not mixed casually, they serve different roles:
        * ``comb`` weights a PROPOSAL in a Hough vote: one collapsed
          channel must veto the cell, i.e. a soft-min (geometric mean of
          exp(-d) == exp(-mean d)); averaging would let three saturated
          channels outvote the collapse (the root-cause fix above).
        * ``_score``'s node blend and ``by_channel`` REPORT a match
          quality: channels are complementary evidence there, so the
          unbiased arithmetic mean of per-channel agreements is the
          honest average (coverage/typed terms then modulate it).
        * ``view_evidence`` averages per-channel CALIBRATED LLRs: under the
          working independence approximation, mean of log-likelihood
          ratios == sum/k, i.e. arithmetic in log space is the product of
          likelihood ratios with a k-scaled exponent -- the standard,
          transparent pooling of evidence.
        * ``_place_feature`` averages per-dim z-differences: a plain
          feature mean, no probabilistic claim.
        No other averaging rule is introduced anywhere in Phase A."""
        return float(prop_mat[int(i), int(j)])

    #: [v2.3 Block D / v2.3.1] full vectorized A x B channel-agreement
    #: matrices, feature matrix and proposal-vote matrix, computed once per
    #: pair and shared by every pose-family assignment refinement.
    #: [Part 3] v2 COLOUR abstention masks deleted with v2: v1 has no
    #: abstention flag, so _agreement_matrices always sees None
    #: (all-False semantics) for the only remaining descriptor version.
    col_abst_a = col_abst_b = None
    _allowed = None  #: [Build I] hard gate handed to _refine (pose-known)
    channel_mats, feat_mat, comb_mat = _agreement_matrices(
        za, zb, kernel_mode, temperatures=temps,
        col_abst_a=col_abst_a, col_abst_b=col_abst_b)
    if pose_known_views is not None:
        #: [Build H] restrict candidates UPSTREAM: every agreement matrix
        #: (per-channel, combined, feature) is zeroed outside the epipolar
        #: bands, so proposals, Hough votes, pose fits and assignment costs
        #: all see only pose-feasible pairs.  NaN abstention semantics
        #: INSIDE the bands are preserved (np.where keeps them).
        _allowed_map = _B3D.filter_candidates(
            pm_a, pm_b, _pk[0], _pk[1],
            width_extent_frac=_pw) if _pw > 0 else _B3D.filter_candidates(
            pm_a, pm_b, _pk[0], _pk[1])
        _idx_b = {p.place_id: j for j, p in enumerate(pm_b.places)}
        _allowed = np.zeros((len(pm_a.places), len(pm_b.places)), dtype=bool)
        for _i, _p in enumerate(pm_a.places):
            for _qid in _allowed_map.get(_p.place_id, ()):
                _j = _idx_b.get(_qid)
                if _j is not None:
                    _allowed[_i, _j] = True
        channel_mats = np.where(_allowed[None, :, :], channel_mats, 0.0)
        comb_mat = np.where(_allowed, comb_mat, 0.0)
        #: [Build I] NaN (not 0.0) outside the bands: _refine treats only
        #: non-finite feat as abstention; a finite 0.0 scored
        #: pair_q = 0.5*(1-dj) and could beat the dustbin (Step 0 leak).
        feat_mat = np.where(_allowed, feat_mat, np.nan)
        _n_tot = int(_allowed.size)
        _n_all = int(_allowed.sum())
        #: [Build M] JSON-safe view labels: opaque view_id strings for
        #: CameraPose inputs (never a dataclass repr), str() for tags.
        _pose_known_diag = dict(
            view_a=_B3D._view_label(_pk[0]), view_b=_B3D._view_label(_pk[1]),
            width_extent_frac=float(_pw),
            n_allowed_pairs=_n_all, n_total_pairs=_n_tot,
            allowed_frac=(float(_n_all / _n_tot) if _n_tot else 0.0),
            mean_candidates_per_query=(
                float(_n_all / len(pm_a.places)) if len(pm_a.places) else 0.0))
    if set(included) != set(CHANNELS):
        #: [1C.2 ablation honesty] a strict ``active_channels`` subset
        #: gates PROPOSAL generation too, not only final score fusion:
        #: inactive channels may not vote in the pose Hough
        #: (prop_mat) nor steer refinement through the feature matrix
        #: (feat_mat).  The full-channel default path below is
        #: untouched (bit-identical).
        _idx = [CHANNELS.index(c) for c in included]
        _sub = channel_mats[_idx]
        _fin = np.isfinite(_sub)
        _cnt = _fin.sum(axis=0)
        _sub_comb = np.where(
            _cnt > 0,
            np.exp(np.where(_fin, np.log(np.maximum(_sub, 1e-6)), 0.0
                            ).sum(axis=0) / np.maximum(_cnt, 1)),
            0.0)
        if _allowed is not None:
            _sub_comb = np.where(_allowed, _sub_comb, 0.0)
        if len(_idx) == 1:
            #: "trimmed" would drop the only channel and zero every
            #: proposal; a single included channel votes as itself.
            prop_mat = np.where(_fin[0], _sub[0], 0.0)
        else:
            prop_mat = _proposal_matrix(_sub, _sub_comb, proposal_pool)
        _sub_feat = np.where(
            _cnt > 0,
            np.where(_fin, _sub, 0.0).sum(axis=0) / np.maximum(_cnt, 1),
            0.0)
        #: preserve NaN abstention semantics of the original feat_mat
        #: (pose-band exterior stays NaN, never a finite 0.0 that
        #: could beat the dustbin inside _refine).
        feat_mat = np.where(np.isfinite(feat_mat), _sub_feat, feat_mat)
    else:
        prop_mat = _proposal_matrix(channel_mats, comb_mat, proposal_pool)

    # --- sparse proposals ---------------------------------------------------
    fam_b_idx: Dict[str, List[int]] = {}
    for j, f in enumerate(fam_b):
        fam_b_idx.setdefault(f, []).append(j)

    def _stratified(ids: List[int], k: int) -> List[int]:
        """[root-cause fix] round-robin over a 4x4 grid of B's anchor bbox --
        the old `[:BRIDGE_SAMPLE]` took the first k in salience order, which
        clustered in one map region and starved proposals elsewhere."""
        if len(ids) <= k:
            return list(ids)
        xy = pb_xy[np.asarray(ids, dtype=int)]
        lo = pb_xy.min(axis=0)
        span = np.maximum(pb_xy.max(axis=0) - lo, 1e-6)
        g = np.clip(((xy - lo) / span * 4.0).astype(int), 0, 3)
        buckets: Dict[Tuple[int, int], List[int]] = {}
        for slot, j in enumerate(ids):
            buckets.setdefault((int(g[slot, 0]), int(g[slot, 1])),
                               []).append(int(j))
        out: List[int] = []
        while len(out) < k:
            grew = False
            for key in sorted(buckets):
                if buckets[key]:
                    out.append(buckets[key].pop(0))
                    grew = True
                    if len(out) >= k:
                        break
            if not grew:
                break
        return out

    #: [Build L / audit #17-note] "sample" bridges only TOP-UP small
    #: families: when a family already has >= BRIDGE_SAMPLE (=50)
    #: candidates the bridge sample is skipped for that row — bridges
    #: exist to give sparse families cross-family proposals, not to
    #: dilute well-populated ones.  (Verified: this guard is the
    #: existing `len(cands) < BRIDGE_SAMPLE` condition; unchanged.)
    bridges = _stratified(fam_b_idx.get("sample", []), BRIDGE_SAMPLE)
    prop: List[Tuple[float, int, int]] = []        # coarse, i, j
    for i in range(n_a):
        cands = list(fam_b_idx.get(fam_a[i], ()))
        if len(cands) < BRIDGE_SAMPLE:
            cands = cands + [j for j in bridges if j not in set(cands)]
        for j in cands:
            dr = abs(float(rs_a[i] - rs_b[j]))
            fam_bonus = 1.0 if fam_a[i] == fam_b[j] else 0.7
            coarse = fam_bonus * math.exp(-(dr / 0.25) ** 2) * comb(i, j)
            prop.append((coarse, i, j))
    prop.sort(key=lambda t: (-t[0], t[1], t[2]))
    #: [v2.3 Block F] keep the FULL proposal list for the per-channel vote
    #: diagnostic; the joint Hough vote still uses only the top COARSE_KEEP.
    all_prop = list(prop)
    prop = prop[:COARSE_KEEP]
    if not prop:                                                     # pragma: no cover
        raise NoCorrespondence("no proposals for %r -> %r" % (pm_a.view_id, pm_b.view_id))

    # --- vote pose families (rotation x translation, global aniso scale) ----
    #: [Audit] translation votes live in MAP-B coordinates (tx, ty are
    #: differences of B-frame positions), so the bin width uses map B's
    #: support radius (falling back to A's only when B's is degenerate),
    #: not A's -- with very different map scales the old A-scale bin
    #: smeared/shrank the B-frame translation vote.
    sr_b = (pm_b.support_radius if float(pm_b.support_radius) > 0.0
            else pm_a.support_radius)
    bin_t = max(TRANS_BIN_FRAC * sr_b, 1e-6)
    #: [root-cause fix] vote rotation from ANGLE-SIDE positions warped by the
    #: same model the affine uses (A_mat = R @ diag(sx, sy)): the old frame-
    #: angle difference th_b - th_a ignored the anisotropic scale, so true
    #: upright pairs spread across quadrants and smeared the 0-degree Hough
    #: peak below the noise floor.  Near-centroid levers (unstable angles)
    #: are skipped, mirroring the placemap r_norm guard.
    #: [Build A3] the old code overwrote the median ``cb`` with a mean at
    #: line ~348, mixing a median ca with a mean cb.  Use the median centre
    #: consistently for pose voting and the upright seed (robust to
    #: occluded/outlier Places); ``cb`` is never overwritten.
    va_s = (pa_xy - ca) * np.array([sx, sy])       # A offsets -> B aspect
    vb_o = pb_xy - cb
    ang_a = np.arctan2(va_s[:, 1], va_s[:, 0])
    ang_b = np.arctan2(vb_o[:, 1], vb_o[:, 0])
    #: [Audit] levers gate B-frame offsets by B's scale (vb_o), A-frame
    #: offsets by A's scale (va_s): a single A-scale lever wrongly
    #: rejected near-centroid B partners on a much larger B map.
    lever_min_a = 0.15 * pm_a.support_radius
    lever_min_b = 0.15 * sr_b
    #: [v2 / section 4.2] JOINT vote (shipped) or PER-CHANNEL vote:
    #: each typed channel casts its own Hough votes over its own readout
    #: agreement, and the per-channel vote maps both seed candidate pose
    #: families AND measure cross-channel vote agreement/conflict.  Every
    #: surviving family is still refined into ONE SharedAlignment.
    def _cell_of(i: int, j: int) -> Optional[Tuple[int, int, int]]:
        if (float(np.hypot(va_s[i, 0], va_s[i, 1])) < lever_min_a
                or float(np.hypot(vb_o[j, 0], vb_o[j, 1])) < lever_min_b):
            return None
        rot = _wrap(float(ang_b[j] - ang_a[i]))
        r_bin = int(rot / ROT_BIN) % 24
        A0 = _rot_scale(float(rot), sx, sy)
        pred = _warp(pa_xy[i:i + 1], A0, np.zeros(2), ca)[0]
        tx, ty = pb_xy[j] - pred
        tb = (int(math.floor(tx / bin_t)), int(math.floor(ty / bin_t)))
        return (r_bin, tb[0], tb[1])

    cells: Dict[Tuple[int, int, int], float] = {}
    cells_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    cells_all_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    for coarse, i, j in prop:
        key = _cell_of(i, j)
        if key is None:
            continue
        cells[key] = cells.get(key, 0.0) + coarse
        if vote_mode == "per_channel":
            #: [v2 fix] INDEPENDENT channel votes: weight by this channel's
            #: own fam/dr/agreement term ONLY -- never by the joint all-channel
            #: ``coarse``/``comb``, which pre-suppressed a channel that
            #: disagreed with the others before voting.
            base = ((1.0 if fam_a[i] == fam_b[j] else 0.7)
                    * math.exp(-(abs(float(rs_a[i] - rs_b[j])) / 0.25) ** 2))
            for ci, ch in enumerate(CHANNELS):
                ch_comb = float(channel_mats[ci, i, j])
                if not math.isfinite(ch_comb):
                    #: [Build F3b] abstained COLOUR pair: no COLOUR vote
                    continue
                cells_ch[ch][key] = (cells_ch[ch].get(key, 0.0)
                                     + base * ch_comb)
    if vote_mode == "per_channel":
        #: [v2.3 Block F] per-channel vote DIAGNOSTIC sees ALL proposals, not
        #: just the joint-filtered top COARSE_KEEP.
        for coarse, i, j in all_prop:
            key = _cell_of(i, j)
            if key is None:
                continue
            base = ((1.0 if fam_a[i] == fam_b[j] else 0.7)
                    * math.exp(-(abs(float(rs_a[i] - rs_b[j])) / 0.25) ** 2))
            for ci, ch in enumerate(CHANNELS):
                ch_comb = float(channel_mats[ci, i, j])
                if not math.isfinite(ch_comb):
                    #: [Build F3b] abstained COLOUR pair: no COLOUR vote
                    continue
                cells_all_ch[ch][key] = (cells_all_ch[ch].get(key, 0.0)
                                         + base * ch_comb)
    top_cells = sorted(cells.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_FAMILIES]
    #: [root-cause fix] ALWAYS evaluate an upright (rot ~ 0) hypothesis
    #: centred on the two centroids, so a split/low-vote 0-degree peak is
    #: never dropped in favour of an antipodal or noise cell.
    seed_key = (0, int(math.floor(cb[0] / bin_t)),
                int(math.floor(cb[1] / bin_t)))
    cand_cells = list(top_cells)
    if seed_key not in [key for key, _v in cand_cells]:
        cand_cells.append((seed_key, cells.get(seed_key, 0.0)))
    channel_top: Dict[str, Optional[Tuple[int, int, int]]] = {}
    if vote_mode == "per_channel":
        seen_keys = {k for k, _v in cand_cells}
        for ch in CHANNELS:
            ranked = sorted(cells_ch[ch].items(),
                            key=lambda kv: (-kv[1], kv[0]))[:2]
            #: diagnostic top comes from ALL proposals; family seeding still
            #: uses the joint-filtered cells_ch for backward behavior.
            ranked_all = sorted(cells_all_ch[ch].items(),
                                key=lambda kv: (-kv[1], kv[0]))
            channel_top[ch] = ranked_all[0][0] if ranked_all else None
            for key, val in ranked:
                if key not in seen_keys:
                    cand_cells.append((key, float(cells.get(key, val))))
                    seen_keys.add(key)

    #: [Part 3] the v2 all-abstained-COLOUR vote removal died with
    #: v2 (v1 COLOUR always votes).
    idx_a = _typed_indexes(geoms_a)
    idx_b = _typed_indexes(geoms_b)
    target_b = _typed_target_indexes(geoms_b)
    edge_cache: Dict[Any, float] = {}
    best: Dict[str, Any] = None
    families: List[Dict[str, Any]] = []
    best_key = None
    best_diag: Dict[str, float] = {}
    for (r_bin, bx, by), votes in cand_cells:
        rot = (r_bin + 0.5) * ROT_BIN
        A = _rot_scale(rot, sx, sy)
        t0v = np.array([(bx + 0.5) * bin_t, (by + 0.5) * bin_t])
        fam_diag: Dict[str, float] = {}
        pairs, A, t = _refine(pm_a, pm_b, A, t0v, ca, pb_xy,
                              geoms_a=geoms_a, geoms_b=geoms_b,
                              selection=selection, refine_mode=refine_mode,
                              kind_mode=kind_mode, kernel_mode=kernel_mode,
                              assign_mode=assign_mode, c_out=c_out,
                              dustbin_llr=dustbin_llr,
                              feature_mat=feat_mat,
                              allowed=_allowed,
                              keep_a=keep_a, keep_b=keep_b,
                              local_consistency=local_consistency,
                              idx_a=idx_a, idx_b=idx_b, target_b=target_b,
                              edge_cache=edge_cache, gate_frac=gate_frac,
                              diag_out=fam_diag,
                              kp_meta_a=kp_meta_a)
        if len(pairs) < 3:                                          # pragma: no cover
            families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                             "n": len(pairs), "combined": 0.0})
            continue
        if float(np.linalg.det(A)) <= 0.0:
            families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                             "n": len(pairs), "combined": 0.0})
            continue                        #: [audit 1C] mirror flip
        _pa = pa_xy[np.asarray([p[0] for p in pairs], dtype=int)]
        _pb = pb_xy[np.asarray([p[1] for p in pairs], dtype=int)]
        _res = np.linalg.norm(_warp(_pa, A, t, ca) - _pb, axis=1)
        _med_res = float(np.median(_res)) if len(_res) else float("inf")
        fam_r_geom = float(np.exp(-_med_res / max(float(pm_a.support_radius), 1e-9)))
        #: [Build D3] score motifs AFTER pairs form and require matched
        #: motif centers to agree with the shared correspondence.
        if motif_model is not None and query_motifs and cand_motifs:
            fam_pair_map = {pm_a.place_ids[i]: pm_b.place_ids[j]
                            for i, j in pairs}
            fam_motif_score = float(motif_model.match_score(
                query_motifs, cand_motifs, vsim=P0, pair_map=fam_pair_map))
        else:
            fam_motif_score = 0.0
        score = _score(pairs, za, zb, pm_a, pm_b, geoms_a, geoms_b, A,
                       coverage_mode=coverage_mode, r_geom=fam_r_geom,
                       edge_weight_mode=edge_weight_mode, kind_mode=kind_mode,
                       vsim=P0, vsim_mode=vsim_mode, diagnostics=diagnostics,
                       kernel_mode=kernel_mode, temperatures=temps,
                       sharpening=float(sharpening),
                       use_struct_floor=bool(use_struct_floor),
                       rel_pool=rel_pool,
                       rel_use_warp=bool(rel_use_warp),
                       rel_max_pairs=rel_max_pairs,
                       count_missing_edges=count_missing_edges,
                       rel_holdout=rel_holdout,
                       channel_fuse_mode=channel_fuse_mode,
                       idx_a=idx_a, idx_b=idx_b, target_b=target_b,
                       repetition_a=rep_a, repetition_b=rep_b,
                       repetition_weighting=bool(repetition_weighting),
                       query_self=qw_self, motif_score=fam_motif_score,
                       motif_weight=float(motif_weight), active_channels=included,
                       coverage_llr=coverage_llr,
                       unified_fusion=bool(unified_fusion),
                       unified_coverage=bool(unified_coverage),
                       channel_curves=_ch_curves, combo_weights=_combo_w,
                       model_prior=model_channel_weights,
                       condition_confidence=condition_confidence,
                       coverage_llr_weight=float(coverage_llr_weight))
        families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                         "n": len(pairs),
                         "combined": float(score["combined"])})
        if best is None or score["combined"] > best["score"]:
            best = {"pairs": pairs, "A": A, "t": t, "score": score["combined"],
                    "scores": score, "votes": float(votes), "rot": rot,
                    #: [Audit] report the r_geom _score ACTUALLY used for
                    #: topology modulation (the independent geometry-only
                    #: reliability when that pass ran; fam_r_geom only as
                    #: the no-geometry fallback it was passed in as), so
                    #: the exposed value is not a second, readout-coupled
                    #: number under the same name.  Pinned behaviour
                    #: (test_build_b1) is on _score's own r_geom.
                    "r_geom": float(score.get("r_geom", fam_r_geom)),
                    "family_key": (r_bin, bx, by)}
            best_key = (r_bin, bx, by)
            best_diag = dict(fam_diag)
    if best is None:                                                # pragma: no cover
        raise NoCorrespondence("no correspondence family survived for %r -> %r"
                         % (pm_a.view_id, pm_b.view_id))

    pairs = tuple(sorted((pm_a.place_ids[i], pm_b.place_ids[j])
                         for i, j in best["pairs"]))
    rot_final, sx_f, sy_f = _decompose(best["A"])
    tilt = math.degrees(math.acos(min(max(min(sx_f, sy_f) / max(sx_f, sy_f),
                                          0.0), 1.0)))
    if sy_f < sx_f:
        tilt = -tilt
    ts = best["t"]
    alignment = SharedAlignment(
        query_view=pm_a.view_id, stored_view=pm_b.view_id, pairs=pairs,
        rotation=rot_final % TWO_PI, scale_x=max(sx_f, 1e-3),
        scale_y=max(sy_f, 1e-3), translation=(float(ts[0]), float(ts[1])),
        tilt_deg=float(tilt), combined_score=float(best["score"]),
        channel_scores=tuple((ch, float(best["scores"]["by_channel"][ch]))
                             for ch in CHANNELS))
    #: [Build G] bounded-warp diagnostics + optional orbit depth.  Both
    #: are opt-in: legacy calls (no flags) see neither key.
    _extra_result: Dict[str, Any] = {}
    if _pose_known_diag is not None:
        #: [Build H] oracle-diagnostic provenance (pose-known arm only).
        _extra_result["pose_known"] = dict(_pose_known_diag)
    if orbit_views is not None:
        try:
            from matching.m70 import dorsal as _dorsal
            _lifted, _depths, _meta = _dorsal.orbit_depth(
                pm_a, pm_b, alignment, orbit_views[0], orbit_views[1])
            _obs = [bool(d.observable) for d in _depths]
            _extra_result["orbit_depth"] = {
                "observable_frac": (float(np.mean(_obs)) if _obs else 0.0),
                "n_observable": int(sum(_obs)),
                "n_places": int(len(_obs)),
                "depths": [d.to_dict() for d in _depths],
                "meta": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in _meta.items()},
            }
        except (ValueError, TypeError, KeyError, IndexError,
                AttributeError) as exc:  # graceful abstention, never fabricated z
            _extra_result["orbit_depth"] = {
                "observable_frac": 0.0, "n_observable": 0,
                "n_places": int(len(pm_a.places)),
                "depths": [], "reason": "abstain: %s" % (exc,),
            }
    return {
        **_extra_result,
        "alignment": alignment,
        "seconds": float(time.perf_counter() - t0),
        "n_matched": len(pairs),
        "assign_mode": assign_mode,
        "c_out": float(c_out),
        "local_consistency": bool(local_consistency),
        "assignment_efficiency": float(best_diag.get(
            "assignment_efficiency", 0.0)),
        "in_gate_frac": float(best_diag.get("in_gate_frac", 1.0)),
        #: [M70 Pack 1] raw affine exports of the winning family: the exact
        #: matrices ``_warp`` refined (``x_b = A (x_a - a_center) + t``),
        #: with ``a_center`` = median of map A's anchors -- no polar
        #: decomposition, so shear survives for post_affine_residual_report
        #: / ARAP decisions.  Additive: every pre-Pack-1 key is preserved.
        "a_matrix": np.asarray(best["A"], dtype=np.float64),
        "translation": (float(ts[0]), float(ts[1])),
        "a_center": (float(ca[0]), float(ca[1])),
        #: [M70 Pack 1] uniqueness margin of the winning assignment:
        #: per matched A place, best feature minus the second-best feature
        #: in the SAME A row (local vs union_best analysis).
        "uniqueness_margin_mean": float(best_diag.get(
            "uniqueness_margin_mean", 0.0)),
        "uniqueness_margin_min": float(best_diag.get(
            "uniqueness_margin_min", 0.0)),
        #: [Item 6] pre-warp global extent ratios: the aspect-mismatch
        #: feature for the GEOM LLR curve (sx != sy = foreshortening).
        "global_scale": (float(sx), float(sy)),
        #: [Build A3] explicit geometry reliability from alignment residual.
        "r_geom": float(best.get("r_geom", 0.0)),
        "family_votes": best["votes"],
        "topology": {ch: float(best["scores"]["topology"][ch])
                     for ch in CHANNELS},
        #: [audit 1A] node + typed summaries exposed for Item-6 LLR
        #: calibration (blend weights both; never max()).
        "scores": best["scores"],
        #: [Build B2] query-only weights and motif evidence (auditable).
        "query_weights": (qw_self.to_dict() if qw_self is not None else None),
        "repetition_weighting": bool(repetition_weighting),
        "motif_score": float(best["scores"].get("motif_score", 0.0)),
        "motif_weight": float(motif_weight),
        #: every evaluated pose family (diagnostics / Item-6 analysis).
        "families": families,
        #: [v2] selectable knobs reported for auditability
        "vote_mode": vote_mode, "proposal_pool": proposal_pool,
        "edge_weight_mode": edge_weight_mode,
        "refine_mode": refine_mode, "kind_mode": kind_mode,
        "vsim_mode": vsim_mode, "kernel_mode": kernel_mode,
        #: [v2 / section 4.2] per-channel voting verdict
        "channel_votes": {ch: (list(channel_top.get(ch))
                               if channel_top.get(ch) is not None else None)
                          for ch in CHANNELS} if vote_mode == "per_channel"
        else {},
        "vote_conflict": _vote_conflict(channel_top, best_key)
        if vote_mode == "per_channel" else None,
        "llr_profile": bool(llr_profile is not None),
        "coverage_llr": bool(coverage_llr is not None),
        "dustbin_llr": bool(dustbin_llr is not None),
        "pair_qualities": list(best_diag.get("pair_qualities", ())),
        "candidate_qualities": list(best_diag.get("candidate_qualities", ())),
    }


