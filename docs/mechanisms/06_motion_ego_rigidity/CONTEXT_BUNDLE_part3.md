### caller `scripts/pc_eval_video.py:1-17` (references `tracked`)

```python
"""Build T: real-sequence end-to-end driver for p6ext Stage1Runner.

Runs the full stack (L0 ego -> L1 tracked placemap -> L2 Phase A/B ->
L4 anchor port -> L5 Evidence, plus opt-in Stage-2 rigidity/seam and
Stage-3 partgraph) over a real image sequence directory and writes a
diagnostics JSON (per-frame L0-L6a traces + summary counters).

Input honesty contract:
- Tracks are REAL: pyramidal Lucas-Kanade (OpenCV) seeded from the
  enrollment graph's anchor nodes, replenished with fresh Shi-Tomasi
  features (negative ids, never colliding with graph node ids).
- Background witnesses are REAL static-consensus tracks
  (displacement <= bg_disp_px after >=2 frames); foreground is the
  rest.  No GT masks, no GT poses, no GT depths are injected.
- Depths are None (no depth sensor on these sequences): Stage-2
  enrollment therefore abstains (`observable_z` unknown) on real
  photos; Stage-3 abstains with <2 confirmed parts.  Dynamics of
```

### caller `scripts/pc_eval_video.py:45-73` (references `DeformGraph`)

```python
import cv2
cv2.setNumThreads(1)  # [Build Z7a determinism] threaded LK/flow reductions are scheduling-dependent; single-thread for reproducible traces
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import similarity_scoring.calibration as CAL
import fixed_features.frontend as frontend
from channels_placemap.placemap import build_place_map
from similarity_scoring.pipeline import StoredObject
from similarity_scoring.recognition import ViewGraph
from channels_placemap.continuity import build_channel_geometries
from motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from motion_ego_rigidity.fg_split import _spread_cells, split_bg_fg
import orchestrator.runner as R
from orchestrator.runner import Stage1Runner
from dataclasses import replace as _dc_replace  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
import motion_ego_rigidity.dorsal as _DOR
import geometry_3d.bundle3d as _B3D
import geometry_3d.camera_adapter as _CA
from similarity_scoring.correspondence import match_pair as _match_pair
from similarity_scoring.correspondence import NoCorrespondence as _NoCorr


def harness_profile():
    """Same construction as tests/dense_harness.profile() (the shared
```

### caller `scripts/pc_eval_video.py:253-281` (references `orbit_depth`)

```python
    h, w = gray.shape[:2]
    b = max(1, min(band, h // 4, w // 4))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    m = np.zeros((h, w), bool)
    m[:b] = m[-b:] = True
    m[:, :b] = m[:, -b:] = True
    frac = float((mag[m] > grad_thresh).mean())
    return frac >= min_frac, frac


# ---------------------------------------------------------- [Build U]
# Real triangulated geometry modes.  Depths fed to the runner come
# ONLY from dorsal.orbit_depth triangulations of real correspondences
# (match_pair at enrollment; LK two-step tracks per step) under
# explicitly-labelled camera models:
#   mode "herz": real calibrated EPFL poses (.png.P), loaded through
#                camera_adapter.CameraTable.from_colmap_txt.
#   mode "ring": COIL-20 turntable ring assumption (5deg steps,
#                stated radius/focal; sign probed, see t-results).
# orbit_depth returns ORTHOGRAPHIC signed depths (px rel. centroid);
# conversion to the runner's metric camera depth uses a scale/shift
# fit: Herz via DLT triangulation under the real P matrices on the
# enrollment pairs; ring via the stated model (a=D, b=+-D/f).


def _rq_from_P(P):
    """P (3x4) -> (K, R_wc, C) with K upper-triangular, det(R)=+1."""
```

### caller `attention_memory/adapters.py:1-17` (references `AnchorResult`)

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


```

### caller `attention_memory/adapters.py:23-51` (references `AnchorResult`)

```python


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
```

### caller `attention_memory/attention_wiring.py:134-162` (references `Depth`)

```python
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
```

### caller `attention_memory/attention_wiring.py:194-222` (references `orbit_depth`)

```python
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
```

### caller `similarity_scoring/correspondence.py:1-17` (references `proposals`)

```python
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
```

### caller `similarity_scoring/correspondence.py:19-47` (references `proposals`)

```python
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import similarity_scoring.variable_similarity as VS
import similarity_scoring.query_weighting as QW
from channels_placemap.placemap import _in_region
from channels_placemap.continuity import KIND_FAMILY, _normed, _wrap, _wrap_signed_pi, W_MIN, dim_agreement, geometry_only_weight, kind_affinity
from contracts.contracts import CHANNELS, KERNEL_MODE, KERNEL_MODES, ChannelGeometry, GeometryEdge, PlaceMap, SharedAlignment

# --- Stage 2 Step 4: pass decomposition behind this facade. ---
# proposals/assign/score/refine live in correspondence_*.py;
# match_pair + NoCorrespondence stay here.  Callers import pass
# helpers directly from the owning correspondence_* module
# (Phase 1 shim removal); no pipeline names are re-exported here.
from similarity_scoring.correspondence_proposals import TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, COARSE_KEEP, BRIDGE_SAMPLE, FEAT_LAMBDA
from similarity_scoring.correspondence_proposals import _warp, _global_scale, _vote_conflict, _rot_scale, _place_feature, _proposal_matrix
from similarity_scoring.correspondence_assign import _decompose, _typed_indexes, _typed_target_indexes
from similarity_scoring.correspondence_score import _relational_term, _score
from similarity_scoring.correspondence_refine import _agreement_matrices, _refine


class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""


```

### caller `similarity_scoring/correspondence.py:121-149` (references `proposals`)

```python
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
```

### caller `similarity_scoring/pipeline.py:391-419` (references `analyze`)

```python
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
                   "dorsal": {k: v for k, v in dorsal_state.items()
                              if k != "scene"}})

    # ---- 4. salience + attention
    circles = ()
    region = config.region
```

## Pin tests (index only — bodies live in tests/)

- `tests/dense_harness.py`: (helpers)
- `tests/test_atoms_eval_smoke.py`: `test_bg_context_fraction`, `test_bootstrap_and_ari_helpers`, `test_heldout_precheck_enforcement`, `test_smoke_eval_end_to_end`
- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_atoms_part2_5a.py`: `test_artifact_roundtrip_and_guards`, `test_blob_layout_abstains_low_coherence`, `test_boundary_collapsed_survives_partial_occlusion`, `test_compute_globals_mean_spread_and_floor`, `test_fit_form_curve_gate_and_neutral_abstain`, `test_fit_kernel_temperature_bisection`, `test_fit_temperature_bisection`, `test_flat_patch_colour_pair_level_abstain`, `test_invariance_gate_exposure_and_rotation`, `test_old_artifact_schema_raises`, `test_raw_distance_mask_overlap_and_value`, `test_split_isolation_and_unlabelled_guards`, `test_textured_patch_layout_valid_small_radius`
- `tests/test_atoms_part2_5b.py`: `test_endpoint_cache_equivalence`, `test_full_mode_hygiene_fail_closed`, `test_full_mode_report_structure`, `test_variant_transforms_monotone_and_bounded`
- `tests/test_atoms_part3.py`: `test_1_continuity_at_threshold`, `test_2_mask_and_abstention_invariants`, `test_3_low_self_disc_wide_atom`, `test_4_coarse_parent_fallback`, `test_5_wide_atom_typical_member`, `test_6_monotonicity_and_nan_safety`, `test_crossfit_two_groups_and_c0_underpowered_label`, `test_instance_group_oof_isolation`, `test_mask_kwargs_rejected_and_basis_hard_reject`, `test_two_sided_form_selection`, `test_vocab_and_fit_roundtrip`, `test_vocab_fit_constraints_and_carried_exclusion`, `test_zero_cv2_in_atoms_package`
- `tests/test_atoms_part4.py`: `test_basis_mismatch_only_hard_reject`, `test_combo_weights_oof_excludes_starved_channels`, `test_model_scoring_and_3d_gate`, `test_part_assignments_and_carried_semantics`, `test_record_roundtrip_and_migration`, `test_rel_c_normalization_and_nms`, `test_shortlist_gates_fine_candidates`, `test_zero_cv2_in_package`
- `tests/test_atoms_part5.py`: `test_arm_d_combiner_fit`, `test_arm_d_non_stacking_replacement`, `test_constellation_attachment_and_coverage`, `test_constellation_collinear_turn_gated_zero`, `test_constellation_matching_and_isosceles_order`, `test_kind_dev_split_and_commit_bars`, `test_kind_merge_optimistic_with_exact_rollback`, `test_kind_retire_lowest_use_then_self_disc`, `test_kind_strict_gate_and_roundtrip`, `test_link_requires_five_matches_and_undo_exact`, `test_link_roundtrip`, `test_link_undo_lifo_and_roles`, `test_zero_cv2_in_package`
- `tests/test_audit_fixes_ii.py`: `test_adjusted_rand_index_basics`, `test_build_constellations_topk_shapes_coarse_key`, `test_carr_lookup_stem_keyed_and_flat`, `test_constellation_llr_missing_vertex_abstains`, `test_fit_blend_curve_length_mismatch_raises_valueerror`, `test_inner_oof_self_disc_populates_fold_vocab`, `test_kind_ari_entry_is_computed_not_hardcoded`, `test_linkstore_dedup_repeated_pairs`, `test_linkstore_membership_filter`, `test_match_constellations_requires_same_form`, `test_propose_merge_scores_validation_records_only`, `test_sigma_no_overlap_no_shrink_under_override`
- `tests/test_build_a1_contracts.py`: `test_absent_is_not_clamped_to_zero_in_texture_contrast`, `test_build_graph_mints_nodes_without_binder_edges`, `test_carrier_to_tangent_matches_gabor_bar_axis`, `test_contour_peak_slot_order_and_endpoint_clamping`, `test_curve_complex_template_hits_skip_absent_sequence_slots`, `test_junction_lens_absent_gaps_are_sentinel_and_none`, `test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize`, `test_population_distance_soft_bumps_are_not_uniform_for_small_axes`, `test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius`, `test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys`, `test_wrapped_bin_distance_wraps_before_min`
- `tests/test_build_atoms_fit_smoke.py`: `test_build_atoms_fit_two_clip_smoke`, `test_make_negatives_restored_assignment`
- `tests/test_build_b2_repetition_motifs_query.py`: `test_b2_motif_blend_raises_score_without_overwriting_raw_evidence`, `test_b2_query_weighting_uses_only_query_self_evidence`, `test_b2_repetition_sharing_does_not_inflate_ten_duplicates`, `test_b2_three_place_motif_recurrence_cross_channel_and_perturbation`
- `tests/test_build_b3_wiring_eval.py`: `test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts`, `test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline`, `test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills`, `test_eth80_builder_split_and_view_cache`
- `tests/test_build_d_matching.py`: `test_evaluation_reports_abstentions_without_inventing_scores`, `test_motifs_require_the_correct_shared_pair`, `test_proposals_trim_one_channel_without_changing_evidence`
- `tests/test_build_e0_evaluation.py`: `test_auc_and_means_omit_abstentions_and_give_ties_half_credit`, `test_expanded_eth80_excludes_maps_and_freezes_fit`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_h.py`: `test_border_illuminant_applies_no_post_gain_clip`, `test_junction_grid_matches_bruteforce_including_borders`, `test_pose_known_invalid_views_fail_loudly_and_off_by_default`, `test_pose_known_orbit_still_abstains_on_degenerate_views`, `test_pose_known_restricts_candidates_upstream`, `test_query_weighting_prevents_corrupted_channel_dilution`
- `tests/test_build_i.py`: `test_bag_score_anchor_permutation_purity`, `test_canonical_frame_fusion_no_mixed_frames_overlap_inflation`, `test_chained_covariance_rotation_and_offdiagonals`, `test_depth_sign_resolved_by_depth_order_not_point_count`, `test_image_level_patch_permutation_bag_high_3d_rejects`, `test_orthographic_pose_det_plus_one_and_floors`, `test_place_bundle3d_separate_slots_and_summary`, `test_pose_known_llr_profile_no_out_of_band_leak`, `test_query_weights_agreement_scaled_all_collapse_abstains`, `test_query_weights_agreement_scaled_suppresses_babbling_channel`, `test_rigidity_split_hinged_two_part_splits`, `test_rigidity_split_rigid_object_no_split`, `test_verifier_rejects_descriptor_scrambled_correspondences`, `test_visibility_conditioned_dustbin_both_modes`
- `tests/test_build_j.py`: `test_channel_llr_curves_fit_dead_channel_flat`, `test_cloud_depth_order_edges_live_and_pose_transported`, `test_combo_weights_do_not_double_count_correlated_duplicate`, `test_condition_confidence_signed_llr_suppression`, `test_decide_channel_scales_all_channels_and_guard`, `test_llr_profile_roundtrip_and_legacy_backcompat`, `test_lm_refine_never_increases_robust_cost`, `test_part1a_coverage_cliff_flip_and_ablation`, `test_pipeline_unified_wiring_bypasses_knob`, `test_pose_floors_unchanged`, `test_ransac_recovers_at_matcher_noise_floor`, `test_ransac_recovers_pose_with_gross_outliers`, `test_stored_object_weights_enrollment_only_and_shrunk`, `test_unified_sum_formula_and_nonstacking`, `test_verify_accepts_correspondences_from_nonref_view`, `test_vsim_bad_dims_fail_loud`, `test_vsim_v1_bit_identical_and_roundtrip`, `test_vsim_v1_fit_and_eval`
- `tests/test_build_l.py`: `test_chain_formation_type_hints_resolve`, `test_condition_confidence_finite_guards`, `test_decide_channel_scales_finite_filter`, `test_fit_channel_weights_default_mean_normalized`, `test_fit_combo_weights_bounded_lbfgsb`, `test_pose_known_diag_out_finite_and_efficient`, `test_query_self_weights_colour_view_guard`, `test_ring_order_cache_keys_link_order`, `test_run_query_single_pass_unified`, `test_unified_skips_coverage_multiply_and_modifiers`, `test_verify3d_planar_z0_recovers_and_depth_disambiguates`, `test_verify3d_rejects_nonfinite_cloud`, `test_verify3d_tilted_arbitrary_plane_recovers`
- `tests/test_build_m.py`: `test_camera_pose_validation`, `test_co3d_loader_dicts_and_gz`, `test_colmap_loader`, `test_end_to_end_synthetic_scene`, `test_filter_candidates_equivalence`, `test_frame_graph_band_and_determinism`, `test_fusion_gated_ranking_direction`, `test_fusion_helper_contract`, `test_hygiene_invariants`, `test_match_pair_pose_known_camera_pose_gate`, `test_normalize_scale_invariance`, `test_orbit_depth_equivalence_and_arbitrary_pose`, `test_resolve_camera_rejects_bad_inputs`, `test_tag_pose_equivalence_bundle3d`
- `tests/test_build_n.py`: `test_binder_module_deleted`, `test_cli_help_shows_build_n_defaults`, `test_cli_nochain_px_thresholds_scale_with_size`, `test_cli_nochain_summary_defaults_and_counters`, `test_co3d_focal_pair_and_principal_point`, `test_co3d_ndarray_R_T_records`, `test_co3d_pytorch3d_convention_exact`, `test_co3d_rejects_bad_focal_length`, `test_co3d_rejects_bad_principal_point`, `test_co3d_scalar_focal_expands_to_pair`, `test_co3d_unknown_convention_rejected`, `test_frame_graph_dot_clause_isolated_at_90deg`, `test_frame_graph_keeps_20_and_35deg_neighbors`, `test_frame_graph_rejects_150deg_flip`, `test_frame_graph_rejects_duplicate_and_keys_every_view`, `test_frame_graph_rejects_opposite_hemisphere_axes`, `test_frame_graph_rejects_roll_only_pair`, `test_lift_edge_obs_asserts_parent_frame`, `test_lift_edge_obs_parent_frame_exact_pins`, `test_member_anchor_three_view_overlapping_place_ids`, `test_structure_temperature_pinned`, `test_verify3d_is_tag_free`
- `tests/test_build_p.py`: `test_fit_view_pose_hint_beyond_30deg`, `test_load_view_resize_contract`, `test_match_pair_region_side_scoping`, `test_mutcap_refine_unit_affine_residual`, `test_mutcap_system_pan_survival`, `test_pipeline_no_correspondence_abstains_not_crashes`, `test_radial_relief_null_on_noise_and_shuffle`, `test_radial_relief_recovers_inverse_depth`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_r.py`: `test_abstention_observable_z_false`, `test_abstention_ortho_relief_exceeds_sigma`, `test_drop_part_observable_exactly_once`, `test_hinge_split_clean`, `test_part_hull_mask_lowers_structure_drift`, `test_residual_table_dense_vs_coarse`, `test_rigid_orbit_zero_false_splits`
- `tests/test_build_s.py`: `test_affine_scale_none_tilted_plane`, `test_drift_uses_anchor_predicted_residuals`, `test_estimator_recovers_twin_depth_order`, `test_fuse_chained_points_drops_sentinel_and_validates`, `test_global_scale_regions_independent`, `test_keyframe_track_id_snapshot`, `test_partgraph_calibrate_permutation_null`, `test_partgraph_dustbin_4_vs_6`, `test_partgraph_legs_vs_spokes`, `test_partgraph_polarity_abstains_isotropic_top`, `test_planar_twin_proper_and_involution`, `test_ptp_per_axis_ortho_scale`, `test_reference_cov_frozen_baseline_and_z_guard`, `test_reinit_clears_all_stage2_state`, `test_require_frame_rejects_stale_despite_consistency`, `test_reslice_child_prunes_and_fallback`, `test_score_uses_child_place_map`, `test_seam_band_margin_classification`, `test_stage3_non_stacking_and_abstention`, `test_stage3_top_unambiguous_only`, `test_verify_staged_recovers_proper_pose`, `test_verify_staged_twin_branch_never_mirror`
- `tests/test_build_t.py`: `test_lk_fb_filter_keeps_tracks_despite_patch_ssd`, `test_repeated_rejection_triggers_reinit`, `test_split_bg_moving_consensus_fallback`, `test_split_bg_static_consensus_preferred`, `test_stage3_scores_never_stack_into_evidence`, `test_track_gray_gain_invariance`, `test_verified_pose_det_positive`, `test_zero_crash_all_abstained_frames`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_v.py`: `test_articulated_hinge_stage3_end_to_end`, `test_causal_pair_selection`, `test_child_live_pose_and_per_part_parallax`, `test_deformgraph_metric_units_pairing`, `test_depth_order_dropped_past_80deg_nonplanar`, `test_enroll_stores_per_pin_covariance`, `test_epipolar_band_scale`, `test_grandchild_routing`, `test_meas_depth_uses_head_pid_vintage`, `test_mixed_baseline_pins_stay_rigid`, `test_perspective_relief_outlier_safe`, `test_phaseb_obs_lock_1to1`, `test_reslice_observable_places_nonempty`, `test_rotation_validation`, `test_score_never_stale_child_map`, `test_stage3_world_frame_unification`, `test_staged_accept_capped_with_outlier_pin`, `test_stale_map_guard_abstains`, `test_synth_map_b_centroid_unbiased`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_build_y.py`: `test_build_inputs_weak_perspective_feed`, `test_drift_abstention_honoured_in_assemble`
- `tests/test_closed_loop_z3.py`: `test_ablate_top_down_ego_only`, `test_internal_video_depth_build`, `test_ref2d_grace_hysteresis`, `test_split_2d_registers_parts_and_stage3`, `test_top_down_decay_within_3_frames`, `test_top_down_suppression_restores_ego`
- `tests/test_commitD_tracked_frames.py`: `test_F15_antipodal_midpoint_perpendicular_slerp`, `test_F15_directed_frame_continuous_in_coherence`, `test_F17_frame_prior_blends_and_provenance_reported`, `test_F17_objectness_excludes_dense_samples_on_cluttered_border`, `test_F24_border_gate_hysteresis_band`, `test_drift_cap_stales_teleporting_tracks`
- `tests/test_commitF_calibration.py`: `test_F_scale_table_invariants`, `test_F_scales_refit_values`, `test_F_temperatures_refit_values`, `test_F_uniform_view_emits_zero_step_edges`
- `tests/test_dorsal_seam_cut.py`: `test_hinge_link_overrides_seam_cut_for_that_pair_only`, `test_legacy_none_parity`, `test_seam_cut_stops_blind_merge_and_tags_provenance`, `test_seam_cut_validation`, `test_seam_keep_vote_cannot_create_or_remove_links`, `test_singleton_fragment_preserved_only_when_opted_in`, `test_spatial_singleton_fragment_tagged_under_preserve`
- `tests/test_extended_representations.py`: `test_append_only_old_slots_bit_identical`, `test_boundary_extended_coverage_abstention`, `test_boundary_extended_gabor_tied_to_support`, `test_boundary_extended_log_ratio_scale_invariant`, `test_boundary_extended_valid_col_gates_chroma_slots`, `test_boundary_log_ratio_matched_logopp_units`, `test_chroma_only_vs_lum_only_edge`, `test_chroma_share_material_vs_shadow`, `test_colour_axial_triple_fires_zero_gabor`, `test_colour_centre_surround_gated_by_valid_col`, `test_colour_dab_is_vector_norm_hue_rotation_counts`, `test_colour_edge_sided_contrast_slot60`, `test_colour_slot60_isoluminant_edge_fires`, `test_colour_slot60_lab_fallback_scaled`, `test_curvature_circle_vs_straight_edge`, `test_extended_slot_scale_floors`, `test_gabor_wavelengths_scale_below_r10`, `test_pooled_chroma_orientation_gates_invalid_sites`, `test_structure_annulus_valid_fraction_through_readouts_for`, `test_structure_extended_annulus_valid_fraction_counts_valid`, `test_structure_extended_histograms_sum_to_one`, `test_structure_extended_ring_landmark_floor`, `test_structure_extended_valid_col_gates_chroma_hists`, `test_structure_lum_hist_gates_by_valid`, `test_texture_phase_stripes_vs_ramp`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m37_mission.py`: `test_b7b_colour_activity_sees_an_isoluminant_edge`, `test_d6_no_shipped_module_imports_the_harness`
- `tests/test_m49_schema.py`: `test_every_registered_class_is_reachable_through_the_single_entry_point`, `test_no_new_drift_appears`, `test_place_pool_is_coherent`, `test_the_range_relation_is_information_not_drift`, `test_the_schema_is_derived_from_the_tables_for_every_class`
- `tests/test_m57_endstop_strength.py`: `test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin`, `test_the_strength_the_lens_reports_is_continuous`, `test_two_sharpnesses_give_different_endstopped_signatures`
- `tests/test_m57_polarity_split.py`: `test_the_on_and_off_halves_are_separated_and_reach_the_class`, `test_the_reading_is_taken_at_the_subpixel_position`, `test_the_two_sides_of_a_stripe_have_opposite_polarity`
- `tests/test_m57_scale_invariance.py`: `test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size`, `test_the_endstopped_flank_length_scales_with_the_frame`, `test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size`
- `tests/test_m57_surface_hue.py`: `test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues`, `test_the_flank_reports_its_own_hue_and_the_hue_step`, `test_the_surface_hue_population_follows_the_measured_hue`
- `tests/test_m57_texture_colour_roles.py`: `test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role`, `test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role`, `test_the_two_roles_carry_their_own_class_and_unit_table`
- `tests/test_m60_part2b_orientation_family.py`: `test_a_lens_that_runs_and_emits_nothing_is_not_silently_healthy`, `test_a_segment_detection_yields_a_representative`, `test_representatives_are_one_per_anchor_and_prefer_the_polarised_family`, `test_segment_admission_is_not_a_blanket_acceptance`, `test_the_orientation_family_admits_every_class_the_lens_emits`, `test_the_ran_empty_record_names_the_kind_and_the_input_counts`
- `tests/test_m60c_c3_edges.py`: `test_a_bearing_is_axial_and_bounded`, `test_the_bearing_is_measured_in_the_source_tangent_frame`, `test_the_successor_switch_ships_on`
- `tests/test_m62_views.py`: `test_k_at_least_six`, `test_no_single_view_over_40_percent`, `test_pool_has_at_least_six_distinct_views`, `test_stratification_is_deterministic`, `test_stratification_uses_per_object_ranking`
- `tests/test_m63_d14_elongation_arm.py`: `test_unmeasured_elongation_preserves_peak_with_absent_slot`
- `tests/test_m63_p0_chroma_wiring.py`: `test_chroma_credit_combined_with_luminance`
- `tests/test_m64_phase2_2_chroma_polarity.py`: `test_polarity_uses_rich_summary_before_field`
- `tests/test_m64c_c5_mask_isolation.py`: `test_no_production_module_reads_masks`
- `tests/test_m70_audit_fixes.py`: `test_aniso_params_rejects_bool_components`, `test_batch3_bag_channel_weights`, `test_batch3_boundary_upgrades`, `test_batch3_build_place_map_hooks`, `test_batch3_continuity_and_correspondence_hooks`, `test_batch3_continuity_knn_and_missing_edges`, `test_batch3_retrieval_and_pooling`, `test_border_ownership_edge_emits_opposite_signs_only`, `test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance`, `test_dense_field_cache_invalidates_same_path_rewrite`, `test_depth_frame_roundtrip_and_mixed_frame_rejection`, `test_epipolar_band_width_scales_to_map_b_pixels`, `test_estimate_orthographic_pose_tilted_planar_regression`, `test_estimate_orthographic_pose_vertical_plane_regression`, `test_extra_agreement_dtheta_wrap_and_signed_border_own`, `test_extract_motifs_frame_aligned_bearings`, `test_fit_evidence_drops_nonfinite_rows`, `test_item2_hungarian_c_out_validation_and_no_drop`, `test_item2_rel_holdout_guard`, `test_item4_continuity_knn_duplicate_anchors_zero_self_loops`, `test_item6_surface_lum_only_dark_background_guard`, `test_modulation_rejects_nonfinite_confidence`, `test_parallax_parallel_flow_admits_near_zero_negative_rho`, `test_place_bool_and_observable_depth_contract`, `test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts`, `test_place_channel_scores_and_discrimination_run`, `test_refine_stable_ties_and_edge_denominators`, `test_reliability_rejects_nonfinite_auc`, `test_reliability_requires_every_channel`, `test_score_colour_query_weights_sliced_to_features`, `test_score_zero_agreement_edge_counts_evaluated`, `test_structure_mirror_sector_reflection_mapping`, `test_veto_weights_preserve_mean_and_all_veto_abstains`
- `tests/test_m70_continuity.py`: `test_kind_vocabularies_are_pairwise_disjoint`
- `tests/test_m70_frontend_isolation.py`: `test_constancy_is_stored_and_used_by_colour_edges`, `test_dense_cache_keys_only_dense_settings`, `test_dense_frontend_uses_linear_opponents_and_reflected_borders`, `test_grey_world_keeps_linear_channel_ratios_at_highlights`, `test_image_to_segregated_structural_match_in_clean_process`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_m70_pack1.py`: `test_abstentions`, `test_affine_report_roundtrip_edge`, `test_affine_shear`, `test_affine_twist`, `test_bundle`, `test_capped_weights`, `test_contours`, `test_contracts`, `test_depths`, `test_distinct_objects`, `test_dorsal_fixes`, `test_ior_firewall_and_local_geometry`, `test_knob`, `test_projection`, `test_proposals_and_fallback`, `test_small_gallery`, `test_socket`, `test_stage1_metric`
- `tests/test_m70_pack1_upgrades.py`: `test_conf_bit_identical_under_recomputed_readout_weights`, `test_conf_independent_of_edge_weight_mode`, `test_conf_neutral_without_edges`, `test_lift_sets_observable_z_only_when_measured`, `test_match_pair_conf_geometry_is_readout_independent_on_fixed_correspondence`, `test_match_pair_exports_raw_affine_and_uniqueness_margin`, `test_match_pair_rejects_bad_rel_knob_values`, `test_orbit_depth_alignment_scale_is_informational_only`, `test_orbit_depth_planar_foreshortening_adds_no_false_error`, `test_orbit_depth_rigidity_drift_widens_sigma_z`, `test_orbit_depth_sigma_z_uses_hypot_over_s_not_s_squared`, `test_place_observable_z_default_and_backward_roundtrip`, `test_query_weights_same_scheme_reliabilities_accepted`, `test_query_weights_uniform_reliability_isolates_spread`, `test_query_weights_veto_below_chance_is_experimental`, `test_relational_term_default_uses_full_pair_set`, `test_relational_term_pools_mean_trimmed_median`, `test_relational_term_use_warp_toggle`, `test_struct_floor_toggle`
- `tests/test_m70_placemap.py`: `test_bilinear_sample_is_exact_on_ramps_and_constants`, `test_border_illuminant_mask_excludes_saturated_dark`, `test_chroma_and_fold_slots_are_circularly_encoded`, `test_constancy_unified_m70_v3_clipped_border_robust`, `test_coverage_and_count_variation_math`, `test_directed_frame_is_radial_and_never_mod_pi`, `test_directed_frame_prefers_coherent_polarity_near_the_centroid`, `test_object_frame_is_median_based_and_robust`, `test_polar_offsets_are_rings_by_sectors_in_the_directed_frame`, `test_readout_dims_and_scales_are_pinned`, `test_rgb_to_lab_known_values`
- `tests/test_m70_retrieval.py`: `test_divisive_normalize_is_order_preserving_and_cohort_relative`, `test_pre_gate_ranks_the_true_candidate_first`, `test_soft_pool_is_a_smooth_max_not_a_linear_graph_average`
- `tests/test_m70_stress_clutter.py`: `test_bundle_fixed_summary_and_frames`, `test_bundle_freshness_and_views`, `test_centroid_shift_miss_rate`, `test_common_fate_socket_cases`, `test_diagnostics_affine_differential`, `test_diagnostics_pre_gate_differential`, `test_extreme_aspect_ratio`, `test_heavy_clutter_centroid`, `test_illumination_gradient_and_occlusion`, `test_ior_distractor_loop_and_firewall`, `test_knob_adversarial_and_stack_guard`, `test_metrics_summary`, `test_outlier_depth_sensitivity_and_guard`, `test_query_cohort_scaling`, `test_query_view_imbalance_and_extremes`, `test_query_weight_fuzz_1000`, `test_robustness_determinism_and_speed`, `test_salience_targeted_fixes`, `test_speckle_does_not_steal_slots`
- `tests/test_m70_v2_synthetic.py`: `test_border_ownership_opposite_detections_cancel_to_zero`, `test_channel_similarity_and_modulation_are_bounded_and_monotone`, `test_coarse_gate_region_restricts_query_places`, `test_coarse_gate_ties_are_deterministic`, `test_continuity_emit_mode_validates_and_hard_is_default`, `test_edge_similarity_weights_and_co_present_signal`, `test_edge_terms_are_real_four_component_dict_not_composite_label`, `test_every_m70_module_is_covered_by_the_code_digest`, `test_explicit_vsim_mode_overrides_learned_static_profile_mode`, `test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object`, `test_fit_edge_parameters_prefers_discriminative_term`, `test_fit_edge_parameters_zero_signal_and_low_support_uniform`, `test_fovea_region_isolates_frame_scale_and_summary`, `test_geometry_only_edge_weights_and_co_presence_are_selectable`, `test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts`, `test_independent_per_channel_vote_unaffected_by_vetoing_channels`, `test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic`, `test_missing_edge_rows_do_not_poison_geometric_edge_terms`, `test_per_channel_voting_converges_to_one_shared_alignment`, `test_readouts_for_rejects_mismatched_nodes_and_dense_pts`, `test_refine_rollback_keeps_pairs_and_affine_in_sync`, `test_robust_affine_downweights_outliers_and_bounds_reject`, `test_signed_border_ownership_flips_with_figure_side`, `test_soft_edge_kind_compat_and_modes`, `test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact`, `test_variable_similarity_is_bounded_and_shrinks_toward_uniform`, `test_variable_similarity_low_support_and_zero_signal_return_uniform`, `test_vote_conflict_metric_behaves_sensibly`, `test_vsim_outputs_exposed_separately_and_raw_node_untouched`
- `tests/test_m70_wiring_smoke.py`: `test_adapter_foveated_center_and_channel_mask`, `test_dorsal_geometry_edge_schema_matches_repo`, `test_pack1_end_to_end_smoke`
- `tests/test_new_cues.py`: `test_build_2d`, `test_common_fate_pause_holds`, `test_ego_gate_unblocks_parallax_map_build`, `test_ego_regimes`, `test_form_cues_segregated`, `test_fusion_conflict_and_ablation`, `test_looming`, `test_occlusion_and_accretion`, `test_ordinal_pairs_populated_and_ablated`, `test_parallax_order_and_yaw_ambiguity`, `test_ref2d_refresh_on_overlap_drop`, `test_rigidity_2d`, `test_track_mask_and_split`
- `tests/test_p6ext.py`: `test_ego_static`, `test_lifecycle_and_liveness`, `test_polarity_separates_legs_from_spokes`, `test_pose_fit_recovers_rotation`, `test_rigid_vs_hinge`, `test_sparse_deformation_follows_translation`, `test_stage0b_recovers_known_slope`, `test_static_camera_moving_lid_reaches_l5`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_postH_fixup.py`: `test_adjacency_scale_relative_threshold`, `test_boundary_reserves_contours_not_termination`, `test_cocircular_chord_guard_rejects_parallel_tangents`, `test_cocircular_mutual_arc_with_cues_present`, `test_cocircular_sameside_arc_needs_curvature_corroboration`, `test_flat_solid_colour_step_fires_flat_noise_silent`, `test_pipeline_containment_candidates_below_045`, `test_pipeline_solid_flat_colour_halves_step`, `test_reserve_loop_respects_used_neighbours`, `test_structure_enclosure_below_045_emits_containment`, `test_structure_typed_reserves_skip_used_neighbour`
- `tests/test_remediationF25_F28.py`: `test_colour_step_floor_is_documented_minimum`, `test_containment_requires_actual_enclosure`, `test_contour_recall_preserved_on_chart_and_cat1`, `test_corner_junction_cues_survive_selection_on_chart`, `test_flat_grey_noise_emits_zero_edges`, `test_geometric_pair_also_emits_corner_and_junction_cues`, `test_long_range_tag_only_on_genuinely_far_pairs`, `test_mirror_axis_abstains_on_circular_cloud`, `test_pooled_tensor_absolute_energy_floor`, `test_surface_local_cap_mirrors_colour`, `test_unique_neighbour_selection_and_reserves`
- `tests/test_remediationR3_validity_flags.py`: `test_f10_dorsal_occlusion_reads_readout_slots`, `test_f10_inspect_flags_from_readout_slots`, `test_f20_coarse_chroma_masked`, `test_f20_shade_gradient_abstains_deep_invalid`, `test_f6_border_inlier_abstains_without_valid_pixels`, `test_f6_figure_weight_map_valid_only_border`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_stage6_fixes.py`: `test_apply_arm_d_fallback_on_fitted_scale`, `test_boot_universe_is_union_of_arms`, `test_build_constellations_dedupes_records`, `test_constellation_llr_any_missing_vertex_abstains`, `test_d_blend_never_negative_tight_atoms`, `test_fit_arm_d_ignores_uncovered_rows`, `test_gather_entries_ident_or_across_records`, `test_linking_rejected_proposal_leaves_no_trace`, `test_provisional_few_strong_falls_to_motion_last_resort`, `test_provisional_strong_subset_replaces_motion_set`, `test_rank_cost_penalty_clipped_at_documented_ratio`, `test_summary_excludes_categorical_defining_sig`
- `tests/test_stageE_contracts.py`: `test_e1_rank_cost_orders_by_gaussian_nll_not_proximity`, `test_e2_kernel_distance_bounded`, `test_e2_sigma_band_and_logdet_band`
- `tests/test_tracking_identity_commit2.py`: `test_bg_identity_kd_fallback_degrades_with_drift`, `test_bg_identity_persistent_ids_exact`, `test_lktracks_cap_raised_to_enrollment`, `test_runner_bg_ids_contract_and_glue`
- `tests/test_tracking_view_stale_wipe.py`: `test_explicit_keep_ids_still_wins`, `test_stale_prune_keeps_new_nodes_dataclass_graph`, `test_stale_prune_keeps_new_nodes_namespace_graph`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z4_flags.py`: `test_cf_smoothing_pulls_isolated_mover`, `test_local_ordinal_locality_gate`, `test_motion_gate_off_is_legacy_passthrough`, `test_motion_gate_region_and_disjoint_rejection`, `test_ref2d_population_admits_new_tracks_without_refresh`, `test_ref2d_population_retires_stale_tracks`, `test_robust_fg_keep_dominant_cluster`, `test_robust_fg_keep_small_or_connected`, `test_z4_flags_default_off`, `test_z4_flags_opt_in`
- `tests/test_z5_fixes.py`: `test_amodal_swallowed_legacy_fires_additive`, `test_bilateral_typed_suppresses_part_offset`, `test_colour_local_threshold_emits_steps`, `test_colour_local_threshold_uniform_view_stays_silent`, `test_colour_step_mode_validated`, `test_containment_typed_suppresses_part_offset`, `test_coverage_fill_reaches_low_texture_region`, `test_mem_coast_holds_when_memory_matches`, `test_mem_coast_relaxes_on_false_lock`, `test_mem_occlusion_relaxes_and_empty_abstains`, `test_mem_off_and_no_ref_abstain`, `test_mem_proposal_rejected_on_false_lock`, `test_mem_small_object_synthetic`, `test_structure_selection_reserves_typed_kinds`, `test_support_radius_pin_honored_and_validated`, `test_z5_flag_removed`
- `tests/test_z6_attention.py`: `test_common_fate_border_outlier_cluster_split`, `test_config_carries_all_thresholds`, `test_false_lock_rejection_margin_and_antipoison`, `test_noncat_synthetic_object`, `test_occlusion_and_departure_honest`, `test_pause_hold_multicue_with_one_cue_abstention`, `test_pose_keyframe_admitted_then_holds`, `test_runner_memory_expansion_widens_seed_region`, `test_single_cue_corruption_cannot_flip_decision`
- `tests/test_z7a_consensus.py`: `test_consensus_bitwise_deterministic`, `test_eval_script_pins_cv2_single_thread`, `test_flat_frame_is_honest_zero`, `test_greyscale_abstains_on_colour`, `test_interior_reflectance_stripe_preserved_in_B`, `test_isoluminant_colour_only_preserved`, `test_motion_only_observable_and_honest_abstention`, `test_multi_cue_stronger_than_single_cue`, `test_shadow_not_upgraded_at_centreline`, `test_texture_only_at_matched_mean_and_hue`, `test_typed_errors_only`, `test_unscorable_anchor_weak_keyframe_abstains_not_relaxes`, `test_unseen_object_typed_ring_empty_interior`
- `tests/test_z7c_reconcile.py`: `test_abstain_band_borderline_z7c`, `test_act_col_brown_on_blue_and_isoluminant`, `test_depth_order_near_is_not_figure`, `test_interior_field_dense_act_col_barrier`, `test_moving_head_still_torso_united_stripe_in_f_not_b`, `test_noncat_object_and_empty_scene_abstention`, `test_parallax_unobservable_and_invalid_inputs_abstain`, `test_shadow_hue_change_fails_part1`, `test_shadow_pure_cast_shadow_passes_both_parts`, `test_shadow_specular_highlight_and_flat`, `test_shadow_textured_dark_material_fails_part2`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z8a1_fixes.py`: `test_z8a1_1_gyro_witness_recovers_correct_edges`, `test_z8a1_1_parallel_flow_abstains_without_gyro_witness`, `test_z8a1_1_translate_plus_yaw_centred_near_never_inverts`, `test_z8a1_2_common_fate_not_gated_on_drift_valid`, `test_z8a1_3_place_matching_uses_cur_xy`, `test_z8a1_4_visibility_nan_clamps_zero_and_stays_finite`, `test_z8a1_4_visibility_never_reduces_positive_llr`, `test_z8a1_6_border_app_absent_without_modes`, `test_z8a1_6_border_app_abstains_subject_fills_frame`, `test_z8a1_6_border_app_applies_at_plurality_share`, `test_z8a1_6_border_app_fallback_keeps_all_matching_subject`, `test_z8a1_6_border_app_rejects_dominant_border_seeds`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8b_phase2a.py`: `test_l2b_moving_disk_sealed_same_appearance`, `test_l2b_moving_tail_same_fur_not_sliced`, `test_l4_cast_shadow_allowance_crosses_when_lstd_ablated`, `test_l4_neutral_and_material_steps_stay_sealed`, `test_l4_smooth_ramp_walks_with_widened_drift`, `test_l5a_ramp_and_step_own_side_not_vetoed`, `test_l6a_ridge_flag_augments_without_flooding`, `test_l8_stays_unwired_after_flood_measurement`, `test_raw_specialist_maps_unmodified_by_build_figure`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint1.py`: `test_f11_abstained_colour_rows_do_not_inflate_richness`, `test_f11_all_abstained_colour_term_zero`, `test_f14_cf_weights_keyed_by_track_id_bounded`, `test_f1_collision_nearest_wins_loser_unassigned`, `test_f1_far_tracks_never_claim_cat_places`, `test_f2_no_live_ids_legacy_update_only`, `test_f2_prune_floored_at_place_min`, `test_f2_replenished_added_dead_pruned`, `test_f4_hold_still_expands`, `test_f4_veto_relax_abstain_never_expand`, `test_f7_2d_only_valid_map_is_liveness`, `test_f7_reinit_clears_session_state`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
- `tests/test_z95_checkpoint4.py`: `test_f15_winsorize_bounds_gross_outliers`, `test_f15_winsorize_preserves_hinge_power`, `test_founding_cohort_restriction`, `test_stage2_enroll_records_epoch`, `test_stage2_test_part_uses_founding_cohort_and_sigma_floor`
- `tests/test_z95_phaseA_cohort.py`: `test_founding_cohort_fold_cap`, `test_founding_cohort_numeric_epoch_order`, `test_full_coverage_cohort_not_extended`, `test_one_sided_founding_cohort_expands_for_coverage`
- `tests/test_z95_phaseA_rigidity.py`: `test_articulated_subset_still_non_rigid`, `test_epoch_tiebreak_numeric_not_lexicographic`, `test_epoch_tiebreak_numeric_strings`, `test_moderate_hinge_still_non_rigid`, `test_outlier_exclusion_shrinks_n_keep`, `test_two_gross_outliers_keep_rigid_at_calibrated_noise`
- `tests/test_z95_phaseA_sigma.py`: `test_reference_cov_uses_frozen_floor_not_live_sigma`, `test_sigma_floor_constant_value`
- `tests/test_z9_phase2.py`: `test_ambiguous_split_abstains_empty_fg`, `test_featureless_border_refuses_promotion_new_module`, `test_reexport_identity`, `test_shaken_camera_twelve_still_points_dominant_wins`, `test_still_camera_keeps_strict_witnesses`, `test_z95_age1_pan_tracks_classified_bg_under_dominant`, `test_z95_age1_static_tracks_classified_bg`, `test_z95_ambiguous_abstains_empty_bg_contract`, `test_z95_fourteen_still_hundred_pan_dominant_bg`
