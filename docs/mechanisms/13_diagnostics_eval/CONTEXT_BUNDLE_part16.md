### `p6ext/runner.py:606-649` — def `build_tracked_map`

```python
def build_tracked_map(prev_graph: Any, image: np.ndarray,
                      positions: Mapping[Any, Sequence[float]], *,
                      view_id: str, object_id: str,
                      descriptor_version: str = "v1",  # [Part 3] was "v2"
                      prev_geoms: Optional[Mapping[str, Any]] = None,
                      region: Optional[Sequence[float]] = None,
                      support_radius: Optional[float] = None,
                      live_ids: Any = None,
                      coverage_fill: bool = True,  # [Part 4] sole path
                      interior_map: Optional[np.ndarray] = None,
                      ego_sim: Any = None,
                      ) -> Tuple[Optional[PlaceMap], Optional[Dict[str, Any]], bool]:
    """Tracked L1 refresh. Returns (pm, geoms, geoms_reused).

    On the insufficient-candidates `ValueError` from
    `build_place_map` (zero-Gabor population too small) returns
    ``(None, prev_geoms, False)`` — an honest abstention the caller
    must fall back from (e.g. a full `build_place_map`/`load_view`),
    never a fabricated map.
    """
    view_input = tracked_view_input(prev_graph, image, positions,
                                    live_ids=live_ids,
                                    support_radius=support_radius,
                                    ego_sim=ego_sim)
    try:
        #: [Part 3] fg_mask/gate_candidates_by_fg_mask were v2-only
        #: placemap params, deleted with v2; candidate isolation is
        #: now the tracked graph's job (tracked_view_input keep_ids).
        pm = build_place_map(
            "unused", view_id=view_id, object_id=object_id,
            descriptor_version=descriptor_version,
            view_input=view_input,
            region=region, support_radius=support_radius,
            coverage_fill=bool(coverage_fill),
            interior_map=interior_map)
    except ValueError:
        return None, (dict(prev_geoms) if prev_geoms else None), False
    if _geoms_reusable(prev_geoms, pm):
        return pm, dict(prev_geoms), True
    #: [Part 4] typed STRUCTURE / additive-first / local colour step
    #: are the sole path in continuity (opt-in params deleted).
    geoms = build_channel_geometries(pm, "unused",
                                     view_fields=view_input.fields)
    return pm, geoms, False
```

### `perception/filters.py:208-241` — def `linear_grey`

```python
def linear_grey(rgb: np.ndarray) -> np.ndarray:
    """sRGB (uint8, or float in [0, 1] / [0, 255]) -> BT.709 luminance on linear light.

    Used by opponent channels, keypoint detection and gradient geometry.
    A
    single-channel input is decoded as if R = G = B (a grey pixel), so the function is total.
    """
    a = np.asarray(rgb)
    if a.dtype == np.uint8 or np.issubdtype(a.dtype, np.integer):
        a = a.astype(np.float64) / 255.0
    else:
        a = a.astype(np.float64)
        if a.size and float(np.max(a)) > 1.5:
            a = a / 255.0
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 3:
        if a.shape[-1] >= 3:
            lin = srgb_to_linear(a[..., :3])
            y = (lin[..., 0] * BT709_Y[0] + lin[..., 1] * BT709_Y[1]
                 + lin[..., 2] * BT709_Y[2])
            #: [M39B / item 6c] ONE SWITCH, ONE OTHER GREY, AND IT IS NOT RUN UNTIL THE READ.
            #: `linear_grey` is the single definition every caller shares; `GREY_FORM` names the
            #: transfer applied to the luminance, and it defaults to "linear" -- the shipped
            #: reading.  "lstar" is the perceptual (CIE L*, on the 0..1 scale) reading, declared
            #: here so arm D of the read is one flag and not a second copy of this function.
            #: Nothing runs it before step 7: the pinned scores are measured under "linear".
            import parameters as _P
            if str(getattr(_P, "GREY_FORM", "linear")).lower() in ("lstar", "l*"):
                y = np.where(y > 216.0 / 24389.0,
                             116.0 * np.cbrt(y) - 16.0,
                             y * 24389.0 / 27.0) / 100.0
            return np.asarray(y, dtype=np.float32)
        a = a[..., 0]
    return srgb_to_linear(a).astype(np.float32)
```

## Pin tests (index only — bodies live in tests/)

- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_atoms_part2_5b.py`: `test_endpoint_cache_equivalence`, `test_full_mode_hygiene_fail_closed`, `test_full_mode_report_structure`, `test_variant_transforms_monotone_and_bounded`
- `tests/test_build_atoms_fit_smoke.py`: `test_build_atoms_fit_two_clip_smoke`, `test_make_negatives_restored_assignment`
- `tests/test_build_b3_wiring_eval.py`: `test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts`, `test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline`, `test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills`, `test_eth80_builder_split_and_view_cache`
- `tests/test_build_c1_real_stability.py`: `test_graph_flags_reads_junction_sidecar_within_support`, `test_real_128_place_stability_and_scale_normalized_drift`, `test_real_scene_t_and_vertex_junction_signals`, `test_vertex_detector_emits_y_l_and_arrow_subtypes`
- `tests/test_build_d_matching.py`: `test_evaluation_reports_abstentions_without_inventing_scores`, `test_motifs_require_the_correct_shared_pair`, `test_proposals_trim_one_channel_without_changing_evidence`
- `tests/test_build_e0_evaluation.py`: `test_auc_and_means_omit_abstentions_and_give_ties_half_credit`, `test_expanded_eth80_excludes_maps_and_freezes_fit`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_f_channel_independence.py`: `test_active_channels_gates_proposals_and_feature`, `test_build_place_map_v1_dims_and_gates`, `test_channel_independence_for_readouts_edges_and_repetition`, `test_collapsed_channel_does_not_collapse_default_proposals`, `test_colour_constancy_is_clutter_gated`, `test_descriptor_no_nan_on_flat_empty_and_tiny_patches`, `test_isoluminant_colour_stripes_do_not_change_non_colour_readouts`, `test_linear_fusion_keeps_dissenting_channel`, `test_match_pair_smoke_v1`, `test_retrieval_and_bag_work_for_v1`, `test_struct_floor_does_not_damp_other_channels_by_default`
- `tests/test_build_i.py`: `test_bag_score_anchor_permutation_purity`, `test_canonical_frame_fusion_no_mixed_frames_overlap_inflation`, `test_chained_covariance_rotation_and_offdiagonals`, `test_depth_sign_resolved_by_depth_order_not_point_count`, `test_image_level_patch_permutation_bag_high_3d_rejects`, `test_orthographic_pose_det_plus_one_and_floors`, `test_place_bundle3d_separate_slots_and_summary`, `test_pose_known_llr_profile_no_out_of_band_leak`, `test_query_weights_agreement_scaled_all_collapse_abstains`, `test_query_weights_agreement_scaled_suppresses_babbling_channel`, `test_rigidity_split_hinged_two_part_splits`, `test_rigidity_split_rigid_object_no_split`, `test_verifier_rejects_descriptor_scrambled_correspondences`, `test_visibility_conditioned_dustbin_both_modes`
- `tests/test_build_j.py`: `test_channel_llr_curves_fit_dead_channel_flat`, `test_cloud_depth_order_edges_live_and_pose_transported`, `test_combo_weights_do_not_double_count_correlated_duplicate`, `test_condition_confidence_signed_llr_suppression`, `test_decide_channel_scales_all_channels_and_guard`, `test_llr_profile_roundtrip_and_legacy_backcompat`, `test_lm_refine_never_increases_robust_cost`, `test_part1a_coverage_cliff_flip_and_ablation`, `test_pipeline_unified_wiring_bypasses_knob`, `test_pose_floors_unchanged`, `test_ransac_recovers_at_matcher_noise_floor`, `test_ransac_recovers_pose_with_gross_outliers`, `test_stored_object_weights_enrollment_only_and_shrunk`, `test_unified_sum_formula_and_nonstacking`, `test_verify_accepts_correspondences_from_nonref_view`, `test_vsim_bad_dims_fail_loud`, `test_vsim_v1_bit_identical_and_roundtrip`, `test_vsim_v1_fit_and_eval`
- `tests/test_build_k.py`: `test_l3_mean_one_normalization_and_differentiation`, `test_l3_saturation_guard_and_counts_audit`, `test_l4_nonstacking_invariant_k3_modes`, `test_l4_reliability_only_and_smoothed_agreement`, `test_multiview_pool_parity_constants`, `test_smoothed_llr_monotone_bounded_and_ramped`, `test_smoothed_llr_zero_signal_neutral_and_legacy_default`
- `tests/test_build_m.py`: `test_camera_pose_validation`, `test_co3d_loader_dicts_and_gz`, `test_colmap_loader`, `test_end_to_end_synthetic_scene`, `test_filter_candidates_equivalence`, `test_frame_graph_band_and_determinism`, `test_fusion_gated_ranking_direction`, `test_fusion_helper_contract`, `test_hygiene_invariants`, `test_match_pair_pose_known_camera_pose_gate`, `test_normalize_scale_invariance`, `test_orbit_depth_equivalence_and_arbitrary_pose`, `test_resolve_camera_rejects_bad_inputs`, `test_tag_pose_equivalence_bundle3d`
- `tests/test_build_n.py`: `test_binder_module_deleted`, `test_cli_help_shows_build_n_defaults`, `test_cli_nochain_px_thresholds_scale_with_size`, `test_cli_nochain_summary_defaults_and_counters`, `test_co3d_focal_pair_and_principal_point`, `test_co3d_ndarray_R_T_records`, `test_co3d_pytorch3d_convention_exact`, `test_co3d_rejects_bad_focal_length`, `test_co3d_rejects_bad_principal_point`, `test_co3d_scalar_focal_expands_to_pair`, `test_co3d_unknown_convention_rejected`, `test_frame_graph_dot_clause_isolated_at_90deg`, `test_frame_graph_keeps_20_and_35deg_neighbors`, `test_frame_graph_rejects_150deg_flip`, `test_frame_graph_rejects_duplicate_and_keys_every_view`, `test_frame_graph_rejects_opposite_hemisphere_axes`, `test_frame_graph_rejects_roll_only_pair`, `test_lift_edge_obs_asserts_parent_frame`, `test_lift_edge_obs_parent_frame_exact_pins`, `test_member_anchor_three_view_overlapping_place_ids`, `test_structure_temperature_pinned`, `test_verify3d_is_tag_free`
- `tests/test_build_o.py`: `test_adapter_fit_view_pose_rotated_target`, `test_adapter_load_places_wires_geoms`, `test_chromatic_edge_opponent_signal_present`, `test_cohort_matrix_none_becomes_nan_rows_kept`, `test_colmap_txt_comments_blanks_nonmonotonic`, `test_colmap_txt_malformed_raises`, `test_fuse_chained_points_fallbacks`, `test_fuse_chained_points_information_form`, `test_mutual_feat_displacement_cap_rejects_far_identical`, `test_near_coherence_windowed_luminance`, `test_pooled_tensor_not_gated_by_flat_anchor_pixel`, `test_region_degenerate_fallback_keeps_matching_alive`, `test_region_mask_keeps_all_pairs_inside_disk`, `test_shading_continuity_abstains_on_zero_coherence`, `test_surface_edges_never_abstain`, `test_surface_step_floors_pinned_v1_only`, `test_tanh_enrollment_bounds_ordering_mean_one`, `test_tanh_enrollment_extreme_negative_gap_floored`, `test_verify3d_affine_tilt_candidates`, `test_verify3d_correct_and_empty_edges_never_reject`, `test_verify3d_gross_depth_inversion_rejected`, `test_view_precompute_surface_maps_masked_at_clipped_pixels`
- `tests/test_build_p.py`: `test_fit_view_pose_hint_beyond_30deg`, `test_load_view_resize_contract`, `test_match_pair_region_side_scoping`, `test_mutcap_refine_unit_affine_residual`, `test_mutcap_system_pan_survival`, `test_pipeline_no_correspondence_abstains_not_crashes`, `test_radial_relief_null_on_noise_and_shuffle`, `test_radial_relief_recovers_inverse_depth`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_t.py`: `test_lk_fb_filter_keeps_tracks_despite_patch_ssd`, `test_repeated_rejection_triggers_reinit`, `test_split_bg_moving_consensus_fallback`, `test_split_bg_static_consensus_preferred`, `test_stage3_scores_never_stack_into_evidence`, `test_track_gray_gain_invariance`, `test_verified_pose_det_positive`, `test_zero_crash_all_abstained_frames`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_v.py`: `test_articulated_hinge_stage3_end_to_end`, `test_causal_pair_selection`, `test_child_live_pose_and_per_part_parallax`, `test_deformgraph_metric_units_pairing`, `test_depth_order_dropped_past_80deg_nonplanar`, `test_enroll_stores_per_pin_covariance`, `test_epipolar_band_scale`, `test_grandchild_routing`, `test_meas_depth_uses_head_pid_vintage`, `test_mixed_baseline_pins_stay_rigid`, `test_perspective_relief_outlier_safe`, `test_phaseb_obs_lock_1to1`, `test_reslice_observable_places_nonempty`, `test_rotation_validation`, `test_score_never_stale_child_map`, `test_stage3_world_frame_unification`, `test_staged_accept_capped_with_outlier_pin`, `test_stale_map_guard_abstains`, `test_synth_map_b_centroid_unbiased`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_m42_node_rule.py`: `test_the_rule_charges_the_candidate_through_its_weak_side`
- `tests/test_m70_pack1.py`: `test_abstentions`, `test_affine_report_roundtrip_edge`, `test_affine_shear`, `test_affine_twist`, `test_bundle`, `test_capped_weights`, `test_contours`, `test_contracts`, `test_depths`, `test_distinct_objects`, `test_dorsal_fixes`, `test_ior_firewall_and_local_geometry`, `test_knob`, `test_projection`, `test_proposals_and_fallback`, `test_small_gallery`, `test_socket`, `test_stage1_metric`
- `tests/test_m70_stress_clutter.py`: `test_bundle_fixed_summary_and_frames`, `test_bundle_freshness_and_views`, `test_centroid_shift_miss_rate`, `test_common_fate_socket_cases`, `test_diagnostics_affine_differential`, `test_diagnostics_pre_gate_differential`, `test_extreme_aspect_ratio`, `test_heavy_clutter_centroid`, `test_illumination_gradient_and_occlusion`, `test_ior_distractor_loop_and_firewall`, `test_knob_adversarial_and_stack_guard`, `test_metrics_summary`, `test_outlier_depth_sensitivity_and_guard`, `test_query_cohort_scaling`, `test_query_view_imbalance_and_extremes`, `test_query_weight_fuzz_1000`, `test_robustness_determinism_and_speed`, `test_salience_targeted_fixes`, `test_speckle_does_not_steal_slots`
- `tests/test_m70_v23_synthetic.py`: `test_block_a_fitted_scale_literals_survive_floor_application`, `test_block_d_displaced_counterpart_found_by_union_best_not_local`, `test_block_d_match_pair_exposes_assignment_diagnostics`, `test_block_e_coverage_aware_stats_and_relational_without_edges`, `test_block_f_adjacent_pose_bins_agree_and_disjoint_conflict`, `test_block_f_unpruned_proposals_reach_per_channel_diagnostic`
- `tests/test_m70_v2_v22_synthetic.py`: `test_bilateral_symmetry_accepts_mirror_and_rejects_point_reflection`, `test_channel_distinct_selection_priorities_and_jaccard_diagnostic`, `test_collinear_emitter_weight_matches_geometry_only_weight`, `test_curvature_is_gated_by_gradient_magnitude_floor`, `test_estimate_mirror_axis_prefers_vertical_on_wide_bilateral_shape`, `test_estimated_mirror_axis_reflects_principal_orientation`, `test_flags_use_saturated_presence_not_fraction_of_all_nodes`, `test_long_range_part_offset_survives_weight_floor_and_structure_bands`, `test_oriented_energy_histogram_bins_and_slots`, `test_sidecar_detections_feed_flags_in_readouts`, `test_sidecar_positions_are_read_without_touching_anchor_of_node`, `test_stale_sidecar_ids_without_signature_are_skipped`, `test_step_weights_use_strength_and_gap_not_endpoint_agreement`, `test_structure_slot3_is_local_landmark_density_not_local_extent`, `test_surface_shading_gradient_magnitude_and_directed_frame`, `test_termination_kind_is_in_disjoint_vocabulary_and_weight`, `test_v_shape_is_rejected_by_mutual_tangent_alignment`
- `tests/test_m70_wiring_smoke.py`: `test_adapter_foveated_center_and_channel_mask`, `test_dorsal_geometry_edge_schema_matches_repo`, `test_pack1_end_to_end_smoke`
- `tests/test_phaseB_figure.py`: `test_b3_fallback_excludes_neutral_abstain`, `test_disputed_head_admitted_by_enclosure_witness`, `test_disputed_witness_border_abstain_is_neutral`, `test_enclosure_abstains_at_frame_borders`, `test_fb_consistency_abstains_motion`, `test_motion_valid_mask_distinguishes_abstain`, `test_periodic_suppression_synthetic_and_default_off`, `test_phaseD_white_skip_and_stats_flush`, `test_phaseD_xray_harness_titles_axes_white`, `test_thin_ridge_assign_no_isotropic_widening`, `test_wall_blocks_disputed_head`, `test_xray_figure_panel_renders_runner_region`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z7a_consensus.py`: `test_consensus_bitwise_deterministic`, `test_eval_script_pins_cv2_single_thread`, `test_flat_frame_is_honest_zero`, `test_greyscale_abstains_on_colour`, `test_interior_reflectance_stripe_preserved_in_B`, `test_isoluminant_colour_only_preserved`, `test_motion_only_observable_and_honest_abstention`, `test_multi_cue_stronger_than_single_cue`, `test_shadow_not_upgraded_at_centreline`, `test_texture_only_at_matched_mean_and_hue`, `test_typed_errors_only`, `test_unscorable_anchor_weak_keyframe_abstains_not_relaxes`, `test_unseen_object_typed_ring_empty_interior`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
- `tests/test_z9_phase2.py`: `test_ambiguous_split_abstains_empty_fg`, `test_featureless_border_refuses_promotion_new_module`, `test_reexport_identity`, `test_shaken_camera_twelve_still_points_dominant_wins`, `test_still_camera_keeps_strict_witnesses`, `test_z95_age1_pan_tracks_classified_bg_under_dominant`, `test_z95_age1_static_tracks_classified_bg`, `test_z95_ambiguous_abstains_empty_bg_contract`, `test_z95_fourteen_still_hundred_pan_dominant_bg`
