# CONTEXT BUNDLE — 12_orchestrator

HEAD: ff444c3c6bceacf3475201118b9a468a97563655  (commit date 2026-12-30)

## Owned files (primary ownership)

- `p6ext/runner.py` (5386 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:p6ext/runner.py`
- block 3: `ext:lenses/keypoints.py:as_detections`
- block 4: `ext:matching/m70/camera_adapter.py:validate_rotation`
- block 5: `ext:matching/m70/continuity.py:build_channel_geometries`
- block 6: `ext:matching/m70/continuity.py:extract_form_cues`
- block 7: `ext:matching/m70/contracts.py:PlaceMap`
- block 8: `ext:matching/m70/correspondence.py:NoCorrespondence`
- block 9: `ext:matching/m70/correspondence.py:_unified_channel_sum`
- block 10: `ext:matching/m70/correspondence.py:match_pair`
- block 11: `ext:matching/m70/placemap.py:build_place_map`
- block 12: `ext:matching/m70/verify3d.py:cloud_depth_order_edges`
- block 13: `ext:matching/m70/verify3d.py:depth_order_agreement`
- block 14: `ext:matching/m70/verify3d.py:planar_twin`
- block 15: `ext:matching/m70/verify3d.py:verify_cloud`
- block 16: `ext:p6ext/accumulate.py:Evidence`
- block 17: `ext:p6ext/adapters.py:require_frame`
- block 18: `ext:p6ext/adapters.py:verify_anchor`
- block 19: `ext:p6ext/attention_cfg.py:get_attn`
- block 20: `ext:p6ext/consensus.py:CAUSE_COLOUR_ONLY`
- block 21: `ext:p6ext/consensus.py:CAUSE_MULTI`
- block 22: `ext:p6ext/consensus.py:CAUSE_TEXTURE_ONLY`
- block 23: `ext:p6ext/consensus.py:compute_boundary_layers`
- block 24: `ext:p6ext/deform.py:DeformGraph`
- block 25: `ext:p6ext/deform.py:fit_similarity_2d`
- block 26: `ext:p6ext/ego.py:EgoRegime`
- block 27: `ext:p6ext/ego.py:_spread`
- block 28: `ext:p6ext/ego.py:classify_ego_regime`
- block 29: `ext:p6ext/ego.py:estimate_ego`
- block 30: `ext:p6ext/ego_cohort.py:_ego_similarity_2d`
- block 31: `ext:p6ext/ego_cohort.py:_epoch_order`
- block 32: `ext:p6ext/ego_cohort.py:_founding_cohort`
- block 33: `ext:p6ext/figure.py:FigureConfig`
- block 34: `ext:p6ext/figure.py:SeedFilterConfig`
- block 35: `ext:p6ext/figure.py:TemporalFigurePersistence`
- block 36: `ext:p6ext/figure.py:_fuse_gain`
- block 37: `ext:p6ext/figure.py:border_appearance_modes`
- block 38: `ext:p6ext/figure.py:build_figure`
- block 39: `ext:p6ext/figure.py:corroboration_ok`
- block 40: `ext:p6ext/figure.py:filter_seed_points`
- block 41: `ext:p6ext/figure.py:rasterize_depth_order`
- block 42: `ext:p6ext/figure.py:seeds_from_points`
- block 43: `ext:p6ext/freeze_witnesses.py:freeze_enc_contrast`
- block 44: `ext:p6ext/freeze_witnesses.py:freeze_fg_motion_frac`
- block 45: `ext:p6ext/keyframe.py:AnchorResult`
- block 46: `ext:p6ext/keyframe.py:KeyframeController`
- block 47: `ext:p6ext/keyframe.py:PartObs`
- block 48: `ext:p6ext/keyframe.py:Ports`
- block 49: `ext:p6ext/keyframe.py:Status`
- block 50: `ext:p6ext/keyframe.py:TopDownBelief`
- block 51: `ext:p6ext/memory_attention.py:AttentionConfig`
- block 52: `ext:p6ext/memory_attention.py:AttentionVerdict`
- block 53: `ext:p6ext/memory_attention.py:MemoryAttention`
- block 54: `ext:p6ext/memory_attention.py:try_snapshot`
- block 55: `ext:p6ext/projectors.py:Ortho`
- block 56: `ext:p6ext/projectors.py:Pinhole`
- block 57: `ext:p6ext/projectors.py:fit_pose`
- block 58: `ext:p6ext/provisional_seeds.py:provisional_seed_points`
- block 59: `ext:p6ext/rigidity.py:Persist`
- block 60: `ext:p6ext/rigidity.py:perspective_relief_px`
- block 61: `ext:p6ext/rigidity.py:reference_cov`
- block 62: `ext:p6ext/rigidity.py:rigidity_2d_test`
- block 63: `ext:p6ext/rigidity.py:rigidity_test`
- block 64: `ext:p6ext/rigidity.py:seam_test`
- block 65: `ext:p6ext/tracking_view.py:_restrict_graph_nodes`
- block 66: `ext:p6ext/tracking_view.py:tracked_view_input`
- block 67: `ext:perception/local_difference.py:DenseField`
- block 68: `caller:scripts/inspect_channels.py:1`
- block 69: `caller:scripts/inspect_channels.py:148`
- block 70: `caller:scripts/inspect_channels.py:280`
- block 71: `caller:scripts/inspect_memory.py:50`
- block 72: `caller:scripts/inspect_memory.py:1619`
- block 73: `caller:scripts/make_traces_z8b.py:28`
- block 74: `caller:scripts/make_traces_z95.py:1`
- block 75: `caller:scripts/make_traces_z95.py:42`
- block 76: `caller:scripts/make_traces_z95.py:93`
- block 77: `caller:scripts/pc_eval_cues_video.py:1`
- block 78: `caller:scripts/pc_eval_cues_video.py:39`
- block 79: `caller:scripts/pc_eval_cues_video.py:84`
- block 80: `caller:scripts/pc_eval_video.py:1`
- block 81: `caller:scripts/pc_eval_video.py:48`
- block 82: `caller:scripts/pc_eval_video.py:666`
- block 83: `caller:scripts/pc_eval_w_trackA_bonn.py:24`
- block 84: `caller:scripts/pc_eval_w_trackA_bonn.py:433`
- block 85: `caller:scripts/pc_eval_w_trackB_animals.py:1`
- block 86: `caller:scripts/pc_eval_w_trackB_animals.py:100`
- block 87: `caller:scripts/runner_only.py:5`
- block 88: `caller:scripts/runner_only.py:112`
- block 89: `caller:scripts/trackb_check.py:12`
- block 90: `caller:scripts/trackb_check.py:41`
- block 91: `caller:scripts/trackb_unmasked.py:12`
- block 92: `caller:scripts/trackb_unmasked.py:41`
- block 93: `__PINS__`
