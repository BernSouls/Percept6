# CONTEXT BUNDLE — 12_orchestrator

HEAD: 0da90bde12b79d5f23a761b65650628fc5431a15  (commit date 2026-12-30)

## Owned files (primary ownership)

- `p6ext/runner.py` (6083 lines)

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
- block 11: `ext:matching/m70/placemap.py:PLACE_MIN`
- block 12: `ext:matching/m70/placemap.py:_rgb_to_lab`
- block 13: `ext:matching/m70/placemap.py:build_place_map`
- block 14: `ext:matching/m70/verify3d.py:cloud_depth_order_edges`
- block 15: `ext:matching/m70/verify3d.py:depth_order_agreement`
- block 16: `ext:matching/m70/verify3d.py:planar_twin`
- block 17: `ext:matching/m70/verify3d.py:verify_cloud`
- block 18: `ext:p6ext/accumulate.py:Evidence`
- block 19: `ext:p6ext/adapters.py:require_frame`
- block 20: `ext:p6ext/adapters.py:verify_anchor`
- block 21: `ext:p6ext/consensus.py:CAUSE_COLOUR_ONLY`
- block 22: `ext:p6ext/consensus.py:CAUSE_MULTI`
- block 23: `ext:p6ext/consensus.py:CAUSE_TEXTURE_ONLY`
- block 24: `ext:p6ext/consensus.py:compute_boundary_layers`
- block 25: `ext:p6ext/deform.py:DeformGraph`
- block 26: `ext:p6ext/deform.py:fit_similarity_2d`
- block 27: `ext:p6ext/ego.py:EgoRegime`
- block 28: `ext:p6ext/ego.py:_spread`
- block 29: `ext:p6ext/ego.py:classify_ego_regime`
- block 30: `ext:p6ext/ego.py:estimate_ego`
- block 31: `ext:p6ext/figure.py:FigureConfig`
- block 32: `ext:p6ext/figure.py:SeedFilterConfig`
- block 33: `ext:p6ext/figure.py:TemporalFigurePersistence`
- block 34: `ext:p6ext/figure.py:_enclosure_map`
- block 35: `ext:p6ext/figure.py:_fuse_gain`
- block 36: `ext:p6ext/figure.py:border_appearance_modes`
- block 37: `ext:p6ext/figure.py:build_figure`
- block 38: `ext:p6ext/figure.py:corroboration_ok`
- block 39: `ext:p6ext/figure.py:filter_seed_points`
- block 40: `ext:p6ext/figure.py:rasterize_depth_order`
- block 41: `ext:p6ext/figure.py:seeds_from_points`
- block 42: `ext:p6ext/keyframe.py:AnchorResult`
- block 43: `ext:p6ext/keyframe.py:KeyframeController`
- block 44: `ext:p6ext/keyframe.py:PartObs`
- block 45: `ext:p6ext/keyframe.py:Ports`
- block 46: `ext:p6ext/keyframe.py:Status`
- block 47: `ext:p6ext/keyframe.py:TopDownBelief`
- block 48: `ext:p6ext/memory_attention.py:AttentionConfig`
- block 49: `ext:p6ext/memory_attention.py:AttentionVerdict`
- block 50: `ext:p6ext/memory_attention.py:MemoryAttention`
- block 51: `ext:p6ext/memory_attention.py:try_snapshot`
- block 52: `ext:p6ext/projectors.py:Ortho`
- block 53: `ext:p6ext/projectors.py:Pinhole`
- block 54: `ext:p6ext/projectors.py:fit_pose`
- block 55: `ext:p6ext/rigidity.py:Persist`
- block 56: `ext:p6ext/rigidity.py:perspective_relief_px`
- block 57: `ext:p6ext/rigidity.py:reference_cov`
- block 58: `ext:p6ext/rigidity.py:rigidity_2d_test`
- block 59: `ext:p6ext/rigidity.py:rigidity_test`
- block 60: `ext:p6ext/rigidity.py:seam_test`
- block 61: `ext:perception/local_difference.py:DenseField`
- block 62: `caller:scripts/inspect_channels.py:1`
- block 63: `caller:scripts/inspect_channels.py:148`
- block 64: `caller:scripts/inspect_channels.py:280`
- block 65: `caller:scripts/inspect_memory.py:50`
- block 66: `caller:scripts/inspect_memory.py:1619`
- block 67: `caller:scripts/make_traces_z8b.py:28`
- block 68: `caller:scripts/make_traces_z95.py:1`
- block 69: `caller:scripts/make_traces_z95.py:42`
- block 70: `caller:scripts/make_traces_z95.py:93`
- block 71: `caller:scripts/pc_eval_cues_video.py:1`
- block 72: `caller:scripts/pc_eval_cues_video.py:39`
- block 73: `caller:scripts/pc_eval_cues_video.py:84`
- block 74: `caller:scripts/pc_eval_video.py:1`
- block 75: `caller:scripts/pc_eval_video.py:48`
- block 76: `caller:scripts/pc_eval_video.py:666`
- block 77: `caller:scripts/pc_eval_w_trackA_bonn.py:24`
- block 78: `caller:scripts/pc_eval_w_trackA_bonn.py:433`
- block 79: `caller:scripts/pc_eval_w_trackB_animals.py:1`
- block 80: `caller:scripts/pc_eval_w_trackB_animals.py:100`
- block 81: `caller:scripts/runner_only.py:5`
- block 82: `caller:scripts/runner_only.py:112`
- block 83: `caller:scripts/trackb_check.py:12`
- block 84: `caller:scripts/trackb_check.py:41`
- block 85: `caller:scripts/trackb_unmasked.py:12`
- block 86: `caller:scripts/trackb_unmasked.py:41`
- block 87: `__PINS__`
