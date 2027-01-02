# CONTEXT BUNDLE — 12_orchestrator

HEAD: 08dd86e8e248e5fa1be417f994f983bea42455f7  (commit date 2027-01-02)

## Owned files (primary ownership)

- `orchestrator/__init__.py` (0 lines)
- `orchestrator/runner.py` (5666 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:orchestrator/__init__.py`
- block 3: `owned:orchestrator/runner.py`
- block 4: `ext:attention_memory/adapters.py:require_frame`
- block 5: `ext:attention_memory/adapters.py:verify_anchor`
- block 6: `ext:attention_memory/attention_cfg.py:get_attn`
- block 7: `ext:attention_memory/freeze_witnesses.py:freeze_enc_contrast`
- block 8: `ext:attention_memory/freeze_witnesses.py:freeze_fg_motion_frac`
- block 9: `ext:attention_memory/memory_attention.py:AttentionConfig`
- block 10: `ext:attention_memory/memory_attention.py:AttentionVerdict`
- block 11: `ext:attention_memory/memory_attention.py:MemoryAttention`
- block 12: `ext:attention_memory/memory_attention.py:try_snapshot`
- block 13: `ext:attention_memory/provisional_seeds.py:provisional_pop_is_flood`
- block 14: `ext:attention_memory/provisional_seeds.py:provisional_seed_points`
- block 15: `ext:channels_placemap/continuity.py:build_channel_geometries`
- block 16: `ext:channels_placemap/continuity.py:extract_form_cues`
- block 17: `ext:channels_placemap/placemap.py:build_place_map`
- block 18: `ext:channels_placemap/placemap_v2_precompute.py:_rgb_to_lab`
- block 19: `ext:consensus/consensus.py:CAUSE_COLOUR_ONLY`
- block 20: `ext:consensus/consensus.py:CAUSE_MULTI`
- block 21: `ext:consensus/consensus.py:CAUSE_TEXTURE_ONLY`
- block 22: `ext:consensus/consensus.py:compute_boundary_layers`
- block 23: `ext:contracts/contracts.py:CHANNELS`
- block 24: `ext:contracts/contracts.py:PlaceMap`
- block 25: `ext:enclosure/enclosure.py:_enclosure_map`
- block 26: `ext:figure/figure.py:FigureConfig`
- block 27: `ext:figure/figure.py:SeedFilterConfig`
- block 28: `ext:figure/figure.py:TemporalFigurePersistence`
- block 29: `ext:figure/figure.py:_fuse_gain`
- block 30: `ext:figure/figure.py:belief_present`
- block 31: `ext:figure/figure.py:border_appearance_modes`
- block 32: `ext:figure/figure.py:build_figure`
- block 33: `ext:figure/figure.py:clip_seed_stamp`
- block 34: `ext:figure/figure.py:connected_interior_points`
- block 35: `ext:figure/figure.py:corroboration_ok`
- block 36: `ext:figure/figure.py:filter_seed_points`
- block 37: `ext:figure/figure.py:lab_gate_trim`
- block 38: `ext:figure/figure.py:rasterize_depth_order`
- block 39: `ext:figure/figure.py:resolve_store_mask`
- block 40: `ext:figure/figure.py:seeds_from_points`
- block 41: `ext:figure/figure.py:strong_typed_wall`
- block 42: `ext:figure/figure.py:trim_prototype`
- block 43: `ext:fixed_features/keypoints.py:as_detections`
- block 44: `ext:fixed_features/local_difference.py:DenseField`
- block 45: `ext:geometry_3d/camera_adapter.py:validate_rotation`
- block 46: `ext:geometry_3d/verify3d.py:cloud_depth_order_edges`
- block 47: `ext:geometry_3d/verify3d.py:depth_order_agreement`
- block 48: `ext:geometry_3d/verify3d.py:planar_twin`
- block 49: `ext:geometry_3d/verify3d.py:verify_cloud`
- block 50: `ext:motion_ego_rigidity/accumulate.py:Evidence`
- block 51: `ext:motion_ego_rigidity/deform.py:DeformGraph`
- block 52: `ext:motion_ego_rigidity/deform.py:fit_similarity_2d`
- block 53: `ext:motion_ego_rigidity/ego.py:EgoRegime`
- block 54: `ext:motion_ego_rigidity/ego.py:_spread`
- block 55: `ext:motion_ego_rigidity/ego.py:classify_ego_regime`
- block 56: `ext:motion_ego_rigidity/ego.py:estimate_ego`
- block 57: `ext:motion_ego_rigidity/ego_cohort.py:_ego_similarity_2d`
- block 58: `ext:motion_ego_rigidity/ego_cohort.py:_epoch_order`
- block 59: `ext:motion_ego_rigidity/ego_cohort.py:_founding_cohort`
- block 60: `ext:motion_ego_rigidity/keyframe.py:AnchorResult`
- block 61: `ext:motion_ego_rigidity/keyframe.py:KeyframeController`
- block 62: `ext:motion_ego_rigidity/keyframe.py:PartObs`
- block 63: `ext:motion_ego_rigidity/keyframe.py:Ports`
- block 64: `ext:motion_ego_rigidity/keyframe.py:Status`
- block 65: `ext:motion_ego_rigidity/keyframe.py:TopDownBelief`
- block 66: `ext:motion_ego_rigidity/projectors.py:Ortho`
- block 67: `ext:motion_ego_rigidity/projectors.py:Pinhole`
- block 68: `ext:motion_ego_rigidity/projectors.py:fit_pose`
- block 69: `ext:motion_ego_rigidity/rigidity.py:Persist`
- block 70: `ext:motion_ego_rigidity/rigidity.py:perspective_relief_px`
- block 71: `ext:motion_ego_rigidity/rigidity.py:reference_cov`
- block 72: `ext:motion_ego_rigidity/rigidity.py:rigidity_2d_test`
- block 73: `ext:motion_ego_rigidity/rigidity.py:rigidity_test`
- block 74: `ext:motion_ego_rigidity/rigidity.py:seam_test`
- block 75: `ext:motion_ego_rigidity/tracking_view.py:tracked_view_input`
- block 76: `ext:similarity_scoring/correspondence.py:NoCorrespondence`
- block 77: `ext:similarity_scoring/correspondence.py:match_pair`
- block 78: `ext:similarity_scoring/correspondence_score.py:_unified_channel_sum`
- block 79: `caller:scripts/inspect_channels.py:1`
- block 80: `caller:scripts/inspect_channels.py:100`
- block 81: `caller:scripts/inspect_channels.py:171`
- block 82: `caller:scripts/inspect_memory.py:51`
- block 83: `caller:scripts/inspect_memory.py:1618`
- block 84: `caller:scripts/make_traces_z8b.py:28`
- block 85: `caller:scripts/make_traces_z95.py:1`
- block 86: `caller:scripts/make_traces_z95.py:42`
- block 87: `caller:scripts/make_traces_z95.py:93`
- block 88: `caller:scripts/pc_eval_video.py:1`
- block 89: `caller:scripts/pc_eval_video.py:48`
- block 90: `caller:scripts/pc_eval_video.py:672`
- block 91: `__PINS__`

### `orchestrator/__init__.py:1-0`

```python

```
