# CONTEXT BUNDLE — 12_orchestrator

HEAD: 828b71d5a41f31a18b15c36470c32efafd804879  (commit date 2026-12-30)

## Owned files (primary ownership)

- `mechanisms/orchestrator/__init__.py` (0 lines)
- `mechanisms/orchestrator/runner.py` (5373 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:mechanisms/orchestrator/__init__.py`
- block 3: `owned:mechanisms/orchestrator/runner.py`
- block 4: `ext:mechanisms/attention_memory/adapters.py:require_frame`
- block 5: `ext:mechanisms/attention_memory/adapters.py:verify_anchor`
- block 6: `ext:mechanisms/attention_memory/attention_cfg.py:get_attn`
- block 7: `ext:mechanisms/attention_memory/freeze_witnesses.py:freeze_enc_contrast`
- block 8: `ext:mechanisms/attention_memory/freeze_witnesses.py:freeze_fg_motion_frac`
- block 9: `ext:mechanisms/attention_memory/memory_attention.py:AttentionConfig`
- block 10: `ext:mechanisms/attention_memory/memory_attention.py:AttentionVerdict`
- block 11: `ext:mechanisms/attention_memory/memory_attention.py:MemoryAttention`
- block 12: `ext:mechanisms/attention_memory/memory_attention.py:try_snapshot`
- block 13: `ext:mechanisms/attention_memory/provisional_seeds.py:provisional_seed_points`
- block 14: `ext:mechanisms/channels_placemap/continuity.py:build_channel_geometries`
- block 15: `ext:mechanisms/channels_placemap/continuity.py:extract_form_cues`
- block 16: `ext:mechanisms/channels_placemap/placemap.py:build_place_map`
- block 17: `ext:mechanisms/channels_placemap/placemap_v2_precompute.py:_rgb_to_lab`
- block 18: `ext:mechanisms/consensus/consensus.py:CAUSE_COLOUR_ONLY`
- block 19: `ext:mechanisms/consensus/consensus.py:CAUSE_MULTI`
- block 20: `ext:mechanisms/consensus/consensus.py:CAUSE_TEXTURE_ONLY`
- block 21: `ext:mechanisms/consensus/consensus.py:compute_boundary_layers`
- block 22: `ext:mechanisms/contracts/contracts.py:CHANNELS`
- block 23: `ext:mechanisms/contracts/contracts.py:PlaceMap`
- block 24: `ext:mechanisms/enclosure/enclosure.py:_enclosure_map`
- block 25: `ext:mechanisms/figure/figure.py:FigureConfig`
- block 26: `ext:mechanisms/figure/figure.py:SeedFilterConfig`
- block 27: `ext:mechanisms/figure/figure.py:TemporalFigurePersistence`
- block 28: `ext:mechanisms/figure/figure.py:_fuse_gain`
- block 29: `ext:mechanisms/figure/figure.py:border_appearance_modes`
- block 30: `ext:mechanisms/figure/figure.py:build_figure`
- block 31: `ext:mechanisms/figure/figure.py:corroboration_ok`
- block 32: `ext:mechanisms/figure/figure.py:filter_seed_points`
- block 33: `ext:mechanisms/figure/figure.py:rasterize_depth_order`
- block 34: `ext:mechanisms/figure/figure.py:seeds_from_points`
- block 35: `ext:mechanisms/fixed_features/keypoints.py:as_detections`
- block 36: `ext:mechanisms/fixed_features/local_difference.py:DenseField`
- block 37: `ext:mechanisms/geometry_3d/camera_adapter.py:validate_rotation`
- block 38: `ext:mechanisms/geometry_3d/verify3d.py:cloud_depth_order_edges`
- block 39: `ext:mechanisms/geometry_3d/verify3d.py:depth_order_agreement`
- block 40: `ext:mechanisms/geometry_3d/verify3d.py:planar_twin`
- block 41: `ext:mechanisms/geometry_3d/verify3d.py:verify_cloud`
- block 42: `ext:mechanisms/motion_ego_rigidity/accumulate.py:Evidence`
- block 43: `ext:mechanisms/motion_ego_rigidity/deform.py:DeformGraph`
- block 44: `ext:mechanisms/motion_ego_rigidity/deform.py:fit_similarity_2d`
- block 45: `ext:mechanisms/motion_ego_rigidity/ego.py:EgoRegime`
- block 46: `ext:mechanisms/motion_ego_rigidity/ego.py:_spread`
- block 47: `ext:mechanisms/motion_ego_rigidity/ego.py:classify_ego_regime`
- block 48: `ext:mechanisms/motion_ego_rigidity/ego.py:estimate_ego`
- block 49: `ext:mechanisms/motion_ego_rigidity/ego_cohort.py:_ego_similarity_2d`
- block 50: `ext:mechanisms/motion_ego_rigidity/ego_cohort.py:_epoch_order`
- block 51: `ext:mechanisms/motion_ego_rigidity/ego_cohort.py:_founding_cohort`
- block 52: `ext:mechanisms/motion_ego_rigidity/keyframe.py:AnchorResult`
- block 53: `ext:mechanisms/motion_ego_rigidity/keyframe.py:KeyframeController`
- block 54: `ext:mechanisms/motion_ego_rigidity/keyframe.py:PartObs`
- block 55: `ext:mechanisms/motion_ego_rigidity/keyframe.py:Ports`
- block 56: `ext:mechanisms/motion_ego_rigidity/keyframe.py:Status`
- block 57: `ext:mechanisms/motion_ego_rigidity/keyframe.py:TopDownBelief`
- block 58: `ext:mechanisms/motion_ego_rigidity/projectors.py:Ortho`
- block 59: `ext:mechanisms/motion_ego_rigidity/projectors.py:Pinhole`
- block 60: `ext:mechanisms/motion_ego_rigidity/projectors.py:fit_pose`
- block 61: `ext:mechanisms/motion_ego_rigidity/rigidity.py:Persist`
- block 62: `ext:mechanisms/motion_ego_rigidity/rigidity.py:perspective_relief_px`
- block 63: `ext:mechanisms/motion_ego_rigidity/rigidity.py:reference_cov`
- block 64: `ext:mechanisms/motion_ego_rigidity/rigidity.py:rigidity_2d_test`
- block 65: `ext:mechanisms/motion_ego_rigidity/rigidity.py:rigidity_test`
- block 66: `ext:mechanisms/motion_ego_rigidity/rigidity.py:seam_test`
- block 67: `ext:mechanisms/motion_ego_rigidity/tracking_view.py:tracked_view_input`
- block 68: `ext:mechanisms/similarity_scoring/correspondence.py:NoCorrespondence`
- block 69: `ext:mechanisms/similarity_scoring/correspondence.py:match_pair`
- block 70: `ext:mechanisms/similarity_scoring/correspondence_score.py:_unified_channel_sum`
- block 71: `caller:scripts/inspect_channels.py:1`
- block 72: `caller:scripts/inspect_channels.py:148`
- block 73: `caller:scripts/inspect_channels.py:280`
- block 74: `caller:scripts/inspect_memory.py:51`
- block 75: `caller:scripts/inspect_memory.py:1620`
- block 76: `caller:scripts/make_traces_z8b.py:28`
- block 77: `caller:scripts/make_traces_z95.py:1`
- block 78: `caller:scripts/make_traces_z95.py:42`
- block 79: `caller:scripts/make_traces_z95.py:93`
- block 80: `caller:scripts/pc_eval_video.py:1`
- block 81: `caller:scripts/pc_eval_video.py:48`
- block 82: `caller:scripts/pc_eval_video.py:666`
- block 83: `__PINS__`

### `mechanisms/orchestrator/__init__.py:1-0`

```python

```
