# CONTEXT BUNDLE — 01_fixed_features

HEAD: 8136918f62745da7a17e2be1d1d41af8fc34cb67  (commit date 2027-01-02)

## Owned files (primary ownership)

- `contours_ownership/polar.py` (172 lines)
- `fixed_features/__init__.py` (1 lines)
- `fixed_features/_anchors.py` (199 lines)
- `fixed_features/base.py` (2620 lines)
- `fixed_features/build.py` (526 lines)
- `fixed_features/cache.py` (118 lines)
- `fixed_features/chain_lens.py` (487 lines)
- `fixed_features/corner_lens.py` (280 lines)
- `fixed_features/derived_base.py` (323 lines)
- `fixed_features/derived_common.py` (1244 lines)
- `fixed_features/filters.py` (623 lines)
- `fixed_features/frontend.py` (104 lines)
- `fixed_features/higher.py` (191 lines)
- `fixed_features/keypoints.py` (835 lines)
- `fixed_features/local_difference.py` (723 lines)
- `fixed_features/noise_floor.py` (47 lines)
- `fixed_features/observation.py` (232 lines)
- `fixed_features/observation_2d.py` (1735 lines)
- `fixed_features/peak_lens.py` (148 lines)
- `fixed_features/recipe.py` (64 lines)
- `fixed_features/rich.py` (1469 lines)
- `fixed_features/settle.py` (78 lines)
- `fixed_features/v2.py` (2525 lines)
- `fixed_features/v4.py` (1836 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:contours_ownership/polar.py`
- block 3: `owned:fixed_features/__init__.py`
- block 4: `owned:fixed_features/_anchors.py`
- block 5: `owned:fixed_features/base.py`
- block 6: `owned:fixed_features/build.py`
- block 7: `owned:fixed_features/cache.py`
- block 8: `owned:fixed_features/chain_lens.py`
- block 9: `owned:fixed_features/corner_lens.py`
- block 10: `owned:fixed_features/derived_base.py`
- block 11: `owned:fixed_features/derived_common.py`
- block 12: `owned:fixed_features/filters.py`
- block 13: `owned:fixed_features/frontend.py`
- block 14: `owned:fixed_features/higher.py`
- block 15: `owned:fixed_features/keypoints.py`
- block 16: `owned:fixed_features/local_difference.py`
- block 17: `owned:fixed_features/noise_floor.py`
- block 18: `owned:fixed_features/observation.py`
- block 19: `owned:fixed_features/observation_2d.py`
- block 20: `owned:fixed_features/peak_lens.py`
- block 21: `owned:fixed_features/recipe.py`
- block 22: `owned:fixed_features/rich.py`
- block 23: `owned:fixed_features/settle.py`
- block 24: `owned:fixed_features/v2.py`
- block 25: `owned:fixed_features/v4.py`
- block 26: `ext:contours_ownership/chain_flanks.py:chain_flank_fields`
- block 27: `ext:contours_ownership/chain_flanks.py:flank_signature_slots`
- block 28: `ext:contours_ownership/chain_flanks.py:planes_from_rgb`
- block 29: `ext:contours_ownership/chain_flanks.py:texture_flank_evidence`
- block 30: `ext:contours_ownership/chain_formation.py:ALIGNMENT_TOL`
- block 31: `ext:contours_ownership/chain_formation.py:continuous_orientations`
- block 32: `ext:contours_ownership/chain_formation.py:form_chains`
- block 33: `ext:contours_ownership/chain_polylines.py:chain_is_closed`
- block 34: `ext:contours_ownership/chain_polylines.py:chain_polylines`
- block 35: `ext:contours_ownership/chain_polylines.py:order_ring_positions`
- block 36: `ext:contours_ownership/contour_field.py:field_fingerprint`
- block 37: `ext:contours_ownership/contour_field.py:field_from_luminance`
- block 38: `ext:contours_ownership/contour_field.py:front_end_scale`
- block 39: `ext:contours_ownership/contour_field.py:v1_responses`
- block 40: `ext:contours_ownership/contour_peak.py:peaks_to_contour_peak_detections`
- block 41: `ext:contours_ownership/contour_structure.py:_detect_t_junctions`
- block 42: `ext:contours_ownership/contour_structure.py:_detect_vertex_junctions`
- block 43: `ext:contours_ownership/contour_structure.py:_extract_association_field_contours`
- block 44: `ext:contours_ownership/contour_structure.py:_front_end_scale`
- block 45: `ext:contours_ownership/contour_structure.py:_local_edge_at`
- block 46: `ext:contours_ownership/depth.py:_extract_member_anchors`
- block 47: `ext:contours_ownership/depth.py:spatial_clustering`
- block 48: `ext:contours_ownership/fragment_ownership.py:fragment_ownership_records`
- block 49: `ext:contours_ownership/ownership.py:ownership_signed`
- block 50: `ext:contracts/_text.py:B18_NOISE_FLOOR`
- block 51: `ext:contracts/_text.py:B18_SIGMA0`
- block 52: `ext:contracts/_text.py:B18_SURROUND_RATIO`
- block 53: `ext:contracts/_text.py:B18_W_CENTER`
- block 54: `ext:contracts/_text.py:B18_W_SURROUND`
- block 55: `ext:contracts/_text.py:B1_HIST_CLAMP`
- block 56: `ext:contracts/_text.py:B1_NORM_SIGMA`
- block 57: `ext:contracts/_text.py:B1_NORM_SIGMA_THETA`
- block 58: `ext:contracts/_text.py:B1_PHASE_ACROSS_SIGMA`
- block 59: `ext:contracts/_text.py:B1_PHASE_R_MIN`
- block 60: `ext:contracts/_text.py:B2_COS_SIGMA_SF`
- block 61: `ext:contracts/_text.py:BETA_F_CHANNEL`
- block 62: `ext:contracts/_text.py:BINDER_COMPLETE_POSITION_MAP`
- block 63: `ext:contracts/_text.py:BO_COLOR_WEIGHT`
- block 64: `ext:contracts/_text.py:BO_CUE_SCALE`
- block 65: `ext:contracts/_text.py:BO_CURVATURE_WEIGHT`
- block 66: `ext:contracts/_text.py:BO_FRAGMENT_OWNERSHIP_ENABLED`
- block 67: `ext:contracts/_text.py:BO_GRAVITY_SCALE`
- block 68: `ext:contracts/_text.py:BO_GRAVITY_WEIGHT`
- block 69: `ext:contracts/_text.py:BO_RICHNESS_FALLBACK`
- block 70: `ext:contracts/_text.py:BO_TEXTURE_BIN_MAX`
- block 71: `ext:contracts/_text.py:BO_TEXTURE_WEIGHT`
- block 72: `ext:contracts/_text.py:CHAIN_ANCHOR_OFFSET`
- block 73: `ext:contracts/_text.py:CHROMATIC_ORIENTED_BANK`
- block 74: `ext:contracts/_text.py:COLOR_ACHROMATIC_EPS`
- block 75: `ext:contracts/_text.py:COLOR_BY_BINS`
- block 76: `ext:contracts/_text.py:COLOR_BY_WEIGHT`
- block 77: `ext:contracts/_text.py:COLOR_CONTRAST_RADIUS`
- block 78: `ext:contracts/_text.py:COLOR_HUE_BINS`
- block 79: `ext:contracts/_text.py:COLOR_ILLUM_FRAC`
- block 80: `ext:contracts/_text.py:COLOR_LOG_OPPONENT_ALPHA_LM`
- block 81: `ext:contracts/_text.py:COLOR_LOG_OPPONENT_ALPHA_S`
- block 82: `ext:contracts/_text.py:COLOR_LUM_BINS`
- block 83: `ext:contracts/_text.py:COLOR_RETINEX_SIGMA_COARSE_RATIO`
- block 84: `ext:contracts/_text.py:COLOR_RETINEX_SIGMA_FINE_RATIO`
- block 85: `ext:contracts/_text.py:COLOR_RG_BINS`
- block 86: `ext:contracts/_text.py:COLOR_SAT_BINS`
- block 87: `ext:contracts/_text.py:COLOR_SAT_SCALE`
- block 88: `ext:contracts/_text.py:CONTENT_CELL_ENERGY_FLOOR`
- block 89: `ext:contracts/_text.py:CONTENT_CELL_ENERGY_FRAC`
- block 90: `ext:contracts/_text.py:CONTENT_KEYPOINT_SEP_PX`
- block 91: `ext:contracts/_text.py:CONTENT_NODE_MAX_PER_KIND`
- block 92: `ext:contracts/_text.py:CONTENT_WINDOW_ENERGY_FRAC`
- block 93: `ext:contracts/_text.py:CONTENT_WINDOW_MAX_PX`
- block 94: `ext:contracts/_text.py:CONTOUR_CORNER_TURN_FRAC`
- block 95: `ext:contracts/_text.py:CONTOUR_FRAGMENT_KAPPA_CAP`
- block 96: `ext:contracts/_text.py:CONTOUR_FRAGMENT_LEN_FRAC`
- block 97: `ext:contracts/_text.py:CONTOUR_GEOM_BAND_BINS`
- block 98: `ext:contracts/_text.py:CONTOUR_N_SEQ`
- block 99: `ext:contracts/_text.py:CONTOUR_SEQ_LEVELS`
- block 100: `ext:contracts/_text.py:CONTOUR_TOTAL_TURN_MAX`
- block 101: `ext:contracts/_text.py:CORNER_ANCHOR_OFFSET`
- block 102: `ext:contracts/_text.py:CORNER_MIN_TURN`
- block 103: `ext:contracts/_text.py:CURVE_COMPLEX_TEMPLATE_BINS`
- block 104: `ext:contracts/_text.py:DELTA_CHANNEL_HYST`
- block 105: `ext:contracts/_text.py:DENSE_NORMALISER`
- block 106: `ext:contracts/_text.py:DIVISIVE_ANISO_POOL_RADIUS`
- block 107: `ext:contracts/_text.py:DIVISIVE_POOL_SIGMA`
- block 108: `ext:contracts/_text.py:DIVISIVE_SIGMA`
- block 109: `ext:contracts/_text.py:DIVISIVE_SIGMA_SF`
- block 110: `ext:contracts/_text.py:DIVISIVE_SIGMA_THETA`
- block 111: `ext:contracts/_text.py:DIVISIVE_W_CROSS`
- block 112: `ext:contracts/_text.py:DIVISIVE_W_SPATIAL`
- block 113: `ext:contracts/_text.py:ENDSTOP_DOUBLE_RATIO`
- block 114: `ext:contracts/_text.py:ENDSTOP_ENERGY_FRAC`
- block 115: `ext:contracts/_text.py:ENDSTOP_EPS`
- block 116: `ext:contracts/_text.py:ENDSTOP_FLANK_KAPPA`
- block 117: `ext:contracts/_text.py:ENDSTOP_NMS_MULT`
- block 118: `ext:contracts/_text.py:ENDSTOP_RIM_FRAC`
- block 119: `ext:contracts/_text.py:EPSILON`
- block 120: `ext:contracts/_text.py:ETA_CTX_CHANNEL`
- block 121: `ext:contracts/_text.py:ETA_FAT_CHANNEL`
- block 122: `ext:contracts/_text.py:FE_KEYPOINTS`
- block 123: `ext:contracts/_text.py:FE_PLACE_LAYER`
- block 124: `ext:contracts/_text.py:FE_SOFT_CHANNEL_GATE`
- block 125: `ext:contracts/_text.py:FE_SOFT_GATE_BAND`
- block 126: `ext:contracts/_text.py:FE_SOFT_GATE_CENTRE_SHIFT`
- block 127: `ext:contracts/_text.py:FE_SOFT_GATE_NOISE_FLOOR`
- block 128: `ext:contracts/_text.py:FE_SOFT_GATE_PERCENTILE`
- block 129: `ext:contracts/_text.py:FE_SUBPIXEL_GABOR_ANCHOR`
- block 130: `ext:contracts/_text.py:FE_SUBPIXEL_PEAK_POS`
- block 131: `ext:contracts/_text.py:FFT_KERNEL_THRESHOLD`
- block 132: `ext:contracts/_text.py:FRONT_END_REF_DIAGONAL_PX`
- block 133: `ext:contracts/_text.py:GABOR_ASPECT`
- block 134: `ext:contracts/_text.py:GABOR_COMPLEX_POOL_RF_FRAC`
- block 135: `ext:contracts/_text.py:GABOR_COMPLEX_POOL_SIGMA_THETA`
- block 136: `ext:contracts/_text.py:GABOR_KERNEL_MAX`
- block 137: `ext:contracts/_text.py:GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`
- block 138: `ext:contracts/_text.py:GABOR_N_SF`
- block 139: `ext:contracts/_text.py:GABOR_N_THETA`
- block 140: `ext:contracts/_text.py:GABOR_SF_MAX`
- block 141: `ext:contracts/_text.py:GABOR_SF_MIN`
- block 142: `ext:contracts/_text.py:GABOR_SIGMA_X_FRAC`
- block 143: `ext:contracts/_text.py:GREY_FORM`
- block 144: `ext:contracts/_text.py:HIGHER_LENS_ENABLED`
- block 145: `ext:contracts/_text.py:ILLUMINANT_TOP_FRAC`
- block 146: `ext:contracts/_text.py:ILLUSORY_ANGLE_TOL_RAD`
- block 147: `ext:contracts/_text.py:ILLUSORY_MAX_CANDIDATES`
- block 148: `ext:contracts/_text.py:INTERIOR_PROBE_PX`
- block 149: `ext:contracts/_text.py:JUNCTION_ARM_CLUSTER_TOL`
- block 150: `ext:contracts/_text.py:JUNCTION_COLLINEAR_TOL`
- block 151: `ext:contracts/_text.py:JUNCTION_FAMILY_SPLIT`
- block 152: `ext:contracts/_text.py:JUNCTION_GRAZE_TOL`
- block 153: `ext:contracts/_text.py:JUNCTION_SATURATION_ARMS`
- block 154: `ext:contracts/_text.py:JUNCTION_STAR_TOL`
- block 155: `ext:contracts/_text.py:KAPPA_CHANNEL_THETA`
- block 156: `ext:contracts/_text.py:KAPPA_CONTOUR_CONTINUITY`
- block 157: `ext:contracts/_text.py:KAPPA_C_CHANNEL`
- block 158: `ext:contracts/_text.py:KAPPA_ILLUSORY_MAX_GAP`
- block 159: `ext:contracts/_text.py:KAPPA_JUNCTION_RADIUS`
- block 160: `ext:contracts/_text.py:KAPPA_R_CHANNEL`
- block 161: `ext:contracts/_text.py:KAPPA_SURROUND_SUPPRESS`
- block 162: `ext:contracts/_text.py:KP_ANISOTROPY_RATIO`
- block 163: `ext:contracts/_text.py:KP_GRADED_POPULATION`
- block 164: `ext:contracts/_text.py:KP_GRADED_SIMILARITY`
- block 165: `ext:contracts/_text.py:KP_GRADED_VARIANT`
- block 166: `ext:contracts/_text.py:KP_NOISE_FLOOR_K`
- block 167: `ext:contracts/_text.py:LENS_ANCHOR_RESOLUTION`
- block 168: `ext:contracts/_text.py:LENS_AREA_FROM_SHAPE`
- block 169: `ext:contracts/_text.py:LENS_POOL_NORMALIZE`
- block 170: `ext:contracts/_text.py:LENS_POOL_PRIOR_MASS`
- block 171: `ext:contracts/_text.py:LUM_ADAPT_A`
- block 172: `ext:contracts/_text.py:LUM_ADAPT_FRAC`
- block 173: `ext:contracts/_text.py:LUM_ADAPT_L0`
- block 174: `ext:contracts/_text.py:MAX_M_PREV_SIZE`
- block 175: `ext:contracts/_text.py:MIN_PYRAMID_DIM`
- block 176: `ext:contracts/_text.py:OBSERVATION_RETINEX_ON_SPARSE`
- block 177: `ext:contracts/_text.py:ORIENTATION_ANCHOR_FOLLOW_RF_RATIO`
- block 178: `ext:contracts/_text.py:ORIENTATION_ANCHOR_RF_FRAC`
- block 179: `ext:contracts/_text.py:ORIENTATION_ANCHOR_WINDOW_FRAC`
- block 180: `ext:contracts/_text.py:ORIENTATION_ANGLE_RELATION_KAPPA`
- block 181: `ext:contracts/_text.py:ORIENTATION_ANGLE_RELATION_SIGMA_THETA`
- block 182: `ext:contracts/_text.py:ORIENTATION_C50`
- block 183: `ext:contracts/_text.py:ORIENTATION_CONTRAST_BINS`
- block 184: `ext:contracts/_text.py:ORIENTATION_ELONG_SKIP`
- block 185: `ext:contracts/_text.py:ORIENTATION_GRADIENT_MIN`
- block 186: `ext:contracts/_text.py:ORIENTATION_MIN_RESPONSE`
- block 187: `ext:contracts/_text.py:ORIENTATION_N_CONTRAST`
- block 188: `ext:contracts/_text.py:ORIENTATION_N_ELONG`
- block 189: `ext:contracts/_text.py:ORIENTATION_N_THETA`
- block 190: `ext:contracts/_text.py:ORIENTATION_PHASE_BINS`
- block 191: `ext:contracts/_text.py:ORIENTATION_PIXEL_ANCHORS`
- block 192: `ext:contracts/_text.py:ORIENTATION_RICH_MARGINAL_BINS`
- block 193: `ext:contracts/_text.py:ORIENTATION_SEGMENT_ARC_MAX`
- block 194: `ext:contracts/_text.py:ORIENTATION_SEGMENT_MAX_PER_REGION`
- block 195: `ext:contracts/_text.py:ORIENTATION_SEGMENT_MIN_ARC`
- block 196: `ext:contracts/_text.py:ORIENTATION_SEGMENT_MIN_POLYLINE`
- block 197: `ext:contracts/_text.py:ORIENTATION_SEGMENT_N_ARC`
- block 198: `ext:contracts/_text.py:ORIENTATION_SEGMENT_N_POS`
- block 199: `ext:contracts/_text.py:ORIENTATION_SEGMENT_TARGET_N`
- block 200: `ext:contracts/_text.py:ORIENTATION_SPINE_EXTRA`
- block 201: `ext:contracts/_text.py:ORIENTATION_SPINE_WIRED`
- block 202: `ext:contracts/_text.py:PEAK_ANCHOR_BASE`
- block 203: `ext:contracts/_text.py:POLARITY_ON_THRESHOLD`
- block 204: `ext:contracts/_text.py:PRESENCE_EMA_BETA`
- block 205: `ext:contracts/_text.py:PYRAMID_N_LEVELS`
- block 206: `ext:contracts/_text.py:Q_T`
- block 207: `ext:contracts/_text.py:REGION_SHAPE_AREA_BINS`
- block 208: `ext:contracts/_text.py:REGION_SHAPE_ASPECT_BINS`
- block 209: `ext:contracts/_text.py:REGION_SHAPE_CURV_BINS`
- block 210: `ext:contracts/_text.py:REGION_SHAPE_HIST_LEVELS`
- block 211: `ext:contracts/_text.py:RETINAL_CENTER_SIGMA`
- block 212: `ext:contracts/_text.py:RETINAL_SURROUND_MULT`
- block 213: `ext:contracts/_text.py:RHO_CHANNEL_TARGET`
- block 214: `ext:contracts/_text.py:SETTLE_MAX_ITERS`
- block 215: `ext:contracts/_text.py:SETTLE_STABILITY_EPS`
- block 216: `ext:contracts/_text.py:SIMPLE_CELL_GAIN`
- block 217: `ext:contracts/_text.py:SIMPLE_PHASE_SNR_MIN`
- block 218: `ext:contracts/_text.py:SIMPLE_SNR_FLOOR`
- block 219: `ext:contracts/_text.py:SPATIAL_CELL_MIN`
- block 220: `ext:contracts/_text.py:SPINE_IDENTITY_UNIFIED`
- block 221: `ext:contracts/_text.py:SYM_AXIS_UNDEFINED_BIN`
- block 222: `ext:contracts/_text.py:SYM_FOLD_THRESHOLD`
- block 223: `ext:contracts/_text.py:SYM_ISOTROPIC_SPREAD`
- block 224: `ext:contracts/_text.py:SYM_N_AXES`
- block 225: `ext:contracts/_text.py:SYM_RESAMPLE_N`
- block 226: `ext:contracts/_text.py:SYM_TAU`
- block 227: `ext:contracts/_text.py:TEXTURE_BOUNDARY_GABOR`
- block 228: `ext:contracts/_text.py:TEXTURE_MIN_WINDOW`
- block 229: `ext:contracts/_text.py:THETA_ACT_FLOOR`
- block 230: `ext:contracts/_text.py:THETA_ACT_MAX`
- block 231: `ext:contracts/_text.py:THETA_CHANNEL_BASE_INIT`
- block 232: `ext:contracts/_text.py:THETA_CHANNEL_MAX`
- block 233: `ext:contracts/_text.py:THETA_CHANNEL_MIN`
- block 234: `ext:contracts/_text.py:THETA_CONTOUR_EDGE`
- block 235: `ext:contracts/_text.py:THETA_SURROUND_SUPPRESS`
- block 236: `ext:contracts/_text.py:VIEWGRAPH_DROP_CLASSES`
- block 237: `ext:contracts/_text.py:_INIT_FLAG_VALUES`
- block 238: `ext:contracts/concept_graph.py:ConceptGraph`
- block 239: `ext:contracts/digests.py:settings_digest`
- block 240: `ext:contracts/digests.py:source_digest`
- block 241: `ext:contracts/graph_types.py:Subgraph`
- block 242: `ext:contracts/graph_types.py:anchor_positions_for`
- block 243: `ext:contracts/graph_types.py:edge_params_for`
- block 244: `ext:contracts/hashing.py:_detection_sort_key`
- block 245: `ext:contracts/hashing.py:_node_signature_hash`
- block 246: `ext:contracts/hashing.py:clamp`
- block 247: `ext:contracts/hashing.py:hash_64`
- block 248: `ext:contracts/hashing.py:hash_64_signed`
- block 249: `ext:contracts/hashing.py:serialize_bytes`
- block 250: `ext:contracts/hashing.py:serialize_float`
- block 251: `ext:contracts/hashing.py:serialize_int`
- block 252: `ext:contracts/hashing.py:serialize_set`
- block 253: `ext:contracts/hashing.py:serialize_tuple`
- block 254: `ext:contracts/hashing.py:serialize_value`
- block 255: `ext:contracts/junction_families.py:JUNCTION_FAMILY_EXTENSIONS`
- block 256: `ext:contracts/place_key.py:is_place_lens`
- block 257: `ext:contracts/place_key.py:place_layer_on`
- block 258: `ext:contracts/place_key.py:salted_sig_hash`
- block 259: `ext:contracts/place_key.py:sig_hash_of`
- block 260: `ext:contracts/population.py:PopAxis`
- block 261: `ext:contracts/population.py:mixture_bins`
- block 262: `ext:contracts/population.py:population_centre_bins`
- block 263: `ext:contracts/population.py:soft_bump_bins`
- block 264: `ext:contracts/population.py:soft_bump_from_value`
- block 265: `ext:contracts/quantize.py:_MAX_BINS`
- block 266: `ext:contracts/quantize.py:_aang`
- block 267: `ext:contracts/quantize.py:_opens_toward`
- block 268: `ext:contracts/quantize.py:_q_linear_safe`
- block 269: `ext:contracts/quantize.py:_q_signed`
- block 270: `ext:contracts/quantize.py:_q_unsigned`
- block 271: `ext:contracts/quantize.py:carrier_to_tangent`
- block 272: `ext:contracts/quantize.py:q_linear`
- block 273: `ext:contracts/registries.py:ABSENT`
- block 274: `ext:contracts/registries.py:CIRCULAR_CYCLE_LENGTHS`
- block 275: `ext:contracts/registries.py:CONSTITUTIONAL_RANGES`
- block 276: `ext:contracts/registries.py:GABOR_NSF`
- block 277: `ext:contracts/registries.py:GABOR_NT`
- block 278: `ext:contracts/registries.py:POPULATION_AXES`
- block 279: `ext:contracts/registries.py:POPULATION_SLOTS`
- block 280: `ext:contracts/registries.py:SLOT_WEIGHT_PRIORS`
- block 281: `ext:contracts/registries.py:_verify_circular_ranges`
- block 282: `ext:contracts/registries.py:b1_class_name`
- block 283: `ext:contracts/registries.py:b1_slot_layout`
- block 284: `ext:contracts/registries.py:b4_class_name`
- block 285: `ext:contracts/registries.py:get_population_axes`
- block 286: `ext:contracts/registries.py:is_absent`
- block 287: `ext:contracts/registries.py:population_axis`
- block 288: `ext:contracts/registries.py:population_for_bins`
- block 289: `ext:contracts/registries.py:population_for_slot_value`
- block 290: `ext:contracts/registries.py:population_from_named_vectors`
- block 291: `ext:contracts/registries.py:population_from_values`
- block 292: `ext:contracts/registries.py:population_slot_vector`
- block 293: `ext:contracts/registries.py:population_values_in_span`
- block 294: `ext:contracts/registries.py:quantise`
- block 295: `ext:contracts/registries.py:slot_axes`
- block 296: `ext:contracts/registries.py:slot_spec`
- block 297: `ext:contracts/schema.py:UNKNOWN`
- block 298: `ext:contracts/slots.py:orientation_theta`
- block 299: `ext:contracts/slots.py:orientation_theta_radians`
- block 300: `ext:contracts/slots.py:slot_names`
- block 301: `ext:contracts/slots.py:slot_slice`
- block 302: `ext:contracts/slots.py:slot_value`
- block 303: `ext:contracts/spatial.py:SpatialHash`
- block 304: `ext:contracts/spatial.py:_pos_dist`
- block 305: `ext:contracts/types.py:Detection`
- block 306: `ext:contracts/types.py:EdgeType`
- block 307: `ext:contracts/types.py:TypedSignature`
- block 308: `ext:contracts/types.py:serialize_detection`
- block 309: `ext:enclosure/interior_field.py:interior_field_for`
- block 310: `ext:enclosure/interior_field.py:interior_weighted_sample`
- block 311: `caller:orchestrator/runner.py:18`
- block 312: `caller:orchestrator/runner.py:202`
- block 313: `caller:orchestrator/runner.py:568`
- block 314: `caller:scripts/inspect_channels.py:1`
- block 315: `caller:scripts/inspect_channels.py:277`
- block 316: `caller:scripts/make_xray_z8b.py:383`
- block 317: `caller:scripts/pc_eval_build_f.py:200`
- block 318: `caller:scripts/pc_eval_build_f.py:239`
- block 319: `caller:scripts/pc_eval_build_h.py:220`
- block 320: `caller:scripts/pc_eval_build_h.py:274`
- block 321: `caller:scripts/pc_eval_build_i.py:557`
- block 322: `caller:scripts/pc_eval_video.py:381`
- block 323: `caller:scripts/pc_eval_video.py:658`
- block 324: `caller:channels_placemap/continuity.py:400`
- block 325: `caller:channels_placemap/placemap.py:1`
- block 326: `caller:channels_placemap/placemap.py:77`
- block 327: `caller:channels_placemap/placemap.py:110`
- block 328: `caller:channels_placemap/placemap_frame.py:5`
- block 329: `caller:channels_placemap/placemap_frame.py:43`
- block 330: `caller:channels_placemap/placemap_frame.py:308`
- block 331: `caller:channels_placemap/placemap_readouts.py:98`
- block 332: `caller:channels_placemap/placemap_v2_precompute.py:61`
- block 333: `caller:channels_placemap/placemap_v2_precompute.py:202`
- block 334: `caller:channels_placemap/placemap_v2_precompute.py:287`
- block 335: `caller:consensus/consensus.py:1`
- block 336: `caller:consensus/consensus.py:70`
- block 337: `caller:consensus/consensus.py:110`
- block 338: `caller:contours_ownership/chain_flanks.py:128`
- block 339: `caller:contours_ownership/chain_flanks.py:161`
- block 340: `caller:contours_ownership/chain_flanks.py:267`
- block 341: `caller:contours_ownership/contour_field.py:57`
- block 342: `caller:contours_ownership/contour_field.py:270`
- block 343: `caller:contours_ownership/contour_field.py:406`
- block 344: `caller:contours_ownership/contour_structure.py:7`
- block 345: `caller:contours_ownership/contour_structure.py:116`
- block 346: `caller:contours_ownership/contour_structure.py:494`
- block 347: `caller:contracts/m70_digests.py:1`
- block 348: `caller:contracts/m70_digests.py:23`
- block 349: `caller:diagnostics_eval/evaluation.py:424`
- block 350: `caller:enclosure/interior_field.py:575`
- block 351: `caller:enclosure/interior_field.py:616`
- block 352: `caller:motion_ego_rigidity/tracking_view.py:4`
- block 353: `caller:motion_ego_rigidity/tracking_view.py:52`
- block 354: `caller:motion_ego_rigidity/tracking_view.py:447`
- block 355: `caller:similarity_scoring/recognition.py:40`
- block 356: `__PINS__`

### `contours_ownership/polar.py:1-172`

```python
"""Polar boundary fragments and outline measurements."""
from __future__ import annotations

import math

def _axial_wrap_sf(x: float) -> float:
    return (x + math.pi / 2.0) % math.pi - math.pi / 2.0

def signed_menger(p1, p2, p3, c) -> float:
    """Menger curvature 4A/(abc); + when the arc bends TOWARD reference point c.
    Traversal-direction independent. NOTE: c = object centroid is a shortcut for
    'object interior'; pass a figure-side reference (see inside_points) for
    non-convex objects."""
    a = math.hypot(p2[0]-p1[0], p2[1]-p1[1]); b = math.hypot(p3[0]-p2[0], p3[1]-p2[1])
    d = math.hypot(p3[0]-p1[0], p3[1]-p1[1])
    if a < 1e-9 or b < 1e-9 or d < 1e-9:
        return 0.0
    turn = (p2[0]-p1[0])*(p3[1]-p2[1]) - (p2[1]-p1[1])*(p3[0]-p2[0])
    side = (p3[0]-p1[0])*(c[1]-p1[1]) - (p3[1]-p1[1])*(c[0]-p1[0])
    s = ((turn > 0) - (turn < 0)) * ((side > 0) - (side < 0))
    return 2.0 * abs(turn) / (a * b * d) * s

def _arc_split(poly, target):
    """Cut at exact host-arc distances, independent of vertex sampling.

    Fragment boundaries interpolate within segments, retaining interior
    vertices. The short terminal remainder follows the historical half-length
    admission rule. Each accepted piece has at least three points.
    """
    if len(poly) < 2 or target <= 0:
        return []
    frags, cur, acc = [], [poly[0]], 0.0
    for end in poly[1:]:
        start = cur[-1]
        remaining = math.hypot(end[0] - start[0], end[1] - start[1])
        while remaining > 1e-12 and acc + remaining >= target:
            fraction = (target - acc) / remaining
            cut = (start[0] + fraction * (end[0] - start[0]),
                   start[1] + fraction * (end[1] - start[1]))
            cur.append(cut)
            if len(cur) == 2:
                cur.insert(1, ((cur[0][0] + cut[0]) / 2, (cur[0][1] + cut[1]) / 2))
            frags.append(cur)
            cur, acc, start = [cut], 0.0, cut
            remaining = math.hypot(end[0] - start[0], end[1] - start[1])
        if remaining > 1e-12:
            cur.append(end)
            acc += remaining
    if acc >= 0.5 * target:
        if len(cur) == 2:
            cur.insert(1, ((cur[0][0] + cur[-1][0]) / 2,
                           (cur[0][1] + cur[-1][1]) / 2))
        frags.append(cur)
    return frags


def _arc_mid(fr):
    lengths = [math.hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(fr, fr[1:])]
    total = sum(lengths)
    half, travelled = total / 2.0, 0.0
    for a, b, length in zip(fr, fr[1:], lengths):
        if travelled + length >= half and length > 0:
            t = (half - travelled) / length
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])), total
        travelled += length
    return fr[-1], total


def polar_boundary_fragments(contours, frag_frac=0.35, kappa_cap=8.0, min_points=12,
                             center=None, inside_points=None):
    """Pasupathy & Connor object-centred fragments from association-field contours.
    center: optional (x,y) overriding the vertex centroid C_obj.
    inside_points: optional {contour_idx: (x,y)} figure-side reference used ONLY
    for the curvature sign. Bins: kappa 0..8 (zero-centred, 4 = straight), theta 0..23
    (circular), r 0..7, tangent-vs-radial 0..7."""
    polys = []
    for ci, c in enumerate(contours):
        pl = c.get("polyline")
        if pl and len(pl) >= min_points:
            points = [(float(x), float(y)) for x, y in pl]
            if c.get("is_closed"):
                if points[0] == points[-1]:
                    points.pop()
                # A translation-equivariant, deterministic seam and direction.
                seam = min(range(len(points)), key=lambda i: points[i])
                points = points[seam:] + points[:seam]
                if points[-1] < points[1]:
                    points = [points[0]] + list(reversed(points[1:]))
                points.append(points[0])
            polys.append((ci, points))
    pts = [p for _, pl in polys for p in pl]
    # [D5/CO-R14 decision] The gate was a GLOBAL point count
    # (< 2*min_points summed over ALL contours), which starved a
    # small object entirely: one eligible 12-23pt contour produced
    # zero fragments (measured: a 16pt closed ring -> []).  The
    # per-contour min_points filter above and the R < 1e-6
    # degeneracy gate below already bound what reaches here, so
    # the global count gate is dropped -- any eligible contour
    # fragments on its own scale.
    # [R5/CO-14] NOTE: this is the CO-14 gate decision (the D5
    # commit mislabelled it CO-R14).  The remaining CO-14 item --
    # the GLOBAL (cx, cy, R) polar host frame, where a distant
    # object shifts host polar bins -- is explicitly DEFERRED to
    # F4; it is unchanged here.
    if not polys:
        return [], {}
    cx, cy = center if center is not None else (sum(p[0] for p in pts)/len(pts),
                                                sum(p[1] for p in pts)/len(pts))
    dist = sorted(math.hypot(p[0]-cx, p[1]-cy) for p in pts)
    R = dist[int(0.9 * (len(dist) - 1))]
    if R < 1e-6:
        return [], {}
    target, S, out = max(4.0, frag_frac * R), math.asinh(kappa_cap), []
    for ci, pl in polys:
        ref = (inside_points or {}).get(ci, (cx, cy))
        # Fragment scale belongs to its host, not all the other contours in
        # the image. Adding a distant object must not repartition this host.
        hx = sum(p[0] for p in pl) / len(pl)
        hy = sum(p[1] for p in pl) / len(pl)
        radii = sorted(math.hypot(p[0] - hx, p[1] - hy) for p in pl)
        host_r = radii[int(0.9 * (len(radii) - 1))]
        host_target = max(4.0, frag_frac * host_r)
        arc_start = 0.0
        for k, fr in enumerate(_arc_split(pl, host_target)):
            (mid, arc), p0, p1 = _arc_mid(fr), fr[0], fr[-1]
            kappa_n = signed_menger(p0, mid, p1, ref) * R
            kc = max(-kappa_cap, min(kappa_cap, kappa_n))
            kb = float(max(0, min(8, int(round(math.asinh(kc) / S * 4.0)) + 4)))
            th = math.atan2(mid[1]-cy, mid[0]-cx) % (2.0 * math.pi)
            tb = float(int(round(th / (2.0 * math.pi) * 24)) % 24)
            rr = math.hypot(mid[0]-cx, mid[1]-cy) / R
            rb = float(min(7, max(0, int(min(rr, 1.0) * 8.0))))
            tvr = abs(_axial_wrap_sf(math.atan2(p1[1]-p0[1], p1[0]-p0[0]) - th))
            vb = float(min(7, int(tvr / (math.pi / 2.0) * 8.0)))
            # [STAGE 6 / R1] the chord direction itself (axial).  `tvr` below
            # keeps only its ABSOLUTE difference from the radial angle, so
            # theta and tvr leave two candidate tangents (theta +/- tvr); the
            # attachment relation needs the one that was measured.
            chord = math.atan2(p1[1]-p0[1], p1[0]-p0[0]) % math.pi
            out.append({"contour": ci, "frag": k, "mid": mid, "arc": arc, "kappa_n": kappa_n,
                        "tangent": chord,
                        "theta": th, "r": rr, "bins": (kb, tb, rb, vb),
                        # [GRADED POPULATION] The CONTINUOUS values of the
                        # four graded slots, so the emitter can build the
                        # population from the pre-quantisation measurement
                        # instead of echoing the bin: the asinh-compressed
                        # signed curvature (the same compression the level
                        # uses, so the bump and the bin agree), the polar
                        # angle, the normalised radius and the
                        # tangent-vs-radial angle.
                        "kappa_c": (math.asinh(kc) / S) if S > 0 else 0.0,
                        "theta_c": th,
                        "r_c": rr,
                        "tvr_c": tvr, "host_arc_start": arc_start,
                        "host_arc_end": arc_start + arc})
            arc_start += arc
    return out, {"center": (cx, cy), "R": R, "target_len": target}



# [ITEM 4] Moved verbatim from perception/contours.py (thin-shim split; nothing deleted).
def _angle_diff(a: float, b: float) -> float:
    """Signed shortest angular difference a − b, in (−π, π]."""
    d = (a - b) % (2.0 * math.pi)
    if d > math.pi:
        d -= 2.0 * math.pi
    return d

def _axial_angle_diff(a: float, b: float) -> float:
    """Absolute shortest distance between two axial angles (mod pi)."""
    d = abs((a % math.pi) - (b % math.pi))
    return min(d, math.pi - d)

```

### `fixed_features/__init__.py:1-1`

```python
"""Single-view perception and graph construction, independent of recognition."""

```

### `fixed_features/_anchors.py:1-199`

```python
"""[M36/AUDIT-C2] ONE ANCHOR NAMESPACE PER LOOKUP.

An anchor is only meaningful INSIDE the band of the layer that minted it, and the
bands are disjoint by construction:

===========================  =========================================
producer                     alpha
===========================  =========================================
field-tiling (Color,         ``u``, the region id (0 .. a few hundred)
Texture, Orientation)
CONTOUR_PEAK                 ``PEAK_ANCHOR_BASE + i``                  (1e9 + i)
BorderOwnership              the fragment's CONTOUR_PEAK anchor        (1e9 + i)
PEAK_CHAIN                   ``PEAK_ANCHOR_BASE + CHAIN_ANCHOR_OFFSET + k``
Corner                       ``PEAK_ANCHOR_BASE + CORNER_ANCHOR_OFFSET + k``
===========================  =========================================

`PEAK_ANCHOR_BASE` is 1e9, `CHAIN_ANCHOR_OFFSET` is 1e5 and a frame has < 100
peaks, so a chain anchor (1e9 + 100000 + k) can NEVER equal a peak anchor
(1e9 + i < 1e9 + 100) or a region id.  Two consumers looked up across the bands:

* `SurfaceLens` used the PEAK_CHAIN anchor for `bo_by`, `color_by` and `tex_by`
  -- three different namespaces, and all three lookups miss on every row
  (measured: 0 hits in 21 chain rows; `bo_field` empty, `c_det`/`t_det` None, so
  every Surface fell through to the fallback material and the shape bin).
* `ContourLens` used an ORIENTATION anchor (a region id) for `bo_by_anchor`,
  which is keyed by PEAK_CHAIN/fragment anchors -- every row `continue`d before
  the ownership test.

This module resolves each lookup through its PRODUCER's namespace: a chain's own
member peaks (its `rho` member roles) for BorderOwnership, and the nearest
region-keyed detection by position for the field-tiling layers.  Every resolution
is COUNTED in `ANCHOR_RESOLUTION` so a zero-hit lookup is visible rather than
silent.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import contracts._text as P

#: hits/misses per consumer, for a test or a report to read.
ANCHOR_RESOLUTION: Dict[str, Dict[str, int]] = defaultdict(
    lambda: {"hit": 0, "miss": 0})

_PEAK_BASE = int(getattr(P, "PEAK_ANCHOR_BASE", 1000000000))
_CHAIN_OFF = int(getattr(P, "CHAIN_ANCHOR_OFFSET", 100000))
_CORNER_OFF = int(getattr(P, "CORNER_ANCHOR_OFFSET", 200000))


def _count(name: str, hit: bool) -> None:
    ANCHOR_RESOLUTION[name]["hit" if hit else "miss"] += 1


def peak_band(anchor: Any) -> bool:
    """True when `anchor` is a CONTOUR_PEAK / BorderOwnership anchor."""
    return (isinstance(anchor, int) and not isinstance(anchor, bool)
            and _PEAK_BASE <= anchor < _PEAK_BASE + _CHAIN_OFF)


def chain_band(anchor: Any) -> bool:
    return (isinstance(anchor, int) and not isinstance(anchor, bool)
            and _PEAK_BASE + _CHAIN_OFF <= anchor < _PEAK_BASE + _CORNER_OFF)


def region_band(anchor: Any) -> bool:
    """True when `anchor` is a field-tiling region id (a small non-negative int)."""
    return (isinstance(anchor, int) and not isinstance(anchor, bool)
            and 0 <= anchor < _PEAK_BASE)


def chain_member_peaks(det: Any) -> List[int]:
    """The peak anchors a PEAK_CHAIN detection names in its `rho` member roles."""
    out: List[int] = []
    for role in getattr(det, "rho", ()) or ():
        try:
            name, target = role[0], role[1]
        except (TypeError, IndexError):
            continue
        target_key = _typed_anchor_key(target)
        if name == "member" and peak_band(target_key):
            out.append(int(target_key))
    return out


def _typed_anchor_key(anchor: Any) -> Any:
    """Unwrap the canonical 4-tuple role anchor (id, surface, region, label).

    Only that typed shape is unwrapped; tuple anchors that are themselves map
    keys (keypoint ('kp', ...), segment (u, idx)) are returned unchanged.
    """
    if (isinstance(anchor, tuple) and len(anchor) == 4
            and isinstance(anchor[0], int) and isinstance(anchor[1], int)
            and isinstance(anchor[2], int)):
        return anchor[0]
    return anchor


def _position(anchor_positions: Optional[Dict[Any, Any]], anchor: Any
              ) -> Optional[Tuple[float, float]]:
    if not anchor_positions or anchor is None:
        return None
    pos = anchor_positions.get(anchor)
    if pos is None:
        key = _typed_anchor_key(anchor)
        if key is not anchor:
            pos = anchor_positions.get(key)
        if pos is None:
            return None
    try:
        return float(pos[0]), float(pos[1])
    except (TypeError, IndexError, ValueError):
        return None


def nearest(dets: Sequence[Any], pos: Optional[Tuple[float, float]],
            anchor_positions: Optional[Dict[Any, Any]],
            name: str = "nearest") -> Optional[Any]:
    """The detection whose own anchor position is nearest `pos`.

    A spatial join, which is the only well-defined translation between the
    region-keyed band and the peak-keyed band: the region a fragment's material
    is read from is the region its centroid falls in, i.e. the nearest one.
    """
    if pos is None or not dets:
        _count(name, False)
        return None
    best = None
    best_d = float("inf")
    for det in dets:
        p = _position(anchor_positions, getattr(det, "alpha", None))
        if p is None:
            continue
        d = math.hypot(p[0] - pos[0], p[1] - pos[1])
        if d < best_d:
            best_d, best = d, det
    _count(name, best is not None)
    return best


def nearest_all(dets: Sequence[Any], pos: Optional[Tuple[float, float]],
                anchor_positions: Optional[Dict[Any, Any]],
                name: str = "nearest_all") -> List[Any]:
    """Every detection at the nearest occupied position (ties kept together)."""
    if pos is None or not dets:
        _count(name, False)
        return []
    by_pos: Dict[Tuple[float, float], List[Any]] = defaultdict(list)
    best_d = float("inf")
    for det in dets:
        p = _position(anchor_positions, getattr(det, "alpha", None))
        if p is None:
            continue
        d = math.hypot(p[0] - pos[0], p[1] - pos[1])
        if d < best_d - 1e-9:
            best_d = d
        by_pos[p].append(det)
    if not by_pos:
        _count(name, False)
        return []
    out: List[Any] = []
    for p, group in by_pos.items():
        if abs(math.hypot(p[0] - pos[0], p[1] - pos[1]) - best_d) <= 1e-6:
            out.extend(group)
    _count(name, bool(out))
    return out


def bo_for_chain(det: Any,
                 bo_by: Dict[Any, List[Any]],
                 anchor_positions: Optional[Dict[Any, Any]] = None,
                 bo_dets: Optional[Iterable[Any]] = None) -> List[Any]:
    """The BorderOwnership rows that belong to a PEAK_CHAIN, by MEMBERSHIP.

    Primary: every member peak the chain names, looked up in the peak band.
    Fallback (a chain whose rho carries no member roles): the BorderOwnership
    rows at the position nearest the chain's own anchor.
    """
    out: List[Any] = []
    for peak in chain_member_peaks(det):
        out.extend(bo_by.get(peak, ()))
    if out:
        _count("surface.bo", True)
        return out
    if bo_dets is None:
        bo_dets = [d for group in bo_by.values() for d in group]
    pos = _position(anchor_positions, getattr(det, "alpha", None))
    out = nearest_all(list(bo_dets), pos, anchor_positions, name="surface.bo")
    return out


def bo_for_region(region_anchor: Any,
                  bo_dets: Sequence[Any],
                  anchor_positions: Optional[Dict[Any, Any]],
                  name: str = "contour.bo") -> Optional[Any]:
    """The BorderOwnership row nearest a region-anchored detection."""
    pos = _position(anchor_positions, region_anchor)
    return nearest(list(bo_dets), pos, anchor_positions, name=name)

```
