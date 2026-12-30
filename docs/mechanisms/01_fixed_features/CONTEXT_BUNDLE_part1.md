# CONTEXT BUNDLE — 01_fixed_features

HEAD: 4aa0033896452e0720f45a47e645ea8fc9f2d096  (commit date 2026-12-30)

## Owned files (primary ownership)

- `dynamics/settle.py` (50 lines)
- `lenses/__init__.py` (1 lines)
- `lenses/corner_lens.py` (239 lines)
- `lenses/derived_base.py` (260 lines)
- `mechanisms/fixed_features/__init__.py` (1 lines)
- `mechanisms/fixed_features/_anchors.py` (203 lines)
- `mechanisms/fixed_features/base.py` (2540 lines)
- `mechanisms/fixed_features/build.py` (496 lines)
- `mechanisms/fixed_features/cache.py` (78 lines)
- `mechanisms/fixed_features/chain_lens.py` (445 lines)
- `mechanisms/fixed_features/derived_common.py` (1217 lines)
- `mechanisms/fixed_features/filters.py` (465 lines)
- `mechanisms/fixed_features/frontend.py` (85 lines)
- `mechanisms/fixed_features/higher.py` (191 lines)
- `mechanisms/fixed_features/keypoints.py` (719 lines)
- `mechanisms/fixed_features/local_difference.py` (665 lines)
- `mechanisms/fixed_features/noise_floor.py` (47 lines)
- `mechanisms/fixed_features/observation.py` (205 lines)
- `mechanisms/fixed_features/observation_2d.py` (1563 lines)
- `mechanisms/fixed_features/peak_lens.py` (99 lines)
- `mechanisms/fixed_features/recipe.py` (33 lines)
- `mechanisms/fixed_features/rich.py` (1446 lines)
- `mechanisms/fixed_features/v2.py` (2245 lines)
- `mechanisms/fixed_features/v4.py` (1725 lines)
- `perception/polar.py` (159 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:dynamics/settle.py`
- block 3: `owned:lenses/__init__.py`
- block 4: `owned:lenses/corner_lens.py`
- block 5: `owned:lenses/derived_base.py`
- block 6: `owned:mechanisms/fixed_features/__init__.py`
- block 7: `owned:mechanisms/fixed_features/_anchors.py`
- block 8: `owned:mechanisms/fixed_features/base.py`
- block 9: `owned:mechanisms/fixed_features/build.py`
- block 10: `owned:mechanisms/fixed_features/cache.py`
- block 11: `owned:mechanisms/fixed_features/chain_lens.py`
- block 12: `owned:mechanisms/fixed_features/derived_common.py`
- block 13: `owned:mechanisms/fixed_features/filters.py`
- block 14: `owned:mechanisms/fixed_features/frontend.py`
- block 15: `owned:mechanisms/fixed_features/higher.py`
- block 16: `owned:mechanisms/fixed_features/keypoints.py`
- block 17: `owned:mechanisms/fixed_features/local_difference.py`
- block 18: `owned:mechanisms/fixed_features/noise_floor.py`
- block 19: `owned:mechanisms/fixed_features/observation.py`
- block 20: `owned:mechanisms/fixed_features/observation_2d.py`
- block 21: `owned:mechanisms/fixed_features/peak_lens.py`
- block 22: `owned:mechanisms/fixed_features/recipe.py`
- block 23: `owned:mechanisms/fixed_features/rich.py`
- block 24: `owned:mechanisms/fixed_features/v2.py`
- block 25: `owned:mechanisms/fixed_features/v4.py`
- block 26: `owned:perception/polar.py`
- block 27: `ext:mechanisms/contours_ownership/chain_flanks.py:chain_flank_fields`
- block 28: `ext:mechanisms/contours_ownership/chain_flanks.py:flank_signature_slots`
- block 29: `ext:mechanisms/contours_ownership/chain_flanks.py:planes_from_rgb`
- block 30: `ext:mechanisms/contours_ownership/chain_flanks.py:texture_flank_evidence`
- block 31: `ext:mechanisms/contours_ownership/chain_formation.py:continuous_orientations`
- block 32: `ext:mechanisms/contours_ownership/chain_formation.py:form_chains`
- block 33: `ext:mechanisms/contours_ownership/chain_polylines.py:chain_is_closed`
- block 34: `ext:mechanisms/contours_ownership/chain_polylines.py:chain_polylines`
- block 35: `ext:mechanisms/contours_ownership/chain_polylines.py:order_ring_positions`
- block 36: `ext:mechanisms/contours_ownership/fragment_ownership.py:fragment_ownership_records`
- block 37: `ext:mechanisms/contours_ownership/ownership.py:ownership_signed`
- block 38: `ext:mechanisms/contracts/_text.py:B18_NOISE_FLOOR`
- block 39: `ext:mechanisms/contracts/_text.py:B18_SIGMA0`
- block 40: `ext:mechanisms/contracts/_text.py:B18_SURROUND_RATIO`
- block 41: `ext:mechanisms/contracts/_text.py:B18_W_CENTER`
- block 42: `ext:mechanisms/contracts/_text.py:B18_W_SURROUND`
- block 43: `ext:mechanisms/contracts/_text.py:B1_HIST_CLAMP`
- block 44: `ext:mechanisms/contracts/_text.py:B1_NORM_SIGMA`
- block 45: `ext:mechanisms/contracts/_text.py:B1_NORM_SIGMA_THETA`
- block 46: `ext:mechanisms/contracts/_text.py:B1_PHASE_ACROSS_SIGMA`
- block 47: `ext:mechanisms/contracts/_text.py:B1_PHASE_R_MIN`
- block 48: `ext:mechanisms/contracts/_text.py:B2_COS_SIGMA_SF`
- block 49: `ext:mechanisms/contracts/_text.py:BETA_F_CHANNEL`
- block 50: `ext:mechanisms/contracts/_text.py:BINDER_COMPLETE_POSITION_MAP`
- block 51: `ext:mechanisms/contracts/_text.py:BO_COLOR_WEIGHT`
- block 52: `ext:mechanisms/contracts/_text.py:BO_CUE_SCALE`
- block 53: `ext:mechanisms/contracts/_text.py:BO_CURVATURE_WEIGHT`
- block 54: `ext:mechanisms/contracts/_text.py:BO_FRAGMENT_OWNERSHIP_ENABLED`
- block 55: `ext:mechanisms/contracts/_text.py:BO_GRAVITY_SCALE`
- block 56: `ext:mechanisms/contracts/_text.py:BO_GRAVITY_WEIGHT`
- block 57: `ext:mechanisms/contracts/_text.py:BO_RICHNESS_FALLBACK`
- block 58: `ext:mechanisms/contracts/_text.py:BO_TEXTURE_BIN_MAX`
- block 59: `ext:mechanisms/contracts/_text.py:BO_TEXTURE_WEIGHT`
- block 60: `ext:mechanisms/contracts/_text.py:CHAIN_ANCHOR_OFFSET`
- block 61: `ext:mechanisms/contracts/_text.py:CHROMATIC_ORIENTED_BANK`
- block 62: `ext:mechanisms/contracts/_text.py:COLOR_ACHROMATIC_EPS`
- block 63: `ext:mechanisms/contracts/_text.py:COLOR_BY_BINS`
- block 64: `ext:mechanisms/contracts/_text.py:COLOR_BY_WEIGHT`
- block 65: `ext:mechanisms/contracts/_text.py:COLOR_CONTRAST_RADIUS`
- block 66: `ext:mechanisms/contracts/_text.py:COLOR_HUE_BINS`
- block 67: `ext:mechanisms/contracts/_text.py:COLOR_ILLUM_FRAC`
- block 68: `ext:mechanisms/contracts/_text.py:COLOR_LOG_OPPONENT_ALPHA_LM`
- block 69: `ext:mechanisms/contracts/_text.py:COLOR_LOG_OPPONENT_ALPHA_S`
- block 70: `ext:mechanisms/contracts/_text.py:COLOR_LUM_BINS`
- block 71: `ext:mechanisms/contracts/_text.py:COLOR_RETINEX_SIGMA_COARSE_RATIO`
- block 72: `ext:mechanisms/contracts/_text.py:COLOR_RETINEX_SIGMA_FINE_RATIO`
- block 73: `ext:mechanisms/contracts/_text.py:COLOR_RG_BINS`
- block 74: `ext:mechanisms/contracts/_text.py:COLOR_SAT_BINS`
- block 75: `ext:mechanisms/contracts/_text.py:COLOR_SAT_SCALE`
- block 76: `ext:mechanisms/contracts/_text.py:CONTENT_CELL_ENERGY_FLOOR`
- block 77: `ext:mechanisms/contracts/_text.py:CONTENT_CELL_ENERGY_FRAC`
- block 78: `ext:mechanisms/contracts/_text.py:CONTENT_KEYPOINT_SEP_PX`
- block 79: `ext:mechanisms/contracts/_text.py:CONTENT_NODE_MAX_PER_KIND`
- block 80: `ext:mechanisms/contracts/_text.py:CONTENT_WINDOW_ENERGY_FRAC`
- block 81: `ext:mechanisms/contracts/_text.py:CONTENT_WINDOW_MAX_PX`
- block 82: `ext:mechanisms/contracts/_text.py:CONTOUR_CORNER_TURN_FRAC`
- block 83: `ext:mechanisms/contracts/_text.py:CONTOUR_FRAGMENT_KAPPA_CAP`
- block 84: `ext:mechanisms/contracts/_text.py:CONTOUR_FRAGMENT_LEN_FRAC`
- block 85: `ext:mechanisms/contracts/_text.py:CONTOUR_GEOM_BAND_BINS`
- block 86: `ext:mechanisms/contracts/_text.py:CONTOUR_N_SEQ`
- block 87: `ext:mechanisms/contracts/_text.py:CONTOUR_SEQ_LEVELS`
- block 88: `ext:mechanisms/contracts/_text.py:CONTOUR_SPINE_MAP`
- block 89: `ext:mechanisms/contracts/_text.py:CONTOUR_TOTAL_TURN_MAX`
- block 90: `ext:mechanisms/contracts/_text.py:CORNER_ANCHOR_OFFSET`
- block 91: `ext:mechanisms/contracts/_text.py:CORNER_MIN_TURN`
- block 92: `ext:mechanisms/contracts/_text.py:CURVE_COMPLEX_TEMPLATE_BINS`
- block 93: `ext:mechanisms/contracts/_text.py:DELTA_CHANNEL_HYST`
- block 94: `ext:mechanisms/contracts/_text.py:DENSE_NORMALISER`
- block 95: `ext:mechanisms/contracts/_text.py:DIVISIVE_ANISO_POOL_RADIUS`
- block 96: `ext:mechanisms/contracts/_text.py:DIVISIVE_POOL_SIGMA`
- block 97: `ext:mechanisms/contracts/_text.py:DIVISIVE_SIGMA`
- block 98: `ext:mechanisms/contracts/_text.py:DIVISIVE_SIGMA_SF`
- block 99: `ext:mechanisms/contracts/_text.py:DIVISIVE_SIGMA_THETA`
- block 100: `ext:mechanisms/contracts/_text.py:DIVISIVE_W_CROSS`
- block 101: `ext:mechanisms/contracts/_text.py:DIVISIVE_W_SPATIAL`
- block 102: `ext:mechanisms/contracts/_text.py:ENDSTOP_DOUBLE_RATIO`
- block 103: `ext:mechanisms/contracts/_text.py:ENDSTOP_ENERGY_FRAC`
- block 104: `ext:mechanisms/contracts/_text.py:ENDSTOP_EPS`
- block 105: `ext:mechanisms/contracts/_text.py:ENDSTOP_FLANK_KAPPA`
- block 106: `ext:mechanisms/contracts/_text.py:ENDSTOP_NMS_MULT`
- block 107: `ext:mechanisms/contracts/_text.py:ENDSTOP_RIM_FRAC`
- block 108: `ext:mechanisms/contracts/_text.py:EPSILON`
- block 109: `ext:mechanisms/contracts/_text.py:ETA_CTX_CHANNEL`
- block 110: `ext:mechanisms/contracts/_text.py:ETA_FAT_CHANNEL`
- block 111: `ext:mechanisms/contracts/_text.py:FE_KEYPOINTS`
- block 112: `ext:mechanisms/contracts/_text.py:FE_PLACE_LAYER`
- block 113: `ext:mechanisms/contracts/_text.py:FE_SOFT_CHANNEL_GATE`
- block 114: `ext:mechanisms/contracts/_text.py:FE_SOFT_GATE_BAND`
- block 115: `ext:mechanisms/contracts/_text.py:FE_SOFT_GATE_CENTRE_SHIFT`
- block 116: `ext:mechanisms/contracts/_text.py:FE_SOFT_GATE_NOISE_FLOOR`
- block 117: `ext:mechanisms/contracts/_text.py:FE_SOFT_GATE_PERCENTILE`
- block 118: `ext:mechanisms/contracts/_text.py:FE_SUBPIXEL_GABOR_ANCHOR`
- block 119: `ext:mechanisms/contracts/_text.py:FE_SUBPIXEL_PEAK_POS`
- block 120: `ext:mechanisms/contracts/_text.py:FFT_KERNEL_THRESHOLD`
- block 121: `ext:mechanisms/contracts/_text.py:GABOR_ASPECT`
- block 122: `ext:mechanisms/contracts/_text.py:GABOR_COMPLEX_POOL_RF_FRAC`
- block 123: `ext:mechanisms/contracts/_text.py:GABOR_COMPLEX_POOL_SIGMA_THETA`
- block 124: `ext:mechanisms/contracts/_text.py:GABOR_KERNEL_MAX`
- block 125: `ext:mechanisms/contracts/_text.py:GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`
- block 126: `ext:mechanisms/contracts/_text.py:GABOR_N_SF`
- block 127: `ext:mechanisms/contracts/_text.py:GABOR_N_THETA`
- block 128: `ext:mechanisms/contracts/_text.py:GABOR_SF_MAX`
- block 129: `ext:mechanisms/contracts/_text.py:GABOR_SF_MIN`
- block 130: `ext:mechanisms/contracts/_text.py:GABOR_SIGMA_X_FRAC`
- block 131: `ext:mechanisms/contracts/_text.py:GREY_FORM`
- block 132: `ext:mechanisms/contracts/_text.py:HIGHER_LENS_ENABLED`
- block 133: `ext:mechanisms/contracts/_text.py:ILLUMINANT_TOP_FRAC`
- block 134: `ext:mechanisms/contracts/_text.py:ILLUSORY_ANGLE_TOL_RAD`
- block 135: `ext:mechanisms/contracts/_text.py:ILLUSORY_MAX_CANDIDATES`
- block 136: `ext:mechanisms/contracts/_text.py:INTERIOR_PROBE_PX`
- block 137: `ext:mechanisms/contracts/_text.py:JUNCTION_ARM_CLUSTER_TOL`
- block 138: `ext:mechanisms/contracts/_text.py:JUNCTION_COLLINEAR_TOL`
- block 139: `ext:mechanisms/contracts/_text.py:JUNCTION_FAMILY_SPLIT`
- block 140: `ext:mechanisms/contracts/_text.py:JUNCTION_SATURATION_ARMS`
- block 141: `ext:mechanisms/contracts/_text.py:JUNCTION_STAR_TOL`
- block 142: `ext:mechanisms/contracts/_text.py:KAPPA_CHANNEL_THETA`
- block 143: `ext:mechanisms/contracts/_text.py:KAPPA_CONTOUR_CONTINUITY`
- block 144: `ext:mechanisms/contracts/_text.py:KAPPA_C_CHANNEL`
- block 145: `ext:mechanisms/contracts/_text.py:KAPPA_ILLUSORY_MAX_GAP`
- block 146: `ext:mechanisms/contracts/_text.py:KAPPA_JUNCTION_RADIUS`
- block 147: `ext:mechanisms/contracts/_text.py:KAPPA_R_CHANNEL`
- block 148: `ext:mechanisms/contracts/_text.py:KAPPA_SURROUND_SUPPRESS`
- block 149: `ext:mechanisms/contracts/_text.py:KP_ANISOTROPY_RATIO`
- block 150: `ext:mechanisms/contracts/_text.py:KP_GRADED_POPULATION`
- block 151: `ext:mechanisms/contracts/_text.py:KP_GRADED_SIMILARITY`
- block 152: `ext:mechanisms/contracts/_text.py:KP_GRADED_VARIANT`
- block 153: `ext:mechanisms/contracts/_text.py:KP_NOISE_FLOOR_K`
- block 154: `ext:mechanisms/contracts/_text.py:LENS_ANCHOR_RESOLUTION`
- block 155: `ext:mechanisms/contracts/_text.py:LENS_AREA_FROM_SHAPE`
- block 156: `ext:mechanisms/contracts/_text.py:LENS_POOL_NORMALIZE`
- block 157: `ext:mechanisms/contracts/_text.py:LENS_POOL_PRIOR_MASS`
- block 158: `ext:mechanisms/contracts/_text.py:LUM_ADAPT_A`
- block 159: `ext:mechanisms/contracts/_text.py:LUM_ADAPT_FRAC`
- block 160: `ext:mechanisms/contracts/_text.py:LUM_ADAPT_L0`
- block 161: `ext:mechanisms/contracts/_text.py:MAX_M_PREV_SIZE`
- block 162: `ext:mechanisms/contracts/_text.py:MIN_PYRAMID_DIM`
- block 163: `ext:mechanisms/contracts/_text.py:OBSERVATION_RETINEX_ON_SPARSE`
- block 164: `ext:mechanisms/contracts/_text.py:ORIENTATION_ANCHOR_FOLLOW_RF_RATIO`
- block 165: `ext:mechanisms/contracts/_text.py:ORIENTATION_ANCHOR_RF_FRAC`
- block 166: `ext:mechanisms/contracts/_text.py:ORIENTATION_ANCHOR_WINDOW_FRAC`
- block 167: `ext:mechanisms/contracts/_text.py:ORIENTATION_ANGLE_RELATION_KAPPA`
- block 168: `ext:mechanisms/contracts/_text.py:ORIENTATION_ANGLE_RELATION_SIGMA_THETA`
- block 169: `ext:mechanisms/contracts/_text.py:ORIENTATION_C50`
- block 170: `ext:mechanisms/contracts/_text.py:ORIENTATION_CONTRAST_BINS`
- block 171: `ext:mechanisms/contracts/_text.py:ORIENTATION_ELONG_SKIP`
- block 172: `ext:mechanisms/contracts/_text.py:ORIENTATION_GRADIENT_MIN`
- block 173: `ext:mechanisms/contracts/_text.py:ORIENTATION_MIN_RESPONSE`
- block 174: `ext:mechanisms/contracts/_text.py:ORIENTATION_N_CONTRAST`
- block 175: `ext:mechanisms/contracts/_text.py:ORIENTATION_N_ELONG`
- block 176: `ext:mechanisms/contracts/_text.py:ORIENTATION_N_THETA`
- block 177: `ext:mechanisms/contracts/_text.py:ORIENTATION_PHASE_BINS`
- block 178: `ext:mechanisms/contracts/_text.py:ORIENTATION_PIXEL_ANCHORS`
- block 179: `ext:mechanisms/contracts/_text.py:ORIENTATION_RICH_MARGINAL_BINS`
- block 180: `ext:mechanisms/contracts/_text.py:ORIENTATION_SEGMENT_ARC_MAX`
- block 181: `ext:mechanisms/contracts/_text.py:ORIENTATION_SEGMENT_MAX_PER_REGION`
- block 182: `ext:mechanisms/contracts/_text.py:ORIENTATION_SEGMENT_MIN_ARC`
- block 183: `ext:mechanisms/contracts/_text.py:ORIENTATION_SEGMENT_MIN_POLYLINE`
- block 184: `ext:mechanisms/contracts/_text.py:ORIENTATION_SEGMENT_N_ARC`
- block 185: `ext:mechanisms/contracts/_text.py:ORIENTATION_SEGMENT_N_POS`
- block 186: `ext:mechanisms/contracts/_text.py:ORIENTATION_SEGMENT_TARGET_N`
- block 187: `ext:mechanisms/contracts/_text.py:ORIENTATION_SPINE_EXTRA`
- block 188: `ext:mechanisms/contracts/_text.py:ORIENTATION_SPINE_WIRED`
- block 189: `ext:mechanisms/contracts/_text.py:PEAK_ANCHOR_BASE`
- block 190: `ext:mechanisms/contracts/_text.py:POLARITY_ON_THRESHOLD`
- block 191: `ext:mechanisms/contracts/_text.py:PRESENCE_EMA_BETA`
- block 192: `ext:mechanisms/contracts/_text.py:PYRAMID_N_LEVELS`
- block 193: `ext:mechanisms/contracts/_text.py:Q_T`
- block 194: `ext:mechanisms/contracts/_text.py:REGION_SHAPE_AREA_BINS`
- block 195: `ext:mechanisms/contracts/_text.py:REGION_SHAPE_ASPECT_BINS`
- block 196: `ext:mechanisms/contracts/_text.py:REGION_SHAPE_CURV_BINS`
- block 197: `ext:mechanisms/contracts/_text.py:REGION_SHAPE_HIST_LEVELS`
- block 198: `ext:mechanisms/contracts/_text.py:RETINAL_CENTER_SIGMA`
- block 199: `ext:mechanisms/contracts/_text.py:RETINAL_SURROUND_MULT`
- block 200: `ext:mechanisms/contracts/_text.py:RHO_CHANNEL_TARGET`
- block 201: `ext:mechanisms/contracts/_text.py:SETTLE_MAX_ITERS`
- block 202: `ext:mechanisms/contracts/_text.py:SETTLE_STABILITY_EPS`
- block 203: `ext:mechanisms/contracts/_text.py:SIMPLE_CELL_GAIN`
- block 204: `ext:mechanisms/contracts/_text.py:SIMPLE_PHASE_SNR_MIN`
- block 205: `ext:mechanisms/contracts/_text.py:SIMPLE_SNR_FLOOR`
- block 206: `ext:mechanisms/contracts/_text.py:SPATIAL_CELL_MIN`
- block 207: `ext:mechanisms/contracts/_text.py:SPINE_IDENTITY_UNIFIED`
- block 208: `ext:mechanisms/contracts/_text.py:SYM_AXIS_UNDEFINED_BIN`
- block 209: `ext:mechanisms/contracts/_text.py:SYM_FOLD_THRESHOLD`
- block 210: `ext:mechanisms/contracts/_text.py:SYM_ISOTROPIC_SPREAD`
- block 211: `ext:mechanisms/contracts/_text.py:SYM_N_AXES`
- block 212: `ext:mechanisms/contracts/_text.py:SYM_RESAMPLE_N`
- block 213: `ext:mechanisms/contracts/_text.py:SYM_TAU`
- block 214: `ext:mechanisms/contracts/_text.py:TEXTURE_BOUNDARY_GABOR`
- block 215: `ext:mechanisms/contracts/_text.py:TEXTURE_MIN_WINDOW`
- block 216: `ext:mechanisms/contracts/_text.py:THETA_ACT_FLOOR`
- block 217: `ext:mechanisms/contracts/_text.py:THETA_ACT_MAX`
- block 218: `ext:mechanisms/contracts/_text.py:THETA_CHANNEL_BASE_INIT`
- block 219: `ext:mechanisms/contracts/_text.py:THETA_CHANNEL_MAX`
- block 220: `ext:mechanisms/contracts/_text.py:THETA_CHANNEL_MIN`
- block 221: `ext:mechanisms/contracts/_text.py:THETA_CONTOUR_EDGE`
- block 222: `ext:mechanisms/contracts/_text.py:THETA_SURROUND_SUPPRESS`
- block 223: `ext:mechanisms/contracts/_text.py:VIEWGRAPH_DROP_CLASSES`
- block 224: `ext:mechanisms/contracts/concept_graph.py:ConceptGraph`
- block 225: `ext:mechanisms/contracts/digests.py:settings_digest`
- block 226: `ext:mechanisms/contracts/digests.py:source_digest`
- block 227: `ext:mechanisms/contracts/graph_types.py:Subgraph`
- block 228: `ext:mechanisms/contracts/graph_types.py:anchor_positions_for`
- block 229: `ext:mechanisms/contracts/graph_types.py:edge_params_for`
- block 230: `ext:mechanisms/contracts/hashing.py:_detection_sort_key`
- block 231: `ext:mechanisms/contracts/hashing.py:_node_signature_hash`
- block 232: `ext:mechanisms/contracts/hashing.py:clamp`
- block 233: `ext:mechanisms/contracts/hashing.py:hash_64`
- block 234: `ext:mechanisms/contracts/hashing.py:hash_64_signed`
- block 235: `ext:mechanisms/contracts/hashing.py:serialize_bytes`
- block 236: `ext:mechanisms/contracts/hashing.py:serialize_float`
- block 237: `ext:mechanisms/contracts/hashing.py:serialize_int`
- block 238: `ext:mechanisms/contracts/hashing.py:serialize_set`
- block 239: `ext:mechanisms/contracts/hashing.py:serialize_tuple`
- block 240: `ext:mechanisms/contracts/hashing.py:serialize_value`
- block 241: `ext:mechanisms/contracts/junction_families.py:JUNCTION_FAMILY_EXTENSIONS`
- block 242: `ext:mechanisms/contracts/place_key.py:is_place_lens`
- block 243: `ext:mechanisms/contracts/place_key.py:place_layer_on`
- block 244: `ext:mechanisms/contracts/place_key.py:salted_sig_hash`
- block 245: `ext:mechanisms/contracts/place_key.py:sig_hash_of`
- block 246: `ext:mechanisms/contracts/population.py:PopAxis`
- block 247: `ext:mechanisms/contracts/population.py:mixture_bins`
- block 248: `ext:mechanisms/contracts/population.py:population_centre_bins`
- block 249: `ext:mechanisms/contracts/population.py:soft_bump_bins`
- block 250: `ext:mechanisms/contracts/population.py:soft_bump_from_value`
- block 251: `ext:mechanisms/contracts/quantize.py:_MAX_BINS`
- block 252: `ext:mechanisms/contracts/quantize.py:_aang`
- block 253: `ext:mechanisms/contracts/quantize.py:_opens_toward`
- block 254: `ext:mechanisms/contracts/quantize.py:_q_linear_safe`
- block 255: `ext:mechanisms/contracts/quantize.py:_q_signed`
- block 256: `ext:mechanisms/contracts/quantize.py:_q_unsigned`
- block 257: `ext:mechanisms/contracts/quantize.py:carrier_to_tangent`
- block 258: `ext:mechanisms/contracts/quantize.py:q_linear`
- block 259: `ext:mechanisms/contracts/registries.py:ABSENT`
- block 260: `ext:mechanisms/contracts/registries.py:CIRCULAR_CYCLE_LENGTHS`
- block 261: `ext:mechanisms/contracts/registries.py:CONSTITUTIONAL_RANGES`
- block 262: `ext:mechanisms/contracts/registries.py:GABOR_NSF`
- block 263: `ext:mechanisms/contracts/registries.py:GABOR_NT`
- block 264: `ext:mechanisms/contracts/registries.py:POPULATION_AXES`
- block 265: `ext:mechanisms/contracts/registries.py:POPULATION_SLOTS`
- block 266: `ext:mechanisms/contracts/registries.py:SLOT_WEIGHT_PRIORS`
- block 267: `ext:mechanisms/contracts/registries.py:_verify_circular_ranges`
- block 268: `ext:mechanisms/contracts/registries.py:b1_class_name`
- block 269: `ext:mechanisms/contracts/registries.py:b1_slot_layout`
- block 270: `ext:mechanisms/contracts/registries.py:b4_class_name`
- block 271: `ext:mechanisms/contracts/registries.py:get_population_axes`
- block 272: `ext:mechanisms/contracts/registries.py:is_absent`
- block 273: `ext:mechanisms/contracts/registries.py:population_axis`
- block 274: `ext:mechanisms/contracts/registries.py:population_for_bins`
- block 275: `ext:mechanisms/contracts/registries.py:population_for_slot_value`
- block 276: `ext:mechanisms/contracts/registries.py:population_from_named_vectors`
- block 277: `ext:mechanisms/contracts/registries.py:population_from_values`
- block 278: `ext:mechanisms/contracts/registries.py:population_slot_vector`
- block 279: `ext:mechanisms/contracts/registries.py:population_values_in_span`
- block 280: `ext:mechanisms/contracts/registries.py:quantise`
- block 281: `ext:mechanisms/contracts/registries.py:slot_axes`
- block 282: `ext:mechanisms/contracts/registries.py:slot_spec`
- block 283: `ext:mechanisms/contracts/schema.py:UNKNOWN`
- block 284: `ext:mechanisms/contracts/slots.py:orientation_theta`
- block 285: `ext:mechanisms/contracts/slots.py:orientation_theta_radians`
- block 286: `ext:mechanisms/contracts/slots.py:slot_names`
- block 287: `ext:mechanisms/contracts/slots.py:slot_slice`
- block 288: `ext:mechanisms/contracts/slots.py:slot_value`
- block 289: `ext:mechanisms/contracts/spatial.py:SpatialHash`
- block 290: `ext:mechanisms/contracts/spatial.py:_pos_dist`
- block 291: `ext:mechanisms/contracts/types.py:Detection`
- block 292: `ext:mechanisms/contracts/types.py:EdgeType`
- block 293: `ext:mechanisms/contracts/types.py:TypedSignature`
- block 294: `ext:mechanisms/contracts/types.py:serialize_detection`
- block 295: `ext:mechanisms/enclosure/interior_field.py:interior_field_for`
- block 296: `ext:mechanisms/enclosure/interior_field.py:interior_weighted_sample`
- block 297: `ext:perception/contour_field.py:field_fingerprint`
- block 298: `ext:perception/contour_field.py:field_from_luminance`
- block 299: `ext:perception/contour_field.py:front_end_scale`
- block 300: `ext:perception/contour_field.py:v1_responses`
- block 301: `ext:perception/contour_peak.py:peaks_to_contour_peak_detections`
- block 302: `ext:perception/contour_structure.py:_detect_t_junctions`
- block 303: `ext:perception/contour_structure.py:_detect_vertex_junctions`
- block 304: `ext:perception/contour_structure.py:_extract_association_field_contours`
- block 305: `ext:perception/contour_structure.py:_front_end_scale`
- block 306: `ext:perception/contour_structure.py:_local_edge_at`
- block 307: `ext:perception/depth.py:_extract_member_anchors`
- block 308: `ext:perception/depth.py:spatial_clustering`
- block 309: `caller:mechanisms/orchestrator/runner.py:18`
- block 310: `caller:mechanisms/orchestrator/runner.py:183`
- block 311: `caller:mechanisms/orchestrator/runner.py:528`
- block 312: `caller:scripts/inspect_channels.py:1`
- block 313: `caller:scripts/inspect_channels.py:254`
- block 314: `caller:scripts/make_xray_z8b.py:383`
- block 315: `caller:scripts/pc_eval_build_f.py:200`
- block 316: `caller:scripts/pc_eval_build_f.py:239`
- block 317: `caller:scripts/pc_eval_build_h.py:220`
- block 318: `caller:scripts/pc_eval_build_h.py:274`
- block 319: `caller:scripts/pc_eval_build_i.py:557`
- block 320: `caller:scripts/pc_eval_video.py:374`
- block 321: `caller:scripts/pc_eval_video.py:651`
- block 322: `caller:lenses/base.py:1`
- block 323: `caller:lenses/derived_common.py:1`
- block 324: `caller:mechanisms/channels_placemap/continuity.py:289`
- block 325: `caller:mechanisms/channels_placemap/placemap.py:1`
- block 326: `caller:mechanisms/channels_placemap/placemap.py:71`
- block 327: `caller:mechanisms/channels_placemap/placemap.py:144`
- block 328: `caller:mechanisms/channels_placemap/placemap_frame.py:257`
- block 329: `caller:mechanisms/channels_placemap/placemap_readouts.py:63`
- block 330: `caller:mechanisms/channels_placemap/placemap_v2_precompute.py:60`
- block 331: `caller:mechanisms/channels_placemap/placemap_v2_precompute.py:164`
- block 332: `caller:mechanisms/channels_placemap/placemap_v2_precompute.py:254`
- block 333: `caller:mechanisms/consensus/consensus.py:1`
- block 334: `caller:mechanisms/consensus/consensus.py:70`
- block 335: `caller:mechanisms/consensus/consensus.py:106`
- block 336: `caller:mechanisms/contours_ownership/chain_flanks.py:105`
- block 337: `caller:mechanisms/contours_ownership/chain_flanks.py:138`
- block 338: `caller:mechanisms/contours_ownership/chain_flanks.py:230`
- block 339: `caller:mechanisms/contracts/m70_digests.py:1`
- block 340: `caller:mechanisms/contracts/m70_digests.py:23`
- block 341: `caller:mechanisms/diagnostics_eval/evaluation.py:424`
- block 342: `caller:mechanisms/enclosure/interior_field.py:443`
- block 343: `caller:mechanisms/enclosure/interior_field.py:484`
- block 344: `caller:mechanisms/motion_ego_rigidity/tracking_view.py:3`
- block 345: `caller:mechanisms/motion_ego_rigidity/tracking_view.py:51`
- block 346: `caller:mechanisms/motion_ego_rigidity/tracking_view.py:412`
- block 347: `caller:mechanisms/similarity_scoring/recognition.py:40`
- block 348: `caller:perception/contour_structure.py:7`
- block 349: `caller:perception/contour_structure.py:196`
- block 350: `caller:perception/contour_structure.py:544`
- block 351: `caller:perception/filters.py:1`
- block 352: `caller:perception/noise_floor.py:1`
- block 353: `__PINS__`

### `dynamics/settle.py:1-50`

```python
"""Coarse-to-fine settling of image detections."""
from __future__ import annotations

from dataclasses import dataclass

import parameters as P
from lenses.base import LensExecutor


@dataclass(frozen=True)
class _FrameAnchors:
    entity_indices: range
    t: int = 0


class SettleLoop:
    """Refine fine-scale detections, updating presence once per presentation."""

    def __init__(self):
        self.lenses = LensExecutor()

    def step(self, t, obs, *, anchor_positions=None):
        coarse_obs = obs.at_scale(P.PYRAMID_N_LEVELS - 1)
        if coarse_obs is not obs and coarse_obs is not None:
            coarse_anchors = _FrameAnchors(range(coarse_obs.num_atoms()))
            # Preserve the coarse pass's lens state updates, without writing
            # coarse anchors into the fine-scale position map or changing presence.
            self.lenses.run_all(coarse_anchors, coarse_obs, t - 1,
                                update_homeostasis=False, anchor_positions={})

        anchors = _FrameAnchors(range(obs.num_atoms()), t)
        prev_dets = detections = set()
        # The former hypothesis stability was always 1 on the image route.
        threshold = 1.0 - P.SETTLE_STABILITY_EPS
        for iteration in range(P.SETTLE_MAX_ITERS):
            detections = set(self.lenses.run_all(
                anchors, obs, t, update_homeostasis=iteration == 0,
                anchor_positions=anchor_positions))
            if iteration > 0 and 1.0 > threshold and _det_stability(prev_dets, detections) > threshold:
                break
            prev_dets = detections
        return detections


def _det_stability(prev, curr):
    if not prev and not curr:
        return 1.0
    a = {hash(d) for d in prev}
    b = {hash(d) for d in curr}
    return len(a & b) / max(len(a | b), 1)

```

### `lenses/__init__.py:1-1`

```python
"""Perceptual lens implementations; import individual layers as needed."""

```

### `lenses/corner_lens.py:1-239`

```python
"""lenses/corner_lens.py -- [Phase 1] CornerLens.

Emits one CORNER typed node per LOCAL TURN-ANGLE EXTREMUM along a boundary
chain. This is the corners arm of the Phase 1 singular-point representation:
junctions (`JunctionLens`) and end-stops (`EndStoppedLens`) already exist as
typed nodes; corners existed only as `CONTOUR` slot 5 (`corner_count_bin`), a
summary, never a node.

DERIVED FROM THE CONTINUOUS FIELD + CHAIN RELATIONS, NOT THE SHOCK GRAPH. The
lens reads the PEAK_CHAIN detections that `ChainLens` formed from the
continuous contour field's peaks (perception/chain_formation.form_chains) and
walks each chain's member order; a corner is a member whose tangent turn to its
chain neighbours is at least as sharp as both of theirs (a turn-ANGLE extremum)
and exceeds `CORNER_MIN_TURN`. Nothing here touches the dead shock structure.

Signature (arity 4, registered in core/registries.py):
    0 turn_mag_bin   graded 0..7   |signed turn| over [0, pi]
    1 orient_bin     circular 12   corner-bisector orientation over [0, pi)
    2 prom_bin       graded 0..7   local prominence over [0, pi/2]
    3 scale_bin      graded 0..7   corner arm length / (8 * extraction_scale)

The anchor scheme mirrors the peak/chain one: the corner anchor is derived from
its emission ordinal, so any consumer can compute it, and it lives in the same
far-above-the-pipeline band (`PEAK_ANCHOR_BASE + CORNER_ANCHOR_OFFSET + k`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import parameters as P
from core.hashing import _detection_sort_key, clamp
from core.registries import population_from_values
from core.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from lenses.derived_base import HigherLens
from perception.chain_polylines import (
    chain_is_closed,
    order_ring_positions,
)

K_CORNER = "Corner"
CLASS_CORNER = "CORNER"
RELATION_CORNER = "CORNER_PROFILE"

#: slot 1 is a circular orientation axis with a 12-bin cycle over [0, pi).
N_ORIENT_BINS = 12
#: graded slot bin count (slots 0, 2, 3).
N_GRADED_BINS = 8
#: Arm length that fills the top scale bin, in wavelengths.
CORNER_FULL_ARM_WAVELENGTHS = 8.0


def _clip_bin(value: float, n_bins: int, lo: float, hi: float) -> int:
    """Clip `value` into [lo, hi] and floor-bin it into n_bins slots."""
    if not math.isfinite(value) or hi <= lo:
        return 0
    v = min(hi, max(lo, value))
    q = int(math.floor((v - lo) / ((hi - lo) / float(n_bins))))
    return min(n_bins - 1, max(0, q))


def _corner_anchor(ordinal: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(P.CORNER_ANCHOR_OFFSET) + int(ordinal)


def _turn_and_bisector(a: Tuple[float, float],
                       b: Tuple[float, float],
                       c: Tuple[float, float]) -> Tuple[float, float]:
    """(signed turn, bisector orientation) at vertex b.

    `signed_turn` is the angle from the incoming step (a->b) to the outgoing
    step (b->c) in (-pi, pi]; `bisector` is the orientation of the external
    angle bisector (the direction a corner "opens" toward) folded onto
    [0, pi). A straight vertex has an ill-defined bisector, so it falls back
    to the tangent direction rotated +90 deg; its turn is ~0 and it is not a
    corner anyway.
    """
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0, 0.0
    turn = math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)
    # External-angle bisector: from b toward a, plus from b toward c.
    e1x, e1y = -v1x / n1, -v1y / n1
    e2x, e2y = v2x / n2, v2y / n2
    bx, by = e1x + e2x, e1y + e2y
    bn = math.hypot(bx, by)
    if bn < 1e-9:
        bx, by = -v1y / n1, v1x / n1
    return turn, math.atan2(by, bx) % math.pi


class CornerLens(HigherLens):
    """[Phase 1] Boundary corners as typed nodes (chain turn extrema)."""

    def __init__(self) -> None:
        super().__init__()

    def get_diagnostics(self) -> Dict[str, int]:
        diag = super().get_diagnostics()
        diag["emitted_total"] = self._emitted_total
        diag["candidates_evaluated"] = self._candidates_evaluated
        return diag

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[Tuple[Tuple[float, float, float, float], ...]] = None,
        observation: Any = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if not anchor_positions or not current_detections:
            return []
        chains = sorted(current_detections.get("PEAK_CHAIN", ()),
                        key=_detection_sort_key)
        if not chains:
            return []

        min_turn = float(P.CORNER_MIN_TURN)
        emitted: List[Detection] = []
        ordinal = 0
        for det in chains:
            members = [r[1] for r in (getattr(det, "rho", ()) or ())
                       if len(r) >= 2 and r[0] == "member"]
            pts: List[Tuple[float, float]] = []
            ok = True
            for m in members:
                p = anchor_positions.get(m)
                if p is None or len(p) < 2:
                    ok = False
                    break
                pts.append((float(p[0]), float(p[1])))
            if not ok or len(pts) < 3:
                continue
            self._candidates_evaluated += 1

            q = getattr(getattr(det, "sigma", None), "quantized", None) or ()
            closed = chain_is_closed(det)
            n = len(pts)
            if closed:
                # [F5] A closed chain's members arrive in INDEX order -- a
                # zig-zag through the ring -- so every turn computed on
                # them described the member numbering, not the contour.
                # The traversal order is recovered from the geometry.
                order = order_ring_positions(pts, list(range(n)),
                                      link_order=list(range(n)))
                if order:
                    pts = [pts[i] for i in order]
                    members = [members[i] for i in order]
            if closed:
                idx_range = range(n)          # every member, wrapping
            else:
                idx_range = range(1, n - 1)   # endpoints have no both-sides turn

            turns: Dict[int, Tuple[float, float]] = {}
            for k in idx_range:
                a = pts[(k - 1) % n]
                b = pts[k % n]
                c = pts[(k + 1) % n]
                turns[k] = _turn_and_bisector(a, b, c)

            for k, (turn, bisector) in turns.items():
                mag = abs(turn)
                if mag < min_turn:
                    continue
                # Turn-ANGLE extremum: at least as sharp as BOTH chain
                # neighbours. Non-strict, so a regular polygon (all turns
                # equal) keeps every vertex as a corner while a vertex tucked
                # beside a sharper one is suppressed.
                prev = turns.get((k - 1) % n)[0] if closed or k - 1 in turns else None
                nxt = turns.get((k + 1) % n)[0] if closed or k + 1 in turns else None
                nb = [abs(v) for v in (prev, nxt) if v is not None]
                if nb and mag < max(nb):
                    continue
                prom = mag - (max(nb) if nb else 0.0)

                turn_bin = float(_clip_bin(mag, N_GRADED_BINS, 0.0, math.pi))
                orient_bin = float(
                    int(math.floor(bisector * N_ORIENT_BINS / math.pi))
                    % N_ORIENT_BINS)
                prom_bin = float(_clip_bin(prom, N_GRADED_BINS, 0.0, math.pi / 2.0))
                if extraction_scale > 0.0:
                    a = pts[(k - 1) % n]
                    b = pts[k % n]
                    c = pts[(k + 1) % n]
                    arm = min(math.hypot(b[0] - a[0], b[1] - a[1]),
                              math.hypot(c[0] - b[0], c[1] - b[1]))
                    arm_frac = arm / (CORNER_FULL_ARM_WAVELENGTHS * extraction_scale)
                    scale_bin = float(_clip_bin(arm_frac, N_GRADED_BINS, 0.0, 1.0))
                else:
                    arm_frac = 0.0
                    scale_bin = 0.0

                slots = (turn_bin, orient_bin, prom_bin, scale_bin)
                # [GRADED POPULATION] The population is built from the
                # CONTINUOUS measurements (the turn magnitude, the bisector
                # orientation, the prominence and the arm fraction), not from
                # the bins: the bins are the lookup key, the activity vector
                # carries the sub-bin position the bin throws away.
                pop = population_from_values("CORNER", (mag, bisector, prom,
                                                         arm_frac))
                anchor = _corner_anchor(ordinal)
                ordinal += 1
                b = pts[k % n]
                if isinstance(anchor_positions, dict):
                    anchor_positions[anchor] = (b[0], b[1])
                emitted.append(Detection(
                    k=K_CORNER,
                    source_layer=1,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_=CLASS_CORNER,
                        relation=RELATION_CORNER,
                        quantized=slots,
                        population=pop,
                    ),
                    alpha=anchor,
                    z=float(clamp(mag / math.pi, 0.0, 1.0)),
                    t=t,
                    rho=(("entity", anchor, 0, "+"),
                         ("chain", getattr(det, "alpha", None), 0, "+"),
                         ("vertex", members[k % n], int(k), "+")),
                ))

        self._emitted_total += len(emitted)
        return emitted


```

### `lenses/derived_base.py:1-260`

```python
"""lenses/derived_base.py -- extracted from derived.py
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import math

import numpy as np
from typing import Any, Dict, List, Optional, Tuple
import parameters as P
from core.hashing import (  # noqa: F401
    clamp,
    hash_64,
    serialize_int,
    serialize_tuple,
)
from core.quantize import (  # noqa: F401
    q_linear,
)
from lenses.derived_common import (  # noqa: F401
    compute_endstopped_map,
)
from core.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from core.registries import population_from_values  # noqa: F401

class HigherLens:
    """Base class for all higher lenses. Each subclass initializes its
    per-instance counters in __init__ and implements step()."""

    def __init__(self) -> None:
        self._emitted_total: int = 0
        self._skipped_no_position: int = 0
        self._skipped_no_content: int = 0
        self._skipped_no_color: int = 0
        self._skipped_no_size: int = 0
        self._skipped_no_component: int = 0
        # [PHASE F] Content detections excluded from Part pooling by the
        # BorderOwnership figure-ground gate (ground side of a boundary).
        self._skipped_ground_side: int = 0
        # [PHASE B] Step 5. Candidates that passed every structural pre-check
        # and so reached the signature/emission stage. This is the
        # diagnostic that distinguishes "the lens found nothing to work
        # with" (candidates == 0) from "the lens found candidates and threw
        # all of them away" (candidates > 0, emitted == 0) — the second is a
        # bug, the first is usually just a quiet scene.
        self._candidates_evaluated: int = 0

    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        update_homeostasis: bool = True,
        object_envelope: Optional[
            Tuple[float, float, float, float]
        ] = None,
        scale_level: int = 0,
    ) -> List[Detection]:
        raise NotImplementedError

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "emitted_total": self._emitted_total,
            "skipped_no_position": self._skipped_no_position,
            "skipped_no_content": self._skipped_no_content,
            "skipped_no_color": self._skipped_no_color,
            "skipped_no_size": self._skipped_no_size,
            "skipped_no_component": self._skipped_no_component,
            "skipped_ground_side": self._skipped_ground_side,
        }

class EndStoppedLens(HigherLens):
    """[D1] Hypercomplex (End-Stopped) Lens.
    Emits ENDSTOPPED detections at termination peaks."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._emitted_total = 0
        self._candidates_evaluated = 0

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[Tuple[Tuple[float, float, float, float], ...]] = None,
        observation: Any = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if observation is None:
            return []

        Eg = getattr(observation, "_gabor_complex", None)
        if Eg is None:
            return []

        thetas = getattr(observation, "_gabor_thetas", None)
        sfs = getattr(observation, "_gabor_sfs", None)
        if thetas is None or sfs is None:
            return []

        from scipy.ndimage import maximum_filter

        gmax = float(Eg.max()) if Eg.size > 0 else 0.0
        if gmax < 1e-6:
            return []

        # [M57 / 3.2] WHICH LENGTH WAS THE CONSTANT.  The end-stopped flank length is
        # `L_opt = kappa * GABOR_SIGMA_X_FRAC / sf`, i.e. it is already expressed in units of
        # the BANK's kernel, and the bank is built at `_front_end_scale(h, w)` -- so the FLANK
        # already tracks the frame and multiplying kappa by that scale again would make the
        # receptive field shrink as the image grows.
        #
        # The NMS WINDOW and the rim are the pixel quantities: `L_px = kappa * 3` is a constant
        # 4.5 px whatever the frame, so at 128 px the window suppressed a 3x3 region of an object
        # that occupies half the image, while at 512 it was a 4.5 px speck on an object ten times
        # larger and every ripple of the response survived.  Measured on one synthetic object at
        # 128/256/512 px, terminations per object: constant window 43 / 218 / 410 (2.0x more at
        # 512 than at 128); window scaled with the frame 266 / 218 / 146 (1.8x the other way);
        # window scaled and rim NOT scaled (the rim is a border guard, a pixel safety margin, not
        # a property of the object) 154 / 218 / 155.  That last one is the fix.
        _fe_scale = 1.0
        try:
            from perception.contour_field import front_end_scale as _fes
            _h, _w = int(Eg.shape[-2]), int(Eg.shape[-1])
            _fe_scale = float(_fes(_h, _w))
        except Exception:                                        # pragma: no cover - defensive
            _fe_scale = 1.0
        # THE NMS WINDOW AND THE RIM ARE DIFFERENT KINDS OF QUANTITY.  The window is how
        # far apart on the OBJECT two terminations must be, so it is the flank length times
        # the frame scale; the rim is a BORDER GUARD -- a safety margin from the pad band,
        # a pure pixel count -- so it is the flank length alone, unscaled.  Scaling both was
        # measured (one synthetic object at 128/256/512 px): 0.67 / 1.00 / 3.11 relative
        # terminations, i.e. it moved the problem instead of fixing it; the window alone
        # gives 1.22 / 1.00 / 0.67, and the two effects are what the combined 2.04 / 1.00 /
        # 1.41 was.  What remains is the discrete peak map (a 3 px window on a 512 px frame
        # cannot resolve the object's own 4-px-apart ripples), which this lens does not own:
        # the FIELD's peak extraction decides it.
        _kappa = float(P.ENDSTOP_FLANK_KAPPA)

        rel_s, rel_d, side = compute_endstopped_map(
            Eg, thetas, sfs, kappa=_kappa
        )

        energy_ok = Eg >= P.ENDSTOP_ENERGY_FRAC * gmax
        rel_best = np.where(rel_d >= P.ENDSTOP_DOUBLE_RATIO * rel_s, rel_d, rel_s)
        win = np.max(np.where(energy_ok, rel_best, -np.inf), axis=(0, 1))

        L_px = max(1.0, _kappa * 3.0)
        # the NMS window is in pixels on the OBJECT, so it is the flank length times the
        # frame's own scale (`_fe_scale` is 1.0 at the 256x256 reference).
        size = max(3, int(round(P.ENDSTOP_NMS_MULT * L_px * _fe_scale)))
        # [Audit] strict positivity: on a flat plateau win == 0 everywhere
        # satisfies >= the max filter and emitted z=0 detections with no
        # terminator contrast at all.
        peaks = (win > 0.0) & (win >= maximum_filter(win, size=size)) & energy_ok.any(axis=(0, 1))

        rim = int(round(P.ENDSTOP_RIM_FRAC * L_px))
        if rim > 0:
            peaks[:rim, :] = False
            peaks[-rim:, :] = False
            peaks[:, :rim] = False
            peaks[:, -rim:] = False

        emitted: List[Detection] = []
        n_theta = P.ORIENTATION_N_THETA
        nsf = len(sfs)
        ys, xs = np.nonzero(peaks)
        self._candidates_evaluated += len(ys)
        for y, x in zip(ys.tolist(), xs.tolist()):
            # [Audit] argmax over energy-qualified channels only (win
            # already masks with -inf; the raw rel_best argmax could
            # pick a low-energy channel with a higher ratio).
            channel = int(np.argmax(np.where(
                energy_ok[:, :, y, x], rel_best[:, :, y, x], -np.inf)))
            it, isf = divmod(channel, rel_best.shape[1])
            rel_s_v = float(rel_s[it, isf, y, x])
            rel_d_v = float(rel_d[it, isf, y, x])
            strength = max(rel_s_v, rel_d_v)
            if rel_d_v >= P.ENDSTOP_DOUBLE_RATIO * rel_s_v:
                ends = 0
            else:
                ends = 2 if int(side[it, isf, y, x]) > 0 else 1

            theta_bin = int(round((it / max(len(thetas), 1)) * n_theta)) % n_theta
            sf_bin = q_linear(float(isf), 8, 0.0, float(max(nsf - 1, 1)))
            strength_bin = q_linear(clamp(strength, 0.0, 1.0), 8, 0.0, 1.0)

            syn = hash_64(
                serialize_tuple([
                    serialize_int(y),
                    serialize_int(x),
                    serialize_int(it),
                    serialize_int(isf),
                ])
            )
            if anchor_positions is not None and isinstance(anchor_positions, dict):
                anchor_positions[syn] = (float(x), float(y))

            _es_slots = (
                float(theta_bin),
                float(sf_bin),
                float(ends),
                float(strength_bin),
            )
            # [GRADED POPULATION] Built from the CONTINUOUS measurements: the
            # terminator's orientation (in radians), the scale index
            # (normalised), the SIGNED open side (-1 open toward -a, +1
            # toward +a, 0 no end) and the end-stop strength. The bins stay
            # the lookup key.
            _es_pop = population_from_values(
                "ENDSTOPPED",
                ((it / max(len(thetas), 1)) * math.pi,
                 (isf / max(nsf - 1, 1)),
                 (0.0 if ends == 0 else (1.0 if ends == 2 else -1.0)),
                 float(clamp(strength, 0.0, 1.0))))
            emitted.append(
                Detection(
                    k="EndStopped",
                    source_layer=0,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_="ENDSTOPPED",
                        relation="LINE_TERMINATION",
                        quantized=_es_slots,
                        population=_es_pop,
                    ),
                    alpha=syn,
                    z=strength,
                    t=t,
                    rho=(("entity", syn, 0, "+"),),
                )
            )
        self._emitted_total += len(emitted)
        return emitted

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "candidates_evaluated": self._candidates_evaluated,
            "emitted_total": self._emitted_total,
        }


```

### `mechanisms/fixed_features/__init__.py:1-1`

```python
"""Single-view perception and graph construction, independent of recognition."""

```

### `mechanisms/fixed_features/_anchors.py:1-203`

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

import mechanisms.contracts._text as P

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


def reset_counts() -> None:
    ANCHOR_RESOLUTION.clear()

```
