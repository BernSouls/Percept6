# CONTEXT BUNDLE — 01_fixed_features

HEAD: ff444c3c6bceacf3475201118b9a468a97563655  (commit date 2026-12-30)

## Owned files (primary ownership)

- `dynamics/settle.py` (50 lines)
- `graph/__init__.py` (1 lines)
- `graph/build.py` (501 lines)
- `graph/cache.py` (78 lines)
- `graph/higher.py` (191 lines)
- `graph/observation.py` (205 lines)
- `graph/recipe.py` (33 lines)
- `lenses/__init__.py` (1 lines)
- `lenses/_anchors.py` (203 lines)
- `lenses/base.py` (2562 lines)
- `lenses/chain_lens.py` (449 lines)
- `lenses/corner_lens.py` (239 lines)
- `lenses/derived_base.py` (260 lines)
- `lenses/derived_common.py` (1224 lines)
- `lenses/keypoints.py` (719 lines)
- `lenses/peak_lens.py` (99 lines)
- `lenses/v2.py` (2280 lines)
- `lenses/v4.py` (1768 lines)
- `matching/m70/frontend.py` (85 lines)
- `perception/filters.py` (465 lines)
- `perception/local_difference.py` (665 lines)
- `perception/noise_floor.py` (47 lines)
- `perception/observation_2d.py` (1592 lines)
- `perception/polar.py` (159 lines)
- `perception/rich.py` (1461 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:dynamics/settle.py`
- block 3: `owned:graph/__init__.py`
- block 4: `owned:graph/build.py`
- block 5: `owned:graph/cache.py`
- block 6: `owned:graph/higher.py`
- block 7: `owned:graph/observation.py`
- block 8: `owned:graph/recipe.py`
- block 9: `owned:lenses/__init__.py`
- block 10: `owned:lenses/_anchors.py`
- block 11: `owned:lenses/base.py`
- block 12: `owned:lenses/chain_lens.py`
- block 13: `owned:lenses/corner_lens.py`
- block 14: `owned:lenses/derived_base.py`
- block 15: `owned:lenses/derived_common.py`
- block 16: `owned:lenses/keypoints.py`
- block 17: `owned:lenses/peak_lens.py`
- block 18: `owned:lenses/v2.py`
- block 19: `owned:lenses/v4.py`
- block 20: `owned:matching/m70/frontend.py`
- block 21: `owned:perception/filters.py`
- block 22: `owned:perception/local_difference.py`
- block 23: `owned:perception/noise_floor.py`
- block 24: `owned:perception/observation_2d.py`
- block 25: `owned:perception/polar.py`
- block 26: `owned:perception/rich.py`
- block 27: `ext:concept_graph.py:ConceptGraph`
- block 28: `ext:core/digests.py:settings_digest`
- block 29: `ext:core/digests.py:source_digest`
- block 30: `ext:core/graph_types.py:Subgraph`
- block 31: `ext:core/graph_types.py:anchor_positions_for`
- block 32: `ext:core/graph_types.py:edge_params_for`
- block 33: `ext:core/hashing.py:_detection_sort_key`
- block 34: `ext:core/hashing.py:_node_signature_hash`
- block 35: `ext:core/hashing.py:clamp`
- block 36: `ext:core/hashing.py:hash_64`
- block 37: `ext:core/hashing.py:hash_64_signed`
- block 38: `ext:core/hashing.py:serialize_bytes`
- block 39: `ext:core/hashing.py:serialize_float`
- block 40: `ext:core/hashing.py:serialize_int`
- block 41: `ext:core/hashing.py:serialize_set`
- block 42: `ext:core/hashing.py:serialize_tuple`
- block 43: `ext:core/hashing.py:serialize_value`
- block 44: `ext:core/junction_families.py:JUNCTION_FAMILY_EXTENSIONS`
- block 45: `ext:core/place_key.py:is_place_lens`
- block 46: `ext:core/place_key.py:place_layer_on`
- block 47: `ext:core/place_key.py:salted_sig_hash`
- block 48: `ext:core/place_key.py:sig_hash_of`
- block 49: `ext:core/population.py:PopAxis`
- block 50: `ext:core/population.py:mixture_bins`
- block 51: `ext:core/population.py:population_centre_bins`
- block 52: `ext:core/population.py:soft_bump_bins`
- block 53: `ext:core/population.py:soft_bump_from_value`
- block 54: `ext:core/quantize.py:_MAX_BINS`
- block 55: `ext:core/quantize.py:_aang`
- block 56: `ext:core/quantize.py:_opens_toward`
- block 57: `ext:core/quantize.py:_q_linear_safe`
- block 58: `ext:core/quantize.py:_q_signed`
- block 59: `ext:core/quantize.py:_q_unsigned`
- block 60: `ext:core/quantize.py:carrier_to_tangent`
- block 61: `ext:core/quantize.py:q_linear`
- block 62: `ext:core/registries.py:ABSENT`
- block 63: `ext:core/registries.py:CIRCULAR_CYCLE_LENGTHS`
- block 64: `ext:core/registries.py:CONSTITUTIONAL_RANGES`
- block 65: `ext:core/registries.py:GABOR_NSF`
- block 66: `ext:core/registries.py:GABOR_NT`
- block 67: `ext:core/registries.py:POPULATION_AXES`
- block 68: `ext:core/registries.py:POPULATION_SLOTS`
- block 69: `ext:core/registries.py:SLOT_WEIGHT_PRIORS`
- block 70: `ext:core/registries.py:_verify_circular_ranges`
- block 71: `ext:core/registries.py:b1_class_name`
- block 72: `ext:core/registries.py:b1_slot_layout`
- block 73: `ext:core/registries.py:b4_class_name`
- block 74: `ext:core/registries.py:get_population_axes`
- block 75: `ext:core/registries.py:is_absent`
- block 76: `ext:core/registries.py:population_axis`
- block 77: `ext:core/registries.py:population_for_bins`
- block 78: `ext:core/registries.py:population_for_slot_value`
- block 79: `ext:core/registries.py:population_from_named_vectors`
- block 80: `ext:core/registries.py:population_from_values`
- block 81: `ext:core/registries.py:population_slot_vector`
- block 82: `ext:core/registries.py:population_values_in_span`
- block 83: `ext:core/registries.py:quantise`
- block 84: `ext:core/registries.py:slot_axes`
- block 85: `ext:core/registries.py:slot_spec`
- block 86: `ext:core/schema.py:UNKNOWN`
- block 87: `ext:core/slots.py:orientation_theta`
- block 88: `ext:core/slots.py:orientation_theta_radians`
- block 89: `ext:core/slots.py:slot_names`
- block 90: `ext:core/slots.py:slot_slice`
- block 91: `ext:core/slots.py:slot_value`
- block 92: `ext:core/spatial.py:SpatialHash`
- block 93: `ext:core/spatial.py:_pos_dist`
- block 94: `ext:core/types.py:Detection`
- block 95: `ext:core/types.py:EdgeType`
- block 96: `ext:core/types.py:TypedSignature`
- block 97: `ext:core/types.py:serialize_detection`
- block 98: `ext:parameters/_text.py:B18_NOISE_FLOOR`
- block 99: `ext:parameters/_text.py:B18_SIGMA0`
- block 100: `ext:parameters/_text.py:B18_SURROUND_RATIO`
- block 101: `ext:parameters/_text.py:B18_W_CENTER`
- block 102: `ext:parameters/_text.py:B18_W_SURROUND`
- block 103: `ext:parameters/_text.py:B1_HIST_CLAMP`
- block 104: `ext:parameters/_text.py:B1_NORM_SIGMA`
- block 105: `ext:parameters/_text.py:B1_NORM_SIGMA_THETA`
- block 106: `ext:parameters/_text.py:B1_PHASE_ACROSS_SIGMA`
- block 107: `ext:parameters/_text.py:B1_PHASE_R_MIN`
- block 108: `ext:parameters/_text.py:B2_COS_SIGMA_SF`
- block 109: `ext:parameters/_text.py:BETA_F_CHANNEL`
- block 110: `ext:parameters/_text.py:BINDER_COMPLETE_POSITION_MAP`
- block 111: `ext:parameters/_text.py:BO_COLOR_WEIGHT`
- block 112: `ext:parameters/_text.py:BO_CUE_SCALE`
- block 113: `ext:parameters/_text.py:BO_CURVATURE_WEIGHT`
- block 114: `ext:parameters/_text.py:BO_FRAGMENT_OWNERSHIP_ENABLED`
- block 115: `ext:parameters/_text.py:BO_GRAVITY_SCALE`
- block 116: `ext:parameters/_text.py:BO_GRAVITY_WEIGHT`
- block 117: `ext:parameters/_text.py:BO_RICHNESS_FALLBACK`
- block 118: `ext:parameters/_text.py:BO_TEXTURE_BIN_MAX`
- block 119: `ext:parameters/_text.py:BO_TEXTURE_WEIGHT`
- block 120: `ext:parameters/_text.py:CHAIN_ANCHOR_OFFSET`
- block 121: `ext:parameters/_text.py:CHROMATIC_ORIENTED_BANK`
- block 122: `ext:parameters/_text.py:COLOR_ACHROMATIC_EPS`
- block 123: `ext:parameters/_text.py:COLOR_BY_BINS`
- block 124: `ext:parameters/_text.py:COLOR_BY_WEIGHT`
- block 125: `ext:parameters/_text.py:COLOR_CONTRAST_RADIUS`
- block 126: `ext:parameters/_text.py:COLOR_HUE_BINS`
- block 127: `ext:parameters/_text.py:COLOR_ILLUM_FRAC`
- block 128: `ext:parameters/_text.py:COLOR_LOG_OPPONENT_ALPHA_LM`
- block 129: `ext:parameters/_text.py:COLOR_LOG_OPPONENT_ALPHA_S`
- block 130: `ext:parameters/_text.py:COLOR_LUM_BINS`
- block 131: `ext:parameters/_text.py:COLOR_RETINEX_SIGMA_COARSE_RATIO`
- block 132: `ext:parameters/_text.py:COLOR_RETINEX_SIGMA_FINE_RATIO`
- block 133: `ext:parameters/_text.py:COLOR_RG_BINS`
- block 134: `ext:parameters/_text.py:COLOR_SAT_BINS`
- block 135: `ext:parameters/_text.py:COLOR_SAT_SCALE`
- block 136: `ext:parameters/_text.py:CONTENT_CELL_ENERGY_FLOOR`
- block 137: `ext:parameters/_text.py:CONTENT_CELL_ENERGY_FRAC`
- block 138: `ext:parameters/_text.py:CONTENT_KEYPOINT_SEP_PX`
- block 139: `ext:parameters/_text.py:CONTENT_NODE_MAX_PER_KIND`
- block 140: `ext:parameters/_text.py:CONTENT_WINDOW_ENERGY_FRAC`
- block 141: `ext:parameters/_text.py:CONTENT_WINDOW_MAX_PX`
- block 142: `ext:parameters/_text.py:CONTOUR_CORNER_TURN_FRAC`
- block 143: `ext:parameters/_text.py:CONTOUR_FRAGMENT_KAPPA_CAP`
- block 144: `ext:parameters/_text.py:CONTOUR_FRAGMENT_LEN_FRAC`
- block 145: `ext:parameters/_text.py:CONTOUR_GEOM_BAND_BINS`
- block 146: `ext:parameters/_text.py:CONTOUR_N_SEQ`
- block 147: `ext:parameters/_text.py:CONTOUR_SEQ_LEVELS`
- block 148: `ext:parameters/_text.py:CONTOUR_SPINE_MAP`
- block 149: `ext:parameters/_text.py:CONTOUR_TOTAL_TURN_MAX`
- block 150: `ext:parameters/_text.py:CORNER_ANCHOR_OFFSET`
- block 151: `ext:parameters/_text.py:CORNER_MIN_TURN`
- block 152: `ext:parameters/_text.py:CURVE_COMPLEX_TEMPLATE_BINS`
- block 153: `ext:parameters/_text.py:DELTA_CHANNEL_HYST`
- block 154: `ext:parameters/_text.py:DENSE_NORMALISER`
- block 155: `ext:parameters/_text.py:DIVISIVE_ANISO_POOL_RADIUS`
- block 156: `ext:parameters/_text.py:DIVISIVE_POOL_SIGMA`
- block 157: `ext:parameters/_text.py:DIVISIVE_SIGMA`
- block 158: `ext:parameters/_text.py:DIVISIVE_SIGMA_SF`
- block 159: `ext:parameters/_text.py:DIVISIVE_SIGMA_THETA`
- block 160: `ext:parameters/_text.py:DIVISIVE_W_CROSS`
- block 161: `ext:parameters/_text.py:DIVISIVE_W_SPATIAL`
- block 162: `ext:parameters/_text.py:ENDSTOP_DOUBLE_RATIO`
- block 163: `ext:parameters/_text.py:ENDSTOP_ENERGY_FRAC`
- block 164: `ext:parameters/_text.py:ENDSTOP_EPS`
- block 165: `ext:parameters/_text.py:ENDSTOP_FLANK_KAPPA`
- block 166: `ext:parameters/_text.py:ENDSTOP_NMS_MULT`
- block 167: `ext:parameters/_text.py:ENDSTOP_RIM_FRAC`
- block 168: `ext:parameters/_text.py:EPSILON`
- block 169: `ext:parameters/_text.py:ETA_CTX_CHANNEL`
- block 170: `ext:parameters/_text.py:ETA_FAT_CHANNEL`
- block 171: `ext:parameters/_text.py:FE_KEYPOINTS`
- block 172: `ext:parameters/_text.py:FE_PLACE_LAYER`
- block 173: `ext:parameters/_text.py:FE_SOFT_CHANNEL_GATE`
- block 174: `ext:parameters/_text.py:FE_SOFT_GATE_BAND`
- block 175: `ext:parameters/_text.py:FE_SOFT_GATE_CENTRE_SHIFT`
- block 176: `ext:parameters/_text.py:FE_SOFT_GATE_NOISE_FLOOR`
- block 177: `ext:parameters/_text.py:FE_SOFT_GATE_PERCENTILE`
- block 178: `ext:parameters/_text.py:FE_SUBPIXEL_GABOR_ANCHOR`
- block 179: `ext:parameters/_text.py:FE_SUBPIXEL_PEAK_POS`
- block 180: `ext:parameters/_text.py:FFT_KERNEL_THRESHOLD`
- block 181: `ext:parameters/_text.py:GABOR_ASPECT`
- block 182: `ext:parameters/_text.py:GABOR_COMPLEX_POOL_RF_FRAC`
- block 183: `ext:parameters/_text.py:GABOR_COMPLEX_POOL_SIGMA_THETA`
- block 184: `ext:parameters/_text.py:GABOR_KERNEL_MAX`
- block 185: `ext:parameters/_text.py:GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`
- block 186: `ext:parameters/_text.py:GABOR_N_SF`
- block 187: `ext:parameters/_text.py:GABOR_N_THETA`
- block 188: `ext:parameters/_text.py:GABOR_SF_MAX`
- block 189: `ext:parameters/_text.py:GABOR_SF_MIN`
- block 190: `ext:parameters/_text.py:GABOR_SIGMA_X_FRAC`
- block 191: `ext:parameters/_text.py:GREY_FORM`
- block 192: `ext:parameters/_text.py:HIGHER_LENS_ENABLED`
- block 193: `ext:parameters/_text.py:ILLUMINANT_TOP_FRAC`
- block 194: `ext:parameters/_text.py:ILLUSORY_ANGLE_TOL_RAD`
- block 195: `ext:parameters/_text.py:ILLUSORY_MAX_CANDIDATES`
- block 196: `ext:parameters/_text.py:INTERIOR_PROBE_PX`
- block 197: `ext:parameters/_text.py:JUNCTION_ARM_CLUSTER_TOL`
- block 198: `ext:parameters/_text.py:JUNCTION_COLLINEAR_TOL`
- block 199: `ext:parameters/_text.py:JUNCTION_FAMILY_SPLIT`
- block 200: `ext:parameters/_text.py:JUNCTION_SATURATION_ARMS`
- block 201: `ext:parameters/_text.py:JUNCTION_STAR_TOL`
- block 202: `ext:parameters/_text.py:KAPPA_CHANNEL_THETA`
- block 203: `ext:parameters/_text.py:KAPPA_CONTOUR_CONTINUITY`
- block 204: `ext:parameters/_text.py:KAPPA_C_CHANNEL`
- block 205: `ext:parameters/_text.py:KAPPA_ILLUSORY_MAX_GAP`
- block 206: `ext:parameters/_text.py:KAPPA_JUNCTION_RADIUS`
- block 207: `ext:parameters/_text.py:KAPPA_R_CHANNEL`
- block 208: `ext:parameters/_text.py:KAPPA_SURROUND_SUPPRESS`
- block 209: `ext:parameters/_text.py:KP_ANISOTROPY_RATIO`
- block 210: `ext:parameters/_text.py:KP_GRADED_POPULATION`
- block 211: `ext:parameters/_text.py:KP_GRADED_SIMILARITY`
- block 212: `ext:parameters/_text.py:KP_GRADED_VARIANT`
- block 213: `ext:parameters/_text.py:KP_NOISE_FLOOR_K`
- block 214: `ext:parameters/_text.py:LENS_ANCHOR_RESOLUTION`
- block 215: `ext:parameters/_text.py:LENS_AREA_FROM_SHAPE`
- block 216: `ext:parameters/_text.py:LENS_POOL_NORMALIZE`
- block 217: `ext:parameters/_text.py:LENS_POOL_PRIOR_MASS`
- block 218: `ext:parameters/_text.py:LUM_ADAPT_A`
- block 219: `ext:parameters/_text.py:LUM_ADAPT_FRAC`
- block 220: `ext:parameters/_text.py:LUM_ADAPT_L0`
- block 221: `ext:parameters/_text.py:MAX_M_PREV_SIZE`
- block 222: `ext:parameters/_text.py:MIN_PYRAMID_DIM`
- block 223: `ext:parameters/_text.py:OBSERVATION_RETINEX_ON_SPARSE`
- block 224: `ext:parameters/_text.py:ORIENTATION_ANCHOR_FOLLOW_RF_RATIO`
- block 225: `ext:parameters/_text.py:ORIENTATION_ANCHOR_RF_FRAC`
- block 226: `ext:parameters/_text.py:ORIENTATION_ANCHOR_WINDOW_FRAC`
- block 227: `ext:parameters/_text.py:ORIENTATION_ANGLE_RELATION_KAPPA`
- block 228: `ext:parameters/_text.py:ORIENTATION_ANGLE_RELATION_SIGMA_THETA`
- block 229: `ext:parameters/_text.py:ORIENTATION_C50`
- block 230: `ext:parameters/_text.py:ORIENTATION_CONTRAST_BINS`
- block 231: `ext:parameters/_text.py:ORIENTATION_ELONG_SKIP`
- block 232: `ext:parameters/_text.py:ORIENTATION_GRADIENT_MIN`
- block 233: `ext:parameters/_text.py:ORIENTATION_MIN_RESPONSE`
- block 234: `ext:parameters/_text.py:ORIENTATION_N_CONTRAST`
- block 235: `ext:parameters/_text.py:ORIENTATION_N_ELONG`
- block 236: `ext:parameters/_text.py:ORIENTATION_N_THETA`
- block 237: `ext:parameters/_text.py:ORIENTATION_PHASE_BINS`
- block 238: `ext:parameters/_text.py:ORIENTATION_PIXEL_ANCHORS`
- block 239: `ext:parameters/_text.py:ORIENTATION_RICH_MARGINAL_BINS`
- block 240: `ext:parameters/_text.py:ORIENTATION_SEGMENT_ARC_MAX`
- block 241: `ext:parameters/_text.py:ORIENTATION_SEGMENT_MAX_PER_REGION`
- block 242: `ext:parameters/_text.py:ORIENTATION_SEGMENT_MIN_ARC`
- block 243: `ext:parameters/_text.py:ORIENTATION_SEGMENT_MIN_POLYLINE`
- block 244: `ext:parameters/_text.py:ORIENTATION_SEGMENT_N_ARC`
- block 245: `ext:parameters/_text.py:ORIENTATION_SEGMENT_N_POS`
- block 246: `ext:parameters/_text.py:ORIENTATION_SEGMENT_TARGET_N`
- block 247: `ext:parameters/_text.py:ORIENTATION_SPINE_EXTRA`
- block 248: `ext:parameters/_text.py:ORIENTATION_SPINE_WIRED`
- block 249: `ext:parameters/_text.py:PEAK_ANCHOR_BASE`
- block 250: `ext:parameters/_text.py:POLARITY_ON_THRESHOLD`
- block 251: `ext:parameters/_text.py:PRESENCE_EMA_BETA`
- block 252: `ext:parameters/_text.py:PYRAMID_N_LEVELS`
- block 253: `ext:parameters/_text.py:Q_T`
- block 254: `ext:parameters/_text.py:REGION_SHAPE_AREA_BINS`
- block 255: `ext:parameters/_text.py:REGION_SHAPE_ASPECT_BINS`
- block 256: `ext:parameters/_text.py:REGION_SHAPE_CURV_BINS`
- block 257: `ext:parameters/_text.py:REGION_SHAPE_HIST_LEVELS`
- block 258: `ext:parameters/_text.py:RETINAL_CENTER_SIGMA`
- block 259: `ext:parameters/_text.py:RETINAL_SURROUND_MULT`
- block 260: `ext:parameters/_text.py:RHO_CHANNEL_TARGET`
- block 261: `ext:parameters/_text.py:SETTLE_MAX_ITERS`
- block 262: `ext:parameters/_text.py:SETTLE_STABILITY_EPS`
- block 263: `ext:parameters/_text.py:SIMPLE_CELL_GAIN`
- block 264: `ext:parameters/_text.py:SIMPLE_PHASE_SNR_MIN`
- block 265: `ext:parameters/_text.py:SIMPLE_SNR_FLOOR`
- block 266: `ext:parameters/_text.py:SPATIAL_CELL_MIN`
- block 267: `ext:parameters/_text.py:SPINE_IDENTITY_UNIFIED`
- block 268: `ext:parameters/_text.py:SYM_AXIS_UNDEFINED_BIN`
- block 269: `ext:parameters/_text.py:SYM_FOLD_THRESHOLD`
- block 270: `ext:parameters/_text.py:SYM_ISOTROPIC_SPREAD`
- block 271: `ext:parameters/_text.py:SYM_N_AXES`
- block 272: `ext:parameters/_text.py:SYM_RESAMPLE_N`
- block 273: `ext:parameters/_text.py:SYM_TAU`
- block 274: `ext:parameters/_text.py:TEXTURE_BOUNDARY_GABOR`
- block 275: `ext:parameters/_text.py:TEXTURE_MIN_WINDOW`
- block 276: `ext:parameters/_text.py:THETA_ACT_FLOOR`
- block 277: `ext:parameters/_text.py:THETA_ACT_MAX`
- block 278: `ext:parameters/_text.py:THETA_CHANNEL_BASE_INIT`
- block 279: `ext:parameters/_text.py:THETA_CHANNEL_MAX`
- block 280: `ext:parameters/_text.py:THETA_CHANNEL_MIN`
- block 281: `ext:parameters/_text.py:THETA_CONTOUR_EDGE`
- block 282: `ext:parameters/_text.py:THETA_SURROUND_SUPPRESS`
- block 283: `ext:parameters/_text.py:VIEWGRAPH_DROP_CLASSES`
- block 284: `ext:perception/chain_flanks.py:chain_flank_fields`
- block 285: `ext:perception/chain_flanks.py:flank_signature_slots`
- block 286: `ext:perception/chain_flanks.py:planes_from_rgb`
- block 287: `ext:perception/chain_flanks.py:texture_flank_evidence`
- block 288: `ext:perception/chain_formation.py:continuous_orientations`
- block 289: `ext:perception/chain_formation.py:form_chains`
- block 290: `ext:perception/chain_polylines.py:chain_is_closed`
- block 291: `ext:perception/chain_polylines.py:chain_polylines`
- block 292: `ext:perception/chain_polylines.py:order_ring_positions`
- block 293: `ext:perception/contour_field.py:field_fingerprint`
- block 294: `ext:perception/contour_field.py:field_from_luminance`
- block 295: `ext:perception/contour_field.py:front_end_scale`
- block 296: `ext:perception/contour_field.py:v1_responses`
- block 297: `ext:perception/contour_peak.py:peaks_to_contour_peak_detections`
- block 298: `ext:perception/contour_structure.py:_detect_t_junctions`
- block 299: `ext:perception/contour_structure.py:_detect_vertex_junctions`
- block 300: `ext:perception/contour_structure.py:_extract_association_field_contours`
- block 301: `ext:perception/contour_structure.py:_front_end_scale`
- block 302: `ext:perception/contour_structure.py:_local_edge_at`
- block 303: `ext:perception/depth.py:_extract_member_anchors`
- block 304: `ext:perception/depth.py:spatial_clustering`
- block 305: `ext:perception/fragment_ownership.py:fragment_ownership_records`
- block 306: `ext:perception/interior_field.py:interior_field_for`
- block 307: `ext:perception/interior_field.py:interior_weighted_sample`
- block 308: `ext:perception/ownership.py:ownership_signed`
- block 309: `caller:p6ext/runner.py:19`
- block 310: `caller:p6ext/runner.py:534`
- block 311: `caller:p6ext/runner.py:2056`
- block 312: `caller:scripts/make_xray_z8b.py:382`
- block 313: `caller:matching/m70/digests.py:1`
- block 314: `caller:matching/m70/digests.py:23`
- block 315: `caller:matching/m70/placemap.py:55`
- block 316: `caller:matching/m70/placemap.py:496`
- block 317: `caller:matching/m70/placemap_frame.py:263`
- block 318: `caller:matching/m70/placemap_readouts.py:65`
- block 319: `caller:matching/m70/placemap_v2_precompute.py:62`
- block 320: `caller:matching/m70/placemap_v2_precompute.py:166`
- block 321: `caller:matching/m70/placemap_v2_precompute.py:256`
- block 322: `caller:p6ext/consensus.py:1`
- block 323: `caller:p6ext/consensus.py:70`
- block 324: `caller:p6ext/consensus.py:108`
- block 325: `caller:p6ext/tracking_view.py:3`
- block 326: `caller:p6ext/tracking_view.py:412`
- block 327: `caller:perception/chain_flanks.py:105`
- block 328: `caller:perception/chain_flanks.py:138`
- block 329: `caller:perception/chain_flanks.py:230`
- block 330: `caller:perception/contour_field.py:57`
- block 331: `caller:perception/contour_field.py:270`
- block 332: `caller:perception/contour_field.py:406`
- block 333: `caller:perception/contour_structure.py:7`
- block 334: `caller:perception/contour_structure.py:196`
- block 335: `caller:perception/contour_structure.py:544`
- block 336: `caller:perception/interior_field.py:443`
- block 337: `caller:perception/interior_field.py:484`
- block 338: `__PINS__`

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

### `graph/__init__.py:1-1`

```python
"""Single-view perception and graph construction, independent of recognition."""

```

### `graph/build.py:1-501`

```python
"""Build one view graph without loading the episode or matching pipeline.

Build G: ``orchestration/binder.py`` is deleted.  The binder used to mint
pattern nodes AND emit ~500k candidate typed edges per view (~98% discarded);
``matching/m70/`` never consumed those edges -- it reads only

* ``subgraph.anchor_of_node`` (anchor positions of place-lens nodes),
* ``node_positions`` (the read-only side-car for higher-tier nodes), and
* ``sigs`` (landmark family + corner/junction/termination/border-ownership
  flags, via the signature provider).

This builder therefore keeps the binder's NODE-MINTING choreography exactly
(same detections, same order, same dedupe, same position gate -- so node ids,
anchors, positions and signatures are unchanged) and simply never builds
edges.  ``subgraph.edges`` / ``edge_params`` / ``weights`` come back empty.
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from core.graph_types import Subgraph


@dataclass
class ImageGraph:
    """One image's graph, in the exact types the matcher consumes."""

    name: str
    #: the pipeline's situation window (core.graph_types.Subgraph)
    subgraph: Subgraph
    #: node id -> (lens_type, TypedSignature)   (the SignatureProvider view)
    sigs: Dict[int, Tuple[str, Any]]
    #: node id -> observation anchor it was first bound from
    node_anchor: Dict[int, Any]
    #: [v2.2] node id -> (x, y) position recorded for EVERY graph node
    #: (including higher-tier detections that have no `anchor_of_node` entry).
    #: Read-only side-car: never mutates `subgraph.anchor_of_node`.
    node_positions: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    #: per-lens detection counts: raw V1, after surround suppression, higher
    det_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    #: the lenses of the higher tier that were skipped (empty declared input)
    skipped_lenses: List[str] = field(default_factory=list)
    #: number of T-junction sites the observation handed to the writer
    n_t_junctions: int = 0
    #: [Build C1] read-only observation geometry side-cars: T-junction contact
    #: points ``(x, y, confidence)`` and 3D-vertex / corner junctions
    #: ``(subtype, x, y, confidence)`` with subtype in {"Y","L","ARROW"}.
    t_junction_positions: List[Tuple[float, float, float]] = field(default_factory=list)
    vertex_junction_positions: List[Tuple[str, float, float, float]] = field(default_factory=list)
    n_vertex_junctions: int = 0
    #: (lens, anchor, z, Detection.scale) of every V1 detection kept after
    #: surround suppression -- the two Detection fields the old CO_LOCATED
    #: writer read (kept as a measurement side-car).
    v1_dets: List[Tuple[str, Any, float, Any]] = field(default_factory=list)
    seconds: float = 0.0


def _t_junction_sidecar(records: Sequence[Any]) -> List[Tuple[float, float, float]]:
    """Finite ``(x, y, confidence)`` contact points from observation T records."""
    out: List[Tuple[float, float, float]] = []
    for rec in records or ():
        try:
            if isinstance(rec, (tuple, list)) and len(rec) >= 3:
                pt = rec[2]
                conf = float(rec[3]) if len(rec) > 3 else 1.0
            else:
                continue
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(conf):
            out.append((x, y, conf))
    out.sort(key=lambda r: (round(r[1], 6), round(r[0], 6), -round(r[2], 9)))
    return out


def _vertex_junction_sidecar(records: Sequence[Any]
                             ) -> List[Tuple[str, float, float, float]]:
    """Finite ``(subtype, x, y, confidence)`` records from the observation."""
    out: List[Tuple[str, float, float, float]] = []
    for rec in records or ():
        try:
            if isinstance(rec, (tuple, list)) and len(rec) >= 3:
                subtype = str(rec[0]).upper()
                pt = rec[1]
                conf = float(rec[2])
            else:
                continue
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        if subtype not in ("Y", "L", "ARROW"):
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(conf):
            out.append((subtype, x, y, conf))
    out.sort(key=lambda r: (round(r[2], 6), round(r[1], 6),
                            r[0], -round(r[3], 9)))
    return out


def _remember_position(cg: Any, nid: int, det: Any,
                       positions: Optional[Dict[Any, Tuple[float, ...]]]) -> None:
    """Record ``det``'s (x, y) on node ``nid`` -- the old binder's gate, kept.

    A detection that measured its own place (``_place_pos``) wins.  Otherwise
    the step position map is consulted ONLY for place lenses while the place
    layer is on, so a folded attribute node (one signature class standing for
    dozens of locations) is never pinned to whichever anchor sorted first.
    First write wins downstream (ConceptGraph), exactly as before.
    """
    p = getattr(det, "_place_pos", None)
    if p is None:
        if positions is None:
            return
        from core.place_key import is_place_lens, place_layer_on
        k = str(getattr(det, "k", "") or "")
        if k and not (place_layer_on() and is_place_lens(k)):
            return
        p = positions.get(getattr(det, "alpha", None))
    if p is not None:
        cg.note_pattern_node_position(nid, p)


def build_graph(image: np.ndarray, name: str = "",
                record_co_located: bool = True, *,
                n_steps: int = 1,
                trace: Optional[Dict[str, Any]] = None) -> ImageGraph:
    """Observe, settle, suppress, mint pattern nodes, and read one view.

    ``n_steps`` [STAGE 6 / 0a] THE MULTI-STEP ROUTE.  With ``n_steps = N > 1``
    the SAME image is presented N times (t = 0 .. N-1) to ONE ConceptGraph /
    SettleLoop; between presentations the writer closes the step with
    ``ConceptGraph.step_28_update_edges`` (a no-op now that no edges are
    written, kept so the multi-step contract is unchanged).  The graph read
    out is the LAST presentation's window, exactly as the single-step route
    reads its one step.  ``n_steps = 1`` is the single-step route, unchanged.

    ``trace``: a dict the caller owns; filled with the last step's working
    objects (observation, concept graph, detections, the position maps, node
    ids).  Diagnostics only.  (The pre-Build-G ``binder`` / ``channels_by_step``
    trace keys are gone with the binder.)

    ``record_co_located`` is accepted for backward compatibility and ignored:
    the CO_LOCATED edge writer it instrumented was deleted with the binder;
    ``co_located_raw`` is no longer produced.
    """
    import parameters as P
    from concept_graph import ConceptGraph
    from core.hashing import _detection_sort_key
    from core.place_key import sig_hash_of
    from dynamics.settle import SettleLoop
    from graph.higher import HigherLensTier, _HIGHER_LENS_OUTPUT_SORTED
    from graph.observation import (
        derive_anchor_positions, derive_extraction_scale, make_signature_provider,
        observed_subgraph, surround_suppress,
    )
    from lenses.derived_common import (LENS_DECLARATION_BY_NAME,
                                       declared_lens_order, junction_alias,
                                       missing_inputs_runs_empty)
    from perception.observation_2d import Observation2D

    t_start = time.time()
    n_steps = max(1, int(n_steps))
    t = 0
    cg = ConceptGraph()
    host = HigherLensTier(cg)

    t_junction_positions: List[Tuple[float, float, float]] = []
    vertex_junction_positions: List[Tuple[str, float, float, float]] = []

    # --- node minting (the binder's registration half, without its edges) ---
    # Per-step pattern-presence sets, mirroring the binder's lifecycle:
    #   * V1 patterns are minted for EVERY V1 detection (population folding
    #     per detection, as the binder's dict comprehension did);
    #   * higher-tier patterns are minted once per (lens, hash) per step and
    #     skipped when the pattern is already present as V1 or higher.
    v1_present: set = set()
    higher_present: set = set()
    v1_node_ids: Dict[Any, int] = {}
    higher_node_ids: Dict[Any, int] = {}

    def _mint_v1(dets_sorted, positions) -> Dict[Any, int]:
        node_ids: Dict[Any, int] = {}
        for d in dets_sorted:
            node_ids[d] = cg.get_or_create_pattern_node(
                d.k, sig_hash_of(d), signature=d.sigma)
        for d, nid in node_ids.items():
            cg.note_pattern_node_anchor(nid, d.alpha)
        # Delayed position pass (the binder assigned its step map only after
        # minting V1 nodes; capturing inline would read the previous step).
        for d, nid in node_ids.items():
            _remember_position(cg, nid, d, positions)
        return node_ids

    def _mint_higher(dets, positions) -> None:
        for d in tuple(sorted(set(dets), key=_detection_sort_key)):
            pat = (d.k, sig_hash_of(d))
            if pat in higher_present or pat in v1_present:
                continue
            nid = cg.get_or_create_pattern_node(d.k, pat[1], signature=d.sigma)
            higher_node_ids[d] = nid
            cg.note_pattern_node_anchor(nid, d.alpha)
            _remember_position(cg, nid, d, positions)
            higher_present.add(pat)

    try:
        # 1. observation (the same image at every presentation)
        obs = Observation2D.from_image(image, rich=False)
        # one settle loop for the whole run, as Pipeline keeps one
        loop = SettleLoop()
        for t in range(n_steps):
            if t > 0:
                # Close the previous presentation (weight EMA over edges;
                # no edges are written any more, so this is a no-op walk).
                cg.step_28_update_edges(t - 1)
            v1_present = set()
            higher_present = set()
            v1_node_ids = {}
            higher_node_ids = {}
            # 2. V1 lens tier through the settle route (Pipeline.step,
            #    "Step 2", raw-image branch; Pipeline._settle_loop_step).
            #    `_ap` is the caller-owned map the GABOR runner writes its
            #    tuple anchors into.
            _ap = derive_anchor_positions(obs)
            D_raw = loop.step(t, obs, anchor_positions=_ap)
            _lens_positions = _ap

            anchor_positions = derive_anchor_positions(obs)
            binder_positions = dict(anchor_positions)
            if _lens_positions:
                binder_positions.update(_lens_positions)
            t_junctions = obs.get_t_junctions()
            _get_vj = getattr(obs, "get_vertex_junctions", None)
            vertex_junctions = (_get_vj() if callable(_get_vj) else [])
            t_junction_positions = _t_junction_sidecar(t_junctions)
            vertex_junction_positions = _vertex_junction_sidecar(
                vertex_junctions)
            extraction_scale = derive_extraction_scale(obs)

            def _merged_positions() -> Dict[Any, Tuple[float, ...]]:
                # The binder's completed step map: the tier's registered
                # positions with the step's own map winning on conflict
                # (the old `note_tier_positions` merge under
                # BINDER_COMPLETE_POSITION_MAP=True).
                merged = dict(anchor_positions)
                merged.update(binder_positions)
                return merged

            # 3. surround suppression
            D_v1: FrozenSet = frozenset(D_raw)
            if P.HIGHER_LENS_ENABLED:
                D_v1 = surround_suppress(
                    frozenset(D_raw), binder_positions,
                    extraction_scale)
            D_bind = set(D_v1)

            # [MISSION 6 / STEP 2] THE TRUE-KEYPOINT PLACES.
            #
            # The layer is added AFTER surround suppression, so it cannot
            # be thinned by a rule written for the tiling lenses, and each
            # detection hands the writer both its own sub-pixel position and
            # its signature.  Dark by default: with FE_KEYPOINTS off nothing
            # below runs and the graph is bit-identical by construction.
            if bool(getattr(P, "FE_KEYPOINTS", False)):
                from lenses.keypoints import as_detections as _kp_dets
                _kpd, _kpp = _kp_dets(obs.image_u8 if hasattr(obs, "image_u8")
                                      else image, t=t)
                D_bind |= set(_kpd)
                binder_positions.update(_kpp)

            # 4. mint the V1 pattern nodes (no edges are emitted)
            _v1_sorted = tuple(sorted(D_bind, key=_detection_sort_key))
            v1_node_ids = _mint_v1(_v1_sorted, binder_positions)
            v1_present = {(d.k, sig_hash_of(d)) for d in _v1_sorted}

            # 5. higher lens tier (transcription of Pipeline.step's tier loop)
            tier_dets: Dict[str, List[Any]] = {}
            skipped: List[str] = []
            if P.HIGHER_LENS_ENABLED:
                by_k: Dict[str, List[Any]] = defaultdict(list)
                for d in sorted(D_bind, key=_detection_sort_key):
                    by_k[d.k].append(d)
                lens_dets: List[Any] = []
                for lens_name in declared_lens_order():
                    decl = LENS_DECLARATION_BY_NAME[lens_name]
                    if decl.missing_inputs(by_k):
                        skipped.append(lens_name)
                        tier_dets[lens_name] = []
                        continue
                    out = host._run_higher_lens(
                        lens_name, t, cg, None,
                        (binder_positions
                         if (lens_name == "Junction"
                             or (lens_name == "Contour" and P.CONTOUR_SPINE_MAP))
                         else anchor_positions),
                        by_k, extraction_scale, obs)
                    out = (out if not _HIGHER_LENS_OUTPUT_SORTED[lens_name]
                           else sorted(out, key=_detection_sort_key))
                    tier_dets[lens_name] = out
                    # [M60 / PART 2b] The POST-RUN half of the gate.  The
                    # declared-input check above cannot see a lens that ran on
                    # a populated kind and then discarded everything inside --
                    # which is exactly what Contour and Junction did while the
                    # mission believed only CurveComplex was skipped.  A lens
                    # that consumed input and emitted nothing is named here.
                    _ran_empty = missing_inputs_runs_empty(
                        {k: by_k.get(k, []) for k in decl.reads}, len(out))
                    if _ran_empty is not None:
                        skipped.append("%s:RAN_EMPTY" % lens_name)
                    if lens_name != "CurveComplex":
                        if lens_name == "Junction":
                            for d in out:
                                if d.k != "Junction":
                                    by_k[d.k].append(d)
                            by_k["Junction"].extend(junction_alias(out))
                        else:
                            for d in out:
                                by_k[d.k].append(d)
                    if lens_name in ("EndStopped", "RegionShape", "Polarity",
                                     "TextureBoundary"):
                        lens_dets.extend(out)
                    # --- the mint choreography, per lens (the old binder's
                    # bind_intra_step call sites, minus edge emission) ---
                    if lens_name in ("BorderOwnership", "Surface"):
                        _mint_higher(out, _merged_positions())
                    elif lens_name == "Corner":
                        _mint_higher(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(out), _merged_positions())
                    elif lens_name == "TextureBoundary":
                        _mint_higher(lens_dets, _merged_positions())
                    elif lens_name == "IllusoryContour":
                        for d in out:
                            inds = [r for r in d.rho
                                    if r[0] in ("inducer_1", "inducer_2")]
                            pts = [anchor_positions.get(r[1]) for r in inds]
                            pts = [p for p in pts if p]
                            if len(pts) == 2:
                                anchor_positions[d.alpha] = (
                                    (pts[0][0] + pts[1][0]) / 2.0,
                                    (pts[0][1] + pts[1][1]) / 2.0,
                                    0.0)
                        _mint_higher(out, _merged_positions())
                        _mint_higher(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(tier_dets.get("Corner", []))
                            + list(out), _merged_positions())
                    elif lens_name == "CurveComplex":
                        _mint_higher(out, _merged_positions())
                # [Build Z9.5 F20] unconditional catch-up mint for
                # the accumulated lens_dets: above, they are minted
                # only when TextureBoundary itself runs.  A skipped
                # TextureBoundary (declared inputs missing) left
                # EndStopped/RegionShape/Polarity detections --
                # present in D_bind_all via tier_dets -- with NO
                # pattern nodes minted.  Idempotent via the
                # higher_present/v1_present guards, so the normal
                # path (TextureBoundary ran) is bit-identical.
                _mint_higher(lens_dets, _merged_positions())

        # D_bind_all, in the pipeline's fixed union order
        D_v2 = (list(tier_dets.get("Contour", []))
                + list(tier_dets.get("Junction", []))
                + list(tier_dets.get("Peak", []))
                + list(tier_dets.get("Chain", []))
                + list(tier_dets.get("Corner", []))
                + list(tier_dets.get("IllusoryContour", [])))
        D_v4 = (list(tier_dets.get("CurveComplex", []))
                + list(tier_dets.get("EndStopped", []))
                + list(tier_dets.get("RegionShape", []))
                + list(tier_dets.get("Polarity", []))
                + list(tier_dets.get("TextureBoundary", []))
                + list(tier_dets.get("ColorBoundary", [])))
        D_bind_all = (set(D_bind)
                      .union(tier_dets.get("BorderOwnership", []))
                      .union(tier_dets.get("Surface", []))
                      .union(D_v2).union(D_v4))

        # 6. the pipeline's situation window
        subgraph = observed_subgraph(
            cg, D_bind_all)
        if t_junction_positions:
            subgraph = replace(
                subgraph,
                t_junctions=frozenset(
                    (round(x, 6), round(y, 6))
                    for x, y, _c in t_junction_positions))
        # [v2.2 fix] keep only LIVE subgraph nodes, exactly like node_anchor
        # above; a pruned/stale ConceptGraph node must not leak into M70.
        node_positions = {int(n): p
                          for n, p in cg.pattern_node_position_map().items()
                          if n in subgraph.nodes}
        # [v2.2 BUG FIX] The ConceptGraph position registry only holds nodes
        # whose minting detection carried its own measured place
        # (`Detection._place_pos`, keypoint/place lenses under
        # FE_PLACE_LAYER).  Fill the missing LIVE nodes from THIS step's own
        # position maps via the node -> anchor registry
        # (`cg.pattern_node_anchor_map()`): the tier-completed map first, then
        # the tier map, then the step map -- first source wins, like the
        # registry.  `subgraph.anchor_of_node` is never touched.
        if len(node_positions) < len(subgraph.nodes):
            _node_anchor = cg.pattern_node_anchor_map()
            _anchor_maps = (_merged_positions(),
                            anchor_positions, binder_positions)
            for _n in subgraph.nodes:
                if int(_n) in node_positions:
                    continue
                _a = _node_anchor.get(_n)
                if _a is None:
                    continue
                for _m in _anchor_maps:
                    _p = _m.get(_a)
                    if _p is not None and len(_p) >= 2:
                        node_positions[int(_n)] = (float(_p[0]), float(_p[1]))
                        break
        if trace is not None:
            trace.update({
                "obs": obs, "cg": cg, "t": t,
                "extraction_scale": extraction_scale,
                "anchor_positions": anchor_positions,
                "binder_positions": binder_positions,
                "step_positions": _merged_positions(),
                "node_positions": node_positions,
                "D_v1": D_v1, "tier_dets": tier_dets,
                "t_junction_positions": list(t_junction_positions),
                "vertex_junction_positions": list(vertex_junction_positions),
                "v1_node_ids": dict(v1_node_ids),
                "higher_node_ids": dict(higher_node_ids),
                "skipped": list(skipped),
            })
    finally:
        pass

    provider = make_signature_provider(cg)
    sigs: Dict[int, Tuple[str, Any]] = {}
    for nid in sorted(subgraph.nodes):
        info = provider(nid)
        if info is not None:
            sigs[nid] = info
    anchor_map = cg.pattern_node_anchor_map()

    counts: Dict[str, Dict[str, int]] = {
        "v1_raw": dict(Counter(d.k for d in D_raw)),
        "v1_kept": dict(Counter(d.k for d in D_v1)),
        "higher": {k: len(v) for k, v in tier_dets.items()},
    }
    return ImageGraph(
        name=name,
        subgraph=subgraph,
        sigs=sigs,
        node_anchor={n: anchor_map.get(n) for n in subgraph.nodes
                     if n in anchor_map},
        node_positions=node_positions,
        det_counts=counts,
        skipped_lenses=skipped,
        n_t_junctions=len(t_junctions or ()),
        t_junction_positions=t_junction_positions,
        vertex_junction_positions=vertex_junction_positions,
        n_vertex_junctions=len(vertex_junction_positions),
        v1_dets=sorted(((d.k, d.alpha, float(d.z), d.scale) for d in D_v1),
                       key=repr),
        seconds=time.time() - t_start,
    )


def without_classes(graph: ImageGraph, classes: Sequence[str]) -> ImageGraph:
    """Return a view with the named signature classes and their edges removed."""
    drop = set(classes)
    sub = graph.subgraph
    nodes = frozenset(n for n in sub.nodes
                      if n not in graph.sigs or graph.sigs[n][1].class_ not in drop)
    edges = frozenset(e for e in sub.edges if e[0] in nodes and e[1] in nodes)

    def restrict(mapping, keys):
        return {k: v for k, v in mapping.items() if k in keys}

    return replace(
        graph,
        subgraph=replace(sub, nodes=nodes, edges=edges,
                         edge_params=restrict(sub.edge_params, edges),
                         weights=restrict(sub.weights, edges),
                         node_weights=restrict(sub.node_weights, nodes),
                         anchor_of_node=restrict(sub.anchor_of_node, nodes),
                         signature_overrides=restrict(sub.signature_overrides, nodes)),
        sigs=restrict(graph.sigs, nodes),
        node_anchor=restrict(graph.node_anchor, nodes),
        node_positions=restrict(graph.node_positions, nodes),
    )

```

### `graph/cache.py:1-78`

```python
"""Local graph cache keyed by image content, settings, and writer sources."""
from __future__ import annotations

import hashlib
import os
import pickle
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from core.digests import settings_digest, source_digest
from graph.build import ImageGraph, build_graph
from graph.recipe import ensure_recipe

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("PERCEPT_GRAPH_CACHE", ROOT / ".cache" / "graphcache"))
_SOURCE_DIRS = ("core", "perception", "lenses", "graph", "dynamics", "parameters")
_SOURCE_FILES = ("concept_graph.py",)


def frontend_source_digest(root: Path = ROOT) -> str:
    """Identify the entire graph writer, independent of matcher source."""
    sources = list(_SOURCE_FILES)
    for folder in _SOURCE_DIRS:
        sources.extend(p.relative_to(root).as_posix() for p in (root / folder).glob("*.py"))
    return source_digest(root, sources)


@lru_cache(maxsize=1)
def _loaded_source_digest() -> str:
    # Runtime code was loaded from this checkout. A new process reads new code.
    return frontend_source_digest()


def key_for(image: np.ndarray) -> str:
    image = np.ascontiguousarray(image)
    ensure_recipe()
    h = hashlib.sha256()
    h.update(repr((image.dtype.str, image.shape)).encode())
    h.update(_loaded_source_digest().encode())
    h.update(settings_digest().encode())
    h.update(image.tobytes())
    return h.hexdigest()


@lru_cache(maxsize=4)
def _read_or_build(cache_dir: Path, key: str, shape: tuple[int, ...],
                   dtype: str, pixels: bytes) -> ImageGraph:
    path = cache_dir / f"{key}.pkl"
    try:
        with path.open("rb") as fh:
            graph = pickle.load(fh)  # Local cache only; do not import external pickles.
        if isinstance(graph, ImageGraph):
            return graph
    except (FileNotFoundError, EOFError, pickle.UnpicklingError, ImportError, AttributeError):
        pass

    image = np.frombuffer(pixels, dtype=np.dtype(dtype)).reshape(shape)
    graph = build_graph(image, key[:12])
    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            pickle.dump(graph, fh, protocol=4)
            fh.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return graph


def get_or_build(image: np.ndarray) -> ImageGraph:
    """Return a cached graph or build it from the supplied image."""
    image = np.ascontiguousarray(image)
    return _read_or_build(Path(CACHE_DIR), key_for(image), image.shape,
                          image.dtype.str, image.tobytes())

```

### `graph/higher.py:1-191`

```python
"""Dispatch for the declared higher perceptual lens tier."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from core.types import Detection
from graph.observation import make_signature_provider
from lenses.derived_common import LENS_DECLARATION_BY_NAME
from lenses.v2 import BorderOwnershipLens, ContourLens, JunctionLens, TextureBoundaryLens
from lenses.v4 import CurveComplexLens, IllusoryContourLens, RegionShapeLens, SurfaceLens
from lenses.derived_base import EndStoppedLens


# [P0-1] HOW EACH LENS'S OUTPUT ENTERS THE SHARED DETECTION DICT.
#
# The canonical order every reader of the dict sees is the detection sort
# key. The V1/V2 lenses' outputs are sorted before they enter the dict; the
# ONE-ROUTE group (EndStopped, RegionShape, Polarity, TextureBoundary)
# enters in the lens's own order, which is what it always did. The
# declaration table says what each lens READS; this table says how its
# output is ORDERED, and the two are different facts.
_HIGHER_LENS_OUTPUT_SORTED: Dict[str, bool] = {
    "Peak": True,
    "Chain": True,
    "BorderOwnership": True,
    "Surface": True,
    "Contour": True,
    "Junction": True,
    "Corner": True,
    "EndStopped": False,
    "RegionShape": False,
    "Polarity": False,
    "TextureBoundary": False,
    "IllusoryContour": True,
    "CurveComplex": False,
}


class HigherLensRunner:
    """Shared dispatch for the episode pipeline and the single-view builder."""

    def _run_higher_lens(
        self,
        name: str,
        t: int,
        cg: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        current_detections_by_k: Dict[str, List[Detection]],
        extraction_scale: float,
        observation: Any,
    ) -> List[Detection]:
        """Run ONE higher lens with the arguments it has always been given.

        The dispatch is per lens because the CALLS differ (some lenses take
        the whole detection dict, some a named subset; some read the
        observation, some do not; the V1/V2 lenses take the providers'
        signature provider and the field lenses the floor's). The ORDER of
        the calls is NOT decided here: it is derived from the declared
        inputs (see `declared_lens_order`).
        """
        lens = getattr(self, LENS_DECLARATION_BY_NAME[name].attribute)
        by_k = current_detections_by_k
        if name == "Peak":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None, {},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name == "Chain":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {"Orientation": by_k.get("Orientation", [])},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name == "BorderOwnership":
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                dict(by_k), extraction_scale,
                observation=observation,
            )
        if name == "Surface":
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                {
                    "Boundary": by_k.get("Boundary", []),
                    "BorderOwnership": by_k.get("BorderOwnership", []),
                    "Color": by_k.get("Color", []),
                    "Texture": by_k.get("Texture", []),
                    # [A] the surface is a property of a FRAGMENT, so the
                    # lens must see the chains.
                    "PEAK_CHAIN": by_k.get("PEAK_CHAIN", []),
                },
                extraction_scale=extraction_scale,
                # [A] without the observation the lens has no image plane,
                # so every material slot falls back to the emitter's
                # constant zero.
                observation=observation,
            )
        if name == "Contour":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Orientation": by_k.get("Orientation", []),
                    # [U21 LEAD 1] the family the continuity edges join
                    "OrientationPol": by_k.get("OrientationPol", []),
                    "BorderOwnership": by_k.get("BorderOwnership", []),
                    # [U20 LEAD 2] the field spine, for the identity mapping
                    "PEAK_CHAIN": by_k.get("PEAK_CHAIN", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "Junction":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Orientation": by_k.get("Orientation", []),
                    # [U21 LEAD 1] the family its pattern edges join
                    "OrientationPol": by_k.get("OrientationPol", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "Corner":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {"PEAK_CHAIN": list(by_k.get("PEAK_CHAIN", []))},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name in ("EndStopped", "RegionShape", "Polarity",
                    "TextureBoundary"):   # (its ColorBoundary role steps with it)
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                dict(by_k),
                extraction_scale=extraction_scale,
                envelope_mask=None,
                observation=observation,
            )
        if name == "IllusoryContour":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "EndStopped": by_k.get("EndStopped", []),
                    "Termination": by_k.get("Termination", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "CurveComplex":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Contour": by_k.get("Contour", []),
                    "Junction": by_k.get("Junction", []),
                },
                extraction_scale=extraction_scale,
            )
        raise ValueError(f"unknown higher lens {name!r}")


class HigherLensTier(HigherLensRunner):
    """Own the lenses for an independent view graph."""

    def __init__(self, cg):
        from lenses.base import PolarityLens
        from lenses.chain_lens import ChainLens
        from lenses.corner_lens import CornerLens
        from lenses.peak_lens import PeakLens

        self.concept_graph = cg
        self.signature_provider = make_signature_provider(cg)
        self.border_ownership_lens = BorderOwnershipLens()
        self.surface_lens = SurfaceLens()
        self.contour_lens = ContourLens()
        self.junction_lens = JunctionLens()
        self.peak_lens = PeakLens()
        self.chain_lens = ChainLens()
        self.corner_lens = CornerLens()
        self.illusory_contour_lens = IllusoryContourLens()
        self.curve_complex_lens = CurveComplexLens()
        self.region_shape_lens = RegionShapeLens()
        self.polarity_lens = PolarityLens()
        self.endstopped_lens = EndStoppedLens()
        self.texture_boundary_lens = TextureBoundaryLens()

```

### `graph/observation.py:1-205`

```python
"""Observation geometry, V1 suppression, and bound graph readout."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

import parameters as P
from core.graph_types import Subgraph, anchor_positions_for, edge_params_for
from core.hashing import _detection_sort_key, hash_64
from core.place_key import sig_hash_of
from core.spatial import _pos_dist
from core.types import Detection, EdgeType, TypedSignature, serialize_detection


# =============================================================================
# [PHASE B] B.4 SURROUND SUPPRESSION
# =============================================================================




def _anchor_pos(
    anchor: Any,
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
) -> Optional[Tuple[float, ...]]:
    if not anchor_positions:
        return None
    return anchor_positions.get(anchor)




def surround_suppress(
    dets: FrozenSet[Detection],
    anchor_positions: Dict[Any, Tuple[float, ...]],
    extraction_scale: float,
) -> FrozenSet[Detection]:
    """B.4 non-max suppression of near-duplicate V1 detections.

    Within one lens type, a detection is dropped when a strictly higher
    scoring detection sits within KAPPA_SURROUND_SUPPRESS * extraction_scale
    and is at least as similar (THETA_SURROUND_SUPPRESS).

    [PHASE B] Step 4. The neighbourhood radius is a multiple of the
    extraction quantum, NOT an absolute length: the draft's absolute 1.5
    was in grid-cell units while anchor_positions is in pixels/meters, so
    on the Phase-A grid (min anchor separation 32px) it suppressed nothing
    at all. A non-positive extraction_scale means the observation exposes
    no region radii, so there is no metric neighbourhood to work in and
    the set passes through untouched.
    """
    if not anchor_positions:
        return dets
    if extraction_scale <= 0.0:
        return dets
    sample_pos = next(iter(anchor_positions.values()), None)
    if sample_pos is None:
        return dets
    dims = min(3, len(sample_pos))
    if any(len(p) < dims for p in anchor_positions.values()):
        return dets
    radius = P.KAPPA_SURROUND_SUPPRESS * extraction_scale
    by_k: Dict[str, List[Detection]] = defaultdict(list)
    for d in sorted(dets, key=_detection_sort_key):
        by_k[d.k].append(d)
    kept: Set[Detection] = set()
    for k, group in sorted(by_k.items()):
        group_sorted = sorted(
            group, key=lambda d: (-d.z, hash_64(serialize_detection(d)))
        )
        grid: Dict[
            Tuple[int, ...],
            List[Tuple[TypedSignature, Tuple[float, ...]]],
        ] = defaultdict(list)
        cell_size = radius
        for d in group_sorted:
            pos = _anchor_pos(d.alpha, anchor_positions)
            if pos is None:
                kept.add(d)
                continue
            cell = tuple(
                int(math.floor(pos[i] / cell_size)) for i in range(dims)
            )
            suppressed = False
            for off in itertools.product((-1, 0, 1), repeat=dims):
                nc = tuple(cell[i] + off[i] for i in range(dims))
                for (other_sig, other_pos) in grid.get(nc, ()):
                    if _pos_dist(pos, other_pos) < radius:
                        if (
                            d.sigma.similarity(other_sig)
                            >= P.THETA_SURROUND_SUPPRESS
                        ):
                            suppressed = True
                            break
                if suppressed:
                    break
            if not suppressed:
                kept.add(d)
                grid[cell].append((d.sigma, pos))
    return frozenset(kept)


def derive_anchor_positions(observation):
    """Image anchor coordinates, including subpixel Gabor positions."""
    anchor_positions = observation.get_positions()
    # [MISSION 6] THE WRITER FIX.
    #
    # Everything above is the observation's own map: region index ->
    # region CENTROID.  That map is what the binder reads, so every
    # tiling lens bound its node to a centroid no matter what its cell
    # had measured.  Under the dark flag the Gabor place of each region
    # replaces the centroid it was standing in for; regions the front end
    # can place keep their entry exactly, so flag-off is bit-identical.
    if bool(getattr(P, "FE_SUBPIXEL_GABOR_ANCHOR", False)):
        try:
            from lenses.base import gabor_place_positions
            anchor_positions.update(
                gabor_place_positions(observation, anchor_positions))
        except Exception:
            pass
    return anchor_positions

def derive_extraction_scale(observation) -> float:
    """Extraction quantum (median region radius), 0.0 if unavailable."""
    extraction_scale = 0.0
    _es_getter = getattr(observation, "get_extraction_scale", None)
    if callable(_es_getter):
        try:
            extraction_scale = float(_es_getter() or 0.0)
        except (TypeError, ValueError):
            extraction_scale = 0.0
    return extraction_scale

def make_signature_provider(
    concept_graph: Any,
) -> Callable[[int], Optional[Tuple[str, Any]]]:
    """Return a callable `(nid) -> Optional[(lens_type, TypedSignature)]`.

    Reads from the D1 pattern-node signature store. Returns None for
    unknown or signature-less nodes.

    The returned tuple's second element is the raw TypedSignature object
    from the graph's store — it is not copied. Callers must not mutate it;
    TypedSignature is a frozen dataclass, so mutability is already
    prevented by construction.
    """

    def _provider(nid: int) -> Optional[Tuple[str, Any]]:
        key = concept_graph.get_pattern_node_signature(nid)
        if key is None:
            return None
        sig = concept_graph.get_pattern_node_full_signature(nid)
        if sig is None:
            return None
        return (key[0], sig)

    return _provider


def observed_subgraph(cg: Any, detections: Set[Detection]) -> Subgraph:
    """Read the induced graph of the detections bound on this presentation."""
    nodes: Set[int] = set()
    lookup = getattr(cg, "get_pattern_node_id", None)
    for d in detections:
        if callable(lookup):
            nid = lookup(d.k, sig_hash_of(d))
        else:
            # Consolidated fallback: ConceptGraph's key→id index.
            # Flagged for concept_graph.py to expose the public
            # accessor (module-boundary rule §1.10.3).
            nid = cg._pattern_node_id_by_key.get(  # noqa: SLF001
                (d.k, sig_hash_of(d))
            )
        if nid is not None:
            nodes.add(nid)

    edges: Set[Tuple[int, int, EdgeType]] = set()
    for nid in nodes:
        for edge in cg.get_outgoing_edges(nid):
            if edge.child in nodes:
                edges.add((edge.parent, edge.child, edge.edge_type))
        for edge in cg.get_incoming_edges(nid):
            if edge.parent in nodes:
                edges.add((edge.parent, edge.child, edge.edge_type))

    return Subgraph(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        # Preserve current writer signal for downstream family selection,
        # including newly observed edges whose EMA has not yet committed.
        weights={e: max(float(cg.edges[e].weight),
                        float(cg.edges[e].pending_signal))
                 for e in edges if e in cg.edges},
        # [Pass 24] Populate edge_params from the concept graph's edge
        # store. Without this, _mcs_accumulate's graded edge matching
        # never fires: qp/cp are both None and param_sim falls through
        # to the ungraded default for every edge, so the graded path is
        # silently inert rather than raising.
        edge_params=edge_params_for(cg, edges),
        anchor_of_node=anchor_positions_for(
            nodes, cg.pattern_node_position
        ),
    )

```

### `graph/recipe.py:1-33`

```python
"""Default switches for the graph writer, shared across image entry points."""

GRAPH_RECIPE = {
    "FE_KEYPOINTS": True,
    "FE_PLACE_LAYER": True,
    "FE_SUBPIXEL_PEAK_POS": True,
    "FE_SUBPIXEL_GABOR_ANCHOR": True,
    "KP_GRADED_SIMILARITY": True,
}
RECIPE_EXTRA = {"KP_GRADED_POPULATION": True}
RECIPE_KEYPOINT_CLASS = "wide"

_RECIPE_COOKED = False


def apply_recipe() -> None:
    """Set and register perception defaults, without setting matcher flags."""
    import parameters as P
    from core import keypoint_classes as KPC

    global _RECIPE_COOKED
    for name, value in (GRAPH_RECIPE | RECIPE_EXTRA).items():
        setattr(P, name, value)
    KPC.unregister()
    KPC.register(RECIPE_KEYPOINT_CLASS)
    KPC.register_population()
    _RECIPE_COOKED = True


def ensure_recipe() -> None:
    """Initialize once; do not overwrite a harness's subsequent overrides."""
    if not _RECIPE_COOKED:
        apply_recipe()

```

### `lenses/__init__.py:1-1`

```python
"""Perceptual lens implementations; import individual layers as needed."""

```

### `lenses/_anchors.py:1-203`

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

import parameters as P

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
