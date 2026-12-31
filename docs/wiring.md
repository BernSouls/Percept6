# Percept6 wiring and defaults

## What runs

| Stage | Code | Output |
| --- | --- | --- |
| Graph writer | `graph/build.py` → 2D observation → settling → lens dispatch and suppression → Binder → higher lenses | Graded signatures, anchor positions, typed edges and higher-tier positions. The same graph writer can be used without M70. Settling consumes image anchors directly and updates fine-scale presence once per presentation. |
| Dense sensing | `matching/m70/frontend.py` → `perception/local_difference.py` | Local luminance contrast, orientation and linear-light opponent measurements, with reflected borders. The dense field is sampled directly, not joined onto the graph as a second node layer. |
| Shared Places | `matching/m70/placemap.py` | Measured graph landmarks and dense candidates with local support and directed frames. Each Place has four distinct readout vectors. No masks or fixed lattice. |
| Channel geometries | `matching/m70/continuity.py` | Boundary continuation and turns; colour continuity and steps; surface folds and continuity; structural layout and symmetry. The four graphs share Place IDs, not edge sets. |
| Graded match | `matching/m70/correspondence.py` | Shared pairs and pose, coverage, and per-channel node and relation evidence. Missing relations do not become fabricated edges. |

`recognition.build_view` decodes one RGB snapshot for both graph and dense measurements. Optional colour correction changes the colour fields used by both Place readouts and colour edges. Geometry and surface shading still measure the original luminance; they do not use illuminant gains. Grey-world gains act on linear RGB. If the corrected image's highest channel value exceeds 1, the entire image is divided by that value, preserving RGB ratios rather than clipping channels independently.

`matching/m70/placemap.py` currently reads only `subgraph.anchor_of_node`, `node_positions`, and `sigs` from `ImageGraph`; it does not read Binder’s `subgraph.edges` or `subgraph.edge_params`.

## Defaults

| Entry point | Defaults |
| --- | --- |
| `recognition.ViewConfig` | `colour_constancy="none"`; `edge_graph_mode="all_pairs"` (`"knn"` is opt-in). |
| `placemap.build_place_map` | Target 150 Places (max 200, min 100); no ROI; `pool_mode="area"`, `frame_mode="radial"`, `boundary_orient_mode="hist8_soft"`, `boundary_flag_mode="soft"`, `colour_constancy=None` (-> `"border_illuminant"`), `surface_lum_only=True`, `frame_source="anchors"`, `structure_mode="canonical_moments"`. Readout dims 58/61/33/29. |
| `correspondence.match_pair` | `assign_mode="union_best"`, `selection="blended"`, `coverage_mode="multiply"`, `vote_mode="joint"`, `edge_weight_mode="coupled"`, `refine_mode="robust"`, `kind_mode="strict"`, `kernel_mode="per_dim"`, fixed similarity, Tukey channel aggregation, structure floor on, and mean warped relational agreement with no pair cap. |

`surface_lum_only=False` retains the current surface readout, including its flank evidence. Channel-specific readouts and geometry do not imply that every underlying sensory cue is exclusive to one channel.

## Cache and provenance

`graph/cache.py` normalizes arrays to contiguous order before keying the graph by pixel bytes, shape, dtype, live settings and graph-writer source. The dense in-process cache keys by encoded image contents and only the settings read by the dense path: the normaliser, chromatic bank, luminance transfer and adaptation, and Gabor/filter configuration. Changing a Binder-only setting cannot invalidate the dense field; replacing an image at the same path does.

The source and settings helpers now live in `graph/cache.py` and `core/digests.py`. M70 provenance distinguishes maps, channel geometries and full-code artifacts. Old graph caches and stamped artifacts are not migrated or restamped. Rebuild views and refit any optional profiles under the current sources before comparing results.

## Optional and retired

`ConceptGraph` now stores only image pattern nodes, positions, and typed edges. Consolidation, Action seeding, concept activation, and concept-driven settle feedback were removed; repeated image presentations still commit Binder edge weights between steps.

- Retrieval is an explicit coarse ranking/pruning tool, not fine-match evidence. The default public path does not call it.
- Attention, salience, dorsal cues, 3D bundle composition, and bounded/adaptive weighting remain callable, but do not automatically act on the public pair comparison. Calibration remains available; `match_views` does not load fitted profiles.
- Retired: the non-M70 matcher, ETH-80 adapters and split utilities, episode pipeline, action/memory/learning packages, consolidator, synthetic 3D renderer, compatibility shims, learned logistic fusion harness, historical reports, corpus artifacts, and old research/evaluation trees. Recover them from `994eb3b` instead of reinstating forwarding modules.

- The image writer no longer builds symbolic or 3D observation state, Action/Effect/Size lens detections, or experimental front-end addresses. The disabled anti-phase, recurrent grouping, temporal Binder emissions, Stage 6 relation bundle, and alternate edge taxonomy were removed. The independently enabled contour successor remains. See `ed91da2` for the retired implementations.

## Second-pass settings audit (`ed91da2` → `b332a62`)

Relative to `ed91da2`, 74 public parameters were removed. That pass retained 352 parameters without changing their values. The default-on `PLACEMENT_ILLUMINANT_LINEAR` and `PLACEMENT_GRADED_POPULATIONS` settings were folded into their existing implementations rather than retained as alternate modes.

The remaining false defaults are intentional:

- `FE_SUBPIXEL_GABOR_ANCHOR`: enabled by the image graph recipe to place Gabor anchors at measured subpixel positions.
- `FE_SUBPIXEL_PEAK_POS`: enabled by the recipe to place contour peaks at subpixel positions.
- `FE_KEYPOINTS`: enabled by the recipe to write keypoint detections.
- `FE_PLACE_LAYER`: enabled by the recipe to write the keypoint Place layer.
- `KP_GRADED_SIMILARITY`: enabled by the recipe to register graded keypoint similarity.
- `KP_GRADED_POPULATION`: enabled by the recipe to register graded keypoint populations.
- `KP_POPULATION_PAYLOAD_STRICT`: opt-in validation raises on malformed population payloads instead of recording the anomaly.

Removed parameter names:

- `ACTIVATION_EMISSION_ENABLED`
- `AF_CHANNEL_GAP_RAD`
- `ANTIPHASE_ENABLED`
- `ANTIPHASE_MIN_CONFIDENCE`
- `ATTACHMENT_EVERY_NAMED_HOST`
- `BINOCULAR_DISPARITY_FROM_Z`
- `BOUNDARY_COMPLEXITY_PARTICIPATION`
- `CHROMATIC_COMBINED_SIMPLE_RETAINED`
- `CHROMATIC_OPPONENT_COLOR_CONSTANCY`
- `CHROMATIC_WINNER_SYMMETRIC`
- `CONTACT_CAP_ENABLED`
- `CONTACT_MAX_PER_NODE`
- `CONTRAST_MIN_OBS`
- `DEG_MAX`
- `DEG_MAX_3D`
- `EDGE_CROSS_SCALE_IDENTITY_ENABLED`
- `EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS`
- `EDGE_SPECIFICITY_CAP_SAME_SCHEMA`
- `EDGE_TAXONOMY_V2`
- `ETA_SEQ_AGE`
- `FE_CONTENT_PLACES`
- `FE_L3_SPINE`
- `FE_L4_JUNCTIONS`
- `FE_L6_ADDRESS`
- `FE_L6_SIGMA_CONTENT`
- `FE_SOFT_GATE_REACH_PX`
- `FE_SOFT_L3_L4_GATE`
- `FE_VECTOR_ADDRESS`
- `FIELD_BORDER_DISCARD_PER_CHANNEL`
- `GRAPH_STAGE6_RELATIONS`
- `HASH_BITS`
- `JUNCTION_MAX_GAP`
- `L4_CORNER_DEDUP_PX`
- `L4_CORNER_TURN_DEG`
- `MATCH_CONSENSUS_COUNT_ABSTENTIONS`
- `MATCH_EDGE_MASS_CONTAINMENT`
- `MATCH_GLOBAL_CONSISTENCY_ENABLED`
- `MATCH_KEEP_HIERARCHY_MEMBERS`
- `MATCH_NEIGHBOR_BIN_CREDIT`
- `MATCH_POPULATION_EMD`
- `MATCH_SKIP_INCOMPARABLE_RELATIONS`
- `MATCH_TEMPLATE_MEDIAN_EXEMPLAR`
- `MOTION_C50`
- `MOTION_COHERENCE_BINS`
- `MOTION_DIRECTION_BINS`
- `MOTION_RF_SIGMA_PX`
- `MOTION_SPEED_BINS`
- `MOTION_SPEED_MAX`
- `MOTION_TRANSPARENCY_BINS`
- `N_ANCHOR_MAX`
- `N_PROTO_MAX`
- `OCCLUSION_3D_MIN_DEPTH_DIFF`
- `ORIENTATION_ELONG_ABSENT_EMIT`
- `PERSISTENCE_CHANGE_THRESHOLD`
- `PLACEMENT_GRADED_POPULATIONS`
- `PLACEMENT_ILLUMINANT_LINEAR`
- `POLARITY_RICH_FIELD_UNIFIED`
- `Q_S`
- `RECURRENT_GROUPING_ENABLED`
- `RECURRENT_GROUPING_STEPS`
- `RF_MAX`
- `RICH_REGULARITY_CORRELATION`
- `RICH_ROUGHNESS_FULL_SCALE`
- `RICH_TEXTURE_ABSENT`
- `SIZE_LENS_ENABLED`
- `V2_MAX_CANDIDATES_PER_CATEGORY`
- `VECTOR_ADDRESS_DIM`
- `VECTOR_ADDRESS_MAX_K`
- `VECTOR_ADDRESS_SELF_WEIGHT`
- `W_CM`
- `W_HISTORY`
- `W_R`
- `W_SYNC`
- `W_T`

## C4 STRUCTURE calibration

Reproduce with `OPENBLAS_NUM_THREADS=1 python -m matching.m70.fit_structure`.
The ETH-80 mirror was `chenchkx/ETH-80` at `9243466b9ca5f15765c88fdaf17c4f10c15a8574`.
FIT used object folder `1` in each numeric category `1` through `8`: apple1,
car1, cow1, cup1, dog1, horse1, pear1, and tomato1. The fit read `000-000`,
`090-022`, and the warm transform of `000-000` at 128×128 (24 views, 2,400
Places). The per-slot population standard deviations respect the physical
floors. Temperature uses 400 independent Place draws per object across
`000-000` and `090-022` (seed 0), solving for mean per-dimension Gaussian
agreement of `exp(-1)`. No CONFIRM images enter this procedure; object folders
`10`, `2`, and `3` per category are reserved for CONFIRM (lexical order).
Only direct camera PNGs in each object folder are loaded; segmentation map
folders are excluded from FIT and CONFIRM.

## Proposal pooling and pose-consistent motifs

`match_views(..., proposal_pool="trimmed")` drops the lowest channel
agreement per candidate pair for the geometric-mean proposal vote only.
`"joint"` is the default. Neither option changes the raw channel readouts
or feature costs. Fitted motif evidence uses the center pairs of each pose
hypothesis and counts unsupported query centers as misses.

Run the predeclared ETH-80 comparison with:

```sh
OPENBLAS_NUM_THREADS=1 python -m matching.m70.evaluation \
  --dataset eth80 --size 128 --proposal-comparison
```

For the rotated and warm conditions, compare joint versus trimmed (both
multiply coverage), trimmed multiply versus trimmed separate, and
trimmed multiply with versus without pose-consistent motifs. For the warm
condition, compare `warm_trimmed` (no colour constancy) with `warm_grey_world`
and `warm_retinex`. Both sides of each pair use the same colour-constancy
mode and each mode's VS/motif profile is fitted on FIT only. The same CONFIRM
queries and impostors are used throughout; BAG is reported alongside each arm.

## E0 expanded ETH-80 decision protocol (opt-in)

Run `OPENBLAS_NUM_THREADS=1 python -u -m matching.m70.evaluation --dataset eth80 --size 128 --expanded-baseline`.
The legacy 24-query protocol and matching defaults are unchanged. E0 freezes
camera folder `1` in each of eight categories as FIT; folders `2` through
`10` are CONFIRM. Both `000-000` and `090-022` are required camera images.
Each CONFIRM query has one deterministic same-category and one cross-category
impostor, chosen by object/category index rather than by observed scores.
The same pairs are used in every arm. The run emits JSON lines with the
overall, within-category, and cross-category metrics, including ROC-AUC on
observed scores only, attempted counts, abstention counts, and scoring time.
An abstained positive loses top-1; a scored positive outranks an abstained
negative. FIT profiles are rebuilt independently for each view configuration;
no segmentation maps or CONFIRM scores enter fitting.
