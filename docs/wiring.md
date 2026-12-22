# Percept6 wiring and defaults

## What runs

| Stage | Code | Output |
| --- | --- | --- |
| Graph writer | `graph/build.py` → 2D observation → settling → lens dispatch and suppression → Binder → higher lenses | Graded signatures, anchor positions, typed edges and higher-tier positions. The same graph writer can be used without M70. |
| Dense sensing | `matching/m70/frontend.py` → `perception/local_difference.py` | Local luminance contrast, orientation and linear-light opponent measurements, with reflected borders. The dense field is sampled directly, not joined onto the graph as a second node layer. |
| Shared Places | `matching/m70/placemap.py` | Measured graph landmarks and dense candidates with local support and directed frames. Each Place has four distinct readout vectors. No masks or fixed lattice. |
| Channel geometries | `matching/m70/continuity.py` | Boundary continuation and turns; colour continuity and steps; surface folds and continuity; structural layout and symmetry. The four graphs share Place IDs, not edge sets. |
| Graded match | `matching/m70/correspondence.py` | Shared pairs and pose, coverage, and per-channel node and relation evidence. Missing relations do not become fabricated edges. |

`recognition.build_view` decodes one RGB snapshot for both graph and dense measurements. Optional colour correction changes the colour fields used by both Place readouts and colour edges. Geometry and surface shading still measure the original luminance; they do not use illuminant gains. Grey-world gains act on linear RGB. If the corrected image's highest channel value exceeds 1, the entire image is divided by that value, preserving RGB ratios rather than clipping channels independently.

## Defaults

| Entry point | Defaults |
| --- | --- |
| `recognition.ViewConfig` | `colour_constancy="none"`; `edge_graph_mode="all_pairs"` (`"knn"` is opt-in). |
| `placemap.build_place_map` | Target 150 Places; no ROI; `pool_mode="point"`, `frame_mode="radial"`, `boundary_orient_mode="hist8"`, `boundary_flag_mode="kernel"`, `separate_border_own=False`, `colour_constancy="none"`, `surface_lum_only=False`, `frame_source="anchors"`, `structure_mode="image_polar"`. |
| `correspondence.match_pair` | `assign_mode="union_best"`, `selection="blended"`, `coverage_mode="multiply"`, `vote_mode="joint"`, `edge_weight_mode="coupled"`, `refine_mode="robust"`, `kind_mode="strict"`, `kernel_mode="per_dim"`, fixed similarity, Tukey channel aggregation, structure floor on, and mean warped relational agreement with no pair cap. |

`surface_lum_only=False` retains the current surface readout, including its flank evidence. Channel-specific readouts and geometry do not imply that every underlying sensory cue is exclusive to one channel.

## Cache and provenance

`graph/cache.py` keys the graph by image pixel bytes, shape, dtype, live settings and graph-writer source. The dense in-process cache keys by encoded image contents and only the settings read by the dense path: the normaliser, chromatic bank, luminance transfer and adaptation, and Gabor/filter configuration. Changing a Binder-only setting cannot invalidate the dense field; replacing an image at the same path does.

The source and settings helpers now live in `graph/cache.py` and `core/digests.py`. M70 provenance distinguishes maps, channel geometries and full-code artifacts. Old graph caches and stamped artifacts are not migrated or restamped. Rebuild views and refit any optional profiles under the current sources before comparing results.

## Optional and retired

- Retrieval is an explicit coarse ranking/pruning tool, not fine-match evidence. The default public path does not call it.
- Attention, salience, dorsal cues, 3D bundle composition, and bounded/adaptive weighting remain callable, but do not automatically act on the public pair comparison. Calibration remains available; `match_views` does not load fitted profiles.
- Retired: the non-M70 matcher, ETH-80 adapters and split utilities, episode pipeline, action/memory/learning packages, consolidator, synthetic 3D renderer, compatibility shims, learned logistic fusion harness, historical reports, corpus artifacts, and old research/evaluation trees. Recover them from `994eb3b` instead of reinstating forwarding modules.
