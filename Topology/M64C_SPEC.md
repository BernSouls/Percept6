# M64-C / C2 — FRONT-END SPECIFICATION TABLE

Read-only audit. One line per stage: **what it computes**, the **property** it is
based on, and the **file:line** that does it. Marks:

- **IMPLEMENTED-AND-CONSUMED** — producer emits; a downstream consumer reads it
  (matcher edge term / signature slots / higher lens).
- **IMPLEMENTED-UNCONSUMED** — producer emits but nothing reads it (dead).
- **PARTIAL** — present but incomplete against the stage's stated property.
- **ABSENT** — not implemented.

Scope: the graph-build front end (`eth80_frontend.build_graph`, `lenses/*`,
`perception/*`, `orchestration/binder.py`). The matcher consumes the graph
generically — `matching/alignment.py::_pair_class_index` (line 351) and
`_edge_class_name` (line 317) count preserved edges **by class name**, so every
edge kind that is emitted is consumed by the edge-preservation term.

---

## V1 — RETINOTOPIC FIELDS (tier 1; no lens declaration; `_emit` at `lenses/base.py:1220`, `k=lens_name` at `:1298`)

| Computation | Property | file:line | Mark |
|---|---|---|---|
| Gabor quadrature (simple/complex cells) | oriented complex-valued Gabor response; quadrature `ev`/`od` → phase & amplitude | `perception/filters.py:253` (`_gabor_kernel`); `lenses/base.py:2424` (`_run_orientation_gabor`) | IMPLEMENTED-AND-CONSUMED |
| Divisive normalisation across orientation & space | gain control: divide by pooled spatial + cross-orientation activity | `perception/contour_field.py:609` (`divisive_normalize`); params `:99-105` (`DIVISIVE_SIGMA`, `DIVISIVE_POOL_*`), `:260-262` (`DIVISIVE_W_SPATIAL`/`W_CROSS`, `FIELD_DIVISIVE_THETA_SELECTIVE`) | IMPLEMENTED-AND-CONSUMED |
| Orientation field (peaks → segments) | local-maxima quantisation of the Gabor field into oriented segments | `lenses/base.py:2154` (`_run_orientation`); `:2336/:2353` (`ORIENTATION_SEGMENT`/`ORIENTATION` class_); emission `:2711-2712` (`k="Orientation"`) | IMPLEMENTED-AND-CONSUMED |
| Polarised orientation (OrientationPol) | orientation + local polarity sign, separate family/anchors | `lenses/base.py:2805` (`_run_orientation_pol`); emission `:2901` (`"OrientationPol"`) | IMPLEMENTED-AND-CONSUMED |
| Double-opponent colour | opponent channels `rg`/`by` + luminance + saturation + hue per anchor | `lenses/base.py:1500` (`_run_color`); `class_="COLOR"` `:1548`; legacy RGB fallback `:1603` (`COLOR_LEGACY`); opponent sampling `perception/chain_flanks.py:114-158` | IMPLEMENTED-AND-CONSUMED |
| ON/OFF polarity | local luminance sign at an anchor (signed polarity bin) | `lenses/base.py:3190` (`PolarityLens._anchor_polarity`), `:3237` (`compute_polarity_bin`) | IMPLEMENTED-AND-CONSUMED |
| End-stopping | response suppressed when a ridge terminates (length-limited orientation) | `lenses/derived_common.py:1067` (`compute_endstopped_map`), `:1119` (`endstopped_map_for`); emission `lenses/derived_base.py:267` (`k="EndStopped"`, `class_="ENDSTOPPED"`) | IMPLEMENTED-AND-CONSUMED |
| Boundary profile | boundary-anchored contour profile (curvature + completion) | `lenses/base.py` `_run_boundary`; `class_="BOUNDARY_ANCHORED"` `:1466`, `class_="BOUNDARY"` `:1481` | IMPLEMENTED-AND-CONSUMED |
| Texture | local texture richness/pattern at anchors | `lenses/base.py:1788` (`_run_texture`); emission `:1937` (`k="Texture"`, `class_="TEXTURE"` `:1877`) | IMPLEMENTED-AND-CONSUMED |
| Onset (recency) | presence-transition recency | `lenses/base.py` `_run_onset`; emission `k="Onset"` | IMPLEMENTED-AND-CONSUMED (event lenses) |

**V1 node classes emitted** (via `_emit`): `Orientation`, `OrientationPol`, `Color`,
`Boundary`, `Texture`, `Polarity`, `EndStopped`, `Onset`.

---

## V2 — STRUCTURAL EVENT TIERS (tier 2 lens declarations, `lenses/derived_common.py:313-444`)

| Computation | Property | file:line | Mark |
|---|---|---|---|
| Contour integration (association field) | collinear/co-circular facilitation modulating contour linking | `perception/contour_field.py:950` (`_integrate_one`), modulatory AF `:934/:995`; `lenses/v2.py:561` (`edge_association_strength`), gate `:685` | IMPLEMENTED-AND-CONSUMED |
| Peak (CONTOUR_PEAK) | 1D structural event: contour-field peak quantised | `lenses/peak_lens.py` (Peak lens; emits `CONTOUR_PEAK` only) | IMPLEMENTED-AND-CONSUMED |
| Chain (PEAK_CHAIN) | peaks grouped along a ridge | `lenses/chain_lens.py`; emission `:409` (`k=K_CHAIN`) | IMPLEMENTED-AND-CONSUMED |
| Border ownership | which side (figure/ground) owns a boundary edge | `lenses/v2.py:163` (`BorderOwnershipLens`); emission `:250` (`k="BorderOwnership"`, `class_="BORDER_OWNERSHIP"` `:238`, `relation="FIGURE_SIDE_FIELD"`); ownership math `perception/ownership.py` | IMPLEMENTED-AND-CONSUMED |
| Contour (spine) | the contour spine, one node per physical segment | `lenses/v2.py:578` (`ContourLens`); emission `:902` (`k="Contour"`, `class_="CONTOUR"`, `relation="ARC_FRAGMENT"`) | IMPLEMENTED-AND-CONSUMED |
| Junctions (families + residual) | junction topology → family (Corner/T/Y) + residual | `lenses/v2.py:1203` (`JunctionLens`); `junction_family` `:1169`; emission `:1571` (`k=node_kind`); families `lenses/derived_common.py:176` (`JUNCTION_FAMILY_KINDS`), `core/junction_families.py` (extensions `L`,`Arrow`) | IMPLEMENTED-AND-CONSUMED |
| Corners | corner landmark on a chain | `lenses/corner_lens.py`; `K_CORNER="Corner"` `:44`; emission `:219` (`k=K_CORNER`); links `perception/chain_formation.py:401` (`_corner_links`) | IMPLEMENTED-AND-CONSUMED |
| EndStopped (termination) | terminated ridge landmark | `lenses/derived_base.py:267` | IMPLEMENTED-AND-CONSUMED |
| Texture/Colour boundary | material discontinuity: texture flank vs colour flank | `lenses/v2.py:1597` (`TextureBoundaryLens`); emission `:1900` (`k="TextureBoundary"` or `"ColorBoundary"`, `class_=_cls` `:1904`) | IMPLEMENTED-AND-CONSUMED |
| Illusory contours | modal completion across EndStopped+Termination | `lenses/v4.py:869` (`IllusoryContourLens`); emission `:999` (`k="IllusoryContour"`, `class_="ILLUSORY_CONTOUR"`, `relation="MODAL_COMPLETION"`) | IMPLEMENTED-AND-CONSUMED (emits; see C3 for induced-edge consumption) |

**V2 node classes emitted**: `CONTOUR_PEAK`, `PEAK_CHAIN`, `BorderOwnership`,
`Contour`, `Junction` (+ families `Corner`,`T`,`Y`,`L`,`Arrow`), `Corner`,
`EndStopped`, `TextureBoundary`, `ColorBoundary`, `IllusoryContour`.

---

## V4 — SURFACE / SHAPE TIERS (tier 3 lens declarations)

| Computation | Property | file:line | Mark |
|---|---|---|---|
| Curvature landmarks (object-centred) | contour curvature sequence/profile, placed relative to the object | `lenses/derived_common.py:696` (`_canonical_curvature_measurements`), `:772` (`_canonical_curvature_sequence`), `:1223` (`sample_curvature_profile`); signed curvature `perception/chain_polylines.py:110` (`signed_curvature_sequence`), `:131` (`curvature_histogram`); field `perception/contour_field.py:1087` (`curvature_field`) | IMPLEMENTED-AND-CONSUMED |
| ContourFragment (V4 fragment) | object-centred V4 fragment on a contour, own place + tangent | `lenses/base.py:1379` (`k="ContourFragment"`, `class_="CONTOUR_FRAGMENT"`, `relation="OBJECT_CENTERED_V4"`) | IMPLEMENTED-AND-CONSUMED |
| Surface (material carrier) | one surface per chain: material + shape + colour | `lenses/v4.py:482` (`SurfaceLens`); emission `:849` (`k="Surface"`, `class_="SURFACE_PATCH"`, `relation="SURFACE_MATERIAL"`); surface population `:149` (`_surface_population`) | IMPLEMENTED-AND-CONSUMED |
| SurfaceFragment | finer surface fragment | `lenses/surface_fragment_lens.py`; `SURFACE_FRAGMENT_K="SurfaceFragment"` `:81`; emission `:206` | IMPLEMENTED-AND-CONSUMED |
| RegionShape (global shape) | 2D global shape descriptor (curvature histogram, area, elongation) | `lenses/v4.py:1665` (`RegionShapeLens`); `_region_shape_measurements` `:406`; emission `:1741` (`k="RegionShape"`, `class_="REGION_SHAPE"`) | IMPLEMENTED-AND-CONSUMED |
| CurveComplex | 2D global curve complex over Contour+Junction | `lenses/v4.py:1043` (`CurveComplexLens`); emission `:1438` (`k="CurveComplex"`, `class_="CURVE_COMPLEX"`) | PARTIAL — see note: on the 16 DEV graphs the CurveComplex link rule never fires (0 contours reach it); emitted only when grouping inputs exist. Marked PARTIAL (structure present, live on this corpus). |
| Dense field (chromatic) | dense place field; chroma emit is flag-gated | `lenses/dense_field.py:77` (`as_detections`); `DENSE_FIELD_CHROMA_EMIT` gate `:99-114` (default OFF) | IMPLEMENTED-AND-CONSUMED (chroma sub-path is a flag, default OFF — bit-identical until enabled) |

**V4 node classes emitted**: `ContourFragment`, `Surface`, `SurfaceFragment`,
`RegionShape`, `CurveComplex` (PARTIAL on corpus), plus dense-field nodes (flag).

---

## VIEW-TUNED GRAPH (the assembled graph)

| Computation | Property | file:line | Mark |
|---|---|---|---|
| Pipeline assembly (V1→V2→V4, settle route, surround suppression) | one image → situation-window subgraph | `eth80_frontend.py:583` (`build_graph`); surround suppression `orchestration/pipeline.py::surround_suppress`; settle loop `dynamics/settle.py` | IMPLEMENTED-AND-CONSUMED |
| ImageGraph dataclass | the graph the matcher consumes (nodes, edges, signatures, anchors) | `eth80_frontend.py:435` (`ImageGraph`); node map `:442` | IMPLEMENTED-AND-CONSUMED |
| Situation-window subgraph | induced subgraph + edge params | `core/graph_types.py` (`Subgraph`); `eth80_frontend.py:858-880` | IMPLEMENTED-AND-CONSUMED |
| Cache key (graph identity) | pixels + switch suffix + source digest | `matching/placement_cache.py::key_for`; `eth80_frontend.py:373` (`switch_suffix`), `:387` (`frontend_source_digest`) | IMPLEMENTED-AND-CONSUMED (F5 fixed in C0b) |

---

## NODE-CLASS REGISTRY (every node class the front end can emit)

| Node class (`k`) | Producer | file:line | Consumed by | Mark |
|---|---|---|---|---|
| Orientation | V1 `_run_orientation_gabor` | `lenses/base.py:2712` | Contour, Junction, higher lenses | IMPLEMENTED-AND-CONSUMED |
| OrientationPol | V1 `_run_orientation_pol` | `lenses/base.py:2901` | Contour, Junction | IMPLEMENTED-AND-CONSUMED |
| Color | V1 `_run_color` | `lenses/base.py:1548` | Surface, TextureBoundary | IMPLEMENTED-AND-CONSUMED |
| Boundary | V1 `_run_boundary` | `lenses/base.py:1481` | Surface, Contour | IMPLEMENTED-AND-CONSUMED |
| Texture | V1 `_run_texture` | `lenses/base.py:1937` | Surface, TextureBoundary | IMPLEMENTED-AND-CONSUMED |
| Polarity | V1 PolarityLens | `lenses/base.py:3190` | matcher signature slots | IMPLEMENTED-AND-CONSUMED |
| EndStopped | V1/V2 endstopped map | `lenses/derived_base.py:267` | IllusoryContour | IMPLEMENTED-AND-CONSUMED |
| Onset | V1 `_run_onset` | `lenses/base.py` | event lenses | IMPLEMENTED-AND-CONSUMED |
| CONTOUR_PEAK | Peak lens | `lenses/peak_lens.py` | Chain, Corner | IMPLEMENTED-AND-CONSUMED |
| PEAK_CHAIN | Chain lens | `lenses/chain_lens.py:409` | BorderOwnership, Surface, Corner, RegionShape | IMPLEMENTED-AND-CONSUMED |
| BorderOwnership | BorderOwnershipLens | `lenses/v2.py:250` | Surface, Contour | IMPLEMENTED-AND-CONSUMED |
| Contour | ContourLens | `lenses/v2.py:902` | CurveComplex, binder edge emitters | IMPLEMENTED-AND-CONSUMED |
| Junction (+Corner/T/Y/L/Arrow) | JunctionLens | `lenses/v2.py:1571` | CurveComplex, binder | IMPLEMENTED-AND-CONSUMED |
| Corner | CornerLens | `lenses/corner_lens.py:219` | binder edge emitters | IMPLEMENTED-AND-CONSUMED |
| TextureBoundary | TextureBoundaryLens | `lenses/v2.py:1900` | binder, matcher | IMPLEMENTED-AND-CONSUMED |
| ColorBoundary | TextureBoundaryLens | `lenses/v2.py:1900` | binder, matcher | IMPLEMENTED-AND-CONSUMED |
| IllusoryContour | IllusoryContourLens | `lenses/v4.py:999` | binder (ILLUSORY_INDUCER, flag-gated) | IMPLEMENTED-AND-CONSUMED |
| Surface | SurfaceLens | `lenses/v4.py:849` | matcher, surface fold | IMPLEMENTED-AND-CONSUMED |
| SurfaceFragment | SurfaceFragmentLens | `lenses/surface_fragment_lens.py:206` | matcher | IMPLEMENTED-AND-CONSUMED |
| RegionShape | RegionShapeLens | `lenses/v4.py:1741` | matcher | IMPLEMENTED-AND-CONSUMED |
| CurveComplex | CurveComplexLens | `lenses/v4.py:1438` | matcher | PARTIAL (link rule never fires on DEV corpus) |
| ContourFragment | V4 fragment emitter | `lenses/base.py:1379` | matcher, attachment | IMPLEMENTED-AND-CONSUMED |
| Keypoint (CornerPoint/Blob/BoundaryArc) | KeypointLens (`FE_KEYPOINTS`, default OFF) | `lenses/keypoints.py:660`; `LENS_OF_KIND` `:42` | matcher | IMPLEMENTED-AND-CONSUMED (flag, default OFF — bit-identical) |
| DenseField | dense field (`DENSE_FIELD_CHROMA_EMIT`, default OFF) | `lenses/dense_field.py:106` | matcher (place join) | IMPLEMENTED-AND-CONSUMED (flag, default OFF) |

---

## EDGE-KIND REGISTRY (every edge kind; 28 appear with mass on DEV graphs)

Producers are `Binder` methods (`orchestration/binder.py`); the matcher consumes
all emitted kinds generically via `matching/alignment.py:317,351`.

| Edge kind | Producer method | file:line | Default | On real graphs | Mark |
|---|---|---|---|---|---|
| EDGE_ORIENTATION_JUNCTION | `_run_orientation_junction` | `binder.py:7369` | ON | 17755 | IMPLEMENTED-AND-CONSUMED |
| EDGE_ORIENTATION_BEND | `_run_orientation_bend` | `binder.py:7352` | ON | 13542 | IMPLEMENTED-AND-CONSUMED |
| EDGE_BORDER_OWNERSHIP_EDGE | `_run_border_ownership_edge` | `binder.py:2832` (emits `EDGE_BORDER_OWNERSHIP`) | ON | 10228 | IMPLEMENTED-AND-CONSUMED |
| EDGE_TEXTURE_BOUNDARY_EDGE | `_run_texture_boundary_edge` | `binder.py:3842` (emits `EDGE_TEXTURE_BOUNDARY`) | ON | 9756 | IMPLEMENTED-AND-CONSUMED |
| EDGE_SURFACE_FOLD | `_run_surface_fold` | `binder.py:4047` | ON | 7073 | IMPLEMENTED-AND-CONSUMED |
| EDGE_CONTOUR_CONTINUITY | `_run_contour_continuity` | `binder.py:1911` | ON | 3308 | IMPLEMENTED-AND-CONSUMED |
| EDGE_CONTOUR_ORIENTATION | `_run_contour_orientation` + `_run_peak_chain_orientation` | `binder.py:2140`,`2187` | ON | 3217 | IMPLEMENTED-AND-CONSUMED |
| EDGE_RADIALITY | `_run_radiality` | `binder.py:4314` | ON | 2668 | IMPLEMENTED-AND-CONSUMED |
| EDGE_BOUNDARY_SUCCESSOR | `_run_boundary_successor` | `binder.py:1310` (`cls`) | flag `GRAPH_CONTOUR_SUCCESSOR`/`GRAPH_STAGE6_RELATIONS` | 2542 | IMPLEMENTED-AND-CONSUMED (flag-gated) |
| EDGE_REGION_CONTENT | `_run_part_content` | `binder.py:6354` (emits `EDGE_REGION_CONTENT`) | ON (lo_pit) | 1826 | IMPLEMENTED-AND-CONSUMED |
| EDGE_ORIENTATION_CONTINUITY | `_run_orientation_continuity` | `binder.py:6486` | ON | 1656 | IMPLEMENTED-AND-CONSUMED |
| EDGE_COCIRCULAR | `_run_cocircular` | `binder.py:3353` | ON | 1442 | IMPLEMENTED-AND-CONSUMED |
| EDGE_SHARED_BOUNDARY | `_run_shared_boundary` | `binder.py:3615` | ON | 1351 | IMPLEMENTED-AND-CONSUMED |
| EDGE_TOPOLOGY | `_run_topology` | `binder.py:6011` | ON | 1092 | IMPLEMENTED-AND-CONSUMED |
| EDGE_SPIRALITY | `_run_spirality` | `binder.py:4169` | ON | 887 | IMPLEMENTED-AND-CONSUMED |
| EDGE_COLOR_OPPONENT_BORDER | `_run_color_opponent_border` | `binder.py:4452` | ON | 850 | IMPLEMENTED-AND-CONSUMED |
| EDGE_JUNCTION_CONTOUR | `_run_junction_contour` | `binder.py:2033` | ON | 730 | IMPLEMENTED-AND-CONSUMED |
| EDGE_CURVATURE_SIGN_CONTINUITY | `_run_curvature_sign_continuity` | `binder.py:3195` | ON | 472 | IMPLEMENTED-AND-CONSUMED |
| EDGE_PARALLEL | `_run_parallel` | `binder.py:2721` | ON | 434 | IMPLEMENTED-AND-CONSUMED |
| EDGE_CURVE_CONTAINMENT | `_run_curve_containment` | `binder.py:2521` | ON | 326 | IMPLEMENTED-AND-CONSUMED |
| EDGE_JUNCTION_ORIENTATION | `_run_junction_orientation` | `binder.py:2259` | ON | 321 | IMPLEMENTED-AND-CONSUMED |
| EDGE_DEGREE | `_run_degree` | `binder.py:6114` | ON | 311 | IMPLEMENTED-AND-CONSUMED |
| EDGE_CO_LOCATED | `_run_co_located` | `binder.py:7244` | ON | 216 | IMPLEMENTED-AND-CONSUMED |
| EDGE_LINE_TERMINATION | `_run_line_termination` | `binder.py:4965` | ON | 181 | IMPLEMENTED-AND-CONSUMED |
| EDGE_CONCENTRICITY | `_run_concentricity` | `binder.py:3739` | ON | 93 | IMPLEMENTED-AND-CONSUMED |
| EDGE_AMODAL_LINK | `_run_amodal_link` | `binder.py:3513` | ON | 75 | IMPLEMENTED-AND-CONSUMED |
| EDGE_CONTACT | `_run_contact` | `binder.py:6195` | ON | 51 | IMPLEMENTED-AND-CONSUMED |
| EDGE_SYMMETRY | `_run_symmetry` | `binder.py:3446` | ON | 7 | IMPLEMENTED-AND-CONSUMED |

**Edge kinds in the enum that DO NOT appear on DEV graphs** (emit 0 or flag-gated
OFF — detailed in C3; listed here so every enum member appears):

| Edge kind | Producer | file:line | Default | Mark |
|---|---|---|---|---|
| EDGE_SURFACE_GROUPING | `_run_surface_grouping` | `binder.py:6660` | ON | PARTIAL — emits 0 on DEV (needs surface-similarity groups) |
| EDGE_CURVATURE | `_run_curvature` | `binder.py:6896` | ON | PARTIAL — emits 0 on DEV |
| EDGE_OCCLUSION | `_run_anti_phase_border_ownership`/`_run_anti_phase_containment` | `binder.py:3002,3065` | flag `GRAPH_STAGE6_RELATIONS` | IMPLEMENTED-UNCONSUMED on DEV (flag OFF; occlusion channels) |
| EDGE_PART_CONTAINMENT | (removed — see `binder.py:812` comment) | — | — | ABSENT (removed; dead work) |
| EDGE_BOUNDARY_ATTACHMENT | `_run_boundary_attachment` | `binder.py:1267` | flag `GRAPH_STAGE6_RELATIONS` | IMPLEMENTED-UNCONSUMED on DEV (flag OFF) |
| EDGE_ILLUSORY_INDUCER | `_run_illusory_inducer` | `binder.py:1372` | flag `GRAPH_STAGE6_RELATIONS` | IMPLEMENTED-UNCONSUMED on DEV (flag OFF) |
| EDGE_MOTION_OPPOSITION | `_run_color_opponent_border` neighbour | `binder.py:4676` | ON | IMPLEMENTED-UNCONSUMED on DEV (emits 0 — motion channel absent on static images) |
| EDGE_BINOCULAR_DISPARITY | `_run_cross_scale_identity` neighbour | `binder.py:4938` | ON | IMPLEMENTED-UNCONSUMED on DEV (disparity channel absent) |
| EDGE_CROSS_SCALE_IDENTITY | `_run_cross_scale_identity` | `binder.py:4705` | ON | IMPLEMENTED-UNCONSUMED on DEV (emits 0) |
| EDGE_CO_MOTION | (co-motion channel) | `binder.py:5794` | ON | IMPLEMENTED-UNCONSUMED on DEV (motion channel absent) |
| EDGE_SOURCE_FRAME_PLACEMENT | `matching/placement_edges.py` | `:764,913` | ON | IMPLEMENTED-AND-CONSUMED (placement payload; distinct from matcher edge term) |
| EDGE_DENSE_IN_PLACE / EDGE_DENSE_PROXIMITY | dense layer join | `matching/placement_edges.py` | flag | IMPLEMENTED-AND-CONSUMED (dense layer) |

---

## C2 SUMMARY

- **V1**: all nine retinotopic computations (Gabor quadrature, divisive
  normalisation, orientation, polarised orientation, double-opponent colour,
  ON/OFF polarity, end-stopping, boundary, texture, onset) are
  IMPLEMENTED-AND-CONSUMED.
- **V2**: contour integration, peak, chain, border ownership, contour, junctions
  (+families), corners, end-stopping, texture/colour boundary, illusory contours
  all IMPLEMENTED-AND-CONSUMED.
- **V4**: curvature landmarks, contour fragments, surface, surface fragment,
  region shape IMPLEMENTED-AND-CONSUMED. **CurveComplex PARTIAL** — the link rule
  never fires on the 16 DEV graphs (0 contours reach it); structure present but
  not live on this corpus.
- **Every node class and edge kind appears** in the registries above. The 28
  DEV edge kinds are IMPLEMENTED-AND-CONSUMED; the remaining enum members are
  PARTIAL (emit 0 on static DEV) or IMPLEMENTED-UNCONSUMED (flag-gated OFF), and
  `EDGE_PART_CONTAINMENT` is ABSENT (removed as dead work).
- No ABSENT stage: every stage named in the mission has an implementation.
