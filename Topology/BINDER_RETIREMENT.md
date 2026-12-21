# `orchestration/binder.py` — salvage and retirement audit (M70 v2.3.1)

`orchestration/binder.py` is **not removed** in this change. Live legacy
callers still import it, so removal would break the repository. It is kept
unchanged and remains **outside the M70 hot path**: no module under
`matching/m70/` imports `orchestration.binder` (verified by grep/AST).

## Non-doc code importers (whole repo, excluding `archive/`)

Runtime:
1. `eth80_frontend.py` — imports `orchestration.binder` as a module and
   `from orchestration.binder import Binder`; builds the graph.
2. `memory/cores.py` — three lazy imports of `UNDIRECTED_EDGE_TYPES`.
3. `memory/builder.py` — `from orchestration.binder import _map_family`.
4. `matching/canonical_order.py` — lazy `from orchestration.binder import
   serialize_tuple, serialize_value` (these are re-exports of
   `core.hashing`; no binder logic needed).

Tests / source-inspection callers:
5. `tests/test_m57_endstop_strength.py` — `_terminal_strength`.
6. `tests/test_m58_f8_edges.py` — `Binder` plus source-text assertions.
7. `tests/test_m61_step4a_clique.py` — `Binder._material_clique`.
8. `tests/test_m62_clique.py` — `Binder._material_clique`.
9. `tests/test_m63_d20_surface_grouping.py` — `Binder` import and pipeline
   ordering check.
10. `tests/test_m64_phase2_3_edge_slots_curve.py` — imports
    `orchestration.binder` to inspect source.
11. `tests/test_m60a3_topology.py` — reads `orchestration/binder.py` source
    directly (no module import).

No `matching/m70/` module imports `orchestration.binder` (AST test in
`tests/test_m70_hygiene.py`).

Non-import references (hashes/reports/flags/tools, not callers):
`eth80_frontend.py::_FRONTEND_SOURCE_FILES`, `matching/core_digests.py`
(`KERNEL_SOURCES` digest entry), `tests/test_m14_switch_digest.py`,
`Topology/m34_audit.py` (root-seed string), `work/tools/m64_c3_wiring.py`
(line-number wiring map), `work/tools/m62_m6_bundle.py` (bundle manifest),
and docs/patches under `Topology/`, `results/`, `work/tools/_*.txt`,
`work/topology/`.
`orchestration/pipeline.py` owns a `self.binder` instance passed in by the
caller but does not import `orchestration.binder` itself.

## Salvaged into `matching/m70/` (pure, stateless, non-redundant)

### `matching/m70/geometry_ops.py`
- `_axial_wrap` → `axial_wrap(x)`
- `_axial_mean` → `axial_mean(a, b)`
- `_assoc_pair_geometry` → `assoc_pair_geometry(...)`
  (`eps` is an explicit default instead of `P.EPSILON`; returns `None` for
  coincident/non-finite inputs)
- `_footprint` (pure point-set part) → `footprint(points)`
  (dimension-agnostic centre + half-diameter extent; extent `None` below two
  distinct points; O(m²) note for large member sets)
- `_size_ratio` → `size_ratio(...)`
  (declared positive scales first, else positive extents, else `None`)
- `_containment_values` (pure measurement part) → `containment_values(...)`
  (footprint centres, `.xyz` absent as `None`, zero-separation bearing `None`,
  single-member self-comparison all absent)

### `matching/m70/graph_keys.py`
- `_canonical_node_key` → `canonical_node_key(source, nid)` plus
  `content_key_index(source)`; no cache attribute is written onto the graph
- `_canonical_pair_key` → `canonical_pair_key(source, u, v)`
- `_median_nn_distance` → `median_nn_distance(points)`
  (returns `None` below two finite points; explicit O(N²) small-N reference
  note with kNN/spatial-index guidance)
- `_effective_degree_radius` → `effective_degree_radius(l_med, ...)`
  (pure formula with explicit `kappa`/`floor` defaults, no mutable step state)
- `_material_clique` → `symmetric_knn_filter(candidates, k, node_positions)`
  (deterministic symmetric union kNN, local per-node ranking,
  distance/salience/node-id tie-break, `k <= 0` returns the input object)

## Skipped as redundant or legacy-coupled
- `_surface_normal` — coupled to legacy `Detection` / `SURFACE_PATCH`
  quantized slot numbers; M70 placemap builds normals from its own dense
  field, so a second slot-number reader would be stale duplication.
- `_member_geometry` — superseded by `containment_values`; its declared-scale
  logic is covered by `size_ratio`, its footprint-centre logic by `footprint`,
  and its zero-separation `atan2(0,0) -> 0` angle was a fake measurement.
- `_terminal_strength` — depends on legacy `Detection.sigma.population` and
  `core.registries.slot_axes`/`population_axis`; not a pure stateless numeric
  helper and has no M70 readout equivalent (M70 consumes numeric vectors, not
  graded `TypedSignature` populations).
- Binder/`Detection` wrapper portions of `_footprint`, `_containment_values`,
  `_canonical_*` cache mutation, and `_material_clique` static method wrapper
  were not copied; only their pure math was kept.

## Concrete decoupling steps before retirement
1. Move `_map_family` (and `ConceptFamily` rule logic) to a small
   `matching/family_rules.py` (or `memory/family_rules.py`), update
   `memory/builder.py` import, then remove it from `binder.py`.
2. Change `memory/cores.py` to import `UNDIRECTED_EDGE_TYPES` from
   `core.types` (where `binder.py` already re-exports it).
3. Change `matching/canonical_order.py` to import `serialize_tuple` and
   `serialize_value` directly from `core.hashing`.
4. Point `tests/test_m57_endstop_strength.py` at the graded-axis reader moved
   to a legacy helper (or keep `_terminal_strength` only in a compatibility
   shim); update `test_m61_step4a_clique.py` / `test_m62_clique.py` to exercise
   `matching.m70.graph_keys.symmetric_knn_filter` (or a legacy test-local copy)
   while preserving their documented behavior.
5. Update source-inspection tests (`test_m58_f8_edges.py`,
   `test_m60a3_topology.py`, `test_m63_d20_surface_grouping.py`,
   `test_m64_phase2_3_edge_slots_curve.py`) to inspect the decoupled modules
   or move to behavior tests, and update `eth80_frontend.py` / `pipeline.py`
   to construct the legacy binder from a compatibility package path.
6. Only after all legacy callers are redirected and the full legacy test
   suite passes, move `orchestration/binder.py` to `archive/` (or delete it)
   and keep this retirement note in `Topology/`.

Until step 6 is completed, `orchestration/binder.py` stays frozen and
untouched by M70 work.
