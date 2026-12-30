# 00_contracts — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/contracts/mechanisms.contracts.concept_mechanisms.fixed_features.py` | 269 | `ConceptFamily` Enum :16, `Edge` :26, `ConceptGraph` :39-269 (pattern-node store) |
| `mechanisms/contracts/_text.py` | 800 | Runtime default constants; imported as `mechanisms.contracts._text` |
| `mechanisms/contracts/__init__.py` | 0 | package marker |
| `mechanisms/contracts/digests.py` | 27 | `source_digest` :9, `settings_digest` :20 |
| `mechanisms/contracts/graded_features.py` | 90 | `NamedFeature` :40, `feature_similarity` :62 |
| `mechanisms/contracts/mechanisms.fixed_features_types.py` | 168 | `Submechanisms.fixed_features` :18, `edge_params_for` :79, `anchor_positions_for` :113 |
| `mechanisms/contracts/hashing.py` | 181 | `serialize_*` :18-110, `hash_64/128` :112-155, `clamp` :157, zero project imports by contract |
| `mechanisms/contracts/junction_families.py` | 2 | `JUNCTION_FAMILY_EXTENSIONS=('L','Arrow')` :2 |
| `mechanisms/contracts/keypoint_classes.py` | 262 | constitution/registry: `register` :115, `population_of` :196 |
| `mechanisms/contracts/place_key.py` | 127 | **place identity**: `node_key` :110, `salted_sig_hash` :94, `sig_hash_of` :115 |
| `mechanisms/contracts/population.py` | 508 | graded population coding: `PopAxis` :46, `centered_cosine` :267, `population_similarity` :389 |
| `mechanisms/contracts/population_distance.py` | 503 | per-axis graded distance: `population_distance` :189, `population_similarity_masked` :268, `DEFAULT_COVERAGE_FLOOR=1.0` :56, `DEFAULT_VETO_DISTANCE=1.0` :62 |
| `mechanisms/contracts/quantize.py` | 138 | pure bin/angle quantizers: `q_linear` :16, `theta_to_bin` :136 |
| `mechanisms/contracts/registries.py` | 2174 | slot layouts + population axes per lens class: `SlotSpec` :516, `quantise` :662, `ClassSchema` :1933 |
| `mechanisms/contracts/schema.py` | 2357 | edge schemas: `EdgeParams` :1511, `edge_params` :1129, `polymorphic_edge_similarity` :2025 |
| `mechanisms/contracts/slots.py` | 371 | ONE registry accessor: `slot_value` :218, `slot_index` :201, region-shape sentinels :274-277 |
| `mechanisms/contracts/spatial.py` | 107 | `SpatialHash` :19, `normalize_2d` :75, pyramids :93 |
| `mechanisms/contracts/types.py` | 921 | `TypedSignature` :353, `Detection` :698, `EdgeType` :66, similarity impls :481/:584 |
| `mechanisms/contracts/contracts.py` | 856 | **v1 contract**: `READOUT_DIMS` :86 (58/61/33/29), `Place` :328, `PlaceReadouts` :451, `PlaceMap` :770, schemas :31-37 |
| `mechanisms/contracts/m70_digests.py` | 50 | code-digest provenance: `provenance` :29, `verify` :43 |
| `mechanisms/contracts/geometry_ops.py` | 44 | `size_ratio` :24 (sole survivor; dead helpers removed Part 2C-GEO) |
| `mechanisms/contracts/mechanisms.fixed_features_keys.py` | 174 | deterministic keys/kNN: `canonical_node_key` :31, `symmetric_knn_filter` :125 |

## Purpose & 3-State Semantics

This folder is the **vocabulary layer**: frozen dataclasses, dimension contracts, identity keys, and every default constant. Nothing here measures the world; everything downstream speaks these types.

- **YES (measured)**: a field carries a finite float/tuple produced by a measurement (`PlaceReadouts` slots, `Detection.quantized`).
- **NO (measured-absent)**: explicit zero/empty measurement — e.g. `PopulationPayloadMissing` (`mechanisms/contracts/types.py:37`) recorded via `record_population_payload_miss` :41 when a signature lacks its population payload; `is_absent` (`mechanisms/contracts/registries.py:38`) separates *absent slot* from *zero value*.
- **CAN'T-TELL (abstain)**: `None` returns are the contract — `slot_value(..., default)` :218 returns the caller's default (often local `None`); `population_similarity_masked` coverage floor 1.0 (:56) means *any* unmeasured axis drops coverage below 1 → similarity treats it per `veto` :62 (**VETO semantics live here**: distance ≥ veto → similarity 0 regardless of other axes).
- ⚠ **Abstain collapses to watch**: `_REGION_SHAPE_UNDEFINED_AXIS = 12.0` and `_NO_SYMMETRY = 2.0` (`mechanisms/contracts/slots.py:276-277`) — sentinel float values inside otherwise-valid tuples; consumers must special-case them (see `_region_shape_slot_distance` :280). `_SIM_MODE` dispatch (`mechanisms/contracts/types.py:327`/`:420`) silently selects gaussian vs linear similarity — a wrong-mode flip reads as a smechanisms.contracts change, not an error.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| Lens class name + slot values | 01 lenses via `mechanisms.contracts.types.Detection` | str + tuple[float] | n/a (registry space) | `ABSENT` sentinel (`mechanisms/contracts/registries.py`) |
| Runtime knobs | `mechanisms/contracts/_text.py` constants | scalar | n/a | env override only (module-level) |
| Serialized artifacts | `mechanisms.contracts/hashing.serialize_*` | bytes | n/a | `hash_64` collisions possible (64-bit) |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `Place`, `PlaceReadouts`, `PlaceMap` (frozen, tuple-coerced) | 07 placemap builds; 12 runner consumes; 09 snapshots | dataclasses, schema-strings `m70-place-v3`/`m70-readouts-v7`/`m70-place-map-v6` (`contracts.py:31-37`) | angles normalized mod 2π at construction (`_mod2pi` :301); `from_dict` refuses wrong schema (`_schema` :321) |
| `READOUT_DIMS` = BOUNDARY 58 / COLOUR 61 / SURFACE 33 / STRUCTURE 29 | 07, 08, 13 (all scoring) | dict[str,int] :74-86 | v2 dims **deleted** (Part 3); `==8`/`==17` width checks elsewhere fire only on legacy stubs |
| `node_key(lens, sig_hash, anchor)` | 01 mechanisms.fixed_features build, 07 | deterministic tuple/str | place identity = (lens, salted signature hash, anchor bytes) — **first-write-wins folding is the documented cost** (`mechanisms/contracts/place_key.py` docstring: 405 detections → 9 nodes on control scene) |
| `Submechanisms.fixed_features`, `EdgeParams` | 06/07/08/09 | dataclasses | edge reversal symmetric (`reverse_edge_params` `mechanisms/contracts/schema.py:1931`) |

## Formulas, Thresholds & Constants

- Population similarity = overlap of graded activity vectors (Gaussian bumps, `DEFAULT_SIGMA_BINS=1.0` `mechanisms/contracts/population.py:39`); centered cosine :267 after `_centered_form` :242.
- Per-axis distance in axis's own units (`mechanisms/contracts/population_distance.py:189`); masked aggregate with coverage floor 1.0 (:56) and veto distance 1.0 (:62).
- Serialization: `hash_64` :112 (FNV-style over serialized bytes), `hash_128` :135.
- `_text.py` anchors (full table in FORMULAS_AND_CONSTANTS.md): `EPSILON=1e-9` :9, `GABOR_N_THETA=12`/`SF=5` :317-319, `CONTOUR_PEAK_STRENGTH_CLIP=29.84` :491, `SETTLE_MAX_ITERS=6` :521.
- `SCHEMA_*` version strings `contracts.py:31-37`; `TWO_PI` :28.

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP (read) | all folders 01–13 | constants/types/dims | READ-ONLY | n/a | n/a | none — leaf layer, imports only stdlib + `mechanisms.contracts._text` |
| LATERAL | 07 placemap | `PlaceMap` construction args | WRITE-BACK (builder writes contract objects) | `schema` strings | n/a | none |

This folder issues **no vetoes and no feedback**; the only veto *semantics* it defines is `population_similarity_masked`'s veto distance (:62), consumed by 08.

## Known Bugs, Legacy & Compromises

- **Place folding is lossy by design** (`mechanisms/contracts/place_key.py`): `(lens_type, signature_hash)` keying folds many detections into one node, first position wins — measured 405→9 keypoint nodes. Any "missing detection" bug must check here first.
- **v2 descriptor deleted** (`contracts.py` Part-3 note :78-81): `descriptor_version` only `"v1"` valid; any `==8 dims`/`==17 dims` check in consumers is a legacy-stub path, not live v1.
- **Region-shape sentinels** (`mechanisms/contracts/slots.py:274-277`): undefined axis = 12.0 / no-symmetry = 2.0 ride inside valid tuples.
- **Dead helpers already purged** from `geometry_ops.py` (Part 2C-GEO docstring) — `size_ratio` :24 is the sole survivor; do not re-add without a caller.
- `mechanisms/contracts/registries.py` (2174L) and `mechanisms/contracts/schema.py` (2357L) are de-facto god-tables: slot layouts are data, reviewed by inspection, not by type safety.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_build_a1_contracts.py tests/test_z95_checkpoint1.py -q
```

Check (reviewing ONLY this folder + bundle):
1. Does any consumer compare dims/status against 8 or 17 (dead v2 stubs) instead of `READOUT_DIMS`?
2. Are sentinel floats (12.0/2.0) ever read as measurements?
3. Does `node_key` folding drop a lens you expected to see?
4. Is `population_similarity_masked`'s veto (1.0) silently zeroing a channel?
5. Do `_text.py` defaults contradict a module-local default in a consumer?
6. Has a schema string changed without a `from_dict` migration?
7. Any new import of a higher folder (cycle back-edge)?
