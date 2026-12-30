# Percept6 Mechanism Index (Stage 1)

> Generated from live inventory at HEAD `0da90bd` (2026-12-30). 133 live `.py` files outside `tests/` (84,586 lines): 130 owned by exactly one folder + 3 allowlisted package markers (`parameters/__init__.py`, `matching/m70/__init__.py`, `p6ext/__init__.py`).
> Import counts below are AST-resolved per-name import references (a `from X import a, b` counts 2) — use for relative weight, not as exact coupling metric.

## Physical layout (post-cutover)

**Phase-2 cutover:** live modules now live in importable packages under
repo-root `mechanisms/<bare_name>/` (e.g. `mechanisms/orchestrator/runner.py`,
`mechanisms/channels_placemap/placemap_frame.py`); the legacy trees
(`p6ext/`, `matching/`, `graph/`, `core/`, `parameters/`, `concept_graph.py`)
are deleted except the 9 untouched foreign files (`dynamics/settle.py`,
`lenses/{__init__,corner_lens,derived_base}.py`,
`perception/{contour_field,contour_peak,contour_structure,depth,polar}.py`)
and 12 minimum single-import shims serving them (listed in
`DEAD_AND_LEGACY.md`). Scripts remain in `scripts/`, tests in `tests/`.
The table below is the Stage-1 freeze inventory (folder-level; still
valid — folder keys unchanged, only physical paths moved).

## Folder Table

| Folder | Files | Lines | WIRING.md | Bundle | VETO / WRITE-BACK edges out |
|---|---|---|---|---|---|
| 00_contracts | 24 | 10,129 | ✓ | ✓ | 0 / 0 |
| 01_fixed_features | 30 | 15,337 | ✓ | ✓ | 0 / 0 |
| 02_contours_ownership | 11 | 8,487 | ✓ | ✓ | 0 / 0 |
| 03_consensus | 1 | 785 | ✓ | ✓ | 0 / 0 |
| 04_enclosure | 1 + slice | 535 + 245 | ✓ | ✓ | 0 / 0 |
| 05_figure | 1 (minus slice) | 2,363 | ✓ | ✓ | 0 / 0 |
| 06_motion_ego_rigidity | 10 + 3 slices | 3,245 | ✓ (deep audit) | ✓ | 0 / 2 (belief seeding, ego suppression) |
| 07_channels_placemap | 2 | 4,463 | ✓ | ✓ | 0 / 0 |
| 08_similarity_scoring | 10 | 7,357 | ✓ | ✓ | 0 / 0 |
| 09_attention_memory | 4 + 3 slices | 1,643 | ✓ | ✓ | **1 VETO** / 1 guarded write |
| 10_geometry_3d | 3 | 1,948 | ✓ | ✓ | 0 / 0 |
| 11_learned_atoms | 5 | 2,701 | ✓ | ✓ | 0 / 0 (disabled) |
| 12_orchestrator | 1 (minus slices) | 6,083 | ✓ | ✓ | hub (see matrix) |
| 13_diagnostics_eval | 36 | 19,505 | ✓ | ✓ (sharded) | 0 / 0 (measurement only) |

(Lines = file lines; slices counted in their host file's folder total — 04 and 05 share `figure.py`, 12 shares `runner.py` with 06/09 slices. Folder line sums therefore double-count slice lines; bundle TOCs give exact owned ranges.)

## DAG Order (data flow)

```
00 contracts ──► 01 fixed features ──► 02 contours/ownership ──► 04 enclosure ──► 05 figure
                    │                        │                      ▲              │
                    ├──► 03 consensus ───────┴──────────────────────┘              │
                    │                                                            ▼
                    └──────────────► 07 channels/placemap ──► 08 scoring ──► 09 memory (VETO)
                                            ▲                     ▲              │
06 motion/ego/rigidity ◄────────────────────┘                     │              ▼
        ▲  │                                              10 geometry3d    12 orchestrator (hub)
        └──────────────────────────────────────────────────────────────┘
11 learned atoms (disabled leaf, FIT-only)      13 diagnostics (reads everything, writes nothing)
```

## Top Cross-Folder Import Edges (AST, per-name)

| Edge | Count | Edge | Count |
|---|---|---|---|
| 01 → 00 | 224 | 13 → 05 | 27 |
| 13 → 08 | 109 | 13 → 12 | 27 |
| 01 → 02 | 57 | 07 → 01 | 21 |
| 13 → 07 | 44 | 07 → 00 | 21 |
| 08 → 00 | 37 | 02 → 01 | 19 |
| 13 → 06 | 37 | 02 → 00 | 18 |
| 12 → 06 | 30 | 08 → 07 | 17 |
| 13 → 10 | 17 | 13 → 01 | 16 |
| 13 → 00 | 14 | 13 → 03 | 12 |
| 03 → 01 | 10 | 12 → 07/09 | 9 |
| 12 → 10/03 | 8 | 05 → 03 | 7 |

Back-edges violating strict layering (flagged, small):
- **00 → 01** (5): `mechanisms/contracts/m70_digests.py:8-9` imports `mechanisms.fixed_features.cache`/`mechanisms.fixed_features.recipe` for provenance digests. Only back-edge out of the leaf layer.
- **03 → 07** (2): `mechanisms/consensus/consensus.py` imports `_rgb_to_lab` from placemap (private helper shared upward).
- **01 → 04** (3), **02 → 04** (4): enclosure helpers (`_edge_magnitude` etc.) consumed by fixed/contour code.

## Reading Guide

- Per-folder depth: `<folder>/WIRING.md` (8 mandated headings).
- Self-contained code: `<folder>/CONTEXT_BUNDLE*.md` + `ATTACH_LIST.txt` (regenerate: `scripts/build_wiring_bundles.py`).
- `CROSS_TALK_MATRIX.md` — every cross-folder edge + highlighted VETO/WRITE-BACK/circular paths.
- `FORMULAS_AND_CONSTANTS.md` — threshold/formula registry with file:line.
- `DEAD_AND_LEGACY.md` — dead code, retired flags, unwired modules.
