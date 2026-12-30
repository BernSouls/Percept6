# 07_channels_placemap — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/channels_placemap/placemap.py` (facade, Step 3) | 740 | `build_place_map` :99, `build_foveated_place_map` :705; re-exports all moved names |
| `mechanisms/channels_placemap/placemap_v2_precompute.py` (Step 3) | 548 | constants block + `_view_precompute` :393, colour stack (`_rgb_to_lab` :299) — golden-v2 surface |
| `mechanisms/channels_placemap/placemap_frame.py` (Step 3) | 377 | object frame, `figure_weight_map` :29, `active_anchors` :270 |
| `mechanisms/channels_placemap/placemap_readouts.py` (Step 3) | 1233 | `_readouts_for` :572, `_boundary_extended` :256, `_structure_extended` :445 |
| `mechanisms/channels_placemap/continuity.py` | 1653 | `build_channel_geometries` :302, `_emit_boundary` :936, `_emit_colour` :1073, `_emit_surface` :1188, `_emit_structure` :1318, `extract_form_cues` :1552 |

## Purpose & 3-State Semantics

**The four-channel place map** — the master per-view representation every matcher consumes: BOUNDARY (58), COLOUR (61), SURFACE (33), STRUCTURE (29) readouts at shared place IDs, plus typed per-channel continuity geometries.

- **YES**: place sampled with measured readouts (per-slot validity tracked via `valid`/`valid_col` masks, placemap.py:1125-1160).
- **NO**: zero-weight measurement — e.g. `_presence(count)` :2450, mechanisms.fixed_features flags absent.
- **CAN'T-TELL**: SNR-invalid pixels (`_snr_valid_mask` :511, `V2_SNR_ABSTAIN=0.2` :507) abstain per-pixel; chroma validity separate (`_illuminant_valid_mask` :752). `build_place_map` **raises** below `PLACE_MIN=100` candidates (facade) — under-covered views fail loud, not silent.
- ⚠ **Abstain collapses**: BOUNDARY[26] signed ownership `−1..+1` with unsigned neighbours — a 0.0 there is "no claim", but [27] curvature_norm same 0.0 is a measurement; Phase-D X-rays showed BOUNDARY[28] (t_junction) **identically zero on tracked-z4 cat1 t15–26** (full std 0.205) — a dead slot that reads as measured-zero. Audit collisions: `READOUT_SCALES` BOUNDARY entries include exact 0.25/0.5 values (:139 contracts) that sit in the same numeric range as abstain sentinels elsewhere.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| RGB + `frontend.load_view` mechanisms.fixed_features/dense anchors | 01 frontend | mechanisms.fixed_features + DenseField | image px | under-covered → ValueError (<100) |
| region (object frame) | caller/runner | (x,y,w,h) | image px | n/a |
| 02/04/05 sidecars (chain flanks, interior field, figure weights) | 02, 04, 05 | per-place sampled values | image px | validity masks |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `PlaceMap` (places + PlaceReadouts per channel) | 06 dorsal, 08 similarity, 09 memory snapshots, 10 lifting | frozen dataclasses, dims 58/61/33/29 | shared place IDs across channels (assert_shared_place_ids, contracts:605) |
| `ChannelGeometry` ×4 (typed edges: contour_collinear/cocircular, corner_turn, junction_link, parallel_edge, ...) | 08 salience/correspondence, 10 verify | GeometryEdge tuples | edge budget/kNN caps per channel (continuity _row_priority :788) |

## Formulas, Thresholds & Constants

- Dims (contracts.py:74-86; placemap aliases :92-95): BOUNDARY 58 / COLOUR 61 / SURFACE 33 / STRUCTURE 29.
- `PLACE_MIN=100` (placemap_v2_precompute.py constants); target clamped in facade build_place_map (cap 150 in runner usage).
- Support radius `SUPPORT_FRAC=12.5%` of extent (spec 10-15%) — placemap docstring :1-10.
- BOUNDARY layout: [0:24] sector gradient densities, [24] corner presence, [26] signed ownership, [27] curvature_norm, [28] t_junction, [29..30], [31:39], [39:58] (see FORMULAS_AND_CONSTANTS.md).
- v2-era constants still in file: `V2_LOG_EPS`, `V2_SHADOW_MIN`, `V2_CLIP_MAX`, `V2_SNR_ABSTAIN` (:503-508) — SNR gating is live, the v2 *descriptor* is deleted (contracts Part-3 note).
- Continuity kernels: `KERNEL_MODE`/`KERNEL_MODES` (contracts), `_agr` abstain-aware agreement (continuity.py:238).

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 06, 08, 09, 10 | PlaceMap + geometries | READ-ONLY for consumers | schema strings | n/a | none out |
| LATERAL (in) | 02/04/05 | flanks/interior/figure weights sampled at places | READ-ONLY | validity masks | n/a | none — sampling, no write-back |
| TOP-DOWN | 12 runner | region/constancy mode | config | `COLOUR_CONSTANCY_MODES` | n/a | none |

## Known Bugs, Legacy & Compromises

- **BOUNDARY[28] dead on tracked maps** (Phase D, measured): sidecar t-junction signal zeroed because unanchored sidecar nodes froze at enrollment coordinates (runner:320 comment, S2.2-5 fix propagates nearest-anchor displacement — signatures stay stale by design).
- **v2 descriptor deleted, plumbing kept** (contracts:78-81): `descriptor_version` API survives but only `"v1"` valid; width checks `==8`/`==17` elsewhere are legacy stubs.
- **Mod-pi / floor(distance) frame bugs** in the replaced placement_join mechanisms.fixed_featuress (continuity.py docstring) — historical; live geometries are typed.
- `build_foveated_place_map` (facade:705) — alternate entry; check which builder a caller uses before debugging coverage.
- Chroma-only correction path (placemap:1125): BOUNDARY/STRUCTURE stay luminance-anchored when colour invalid — mixed-validity readouts are normal, not corruption.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_build_a1_contracts.py tests/test_z95_checkpoint1.py tests/test_phaseD_inspect_channels.py -q
```

Check:
1. Dims from `READOUT_DIMS` (58/61/33/29), not hard-coded?
2. BOUNDARY[28] alive in your map type (tracked vs fresh)?
3. Place count ≥100 or loud failure expected?
4. Validity masks honoured per-slot (SNR/chroma)?
5. Continuity edge kinds match consumer expectations?
6. `descriptor_version=="v1"` everywhere?
7. Coverage sample biased by figure weights?
