# 01_fixed_features — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/fixed_features/filters.py` | 465 | front-end: `opponent_channels` :73, `color_constancy` :160, `GaborBank` :354, `compute_responses` :440 |
| `mechanisms/fixed_features/noise_floor.py` | 47 | the ONE robust noise-floor statistic (median/MAD) |
| `mechanisms/fixed_features/local_difference.py` | 665 | dense local-difference field: `dense_field` :275, `DenseField` :170, tau :74 |
| `mechanisms/fixed_features/observation_2d.py` | 1592 | image observation + receptive-field responses + measured anchors |
| `perception/polar.py` | 159 | polar boundary fragments |
| `mechanisms/fixed_features/rich.py` | 1461 | per-region population measurements, texture readouts |
| `mechanisms/fixed_features/base.py` | 2562 | `LensExecutor` :792, `run_all` :821, homeostasis/polarity |
| `mechanisms/fixed_features/_anchors.py` | 203 | ONE anchor namespace per alpha band (M36/AUDIT-C2) |
| `mechanisms/fixed_features/chain_lens.py` | 449 | `ChainLens` — PEAK_CHAIN detections + rho roles |
| `lenses/corner_lens.py` | 239 | `CornerLens` — turn-angle extremum nodes |
| `lenses/derived_base.py` | 260 | derived-lens base (Move 3.5 verbatim) |
| `mechanisms/fixed_features/derived_common.py` | 1224 | shared derived-lens constants/helpers |
| `mechanisms/fixed_features/keypoints.py` | 719 | true-keypoint frame layer (DARK by default) |
| `mechanisms/fixed_features/peak_lens.py` | 99 | contour-field cache; CONTOUR_PEAK only |
| `mechanisms/fixed_features/v2.py` / `v4.py` | 2280 / 1768 | derived lens tiers (Move 3.5 verbatim extracts) |
| `dynamics/settle.py` | 50 | `SettleLoop` :16 — coarse-to-fine detection settling |
| `mechanisms/fixed_features/build.py` | 501 | `ImageGraph` builder (binder deleted; m70 reads anchors + node_positions only) |
| `mechanisms/fixed_features/cache.py` | 78 | content-keyed mechanisms.fixed_features cache |
| `mechanisms/fixed_features/higher.py` | 191 | higher-tier lens dispatch |
| `mechanisms/fixed_features/observation.py` | 205 | observation geometry readout |
| `mechanisms/fixed_features/recipe.py` | 33 | default writer switches |
| `mechanisms/fixed_features/frontend.py` | 85 | `ViewInput` frozen :25, `load_view` :75 — the single RGB→(fields,mechanisms.fixed_features) door |

## Purpose & 3-State Semantics

The **fixed front-end**: everything that turns pixels into detections with NO episode/temporal state. "Fixed" = pure function of one frame + `mechanisms.contracts._text`.

- **YES**: a detection emitted (anchor, signature, position).
- **NO**: measured absence — e.g. `local_difference` emits nothing on uniform regions by design ("a uniform region produces nothing", module docstring); `observation_2d` energy gates answer "indistinguishable from this channel's own background" via the ONE noise-floor statistic (`noise_floor.py`, median/MAD — every gate must use it, [U30 R-D3]).
- **CAN'T-TELL**: lenses that are DARK/undeployed — `mechanisms/fixed_features/keypoints.py` is explicitly "(DARK)"; `mechanisms/fixed_features/higher.py` dispatches a *declared* higher tier (may be empty for a given recipe). A missing keypoint chain is usually a recipe/switch state, not a measurement.
- ⚠ **Abstain collapses**: `SettleLoop` terminates on stability ≥ 1−`SETTLE_STABILITY_EPS` (0.02) or `SETTLE_MAX_ITERS=6` (`dynamics/settle.py:34-35`) — a non-settled field is silently accepted as-is, no flag downstream. `mechanisms/fixed_features/peak_lens.py`: field order is never re-sorted (anchor = base + index) — reordering upstream silently rebinds chain membership.
- `ViewInput` frozen (`frontend.py:25`): the frame is immutable by construction; any "the view changed" bug is upstream of here.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| RGB frame | caller (12 runner / 13 scripts) | HxWx3 uint8/float | image px, origin top-left | n/a |
| `mechanisms.contracts._text` knobs | 00 | scalars | n/a | module defaults |
| recipe switches | `mechanisms/fixed_features/recipe.py` | bools | n/a | lens not run |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `DenseField` nodes | 02 contour/chain consumption, 03 consensus, 07 placemap support | per-node slots + anchors | activity ≥ `DENSE_TAU=0.25` (`local_difference.py:74`) |
| Lens detections (`Detection`) | 02 (chain/contour), 07 via mechanisms.fixed_features | typed signatures | anchor bands disjoint per producer (`mechanisms/fixed_features/_anchors.py`) |
| `ImageGraph` / `ViewInput` | 07 placemap, 12 runner | submechanisms.fixed_features + positions | m70 reads `anchor_of_node` + `node_positions` ONLY (`mechanisms/fixed_features/build.py` docstring) — typed edge emission was deleted with the binder |

## Formulas, Thresholds & Constants

- Local difference: pooled bank energy, centre σ=max(0.6, 0.5σ) vs surround σ=max(1.2, 1.5σ) (`local_difference.py:341-344`); Weber denom floor `DENOM_FLOOR_FRAC=0.5` × median (:106,:354); `POOL_FRAC=0.5` :67.
- Settle: ≤6 iters, stability eps 0.02 (`_text.py:521-523`).
- Gabor: `GABOR_N_THETA=12`, `N_SF=5`, SF range 0.06–0.35 (`_text.py:317-327`); kernel cap 113 (:333).
- Opponent/retinex: `compute_opponent_retinex` (`filters.py:244`); constancy modes in 00 contracts.

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 02, 03, 07 | detections/fields/mechanisms.fixed_features | WRITE (pure function) | anchor bands | n/a | none — no episode state, no imports from higher folders |
| TOP-DOWN | 12 runner (recipe switches) | lens enable/disable | READ-ONLY config | recipe key | n/a | none |

No vetoes, no write-back: this folder cannot see episodes, so it cannot condition on them. That purity is its contract.

## Known Bugs, Legacy & Compromises

- **Binder deletion shape** (`mechanisms/fixed_features/build.py` docstring): the old binder minted ~500k candidate typed edges/view (~98% discarded); live m70 path reads anchors/positions only. Any code assuming typed edges from the mechanisms.fixed_features is legacy.
- **Anchor-band discipline** (`mechanisms/fixed_features/_anchors.py`): anchors are meaningful only inside their producer's alpha band; cross-band reads are silent garbage, not errors.
- **Peak order binding** (`mechanisms/fixed_features/peak_lens.py`): CONTOUR_PEAK anchor = `PEAK_ANCHOR_BASE + i` in field order; chain membership indexes the same list. Upstream reordering = wrong chains with no error.
- **Keypoints DARK** (`mechanisms/fixed_features/keypoints.py` docstring): measured localisation 1.08–1.48px vs 0.50px gate on FIT scenes — deliberately not the placement endpoint.
- Settle non-convergence is silent (above).

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_phaseD_inspect_channels.py tests/test_grounding_gates.py -q
```

Check:
1. Uniform region emits zero dense nodes? (If not, tau/denominator bug.)
2. Noise-floor gates all route through `noise_floor.py` (no local median/MAD copies)?
3. Anchor values stay inside their producer band?
4. Peak order preserved from field → lens → chain?
5. Recipe switches off = lens absent (not empty signature)?
6. Settle hitting iteration cap flagged anywhere?
7. `lenses/v2/v4` are verbatim Move-3.5 extracts — any local edit breaks the "MOVE ONLY" claim?
