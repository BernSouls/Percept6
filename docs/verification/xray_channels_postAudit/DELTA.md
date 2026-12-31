# Post-audit verification delta (Batch R + G, then E3/E4)

Single-SHA renders land here at E4. This file so far records the E3
post-G measurements (t=15, stride-2 width-128 captures via
`scripts/inspect_channels.py:run_capture`).

## E3 — figure-capture inspections (post-G)

### cat1 shrink commit: FIX-5 `dfb3257` (pinned)

mask_frac at t=15 along the bisect range (capture = tracked-anchor
`place_capture_rate`):

| SHA | mask_frac | bbox | capture | seed px | dispute_admitted |
|---|---|---|---|---|---|
| `ae7186c` D3a | 0.3881921600877193 | [0,26,127,162] | 0.4066666666666667 | 666 | — |
| `978f952` FIX-3 | 0.3880550986842105 | [0,26,127,162] | 0.38666666666666666 | 655 | 2982 |
| `1a22c35` FIX-4 | 0.3880550986842105 | [0,26,127,162] | 0.38666666666666666 | 655 | 2982 |
| `dfb3257` FIX-5 | 0.06962719298245613 | [0,30,52,109] | 0.08666666666666667 | 554 | 437 |
| `ab8dbb9` D3c | 0.07003837719298246 | [0,30,52,109] | 0.08666666666666667 | 567 | — |
| `78fe106` G6 | 0.06811951754385964 | [0,30,52,107] | 0.10666666666666667 | 508 | 396 |

FIX-3 → FIX-4 is bit-identical (0.3880550986842105); the shrink is
exactly **FIX-5 `dfb3257`** (FF-2 completion). Mechanism: FIX-5's
ContourLens local geometric-continuity fallback (and
CurveComplexLens `_geometric_components` fallback) supplied the
continuity edges the contour graph lacked, sealing contour gaps the
figure previously leaked through into the frame-right region
(bbox cols →127, rows →162; dispute admissions 2982 → 437). The
shrink is a correctness improvement, not a regression: the large
pre-FIX-5 mask was growth through missing contour barriers.

Capture-definition leg: D3b's quoted 0.8451 capture is **not
reproducible** under either surviving definition at the pre-shrink
SHAs — tracked-anchor capture 0.4067@`ae7186c` / 0.3867@FIX-4,
full-anchor capture 0.3467@FIX-4 (FULLCAP run, 150 anchors both).
Every surviving definition gives ≤ 0.41; the D3b probe's anchor
population/definition does not survive, so 0.8451 should not be
quoted as tracked-anchor capture.

### cat3 (mask + dispute split, before/after Batch G)

| SHA | mask_frac | bbox | capture | dispute_admitted_px | filled_hole_pixels |
|---|---|---|---|---|---|
| postFF `79ba105` | 0.44548 | [0,0,127,227] | 0.58 | — | — |
| `b382fe1` R5 (pre-G) | 0.4472998903508772 | [0,0,127,227] | 0.60 | 6504 (XOR total) | 424 |
| `78fe106` G6 | 0.43780838815789475 | [0,0,127,227] | 0.58 | 6314 colour-only / 0 texture-only | 459 |

Batch G mildly tightens cat3 (mask −0.0095, dispute −190); no
collapse. Fill cap (CF-14) not triggered (83 additions).

### cat5 coldstart_flood (pre-cap mask + fill, before/after)

| SHA | verdict | pre-cap mask_frac | seed_cov | dispute | filled_hole_pixels |
|---|---|---|---|---|---|
| postFF `79ba105` | coldstart_flood | — | — | — | — |
| `b382fe1` R5 | coldstart_flood | 0.6712239583333334 | 0.16141712185410179 | 5591 | 1601 |
| `78fe106` G6 | coldstart_flood | 0.5535567434210527 | 0.25094398019189107 | 4139 colour-only / 0 texture-only | 1253 (`pre_cap_*`) |

Flood verdict unchanged (absolute rule frac > 0.45); the pre-cap
flood shrank (0.671 → 0.554) and filled holes dropped 1601 → 1253
under CF-1/CF-2/CF-14. CF-14 cap not triggered in production frames
yet (576 additions ≤ max(3·closed, 8·seed)); the cap bounds
pathological loop-floods (probeG5: 1927px sparse-loop flood rejected).

### graph_edges == 0

Intentional, not a bug: `fixed_features/build.py` writes no binder
edges — `subgraph.edges`/`edge_params`/`weights` are empty by design
(~500k candidate typed edges discarded), so the X-ray `graph_edges`
stat is structurally zero on every frame.

## Deferred to F4 (record-only, Batch F close-out)

These audit items were assessed and intentionally NOT changed in
Batch F (each needs its own measured step; no code was touched):

- **FF-14 / FF-19** (filters audit remainders): deferred filters
  items touching the observation sampling paths (cf. the FF-14.2
  arc-midpoint sampling already landed at FIX-6,
  `observation_2d.py`). Require per-item measurement before edits.
- **E2 place-q-aware shade floor**: the SURFACE shade floor
  (`placemap_readouts.py` [D3c]:1112ff) compares |signed disk-mean|
  place readings against a pooled-magnitude floor statistic.
  Measured partial over-clipping on cats (14–18% of slot-30 readings
  in the [0.75, 1.0]×floor band vs 4% on white; E2 sweep). A
  place-q-aware floor needs recalibration data; no k change taken.
- **D5 circular owner_angle**: `BORDER_OWNERSHIP` slot 1 is a signed
  linear scalar (`contracts/registries.py`:147), not circular.
  Making it circular requires the registry, every BORDER_OWNERSHIP
  consumer, and recalibration in one step (skipped at D5).
- **CO-14 polar host frame**: global (cx, cy, R) host frame for
  polar bins deferred (in-code note `polar.py`:103).
- **CF-17 fixed pixel scales**: figure/consensus scales denominated
  in raw pixels (texture windows, dispute depth, shadow offsets)
  rather than front-end-scale units. Needs a scale-audit pass.
- **B2 Y→T/X sensitivity**: junction-family Y vs T/X discrimination
  sensitivity (hub/bearing guard region, `v2.py`:2013 π/6) deferred;
  B2's stats-only fallback stands.
- ~~CF-5~~ **resolved in G4** (`8522e36`): act_col normalized
  chromaticity in both implementations + dense key bump. No longer
  deferred.

## E4 — single-SHA render (HEAD `2234034`, all tags t=15)

One invocation (`inspect_channels.main`, `--tags cat1,cat3,cat5,white`,
targets overridden to [15]): `meta.git_sha = 2234034` covers every
panel and stat below — no mixed SHAs (supersedes the postFF
mixed-SHA render). 32 panel PNGs + `channel_stats.json` +
`index.html` in this directory. t=0 BOUNDARY[28] / junction /
curve-complex numbers from supplementary full builds at the same
SHA (`full_build` frame 0 + frame 15, graph sigs + readout mats).

### BOUNDARY[28] (topo slot; soft population values, median is 0
everywhere — read pct_zero / p95 / nearest-bin histogram)

| tag | t0: %0 / p95 / hist | t15: %0 / p95 / hist |
|---|---|---|
| cat1 | 94.0 / 0.221 / {0:141, 2:9} | 76.0 / 0.632 / {0:114, 2:6, 3:12, 4:4, 5:8, 6:3, 7:3} |
| cat3 | 85.3 / 0.393 / {0:128, 2:10, 3:12} | 81.3 / 0.393 / {0:122, 2:17, 3:8, 4:3} |
| cat5 | 76.0 / 0.393 / {0:114, 2:12, 3:24} | 79.3 / 0.221 / {0:119, 2:25, 3:6} |
| white | 94.0 / 0.221 / {0:141, 2:9} | 94.7 / 0.122 / {0:142, 2:8} |

Nearest-bin decode (round(v·8); bin2=T clean, bin3=Y, bin4=X,
bin7=grazing T): at t15 — T: cat1 6, cat3 17, cat5 25, white 8;
Y: 12 / 8 / 6 / 0; X: 4 / 3 / 0 / 0; grazing(7): 3 / 0 / 0 / 0.
Graph-level JUNCTION sigs are few (cat1 7, cat3 8, cat5 10, white
2 at t15) and all carry topo bin 0 in `quantized[2]` (residual
kind) — the T/Y/X/grazing differentiation lives in the place-level
BOUNDARY population above, not the graph sigs.

### CurveComplex (full-build graph sigs, class CURVE_COMPLEX)

| tag | t15: n complexes (extent bins max/med, Σn_contours) | t0: n |
|---|---|---|
| cat1 | 16 (7 / 2, Σ=37) | 13 |
| cat3 | 12 (7 / 2, Σ=28) | 12 |
| cat5 | 14 (7 / 2, Σ=34) | 13 |
| white | 2 (4 / 3, Σ=8) | 12 |

Extent slot is bin 0–7 of extent_fraction (8 bins, [0,1]);
closure bins are 0 for every complex at t15 (open bundles, no
closed loops). One complex per cat frame carries junctions
(n_junctions 5–7); the rest are junction-free bundles.

### SURFACE[30] (full map)

| tag | t15 median / %0 | t0 median / %0 |
|---|---|---|
| cat1 | 0.0 / 81.3% | 0.0 / 79.3% |
| cat3 | 0.0 / 86.0% | 0.0 / 84.0% |
| cat5 | 0.0 / 86.0% | 0.0 / 86.0% |
| white | 71.56 / 16.0% | 0.0 / 60.0% |

(White t0 median 0 is the clip's blank opening frames.) Z4-tracked
SURFACE[30] t15: cats median 0 (%0 76.7–81.3), white 60.99 / 24.7%.

### Figure F at t15 (render stats; dispute split from E3 § above —
figure-affecting code identical since `78fe106`, cat1 value
bit-identical across the two runs)

| tag | mask_frac | capture | bbox | abstain | seeds | dispute (colour/texture-only) | filled |
|---|---|---|---|---|---|---|---|
| cat1 | 0.0681 | 0.107 | [0,30,52,107] | — | 53 / 508px | 396 / 0 | 19 |
| cat3 | 0.4378 | 0.580 | [0,0,127,227] | — | 51 / 186px | 6314 / 0 | 459 |
| cat5 | 0.0000 | 0.000 | — | coldstart_flood | 96 / 679px | 4139 / 0 (pre-cap) | 1253 (pre_cap) |
| white | 0.1799 | 0.607 | [40,28,95,87] | — | 64 / 311px | not instrumented in panel stats | 70 |

### Consensus B counts at t15 (frame 128×256 = 32768 px)

| tag | none | luminance | colour | texture | motion | multi_cue |
|---|---|---|---|---|---|---|
| cat1 | 13940 | 3112 | 2784 | 2485 | 1233 | 5630 |
| cat3 | 14187 | 3107 | 2549 | 3866 | 493 | 4982 |
| cat5 | 6162 | 4464 | 2522 | 5096 | 431 | 10509 |
| white | 5505 | 1939 | 144 | 234 | 373 | 4093 |

### dead_slots

**0** dead slots across all tags/builds (std < 1e-9 or ≥99% zero
criterion) — same as postFF.

### Stale caches / BASIS_VERSION

- `BASIS_VERSION = "v7"` (`learned_atoms/v3_basis.py:82`) —
  **unchanged** through Batches R/G/F (no slot-layout or basis
  changes). Atoms fits keyed v7 remain layout-valid, but dense
  fields changed at G4 (normalized act_col), so refitting atoms is
  advised before reuse.
- Dense-field cache: settings key changed at G4
  (`"cf5-norm-chroma"` tag; `_CHROMA_DENOM_EPS` 0.015 → 0.05) —
  pre-G4 dense caches miss/stale by design.
- Graph/module caches are source-digest keyed: every R/G batch
  edit auto-invalidates; any cache dir predating `b382fe1` is stale.
- `docs/mechanisms/` bundles @ `a3b9a33` (52 files) stale by
  A1–R5 + G1–G6 + F1 — regeneration not part of E4.
- Baselines `xray_channels_postFF/` (mixed `6c77898`/`79ba105`)
  and `xray_channels_postH/` (`0c4891b`) superseded by this
  single-SHA render.
