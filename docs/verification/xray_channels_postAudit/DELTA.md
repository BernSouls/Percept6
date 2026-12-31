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

## E4 — single-SHA render stats

TODO at E4 (one SHA, all four tags, frame 15; BOUNDARY[28],
CurveComplex extent, Junction counts, SURFACE[30], figure stats,
consensus counts, dead_slots, stale-cache list).
