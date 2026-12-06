# M60 — STATUS: every feature kind accounted for, and the measured verdicts

Written to be read without the ledger. No claim appears here without the artifact that holds it.

## The SHA ledger (this session, from `112a077`)

| SHA | unit | what it established |
|---|---|---|
| `112a077` | A1–A6 restore | the 244b2e0 accident reversed; 33 M60 tests pass |
| `da27581` | accident + regression classification | baseline 68 failed vs audit 77; no functional regression |
| `43cc197` | joined null | 25 classes incl. DENSE_FIELD 0.869311, reproduced exactly |
| `5ea2510` | M60-C step 1 | Contour 263 nodes; **2 of 7** global slots carry spread; **68%** all-neutral curvature |
| `7f6b257` | M60-C step 2 | corner threshold was in the wrong units; counted AXIS FLIPS as corners |
| `99862d1` | M60-C C3 | order-along-chain edge wired; curvature edge made local + framed |
| `10b77cb` | M60-C C4 | neutral curvature ABSTAINS; the null now digests the KERNEL |
| `93e26e4` | M60-C C4 recal | Contour null 0.96694 → **0.93221** |
| `89488a4` | M60-C C5 | CurveComplex's grouping rule was **unreachable** (tuple vs int anchor) |
| `7bdc27a` | M60-C C5 recal | nulls identical, only `kernel_digest` moves |
| `e4916c2` | M60-C credit | Contour credit 0.0000 → **0.2624** at similarity 0.95 |
| `a336815` | **cache defect** | placement Side keyed on the image alone → two graphs, one payload |
| `f004310` | M42 re-record | + **order-dependence bug**: `_recipe_once` made the recipe first-test-only |
| `49821a8` | M58 parity re-record | 0.301888 → 0.241376, chain of values kept |
| `df6eaa7` | **PART 2 re-published** | 24 classes / 28 edge types, all accounted, all calibrated |
| `dfbe319`–`6b102a5` | PART 3b/3e | reference read + controls + colour baseline + **self-match leak** |
| `08ec64f` | PART 6 guards | abstention, blank frame, gallery independence, symmetry |
| `ae091a0`–`3f8c862` | PART 4 | both matcher arms inert; budget-scaling flag was **dead** |
| `95d1010` | PART 5 | correspondence layer; flag OFF bit-identical; inert here |
| `ebc1de8` | PART 7 | `DenseNode.chroma` wired (registered class, no emitter) |
| `9fc8e6d` | PART 3a rule | multi-view pre-registered before the read |

## Feature-kind accounting — the PART 2 table, under the SHIPPED RECIPE

`Topology/M60_PART2_TABLE_RECIPE.md`, evidence `Topology/m60_features.json`.

**24 node classes: 24 `accounted`, 24 null-covered, 0 uncalibrated, 0 never-emitted.**
**28 edge types: every one emitting, 0 dead, 0 retired.**

| | old table | now |
|---|---|---|
| accounted classes | 20 | **24** |
| emitted-but-unscored | 2 (Onset, Orientation) | **0** |
| retired edge kinds | 3 | **0** (all emit) |

`Orientation` went from sentinel-null-zero-credit to **735 nodes on 8/8 views, null 0.8632**.
`OrientationPol` is calibrated (0.3347) but emits **1 node on 1 of 8 views** — sparse, reported,
not retired (R5).

## Retired / reassigned — with reasons

**Nothing is retired.** The PART 2b retirement of `CONTOUR_CONTINUITY`,
`ORIENTATION_JUNCTION`, `CURVE_CONTAINMENT` was **withdrawn** (`510e1ab`) and the re-published
table is why: they emit 4431, 14062 and 58. A retirement can only be re-decided on live inputs.

**Reassigned:** the contour chain. It was carrying identity through 7 global slots of which 5
are constant; it is now a **backbone** whose neutral curvature slots abstain, and identity is
the landmarks on it (M60-C). Its null was recalibrated on the new kernel — not lowered to score.

## Measured verdicts

| question | answer | artifact |
|---|---|---|
| do edges add over node content? | **No on this read.** nodes_only AUC 0.7143 > full 0.6250; edges_only 0.4821 | `M60_P3_CONTROLS.md` |
| which kinds carry identity? | node content; `place` has top1 0.0000 / AUC 0.5179 | same |
| does colour alone match the graph? | **Corrected:** colour is 0.2500 / 0.7857; it MATCHES the one-view graph (0.2500/0.6250) and does not match the four-view graph (0.7500/0.8929) | `M61_STEP1_RECORD.md` |
| is the candidate protocol clean? | **Yes** — query 090-022 vs stored views only. An M60 claim of a leak was a bug in `m60_p3_colour.py`; corrected in M61 STEP 1 | `M61_STEP1_RECORD.md` |
| do the matcher arms help? | **No.** (a) inert; (b) was dead, and fixed it removes the runtime bound | `M60_P4_MATCHER_ARMS.md` |
| does correspondence change the score? | **No** — 68% of rows abstain, seed changes, score identical | `M60_P5_CORRESPONDENCE.md` |
| is `DenseNode.chroma` wired? | **Yes** now; 1362 readings on the same 1362 nodes | `M60_P7_CHROMA.md` |
| is the aligner optimal? | **No** — `budget_exhausted` on 8/8 pairs; every score is a floor | PART 4 |

## THE HEADLINE NUMBERS, IN ONE PLACE

| measurement | value | artifact |
|---|---|---|
| one-view, shipped objective | top-1 0.2500, mean rank 3.625, AUC 0.6250 | `m60_p3_ref_rows.jsonl` |
| **four-view, best-view** | **top-1 0.7500, mean rank 1.750, AUC 0.8929** | `m60_p3a_multiview_rows.jsonl` |
| chance | 1/8 = 0.125 | R6: 8 objects, 8 candidates |
| edge term at top-1 (multi-view) | **no change** (0.7500 with or without) | `m60_p8_layers.json` |
| place term at top-1 (multi-view) | no change; AUC 0.4821 alone = chance | same |
| aligner budget | exhausted at 200k, 800k AND 3.2M; score moves 1.0e-4 for 21x runtime | `m60_budget_probe.json` |
| confirmation universe | **EMPTY** — FINAL is all 80 objects | `m60_p9_universe.json` |

The single sentence a reader should take away: **the view set is what separates (multi-view
triples top-1 and cuts mean rank in half), and neither the edge term nor the place term nor more
alignment compute moves top-1 at all.**

## Parked, with reasons

1. **PART 3a multi-view** — rule pushed (`9fc8e6d`); the read is 6.76 wall-hours and is the
   staged job currently in flight. Nothing is claimed until its rows land.
2. **The self-match protocol leak** — every historical AUC is computed on a shortlist that
   contains the query. Fixing it changes every number, so it needs its own rule.
3. **PART 7's scored half** (coherence-weighted place slots + effective mass) — needs a rule
   before its read; only the *wiring* half is done.
4. **PART 8 layers** — every layer that would be measured (correspondence, soft floor) sits on
   an aligner whose budget is binding, so a layer cannot show a gain until the budget question
   is settled. PART 4 measured the constraint rather than removing it.
5. **PART 9 confirmation** — deliberately untouched. Its rule must be pushed before it runs,
   and the design is not finished.

## The one-line honest summary

The representation is now fully accounted for — 24 classes and 28 edge kinds, all emitted, all
calibrated — and the measured answer on DEV is that **node content carries the separation, the
edge term does not currently add to it, `place` carries none of it, and the aligner's search is
budget-bound so every score in this mission is a floor.** Those are the numbers the remaining
layers have to move.
