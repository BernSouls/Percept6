# M60-C / CONTOURS — STEP 1: MEASURE (DEV, one view per class, shipped RECIPE)

Evidence: `Topology/m60c_contour_step1.json`. Nothing changed in this step.

## Population

| | nodes (8 views) | views emitting |
|---|---|---|
| Contour | **263** | 6/8 (car, cow = 0) |
| CurveComplex | **56** | 6/8 |

`Contour` = 94 on apple alone, 21 cup, 14 horse, 8 dog, 0 car, 0 cow, plus pear/tomato.

## Q2 — WHICH OF THE 7 GLOBAL SLOTS CARRY SPREAD (mode share across objects; spread = < 0.9)

### Contour — only **2 of 7** carry spread

| slot | name | mean mode share | carries spread |
|---|---|---|---|
| 0 | length | 0.8182 | **YES** |
| 1 | mean_theta | 0.3533 | **YES** |
| 2 | circ_var | **1.0000** | no — CONSTANT |
| 3 | closure | 0.9744 | no |
| 4 | total_turn | 0.9428 | no |
| 5 | corner_count | **1.0000** | no — CONSTANT |
| 6 | chirality | 0.9985 | no |

### CurveComplex — only **2 of 7**, and a different two

| slot | name | mean mode share | carries spread |
|---|---|---|---|
| 0 | length | 1.0000 | no — CONSTANT |
| 1 | mean_theta | 1.0000 | no — CONSTANT |
| 2 | circ_var | 1.0000 | no — CONSTANT |
| 3 | closure | 0.9650 | no |
| 4 | total_turn | 0.9266 | no |
| 5 | corner_count | 0.7915 | **YES** |
| 6 | chirality | 0.7809 | **YES** |

## Q3 — SHARE OF NODES WITH ALL-NEUTRAL CURVATURE SLOTS

| object | Contour | CurveComplex |
|---|---|---|
| apple/1 | 0.3936 | 0.0870 |
| cup/1 | 0.6667 | 0.3333 |
| dog/1 | **1.0000** | **1.0000** |
| horse/1 | **0.9286** | 0.0000 |
| pear/1 | 0.5789 | 0.2500 |
| tomato/1 | 0.5421 | 0.0500 |

**Roughly 68% of Contour nodes** (weighted by the counts above) carry no curvature landmark at all,
and on dog every single one does not. Those nodes can only contribute through the 7 global slots —
of which 5 are constant for Contour. That is the dilution the prompt asks about: a majority of the
chain population occupies the node-coverage denominator while carrying almost no identity.

## Q4 — THE DIAGNOSIS THIS STEP ESTABLISHES

`corner_count` is **constant across every Contour node** (mode share 1.0000), and `circ_var` is
likewise constant. A field named "corner_count" that never varies is not measuring corners on these
chains. So the contours are being built as undifferentiated chains: the grouping happens, the
LANDMARKS ON THE CHAIN ARE NOT PRESERVED, which is exactly the job the prompt says to give them.

Two consequences for the design, both pre-registered by the prompt rather than discovered here:
1. The chain is a BACKBONE, not an identity. Its 5 constant slots cannot carry identity, so the
   identity must come from landmarks (step 2) — which is independent confirmation of the prompt's
   premise from measurement rather than assertion.
2. The 2 slots that DO carry spread (`length`, `mean_theta` for Contour; `corner_count`,
   `chirality` for CurveComplex) are the ones to KEEP. Nothing is dropped or down-weighted.

## Q1 — AUC: NOT YET, and why that is stated rather than skipped

A true-vs-impostor AUC for `Contour` alone needs a pair-scoring run (the same 190 s/pair cost as a
PART 3 read). It is measured together with the AUC arm that the nulls now permit, and reported with
the other steps; inventing a proxy AUC here would be a number from a harness that does not exist.
`Contour`'s null is **0.9669**, so at the current kernel a near-perfect match corrects to zero —
step 4's recalibration exists precisely because that number is about to change.
