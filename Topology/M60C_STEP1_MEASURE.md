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

---

# STEP 2 — LANDMARKS: the corner measurement, corrected (measurement-first)

## What the step-1 numbers said, and what an investigation of them found

Step 1 reported `corner_count` at mode share **1.0000** and concluded "a field named
corner_count that never varies is not measuring corners". That much was right. The CAUSE is
now measured and is narrower than the first reading:

`_contour_measurements` counted corners from **magnitudes** against a threshold in the wrong
quantity:

```python
# BEFORE
corners = sum(1 for g in mags if g > P.CONTOUR_CORNER_TURN_FRAC * n_theta)
```

* `_contour_turns` documents its return as *"mags in orientation-bin units, signed turns in
  radians"*.
* `CONTOUR_CORNER_TURN_FRAC` is declared (`parameters/_text.py:1538`) as *"corner if
  |turn| > 0.25 * pi"* — 0.7854 **radians** = **6.0 bin units** at `n_theta = 24`.

So the old threshold happened to equal the right number of bins, but it was the wrong
QUANTITY, and the two errors that followed are both real:

1. **It counted AXIS FLIPS as corners.** A half-cycle (12-bin) jump is recorded by
   `_contour_turns` as turn **0.0**, because two anti-parallel members are the same AXIAL
   orientation. Its `mags` entry is still 12, which cleared 6.0. So the old code scored the
   single case its own turn model calls *no turn* as a corner.
2. **It discarded every moderate turn**, from 0 to 5.99 bins, which is where an ordinary
   contour corner lives.

The count now reads `turns` (the quantity the parameter names) against the parameter's stated
threshold in radians.

## The corrected measurement, and an honest limit

After the fix, `corner_count` is **still** constant 0 on the corpus: on apple's 94 contours the
orientation turns never exceed 6 bins = π/4. That is a real property of these chains at this
extraction scale, not a second bug — and it is reported as such rather than tuned away. The
parameter is NOT lowered: lowering the corner threshold to manufacture spread would be exactly
the "lower the null / down-weight to make it score" move the rules forbid.

**Consequence for the design, stated before step 3 is written:** on this corpus the curvature
landmark is not carried by "turn magnitude above a corner threshold". The candidates that DO
carry measured spread are `length` (0.8182) and `mean_theta` (0.3533) for Contour, and
`corner_count`/`chirality` for CurveComplex. Step 2's landmark set must therefore be built from
`turns` and `total_turn` as a **graded** sequence, not from a boolean corner detector — which is
what the 20 `curv*` slots already are, and what step 3 can place edges on.

## Tests

`tests/test_m60c_contour_units.py` — 5 tests, all passing. They pin: the parameter is a
fraction of pi and not a fraction of a count; a sub-half-cycle turn above π/4 IS a corner; a
half-cycle AXIS FLIP is NOT a corner (this is the one that fails on the old code, verified by
stashing the fix); a straight chain records none; and the count responds to shape.
