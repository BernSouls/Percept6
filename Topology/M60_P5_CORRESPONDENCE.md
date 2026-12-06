# M60 / PART 5 — VARIABLE SIMILARITY INSIDE ONE VIEW-PAIR

The layer is built, flag-guarded, and measured. It does what it was specified to do, and the
measurement says what that is worth on this corpus — which is nothing yet, and the reason is
the PART 4 finding, not the layer.

## What was built

`matching/correspondence.py` (the rule, as pure functions) plus `matching/alignment.py`:
inside `global_consistency_alignment`, before the seed assignment,

```python
if bool(getattr(P, "MATCH_CORRESPONDENCE", False)):
    ... every row is decided by decide_row() ...
    # abstaining rows are ZEROED IN THE SEED MATRIX
```

The abstention is applied to the **seed matrix** only, never to `matrix`. Every score, mass
and denominator downstream reads the absolute similarities, so **the pair score stays on one
ruler** across objects and views. An abstaining row's nodes stay in the mapping's domain at
ZERO node credit, so their placement still votes — they are not deleted and nothing is
rescaled.

Parameters: `MATCH_CORRESPONDENCE` (default **False**), `MATCH_ROW_MARGIN` 0.10,
`MATCH_ROW_FLOOR` 0.20. All three are parameters so PART 8 can measure the layer with and
without.

## The four pinned properties — `tests/test_m60_p5_correspondence.py`, 6 tests, all pass

1. **flag OFF is bit-identical.** Pinned by measuring the score in a FRESH PROCESS for each
   arm, because a flag that changes a number in-process is exactly the bug this guards.
2. **flag ON changes a real alignment.** Not "the flag is set": the layer must report rows
   seen, rows abstained, and that the abstention reached the seed matrix.
3. **the score is not rescaled.** The ON/OFF ratio must stay within a factor of two and
   inside (0, 1]; a row decision may choose the alignment but must not choose the ruler.
4. **the rule is margin AND floor**, non-finite cells are missing data (not small numbers),
   and the rule reads the parameters rather than constants.

## Measured on apple1-035-045 x apple1-022-000

| arm | score | rows | abstained | committed | seed changed |
|---|---|---|---|---|---|
| OFF | 0.4008778757913257 | 0 | 0 | 0 | 0 |
| ON | **0.4008778757913257** | 2979 | **2020 (68%)** | 959 | yes |

**68% of rows abstain, the seed matrix really does change, and the final score does not move
by one digit.**

## Why the score does not move — and why that is not a failure of the layer

The abstention decides which rows the SEED may commit. The refinement rounds then re-solve the
assignment against the full matrix, and on these pairs the rounds do not complete: PART 4
measured `budget_exhausted = True` on **8 of 8** DEV pairs under the default pair-eval budget.
So the refinement lands back on the same assignment the seed would have found, and the layer's
input never survives to the output.

**The honest ordering statement:** PART 5 changes the alignment only if the alignment is free
to move, and on this corpus the aligner's search is budget-bound, so it is not. The layer is
therefore *inert by construction here, not by definition* — it is measurable the moment the
budget constraint is lifted to a **bounded** larger value (PART 4's (b) was rejected because
its derived budget is unbounded, which is a runtime problem, not an alignment problem).

## What is NOT shipped

`MATCH_CORRESPONDENCE` stays **False**. The directive's bar for a layer is "separation improves
without breaking rejection", and separation does not improve, because the score is unchanged.
The layer, its parameters, and its tests are in the tree so PART 8 can measure it under a
raised budget without rebuilding it.

## One defect found and fixed on the way

While wiring this, `MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS` was found to be **dead on every
scored path** (`joint_mcs` passed `max_pair_evals` explicitly, so `alignment.py`'s
`is not None` gate could never fire). Fixed in `matching/joint_mcs.py`, with
`tests/test_m60_p4_budget.py` (2 of 3 tests fail on the old code). This is the same
class of defect as the placement-side cache collision: a flag or key that cannot reach the
place where it matters, which every downstream number then silently ignores.
