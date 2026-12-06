# M61 / R3 — 5d REPAIR AND GATE CALIBRATION, RE-REGISTERED BEFORE ANY NUMBER

Supersedes the "how it is measured" section of `M61_STEP5D_RULE.md`. The three-way classification
itself (CLEAR / DISTINCT-BUT-WEAK / AMBIGUOUS, margin in row-local units, kept rows at zero node
credit with edges measured, never stacking with the 5b charge) is **unchanged**.

## The defect being repaired (F3, verified in the code)

`alignment.py:~1550` builds the classifier's row with

    _r = {nodes_b[_j]: float(matrix[_i][_j]) for _j in ... if float(matrix[_i][_j]) > 0.0}

and `matrix` is **already clipped at 0** by the caller (`unmatched_cost`). So **every cell at or
below its class null is INVISIBLE to the classifier.** A row whose whole bulk is at chance looks
`empty`; a row with a genuine but weak separation is judged on a truncated view of itself. The rule
says the margin is computed **before the at-chance clip** and F3 shows it is not.

**R3.a fix:** feed the classifier the **PRE-CLIP** grid — every kind-compatible cell, with values
allowed `<= 0`. `matrix` itself is **not changed** (the alignment must keep scoring exactly as
shipped); the pre-clip values are carried alongside for the decision only.

**Effect is bounded and must be stated (F3):** `objective.py:~508` consults the kept rows only
inside `if c <= 0.0`, so 5d can only act on **rows mapped at or below chance**. **How many rows
that is gets measured and reported**, not assumed.

## Calibration — ground truth BY CONSTRUCTION

Identity pairs are too easy (exact node, corrected credit 1.0) and are reported **only as a sanity
check**, never as the calibration.

| pair type | what it is | used for |
|---|---|---|
| **PERTURBED-SELF** | the same image under a small known rotation, scale and noise. The correct partner follows from node positions through the same transform; same class; within a tolerance. | **TRUE-force rate** |
| **CROSS-CLASS** | apple vs car — no true part correspondence exists by construction | **FALSE-force rate → the bound** |
| **SAME-CLASS IMPOSTOR** | apple/1 vs apple/5 | reported **separately**, **NOT** used for the bound (they share real parts) |

### Choosing the margin

**The smallest `margin_units` whose CROSS-CLASS keep rate is `<= 5%`** (5% is a starting bound; a
different bound may be set here in writing before the read — it is not changed after). **Plus** a
**minimum absolute margin** in chance-corrected units, so that a row cannot be kept on a purely
relative separation of a numerically empty grid.

If the resulting margin gives a **perturbed-self keep rate below 20%**, or correctness below
**chance-corrected usefulness**, then **5d is RETIRED with that reason and a test** — not tuned.

## The 5b gate, calibrated with the same pairs

The gate's `margin = 0.10` and `floor = 0.20` are measured on the same three pair types, and
reported as: abstention rate on perturbed-self (should be low — these are real correspondences),
on cross-class (abstention is FINE and expected), and on same-class impostors. **The gate is not
loosened to raise coverage**; the 0.10 margin is what suppresses 5/7 → 2/7 at a 0.005 robustness
margin, and that behaviour is a measurement, not a defect.

## Guards (required to be RED on their defect)

1. **A row with top 0.31 and runner-up 0.29 over a tight bulk is NOT kept** — the exact
   counter-example the brief names.
2. **The cross-class keep-rate bound holds** — asserted on the calibration set.
3. **Flag off is bit-identical** — the shipped number to the last bit.
4. **Mutation check** — forcing the margin to 0 must change the kept set; if it does not, the
   flag is inert and the guard passes vacuously.
5. **Blank-frame and absent-truth are still rejected** with the flag on.
6. **Where 5d can act** — the count of rows mapped at or below chance is measured and reported.

## Cost

The calibration pair sets are small (≤ 8 objects × ≤ 6 pairs per type, one alignment each) —
**projected ≈1.5–2 h**, printed before the run. It is one heavy job, run alone.
