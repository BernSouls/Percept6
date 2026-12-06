# M61 / STEP 5 — WHY THE CORRESPONDENCE LAYER IS INERT

A4 said: test the mask-escape hypothesis FIRST. It is confirmed, and the confirmation is exact.

## The hypothesis, and the two lines that prove it

`matching/alignment.py` built `seed_matrix` (the masked grid), assigned the SEED from it, and
then handed the **raw** `matrix` to both later stages:

| stage | line (pre-fix) | read | consequence |
|---|---|---|---|
| seed assignment | `_assign(seed_matrix, ...)` | masked | abstention applied |
| refinement rounds | `_assign(matrix, ...)` | **RAW** | every masked row RESTORED on round 1 |
| fixed-point prune | `matrix[idx_a[u]][idx_b[v]]` | **RAW** | restored rows are what the score is charged for |

So the mask reached the seed and was overruled ~immediately. The layer was not inert because its
rule was weak; it was inert because **two of the three stages never looked at its output**.

## Measurement, before the fix (pinned pair `apple1-035-045` x `apple1-022-000`)

    rows seen 2979, abstained 2020 (68%), seed mapping CHANGED,
    final score 0.4008778757913257  ==  the flag-OFF score, to the last digit.

68% of rows abstained and the pair score did not move at all. That is the inertness, measured.

## The fix

Both stages now read the same masked grid:

    new_mapping = _assign((matrix if seed_mask is None else seed_mask), ...)   # refinement
    _grid = matrix if seed_mask is None else seed_mask                          # prune

`seed_mask` is `None` whenever the layer is off, so the off path evaluates to `matrix` and is
**bit-identical**: re-measured OFF `0.4008778757913257` after the fix, unchanged. R7 holds.

## Movement (R1: a verified bug fix ships ON, with the movement stated)

| arm | score | mapping size (final `_assign`) |
|---|---|---|
| OFF | 0.4008778757913257 | 1140 |
| ON (fixed) | 0.1730940379986383 | 410 |

The layer now acts. **It acts by deleting the abstained nodes** — which is not what
`matching/correspondence.py` says it does.

## The contradiction the fix exposed

`matching/correspondence.py`, verbatim:

> A row that abstains leaves its nodes in the mapping at ZERO credit, so their placement still
> votes; it does not delete them and it does not rescale anything.

Measured: mapping 1140 -> 410. The nodes are deleted, not carried at zero credit. The seed
already behaves this way (`_assign` drops `w[i][j] <= 0.0` at `alignment.py:877`), so this is
**pre-existing M60 behaviour, not something the STEP 5 fix introduced**. Nobody saw it because
refinement put the rows back before the score was read.

And the documented rule cannot be satisfied by the obvious reading: the evidence score is
`calibrate(node_coverage) * conjunction(systematicity)`, and `quality` is consumed nowhere
outside `archive/`. Carrying the entries at zero credit without touching `n_match` therefore
leaves `node_coverage` — and the score — **identical to OFF**, i.e. inert again.

So "zero credit" only means something if it is charged somewhere. Two defensible charges exist,
and choosing between them is a SEMANTICS decision for the owner, not a bug fix:

* **D — DELETION (current).** Abstained nodes leave the mapping; `node_coverage` falls.
  Simple, already implemented, but it contradicts the written rule, and it charges an
  abstention as a coverage penalty rather than as absent evidence.
* **B — ZERO EVIDENCE CREDIT.** The node stays in the mapping (placement still votes, nothing is
  deleted, `unmatched_a/b` unchanged), but the correspondence earns nothing: it does not count
  toward `n_match` for `node_coverage`, and edges at its endpoints are not credited as
  preserved. This is what the docstring appears to intend, and it keeps the layer from
  conflating "I abstained on this row" with "this object has fewer nodes".

No evaluation read has been taken; this note is mechanism only.
