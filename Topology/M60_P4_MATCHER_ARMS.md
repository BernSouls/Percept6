# M60 / PART 4 — THE TWO CHEAP MATCHER ARMS

Directive: (a) `MATCH_DEGREE0_PAIR_USES_APPEARANCE` on; (b) `MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS`
on (or raise `MAX_PAIR_EVALS`). Report the refinement rounds actually run before/after. Ship only
on a clear DEV gain that breaks nothing.

## Arms (a) and (b) are both INERT — measured, not assumed

Before the fix below, the four configurations were run over 8 DEV pairs, scoring the same
pairs in the same process:

| arm | mean score | pairs budget-exhausted | wall |
|---|---|---|---|
| baseline | 0.403223 | 8/8 | 741.1 s |
| degree0 | 0.403223 | 8/8 | 463.3 s |
| budget | 0.403223 | 8/8 | 474.0 s |
| both | 0.403223 | 8/8 | 493.0 s |

**Identical to the last digit on every pair.** That is not a null result, it is an
unreachable one, and the cause was found:

### (b) was DEAD on every scored path

`MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS` is implemented in `matching/alignment.py` as a block
that raises `max_pair_evals` to the size of the matrix a round actually costs — gated on
**`max_pair_evals is not None`**, i.e. "let the budget be derived". But `joint_mcs` passed

```python
rounds=int(P.MATCH_ALIGN_ROUNDS), max_pair_evals=P.MATCH_ALIGN_MAX_PAIR_EVALS
```

**explicitly**, and `joint_mcs` is the call site every scored pair goes through. So the block
could never fire. Fixed: `joint_mcs` now hands `None` when the flag is on (the mode the block
implements) and the configured value unchanged when it is off, so the off path is bit-identical.
`tests/test_m60_p4_budget.py` — 3 tests, **2 fail on the old code**.

### (b) with the fix: the derived budget is UNBOUNDED, and that is the finding

With the flag reachable, a pair no longer finishes in 136 s. Measured: the run reached
`degree0` for all 8 pairs at 40-92 s each, then entered `budget` and did not complete a single
pair in ~45 minutes, so the arm was stopped (R3: no unbounded read). `max_pair_evals` becomes
`positive_cells * factor`, and with `MATCH_ALIGN_BUDGET_CELL_FACTOR = 1.0` on these graph sizes
that removes the binding constraint ENTIRELY rather than raising it to something finishable.

That is the useful answer to the directive's question. The budget **is** the binding constraint
(8/8 pairs exhausted it before), and a *scaled* budget is not a shippable setting: it converts a
bounded 136 s pair into an open-ended one. Raising `MATCH_ALIGN_MAX_PAIR_EVALS` to a specific
larger number is a different, bounded experiment and it is not run here.

### (a) `MATCH_DEGREE0_PAIR_USES_APPEARANCE` is inert on these pairs

Turning it on changes no score, on any of the 8 pairs, before or after the budget fix. It only
affects a pair whose side has DEGREE-0 nodes *eligible for appearance pairing*; on these DEV
pairs either no such node survives to the pairing stage or the pairing it enables is not reached
under the exhausted budget. Reported as inert; **not shipped** (the directive's gate is "a clear
DEV gain", and there is no gain).

## The verdict on PART 4

**Neither arm ships.** (a) does not move a number. (b) is now reachable but its only measured
effect is to remove the runtime bound — which is a worse trade, not a better score. The honest
statement of the constraint, for PART 8's layers, is:

> On the restored front end a DEV pair is a **bounded heuristic that exhausts its budget**, so
> every pair score in this mission is a **floor** of what the aligner could reach, and the
> aligner's own docstring says it "does not certify optimality".

That is the real reason a cheap matcher arm cannot be shown to help here, and it is a property
of the search, not of the features.

## Rounds actually run

`rounds_used` is the solver's own counter and it is reported by the read rows rather than
reconstructed here. The measured fact that matters is `budget_exhausted = True` on 8/8 pairs in
every configuration: the refinement loop exits on the budget before its scheduled rounds
complete, so the "rounds run" is a floor and not `MATCH_ALIGN_ROUNDS = 4`.
