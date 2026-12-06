# M61 / STEP 5d — PRE-REGISTERED RULE: THE DISTINCT-BUT-WEAK ROW

**Status: written and committed BEFORE the implementation and before any number.**
Flag: `MATCH_KEEP_DISTINCT`, default **OFF**.

## The gap this closes

STEP 5b settled how an abstention is CHARGED. It left the opposite case untouched, and STEP 5c.d
measured what that costs: on the identity pair — the one place where the true correspondence is
known — the gate abstained on **32–40% of rows, 100% of them `flat`, and 92–97% of the abstained
rows had the CORRECT node as their best cell**. Those are rows that are **distinct** (their best
cell genuinely beats the field) but **weak** (the margin to the runner-up is small), and the
current gate treats them exactly like an ambiguous row.

There is a second, independent kill point with the same blind spot: `objective.py` drops a mapped
pair whose chance-corrected credit is `<= 0.0` at `~502`, so a correspondence that sits at chance
is removed from the mapping entirely — the same "unmatched by `> 0.0`" defect STEP 0 recorded, on
the scoring side.

## The rule

A row is classified ONCE, before either kill point, into three classes:

1. **CLEAR** — best beats the runner-up by a margin in units of THAT ROW'S OWN null spread, and
   clears the floor. Behaves exactly as shipped.
2. **DISTINCT BUT WEAK** — the row's cells clearly separate (the best beats the runner-up by the
   same row-relative margin, computed **BEFORE the at-chance clip**, so cells at or below the
   class null are still visible), but the best does not clear the floor. Under the flag these
   rows:
   * stay **matchable** for the aligner — they are not removed from the seed grid;
   * stay **in the mapping at ZERO node credit** instead of being dropped at chance — the node
     keeps its correspondence, so the alignment it induces is not thrown away;
   * have their **incident edges MEASURED** (credited normally), unlike an abstention under the
     5b rule, where they are unmeasured.
3. **AMBIGUOUS** — no clear separation. **Still abstains**, and stays **unmeasured** per the 5b
   rule. Nothing about 5b changes for these rows.

### The margin is in units of the row's own null spread

`margin_units = (best - runner_up) / spread_where_spread_is_the_row's own null spread`
(robust: the median absolute deviation of the row's above-null cells, with a floor so a row of
identical cells cannot divide by zero). **The pair score stays absolute and calibrated: no
per-reference rescaling, and nothing here rescales `matrix`.** The units are used to DECIDE, not
to rescale.

### Why "keep in the mapping at zero credit" is not the rejected `keep_zero` charge

`keep_zero` (rejected in STEP 5b) kept an **abstained** node at zero credit while its mass stayed
full — charging the abstention as missing structure. This rule is the opposite: the node is not
abstaining, it is a **measured correspondence that merely earned no node credit**, so it belongs
in the mapping AND its incident edges are credited. The distinction is measured by
`test_zero_credit_rows_still_credit_their_edges`.

## Axis independence (a rule, not a promise)

**These two decisions do not stack.** A row is EITHER `keep_distinct` (an above-chance
correspondence kept for edge measurement) OR `abstained` (unmeasured under 5b). The flag is
evaluated first; a row it keeps is removed from the abstention set before 5b's charge is computed,
so no row is ever both kept and charged. There is one ruler per level (R6), and this is the
written statement of which one applies.

## Guards (written with the implementation)

1. `score(A,B)` **does not depend on other gallery candidates** (no per-reference rescaling).
2. **Blank-frame and absent-truth queries are still rejected** — the flag must not make the
   system accept everything.
3. **Forward and reverse agree.**
4. **Flag OFF is bit-identical** — the shipped number to the last bit.
5. **A mutation check**: forcing every row to "distinct" must change the score; if it does not,
   the flag is inert and the guard passes vacuously.
6. **Zero-credit rows still credit their edges** (this is what distinguishes it from `keep_zero`).

## How it is measured

This arm **changes the alignment**, so unlike 5b it cannot be re-scored from one alignment: it
needs a **re-alignment**. Measured by re-alignment on a **DEV-pool subset**, with the hours printed
before the run (R4), and reported under the pre-registration's retirement rule
(`M61_STEP6_RULE.md` §b): within-query AUC improving with an object-clustered CI excluding zero,
AND blank-frame and absent-truth rejection not degrading. Otherwise the flag is **retired with that
reason and a test**.
