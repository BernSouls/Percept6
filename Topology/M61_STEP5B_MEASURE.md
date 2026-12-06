# M61 / STEP 5b — THE REGISTERED RULE, MEASURED ON THE DEV PAIRS

> **CORRECTED at STEP 5c.** The first version of this file reported top-1 0.5714 / 0.4286 / 0.2857
> and AUC 0.8647 / 0.8321 / 0.7519. Those figures were **wrong or mislabelled** and are withdrawn.
> The cause is recorded in "What was wrong with the first table" below; every number here now comes
> from `work/tools/m61_report.py`, the single reporting function, and reproduces from
> `Topology/m61_step5b_dev.json` with no other code.

Rule: `M61_STEP5B_RULE.md`, committed and pushed **before** any code or number.
Read: `Topology/m61_step5b_dev.json` — 64 pairs, one alignment each, all four charges read from
that one alignment (`matching.charge_lab` is the only implementation; `matching.objective` calls it).
Instrument: `work/tools/m61_step5b_dev.py`.  Reporter: `work/tools/m61_report.py`.

## Conditions (R5)

* 2 classes (apple, car) — **8 DEV queries**, gallery 8, **chance 1/8 = 0.1250**.
* **7 of 8 rankable**; 1 door-miss (`apple/2`'s truth is absent from its own door shortlist — a
  shipped-system miss, reported, not absorbed into the scorer's denominator).
* 64 pairs, all genuine cross-view comparisons: query `090-022`, candidate `000-000`,
  **0 identical image pairs**. The query image is never in its own candidate set (F1).
* Mass version: **before 4a/4c** — the edge mass has not yet been limited by 4a. These numbers are
  not comparable with anything measured after 4a.
* 2 classes and 7 rankable queries **decide nothing by themselves**. Everything below is a
  mechanism check on the DEV pool, not a result.

## The result

| arm | top-1 over 7 rankable | top-1 over all 8 (door-miss) | margin @0.005 | margin @0.01 | AUC within-query | AUC pooled (cross-query scale) |
|---|---|---|---|---|---|---|
| `off` | **0.7143** (5/7) | 0.6250 (5/8, miss 1) | 0.2857 | 0.2857 | **0.8367** | 0.8601 |
| `keep_zero` (rejected) | 0.7143 | 0.6250 | 0.2857 | 0.2857 | 0.8367 | 0.8601 |
| `delete` (rejected) | 0.4286 (3/7) | 0.3750 | 0.1429 | 0.0000 | 0.8367 | 0.8163 |
| **`exclude` (the rule)** | **0.4286** (3/7) | 0.3750 | 0.1429 | 0.0000 | **0.8163** | 0.7609 |

Baselines on the same rows (these are what a score must beat to be doing anything):

| baseline | top-1 /7 | AUC within-query |
|---|---|---|
| mapped-pair count alone | 0.4286 | 0.8163 |
| candidate size (edge-mass proxy) alone | 0.1429 | 0.5816 |

**The mapped-pair count alone scores exactly what `exclude` scores on within-query AUC (0.8163)
and on top-1 (3/7).** That is the single most important number in this file: measured on this
pool, `exclude` is indistinguishable from ranking by how much of the two graphs the aligner
managed to correspond.

## Per-query gaps in `off` (truth minus best impostor)

| query | truth | best impostor | gap |
|---|---|---|---|
| apple/1 | 0.276023 | 0.319443 | **−0.043421** |
| apple/2 | — (truth not shortlisted) | 0.316155 | — |
| apple/3 | 0.343509 | 0.343371 | **+0.000138** |
| apple/4 | 0.349952 | 0.281960 | +0.067992 |
| car/1 | 0.326906 | 0.312815 | +0.014090 |
| car/2 | 0.293231 | 0.302013 | −0.008782 |
| car/3 | 0.310223 | 0.308445 | +0.001778 |
| car/4 | 0.314367 | 0.314016 | +0.000351 |

Four of the five wins are by less than 0.002. **Margin-robust top-1 collapses from 5/7 to 2/7 the
moment a win must exceed 0.005** — the shipped ordering on this pool is a coin-flip ordering at
the precision the scores actually differ by, and it says so before any charge is applied.

## Is `exclude` better or worse? **UNDECIDED.**

`exclude` wins 0 of the 7 queries against `off`, and `off` wins 2 (apple/1 7→2 and car/2 3→2 go
*to* exclude; apple/4 1→7 and car/1 1→2 go *away* from it). Net 3/7 vs 5/7.

A 2-versus-0 lead on 7 queries is not evidence. Two-sided exact sign test over the 7 paired
outcomes: **p = 0.5**. `exclude` is **UNDECIDED** on this pool; its cost is visible, its benefit
is not measurable here.

Consequently: **the charge stays at its default `"off"`**, and the margin (0.10) and floor (0.20)
are **NOT** tuned — lowering either to make a class score is forbidden, and these numbers give no
licence to revisit them.

## Two plain statements required by STEP 5c

1. **With the charge off, the layer is inert for the alignment.** The layer does not choose the
   alignment: the seed is never masked (`alignment.py`, the "THE SEED IS NEVER MASKED" block), so
   layer-ON with charge-OFF is **bit-identical** to layer-OFF — verified live on a DEV pair
   (0.403798784626 both ways). What the layer does is *record* which rows it would abstain on; the
   charge is what converts that record into a number. The two weak-match kill points are still
   live and are **not** addressed by this rule: `joint_mcs.py` (~963, the chance-corrected grid)
   and `objective.py` (~502, the at-chance drop).
2. **The charge moves within-query AUC by about 0.02** — 0.8367 → 0.8163, i.e. **−0.0204** — and
   pooled AUC by 0.099. That is the whole size of the effect on this pool.

## What was wrong with the first table

Three separate defects, all in *reporting*, none in the mechanism:

1. **Denominator.** The first script divided hits by ALL 8 queries and the document then wrote the
   result as if it were over the rankable set (0.625 ≈ 5/8 published as 0.5714). The correct
   value over 7 rankable is 0.7143. The reporter now always prints the rankable count and the
   door-miss count beside the figure.
2. **`AUC` was pooled.** 0.8647 was the AUC over every (truth, impostor) pair across all queries at
   once — a cross-query *scale consistency* measure — and it was compared against a per-query
   ordering claim. The within-query AUC is 0.8367. Both are now reported under names that cannot
   be confused.
3. **The `exclude` column in the run log was the raw `off` value.** The tool printed
   `score_off` for both columns while the JSON carried the real variants, so the log looked like
   the charge did nothing. The numbers in this file come from the JSON via the reporter.

## What this does and does not establish

* **Does:** the mechanism works and is visible. `off` and `keep_zero` are bit-identical (the
  measured confirmation of why keep-at-zero was rejected); `delete` and `exclude` both change the
  number the harnesses read; all four arms are read from one alignment, so the comparison is not
  contaminated by an alignment the other arms never ran.
* **Does not:** show `exclude` is better. On this pool it is worse on both top-1 and within-query
  AUC, and it is indistinguishable from the mapped-pair-count baseline. Whether the underlying
  idea (an abstention is an absence of measurement, not evidence) is right cannot be decided on 2
  classes and 7 rankable queries — that is what the DEV pool in `M61_STEP6_RULE.md` is for.
* 68% of A-side rows abstain under the layer; mean measured share 0.449 (0.336–0.560). The gate's
  abstention reasons are diagnosed in STEP 5c.d, because a gate that abstains on 68% of rows is
  itself a suspect.

## Flag state

`MATCH_CORRESPONDENCE_CHARGE` defaults to `"off"`. With it off nothing is charged and the shipped
number is bit-identical. Guards: `tests/test_m61_step5b_charge.py` (11 tests), including the two
invisibility defects this step actually hit — the charge applied to a formula the harnesses do not
read, and a branch that reported another arm's number. Both are now RED under mutation.

# STEP 5c.d — GATE DIAGNOSTICS

Source: `work/tools/m61_step5c_gate.py` → `Topology/m61_step5c_gate.json`;
`work/tools/m61_step5c_ident.py` → `Topology/m61_step5c_ident.json`.
4 DEV pairs and 4 same-image identity pairs.  Nothing here is a retrieval number.

## Why the gate abstains, by its own reason

| pair | rows | abstained | `flat` | `empty` | `below_floor` |
|---|---|---|---|---|---|
| apple/1 | 5131 | 3052 (59.5%) | 60% | 28% | 12% |
| apple/3 | 4664 | 2906 (62.3%) | 73% | 19% | 9% |
| apple/4 | 4960 | 3191 (64.3%) | 76% | 15% | 8% |
| car/2 | 4838 | 2967 (61.3%) | 56% | 31% | 13% |
| **total** | **19593** | **12116 (61.8%)** | **66%** | **23%** | **10%** |

On real cross-view pairs: two thirds of abstentions are `flat` (evidence exists, it cannot
choose), one third is `empty`+`below_floor` (no above-chance evidence at all).

## The identity pair: the only place the answer is known

| pair | rows | abstained | best cell CORRECT in abstained rows | correct in committed rows |
|---|---|---|---|---|
| apple/1 | 2783 | 910 (32.7%) | **91.8%** | **100.0%** |
| apple/3 | 2501 | 941 (37.6%) | **94.3%** | 100.0% |
| apple/4 | 2601 | 1030 (39.6%) | **96.5%** | 100.0% |
| car/2 | 2597 | 872 (33.6%) | **96.8%** | 100.0% |

On the identity pair **100% of the rows the gate abstained on were `flat`: zero `empty`, zero
`below_floor`.** Every abstention there is ambiguity, and **92–97% of the rows it abstained on
had the CORRECT node as their best cell.**

## The answer to the required question

> Does abstention come from rows with no above-chance evidence, from ambiguity, or from a mis-set
> gate?

**It depends on the pair, and the split is now measured rather than argued:**

* On real cross-view pairs the gate abstains mostly on **rows with no above-chance evidence**
  (one third `empty`/`below_floor`) and mostly because of **ambiguity** (two thirds `flat`).
* On a pair whose true correspondence is the identity, the gate is **not** finding missing
  evidence — it abstains **only** on ambiguity, and **it abstains on rows whose best cell was
  already correct in 92–97% of cases.**

That third number is the uncomfortable one. A row whose best cell is right, abstained because the
runner-up scored within 0.10 of it, is a row where the margin is rejecting a correct answer. It
is evidence that the margin (0.10) is **tight relative to how narrowly correct matches win** on
the chance-corrected grid — and it is exactly the pressure that must **not** be answered by
lowering the margin, because the same margin is what suppresses five of the seven DEV wins down to
two at the 0.005 threshold.

**No change is made here.** The diagnosis is recorded; any change to the gate goes through a
written rule and a re-measurement, not through this note.

# STEP 5c.e — REJECTION VIABILITY

Question: can a single global score threshold separate an absent-truth query from real ones?

**No.** The absent-truth query `apple/2` scores **0.316155**, and the truth scores of the seven
rankable queries span **0.276023 – 0.349952**. The absent query sits **inside** the truth range —
above two real truths (`apple/1` 0.276, `car/2` 0.293). Any global threshold that rejects it also
rejects more than one correct answer. **Global-threshold rejection is not viable at this mass.**

Rejection must therefore be **margin-based** — on the gap to the runner-up, not on the score. The
gaps in `off`:

| kind | gaps |
|---|---|
| wins (5) | +0.000138, +0.000351, +0.001778, +0.014090, +0.067992 |
| losses (2) | −0.008782, −0.043421 |

A rule "accept only if the gap exceeds k":

| k | queries kept | of those, wrongly ranked |
|---|---|---|
| 0.000 | 5 / 7 | 0 |
| 0.001 | 3 / 7 | 0 |
| 0.002 | 2 / 7 | 0 |
| 0.005 | 2 / 7 | 0 |
| 0.010 | 2 / 7 | **0** |
| 0.020 | 1 / 7 | **0** |

**The margin rule is viable and the score rule is not.** At any k ≥ 0.000 the number of wrongly
ranked *accepted* answers is **zero** — every rejected query is one the scorer had already ranked
wrong. The cost is coverage, not correctness: a margin rule converts wrong answers into
abstentions and keeps only the answers that were separated.

Two limits on that claim, stated so it is not over-read:
* it is measured on **7 queries and 2 classes**, and 5 of the 7 have a gap under 0.002, so the
  curve above is decided by a handful of pairs;
* the absent-truth query cannot be tested against the margin rule at all — it has no truth to be
  ranked, so a margin rule would *abstain* on it (there is no close runner-up to trust), which is
  the right behaviour but is not a measurement here. STEP 6's absent-truth arms are where that
  gets measured.

**No rejection rule is shipped here.** This is a viability measurement on the DEV pool, recorded
because the pre-registration's retirement rule requires blank-frame and absent-truth rejection to
be tracked, and this says which KIND of rule can be tracked.
