# MISSION 41 — does the graph scorer carry anything the door does not?

Branch `arena/c316ca3a-percept6`, from `c31f24f` (M40). **Read-only**: no pair was scored, no flag
was changed, nothing was deleted. Every number below is read from three files M40 wrote before any
of this was asked —

* `Topology/results/placement/m40_ranks.json` — the door's per-view scores, 40 objects × 16 views,
  written by `m40_eval.py --ranks` before a single pair score existed;
* `Topology/results/placement/m40_plan.json` — the 48 rows, their five candidates, and the stored
  view the matcher was handed per (row, candidate, k);
* `.cache/placement_m40/pairs_0.json` and `pairs_1.json` — the 599 pair scores and their credit
  records.

The door's score for a candidate **at k** is the max of its per-view scores over the **first k
stored views** — the same views the matcher was given — so both sides of every comparison see the
same k. Rebuilding the places arm's score from its own record gives a **maximum error of 2 × 10⁻¹⁰**
(C1), so the record and the score are the same object.

*F: beside every number — it is the M35 statistic (top-1 among the candidate set; the normalised
margin (true − best impostor)/true) applied to this mission's population, i.e. an M35 number plus
the population-identity offset. No weight was swept, no bin edge was swept.*

---

## Part A — the door and the scorer on the same rows and the same five candidates

### A1. Which k the 97.9 % is at, and the door's own top-1 among the five

**The 97.9 % is the k=16 number, and only the k=16 number.** The retrieval stage is computed once,
over all sixteen stored views (`m40_eval.py --ranks` → `rank_true_retrieval`), so it does not vary
with the k the matcher is scored at; recomputing it from the per-view scores at each k shows how
much of it survives when the door may look at fewer views:

| k | door top-1 of 40 | mean rank of 40 | rows whose rank is the k=16 rank |
|---|---|---|---|
| 2 | 0.625 | 0.688 | 31 / 48 |
| 4 | 0.771 | 0.375 | 37 / 48 |
| 8 | 0.875 | 0.188 | 42 / 48 |
| **16** | **0.979** | **0.021** | 48 / 48 |

*(M35 statistic plus the population-identity offset.)* So M40's "the door puts the true object first
in 47 of 48 rows" is **k=16**; at k=8 it is 42 of 48, at k=4 it is 37, at k=2 it is 30.

**The door alone, ranked among the same five candidates the scorer ranked** (the true object plus
the door's own top four), per k, n = 48:

| k | door top-1 | CI (objects) | rank / 5 | normalised margin | mean door margin |
|---|---|---|---|---|---|
| 2 | 0.625 | [0.417, 0.833] | 1.583 | +0.0092 | 0.00948 |
| 4 | 0.771 | [0.604, 0.917] | 1.375 | +0.0152 | 0.01493 |
| 8 | 0.875 | [0.771, 0.958] | 1.188 | +0.0175 | 0.01733 |
| 16 | 0.979 | [0.938, 1.000] | 1.021 | +0.0190 | 0.01880 |

By angle at k=16: 15–30° **0.975** (n = 40), 30–45° **1.000** (n = 8). The 0–15° and 45–60° bins are
empty on this corpus (22.0° is its finest view spacing).

### A2. Scorer against door, paired, object-clustered (10,000 resamples, seed 20261118, 8 clusters)

| k | door top-1 / rank | scorer top-1 / rank | Δ top-1 (scorer − door) | CI | Δ rank (door − scorer) | CI | excludes 0 |
|---|---|---|---|---|---|---|---|
| 2 | 0.625 / 1.583 | 0.479 / 2.125 | −0.146 | [−0.396, +0.125] | −0.542 | [−1.188, +0.104] | no / no |
| 4 | 0.771 / 1.375 | 0.646 / 1.729 | −0.125 | [−0.396, +0.146] | −0.354 | [−1.083, +0.354] | no / no |
| 8 | 0.875 / 1.188 | 0.812 / 1.354 | −0.062 | [−0.229, +0.125] | −0.167 | [−0.521, +0.188] | no / no |
| **16** | **0.979 / 1.021** | **0.750 / 1.375** | **−0.229** | **[−0.396, −0.083]** | **−0.354** | **[−0.625, −0.146]** | **yes / yes** |

n = 48 rows, 8 object clusters, in every cell. **At k=16 the scorer is resolvably below the door on
both readings; at k ≤ 8 the difference is not resolvable.** *(M35 statistic plus the
population-identity offset.)*

**One caveat that must sit beside A2, because it changes what the number means.** The five
candidates are the door's own top four. The door's 0.979 among them is therefore not an independent
recognition result — it is the door being asked to reproduce an ordering it produced. What A2 does
establish, without tautology, is that **the scorer cannot reproduce the shortlist ordering of the
door**: given the door's five, the matcher re-ranks them worse than the door's own descriptor did,
and at k=16 it does so by a resolvable margin. The only genuinely non-tautological rows are the one
row the door gets wrong and Part B's hard rows.

### A3 — the row-level table (k=16, the regime the scorer is quoted at)

`D` = the door correct, `S` = the scorer correct, on the same five candidates. Bin = the distance
from the query to the nearest stored view at k=16; `same` = the impostor that took the row belongs
to the true object's class.

**D right, S wrong — n = 12**

| row | deg | bin | class | impostor | same class | door rank | scorer rank | door nm | scorer nm | hard row |
|---|---|---|---|---|---|---|---|---|---|---|
| apple/2 \| 068-270 | 22.0 | [15,30] | apple | apple/8 | yes | 1 | 2 | 0.0074 | -0.0420 | yes |
| cow/1 \| 068-270 | 22.0 | [15,30] | cow | dog/6 | no | 1 | 2 | 0.0076 | -0.0019 | yes |
| dog/5 \| 068-270 | 22.0 | [15,30] | dog | pear/5 | no | 1 | 3 | 0.0148 | -0.1178 | no |
| pear/2 \| 090-112 | 22.0 | [15,30] | pear | pear/9 | yes | 1 | 4 | 0.0088 | -0.0593 | no |
| tomato/1 \| 068-270 | 22.0 | [15,30] | tomato | tomato/5 | yes | 1 | 2 | 0.0083 | -0.0119 | yes |
| tomato/1 \| 090-022 | 22.0 | [15,30] | tomato | tomato/9 | yes | 1 | 2 | 0.0103 | -0.0239 | no |
| apple/2 \| 066-243 | 29.7 | [15,30] | apple | apple/8 | yes | 1 | 2 | 0.0026 | -0.0014 | yes |
| horse/1 \| 066-153 | 29.7 | [15,30] | horse | horse/10 | yes | 1 | 2 | 0.0677 | -0.0092 | no |
| horse/1 \| 066-243 | 29.7 | [15,30] | horse | horse/5 | yes | 1 | 2 | 0.0205 | -0.0035 | no |
| tomato/1 \| 066-153 | 29.7 | [15,30] | tomato | tomato/9 | yes | 1 | 4 | 0.0038 | -0.1923 | yes |
| tomato/1 \| 066-243 | 29.7 | [15,30] | tomato | tomato/5 | yes | 1 | 3 | 0.0023 | -0.1747 | yes |
| apple/2 \| 035-315 | 30.0 | [30,45] | apple | apple/5 | yes | 1 | 2 | 0.0174 | -0.0501 | no |

**D wrong, S right — n = 1**

| row | deg | bin | class | impostor | same class | door rank | scorer rank | door nm | scorer nm | hard row |
|---|---|---|---|---|---|---|---|---|---|---|
| pear/2 \| 068-270 | 22.0 | [15,30] | pear | apple/10 | no | 2 | 1 | -0.0004 | 0.0976 | yes |

**both wrong — n = 0**

(none)

**both right — n = 35**

| row | deg | bin | class | impostor | same class | door rank | scorer rank | door nm | scorer nm | hard row |
|---|---|---|---|---|---|---|---|---|---|---|
| apple/2 \| 090-022 | 22.0 | [15,30] | apple | tomato/1 | no | 1 | 1 | 0.0135 | 0.1283 | no |
| apple/2 \| 090-112 | 22.0 | [15,30] | apple | apple/8 | yes | 1 | 1 | 0.0070 | 0.0830 | yes |
| car/2 \| 068-270 | 22.0 | [15,30] | car | pear/2 | no | 1 | 1 | 0.0714 | 0.0007 | no |
| car/2 \| 090-022 | 22.0 | [15,30] | car | cup/10 | no | 1 | 1 | 0.0309 | 0.1618 | no |
| car/2 \| 090-112 | 22.0 | [15,30] | car | pear/9 | no | 1 | 1 | 0.0471 | 0.1210 | no |
| cow/1 \| 090-022 | 22.0 | [15,30] | cow | cow/9 | yes | 1 | 1 | 0.0052 | 0.1021 | yes |
| cow/1 \| 090-112 | 22.0 | [15,30] | cow | dog/6 | no | 1 | 1 | 0.0052 | 0.0806 | yes |
| cup/3 \| 068-270 | 22.0 | [15,30] | cup | cup/5 | yes | 1 | 1 | 0.0202 | 0.1678 | no |
| cup/3 \| 090-022 | 22.0 | [15,30] | cup | cup/4 | yes | 1 | 1 | 0.0207 | 0.2854 | no |
| cup/3 \| 090-112 | 22.0 | [15,30] | cup | cup/4 | yes | 1 | 1 | 0.0179 | 0.2603 | no |
| dog/5 \| 090-022 | 22.0 | [15,30] | dog | cow/4 | no | 1 | 1 | 0.0116 | 0.1305 | no |
| dog/5 \| 090-112 | 22.0 | [15,30] | dog | dog/8 | yes | 1 | 1 | 0.0027 | 0.0575 | yes |
| horse/1 \| 068-270 | 22.0 | [15,30] | horse | cow/9 | no | 1 | 1 | 0.0272 | 0.1190 | no |
| horse/1 \| 090-022 | 22.0 | [15,30] | horse | horse/5 | yes | 1 | 1 | 0.0345 | 0.1242 | no |
| horse/1 \| 090-112 | 22.0 | [15,30] | horse | dog/10 | no | 1 | 1 | 0.0354 | 0.0466 | no |
| pear/2 \| 090-022 | 22.0 | [15,30] | pear | pear/9 | yes | 1 | 1 | 0.0344 | 0.1453 | no |
| tomato/1 \| 090-112 | 22.0 | [15,30] | tomato | tomato/9 | yes | 1 | 1 | 0.0136 | 0.0521 | no |
| apple/2 \| 066-153 | 29.7 | [15,30] | apple | apple/8 | yes | 1 | 1 | 0.0026 | 0.0507 | yes |
| car/2 \| 066-153 | 29.7 | [15,30] | car | pear/2 | no | 1 | 1 | 0.0407 | 0.1545 | no |
| car/2 \| 066-243 | 29.7 | [15,30] | car | pear/9 | no | 1 | 1 | 0.0500 | 0.1387 | no |
| cow/1 \| 066-153 | 29.7 | [15,30] | cow | cup/4 | no | 1 | 1 | 0.0106 | 0.0207 | no |
| cow/1 \| 066-243 | 29.7 | [15,30] | cow | cow/9 | yes | 1 | 1 | 0.0085 | 0.1058 | yes |
| cup/3 \| 066-153 | 29.7 | [15,30] | cup | cup/5 | yes | 1 | 1 | 0.0173 | 0.1301 | no |
| cup/3 \| 066-243 | 29.7 | [15,30] | cup | cup/5 | yes | 1 | 1 | 0.0210 | 0.1856 | no |
| dog/5 \| 066-153 | 29.7 | [15,30] | dog | dog/8 | yes | 1 | 1 | 0.0038 | 0.0070 | yes |
| dog/5 \| 066-243 | 29.7 | [15,30] | dog | horse/10 | no | 1 | 1 | 0.0116 | 0.0503 | no |
| pear/2 \| 066-153 | 29.7 | [15,30] | pear | pear/9 | yes | 1 | 1 | 0.0049 | 0.0633 | yes |
| pear/2 \| 066-243 | 29.7 | [15,30] | pear | apple/10 | no | 1 | 1 | 0.0012 | 0.1131 | yes |
| car/2 \| 035-315 | 30.0 | [30,45] | car | pear/9 | no | 1 | 1 | 0.0745 | 0.0973 | no |
| cow/1 \| 035-315 | 30.0 | [30,45] | cow | dog/6 | no | 1 | 1 | 0.0118 | 0.0097 | no |
| cup/3 \| 035-315 | 30.0 | [30,45] | cup | cup/5 | yes | 1 | 1 | 0.0149 | 0.1443 | no |
| dog/5 \| 035-315 | 30.0 | [30,45] | dog | cow/10 | no | 1 | 1 | 0.0172 | 0.0146 | no |
| horse/1 \| 035-315 | 30.0 | [30,45] | horse | horse/5 | yes | 1 | 1 | 0.0265 | 0.0904 | no |
| pear/2 \| 035-315 | 30.0 | [30,45] | pear | apple/10 | no | 1 | 1 | 0.0092 | 0.1075 | no |
| tomato/1 \| 035-315 | 30.0 | [30,45] | tomato | tomato/5 | yes | 1 | 1 | 0.0166 | 0.0559 | no |

### A3 — the 2×2 counts at every k

| k | D right, S wrong | D wrong, S right | both right | both wrong | n |
|---|---|---|---|---|---|
| 2 | 12 | 5 | 18 | 13 | 48 |
| 4 | 12 | 6 | 25 | 5 | 48 |
| 8 | 7 | 4 | 35 | 2 | 48 |
| 16 | 12 | 1 | 35 | 0 | 48 |

Rows where the scorer rescues the door (D wrong, S right) at k=16 — the only one — and at k=2,
where there are five:

- k=16 `pear/2|068-270` 22.0°, bin [15,30], class pear, impostor `apple/10` (same class: no), door rank 2 → scorer rank 1
- k=2 `cow/1|066-243` 66.0°, bin [60,90], class cow, impostor `dog/6` (same class: no), door rank 4 → scorer rank 1
- k=2 `cow/1|068-270` 68.0°, bin [60,90], class cow, impostor `dog/6` (same class: no), door rank 4 → scorer rank 1
- k=2 `pear/2|066-243` 66.0°, bin [60,90], class pear, impostor `apple/10` (same class: no), door rank 3 → scorer rank 1
- k=2 `pear/2|035-315` 35.0°, bin [30,45], class pear, impostor `apple/10` (same class: no), door rank 2 → scorer rank 1
- k=2 `pear/2|068-270` 68.0°, bin [60,90], class pear, impostor `apple/8` (same class: no), door rank 2 → scorer rank 1

---

## Part B — the rows where the door is least sure

### B1. The rule, written to disk before any scorer number was read

`Topology/m41_door_vs_scorer.py --hard` was run first and wrote
`Topology/results/placement/m41_hard_rows.json`; it reads **`m40_ranks.json` only**. The rule,
verbatim from that file:

> the 16 of 48 rows with the smallest door margin at k=16 (true door score − best impostor door
> score), ties by (key, qview)

The cut is clean: the 16th margin is **0.008450764**, the 17th is **0.008723514**. The hard set spans
margins −0.00043 to +0.00845, and one of the 16 is a row the door already gets wrong. **All 16 sit in
the 15–30° bin** (the near regime), across five classes (apple 4, cow 4, pear 3, tomato 3, dog 2);
the rest of the field is 8 rows at 30–45° and 24 at 60–90°+.

### B2. Door against scorer on those 16 rows, and on the other 32

| k | hard rows (n = 16): door → scorer | Δ (scorer − door) | CI | other rows (n = 32): door → scorer | Δ | CI |
|---|---|---|---|---|---|---|
| 2 | 0.250 → **0.375** | **+0.125** | [−0.300, +0.500] | 0.812 → 0.531 | −0.281 | [−0.521, −0.042] |
| 4 | 0.625 → 0.625 | 0.000 | [−0.467, +0.400] | 0.844 → 0.656 | −0.188 | [−0.448, +0.042] |
| 8 | 0.625 → **0.688** | **+0.062** | [−0.333, +0.467] | 1.000 → 0.875 | −0.125 | [−0.188, −0.021] |
| 16 | 0.938 → 0.625 | −0.312 | [−0.700, +0.100] | 1.000 → 0.812 | −0.188 | [−0.344, −0.094] |

*(M35 statistic plus the population-identity offset; object-clustered bootstrap as in A2.)*

**Does the scorer add anything on the hard rows? Not in any way this population can resolve.** On
the 16 rows where the door is least sure, the scorer is *better* at k=2 (+2 rows) and k=8 (+1 row),
*equal* at k=4, and *worse* at k=16 (−5 rows) — and **every one of those intervals spans zero**. With
n = 16 the interval allows almost anything: the k=8 reading admits everything from "the scorer loses
a third of the hard rows" to "it gains nearly half of them". The one thing the hard rows do say
against the scorer is at k=16, and even there the interval is [−0.70, +0.10]. Meanwhile on the 32
**easy** rows the scorer is reliably below the door (k=8 −0.125 [−0.188, −0.021]; k=16 −0.188
[−0.344, −0.094]) — it loses rows the door already had. The honest summary of B: **the scorer costs
the door rows it had, and buys nothing back on the rows it did not have.**

---

## Part C — what carries the scorer's signal

### C1. Is the true pair's credit above the best impostor pair's, per piece?

n = 48 rows per k; "best impostor" is the impostor that set the row's margin (the one the scorer
ranked highest). Chance for a two-way comparison is **0.5**. Two readings: the raw **credit** (what
the record stores, and what the mission asks for) and the piece **as a score term** (the credit over
its own per-pair denominator, which is what actually moves the score — the two differ because every
pair carries its own mass).

| k | piece | credit: true > impostor | as a score term | n | chance |
|---|---|---|---|---|---|
| 2 | nodes | 30 (0.625) | 24 (0.500) | 48 | 0.5 |
| 2 | existing edges | 25 (0.521) | 26 (0.542) | 48 | 0.5 |
| 2 | place→place relations | 25 (0.521) | 23 (0.479) | 48 | 0.5 |
| 4 | nodes | 31 (0.646) | 20 (0.417) | 48 | 0.5 |
| 4 | existing edges | 39 (0.812) | 36 (0.750) | 48 | 0.5 |
| 4 | place→place relations | 31 (0.646) | 29 (0.604) | 48 | 0.5 |
| 8 | nodes | 35 (0.729) | 27 (0.562) | 48 | 0.5 |
| 8 | existing edges | 35 (0.729) | 36 (0.750) | 48 | 0.5 |
| 8 | place→place relations | 32 (0.667) | 33 (0.688) | 48 | 0.5 |
| 16 | nodes | 36 (0.750) | 33 (0.688) | 48 | 0.5 |
| 16 | existing edges | 38 (0.792) | 41 (0.854) | 48 | 0.5 |
| 16 | place→place relations | 35 (0.729) | 35 (0.729) | 48 | 0.5 |

*(M35 statistic plus the population-identity offset.)* The pieces are correctly signed far more often
than chance and never close to always: at k=16 the edges are the most reliable piece as a score term
(41/48, 0.854), the place→place relations next (35/48, 0.729), and **the node term — the largest
single term in the score — the least reliable (33/48, 0.688)**. At k=4 the node term as a score term
is *below* chance (20/48, 0.417).

### C2. On the rows the scorer loses, which piece pushed the impostor above the truth?

At k=16 the scorer loses **12 of 48** rows, and **10 of those 12** to an impostor of the true
object's own class. Per-row decomposition of the score into its terms (a positive number means the
TRUE pair earned more of that term; the row is lost exactly when the terms sum below zero):

| row | deg | impostor | same class | denom true / impostor | node term | edge term | place→place term | other edges | total gap | largest deficit |
|---|---|---|---|---|---|---|---|---|---|---|
| apple/2 \| 066-243 | 29.7 | apple/8 | yes | 6790 / 6314 | -0.0110 | +0.0105 | +0.0256 | -0.0151 | -0.0005 | other_edges |
| apple/2 \| 035-315 | 30.0 | apple/5 | yes | 9472 / 9021 | -0.0017 | -0.0157 | +0.0075 | -0.0232 | -0.0174 | other_edges |
| apple/2 \| 068-270 | 22.0 | apple/8 | yes | 6901 / 6975 | -0.0165 | +0.0004 | +0.0119 | -0.0115 | -0.0161 | nodes |
| horse/1 \| 066-153 | 29.7 | horse/10 | yes | 9740 / 9710 | +0.0021 | -0.0050 | -0.0010 | -0.0039 | -0.0029 | existing_edges |
| horse/1 \| 066-243 | 29.7 | horse/5 | yes | 7548 / 7537 | -0.0069 | +0.0056 | -0.0060 | +0.0116 | -0.0013 | nodes |
| pear/2 \| 090-112 | 22.0 | pear/9 | yes | 6409 / 5928 | -0.0241 | -0.0003 | +0.0411 | -0.0414 | -0.0244 | other_edges |
| tomato/1 \| 090-022 | 22.0 | tomato/9 | yes | 5421 / 4860 | -0.0211 | +0.0101 | -0.0206 | +0.0307 | -0.0110 | nodes |
| tomato/1 \| 066-153 | 29.7 | tomato/9 | yes | 7155 / 5521 | -0.0789 | +0.0081 | -0.0249 | +0.0329 | -0.0709 | nodes |
| tomato/1 \| 066-243 | 29.7 | tomato/5 | yes | 7235 / 5512 | -0.0727 | +0.0110 | -0.0107 | +0.0216 | -0.0618 | nodes |
| tomato/1 \| 068-270 | 22.0 | tomato/5 | yes | 5865 / 5911 | -0.0080 | +0.0032 | +0.0080 | -0.0048 | -0.0048 | nodes |

Tally of the largest single deficit: **node term 6 of 10**, other edges 3, existing edges 1 (at credit
level, without the denominators: nodes 4, place→place 4, edges 2). Over all 12 losing rows the tally
is nodes 7, other edges 4, existing edges 1.

**The mechanism, and it is a denominator effect rather than a credit effect.** In **7 of these 10
rows the true pair earns MORE absolute node credit than the impostor**, and in **8 of 10 its union
place count is larger** (7,155 against 5,521; 7,235 against 5,512; 9,472 against 9,021; …). The node
term is `2 · node_credit / (|A| + |B|)`, and the query side is common to all five candidates, so the
difference is entirely the candidate's own place count: `tomato/1|066-153` earns **+38.3 more node
credit** than its impostor and still loses the node term by **−0.0789**, because its denominator is
30 % larger. The scorer's largest term is, in effect, ranking candidates partly by how few places
their stored view happens to contain.

---

## Part D — the conclusion

**No: on this population the graph scorer carries no signal the door lacks that can be resolved.**
On the door's 16 least-confident rows — all of them at 22–30°, the regime the thesis names — the
scorer's top-1 is +0.125 [−0.300, +0.500] at k=2, 0.000 [−0.467, +0.400] at k=4, +0.062
[−0.333, +0.467] at k=8 and −0.312 [−0.700, +0.100] at k=16: **every interval contains zero**, so
the most the data supports is that on the hard rows the scorer is indistinguishable from the door,
while on the 32 easy rows it is resolvably worse (−0.125 [−0.188, −0.021] at k=8, −0.188 [−0.344,
−0.094] at k=16) and overall at k=16 it is −0.229 [−0.396, −0.083] below the door whose shortlist it
is given. **What loses those rows is the node term**: 6 of the 10 same-class losses have the node term
as their largest deficit, the node term is the least reliable piece as a score term (0.688 at k=16
against 0.854 for the edges, and below chance at k=4), and the reason is not that the true pair earns
less node credit — it earns *more* in 7 of the 10 — but that the node term divides by `|A| + |B|`, so
a candidate whose stored view has fewer places wins the ratio. **The single next repair** is
therefore to charge the node term per side instead of over the union count — credit each side's own
mapped fraction and take the weaker, the `min_credit` rule the edge term in this same scorer already
uses — so that a candidate's place count cannot enter the node term as a free parameter; the stored
record keeps only the union mass, so that repair cannot be evaluated from the files this mission is
allowed to read, and evaluating it is the next mission's work.
