# M42 — the node term charged per side, and the mission's own objects

**One run per arm. No sweep, no re-tuning. Every number below carries the F note.**

> **THE F NOTE.** Every number in this report is *the M35 statistic (top-1 among the candidate set;
> the normalised margin `(true − best impostor)/true`) applied to this mission's population* — the F
> statistic of an M35 number plus the **population-identity offset**. The offset here has four
> parts, all stated: (1) the rows are **twelve FRESH objects** no M38–M41 row ever used, not M38–M41's
> eight; (2) the candidate pool is the **sixteen FRESH objects**, so chance is 1/5, not 1/5 of a
> different pool; (3) the degree bins are ETH-80's own 41-view grid; (4) the door chooses both the
> candidate set and the view, so the scorer is asked a five-way question, not a sixteen-way one.

Commit: this mission's work sits on `arena/c316ca3a-percept6` on top of `53fe520` (M41).

---

## Part 0 — the corrected diagnosis

M41 left one number and one story. The number: on the eight M38 rows at k=16 the places arm's top-1
was 0.750 against the door's 0.979, Δ −0.229 [−0.396, −0.083]. The story: the node term is
`2·credit/(|A|+|B|)`, so a candidate that carries more places is charged a smaller fraction, and the
**true** object — being the same object, hence the same size — was paying for its own size against
smaller impostors.

That story is **half right, and the half it gets wrong matters**:

* the term *is* a per-side rule already — `2·credit/(|A|+|B|)` is exactly the **harmonic mean** of
  `credit/|A|` and `credit/|B|`, and its numerator `H·(|A|+|B|)` is `2·credit` **regardless of how
  the credit splits between the sides** (Part 1 verifies the identity on real pairs: the two agree to
  1e-12). So the shipped node *mass* does not, by itself, know the candidate's size;
* what does know it is the **denominator** `|A|+|B| + edge_mass` — a candidate with more places
  divides the same numerator by a larger number;
* and the real signal in the data is the opposite of a pure penalty: on the 48 M40 rows the true
  candidate's own node credit rises with its own place count at ρ = **+0.862**, while its node-term
  *rank* barely moves with size at all (ρ = −0.034). The true object is not being defeated by its
  size; it mostly wins the node term (mean node-term rank **1.271** of 5) and loses elsewhere.

So the rule the mission asks for is worth measuring — but the diagnosis it inherits is not the whole
deficit, and Part 4 says so in numbers.

---

## Part 1 — how much does a candidate's own place count decide its node term and its rank?

**Read-only in the sense that matters:** these are M40's own 48 rows at k=16, its own candidate sets,
its own chosen views (`m40_plan.json`), re-scored with every M42 switch **off** — no new
configuration, no flag changed for the measurement, no number fed back into a decision.

**What could *not* be recovered, said plainly.** The mission asked for M40's *stored* credit records.
M40's records did not carry `|A|` and `|B|` separately, and the sandbox lost `.cache` between M41 and
M42, so the stored records are gone and the per-side arm was **not** derivable from them anyway. The
240 candidate-pairs were therefore re-scored from the same plan with the same code; the flag-off
score of that path is byte-identical to the shipped one (Part 3's digest, and the frozen pair scores
in `tests/test_m42_node_rule.py`).

### 1a — the dependence, measured

48 rows × 5 candidates = 240 records; every candidate has `|A|`, `|B|`, its node credit, its node
term and its final score.

| population | n | mean \|B\| | ρ(\|B\|, node-term rank) | ρ(\|B\|, final rank) | ρ(node credit, \|B\|) | mean node-term rank |
|---|---|---|---|---|---|---|
| **true** | 48 | 1475.8 (1134–1833) | **−0.034** | −0.071 | **+0.862** | **1.27** / 5 |
| impostor | 192 | 1434.3 (1113–1760) | −0.157 | −0.039 | +0.646 | 3.43 / 5 |
| all | 240 | 1442.6 | −0.149 | −0.084 | +0.678 | 3.00 / 5 |

*F note as above; population = M40's 48 rows, 5 candidates each, k=16.*

Reading: a bigger candidate earns **more** absolute node credit (ρ +0.86 for the true object) and yet
a **slightly higher** (worse) node-term rank (ρ −0.03 to −0.16, i.e. bigger ⇒ better rank, since rank
1 is best: the sign says bigger is *slightly better* here). The size penalty that M41's report
asserted does not appear as a rank-order fact on these rows.

### 1b — where the per-side term could be recomputed, and what is left of the dependence

| quantity | value |
|---|---|
| mean `term_per_side / term_shipped` | **0.9517** |
| rows where the two rules pick a different best candidate | **6 / 48** |
| … impostor → true (the rule helps) | **4** |
| … true → impostor (the rule hurts) | **1** |
| ρ(\|B\|, rank by per-side term) vs ρ(\|B\|, rank by shipped term) | **−0.128** vs **−0.149** |

*F note as above.*

**Size dependence is not gone — it is 0.02 smaller in ρ.** The rule is a real change (mean level
−4.8 %, six rows re-ordered) but it is not the missing explanation: if the size term were the deficit,
flipping it would move far more than one tenth of the rows' ordering. Part 4 measures the
consequence directly.

---

## Part 2 — DONE criteria

**(2a) The formula, on the same denominator.** In `matching/joint_mcs.py`, right where the shipped
score is assembled, both node terms are computed from the same `nodes`, `|A| = len(na)`,
`|B| = len(nb)`, `edge_mass` and `w`:

```
shipped   score = (H·(|A|+|B|) + 2·w·credit_edge) / (|A|+|B| + edge_mass),  H = 2·credit/(|A|+|B|)
per-side  score = (m·(|A|+|B|) + 2·w·credit_edge) / (|A|+|B| + edge_mass),  m = min(credit/|A|, credit/|B|)
```

`PLACEMENT_NODE_PER_SIDE` selects between them; off, the per-side branch is **not entered** and the
shipped expression is untouched. The flag's docstring (`parameters/_text.py`) states the rule and the
algebra; the parenthesisation slip M41's notes recorded (`H*|A|+|B|`) is **fixed** there.

**(2b) The record.** `PLACEMENT_SCORER_RECORD` (and, implicitly, `PLACEMENT_NODE_PER_SIDE`) attaches
`JointMCS.scorer_record`:

```
node_credit, node_mass_a, node_mass_b, node_mass,
node_term_harmonic, node_fraction_a, node_fraction_b, node_term_min,
edge_credit, edge_mass, w, denominator, score_shipped, score_per_side, n_mapped
```

so **both arms are rebuildable from one call**, and a pair is never scored twice for them. The
record is carried through the reverse-direction rebuild in `joint_mcs()` (the `replace`-style
reconstruction copies it) — without that copy the arm would silently change whenever the sweep took
the other direction.

**The tests, and why they go red on a revert** — `tests/test_m42_node_rule.py`, **5 passed**:

| test | what it pins | red on revert because |
|---|---|---|
| `test_the_shipped_node_term_is_the_harmonic_mean_of_the_two_sides` | `H = 2·credit/M` and `H =` harmonic mean of the two fractions | the shipped term stops being that number |
| `test_the_record_rebuilds_both_arms_and_stores_both_sides` | 13 fields present; both arms rebuild to 1e-12; the two arms differ | the record loses `|A|`/`|B|` or an arm |
| `test_the_rule_charges_the_candidate_through_its_weak_side` | per-side term `= credit/max(|A|,|B|)`; in *score* terms the per-side arm charges a bigger candidate **less** than the shipped arm does | the flag is wired to the wrong side or not wired |
| `test_flag_off_is_bit_identical_on_the_three_pairs` | the **frozen** flag-off score of three named pairs, `max |Δ| = 0.0` | any change to the flag-off path |
| `test_the_flag_does_not_move_the_shipped_score_inside_the_record` | flag-on's own `score_shipped` equals flag-off's, exactly | the flag leaking into the shipped expression |

The three frozen pairs (flag off): `apple1-035-045 / apple1-022-000` **0.3553847570623179**,
`apple1-035-045 / apple2-035-045` **0.34109253171390574**, `cup1-035-045 / cup2-035-045`
**0.48250797607063395**. Max |Δ| on a re-run of the same three pairs: **0.0**, each measured in a
**fresh process** (see below).

**A reproducibility fact this mission stumbled on, and what it means for the numbers.** While
building the frozen test, the same pair with the same flags returned two different numbers
(Δ = 0.0046) inside one long-lived pytest process — the graph cache hands out one graph object per
content hash and later stages memoise onto it, so a process can carry a cell's history into a later
score. The identity check therefore runs one pair per process. **The evaluation itself was checked
the same way:** three (query, candidate) pairs drawn from the 176-pair memo were re-scored in fresh
processes and reproduced **exactly** — `0.545025781264 / 0.54365652446`,
`0.35746018164 / 0.321712320436`, `0.329590321871 / 0.298453084941` (shipped / per-side), **max
|Δ| = 0.0** against the memo. The harness scores each pair once, in file order, and the analysis
never revisits a pair, so the ordering inside a shard cannot have moved a number.

---

## Part 3 — the flag-off digest

`Topology/m40_digest.py` hashes 40 cells (10 objects × 4 views — M34/M38/M39's set): node counts,
every node's signature (class, hash, quantised bins, graded population), every edge with its class and
parameter bins, and the dense-layer census. It scores nothing, so it compares two trees without a
number in between.

| tree | cells | digest |
|---|---|---|
| base, `53fe520` (worktree `/tmp/wt_m42`) | 40 | `7bb5b40dc88e588c` |
| this tree, M42 applied | 40 | `7bb5b40dc88e588c` |

**diffs 0 of 40; `per_cell` equal; `structure` equal.** The M42 change is inert when the flag is off,
by structure, not merely by the frozen pair scores.

---

## Part 4 — the evaluation on objects that never carried an M38–M41 row

### 4.0 who the rows are, and the proof they are new

`objects_report()` reads the splits and the mission's own statements, not a comment:

* the M38–M41 **rows** were `m38_views.eval_objects()` = apple/2, car/2, cow/1, cup/3, dog/5,
  horse/1, pear/2, tomato/1;
* their **candidate pools** were `held_out()` = DEV (24) + FRESH (16) = 40 objects, so every held-out
  object appeared as a candidate, though only eight as rows;
* **FIT (40) is excluded** from this mission's rows: the door was fitted on it (home advantage);
* **FRESH contains exactly four objects that were M38–M41 rows** — car/2, cow/1, cup/3, horse/1 — and
  they are excluded from the rows and kept in the pool;
* the **twelve rows** are therefore apple/4, apple/8, car/4, cow/5, cup/8, dog/6, dog/10, horse/6,
  pear/5, pear/9, tomato/5, tomato/9 — all eight classes, no object that ever carried a row.

**Rows:** 12 objects × 2 queries (`090-022` at 22.0° at k=16, `066-153` at 29.7°) = **24 rows**.
**Pool:** the 16 FRESH objects; **chance top-1 = 0.2**. **Pairs scored:** 176 distinct
(query, candidate) pairs, each read under both arms in one alignment each (M42/2b: the record carries
both). **Refusals: 0** — the harness raises on any flag leak, and both shards completed.

Retrieval stage: the door ranked the true object first in **24 / 24** rows, so the four impostors are
the door's own top four among the other fifteen.

### 4.1 the three arms, per k (24 rows, 12 object clusters, paired, 10 000 resamples, seed 20261118)

| k | arm | top-1 | Δ vs door | rank of true | normalised margin | Δnm vs door |
|---|---|---|---|---|---|---|
| 8 | **door** | **1.000** [1.000, 1.000] | — | 1.000 | +0.0457 [+0.0296, +0.0639] | — |
| 8 | places-only (**shipped**) | 0.958 [0.875, 1.000] | −0.042 | 1.083 | +0.1161 [+0.0871, +0.1472] | +0.0704 |
| 8 | places-only (**per-side**) | 0.917 [0.792, 1.000] | **−0.083 [−0.208, 0.000]** | 1.125 | **+0.1288 [+0.1000, +0.1589]** | **+0.0831 [+0.0484, +0.1190]** |
| 16 | **door** | **1.000** [1.000, 1.000] | — | 1.000 | +0.0427 [+0.0266, +0.0608] | — |
| 16 | places-only (**shipped**) | 0.958 [0.875, 1.000] | −0.042 | 1.083 | +0.1084 [+0.0828, +0.1330] | +0.0657 |
| 16 | places-only (**per-side**) | **0.958** [0.875, 1.000] | **−0.042 [−0.125, 0.000]** | 1.125 | **+0.1280 [+0.0983, +0.1579]** | **+0.0853 [+0.0538, +0.1167]** |

**every arm against places-only (shipped), paired, and per-side against the door:**

| k | comparison | Δtop-1 | Δrank | Δnormalised margin |
|---|---|---|---|---|
| 8 | **per-side − shipped** | **−0.0417 [−0.125, 0.000]** | +0.042 | **+0.0126 [+0.0031, +0.0209]** |
| 16 | **per-side − shipped** | **0.0000 [0.000, 0.000]** | +0.042 | **+0.0196 [+0.0107, +0.0314]** |
| 8 | **door − shipped** | **+0.0417 [0.000, +0.125]** | −0.083 | **−0.0704 [−0.1077, −0.0345]** |
| 16 | **door − shipped** | **+0.0417 [0.000, +0.125]** | −0.083 | **−0.0657 [−0.0933, −0.0382]** |
| 8 | per-side − door | −0.0833 [−0.2083, 0.000] | +0.125 | +0.0831 [+0.0484, +0.1190] |
| 16 | per-side − door | −0.0417 [−0.125, 0.000] | +0.125 | +0.0853 [+0.0538, +0.1167] |

**The inversion worth naming.** The door wins top-1 by 4.2 pp (interval *touching* 0) and **loses**
the normalised margin by 6.6–7.0 pp (interval excluding 0). The door is right more often, but by a
smaller fraction of its own true score: its best impostor sits much closer to the true object than the
scorer's best impostor does. A door that is right on a hair and a scorer that is wrong once out of 24
are not the same kind of better.

*F note as above. Intervals are object-clustered (the 24 rows averaged to their 12 objects, then
resampled 10 000 times, seed 20261118).*

### 4.2 reach per bin (degrees from the query to its nearest stored view)

| k | bin | rows | door top-1 | shipped top-1 | per-side top-1 |
|---|---|---|---|---|---|
| 8 | **0–15°** | **0** | — | — | — |
| 8 | 15–30° | 12 | 1.000 | 1.000 | 1.000 |
| 8 | 30–45° | 12 | 1.000 | 0.917 | 0.833 |
| 16 | **0–15°** | **0** | — | — | — |
| 16 | 15–30° | 24 | 1.000 | 0.958 | 0.958 |

**The 0–15° bin has zero rows because it is unreachable on this dataset, not because it was missed:**
the grid's views are 22° apart at the nearest, and every ladder(k) keeps `000-000` and spreads away
from it, so no query can be within 15° of a stored view at any k this mission ran. Reported as
unreachable, and no bin was run with n = 0.

Every loss this mission saw is in the **30–45°** bin at k=8 (and the single loss at k=16 is
`cow/5|066-153`). The rule costs exactly one row at k=8 — `pear/5|066-153`, where the per-side term
raises `apple/8` above the true `pear/5` — and changes the winner in one more wrong row
(`cow/5|066-153`: `cow/1` → `horse/1`, both impostors).

### 4.3 the two bars, decided before the numbers

| bar | k=8 | k=16 |
|---|---|---|
| **(i)** per-side − door top-1: object-clustered interval includes 0 or is positive | **MET** — −0.083 [−0.208, **0.000**] | **MET** — −0.042 [−0.125, **0.000**] |
| **(ii)** the hard rows (8 of 24, smallest door margin at k=16, rule fixed before any scorer number) keep a point estimate that is not negative | **MET** — Δ = **0.000 [0.000, 0.000]** (n=8) | **MET** — Δ = **0.000 [0.000, 0.000]** (n=8) |
| other rows, for the record | Δ = −0.125 [−0.350, 0.000] (n=16) | Δ = −0.062 [−0.300, 0.000] (n=16) |

The hard rows are `apple/4|066-153`, `apple/8|090-022`, `cow/5|090-022`, `dog/6|066-153`,
`dog/6|090-022`, `tomato/5|066-153`, `tomato/5|090-022`, `tomato/9|066-153`.

**Both bars are met, and the honest reading is narrower than "the rule wins".** The per-side rule does
not lose anything on the hard rows (nothing to lose: the door is perfect there and the scorer is too),
and its deficit against the door is 4–8 pp with an interval that touches 0. It does not beat the door
anywhere.

### 4.4 the per-piece credit table — true object vs the door's best impostor

Mean values per row; "true above" counts rows where the true object's piece exceeds the impostor's.

| piece | k | mean, true | mean, impostor | true above | share | chance |
|---|---|---|---|---|---|---|
| node credit `Σ` | 16 | **1221.3** | 1054.7 | 22 / 24 | **0.917** | 0.5 |
| node credit `Σ` | 8 | 1223.8 | 1072.1 | 20 / 24 | 0.833 | 0.5 |
| existing edges credit | 16 | **492.0** | 366.2 | 20 / 24 | **0.833** | 0.5 |
| existing edges credit | 8 | 497.4 | 373.0 | 18 / 24 | 0.750 | 0.5 |
| **node term `m` (per-side)** | 16 | **0.8313** | 0.7020 | **23 / 24** | **0.958** | 0.5 |
| **node term `m` (per-side)** | 8 | 0.8262 | 0.7092 | 22 / 24 | 0.917 | 0.5 |
| \|A\| (query) | 16 | 1437.0 | — | — | — | — |
| \|B\| (candidate) | 16 | **1443.0** | 1348.5 | — | — | — |

*F note as above.*

The true object's weaker-side node term beats the impostor's in 23 of 24 rows — the node term is the
scorer's strongest piece, and it is strong **because the true object earns more credit**, not because
it is bigger. The edge term is weaker (0.83) and the true object's `|B|` is 7 % larger than the
impostor's, so what the true object pays for its size is real but small.

---

## Part 5 — bounds and what this does and does not say

**What the rule did**

* It is **inert when off** — digest equal on 40 cells, frozen pair scores equal to the last bit, no
  flag leak into the shipped expression (Part 3, Part 2).
* It **costs nothing at k=16** (Δtop-1 = 0.000 [0.000, 0.000]) and **raises the normalised margin** by
  +0.0126 at k=8 and +0.0196 at k=16, both intervals excluding 0. The margin gain is real: on the same
  rows the true object's score is now further from its best impostor's.
* It **re-orders 6 of the 48 M40 rows' best candidate**, four in the true object's favour (Part 1b).

**What it did not do**

* It did **not** close the gap to the door: 0.958 vs 1.000 (Δ −0.042 [−0.125, 0.000] at k=16), and at
  k=8 it costs one row (0.917 vs 0.958).
* It did **not** remove the size dependence (ρ −0.149 → −0.128), so the size term cannot be the
  deficit. If it were, the repair would have moved the ordering, not 0.02 of a rank correlation.
* It did **not** make the scorer's own number larger in absolute terms: `m ≤ H` always, so every
  per-side score is lower than or equal to the shipped one (mean term ratio 0.952). Only the ranking
  is changed, which is what the statistic reads.

**So the deficit lives elsewhere.** Two candidates, both stated and neither tested here: (a) the door
averages its evidence over **16 stored views** while the scorer reads **one** view per candidate — the
door's arm is a maximum over 16 shots, the scorer's is one; (b) the edge/place correspondence charges
the true object on `existing_edges` in 4 of 24 rows even when the node term is right. This mission was
barred from changing the evidence set; a mission that could would have to give the scorer the same
16 views the door sees, or prove that one view suffices.

**Wider caveats, in the same order as their weight**

1. **24 rows, 12 object clusters.** The intervals are object-clustered, but 12 clusters is few; a
   single object moves top-1 by 4.2 pp.
2. **One bin at k=16.** The 0–15° bin is empty by construction; the near regime this mission wanted to
   speak about is the 22° distance, which the door already solves perfectly.
3. **The door chooses the candidate set.** The scorer is asked a five-way question among the door's
   preferred objects, so "the scorer is worse" means "worse at this five-way question", not "worse at
   retrieval".
4. **No sweep, one run.** The two bars and the hard-row rule were written before the numbers; nothing
   was re-tuned after them, and no bin was re-cut.

---

## Part D — conclusion

The node term is now charged per side, on the same denominator, behind a flag that is proved inert
when off — and the arithmetic is exactly what the mission asked for: `min(credit/|A|, credit/|B|)`
scaled by the same node mass, over the same `|A|+|B|+edge_mass`. Tested by five tests that go red on a
revert, by a 40-cell structural digest against `53fe520` (equal), and by frozen pair scores (|Δ| = 0).

**The rule is not the deficit.** On twelve objects that never carried an M38–M41 row it holds top-1 at
k=16 and improves the normalised margin by +0.020 (CI [+0.011, +0.031]), but the door is still perfect
and the scorer still trails by 4 pp. M41's diagnosis — "the node term's size dependence is the
deficit" — does not survive the measurement: the dependence is small to begin with (ρ −0.15), the true
object earns *more* credit for being bigger (ρ +0.86), and replacing the harmonic mean by the weaker
side moves the ordering in 6 of 48 rows.

**What is left to explain, named.** The door sees sixteen views of every candidate and the scorer sees
one. Until a mission gives the scorer the same evidence, the comparison of "the scorer" to "the door"
measures the evidence set as much as the scorer. That is the next thing to test, and this mission was
right to forbid itself from testing it here.

---

## Files

| file | what it holds |
|---|---|
| `matching/joint_mcs.py` | the per-side node term (2a) and `JointMCS.scorer_record` (2b) |
| `parameters/_text.py` | `PLACEMENT_NODE_PER_SIDE`, `PLACEMENT_SCORER_RECORD` with the rule and the algebra |
| `tests/test_m42_node_rule.py` | the five tests, the frozen pair scores |
| `Topology/m42_eval.py` | object proof, Part 1 rebuild, pool cells, retrieval, plan, pairs, analysis |
| `Topology/results/placement/m42_objects.json` | the split membership and the new-row proof |
| `Topology/results/placement/m42_part1_analysis.json` | 1a and 1b |
| `Topology/results/placement/m42_ranks.json` | the door's pool retrieval (24/24 true-first) |
| `Topology/results/placement/m42_plan.json` | the 24 rows and the 176 (query, candidate) pairs |
| `Topology/results/placement/m42_analysis.json` | every number in Part 4 |
| `/tmp/m42_digest_base.json`, `/tmp/m42_digest_new.json` | the 40-cell digests (identical) |

**Test suite:** `python -m pytest tests -q` → **357 passed, 14 skipped, 4 subtests passed, 0 failed**
(14:11). Three of those are `tests/test_section_b.py` failures that M42 itself caused and fixed while
writing this report: the new test module applied the deployed flag set to `parameters` and did not put
it back, leaking `PLACEMENT_MATCHER_STRICT` into the next module. The module now restores every
`PLACEMENT_*` switch in an autouse fixture, and the frozen-score test runs its three pairs one per
fresh process (see the reproducibility note in Part 2).
