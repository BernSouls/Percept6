# M46 — the dense layer, audited: what holds, what does not, and what was fixed

*Branch `arena/c316ca3a-percept6`. Scripts: `Topology/dense_audit/a1..a6`; the read's cells are committed as
`Topology/dense_audit/read_k1_cells.jsonl`. Numbers below are the ones
the scripts printed; every claim is answered CONFIRMED / REFUTED / CANNOT TELL, with the file:line
and the measurement that decides it.*

---

## PART 1 — VERIFY

### 1. DECOMPOSE — **CONFIRMED** (the decomposition is exact)

`Topology/dense_audit/a1_decompose.py` scores one cell at a time (13 cells: query `apple/10`, view
`000-000`, the 12 shortlisted objects and the truth) and records every piece the wired score is made
of. Rebuilding the two arms from the pieces alone —

    A = 2*(N + w*E) / (Ml + Me)
    B = 2*((N + Dc) + w*(E + Wc)) / (Ml + Me + Mm + Wm)

— reproduces `score_shipped` on **13 of 13 cells to the last bit (0 mismatches)**. The pieces are the
ones `matching/joint_mcs.py:1060-1080` writes into `dense_record`, and the formula is the one at
`joint_mcs.py:1049-1056`.

| cell (query `apple/10` vs) | sparse A | wired B | dense-only | content-only | wiring-only | coverage |
|---|---|---|---|---|---|---|
| **apple/10 (truth)** | 0.3374 | 0.3083 | **0.1795** | 0.2948 | 0.0581 | 0.922 |
| cow/4 | 0.2767 | 0.2539 | 0.2061 | 0.4527 | 0.0707 | 0.909 |
| pear/4 | 0.2965 | 0.2799 | 0.2351 | 0.4451 | 0.0995 | 0.903 |
| cow/1 | 0.2744 | 0.2520 | 0.2045 | 0.4081 | 0.0836 | 0.783 |
| (12 false pairs) | 0.274-0.309 | 0.248-0.286 | mean 0.2044 | — | — | 0.78-0.91 |

**Sparse rate** 0.274-0.337; **dense rate** 0.165-0.235; **dense mass share of the denominator**
18 % on the true pair, 24-35 % on the false pairs.

### 2. DENSE-ALONE SCORES — the dense rate is **worse than identity-blind**

The dense-only rate of the true object is **0.1795**, *below every one of the twelve distractors*
(0.165-0.235, mean 0.2044): **AUC = 0.167** against a chance value of 0.5. The claim "identity-blind"
is refuted in the mild direction and confirmed in the strong one: on this cell the dense term is
**anti-predictive**. And B < A on all 13 cells — so it is a *weighting* problem on top of a signal
problem: the dense mass (24-35 % of the denominator) buys a numerator that points the wrong way.

### 3. THE CLAIM ABOUT WHICH RELATION CARRIES THE CREDIT — **REFUTED**

The audit predicted that ownership (`DENSE_IN_PLACE`) would dominate, since it is guaranteed by the
anchor rule. It does not:

| cell | Wc | `DENSE_IN_PLACE` | `DENSE_PROXIMITY` |
|---|---|---|---|
| apple/10 (truth) | 63.7 | 27.1 (42.6 %) | 36.6 (57.4 %) |
| cow/4 | 214.4 | 22.9 (10.7 %) | 191.5 (89.3 %) |
| pear/4 | 213.2 | 7.6 (7.6 %) | 92.4 % |
| (all false) | 125-241 | 8-26 % | 74-92 % |

The wiring term is *mostly* the proximity relation. What it measures is still wrong, but not for the
reason claimed.

### 4. "ONE DENSE NODE PER PLACE", AND THE CONSEQUENCE DRAWN FROM IT — **REFUTED**

`placement_join.py:302-324` does group by owning place and mint `DENSE_PROXIMITY` only inside a
group, so dense<->dense relations never cross places — **that part is CONFIRMED** (line 306:
`by_place.setdefault(assign[nid], [])`, line 308 `for owner, members in sorted(by_place.items())`,
line 316 `others = [(m, p) for m, p in members …]`). But the distribution is the opposite of "one
dense node per place":

| graph | dense nodes | places | places owning dense | mean per owning place | places owning >= 2 |
|---|---|---|---|---|---|
| apple/10 view 090-022 | 822 | 2,228 | 189 (8.5 %) | 4.4 | 121 |
| cow/4 view 000-000 | 843 | 1,510 | 223 (14.8 %) | 3.8 | 132 |

So the dense layer is *concentrated*: 822 dense nodes sit on 189 places, and there are 4,292
`DENSE_PROXIMITY` relations, not a handful. The "the dense layer adds no topology" conclusion does
not follow from this premise.

### 5. DIRECTION LEAK — **CONFIRMED as code, NOT MATERIAL on the cells measured**

`matching/joint_mcs.py:1221`: `if forward.score >= reverse.score` keeps the forward result, and
`forward.score` is the directional call's own score, which with `PLACEMENT_DOOR_DENSE_WIRING` on is
the **wired** score (`joint_mcs.py:1049-1056`). So the forward/reverse choice is made on a number
that includes the dense credit: **the code leak is real, and the M45 claim "the dense layer cannot
reach the alignment" was too strong** — it cannot reach the *search*, but it can reach the *choice of
direction*, and therefore which mapping the door returns.

Materiality, counted directly (`a2_leak_circularity.py`, the same four memoised directional calls
`joint_mcs` makes, comparing `forward.score >= reverse.score` with and without the wiring) on 13
cells: **direction differs on 0, mapping differs on 0**. On this sample the leak is inert; it is not
proven harmless in general.

### 6. THE CIRCULARITY CONTROL — **CONFIRMED: the credit is a selection artefact**

Inside the same matched place pairs, the dense content credit under (a) the shipped anchor pairing,
(b) five random one-to-one pairings inside the same groups, (c) all candidate pairs:

| | shipped | shuffled (mean) | excess (a-b) | all-pairs mean |
|---|---|---|---|---|
| **true pair** | 170.1 | 155.1 | **+15.0** | 0.674 |
| false pairs | 309.8 | 269.7 | **+40.1** | 0.636 |

The pairing rule adds **2.7× more credit to wrong pairs than to the right one**, and the all-pairs
mean similarity is 0.64-0.67 everywhere — dense content is similar between *any* two dense sets. The
credit does not measure identity; it measures how much texture two views happen to share.

### 7. `mapped: 0` — **CONFIRMED: a stale field, in this mission's own harness**

`Topology/m45_read.py:135` wrote a literal `"mapped": 0` into every row. It is not a real zero —
`m44_read.py:183` writes `len(c.mapping)`, and the same value is 1,286 on the cell measured here.
**Fixed** (the read now records `len(c.mapping)`); the field is now a real count.

### 8. REDUNDANCY — **the dense content is not redundant, it is weaker and nearly useless on top**

Bag descriptors over the 40-object protocol (query view vs one stored view, max over views,
`a3_redundancy.py`):

| bag | top-1 | top-5 | MRR | AUC | same-class AUC |
|---|---|---|---|---|---|
| dense content | 0.100 | 0.325 | 0.223 | 0.639 | 0.581 |
| sparse places | 0.125 | 0.425 | 0.273 | 0.747 | 0.639 |
| both | 0.125 | 0.425 | 0.280 | 0.762 | 0.643 |

Dense content alone is above chance (AUC 0.639) but *weaker* than the places bag (0.747), and adding
it to the places bag moves AUC by +0.015 and MRR by +0.007. So: **not redundant (it is a different,
weaker signal), but almost nothing on top of what the places already carry**. The "correlation
between a dense node's slots and its owner place's slots" cannot be computed — the two have different
arity (7 slots vs 5) and different classes, so it is **CANNOT TELL** as posed; the bag comparison
above is the honest version of that question.

### 9. THE GALLERIES — **the ceiling hides a difference at k=1**

From the committed 371 cells (`a5_galleries.py`, 7 whole queries, 2 classes — no arm ordering may be
claimed from this sample, and none is):

| gallery | A top-1 / MRR / AUC | B | C |
|---|---|---|---|
| k = 1 (`000-000`) | 0.43 / 0.581 / **0.857** | 0.43 / 0.550 / 0.786 | 0.29 / 0.498 / 0.762 |
| k = 2 | 1.00 / 1.000 / 1.000 | 1.00 / 1.000 / 1.000 | 1.00 / 1.000 / 1.000 |
| k = 4 | 1.00 / 1.000 / 1.000 | 1.00 / 1.000 / 1.000 | 1.00 / 1.000 / 1.000 |

At one stored view the arms separate (A > B > C on AUC); at two they are all perfect. **The k=4 read
was measuring a saturated task.**

Why it saturates — and it is not identity:

| query | truth at `000-000` (the observation pair) | truth at `090-000` | best distractor |
|---|---|---|---|
| apple/10 (A) | 0.3374 | **0.3837** | ~0.31 |
| car/2 (A) | 0.3086 | **0.4129** | ~0.31 |

The query is not the stored image: `_paths(obj, view)` builds the object *as observed from* that
view, so a query is never compared with a copy of itself. At k≥2 the truth wins because *a different
view of the same object* scores 0.38-0.41, well clear of every distractor; at k=1 the only stored
view of the truth is the observation pair itself (0.31-0.34), which four of the seven distractors
beat. So the ceiling is a property of the gallery, not of the arms — and it leaves **no headroom to
separate arms at k=4**.

**Decision, taken before the new read** (and not tuned after): the read runs the **k=1 gallery** —
single stored view, where the arms have room (A 0.857 vs B 0.786 vs C 0.762 on AUC in the seven
queries above) — over the same 16-query, 8-class, 40-object pool. k=4 is reported beside it, with the
saturation stated.

---

## PART 2 — THE FIX (only what Part 1 proved)

Two decision rules fired: *the dense rate is anti-predictive → stop adding dense mass to the score as
a blended rate, dense must enter the match*, and *the credit is a selection artefact → credit only
the excess over chance*.

**The design, stated before coding.** Each place gets ONE vector: the mean content of the dense nodes
it owns (`matching/joint_mcs.py:_dense_place_vectors`). The alignment's seed matrix then mixes the
sparse similarity with a dense place-to-place similarity that is **standardised within its row**, so
only the excess over that row's own chance survives (`_dense_match_boost`):

    z(i,j) = (cos(place_i, place_j) - row mean) / row sd      boost = clip(z, 0, 3)/3
    sim'(i,j) = (1-a)*sim(i,j) + a*boost(i,j)                 where boost > 0 and sim > 0

A place carrying no dense node keeps its sparse value exactly; a pair with no dense evidence at all
is the sparse pair bit for bit. The **score is the sparse formula**: no dense node credit, no dense
mass. Switches: `PLACEMENT_DENSE_IN_MATCH` (default **off**, dark) and `PLACEMENT_DENSE_MATCH_ALPHA`
= 0.5, declared, not swept.

### Before / after on the five pinned pairs (`a4_fix_eval.py --pins`)

| pair | pinned (A) | A | B_old (shipped dense) | **B_new (the fix)** | A exact? |
|---|---|---|---|---|---|
| apple1-035-045 × apple1-022-000 (same object) | 0.33252895308080127 | 0.33252895308080127 | 0.29104833154196486 | 0.3316413627339072 | **yes** |
| apple1 × apple2 (same class) | 0.30850684850618254 | 0.30850684850618254 | 0.27461739149009057 | 0.30746015695590817 | **yes** |
| cup1 × cup2 (same class) | 0.41282112801567261 | 0.4128211280156726 | 0.3090679718348284 | 0.410540178760723 | **yes** |
| apple1 × cup1 (cross) | 0.2897981629342159 | 0.2897981629342159 | 0.24339316679106188 | 0.28871529253036454 | **yes** |
| apple1 × car1 (cross) | 0.29666107423659804 | 0.29666107423659804 | 0.261593386291136 | 0.2953170669888507 | **yes** |

* **The shipped configuration does not move**: with `PLACEMENT_DENSE_IN_MATCH` off, all five sparse
  pins are bit-identical (and `B_old` reproduces M44's anchor+paired numbers to the last bit).
* **Ordering holds for all three arms** (same-object > same-class > best cross-class), including the
  new one.
* **The dilution is gone**: `B_old` sits 7-12 % below A on every pair; `B_new` sits 0.3-0.9 % below.

### Does the fix improve the matching? Honest answer: **not measurably**

On the same 13 cells (`a4_fix_eval.py --cells 13`):

| arm | true object | false mean | AUC | margin |
|---|---|---|---|---|
| A | 0.328667 | 0.279315 | 1.000 | +0.0494 |
| B_new | 0.328129 | 0.278747 | 1.000 | **+0.0494** |

The dense term changes the seed matrix enough to move every score by ~1e-3 and changes **nothing** in
the ranking: the margin is identical to four decimals. The dense layer's content is too weak
(AUC 0.639 on its own, +0.015 when added to the places bag) to reorder a seed matrix that is already
built from a far stronger signal. **That is the measured result and it is not being dressed up**: the
fix removes a dilution that was real, and buys no accuracy that can be seen.

---

## PART 3 — THE READ

**What was read.** 16 queries, **8 classes**, pool 40, shortlist 12 + the truth, **k = 1 stored view**
(the gallery the Part-1 measurement showed has headroom), arms **A** (sparse), **B** (the dense layer
as it ships), **D** (the fix). Every class is touched before any class gets a second query, per the
`STAGE1` order fixed in `Topology/m45_read.py:186-196`. **208 of 208 cells** completed (23 s/cell,
82 min, no cell dropped, no query partially read). Chance on this ranking is 1/13 = 0.077; the
mission's 0.025 is the 1/40 pool level.

### Per arm

| arm | top-1 | 95 % exact | top-5 | MRR | AUC |
|---|---|---|---|---|---|
| **A** sparse | **0.375** | [0.152, 0.646] | 0.562 | **0.497** | **0.688** |
| **B** dense as it ships | 0.188 | [0.040, 0.456] | **0.625** | 0.393 | 0.677 |
| **D** the fix | **0.375** | [0.152, 0.646] | 0.562 | **0.497** | **0.688** |

Per class (top-1, n=2 each): apple 1.00/1.00/1.00; car 0.00/0.00/0.00; cow 0.50/0.00/0.50;
cup 0.50/0.50/0.50; dog 0.50/0.00/0.50; horse 0.50/0.00/0.50; pear 0.00/0.00/0.00;
tomato 0.00/0.00/0.00 (A/B/D).

### Paired, query-clustered

| comparison | metric | mean | 95 % | discordant | MDE | verdict |
|---|---|---|---|---|---|---|
| A − B | top-1 | +0.188 | [0.000, 0.375] | 3/16 | 0.212 | **not distinguishable** |
| A − B | MRR | +0.104 | [−0.011, 0.240] | 13/16 | 0.442 | **not distinguishable** |
| A − D | top-1 | 0.000 | [0.000, 0.000] | 0/16 | 0.000 | identical |
| A − D | MRR | 0.000 | [0.000, 0.000] | 0/16 | 0.000 | identical |

**The read cannot separate A from B.** A is ahead on top-1 by 0.188 and on MRR by 0.104, but only
three queries change their top-1 answer, and three out of sixteen is smaller than the effect this
sample can detect (MDE 0.212). The direction is consistent with the M45 read (A ahead 6/7) and with
every other measurement in this report — the dense layer as it ships costs something — but **it is not
established by this read, and it is not being reported as established**.

### The fix is score-moving and rank-neutral

D and A agree on the top-1 answer for all 16 queries and have the identical MRR/AUC, yet the scores
are *not* the same: |A − D| averages 6.9e-4 (max 1.8e-3) over 208 cells, and no cell changed order.
The dense evidence enters the seed matrix, perturbs it slightly, and every ranking survives intact.
That is exactly what the 13-cell harness predicted (Δ margin 0.0000) — and it is the honest summary
of the fix: it removes a mechanism that was measurably wrong, and it buys no accuracy that this read
can see.

### k = 1 versus k = 4

| gallery | queries / classes | A top-1 / MRR / AUC | B | D |
|---|---|---|---|---|
| **k = 1** (this read, `a6_read.py`) | 16 / 8 | 0.375 / 0.497 / 0.688 | 0.188 / 0.393 / 0.677 | 0.375 / 0.497 / 0.688 |
| k = 4 (committed read, `a5_galleries.py`, 7 complete queries) | 7 / 2 | 1.00 / 1.000 / 1.000 | 1.00 / 1.000 / 1.000 | — |
| k = 4 (all 8 queries in the file, incl. the partly scored `car/3`) | 8 / 2 | 0.875 / 0.917 / 0.938 | same | — |

**The k=4 gallery is a saturated measurement**: with two or more stored views every arm recognises
every query, so it cannot order the arms no matter how many queries are run. The single-view gallery
is where the dense layer costs something visible — and even there the sample is too small to call it.

### Coverage, and whether B − A depends on it

Dense coverage is uniformly high and therefore **has no contrast to test**: per query it runs 0.82-0.94
(mean 0.90), 16 of 16 queries above 0.82, dense mass 2,000-2,900 per cell. Splitting at the median
gives 8 + 8 and a top-1 difference of +0.125 (high coverage) versus +0.250 (low coverage) — both
inside the noise of a 3-query effect. **CANNOT TELL** whether the dense penalty grows with coverage:
this pool has no low-coverage side to compare against.

---

## The short version

**Confirmed.** The decomposition is exact (13/13 cells, `<1e-12`). The dense content credit is a
selection artefact inside its own matched groups (+15.0 on the true pair against +40.1 on the wrong
ones, 13/13 cells). The dense rate is anti-predictive on the true pair (dense-only AUC 0.167). The
forward/reverse choice *is* made on a score that includes dense credit (`joint_mcs.py:1221`) — a real
leak, inert on 13/13 cells. `mapped: 0` was a stale field in this harness's own reader, now fixed.

**Refuted.** "Ownership carries the dense credit" (proximity is 57-92 % of it). "One dense node per
place" (822 dense nodes on 189 places, 4.4 each, 4,292 proximity relations). "The dense layer is
redundant" (dense content alone: AUC 0.639, top-1 0.100 — a real, weak, non-redundant cue). "The
dense layer cannot reach the alignment" (it cannot reach the search; it does reach the direction
choice and therefore the mapping, `joint_mcs.py` 1221 + 1049-1056).

**Unproven.** That any of this changes the match. On 16 queries over 8 classes the sparse arm is
ahead of the shipped dense arm by 0.188 top-1 / 0.104 MRR, with 3 discordant queries — below the
sample's own minimum detectable effect (0.212). A-vs-D is *exactly* identical in ranking on all 208
cells, with scores moved by 6.9e-4 on average.

**What changed in the repo.** `matching/joint_mcs.py` gained a dense place-to-place evidence term in
the seed matrix, gated by `PLACEMENT_DENSE_IN_MATCH` (default off) with `PLACEMENT_DENSE_MATCH_ALPHA`
= 0.5; `parameters/_text.py` documents both; `Topology/m45_read.py` reports the real `mapped` count
and can score the third arm; the bundle was re-frozen (`c671c29f52a9bf61`) with **the five pinned
sparse scores bit-identical** and the dense-arm pins reproduced to the last bit (`0.29104833154196486`
/ `0.27461739149009057` / `0.3090679718348284` / `0.24339316679106188` / `0.26159338629113599`).

**What is still unmeasured.** Top-1 at k=1 with enough queries to resolve a 0.1-0.2 effect (the MDE
here is 0.212; two to three times this sample would be needed); the dense penalty's dependence on
coverage, which needs a pool with a genuine low-coverage side; and whether the direction-choice leak
can be made to fire at all — 13 cells and 208 cells both show zero material effect from it.

