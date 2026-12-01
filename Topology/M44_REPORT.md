# M44 — dense rides on the anchors, throughput, one read

The owner's spec: a node wherever visual content differs, each node holding the content it covers,
edges carrying where each feature sits relative to the others in the source node's own frame; the
sparse places are the repeatable anchors, and the dense nodes are carried by the place they attach
to — **dense is part of the design, never an ablation**.

This mission did five things: it re-checked the L\* arm's arithmetic (step 0), it made the dense
correspondence *anchored* and measured what that does (step 1), it fixed the dense layer's mass so a
relation is charged only if both ends could be paired (step 2), it put scale-free metrics under the
read (step 3), and it measured where a pair's 16 seconds go and cut what could be cut
answer-preservingly (step 4). Step 5 is the read, and it is **partial**: the projection does not fit
in the 12-hour budget on this host, and the exact cells completed are stated below.

---

## Step 0 — the L\* arm's gains and losses, recomputed

Both numbers in the M39 report are right and they count different things; the report was wrong in a
third way. Recomputed from the committed rows (`Topology/m39b_read_cells.jsonl`, ranks per query):

| query | A | D | movement |
|---|---|---|---|
| apple/10 | 1 | 1 | — |
| apple/2 | 2 | 2 | — |
| apple/4 | 1 | 1 | — |
| apple/5 | 2 | 8 | rank loss |
| apple/8 | 2 | 4 | rank loss |
| car/10 | 1 | 1 | — |
| car/2 | 3 | 5 | rank loss |
| car/3 | 3 | 1 | **rank gain, and a top-1 gain** |
| car/4 | 2 | 1 | **rank gain, and a top-1 gain** |
| car/9 | 4 | 5 | rank loss |

* **Rank-level: 2 gains, 4 losses** — the report listed three losses and missed `car/9` (4 → 5).
* **Top-1: 2 gained, 0 lost**, so 3/10 → 5/10. No query that arm A had first was lost by arm D.

So "2 gains and 3 losses" was an incomplete rank count and "3/10 → 5/10" is the top-1 count; they
are not in conflict, but the report implied the losses offset the top-1 gains, which they do not
(the losses are deeper ranks, not top-1). The report's sentence is corrected in place.

---

## Step 1 — anchored dense matching

### First, is the owner's reading of the code true?

The brief says the pairing is "by content alone over the whole view (`match_dense_one_to_one`,
`placement_join.py:707-762`)". **It is not, and has not been since M39.** The candidates are already
restricted to *matched place pairs*: `match_dense_content_one_to_one` walks `by_place_a` and asks
`mapping.get(p)` for each place (`matching/placement_join.py:896-912`), so a dense node can only be
paired with a dense node of its anchor's partner place. What is wrong is narrower and worse: the
partner place **owns a dense node for only about one place in four**, so the correspondence is empty
for most anchors even when the anchors matched perfectly. That is the actual cause of "348 paired of
~1,400", not a global content search — and the fix is the one the brief names anyway: let the node
reach its anchor's partner **and that partner's immediate neighbours**.

`Topology/m44_anchor_audit.py` (read-only) measures three rules on one same-object pair and three
different-object pairs; relations are the `DENSE_IN_PLACE` + `DENSE_PROXIMITY` relations of A that
have a dense end (5,706 of them on every pair, because A is the same image), "both ends" means both
endpoints got a partner, "preserved" means B really holds the relation under the mapped ids (or, for
`DENSE_PROXIMITY`, that the geometry it is read from exists).

| pair | rule | paired | relations | both ends | preserved | rate |
|---|---|---|---|---|---|---|
| same-object | base (partner only) | 281 | 5,706 | 635 | 635 | 0.111 |
| same-object | **ring (partner + neighbours)** | **595** | 5,706 | 1,817 | 1,320 | **0.231** |
| same-object | gated (ring + half-bin admission) | 13 | 5,706 | 18 | 6 | 0.001 |
| same-class | base | 334 | 5,706 | 784 | 784 | 0.137 |
| same-class | **ring** | **628** | 5,706 | 1,808 | 1,280 | **0.224** |
| same-class | gated | 9 | 5,706 | 9 | 1 | 0.000 |
| cross-class (cup) | base | 388 | 5,706 | 961 | 961 | 0.168 |
| cross-class (cup) | **ring** | **955** | 5,706 | 3,398 | 2,631 | **0.461** |
| cross-class (cup) | gated | 2 | 5,706 | 2 | 0 | 0.000 |
| cross-class (car) | base | 403 | 5,706 | 986 | 986 | 0.173 |
| cross-class (car) | **ring** | **838** | 5,706 | 2,817 | 2,121 | **0.372** |
| cross-class (car) | gated | 5 | 5,706 | 9 | 6 | 0.001 |

**Is the same-object rate clearly higher than the different-object rate? No.** 0.231 against 0.461
and 0.372: the same-object pair preserves *fewer* of its relations, in relative terms, than either
cross-class pair. The code-level cause has two parts and both are measured:

1. **"Preserved" is not a test of the correspondence.** `DENSE_PROXIMITY` is credited from the
   *geometry of the two images' own positions* (`dense_wiring_credit`, the `dense_geom_vector`
   branch), not from an edge B stores, so it is preserved the moment both endpoints are paired.
   Of the 1,320 preserved relations on the same-object pair, **1,222 are proximity** and only 98 are
   `DENSE_IN_PLACE`. The rate is therefore a count of *how many nodes got paired*, wearing the name
   of a correctness measure.
2. **The number of nodes that get paired tracks how many dense nodes the partner view has, not
   whether it is the same object.** One-to-one pairing over a candidate set can only propose
   `min(|A's|, |B's|)` pairs, and a view with more dense nodes offers more near-duplicate content
   for every anchor. The cross-class views here hold 2,069 (cup) and 1,628 (car) dense nodes against
   the same-object view's 1,118 — the apple view paired 621 nodes against itself and 968 against the
   cup. Content is class-agnostic (a patch of apple skin and a patch of cup wall are both a patch),
   so "more content to choose from" is read as "more agreement".

The gated rule is recorded because it is the obvious reading of "its position compared in the
anchor's own frame": a half-bin admission test in the anchor frame admits **13 of 1,398** candidate
pairings. It is unusable, and that is the same measurement M39 made; the position survives as the
tie-break and as the reported `n_inside_limit` count.

### What was built

`matching/placement_join.py`:

* `place_ring(graph)` — one-ring adjacency over the place nodes.
* `place_frames(graph)` / `in_anchor_frame(frame, xy)` — a place's own frame, and a point's bearing
  and distance in it.
* `match_dense_anchor_one_to_one(mapping, a, b)` — the anchored correspondence: candidates are the
  dense nodes of the anchor's partner place **and of that partner's immediate neighbours**, content
  chooses, the position gap (in the anchor's frame) breaks ties, one-to-one, and the position count
  is reported, never used to admit.
* `PLACEMENT_DENSE_CORRESPONDENCE = "anchor"` is now the **default** correspondence.

Five unit tests pin the rule (`tests/test_m44_anchor.py`): the partner-only rule pairs nothing when
the partner owns no dense node (the defect, in one test), an unmatched anchor pairs nothing, the
assignment is one-to-one and content chooses, the position is measured in the anchor's frame (and a
quarter turn is outside the half bin), and the mass rule below.

---

## Step 2 — charging, coverage, and the ordering

### Coverage, as its own number

`dense_wiring_credit` now reports `coverage = {a, b, mean, n_anchor_matched_a/b}`: the share of each
side's dense nodes whose anchor place was matched by the sparse alignment. It is the ceiling on every
number under it, and it was previously only inferable from `n_unmapped`.

### The mass was inverting the ordering

The dense mass was the count of **every** dense relation on both sides, including the 6,929 of
11,686 on the pinned same-object pair whose endpoints the correspondence never reached. That makes the
denominator a function of how much *texture* two views contain — and two views of the same object
contain the most:

| pair | label | dense relations (mass_all) |
|---|---|---|
| apple1 035-045 × apple1 022-000 | same object | 11,686 |
| apple1 035-045 × apple2 035-045 | same class | 10,326 |
| apple1 035-045 × cup1 035-045 | cross class | 14,355 |
| apple1 035-045 × car1 035-045 | cross class | 12,126 |

With the shipped mass the joined score of the same-object pair is **0.1684**, *below* the same-class
pair's **0.1743** — the dense layer inverted the ordering the design needs, with its own denominator.
`PLACEMENT_DENSE_CHARGE_PAIRED` (now **on**) charges a relation only if **both of its endpoints could
be paired**, and reports the population as `mass_all` beside it, so the shrinkage is visible.

### The five pinned pairs

`Topology/m44_pins.py`, the shipped entry point, `weight = 0.5`. Coverage is the mean of the two
sides; paired/charged/mass are for the arm named.

| pair | label | sparse (pinned) | content | anchor | **anchor + paired mass** |
|---|---|---|---|---|---|
| apple1 035-045 × apple1 022-000 | same object | 0.33252895308080127 | 0.16843528893777118 | 0.19200354051592555 | **0.29104833154196486** |
| apple1 035-045 × apple2 035-045 | same class | 0.30850684850618254 | 0.17426374223009727 | 0.19889876915170737 | **0.27461739149009057** |
| cup1 035-045 × cup2 035-045 | same class | 0.4128211280156726 | 0.2176205124146226 | 0.24463975294012721 | **0.3090679718348284** |
| apple1 035-045 × cup1 035-045 | cross class | 0.2897981629342159 | 0.13635601840254036 | 0.1690080489838151 | **0.24339316679106188** |
| apple1 035-045 × car1 035-045 | cross class | 0.29666107423659804 | 0.15534209948101613 | 0.18786347666726363 | **0.261593386291136** |

| arm | coverage | paired (same-object) | charged | mass | mass_all |
|---|---|---|---|---|---|
| content | 0.931 | 338 | 738 | 11,686 | 11,686 |
| anchor | 0.932 | 621 | 1,236 | 11,686 | 11,686 |
| anchor + paired mass | 0.931 | 562 | 1,112 | **2,957** | 11,686 |

**Ordering, query `apple1-035-045` (same object > same class > cross class):**

| arm | same object | same class | cross class (max) | |
|---|---|---|---|---|
| sparse | 0.332529 | 0.308507 | 0.296661 | HOLDS |
| content (M39 shipped) | 0.168435 | 0.174264 | 0.155342 | **BROKEN** |
| anchor | 0.192004 | 0.198899 | 0.187863 | **BROKEN** |
| **anchor + paired mass** | **0.291048** | **0.274617** | **0.261593** | **HOLDS** |

The sparse pins are reproduced bit for bit (the three dense flags off), which is the control that the
harness is the shipped call. The pinned *sparse* numbers are unchanged by everything in this mission;
the *joined* numbers move, and every movement is in the table above.

### The bundle, re-frozen — and a hole in the digest

Re-frozen: `code_digest = **a442c88a02f849d9**` (M39: `b116a9d1e732c63d`).

The hole: `matching/placement_bundle.py`'s `CODE_MODULES` — "every module whose bytes can move a
shipped score" — did **not contain `matching/placement_join.py`, `matching/joint_mcs.py` or
`matching/alignment.py`**. The dense layer's credit, its correspondence and its mass all live in the
first, the door that hands it the joined graphs is in the second, and the alignment it rides on is
the third. Measured: the joined score of the pinned same-object pair moved 0.1684 → 0.2910 **with the
digest unchanged**, i.e. the record would have claimed "this tree" for a tree it had not read. All
three are in `CODE_MODULES` now, and the digest above covers them.

---

## Step 3 — scale-free metrics

`Topology/m44_metrics.py`, on the 400 committed M39 rows (pool 10, k = 1, chance 0.10). Rank, top-1,
top-5, MRR, AUC (every same-object score against every different-object score of that query) and
gap/spread (a d-prime: the same-object score above the different-object mean, in different-object
standard deviations). The AUC interval is an object-clustered bootstrap (10,000 resamples, seed
20261118).

| arm | n | top-1 | top-5 | MRR | AUC | AUC 95 % CI | gap | spread | d' |
|---|---|---|---|---|---|---|---|---|---|
| A sparse | 10 | 0.30 | 1.00 | 0.592 | **0.878** | [0.811, 0.944] | 0.0299 | 0.0194 | 1.59 |
| B + dense | 10 | 0.30 | 0.90 | 0.503 | 0.778 | [0.667, 0.889] | 0.0155 | 0.0128 | 1.37 |
| C + graded populations | 10 | 0.30 | 1.00 | 0.502 | 0.778 | [0.667, 0.889] | 0.0165 | 0.0130 | 1.37 |
| D + L\* grey | 10 | 0.50 | 0.90 | 0.628 | 0.789 | [0.622, 0.944] | 0.0143 | 0.0113 | 1.49 |

Paired, object-clustered: **A − B AUC = +0.100, CI [0.033, 0.189]** and **A − B MRR = +0.088,
CI [0.025, 0.163]** — the M39 dense layer *hurt* both, and top-1 was identical because 0 of 10
queries changed rank. The raw gap and the d-prime tell the same story as the AUC here, so on this
data "the gap halved" was not only a scale artefact: the separation halved with it.

These rows predate this mission (they are the M39 arm), so they say what the M39 dense layer did, not
what the anchored one does; the read in step 5 is what measures that.

---

## Step 4 — throughput

### Where the 16 seconds go

`Topology/m44_profile.py`, both view-graphs already built (warm), pinned same-object pair:

| stage | seconds |
|---|---|
| cells (cached) | 0.00 |
| `places_only` | 0.00 |
| **`joint_mcs`** (sparse alignment + credit + wiring) | **11.71** |
| `dense_wiring_credit` alone, re-run with the mapping | 1.01 |

Under `cProfile` (≈3.5× overhead), cumulative: `global_consistency_alignment` 26.6 s of 41.1
(**two** `_directional_joint_mcs` passes), `_swap_pass` 14.6, `_relational_agreement` 13.6,
`_sig_similarity` 12.6 over 200,574 calls, `population_similarity` 7.9 over 89,679. The dense layer
is **1.0 s of a 12 s pair**; the sparse alignment is the other 11.

### What was cut, and what could not be

* **Fixed (answer-preserving):** the anchor matcher recomputed `in_anchor_frame` (two `atan2` and
  two `hypot`) for every (node, candidate) pair; now once per node. Measured 11.80 → 11.71 s a pair
  (1 %) — the trig was not the cost, the kernel is. Kept because it is strictly less work.
* **Tried and rejected:** the content-keyed signature cache (`MATCH_SIG_SIM_CACHE`). It is
  bit-identical (0.29138832122019437 either way) and **no faster** (16.5 s → 16.5 s, 59 % hit rate):
  the cache lookup costs what the Gaussian costs. Left dark.
* **Not cut:** the two alignment passes. Dropping the reverse pass would nearly halve a pair and
  move every score — a speed change may not move a score.
* **Parallelism (`4b`):** 8 warm pairs, arm A: **20.0 s/pair serial, 10.5 s/pair with two worker
  processes (1.89×)**. Two cores is what this host has.

### The two-stage cut (`4a`), and recall

The shortlist is a cheap image descriptor (8-bin per-channel colour histogram, 8-bin luminance, two
gradient energies; 66 numbers per view, ~2 ms) scored by cosine; the top K objects per query are
fully scored, every arm on the **same** shortlist so the cut cannot be confounded with the arm.
Measured on all 40 objects × 4 stored views (`python3 Topology/m44_read.py --recall`):

| K | 1 | 4 | **8** | **12** | 16 |
|---|---|---|---|---|---|
| recall@K | 0.775 | 0.925 | **0.950** | **1.000** | 1.000 |

Recall@8 is 0.95, not 1.0, so by the rule fixed before the read the cut is **widened to 12**, where
it is 1.000.

### The projection

Full pairs per arm = |pool| × K × k. At the measured **10.5 s/pair** (two workers):

| pool | K | k | pairs/arm | hours/arm | hours for A, B, C |
|---|---|---|---|---|---|
| 40 | 12 | 4 | 1,920 | 5.6 | **16.8** |
| 40 | 8 | 4 | 1,280 | 3.7 | 11.2 (recall 0.95 — not allowed by the rule) |
| 80 | 12 | 4 | 3,840 | 11.2 | 33.6 |

**The 40-object, k = 4, K = 12 read of three arms does not fit in 12 hours on this host** (16.8 h
projected, before the one-time graph builds). It is also slower in practice: the measured cells
average 16 s of build and 20–28 s of match each under three concurrent processes on two cores, i.e.
~15 s/cell wall — so the projection above is optimistic by roughly a factor of 1.5.

---

## Step 5 — the read (partial)

Configuration, fixed before the run: pool 40 (`m43_eval.all_keys()`), k = 4 (`placement_views.ladder`),
query view `090-022`, shortlist K = 12 (recall 1.000), arms A (sparse), B (anchored dense) and C
(B + graded populations), nohup, no tests running, graph cache on disk (`.cache/graphcache`), rows
appended and flushed to `.cache/m44_read/cells.jsonl`, resumable.

Arms run as separate query-first processes so that a cut leaves the arms balanced (arm-first would
have left A complete and B/C empty, and the arms would not be comparable).

### What completed

**Seventeen cells. Zero completed queries, so there is no row for any arm in the table and no paired
comparison.** Exactly which cells completed (`.cache/m44_read/cells.jsonl`):

| arm | query | cells | of 48 planned for that query |
|---|---|---|---|
| A sparse | apple/10 | 15 | 48 |
| B anchored dense | apple/10 | 1 | 48 |
| C B + graded populations | apple/10 | 1 | 48 |

The rows that finished are `apple/10` against `pear/4` (all four stored views) and `tomato/1`
(three of four) for arm A, plus one `cow/4` cell each for arms B and C. No query is complete for any
arm, so `m44_read --analyse` prints an empty table rather than a number computed on a partial set —
the completeness rule in `m44_metrics.per_query` refuses a query whose planned cells are missing,
because the best score of an incomplete query is an artefact of which cells happened to run.

### Why it stopped, in the units the run itself printed

The 17 cells took 886 s of wall clock — **52 s a cell**, against the 10.5 s/pair the two-worker
benchmark measured. Two causes, both visible in the rows:

* **the graph builds are cold.** Mean `build_s` 22.7 s (worst 56.7 s): the read is the first thing to
  ask for these images under these switches, so it pays the full front-end cost per view, and the
  arms do not share cells because the switch digest differs. With 40 objects × 5 views and three
  arms that is ~600 builds before the first pair is even scored.
* **three processes on two cores contend.** Mean `match_s` 29.5 s against 12 s measured alone. Arms
  were run as three query-first processes so that a cut would leave them balanced; on two cores that
  is 1.5 processes per core.

At the measured 52 s/cell the 40-object read is 5,760 cells ≈ **83 hours**, i.e. seven times the
budget, and the "optimistic" 16.8 h projection above is off by ~5× because it assumed warm cells and
two processes that fit the machine. **The single next thing to build is not a metric; it is the
throughput**: the sparse alignment is ~90 % of a pair and nothing in this mission reduced it.

What the partial run *did* establish, and what can be trusted:

* the read harness works end to end: shortlist by a cheap descriptor, full matcher on the kept
  objects, graph cache on disk, rows appended and flushed, resume skipping what is present, arms on
  one shortlist, and an analysis that refuses incomplete queries;
* the shortlist's recall is measured, not assumed: 0.95 at K = 8, 1.000 at K = 12;
* the parallelism is real but bounded by the core count: 1.89× on two cores;
* the anchored arm's coverage on a real corpus pair is 0.91 with 484 paired dense nodes
  (`apple/10` × `cow/4`), consistent with the pinned pairs' 0.63–0.98.

---

## The read's one paragraph

No arm wins, because no arm has a completed query: the read did not finish, and the reason is
throughput, not science. On the five pinned pairs the **anchored dense layer with the pairability
mass is the only joined arm that preserves the design's ordering** (0.2910 > 0.2746 > 0.2616 against
sparse's 0.3325 > 0.3085 > 0.2967), where the M39 dense layer inverts it (0.1684 < 0.1743). That is a
five-pair result with no interval on it. The single next thing to build is **not** a metric and not
another arm: it is the 11 seconds of sparse alignment inside a 12-second pair. Until that falls,
every read on this host is a project rather than an afternoon, and the 40-object, k = 4, K = 12 read
of three arms projects to 16.8 hours at best and 83 hours at the measured cell cost.

## What was missing, what changed, what was added

**Missing (found by this mission):**

1. `matching/placement_bundle.py`'s `CODE_MODULES` did not contain `placement_join.py`,
   `joint_mcs.py` or `alignment.py`, so the frozen digest did not cover the module that holds the
   dense layer's entire credit. Measured: the joined score moved 0.1684 → 0.2910 with the digest
   unchanged. Fixed; digest `a442c88a02f849d9`.
2. The dense mass charged every dense relation on both sides, so the same-object pair — the pair
   with the most texture — paid the most and scored the lowest. Fixed (`mass` = paired subset,
   `mass_all` reported beside it).
3. A dense node whose anchor was matched could not reach a partner that a *neighbour* place owns,
   which is where the content of one place usually lives. Fixed (`match_dense_anchor_one_to_one`).
4. `m39b_read.analyse`'s MDE was `sqrt(n)` too large (`sqrt(disc/n)` instead of `sqrt(p/n)`), which
   made the L\* arm look four times less resolvable than it is (0.88 against 0.277). Fixed in both
   readers; the M39 table is corrected in place.
5. The M39 report's L\* account of gains and losses was incomplete (three rank losses listed, four
   measured) and read as though the losses cancelled the two top-1 gains. Corrected.

**Changed:** the declared dense correspondence is now `anchor`; `PLACEMENT_DENSE_CHARGE_PAIRED`
defaults to on; `dense_wiring_credit` reports `coverage`, `mass_paired`, `mass_all` and `mass_rule`;
`analyse`/`per_query` accept a read with a shortlist and refuse unfinished queries. Every joined
score on the five pinned pairs moved, and the movement is tabulated in step 2. The pinned **sparse**
numbers did not move, which is the control.

**Added:** `Topology/m44_anchor_audit.py` (three pairing rules, preservation table),
`Topology/m44_pins.py` (the five pinned pairs, three correspondences), `Topology/m44_metrics.py`
(scale-free metrics, object-clustered bootstrap, the discordance MDE), `Topology/m44_read.py` (the
read: measured shortlist, parallel, resumable, refuse-incomplete analysis),
`Topology/m44_profile.py` (where a pair's seconds go), `tests/test_m44_anchor.py`,
`tests/test_m44_read.py`.

**Tests:** the full suite at the M44 tree ran **436 passed, 14 skipped, 4 subtests passed** with one
failure (`test_m39b_fixes` demanding the correspondence be `content`/`geometry`), which is now fixed
and re-run green with its module. The dense modules (`test_m38_views`, `test_m39_dense`,
`test_m43_once`, `test_m43_gate`, `test_m43_prune`, `test_m43_sparse`, `test_m40_content_match`) all
pass with the new defaults; the two mass assertions that pinned "mass = every dense relation" now pin
"`mass_all` = every dense relation, `mass` = the paired subset".

## What is still unmeasured

1. **The anchored dense layer on a retrieval read.** Steps 1–2 measure it on five pinned pairs; the
   read that would put it on 40 objects with four stored views did not finish (see step 5).
2. **Whether the anchored correspondence generalises beyond two classes.** The audit uses apple, cup
   and car; cow, dog, horse, pear and tomato are untouched here.
3. **The preservation rate as a correctness measure.** This mission shows it is a pairing-coverage
   measure (proximity relations count as preserved by geometry). Nothing in the tree measures
   whether a given dense pair is the *right* pair, because no view-to-view ground-truth
   correspondence exists; the score ordering is the only correctness signal available, and it is
   indirect.
4. **Why the alignment costs 11 s.** It is 90 % of a pair and it was not reduced: the two passes, the
   swap search and the 200k kernel calls are all still there.
