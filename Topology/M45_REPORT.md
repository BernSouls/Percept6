# M45 — one alignment per pair, one payload per image, and the read

*Branch `arena/c316ca3a-percept6`, from `0571b0b` (M44).*

The mission was to make a pair fast **without moving a single score**, then read once.
What follows is what the code said, what the clock said, and what the read produced.

---

## 1. Can A and B share one alignment? Yes — and here is where that is decided

The dense layer cannot reach the sparse alignment. The receipts, in the order the data flows:

| where | what it says |
|---|---|
| `matching/placement_frontend.py:332-333` | `pair_score` scores `places_only(...)` on **both** sides |
| `matching/placement_join.py:481-483` | `places_only` returns `subgraph.pre_join` — the graph as it was **before** the join |
| `matching/joint_mcs.py` (`na, nb = sorted(a.nodes), sorted(b.nodes)`) | the aligner's domain is the places-only node list |
| `matching/joint_mcs.py:616-627` | the candidate mask is built from `sigs_a`/`sigs_b` only |
| `matching/joint_mcs.py:644` → `:779-800` | `dense_wiring` is **first read after** `global_consistency_alignment` returns |

So the alignment is a pure function of (the two places-only views, their signature maps, the
`MATCH_`/`PARTIAL_`/`EDGE_MATCH` values). Arm A asks for it with `dense_wiring=None` and arm B with
the wiring; both get the same `Alignment`.

**Arm C is not shared.** `PLACEMENT_GRADED_POPULATIONS` changes the node signatures, so C's
alignment is a different question and keeps its own.

### It is now one alignment per pair, and the numbers do not move

`MATCH_ALIGN_MEMO` (`parameters/_text.py`, **default True**) keeps the last 64 alignments per
process, keyed by the two graph objects, a digest of every parameter the aligner can read, and the
shape of the request. A second arm gets **the same `Alignment` object**, not a second search.

* The five pins reproduce **bit for bit** with the memo on (`Topology/m44_pins.py`, all four arms):
  sparse `0.33252895308080127 / 0.30850684850618254 / 0.41282112801567261 / 0.2897981629342159 /
  0.29666107423659804`, anchor+paired `0.29104833154196486 / 0.27461739149009057 /
  0.3090679718348284 / 0.24339316679106188 / 0.261593386291136` — the M44 values, unchanged.
* On a real read cell (`apple/10 × cow/4`, view `000-000`), the three arms scored as **separate
  tasks** (M44's way, three sets of graphs, three alignments) and as **one shared cell** (M45's way):

  | arm | separate run | shared cell |
  |---|---|---|
  | A | `0.27670589416943264` (54.7 s) | `0.27670589416943264` (23.9 s) |
  | B | `0.25388430105249804` (28.6 s) | `0.25388430105249804` (1.8 s) |
  | C | `0.25109479731615003` (59.0 s) | `0.25109479731615003` (28.3 s) |
  | **cell** | **142 s** | **61 s** |

  Identical floats, 2.3× less time.

---

## 2. What a pair actually costs, and what changed

The M44 figure of 12.20 s/pair was **cache-warm**: the same two graphs scored twice in one process.
A pair as a read meets it costs **25.0 s**, and the breakdown (measured today, `Topology/m45_pins.py`)
is:

| stage | s | note |
|---|---|---|
| `global_consistency_alignment`, forward pass | 11.4 | `_directional_joint_mcs` |
| `global_consistency_alignment`, reverse pass | 11.4 | |
| the two credit passes (edge and dense) | 2.2 | |
| the two placement payloads (`Side`) | 0.2 | **from disk**, see below |

Inside **one** directional pass (real time, not profiler-inflated):

| stage | s | calls |
|---|---|---|
| `placement_matcher.rescore_rows` (the credited scorer on the seed) | 3.15 | 1 |
| `_assign` (`alignment.py`) | 2.29 | 2 |
| `_relational_agreement` | 1.74 | 220,562 |
| `_max_weight_bipartite_matching` | 0.30 | 2 |
| the rest (mask, seed, rounds, objective, fixed point) | ~4.2 | |

The profile (≈3× inflated) says where the rest of the weight is: `slots_for_candidate` 266,037
calls, `_sig_similarity` 223,466, `population_similarity_measured` 194,187,
`axis_similarity_measured` 780,906, `_centered_form` 2,831,593, and 19.9 M `dict.get` — i.e. the
money is in **the node-similarity of ~150 k candidate pairs**, computed once per pass, plus the
placement rescoring of the same pairs, plus the relational refinement over them.

### What changed, and what did not move

1. **One alignment per pair** (`MATCH_ALIGN_MEMO`). A/B pay the search once; the second arm costs
   1.8 s instead of 25 s.
2. **The placement payload on disk** (`matching/placement_side_cache.py`,
   `PLACEMENT_SIDE_DISK_CACHE`, default True). A `Side` costs ~8-10 s to build and was memoised in
   the process only, so every worker of every run re-paid it for every image. It is a pure function
   of (graph, pixels, switches) and is now cached under the graph's own key
   (`placement_cache.key_for`: pixels + front-end switch digest + source digest) plus the frozen
   bundle, in `.cache/sidecache`. A pair drops from 25.2 s to 25.0 s of *scoring* — the payload is
  0.2 s instead of ~20 s.

**Neither can move a score**: one is the same object, the other is the same object restored from
disk. Both are proved by the five pins above (bit for bit) and by the read cell above.

### The target was not met, and this is why

The aim was ≤4 s/pair. It stands at **25.0 s cold / 1.8 s for an additional arm**. Getting to 4 s
would need the node-similarity of the candidate pairs (about 6 s per pass, at 150 k pairs of two
~1,500-node graphs), the placement rescoring of the same candidates (3.2 s) and the relational
refinement (1.7 s + the assignment) all cut by a factor of four at once. Nothing in that list is
repeated work: `node_sim` is already an `lru_cache` inside the pass, `_sig_similarity` is already
memoised at the module level, and the candidate mask is the same in both directions but is only
1.9 s of the pass. **A 4× cut is a redesign of the refinement, not a memo**, and this mission forbade
design changes. `Topology/m45_pins.py --profile` reproduces every number in this section.

---

## 3. Building once ahead of the read

The read's cell re-uses three caches, all persistent, and builds nothing twice across processes:

| cache | what it holds | measured cost when warm |
|---|---|---|
| `.cache/graphcache` (existing, `placement_cache`) | the graph of an image under its switch digest | **2-3 s** per image (M44 measured 22.7 s cold) |
| `.cache/sidecache` (new) | the placement `Side` | **0.2 s** per pair (was ~10 s per image) |
| the worker's cell LRU (`CELL_CACHE_MAX = 24`) | the built cells of the query in flight | 0 s |

The prebuild stage was folded into the read rather than run as a separate pass: the read is
query-first and the query's own graph is built once and then hit 48 times, and a stored view is hit
again in every later shortlist that contains it. Measured build cost inside a cell: **~29 s of the
85 s** a worker spends on a cell, falling as the caches warm.

---

## 4. Both cores, one arm-set per cell

* A **task is a cell** (query, stored object, stored view) and returns all three arms, so a cut can
  never leave one arm ahead of another (M44 stopped at A 15 / B 1 / C 1).
* Two worker processes, `ProcessPoolExecutor`, `chunksize=1`.
* Rows are appended and flushed as each cell finishes, one JSON object per arm; the run resumes by
  skipping cells already in the file.
* Measured (steady state, 2 workers): **~85 s of work per cell, 31-40 s of wall clock per cell**
  (the log's running mean settles at 38-40 s; the first cells of the run are 70 s because every
  cache is cold). Two workers on two cores is the ceiling: the work is pure Python and CPU-bound.
* Memory is the binding constraint, not CPU: the sandbox has **3.9 GB, no swap**, and the workers
  reached 1.4 GB each (cell LRU + `_ALIGN_MEMO` + `_SIDE_CACHE` + the process-level scalar caches).
  Free memory fell to 134 MB and the rate with it. The caps that fit: `CELL_CACHE_MAX = 24`,
  `_ALIGN_MEMO_MAX = 12`, `_SIDE_CACHE_MAX = 96` (the payloads live on disk, so a small in-process
  cache costs almost nothing).

---

## 5. The read, as far as it ran

**Stopped at 371 of 2,080 cells.** Seven queries are whole (`apple/10`, `apple/2`, `apple/4`,
`apple/5`, `apple/8`, `car/10`, `car/2` — 52 cells each: the twelve shortlisted objects × four views,
plus the four truth cells); `car/3` has 7 of its 52 and is not counted. Pool 40, k = 4 stored views,
query view `090-022`, shortlist K = 12 (recall@12 = 1.000), chance 0.025. **n = 7 queries, 2 classes
(apple, car).**

| arm | n | top1 | top5 | MRR | AUC | AUC 95% | gap | d′ |
|---|---|---|---|---|---|---|---|---|
| A (sparse) | 7 | 1.00 | 1.00 | 1.000 | 1.000 | [1.000, 1.000] | 0.0739 | 3.33 |
| B (anchored dense) | 7 | 1.00 | 1.00 | 1.000 | 1.000 | [1.000, 1.000] | 0.0446 | 3.16 |
| C (B + graded populations) | 7 | 1.00 | 1.00 | 1.000 | 1.000 | [1.000, 1.000] | 0.0474 | 3.23 |

Paired, object-clustered bootstrap (10,000 resamples, seed 20261118): **B − A and C − B are exactly
0.000 on top-1, MRR and AUC, with 0 of 7 queries discordant**, so `MDE = 1.96·√0/7 = 0` and the read
resolves nothing about the arms' ranking.

### It is saturated, and that is the result

Every arm put the true object first on **every** query, and beat every one of the twelve distractors
on **every** query (AUC 1.000). A ranking metric that is at ceiling cannot separate the arms; what is
left is the **separation margin** (`same − mean different`), and there the order is stable:

| | apple/10 | apple/2 | apple/4 | apple/5 | apple/8 | car/10 | car/2 | mean |
|---|---|---|---|---|---|---|---|---|
| gap A | 0.0829 | 0.0592 | 0.1167 | 0.0368 | 0.0831 | 0.0622 | 0.0763 | **0.0739** |
| gap B | 0.0675 | 0.0422 | 0.0432 | 0.0373 | 0.0432 | 0.0361 | 0.0424 | 0.0446 |
| A − B | +0.0154 | +0.0170 | +0.0735 | −0.0005 | +0.0400 | +0.0261 | +0.0339 | **+0.0293** |

The sparse arm separates the truth from its distractors more strongly than the dense arm on **6 of 7
queries** (the seventh is a tie at −0.0005), and C adds nothing over B (A − C positive on 6 of 7,
mean +0.0266). This points the same way as M44's harder setting (A − B AUC +0.100, MRR +0.088 on
pool 10), but it is a margin statement, not a ranking one.

**Coverage (arm B):** 0.835 to 0.917 per query, mean 0.889, i.e. the dense layer paired nine places in
ten. Split at the median coverage (0.904): high-coverage queries (n = 4) A − B = +0.0191, low (n = 3)
+0.0429 — **not interpretable**, each side has fewer than the eight queries the plan requires.

### Two things this run fixed in the harness

1. **The truth was never scored.** `shortlist()` excludes the query (it is a candidate set), so a read
   that scores only the shortlist has no row for the true object and every arm ranks it last by
   construction — the first analysis said MRR 0.077 = 1/13 for all three arms. `plan()` now adds four
   truth cells per query (the query against its own object's stored views, none of which is the view
   it is seen in). M44's read had the same gap; its table came from an earlier run that had scored it.
2. **Cells, not arms, are the unit.** M44 stopped at A 15 / B 1 / C 1. Here a cell carries all three
   arms, so a cut leaves them balanced: 371 cells = 123 rows per arm, exactly.

---

## 5b. The bundle

The digest covers the code that can move a shipped score, and this mission changed two of those files
(`joint_mcs.py`: the alignment memo; `placement_matcher.py`: the payload on disk) and added a third
(`placement_side_cache.py`, now in `CODE_MODULES` — a module that decides *which* payload a run reads
belongs in the tuple). Re-frozen:

    code_digest  a442c88a02f849d9  ->  d63f7e15f33ccb16  ->  e0b1d8bfd7c60fda

the second move is the fix for the one failing test (below); nothing else changed.

**One test failed and the cause was found, not silenced.**
`tests/test_m14_switch_digest::test_every_build_path_switch_keys_the_cache` scans the files on the
graph-build path for parameter reads and requires each to key the graph cache
(`_FRONTEND_SWITCHES`). The first version of the payload cache read
`PLACEMENT_SIDE_DISK_CACHE` inside `placement_matcher.build_side_cached` — a build-path file — so the
test fired. **Declaring the switch there would have been the wrong fix**: it would change
`switch_suffix()`, orphan every cached graph, and make a payload-cache flag rebuild graphs it cannot
affect. The flag is now read in `joint_mcs.joint_mcs` (off the build path) and passed as
`build_side_cached(..., disk=...)`, with the default in `placement_matcher._SIDE_DISK_DEFAULT`.
`tests/test_m14_switch_digest.py` passes; the graph cache still hits (2.97 s for a cached cell).

**Every pinned movement: none.** The five pairs were re-run after the re-freeze and are bit-identical
to M44: sparse `0.33252895308080127 / 0.30850684850618254 / 0.41282112801567261 / 0.2897981629342159 /
0.29666107423659804`, anchor+paired `0.29104833154196486 / 0.27461739149009057 / 0.3090679718348284 /
0.24339316679106188 / 0.261593386291136`, and the ordering (same-object > same-class > cross-class)
holds for sparse and for anchor+paired.

## 6. What is still unmeasured

* The alignment is still 25 s a pair; the read's speed is what step 2 could reach without a design
  change, not what it aimed for.
* Arm C still costs a full separate alignment per cell (its signatures differ); sharing it would
  require proving that the graded populations never reorder the candidates, which they are designed
  to do.
