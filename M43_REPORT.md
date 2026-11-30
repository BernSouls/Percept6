# M43 — the direct matcher: the joined view-graph, the sparse path, the prune, and what was measured

Branch `arena/c316ca3a-percept6`, from `37d18f9`. Every line below is labelled with the item it
answers. **Every number is an M35 statistic plus the population-identity offset (F note)**: the M35
statistic (top-1 within the candidate set, the rank of the true object among all objects, the
normalised margin only inside a scorer arm) applied to THIS mission's population. Nothing here is
a weight sweep and nothing is a bin sweep.

## What changed, in files (diff sizes against `37d18f9`)

| file | added | deleted | what |
|---|---|---|---|
| `matching/alignment.py` | +291 | −49 | the sparse alignment path (1b), the storage-independent solver, the `_undirected_of` hit path (1d) |
| `matching/placement_matcher.py` | +192 | −93 | `rescore_rows` (the candidate storage form of `rescore_matrix`, which is now a wrapper over it) |
| `matching/joint_mcs.py` | +79 | −9 | candidate rows into the aligner, the place-then-dense gate (1c) |
| `matching/placement_frontend.py` | +37 | 0 | `VIEWGRAPH_DROP_CLASSES` (2a) |
| `matching/placement_join.py` | +20 | −6 | one unit of MASS per distinct relation (1f) |
| `parameters/_text.py` | +35 | 0 | `MATCH_ALIGN_SPARSE`, `MATCH_PRUNE_DENSE_TOP_M`, `VIEWGRAPH_DROP_CLASSES` |
| `tests/test_m43_sparse.py` | new | | 1b, red on revert |
| `tests/test_m43_gate.py` | new | | 1c, red on revert |
| `tests/test_m43_once.py` | new | | 1f, red on revert |
| `Topology/m43_eval.py`, `m43_fidelity.py`, `m43_classdrop.py` | new | | Part 5, 1e + Part 3, 2a |

The 98 deleted lines are replaced bodies, not removed features: the old `rescore_matrix` body moved
into `rescore_rows`, the `_SparseSkip` sentinel that used to abort the placement rescore on the
sparse path is gone (that stage now has a candidate form), and comments were rewritten. No file, no
builder and no legacy path was deleted.

**1a (joined view-graph fed to the matcher).** On apple/10 `000-000` vs `022-000` with the dense
layer on, the graphs the matcher now receives are 2,835 and 3,021 nodes with 12,027 edges (dense on)
against 1,625 / 1,552 with 3,040 / 2,985 (dense off): the dense nodes are ADDED, nothing was removed
to make room, and both `na`/`nb` masses are the full node counts. The prune hits 17,129,070 pairs
and keeps 162,622 (0.95 %).

**1b (sparse alignment path, flag `MATCH_ALIGN_SPARSE`, off by default).** DONE. `cands=` gives the
aligner per-row `[(column, similarity)]`; the address-seed factor, the support modifier, the seed
assignment, the refinement, the swap pass's quality read and the final prune read all touch
candidates only. Three stages had to be made storage-independent before the two forms agreed, and
each one was caught by measurement, not by inspection:

1. the exact assignment is now solved once, on the candidate graph per connected component, and the
   dense-with-candidates path feeds the SAME solver — before that, the rectangle optimum and the
   component optimum had the same total weight (1858.196929555 both, to 1e-12) but **258 of 2,701
   pairs differed**, and the score moved 1.5 % (0.2135335492 against 0.2102347919) for a reason that
   had nothing to do with the matcher;
2. the placement re-scoring runs on the rows (`rescore_rows`); `rescore_matrix` is a wrapper over it,
   so that stage cannot be the difference;
3. a cell of similarity 0 is dropped by the sparse build exactly as the dense matrix drops it —
   keeping it let the blend resurrect 6 candidates and moved the score by 1.4e-4.

Result on that pair, same candidate set (k=8): **dense-with-zeros 16.6 s, sparse 13.9 s, score
0.21324387523223287 BOTH, 2,698 mapped BOTH, mapping max diff 0**. Flag off: bit-identical (the
rectangle is built from the same candidates; `tests/test_m43_sparse.py` pins the solver identity, the
zero rule, the `rescore_rows` identity and the flag-off path).

**1c (candidate rule; k and m written down before measuring).** k = 8 (committed in `37d18f9`),
m = 24 (committed in this mission, in `parameters/_text.py`, before the first m run). Non-dense nodes:
top-k by the registered graded kernel, vectorised; an unrankable node is never pruned. Dense nodes: a
site is a candidate only when the place that owns it is among the place-level top-m of the other
site's owner, THEN graded content top-k inside that set — a place-then-dense gate in graded
similarity, with no image-space coordinate threshold. It works (dense candidates 14,194 → 4,469 per
direction; total 162,622 → 143,216) and it is **LOSSY, so it ships OFF** (`MATCH_PRUNE_DENSE_TOP_M =
0`; the rule, the flag and the tests stay):

| m (place gate) | tie-aware survival of the unpruned mapping (6 tuning pairs) | score on the same pair |
|---|---|---|
| 0 (off) | **1.000 – 1.000** | 0.2132 |
| 24 | 0.823 – 0.942 | 0.1934 (−9.3 %) |
| 64 | 0.875 – 0.962 | — |
| 128 | 0.919 – 0.973 | — |

and it buys no time (10.2–13.2 s against 10.8–14.0 s). Widening m recovers survival but never
reaches 1.000, and the cost of widening is the whole point of the gate, so the honest reading is that
the place-then-dense gate as specified does not pay: the dense content top-k already sits inside a
place-level neighbourhood of its owner. Tests: a 1e-6-apart pair straddling a bin edge both survive
(`tests/test_m43_prune.py`), the vectorised kernel equals the registered kernel to 3.3e-16, and
`tests/test_m43_gate.py` pins the gate, the unowned-node rule and the no-coordinate-threshold rule.

**1d (speed, profile, and what is left).** Pair count and total time BEFORE any evaluation: one pair
costs **11.9 s on average over the six tuning pairs** (10.8–14.0 s; the unpruned alignment costs
90 s on the same pairs, 7.6×). The profile of one pair (47.6 s under cProfile, 14.1 s wall):

* `_relational_agreement`, **274,282 calls at 44 µs = 12.0 s of the 14 s** — the refinement's
  candidate evaluation and the swap pass; this is the whole remaining cost;
* `_swap_pass` 26.1 s of the 47.6 s profiled;
* `_is_undirected` 8.9 M calls / 3.9 s, of which 3.7 s was `enum.__hash__` → id-keyed hit path for
  Enum members (`_undirected_of`), **14.3 → 14.1 s**;
* a quality cache in the swap pass was written, measured and **reverted**: a cache hit skips a
  budget-charged evaluation, the refinement then runs extra rounds, and the score moves
  (0.19436 against 0.19340) — a speed change may not change the answer.

So the pair sits at ~12 s, above the ~10 s target, and the number that says why is 274,282 × 44 µs.
The dense-side gain is the sparse path plus the content prune, not a cheaper relational term.

**1e (acceptance of the prune, flag off vs on, 6 tuning pairs, never a FRESH object).**
(a) object-level ranking with the prune off is NOT measured — it costs one unpruned evaluation
(≈90 s per cell) and Part 5's arm comparison was the budget; what IS measured is (b)–(d).
(b) score difference (pruned k=8, m=0 minus unpruned): **mean −0.0021, max |diff| 0.0074** on six
pairs.
(c) survival of the unpruned mapping in the mask: **strict 0.643–0.734, tie-aware 1.000–1.000** — when
the matched partner is pruned away, an equally good or better partner is always kept. That is the
fidelity statement of the content top-k; the place gate at m=24 breaks it (0.823–0.942).
(d) 11.9 s/pair pruned against 90 s unpruned, step profile above.

**1f (each relation credited once).** `dense_wiring_credit` already deduplicated the CREDIT but
charged the MASS by row; it now charges one unit per DISTINCT relation (`_distinct_relations`). No
shipped number moves, because the join writes no duplicate relation (`tests/test_m43_once.py` proves
it on a real joined graph, and shows the credit is unchanged when the same relation is handed over
twice). The placement payload does not re-add what the graph already paid: the credited count is
bounded by the distinct relations of each side, and the mass is exactly their sum.

**2a (the four classes).** `VIEWGRAPH_DROP_CLASSES` takes a class out of the view-graph build (empty
by default; the code that builds the classes stays). Node counts on one joined view: Boundary 150,
Texture 134, Color 129, Position 86, Orientation 56, Onset 1. Margins on five objects (same view
against itself, near view 22°, and an impostor), paired on the same pairs:

| dropped | Δ same-view margin | Δ true-minus-impostor margin | nodes removed |
|---|---|---|---|
| Boundary | **+0.0017** | +0.0008 | 111–141 |
| Position | **+0.0016** | +0.0005 | 73–83 |
| Boundary + Position | **+0.0030** | +0.0016 | 185–224 |
| Onset + Color | +0.0011 | −0.0007 | 101–115 |

The margins do NOT fall: Boundary and Position carry no unique signal on these pairs, so removal is
allowed by the mission's own rule. (Onset + Color is the one condition whose true-minus-impostor margin
moves the wrong way, by 0.0007; that class pair is not one of the two the rule gates.)

**2b (grade and keep Orientation, Texture, opponent Color).** **NOT DONE.** Registering continuous
populations for Orientation (axial/circular), Texture and the opponent-colour path — axes, ranges,
cycles, weights — is a `core/registries.py` addition plus the test that pins every field registered;
it was not written in this pass. What is in the tree is the measurement that motivates it: 56
Orientation, 134 Texture and 129 Color nodes per joined view carry no registered population, so the
content kernel cannot rank them and the prune leaves them as full-class candidates.

**2c (which Color path the no-population nodes come from).** The legacy raw-RGB path, and only it:
on a non-dense build **114 of 114 `Color` nodes carry relation `COLOR_RAW_RGB`** and 0 of them have a
population (`Color` is also the only relation label those nodes carry). The opponent-colour nodes are
not among them.

**Part 3 (controls; 3 objects for C1/C2, 5 for C3/C4).**

* **C4 self-match is the maximum:** 0.5893 / 0.5979 / 0.5900 for apple/4, car/2, cow/1, against
  cross-view 0.2013 / 0.1505 / 0.1475 and cross-object 0.1585 / 0.1522 / 0.1394.
* **C3 same view wins by a clear margin on every object:** the same-view score is 2.9×–4.0× the
  near-view score (margins 0.3543, 0.3671, 0.3664 above), and the nearest impostor always loses
  (margin 0.0352, 0.0249, 0.0630).
* **C1 topology:** the same nodes, the same content per node id, the node ids permuted inside the
  graph (so every relation and anchor sits on a different node) → 0.1283 / 0.1336 / 0.1243 against
  0.2013 / 0.1505 / 0.1475: **−36 %, −11 %, −16 %**. The score drops clearly, so the matcher is not
  reading content alone; no matcher fix is called for by this control.
* **C2 corruption:** the population of 20 % of the content-bearing nodes replaced by its opposite,
  positions and relations untouched → 0.2376→0.1919, 0.1834→0.1655, 0.1847→0.1699, 0.2553→0.1771,
  0.2098→0.1892 (**−8 % to −31 %**). Content moves the score.

**Part 4 (audit).**

* Every new switch is OFF by default: `MATCH_PRUNE_BY_CONTENT=False`, `MATCH_ALIGN_SPARSE=False`,
  `MATCH_PRUNE_DENSE_TOP_M=0`, `VIEWGRAPH_DROP_CLASSES=()`.
* The 40-cell structural digest against `37d18f9` (nodes, edges, dense vectors per cell, flag off):
  **40 cells, 0 diffs**.
* Nothing shipped is reachable only from `Topology/`: the flags are read in `matching/` and
  `parameters/`; the three `Topology/m43_*.py` files are measurement harnesses only.
* Nothing was deleted; the code that builds Onset / COLOR_LEGACY / Position / Boundary stays.
* Tests: 15 pass (`test_m43_sparse`, `test_m43_prune`, `test_m43_gate`, `test_m43_once`), each carrying
  the revert it catches in its docstring.
* No weight sweep, no bin sweep: k=8 and m=24 were written down before measurement, m was then
  measured at four values and OFF was chosen on a stated criterion (survival), which is a widening,
  reported with its cost.

**Part 5 (evaluation on ETH-80, ONCE).** Pool: ten FRESH objects — `apple/4, apple/8, car/2, car/4,
cow/1, cow/5, cup/3, cup/8, dog/10, dog/6` — fixed before a cell was scored; FRESH was never a row in
M38–M42. Stored views `k=4` (the ladder `000-000, 090-000, 090-090, 090-180`), one held-out query view
per object (`090-022`), each query against EVERY stored view-graph of EVERY object in the pool.
Chance 1/10 = 0.1. Statistic: F note above; the paired interval is an object-clustered bootstrap,
10,000 resamples, seed 20261118.

**The minimum spacing is 22.0°** (query `090-022` against the nearest stored view), so the very-near
regime (0–15°) is untestable here and no number is reported for it. ~8 stored views is the right order
for 40–50°-apart IT cells with ~30° tolerance; k=4 is the ladder this box could afford.

| arm | cells | queries (n) | top-1 | mean rank of the true object | chance |
|---|---|---|---|---|---|
| A (view-graph without dense nodes) | 400 | 10 | **1.000** | 1.00 | 0.1 |
| B (joined view-graph, dense nodes added) | 400 | 10 | **1.000** | 1.00 | 0.1 |

Paired B−A, object-clustered: **Δtop-1 = 0.000, interval [0.000, 0.000]**; Δmean-rank = 0.000,
[0.000, 0.000]. Both arms are at the ceiling on this pool, so the interval has no room to be
informative: dense nodes neither help nor hurt at k=4 / 40 stored views / 10 objects. 800 cells,
10,089 s of matching + building in total (**2.8 h** of wall-clock cell work, two shards).

**k=8 is NOT run.** It is 3,200 cells at the same 10.8 s mean match time ≈ **9.6 h** on this box, and
the ceiling above means it would most likely reproduce 1.000/1.000. The setting that would actually
discriminate the arms is a HARDER one (more objects, or query views further from every stored view),
not more stored views per object.

## The paragraph

The direct matcher recognises held-out views: ten of ten queries at the pool's 22°-off view named their
own object at rank 1 among ten objects (top-1 1.000, chance 0.1), and topology does drop the score —
permuting the node ids inside the graph with content held per id costs 11–36 %. Dense nodes do not help
and do not hurt at this scale: Δtop-1 = 0.000 with the object-clustered interval [0.000, 0.000], both
arms pinned at the ceiling, so the honest reading is "unmeasured above the ceiling", not "no effect".
The single next repair is the relational term: 274,282 `_relational_agreement` calls at 44 µs are 12 s
of every 14 s pair, which is what makes a harder evaluation (more objects, more views, nearer views)
unaffordable — and until that is faster, k=8 and anything past 800 cells cannot be run here.
