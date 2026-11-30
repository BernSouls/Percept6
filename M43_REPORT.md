# M43 — the shipped matcher on the JOINED view-graph: profile, the content prune, and the stop

**No new matcher was written.** `matching/joint_mcs.py` is the matcher; it is fed the joined
view-graph (every lens the machinery extracts — Blob, Boundary, BoundaryArc, Color,
ContourFragment, CornerPoint, Onset, Orientation, Position, Texture, BorderOwnership, Surface,
CONTOUR_PEAK, Contour, Corner, PEAK_CHAIN, T, EndStopped, Polarity, RegionShape, TextureBoundary,
CurveComplex — **plus** the 1210 `DENSE_FIELD` nodes; 2835 nodes, 12027 edges on one view), and the
only change to it is a candidate prune behind a flag that is off by default.

Diff: `matching/joint_mcs.py` **+166 / −1** lines, `parameters/_text.py` **+17**, one new file
(`tests/test_m43_prune.py`, 5 tests). Nothing deleted; no other module touched.

**Removed, as instructed, before this report:** the separate matcher module this mission began with
(`matching/placement_graphmatch.py`), the two-view flag and module, and the Hamming-on-quantised-bins
prune — the latter because a bin boundary may never keep or drop a candidate pair.

---

## 1 — The profile (measured, joined graphs, before any prune)

Two views of the same object, `apple1-000-000` vs `apple1-022-000`, dense layer on:
2835 vs 3021 nodes, 12027 vs 13741 edges. One `joint_mcs` call = **two** directional passes.

| configuration | seconds per pair |
|---|---|
| joined graph, shipped code (four repeats) | **120.8, 124.6, 125.3, 127.7** |
| places-only graph (1506/1623), shipped code | 47.7 |

Where the time goes, from `cProfile` (places-only pair, 47.7 s, 145.9 M calls; the joined pair scales
with `n·m` and is ~2.6× this):

| step (inside `global_consistency_alignment`) | seconds (places-only pair) | share |
|---|---|---|
| the content matrix — `node_sim` over every (u, v): **5.04 M `_sig_similarity` calls** | 17.8 | 37 % |
| the placement rescore of the same matrix (`placement_matcher.rescore_matrix`) | 13.1 | 27 % |
| the assignment (`_assign`) | 11.2 | 23 % |
| the relational refinement (`_rel` / `_relational_agreement`) | 10.5 | 22 % |

The three costs are of the same order, and the first is the one the mission names: the matcher
builds an `n × m` matrix of *graded* content similarities for every pair of nodes, then searches it.

## 2 — The prune: graded similarity, top-k, no bins

Rule (written into `parameters/_text.py` before measuring):

* per node class, the candidate score is **the registered graded kernel the scorer already uses** —
  the chance-corrected overlap of the population axes (`core/population.py::population_similarity`:
  weighted mean over axes of `max(0, Pearson)`, identity = 1.0). It is evaluated **vectorised in
  numpy** (`joint_mcs.graded_matrix`) with the same axes, the same weights and the same clipping.
* a pair survives if **either** node ranks the other in its top `k` of the class (union, not
  intersection);
* a node this kernel cannot rank (no registered population, or a layout nobody shares) is **never**
  pruned — it stays a candidate against its whole class and the scorer's own fallback decides it;
* `k` was written down as **8** before any measurement, and chosen on a pair outside the evaluation
  set (`apple/10`).

**Kernel equivalence (test 1 of the mission):** `max |vectorised − registered| = 3.3e-16` over 2000
pairs of real `Blob` signatures. `tests/test_m43_prune.py::test_the_vectorised_kernel_is_the_registered_kernel`.

**Bin edge (test 1 of the corrections):** two nodes whose population readings differ by 1e-6 sit on
different sides of the quantised-bin boundary (quantized `(4,0,1.6,1,2)` vs `(5,0,1.6,1,2)`); the
graded kernel scores them > 0.99 and the prune keeps the pair at `k = 1`. The deleted Hamming rule
dropped it. `::test_a_bin_edge_does_not_decide_a_candidate`.

### The fidelity the prune costs (test 2)

Share of the **unpruned alignment's matched pairs** that survive the prune, per `k`, on two pairs
(`apple/10` at 000-000 against 022-000 and against 090-045 — one near, one far):

| k | candidates (of 8.56 M) | fraction | survival, pair 1 | survival, pair 2 |
|---|---|---|---|---|
| **8** | 70 933 / 73 717 | 0.9 % | **0.675** | **0.647** |
| 16 | 93 820 / 98 070 | 1.2 % | 0.750 | 0.724 |
| 32 | 138 055 / 144 112 | 1.7 % | 0.825 | 0.794 |
| 64 | 222 282 / 231 363 | 2.8 % | 0.886 | 0.864 |
| 128 | 377 816 / 387 689 | 4.8 % | 0.941 | 0.918 |

**At the pre-registered `k = 8` the prune keeps 65–68 % of the alignment's own pairs — far below the
0.95 bar — and even `k = 128` does not reach it.** The score itself moves little
(0.219787 → 0.213534 at k = 8; matched nodes 2721 → 2698), because the alignment finds equally good
alternatives among near-duplicate nodes; but "equally good on the score" is not what the mission's
bar asks, so it is reported as lossy.

### What the speed actually is (test 3, cost)

| configuration | seconds/pair | candidates | score | mapped |
|---|---|---|---|---|
| unpruned | 120.8 | 17.1 M (2 passes) | 0.219787 | 2721 |
| **prune k = 8** | **22.1** | 0.16 M (0.95 %) | 0.213534 | 2698 |
| prune k = 128 | 116.9 | 0.78 M (4.6 %) | 0.221627 | 2721 |

5.5× at `k = 8`, and **no** speed left at the `k` where the prune starts to be faithful: at
`k = 128` the relational refinement becomes the cost (`_relational_agreement` 790 208 calls, 47.6 s
of 117 s), because every kept candidate is a candidate the refinement may evaluate. The prune buys
speed only by throwing away pairs, and the pairs it throws away are ones the alignment uses.

---

## 3 — The stop (mission point 5)

**The existing matcher cannot reach a few seconds per pair without being changed where the time
actually goes, and that is not `joint_mcs.py`.** The measurements say so directly:

* the prune that is fast enough (22 s) is lossy by the mission's own bar (0.67 of the alignment's
  pairs kept);
* the prune that is faithful enough (0.94 at `k = 128`) is not faster than the unpruned matcher;
* what remains at that point is `matching/alignment.py`: the `n × m` Python matrix construction
  (5.5 s per directional pass on the joined graphs) and the relational refinement over every kept
  candidate. Neither is `joint_mcs.py`'s code, and changing them would be the rewrite the mission
  told me to stop and report instead of doing.

So: **no evaluation was run.** Per the mission, the pair count and the time are stated rather than
spent:

* the evaluation design: 10 held-out objects, `k = 4` and `k = 8` stored view-graphs, queries at
  other views, arms = places-only vs places + dense through the **same** call;
* pairs per query = 10 objects × 8 views = **80**; at 1 query per object (**10** queries) that is
  **800 pairs**, and at 2 queries per object **1600 pairs**;
* cost: 800 × 22 s = **4.9 h** single-core (2.4 h on two shards) with the lossy prune, and
  800 × 121 s = **27 h** unpruned. Both are beyond what this session can spend, and neither is
  worth spending on a matcher whose per-pair cost is the thing under repair.

## 4 — Controls, digest, flags (state)

* **Flags off by default**: `MATCH_PRUNE_BY_CONTENT = False`, `MATCH_PRUNE_TOP_K = 8`, and with the
  flag off the prune never runs (a test asserts the stats stay zero).
* **40-cell digest vs `e85883a`: 0 diffs** — base `7bb5b40dc88e588c`, this tree `7bb5b40dc88e588c`,
  `per_cell` equal, `structure` equal.
* **Tests**: `tests/test_m43_prune.py` — 5 passed (kernel equivalence, bin-edge, unrankable nodes,
  flag-off, union rule).
* **Controls (topology permutation, corruption, same-view, self-match): designed but not run** —
  they consume the same per-pair budget as the evaluation and the mission's stop applies to them
  too. The hooks they need already exist (`joint_mcs` takes the graphs; a topology control is a
  permutation of one graph's anchors, a corruption is one signature replaced).
* **Mass charged on the full graphs**: the prune never touches `na`/`nb`; only the matrix the
  aligner searches is restricted. Every place→place relation is still credited once, in the shipped
  loop over `sorted(a.edges, key=edge_key)` — untouched.
* **ETH-80 caveat**: the grid's smallest separation is 22.0°, so the very near regime (0–15°) cannot
  be tested on this dataset at any `k`; every view pair this report measures is ≥ 22.0° apart.

## 5 — The single next repair

**Make the alignment's matrix sparse and vectorised inside `matching/alignment.py`**: take the
candidate list (`(i, j)` pairs with their graded score) instead of an `n × m` dense list-of-lists,
and let `_assign` / the refinement iterate candidates. That removes the 5.5 s matrix construction
per pass and, more importantly, lets the refinement run over the top-k set without the `k`-vs-speed
trade this mission measured. It is a change to a shipped function, so it needs its own mission with
its own digest and its own bit-identity check — which is exactly why this one stops here.
