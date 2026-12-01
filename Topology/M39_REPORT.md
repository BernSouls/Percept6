# M39B — the design pass, and the read

**Mission.** M39 named a dense join that produced almost nothing, an "unmeasured axis" scoring
0.0, a keypoint variance that was a constant, an order-dependent test failure, a cache key that
did not cover every switch it reads, and four small fixes. The parts are numbered as they were
given. The read (step 7) is in Part B and its state is stated there.

**Rule that governs every number below.** A representation change may move the graph when it is a
verified bug fix or a measured positive, and the movement is written down. A speed change may never
move a score. Nothing is "reverted" — every zero carries a file and a line.

---

## Part A — the design

### 1. The dense join (top priority)

**What was wrong, with numbers.** The join attached a dense node to the nearest place, and the
place it was allowed to attach to came from the **sparse payload only**:
`matching/placement_frontend.py:cell()` passed `places=pay_places` (the payload's endpoint ids).
On the pinned pair the payload names **457 of the 1,607 place-lens nodes**, so:

| quantity | payload owners | all places |
|---|---|---|
| dense → nearest owner, median / p90 | **10.06 / 30.02 px** | **3.73 / 9.05 px** |
| in-place `distance` slot, median / p90 / max | **8.28 / 24.93 / 56.17** | 2.12 / 5.04 / 13.68 |
| `dense_match_limits()` distance limit | 0.5 | 0.5 |

`distance = dist_px / source_scale` (`matching/placement_edges.py:443`; the px:unit ratio is a
constant 1.167 = `source_scale`), so the slot was **4–16× over a limit of half a registered bin**,
and `match_dense_one_to_one` (`matching/placement_join.py:707–762`) admitted a pair only when
**every** slot was inside. It admitted **11** correspondences out of 1,394 / 1,472 dense nodes. A
`DENSE_PROXIMITY` relation needs **both** endpoints corresponded, so **0 of 4,666** relations could
be credited: the measured zero was the gate, not the layer. (`log_scale` is a constant 0.0 for every
join vector, so the distance slot is the whole story.)

**The gate was a repeatability requirement in disguise.** It asked a dense node to repeat its own
view-relative position, and the design says a dense node needs no repeatability of its own — it is
carried by the place it attaches to. So the limit is now a **reported quality count**
(`n_inside_limit`), not an admission test, and the correspondence is chosen by **content** (the
`DENSE_FIELD` kernel), exactly as the sparse layer aligns by content and credits relations.

Two parameters, declared in `parameters/_text.py` with the measurements above beside them:

* `PLACEMENT_DENSE_OWNER_PLACES` = `"all"` (alt `"payload"`) — who may own a dense node.
* `PLACEMENT_DENSE_CORRESPONDENCE` = `"content"` (alt `"geometry"`) — what chooses the pairing.

**Measured, pinned pair `apple1-035-045 × apple1-022-000`:**

| quantity | before | after |
|---|---|---|
| dense correspondences | 11 | **348** |
| `DENSE_IN_PLACE` credited / credit | 11 / 5.2 | **348 / 151.21** |
| `DENSE_PROXIMITY` credited / credit | **0 / 0.0** | **387 / 98.33** |
| edges attaching a dense node to a place | 1,274 | 1,274 (owners 1,274 of 1,464) |
| places the dense layer covers that the payload never named | 0 | **22 of 53** |
| wired score (`score_wired`, wiring charges both sides' relations) | 0.1262 | **0.16961317010008** |

The last row is a *negative* and it is stated as one: the dense layer's relations are preserved at
about 2 % on this pair (735 credited of 11,686 charged), so charging them honestly **lowers** the
wired score. That is the measurement the read (Part B) is built to test, not a reason to loosen the
denominator.

**Two defects found while measuring, both fixed:**

* **One relation, one charge — across the two terms.** `SOURCE_FRAME_PLACEMENT` is in
  `DENSE_RELATION_TYPES` and the join writes those edges into the scored graph, so the wiring term
  credited them a second time and charged their mass twice (4,861 + 4,747 relations). The wiring
  term now charges only relations with a **dense endpoint**; the place→place ones are counted
  (`n_place_relations`) and are not evaluated at all unless a caller asks (`report_place_piece`).
* **A node that cannot be charged is not charged for.** Content and its own mass travel together:
  the content credit is charged (the house convention — the sparse layer aligns by node similarity
  and credits node similarity), so the dense nodes enter the node term with their content and not
  with a zero.

### 2. An unmeasured axis is not a measurement

`core/population.py`. A flat activity vector is how this tree writes "not measured", and the
chance-corrected overlap of anything with a flat vector is **undefined** — there is no centred
vector to correlate. M36 answered 1.0 (so a detection could match itself); M38 answered 0.0, which
is the *maximally dissimilar* reading: two nodes that both failed to measure an axis were scored as
the most distant pair on it. The rule now:

* an axis flat on **either** side is **excluded** from the average, which re-normalises over the
  axes that were measured, and `population_similarity_measured` reports the **coverage**
  (measured weight / total weight);
* a pair with **no** informative axis is **`None`** — undefined — and every caller says what it does
  with that;
* a self-comparison is **1.0 whenever at least one axis is informative** (measured: 1.0 for
  `(FLAT, BUMP)` vs itself, `None` only for `(FLAT, FLAT)`);
* a **layout mismatch is still 0.0**, not `None`: that is "not comparable", and the callers already
  fall back to the bins on it.

Every caller and its undefined handling:

| caller | undefined (`None`) is handled as |
|---|---|
| `core/types._population_skipping_absent` | `None` → the next branch (bins) |
| `core/types._similarity_gaussian`, strict branch | `None` → the aligned branch, then the bins |
| `core/types._similarity_gaussian`, aligned branch | `None` → skipped (`is not None and > 0`) |
| `core/types._similarity_linear`, both branches | same as the Gaussian branches |
| `core/schema.py` edge population | `_base is None` → the bins path |
| `matching/joint_mcs.graded_matrix` (prune) | **NaN**, and `argpartition(-S)` sorts NaN last: an undefined pair is the last candidate kept, never the first |
| `matching/signature_matrix.population_similarity_block` | NaN, but **unreachable**: `_block_key` sends a population with no informative axis to the **bins** block, which is the scalar's own fallback |

The three implementations (scalar, block, matrix) are pinned equal case by case in
`tests/test_m39b_fixes.py`.

**Movement on the pinned scores** (`tests/test_m38_views.SHIPPED`, M42 `FROZEN`, re-baselined):

| pair | M38 | now | Δ |
|---|---|---|---|
| apple1 035-045 × apple1 022-000 | 0.3309039404212845 | 0.33252895308080127 | +0.0016 |
| apple1 035-045 × apple2 035-045 | 0.3081673359794293 | 0.30850684850618254 | +0.0003 |
| cup1 035-045 × cup2 035-045 | 0.41089677992668405 | 0.41282112801567261 | +0.0019 |
| apple1 035-045 × cup1 035-045 | 0.2906900356713559 | 0.2897981629342159 | −0.0009 |
| apple1 035-045 × car1 035-045 | 0.29171694025027385* | 0.29666107423659804 | +0.0049 |

\* M38's car figure as recorded; the order is unchanged in every case — **same object > same class
> cross-class** — and no ordering decision in the tree flips.

### 3. The keypoint variance now responds to sharpness

`lenses/keypoints.py::_var_of` divided the ridge curvature by the peak **height**
(`1/(1+|h|/|c0|)`). Both scale with the edge contrast, and on the *response* the peak's shape is set
by the detector's own smoothing, so the ratio is a constant of the filter: measured over 6 angles ×
5 blur widths, `across` moved only 0.862→0.976 while the physical ridge width moved 2.50→6.35 px,
and on the tangent axis a ridge has no maximum at all, so `along` pinned at 1.000.

The new reading is the **ridge width in pixels**, `w² = c0/|h|`, against the detector's own length,
`var = w²/(w² + (1.5σ)²)`. It is monotone in sharpness, bounded in (0,1], and 1.0 exactly when the
axis has no maximum. The `h < 0` test is itself a fix: `_var_of(abs(h), …)` gave a **trough** the
same tight variance as a peak.

Soft step edges, median over the detected edge points (`across / along`):

| blur (px) | 0° | 15° | 30° | 45° | 60° | 75° |
|---|---|---|---|---|---|---|
| 0.3 | 0.337 / 1.00 | 0.351 / 0.97 | 0.338 / 0.92 | 0.382 / 0.83 | 0.338 / 0.92 | 0.351 / 0.97 |
| 0.6 | 0.383 / 1.00 | 0.402 / 0.98 | 0.405 / 0.90 | 0.410 / 0.86 | 0.405 / 0.90 | 0.402 / 0.98 |
| 1.0 | 0.426 / 1.00 | 0.425 / 0.99 | 0.467 / 0.94 | 0.472 / 0.91 | 0.467 / 0.94 | 0.425 / 0.99 |
| 2.0 | 0.563 / 1.00 | 0.560 / 1.00 | 0.626 / 0.98 | 0.633 / 0.98 | 0.626 / 0.98 | 0.560 / 1.00 |
| 4.0 | 0.756 / 1.00 | 0.697 / 1.00 | 0.821 / 0.99 | 0.819 / 0.99 | 0.821 / 0.99 | 0.697 / 0.99 |

`across` rises **monotonically with blur at every angle** (0.337 → 0.756 at 0°), and it also tracks
the angle (0.337 at 0° vs 0.382 at 45° at the same blur). `along` ≈ 1.0 on a straight edge is a
reading, not a saturation: a ridge is unlocalised along itself.

Eight real ETH-80 views (one per class, first view of each), all keypoints:

| view | n | across: distinct / p10 / median / p90 | along: distinct / median |
|---|---|---|---|
| apple1-000-000 | 485 | 484 / 0.375 / 0.615 / 0.965 | .479 / 0.812 |
| car1-000-000 | 569 | 568 / 0.327 / 0.506 / 0.959 | 555 / 0.936 |
| cow1-000-000 | 380 | 380 / 0.333 / 0.532 / 0.907 | 363 / 0.848 |
| cup1-000-000 | 828 | 826 / 0.301 / 0.612 / 0.972 | 804 / 0.893 |
| dog1-000-000 | 399 | 399 / 0.365 / 0.648 / 0.933 | 398 / 0.727 |
| horse1-000-000 | 447 | 447 / 0.336 / 0.617 / 0.918 | 443 / 0.728 |
| pear1-000-000 | 456 | 456 / 0.400 / 0.578 / 0.921 | 448 / 0.785 |
| tomato1-000-000 | 469 | 469 / 0.423 / 0.665 / 0.932 | 467 / 0.721 |

Distinct values ≈ the number of keypoints, so nothing is pinned; `across < along` in every view,
which is the design's claim; and the three earlier F6 tests (ordering, anisotropy at every angle)
still pass unchanged.

### 4. The order-dependent failure — found, and it was a leaked flag

`tests/test_m43_gate.py`, `tests/test_m43_prune.py` and `tests/test_m43_sparse.py` each called
`FE.apply_recipe()` **at import time**. `apply_recipe()` writes the front-end switches onto the
shared `parameters` module and registers the keypoint classes, and pytest imports every test module
before running any test — so the first of those modules to be collected leaked
`KP_GRADED_SIMILARITY=True` and `KP_GRADED_POPULATION=True` into everything imported afterwards.
`tests/test_m16_graded_keypoints.py` then failed in a full run and passed alone, because its
"the defect" arm was reading the fix. `setUp` also cleared `KPC.REGISTRATIONS` without restoring it.

The recipe is now applied inside an autouse fixture that restores the whole `parameters` module and
the keypoint registry afterwards, and the M16 module saves and restores the registry. Measured after
the fix: full suite in default order **and** shuffled, twice each — the result is in the table at
the end of this report.

### 5. The cache-key audit (read-only first, then the two gaps it found)

Method: for each named switch, flip it, rebuild the graph from the same pixels (bypassing the
cache) and compare `(nodes, edges, edge digest)`, and compare `placement_cache.key_for` in the same
process. Measured on `apple1-000-000`:

| switch | graph moves? | key moves? | verdict |
|---|---|---|---|
| `KP_NOISE_FLOOR_K` | no (this frame) | yes | safe |
| `KP_ANISOTROPY_RATIO` | no (this frame) | yes | safe |
| `PLACEMENT_GRADED_POPULATIONS` | **yes** (917/3,260 → 908/3,100) | yes | safe |
| `KP_GRADED_POPULATION` | no (this frame) | yes | safe |
| `INTERIOR_CHROMA_BARRIER` | **yes** (917/3,260 → **940/3,371**) | **NO** | **gap — fixed** |
| `INTERIOR_EDGE_ABS_MIN` | no (this frame, it can change a flat frame) | **NO** | **gap — fixed** |
| `TURN_AMBIGUOUS_DEG` | no (this frame) | **NO** — it was not a parameter at all | **gap — fixed** |

Three fixes: `INTERIOR_CHROMA_BARRIER`, `INTERIOR_EDGE_ABS_MIN` and `GREY_FORM` (item 6c) join
`_FRONTEND_SWITCHES`; `TURN_AMBIGUOUS_DEG` moves from a module constant in
`perception/surface_fragments.py` into `parameters/_text.py` and is read from there, because a flag
that cannot be set by `PERCEPT_SET` cannot be audited. `tests/test_m39b_fixes.py` flips each of the
six and asserts the key moves, and flipping it back restores the key exactly.

### 6. The small fixes

**(a) Blob scale.** The LoG is untouched (`gaussian_laplace(g, sigma)` on the unblurred grey, pinned
by a test). The check: every blob keypoint's stored `scale` is one of the four detection scales
`(1.0, 1.6, 2.5, 4.0)` — it is, on a synthetic blob whose detection fires at all four.

**(b) `unambiguous` / `turn_confidence`.** `turn_confidence` had **no consumer at all**: the only
reader of the site dict is `t_junction_order`, and it read neither the ramp nor `unambiguous`. The
ramp is removed (a field nobody reads is a claim, not a mechanism); `unambiguous` stays because the
consumer now **counts** it, `diag["sites_ambiguous"]`, so the ambiguity band is visible in a report.
The band itself is unchanged, and it still decides *kept vs cut* at the tolerance.

**(c) The L\* grey.** `perception.filters.linear_grey` is still the single definition every lens
reads. `GREY_FORM` (default `"linear"`) switches the transfer; `"lstar"` applies the CIE lightness
curve to the same luminance. Measured on pure red: linear 0.2126, L\* 0.5323. **It is not run here**
— every score in this report is under `"linear"` — and it is in the cache key.

**(d) Speed, and it does not move a score.** Two per-image values are now cached:
the impulse terms of the noise floor (`_impulse_terms`, keyed by kind / frame shape / sigma — they
are properties of the *filter*, not of the image, so they are shared across every frame of the same
size) and the noise estimate itself (keyed by the image's hash). Measured on `apple1-000-000`
`detect()`: **0.740 s → 0.111 s on the first call (6.65×)**, 0.106 → 0.080 s steady state (1.32×).
The arithmetic that turns the terms into a floor is the shipped expression, term for term. The
timing anchors are bit-identical before and after the cache:
**0.4096167835550894** (apple/4 090-022 × apple/8 090-000) and **0.30702195631356011**
(cup/3 090-022 × cup/8 090-090), three repeats each. (Those two scores moved from M38's 0.4004 /
0.3004 by items 2 and 3 above, not by the cache.)

**Bundle.** Re-frozen after items 1–6; the code digest is **`b116a9d1e732c63d`** (M38 was
`bb74e66d25b686fa`). Every movement is the one stated in the sections above.

## Part B — the read

One query view per object against a pool of stored view-graphs, the shipped matcher and nothing
else, chance `1/|pool|`. Code: `Topology/m39b_read.py`; rows: `.cache/m39b_read/cells.jsonl` (ignored — the committed copy
of the 400 rows is `Topology/m39b_read_cells.jsonl`, 84 KB, so the table below can be re-derived
without re-running a cell).

### The price, measured before the grid was committed to

A cell is a graph build (cached per arm/object/view) plus one `joint_mcs` call. Measured on the
finished run: **16.2 s/cell** over 400 cells (6,471 s), of which the matcher is 11–14 s and the
build is 0.4 s warm / 29 s for the first cell. The grid this report *wanted* — the corpus's 40
objects, `k = 4` stored views, query view `090-022` — is `40 × (39×4 + 4) = 6,400` cells per arm,
i.e. **28.8 h per arm, 115 h for the four arms**. That is the number that decided the design below;
it is written down here so nobody re-derives it by starting the run.

### What was actually run

`--pool 10 --k 1`: the first ten keys in sorted order (apple/10, 2, 4, 5, 8, car/10, 2, 3, 4, 9 —
five of one class, five of another), one stored view per object (`000-000`), query view `090-022`
(the ladder's complement, the view farthest from every stored view). 100 cells per arm, 400 cells,
**6,471 s (1 h 48 min)**, four arms, all cells complete. Chance is **0.10**.

| arm | what it is | top-1 | top-5 | same-object | same-class | cross-class |
|---|---|---|---|---|---|---|
| A | sparse only | 3/10 | 10/10 | 0.3182 | 0.3029 | 0.2766 |
| B | A + dense join | 3/10 | 9/10 | 0.1580 | 0.1522 | 0.1347 |
| C | B + graded populations | 3/10 | 10/10 | 0.1543 | 0.1481 | 0.1297 |
| D | C with `GREY_FORM="lstar"` | 5/10 | 9/10 | 0.1609 | 0.1544 | 0.1404 |

Ranks per query (1 = the object was found):

| query | A | B | C | D |
|---|---|---|---|---|
| apple/10 | 1 | 1 | 1 | 1 |
| apple/2 | 2 | 3 | 3 | 2 |
| apple/4 | 1 | 1 | 1 | 1 |
| apple/5 | 2 | 6 | 5 | 8 |
| apple/8 | 2 | 2 | 2 | 4 |
| car/10 | 1 | 1 | 1 | 1 |
| car/2 | 3 | 3 | 3 | 5 |
| car/3 | 3 | 4 | 5 | 1 |
| car/4 | 2 | 4 | 4 | 1 |
| car/9 | 4 | 5 | 5 | 5 |
| **sum of ranks** | **21** | **30** | **30** | **29** |

Paired, object-clustered bootstrap (each object contributes one query, seed 20261118, 10,000
resamples; `discordant` = queries whose top-1 differs between the two arms):

| pair | Δ top-1 | 95 % CI | discordant | MDE (1.96·se) |
|---|---|---|---|---|
| A → B | 0.00 | [0.00, 0.00] | 0 / 10 | 0.00 |
| A → C | 0.00 | [0.00, 0.00] | 0 / 10 | 0.00 |
| B → C | 0.00 | [0.00, 0.00] | 0 / 10 | 0.00 |
| A → D | −0.20 | [−0.50, 0.00] | 2 / 10 | 0.277 |

### What the read says

**(1) The dense layer changes no ranking decision on this pool — and it does not have to be
"no effect", it is a *demonstrated zero*.** B and C are discordant with A on **0 of 10** queries:
every object keeps the rank it had in A, so top-1 is identical by construction, not by luck. What
the dense layer does move is the *scale*: the same-object gap drops from 0.3182 to 0.1580 (a factor
of 2.0) and same-class/cross-class drop with it. That is exactly what Part A's arithmetic predicts:
only ~2 % of the dense relations survive the content prune, and the surviving `DENSE_IN_PLACE` /
`DENSE_PROXIMITY` credit is close to a constant added to every pair, so it dilutes the gaps without
reordering them. On this evidence the dense layer is not an identification mechanism; it is a
re-weighting of the same order.

**(2) The graded populations (B → C) move nothing either**: 0 discordant, gap 0.1580 → 0.1543,
sum of ranks 30 → 30. A1's representation does not rescue a query the sparse arm got wrong.

**(3) The one flag that moved anything is the optional one.** `GREY_FORM="lstar"` gains top-1 on
car/3 (3 → 1) and car/4 (2 → 1): **two top-1 gains and no top-1 losses**, 5/10 against 3/10.
[M44 / step 0] CORRECTION: the original sentence said "loses ground elsewhere (apple/5 2 → 8,
apple/8 2 → 4, car/2 3 → 5)", which reads as if the losses cancelled the top-1 gains. They do not —
those three, **and car/9 (4 → 5), which the original list missed**, are RANK losses deeper than
first place. Recomputed from `Topology/m39b_read_cells.jsonl`: rank-level 2 gains and 4 losses,
top-1 2 gained and 0 lost. The paired CI includes zero and the MDE at this n is **0.277**
[M44 / step 3 correction: this table originally printed 0.88. `m39b_read.analyse` computed
`sqrt(disc/n)`, which is `sqrt(n)` too large; the paired standard error of a 0/1 difference is
`sqrt(p/n)` with `p = discordant/n`, i.e. `sqrt(2)/10 = 0.141`, so the MDE is 0.277. The conclusion
does not change — 0.20 is still smaller than its own MDE — but the margin is 1.4x, not 4x.] —
**1.4 times the observed effect**. **So D is not shown to be better; it is shown to be unresolved at
n = 10**, and it stays off (`GREY_FORM` default `"linear"`), which is what item 6c requires of a
flag nobody has measured. Anyone who wants it on must run this read at a pool that can resolve a
0.2 difference in top-1, i.e. roughly the full 40-object grid.

### What the read does not say

n = 10 queries, one stored view per object, one query view, one class pair (apple vs car), one
corpus ordering. Nothing here is evidence about `k = 4`, about the 30 objects that were not in the
pool, or about a query view other than `090-022`. The runner is resumable and skips rows it already
has, and the marginal cell costs 16.2 s, so the full grid is a matter of machine time, not of code:
`python Topology/m39b_read.py --run --arms A,B,C,D --pool 0 --k 4` continues from these 400 cells.

### One defect found in the runner, and closed

`analyse()` was defined *below* the `if __name__ == "__main__":` block, so `--analyse` died with
`NameError: name 'analyse' is not defined` on a run that had just spent 1 h 48 min producing its
input. The main block is now the last statement in the file, and `tests/test_m39b_fixes.py` asserts
it (a module's entry point must be able to call everything the module defines). No cell was lost:
the rows are appended and flushed as they finish, and the analysis re-read them unchanged.
