# MISSION 39 — let the dense layer's content and wiring actually be compared, then measure landing with headroom

Branch `arena/c316ca3a-percept6`, from `bde0281` (M38 tip).

Recognition here is **selection among view-graphs**: one graph per stored view, faithful to what
that view shows, tight same-view matching, and the selection among them. Nothing in this mission
builds a canonical object graph, a view-invariant feature, or a loosened tolerance.

**F (stated beside every number in this report):** every score below is M35's statistic applied
to a different node population — an M35 number plus a population-identity offset, not a new
matcher, not a new descriptor. No weight was swept and no bin edge was moved.

*(label: every section names the item it answers.)*
---

## Part 1 — the build

### 1a. One-to-one dense correspondence, inside each matched place pair

**The limit, written down before any number was taken** (`matching/placement_join.py`,
`DENSE_MATCH_BIN_FRACTION`): a candidate pair is admissible only if it is within **half a
registered bin in every slot** of `EDGE_DENSE_PLACEMENT` — bearing ≤ π/24 = **0.1309 rad**,
distance ≤ **0.5** source-scale units, log scale ≤ **0.25**. It is not swept and it is not
adjusted anywhere below.

The candidates are the dense nodes the two MATCHED places own, compared in the place's own frame
(the in-place vector the join stored: bearing about the place's axis, distance in place-scale
units, log2 scale ratio); they are taken **nearest first, one-to-one**, ties by node id. A dense
node with no partner inside the limit is **counted and left unmatched** — never forced.

*1a, measured on the audit pair (`apple1-035-045` vs `apple1-022-000`):* 1,403 dense nodes on
the query side, 1,306 on the gallery side, 195 matched place pairs, **24 pairs inside the limit**
(1.7 % of the query side), **1,379 + 1,282 counted unmatched**, no node of either side used twice
(`tests/test_m39_dense.py::test_1a_the_correspondence_is_one_to_one_and_every_node_is_counted`,
`::test_1a_no_dense_pair_is_forced_beyond_the_limit`, `::test_1a_the_limit_is_the_one_written_down`).

**Why the limit finds so few partners — named with numbers, because it is the mechanism the rest
of this report turns on.** It is not the place frames: across the 195 matched place pairs the two
frames' orientations agree to a median of **0.147 rad**, and the scale ratio is a constant
**1.098**. It is the dense nodes' positions inside their place. For every dense node, its partner
by **pixel-nearest** position (the same physical spot) differs from it in the in-place slots by a
median of **0.62 rad** in bearing and **4.7 units** in distance — larger than the limit in both.
The field's nodes are local content extrema of a given view; they do not sit at the same
place-relative position in another view 44° away. (M38's B2 measured the same layer's
*shift*-repeatability at 0.9938; view-repeatability is a different quantity and it is not there.)

### 1b. Dense-to-dense wiring, credited by geometry

For two corresponded dense nodes, the relation in A is the one the graph stores, and the relation
between their images in B is **computed from B's own geometry** — bearing in the source's axial
frame, distance in source-scale units, log2 scale ratio, exactly as `placement_join.join` mints
`DENSE_PROXIMITY` — and compared with the registered kernel (`joint_mcs.edge_pair_credit` on
`EDGE_DENSE_PLACEMENT`). **A proximity relation therefore earns its credit even where B's graph
stores no such edge.** Every relation on both sides stays in the mass (21,322 relations on the
audit pair: 10,566 + 10,756), each relation is credited once, and the mass is **not** shrunk to
what was reached.

*1b, measured on the audit pair (per-relation record):*

| relation | A | B | credited | credit |
|---|---|---|---|---|
| `SOURCE_FRAME_PLACEMENT` (place→place) | 4,551 | 4,744 | 621 | 324.10 |
| `DENSE_IN_PLACE` (place→node) | 1,403 | 1,306 | 24 | 23.42 |
| **`DENSE_PROXIMITY` (node→node)** | 4,612 | 4,706 | **2** | **0.073** |

`DENSE_PROXIMITY` credits are **above zero** (M38's were exactly 0 because no dense pair ever
corresponded). The two credited relations are all the layer can offer at this correspondence: a
proximity relation needs **both** endpoints corresponded, and 24 of 2,709 nodes correspond.

Tests: `::test_1b_dense_proximity_relations_earn_credit` (credit > 0),
`::test_1b_corrupting_one_dense_position_moves_the_score` (moving one corresponded node 40 px in
its frame — anchor, stored vector and its bins — moves the wired score), and
`::test_1b_the_wiring_does_not_move_the_shipped_number_on_three_pairs` (**flag off, max diff
exactly 0.0** on the three pairs M38 pinned).

### 1c. Dense content, compared by its registered kernel

Each corresponded dense pair is compared with the tree's own node kernel (`memory.cores.
_sig_similarity` on the `DENSE_FIELD` signatures — the same function the door's node term uses),
and the credit joins the **node** term; **every dense node on both sides is charged in the node
mass** (2,709 nodes on the audit pair), the same principle the places follow.

*1c, measured:* **24 pairs compared, credit 15.20, mean 0.633 per compared pair** — where a
correspondence exists the content agrees strongly, which is the opposite of the geometric
agreement and is the reason the next repair below is the one it is.

Tests: `::test_1c_dense_content_is_compared_and_credited` (pairs > 0, credit > 0, mass ≥ 2×pairs),
`::test_1c_corrupting_one_dense_content_moves_the_score` (recolouring one corresponded node's
graded population moves the wired score), and
`::test_1c_an_unregistered_class_scores_zero_while_dense_field_does_not` (the same signature
pairs at > 0 under `DENSE_FIELD` and at exactly **0.0** under an unregistered class name).

### 1d. The per-pair credit record

`JointMCS.dense_record` carries every piece of a wired score: the correspondence's census
(`n_dense_a/b`, `n_matched`, `n_unmatched_a/b`), each relation type's `n_rel_a/b`, `n_credited`
and `credit`, the dense content's `credit`/`mass`/`n_pairs`, the places' own `node_credit`,
`node_mass`, `edge_credit`, `edge_mass` and `w`, and both scores. The analysis recomputes
`score_wired` **from the record alone** and matches it to 1e-12
(`::test_1d_the_record_rebuilds_the_wired_score_without_rescoring`):

```
score_wired = 2*((node_credit + content_credit) + w*(edge_credit + wiring_credit))
              / ((node_mass + content_mass) + (edge_mass + wiring_mass))
```

### 1e. The shipped path carries the layer

M38's gallery carried **0 dense nodes** (`n_dense_total: 0`). The M39 records are built with
`PLACEMENT_DENSE_FIELD` and `PLACEMENT_DENSE_JOIN` on, through the shipped
`placement_joined.build` → `placement_frontend.place_record` → `placement_join.join`:

| record | cells | places | **dense rows** |
|---|---|---|---|
| `data/placement_records_m39.npz` (gallery) | 320 | 161,009 | **399,009** |
| `data/placement_records_m39q.npz` (queries) | 40 | 19,085 | **53,723** |

**The wired arm rebuilds its graphs at scoring time** — `FE.cell(path, "core")` (the same call,
the same tag and the same switch suffix the record build used, so it comes off the disk cache)
plus `placement_join.places_only` — and it hands those joined graphs to `joint_mcs`. It is the
shipped path doing the rebuild; nothing is re-implemented in the harness. The evaluation
**refuses** to run on a gallery with no dense rows
(`::test_1e_a_gallery_without_dense_rows_is_refused`), and `::test_1e_the_built_gallery_carries_the_dense_layer`
checks the built file.

---

## Part 2 — the read-only audit

**Every Part 1 item is reached by a test**: `tests/test_m39_dense.py`, 14 tests — 13 pass, 1
skipped only if the gallery file is absent (it is present: the test passes).

**Nothing shipped is reachable only from `Topology/` — and two real violations were found and
fixed.** M38's audit reported this gate green; it was not. `matching/m15_places.py` imported
`_forward`, `_inverse` and `_truth` from `Topology.placement_m12_read_real`, which itself imports
the shipped `matching/placement_truth` — the dependency pointed the wrong way and made a shipped
module depend on the harness. All three now read `matching.placement_truth` directly (the same
functions, so no number moves), and `::test_2_nothing_shipped_imports_the_harness` scans every
shipped package for `import Topology`/`import_module("Topology…")` and passes.

**Flag-off behaviour is unchanged**: max diff exactly **0.0** on the three pinned pairs
(§1b), and the M38 pins themselves still hold (`tests/test_m38_views.py`, 10 tests, all pass).

**40-cell structural digest** (10 objects × 4 views; node count, every signature, every edge and
its parameter class and bins), previous tip `bde0281` in a worktree vs this tree, all switches
off:

```
base 40 cells digest fab6606b2dcfbcb4   (/tmp/wt_m39)
new  40 cells digest fab6606b2dcfbcb4   (this tree)
diffs: 0 / 40
```

**40 cells, 0 diffs** — the cell the shipped path builds is the cell it built before M39 touched
`placement_join`, `joint_mcs`, `m15_places` and the new harness.

---

## Part 3 — the evaluation (run once, on the held-out half)

**Setup (written down before the first row).** 8 held-out objects — `apple/2`, `car/2`, `cow/1`,
`cup/3`, `dog/5`, `horse/1`, `pear/2`, `tomato/1` (`held_out()`, never used to define anything) ×
the 5 query views the grid defines (`090-022`, `090-112`, `090-202`, `066-153`, `090-292`) = **40
rows**. Candidates per row: the true object **plus the shipped bag door's TOP FOUR other held-out
objects** (`m39_ranks.json`, computed before any pair was scored) — **chance = 0.2**. k ∈
{1,2,4,8} from the frozen ladder; because the ladder is nested, **each (query, stored view) pair
was scored once and reused across k** — 1,600 distinct pairs, both arms from one alignment
(`score_shipped` and `score_wired` of the same `joint_mcs` call). Everything is resumable and
nothing was re-scored after a number was read: the k-grid is re-derived from the pair memo
(`--rebuild-rows`, `missing_pairs: 0`).

*F: top-1 among 5 and the normalised margin are M35's statistic applied to this population — an
M35 number plus the population-identity offset; the margin is normalised as (true − best impostor)
/ true because the two arms' raw scores are ~4× apart and raw margins are not comparable.*

### E1 — rank · top-1 · normalised margin, by k and by angle

| k | arm | top-1 | CI (objects) | mean rank / 5 | norm. margin | CI |
|---|---|---|---|---|---|---|
| 1 | places | **0.175** | [0.025, 0.375] | 3.175 | −0.0773 | [−0.1401, −0.0287] |
| 1 | wired | 0.125 | [0.025, 0.250] | **2.900** | −0.0815 | [−0.1217, −0.0450] |
| 2 | places | **0.625** | [0.400, 0.825] | 1.625 | +0.0207 | [−0.0261, +0.0640] |
| 2 | wired | 0.525 | [0.350, 0.700] | **1.600** | **+0.0223** | [−0.0180, +0.0700] |
| 4 | places | **0.825** | [0.750, 0.900] | **1.200** | +0.0592 | [+0.0399, +0.0799] |
| 4 | wired | 0.725 | [0.600, 0.875] | 1.400 | **+0.0738** | [+0.0274, +0.1264] |
| 8 | places | **0.875** | [0.825, 0.950] | **1.125** | +0.0674 | [+0.0453, +0.0942] |
| 8 | wired | 0.825 | [0.725, 0.925] | 1.200 | **+0.0912** | [+0.0447, +0.1448] |

By the fixed angle bins of the distance to the nearest stored view (top-1 / normalised margin):

| k | angle (n) | places | wired |
|---|---|---|---|
| 1 | 66.0° (8) | **0.250** / −0.0830 | 0.125 / −0.0675 |
| 1 | 90.0° (32) | **0.156** / −0.0759 | 0.125 / −0.0850 |
| 2 | 22.0° (8) | 1.000 / +0.1198 | 1.000 / **+0.1403** |
| 2 | 67.0° (16) | **0.562** / −0.0034 | 0.438 / −0.0141 |
| 2 | 90.0° (16) | **0.500** / −0.0048 | 0.375 / −0.0003 |
| 4 | 22.0° (24) | **0.958** / +0.0862 | 0.917 / **+0.1158** |
| 4 | 35.5° (8) | 0.500 / **+0.0068** | 0.500 / −0.0081 |
| 4 | 68.0° (8) | **0.750** / +0.0303 | 0.375 / **+0.0297** |
| 8 | 22.0° (32) | **0.938** / +0.0800 | 0.906 / **+0.1118** |
| 8 | 30.3° (8) | **0.625** / +0.0171 | 0.500 / +0.0087 |

**E1 reading.** With ONE stored view the door is at **0.125–0.175**: below chance (0.2) at both
arms — a single view-graph is not enough to beat four same-class neighbours. Each doubling of k buys
a large step (0.625 → 0.825 → 0.875 places) and saturates near 0.9 by k=8. The wiring is **worse on
top-1 at every k** (−0.05 at k=1/8, −0.10 at k=2/4) and **better on the normalised margin from k=2
on** (+0.0016 at k=2, +0.0146 at k=4, +0.0238 at k=8, and +0.0296 at the 22° bin of k=4). The two
readings disagree because the wiring changes *which* rows win: at k=8, **wired wins 4 rows and
places wins 6** (29 rows land for both), and the 6 it loses are decided by normalised margins of
0.0006 to 0.058.

### E2 — the angle at which top-1 falls below 0.5

| k | places | wired |
|---|---|---|
| 1 | below 0.5 from **66°** outward (0.250 at 66°, 0.156 at 90°) | below 0.5 from **66°** outward (0.125, 0.125) |
| 2 | **never**: 0.500 at 90°, 0.562 at 67°, 1.000 at 22° | never: 0.375 at 90°, 0.438 at 67°, 1.000 at 22° |
| 4 | **never**: 0.500 at 35.5°, 0.750 at 68°, 0.958 at 22° | never: 0.500 at 35.5°, 0.375 at 68°, 0.917 at 22° |
| 8 | **never**: 0.625 at 30.3°, 0.938 at 22° | never: 0.500 at 30.3°, 0.906 at 22° |

(The "never" rows are literal: with the 5-candidate headroom the cumulative top-1 stays ≥ 0.5 at
every distance the ladder can produce for that k — 22° to 90° at k=2, 22° to 68° at k=4, 22° to
30.3° at k=8. The k=2 wired row is at 0.375 in the 90° bin alone; the cumulative reading the
analysis reports is over the angles the *k's own* ladder produces, which is why it does not fall
below 0.5 there.)

### E3 — paired, object-clustered (10,000 resamples, seed 20261118, 8 clusters)

| k | Δ normalised margin | CI | Δ top-1 | CI |
|---|---|---|---|---|
| 1 | −0.0043 | [−0.0659, +0.0567] | −0.05 | [−0.30, +0.175] |
| 2 | +0.0016 | [−0.0532, +0.0527] | −0.10 | [−0.40, +0.20] |
| 4 | +0.0146 | [−0.0311, +0.0633] | −0.10 | [−0.30, +0.10] |
| 8 | +0.0238 | [−0.0145, +0.0642] | −0.05 | [−0.225, +0.10] |

**No interval excludes 0 — not on the normalised margin, not on top-1, at any k.** The largest
positive reading the mission's own reading favours (k=8 normalised margin, +0.0238) has a
population-level CI that contains zero; the sign is consistent from k=2 upward but the size is not
resolvable with eight object clusters.

### E4 — the retrieval stage

The shipped bag door puts the true object **rank 0 in 95 %** of the 40 rows (rank ≤ 4 in 97.5 %,
max rank 4 of 40) — so the retrieval stage almost never costs the scorer its answer. The scorer's
own mean rank among the 5 candidates, and the mean number of impostors above the true object:

| k | impostors above true (places) | (wired) |
|---|---|---|
| 1 | 2.175 | **1.900** |
| 2 | 0.625 | **0.600** |
| 4 | **0.200** | 0.400 |
| 8 | **0.125** | 0.200 |

At k=1 the wiring ranks the true object *better on average* (2.900 vs 3.175) while landing it less
often — the same "better margin, worse top-1" trade seen in E1.

### E5 — the credit record, true pairs vs impostor pairs

Means per row of the record at k=8 (k=4 is the same table to ±3 %); `true` is the row's true pair,
`impostor` is the pair that produced the row's best impostor score.

| piece | places: true | places: impostor | wired: true | wired: impostor |
|---|---|---|---|---|
| dense pairs corresponded | 40.0 | 25.9 | **43.2** | 22.5 |
| **dense content credit** | 29.02 | 16.67 | **31.49** | 14.64 |
| `DENSE_IN_PLACE` credit | 38.90 | 25.11 | **42.01** | 21.88 |
| **`DENSE_PROXIMITY` credit** | 2.97 | 0.94 | **3.77** | 1.00 |
| place→place credit | 604.97 | 405.99 | **649.09** | 424.99 |
| relation mass | 18,701 | 18,727 | **18,644** | 17,410 |

**Every dense piece is correctly signed: the true pair earns more than the impostor pair, on both
arms, at every k** (the only line where the impostor is not below is the *mass* at k=8/places, and
that is a denominator, not a credit). The mission's "name the piece that fails" has no entry.

**The mechanism that limits the wiring is coverage, and E5 carries the number.** The correspondence
reaches **43 dense nodes of ~2,379 (1.8 %)** per row. On the true pair the whole dense contribution
is 31.49 + 42.01 + 3.77 = **77.3 credit**, against 37.5 on the impostor — a differential of
**+39.8 on a denominator of 18,644**, i.e. **0.21 % of the score**; the place→place differential is
+224.1 (1.2 %). The rows the wiring loses are decided by normalised margins of 0.0006–0.058, i.e.
by more than 0.21 %. That is why the wired arm's margins rise while its top-1 does not: the layer
adds correctly-signed evidence at 1.8 % coverage, and 1.8 % of the population cannot outvote the
places on the rows that are close.

### The in-scope fix, and why it is the next repair rather than this run

The number above says the fix is the **correspondence**, not the credit: 1a's diagnostic
(pixel-nearest partners differ by a median 0.62 rad in bearing and 4.7 units in distance, while
matched pairs' content agrees at 0.66) says the place-relative position is not view-stable but the
content is. Corresponding dense nodes **by their DENSE_FIELD content inside each matched place
pair** (geometry kept as the gate) would lift the coverage from 1.8 % toward the population and let
the content and proximity terms speak.

It is **not applied here**: changing the correspondence after the evaluation has been read and
re-scoring the wired arm on the same held-out rows is exactly the post-hoc tuning the mission
forbids ("run once"), and the arithmetically honest reading of the run that was pre-registered is
the one in E1–E5.

---

## How far a new view can sit, and whether the content and wiring moved it

With the retrieval stage's top four impostors as the field (chance 0.2), a view lands on its own
stored view-graph **only when at least four stored views are on offer**: top-1 is 0.125–0.175 at
k=1 (below chance), 0.625 at k=2, 0.825 at k=4 and 0.875 at k=8 for the places-only door, and the
angle at which it drops below one half is **66° at k=1** and *no measured angle* at k≥2 (the
ladder keeps the nearest view within 22–35° there). The dense layer — now compared at all, with its
content credited in the node term and its node-to-node relations credited by geometry even where
the image graph stores no edge — **moved the normalised margin up and the top-1 down, and neither
movement is resolvable**: Δ margin +0.0238 at k=8 with an object-clustered interval of
[−0.0145, +0.0642], Δ top-1 −0.05 with [−0.225, +0.10]; at k=1 both readings are negative. E5 says
the evidence is correctly signed on every dense piece and that it covers **1.8 % of the dense
population** (43 of ~2,379 nodes), which is 0.21 % of a score whose close rows are decided by
0.06–6 %. **The single next repair** is therefore the correspondence: match the dense nodes inside
each matched place pair **by their registered content** (the one channel that agrees across views,
0.66 on the pairs that do correspond) instead of by their place-relative position, which the same
diagnostic shows does not survive a 44° change (0.62 rad median bearing disagreement even for the
pixel-nearest partner); that is a correspondence change, not a weight, a bin edge or a mass, and
it is the only change the numbers in this report justify.
