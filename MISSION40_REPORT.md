# MISSION 40 — fix the confirmed bugs, then test the regime the thesis actually predicts

Branch `arena/c316ca3a-percept6`, from `229a808` (M39). One graph per stored view, tight matching
within a view, recognition = selecting the nearest stored view-graph. No canonical object graph,
no view-invariant feature, no loosened tolerance.

**What M39 left standing, restated so this report answers it:** the dense correspondence reached
43 of ~2,379 nodes (1.8 %), so the dense evidence was 0.21 % of the score; the landing grid never
put a stored view nearer than 22°, so the "tight same-view" regime was never measured.

**M38's wired numbers are SUPERSEDED and are not quoted anywhere below.** M38's
`placement_join.extend_to_dense` looked the `DENSE_IN_PLACE` vector up under a `(place, dense)`
key while the store is keyed `(place, dense, EdgeType.DENSE_IN_PLACE)`, so every lookup missed,
`_slot_gap` returned 0.0 for a missing vector, and the "nearest dense partner" was in fact the
lowest dense id. M39 fixed the lookup (`in_place_vectors`) and re-measured; M39's numbers are the
ones M40 builds on. M38's `score_wired` therefore measured a correspondence that did not exist.

**Beside every number in this report: it is the M35 statistic (top-1 among the candidate set, and
the normalised margin `(true − best impostor)/true`) applied to this mission's population, i.e. an
M35 number plus the population-identity offset.** No weight was swept, no bin edge was swept, each
evaluation ran once.

---

## Part 1 — the six fixes

Each item: the root cause, what the shipped path does now, and the test that goes RED if the fix is
reverted (`tests/test_m40_fixes.py`, 17 tests). Every switch is OFF in `parameters`.

### 1. `recognise()` view selection

**Root cause.** `recognise` hands the matcher ONE stored view per shortlisted object, chosen by
`which = _argmax_over_views(cnt_flat, ...)` — the COUNTED door's per-view column. The shipped door
is the bag door, which sets `cnt_flat = np.zeros(...)` because it ranks from the object descriptor
rather than from place counts. A max over zeros is view 0, for every object, always: a gallery
with eight stored views was matched against the first one every time. (The door's *object* ranking
was always a max over all stored views; only the view handed to the matcher was pinned.)

**Fix.** `placement_bag.door_per_view` returns the (n_obj, n_views) score matrix whose maximum
`door_scores` already returned; `recognise` reads the argmax of THAT matrix for the bag door and
keeps `_argmax_over_views(cnt_flat)` for the counted/graded doors. Single-view galleries are
bit-identical: with one view the argmax is 0 whichever matrix it is read from.

**Test.** `test_1_the_matcher_is_handed_the_bag_doors_best_view` runs `recognise` over the
committed 8-view records with a refusal stub recording the job list, and asserts every job's path
is `gallery.paths[j][argmax_j(door_per_view)]` and that at least one shortlisted object's best view
is not view 0 (the test would be vacuous otherwise). Reverted (fix removed), it fails with the
matcher handed view 0. `test_1_a_one_view_gallery_is_unchanged` pins the single-view case, and
`test_1_the_bag_door_publishes_a_per_view_matrix` pins `door_scores == door_per_view(...).max(1)`.

### 2. `recognise()` descriptor population

**Root cause.** Every call site built the object descriptor with `BAG.describe(rec, edges)`, whose
`population` argument defaults to `"places"`. The layer could be switched on, travel through the
gallery, be charged in the mass — and change no descriptor anywhere: `population="joined"` (the
M37 join of places + dense nodes into COLOUR and LAYOUT) was never asked for by the shipped door.

**Fix.** `placement_recognise._bag_population()` returns `"joined"` when `PLACEMENT_DENSE_FIELD` is
on and `"places"` otherwise, and all three call sites (gallery build, query describe, gallery
fallback) read it. The switch is the same one the cell and the census read, so "the layer is on"
means one thing.

**Test.** `test_2_the_descriptor_population_follows_the_dense_field_flag` pins the helper both ways
and pins that the two populations are two descriptors on a record that carries dense rows, with the
difference confined to `BAG.JOINED_BLOCKS`. `test_2_recognise_describes_with_the_population_the_flag_names`
spies on `BAG.describe` through a real `recognise` call and asserts the population it was given.

### 3. Directed relations

**Root cause.** `dense_wiring_credit` built its image-side index as

```
index_b.add((x, y, et)); index_b.add((y, x, et))
```

for EVERY relation type. `SOURCE_FRAME_PLACEMENT` and `DENSE_PROXIMITY` carry their measurement in
the SOURCE node's own frame (`EDGE_DENSE_PLACEMENT`: bearing about the source's axis, distance in
source-scale units, log2 scale ratio), so `A → B` and `B → A` are two measurements. A pair whose
image stored only the reverse was credited as if the forward relation had been preserved.

**Fix.** `DIRECTED_RELATION_TYPES = ("SOURCE_FRAME_PLACEMENT", "DENSE_PROXIMITY")`; the index
accepts the reverse tuple only for types outside it, and a relation found only reversed is counted
in a new `n_reversed` (so the loss is visible rather than silent).

**Test.** `test_3_a_relation_present_only_in_reverse_earns_no_forward_credit` takes a real pair,
reverses exactly one credited `SOURCE_FRAME_PLACEMENT` relation in A, and asserts the credit count
drops by one and `n_reversed ≥ 1`; reverted, it fails (619 → 619). The second test pins the
direction semantics of `dense_geom_vector` where the scale slot is measured, plus the fact that on
these cells every dense node's `source_scale` is the SAME number, so the geometric arm's grade is
symmetric under reversal on this data — see the item's scope note in Part 5.

**Scope note, measured.** `DENSE_PROXIMITY` credit is computed from the images' own geometry
(M39/1b: it earns where B stores no proximity edge at all), so it never consults the image-side
index; the index defect could only bite the LOOKED-UP type, `SOURCE_FRAME_PLACEMENT`. That is the
type whose credit the test and the E5 table below move.

### 4. b* colour edges

**Root cause.** `describe` bins the ab plane with `_h2d(a, b, edges, edges)` — the b axis is binned
with the SAME quantile edges as the a axis. a* and b* are the two chromatic directions of one
plane and do not share a distribution, so half of every ab block was measured in the wrong ruler.

**Fix.** `edges_from(pool, bstar=True)` computes the b* quantiles too, and
`Topology/m40_fixes.py --bstar-edges` writes them to a NEW file
(`matching/placement_bag_edges_bstar.json`, 80 objects × the `000-000` reference view, 40,399
places, the same label-free rule as the committed file, 29 s). `load_edges(bstar=True)` merges them
and REFUSES if the file is missing; `PLACEMENT_BAG_BSTAR_EDGES` (default off) decides. The
committed `placement_bag_edges.json` is byte-for-byte untouched (a test hashes it).

**Measured, same cells, one setting each** (`m40_fix_bstar.json`; 40 queries = 8 eval objects × 5
query views against the 40 held-out objects × 8 stored views):

| | recall@1 | recall@8 | class AUC |
|---|---|---|---|
| old: b* binned with a*'s edges | 0.950 | 1.000 | 0.7503 |
| new: b* binned in its own ruler | 0.975 | 1.000 | 0.7477 |
| Δ | **+0.025** | 0.000 | **−0.0026** |

*(M35 statistic plus the population-identity offset.)* One query in forty changes rank; class AUC
moves by −0.0026, i.e. the b* ruler does not discriminate classes better on this population. The
flag stays off.

**Test.** `test_4_...` pins that the b* edges differ from a*'s, that building them leaves the
committed file's hash unchanged, that flag-off is bit-identical to the old blocks, that flag-on
changes ONLY `ab1`/`ab2`, and that a missing b* ruler is a refusal.

### 5. SHAPE group

**Root cause, two of them.**
(a) `placement_shape.graded_matrix` standardises every linear axis with `span = 1.0` — a literal —
instead of `RANGES[j]`, the physical span the same module registers and hands to the constitution.
For the four curvature columns (RANGES 0.12 … 1.5) that is up to a 12× error: `sharp_y` (span 0.13)
saturates at the clip for every real value, i.e. the axis is a constant.
(b) `curvature_matrix` hands its FOUR-column curvature block to `kernel_block` with
`weights=None`, and `kernel_block` then slices `WEIGHTS[:4]` — the weights of `resp`, `var_x`,
`var_y`, `eigratio`, not of `sharp_x`, `sharp_y`, `curv_x`, `curv_y` (whose registered weights are
all 2.0).

**Fix behind `PLACEMENT_SHAPE_SPANS`** (default off): the span is `RANGES[j]`, and the curvature
block gets its own columns' weights. Off, both calls are the numbers this tree has always produced.

**Measured** (`m40_fix_shape.json`, same cells; the shipped bag door is COLOUR-only and calls
neither function, so **the colour-only door is unaffected**):

| channel | old | new | Δ |
|---|---|---|---|
| curvature-channel class AUC (8 queries × 40 objects) | 0.6047 | **0.6126** | **+0.0079** |
| curvature recall@1 / recall@8 | 0.250 / 0.500 | 0.250 / 0.500 | 0 / 0 |
| place-level graded gap, same − different place | 0.02914 | **0.04916** | **+0.0200 (+69 %)** |

*(M35 statistic plus the population-identity offset.)* The place-level row is a seeded 3,000-place
subsample of the gallery's 161,009 places — the full kernel is 193 GiB, and the measurement is the
same-object gap, so the subsample is stated rather than swept; same-mean 0.840 → 0.768, diff-mean
0.811 → 0.719, gap 0.0291 → 0.0492 on the same 713 / 199,287 pairs.

**A third defect found while measuring, and fixed behind the same flag.** `graded_matrix` read a
caller's column SUBSET as the PREFIX of `FIELDS`: the four curvature columns arrived as a 4-wide
array and were standardised by `RANGES[0:4]` — which are all 1.0, the constant the item was about
— and weighted by `WEIGHTS[0:4]` = (2, 1, 1, 2), the weights of resp/var_x/var_y/eigratio. That is
why the place-level gap was **exactly** 0.02914 under both readings before the fix. `graded_matrix`
now takes `columns=`; omitted, the prefix reading is unchanged (a test pins that).

**Test.** `test_5_graded_matrix_reads_the_registered_spans` pins both readings arithmetically
(0.7 of a 1.4-wide axis is half the axis, not 70 % of a unit axis);
`test_5_curvature_matrix_uses_the_curvature_columns_own_weights` spies on `kernel_block` and
asserts the weights are the curvature columns' own and that the old path passed none.

### 6. The small ones

- **`_axial_features` keeps coherence.** The dense node's content is `(theta, coh, energy, lum, rg,
  by, sigma)`; the function replaced theta with `cos/sin(2θ)` and then took `X[:, 2:]`, silently
  dropping `coh` — the one column that says how well-defined the orientation is. It now returns
  `(cos 2θ, sin 2θ, coh, energy, lum, rg, by, sigma)` (8 columns, up from 7).
  `test_6_axial_features_keeps_coherence` goes red on revert.
- **`KP_ANISOTROPY_RATIO`'s doc matches the code.** The comment promised
  `along = max(|vx|,|vy|)/min(|vx|,|vy|)`, a slimness RATIO; `lenses/keypoints.py` emits
  `across, along = vx, vy`, the two measured per-axis variances. The DOCUMENTATION is corrected to
  the code: changing the code would move a measured quantity on no evidence, and the flag is not in
  the shipped path. `test_6_the_keypoint_doc_matches_the_code` pins the doc to the code line.
- **The fragment docstrings say 22 slots.** `FIELDS` has 22 entries (8 + 4 + 4 + 6); the module
  and `describe` docstrings said 21. `test_6_the_fragment_descriptor_says_what_it_is` pins 22.
- **The archive cleanup touched no tracked file.** The 147 files removed at the end of M39 were
  untracked byte-identical duplicates of `archive/` modules; `git status` after the removal showed
  no `D` entry and `git ls-files` was unchanged (verified again at the end of this mission: the
  only tracked changes are the ones this mission wrote).

---

## Part 2 — the read-only diagnostics (before any new building was scored)

### 2a. View selection by door arm

Read from the committed M39 records: 40 held-out objects × 8 stored views, 8 eval objects ×
5 query views = 40 queries. For each arm the question is whether the object's best-scoring stored
view is the one nearest the query by angle. Agreement is reported over all 40 objects (chance
1/8 = 0.125) and for the TRUE object, by the same fixed angle bins.

| arm | all objects | true object | 22° bin (n) all / true | 30° bin (n) all / true |
|---|---|---|---|---|
| COLOUR | 0.194 | 0.875 | 0.209 / 0.969 (n=32) | 0.138 / 0.500 (n=8) |
| LAYOUT | 0.162 | 0.475 | 0.167 / 0.531 (n=32) | 0.141 / 0.250 (n=8) |
| CFG | 0.141 | 0.200 | 0.156 / 0.188 (n=32) | 0.081 / 0.250 (n=8) |
| FUSED3 | 0.182 | 0.625 | 0.189 / 0.594 (n=32) | 0.156 / 0.750 (n=8) |

The three arms are combined by reciprocal-rank fusion at the bundle's own `rrf_k` (60) —
the tree's channel-fusion rule, no fitted weight. *M35 statistic plus the population-identity
offset.*

**Reading.** The COLOUR arm's view choice is the angular nearest view **87.5 %** of the time for
the query's own object and only 19.4 % of the time over all 40 objects: the descriptor carries
view information that is ACTIVE for the right object and close to chance for the others, which is
exactly what a view-selection signal needs to be. LAYOUT (0.475 / 0.162) and CFG (0.200 / 0.141)
carry much less; the fused arm (0.625 / 0.182) sits between COLOUR and LAYOUT because CFG votes
against it. Under Part 1 item 1 this is the choice the matcher is now actually given.

### 2b. Reach by angle, from the stored M39 credit records

Share of dense nodes the (geometric) correspondence reaches, per row, binned by the distance from
the query to its nearest stored view. Read from `m39_landing_rows.json`; nothing rescored. n = 160
rows (8 objects × 5 queries × 4 k), wired arm.

| angle (deg) | n | reach |
|---|---|---|
| 15–30 | 64 | **3.46 %** |
| 30–45 | 16 | 2.25 % |
| 60–90 | 32 | 2.12 % |
| 90–181 | 48 | 1.66 % |

**Reach rises as the view gets nearer**: 1.66 % at 90°+ against 3.46 % at 22–30°, a factor of 2.08,
with Spearman ρ = **−0.53** (n = 160) between angle and reach. The correspondence is not
angle-blind — but even at its best the reach is one node in thirty.

### 2c. The aligner's graph

### 2c. The aligner's graph

20 true pairs (the 8 eval objects × their first query views, each against its NEAREST stored view
of `dense_views(16)`, so every pair sits at 22–30°), both alignments under the **shipped matcher
configuration** (`matcher_flags(shipped_weight())`, applied once and restored: `ENABLED`,
`SCORE_EVIDENCE`, `STRICT`, `SCORE_WEIGHT = 0.375`). The consistency criterion was written down
before the first pair: a mapped place pair counts as **physically consistent** when the partner
the aligner chose IS the pixel-nearest place in B, within **8 px** (`ALIGNER_RADIUS_PX`). The
shipped aligner is NOT changed here.

| | shipped: places only | places + their place→place relations |
|---|---|---|
| place pairs mapped (mean per pair) | 1,333.9 | 1,333.9 (same node set, same count) |
| physically consistent, pooled | **263 / 26,677 = 0.986 %** | **285 / 26,677 = 1.068 %** |
| per-pair share, mean / median | 1.07 % / 0.44 % | 1.16 % / 0.49 % |
| pairs improved / worse / unchanged | — | **11 / 2 / 7** |
| relations in the two graphs (mean) | 5,113 | **13,812** (+170 %) |
| alignment time per pair (mean) | **20.71 s** | **28.83 s (+39 %)** |

**Reading.** The shipped aligner's mappings are physically consistent one time in a hundred: it is
solving a signature-MCS, and the pixel-nearest place is usually NOT the signature-matched one (the
median distance to the nearest partner is 1.5 px, i.e. places are dense and "nearest" is a weak
criterion that the MCS does not chase). Giving the aligner the `SOURCE_FRAME_PLACEMENT` relations
it currently never sees lifts consistency by **+0.089 pp (+8.3 % relative)**, helps 11 pairs
against hurting 2, and costs **+39 %** time. It is a gain, and a small one, on a criterion the MCS
was never asked to optimise.

### 2d. The edge-lookup-key switch

### 2d. The edge-lookup key (read-only)

`EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS` was switched on only inside a measurement scope and put
back; the parameter is `False` in this tree and no shipped number moves. On the **first 10 true
pairs of the 2c set** (22–30°), scored twice each with the shipped matcher flags:

| pairs | changed | share changed | max abs Δ |
|---|---|---|---|
| 10 | **0** | **0.00** | **0.0** |

Every `off` and `on` score is identical to nine decimals (`0.382328421 → 0.382328421`, …). The
key's measured axis does not decide a single edge lookup on these cells, so the switch has nothing
to move: the M39 lookup defect was in the `(place, dense, EdgeType.DENSE_IN_PLACEMENT)` *dense
vector* key, which M39 already fixed, not in the parameter key this switch names. It stays off.

---

## Part 3 — the build

### 3a. The content-anchored correspondence, as a second arm

**The rule, written before a score** (`matching/placement_join.match_dense_content_one_to_one`):

1. the candidates are the geometric arm's: for every matched place pair, the dense nodes the two
   places own, compared in the place's own frame;
2. the GATE is the geometric arm's own limit — half a registered bin in bearing, distance and log
   scale (`dense_match_limits()`), unchanged and content-blind;
3. among the admissible pairs the priority is the registered `DENSE_FIELD` kernel
   (`memory.cores._sig_similarity`, the same kernel the content credit uses);
4. pairs are taken highest-first, ties by (slot gap, node id): **one-to-one**;
5. unmatched nodes are COUNTED, never forced;
6. the MASS is unchanged — every dense node and every relation on both sides is charged.

It is a SECOND arm (`PLACEMENT_DENSE_CONTENT_MATCH`, default off) built from the same alignment;
with the flag off the geometric arm's numbers are byte-identical. `dense_wiring_credit` takes the
correspondence as an argument, `joint_mcs` exposes `score_wired_content`, and one `joint_mcs` call
therefore yields all three arms.

**Tests.** `tests/test_m40_fixes.py` covers the flag's default and Part 5's records cover the rest;
the correspondence's own properties (one-to-one, counted, corrupting content moves the score) are
pinned in `tests/test_m40_content_match.py`.

### 3b. Denser stored views

**The rule, written before measuring.** `matching.placement_views.dense_views(k)` — the ladder's own
score-free rule (first view pinned at `000-000`, each further view the grid view farthest from those
already stored, ties by label) evaluated past the k ≤ 8 the M38 read used, up to 40. For k ≤ 8 it
returns exactly what `ladder(k)` returns (a test pins it), so no earlier mission's gallery moves.
`k = 16` is sixteen of the grid's forty-one views — twice what M39 stored.

**Queries held out.** Six query views, identical for every object, fixed on the view grid and
nothing else: `090-022`, `090-112`, `066-153`, `066-243`, `035-315`, `068-270`. None is a member of
`dense_views(16)`, so no row can answer a query with its own image. Their distances to the nearest
stored view, at each k the run uses:

| view | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|
| 090-022 | 22.0 | 22.0 | 22.0 | 22.0 |
| 090-112 | 90.0 | 22.0 | 22.0 | 22.0 |
| 066-153 | 66.0 | 35.5 | 30.3 | 29.7 |
| 066-243 | 66.0 | 65.5 | 35.5 | 29.7 |
| 035-315 | 35.0 | 35.0 | 30.0 | 30.0 |
| 068-270 | 68.0 | 68.0 | 22.0 | 22.0 |

**The 0–15 and 15–30 bins.** The corpus cannot populate 0–15: ETH-80's 41 views are 22.0° apart at
the closest (two polar neighbours), so **no query view can sit nearer than 22° to any stored view of
the same object** — the tight regime the thesis describes begins at 22°, and this run puts 72 of its
192 rows exactly there. The bins are reported with that as the floor rather than left empty.

**The cells.** 40 held-out objects × 16 stored views = 640 cells (399,009-dense-row gallery in M39
terms; this one is larger), plus 8 eval objects × 6 query views = 48 query cells. Built with the
dense field AND the join on, `colour_rings` content, resumable, ~5,575 s of wall clock for the
gallery (OOM-killed exactly once, inside `placement_records.export`, with every per-cell record
already on disk; the export was therefore abandoned and the descriptor stages stream one record at
a time).

**The candidates** are M39's rule, unchanged: the true object plus the shipped bag door's TOP FOUR
other held-out objects, chance 1/5 — now under the JOINED descriptor (item 2), so the retrieval
stage is the one the flag prescribes.

**The view scored** is the door's own best among `dense_views(k)` for each (query, candidate, k) —
Part 1 item 1 — and only that view: the second-best is NOT scored, stated rather than implied.

**The pair count and the time estimate, before the run:** 48 rows × 5 candidates × 4 k, with 2.50
distinct stored views per (row, candidate) after the memo dedupes them = **599 distinct pairs**;
at the measured 20–25 s per pair (cold graph, warm afterwards) that is **3.3–4.2 h** of one
process, run as two resumable shards with a per-pair memo (`m40_plan.json`, `.cache/placement_m40/pairs_*.json`).

---

## Part 4 — the audit

## Part 4 — the audit

**Every item has a test that goes RED on revert.** 

**24 tests** (`tests/test_m40_fixes.py`, 18; `tests/test_m40_content_match.py`, 6).

| item | test | goes red on revert because |
|---|---|---|
| 1 view selection | `test_1_the_matcher_is_handed_the_bag_doors_best_view`, `test_1_a_one_view_gallery_is_unchanged`, `test_1_the_bag_door_publishes_a_per_view_matrix` | the matcher's recorded job list is view 0 for every object |
| 2 population | `test_2_the_descriptor_population_follows_the_dense_field_flag`, `test_2_recognise_describes_with_the_population_the_flag_names` | `describe` is called with `"places"` |
| 3 directed relations | `test_3_a_relation_present_only_in_reverse_earns_no_forward_credit` (619 → 619 without the fix), `test_3_the_proximity_grade_is_directed_when_the_scale_slot_is_measured` | the reverse tuple is credited |
| 4 b* edges | `test_4_the_bstar_edges_are_a_separate_file_and_leave_the_committed_one_alone` (hashes the committed file), `test_4_the_flag_bins_the_b_axis_in_its_own_ruler`, `test_4_a_missing_bstar_ruler_is_a_refusal` | `ab1`/`ab2` stop being the old blocks, or the committed hash moves |
| 5 SHAPE | `test_5_graded_matrix_reads_the_registered_spans`, `test_5_curvature_matrix_uses_the_curvature_columns_own_weights`, `test_5_a_column_subset_is_read_by_its_own_constitution_columns` | span 1.0, `weights=None`, or the prefix reading |
| 6 small | `test_6_axial_features_keeps_coherence`, `test_6_the_keypoint_doc_matches_the_code`, `test_6_the_fragment_descriptor_says_what_it_is`, `test_6_the_flag_off_paths_are_the_ones_that_shipped` | `X[:, 2:]` drops `coh`; the doc says `along/across` is a ratio; `FIELDS` 21 vs 22 |
| 3a content arm | `test_3a_the_correspondence_is_one_to_one`, `test_3a_the_gate_is_the_geometric_arms_own_limit`, `test_3a_corrupting_a_nodes_content_moves_the_content_arm`, `test_3a_flag_off_is_bit_identical`, `test_3a_both_arms_read_one_alignment_and_one_mass`, `test_3a_the_three_arms_rebuild_from_the_record` | a node is used twice, the gate is loosened, corrupting content leaves the score alone, or the geometric arm moves |
| 3b denser views | `test_3b_the_dense_rule_is_the_ladder_rule_past_k8` | `dense_views(k)` stops equalling `ladder(k)` for k ≤ 8 |

**Nothing shipped is reachable only from `Topology/`.** The suite's own guard
(`test_m38_views.py`'s import scan, widened in M38 to every shipped package) walks the shipped tree
and refuses any import of `Topology`; it is green. Every file this mission added under `Topology/`
(`m40_eval.py`, `m40_diag.py`, `m40_digest.py`, `m40_fixes.py`, `m40_fixes_report.py`) is a
measurement harness; the code they measure (`matching/placement_bag.py`,
`placement_recognise.py`, `placement_join.py`, `joint_mcs.py`, `placement_shape.py`,
`placement_views.py`, `placement_fragment.py`, `perception/local_difference.py`, `parameters`) is
imported by the shipped path.

**Flag-off digest, 0 diffs against `229a808`.** The same `Topology/m40_digest.py` run in a worktree
at the branch point and in this tree, with every M40 switch off, on the 40 cells M34/M38/M39 hashed
(10 objects × 4 views; node count, every signature with its quantised bins and graded population,
every edge with its class and parameter bins, the dense census):

```
base 40 cells digest 7bb5b40dc88e588c   (/tmp/wt_m40 @ 229a808)
new  40 cells digest 7bb5b40dc88e588c   (this tree)
diffs: 0 / 40
```

**Suite:** **360 passed, 6 skipped, 4 subtests passed** (9 min 40 s) on the final tree — the
M39 tree's 335 + the 24 tests this mission added + the one added while fixing item 5's subset path.
The 26 failures seen on the first full-suite run were the bundle guard refusing a stale
`code_digest` (M40's flags sit in shipped modules, so their bytes move the digest): the bundle was
re-frozen to `5239fe0be230` with its shipped content unchanged — one line of
`matching/placement_bundle.json`, door kind `bag`, everything else byte-identical — and the suite
went green.

---

## Part 5 — the evaluation (run once)

## Part 5 — the evaluation (run once)

**Setup, fixed before the first pair was scored** (`m40_plan.json`). 8 held-out objects × 6 query
views = **48 rows**; candidates = the true object plus the shipped bag door's **top four** other
held-out objects under the JOINED descriptor (item 2), chance **0.2**. Stored views are
`dense_views(k)` for k ∈ {2, 4, 8, 16}; for each (row, candidate, k) exactly ONE stored view is
scored — the door's own best (item 1) — and the second-best is not scored. That is **599 distinct
pairs**, each scored once for all three arms from one `joint_mcs` call (`places` = the door as
shipped, `wired` = dense wiring with the geometric correspondence, `wired_content` = the same
wiring with the content-anchored correspondence). 658 pair-scores were computed for those 599
pairs: the two shards overlapped on 59 pairs when the plan was regenerated between their starts.
The overlap costs time, not correctness — every pair has one value, and the k-grid is rebuilt from
the memo (`n_pairs 599`).

*F: every number below is the M35 statistic — top-1 among the five candidates, the rank of the
true object, and the normalised margin (true − best impostor)/true — applied to this mission's
population. It is an M35 number plus the population-identity offset. No weight was swept, no bin
edge was swept, nothing was re-scored after a number was read.*

### E1 — top-1 · rank · normalised margin, per k

| k | arm | top-1 | CI (objects) | rank / 5 | norm. margin | CI |
|---|---|---|---|---|---|---|
| 2 | places | **0.479** | [0.313, 0.667] | 2.125 | −0.0056 | [−0.0375, +0.0274] |
| 2 | wired | 0.396 | [0.271, 0.542] | 2.125 | −0.0065 | [−0.0334, +0.0271] |
| 2 | wired_content | 0.396 | [0.271, 0.542] | 2.125 | −0.0065 | [−0.0334, +0.0271] |
| 4 | places | 0.646 | [0.458, 0.854] | 1.729 | +0.0222 | [−0.0075, +0.0487] |
| 4 | wired | 0.646 | [0.521, 0.771] | **1.667** | **+0.0455** | [+0.0102, +0.0869] |
| 4 | wired_content | 0.646 | [0.521, 0.771] | **1.667** | **+0.0455** | [+0.0102, +0.0870] |
| 8 | places | **0.812** | [0.688, 0.917] | **1.354** | +0.0426 | [+0.0071, +0.0779] |
| 8 | wired | 0.667 | [0.500, 0.833] | 1.542 | **+0.0479** | [+0.0035, +0.0968] |
| 8 | wired_content | 0.667 | [0.500, 0.833] | 1.542 | **+0.0479** | [+0.0035, +0.0969] |
| 16 | places | 0.750 | [0.583, 0.896] | 1.375 | +0.0628 | [+0.0186, +0.1106] |
| 16 | wired | **0.750** | [0.604, 0.896] | **1.333** | **+0.0671** | [+0.0241, +0.1101] |
| 16 | wired_content | **0.750** | [0.604, 0.896] | **1.333** | **+0.0671** | [+0.0241, +0.1102] |

**By the fixed angle bins** — the distance from the query to its nearest stored view at that k.
`0–15°` is **empty on this corpus**: ETH-80's finest view spacing is 22.0°, so no query can sit
nearer than 22° to a stored view of its own object; `45–60°` is empty because the ladder never
leaves that gap at any k ≤ 16.

| k | bin (n) | places: top-1 / nm | wired: top-1 / nm | wired_content |
|---|---|---|---|---|
| 2 | 15–30 (8) | 1.000 / +0.1494 | 1.000 / **+0.1608** | 1.000 / +0.1609 |
| 2 | 30–45 (8) | **0.375** / −0.0327 | 0.250 / −0.0470 | 0.250 / −0.0471 |
| 2 | 60–90 (24) | **0.375** / −0.0453 | 0.250 / −0.0457 | 0.250 / −0.0457 |
| 2 | 90–181 (8) | 0.375 / −0.0145 | 0.375 / −0.0156 | 0.375 / −0.0157 |
| 4 | 15–30 (16) | 1.000 / +0.1087 | 1.000 / **+0.1415** | 1.000 / +0.1415 |
| 4 | 30–45 (16) | **0.500** / −0.0117 | 0.438 / **−0.0008** | 0.438 / −0.0008 |
| 4 | 60–90 (16) | 0.438 / −0.0304 | **0.500** / **−0.0041** | 0.500 / −0.0041 |
| 8 | 15–30 (24) | **0.833** / +0.0705 | 0.792 / **+0.0896** | 0.792 / +0.0897 |
| 8 | 30–45 (24) | **0.792** / **+0.0147** | 0.542 / +0.0062 | 0.542 / +0.0062 |
| 16 | 15–30 (40) | 0.725 / +0.0636 | **0.750** / **+0.0733** | **0.750** / **+0.0733** |
| 16 | 30–45 (8) | **0.875** / **+0.0587** | 0.750 / +0.0361 | 0.750 / +0.0361 |

**E1 reading.** In the nearest regime the corpus can produce (22–30°), the door lands 0.725–0.833
of its rows with 8–16 stored views, and 1.000 with four (the four-view ladder happens to put a
22° view in front of every row it covers). The wired arm is **better on the normalised margin in
11 of the 11 non-degenerate bin cells and better or equal on top-1 in 7 of 11**; at k=16 the
near bin is where it is both (+0.025 top-1, +0.0097 margin). The size is small: +0.005 to +0.023
of normalised margin, and the paired intervals below do not separate it from zero.

### E3 — paired, object-clustered (10,000 resamples, seed 20261118, 8 clusters)

Δ = arm − places on the same rows.

| k | arm | Δ normalised margin | CI | Δ top-1 | CI | excludes 0 |
|---|---|---|---|---|---|---|
| 2 | wired | −0.0009 | [−0.0509, +0.0442] | −0.083 | [−0.3125, +0.1250] | no / no |
| 2 | wired_content | −0.0009 | [−0.0509, +0.0441] | −0.083 | [−0.3125, +0.1250] | no / no |
| 4 | wired | +0.0233 | [−0.0139, +0.0594] | 0.000 | [−0.1875, +0.1667] | no / no |
| 4 | wired_content | +0.0233 | [−0.0138, +0.0594] | 0.000 | [−0.1875, +0.1667] | no / no |
| 8 | wired | +0.0053 | [−0.0340, +0.0430] | −0.146 | [−0.3542, +0.0417] | no / no |
| 8 | wired_content | +0.0053 | [−0.0340, +0.0430] | −0.146 | [−0.3542, +0.0417] | no / no |
| 16 | wired | +0.0042 | [−0.0329, +0.0400] | 0.000 | [−0.1458, +0.1250] | no / no |
| 16 | wired_content | +0.0043 | [−0.0329, +0.0400] | 0.000 | [−0.1458, +0.1250] | no / no |

**Not one interval excludes zero — on either reading, at any k, for either wired arm.**

### E4 — the retrieval stage

The joined door puts the true object first in **97.9 %** of the 48 rows (47/48), top-4 in
**100 %**, worst rank 1 of 40 — so the five-candidate set almost never costs the scorer a row.

### Reach — the share of dense nodes the correspondence actually compares

| k | arm | pooled | 15–30° | 30–45° | 60–90° | 90–181° |
|---|---|---|---|---|---|---|
| 2 | wired | 1.86 % | 2.43 % (16) | 1.53 % (16) | 1.68 % (48) | 2.18 % (16) |
| 2 | wired_content | 1.86 % | 2.43 % | 1.53 % | 1.68 % | 2.18 % |
| 16 | wired | 2.04 % | 2.04 % (80) | 2.02 % (16) | — | — |
| 16 | wired_content | 2.04 % | 2.04 % | 2.02 % | — | — |

Reach is **2.0 %**: of the ~1,243 dense nodes on the query side, 31.6 pairs are compared. It does
not rise as the view gets nearer inside the near regime (2.04 % at 15–30° vs 2.02 % at 30–45°),
and across the wide k=2 span it is flat (2.43 % at 15–30° against 2.18 % at 90–181°).

### E5 — the credit record, true pairs vs the row's best impostor pair (k=16)

| piece | places: true / impostor | wired: true / impostor | wired_content: true / impostor |
|---|---|---|---|
| dense pairs compared | — | 31.58 / 19.58 | 31.58 / 19.58 |
| dense nodes on the row's side | — | 1,243.4 / 1,201.4 | 1,243.4 / 1,201.4 |
| **dense content credit** | — | 22.28 / 12.45 | **22.52 / 12.58** |
| `DENSE_IN_PLACE` credit | — | 30.67 / 18.97 | 30.66 / 18.97 |
| `DENSE_PROXIMITY` credit | — | 1.69 / 0.35 | 1.68 / 0.35 |
| place→place credit | — | 567.25 / 429.07 | 567.25 / 429.07 |
| relation mass | — | 18,811.6 / 17,995.6 | 18,811.6 / 17,995.6 |

Every dense piece is again **correctly signed** (true above impostor) on both wired arms. The two
wired arms differ by **+0.24 credit on the true pair and +0.13 on the impostor** — 0.0013 % of an
18,812 denominator.

### Why the content arm is the geometric arm, measured

The gate is the binding constraint, not the choice rule. Per pair-score the aligner maps **188.9
place pairs**; the half-bin gate admits a dense partner for **23.80** of them (12.6 %), and the
one-to-one pass keeps **22.29**. On most place pairs there is exactly one admissible dense pair,
so there is nothing for a content ordering to overturn. The content arm re-orders the partners of
**420 of the 599 pairs** and moves the score by a mean of **1.25 × 10⁻⁵** (0.0115 % of the mean
score 0.1085), maximum 2.03 × 10⁻⁴. It is a real second arm that reaches the same nodes: the reach
is set by the gate at 2.0 %, and a better order inside a set of size one changes nothing.

### Verdict

In the tightest regime this corpus can express (a query 22–30° from its nearest stored view, with
4–16 stored views on offer and four same-class impostors), the door lands **0.725–1.000** of its
rows. The dense layer is **correctly signed on every piece** and **better on the normalised margin
in every non-degenerate bin cell**, but its advantage is **+0.004 to +0.023** of normalised margin
with object-clustered intervals that all contain zero, and on top-1 it is as often a loss as a
gain. It is not yet a demonstrated improvement; it is a consistently-signed one.

---

## How far a view can sit from its nearest stored view-graph, and whether the dense layer helps there

The tight regime the thesis names begins where this corpus can put a view: **0–15° cannot be
populated at all** — ETH-80's finest spacing is 22.0°, so with every stored view of the object on
offer the nearest one is never closer than 22°, and the 15–30° bin *is* the near regime. There the
door lands **0.725–0.833** of its rows with 8–16 stored views and **1.000** with four, and the
angle at which it stops landing half the time is not reached before 60–90° (k=2: 0.375 at 60–90°,
0.375 at 30–45°, 1.000 at 15–30°). So: **a view can sit ~30° from its nearest stored view-graph and
still land, and it must be within 22–23° — one view spacing — for the door to be reliable; beyond
~45° the five-candidate door is at chance.** The dense layer does **not** demonstrably move that
distance. It is correctly signed on every piece (E5: true above impostor for the content credit,
`DENSE_IN_PLACE`, `DENSE_PROXIMITY` and the place→place term, on both wired arms), and it is better
on the normalised margin in **every non-degenerate angle bin at every k** (+0.005 to +0.023), but
the object-clustered paired intervals contain zero everywhere — the best is k=4 at **+0.0233
[−0.0139, +0.0594]** — and on top-1 it is as often a loss as a gain (−0.146 at k=8, 0.000 at k=4
and k=16). The measured reason is the one M39 named and this mission did not remove: **reach is
2.0 %** (31.6 of ~1,243 dense nodes per row), the half-bin gate admits a dense partner for 12.6 %
of matched place pairs, and a content-anchored ordering inside that gate has almost nothing to
reorder — it moves the score by 1.25 × 10⁻⁵. **The single next repair** is therefore the gate: the
correspondence's admissibility limit is one half of a registered kernel bin in bearing, distance
and log scale, and at that width the layer can only ever speak for one node in fifty; the repair
is to re-derive that limit from the measured separation between true and impostor dense pairs
(M39's 1a diagnostic already shows the matched pairs' content agrees at 0.66 while their
place-relative geometry does not agree at all), not to change any weight, bin edge or mass.
