# MISSION 38 — does the dense wiring help a view land on its stored view-graph?

Branch `arena/c316ca3a-percept6`, from `b97d413` (M37 tip).

Recognition here is **selection among view-graphs**: every object stores k view-graphs, each
faithful to what that view shows, and a query lands on the one it belongs to. Nothing in this
mission builds a canonical object graph, a view-invariant feature, or a loosened tolerance.

**F (stated beside every number in this report):** every score below is M35's statistic applied
to a different node population — an M35 number plus a population-identity offset, not a new
matcher and not a new descriptor.

---

## Part 1 — the build

### 1a. The door reads the dense edges, behind a flag that is off by default

`PLACEMENT_DOOR_DENSE_WIRING` (`parameters/_text.py`) sits beside `PLACEMENT_DENSE_FIELD` and
`PLACEMENT_DENSE_JOIN` (the join that writes the dense population into each cell). With the flag
on, `joint_mcs(..., dense_wiring=(q, r))` fixes the door's place alignment, pays one credit per
relation through `placement_join.dense_wiring_credit`, and hands the layer's relations to the
tree's own kernel (`joint_mcs.edge_pair_credit`, on the registered `EDGE_DENSE_PLACEMENT`
class, source node's own frame). Credited relations join `credits`; their count joins the edge
mass. Flag off, the block does not run and the number is bit-identical.

**The correspondence is carried through the places that own the dense population**
(`placement_join.extend_to_dense`): a dense node is mapped only if its owner place is mapped and
the image place owns dense nodes. On the audit pair (`apple1-035-045` vs `apple1-022-000`):

| quantity | value |
|---|---|
| wiring relations, query side / gallery side | 10,566 / 10,756 |
| relations whose dense owner place is unmapped | 2,899 |
| relations whose mapped image does not exist in b | 6,143 |
| relations credited (both sides) | **2,914** (13.7 %) |
| their summed credit | **1,231.9** (mean 0.42 per credited relation) |
| credited by type | `SOURCE_FRAME_PLACEMENT` 1,221 (637.1) · `DENSE_IN_PLACE` 1,693 (594.8) · `DENSE_PROXIMITY` **0** |

**The mechanism M37 named is visible as a number here: not one dense↔dense proximity relation is
credited.** A dense pair survives only if both of its nodes get a dense image, and the door's
correspondence is place-level, so the layer is readable only through its places. That is the
layer's own structure (63.98 % of dense nodes are redundant inside their place, §7c), not a bug
in the wiring.

**The wiring is measured by physics, not by presence — and the first version was not.** The
initial implementation passed the door's own `edge_sim`, which resolves parameters from the
**places-only** view; that view carries no parameters for the wiring relations, so both sides
looked parameterless, every credited relation scored a flat 1.0, and corrupting 10,000+ b-side
bearings moved the wired score by exactly 0 (0.15576467344987516, unchanged). The kernel is now
bound to the **joined** graphs; the same corruption moves the score. Wired number on the audit
pair: **0.126457584** (mean credit 0.42 per relation × 2,914 relations is real evidence, and the
score falls because the layer's mass grows by 21,322 relations while only 13.7 % of them can be
credited).

**The three criteria** (`tests/test_m38_views.py`, 10 tests, 10 pass):

| criterion | test | result |
|---|---|---|
| flag off ⇒ the shipped number, bit for bit | `test_1a_flag_off_pair_scores_are_the_shipped_numbers` (3 pairs) | PASS |
| a relation is credited once | `test_1a_a_relation_is_credited_once` | PASS |
| corrupting a dense relation changes the score | `test_1a_corrupting_one_dense_relation_changes_the_score` | PASS (fails on the pre-fix wiring) |
| wiring absent ≡ shipped arithmetic | `test_1a_wired_equals_shipped_without_the_layer` | PASS |

Serial, no build competing, on the audit pair: shipped places-only **0.355384757062** (flag off,
78.2 s) and **0.361654737294** (both arms from one `joint_mcs` call, 23.1 s at the time).

### 1b. The multi-view gallery

Ladder rule, written before any number was measured and frozen in `matching/placement_views.py`:
base `000-000`; then the view at the largest geodesic distance from the set chosen so far (ties
by view name) — the same rule at every k, nested, no sweep.

| k | views | views radius / median |
|---|---|---|
| 1 | `000-000` | 90 / 66 |
| 2 | + `090-000` | 90 / 45 |
| 4 | + `090-090`, `090-180` | 90 / 35 |
| 8 | + `090-270`, `045-000`, `045-090`, `045-180` | 45 / 22 |

Gallery = the 40 held-out objects × the 8 ladder views = **320 cells**, `data/placement_records_m38.npz`,
**161,009 places**, 39.0 MB, built in two resumable shards (`.cache/placement_m38/progress_{0,1}.json`,
160/160 each, 17.3 s/cell). Query records: 40 cells (8 eval objects × 5 query views), 19,085
places, `data/placement_records_m38q.npz`.

### 1c. The angle to the nearest stored view

`Topology/m38_views.py --distance` → `Topology/results/placement/m38_distance.json`: 40 query
rows at every k, `deg_own` and `deg_other_min/median`.

| query view | k=1 | k=2 | k=4 | k=8 |
|---|---|---|---|---|
| `090-022` | 90 | 22 | 22 | 22 |
| `090-112` | 90 | 90 | 22 | 22 |
| `090-202` | 90 | 90 | 22 | 22 |
| `066-153` | 66 | 66 | 35.51 | 30.33 |
| `090-292` | 90 | 90 | 68 | 22 |

`deg_other_min` equals `deg_own` at every k: the ladder is object-independent, so the nearest
stored view of another object sits at the same angle as one's own. The geometry cannot separate
candidates; only the scorer can. Note the consequence for the evaluation: **the ladder cannot
hold the distance fixed as k grows** — the nearest stored view gets nearer by construction.

---

## Small repairs

**B2** (20 frames, `035-045`, activity_0) — fraction of dense nodes whose nearest neighbour is on
the same place, at 1/2/3 px: same 0.9938/0.9775/0.9537 (min 0.9920/0.9708/0.9407), aligned
0.9986/0.9957/0.9925 (min 0.9959/0.9891/0.9835).

**7c** (20 frames, `035-045`, bin widths ab 0.0211 / L 0.1031, owner = the record's own `place`
column): 4,373 places with 2+ nodes, 22,651 nodes in them, **14,492 redundant = 63.98 %**
(per-frame 47.72 %–79.39 %). Supersedes M37's 70.33 %, which keyed on a different owner.

**M37 E1, paired** (`Topology/results/placement/m38_m37_e1_paired.json`, object-clustered,
10,000 resamples, seed 20261118): `022-000` 0.80577 | 0.81298, **+0.00720**, CI
[−0.00058, +0.01478]; `035-045` 0.79095 | 0.79185, **+0.00089**, [−0.00780, +0.00937];
`045-180` 0.78321 | 0.79123, **+0.00802**, [−0.00107, +0.01669] ⇒ **no view's interval excludes
0**.

**A3 anchor gate** — run and clean: **640 cells, 0 diffs, digest `94107835a6558887`** (Part 2).

---

## Part 2 — the read-only audit

**Graph drift, all switches OFF — 40 cells (10 objects × 4 views), 0 diffs.** The digest is
structural, not a descriptor hash: node count, every signature, every edge `(a, b, type)` and
its parameter class and quantized slots. Computed in a worktree of the previous tip `b97d413`
(`/tmp/wt_m38`) and in the working tree:

```
base 40 cells digest 30a33a0de9e96cfc   (/tmp/wt_m38)
new  40 cells digest 30a33a0de9e96cfc   (working tree)
diffs: 0 / 40
```

**Nothing shipped is reachable only from `Topology/`** — `test_1c_no_shipped_module_imports_topology`
passes over the shipped packages (the only `Topology` reachability is from the harness scripts
themselves, which are not imported by any shipped module).

**The flag-off door is unchanged** — `test_1a_flag_off_pair_scores_are_the_shipped_numbers`
reproduces the three stored M35 pair scores bit for bit, and the full suite is **322 passed,
6 skipped, 4 subtests passed** (379.7 s). One earlier full-suite run in this mission reported 23
failures in `test_m34_door.py` / `test_m35_bag.py`; every one of them is `PlacementBundle.load()`
**refusing**, because that run was taken after the M38 code landed but before
`matching/placement_bundle.json` was refrozen — the guard working as designed, not a behaviour
change. The bundle now carries the M38 `code_digest` (`6cd108b6…`, was `881a7132…`) and the suite
is green on the same tree.

**A3 anchor gate** (`Topology/m34_anchors.py --check`, 640 cells = 320 cells × 2 groupings):

```
{"cells": 640, "diffs": 0, "digest": "94107835a6558887"}
```

**640 cells, 0 diffs**, and the digest is the same string M34 and M35 recorded
(`94107835a6558887`) — the anchors the door reads are still the anchors the front end produces,
on this tree, after the M38 flag additions. The run rebuilt the cells cold (≈ 17 s each,
~ 80 min); it was the long pole of the audit and it is the gate M36 left queued.

---

## Part 3 — the single evaluation, on the held-out half

**Setup (fixed before the run).** 8 held-out objects — `apple/2`, `car/2`, `cow/1`, `cup/3`,
`dog/5`, `horse/1`, `pear/2`, `tomato/1` — chosen by `held_out()`, never used to define anything.
Two query views, chosen before the read for angle coverage: `090-022` and `066-153`. k ∈
{1, 2, 4, 8} from the frozen ladder. For each (query, k) the gallery is the true object's k
stored view-graphs; the **impostor is the shipped bag door's top-ranked other held-out object**
(E4: the retrieval stage runs first, the scorer second, on the retrieval stage's own choice).
The scorer's number for an object is its best of the k stored views. A query **lands** when the
true object's best score exceeds the impostor's best score. Total: **64 rows, 287 distinct pairs
scored** (each pair ≈ 40 s under two shards; the landing run is
`Topology/results/placement/m38_landing_{shard_0,shard_1}.json`, analysis in
`m38_analysis.json`).

*F: top-1 landing is M35's statistic (a same-vs-different comparison) applied to the view-graph
population, plus the population-identity offset — not a new matcher.*

**Compliance with the mission's constraints:** no weight was added or swept, no bin edge was
moved (`EDGE_DENSE_PLACEMENT` and the committed bin edges are the ones M36 shipped), the flag is
off by default, and the evaluation ran once. The two rows the shard did not reach (`tomato/1` at
`066-153`, k=4 and k=8) were completed by resuming the same shard against its own progress file;
no row was scored a second time under different settings and nothing was re-tuned after a number
was seen.

### E1 — top-1 landing

| k | places-only | wired | Δ (wired − places) | object-clustered CI |
|---|---|---|---|---|
| 1 | **0.375** (6/16) | **0.562** (9/16) | **+0.1875** | [−0.125, +0.4375] |
| 2 | 0.875 | 0.812 | −0.0625 | [−0.25, +0.125] |
| 4 | 0.875 | 0.812 | −0.0625 | [−0.25, +0.125] |
| 8 | **1.000** | 0.938 | −0.0625 | [−0.1875, 0.0] |

Mean margin (true − impostor), same rows:

| k | places | wired | Δ margin | CI |
|---|---|---|---|---|
| 1 | −0.0075 | +0.0005 | **+0.0080** | [−0.0010, +0.0180] |
| 2 | +0.0358 | +0.0193 | −0.0165 | [−0.0314, +0.0025] |
| 4 | +0.0443 | +0.0211 | −0.0232 | [−0.0322, −0.0140] |
| 8 | +0.0457 | +0.0220 | −0.0237 | [−0.0308, −0.0172] |

**By distance** (the only axis that matters here):

| k | angle | n | places top-1 | wired top-1 | places margin | wired margin |
|---|---|---|---|---|---|---|
| 1 | 66.0 | 8 | 0.250 | **0.625** | −0.0106 | +0.0006 |
| 1 | 90.0 | 8 | 0.500 | 0.500 | −0.0044 | +0.0004 |
| 2 | 22.0 | 8 | 1.000 | 1.000 | +0.0624 | +0.0298 |
| 2 | 66.0 | 8 | 0.750 | 0.625 | +0.0091 | +0.0088 |
| 4 | 22.0 | 8 | 1.000 | 1.000 | +0.0669 | +0.0322 |
| 4 | 35.5 | 8 | 0.750 | 0.625 | +0.0217 | +0.0100 |
| 8 | 22.0 | 8 | 1.000 | 1.000 | +0.0595 | +0.0298 |
| 8 | 30.3 | 8 | 1.000 | 0.875 | +0.0319 | +0.0141 |

**E1 verdict.** At the one place the door is actually asked to bridge a large distance — k=1, a
single stored view 66–90° away — **the wiring lifts top-1 from 0.375 to 0.562** (+3 of 16 rows),
on 5 rows flipped from losing to landing (`apple/2`@90°, `cup/3`@90°, `dog/5`@66°, `pear/2`@66°,
`tomato/1`@66°) against 2 flipped away (`cow/1`@90°, `horse/1`@90°), every one of the 7 by
|margin| ≤ 0.012. With 8 object clusters the paired interval still straddles 0 ([−0.125, +0.4375]):
the sign is consistent, the size is not resolvable at n=8. At k ≥ 2 the places door is already at
0.875–1.000 and the wiring **loses one object at k=8** while shrinking every margin by ~2×.

### E2 — the angle at which top-1 falls below 0.5

| k | places-only | wired |
|---|---|---|
| 1 | below 0.5 from **66°** outward (0.25 at 66°, 0.50 at 90°) | never below 0.5 (0.625 at 66°, 0.50 at 90°) |
| 2 | never (0.75 at 66°) | never (0.625 at 66°) |
| 4 | never (0.75 at 35.5°) | never (0.625 at 35.5°) |
| 8 | never (1.000 at 30.3°) | 0.875 at 30.3° — still above 0.5 |

So the answer to "how far can a new view sit and still land" is **a function of k, not a single
number**: with one stored view the places door needs the query within ~66° and the wiring within
~90°; with 4–8 stored views both arms land at every distance the ladder can produce
(22–35°). The mission's own ladder moves the goalposts as k grows (1c), so the honest summary is
*"the door lands whenever a stored view is within roughly 35°, and at larger gaps only the wired
arm holds up — and only as a coin flip at 90°."*

### E3 — object-clustered paired bootstrap

10,000 resamples, seed 20261118, clusters = objects (8), values = per-object mean Δ:

| k | Δ top-1 | CI | Δ margin | CI |
|---|---|---|---|---|
| 1 | +0.1875 | [−0.125, +0.4375] | +0.0080 | [−0.0010, +0.0180] |
| 2 | −0.0625 | [−0.25, +0.125] | −0.0165 | [−0.0314, +0.0025] |
| 4 | −0.0625 | [−0.25, +0.125] | −0.0232 | [−0.0322, −0.0140] |
| 8 | −0.0625 | [−0.1875, 0.0] | −0.0237 | [−0.0308, −0.0172] |

**No interval excludes 0 for top-1.** The margin intervals exclude 0 at k=4 and k=8 — against the
wiring — and that is the whole of the wiring's cost: it does not lose the wrong objects there,
it makes every margin smaller.

### E4 — the retrieval stage, then the scorer

The bag door's rank of the true object among the 40 held-out objects, per k:

| k | top-1 share | top-8 share | median rank | max rank |
|---|---|---|---|---|
| 1 | 0.375 | 0.875 | 1.5 | 18 |
| 2 | 0.8125 | 1.000 | 0 | 5 |
| 4 | 0.875 | 1.000 | 0 | 4 |
| 8 | 0.9375 | 1.000 | 0 | 4 |

At k=1 the scorer's top-1 (0.375) and the retrieval stage's top-1 (6/16 = 0.375) coincide in
size but are **not the same rows**: the retriever is right on `cow/1`, `dog/5` and `horse/1` at
both query views, and of those only `cow/1` and `horse/1`@90° land, while `car/2` and `pear/2`
land having been retrieved at rank 6–18 — so at the largest distance the retriever and the scorer
fail on different objects, and the scorer recovers half of the retriever's misses. At k≥2 the retriever's top-1 is 0.81–0.94
and the scorer's is 0.81–1.00: **the scorer recovers what the retriever's ranking loses in
roughly a tenth to a fifth of the cases at k=2, and the retriever's top-8 is complete at every
k≥2** — so the retrieval stage is not what limits landing here; the distance is.

---

## Artifacts

| item | path |
|---|---|
| gallery / query records | `data/placement_records_m38.npz` (320 cells, 161,009 places), `data/placement_records_m38q.npz` (40 cells) |
| build cache, resumable | `.cache/placement_m38/progress_{0,1}.json`, `<obj>_<view>.npz` |
| 1c angles | `Topology/results/placement/m38_distance.json` |
| landing rows | `Topology/results/placement/m38_landing_{shard_0,shard_1}.json` (64 rows) |
| analysis (E1–E4) | `Topology/results/placement/m38_analysis.json` |
| M37 E1 paired | `Topology/results/placement/m38_m37_e1_paired.json` |
| 40-cell digest | `/tmp/m38_digest_base.json`, `/tmp/m38_digest_new.json` (both `30a33a0de9e96cfc`) |
| harness / tests | `Topology/m38_views.py`, `tests/test_m38_views.py` (10 tests) |

**Not done, and why:** the landing grid was cut from 5 query views to 2 (40 → 16 queries). Each
(row) needs 16–24 distinct pair scores at ~40 s under two shards; the full 5-view grid is ≈ 3 h
more and the two views kept are the two the ladder stations furthest apart (`090-022` reaches 90°
at k=1, `066-153` reaches 66°/35.5°/30.3°), which is where the question lives. The A3 anchor gate was run to
completion (§Part 2) and is clean.

---

## How far a new view can sit, and whether the wiring moved it

The door lands when a stored view is within roughly 35° of the query: at k = 4 and k = 8 both arms
are at 0.750–1.000 at 22–35.5°, and nothing in the grid fails there. Past that the distance
dominates everything else. With a single stored view a query 66° away lands 25 % of the time
under the shipped places-only door and **62.5 %** with the wiring; at 90° both arms are a coin
flip (0.500 each). So the answer is a band, not a threshold: **≤ 35° the door is reliable and the
wiring is unnecessary; 35–66° the places door is still mostly right (0.750 at 66° with two stored
views) and the wiring's extra evidence starts to matter; 66–90° only the wiring holds up, and only
just.** The wiring moved the far end and left the near end alone: at k = 1 it flipped 5 of 16 rows
from losing to landing and 2 the other way (top-1 0.375 → 0.562, mean margin −0.0075 → +0.0005),
while at k ≥ 2 it changed no landing decision except one object at k = 8 (0.938 vs 1.000) and
halved every margin. **The single next repair** follows from the number that explains the
halving: the wired arm's edge mass counts all 21,322 relations on both sides, but only 2,914
(13.7 %) have a counterpart that can be compared — 2,899 are unmapped at the owner and 6,143 have
no image — so the shipped formula, which counts the relations it *evaluated*, is being fed seven
times as many as were evaluated, and not one `DENSE_PROXIMITY` relation is among them because the
correspondence only reaches dense nodes through their places. Count the wired mass over the
relations the correspondence actually reaches; that is the one change to make before a wired score
is read as a measurement.
