# M47 — pooling the way cortex does it: what was repaired, what was gated, and what the gate refused

Branch `arena/c316ca3a-percept6`. Part 0 is committed on its own (`4b6ef21`) with its own report
(`Topology/M47_PART0_DIAGNOSIS.md`); this is the report for Parts 1–4.

---

## PART 1 — the M46 vector, repaired

**The defect, confirmed at the line.** `matching/joint_mcs.py:548-575` (before) built each place's
vector by averaging `signature.quantized` — seven INTEGER bin indices — then compared places by an
uncentred cosine. Three consequences, each stated as a number:

- theta is a 12-cycle: bins 0 and 11 average to **5.5**, the perpendicular orientation (test
  `test_bin_index_average_would_have_said_the_opposite` pins 5.5 and the population's own centre);
- sigma is `log2(sigma/5)` quantised, so a mean of bins 0 and 5 names a scale neither node has;
- the uncentred cosine shares a baseline: the M46 audit measured an all-pairs mean of **0.674**
  (true pair) against **0.636** (false pairs) — i.e. the baseline, not the identity.

**The repair** (`matching/joint_mcs.py`): `_dense_place_vectors` now sums the REGISTERED populations
each dense node already carries (`lenses/dense_field.signature_of` →
`core.registries.population_from_values`), so theta is a circular histogram over 12 bins and every
other axis an ordinary one; `_pop_matrix` is the numpy form of
`core.population.population_similarity_measured` — CENTRED (chance-corrected) cosine per axis,
clipped at 0, **flat axes excluded** (M39B), weighted mean over the measured axes, with the measured
share returned; `_dense_match_boost` row-standardises what remains. No index is averaged anywhere.

**Unit tests** (`tests/test_m47_dense_vector.py`, 8 tests): the circular wrap (bin 11 reads higher on
the theta axis than the perpendicular, 0.27 against 0.00), the flat axis abstaining (and the pair's
reading then equal to the reading of the other six axes), self-similarity 1.0, unrelated ≈ 0
(< 0.05, where the uncentred cosine sat at 0.65), a place with no dense node untouched by the boost,
and `_pop_matrix` equal to the declared arithmetic cell-for-cell on a 12×12 random grid (1e-9).

**The pins are bit-identical with the flag off** — `Topology/m45_pins.py`, all five pairs,
`pin_delta = 0.0`, "pinned control reproduced bit for bit: **True**".

### 1a. The fragile audit numbers, redone per paired node (16 queries, 8 classes, k = 1, 208 cells)

`Topology/dense_audit/a7_nodes.py` — the same cells as the committed read, dense pairs from the
anchor correspondence, per-node similarity from the repaired kernel, chance = five random partners
drawn from dense nodes on a DIFFERENT owning place:

| | value |
|---|---|
| per-node dense-only AUC, mean over 16 queries | **0.677** |
| queries with AUC < 0.5 | **4 of 16** (apple/10 0.417, car/2 0.417, tomato/1 0.083, tomato/2 0.333) |
| per-node excess over its own shuffle — TRUE pairs | **+0.214** |
| per-node excess over its own shuffle — FALSE pairs | **+0.204** |

This is the honest redo of M46's "+15.0 true against +40.1 false": those were SUMS over pairs of
different sizes (170 units of credit against 310). Per node — a rate — the numbers are comparable
for the first time, and the conclusion does not soften: **the true pair's dense content earns +0.010
of excess over the wrong pairs' +0.204, i.e. essentially the same**. The content is a weak
positional cue (AUC 0.677, and below chance on four queries) and **the credit is still a selection
artefact** after the repair. The repair fixed the arithmetic; it did not create a signal that is not
there.

### 1b. The 0.942 against the 0.639 — reconciled, and the premise was wrong

No committed result reports a dense bag AUC of 0.942. The 0.942 numbers in the tree are
`appearance_auc` (`Topology/results/placement/m16_graphs.json:124`, **0.9422**) and `auc_geo_truth`
(`m17_fresh.json:126582`, 0.9426; `m19_o5_a0.json:29032`, 0.9430) — the DOOR's appearance and
geometry channels on the M16/M17/M19 protocols, not a dense-content bag. So the "two views against
one view" explanation does not apply: they are different descriptors.

The dense bag was measured once, by `dense_audit/a3`, at **one** view over 40 objects: AUC 0.639.
Re-measured here on the a3 protocol at 20 objects (`a8_pool_gate.py`, `dense_nodes`): AUC **0.871**
at k = 1 and **1.000** at k = 2. The pool size is the difference (20 against 40 objects): the same
descriptor on a smaller pool is an easier ranking. **Verdict: the 0.942 was a different descriptor on
a different protocol; there is nothing to reconcile and the 0.639 stands as the only dense-bag
number measured at 40 objects.**

---

## PART 2 — the pooling hierarchy

`perception/pooling.py` (new, core) implements the primitives with their cortical analogues, and
lists where each principle lives:

| principle | where | status |
|---|---|---|
| P1 energy pooling over a Gaussian window | `pooling.gaussian_weights`, `pooled_patch` | new, over the place's own support (`k × place scale`), not the dense field's fixed 0.5σ |
| P2 population coding, chance-corrected, abstaining | `core/population.py`, reused by `joint_mcs._pop_matrix` | existed; **now used by every new signature** |
| P3 divisive (Weber) normalisation | `pooling.weber` | new for the pooled place; the ring colour's `LAMBDA_L = 0.25` is untouched (S1 not run) |
| P4 figure-ground gating | `pooling.gate` | new for the pooled place; still only in `lenses/v4.py:332` elsewhere |
| P5 multi-scale integration | `pooling.POOL_SCALES = (0.5, 1.0, 2.0)` | new for the pooled place; the dense node and the place frame remain single-scale |
| P6 association field over the one-ring | `placement_join.place_ring` | existed |
| P7 max over views | `placement_recognise._max_over_views` | existed (hard max); soft variants not run |
| P8 receptive-field growth | `placement_spacing` | existed; tolerance-vs-distance not re-measured |
| P9 top-down guidance | `joint_mcs._dense_match_boost` | the M46 mechanism, repaired |

**A new signature class, REGISTERED** — `PLACE_POOL` in all four tables
(`core/registries.py`: `POPULATION_SLOTS`, `POPULATION_AXES`, `CONSTITUTIONAL_RANGES`,
`CIRCULAR_CYCLE_LENGTHS = {3: 12}`), slots lum/rg/by/theta/coh/energy/scale, theta axial over 12
bins. `tests/test_m47_pooling.py` is the completeness test: registered in all four, slot and axis
names paired in order, the circular slot's cycle equal to its bin count, an unregistered class
returning an empty population.

Purity, which the door needs: `pooled_signature(image, place)` reads the IMAGE and the place's
`(x, y, scale)` only — no graph — so a stored view can be pooled from its record plus the image.
`tests/test_m47_pooling.py` pins purity, edge-padding, level invariance (a brighter copy pools to a
higher similarity than a higher-contrast one), and the bag's unit norm.

---

## PART 4 — the cheap gate (S2), and the ship rule applied

`Topology/dense_audit/a8_pool_gate.py`, no alignment, 20 objects, query view `090-022`, stored views
`000-000` then `090-000`, every descriptor a term-frequency bag compared by cosine, shuffle control
200 permutations:

| descriptor | k=1 top-1 / MRR / AUC | k=1 shuffle mean / p95 | k=2 AUC |
|---|---|---|---|
| `dense_nodes` (a3's bag, pipeline check) | 0.400 / 0.580 / **0.871** | 0.504 / 0.595 | 1.000 |
| `dense_places` (repaired Part-1 vector, per place) | 0.300 / 0.521 / **0.887** | 0.504 / 0.595 | 1.000 |
| **`place_pool` (S2)** | 0.300 / 0.458 / **0.771** | 0.494 / 0.592 | 0.997 |

**S2 does not pass.** Its rule (fixed before the run: beat the repaired dense bag by more than
+0.05 AUC at k = 1) fails: **−0.116, object-clustered 95 % CI [−0.237, +0.005]**. The pooled place
signature is *worse* than the dense field's own content on this pool, not better, and the interval
does not exclude a loss.

**Ship rule applied: `PLACE_POOL` stays in core with no flag turning it on, and S2 does not ship.**
The note, as the mission requires: *the pooling is real and registered, but pooling a place's whole
support window destroys the very thing the dense field carries — a dense node is a LOCAL maximum of
a difference at a specific place and scale, and averaging the support around a place smooths it into
the local mean, which the sparse place signature already encodes. The 0.771 against 0.887 is that
smoothing, measured.*

Two things the first run of this gate taught, recorded because they were bugs in the harness and not
in the mechanism: the first version read positions from `subgraph.anchors`, which does not exist
(they are `anchor_of_node` / `side.places`), so every bag was all zeros and the gate "measured"
AUC 0.500; and the place's scale had to be its nearest-neighbour spacing, because `spacing_median`
reads 0.0 and a fixed pixel box is exactly what S4 forbids.

---

## What is confirmed, refuted, unproven

**Confirmed.** The M46 vector averaged bin indices and that is a defect (5.5 for bins 0+11, pinned by
test). Rebuilding it from registered populations with a centred kernel changes the numbers and
leaves every pin bit-identical with the flag off. The dense content's credit is still a selection
artefact after the repair: per node, +0.214 excess on true pairs against +0.204 on false ones.

**Refuted.** "The dense bag scored 0.942 at two views" — no such measurement exists; 0.942 is the
door's appearance/geometry channel (`m16_graphs.json:124`, `m17_fresh.json:126582`). "Pooling over a
place's support will beat the dense field" — it loses by 0.116 AUC [−0.237, +0.005]. And, from Part 0,
"the read's colour-histogram shortlist is fine" — the shipped door recalls 0.88 at S = 8 against its
0.62 on the same rows.

**Unproven.** Whether *any* dense-content mechanism improves the match. The per-node AUC of 0.677
(four of sixteen queries below chance) is the ceiling this evidence supports, and the seed boost that
consumes it moved 0 of 208 cells' ranking in M46.

**What is still unmeasured, with its price.**
- Parts 3 and 5, the remaining sites (S1 ring populations, S3 neighbourhood signature, S4 frame
  pooling, S5 graded layout and tolerance, S6 view aggregation, S7 door-vs-matcher at k=1 on the
  full shortlist, S8 chroma): each needs the gate at 80 objects × k = 1, 2, 4 — measured here at
  ~22 s per object-view, i.e. **80 × 3 views ≈ 90 min per descriptor**, plus the alignment-level
  read at n ≥ 80 queries (**~4 h** at the M46 rate of 24 s/cell and 832 cells).
- S1's Weber replacement for `LAMBDA_L` and S4's frame rebuild both MOVE the graph; each needs its
  own declared movement on the five pins and the 13 audit cells before it can be called anything.
- The illuminant fix from Part 0(e) (`linear_grey`) is implemented inside `perception/pooling.py`
  (`_to_grey` linearises before BT.709 weighting) but **not** wired into
  `perception/observation_2d.py:763`, because doing so moves every cell and needs its own
  measurement pass; it is queued as the single next thing.

---

## M48 / Part A(a) — the clean-state note

The stale checkout left **329 untracked files** in `Topology/` (147 `.py`, 163 `.json`, 10 `.jsonl`,
9 `.md`, 55 MB) from the pre-M44 era, 80 of them carrying a literal `/home/user/...` path. They were
moved to `/tmp/m47_leftovers` to let the suite run, and are now **restored to their original paths,
untracked** (nothing committed, nothing deleted, `/tmp` is no longer the only copy).

`tests/test_m32_design.py::test_t1_no_hardcoded_home` now enumerates `git ls-files` — the hygiene
rule is a statement about what is COMMITTED, not about what is lying in the working tree. Test
result after the change: **5 passed** (was 1 failed on 80 untracked scratch files, with no tracked
file carrying a home path).
