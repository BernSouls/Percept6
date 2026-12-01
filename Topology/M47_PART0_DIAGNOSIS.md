# M47 / PART 0 — the diagnosis

Read-only. Every claim below carries a `file:line` and a number; where a number could not be
obtained cheaply it says so and gives the price. Script: `Topology/p0_diagnosis.py` (`--fails`,
`--shortlist`, `--door`, `--coverage N`).

Environment note, stated because it moved nothing but changed what could be run: the checkout
arrived at `b541c99` with a stale, pre-M44 working tree and **no ETH-80 image tree** (0 bytes under
`data/ETH-80-master`). The branch's own pushed state (`e1b9f9b`) is the tree this mission describes,
so the branch was fast-forwarded to it; the corpus was restored with the committed fetcher
(`Topology/fetch_corpus.py`, codeload.github.com, 322 MB, 14 s), and the pinned numeric stack
(`numpy 2.4.6 / scipy 1.17.1 / pillow 13.0.0`) installed. No source file was touched by any of this.

---

## a. Where each M44–M46 mechanism lives

| mechanism | file:line | side | verdict |
|---|---|---|---|
| dense field (P1's Gaussian pooling, 0.5σ) | `perception/local_difference.py` (`dense_field`), wrapped by `lenses/dense_field.py` | **core** | core, correct side |
| dense node signature (registered) | `lenses/dense_field.py:signature_of` → `core/registries.py:1285` `population_from_values`; registry block `core/registries.py:1645-1671` | **core** | core; also carries `population`, not only bins |
| dense ownership (`DENSE_IN_PLACE`) | `matching/placement_join.py:271-296` | **core** | core |
| dense proximity inside an owning place | `matching/placement_join.py:302-330` | **core** | core |
| dense content credit | `matching/placement_join.py:1114` (`dense_content_credit`) | **core** | core |
| dense wiring credit + coverage | `matching/placement_join.py:1156-1275` (`dense_wiring_credit`; coverage at `:1231-1256`) | **core** | core |
| dense-in-match seed boost | `matching/joint_mcs.py:548` (`_dense_place_vectors`), `:582` (`_dense_match_boost`), applied `:876-890`; flags `parameters/_text.py:2385-2399` | **core** | core, **defective — see Part 1** |
| forward/reverse choice | `matching/joint_mcs.py:1221` | **core** | decides on a score that can hold dense credit |
| bundle (the shipped configuration) | `matching/placement_bundle.json`, loader `matching/placement_bundle.py`; entry `matching/placement_recognise.py` | **core** | core |
| the door ("bag") | `matching/placement_bag.py`, `matching/placement_recognise.py:444-460` | **core** | core |
| shortlist | `matching/placement_recognise.py:461-478` (`_shortlist_size`, S = 8 fixed in the bundle) | **core** | core |
| the read's harness | `Topology/m45_read.py` (driver), `Topology/m44_read.py` (flags, plan, arms) | Topology | **driver, correct side**, except the shortlist below |
| **the read's shortlist: a colour/luminance/gradient histogram, 64×64** | `Topology/m44_read.py:93-136` (`_descriptor`, `shortlist`) | **Topology — and it is a mechanism** | **wrong side; and measurably worse** |
| the M46 audit harnesses | `Topology/dense_audit/a1..a6` | Topology | driver/results, correct side |

**The shortlist decision.** The system's shortlist is the shipped door's: the bag descriptor over
place records (`placement_bag.describe`, population `joined` whenever the dense layer is on —
`matching/placement_recognise.py:444-450`), S = 8 from the bundle. The harness histogram is a
*mechanism living in Topology*, and it is not equivalent. Same 8 rows, same 40-object pool, same k=1
stored view (`000-000`), measured both ways:

| shortlist | recall@8 | recall@12 | ranks of the truth |
|---|---|---|---|
| **shipped door (bag, records)** | **0.88** | **1.00** | 10, 3, 1, 7, 1, 1, 2, 5 |
| harness colour histogram | 0.62 | 0.62 | 23, 7, 20, 1, 5, 6, 21, 5 |

The harness shortlist drops true objects the shipped door keeps (3 of 8 at S = 8 against 1 of 8, and
at S = 12 it is still 0.62 against 1.00). Any read that uses it is measuring a different system.
**Decision: the read's shortlist becomes the shipped door's**; the harness histogram is retired for
ranking (it stays only as a cheap probe where the door is deliberately bypassed).

## b. Why car, pear and tomato are 0/2 at k = 1

From the committed k=1 read (`Topology/dense_audit/read_k1_cells.jsonl`, arm A = sparse, 16 queries,
8 classes, truth ranked against 12 shortlisted objects + itself):

| query | rank of truth | truth score | best distractor | its class | dense coverage | dense mass |
|---|---|---|---|---|---|---|
| apple/10 | 1 | 0.3374 | — (truth first) | — | 0.88 | 3,082 |
| apple/2 | 1 | 0.3221 | tomato/2 | tomato | 0.91 | 2,810 |
| **car/10** | **6** | 0.3163 | horse/1 | horse | 0.91 | 2,501 |
| **car/2** | **4** | 0.3086 | cow/10 | cow | 0.93 | 2,792 |
| cow/1 | 1 | 0.2981 | tomato/2 | tomato | 0.91 | 3,340 |
| cow/4 | 10 | 0.2974 | pear/9 | pear | 0.90 | 3,446 |
| cup/3 | 11 | 0.2632 | cup/4 | cup | 0.82 | 4,258 |
| cup/4 | 1 | 0.3816 | apple/4 | apple | 0.83 | 4,799 |
| dog/5 | 9 | 0.2952 | pear/9 | pear | 0.93 | 3,494 |
| dog/6 | 1 | 0.3234 | pear/3 | pear | 0.91 | 2,630 |
| horse/1 | 1 | 0.3191 | cow/10 | cow | 0.90 | 2,425 |
| horse/5 | 2 | 0.3264 | horse/8 | horse | 0.88 | 2,719 |
| **pear/2** | **6** | 0.3023 | pear/3 | **pear (same class)** | 0.94 | 2,560 |
| **pear/3** | **3** | 0.3238 | pear/5 | **pear (same class)** | 0.90 | 2,623 |
| **tomato/1** | **12** | 0.2819 | pear/5 | pear | 0.92 | 2,395 |
| **tomato/2** | **7** | 0.3029 | dog/8 | dog | 0.91 | 2,772 |

- **Places / density do not explain it**: dense coverage is 0.82–0.94 on *every* query including the
  six that fail, and dense mass is 2.4k–4.8k with no separation.
- **Same-class confusion explains pear** (pear/3 and pear/5 above the truth) and *not* car/tomato,
  whose best distractor is a different class.
- **The shortlist is not the cause for these six either**: the failing queries are inside the
  shortlist by construction (the truth is always scored).

**The decisive measurement — the shipped door alone, records only, no matcher** (bag door,
`matcher=False`, 40-object gallery, k = 1, `Topology/p0_diagnosis.py --door`):

| query | door rank of truth (of 40) | matcher rank (of 13) | door's top-5 |
|---|---|---|---|
| car/2 | 4 | 4 | cow/5, car/10, apple/4, car/2, cup/10 |
| car/10 | 9 | 6 | cow/1, dog/6, cow/5, cup/10, cup/3 |
| **pear/2** | **1** | 6 | **pear/2**, apple/8, apple/10, pear/3, pear/5 |
| **pear/3** | **1** | 3 | **pear/3**, pear/4, pear/5, apple/5, pear/2 |
| tomato/1 | 3 | 12 | car/3, tomato/2, tomato/1, car/4, apple/2 |
| tomato/2 | 2 | 7 | car/3, tomato/2, car/9, apple/10, apple/8 |
| apple/10 | 1 | 1 | apple/10, apple/2, tomato/2, cup/8, apple/5 |
| cow/1 | 1 | 1 | cow/1, dog/6, cow/5, cup/3, cup/10 |
| **dog/5** | **1** | 9 | **dog/5**, cow/10, cow/4, horse/6, dog/8 |
| horse/1 | 1 | 1 | horse/1, cow/5, cow/4, horse/6, horse/5 |

**Door alone: top-1 6/10, recall@8 9/10.** On three of these ten (pear/2, pear/3, dog/5) the door
ranks the truth **first of forty** and the matcher puts it 3rd, 6th and 9th of thirteen. On two more
(tomato/1, tomato/2) the door is 2nd–3rd and the matcher 12th and 7th. The candidate sets differ
(door: all 40; matcher: the 12-object harness shortlist), so the two ranks are not like-for-like —
but on pear/2, pear/3 and dog/5 the matcher had the truth *in hand* and ranked it below objects the
door ranks far lower. **The defect is in the matcher's seed/refinement, not in the representation.**

## c. The two `_relational_agreement` copies

- `matching/alignment.py:419` — the M37-extended copy: `checkable`, `candidate`, `edge_weight_fn`,
  `pre_a/pre_b`, `idx`, occlusion credit with edge weights.
- `matching/structural_similarity.py:956` — the older copy: no `checkable`, no `candidate`, no
  weight callbacks.

Which the shipped path calls: **alignment's.** `matching/joint_mcs.py:18` imports
`global_consistency_alignment` from `matching.alignment`, and the aligner's inner loops call the
module-local `_relational_agreement` (`matching/alignment.py:1312`, `:1321`). The structural copy is
reachable only from `organization_alignment` (`structural_similarity.py:1185`), itself called only
from `structural_intersection` (`:1593`) — a template builder the placement score does not import
(joint_mcs imports three *other* helpers from that module, `_lookup_edge_params`,
`_lookup_edge_params_oriented`, `_pair_edge_sim_typed`).

Equal? **No — and they cannot be made equal by aliasing**: the alignment copy has modes the other
does not implement, so aliasing would silently change the legacy template path. Verdict: the
structural copy is dead *for the shipped score*, live for a template path that has its own tests;
it stays, with the registry of dead paths noting the reason. Removing it is a separate change with
its own test target.

## d. `interior_field_for` in the placement graph build

**It is computed in the build.** `orchestration/pipeline.py:1774-1782`, inside `Pipeline.step()`
(`:1101`), called for every image from the settle loop: `_iff(observation, _lum)` and its `interior`
plane is handed to `build_view_descriptor_from_chains` (`:1790`). `matching/placement_frontend.cell`
reaches it via `placement_cache.get_or_build` (`matching/placement_cache.py:75`).

Cost, measured by profiling one cold cell (`apple/10` view `022-000`, `cProfile`): **21.5 s
total**, of which `dynamics/settle.step` 14.3 s, `observation_2d.from_image` 6.1 s (2 calls),
`lenses/peak_lens.step` 2.1 s. The interior field's own share is inside `step`'s 14.3 s and is not
separately attributable at this profiling depth — **cost to separate it: one finer profile, minutes**.
Nothing needs to be moved: the field is already computed once per image, before the graph exists.

## e. `perception/filters.py:82` — BT.601 on encoded values, on the shipped path?

**Yes, on the shipped path.** `illuminant_estimate` (`perception/filters.py:79-94`) computes
`lum = 0.299 R + 0.587 G + 0.114 B` and thresholds on it; it is called by `color_constancy`
(`:95-105`), which is called from `Observation.from_image` (`perception/observation_2d.py:763`) —
i.e. for **every image, before any graph exists**. The coefficients are BT.601 luma applied to
sRGB-encoded values, and the mask it builds chooses the "white" pixels whose mean is the illuminant.

So the fix is needed, and it is a **representation change with a stated movement**: linearise before
weighting (`linear_grey`), which moves every cell that uses the corrected image. Because the pins
must stay bit-identical *with new flags off*, it ships as a flag (`PLACEMENT_ILLUMINANT_LINEAR`,
default **off**) with the movement measured on the five pinned pairs when on. Not done in Part 0
(read-only); it is queued in Part 3 (S1's neighbourhood) as a declared bug fix.

## f. The two coverage numbers, kept apart

**(i) share of places that own at least one dense node** — `Topology/p0_diagnosis.py --coverage 20`,
20 stored views (`000-000`), arm B (dense on):

- **0.205** of places own ≥ 1 dense node (mean **331** of **1,604** places per image; **1,088**
  dense nodes carrying an owner, i.e. **3.3 dense nodes per owning place**).
- share of the image under those nodes' supports (πr² per owned node, clipped, **overlapping so an
  upper bound**): **0.981** — the owned supports reach essentially the whole frame; the union would
  be smaller and is **not measured** (it needs a mask union, cheap but not done).

Earlier numbers (8.5 % and 14.8 %) were single views; the 20-image mean is **20.5 %**, and the
single-view spread is wide enough that a single view is not a measurement.

**(ii) share of dense nodes whose anchor place was matched** — this is the read's own `coverage`
column, computed by `matching/placement_join.py:1239-1256` (`_cov_a`, `_cov_b`,
`n_anchor_matched_*`). From the 16-query k=1 read: **0.82–0.94, mean 0.90** (see the table in §b).

They are not the same statement and must not be averaged together: two thirds of the places carry no
dense node at all, while nine tenths of the dense nodes that exist sit on a place the alignment
matched. **The dense layer is sparse in places and well covered in nodes** — which is why "coverage"
as a single number has been misleading in every report that quoted only one of the two.

---

## What Part 0 changes downstream

1. **The read must use the shipped door's shortlist** (§a): recall@8 0.88 against 0.62 on the same
   rows. Every read from here builds its shortlist through `matching.placement_recognise`
   (`matcher=False`).
2. **Part 1's repair is the right target, and it is not the whole story** (§b): the door alone gets
   6/10 top-1 on the queries the matcher fails, so the matcher's *seed and refinement* cost accuracy
   the representation already had. The seed boost (M46) is the first mechanism aimed there; Part 3's
   S5 (graded layout presence) and S3 (neighbourhood signatures) are the same target.
3. The colour path's BT.601 grey (§e) is a real defect on the shipped path and ships behind a flag
   with its movement measured.
