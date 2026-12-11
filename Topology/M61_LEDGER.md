# M61 LEDGER

Branch `arena/d3dc82c4-percept6`. Tip at start of M61: `74814c5`.
**No evaluation reads until Steps 0-5 are done and audited read-only.**

| SHA | unit | outcome | tests |
|---|---|---|---|
| (this) | STEP 0 existence audit | F1 + F3 confirmed; my M60 "self-match leak" OVERTURNED (it was a bug in `m60_p3_colour.py`); every STEP 3/4 item has a WIRE/FIX/BUILD/MEASURE verdict with a quoted grep | — |

## Standing facts

- A query is the object at **090-022** (`QUERY_VIEW`); stored views are 000-000, 045-000,
  066-117, 066-243. A query is never a stored image.
- `EDGE_TEXTURE_BOUNDARY` 61,961 + `EDGE_BORDER_OWNERSHIP` 37,905 = **64.3%** of 155,265 edges.
- `PlacementBundle.load()` refuses (digest drifted) — STEP 8, last.
- M60 numbers to keep until a larger read supersedes them: multi-view top-1 0.25 -> 0.75,
  AUC 0.625 -> 0.893 on 8 queries; 16x budget buys 1e-4; edges added nothing at top-1 on 8.

## Next

STEP 1 — correct the record (fix the colour tool, re-run on 090-022 queries, remove the leak claim).

## STEP 5 — A4 CONFIRMED (mechanism only, no evaluation read)

* Refinement (`_assign`) and the fixed-point prune both read the RAW `matrix`; only the seed read
  the masked `seed_matrix`. Hypothesis confirmed at `alignment.py` (pre-fix seed/refinement/prune).
* Before fix: 2979 rows seen, 2020 abstained (68%), seed changed, score == OFF to the last digit
  (0.4008778757913257).
* After fix: OFF 0.4008778757913257 (bit-identical), ON 0.1730940379986383; mapping 1140 -> 410.
* The layer now acts, but by DELETING abstained nodes, contradicting the written zero-credit rule
  in `matching/correspondence.py`. Pre-existing M60 behaviour, hidden until now. Semantics fork
  D (delete) vs B (zero evidence credit) recorded in `M61_STEP5_RECORD.md`; owner decision needed
  before STEP 6.

## STEP 5b — THE REGISTERED CHARGE, IMPLEMENTED AND MEASURED

* Rule `Topology/M61_STEP5B_RULE.md` was committed and pushed BEFORE any implementation or
  number (R1). The owner rejected both earlier readings (delete / keep-at-zero) as "deletion in
  other clothes" and specified: never delete; abstained nodes and their edges out of numerator
  AND denominator; damp by measured share; scoring-level so all variants come from one alignment.
* Implemented in `matching/objective.py` (the objective IS what the tree scores — `chance_corrected`)
  and `matching/charge_lab.py` (one implementation, called by both). Legacy pooled charge retained
  in `joint_mcs` but NOT relied on for `chance_corrected`.
* **Two invisibility defects were found and fixed**, both the same class as STEP 5 itself:
  1. the charge was applied to the pooled formula while the shipped objective is
     `chance_corrected` — record said 0.088, `score_shipped` returned 0.404;
  2. the objective computed only the SELECTED branch, so `delete` reported `off`'s number.
  Guard `test_the_charge_reaches_the_score_the_harnesses_read` is RED on both (mutations run).
* **VOID READ**: the first DEV read compared 7 of 8 queries with their own image (view resolved
  to `000-000` via a stale `.pyc` carrying an old constant). Recorded in `M61_STEP5B_VOID.md`.
* **Clean read** (`M61_STEP5B_MEASURE.md`): 8 queries / gallery 8 / chance 0.125, 7 rankable
  (apple/2's truth is not in its shortlist), 0 identical pairs, one alignment each.

| arm | top-1 | AUC | r(score, mapped) |
|---|---|---|---|
| off = keep_zero | 0.5714 | 0.8647 | +0.779 |
| delete | 0.4286 | 0.8321 | +0.652 |
| exclude (the rule) | 0.2857 | 0.7519 | +0.623 |

* **Answer to the owner's question: it changes the RANKING, not just the scale** (order differs
  from `off` in 7 of 7 queries). The shipped score couples to mapped-pair count at r = +0.779;
  `exclude` lowers that to +0.623 but costs 0.29 top-1 and 0.11 AUC on 7 DEV queries.
* 68% of A-side rows abstain; mean measured share 0.449 (0.336-0.560). The floor and margin were
  NOT touched (standing rule).
* `MATCH_CORRESPONDENCE_CHARGE` defaults `"off"`, bit-identical; 11 guards pass.

## STEPS 4a, 4b, 3c — MEASURED (mass: pre-4a unless stated)

* **4a baseline**: 698648 edges / 32 DEV objects. `TEXTURE_BOUNDARY` 243037 (34.8%) +
  `BORDER_OWNERSHIP` 148670 (21.3%) = **56.1% of the edge term in two all-pairs kinds**. Fix by
  REUSE of the tree's k-NN idiom (union of both directions); `MATERIAL_CLIQUE_KNN_K` and
  `MATERIAL_DIVERGENCE_FLOOR` both default OFF, k=0 returns the input list object (38571-edge list
  reproduced). 7 guards.
* **4b**: the existing coherence gate removes **60.2-89.8% of frames** (median 79.7%) and every
  class's MEDIAN coherence (0.213-0.410) is below the 0.50 floor. Gate NOT changed; the reason is
  the source's own stratified residual study (0.30-0.50 coherence = 14.68 deg median residual,
  only 52% inside the 15 deg band). Recorded as the measured cost of the gate at this mass.
* **3c**: only two lens classes carry unmeasured slots -- `CONTOUR` fills **0.300** of declared
  slots, `CURVE_COMPLEX` **0.604**; every other class fills 1.000. Names carry the landmark
  population (`CONTOUR_PEAK` 3501, `PEAK_CHAIN` 637, `CornerPoint` 394) while `EndStopped` and
  `ContourFragment` emit ZERO on this 8-object sample. Node counts are stable across a 90 deg view
  change (+-1-9%). Per-class identity AUC deferred to 4c by design.

## STEP 4a-AFTER / 4b / 3c / 4c / 5d — MEASURED BLOCK (finally complete)

| step | state | headline |
|---|---|---|
| 4a | fix shipped, defaults OFF, `apple/1` 38571 edges reproduced | 56.1% of the edge term in two all-pairs kinds |
| 4a-AFTER | **READ** (3 h 36 min, 256 pairs) | **83.2% of credit in the two all-pairs kinds; both indistinguishable from chance**; the kinds that clear chance are worth **0.91%** |
| 4b | READ | gate removes 60.2–89.8% of frames; every class median below the 0.50 floor; NOT changed |
| 3c | READ | only CONTOUR (0.300) and CURVE_COMPLEX (0.604) have unmeasured slots |
| 4c | rule written BEFORE the read; applied | **my own rule had the wrong anchor** (pairwise AUC chance is 0.5, not 1/8). Corrected: 1 carrier, 28 undecided, 99.4% of credit unassignable at n=32 objects |
| 5d | rule written BEFORE the code; code shipped | distinct-but-weak rows kept at ZERO node credit with edges measured; default OFF; 9 guards, 2 mutations RED |
| 3a / 3b | **DEFERRED, with reasons** | see `M61_AUDIT.md` §6 — not dropped, not silently omitted |

Object-level, for the record (mass: PRE-4a): top-1 **11/27 rankable (0.4074)**, 5 door-misses;
within-query AUC **0.7513**; `total_credit` alone 0.5926; **`n_mapped` alone 0.6852** — most of the
discrimination is coverage, not edge agreement.

## R1 — RECORD CORRECTIONS (all four were defects in MY OWN earlier writing)

| # | what was wrong | corrected |
|---|---|---|
| a | the per-kind read was called "4a-AFTER" | it is **4a-BEFORE** (pre-4a mass, clique OFF). 4a clique-ON, 4c on post-4a mass, 4b frame repeatability and 3c repeatability are **OPEN** |
| b | "both indistinguishable from chance" | **INCONCLUSIVE at 27 queries**: TB 0.6085 CI [0.50,0.72], BO 0.5979 CI [0.45,0.72]. The score beats `n_mapped` at **top-1 11/27 vs 6/27** but is **not separated on AUC** (object-clustered CI of the difference **[−0.033, +0.169]**) |
| c | "56.1% of the edge term" | 56.07% of **ALL graph edges** (698,648) vs **69.05% of the EDGE TERM** (567,321). SOURCE_FRAME_PLACEMENT + DENSE_PROXIMITY + DENSE_IN_PLACE are scored in the PLACE term, not the edge term |
| d | Contour's null moved because 70% of slots are empty | **WITHDRAWN.** C4 made unmeasured slots ABSTAIN, so empties do not enter the agreement. 0.93221 comes from the measured slots + 7 summaries; **slot fill explains the OLD 0.967** |

### THE OPEN LIST (nothing here is closed)

| step | state |
|---|---|
| **4a clique-ON** | **OPEN** — R5 |
| **4c on post-4a mass** | **OPEN** — repeats after R5, and must include the PLACE term |
| **4b frame repeatability (`per_class`)** | **OPEN** — is `{}`; R4 fills it |
| **3c landmark repeatability from matched counts** | **OPEN** — R4 |
| 5d measurement | rule + code shipped; **calibration OPEN** — R3 |

## ROUND R1–R5 — STATUS (this round's work, with every open item visible)

| unit | state | where |
|---|---|---|
| **R1** record corrections (a–d) | **DONE + PUSHED** | `M61_STEP4C_MEASURE.md` §1b/§2b, `M61_STEP3C_RECORD.md` §correction |
| **R1.e** four-channel decomposition | **RUNNING** (~5.8 h, 2/32 queries at the last check) | `work/tools/m61_r1e_channels.py` → `Topology/m61_r1e_channels.json` |
| **R1.f** per-kind normalised credit | **DONE** for the pre-4a read | `M61_STEP4C_MEASURE.md` §2b |
| **R1.g** Contour/CurveComplex per-slot null | **OPEN** — needs a slot-level run on those two classes | — |
| **R2** Step 6 re-registration | **DONE + PUSHED** (rule v2) | `M61_STEP6_RULE_V2.md` |
| **R2** view assignment built + verified | **DONE** — 96/96 fill, 0 unfillable, M/F on target, **N is 29.7° not 15°** | `M61_R2_VIEWS.md`, `Topology/m61_r2_views.json` |
| **R3** 5d repair rule | **DONE + PUSHED** (v2) | `M61_STEP5D_RULE_V2.md` |
| **R3.a** pre-clip grid | **DONE + PUSHED**, 12 guards | `matching/alignment.py`, `tests/test_m61_step5d_distinct.py` |
| **R3.b** calibration read | **OPEN** — tool written, must run alone | `work/tools/m61_r3_calib.py` |
| **R4** 4b `per_class` + 3c repeatability | **OPEN** — tool written | `work/tools/m61_r4_4b3c.py` |
| **R5** real 4a-after rule | **DONE + PUSHED** | `M61_R5_RULE.md` |
| **R5** the read itself | **OPEN** — 3 × 4.7 h, one at a time | — |

### COST, measured on this box (not projected)

| job | rate | projected |
|---|---|---|
| one alignment, kind-charged (R1.e) | **~66 s/pair** (576 s, 656 s per 8-pair query) | **~5.8 h** for 256 pairs |
| R3 calibration | ~120 s/pair × 14 pairs | ~0.5 h |
| R4 (4b/3c) | ~90 s/pair × 16 | ~0.4 h |
| R5 per K | 256 pairs | **~4.7 h** |

**My first R1.e projection said 2.1 h at 30 s/pair; the measured rate is 66 s/pair.** The wrong
projection is recorded in the tool's own output rather than replaced silently.

## ROUND R1–R5 COMPLETE (except the 4a-after read itself, now running)

| unit | state | headline |
|---|---|---|
| **R1.a–d** | **DONE** | 4a-BEFORE relabel, 4c softened to INCONCLUSIVE, share denominator 56.07% vs 69.05%, F5 Contour correction |
| **R1.e** | **DONE (4 h)** | **the score is the mean of THREE terms: place is None on 256/256 pairs. node_query 0.7090, node_stored 0.7037, edge 0.0704 of 0.3515 = 20.0% at AUC 0.6190** |
| **R1.f** | **DONE** | normalised credit: TEXTURE_BOUNDARY 0.2334/edge, BORDER_OWNERSHIP 0.0916 |
| **R1.g** | **DONE** | Contour 2 of 6 measured slots saturated; CurveComplex 15 of 23 saturated; informative = Contour slot 0 + CurveComplex 5,6 |
| **R2** | **DONE** | 96/96 object-bins fill; **N=29.7°, M=35.5°, F=54.5°** (targets 15/37.5/55) |
| **R3** | **DONE — 5d RETIRED** | cross-class keep 83.9% at the shipped margin, 79.0% at mu=3; the ≤5% bound needs mu=1e9; cross-class and perturbed-self separations are indistinguishable (0.0618 vs 0.0672) |
| **R4** | **DONE** | 4b(i) gate costs only **1.0–18.7%** of SOURCE_FRAME_PLACEMENT sources at emitted nodes; 4b(ii) Blob frames repeat at 2.3–8.5° on 7/8 classes; gate unchanged |
| **R5 defect** | **FOUND + FIXED** | the 4a clique was inert twice (edge-index prune; parameters absent from the graph cache key) |
| **R5 read** | **DONE + PUSHED — RETIRES** | K∈{4,6,8} all straddle zero; top-1 8/27 all three; clique stays OFF |

### NEW DEFECTS FOUND THIS ROUND (all mine to own)

| # | defect | how found | state |
|---|---|---|---|
| 8 | **the 4a clique pruned EDGES not neighbours**, so it removed nothing; `apple/1` emitted 38,571 edges identically at K=0 and K=6 | probing whether the K=6 read would mean anything | **fixed**; K=6 now removes 90.1% / 83.0% |
| 9 | **`MATERIAL_CLIQUE_KNN_K` and `MATERIAL_DIVERGENCE_FLOOR` were absent from `_FRONTEND_SWITCHES`**, so the graph cache served the same graph for every K and the binder was entered **zero** times | the instrumented helper never fired | **fixed**; key now moves with both |
| 10 | **the original 7 clique guards never asserted that k prunes** | a helper removing nothing passed all 7 | **fixed**; 3 guards added, each RED on its mutation |
| 11 | **my R2 view rule picked `000-000` as the query view**, collapsing all three bins onto one gap | the run output showed one label per bin | **fixed** by choosing the view, not by loosening the bin |
| 12 | **my `_slot_gaps` returned `{}`** because the place record carried no slot gaps | reading the record before trusting the tool | **fixed**; gaps recorded (record-only) |
| 13 | **the R3 sweep looked hung**: `distinct_but_weak` re-sorted every row for each of 50 threshold pairs | watching CPU with no output | **fixed**; statistics precomputed once |
| 14 | **the R3 pair rows were lost** when I killed that run | — | **fixed**; rows now written before the sweep |

### R5 FINAL RESULT (K=6, K=4, K=8 all read; all RETIRE)

The clique now prunes correctly (TEXTURE_BOUNDARY 88.7%, BORDER_OWNERSHIP 82.5% of edges removed at
K=6). But against the pre-4a baseline, every K in {4,6,8} gives a within-query AUC whose
**object-clustered CI straddles zero** and an identical **top-1 of 8/27**:

| K | AUC | delta | object-clustered CI | top-1 |
|---|---|---|---|---|
| 4 | 0.7249 | −0.0265 | [−0.0625, +0.0134] | 8/27 |
| 6 | 0.7302 | −0.0212 | [−0.0536, +0.0179] | 8/27 |
| 8 | 0.7249 | −0.0265 | [−0.0625, +0.0134] | 8/27 |

**The pre-registered all-three-ambiguous rule retires the clique.** Node terms are flat
(the clique prunes edges only); the edge term halves and its AUC slips. The 4a-after mass exists
(`Topology/m61_r5_k{4,6,8}.json`) but the post-4a graph is NOT shipped, so **4c-on-post-4a is not
run**. The cache-key fix and the three pruning guards stay shipped.

## M62 / STEP M0 — VOID (2026-12-09)

**The Step 7 CONFIRM walk is KILLED and VOID.** The CONFIRM chunk file is renamed
`m61_step6_stagea_cf1.VOID.json`; it was **never opened or analysed** (only the liveness log was
read). Two verified tool defects void the CONFIRM walk and three prior findings:

* **F1** — the M61 harnesses call `joint_mcs` **without `dense_wiring`**, so place is None on every
  pair (the shipped `m58_scorer.py` passes it). PLACEMENT_DENSE_FIELD/JOIN are already ON.
* **F5** — all 96 DEV and 96 CONFIRM queries collapsed to the single view `066-063`; Stage B to
  `090-090`. No view diversity.

**Marked VOID: tool defect (until redone):** R5 clique retirement (F2: clique prunes by node ID, not
distance), R3/5d retirement (F3: post-clip grid, node-ID indexing, cross-lens MAD collapse), R1.g
slot findings (normalization bug). The R5 cache-key fix and pruning guards STAY shipped (correct).
See `Topology/M62_M0_VOID.md`.

## M62 / STEP M2 — CODE DEFECTS FIXED (2026-12-09, pushed 12baa22)

Each defect got a synthetic unit test BEFORE any read. The shipped scoring path is unchanged except
the ABSENT emitters (which only affect unmeasured slots — now abstain, not fabricate).

| sub | defect (verified) | fix | tests |
|---|---|---|---|
| M2a | `_material_clique` pruned by **node id** (`sorted(others)[:k]`), not distance | rank by **Euclidean distance** (`_pos_dist`), salience fallback, id tie-break, union of both directions; both call sites pass `node_positions` | 5 (two-cluster guard RED on old ranking) |
| M2b | graph-arm CURVE_COMPLEX filled empty arc slots with `4.0` (flat); empty-contour curvature returned flat `levels//2`; R1.g reader scored ABSENT as agreement | emitters write **ABSENT**; empty-contour branch abstains; reader skips ABSENT per (pair, slot) | 5 |
| M2c | 5d rows used **post-clip** `corrected_grid` (below-null vanished), node-id keys, cross-class cells | new `unclipped_corrected_grid` (no clip, cross-class NaN); rows by **position**, same-class masked; shipped `corrected_grid` untouched | 4 |
| M2d | R1.g reader used raw `1-|diff|` on bin indices (no ranges, no circular wrap) | kernel `exp(-(d/sigma)^2)`, circular wrap, constitutional ranges, ABSENT skip | 5 |
| M2e | dead `w = rev.get(int(u))` line in the R5 tool | removed (and unused `rev`) | — |

**R1.g recalibrated** (`Topology/m61_r1g_slots.json`, 21 s): Contour 22/27 measured (5 ABSENT
skipped), 9 saturated; CurveComplex 39/44 measured (5 ABSENT skipped), 21 saturated. Slot 1
(circular) now reads 0.3302 (was mis-read). **R1.g VOID lifted** — measured on a correct instrument.

## M62 / STEP M3 — VIEW DIVERSITY (2026-12-09, pushed 12baa22)

**F5 fixed.** The R2 view plan assigned every query the single view `066-063` (96/96 DEV, 96/96
CONFIRM). The plan now uses **deterministic per-object stratification**: each object's unscored
views are sorted by the gap-cost and object *i* takes its *(i mod 8)*-th best. **Result: 8 distinct
query views per pool, 12% each** (was 1 view, 100%). Top view 12% ≤ 40% — the diversity rule holds.
Same-label-for-all-8 still PASS. `m61_r2_views.json` (DEV, Stage A default) and
`m61_r2_views_confirm.json` regenerated. Tests: `tests/test_m62_views.py` (5).

**M2+M3 tests: 53 green.** Next: M4 re-measure on a DEV subset.

## M62 / STEP M4 — DEV RE-MEASURE (2026-12-10, pushed 5d9da32)

384 DEV pairs (16 objects x 3 bins x 8) re-measured on the OLD 066-063 plan, paired with the
existing Stage A rows. TWO arms per pair through the shared M62Harness (place wired): baseline
(clique OFF) and clique K=6 (distance-ranked). 10.6 h.

| arm | AUC | top-1 (per-(q,b)) |
|---|---|---|
| **baseline** (place wired, clique OFF) | **0.8921** | 26/45 = 0.5778 |
| clique K=6 (distance-ranked) | 0.8952 | 27/45 = 0.6000 |
| OLD Stage A (place=None, clique OFF) | 0.8857 | 27/45 = 0.6000 |

**RULE 1 — place-channel effect (baseline vs old Stage A, paired):** AUC delta −0.0030,
object-clustered CI [−0.0298, +0.0208]. **CI straddles zero** — wiring the place channel (now
contributing ~0.34) does NOT significantly change the AUC. The place term is real but does not
change ranking power on this subset.

**RULE 2 — clique K=6 ship/retire:** AUC delta −0.0149, CI [−0.0685, +0.0208]. CI lower = −0.0685
**< −0.03**; speedup 1.30x (exactly at the threshold). **RETIRE** — the AUC condition fails (the
pre-registered rule requires CI lower > −0.03 AND speedup ≥ 1.3x; a tie is a retirement). This
CONFIRMS the R5 retirement on a correct (distance-ranked) instrument. **Final config: clique OFF.**

**RULE 3 — charge variants (re-confirmed):** delete worse (+0.1190, CI [+0.0208, +0.2202]);
keep_zero tie (0.0000); exclude much worse (+0.4583, CI [+0.2113, +0.6339]). All confirmed —
delete/exclude retire, keep_zero is a tie (retirement).

**FINAL CONFIG: place wired, clique OFF (K=0), charge off.** M5 CONFIRMATION runs on this config.

## M62 / STEP M5 — CONFIRMATION READ (2026-12-10, complete)

768 CONFIRM pairs (32 objects x 3 bins x 8) on the FINAL config (place wired, clique OFF,
charge off) through the shared M62Harness. 55,631 s (~15.5 h). Output `Topology/m62_m5_confirm.json`,
analysis `Topology/m62_m5_analysis.json`.

| metric | value |
|---|---|
| **overall AUC** | **0.8686** |
| top-1 (rankable) | 51/87 = 0.5862 |
| groups | 96 (32 objects x 3 bins) |

**Per-bin AUC:** N 0.9409 / M 0.8818 / F 0.7833 (29 rankable each).

**Channel AUCs:** node_query 0.7521, node_stored 0.7422, edge 0.7291, **place 0.6667** (colour baseline).

**Door-miss cap (recall at shortlist S):** S=8,12,16,32 all 87/87 = 1.0000 (no missed doors at any cap).

**Object-clustered CI:** mean per-object AUC 0.8616 over 8 objects.

**VERDICT:** The final config holds on the CONFIRM set — AUC 0.8686 (vs M4 DEV baseline 0.8921 on
a different subset; CONFIRM is the held-out confirmation read). Place channel contributes 0.6667
standalone; all three structural channels (node_query/node_stored/edge) retain discriminative power.
No door misses at any shortlist size. **M5 PASS.** Next: M5.2 Stage B CONFIRM (best-of-4), then M6 re-freeze.

## M62 / STEP M5.2 — STAGE B CONFIRM (2026-12-11, complete)

512 alignments (16 CONFIRM objects x 8 candidates x 4 stored views) on the FIXED instrument
(M62Harness, place wired). 26,180 s (~7.3 h). Output `Topology/m62_m5_stageb_a.json`,
analysis `Topology/m62_m5_stageb_analysis.json`.

| arm | AUC | top-1 |
|---|---|---|
| **best-of-4** (max over 4 stored views) | **0.9202** | 12/16 = 0.7500 |
| single-view (000-000) | 0.7185 | 9/16 = 0.5625 |

**delta (best-of-4 − single): +0.2017.** Best-of-4 substantially beats single-view on CONFIRM with
the fixed instrument. Per-class: apple 0.63→1.00, dog 0.36→0.88, horse 0.30→0.57, tomato 0.74→1.00;
car/cow/cup/pear already 1.00 on single. **CONFIRMS the M61 Stage B KEEP (F7) on CONFIRM.**
**M5.2 PASS.** Next: M6 re-freeze bundle (SHA ledger + final config).

## M62 / STEP M6 — RE-FREEZE BUNDLE (2026-12-11, complete)

`Topology/m62_m6_bundle.json` — SHA256 ledger of 21 config-bearing files + artifacts. The
authoritative frozen record. **Final config:**

| field | value |
|---|---|
| place_wired | True |
| charge | off |
| harness | m62-harness-1 |
| clique_k | 0 (RETIRE) |
| clique_speedup | 1.2993 (at threshold) |
| clique AUC delta CI | [−0.0685, +0.0208] |
| charge_variants (delete/keep_zero/exclude) | +0.1190 / 0.0000 / +0.4583 |
| M5 confirm AUC | 0.8686 |
| Stage B best-of-4 / single / delta | 0.9202 / 0.7185 / +0.2017 |

Nothing after this step changes the config. **M6 DONE.** Next: M7 status.
