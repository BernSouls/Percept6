# M48 — the pooling hierarchy, end to end, then ablate

Parts A, B and the Step-3 vertical slice are done and pushed. The ledger of every item is
`Topology/M48_STATUS.md`; this report carries the numbers behind it.

Branch `arena/c316ca3a-percept6`. Base `b91d396` (M47 close).

---

## Part A — clean state, then the illuminant

### (a) The tree, and the hygiene test

The M47 leftovers were put back at their original paths (329 files, still untracked) and
`tests/test_m32_design.py::test_t1_no_hardcoded_home` was rewritten to enumerate `git ls-files -z`
(os.walk fallback for a non-repository tree). It now tests the files the repository actually ships
instead of whatever happens to be on disk. `pytest tests/test_m32_design.py` → 5 passed. Committed
`b91d396`; the full suite then read **461 passed, 14 skipped, 4 subtests** in default order.

### (b) The illuminant, as a declared bug fix

**Confirmed.** `perception/filters.py:82` (called from `perception/observation_2d.py:763`) chose the
"white" pixels by BT.601 luma applied to sRGB-**encoded** values:

    lum = 0.299 * r + 0.587 * g + 0.114 * b          # on encoded [0,1] values

Weighting a non-linear signal is wrong twice: the coefficients are the 601 set, and the signal is not
light. The fix (BT.709 on linearised light, `PLACEMENT_ILLUMINANT_LINEAR`, default **OFF**) changes one
random 12×12 crop's estimate from `[0.805, 1.000, 0.936]` to `[0.596, 1.000, 0.508]` — a large change
on a coloured patch, which is the point: the old line was reading the encoding, not the light.

`tests/test_m48_illuminant.py` (4 passed) pins the contract: OFF reproduces the historical line
**bit for bit** (`np.array_equal`, not "close to"), ON differs on a coloured image, a neutral patch is
unchanged by it (both lines agree about grey), and the switch is in `_FRONTEND_SWITCHES` so
`placement_cache.key_for` moves across the flip — a cached graph can never be served across it.

**The movement, measured before it was allowed to matter.** Decision rule, fixed before the run: the
five pins keep same-object > same-class > cross-class with the flag ON, and on the 13 audit cells the
truth's margin over the false mean must not fall.

Five pinned pairs (`Topology/m48_illum.py --pins`, `Topology/results/m48_illum_pins.json`):

| pair | OFF | ON | movement |
|---|---|---|---|
| apple1-035-045 × apple1-022-000 (same object) | 0.332528953081 | 0.331838419090 | −0.000691 |
| apple1-035-045 × apple2-035-045 (same class) | 0.308506848506 | 0.307705067393 | −0.000802 |
| cup1-035-045 × cup2-035-045 (same class) | 0.412821128016 | 0.412821130615 | +0.000000 |
| apple1-035-045 × cup1-035-045 (cross class) | 0.289798162934 | 0.290705973040 | +0.000908 |
| apple1-035-045 × car1-035-045 (cross class) | 0.296661074237 | 0.296342616666 | −0.000318 |

Every OFF column equals its pin to 1e-12 (**bit-identical with the flag off**, as required). Ordering
holds with the flag on and off — apple: 0.331838 > 0.307705 > 0.296343 > 0.290706. (The cup same-class
pair sits at 0.41 on its own baseline; the claim is the apple family's ordering, which is what the pins
were built to say, and that is how it is checked in the script.)

13 audit cells for `apple/10` (`--cells 13`, 26 cells ≈ 10 min):

| flag | truth | false mean | margin | AUC |
|---|---|---|---|---|
| OFF | 0.328667 | 0.273553 | +0.0551 | 1.000 |
| ON | 0.328515 | 0.273783 | +0.0547 | 1.000 |

Movement: mean +0.000200, min −0.000718, max +0.001159, truth −0.000153.

**Verdict: the fix is real and the wiring is correct, but the pre-declared rule fails — the margin fell
by 0.0004.** So the flag stays OFF, exactly like `PLACE_POOL`: the bug is fixed in core, the switch is
documented, in the cache key and in the bundle, and nothing ships on it until an ablation pays for it.
No score in the product moved: with the flag off every pin is bit-identical.

---

## Part B — the four pooling defects

All four are in `perception/pooling.py`; the tests are `tests/test_m48_pooling.py` (10 passed).
The registered `PLACE_POOL` layout changed from 7 to 8 axes — the absolute level became its own axis,
because contrast alone cannot recover it.

**B1 — the normaliser was the window's own mean (confirmed defect).** `weber()` divided a window by
*its own* mean, so a flat patch read 0.0 on every element whatever its brightness. That is why M47's
colour axes came out near-constant across places and nothing noticed. Now `weber(values, reference)`
and `level_channels(window_mean, surround_mean)` normalise against the **annulus** (`annulus(radius)`,
inner 1.25×, outer 3× the support) and return two separate readings: a contrast channel
`(w − r) / (|r| + eps)`, invariant to a global level shift, and an absolute channel
`log2((|w| + eps) / (|r| + eps))`, which a global shift *does* move. Tests: a bright patch on a dark
field reads `lum_abs` 2.09 while a patch at its surround's level reads 0.00; scaling the image and
lifting it by 40 code values moves `lum_con` by < 0.15; the annulus has a hole in the middle and sums
to 1.

**B2 — the gate was silently a no-op (confirmed defect).** `pooled_patch` passed the whole interior
*field* to `gate()`, which expects a window-shaped array; every mismatch fell back to the ungated
window. The field is now sliced onto the window (zero outside the frame), and the share of the window's
weight that falls on the interior is returned as `cover` — the confidence a place carries. A place
below `GATE_FLOOR = 0.25` **abstains** from the image's reading instead of voting with noise.
`place_population` weights each place by its coverage. Tests: a known background patch reads cover
0.00 and adding it to a reading changes nothing; a window straddling a bright/dark edge reads a higher
contrast when the interior covers only the bright side. **Partly:** the coverage is computed and used
at build time, but it is *not yet stored in the record* (`orchestration/pipeline.py:1774-1782` still
computes the field live) — that is the remaining half of B2, and it is what makes a stored view need no
live graph.

**B3 — argmax-and-count over an uncentred cosine (confirmed defect, repair measured).**
`place_pool_bag` binned each place's population argmax and counted bins; comparison was cosine over
counts. `place_population` now returns the **soft sum** of its places' populations (weighted by
coverage, divided by the weight sum), and `pool_similarity` is
`core.population.population_similarity_measured` — centred, chance-corrected, abstaining on flat axes,
returning `(None, 0.0)` when nothing is measured. The old bag survives only as the a8 comparison arm
and carries a docstring saying nothing ships on it. **Honest negative:** self-similarity is exactly
1.0 and a uniform pair abstains as designed, but *unrelated objects do not approach 0* — red square
vs blue square on identical geometry reads **0.788**; the worst pair (stripe vs red) reads 0.619. The
weighted mean over eight axes is too forgiving when five axes agree about shape and only colour
disagrees. That is a Part C build item (axis weighting / sharper populations), not a number to paper
over.

**B4 — the place's own scale.** `pooled_signature` pools at `POOL_SCALES × place["scale"]` from the
place's recorded scale, never from the nearest-neighbour spacing; a missing scale is a stated default
(4.0 px), not a silent zero. Tests: doubling the recorded scale changes the reading; a place without a
scale still produces a reading at all three scales.

---

## SPEC CHECKLIST

| item | status | where / why |
|---|---|---|
| A(a) clean tree, hygiene test on tracked files | **BUILT** | `tests/test_m32_design.py:_py_files` (`git ls-files`), `b91d396` |
| A(b) illuminant linear light, declared, default off, movement stated | **BUILT** | `parameters/_text.py:PLACEMENT_ILLUMINANT_LINEAR`, `perception/filters.py:82`, `tests/test_m48_illuminant.py`; movement −0.0007…+0.0009, 13 cells −0.0004 margin ⇒ **stays OFF** |
| B1 surround-Weber + separate absolute channel | **BUILT** | `perception/pooling.py:weber/level_channels/annulus`, `tests/test_m48_pooling.py` |
| B2 interior gate + confidence, stored in the record | **PARTLY** | gate + `cover` + `GATE_FLOOR` built; record-storage at `orchestration/pipeline.py:1774-1782` not wired |
| B3 soft population sums, chance-corrected, abstention | **PARTLY** | `place_population`/`pool_similarity` built and self=1.0; unrelated 0.62–0.79, not ≈0 |
| B4 place scale from the record | **BUILT** | `pooled_signature` |
| B5 S2 gate re-run, 80 objects, k=1,2,4, gated and ungated | **NOT BUILT** | price: 80 objects × 3 views ≈ 90 min per arm set, ×2 (gated/ungated) ≈ 3 h, plus the record wiring B2 needs first |
| C L2 V2 region signature, L3 V4 part signature, L4 IT descriptor | **NOT BUILT** | price: ~2–3 days; entry points E1–E4 all absent |
| C `_SEED` (L2/L3 similarity creates candidate pairs) | **NOT BUILT** | `placement_matcher.rescore_rows` still skips value-0 cells (verified by reading; not patched) |
| D frame pooling (coherence cliff → weighted sum, placed-scaled windows) | **NOT BUILT** | price: ~1 day + pin measurement |
| E ablation ladder R0–R7 | **NOT BUILT** | depends on C |
| F matcher losses on pear/2, pear/3, dog/5, tomato/1,2, car/10 | **NOT BUILT** | price: ~4 h of instrumented runs |
| G S1/S3/S5/S6/S8 + blob scale audit | **NOT BUILT** | price: ~2 days |
| H the read (n ≥ 80, k=1/4, arms, CIs, MDE) | **NOT BUILT** | depends on C–F |
| I ship | **PARTLY** | bundle re-frozen after the registry change; full suite run; nothing turned ON because no mechanism passed its rule |

---

## Confirmed / refuted / unproven

* **Confirmed:** the illuminant used BT.601 luma on encoded values (`filters.py:82`); the change it
  makes on a coloured patch is large (`[0.805,1.0,0.936]` → `[0.596,1.0,0.508]`).
* **Confirmed:** `weber()` normalised against the window's own mean, which zeroes flat patches — the
  direct cause of M47's near-constant colour axes.
* **Confirmed:** the figure-ground gate never ran (shape mismatch fell back to ungated).
* **Confirmed:** the pooled bag was an argmax count compared by an uncentred cosine.
* **Refuted:** that fixing those four makes unrelated objects read ≈ 0 — measured 0.62–0.79.
* **Unproven:** whether the surround-Weber repair raises the place-pool AUC above the dense bag's
  0.887. The gate that would say so (B5) has not been run.

## Prices paid and projected

* 13 audit cells × 2 flag settings: 26 cells, 604 s (~23 s per cold cell).
* Five pins × 2 settings: 271 s.
* Whole-suite default order: 523 s (M47 close), re-run below.

## Numbers that moved

* Pins with the flag OFF: unchanged to 1e-12 (all five).
* Bundle: `code_digest` re-frozen after the `PLACE_POOL` 7→8-axis change; no shipped score reads
  `PLACE_POOL`, so no score moved.
* No default was turned on. `PLACEMENT_ILLUMINANT_LINEAR` OFF, `PLACE_POOL` unreferenced by the
  matcher, `POOL_SCALES`/`GATE_FLOOR` only reachable through `perception/pooling.py`.


---

# M48 continued — the slice into the matcher (Steps 0–3)

## Step 1 — the illuminant ships ON

`PLACEMENT_ILLUMINANT_LINEAR` now defaults to `1` (`parameters/_text.py:3620`). The tree then moves:
the five pins become **0.331838419, 0.307705067, 0.412821131, 0.290705973, 0.296342617** (ordering
same-object > same-class > cross-class kept; before the flip the same five read 0.332528953,
0.308506849, 0.412821128, 0.289798163, 0.296661074). The 13 audit cells move by −0.0004 of margin
(AUC 1.000 either way). The bundle was re-frozen: `code_digest 1477923d2e96ad58`.

**Cached graphs.** The switch is in `eth80_frontend._FRONTEND_SWITCHES`, so it is part of
`placement_cache.key_for`: every graph keyed under the old value is now a miss. There were **291**
graph-cache files and **295** side-cache files on this checkout; all of them rebuild on first use
(each cold cell ≈ 12–35 s). No cached graph is served across the flip — that is the point of the key.

## Step 2 (partly) — the comparison, in matrix form

`core/population.population_overlap_matrix` is the same arithmetic as
`population_similarity_measured` for every pair at once: centred cosine per axis against the uniform
null, flat axes excluded on either side, weighted mean over the axes both sides measured, 0.0 where
nothing was measured. Checked against the pairwise function on 54 random population pairs:
**max |difference| = 0.0**. 200 × 200 populations take 0.02 s, which is what makes a pooled
comparison admissible inside the matcher at all.

Still open from Step 2: the per-axis discrimination test on real ETH-80 views and learned axis
weights (the "unrelated ≈ 0" claim remains refuted: 0.62–0.79 on synthetic, median 0.688 on real
place pairs), and the build-time record storage of the pooled signature + coverage.

## Step 3 — the vertical slice: the pooled signature can create a candidate

**The wire.** `matching/placement_pool.py` computes a gated pooled signature per place and compares
pairs through `population_overlap_matrix`; `matching/placement_matcher.rescore_rows:869` calls it
before the candidate cap, so opened cells then run through the cap, the context and the LLR blend
exactly like kernel cells. A `Side` now carries `place_of_node` (its `places` tuple is the anchor
list in node order and is **not** index-aligned with `nodes` — the first attempt lost a whole side
and opened zero cells, which the counters showed as `seed_unmapped_sides: 1`).

**The floor is relative, and it had to be.** Measured on a real same-object pair (1606 × 1701
places): pooled overlap **mean 0.678, median 0.688, min 0.117, max 0.998**. An absolute floor of 0.60
therefore opens **1 909 152** of 2 731 806 cells and moves the pin only because a few of them win the
cap. The seed now opens at most `PLACEMENT_POOL_SEED_TOP` = 1 cell per node, and only when it beats the
`PLACEMENT_POOL_SEED_Q` = 99th percentile of that pair's own overlap, with the absolute floor as a
backstop. Opened cells are valued at `ALPHA` × the row's smallest kernel value, so a seed can never
outrank a kernel cell: it buys admission, not credit.

**The numbers** (`Topology/results/m48_seed_demo_{off,on}.json`, five pinned pairs, sparse path,
illuminant ON):

| label | score with the seed OFF | score with the seed ON | movement | cells opened (both directions) |
|---|---|---|---|---|
| same-object | 0.331838419 | 0.330147493 | −0.001691 | 2674 |
| same-class apple | 0.307705067 | 0.308906070 | +0.001201 | 5306 |
| same-class cup | 0.412821131 | 0.414452603 | +0.001631 | 7674 |
| cross-class cup | 0.290705973 | 0.288778069 | −0.001928 | 9919 |
| cross-class car | 0.296342617 | 0.294210028 | −0.002133 | 11802 |

Ordering holds with the seed on. **The mechanism flows; it is not yet a gain** — it lowers the
same-object score by 0.0017. It stays behind its flag, and the read decides it.

**The test that would fail if this were faked** (`tests/test_m48_seed_slice.py`, 3 passed in 84 s):
(i) OFF is the frozen pin to 1e-12; (ii) ON moves the score *and* `FAILURES["pool_seed_cells"] > 0`
(cells the kernel had at zero); (iii) **mutation** — force the overlap matrix to a constant and the
score is a different number, so a faked comparison cannot reproduce the result.

**Cost, and the fix that followed it.** Pooling 1606 × 3 scales per side was the dominant new cost.
The reading is now built ONCE in `placement_matcher.build_side` and stored in the payload
(`Side.pool`, `Side.pool_cover`), so it travels on disk with the side and the seed never repools:
measured **2.9 s** to build a side with the pool, a second call a disk hit with an identical reading
(`tests/test_m48_side_pool.py`, 4 passed; flag off pools nothing).

## What is still not built

L2/L3/L4 as *stored* signatures and the E1/E3/E4 entry points, the per-axis discrimination test and
learned axis weights, the record storage of the pooled signature and its coverage (B2's second half,
B4's recorded scale), Step 4's loss localisation, Step 6's frame pooling, Step 7's ladder, Step 8's
sites, Steps 9–10's read and ship. `Topology/M48_STATUS.md` carries them as NOT YET, one line each.

## The single next thing to build

Store the pooled signature and its coverage in the place record at build time
(`orchestration/pipeline.py:1774-1782`), keyed with the flags, so the seed stops recomputing 1606
populations per pair and a stored view needs no live graph. Everything else on the list gets cheaper
after that.
