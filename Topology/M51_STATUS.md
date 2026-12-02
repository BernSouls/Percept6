# M51 STATUS

## STEP 0 — both open items closed

| item | status | evidence |
|---|---|---|
| drift | **{} (empty)** | `registry_drift()` → `{}`, `underived_classes()` → `{}`. Eight classes got derived axes in M50; `PEAK_CHAIN` is a declared graded subset (`GRADED_SUBSETS`); `CORNER_CONTENT` and `ORIENTATION_RICH_12_5` are **BINS_ONLY** with their emitters named (`lenses/corner_lens.py`, `perception/rich.py`); eleven structural labels (`EDGE`, `DEGREE`, `TOPOLOGY`, …) are **NOT_POPULATIONS** with a reason each. Nothing is left silently unclassified. |
| 0a orphan census | **NOT RUN** | `Topology/m34_audit.py` is the harness; the batch was not run this turn. |

## STEP 1 — per-axis discrimination

**NOT RUN.** No number stands behind an axis choice yet.

## STEP 2 — the combined place signature (PLACE_SIG)

**BUILT, reachable, pushed.** The merge across a place's scales changed from MEAN to MAX
(`perception/pooling.pooled_signature(combine="max")`: elementwise max over the scales per axis,
renormalised), which is the fix for the measured M47 defect — the mean over a place's whole support
scored 0.771 against the dense field's 0.887 at k=1.

Reachability (the five-part contract):
1. **Call chain:** `matching/placement_matcher.build_side` → `matching/placement_pool.side_pool` →
   `perception.pooling.pooled_signature(combine=...)` → stored in `Side.pool` → read by
   `matching/placement_pool.seed_cells` → `rescore_rows:869` opens candidate cells → alignment →
   `score_shipped`. The producer is single, so the stored reading and the live reading cannot diverge.
2. **Integration test:** `tests/test_m51_combined.py` 4/4 — flag OFF is the frozen pin
   `0.3318384190899538` to 1e-12; flag ON (seed + combined) moves the score and
   `FAILURES["pool_seed_cells"] > 0`; **mutation**: forcing the merge back to the mean under the flag
   reproduces the un-combined answer exactly, so the test fails if `combine` is a constant.
3. **Printed demo:** the five pins under seed+mean vs seed+max — see the table below.
4. **Flag / key / bundle:** `PLACEMENT_POOL_COMBINED`, `PLACEMENT_POOL_MAXPOOL` declared in
   `parameters/_text.py`, added to `eth80_frontend._FRONTEND_SWITCHES` (so `placement_cache.key_for`
   moves), bundle re-frozen.
5. **Committed and pushed.**

### The demo, and the honest negative

| label | seed + MEAN merge | seed + MAX merge | movement |
|---|---|---|---|
| same-object | 0.330572933 | 0.330572933 | +0.000000 |
| same-class apple | 0.305912601 | 0.305912601 | +0.000000 |
| same-class cup | 0.413821260 | 0.413821260 | +0.000000 |
| cross-class cup | 0.291512708 | 0.291512708 | +0.000000 |
| cross-class car | 0.297404637 | 0.297404637 | +0.000000 |

**The merge itself moves no pin.** The seed opens the same top-1 cell per node either way, so the MAX
merge changes the stored population but not the decision it feeds. It is built, reachable and
switchable, and on this evidence it earns nothing: it stays OFF, and the next step is the measurement
that would show whether it separates places at all (Step 1), not more wiring.

## Blockers

None. Nothing errored; the runs above are complete.
