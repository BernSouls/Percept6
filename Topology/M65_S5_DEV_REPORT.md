# M65 STAGE 5 DEV REPORT — RELIABILITY/COHORT FUSION, ALIGNER SPEEDUP, SWAP-BUDGET SHARE

Branch `arena/2d9c01ff-percept6`. Base: Stage 4 complete at `d05b66f` (`Topology/M64_S4_REPORT.md`).
Plan: `Topology/M65_S5_PLAN.md`. All numbers below are measured on the Stage 4 settled
architecture (`Phase 2R ON + MATERIAL_CLIQUE_KNN_K=6 + MATCH_SEGREGATED_CHANNELS=True`,
`MATCH_CHANNEL_DENSE_FIELD=True`, joined graph) with the Stage 5 switches described in §5.
**CONFIRM was NOT run (per the Stage 5 rule: STOP after DEV + report).**

## 0 — Headline (DEV single view 192 pairs; MV DEV 64 pairs × 4 stored views)

| metric | Stage 4 (`seg_default`) | Stage 5 (this report) | delta |
|---|---|---|---|
| DEV 3-bin AUC | 0.8958 | **0.9028** | +0.0069 |
| DEV 3-bin top-1 | 0.7708 | **0.7917** | +0.0208 |
| DEV per-bin (N/M/F) AUC | .9583 / .8958 / .8333 | .9583 / .9167 / .8333 | M +0.0208 |
| DEV per-bin (N/M/F) top-1 | .8750 / .6875 / .7500 | .8750 / .7500 / .7500 | M +0.0625 |
| MV best-of-4 AUC | 0.9375 | **0.9375** | 0 |
| MV best-of-4 top-1 | 0.8750 | **0.9375** | +0.0625 |
| MV per-view AUC 000-000 / 045-000 / 066-117 / 066-243 | .7083 / .8333 / .9583 / .8750 | .7292 / .8333 / .9583 / .8750 | 000 +0.021 |
| `t_align` median per pair (DEV) | 35.4 s (sum 8038 s) | **16.2 s** (sum 3278 s) | 2.2× faster |
| `budget_exhausted` (DEV) | BOUNDARY 91/192, SURFACE **192/192**, STRUCTURE 67/192, COLOUR 0/192 | **0/192 on every channel** | gone |
| `budget_exhausted` (MV, 256 views) | BOUNDARY 142, SURFACE 256, STRUCTURE 87, COLOUR 0 | **0/1024** | gone |
| MV `t_align` median per view | 34.0 s (sum 11366 s) | **17.2 s** (sum 4689 s) | 2.0× faster |

Per-channel standalone DEV AUC (pair-level, Stage 5 aligner + S5 nulls, reliability OFF on the
channel's own stored score):
BOUNDARY .7917 → **.8056**, COLOUR .8403 → **.8542**, SURFACE .9097 → **.9097**, STRUCTURE
.8611 → **.8681**. No channel regressed.

## 1 — Step 1: label-free channel reliability + cohort gate (`c40ef44`, analytic first)

Evaluated analytically FIRST on the saved Stage 4 DEV 192 + MV 64×4 rows (zero aligner replay,
zero null change) by `work/tools/m65_s5_step1_analytic.py`
(`Topology/m65_s5_step1_analytic.json`; reconstruction max abs diff 0.0 on both artifacts):

* **Step 1.1 per-pair channel reliability** `MATCH_S5_CHANNEL_RELIABILITY` (default OFF):
  `rel_c = max(floor, positive_evidence(s_c, mu_c) ** alpha)` for present channels.
  Chosen `alpha = 0.5`, `floor = 0.05` (pre-registered from the sweep: alpha 0.5 is the
  unique point that improves DEV 0.8958 → 0.9028 / top-1 0.7708 → 0.7917 AND MV best-4
  top-1 0.875 → 0.9375; alpha 0.25 leaves DEV unchanged, alpha 1.0/2.0 lose MV).
* **Step 1.2 cohort gate** `MATCH_COHORT_SIGNAL_GATE` / `MATCH_COHORT_SHRINK_FLOOR`:
  Stage 4 defaults 0.25 / 0.20 shut 35/48 DEV groups (median group max utility 0.2012).
  On the DEV utility distribution alone, `0.10 / 0.05` shuts 2/48 groups and gives the same
  DEV gain as reliability alone (0.9028 / 0.7917); the MV best-4 is unchanged (0.9375 /
  0.875 on the Stage 4 rows; 0.9375 / 0.9375 combined with reliability).
* `combined` (reliability α.5 floor .05 + cohort gate at shipped thresholds) = same DEV
  (0.9028/0.7917), MV best-4 0.9375/0.9375.

## 2 — Step 2: score-preserving aligner speedup (`9eb9ef4`, `4179d35`, `608a5d8`)

Hot-loop changes in `matching/alignment.py`, all **bit-identical** on the Stage 4 arm
(probe-pair verification map `after*_map.json` full equality; probe pair wall 124.7 s → 66.3 s):
`_relational_agreement` per-relation pre-resolution; `isdisjoint` compat checks; zero-term skip;
hoisted degree-0 flag; `_fuse`/`_pre` precomputed per-type pair sets (fuse exact + compatible
once per alignment). No flag; no null change (kernels untouched).

## 3 — Step 3: SURFACE cold-start / swap-pass budget share (`1748145`)

### 3.1 Bake-off on the 16-row DEV slice (`Topology/m65_s5_step3_probe.json`)

Slice: 4 DEV queries (apple/1, apple/2, car/1, car/2) × 4 candidates (truth + 3 shortlist
impostors), stored view 066-117, SURFACE channel symmetric align, Stage 4 config:

| arm | AUC | top-1 | gap | Σ t align (16 rows) |
|---|---|---|---|---|
| raw_dense (baseline) | 1.000 | 1.000 | +0.0381 | 351 s |
| raw_topk5 (per-row top-K cands, sparse path) | 1.000 | 1.000 | +0.0383 | 294 s |
| pooled24 (DENSE_FIELD → R=22 patches, stride 24) | 0.917 | 0.750 | +0.0225 | 242 s |
| pooled32 (DENSE_FIELD → R=30 patches, stride 32) | 0.917 | 0.750 | +0.0239 | 257 s |

* **Patch pooling REJECTED**: losers on discrimination (car/1 truth 0.2766 → 0.2719 while
  impostor car/6 rises to 0.2805) and no longer faster after Step 2. Pooling raises truth AND
  impostors on the 4-candidate group (truth−best-impostor gap 0.1095 → 0.0423 at stride 24).
* **top-K sparse `cands=` NEUTRAL**: same AUC/top-1, gap +0.0383 vs +0.0381, 16% less time;
  the sparse path is budget-bound, not matrix-bound (BOUNDARY forward 27.06 s sparse vs
  27.13 s dense). Not wired (prototype only).

### 3.2 THE WINNER: swap-pass budget share (`MATCH_S5_SWAP_BUDGET_SHARE`)

Diagnosis: `_swap_pass` runs its coupled-swap sweeps BEFORE the next assignment refinement
round. On SURFACE/BOUNDARY the swap candidate list is 10–30× the pair budget (probe pair:
11,175 swap candidates vs 200,000 evals), so **sweep 0 of round 1 consumed the WHOLE
`MATCH_ALIGN_MAX_PAIR_EVALS`** (exhaustion at candidate 1,155 of 11,175) — the assignment
refinement never ran and the aligner returned a 1-round mapping.

With the share ON the swap pass may spend at most `share × max_pair_evals` across the whole
alignment and the rest is reserved for refinement (probe pair, forward, share 0.10):

| channel | share OFF (Stage 4) | share 0.10 | rounds / exhausted |
|---|---|---|---|
| SURFACE | 0.373718 (10.5 s) | **0.375343 (5.3 s)** | 1 exh → 3 converged |
| BOUNDARY | 0.377754 (26.6 s) | **0.377635 (4.7 s)** | 1 exh → 3 converged |
| COLOUR | 0.474028 (1.4 s) | 0.476561 (0.4 s) | 3 converged both |
| STRUCTURE | 0.458482 (2.0 s) | 0.456533 (0.6 s) | 3 converged both |

4-candidate apple/2 group (SURFACE symmetric): truth−best-impostor gap 0.1095 → **0.1107**
at 42.6 s vs 106.8 s. Share sweep: SURFACE flat 0.05–0.20 at 0.375343; BOUNDARY best at 0.10
(0.377635 vs 0.376050 at 0.05 / 0.377183 at 0.20); STRUCTURE approaches off-score at 0.50
(0.458517). **Chosen: 0.10.** Also measured: the unlimited-budget reference (no cap) gives
SURFACE 0.375370 at 176 s — the 10%-share converges to the same optimum in 5.3 s.
Default `0.0` = OFF: Gate-OFF is **bit-identical** to Stage 4 (§6).

## 4 — Step 4: Stage 5 calibration + full DEV + MV DEV (`a1cd8a3`, `ec1ad4a`)

* **Separate S5 null profile** `matching/channel_null_profile_s5.json` (Stage 4's frozen
  `matching/channel_null_profile.json` is UNTOUCHED; `channel_graphs.channel_null_profile_path()`
  selects the S5 file only while `MATCH_S5_SWAP_BUDGET_SHARE > 0` — a missing S5 file raises,
  never silently reuses Stage 4 nulls).
* Calibrated by `work/tools/m65_s5_channel_null.py` on the same 16 M58 reserved objects / same
  seeded 36-pair unrelated plan / stored view 000-000 under `MATCH_S5_SWAP_BUDGET_SHARE=0.10`:
  `BOUNDARY 0.300934, COLOUR 0.273976, SURFACE 0.209982, STRUCTURE 0.350559`
  (Stage 4: 0.301591 / 0.274049 / 0.209792 / 0.351863; deltas ≤ 1.3e-3).
* `--verify` re-run of the full 36-pair plan: **4/4 values agree to 1e-9; worst 0.000e+00**
  (`Topology/results/m65_s5_channel_null_verify.log`).
* **DEV 192** (`work/tools/m65_s5_dev.py dev`, `Topology/m65_s5_dev.json` +
  `m65_s5_dev_summary.json`): 192/192 rows, plan identical to Stage 4's
  (`plan_digest`-checked key set), flags stored per row (§5).
* **MV DEV 64×4** (`m65_s5_dev.py mv`, `Topology/m65_s5_multiview_dev.json` +
  `m65_s5_multiview_dev_summary.json`): 64/64 rows, 4 views each, plan identical to Stage 4's.

### 4.1 Analytic decomposition of the S5 DEV rows (zero aligner replay)

Re-fusing the stored S5 rows through `channel_graphs.fused_pair_score` (stored `nulls`):

| setting | DEV AUC | DEV top-1 | MV best-4 AUC | MV best-4 top-1 |
|---|---|---|---|---|
| S5 row, reliability OFF (aligner + S5 nulls only) | 0.8889 | 0.7708 | 0.9167 | 0.8750 |
| S5 row, reliability ON (as stored) | **0.9028** | **0.7917** | **0.9375** | **0.9375** |

The new aligner + recalibrated S5 nulls alone hold DEV (0.8889 vs 0.8958; the per-channel
standalone AUCs all improve — §0) and the reliability factor adds +0.0139 DEV AUC / +0.0208
top-1 and lifts MV best-4 top-1 from 0.8750 to 0.9375. Cohort gate sweep on the S5 rows:
0.9028/0.7917 for every threshold pair 0.05–0.25 on DEV (cohort rescore is neutral on the S5
rows; the thresholds stay at 0.10/0.05 as pre-registered from the Stage 4 analytic read).

## 5 — Proposed Stage 5 freeze switches

```json
{
  "MATCH_S5_SWAP_BUDGET_SHARE": 0.10,
  "MATCH_S5_CHANNEL_RELIABILITY": true,
  "MATCH_S5_CHANNEL_RELIABILITY_ALPHA": 0.5,
  "MATCH_S5_CHANNEL_RELIABILITY_FLOOR": 0.05,
  "MATCH_COHORT_CONTRAST": true,
  "MATCH_COHORT_SIGNAL_GATE": 0.10,
  "MATCH_COHORT_SHRINK_FLOOR": 0.05
}
```
plus the Stage 4 settled architecture unchanged (`MATCH_SEGREGATED_CHANNELS=True`,
`MATCH_CHANNEL_DENSE_FIELD=True`, `MATCH_CHANNEL_COLOUR_LAB=False`,
`MATCH_CHANNEL_BINDING=False`, `MATCH_CHANNEL_WEIGHTS="1,1,1,1"`, `MATCH_MULTIVIEW=True`,
`MATERIAL_CLIQUE_KNN_K=6`, Phase 2R ON, joined graph). `MATCH_COHORT_CONTRAST=True` records
the flag; the DEV/MV cohort numbers quoted in §4.1 are the analytic `cohort_score` re-fusion
(same arithmetic as `cohort_refuse`).

## 6 — Verification

* **Gate-OFF bit-identity** (S5 switches at defaults: share 0.0, reliability OFF, cohort OFF,
  gate 0.25/0.20): the probe pair `apple/2 066-063 vs 066-117` scores
  BOUNDARY 0.3782004640329810, COLOUR 0.4740278749564399, SURFACE 0.3737181734081872,
  STRUCTURE 0.4584822867477669, fused 0.2734898118064470 — **all identical to Stage 4 to the
  last bit** (diff 0.000e+00), and the S4 null profile path is selected.
* Unit tests (`pytest`): `test_m65_s5_swap_share.py` (4), `test_m65_s5_profile_path.py` (4),
  `test_channel_graphs.py`, `test_channel_fusion.py`, `test_segregated_matcher.py`,
  `test_m64_null_provenance.py`, `test_m43_sparse.py`, `test_m15_degree0_neutral.py`,
  `test_m37_relational.py`, `test_m63_d11_tjunction.py` — **67 passed, 1 skipped**.
* Known pre-existing failure (not touched, identical with Stage 4 alignment.py):
  `tests/test_m61_step5b_charge.py::test_the_charge_reaches_the_score_the_harnesses_read`.

## 7 — Commits

* `c40ef44` Step 1: label-free channel reliability + cohort gate params (default OFF; OFF bit-identical).
* `69ed5ec` Step 1 analytic: `work/tools/m65_s5_step1_analytic.py` + `Topology/m65_s5_step1_analytic.json`.
* `9eb9ef4` / `4179d35` / `608a5d8` Step 2: aligner hot-loop speedups (bit-identical).
* `1748145` Step 3: swap-pass budget share switch + probe artifact + unit tests.
* `ec1ad4a` Step 4 prep: separate S5 null profile path + unit tests.
* `a1cd8a3` Step 4: S5 null profile (`channel_null_profile_s5.json`) + S5 DEV/MV harness.
* This report + S5 DEV/MV artifacts: `Topology/M65_S5_DEV_REPORT.md`, `Topology/m65_s5_dev.json`,
  `Topology/m65_s5_dev_summary.json`, `Topology/m65_s5_multiview_dev.json`,
  `Topology/m65_s5_multiview_dev_summary.json`.

**STOP here — CONFIRM is NOT run until this report is reviewed and the Stage 5 configuration
is explicitly frozen.**
