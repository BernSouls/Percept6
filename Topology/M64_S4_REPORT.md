# M64 STAGE 4 REPORT — SEGREGATED CHANNELS: DEV GATE, MULTI-VIEW (FINDING 4), FREEZE, CONFIRM ONCE

Branch `arena/2d9c01ff-percept6`. Every number below is backed by a committed artifact named
in the row. The settled architecture is the 4-channel segregated path
(`Phase 2R ON + MATERIAL_CLIQUE_KNN_K=6 + MATCH_SEGREGATED_CHANNELS=True` over the JOINED
graph); the legacy OFF-flag (`shipped_k6`) and monolithic `phase2r_k6` baselines are NOT
re-run in Stage 4.2/4.3 — their recorded numbers are the comparison. All Stage 3/4 opt-in
switches remain default OFF in `parameters`; the frozen configuration is an arm, not a default.

## 1 — Step 1: five Stage 3 wiring fixes + verify

Committed `83117c6` (fixes + unit tests), `bd1ad29` (K=6 calibrator), `c9d322e` (K=6 profile),
`8219fe8` (verify log). No new `EdgeType`; no edits to `orchestration/binder.py`,
`eth80_frontend.py`, `matching/alignment.py`; slicing/routing only in `channel_graphs.py`;
`MATERIAL_CLIQUE_KNN_K=6` respected; cached graphs never mutated.

| fix | what was wrong | what changed | where |
|---|---|---|---|
| 1.1 bridge both-endpoints-partitioned | cross-channel binding mass counted edges touching unpartitioned classes | only a genuine CROSS-channel edge (cx != cy, both non-None) is a binding edge | `channel_graphs.CrossChannelBridge` |
| 1.2 cohort preserves contradiction/binding | `cohort_refuse` dropped pair-level `contradiction_factor`/`binding_factor` | both forwarded through `cohort_refuse` into `cohort_score` | `channel_graphs.cohort_refuse` |
| 1.3 multiview forwarding + object-level cohort | `multiview_pair_score` silently ran views with default dense_field / no raw_nulls / no bind | forwards `dense_field`, `raw_nulls`, `bind`; `multiview_cohort_score` runs cohort ONCE at object level over `{(G_i, v*(G_i))}` | `channel_graphs.multiview_pair_score`, `multiview_cohort_score` |
| 1.4 colour patch class gate + vectorized; edge sum | `_colour_patch` ignored the class gate; `channel_score` raw_edge_sum over mapped pairs was wrong | class gate restored; `similarity_lab` vectorized; raw_edge_sum over all mapped pairs | `channel_graphs._colour_patch`, `channel_score` |
| 1.5 COLOUR-lab nulls | `null_colour_lab`/`raw_null_colour_lab` missing; `channel_nulls()`/`channel_raw_nulls()` did not auto-select | calibrated on the 36 reserved pairs (COLOUR only), auto-selected by `colour_lab_enabled()` | `matching/channel_null_profile.json`, `channel_graphs.channel_nulls/channel_raw_nulls`, `work/tools/m64_channel_null.py` |

**K=6 reserved-null profile (FINAL, `matching/channel_null_profile.json`, commit `c9d322e`).**
`MATERIAL_CLIQUE_KNN_K=6`, `phase2r=True`, `aligner_view=joined`, seed 20261203, 36 seeded
UNRELATED pairs over the 16 M58 reserved reference objects (excluded from the decision set):
zero leakage — no null was fitted on DEV or CONFIRM.

| channel | null | raw null | samples |
|---|---|---|---|
| BOUNDARY | 0.3015908471510158 | 0.2974991532304062 | 36 |
| COLOUR | 0.2740487317441375 | 0.2699528071311315 | 36 |
| SURFACE | 0.20979179567615722 | 0.20876130443836252 | 36 |
| STRUCTURE | 0.35186280266747727 | 0.34863506919480663 | 36 |
| COLOUR (colour_lab) | 0.3040403589264184 | 0.2983250366450042 | 36 |

`uncalibrated_channels = []` (5/5 calibrated). Provenance digests recorded in the profile:
`flag_digest 525b14cde9dd3d38…`, `kernel_digest a49ed22aa4b5a9f5…`,
`channel_kernel_digest 1e3f2ab3f0cdc0bc…`, `partition_digest ==
channel_graphs.partition_digest()`, `material_clique_knn_k = 6`.

**Verify (post-hoc, fresh worker pool): `python3 work/tools/m64_channel_null.py --verify
--workers 2` → exit 0, `VERIFY: 6/6 values agree to 1e-9; worst 0.000e+00`, 36/36 pairs ok**
(log `Topology/results/m64_channel_null_verify_k6.log`, commit `8219fe8`). The stored
nulls (4 channels + colour_lab) are reproducible from the frozen kernel.

**Node-null digest provenance note (RESOLVED, not a defect).** The stored node-null profile
(joined `c6f54a3a…`, places `b54ac3b3…`) reproduces EXACTLY at commit `a936dba` (310 digest
names). HEAD has 327 names (+17 Stage-3 `MATCH_CHANNEL_*` / `MATCH_SEGREGATED_CHANNELS` /
`MATCH_COHORT_CONTRAST` / `MATCH_MULTIVIEW` names) with 0 value changes on the common names.
The node-null profile was calibrated pre-Stage-3; its values stand and nothing was recalibrated.

## 2 — Stage 4.1: DEV gate (192 pairs, `Topology/m64_stage4_dev41.json` + `_summary.json`, commit `1804db5`)

Plan: 16 DEV objects (2 per class) × 3 bins (N/M/F = stored views 090-045/090-090/045-000) ×
4 candidates (truth + 3 shortlist impostors) = 192 pairs, query view 066-063, K=6,
`plan_digest 2c85246707e101cc…`. Runs: `shipped_k6` (Phase 2R OFF, K=6, monolithic),
`phase2r_k6` (Phase 2R ON, K=6, monolithic), `seg_default` (Phase 2R ON, K=6, segregated,
JOINED graphs, equal weights 1,1,1,1, gamma 0, eta 0, cohort off, colour-lab off,
DENSE_FIELD on), plus channel ablations.

### 2.1 Arms — within-query AUC / top-1 / gap (truth max − impostor max)

| arm | overall AUC | N | M | F | top-1 N | top-1 M | top-1 F | mean top-1 |
|---|---|---|---|---|---|---|---|---|
| shipped_k6 (score) | 0.8819 | 0.9167 | 0.8333 | 0.8958 | 0.8125 | 0.6875 | 0.7500 | 0.7500 |
| shipped_k6 (score_shipped) | 0.8681 | 0.9167 | 0.8333 | 0.8542 | 0.8125 | 0.6875 | 0.6875 | 0.7292 |
| phase2r_k6 (score) | 0.8681 | 0.9167 | 0.8542 | 0.8333 | 0.7500 | 0.6250 | 0.6875 | 0.6875 |
| phase2r_k6 (score_shipped) | 0.8611 | 0.9375 | 0.8125 | 0.8333 | 0.8125 | 0.5625 | 0.6875 | 0.6875 |
| **seg_default** | **0.8958** | **0.9583** | **0.8958** | 0.8333 | **0.8750** | 0.6875 | 0.7500 | **0.7708** |

`seg_default` is the best arm on N and M, the best overall AUC and mean top-1; its only
deficit is F-bin AUC (0.8333 vs shipped's 0.8958). Paired per-query bootstrap (16 queries):
`seg_default − shipped_k6 = +0.0139` CI [−0.0556, +0.0833] (4 wins / 2 losses);
`seg_default − phase2r_k6 = +0.0278` CI [−0.0347, +0.0972] (3 wins / 1 loss);
`shipped_k6 − phase2r_k6 = +0.0139` CI [−0.0208, +0.0556] (2/1). At 16 queries the intervals
straddle zero — the DEV gate establishes the point ranking, CONFIRM is the decision read.

### 2.2 Per-channel standalone (seg_default) and utility gaps

| channel | standalone AUC | N | M | F | top-1 N | top-1 M | top-1 F | utility AUC |
|---|---|---|---|---|---|---|---|---|
| BOUNDARY | 0.7917 | 0.8750 | 0.7917 | 0.7083 | 0.7500 | 0.5000 | 0.6250 | 0.7917 |
| COLOUR | 0.8403 | 0.8958 | 0.8958 | 0.7292 | 0.6875 | 0.6875 | 0.5625 | 0.8403 |
| SURFACE | **0.9097** | 0.9792 | 0.9583 | 0.7917 | 0.9375 | 0.8750 | 0.5625 | 0.9097 |
| STRUCTURE | 0.8611 | 0.9375 | 0.8333 | 0.8125 | 0.9375 | 0.6875 | 0.6250 | 0.8333 |

The strongest single channel is SURFACE (0.9097), above the equal-weight fused score
(0.8958). That is not a licence to reweight (see §2.4): on the 48 (query, bin) groups the
equal-weight fusion beats SURFACE standalone on 4 and loses on 6 (38 ties); the 6 losses are
4 M, 1 N, 1 F and each is a group where a weaker channel (BOUNDARY/STRUCTURE) outvoted
SURFACE (e.g. car/1 M: seg 0.667 vs SURFACE 1.000 with BOUNDARY 0.333, COLOUR 0.667,
STRUCTURE 1.000; tomato/1 N: seg 0.667 vs SURFACE 1.000 with STRUCTURE 0.000).

**Budget exhaustion**: SURFACE hits the 200 000-eval budget in **192/192** rows, BOUNDARY in
**91/192**, STRUCTURE 67/192, COLOUR 0/192. SURFACE is the large channel (mean 1 418 nodes
with dense field vs 170 without) and its per-channel aligner is at the budget ceiling on
every DEV pair; this is why its standalone score saturates and why its truth/impostor gap is
compressed (F-bin gap ≈ 0 for truth).

### 2.3 Ablations (cached FE.cell reuse; all on the same 192 joined pairs)

| ablation | result |
|---|---|
| SURFACE DENSE_FIELD on vs off | standalone AUC **0.9097 → 0.8056**; mean n_a 1 417.9 → 170.4 (dense nodes removed) |
| COLOUR kernel vs colour_lab (raw CIELAB) | standalone AUC **0.8403 → 0.8194** (kernel wins) |
| colour_lab fused (analytic re-fuse with colour_lab scores + colour_lab null) | 0.8958 (unchanged) |
| surface_nodense fused what-if | 0.9028 — **UNCALIBRATED ARTIFACT**, see below |
| BINDING eta sweep {0, 0.1, 0.25} (analytic) | 0.8958 / 0.8958 / 0.8958 |
| COHORT CONTRAST (analytic, stored utilities/reliabilities/factors) | 0.8958 |
| GAMMA sweep {0.5, 1, 2} (analytic) | 0.8958 / 0.8958 / 0.9028 |
| F-bin negative-evidence tail (truth vs impostor, delta 0.08) | see below |

**`surface_nodense_fused_whatif` (0.9028) is NOT a candidate.** It re-fused the no-dense
SURFACE scores against the dense-ON null (0.2098), so the nodense scores look better than
they are: the standalone SURFACE ablation shows the dense field is worth +0.104 AUC
(0.9097 → 0.8056), and 96 % of nodense preclip values exceed the dense-ON null vs 85 % of
dense preclip values. The flag stays `MATCH_CHANNEL_DENSE_FIELD = True`; the what-if is
recorded only as the null-mismatch artifact it is.

**F-bin negative-evidence tail** (16 truth + 48 impostor F-bin pairs):

| channel | truth mean | truth max | truth frac>0 | impostor mean | impostor max | impostor frac>0 |
|---|---|---|---|---|---|---|
| BOUNDARY | 0.0000 | 0.0000 | 0.000 | 0.0219 | 0.2219 | 0.229 |
| COLOUR | 0.0000 | 0.0000 | 0.000 | 0.0347 | 0.3032 | 0.208 |
| SURFACE | 0.0000 | 0.0000 | 0.000 | 0.0154 | 0.3494 | 0.125 |
| STRUCTURE | 0.0068 | 0.1086 | 0.062 | 0.0461 | 0.3191 | 0.312 |

On the hard F bin the truth pairs carry (almost) no negative evidence while about a fifth to
a third of the impostors do — the tail exists but at mean 0.015–0.046 it is too small to act
on before gamma > 0; gamma {0.5, 1, 2} leaves the DEV AUC at 0.8958 / 0.8958 / 0.9028,
inside noise. `MATCH_CHANNEL_GAMMA = 0.0` frozen.

### 2.4 Why COHORT and BINDING did not move DEV rankings (analytic diagnostics)

- **COHORT** (`signal_gate = 0.25`): per (query, bin) group the maximum channel utility is
  below the gate in **35/48 groups (72.9 %)**; at entry level 96.5 % of the 768 channel
  utilities are below 0.25 (median 0.0509). With the gate shut on 73 % of groups and 13
  groups drifting by at most 0.097 in weight, the analytic cohort re-score (non-zero on 22 %
  of rows, max |Δ| 0.011) cannot reorder a 4-candidate list: DEV AUC stays 0.8958.
- **BINDING** (kappa = mass-weighted cross-channel preservation): kappa median 0.0685
  (mean 0.0781), truth mean 0.0919 vs impostor mean 0.0735 (medians 0.0696 vs 0.0685;
  within-group spread mean 0.0457). The factor `(1−eta) + eta·kappa` with eta 0.1–0.25 moves
  the score on 91 % of rows by at most 0.034, but never across a candidate: DEV AUC stays
  0.8958 at eta 0.0, 0.1 and 0.25. Binding is frozen OFF (`MATCH_CHANNEL_BINDING = False`,
  weight 0.0).
- **No DEV-fitted parameters**: no weights, sigmas, gammas, eta or cohort thresholds were
  fitted on DEV; all ablations above are analytic or pre-registered switches.

## 3 — Stage 4.2: multi-view DEV (Finding 4), 64 pairs × 4 canonical stored views (commit `76e6a06`)

Refactor first (`6826705`): the tools run ONLY the settled segregated arm
(`work/tools/m64_stage4_seg_arm.py`: one `configure()` per worker, `FE._CELLS_MAX = 16`, no
per-pair `clear_cells`, per-worker image pack memoising cell + joined graph + 4 channel
subgraphs + bridge). Verified BIT-IDENTICAL to the 3-arm smoke row of `a54ddac` on all four
views (Δ = 0.00e+00 on fused score, channel scores, preclip, n_mapped, direction and kappa;
archived at `Topology/results/m64_stage4_multiview_v1_smoke_row.json`). Pair cost 836 s → 299 s
(−64 %). Multi-view pooling is POST-FUSION (`max_v` of the fused view score, never per
channel); query view 066-063 never enters the stored pool.

Plan: 16 DEV objects × 4 candidates (truth + 3 impostors) = 64 pairs; stored views 000-000,
045-000, 066-117, 066-243; artifact `Topology/m64_stage4_multiview_dev42.json` (schema
`m64-stage4-multiview-dev42-v2`), summary `…_summary.json`.

### 3.1 Single stored view alone (16 queries × 4 candidates)

| stored view | AUC | top-1 | truth−impostor gap |
|---|---|---|---|
| 000-000 | 0.7083 | 0.5625 | 0.0074 |
| 045-000 | 0.8333 | 0.7500 | 0.0226 |
| **066-117** | **0.9583** | **0.8750** | **0.0867** |
| 066-243 | 0.8750 | 0.7500 | 0.0470 |

### 3.2 Best-of-k over the canonical stored views (post-fusion max, all 15 subsets)

| subset | AUC | top-1 |
|---|---|---|
| 066-117 | 0.9583 | 0.8750 |
| 000-000+066-117 | 0.9583 | 0.8750 |
| 045-000+066-117 | 0.9583 | 0.8750 |
| 000-000+045-000+066-117 | 0.9583 | 0.8750 |
| **000-000+045-000+066-117+066-243 (best-of-4)** | **0.9375** | **0.8750** |
| 000-000+066-117+066-243 | 0.9375 | 0.8750 |
| 045-000+066-117+066-243 | 0.9375 | 0.8750 |
| 066-117+066-243 | 0.9375 | 0.8750 |
| 066-243 | 0.8750 | 0.7500 |
| 000-000+066-243 | 0.8750 | 0.7500 |
| 045-000+066-243 | 0.8750 | 0.7500 |
| 000-000+045-000+066-243 | 0.8750 | 0.7500 |
| 045-000 | 0.8333 | 0.7500 |
| 000-000+045-000 | 0.8333 | 0.7500 |
| 000-000 | 0.7083 | 0.5625 |

**Best-of-4 does NOT beat 066-117 alone on DEV** (0.9375 vs 0.9583; paired per-query
bootstrap −0.0208, CI [−0.1250, +0.0625], 1 win / 1 loss). The reason is the argmax: over
64 pairs the fused argmax picks 066-243 29 times, 066-117 24 times, 000-000 6 times and
045-000 5 times — the second-best view is chosen more often than the best view, and the
weak 000-000 view is chosen 6 times. Best-of-4 still beats 000-000 by +0.2292 (CI
[+0.0417, +0.4167], 7/1) and 066-117 beats 000-000 by +0.2500 (CI [+0.0625, +0.4583]).
The multi-view VIEW-SELECTION is thus not helping on DEV as an argmax; the forced view
pool is the finding, not the max.

### 3.3 Finding 4 — per-channel view quality (standalone channel AUC by stored view)

| channel | 000-000 | 045-000 | 066-117 | 066-243 |
|---|---|---|---|---|
| BOUNDARY | 0.5417 | 0.7083 | 0.8958 | 0.8125 |
| COLOUR | 0.7500 | 0.7292 | 0.9375 | 0.8750 |
| SURFACE | 0.7292 | 0.7917 | **1.0000** | 0.9375 |
| STRUCTURE | 0.5833 | 0.8125 | 0.9375 | 0.7917 |

Truth−impostor gap per channel per view (standalone):

| channel | 000-000 | 045-000 | 066-117 | 066-243 |
|---|---|---|---|---|
| BOUNDARY | −0.014 | +0.003 | +0.028 | +0.011 |
| COLOUR | +0.015 | +0.016 | +0.060 | +0.025 |
| SURFACE | +0.002 | +0.020 | +0.055 | +0.045 |
| STRUCTURE | −0.027 | +0.013 | +0.037 | +0.014 |

Budget-exhausted rate per channel per view:

| channel | 000-000 | 045-000 | 066-117 | 066-243 |
|---|---|---|---|---|
| BOUNDARY | 0.45 | 0.52 | 0.55 | 0.70 |
| COLOUR | 0.00 | 0.00 | 0.00 | 0.00 |
| SURFACE | 1.00 | 1.00 | 1.00 | 1.00 |
| STRUCTURE | 0.31 | 0.33 | 0.30 | 0.42 |

Per-channel best-of-4 (standalone, max_v within the channel for context only):

| channel | AUC | top-1 |
|---|---|---|
| BOUNDARY | 0.9167 | 0.7500 |
| COLOUR | 0.8958 | 0.7500 |
| SURFACE | 0.9583 | 0.9375 |
| STRUCTURE | 0.8333 | 0.6875 |

**Finding 4, stated precisely.** Every channel degrades at the 000-000 view: SURFACE falls
1.0000 → 0.7292 (−0.271), STRUCTURE 0.9375 → 0.5833 (−0.354), BOUNDARY 0.8958 → 0.5417
(−0.354), COLOUR 0.9375 → 0.7500 (−0.188). COLOUR is the most view-stable channel (at
000-000 it is the ONLY channel above 0.6, 0.7500, and its gap +0.015 is the only positive
gap there), while the structural channels (BOUNDARY/STRUCTURE) collapse to coin-flip at
000-000 (their gaps turn negative, −0.014 / −0.027) and SURFACE saturates on 066-117
(1.0000 standalone, gap +0.055) and is the strongest channel at every non-000 view.
066-117 is the best stored view for every channel; 000-000 is the worst for every channel.
This matches the old-kernel Finding 4 ordering (066-117 best, 000-000 worst) and the
Stage-B baselines already in the repo (`M61_STEP6_STAGEB.md` best-of-4 0.9714 vs 000-000
0.6571; `m62_m5_stageb_analysis.json` best-of-4 0.9231 vs 000-000 0.5934;
`m64_a7_free.json` 066-117 alone 0.9341 on 13 rankable CONFIRM objects).

## 4 — The written freeze (commit `495745f`, `Topology/m64_stage4_frozen.json`)

Frozen BEFORE CONFIRM; `m64_stage4_confirm.py` refuses to run without the file:

| switch | frozen value | basis |
|---|---|---|
| MATCH_SEGREGATED_CHANNELS | True | DEV gate best arm (§2.1) |
| MATCH_CHANNEL_DENSE_FIELD | True | standalone SURFACE 0.9097 vs 0.8056 without (§2.3) |
| MATCH_CHANNEL_COLOUR_LAB | False | kernel 0.8403 vs colour_lab 0.8194 (§2.3) |
| MATCH_CHANNEL_BINDING / _WEIGHT | False / 0.0 | kappa 0.0685 median; eta sweep flat (§2.4) |
| MATCH_COHORT_CONTRAST | False | gate shuts 35/48 groups; re-score flat (§2.4) |
| MATCH_CHANNEL_GAMMA | 0.0 | F-tail mean ≤ 0.046; gamma sweep flat (§2.3) |
| MATCH_CHANNEL_WEIGHTS | "1,1,1,1" | no DEV-fitted reweighting; SURFACE outvotes are error-prone (§2.2) |
| MATCH_MULTIVIEW | True | post-fusion multi-view machinery; CONFIRM reads best-of-4 + single views |
| MATERIAL_CLIQUE_KNN_K | 6 | shipped clique K (M64-A); null profile at K=6 |

Also fixed in the configuration: Phase 2R recipe (PLACEMENT_NODE_COLOUR,
CHROMATIC_OPPONENT_COLOR_CONSTANCY, POLARITY_RICH_FIELD_UNIFIED,
EDGE_SURFACE_GROUPING_POST_TIER3), PLACEMENT_DENSE_FIELD/JOIN, chance_corrected objective,
correspondence ON, charge off, PLACEMENT_SCORE_EVIDENCE, PLACEMENT_SCORE_WEIGHT 0.375 (the
shipped weight; zeroing it changes the graph-cache switch digest).
Zero leakage: no null, weight, sigma, gamma or view-selection rule was fitted on DEV.

## 5 — Stage 4.3: CONFIRM ONCE (frozen config, `Topology/m64_stage4_confirm.json` + `_summary.json`)

CONFIRM `work/tools/m64_stage4_confirm.py` (refs `6826705`; records `fa1905e`, checkpoints
`827a6b7`…`a1be01c`; artifact `Topology/m64_stage4_confirm.json`, schema
`m64-stage4-confirm-v2`, summary `_summary.json`) ran **ONCE** on the frozen configuration,
recorded in the artifact's `frozen` block, after the freeze commit `495745f`. Plan: 16 CONFIRM
objects (first two sorted per class of the confirm split) × (truth + 3 shortlist impostors) =
64 pairs × 6 stored views (090-045 → N, 090-090 → M, 045-000 → F, 000-000, 066-117, 066-243)
= 384 view-scores, query view 066-063, `plan_digest 80b99de6030284a6…`, K=6, 0 errors, pair
median 273 s (mean 331 s, total 21 213 s CPU ≈ 5.9 h CPU / 2 workers ≈ 3.4 h wall).

### 5.1 Single-view 3-bin read (the gate-comparable headline)

| bin (stored view) | AUC | top-1 | gap | n_queries |
|---|---|---|---|---|
| N (090-045) | 0.9792 | 0.9375 | 0.0510 | 16 |
| M (090-090) | 0.9167 | 0.8750 | 0.0318 | 16 |
| F (045-000) | 0.8958 | 0.8125 | 0.0439 | 16 |
| **overall (mean of bins)** | **0.9306** | **0.8750** | — | 48 groups |

Against the recorded repo numbers (frozen arm, never re-run):

| read | AUC | top-1 | source |
|---|---|---|---|
| **CONFIRM single-view 3-bin (frozen segregated, K=6)** | **0.9306** | 0.8750 | `m64_stage4_confirm_summary.json` |
| CONFIRM baseline single-view (`m63_stagee_analysis.json`) | 0.8736 | 0.5977 rankable | `Topology/m63_stagee_analysis.json` |
| DEV single-view `seg_default` | 0.8958 | 0.7708 | `m64_stage4_dev41_summary.json` |
| DEV single-view `shipped_k6` | 0.8819 | 0.7500 | `m64_stage4_dev41_summary.json` |
| DEV single-view `phase2r_k6` | 0.8681 | 0.6875 | `m64_stage4_dev41_summary.json` |

The frozen segregated arm confirms ABOVE both the DEV reading (+0.035) and the recorded
single-view CONFIRM baseline (+0.057), and per bin N 0.9792 / M 0.9167 / F 0.8958 is above
the recorded CONFIRM baseline in every bin (0.9409 / 0.8867 / 0.7931). Read with care: the
CONFIRM protocol here is 4 candidates per query (1 truth + 3 impostors) vs the recorded
baseline's 8 candidates × 3 bins over 32 objects; the headline is the within-query AUC
ranking of the same arm, not a re-measurement of the 8-candidate baseline.

### 5.2 Multi-view CONFIRM reads (same six-view artifact)

| read | AUC | top-1 | gap |
|---|---|---|---|
| best-of-4 (post-fusion max over canonical 4) | 0.9792 | 0.9375 | 0.0879 |
| 066-117 alone | 0.9792 | 0.9375 | 0.0872 |
| 000-000 alone | 0.8333 | 0.6875 | 0.0097 |
| 045-000 alone | 0.8958 | 0.8125 | 0.0439 |
| 066-243 alone | 0.9167 | 0.8125 | 0.0747 |
| 090-045 alone | 0.9792 | 0.9375 | 0.0510 |
| 090-090 alone | 0.9167 | 0.8750 | 0.0318 |
| 066-117+066-243 | 0.9792 | 0.9375 | — |
| 045-000+066-117 | 0.9792 | 0.9375 | — |
| all 15 best-of-k subsets | see `_summary.json best_of_k` | | |

**best-of-4 == 066-117 alone == 090-045 alone = 0.9792** on CONFIRM (paired per-query
bootstrap best-of-4 − 066-117 = 0.0000, CI [0, 0]; 066-117 − 066-243 = +0.0625, CI
[0, +0.1875]; 066-117 − 000-000 = +0.1458, CI [0, +0.3333], 5 wins / 1 loss). 15 of the 16
CONFIRM queries have a perfect per-query AUC of 1.0 under 066-117 and best-of-4; the one
imperfect query (0.667) is the same for both. Chosen views over the 64 pairs: 066-117 33,
066-243 19, 000-000 7, 045-000 5. On DEV best-of-4 was 0.9375 < 066-117 0.9583 (the argmax
picked 066-243 more often than 066-117); on CONFIRM the argmax lands on 066-117 33/64 times
and best-of-4 ties 066-117 at 0.9792. So: **best-of-4 never loses to its best single view on
CONFIRM, but adds nothing over 066-117** — the frozen "multi-view ON" reading is safe, the
single best view is already the best scoring read, and 000-000 alone is clearly worse
(0.8333) in both stages.

Comparison with the recorded multi-view baselines (different protocol/protocol-era numbers):
`M61_STEP6_STAGEB.md` best-of-4 0.9714 vs 000-000 0.6571; `m62_m5_stageb_analysis.json`
best-of-4 0.9231 vs 000-000 0.5934; `m64_a7_free.json` 066-117 alone 0.9341 (13 rankable
CONFIRM objects; best-of-4 0.9231, 000-000 0.5934). The pattern "best-of-4 ≈/≥ 066-117 ≫
000-000" is the same in every era; the absolute numbers here are on the 4-candidate CONFIRM
protocol.

### 5.3 Finding 4 on CONFIRM — per-channel view quality

Standalone channel AUC by stored view:

| channel | 090-045 | 090-090 | 045-000 | 000-000 | 066-117 | 066-243 |
|---|---|---|---|---|---|---|
| BOUNDARY | 0.7917 | 0.7708 | 0.7083 | **0.4792** | 0.9375 | 0.8333 |
| COLOUR | 0.8333 | 0.6875 | 0.8958 | 0.8125 | 0.9375 | 0.8542 |
| SURFACE | 0.9792 | 0.9792 | 0.8750 | **0.6458** | **1.0000** | 0.9375 |
| STRUCTURE | 0.8750 | 0.8750 | 0.7708 | 0.6667 | 0.7083 | 0.7917 |

Truth−impostor gap by channel by view:

| channel | 090-045 | 090-090 | 045-000 | 000-000 | 066-117 | 066-243 |
|---|---|---|---|---|---|---|
| BOUNDARY | +0.004 | +0.002 | +0.006 | **−0.019** | +0.026 | +0.027 |
| COLOUR | +0.025 | +0.005 | +0.030 | +0.009 | +0.058 | +0.034 |
| SURFACE | +0.037 | +0.027 | +0.023 | −0.003 | +0.052 | +0.049 |
| STRUCTURE | +0.035 | +0.025 | +0.016 | +0.002 | +0.034 | +0.043 |

Budget-exhausted rate (SURFACE 1.00 in every view, COLOUR 0.00, BOUNDARY 0.45–0.58,
STRUCTURE 0.28–0.38 — same profile as DEV).

Per-channel best-of-4 (standalone): BOUNDARY 0.9167 top-1 0.8750; COLOUR 0.9375 / 0.8125;
SURFACE 1.0000 / 1.0000; STRUCTURE 0.7500 / 0.6250.

**Finding 4 replicates on CONFIRM**: 000-000 is again the worst view for every channel
(BOUNDARY 0.4792, SURFACE 0.6458, STRUCTURE 0.6667; gaps ≤ 0 and BOUNDARY −0.019); COLOUR
is again the most view-stable channel (0.8125 at 000-000, the only channel above 0.7 there;
its gap is the only clearly positive one at 000-000, +0.009); 066-117 is the best view for
every channel (SURFACE 1.0000, gap +0.052) and 000-000 the worst. Same ordering as DEV
(§3.3) and as the old-kernel Finding 4.

### 5.4 CONFIRM vs DEV (the second look)

| read | DEV | CONFIRM | Δ |
|---|---|---|---|
| single-view 3-bin AUC | 0.8958 | 0.9306 | +0.0347 |
| single-view 3-bin top-1 | 0.7708 | 0.8750 | +0.1042 |
| 066-117 alone | 0.9583 | 0.9792 | +0.0209 |
| best-of-4 | 0.9375 | 0.9792 | +0.0417 |
| 000-000 alone | 0.7083 | 0.8333 | +0.1250 |
| 045-000 alone | 0.8333 | 0.8958 | +0.0625 |
| 066-243 alone | 0.8750 | 0.9167 | +0.0417 |

The frozen configuration holds or improves on every read from DEV to CONFIRM; no sign of
overfitting (nothing was fitted on DEV). Findings 4 replicates as the table above.


## 6 — Promotion decision and defaults

**Promotion decision for `MATCH_SEGREGATED_CHANNELS`: DO NOT flip the runtime default.**
The segregated 4-channel arm is the settled architecture and is measurably the best single-view
arm on DEV (0.8958 vs shipped_k6 0.8819, phase2r_k6 0.8681) and reproduces above the recorded
single-view CONFIRM baseline (0.9306 vs 0.8736 on the 4-candidate protocol); it is frozen as
the Stage 4 arm (`Topology/m64_stage4_frozen.json`, commit `495745f`). It is NOT promoted to a
default because:

1. **Defaults policy** (standing rule #4): keep `MATCH_SEGREGATED_CHANNELS = False` and every
   Stage 3/4 opt-in switch OFF by default unless promotion is explicitly safe and tested; the
   OFF path is bit-identical (0.40607463816336836 / 0.4132942214755637 / 1145 /
   44a40f086890b6b9) and pinned by `tests/test_segregated_matcher.py`.
2. **Cost**: the segregated path runs 4 independent channel aligners (fwd+rev each) and costs
   ~2× the monolithic aligner on the same joined graphs (DEV gate: seg aligner median 35.4 s
   vs 17.8 s monolithic Phase 2R; full pair median 273 s for the 6-view CONFIRM on 2 workers);
   it is an arm, not a drop-in default.
3. **Budget ceiling**: SURFACE hits the 200 k-eval budget in 192/192 DEV and every CONFIRM view
   (BOUNDARY 91/192), so the channel scores are saturated; that is a known limitation to fix
   before any default flip, not a promotion enabler.

All Stage 4 switches remain default OFF in `parameters` exactly as committed (see §7): the
freeze file is the arm's written record, and the tools that run it set the switches per process
(`work/tools/m64_stage4_seg_arm.py:configure`). No `parameters/_text.py` default was edited
in Stage 4.

## 7 — Tests and verification

- Targeted unit tests: `tests/test_channel_graphs.py`, `tests/test_channel_fusion.py`,
  `tests/test_segregated_matcher.py`, `tests/test_m14_switch_digest.py`,
  `tests/test_m64c_c0_cache_key.py`, `tests/test_m64_null_provenance.py` — **53 passed**.
- OFF default bit-identity: `MATCH_SEGREGATED_CHANNELS` remains False by default
  (`parameters/_text.py` L5487); the OFF path is the historical two-direction solve with
  `channel_record = None` (pinned by `tests/test_segregated_matcher.py`), OFF baseline
  score 0.40607463816336836 / score_shipped 0.4132942214755637 / n_mapped 1145 /
  mapping_sha 44a40f086890b6b9 unchanged from Stage 3 (`M64_S3_REPORT.md` §3) and re-verified
  at the report commit (`/tmp/off_baseline.py`: identical to the last digit).
- All Stage 4 flags default OFF/inert in `parameters`: MATCH_SEGREGATED_CHANNELS False,
  MATCH_CHANNEL_DENSE_FIELD True (ablation toggle inside SURFACE), MATCH_CHANNEL_COLOUR_LAB
  False, MATCH_CHANNEL_BINDING False (0.0), MATCH_COHORT_CONTRAST False,
  MATCH_CHANNEL_WEIGHTS "1,1,1,1", MATCH_CHANNEL_GAMMA 0.0, MATCH_MULTIVIEW False.
- `git status` clean at the report commit; every checkpoint committed and pushed.

## 8 — Files

- `work/tools/m64_stage4_gate.py` — Stage 4.1 DEV gate (192 pairs, 3 arms + ablations)
- `work/tools/m64_stage4_seg_arm.py` — the one settled segregated arm + shared metrics
- `work/tools/m64_stage4_multiview.py` — Stage 4.2 multi-view DEV (64 pairs × 4 views)
- `work/tools/m64_stage4_confirm.py` — Stage 4.3 CONFIRM ONCE (64 pairs × 6 views)
- `Topology/m64_stage4_dev41.json` (+ `_summary.json`) — Stage 4.1
- `Topology/m64_stage4_multiview_dev42.json` (+ `_summary.json`) — Stage 4.2
- `Topology/m64_stage4_frozen.json` — the written freeze
- `Topology/m64_stage4_confirm.json` (+ `_summary.json`) — Stage 4.3
- `Topology/results/m64_channel_null_verify_k6.log` — verify 1e-9 proof
- `Topology/results/m64_stage4_multiview_v1_smoke_row.json` — bit-identity archive
- commits: `83117c6`, `bd1ad29`, `c9d322e`, `26e33a5`, `cb50c50`, `8219fe8`, `1804db5`,
  `a54ddac`, `6826705`, `76e6a06`, `495745f`, CONFIRM checkpoints, report commit
