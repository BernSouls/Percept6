# M70 dilution + calibration audit (fit32 and DEV16 only)

Branch `exp/m70-dilution-audit`; baseline `v231_baseline_local_rerun`. No CONFIRM data was touched. Fit32 pair pool: 600 test-matched pairs, `assign_mode='local'`, default temperatures. DEV16 is report-only.

## 1. Single-feature AUCs (fit32, same folds / LOO-21)

2-fold OOF AUC uses the fusion folds with a fold-local standardized univariate logistic model (same L2 grid as fusion). LOO-21 mean AUC trains the same univariate model on pairs not touching each held-out object and scores that object's own same-vs-cross pairs.

| feature | 2-fold OOF AUC | LOO-21 mean AUC | raw rank AUC | coef |
|---|---|---|---|---|
| BAG | 0.6172 | 0.6183 | 0.6255 | 0.0124 |
| BOUNDARY:node | 0.5402 | 0.521 | 0.5421 | 0.1724 |
| COLOUR:node | 0.6026 | 0.5886 | 0.6017 | 0.0734 |
| SURFACE:node | 0.5768 | 0.5751 | 0.5774 | 0.2885 |
| STRUCTURE:node | 0.5037 | 0.5333 | 0.4945 | -0.0162 |
| BOUNDARY:edge | 0.5046 | 0.4965 | 0.5118 | 0.0702 |
| COLOUR:edge | 0.5185 | 0.5121 | 0.5191 | 0.0631 |
| SURFACE:edge | 0.5358 | 0.5298 | 0.5358 | 0.1066 |
| STRUCTURE:edge | 0.5291 | 0.5208 | 0.5302 | 0.0605 |
| coverage | 0.5034 | 0.4482 | 0.5071 | 0.0050 |
| matched_count | 0.5034 | 0.4482 | 0.5071 | 0.0050 |
| relational | 0.5399 | 0.5436 | 0.5445 | 0.0266 |

`matched_count - 150 * coverage`: max abs = `0.0`; correlation = `1.0`.
Dropping `matched_count`: full OOF AUC `0.6683` -> no_matched_count `0.6683`; coefficient max abs change on shared features `0.033277`.

Full feature correlation matrix is stored in `Topology/m70_dilution_audit.json`; highest correlations:

| feature A | feature B | correlation |
|---|---|---|
| coverage | matched_count | 1.0000 |
| COLOUR:edge | SURFACE:edge | 0.7692 |
| BAG | COLOUR:node | 0.7645 |
| BOUNDARY:edge | COLOUR:edge | 0.7165 |
| BOUNDARY:node | SURFACE:node | 0.7120 |
| BOUNDARY:edge | STRUCTURE:edge | 0.6999 |
| BAG | BOUNDARY:node | 0.6927 |
| BOUNDARY:edge | SURFACE:edge | 0.6692 |
| BOUNDARY:node | COLOUR:edge | 0.6677 |
| SURFACE:node | COLOUR:edge | 0.6576 |

## 2. Feature-block ablations

### Fit32 OOF AUC and DEV16 logistic_soft

DEV cells are `inst_top1/cls_top1/w3_auc`; deltas are paired bootstrap vs `coarse_gate` (top-1 delta / w3 delta, CI95).

| block | #features | fit32 OOF AUC | m65 | m65 Δ top1 / w3 | m61 | m61 Δ top1 / w3 |
|---|---|---|---|---|---|---|
| full | 12 | 0.6683 | 15/16/0.9688 | +0.0000[+0.0000,+0.0000] / +0.0000[+0.0000,+0.0000] | 13/15/0.8750 | +0.0000[-0.1875,+0.1875] / -0.0312[-0.1258,+0.0625] |
| no_matched_count | 11 | 0.6683 | 15/16/0.9688 | +0.0000[+0.0000,+0.0000] / +0.0000[+0.0000,+0.0000] | 13/15/0.8750 | +0.0000[-0.1875,+0.1875] / -0.0312[-0.1258,+0.0625] |
| no_STRUCTURE | 10 | 0.6539 | 15/16/0.9688 | +0.0000[+0.0000,+0.0000] / +0.0000[+0.0000,+0.0000] | 13/15/0.8750 | +0.0000[-0.1875,+0.1875] / -0.0312[-0.1258,+0.0625] |
| no_edges | 8 | 0.6675 | 15/16/0.9688 | +0.0000[+0.0000,+0.0000] / +0.0000[+0.0000,+0.0000] | 12/15/0.8438 | -0.0625[-0.3125,+0.1250] / -0.0625[-0.1875,+0.0625] |
| no_STRUCTURE_no_edges | 7 | 0.6443 | 15/16/0.9688 | +0.0000[+0.0000,+0.0000] / +0.0000[+0.0000,+0.0000] | 13/15/0.8750 | +0.0000[-0.1875,+0.1875] / -0.0312[-0.1250,+0.0625] |
| no_relational | 11 | 0.6594 | 15/16/0.9688 | +0.0000[+0.0000,+0.0000] / +0.0000[+0.0000,+0.0000] | 13/15/0.8750 | +0.0000[-0.1875,+0.1875] / -0.0312[-0.1258,+0.0625] |
| no_BAG | 11 | 0.6342 | 14/16/0.9062 | -0.0625[-0.1875,+0.0000] / -0.0625[-0.1562,+0.0000] | 11/14/0.7812 | -0.1250[-0.3750,+0.1250] / -0.1250[-0.2500,+0.0312] |
| nodes_only | 5 | 0.6272 | 14/16/0.9375 | -0.0625[-0.1875,+0.0000] / -0.0312[-0.0938,+0.0000] | 10/14/0.7812 | -0.1875[-0.4375,+0.0625] / -0.1250[-0.2500,+0.0000] |
| BAG_plus_nodes_no_STRUCTURE | 5 | 0.6356 | 15/16/0.9688 | +0.0000[+0.0000,+0.0000] / +0.0000[+0.0000,+0.0000] | 14/15/0.9062 | +0.0625[+0.0000,+0.1875] / +0.0000[-0.0938,+0.0938] |

### Standardized coefficients per arm

| block | BAG | BOUNDARY:node | COLOUR:node | SURFACE:node | STRUCTURE:node | BOUNDARY:edge | COLOUR:edge | SURFACE:edge | STRUCTURE:edge | coverage | matched_count | relational | intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.8646 | -0.4072 | -0.0300 | 0.3646 | -0.3317 | -0.0734 | -0.3650 | 0.1803 | 0.1451 | 0.0356 | 0.0356 | 0.1940 | -0.0226 |
| no_matched_count | 0.8632 | -0.4067 | -0.0292 | 0.3655 | -0.3313 | -0.0731 | -0.3651 | 0.1802 | 0.1455 | 0.0689 | - | 0.1937 | -0.0226 |
| no_STRUCTURE | 0.7440 | -0.4079 | 0.0324 | 0.3898 | - | -0.0854 | -0.3479 | 0.1486 | - | 0.0105 | 0.0105 | 0.1887 | -0.0220 |
| no_edges | 0.8248 | -0.4779 | -0.0249 | 0.3058 | -0.3162 | - | - | - | - | 0.0378 | 0.0378 | 0.1915 | -0.0204 |
| no_STRUCTURE_no_edges | 0.7224 | -0.4784 | 0.0029 | 0.2897 | - | - | - | - | - | -0.0061 | -0.0061 | 0.1330 | -0.0189 |
| no_relational | 0.8429 | -0.4258 | -0.0349 | 0.3675 | -0.3227 | -0.0672 | -0.3455 | 0.1993 | 0.2039 | 0.0202 | 0.0202 | - | -0.0237 |
| no_BAG | - | -0.1172 | 0.4532 | 0.5477 | -0.2146 | -0.0587 | -0.3214 | 0.0724 | 0.0975 | -0.0592 | -0.0592 | 0.1658 | -0.0270 |
| nodes_only | - | -0.2251 | 0.4189 | 0.4817 | -0.2017 | - | - | - | - | -0.1232 | - | - | -0.0257 |
| BAG_plus_nodes_no_STRUCTURE | 0.7008 | -0.4842 | 0.0152 | 0.3150 | - | - | - | - | - | -0.0189 | - | - | -0.0202 |

## 3. Temperature REFIT A/B (`assign_mode='local'`)

Each arm refits fit32 curves and fusion with `m70_llr_fit.py --assign-mode local --workers 4 --tuned-temps Topology/m70_tuned_temps_v23.json` and fresh stats cache; the old-temperature profile is not reused.

| arm | suite | llr_soft | llrw_soft | logistic_soft |
|---|---|---|---|---|
| baseline | m65_protocol_query | 14/16/0.9375 | 14/16/0.9375 | 15/16/0.9375 |
| baseline | m61_multiview_query | 12/14/0.8438 | 11/13/0.8125 | 14/15/0.8750 |
| temps_sharp1 | m65_protocol_query | 12/16/0.8750 | 13/16/0.9062 | 13/16/0.8750 |
| temps_sharp1 | m61_multiview_query | 7/13/0.6875 | 10/13/0.7812 | 9/14/0.7188 |
| temps_sharp0p5 | m65_protocol_query | 12/16/0.8438 | 12/15/0.8125 | 15/16/0.9375 |
| temps_sharp0p5 | m61_multiview_query | 8/13/0.6875 | 10/13/0.7188 | 12/14/0.8125 |
| temps_sharp1_structbase | m65_protocol_query | 13/15/0.9062 | 12/15/0.8750 | 14/16/0.9375 |
| temps_sharp1_structbase | m61_multiview_query | 11/14/0.8125 | 10/13/0.7500 | 12/15/0.8438 |

### Per-channel DEV16 top1 / w3_auc

| arm | suite | BOUNDARY | COLOUR | SURFACE | STRUCTURE | BAG | fused |
|---|---|---|---|---|---|---|---|
| baseline | m65_protocol_query | 11/0.8125 | 14/0.9375 | 12/0.8438 | 13/0.8750 | 15/0.9688 | 14/0.9375 |
| baseline | m61_multiview_query | 11/0.7812 | 11/0.8125 | 10/0.7188 | 7/0.6875 | 14/0.9375 | 12/0.8438 |
| temps_sharp1 | m65_protocol_query | 11/0.8125 | 12/0.8750 | 7/0.6250 | 13/0.8438 | 15/0.9688 | 12/0.8750 |
| temps_sharp1 | m61_multiview_query | 8/0.6562 | 11/0.7812 | 11/0.7500 | 4/0.5469 | 14/0.9375 | 7/0.6875 |
| temps_sharp0p5 | m65_protocol_query | 8/0.7500 | 10/0.7188 | 13/0.8750 | 11/0.8125 | 15/0.9688 | 12/0.8438 |
| temps_sharp0p5 | m61_multiview_query | 5/0.6250 | 8/0.6719 | 10/0.7812 | 3/0.5312 | 14/0.9375 | 8/0.6875 |
| temps_sharp1_structbase | m65_protocol_query | 10/0.7812 | 13/0.9062 | 9/0.7500 | 12/0.8125 | 15/0.9688 | 13/0.9062 |
| temps_sharp1_structbase | m61_multiview_query | 7/0.6094 | 11/0.7969 | 8/0.6875 | 4/0.5312 | 14/0.9375 | 11/0.8125 |

## 4. Why per_channel['BAG'] beats coarse_gate on m61

Exact formulas:

- `coarse_gate`: for each of the 64 candidate views, `dist = chamfer_distance(query_features, candidate_features)` with one-sided nearest-neighbour `1 - mean_ch mean_d exp(-dz^2/T_ch)`, then `sim = 1/(1+dist)`, divisively normalized over all 64 candidates. Each object gets the maximum over its 4 stored views; within the top-3 selected objects the top-1 is the largest raw gate score (same order as the smallest distance).

- `per_channel['BAG']`: for the already-selected top-3 objects, the same one-sided `bag = 1/(1+dist)` is computed per stored view, mapped through the calibrated monotone `BAG:bag` LLR curve, then combined across the 4 views with `soft_pool` (`tau = POOL_TAU`, log-sum-exp). It can reorder objects because it uses the nonlinear LLR curve and smooth average instead of the max of raw distances.

Flip queries on `m61_multiview_query`:
- `horse/1@035-045` (truth `horse/1`): coarse_gate top1 = `car/1`; per_channel BAG top1 = `horse/1`.
  coarse_gate scores: `{"car/1": 1.0418931335263806, "dog/1": 1.0343486615141142, "horse/1": 1.0369053051152677}`; BAG pooled LLR scores: `{"car/1": -0.062229130717864095, "dog/1": -0.05800436023978708, "horse/1": -0.041727889374477405}`.

## 5. Quadruped subset (`dog`/`horse`/`cow`) errors

### Fit32

Median same-object fusion score: `0.5656`. Channels above/below that median are listed for the top cross-quadruped negatives.

| pair | score | same class | above median | channels above median | channels below median |
|---|---|---|---|---|---|
| horse/4 vs 035-135 vs dog/3 vs 066-117 | 0.7870 | False | True | BAG | BOUNDARY,SURFACE,STRUCTURE |
| dog/7 vs 000-000 vs horse/3 vs 066-243 | 0.7555 | False | True | COLOUR | BOUNDARY,SURFACE,STRUCTURE,BAG |
| horse/3 vs 035-045 vs dog/7 vs 066-243 | 0.7424 | False | True | COLOUR,BAG | BOUNDARY,SURFACE,STRUCTURE |
| horse/3 vs 045-090 vs dog/3 vs 066-243 | 0.7297 | False | True | COLOUR,BAG | BOUNDARY,SURFACE,STRUCTURE |
| dog/3 vs 045-090 vs dog/7 vs 066-117 | 0.7210 | True | True | COLOUR,SURFACE,STRUCTURE,BAG | BOUNDARY |
| horse/9 vs 045-180 vs dog/7 vs 045-000 | 0.7062 | False | True | COLOUR,STRUCTURE | BOUNDARY,SURFACE,BAG |
| horse/4 vs 035-135 vs dog/7 vs 066-117 | 0.7031 | False | True | COLOUR,BAG | BOUNDARY,SURFACE,STRUCTURE |
| horse/4 vs 035-135 vs horse/3 vs 045-000 | 0.6992 | True | True | BAG | BOUNDARY,COLOUR,SURFACE,STRUCTURE |

Per-object fit32 quadruped margins (same vs cross-quad pairs):

| object | same mean | cross-quad mean | margin | separated channels | confused channels |
|---|---|---|---|---|---|
| cow/3 | 0.4782 | 0.4730 | +0.0053 | BOUNDARY,COLOUR,SURFACE,STRUCTURE,BAG |  |
| cow/4 | 0.4961 | 0.4698 | +0.0263 | STRUCTURE | BOUNDARY,COLOUR,SURFACE,BAG |
| cow/8 | 0.5181 | 0.4481 | +0.0700 | BOUNDARY,COLOUR,SURFACE,STRUCTURE,BAG |  |
| cow/9 | 0.4027 | 0.3815 | +0.0212 | BOUNDARY,STRUCTURE | COLOUR,SURFACE,BAG |
| dog/3 | 0.6368 | 0.5347 | +0.1021 | BOUNDARY,COLOUR,SURFACE,STRUCTURE | BAG |
| dog/4 | 0.6236 | 0.4900 | +0.1336 | BOUNDARY,COLOUR,SURFACE,STRUCTURE,BAG |  |
| dog/7 | 0.5718 | 0.5247 | +0.0471 | SURFACE,STRUCTURE,BAG | BOUNDARY,COLOUR |
| dog/8 | 0.5287 | 0.4705 | +0.0582 | BOUNDARY,SURFACE,STRUCTURE | COLOUR,BAG |
| horse/3 | 0.5778 | 0.5708 | +0.0070 | BOUNDARY,STRUCTURE,BAG | COLOUR,SURFACE |
| horse/4 | 0.4966 | 0.5042 | -0.0075 | BOUNDARY,STRUCTURE | COLOUR,SURFACE,BAG |
| horse/8 | 0.6428 | 0.4485 | +0.1944 | BOUNDARY,COLOUR,SURFACE,STRUCTURE,BAG |  |
| horse/9 | 0.5121 | 0.5152 | -0.0031 | STRUCTURE | BOUNDARY,COLOUR,SURFACE,BAG |

### DEV16 quadruped misses


**m65_protocol_query** — 0 miss(es)

None.

**m61_multiview_query** — 1 miss(es)

| query | truth | pred | same class | separated channels | confused channels |
|---|---|---|---|---|---|
| horse/2@035-135 | horse/2 | dog/2 | False | BAG | BOUNDARY,COLOUR,SURFACE,STRUCTURE |

## 6. Instrumentation and tests

- `correspondence.match_pair` now returns `vote_conflict: None` unless `vote_mode == 'per_channel'`; `m70_dev_eval` ignores `None` and reports `mean_vote_conflict: None` when no pair measured it.

- `fusion.active_feature_names` / `fit_fusion_model` accept `include_features` and `exclude_features` (exact names, channel names, `nodes`, `edges`); defaults preserve the baseline 12-feature model.

- Full tests status is recorded in the final report; `test_same_beats_cross_on_fit_objects` is checked against baseline separately.

