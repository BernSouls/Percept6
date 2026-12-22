# Percept6 M70 Clean Evaluation & Batch 3 A/B Test Log

## Baseline
- Branch: `arena/21a3d24e-percept6`
- Base Commit: `23787eb` ("Apply 5 surgical fixes: build_nested_object_folds, fold_splits, L-BFGS-B gtol, hungarian finite feat guard, rel_holdout det guard, and audit_sha256 manifest hash")

---

## Milestone 0: Environment & ETH-80 Verification
- **Environment**:
  - Python: 3.11.2
  - numpy: 2.4.6
  - scipy: 1.17.1
  - pillow: 13.0.0 (installed into `.venv`)
  - pytest: 9.2.0
- **ETH-80 Dataset**:
  - Fetched via `Topology/fetch_corpus.py --fetch` from `https://codeload.github.com/chenchkx/ETH-80/tar.gz/refs/heads/master`.
  - Stored in `.cache/ETH-80-raw`, symlinked at `data/ETH-80-master`.
  - Verified layout: 8 classes × 10 instances × 41 views = 3280 object images + 3280 mask images.
  - Verification check `Topology/fetch_corpus.py` reported `"verified": true`.
- **Cache Hygiene**:
  - Removed leftover mock files: `work/cache/m70/pack1_qw_weights.json*`.
- **Smoke Tests**:
  - `tests/test_m70_pack1_upgrades.py -k foveated`: 2 passed (`test_build_foveated_place_map_validates_region`, `test_build_foveated_place_map_restricts_build_to_roi`).
  - `tests/test_m70_wiring_smoke.py -k eth80`: 1 passed (`test_optional_eth80_tiny_smoke`).

---

## Milestone 1: Fresh, Verified fit32 Calibration
- **Executed Command**:
  `.venv/bin/python work/tools/m70_llr_fit.py --workers 2 --nested-object-cv --refit --out Topology/m70_llr_profile_clean.json`
- **Profile Verification**:
  - `calibration.load_profile(Path("Topology/m70_llr_profile_clean.json"))` succeeded cleanly with current code digest.
  - Zero restamping performed.
- **Support & Metrics**:
  - Pair pool: 1504 total pairs (480 same-object, 1024 cross-object).
  - Nested 4-fold object-disjoint splits support:
    - Fold 0: `tr_same=360`, `tr_cross=655` (1015) | `va_same=120`, `va_cross=178` (298) -> fold AUC: `0.7848`
    - Fold 1: `tr_same=360`, `tr_cross=672` (1032) | `va_same=120`, `va_cross=105` (225) -> fold AUC: `0.6825`
    - Fold 2: `tr_same=360`, `tr_cross=691` (1051) | `va_same=120`, `va_cross=209` (329) -> fold AUC: `0.6395`
    - Fold 3: `tr_same=360`, `tr_cross=749` (1109) | `va_same=120`, `va_cross=227` (347) -> fold AUC: `0.6548`
  - Cross-fold negatives preserved: 719/719 within-fold same-class negatives evaluated in validation.
  - `oof_auc`: `0.6698`
  - `oof_n`: `1199`
  - `fold_splits_mode`: `"fold_splits"`
  - `res16_fusion_mean`: `0.1154`
  - Shipped channel weights: `BOUNDARY: 0.6418`, `COLOUR: 2.2620`, `STRUCTURE: 0.0000`, `SURFACE: 1.0962`
  - Curves fitted: 9 curves (BAG included, GEOM diagnostic-only).

---

## Milestone 2: Honest Diagnostic Benchmarks
- **Alternated Warmed Foveation Benchmark**:
  - Executed: `.venv/bin/python work/tools/m70_honest_benchmarks.py --only foveation`
  - Results saved to `Topology/honest_benchmarks.json` and detailed in `Topology/m70_diagnostic_benchmarks_report.md`.
  - Clean ETH-80 speedups: `full_object: 1.071x`, `tight_0.5x: 2.548x`, `tight_0.35x: 3.167x`.
  - Clutter canvas speedups: `full_object: 5.654x`, `tight_0.5x: 9.926x` (`n_fov < n_full`: 5/6).
- **Real `orbit_depth` $\sigma_z$ A/B**:
  - Executed: `.venv/bin/python work/tools/m70_honest_benchmarks.py --only sigma_z`
  - Results: `n_pairs: 32/32`, `n_pins_fused: 10`.
  - `ratio_new_over_old_real_mean`: 3.3601 (max 6.0691).
  - `ivw_max_abs_weight_shift_mean`: 0.2395 (max 0.6261).
  - `fused_z_shift_mean`: 4.27614, `fused_sigma_ratio_mean`: 3.5705.
- **Post-Affine Residual Tail & ARAP Gate**:
  - Executed: `.venv/bin/python work/tools/m70_residual_tail_arap_gate.py`
  - Results saved to `Topology/residual_tail.json`.
  - Verdict: **GO** (92/133 matches with p90 > 20px, broad distortion fraction 69.2%).

---

## Milestone 3: True Per-Query Query Weighting Evaluation
- **Executed Commands**:
  - `.venv/bin/python work/tools/m70_true_qweight_eval.py --only capture --tag base` (32 queries, 390.3s)
  - `.venv/bin/python work/tools/m70_true_qweight_eval.py --only capture --tag geo` (32 queries, 374.0s)
  - `.venv/bin/python work/tools/m70_true_qweight_eval.py --only capture --tag geo_rel` (32 queries, 362.7s)
  - `.venv/bin/python work/tools/m70_true_qweight_eval.py --only report`
- **Artifact**: `Topology/m70_true_qweight_results.json`
- **Profile Used**: Fresh clean profile `Topology/m70_llr_profile_clean.json` (zero restamping).
- **Core Findings**:
  - **Per-query weights genuinely vary across queries** (e.g., on m65 protocol queries under `qw_per_query_uniform`, COLOUR std=0.145, SURFACE std=0.113, BOUNDARY std=0.082, STRUCTURE std=0.064, whereas static fit32 has std=0.000).
  - Accuracy summary on DEV16:
    - **m65 protocol queries** (n=16):
      - `qw_profile_baseline`: inst 14/16 (0.8750), cls 16/16 (1.000), w3_auc 0.9375
      - `qw_per_query_uniform`: inst 13/16 (0.8125), cls 16/16 (1.000), w3_auc 0.9062 (delta vs baseline: -0.0625, 95% CI [-0.1875, 0.0])
      - `qw_grid_a1_fixed`: inst 14/16 (0.8750), cls 16/16 (1.000), w3_auc 0.9375 (delta vs baseline: 0.0, 95% CI [0.0, 0.0])
      - `coarse_gate`: inst 15/16 (0.9375), cls 16/16 (1.000), w3_auc 0.9688
      - `bag_only`: inst 15/16 (0.9375), cls 16/16 (1.000), w3_auc 0.9688
      - `logistic_soft`: inst 15/16 (0.9375), cls 16/16 (1.000), w3_auc 0.9375
    - **m61 multiview queries** (n=16):
      - `qw_profile_baseline`: inst 12/16 (0.7500), cls 14/16 (0.8750), w3_auc 0.8438
      - `qw_per_query_uniform`: inst 12/16 (0.7500), cls 15/16 (0.9375), w3_auc 0.8438 (delta vs baseline: 0.0, 95% CI [-0.0625, 0.0625])
      - `qw_grid_a1_fixed`: inst 13/16 (0.8125), cls 15/16 (0.9375), w3_auc 0.8750 (delta vs baseline: +0.0625, 95% CI [0.0, 0.1250])
      - `coarse_gate`: inst 13/16 (0.8125), cls 14/16 (0.8750), w3_auc 0.9062
      - `bag_only`: inst 14/16 (0.8750), cls 15/16 (0.9375), w3_auc 0.9375
      - `logistic_soft`: inst 14/16 (0.8750), cls 15/16 (0.9375), w3_auc 0.8750

## Milestone 4: Single-Change Batch 3 A/B Matrix
- **Status**: Completed, full matrix evaluated (20 arms across Matching core, View pooling, and Representation hooks).
- **Execution Script**: `work/tools/m70_batch3_ab_runner.py`
- **Output Artifacts**: `Topology/m70_batch3_ab_report.md`, `Topology/m70_batch3_ab_report.json`
- **Calibration / Profile**: `Topology/m70_llr_profile_clean.json` (SHA256: `0da5be1775ae8356`).
- **Clean Protocol Compliance**:
  - Zero CONFIRM evaluation (DEV16 report-only, fit32-only calibration).
  - All default flags kept OFF (`MATCH_M70_ENABLED="0"` in environment / `parameters/`).
  - No protected files touched (`data/` tracked files, `parameters/`, `orchestration/binder.py` untouched).
- **Key Empirical Takeaways**:
  1. **Matching Core**:
     - `assign_hungarian_c05`: **Promising** (+0.0312 on m65, +0.0625 on m61, 95% CI [0.0, +0.1562]). Top instance matches: m65 15/16, m61 14/16.
     - `assign_hungarian_c10`: **Promising** (+0.0312 on m65, neutral on m61).
     - `channel_fuse_linear`, `rel_holdout`, `fusion_ex_count_nonneg`: **Neutral**.
     - `edge_weight_geometry_only`, `count_missing_edges`: **Hurt** (-0.0625 and -0.0938 on m61).
  2. **View Pooling**:
     - `soft_pool` (baseline soft-max with log-temperature) is strictly optimal.
     - `view_pool_max`, `view_pool_sum_llr`, `view_pool_lse_tau`: All **Hurt** (drops up to -0.0625 on m65/m61).
  3. **Representation Hooks**:
     - `boundary_flag_soft`: **Promising** (+0.0312 on m61 w3 AUC, 95% CI [0.0, +0.0938], instance top1 moves from 12/16 to 13/16, class top1 moves to 15/16).
     - `surface_lum_only_raw`, `boundary_orient_fourier`: **Neutral**.
     - `colour_grey_world`, `colour_retinex_raw`, `separate_border_own`, `frame_obj_moments`, `edge_graph_knn`: All **Hurt**.
     - `bag_drop_structure`: **Hurt** (drops m65 to 13/16 and m61 to 11/16, demonstrating that STRUCTURE provides essential discriminative signal).




