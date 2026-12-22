# M70 Batch 3 A/B Single-Change Matrix Report

- **Evaluated Model / Profile**: `Topology/m70_llr_profile_clean.json` (SHA256: `0da5be1775ae8356`)
- **Evaluation Dataset**: DEV16 (16 objects x 8 classes), 4 stored views/object (`000-000`, `045-000`, `066-117`, `066-243`).
- **Query Suites**: `m65_protocol_query` (16 queries @ `066-063`), `m61_multiview_query` (16 multi-angle queries).
- **Controls**: `coarse_gate` (chamfer pre-gate), `BAG` (profile-calibrated chamfer).
- **Protocol Guarantee**: Zero CONFIRM usage; fit32-only calibration; report-only DEV16; `MATCH_M70_ENABLED` defaults off (`0`).

---

## DEV16 Results Table

| Arm | Suite | Inst Top1 | Cls Top1 | w3 AUC | Delta vs Base (w3) | 95% CI vs Base | Delta vs Gate (w3) | Delta vs BAG (w3) | Wall Time | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 267.2s | Baseline |
| `baseline` | `m61_multiview` | 12/16 (75.0%) | 14/16 (87.5%) | 0.8438 | +0.0000 | [+0.0000, +0.0000] | -0.0625 | -0.0938 | 267.2s | Baseline |
| `edge_weight_geometry_only` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 174.7s | Hurt |
| `edge_weight_geometry_only` | `m61_multiview` | 10/16 (62.5%) | 13/16 (81.2%) | 0.7812 | -0.0625 | [-0.1562, +0.0000] | -0.1250 | -0.1562 | 174.7s | Hurt |
| `count_missing_edges` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [-0.0938, +0.0938] | -0.0312 | -0.0312 | 189.9s | Hurt |
| `count_missing_edges` | `m61_multiview` | 9/16 (56.2%) | 13/16 (81.2%) | 0.7500 | -0.0938 | [-0.1875, +0.0000] | -0.1562 | -0.1875 | 189.9s | Hurt |
| `rel_holdout` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 195.1s | Neutral |
| `rel_holdout` | `m61_multiview` | 12/16 (75.0%) | 14/16 (87.5%) | 0.8438 | +0.0000 | [+0.0000, +0.0000] | -0.0625 | -0.0938 | 195.1s | Neutral |
| `channel_fuse_linear` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 171.3s | Neutral |
| `channel_fuse_linear` | `m61_multiview` | 12/16 (75.0%) | 14/16 (87.5%) | 0.8438 | +0.0000 | [+0.0000, +0.0000] | -0.0625 | -0.0938 | 171.3s | Neutral |
| `assign_hungarian_c05` | `m65_protocol` | 15/16 (93.8%) | 16/16 (100.0%) | 0.9688 | +0.0312 | [+0.0000, +0.0938] | +0.0000 | +0.0000 | 209.3s | Promising |
| `assign_hungarian_c05` | `m61_multiview` | 14/16 (87.5%) | 15/16 (93.8%) | 0.9062 | +0.0625 | [+0.0000, +0.1562] | +0.0000 | -0.0312 | 209.3s | Promising |
| `assign_hungarian_c10` | `m65_protocol` | 15/16 (93.8%) | 16/16 (100.0%) | 0.9688 | +0.0312 | [+0.0000, +0.0938] | +0.0000 | +0.0000 | 207.3s | Promising |
| `assign_hungarian_c10` | `m61_multiview` | 12/16 (75.0%) | 14/16 (87.5%) | 0.8438 | +0.0000 | [+0.0000, +0.0000] | -0.0625 | -0.0938 | 207.3s | Promising |
| `fusion_ex_count_nonneg` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 169.6s | Neutral |
| `fusion_ex_count_nonneg` | `m61_multiview` | 12/16 (75.0%) | 14/16 (87.5%) | 0.8438 | +0.0000 | [+0.0000, +0.0000] | -0.0625 | -0.0938 | 169.6s | Neutral |
| `view_pool_max` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 163.2s | Hurt |
| `view_pool_max` | `m61_multiview` | 12/16 (75.0%) | 13/16 (81.2%) | 0.8125 | -0.0312 | [-0.1562, +0.0625] | -0.0938 | -0.0938 | 163.2s | Hurt |
| `view_pool_sum_llr` | `m65_protocol` | 12/16 (75.0%) | 16/16 (100.0%) | 0.8750 | -0.0625 | [-0.1562, +0.0000] | -0.0938 | -0.0938 | 174.7s | Hurt |
| `view_pool_sum_llr` | `m61_multiview` | 11/16 (68.8%) | 15/16 (93.8%) | 0.8125 | -0.0312 | [-0.1258, +0.0625] | -0.0938 | -0.0938 | 174.7s | Hurt |
| `view_pool_lse_tau` | `m65_protocol` | 12/16 (75.0%) | 16/16 (100.0%) | 0.8750 | -0.0625 | [-0.1562, +0.0000] | -0.0938 | -0.0938 | 181.6s | Hurt |
| `view_pool_lse_tau` | `m61_multiview` | 12/16 (75.0%) | 15/16 (93.8%) | 0.8438 | +0.0000 | [-0.0938, +0.0938] | -0.0625 | -0.0625 | 181.6s | Hurt |
| `surface_lum_only_raw` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 119.4s | Neutral |
| `surface_lum_only_raw` | `m61_multiview` | 12/16 (75.0%) | 15/16 (93.8%) | 0.8438 | +0.0000 | [-0.0938, +0.0938] | +0.0000 | -0.0625 | 119.4s | Neutral |
| `colour_grey_world` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 426.4s | Hurt |
| `colour_grey_world` | `m61_multiview` | 12/16 (75.0%) | 14/16 (87.5%) | 0.8125 | -0.0312 | [-0.0938, +0.0000] | -0.1250 | -0.1250 | 426.4s | Hurt |
| `colour_retinex_raw` | `m65_protocol` | 12/16 (75.0%) | 15/16 (93.8%) | 0.8750 | -0.0625 | [-0.1875, +0.0625] | -0.0938 | -0.0938 | 462.7s | Hurt |
| `colour_retinex_raw` | `m61_multiview` | 10/16 (62.5%) | 13/16 (81.2%) | 0.7500 | -0.0938 | [-0.1875, +0.0000] | -0.0625 | -0.0625 | 462.7s | Hurt |
| `boundary_orient_fourier` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 465.0s | Neutral |
| `boundary_orient_fourier` | `m61_multiview` | 12/16 (75.0%) | 14/16 (87.5%) | 0.8438 | +0.0000 | [+0.0000, +0.0000] | -0.0625 | -0.0938 | 465.0s | Neutral |
| `boundary_flag_soft` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 442.4s | Promising |
| `boundary_flag_soft` | `m61_multiview` | 13/16 (81.2%) | 15/16 (93.8%) | 0.8750 | +0.0312 | [+0.0000, +0.0938] | -0.0312 | -0.0938 | 442.4s | Promising |
| `separate_border_own` | `m65_protocol` | 13/16 (81.2%) | 16/16 (100.0%) | 0.9062 | -0.0312 | [-0.0938, +0.0000] | -0.0625 | -0.0625 | 495.1s | Hurt |
| `separate_border_own` | `m61_multiview` | 10/16 (62.5%) | 13/16 (81.2%) | 0.7812 | -0.0625 | [-0.1562, +0.0000] | -0.1250 | -0.1562 | 495.1s | Hurt |
| `edge_graph_knn` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 220.8s | Hurt |
| `edge_graph_knn` | `m61_multiview` | 11/16 (68.8%) | 13/16 (81.2%) | 0.8125 | -0.0312 | [-0.0938, +0.0000] | -0.0938 | -0.1250 | 220.8s | Hurt |
| `bag_drop_structure` | `m65_protocol` | 13/16 (81.2%) | 16/16 (100.0%) | 0.9062 | -0.0312 | [-0.0938, +0.0000] | -0.0625 | -0.0625 | 170.2s | Hurt |
| `bag_drop_structure` | `m61_multiview` | 11/16 (68.8%) | 14/16 (87.5%) | 0.8125 | -0.0312 | [-0.0938, +0.0000] | -0.0938 | -0.1250 | 170.2s | Hurt |

---

## Summary & Verdicts
- **Keep**: Solid positive delta on both suites or clean improvement with zero runtime regressions.
- **Promising**: Positive trend on one suite, neutral on other; viable candidate for bundling.
- **Neutral**: Within bootstrap noise (|delta| < 0.015, CIs span 0).
- **Hurt**: Noticeable accuracy drop or severe latency penalty.

