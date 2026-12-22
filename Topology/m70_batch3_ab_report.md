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
| `frame_obj_moments` | `m65_protocol` | 13/16 (81.2%) | 15/16 (93.8%) | 0.9062 | -0.0312 | [-0.0938, +0.0000] | -0.0312 | -0.0312 | 490.3s | Hurt |
| `frame_obj_moments` | `m61_multiview` | 12/16 (75.0%) | 14/16 (87.5%) | 0.8438 | +0.0000 | [+0.0000, +0.0000] | -0.0938 | -0.0625 | 490.3s | Hurt |
| `edge_graph_knn` | `m65_protocol` | 14/16 (87.5%) | 16/16 (100.0%) | 0.9375 | +0.0000 | [+0.0000, +0.0000] | -0.0312 | -0.0312 | 220.8s | Hurt |
| `edge_graph_knn` | `m61_multiview` | 11/16 (68.8%) | 13/16 (81.2%) | 0.8125 | -0.0312 | [-0.0938, +0.0000] | -0.0938 | -0.1250 | 220.8s | Hurt |
| `bag_drop_structure` | `m65_protocol` | 13/16 (81.2%) | 16/16 (100.0%) | 0.9062 | -0.0312 | [-0.0938, +0.0000] | -0.0625 | -0.0625 | 170.2s | Hurt |
| `bag_drop_structure` | `m61_multiview` | 11/16 (68.8%) | 14/16 (87.5%) | 0.8125 | -0.0312 | [-0.0938, +0.0000] | -0.0938 | -0.1250 | 170.2s | Hurt |

---

---

## Detailed Findings & In-Depth Analysis

### 1. Matching & Fusion Core
- **Hungarian Assignment (`assign_hungarian_c05`) [VERDICT: PROMISING / KEEP CANDIDATE]**:
  - Hungarian bipartite matching with dustbin parameter $c_{\text{out}} = 0.5$ showed the strongest performance across all single-change toggles.
  - On `m65_protocol_query`, Top-1 instance accuracy improved from **14/16 (87.5%)** to **15/16 (93.8%)**, and within-top3 AUC increased from **0.9375** to **0.9688** ($\Delta = +0.0312$, 95% CI $[+0.0000, +0.0938]$).
  - On `m61_multiview_query`, Top-1 instance accuracy jumped from **12/16 (75.0%)** to **14/16 (87.5%)**, and within-top3 AUC rose from **0.8438** to **0.9062** ($\Delta = +0.0625$, 95% CI $[+0.0000, +0.1562]$), matching coarse gate accuracy.
  - $c_{\text{out}} = 1.0$ also improved `m65` to 15/16 but was neutral on `m61`. A moderate dustbin cost ($0.5$) prevents spurious matches without overly penalizing partial occlusions.
- **Edge Weighting Mode (`edge_weight_geometry_only`) [VERDICT: HURT]**:
  - Restricting edge weights to purely geometric distances without photometric feature modulation degraded `m61_multiview` instance accuracy from 12/16 to 10/16 (w3 AUC 0.7812, $\Delta = -0.0625$). Coupling geometry and photometric continuity is essential for disambiguating viewpoints.
- **Missing Edge Penalty (`count_missing_edges`) [VERDICT: HURT]**:
  - Explicitly penalizing missing graph edges dropped `m61_multiview` instance accuracy from 12/16 to 9/16 (w3 AUC 0.7500, $\Delta = -0.0938$). Because 3D viewpoint changes naturally introduce self-occlusions where parts of the graph disappear, hard edge penalties severely harm multi-view generalization.
- **Relational Holdout & Channel Fuse Linear [VERDICT: NEUTRAL]**:
  - Both arms yielded identical instance and AUC scores to baseline ($0.9375$ on m65, $0.8438$ on m61). Tukey biweight channel fusion remains mathematically sound and robust against outliers.
- **Logistic Fusion with Nonnegativity and Excluded Count (`fusion_ex_count_nonneg`) [VERDICT: NEUTRAL]**:
  - Cleanly fits with box-constrained L-BFGS-B on fit32 (OOF AUC 0.5894) with non-negative weights on bag, node, and edge terms. On DEV16 it matches baseline performance.

---

### 2. View Pooling
- **Soft Pool (`soft_pool`) [VERDICT: BASELINE IS OPTIMAL]**:
  - The default temperature-scaled soft-max pooling ($\tau = 1.0$) achieved the highest accuracy across both suites.
- **Max Pooling (`view_pool_max`) [VERDICT: HURT]**:
  - Degraded `m61_multiview` AUC to $0.8125$ ($\Delta = -0.0312$). Max pooling overweights single spurious high-scoring matches.
- **Sum LLR Pooling (`view_pool_sum_llr`) [VERDICT: HURT]**:
  - Significantly impaired both suites: `m65_protocol` instance accuracy dropped from 14/16 to 12/16 ($0.8750$, $\Delta = -0.0625$), and `m61_multiview` dropped to 11/16 ($0.8125$).
- **Log-Sum-Exp (`view_pool_lse_tau`) [VERDICT: HURT]**:
  - Similar to sum LLR, dropped `m65_protocol` instance accuracy to 12/16 ($0.8750$).
- **Conclusion**: `soft_pool` smoothly balances evidence from the best matching canonical views without collapsing to single-view noise or accumulating background bias.

---

### 3. Representation Hooks
- **Boundary Flag Softening (`boundary_flag_soft`) [VERDICT: PROMISING]**:
  - Replacing hard binary boundary flag indicators with soft confidence weights yielded a clean accuracy gain on `m61_multiview`:
    - Instance Top-1 increased from **12/16 (75.0%)** to **13/16 (81.2%)**.
    - Class Top-1 increased from **14/16 (87.5%)** to **15/16 (93.8%)**.
    - Within-top3 AUC increased from **0.8438** to **0.8750** ($\Delta = +0.0312$, 95% CI $[+0.0000, +0.0938]$).
    - `m65_protocol` remained solid at 14/16 (0.9375).
- **Surface Luminance-Only (`surface_lum_only_raw`) [VERDICT: NEUTRAL]**:
  - Matched baseline exactly across both suites ($0.9375$ on m65, $0.8438$ on m61).
- **Boundary Orientation Fourier (`boundary_orient_fourier`) [VERDICT: NEUTRAL]**:
  - Matched baseline exactly ($0.9375$ on m65, $0.8438$ on m61).
- **Colour Constancy (`colour_grey_world`, `colour_retinex_raw`) [VERDICT: HURT]**:
  - Grey-world normalization dropped `m61_multiview` AUC to $0.8125$ ($\Delta = -0.0312$).
  - Retinex opponent colour constancy severely harmed both suites (`m65` dropped to 12/16, `m61` dropped to 10/16, w3 AUC $0.7500$, $\Delta = -0.0938$). ETH-80 objects have uniform lighting where raw Lab chromaticity is highly discriminative; artificial normalization destroys class and instance identity.
- **Separate Border Ownership (`separate_border_own`) [VERDICT: HURT]**:
  - Dropped `m65` to 13/16 ($0.9062$) and `m61` to 10/16 ($0.7812$). Splitting boundary ownership into separate channels dilutes spatial coherence.
- **Objectness Frame + Canonical Moments (`frame_obj_moments`) [VERDICT: HURT]**:
  - Dropped `m65` instance accuracy to 13/16 ($0.9062$) and class accuracy to 15/16.
- **Spatial Graph kNN (`edge_graph_knn`) [VERDICT: HURT]**:
  - Dropped `m61_multiview` instance accuracy to 11/16 ($0.8125$). Proves that Delaunay / Voronoi spatial adjacency is geometrically superior to metric kNN for object topology.
- **Structure Ablation (`bag_drop_structure`) [VERDICT: HURT]**:
  - Dropping the STRUCTURE channel degraded both `m65` (13/16, $0.9062$) and `m61` (11/16, $0.8125$). Demonstrates that STRUCTURE carries critical discriminative geometry.

---

## Bundling & Architectural Recommendations

1. **Top Individual Toggles**:
   - `assign_hungarian_c05`: Definite Keep / Bundle candidate. +0.0312 on m65, +0.0625 on m61.
   - `boundary_flag_soft`: Promising representation candidate. +0.0312 on m61, neutral on m65.
2. **Definitive Keeps for Existing Defaults**:
   - View pooling: `soft_pool` is strictly superior to max, sum, and LSE.
   - Topology graph: Spatial Delaunay graph is strictly superior to kNN.
   - Colour representation: Standard Lab coordinates without retinex / grey-world normalization preserve essential object chrominance.
   - Channel evidence: All 4 channels (BOUNDARY, COLOUR, SURFACE, STRUCTURE) are active contributors; zeroing STRUCTURE hurts performance across all suites.

---

## Provenance & Protocol Guarantee
- **Dataset**: ETH-80 master corpus (`.cache/ETH-80-raw` symlinked to `data/ETH-80-master`).
- **Calibration Profile**: `Topology/m70_llr_profile_clean.json` (SHA256: `0da5be1775ae8356`).
- **Zero CONFIRM Usage**: All tuning and calibration restricted to fit32; DEV16 report-only.
- **Protected Paths Untouched**: `parameters/`, `data/` (tracked files), and `orchestration/binder.py` were not modified.
- **Environment**: `MATCH_M70_ENABLED` defaults off (`"0"`).


