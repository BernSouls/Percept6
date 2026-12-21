# M70 Diagnostic Benchmarks Report

## 1. Alternated Warmed Foveation Benchmark
- **Script**: `work/tools/m70_honest_benchmarks.py --only foveation`
- **Artifact**: `Topology/honest_benchmarks.json`
- **Protocol**: 1 discarded warmup full build, then alternate full,fov x 3 per variant; MEDIAN times; 6 real ETH-80 images (`dev16[0:6]`, view `000-000`) + seeded clutter canvas 512px (seed `20261221`).
- **ROI Contract**: `region=(cx,cy,extent)` is a disk of radius `extent/2`; `full_object` passes extent (= 2 * p90 anchor radius), `tight_0.5x` passes `0.5 * extent`, `tight_0.35x` passes `0.35 * extent`.

### Clean ETH-80 Images (6 images: apple/1, apple/2, car/1, car/2, cow/1, cow/2)
| Variant | Median Full (s) | Median Fov (s) | Median Speedup | Anchors in ROI | Refusals |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `full_object` | 0.5743 | 0.5364 | 1.071x | 100% | 0 |
| `tight_0.5x` | 0.5761 | 0.2332 | 2.548x | 100% | 0 |
| `tight_0.35x` | 0.5535 | 0.1745 | 3.167x | 100% | 0 |

### Synthetic Clutter Canvas (512x512 Canvas, Object in Center)
| Variant | Median Full (s) | Median Fov (s) | Median Speedup | `n_fov < n_full` | Anchors in ROI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `full_object` | 1.8943 | 0.3344 | 5.654x | 0/6 | 100% |
| `tight_0.5x` | 1.9435 | 0.1976 | 9.926x | 5/6 | 100% |

---

## 2. Real `orbit_depth` $\sigma_z$ A/B Benchmark
- **Script**: `work/tools/m70_honest_benchmarks.py --only sigma_z`
- **Artifact**: `Topology/honest_benchmarks.json`
- **Protocol**: All 16 `m65_protocol_query` queries x aux pairs `{000-000, 045-000}` `orbit_depth`.
  - Shipped / New: $\text{hypot}(\sigma_{px}, err) / s$
  - Actual Old (pre-Pack-1): $\sigma_{px} / s$
  - Old reported in b5ba90c (invalidated): $\text{hypot}(\sigma_{px}, err) / s^2$
- **Total Pairs**: 32 pairs evaluated (32/32 ok).
- **Total Pins Fused**: 10 pins fused across views.
- **Metrics**:
  - `ratio_new_over_old_real_mean`: **3.3601**
  - `ratio_new_over_old_real_max`: **6.0691**
  - `ivw_max_abs_weight_shift_mean`: **0.2395**
  - `ivw_max_abs_weight_shift_max`: **0.6261**
  - `fused_z_shift_mean`: **4.27614**
  - `fused_z_shift_max`: **19.20651**
  - `fused_sigma_ratio_mean`: **3.5705**

---

## 3. Post-Affine Residual Tail & ARAP Gate by View-Gap Bucket
- **Script**: `work/tools/m70_residual_tail_arap_gate.py`
- **Artifact**: `Topology/residual_tail.json`
- **Protocol**: `post_affine_residual_report` with exact `a_matrix` / `translation` / `a_center` on 133 same-object matches across `dev16`, `fit32`, and `small` (<35 deg) buckets.
- **Verdict**: **GO**
  - **Verdict Summary**: GO for conditional ARAP: 92/133 matches (`broad_frac=0.692`) have `p90 > 20 px`.
  - Non-rigid/parallax structure systematically remains after exact affine transformation across all view-gap buckets.

### Bucket Breakdown
| Bucket | Gap Range | Matches | p50 Median (px) | p90 Median (px) | p95 Median (px) | Inlier@10px Mean | Inlier@20px Mean | Matches with p90 > 20px |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Small** | 22.0° | 6 | 6.161 | 19.648 | 26.071 | 76.11% | 90.28% | 3/6 (50.0%) |
| **Medium** | 35.7° – 46.0° | 24 | 6.498 | 20.374 | 27.044 | 74.29% | 88.43% | 13/24 (54.2%) |
| **Large** | 54.0° – 180.0° | 103 | 6.508 | 23.580 | 32.547 | 72.92% | 86.83% | 76/103 (73.8%) |
| **Total / Overall** | 22.0° – 180.0° | 133 | — | — | — | — | — | **92/133 (69.2%)** |
