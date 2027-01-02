# Speedup Pass Step 1 — finished profile (cat5 frames 0–9, HEAD 2ed1279)

Harness: unprompted cat5 loop (`/tmp/f3_profile.py` lineage),
frames 0–9, stride-1 width-128 (228×128), enroll excluded,
cv2 threads=1. **Unprofiled wall: 45.72s / 10 frames**
(profiled ≈71s). Zero code edits in this step.

## `_update_figure_gain` split (28.1s cum / 10 calls)

| callee | calls | cumtime | note |
|---|---|---|---|
| `figure.build_figure` | 10 | 13.96s | inside: `_uf` 3.90s/15723 calls (scipy `uniform_filter`), `median` 0.97, `clip` 0.78, dilation/erosion 0.70/0.63; `_bilateral_lstd` only 0.38s — NOT touched |
| `consensus.compute_boundary_layers` | 10 | 12.06s | inside: `_activity_lum_both` 13.58s/12 calls (incl. 2 outside gain) → Gabor `_conv2d`/scipy correlate 11.9s tottime |
| `enclosure._enclosure_map` | 8 | 5.75s | inside: `_diffuse_enclosure` → `interior_field._downsample` `np.nanpercentile` ureduce = 6.42s cum / 72960 block calls (sparse `spsolve` itself is small) |
| Farneback `flow`+`flow_bwd` | 18 | 0.12s | negligible — not a hotspot |
| lab conversion | 10 | 0.03s | negligible |

## `build_tracked_map` split (24.1s cum / 2 calls ≈ 12s/call)

| callee | calls | cumtime | leaf hotspot |
|---|---|---|---|
| `build_place_map` | 2 | 10.8s | `_readouts_for` 8.57s → `_pool` → `_sample_area` 6.42s cum (7641 calls, 3.34s tottime): pure-Python disk-offset loop per site |
| `build_channel_geometries` | 2 | 11.8s | `_agr` 4.10s/43384 calls → `_slice_feature_rows(z)` 3.57s/136208 calls (re-slices the WHOLE matrix per pair!) + `dim_agreement` 2.08s/68104 calls |
| (matching, via `_refine`) | — | `match_pair` 11.0s cum overlaps place-map lane | `_extra_agreement` 1.85s cum/133873 calls, `_pair_topology` 3.24s/16778, `_refine` tottime 1.41s |

Top-15 tottime overall: scipy correlate 11.92s (Gabor),
`build_figure` 3.77s, `_sample_area` 3.61s,
`_extra_agreement` 2.27s, `uniform_filter1d` 2.08s
(via `_uf`), ufunc reduce 2.05s, dict.get 1.65s,
`_slice_feature_rows` 1.49s, `_refine` 1.41s.

## Attack order (measured, parity < 1e-5)

1. Gabor `_conv2d` → `cv2.filter2D` + precomputed cropped kernels (Step 2; bench: ≤7.5e-07 diff, up to 40× on mid kernels).
2. `_downsample` nanpercentile → vectorized sort+gather quantile (Step 3).
3. `_sample_area` → padded gather-sum vectorization (Step 3).
4. `_agr` → width-cached feature index + row-only slicing; `dim_agreement` pure-Python fast path; `_extra_agreement` micro-opt (Step 3).
5. `figure._uf` uniform_filter → benchmark integral-image/cv2-blur replacement (Step 3, only if parity holds).
6. Disk layer cache for flow/layers/enc_map (Step 4).
