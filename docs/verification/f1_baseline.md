# F1 baseline telemetry (floor-spill attribution)

Parity (hook OFF vs ON, live runner):
- white t15: mask_bit_exact=True prob_bit_exact=True seed_info_equal=True
- white t30: mask_bit_exact=True prob_bit_exact=True seed_info_equal=True
- cat1 t15: mask_bit_exact=True prob_bit_exact=True seed_info_equal=True
- cat1 t26: mask_bit_exact=True prob_bit_exact=True seed_info_equal=True

| tag:t | mask_frac | place_cap | enc_in | enc_out | enc_contrast | dispute_co | co≥.65 | co==.5 | par_waive85 | depth_resets(surr) | disp_strong_wall | seed_on_par | warmfloor | IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| white:t15 | 0.1842 | - | 0.940 | 0.097 | 0.843 | 630 | 630 | 0 | 0 | 891(330) | 572 | 0 | 593 | - |
| white:t30 | 0.2686 | - | 0.929 | 0.180 | 0.749 | 462 | 462 | 0 | 35 | 1177(160) | 407 | 228 | 315 | - |
| cat1:t15 | 0.3831 | - | 0.841 | 0.350 | 0.490 | 3475 | 3431 | 44 | 399 | 6689(1181) | 694 | 232 | 1876 | - |
| cat1:t26 | 0.4051 | - | 0.751 | 0.311 | 0.440 | 3506 | 3417 | 89 | 0 | 6464(1235) | 1006 | 0 | 1484 | 0.671 |
| cat3:t15 | 0.4383 | - | 0.837 | 0.308 | 0.528 | 6325 | 5956 | 369 | 11 | 5818(2163) | 2750 | 0 | 2233 | - |
| cat3:t25 | 0.4108 | - | 0.766 | 0.294 | 0.472 | 4542 | 4139 | 403 | 0 | 5608(1446) | 1883 | 0 | 2575 | - |
| cat5:t15 | 0.0000 | - | - | 0.522 | - | 4139 | None | None | None | None(None) | None | None | None | - |
| cat5:t51 | 0.0000 | - | - | 0.524 | - | None | None | None | None | None(None) | None | None | None | 0.000 |

Full per-target attribution + provisional (S8/S10) numbers: `f1_baseline.json`.
Notes:
- Parity: hook OFF vs ON bit-exact (mask+prob+seed_info) on white/cat1 via the
  live runner; synthetic parity after the near_ok rasterisation fix also exact.
  Fast replay (`run_capture`) is therefore verified bit-exact.
- `place_capture_rate` is not carried in `seed_info` (separate function,
  figure.py:1982); reported by the X-ray harness at F7.
- Parallax absent (`par_hard_px=0`) at white:t15, cat1:t26, cat3:t25 — S6/S7
  par measures are live only where parallax exists (cat1:t15, white:t30).
- cat5:t15 abstains `coldstart_flood`, cat5:t51 `insufficient_seeds` (mask 0);
  attribution fields absent on the early-return path by design.
- `disputed_crossing_strong_wall` counter counts colour-only disputed
  admissions on strong (MULTI|TEXTURE_ONLY) un-shadowed cause pixels — the
  F3.3 wall-gate target. Direct disp&par_hard&strong&unshadowed is much
  smaller where par_hard exists, because par_hard vetoes most such pixels.
- `warmfloor_globalok_not_shade_px` = admitted (non-seed) px passing the wide
  global colour gate but not the shade-direction gate (floor/rug crossing
  proxy). `admitted_global_only_px` excludes disputed px.
- Provisional: `bgv_frac_finite_rows` = fraction of finite tracked rows whose
  current point lies on the bg mask; `dup_ratio_nn_le_1px` = fraction of
  returned provisional pts with a neighbour within 1px; link_radius=28px vs
  median NN ~1.3-2.4px (S10 physical-radius mismatch).
