# Post-audit2 verification (H-series)

Single-SHA renders land here at H7 (do not overwrite
`xray_channels_postAudit/`). Baseline for all before/after tables:
`2234034` (E4 render SHA).

## H1 — act_col raw-linear divisor (gate table, before `3f1fb60` → after H1a)

Divisor in `dense_field` act_col: adapted lum → `linear_grey(img)`
(raw BT.709 linear, identical to `opponent_channels[:,:,0]`).
Consensus `_activity_col_both` unchanged (already raw-linear).
Verified pre-fix: shading far-ratio 0.221 (dense, adapted) vs 0.906
(consensus, raw) on s=0.2 saturated seam; denominators algebraically
identical in all 4 normaliser modes (`tests/test_h1_actcol_parity.py`);
dark-shadow chromatic ripple maxima 0.054/0.044 (<< 0.25, no H1b).

| tag·frame | nodes s0/s2/s4 before→after | act_col_4 med | act_col_4 p95 | frac>0.25 | COLOUR med / %0 | SURFACE30 med / %0 |
|---|---|---|---|---|---|---|
| cat1·15 | 126/347/502 → 115/327/487 | .0403→.0376 | .236→.240 | .044→.047 | 1.51→1.47 / 12.5→12.8 | 0 / 81.3→80.7 |
| cat1·26 | 124/354/528 → 122/353/626 | .0356→.0442 | .237→.287 | .045→.063 | 1.76→1.55 / 13.5→13.1 | 0 / 80.0→80.7 |
| cat3·15 | 119/332/641 → 114/326/638 | .0418→.0316 | .206→.207 | .034→.034 | 4.46→4.43 / 11.0→10.3 | 0 / 86.0→85.3 |
| cat3·25 | 122/397/770 → 117/356/769 | .0452→.0385 | .231→.242 | .043→.048 | 3.66→3.85 / 10.2→9.9 | 0 / 84.7→85.3 |
| cat5·15 | 74/539/2018 → 108/523/1986 | .0389→.0637 | .499→.367 | .142→.116 | 7.67→7.81 / 11.2→11.1 | 0 / 86.0→86.0 |
| cat5·51 | 85/433/1345 → 92/429/1299 | .0312→.0388 | .260→.218 | .052→.035 | 8.71→8.62 / 12.9→13.0 | 0 / 93.3→94.7 |
| white·15 | 132/397/127 → 137/415/201 | .0249→.0241 | .142→.186 | .014→.028 | 1.30→1.15 / 1.8→2.3 | 71.6→67.7 / 16→18 |
| white·30 | 146/439/279 → 160/473/433 | .0324→.0343 | .192→.270 | .028→.057 | 1.58→1.58 / 3.0→2.9 | 0 / 73.3→74.0 |

Reading: shading-driven colour activity falls where blinds/shadow
dominate (cat5 p95/frac down); genuine chromatic edges gain
(white colour nodes up from a low base); cat SURFACE[30] abstention
unchanged. Cache: dense settings key bumped
(`cf5-norm-chroma-linear-lum`); BASIS_VERSION v7 unchanged.
