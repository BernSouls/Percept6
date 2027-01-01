# Stage C — enclosure-mass ablation (one variable at a time)

Harness: stride-1 width-128 frames (z9_5 protocol), enclosure maps
via `enclosure._enclosure_map` on consensus boundary layers.
Mass = mask-independent total enclosure sum
(`enc_in*mask_px + enc_out*(N-mask_px)` over the GT mask where one
exists; total sum otherwise). Variants toggle `contracts._text`
attributes only; HEAD defaults are FLOOR_LOCAL=1.0 (getattr
fallback), DS_PCTILE=75 (getattr fallback), TEXRIDGE_CHROMA=True.

Frames: the 8 f7 targets at source indices (capture k -> source 2k:
white15->30, white30->60, cat1 15->30, cat1 26->52, cat3 15->30,
cat3 25->50, cat5 15->30, cat5 51->102) plus cat3:100 (GT,
background enc_mean_out_GT 0.533 inflated), cat5:51/100/210 (GT;
the z9_5 coldstart_flood/popped frames), white:115 (GT).

## Map-level results (delta vs base, px-mass)

GT-outside (clutter) mass deltas:

| frame | base | floor0 | floor05 | ds50 | ds90 | chroma_off |
|---|---|---|---|---|---|---|
| white:60 | 948 | -20 | -18 | 0 | 0 | -1 |
| white:115 | 926 | -24 | -16 | 0 | 0 | -3 |
| cat1:52 | 6071 | -404 | -258 | -723 | +524 | -17 |
| cat3:50 | 8990 | -536 | -416 | -595 | +580 | +4 |
| cat3:100 | 12379 | -400 | -325 | -507 | +516 | -22 |
| cat5:51 | 7896 | -946 | -553 | -710 | +545 | -8 |
| cat5:100 | 8240 | -1149 | -674 | -657 | +466 | +27 |
| cat5:210 | 7680 | -573 | -395 | -516 | +399 | +34 |

GT-inside (subject) mass deltas for ds50: white:60 0, white:115 0,
cat1:52 -333, cat3:50 -199, cat3:100 -151, cat5:51 -447,
cat5:100 -689, cat5:210 -450. Total-mass deltas for ds50 are
negative on every cat frame (-655..-1346) and exactly 0.0 on all
three white frames probed (30/60/115).

Findings:
- **DS_PCTILE 75->50** cuts clutter mass on every cat GT frame
  (-507..-723) with white maps bit-identical (delta exactly 0.0).
  Mechanism: coarse barrier pooling percentile; thin genuine
  contours survive via the unchanged second-max term, broad weak
  clutter pooling drops.
- FLOOR_LOCAL 0/0.5 also cuts clutter but costs more cat5
  interior mass per clutter gained on cat3, and is not adopted
  (one-variable discipline; ds50 dominates on the white-neutral
  criterion).
- TEXRIDGE_CHROMA off is a no-op at map level (+-30 px-mass):
  the chroma texture ridge is not the clutter-mass driver.
- ds90 moves clutter the wrong way (+399..+580): confirms the
  percentile direction.

## Synthetic fixture

192x256 cluttered-noise background flanking a smooth low-contrast
disc: ds50 cuts far-clutter mass 12664 -> 6697 (-47%) but also
drops disc interior mean 0.703 -> 0.382 (the disc's own broad weak
contour pools lower). This is the known cost side of ds50;
real-data interior deltas above are the measured version.

## Runner confirmation (cat3, stride-1 unp, ds50 vs HEAD board)

| frame | base IoU | ds50 IoU | delta |
|---|---|---|---|
| cat3 t50 | 0.4392 | 0.4967 | +0.0575 |
| cat3 t100 | 0.6772 | 0.6492 | -0.0280 |

Popped-only mean (= all-frames here, both frames popped both
ways): 0.5582 -> 0.5730. Coverage 2/2 -> 2/2. Wrong masks
(IoU<0.10): 0 -> 0. **n=2: no conclusion drawn from these cells
alone**; they satisfy the keep-guardrail (popped-only/coverage
hold, white mass does not rise — white is bit-identical) without
proving a win.

## Decision

Adopt `INTERIOR_DS_PCTILE = 50.0` as the declared production
default (`contracts/_text.py`; previously an undeclared getattr
fallback of 75.0). Validation gate: the Stage F full scoreboard
regen at this HEAD — if popped-only mean or coverage regresses
on any clip vs the Stage 7b board (same stride-1 protocol),
revert the constant. FLOOR_LOCAL and TEXRIDGE_CHROMA unchanged.
Border witness untouched (underpowered deltas; workflow rule 3).
