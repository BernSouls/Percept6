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

## H3a — figure baseline post-H1/H2 (read-only; captures via replay-recording)

Captured with a `build_figure`-input recording harness (runner
sequential capture; replay verified bit-identical). Raw `build_figure`
outputs (runner coldstart gate applied afterwards where noted).

| tag·t | src | mask | bbox | capt150 | seeds | dispute | rejC/T/B/W/R | frontier | fill_add (contrib filled) | par_hard px / vetoes / stripped |
|---|---|---|---|---|---|---|---|---|---|---|
| cat1·15 | provisional | 0.0681 | (0,30,52,107) | 0.107 | 53 (x5–48,y32–105) | 396 | 859/2661/435/354/192 | 7095 | 14 (19) | 2135 / 4229 / 243 |
| cat1·26 | provisional | 0.3985 | (2,28,127,155) | 0.413 | 51 (x24–64,y70–112) | 3314 | 50273/39476/17885/18085/600 | 79311 | 536 (780) | 0 / 0 / 0 |
| cat3·15 | provisional | 0.4378 | (0,0,127,227) | 0.580 | 51 (x77–107,y31–70) | 6314 | 47529/116234/22472/76233/21534 | 161713 | 83 (459) | 567 / 4285 / 0 |
| cat3·25 | provisional | 0.4458 | (0,0,127,227) | 0.533 | 65 (x19–119,y8–56) | 5714 | 63356/221524/31787/173187/18588 | 266523 | 495 (1063) | 0 / 0 / 0 |
| cat5·15 | provisional | 0.5536 raw → runner `coldstart_flood` empties (gate 0.70; pre_cap filled 1253) | (0,0,127,227) | 0.647 raw | 96 (x45–106,y28–88) | 4139 | 63138/130841/32388/90435/20949 | 188745 | 576 (1253) | 0 / 0 / 0 |
| cat5·51 | none | 0.0 `insufficient_seeds` (no dominant cluster: sizes [6,4,3,1], kept 0/49) | — | 0.0 | 0 | — | — | — | — | — |
| white·15 | provisional | 0.1799 | (40,28,95,87) | 0.607 | 64 (x68–87,y45–64), cluster [64,50] | 758 | 5093/4577/3071/525/409 | 7857 | 13 (70) | 0 / 0 / 0 |
| white·30 | cold_anchors | 0.2662 | (27,20,112,87) | 0.827 | 120 | 461 | 6806/7041/4655/877/232 | 14066 | 227 (142) | 1639 / 4542 / 463 |

Enclosure contrast (enc>0.85 & unclaimed vs enc<0.15 median L*):
cat1·15: 8019 px unclaimed of 9219 enc>0.85 (87%), mean L* 30.0 vs
63.8 outside (−33.9). cat1·26: only 40 px unclaimed (growth succeeded
when `par_hard_px=0`). cat3·15/25: 619/321 px unclaimed of ~8–9.5k —
enclosure mostly claimed (the mask is the enclosure, including its
diagonal leak). cat5·15 raw: 2077/5308 unclaimed. white·15: 85/2061.

H3b lead: cat1·15 stall coincides with `par_frontier_vetoes=4229`
against only 7095 frontier evals (and `rej_texture=2661` > `rej_colour
=859`); at t26 with no par_hard the same seeds-source grows to 0.40.
Replay A/B (parallax ablation, gate sweeps) follows in H3b.
Cache: NO (report only); Schema: NO; BASIS_VERSION v7.

## H3b — cat1 enclosure stall: par_hard veto inside strong enclosure (FIX)

Hypothesis (H3a counts): stall is the parallax veto, not colour/texture
gates. Replay A/B on recorded cat1 t15 inputs: noPar 0.0681→0.4147
(capt 0.453); texGate5/8, colGate30, disputeDepth14, encMin0.5,
shadeL50, ridgeOff all stall at 0.068. Mechanism: par_hard fires
inside the enclosure (11.7% of enc>0.85 vs 4.1% outside) while the
eroded-belief mask is empty (0px, coldstart), so `~eroded` vetoes
unconditionally (4229 vetoes / 7095 evals).

Fix (`figure/figure.py` par arbitration): strong-enclosure interior
(`enc>0.85`) counts as inside; veto there requires corroboration or
colour-step rejection. Curve (replay, post-fix code):

| frame | mask before→after | capture | leak enc<0.15 px | verdict |
|---|---|---|---|---|
| cat1·15 | 0.0681→0.3651 | 0.107→0.407 | 26→398 | recovered |
| cat1·26 | 0.3985→0.3985 | 0.413 | 450 | unchanged (par None) |
| cat3·15 | 0.4378→0.4382 | 0.580→0.580 | 272 | unchanged |
| cat3·25 | 0.4458→0.4458 | 0.533 | 604 | unchanged |
| cat5·15 | 0.5536→0.5536 raw | 0.647 raw | 2308 | unchanged (par None; runner gate still empties) |
| white·15 | 0.1799→0.1799 | 0.607 | 0 | unchanged |
| white·30 | 0.2662→0.2686 | 0.827→0.827 | 2 | control ✓ (±0.02) |

Synthetic fixture `tests/test_h3b_par_enclosure.py`: interior par
barrier band across an enclosed disk stalls right-torso coverage at
0.0 pre-fix, >0.85 covered post-fix; exterior par ridge in low
enclosure still seals (<0.02 crossing). Regression: figure suites
86 passed, 3 failed — all 3 verified pre-existing by cp-toggle
(`test_abstain_band_borderline_and_default_off`,
`test_screened_poisson_enclosure_no_midline_cliff`,
`test_screened_poisson_probe_table`). Cache: NO (growth arbitration
only); Schema: NO; BASIS_VERSION v7.

## H3c — cat3 provisional seeds: minority-union trigger measured against capped sample (FIX, partial-by-design)

Mechanism (recorded cat3 tracks): t25 motion selection (residual
>=1.5px) concentrates on the top rug/floor band; torso fg residual
p50 0.73px. The 132-pt selection is 12% of 1129 enclosure-strong
rows -- a minority under the documented [Commit 3] rule -- but the
trigger compared against the top-150-capped ranking (132*3 !< 150),
so the union never fired. Fix: compare against the uncapped
enclosure-strong count (`_n_strong`).

Replay curve (filter+figure sim, recorded inputs; baseline V0):

| frame | kept | torso-band frac | mask | capture150 | leak015 |
|---|---|---|---|---|---|
| cat3·15 | 51→51 | 0.00→0.00 | 0.4382→0.4382 | 0.580 | 272 |
| cat3·25 | 65→92 | 0.00→0.92 | 0.4458→0.4108 | 0.533→0.507 | 604→610 |
| cat1·15 | 53→80 | — | 0.3651→0.3745 | 0.407→0.427 | 398→455 |
| cat1·26 | 51→75 | — | 0.3985→0.4051 | 0.413→0.420 | 450→504 |
| white·15 | 64→111 | — | 0.1799→0.1842 | 0.607→0.613 | 0 |
| cat5·15 | 96→96 | — | 0.5536→0.5536 | 0.647 raw | 2308 |

White control ✓ (+0.006 ≤ ±0.02). Residual (documented, not fixed
here): cat3·15 takes the starve-rescue path (fg split yields 4
tracks); its top-150-by-enclosure ranking is a diffusion-saturation
contest won by the rug corner (threshold enc 0.989; 342 torso rows
at enc>0.9 below cut). Per-cell-capped diverse ranking was measured
and REJECTED: every setting fragments cold-start dominance on
cat5·15 (kept=0, no_dominant_cluster) -- cat5·15 takes the same
starve path, so diversity cannot be scoped to cat3. The t15 seed
placement waits on the H3d enclosure behaviour (the rug corner's
enc≈1.0 is itself the leak). Synthetic fixture
`tests/test_h3c_provisional_coverage.py` (fails pre-fix, passes
post-fix). Suites: provisional/starve/commit3/commitA 14 passed;
1 failure (`test_panel_surface_labels...`) verified pre-existing by
cp-toggle. Cache: NO; Schema: NO; BASIS_VERSION v7.

## H3d — cat3 enclosure leak & dispute carry: measured, no safe small fix (report-only)

(1) H3c alone (replay, post-H3c seeds): cat3·25 mask 0.4458→0.4108,
capt 0.533→0.507, seeds torso-band 0.00→0.92; cat3·15 unchanged
(starve path). The mask barely moves because the enclosure band,
not the seeds, drives growth.

(2) `_disp_depth` reset A/B (cp-toggle variants, replay):
noreset (depth = ring distance): cat3·15 mask 0.438→0.083 capt
0.580→0.107; white·15 capt 0.613→0.520 (control FAIL); cat1 capt
−0.04 both frames. Bounded (reset only at depth-0 neighbours):
cat3·15 0.159/0.200, t25 0.320/0.400; white/control unchanged;
cat1 ≈unchanged. Verdict: the both-pass reset is load-bearing --
legitimate growth traverses texture-conflicting fur via disputed
chains longer than dispute_max_depth=7 rings from seed, re-rooting
at both-pass pixels. REJECTED both variants; reset0 kept.

(3) Why the enclosure leaks: screened-Poisson diffusion over the
normalized lum+chroma+texture-ridge barrier. Barrier along the
enc>0.85 component boundary is broadly weak: 189/490 boundary px
have edge<0.3 (tail↔tan-floor and head↔dark-rug junctions have
edge≈0 segments -- soft/shadowed outline stretches normalized down
by the frame's strong rug-stripe edges). κ=60 conductivity with
~21px diffusion length bridges the gaps: rug corner, cat body and
bottom-left wood form ONE enc>0.85 component (9526px). Parameter
sweeps cannot seal it: κ200 and 3px barrier dilation GROW the
interior (enc85 9526→11313/10941, dispute 6325→6773/6927);
_K_LAM 36→9 collapses enc85 (cat1→0, breaks H3b witness) and
white capt 0.613→0.573. `dispute_enc_min` 0.85/0.95 trades capture
on every tag (white 0.573/0.473 FAIL). REJECTED all.

Root cause statement: cat3's remaining mask error is enclosure
barrier quality at outline junctions (edge≈0 segments), not the
dispute machinery. A barrier-source change (e.g. typed-edge
strength into _diffuse_enclosure) is a new enclosure programme,
out of H3 scope. No code change in H3d. Cache: NO; Schema: NO.

## H3e — cat5 coldstart_flood verification post-H3b–d (no fix; cap untouched)

Fresh live runner capture (post-H3b/H3c/H3d code): cat5·15 still
`coldstart_flood` -- raw build mask_frac 0.5536 (seed_cov 0.251,
96 kept seeds on upper torso/neck), runner empties it; diag
identical to H3a (dispute 4139 colour-only, fill_additions 576,
pre_cap_filled_hole_pixels 1253, frontier 188745). cat5·51:
`insufficient_seeds` (no dominant cluster [6,4,3,1] of 14
survivors) -- provisional not invoked (cold pool present), so
H3b/H3c cannot affect it. Seeds were never cat5's problem
(unlike cat3): vertical-blinds/tile enclosure flooding is. The
0.45 cap is not weakened; cat5 remains safely abstained at both
frames. Cache: NO; Schema: NO.

## H4a — white rightward wing & bilateral_symmetry=0: NOT bugs (documented root causes)

Wing (tracked Z4 map, white t15): 10 anchors at x>110 (bbox1+15;
20 at x>100), y37–77, all BOUNDARY[28]=0 (blank wall), incident to
383 geometry edges. Full-build map has NO anchors beyond bbox+15.
Wing anchors match enrollment-graph anchors within 0.1–4.0px (253
enrollment anchors sit at x>110): they are legitimate tracked
scene anchors of the uniform 150-place coverage web, not drifted
ghosts (128/150 tracked anchors match enrollment <3px). At t30 the
figure bbox extends to x=112 and no wing remains beyond +15.

bilateral_symmetry=0 (all channels, t15+t30): the F28 mirror-axis
estimator abstains -- cloud anisotropy ev_min/ev_max = 0.657 (t15) /
0.588 (t30) > 0.5 → mirror_alpha=NaN → no pair can pass. Removing
wing anchors RAISES anisotropy to 0.890 at t15: the wing is not the
cause (2705 pairs pass |d_r|<=0.05; the mirror term is never
evaluated). By-design honest abstention on a near-isotropic web
cloud. No code change in H4a.

## H4b — inspect_channels reporting bugs (FIX)

1. `panel_nodes` read raw `cap["belief"]["bbox"]` (None whenever
   expected_fg_bbox is None at t) instead of the carried-back
   `bbox_used` main() computes for every other panel: no magenta
   box and in-bbox=0 in funnel stats. Now uses bbox_used and
   reports belief_bbox_raw + belief_bbox_from_t honestly.
   Live check (white t10): raw None, carried from t6, funnel
   in-bbox 61 (full) / 107 (z4) instead of 0.
2. BOUNDARY legend counted every flag as `>0.2`, hiding all
   negative border_own sites. Legend now splits bo+/bo−, and
   stats gain `boundary_flags` (pos/neg counts per flag, full+z4).
   Live check (white t10 z4): bo+ = 4, bo− = 64 (old legend
   showed only "border_own=4"). R5 signed==0 ABSENT guard untouched.
Cache: NO (reporting only); Schema: stats JSON additive only.

## H5a — physical act_lum floor _WEBER_EPS 1e-3 → 0.02 (both impls; FIX)

Calibration (measured): pooled-energy surround medians are 0.027
(white s2) vs 0.8–1.2 (cats), so the 1e-3 floor never bound on real
frames -- the effective floor was 0.5·med. Sweep (dense_field):
eps 0.02 suppresses ±2LSB-class steps (lum2 p95 0.157<0.25) while
Δ4 steps still fire (p95 0.311@128, 0.499@48; Δ8 0.463); 0.04 kills
Δ4@128 (0.156) -- rejected. Consensus single-frame recompute:
white t15 luminance_only 2560→1695 (−34%) at 0.02, cat1/cat3
bit-identical; white t30 unaffected (larger medians).

Gate (dense_field, eps 1e-3→0.02): only white·15 moves (lum2
frac>0.25 0.1912→0.1833, s2 nodes 415→394); cat1·15/26, cat3·15/25,
cat5·15/51, white·30 bit-identical. Live runner white capture
(cp-toggle vs pre-floor code): t15 0.613=0.613, t30 0.827=0.827 --
hard control ✓ (figure path does not read act_lum directly).

Changes: `_WEBER_EPS = 0.02` in local_difference + consensus
(mirrored), value rides dense_settings_key (tag
`cf5-norm-chroma-linear-lum-weber0.02`); stale "(0.015)" chroma
comment corrected to 0.05. New `tests/test_h5a_actlum_parity.py`
(5 tests: constants, denominator parity ×4 modes exact, wall quiet
both, steps fire both). B4 gradient expectation updated (975→29
nodes by design; ordering uniform<gradient<<noise preserved).
Suites: m36/m58/z7c/h1/h5a/z7a 42 passed. Cache: YES (dense key);
Schema: NO; BASIS_VERSION v7 unchanged.

## H5b — periodic_strength sweep: NOT enabled (report-only)

Sweep s ∈ {0, .25, .5, .75, 1} × 4 tags × 2 frames (single-frame
recompute, flow=0; typed cause counts LUM/TEX/MULTI):

| frame | LUM s0→s1 | MULTI s0→s1 | COL s0→s1 | TEX | periodic_px |
|---|---|---|---|---|---|
| cat1·15 | 3484→3211 | 4360→4307 | 3013→3066 | 3154 | 4622 |
| cat1·26 | 3068→2809 | 4824→4763 | 3411→3472 | 3126 | 5090 |
| cat3·15 | 3432→3313 | 4648→4580 | 2552→2620 | 3872 | 3886 |
| cat3·25 | 3621→3492 | 4883→4873 | 2577→2587 | 3724 | 3861 |
| cat5·15 | 4978→4288 | 8881→6328 | 3216→5769 | 5516 | 8951 |
| cat5·51 | 5798→5357 | 3755→3656 | 2599→2698 | 7537 | 3822 |
| white·15 | 1695→1632 | 3161→3134 | 253→280 | 436 | 1009 |
| white·30 | 1313→1307 | 4671→4650 | 281→302 | 1075 | 564 |

Findings: suppression acts only on the luminance response, so
TEX_ONLY (the stripe texture typing) is untouched on every frame;
LUM_ONLY falls 3–8% on cats; on cat5·15 the dominant effect is
RE-TYPING blinds MULTI→COLOUR_ONLY (−2553/+2553px), not clutter
removal. cause_raw/strength_raw verified bit-identical across s
(figure wall cap + runner corroboration read raw, runner.py:3297,
figure.py:1732 -- figure barriers unaffected by construction, and
test_periodic_wall_separation pins mask identity). The enable
condition (cuts periodic clutter without side effects) is not met:
default stays 0.0. Cache: NO; Schema: NO. Note: s>0 runs
_type_maps twice (consensus.py ~848) -- no change made.

## H5c — oriented-NMS ridge + CF-17 scale check (2×): report-only

Oriented NMS prototype (offline, not wired): 4-sector gradient-
direction local-max on the smoothed luminance_pre map. Synthetic
steps: ridge width >25% max 14→8px (vertical), 18→12px (diagonal);
peak retained 88%/82%. Real frames (single-frame recompute):
lum>0.25 fraction cat3·15 0.088→0.037, cat5·15 0.219→0.080,
white·15 0.155→0.063 -- the same ~0.64× width cut as synthetic.
But isolated 1px ridges are NOT drop-in here: walls are direct
consumers of pooled width (figure exterior-wall cap,
test_periodic_wall_separation hazard: 0.85 suppression flooded
figure growth via MULTI wall loss, IoU 0.542→0.340), and texture
evidence is level-based. NMS would need its own typed map +
consumer migration -- deferred as its own programme step; ridge
geometry itself is sound and quantified.

CF-17 scale check (2× synthesis, same scene re-rendered at
128×256 and 64×128 equiv): fractions do NOT track -- lum>0.25
0.1575→0.5488, pre>0.25 0.0560→0.2896, tex>0.35 0.1450→0.0830.
With px-fixed scales (2,4) a 2× render is a different texture
frequency relative to the kernels (wider stripe bands → broader
above-threshold lum response, narrower relative tex response):
that is the documented CF-17 trade, now measured in magnitude.
No schema change; no production change.

Cache: NO; Schema: NO; BASIS_VERSION v7 unchanged.

## H6-1 — SURFACE[30] shade floor recalibrated on the place-q statistic (disk pooling; FIX)

Mismatch: the frame floor pooled the signed shade gradient with a
square box of side round(support_r) (area r²) while place q is
|signed mean| over the support disk (area πr²). Measured on live
builds (exact q replication via _sample_area/_polar_offsets;
white retained t15 build r=11, cat1 builds 0-19 r=30): disk floor
= x1.18 box floor on white (1.343→1.407 enroll; 0.742→0.875
tracked), x0.89 on cat1 (0.566→0.514); frac(q>floor) white
0.75→0.68, cat1 0.21→0.27; cat1 place-population floor agrees
with disk floor to ~2-4% (box side sqrt(pi)r differs from disk by
only ~2% -- area is the whole effect, shape negligible).

Fix (_shade_floor_disk in placemap.py): disk-pooled signed means,
radius round(support_r), mode="nearest"; k=1.25 and med+k*MAD
unchanged (D3c swept k; no blind weakening). New
tests/test_h6_shade_floor.py (4 passed; fails pre-fix cp-toggle):
cancelling texture disk<0.75*box (synthetic 0.58x), sparse smooth
blob disk>1.05*box (1.12x), form pin, constant/blank.
White live cp-toggle capture identical (t15 0.613, t30 0.827 both
-- figure path does not read slot-30 gating). Suites m70_v23/R3/
R4/h6: 26 passed; 1 pre-existing failure
(test_inspect_channels_truth::test_surface_readout_slot_mapping_anchor
-- stale source-string assert, absent at HEAD too, verified).
READOUT_SCALES["SURFACE"][30]=68.789 (fit32 SD under box floor)
NOT refit: no fit protocol/dataset in tree; measured drift
~10-15% recorded as carryover. Cache: NO (readout-side);
Schema: NO; BASIS_VERSION v7 unchanged.

## H6-2/3/5/6 — hygiene report (no code change)

**Item 2 (junction topo=0 sentinel, v2.py:1970-2009):** topo 0 is
overloaded: 2-arm collinear pass-through (skipped via
_is_pass_through, never emitted) AND irregular multi-arm
rejections (n=4 non-opposite-pairs, n>=5 non-star) which fall
through to emission with quantised topo 0.0. Live counts
(junction_family calls during run_capture to t15): white 0
junctions; cat3 6, ALL topo=0 irregular (n_arms 6/9/12/18/21/25,
one each) -- zero clean Corner/T/Y/X/star emissions on cat3.
Consumers see family "Junction" (residual alias), so no
pass-through conflation reaches family-based readouts; only the
raw quantised topo value conflates. A distinct code is NOT
contract-safe here: codes 0-7 are all allocated within the
declared [0,8) JUNCTION topo range (POPULATION_SLOTS), so a new
code needs registry range + quantiser + consumer + refit schema
step. Report-only; carried to H7 Known Carryovers.

**Item 3 (R4 interior corner tail 30.0 stress):** pure-noise
detect() at native 128x256, 192x192, 256x128 (RGB uint8 sigma=8)
and 160x160 gray control, 3 seeds each: 0 detections everywhere
(0/12 trials leak). K*tail=180 vs calibration worst <=99.5x
(1.8x margin at RGB128/gray160); extreme-value growth to 192^2
is log-scale (~3% for Gaussian tails) and empirically still
covered. No change.

**Item 4 (F4-deferred untouched):** no edits to FF-14/19
observation sampling, D5 circular owner_angle (still signed
linear), CO-14 polar host frame (polar.py global centroid
unchanged since R5 b382fe1), or B2 Y-sensitivity (v2.py pi/6
guard). Verified by git log on the touched-file set of H3-H6.

**Item 5 (CO verifications + graph_edges):** graph_edges == 0
re-verified live (H4b white regen stats: 0 at t10/30/50;
structural -- build.py writes no binder edges by design).
CO-14 verified deferred/unchanged (in-code note polar.py:103,
R5). CO-6/7/13/15: no in-tree definition found under those
labels (searched code, contracts, docs/ incl. mechanisms/) --
nothing to verify against; H3-H6 touched no channel-contract
surface beyond the measured items above. Recorded honestly as
unverifiable-in-tree rather than claimed verified.

**Item 6 (bundles):** docs/mechanisms/ bundles still at a3b9a33;
stale relative to H1-H6. Regeneration is out of H6 scope (noted
for H7 carryovers).

Cache: NO; Schema: NO; BASIS_VERSION v7 unchanged.

## I1a — H3b waiver audit: cat1_t0015 leak/strip localisation (report-only)

Method: instrumented fork of figure.py (recording hooks only,
mask bit-identical to prod on all 66 calls) during live captures
cat1/cat3 {15}, white {15,30}. Audit numbers verified against
H7 stats (mask 0.3831, dispute 3475, par_stripped 882,
par_frontier_vetoes 27297, bbox [0,25,127,150]).

**cat1·15** (_par_eroded EMPTY, par_hard=2135, corr=10899):
- leak (mask & enc<0.15) = **515 px** (audit said 398 under the
  older 53-seed replay; live run has 87 seeds post-H3c). 395/515
  at x>95; 489/515 are >10px from any seed (only 7 within 3px);
  median luminance 106 vs mask median 68 (bright exterior).
  par_hard fraction on leak px = **0.00** — the leak is NOT
  parallax-mediated; it is colour/texture growth admissions into
  the bright blanket/floor at right. Exterior, not torso.
- stripped = 882 (filled_pre & ~post-strip). 631 of those are in
  `region` anyway → strip is a no-op for them (mask = region |
  added). Truly removed: 251 px, of which 240 are <=10px from
  seeds (torso-adjacent fill) and 202 have enc>0.85. The strip
  mostly removes torso fill additions that growth (under the
  H3b waiver) had already admitted — the mismatched holes.
- waiver-dependent region px (par_hard & enc>0.85 & ~eroded &
  ~corr, admitted): 478. Disarmed-in-mask par_hard px: 578, of
  which 543 within 10px of seeds, 0 at x>95. The waiver's
  admissions concentrate on the torso — H3b's recovery is real
  and localised; it does not explain the rightward leak.

**cat3·15** (eroded empty, par_hard=567, corr=11397): leak 272
(matches H3d exactly; all >10px from seeds; par_hard frac 0.00).
enc>0.85 × par_hard in final mask = **11 px** (all >10px from
seeds) — the waiver disarms a depth edge on cat3 by only 11px;
cat3's leak is the H3d enclosure-component problem, not the
waiver. Strip total 15px (4 truly removed).

**white·30** (eroded EMPTY too, par_hard=1639, corr=6560): leak
2px. Mask par_hard 263 (226 enc>0.85). Stripped 463, truly
removed 200 — all <=10px from seeds (torso fill). Waiver-strip
would remove 403. white·15: no parallax that frame.

**Root inconsistency (confirmed):** growth inside-definition =
`_par_eroded | enc>0.85` (figure.py:1668) but strip uses
`~_par_eroded | _par_corr` only (1795-1800). On coldstart frames
eroded is empty, so strip removes ALL uncorroborated par_hard
filled px — including 202 enc>0.85 torso px on cat1·15 that
growth deliberately admitted — while `mask = region | added`
unions region back, leaving the strip to fragment only the
fill additions (251 truly-removed torso px).

**I1b fix direction (fixture-gated):** strip uses the SAME
inside-definition as growth (`_par_eroded | enc>0.85`), keeping
par_corr blocking both paths. Predicted: cat1·15 strip 882→403,
mask ~unchanged (478 rescued px already in mask via region;
only seed-connectivity of rescued components can add px);
cat3·15 strip 15→1; white·30 strip 463→403. The 515px cat1
leak is par-independent — deferred to I3 (enclosure barrier).

Cache: NO (report-only); Schema: NO.

## I1b — strip/grow parallax consistency (FIX)

Fix (figure.py strip block): strip now uses the same
inside-definition as growth — `_par_inside_full = _par_eroded |
(enclosure > 0.85)` — so `filled` loses only
`par_hard & (~inside | _par_corr)`. Corroboration still blocks
both paths; the H3b growth waiver is unchanged.

Synthetic fixture tests/test_i1_strip_par_consistency.py (3):
A. leaking enclosure (enc=0.95 everywhere) + uncorroborated par
   ridge, empty eroded: growth crosses (H3b intact) and
   par_stripped_px == 0 post-fix (pre-fix: 288 = ridge px).
B. corroborated ridge: growth blocked (mask right <0.02) both
   pre/post (safety pin).
C. ring + enclosed hole with par band across it: hole-fill
   additions on par px retained post-fix (pre-fix hole-band
   mask 0.0, 538 stripped = interior stripe removed from mask).
Cp-toggle: A+C fail pre-fix, all pass post-fix. H3b fixture
still green; periodic/z7c suites 22 passed with fixture.

Live post-fix (vs I1a pre-fix fork numbers): cat1·15 mask
0.3831 capt 0.420 identical, par_stripped 882→403 (exactly the
predicted waiver-strip count; rescued px were already in mask
via region). cat3·15 mask 0.4383 capt 0.580 identical, strip
15→1. white·15 identical (no parallax); white·30 mask 0.2686
capt 0.8267 identical (control ±0.02 ✓), strip 463→403.
The 515px cat1 exterior leak is par-independent (I1a) — I3.

Cache: YES (figure masks/diag shift on hole-fill frames);
Schema: NO; BASIS_VERSION v7 unchanged.

## I2a/I2b — full-vs-z4 border_own inversions + cat1_t0026 dead BOUNDARY[28] (report-only: stale by design, no frame bug)

Method: per-build capture (anchors, frame_angle, BOUNDARY mats,
graph-sig census via _graph_flags wrapper) across enroll +
tracked builds + full builds, tags white/cat1/cat5.

**border_own mechanism (code-verified):** BOUNDARY[26] is the
strength-weighted MEAN of decoded signed ownership scalars
(_graph_flags: decoded `(q[1]+0.5)/8*2-1` from stored quantized
bins — a frame-free entity-vs-neighbour scalar, NOT a bearing in
the place frame). tracked_view_input propagates sidecar
POSITIONS (nearest-anchor displacement, zero-Gabor refresh) but
signatures stay enrollment-frozen by design. Census confirms:
border_ownership sig counts enroll→z4 identical (white 190,
cat1 82, cat5 94).

**Matched-place results** (both |bo|>0.2; nearest anchor ≤10px):
- z4 vs enrollment sign agreement: white·15 0.91 (35), white·30
  0.98 (44), cat1·15 0.97 (39), cat1·26 **1.00** (28), cat5·15
  0.97 (37). NOT verbatim values (0.00–0.18 exact) — bo is a mean
  over the nearby sidecar set, and neighborhoods change as
  positions propagate (|Δbo| med 0.03–0.17). Stale scalars, fresh
  neighborhoods.
- z4 vs full sign agreement: white·15 0.57, white·30 0.50,
  cat1·15 0.88, cat1·26 **0.05**, cat5·15 0.31. Enrollment bo
  distributions (white 9+/49−, cat1 46+/3−, cat5 16+/43−) match
  their z4 descendants; full builds at t15/t26/t30 measure
  CURRENT ownership, which genuinely reversed where the subject
  turned (cat1·26: full 7+/35− vs enrollment-preserved z4 50+/0−).
- φ drift enroll→z4 medians 0.07–0.28 rad, and the decode is
  frame-free regardless — **no phi/rotation bug**.

**cat1_t0026 dead BOUNDARY[28] (= t_junction fraction):**
enrollment graph carries exactly ONE t_junction_position (cat1;
white also 1, cat5 5). [28]nz tracked builds 1–17: 5–7 places
(the one contact inside several disks). At tracked:18 the
single position's _shift returns None (beyond the 1-support-
radius borrow cap from updated anchors + ego transform
unavailable/out-of-frame → stale by design) and is DROPPED from
graph.t_junction_positions; [28]nz = 0 from build 18 onward
(t26 z4 dead slot explained). vertex_junction_positions stay
alive (21–28). Not R5 (border_own abstention guard) nor D1
(topo-7 tier) — plain stale-drop of a singleton sidecar list.
Anchor treatment differs (absent anchors keep old position;
sidecars drop) — designed in _shift, but the readout consequence
is a false measured 0.0 rather than abstention.

**Verdict (I2b):** strictly stale enrollment signatures by
design for [26]; [28] death = designed stale-drop with an
abstention-shaped hole. No code fix taken in I2 (changing
propagation or validity semantics here is a contract-adjacent
step needing its own programme item). **Flagged follow-ups:**
(1) z4 BOUNDARY[26] should carry staleness (enrollment age /
sig-refresh validity) instead of reading as current ownership —
consumers comparing z4 vs graph/full will keep seeing inversions
whenever the subject's ownership flips post-enrollment;
(2) BOUNDARY[28] (and sibling flag slots) should abstain
(valid=False) when the tracked graph's sidecar population for
that kind is empty-by-drop rather than measured-absent;
(3) anchor-vs-sidecar stale treatment asymmetry (keep vs drop)
deserves one consistent rule.

Cache: NO (report-only); Schema: NO.

## I3 -- enclosure barrier programme (report-only; no variant adopted)

Context. The screened-Poisson enclosure capillary (enclosure.py
_diffuse_enclosure, kappa=60) is fed barrier=max(e_lum,
normalised chroma, texture ridge) with globally normalised
sources (interior_field._normalise_magnitude: median+2*1.4826*MAD
floor).  Hypothesis: strong background texture (cat3 rug/blinds,
cat5 floor) sets the floor/scale so the subject's soft outline
lands near-zero in every source, leaking enclosure; candidates
were tested offline by replaying bit-identical captured
production build_figure args (white t15/t30, cat1 t15, cat3
t15/t25, cat5 t15 pre-cap) with substituted enclosure fields.
Harness validation: production replay reproduces recorded masks
exactly and enclosure maxdiff 0.00e+00 on all six frames.

Anatomy (enc>0.85 component boundary band px): cat1*15 58% of
boundary px have barrier<0.3 (e_lum med ~0); cat3*15/25 39%
(e_lum med 0.258/0.199); cat5*15 62% (e_lum med ~0); white*15/30
only 5-6% (e_lum med 0.815/0.827).  Boundary causes dominated by
MULTI(5) everywhere (158-251 px).  Leakage measured as
mask & own-enc<0.15: V0 production 515/272/610/2308/0/2 px
(cat1*15, cat3*15, cat3*25, cat5*15, white*15, white*30).

Variants replayed (frac / leak / seed-component vs V0):
V4 no-ridge -- mixed, cat5 leak worsens (2896), rejected.
V2 global-p50 normaliser and V1 local-p90 -- mild leak reduction
but uniform enclosure inflation (seedcomp up everywhere, cat5
frac 0.554->0.575 worse flood), rejected.
V8 sqrt / V9 pow0.35 -- same inflation pattern, rejected.
V3 typed cause weighting (MULTI 1.0 / COLOUR 0.85 / LUM 0.25 /
TEXTURE 0.15 / MOTION 0.5) -- catastrophic: cat3*15 seed
component 9526->44 px, cat5 still floods.  Rejected.
V6 oriented closing 9 / V7 closing 15 -- leaks nearly vanish
(cat3*15 272->27, cat5*15 2308->1341) but enc>0.85 components
massively over-expand (seedcomp cat3*15 9526->16446/19147, cat5
frac ->0.68/0.71); V10 bridge-only closing same over-expansion,
rejected as overclosure.
V11 strength-typed barrier (max with normalised consensus
strength on MULTI/COLOUR px) -- inflation everywhere incl. cat5
frac 0.612, rejected.

Root finding: gap px are near-zero in EVERY existing source
(lum gradmag below the texture-set MAD floor, chroma likewise,
ridge absent at soft outlines), so no rescale, reweighting or
morphological completion of the same fields separates cat3 or
defloods cat5.  The synthetic fixture (tests/
test_i3_enclosure_barrier.py) reproduces the class: clean
control encloses (enc@center 0.991, comp 3791 vs disk 3625);
striped bg + textured annulus closed encloses (0.970, 4297);
smooth-ramp gap arc degrades (0.860, comp 2862) with gap-sector
median barrier >=0.2 below closed annulus; on the same scenes
typed weighting destroys the gap enclosure (comp->0) and closing
9 over-expands (+43% comp on the CLOSED case) -- mirroring
production exactly.

**Verdict (I3):** report-only, no production change.  The 0.45
capture cap and all thresholds untouched (Cache: NO, Schema:
NO).  **Flagged follow-ups:** (1) a genuinely new barrier source
(subject-side evidence independent of the texture-set
normalisation -- e.g. orientation-coherent edge energy or
consensus-source agreement counted BEFORE global normalisation)
is the only identified direction; it needs its own fixture-first
programme item, not a reweighting; (2) cat5 coldstart flood is a
barrier-coverage failure (rug cells self-seal), not a threshold
failure -- do not chase via cap/gate tuning; (3) any future
barrier candidate must pass the new fixture's clean/striped/gap
cases AND show no enc>0.85 component growth on closed controls
(the closing failure mode).

## I4 -- provisional-seed starvation re-eval: dedup fix, dominance untouched

Context. Two named cases: cat3_t0015 (starve rescue) and
cat5_t0051 (insufficient_seeds).  Probed live (wrapped
provisional_seed_points + build_figure over full captures):

cat3*15 is NOT starving under current code: capture frac 0.4383,
seed_info n_cand 150 / survivors 51 / one cluster kept 51.  The
H3c uncapped minority trigger + Phase 3.2(c) starve rescue are
active (fg_fin 0-4 on the rescue calls, 150 pts returned), but
the returned set carried 36-40 duplicate points (cat5 rescue
calls 23-50): cat3*15 kept 51 seed points of which only 21 are
unique; cat5*15 kept 96 / 73 unique.  Duplicates originate in
bg_tracks rows themselves (duplicated (prev,curr) pairs) and
survive the seed filter, inflating cluster sizes in the
cold-start dominance test without adding geometry.  Same wart in
the H3c trigger: _n_strong counted raw _cv[_fin] rows
(provisional_seeds.py:185-191) vs the dedup count at 1.44-1.65x
(cat5: 1158 raw vs 807 unique; 1257 vs 843).

cat5*51 abstention is NOT provisional starvation (provisional
supply 88-240 pts/frame throughout): seeds came from the tracked
bank (provisional_seeds=0), 49 candidates -> 14 survivors in
clusters [6,4,3,1]; top share 6/14=0.43 <= dominance_min 0.5 ->
no_dominant_cluster -> insufficient_seeds.  The split is
genuinely ambiguous (no equal-top tie either); neighbouring
frames recover immediately ([15,9,2] ok at 0.58 share).  No
evidence justifies relaxing dominance_min for one frame: rule
left untouched.

Fix ([I4] in provisional_seeds.py): (1) _n_strong counts UNIQUE
enclosure-strong points; (2) provisional_seed_points returns an
order-preserving deduplicated set (round-6 keys, same as the
Commit-A union dedup).  Fixture tests/test_i4_provisional_dedup.py
(2 passed; both failed pre-fix): fallback return has no
duplicates; minority trigger uses the unique count (4 motion pts
vs 9 unique / 34 raw strong -> no union).

A/B validation (full captures post-fix vs pre-fix pickles, all
four tags): masks BIT-IDENTICAL on all six frames (cat1*15
0.3831, cat3*15 0.4383, cat3*25 0.4108, cat5*15 0.5536 single
cluster -- no fragmentation, white*15 0.1842, white*30 0.2686 --
white within +-0.02 trivially, delta 0).  Only seed_info counts
change to honest unique counts (cat3*15 cand 150->111, surv
51->21, clusters [51]->[21]; cat5*15 cand 150->100, surv
96->73; cat5*51 unchanged [6,4,3,1] abstain).  Adjacent suites:
test_h3c_provisional_coverage + test_phaseB_tracked_view + new
fixture = 12 passed.

**Verdict (I4):** dedup adopted; cluster dominance unchanged.
**Flagged follow-ups:** (1) cat5*51-class split-survivor
abstentions ([6,4,3,1] of 14) recur on this clip -- resolving
them needs evidence beyond share (e.g. which cluster coincides
with the warped belief/temporal neighbour), a fixture-first
separate item; do not lower dominance_min globally.  (2)
bg_tracks row duplication itself (why (prev,curr) pairs repeat)
is upstream of this fix and uninvestigated here.

Cache: YES (seed_info counts in persisted capture records shift
to unique counts; all masks bit-identical).  Schema: NO.

## I5 -- CO carryovers verified live (report-only; no refactor)

Each item re-read at HEAD abf2556.  Locations are exact; statuses
are live observations, not backlog text.  Nothing below was
refactored: every candidate change touches LLR/scale contracts.

CO-6 |tanh| compression -- DOCUMENTED, retained by design.
ownership.py:92/:114-115 docstrings state tanh is kept for the
legacy graded value and is NOT a confidence (Session F: p10 0.20,
p50 0.214, max 0.347 over 552 detections); combine squashes at
ownership.py:177 `max(-1, min(1, tanh(total)))`.  fragment_
ownership.py:775 carries the RAW log-odds alongside `signed`
(same _consensus smoothing, lo_final) and the calibrated
probability is fitted on the raw sum.  Residual risk is only for
legacy `signed` readers; changing the squash is LLR-breaking.

CO-7 sf_idx scale choice -- RESOLVED in production path.
Source fixed by [D2/CO-R3]: contour_field.py:1472-1484 chooses
scale by normalised-energy argmax (sf_idx stored :1569), not raw
integration (was coarsest-everywhere, 95/95 measured).  The
orientation read in chain_formation.py:1122-1140 uses the field's
median-wavelength channel when `sfs` is passed; the sole
production caller (fixed_features/chain_lens.py:263-266) passes
sfs.  Residual: legacy own-sf_idx fallback when sfs omitted --
no production caller omits it.

CO-13 angular-ring ordering -- IMPLEMENTED + GUARDED.
chain_polylines.py:489 _angular_ring_order orders star-shaped
rings by centroid angle, accepted only under distinct-points /
simple-polygon / positive-area / total-turning +-2pi checks
(no distance threshold introduced); wired as the fallback at
chain_polylines.py:428, :440, :445.  Recorded closed.

CO-14 polar host frame -- OPEN, deferred by design.
polar.py:100-104 [R5/CO-14] records the gate decision landed
and the remaining item -- the GLOBAL (cx, cy, R) polar host
frame (centroid + R90 at polar.py:106-108), where a distant
object shifts host polar bins -- explicitly DEFERRED to F4,
unchanged.  Not silently refactored here.

CO-15 phase span -- CONSISTENT/documented.
contour_peak.py:147-149 _phase_center maps [-pi, pi] -> [0, 4];
POPULATION_AXES['CONTOUR_PEAK'] at contracts/registries.py:185
gives slot 4 (phase) range 2.0 = cycle/2 with cycle 4 == emitter
phase_bin count (theta slot 0 likewise 6.0/cycle 12), as
documented at registries.py:180-184.  The wrap fires; no span
mismatch live.

topo codes -- ALLOCATED, no spare.  contracts/registries.py:1743
rel_topo slot (0.0, 8.0, 8 bins): codes 0-7 all allocated, so a
distinct topo=0/none sentinel needs a contract change (H6:
not contract-safe).  Recorded, untouched.

READOUT_SCALES["SURFACE"][30] -- DRIFT RECORDED, not refit.
Stored 68.78948212962425 (contracts/contracts.py:165; asserted
in tests/test_m70_v23_synthetic.py:92).  placemap.py:454-458:
fit32 SD under the pre-H6 box floor; H6 disk pooling shifted
the measured floor (x1.18 white / x0.89 cat1) for a ~10-15%
scale drift.  No fit protocol/dataset exists in tree to refit
honestly, and refitting shifts LLR scales -- deferred as
carryover, exactly as H6 left it.  Re-verified value identical
at I5.

**Verdict (I5):** verification only.  Closed: CO-7 (production
path), CO-13, CO-15.  Documented-design: CO-6.  Open/deferred:
CO-14 (F4), topo sentinel (contract), SURFACE[30] refit (no
protocol).  Each now carries an exact file:line in this DELTA.

Cache: NO (report-only).  Schema: NO.

## I6 -- hygiene: bundles regenerated, t=0 supplement stats, stale strings

Bundles (I6a, 6879649).  docs/mechanisms CONTEXT_BUNDLEs were
stale since a3b9a33 (66 stale files at I6 start; the pre-existing
test_wiring_contracts::test_bundle_check_exits_zero failure).
Regenerated with scripts/build_wiring_bundles.py at e38c071:
70 files changed (+8558/-8143), 2 new shards (01_fixed_features
part13, 05_figure part3).  --check exits 0 ("all bundles fresh";
HEAD stamp normalised in check, so regen is commit-stable) and
test_wiring_contracts now passes 6/6 -- that pre-existing
failure is cured, not still open.

t=0 supplement stats (fresh full-builds IC.full_build(frames[0])
+ closed-loop run_capture t=0; 150 places/tag full-build):
  tag    BOUNDARY[28]nz  SURFACE[30] med/pct0/sd    channels
  cat1   10/150          0 / 0.753 / 25.91          B/C/SU/ST
  cat3   22/150          0 / 0.740 / 19.09          B/C/SU/ST
  cat5   33/150          0 / 0.753 / 26.86          B/C/SU/ST
  white  8/150           0 / 0.647 / 25.69          B/C/SU/ST
Closed-loop t=0 is BLANK for white (kind_counts {}, figure
abstains empty_candidates, verdict bad_snapshot, no pm attached)
-- enrollment frame precedes the first tracked build; the fresh
full-build at the same frame is populated (above).  No separate
CurveComplex readout channel exists at t=0 (geoms/mats carry
BOUNDARY/COLOUR/STRUCTURE/SURFACE only; curve slots live inside
BOUNDARY width 58).  BOUNDARY[28] nz at enrollment (8-33) is the
I2 singleton-T-sidecar population before stale-drop.  Live
SURFACE[30] frame SDs (19-27) sit well under the stored
READOUT_SCALES scale 68.789 -- consistent with the recorded
~10-15% drift being basis-dependent; no refit taken (I5).

Stale-string tests (the 2 pre-existing failures, both isolated +
trivial -- fixed): test_surface_readout_slot_mapping_anchor
expected the pre-H6 slot-30 assignment; production now reads
`surface[n24 + 6] = (max(0.0, q - _shade_floor_eff) * _pm_scale`
(placemap_readouts.py:1130) -- expected string updated.
test_panel_surface_labels_follow_surface_lum_only_mode expected
the pre-Commit-C/F11 "[26] tensor trace (lum-only)" label;
[26] is mean activity on both paths now and only [27] is
mode-conditional (inspect_channels.py panel_surface) -- asserts
updated to current labels.  Both files pass (9 passed combined).
No production code touched by either fix.

Cache: NO for t=0 stats/tests (docs + test strings only; bundle
regen is docs).  Schema: NO.

## I7 -- final: suites + single-SHA render postI (5ee5776)

Suites (curated H+I set at 5ee5776, see postI DELTA for the list):
113 passed, 3 failed -- all pre-existing m36 trio, verified
failing identically with 5f01590 production files (cp-toggle).
Render: one inspect_channels invocation at 5ee5776 into
docs/verification/xray_channels_postI/ -- 68 files, meta.git_sha
5ee5776, targets cat1[15,26] cat3[15,25] cat5[15,51] white[15,30],
dead_slots identical to H7 (cat1_t0026 z4 BOUNDARY[28] only).
Before(5f01590)->after(5ee5776): masks identical at 4dp on all
frames; movements are I1b strip counts (cat3*15 strip 15->1,
white*30 463->403, cat1*15 882->403; filled +3px cat3*15) and I4
unique seed counts (cat3*15 51->21, cat5*15 96->73).  White
delta 0.0000 both frames.  Full tables + Known Carryovers with
exact file:line in docs/verification/xray_channels_postI/DELTA.md.

I programme complete.  Next: Learned Atoms master prompt,
Stages 0->4, one atomic commit per stage.

Cache: NO (render + docs; I1b/I4 cache declarations stand in
their sections).  Schema: NO.
