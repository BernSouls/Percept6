# Build Z9.5 findings — checkpoint 4: suite gate, regression fixes, re-score

Z9.5 audited the Z8d/Z9 codebase (checkpoints 1–3: F1–F23 fixes,
commits `70b1f08`, `91364d4`, `1ca176f`).  Checkpoint 4 closes the
build: full-suite gate, fixes for the two split-path regressions
the suite surfaced, and a re-score of the Z9 measurement harness
under corrected Z9.5 semantics (same corrected GT masks, same
risk-coverage protocol, unprompted/prompted rows never mixed).
All scores below are direct production masks vs
`docs/verification/iou_masks/` (abstain = honest 0, flagged by
status), all_frames and popped_only never mixed.

## Checkpoint 4 scope

- Full test suite at Z9.5 HEAD (minus `tests/test_build_r.py`,
  the 13-minute end-to-end file, run separately).
- Bisect + fix every CP1–CP3-caused failure the suite surfaces.
- Re-run the Z9 harness end-to-end: unprompted traces, prompted
  enrollment traces (GT fg_mask until slot-0 freeze, cap 60f —
  oracle upper bound, separate rows), and a border-witness
  ablation (border appearance modes monkeypatched OFF) to
  re-check the Z9 Part 1 L4 border-witness read under Z9.5
  semantics.
- Scoreboard: `scoreboard.json` + `stats.json` here, assembled by
  `scripts/make_z95_scoreboard.py` from
  `/tmp/z95_traces/iou_<regime>_<tag>.json` (eval_figure_iou.py
  --fig-iou with the CP3 F16 parity fixes in force).

## Full-suite gate

First CP4 run (HEAD `1ca176f`, `tests/` minus build_r, `-n 2`):
**989 passed, 2 failed, 1 skipped, 4 xfailed**.  Both failures
were hinge-split regressions, bisected with temp worktrees:

- `tests/test_closed_loop_z3.py::test_split_2d_registers_parts_and_stage3`
  — passed at Z9 `65c568c` and CP1 `70b1f08`, failed at CP2
  `91364d4` (2D rigidity path).
- `tests/test_build_v.py::test_articulated_hinge_stage3_end_to_end`
  — passed at Z9, failed at CP1 (Stage-2 3D path never reaches
  a split; `rigidity_2d_test` is not even on this path).

`tests/test_build_r.py` separately: 3 failed at CP4 start
(4 passed) vs 2 failed at Z9 — the same hinge regression plus
two pre-existing failures (below).

## Regression fix 1 — F15 fractional trim → winsorize (CP2)

CP2's F15 bounded the affine-cost chi-square by summing only
the best 90% of squared residuals with dof `2*ceil(0.9n)-6`.
That statistic is miscalibrated (a trimmed sum is not
chi2(2k−6) distributed; under H0 its mean sits well below
2k−6) and, worse, a hinge's misfit concentrates in the
extreme-track residuals — exactly the trimmed tail.  Measured
on the z3 hinge (ref bent(0), cur bent(2)): untrimmed cost
105.6/dof 54 → p=3.4e-5; trimmed 55.6/dof 48 → p=0.21 (rigid).
Split slipped t=4 → t=5.

Fix (`p6ext/rigidity.py::_affine_cost`): winsorize each
squared standardized residual at 25 (5σ) and keep dof 2n−6
(returning n as n_keep preserves call-site contracts).  One
gross outlier contributes ≤25 instead of unbounded r²;
genuine distributed misfit (r² ≲ 20) is untouched; under H0
P(r²>25)≈4e-6 so calibration is preserved.  CP2's
outlier-robustness test passes unchanged (renamed
`test_f15_outliers_do_not_flip_verdict`); new pin:
`test_f15_winsorize_preserves_hinge_power` (bent(2) reads
non_rigid, bent(1) rigid) in `tests/test_z95_checkpoint4.py`.

## Regression fix 2 — Stage-2 founding cohort + sigma recalibration (CP1)

The 3D Stage-2 split path (`_stage2_test_part` → `rigidity_test`
→ `seam_test` → `_hinge_confirm` → `_stage2_split`) never fired
on either hinge sequence.  Instrumentation (chi2 trajectory
probes) showed three compounding CP1-era effects:

1. **Mixed-epoch canon dilution.**  Canon is frozen per pin at
   enrollment, mapped into the part frame by the rigid camera
   pose of that epoch.  CP1's wider candidate admission
   (records membership 57→109 pins by t=10) plus continuous
   enrollment (~10 pins/frame, all through the hinge motion)
   fills the test cohort with bent-epoch canon: by t=25 only
   41/120 pinned canon predates the hinge.  A single rigid
   pose then fits the chimera far better (median affine
   residual 3.1px vs Z9's 4.6px; whitened chi2 stuck at
   ~1×dof, never persisting non_rigid).
2. **Anchor freshness removed the calibration floor.**  At Z9,
   tracked-view anchors lagged (~3px residual floor ≈ the
   whitener scale), incidentally calibrating the chi2.  CP1
   F1/F2 made anchors track-current (early-frame residuals
   ~0.2px), so whitened chi2 sat at ~0.05×dof on rigid frames
   and genuine deformation had to climb from zero.
3. **σ floor calibrated to the lag era.**  The 2.0px floor in
   `_stage2_test_part` (from Z9-era ~1.6px jitter) plus the
   matching enrollment conventions (cov_ref lateral term and
   scalar-baseline calibration at σ_px=2.0) kept the whitener
   scale ~2.9px while true hinge residuals at 43–50° are
   ~3px median — chi2/dof ≈ 1.3 max, never persisting.

Fixes:
- **Founding-cohort test restriction** (`_founding_cohort` in
  `p6ext/runner.py`, the Stage-2 analogue of F15's common-epoch
  restriction): `_stage2_test_part` now tests only pins
  enrolled at the part's founding frame, window expanded
  chronologically until ≥8 pins.  Enrollment epochs are
  recorded in `_stage2_enroll` (`canon_epoch`, `_founded_at`);
  split children inherit same-epoch canon (Build S transform)
  pinned to the split frame.  Split assignment is unaffected —
  `_stage2_split` re-derives children from the full parent
  canon; the restriction only cleans the test cohort.
- **σ convention 2.0 → 1.0** in the `_stage2_test_part` floor
  and both enrollment conventions it shares with (cov_ref
  lateral term, scalar-baseline formula), so the whitener
  scale matches current anchor statistics (~0.3px early
  jitter, median-residual adaptation retained upward).  1.4px
  was tried first: it calmed the rigid orbit (zero hinge
  seams) but starved the 30-frame build_r hinge gate (0
  splits) — 1.0px restores both hinge gates; its rigid-orbit
  hinge-seam residue is classified below as pre-existing.

Post-fix trajectories: hinge chi2 crosses α at t≈15 (50°
schedule), persists, seam confirms, exactly one split in both
the build_v (36f) and build_r (30f) hinge sequences.

## build_r baseline — two pre-existing failures (not CP regressions)

`tests/test_build_r.py` at Z9 `65c568c`: 2 failed / 5 passed.
At Z9.5 HEAD after the CP4 fixes: identical 2 failures.

- `test_part_hull_mask_lowers_structure_drift`: child reslice
  isolation reads 28/150 places inside hull+2px at BOTH Z9
  and Z9.5 (byte-identical).  The split fires at tracked:25
  in both.  Pre-existing Build S-era reslice weakness
  (its own docstring already records the drift inequality
  not reproducing); out of Z9.5 F1–F23 scope — flagged, not
  papered over.
- `test_rigid_orbit_zero_false_splits`: no split fires at
  either version (`split_log == []`, one part — the hard
  safety property holds); late-orbit frames read non_rigid
  with occasional hinge seam models that `_hinge_confirm`
  rejects.  Identical assertion at Z9.  The 1.4px σ variant
  made this pass but broke the hinge gate (above), so 1.0px
  stands and the residue is documented here.

Everything else in build_r passes at Z9.5, including
`test_hinge_split_clean` (exactly 1 split — the CP1
regression) and `test_drop_part_observable_exactly_once`.

## Re-score under Z9.5 semantics

Same protocol as Z9 (corrected GT masks, abstain = IoU 0 with
status kept, all_frames vs popped_only never mixed; prompted
rows separate).  Z9 reference rows are from
`docs/verification/xray_z9/scoreboard.json`.

| video | regime | Z9.5 all / popOnly / cov / wrong / freeze | Z9 all / popOnly / cov / wrong / freeze |
|---|---|---|---|
| cat1 | unprompted | 0.000 / – / 0.00 / 0 / none | 0.222 / 0.445 / 0.50 / 1 / t44 |
| cat1 | prompted | **0.416 / 0.555 / 0.75 / 0 / t4** | 0.230 / 0.612 / 0.38 / 0 / t4 |
| cat5 | unprompted | 0.051 / 0.203 / 0.25 / 1 / t104 | 0.160 / 0.321 / 0.50 / 1 / t93 |
| cat5 | prompted | 0.155 / 0.310 / 0.50 / 1 / t52 | 0.295 / 0.471 / 0.62 / 0 / t10 |
| cat3 | unprompted | 0.000 / – / 0.00 / 0 / t52* | 0.000 / – / 0.00 / 0 / none |
| cat3 | prompted | 0.291 / 0.582 / 0.50 / 0 / t11 | 0.321 / 0.643 / 0.50 / 0 / t4 |
| white | unprompted | **0.467 / 0.467 / 1.00 / 0 / t15** | 0.369 / 0.369 / 1.00 / 0 / t15 |
| white | prompted | 0.322 / 0.322 / 1.00 / 0 / t3 | 0.418 / 0.418 / 1.00 / 0 / t4 |

*cat3 unprompted banks 1 snapshot at t52 (Z9 never froze) but
both sampled GT rows (t50 pre-freeze, t100) abstain; its t52
freeze anchors are only 0.167 on-GT (sheet in
`freeze_anchors/`).

Reads:

- **Unprompted freeze is rarer and later under CP1 semantics**
  (cat1 never; cat5 t104 with only 2 sampled pops, t236 0.321
  and t239 0.086-wrong; cat3 banks but does not pop at sampled
  rows).  When it does fire, anchors are cleaner than Z9's:
  cat5 freeze anchors 0.774 on-GT (Z9 0.360), white 0.920
  (Z9 0.893).  Honest abstention replaces Z9's forced-split
  freezes whose anchors were mostly wrong (cat1 0.447 on-cat
  at its t44 freeze).
- **Prompted (oracle upper bound)**: cat1 coverage jumps
  (cov 0.75 vs 0.38; all_frames 0.416 vs 0.230) with zero wrong
  masks.  cat5 prompted freeze itself is late (t52 vs Z9 t10)
  and one sampled pop is wrong (t239-class lock is gone but a
  0.086 pop remains; popped_only 0.310 vs 0.471).  cat3
  prompted similar to Z9 (0.291 vs 0.321).  White prompted
  (freeze t3) scores BELOW white unprompted (t15) — n=2 GT
  rows, reported as-is; prompt-earliness is not free.
- Zero crashes in all 12 traces.  Whole-frame baselines
  unchanged (same masks).

## cat1 unprompted abstention (new Z9.5 behavior, honest)

cat1 unprompted under Z9.5: every frame abstains
`insufficient_seeds` (empty_stage `pre_bank`), bank never
accumulates, freeze never fires.  Attribution (instrumented
driver runs, `/tmp/z95_make_traces.py` fgdbg):

- fg supply exists: CP1 `split_bg_fg` classifies 0–177 of
  ~2400 LK tracks as fg per frame (dominant mode usually,
  peak t41 fg=177).  Not fg-split starvation.
- Snapshot↔bank matching is identically zero:
  `survival.matched` = 0 and `static_matched` = 0 on all 59
  frames (Z9: matched>0 on 15 frames, 94 at t48), while
  places exist (150-anchor snapshots, support_radius ≈29px).
- Attention verdicts: 35 recorded, ALL `abstain` (Z9: 14 hold
  / 14 abstain); deferred counts grow (max 4) but the freeze
  streak never exceeds 1 (Z9 reached 3 → freeze t44).

So the break is in the snapshot → verify → bank chain under
CP1 semantics (bounded assignment F1, live tracked graph F2,
unconditional-hold F4, COLOUR-validity richness F11 all touch
it; Z9's unbounded assignment + forced split froze at t44 on
0.447-on-cat anchors).  Isolating the single responsible CP1
change needs dedicated instrumentation of
`MemoryAttention.verify` inputs — flagged as follow-up, not a
CP4 blocker: the behavior is honest abstention (coverage 0,
wrong 0), and the prompted protocol (freeze t4, cov 0.75,
all_frames 0.416) shows the downstream figure machinery is
healthy when the bank is seeded.

## Border-witness ablation (unprompted, witness OFF vs ON)

| video | Z9.5 border ON (production) | Z9.5 border OFF | Z9 Part 1 L4 witness read |
|---|---|---|---|
| cat1 | 0.000 (never pops) | 0.000 (never pops) | makes cat1 +0.19 (at Z8d-era code) |
| cat5 | 0.051 / wrong 1 | **0.126 / wrong 0** | cat5 −0.04…−0.06 (hurts) |
| cat3 | 0.000 | 0.000 | hurts (−0.08 at Z8d era) |
| white | 0.467 | 0.317 | neutral (Z8d era) |

cat5 reproduces the Z9 direction with larger magnitude:
border witness ON costs cat5 coverage and admits the one
wrong pop; OFF is strictly better there.  White flips the Z9
"neutral" read (ON better), but white has n=2 GT rows — treat
as noise-level.  cat1/cat3 are moot unprompted (no pops
either way at sampled rows).  Net: the witness remains a
cat1-helpful / cat5-harmful tradeoff (Z9's conclusion stands);
no production change made in CP4 — the ablation is reported,
not adopted, per measurement discipline.

## Verdict

Z9.5 closes green.  The CP4 suite gate surfaced exactly two
CP-caused regressions (CP2's F15 trim calibration; CP1's
Stage-2 cohort/sigma dilution), both fixed at root cause
with the intended robustness preserved (winsorized affine
cost; founding-cohort Stage-2 test with honest σ).  Final
suite: 996 passed / 1 skipped / 4 xfailed; build_r back to
its Z9 baseline (2 pre-existing failures, byte-identical
assertions, documented above — not CP4 regressions and not
hidden).

Measurement verdict carries over from Z9 with one sharpening:
the prompted protocol still works as an oracle upper bound
(cat1 prompted cov 0.75 / all_frames 0.416 is the best cat1
row ever recorded), while the unprompted bottleneck moved —
it is now bank accumulation itself (verify never holds on
cat1; cat5 banks late and pops sparsely), upstream of the
seed-quality bottleneck Z9 identified.  When unprompted
freeze does fire its anchors are cleaner than Z9's (cat5
0.774, white 0.920 on-GT).  Do not build the `pm.places`
voter yet (Z9 verdict stands); next lever is the
snapshot→verify→bank chain on cat1/cat5, instrumented
directly.  The border witness stays as-is (cat1-helpful /
cat5-harmful tradeoff re-confirmed).

## Verification (final)

- Full suite (`tests/` minus build_r, `-n 2`): **996 passed,
  1 skipped, 4 xfailed** (first CP4 run was 989 passed /
  2 failed — the two hinge regressions fixed above; +5 new
  CP4 pins in `tests/test_z95_checkpoint4.py`).
- `tests/test_build_r.py`: 5 passed, 2 failed — both failures
  pre-existing at Z9 with identical assertions (hull
  isolation 28/150; rigid-orbit hinge-seam residue with zero
  splits).  CP1's hinge regression (`test_hinge_split_clean`)
  fixed.
- Z9.5 checkpoint suites CP1–CP4 all pass; CP2's F15 test
  renamed/updated to the winsorize contract.
- Traces: 12 runs (4 videos × unprompted/prompted/borderOFF),
  0 crashes; `scoreboard.json` + `stats.json` assembled by
  `scripts/make_z95_scoreboard.py`; freeze-anchor sheets
  (8) and per-row key sheets (40) in `freeze_anchors/` and
  `key_sheets/`.

## Stage 7 addendum (regen at current HEAD, commits 7a971dd..)

Traces regenerated end-to-end (make_traces_z95, 12 runs, 0 crashes)
and re-scored (eval_figure_iou --fig-iou vs iou_masks, corrected
source-index GT). `scoreboard.json`/`stats.json` now reflect the
post-Stages-1-4 figure (connected par-strip/wall, valid-only
pooling, smooth chroma floor, unique-count provisional trigger,
connected deep exemption). The checkpoint-4 tables above are
historical. New unprompted cells (all_frames IoU, old -> new):
cat1 0.712->0.638 (cov 1.00), cat3 0.225->0.558 (cov 0.50->1.00),
cat5 0.015->0.326 (cov 0.125->0.62), white 0.667->0.531 (cov 1.00);
prompted: cat1 0.508->0.608, cat3 0.000->0.531, cat5 0.000->0.356,
white 0.650->0.583. The borderOFF stage was absent from the old
board; it is now present (cat1 0.641, cat3 0.558, cat5 0.264,
white 0.541). Zero wrong masks (IoU<0.10) in every cell.
Generator fix: make_z95_scoreboard.py now puts the repo root on
sys.path -- without it, trace-pkl unpickling failed silently
(freeze_frame=None everywhere, empty stats.json). key_sheets/
and freeze_anchors/ were NOT regenerated (no committed generator
for them); they predate this regen.

## Stage F addendum (regen at HEAD 385d18c tree, Stages A–E)

Traces regenerated end-to-end (make_traces_z95, 12 runs, 0
crashes) and re-scored; `scoreboard.json`/`stats.json` now
reflect Stages A–E (M1–M7, DS50, D1–D3 exports default-off,
E documentation). Stride-1 harness. Old (5f26031) -> new:

| cell | all-frames | popped-only | coverage | wrong |
|---|---|---|---|---|
| cat1 unprompted | 0.638 -> 0.6522 | same | 1.00 -> 1.00 | 0 |
| cat1 prompted | 0.6082 -> 0.5405 | 0.6951 -> 0.7207 | 0.875 -> 0.75 | 0 |
| cat1 borderOFF | 0.641 -> 0.6606 | same | 1.00 -> 1.00 | 0 |
| cat3 unprompted | 0.5582 -> 0.5729 | same | 1.00 -> 1.00 | 0 |
| cat3 prompted | 0.5314 -> 0.5494 | same | 1.00 -> 1.00 | 0 |
| cat3 borderOFF | 0.5582 -> 0.5729 | same | 1.00 -> 1.00 | 0 |
| cat5 unprompted | 0.3259 -> 0.2908 | 0.5215 -> 0.4653 | 0.625 -> 0.625 | 0 |
| cat5 prompted | 0.3556 -> 0.3184 | 0.4741 -> 0.4246 | 0.75 -> 0.75 | 0 |
| cat5 borderOFF | 0.2635 -> 0.2648 | 0.5271 -> 0.5296 | 0.50 -> 0.50 | 0 |
| white unprompted | 0.5307 -> 0.5186 | same | 1.00 -> 1.00 | 0 |
| white prompted | 0.5835 -> 0.5688 | same | 1.00 -> 1.00 | 0 |
| white borderOFF | 0.541 -> 0.5295 | same | 1.00 -> 1.00 | 0 |

Stage C rollback gate (DS50): cat5 popped-only regressed on
unp/pro with coverage unchanged, so attribution was probed —
cat5 unprompted replayed with INTERIOR_DS_PCTILE=75 (stride-1):
popped-only 0.4604 (t150 0.4257, t180 0.5084, t236 0.4261,
t239 0.4133, t244 0.5287; same 5/8 coverage/abstains) vs DS50
0.4653. DS75 does not restore cat5 (DS50 marginally ahead,
per-frame deltas mixed-sign), and white's DS50 enclosure mass
was exactly 0 in the Stage C ablation — so the deltas vs the
5f26031 board are Stage-B-tree effects (M4/M5), not DS50.
**DS50 kept; rollback gate not triggered.** cat1 prompted
coverage 0.875->0.75 (one fewer popped frame of 8) likewise
sits in the same tree delta; popped-only there improved.

`_bilateral_lstd` profile (figure.py:985; called at :1279
size5 and :1484 size9): 96x128 -> 4.1ms/11.1ms per call;
180x320 -> 17.6/50.4ms; 720p -> 527/1579ms. At harness
resolution both calls total ~15ms/build against ~seconds per
frame elsewhere — not the bottleneck. A sliding_window_view
vectorisation measured 2.6-2.9x SLOWER (max diff 1.4e-12,
parity fine but no speedup), so per the optimise-only-on-clear-
speedup rule the tap loop is unchanged.

## Speedup Pass scoreboard (repaired tree, 8136918)

Deferred cat5/cat1/white unp+pro board regenerated after the
Stage 1/2 fixes and the speedup pass; full per-frame deltas vs
20845c1 and 5f26031 in docs/verification/speedup_pass.md.
Headlines: cat5 t236/t239 restored (M2 fix verified on full
trace), cat1 pro t40 flood gone (DS75 revert), cat1 unp best
recorded (0.7162); one new regression flagged — cat5 unp t150
popped → abstain:coldstart_flood (coverage 0.625→0.500,
attribution not bisected). White n=2: t60 stable, t115 down
both modes (no population claim). Wrong-mask 0 everywhere.
10-frame bench: 45.72s → 25.96s cold / 22.77s warm cache.
