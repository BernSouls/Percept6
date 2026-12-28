# Build Z9 findings — foundations before grower changes

Order per brief: Part 0 parity & fixes → Part 1 GT masks & re-score →
Part 2 split_bg_fg → Part 3 memory enrollment & freeze discipline →
Part 4 competing-label grower test. Commanded checkpoint 1 = Part 0 +
Part 1 masks (`5bc49cd`).

## Part 0 — parity & small Z8d fixes (committed)

1. Trace-harness L10 parity: `scripts/make_traces_z8b.py` enabled
   `enable_persist_ego_exclusion` unconditionally while production
   default is off. Now env-gated (`MAKE_TRACES_L10=1`, default off;
   flip set to `False` matches production), labeled `l10_enabled`
   in every trace dict. Consequence: all pre-Z9 trace-based scores
   were measured with L10 ON — see corrected labels below.
2. Stale enc cache: `runner.step_frame` now clears `self._enc_cache`
   at entry, so a caller reusing/mutating the same ndarray buffer
   cannot be served the t-1 enclosure map. Pre-fix repro: mutated
   buffer → `_enclosure_map` calls stayed 1 (stale served);
   post-fix the cache is used exactly once per frame and fresh
   computation happens on fresh `step_frame` calls even with the
   same buffer object. Pinned in `tests/test_z7h_fixes.py`
   (`test_runner_enclosure_exactly_once`, extended).
3. Tautological assertion: `tests/test_z8d_phase3.py` border check
   replaced `assert border == pytest.approx(border, abs=0.15)` with
   `assert abs(border) < 0.15` (empty-border frames).

## Part 1 — corrected GT masks & re-score

All 20 hand masks were replaced. Audit of the old masks (RGB
overlays, every one inspected) found them untrustworthy: cat1
chopped the dorsal crescent and carried mint-towel spikes; cat5
included the perch/post/platform and missed the head and dorsal
back; cat3 t50 sat displaced onto the rug and t100 was a
rectangular rug blob; white included background spikes and cropped
heads. The 6 retraced masks referenced in the brief were not
present as files in the workspace, so all 20 frames were retraced
onto the RGB frames. Polygons are committed in
`scripts/make_iou_masks.py` (`POLYS`, reproducible generator);
masks regenerated under `docs/verification/iou_masks/`; mote
overlays for all 20 in `docs/verification/xray_z9/mask_overlays/`
(each visually gated: outline follows the cat, no perch/post/rug
spikes, no chopped head/ears/tail). cat1 t48 vs t54 verified
distinct on raw frames (mean|diff| 26.9, mask IoU 0.893).

### Re-score vs corrected masks (direct production masks, abstain=0)

Regenerated stage traces were scored with `eval_figure_iou.py
--fig-iou` (`scripts/make_z9_scoreboard.py` →
`scoreboard.json`). Stage snapshots: Z7h `40a0fb8`, Z8a-fixed
`f1f4517`, Z8a.1 `04ba97f`, Z8d `bdd356a` (trace harness = L10 ON,
labeled `Z8d_L10on` per Part 0.1).

cat1 (all_frames): Z7h 0.022, Z8a-fixed 0.026, Z8a.1 0.214,
Z8d_L10on 0.222. popped_only Z8d 0.444 (cov 0.625, wrong 0).

cat5 (all_frames): Z7h 0.347, Z8a-fixed 0.422, Z8a.1 0.387,
Z8d_L10on 0.360. t180 IoU 0.000 (popped, wrong region) in
Z8a.1/Z8d but 0.385 in Z8a-fixed; t51 abstains everywhere
(upstream insufficient_seeds).

### Which Z8d-era conclusions still hold vs changed

- **L4 (border witness): PARTIALLY CHANGED.** On cat1 the dedup
  effect holds strongly (0.026 → 0.214–0.222; early stages still
  blanket-lock at ~0.02–0.07 per-frame). On cat5 the border
  witness now measurably HURTS: Z8a-fixed (no border witness)
  0.422 > Z8a.1 0.387 > Z8d_L10on 0.360, including the t180
  wrong-region lock (0.385 → 0.000). The old-mask "Z8a.1 beats
  Z8d by ~0" and "border is cat-safe everywhere" readings do not
  survive. Border-strip dedup in `figure.py` itself is untouched
  by Z9; the lesson is that the witness changes seed trajectories.
- **L5 / pre-freeze abstention: HOLDS.** t26/t40/t52 (cat1) and
  t51 (cat5) still abstain upstream (`insufficient_seeds`) in
  every stage — pre-freeze zeros are upstream abstentions, not
  grower failures.
- **L10 effect: RE-LABELED, direction holds.** Old traces all ran
  L10=on. With labels corrected, "Z8d" numbers here are
  `Z8d_L10on`; production-default (L10 off) is the Z9 current
  tree (Part 3 re-traces). The old "L10 neutral" verdict was
  measured on wrong GT and is re-checked under prompted runs.
- **Experiment (a) Lab-prototype overlap: PENDING recheck** under
  corrected masks (Part 4). Old-mask reading (single Lab prototype
  cannot carry cat1 identity) is not re-verified yet.
- **Experiment (b) fg-gated anchor precision: PENDING** — re-run
  under corrected masks in Part 3/4.
- **cat5 t180 wrong-region lock & t236 over-growth: HOLD** (t236
  frac 0.40–0.51 vs GT 0.283 in all stages ≥ Z7h).
cat3 (all_frames, n=2): Z7h 0.086, Z8a-fixed 0.086, Z8a.1 0.003,
Z8d_L10on 0.000. The old "cat3 wrong-region lock" reading changes:
with correct GT, Z7h/Z8a-fixed t50 overlaps the cat at IoU 0.172
but over-grows (frac 0.632 vs GT 0.235); border-witness stages
shrink to a tiny wrong patch (frac ~0.05, IoU ~0.000–0.007).
t100 abstains upstream in every stage.

white (all_frames, n=2): Z7h 0.437, Z8a-fixed 0.429, Z8a.1 0.388,
Z8d_L10on 0.437 (old Z8d 0.412). Regions are under-grown
(frac 0.13–0.23 vs GT 0.39–0.42) but on-cat in all stages;
conclusion HOLDS.

Border-witness net verdict under corrected GT: strongly positive
on cat1 (+0.19 vs Z8a-fixed), negative on cat5 (−0.04 to −0.06)
and cat3 (−0.08), ~neutral on white. Any future border change
must be gated on cat1+cat5 jointly, not cat1 alone.


_Part 2–4 sections appended as they land._

## Part 2 — split_bg_fg hypothesis compare + diagnostics

`split_bg_fg` moved from `scripts/pc_eval_video.py` to
`p6ext/fg_split.py` (thin re-export kept; existing harness tests
in `tests/test_build_t.py` / `tests/test_build_u.py` pass
unchanged). Root cause at the old `:295-313`: with border texture
info supplied, >=12 tracks at disp<=0.35px across >=4 cells
returned the strict zero-motion set IMMEDIATELY — dominant-motion
RANSAC never ran. On pan frames a few slow points (cat fur,
near-axis drift) satisfied the strict test, so `fg=~bg` labelled
the moving towel/blanket (1,500+ points) foreground.

New logic: H0 "camera still" (strict <=0.35px when border info
supplied, else legacy <=bg_disp_px) vs H1 "camera moved"
(deterministic RANSAC similarity, inlier <=2px) compete over aged
tracks. Winner must explain a majority of aged tracks and clearly
out-explain the loser; a near-identity H1 transform keeps the
legacy H0 mode. Neither majority / ambiguous split -> ABSTAIN
(all tracks labelled bg, fg empty, mode `abstain_ambiguous` /
`abstain_unobservable`) instead of guessing. The [Build U]
featureless-border turntable guard is preserved verbatim:
`border_textured=False` refuses H1 promotion outright.

Live probe (new split, all 4 videos, split-mode counts):
- cat1: dominant 49/58, abstain_ambiguous 8, static_sparse 1.
  fg points when present are 95–100% on-cat (t40: 61 pts, 95%
  on-cat; t54: 8 pts, 100%); 35/58 frames fg is honestly empty
  (one similarity explains all tracks within 2px). The towel is
  NEVER the main foreground again. Done gate met.
- cat5: dominant 194/244, static_strict_featureless 36,
  static_strict 12, abstain_ambiguous 2. fg small (median 10);
  on-cat fraction at GT frames is poor where fg exists
  (t180 0.21, t210 0.00, n=4–28 pts) — residual noise, honestly
  near-empty signal rather than a wrong-region flood.
- cat3: static_strict_featureless 51, static_strict 32,
  dominant 17; fg median 1006 (featureless border -> strict
  witnesses only -> fg = almost everything).
- white: static_strict 116/120 — camera still, near-identity
  path keeps legacy witnesses; behaviour unchanged.

Diagnostics:
(a) cat5 slot-0 freeze anchors. Old-split freeze was t63. Under
the new split the unprompted freeze lands at t93; its 150 anchors
are only 36% on-cat (vs t100 GT) — the gated region (belief of
~7 fg points, aperture floored at 0.55x legacy extent, coast
history) still covers mostly perch. Belief was active t91–93, so
an active-belief witness alone does not fix cat5 anchor
placement; reported as residue, Part 3 prompted overlays are the
gated deliverable. (Freeze t93 streak was fully belief-active;
see Part 3.)
(b) cat3 fg_empty. Old-split regime: slot 0 froze at t20, but at
t100 the figure abstained (`insufficient_seeds` after a
`borderline_band` attention abstention, median 0.66) with an
empty mask — scored IoU 0. New-split regime: fg is ~everything
(featureless-border strict refusal, median 1006 pts), belief
active only 9/101 frames, coast-gated builds 98/101, warm-up
streak never completes -> slot 0 honestly never freezes ->
downstream seeds absent at t100 as well. Both regimes fail cat3
differently; neither failure is hidden.

Unit pins (`tests/test_z9_phase2.py`): shaken camera with only
12 still points -> dominant wins, blanket = bg; featureless
turntable refusal preserved; 50/50 ambiguous split abstains with
empty fg; still camera keeps strict witnesses; re-export identity.

## Part 3 — memory enrollment & freeze discipline

### The fg_mask trap (fixed)

`_z4_motion_gate` returned `(None, caller_fg_mask, False)`
whenever a caller mask was present. Call sites derived
`_ungated_new = region is None`, so prompted builds counted as
ungated (`_z5_pm_gated=False`), which (a) reset the freeze
warm-up streak via `note_ungated_frame` and (b) blocked
`freeze_anchor` entirely — a prompted enrollment could NEVER
freeze slot 0. Fix: caller mask now returns
`(None, mask, True)` (candidates gated by the mask inside
`build_place_map`; abstains via `FgMaskAbstain` below
`PLACE_MIN`, never lowered/upsampled), arms `_z5_seed_pending`
exactly like the active-belief branch, and both call sites count
mask-gated builds as gated (`region is None and not gate`). The
legacy ungated retry after a gated abstention still counts
ungated, so a too-small prompt cannot freeze by fallback.
`fg_mask_from_box(shape, box)` + `step_frame(fg_box=...)` added
(box converted to bool mask at enrollment; explicit fg_mask
wins when both supplied). No new thresholds anywhere.

Unprompted discipline: freeze attempts already required an
active-belief-armed seed, but the warm-up streak rode over
coast frames with no fg witness (cat5 streak held at 2 through
t87–90 inactive frames). Now, unprompted and with a
present-but-inactive belief, the streak resets exactly like an
ungated frame (`_freeze_deferred_no_witness` counter). No new
threshold — the witness is the belief's existing boolean. A
missing belief attribute (synthetic harnesses) keeps legacy
behaviour. Unit pins in `tests/test_z9_phase3.py`: gate returns
(elsewhere), prompted builds gated, slot 0 freezes with anchors
strictly inside the mask, box conversion, inactive-belief
streak reset.

### Prompted protocol (separate rows, never mixed)

Prompted runs supply the corrected GT mask (nearest sampled GT
frame) from t0 until slot 0 freezes (cap 60 frames), then track
unprompted. This is an oracle-strength prompt (upper bound);
`prompted_enroll_fgmask` rows in `scoreboard.json`. Freeze:
cat1 t4, cat5 t10, cat3 t4, white t4. Prompted frozen anchors
lie inside the prompt mask on all four videos (overlays in
`freeze_anchors/`; on-cat vs nearest GT = 1.00 by construction
of the gate — the visual check is that the prompt region tracks
the cat at enrollment frames, verified on the sheets).

Scores (corrected GT, direct production masks):
- cat1 prompted: all_frames 0.230, popped_only 0.612 (cov 0.38,
  wrong 0) vs unprompted Z9 0.222 / 0.445 (cov 0.50, wrong 1).
  Pops at t40/48/52 are 0.58/0.64/0.62; after t52 seeds starve
  and frames abstain.
- cat5 prompted: 0.295 / 0.471 (cov 0.62, wrong 0) vs unprompted
  Z9 0.160 / 0.321 (cov 0.50, wrong 1) and Z8d_L10on (old split)
  0.360 / 0.412 (cov 0.88, wrong 1). The t180 wrong-region lock
  of Z8a.1/Z8d is GONE under prompt (0.397).
- cat3 prompted: 0.321 (t50 0.643) vs unprompted Z9 0.000
  (slot 0 honestly unfrozen, cov 0.00).
- white prompted: 0.418 vs unprompted Z9 0.369.

### Unprompted honesty after Parts 2+3

- cat1: freeze t44 (witness rule shifted it +1 from the probe's
  t43). Anchors 0.45 on-cat (vs t40 GT; 0.41 vs t48) — a
  plurality, NOT "most" (>0.5). The Part 3 done-gate wording
  ("most frozen anchors on cat OR honestly unfrozen") is
  therefore NOT cleanly met on cat1: slot 0 froze with 45%
  on-cat anchors (remainder on the towel the region covers).
  An earlier probe figure of 0.67 was a y-clipping bug in the
  probe script (cat1 frames are 128x228, not 128x96); the
  committed overlays use correct clipping.
- cat5: freeze t93, anchors 0.36 on-cat. Unprompted all_frames
  REGRESSED vs the old-split Z8d_L10on trace (0.160 vs 0.360):
  the honest sparse fg (median 10 pts) weakens the belief, so
  enrollment is late and off-cat. This regression is the direct
  cost of Part 2's honesty and is reported, not hidden.
- cat3: slot 0 never freezes (belief active 9/101 frames);
  cov 0.00 — honest abstention, no wrong masks.
- white: freeze t15, anchors 0.89 on-cat; 0.369 all_frames.

Statement of the experiment-(b) revisit: under corrected masks,
prompted (mask-gated) enrollment is what carries cat1/cat3;
unprompted enrollment remains the weak link (belief from sparse
fg). The old experiment-(b) "fg-gated anchor precision ~0.49"
reading is superseded by these prompted rows: with a real mask
prompt, anchors are inside the mask by construction and pops
improve where seeds survive.

## Part 4 — competing-label grower test (offline only)

Method: GrabCut graph-cut (5 iterations) seeded with the SAME
real kept seed points the production grower received in the
Part 3 live traces (`seed_info.seed_points`, rasterized r=2
identically); sure-bg = 4px border + pixels >45px from all fg
seeds (production prob map NOT used). Oracle-seed GrabCut
(interior GT points, same count) is diagnostic only. Full rows
in `grower_ablation.json`; side-by-side sheets (GT | production
| grabcut outlines) in `grower_ablation/`. No production code
changed; scripts/z9_grower_ablation.py is the benchmark.

Paired same-frame results (frames where kept seeds exist;
prod = production grower mask from the live trace):

| run | seeded | prod | grabcut | GC wins |
|---|---|---|---|---|
| cat1 unprompted | 4/8 | 0.445 | 0.568 | 3/4 |
| cat1 prompted | 3/8 | 0.612 | 0.796 | 3/3 |
| cat5 unprompted | 4/8 | 0.321 | 0.390 | 4/4 |
| cat5 prompted | 5/8 | 0.471 | 0.322 | 0/5 |
| cat3 prompted | 1/2 | 0.643 | 0.544 | 0/1 |
| white unprompted | 2/2 | 0.369 | 0.429 | 1/2 |
| white prompted | 2/2 | 0.418 | 0.691 | 2/2 |

(cat3 unprompted: no seeds anywhere — nothing to label.)

All-frames (abstain=0): cat1 GC ahead in both regimes
(0.284 vs 0.222 unprompted; 0.298 vs 0.230 prompted); cat5
mixed (0.195 vs 0.160 unprompted; 0.201 vs 0.295 prompted).

**Verdict: production grower NOT replaced.** The brief's bar —
clear win on real seeds across cat1 AND cat5 without hurting
cat3*/white* — is not met: GrabCut loses cat5-prompted on
every seeded frame (0.322 vs 0.471) and cat3-prompted. The
mechanism is visible on the sheets: cat5 t180 prompted has 4
kept seeds; GrabCut collapses to a sliver at the seeds
(IoU 0.000) because cat/perch Lab separation is only ~13 units
(see below), while the production enclosure grower expands the
same seeds to IoU 0.397. On cat1 (separation ~37) GrabCut's
colour models are stronger than the production grower and win
6/7 seeded frames. Oracle diagnostic: with interior GT seeds
GrabCut reaches 0.72–0.83 where real seeds were the bottleneck
(e.g. cat1 t48 unprompted: real seeds 0.073/0.081 for
GC/prod, oracle 0.830) — on several frames seed QUALITY, not
labelling, is the binding constraint.

Experiment (a) revisit under corrected masks (medians):
cat1 proto separation 36.7 (old-mask reading 34.2 — holds);
ring pixels within 34 Lab of the cat prototype 41.9% (old
blanket 47.7%); cat self-spread p90 34.6. A single Lab
prototype remains a weak cat1 discriminator. cat5 separation
is only 13.1 (ring within-34: 69.3%) — far weaker. Conclusion
(a) HOLDS under corrected GT.

## Z9 verdict

Done gates:
- Part 0: parity + cache + tautology fixed and pinned. DONE.
- Part 1: all 20 masks retraced, overlays gated, generator
  committed, 4-stage re-score in scoreboard.json; L4 verdict
  changed (border witness: cat1 +, cat5/cat3 −), L5 holds,
  L10 re-labeled. DONE.
- Part 2: split moved + hypothesis-compare + abstention;
  towel never main foreground on cat1; mode counts and
  on-cat fg fractions reported for all 4 videos; cat3
  fg_empty/fg-flood diagnosed both regimes. DONE.
- Part 3: fg_mask trap fixed (prompted builds gate + freeze;
  unit-pinned); prompted anchors inside mask on all 4 videos
  (freeze_anchors/ sheets); prompted/unprompted rows kept
  separate everywhere. Cat1 unprompted "most anchors on cat"
  NOT cleanly met (0.45 on-cat at freeze t44 — plurality, not
  majority; slot 0 froze rather than staying honestly open).
- Part 4: benchmark done; production grower retained (bar not
  met). DONE as diagnostic.

Residues (honest):
1. Unprompted enrollment regressed on cat5 (0.160 all_frames
   vs old-split 0.360) because honest sparse fg (median 10
   pts) weakens the common-fate belief; freeze lands late
   (t93) with 0.36 on-cat anchors. Cat1 anchors 0.45 on-cat.
2. Prompted coverage decays after the prompt stops
   (cat1 t53+ abstains; seeds starve downstream).
3. cat3 unprompted never freezes slot 0 (honest cov 0.00).
4. White unprompted slightly down (0.369 vs 0.437 old-split).

Does Z9 unblock a future `pm.places` voter? Measurement
foundations YES: GT is now trustworthy, the harness split is
honest, prompted enrollment is a working gated path, and
prompted vs unprompted are never mixed. The voter itself
should still NOT be built yet: its input would be seed/anchor
quality, and unprompted seed quality is now the identified
bottleneck (cat5 anchors 0.36 on-cat would poison any vote).
Next build should target unprompted fg-witness strength
(belief from sparse fg) — or explicitly adopt prompted
enrollment as the operating mode, which Z9 now supports
end-to-end. L5(a/b/c) and L8 remain parked/unwired; no
`figure.py` thresholds were added in Z9.

## Verification (final)

Full suite: `pytest -n 2 --dist loadfile --ignore=tests/test_build_r.py`
→ **949 passed, 1 skipped, 4 xfailed** (954 collected,
collect-only verified). New/updated tests: `tests/test_z9_phase2.py`
(5: re-export identity, shaken-camera dominant win, turntable
guard, ambiguous abstention, still-camera strict),
`tests/test_z9_phase3.py` (7: gate returns, box helper, box
enrollment, prompted gated freeze with anchors inside mask,
unprompted witness deferral), `tests/test_z7h_fixes.py` extended
(same-frame reuse + mutated-buffer freshness),
`tests/test_z8d_phase3.py` tautology replaced,
`tests/test_z4_flags.py` updated for the Part 3 gate semantics
(the pre-Z9 assertion pinned the trap). Artifacts:
`mask_overlays/` (20), `freeze_anchors/` (8), `scoreboard.json`,
`grower_ablation.json` + `grower_ablation/` sheets, `stats.json`,
this `findings.md`.
