# X-Ray Z7e findings — live-runner F wiring, regime contract fix, verified temporal persistence, real parallax raster

**Question:** can the read-only F layer run in the live runner (with an
honest gated/ungated regime contract, temporal persistence for still
frames, and real dorsal parallax depth order) without the harness-only
snapshot-flag flips Z7d needed — and what does it do on the Z7d defect
frames?

**Answer:** yes for the wiring (F runs read-only in `step_frame` behind
`enable_figure_gain`, raw maps untouched, `near != figure` intact);
the regime contract now scores cross-regime candidates on the
comparable cues with STRUCTURE guarded instead of abstaining wholesale
or flipping flags. Temporal persistence recovers still/sway frames
(cat1 t53/t54, cat5 t239) and self-terminates via TTL decay. Honest
failures remain and are reported below without cat-specific tuning:
production F abstains on cat1 t15–t40 (bank freeze timing — an upstream
enrollment property, not an F bug), cat3's F tracks the blanket its
memory armed on at t=3 (enrollment bug, propagated faithfully), and
cat5 masks fuse the perch/carpet more than Z7d's sparse-seed pops.

## 1. What was wired (no override hacks)

- **Regime contract** (`p6ext/memory_attention.py`): `verify()` no
  longer abstains wholesale on gated/ungated mismatch (the bug that
  forced Z7d's post-hoc snapshot-flag flips). Bank entries stay
  gated-only (freeze/admission unchanged); live ungated builds are a
  legitimate production regime (motion gate abstains on still
  subjects). `score_against` already abstained STRUCTURE cross-regime
  (object-frame + landmark-density dependent); COLOUR/SURFACE/BOUNDARY
  are patch-local and measured comparable same-image gated-vs-ungated
  (0.84 / 1.00 / 0.82). Safety half: cross-regime verdicts may HOLD
  but veto/relax downgrade to `regime_guarded_abstain` (destructive
  actions need full-cue evidence — the Z5 coast test that pinned
  wholesale abstention stays green by this route), and matched-anchor
  expansion cross-regime requires an actual hold. New API
  `matched_anchor_pairs` returns per-pair cosines (+ optional
  candidate rows) for the seed filter; production snapshots keep
  honest flags everywhere (unit-tested).
- **F in the runner** (`enable_figure_gain`, default off →
  bit-identical baselines): per frame, B layers + cold seeds
  (`matched_anchor_pairs` ∩ runner-native fg places via
  `_last_place_to_tid` × current fg tids — the preserved Z7c
  `matched ∩ fg` contract with runner fg identity instead of the
  harness's homography residual) + temporal-persistence core points,
  jointly through `filter_seed_points` (enclosure gate, belief-Lab
  gate, coherence), then `build_figure`. Stored read-only on
  `last_figure_region` (+ `last_depth_order`); never feeds tracking.
  Every region carries `seed_source`
  (`cold_anchors|temporal_F|both|none`) and the filter info dict.
- **Temporal persistence** (`TemporalFigurePersistence`): previous
  VERIFIED F mask warped by backward flow; interior core points
  gated by current enclosure + stored Lab prototype. Three general
  guards (no cat-specific rules): (i) **prototype purity + freeze** —
  prototype from cold-verified seed Lab only, refreshes only when
  the new seed Lab agrees within the Lab gate; (ii) **TTL decay
  (5)** — only cold-corroborated pops reset the clock, temporal-only
  pops and failures age it out; (iii) cold pool fg-intersection
  (above). Cold start with no bank/armed mask abstains cleanly.
- **Real parallax raster** (`rasterize_depth_order`): dorsal
  `motion_parallax_order` CueResult (already computed in
  `_update_ordinal_cues` from real ego regime + raw flow) → weighted
  least-squares place depths → signed [-1, 1] map (Voronoi fill +
  smoothing), consumed by `build_figure(depth_order=…)` as gain
  only. On all three cat videos the ego sign is unobservable
  (rotational sway): **0/405 frames observable**
  (`no_translation_parallax` 314, `no_cue` 91) — every sheet shows
  the honest abstention; the observable path is unit-validated
  (signed map, near>far) including mask-invariance under
  `depth_order` (near != figure).

## 2. Q1 — why negative enclosure contrast in Z7e when Z7d reported +0.24…+0.50?

**The enclosure definition did not change** (same `_enclosure_map`;
harness recompute and runner use the identical function). **The mask
changed** — placement and area. Z7d's positive contrasts were measured
on its own sparse offline masks: 3–10 fg∩matched seed points growing
tight head/front pops (frac 0.03–0.28) that sat *inside* the enclosure
plateau core (enc_in ≈ 0.85). Production masks are body-scale
(frac 0.22–0.34) grown from dense gated seeds + temporal persistence,
sitting mostly on the cat's dark body where enclosure is *low*
(diffusion leaks through the fur/blanket boundary), while the bright
plateau (blanket stripes + head-left) lies largely *outside* the mask:

| frame | Z7d Δ (its mask) | Z7e-final Δ | Z7e enc_in | Z7e enc_out | Z7d frac | Z7e frac |
|---|---|---|---|---|---|---|
| cat1 t40 | +0.236 | abstain (pre-bank) | — | — | 0.276 | 0 |
| cat1 t54 | −0.053 | −0.090 | 0.397 | 0.486 | 0.232 | 0.222 |
| cat1 t53 | −0.234 (baseline) | −0.078 | 0.401 | 0.479 | abstain | 0.233 |
| cat5 t51 | +0.504 | +0.115 | 0.608 | 0.493 | 0.036 | 0.186 |
| cat5 t236 | +0.340 | +0.161 | 0.634 | 0.473 | 0.348 | 0.457 |
| cat3 t100 | −0.245 (baseline) | −0.013 | 0.601 | 0.614 | abstain | 0.268 |

Pop-frame Δ distributions (final code): cat1 median −0.001 (14 pops,
half negative), cat5 median +0.119 (195 pops, 33% negative), cat3
median −0.274 (91 pops, 82% negative). So the sign flip is a
mask-placement effect, not an enclosure-math change: bigger,
body-following production masks dilute enc_in and leave plateau
outside. (Pre-fg-intersection production pops were worse: all 18
cat1 pops negative, med −0.051 — dense seeds leaked onto blanket
front; the fg∩cold pool restored t52 abstention, below.)

## 3. Q2 — enrollment bugs vs downstream F bugs

**F tracks what memory armed on. Most Z7e anomalies are enrollment,
not F.**

- **cat3 t=3 arming (enrollment bug).** Slot-0 froze at t=3 from a
  gated build whose places already spanned the uniform white blanket
  (low-information surface: matched-pair Lab median [52.5, 8.5, 10.7],
  between cat [31.6, 12.1, 17.6] and blanket [82.6, −0.4, 4.3]). The
  first F pop covered 70.5% of the frame with mask Lab [70.5, 0, 5.1]
  — blanket. Downstream, F faithfully tracked that armed region for
  the whole trace (91/101 pops, median Δ −0.274). The t80–100
  pure-temporal carry that Z7e's decay now bounds was F following
  the armed (wrong) prototype; the arming itself is upstream
  gated-build place selection on a uniform surface. No F-side rule
  was added for this (per instruction, and none is principled
  without enrollment-side changes, which are Z5/Z6 frozen
  behaviour).
- **cat1 bank freeze at t=41 (enrollment timing).** Live slot-0
  freezes from the first motion-seeded gated build; cat1's gate
  abstains until t=41 (still cat, inactive belief). Hence
  production F abstains t0–t40 (`empty_candidates`) where Z7d's
  harness — using the final bank retroactively — popped t28/t40.
  That is a protocol difference (live vs retroactive bank), reported
  as such; freeze timing is unchanged Z6 machinery.
- **cat1 front-cluster arming.** Gated places concentrate on the
  moving front; seed Lab [52–54, ~2, ~5] (light head/fur) vs dark
  body [25, 4, 15]: F grows the front/head region and cannot cross
  to the body (Lab-far from the seed prototype). Same class as
  Z7d's small head pops, larger with dense seeds.
- **Genuine downstream-F items** (owned by F, reported): growth
  creep onto adjacent blanket at t52-class frames pre-fg-gate;
  perch/carpet fusion on cat5 (below). TTL decay, prototype freeze
  and fg∩cold are the general guards; no per-cat rules.

**cat3 t100 outcome (honest):** production F POPS a blanket mask
(frac 0.268, `both`, seeds 38/71) — the armed blanket region, not
the cat below it. This does **not** meet the "must remain clean
abstention" expectation from the Z7d harness protocol; per
instruction it was not tuned away. Why enclosure cannot save it:
at t100 the enclosure field is ≥0.3 over ~90% of the frame
(cat-body median 0.88, blanket 1.0; frac@1 0.42 in-mask 0.43 /
out 0.41) — the plateau covers blanket+wall+cat, so no
enclosure-based gate discriminates there. Z7d abstained because
its candidate *points* were top-edge junk (enc=0.0 at those
points), a different candidate pool. The remaining fix belongs
upstream (enrollment on uniform surfaces), out of Z7e scope.

## 4. Z7d vs Z7e keyframes (live runner, honest flags)

| frame | Z7d (offline harness) | Z7e (live runner) |
|---|---|---|
| cat1 t15 | abstain `empty_candidates` | abstain `empty_candidates` (pre-bank) |
| cat1 t26 | abstain `no_core_cluster` 0/3 | abstain (pre-bank) |
| cat1 t28 | abstain `no_core_cluster` 0/4 | abstain (pre-bank) |
| cat1 t38 | abstain `empty_candidates` | abstain (pre-bank) |
| cat1 t40 | pop .276 cap .147 | abstain (pre-bank; retroactive-bank difference) |
| cat1 t52 | abstain `no_core_cluster` | abstain `no_core_cluster` 0/190 ✓ |
| cat1 t53 | abstain 0/46 | **pop temporal_F** .233 body mask (recovered) |
| cat1 t54 | pop .232 cap .080 | pop temporal_F .222 cap .053 ✓ |
| cat5 t51 | pop .036 head (blinds rejected) | pop temporal_F .186 front + **blinds creep left** (worse) |
| cat5 t236 | pop .348 cap .420 | pop both .457 cap .50 (**perch+carpet fusion larger**) |
| cat5 t239 | abstain `enclosure_gate_empty` | pop both .506 (**sway recovery, perch/carpet fused**) |
| cat3 t100 | abstain `enclosure_gate_empty` | **pop both .268 blanket mask** (armed-region tracking; §3) |

Full clips (`stats.json`): cat1 t12–58 popped 14/47 (cold 2, both 5,
temporal 7; empty_candidates 29 = pre-bank window, filtered
abstentions 4; median frac .260, capture .073 of gated-lattice
places). cat5 t232–244 popped 13/13 (both 10, temporal 3; median
frac .489, capture .480). All 12 sheets + both clips inspected
directly: cat5 t236/t239 masks visibly fuse perch and carpet
(reported, not hidden); cat1 t53/t54 temporal masks sit on the body
with minor blanket creep at the lower edge.

## 5. clip1 placement audit

`frac@1` is plateau *area*, not correctness. Z7e sheets report
in/out splits per frame (stats `clip1_audit`): cat1 plateau sits on
blanket stripes + head-left (body masks: in 0.16–0.19 / out
0.28–0.29 — exterior holds the plateau); cat5 plateau covers perch
area broadly (t239 in 0.23 / out 0.19); cat3 t100 plateau covers
everything (in 0.43 / out 0.41, ≥0.7 similar) — placement audit
confirms §3: on cat3 t100 enclosure carries no discriminative
signal, so no enclosure tightening was applied (and per instruction
none was tuned on cat3; cat1/cat5 plateau placement is honest
leakage-by-area, already reported in Z7d).

## 6. abstain_band, t53, SURFACE

- `abstain_band` mechanism unchanged (`_classify`, runner 0.04).
  Frozen full-trace overlap numbers (Z7b/Z7d: cat1 0/323, cat5
  2/319, cat3 0/173) were computed on flipped-flag 5-cue rescores
  and are **not comparable** to honest-flag rescores: cross-regime
  medians now exclude STRUCTURE (4-cue), e.g. truncated-window
  slot-0 rescore medians land in [0.58, 0.66] on many ungated
  frames (cat1 t2–13 ≈ 0.64; cat3 plateau 0.616) — those frames
  abstained wholesale (`regime_mismatch`) under the old contract.
  Live verdict census in `stats.json` (`regime_*`): zero
  `regime_mismatch` reasons anywhere; cross-regime
  `regime_guarded_abstain` downgrades fire as designed.
- cat1 t53: Z7b-diagnosed 1-frame aperture dip untouched in
  tracking (F is read-only). Production F pops it via temporal_F
  (body mask, seeds 8/137) — persistence bridging the dip frame,
  as designed; tracking traces unaffected.
- SURFACE: placemap `texture_boundary` share is a readout-space
  metric computed on the enrollment build — unchanged by Z7e
  (frozen values cat1 8.9% / cat5 9.3% / cat3 14.4% stand; B typing
  is pooled-identical since Z7b). Dense B cause shares on cat5
  keyframes for reference (codes 0 none / 1 colour_only / 2
  motion_only / 3 luminance_only / 4 multi): t51 {0:.189, 1:.129,
  2:.106, 3:.080, 4:.035}; t236 {0:.261, 1:.102, 2:.172, 3:.121,
  4:.010}; t239 {0:.246, 1:.111, 2:.185, 3:.129, 4:.006} — dense
  texture evidence mostly rides in luminance_only/multi; no
  conflation with the placemap metric.

## 7. Cross-dataset readiness (`scripts/eval_figure_iou.py`)

New CLI with `--synthetic`, `--dir IMAGES MASKS` (oracle GT-core
seeding, labelled upper-bound), and `--trace` replay modes;
`sweep` over enclosure_min [0.15, 0.25, 0.30, 0.40]; exact IoU
unit values tested (1.0 / 0.0 / 0.5). Synthetic smoke (24 frames,
GT-seeded cold start then temporal): IoU median 0.999, IQR 0.002,
pop rate 1.00 at every sweep threshold (sealed disk — threshold
does not bind there; stated plainly). **Local data**: this repo's
Bonn copy has RGB/depth/pose but no instance masks, and SegTrackv2
is not on this disk — no real-mask IoU was run here. Exact commands
for the PC agent (separate scoreboard, never mixed with cat X-rays):

```
python scripts/eval_figure_iou.py --dir <SEGTACKV2_FRAMES> <SEGTACKV2_MASKS> --json segtrackv2_iou.json
python scripts/eval_figure_iou.py --dir <BONN_BALLOON_RGB> <BONN_BALLOON_MASKS> --json bonn_balloon_iou.json
python scripts/eval_figure_iou.py --synthetic
```

## 8. Guardrails (quoted, git-clean)

```
p6ext/projectors.py:77:        dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x
p6ext/views.py:50:            s["n"] += 1                  # frames outside the key, not frames in one new bin
matching/m70/contracts.py:182:    "STRUCTURE": 0.0241346,
```

`git diff` on all three files is empty. 150-place PlaceMap coverage
sample untouched (caption `150-place web (coverage sample)`; panel 7
shows it unchanged). Zero hardcoded cat coordinates/colours/
filenames in production code; cat3 was not tuned on (the three
guards are general: TTL decay 5, prototype freeze at the Lab gate,
matched∩runner-fg). `xray_z7d/` untouched.

## 9. Tests

`tests/test_z7e_runner_persistence.py` (7 tests): cross-regime
production-path verify (hold on comparable cues, STRUCTURE guarded,
veto/relax downgrade, `matched_anchor_pairs` alignment + idx,
wrong-descriptor rejection — no flag mutation); still-frame
temporal recovery (`empty_candidates` cold → temporal pop);
drift termination (Lab-gate kill on recolour, TTL drop on
departure); decay + prototype freeze; prototype purity from seeds;
parallax rasterizer observable→signed map / abstain→None and
mask-invariance (`near != figure`); eval IoU exact values +
synthetic evaluate; runner wiring smoke (flag on pops temporally,
flag off strict no-op, `_pm` identity untouched).
Targeted suites (z5/z6/z7a–z7e, p6ext, closed_loop_z3, new_cues,
z4_flags) green before the final run. Full pytest (once):
**851 passed, 1 skipped, 4 xfailed, EXIT=0 (2218.87s)**.
