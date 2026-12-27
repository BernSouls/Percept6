# Build Z8d verification — Part 1 polish fixes + Part 2 (L7/L9/L10)

Commits: Part 1 checkpoint `6b7deed`, Part 2 final (this ship's HEAD).
Branch `arena/ef3fc38b-percept6`. Tuning on cat1/cat5 only; cat3/white
report-only throughout. L6(b) skipped per redirect; L5(a/b/c) and L8
remain parked/unwired. Raw specialist maps untouched everywhere below.

## Scoreboard (direct production-mask IoU, abstain = IoU 0)

`all_frames` = end-to-end (abstentions score 0). `popped_only` averages
popped frames only. Coverage = popped/masks. Wrong = popped with
IoU < 0.10. Whole-frame baseline = IoU of the all-ones mask (= GT
fraction), the do-nothing reference.

| sheet | stage | freeze | all_frames mean/med | popped_only | coverage | wrong | whole-frame |
|---|---|---|---|---|---|---|---|
| cat1 | Z7h | 43 | 0.022 / 0.017 | 0.035 | 0.62 | 5 | 0.341 |
| cat1 | Z8a-fixed | 43 | 0.024 / 0.019 | 0.039 | 0.62 | 5 | 0.341 |
| cat1 | Z8a.1 | 43 | 0.164 / 0.118 | 0.328 | 0.50 | 0 | 0.341 |
| cat1 | Z8d-Part1 | 43 | 0.174 / 0.141 | 0.349 | 0.50 | 0 | 0.341 |
| cat1 | Z8d | 43 | 0.174 / 0.141 | 0.349 | 0.50 | 0 | 0.341 |
| cat5 | Z7h | 63 | 0.317 / 0.355 | 0.423 | 0.75 | 0 | 0.291 |
| cat5 | Z8a-fixed | 63 | 0.378 / 0.373 | 0.432 | 0.88 | 0 | 0.291 |
| cat5 | Z8a.1 | 63 | 0.316 / 0.364 | 0.361 | 0.88 | 1 | 0.291 |
| cat5 | Z8d-Part1 | 63 | 0.321 / 0.371 | 0.367 | 0.88 | 1 | 0.291 |
| cat5 | Z8d | 63 | 0.315 / 0.355 | 0.360 | 0.88 | 1 | 0.291 |
| cat3* | Z7h/Z8a-fixed | 20 | 0.030 | 0.059 | 0.50 | 1 | 0.163 |
| cat3* | Z8a.1 / Z8d | 20 | 0.000 | 0.000 | 0.50 | 1 | 0.163 |
| white* | Z7h | 10 | 0.407 | 0.407 | 1.00 | 0 | 0.295 |
| white* | Z8a-fixed / Z8a.1 | 10 | 0.398 / 0.377 | 0.398 / 0.377 | 1.00 | 0 | 0.295 |
| white* | Z8d | 10 | 0.412 | 0.412 | 1.00 | 0 | 0.295 |

*report-only. Pre/post-freeze (Z8d): cat1 pre (t26/40) mean 0.000
(2 abstentions), post (6 frames) 0.233; cat5 pre (t51) 0.000, post
(7 frames) 0.360. Full machine-readable table: `scoreboard.json`.

Honest deltas Z8a.1 -> Z8d: cat1 +0.010 all_frames (t48 0.42->0.45,
t54 0.31->0.38, t56 0.24->0.28, t58 0.34->0.28); cat5 -0.001 (neutral:
t100 recovered 0.479 after an intermediate regression, t236
0.31->0.33, t210 0.58->0.57). Risk did not grow: wrong-mask count
unchanged everywhere; coverage unchanged on tuning sheets.

## Part 1 correctness fixes

### #1 vis == 0.0 sentinel (`query_weighting.py`, `correspondence.py`)
`condition_confidence` now stores the unscaled STRUCTURE confidence
as sibling `"_visibility_unscaled"` (never fused as a channel);
`_unified_channel_sum` restores positive STRUCTURE LLR from the
sentinel with **zero division** for all vis in [0,1] including 0.0.
Unit-pinned: vis==0 positive retains exact vis==1 score, negative
scales to 0.0, impostor path untouched.

### #2 parallax_hard 0.10 -> 0.25 (`runner.py`)
Live static-background proxy (eroded complement of popped mask),
median of per-frame percentiles over popped frames:

| video | p50 | p95 | p99 | frac>0.10 | frac>0.25 |
|---|---|---|---|---|---|
| cat1 (57f) | 0.012 | 0.107 | 0.189 | 5.7% | 0.43% |
| cat5 (189f) | 0.029 | 0.214 | 0.461 | 16.4% | 3.8% |

cat5's tail overstates static FPR (its complement-of-mask contains
genuinely moving unpopped parts; p50 = 0.029 shows the bulk is
quiet). 0.25 sits above cat1's static p99.5 (0.240) and brings its
FPR under the 0.5% target. Flood counters before -> after
(0.10 -> 0.25): cat1 par_hard_px 33642 -> 3116, frontier vetoes
79436 -> 20764, stripped 1170 -> 503 (14 popped); cat5 clip
t232-244 vetoes 190926 -> 15426, stripped 1593 -> 54 (13 popped).
Synthetic sealing re-verified with the *correct* runner formula
(strong-motion disk band p50 0.361 seals at 0.25, diagonal arcs
included; diagonal half-plane unit test). Weak motion (band p50
0.147) seals only at 0.10 but lies below real static noise — not
separparable by this witness. No NMS/thinning anywhere (8-connected
3x3 dilation would step across 1-px diagonals). Side discovery:
`tests/test_z8b_phase2a.py::_gmr` subtracts an absolute position
from a displacement field and saturates at 1.0 (wiring-only ear);
Z8d tests use the production formula. Raw `layers.motion` untouched.

### #3 border witness
(a) Strip assembly now dedups the 4 frame corners (boolean-mask
assembly; unit-pinned share 768/784 on a synthetic strip).
(b) Measured `applied_fallback_kept` on Z8a.1 traces: cat1 0 frames;
cat5 13 frames — **all** `insufficient_seeds` abstentions (mask
frac 0.0), i.e. no blanket lock; cat3 4 tiny pops (report-only);
white 0. The fallback rule never hid a blanket on the tuning set,
so it is **unchanged**.

### #4 cold-corroboration tier (`corroboration_ok`, figure.py + runner)
TTL reset + prototype overwrite now require: n_cold >= 3 AND
(cold_frac >= 0.20 of kept OR n_cold >= 6) AND cold-median Lab
within `lab_gate` of the stored pure prototype. Failure takes the
temporal-validation store (geometry refresh Lab-gated, prototype
preserved, TTL ages). Evidence: cat5 t236 (fg_cold=3 of 51
candidates, 27 kept, 10 inside GT) still rejected — kept seeds now
19 and the prototype is no longer re-anchored by the drift cluster;
cat5 t99 (6 cold / 51 kept, genuine still-cat) corroborates under
the >=6 tier (the pure fraction form aged it into a t100 coverage
collapse: n_cand 51 -> 3; tier-C restored t100 to IoU 0.479).
Measured caveat: cold-median Lab distance on cat5 never exceeded
19 (< gate 34) across 68 corroboration calls — the count/fraction
tiers carry the protection there; the Lab tier is retained as an
independent guard. Unit-pinned incl. still-cat persistence vs
3-point drift and TTL expiry of uncorroborated drift.

### #5 reporting
Eval JSONs label `aggregation: all_frames` and add
`iou_mean_popped_only`/`n_popped`; xray sheets record per-sheet
`par_hard` counters; Panel 7 title shortened (verified unclipped
on rendered sheets). Scoreboard above separates risk/coverage,
whole-frame baseline, and pre/post-freeze.

### Do-not-connect invariants (unit-pinned)
Raw L*/layers.luminance|texture|motion|shadow and enc_map
bit-identical after build_figure + filter_seed_points; dord never
alters the binary mask; temporal-only support never resets TTL;
`consensus.py:453` (`both_achroma -> 0`) and `contracts.py:182`
(STRUCTURE 0.0241346) verbatim.

## Part 2 (L7 before L9/L10; L6b skipped; no growth rewrites)

### L7 pre-pop enclosure freeze witness
Observer-measured same-frame contrast (median enc at snap anchors
minus 2px-border median) at real freeze attempts: cat1 t41 0.161 /
t42 0.080 / t43 0.063 (frozen; info 2.40), cat5 t63 0.318, white
t10 0.912. (cat3's observer dump was mislabelled with cat1 rows,
so no exact cat3 attempt value is claimed; its unchanged t20
freeze bounds the contrast at >= the 0.05 floor.) Calibration: any floor >= ~0.10 would
block cat1 slot-0 indefinitely (its later gated-snapshot contrast
p50 is 0.012 — 3 consecutive >=0.10 frames do not occur in
t44-150), so the wired floor is **0.05**: defers only
near-zero-contrast candidates, preserves all measured freezes.
Wiring: runner computes the contrast at freeze candidates from the
same-frame enc_map (computed once per frame, identity-cached and
shared with `_update_figure_gain`; never stale t-1, never F-mask
encΔ); `MemoryAttention.freeze_anchor` defers via independent
counter `deferred_low_enc` without touching the richness/warm-up
guards; unmeasured contrast never defers. Result on all 4 videos:
freeze frames AND info_at_freeze identical to the pre-L7 stages
(43/63/20/10) — any enc deferral resets the warm-up streak and
would shift the freeze — so zero enc deferrals occurred; the
witness is armed, inert here (per-run totals in `stats.json`).

### L9 static_matched witness (`_parts2d`)
Bank-matched places with no current fg track inside the active
(eroded) warped F_{t-1} are recorded per frame
(`_static_matched_pts`, `_parts2d["static_matched:<part>"]`, finfo
count) and keep part association through fg lapses
(`_part_label_for_tid` fallback). Strictly non-TTL-resetting by
construction and unit test (temporal-only pop with 8 static
witnesses: persist age 2 -> 3, never reset). Totals over recorded
frames: cat1 19, cat5 1420, cat3 184, white 1827 — the still
object is heavily bank-matched while untracked, as designed.

### L10 cold-corroborated F_{t-1} ego exclusion
Opt-in flag `enable_persist_ego_exclusion` (default off; enabled in
the trace harness): prev_xy rows inside the eroded stored
`persist.mask` (t-1 coords, zero warp) are removed from `bg_eff`
before `estimate_ego` **only** while the remainder keeps
`bg_eff.sum() >= 12` and `_spread(...)`; otherwise the original
mask is kept (abstain). TopDownBelief, raw flow and
`layers.motion` untouched. Unit-pinned (exact-row exclusion;
collapse abstains; flag-off bit-identical). Live effect: neutral
on scored frames (cat1 identical; cat5 mean 0.321 -> 0.315 via
t236 0.381 -> 0.326 reshuffle; white* 0.377 -> 0.412). No ego
observability claim is made from these clips.

## Deciding experiments for the pm.places contract (not yet locked)

### (a) cat1 Lab overlap (8 hand-mask frames, production Lab)
Prototype separation (cat median vs blanket median) median 34.2.
Cat pixels within 22 / 34 of the blanket prototype: 11.5% / 40.3%.
Blanket pixels within 22 / 34 of the cat prototype: 20.1% / 47.7%.
Self-spread p90: cat 40.0, blanket 29.5. Own-prototype-closer:
81.6% of cat pixels. A single Lab prototype at colour_gate=22 or
lab_gate=34 overlaps the other class by 12-48% — appearance alone
cannot carry cat1 figure identity; enclosure/motion witnesses are
load-bearing. Any pm.places voting contract must therefore keep
appearance as one witness among several, never the voter.

### (b) Place-layer anchor precision (cat1, fg-gated enroll)
Enroll at t26 with `fg_mask=hand_mask, gate_candidates_by_fg_mask=True`
(v2): 150 places, 100% inside mask by construction, support_radius
29.3. Full-frame maps matched via `MemoryAttention.matched_anchors`
(verdict hold, median 0.75-1.00): **precision 0.39-0.54** (median
~0.49), **recall ~1.00** (every in-mask place matched). Feeding
matched anchors into `build_figure`: IoU 0.31-0.45 per frame, mean
0.375 over 8 — pops on t26/t40/t52 where production abstains
upstream for lack of seeds. Linkage: `link_radius=max(12, sup)` =
28-31 (support radius, not 12), and ~30% of blanket places sit
within one link radius of a cat place — percolation exposure is
real, absorbed downstream by the seed-filter witness chain.
Conclusion for the contract lock: matched anchors alone localize
poorly (precision ~0.5) but carry full recall and already seed
better figures than production coverage on the abstained frames;
the voter must combine anchor recall with the enclosure/Lab/
cluster witnesses, not replace them. Contract not yet locked
(per instructions); no pm.places voter built in Z8d.

## Honest residues

- cat1 t26/t40/t52 abstain upstream (`insufficient_seeds`, no
  candidate pool); t53 abstains (3 survivors, no dominant cluster).
- cat5 t51 abstains pre-freeze; t180 pops on the wrong region
  (IoU 0.000); t236 over-grows (frac 0.402 vs GT 0.279).
- cat3* t50 pops wrong-region (IoU 0.000); t100 abstains.
- L7 is inert at its calibrated floor on these four videos; L10
  is neutral on scored frames. Both are pinned by unit tests and
  armed for the contract phase, not claimed as wins.
- Live motion-parallax edges remain ~0 on the cat clips
  (observable only on a handful of cat5 frames); common-fate
  emits 0 ordinal edges on all four videos, as in Z8b.

## Test suite

Full suite minus `tests/test_build_r.py`: **937 passed, 1 skipped,
4 xfailed in 1073s** (`pytest-xdist -n 2 --dist loadfile`, pinned in
`requirements.txt`; the Z8b serial baseline was 1771s on the same
2-core box, so the suite is ~1.65x faster with identical counts).
Collect-only clean: 949 tests. Skipped exactly:
`tests/test_build_r.py` (7 tests, via `--ignore`). New
`tests/test_z8d_phase3.py`: 17 passed (Part 1 #1/#2/#3/#4 +
do-not-connect invariants + L7/L9/L10). Two pre-existing ears were
updated to the intentional new contracts: `test_z7g_fixes`
(tiered cold corroboration replaces bare >=3) and `test_z7h_fixes`
(enc_map diffused exactly once per distinct frame array under the
L7 identity cache).

