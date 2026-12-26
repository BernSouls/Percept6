# X-Ray Z6 — memory-verified attention (multi-cue + keyframe bank), defect fixes, inspector polish

Branch `arena/ef3fc38b-percept6`, base `5be62b9` (Z5-fix checkpoint).
All Z6 behaviour stays behind the existing opt-in (`enable_z5_fixes=True`
on `Stage1Runner`, `--enable-z5` on inspectors); default paths unchanged
(targeted legacy suites green, see Tests).

## What changed (files + line counts)

| file | change |
|---|---|
| `p6ext/memory_attention.py` | **new, 471 lines** — `AttentionConfig` (every threshold), `PlaceSnapshot`, KD-tree greedy matcher, `MemoryAttention` (keyframe bank + verdicts), `AttentionVerdict`. No bare `except Exception`: snapshot failures raise typed `SnapshotError`; `try_snapshot` abstains only on those. |
| `p6ext/runner.py` | +140/−125 vs `5be62b9` — Z5's `_z5_snapshot_ref`/`_z5_mem_score` deleted; thin wiring only (`_get_attn`, `_attn_verify_pm`, `_attn_obj`); coast/proposal/bootstrap/expansion call the module. Buried literals `0.66`/`0.50`/`90` gone from the attention paths (now `AttentionConfig.tau_relax_median`/`tau_veto_median`/`coast_horizon_calls`). |
| `matching/m70/dorsal.py` | +98/−28 — `_rigidity_split` recurses (was one-shot) + MST-gap spatial backstop (`_COHERENCE_GAP_FACTOR=2.5`), both under the existing `rigidity_split` flag. |
| `scripts/inspect_memory.py` | +102/−8 — `_hull_coherent` alpha-shape rendering (all component/seam hull sites), live `AttentionVerdict` snapshot + summary-panel display, banner wrapping ([Build Z6] notes). |
| `scripts/inspect_channels.py` | +6/−1 — BOUNDARY banner wrapped (≤118-col lines). |
| `tests/test_z6_attention.py` | **new, 297 lines, 9 tests** (directive items 1–7 + expansion + config). |
| `tests/test_z5_fixes.py` | +20/−6 — synthetic memory tests migrated from the deleted `_z5_ref` tuple to the module bank API; assertions unchanged in substance. |

Guardrails untouched: `p6ext/projectors.py:77`, `p6ext/views.py:50`,
`READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346`. No hardcoded
coordinates/colors/filenames added (all thresholds in `AttentionConfig`).

## Multi-cue rule + calibration (the margin story)

Cues (independent, honest `None` abstention): COLOUR, SURFACE, BOUNDARY,
STRUCTURE median cosines over greedy KD-tree proximity pairs (radius =
candidate support), plus COVERAGE (Dice anchor overlap). STRUCTURE
abstains across descriptor-regime mismatch (gated≠ungated); a full
regime mismatch abstains the whole verdict (Z5 contract preserved so a
post-relax ungated map can't be veto-scored).

Combine rule (median-led, mean+corroboration clause, veto band):

```
relax iff median(cues) < 0.62 OR (mean(cues) < 0.645 AND ≥2 cues < warn floors)
veto  iff median(cues) < 0.55 OR (mean(cues) < 0.60  AND ≥2 cues < warn floors)
```
warn floors: COLOUR .80, SURFACE .70, BOUNDARY .60, STRUCTURE .55,
COVERAGE .62. Bank non-anchor entries may hold only with median ≥0.72
and anchor not egregiously disagreeing (slot-0 floor 0.50).

**Offline validation (<1 s on the saved Z5 traces, gate-walk over the
90 healthy coast decision points + cat5 t238/t239):**

- Z5 STRUCTURE-only `<0.66`: **14/90 healthy coast points false-relax**
  on the same walk (healthy STRUCTURE dips to 0.40; the wrong lock's
  pre-build STRUCTURE is 0.646 — the advertised 0.014 margin sits
  *inside* the healthy distribution).
- Z6 multi-cue: **0/90 false relaxes**; wrong lock caught at the t239
  gate (first gate scoring the wrong build; MED5 0.61 vs healthy-coast
  MED5 floor 0.63, τ=0.62 centred in the band). One call later than
  Z5's pre-build catch — unavoidable honestly: at the t238 gate the
  candidate (MED5 0.65, ST 0.646) is inside the healthy envelope, and
  the replay below shows the Z6 seeding prevents the wrong build from
  forming at all.
- Single-cue corruption matrix on real trace points: corrupting any
  one cue to 0.0 — healthy still holds, wrong lock still relaxes
  (all 5 cues). Bank-mode walk on traces: cat5 admits one legitimate
  progression keyframe (t49, distinct 0.17, median 0.83); sway frames
  t193–215 **never** admitted (median 0.68–0.83 but candidate-anchor
  distinctness 0.00); the admitted t49 keyframe initially false-held
  the wrong lock (its MED 0.638 vs slot-0 0.607) — the non-anchor
  ≥0.72 hold bar was calibrated from exactly this failure.

Keyframe bank: slot 0 frozen from the first verified motion-seeded
gated build, never overwritten. Admission requires gated candidate +
median ≥0.80 + mean ≥0.78 vs bank + slot-0 median ≥0.65 + distinctness
(fraction of candidate anchors with no bank anchor within one support
radius) ≥0.15, cap `max_keyframes=5`.

## Defect 1 — cat1 t26 outlier cone: exact root cause

The cone was **not** the common-fate component hull. It is the
rigidity **split-seam hull** in the Pure Memory panel: `rigidity_2d_test`
labels tracks by a principal-axis spatial bisection, so label 1 wraps
from the grooming head tracks to 4 frame-bottom-edge tracks; the
inspector drew a convex hull over that label set → translucent cone.
(Verified by elimination: fixing component grouping/rendering alone
left the image pixel-identical; the cone vanished only when the seam
hulls switched to alpha-shape rendering.)

Fixes at both layers:
- Grouping: `dorsal.analyze` rigidity split now recurses (Build I
  split once, so gradual velocity-gradient chains survived) and an
  MST-gap spatial split cuts sparse bridges (directive test 6,
  t26-pattern synthetic: head cluster + ramp chain + border cluster
  no longer share a component).
- Rendering: all hull sites (common-fate components + both split-seam
  sites) now use `_hull_coherent` alpha shapes (Delaunay triangles
  with circumradius ≤ 0.75·support), so any remaining sprawling set
  renders its true sparse support — at t26 the bottom-edge tracks now
  show as their own tiny triangle, with no fill claiming the blanket
  between.

Residual (honest): a velocity-homogeneous percolated component
through dense uniform places is still one component by the cf
definition (they genuinely move alike); no spatial chop was invented
to break it. The rendering no longer misrepresents it.

## Defect 2 — empty top (t19) / empty bottom (t81): exact root cause

The seeded region's statistics came from belief points only. At t18
the belief points cover only the grooming paw (bbox y125–223; head
still), the region centre marched (31,88)→(37,181), and the place-map
object frame followed the region: frame centroid (26,169), extent
204 → grid top at y≈67 → the head left the frame (probe-verified,
places ymin 68). t81 is the same mechanism mirrored (partial belief →
shrunk/shifted frame → ymax clipped ~126).

Fix — memory-verified seeding (directive §2): at a fresh motion seed,
the gate unions the belief points with **current-map places verified
against the keyframe bank** (`MemoryAttention.matched_anchors`:
best-entry greedy pairs, STRUCTURE-cosine ≥0.30, only when the verdict
median ≥0.60) before robust-keep/border-strip/region statistics. When
memory does not verify, nothing is added (honest prior behaviour).
Probe t19 after fix: region (51,145,274), n_pts 83 (37 belief + matched),
places ymin 14 (was 68) — head covered. t81 places now reach the bottom
edge. No junk places added to blank walls: expansion only adds places
already in the current map that match frozen memory.

## Rough boundaries — honest assessment

1. **Dense silhouette overlay:** the front-end DenseField/contour field
   exists at enrollment and the inspector already shows enrollment dense
   maps (panel 2) plus typed BOUNDARY edges between places. A *tracked*
   dense contour layer per frame would require retaining/computing the
   dense field on zero-Gabor tracked rebuilds — the runner deliberately
   doesn't carry it. Verdict: **future build**, not faked here; no
   smoothed lines were drawn. The sparse web's roughness is enrollment
   quantization (150 places), visible as-is.
2. **Salience-biased placement:** rejected. Grid-site coverage (Z5
   `coverage_fill`) deliberately protects low-texture interiors that
   feed STRUCTURE annulus sectors; contour places already arise from
   salient graph anchors within each grid cell. Biasing sites toward
   contours would trade interior enrollment for prettier outlines.

## Inspector polish

- Live `AttentionVerdict` in the summary (cue-abstention) panel:
  action, kf count/best/matched, median+mean, per-cue scores
  (· = abstained), reason. Visible in `cat1_xray_t0019/t0026`,
  `cat5_xray_t0239`.
- Banners fixed: cat5 Panel-3 `flags>0.5:…` wrapped; BOUNDARY
  `shown={…}` abbreviated (`coll/cocirc/amodal/bordown`) + wrapped;
  `channel_boundary_*.png` figure banner wrapped to ≤118 cols.
  Residual cosmetic (pre-existing, not in the directive list): the
  STRUCTURE typed-edges legend box in `channel_structure_cat5_t0239.png`
  extends past its axes.

## Visual walkthrough (every rendered image opened and inspected)

Replay: `inspect_channels.py --enable-z5` (26 files) + exact-frame
driver runs (cat1 t15/19/22/26/38/54/81 compares; cat1 full X-rays
t19/26/38; cat5 compares t51/238/239; cat5 full X-ray t239). All EXIT=0,
no step crashes.

- `cat1_compare_t0015` — tall belief box over head+paw grooming region,
  pink fg diamonds on the moving parts, places over the whole cat.
- `cat1_compare_t0019` — **defect 2 fixed**: places cover ears/head
  (top rows present); no empty 38% band. Web spans head→paw→blanket.
- `cat1_compare_t0022` — tight magenta box on head/paw; local seam blob
  only. (Lower blanket below the seeded region is sparser — gated
  design, noted residual.)
- `cat1_compare_t0026` — **defect 1 fixed**: tight belief box, orange fg
  cluster on the paw; the 4 bottom-edge tracks show as a tiny honest
  triangle at the frame edge; no cone.
- `cat1_compare_t0038` — pause frame: no belief box (honest), web stays
  centred on the cat, no uniform lattice collapse; attention hold
  med 0.81 kf=2.
- `cat1_compare_t0054` — tight muzzle box, places over head/body.
- `cat1_compare_t0081` — places now reach the bottom edge (**defect 2
  second instance fixed**); ego UNOBSERVABLE shown honestly.
- `cat1_xray_t0019/t0026/t0038` — attention line present and correct;
  Panel-3 flags + BOUNDARY shown banners wrapped, no overflow; t26
  motion/rigidity panels show local hulls only; t38 rigidity honestly
  abstains (no seam hulls when not split-ready).
- `cat5_compare_t0051` — belief box on the cat's back/side, places over
  the cat; attention hold med 0.84.
- `cat5_compare_t0238` — belief box over the cat, places on the cat;
  **no materialised (102,55) wrong cluster** (under Z6 seeding the
  sway false lock never forms; see calibration note).
- `cat5_compare_t0239` + `cat5_xray_t0239` — post-relax honest state:
  tracked=False, ego UNOBSERVABLE, places over the whole cat, attention
  line `hold kf=1 best=0 matched=129 med=0.80 … reason=verified`
  (the map scoring at this gate is the on-cat rebuild, not the trace's
  wrong build). BOUNDARY panel: total=1200, amodal_link=40,
  border_ownership=47 (typed edges over the cat).
- `channel_boundary_cat5_t0239` / `channel_boundary_cat1_t0026` —
  banners fit; places + typed edges on the animals.
- `channel_structure_cat5_t0239` — STRUCTURE typed edges over the whole
  cat (part_offset 929, bilateral 48, containment 10); no dead slots.

Honest residuals: (a) places are a sparse 150-node web — rough
boundaries are enrollment quantization, dense tracked segmentation
deferred (above); (b) gated-region builds leave below-subject blanket
sparser (t22/t54) — by design; (c) run-to-run LK nondeterminism makes
exact component formation at borderline frames vary (t26 components=0
in probe runs vs present in driver run) — rendering is now honest in
both cases.

## Tests

- Targeted (before replay): `test_z6_attention` (9) + `test_z5_fixes`
  (16) + `test_z4_flags` (10) + `test_new_cues` + `test_build_i` (14) +
  `test_closed_loop_z3` + `test_p6ext` — **76 passed**.
- Full suite (`pytest -q --tb=short`, once, on frozen code):
  **797 passed, 1 skipped, 4 xfailed in 2236.98s, EXIT=0**
  (788 passed at `5be62b9` + 9 new Z6 tests; zero regressions).
