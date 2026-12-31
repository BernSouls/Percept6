# X-ray channels — final render after I1–I7 (single SHA)

- **Invocation:** one `scripts/inspect_channels.py` run
  (`--tags cat1,cat3,cat5,white --out-dir
  docs/verification/xray_channels_postI`), targets overridden to
  {cat1:[15,26], cat3:[15,25], cat5:[15,51], white:[15,30]}
  (recorded in `meta.targets`; override reverted after the run,
  code TARGETS unchanged).
- **git_sha (meta):** `5ee5776` — every panel and stat in this
  directory from that one invocation. Zero mixed SHAs.
- **Files:** 68 (`ls | wc -l`): 64 panels (8 per frame × 8 frames:
  channel_boundary/colour/structure/surface, consensus, figure,
  lenses, nodes) + `channel_stats.json` + `index.html` +
  2 `t0_vs_tracked` (cat1_t0026, cat5_t0051).
- **BASIS_VERSION:** `v7` (unchanged through I1–I7).
- **dead_slots:** 1 entry — `cat1_t0026` z4 BOUNDARY[28]
  (std 0, pct_zero 100; identical to H7 render).
- **Suites at this HEAD:** curated set (parity h1/h5a, h3b/h3c,
  h6 shade, i1 strip, i3 enclosure, i4 dedup, periodic
  separation, m36, m58 dead-slots, z7a/z7c, R3/R4, commit3,
  commitA, inspect truth, wiring contracts, phaseB tracked):
  **113 passed, 3 failed — all pre-existing**
  (`test_m36_audit_fixes::
  test_regularity_is_periodicity_not_brightness_or_smoothness`,
  `::test_texture_richness_guards_absent_and_nonfinite_slots`,
  `::test_keypoint_variances_are_the_two_axes`; verified failing
  identically with 5f01590 production files via cp-toggle).
  The 2 stale-string failures from H7 and the wiring bundle-check
  failure were cured in I6 (test strings updated; bundles
  regenerated) — no failures remain from the I programme itself.

## Figure before → after (mask_frac / place_capture / dispute / filled)

Final @`5f01590` (H7 render) → **@`5ee5776`** (this render).
I-programme code changes between them: I1b strip alignment
(7bdae91), I4 provisional dedup (abf2556).  All other I items
were report-only.

| tag·t | @5f01590 | @5ee5776 (this render) |
|---|---|---|
| cat1·15 | 0.3831/0.420/3475/116 (seeds 87) | 0.3831/0.4200/3475/116 (seeds 87, strip 403) |
| cat1·26 | 0.4051/0.420/3506/1111 (seeds 75) | 0.4051/0.4200/3506/1111 (seeds 75) |
| cat3·15 | 0.4382/0.580/6325/460 (seeds 51) | 0.4383/0.5800/6325/463 (seeds 21 unique, strip 1) |
| cat3·25 | 0.4108/0.5067/4542/965 (seeds 92) | 0.4108/0.5067/4542/965 (seeds 92) |
| cat5·15 | coldstart_flood (pre-cap 0.5536, seeds 96, dispute 4139) | coldstart_flood (seeds 73 unique, dispute 4139) |
| cat5·51 | insufficient_seeds | insufficient_seeds (clusters [6,4,3,1], unchanged) |
| white·15 | 0.1842/0.6133/630/73 (seeds 111) | 0.1842/0.6133/630/73 (seeds 111) |
| white·30 | 0.2686/0.8267/462/142 (seeds 120) | 0.2686/0.8267/462/142 (seeds 120, strip 403) |

Reading: masks are identical at 4dp everywhere (I4 A/B proved
bit-equality pre/post dedup).  The only numeric movements are
(i) I1b strip counts (cat3·15 strip 15→1 pre-I1b→now; white·30
463→403; cat1·15 882→403) with filled +3px on cat3·15 as the
direct consequence, and (ii) I4 unique seed counts (cat3·15
51→21, cat5·15 96→73) — honest counts, same geometry.  White
control: delta 0.0000 on both frames (within ±0.02 trivially).

## t=0 supplement (I6 measurements, fresh full-builds, 150 places/tag)

Closed-loop t=0 is blank (figure abstains empty_candidates;
white kind_counts {} — enrollment precedes the first tracked
build).  Fresh full-build at t=0 is populated:

| tag | BOUNDARY[28] nz | SURFACE[30] med / pct0 / sd |
|---|---|---|
| cat1 | 10/150 | 0 / 0.753 / 25.91 |
| cat3 | 22/150 | 0 / 0.740 / 19.09 |
| cat5 | 33/150 | 0 / 0.753 / 26.86 |
| white | 8/150 | 0 / 0.647 / 25.69 |

No separate CurveComplex readout channel at t=0 (mats/geoms:
BOUNDARY/COLOUR/STRUCTURE/SURFACE only).  Stored
READOUT_SCALES["SURFACE"][30] = 68.78948212962425 vs live frame
SDs 19–27 — drift recorded, not refit (see carryovers).

## Known carryovers (exact file:line)

- CO-14 polar host frame (global centroid/R90 bins shift with
  distant objects) deferred to F4: `contours_ownership/polar.py:100-108`.
- SURFACE[30] scale unrefit since H6 disk pooling (no fit
  protocol in tree): `contracts/contracts.py:165`,
  `channels_placemap/placemap.py:454-458`.
- topo_code sentinel: codes 0–7 all allocated, no spare:
  `contracts/registries.py:1743`.
- CO-6 legacy `signed` tanh compression retained by design
  (raw log-odds carried alongside): `contours_ownership/ownership.py:177`,
  `contours_ownership/fragment_ownership.py:775`.
- BOUNDARY[26] z4 values are stale enrollment scalars by design
  (sign agreement vs enrollment 0.91–1.00; vs fresh full-build
  drops where ownership genuinely reversed) — consumers need a
  staleness/validity channel: `channels_placemap/placemap_readouts.py`
  BOUNDARY slots (~843-850), `_graph_flags` frame-free decode (~1354).
- BOUNDARY[28] death-by-drop reads as measured 0.0, not
  abstention, when the tracked sidecar population empties:
  `motion_ego_rigidity/tracking_view.py:207-259`.
- Enclosure barrier leak class (soft outline under strong
  texture; gap px near-zero in every source) — any future
  barrier needs a new source, fixture-first:
  `enclosure/enclosure.py:181-197`, `enclosure/interior_field.py:84`.
- cat5 coldstart flood is barrier-coverage, not threshold:
  0.45 cap untouched (`attention_memory/provisional_seeds.py`
  `PROVISIONAL_MASK_FRAC_MAX`).
- cat5·51-class split-survivor dominance abstentions
  ([6,4,3,1] of 14) recur; dominance_min untouched:
  `figure/figure.py:712` (cold-start branch).
- bg_tracks row duplication upstream of the I4 dedup
  (why (prev,curr) pairs repeat) uninvestigated:
  `attention_memory/provisional_seeds.py` (dedup at return site).
- 3 pre-existing m36 test failures (listed under Suites; fail
  identically at 5f01590).
- Learned Atoms programme queued next (Stages 0–4, after I7).
