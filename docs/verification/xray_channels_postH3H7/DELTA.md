# X-ray channels — final render after H1–H7 (single SHA)

- **Invocation:** one `scripts/inspect_channels.py` run
  (`--tags cat1,cat3,cat5,white`), targets overridden to
  {cat1:[15,26], cat3:[15,25], cat5:[15,51], white:[15,30]}
  (recorded in `meta.targets`); 66 files written.
- **git_sha (meta):** `5f01590` — every panel and stat in this
  directory from that one invocation. Zero mixed SHAs.
- **BASIS_VERSION:** `v7` (unchanged through H1–H7).
- **dead_slots:** 1 entry — `cat1_t0026` z4 BOUNDARY[28]
  (std 0, pct_zero 100 on that tracked build; full builds alive).
- **Suites at this HEAD:** curated H1–H7 set (parity h1/h5a,
  h3b/h3c fixtures, h6 shade fixture, periodic separation,
  m36/m58/z7a/z7c, m70/R3/R4, provisional/commit3, inspect truth,
  commitA): **90 passed, 2 failed — both pre-existing, verified**
  (`test_inspect_channels_truth::
  test_surface_readout_slot_mapping_anchor` — stale source-string
  assert, absent at HEAD~H4b too;
  `test_commitA_audit_fixes::
  test_panel_surface_labels_follow_surface_lum_only_mode` —
  label string absent pre-H4b too). No new failures.

## Figure before → after (mask_frac / place_capture / dispute / filled)

E4 baseline @`2234034` → H3a baseline @`635d04b` (post-H1/H2:
`d3217d8` act_col parity + `3231c96` figure_diag) → **final
@`5f01590`** (this render):

| tag·t | E4 @2234034 | H3a @635d04b | final @5f01590 |
|---|---|---|---|
| cat1·15 | 0.0681/0.107/396/19 | 0.0681/0.107/396/19 (seeds 53) | **0.3831/0.420/3475/116** (seeds 87, fill_add 64) |
| cat1·26 | — | 0.3985/0.413/3314/780 (seeds 51) | 0.4051/0.420/3506/1111 (seeds 75, fill_add 868) |
| cat3·15 | 0.4378/0.580/6314/459 | 0.4378/0.580/6314/459 (seeds 51) | 0.4382/0.580/6325/460 (seeds 51) — enclosure leak unchanged (carryover) |
| cat3·25 | — | 0.4458/0.533/5714/1063 (seeds 65, torso-band 0.00) | 0.4108/0.5067/4542/965 (seeds 92, torso-band 0.92) |
| cat5·15 | 0.0 coldstart_flood/4139/1253 (seeds 96) | identical | identical (pre-cap 0.5536, seeds 96, pre_cap_filled 1253) — honest abstention |
| cat5·51 | — | insufficient_seeds | insufficient_seeds (0 seeds) |
| white·15 | 0.1799/0.607/—/70 | 0.1799/0.607/758/70 (seeds 64) | 0.1842/0.6133/630/73 (seeds 111) — control within ±0.02 throughout H3–H6 |
| white·30 | — | 0.2686/0.827/461/142 (seeds 120) | 0.2686/0.8267/462/142 (seeds 120) |

Changes landed H3–H6 visible above: H3b enclosure-parallax
arbitration (cat1·15 mask 0.068→0.383), H3c provisional coverage
union (cat3·25 seeds land on torso; white seeds 64→111 with
capture unchanged), H4b carried-bbox funnel (white·15 funnel
full_in_bbox 76 / z4 107; pre-H4b read 0) + bo+/bo− boundary
flags (white·15 z4 bo− = 64, t30 bo− = 69 — visible signed
readouts the old legend hid), H5a Weber floor 0.02 (white·15
consensus luminance_only 1083 live; zero-flow recompute measured
2560→1695), H6-1 disk-pooled shade floor (below).

## SURFACE[30] — full-map vs Z4-tracked (separately)

Full builds (uniform place map): cats med 0, pct_zero
74.0–79.3% (E4 baseline was 81–86% — disk floor admits more real
fur shading, calibrated frac(q>floor) cat1 0.21→0.27); white·15
med 60.54 / pct_zero 22.7% (E4: 71.56 / 16% — disk floor ×1.18
gates slightly more backdrop, still cleanly separated); white·30
full med 0 / pct_zero 67.3%.
Z4 tracked builds: cats pct_zero 68.0–76.0%, med 0; white·15
med 49.07 / pct_zero 32.0%; white·30 med 0 / pct_zero 58.0%
(tracked readouts are retained-build values; anchors move,
readouts rebuild only on new builds — property noted, not a
regression).

## White wing + bilateral_symmetry (H4a verdict, confirmed here)

H4a (`44a0e97`, report-only): the white·15 rightward wing is
legitimate tracked coverage-web anchors (≤4px from enrollment
anchors; flat honest readouts on blank wall), and
`bilateral_symmetry=0` is the F28 NaN mirror-axis abstention
(cloud anisotropy >0.5, core-only 0.890 — removing the wing
raises anisotropy), not a bug or threshold issue. Final render
confirms the same state: white·15 figure bbox [39,28,95,87] and
mask 0.1842 identical to H4a measurement; no threshold was
touched for either.

## Known Carryovers

1. **Enclosure barrier-source quality** (H3d): cat3·15 enclosure
   leaks through `edge≈0` junction segments (189/490 boundary px
   edge<0.3); all κ/λ/dilation/dispute_enc_min sweeps rejected
   with capture trades. Needs a new enclosure programme.
   cat5·15 `coldstart_flood` (blinds/tile enclosure flooding,
   seeds clean on torso) stays honestly abstained; 0.45 cap
   untouched.
2. **Junction topo=0 distinct code** (H6-2): emitted irregular
   multi-arm junctions (cat3: 6, n_arms 6–25; white: 0) share
   quantised topo 0.0 with the never-emitted pass-through
   meaning. Codes 0–7 all allocated in [0,8); distinct code
   requires registry+quantiser+consumer+refit schema step.
3. **READOUT_SCALES["SURFACE"][30] refit** (H6-1): literal
   68.789 fitted under the box-pooled floor; disk floor shifts
   slot-30 distribution ~10–15%. No fit protocol/dataset in
   tree to refit honestly.
4. **Oriented-NMS ridge programme** (H5c): prototype measured
   (−60% ridge width on real lum maps) but not wired — walls
   consume pooled width directly; needs own typed map +
   consumer migration.
5. **periodic_strength** stays 0.0 (H5b: suppression retypes
   MULTI→COLOUR_ONLY on cat5 blinds, TEX clutter untouched;
   raw decoupled consumers verified).
6. **CO-6/7/13/15**: no in-tree definition under those labels;
   unverifiable in-tree (searched code/contracts/docs). CO-14
   verified still deferred/unchanged.
7. **docs/mechanisms/ bundles stale** @`a3b9a33` (pre-H1).
8. Pre-existing test failures (verified, not H1–H7 regressions):
   the 2 in the suite summary above, plus the long-standing set
   recorded in `xray_channels_postAudit2/DELTA.md`.

Cache/Schema per change: H1a Cache YES/Schema NO; H2 NO/NO;
H3b NO/NO; H3c NO/NO; H3d/H3e/H4a report-only; H4b NO/stats-only;
H5a Cache YES (dense key)/Schema NO; H5b/H5c report-only;
H6-1 NO/NO; H6 report-only. BASIS_VERSION v7 throughout.
