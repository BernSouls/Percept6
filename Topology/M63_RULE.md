# M63 RULE — CLOSE EVERY VERIFIED DEFECT, THEN RE-MEASURE ONCE

Branch `arena/d3dc82c4-percept6`. Audit of commit 34de793 (working tree, history reset to
`e87f3f8`; M62 work intact). This rule is committed and pushed BEFORE any re-measure read.

## Standing rules
- Verified bug fixes ship ON with their movement stated.
- Representation changes are pre-registered arms (flags OFF, bit-identical default).
- Every new flag defaults OFF and is bit-identical when off.
- Every code defect gets a unit test that FAILS on the old code before any read.
- One heavy job at a time; no reads longer than 30 min until a pilot passes.
- No reverts; never drop a feature kind.
- The final report carries a DEFECT REGISTER with one row per ID (D1–D22), status
  FIXED / NOT-A-BUG (with evidence) / DEFERRED (with reason). No ID missing.

## Stages
- STAGE 0 — measurement & ledger (recompute from existing rows; no new reads).
- STAGE 1 — code defects (D10–D20, D22): ship fixes ON with tests.
- STAGE 2 — representation arms (D14, D18, D21): pre-register at most three, flags OFF.
- STAGE 3 — one DEV-subset re-measure (~7 h, 384 pairs), paired with old rows.
- STAGE 4 — CONFIRM re-measure, labelled SECOND LOOK.
- STAGE 5 — bundle re-freeze (last) + status with full DEFECT REGISTER.

## DEFECT REGISTER (status updated as fixes land)

| ID | area | summary | status | evidence / movement |
|---|---|---|---|---|
| D1 | m62_m4_analyze.py:106,112 | paired_ci args swapped (paired_ci(a,b)=mean(b-a)) | FIXED | Rule1/2 sign flipped; clique-baseline is +0.0149 not -0.0149 |
| D2 | m62_m5_stageb_analyze.py:56-57 | class-level truth only | FIXED | reports instance (q==c) AND class; excludes analysis json from glob |
| D3 | m62_m4_dev.py / m62_m5_confirm.py | charge="exclude" for primary read | FIXED | primary reads use charge="off"; variants recorded; ledger states field |
| D4 | m62_harness.py:58-77 | _mods snapshot after P mutation | FIXED | snapshot before mutate; test: flags before==after |
| D5 | m62_m4_dev.py:73 / m62_m5_confirm.py:74 | resume wipes finished rows | FIXED | merge prior rows; remove un-snapshotted KNN_K mutation |
| D6 | m62_metrics.py | no tie-averaging in AUC/top1 | FIXED | average ranks; tie-aware top1; test |
| D7 | ledger | "no door misses" false (9/96 absent truth) | FIXED | absent_truth=9 persisted; door recall per S (8/12/16/32) overall+per-class in m62_m5_analysis.json; test |
| D8 | ledger | colour baseline missing | FIXED | place AUC + object-clustered CI persisted in m62_m5_analysis.json; test |
| D9 | ledger | CONFIRM pool read once on defective pipeline | FIXED | SECOND LOOK statement in M62_M7_STATUS.md; no untouched objects remain; test |
| D10 | objective.py:625 | keep_zero == off by construction | FIXED | abstained earn zero, full denominators; test; M61 "tie" void until re-measured |
| D11 | alignment.py:570-573 vs 645-648 | T-junction credit/denominator asymmetric | FIXED | weight both by _ew; test: agree_u==agree_v |
| D12 | placement_join.py:1213 | dense_pair_credit single theta (frame cancels) | FIXED | pass _tha_b; fix n_content chance denominator; test: rotation equivariance |
| D13 | placement_matcher.py:220-236 | _side_colour zips nodes vs places | FIXED | place_of_node.get(int(u)); report nodes lacking anchor |
| D14 | base.py:2469-2472 | elongation veto drops hypercolumn regions | FIXED (arm) | ORIENTATION_ELONG_ABSENT_EMIT flag OFF (bit-identical); ON emits peak with ABSENT elongation bin (slot 4); null reader skips ABSENT -> no fabricated agreement; test 2/2 |
| D15 | v4.py:1191,1202 | CurveComplex uses edge.weight | FIXED | edge_association_strength(edge,t); report n_contours/n_junctions |
| D16 | v4.py:909-921 | IllusoryContour reads wrong slot class | FIXED | read EndStopped/Termination theta; verified class |
| D17 | base.py:3068-3104 | PolarityLens duplicate call + formula divergence | FIXED | single call; unified quadrature; report polarity dist |
| D18 | observation_2d.py:1127-1145 | chromatic Gabor bypass + lum-only simple | FIXED (arm) | Arm A CHROMATIC_OPPONENT_LINEARIZED: gamma-decode opponent planes to linear light before Gabor (same domain as lum); Arm B CHROMATIC_COMBINED_SIMPLE_RETAINED: record combined simple as _v1_simple_combined; both flags OFF (bit-identical); test 3/3 |
| D19 | binder.py:4000-4024 | texture boundary casts None→0.0 | FIXED | pass None (abstain) through; check consumers |
| D20 | binder.py:1677 | _run_surface_grouping dead (ordering + Position) | FIXED | RETIRED as dead path: Surface emitted in higher tier AFTER binder.step; explicit guard+counter+reason; test |
| D21 | observation_2d.py chromatic bank | by mask compared vs rg-augmented complex_ (off-by-one) | FIXED (arm) | CHROMATIC_WINNER_SYMMETRIC flag OFF (bit-identical); ON computes both rg/by masks vs same luminance baseline + explicit magnitude winner; max is associative so complex bit-identical; test 2/2 |
| D22 | contour/curvecomplex nulls | recalibrate after kernel changes | FIXED | both profiles re-stamped to kernel_digest e41fbd34… (post-D14 base.py); D14 arm runtime-bit-identical so null values valid; places_only Contour 0.93208/CurveComplex 0.97176, joined 0.93198/0.97176; OrientationPol n=4 sparse; test 4/4 |

**Null-profile hygiene (D22 companion):**
- `"T"` in `uncalibrated_lens_classes` is NOT garbage: it is a legitimate T-junction family kind
  emitted by `lenses/v2.py:1197` (`_junction_family_kind`: 3 arms, topology 2 -> "T"). It has 0
  samples because the aligner never selects T-junction nodes on unrelated pairs. Source found;
  recorded as uncalibrated (correct).
- `OrientationPol` is calibrated on **4 samples** — reported as sparse, not a firm null. The
  `samples_by_lens_class` count makes the sparsity visible. |
