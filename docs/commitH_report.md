# Commit H — final measurement report

HEAD `675c145` (G2) + this commit's doc/correction edits. Baseline
for before/after deltas: `ac6cb95` (branch base, pre-flatten
`matching/m70/` layout). Programme commits on this branch since the
R4 refit (`69eb81c`): F25–F28 `519f6e8`, pin sync `92c1c6a`,
Upgrade #3 evaluation `168efea`, G2 `675c145`, this H commit.

## Protocol

- `.cache` cleared before measurement (graph cache is
  content-keyed but code-blind; stale entries must not leak across
  code versions). Scoreboard builds used fresh per-version caches.
- Scoreboard/X-ray resolution 320px wide: the pre-flatten baseline
  enrollment OOMs at 480–640px in this 3.9 GB sandbox. Both versions
  measured identically (frame 15 = 8 cells: 4 videos × before/after).
  Raw JSON: `docs/verification/commitH_scoreboard_{before,after}.json`.
- Full suite: the monolithic run OOM-killed at 36% (exit 137) and
  `--forked` isolation invalidates everything (BLAS fork), so the
  suite ran **chunked** (12 files/process, pytest-timeout 180–240 s
  per test to convert pathological fixtures into reportable errors).
  5 tests deselected by exact nodeid (Gap 5). Totals below are the
  final-protocol union (superseded chunk rerun with deselects).

## 8-cell scoreboard (frame 15, 320px; before `ac6cb95` → after HEAD)

| cell | places | edges total | B contour kinds | B cue kinds | C contrast_step | S fold kinds |
|---|---|---|---|---|---|---|
| cat1 before | 150 | 4615 | 531 | 646 | 41 | 0 |
| cat1 **after** | 150 | 4771 | 229 | 971 | 120 | 115 |
| cat3 before | 151 | 4702 | 460 | 718 | 73 | 0 |
| cat3 **after** | 150 | 4755 | 209 | 991 | 114 | 45 |
| cat5 before | 153 | 4555 | 687 | 451 | 61 | 0 |
| cat5 **after** | 150 | 4707 | 89 | 1101 | 93 | 43 |
| white before | 155 | 4675 | 394 | 788 | 126 | 1 |
| white **after** | 150 | 4588 | 199 | 877 | 171 | 137 |

Coverage (places with ≥1 edge, any channel) = 1.000 in all 8 cells.

Reading the deltas: total edge volume is roughly conserved (the
TOP_K=8-per-place budget caps it). What changed is the *mix*:
- **B contour kinds down, B cue kinds up** (F27): unique-neighbour
  selection + per-kind reserves + geometric branches no longer
  returning early. Corner/junction/termination/border/amodal cues
  that were suppressed behind collinear/parallel/cocircular returns
  now fire (e.g. cat1 junction_link 364→555, border_ownership
  22→112; cat5 corner_turn 70→158). `contour_cocircular` nearly
  vanishes (78/59/84/71 → 1/0/0/1): under the elif precedence it
  fires only when collinear/parallel do not, and reserves prefer
  cue kinds for the remaining budget. This is the intended
  reallocation, but contour-recall proxies that count cocircular
  specifically will read lower.
- **C contrast_step up** in all cells (F26 local caps + F9 abstain
  plumbing): steps are no longer starved by the p75 cap alone.
- **S fold kinds 0→115/45/43/137** (F26 SURFACE local caps): the
  baseline emitted essentially no fold_step/surface_fold at this
  resolution; folded-surface evidence now registers.
- places ~150 everywhere both versions (PLACE_TARGET=150).

## X-rays (frame 15, after-version validity means)

Mean per-slot validity fraction (F9 masks; baseline predates them,
so no before-column exists):

| video | BOUNDARY | COLOUR | SURFACE | STRUCTURE |
|---|---|---|---|---|
| cat1 | 0.911 | 0.862 | 0.883 | 0.972 |
| cat3 | 0.926 | 0.874 | 0.894 | 0.972 |
| cat5 | 0.919 | 0.857 | 0.885 | 0.960 |
| white | 0.919 | 0.954 | 0.966 | 0.748 |

Caveats: flat grey noise (±3) and independent RGB noise now emit
**0 edges in every channel** (F25, pinned). Contrast-inverted
views keep frame stability via the shipped radial/polarity blend
(Upgrade #3 tensor candidate dropped — see Keep/drop).

## Full suite (chunked final protocol)

**1306 passed, 89 failed, 4 skipped, 5 xfailed, 5 deselected**
(87 live failures after regenerating wiring bundles in this commit,
which fixed the 2 bundle-staleness failures:
`test_bundle_check_exits_zero`,
`test_every_live_py_owned_exactly_once` — the latter also required
assigning `channels_placemap/geometry.py` in the mechanisms
manifest, done here). `periodic_strength == 0.0` verified on the
shipped `ConsensusConfig` default. `learned_atoms/v3_basis.py` and
`docs/verification/xray_2_5b/summary.json` untouched since
`f33f0fb` (diff empty).

Deselected (exact nodeids, Gap 5):
`test_build_r.py::test_residual_table_dense_vs_coarse`,
`::test_rigid_orbit_zero_false_splits`, `::test_hinge_split_clean`,
`::test_part_hull_mask_lowers_structure_drift`,
`::test_drop_part_observable_exactly_once`.

## The 15 gaps

1. **Gap #2 (all-invalid pair photo agreement) — CLOSED.** F9
   abstention semantics pinned by
   `test_all_invalid_pair_no_photo_agreement_gap2`; green in H run.
2. **Frame blend (_w_pol) pin stale vs R1 slerp.**
   `test_m70_v21_upgrades::test_frame_angle_blend_has_no_180_degree_jump_at_r_norm_012`
   fails its `[0,2π)`-monotonicity assertion: at the antipodal
   polarity tie the shortest-arc path wraps through 2π, so the
   represented angle is not monotone while circular continuity
   (the actual property) holds — the first two assertions pass.
   OPEN: rewrite assertion wrap-aware. (No full _w_pol sweep test
   exists beyond this pin; Commit D measurements stand.)
3. **Slot 27 vs 51 under both contrasts — OPEN.** Named carry-over;
   not investigated in this programme.
4. **`_graph_flags` F23 dedup — LANDED (R1 cells).** Revisit only
   under the recorded condition (hypot ≤ max(2.0, 0.1·support)
   dedup), not triggered.
5. **Slow deform fixtures deselected (5 tests, listed above).**
   `test_build_r` module fixtures run 20-frame `Stage1Runner`
   sequences whose `DeformGraph.step` scipy least_squares ground
   >10 min CPU each (py-spy verified) — code untouched by this
   programme (`deform.py` diff empty vs `168efea`; runner diff =
   coverage_fill removal only). They ERROR on 240 s timeout rather
   than completing; treat as unverified-by-H, not as failures.
6. **Suite infrastructure.** Monolithic `pytest tests/` OOMs in
   this sandbox (exit 137 @36%); `--forked` mass-fails (BLAS fork).
   Chunked protocol is required here; budget ~70 min wall.
7. **l7/l8/l9/l15b flag suite — 20 pre-existing failures.**
8. **l11/l13/l15a flag suite — 10 pre-existing failures.**
9. **rw_fb_logratio flag suite — 18 pre-existing failures.**
10. **z4/z7/z8 phase suites — 18 pre-existing failures**
    (z4_flags 7, z7b 1, z7c 1, z7g 2, z7h 1, z8a 2, z8b 2, z8d 2).
11. **m70 synthetic pair — pre-existing at HEAD (verified):**
    `test_single_outlier_dim_does_not_collapse_channel`,
    `test_refine_rollback_keeps_pairs_and_affine_in_sync`.
12. **Refit pin staleness (2 pins):** `test_build_m::test_hygiene_invariants`,
    `test_build_n::test_structure_temperature_pinned` assert
    pre-refit literals (same class as the fitted-literals sync
    `92c1c6a`, which closed the m70_v23 instance). OPEN: sync or
    convert to range assertions.
13. **Misc pre-existing failures (12):** build_a1 junction sentinel,
    build_a2 cluttered-border (verified failing at pre-G2
    `168efea`), build_c1 real stability, build_f2 border gate,
    build_o surface-abstain (verified pre-G2; tiny fixture now
    under PLACE_MIN), build_p ×2, build_s reslice, build_u ×2
    (`aniso_meta` kwarg drift since `f33f0fb`), commitA panel
    labels (verified pre-G2), closed_loop_z3 ref2d, build_m36
    regularity, new_cues ×2 (common_fate_pause, ref2d_refresh).
14. **coverage_fill flat-region assertion — pre-existing:**
    `test_coverage_fill_reaches_low_texture_region` gets 2 places
    in the flat region (< 3 asserted), identical at HEAD before
    G2's parameter removal. The fill behaviour itself is the sole
    path now; the count shortfall is a selection-quality gap.
15. **F25 both-flat consequence (documented behaviour):** pairs of
    MAD-flat places emit nothing in *any* channel, including
    COLOUR contrast steps between two flat interiors — a step
    fires only where at least one anchor carries texture energy
    (typically at the region boundary). Accepted: flat interiors
    are noise-dominated by construction of the floor; noted here
    because it bounds step recall inside large uniform regions.

## Corrections recorded in H

- **Tensor-frame harness sign (Upgrade #3):** the harness paired
  R(+25°) tf/dphi, but cv2.getRotationMatrix2D(+25°) rotates by
  −25° in atan2(dy,dx) convention (probe-verified). Corrected
  radial rot25 = 111 matches, jumps 0.027 — the candidate's one
  clear synthetic win was a pairing artifact. Eval doc and harness
  fixed here; DROP decision stands (video TPR regression) and is
  strengthened. See `docs/tensor_frame_eval.md`.
- **Manifest ownership:** `channels_placemap/geometry.py` assigned
  to folder 07 (was unassigned; bundle check + ownership test now
  green).

## Keep / drop summary (whole programme)

| item | verdict | basis |
|---|---|---|
| R4 polish (hist8_soft centre alignment, validity holes) | KEEP | refit `69eb81c`, pins green |
| F25 energy floors + MAD flat suppression | KEEP | flat noise 1190→0 edges/ch; chart/cat1 recall preserved |
| F26 step-threshold reconciliation (COLOUR floor 8, SURFACE local caps) | KEEP | discriminating pins; fold/step counts up (scoreboard) |
| F27 unique-neighbour TOP_K + reserves + no-return cues | KEEP | cue recall up in all cells; contour share down by design |
| F28 actual enclosure + mirror-axis abstention | KEEP | pins; NaN abstain on isotropic clouds |
| Upgrade #3 pooled tensor frame | **DROP** | video TPR 0.698 < 0.706 (keep-rule fail); rot25 win = pairing artifact (H correction) |
| tensor_pol variant | **DROP** | pooled TPR 0.700 < radial 0.703 |
| G2 cleanup (F29–F33, geometry_3d) | KEEP | bit-identical PM+edges hashes (chart/cat1) |
| F32 fields-cache / polar-stencil perf | DEFERRED | cannot prove bit-identical in risk budget; normalize-once landed |
| F33 build_place_map stage split | DEFERRED | 800-line body extraction risk > readability gain under bit-identical gate; Di Zenzo helper + slot constants landed |

Programme complete: A–H + R1–R4 + F9/U4/refit + F25–F28 +
Upgrade #3 (evaluated, dropped) + G2, all pushed. Remaining open
work is exactly the 15 gaps above, of which #2, #12, #14 are
small test/selection fixes and #5 is a fixture-performance issue
in untouched motion code.
