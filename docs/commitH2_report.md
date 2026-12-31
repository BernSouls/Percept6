# Commit H2 — post-H fixup + channel X-ray renders (2026-12-31)

Base `0c4891b` (Commit H) on `arena/ef3fc38b-percept6`. Scope: the
H-verified selection/emission balance bugs in
`channels_placemap/continuity.py` only. `fixed_features/` and
`contours_ownership/` code untouched (their generated mechanism
bundle docs under `docs/mechanisms/` regenerated mechanically by
`scripts/build_wiring_bundles.py`, as in H). Untouched per standing
instructions: `_view_precompute`, `V2_*`,
`learned_atoms/v3_basis.py`, `docs/verification/xray_2_5b/summary.json`,
and the old `docs/verification/xray_channels/` renders.

## Fixes

1. **Harness SyntaxError** (`docs/tensor_frame_eval_harness.py`):
   premature `"""` close removed; `python3 -m py_compile` passes.
2. **BOUNDARY contour starvation**: `"termination"` removed from
   `_SELECT_RESERVE_KINDS["BOUNDARY"]` (it consumed a reserved slot +
   neighbour on 150/150 places; Build A3 demotes it and the global
   15% cap still bounds it). Reserves are now contour-first —
   collinear (x2), cocircular, parallel_edge, junction_link,
   corner_turn, border_ownership, amodal_link — under a reserve cap
   of 7 (`_SELECT_RESERVE_CAP`), so neither family monopolises TOP_K.
   `_select_unique_rows`'s reserve loop now honours
   `r[2] not in used_nbrs` (previously a reserve could share the
   long-range reserve's neighbour); same check added to
   `_select_structure_rows`'s typed loop.
3. **Cocircular emission**: the mutual-tangent path dropped in the
   F7 rewrite is restored with three guards — chord
   `min(ca,cb) >= 0.25`, tangent straddle about the chord, or
   same-sign curvature corroboration (>= CURV_MIN both ends) for
   same-side offsets. F7's rejected case (parallel tangents, no
   curvature) stays rejected; `test_F7_*` pin passes.
4. **STRUCTURE adjacency/radial wipeout** — root cause was
   amplitudes, not only selection: candidate rows for adjacency were
   0–34 per view pre-fix. The legacy absolute gate `gap_n <= 0.35`
   is unreachable at current anchor spacing (nearest-neighbour floor
   ~0.40 gap_n on cat5/white: median NN 30.0px / 15.5px vs support
   71.6px / 27.8px). Adjacency locality is now scale-relative
   (`adj_gap_max = clamp(1.5 x median-NN gap_n, 0.35, 1.0)`, legacy
   0.35 default for direct calls); `part_offset` is its exact
   complement. The F25 both-flat gate in `_emit_structure` now
   applies only on degenerate all-flat views (>= 95% flat places;
   preserves the flat-noise pin) — mixed views emit geometry kinds
   for flat-region pairs. `adjacency`/`radial_layout` join the typed
   reserves in `_select_structure_rows` (two slots each) alongside
   `containment`/`bilateral_symmetry`. F28 real-enclosure containment
   and the NaN mirror-axis abstention are unchanged (white
   bilateral_symmetry remains 0 by design).
5. **`_ray_far` stale gate**: `rs[_j] >= 0.45` removed from STRUCTURE
   candidate generation so F28's enclosure test judges pairs with
   `r_hi < 0.45`. Honest note: measured effect on the cats is small
   (containment edges with r_hi < 0.45 were 111–135 pre-fix via
   local/feature candidates, 102–124 post-fix under the rebalanced
   reserves) — the gate was a stale pre-F28 proxy, not the
   containment bottleneck.
6. **F25 both-flat COLOUR refinement**: the both-flat skip in
   `_emit_colour` is now gated on `dE < COLOUR_STEP_MIN_LAB`, so a
   solid flat red↔blue step emits `contrast_step` while flat noise
   (Lab differences below the floor) stays at zero. Pinned both ways.

## Scoreboard (320px, frame 15)

Raw JSON: `docs/verification/commitH2_scoreboard.json` (same schema
as H plus per-slot validity). PMs reused from the post-H cache
(placemap code untouched by this commit); geometries recomputed.

| cell | places/edges ac6cb95 → 0c4891b → H2 | B-contour | B-cues | C-step | S-fold |
|---|---|---|---|---|---|
| cat1 | 150/4615 → 150/4771 → 150/4769 | 531 → 229 → **576** | 646 → 971 → 622 | 41 → 120 → 120 | 0 → 115 → 115 |
| cat3 | 151/4702 → 150/4755 → 150/4755 | 460 → 209 → **538** | 718 → 991 → 662 | 73 → 114 → 114 | 0 → 45 → 45 |
| cat5 | 153/4555 → 150/4707 → 150/4699 | 687 → 89 → **469** | 451 → 1101 → 711 | 61 → 93 → 93 | 0 → 43 → 43 |
| white | 155/4675 → 150/4588 → 150/4586 | 394 → 199 → **425** | 788 → 877 → 641 | 126 → 171 → 171 | 1 → 137 → 137 |

Coverage 1.000 in all cells. Kind-level (H2 vs ac6cb95 baseline):

- cat1: collinear 319 (315), cocircular 94 (78), parallel 163 (138),
  border_ownership 46 (22), corner 150 (124), junction 421 (364),
  amodal 0 (0 rows emitted), termination 5 (136, A3 demotion);
  adjacency 294 (349), radial 283 (230), containment 164 (new F28),
  bilateral 58 (31), part_offset 401 (590).
- cat3: collinear 314 (245), cocircular 64 (59), parallel 160 (156),
  bo 53 (52), corner 148 (94), junction 390 (423), amodal 63 (7),
  term 8 (142); adjacency 299 (390), radial 290 (270),
  containment 154, bilateral 83 (77), part_offset 374 (471).
- cat5: collinear 270 (473), cocircular 62 (84), parallel 137 (130),
  bo 66 (17), corner 155 (70), junction 455 (247), amodal 27 (0),
  term 8 (117); adjacency 300 (322), radial 286 (233),
  containment 150, bilateral 47 (130), part_offset 417 (539).
- white: collinear 273 (169), cocircular 33 (71), parallel 119 (154),
  bo 92 (44), corner 189 (148), junction 334 (443), amodal 0 (0),
  term 26 (153); adjacency 304 (228), radial 213 (170),
  containment 175, bilateral 0 (54; NaN mirror abstention),
  part_offset 508 (788).

No kind is wiped out on any video (exceptions are emission-absent at
baseline too: amodal on cat1/white; bilateral on white is the F28
abstention). Edge volume is conserved (TOP_K=8); the mix is now
contour+cues balanced instead of cue-dominated.

### Per-slot validity drivers

Channel means unchanged vs H (placemap untouched): cat1
B0.911/C0.862/S0.883/T0.972; cat3 B0.926/C0.874/S0.894/T0.972; cat5
B0.919/C0.857/S0.885/T0.960; white B0.919/C0.954/S0.966/T0.748.

- **White STRUCTURE 0.748**: slots 7–10 valid on only 47.3% of
  places, slots 11–14 on 60.7%, slots 15–22 on 74.0%, slots 4–6 and
  23–26 at ~0.78–0.79 (slots 0–3 fully valid). The extended
  histogram groups (7+) abstain at places with too few landmarks on
  the low-texture white object — place-level abstention, mirrored
  in slot groups.
- **Cat COLOUR ≈0.86**: broad place-level abstention across all
  slots (means 0.55–0.98 per slot); worst slots 32/33 (~0.55) and
  46/47 (~0.55), slot 60 (~0.69–0.73), slots 0/1 (~0.81–0.84).
  Same pattern family in BOUNDARY/SURFACE (slots 16/23 ~0.55).

## Tests

New `tests/test_postH_fixup.py` (11 pins): BOUNDARY reserves
(contours reserved, termination fill-only), reserve-loop
unique-neighbour, STRUCTURE typed reserves ×2 with used-neighbour
skip, cocircular mutual-arc + same-side curvature corroboration +
F7 chord guard, F28 enclosure at r_hi=0.30, scale-relative adjacency
threshold, F25 flat step-vs-noise both ways, pipeline discs
containment + solid-halves contrast_step. Against pre-fix
`0c4891b` continuity, 6 of 11 fail (the discriminating pins); the
rest are guard/sanity pins passing both ways by design.

Affected fast suites run (post-fix): postH 11/11;
`test_remediationF25_F28` + `test_remediationG2_cleanup` +
`test_z5_fixes` + `test_build_a3_*` + `test_build_c2_structure`
54 passed, 1 failed (`test_coverage_fill_reaches_low_texture_region`
— pre-existing, fails identically at `0c4891b`, H gap 14);
`test_commitB_selection_masks_scale` + `test_commitE_ownership_vectors`
+ `test_postH_fixup` 38/38; `test_m70_continuity` +
`test_m70_audit_fixes` + `test_m70_contracts` + `test_m70_hygiene`
65/65; m70 v2 synthetic group 55 passed, 1 skipped, 2 failed
(`test_refine_rollback_*`, `test_single_outlier_dim_*` — both fail
identically at `0c4891b`, the known pre-existing m70 pair);
`test_wiring_contracts` 6/6 after bundle regen. The 5 slow
`test_build_r` deform fixtures remain deselected per instruction.
No full-suite run (per instruction).

## X-ray renders

`scripts/inspect_channels.py` rendered per tag (TARGETS patched to
frame 15 for all tags via wrapper; script defaults are
cat1 [15,...], cat3 [25,...], cat5 [51,...], white [10,...]) into
**`docs/verification/xray_channels_postH/`** (old
`xray_channels/` untouched): for each of cat1/cat3/cat5/white at
t0015 — `channel_boundary_*`, `channel_colour_*`,
`channel_surface_*`, `channel_structure_*`, `lenses_*`, `nodes_*`
(24 required PNGs) plus consensus/figure/index/channel_stats.json.
All 32 PNGs verified non-empty (215 KB–1.3 MB, decodable,
non-constant). Visually inspected: `channel_boundary_cat1_t0015.png`
(collinear 312, cocircular 89, corner 155, parallel 158, bo 85,
junction 369, amodal 29, termination 3 — contour kinds trace the
silhouette/stripes), `channel_boundary_cat5_t0015.png` (collinear
294, cocircular 58, corner 160, parallel 142, bo 115, junction 365,
amodal 62, termination 4), `channel_structure_white_t0015.png`
(adjacency 258, radial 277, containment 148, part_offset 469,
bilateral 0). Render counts are at the script's native
resolution/Z4 tracked-map protocol, hence differ numerically from
the 320px scoreboard.

## Keep / drop / next

- Keep: all six fixes above. Contours and cues are simultaneously
  healthy; STRUCTURE specific kinds (adjacency/radial/containment)
  coexist with the generic part_offset fallback; F25 noise silence
  preserved with solid flat steps restored.
- Known residuals (not in this commit's scope): cat5 collinear
  270 vs baseline 473 (healthy but down; junction share up);
  white cocircular 33 vs 71; white bilateral 0 (by-design
  abstention); validity slot abstentions above are readout-side
  (placemap), addressed only by the future fixed_features audit.
- Next (separate commits, per instruction): `fixed_features/`
  audit, then `contours_ownership/` audit.
