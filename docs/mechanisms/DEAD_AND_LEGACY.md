# Dead & Legacy Registry (Stage 1)

> Verified against live code at HEAD `0da90bd`. "Dead" = no live production caller / retired by design; "legacy" = live but superseded-shaped. Do not delete without checking the pin tests named.

## Deleted / Retired (history, do not resurrect blindly)

| Item | Where | Status |
|---|---|---|
| v2 compact descriptor (`READOUT_DIMS_V2`) | `matching/m70/contracts.py:78-81` | **DELETED** (Part 3). `descriptor_version` plumbing kept, only `"v1"` valid. Width checks `==8`/`==17` elsewhere = legacy stubs. |
| Binder (`orchestration/binder.py`) | `graph/build.py` docstring | Deleted; minted ~500k typed edges/view (~98% discarded). m70 reads anchors + node_positions only. |
| `geometry_ops` dead helpers (`axial_wrap`, `axial_mean`, `assoc_pair_geometry`, `footprint`, `containment_values`) | `matching/m70/geometry_ops.py` docstring | Removed Part 2C-GEO (no production caller). `size_ratio` sole survivor. |
| EMA link rule for CurveComplex | `perception/complex_links.py` docstring | Replaced by one-step geometry (EMA 0.0-on-first-frame → singletons; weighted → graph-swallowing). |
| Z5 STRUCTURE-only relax rule (<0.66) | `p6ext/memory_attention.py` docstring | Replaced by multi-cue median rule (0/90 false-relax vs 14/90). |
| Symmetric log-odds ownership fusion | `p6ext/figure.py` `_fuse_gain` docstring (Z7f) | Replaced: enclosure unipolar-positive, consistency clipped ±0.95. Old "orange glow" 0.50 plateau = this bug. |
| Runner opt-in flags (`enable_l7_full_guards`, `enable_cf_smoothing`, `enable_robust_belief_bbox`, `enable_local_ordinal`, `enable_ref2d_population`, `enable_motion_gated_places`, `enable_figure_gain`, `enable_persist_ego_exclusion`, `enable_anisotropic_kp`, `enable_instant_cut_set`, `enable_l9_static_readmit`) | `p6ext/runner.py:941+` | **Params deleted** (Part 4); now unconditional sole paths. Passing them = TypeError by design. |
| Chamfer enclosure (Z7f/Z7g) as figure path | `perception/interior_field.py` vs figure slice | Superseded by screened-Poisson (Z7h) in figure; chamfer remains for `interior_field_for` consumers. "Mondrian box shadows" retired. |

## Unwired / Dark (exists, deliberately not live)

| Item | Location | Gate |
|---|---|---|
| `tier_agreement` | `matching/atoms/v3_basis.py:879` | Report-only (Phase-E STOP). Scripts reference it; no production wiring. |
| Learned atoms package | `matching/atoms/__init__.py:9` | `learned_atoms = False` until Prompts 2-6 gates. |
| Keypoint lens | `lenses/keypoints.py` docstring | DARK (1.08-1.48px localisation vs 0.50px gate). |
| Periodic suppression lever | `p6ext/consensus.py:159/:382` | `periodic_strength=0.0` both sites (Cleanup-4/4b; enabling floods IoU 0.542→0.340). |
| Chroma-diff variant | Cleanup-3 (rejected) | Measured 0.514 vs 0.542 — not shipped; `_activity_col_both` is live. |
| Border-ownership occlusion edges | `matching/m70/dorsal.py` `occlusion_order_cue` | `bo_sign=None` default = OFF. |
| `ego.split_tracks_bg_fg` | `p6ext/ego.py:276` | Legacy test-only helper; canonical splitter is `fg_split.split_bg_fg` (06). |
| BO_WEIGHTS reserved keys (`enclosure`, `convexity`, `symmetry`) | `parameters/_text.py` (via interior_field docstring) | DEFINED but never consumed. |

## Duplicate / Divergent Constants (audit flags)

| Constant | Sites | Note |
|---|---|---|
| Chain min polyline | `perception/chain_polylines.py:40` (=3) vs `parameters/_text.py:51` (=8) | Two consumers, two values — do not "unify" blindly. |
| Gabor params | `parameters/_text.py:317-333` vs `contour_field.py:89-97` mirrors | Mirrored via `_p()` lookups; drift risk if `_text` changes without mirror check. |
| Enclosure work size | `INTERIOR_WORK_SIZE=64` (`_text.py:501`) vs `_SP_WORK=128` (figure.py:799) | Deliberately different paths (chamfer vs Poisson). |
| Dims 58/61/33/29 | `contracts.py:74-86` (source) + placemap aliases :92-95 | Aliases documented as mirrors of the contract. |

## Superseded Scripts (provenance only)

| Script | Superseded by | Note |
|---|---|---|
| `make_z8d_scoreboard.py`, `make_z9_scoreboard.py` | `make_z95_scoreboard.py` | Z9.5 = corrected retraced masks, L10 OFF. Z8a.1 hand masks were wrong (chopped backs/spikes/missed heads). |
| `pc_eval_video.py` (fg_split home) | `p6ext/fg_split.py` | Thin re-export remains; canonical code in 06. |
| `contours.py` shock-graph | `contour_field.py` (peaks) + `contour_structure.py` (moved verbatim) | Shim re-export keeps imports working. |
| `diag_atoms_curves.py` variants | production (unchanged) | sim_cal==sim_inv==raw measured; dspace score-only 0.0. Diagnostic only. |

## Known Dead Signals (measured, Phase D)

- **BOUNDARY[28] t_junction ≡ 0 on tracked-z4 cat1 t15–26** (full std 0.205): sidecar positions froze at enrollment; S2.2-5 propagation fix in runner slice (signatures stale by design).
- **cat5_t0051 flood** (frac 0.752) logged in xray_channels — a live false-positive region, not dead code, but a standing audit target.

## Addendum (Stage-2 Step 0): legacy width sites — live status confirmation

Verified at HEAD `0da90bd`+Stage-1 (`06cf2f5`). The `==8`/`==17`
width checks below are **v2-stub-only branches**: live v1 widths are
COLOUR=61 / BOUNDARY=58 (`contracts.py:74`), so the `==8`/`==17`
paths never fire on production v1 mats. They are kept (not deleted)
because legacy stub mats still flow through tests/replays. Line
numbers are the live ones (the Stage-1 tasking lines had drifted).

| Site | Live line | Status |
|---|---|---|
| `shape[1] == 8` COLOUR row filter (v2-stub-only) | `p6ext/memory_attention.py:493` | DEAD on v1 (61 dims); live only for legacy 8-dim stub mats |
| `_colour_stripped` (`shape[1] == 8` → `m[:, :6]`) | `p6ext/memory_attention.py:566` (:558 def), used :597,:663 | No-op on v1; strips v2 conf/abstain slots 6:8 on stubs |
| `shape[1] == 8` prototype row filter (slot7<0.5, slot6≥0.2) | `p6ext/memory_attention.py:590` | v2-stub-only; v1 path unfiltered ([Phase A] note :581) |
| `_mv.shape[1] == 8` branch | `p6ext/memory_attention.py:659` | v2-stub-only |
| `shape[1] == 17` branch | `p6ext/memory_attention.py:673` | Legacy STRUCTURE stub width; dead on v1 (29) |
| `shape[1] == 58` branch | `p6ext/memory_attention.py:681` | **LIVE** — v1 BOUNDARY width (58) |
| `shape[1] == 8` cue guard | `p6ext/memory_attention.py:1172` | v2-stub-only |
| `SIGMA_FLOOR_PX = 1.0` | `p6ext/runner.py:56` (used :5204,:5246,:5618-5619) | **LIVE**; pinned by `tests/test_z95_phaseA_sigma.py:67` |

Rigidity outlier-exclusion history (context for the `==`-style
legacy guards above): `_affine_cost` evolved unweighted sum →
Huber IRLS fit-only ([Build Z]: one gross outlier flipped verdicts)
→ winsorized cost at cap2=25 (5σ) ([Z9.5 F15]) → fractional-trim
attempt REJECTED (broke hinge detection, slipped split t=4→t=5;
trimmed sum is not χ²-distributed) → winsorize + exclude r²>cap2
points up to `max_out_frac=0.1` with refit ([Phase A3],
`p6ext/rigidity.py:188-245`). `perspective_relief_px` similarly
moved max→p90 ([Build V], rigidity.py:36-58: one z=30 pin had
inflated the acceptance gate to 26.2px).
