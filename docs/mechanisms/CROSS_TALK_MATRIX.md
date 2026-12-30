# Cross-Talk Matrix (Stage 1)

> Complete cross-folder edge list at HEAD `0da90bd`. Modes: PROPOSE (advisory input), READ-ONLY, VETO (can reject), WRITE-BACK (mutates peer state / feeds its own future input). Every VETO / WRITE-BACK / circular path is highlighted in §2 with file:line.

## 1. Edge Matrix (consumer → producer)

| From | To | Signal | Mode |
|---|---|---|---|
| 01 | 00 | types/constants/registries | READ-ONLY |
| 01 | 02 | contour peaks/chains (ChainLens) | READ-ONLY |
| 01 | 04 | enclosure helpers | READ-ONLY |
| 02 | 00, 01 | signatures; filters/observation | READ-ONLY |
| 02 | 04 | interior field helpers | READ-ONLY |
| 03 | 01 | Gabor/opponent/local-difference | READ-ONLY |
| 03 | 02 | `planes_from_rgb` flank sampling | READ-ONLY |
| 03 | 07 | `_rgb_to_lab` (private) | READ-ONLY ⚠ upward |
| 04 | 01 | `_downsample/_upsample` (reused by figure slice) | READ-ONLY |
| 05 | 03 | BoundaryLayers causes | READ-ONLY |
| 05 | 04 | enclosure map/diffusion | READ-ONLY |
| 05 | 07 | `_rgb_to_lab` | READ-ONLY |
| 05 | 02 | `planes_from_rgb` | READ-ONLY |
| 06 | 00 | contracts | READ-ONLY |
| 06 | 10 | projectors `fit_pose` (x-ref) | READ-ONLY |
| 06 | 07 (in) | places/flows | READ-ONLY |
| 07 | 00, 01 | contracts; frontend/observation | READ-ONLY |
| 07 | 02/04/05 (in) | flanks/interior/figure weights sampled | READ-ONLY |
| 08 | 00, 07 | contracts; maps/geometries | READ-ONLY |
| 09 | 06 | motion proposals to verify | READ-ONLY |
| 09 | 08 | LLR evidence | READ-ONLY |
| 10 | 00 | contracts | READ-ONLY |
| 10 | 06 (in) | dorsal depths/ordinal edges | READ-ONLY |
| 11 | 07 | placemap precompute planes | READ-ONLY |
| 11 | 08 | atom distances (gated OFF) | READ-ONLY when enabled |
| 12 | 03, 05 | layers/figure masks | READ-ONLY |
| 12 | 06 | verdicts → lifecycle; belief → weights | **WRITE-BACK** (§2) |
| 12 | 07, 09, 10, 08, 01, 00 | maps/verdicts/verification/smechanisms.contractss | mixed (§2) |
| 13 | all | traces/maps read for measurement | READ-ONLY |
| 00 | 01 | `digests.py` → `mechanisms.fixed_features.cache/recipe` | READ-ONLY ⚠ back-edge |

## 2. Highlighted: VETO / WRITE-BACK / Circular Paths

### VETO-1 — Memory vetoes motion proposals (the only live VETO)
- `mechanisms/attention_memory/memory_attention.py` combine rule (:20-24) → `AttentionVerdict.action == "veto"` (:209).
- Consumed at `mechanisms/orchestrator/runner.py:2046-2060` ("motion proposes, memory vetoes"): egregious multi-cue mismatch rejects the seed; abstention ACCEPTS.
- Thresholds: `tau_veto_median=0.55`, `tau_veto_mean=0.60` (memory_attention.py:158-159); runner config runner.py:1735-1737.

### WRITE-BACK-1 — Top-down belief seeds common-fate weights (06)
- `mechanisms/orchestrator/runner.py:2438-2452`: active `TopDownBelief` labels seed `prev_fg_weights=0.9` into `common_fate_fg_weights` (dorsal.py:1333).
- Gated by `enable_top_down_feedback` + `ablate_top_down`; **circularity risk**: belief sustains the weights that sustain the belief. One-round per frame; ablation path exists.

### WRITE-BACK-2 — Believed-foreground suppressed from ego witnesses
- `TopDownBelief.suppress_from_ego` (06 keyframe.py:146; set runner:2752+) excludes believed-fg tids from ego estimation (runner:4175-4224 region).
- Risk: a false belief starves ego of witnesses → abstain → belief persists on stale evidence. Mitigated by witness-count floors in `estimate_ego` (ego.py:11).

### WRITE-BACK-3 — B2 colour-continuity proposals propagate tracked anchors (06 slice)
- `mechanisms/orchestrator/runner.py:183-552` (`tracked_view_input`): COLOUR proposals move sidecar anchors to nearest tracked-anchor displacement (runner:320-552).
- Bounded: proposals only; signatures stay stale by design; bounded by 1 support radius (Phase B/Addendum-1).

### WRITE-BACK-4 — Provisional seeds into figure (09 slice, guarded)
- `mechanisms/orchestrator/runner.py:3639-3713`: motion/enclosure provisional seeds feed figure when no bank anchor exists.
- Guard: labelled `_stage_provisional`, NEVER writes persist memory/prototype (runner:3648-3652).

### CIRCULAR-1 — Belief ↔ common-fate loop
`TopDownBelief` (06) → seeds weights (WRITE-BACK-1) → common_fate CueResult → `_update_top_down_belief` (runner:2689-2765) → belief. Documented, gated (`enable_top_down_feedback` default OFF), ablatable. **Audit item: any default flip here re-opens the loop.**

### CIRCULAR-2 — Freeze witnesses read figure, figure reads seeds, seeds read bank
09 freeze witnesses consume 05's `enc_map` (runner:3175+); figure consumes seeds from 09's pools; bank freeze depends on witnesses. One-directional per frame (witnesses read THIS frame's map, seeds from PRIOR bank state) — no intra-frame loop, but cross-frame coupling is real. Cleanup-5 (0.5-exclusion) is the standing guard.

## 3. Non-Edges (explicitly absent — verified)

- **SURFACE/enclosure do NOT propose splits/bridges into 06.** Dorsal split logic is velocity-only (see 06 WIRING deep audit, seam table).
- **BOUNDARY border_ownership → occlusion edges: OFF by default** (`bo_sign=None`, dorsal.py:1245+). Junction arm live; ownership arm dark.
- **03 consensus never writes back** into extraction/coverage (module contract, consensus.py docstring).
- **11 learned atoms**: no live edges (disabled).
- **13 diagnostics**: no write-back anywhere (measurement only).

## 4. Effective vetoes / gates (intra-folder, Step-0 expansion)

Cross-folder VETOes (§2) are only half the gating story. The following
intra-folder gates *effectively veto* candidates/pixels/seeds inside
their own subsystem. They are listed explicitly so audits do not
mistake them for cross-folder vetoes (or miss them entirely):

| Gate | Owner | Location | Effect |
|---|---|---|---|
| par_hard frontier veto | 05 figure | `mechanisms/figure/figure.py:1565` | `ok = ok & ~par_hard` — strong-parallax frontier pixels vetoed from growth (Z8b L2b) |
| colour/texture claim intersection + dispute arbitration | 05 figure | `mechanisms/figure/figure.py:1422+` | growth requires colour_claim ∧ texture_claim; disputed pixels need enclosure third witness ≥ `dispute_enc_min=0.65` (:182) |
| high-coherence ridge block | 05 figure | `mechanisms/figure/figure.py` build_figure ridge block (energy-gated, audit B.3) | frontier candidates on high-coherence ridges blocked |
| freeze gates | 09/12 (runner slice) | `mechanisms/orchestrator/runner.py:3175-3319`, config `:1735-1737` | `_freeze_enc_contrast` ≥0.05 ∧ `_freeze_fg_motion_frac` witnesses gate bank slot-0 freeze (min_info 1.8, warmup 3, proto 15.0) |
| stale prune | 06/12 tracked_view_input | `mechanisms/orchestrator/runner.py:289-529` (`_stale` set) | out-of-frame / unborrowable sidecar anchors pruned from tracked map |
| B2 proposer colour gate | 06/12 tracked_view_input | `mechanisms/orchestrator/runner.py:422,:486` | sidecar track proposal requires mean \|dRGB\| ≤ 20 vs a LIVE anchor; recorded in `mechanisms.fixed_features.b2_proposers` |
| <2-place fragment drop | 06 dorsal | `mechanisms/motion_ego_rigidity/dorsal.py:749` (`_velocity_halves`) | rigid-split halves with <2 places rejected — singleton limb fragments dropped from components |

These gates compose with §2: e.g. figure's claim intersection reads
03 causes (READ-ONLY) but the *veto* is local to 05.
