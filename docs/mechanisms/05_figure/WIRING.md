# 05_figure — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`; wiring/bundle regen at HEAD `c913afb` (Stages 1–4 audit fixes). Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `figure/figure.py` | 2617 (Step 1: enclosure stack extracted to enclosure/enclosure.py, re-exported) | `build_figure(image, layers, seeds, ...)` :1062 — THE entry; `TemporalFigurePersistence` :2381; `filter_seed_points` :537; `rasterize_depth_order` :2540; store-policy helpers `lab_gate_trim` :359, `resolve_store_mask` :383, `trim_prototype` :397; `strong_typed_wall` :339; `belief_present` :414 |

(Enclosure diffusion helpers `_diffuse_enclosure`/`_texture_ridge`/`_enclosure_map` live in enclosure/enclosure.py (04) and are re-exported here; `_fuse_gain` :994 stays in this file.)

## Purpose & 3-State Semantics

**Figure-vs-ground decision**: grow the object region F from *verified* seeds (memory-anchored places / matched bank anchors — never raw detections), consuming 03's typed causes B plus 04's enclosure.

- **YES**: grown mask + prob map.
- **NO**: grown region excludes a pixel (measured consistency failure).
- **CAN'T-TELL (explicit abstain)**: `n_seed < min_seed_pixels` → `_abstain("insufficient_seeds")` with zero mask, `ownership=None`, all-zero prob (:1203). (Historical z8a example: cat3_t0100 abstained `insufficient_seeds`; in the Stage-7 regenerated sheets it pops provisional — check the current sheet/stats before debugging growth.)
- ⚠ **Abstain collapses**: the abstain mask is all-False/all-0.0 — identical shape to "grew nothing". Only `abstain_reason` distinguishes. `parallax=None` / `depth_order=None` abstain per-cue (docstring :1156-1163) but growth proceeds — the fused prob then mixes measured and abstained cues; `contributions`/`available` dicts record which.
- ⚠ **Fusion discipline** (`_fuse_gain` :994, Z7f audit fix): enclosure is UNIPOLAR-positive support only (clipped [0,0.85]×2, never negative); consistency is the bipolar backbone clipped to ±0.95 logit so **no single cue can veto the grown region**; depth_order modulates only where growth>0.05. Exterior plateau now reads ≈0.05, enclosed-but-ungrown ≈0.05, grown interior at enc=0 ≈0.95. The old symmetric log-odds fusion (enc=+7.60 cancelling cons=−7.60 → whole enclosed background at 0.50, "the orange glow") is dead — do not reintroduce.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| `layers` (03 BoundaryLayers) | 03 consensus | dense cause/strength/shadow | image px | per-cue `available` flags |
| `seeds` bool mask | 09 memory / 12 runner (verified only) | H×W bool | image px | None → TypeError :296; too-few → abstain |
| `parallax`, `depth_order` | 06/10 (optional) | H×W [0,1] / [−1,1] | image px | None = abstain |
| `enclosure` (optional precomputed) | 04 via runner | H×W [0,1] | image px | None = compute internally |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `FigureRegion.mask/prob/contour` | 07 placemap FG support, 09 freeze witnesses, 12 | bool/float maps | B barriers **reported, not walls** (module docstring :30) — growth stops are consistency gates only |
| `ownership` prob map | 07 BOUNDARY | [0,1] | exterior plateau ≈0.05 (above) |
| `abstain_reason`, `seed_pixels`, `mask_pixels` | 13 X-rays, 12 logs | str/int | abstain ⇒ mask_pixels=0 |

## Formulas, Thresholds & Constants

- Exterior wall cap (Cleanup-4 interaction point): strong un-shadowed MULTI/COLOUR_ONLY/**TEXTURE_ONLY** typed walls masked out of completion additions — `_wall = isin(cause,(MULTI,COLOUR_ONLY,TEXTURE_ONLY)) & strength≥strength_norm & shadow<0.5 & ~region` (TEXTURE_ONLY added Stage 1/N2; the in-loop disputed gate already blocked strong texture crossings); applied after hole-fill within `close_radius` bbox; already-grown pixels never removed by the cap.
- **Seed-connected "inside" (S7/N1/deep-exemption)**: under `par_waive_connected` (default True, :218) the enc>=0.85 parallax waiver (Stage B/M5 unified `>=0.85` at all consumers), the completion par-hard strip, AND the disputed wall gate's deep-interior exemption all read the seed-connected deep-enclosure mask `_enc_deep_conn` (anchored on 1-px kept-point CENTRES computed BEFORE growth, :1371 — Stage B/M4 as fixed in Stage 2 (radius=2 discs bridged walls); dynamic extension would self-certify) — an unconnected enclosed pocket is not interior evidence for this figure. Legacy cfg (`par_waive_connected=False`) falls back to raw enc>=0.85 at every consumer (post-M5), bit-identical.
- **Stamp-clip wall evidence (Stage 1/N2)**: `strong_typed_wall(layers, strength_norm=2.0)` reads the UNSUPPRESSED `cause_raw`/`strength_raw` (fallback `cause`/`strength`) at strength >= norm with NO shadow term (Stage-A/M2's shadow<0.5 was reverted by Stage-1 bisect: stamp clipping is not the in-loop growth gate, whose own shadow term is separate — see stage1_bisect.md). Runner/eval stamp clipping must use it; thresholds come from `FigureConfig` (`parallax_hard`, `strength_norm`), no duplicated literals.
- **Store policy (S2/N4)**: `resolve_store_mask` — empty Lab-gate trim (evidence existed, zero survivors) → store NOTHING (never publish the untrimmed mask); `trim_prototype(persist_lab, cold_median)` trims a first-pop corroborated store against the cold-point median Lab `store()` is about to install.
- **belief_lab discipline (Stage 3 audit)**: `filter_seed_points` ignores a `belief_lab` handed over with NO belief mask (recorded `info["belief_lab_no_mask_ignored"]`) — no mask = no belief = no Lab gate, mirroring CF-11 empty-mask nullification and `belief_present` (F4/S3).
- Material consistency uses bilateral local L* std (5×5, Lab σ=20; the coherence term uses the same bilateral std at 9×9, :1484) — NOT B.texture (two-sided difference field walks across material steps; measured leak 0.99) (build_figure material test).
- `_fuse_gain` clips: cons ±0.95 logit, enc [0,0.85]×2, growth gates 0.01 (enclosure) / 0.05 (depth) (:994+).
- `FigureConfig` (:118+) carries `min_seed_pixels`, `strength_norm`, `close_radius`, `par_waive_connected`, `dispute_*` gates, cause weights `_CAUSE_W`.

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| TOP-DOWN (in) | 03, 04, 09 | layers, enclosure, seeds | READ-ONLY | `seed_source` str (`cold_anchors` default :1090) | n/a | none — figure never writes back to seeds/layers |
| BOTTOM-UP (out) | 07, 09, 12 | mask/prob/ownership | WRITE (pure function of inputs) | `seed_info` dict (incl. par counters :2301) | n/a | 09 freeze reads mask; static_matched/temporal seeds feed back into later seed selection via runner (feedback exists — not one-directional) |

## Known Bugs, Legacy & Compromises

- **Wall-cap flood coupling (Cleanup-4)**: periodic suppression in 03 removes fur responses that are load-bearing WALL pixels for this exterior wall cap → enabling floods growth (IoU 0.542→0.340). The cap is why consensus typing must not suppress luminance walls blindly.
- **Orange-glow fusion legacy** (fixed Z7f): symmetric log-odds painted enclosed background at prob 0.50. Any 0.5-prob plateau in old artifacts is this bug, not data.
- **Consistency-gate stalls** (measured): plain windowed std spiked ≤2px from strong edges and vetoed own-side candidates (61% of stalled frontier; coverage capped ~0.58-0.75) — bilateral fix in place; stalls near edges remain possible.
- **`insufficient_seeds` abstain** is silent-shaped (all-zero mask) — downstream FG fractions read 0.0, indistinguishable from true-negative without `abstain_reason`.
- B-as-walls temptation: docstring :30/:41 — barriers are *reported*; using them as hard growth walls was measured wrong.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_z7b_figure.py tests/test_phaseB_figure.py tests/test_stage1_fixes.py tests/test_stage3_fixes.py tests/test_stage4_fixes.py -q
```

Check:
1. `abstain_reason` checked before interpreting a zero mask?
2. Seeds verified (memory/bank), not raw detections?
3. Wall cap (`_wall` :2072, incl. TEXTURE_ONLY) active — periodic_strength still 0 in 03?
4. Prob plateaus at 0.05/0.95 read as fusion artefacts, not measurements?
5. `seed_source` provenance recorded?
6. Enclosure passed in verbatim vs recomputed — same frame?
7. Growth stalls within 2px of strong edges?

- **Effective intra-folder vetoes** (Step-0 expansion; see CROSS_TALK_MATRIX §4): par_hard frontier veto (:1981), colour∧texture claim intersection with dispute_enc_min=0.65 arbitration (:1835), energy-gated high-coherence ridge block (in build_figure). (The Stage D2/D3 hue veto was deleted in Stage 3 — no hue veto exists.) Growth stalls near strong edges are usually one of these, not seed failure.
