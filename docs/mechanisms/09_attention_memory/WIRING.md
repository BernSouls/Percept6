# 09_attention_memory — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/attention_memory/memory_attention.py` | 1202 | `AttentionConfig` :80, `AttentionVerdict` :208, `PlaceSnapshot` :178, `smechanisms.contracts_against` combine rule |
| `mechanisms/attention_memory/attention_wiring.py` | 229 | pure dry-run wiring helpers (read-only to repo) |
| `mechanisms/attention_memory/adapters.py` | 52 | injection glue (no repo imports) |
| `mechanisms/attention_memory/partmechanisms.fixed_features.py` | 160 | part-mechanisms.fixed_features bookkeeping |
| `mechanisms/attention_memory/freeze_witnesses.py` (Step 2) | 159 | `freeze_enc_contrast` :13, `freeze_fg_motion_frac` :56 (runner methods delegate) |
| `mechanisms/attention_memory/provisional_seeds.py` (Step 2) | 86 | `provisional_seed_points` :11 — pre-bank cold-start proposals; `provisional_no_store` guard stays at runner persist block |
| `mechanisms/attention_memory/attention_cfg.py` (Step 2) | 32 | `get_attn` :9 — attention config construction (freeze guards); runner `_get_attn` delegates |

## Purpose & 3-State Semantics

**Memory-verified attention + keyframe bank + freeze witnesses**: decides whether a motion proposal is verified by stored evidence, and when the bank's slot-0 anchor may freeze. This is the folder with the repo's only live **VETO**.

- **YES / NO / CAN'T-TELL are first-class here**: per-cue smechanisms.contractss (COLOUR, SURFACE, BOUNDARY, STRUCTURE median cosines + COVERAGE Dice) — "A cue that cannot be measured abstains as `None`; it never votes 0.0" (memory_attention.py docstring). Verdicts: `hold|relax|veto|abstain` (`AttentionVerdict.action` :209), plus a `borderline_band` abstain instead of knife-edge decisions (config :91-94).
- ⚠ **Abstain collapses (historical + live)**:
  - **[Cleanup-5, fixed]** B5 border can't-tell is encoded as neutral **0.5** in `enc_map`; both medians in `_freeze_enc_contrast` were abstain-dominated → contrast collapsed to exactly 0.0 → slot-0 freeze deferred forever (pro cat1 bank never formed vs baseline freeze t5). Fix: exclude exact-0.5 from BOTH medians (runner:3195-3210); a side with no measured pixels returns `None` (witness absent, never a deferral). **Lesson: audit every `enc_map` median/mean consumer for 0.5-poisoning.**
  - **B6a**: zeroed `g_mot` (no-motion) ≠ measured stillness — motion-frac witness requires displacement ≥0.5px on tracks present in BOTH frames; proximity alone never counts (runner:3217 docstring).
  - STRUCTURE abstains across descriptor regimes (gated vs ungated) — comparing would fabricate mismatch (memory_attention docstring).

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| candidate PlaceMap + bank snapshots | 07 / bank | PlaceSnapshots | per-view | cue=None |
| `enc_map` (figure enclosure) | 05 via `_frame_enc_map` | H×W [0,1] + 0.5=can't-tell | image px | 0.5 sentinel (⚠) |
| track positions prev/cur + `_last_ego_T` | 06 | (N,2) | image px | None witness |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `AttentionVerdict` (hold/relax/veto/abstain) | 12 runner gating | enum + cue dict | veto iff median<tau_veto_median (0.55) or (mean<0.60 AND ≥2 cues below warn floors) |
| freeze witnesses (contrast, motion frac) | 12 bank freeze decision | float or None | None = absent, NEVER deferral |
| provisional seeds (labelled, non-persistent) | 05 figure seeds | points + `_stage_provisional` | guarded: never writes persist memory/prototype (runner:3648-3652) |

## Formulas, Thresholds & Constants

- Freeze guards (runner:1735-1737): `freeze_min_info=1.8`, `freeze_min_enc_contrast=0.05`, `freeze_warmup_frames=3`, `freeze_proto_gate=15.0`.
- Combine rule (memory_attention.py:20-24): relax iff median<tau_relax_median OR (mean<tau_relax_mean AND ≥2 cues below warn floors); veto analogously with `tau_veto_median=0.55`, `tau_veto_mean=0.60` (:158-159).
- `abstain_band=0.04` (runner:1735); coast horizon 90 = runner gate-age.
- Bank: slot 0 = anchor frozen from first verified motion-seeded build, **never overwritten**; further keyframes admitted only under info gates.
- Provisional motion seeds: residual vs frame-median ≥1.5px; fallback enclosure top-150 with enc>0.5 strict (runner:3639+); cap 250.
- `_freeze_fg_motion_frac`: ≥0.5px ego-compensated displacement counts (runner:3217+).

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 12 runner | verdicts | **VETO** (egregious multi-cue mismatch rejects motion seed; runner:2046-2060) | verdict action | yes | gated: abstention ACCEPTS (never vetoes on missing evidence) |
| TOP-DOWN (in) | 06 motion | proposals to verify | READ-ONLY | proposal origin | yes | "motion proposes, memory vetoes" — one direction only |
| LATERAL | 05 figure | provisional seeds | PROPOSE (labelled, non-persistent) | `_stage_provisional` | yes | guarded writes |

This folder is the **only VETO holder** in the wiring matrix, and the veto is abstention-safe by construction.

## Known Bugs, Legacy & Compromises

- **Cleanup-5 (fixed, measured)**: 0.5-abstain poisoning of freeze contrast — pro cat1 freeze5/bank2 mean IoU 0.448 recovered (was 0.262). Any new enc_map aggregate must exclude 0.5 or justify inclusion.
- **Z5 legacy**: single-channel STRUCTURE <0.66 relax rule false-relaxed 14/90 healthy coast points; replaced by multi-cue median rule (0/90 false-relax, still catches the cat5 t238/239 wrong lock).
- **B1 compromise** (documented): untracked anchors keep legacy frozen positions when ego_sim abstains — preserves 3 older F2 tests; a known stale-position source.
- Bank slot-0 ratchet guard: slot 0 never updates, so a false first freeze is permanent — freeze guards above are the only defence.
- `attention_wiring.py` is dry-run/stateless by design — no live state may hide there.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_z7e_runner_persistence.py tests/test_phaseB_figure.py -q
```

Check:
1. Every enc_map aggregate excludes exact 0.5?
2. Cue None ≠ cue 0.0 in combine rule?
3. Veto requires egregious multi-cue evidence (not one cue)?
4. Abstention accepts (never vetoes)?
5. Slot 0 frozen once, never overwritten?
6. Provisional seeds never write persist memory?
7. Freeze warmup/proto gates respected?
8. Top-down feedback ablation path intact?
