# 03_consensus — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/consensus/consensus.py` | 785 | `compute_boundary_layers(image, flow, flow_bwd)` :623 — THE entry; `ConsensusConfig` :126; `BoundaryLayers` :172; `cause_summary` :777 |

Six typed causes (`CAUSE_NONE`=0, `LUMINANCE_ONLY`=1, `COLOUR_ONLY`=2, `TEXTURE_ONLY`=3, `MOTION_ONLY`=4, `MULTI`=5, :89-94). Caller sites: runner (live path), `scripts/inspect_channels.py:972` (X-ray).

## Purpose & 3-State Semantics

A **pure, read-only typing layer above extraction**: types every strong physical discontinuity by its independent physical cause. Module contract (docstring): "It never feeds back into extraction (zero circular poisoning) and it never biases the 150-place coverage sample."

- **YES (typed cause)**: per-pixel cause ∈ {1..5} with per-cue strengths.
- **NO (no discontinuity)**: `CAUSE_NONE` — measured (both sides agree within threshold), NOT missing data.
- **CAN'T-TELL (abstain)**: `flow=None` → motion cue abstains (`motion=None`, does not vote NO-motion) :623-633; `flow_bwd=None` → FB-consistency check itself abstains (legacy). Per-pixel abstain where |F(x)+B(x+F(x))| > `motion_fb_tol=1.0`px or warped target within `motion_fb_margin=5`px of border (:143-152) — Farneback border padding is structurally unverifiable (measured: border band held ~53% of MOTION_ONLY pixels at 3.7× density).
- ⚠ **Abstain collapses**: `cause_summary` aggregates abstained motion pixels into counts that look like measured NONE if read carelessly. Greyscale path repeats grey→RGB for L* stats (:651-656) — a [0,1] grey previously made texture stats ~100× too small and misclassified TEXTURE_ONLY (fixed; keep in mind when auditing old X-rays).

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| image | runner / scripts | (H,W,3) or (H,W) | image px | n/a |
| flow / flow_bwd | 06 motion (runner-computed Farneback) | (H,W,2) px/frame | image px | None = abstain (⚠ distinct from zero flow) |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `BoundaryLayers` (cause map, per-cue strengths, shadow tag) | 04 interior_field wall, 05 figure flood, 07 BOUNDARY readout, 13 X-rays | dense H×W ×6 causes | shadow tag never alters causes above (add-on tag only) |
| `cause_summary` counts | 13 diagnostics | dict | counts include abstentions (see ⚠) |

## Formulas, Thresholds & Constants

All in `ConsensusConfig` (:126-168), defaults = front-end's own `DENSE_TAU`, not fitted to video:
- `lum_thr=0.25`, `chroma_thr=0.25` (activity ratios); `texture_thr=0.7` (L* local-std/px); `motion_thr=0.12` (flow-grad Frobenius); `texture_sigma=2.0`, `texture_offset=4`, `motion_sigma=1.0`.
- `motion_fb_tol=1.0`, `motion_fb_margin=5` (:149-152 config block).
- `ratio_cap=2.0` per-cue strength-ratio cap. `_WEBER_EPS=0.001` :105; `_COL_DENOM_FLOOR=0.02` :121.
- **Cleanup-4 lever — DO NOT ENABLE**: `periodic_strength=0.0` (:159 config, :382 signature). Measured: enabling at 0.85 flooded figure growth, cat1-unp mean IoU 0.542→0.340 (suppressed fur responses are load-bearing WALL pixels). Kept pinned on synthetics for a future wall-aware redesign.

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 04, 05, 07 | `BoundaryLayers` | READ-ONLY | cause enum | n/a | **none by contract** — no write-back into extraction/coverage sample |
| TOP-DOWN | 12 runner | `ConsensusConfig` | config | n/a | n/a | none |

This folder is the reference implementation of the STOP-override discipline: propose (type) only, never veto, never feed back.

## Known Bugs, Legacy & Compromises

- **Cleanup-4 flood** (measured, above): periodic suppression fights figure's exterior wall cap — shipped disabled at both config and signature level (Cleanup-4b, stash-verified pin).
- **Greyscale L* mis-scale** (fixed): [0,1] grey vs CIE L* [0,100] — TEXTURE_ONLY misclassification in any pre-fix X-ray.
- **Chroma-diff variant rejected** (Cleanup-3): opponent-channel difference smechanisms.contractsd 0.514 vs 0.542 baseline on cat1 — not shipped; `_activity_col_both` :451 is the live path.
- FB border abstain means motion typing near borders is structurally can't-tell — downstream must not read it as NO-motion.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_z7a_consensus.py tests/test_phaseD_inspect_channels.py -q
```

Check:
1. `periodic_strength` still 0.0 at BOTH :159 and :382?
2. Motion abstain (None / FB-inconsistent) read as abstain, never as NO-motion?
3. Shadow tag leaking into cause decisions (it must not)?
4. Any consumer writing back into extraction/coverage from these layers (contract violation)?
5. Thresholds drifted from `DENSE_TAU=0.25` without re-measurement?
6. Greyscale inputs hitting the L* repeat path?
7. `ratio_cap=2.0` silently clipping a cue you expected strong?
