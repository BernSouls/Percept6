# 04_enclosure — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`; wiring/bundle regen at HEAD `c913afb` (Stages 1–4 audit fixes). Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `enclosure/interior_field.py` | 647 | `interior_field` :355 (chamfer-based), `interior_field_for` :578, `ownership_from_enclosure` :457, `_edge_magnitude` :205, `_normalise_magnitude` :140, `_local_floor_map` :91, `_downsample` :281, `_chamfer` :233 |
| `enclosure/enclosure.py` (extracted Step 1) | 369 | `_sp_assemble` :55, `_diffuse_enclosure` :115 (screened-Poisson, Z7h live path), `_texture_ridge` :201, `_enclosure_map` (same file). `_fuse_gain` stayed in figure (05) |

Live path note: figure's `_enclosure_map` (enclosure.py:250) drives `_diffuse_enclosure` directly from a noise-floor-normalised composed barrier — it does **not** call `interior_field(edge=...)`, whose unconditional texture-orientation barrier "floods textured frames" (enclosure.py _diffuse_enclosure docstring).

## Purpose & 3-State Semantics

**Per-pixel figure-ground enclosure**: a dense field saying how enclosed each pixel is, from barrier diffusion. This is the signal BOUNDARY's enclosure slot and figure's wall both consume.

- **YES (enclosed)**: interior field near 1 — sealed by barriers on all sides.
- **NO (exterior/open)**: field near 0 — diffusion from frame border reaches freely (exterior wall cap territory, folder 05).
- **CAN'T-TELL**: **does not exist here** — the field is total (every pixel gets a number). A <3px frame returns all-zeros (`enclosure.py` _diffuse_enclosure <3px guard) which reads as "fully exterior" — a degenerate-frame collapse to be aware of, not a measurement.
- ⚠ **Abstain collapses**: there is no abstain channel; barrier absence and barrier-unmeasured are identical (free diffusion). Texture orientation barrier (`_texture_orientation_barrier` :295) maxes in unconditionally in the chamfer path — on textured frames that is a flood, which is exactly why figure bypasses it.
- `CONTEXT`: the gap this fills (docstring) — previously regions carried a single hard `interior=(x,y)` point from polygon containment (`chain_regions.py`), and `BO_WEIGHTS` reserved keys (`enclosure`, `convexity`, ...) in `_text.py` were DEFINED but never consumed.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| luminance, chroma planes | 01 filters / observation | H×W floats | image px | n/a |
| composed edge barrier | 03 consensus layers (lum+chroma, noise-floor normalised) | H×W [0,1] | image px | absent edge = 0 barrier (⚠) |
| `BoundaryLayers.colour_pre` | 03 | H×W | image px | pooled `colour` fallback |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| interior field [0,1] + signed [−1,1] | 05 figure wall/flood, 07 BOUNDARY enclosure counts | dense maps | `v_edge ≤ v_free` pointwise (maximum principle) → bounded [0,1], no box shadows |
| `ownership_from_enclosure(field, point, normal, probe)` | 02/07 ownership probes | float | probe offset `INTERIOR_PROBE_PX=3.0` (`_text.py:503`) |

## Formulas, Thresholds & Constants

- Screened Poisson: `−div(c·∇v) + λv = 0`, `c = 1/(1+60·clip(edge,0,1))` (`_SP_KAPPA=60.0` enclosure.py:49), `λ = 36/min(Hw,Ww)²` (`_SP_K_LAM=36.0` enclosure.py:50) → diffusion length min(Hw,Ww)/6; work grid `_SP_WORK=128` enclosure.py:51 (local floor, NOT `INTERIOR_WORK_SIZE=64`).
- Output `clip(1 − v_edge/max(v_free,1e-9), 0, 1)` — border-distance decay divided out; free-space solve cached by (Hw,Ww,λ), one sparse solve/frame steady-state.
- Legacy chamfer path (`interior_field.py`): `INTERIOR_EDGE_PENALTY=6.0`, `ENCLOSURE_SCALE=3.0`, `WORK_SIZE=64`, `EDGE_FLOOR_PCT=95.0`, `EDGE_NOISE_K=2.0`, `EDGE_SCALE_PCT=90.0` (`_text.py:497-511`); `_INF=1e18` :53.
- Barrier composition: max(lum edge, chroma edge), each normalised vs frame noise floor + p90 scale (`_enclosure_map` docstring).
- `INTERIOR_TEXTURE_BARRIER=True` (`_text.py:424`) — chamfer path only; figure path composes its own ridge (`_texture_ridge` enclosure.py:201).
- **[F2.1] Local floor**: numerator floor = `(1−β)·global + β·min(global, local)`, β=`INTERIOR_FLOOR_LOCAL` (default 1.0 = pure min); local map = per-block `median + k·1.4826·MAD` (`_local_floor_map` :91) bilinearly upsampled + smoothed. The normalisation **scale stays pooled above the GLOBAL floor** (Part I audit fix) so `scale − floor` cannot collapse when a quiet region's local floor dips.
- **[F2.2/N3] Downsample pooling**: percentile-75 + second-max (`INTERIOR_DS_PCTILE`, default 75 — Stage C's brief 50 adoption was REVERTED by the Stage-1 bisect, DS50 caused the cat1 t40 flood; see docs/verification/stage1_bisect.md); ≥100 restores legacy block-MAX via reduceat). Partial edge blocks pool over **valid pixels only** (NaN-excluded padding — edge replication let a lone edge speckle corroborate itself in second-max; _local_floor_map likewise recomputes partial last-row/col blocks on valid slices). Fully-valid blocks bit-identical to the unpadded computation.
- **[F2.3] Chroma texture ridge** (`_texture_ridge`, toggle `INTERIOR_TEXRIDGE_CHROMA`): structure tensor summed over L* + rg/by planes, each plane gradient-normalised by its p99.5 and weighted by a **smooth Wiener floor** `s²/(s²+0.01²)` in adapted plane units (Stage 2; replaced the Part I hard skip — measured cliff jump 0.231→0.042 across s≈0.01 became 0.226→0.223). Texture magnitude augmented in quadrature by chroma local-std (0.25 weight). Ridge peaks exactly on step columns (strict-position pin in test_stage2_fixes.py).

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 05 figure, 07 BOUNDARY | interior field | READ-ONLY | n/a (dense map) | n/a | none |
| TOP-DOWN | 12 runner config | `_params` via `contracts._text` | config | n/a | n/a | none |

No veto/write-back. Both paths (chamfer in `interior_field.py`, Poisson in figure slice) are pure functions of the current frame.

## Known Bugs, Legacy & Compromises

- **Two enclosure implementations**: chamfer (`interior_field.py`, Z7f/Z7g lineage — "Mondrian box shadows", 8 passes/frame) vs screened-Poisson (Z7h, live in figure). Consumers of `interior_field_for` get the chamfer semantics; figure gets Poisson. Do not mix readings.
- **Texture flood trap**: `interior_field(edge=...)` unconditionally maxes the texture-orientation barrier → floods textured frames (enclosure.py _diffuse_enclosure docstring). The `_enclosure_map` bypass exists because of this.
- **Degenerate collapse**: <3px frames → all-zero field = "exterior" (enclosure.py _diffuse_enclosure).
- **Dead reserved keys**: `BO_WEIGHTS` enclosure/convexity/symmetry keys "DEFINED but never consumed" (interior_field.py docstring) — check before wiring anything to them.
- Downsample pooling is percentile-75+second-max by default (Stage C's 50 reverted by Stage-1 bisect) (block-MAX only at `INTERIOR_DS_PCTILE≥100`) — `enclosure.interior_field._downsample` reused verbatim by figure. Speckle-safe pooling can dilute a 1px contour in a large block unless ≥f supported pixels corroborate (F2.2 measured tradeoff).

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_z7b_figure.py tests/test_inspect_channels_truth.py tests/test_f2_enclosure.py tests/test_stage2_fixes.py -q
```

Check:
1. Which path produced your enclosure value — chamfer or Poisson?
2. Barrier composed via noise-floor normalisation (not raw)?
3. Sealed region reads enclosed; open region reads exterior?
4. Texture barrier flooding (chamfer path on textured frame)?
5. Frame <3px or working-grid aliasing thin walls?
6. `BO_WEIGHTS` reserved keys assumed live?
7. Diffusion length (~min/6) vs your leak scale?
