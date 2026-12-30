# 04_enclosure — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/enclosure/interior_field.py` | 535 | `interior_field` :249 (chamfer-based), `interior_field_for` :466, `ownership_from_enclosure` :351, `_edge_magnitude` :130, `_normalise_magnitude` :84, `_chamfer` :158 |
| `mechanisms/enclosure/enclosure.py` (extracted Step 1) | 304 | `_sp_assemble` :55, `_diffuse_enclosure` :115 (screened-Poisson, Z7h live path), `_texture_ridge` :201, `_enclosure_map` :250. `_fuse_gain` stayed in figure (05) |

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
- Barrier composition: max(lum edge, chroma edge), each normalised vs frame noise floor + p90 scale (`_enclosure_map` docstring :998+).
- `INTERIOR_TEXTURE_BARRIER=True` (`_text.py:424`) — chamfer path only; figure path composes its own ridge (`_texture_ridge` enclosure.py:201).

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 05 figure, 07 BOUNDARY | interior field | READ-ONLY | n/a (dense map) | n/a | none |
| TOP-DOWN | 12 runner config | `_params` via `mechanisms.contracts._text` | config | n/a | n/a | none |

No veto/write-back. Both paths (chamfer in `interior_field.py`, Poisson in figure slice) are pure functions of the current frame.

## Known Bugs, Legacy & Compromises

- **Two enclosure implementations**: chamfer (`interior_field.py`, Z7f/Z7g lineage — "Mondrian box shadows", 8 passes/frame) vs screened-Poisson (Z7h, live in figure). Consumers of `interior_field_for` get the chamfer semantics; figure gets Poisson. Do not mix readings.
- **Texture flood trap**: `interior_field(edge=...)` unconditionally maxes the texture-orientation barrier → floods textured frames (enclosure.py _diffuse_enclosure docstring). The `_enclosure_map` bypass exists because of this.
- **Degenerate collapse**: <3px frames → all-zero field = "exterior" (enclosure.py _diffuse_enclosure).
- **Dead reserved keys**: `BO_WEIGHTS` enclosure/convexity/symmetry keys "DEFINED but never consumed" (interior_field.py docstring) — check before wiring anything to them.
- Downsample is block-MAX (aliases thin barriers on the coarse grid) — `mechanisms.enclosure.interior_field._downsample` reused verbatim by figure.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_z7b_figure.py tests/test_phaseD_inspect_channels.py -q
```

Check:
1. Which path produced your enclosure value — chamfer or Poisson?
2. Barrier composed via noise-floor normalisation (not raw)?
3. Sealed region reads enclosed; open region reads exterior?
4. Texture barrier flooding (chamfer path on textured frame)?
5. Frame <3px or working-grid aliasing thin walls?
6. `BO_WEIGHTS` reserved keys assumed live?
7. Diffusion length (~min/6) vs your leak scale?
