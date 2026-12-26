# Z7c findings — reconciliation, shadow test, temporal seeding

Branch `arena/ef3fc38b-percept6` on Z7b (`6378fd6`). Folder: 12 sheets +
2 clips + `stats.json` (~6.7 MB). Sheets show, per frame: RGB | B causes
with shadow overlay (yellow) | reused `interior_field` enclosure
(`act_col` barrier) | parallax depth-order (or explicit abstention) |
F gain overlay with temporal seeds | F mask + 150-place web.
Z7b behaviour is preserved throughout (all Z7b/Z7a tests green
unmodified except additive imports).

## Explicit reuse audit (what was actually called)

- **`perception/interior_field.py`** — `interior_field(lum, edge=...)`
  and `_texture_orientation_barrier(lum)` imported by
  `p6ext/figure.py::_enclosure_map`; edge = max(clip(act_col), texture-
  orientation barrier). Dense HxW map retained (`FigureRegion.enclosure`,
  computed even on abstention); not collapsed to a scalar.
- **`perception/ownership.py`** — `ownership_logodds` +
  `ownership_probability` called per pixel in `figure.py::_fuse_gain`
  (cues: enclosure sign, consistency sign, depth order when supplied).
  `combine_ownership_cues`/`figure_ground_pair` operate on quantized
  fragment detections, not dense maps — not applicable here, noted
  rather than forced.
- **`matching/m70/dorsal.py:1056` `motion_parallax_order`** — place-based
  `CueResult` API (needs pm + flow samples + ego regime); `figure.py`
  consumes a caller-rasterized signed `depth_order` map instead and
  never labels figure from it (**near != figure**, synthetic-tested).
  Sheets use a disclosed dense FOE/residual proxy; dorsal rasterization
  by the runner remains future wiring.
- **`p6ext/memory_attention.py`** — `MemoryAttention.matched_anchors`
  (with runner's band 0.04) drives sheet seeding: matched bank anchors
  ∩ homography-residual foreground.

## 1. Two-part physical shadow test (`p6ext/consensus.py`)

`BoundaryLayers.shadow` ∈ [0,1], edge-gated by `activity_lum`; causes
and raw maps unchanged (nothing deleted, `activity_lum` not suppressed).
Part 1: normalised-chromaticity `(rg,by)/lum` direction+magnitude
agreement across the edge (achromatic = vacuous pass). Part 2: variance
of log-attenuation along the edge tangent (uniform scaling only).
Synthetic verdicts (centreline medians): pure cast shadow grey **1.00**,
chromatic (×2 gamma) **0.87**; hue/material change **0.00** (part 1);
textured dark material **0.15–0.23** (part 2); specular glint **0.00**;
flat **0.00**. Real frames: shadow>0.5 covers 7.6–11.4% of pixels.
`F` down-weights `luminance_only` barrier reporting by (1−0.75·shadow).

## 2. F as read-only gain layer, temporally seeded

`prob` is now the ownership-fused gain (enclosure × consistency ×
depth-order); `mask` remains the measured consistency region;
`ownership` mirrors `prob`. Seeding in sheets/inspector path is
`matched_anchors ∩ fg-residual`:

| frame | result | capture (of 150) |
|---|---|---|
| cat1 t15 | blanket patch only (frac .030) — seed failure persists | 20 |
| cat1 t26 | pops | 55 |
| cat1 t28 | pops body, **ear/flap leak persists** (seeds on flap) | 82* |
| cat1 t38 | blanket strip above cat — seed failure | 34 |
| cat1 t40 | pops; front paws partially clipped (upper in, lower marginal) | 49 |
| cat1 t52 | **not fixed**: seeds on blanket above cat (bottom-edge lock gone, top-blanket lock instead) | 38 |
| cat1 t53 | pops | 56 |
| cat1 t54 | partial (top strip + head sliver) | 56 |
| cat5 t51 | regressed vs Z7b: seeds on blinds, partial head only | 63 |
| cat5 t236 | cat pops; **platform shelf partially fused** | 74† |
| cat5 t239 | cat pops from n=6 seeds; **platform partially fused** | 76 |
| cat3 t100 | clean `insufficient_seeds` abstention (Z7b grew a junk patch) | 0 |

*inflated by flap inclusion + dense places there. †places from the
nearest trace snapshot t210 (snapshot gap t210–236), disclosed.

vs Z6 bbox recall 14–41/150: several captures exceed it because F
masks include flap/platform territory and places are nearest-snapshot
gated webs, not the Z6 subject selection. Growth/sealing mechanics are
validated on every popped frame; **seed placement remains the failure
mode** wherever camera-motion blanket/blinds beat the still animal in
the fg-residual intersection.

**Enclosure caveat:** on real frames the `act_col`-fed enclosure
saturates near-uniformly (dense barrier → chamfer saturation); it
separates disc-vs-far-field synthetically but is weak evidence at
128×228 cat scale. A sparser ridge barrier would be needed for it to
bite; reported as-is.

**Depth order:** proxy emitted on cat1 t38/t40/t52/t53/t54 (+cat3
near-zero); abstained `foe_complex` (cat1 t15/t26/t28) and `foe_far`
(all cat5) — orbiting ego is rotation-dominant, so unobservable is
the honest majority outcome. Never used as a figure label.

## 3. Leftover checks

- **abstain_band overlap** (frozen Z7a verdicts, shipped [0.58,0.66];
  cat3 untouched by tuning): cat1 0/323 holds in band (min hold 0.706);
  cat5 2/319 (t22–23, 0.655/0.657); cat3 0/173 holds, and its single
  live relax (t220, 0.627) would abstain. Unchanged from Z7b.
- **cat1 t53 transient:** unchanged (runner untouched this build);
  F pops at t53 (capture 56/150). No regression.
- **SURFACE `texture_boundary` vs dense `texture_only` (cat5):**
  readout shares unchanged (cat5 9.3%). Dense B `texture_only` at
  cat5 t239 = 0.13 of pixels outlines cat+tree; at t51 multi_cue 0.46
  dominates. F still partially fuses the carpeted shelf/post
  (local-std stats overlap fur) — separation is real but incomplete.
- **Citations:** module docstrings now carry the grounding lines
  (Hubel & Wiesel; Livingstone & Hubel 1988; Ungerleider & Mishkin;
  Zhou/Friedman/von der Heydt 2000; Field/Hayes/Hess 1993;
  Roelfsema/Lamme/Spekreijse 1998; Nadler/Angelaki self-motion
  reference; Okazawa/Komatsu & Freeman/Simoncelli texture stats;
  BCS/FCS disclaimer: hole-fill is engineering pooling).

## 4. Guardrails (exact lines, verified unchanged)

- `p6ext/projectors.py:77`: `        dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x`
- `p6ext/views.py:50`: `        s["n"] += 1                  # frames outside the key, not frames in one new bin`
- `matching/m70/contracts.py:182`: `    "STRUCTURE": 0.0241346,`

150-place sample untouched (F reads places only). Zero hardcoded
coords/colors/filenames added; cat3 used only as untouched check.
Scoreboards kept separate (no ETH-80 / Stage-0b / SegTrackv2 mixing).
