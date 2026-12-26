# Z5 visual-layers audit — findings

**What this is.** A read-only inspection of what Percept6's actual visual
layers produce on `cat1.mov` / `cat5.mov` (stride 2, width 128) with the
five Z4 flags ON, at HEAD `17d0943`+Z4. Produced by
`scripts/inspect_channels.py` (mirrors the X-Ray runner setup exactly:
enroll frame 0, closed-loop `Stage1Runner`, strict 2D). Numbers in
`channel_stats.json`; large PNGs beside this file; start at `index.html`.
**No production code was changed** (see "Bugs" below). The active-cat
region used for separation stats is the Z4 end-of-frame **belief bbox —
a perceptual proxy, not ground truth** (it is often a tiny few-point box;
see separation caveats). No hardcoded cat coordinates anywhere.

**COIL/Herz reference:** searched the repo (`*coil*`, `*herz*`, `*jesu*`,
all `*.jpg`) — **no COIL/Herz image exists in this repo**, so no
object-reference panel was rendered (conditional deliverable: absent).

Targets: cat1 t15 (belief inactive, bbox carried from t14) + t26
(concentrated); cat5 t51 (concentrated) + t239 (relaxed).

## Plain-English verdicts

| Layer | Verdict |
|---|---|
| Lenses (`activity_*`) | **Alive and cat-shaped.** All 9 activity maps at all 4 targets have std>0, no constant map, no quantization ties (%mode = 2px of 29184). Colour-opponent activity outlines the animal clearly. |
| Lenses (`mask_*`) | **Expected, not a bug.** `mask_0`'s near-uniform dot lattice (238–279 pts) is the coarse-scale (σ4.67px) greedy packing over a blobby activity field that is nonzero across the whole cluttered frame (blanket stripes, tiles). `mask_2` (770–1057) concentrates on the animal; `mask_4` (289–647) traces fur/edge detail. True-counts equal the per-scale node counts exactly. |
| Nodes funnel | **Honest but coarse at 128px.** Dense nodes 1321–1910 → graph anchors 2286–3020 → 150 places. ImageGraph has **0 edges** at build time on all targets (documented cold start; pattern edges are induced later into the ConceptGraph, relational geometry comes from `ChannelGeometry`). The placemap "core" radius is 130–140px on a 128px-wide frame, so 98–99% of anchors are "in-core" — the core filter is near-vacuous at this resolution. Sig families: sample ~71–75%, blob ~17–22%, peak ~5–9%, corner ~1–2%, **junction only 7–11 nodes (<0.4%)** per frame. |
| BOUNDARY (17) | **Alive.** No dead slots in any build (full or gated). `boundary[16]` strength: median 0.12–0.17, p95 0.19–0.25, 0% zero. ~1015–1200 typed edges/target. Two weaknesses: `amodal_link` fires **0 times at all 4 targets** (strict conjunction — see below), and the `termination` flag is >0.2 on **102–141 of 150 places** (68–94%) — near-ubiquitous on fur, so a weak discriminator at this scale. |
| COLOUR (8) | **Alive, confident, rarely abstains.** `colour[7]` abstain is identically 0 in all full builds and 0% (cat5 t239 gated: 4.0%, 6/150) gated — the SNR gate almost never trips on these well-lit cats. `colour[6]` SNR median 0.92–0.93, p95 0.975–0.979, std 0.07–0.10 (compressed against the top). Inner–outer chroma separation median: cat1 3.60–3.63, cat5 1.81 (t51) / 3.26 (t239). `colour_smooth` dominates edges (1100 of 1132 at cat1 t26); `contrast_step` is sparse but present (18). |
| SURFACE (10) | **Alive.** No dead slots in any build; all three DoG bands, contrast (med 0.59, p95 0.95 at cat1 t26), directionality (aniso med 0.41, p95 0.89) and patchiness slots vary. Edge mix is balanced (cat1 t26: shading_continuity 415, fold_step 375, texture_consistent 130, texture_boundary 94, surface_fold 94). |
| STRUCTURE (24) | **Mostly alive; two gated-build defects.** The readout is L1-normalized by construction (`hist/tot` in placemap), so the near-constant norm (med 0.45–0.55) is expected — direction carries the signal. **Defect 1:** in gated (Z4) builds only, outer-ring slots **16, 17 are dead at every target** (std ≤3e-6), plus 18/22/23 at cat1 t15 and 23 at cat5 t51 — the bbox-masked annulus at gated ~15px support leaves outward sectors empty for every place. Full builds have no dead STRUCTURE slots. **Defect 2 (mild):** `containment` edges fire 0/4 targets and `bilateral_symmetry` only 5/0/14/6 (gates are tight conjunctions; see below) — `part_offset` is ~85% of STRUCTURE edges. |
| t=0 vs tracked | **Zero-Gabor re-pooling is faithful; Z4 gating is not scale-faithful.** Legacy ungated tracked maps match the full front-end on the same frame at median cosine 0.73–0.99 (BOUNDARY weakest on cat5: 0.73–0.79; COLOUR/SURFACE/STRUCTURE ≥0.93). Z4-gated tracked maps drift much further (BOUNDARY 0.47–0.75, STRUCTURE 0.64–0.80) because the region-gated build derives its object frame from in-region anchors only, **halving support_radius (≈28–30px → ≈15–16px)** — descriptors are pooled at a different scale than enrollment. Within the gated lane consecutive frames are consistent, but gated-vs-enrollment comparison crosses pooling scales. STRUCTURE consecutive-frame cosine also collapses exactly at support-regime transitions (cat5 50→51: 0.31 cat-proxy; cat1 15→16: 0.45; cat5 238→239: 0.24 with BOUNDARY 0.61) vs 0.96+ at steady transitions. COLOUR is ≥0.976 at every transition. (cat5 239→240 cosine = 1.0 is an abstention artifact: the rebuild abstained and the previous map was reused verbatim — disclosed, not a stability result.) |
| Cat-vs-bg separation | **Proxy-limited.** Belief bboxes at cat1 t26 (16×25px) contain 0 full-build places and at cat5 t51 (12×17px) 1 place — separation is uncomputable there by construction. Only cat5 t239 (63×43px, 13 in / 137 out) supports it: COLOUR separates best (mean-vector cos 0.954, top slot Cohen's d 3.12), then BOUNDARY (cos 0.767, d 1.67), SURFACE (cos 0.884), STRUCTURE weakest (cos 0.956, L2rel 0.29). These are lower bounds on a tiny core region, not cat-vs-scene discrimination. |

## Numbers (exact, from channel_stats.json)

Drift vs full front-end on the same frame — median cosine (BOUNDARY /
COLOUR / SURFACE / STRUCTURE), matched-anchor pairs:

| target | legacy tracked | Z4 gated tracked | support full→Z4 (px) |
|---|---|---|---|
| cat1 t15 | .918/.986/.991/.990 (n=107) | .660/.962/.886/.641 (n=77) | 28.1 → 15.4 |
| cat1 t26 | .927/.987/.991/.988 (n=110) | .749/.975/.879/.802 (n=80) | 30.4 → 16.0 |
| cat5 t51 | .785/.991/.958/.929 (n=105) | .567/.934/.813/.657 (n=43) | 30.0 → 14.6 |
| cat5 t239 | .730/.980/.970/.927 (n=106) | .474/.972/.738/.784 (n=70) | 29.1 → 15.1 |

Gated STRUCTURE also inflates in norm (L2 ratio 1.10–1.65) at the smaller
support (annulus sits closer to gradient-dense interior). Legacy L2
ratios are 0.94–1.01 throughout.

Never/rarely-firing edge kinds (counts per target, cat1t15/cat1t26/
cat5t51/cat5t239): `amodal_link` 0/0/0/0 (gate: `t_junction ≥
FLAG_PRESENT_MIN ∧ border_own ≥ 0.05 ∧ gap_n ≤ 2.5`, evaluated after the
cocircular early-return; t-junction places numbered 5/8/22/6 yet the
conjunction never closed); `containment` 0/0/0/0 (gate: `r_lo ≤ 0.15 ∧
r_hi ≥ 0.45 ∧ gap_n ≤ 4 ∧ rel_angle ≤ π/3`); `bilateral_symmetry`
5/0/14/6 (gate: `|d_r| ≤ 0.05 ∧ mirror_err ≤ π/6 ∧ sym ≥ 0.5`). These
gates are documented as intentional in `continuity.py`; on 128px
cluttered cat frames they are simply very hard to satisfy.

Dead slots (std≈0 or ≥99% zero): `COLOUR[7]` in every full build (the
abstain slot is usually silent — by design on high-SNR input);
`STRUCTURE[16,17]` in every gated build, `STRUCTURE[18,22,23]` gated
cat1 t15, `STRUCTURE[23]` gated cat5 t51. No BOUNDARY or SURFACE slot is
dead anywhere. No lens map is constant anywhere.

Consecutive-frame stability (median cosine, cat-proxy / background
places): COLOUR ≥0.976 everywhere; BOUNDARY 0.88–1.00 except cat5
238→239 (0.61); SURFACE 0.76–1.00 (0.78 at cat5 238→239); STRUCTURE
0.96–0.99 at steady transitions but 0.24–0.56 at support-regime
transitions (cat1 15→16, cat5 50→51, 51→52 bg 0.29, 238→239).

## Bugs

**Fixed: none — no production code changed.** Every anomaly found traces
to a documented design choice rather than an unambiguous code defect:

1. **Gated support halving (top finding).** `build_place_map(region=…)`
   filters anchors before `object_frame` (documented "[v2 fovea]"
   semantics), so Z4's region threading rescales pooling. Not
   unambiguous to "fix": pinning support to the enrollment value would
   widen gated rings beyond the fovea (partially defeating gating) and
   needs concentration re-validation. **Recommended follow-up:** an
   opt-in `support_radius` override threaded from the previous map under
   `enable_motion_gated_places`, re-audited with before/after renders.
2. **Dead STRUCTURE outer slots in gated builds.** Consequence of (1)
   plus the bbox-masked annulus. **Recommended follow-up:** per-sector
   fallback (unmask a sector that would otherwise collect no votes) —
   semantics change, needs its own A/B.
3. **`amodal_link` / `containment` never fire; `termination` flag
   near-ubiquitous.** Intentional tight gates / presence definitions;
   loosening without evidence would be tuning to the audit. Report only.

## Tests

New `tests/test_z4_flags.py` (10 tests): all five Z4 flags default OFF,
opt-in sets them; `_robust_fg_keep` dominant-cluster behaviour;
cf-smoothing pulls an isolated mover's weight down (dorsal-level);
local-ordinal `max_edge_px` gate drops the long pair only; ref2d
population admits new tracks at first sight with zero refreshes and
retires tracks unseen >30 frames; motion-gate region + disjoint-jump
rejection + legacy passthrough when OFF.

Specified batch, exact result:

```
$ .venv/bin/python -m pytest tests/test_z4_flags.py tests/test_new_cues.py \
    tests/test_closed_loop_z3.py tests/test_m70_placemap.py \
    tests/test_m70_contracts.py tests/test_m70_hygiene.py -q
68 passed in 62.84s
```

Invariants re-verified this commit: `orchestration/binder.py` absent;
`READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346` (contracts.py:182);
`docs/verification/xray/` untouched; zero `cv2` in `p6ext/` +
`matching/m70/` (cv2 only under `scripts/`); `PLACE_MIN` unchanged;
legacy (flags OFF) paths untouched — this commit adds only the audit
script, its outputs, and tests.
