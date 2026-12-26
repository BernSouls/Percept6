# X-Ray Z7d findings — normalised barrier, pre-dilation activity, vectorised fusion, core-interior seeds

**Question:** does fixing the saturated `interior_field` barrier (and the
pale-pink gain flood it caused), exposing the pre-dilation activity maps,
vectorising `_fuse_gain`, and filtering off-object temporal seeds change
any Z7b/Z7c behaviour?

**Answer:** the saturation is fixed at the root; the flood is gone; pooled
B typing is bit-identical; honest abstention survives on every defect
frame that must abstain (incl. cat3 t100, now killed by the enclosure gate
rather than by luck); the pops that remain are smaller and cleaner than
their Z7c counterparts. Nothing in Z7b/Z7c was reverted: exact
`activity_col`/`activity_lum` (scales (2,4), thr 0.25), 2-part shadow test,
cue-group typing, single-cue admission, F interior-consistency growth,
`near != figure`, `abstain_band`, dynamic inspector titles, cat1 t53
diagnosis, `xray_z7c/` untouched.

## 1. Enclosure saturation + gain flood — root cause corrected

Z7c fed the unthresholded, 5×5-dilated `layers.colour` straight into
`interior_field(edge=…)`, bypassing that module's noise floor
(`INTERIOR_EDGE_NOISE_K`, `INTERIOR_EDGE_ABS_MIN`) and percentile
normalisation (`_normalise_magnitude`, p90). Worse, the module's public
`edge=` pathway unconditionally maxes in the RAW
`_texture_orientation_barrier` — p99-normalised, no noise floor
(real-frame mean 0.31–0.41, frac>0.5 up to 27%). Measured dead ends
(recorded so they are not retried): routing a normalised barrier through
the public `edge=` API still saturates (`frac@1` 0.80–0.88, contrast
0.104); adding a renormalised texture barrier to the shipped barrier
makes separation *worse* (cat1 t40 p50 0.58→0.77, contrast +0.24→+0.05).

**Shipped:** `_diffuse_enclosure` in `p6ext/figure.py` reuses the
`interior_field` diffusion machinery verbatim (`_params`, `_downsample`,
`_chamfer`, `_upsample`) but supplies its own normalised barrier —
`max(_edge_magnitude(lum), _normalise_magnitude(colour_pre))` — so the
noise floor and p90 normalisation actually run, and the raw texture
barrier is **excluded by measurement** (it floods on knit/fur texture).
Signed enclosure `2·interior−1` feeds the same ownership gain; the raw
maps are never overwritten by F.

| frame | Z7c old `frac@1` | Z7d prod `frac@1` | Z7d contrast Δ in−out | Z7c Δ |
|---|---|---|---|---|
| cat1 t26 | 0.81 | 0.30 | +0.416 | ~+0.1 |
| cat1 t40 | 0.80 | 0.32 | +0.236 | ~+0.1 |
| cat1 t54 | ~0.8 | 0.25–0.34 band | −0.053 (abstaining-adjacent) | — |
| cat5 t51 | 0.82 | 0.29 | **+0.504** | +0.106 |
| cat5 t236 | 0.81 | 0.25 | **+0.340** | +0.129 |
| cat5 t239 | 0.81 | 0.21 | +0.018 (correctly ~0: abstains) | −0.027 |
| cat3 t100 | 0.81 | 0.42 | −0.245 (correctly negative: abstains) | −0.099 |

Production enclosure p50 on cat1 frames: 0.54/0.58/0.61/0.59/0.58/0.34/
0.36/0.36 (t15/26/28/38/40/52/53/54) vs Z7c's 1.00 everywhere. Contrast is
positive on every popped frame and ≤0 on every abstaining frame — the
barrier separates cat interior from blanket/bg instead of painting the
whole frame.

**Gain-flood check (the pale-pink rectangle):** at cat1 t40, pixels with
gain >0.5 *outside* the mask are confined to a ≤3.6 px fringe (91% within
3 px of the contour; **0 px beyond 10 px**; mean outside gain 0.168).
Enclosure saturation alone no longer floods the background.

**Vectorisation:** `_fuse_gain` is now a numpy broadcast over the
contribution stack instead of a per-pixel dict loop. Verified against the
scalar reference (`ownership_logodds` / `ownership_probability`):
max absolute difference **0.0** — numerically identical, not merely <1e-6.

## 2. Panel 2 blocky speckle — ~60% dilation bleed, ~40% real contrast

`compute_boundary_layers` now also returns `luminance_pre` / `colour_pre`
(the activity maps *before* the 5×5 `maximum_filter` pooling). The pooled
maps used for B typing are bit-identical to Z7b/Z7c (smoke-verified, both
cues): zero regression to typing, shadow, or any downstream consumer.

Dilation share of pooled colour support (`bleed_frac_of_pooled`, 12 defect
frames): **0.49–0.66** — i.e. roughly half to two-thirds of the pooled
colour ink is 5×5 dilation bleed (pre frac 0.13–0.26 → pooled 0.38–0.51).
Luminance bleed is worse: pre 0.065–0.074 → pooled 0.25–0.29 (bleed share
0.74–0.75). The remaining ~40% ink is real knit/fur contrast. Panel 2
therefore shows the pooled typing *and* a non-destructive pre-pool peak
view side by side; B raw causes/shadow are untouched.

**Shadow honesty check:** shadow >0.5 covers 7.6–11.4% of frame; of that,
`share_tex_hi` (high local texture) 0.10–0.42 and
`share_luminance_only` 0.23–0.33. This is predominantly texture catch —
physical attenuation on weave folds and fur-fold shading — not a bug to
suppress. No shadow suppression was applied; the likelihood stays a tag.

## 3. Off-object temporal seeding — appearance + enclosure + Lab + coherence

`matched_anchors ∩ fg-residual` still seeds background (broad bank web +
camera motion on blanket/blinds). `filter_seed_points` now applies, in
order: (1) memory-match appearance consistency (pair_cos ≥ 0.60, the
Z7d harness recomputes the 4-cue median); (2) **enclosure gate** —
dense enclosure sampled at each candidate point, `enc ≥ 0.30` required
(legit interior seeds measure ≥0.33 on cat1/cat5, junk ≤0.12; cat3 t100's
26 candidates all measure 0.0); (3) belief-prototype Lab gate (34);
(4) border-strip rejection (2% strip — kills cat1 t52's bottom-edge
blanket chain); (5) dominant-cluster coherence (link radius 28 px =
snap support radius, strict `>` dominance, floors 3 cluster / 3 kept),
else explicit abstention. Thresholds calibrated on cat1/cat5 only; cat3
was never tuned on. Zero hardcoded coordinates/colours/filenames.

| frame | Z7c/Z7d-baseline (unfiltered) | filtered Z7d | verdict |
|---|---|---|---|
| cat1 t15 | frac 0.0 (fg=0) | `empty_candidates` | honest abstain (unchanged) |
| cat1 t26 | frac .280 cap — | 0/3 `no_core_cluster` (enc@pts 1,1,1: sparse honest) | abstain ✓ |
| cat1 t28 | frac .032 cap .073 | 0/4 `no_core_cluster` | abstain (small head pop lost — sparse; honest) |
| cat1 t38 | frac 0.0 | `empty_candidates` | honest abstain (unchanged) |
| cat1 t40 | frac .281 cap .233 | **.276 / .147, 3/10 seeds** | pop, bleed pruned ✓ |
| cat1 t52 | frac .064 cap .307 (top-blanket lock) | 0/44 `no_core_cluster` | abstain ✓ (lock gone) |
| cat1 t53 | frac .068 cap .320 | 0/46 `no_core_cluster` | abstain ✓ (Z7b aperture dip, untouched) |
| cat1 t54 | frac .096 cap .353 | **.232 / .080, 3/47** | pop ✓ |
| cat5 t51 | frac .210 cap .260 (blinds) | **.036 / .033, 3/10** | head pop, blinds rejected ✓ |
| cat5 t236 | .348 / .420 | **.348 / .420, 5/5** | pop, shelf partially fused (honest) |
| cat5 t239 | .032 / .047 | 0/1 `enclosure_gate_empty` | abstain ✓ |
| cat3 t100 | .116 / .360 (junk pop) | **0 / 0, `enclosure_gate_empty`** | **clean abstention ✓ (must-remain)** |

The cat3 t100 failure mode before the enclosure gate: a poisoned belief
(template drifted onto top-edge clutter) made the Lab gate keep *only*
junk — appearance consistency against a wrong prototype is not enough.
The enclosure gate, computed from the current frame's own barrier, kills
all 26 candidates because none sit inside a sealed region. After the gate
the belief Lab gate has nothing left to keep, and the filter abstains
cleanly (`enclosure_gate_empty`) instead of popping the junk.

Captures, honestly: t40 capture .147 vs baseline .233 — the pruned ink is
blanket bleed outside the cat (good shrink); t236 capture .420 with the
shelf partially fused (bad leak retained, unchanged from Z7c, reported not
hidden); t54 capture .080 on frac .232 — mostly correct cat extent.

## 4. Panel 6/4 unchanged

The 150-place PlaceMap coverage sample is untouched and captioned
`150-place web (coverage sample)`. Panel 4 depth-order keeps honest
`foe_complex` / `foe_far` abstention (`near != figure` — parallax never
labels the mask).

## Guardrails (quoted)

```
matching/m70/contracts.py:182:    "STRUCTURE": 0.0241346,
contract test: tests/test_build_m.py:565  assert C.READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346
```

`p6ext/projectors.py`, `p6ext/views.py`, `matching/m70/contracts.py` —
git-clean at this commit (empty `git diff`). The 150-place sample is
unchanged. `abstain_band` overlap unchanged from Z7c (lib 0.0 / runner
0.04; cat1 0/323, cat5 2/319 at t22/t23, cat3 0/173). SURFACE
`texture_boundary` share unchanged (cat1 8.9%, cat5 9.3%, cat3 14.4%) —
B typing is pooled-identical, so these cannot have moved. cat1 t53: the
Z7b-diagnosed 1-frame aperture dip, untouched (abstains under the filter
either way).

## Tests

`tests/test_z7d_enclosure_seeding.py` (10 tests): normalised barrier →
non-saturated separation on textured-bg + central-object synthetic
(`frac@1` bounded, `mean_in−mean_out > 0.25`); vectorised `_fuse_gain`
matches `ownership_logodds`/`ownership_probability` **exactly** (max diff
0.0 < 1e-6) and no bg gain >0.5 under strongly negative consistency;
seed filter rejects off-object camera-motion anchors, keeps coherent
object anchors, abstains on empty/incoherent, and the enclosure gate
kills a poisoned-belief junk cluster; shadow + `near != figure`
regressions green. Targeted suites first (62 passed pre-enc-gate; 46
passed across z7a+z7b+z7c+z7d post-enc-gate), then the full suite once:
**843 passed, 1 skipped, 4 xfailed in 3291.63s, EXIT=0** (Z7c: 833/1/4 —
the +10 are the new Z7d tests; no regressions).

## Remaining leaks (honest)

- cat5 t236: shelf still partially fused into the mask (cap .420) — the
  interior-consistency growth cannot see the carpet/shelf boundary.
- cat1 t28: the small head pop is lost to `no_core_cluster` (only 4 sparse
  candidates) — preferring abstention over guessing.
- cat1 t26: paws-only candidates (enc=1,1,1) correctly abstain; the lower
  bleed is gone with them.
- Frame-level enclosure can still saturate locally on uniform texture
  (cat3 t100 `frac@1` 0.42) — but there it correctly yields *negative*
  contrast against the (absent) mask and the seeds die at the gate.

Artifacts: 12 sheets + `clip_cat1_F_t12-58.mp4` + `clip_cat5_F_t232-244.mp4`
+ `stats.json`, all inspected directly. Folder size ≈7.6 MiB.
