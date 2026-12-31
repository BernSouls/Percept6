# Upgrade #3 evaluation — pooled tensor frame vs centroid-radial blend

**Decision: DROP the tensor candidate; the shipped centroid-radial /
polarity blend (`frame_mode="radial"`, Commit D/F15 + R1 slerp) stays
the default.**  Pre-registered rule: keep only if fewer >45° jumps AND
equal-or-better TPR in the harness below.  The pooled margins pass by
a hair (≤1%, n≈874 matched pairs — noise level) while the largest
single cell (real video TPR) regresses, and switching the default
frame would invalidate the fitted readout scales for that margin.
The tensor wiring was removed again after this evaluation; the
harness is preserved as `docs/tensor_frame_eval_harness.py`.

## Candidates evaluated

- `radial` (shipped): radial axis blended toward the directed mean
  gradient (polarity) on the coherence × r_norm smoothstep weights.
- `tensor`: pooled structure-tensor dominant-gradient AXIS (second
  moments over the polarity support box, mod π), directed toward the
  radial side (contrast-inversion clean), blended in the same slot
  with harmonic-mean confidence weight; conf < 0.5 → polarity target.
- `tensor_pol`: same axis directed toward the polarity instead.

## Harness

Synthetic scenes (3 seeds, 240², ellipses + scribbles on a uniform
backdrop) × transforms with known ground truth:
sub-pixel translation (2.3, −1.7)px, 25° rotation (cv2 warpAffine),
contrast inversion.  Real video: cat1.mov frames 0–6 at 480×270,
consecutive pairs.  Matching by transformed position (tol 4px
synthetic / 12px video); jumps = fraction with wrapped frame error
> 45°; TPR = fraction whose readout-NN (scale-normalised Euclidean)
equals the position-matched counterpart.

## Results (matched n / jump rate / TPR)

| cell        | radial            | tensor (radial-dir) | tensor_pol       |
|-------------|-------------------|---------------------|------------------|
| subpix      | 129 / 0.000 / 1.000 | 129 / 0.000 / 1.000 | 129 / 0.000 / 1.000 |
| rot25       | 111 / 0.027 / 0.027 | ~~99 / 0.030 / 0.030~~ | ~~99 / 0.061 / 0.030~~ |
| invert      | 129 / 0.000 / 0.930 | 129 / 0.000 / 0.977 | 129 / 0.000 / 0.930 |
| cat1 video  | 517 / 0.023 / 0.706 | 517 / 0.021 / 0.698 | 517 / 0.027 / 0.696 |
| **pooled**  | 874 / 0.024 / 0.703 | 874 / 0.016 / 0.708 | 874 / 0.023 / 0.700 |

> [Commit H correction] The rot25 row was originally computed with an
> inverted transform pairing: the harness used R(+25°) position
> prediction with dphi=+25°, but cv2.getRotationMatrix2D(+25°) moves
> points by **−25°** in atan2(dy,dx) convention (probe-verified:
> (80,50)→(77,37) about (50,50)), so rot25 position matches were
> largely spurious (n=99 of 450).  Corrected pairing (R(−25°) tf,
> dphi=−25°) for the shipped radial mode: **n=111, jumps 0.027,
> TPR 0.027** — essentially the originally reported tensor value
> (0.030), i.e. the candidate's only clear synthetic win was a
> pairing artifact.  The tensor cells cannot be recomputed (wiring
> removed at drop time) and are struck through; the pooled row
> retains them for the historical record.  The DROP decision is
> unaffected — it rested on the video TPR regression (0.698 vs
> 0.706) at noise-level pooled margins — and is strengthened by
> this correction.  Harness sign fixed in
> `docs/tensor_frame_eval_harness.py`.

Exact-transform cells (sub-pixel translation, rotation by 90°/180°,
checked separately) are bit-equivariant for all modes (0 jumps).
The tensor candidate's only clear win is rot25 jump rate
(0.030 vs 0.091, 6 places) — second-moment axes are stabler than the
cancellable signed mean under resampling rotation.  Its video TPR
regresses (0.698 vs 0.706, 4 places of 517) and its video jump win
is one place.  Under the pre-registered rule applied per-cell, TPR
is not equal-or-better where it matters most; applied pooled, both
margins are ≤1% — indistinguishable from noise at this harness size,
and far below the cost of refitting all readout scales to a new
frame convention and revalidating.  `tensor_pol` fails pooled TPR
outright.  Revisit only with a larger harness showing a clear
(≥3%) jump reduction at no TPR cost.
