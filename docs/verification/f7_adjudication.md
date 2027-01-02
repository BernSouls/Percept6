# F7 adjudication (Stages 1–4 measurement sweep)

Method: `scripts/f1_probe.py` (SKIP_PARITY=1, closed-loop runner
capture, targets = capture indices). GT lookup uses the N6-correct
source mapping (capture k → source 2k); IoU is reported only where
an exact source-frame GT mask exists. Raw numbers:
`f7_measurements.json`. F1 baseline preserved in `f1_baseline.*`
(unchanged by this sweep).

| target | mask_frac F1 → now | IoU (correct mapping) | verdict |
|---|---|---|---|
| white:t15 | 0.1842 → 0.1671 | — (no GT @src30) | accept |
| white:t30 | 0.2686 → 0.2266 | 0.5589 (Part I live 0.5974) | accept-with-flag |
| cat1:t15 | 0.3831 → 0.3350 | — (no GT @src30) | accept |
| cat1:t26 | 0.4051 → 0.3478 | **0.7960** (Part I live 0.6475) | accept (improved) |
| cat3:t15 | 0.4383 → 0.3730 | — (no GT @src30) | accept |
| cat3:t25 | 0.4108 → 0.3275 | **0.5031** vs t0050 (Part I 0.3930) | accept (improved) |
| cat5:t15 | 0.0 → 0.0 (`coldstart_flood`) | — | accept (honest abstain) |
| cat5:t51 | 0.0 (abstain) → 0.4893 pop | None (no GT @src102) | accept-with-flag |

[Stage F drift fix] cat3:t25 GT frame corrected t0100 → t0050:
`f7_measurements.json` records gt_frame=50 (stride-2 capture
k25 ↔ source frame 50); t0100 would be capture k50.

## Per-target notes

- **white:t30 (−0.042 cumulative mask, IoU −0.039 vs Part I live).**
  Part I ablated the F3-era delta to wall gate −0.011 + F2-era
  enclosure −0.012 (marginal, no retune). Stages 1–4 deepen the
  shrinkage (deep-exemption now gates disputed texture admissions
  in unconnected pockets; N1/N3 enclosure changes). The mask loss
  is concentrated in disputed admissions on the subject's own
  MULTI-typed texture — the F3-measured leak defence trades white
  coverage for cat3/cat1 leak removal (cat3 dispute_co 6325→3889
  era). **Accept-with-flag**: no revert (mechanism is the measured
  leak defence; cat1/cat3 IoU both improved under correct mapping),
  flag for any future white-specific probe.
- **cat1:t26 IoU 0.7960** under the correct GT mapping (src52).
  The F1-baseline 0.6713 was scored against the wrong frame
  (t0026) and is void; Part I live (correct mapping) was 0.6475.
  Stages 1–4 improve cat1 t26 by +0.15. **Accept.**
- **cat3:t25 IoU 0.5031** vs Part I 0.3930: improved; mask drop is
  leak removal (warmfloor/dispute shrinkage), not subject loss.
  **Accept.**
- **cat5:t51 now pops** (mask 0.4893, seed_source `both`) where F1
  abstained (no seeds). IoU is *not* scored — no GT mask exists at
  source frame 102, and nearest-frame substitution is exactly the
  N6 defect. **Accept-with-flag**: the pop is cold+temporal sourced
  (not provisional), enc_contrast 0.249 (weak); legitimacy cannot
  be verified without GT@102. Do not cite a cat5:t51 IoU.
- **cat5:t15** `coldstart_flood` abstain: honest (F1 flooded).
  **Accept.**

## Shadow-reset adjudication (F3/S5b `_grounded | _shadow_bypass`)

Probed with an ablation module (shadow term removed from
`_reset_ok`): on a synthetic shadowed-same-hue smooth-background
leak scene (292 px admitted into the darkred zone) AND on a
legitimate textured-shadow subject scene (1078/1087 shadow-side px
recovered), results are **bit-identical with and without** the
shadow term — the term neither causes the leak-scene admissions
(disputed-path admissions within depth budget) nor is required for
shadow recovery in these scenes. The historical F9 measurement
(depth-0-only grounding dropped textured-shadow coverage
0.909→0.39) remains the evidence for keeping it. **Verdict: keep,
no change.** The leak-scene admissions are a disputed-depth budget
matter, not a shadow-reset matter.

## F5 `_bilateral_lstd` adjudication

Contract probes: (a) units — `_rgb_to_lab` yields L∈[0,100]
Lab, sigma=20 coherent; (b) flat input → 0; (c) material seam
(z7g scene, std7 iso vs std1 iso, same mean colour): own-side
reading preserved on the textured side (6.13 near-seam vs 6.4
interior), blended on the smooth side (3.7 vs 0.97) exactly as the
docstring's same-colour caveat states (weights ~1 when dE~0);
(d) frame-border bias: uniform-texture lstd at col0 6.71 vs
interior 6.33 — no systematic padding bias (bilateral weights
down-weight padded duplicates of unlike material; like-material
duplicates are the material itself). **Verdict: no defect
demonstrated; no change.** The z7g seam test
(`tests/test_z7g_fixes.py`) remains the regression anchor.

## Stage-4 code change in this sweep

Deep-exemption: the disputed wall gate's enc≥0.85 exemption now
reads the seed-connected deep-enclosure mask (S7 canonical
"inside") instead of raw enc≥0.85, and that mask is computed
whenever `par_waive_connected` is set (no longer parallax-gated).
Legacy cfg falls back bit-for-bit. Synthetic discrimination:
unconnected deep island notch admitted 105/105 (legacy) vs 24/105
(connected).
