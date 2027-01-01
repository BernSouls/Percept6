# Stage D1 — hue-pair signal & separation measurement (no gating change)

Export: `BoundaryLayers.hue_disagree` / `chroma_pair_strength`
(consensus.py, read-only; raw maps and cause typing untouched;
`both_achroma -> 0` behaviour in consensus typing unchanged).
Per pixel: max over horizontal/vertical flank pairs at
±texture_offset (4px) of the Lab unit-chroma distance |du| where
both flanks have chroma >= 5.0 (figure shade_dir_cmin convention),
and the paired min-side chroma. Zero where either flank is
low-chroma (white/grey/dark abstain). None for greyscale.

## F9 cast-shadow hue stability (measured directly)

| fixture | median \|du\| across step | shadow likelihood |
|---|---|---|
| pure cast x2 (90,60,40)->(180,120,80) | 0.0056 | 0.856 |
| cast x1.78 gamma-ish ->(160,105,70) | 0.0250 | 0.845 |
| material hue change (150,100,60)->(60,90,170) | 1.8436 | 0.000 |
| achromatic step (60,60,60)->(170,170,170) | 0 (C=0 both sides) | 0.000 |

Hue direction survives the gamma-domain multiply on this fixture
family by a wide margin under figure's 0.12 shadow-step allowance
(0.006-0.025), while a genuine material hue step reads 1.84.
Not assumed from linearity — measured on the fixture.

## Real-frame separation (stride-1 width-128, GT regions)

Strong-veto candidate = hue_disagree > 0.25 AND
chroma_pair_strength >= 5. Fractions per region:

| frame | GT edge | GT interior | exterior | edge cps>=5 frac |
|---|---|---|---|---|
| cat5 t239 | 0.190 | 0.133 | 0.228 | 0.917 |
| white t60 | 0.005 | 0.090 | 0.000 | 0.077 |
| white t115 | 0.001 | 0.045 | 0.000 | 0.144 |

Median |du| where both flanks >= 5: GT edge 0.084-0.116 across
frames, interior 0.095-0.116 — no clean edge/interior separation
at the flank-pair level. On cat5 the exterior (clutter) strong
fraction exceeds the GT-edge fraction: the signal fires
throughout clutter texture, not specifically at the subject
boundary. On white the GT boundary is mostly low-chroma
(cps>=5 frac 0.08-0.14 at the edge) so the field abstains there
as designed, while interior texture still produces 4.5-9%
strong candidates.

## D1 verdict for D2

The export is sound and the shadow-stability precondition holds
with margin, but flank-pair hue_disagree is a *texture/clutter*
witness more than a *boundary* witness at offset 4. D2 therefore
must remain opt-in, disputed-crossing-only, and measured
per-frame with the full guardrail table (popped-only, coverage,
wrong-mask) before any default consideration. No gating uses
these fields yet.
