# Stage D3 — hue veto in completion cap (seeds descoped)

Implementation: completion `_wall` mask additionally includes
hue-veto pixels (`hue_disagree > 0.25` & `chroma_pair_strength
>= 5.0`, shadow < 0.5) under the same `hue_wall_override`
toggle. Same near-exterior geometry as typed walls: completion
additions within `close_radius` of exterior-connected
background are stripped; enclosed interior stripes survive
hole-fill (fixture: enclosed blue island in red block still
filled with toggle ON).

Seeds path deliberately NOT extended: seed candidates sit on
boundary evidence by construction, D1 measured hue disagreement
as a clutter/texture witness (cat5 exterior strong fraction
0.228 > GT-edge 0.190), and white t115 is already seed-starved
(kept=71, A0). A seed veto would need its own measurement
programme. Completion-only shipped, opt-in, default off.

Fixture hunt note: across 9 synthetic geometries (channels,
islands, thin rings, muted contrasts) the typed-wall cap
already subsumes the hue cap at completion — the union fires
only where typed walls are weak yet flank-pair hue
disagreement is strong on a near-exterior addition.

## Measurement (stride-1, same probe harness)

D2-ON (growth only) vs D3-ON (growth + completion), and
cumulative vs OFF. Popped frames only in means; coverage and
wrong-mask (IoU<0.10) alongside.

### cat5 (popped: 150/180/236/239/244; abstain 51/100/210 both arms)

| frame | OFF | D2-ON | D3-ON | D3−OFF |
|---|---|---|---|---|
| t150 | 0.4171 | 0.4154 | 0.4139 | −0.0032 |
| t180 | 0.5170 | 0.5132 | 0.5124 | −0.0046 |
| t236 | 0.4319 | 0.4380 | 0.4326 | +0.0007 |
| t239 | 0.4125 | 0.4243 | 0.4343 | +0.0218 |
| t244 | 0.5478 | 0.5485 | 0.5487 | +0.0009 |

- popped-only: OFF 0.4653 → D2-ON 0.4679 → D3-ON 0.4684
- all-frames: OFF 0.2908 → D3-ON 0.2927; coverage 5/8 all arms;
  wrong-mask 0 all arms

### white (t60/t115, both popped all arms)

| frame | OFF | D2-ON | D3-ON | D3−OFF |
|---|---|---|---|---|
| t60 | 0.5805 | 0.5712 | 0.5707 | −0.0098 |
| t115 | 0.4567 | 0.4516 | 0.4492 | −0.0075 |

- popped-only = all-frames: OFF 0.5186 → D3-ON 0.5100 (−0.0087)
- coverage 2/2; wrong-mask 0

### F9 guardrail

Textured cast-shadow coverage with toggle ON passes the same
thresholds as legacy (0.65 at scale 0.30, 0.50 at scale 0.15;
measured legacy 0.555) — `tests/test_stageD3_completion.py`.

## D3 verdict

Guardrails hold cumulatively (white within ±0.01/frame —
t60 −0.0098 is the tightest — cat5 no popped loss, F9 intact,
coverage/abstains unchanged, no wrong masks), effect ≈ neutral.
**Default stays OFF.** The toggle now covers growth + completion
under one opt-in; seeds extension descoped above. No default
flip is justified by these numbers.
