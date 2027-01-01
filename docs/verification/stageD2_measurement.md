# Stage D2 — opt-in hue veto in the disputed wall gate (measurement)

Implementation: `FigureConfig.hue_wall_override` (default False).
When on, disputed frontier pixels with consensus
`hue_disagree > shade_dir_du_max (0.25)` AND
`chroma_pair_strength >= shade_dir_cmin (5.0)` are vetoed —
overriding both the enc>=0.85 deep exemption and the
`_enc_deep_conn` exemption. Shadow pixels (`shadow >= 0.5`)
exempt; both-claims-pass admissions unaffected. Runner
pass-through: `runner._hue_wall_override`. Off = bit-identical
legacy (fixture test: grey scene masks identical).

Asymmetry by design: hue *agreement* is never evidence (fields
are 0/low where either flank is low-chroma); only strong
disagreement vetoes.

## Real-frame measurement (stride-1, width-128 harness)

Same-tree OFF vs ON (probe replays the unprompted enroll/track
loop; identical conditions both arms).

### cat5 (GT frames 51/100/150/180/210/236/239/244)

| frame | OFF IoU | ON IoU | Δ | OFF state | ON state |
|---|---|---|---|---|---|
| t51 | — (abstain) | — (abstain) | — | coldstart_flood | coldstart_flood |
| t100 | — (abstain) | — (abstain) | — | coldstart_flood | coldstart_flood |
| t150 | 0.4171 | 0.4154 | −0.0017 | popped | popped |
| t180 | 0.5170 | 0.5132 | −0.0038 | popped | popped |
| t210 | — (abstain) | — (abstain) | — | coldstart_flood | coldstart_flood |
| t236 | 0.4319 | 0.4380 | +0.0061 | popped | popped |
| t239 | 0.4125 | 0.4243 | +0.0118 | popped | popped |
| t244 | 0.5478 | 0.5485 | +0.0007 | popped | popped |

- popped-only mean: OFF 0.4653 → ON 0.4679 (Δ +0.0026, n=5)
- all-frames mean (abstain = 0): OFF 0.2908 → ON 0.2924 (Δ +0.0016)
- coverage 5/8 both arms; wrong-mask (IoU<0.10 popped) 0 both

### white (GT frames 60/115)

| frame | OFF IoU | ON IoU | Δ |
|---|---|---|---|
| t60 | 0.5805 | 0.5712 | −0.0093 |
| t115 | 0.4567 | 0.4516 | −0.0051 |

- popped-only = all-frames: OFF 0.5186 → ON 0.5114 (Δ −0.0072, n=2)
- coverage 2/2 both; wrong-mask 0 both
- both deltas inside the ±0.01/frame guardrail

(Note: OFF numbers here differ from the Stage-7 scoreboard
because Stage B/C changes are in this tree; D2 deltas are
same-tree OFF→ON only.)

## D2 verdict

Guardrails hold (white within ±0.01/frame, cat5 no popped loss,
coverage and abstain pattern unchanged, no wrong masks), but
the effect is ≈neutral: per-frame deltas are mixed-sign and
tiny except t239 (+0.0118, the motivating leak frame, mask
16407→15770 px). Consistent with D1: flank-pair hue disagreement
is a clutter/texture witness, so as a disputed-crossing veto it
trims a little leak and a little good growth. **Default stays
OFF.** The toggle ships opt-in with fixture tests
(opposite-hue region blocked, same-hue region entered,
low-chroma abstention bit-identical).

D3 (completion/seeds extension) precondition check: white
±0.01 ✓, cat5 no popped loss ✓. See Stage D3 notes for the
scoped extension and its own measurement.
