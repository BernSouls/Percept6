# Stage 3 — frontier-step hue veto: measured, then DELETED (binary verdict)

## Hue veto (D2/D3 flank-pair + frontier-step prototype) → DELETE

History: D2/D3 shipped an opt-in (default-off) veto on the D1
8px flank-pair fields. Measured near-neutral (cat5 popped-only
+0.0026/+0.0005, white at guardrail edge) because flank-pair
hue disagreement fires across clutter stripes (D1: cat5
exterior strong-frac 0.228 > GT-edge 0.190).

Frontier-step prototype (candidate px vs admitted-neighbour
mean unit chroma, both C>=5.0, du>0.25, shadow<0.5; growth
loop, temporary env switch for A/B only):
- F9 textured-shadow fixture: PASS (4/4) with veto on.
- Trace A/B (stride-1, current tree, unprompted): lanes
  killed at user instruction after 35:41 CPU each, reaching
  only cat5 t150 (OFF 0.4127 vs ON 0.4222, +0.0095, n=1 cell
  — no conclusion permitted), abstains identical to t100.
  No white data, no popped-only estimate.

**Verdict: DELETE all hue veto code** — frontier prototype,
D2 gate, D3 completion union, `hue_wall_override` cfg field,
runner passthrough, and the now-unused D1 consensus export
(`hue_disagree`/`chroma_pair_strength` fields,
`_hue_pair_fields`, `hue_cmin`). Rationale: no meaningful
evidence of benefit at any sample size we are permitted to
conclude from (n=1 frontier delta; D2/D3 neutral at n=5/n=2),
per-iteration cost in the growth loop, and the standing
ship-or-delete rule — a permanent default-off dual path is
not kept. D1/D2/D3 measurement docs remain as history;
their tests were removed with the code. If hue cross-talk is
ever revisited, it starts from the prototype description
above, measured properly, with no legacy flag.

Note: the Stage-2 winning-axis fix to `_hue_pair_fields`
was superseded by this deletion (committed in Stage 2,
deleted here — the export it fixed no longer exists).

## M7 border_enc_connected → DELETE

Stage B/M7 (connected-interior border exemption) evidence
was n=2 cat3 frames only (t50 +0.0025, t100 +0.0108, both
popped both arms) — underpowered by the standing rule.
Deleted: `border_enc_connected` cfg field,
`connected_interior_points` helper, `point_enc_conn` filter
parameter and branch, runner wiring. The raw
`point_enc >= border_enc_exempt` exemption is the single
production path (legacy-pin test). No default-off flag
remains for M7.
