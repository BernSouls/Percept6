# Delta f12e0ec → 79ba105 (frame 15, all tags)

Renders: this directory (fresh captures at HEAD; cat1/cat3 panels at
`6c77898`, cat5/white re-rendered at `79ba105` after D3d+).
Stats: `channel_stats.json` (merged per-tag sections).
Baselines: `../xray_channels_postH/channel_stats.json` (white only) and
`../commitH2_scoreboard.json` (edge totals at f12e0ec lineage).

## Per-tag (fresh renders)

| tag | places | belief bbox @t15 | SURFACE slot30 (full map) | figure mask_frac / capture |
|---|---|---|---|---|
| cat1 | 150 | on cat [2,32,48,99] (from t15) | med 0.0, 78.7% zero | 0.070 / 0.087 |
| cat3 | 150 | None (abstain) | med 0.0, 86.0% zero | 0.445 / 0.580 |
| cat5 | 150 | None (abstain; was blinds box) | med 0.0, 86.7% zero | 0.000 / 0.000 |
| white | 150 | carryback t6 [46,38,104,86] | med 67.9, 16.7% zero | 0.188 / 0.633 |

White old→new: slot30 median 93.97 → 67.89 (%0 0 → 16.7); figure
mask_frac 0.189 → 0.188, capture 0.597 → 0.633; consensus multi_cue
4178 → 4178 (unchanged); dead slots 0 → 0 (all tags).

## Fix effects (measured during the programme)

- **FIX-7** (`e528259`) per-kind presence rates: cached BOUNDARY
  flag slots >0.2 — cat1 corner 144→128, junction 142→104,
  vertex_junction 108→69, t_junction 0→0; white junction 59→25,
  vertex 55→19. t_junction sensitivity preserved (cnt1 → 0.221).
- **D3c** (`ab8dbb9`) measured shade floor pre-amplification: white
  slot30 median −28% in fresh renders (cached-field replication
  −64% at med+1.25·MAD); cats retain only 13–21% populated places
  (was ~100% populated by amplified micro-shading).
- **D3d/D3d+** (`6c77898`, `79ba105`) belief floor 16 fg points:
  cat5 magenta blinds bbox (postH panel) → None at all frames ≤15;
  stub probe: 12-pt cluster abstains at conf 1.0, 20-pt activates.
- **D3b** verify-only: cat1 t15 provisional seeds, mask_frac 0.3882
  (< 0.45 flood cap), place capture 0.8451 vs baselines 0.067/0.087.
- **FIX-6** (`6863998`) CO-19 scale-aware T-junctions, CO-8 bar
  termination, CO-20 balance floor, U3c cut-minted T-contacts,
  FF-14.2 arc-midpoint Gabor sampling — unit probes pass.
- **D1** (`3e8dbf9`) ORIENTATION_SEGMENT spine class restored.
- **D3e** verify-only: pinned diagnostic sites (funnel/separation
  null-bbox handling, cue-count resets, evidence archive+live
  partition, stage3_scores clearing) all honest at HEAD.
