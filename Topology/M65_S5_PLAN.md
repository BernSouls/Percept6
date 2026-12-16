# M65 STAGE 5 PLAN — SEGREGATED CHANNELS: RELIABILITY/COHORT FUSION, SCORE-PRESERVING SPEEDUP, SURFACE PATCH POOLING

Branch `arena/2d9c01ff-percept6`. Base: Stage 4 complete at `d05b66f`
(`Topology/M64_S4_REPORT.md`). This file is the persisted Stage 5 spec so context
compaction cannot wipe it again.

Settled architecture (unchanged, MANDATORY): **Phase 2R ON + MATERIAL_CLIQUE_KNN_K=6 +
MATCH_SEGREGATED_CHANNELS=True** over the joined graph, `MATCH_CHANNEL_DENSE_FIELD=True`.
No legacy OFF-flag / monolithic re-runs; comparison is strictly against the recorded
Stage 4 baselines (`Topology/m64_stage4_dev41_summary.json`,
`m64_stage4_multiview_dev42_summary.json`, `m64_stage4_confirm_summary.json`):

- DEV 192 single view: `seg_default` AUC **0.8958**, top-1 **0.7708** (N .9583 / M .8958 / F .8333).
- MV DEV 64×4: 000-000 .7083, 045-000 .8333, **066-117 .9583/.8750**, 066-243 .8750,
  best-of-4 .9375.
- CONFIRM (DO NOT re-run in Stage 5): overall .9306/.8750.

Hard rules for Stage 5:
- Do NOT modify early-vision lenses (`perception/`, `lenses/`). Matcher engineering only.
- Defer `dynamics/settle.py` (SettleLoop / object_envelope); leave `consolidator.py` retired
  (`Topology/guard.py` bans it).
- ZERO reserved-set leakage and ZERO CONFIRM peeking: never fit on the 16 reserved objects;
  do not tune on or re-run CONFIRM. Any score-changing aligner change recalibrates a
  SEPARATE `matching/channel_null_profile_s5.json` only on the 16 reserved objects
  (`work/tools/m64_channel_null.py` style, `--verify` 1e-9), leaving Stage 4's frozen profile
  untouched.
- Keep Stage 4 defaults OFF/intact until Stage 5 DEV passes & is explicitly verified.
- Commit and push every milestone and checkpoint.

## 1 — Stage 5 recon accepted: global 2D Hough transform gate is a DEAD END

Accepted; no further work on global 2D rigid (dx, dy, scale, dtheta) Hough voting.
ETH-80 views are 3D out-of-plane rotations where parts foreshorten, stretch and self-occlude
non-rigidly (same finding as `matching/placement_frontdoor.py` dx IQR 49 / dtheta IQR 2.9 rad).
Viewpoint variation belongs in view-tuned snapshots (multiview / best-of-k) and local
flexible matching, not in a global 2D rigidity assumption.

Measured on the probe pair (apple/2 066-063 vs 066-117, Stage 4 config, default
`align_channel_symmetric`) during Stage 5 recon:

| test | result |
|---|---|
| pooled Hough voting over all same-class anchor pairs | 16,134 votes / 12,808 bins; top bin (0,0,0,0) 0.17–0.23 % share — identity artefact, flat |
| top-k-per-row Hough (k=1,2,3,5; weighted/unweighted) | 1,487–6,433 votes; top bin 0.28–0.43 % — flat in EVERY variant |
| per-node local-scale circle gate rows kept (R=2/3/4) | B 375/397/409 of 704, C 84/87/87 of 99, S 551/718/826 of 1357, ST 80/104/129 of 270 |
| hard transform gate (pooled hypothesis, one direction) | SURFACE .373794→.106799–.214815; BOUNDARY .377873→.022734 strict / .178849–.225717 fallback — collapses score |
| dense-map residual vs identity | SURFACE p50 89.5 px (p10 20.6, p90 187.7; ≤5 px 0.7 %); BOUNDARY p50 74.9 px (≤5 px 4.3 %) |
| row top-1 residual | corr(dx,x) −0.32, corr(dy,y) −0.50 (SURFACE) — no coherent rigid frame |

Why the gate fails: the dense mapping is not transform-coherent (median residual vs identity
75–90 px), so a single similarity cannot keep the positive cells; gating destroys the score
even though it cuts time 3–80× and usually clears `budget_exhausted`. Per
`placement_frontdoor.count_scores`, transform voting was already measured useless on FIT;
M18 + this recon agree.

Stage 4 probe baseline (for gate-OFF bit-identity checks): `align_channel_symmetric` on the
probe pair (default params, 267 s): BOUNDARY .378200 (exh, r1, rev, nmap 532, t 94.9 s),
COLOUR .474028 (r3 fwd, 91, 2.6 s), SURFACE .373718 (exh, r1, fwd, 1120, 28.4 s),
STRUCTURE .458482 (r3 fwd, 193, 4.9 s); `view_record` fused **0.273489811806447**,
t_align 125.621 s.

## 2 — Execution plan (in order)

### Step 1 — Instant win: calibrated fusion & COHORT gate (analytic first, zero aligner replay)

Equal 1,1,1,1 voting lets degraded/foreshortened channels override clean streams (BOUNDARY
0.4792 at 000-000; SURFACE 100 % budget; SURFACE standalone 1.0000 at 066-117; COLOUR stable),
pulling fused DEV 0.8958 below standalone SURFACE 0.9097.

1. Implement a **strictly label-free per-pair reliability** `r_c ∈ [0, 1]` in
   `matching/channel_graphs.py::fused_pair_score` (default-OFF Stage 5 switch) derived ONLY
   from execution/match sharpness: penalize `budget_exhausted`, low `node_coverage` /
   `edge_coverage`, flat/collapsed channel signal. Noisy/collapsed streams quiet down.
2. Tune COHORT (`matching/channel_fusion.py::cohort_weights`) `signal_gate` / `shrink_floor`
   (currently 0.25 / 0.20; 72.9 % of DEV groups shut off because median utility 0.0509) on the
   DEV utility distribution ONLY.
3. **Evaluate analytically FIRST** on the saved `Topology/m64_stage4_dev41.json` and
   `Topology/m64_stage4_multiview_dev42.json` (seconds, zero aligner replay, zero null
   change). Record gains before touching `matching/alignment.py`.

### Step 2 — Option A: score-preserving aligner speedup

Note: SURFACE (192/192), BOUNDARY (91/192), STRUCTURE (67/192) hit the 200 k eval ceiling, so
changing budget/rounds/swap stopping changes Stage 4 ON scores (only Gate-OFF stays
bit-identical).

1. Strictly score-preserving compute speedups:
   - In `channel_graphs.py::align_channel`, pass exact sparse `cands=` over
     `cc > unmatched_cost` into `alignment.py`'s existing [M43 / 1b] per-component solver
     (`MATCH_ALIGN_SPARSE=True`) instead of dense 1,418×1,392 `sim=cc`.
   - Vectorize/optimize hot loops in `_assign` / `_rel` / `_swap_pass` without changing
     objective evaluation order or early termination.
2. Verify on an 8–16 pair DEV smoke slice: wall-time `t_align` drops substantially while
   Stage 4 ON channel scores match Stage 4 (diff ≈ 0.0, no null recalibration needed) and
   Gate-OFF stays bit-identical.

### Step 3 — SURFACE 1,418-node explosion + cold-start brute search (fast 16–24 pair probe)

Prototype in `matching/` only (perception/ and lenses/ untouched) under default-OFF Stage 5
switches, on a fast 16–24 pair DEV diagnostic slice first:

1. Matcher-side SURFACE Local Patch Pooling (non-rigid, preserves DENSE_FIELD stats): pool
   neighbouring dense SURFACE nodes in `channel_graphs.py` into ~50–150 overlapping spatial
   surface patches, aggregating local texture/surface statistics into each patch signature +
   local neighbourhood edges.
2. Coarse-to-fine matching & appearance top-K `cands=` (zero global 2D rigid transform):
   - candidate-level coarse-to-fine: cheap cues (COLOUR 0/192 exhaustions + coarse
     SURFACE/structural seed similarity) screen weak candidates / prioritize budget;
   - node-level non-rigid sparsity: per-row `cands=` = top-K appearance matches (cc) +
     flexible local spatial/topological neighbourhood consistency.
   - Bake off raw-node anchored-row priority vs patch pooling in the fast 16–24 pair probe.

### Step 4 — Stage 5 calibration (only if Step 3 moves aligner scores) + full DEV + MV DEV

1. Only if Step 3 wins on the fast probe: recalibrate `matching/channel_null_profile_s5.json`
   on the 16 reserved objects (`work/tools/m64_channel_null.py`, `--verify` 1e-9). Stage 4's
   frozen profile untouched.
2. Full Stage 5 DEV (192 pairs) and Stage 5 MV DEV (64 pairs × 4 views) on the settled
   segregated pipeline; compare directly against Stage 4 baselines.
3. Write `Topology/M65_S5_DEV_REPORT.md`: analytic Step 1 gains vs Stage 4 equal-weight;
   `t_align` speedup & budget_exhausted drop from Step 2/3; probe comparison (patch pooling
   vs coarse-to-fine); null verify proof (if recalibrated); single-view DEV + MV DEV AUC/top-1
   + proposed freeze switches.
4. All unit tests + Gate-OFF bit-identity check; commit & push. **STOP after DEV + report —
   do NOT run CONFIRM until reviewed and explicitly frozen.**
