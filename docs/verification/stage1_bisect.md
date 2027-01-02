# Stage 1 bisect — 5f26031 → 20845c1 regressions (measured, per-commit)

Method: stride-1 trace reruns at 8c52534 (Stage A) and a841f03
(Stage B) in worktrees (make_traces_z95, same harness), scored
with eval_figure_iou --fig-iou vs iou_masks. Endpoints:
5f26031 board (git) and HEAD 20845c1 board (Stage F regen).
Within-Stage-A isolation by single-revert ablations at
8c52534 (A-minus-M2, A-minus-M3, A-minus-M1); DS50 isolation
by HEAD-tree replay with INTERIOR_DS_PCTILE=75 (H75), which
reproduces Stage-B numbers exactly wherever measured.

## cat5 (t236/t239 collapse = M2; borderOK vs borderOFF)

unprompted IoU: 5f26031 → A(8c52534) → B(a841f03) → HEAD

| t | 5f26031 | A | B | HEAD | A−M3 | A−M2 |
|---|---|---|---|---|---|---|
| 150 | 0.4117 | 0.4257 | 0.4257 | 0.4171 | 0.4111 | 0.4127 |
| 180 | 0.5147 | 0.5084 | 0.5084 | 0.5170 | 0.5084 | 0.5147 |
| 236 | 0.5971 | **0.4330** | 0.4261 | 0.4319 | 0.4266 | **0.5981** |
| 239 | 0.5834 | **0.4138** | 0.4133 | 0.4125 | 0.4184 | **0.5633** |
| 244 | 0.5007 | 0.5287 | 0.5287 | 0.5478 | 0.5007 | 0.5287 |

Abstains t51/t100/t210 identical everywhere. Prompted shows
the same A-step (t236 0.5971→A 0.4380→HEAD 0.4321; t239
0.5834→0.4266→0.4129; t244 +0.0280 at A). BorderOFF at A is
preserved (t236 0.5981, t239 0.5633) — the collapse needs the
border witness ON. Popped-only 0.5215→0.4653 HEAD, coverage
5/8 unchanged, wrong-mask 0.

**Verdict: M2 (shadow<0.5 in strong_typed_wall) is the sole
culprit.** Removing only that term at 8c52534 restores
t236/t239 to the exact borderOFF-A values (0.5981/0.5633);
removing M3's union restores nothing (M3 exonerated).
Mechanism: stamp clipping ≠ growth gating. On the F9
synthetic the term changes the wall by 5px (near-inert; the
in-loop gate carries shadow semantics separately), but on
real cat5 frames it excludes ~10% of wall px (t236: 1144px).
Under border-witness-filtered kept sets, stamps then cross
cast-shadow boundaries into differently-lit surface,
contaminating seed prototypes/banking cumulatively (t236
itself shows only 1 stamp-contact px — the damage is in the
banked state, src=temporal_F vs provisional in borderOFF).
**Fix applied: shadow term removed from strong_typed_wall**
(helper docstring contract updated; in-loop gate untouched).

## cat1 (post-B moves = DS50 exclusively)

A ≈ B ≈ 5f26031 on every cat1 GT frame (prompted+unprompted).
HEAD-DS75 replay reproduces B **exactly** on all 16 measured
cells. Therefore every post-B cat1 move is Stage C DS50:

- prompted t40: B 0.7074 popped → HEAD abstain:coldstart_flood
  → H75 0.7074 popped. Coverage 0.875→0.750, popped-only
  0.7191 (DS75/B) vs 0.7207 (DS50), all-frames 0.6292 vs 0.5405.
- unprompted: t52 +0.2384 (0.5830→0.8214, single-frame gain);
  slips t26 −0.0132, t40 −0.0458, t53 −0.0218, t54 −0.0237,
  t58 −0.0207 (5 of 8 frames regress); t48/t56 small gains.
  Popped-only (cov 1.00): DS75 0.6365 → DS50 0.6522, driven
  entirely by t52 (ex-t52 DS50 is lower).

**Verdict: revert DS50→75.0.** The Stage C adoption rested on
an enclosure-mass proxy (valid as measurement); at IoU level
DS50 buys one frame and a coverage flip. cat3's +0.0147
(5f26031→HEAD, post-B window) is sacrificed by the revert —
recorded, accepted under the same evidence standard.

## white (n=2 — Stage A; M1 exonerated)

unp t60 0.5965→A 0.5805→B/HEAD 0.5805; t115 0.4649→0.4567.
pro t60 0.6018→0.5895; t115 0.5651→0.5481. All movement at A.
A-minus-M1 ablation: white unchanged (0.5805/0.4567) → M1
exonerated. M2 is the presumed mechanism (same helper); the
M2-ablation white confirmation run was aborted unfinished
per instruction (n=2 cell — not waited on). Final-rerun
verification at repaired HEAD covers it.

## Stage B (M4/M5/M7): innocent on measured frames

A==B on every measured GT frame (cat5 all modes, cat1 all
modes, white all modes). M4's radius=2 anchor is still a real
latent bug per audit and is fixed in Stage 2 regardless.

## Decisions applied in this commit

1. `strong_typed_wall`: shadow term removed (M2 revert);
   stamp-clip contract documented vs in-loop gate.
2. `INTERIOR_DS_PCTILE`: 50.0 → 75.0 (DS50 revert), with
   evidence comment at the declaration.
3. Tests updated: test_stageA M2 pins inverted (shadow edges
   ARE stamp walls), test_stageC default pin → 75.0.
4. No new flags. Final verification = single affected-mode
   rerun at the end of Stage 4 (per updated programme).
