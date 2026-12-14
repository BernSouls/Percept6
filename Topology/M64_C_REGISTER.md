# M64-C REGISTER — FRONT-END FIDELITY AND WIRING AUDIT

Branch `arena/d3dc82c4-percept6`. Thesis (do not bend): biologically faithful,
high-quality, bug-free, fully wired visual front end feeding SIMILARITY-WEIGHTED
multi-view graph matching; representation under test, not the matcher.

Final report = this register; every item DONE / NOT-A-BUG(evidence) / DEFERRED(reason);
no item missing. Item order: C0 → C1 → C2–C3 (read-only) → C4 → C5 → C6 → C7
(proposals ONLY until user approves) → C9 (CONFIRM read only if approved).

## Standing facts

- F1 shipped K=6. F2 colour baseline DEV AUC 0.943/36-45, CONFIRM 0.938/67-87;
  matcher DEV 0.895/28-45, CONFIRM 0.874/52-87; Stage B matcher best-of-4 0.923 vs
  colour 0.780. F3 12/35 CONFIRM misses cross-class winners (23 same-class);
  galleries are colour-door shortlists. F4 Stage B: 066-117 alone 0.934/9-13;
  best-of-4 0.923/9-13; 000-000 alone 0.593/1-13.
- F5 cache key = pixels + `switch_suffix()` (`_FRONTEND_SWITCHES` values + PERCEPT_SET)
  + `frontend_source_digest()`. The five arm flags were NOT in it — the defect that
  made the clique unmeasurable. **F5 NOW FIXED (C0b).**
- F6 D14: 41168/46178 hits at veto yet ON leaves node count identical (42030) —
  measured under the F5 defect; **C0c re-measures on fresh builds (resolved, C1).**
- F7 existing (do not duplicate): `test_m39b_fixes.py#5`, `test_m48_illuminant.py`,
  `test_m61_step4a_clique.py`; `Topology/m34_audit.py` scans only PLACEMENT_/KP_
  prefixes (report only).
- F8 corpus has ETH-80 `-map.png` masks; the system must NEVER read them (evaluation-only).

## Register

| Item | Status | Evidence / Reason | Commit |
|---|---|---|---|
| C0a cache-key completeness test | DONE | `tests/test_m64c_c0_cache_key.py` (3 tests). AST scan over the graph-build closure; fails if a read name is neither in `_FRONTEND_SWITCHES` nor `EXEMPT_FIXED_CONSTANTS`. RED pre-fix → GREEN post-fix. | `ddc104d` |
| C0b 85 run-time toggles keyed | DONE | 85 `getattr(P,"NAME",default)` toggles added to `_FRONTEND_SWITCHES` (5 F5 arm flags + 80 others). Exempt list rebuilt to 351 clean constants. `switch_suffix()` MOVES on F5 flag flips; restores on reset. Tests: `test_m64c_c0_cache_key.py` + `test_m14_switch_digest.py` = 5 passed. | `ddc104d` |
| C0c fresh-build census | DONE | `work/tools/m64_c0c_census.py` + `Topology/m64_c0c_census.json`. Fresh graph per (config, DEV obj), 5 configs × 16 DEV objs. Pooled: BASELINE 13213/82410; D14 18023/214725 (+36.4%/+160.6%); D18 12922/76749 (−2.2%/−6.9%); D21 13213/82410 (bit-identical); D23 13213/82410 (bit-identical). | `dd763cb` |
| C1 reconcile D14 node-count invariance | DONE | The earlier "ON leaves node count identical (42030)" was the F5 defect serving a stale cached graph built with the flag OFF. On FRESH builds (C0c) D14 ON emits +36.4% nodes / +160.6% edges, consistent with the arm semantics: `ORIENTATION_ELONG_ABSENT_EMIT` ON emits each `_el is None` peak (41168 hits over 46178 D14-site calls) with an ABSENT elongation slot instead of dropping it. F6 reconciled. | `dd763cb` |
| C2 specification table | DONE (read-only) | `Topology/M64C_SPEC.md`. One line per stage (V1/V2/V4/view-tuned graph): what it computes, the property, file:line. Marks IMPLEMENTED-AND-CONSUMED / IMPLEMENTED-UNCONSUMED / PARTIAL / ABSENT. Every node class and edge kind appears. V1/V2 all I-A-C; V4 CurveComplex PARTIAL; 28 DEV edge kinds I-A-C; remaining enum members PARTIAL/I-U; EDGE_PART_CONTAINMENT ABSENT. No ABSENT stage. | `3b68633` |
| C3 wiring census | DONE (read-only) | `Topology/M64C_WIRING.md` + `work/tools/m64_c3_wiring.py` (regenerable) + `Topology/m64_c3_wiring.json`. 32 node classes, 34 edge kinds, 1167 slots, 221 flags: producer/consumer/default/null/score-mass. Dead node producers 0; dead consumer Termination (read by IllusoryContour, never emitted); edge kinds 0-mass on DEV: EDGE_CROSS_SCALE_IDENTITY, EDGE_SURFACE_GROUPING, EDGE_CURVATURE. M63 re-confirmed; D14+D21 RE-OPENED (F5 stale-cache contradictions). `tests/test_m64c_c3_wiring.py` (4, mutation-checked). | `7f65e3d` |
| C4 symmetry tests | **DONE** (`Topology/m64_c4_symmetry.json` + `Topology/M64C_SYMMETRY.md`, harness `work/tools/m64_c4_symmetry.py`, guard `tests/test_m64c_c4_symmetry.py`) | No matcher. 3 DEV objects (apple/1, car/1, cup/1) × 9 transforms. **VERDICT: NO VERIFIED DEFECTS.** same_twice identity EXACT (determinism ✓). Mirror polarity preserved EXACT (0.0, biologically correct ✓). Mirror chirality NOT negated — **NOT-A-BUG**: chirality is canonicalized (`_canonical_curvature_measurements` picks `(X,T)` vs `(1-X,-T)` by quality), intended view-invariance non-equivariance. Contrast-inversion polarity NOT flipped — **NOT-A-BUG**: `color_constancy` is nonlinear (verified std=0.246), so Gabor even channel does not cleanly negate; general property. Rotation/translation/brightness residuals confined to border-sensitive classes + absolute place frames + nonlinear preprocessing — general property. Orientation energy preserved under contrast inversion (0.009–0.10 ✓). Guard test 2 passed. | |
| C5 intrinsic quality metrics | **DONE** (`Topology/m64_c5_metrics.json` + `Topology/m64_c5_stability.json` + `Topology/m64_c5_landmarks.json` + `Topology/M64C_METRICS.md`, tool `work/tools/m64_c5_metrics.py`, guard `tests/test_m64c_c5_mask_isolation.py`) | Matcher-independent; DEV. **VERDICT: NO VERIFIED DEFECTS.** (a) boundary P/R vs mask (tol 2px): pooled P=0.166 R=0.284 — NOT-A-BUG (boundary classes detect internal contours, not just silhouette; recall confirms silhouette detected). (b) figure-ground: interior classes figure-dominant (0.87–0.98), contour classes ~0.5–0.65 — expected spatial distribution. (c) landmark repeatability: CONTOUR_PEAK/PEAK_CHAIN/EndStopped repeat 0.96–1.0 under transforms + near views (PASS); CornerPoint ABSENT (FE_KEYPOINTS flag OFF, declared state). (d) per-class AUC: near chance (0.44–0.61) — NOT-A-BUG (discrimination is structural/graph, not per-class; colour classes most discriminative, aligns with F2). (e) stability: all classes ≥0.88 under noise/blur/illuminant/±10° (PASS); Polarity perfectly stable. F8 mask isolation verified (no production module reads masks). | |
| C6 diagnoses of F2-F4 | **DONE** (`Topology/m64_c6_crossclass.json` + `Topology/m64_c6_colour.json` + `Topology/m64_c6_view.json` + `Topology/M64C_C6.md`, tool `work/tools/m64_c6_diagnose.py`) | **(a) cross-class (12 CONFIRM winners):** node mass (node_query+node_stored ≈0.63) dominates the pair score; cross-class impostors match on nodes (structural node_score mean 0.969, min 0.877) with **indistinguishable** impostor-vs-truth node mass (mean abs per-class diff 0.000–0.001); mass carried by Blob/BoundaryArc/CONTOUR_PEAK/ColorBoundary. Edge topological alignment (topo_align) ≈ 0 for **both** impostor (mean 0.013) and truth (mean 0.014) — edge score is pure cardinality (edge_ratio+binder_overlap), node/edge aligners decoupled (node mapping is signature-driven, not edge-preserving). Shape-aware rep should gate node credit on edge preservation OR make node signatures class-discriminative. **(b) colour survival (M32 cross-view, DEV protocol):** colour AUC 0.937@22° → 0.921@35° → 0.804@45° (diluted by view gap); carried by chrominance ab1/ab2 (0.95/0.96) and BoundaryArc/Blob classes; lightness L1 weak (0.68) and CornerPoint weakest; all classes carry colour (presence 1.0, |colour| 0.85–0.89) — colour lost by dilution, not absence. **(c) view quality (Stage B):** truth–impostor gap widens with view (000-000 +0.022 → 066-117 +0.048); driven by node_query term (truth 0.402@000 → 0.478@066, gap 0.013→0.064); place term flat/negative at 000-000. 000-000 near chance (weakest query-side node alignment + separation); 066-117 alone ≈ best-of-4 (maximizes both). **Diagnoses, not defects** — locate signal for C7 proposals. | |
| C7 faithfulness gaps — PROPOSALS ONLY | NOT STARTED (proposals ONLY until approved) | For each: what exists, what is missing, cost in hours, pre-registered C5/C6 metric, draft build prompt. ON/OFF-signed + colour-opponent keypoints; border-ownership consumption + figure-ground weighting; recurrent settling n_steps>1; colour constancy before opponent stage (corrected_opp path); V4 curvature landmarks object-centred; multi-scale coverage; similarity-weighted leg (weight by C5d discriminability; graded-vs-hard similarity ablation). STOP after C7 and wait. |
| C8 decision rule | NOT STARTED (a rule, write before any ship; DEV) | Ship when (a) wiring+symmetry tests pass, (b) C5/C6 metric improves OR C2 requires it, (c) end-to-end within-query AUC non-inferior (obj-clustered CI lb > −0.03). Retrieval alone neither rejects nor accepts. |
| C9 final measurement | NOT STARTED (ONLY if approved after C7; do NOT start on own) | One CONFIRM read of shipped config (K=6 + approved changes), per-(query,bin): colour baseline, door recall, object-clustered CIs, cross-class failure rate. |

## C0 detail

**Cache key = pixels + `switch_suffix()` + `frontend_source_digest()`**, via
`matching/placement_cache.py::key_for()`. Before C0b, the five arm flags
(ORIENTATION_ELONG_ABSENT_EMIT, CHROMATIC_OPPONENT_LINEARIZED,
CHROMATIC_COMBINED_SIMPLE_RETAINED, CHROMATIC_WINNER_SYMMETRIC,
DENSE_FIELD_CHROMA_EMIT) were read at run time via `getattr(P,"NAME",default)` but
were NOT in `_FRONTEND_SWITCHES`, so flipping them did NOT change the key — the
same stale cached graph was served across arm flips. This is the F5 defect.

**C0a** — `tests/test_m64c_c0_cache_key.py`: 3 tests
1. `test_every_graph_build_read_is_keyed` — AST scan over the graph-build closure
   (`_closure_paths()` scoped to perception/lenses/core/orchestration/dynamics + root
   scripts); any read name must be in `_FRONTEND_SWITCHES` or `EXEMPT_FIXED_CONSTANTS`.
2. `test_f5_arm_flags_are_keyed` — the 5 arm flags must be in `_FRONTEND_SWITCHES`
   (NOT exempt).
3. `test_exempt_constants_are_real_params` — every `EXEMPT_FIXED_CONSTANTS` entry is
   a real fixed source constant (no run-time toggles exempted).

RED pre-fix (85 misses, 5 F5 flags, 136 stale exempt entries) → GREEN post-fix
(`3 passed`).

**C0b** — 85 toggles added to `_FRONTEND_SWITCHES`; exempt list rebuilt to 351.
`switch_suffix()` moves on F5 flag flips; restores on reset. Combined with
`test_m14_switch_digest.py` = 5 passed (no regression).

## C0c detail — fresh-build node/edge census

Earlier arm results (D14 node-invariant at 42030; D18 365→356) were measured under
the F5 defect. C0c re-runs the census on FRESH builds: a fresh graph per
(config, DEV obj) with a per-config cache dir, 5 configs × 16 DEV objects
(`apple/1..tomato/2`). Pooled node/edge census (resumable
`Topology/m64_c0c_census.json`, `--status`):

| config | pooled nodes | pooled edges | vs BASELINE |
|---|---|---|---|
| BASELINE | 13213 | 82410 | — |
| D14 | 18023 | 214725 | +4810 nodes (+36.4%), +132315 edges (+160.6%) |
| D18 | 12922 | 76749 | −291 nodes (−2.2%), −5661 edges (−6.9%) |
| D21 | 13213 | 82410 | 0 / 0 (bit-identical) |
| D23 | 13213 | 82410 | 0 / 0 (bit-identical) |

## C1 detail — reconcile D14 node-count invariance

**Claim (F6):** D14 `ORIENTATION_ELONG_ABSENT_EMIT` ON leaves the node count
identical (42030) despite 41168/46178 hits at the D14 site.

**Cause:** the F5 cache-key defect. The D14 arm was exercised by flipping the flag
in `parameters`, but the graph was served from `matching/placement_cache.py`'s
cache — keyed without the flag — so the graph was the BASELINE (flag-OFF) graph
cached earlier. The ON run reused the stale graph → identical node count.

**Resolution (C0c):** on FRESH builds (per-config cache dir, flag in the key),
D14 ON produces a genuinely different graph: **+36.4% nodes / +160.6% edges**
(18023/214725 vs 13213/82410 pooled). This is exactly what the arm semantics
predict. In `lenses/base.py::_run_orientation_gabor`, when `_el is None` (the
elongation is unmeasured), the OFF path `continue`s (drops the peak); the ON path
sets `elong_bin = ABSENT` and **emits** the peak. With 41168 `_el is None` hits
over 46178 D14-site calls on 16 DEV graphs, ON emits ~41k extra peak events → the
+36.4% node increase. The earlier "identical" reading was the stale cache, not a
biological or wiring property.

**D18** (`CHROMATIC_OPPONENT_LINEARIZED`+`CHROMATIC_COMBINED_SIMPLE_RETAINED`):
fresh-build −2.2% nodes / −6.9% edges — consistent with the value-only shift
(B3 bit-identity holds; the arm changes node *values*, not node *sets*). The
earlier 365→356 pooled orientation-node count is the same value-level shift.

**D21/D23** (`CHROMATIC_WINNER_SYMMETRIC`): fresh-build bit-identical (0/0 delta),
re-confirming NOT-A-BUG (max is associative; ON symmetric-winner == OFF
sequential-winner for complex_/phase/simple).

## Git-recovery note (this session)

The sandbox reset the local branch to the clone point (`e87f3f8`) mid-session,
dropping the C0/C0c commits from local history while keeping the working-tree
files. The remote still held the pushed C0c tip (`dd763cb`). Recovery: fetched
`origin/arena/d3dc82c4-percept6`, saved the C2/C3 diff as a patch,
`git reset --hard dd763cb`, re-applied the patch, re-committed C2 (`3b68633`)
and C3 (`7f65e3d`), and pushed (`dd763cb..ca71de3`). The `.venv` and the
gitignored ETH-80 corpus were also wiped by the reset; both were restored
(venv from `requirements.txt` + pytest; corpus via `Topology/fetch_corpus.py
--fetch` from codeload.github.com, verified 3280 images + 3280 masks).

## Rules

- R1 DEV only for decisions; CONFIRM once in C9 if approved.
- R2 verified fixes ship ON with movement stated + fast test failing on old code;
  representation changes = flags, default OFF, bit-identical until C8 passes.
- R3 never drop a feature kind; no reverts — find the cause; quote absence-search
  before building.
- R4 print hours before any run >30 min; one heavy job at a time; C0–C6 expected <6 h.
- R5 cite biology only where sure; else "general property".
- C8 ships a front-end change when (a) wiring+symmetry tests pass, (b) C5/C6 metric
  improves or C2 requires it, (c) end-to-end within-query AUC non-inferior
  (obj-clustered CI lb > −0.03).
