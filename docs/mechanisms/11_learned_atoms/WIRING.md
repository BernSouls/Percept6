# 11_learned_atoms — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `learned_atoms/__init__.py` | 11 | `learned_atoms = False` (:9) — DISABLED by default invariant |
| `learned_atoms/detector.py` | 165 | multi-scale detector (pure NumPy/SciPy, OpenCV-free): `detect_by_tier` :123 |
| `learned_atoms/fit_artifacts.py` | 559 | FIT-split artifacts + raw-distance calibration (Part 2.5a) |
| `learned_atoms/tracks.py` | 1050 | track schema + positive-pair rules, split hygiene |
| `learned_atoms/v3_basis.py` | 916 | patch basis: `V3Block` :117, `BASIS_VERSION="v7"` :82, `tier_agreement` :879 |

Reseved future slots (per frozen build sequence in `__init__.py`): Prompts 2.5b–5 wiring behind explicit gates; `scripts/build_atoms_fit.py`, `scripts/mine_atom_tracks.py`, `scripts/make_xray_2_5b.py` are the mining/build entrypoints (also listed in 13).

## Purpose & 3-State Semantics

**Learned atom basis** (spec v11.0): six atom forms over the per-view v2 precompute (placemap `_view_precompute`), FIT-frozen calibration artifacts, and a multi-scale detector. The package is **disabled by default**; the v2 pipeline remains golden-pinned (`tests/fixtures/v2_golden.json`).

- **YES**: valid dim with measured value (blocks return `(vec, valid, valid_dims, dir_valid, coherence)`; LAYOUT adds `polarity_valid`/`axial_valid`/`contrast`).
- **NO**: measured-but-invalid dim — excluded from distance by `valid_dims`, not zero-filled.
- **CAN'T-TELL**: `dir_valid=False`, low coherence, SNR-invalid — carried explicitly per block. `tier_agreement` compares radii tiers and is **report-only, NOT wired** (v3_basis.py:879; analyze_2_5b_phaseE.py:21) — do not wire without the Phase-E STOP review.
- ⚠ **Abstain collapses**: raw-distance calibration (fit_artifacts) can map a collapsed descriptor to a mid-range distance — Phase E measured d≈0.0 continuously (0% of negatives exactly 0, 0% <1e-6) on flat patches: scontracts-only discriminability collapse, not quantization. FIT-frozen artifacts applied to non-FIT splits abstain-by-design via hygiene asserts, not via scontracts.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| grey/RGB frames | mining scripts / caller | H×W | image px | valid_dims masks |
| v2 precompute planes | 07 placemap `_view_precompute` | opponent + gradient planes | image px | dir_valid/coherence |
| FIT blocks | fit artifacts | per-form stats | n/a | spread floors |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `Detection` (corners + interior grid) | tracks mining | per-tier detections | radii = short_side/{32,22,16} (`radii_for_shape` v3_basis:153) |
| `V3Block` vecs + validity | distance/scoring (gated) | 6 forms × dims | `basis_version="v7"` stamped (:129) |
| FIT artifacts (global_mean/spread per form) | calibration consumers | frozen stats | FIT split ONLY; `assert_split_hygiene` fail-closed |

## Formulas, Thresholds & Constants

- `BASIS_VERSION = "v7"` (v3_basis.py:82) — [S2.2-3] COLOUR vec[7] raw dL* → log-luminance contrast.
- Detector radii: short_side / {32, 22, 16}; Shi-Tomasi on log-luminance (exposure-evened, matching placemap convention) + NMS + sparse interior grid (`is_grid=True`).
- Positive-pair rules + session/instance_group isolation in tracks.py; LK stepping lives ONLY in `scripts/mine_atom_tracks.py`.
- `MIN_SUPPORT`-style gates for artifact fitting (fit_artifacts docstring).

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 08 scoring (gated OFF) | atom distances | READ-ONLY when enabled | basis_version | n/a | **none while disabled** |
| TOP-DOWN (in) | 07 precompute | planes | READ-ONLY | n/a | n/a | none |
| LATERAL | 13 scripts | mining/build artifacts | WRITE (offline) | split hygiene | n/a | FIT/TEST isolation enforced |

## Known Bugs, Legacy & Compromises

- **`tier_agreement` unwired** (Phase-E STOP): method exists (v3_basis.py:879), report-only in scripts; wiring it was explicitly deferred.
- **d≈0 collapse** (Phase-E measured): on flat patches the 2-dim raw descriptor collapses continuously — neither fallback dims nor abstain-on-collapse are wired (STOP persists for BOUNDARY-collapsed + LAYOUT-ax(TEST) cells).
- **Golden-pin discipline**: `tests/fixtures/v2_golden.json` pins the untouched v2 pipeline; any atoms change must not perturb it while disabled.
- OpenCV-free invariant: zero `cv2` occurrences in all 5 files (grep-verified) — enforced by wiring-contract test.
- Split hygiene is fail-closed: white session naming bug (mining via repo mp4 name) broke `assert_split_hygiene` in Phase E — resolved by mining as `/tmp/white.mp4`.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_wiring_contracts.py -q
```

Check:
1. `learned_atoms` still False?
2. Any cv2 import crept into `learned_atoms/`?
3. `BASIS_VERSION` bumped with any layout change?
4. FIT artifacts used only within hygiene bounds?
5. `tier_agreement` still report-only?
6. v2 golden fixture untouched?
7. Validity masks honoured (no zero-fill)?

## Stage 0 live state (2026-12-31, HEAD d3aa6c5) — Learned Atoms master prompt

Inspection only; no behaviour change. Live dims differ from the
master prompt's starred v3-spec numbers — **live values govern**
(pinned by `tests/test_atoms_stage0_live.py`):

| form | live dim (v3_basis.py:97) | spec* | live min (:101) | spec min* |
|---|---|---|---|---|
| BOUNDARY-full | 18 | 17d | 9 | 9 |
| BOUNDARY-collapsed | 2 | 2d | 1 ([1A.3]) | 2* |
| COLOUR | 8 | live v7 count | 3 | 3* |
| SURFACE | 12 | 10d | 5 | 5* |
| LAYOUT-pol | 35 | 17d | 14 | 9* |
| LAYOUT-ax | 18 | 9d | 1 ([1A.3]) | 5* |
| STRUCTURE | not built | 24 context-only | — | — |

`BASIS_VERSION="v7"` (v3_basis.py:82); radii divisors (32, 22, 16)
(:84), tracked-radius scaling in detector (`detect_by_tier`).
STRUCTURE deliberately absent (v3_basis.py:67: context-only,
never enters an atom) — deviation from the six-form spec list is
recorded, not silent; revisit only if Stage 3 linking needs it.
[1A.3] min reductions (collapsed 2→1, ax 5→1) are by design: the
fallback forms exist to score on reduced dim sets.

**Phase-E STOP resolutions** (verdicts from 2.5b report @664f8bf,
`docs/verification/xray_2_5b/`; STOP = BOUNDARY-collapsed +
LAYOUT-ax, GO = the other four):

- **BOUNDARY-collapsed STOP stands, for coverage not collapse.**
  The d≈0 flat-patch fear does not reproduce in negatives: test
  frac(d<1e-3)=0.0, dev 0.0028 (`boundary_collapsed_d0` in
  phaseE_analysis.json). The real defects: fit abstentions
  63,853 vs 21,129 pos, dev TPR@1%FPR 0.334 (n=883/1068). Form
  stays defined (selected iff either `dir_valid=False`) but
  Stage 1 must treat it as low-evidence tier, never sole gate.
- **LAYOUT-ax STOP is a small-sample artefact.** Test split is
  white-only with n_pos=30/n_neg=39; dev (cat5) shows TPR 0.599
  @1%FPR at n=1786/2341 — no collapse. Admissible for Stage 1
  fitting on dev curves; test claims deferred to the Stage 4
  held-out gate (≥20 sessions/≥18 instances/≥1000 negs or
  SKIPPED cleanly). Never fabricate counts to rescue it.
- **tier_agreement stays report-only** (`MultiScaleV3.
  tier_agreement`, v3_basis.py:879). No Stage 0 evidence justifies
  wiring; Stage 1 may revisit only with dev evidence.

Already built and green at Stage 0 (67 tests: part1/2/2.5a/2.5b):
`v3_basis` (six forms, `(vec,valid,valid_dims,dir_valid,coherence)`
+ `basis_version`), `detector`, `tracks` (independent-affine mining:
step_fb≤1.0px AND affine_keyframe_fb≤1.5px + consensus 2r, pure pans
emit 0 — tracks.py:18-25,49-50), `fit_artifacts` (dz2 masked
distance, kernel temperatures, sim_cal/sim_inv, OOF-ready curve
fitting, `AtomsFit` save/load with split hygiene fail-closed).
Missing for Stages 1–4: `learned_atoms/{vocab,metric,parts,model,
linking,constellations,kinds}.py`, `scripts/{bench_atoms_latency,
eval_learned_atoms}.py`, `tests/test_atoms_{part3,part4,part5,
eval_smoke}.py`. Package gated OFF by default
(`learned_atoms/__init__.py:9`); v2 golden pin untouched.

### Stage 2 (Part 4) — Parts, full-record model, 3D gate, latency

`parts.py`: Part = full v3 record + tier/anchor; fold-specific
`rel_c` (top-coarse identity_weight x valid fraction, carried ->
0.0 appearance-only) feeds OOF `rel_pair_c * E_c` features for the
single FIT `fit_combo_weights` estimator; deployable rel_c refit
on full labelled FIT, mean-1 normalised, spatial NMS; top-k coarse
ids + `defining_sig` at construction.
`model.py`: AtomRecord stores FULL v3 forms + fine_ids,
top_k_coarse_ids, defining_sig, level, xy, rel_pos_3d, reproj_err,
motion, distinctiveness, cluster_disc (None if static),
visibility_history — NEVER LLRs. `dict_version` migration
re-assigns from stored forms (+ optional constellation rebuild;
FIT refit + dev-gate rerun via `build_atoms_fit --full`).
AtomsModel: coarse-only fast path + fine `retrieval.pre_gate`
top-M shortlist; hard-reject ONLY on basis_version mismatch;
scale-free 3D gate (pure 2D/camera rotation or high residual
abstains 3D only).
Latency (`scripts/bench_atoms_latency.py`, single-thread, named
CPU logged): 128px frame extract+assign+compare 635.6ms vs 33ms
budget, 512px 2345.4ms vs 100ms — NOT met (v3 precompute-bound);
per-pair compare 0.61ms @128 / 0.71ms @512.
C vs B dev rerun (2-fold instance_group OOF combo weights
BOUNDARY 0.55 / COLOUR 0.89 / SURFACE 1.05 / LAYOUT 1.81):
C-weighted coarse all-TPR@1%FPR 0.9136 vs B 0.8723, fine 0.9118 —
labelled UNDERPOWERED/EXPLORATORY (n_dev_groups=1, n_dev_neg=6070),
never PASS on a 1-clip dev split.

### Stage 3 (Part 5) — Linking, Constellations (D), Kinds

`linking.py`: reversible >=5-match links with exact LIFO undo;
roles core/context/unknown from the accepted match graph;
hidden/OOF never context. `constellations.py`: anchor + 6NN,
top-k (k=2..3) coarse vertex keys with the (defining_sig,
opp_side_len, adj_side_ratio, axis_rel) tie-break, area-gated
turn (area_norm >= 0.08 else 0), <=1 per instance, cross-frame
matching, Arm D NON-STACKING combiner replacing covered LAYOUT
terms, coverage logging. `kinds.py`: dev-only decisions
(>=6 instances split >=3 discover + >=3 validation, commit >=3
non-carried views + >=10 non-carried tracks, retire lowest use
then self_disc, optimistic merge + dev rollback, strict dev
gate, dict_version migration). Suites: atoms 109 passed.

### Stage 4 (Part 6) — One-shot evaluation

`scripts/eval_learned_atoms.py`: Arms A (SKIPPED — v2 deleted),
B [own/shared], C [coarse-only primary + fine], D (non-stacking),
BAG; 95% session-bootstrap CIs (C-B own/shared, C-BAG, D-C, Kind
ARI); held-out CLI (`--sessions-root` + `--manifest`) enforcing
>=20 sessions / >=18 instances / >=3 kinds / >=1000 negatives,
unlabelled rejected, SKIPPED cleanly when omitted; eval-only IoU
masks strictly for % bg context. Real-corpus numbers (dev=cat5
1 group, test=white): C_coarse all-TPR@1%FPR 0.9145 vs B_own
0.8723 (B_shared 0.8749, BAG 0.0000, D 0.8090); test B=C=0.9357.
All frozen criteria EXPLORATORY (never PASS on 1-clip splits);
Kinds UNDERPOWERED; Latency SKIPPED in eval (bench: NOT met).

### Per-stage summary (Learned Atoms Stages 0–4, final)

| Stage | Commit | Deliverable | Key probe |
|---|---|---|---|
| 0 | `28a23d1` | live v7 dims pinned | FORM_DIMS 18/2/8/12/35/18 |
| 1 | `e462598` (+docs `74eebef`) | hierarchical vocab + cross-fitted L^blend + masked mixture | 12/12 blend curves; C0 UNDERPOWERED (n_dev_groups=1) |
| 2 | `459703f` (+docs `6a34c55`) | Parts (rel_c), full-record model, 3D gate, bench | C-weighted dev 0.9136 vs B 0.8723 EXPLORATORY; latency NOT met |
| 3 | `a5acea9` (+docs `96ba5ca`) | linking, constellations/D, kinds | reversible ≥5 links; Arm D non-stacking |
| 4 | `7077321` (+this docs commit) | one-shot eval A/B/C/D/BAG + held-out gate | dev C 0.9145 > B 0.8723, D 0.8090 < C; all EXPLORATORY |

Basis v7 throughout; package gated OFF by default; v2 golden
untouched; no LLR storage anywhere in learned_atoms.
