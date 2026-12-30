# 08_similarity_scoring — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/similarity_scoring/variable_similarity.py` | 855 | `VariableSimilarity` :123, `fit_m70_similarity` :530, `channel_similarity` :680 |
| `mechanisms/similarity_scoring/bounded_knobs.py` | 180 | single bounded multiplier, non-stacking (A5) |
| `mechanisms/similarity_scoring/calibration.py` | 695 | `LLRCurve` :119 (chance frozen 0.0), `MIN_SUPPORT=8` :65, `NBINS`/`FIT_NBINS=32` :52/:60 |
| `mechanisms/similarity_scoring/query_weighting.py` | 707 | query-only self weights (ranking only) |
| `mechanisms/similarity_scoring/motifs.py` | 356 | 3-place motifs + recurrence weights |
| `mechanisms/similarity_scoring/retrieval.py` | 465 | cheap pre-gate + soft multi-view pooling |
| `mechanisms/similarity_scoring/recognition.py` | 83 | single-view public path |
| `mechanisms/similarity_scoring/correspondence.py` (facade, Step 4) | 867 | `match_pair` — THE shared A→B correspondence; re-exports all pass helpers |
| `mechanisms/similarity_scoring/correspondence_proposals.py` (Step 4) | 276 | `_warp`, pose-Hough voting, `_proposal_matrix`; hosts constants |
| `mechanisms/similarity_scoring/correspondence_assign.py` (Step 4) | 88 | typed candidate indexes, `_decompose`/`_pose_ratio` |
| `mechanisms/similarity_scoring/correspondence_smechanisms.contracts.py` (Step 4) | 1233 | `_smechanisms.contracts` + edge-agreement primitives, `_unified_channel_sum` |
| `mechanisms/similarity_scoring/correspondence_refine.py` (Step 4) | 832 | `_refine` (final stage = Hungarian dustbin assignment) + affine machinery |
| `mechanisms/similarity_scoring/salience.py` | 293 | `build_salience_map` :46, `propose_circles` :138, `CommonFateSocket` :275 |
| `mechanisms/similarity_scoring/pipeline.py` | 574 | ordered wiring: retrieval → query_weighting/knobs → bundle3d → matcher |

## Purpose & 3-State Semantics

**Scoring**: turn place readouts + typed geometries into calibrated same/different evidence. Pipeline order is explicit (pipeline.py docstring): retrieval pre-gate → query weighting/knobs → 3D bundles (dorsal gated to video) → shared correspondence at ONE alignment for all channels.

- **YES**: positive LLR / high similarity at the shared alignment.
- **NO**: negative LLR — measured dissimilarity.
- **CAN'T-TELL (three explicit forms)**:
  1. **Zero-signal calibration**: fits with no positive/negative pairs or < `MIN_SUPPORT=8` distinct objects return the exact neutral curve (chance 0.0, llr all 0.0) — `LLRCurve.chance` is *frozen at exactly 0.0 by construction* (:129-145, raises otherwise). P0-1 curve-level guard (:5-11).
  2. **Hungarian dustbin**: assignment abstains on occluded/infeasible places at `c_out=0.5` (correspondence.py:293 docstring) — unassigned ≠ mismatched.
  3. **`NoCorrespondence`** (ValueError subclass :175) — no shared alignment found; distinct from a low smechanisms.contracts.
- ⚠ **Abstain collapses**: neutral LLR 0.0 is numerically identical to "exactly at chance boundary" — consumers must read `support`, not just llr. `proposal_pool="trimmed"` (default) drops the single weakest channel per pair so one collapsed channel cannot veto proposals (correspondence:293+) — a channel can be dead and proposals still look healthy; check per-channel smechanisms.contractss.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| `PlaceMap` A/B + 4× ChannelGeometry | 07 | shared IDs | per-view | NoCorrespondence |
| `VariableSimilarity` params | fit on FIT split | per-dim weights/tolerances, 181 dims | n/a | validity_mask (same/cross/n_objects) :254 |
| LLR profile | calibration fit | PAVA-monotone curves | smechanisms.contracts space | zero-signal = all-0.0 |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| shared correspondence + per-channel smechanisms.contractss at that alignment | 09 memory verify, 10 verify3d, 12 runner | pair set + smechanisms.contractss | ONE alignment for all channels — binding free, no per-channel re-align |
| calibrated LLR evidence | 09 attention verdicts, 12 freeze/bank | float LLR | chance ≡ 0.0 exactly |
| salience circles (`propose_circles`) | 09 attention | (cx,cy,r) proposals | spatial scheduling only — never evidence |

## Formulas, Thresholds & Constants

- `FEAT_LAMBDA=0.5` (feature credit in refine), `TOPO_COST_LAMBDA=0.3` (typed-topology credit) (correspondence.py:70-71).
- Dustbin `c_out=0.5`; `refine_mode="robust"` (Huber IRLS) default; `selection="blended"` default.
- Calibration: `FIT_NBINS=32` fit bins warped toward 1 for tail resolution; midpoint interpolation at smechanisms.contracts time, no step spikes (calibration.py:19).
- Motifs: `motif_weight=0.25`, `motif_max_edges=8` defaults in match_pair signature.
- Bounded knobs: ONE multiplier for caller's base tolerance — "Do not stack this step with another structure_modulated adjustment" (bounded_knobs.py docstring).
- Query weighting: ranking only, applied AFTER independent calibrated LLRs exist (query_weighting.py docstring).

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| LATERAL (in) | 07, 06 | maps/geometries/dorsal scene (via socket) | READ-ONLY | place IDs | n/a | none |
| BOTTOM-UP | 09, 12 | smechanisms.contractss/LLRs | READ-ONLY evidence | fit-split provenance | n/a | none — scoring never writes maps |
| TOP-DOWN | 12 runner | channel subsets (`active_channels`), region, pose-known views | config | n/a | n/a | subsetting disables cross-channel motifs (documented :293+) |

No veto/write-back: this folder *smechanisms.contractss*; acceptance decisions live in 09/12.

## Known Bugs, Legacy & Compromises

- **`joint` proposal pool kept only for A/B** (geometric mean) — legacy; `trimmed` is the build-F default. The joint pool lets one collapsed channel veto all proposals.
- **Floor bug history** (calibration.py:178): a hard `support < MIN_SUPPORT → 0` once zeroed 54% of knots; replaced by curve-level zero-signal guard + PAVA. Old artifacts may carry zeroed curves.
- **Former god-file** (Step 4): `correspondence.py` 3149L decomposed by pass behind the facade; `match_pair` signature (many A/B flags: `unified_fusion`, `use_struct_floor`, `rel_holdout`, ...) remains the audit surface.
- `retrieval` honesty contract: gated-out candidates rank below every survivor (top-M) so AUC stays honest (retrieval.py docstring) — do not "fix" by dropping them.
- `_infer_version_from_width` (variable_similarity.py:311): width-inferred descriptor versions are legacy tolerance; v1 widths are pinned by `feature_layout_for`.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_build_a1_contracts.py tests/test_z7a_consensus.py -q
```

Check:
1. LLR `chance==0.0` exactly; `support` read before trusting 0.0?
2. Dustbin-unassigned read as abstain, not mismatch?
3. `proposal_pool` mode — trimmed masking a dead channel?
4. One shared alignment (not per-channel smechanisms.contractss from different alignments)?
5. Knob applied once (no stacking with structure modulation)?
6. Query weights applied only post-calibration?
7. `active_channels` subset side-effects (motifs off)?
