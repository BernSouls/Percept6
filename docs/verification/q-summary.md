# Build Q summary — p6ext test & audit, Stage-1 wiring (opt-in)

Base: Build P `0edceda`. Branch `arena/ef3fc38b-percept6`.
Result record: `q-results.json`. Phase-2 audit: `q-audit.md`.

## Phase 1 — placement, baseline, guards

Uploaded `p6ext/*.txt` (+ test) placed unmodified first:
**baseline 8/8 passed, zero failures** — no real failures to fix.
Specified guards then applied, rerun still **8/8**:

- `projectors.fit_pose`: whitener jittered-Cholesky retry; empty
  input → `(R0,t0,inf,0)`; `lam` clamped `[1e-12,1e12]` with
  escalation on singular solves; linearise failure stops cleanly.
  Well-posed numerics unchanged.
- `views.ViewBins.observe`: `ref_dist is not None` (0.0 is
  degenerate, not missing) + finite/positive `z0` guard.
- `adapters.verify_anchor`: `allow_3d=False` enforced locally —
  no cloud build, no `verify_cloud`; drift+refresh → `REFRESHED_2D`.
- `rigidity.seam_test` / `deform.DeformGraph.add`: docstring
  guards (frozen-whitener limitation; Q-distance attachment +
  tear caveat; `M==1`/`len(E)==0` degrade cleanly).
- `partgraph`: permutation-null + calibrate checks unit-pinned.

Guard tests live in `tests/test_build_q.py` (first block, 10 tests).

## Phase 2 — read-only audit (`q-audit.md`, exact file:line)

1. **Place IDs**: re-minted per rebuild
   (`placemap.py:1221`); `PlaceMap` frozen/sorted
   (`contracts.py:753,795`). No `TrackIDMap` exists in the repo →
   the runner owns persistent `track_id <-> place_id`, propagated
   by correspondence.
2. **Ortho convention**: `ortho_from_pose` is bit-identical at
   scale 1.0, ≤1.1e-13 off otherwise (the `t/scale` round-trip).
   Live `OrthographicPose` is used for `verify_cloud`; p6ext
   `Ortho` stays inside p6ext fits.
3. **Scorer contracts**: `_unified_channel_sum`
   (`correspondence.py:1942`) applies
   `prior × conf × combo × LLR` exactly once; `model_prior` is
   `StoredObject.channel_weights` (`pipeline.py:44`);
   `condition_confidence` (`query_weighting.py:521`) is computed
   once per query. `pipeline.py:512` is the non-stacking template;
   feeding factors into `match_pair(unified)` *and* applying the
   sum outside would double-apply — the runner copies the
   pass-1 + single-sum pattern.
4. **Tracked seam**: `build_place_map(view_input=...)`
   (`placemap.py:755`) + zero-Gabor empty `DenseField` + moved
   graph anchors; geom reuse only on exact `place_ids` equality
   (`correspondence.py:1887` looks edges up by ID string);
   STRUCTURE v2 annulus at `placemap.py:1701`.

## Phase 3 — Stage-1 wiring (opt-in `p6ext/runner.py`)

Thin sequential runner; **live `pipeline.py` untouched**, nothing
live imports it.

- **L0**: `ego.estimate_ego` per frame; `unobservable` → empty
  observation (liveness owns it), never fits noise.
- **L2**: Phase A `fit_similarity_2d` residuals pre-parallax;
  Phase B `DeformGraph` only with `require_frame`-gated
  observable depth. No depth → no 3D claim.
- **L1**: `build_tracked_map` — persistent `view_id`, zero-Gabor
  tracked `ViewInput`, guarded geom reuse, optional `fg_mask`;
  too-few candidates → honest `(None, …)` abstention.
- **L4↔L5**: `adapters.verify_anchor` + `Evidence` +
  `KeyframeController`; `my_scorer` = pass-1 `match_pair` + one
  `_unified_channel_sum` (exactly-once); `my_build_inputs` =
  `require_frame` + stored-view observable cloud + depth-order
  edges + fixed extent-ratio scale; `my_refresh_2d` = tracked
  rebuild; `reinit` resets evidence/tracks/deform. One pass-1
  cache per frame shared by anchor and scorer.
- **placemap edit**: `fg_mask=None` opt-in threaded to the v2
  STRUCTURE annulus; fail-closed on v1/bad shape; default
  bit-identical (all-True mask ≡ no mask, unit-pinned).

Not wired (explicitly): `rigidity.py` (Stage 2), `partgraph.py`
(Stage 3), `stage0b.py` production use.

## Phase 4 — gates (`tests/test_build_q.py`, 26 tests)

| Gate | Result |
|---|---|
| Static/in-plane refresh, no L5 spam | PASS — evidence `{}` over pan frames, parallax 0 |
| High-parallax L4 before L5; unseen 180° still L5 | PASS — `allow_3d=True` anchor precedes novel-bin accumulate; per-`(part,bin)` key differs |
| Repeated rejections / liveness → `reinit` | PASS — `"repeated anchor rejection"`, evidence cleared |
| `require_frame` mismatch + `allow_3d=False` | PASS — raises/aborts cleanly, never verifies |
| Non-stacking scorer | PASS — equals single unified sum (1e-12), ≠ prior² double application; no profile → `{}` |
| Synthetic sequential residual | PASS — DeformGraph median < 1.5px × 5 frames |
| Cached ETH-80 sequential residual @128 | PASS — chained pairs n=224, pooled std **2.12px** vs 2.86 baseline, median 2.95px (skips without cache) |
| fg_mask seam | PASS — bit-identical default; STRUCTURE-only change under mask |

**Full suite: 665 passed, 1 skipped, 1 deselected (pre-existing
Build G binder test), 4 xfailed** (631 + 8 `test_p6ext` + 26
`test_build_q`). Invariants held: binder deleted,
`READOUT_TEMPERATURE_V2["STRUCTURE"]==0.0241346`, pose-known gate,
tag-free `verify3d`, grey-world clip / unclipped border-illuminant,
`StoredObject` [0.25, 2.5], no fabricated depths, no CONFIRM-tuned
weights, historical results untouched, no datasets committed.
