# Build R — Dense Stage-1 Validation & Stage-2 Articulated Rigidity Wiring

Base `37ea67a` (Build Q) → checkpoint `cf568af` → final (this commit).
Branch `arena/ef3fc38b-percept6`. Metric record: `r-results.json`.

## Part A — does dense 1–3° stepping drive residuals < 1.0 px @128?

Synthetic deterministic hinged-book renderer (`tests/dense_harness.py`,
real relief/texture, GT tracks/depths/masks, 40f @1.5°, F=110px), real
`Stage1Runner` (zero oracle tags). Chained protocol = Build Q's.

| sequence | chained std | chained median | n | anchors A/R/Ab | L5 evid. |
|---|---|---|---|---|---|
| Build Q coarse ETH-80 (baseline) | 2.12 | 2.95 | 224 | — | — |
| dense clean | **0.865** | 0.264 | 5697 | 6/0/1 | 6 |
| dense clutter, no mask | 1.150 | 0.178 | 5754 | 3/3/2 | 3 |
| dense clutter, GT fg_mask | 1.174 | 0.159 | 5764 | 2/4/2 | 1 |
| real HerzJesu Co3D (3.6–9.8° steps) | 3.29 | 4.46 | 709 | — | — |

**Answer: yes on clean (pooled std 0.865 < 1.0), medians ≪1 everywhere.**
Clutter pooled std stays >1 only from matcher tail outliers.

- Dual rate (tracked frames per L4 attempt): clean 5.71, clutter 5.00;
  reasons are overwhelmingly `novel_view` (no drift/information spam).
- fg_mask ablation (clutter): consecutive STRUCTURE drift
  0.0367 → 0.0325 (−11%) with mask; enrollment drift like-with-like
  0.0970 → 0.1139 (mask renormalises the annulus pool — consecutive
  stability is the honest comparator; cf. gate 4).
- Real Herz sequence on disk steps 3.63–9.80° (median 6.66°): not a
  dense sequence; reported as-is above, no dense real substitute exists.
- **Failing stage pre-fix was L4 anchor acceptance, not tracking**
  (tracked residuals were already ~0.15px median). Four real Stage-1
  bugs fixed in `p6ext/runner.py` (all default-path, regression-green):
  1. flipped-twin false `depth_order_inverted` rejections (estimator
     only disambiguates twins within 5% cost) — guarded runner flip;
  2. `_build_inputs` depth gate demanded the *new* map's view id →
     every anchor verify silently abstained under unique-per-frame
     view ids (L5 starved);
  3. obs `canon`/depth lookups by raw place_id across map vintages
     (ids re-minted per rebuild) → empty canon, controller blind;
  4. (Stage-2) canonical enrollment mixed anchor/depth vintages.

## Part B — Stage-2 wiring (`enable_stage2=False` default)

`p6ext/rigidity.py` wired into `Stage1Runner` strictly opt-in:
canonical enrollment at the step head from prev-epoch consistent
(place, depth) pairs; `reference_cov` from reference geometry only;
`rigidity_test` + `seam_test` behind per-part `Persist(n=3)`; strict
abstention → `"unknown"` for unobservable-z, n<4, degenerate scatter,
ortho with `relief_px` None or > σ; split only after Persist-confirmed
`non_rigid` **and** seam `hinge` **and** a trim-confirmation (a true
hinge survives dropping the worst 10% residuals; outlier-driven false
hinges collapse — `band` is logged distinctly and never splits).
On split: `Evidence.drop_part(parent)`, distinct child ids, persistent
track_ids preserved, child canonical frames pinned with explicit
`frame_view_id` (`require_frame`), child 2D-hull `part_fg_mask`
(∩ frame fg mask) re-slicing via `build_place_map(..., fg_mask=...)`,
per-slot observable masks (unborn absent, occluded False, never
0.0-filled), exactly-once L5 re-accumulation from a bounded
`deque(maxlen=8)` of stored L4 keyframes. Child canon is frozen at the
split epoch (mixed-epoch canon demonstrably cascades false splits).

## Part C — gates (`tests/test_build_r.py`, 7 tests)

1. Residual table (above) reproduced in-test; fg_mask drift ablation.
2. **Hard rigid gate: 35f dense rigid orbit, Stage-2 on → 0 false splits.**
3. Hinge gate: 0° rigid (8f) → 50° opening: verdict stream
   `rigid → non_rigid → hinge` with Persist hysteresis, exactly one
   split → two children (`part:a` 44pts, `part:b` 11pts), pinned
   `frame_view_id=tracked:26`, resliced child place maps present.
4. Part-hull mask: like-with-like consecutive STRUCTURE drift lower
   masked than unmasked child-side.
5. `drop_part` leaves no parent entries in `evidence.log`; observable
   masks exclude unborn/occluded; keyframe-namespace re-accumulation
   entries unique per (part, bin, obj) — exactly once.
6. Abstention: depthless frames → `unknown/observable_z_false`;
   ortho `relief_px > σ` → all verdicts `unknown`. No splits either way.

## Suite

**673 passed, 1 skipped, 4 xfailed, 0 deselected** (base Build Q:
665/1/1 deselected/4). Delta: +7 `test_build_r` gates, +1 pre-existing
binder test fixed (`test_build_g_warp_orbit.py`: `find_spec` raises
when the parent package `orchestration/` is absent — fails identically
at base `37ea67a`; guarded exactly as in `test_build_m.py`).

## Unwired remainder

`p6ext/partgraph.py` (Stage 3) and `p6ext/stage0b.py` remain unwired.
Seam `band` never splits by design. Multi-hinge re-splits of children
are possible in principle (fresh consistent canon per split) but not
exercised. Ortho Stage-2 abstains whenever relief exceeds σ.

## Addendum (Build S, 2026-12-23)

Gate 4's drift inequality (`masked < unmasked` at the split pair) was
re-measured under Build S and does not reproduce in any like-with-like
form (fixed split mask 0.0257 vs 0.0230; per-frame aligned hulls
0.0303 vs 0.0214) — annulus renormalisation at the hull boundary
costs more consecutive drift than sibling bleed at this scale. The
gate now asserts the isolation property the re-slice guarantees
(places inside hull, siblings pruned, both children resliced) plus
bounded drift. Full table: `s-results.json` / `test_build_r.py`
gate-4 docstring. `r-results.json` unchanged. Seam margin adopted in
Build S is 12.0 (`band_margin=6.0` separate); the split fires at
tracked:25 under the frozen enrollment baseline (was tracked:26
under Build R's growing-baseline covariance).
