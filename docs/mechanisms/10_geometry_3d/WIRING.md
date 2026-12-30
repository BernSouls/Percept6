# 10_geometry_3d — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/geometry_3d/bundle3d.py` | 623 | `PlaceBundle3D` :93, `epipolar_search_band` :269, pin storage ("No modification of gallery views") |
| `mechanisms/geometry_3d/verify3d.py` | 784 | `verify_cloud` :673, `VerificationResult` :633, coarse-to-fine 3D verification |
| `mechanisms/geometry_3d/camera_adapter.py` | 541 | `CameraTable` :139, `CameraPose` :75 — CO3D/COLMAP ingest adapter |
| x-ref `mechanisms/motion_ego_rigidity/projectors.py` (owned by 06) | 112 | `Pinhole`/`Ortho`/`fit_pose` — consumed here |

## Purpose & 3-State Semantics

**3D lifting and geometric verification**: places → 3D pins with depth uncertainty; candidate clouds verified geometrically against a query view. Appearance NEVER blends into the geometric smechanisms.contracts (verify3d docstring).

- **YES**: pin predicted-visible and corresponding; depth observable (`observable_z=True` flips ONLY for measured depth — dorsal.py:539-543; unlifted sentinel is z=0.0/σ=0.0/`observable_z=False`).
- **NO**: predicted-visible pin without correspondence (penalised).
- **CAN'T-TELL**: "Predicted-visible pins must correspond; **predicted-occluded pins abstain**" (verify3d.py:25, :762 Part-4 sole path — no penalty). `lift_places_3d` without camera motion yields no observable depths (:595).
- ⚠ **Abstain collapses**: z=0.0 is BOTH the unlifted sentinel AND a valid depth value at the camera plane — only `observable_z` distinguishes. `sigma_z=0.0` with `observable_z=False` must never enter a Mahalanobis/χ² computation as zero-variance certainty.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| PlaceMaps + motion field | 07 + 06 dorsal | places w/ anchors | per-view 2D | observable flags |
| camera pose/table | adapter / runner | R,t per view | world | missing → tag parsing ("elev-azim") |
| candidate cloud + correspondences | 08 retrieval | pins | world 3D | dustbin_llr |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `PlaceBundle3D` pins (summary_sig fresh-checked) | 08 pipeline (stored multi-view objects) | persistent bundles | gallery views never modified; `is_summary_fresh` :213 |
| `VerificationResult` | 08/12 acceptance reporting | separate geometric smechanisms.contracts | reported separately from appearance/BAG in evaluation |
| depth-order edges (06→here) | fused in verification | OrdinalEdges | near≠figure (depth ≠ figure label) |

## Formulas, Thresholds & Constants

- Epipolar search band from anchor/centroid geometry (bundle3d:269+); `in_band`/`band_distance` :311/:319 gate candidates before scoring.
- Rotation validation tol `_ROT_TOL` (camera_adapter:44); quaternion→R :117.
- Depth-order edge admission (dorsal, consumed here): Δz > 2·hypot(σa,σb) (dorsal analyze).
- χ² rigidity/projection tests live in 06 (`rigidity_test` alpha) — verify3d mirrors the convention.

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| LATERAL (in) | 06 dorsal | lifted depths, ordinal edges | READ-ONLY | observable_z | n/a | none |
| BOTTOM-UP | 08/12 | verification smechanisms.contractss (separate channel) | READ-ONLY | smechanisms.contracts provenance | n/a | none — geometry never blended into appearance |
| TOP-DOWN | 12 runner | camera table / poses | config | view tags | n/a | none |

## Known Bugs, Legacy & Compromises

- **"elev-azim" tag legacy**: bundle3d/dorsal/correspondence historically parse angles from ETH-80 turntable view-ID strings; arbitrary calibrated cameras need `camera_adapter` (Build M). Tag-parsed cameras are NOT silently upgraded.
- **Sentinel collision**: z=0.0 unlifted vs measured — see ⚠ above.
- **Summary staleness**: `recompute_summary`/`is_summary_fresh` exist because bundle summaries can go stale vs pins — check freshness before trusting summary_sig retrieval.
- Scale unobservability: orthonormalising pose from image points alone leaves scale unobservable (verify3d:200) — absolute depth claims from monocular verification need the orbit/motion path.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_build_a1_contracts.py -q
```

Check:
1. `observable_z` checked before any z use?
2. Occluded pins abstaining (not penalised)?
3. Geometric smechanisms.contracts kept separate from appearance in reports?
4. Camera source: tag-parsed vs table — appropriate for dataset?
5. Bundle summary fresh?
6. σz>0 wherever z is used in a distance?
7. Gallery views unmodified after search?
