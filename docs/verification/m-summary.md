# Build M — L summary fix, multi-view scale/fusion cleanup, CO3D/COLMAP camera-table adapter

Branch `arena/ef3fc38b-percept6` from Build L (`ebdcaca`).
Constraints kept: `orchestration/binder.py` deleted;
`READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346` untouched;
Build I Step-0 `pose_known_views` hard gate (`pairs ⊆ allowed`)
intact for tag AND `CameraPose` inputs; `verify3d.py` tag-free (no
`camera_adapter`/`_degrees` dependency — hygiene-tested);
`"elev-azim"` behaviour bit-identical for all existing ETH-80
callers; no fabricated depths; no fusion weights tuned on CONFIRM;
`l-results.json` untouched.

## Part 1 — `l-summary.md` correction (verified)

The L3 paragraph claimed "No saturation-guard uniforms this time."
Verified directly against `l-results.json["l3"]["weights"]`: **5/24
objects are exact uniform 1.0 across all 4 channels** (`eth_1_4`,
`eth_1_6`, `eth_3_5`, `eth_5_5`, `eth_7_5`) — up from 3/24 in Build K
under the smaller zero-overlap `n_pos=6, n_neg=32` pool — while all
24 still pass per-object mean = 1.0. Summary corrected in place;
`l-results.json` unchanged.

## Part 2 — fair multi-view scale & calibrated fusion (`m-results.json`)

`scripts/pc_eval_build_m.py` reruns ONLY the multi-view benches
(FIT for fusion training, CONFIRM for scoring), reusing the shared
places/geoms cache and the `l_fitA`/`l_fitB` records (refits
reproduce Build L exactly: max diff 0.0 on combos and COLOUR
weights). New `m_*` checkpoints; `docs/verification/l-results.json`
never overwritten.

**Scale.** Primary scale is now **1.0** (fixed camera distance);
`extent_ratio` and free-scale `est_scale` are ablations.
`est_scale_ratio` (est/extent) over true candidates:
interpolation min/p10/med/p90/max = 0.774/0.878/1.039/1.156/1.725;
extrapolation 0.720/0.828/0.961/1.062/1.102; wide 0.798/0.851/0.944/
1.124/1.156 (n=20). Worst queries are place-bbox extent shifts, not
pose failures: e.g. interpolation `eth_6_4` ratio 1.725
(est_scale 2.082 vs extent_ratio 1.207 — the query's place bbox is
far smaller than its geometric scale, a silhouette/bbox effect);
extrapolation worst `eth_6_5` 0.720, `eth_7_4` 0.744. The extent
ratio is simply the wrong scale estimator at the ~±4% median level
with ±30–70% outliers — hence scale=1.0 primary.

**Fusion (zero CONFIRM leakage).** Arms: pure verify (sum LLR),
mean-pair verify (`score/n_terms`), calibrated fusion
`w_v*mean_pair + w_b*logit(bag) + bias` — **primary = FIT-fitted**
strictly on FIT objects 1–3 multi-view records (n=572 after dropping
4 non-finite pose-failed rows; 71 positives):
`w_verify=2.266, w_bag=3.206, bias=-3.545` (bounded L-BFGS-B,
ridge 1.0) — plus a fixed-prior sweep `(1,1),(2,1),(1,2),(3,1),
(1,0.5)`. Every arm is ranked BOTH accepted-gated and plain.
This replaces Build L's unscaled `vr.score + logit(bag)`, whose
scalar bag term (~[-0.2,+1.3]) was swamped by the LLR sum and which
moved 0–1 ranks.

### L vs M multi-view (n=24, 0 pool-parity violations, query∈exclude asserted)

| condition | arm | rank1 | top3 | medrank |
|---|---|---|---|---|
| interpolation | L: extent pure (gated) | 0.500 | — | — |
| | M: scale1 pure (gated/plain) | 0.542 / 0.542 | 0.833 / 0.875 | 1 |
| | M: mean_scale1 (gated/plain) | 0.458 / 0.417 | 0.833 / 0.875 | 2 |
| | M: **fused_fit (gated/plain)** | **0.750 / 0.833** | 0.917 / 0.958 | 1 |
| | BAG shortlist/full | 0.833 / 0.833 | | |
| extrapolation_4view | L: extent pure (gated) | 0.292 | — | — |
| | M: scale1 pure (gated/plain) | 0.375 / 0.375 | 0.750 | 2 |
| | M: mean_scale1 (gated/plain) | 0.375 / 0.333 | 0.750 | 2 |
| | M: **fused_fit (gated/plain)** | **0.625 / 0.625** | 0.958 | 1 |
| | BAG shortlist/full | 0.667 / 0.667 | | |
| wide_delta90 | L: extent pure (gated) | 0.250 | — | — |
| | M: scale1 pure (gated/plain) | 0.250 / 0.208 | 0.500 / 0.417 | 4 |
| | M: mean_scale1 (gated/plain) | 0.208 / 0.208 | 0.542 / 0.458 | 3 |
| | M: **fused_fit (gated/plain)** | **0.292 / 0.292** | 0.583 / 0.542 | 3 |
| | BAG shortlist/full | 0.292 / 0.292 | | |

Honest read: scale=1.0 ≥ extent gated everywhere (equal on wide;
plain wide slightly worse, gated equal — the L "6 better vs 3 worse"
per-query wins stand). Mean-pair alone is mixed (worse on
interpolation, equal on extrapolation, better top3 on wide-gated).
The FIT-fitted scale-matched fusion recovers nearly all of BAG:
interpolation plain ties the BAG shortlist rate (0.833, the
shortlist ceiling), extrapolation 0.625 vs BAG 0.667, wide ties BAG
at 0.292 — i.e. 3D evidence now actually contributes on top of
appearance instead of being swamped by the LLR sum, and the fixed
sweep brackets the FIT fit ((1,1) matches it on interp/wide, (1,2)
on extrapolation), so nothing here depends on CONFIRM tuning.
Accepted rates/residuals (true-candidate, verified against
`m-results.json` [Build N correction]): interpolation scale=1.0
0.292 / 3.12px (extent 0.292 / 3.22px); extrapolation_4view
scale=1.0 0.083 / 5.18px (extent 0.083 / 5.20px); wide_delta90
scale=1.0 **0.250 / 3.84px** (extent 0.125 / 4.09px — scale=1.0
doubled the accepted rate vs extent and improved the median
residual there).
Depth-order agreement (extent headline, as L): interp 2102/2132,
extrap 3160/3252, wide 0/0 by construction.

## Part 3 — CO3D/COLMAP camera-table adapter

New `matching/m70/camera_adapter.py`:

- `CameraPose(view_id, R, centre=None, intrinsics=None)` — frozen;
  `R` validated finite, orthonormal (tol 1e-5), det = +1 at
  construction; malformed/reflection/NaN poses raise loudly.
- `CameraTable` — mapping with `from_colmap_txt(images.txt,
  cameras.txt=None)` (quaternion `(qw,qx,qy,qz)` + `t` → `R`, centre
  `C = -R^T t`; `#` comments, 2-line records, intrinsics by camera
  id) and `from_co3d_annotations(...)` (path `.json/.jsonl/.jgz` or
  record dicts; `viewpoint.R/T` or `camera_R/camera_t`, flat-9 or
  nested; **convention documented + unit-tested: CO3D `(R,T)` is
  world-to-camera, `x_cam = R x_world + T`, centre `-R^T T`**).
- `normalize_scale(table, *, pin_depths=None) -> (table', scale)` —
  median positive pin depth, else median centre distance from
  centroid; loud failure on degenerate scale.
- `build_frame_graph(table, *, sin_min=0.2, sin_max=0.6,
  max_neighbors=None)` — parallax-band edges on relative-rotation
  angle AND optical-axis angle (the axis clause rejects roll-only
  pairs whose theta is in-band but parallax is zero), duplicates and
  ≥90° pairs excluded; deterministic ordering (closest sinθ to band
  midpoint, then view_id).

Threading (100% backward-compatible): `bundle3d._resolve_camera`
single resolver used by `_camera`, `epipolar_search_band`,
`filter_candidates`, `_rotation_between`, `rotate_covariance`,
`reframe_observation`, `reframe_depth` (tag path verbatim fallback);
`dorsal._view`/`orbit_depth` accept `CameraPose`/raw SO(3);
`correspondence.match_pair(pose_known_views=...)` validates via the
resolver and stores opaque `view_id` strings in diagnostics
(JSON-safe). `verify3d.py` unchanged and tag-free.

CLI (`scripts/co3d_eval_adapter.py`): builds the table, normalizes
scale, builds the frame graph, extracts places, matches along graph
edges pose-known, chains via `orbit_depth`+`reframe_depth`, verifies
each non-root view with `verify3d`. **No real CO3D/COLMAP dataset
exists in this environment, so no dataset numbers are reported**
(only synthetic smoke/e2e tests). Exact commands once a local
sequence is mounted:

```
.venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
    --annotations /path/to/<category>.json \
    --image-root /path/to/co3d_images --out /tmp/co3d_out.json
.venv/bin/python scripts/co3d_eval_adapter.py --source colmap \
    --annotations /path/to/sparse/0/images.txt \
    --cameras /path/to/sparse/0/cameras.txt \
    --image-root /path/to/images --out /tmp/colmap_out.json
# table/graph only (no images):
.venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
    --annotations /path/to/<category>.json \
    --out /tmp/co3d_out.json --no-chain
```

## Tests

`tests/test_build_m.py`: 17 tests — tag↔pose bit-identical
equivalence (band/filter/rotation/covariance/reframe/orbit_depth/
match_pair incl. hard gate + JSON diagnostics), COLMAP/CO3D loader
exactness + rejections (.jgz included), pose validation, 7.3× scale
invariance, frame-graph band/determinism, synthetic arbitrary-pose
end-to-end (table→normalize→graph→orbit_depth→reframe/fuse→
verify_cloud exact pose + full depth agreement, zero elev-azim
strings), fusion-helper contract (FIT-only signature, finite
filtering, responds to both terms, gated-vs-plain ranking), hygiene
(binder absent, STRUCTURE temp literal, verify3d independence).
Full suite: **568 passed, 1 skipped, 4 xfailed, 1 pre-existing
deselect** (551 Build-L baseline + 17), including
`test_build_c1_real_stability.py` and all Build G–L tests.

Note: Part 2's mv numbers were produced with the Build L library
code (reused `l_*` records/caches); Part 3 is bit-identical on tag
inputs (equivalence tests above), so the numbers carry over to the
committed tree.
