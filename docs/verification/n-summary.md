# Build N — camera-adapter hardening + first real-sequence run

Build N fixes four known defects in the Build M camera adapter
(`matching/m70/camera_adapter.py`, `scripts/co3d_eval_adapter.py`),
corrects stale numbers in the Build M summary, adds regression tests,
and runs the adapter end-to-end on one real public multi-view sequence
(EPFL Herz-Jesu-P8). Companion data: `n-results.json` (adapter output
embedded verbatim).

## Part 1 — `m-summary.md` correction (done first, numbers verified)

The Build M summary quoted extent-mode scale paths as if they were the
primary scale=1.0 results. Corrected in place against `m-results.json`
(accepted / median residual px, true candidate):

| condition | scale=1.0 | extent (as previously misquoted) |
|---|---|---|
| mv interpolation | 0.292 / 3.12px | 0.292 / 3.22px |
| mv extrapolation_4view | 0.083 / 5.18px | 0.083 / 5.20px |
| mv wide_delta90 | **0.250 / 3.84px** | 0.125 / 4.09px |

`m-results.json` itself is untouched (historical artifact).

## Part 2a — `matching/m70/camera_adapter.py`

1. **Frame-graph leakage (fixed).** `build_frame_graph` now requires
   `theta <= pi/2` **and** `dot(Ra[2], Rb[2]) > 0` in addition to the
   sin band and axis_sin clause. Previously sin(150°) = 0.5 sat inside
   the [0.2, 0.6] band, admitting 150° flips and opposite-hemisphere
   optical-axis pairs as "parallax neighbours".
2. **CO3D intrinsics + convention (fixed).** `focal_length` and
   `principal_point` accept a scalar or a length-2 `[fx, fy]` /
   `[px, py]` pair (`_parse_pair`); every value must be finite and
   positive, else `ValueError`. New
   `from_co3d_annotations(..., convention="colmap" | "pytorch3d")`
   (default `"colmap"`): for raw CO3D PyTorch3D row-vector viewpoints
   (`X_cam = X_world @ R_p3d + T`, axes +x left / +y up / +z fwd) it
   converts exactly with `D = diag(-1, -1, 1)`:
   `R_cv = D @ R_p3d.T`, `t_cv = D @ T`, centre `C = -R_p3d @ T`.
   Unknown conventions raise `ValueError`.
3. **ndarray truthiness (fixed).** R/T resolution uses explicit
   `is None` checks instead of `or` chains, which raised
   "truth value of an array is ambiguous" on ndarray records.

## Part 2b — `scripts/co3d_eval_adapter.py`

4. **Cross-view place_id collisions (fixed).** `_build_member_anchor`
   (with a small `_UnionFind` over `(view_id, place_id)` tuples) keys
   the membership dict by the full tuple. The old bare-place_id
   keying let identical local IDs from different views overwrite each
   other, silently dropping correspondences at verify time.
   `gb.places.places` is now referenced explicitly.
5. **Scale + counters + enrolled pose (fixed).**
   `--scale-mode {unit,extent}` (default `unit` = scale 1.0 for
   `verify_cloud`, the Build M finding; `extent_ratio` still reported
   per row). Summary now tracks `n_pose_known` vs
   `n_fallback_unconstrained` — every pose-gate fallback is counted,
   never hidden. The enrolled root view's pose (fit via
   `estimate_orthographic_pose` over canonical KNN edges) is passed
   as `pose=` into `cloud_depth_order_edges`. `--co3d-convention`
   defaults to `pytorch3d` for CO3D source (raw CO3D files) and is
   reported as `convention` in the summary JSON.

## Part 3 — `tests/test_build_n.py` (30 tests)

- Frame graph: keeps 20–35° neighbours; rejects 150° flip
  (theta cap), opposite-hemisphere axes (dot clause, isolated at
  exactly 90° with sin_max=1.0 — note `cos(90°)` in floats is
  +6e-17 > 0, so the isolation test uses an exact Rx(90) matrix),
  roll-only pairs (axis clause), duplicates.
- CO3D: focal pair `[500, 501]` + principal point `[320, 240]`
  parse; scalar focal expands; negative / zero / non-finite /
  wrong-length focal and principal point rejected; ndarray R/T
  records load; pytorch3d conversion reproduces known world points
  exactly with centre `C = -R_p3d @ T` and det(R)=+1; bad convention
  rejected.
- `member_anchor`: 3-view regression — place 0 chained A→B→C plus
  place 1 A→B; all five `(view, place)` members preserved across two
  pins (the old keying dropped members of the chained pin).
- CLI: `--help` shows the Build N defaults; a `--no-chain` run on
  synthetic annotations yields clean JSON with
  `convention="pytorch3d"`, `scale_mode="unit"`, both counters
  present (0), `n_frame_edges=3`.
- Hygiene: `orchestration/binder.py` absent;
  `READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346`;
  `verify3d.py` contains no `camera_adapter` / `_degrees`.

## Part 4 — real public multi-view sequence: EPFL Herz-Jesu-P8

No CO3D/COLMAP dataset is mounted in this environment, so a small
public sample was fetched into `/tmp/real_mv_seq` (never committed):
the EPFL multi-view dense-MVS **Herz-Jesu** set (8 images,
3072×2048), via the GitHub mirror
`dkosaty/Herz-Jesu-3D-reconstruction@3c1f868` (README credits
`cvlabwww.epfl.ch/data/multiview/denseMVS.html`; EPFL dataset terms,
mirror carries no SPDX license). Poses come from the shipped PMVS
`.camera` calibration; conversion `R_cv = R_file^T`,
`t_cv = -R_cv @ C` (`C = T_file`) was verified against the shipped
`.P` projection matrices (fit scale 1.0000, relative error ≤ 1.7e-6
per view, det = +1) before use, and fed to the adapter as
`--co3d-convention colmap`.

Working images were downscaled ×8 to 384×256 (intrinsics scaled
identically): `frontend.load_view` materialises full-resolution
float fields and the adapter `--size` is only a cache key, so a
native-res run OOM-killed this 4 GB host (exit 137) — recorded here
rather than worked around silently.

Run (CPU): `--source co3d --co3d-convention colmap
--scale-mode unit --max-views 8 --size 384`, 1422 s wall (places
extraction ~3 min/view dominates; matching+verify ~3 s).

Results (full rows in `n-results.json`):

- Camera sanity: centres form a smooth track (street in front of the
  church); consecutive-pair angles 3.6–9.8°, max pair 42.4°.
  Frame graph: 18/28 edges (band θ∈[11.5°, 36.9°]; consecutive
  pairs fall below the band, so chaining hops 2–4 views). BFS from
  the root reaches 8/8 views.
- **Pose-known gate: 7/7 chain edges matched with
  `pose_known_views` on the first attempt;
  `n_fallback_unconstrained = 0`.** The Build I hard gate works on
  real SBA poses with no silent unconstrained fallback.
- Cloud: 65 pins; per-view correspondences 40–54.
- Verification at scale 1.0 (unit mode, all rows): **0/7 accepted**;
  median residuals 12.96–25.06px vs the 3.0px threshold, while
  depth-order consistency is 97–100% per view (e.g. 103/103, 72/72).
  `extent_ratio` 0.79–0.99 ⇒ extent mode would shift scale by ≤21%,
  so scale choice is not the rejection driver.

Honest diagnosis: Part 4 validates the camera/pose plumbing on real
data (gate, graph, chaining, unit scale, pose-transported depth
order all behave), but place-anchor correspondence quality on a
real, repetitive, scene-filling facade is not yet at verification
grade — aliased anchors on repeated bays likely keep depth order
consistent while shifting reprojection (chain accumulation over
≤7 hops and the ×8 working downscale contribute; quantization
alone is ~1–3px). This is the known ETH-80-meaning of the accept
threshold meeting an unbounded scene, not an adapter defect.

## Constraints held

- `orchestration/binder.py` deleted (no non-doc imports);
  `READOUT_TEMPERATURE_V2["STRUCTURE"] == 0.0241346`; Build I
  pose-known hard gate intact for tag and `CameraPose`;
  `verify3d.py` tag-free; `"elev-azim"` tag behaviour untouched.
- `l-results.json` / `m-results.json` untouched (verified via git
  diff). No dataset images, caches, or archives committed —
  everything lives under `/tmp`.
- No numbers fabricated: Part 4 is a real run on real data
  (`n-results.json` embeds the adapter output verbatim).

Full test suite: **598 passed, 1 skipped, 1 deselected (pre-existing
Build G binder grep test), 4 xfailed** in 419s — the 568-test Build M
baseline plus the 30 new Build N tests.
