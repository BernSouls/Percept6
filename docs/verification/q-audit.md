# Build Q — Phase 2 read-only compatibility audit (p6ext vs live repo)

Exact `file:line` contracts the Stage-1 wiring (Phase 3) depends on.
All line numbers at HEAD `0edceda` unless noted. Read-only: no live
file was modified by this audit.

## 1. Place ID persistence / TrackIDMap design

* `Place.place_id` is minted **per rebuild, never persisted**:
  `matching/m70/placemap.py:1221` — `pid = "%s:p%03d" % (view_id, idx)`
  inside `build_place_map` (`placemap.py:755`). The index is the
  salience-selection order, so the same physical anchor gets a
  different `place_id` whenever selection order changes.
* `matching/m70/contracts.py:311` — frozen `Place` dataclass;
  `place_id: str` at line 313; `__post_init__` requires non-empty
  `place_id`/`view_id`/`object_id` (line 350).
* `matching/m70/contracts.py:753` — frozen `PlaceMap`; places/readouts
  are re-sorted by `place_id` at construction (line 795) and must be
  length-matched and aligned (lines 800-808). `place_ids` property at
  line 813. A PlaceMap therefore cannot be mutated in place to carry
  cross-frame identity.
* `matching/m70/contracts.py:542-559` — `ChannelGeometry.place_ids`
  canonicalised sorted/unique; `assert_shared_place_ids` at line 588
  requires one identical ID set across the four channel graphs.
* **No `TrackIDMap` exists anywhere in the repo** (grep across
  `matching/`, `scripts/`, `tests/` — only `p6ext` mentions
  `track_id`). Design for Stage 1: the runner owns a persistent
  bidirectional map `track_id <-> (view_id, place_id)`, minted by
  correspondence (match_pair alignment pairs), never stored on the
  frozen `PlaceMap`. Tracked frames that reuse one `view_id` keep
  `place_id` stability only while selection order is unchanged —
  the runner must verify geom reuse against actual `place_ids`
  (see §4), not assume it.

## 2. `p6ext.adapters.ortho_from_pose` vs live `verify3d.OrthographicPose`

* Live: `matching/m70/verify3d.py:48` `OrthographicPose` (frozen
  dataclass, fields `R`, `t`, `scale`); `project` at lines 59-63:
  `cam = X @ R.T; xy = scale * cam[:, :2] + t; return xy, scale*cam[:,2]`.
  Convention (module docstring, lines 10-11): camera x right, y down,
  z into image; `x = s * (R X)[0:2] + t`.
* p6ext: `p6ext/projectors.py` `Ortho.project(X) = s * X[:, :2] + c`
  (c defaults 0). `p6ext/adapters.py:8-15` `ortho_from_pose` builds
  `t3 = [t/scale, 0]` and self-checks against `pose.project(X)[0]`
  with `atol=1e-6`.
* **Measured** (random cloud, rotations, scales 1.0/100/37.5/0.013):
  bit-identical at scale 1.0; max abs diff 1.1e-13 @100, 2.8e-14
  @37.5, 1.8e-15 @0.013 otherwise. NOT bit-for-bit for scale != 1 —
  the `t/scale` round-trip (`s*(t/s) != t` in floating point).
  Verdict: use the live `OrthographicPose` for anything fed to
  `verify3d.verify_cloud` (residual gates); `Ortho` is fine inside
  p6ext fits where its own convention is self-consistent. The
  adapter check `atol=1e-6` is a convention check, not an equality
  proof.

## 3. Scorer contracts — apply each factor exactly once

* `matching/m70/calibration.py:590` `CalibratedLLRProfile` (frozen
  dataclass: `coverage`, `dustbin`, `channels`, `combo_weights`);
  `channel_llr(channel, value)` at line 630 returns
  `curve.score(value)` or 0.0 without a curve.
* `matching/m70/correspondence.py:1942`
  `_unified_channel_sum(by_channel, fuse_channels, channel_curves,
  combo_weights, model_prior, condition_confidence)`:
  `S = sum_ch model_prior[ch] * condition_confidence[ch] *
  combo_weight[ch] * LLR_ch(by_channel[ch])` over `fuse_channels`
  only; missing entries default 1.0; a channel without a curve
  contributes 0; abstained channels contribute nothing (lines
  1944-1967). This is the ONLY weighting in unified mode —
  "vs­im channel weights / query-self channel weights / knob scales
  are NOT multiplied on top (non-stacking contract, unit-tested)".
* `matching/m70/query_weighting.py:521`
  `condition_confidence(reliabilities, *, cohort_llrs=None,
  visibility_fraction=None, knob_scales=None, mode="cohort",
  agreement_floor=0.15, agreement_temp=0.5)` — per-channel [0,1]
  confidence, computed ONCE per query from the cohort.
* `model_prior` is `StoredObject.channel_weights`
  (`matching/m70/pipeline.py:44`): validated to
  `[ENROLL_WEIGHT_MIN=0.25, ENROLL_WEIGHT_MAX=2.5]` at line 56-64.
* Live usage (the non-stacking template Stage 1 must copy):
  `matching/m70/pipeline.py:512` calls `_unified_channel_sum` once
  with `(by_channel, fuse_channels, profile.channels,
  profile.combo_weights, obj.channel_weights, cond_conf)` where
  `cond_conf` comes from a SINGLE pass-1 `match_pair` per candidate
  (`pipeline.py:440-485`, legacy combined discarded,
  `unified_fusion=False` on pass 1). Inside `match_pair` unified
  mode, `correspondence.py:2487-2489` applies the same sum internally
  — so feeding `model_prior`/`condition_confidence` INTO
  `match_pair(unified_fusion=True)` **and** applying
  `_unified_channel_sum` outside would stack factors twice.
  Stage-1 `my_scorer` contract: pass-1 `match_pair` (no unified),
  then `_unified_channel_sum` exactly once with
  `(obj.channel_weights, cond_conf)`; `p6ext.accumulate.Evidence`
  only sums the returned LLRs across parts/bins.
* `p6ext/accumulate.py` `Evidence.__call__(part_id, bin_key, info)`
  calls `score(part_id, info) -> {object_id: llr or None}` and logs
  finite LLRs; `totals()` sums per object. Signature matches
  `p6ext.keyframe.Ports.accumulate` (`keyframe.py:144`).

## 4. Smallest opt-in placemap path for tracked frames

* Entry: `matching/m70/placemap.py:755`
  `build_place_map(path, *, view_id, object_id, ..., view_input=None)`.
  When `view_input` is supplied it is used directly
  (`view = frontend.load_view(path) if view_input is None else
  view_input` inside) — **this is the tracked-frame seam; no
  signature change needed for zero-Gabor**.
* Zero-Gabor: pass
  `ViewFields(image, DenseField(nodes=(), maps={}, stats={}))`
  (`frontend.py:19-23` dataclasses; `perception/local_difference.py:170`
  `DenseField`). `dense_field(rgb, scales=())` would still build the
  Gabor bank (`local_difference.py:296`) — the empty-field route is
  the true zero-Gabor path. Precedent:
  `tests/test_build_p.py` `_vf()` helper uses exactly this shape.
  With no dense nodes, candidates come from graph anchors + sidecar
  only; `build_place_map` requires >= `PLACE_MIN` (100) in-core
  candidates and raises otherwise — the runner must fall back to a
  full build on that `ValueError` (honest abstention, not a crash).
* Tracked graph: `graph/build.py:31` `ImageGraph` is a plain
  (non-frozen) dataclass. Tracked update = deepcopy the previous
  graph, rewrite `subgraph.anchor_of_node` and `node_positions`
  (read-only sidecar, `placemap._sidecar_positions`) to the
  predicted positions; sigs untouched. Readouts are then re-pooled
  from the NEW image at the moved anchors by `_readouts_for`.
* No `ChannelGeometry` rebuild: `match_pair` looks geom edges up
  by `place_id` string (`correspondence.py:1887+` `idx_a[ch].get(pid)`)
  and only falls back to geom `place_ids` when the map lacks them
  (lines 1874-1884) — so stale geoms with mismatched IDs silently
  assert nothing instead of crashing. Runner rule: reuse previous
  geoms **iff** `geom.place_ids == pm.place_ids` (tuple equality)
  for all four channels and `view_id` matches; else rebuild via
  `matching/m70/continuity.py:230` `build_channel_geometries`.
* Foreground mask in STRUCTURE v2: `placemap.py:1525`
  `r_nl = max(2.5*r, place.extent, r_in + 1.5*r)`; annulus mask at
  line 1701 `ann = (rr > r_in) & (rr <= r_nl) & valid_grad`.
  Opt-in hook: `fg_mask=None` threaded
  `build_place_map -> _readouts_for -> _readouts_v2_for`, applied as
  `ann &= fg_mask_slice` when provided. Default `None` must be
  bit-identical (Stage-1 edit, §Phase 3).

## 5. Depth / verify contracts (Stage-1 glue)

* `matching/m70/dorsal.py:515` `Depth(place_id, z, sigma_z,
  rigidity_err, observable, reason, frame_view_id)` — attributes
  match `p6ext.adapters.require_frame(depths, view_id)` exactly
  (`d.place_id`, `d.frame_view_id`, `d.observable`). Depths are
  stamped with `place_map.view_id` by `lift_places_3d`
  (`dorsal.py:542`), so a frame mismatch raises instead of silently
  mixing frames. `Place.observable_z` flips True only for measured
  depth (`contracts.py:344-348` hazard note; `dorsal._lift`).
* `matching/m70/verify3d.py:571`
  `verify_cloud(cloud, correspondences, query_pm=None, *,
  dustbin_llr=None, visibility_dustbin=False, scale=None,
  visibility_radius_px=None, gate_px=None, accept_median_px=2.0,
  min_correspondences=4, min_visible_fraction=0.5, pose_huber_px=None,
  depth_order_edges=())`. `VerificationResult` (line 531):
  `accepted`, `pose`, `residuals_px`, `median_residual_px`,
  `n_correspondences`, `visible`, ... Correspondences are
  `pin_id -> query (x,y)` or `pin_id -> query place_id` when
  `query_pm` given. Too-few correspondences returns
  `accepted=False, reason="too_few_correspondences"` (not a raise).
* `verify3d.cloud_depth_order_edges(points_by_id, pin_pairs, *,
  pose=None, min_dz=0.0)` (line 479): canonical-z ordering when
  `pose=None`; returns `[(near_id, far_id), ...]`. Empty edges are
  uninformative and never gate (`DEPTH_ORDER_MIN_TOTAL=8`, line 566).
* `p6ext.keyframe.KeyframeController.step` (keyframe.py:184-233):
  reasons are `"drift"` (median EMA residual >= tau_res*sigma),
  `"information"` (pose MI >= tau_mi), `"novel_view"` (per-(part,bin)
  ledger). `allow_3d = parallax_rad >= min_parallax` (default 2 deg).
  On `ACCEPTED` with novel patches it calls
  `ports.accumulate(p, key, {track_id: quality})` (line 219) — the
  ONLY path that reaches L5 evidence. `REFRESHED_2D` clears drift
  without accumulating. Liveness failure calls `self.reset()` then
  `ports.reinit(why)` (line 231) — `reinit` must also reset the L5
  evidence (contract in `Ports`, keyframe.py:146).
