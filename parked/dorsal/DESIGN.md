# Dorsal stream

## Percept6 wiring

Keep CHANNELS and ventral readouts unchanged. The bundled stubs work as-is. For native classes add one import immediately after the standalone contracts block: `from percept6.contracts import Place, PlaceMap, PlaceReadouts, GeometryEdge, ChannelGeometry, SharedAlignment` (substitute the real path). The adapter expects frozen dataclasses and the same helper names. Native nested geometry must support from_dict for Scene deserialization.

1. Acquire a field: `m = image_flow(pm, frame_t, frame_t1)` for matching finite H×W grayscale arrays (prefer [0,1]). Alternatively `m = tracked(pm, source)` for a dictionary or get_velocity(place_id) provider, or `m = tracked(pm, pm_next, alignment)` using SharedAlignment.pairs (omit alignment for identical IDs). Pass velocities in pixels per frame. Missing keys, None and zero tracks abstain; nonzero supplied tracks are trusted.
2. Analyze: `s = analyze(pm, m, camera_motion=cam)` where cam defaults to None. Use s.field for image motion, s.residual for dominant-motion-compensated flow, s.components for moving anchor bounds and s.depths for observability. If global_motion.confidence is zero, residuals are uncompensated. Use observable before reading direction. Positive y points down; bearings are clockwise from +x in [0, 2π). Speed, direction, divergence, curl and TTC are derived properties, not duplicate serialized state.
3. Attach separately: `dorsal_by_view[pm.view_id] = s.geometry`. This is a DORSAL ChannelGeometry with exactly pm.place_ids, not a fifth appearance channel. Edge distance is anchor separation divided by map extent. Bearings run a to b; depth_order points near to far. Component IDs index the same anchors.
4. Lift: `lifted, meta = lift_places_3d(pm, m, camera_motion=cam)`. Example `cam = CameraMotion(400., (.1, 0.), static_ids, .2)` for a 400 px focal length, 0.1 scene units rightward camera displacement and 0.2 px disparity noise. Supply a tuple of independently known static IDs and derotated flow (not residuals). No calibration? Keep cam=None. This returns new places, clears unsupported depth to (0,0), and preserves readouts. Never interpret the sentinel as a measured distance.
5. Handoff: `gates = proposals(pm, s, pm_next, dt=1., radius=4.)`. Use these candidate IDs before ventral scoring and one-to-one assignment. Predictions blend measured motion with component mean plus dominant motion. Unobservable places keep every candidate. This is a short-horizon gate, not general viewpoint prediction.

## Local motion · V1 / MT

A box-filtered dyadic pyramid handles moderate displacement. At each level bilinear warping linearizes brightness constancy. Window sums of gradient outer products form a 2×2 tensor. Solve for a shared velocity using the warped residual plus each pixel's current projected velocity. Use a damped step capped at 0.8 px. Read the dense result at rounded Place anchors. Coherence is the eigenvalue gap divided by trace. Low energy abstains; a weak second eigenvalue yields only the dominant normal projection, confidence at most 0.08 and observable=False. Static, large-residual and out-of-bounds samples abstain. Confidence is a heuristic, not a probability.

## Dominant motion · MST

Fit v = b + e r + w J r about the map centroid, with J a quarter turn. A bounded deterministic two-point consensus search seeds six Huber iterations and an inlier refit. Require three reliable inliers and a strict majority of usable tracks. Translation is measured at the centroid. Divergence is 2e, curl is 2w. Positive scale gain g = hypot(1+e,w) − 1 gives approximate TTC 1/g in frames at the second frame under constant axial approach. Pairwise separation growth offers a local cue. Zoom or non-rigid expansion can mimic approach; TTC alone is not metric depth.

## Common fate and depth · parietal layout

Spatial edges connect noncoincident anchors. Within link_radius (default 45% of extent), similar nontrivial residuals yield common_fate; large differences yield motion_opposition. Connected components allow multiple motions, including singletons. Different edge kinds are separate records; spatial and motion evidence can coexist. Clustering assumes locally similar translations, not rigid-body proof. Chaining can merge parts; depth layers can also create residual motion.

For a pinhole camera with pure lateral baseline B, disparity d is flow projected opposite camera travel. Require d > 3σ and transverse error ≤ 3σ. Use Z = f|B|/d and first-order σZ = Zσ/d, assuming exact calibration. Depth order requires separation above twice combined uncertainty. Unknown baseline, pure rotation, untrusted surfaces and weak parallax abstain. Independent motion parallel to the baseline cannot be detected from these two frames alone.

## Cost and limits

For P pixels, I iterations per level and N places, separable cumulative sums and geometric downsampling cost O(IP) time and O(P) working memory. Fixed-budget dominant fitting is O(N); all-pairs geometry is O(N²) time and storage. Proposal gating costs O(NM) for M targets. No learned state or random sampling. Use small sparse maps. Occlusions, lighting changes, repeating textures, fast motion aliasing, mixed windows and rolling shutter can corrupt flow. The consensus may follow a large foreground object rather than the camera; zero-motion background is excluded. A single similarity cannot model perspective or general 3D camera motion.

## Verification

Python 3.10+ and NumPy only at runtime. For tests install numpy and pytest, then run `python -m pytest -q test_dorsal.py` in the extracted directory. All fixtures are generated locally. Frozen records support to_dict() and Class.from_dict(data), including a JSON round-trip with tuple reconstruction.