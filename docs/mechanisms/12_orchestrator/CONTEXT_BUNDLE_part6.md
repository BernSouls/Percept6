### `p6ext/rigidity.py:248-337` — def `rigidity_2d_test`

```python
def rigidity_2d_test(part_id, xy_ref, xy_cur, track_ids, persist, *, sigma_px=2.0,
                     alpha=0.01, min_motion_px=2.0, dorsal_scene=None, fold_priors=None,
                     place_to_tid: Optional[Mapping] = None, epochs=None):
    """Use one Persist per part. Non-planar relief under large rotation can read non-rigid.

    [Build Z9.5 F15] ``epochs`` (optional, aligned with track_ids):
    the anchor-epoch label of each track's REFERENCE position.  A
    single affine fit is only meaningful within one reference
    snapshot; when epochs are supplied the test restricts itself
    to the largest common-epoch cohort (ties -> smallest label)
    and other-epoch tracks are excluded from fit AND labels.
    Legacy callers (single-snapshot reference dicts) pass None."""
    ref, cur = np.asarray(xy_ref, float), np.asarray(xy_cur, float)
    ids = list(track_ids)
    m = np.isfinite(ref).all(1) & np.isfinite(cur).all(1)
    ref, cur, ids = ref[m], cur[m], [i for i, k in zip(ids, m) if k]
    if epochs is not None:
        ep = [e for e, k in zip(list(epochs), m) if k]
        if len(ep) != len(ids):
            raise ValueError("epochs must align with track_ids")
        _counts = {}
        for e in ep:
            _counts[e] = _counts.get(e, 0) + 1
        if _counts:
            # [Phase A3b] numeric epoch ordering for the tie-break:
            # str(e) sorts "10" < "2", silently preferring a LATER
            # epoch cohort on ties.  Numeric epochs (and numeric
            # strings) order by value; non-numeric labels fall
            # back to lexical order after all numeric ones.
            def _epoch_order(e):
                try:
                    return (0, float(e), "")
                except (TypeError, ValueError):
                    return (1, 0.0, str(e))
            _best = min(_counts,
                        key=lambda e: (-_counts[e], _epoch_order(e)))
            _cm = np.array([e == _best for e in ep], bool)
            ref, cur = ref[_cm], cur[_cm]
            ids = [i for i, k in zip(ids, _cm) if k]

    def no(reason, motion=0.0):
        persist.update("unknown")
        return Rigidity2DResult(part_id, "unknown", False, 0.0, reason, motion_px=motion)

    n = len(ids)
    if n < 6:
        return no("fewer_than_6_tracks")
    motion = float(np.quantile(np.linalg.norm(cur - ref, axis=1), 0.9))
    if motion < min_motion_px:
        return no("insufficient_motion", motion)
    _, sv, Vt = np.linalg.svd(ref - ref.mean(0), full_matrices=False)
    if sv[1] <= 0.05 * sv[0]:
        return no("collinear_reference", motion)

    c_one, n_keep_one = _affine_cost(ref, cur, sigma_px)
    p = float(chi2.sf(c_one, 2 * n_keep_one - 6))
    verdict = "non_rigid" if p < alpha else "rigid"
    confirmed = persist.update(verdict)
    labels = {}
    if verdict == "non_rigid":
        s = (ref - ref.mean(0)) @ Vt[0]
        masks = [s <= b for b in np.unique(np.quantile(s, np.linspace(0.2, 0.8, 7)))]
        for comp in getattr(dorsal_scene, "components", ()):
            # [Build Z fix] components carry place_ids; map to track
            # ids through place_to_tid when supplied (identity else).
            member = {str((place_to_tid or {}).get(pid, pid))
                      for pid in comp.place_ids}
            masks.append(np.array([str(i) in member for i in ids]))
        passing = []
        for lo in masks:
            if lo.sum() < 4 or (~lo).sum() < 4:
                continue
            (ca, ka), (cb, kb) = (_affine_cost(ref[g], cur[g], sigma_px)
                                  for g in (lo, ~lo))
            coherent = all(chi2.sf(c, 2 * k - 6) >= alpha
                           for c, k in ((ca, ka), (cb, kb)))
            if coherent and c_one - ca - cb > 7 * np.log(2 * n) + 6:
                gap = np.linalg.norm(ref[lo][:, None] - ref[~lo][None], axis=2)
                border = [ids[i] for i in np.flatnonzero(lo)[gap.min(1) <= 1.5 * gap.min()]]
                prior = np.mean([(fold_priors or {}).get(i, 0.0) for i in border]) \
                    if border else 0.0
                passing.append((ca + cb, float(prior), lo))
        if passing:
            best = min(x[0] for x in passing)
            lo = max((x for x in passing if x[0] <= best + 4), key=lambda x: (x[1], -x[0]))[2]
            labels = {i: int(not k) for i, k in zip(ids, lo)}
    conf = float(min(1.0, motion / (3 * min_motion_px)))
    return Rigidity2DResult(part_id, verdict, True, conf, p_value=p, motion_px=motion,
                            split_ready=bool(labels) and confirmed == "non_rigid",
                            labels=labels)
```

### `p6ext/rigidity.py:61-75` — def `rigidity_test`

```python
def rigidity_test(X_ref, cov, uv, visible, proj, sigma, R0, t0, observable_z,
                  relief_px=None, alpha=0.01):
    """'rigid' | 'non_rigid' | 'unknown'."""
    if not observable_z:
        return "unknown"
    if not proj.is_perspective and (relief_px is None or relief_px > sigma):
        return "unknown"            # deformation and projection error not separable
    m = visible & np.isfinite(uv).all(1) & np.isfinite(X_ref).all(1)
    if m.sum() < 4:
        return "unknown"
    s = np.linalg.svd(X_ref[m] - X_ref[m].mean(0), compute_uv=False)
    if s[1] <= 1e-3 * s[0]:
        return "unknown"
    _, _, c, rank = fit_pose(X_ref[m], cov[m], uv[m], proj, sigma, R0, t0)
    return "non_rigid" if chi2.sf(c, 2 * m.sum() - rank) < alpha else "rigid"
```

### `p6ext/rigidity.py:102-166` — def `seam_test`

```python
def seam_test(X, cov, uv, s, proj, sigma, R0, t0, widths=(0.15, 0.35),
              margin=6.0, band_margin=6.0):
    """Shared-visible, finite points only. Prismatic joints are not modelled.

    ``margin`` penalises deformable models (hinge/band) against the
    rigid fit; ``band_margin`` [Build S] separately penalises "band"
    against "hinge" in model selection -- raising ``margin`` to
    suppress rigid false splits must not misclassify smooth
    deformation as a sharp hinge (the pre-S code charged the full
    rigid margin against band in BOTH comparisons).

    [Build Q note] The whitener W is frozen at the rigid fit
    (computed once from the rigid pose/covariances and reused for
    every hinge/band candidate). At large hinge angles the true
    per-point covariances rotate with the parts, so W goes stale;
    the shipped 35deg hinge test passes comfortably, but very
    large-angle hinge scores should be read as approximate. The
    n=4 split-subset fits rely on projectors.fit_pose's Build Q
    guards (lam clamp + LinAlgError handling) to return cleanly on
    rank-deficient subsets instead of throwing.
    """
    n = len(X)
    span = np.ptp(s) if n else 0
    if n < 8 or span <= 0:
        return SeamResult("unknown")
    R, t, c_rigid, _ = fit_pose(X, cov, uv, proj, sigma, R0, t0)
    W, _ = whitener(X @ R.T + t, R @ cov @ R.T, proj, sigma)
    size, pen = np.ptp(X, axis=0).max(), np.log(2 * n)
    best = {}
    for b in np.unique(np.quantile(s, np.linspace(0.2, 0.8, 7))):
        lo = s <= b
        if lo.sum() < 4 or (~lo).sum() < 4:
            continue
        Ra, ta = fit_pose(X[lo], cov[lo], uv[lo], proj, sigma, R, t)[:2]
        Rb = fit_pose(X[~lo], cov[~lo], uv[~lo], proj, sigma, R, t)[0]
        rv = Rotation.from_matrix(Ra.T @ Rb).as_rotvec()
        p0 = X[np.argsort(np.abs(s - b))[:4]].mean(0)
        for wd in (0.0, *widths):
            if wd == 0:
                w = (s > b).astype(float)
            else:
                g = np.clip((s - b) / (wd * span) + 0.5, 0, 1)
                w = g * g * (3 - 2 * g)

            def res(q):
                base = Rotation.from_rotvec(q[:3]).as_matrix() @ Ra
                Y = Rotation.from_rotvec(w[:, None] * q[6:9]).apply(X - q[9:]) + q[9:]
                r = np.einsum("nij,nj->ni", W, uv - proj.project(Y @ base.T + q[3:6]))
                return np.concatenate([r.ravel(), (q[9:] - p0) / (10 * size)])

            for start in (rv, np.zeros(3)):
                q0 = np.concatenate([np.zeros(3), ta, start, p0])
                q = least_squares(res, q0, x_scale="jac", max_nfev=60).x
                c = float((res(q)[:2 * n] ** 2).sum())
                name, k = ("hinge", 12) if wd == 0 else ("band", 13)
                score = c + k * pen
                if name not in best or score < best[name][0]:
                    best[name] = (score, float(b), float(wd), q[9:], q[6:9])
    if not best:
        return SeamResult("unknown")
    name = min(best, key=lambda k: best[k][0]
               + (band_margin if k == "band" else 0.0))
    if best[name][0] + margin >= c_rigid + 6 * pen:
        return SeamResult("rigid")
    return SeamResult(name, *best[name][1:])
```

### `perception/local_difference.py:170-177` — class `DenseField`

```python
class DenseField:
    """The field of one image: its nodes plus the maps they were read from."""

    nodes: Tuple[DenseNode, ...]
    #: per-scale (activity, energy, coherence) maps, for the measurements in
    #: `coverage`/`stability` and for a test that wants to look at the field.
    maps: Dict[str, Any] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)
```

### caller `scripts/inspect_channels.py:1-20` (references `Stage1Runner`)

```python
#!/usr/bin/env python3
"""Build Z5 visual-layers audit (read-only): what the front-end lenses,
nodes and the four segregated channels actually produce on cat1/cat5,
and how zero-Gabor tracked rebuilds (t>0) differ from the full front-end
(t=0) on the exact same frame.  Mirrors scripts/inspect_memory.py's
runner setup exactly (enroll + Stage1Runner closed loop, strict 2D),
with the five Z4 flags ON; additionally builds, per target frame, the
FULL front-end place map (frontend.load_view + build_place_map) and a
legacy ungated zero-Gabor tracked map for drift isolation.

Outputs (docs/verification/xray_channels by default):
  lenses_<tag>_t*.png        every DenseField map, large, with stats
  nodes_<tag>_t*.png         dense/graph funnel + baseline-vs-Z4 places
  channel_<ch>_<tag>_t*.png  per-channel reconstructions on the real image
  t0_vs_tracked_<tag>_t*.png full vs zero-Gabor tracked, same frame
  channel_stats.json         dead/flat/saturated + separation + drift
  index.html
Nothing here feeds back into production; no numbers are hidden.
"""
import argparse
```

### caller `scripts/inspect_channels.py:148-176` (references `Stage1Runner`)

```python
            continue
        counts[ch] = dict(Counter(e.kind for e in g.edges))
        lst = []
        for e in g.edges:
            if e.a in idx_of and e.b in idx_of:
                lst.append((idx_of[e.a], idx_of[e.b], e.kind, float(e.weight)))
        out[ch] = lst
    return out, counts


def run_capture(tag, frames, targets, tmp_root, z5=False):
    """Z4 closed-loop run; lightweight capture every frame, rich at targets."""
    import pc_eval_video as PEV
    from p6ext.accumulate import Evidence
    from p6ext.runner import Stage1Runner
    _enr = {}
    if z5:
        _enr = dict(coverage_fill=True)  # [Part 4] typed/additive/colour sole path
    stored, view0 = PEV.enroll(frames, tag, tmp_root, **_enr)
    _z5kw = {}  # [Part 4] Z5 sole path
    r = Stage1Runner(
        [stored], llr_profile=PEV.harness_profile(),
        enable_ego_gate=True, enable_rigidity_2d=True,
        allow_ordinal_depth_edges=True, enable_top_down_feedback=True, **_z5kw)
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks()
    tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    tmax = min(max(targets) + 1, len(frames) - 1)
    caps = {}
```

### caller `scripts/inspect_channels.py:280-308` (references `build_tracked_map`)

```python
def _tracked_mode():
    #: [Build Z7a] actual active tracked-build mode name for titles
    #: (was a hardcoded "Z4 tracked map" even under --enable-z5).
    #: [Build Z7b] every title/label derives from this single source
    #: (no hardcoded "Z6"/"Z4" strings in panels).
    return "Z6 tracked map" if _Z5_FLAG else "Z4 tracked map"


def _tracked_short():
    #: [Build Z7b] short form ("Z6"/"Z4") for compact labels.
    return "Z6" if _Z5_FLAG else "Z4"


def legacy_tracked(cap, tag, t):
    from p6ext.runner import build_tracked_map
    _kw = {}
    if _Z5_FLAG:
        _kw = dict(coverage_fill=True)  # [Part 4] sole path
    pm, geoms, _reused = build_tracked_map(
        cap["prev_graph"], cap["image"], cap["positions2d"],
        view_id=f"{tag}:legacy{t}", object_id=tag, **_kw)
    return pm, geoms


# --------------------------------------------------------------- statistics
def map_stats(arr):
    a = np.asarray(arr)
    out = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.dtype == bool:
```

### caller `scripts/inspect_memory.py:50-78` (references `Stage1Runner`)

```python
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

import pc_eval_video as PEV  # noqa: E402
from p6ext.accumulate import Evidence  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402

try:
    from scipy.spatial import ConvexHull
except Exception:  # pragma: no cover
    ConvexHull = None

DPI_FULL = 150
CUE_COLORS = {"motion_parallax": "#4db8ff", "occlusion": "#ffb84d",
              "texture_gradient": "#7dff6a"}
COMP_COLORS = ["#ff6b6b", "#4db8ff", "#ffd166", "#7dff6a", "#c792ff",
               "#ff9f43", "#54a0ff", "#5f27cd"]


# ---------------------------------------------------------------- helpers
```

### caller `scripts/inspect_memory.py:1619-1647` (references `Stage1Runner`)

```python
          flush=True)
    tmp_root = tempfile.mkdtemp(prefix="xray_")
    _z5_enroll = {}
    if args.enable_z5:
        _z5_enroll = dict(coverage_fill=True)  # [Part 4] sole path
    stored, view0 = PEV.enroll(frames, tag, tmp_root, **_z5_enroll)
    static = _extract_static(view0)
    print(f"[{tag}] dense maps: {sorted(static['maps'])}; graph nodes="
          f"{static['graph_n_nodes']} edges={len(static['graph_edges'])}", flush=True)
    # exact closed_loop_on setup from pc_eval_cues_video.py
    z4_kw = {}
    if args.enable_z4 or args.enable_z5:
        z4_kw = dict()
    # [Part 4] enable_z5_fixes removed: Z5 bundle is unconditional.
    runner = Stage1Runner(
        [stored], llr_profile=PEV.harness_profile(),
        enable_ego_gate=True, enable_rigidity_2d=True,
        allow_ordinal_depth_edges=True, enable_top_down_feedback=True,
        **z4_kw)
    evidence2d = Evidence(runner._score)
    runner.controller.ports.accumulate_2d = evidence2d
    tracker = PEV.LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays = [PEV._track_gray(f) for f in frames]
    tracks_by_t = [None] * len(frames)
    for t in range(1, len(frames)):
        tracks_by_t[t] = tracker.step(grays[t - 1], grays[t])

    snaps, crashes = [], 0
```

### caller `scripts/make_traces_z8b.py:28-56` (references `Stage1Runner`)

```python
    if snap is not None:
        SNAPS.setdefault(T['t'], []).append(snap)
    return snap
R.try_snapshot = _try_wrap

WINDOWS = {'cat1': 59, 'cat5': 245, 'cat3': 101, 'white': 121}
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}

def run(tag):
    frames = load_frames(PATHS[tag], stride=1, width=128)
    tmax = min(WINDOWS[tag], len(frames))
    tmp = tempfile.mkdtemp(prefix=f'z8af_trace_{tag}_')
    stored, view0 = PEV.enroll(frames, tag, tmp, coverage_fill=True)
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                     enable_ego_gate=True, enable_rigidity_2d=True,
                     allow_ordinal_depth_edges=True,
                     enable_top_down_feedback=True,
                     # [Build Z9 Part 0.1] production default: L10
                     )  # [Part 4] L10 ego exclusion unconditional
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks(); tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    figs, verdicts, freeze_log, places_log = {}, {}, {}, {}
    SNAPS.clear()
    crashes = 0; t0 = time.time()
    for t in range(tmax):
        T['t'] = t
        fr = frames[t]
```

### caller `scripts/make_traces_z95.py:1-28` (references `greedy_place_assignment`)

```python
"""[Phase A2] Z9.5 scoreboard trace generator (reconstructed protocol).

Modeled on scripts/make_traces_z8b.py (identical runner flags,
windows, enrollment, LK/bg-fg split) with the Z9.5 stage variants:
  unp   unprompted (fg_mask=None)                      -> unp_{tag}.pkl
  pro   prompted: corrected GT mask (nearest sampled GT
        frame, docs/verification/iou_masks/<tag>/) as fg_mask
        from t0 until slot-0 freeze (bank non-empty),
        cap 60 frames, then unprompted                -> pro_{tag}.pkl
  boff  unprompted with border appearance modes
        monkeypatched OFF (witness absent)            -> boff_{tag}.pkl
Env: Z95_TRACE_PREFIX (default /tmp/z95_traces/),
     ABLATE=F1  legacy many-to-one unbounded nearest-place
     assignment replacing greedy_place_assignment (F1 site
     runner.py assignment only; lk prune kept -- see report).
Usage: python scripts/make_traces_z95.py <mode> <tag> [...]
"""
import os
import pickle
import sys
import tempfile
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
```

### caller `scripts/make_traces_z95.py:42-70` (references `greedy_place_assignment`)

```python
    _fig.border_appearance_modes = lambda *a, **k: None

if ABLATE == 'F1':
    def _legacy_greedy(pred_pts, anchors, radius):
        """Pre-F1 assignment: nearest anchor per row, many-to-one,
        unbounded (radius ignored)."""
        out = {}
        if not len(anchors) or not len(pred_pts):
            return out
        A = np.asarray(anchors, float)
        for k, pp in enumerate(pred_pts):
            d = np.hypot(A[:, 0] - float(pp[0]), A[:, 1] - float(pp[1]))
            out[k] = int(np.argmin(d))
        return out
    R.greedy_place_assignment = _legacy_greedy

T = {'t': -1}
SNAPS = {}
_orig_try = R.try_snapshot


def _try_wrap(pm, gated, cfg):
    snap = _orig_try(pm, gated, cfg)
    if snap is not None:
        SNAPS.setdefault(T['t'], []).append(snap)
    return snap


R.try_snapshot = _try_wrap
```

### caller `scripts/make_traces_z95.py:93-121` (references `Stage1Runner`)

```python
            continue
        m = cv2.resize(m, (shape[1], shape[0]),
                       interpolation=cv2.INTER_NEAREST)
        out[t] = m > 127
    return out


def run(tag):
    frames = load_frames(PATHS[tag], stride=1, width=128)
    tmax = min(WINDOWS[tag], len(frames))
    gt = _gt_masks(tag, frames[0].shape[:2]) if MODE == 'pro' else {}
    gt_ts = sorted(gt)
    tmp = tempfile.mkdtemp(prefix=f'z95_trace_{MODE}_{tag}_')
    stored, view0 = PEV.enroll(frames, tag, tmp, coverage_fill=True)
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                     enable_ego_gate=True, enable_rigidity_2d=True,
                     allow_ordinal_depth_edges=True,
                     enable_top_down_feedback=True)
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks()
    tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    figs, verdicts, freeze_log, places_log = {}, {}, {}, {}
    SNAPS.clear()
    crashes = 0
    t0 = time.time()
    frozen = False
    for t in range(tmax):
        T['t'] = t
```

### caller `scripts/pc_eval_cues_video.py:1-17` (references `Stage1Runner`)

```python
"""Build Z2: real-video cue evaluation driver (cat1/cat3/cat5).

Runs the Stage1Runner over real 2D-only video files (OpenCV decode in
scripts/ only) with strict honest contract: depths=None,
R_cam_part=None, c_cam=None, ref_dist=None, fg_mask=None -- no
fabricated poses or depths, no GT masks.  Tracks are the same REAL
pyramidal-LK + Shi-Tomasi replenishment machinery as
pc_eval_video.py (imported, not duplicated; pc_eval_video.py itself
is untouched).

Modes:
  --cues off   strict legacy runner (all Build Z/Z2 flags False)
  --cues on    enable_ego_gate + enable_rigidity_2d +
               allow_ordinal_depth_edges (optional --ablate <cue>)
  --cues both  run off then on per video (combined JSON)

Per-run stats: ego regime counts, tracked-map/drift-valid frames,
```

### caller `scripts/pc_eval_cues_video.py:39-67` (references `Stage1Runner`)

```python
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pc_eval_video as PEV  # noqa: E402
from p6ext.accumulate import Evidence  # noqa: E402
from p6ext.ego import EgoRegime, classify_ego_regime  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402

CUE_NAMES = ("motion_parallax", "occlusion", "texture_gradient",
             "common_fate")


def load_video(path, width, max_frames, stride):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    frames, idx, total = [], 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
```

### caller `scripts/pc_eval_cues_video.py:84-112` (references `Stage1Runner`)

```python


def run_one(path, frames, total_read, *, mode, ablate, seed):
    cues_on = mode != "off"
    tag = Path(path).stem
    tmp_root = tempfile.mkdtemp(prefix="z3_cues_")
    stored, view0 = PEV.enroll(frames, tag, tmp_root)
    kw = {}
    if cues_on:
        kw = dict(enable_ego_gate=True, enable_rigidity_2d=True,
                  allow_ordinal_depth_edges=True,
                  ablate_cues=(ablate,) if ablate else ())
        if mode == "closed_loop_on":
            kw["enable_top_down_feedback"] = True
    runner = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                          **kw)
    evidence2d = None
    if mode == "closed_loop_on":
        # [Build Z3] SEPARATE 2D Evidence sink: REFRESHED_2D keyframe
        # activity is logged here, never in 3D Evidence.totals().
        evidence2d = Evidence(runner._score)
        runner.controller.ports.accumulate_2d = evidence2d
    tracker = PEV.LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays = [PEV._track_gray(f) for f in frames]
    tracks_by_t = [None] * len(frames)
    for t in range(1, len(frames)):
        tracks_by_t[t] = tracker.step(grays[t - 1], grays[t])

```

### caller `scripts/pc_eval_video.py:1-15` (references `Stage1Runner`)

```python
"""Build T: real-sequence end-to-end driver for p6ext Stage1Runner.

Runs the full stack (L0 ego -> L1 tracked placemap -> L2 Phase A/B ->
L4 anchor port -> L5 Evidence, plus opt-in Stage-2 rigidity/seam and
Stage-3 partgraph) over a real image sequence directory and writes a
diagnostics JSON (per-frame L0-L6a traces + summary counters).

Input honesty contract:
- Tracks are REAL: pyramidal Lucas-Kanade (OpenCV) seeded from the
  enrollment graph's anchor nodes, replenished with fresh Shi-Tomasi
  features (negative ids, never colliding with graph node ids).
- Background witnesses are REAL static-consensus tracks
  (displacement <= bg_disp_px after >=2 frames); foreground is the
  rest.  No GT masks, no GT poses, no GT depths are injected.
- Depths are None (no depth sensor on these sequences): Stage-2
```

### caller `scripts/pc_eval_video.py:48-76` (references `Stage1Runner`)

```python
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import frontend  # noqa: E402
from matching.m70.placemap import build_place_map  # noqa: E402
from matching.m70.pipeline import StoredObject  # noqa: E402
from matching.m70.recognition import ViewGraph  # noqa: E402
from matching.m70.continuity import build_channel_geometries  # noqa: E402
from p6ext.deform import DeformGraph, fit_similarity_2d  # noqa: E402
from p6ext.fg_split import _spread_cells, split_bg_fg  # noqa: E402,F401  [Z9 Part 2] moved; re-exported for harness compatibility
import p6ext.runner as R  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402
from dataclasses import replace as _dc_replace  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from matching.m70 import dorsal as _DOR  # noqa: E402
from matching.m70 import bundle3d as _B3D  # noqa: E402
from matching.m70 import camera_adapter as _CA  # noqa: E402
from matching.m70.correspondence import match_pair as _match_pair  # noqa: E402
from matching.m70.correspondence import NoCorrespondence as _NoCorr  # noqa: E402


def harness_profile():
    """Same construction as tests/dense_harness.profile() (the shared
    synthetic-harness LLR profile), inlined so the driver needs no
    test-suite imports."""
    def curve(ch):
```

### caller `scripts/pc_eval_video.py:666-694` (references `Stage1Runner`)

```python
    pm0 = build_place_map(str(p0), view_id="stored:0", object_id=tag,
                          descriptor_version="v1", view_input=view,  # [Part 3] was "v2"
                          coverage_fill=bool(coverage_fill))
    geoms0 = build_channel_geometries(pm0, str(p0), view_fields=view.fields)
    stored = StoredObject(tag, (ViewGraph(pm0, geoms0),))
    return stored, view


def run_sequence(frames, tag, *, stage2=False, stage3=False, focal=None,
                 seed=0, bg_disp_px=1.0, verbose=True, geom=None,
                 extra_frames=None, extra_tag=None, lift_idx=(0, 1, 2, 3),
                 causal=False):
    from collections import Counter
    diag = {"verify": [], "channels": [], "deform": []}
    _vs, _cu, _dg = R.Stage1Runner._verify_staged, R._unified_channel_sum, DeformGraph.step

    def vs_wrap(self, cloud, corr, **kw):
        r = _vs(self, cloud, corr, **kw)
        diag["verify"].append({
            "accepted": bool(r.accepted), "reason": r.reason,
            "med": (None if r.median_residual_px is None
                    else float(r.median_residual_px)),
            "det": (None if r.pose is None else float(r.pose.det)),
            "do": list(r.depth_order), "fdo": list(r.flipped_depth_order),
            "nvis": int(r.n_visible), "nvis_m": int(r.n_visible_matched)})
        return r

    def cu_wrap(by_channel, fuse_channels, curves, combo, weights, conf):
        s = _cu(by_channel, fuse_channels, curves, combo, weights, conf)
```

### caller `scripts/pc_eval_w_trackA_bonn.py:24-52` (references `Stage1Runner`)

```python
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import calibration as CAL
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.pipeline import StoredObject
from matching.m70.recognition import ViewGraph
from matching.m70.continuity import build_channel_geometries
from matching.m70 import dorsal as _DOR
from matching.m70 import bundle3d as _B3D
from matching.m70.correspondence import match_pair as _match_pair
from p6ext.runner import Stage1Runner
from dataclasses import replace as _dc
import p6ext.deform as _defmod
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile

T_m = np.array([[1.0157,0.1828,-0.2389,0.0113],[0.0009,-0.8431,-0.6413,-0.0098],[-0.3009,0.6147,-0.8085,0.0111],[0,0,0,1.0]],float)
T_ROS=np.array([[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1.0]],float)
FX,FY=542.822841,542.576870; CX,CY=315.593520,237.756098
DIST=np.array([0.039903,-0.099343,-0.000730,-0.000144,0.0],float)

def _quat_to_R(qx,qy,qz,qw):
    x,y,z,w=qx,qy,qz,qw
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]],float)
```

### caller `scripts/pc_eval_w_trackA_bonn.py:433-461` (references `Stage1Runner`)

```python
                                  observable_z=True)); n_lifted+=1; continue
        lifted.append(_dc(pl,view_id=f"{tag}:stored"))
    pm0_lift=_dc(pm0,view_id=f"{tag}:stored",places=tuple(lifted))
    geoms0=build_channel_geometries(pm0_lift,str(PNG_CACHE/f"{tag}_0.png"),view_fields=pms[0][1].fields)
    stored=StoredObject(tag,(ViewGraph(pm0_lift,geoms0),))
    # Runner: default + causal, strict ego gate AND known-pose override
    results={}
    for causal in (False,True):
        for pose_mode in ("strict","known_pose"):
            # [Build X] pose_mode now WIRED: known_pose opts into the
            # runner's trust_caller_pose bypass (valid R_cam_part/
            # c_cam are passed per frame below); strict keeps the
            # legacy 2D-ego behaviour bit-identical.
            _deform_step_log.clear()
            runner=Stage1Runner([stored],llr_profile=harness_profile(),
                                focal_px=float(0.5*(K[0,0]+K[1,1])),
                                enable_stage2=True,enable_stage3=True,
                                trust_caller_pose=(pose_mode=="known_pose"))
            _vrec=[]
            _orig_vs=runner._verify_staged
            def _rec_vs(cloud,corr,**kw):
                _res=_orig_vs(cloud,corr,**kw)
                _det=None
                try:
                    if _res.pose is not None: _det=float(np.linalg.det(np.asarray(_res.pose.R,float)))
                except Exception: pass
                _vrec.append({"accepted":bool(_res.accepted),"reason":_res.reason,"median_residual_px":_res.median_residual_px,"detR":_det})
                return _res
            runner._verify_staged=_rec_vs
```

### caller `scripts/pc_eval_w_trackB_animals.py:1-21` (references `Stage1Runner`)

```python
"""Track B: SegTrack v2 masked-animal eval (zero-background foreground).

Honesty contract (per mission):
  * Real GT pixel foreground masks passed into fg_mask= (zero background).
  * No camera poses / depth: depths=None, R_cam_part=None, c_cam=None,
    ref_dist=None -- nothing fabricated.
  * Stage1Runner (stage2+stage3) must abstain honestly (unknown / no
    crashes); STRUCTURE v2 and REFRESHED_2D anchors reported.
Outputs one JSON per sequence.
"""
from __future__ import annotations

import argparse, glob, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
```

### caller `scripts/pc_eval_w_trackB_animals.py:100-128` (references `Stage1Runner`)

```python
    print(f"TrackB: {tag} {n} frames {size}, mask={'OFF' if a.no_mask else 'ON'}")

    # Enroll frame 0 (no depth lift: observable_z=False).
    tmp = Path(tempfile.mkdtemp(prefix="bonn_trackB_"))
    pth0 = tmp / f"{tag}_0.png"
    Image.fromarray(imgs[0]).save(pth0)
    view0 = frontend.load_view(str(pth0))
    pm0 = build_place_map(str(pth0), view_id=f"{tag}:0", object_id=tag,
                          descriptor_version="v1", view_input=view0)  # [Part 3] was "v2"
    pm0_stored = pm0
    geoms0 = build_channel_geometries(pm0_stored, str(pth0),
                                      view_fields=view0.fields)
    stored = StoredObject(tag, (ViewGraph(pm0_stored, geoms0),))

    runner = Stage1Runner([stored], llr_profile=harness_profile(),
                          enable_stage2=a.stage2, enable_stage3=a.stage3)
    tracker = LKTracks()
    tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays = [_track_gray(im) for im in imgs]
    pos_hist = [dict(tracker.pos)]
    tracks_by_t = [None] * n
    for tt in range(1, n):
        tracks_by_t[tt] = tracker.step(grays[tt - 1], grays[tt])
        pos_hist.append(dict(tracker.pos))

    per_frame = []
    for t in range(n):
        im = imgs[t]
        if t == 0:
```

### caller `scripts/runner_only.py:5-33` (references `Stage1Runner`)

```python
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import calibration as CAL
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.pipeline import StoredObject
from matching.m70.recognition import ViewGraph
from matching.m70.continuity import build_channel_geometries
from p6ext.runner import Stage1Runner
from dataclasses import replace as _dc
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile

T_m=np.array([[1.0157,0.1828,-0.2389,0.0113],[0.0009,-0.8431,-0.6413,-0.0098],[-0.3009,0.6147,-0.8085,0.0111],[0,0,0,1.0]],float)
T_ROS=np.array([[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1.0]],float)
FX,FY=542.822841,542.576870; CX,CY=315.593520,237.756098
DIST=np.array([0.039903,-0.099343,-0.000730,-0.000144,0.0],float)

def _quat_to_R(qx,qy,qz,qw):
    x,y,z,w=qx,qy,qz,qw
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]],float)
def _nearest(ts,lst): return min(lst,key=lambda r:abs(r[0]-ts))
```

### caller `scripts/runner_only.py:112-140` (references `Stage1Runner`)

```python
    frames,recs,first_wh=load_bonn(a.stride,a.max_frames)
    n=len(frames)
    print(f"TrackA-runner: {n} strided frames stride={a.stride}",flush=True)
    K=np.array([[FX*128.0/first_wh[0],0,CX*128.0/first_wh[0]],[0,FY*128.0/first_wh[0],CY*128.0/first_wh[0]],[0,0,1]],float)
    tag=f"bonn_runner_stride{a.stride}"
    tmp=Path(tempfile.mkdtemp(prefix="bonn_runner_cache"))
    pth=tmp/f"{tag}_0.png"; Image.fromarray(frames[0].astype(np.uint8)).save(pth)
    view0=frontend.load_view(str(pth))
    pm0=build_place_map(str(pth),view_id=f"{tag}:0",object_id=tag,
                        descriptor_version="v1",view_input=view0)  # [Part 3] was "v2"
    geoms0=build_channel_geometries(pm0,str(pth),view_fields=view0.fields)
    stored=StoredObject(tag,(ViewGraph(pm0,geoms0),))
    results={}
    for causal in (False,True):
        runner=Stage1Runner([stored],llr_profile=harness_profile(),
                            focal_px=float(0.5*(K[0,0]+K[1,1])),
                            enable_stage2=True,enable_stage3=True)
        tracker=LKTracks()
        tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
        grays=[_track_gray(f) for f in frames]
        pos_hist=[dict(tracker.pos)]; age_hist=[dict(tracker.age)]
        for tt in range(1,n):
            tracker.step(grays[tt-1],grays[tt])
            pos_hist.append(dict(tracker.pos)); age_hist.append(dict(tracker.age))
        per_frame=[]
        R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
        for t in range(n):
            fr=frames[t]
            if t==0:
```

### caller `scripts/trackb_check.py:12-40` (references `Stage1Runner`)

```python
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import calibration as CAL
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.pipeline import StoredObject
from matching.m70.recognition import ViewGraph
from matching.m70.continuity import build_channel_geometries
from p6ext.runner import Stage1Runner
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile


def load_frames(seq_dir,max_frames=0,stride=1):
    files=sorted(glob.glob(str(seq_dir/"*.*")))
    if stride>1: files=files[::stride]
    if max_frames: files=files[:max_frames]
    imgs=[np.asarray(Image.open(f).convert("RGB"),np.uint8) for f in files]
    return imgs,files

def load_gt_mask(gt_dir,idx,files,size):
    gt_files=sorted(glob.glob(str(gt_dir/"*.*")))
    if not gt_files: return None
    gf=gt_files[min(idx,len(gt_files)-1)]
```

### caller `scripts/trackb_check.py:41-69` (references `Stage1Runner`)

```python
    im=Image.open(gf).convert("L").resize((size[0],size[1]),Image.NEAREST)
    arr=np.asarray(im,np.uint8)
    return arr>0

def run_once(seq_dir,gt_dir,max_frames,stride,stage2,stage3,use_mask,tag):
    imgs,files=load_frames(Path(seq_dir),max_frames,stride)
    n=len(imgs); size=(imgs[0].shape[1],imgs[0].shape[0])
    tmp=Path(tempfile.mkdtemp(prefix=f"trackb_{tag}_"))
    pth0=tmp/f"{tag}_0.png"; Image.fromarray(imgs[0]).save(pth0)
    view0=frontend.load_view(str(pth0))
    pm0=build_place_map(str(pth0),view_id=f"{tag}:0",object_id=tag,
                        descriptor_version="v1",view_input=view0)  # [Part 3] was "v2"
    geoms0=build_channel_geometries(pm0,str(pth0),view_fields=view0.fields)
    stored=StoredObject(tag,(ViewGraph(pm0,geoms0),))
    runner=Stage1Runner([stored],llr_profile=harness_profile(),
                        enable_stage2=stage2,enable_stage3=stage3)
    tracker=LKTracks(); tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays=[_track_gray(im) for im in imgs]
    pos_hist=[dict(tracker.pos)]; age_hist=[dict(tracker.age)]
    for tt in range(1,n):
        tracker.step(grays[tt-1],grays[tt]); pos_hist.append(dict(tracker.pos)); age_hist.append(dict(tracker.age))
    per_frame=[]
    for t in range(n):
        im=imgs[t]
        if t==0:
            prev_xy=cur_xy=np.zeros((0,2)); bg_mask=np.zeros(0,bool); fg_ids=[]; split_mode="init"; ages=[]
        else:
            pos=pos_hist[t]; prev_pos=pos_hist[t-1]
            ids=[i for i in pos.keys() if i in prev_pos]
```

### caller `scripts/trackb_unmasked.py:12-40` (references `Stage1Runner`)

```python
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import calibration as CAL
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.pipeline import StoredObject
from matching.m70.recognition import ViewGraph
from matching.m70.continuity import build_channel_geometries
from p6ext.runner import Stage1Runner
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile


def load_frames(seq_dir,max_frames=0,stride=1):
    files=sorted(glob.glob(str(seq_dir/"*.*")))
    if stride>1: files=files[::stride]
    if max_frames: files=files[:max_frames]
    imgs=[np.asarray(Image.open(f).convert("RGB"),np.uint8) for f in files]
    return imgs,files

def load_gt_mask(gt_dir,idx,files,size):
    gt_files=sorted(glob.glob(str(gt_dir/"*.*")))
    if not gt_files: return None
    gf=gt_files[min(idx,len(gt_files)-1)]
```

### caller `scripts/trackb_unmasked.py:41-69` (references `Stage1Runner`)

```python
    im=Image.open(gf).convert("L").resize((size[0],size[1]),Image.NEAREST)
    arr=np.asarray(im,np.uint8)
    return arr>0

def run_once(seq_dir,gt_dir,max_frames,stride,stage2,stage3,use_mask,tag):
    imgs,files=load_frames(Path(seq_dir),max_frames,stride)
    n=len(imgs); size=(imgs[0].shape[1],imgs[0].shape[0])
    tmp=Path(tempfile.mkdtemp(prefix=f"trackb_{tag}_"))
    pth0=tmp/f"{tag}_0.png"; Image.fromarray(imgs[0]).save(pth0)
    view0=frontend.load_view(str(pth0))
    pm0=build_place_map(str(pth0),view_id=f"{tag}:0",object_id=tag,
                        descriptor_version="v1",view_input=view0)  # [Part 3] was "v2"
    geoms0=build_channel_geometries(pm0,str(pth0),view_fields=view0.fields)
    stored=StoredObject(tag,(ViewGraph(pm0,geoms0),))
    runner=Stage1Runner([stored],llr_profile=harness_profile(),
                        enable_stage2=stage2,enable_stage3=stage3)
    tracker=LKTracks(); tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays=[_track_gray(im) for im in imgs]
    pos_hist=[dict(tracker.pos)]; age_hist=[dict(tracker.age)]
    for tt in range(1,n):
        tracker.step(grays[tt-1],grays[tt]); pos_hist.append(dict(tracker.pos)); age_hist.append(dict(tracker.age))
    per_frame=[]
    for t in range(n):
        im=imgs[t]
        if t==0:
            prev_xy=cur_xy=np.zeros((0,2)); bg_mask=np.zeros(0,bool); fg_ids=[]; split_mode="init"; ages=[]
        else:
            pos=pos_hist[t]; prev_pos=pos_hist[t-1]
            ids=[i for i in pos.keys() if i in prev_pos]
```

## Pin tests (index only — bodies live in tests/)

- `tests/dense_harness.py`: (helpers)
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_r.py`: `test_abstention_observable_z_false`, `test_abstention_ortho_relief_exceeds_sigma`, `test_drop_part_observable_exactly_once`, `test_hinge_split_clean`, `test_part_hull_mask_lowers_structure_drift`, `test_residual_table_dense_vs_coarse`, `test_rigid_orbit_zero_false_splits`
- `tests/test_build_s.py`: `test_affine_scale_none_tilted_plane`, `test_drift_uses_anchor_predicted_residuals`, `test_estimator_recovers_twin_depth_order`, `test_fuse_chained_points_drops_sentinel_and_validates`, `test_global_scale_regions_independent`, `test_keyframe_track_id_snapshot`, `test_partgraph_calibrate_permutation_null`, `test_partgraph_dustbin_4_vs_6`, `test_partgraph_legs_vs_spokes`, `test_partgraph_polarity_abstains_isotropic_top`, `test_planar_twin_proper_and_involution`, `test_ptp_per_axis_ortho_scale`, `test_reference_cov_frozen_baseline_and_z_guard`, `test_reinit_clears_all_stage2_state`, `test_require_frame_rejects_stale_despite_consistency`, `test_reslice_child_prunes_and_fallback`, `test_score_uses_child_place_map`, `test_seam_band_margin_classification`, `test_stage3_non_stacking_and_abstention`, `test_stage3_top_unambiguous_only`, `test_verify_staged_recovers_proper_pose`, `test_verify_staged_twin_branch_never_mirror`
- `tests/test_build_t.py`: `test_lk_fb_filter_keeps_tracks_despite_patch_ssd`, `test_repeated_rejection_triggers_reinit`, `test_split_bg_moving_consensus_fallback`, `test_split_bg_static_consensus_preferred`, `test_stage3_scores_never_stack_into_evidence`, `test_track_gray_gain_invariance`, `test_verified_pose_det_positive`, `test_zero_crash_all_abstained_frames`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_v.py`: `test_articulated_hinge_stage3_end_to_end`, `test_causal_pair_selection`, `test_child_live_pose_and_per_part_parallax`, `test_deformgraph_metric_units_pairing`, `test_depth_order_dropped_past_80deg_nonplanar`, `test_enroll_stores_per_pin_covariance`, `test_epipolar_band_scale`, `test_grandchild_routing`, `test_meas_depth_uses_head_pid_vintage`, `test_mixed_baseline_pins_stay_rigid`, `test_perspective_relief_outlier_safe`, `test_phaseb_obs_lock_1to1`, `test_reslice_observable_places_nonempty`, `test_rotation_validation`, `test_score_never_stale_child_map`, `test_stage3_world_frame_unification`, `test_staged_accept_capped_with_outlier_pin`, `test_stale_map_guard_abstains`, `test_synth_map_b_centroid_unbiased`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_build_y.py`: `test_build_inputs_weak_perspective_feed`, `test_drift_abstention_honoured_in_assemble`
- `tests/test_closed_loop_z3.py`: `test_ablate_top_down_ego_only`, `test_internal_video_depth_build`, `test_ref2d_grace_hysteresis`, `test_split_2d_registers_parts_and_stage3`, `test_top_down_decay_within_3_frames`, `test_top_down_suppression_restores_ego`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l13_amodal_metadata_only_and_gates`, `test_l13_flank_grade_dim0_is_luminance`, `test_l13_flank_tip_dim0_is_luminance_arithmetic_mean`, `test_l13_flank_tip_incoherent_values_do_not_abstain`, `test_l13_flank_tip_skipped_tip_member_keeps_all`, `test_l13_flank_tip_steps_back_one_member`, `test_l13_flat_flank_abstains_never_grade_one`, `test_l13_tangent_mismatch_rejects`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_new_cues.py`: `test_build_2d`, `test_common_fate_pause_holds`, `test_ego_gate_unblocks_parallax_map_build`, `test_ego_regimes`, `test_form_cues_segregated`, `test_fusion_conflict_and_ablation`, `test_looming`, `test_occlusion_and_accretion`, `test_ordinal_pairs_populated_and_ablated`, `test_parallax_order_and_yaw_ambiguity`, `test_ref2d_refresh_on_overlap_drop`, `test_rigidity_2d`, `test_track_mask_and_split`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_phaseB_figure.py`: `test_b3_fallback_excludes_neutral_abstain`, `test_disputed_head_admitted_by_enclosure_witness`, `test_disputed_witness_border_abstain_is_neutral`, `test_enclosure_abstains_at_frame_borders`, `test_fb_consistency_abstains_motion`, `test_motion_valid_mask_distinguishes_abstain`, `test_periodic_suppression_synthetic_and_default_off`, `test_phaseD_white_skip_and_stats_flush`, `test_phaseD_xray_harness_titles_axes_white`, `test_thin_ridge_assign_no_isotropic_widening`, `test_wall_blocks_disputed_head`, `test_xray_figure_panel_renders_runner_region`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_z4_flags.py`: `test_cf_smoothing_pulls_isolated_mover`, `test_local_ordinal_locality_gate`, `test_motion_gate_off_is_legacy_passthrough`, `test_motion_gate_region_and_disjoint_rejection`, `test_ref2d_population_admits_new_tracks_without_refresh`, `test_ref2d_population_retires_stale_tracks`, `test_robust_fg_keep_dominant_cluster`, `test_robust_fg_keep_small_or_connected`, `test_z4_flags_default_off`, `test_z4_flags_opt_in`
- `tests/test_z5_fixes.py`: `test_amodal_swallowed_legacy_fires_additive`, `test_bilateral_typed_suppresses_part_offset`, `test_colour_local_threshold_emits_steps`, `test_colour_local_threshold_uniform_view_stays_silent`, `test_colour_step_mode_validated`, `test_containment_typed_suppresses_part_offset`, `test_coverage_fill_reaches_low_texture_region`, `test_mem_coast_holds_when_memory_matches`, `test_mem_coast_relaxes_on_false_lock`, `test_mem_occlusion_relaxes_and_empty_abstains`, `test_mem_off_and_no_ref_abstain`, `test_mem_proposal_rejected_on_false_lock`, `test_mem_small_object_synthetic`, `test_structure_selection_reserves_typed_kinds`, `test_support_radius_pin_honored_and_validated`, `test_z5_flag_removed`
- `tests/test_z6_attention.py`: `test_common_fate_border_outlier_cluster_split`, `test_config_carries_all_thresholds`, `test_false_lock_rejection_margin_and_antipoison`, `test_noncat_synthetic_object`, `test_occlusion_and_departure_honest`, `test_pause_hold_multicue_with_one_cue_abstention`, `test_pose_keyframe_admitted_then_holds`, `test_runner_memory_expansion_widens_seed_region`, `test_single_cue_corruption_cannot_flip_decision`
- `tests/test_z7b_figure.py`: `test_abstain_band_borderline_and_default_off`, `test_activity_col_isoluminant_centreline`, `test_brown_on_blue_silhouette_typed_at_centreline`, `test_figure_unites_moving_head_still_torso`, `test_flat_empty_honest_abstention_and_typed_errors`, `test_flat_field_all_none_and_motion_abstains`, `test_greyscale_figure_seals_step`, `test_interior_stripe_filled_in_f_preserved_in_b`, `test_parallax_seals_and_abstains_honestly`, `test_place_capture_and_bbox`, `test_same_colour_different_texture_separates`, `test_shadow_centreline_is_luminance_only`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z7h_fixes.py`: `test_build_figure_precomputed_enclosure_bit_parity`, `test_colour_prototype_requires_two_valid_rows`, `test_runner_enclosure_exactly_once`, `test_screened_poisson_probe_table`, `test_temporal_validation_empty_clears_prob_and_ownership`
- `tests/test_z8a1_fixes.py`: `test_z8a1_1_gyro_witness_recovers_correct_edges`, `test_z8a1_1_parallel_flow_abstains_without_gyro_witness`, `test_z8a1_1_translate_plus_yaw_centred_near_never_inverts`, `test_z8a1_2_common_fate_not_gated_on_drift_valid`, `test_z8a1_3_place_matching_uses_cur_xy`, `test_z8a1_4_visibility_nan_clamps_zero_and_stays_finite`, `test_z8a1_4_visibility_never_reduces_positive_llr`, `test_z8a1_6_border_app_absent_without_modes`, `test_z8a1_6_border_app_abstains_subject_fills_frame`, `test_z8a1_6_border_app_applies_at_plurality_share`, `test_z8a1_6_border_app_fallback_keeps_all_matching_subject`, `test_z8a1_6_border_app_rejects_dominant_border_seeds`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8b_phase2a.py`: `test_l2b_moving_disk_sealed_same_appearance`, `test_l2b_moving_tail_same_fur_not_sliced`, `test_l4_cast_shadow_allowance_crosses_when_lstd_ablated`, `test_l4_neutral_and_material_steps_stay_sealed`, `test_l4_smooth_ramp_walks_with_widened_drift`, `test_l5a_ramp_and_step_own_side_not_vetoed`, `test_l6a_ridge_flag_augments_without_flooding`, `test_l8_stays_unwired_after_flood_measurement`, `test_raw_specialist_maps_unmodified_by_build_figure`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint1.py`: `test_f11_abstained_colour_rows_do_not_inflate_richness`, `test_f11_all_abstained_colour_term_zero`, `test_f14_cf_weights_keyed_by_track_id_bounded`, `test_f1_collision_nearest_wins_loser_unassigned`, `test_f1_far_tracks_never_claim_cat_places`, `test_f2_no_live_ids_legacy_update_only`, `test_f2_prune_floored_at_place_min`, `test_f2_replenished_added_dead_pruned`, `test_f4_hold_still_expands`, `test_f4_veto_relax_abstain_never_expand`, `test_f7_2d_only_valid_map_is_liveness`, `test_f7_reinit_clears_session_state`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
- `tests/test_z95_checkpoint4.py`: `test_f15_winsorize_bounds_gross_outliers`, `test_f15_winsorize_preserves_hinge_power`, `test_founding_cohort_restriction`, `test_stage2_enroll_records_epoch`, `test_stage2_test_part_uses_founding_cohort_and_sigma_floor`
- `tests/test_z95_phaseA_cohort.py`: `test_founding_cohort_fold_cap`, `test_founding_cohort_numeric_epoch_order`, `test_full_coverage_cohort_not_extended`, `test_one_sided_founding_cohort_expands_for_coverage`
- `tests/test_z95_phaseA_sigma.py`: `test_reference_cov_uses_frozen_floor_not_live_sigma`, `test_sigma_floor_constant_value`
- `tests/test_z95_phaseA_widths.py`: `test_boundary17_legacy_weighting_unchanged`, `test_boundary58_flat_noise_jitter_suppressed`, `test_boundary58_structured_stays_rich`, `test_colour_pair_valid_v1_width_passes_all`, `test_colour_pair_valid_v2_stub_still_filters`, `test_colour_stripped_and_prototype_v1_identity`
- `tests/test_z9_phase3.py`: `test_fg_mask_from_box_clips_and_half_open`, `test_gate_caller_mask_gates_and_arms_seed`, `test_gate_caller_mask_gates_even_without_motion_flag`, `test_gate_no_mask_flag_off_legacy`, `test_prompted_box_converts_at_enrollment`, `test_prompted_mask_gates_build_and_freezes_inside_mask`, `test_unprompted_freeze_waits_for_fg_witness`
