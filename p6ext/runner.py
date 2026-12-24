"""Build Q Stage 1: opt-in sequential runner wiring p6ext to the live
M70 contracts (L0 ego guard, L1 tracked-frame placemap, L2 Phase A/B
tracking, L4<->L5 glue via adapters + KeyframeController + Evidence).

OPT-IN ONLY: nothing in live code imports this module and every live
default is unchanged.  Deliberately NOT wired yet (Stage 2/3):
``p6ext.rigidity``, ``p6ext.partgraph``, ``p6ext.stage0b``.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import query_weighting as QW
from matching.m70.continuity import build_channel_geometries
from matching.m70.contracts import CHANNELS, PlaceMap
from matching.m70.correspondence import NoCorrespondence, _unified_channel_sum, match_pair
from matching.m70.placemap import build_place_map
from matching.m70.verify3d import cloud_depth_order_edges, flipped_pose, verify_cloud
from perception.local_difference import DenseField

from .accumulate import Evidence
from .adapters import require_frame, verify_anchor
from .deform import DeformGraph, fit_similarity_2d
from .ego import estimate_ego
from .keyframe import AnchorResult, KeyframeController, PartObs, Ports, Status
from .projectors import Ortho, Pinhole, fit_pose
from .rigidity import (Persist, reference_cov, rigidity_test, seam_test,
                       perspective_relief_px)


# --------------------------------------------------------------- track map
class TrackIDMap:
    """Persistent ``track_id <-> place_id`` for one sequence.

    Live `Place.place_id` is re-minted per rebuild
    (`placemap.py:1221`), so cross-frame identity lives HERE, assigned
    by correspondence propagation (`inherit`), never on the frozen
    PlaceMap.  Place ids embed their view_id, so they are unique
    across frames of one runner; a place with no predecessor mints a
    fresh track id, and a track whose place vanishes simply stops
    being observed (the controller's Lifecycle ages it out).
    """

    def __init__(self) -> None:
        self._by_pid: Dict[str, str] = {}
        self._by_track: Dict[str, str] = {}
        self._n = 0

    def _mint(self) -> str:
        self._n += 1
        return "t%05d" % self._n

    def bind(self, track_id: str, place_id: str) -> str:
        prev = self._by_track.get(track_id)
        if prev is not None and prev != place_id:
            self._by_pid.pop(prev, None)
        self._by_track[track_id] = place_id
        self._by_pid[place_id] = track_id
        return track_id

    def register(self, place_id: str) -> str:
        got = self._by_pid.get(place_id)
        return got if got is not None else self.bind(self._mint(), place_id)

    def inherit(self, pairs: Sequence[Tuple[str, str]]) -> None:
        """Propagate track ids across a correspondence.

        ``pairs`` are (prev_place_id, new_place_id) from one
        `match_pair` alignment (prev map first).  Only pairs whose
        prev place already carries a track id inherit it.
        """
        for prev_pid, new_pid in pairs:
            tid = self._by_pid.get(prev_pid)
            if tid is not None:
                self.bind(tid, new_pid)

    def track_of(self, place_id: str) -> Optional[str]:
        return self._by_pid.get(place_id)

    def place_of(self, track_id: str) -> Optional[str]:
        return self._by_track.get(track_id)

    def reset(self) -> None:
        self._by_pid.clear()
        self._by_track.clear()
        self._n = 0


# ------------------------------------------- tracked-frame placemap (L1)
def tracked_view_input(prev_graph: Any, image: np.ndarray,
                       positions: Mapping[Any, Sequence[float]]
                       ) -> frontend.ViewInput:
    """Zero-Gabor tracked snapshot: previous graph, moved anchors.

    The dense field is EMPTY (no Gabor bank is built); readouts are
    re-pooled from ``image`` at the moved anchor positions by
    `build_place_map`.  ``positions`` maps graph node id -> (x, y) in
    the new frame; nodes absent from the map keep their old anchor
    (the caller controls the tracked population).
    """
    graph = copy.deepcopy(prev_graph)
    anchors = getattr(graph.subgraph, "anchor_of_node", None)
    if anchors is not None:
        for nid, xy in positions.items():
            if nid in anchors:
                anchors[nid] = (float(xy[0]), float(xy[1]))
    node_positions = getattr(graph, "node_positions", None)
    if node_positions:
        for nid, xy in positions.items():
            if nid in node_positions:
                node_positions[nid] = (float(xy[0]), float(xy[1]))
    empty_dense = DenseField(nodes=(), maps={}, stats={})
    return frontend.ViewInput(
        frontend.ViewFields(np.asarray(image), empty_dense), graph)


def _geoms_reusable(prev_geoms: Optional[Mapping[str, Any]],
                    pm: PlaceMap) -> bool:
    """Reuse iff every channel exists, view matches, IDs identical.

    `match_pair` looks geom edges up by place_id string, so mismatched
    IDs would silently assert nothing — the guard must be exact.
    """
    if not prev_geoms:
        return False
    for ch in CHANNELS:
        g = prev_geoms.get(ch)
        if g is None or g.view_id != pm.view_id:
            return False
        if tuple(g.place_ids) != tuple(pm.place_ids):
            return False
    return True


def build_tracked_map(prev_graph: Any, image: np.ndarray,
                      positions: Mapping[Any, Sequence[float]], *,
                      view_id: str, object_id: str,
                      descriptor_version: str = "v2",
                      fg_mask: Optional[np.ndarray] = None,
                      prev_geoms: Optional[Mapping[str, Any]] = None
                      ) -> Tuple[Optional[PlaceMap], Optional[Dict[str, Any]], bool]:
    """Tracked L1 refresh. Returns (pm, geoms, geoms_reused).

    On the insufficient-candidates `ValueError` from
    `build_place_map` (zero-Gabor population too small) returns
    ``(None, prev_geoms, False)`` — an honest abstention the caller
    must fall back from (e.g. a full `build_place_map`/`load_view`),
    never a fabricated map.
    """
    view_input = tracked_view_input(prev_graph, image, positions)
    try:
        pm = build_place_map(
            "unused", view_id=view_id, object_id=object_id,
            descriptor_version=descriptor_version,
            view_input=view_input, fg_mask=fg_mask)
    except ValueError:
        return None, (dict(prev_geoms) if prev_geoms else None), False
    if _geoms_reusable(prev_geoms, pm):
        return pm, dict(prev_geoms), True
    geoms = build_channel_geometries(pm, "unused",
                                     view_fields=view_input.fields)
    return pm, geoms, False


# ------------------------------------------------------------------ runner
class Stage1Runner:
    """Sequential Stage-1 driver for ONE tracked part.

    Wiring (all opt-in):
      * L0: `ego.estimate_ego` on background tracks; "unobservable"
        frames submit an empty observation (liveness handles it).
      * L2: Phase A `fit_similarity_2d` residuals pre-parallax;
        Phase B `DeformGraph` once observable depth exists
        (`Place.observable_z` / `dorsal.Depth.observable` via
        `require_frame`).  No depth -> no 3D claim, ever.
      * L1: tracked-frame placemap (zero-Gabor, geom reuse guarded,
        optional fg_mask) via `build_tracked_map`.
      * L4<->L5: `adapters.verify_anchor` + `Evidence` +
        `KeyframeController`; the scorer applies model_prior and
        condition_confidence EXACTLY ONCE (pass-1 `match_pair` +
        one `_unified_channel_sum`, the pipeline.py:512 template).
        Anchor-time correspondences come from the SAME pass-1 cache
        (per-frame, keyed by map identity) — no stale pairs.
    """

    def __init__(self, stored_objects: Sequence[Any], *,
                 llr_profile: Any = None, sigma_px: float = 1.0,
                 patch_radius: float = 0.1, min_parallax_deg: float = 2.0,
                 accept_median_px: float = 2.0,
                 min_correspondences: int = 4,
                 focal_px: Optional[float] = None,
                 enable_stage2: bool = False,
                 stage2_baseline: float = 1.0,
                 keyframe_buffer: int = 8) -> None:
        #: [Build R] calibrated focal length (px at working width).
        #: When supplied, parallax is the CUMULATIVE ego angle since
        #: the last ACCEPTED anchor, atan2(cum_px, f) -- per-frame
        #: motion at 1-3deg/frame never clears a 2deg gate on its
        #: own, which starved L4/L5 in dense sequences (Part A bug).
        #: Without it the legacy per-frame atan2(|t|, med_z) stands.
        self.focal_px = (float(focal_px) if focal_px else None)
        self._par_px = 0.0
        #: [Build R Stage 2] opt-in articulated-rigidity wiring.
        #: Default OFF: Stage-1 behaviour above is bit-identical.
        self.enable_stage2 = bool(enable_stage2)
        self.stage2_baseline = float(stage2_baseline)
        self._parts: Dict[str, Dict[str, Any]] = {}
        self._track_part: Dict[str, str] = {}
        self._keyframes: deque = deque(maxlen=int(keyframe_buffer))
        self._frame_fg_mask: Optional[np.ndarray] = None
        self.split_log: List[Dict[str, Any]] = []
        self.stage2_log: List[Dict[str, Any]] = []
        self.child_keyframes: Dict[str, List[Dict[str, Any]]] = {}
        self._split_children: Dict[str, List[str]] = {}
        #: dual-rate instrumentation (observation only, no behaviour):
        #: reason + anchor-status counts for dense-sequence reports.
        self.counters: Dict[str, Dict[str, int]] = {"reasons": {},
                                                    "anchor_status": {}}
        self.stored = list(stored_objects)
        self.profile = llr_profile
        self.accept_median_px = float(accept_median_px)
        self.min_correspondences = int(min_correspondences)
        self.tracks = TrackIDMap()
        self.evidence = Evidence(self._score)
        ports = Ports(anchor=self._anchor_port,
                      accumulate=self.evidence,
                      reinit=self._reinit)
        self.controller = KeyframeController(
            ports, sigma_px=sigma_px, patch_radius=patch_radius,
            min_parallax=math.radians(min_parallax_deg))
        # per-frame state (set by step_frame before controller.step)
        self._pm: Optional[PlaceMap] = None
        self._geoms: Optional[Dict[str, Any]] = None
        self._depths: List[Any] = []
        self._prev_graph: Any = None
        self._image: Optional[np.ndarray] = None
        self._positions2d: Dict[Any, Tuple[float, float]] = {}
        self._deform: Optional[DeformGraph] = None
        self._ego_state: str = "unobservable"
        self._staged_scale: Optional[float] = None
        self._staged_accept: Optional[float] = None
        self._pass1_cache: Dict[Tuple[int, str], Any] = {}
        self.reinit_reasons: List[str] = []
        self.frame_log: List[Dict[str, Any]] = []

    # ------------------------------------------------ pass-1 cache (shared)
    def _pass1(self, view: Any) -> Optional[Dict[str, Any]]:
        """One pass-1 `match_pair` per (current map, stored view).

        Cached per frame by map identity so the anchor port and the
        scorer share exactly one correspondence computation.
        """
        if self._pm is None:
            return None
        key = (id(self._pm), view.places.view_id)
        if key in self._pass1_cache:
            return self._pass1_cache[key]
        try:
            res = match_pair(self._pm, view.places, geoms_a=self._geoms,
                             geoms_b=view.channels, unified_fusion=False)
        except NoCorrespondence:
            res = None
        self._pass1_cache[key] = res
        return res

    # ---------------------------------------------------------- L5 scorer
    def _score(self, part_id: str, info: Mapping[str, float]
               ) -> Dict[str, Optional[float]]:
        """{object_id: unified LLR} for the tracked part this call.

        Exactly-once contract (pipeline.py:440-512 template): ONE
        pass-1 `match_pair` per stored view (unified_fusion=False,
        legacy combined discarded), ONE `condition_confidence` from
        the cohort, then `_unified_channel_sum` once per object with
        (model_prior=obj.channel_weights, condition_confidence).
        No profile -> abstain ({}), never a fabricated LLR.
        """
        if self.profile is None or self._pm is None:
            return {}
        rel = QW.query_self_weights(self._pm, self._geoms).reliability
        curves = getattr(self.profile, "channels", {}) or {}
        combo = getattr(self.profile, "combo_weights", {}) or {}
        pass1 = []
        cohort_rows = []
        for obj in self.stored:
            for view in obj.views:
                res = self._pass1(view)
                pass1.append((obj, res))
                if res is None:
                    cohort_rows.append({})
                    continue
                sc = res.get("scores") or {}
                bc = sc.get("by_channel") or {}
                cohort_rows.append({
                    ch: (float(self.profile.channel_llr(ch, float(bc[ch])))
                         if bc.get(ch) is not None else None)
                    for ch in sc.get("fuse_channels", ())})
        conf = QW.condition_confidence(dict(rel), cohort_llrs=cohort_rows)
        out: Dict[str, Optional[float]] = {}
        for obj, res in pass1:
            if res is None:
                continue
            sc = res.get("scores") or {}
            if "by_channel" not in sc:
                continue
            s = _unified_channel_sum(sc["by_channel"],
                                     sc.get("fuse_channels", ()),
                                     curves, combo,
                                     getattr(obj, "channel_weights", None),
                                     conf)
            oid = obj.object_id
            out[oid] = s if oid not in out else max(out[oid], s)
        return out

    # ------------------------------------------------------- L4 anchor port
    def _verify_staged(self, cloud, corr, **kw):
        if self._staged_scale is not None:
            kw.setdefault("scale", self._staged_scale)
        if getattr(self, "_staged_accept", None) is not None:
            kw["accept_median_px"] = self._staged_accept
        r = verify_cloud(cloud, corr, **kw)
        # [Build R fix] twin correction: on near-planar clouds the
        # estimator's depth-order disambiguation only considers twins
        # within 5% Huber cost of the primary (verify3d.py), so noisy
        # correspondences can return the flipped twin and verify then
        # rejects via depth_order_inverted even though xy projections
        # (residuals/visibility) are IDENTICAL for the twin.  When
        # depth inversion is the ONLY failing gate and flipped
        # agreement strictly dominates, accept the flipped pose.
        # All other verify gates are re-checked against the staged
        # values before correcting -- genuine inversions (median or
        # visibility also failing) stay rejected.
        if (not r.accepted and r.reason == "depth_order_inverted"
                and r.pose is not None
                and r.flipped_depth_order[0] > r.depth_order[0]
                and r.median_residual_px is not None
                and r.median_residual_px <= float(kw.get(
                    "accept_median_px", self.accept_median_px))
                and r.n_visible_matched >= int(kw.get(
                    "min_correspondences", self.min_correspondences))
                and r.n_visible > 0
                and r.n_visible_matched / max(1, r.n_visible) >= float(
                    kw.get("min_visible_fraction", 0.5))):
            from dataclasses import replace as _dc_replace
            r = _dc_replace(r, accepted=True, pose=flipped_pose(r.pose),
                            depth_order=r.flipped_depth_order,
                            flipped_depth_order=r.depth_order,
                            reason="ok_twin_corrected")
        return r

    def _anchor_port(self, obs: PartObs, reasons: Sequence[str],
                     allow_3d: bool) -> AnchorResult:
        anchor = verify_anchor(
            self._verify_staged, self._build_inputs, self._refresh_2d,
            min_correspondences=self.min_correspondences,
            query_pm=self._pm, accept_median_px=self.accept_median_px)
        for r in reasons:
            self.counters["reasons"][str(r)] = \
                self.counters["reasons"].get(str(r), 0) + 1
        res = anchor(obs, list(reasons), bool(allow_3d))
        self.counters["anchor_status"][res.status.name] = \
            self.counters["anchor_status"].get(res.status.name, 0) + 1
        if res.status is Status.ACCEPTED:
            self._par_px = 0.0   # parallax now measured from this anchor
            if self.enable_stage2:
                self._retain_keyframe()
        return res

    def _build_inputs(self, obs: PartObs, reasons: Sequence[str],
                      allow_3d: bool):
        """(cloud, correspondences, depth_order_edges, inlier_ids) or None.

        Frame discipline: caller-supplied depths MUST belong to the
        current view (`require_frame`); a mismatch aborts the 3D
        attempt (None -> adapter abstains/refreshes) instead of
        mixing frames.  The cloud is the best-aligned stored view's
        observable-depth places (canonical = that view's frame);
        correspondences come from the same-frame pass-1 cache.
        """
        if self._pm is None:
            return None
        if self._depths:
            try:
                require_frame(self._depths,
                              self._depths[0].frame_view_id)
            except ValueError:
                return None
        best = None  # (n_pairs, view, pairs)
        for obj in self.stored:
            for view in obj.views:
                res = self._pass1(view)
                if res is None:
                    continue
                pairs = list(res["alignment"].pairs)
                if best is None or len(pairs) > len(best[2]):
                    best = (len(pairs), view, pairs)
        if best is None:
            return None
        _n, view, pairs = best
        cloud: Dict[str, Tuple[float, float, float]] = {}
        if self.focal_px:
            # [Build R fix] canonical cloud must be ONE consistent
            # metric frame: unproject stored anchors with their z.
            # (x_px, y_px, z_world) mixes scales ~f/Z apart and the
            # ortho fit then rejects every true correspondence.
            cx0, cy0 = float(view.places.centroid[0]), float(view.places.centroid[1])
            for p in view.places.places:
                if p.observable_z:
                    z = float(p.z)
                    cloud[p.place_id] = ((float(p.anchor[0]) - cx0) / self.focal_px * z,
                                         (float(p.anchor[1]) - cy0) / self.focal_px * z,
                                         z)
            # fixed POSITIVE scale f/Zbar: with scale=None the affine
            # estimator admits a negative-scale twin whose xy matches
            # but whose depth order inverts (false
            # depth_order_inverted rejections on true anchors).
            _zbar = float(np.mean([v[2] for v in cloud.values()]))
            self._staged_scale = float(self.focal_px) / _zbar \
                if _zbar > 0 else None
        else:
            for p in view.places.places:
                if p.observable_z:
                    cloud[p.place_id] = (float(p.anchor[0]), float(p.anchor[1]),
                                         float(p.z))
            # fixed-scale contract: caller passes the extent ratio
            self._staged_scale = float(self._pm.extent) / float(view.places.extent)
        if len(cloud) < self.min_correspondences:
            return None
        cur_ids = set(self._pm.place_ids)
        corr = {stored: cur for cur, stored in pairs
                if stored in cloud and cur in cur_ids}
        if len(corr) < self.min_correspondences:
            return None
        ids = sorted(cloud)
        pts = np.asarray([cloud[k] for k in ids], dtype=float)
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(d2, np.inf)
        nn = np.argmin(d2, axis=1)
        pin_pairs = [(ids[i], ids[int(nn[i])]) for i in range(len(ids))]
        edges = cloud_depth_order_edges(cloud, pin_pairs)
        paired = [pid for pid in cloud if pid in corr]  # verify_cloud order
        # [Build R] relief-scaled acceptance: the ortho model error on a
        # near deep-relief cloud is ~0.5-0.75 x perspective relief (px);
        # a flat 2px gate rejects every true anchor there.  The user
        # accept_median_px stays the FLOOR; gross mismatches still fail
        # (median >> relief-scaled gate, frac/depth-order gates intact).
        _obs_places = [pp for pp in view.places.places if pp.observable_z]
        _relief = perspective_relief_px(
            np.array([pp.anchor for pp in _obs_places], dtype=float),
            np.array(view.places.centroid, dtype=float),
            np.array([pp.z for pp in _obs_places], dtype=float),
            float(np.mean([pp.z for pp in _obs_places])))
        self._staged_accept = float(max(self.accept_median_px,
                                        0.75 * _relief))
        thresh = self._staged_accept
        tracks = self.tracks

        def inlier_ids(result: Any) -> Tuple[str, ...]:
            tids = []
            for pid, resid in zip(paired, result.residuals_px):
                if float(resid) <= thresh:
                    got = tracks.track_of(corr[pid])
                    if got is not None:
                        tids.append(got)
            return tuple(tids)

        return cloud, corr, edges, inlier_ids

    def _refresh_2d(self, obs: PartObs) -> bool:
        """Tracked zero-Gabor rebuild; True iff a fresh map was built."""
        if self._prev_graph is None or self._image is None:
            return False
        if not self._positions2d or self._pm is None:
            return False
        pm, geoms, _reused = build_tracked_map(
            self._prev_graph, self._image, self._positions2d,
            view_id=self._pm.view_id, object_id=self._pm.object_id,
            prev_geoms=self._geoms)
        if pm is None:
            return False
        self._pm, self._geoms = pm, geoms
        return True

    def _reinit(self, reason: str) -> None:
        self.evidence.reset()
        self.tracks.reset()
        self._deform = None
        self._par_px = 0.0
        self._pass1_cache.clear()
        self.reinit_reasons.append(str(reason))

    # ------------------------------------------------------------- one frame
    def step_frame(self, *, image: np.ndarray,
                   prev_xy: np.ndarray, cur_xy: np.ndarray,
                   bg_mask: np.ndarray,
                   tracked_ids: Sequence[Any],
                   view_id: str, object_id: str,
                   depths: Optional[Sequence[Any]] = None,
                   prev_graph: Any = None,
                   fg_mask: Optional[np.ndarray] = None,
                   R_cam_part: Optional[np.ndarray] = None,
                   c_cam: Optional[np.ndarray] = None,
                   ref_dist: Optional[float] = None,
                   part_id: str = "part") -> Optional[str]:
        """Advance one frame; returns the controller liveness reason.

        ``prev_xy``/``cur_xy`` are aligned 2D tracks (background +
        foreground); ``bg_mask`` marks camera-motion witnesses;
        ``tracked_ids`` labels the foreground tracks (graph node ids
        for the tracked rebuild).  Depths, when supplied, must be
        stamped with THIS frame's ``view_id`` (see `require_frame`).
        """
        self._image = np.asarray(image)
        self._frame_fg_mask = (None if fg_mask is None
                               else np.asarray(fg_mask, dtype=bool).copy())
        self._cur_part_id = part_id
        self._prev_R = getattr(self, "_cur_R", None)
        self._prev_t = getattr(self, "_cur_t", None)
        self._cur_R = (None if R_cam_part is None
                       else np.array(R_cam_part, float).copy())
        self._cur_t = (None if c_cam is None
                       else np.array(c_cam, float).copy())
        self._cur_ref_dist = ref_dist
        if prev_graph is not None:
            self._prev_graph = prev_graph
        prev_xy = np.asarray(prev_xy, dtype=float).reshape(-1, 2)
        cur_xy = np.asarray(cur_xy, dtype=float).reshape(-1, 2)
        bg_mask = np.asarray(bg_mask, dtype=bool).reshape(-1)
        wh = (int(self._image.shape[1]), int(self._image.shape[0]))
        state, ego_T = estimate_ego(prev_xy, cur_xy, bg_mask, wh)
        self._ego_state = state
        if ego_T is not None:
            self._par_px += float(np.linalg.norm(np.asarray(ego_T[2], float)))
        self._depths = list(depths or [])
        self._pass1_cache.clear()
        self._staged_scale = None
        self._staged_accept = None

        fg_idx = np.flatnonzero(~bg_mask)
        if self.enable_stage2:
            self._cur_positions = {str(n): tuple(cur_xy[i])
                                   for n, i in zip(tracked_ids, fg_idx)}
        z_by_place: Dict[str, float] = {}
        if self._depths and self._pm is not None:
            try:
                for d in require_frame(self._depths, self._pm.view_id):
                    z_by_place[d.place_id] = float(d.z)
            except ValueError:
                z_by_place = {}  # mismatch: no 3D claim this frame
        self._head_z_by_tid: Dict[str, float] = {}
        self._head_pid_by_tid: Dict[str, str] = {}
        if z_by_place and self._pm is not None:
            # [Build R fix] prev-epoch depths keyed by PERSISTENT track
            # id (lookup only).  Consumers below must use track ids,
            # never raw place_id membership: place ids are re-minted
            # per rebuild, so current-pid vs prev-keyed dict lookups
            # silently miss (empty canon -> controller blind) whenever
            # view ids are unique per frame.
            for _pl in self._pm.places:
                if _pl.place_id in z_by_place:
                    _tid0 = self.tracks.track_of(_pl.place_id)
                    if _tid0 is not None:
                        self._head_z_by_tid[_tid0] = float(
                            z_by_place[_pl.place_id])
                        self._head_pid_by_tid[_tid0] = _pl.place_id
        if self.enable_stage2 and z_by_place and self._pm is not None:
            # [Build R fix] canonical enrollment HERE, while self._pm is
            # still the map the depths belong to: (anchor, z) pairs are
            # same-epoch consistent.  Enrolling later from the rebuilt
            # map mixes vintages (place ids are re-minted per rebuild;
            # id index != node identity) and pollutes the reference
            # cloud with wrong-node depths.
            for _pl in self._pm.places:
                if _pl.place_id in z_by_place:
                    _tid = self.tracks.register(_pl.place_id)
                    self._head_z_by_tid[_tid] = float(
                        z_by_place[_pl.place_id])
                    self._head_pid_by_tid[_tid] = _pl.place_id
                    self._stage2_enroll(
                        _tid, _pl, float(z_by_place[_pl.place_id]), view_id)

        # ---- L2 Phase A (always on foreground tracks)
        pred_xy = cur_xy.copy()
        sim = None
        if len(fg_idx) >= 2:
            sim = fit_similarity_2d(prev_xy[fg_idx], cur_xy[fg_idx])
            if sim is not None:
                s, R2, t2 = sim
                pred_xy[fg_idx] = s * prev_xy[fg_idx] @ R2.T + t2

        # ---- L2 Phase B (observable depth only): deform-graph residuals
        # [Build R fix] keyed by PERSISTENT track id, never place_id:
        # place_ids churn every rebuild, so a place_id-keyed graph
        # silently obs-serves stale/wrong nodes (residual spikes).
        deform_pred: Dict[str, np.ndarray] = {}
        if z_by_place and self._pm is not None:
            rest: Dict[str, np.ndarray] = {}
            for p in self._pm.places:
                if p.place_id in z_by_place:
                    rest[self.tracks.register(p.place_id)] = np.array(
                        [p.anchor[0], p.anchor[1],
                         z_by_place[p.place_id]], dtype=float)
            if len(rest) >= 4:
                if self._deform is None or set(self._deform.rest) != set(rest):
                    dg = DeformGraph(Ortho(1.0),
                                     sigma_px=self.controller.sigma)
                    try:
                        dg.build(rest)
                        self._deform = dg
                    except ValueError:
                        self._deform = None
                if self._deform is not None:
                    obs_uv: Dict[str, Tuple[np.ndarray, float]] = {}
                    for tid3, xyz in rest.items():
                        # observed uv: foreground track nearest the anchor
                        a = xyz[:2]
                        d = np.linalg.norm(cur_xy[fg_idx] - a, axis=1) \
                            if len(fg_idx) else np.array([])
                        if len(d) and float(d.min()) < 0.5 * float(self._pm.support_radius):
                            obs_uv[tid3] = (cur_xy[fg_idx[int(np.argmin(d))]], 1.0)
                    if obs_uv:
                        self._deform.step(obs_uv)
                        for tid3, xyz in self._deform.positions().items():
                            deform_pred[tid3] = xyz[:2]

        # [Build R] Phase B refinement engages only when Phase A is
        # actually failing (median fg residual > 2 sigma): on dense
        # near-rigid steps the coarse deform graph (node spacing +
        # nearest-row obs assignment) ADDS ~3px error vs the ~0.1px
        # similarity fit.  Rigid tracks keep the Phase A prediction.
        _phaseA_med = None
        if len(fg_idx):
            _phaseA_med = float(np.median(np.linalg.norm(
                cur_xy[fg_idx] - pred_xy[fg_idx], axis=1)))
        _use_phaseB = bool(deform_pred) and _phaseA_med is not None \
            and _phaseA_med > 2.0 * float(self.controller.sigma)
        new_map_built = False
        geoms_reused = False
        # ---- L1 tracked map (zero-Gabor), skipped when unobservable
        if state != "unobservable" and self._prev_graph is not None:
            positions = {tracked_ids[k]: tuple(map(float, pred_xy[gi]))
                         for k, gi in enumerate(fg_idx)
                         if k < len(tracked_ids)}
            if _use_phaseB:
                prev_view = self._pm.view_id if self._pm is not None else None
                for k, gi in enumerate(fg_idx):
                    if k >= len(tracked_ids):
                        break
                    pred = pred_xy[gi]
                    best_pid, best_d = None, None
                    base_places = self._pm.places if self._pm is not None else ()
                    for place in base_places:
                        dd = float(np.hypot(place.anchor[0] - pred[0],
                                            place.anchor[1] - pred[1]))
                        if best_d is None or dd < best_d:
                            best_pid, best_d = place.place_id, dd
                    tid_prev = self.tracks.track_of(best_pid) \
                        if best_pid else None
                    if tid_prev in deform_pred:
                        positions[tracked_ids[k]] = tuple(
                            map(float, deform_pred[tid_prev]))
                        pred_xy[gi] = np.asarray(deform_pred[tid_prev],
                                                 dtype=float)
            pm_new, geoms_new, geoms_reused = build_tracked_map(
                self._prev_graph, self._image, positions,
                view_id=view_id, object_id=object_id,
                fg_mask=fg_mask, prev_geoms=self._geoms)
            new_map_built = pm_new is not None
            if pm_new is not None:
                if self._pm is not None and self._geoms is not None \
                        and geoms_new is not None:
                    try:
                        res = match_pair(self._pm, pm_new,
                                         geoms_a=self._geoms, geoms_b=geoms_new,
                                         unified_fusion=False)
                        self.tracks.inherit(list(res["alignment"].pairs))
                    except NoCorrespondence:
                        pass
                self._pm, self._geoms = pm_new, geoms_new
                self._pass1_cache.clear()

        # ---- assemble PartObs on the current map
        info: Dict[str, float] = {}
        residual: Dict[str, np.ndarray] = {}
        canon: Dict[str, np.ndarray] = {}
        _records: List[Tuple[str, float, np.ndarray, Optional[np.ndarray]]] = []
        parallax = 0.0
        if self._pm is not None:
            for k, gi in enumerate(fg_idx):
                if k >= len(tracked_ids):
                    break
                pred = pred_xy[gi]
                best_pid, best_d = None, None
                for place in self._pm.places:
                    dd = float(np.hypot(place.anchor[0] - pred[0],
                                        place.anchor[1] - pred[1]))
                    if best_d is None or dd < best_d:
                        best_pid, best_d = place.place_id, dd
                if best_pid is None:
                    continue
                # pred already carries the Phase-B refinement (per-track,
                # matched on the PREVIOUS map above); never look
                # deform_pred up by place_id -- ids churn per rebuild
                # and the same string is a different anchor next frame.
                rvec = cur_xy[gi] - pred
                tid = self.tracks.register(best_pid)
                place = self._pm.by_id[best_pid]
                info[tid] = float(place.figure_weight)
                residual[tid] = rvec
                _canon_tid = None
                _z_tid = getattr(self, "_head_z_by_tid", {}).get(tid)
                if _z_tid is not None:
                    _canon_tid = np.array(
                        [place.anchor[0] - self._pm.centroid[0],
                         place.anchor[1] - self._pm.centroid[1],
                         _z_tid], dtype=float) \
                        / max(float(self._pm.extent), 1e-9)
                    canon[tid] = _canon_tid
                    # (Stage-2 canonical enrollment happens at the
                    # step head from prev-epoch consistent pairs.)
                _records.append((tid, float(place.figure_weight), rvec,
                                 _canon_tid))
            if z_by_place and ego_T is not None:
                med_z = float(np.median(list(z_by_place.values())))
                if med_z > 0:
                    if self.focal_px:
                        # cumulative angle since last ACCEPTED anchor
                        parallax = float(math.atan2(self._par_px,
                                                    self.focal_px))
                    else:
                        parallax = float(math.atan2(
                            float(np.linalg.norm(ego_T[2])), med_z))
        self._positions2d = {tracked_ids[k]: tuple(map(float, cur_xy[gi]))
                             for k, gi in enumerate(fg_idx)
                             if k < len(tracked_ids)}
        _resid_med = (float(np.median([float(np.linalg.norm(v))
                                       for v in residual.values()]))
                      if residual else None)
        self.frame_log.append({"ego": state, "tracked_map": new_map_built,
                               "geoms_reused": bool(geoms_reused),
                               "n_info": len(info),
                               "parallax_rad": parallax,
                               "residual_med_px": _resid_med})
        if self.enable_stage2 and _records:
            obs_list = self._assemble_part_obs(_records, part_id,
                                               R_cam_part, c_cam,
                                               parallax, ref_dist)
        else:
            obs_list = [PartObs(part_id=part_id, info=info,
                                residual_px=residual, R_cam_part=R_cam_part,
                                c_cam=c_cam, canon=canon, parents={},
                                J_new=None, parallax_rad=parallax,
                                ref_dist=ref_dist)]
        why = self.controller.step(obs_list)
        if self.enable_stage2:
            self._stage2_check(view_id, z_by_place, _records)
        return why

    # ------------------------------------------------------------ accessors
    @property
    def current_map(self) -> Optional[PlaceMap]:
        return self._pm

    @property
    def current_geoms(self) -> Optional[Dict[str, Any]]:
        return self._geoms

    def totals(self) -> Dict[str, float]:
        return self.evidence.totals()
    # ================= [Build R Stage 2] =================
    # Opt-in articulated-rigidity wiring. Everything here is gated on
    # enable_stage2 (constructor); with the default OFF these methods are
    # never called and Stage-1 behaviour is bit-identical.

    def _retain_keyframe(self) -> None:
        """Retain a bounded deque(8) of stored L4 keyframes. Called on
        ACCEPTED anchors only; each keyframe stores its PlaceMap,
        observable Depth slots and (R_cam_part, c_cam) camera. Bounded:
        deque(maxlen=...) evicts oldest; an unbounded store would grow
        with sequence length."""
        if self._pm is None:
            return
        self._keyframes.append({
            "view_id": self._pm.view_id,
            "place_map": self._pm,
            "depths": copy.deepcopy(self._depths),
            "R_cam_part": (None if getattr(self, "_cur_R", None) is None
                           else self._cur_R.copy()),
            "c_cam": (None if getattr(self, "_cur_t", None) is None
                      else self._cur_t.copy()),
            "ref_dist": (float(self._cur_ref_dist)
                         if getattr(self, "_cur_ref_dist", None) else None),
            "focal_px": self.focal_px,
        })

    def _stage2_enroll(self, tid: str, place: Any, z: float,
                       view_id: str) -> None:
        """Canonical enrollment: the FIRST measured depth for a track,
        back-projected into the part frame.  The part frame is the
        reference camera frame (origin at its centre), frozen at the
        part's first enrollment; canonical points never move."""
        if tid in self._track_part:
            return
        pid = getattr(self, "_cur_part_id", "part")
        kids = self._split_children.get(pid)
        if kids:
            # parent already split: late tracks join the nearest child
            # (in that child's pinned frame), never a resurrected parent
            P_cam = self._backproject(place, z)
            best = None
            for cid in kids:
                cp = self._parts.get(cid)
                if cp is None or not cp.get("canon"):
                    continue
                Xc = self._to_part_frame(
                    P_cam, cp, getattr(self, "_prev_R", "cur"),
                    getattr(self, "_prev_t", "cur"))
                cen = np.mean(np.array(list(cp["canon"].values())), axis=0)
                dd = float(np.linalg.norm(Xc - cen))
                if best is None or dd < best[0]:
                    best = (dd, cid, Xc)
            if best is not None:
                _dd, cid, Xc = best
                # assignment only: canon stays frozen at the split epoch
                self._track_part[tid] = cid
                return
        part = self._parts.setdefault(
            pid, {"canon": {}, "persist": Persist(n=3)})
        if "R_ref" not in part:
            R = getattr(self, "_cur_R", None)
            t = getattr(self, "_cur_t", None)
            part["R_ref"] = (np.eye(3) if R is None
                             else np.array(R, float).copy())
            part["t_ref"] = (np.zeros(3) if t is None
                             else np.array(t, float).copy())
        part["canon"][tid] = self._to_part_frame(
            self._backproject(place, z), part,
            getattr(self, "_prev_R", "cur"), getattr(self, "_prev_t", "cur"))
        self._track_part[tid] = pid

    def _backproject(self, place: Any, z: float) -> np.ndarray:
        """Pixel anchor + depth -> camera-frame 3D point."""
        h, w = self._image.shape[:2]
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        f = self.focal_px if self.focal_px else max(float(self._pm.extent), 1.0)
        return np.array([(place.anchor[0] - cx) * z / f,
                         (place.anchor[1] - cy) * z / f, float(z)], float)

    def _to_part_frame(self, P: np.ndarray, part: Dict[str, Any],
                       R: Any = "cur", t: Any = "cur") -> np.ndarray:
        """Camera point taken at some epoch -> part (reference) frame.
        R/t default to the current step's extrinsic; pass the previous
        step's (_prev_R/_prev_t) for previous-epoch measurements."""
        if isinstance(R, str):
            R = getattr(self, "_cur_R", None)
        if isinstance(t, str):
            t = getattr(self, "_cur_t", None)
        Pw = P if R is None else np.array(R, float).T @ (P - np.array(t, float))
        Rr = part.get("R_ref")
        if Rr is None:
            return Pw
        Rr = np.array(Rr, float)
        C_ref = -Rr.T @ np.array(part.get("t_ref", np.zeros(3)), float)
        return Rr @ (Pw - C_ref)

    @staticmethod
    def _frame_to_world(X: np.ndarray, part: Dict[str, Any]) -> np.ndarray:
        Rr = np.array(part.get("R_ref", np.eye(3)), float)
        tr = np.array(part.get("t_ref", np.zeros(3)), float)
        return Rr.T @ np.asarray(X, float) + (-Rr.T @ tr)

    @staticmethod
    def _world_to_frame(Pw: np.ndarray, part: Dict[str, Any]) -> np.ndarray:
        Rr = np.array(part.get("R_ref", np.eye(3)), float)
        tr = np.array(part.get("t_ref", np.zeros(3)), float)
        return Rr @ (np.asarray(Pw, float) - (-Rr.T @ tr))

    def _assemble_part_obs(self, records, part_id, R_cam_part, c_cam,
                           parallax, ref_dist):
        """Group step records by current part. Unpartitioned records go
        to the primary part ('root'); children keep their pose inputs
        verbatim so Phase A/B selection is unchanged."""
        groups: Dict[str, List] = {}
        for rec in records:
            groups.setdefault(self._track_part.get(rec[0], part_id), []).append(rec)
        out = []
        for pid, recs in groups.items():
            info = {tid: w for tid, w, _r, _c in recs}
            residual = {tid: r for tid, _w, r, _c in recs}
            canon = {tid: c for tid, _w, _r, c in recs if c is not None}
            out.append(PartObs(part_id=pid, info=info, residual_px=residual,
                               R_cam_part=R_cam_part, c_cam=c_cam,
                               canon=canon, parents={}, J_new=None,
                               parallax_rad=parallax, ref_dist=ref_dist))
        return out

    def _stage2_check(self, view_id: str, z_by_place: Dict[str, float],
                      records) -> None:
        """Run the rigidity + seam + Persist machinery for step_frame.

        Abstention discipline (never force a split): unknown
        observable_z, n<4, degenerate scatter, or orthographic with
        relief_px None or exceeding sigma -> 'unknown'. A split only
        fires once Persist(n=3) confirms 'non_rigid' AND seam_test
        returns 'hinge'. On split: Evidence.drop_part(old), distinct
        child IDs, persistent track_ids, canonical frames pinned via
        require_frame, child 2D hull part_fg_mask re-slicing, and
        exactly-once re-accumulation from retained keyframes."""
        if not records:
            return
        try:
            self._stage2_check_inner(view_id, z_by_place, records)
        except Exception:
            # Never let Stage-2 break the Stage-1 pipeline.
            import traceback
            self.stage2_log.append({"kind": "stage2_error",
                                    "error": traceback.format_exc(limit=3)})
            self.counters.setdefault("reasons", {})["stage2_error"] = \
                self.counters.setdefault("reasons", {}).get("stage2_error", 0) + 1

    def _stage2_check_inner(self, view_id: str,
                            z_by_place: Dict[str, float], records) -> None:
        pm = self._pm
        if pm is None or not records:
            return
        depth_by_place = {d.place_id: d for d in self._depths}
        rec_by_tid = {tid: (w, r) for tid, w, r, _c in records}
        cand: Dict[str, List[str]] = {}
        meas: Dict[str, Any] = {}
        for tid, pid in list(self._track_part.items()):
            part = self._parts.get(pid)
            if part is None or tid not in part.get("canon", {}):
                continue
            if tid not in rec_by_tid:
                continue
            place_id = self.tracks.place_of(tid)
            if place_id is None:
                continue
            place = pm.by_id.get(place_id)
            # observable_z evidence == tid in _head_z_by_tid (built at
            # the step head from prev-epoch (place, depth) pairs keyed
            # by persistent track id -- vintage-proof; raw place_id
            # membership would mix map vintages after a rebuild).
            _hz = getattr(self, "_head_z_by_tid", {})
            if place is None or tid not in _hz:
                continue
            d = depth_by_place.get(place_id)
            z = float(_hz[tid])
            cand.setdefault(pid, []).append(tid)
            meas[tid] = (place, z, d)
        for pid0, part0 in self._parts.items():
            if pid0 not in cand and part0.get("canon"):
                self.stage2_log.append(
                    {"kind": "rigidity", "part": pid0, "verdict": "unknown",
                     "why": "observable_z_false", "n": 0})
        if not cand:
            return
        for pid, tids in list(cand.items()):
            part = self._parts[pid]
            # per-slot observable mask: born slots listed (False when
            # occluded/unmeasured this frame); unborn slots absent --
            # never 0.0-filled placeholders.
            part["observable"] = {t: bool(t in meas)
                                  for t in part.get("canon", {})}
            self._stage2_test_part(pid, tids, meas, rec_by_tid, pm)

    def _stage2_test_part(self, pid: str, tids: List[str], meas: Dict[str, Any],
                          rec_by_tid: Dict[str, Any], pm: Any) -> None:
        part = self._parts[pid]
        n = len(tids)
        if n < 4:
            part["persist"].update("unknown")
            self.stage2_log.append({"kind": "rigidity", "part": pid,
                                    "verdict": "unknown", "why": "n<4",
                                    "n": n})
            return
        X_ref = np.array([part["canon"][t] for t in tids], float)
        uv = np.array([meas[t][0].anchor for t in tids], float)
        zs = np.array([meas[t][1] for t in tids], float)
        res = np.array([float(np.linalg.norm(rec_by_tid[t][1]))
                        for t in tids], float)
        sigma = float(max(2.0, np.median(res) if len(res) else 2.0))
        R_ref = np.array(part.get("R_ref", np.eye(3)), float)
        t_ref = np.array(part.get("t_ref", np.zeros(3)), float)
        R_cur = getattr(self, "_cur_R", None)
        t_cur = getattr(self, "_cur_t", None)
        R0 = (np.eye(3) if R_cur is None
              else np.array(R_cur, float) @ R_ref.T)
        t0 = (np.zeros(3) if t_cur is None
              else np.array(t_cur, float) - R0 @ t_ref)
        h, w = self._image.shape[:2]
        relief = None
        if self.focal_px:
            proj: Any = Pinhole(float(self.focal_px),
                                (w - 1) / 2.0, (h - 1) / 2.0)
        else:
            span = max(float(np.ptp(X_ref[:, 0])), float(np.ptp(X_ref[:, 1])),
                       1e-9)
            scale = float(np.ptp(uv)) / span if np.ptp(uv) > 0 else 1.0
            proj = Ortho(scale, 0.0, 0.0)
            t0 = np.array([uv[:, 0].mean() - scale * X_ref[:, 0].mean(),
                           uv[:, 1].mean() - scale * X_ref[:, 1].mean(), 0.0])
            if zs.mean():
                relief = perspective_relief_px(
                    uv, np.array(pm.centroid, float), zs, float(zs.mean()))
        baseline = float(self.stage2_baseline)
        if R_cur is not None:
            C_ref = -R_ref.T @ t_ref
            C_cur = -np.array(R_cur, float).T @ np.array(t_cur, float)
            b = float(np.linalg.norm(C_cur - C_ref))
            if b > 1e-9:
                baseline = b
        cov = reference_cov(
            X_ref, float(self.focal_px or max(float(pm.extent), 1.0)),
            baseline, sigma)
        # sigma stays FIXED from tracker residuals (rvec, above):
        # adapting it from the rigid-fit residuals would let the
        # deformation itself inflate sigma and normalise the hinge
        # signal away in chi2.  Anchor jitter measured on dense
        # sequences is ~1.6px median, hence the 2.0px floor.
        verdict = rigidity_test(X_ref, cov, uv, np.ones(n, bool), proj,
                                sigma, R0, t0, True, relief_px=relief)
        state = part["persist"].update(verdict)
        self.stage2_log.append({"kind": "rigidity", "part": pid,
                                "verdict": verdict, "persist": state,
                                "n": n, "sigma": sigma,
                                "t": len(getattr(self, "frame_log", []))})
        if state != "non_rigid":
            return
        Xc = X_ref - X_ref.mean(0)
        try:
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            ax = Vt[0]
        except np.linalg.LinAlgError:
            ax = np.array([1.0, 0.0, 0.0])
        s_coord = Xc @ ax
        seam = seam_test(X_ref, cov, uv, s_coord, proj, sigma, R0, t0,
                           margin=30.0)
        self.stage2_log.append({"kind": "seam", "part": pid,
                                "model": seam.model,
                                "break_at": seam.break_at,
                                "t": len(getattr(self, "frame_log", []))})
        if seam.model == "hinge" and seam.break_at is not None:
            confirmed = self._hinge_confirm(X_ref, cov, uv, proj, sigma,
                                            R0, t0, relief)
            self.stage2_log.append(
                {"kind": "seam_confirm", "part": pid,
                 "confirmed": bool(confirmed),
                 "t": len(getattr(self, "frame_log", []))})
            if confirmed:
                self._stage2_split(pid, tids, s_coord,
                                   float(seam.break_at), meas)
        # 'band' / 'rigid' / 'unknown': logged distinctly, never split.

    def _hinge_confirm(self, X_ref: np.ndarray, cov: np.ndarray,
                       uv: np.ndarray, proj: Any, sigma: float,
                       R0: np.ndarray, t0: np.ndarray,
                       relief: Optional[float]) -> bool:
        """A true hinge survives trimming the worst 10% of rigid-fit
        residuals (a coherently articulating page does); a false hinge
        driven by scattered edge outliers collapses to 'rigid' after
        the trim.  Abstain (False) on any doubt."""
        n = len(X_ref)
        if n < 8:
            return False
        try:
            Rp, tp, _c, _r = fit_pose(X_ref, cov, uv, proj, sigma, R0, t0)
            rres = np.linalg.norm(uv - proj.project(X_ref @ Rp.T + tp),
                                  axis=1)
            keep_n = max(4, int(np.ceil(0.9 * n)))
            keep = np.zeros(n, bool)
            keep[np.argsort(rres)[:keep_n]] = True
            v2 = rigidity_test(X_ref[keep], cov[keep], uv[keep],
                               np.ones(int(keep.sum()), bool), proj, sigma,
                               Rp, tp, True, relief_px=relief)
            return v2 == "non_rigid"
        except Exception:
            return False

    def _stage2_split(self, pid: str, tids: List[str], s_coord: np.ndarray,
                      break_at: float, meas: Dict[str, Any]) -> None:
        left = [t for t, sv in zip(tids, s_coord) if sv <= break_at]
        right = [t for t, sv in zip(tids, s_coord) if sv > break_at]
        if not left or not right:
            self.stage2_log.append({"kind": "split_abstain", "part": pid,
                                    "why": "empty_child"})
            return
        parent = self._parts[pid]
        pm = self._pm
        self.evidence.drop_part(pid)   # pre-split logs cleared first
        children: Dict[str, List[str]] = {}
        child_entries: Dict[str, Any] = {}
        for suffix, ctids in (("a", left), ("b", right)):
            cid = "%s:%s" % (pid, suffix)
            cset = set(ctids)
            # child canonical frame pinned NOW: re-enroll child points
            # in the child part frame (current camera frame), so the
            # child's own rigid motion is what later tests measure --
            # inheriting parent-frame canon would re-split forever.
            child_part: Dict[str, Any] = {
                "persist": Persist(n=3),
                "R_ref": (np.array(self._cur_R, float).copy()
                          if getattr(self, "_cur_R", None) is not None
                          else parent.get("R_ref")),
                "t_ref": (np.array(self._cur_t, float).copy()
                          if getattr(self, "_cur_t", None) is not None
                          else parent.get("t_ref"))}
            canon = {t: self._to_part_frame(
                self._backproject(meas[t][0], meas[t][1]), child_part)
                for t in ctids}
            fvid = str(pm.view_id)
            pinned: List[str] = []
            if self._depths:
                try:
                    kept = require_frame(list(self._depths),
                                         self._depths[0].frame_view_id)
                    fvid = str(self._depths[0].frame_view_id)
                    kept_ids = {d.place_id for d in kept}
                    _hpid = getattr(self, "_head_pid_by_tid", {})
                    pinned = [_hpid[t] for t in ctids
                              if t in _hpid and _hpid[t] in kept_ids]
                except Exception:
                    pass
            anchors = np.array([meas[t][0].anchor for t in ctids], float)
            mask = self._hull_mask(anchors)
            self._parts[cid] = {
                "canon": canon, "persist": Persist(n=3),
                "frame_view_id": fvid, "pinned_places": pinned,
                "R_ref": child_part["R_ref"],
                "t_ref": child_part["t_ref"],
                "part_fg_mask": mask,
                "observable": {t: bool(meas[t][2].observable)
                               if meas[t][2] is not None else True
                               for t in ctids}}
            child_entries[cid] = self._parts[cid]
            for t in ctids:
                self._track_part[t] = cid
            children[cid] = ctids
            self._reslice_child(cid, ctids, meas, mask)
            # re-accumulate L5 per child: exactly once per retained
            # keyframe via the Evidence scorer (prior x conf x combo
            # x LLR applied once inside score()).
            for kf in self._keyframes:
                info: Dict[str, float] = {}
                for pl in kf["place_map"].places:
                    t = self.tracks.track_of(pl.place_id)
                    if t in cset:
                        info[t] = float(pl.figure_weight)
                if info:
                    self.evidence(cid, str(kf["view_id"]), info)
        # carry over parent-enrolled tracks not measurable at the split
        # frame: re-express in the nearest child's pinned frame
        moved = set(left) | set(right)
        for t in list(parent.get("canon", {})):
            if t in moved or self._track_part.get(t, pid) != pid:
                continue
            Pw = self._frame_to_world(np.array(parent["canon"][t], float),
                                      parent)
            best = None
            for cid, centry in child_entries.items():
                if not centry.get("canon"):
                    continue
                Xc = self._world_to_frame(Pw, centry)
                cen = np.mean(np.array(list(centry["canon"].values())), axis=0)
                dd = float(np.linalg.norm(Xc - cen))
                if best is None or dd < best[0]:
                    best = (dd, cid, Xc)
            if best is not None:
                _dd, cid, Xc = best
                self._track_part[t] = cid
        self._split_children[pid] = list(children)
        self._parts.pop(pid, None)
        self.split_log.append({
            "parent": pid,
            "children": {k: len(v) for k, v in children.items()},
            "frame_view_id": str(pm.view_id), "break_at": break_at})
        self.stage2_log.append({"kind": "split", "parent": pid,
                                "children": list(children)})

    def _hull_mask(self, anchors: np.ndarray) -> np.ndarray:
        """2D support (convex hull of child anchors), rasterised on the
        image grid and intersected with the frame fg mask if given."""
        h, w = self._image.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        pts = np.asarray(anchors, float).reshape(-1, 2)
        mask = np.zeros((h, w), bool)
        try:
            from scipy.spatial import ConvexHull
            from matplotlib.path import Path
            hull = ConvexHull(pts)
            poly = pts[hull.vertices]
            mask = Path(poly).contains_points(
                np.column_stack([xx.ravel(), yy.ravel()])).reshape(h, w)
        except Exception:
            if len(pts):
                mask = ((xx >= pts[:, 0].min()) & (xx <= pts[:, 0].max())
                        & (yy >= pts[:, 1].min()) & (yy <= pts[:, 1].max()))
        if (self._frame_fg_mask is not None
                and self._frame_fg_mask.shape == mask.shape):
            mask = mask & self._frame_fg_mask
        return mask

    def _reslice_child(self, cid: str, ctids: List[str],
                       meas: Dict[str, Any], mask: np.ndarray) -> None:
        """Re-slice the current frame for one child part:
        build_place_map(fg_mask=part_hull) so the STRUCTURE v2 annulus
        cannot bleed across the hinge.  Best-effort: the hull mask and
        per-slot observable mask are always stored."""
        entry: Dict[str, Any] = {
            "part_fg_mask": mask,
            "observable_tids": {t: bool(meas[t][2].observable)
                                if meas[t][2] is not None else True
                                for t in ctids if t in meas}}
        try:
            pm = self._pm
            child_xy = np.array([meas[t][0].anchor for t in ctids
                                 if t in meas], float)
            positions: Dict[str, Any] = {}
            for nid, xy in getattr(self, "_cur_positions", {}).items():
                if len(child_xy) and float(np.min(np.linalg.norm(
                        child_xy - np.array(xy, float), axis=1))) < 2.0:
                    positions[nid] = xy
            view = tracked_view_input(self._prev_graph, self._image, positions)
            entry["place_map"] = build_place_map(
                "unused", view_id="%s@%s" % (cid, pm.view_id),
                object_id=getattr(pm, "object_id", "part"),
                descriptor_version="v2", view_input=view, fg_mask=mask)
            cset = set(ctids)
            entry["observable_places"] = {
                d.place_id: bool(d.observable) for d in self._depths
                if self.tracks.track_of(d.place_id) in cset}
        except Exception as exc:  # mask retained regardless
            entry["error"] = repr(exc)
        lst = self.child_keyframes.setdefault(cid, [])
        lst.append(entry)
        if len(lst) > 4:
            del lst[:-4]

