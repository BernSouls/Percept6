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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import query_weighting as QW
from matching.m70.continuity import build_channel_geometries
from matching.m70.contracts import CHANNELS, PlaceMap
from matching.m70.correspondence import NoCorrespondence, _unified_channel_sum, match_pair
from matching.m70.placemap import build_place_map
from matching.m70.verify3d import cloud_depth_order_edges, verify_cloud
from perception.local_difference import DenseField

from .accumulate import Evidence
from .adapters import require_frame, verify_anchor
from .deform import DeformGraph, fit_similarity_2d
from .ego import estimate_ego
from .keyframe import AnchorResult, KeyframeController, PartObs, Ports, Status
from .projectors import Ortho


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
                 min_correspondences: int = 4) -> None:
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
        return verify_cloud(cloud, corr, **kw)

    def _anchor_port(self, obs: PartObs, reasons: Sequence[str],
                     allow_3d: bool) -> AnchorResult:
        anchor = verify_anchor(
            self._verify_staged, self._build_inputs, self._refresh_2d,
            min_correspondences=self.min_correspondences,
            query_pm=self._pm, accept_median_px=self.accept_median_px)
        return anchor(obs, list(reasons), bool(allow_3d))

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
                require_frame(self._depths, self._pm.view_id)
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
        for p in view.places.places:
            if p.observable_z:
                cloud[p.place_id] = (float(p.anchor[0]), float(p.anchor[1]),
                                     float(p.z))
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
        thresh = self.accept_median_px
        tracks = self.tracks

        def inlier_ids(result: Any) -> Tuple[str, ...]:
            tids = []
            for pid, resid in zip(paired, result.residuals_px):
                if float(resid) <= thresh:
                    got = tracks.track_of(corr[pid])
                    if got is not None:
                        tids.append(got)
            return tuple(tids)

        # fixed-scale contract: caller passes the extent ratio
        self._staged_scale = float(self._pm.extent) / float(view.places.extent)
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
        if prev_graph is not None:
            self._prev_graph = prev_graph
        prev_xy = np.asarray(prev_xy, dtype=float).reshape(-1, 2)
        cur_xy = np.asarray(cur_xy, dtype=float).reshape(-1, 2)
        bg_mask = np.asarray(bg_mask, dtype=bool).reshape(-1)
        wh = (int(self._image.shape[1]), int(self._image.shape[0]))
        state, ego_T = estimate_ego(prev_xy, cur_xy, bg_mask, wh)
        self._ego_state = state
        self._depths = list(depths or [])
        self._pass1_cache.clear()
        self._staged_scale = None

        fg_idx = np.flatnonzero(~bg_mask)
        z_by_place: Dict[str, float] = {}
        if self._depths and self._pm is not None:
            try:
                for d in require_frame(self._depths, self._pm.view_id):
                    z_by_place[d.place_id] = float(d.z)
            except ValueError:
                z_by_place = {}  # mismatch: no 3D claim this frame

        # ---- L2 Phase A (always on foreground tracks)
        pred_xy = cur_xy.copy()
        sim = None
        if len(fg_idx) >= 2:
            sim = fit_similarity_2d(prev_xy[fg_idx], cur_xy[fg_idx])
            if sim is not None:
                s, R2, t2 = sim
                pred_xy[fg_idx] = s * prev_xy[fg_idx] @ R2.T + t2

        # ---- L2 Phase B (observable depth only): deform-graph residuals
        deform_pred: Dict[str, np.ndarray] = {}
        if z_by_place and self._pm is not None:
            rest = {p.place_id: np.array(
                        [p.anchor[0], p.anchor[1],
                         z_by_place[p.place_id]], dtype=float)
                    for p in self._pm.places
                    if p.place_id in z_by_place}
            if len(rest) >= 4:
                if self._deform is None:
                    dg = DeformGraph(Ortho(1.0),
                                     sigma_px=self.controller.sigma)
                    try:
                        dg.build(rest)
                        self._deform = dg
                    except ValueError:
                        self._deform = None
                if self._deform is not None:
                    obs_uv: Dict[str, Tuple[np.ndarray, float]] = {}
                    for pid3, xyz in rest.items():
                        # observed uv: foreground track nearest the anchor
                        a = xyz[:2]
                        d = np.linalg.norm(cur_xy[fg_idx] - a, axis=1) \
                            if len(fg_idx) else np.array([])
                        if len(d) and float(d.min()) < 0.5 * float(self._pm.support_radius):
                            obs_uv[pid3] = (cur_xy[fg_idx[int(np.argmin(d))]], 1.0)
                    if obs_uv:
                        self._deform.step(obs_uv)
                        for pid3, xyz in self._deform.positions().items():
                            deform_pred[pid3] = xyz[:2]

        new_map_built = False
        geoms_reused = False
        # ---- L1 tracked map (zero-Gabor), skipped when unobservable
        if state != "unobservable" and self._prev_graph is not None:
            positions = {tracked_ids[k]: tuple(map(float, pred_xy[gi]))
                         for k, gi in enumerate(fg_idx)
                         if k < len(tracked_ids)}
            if deform_pred:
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
                    if best_pid in deform_pred:
                        positions[tracked_ids[k]] = tuple(
                            map(float, deform_pred[best_pid]))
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
                # Phase-B prediction refines the residual when available
                if best_pid in deform_pred:
                    rvec = cur_xy[gi] - deform_pred[best_pid]
                else:
                    rvec = cur_xy[gi] - pred
                tid = self.tracks.register(best_pid)
                place = self._pm.by_id[best_pid]
                info[tid] = float(place.figure_weight)
                residual[tid] = rvec
                if best_pid in z_by_place:
                    canon[tid] = np.array(
                        [place.anchor[0] - self._pm.centroid[0],
                         place.anchor[1] - self._pm.centroid[1],
                         z_by_place[best_pid]], dtype=float) \
                        / max(float(self._pm.extent), 1e-9)
            if z_by_place and ego_T is not None:
                med_z = float(np.median(list(z_by_place.values())))
                if med_z > 0:
                    parallax = float(math.atan2(
                        float(np.linalg.norm(ego_T[2])), med_z))
        self._positions2d = {tracked_ids[k]: tuple(map(float, cur_xy[gi]))
                             for k, gi in enumerate(fg_idx)
                             if k < len(tracked_ids)}
        self.frame_log.append({"ego": state, "tracked_map": new_map_built,
                               "geoms_reused": bool(geoms_reused),
                               "n_info": len(info),
                               "parallax_rad": parallax})
        obs = PartObs(part_id=part_id, info=info, residual_px=residual,
                      R_cam_part=R_cam_part, c_cam=c_cam, canon=canon,
                      parents={}, J_new=None, parallax_rad=parallax,
                      ref_dist=ref_dist)
        return self.controller.step([obs])

    # ------------------------------------------------------------ accessors
    @property
    def current_map(self) -> Optional[PlaceMap]:
        return self._pm

    @property
    def current_geoms(self) -> Optional[Dict[str, Any]]:
        return self._geoms

    def totals(self) -> Dict[str, float]:
        return self.evidence.totals()
