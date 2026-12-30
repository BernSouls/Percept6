### `p6ext/runner.py:1-6083`

```python
"""Build Q Stage 1: opt-in sequential runner wiring p6ext to the live
M70 contracts (L0 ego guard, L1 tracked-frame placemap, L2 Phase A/B
tracking, L4<->L5 glue via adapters + KeyframeController + Evidence).

OPT-IN ONLY: nothing in live code imports this module and every live
default is unchanged.  Stage 2 (``p6ext.rigidity``) is wired behind
``enable_stage2``; Stage 3 (``p6ext.partgraph``) behind
``enable_stage3`` [Build S] with scores kept in a separate
``partgraph_*`` namespace (never stacked into L5 evidence).
``p6ext.stage0b`` remains unwired.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import query_weighting as QW
from matching.m70.camera_adapter import validate_rotation
from matching.m70 import bundle3d as _bundle3d
from matching.m70 import dorsal as _dorsal
from matching.m70.continuity import build_channel_geometries, extract_form_cues
from matching.m70.contracts import CHANNELS, PlaceMap
from matching.m70.correspondence import NoCorrespondence, _unified_channel_sum, match_pair
from matching.m70.placemap import build_place_map
from matching.m70.verify3d import (cloud_depth_order_edges,
                                   depth_order_agreement, planar_twin,
                                   verify_cloud)
from perception.local_difference import DenseField

from .accumulate import Evidence
from .adapters import require_frame, verify_anchor
from .deform import DeformGraph, fit_similarity_2d
from .ego import EgoRegime, classify_ego_regime, estimate_ego
from .keyframe import (AnchorResult, KeyframeController, PartObs, Ports,
                       Status, TopDownBelief)
from .projectors import Ortho, Pinhole, fit_pose
from .rigidity import (Persist, reference_cov, rigidity_2d_test,
                       rigidity_test, seam_test, perspective_relief_px)
from . import partgraph as _partgraph
from .memory_attention import (AttentionConfig, AttentionVerdict,
                               MemoryAttention, try_snapshot)

#: [Phase A3c] THE frozen sigma convention (px) shared by every
#: enrollment/reference-uncertainty consumer: the scalar-baseline
#: calibration in _stage2_enroll (_b), the cov_ref lateral term
#: (_lat), reference_cov for legacy pins, and the Stage-2 live
#: sigma floor.  Reference uncertainty is FROZEN at enrollment --
#: it must not scale with live tracker noise -- while the live
#: whitener sigma (median tracker residual, floored here) stays
#: adaptive.  [Z9.5 CP4] recalibrated 2.0 -> 1.0.
SIGMA_FLOOR_PX = 1.0


def _corr_arrays(cloud, corr, kw):
    """(by_id, X, x) aligned cloud/correspondence arrays, or None.

    Mirrors verify_cloud's resolution: correspondences map pin_id ->
    query anchor, or pin_id -> place_id when kw carries query_pm."""
    try:
        if hasattr(cloud, "items"):
            by = {k: tuple(map(float, v)) for k, v in cloud.items()}
        else:
            by = {pid: tuple(map(float, xyz)) for pid, xyz in cloud}
        qpm = kw.get("query_pm") if kw else None
        pairs = []
        if qpm is not None:
            anchors = {pl.place_id: pl.anchor for pl in qpm.places}
            pairs = [(by[k], anchors[v]) for k, v in corr.items()
                     if k in by and v in anchors]
        else:
            pairs = [(by[k], tuple(map(float, v)))
                     for k, v in corr.items() if k in by]
        if not pairs:
            return by, np.zeros((0, 3)), np.zeros((0, 2))
        return (by, np.array([a for a, _b in pairs], float),
                np.array([b for _a, b in pairs], float))
    except Exception:
        return None, None, None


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
def _restrict_graph_nodes(graph: Any, keep_ids: Any) -> Any:
    """Prune a (deep-copied) ImageGraph to ``keep_ids`` nodes.

    [Build S] mirrors ``graph.build.without_classes``: the node set,
    edge set and every per-node/per-edge side dict are restricted
    together so no dangling edge or signature reference survives.
    Id matching is type-tolerant (graph node ids are ints; runner
    position maps may key them as str)."""
    from dataclasses import replace as _dc_rep
    keep = set(keep_ids) | {str(k) for k in keep_ids}

    def _keep(n):
        return n in keep or str(n) in keep

    sub = graph.subgraph
    nodes = frozenset(n for n in sub.nodes if _keep(n))
    if not nodes:
        return graph
    edges = frozenset(e for e in sub.edges if _keep(e[0]) and _keep(e[1]))

    def restrict(mapping, keys):
        return {k: v for k, v in dict(mapping).items()
                if k in keys or _keep(k)}

    return _dc_rep(
        graph,
        subgraph=_dc_rep(sub, nodes=nodes, edges=edges,
                         edge_params=restrict(sub.edge_params, edges),
                         weights=restrict(sub.weights, edges),
                         node_weights=restrict(sub.node_weights, nodes),
                         anchor_of_node=restrict(sub.anchor_of_node, nodes),
                         signature_overrides=restrict(
                             sub.signature_overrides, nodes)),
        sigs=restrict(graph.sigs, nodes),
        node_anchor=restrict(graph.node_anchor, nodes),
        node_positions=restrict(graph.node_positions, nodes))


def tracked_view_input(prev_graph: Any, image: np.ndarray,
                       positions: Mapping[Any, Sequence[float]],
                       keep_ids: Any = None,
                       live_ids: Any = None,
                       support_radius: Any = None,
                       ego_sim: Any = None
                       ) -> frontend.ViewInput:
    """Zero-Gabor tracked snapshot: previous graph, moved anchors.

    The dense field is EMPTY (no Gabor bank is built); readouts are
    re-pooled from ``image`` at the moved anchor positions by
    `build_place_map`.  ``positions`` maps graph node id -> (x, y) in
    the new frame; nodes absent from the map keep their old anchor
    (the caller controls the tracked population).

    [Phase B/Addendum-1] position validity: measured updates
    landing out of frame are NEVER clipped -- the node is marked
    stale and removed.  Sidecar displacement borrowing is capped
    at 1 support radius (enrollment geometry); farther points
    take the ego similarity ``ego_sim`` ((s, R, t) from
    ``fit_similarity_2d`` on background tracks) instead of a
    dragged neighbour displacement, and are marked stale when
    ego abstains (``ego_sim=None``) or the result leaves the
    frame.  Untracked anchored nodes ego-transform when ego
    measured (stale if that leaves the frame) and keep the F2
    legacy position when ego abstains.
    [Cleanup-3 transparency] this ego-abstain legacy-keep is a
    deliberate compromise to preserve 3 older F2 pins: when ego_sim
    abstains we cannot honestly transform untracked anchors, yet
    staling them all broke the F2 population contracts.  The cost
    is documented frozen positions on ego-abstain frames; revisit
    only with those pins renegotiated, never silently.

    [Phase B/Addendum-2] ``object`` is decoupled from ``what
    moves``: the F2 anchored-dead prune no longer lets motion
    membership veto a place.  Colour/surface continuity PROPOSES
    still connected parts (patch-colour match within 1 support
    radius of a LIVE anchor, capped at 20% of live count);
    proposals are recorded in ``graph.b2_proposers``, excluded
    from derive's frame computation, sig-demoted in selection,
    and never feed back as motion evidence.  Ego abstain -> no
    proposal (legacy prune).

    ``keep_ids`` [Build S]: when given, non-kept nodes are PRUNED
    from the copied graph (child re-slicing), so the built map
    cannot carry parent/sibling Places.

    [Build Z9.5 F2] scene-graph population is now LIVE-tracking
    driven, decoupled from foreground identity: position entries
    for nodes absent from the previous graph (replenished
    ``nid < 0`` Shi-Tomasi tracks) are ADDED as live anchors at
    their current coordinates instead of being silently dropped, and
    when ``live_ids`` is given, previous-graph nodes explained by
    NO live track are pruned as genuinely dead -- floored so the
    remaining anchor count never drops below ``PLACE_MIN`` (an
    fg-only `positions` dict must never starve the scene graph).
    Callers that cannot enumerate every live track pass
    ``live_ids=None`` (legacy: update-only, no prune)."""
    graph = copy.deepcopy(prev_graph)
    anchors = getattr(graph.subgraph, "anchor_of_node", None)
    # [Build Z9.5 CP3 regression fix for CP1 F2] unseen ids are
    # ADDED only on the live-tracking path (live_ids given, int
    # track ids from step_frame).  The legacy path restores the
    # Z9 update-only guard: _reslice_child passes str(nid) keys
    # that must never be inserted alongside int node ids (mixed
    # types crashed downstream sorting in build_place_map --
    # test_build_s reslice regression).
    _add_new = live_ids is not None

    def _legacy_key(mapping, nid):
        # [p6ext audit] legacy path (never _add_new): a str(nid)
        # key from _reslice_child resolves to the live int node id
        # when -- and only when -- that int key already exists in
        # the mapping; unseen ids are never inserted (mixed
        # str/int keys crashed downstream sorting).
        if nid in mapping:
            return nid
        if isinstance(nid, str):
            try:
                _ik = int(nid)
            except (TypeError, ValueError):
                return None
            if _ik in mapping:
                return _ik
        return None

    _disp_old = dict(anchors) if anchors else {}
    # [Phase B/Addendum-1] frame bounds + ego transform + stale set.
    _img_arr = np.asarray(image)
    _fh, _fw = _img_arr.shape[:2]
    _cap = float(support_radius) if support_radius else max(
        8.0, max(_fw, _fh) / 8.0)

    def _in_frame(_x, _y):
        return 0.0 <= float(_x) < _fw and 0.0 <= float(_y) < _fh

    def _ego_xy(_x, _y):
        if ego_sim is None:
            return None
        try:
            _s, _Rm, _tv = ego_sim
            _pv = _s * (_Rm @ np.array([float(_x), float(_y)])) + _tv
            return float(_pv[0]), float(_pv[1])
        except Exception:
            return None

    _stale = set()
    _updated_keys = set()
    if anchors is not None:
        for nid, xy in positions.items():
            _fx, _fy = float(xy[0]), float(xy[1])
            _k = nid if _add_new else _legacy_key(anchors, nid)
            if _k is None:
                continue
            if not _in_frame(_fx, _fy):
                _stale.add(_k)
                continue
            anchors[_k] = (_fx, _fy)
            _updated_keys.add(_k)
    node_positions = getattr(graph, "node_positions", None)
    if node_positions:
        for nid, xy in positions.items():
            _fx, _fy = float(xy[0]), float(xy[1])
            _k = nid if _add_new else _legacy_key(node_positions, nid)
            if _k is None:
                continue
            if not _in_frame(_fx, _fy):
                _stale.add(_k)
                continue
            node_positions[_k] = (_fx, _fy)
            _updated_keys.add(_k)
    #: [S2.2-5] propagate tracked anchor motion to UNANCHORED
    #: sidecar nodes (border-ownership / end-stopped / corner /
    #: junction detections riding node_positions + the t/vertex
    #: position lists; no anchor_of_node entry, hence no track):
    #: they previously froze at enrollment coordinates while the
    #: anchors (and the places sampling them) moved on, silently
    #: zeroing BOUNDARY[24/26/28/30] in tracked maps (X-ray z4
    #: dead slots).  Each sidecar point takes the displacement of
    #: its nearest tracked anchor in enrollment geometry;
    #: signatures stay stale by design (zero-Gabor refresh).
    _disp_src = []
    _disp_vec = []
    for _nid, _xy in positions.items():
        _k = _nid if _add_new else _legacy_key(_disp_old, _nid)
        if _k is not None and _k in _disp_old and _k not in _stale:
            _ox, _oy = _disp_old[_k]
            _disp_src.append((float(_ox), float(_oy)))
            _disp_vec.append((float(_xy[0]) - float(_ox),
                              float(_xy[1]) - float(_oy)))
    if _disp_src:
        from scipy.spatial import cKDTree as _KDTree
        _tree = _KDTree(np.asarray(_disp_src, dtype=np.float64))
        _dvec = np.asarray(_disp_vec, dtype=np.float64)

        def _shift(_xy):
            # [Phase B/Addendum-1] borrow only within 1 support
            # radius; beyond it follow ego only; None = stale.
            _xyv = np.asarray(_xy, dtype=np.float64)
            _d, _i = _tree.query(_xyv)
            if float(_d) <= _cap:
                _sx = float(_xyv[0] + _dvec[int(_i)][0])
                _sy = float(_xyv[1] + _dvec[int(_i)][1])
            else:
                _e = _ego_xy(float(_xyv[0]), float(_xyv[1]))
                if _e is None:
                    return None
                _sx, _sy = _e
            if not _in_frame(_sx, _sy):
                return None
            return (_sx, _sy)

        if node_positions:
            for _nid in list(node_positions):
                if anchors is not None:
                    _nk = (_nid if _add_new
                           else _legacy_key(anchors, _nid))
                    if _nk is not None and _nk in anchors:
                        continue  # anchored: moved (or consistently stale)
                _sh = _shift(node_positions[_nid])
                if _sh is None:
                    _stale.add(_nid)
                    continue
                node_positions[_nid] = _sh
        _tj = getattr(graph, "t_junction_positions", None)
        if _tj:
            _new_tj = []
            for r in _tj:
                if len(r) >= 2:
                    _sh = _shift((float(r[0]), float(r[1])))
                    if _sh is not None:
                        _new_tj.append(_sh + tuple(r[2:]))
                else:
                    _new_tj.append(r)
            graph.t_junction_positions = _new_tj
        _vj = getattr(graph, "vertex_junction_positions", None)
        if _vj:
            _new_vj = []
            for r in _vj:
                if len(r) >= 3:
                    _sh = _shift((float(r[1]), float(r[2])))
                    if _sh is not None:
                        _new_vj.append((r[0], _sh[0], _sh[1])
                                       + tuple(r[3:]))
                else:
                    _new_vj.append(r)
            graph.vertex_junction_positions = _new_vj
    # [Phase B/Addendum-1] anchored nodes with no measured update
    # this frame: follow ego when ego measured (never frozen at
    # enrollment coords under a moving camera); an ego result
    # out of frame is stale.  When ego abstains the F2 legacy
    # contract stands (keep old anchor -- the caller controls
    # the population via positions/live_ids); stale-on-abstain
    # applies to the capped-borrowing sidecar population above.
    if anchors is not None:
        for _nid in list(anchors):
            if _nid in _updated_keys or _nid in _stale:
                continue
            _ox, _oy = anchors[_nid]
            _e = _ego_xy(float(_ox), float(_oy))
            if _e is None:
                continue
            if not _in_frame(_e[0], _e[1]):
                _stale.add(_nid)
                continue
            anchors[_nid] = _e
            if node_positions is not None and _nid in node_positions:
                node_positions[_nid] = _e
    if live_ids is not None and anchors is not None:
        _live = set(live_ids)
        _n_keep = sum(1 for _n in anchors if _n in _live)
        from matching.m70.placemap import PLACE_MIN as _PLACE_MIN
        if _n_keep >= int(_PLACE_MIN):
            _anchored = set(anchors)
            _dead = [n for n in anchors if n not in _live]
            # [Phase B/Addendum-2] motion no longer vetoes places:
            # an anchored-but-idle node (its track read as
            # background/still this frame) is KEPT when
            # colour/surface continuity PROPOSES it -- its current
            # patch colour matches (mean |dRGB| <= 20) a LIVE
            # anchor within 1 support radius, proposals capped
            # at 20% of the live count, best matches first
            # (single step; chained variants flooded ~2000
            # anchors/frame on cat1 and starved figure seeds --
            # measured, see commit).  The proposal is
            # recorded on the graph (b2_proposers); proposed
            # places keep their ego/legacy position and never
            # count back as motion evidence.  Ego abstain ->
            # no proposal -> legacy prune (abstention, not yes).
            _proposed = {}
            if _dead and ego_sim is not None:
                _img3 = _img_arr
                if _img3.ndim == 3 and _img3.shape[2] >= 3:
                    _img3 = _img3[:, :, :3]
                def _patch_col(_xy):
                    _cx = int(round(float(_xy[0])))
                    _cy = int(round(float(_xy[1])))
                    _x0 = max(0, _cx - 2); _x1 = min(_fw, _cx + 3)
                    _y0 = max(0, _cy - 2); _y1 = min(_fh, _cy + 3)
                    if _x1 <= _x0 or _y1 <= _y0:
                        return None
                    _pat = _img3[_y0:_y1, _x0:_x1]
                    _org = _pat.reshape(-1, _pat.shape[-1]) \
                        if _pat.ndim == 3 else _pat.reshape(-1, 1)
                    return _org.astype(np.float64).mean(axis=0)
                _src_ids = [n for n in anchors if n in _live]
                _src_pos = {}
                _src_col = {}
                for _n in _src_ids:
                    _c = _patch_col(anchors[_n])
                    if _c is not None:
                        _src_pos[_n] = (float(anchors[_n][0]),
                                        float(anchors[_n][1]))
                        _src_col[_n] = _c
                _cand = {}
                for _n in _dead:
                    _c = _patch_col(anchors[_n])
                    if _c is not None:
                        _cand[_n] = (float(anchors[_n][0]),
                                     float(anchors[_n][1]), _c)
                from scipy.spatial import cKDTree as _KD2
                # [Phase B/Addendum-2 fix] single-step proposals
                # only (no chaining/snap search -- measured on
                # cat1 those flooded ~2000 anchors/frame and
                # starved figure seeds): a dead anchor proposes
                # only if it sits within 1 support radius of a
                # LIVE anchor with patch-colour diff <= 20, and
                # total proposals are capped at 20% of the live
                # count (best colour matches first).
                if _src_pos:
                    _sids = list(_src_pos)
                    _tree2 = _KD2(np.array([_src_pos[n]
                                            for n in _sids]))
                    _cids = sorted(_cand)
                    _dd, _ii = _tree2.query(
                        np.array([_cand[n][:2] for n in _cids]))
                    _scored = []
                    for _k, _n in enumerate(_cids):
                        if float(_dd[_k]) > _cap:
                            continue
                        _ref = _src_col[_sids[int(_ii[_k])]]
                        _diff = float(np.abs(_cand[_n][2] - _ref)
                                      .mean())
                        if _diff <= 20.0:
                            _scored.append((_diff, _n))
                    _scored.sort()
                    # [Cleanup-3] floor of 8 must never exceed the
                    # live count itself (tiny-live frames: proposals
                    # bounded by construction, not just by the 20%
                    # rule at normal counts).
                    _max_prop = min(len(_src_ids),
                                    max(8, len(_src_ids) // 5))
                    for _diff, _n in _scored[:_max_prop]:
                        _proposed[_n] = "colour_surface"
            _prune = [n for n in _dead if n not in _proposed]
            for _nid in _prune:
                del anchors[_nid]
            if _proposed:
                try:
                    graph.b2_proposers = dict(_proposed)
                except Exception:
                    pass
                # demote: drop stale sigs so derive_place_map ranks
                # proposals at the lowest family priority ("sample")
                # -- they fill unclaimed slots, never displacing a
                # measured anchor at ego-approximate positions.
                _sigs = getattr(graph, "sigs", None)
                if isinstance(_sigs, dict):
                    for _n in _proposed:
                        _sigs.pop(_n, None)
                        _sigs.pop(str(_n), None)
            if node_positions:
                #: [S2.2-5] unanchored sidecar detections (border
                #: ownership / end-stopped / corner / junction:
                #: node_positions without an anchor_of_node entry)
                #: are not tracks and never appear in live_ids;
                #: deleting their positions here zeroed
                #: BOUNDARY[24/26/28/30] in every runner tracked map
                #: (they ride the propagation above instead).
                #: Anchored-but-dead nodes are still pruned.
                for _nid in [n for n in node_positions
                             if n not in _live and n in _anchored
                             and n not in _proposed]:
                    del node_positions[_nid]
    if _stale:
        if anchors is not None:
            for _nid in _stale:
                anchors.pop(_nid, None)
        if node_positions:
            for _nid in _stale:
                node_positions.pop(_nid, None)
    if keep_ids is not None or _stale:
        _sub_nodes = getattr(graph.subgraph, "nodes", ()) or ()
        _keep = set(keep_ids) if keep_ids is not None else set(_sub_nodes)
        _stale_str = {str(_s) for _s in _stale}
        _keep = {k for k in _keep
                 if k not in _stale and str(k) not in _stale_str}
        if _keep:
            import dataclasses as _dc
            if _dc.is_dataclass(graph):
                graph = _restrict_graph_nodes(graph, _keep)
            elif getattr(graph.subgraph, "nodes", None) is not None:
                # plain-namespace graphs (unit-test fakes are not
                # dataclasses): restrict the node set in place.
                graph.subgraph.nodes = frozenset(
                    n for n in graph.subgraph.nodes
                    if n in _keep or str(n) in _keep)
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


def fg_mask_from_box(shape, box):
    """[Build Z9 Part 3] bool fg mask from an (x0, y0, x1, y1) box
    (half-open, clipped to the frame): the prompted-enrollment
    box helper.  An empty/out-of-frame box yields an all-False
    mask, which gated builds abstain on honestly (FgMaskAbstain
    below PLACE_MIN) rather than cropping or upsampling."""
    m = np.zeros(shape[:2], dtype=bool)
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    h, w = m.shape
    x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
    y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    return m


def _ego_similarity_2d(prev_xy, cur_xy, bg_mask):
    """[Phase B/Addendum-1] ego similarity from background tracks
    (prev -> cur) for tracked_view_input's distant-point
    transform.  Returns fit_similarity_2d's (s, R, t) or None
    when ego abstains (<3 finite background pairs / degenerate)."""
    try:
        _p = np.asarray(prev_xy, float)
        _c = np.asarray(cur_xy, float)
        _m = np.asarray(bg_mask, bool) & np.isfinite(_p).all(1) \
            & np.isfinite(_c).all(1)
        if int(_m.sum()) < 3:
            return None
        return fit_similarity_2d(_p[_m], _c[_m])
    except Exception:
        return None


def build_tracked_map(prev_graph: Any, image: np.ndarray,
                      positions: Mapping[Any, Sequence[float]], *,
                      view_id: str, object_id: str,
                      descriptor_version: str = "v1",  # [Part 3] was "v2"
                      prev_geoms: Optional[Mapping[str, Any]] = None,
                      region: Optional[Sequence[float]] = None,
                      support_radius: Optional[float] = None,
                      live_ids: Any = None,
                      coverage_fill: bool = True,  # [Part 4] sole path
                      interior_map: Optional[np.ndarray] = None,
                      ego_sim: Any = None,
                      ) -> Tuple[Optional[PlaceMap], Optional[Dict[str, Any]], bool]:
    """Tracked L1 refresh. Returns (pm, geoms, geoms_reused).

    On the insufficient-candidates `ValueError` from
    `build_place_map` (zero-Gabor population too small) returns
    ``(None, prev_geoms, False)`` — an honest abstention the caller
    must fall back from (e.g. a full `build_place_map`/`load_view`),
    never a fabricated map.
    """
    view_input = tracked_view_input(prev_graph, image, positions,
                                    live_ids=live_ids,
                                    support_radius=support_radius,
                                    ego_sim=ego_sim)
    try:
        #: [Part 3] fg_mask/gate_candidates_by_fg_mask were v2-only
        #: placemap params, deleted with v2; candidate isolation is
        #: now the tracked graph's job (tracked_view_input keep_ids).
        pm = build_place_map(
            "unused", view_id=view_id, object_id=object_id,
            descriptor_version=descriptor_version,
            view_input=view_input,
            region=region, support_radius=support_radius,
            coverage_fill=bool(coverage_fill),
            interior_map=interior_map)
    except ValueError:
        return None, (dict(prev_geoms) if prev_geoms else None), False
    if _geoms_reusable(prev_geoms, pm):
        return pm, dict(prev_geoms), True
    #: [Part 4] typed STRUCTURE / additive-first / local colour step
    #: are the sole path in continuity (opt-in params deleted).
    geoms = build_channel_geometries(pm, "unused",
                                     view_fields=view_input.fields)
    return pm, geoms, False


# ------------------------------------------------------------------ runner
def map_ordinal_edges_to_cloud(pairs, place_to_cloud, existing=()):
    """Place-id pairs -> cloud-id (near, far) pairs; contradictions are dropped.

    [Build Z hook] pairs are (near, far) PLACE-id pairs (current-map
    ids, e.g. from dorsal.resolve_depth_order_edges); place_to_cloud
    maps current place_id -> stored cloud id (the inverse of
    _build_inputs' corr).  Pairs contradicting `existing` (either
    direction) or each other are dropped."""
    mapped = {(place_to_cloud[a], place_to_cloud[b]) for a, b in pairs
              if a in place_to_cloud and b in place_to_cloud}
    mapped = {(a, b) for a, b in mapped if a != b and (b, a) not in mapped
              and (b, a) not in set(existing)}
    return tuple(existing) + tuple(sorted(mapped - set(existing)))


def nearest_place_by_tid(pm, xy_by_tid, max_px=2.0):
    """[Build Z hook] tid -> nearest place_id in pm within max_px
    (feeds _head_pid_by_tid on 2D rebuilds; place OBJECTS are tracked
    separately by the existing head-place machinery)."""
    if not pm.places:
        return {}
    A = np.array([p.anchor for p in pm.places], float)
    out = {}
    for tid, xy in xy_by_tid.items():
        d = np.linalg.norm(A - np.asarray(xy, float), axis=1)
        if np.isfinite(d).all() and d.min() <= max_px:
            out[tid] = pm.places[int(d.argmin())].place_id
    return out


# ---- [Build Z3] pose-less object model, ordinal consistency, attention ----
from dataclasses import dataclass as _dc_dataclass


@_dc_dataclass(frozen=True)
class ObjectModel2D:
    """Lightweight pose-less object summary (2.5D path).

    Parts + the latest 2D part graph + fused ordinal pairs with
    confidences + common-fate foreground weights/bbox + segregated
    form-cue summary.  NEVER metric 3D: no poses/depths are claimed.
    """
    object_id: str = ""
    parts: Tuple[str, ...] = ()
    graph_2d: Any = None
    ordinal_pairs: Tuple[Tuple[str, str], ...] = ()
    ordinal_confidence: Dict[Tuple[str, str], float] = None
    fg_weights: Dict[str, float] = None
    fg_bbox: Optional[Tuple[float, float, float, float]] = None
    form_summary: Any = None


def ordinal_depth_agreement(pairs, z_by_place):
    """Fraction of fused (near, far) pairs with z_near < z_far.

    Diagnostic only: measures whether matched correspondences respect
    ordinal cues.  Never loosens verify3d gates."""
    checked = agree = 0
    for near, far in pairs or ():
        if near in z_by_place and far in z_by_place:
            checked += 1
            if float(z_by_place[near]) < float(z_by_place[far]):
                agree += 1
    return {"checked": int(checked), "agree": int(agree),
            "frac": (agree / checked) if checked else None}


def top_down_attention_mask(image_shape, belief, pad_px=8.0):
    """Pure helper: bool mask over the belief bbox (+pad) when active.

    Inactive belief -> all-False mask (zero stale attention).  Callers
    may focus search/re-acquisition inside the mask; absence of pixels
    there must never fabricate matches."""
    h, w = int(image_shape[0]), int(image_shape[1])
    mask = np.zeros((h, w), bool)
    if belief is None or not getattr(belief, "active", False):
        return mask
    bbox = getattr(belief, "expected_fg_bbox", None)
    if bbox is None:
        return mask
    x0 = max(0, int(np.floor(float(bbox[0]) - pad_px)))
    y0 = max(0, int(np.floor(float(bbox[1]) - pad_px)))
    x1 = min(w, int(np.ceil(float(bbox[2]) + pad_px)) + 1)
    y1 = min(h, int(np.ceil(float(bbox[3]) + pad_px)) + 1)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
    return mask


def _is_2d_graph(g) -> bool:
    """True only for pose-less build_2d graphs (NaN node channel 1).

    Stage-3 2D matching must never compare a 2D Graph to a 3D Graph."""
    nodes = getattr(g, "nodes", None)
    return (nodes is not None and np.ndim(nodes) == 2
            and nodes.shape[1] >= 2 and bool(np.isnan(nodes[:, 1]).all()))


def _origin_lut(pts, origin):
    """Exact-coordinate origin lookup for kept seed points.

    [Build Z7f audit fix] kept rows are verbatim copies of input
    rows; recover each point's pool of origin by exact match.
    Exact-coordinate collisions keep "cold" priority: a temporal
    row at the same rounded coordinate must never overwrite the
    cold origin (that silently killed cold-corroboration and
    therefore TTL resets downstream)."""
    lut = {}
    for (x, y), o in zip(pts, origin):
        _k = (round(float(x), 6), round(float(y), 6))
        if o == "cold" or _k not in lut:
            lut[_k] = o
    return lut


def _robust_fg_keep(pts, support_radius):
    """[Build Z4 opt-in] Indices of the largest spatially-connected
    cluster among foreground points (link radius =
    max(6px, 0.75*support_radius)).  Isolated stray tracks (sparse
    background points with spuriously high common-fate weight) form
    singleton clusters and drop out, so the belief bbox/points
    describe the dominant moving region instead of stretching over
    the whole frame.  Returns None when no clustering applies."""
    arr = np.asarray(pts, float).reshape(-1, 2)
    n = len(arr)
    if n < 8:
        return None
    rad = max(6.0, 0.75 * float(support_radius or 0.0))
    parent = list(range(n))
    def _find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(n):
        d = np.linalg.norm(arr[i+1:] - arr[i], axis=1) if i + 1 < n else []
        for j in np.flatnonzero(np.asarray(d) <= rad):
            ra, rb = _find(i), _find(i + 1 + int(j))
            if ra != rb:
                parent[rb] = ra
    groups = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)
    best = max(groups.values(), key=lambda g: (len(g), -g[0]))
    if len(best) < 4 or len(best) == n:
        return list(best) if len(best) < n else None
    return sorted(best)


def greedy_place_assignment(pred_pts, anchors, radius):
    """[Build Z9.5 F1] greedy 1-to-1 track->place assignment.

    Every (dist, row, place) triple within ``radius`` competes
    nearest-first (the `_phaseb_assign` pattern); each row and
    each place is claimed at most once.  ``radius <= 0`` keeps the
    legacy unbounded behaviour (stub maps).  Returns {row: index}.
    """
    out = {}
    if not len(anchors) or not len(pred_pts):
        return out
    triples = []
    for k, pp in enumerate(pred_pts):
        for pi, aa in enumerate(anchors):
            bd = float(np.hypot(float(aa[0]) - float(pp[0]),
                                float(aa[1]) - float(pp[1])))
            if not math.isfinite(bd):
                # [p6ext audit] a NaN distance compares False
                # against every radius (and sorts unreliably), so
                # a dead row could steal a place from a finite
                # one: non-finite pairs never compete.
                continue
            if radius > 0 and bd >= radius:
                continue
            triples.append((bd, k, pi))
    triples.sort(key=lambda q: q[0])
    used_k, used_p = set(), set()
    for _bd, k, pi in triples:
        if k in used_k or pi in used_p:
            continue
        out[k] = pi
        used_k.add(k)
        used_p.add(pi)
    return out


def _epoch_order(e):
    """[Phase A3d] numeric-aware epoch ordering: numeric epochs
    (and numeric strings) order by VALUE (2 < 10 -- the lexical
    str() order sorts "10" < "2"); non-numeric labels sort
    lexically after all numeric ones."""
    try:
        return (0, float(e), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(e))


def _founding_cohort(tids, epochs, founded_at, min_n=8):
    """[Z9.5 CP4] Stage-2 test cohort: pins enrolled at the part's
    founding frame, window expanded chronologically until the
    cohort reaches ``min_n`` pins (or exhausts ``tids``).

    Canon is frozen per pin at enrollment, mapped into the part
    frame (defined at FIRST enrollment) by the RIGID camera pose
    of that epoch.  Under articulation a pin enrolled late therefore
    encodes the BENT configuration: mixing epochs in one rigidity
    test lets the pose fit absorb the deformation (and inflates
    dof), diluting the chi2 until a real hinge reads 'rigid'
    forever (test_build_v articulated + test_build_r hinge
    regressions, bisected to CP1's wider cand admission).  This is
    the Stage-2 analogue of F15's common-epoch restriction in
    ``rigidity_2d_test``: one test, one reference snapshot -- the
    founding one.  Split children inherit same-epoch canon by
    construction (Build S frame transform), so for them the
    cohort is simply all pins.  Missing epoch info (hand-built
    part dicts) falls back to the legacy all-pins cohort."""
    tids = list(tids)
    if not tids or not epochs:
        return tids
    ep = {t: epochs.get(t, founded_at) for t in tids}
    if founded_at is None:
        founded_at = min(ep.values(), key=_epoch_order)
    groups = {}
    for t in tids:
        groups.setdefault(ep[t], []).append(t)
    chosen = []
    _epochs_used = 0
    for e in sorted(groups, key=_epoch_order):
        # [Phase A3d] fold cap: reaching min_n by folding MANY
        # later epochs (long tracks whose founding pins died down
        # to 1-2 survivors) silently re-mixes epochs -- the exact
        # CP4 failure this helper exists to prevent.  Expansion
        # is now bounded to the founding epoch + the NEXT one; a
        # still-small cohort (< min_n, possibly < 4 -> caller
        # abstains) is honest where a 5-epoch blend is not.
        if chosen and (len(chosen) >= min_n or _epochs_used >= 2):
            break
        chosen.extend(groups[e])
        _epochs_used += 1
    return chosen or tids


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
                 keyframe_buffer: int = 8,
                 enable_stage3: bool = False,
                 stage3_z: float = 0.0,
                 stage3_gamma: float = 1.0,
                 trust_caller_pose: bool = False,
                 enable_ego_gate: bool = False,
                 allow_ordinal_depth_edges: bool = False,
                 enable_rigidity_2d: bool = False,
                 ablate_cues: Sequence[str] = (),
                 enable_video_depth_build: bool = False,
                 enable_top_down_feedback: bool = False,
                 ablate_top_down: Sequence[str] = (),
                 # [Part 4] enable_cf_smoothing / enable_robust_belief_bbox /
                 # enable_local_ordinal / enable_ref2d_population /
                 # enable_motion_gated_places / enable_figure_gain are
                 # UNCONDITIONAL (params deleted): Z4 fixes and the
                 # Z7-Z9.5 figure-gain layer are the sole path.
                 # [Part 4] enable_persist_ego_exclusion /
                 # enable_anisotropic_kp / enable_instant_cut_set /
                 # enable_l9_static_readmit are UNCONDITIONAL (params deleted).
                 ) -> None:  # [Part 4] enable_l7_full_guards deleted (split)
        #: [Build R] calibrated focal length (px at working width).
        #: When supplied, parallax is the CUMULATIVE ego angle since
        #: the last ACCEPTED anchor, atan2(cum_px, f) -- per-frame
        #: motion at 1-3deg/frame never clears a 2deg gate on its
        #: own, which starved L4/L5 in dense sequences (Part A bug).
        #: Without it the legacy per-frame atan2(|t|, med_z) stands.
        self.focal_px = (float(focal_px) if focal_px else None)
        self._par_px = 0.0
        #: [Build U] caller-pose parallax anchor (see step_frame).
        #: [Build V] per-part dict {part_id: R_anchor} (was one
        #: global scalar reset by ANY part's acceptance).
        self._par_R_anchor: Dict[str, np.ndarray] = {}
        #: [Build R Stage 2] opt-in articulated-rigidity wiring.
        #: Default OFF: Stage-1 behaviour above is bit-identical.
        self.enable_stage2 = bool(enable_stage2)
        self.stage2_baseline = float(stage2_baseline)
        #: [Build S] Stage-3 part-graph matching, opt-in.  Scores live
        #: in ``stage3_scores`` / ``stage3_log`` ONLY -- never folded
        #: into the L5 Evidence totals (non-stacking contract).
        self.enable_stage3 = bool(enable_stage3)
        self.stage3_z = float(stage3_z)
        self.stage3_gamma = float(stage3_gamma)
        #: [Build X] opt-in known-pose ego bypass: when True AND a
        #: valid caller pose (R_cam_part/c_cam) is supplied, tracked
        #: map building + caller-pose parallax proceed even when
        #: the 2D similarity ego is unobservable (handheld 3D
        #: indoor motion). Default OFF: legacy behaviour identical.
        self.trust_caller_pose = bool(trust_caller_pose)
        #: [Build Z hooks] opt-in cue wiring, ALL OFF by default
        #: (legacy behaviour bit-identical): L0 ego-regime drift
        #: gate, ordinal depth-order edges into _build_inputs
        #: verification, pose-less 2D rigidity.  None of these
        #: write L5 Evidence; ordinal edges only affect pose
        #: verification when explicitly enabled.
        self.enable_ego_gate = bool(enable_ego_gate)
        self.allow_ordinal_depth_edges = bool(allow_ordinal_depth_edges)
        self.enable_rigidity_2d = bool(enable_rigidity_2d)
        self._persist2d = {}
        self._ref2d = {}
        self._ordinal_pairs = ()
        self.last_rigidity_2d = None
        self.last_graph_2d = None
        #: [Build Z2] cue diagnostics (read-only; never written into
        #: L5 Evidence totals).  ``ablate_cues`` names cues excluded
        #: from ordinal fusion (still computed/logged for audit).
        self.ablate_cues = frozenset(str(c) for c in ablate_cues)
        self.last_ego_obs = None
        #: [Build Z8a L1] row-aligned (prev_xy, cur_xy, bg_eff) of
        #: the latest frame -- the static-track witness handed to
        #: _update_ordinal_cues (bg rows carry no tracked_ids).
        self._last_bg_tracks = None
        #: [Build Z8a L12] (verified_object_id, VerificationResult)
        #: witness from the latest _verify_staged, consumed by
        #: _score as condition_confidence visibility_fraction for
        #: THAT object only.  Cleared before every verify, on
        #: _reinit and on _pm change -- never stale across frames.
        self._last_verify_result = None
        self._staged_object_id = None
        #: [Build Z8a L14] t-1 looming witness + the extent it was
        #: measured against (identical definition both frames:
        #: pm.extent).  Read by _z4_motion_gate on the NEXT frame.
        self._prev_looming_extent = None
        self._last_looming = None
        #: [Build Z8a L2a] per-cue ordinal edge counts (provenance
        #: for stats.json / seed_info; 0 = cue abstained).
        self.last_cue_edge_counts: Dict[str, int] = {}
        self.last_ordinal_conf: Dict[Tuple[str, str], float] = {}
        self.last_cue_results: Tuple[Any, ...] = ()
        self.last_dorsal_scene = None
        self.last_common_fate = None
        self.ref2d_refreshes = 0
        self._ref2d_age: Dict[str, int] = {}
        self._cf_weights: Dict[str, float] = {}
        self._track_age: Dict[Any, int] = {}
        self._pred2d: Dict[Any, Tuple[float, float]] = {}
        #: [Build Z3] loop-closing state (all opt-in, default OFF).
        #: [Build Z4 opt-in] debug-loop fixes; ALL default False so
        #: legacy behaviour is bit-identical.  cf spatial smoothing,
        #: robust belief bbox, local-only ordinal edges, maintained
        #  _ref2d population, motion-gated tracked places.
        #: [Build Z5 opt-in] channel-geometry fixes (additive boundary
        #: cues, typed STRUCTURE enumeration/selection, local COLOUR
        #: step threshold, coverage-fill place pool).  Default OFF ->
        #: legacy geometry emission bit-identical.
        #: [Build Z7e] read-only F (figure) gain layer.  Default OFF:
        #: Stage-1 behaviour above is bit-identical.  When ON, each
        #: frame additionally computes B layers + a verified-seed F
        #: region (cold matched anchors and/or verified-F temporal
        #: persistence, both through figure.filter_seed_points) and
        #: stores it on ``last_figure_region``.  F NEVER writes back
        #: into the tracked map, evidence, or any raw channel map
        #: (Roelfsema et al. 1998 gain-layer contract); depth order
        #: from the real dorsal parallax cue modulates ownership
        #: gain only (near != figure).
        # [Build Z8d L10] cold-corroborated F_{t-1} exclusion from
        # the ego background witness set (opt-in; default off =
        # legacy bg_eff bit-for-bit).
        #: [L11/L13/L15a] last positive roadmap links, ALL opt-in
        #: (default OFF -> legacy behaviour bit-identical):
        #:  * ``enable_anisotropic_kp``: keypoint dim/anisotropic
        #:    covariance side-car threaded into the Phase-B deform
        #:    step (metadata only; PlaceMap descriptors/STRUCTURE
        #:    are never mutated).  The correspondence/memory APIs
        #:    accept the same flag+meta directly.
        #:  * ``enable_amodal_bridges``: carried for flag parity;
        #:    the runner does not drive chain formation -- the wired
        #:    surface is ``form_chains_detailed``'s own flag.
        #:  * ``enable_instant_cut_set``: confirmed splits (Site A
        #:    2D rigidity / Site B stage-2) cut the deform graph
        #:    immediately via ``DeformGraph.cut_by_labels`` instead
        #:    of waiting for strain hysteresis.
        #:  * ``enable_random_walker_figure``: after the legacy
        #:    build_figure growth, refine F's prob/mask with a
        #:    random-walker solve (verified fg seeds -> 1, frame-
        #:    border background appearance -> 0); abstains cleanly
        #:    back to the legacy region when the solve abstains.
        #:  * ``enable_fb_occlusion_barrier``: forward-backward
        #:    flow-consistency barrier attenuating the RW weights
        #:    (metadata-only when RW is off).
        #:  * ``enable_log_ratio_surface``: sidecar decayed
        #:    log-luminance-ratio surface (never feeds F/B).
        #:  All default OFF -> legacy behaviour bit-identical.
        # [L7/L8/L9 completion] opt-in guards (default OFF ->
        # legacy behaviour bit-identical):
        #  * ``enable_l7_full_guards``: slot-0 freeze guards
        #    (border-frac / periodic-regularity deferrals, motion
        #    rescue) + 10-frame provisional revocation.
        #  * [Part 4] L8 enclosure-interior figure weights on
        #    cluttered borders are unconditional (no flag).
        #  * ``enable_l9_static_readmit``: hold-verified static
        #    matched points readmitted as non-cold seeds.
        # [Opt-in companions] shared (prev_image, flow, flow_bwd)
        # state maintained whenever figure gain or any companion
        # flag is on; log-ratio sidecar surface (None until the
        # first updated frame).
        self._l10_excluded_rows = 0
        self._l10_last_excluded = 0
        self.last_figure_region = None
        self.last_depth_order = None    # rasterized parallax map (or None)
        self._fig_persist = None
        # [Build Z8b L2b] same-frame-only ego stash (cleared at
        # every step_frame entry and in _reinit; never stale).
        self._last_ego_T = None
        self._z7e_prev_image = None
        # [Build Z8d L7] (frame array, enc_map) same-frame cache.
        self._enc_cache = None
        self._ref2d_seen: Dict[str, Dict[Any, int]] = {}
        self._ref2d_set: Dict[str, Dict[Any, int]] = {}
        self._rig2d_frame = 0
        self.enable_video_depth_build = bool(enable_video_depth_build)
        self.enable_top_down_feedback = bool(enable_top_down_feedback)
        self.ablate_top_down = frozenset(str(c) for c in ablate_top_down)
        self._lk_by_track2d: Dict[str, Any] = {}   # TrackIDMap tid -> LK tid
        self._ref2d_low: Dict[str, int] = {}
        self.ref2d_grace_hits = 0
        self._parts2d: Dict[str, Dict[str, Any]] = {}
        # [Build Z8d L9] bank-matched static places inside the
        # active F_{t-1} belief with no current fg track (per-frame
        # witness points, current-frame coords).  Association
        # only -- NEVER TTL-resetting (see _update_figure_gain).
        self._static_matched_pts = np.zeros((0, 2))
        self._split_children2d: Dict[str, List[str]] = {}
        self._prev_graph_2d = None
        self.stage3_2d_scores: Dict[str, float] = {}
        self.last_object_model_2d = None
        self.last_form_summary = None
        self._last_place_to_tid: Dict[str, Any] = {}
        #: [Build Z6] memory-verified attention (extracted to
        #: p6ext/memory_attention.py): pose-safe keyframe bank
        #: (slot 0 anchor frozen from the first verified seeded
        #: build, never overwritten) + multi-cue verdicts.  Lazily
        #: created; None until first Z5-enabled use.
        self._attn = None
        self.last_attention_verdict = None
        self._z5_seed_pending = False
        self._z5_pm_gated = False
        self._z5_ref_pm = 0
        #: [Build Z5] enrollment-scale support pin (captured from the
        #: first un-gated tracked build; None until then).
        self._z5_pin_support: Optional[float] = None
        self._z5_obj: Optional[Dict[str, Any]] = None
        self.last_ordinal_consistency = {"checked": 0, "agree": 0,
                                         "frac": None}
        self.video_depth_abstain = None
        self.last_video_depths = 0
        self._pending_video_depths = ()
        self._video_window = deque(maxlen=3)
        self.last_top_down_belief = TopDownBelief()
        self._td_confirmed = False
        self._td_stale = 0
        self.top_down_decay_events = 0
        self._stage3_prev_graph: Any = None
        self._stage3_prev_pids: Optional[List[str]] = None
        self._stage3_sig: Any = None
        self._stage3_abstained = False
        self.stage3_scores: Dict[str, float] = {}
        self.stage3_log: List[Dict[str, Any]] = []
        self._parts: Dict[str, Dict[str, Any]] = {}
        self._track_part: Dict[str, str] = {}
        self._keyframes: deque = deque(maxlen=int(keyframe_buffer))
        self._frame_fg_mask: Optional[np.ndarray] = None
        #: [Build X] current frame's view_id (set in step_frame);
        #: _refresh_2d must rebuild under THIS id, not a stale one.
        self._cur_view_id: Optional[str] = None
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
        self._depths_view_id: Optional[str] = None
        self._head_place_by_tid: Dict[str, Any] = {}
        self._drift_by_tid: Dict[str, np.ndarray] = {}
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
    def _pass1(self, view: Any, pm: Any = None) -> Optional[Dict[str, Any]]:
        """One pass-1 `match_pair` per (map, stored view).

        Cached per frame by map identity so the anchor port and the
        scorer share exactly one correspondence computation.
        [Build S] ``pm`` defaults to the full-frame tracked map; a
        split child's own keyframe map may be scored instead.
        """
        pm = self._pm if pm is None else pm
        if pm is None:
            return None
        geoms_a = self._geoms if pm is self._pm else None
        key = (id(pm), view.places.view_id)
        if key in self._pass1_cache:
            return self._pass1_cache[key]
        try:
            res = match_pair(pm, view.places, geoms_a=geoms_a,
                             geoms_b=view.channels, unified_fusion=False)
        except NoCorrespondence:
            res = None
        self._pass1_cache[key] = res
        return res

    # ---------------------------------------------------------- L5 scorer
    def _is_split_child(self, part_id: str) -> bool:
        if self.child_keyframes.get(part_id):
            return True
        return any(part_id in (kids or [])
                   for kids in self._split_children.values())

    def _same_frame_child_map(self, part_id: str):
        """The part's re-sliced map iff _reslice_child built it for
        the CURRENT frame (view_id "<cid>@<current view_id>").
        Cross-frame entries are stale by construction and never
        scored on [Build V]."""
        want = "%s@%s" % (part_id, self._pm.view_id)
        for _ent in reversed(self.child_keyframes.get(part_id) or []):
            _pmc = _ent.get("place_map")
            if _pmc is not None and _pmc.view_id == want:
                return _pmc
        return None

    def _mask_place_map(self, pm, idx):
        """PlaceMap restricted to places[idx] with the subset's OWN
        figure-weighted centroid and p90 extent recomputed
        (mirroring placemap._weighted_object_frame; the
        max(..., 8.0) floor keeps extent > 0). [Build X] one shared
        helper for _child_masked_map and split-keyframe replay, so
        masked maps never inherit the unmasked parent frame."""
        from dataclasses import replace as _dc_replace
        _pl = tuple(pm.places[i] for i in idx)
        _rd = tuple(pm.readouts[i] for i in idx)
        _pts = np.asarray([pl.anchor for pl in _pl], float)
        _wts = np.clip(np.asarray(
            [float(getattr(pl, "figure_weight", 1.0)) for pl in _pl],
            float), 0.0, 1.0)
        _tot = float(_wts.sum())
        if _tot > 1e-9:
            _cen = (_pts * _wts[:, None]).sum(axis=0) / _tot
        else:
            _cen = _pts.mean(axis=0)
            _wts = np.ones(len(_pl))
            _tot = float(len(_pl))
        _rr = np.linalg.norm(_pts - _cen, axis=1)
        _ord = np.argsort(_rr, kind="mergesort")
        _cum = np.cumsum(_wts[_ord]) / _tot
        _p90i = int(np.searchsorted(_cum, 0.90))
        _p90 = float(_rr[_ord[min(_p90i, len(_ord) - 1)]])
        return _dc_replace(
            pm, places=_pl, readouts=_rd,
            centroid=tuple(float(v) for v in _cen),
            extent=float(max(2.0 * _p90, 8.0)))

    def _child_masked_map(self, part_id: str):
        """Current frame's PlaceMap restricted to this part's tracks
        (live vintage -- the honest post-split scoring surface when
        no same-frame reslice exists).  None when <3 places match
        (caller falls back to the full current map; <3 matches
        match_pair's correspondence floor instead of triggering
        NoCorrespondence downstream [Build X])."""
        pm = self._pm
        if pm is None:
            return None
        _want = {self.tracks.place_of(t) for t, p
                 in self._track_part.items() if p == part_id}
        _want.discard(None)
        if not _want:
            return None
        _idx = [i for i, pl in enumerate(pm.places)
                if pl.place_id in _want]
        if len(_idx) < 3:
            return None
        return self._mask_place_map(pm, _idx)

    def _score(self, part_id: str, info: Mapping[str, float],
               place_map: Any = None
               ) -> Dict[str, Optional[float]]:
        """{object_id: unified LLR} for the tracked part this call.

        Exactly-once contract (pipeline.py:440-512 template): ONE
        pass-1 `match_pair` per stored view (unified_fusion=False,
        legacy combined discarded), ONE `condition_confidence` from
        the cohort, then `_unified_channel_sum` once per object with
        (model_prior=obj.channel_weights, condition_confidence).
        No profile -> abstain ({}), never a fabricated LLR.

        [Build S] the query map is resolved as: explicit
        ``place_map`` > ``info["place_map"]`` (when a mapping carries
        one) > the part's own re-sliced child map > the full-frame
        tracked map.  Split children are scored on their own
        re-sliced PlaceMap, not always the full frame.
        [Build V] the Build S "latest child-keyframe map" fallback
        scored the FROZEN t_split view on every later frame (and on
        every replayed historical keyframe): a split child's
        post-split Evidence accumulated the split-epoch image
        forever.  A child-keyframe map is now honoured only when
        its view_id proves it was resliced for the CURRENT frame
        ("<cid>@<current view_id>", written by _reslice_child);
        otherwise the current map masked to the child's tracks is
        scored.  Keyframe replay in _stage2_split passes the
        masked keyframe map explicitly.
        """
        if self.profile is None or self._pm is None:
            return {}
        pm = place_map
        if pm is None:
            try:
                pm = info.get("place_map")  # tid->quality maps: absent
            except Exception:
                pm = None
        if pm is None and self._is_split_child(part_id):
            pm = self._same_frame_child_map(part_id) \
                or self._child_masked_map(part_id)
        if pm is None:
            pm = self._pm
        rel = QW.query_self_weights(
            pm, self._geoms if pm is self._pm else None).reliability
        curves = getattr(self.profile, "channels", {}) or {}
        combo = getattr(self.profile, "combo_weights", {}) or {}
        pass1 = []
        cohort_rows = []
        for obj in self.stored:
            for view in obj.views:
                res = self._pass1(view, pm)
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
        # [Build Z8a L12] visibility witness: the object the staged
        # verify JUST checked (same frame, _anchor_port runs before
        # accumulate) gets its STRUCTURE confidence scaled by its
        # visible fraction -- a self-occluded view's missing pins
        # must not read as appearance mismatch.  Every other object
        # (impostors included) keeps the full base confidence: the
        # witness softens ONLY the verified identity, never a
        # competitor.  Base conf is computed once, above.
        _ver = getattr(self, "_last_verify_result", None)
        _ver_conf = None
        if _ver is not None:
            _v_oid, _v_r = _ver
            if _v_r is not None and _v_r.n_visible > 0:
                # [Build Z8a.1 #4] GEOMETRIC visibility: predicted-
                # visible pins / TOTAL cloud pins (n_visible /
                # n_cloud).  The old match rate
                # (n_visible_matched / n_visible) let occlusion
                # shrink positive STRUCTURE evidence for the
                # verified object; the sign-split attenuation in
                # query_weighting.py / correspondence.py now
                # softens negatives only.
                _ver_conf = QW.condition_confidence(
                    dict(rel), cohort_llrs=cohort_rows,
                    visibility_fraction=(
                        float(_v_r.n_visible)
                        / float(max(1, _v_r.n_cloud))))
        out: Dict[str, Optional[float]] = {}
        for obj, res in pass1:
            if res is None:
                continue
            sc = res.get("scores") or {}
            if "by_channel" not in sc:
                continue
            _c = _ver_conf if (_ver_conf is not None
                               and obj.object_id == _ver[0]) else conf
            s = _unified_channel_sum(sc["by_channel"],
                                     sc.get("fuse_channels", ()),
                                     curves, combo,
                                     getattr(obj, "channel_weights", None),
                                     _c)
            oid = obj.object_id
            out[oid] = s if oid not in out else max(out[oid], s)
        return out

    # ------------------------------------------------------- L4 anchor port
    def _verify_staged(self, cloud, corr, **kw):
        # [Build Z8a L12] every verify starts from a cleared
        # witness -- a failed/stale pose must leave None behind,
        # never last frame's fraction.
        self._last_verify_result = None
        if self._staged_scale is not None:
            kw.setdefault("scale", self._staged_scale)
        if getattr(self, "_staged_accept", None) is not None:
            kw["accept_median_px"] = self._staged_accept
        r = verify_cloud(cloud, corr, **kw)
        # [Build R fix] twin correction: on near-planar clouds the
        # estimator's depth-order disambiguation can still return
        # the wrong +-tilt twin under noisy correspondences
        # (verify3d.py: 2.5x-cost window + planar-twin candidate),
        # and verify then rejects via depth_order_inverted even
        # though xy projections (residuals/visibility) are
        # IDENTICAL for the twin.  When depth inversion is the ONLY
        # failing gate and flipped agreement strictly dominates,
        # accept the flipped pose.
        # [Build Z9.5 F21] RESTRICTION (harmonised with verify3d):
        # the planar_twin correction applies ONLY to near-planar
        # clouds (sv[2] <= 0.35*sv[0], the same criterion verify3d
        # uses for twin candidacy).  On non-planar clouds the
        # "twin" is not projection-equivalent, so a depth inversion
        # is not twin noise -- genuine inversions stay rejected
        # (the >80deg non-planar retry below is their only path).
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
            # [Build S / A1] proper SO(3) twin (det=+1), NEVER the
            # det=-1 mirror: reflect across the cloud plane, assert
            # det>0, and re-check the twin's OWN median residual and
            # depth-order agreement before accepting.  Any doubt
            # leaves the rejection standing (honest abstention).
            try:
                _by, _X, _x = _corr_arrays(cloud, corr, kw)
                _gate = float(kw.get("accept_median_px",
                                     self.accept_median_px))
                _planar_r = False
                if _X is not None and len(_X) >= 4:
                    _svr = np.linalg.svd(_X - _X.mean(0),
                                         compute_uv=False)
                    _planar_r = bool(len(_svr) >= 3 and _svr[0] > 0
                                     and _svr[2] <= 0.35 * _svr[0])
                _twin = planar_twin(r.pose, _X) if _planar_r else None
                _agree = None
                if _twin is not None and abs(_twin.det - 1.0) < 1e-6 \
                        and kw.get("depth_order_edges"):
                    _agree = depth_order_agreement(
                        _twin, _by, kw["depth_order_edges"])
                if _twin is not None and abs(_twin.det - 1.0) < 1e-6 \
                        and (_agree is None
                             or _agree[0] > r.depth_order[0]):
                    _xy, _ = _twin.project(_X)
                    _med = float(np.median(
                        np.linalg.norm(_x - _xy, axis=1))) if len(_X) \
                        else None
                    if _med is not None and _med <= _gate:
                        from dataclasses import replace as _dc_replace
                        r = _dc_replace(
                            r, accepted=True, pose=_twin,
                            depth_order=(_agree if _agree is not None
                                         else r.flipped_depth_order),
                            flipped_depth_order=r.depth_order,
                            reason="ok_twin_corrected")
            except Exception:
                pass
        if (not r.accepted and r.reason == "depth_order_inverted"
                and r.pose is not None
                and kw.get("depth_order_edges")):
            # [Build V] stored-view (pose=None) depth-order edges
            # are only meaningful near the stored viewpoint: past
            # ~80deg on a NON-PLANAR cloud the canonical ordering
            # anti-correlates with the query view and vetoes true
            # poses (COIL backside).  Retry once WITHOUT the edges
            # (every other gate re-checked inside verify_cloud);
            # planar clouds keep the edge discipline -- their
            # depth-sign ambiguity is the twin path's job above.
            try:
                _R0 = np.asarray(r.pose.R, float)
                # [Build W] explicit finite/proper guard on the
                # seed pose before trusting its angle for the retry.
                if not (np.all(np.isfinite(_R0))
                        and float(np.linalg.det(_R0)) > 0.0):
                    raise ValueError("seed pose not finite/proper")
                _ang80 = self._rot_angle(_R0, np.eye(3))
                _by8, _X8, _x8 = _corr_arrays(cloud, corr, kw)
                _nonplanar = False
                if _X8 is not None and len(_X8) >= 4:
                    _sv8 = np.linalg.svd(_X8 - _X8.mean(0),
                                         compute_uv=False)
                    _nonplanar = (len(_sv8) >= 3 and _sv8[0] > 0
                                  and _sv8[2] > 0.35 * _sv8[0])
                if _ang80 > math.radians(80.0) and _nonplanar:
                    _kw8 = dict(kw)
                    _kw8["depth_order_edges"] = ()
                    _r8 = verify_cloud(cloud, corr, **_kw8)
                    # [Build W] accept the retry only with a
                    # finite, proper (det>0) pose.
                    _R8 = (np.asarray(_r8.pose.R, float)
                           if _r8.pose is not None else None)
                    if (_r8.accepted and _R8 is not None
                            and np.all(np.isfinite(_R8))
                            and float(np.linalg.det(_R8)) > 0.0):
                        from dataclasses import replace as _dcr8
                        r = _dcr8(_r8,
                                  reason="ok_depth_order_dropped_gt80")
            except Exception:
                pass
        # [Build Z8a L12] cache the visibility witness from the
        # POST-TWIN result (twin correction above swaps pose and
        # depth-order fields; residuals/visibility are twin-
        # invariant, but the cached record is the returned one).
        # Identity = the staged view whose cloud was verified
        # (recorded in _build_inputs).  A pose whose median
        # residual fails the acceptance gate caches nothing.
        _oid = getattr(self, "_staged_object_id", None)
        if (_oid is not None and corr is not None and len(corr) >= 4
                and r.n_visible > 0
                and r.median_residual_px is not None
                and r.median_residual_px <= float(kw.get(
                    "accept_median_px", self.accept_median_px))):
            self._last_verify_result = (_oid, r)
        return r

    @staticmethod
    def _valid_rotation(R: Any) -> bool:
        """Proper-rotation check for caller poses [Build V]: finite,
        orthonormal, det=+1 (via camera_adapter.validate_rotation).
        Invalid caller rotations never become parallax anchors."""
        try:
            validate_rotation(R)
            return True
        except Exception:
            return False

    @staticmethod
    def _rot_angle(Ra: Any, Rb: Any) -> float:
        """Rotation angle (rad) of Ra @ Rb^T."""
        _dR = np.asarray(Ra, float) @ np.asarray(Rb, float).T
        return float(math.acos(max(-1.0, min(1.0,
                                             (float(np.trace(_dR)) - 1.0)
                                             / 2.0))))

    def _anchor_port(self, obs: PartObs, reasons: Sequence[str],
                     allow_3d: bool) -> AnchorResult:
        anchor = verify_anchor(
            self._verify_staged, self._build_inputs, self._refresh_2d,
            min_correspondences=self.min_correspondences,
            query_pm=self._pm, accept_median_px=self.accept_median_px)
        for r in reasons:
            self.counters["reasons"][str(r)] = \
                self.counters["reasons"].get(str(r), 0) + 1
        # [Build Z8a L12] stale witness dies before this frame's
        # verify runs (the cache is refilled inside _verify_staged
        # only on a gated-pass result).
        self._last_verify_result = None
        res = anchor(obs, list(reasons), bool(allow_3d))
        self.counters["anchor_status"][res.status.name] = \
            self.counters["anchor_status"].get(res.status.name, 0) + 1
        if res.status is Status.ACCEPTED:
            self._par_px = 0.0   # parallax now measured from this anchor
            # [Build V] reset only THIS part's caller-pose anchor
            # (one child's accept must not starve its siblings);
            # invalid rotations never become anchors.
            _Rc = getattr(self, "_cur_R", None)
            if _Rc is not None and self._valid_rotation(_Rc):
                if not isinstance(getattr(self, "_par_R_anchor", None),
                                  dict):
                    self._par_R_anchor = {}
                self._par_R_anchor[getattr(obs, "part_id", "part")] = \
                    np.array(_Rc, float).copy()
            if self.enable_stage2:
                self._retain_keyframe()
        return res

    def _build_inputs(self, obs: PartObs, reasons: Sequence[str],
                      allow_3d: bool):
        """(cloud, correspondences, depth_order_edges, inlier_ids) or None.

        Frame discipline: caller-supplied depths MUST belong to the
        previous map's view (recorded in ``_depths_view_id`` at lift
        time; `require_frame`); a mismatch -- including internally
        consistent but STALE depths -- aborts the 3D attempt (None ->
        adapter abstains/refreshes) instead of mixing frames.  The cloud is the best-aligned stored view's
        observable-depth places (canonical = that view's frame);
        correspondences come from the same-frame pass-1 cache.
        """
        if self._pm is None:
            return None
        if self._depths:
            try:
                require_frame(self._depths, self._depths_view_id)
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
        # [Build Z8a L12] identity of the view whose cloud is about
        # to be verified (consumed by _verify_staged's cache).
        self._staged_object_id = getattr(
            getattr(view, "places", None), "object_id", None)
        cloud: Dict[str, Tuple[float, float, float]] = {}
        if self.focal_px:
            # [Build R/Y] canonical cloud must be ONE frame
            # CONSISTENT WITH THE VERIFIER: verify_cloud projects
            # ORTHOGRAPHICALLY (weak perspective, fixed scale
            # f/_zbar; OrthographicPose.project), so the feed must
            # be the weak-perspective embedding
            # X=(u-cx0)*_zbar/f, Y=(v-cy0)*_zbar/f, Z=z, whose
            # identity reprojection is EXACT.  The previous
            # per-point perspective backprojection (u-cx0)*z/f
            # injected a radial error (u-cx0)*(z/_zbar-1) into
            # every point -- median_resid 4.6px at ZERO motion with
            # exact depths [Build Y repro, synthetic room] --
            # rejecting true anchors on deep-relief clouds.  Z
            # stays the metric depth for depth-order edges.
            # [Build S] image principal point, NOT the perception
            # centroid (an object-frame point that skewed every
            # unprojected ray).  Stored views carry no shape, so the
            # session image size stands in (same-sensor enrollment).
            if self._image is not None:
                _hh, _ww = self._image.shape[:2]
                cx0, cy0 = (_ww - 1) / 2.0, (_hh - 1) / 2.0
            else:
                cx0, cy0 = (float(view.places.centroid[0]),
                            float(view.places.centroid[1]))
            _obs_z = [float(p.z) for p in view.places.places
                      if p.observable_z]
            _zbar = float(np.mean(_obs_z)) if _obs_z else 0.0
            _zxy = _zbar if (_zbar > 0 and np.isfinite(_zbar)) else 1.0
            for p in view.places.places:
                if p.observable_z:
                    cloud[p.place_id] = (
                        (float(p.anchor[0]) - cx0) * _zxy / self.focal_px,
                        (float(p.anchor[1]) - cy0) * _zxy / self.focal_px,
                        float(p.z))
            # fixed POSITIVE scale f/Zbar: with scale=None the affine
            # estimator admits a negative-scale twin whose xy matches
            # but whose depth order inverts (false
            # depth_order_inverted rejections on true anchors).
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
        # [Build S] drop near-zero canonical-dz pairs: canonical
        # ordering is pose-invariant, but pairs with |dz| ~ 0 flip
        # arbitrarily under large relative rotation and only dilute
        # twin depth-order agreement (the >90deg staleness mode).
        _zs_cloud = np.array([v[2] for v in cloud.values()], float)
        _min_dz = 0.05 * float(np.ptp(_zs_cloud)) if len(_zs_cloud) else 0.0
        edges = cloud_depth_order_edges(cloud, pin_pairs, min_dz=_min_dz)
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
        # [Build V] hard cap: relief-scaled acceptance may never
        # exceed 8% of the stored view extent (p90 in
        # perspective_relief_px already removes single-pin blowups;
        # the cap bounds bulk-relief misestimates on deep clouds).
        _ext_v = float(view.places.extent)
        if np.isfinite(_ext_v) and _ext_v > 0:
            _relief = min(_relief, 0.08 * _ext_v)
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

        # [Build Z hook] opt-in ordinal depth-order edges (cue
        # fusion output in _ordinal_pairs, current-map place ids)
        # mapped into cloud ids; contradictions dropped inside.
        if self.allow_ordinal_depth_edges and getattr(self, "_ordinal_pairs", ()):
            _p2c = {cur: stored for stored, cur in corr.items()}
            edges = map_ordinal_edges_to_cloud(self._ordinal_pairs, _p2c, edges)
        return cloud, corr, edges, inlier_ids

    def _get_attn(self):
        #: [Build Z6] lazily-created MemoryAttention (keyframe bank
        #: + multi-cue verdicts). [Part 4] Z5 bundle sole path: the
        #: attention object always exists (the disabled-Z5 None
        #: return and every ``enable_z5_fixes`` gate are deleted).
        attn = getattr(self, "_attn", None)
        if attn is None:
            # [Build Z7b] borderline abstain band 0.04 around
            # tau_relax_median (library default stays 0.0 = disabled,
            # preserving the Z6 unit-test contract; the live runner
            # opts in).  Abstention never relaxes/vetoes on its own:
            # absence of evidence keeps the legacy coast.
            # [Build Z7f] freeze_min_info 1.8: the runner also opts
            # in to the bottom-up information-content floor for
            # slot-0 freezing (library default 0.0 = disabled),
            # with the audit's 3-frame coherent-prototype warm-up
            # (a single rich gated frame no longer freezes slot 0
            # permanently).  Evidence + rationale in AttentionConfig.
            attn = MemoryAttention(AttentionConfig(
                abstain_band=0.04, freeze_min_info=1.8,
                freeze_warmup_frames=3, freeze_proto_gate=15.0,
                freeze_min_enc_contrast=0.05))
            self._attn = attn
        return attn

    def _attn_verify_pm(self, pm):
        #: [Build Z6 memory-verified attention] multi-cue verdict
        #: of a place map against the keyframe bank (see
        #: p6ext/memory_attention.py for the combine rule and its
        #: trace calibration).  Abstains (action "abstain") when
        #: disabled, no bank yet, snapshot unusable, descriptor
        #: regime mismatch, or too few matched pairs/cues: absence
        #: of evidence never relaxes or vetoes on its own.
        attn = self._get_attn()
        if attn is None:
            verdict = AttentionVerdict(
                action="abstain", combined_score=None, median_score=None,
                reason="disabled")
            self.last_attention_verdict = verdict
            return verdict
        snap = try_snapshot(pm, bool(getattr(self, "_z5_pm_gated",
                                             False)), attn.cfg)
        verdict = attn.verify(snap)
        self.last_attention_verdict = verdict
        return verdict

    def _attn_obj(self, verdict, **kw):
        #: [Build Z6] _z5_obj diagnostics dict (legacy keys kept:
        #: "mem_score" now carries the multi-cue median).
        out = dict(kw)
        out["mem_score"] = verdict.median_score
        out["combined_score"] = verdict.combined_score
        out["attention_action"] = verdict.action
        out["attention_reason"] = verdict.reason
        out["kf_count"] = verdict.active_kf_count
        return out

    def _z4_motion_gate(self, caller_fg_mask):
        """[Build Z4 opt-in] (region, fg_mask, gate) concentrating
        tracked places on the confirmed moving foreground.

        Root causes addressed: (1) the tracked rebuild passed
        ``region=None`` so `build_place_map` computed its object
        frame over the FULL graph cloud and selected PLACE_TARGET
        sites on a regular lattice across the whole frame -- Pure
        Memory showed a uniform lattice, never the moving object.
        Here the EXISTING fovea machinery is reused:
        ``region=(cx, cy, extent)`` restricts anchors AND frame
        statistics at build time to the dominant robust foreground
        cluster (same median/p90 statistics as `object_frame`,
        padded by the previous support radius, aperture floored
        at 0.55x the legacy full-frame extent -- belief points
        cover only the MOVING part, so a pure-evidence disk
        degenerates to a few-px blob), and the belief bbox (+pad)
        restricts STRUCTURE annulus voting.  PLACE_MIN is never
        lowered: too few candidates inside -> the builder abstains
        and the call sites retry the legacy rebuild.

        (2) The belief itself intermittently captures frame-edge
        blanket tracks during camera pans (observed in the
        ungated lane too: cat1 t=32-35 bottom-edge, t=45-50
        corner cluster).  Gating on such a belief would zoom
        memory onto blanket.  Trust rules: centre moves require
        >=8 kept points; a candidate disk DISJOINT from the
        recent region is rejected (temporal continuity); while
        the belief is inactive the last region coasts but RELAXES
        back toward the full frame (~x1.15/frame) instead of
        persisting as a small stale disk.  Flag OFF (or a caller
        mask) -> (None, caller mask, False): legacy, bit-identical.
        """
        if caller_fg_mask is not None:
            # [Build Z9 Part 3] prompted enrollment: an explicit
            # caller mask gates candidates (gate=True;
            # build_place_map abstains below PLACE_MIN inside the
            # mask, never lowered) and the build stays
            # freeze-eligible: call sites count it gated via
            # ``region is None and not gate`` and the seed is armed
            # exactly like the active-belief branch below.  The
            # Z8d-era (None, mask, False) return made prompted
            # builds "ungated" (_z5_pm_gated=False), permanently
            # blocking freeze_anchor -- the fg_mask trap.
            # [Part 3b] v1-native gating: the v2 placemap fg_mask/
            # gate params are deleted, so the caller mask now
            # restricts the tracked build via ``region`` (the
            # surviving placemap mechanism -- anchors + frame
            # statistics inside the disk), with region statistics
            # mirroring the belief branch below (median centre,
            # r90 aperture + support pad, 0.55x max-extent floor).
            # A mask with <4 px yields region None (legacy full
            # build) rather than a fabricated disk.
            self._z5_seed_pending = True  # [Part 4] sole path
            _region = None
            _m = np.asarray(caller_fg_mask, bool)
            if _m.ndim == 2 and int(_m.sum()) >= 4:
                _ys, _xs = np.nonzero(_m)
                if len(_xs) > 4000:
                    _sel = np.linspace(0, len(_xs) - 1, 4000).astype(int)
                    _xs, _ys = _xs[_sel], _ys[_sel]
                _arr = np.c_[_xs, _ys].astype(float)
                _cmed = np.median(_arr, axis=0)
                _r90 = float(np.percentile(
                    np.linalg.norm(_arr - _cmed, axis=1), 90))
                if np.isfinite(_r90) and _r90 > 0.0:
                    _prev_sup = (float(getattr(
                        self._pm, "support_radius", 0.0) or 0.0)
                        if self._pm is not None else 0.0)
                    _ext = 2.0 * (_r90 + _prev_sup) * 1.1
                    _ext = max(_ext, 0.55 * float(
                        getattr(self, "_z4_max_extent", 0.0) or 0.0))
                    _region = (float(_cmed[0]), float(_cmed[1]),
                               float(_ext))
            return _region, caller_fg_mask, True
        # [Part 4] motion-gated places unconditional (early return deleted).
        self._z4_gate_calls = int(getattr(self, "_z4_gate_calls", 0)) + 1
        if self._pm is not None:
            _e = float(getattr(self._pm, "extent", 0.0) or 0.0)
            if _e > float(getattr(self, "_z4_max_extent", 0.0) or 0.0):
                self._z4_max_extent = _e
        _last = getattr(self, "_z4_last_region", None)
        _age = (self._z4_gate_calls - int(_last[1])) if _last else None
        # [Build Z9.5 F1 note] this reads the PREVIOUS frame's
        # belief (the current frame's belief is only computed at
        # the end of step_frame) -- causal by construction, and
        # self._pm here is likewise the t-1 map.  Both are stale
        # by one frame at most and only ever PROPOSE the gate
        # region; the caller-mask branch above is unaffected.
        bel = getattr(self, "last_top_down_belief", None)
        _pts = ()
        if bel is not None and getattr(bel, "active", False):
            _pts = tuple(getattr(bel, "expected_fg_points", ()) or ())
        if _pts:  # [Part 4] L9 static readmission sole path
            # [L9] confirmed split-child anchors join the belief
            # points (strict anti-echo: static_matched entries are
            # excluded by kind).  Live positions win; the frozen
            # split-frame "positions" are used ONLY when they were
            # frozen this very frame (ent frame == current view).
            _extra = []
            _live = getattr(self, "_positions2d", {}) or {}
            for _ent in (getattr(self, "_parts2d", {}) or {}).values():
                if not isinstance(_ent, dict) \
                        or _ent.get("kind") == "static_matched":
                    continue
                _frozen = ((_ent.get("positions", {}) or {})
                           if _ent.get("frame") == getattr(
                               self, "_cur_view_id", None) else {})
                for _tid2 in (_ent.get("tids", ()) or ()):
                    _p2 = _live.get(_tid2, _frozen.get(_tid2))
                    if _p2 is not None:
                        _extra.append(tuple(map(float, _p2)))
            if _extra:
                _pts = _pts + tuple(_extra)
        if not _pts:
            #: [Build Z5 pause persistence] during a motion pause the
            #: common-fate belief abstains although the object is
            #: still in place; the Z4 coast (<=20 calls, x1.07/call
            #: relaxation) expires mid-pause and the caller falls
            #: back to an ungated full-frame rebuild (the observed
            #: pause lattice).  Under Z5 the last accepted region
            #: persists for up to 90 gate calls with a slower
            #: x1.03/call relaxation; a genuine departure reactivates
            #: the belief elsewhere and (age > 20) the disjoint-jump
            #: rejection below no longer blocks recentring.
            #: [Part 4] Z5 coast sole path (90 calls, x1.03/call).
            _horizon = 90
            _rate = 1.03
            if _last is not None and _age is not None and _age <= _horizon:
                _reg = _last[0]
                _cap = 1.5 * float(getattr(self, "_z4_max_extent", 0.0)
                                   or 0.0)
                _ext = float(_reg[2]) * (_rate ** max(int(_age), 0))
                if _cap > 0:
                    _ext = min(_ext, _cap)
                _cx, _cy = float(_reg[0]), float(_reg[1])
                _verdict = None
                #: [Build Z6 memory-verified coast] the coasted
                #: region is held only while the current map
                #: still verifies against the keyframe bank
                #: (multi-cue median/mean rule; see
                #: p6ext/memory_attention.py).  A mismatch
                #: (subject settled elsewhere / false lock from
                #: a sway segment) relaxes IMMEDIATELY to an
                #: ungated rebuild instead of coasting a stale
                #: rectangle.  The stored region is CLEARED so
                #: later calls cannot resurrect it before the
                #: next motion seed.  Abstention (no bank yet /
                #: regime mismatch / too few pairs) keeps the
                #: legacy horizon coast: absence of evidence is
                #: never fabricated into a lock.
                _verdict = self._attn_verify_pm(
                    getattr(self, "_pm", None))
                if _verdict.action in ("relax", "veto"):
                    self._z4_last_region = None
                    self._z5_obj = self._attn_obj(
                        _verdict, region=_reg, call=int(_age),
                        mem_relax=True)
                    return None, None, False
                self._z5_obj = {"region": _reg, "call": int(_age),
                                "coast_extent": float(_ext),
                                "coast_centre": (_cx, _cy),
                                "mem_score": (_verdict.median_score
                                              if _verdict else None),
                                "combined_score": (
                                    _verdict.combined_score
                                    if _verdict else None),
                                "attention_action": (
                                    _verdict.action if _verdict else None),
                                "attention_reason": (
                                    _verdict.reason if _verdict else None),
                                "kf_count": (_verdict.active_kf_count
                                             if _verdict else 0)}
                return (float(_cx), float(_cy),
                        float(_ext)), None, False
            return None, None, False
        arr = np.asarray(_pts, float).reshape(-1, 2)
        if len(arr) >= 8:
            _sr0 = float(getattr(self._pm, "support_radius", 0.0)
                         or 0.0) if self._pm is not None else 0.0
            _keep = _robust_fg_keep(arr, _sr0)
            if _keep:
                arr = arr[np.asarray(_keep, int)]
        #: [Build Z6 memory-verified seeding] belief points
        #: alone can cover only the moving part (grooming paw),
        #: plunging the region centre and clipping the rest of
        #: the animal out of the place frame (cat1 t19: empty
        #: top of PURE MEMORY).  Union in current-map places
        #: verified against the keyframe bank so the seeded
        #: region covers the whole remembered subject; when
        #: memory does not verify, nothing is added (honest).
        _attn = self._get_attn()
        if _attn is not None and _attn.has_anchor:
            _snap = try_snapshot(getattr(self, "_pm", None),
                                 bool(getattr(self, "_z5_pm_gated",
                                              False)), _attn.cfg)
            _matched = _attn.matched_anchors(_snap)
            if _matched is not None and len(_matched):
                arr = np.vstack([arr, _matched])
        #: [Build Z5 border-strip rejection] camera pans drag
        #: blanket/floor tracks along the frame edges; those
        #: outliers inflate the r90 aperture (observed vertical
        #: sprawl).  Exclude points hugging the border from the
        #: region statistics when >= 8 interior points remain
        #: (a subject genuinely at the border keeps all points).
        _im = getattr(self, "_image", None)
        if _im is not None and _im.ndim >= 2:
            _h, _w = float(_im.shape[0]), float(_im.shape[1])
            _mx, _my = 0.02 * _w, 0.02 * _h
            _interior = ((arr[:, 0] >= _mx) & (arr[:, 0] <= _w - _mx)
                         & (arr[:, 1] >= _my)
                         & (arr[:, 1] <= _h - _my))
            if int(_interior.sum()) >= 8 and not bool(_interior.all()):
                arr = arr[_interior]
        if len(arr) < 4:
            return None, None, False
        _cmed = np.median(arr, axis=0)
        _c = _cmed
        if len(arr) < 8 and _last is not None:
            _c = np.array(_last[0][:2], float)
        _r = np.linalg.norm(arr - _cmed, axis=1)
        _r90 = float(np.percentile(_r, 90))
        if not np.isfinite(_r90) or _r90 <= 0.0:
            return None, None, False
        _prev_sup = (float(getattr(self._pm, "support_radius", 0.0)
                           or 0.0) if self._pm is not None else 0.0)
        _extent = 2.0 * (_r90 + _prev_sup) * 1.1
        _prev_reg = getattr(self, "_z4_region_extent", 0.0) or 0.0
        _extent = max(_extent, 0.5 * float(_prev_reg))
        _extent = max(_extent,
                      0.55 * float(getattr(self, "_z4_max_extent", 0.0)
                                   or 0.0))
        #: [Build Z5 aperture growth-rate limit] a one-frame false
        #: lock onto sprawled tracks must not blow the aperture
        #: open in a single update; growth is capped at x1.35 per
        #: accepted update (shrinkage stays unlimited for fast
        #: recovery).  The 0.55*max_extent floor still applies.
        _floor55 = 0.55 * float(getattr(self, "_z4_max_extent", 0.0)
                                or 0.0)
        # [Build Z8a L14] growth cap from the t-1 looming
        # witness (computed in _update_ordinal_cues AFTER this
        # gate runs on the previous frame; the gate therefore
        # reads last frame's rate -- one-frame lag is the
        # honest causal order).  Observable approach rate r ->
        # cap 1.20*exp(clip(r, 0, 0.5)) (a genuine 1.4x approach
        # at r=0.34 earns a 1.68 cap); computed-but-abstaining
        # -> 1.20 (constant-depth pans must not blow the
        # aperture open 1.35x per frame); never computed
        # (feature unused) -> legacy 1.35.  The witness gates
        # the REGION extent only -- never _staged_scale.
        _max_grow = 1.35
        _lm = getattr(self, "_last_looming", None)
        if _lm is not None:
            if getattr(_lm, "observable", False):
                _lrate = float((_lm.values or {}).get("rate", 0.0)
                               or 0.0)
                _max_grow = 1.20 * math.exp(
                    min(max(_lrate, 0.0), 0.5))
            else:
                _max_grow = 1.20
        _extent = min(_extent, max(_max_grow * float(_prev_reg),
                                   _floor55))
        self._z5_obj = {"region": (_c[0], _c[1], _extent),
                        "n_pts": int(len(arr))}
        if _last is not None and _age is not None and _age <= 20 \
                and len(arr) >= 8:
            _dist = float(np.linalg.norm(
                _c - np.array(_last[0][:2], float)))
            if _dist > 0.5 * (float(_last[0][2]) + _extent):
                return (float(_last[0][0]), float(_last[0][1]),
                        float(_last[0][2])), None, False
        self._z4_region_extent = float(_extent)
        region = (float(_c[0]), float(_c[1]), float(_extent))
        #: [Build Z6 memory-verified proposal] motion proposes,
        #: memory vetoes: if the current map already contradicts
        #: the keyframe bank at veto level (egregious multi-cue
        #: mismatch only; healthy proposals score well above,
        #: and abstention accepts) the seed is REJECTED: the
        #: previous region coasts on (or ungates) instead of
        #: being overwritten by a false lock (e.g. sway-parallax
        #: belief on background).  On acceptance the next fresh
        #: build is flagged as motion-seeded (anchor bootstrap
        #: / bank admission in `_update_ordinal_cues`); bank
        #: slot 0 is otherwise never updated, so it cannot
        #: ratchet with a lock.
        _attn = self._get_attn()
        _verdict = self._attn_verify_pm(getattr(self, "_pm", None))
        if _verdict.action == "veto":
            self._z5_obj = self._attn_obj(
                _verdict, region=region, n_pts=int(len(arr)),
                mem_reject=True)
            if _last is not None and _age is not None \
                    and _age <= _attn.cfg.coast_horizon_calls:
                return (float(_last[0][0]), float(_last[0][1]),
                        float(_last[0][2])), None, False
            return None, None, False
        self._z5_seed_pending = True
        self._z4_last_region = (region, self._z4_gate_calls)
        fgm = None
        _img = getattr(self, "_image", None)
        if _img is not None:
            #: [Build Z5] the STRUCTURE annulus mask is the fovea DISK
            #: itself (same disk ``_in_region`` uses), not the tiny
            #: few-point belief bbox: at the pinned enrollment support
            #: the annulus reaches well outside a 16x25px belief box,
            #: which starved outer-ring sectors to identically zero.
            _r2 = 0.5 * float(_extent)
            _yy, _xx = np.ogrid[:_img.shape[0], :_img.shape[1]]
            _m = ((_xx - float(_c[0])) ** 2
                  + (_yy - float(_c[1])) ** 2) <= _r2 * _r2
            if 0.02 <= float(_m.mean()) <= 0.85:
                fgm = _m
        # gate stays False: the region alone restricts candidates;
        # the mask only restricts STRUCTURE annulus voting.
        return region, fgm, False

    def _l8_interior_map(self):
        """[L8] enclosure interior map for tracked builds.

        [Part 4] unconditional, re-wired to the shared per-frame
        enclosure cache (``_frame_enc_map`` -> figure._enclosure_map:
        noise-floored p90-normalised luminance + pre-dilation chroma
        barrier + texture ridge).  The previous raw
        interior_field_for(luminance-only) field saturated at
        frac@1 = 0.80-0.82 on cluttered frames (interior/exterior
        contrast +0.11..0.15, IoU ~0.23 vs GT fg on dense_harness
        clutter); the enclosure map measures frac@1 = 0.000,
        contrast +0.32..0.46, IoU 0.39..0.55 on the same frames
        (clean frame IoU 0.90 vs 0.46).  Returns None when the
        current frame (``self._image``) is unavailable or the
        computation fails -- the placemap then abstains to
        figure_weight 1.0 on non-uniform borders, exactly like
        legacy."""
        try:
            _img = getattr(self, "_image", None)
            if _img is None:
                return None
            return self._frame_enc_map(np.asarray(_img))
        except Exception:
            return None

    def _refresh_2d(self, obs: PartObs) -> bool:
        """Tracked zero-Gabor rebuild; True iff a fresh map was built."""
        if self._prev_graph is None or self._image is None:
            return False
        if not self._positions2d or self._pm is None:
            return False
        # [Build X] preserve the caller's foreground mask and the
        # CURRENT frame's view_id: rebuilding unmasked under a stale
        # view_id overwrote the masked STRUCTURE v2 map and broke
        # same-frame reslice identity downstream.
        # [p6ext audit] reuse the step_frame primary gate result
        # for the same view: _z4_motion_gate increments
        # _z4_gate_calls (and ages regions), so a second call in
        # the same frame double-counts.
        _gc = getattr(self, "_z4_gate_cache", None)
        if _gc is not None and _gc[0] == getattr(
                self, "_cur_view_id", None):
            _region, _fgm, _gate = _gc[1]
        else:
            _region, _fgm, _gate = self._z4_motion_gate(
                self._frame_fg_mask)
        #: [Build Z5] pinned enrollment-scale pooling under the gate:
        #: candidate focusing must not rescale descriptor pooling.
        _pin = (float(getattr(self, "_z5_pin_support", 0) or 0) or None)
        # [L8] cluttered-border enclosure interior (opt-in; the
        # field internally derives its barrier from luminance/
        # chroma -- fine behind the default-False flag).
        _imap = self._l8_interior_map()  # [Part 4] unconditional L8
        pm, geoms, _reused = build_tracked_map(
            self._prev_graph, self._image, self._positions2d,
            view_id=(getattr(self, "_cur_view_id", None)
                     or self._pm.view_id),
            object_id=self._pm.object_id,
            prev_geoms=self._geoms,  # [Part 3] fg_mask/gate kwargs deleted with v2
            region=_region,
            support_radius=_pin, coverage_fill=True,
            interior_map=_imap,
            ego_sim=getattr(self, "_ego_sim_2d", None))  # [Part 4] Z5/L8 sole path
        # [Build Z9 Part 3] mask-gated prompted builds count gated
        _ungated_build = _region is None and not _gate
        if pm is None and _region is not None:
            # [Build Z4] documented fallback: a gated abstention
            # retries the legacy full-frame tracked build rather
            # than leaving a stale map (which starves cf/belief).
            pm, geoms, _reused = build_tracked_map(
                self._prev_graph, self._image, self._positions2d,
                view_id=(getattr(self, "_cur_view_id", None)
                         or self._pm.view_id),
                object_id=self._pm.object_id,
                prev_geoms=self._geoms,  # [Part 3] fg_mask kwarg deleted with v2
                support_radius=_pin, coverage_fill=True,
                interior_map=_imap,
                ego_sim=getattr(self, "_ego_sim_2d", None))  # [Part 4] Z5/L8 sole path
            _ungated_build = pm is not None
        if pm is None:
            return False
        if _ungated_build and getattr(self, "_z5_pin_support", None) is None:
            #: first un-gated build defines the enrollment scale
            #: (getattr-guarded: stub maps in unit tests may omit it)
            _sup = float(getattr(pm, "support_radius", 0.0) or 0.0)
            if _sup > 0.0:
                self._z5_pin_support = _sup
        # [p6ext audit] identity handover BEFORE the overwrite --
        # the step_frame primary build matches old->new places and
        # inherits track ids (match_pair + tracks.inherit); the
        # refresh path overwrote blindly, orphaning every tid.
        # getattr-guarded for stub maps without .places.
        _old_pm = self._pm
        if getattr(_old_pm, "places", None) \
                and getattr(pm, "places", None) \
                and self._geoms is not None and geoms is not None:
            try:
                _res = match_pair(_old_pm, pm, geoms_a=self._geoms,
                                  geoms_b=geoms, unified_fusion=False)
                self.tracks.inherit(list(_res["alignment"].pairs))
            except NoCorrespondence:
                pass
        self._pm, self._geoms = pm, geoms
        # [Build Z8a L12] a new query map invalidates any cached
        # visibility witness (it described the OLD map's pins).
        self._last_verify_result = None
        self._z5_pm_gated = not _ungated_build
        # [p6ext audit] refresh place->tid identity for the NEW map
        # (tracks.track_of -> caller LK tid, the namespace the
        # belief/cold-pool consumers read); previously the stale
        # bindings of the overwritten map survived the refresh.
        _lk_map = getattr(self, "_lk_by_track2d", {}) or {}
        _p2t: Dict[str, Any] = {}
        for _pl in (getattr(pm, "places", None) or ()):
            _tk = self.tracks.track_of(_pl.place_id)
            _lk = _lk_map.get(_tk) if _tk is not None else None
            if _lk is not None:
                _p2t[_pl.place_id] = _lk
        self._last_place_to_tid = _p2t
        # [Build Z hook] refresh tid->place association for the
        # opt-in cue paths only (default OFF: _head_pid_by_tid
        # untouched, behaviour bit-identical).
        if (self.enable_ego_gate or self.enable_rigidity_2d
                or self.allow_ordinal_depth_edges) and self._positions2d:
            self._head_pid_by_tid.update(
                nearest_place_by_tid(pm, self._positions2d))
        return True

    def _update_ordinal_cues(self, prev_pos, cur_pos,
                             bg_tracks=None) -> None:
        """[Build Z2] fuse live ordinal cues into _ordinal_pairs.

        Runs only on a CURRENT-frame map (pm.view_id == _cur_view_id);
        stale/no map resets the pairs to () -- never emits edges for
        places that are not this frame's.  Fusion respects
        ``ablate_cues``.  Everything here is diagnostics plus (when
        ``allow_ordinal_depth_edges``) verification edges -- never
        L5 Evidence.
        """
        self._ordinal_pairs = ()
        self.last_ordinal_conf = {}
        self.last_cue_results = ()
        self.last_dorsal_scene = None
        self.last_common_fate = None
        pm = self._pm
        if pm is None or pm.view_id != getattr(self, "_cur_view_id", None):
            # [Build Z7f audit fix] a stale/absent map must not leave
            # last frame's place->tid identity lying around for the
            # figure cold pool to consume unfiltered.
            self._last_place_to_tid = {}
            return
        # track ages (occlusion accretion): survivors +1, dead pruned
        self._track_age = {t: int(self._track_age.get(t, 0)) + 1
                           for t in cur_pos}
        # tid -> place_id for the CURRENT map.  [Build Z3 fix for
        # common-fate starvation: cat1 linked only 0-8 of ~70 fg
        # tracks at the old 2px neighbourhood] the primary link is
        # IDENTITY: pm place -> TrackIDMap tid -> caller LK tid
        # (recorded at assembly), which does not depend on anchor
        # proximity at all.  Geometry fallback links the rest by
        # nearest Phase-A PREDICTED position within a support-capped
        # tolerance; _head_pid_by_tid (depth-anchored) still wins.
        pid_by_tid = {}
        _lk_map = getattr(self, "_lk_by_track2d", {}) or {}
        for _pl in pm.places:
            _tk = self.tracks.track_of(_pl.place_id)
            _lk = _lk_map.get(_tk) if _tk is not None else None
            if _lk is not None:
                pid_by_tid[_lk] = _pl.place_id
        _sup = float(getattr(pm, "support_radius", 0.0) or 0.0)
        _max_px = max(2.0, min(_sup, 12.0)) if _sup > 0 else 2.0
        try:
            _near = nearest_place_by_tid(
                pm, getattr(self, "_pred2d", {}) or cur_pos,
                max_px=_max_px)
        except Exception:
            _near = {}
        for _tid, _pid in _near.items():
            pid_by_tid.setdefault(_tid, _pid)
        pid_by_tid.update(getattr(self, "_head_pid_by_tid", {}) or {})
        place_to_tid = {}
        for _tid, _pid in pid_by_tid.items():
            place_to_tid.setdefault(_pid, _tid)
        self._last_place_to_tid = dict(place_to_tid)
        #: [Build Z6] keyframe-bank maintenance on each new gated
        #: build (identity change): slot 0 freezes from the first
        #: motion-seeded gated build after start-up and is never
        #: overwritten (a rolling reference would ratchet along
        #: with a false lock); later gated builds are admission-
        #: tested (clearly verified + sufficiently distinct, see
        #: MemoryAttention.consider_admission) so genuine pose
        #: changes earn their own keyframe while sway/drift frames
        #: never enter.  The seed flag is consumed by the first
        #: build that follows it (gated, or the ungated retry --
        #: only a gated build may anchor, matching the descriptor
        #: regime the scores compare against).
        _pm_now = getattr(self, "_pm", None)
        if _pm_now is not None and id(_pm_now) != int(
                getattr(self, "_z5_ref_pm", 0) or 0):
            self._z5_ref_pm = id(_pm_now)
            _attn = self._get_attn()
            # [Build Z7g bug #5] an ungated build before slot 0
            # freezes resets the warm-up streak (consecutive
            # gated frames only).
            if _attn is not None and not _attn.has_anchor \
                    and not getattr(self, "_z5_pm_gated", False):
                _attn.note_ungated_frame()
            if _attn is not None and getattr(
                    self, "_z5_pm_gated", False):
                _snap = try_snapshot(_pm_now, True, _attn.cfg)
                if _snap is not None:
                    if not _attn.has_anchor:
                        # [Build Z9 Part 3] unprompted slot-0
                        # discipline: while no caller prompt is
                        # present, a present-but-inactive top-down
                        # belief (no clean fg witness this frame)
                        # resets the warm-up streak exactly like an
                        # ungated frame, so slot 0 can never freeze
                        # on a merely textured/enclosed coast-gated
                        # build carried over an inactive gap.  A
                        # missing belief attribute (synthetic
                        # harnesses stubbing runner internals)
                        # keeps the legacy behaviour.  No new
                        # threshold: the witness is the belief's
                        # existing boolean.
                        _belw = getattr(self, "last_top_down_belief",
                                        None)
                        if getattr(self, "_frame_fg_mask", None) is None \
                                and _belw is not None \
                                and not getattr(_belw, "active", False):
                            _attn.note_ungated_frame()
                            self._freeze_deferred_no_witness = int(
                                getattr(self,
                                        "_freeze_deferred_no_witness",
                                        0) or 0) + 1
                        elif getattr(self, "_z5_seed_pending", False):
                            # [Build Z8d L7] pre-pop enclosure
                            # witness on THIS frame's enc_map
                            # (computed once per frame, cached for
                            # _update_figure_gain; never stale t-1,
                            # never F-mask enc-delta -- no figure
                            # mask exists yet at first freeze).
                            # [L7 audit fix 3] capture the freeze:
                            # the end-of-frame tick must not age
                            # slot 0 on the frame it froze.
                            # [Part 4] fg-motion rescue unconditional;
                            # border_frac + median_reg (L5c) guards DELETED.
                            if _attn.freeze_anchor(
                                    _snap,
                                    enc_contrast=self._freeze_enc_contrast(
                                        _snap),
                                    fg_motion_frac=self._freeze_fg_motion_frac(
                                        _snap, prev_pos=prev_pos,
                                        cur_pos=cur_pos)):
                                self._l7_slot0_frozen_now = True
                    else:
                        _attn.consider_admission(_snap)
                    # [Build Z7f] expose freeze-guard observability
                    # (last candidate richness + deferral count) on
                    # the runner for stats/sheets; purely read-only.
                    self._freeze_info = getattr(
                        _attn, "last_freeze_info", None)
                    self._freeze_deferred = int(
                        getattr(_attn, "deferred_low_info", 0) or 0)
                    self._freeze_enc = getattr(
                        _attn, "last_freeze_enc", None)
                    self._freeze_enc_deferred = int(
                        getattr(_attn, "deferred_low_enc", 0) or 0)
            if getattr(self, "_z5_seed_pending", False):
                self._z5_seed_pending = False
        # raw per-place displacements by persistent track id
        disp = {}
        for _pid, _tid in place_to_tid.items():
            if _tid in prev_pos and _tid in cur_pos:
                disp[_pid] = (float(cur_pos[_tid][0] - prev_pos[_tid][0]),
                              float(cur_pos[_tid][1] - prev_pos[_tid][1]))
        # [Build Z8a L1] static background tracks join the raw
        # dispatch as labelled-background witnesses ONLY.  Bg rows
        # carry no tracked_ids (API contract), so each is mapped to
        # the nearest UNCLAIMED place at its previous position
        # (within _max_px; places already claimed by fg tracks are
        # excluded, one place per bg row).  They feed the parallax
        # static set with fg_weight exactly 0.0 below -- and NEVER
        # enter _positions2d, Tracks, rigidity_2d_test or fg seeds:
        # the ego witness stays independent of the tracked set.
        _bg_pids = set()
        _bg_tracks = bg_tracks if bg_tracks is not None else getattr(
            self, "_last_bg_tracks", None)
        if _bg_tracks:
            try:
                _bp = np.asarray(_bg_tracks[0], float)
                _bc = np.asarray(_bg_tracks[1], float)
                _bm = np.asarray(_bg_tracks[2], bool)
                _claimed = set(place_to_tid)
                _anchors = [(p.place_id, np.asarray(p.anchor, float))
                            for p in pm.places
                            if p.place_id not in _claimed]
                for _bi in np.flatnonzero(_bm):
                    if _bi >= len(_bp) or _bi >= len(_bc):
                        continue
                    _pv, _cv = _bp[_bi], _bc[_bi]
                    if not (np.isfinite(_pv).all()
                            and np.isfinite(_cv).all()):
                        continue
                    # [Build Z8a.1 #3] PlaceMap anchors are
                    # CURRENT-frame positions: match on _cv
                    # (cur_xy), not _pv (prev_xy).  An 8px pan made
                    # every true background place sit 8px from its
                    # t-1 anchor, so prev-matching fired with an
                    # interlopers' displacement (measured in the
                    # Z8a.1 unit test).
                    _best, _bd = None, None
                    for _pid2, _anc in _anchors:
                        if _pid2 in _bg_pids:
                            continue
                        _d2 = float(np.linalg.norm(_anc - _cv))
                        if _bd is None or _d2 < _bd:
                            _best, _bd = _pid2, _d2
                    if _best is not None and _bd <= _max_px:
                        disp[_best] = (float(_cv[0] - _pv[0]),
                                       float(_cv[1] - _pv[1]))
                        _bg_pids.add(_best)
            except Exception:
                pass
        field = _dorsal.tracked(pm, disp)
        ego_obs = getattr(self, "last_ego_obs", None)
        scene = None
        fg_weights = None
        results = []
        # [Build Z8a.1 #2] common_fate DECOUPLED from drift_valid:
        # drift_valid stays False under TRANSLATION_PARALLAX (the
        # drift residual remains abstained), but common_fate runs
        # on the planar/2D fallback transform (ego_transform=None
        # -> identity inside common_fate_fg_weights).  Under
        # TRANSLATION_PARALLAX the caller passes the real
        # transform_2d when present -- the parallax it cannot
        # model reads as residual motion, which is exactly the
        # foreground signal.  Zero frames lose common_fate vs Z7h.
        _cf_ok = ego_obs is not None
        if _cf_ok:
            # [Build Z3 grouping channel] an active belief seeds
            # prev_fg_weights for its labelled tids (object survives
            # brief pauses/occlusions); ablatable via "grouping".
            # [Build Z9.5 F14] _cf_weights is keyed by PERSISTENT
            # track id (place_ids churn every rebuild); convert to
            # this frame's place_ids for the dorsal consumer.
            _seed_w = {}
            _cf_stored = getattr(self, "_cf_weights", {}) or {}
            for _pid2, _tid2 in place_to_tid.items():
                if _tid2 in _cf_stored:
                    _seed_w[_pid2] = float(_cf_stored[_tid2])
            _td2 = getattr(self, "last_top_down_belief", None)
            if (getattr(self, "enable_top_down_feedback", False)
                    and _td2 is not None and _td2.active
                    and "grouping" not in getattr(
                        self, "ablate_top_down", frozenset())):
                _labs = getattr(_td2, "part_labels", {}) or {}
                for _pid2, _tid2 in place_to_tid.items():
                    if _tid2 in _labs:
                        _seed_w[_pid2] = max(float(_seed_w.get(_pid2, 0.0)),
                                             0.9)
            _cf_tf = None
            if getattr(ego_obs, "drift_valid", False):
                _cf_tf = getattr(ego_obs, "transform_2d", None)
            elif getattr(ego_obs, "regime", None) is EgoRegime.TRANSLATION_PARALLAX:
                _cf_tf = getattr(ego_obs, "transform_2d", None)
            cf, cf_scene, _sock = _dorsal.common_fate_fg_weights(
                pm, prev_pos, cur_pos, place_to_tid,
                ego_transform=_cf_tf,
                prev_fg_weights=_seed_w,
                )  # [Part 4] cf smoothing sole path
            self.last_common_fate = cf
            # [Build Z9.5 F14] persist by track_id via place_to_tid;
            # tids absent this frame are pruned (not carried).
            self._cf_weights = {
                place_to_tid[_pid]: float(_w)
                for _pid, _w in (cf.place_weights or {}).items()
                if _pid in place_to_tid}
            results.append(cf)
            if cf.observable:
                fg_weights = cf.place_weights
                scene = cf_scene
        # motion parallax on RAW flow (TRANSLATION_PARALLAX only;
        # UNOBSERVABLE when the ego gate is off)
        if self.enable_ego_gate and ego_obs is not None:
            regime = ego_obs
        else:
            regime = EgoRegime.UNOBSERVABLE
        if getattr(regime, "regime", regime) is EgoRegime.TRANSLATION_PARALLAX:
            gm = _dorsal.dominant(pm, field)
        else:
            gm = _dorsal.GlobalMotion(pm.centroid)
        # [Build Z8a L1] parallax static-set weights, explicit:
        # foreground places take their common-fate weight (else
        # 1.0 -- moving until proven still); mapped background
        # places are exactly 0.0.  motion_parallax_order keeps
        # only samples with weight <= 0.5, i.e. the static set is
        # now the labelled background, not "everything unweighted".
        _par_w = {}
        for _pid in disp:
            if _pid in _bg_pids:
                _par_w[_pid] = 0.0
            elif fg_weights and _pid in fg_weights:
                _par_w[_pid] = float(fg_weights[_pid])
            else:
                _par_w[_pid] = 1.0
        results.append(_dorsal.motion_parallax_order(
            pm, field, gm, regime, fg_weights=_par_w))
        # a dorsal scene feeds occlusion accretion when the
        # common-fate path did not already produce one
        if scene is None and \
                sum(1 for s_ in field.samples if s_.observable) >= 6:
            try:
                scene = _dorsal.analyze(
                    pm, field,
                    )  # [Part 4] dorsal smoothing sole path
            except Exception:
                scene = None
        self.last_dorsal_scene = scene
        # [Build Z8a L14] looming witness over FOREGROUND places
        # only -- background flow must never drown the foreground
        # approach signal, and ego is subtracted exactly once:
        # cf_scene residuals already had s*R@prev+t removed inside
        # common_fate_fg_weights, so ego_regime=None there; the raw
        # fg-only field instead gets ego_obs (its PLANAR_2D scale
        # is subtracted inside looming_scale_cue).  pm.extent is
        # the extent definition on BOTH frames (prev stored below).
        # The witness only caps the NEXT frame's gate aperture --
        # it is never written into _staged_scale or tracks.
        # [Part 4] looming witness unconditional (motion-gated places sole path).
        try:
            if scene is not None and fg_weights is not None \
                    and float(getattr(getattr(scene, "global_motion", None),
                                      "confidence", 0.0) or 0.0) > 0:
                # [Part 4] cf smoothing can leave cf_scene without
                # observable global motion; then fall through to the
                # fg-only raw field below instead of abstaining.
                _loom = _dorsal.looming_scale_cue(
                    pm, scene,
                    prev_extent=getattr(
                        self, "_prev_looming_extent", None),
                    ego_regime=None)
            else:
                _fg_field = _dorsal.tracked(
                    pm, {k: v for k, v in disp.items()
                         if k not in _bg_pids})
                _loom_scene = None
                if sum(1 for s_ in _fg_field.samples
                       if s_.observable) >= 6:
                    _loom_scene = _dorsal.analyze(
                        pm, _fg_field,
                        )  # [Part 4] dorsal smoothing sole path
                _loom = _dorsal.looming_scale_cue(
                    pm, _loom_scene,
                    prev_extent=getattr(
                        self, "_prev_looming_extent", None),
                    ego_regime=ego_obs)
            self._last_looming = _loom
        except Exception:
            self._last_looming = None
        self._prev_looming_extent = float(
            getattr(pm, "extent", 0.0) or 0.0)
        geoms = self._geoms if isinstance(self._geoms, dict) else {}
        boundary = geoms.get("BOUNDARY")
        # verified in-repo border_own sign: positive = owner/figure
        results.append(_dorsal.occlusion_order_cue(
            pm, boundary, scene=scene, track_ages=dict(self._track_age),
            place_to_track=place_to_tid, bo_sign=+1,
            max_edge_px=(2.0 * float(getattr(pm, "support_radius", 0.0)
                                     or 0.0)
                         if float(getattr(pm, "support_radius", 0.0)
                                  or 0.0) > 0 else None)))  # [Part 4] local ordinal unconditional
        # verified in-repo surface bands: 0=finest, 2=coarsest
        _ch, _summ, _tex = extract_form_cues(
            pm, geoms, surface_convention=(0, 2, True))
        self.last_form_summary = _summ
        if _tex:
            # cue confidence = SURFACE channel coverage confidence
            # (extract_form_cues' designed confidence); per-edge
            # confidences already carry edge strength, so a mean-edge
            # cue confidence would double-shrink them in fusion.
            _tex_conf = 0.0
            if isinstance(_ch, dict):
                _tex_conf = float(_ch.get("SURFACE", {}).get(
                    "confidence", 0.0) or 0.0)
            results.append(_dorsal.CueResult(
                "texture_gradient", True, _tex_conf, "ok",
                ordinal_edges=tuple(_dorsal.OrdinalEdge(
                    n_, f_, "texture_gradient", float(c_), float(m_))
                    for n_, f_, c_, m_ in _tex)))
        else:
            _why = ""
            if isinstance(_ch, dict):
                _why = str(_ch.get("SURFACE", {}).get(
                    "texture_order_reason", "") or "")
            results.append(_dorsal.CueResult(
                "texture_gradient", False, 0.0,
                _why if _why not in ("", "ok") else "no_texture_gradient"))
        self.last_cue_results = tuple(results)
        # [Build Z8a L2a] per-cue provenance: ordinal edge count
        # per source cue (0 when that cue abstains this frame);
        # surfaced in frame_log/stats so a resolved DAG edge can
        # always be traced to its originating specialist.
        self.last_cue_edge_counts = {
            str(getattr(r, "source_cue", "?")): int(len(
                getattr(r, "ordinal_edges", ()) or ()))
            for r in results}
        pairs, conf = _dorsal.resolve_depth_order_edges(
            results,
            ablate_cues=frozenset(getattr(self, "ablate_cues", frozenset())))
        self._ordinal_pairs = tuple(pairs)
        self.last_ordinal_conf = dict(conf)
        # [Build Z3] diagnostic: do depth-anchored correspondences
        # respect the fused ordinal pairs?  (never gates anything)
        _hz = getattr(self, "_head_z_by_tid", {}) or {}
        _hp = getattr(self, "_head_pid_by_tid", {}) or {}
        _z_by_place = {_hp[_t]: _hz[_t] for _t in _hp if _t in _hz}
        self.last_ordinal_consistency = ordinal_depth_agreement(
            self._ordinal_pairs, _z_by_place)

    # ---------------------------------------------- [Build Z3] 2D splits
    def _register_split_2d(self, part_id, labels, ids, now):
        """Register 2 pose-less child parts mirroring _stage2_split's
        naming ("<part>:a"/"<part>:b") without requiring observable_z."""
        children = []
        for k, suffix in ((0, "a"), (1, "b")):
            ctids = [t for t in ids if labels.get(t) == k]
            if len(ctids) < 3:
                continue
            cid = "%s:%s" % (part_id, suffix)
            self._parts2d[cid] = {
                "parent": part_id, "tids": list(ctids),
                "positions": {t: tuple(map(float, now[t]))
                              for t in ctids if t in now},
                "frame": getattr(self, "_cur_view_id", None)}
            children.append(cid)
        if len(children) == 2:
            self._split_children2d[part_id] = children
            self.stage2_log.append(
                {"kind": "split_2d", "part": part_id,
                 "children": list(children),
                 "view": getattr(self, "_cur_view_id", None)})
        return children

    def _part_label_for_tid(self, tid):
        for cid, ent in (getattr(self, "_parts2d", {}) or {}).items():
            if tid in (ent.get("tids", ()) or ()):
                return cid
        # [Build Z8d L9] a track sitting on a bank-matched static
        # place inside F keeps the part association through a
        # brief fg lapse (label only; no TTL effect).
        _pos_sm = (getattr(self, "_positions2d", {}) or {}).get(tid)
        if _pos_sm is not None:
            for _ent in (getattr(self, "_parts2d", {}) or {}).values():
                if _ent.get("kind") != "static_matched":
                    continue
                _pts_sm = _ent.get("points") or ()
                if not len(_pts_sm):
                    continue
                try:
                    if float(np.min(np.linalg.norm(
                            np.asarray(_pts_sm, float)
                            - np.asarray(_pos_sm, float), axis=1))) <= 4.0:
                        return str(_ent.get("parent")
                                   or getattr(self, "_cur_part_id",
                                              "part"))
                except Exception:
                    continue
        return str(getattr(self, "_cur_part_id", "part"))

    # ------------------------------------------- [Build Z3] top-down belief
    def _decay_top_down(self):
        """Decay the stored belief at frame start (flag-gated): x0.7
        per unconfirmed frame, forced inactive at confidence < 0.6 or
        after 3 consecutive unconfirmed frames (sanitized: no stale
        suppression/points/labels persist while inactive)."""
        if not getattr(self, "enable_top_down_feedback", False):
            return
        b = getattr(self, "last_top_down_belief", None)
        if b is None:
            self.last_top_down_belief = TopDownBelief()
            return
        if getattr(self, "_td_confirmed", False):
            return
        if not (b.confidence > 0 or b.active):
            return
        conf = float(b.confidence) * 0.7
        self._td_stale = int(getattr(self, "_td_stale", 0)) + 1
        active = bool(conf >= 0.6 and self._td_stale < 3)
        if b.active and not active:
            self.top_down_decay_events += 1
        self.last_top_down_belief = TopDownBelief(
            active=active, source=b.source, object_id=b.object_id,
            confidence=float(np.clip(conf, 0.0, 1.0)),
            expected_fg_points=b.expected_fg_points if active else (),
            expected_fg_bbox=b.expected_fg_bbox if active else None,
            part_labels=dict(b.part_labels or {}) if active else {},
            suppress_from_ego=tuple(b.suppress_from_ego or ()) if active
            else ())

    def _update_top_down_belief(self):
        """Rebuild the belief at frame end from CONFIRMED evidence
        only (common-fate observable, or rigidity2d observable, or
        verified 3D evidence).  Unconfirmed frames keep the decayed
        belief (decayed at the next frame's start)."""
        if not getattr(self, "enable_top_down_feedback", False):
            return
        cf = getattr(self, "last_common_fate", None)
        rig = getattr(self, "last_rigidity_2d", None)
        cf_ok = bool(cf is not None and cf.observable)
        rig_ok = bool(rig is not None and rig.observable)
        confirmed = cf_ok or rig_ok
        self._td_confirmed = bool(confirmed)
        if not confirmed:
            return
        weights_tid = {}
        if cf_ok:
            p2t = getattr(self, "_last_place_to_tid", {}) or {}
            for pid, w in (cf.place_weights or {}).items():
                t = p2t.get(pid)
                if t is not None:
                    weights_tid[t] = float(w)
        fg_tids = sorted([t for t, w in weights_tid.items() if w >= 0.5],
                         key=str)
        if not fg_tids:
            fg_tids = list(getattr(self, "_positions2d", {}) or {})
        pts = tuple(tuple(map(float, self._positions2d[t]))
                    for t in fg_tids if t in self._positions2d)
        if pts:  # [Part 4] robust belief bbox unconditional
            # [Build Z4 opt-in] keep only the dominant connected
            # foreground cluster (stray high-weight background
            # tracks drop out) and trim the bbox robustly.
            _live = [t for t in fg_tids if t in self._positions2d]
            _keep = _robust_fg_keep(
                pts, float(getattr(self._pm, "support_radius", 0.0)
                           or 0.0) if self._pm is not None else 0.0)
            if _keep:
                fg_tids = [_live[i] for i in _keep]
                pts = tuple(pts[i] for i in _keep)
        bbox = None
        if pts:
            arr = np.array(pts, float)
            if len(arr) >= 20:  # [Part 4] percentile trim unconditional
                _lo = np.percentile(arr, 5, axis=0)
                _hi = np.percentile(arr, 95, axis=0)
                bbox = (float(_lo[0]), float(_lo[1]),
                        float(_hi[0]), float(_hi[1]))
            else:
                bbox = (float(arr[:, 0].min()), float(arr[:, 1].min()),
                        float(arr[:, 0].max()), float(arr[:, 1].max()))
        conf = 0.0
        if cf_ok:
            fg_frac = (sum(1 for w in weights_tid.values() if w >= 0.5)
                       / max(len(weights_tid), 1))
            conf = max(float(cf.confidence), float(fg_frac))
        # [p6ext audit] LIVE evidence only: n_total counts archived
        # segments too, so an emptied live log still claimed
        # 3d_verified on stale history.
        if getattr(self, "evidence", None) is not None \
                and len(getattr(self.evidence, "log", ()) or ()) > 0:
            source = "3d_verified"
            conf = max(conf, 0.85)
        elif cf_ok:
            source = "2d_common_fate"
        else:
            source = "abstain"
            conf = 0.0
        active = bool(conf >= 0.6 and pts)
        labels = ({t: self._part_label_for_tid(t) for t in fg_tids}
                  if active else {})
        self.last_top_down_belief = TopDownBelief(
            active=active, source=source,
            object_id=(self._pm.object_id if self._pm is not None
                       else str(getattr(self, "_cur_part_id", "part"))),
            confidence=float(np.clip(conf, 0.0, 1.0)),
            expected_fg_points=pts if active else (),
            expected_fg_bbox=bbox if active else None,
            part_labels=labels,
            suppress_from_ego=tuple(fg_tids) if active else ())
        self._td_stale = 0

    # --------------------------------------- [Build Z3] internal video depth
    def _video_depth_build(self):
        """End-of-frame internal lifting for the NEXT frame.

        Window of the last <=3 current PlaceMaps with real caller
        poses; orbit_depth on each window pair reframed into the
        current frame, fused per current place.  Ortho px depths are
        converted with the caller-supplied metric anchor
        (``ref_dist`` mean range + ``focal_px`` scale); without poses
        abstains "no_camera_pose", without scale "no_metric_scale".
        Pending depths are consumed next frame exactly like
        caller-supplied depths (epoch-gated by require_frame)."""
        self.last_video_depths = 0
        if not getattr(self, "enable_video_depth_build", False):
            return
        pm = self._pm
        R = getattr(self, "_cur_R", None)
        if pm is None or pm.view_id != getattr(self, "_cur_view_id", None):
            self.video_depth_abstain = "no_current_map"
            return
        if R is None or not self._valid_rotation(R):
            self.video_depth_abstain = "no_camera_pose"
            return
        if not self.focal_px or not getattr(self, "_cur_ref_dist", None):
            self.video_depth_abstain = "no_metric_scale"
            return
        if not self._video_window or self._video_window[-1][0] is not pm:
            self._video_window.append(
                (pm, np.array(R, float), float(self._cur_ref_dist)))
        if len(self._video_window) < 2:
            self.video_depth_abstain = "insufficient_window"
            return
        pm_cur, R_cur, refd = self._video_window[-1]
        cur_ids = {p.place_id for p in pm_cur.places}
        sigma_px = float(self.controller.sigma)
        obs_by_pid = {}
        for pm_a, R_a, _rd in list(self._video_window)[:-1]:
            try:
                align = match_pair(pm_a, pm_cur,
                                   unified_fusion=False)["alignment"]
            except (NoCorrespondence, ValueError,
                    np.linalg.LinAlgError):
                continue
            pairs = dict(align.pairs)
            try:
                _lifted_a, depths_a, _meta = _dorsal.orbit_depth(
                    pm_a, pm_cur, align, R_a, R_cur, sigma_px=sigma_px)
            except (NoCorrespondence, ValueError,
                    np.linalg.LinAlgError):
                continue
            by_a = {p.place_id: p for p in pm_a.places}
            for dep in depths_a:
                if not dep.observable:
                    continue
                cur_pid = pairs.get(dep.place_id)
                pa = by_a.get(dep.place_id)
                if cur_pid is None or cur_pid not in cur_ids or pa is None:
                    continue
                try:
                    ob = _bundle3d.reframe_depth(
                        dep, pa.anchor, pm_a.centroid, R_a, R_cur,
                        sigma_px=sigma_px)
                    ob = copy.copy(ob)
                    object.__setattr__(ob, "place_id", cur_pid)
                except (NoCorrespondence, ValueError,
                        np.linalg.LinAlgError):
                    continue
                obs_by_pid.setdefault(cur_pid, []).append(ob)
        if not obs_by_pid:
            self.video_depth_abstain = "no_observable_depth"
            return
        scale = float(refd) / float(self.focal_px)
        pending = []
        for pid, obs in obs_by_pid.items():
            try:
                point, cov = _bundle3d.fuse_chained_points(obs)
            except (NoCorrespondence, ValueError,
                    np.linalg.LinAlgError):
                continue
            sig = abs(scale) * float(np.sqrt(max(float(cov[2][2]), 0.0)))
            pending.append(_dorsal.Depth(
                pid, z=float(refd + float(point[2]) * scale),
                sigma_z=float(max(sig, 1e-6)), rigidity_err=0.0,
                observable=True, reason="video_depth_build",
                frame_view_id=pm_cur.view_id))
        if not pending:
            self.video_depth_abstain = "fuse_abstain"
            return
        self._pending_video_depths = tuple(pending)
        self.last_video_depths = len(pending)
        self.video_depth_abstain = "ok"

    # ------------------------------------------ [Build Z3] 2.5D object model
    def _build_object_model_2d(self):
        if not (getattr(self, "allow_ordinal_depth_edges", False)
                or getattr(self, "enable_rigidity_2d", False)):
            self.last_object_model_2d = None
            return
        pm = self._pm
        cf = getattr(self, "last_common_fate", None)
        weights = dict(cf.place_weights or {}) if cf is not None else {}
        bbox = None
        if pm is not None and weights:
            anchors = {p.place_id: p.anchor for p in pm.places}
            pts = [anchors[pid] for pid, w in weights.items()
                   if w >= 0.5 and pid in anchors]
            if pts:
                arr = np.array(pts, float)
                bbox = (float(arr[:, 0].min()), float(arr[:, 1].min()),
                        float(arr[:, 0].max()), float(arr[:, 1].max()))
        self.last_object_model_2d = ObjectModel2D(
            object_id=(pm.object_id if pm is not None
                       else str(getattr(self, "_cur_part_id", "part"))),
            parts=tuple(sorted((getattr(self, "_parts2d", {})
                                or {}).keys())),
            graph_2d=getattr(self, "last_graph_2d", None),
            ordinal_pairs=tuple(getattr(self, "_ordinal_pairs", ()) or ()),
            ordinal_confidence=dict(
                getattr(self, "last_ordinal_conf", {}) or {}),
            fg_weights=weights, fg_bbox=bbox,
            form_summary=getattr(self, "last_form_summary", None))

    def _reinit(self, reason: str) -> None:
        # [Build W] archive (do not wipe) the finalized evidence
        # segment: totals() keeps pre-reinit observations while all
        # transient tracking/part geometry below resets clean, so
        # recycled track/part ids inherit zero stale state.
        self.evidence.archive_segment()
        self.tracks.reset()
        self._deform = None
        self._par_px = 0.0
        self._par_R_anchor = {}
        self._pass1_cache.clear()
        # [Build S] recycled track ids (t00001...) must inherit NO
        # stale Stage-2 state: parts, track->part map, split tree,
        # retained keyframes, child reslices and the depths vintage
        # all reset together with the Stage-1 state above.
        self._parts.clear()
        self._track_part.clear()
        self._split_children.clear()
        self._keyframes.clear()
        self.child_keyframes.clear()
        self._depths_view_id = None
        self._head_z_by_tid = {}
        self._head_pid_by_tid = {}
        self._head_place_by_tid = {}
        self._drift_by_tid = {}
        # [Build Z hooks] cue state never survives a reinit.
        # [Build Z8a] L1/L12/L14 witnesses likewise: bg tracks,
        # the visibility cache and the looming pair all die here.
        self._last_bg_tracks = None
        self._last_verify_result = None
        self._staged_object_id = None
        self._prev_looming_extent = None
        self._last_looming = None
        self.last_cue_edge_counts = {}
        self._last_ego_T = None
        # [L7 audit fix 3] freeze-frame marker dies with the rest.
        self._l7_slot0_frozen_now = False
        self._persist2d = {}
        self._ref2d = {}
        self._ordinal_pairs = ()
        self.last_rigidity_2d = None
        self.last_graph_2d = None
        # [Build Z2] diagnostics tied to the live cue state reset
        # with it; ref2d_refreshes stays cumulative (run diagnostic).
        self.last_ordinal_conf = {}
        self.last_cue_results = ()
        self.last_dorsal_scene = None
        self.last_common_fate = None
        self._ref2d_age = {}
        self._cf_weights = {}
        self._track_age = {}
        self._pred2d = {}
        # [p6ext audit] live 2D positions + L7 freeze diagnostics
        # never survive a reinit either (recycled tids would read
        # last segment's positions / freeze witness values).
        self._positions2d = {}
        self._freeze_deferred = 0
        self._freeze_info = None
        self._freeze_enc = None
        self._freeze_enc_deferred = 0
        self._freeze_deferred_no_witness = 0
        # [Build Z3] loop state never survives a reinit (counters
        # ref2d_refreshes/ref2d_grace_hits/top_down_decay_events stay
        # cumulative run diagnostics).
        self._lk_by_track2d = {}
        self._ref2d_low = {}
        self._ref2d_seen = {}
        self._ref2d_set = {}
        self._rig2d_frame = 0
        # [Build Z4] attention-gate state never survives a reinit.
        self._z4_last_region = None
        self._z4_region_extent = 0.0
        self._z4_max_extent = 0.0
        self._z4_gate_calls = 0
        # [p6ext audit] a cached gate result keyed by a recycled
        # view id must not leak into the next segment.
        self._z4_gate_cache = None
        # [Build Z5] pinned support + object-region state reset here too.
        self._z5_pin_support = None
        self._z5_obj = None
        self._parts2d = {}
        self._split_children2d = {}
        self._prev_graph_2d = None
        self.stage3_2d_scores = {}
        self.last_object_model_2d = None
        self.last_form_summary = None
        self._last_place_to_tid = {}
        self._attn = None
        self.last_attention_verdict = None
        self._z5_seed_pending = False
        self._z5_pm_gated = False
        self._z5_ref_pm = 0
        self.last_ordinal_consistency = {"checked": 0, "agree": 0,
                                         "frac": None}
        self.video_depth_abstain = None
        self.last_video_depths = 0
        self._pending_video_depths = ()
        self._video_window.clear()
        self.last_top_down_belief = TopDownBelief()
        self._td_confirmed = False
        self._td_stale = 0
        # [Build Z9.5 F7] figure persistence, enclosure cache,
        # current map/geoms, static-matched witness points and
        # L10 counters must not outlive a reset either (recycled
        # tids/places would otherwise inherit stale figure state).
        self._fig_persist = None
        self._z7e_prev_image = None
        self._enc_cache = None
        # [L11 audit fix] keypoint-anisotropy cache dies with the
        # reset too (beside _enc_cache).
        self._kp_cache = None
        self._pm = None
        self._geoms = None
        self._static_matched_pts = np.zeros((0, 2))
        self._l10_excluded_rows = 0
        self._l10_last_excluded = 0
        self._cur_positions = {}
        self._stage3_prev_graph = None
        self._stage3_prev_pids = None
        self._stage3_sig = None
        self._stage3_abstained = False
        self.stage3_scores.clear()
        self.reinit_reasons.append(str(reason))

    def _kp_aniso_for_obs(self, obs_uv, sr):
        """[L11] Anisotropy side-car per Phase-B observation track.

        Runs the keypoint layer over the CURRENT image exactly as
        ``graph/build.py`` does (``lenses.keypoints.as_detections``)
        and greedily (nearest-first, 1-to-1) attaches each keypoint
        detection's ``_kp_aniso`` side-car to the nearest
        observation track within ``0.5 * support_radius``.  Returns
        ``{track_id: (theta, var_across, var_along, dim)}`` for the
        attached tracks only, or None when nothing attaches (the
        deform step then falls back isotropic per observation).
        Metadata strictly sidecar: no PlaceMap descriptor is read
        or written here.  Any failure abstains (None)."""
        if not obs_uv or sr is None:
            return None
        try:
            _tol = 0.5 * float(sr)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(_tol) or _tol <= 0.0:
            return None
        # [L11 audit fix] the keypoint layer runs once per frame
        # per (view, image identity, shape); the cache dies at
        # step_frame entry and in _reinit (beside _enc_cache), so
        # a reused/mutated buffer can never serve a stale layer.
        # Empty results cache as () -- abstention is still honest.
        _img = getattr(self, "_image", None)
        if _img is None:
            return None
        _ckey = (getattr(self, "_cur_view_id", None), id(_img),
                 tuple(np.shape(_img)))
        _cache = getattr(self, "_kp_cache", None)
        if _cache is not None and _cache[0] == _ckey:
            _kps = _cache[1]
        else:
            try:
                from lenses.keypoints import as_detections as _kp_dets
                _dets, _pos = _kp_dets(_img)
            except (TypeError, ValueError, ImportError,
                    AttributeError, IndexError):
                return None
            _kps = []
            for _d in _dets or ():
                _m = getattr(_d, "_kp_aniso", None)
                _p = _pos.get(getattr(_d, "alpha", None)) if _pos else None
                if _m is None or _p is None:
                    continue
                try:
                    _xy = (float(_p[0]), float(_p[1]))
                except (TypeError, IndexError, ValueError):
                    continue
                if math.isfinite(_xy[0]) and math.isfinite(_xy[1]):
                    _kps.append((_xy, _m))
            self._kp_cache = (_ckey, _kps)
        if not _kps:
            return None
        _obs_pts = []
        for _tid, _obs in obs_uv.items():
            try:
                _uv = np.asarray(_obs[0], float).reshape(-1)
            except (TypeError, ValueError):
                continue
            if _uv.size < 2 or not np.isfinite(_uv[:2]).all():
                continue
            _obs_pts.append((_tid, float(_uv[0]), float(_uv[1])))
        if not _obs_pts:
            return None
        # Candidate pairs via cKDTree when available; distances are
        # still computed with math.hypot on the stored coordinates,
        # so the (dist, tid, ki) sort/tie-break is bit-identical to
        # the brute-force enumeration.
        _cand = None
        try:
            from scipy.spatial import cKDTree as _cKDT
            _kp_arr = np.array([_xy for _xy, _m in _kps], float)
            _obs_arr = np.array([(_x, _y) for _t, _x, _y in _obs_pts],
                                float)
            _raw = _cKDT(_kp_arr).query_ball_point(_obs_arr, _tol)
            _cand = [(oi, ki) for oi, _kis in enumerate(_raw)
                     for ki in _kis]
        except (ImportError, ValueError, TypeError):
            _cand = None
        if _cand is None:
            _cand = [(oi, ki)
                     for oi, (_t, _x, _y) in enumerate(_obs_pts)
                     for ki, (_xy, _m) in enumerate(_kps)
                     if math.hypot(_x - _xy[0], _y - _xy[1]) <= _tol]
        _triples = []
        for _oi, _ki in _cand:
            _tid, _x, _y = _obs_pts[_oi]
            _xy = _kps[_ki][0]
            _dist = float(math.hypot(_x - _xy[0], _y - _xy[1]))
            if _dist <= _tol:
                _triples.append((_dist, str(_tid), _ki, _tid))
        _triples.sort(key=lambda _z: (_z[0], _z[1], _z[2]))
        _used_t, _used_k, _out = set(), set(), {}
        for _dist, _ts, _ki, _tid in _triples:
            if _tid in _used_t or _ki in _used_k:
                continue
            _used_t.add(_tid)
            _used_k.add(_ki)
            _out[_tid] = _kps[_ki][1]
        return _out or None

    def _phaseb_assign(self, rest, node_cur, prev_by_node, sr):
        """Global 1-to-1 Phase-B observation assignment [Build V].

        Every (dist, tid, node) triple within the support radius
        competes nearest-first; each living node is claimed by at
        most one graph track and each track gets at most one node.
        (Build U's per-track greedy scan let several Places collapse
        onto one surviving track; the pre-U single-nearest rule
        starved Phase B when the nearest node was a dead
        replenishment track.)  Returns {tid: (cur_xy_row, 1.0)}."""
        obs_uv: Dict[str, Tuple[np.ndarray, float]] = {}
        if not prev_by_node:
            return obs_uv
        _triples = []
        for tid3 in rest:
            _hp3 = getattr(self, "_head_place_by_tid", {}).get(tid3)
            if _hp3 is None:
                continue
            _a3 = np.asarray(_hp3.anchor, float)
            for _nid, _pxy in prev_by_node.items():
                if _nid not in node_cur:
                    continue
                _bd = float(np.hypot(_pxy[0] - _a3[0], _pxy[1] - _a3[1]))
                if sr > 0 and _bd >= sr:
                    continue
                _triples.append((_bd, tid3, _nid))
        _triples.sort(key=lambda _x: _x[0])
        _claimed_t: set = set()
        _claimed_n: set = set()
        for _bd, tid3, _bn in _triples:
            if tid3 in _claimed_t or _bn in _claimed_n:
                continue
            obs_uv[tid3] = (node_cur[_bn], 1.0)
            _claimed_t.add(tid3)
            _claimed_n.add(_bn)
        return obs_uv

    # ------------------------------------------------------------- one frame
    def _frame_enc_map(self, arr):
        """[Build Z8d L7] this frame's enclosure map, computed
        once and cached identity-keyed on the frame array (the
        freeze witness and _update_figure_gain share it within
        the frame; a new frame array always misses).  Raw layers
        are never mutated (boundary layers are a fresh read)."""
        _cached = getattr(self, "_enc_cache", None)
        if _cached is not None and _cached[0] is arr:
            return _cached[1]
        from .consensus import compute_boundary_layers
        from .figure import _enclosure_map
        _layers = compute_boundary_layers(arr)
        _enc, _ = _enclosure_map(arr, arr.ndim == 3, _layers,
                                 texture_ridge=True)
        self._enc_cache = (arr, _enc)
        return _enc

    def _freeze_enc_contrast(self, snap):
        """[Build Z8d L7] same-frame pre-pop enclosure contrast
        at candidate snapshot anchors: median enc_map at anchors
        minus the 2px frame-border median.  None (witness absent,
        never a deferral) when the current frame or anchors are
        unavailable or anything raises."""
        try:
            _arr = getattr(self, "_image", None)
            if _arr is None or snap is None:
                return None
            _arr = np.asarray(_arr)
            _pts = np.asarray(getattr(snap, "anchors", None), float)
            if _pts.ndim != 2 or len(_pts) == 0:
                return None
            _enc = self._frame_enc_map(_arr)
            _xi = np.clip(_pts[:, 0].round().astype(int),
                          0, _enc.shape[1] - 1)
            _yi = np.clip(_pts[:, 1].round().astype(int),
                          0, _enc.shape[0] - 1)
            _border = np.concatenate([
                _enc[:2].ravel(), _enc[-2:].ravel(),
                _enc[:, :2].ravel(), _enc[:, -2:].ravel()])
            # [Cleanup-5] B5 border can't-tell is encoded as the
            # neutral 0.5 (exact float).  Both medians here were
            # abstain-dominated (border band is ALL abstain;
            # anchors near the border abstain too), collapsing
            # the contrast to exactly 0.0 and deferring slot-0
            # freeze forever (measured pro cat1: contrast 0.093
            # at t1 then 0.0 t3+; bank never formed vs baseline
            # freeze t5).  Exclude abstains from BOTH medians --
            # can't-tell is absent evidence, in EITHER term; a
            # side with no measured pixels returns None (witness
            # absent, never a deferral -- existing semantics).
            _avals = _enc[_yi, _xi]
            _avals = _avals[_avals != 0.5]
            _bvals = _border[_border != 0.5]
            if not len(_avals) or not len(_bvals):
                return None
            return float(np.median(_avals) - np.median(_bvals))
        except Exception:
            return None

    def _freeze_fg_motion_frac(self, snap, prev_pos=None, cur_pos=None):
        """[L7 audit] Fraction of snapshot anchors mapped to a
        track that ACTUALLY MOVED this frame (>= 0.5 px).

        Each anchor takes its nearest ``cur_pos`` track within
        the snapshot support radius; the anchor counts only when
        that track is present in BOTH ``prev_pos`` and
        ``cur_pos`` with displacement >= 0.5 px -- ego-compensated
        (``cur - (s*prev@R.T + t)``) when ``self._last_ego_T`` is
        valid, raw otherwise.  ``_last_ego_T`` is cleared at
        ``step_frame`` entry and stashed mid-frame, so a non-None
        value seen here (inside ``_update_ordinal_cues``, later
        the same frame) is this frame's transform -- never a
        stale t-1 ego.  Proximity alone NEVER counts: static
        tracks (0 px/frame) yield 0.0 and cannot rescue a low
        enclosure contrast.  Returns None (never rescues on
        unmeasured motion) when anchors are unavailable or
        ``prev_pos``/``cur_pos`` is missing/empty."""
        try:
            if snap is None:
                return None
            _pts = np.asarray(getattr(snap, "anchors", None), float)
            if _pts.ndim != 2 or len(_pts) == 0:
                return None
            if not prev_pos or not cur_pos:
                return None
            # Ego model (same parsing/validation as the L2b
            # parallax consumer): array (3, 2) -> (s, R, t), else
            # a (s, R, t) tuple.  Anything malformed/non-finite
            # falls back to raw displacement.
            _ego = None
            _T = getattr(self, "_last_ego_T", None)
            if _T is not None:
                try:
                    if isinstance(_T, np.ndarray) and _T.shape == (3, 2):
                        _s_e = float(np.linalg.norm(_T[0]))
                        _R_e = np.asarray(_T[:2], float) / max(_s_e, 1e-9)
                        _t_e = np.asarray(_T[2], float).reshape(-1)
                    else:
                        _s_e = float(_T[0])
                        _R_e = np.asarray(_T[1], float)
                        _t_e = np.asarray(_T[2], float).reshape(-1)
                    if (_s_e > 1e-6 and math.isfinite(_s_e)
                            and _R_e.shape == (2, 2)
                            and _t_e.shape == (2,)
                            and np.isfinite(_R_e).all()
                            and np.isfinite(_t_e).all()):
                        _ego = (_s_e, _R_e, _t_e)
                except (TypeError, ValueError, AttributeError,
                        IndexError):
                    _ego = None
            # Per-track motion residual for tracks in BOTH dicts.
            _moving = {}
            for _tid in cur_pos:
                if _tid not in prev_pos:
                    continue
                try:
                    _pv = np.asarray(prev_pos[_tid], float).reshape(-1)
                    _cv = np.asarray(cur_pos[_tid], float).reshape(-1)
                    if _pv.size < 2 or _cv.size < 2:
                        continue
                    _pv, _cv = _pv[:2], _cv[:2]
                    if not (np.isfinite(_pv).all()
                            and np.isfinite(_cv).all()):
                        continue
                    if _ego is not None:
                        _s_e, _R_e, _t_e = _ego
                        _res = float(np.linalg.norm(
                            _cv - (_s_e * (_pv @ _R_e.T) + _t_e)))
                    else:
                        _res = float(np.linalg.norm(_cv - _pv))
                    _moving[_tid] = _res >= 0.5
                except (TypeError, ValueError, AttributeError,
                        IndexError):
                    continue
            # Current-frame track positions for anchor matching.
            _tids = []
            _txy = []
            for _tid, _xy in cur_pos.items():
                try:
                    _v = np.asarray(_xy, float).reshape(-1)
                    if _v.size < 2 or not np.isfinite(_v[:2]).all():
                        continue
                    _tids.append(_tid)
                    _txy.append(_v[:2])
                except (TypeError, ValueError, AttributeError,
                        IndexError):
                    continue
            if not _tids:
                return None
            _txy = np.asarray(_txy, float)
            _sr = float(getattr(snap, "support_radius", 0.0) or 0.0)
            _tol = _sr if _sr > 0 else 28.0
            _d = np.linalg.norm(_pts[:, None, :] - _txy[None, :, :],
                                axis=2)
            _near = _d.argmin(axis=1)
            _hit = np.zeros(len(_pts), bool)
            for _i in range(len(_pts)):
                if float(_d[_i, _near[_i]]) <= _tol:
                    _hit[_i] = bool(_moving.get(_tids[_near[_i]], False))
            return float(_hit.mean())
        except (TypeError, ValueError, AttributeError, IndexError):
            return None

    def _l7_slot0_tick(self):
        """[L7 completion] once-per-frame provisional slot-0
        ageing.  Computes a FRESH verdict for the current map
        (never a stale stash) and feeds it to
        ``MemoryAttention.note_slot0_verdict``; on revocation the
        coasted Z4 region dies immediately so the motion gate
        cannot coast a revoked disk.  [Part 4] unconditional."""
        # [L7 audit fix 3] slot 0 froze THIS frame (inside
        # _update_ordinal_cues): ageing starts next frame, so
        # the provisional window is a full 10 future frames.
        # Return before verifying -- last_attention_verdict is
        # not overwritten on the freeze frame either.
        if getattr(self, "_l7_slot0_frozen_now", False):
            self._l7_slot0_frozen_now = False
            return
        _attn = self._get_attn()
        if _attn is None:
            return
        _verdict = self._attn_verify_pm(getattr(self, "_pm", None))
        if _attn.note_slot0_verdict(_verdict):
            self._z4_last_region = None

    def _update_figure_gain(self, image: np.ndarray):
        """[Build Z7e] read-only F layer for this frame.

        [Part 4] unconditional (``enable_figure_gain`` deleted).  Seeds:
        cold memory-matched anchor pairs (honest snapshot regime
        flags; cross-regime verify scores the comparable cues) and,
        when a verified F exists, temporal-persistence core points
        from the warped previous verified mask -- both pools enter
        ``figure.filter_seed_points`` jointly (enclosure gate +
        belief-Lab gate against the stored prototype + coherence),
        so drift onto background self-terminates and lost tracks
        abstain after the persistence TTL.  Depth order comes from
        rasterizing this frame's real dorsal ``motion_parallax``
        CueResult (``last_cue_results``); when the ego sign is
        unobservable the cue abstains and ``depth_order=None`` is
        passed (honest).  Raw maps are never touched: everything
        here only reads ``self._pm`` / ``image`` and writes
        ``last_figure_region``."""
        # [Part 4] figure gain unconditional; the RW/FB/log-ratio
        # sidecar companions are DELETED (dead/metadata-only or a
        # risky secondary solver -- see figure.py notes).
        # [p6ext audit] drop last frame's static_matched witness up
        # front (before every early return): it is re-added below
        # only when this frame's witnessed points are non-empty --
        # otherwise a stale entry kept reporting a static
        # association that no longer exists.
        _p2d = getattr(self, "_parts2d", None)
        if _p2d is not None:
            _p2d.pop("static_matched:%s" % str(
                getattr(self, "_cur_part_id", "part")), None)
        import cv2
        from matching.m70.placemap import _rgb_to_lab
        from .consensus import compute_boundary_layers
        from .figure import (FigureConfig, SeedFilterConfig,
                             TemporalFigurePersistence,
                             _enclosure_map, build_figure,
                             filter_seed_points, rasterize_depth_order,
                             seeds_from_points)
        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            return None
        h, w = arr.shape[:2]
        prev = getattr(self, "_z7e_prev_image", None)
        flow = flow_bwd = None

        def _to_u8(a):
            # [Build Z7f audit fix] cv2 colour conversion and
            # Farneback require uint8; float frames ([0,1] or
            # [0,255]) cast safely instead of raising/scaling
            # silently.  uint8 input passes through bit-identical.
            a = np.asarray(a)
            if a.dtype == np.uint8:
                return a
            af = a.astype(np.float64)
            if af.size and float(np.nanmax(af)) <= 1.5:
                af = af * 255.0
            return np.clip(np.round(af), 0, 255).astype(np.uint8)

        if prev is not None and np.shape(prev) == arr.shape:
            g1 = cv2.cvtColor(_to_u8(arr), cv2.COLOR_RGB2GRAY) \
                if arr.ndim == 3 else _to_u8(arr)
            g0 = cv2.cvtColor(_to_u8(prev), cv2.COLOR_RGB2GRAY) \
                if np.ndim(prev) == 3 else _to_u8(prev)
            flow = np.asarray(cv2.calcOpticalFlowFarneback(
                g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0), float)
            flow_bwd = np.asarray(cv2.calcOpticalFlowFarneback(
                g1, g0, None, 0.5, 3, 15, 3, 5, 1.2, 0), float)  # persist warp + parallax residual (not a sidecar)
        # [Phase B/Addendum-6] FB consistency: flow_bwd already
        # computed above for persist/parallax; consensus abstains
        # motion where the pair does not close (incl. borders).
        layers = compute_boundary_layers(arr, flow=flow,
                                         flow_bwd=flow_bwd)
        # depth order: rasterize the RESOLVED multi-cue DAG when
        # any cue observed this frame; gain modulation only.
        # [Build Z8a L2a] previously only the motion_parallax cue
        # fed the rasterizer, so occlusion/texture orders were
        # resolved into _ordinal_pairs but never reached _fuse_gain.
        # Now the fused pairs (_ordinal_pairs + confidences) feed
        # it directly -- still gain-only (growth>0.05 gate in
        # _fuse_gain, near != figure), the binary mask untouched.
        dord = None
        pm = getattr(self, "_pm", None)
        cue = None
        _pairs = tuple(getattr(self, "_ordinal_pairs", ()) or ())
        if _pairs and pm is not None:
            _conf = getattr(self, "last_ordinal_conf", {}) or {}
            _edges = []
            for _pr in _pairs:
                _near, _far = str(_pr[0]), str(_pr[1])
                _cf = float(_conf.get((_near, _far), 0.5))
                _edges.append(_dorsal.OrdinalEdge(
                    _near, _far, "resolved_dag", _cf, _cf))
            if _edges:
                cue = _dorsal.CueResult(
                    "resolved_dag", True, 1.0, "ok",
                    ordinal_edges=tuple(_edges))
        if cue is not None and pm is not None:
            _sup = float(getattr(pm, "support_radius", 0.0) or 0.0)
            dord = rasterize_depth_order(
                cue, pm.places, (h, w),
                support_radius=_sup if _sup > 0 else None)
        persist = getattr(self, "_fig_persist", None)
        if persist is None:
            persist = TemporalFigurePersistence()
            self._fig_persist = persist
        # [Build Z8d L7] same-frame enc_map cache: the freeze
        # witness may have computed this frame's enclosure already
        # (identity-keyed on the frame array).  _enclosure_map is
        # motion-independent (reads colour_pre/texture only), so
        # the cached map is bit-identical to computing from the
        # flow-carrying layers used here.
        _enc_cached = getattr(self, "_enc_cache", None)
        if _enc_cached is not None and _enc_cached[0] is arr:
            enc_map, _signed = _enc_cached[1], None
        else:
            enc_map, _signed = _enclosure_map(
                arr, arr.ndim == 3, layers, texture_ridge=True)
            self._enc_cache = (arr, enc_map)
        lab_img = None
        if arr.ndim == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab_img = np.stack(_rgb_to_lab(arr), axis=-1)

        def _at(field, pts):
            xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
            ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
            return field[ys, xs]

        pools = []          # (points, pair_cos|None, origin)
        # [Build Z7g] per-gate candidate survival counts for the
        # sheet/stats chain raw -> matched -> fg -> app -> enc ->
        # lab -> cluster -> kept (app/enc/lab/cluster/kept come
        # from the seed filter's info dict).
        _stage_raw_matched = 0
        _stage_fg_cold = 0
        _stage_temporal = 0
        # [Build Z7g bug #4] stale place->tid identity is cleared
        # UNCONDITIONALLY whenever the current map is not this
        # frame's map -- independent of allow_ordinal_depth_edges
        # (the ordinal-cue path that used to own the clear only
        # runs when that opt-in is on).
        if pm is not None and pm.view_id != getattr(
                self, "_cur_view_id", None):
            self._last_place_to_tid = {}
        _static_cand = None
        _static_pc = None
        _l9_verdict = None
        self._static_matched_pts = np.zeros((0, 2))
        attn = self._get_attn()
        if attn is not None and pm is not None:
            # [Build Z7g bug #5] ungated pre-freeze frames reset
            # the freeze warm-up streak.
            if not attn.has_anchor and not bool(getattr(
                    self, "_z5_pm_gated", False)):
                attn.note_ungated_frame()
            _snap = try_snapshot(
                pm, bool(getattr(self, "_z5_pm_gated", False)), attn.cfg)
            # [L9] fresh verdict for the readmission gate (never
            # the potentially stale last_attention_verdict stash);
            # flag off passes verdict=None (legacy internal verify).
            if _snap is not None:  # [Part 4] L9 sole path
                _l9_verdict = attn.verify(_snap)
            _pr = attn.matched_anchor_pairs(
                _snap, verdict=_l9_verdict, with_idx=True) \
                if _snap is not None else None
            if _pr is not None and len(_pr[0]):
                _stage_raw_matched = int(len(_pr[0]))
                _pts = np.asarray(_pr[0], float)
                _pc = np.asarray(_pr[1], float)
                # [Build Z7e] cold pool = matched pairs on CURRENT-
                # FRAME FOREGROUND places (the preserved Z7c
                # contract, via the runner's own LK fg identity --
                # place_to_tid x current fg tids -- instead of the
                # harness's offline homography residual).  Static
                # bank-matched background places (blanket/blinds
                # lattice) never seed cold; still-object recovery
                # is the temporal pool's job.  [Build Z7f audit fix]
                # when fg identity cannot be derived this frame the
                # cold pool abstains outright (see below) instead
                # of seeding unfiltered.
                _fg_tids = set(getattr(self, "_positions2d", {}) or {})
                # [Build Z7f audit fix] derive current-frame fg place
                # ids DIRECTLY from track identity (tracks ->
                # _lk_by_track2d -> caller LK tids present in
                # _positions2d), guarded on pm being THIS frame's
                # map, unioned with the ordinal-update identity
                # link.  Previously `if _fg_pids:` silently SKIPPED
                # the fg intersection when the set was empty (stale
                # _last_place_to_tid or no ordinal update this
                # frame), leaking static background anchors into
                # the cold pool unfiltered.  Now the cold pool
                # ABSTAINS whenever fg identity cannot be derived
                # this frame; still-object recovery remains the
                # temporal pool's job.
                _fg_pids = set()
                if pm.view_id == getattr(self, "_cur_view_id", None):
                    _lk_map = getattr(self, "_lk_by_track2d", {}) or {}
                    _tracks = getattr(self, "tracks", None)
                    if _tracks is not None:
                        for _pl in pm.places:
                            _tk = _tracks.track_of(_pl.place_id)
                            _lk = _lk_map.get(_tk) \
                                if _tk is not None else None
                            if _lk is not None and _lk in _fg_tids:
                                _fg_pids.add(_pl.place_id)
                _p2t = getattr(self, "_last_place_to_tid", None) or {}
                _fg_pids |= {pid for pid, tid in _p2t.items()
                             if tid in _fg_tids}
                if _fg_pids:
                    _rows = np.asarray(_pr[2], int)
                    _keep = np.array([
                        0 <= r < len(pm.places)
                        and getattr(pm.places[r], "place_id", None)
                        in _fg_pids for r in _rows])
                    # [Build Z8d L9] matched points WITHOUT fg
                    # identity are the static_matched candidates
                    # (bank-matched but no current fg track);
                    # the belief-inside test happens below once
                    # the warped F_{t-1} mask is available.
                    _static_cand = _pts[~_keep].copy()
                    # [L9] pair-cos aligned row-for-row with the
                    # static candidates (same ~_keep selector).
                    _static_pc = _pc[~_keep].copy()
                    _pts, _pc = _pts[_keep], _pc[_keep]
                    _stage_fg_cold = int(len(_pts))
                    if len(_pts):
                        pools.append((_pts, _pc, "cold"))
                else:
                    # All fg tracks lapsed (e.g. full-body pause): every
                    # bank-matched place is a static_matched candidate.
                    _static_cand = _pts.copy()
                    _static_pc = _pc.copy()
                # else: cold pool abstains this frame (no fg identity)
        warped = None
        if persist.active and flow_bwd is not None:
            warped = persist.warp_forward(flow_bwd)
            if warped is not None and warped.any():
                _tp = persist.core_points(warped)
                _stage_temporal = int(len(_tp)) if _tp is not None else 0
                if len(_tp):
                    pools.append((_tp, None, "temporal"))
        # [Build Z8d L9] static_matched witness: bank-matched
        # places with no current fg track that lie inside the
        # active (eroded) warped F_{t-1} belief.  A still object
        # whose fg track lapses keeps its part/static association
        # through _parts2d; an uncorroborated or tree-fused mask
        # still expires at TTL -- this witness NEVER calls
        # note_outcome(True, corroborated=True) and never stores:
        # only genuine cold corroboration (Part 1 #4) resets TTL.
        if _static_cand is not None and warped is not None \
                and persist.active and len(_static_cand):
            try:
                from scipy.ndimage import binary_erosion as _erode_sm
                _er_sm = _erode_sm(
                    warped, structure=np.ones((3, 3), bool), iterations=2)
                if not _er_sm.any():
                    _er_sm = warped
                _sxi = np.clip(_static_cand[:, 0].round().astype(int),
                               0, w - 1)
                _syi = np.clip(_static_cand[:, 1].round().astype(int),
                               0, h - 1)
                _wpts = _static_cand[_er_sm[_syi, _sxi]]
                if len(_wpts):
                    self._static_matched_pts = np.asarray(_wpts, float)
                    # [L9] static readmission (opt-in): hold-verified
                    # static points with strong pair-cos AND
                    # enclosure evidence re-enter the seed pools as
                    # origin "static_matched" -- NEVER "cold", so
                    # is_cold_arr stays False for them, they never
                    # enter cold_kept_pts, and they can never reset
                    # the persistence TTL (corroboration is computed
                    # from cold points only).
                    if _l9_verdict is not None \
                            and getattr(_l9_verdict, "action", None) \
                            == "hold" \
                            and _static_pc is not None \
                            and enc_map is not None:
                        _sel_sm = _er_sm[_syi, _sxi]
                        _wpc = _static_pc[_sel_sm]
                        _encw = np.asarray(enc_map, float)[_syi, _sxi][_sel_sm]
                        _adm = (_wpc >= 0.65) & (_encw >= 0.30)
                        if _adm.any():
                            pools.append((_wpts[_adm].copy(),
                                          _wpc[_adm].copy(),
                                          "static_matched"))
                    _pid_sm = str(getattr(self, "_cur_part_id", "part"))
                    self._parts2d["static_matched:%s" % _pid_sm] = {
                        "parent": _pid_sm, "tids": [],
                        "positions": {},
                        "frame": getattr(self, "_cur_view_id", None),
                        "kind": "static_matched",
                        "points": [tuple(map(float, _p))
                                   for _p in _wpts]}
            except Exception:
                self._static_matched_pts = np.zeros((0, 2))
        # [Phase B/Addendum-3] provisional motion seeds (pre-bank
        # cold start): with no bank anchor every pool above is
        # empty and the figure abstains until first freeze.  Motion
        # instead PROPOSES independently-moving track positions
        # (fg rows whose displacement residual vs the frame median
        # -- the ego proxy -- is >= 1.5px; split-abstain frames
        # transport an all-fg row set, so the residual, not the
        # split, decides here).  The seed filter still checks
        # enclosure/border/Lab; a provisional pop is labelled and
        # NEVER writes persist memory or its colour prototype
        # (guard at the persist block below).
        _stage_provisional = 0
        if not pools and (attn is None or not attn.has_anchor):
            _lbt = getattr(self, "_last_bg_tracks", None)
            if _lbt is not None:
                try:
                    _pv = np.asarray(_lbt[0], float)
                    _cv = np.asarray(_lbt[1], float)
                    _bgv = np.asarray(_lbt[2], bool)
                    _fin = (np.isfinite(_pv).all(1)
                            & np.isfinite(_cv).all(1))
                    if _fin.any() and len(_pv) == len(_cv):
                        _disp = _cv - _pv
                        _med = np.median(_disp[_fin], axis=0)
                        _res = np.linalg.norm(_disp - _med, axis=1)
                        _sel = _fin & (~_bgv) & (_res >= 1.5)
                        _pts_p = _cv[_sel].copy()
                        _res_p = _res[_sel]
                        if len(_pts_p) > 250:
                            _top = np.argsort(-_res_p)[:250]
                            _pts_p = _pts_p[_top]
                        if len(_pts_p) < 3:
                            # [Phase B/Addendum-3 fix] no
                            # independent motion this frame (cat1
                            # t15: residuals ~0.06px -- the split
                            # abstained for the same reason).
                            # Motion's honest output is can't-tell:
                            # propose the fg rows by figure's OWN
                            # enclosure measurement (top-150 with
                            # enc > 0.5 STRICT; measured cat1 t15:
                            # GT tracks 94% >= 0.5 vs background
                            # 29%), still labelled provisional; the
                            # seed filter re-checks enclosure/
                            # border/Lab.  [Cleanup-1] STRICT >:
                            # B5 encodes border can't-tell as the
                            # neutral 0.5, which must NOT count as
                            # positive enclosure evidence here.
                            # (Proposing all rows flooded 79% of
                            # the frame -- measured, rejected.)
                            _rows = _cv[_fin & (~_bgv)]
                            if len(_rows) and enc_map is not None:
                                _rx = np.clip(np.round(
                                    _rows[:, 0]).astype(int), 0, w - 1)
                                _ry = np.clip(np.round(
                                    _rows[:, 1]).astype(int), 0, h - 1)
                                _ev = np.asarray(
                                    enc_map, float)[_ry, _rx]
                                _keep_r = _ev > 0.5  # [Cleanup-1] excludes B5 0.5 abstain
                                _rows = _rows[_keep_r]
                                _ev = _ev[_keep_r]
                                if len(_rows) > 150:
                                    _rows = _rows[
                                        np.argsort(-_ev)[:150]]
                                _pts_p = _rows.copy()
                            else:
                                _pts_p = _rows.copy()
                        if len(_pts_p):
                            _inb = ((_pts_p[:, 0] >= 0)
                                    & (_pts_p[:, 0] < w)
                                    & (_pts_p[:, 1] >= 0)
                                    & (_pts_p[:, 1] < h))
                            _pts_p = _pts_p[_inb]
                        if len(_pts_p) >= 3:
                            _stage_provisional = int(len(_pts_p))
                            pools.append((_pts_p, None, "provisional"))
                except Exception:
                    pass
        kept = np.zeros((0, 2), float)
        finfo: Dict[str, object] = {"reason": "empty_candidates"}
        origins_kept = set()
        cold_kept_pts = np.zeros((0, 2), float)
        if pools:
            pts = np.vstack([p[0] for p in pools])
            # Temporal-pool points carry no bank pairing; their
            # appearance evidence is the belief-Lab gate below, so
            # the pair-cos gate passes them (sentinel 1.0).
            pc = np.concatenate([
                p[1] if p[1] is not None
                else np.full(len(p[0]), 1.0) for p in pools])
            origin = np.concatenate([
                np.full(len(p[0]), p[2]) for p in pools])
            # [Build Z7g] cold candidates carry the runner-native
            # fg identity (they reached the pool only through the
            # fg intersection above); temporal self-seeds never do.
            # The filter uses this for cold re-acquisition outside
            # the warped belief mask.
            is_cold_arr = np.asarray(origin == "cold", bool)
            penc = _at(enc_map, pts)
            plab = _at(lab_img, pts) if lab_img is not None else None
            bmask = None
            blab = None
            if persist.active and warped is not None:
                from scipy.ndimage import binary_erosion as _erode
                _core = _erode(warped, structure=np.ones((3, 3), bool),
                               iterations=2)
                bmask = _core if _core.any() else warped
                blab = persist.lab
            # [Build Z7f audit fix] bind the seed filter's linkage
            # radius to this map's support scale (adjacent places
            # sit ~one support radius apart; the 28px library
            # default was a cat-frame accident).
            _sup_now = float(getattr(pm, "support_radius", 0.0) or 0.0)
            _seed_cfg = SeedFilterConfig(
                link_radius=max(12.0, _sup_now))
            # [Build Z8a.1 #6] dominant-border appearance modes:
            # greedy cover of THIS frame's border-strip Lab pixels
            # (same strip fraction as the positional rule).  Modes
            # below the min share are dropped; lab_img None ->
            # witness absent.  Abstention logic lives in
            # filter_seed_points.
            _border_modes = None
            if lab_img is not None:
                try:
                    from p6ext.figure import border_appearance_modes \
                        as _bam
                    _border_modes = _bam(lab_img, (h, w), _seed_cfg)
                except Exception:
                    _border_modes = None
            kept, finfo = filter_seed_points(
                pts, pc, plab, belief_mask=bmask, belief_lab=blab,
                shape=(h, w), point_enc=penc, is_cold=is_cold_arr,
                border_modes=_border_modes,
                cfg=_seed_cfg)
            if len(kept):
                lut = _origin_lut(pts, origin)
                _cold_rows = []
                for (x, y) in kept:
                    o = lut.get((round(float(x), 6), round(float(y), 6)))
                    if o is not None:
                        origins_kept.add(str(o))
                        if str(o) == "cold":
                            _cold_rows.append((float(x), float(y)))
                if _cold_rows:
                    cold_kept_pts = np.asarray(_cold_rows, float)
        if origins_kept == {"cold", "temporal"}:
            seed_source = "both"
        elif origins_kept == {"temporal"}:
            seed_source = "temporal_F"
        elif origins_kept == {"cold"}:
            seed_source = "cold_anchors"
        elif origins_kept == {"provisional"}:
            seed_source = "provisional"
        elif "static_matched" in origins_kept:
            # [L9] readmitted statics never report "none" and never
            # masquerade as a stronger source than their partners:
            # cold+static -> cold_anchors, temporal+static ->
            # temporal_F, all three -> both, static alone ->
            # "static_matched".  (Legacy strings above are exact
            # whenever "static_matched" is absent.)
            if "cold" in origins_kept and "temporal" in origins_kept:
                seed_source = "both"
            elif "temporal" in origins_kept:
                seed_source = "temporal_F"
            elif "cold" in origins_kept:
                seed_source = "cold_anchors"
            else:
                seed_source = "static_matched"
        else:
            seed_source = "none"
        # [Build Z7g] survival chain + empty-stage classification
        # for sheets/stats: `empty_candidates` alone cannot tell
        # pre-bank (nothing frozen yet) from fg-empty (matches
        # exist but no fg identity) from filter-killed.
        _sm_len = getattr(self, "_static_matched_pts", None)
        finfo["static_matched"] = int(len(_sm_len)) \
            if _sm_len is not None else 0
        finfo["survival"] = {
            "matched": int(_stage_raw_matched),
            "fg_cold": int(_stage_fg_cold),
            "temporal_pool": int(_stage_temporal),
            "n_app_ok": finfo.get("n_app_ok"),
            "n_enc_ok": finfo.get("n_enc_ok"),
            "n_lab_ok": finfo.get("n_lab_ok"),
            "n_cluster_kept": finfo.get("n_cluster_kept"),
            "kept": finfo.get("kept"),
            "provisional": int(_stage_provisional),
        }
        finfo["provisional_seeds"] = int(_stage_provisional)
        if pools:
            finfo["empty_stage"] = None
        elif attn is None or not attn.has_anchor:
            finfo["empty_stage"] = "pre_bank"
        elif _stage_raw_matched > 0:
            finfo["empty_stage"] = "fg_empty"
        else:
            finfo["empty_stage"] = "no_match"
        # [Build Z8a.1 #5] actual kept seed points on the figure
        # record for x-ray sheets (reporting only; the uniform
        # 150-place web is a separate coverage sample).
        finfo.setdefault(
            "seed_points",
            [[float(x), float(y)] for x, y in np.asarray(kept, float)])
        seeds = seeds_from_points(
            [(float(x), float(y)) for x, y in kept], (h, w), radius=2) \
            if len(kept) else np.zeros((h, w), bool)
        # [Build Z7f audit revision] runner opts in to the general
        # consistency upgrades (library defaults stay legacy): the
        # strict-adjacent-step + bounded-drift shading gate
        # (step <= 15 L*, cumulative <= 35 L* from seed -- no global
        # luminance down-weight) and the multi-scale lstd (3x3/9x9)
        # + energy-gated high-coherence ridge block.  Mask stays
        # independent of depth_order (near != figure).
        # [Build Z8b L2b] ego-compensated backward-flow residual.
        # flow_bwd lives on CURRENT-frame coordinates (same grid as
        # arr); the ego forward model (ego.py:29) c = s*p@R.T + t
        # gives the exact backward prediction p = ((x_cur - t) @ R)/s,
        # so v_res = flow_bwd - (p - x_cur) and g_mot_res is the
        # grad-norm of its Gaussian-smoothed (sigma=1.0) field.
        # Abstain (parallax=None) when flow_bwd is None or no
        # same-frame valid ego_T was stashed.  Inside the eroded
        # warped belief mask ridges are suppressed unless the
        # pre-loop cause map corroborates (MULTI/COLOUR_ONLY/
        # TEXTURE_ONLY; T-junction pixels carry MULTI cause) -- the
        # in-loop ~_near_ok corroboration lives in figure.py.
        _par_map = None
        _par_eroded = None
        _par_corr = None
        if flow_bwd is not None and \
                getattr(self, "_last_ego_T", None) is not None:
            try:
                from scipy.ndimage import gaussian_filter as _gf_r
                from scipy.ndimage import binary_erosion as _erode_r
                _T = self._last_ego_T
                if isinstance(_T, np.ndarray) and _T.shape == (3, 2):
                    _s_e = float(np.linalg.norm(_T[0]))
                    _R_e = _T[:2] / max(_s_e, 1e-9)
                    _t_e = np.asarray(_T[2], float)
                else:
                    _s_e, _R_e, _t_e = _T
                    _s_e = float(_s_e)
                    _R_e = np.asarray(_R_e, float)
                    _t_e = np.asarray(_t_e, float)
                if (_s_e > 1e-6 and np.isfinite(_s_e)
                        and np.isfinite(_R_e).all()
                        and np.isfinite(_t_e).all()):
                    _yy, _xx = np.mgrid[0:h, 0:w]
                    _xc = np.stack([_xx, _yy], axis=-1).astype(float)
                    _pred_bwd = ((_xc - _t_e) @ _R_e) / _s_e - _xc
                    _v_res = np.asarray(flow_bwd, float) - _pred_bwd
                    _vx = _gf_r(_v_res[..., 0], 1.0, mode="nearest")
                    _vy = _gf_r(_v_res[..., 1], 1.0, mode="nearest")
                    _gy1, _gx1 = np.gradient(_vx)
                    _gy2, _gx2 = np.gradient(_vy)
                    _gmr = np.hypot(np.hypot(_gx1, _gy1),
                                    np.hypot(_gx2, _gy2))
                    _par_map = np.clip(_gmr, 0.0, 1.0)
                    if warped is not None and np.shape(warped) == (h, w):
                        _par_eroded = _erode_r(
                            np.asarray(warped, bool), iterations=2)
                    else:
                        _par_eroded = np.zeros((h, w), bool)
                    from p6ext.consensus import \
                        CAUSE_COLOUR_ONLY as _CCO, CAUSE_MULTI as _CMU, \
                        CAUSE_TEXTURE_ONLY as _CTO
                    _par_corr = np.isin(np.asarray(layers.cause),
                                        (_CMU, _CCO, _CTO))
            except Exception:
                _par_map = None
                _par_eroded = None
                _par_corr = None
        _fig_cfg = FigureConfig(
            step_l_gate=15.0, shade_l_gate=35.0,
            texture_coh_hi=0.75, texture_coh_min=0.35,
            # parallax_hard in g_mot_res units: raised 0.10 -> 0.25
            # [Build Z8d Part 1 #2] static-background proxy (eroded
            # complement of the popped mask) measured live on cat1/
            # cat5: cat1 p50/p95/p99 = 0.012/0.107/0.189 (frac>0.10
            # 5.7%, >0.25 0.43%); cat5 p50/p95/p99 =
            # 0.029/0.214/0.461 (frac>0.10 16.4%, >0.25 3.8% -- the
            # cat5 proxy also contains genuinely moving unpopped
            # parts, so its tail overstates static FPR).  At 0.10 the
            # hard map flooded frontier growth with noise vetoes
            # (Z8b clips: cat1 33642 px / 79436 vetoes; cat5 20023 px
            # / 190926 vetoes).  0.25 sits above cat1's static p99.5
            # (0.240); the synthetic moving-disk band (p50 0.36,
            # strong relative motion) still seals at 0.25, diagonal
            # boundary included.  Raising only -- no thinning/NMS:
            # build_figure's 3x3 8-connected dilation would step
            # diagonally across a 1-px diagonal ridge.  Raw
            # layers.motion is untouched.
            parallax_hard=0.25)  # [Part 4] ridge sole path
        region = build_figure(arr, layers, seeds, depth_order=dord,
                              cfg=_fig_cfg,
                              seed_source=seed_source, seed_info=finfo,
                              enclosure=enc_map,
                              parallax=_par_map,
                              parallax_eroded_mask=_par_eroded,
                              parallax_corroborated=_par_corr)
        self.last_depth_order = dord
        # [Build Z8b Bug 0.2] per-cue provenance on EVERY figure
        # record (was inside the temporal-Lab validation branch,
        # so cold-only pops omitted it).
        region.seed_info["cue_edges"] = dict(
            getattr(self, "last_cue_edge_counts", {}) or {})
        if seed_source == "provisional":
            # [Phase B/Addendum-3] provisional pops are render-only:
            # never update persist memory or the colour prototype.
            region.seed_info["provisional_no_store"] = True
        elif region.abstain_reason is None:
            # Prototype purity: refresh the Lab prototype ONLY from
            # this frame's cold-verified kept seed points; a
            # temporal-only pop refreshes geometry but preserves
            # the pure prototype (see TemporalFigurePersistence).
            # Decay: only cold-corroborated pops reset the TTL
            # clock; temporal-only pops age toward expiry.
            # [Build Z7g] corroboration requires >= 3 cold-kept
            # points: one stray fg cold pixel riding a temporal
            # cluster must not reset the TTL clock to zero.
            # [Build Z8d Part 1 #4] tightened by corroboration_ok:
            # substantial cold corroboration (>=20% of kept seeds
            # or >=6 cold points) AND cold-point median Lab within
            # the belief gate of the stored pure prototype (cat5
            # t236 tree-lock: 3 cold minority points on a
            # 90%-temporal drifted cluster reset TTL and overwrote
            # the stored mask).  Failure falls through to the
            # temporal-validation store below (no TTL reset).
            # [p6ext audit] corroboration_ok called DIRECTLY: the
            # old except fell back to a weaker >=3-points rule that
            # silently bypassed corroboration_ok's fraction/Lab
            # gates whenever anything raised.
            from .figure import corroboration_ok as _corr_ok
            _clm = None
            if len(cold_kept_pts) and lab_img is not None:
                _cp = np.round(np.asarray(cold_kept_pts, float)) \
                    .astype(int)
                _cx = np.clip(_cp[:, 0], 0, lab_img.shape[1] - 1)
                _cy = np.clip(_cp[:, 1], 0, lab_img.shape[0] - 1)
                _clm = np.median(np.asarray(lab_img, float)[_cy, _cx],
                                 axis=0)
            _corr = _corr_ok(cold_kept_pts, len(kept),
                             _clm, persist.lab,
                             float(_seed_cfg.lab_gate))
            if _corr:
                persist.store(region.mask, arr,
                              lab_points=cold_kept_pts)
                persist.note_outcome(True, corroborated=True)
            else:
                # [Build Z7f audit fix] temporal-only geometry
                # refresh is VALIDATED against the frozen
                # prototype before it replaces the stored mask:
                # only seed-connected pixels whose Lab lies within
                # the seed filter's belief gate of persist.lab may
                # be stored.  Without this, a leaked growth becomes
                # the new stored geometry and the warp carries the
                # leak forward even though the prototype stayed
                # pure.  (Prototype freeze itself is untouched:
                # preserve_lab=True still applies to what is stored;
                # if nothing is consistent, nothing is stored and
                # the outcome ages the TTL like an abstention.)
                _store_mask = region.mask
                if persist.lab is not None and lab_img is not None:
                    from scipy.ndimage import label as _cc_label
                    _dlab = np.sqrt(
                        ((lab_img
                          - np.asarray(persist.lab, float)) ** 2)
                        .sum(axis=-1))
                    _candm = region.mask & (_dlab <= float(_seed_cfg.lab_gate))
                    _cc, _nc = _cc_label(_candm)
                    _keep = np.unique(_cc[seeds]) if seeds.any() \
                        else np.zeros((0,), int)
                    _keep = _keep[_keep > 0]
                    _vmask = np.isin(_cc, _keep) if _keep.size \
                        else np.zeros_like(_candm)
                    region.seed_info["temporal_validated_px"] = \
                        int(_vmask.sum())
                    region.seed_info["temporal_rejected_px"] = \
                        int(region.mask.sum() - _vmask.sum())
                    _store_mask = _vmask if _vmask.any() else None
                    # [Build Z7g] publish the validated trim on
                    # the REPORTED region too (not only into
                    # persist.store): leaked temporal pixels
                    # (e.g. cat5 t243 horn/perch creep) must stop
                    # propagating into last_figure_region masks
                    # and every metric derived from them.
                    if _store_mask is not None:
                        from scipy.ndimage import binary_erosion \
                            as _berode2
                        from scipy.ndimage import gaussian_filter \
                            as _gfilt
                        from .figure import _fuse_gain as _fg2
                        region.mask = _vmask.copy()
                        region.mask_pixels = int(_vmask.sum())
                        region.contour = region.mask & ~_berode2(
                            region.mask)
                        _pg = np.clip(_gfilt(
                            region.mask.astype(np.float64),
                            float(_fig_cfg.soft_sigma),
                            mode="nearest"), 0.0, 1.0)
                        region.prob = _fg2(
                            enc_map, _pg, dord,
                            tuple(_fig_cfg.ownership_weights))
                    else:
                        region.mask = _vmask.copy()
                        region.mask_pixels = 0
                        region.contour = np.zeros_like(region.mask)
                        # [Build Z7h] match build_figure._abstain:
                        # an abstained region must not carry the
                        # stale fused prob/ownership of the pop it
                        # just rejected (prob dtype preserved).
                        region.prob = np.zeros_like(region.prob)
                        region.ownership = None
                        region.abstain_reason = \
                            "temporal_validation_empty"
                if _store_mask is not None:
                    persist.store(_store_mask, arr, preserve_lab=True)
                    persist.note_outcome(True, corroborated=False)
                else:
                    persist.note_outcome(False)
        else:
            persist.note_outcome(False)
        self.last_figure_region = region
        self._z7e_prev_image = arr.copy()
        return region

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
                   part_id: str = "part",
                   fg_box: Optional[Sequence[float]] = None) -> Optional[str]:
        """Advance one frame; returns the controller liveness reason.

        ``prev_xy``/``cur_xy`` are aligned 2D tracks (background +
        foreground); ``bg_mask`` marks camera-motion witnesses;
        ``tracked_ids`` labels the foreground tracks (graph node ids
        for the tracked rebuild).  Depths, when supplied, belong to
        the PREVIOUS map's view (lifted from it); they are gated by
        `require_frame` against the view recorded at lift time
        (``_depths_view_id``), never by self-consistency.
        """
        self._image = np.asarray(image)
        if fg_mask is None and fg_box is not None:
            # [Build Z9 Part 3] prompted enrollment box -> bool
            # mask at enrollment (same gating path as fg_mask).
            fg_mask = fg_mask_from_box(np.asarray(image).shape, fg_box)
        self._frame_fg_mask = (None if fg_mask is None
                               else np.asarray(fg_mask, dtype=bool).copy())
        # [Build X] current frame's view_id for _refresh_2d rebuilds
        # (self._pm.view_id is stale whenever an unobservable frame
        # skipped the map rebuild).
        self._cur_view_id = str(view_id)
        # [p6ext audit] per-frame z4 gate cache cleared at frame
        # entry (stored at the primary build below, consumed by
        # _refresh_2d on the matching view id).
        self._z4_gate_cache = None
        # [Build Z8b L2b] same-frame-only ego stash cleared at
        # frame entry: a stale ego_T from t-1 must never feed this
        # frame's parallax arbitration.
        self._last_ego_T = None
        # [L7 audit fix 3] slot-0 freeze-frame marker cleared at
        # frame entry: a freeze inside THIS frame's ordinal update
        # must not be aged by this frame's end-of-frame tick.
        self._l7_slot0_frozen_now = False
        # [Build Z9 Part 0.2] per-frame enclosure cache cleared at
        # frame entry: within a frame the freeze witness and
        # _update_figure_gain may share one same-frame enc_map,
        # but a caller reusing/mutating the same ndarray buffer
        # for the next frame must never receive a stale t-1 map.
        self._enc_cache = None
        # [L11 audit fix] keypoint-anisotropy cache likewise dies
        # at frame entry (keyed on view/image/shape as well).
        self._kp_cache = None
        self._cur_part_id = part_id
        self._prev_R = getattr(self, "_cur_R", None)
        self._prev_t = getattr(self, "_cur_t", None)
        self._cur_R = (None if R_cam_part is None
                       else np.array(R_cam_part, float).copy())
        self._cur_t = (None if c_cam is None
                       else np.array(c_cam, float).copy())
        self._cur_ref_dist = ref_dist
        # [Build V] parallax anchor origin = enrollment / first
        # VALID caller pose (any ego state -- not first static
        # frame), so the origin survives early unobservable streaks
        # and moving<->static alternation unchanged.
        if self._cur_R is not None and self._valid_rotation(self._cur_R):
            if not isinstance(getattr(self, "_par_R_anchor", None), dict):
                self._par_R_anchor = {}
            self._par_R_anchor.setdefault(part_id,
                                          np.array(self._cur_R,
                                                   float).copy())
        if prev_graph is not None:
            self._prev_graph = prev_graph
        prev_xy = np.asarray(prev_xy, dtype=float).reshape(-1, 2)
        cur_xy = np.asarray(cur_xy, dtype=float).reshape(-1, 2)
        bg_mask = np.asarray(bg_mask, dtype=bool).reshape(-1)
        wh = (int(self._image.shape[1]), int(self._image.shape[0]))
        # [Build Z3] top-down decay + ego suppression (flag-gated;
        # legacy path bit-identical when off).  Suppressed tids are
        # matched on fg rows by tracked_id; bg rows carry no ids in
        # this API, so they are matched by proximity to the belief's
        # expected foreground points (previous-frame positions).
        self._decay_top_down()
        bg_eff = bg_mask
        _td = getattr(self, "last_top_down_belief", None)
        if (getattr(self, "enable_top_down_feedback", False)
                and _td is not None and _td.active
                and "ego" not in getattr(self, "ablate_top_down",
                                         frozenset())):
            _supp_rows = set()
            _supp_tids = set(getattr(_td, "suppress_from_ego", ()) or ())
            if _supp_tids:
                for _k0, _gi0 in enumerate(np.flatnonzero(~bg_mask)):
                    if _k0 < len(tracked_ids) \
                            and tracked_ids[_k0] in _supp_tids:
                        _supp_rows.add(int(_gi0))
            _exp = getattr(_td, "expected_fg_points", ()) or ()
            if _exp:
                _expa = np.asarray(_exp, float)
                for _gi0 in np.flatnonzero(bg_mask):
                    if float(np.min(np.linalg.norm(
                            _expa - prev_xy[int(_gi0)], axis=1))) <= 4.0:
                        _supp_rows.add(int(_gi0))
            if _supp_rows:
                bg_eff = bg_mask.copy()
                for _gi0 in _supp_rows:
                    bg_eff[_gi0] = False
        # [Build Z8d L10] cold-corroborated F_{t-1} exclusion:
        # prev_xy rows inside the confident (eroded) stored
        # figure mask are still-object tracks, not camera-motion
        # witnesses -- drop them from bg_eff BEFORE estimate_ego.
        # persist.mask lives in t-1 coordinates (the grid prev_xy
        # indexes), so no warp is needed.  Applied ONLY while the
        # remaining witness set still satisfies estimate_ego's own
        # guards (count >= 12 and spatial spread); otherwise the
        # original bg_eff is kept untouched (abstain).  Raw flow /
        # layers.motion / TopDownBelief are never modified; the
        # belief stays read-only and this block is inert when the
        # flag is off or no persisted figure is active.
        self._l10_last_excluded = 0
        if True:  # [Part 4] L10 persist ego-exclusion sole path
            _persist_l10 = getattr(self, "_fig_persist", None)
            if _persist_l10 is not None and _persist_l10.active \
                    and getattr(_persist_l10, "mask", None) is not None:
                try:
                    from scipy.ndimage import binary_erosion as _er_l10
                    _fmask_l10 = np.asarray(_persist_l10.mask, bool)
                    if _fmask_l10.shape == (wh[1], wh[0]) \
                            and _fmask_l10.any() and len(prev_xy):
                        _fcore_l10 = _er_l10(
                            _fmask_l10, structure=np.ones((3, 3), bool),
                            iterations=2)
                        if not _fcore_l10.any():
                            _fcore_l10 = _fmask_l10
                        _fin_l10 = np.isfinite(prev_xy).all(axis=1)
                        _xi_l10 = np.clip(
                            np.where(_fin_l10, prev_xy[:, 0], 0)
                            .round().astype(int), 0, wh[0] - 1)
                        _yi_l10 = np.clip(
                            np.where(_fin_l10, prev_xy[:, 1], 0)
                            .round().astype(int), 0, wh[1] - 1)
                        _inside_l10 = _fin_l10 & _fcore_l10[_yi_l10, _xi_l10]
                        if _inside_l10.any():
                            _cand_l10 = bg_eff & ~_inside_l10
                            from .ego import _spread as _spread_l10
                            if int(_cand_l10.sum()) >= 12 and \
                                    _spread_l10(prev_xy[_cand_l10], wh):
                                self._l10_last_excluded = int(
                                    (bg_eff & _inside_l10).sum())
                                self._l10_excluded_rows += \
                                    self._l10_last_excluded
                                bg_eff = _cand_l10
                except Exception:
                    pass  # abstain: original bg_eff kept
        # [Build Z8a L1] stash the row-aligned static-track witness
        # for _update_ordinal_cues (bg rows have no tracked_ids;
        # bg_eff is the SUPPRESSED mask actually used for ego).
        self._last_bg_tracks = (prev_xy.copy(), cur_xy.copy(),
                                np.array(bg_eff, bool).copy())
        state, ego_T = estimate_ego(prev_xy, cur_xy, bg_eff, wh)
        self._ego_state = state
        # [Build Z2] opt-in ego-regime gate classified HERE, ahead of
        # _ego_ok / build_tracked_map, so TRANSLATION_PARALLAX frames
        # unblock map building (Build Z stamped drift only, after the
        # map decision).  Gate OFF: the legacy estimate_ego path is
        # 100% bit-identical (classify_ego_regime is never called).
        ego_obs = None
        if self.enable_ego_gate:
            ego_obs = classify_ego_regime(prev_xy, cur_xy, bg_eff, wh)
            self.last_ego_obs = ego_obs
            if ego_obs.drift_valid and ego_obs.transform_2d is not None:
                ego_T = ego_obs.transform_2d
        if ego_T is not None:
            self._par_px += float(np.linalg.norm(np.asarray(ego_T[2], float)))
        # [Build Z8b L2b] stash THIS frame's ego for the figure gain's
        # motion-residual parallax (consumed later in the same
        # step_frame by _update_figure_gain; cleared at entry and in
        # _reinit).  Abstain when the regime is
        # TRANSLATION_PARALLAX/UNOBSERVABLE without valid drift -- a
        # bare regime label is not a motion model.
        _stash_ok = ego_T is not None and state != "unobservable"
        if _stash_ok and ego_obs is not None \
                and not bool(getattr(ego_obs, "drift_valid", True)):
            # [p6ext audit] invalid drift under the ego gate blocks
            # the stash on EVERY regime (incl. PLANAR_2D): ego_T
            # here is estimate_ego's fit, never overwritten by a
            # valid transform_2d (that only happens when
            # drift_valid), so it is not a trusted motion model.
            _stash_ok = False
        self._last_ego_T = ego_T if _stash_ok else None
        # [Build X] opt-in known-pose ego bypass (default OFF,
        # legacy bit-identical): a trusted caller pose (valid
        # rotation + finite centre) carries the camera motion when
        # the 2D similarity ego abstains (unobservable) on handheld
        # 3D indoor motion, so tracked-map building and caller-pose
        # parallax proceed. ego.py's gate itself is NOT loosened.
        _pose_trusted = bool(
            getattr(self, "trust_caller_pose", False)
            and self._cur_R is not None
            and self._valid_rotation(self._cur_R)
            and getattr(self, "_cur_t", None) is not None
            and np.all(np.isfinite(
                np.asarray(self._cur_t, float))))
        if self.enable_ego_gate and ego_obs is not None:
            _ego_ok = ((ego_obs.regime is not EgoRegime.UNOBSERVABLE)
                       or _pose_trusted)
        else:
            _ego_ok = (state != "unobservable") or _pose_trusted
        self._depths = list(depths or [])
        # [Build Z3] internal video-built depths (previous frame's
        # window) fill in only when the caller supplied none; they
        # carry the previous map's view_id and are epoch-gated by
        # require_frame below exactly like caller depths.
        if not self._depths and getattr(self, "_pending_video_depths", ()):
            self._depths = list(self._pending_video_depths)
            self._pending_video_depths = ()
        # [Build S / A2] the view the lifted depths actually belong
        # to (the previous map, still self._pm at this point).
        # require_frame gates check against THIS recorded vintage --
        # never self-consistency (depths[0].frame_view_id), which
        # would wave through internally consistent STALE depths.
        self._depths_view_id = (self._pm.view_id
                                if (self._depths
                                    and self._pm is not None) else None)
        self._pass1_cache.clear()
        self._staged_scale = None
        self._staged_accept = None

        fg_idx = np.flatnonzero(~bg_mask)
        # [p6ext audit] finite-row mask computed ONCE: NaN/inf
        # track rows must never enter similarity fits, medians or
        # position maps.  fg_idx itself is NOT shrunk -- it stays
        # positionally aligned with tracked_ids; fitting and
        # aggregating consumers use fg_fin instead.
        finite_xy = np.isfinite(np.asarray(prev_xy, float)).all(axis=1) \
            & np.isfinite(np.asarray(cur_xy, float)).all(axis=1)
        fg_fin = fg_idx[finite_xy[fg_idx]]
        if self.enable_stage2:
            self._cur_positions = {str(n): tuple(cur_xy[i])
                                   for n, i in zip(tracked_ids, fg_idx)
                                   if finite_xy[i]}
        z_by_place: Dict[str, float] = {}
        sig_by_place: Dict[str, float] = {}
        if self._depths and self._pm is not None:
            try:
                for d in require_frame(self._depths,
                                       self._depths_view_id):
                    z_by_place[d.place_id] = float(d.z)
                    _sg = getattr(d, "sigma_z", None)
                    if _sg is not None:
                        sig_by_place[d.place_id] = float(_sg)
            except ValueError:
                z_by_place = {}  # mismatch: no 3D claim this frame
                sig_by_place = {}
        self._head_z_by_tid: Dict[str, float] = {}
        self._head_pid_by_tid: Dict[str, str] = {}
        self._head_place_by_tid: Dict[str, Any] = {}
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
                        self._head_place_by_tid[_tid0] = _pl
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
                    self._head_place_by_tid[_tid] = _pl
                    self._stage2_enroll(
                        _tid, _pl, float(z_by_place[_pl.place_id]), view_id,
                        sigma_z=sig_by_place.get(_pl.place_id))

        # ---- L2 Phase A (always on foreground tracks)
        pred_xy = cur_xy.copy()
        sim = None
        if len(fg_fin) >= 2:
            sim = fit_similarity_2d(prev_xy[fg_fin], cur_xy[fg_fin])
            if sim is not None:
                s, R2, t2 = sim
                pred_xy[fg_fin] = s * prev_xy[fg_fin] @ R2.T + t2

        # ---- L2 Phase B (observable depth only): deform-graph residuals
        # [Build R fix] keyed by PERSISTENT track id, never place_id:
        # place_ids churn every rebuild, so a place_id-keyed graph
        # silently obs-serves stale/wrong nodes (residual spikes).
        deform_pred: Dict[str, np.ndarray] = {}
        if z_by_place and self._pm is not None:
            _rest_items = [(p, float(z_by_place[p.place_id]))
                           for p in self._pm.places
                           if p.place_id in z_by_place]
            # [Build X] Pinhole singularity guard: without a
            # calibrated focal length the _backproject f=extent
            # convention still feeds Z=z into Pinhole, which clamps
            # Z<=0 (centered orbit_depth values) to 1e-6 and blows
            # projections up to ~1e8 px.  Centered coords therefore
            # fall back to Ortho(1.0) on raw (x_px, y_px, z); the
            # metric Pinhole rest is kept whenever focal_px is set
            # OR every rest depth is positive.
            _use_pinhole = bool(self.focal_px) or all(
                _z > 0 for _, _z in _rest_items)
            rest: Dict[str, np.ndarray] = {}
            for p, _z in _rest_items:
                # [Build V] ONE consistent unit system: metric
                # XYZ via _backproject.  Was [x_px, y_px, z_m]
                # under Ortho(1.0) -- Z flattened by f/Z (~11-15x)
                # in the ARAP rest shape, so out-of-plane rotation
                # read as ~11x strain.
                rest[self.tracks.register(p.place_id)] = (
                    self._backproject(p, _z) if _use_pinhole
                    else np.array([float(p.anchor[0]),
                                   float(p.anchor[1]), _z]))
            if len(rest) >= 4:
                # [Build V] graph projector matching the metric rest
                # frame: calibrated Pinhole when focal_px is known,
                # else the _backproject f=extent convention -- never
                # Ortho(1.0) on mixed units again.
                # [Build X] except the centered-coords fallback
                # above, where Ortho(1.0) is the consistent choice.
                _hh2, _ww2 = self._image.shape[:2]
                if _use_pinhole:
                    _f_used = (float(self.focal_px) if self.focal_px
                               else max(float(self._pm.extent), 1.0))
                    _dg_proj = Pinhole(_f_used, (_ww2 - 1) / 2.0,
                                       (_hh2 - 1) / 2.0)
                else:
                    _dg_proj = Ortho(1.0)
                # [Build S] incremental graph: keep the learned
                # (Q, R, cut_set) across frames; add newborns and
                # drop vanished tracks instead of rebuilding (which
                # wiped the deformation state every track change).
                try:
                    dg = self._deform
                    # [Build X] rebuild if the projector class
                    # changed (e.g. Pinhole -> Ortho fallback):
                    # incremental add/remove would mix rest units.
                    if (dg is None or not getattr(dg, "rest", None)
                            or type(getattr(dg, "proj", None))
                            is not type(_dg_proj)):
                        dg = DeformGraph(_dg_proj,
                                         sigma_px=self.controller.sigma)
                        dg.build(rest)
                    else:
                        dg.remove([t for t in list(dg.rest)
                                   if t not in rest])
                        for _t3, _xyz3 in rest.items():
                            if _t3 not in dg.rest:
                                dg.add(_t3, _xyz3)
                        if not dg.rest:
                            dg.build(rest)
                    self._deform = dg
                except Exception:
                    try:
                        _dg2 = DeformGraph(_dg_proj,
                                           sigma_px=self.controller.sigma)
                        _dg2.build(rest)
                        self._deform = _dg2
                    except Exception:
                        self._deform = None
                if self._deform is not None:
                    # [Build S] observations matched by TRACK ID:
                    # tid -> head place (prev epoch) -> node whose
                    # previous position (_positions2d) sits at that
                    # anchor -> its current fg row.  No current-frame
                    # <0.5*support_radius proximity guessing.
                    _node_cur = {tracked_ids[k]: cur_xy[gi]
                                 for k, gi in enumerate(fg_idx)
                                 if k < len(tracked_ids) and finite_xy[gi]}
                    _prev_by_node = self._positions2d or {}
                    _sr = float(getattr(self._pm, "support_radius", 0.0)
                                or 0.0)
                    obs_uv: Dict[str, Tuple[np.ndarray, float]] = {}
                    # [Build U] prev-node candidates in distance
                    # order (the single-nearest rule starved Phase B
                    # when the nearest node was a dead replenishment
                    # track).  [Build V] the scan is now a GLOBAL
                    # 1-to-1 assignment: every (dist, tid, node)
                    # triple within the support radius competes
                    # nearest-first and each living node is claimed
                    # by at most one graph track -- the Build U
                    # per-track greedy let several Places collapse
                    # onto one surviving track across seams/parts.
                    obs_uv = self._phaseb_assign(rest, _node_cur,
                                                 _prev_by_node, _sr)
                    if obs_uv:
                        # [L11] anisotropic keypoint side-car (opt-in;
                        # flag off -> meta None and the legacy step).
                        _aniso_meta = self._kp_aniso_for_obs(obs_uv, _sr)
                        # [Part 4] anisotropic kp sole path (flag deleted).
                        self._deform.step(obs_uv, aniso_meta=_aniso_meta)
                        _dpos = self._deform.positions()
                        if _dpos:
                            _pxy_all = self._deform.proj.project(
                                np.array(list(_dpos.values()), float))
                            for _tid3, _xy3 in zip(_dpos, _pxy_all):
                                deform_pred[_tid3] = np.asarray(_xy3,
                                                              float)

        # [Build R] Phase B refinement engages only when Phase A is
        # actually failing (median fg residual > 2 sigma): on dense
        # near-rigid steps the coarse deform graph (node spacing +
        # nearest-row obs assignment) ADDS ~3px error vs the ~0.1px
        # similarity fit.  Rigid tracks keep the Phase A prediction.
        _phaseA_med = None
        if len(fg_fin):
            _phaseA_med = float(np.median(np.linalg.norm(
                cur_xy[fg_fin] - pred_xy[fg_fin], axis=1)))
        _use_phaseB = bool(deform_pred) and _phaseA_med is not None \
            and _phaseA_med > 2.0 * float(self.controller.sigma)
        new_map_built = False
        geoms_reused = False
        # ---- L1 tracked map (zero-Gabor), skipped when unobservable
        # [Build X] unless the opt-in trusted caller pose bypasses
        # the 2D ego abstention (_ego_ok).
        if _ego_ok and self._prev_graph is not None:
            positions = {tracked_ids[k]: tuple(map(float, pred_xy[gi]))
                         for k, gi in enumerate(fg_idx)
                         if k < len(tracked_ids) and finite_xy[gi]}
            if _use_phaseB:
                for k, gi in enumerate(fg_idx):
                    if k >= len(tracked_ids):
                        break
                    if not finite_xy[gi]:
                        continue
                    pred = pred_xy[gi]
                    best_pid, best_d = None, None
                    base_places = self._pm.places if self._pm is not None else ()
                    # [Build V] match in the PREVIOUS epoch: self._pm
                    # anchors live at t-1, so compare against
                    # prev_xy[gi] (same epoch), not the frame-t
                    # Phase-A prediction (epoch mixing snapped
                    # tracks to wrong deform nodes under motion).
                    _prev_gi = prev_xy[gi]
                    # [Build Z9.5 F1] same support-radius bound as
                    # the assembly assignment: a far fg track must
                    # not snap its Phase-B prediction onto an
                    # unrelated place's deform node.
                    _sr_pb = float(getattr(self._pm, "support_radius",
                                           0.0) or 0.0) \
                        if self._pm is not None else 0.0
                    for place in base_places:
                        dd = float(np.hypot(place.anchor[0] - _prev_gi[0],
                                            place.anchor[1] - _prev_gi[1]))
                        if _sr_pb > 0 and dd >= _sr_pb:
                            continue
                        if best_d is None or dd < best_d:
                            best_pid, best_d = place.place_id, dd
                    tid_prev = self.tracks.track_of(best_pid) \
                        if best_pid else None
                    if tid_prev in deform_pred:
                        positions[tracked_ids[k]] = tuple(
                            map(float, deform_pred[tid_prev]))
                        pred_xy[gi] = np.asarray(deform_pred[tid_prev],
                                                 dtype=float)
            # [Build Z9.5 F2] live background nodes stay current:
            # match bg rows to prev-graph anchors by prev-epoch
            # proximity (greedy 1-to-1, KD-tree), then update those
            # nodes to their CURRENT tracked coords.  Scene-graph
            # population is decoupled from fg identity (fg_idx /
            # _positions2d / cold seeds unchanged); tracked_view_
            # input prunes only nodes no live row explains, floored
            # at PLACE_MIN anchors, so low-fg frames cannot starve
            # the tracked rebuild / belief / freeze.
            _prev_anchors = getattr(
                getattr(self._prev_graph, "subgraph", None),
                "anchor_of_node", None) or {}
            if _prev_anchors and len(bg_mask) == len(prev_xy):
                try:
                    from scipy.spatial import cKDTree as _CKD
                    _sr_pm = float(getattr(self._pm, "support_radius",
                                           0.0) or 0.0) \
                        if self._pm is not None else 0.0
                    _tol = max(2.0, 0.25 * _sr_pm)
                    _nids = list(_prev_anchors)
                    _acoords = np.asarray(
                        [_prev_anchors[n] for n in _nids], float)
                    _bg_rows = np.flatnonzero(bg_mask & finite_xy)
                    if len(_bg_rows) and len(_acoords):
                        _dd, _ii = _CKD(_acoords).query(
                            prev_xy[_bg_rows], k=1)
                        _cand = sorted(
                            (float(_dd[j]), int(_bg_rows[j]),
                             _nids[int(_ii[j])])
                            for j in range(len(_bg_rows))
                            if float(_dd[j]) <= _tol
                            and _nids[int(_ii[j])] not in positions)
                        _used_gi, _used_nid = set(), set()
                        for _d, _gi, _nid in _cand:
                            if _gi in _used_gi or _nid in _used_nid:
                                continue
                            positions[_nid] = tuple(
                                map(float, cur_xy[_gi]))
                            _used_gi.add(_gi)
                            _used_nid.add(_nid)
                except (ValueError, ImportError):
                    pass
            _z4reg, _z4fgm, _z4gate = self._z4_motion_gate(fg_mask)
            # [p6ext audit] cache this frame's gate result so a
            # same-frame _refresh_2d reuses it instead of calling
            # the gate twice (double _z4_gate_calls + region age).
            self._z4_gate_cache = (str(view_id),
                                   (_z4reg, _z4fgm, _z4gate))
            #: [Build Z5] pinned enrollment-scale pooling (see
            #: _refresh_2d); retries keep the pin for scale identity.
            _pin_sup = (float(getattr(self, "_z5_pin_support", 0) or 0)
                        or None)
            # [Phase B/Addendum-1] ego similarity from bg tracks,
            # stashed for _refresh_2d (same-frame reuse).
            _ego_sim = _ego_similarity_2d(prev_xy, cur_xy, bg_mask)
            self._ego_sim_2d = _ego_sim
            # [L8] primary builds carry the enclosure interior too
            # (single helper shared with _refresh_2d; (None, False)
            # when the flag is off -> legacy bit-identical).
            _imap = self._l8_interior_map()  # [Part 4] unconditional L8
            pm_new, geoms_new, geoms_reused = build_tracked_map(
                self._prev_graph, self._image, positions,
                view_id=view_id, object_id=object_id,
                live_ids=set(positions),
                prev_geoms=self._geoms,  # [Part 3] fg_mask/gate kwargs deleted with v2
                region=_z4reg,
                support_radius=_pin_sup, coverage_fill=True,
                interior_map=_imap, ego_sim=_ego_sim)
            # [Build Z9 Part 3] mask-gated prompted builds count gated
            _ungated_new = _z4reg is None and not _z4gate
            if pm_new is None and _z4reg is not None:
                # [Build Z4] gated abstention -> legacy rebuild
                # (documented build_tracked_map fallback contract).
                pm_new, geoms_new, geoms_reused = build_tracked_map(
                    self._prev_graph, self._image, positions,
                    view_id=view_id, object_id=object_id,
                    live_ids=set(positions),
                    prev_geoms=self._geoms,  # [Part 3] fg_mask kwarg deleted with v2
                    support_radius=_pin_sup, coverage_fill=True,
                    interior_map=_imap, ego_sim=_ego_sim)
                _ungated_new = pm_new is not None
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
                if _ungated_new and getattr(
                        self, "_z5_pin_support", None) is None:
                    #: first un-gated build defines enrollment scale
                    #: (getattr-guarded stub-map tolerance, as above)
                    _sup = float(getattr(pm_new, "support_radius", 0.0)
                                 or 0.0)
                    if _sup > 0.0:
                        self._z5_pin_support = _sup
                self._pm, self._geoms = pm_new, geoms_new
                self._z5_pm_gated = not _ungated_new
                self._pass1_cache.clear()

        # ---- assemble PartObs on the current map
        info: Dict[str, float] = {}
        residual: Dict[str, np.ndarray] = {}
        canon: Dict[str, np.ndarray] = {}
        drift_resid: Dict[str, np.ndarray] = {}
        _records: List[Tuple[str, float, np.ndarray, Optional[np.ndarray]]] = []
        parallax = 0.0
        # [Build X] never re-associate current-frame tracks against
        # a STALE map: on unobservable frames (no bypass) self._pm
        # is frozen at an older epoch, and nearest-anchor matching
        # against it silently mis-registers tids.  Assembly runs
        # only on a current-frame map (pm.view_id == view_id), or on
        # the legacy observable path (bit-identical).
        if self._pm is not None and (
                self._pm.view_id == view_id
                or state != "unobservable"):
            # [Build Z9.5 F1] bounded 1-to-1 fg->place assignment
            # (greedy nearest-first within support_radius, the
            # _phaseb_assign pattern): the old unbounded nearest
            # scan let far/noise fg tracks claim ANY place and
            # silently overwrite a cat place's lk binding (many
            # tracks -> one tid).  Stub maps without a usable
            # support_radius keep the legacy unbounded behaviour.
            _asm_places = list(self._pm.places)
            _sr_asm = float(getattr(self._pm, "support_radius", 0.0)
                            or 0.0)
            _asm = {}
            if _asm_places and len(fg_idx):
                _n_asm = min(len(fg_idx), len(tracked_ids))
                _pred_pts = pred_xy[[int(fg_idx[_k2])
                                     for _k2 in range(_n_asm)]]
                _anch_pts = [pl.anchor for pl in _asm_places]
                for _k2, _pi in greedy_place_assignment(
                        _pred_pts, _anch_pts, _sr_asm).items():
                    _asm[_k2] = _asm_places[_pi].place_id
            for k, gi in enumerate(fg_idx):
                if k >= len(tracked_ids):
                    break
                if not finite_xy[gi]:
                    continue
                pred = pred_xy[gi]
                best_pid = _asm.get(k)
                if best_pid is None:
                    continue
                # pred already carries the Phase-B refinement (per-track,
                # matched on the PREVIOUS map above); never look
                # deform_pred up by place_id -- ids churn per rebuild
                # and the same string is a different anchor next frame.
                rvec = cur_xy[gi] - pred
                tid = self.tracks.register(best_pid)
                # [Build Z3] TrackIDMap tid -> caller (LK) tid for
                # identity-correct cue linking (see ordinal helper).
                if k < len(tracked_ids):
                    self._lk_by_track2d[tid] = tracked_ids[k]
                place = self._pm.by_id[best_pid]
                # [L8] enclosure-interior figure weights can run
                # near zero on cluttered borders; floor the
                # consumer-facing weight so tracked places never
                # vanish from info on that basis alone.
                #: [Part 4] L8 unconditional -> floor unconditional.
                info[tid] = max(0.25, float(place.figure_weight))
                residual[tid] = rvec
                # [Build S] Drift input: obs - rigid prediction from
                # ANCHOR geometry (background ego similarity applied
                # to the prev-epoch anchor), NOT the post-L2
                # residual (keyframe.Drift contract).
                # [Build X] when no anchor prediction exists (ego
                # unobservable or no prev-epoch head place), ABSTAIN
                # for this tid instead of silently substituting the
                # post-L2 residual rvec (already deform-absorbed --
                # drift would be underestimated on unobservable
                # streaks).
                _hp_d = getattr(self, "_head_place_by_tid", {}).get(tid)
                if ego_T is not None and _hp_d is not None:
                    _es, _eR, _et = ego_T
                    drift_resid[tid] = cur_xy[gi] - (
                        _es * (_eR @ np.asarray(_hp_d.anchor, float))
                        + _et)
                _canon_tid = None
                _z_tid = getattr(self, "_head_z_by_tid", {}).get(tid)
                _hp = getattr(self, "_head_place_by_tid", {}).get(tid)
                if _z_tid is not None and _hp is not None:
                    # [Build S] same-epoch head point (prev anchor +
                    # prev z), expressed in the PART frame when the
                    # track is enrolled -- never a current-anchor /
                    # prev-z mix in a camera-rotating frame.
                    # Scale-normalised to O(1) for PatchMap.
                    _P = self._backproject(_hp, float(_z_tid))
                    _f_used = (float(self.focal_px) if self.focal_px
                               else max(float(self._pm.extent), 1.0))
                    _ent = (self._parts.get(
                        self._track_part.get(tid, part_id))
                        if self.enable_stage2 else None)
                    if _ent is not None and _ent.get("R_ref") is not None:
                        _Pw = self._to_part_frame(
                            _P, _ent,
                            getattr(self, "_prev_R", "cur"),
                            getattr(self, "_prev_t", "cur"))
                        _vals = _ent.get("canon") or {}
                        _L = (float(np.ptp(np.array(
                            list(_vals.values()), float), axis=0).max())
                            if _vals else 0.0)
                        if not (_L > 1e-9):
                            _L = max(float(self._pm.extent), 1e-9) \
                                * (float(_z_tid) / _f_used)
                        _canon_tid = _Pw / _L
                    else:
                        _L0 = max(float(self._pm.extent), 1e-9) \
                            * (float(_z_tid) / _f_used)
                        _canon_tid = _P / _L0
                    canon[tid] = _canon_tid
                    # (Stage-2 canonical enrollment happens at the
                    # step head from prev-epoch consistent pairs.)
                _records.append((tid, float(place.figure_weight), rvec,
                                 _canon_tid))
            # [Build Z9.5 F1] prune lk bindings for tids not seen in
            # this frame's assembly (dead tracks / lost places) so
            # recycled tids never inherit a stale LK identity.
            if getattr(self, "_lk_by_track2d", None):
                self._lk_by_track2d = {
                    _t: _lk for _t, _lk in self._lk_by_track2d.items()
                    if _t in info}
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
            # [Build X] trusted-pose bypass frames (unobservable 2D
            # ego, valid caller pose) take the same caller-angle
            # parallax path as static-camera caller-pose frames.
            if getattr(self, "_cur_R", None) is not None and (
                    state == "static" or _pose_trusted):
                # [Build U] caller-supplied poses define the viewpoint
                # change directly.  The ego-translation proxy above is
                # identically zero on a static-camera turntable (the
                # OBJECT rotates), which starved L4 3D verification on
                # real COIL-20 despite correct depths + poses flowing
                # in (verify_cloud calls = 0).  Angle of
                # R_cur @ R_anchor^T since the last ACCEPTED anchor;
                # ego-moving frames keep the legacy proxy bit-identical.
                # [Build V] per-part validated anchors (dict);
                # unvalidated caller rotations never enter acos.
                if not isinstance(getattr(self, "_par_R_anchor", None),
                                  dict):
                    self._par_R_anchor = {}
                _anch4 = self._par_R_anchor.get(part_id)
                if _anch4 is None and self._valid_rotation(self._cur_R):
                    _anch4 = np.array(self._cur_R, float).copy()
                    self._par_R_anchor[part_id] = _anch4
                if _anch4 is not None \
                        and self._valid_rotation(self._cur_R):
                    parallax = max(parallax,
                                   self._rot_angle(self._cur_R, _anch4))
        self._drift_by_tid = drift_resid
        _prev_positions2d = dict(getattr(self, "_positions2d", {}) or {})
        self._positions2d = {tracked_ids[k]: tuple(map(float, cur_xy[gi]))
                             for k, gi in enumerate(fg_idx)
                             if k < len(tracked_ids) and finite_xy[gi]}
        # [Build Z2] Phase-A predictions (pm anchors sit there) for
        # the cue paths' tid->place linking.
        self._pred2d = {tracked_ids[k]: tuple(map(float, pred_xy[gi]))
                        for k, gi in enumerate(fg_idx)
                        if k < len(tracked_ids) and finite_xy[gi]}
        _resid_med = (float(np.median([float(np.linalg.norm(v))
                                       for v in residual.values()]))
                      if residual else None)
        _fl = {"ego": state, "tracked_map": new_map_built,
               "geoms_reused": bool(geoms_reused),
               "n_info": len(info),
               "parallax_rad": parallax,
               "residual_med_px": _resid_med}
        if ego_obs is not None:
            _fl["ego_regime"] = ego_obs.regime.name
        self.frame_log.append(_fl)
        if self.enable_stage2 and _records:
            obs_list = self._assemble_part_obs(_records, part_id,
                                               R_cam_part, c_cam,
                                               parallax, ref_dist)
        else:
            obs_list = [PartObs(part_id=part_id, info=info,
                                residual_px=residual, R_cam_part=R_cam_part,
                                c_cam=c_cam, canon=canon, parents={},
                                J_new=None, parallax_rad=parallax,
                                ref_dist=ref_dist,
                                drift_residual_px=drift_resid)]
        # [Build Z2 hooks] opt-in (default OFF -> bit-identical).
        # The ego gate was already classified ahead of _ego_ok
        # above; here it only stamps the drift abstention (Build
        # Y/X semantics preserved: absent == abstain, never the
        # post-L2 residual).
        if self.enable_ego_gate and ego_obs is not None \
                and not ego_obs.drift_valid:
            for _o in obs_list:
                _o.drift_residual_px = {}
        # Ordinal cues BEFORE controller.step so _build_inputs sees
        # the fused pairs this frame (resets to () on stale/no map).
        # [Part 4] ordinal scope unconditional (motion-gated places sole path; legacy else deleted).
        self._update_ordinal_cues(
            _prev_positions2d, dict(self._positions2d),
            bg_tracks=getattr(self, "_last_bg_tracks", None))
        # [L7 completion] once-per-frame provisional slot-0 ageing
        # (fresh verdict; revocation clears the coasted Z4 region
        # immediately -- see _l7_slot0_tick).
        self._l7_slot0_tick()  # [Part 4] unconditional
        # [Build Z8a L2a] per-cue edge-count provenance into this
        # frame's log entry (appended above, before the ordinal
        # scope ran -- patch in place so stats.json carries it).
        if self.frame_log:
            self.frame_log[-1]["cue_edges"] = dict(
                getattr(self, "last_cue_edge_counts", {}) or {})
        if self.enable_rigidity_2d:
            for _o in obs_list:
                if _o.R_cam_part is None:
                    # _positions2d is this frame's fg track positions
                    # (tid-aligned by construction); the draft's
                    # zip(tracked_ids, cur_xy, bg_mask) misaligns when
                    # tracked_ids is the fg subset, so it is not used.
                    _now = dict(self._positions2d)
                    _part = _o.part_id
                    _ref = self._ref2d.get(_part)
                    if _ref is None:
                        # [p6ext audit] with ref2d population ON the
                        # reference starts EMPTY: the population
                        # branch below then increments _rig2d_frame
                        # once (to 1) and admits every track at first
                        # sight, stamping _seen/_setat.  Pre-populating
                        # dict(_now) skipped the _setat stamp (track
                        # age then read as 0 forever).  No increment
                        # here -- the branch below owns the counter.
                        _ref = {}  # [Part 4] population unconditional
                        self._ref2d[_part] = _ref
                        self._ref2d_age[_part] = 0
                    # [Build Z4 opt-in] maintained reference
                    # population: admit new fg tracks at first
                    # sight, retire tracks unseen >30 hook
                    # frames, re-anchor individual tracks older
                    # than 90 frames.  Overlap then tracks the
                    # live fg population instead of collapsing
                    # under fg-label churn (legacy: fixed set,
                    # 189 refreshes/336 frames on cat1).
                    self._rig2d_frame = int(
                        getattr(self, "_rig2d_frame", 0)) + 1
                    _fr = self._rig2d_frame
                    _seen = self._ref2d_seen.setdefault(_part, {})
                    _setat = self._ref2d_set.setdefault(_part, {})
                    for _t, _xy in _now.items():
                        _seen[_t] = _fr
                        if _t not in _ref or \
                                _fr - int(_setat.get(_t, _fr)) > 90:
                            _ref[_t] = _xy
                            _setat[_t] = _fr
                    for _t in list(_ref.keys()):
                        if _t not in _now and \
                                _fr - int(_seen.get(_t, _fr)) > 30:
                            del _ref[_t]
                            _seen.pop(_t, None)
                            _setat.pop(_t, None)
                    self._ref2d[_part] = _ref
                    _overlap = sum(1 for _t in _now if _t in _ref)
                    # [Build Z3] hysteresis: a single transient dip
                    # below 6 is absorbed (grace count); refresh only
                    # after 2 consecutive low-overlap frames, or
                    # immediately when overlap collapses below 3.
                    # split_ready below still refreshes immediately.
                    if _overlap < 6 and _now:
                        self._ref2d_low[_part] = \
                            int(self._ref2d_low.get(_part, 0)) + 1
                    else:
                        self._ref2d_low[_part] = 0
                    if _overlap < 6 and _now:
                        self.ref2d_grace_hits += 1
                    _ids = [t for t in _now if t in _ref]
                    if _ids:
                        # place->tid for dorsal component labelling:
                        # inverted _head_pid_by_tid wins, else the
                        # nearest-place link on predicted positions.
                        _near = {}
                        _pm_cur = (self._pm is not None
                                   and self._pm.view_id == getattr(
                                       self, "_cur_view_id", None))
                        if _pm_cur:
                            try:
                                _near = nearest_place_by_tid(
                                    self._pm,
                                    getattr(self, "_pred2d", {}) or _now)
                            except Exception:
                                _near = {}
                        _p2t = {str(_pid): _tid for _tid, _pid in _near.items()}
                        _p2t.update({str(_pid): _tid for _tid, _pid in
                                     (getattr(self, "_head_pid_by_tid", {})
                                      or {}).items()})
                        _scene2d = getattr(self, "last_dorsal_scene", None)
                        if _scene2d is None and _pm_cur and len(_ids) >= 6:
                            try:
                                _pid_of = {str(_tid): _pid for _tid, _pid
                                           in _near.items()}
                                _pid_of.update({str(_tid): _pid for _tid, _pid
                                                in (getattr(
                                                    self, "_head_pid_by_tid",
                                                    {}) or {}).items()})
                                _disp2d = {}
                                for _t in _ids:
                                    _pid = _pid_of.get(str(_t))
                                    if _pid is not None and _t in _ref:
                                        _disp2d[_pid] = (
                                            float(_now[_t][0] - _ref[_t][0]),
                                            float(_now[_t][1] - _ref[_t][1]))
                                _scene2d = _dorsal.analyze(
                                    self._pm,
                                    _dorsal.tracked(self._pm, _disp2d))
                            except Exception:
                                _scene2d = None
                        # [Build Z9.5 F15] population mode anchors
                        # each track's ref at a different epoch;
                        # pass the set-at labels so the test fits
                        # ONE common-epoch cohort (legacy mode's
                        # dict snapshot is single-epoch -> None).
                        _epochs2d = None
                        _setat_now = self._ref2d_set.get(_part, {})
                        _epochs2d = [_setat_now.get(t, -1)
                                     for t in _ids]
                        self.last_rigidity_2d = rigidity_2d_test(
                            _part,
                            np.array([_ref[t] for t in _ids]).reshape(-1, 2),
                            np.array([_now[t] for t in _ids]).reshape(-1, 2), _ids,
                            self._persist2d.setdefault(_part, Persist(3)),
                            dorsal_scene=_scene2d, place_to_tid=_p2t,
                            epochs=_epochs2d)
                        if self.last_rigidity_2d.split_ready:
                            _lab = self.last_rigidity_2d.labels
                            # [L15a Site A] instant deform-graph cut on
                            # the confirmed 2D split.  ``_lab`` is keyed
                            # by caller (LK) track ids; the deform graph
                            # is keyed by TrackIDMap tids
                            # (`_deform.build(rest)`, rest keyed by
                            # ``self.tracks.register(...)``), so labels
                            # are translated through the inverse of
                            # ``_lk_by_track2d`` (TrackIDMap tid -> LK
                            # tid).  This frame's Phase-B step already
                            # ran above, so cuts take effect from the
                            # NEXT step (t+1).  Opt-in; flag off is a
                            # no-op and hysteresis cutting is unchanged.
                            if getattr(self, "_deform", None) is not None:  # [Part 4] instant cut sole path
                                try:
                                    _mapped = {
                                        _tk: _lab[_lk]
                                        for _tk, _lk in
                                        (getattr(self, "_lk_by_track2d",
                                                 {}) or {}).items()
                                        if _lk in _lab}
                                    if _mapped:
                                        self._deform.cut_by_labels(_mapped)
                                except (TypeError, ValueError,
                                        KeyError, AttributeError,
                                        IndexError):
                                    pass
                            _pts = [np.array([_now[t] for t in _ids
                                              if t in _lab
                                              and _lab[t] == _k]).reshape(-1, 2)
                                    for _k in (0, 1)]
                            if all(len(_pp) >= 3 for _pp in _pts):
                                try:
                                    _g2d = _partgraph.build_2d(_pts)
                                except ValueError:
                                    _g2d = None
                                self.last_graph_2d = _g2d
                                if _g2d is not None:
                                    # [Build Z3] register pose-less
                                    # child parts + Stage-3 matching
                                    # strictly 2D-vs-2D (scores only
                                    # in stage3_2d_*, never Evidence).
                                    self._register_split_2d(
                                        _part, _lab, _ids, _now)
                                    _prev_g2d = getattr(
                                        self, "_prev_graph_2d", None)
                                    if _is_2d_graph(_prev_g2d) \
                                            and _is_2d_graph(_g2d):
                                        try:
                                            _sc2, _pr2 = _partgraph.match(
                                                _prev_g2d, _g2d,
                                                float(getattr(
                                                    self, "stage3_z", 0.0)),
                                                gamma=float(getattr(
                                                    self, "stage3_gamma",
                                                    1.0)))
                                            self.stage3_2d_scores[_part] = \
                                                float(_sc2)
                                            self.stage3_log.append({
                                                "kind": "stage3_2d",
                                                "part": _part,
                                                "score": float(_sc2),
                                                "pairs": [[int(a), int(b)]
                                                          for a, b in _pr2],
                                                "view": getattr(
                                                    self, "_cur_view_id",
                                                    None)})
                                        except Exception:
                                            pass
                                    self._prev_graph_2d = _g2d
                            # [Build Z2] re-anchor after a confirmed
                            # split: the next test measures from the
                            # post-split frame, Persist restarts.
                            self._ref2d[_part] = dict(_now)
                            self._ref2d_age[_part] = 0
                            self._ref2d_low[_part] = 0
                            self._ref2d_seen[_part] = {
                                _t: self._rig2d_frame for _t in _now}
                            self._ref2d_set[_part] = {
                                _t: self._rig2d_frame for _t in _now}
                            self._persist2d[_part] = Persist(3)
                            self.ref2d_refreshes += 1
                    # age advances every hook frame (even when no
                    # test ran, e.g. an empty frame-0 anchor) so the
                    # overlap refresh can always fire later.
                    self._ref2d_age[_part] = \
                        int(self._ref2d_age.get(_part, 0)) + 1
        # [Build Z3] internal depth build (pending for next frame),
        # 2.5D object model summary, top-down belief update -- all
        # flag-gated internally, no-ops when their flags are off.
        self._video_depth_build()
        self._build_object_model_2d()
        self._update_top_down_belief()
        # [Build Z9.5 F7] 2D-only liveness: with no depths the
        # controller can never anchor (n_anchored == 0 forever),
        # so its "never acquired" watchdog would spuriously
        # reinit after 90 quiet frames despite a valid tracked
        # map.  In 2D-only mode a valid current-frame map IS
        # liveness; keyframe.py's contract stays untouched.
        if not getattr(self, "_depths", None) \
                and getattr(self, "_pm", None) is not None \
                and getattr(self._pm, "view_id", None) == view_id:
            try:
                self.controller.live.alive()
            except Exception:
                pass
        why = self.controller.step(obs_list)
        if self.enable_stage2:
            self._stage2_check(view_id, z_by_place, _records)
        if self.enable_stage3:
            self._stage3_update(str(view_id))
        # [Build Z7e] read-only F gain layer (flag-gated no-op when
        # off; never feeds the controller/maps above).
        self._update_figure_gain(image)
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
            # [Build S] {place_id: track_id} snapshot: TrackIDMap.bind
            # pops old place_ids on rebind, so retroactive keyframe
            # consumers must read identity from HERE, not the live map.
            "track_ids": {pl.place_id: self.tracks.track_of(pl.place_id)
                          for pl in self._pm.places
                          if self.tracks.track_of(pl.place_id) is not None},
        })

    def _leaf_children(self, pid: str) -> List[str]:
        """Active leaf descendants of ``pid`` in the split tree.

        [Build V] was a direct-children lookup: after a SECOND-level
        split (part:a -> part:a:a/b) _parts["part:a"] is popped, so
        direct lookup skipped the whole part:a subtree and newborn
        tracks routed unconditionally into part:b.  Leaves are
        children still present in _parts with enrolled canon;
        popped intermediates are walked through recursively."""
        out: List[str] = []
        for cid in list(self._split_children.get(pid) or []):
            cp = self._parts.get(cid)
            if cp is not None and cp.get("canon"):
                out.append(cid)
            else:
                out.extend(self._leaf_children(cid))
        return out

    def _stage2_enroll(self, tid: str, place: Any, z: float,
                       view_id: str,
                       sigma_z: Optional[float] = None) -> None:
        """Canonical enrollment: the FIRST measured depth for a track,
        back-projected into the part frame.  The part frame is the
        reference camera frame (origin at its centre), frozen at the
        part's first enrollment; canonical points never move."""
        if tid in self._track_part:
            return
        pid = getattr(self, "_cur_part_id", "part")
        kids = self._leaf_children(pid)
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
            pid, {"canon": {}, "persist": Persist(n=3),
                  "baseline": float(self.stage2_baseline)})
        if not part.get("_baseline_calibrated") and sigma_z is not None:
            # [Build S] enrollment baseline: freeze the effective
            # triangulation baseline that makes reference_cov's
            # depth sigma match the ENROLLMENT depth sensor's
            # sigma_z (at the tracker-fixed sigma_px convention of
            # the rigidity test; [Z9.5 CP4] 2.0 -> 1.0 with the
            # recalibrated sigma floor):  sz = Z^2 sqrt(2) sigma_px
            # / (f b) == sigma_z  =>  b = Z^2 sqrt(2) * 1 / (f *
            # sigma_z).  Frozen thereafter -- X_ref uncertainty
            # must not shrink (or grow) as the camera moves.
            try:
                _sz = float(sigma_z)
                _zz = float(z)
                _f = (float(self.focal_px) if self.focal_px
                      else (max(float(self._pm.extent), 1.0)
                            if self._pm is not None else 0.0))
                if (_sz > 0 and _zz > 0 and _f > 0
                        and np.isfinite([_sz, _zz, _f]).all()):
                    _b = _zz * _zz * math.sqrt(2.0) * SIGMA_FLOOR_PX / (_f * _sz)
                    if np.isfinite(_b) and 1e-3 < _b < 1e4:
                        part["baseline"] = float(_b)
                        part["_baseline_calibrated"] = True
            except Exception:
                pass
        if "R_ref" not in part:
            R = getattr(self, "_cur_R", None)
            t = getattr(self, "_cur_t", None)
            part["R_ref"] = (np.eye(3) if R is None
                             else np.array(R, float).copy())
            part["t_ref"] = (np.zeros(3) if t is None
                             else np.array(t, float).copy())
        _P_cam = self._backproject(place, z)
        part["canon"][tid] = self._to_part_frame(
            _P_cam, part,
            getattr(self, "_prev_R", "cur"), getattr(self, "_prev_t", "cur"))
        # [Z9.5 CP4] enrollment epoch + founding frame for the
        # founding-cohort test restriction (see _founding_cohort).
        _ep_now = len(getattr(self, "frame_log", []))
        part.setdefault("_founded_at", _ep_now)
        part.setdefault("canon_epoch", {})[tid] = _ep_now
        # [Build V] per-pin enrollment covariance in the part frame,
        # built from THIS pin's triangulated sigma_z (ray term) plus
        # lateral tracker term at the sigma_px convention shared
        # with the scalar-baseline calibration above ([Z9.5 CP4]
        # 2.0 -> 1.0 with the recalibrated sigma floor), then rotated
        # by the same linear map that took the point into the part
        # frame (M = R_ref @ R_epoch^T).  _stage2_test_part consumes
        # these pin by pin (split rotates them -- never re-rays), so
        # low-parallax noisy pins carry honestly wide depth
        # uncertainty instead of Track 0's scalar baseline.
        if sigma_z is not None:
            try:
                _sz = float(sigma_z)
                if (_sz > 0 and np.isfinite(_sz)
                        and _P_cam[2] > 1e-9 and np.isfinite(_P_cam).all()):
                    _f_used = (float(self.focal_px) if self.focal_px
                               else (max(float(self._pm.extent), 1.0)
                                     if self._pm is not None else 0.0))
                    if _f_used > 0:
                        _ray = _P_cam / _P_cam[2]
                        _lat = (_P_cam[2] * SIGMA_FLOOR_PX / _f_used) ** 2
                        _C_cam = (_sz ** 2) * np.outer(_ray, _ray)
                        _C_cam[0, 0] += _lat
                        _C_cam[1, 1] += _lat
                        _R_ep = getattr(self, "_prev_R", None)
                        if isinstance(_R_ep, str):
                            _R_ep = getattr(self, "_cur_R", None)
                        _M = (np.array(part["R_ref"], float)
                              @ (np.eye(3) if _R_ep is None
                                 else np.array(_R_ep, float).T))
                        part.setdefault("cov_ref", {})[tid] = \
                            _M @ _C_cam @ _M.T
            except Exception:
                pass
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
        verbatim so Phase A/B selection is unchanged.

        [Build S] split children carry their OWN pinned
        (R_cam_part, c_cam) = (R_ref, t_ref) into ViewBins -- the
        frame-level extrinsic describes the root part, and feeding
        it to children made their bins track the root's viewpoint.
        Anchor-predicted Drift residuals ride along per track."""
        groups: Dict[str, List] = {}
        for rec in records:
            groups.setdefault(self._track_part.get(rec[0], part_id), []).append(rec)
        out = []
        for pid, recs in groups.items():
            info = {tid: w for tid, w, _r, _c in recs}
            residual = {tid: r for tid, _w, r, _c in recs}
            canon = {tid: c for tid, _w, _r, c in recs if c is not None}
            _dbt = getattr(self, "_drift_by_tid", {}) or {}
            # [Build Y] honour the Build X abstention: tids absent
            # from _drift_by_tid (ego unobservable / no head place)
            # stay ABSENT here.  The previous `else r` fallback
            # silently reintroduced the post-L2 residual (already
            # deform-absorbed), negating the abstention and
            # understating drift on unobservable streaks.
            # Drift.update iterates dict items, so absence ==
            # abstention (keyframe.Drift contract).
            drift = {tid: _dbt[tid] for tid, _w, _r, _c in recs
                     if tid in _dbt}
            R_use, c_use, rd_use = R_cam_part, c_cam, ref_dist
            centry = self._parts.get(pid)
            if pid != part_id and centry is not None \
                    and centry.get("R_ref") is not None:
                # [Build V] LIVE camera-to-child extrinsic (mirrors
                # _stage2_test_part's R0/t0), so ViewBins bins the
                # child's viewpoint as the camera orbits.  Was the
                # constant split-epoch (R_ref, t_ref): one frozen
                # bin forever.  Pinned pair only as no-extrinsic
                # fallback.
                _Rcur = getattr(self, "_cur_R", None)
                _tcur = getattr(self, "_cur_t", None)
                _Rr = np.array(centry["R_ref"], float)
                _tr = np.array(centry.get("t_ref", np.zeros(3)), float)
                if _Rcur is not None:
                    _R0 = np.array(_Rcur, float) @ _Rr.T
                    _t0 = (np.zeros(3) if _tcur is None
                           else np.array(_tcur, float) - _R0 @ _tr)
                    R_use, c_use = _R0, _t0
                    _cn = float(np.linalg.norm(_t0))
                    rd_use = _cn if _cn > 1e-9 else ref_dist
                else:
                    R_use = _Rr
                    c_use = _tr
                    _cn = float(np.linalg.norm(c_use))
                    rd_use = _cn if _cn > 1e-9 else None
            # [Build V] per-part caller-pose parallax: a split
            # child's anchor origin is its own (reset on ITS
            # acceptance), not the root frame's.
            par_use = parallax
            if pid != part_id:
                _ad = getattr(self, "_par_R_anchor", None)
                _anch_c = _ad.get(pid) if isinstance(_ad, dict) else None
                _Rc2 = getattr(self, "_cur_R", None)
                if _anch_c is not None and _Rc2 is not None \
                        and self._valid_rotation(_Rc2):
                    par_use = self._rot_angle(_Rc2, _anch_c)
            out.append(PartObs(part_id=pid, info=info, residual_px=residual,
                               R_cam_part=R_use, c_cam=c_use,
                               canon=canon, parents={}, J_new=None,
                               parallax_rad=par_use, ref_dist=rd_use,
                               drift_residual_px=drift))
        return out

    # ================= [Build S Stage 3] =================
    # Part-relational graph matching over CONFIRMED Stage-2 parts'
    # frozen canonical 3D clouds.  Geometry only -- no appearance,
    # no L5 stacking: scores land in stage3_scores/stage3_log and
    # Evidence.totals() is untouched.  Functional/affordance (L6c)
    # is abstained (logged as None), never fabricated.
    @staticmethod
    def _stage3_top(clouds: List[np.ndarray]) -> Optional[int]:
        """Index of the unambiguous anisotropic (flat) part, else None.

        Mirrors partgraph.build's polarity gate (ev[2]/ev[1] <
        plane_ratio): with zero or several candidates the top is
        ambiguous and polarity abstains (top=None)."""
        cands = []
        for i, X in enumerate(clouds):
            if len(X) < 2:
                continue
            ev = np.maximum(np.linalg.eigvalsh(
                np.cov((X - X.mean(0)).T))[::-1], 1e-12)
            if len(ev) >= 3 and ev[1] > 0 and ev[2] / ev[1] < 0.2:
                cands.append(i)
        return cands[0] if len(cands) == 1 else None

    def _stage3_update(self, view_id: str) -> None:
        """Rebuild the part graph when the confirmed part set changes
        and match it against the previous graph (dustbin z).

        Abstentions are logged, never forced: <2 usable parts (each
        >=2 finite canon points, so np.cov is never NaN from a
        singleton) -> no graph; first graph -> no match yet."""
        sig = tuple(sorted((pid, len(part.get("canon", {}) or {}))
                           for pid, part in self._parts.items()))
        if sig == self._stage3_sig:
            return
        self._stage3_sig = sig
        clouds, pids = [], []
        for pid in sorted(self._parts):
            pts = self._parts[pid].get("canon") or {}
            if len(pts) < 2:
                continue
            X = np.array(list(pts.values()), float)
            if X.ndim == 2 and X.shape[1] == 3 and np.isfinite(X).all():
                # [Build V] canon clouds live in SPLIT-EPOCH part
                # frames (part:a pinned at t_split_1, part:b:a at
                # t_split_2) -- feeding them raw collapsed centroid
                # separations and compared rotated axes across
                # camera epochs.  Express every cloud in the common
                # root/world frame first.
                X = np.array([self._frame_to_world(x, self._parts[pid])
                              for x in X], float)
                clouds.append(X)
                pids.append(pid)
        if len(clouds) < 2:
            if not self._stage3_abstained:
                self.stage3_log.append({"kind": "partgraph_abstain",
                                        "why": "fewer_than_2_parts",
                                        "view_id": view_id,
                                        "functional": None})
                self._stage3_abstained = True
            self._stage3_prev_graph = None
            self._stage3_prev_pids = None
            return
        self._stage3_abstained = False
        top = self._stage3_top(clouds)
        graph = _partgraph.build(clouds, top=top)
        entry: Dict[str, Any] = {"kind": "partgraph", "view_id": view_id,
                                 "parts": list(pids), "top": top,
                                 "score": None, "pairs": None,
                                 "functional": None}
        if self._stage3_prev_graph is not None:
            try:
                score, pairs = _partgraph.match(
                    self._stage3_prev_graph, graph, self.stage3_z,
                    gamma=self.stage3_gamma)
                entry["score"] = float(score)
                entry["pairs"] = [list(map(int, pr)) for pr in pairs]
                entry["prev_parts"] = list(self._stage3_prev_pids or [])
                self.stage3_scores[view_id] = float(score)
            except Exception as exc:  # graph abstention, never crash
                entry["error"] = repr(exc)
        self.stage3_log.append(entry)
        self._stage3_prev_graph = graph
        self._stage3_prev_pids = list(pids)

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
        # [Build V] stale-map guard: during unobservable streaks
        # build_tracked_map is skipped and self._pm freezes at an
        # old frame while cur_xy/R_cur advance -- testing frozen
        # anchors against the live pose manufactured false
        # non_rigid verdicts.  Honest abstention instead.
        if pm.view_id != view_id:
            for pid0, part0 in self._parts.items():
                if part0.get("canon"):
                    self.stage2_log.append(
                        {"kind": "rigidity", "part": pid0,
                         "verdict": "unknown", "why": "stale_map",
                         "n": 0})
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
            # [Build V] self._depths are keyed by PREVIOUS-epoch
            # place_ids (the map they were lifted from), but
            # `place_id` above is the CURRENT map's -- post-inherit
            # tracks.place_of returns the new vintage, so the lookup
            # missed systematically (d always None).  _head_pid_by_tid
            # (saved at the step head, before tracks.inherit pops the
            # old ids) is the same-epoch key.
            d = depth_by_place.get(
                getattr(self, "_head_pid_by_tid", {}).get(tid, place_id))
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
        _n_all = len(tids)
        # [Z9.5 CP4] founding-epoch cohort only (see _founding_cohort):
        # late-enrolled pins carry bent-epoch canon that dilutes the
        # rigidity chi2.  Split assignment is unaffected -- _stage2_split
        # re-derives children from the FULL parent canon.
        _all_tids = list(tids)
        tids = _founding_cohort(tids, part.get("canon_epoch") or {},
                                part.get("_founded_at"), min_n=8)
        # [Phase A3d] hinge-coverage guard: a founding cohort that
        # covers only ONE SIDE of the part (the far side was
        # occluded at founding, so its pins enrolled later) can
        # never see articulation across the hinge -- it reads
        # rigid forever.  If the cohort's canon extent along the
        # part's principal axis covers < 50% of the full part
        # extent, extend chronologically (bounded, logged) until
        # coverage is reached or the part's pins exhaust.  The
        # epoch-mixing cost is accepted only against blindness.
        try:
            _canon = part.get("canon") or {}
            _full_X = np.array([_canon[t] for t in _all_tids
                                if t in _canon], float)
            _coh_X = np.array([_canon[t] for t in tids
                               if t in _canon], float)
            if len(_full_X) >= 4 and len(_coh_X) >= 1:
                _cen = _full_X - _full_X.mean(0)
                _, _, _Vt = np.linalg.svd(_cen, full_matrices=False)
                _ax = _Vt[0]
                _span_full = float(np.ptp(_full_X @ _ax))
                _span_coh = float(np.ptp(_coh_X @ _ax)) \
                    if len(_coh_X) > 1 else 0.0
                if _span_full > 1e-12 and _span_coh < 0.5 * _span_full:
                    _ep_map = part.get("canon_epoch") or {}
                    _fa = part.get("_founded_at")
                    _in = set(tids)
                    _later = sorted(
                        {_ep_map.get(t, _fa) for t in _all_tids
                         if t not in _in and t in _canon},
                        key=_epoch_order)
                    for _e in _later:
                        tids = tids + [t for t in _all_tids
                                       if t not in _in and t in _canon
                                       and _ep_map.get(t, _fa) == _e]
                        _in = set(tids)
                        _span_coh = float(np.ptp(
                            np.array([_canon[t] for t in tids]) @ _ax))
                        if _span_coh >= 0.5 * _span_full:
                            break
                    self.stage2_log.append({
                        "kind": "rigidity", "part": pid,
                        "why": "cohort_coverage_expand",
                        "n": len(tids),
                        "coverage": (_span_coh / _span_full
                                     if _span_full > 0 else None)})
        except Exception:
            pass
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
        sigma = float(max(SIGMA_FLOOR_PX,
                          np.median(res) if len(res) else SIGMA_FLOOR_PX))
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
            # [Build S] per-axis spans: np.ptp(uv) without axis spans
            # BOTH axes jointly, inflating scale on off-diagonal data.
            _uv_span = float(np.max(np.ptp(uv, axis=0))) if len(uv) else 0.0
            scale = _uv_span / span if _uv_span > 0 else 1.0
            proj = Ortho(scale, 0.0, 0.0)
            t0 = np.array([uv[:, 0].mean() - scale * X_ref[:, 0].mean(),
                           uv[:, 1].mean() - scale * X_ref[:, 1].mean(), 0.0])
            if zs.mean():
                relief = perspective_relief_px(
                    uv, np.array(pm.centroid, float), zs, float(zs.mean()))
        # [Build S] frozen enrollment baseline (calibrated from the
        # enrollment depth sigma in _stage2_enroll): the reference
        # covariance must NOT shrink (or grow) as the camera moves;
        # ||C_cur - C_ref|| made X_ref's uncertainty a function of
        # the current viewpoint.
        baseline = float(part.get("baseline", self.stage2_baseline))
        # [Phase A3c] reference covariance is FROZEN enrollment
        # uncertainty: feed the shared SIGMA_FLOOR_PX convention
        # (the same one _b/_lat were calibrated under), NOT the
        # live sigma -- live sigma belongs only to the whitener's
        # measurement term inside rigidity_test.  Feeding live
        # sigma here inflated legacy-pin reference variance by
        # (live/floor)^2 (9x at sigma=3px) while cov_ref pins
        # stayed frozen -- two pin populations, two conventions.
        cov = reference_cov(
            X_ref, float(self.focal_px or max(float(pm.extent), 1.0)),
            baseline, SIGMA_FLOOR_PX)
        # [Build V] per-pin enrollment covariances replace the
        # scalar-baseline rows pin by pin (pins enrolled without
        # sigma_z keep the legacy reference_cov row).
        # [Build X] cov_ref rows are FROZEN enrollment uncertainty
        # (built from each pin's actual sigma_z at enrollment):
        # use them UNSCALED.  The previous (sigma/2)^2 factor
        # conflated live 2D tracking noise with frozen depth
        # variance -- the whitener already adds sigma^2 * I_2 for
        # the live noise -- inflating 3D uncertainty 4x at
        # sigma=4px and attenuating chi2 on non-rigid motion.
        _cov_ref = part.get("cov_ref") or {}
        if _cov_ref:
            for _i, _t in enumerate(tids):
                _c0 = _cov_ref.get(_t)
                if _c0 is not None:
                    _c0a = np.asarray(_c0, float)
                    if _c0a.shape == (3, 3) and np.isfinite(_c0a).all():
                        cov[_i] = _c0a
        # sigma stays FIXED from tracker residuals (rvec, above):
        # adapting it from the rigid-fit residuals would let the
        # deformation itself inflate sigma and normalise the hinge
        # signal away in chi2.  [Z9.5 CP4] the floor was 2.0px from
        # Z9-era measured anchor jitter (~1.6px median) -- but that
        # jitter was mostly CP1-removed anchor lag (F1/F2 made
        # tracked-view anchors track-current; early-frame dense
        # jitter is now ~0.3px median).  At a 2.0px floor the
        # whitened chi2 sat at ~0.05*dof on rigid frames and a
        # 50-degree hinge never crossed alpha (hinge tests
        # bisected to CP1).  Floor 1.0px.  (1.4px was tried: it
        # calmed the rigid orbit but starved the 30-frame hinge
        # gate -- 0 splits; at 1.0px the rigid-orbit hinge-seam
        # residue is identical to the pre-existing Z9 failure,
        # seams rejected by _hinge_confirm, zero false splits.)
        # The median-residual term adapts sigma upward for noisier
        # trackers.
        verdict = rigidity_test(X_ref, cov, uv, np.ones(n, bool), proj,
                                sigma, R0, t0, True, relief_px=relief)
        state = part["persist"].update(verdict)
        self.stage2_log.append({"kind": "rigidity", "part": pid,
                                "verdict": verdict, "persist": state,
                                "n": n, "n_all": _n_all, "sigma": sigma,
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
        # [Build S] margin=12.0 adopted from the Phase-1.3 sweep
        # (lowest clean: rigid 0 splits, hinge-50 exactly 1; margin
        # 6 cascades, 18/30 no cleaner).  band_margin stays 6.0 --
        # see rigidity.seam_test and s-results.json.
        seam = seam_test(X_ref, cov, uv, s_coord, proj, sigma, R0, t0,
                           margin=12.0, band_margin=6.0)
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
        # [Build S] assign EVERY parent-enrolled track (measured or
        # occluded) by the parent-frame seam coordinate, and build
        # child canon by pure frame transform of the FROZEN parent
        # canon into each child's pinned frame -- same-epoch by
        # construction (frame-t (u,v) is never mixed with
        # frame-(t-1) z) and no zombie parent tracks left behind.
        _pcanon = parent.get("canon", {}) or {}
        _tall = list(_pcanon)
        if _tall:
            _Xall = np.array([_pcanon[t] for t in _tall], float)
            _Xc = _Xall - _Xall.mean(0)
            try:
                _, _, _Vt = np.linalg.svd(_Xc, full_matrices=False)
                _ax = _Vt[0]
            except np.linalg.LinAlgError:
                _ax = np.array([1.0, 0.0, 0.0])
            _s_all = {t: float(sv) for t, sv in zip(_tall, _Xc @ _ax)}
        else:
            _s_all = {}
        _meas_s = {t: float(sv) for t, sv in zip(tids, s_coord)}
        _assign: Dict[str, List[str]] = {"a": [], "b": []}
        for t in _tall:
            _assign["a" if _s_all.get(t, 0.0) <= break_at else "b"].append(t)
        for t in tids:   # measured but (defensively) not parent-enrolled
            if t not in _pcanon:
                _assign["a" if _meas_s.get(t, 0.0) <= break_at
                        else "b"].append(t)
        _meas_by_child = {"a": left, "b": right}
        children: Dict[str, List[str]] = {}
        child_entries: Dict[str, Any] = {}
        for suffix in ("a", "b"):
            cid = "%s:%s" % (pid, suffix)
            ctids = _meas_by_child[suffix]
            ctids_all = _assign[suffix]
            if not ctids_all:
                self.stage2_log.append({"kind": "split_abstain",
                                        "part": pid, "why": "empty_child",
                                        "child": cid})
                continue
            cset = set(ctids_all)
            # child canonical frame pinned NOW: re-enroll child points
            # in the child part frame (current camera frame), so the
            # child's own rigid motion is what later tests measure --
            # inheriting parent-frame canon would re-split forever.
            # [Z9.5 CP4] child canon is same-epoch by construction
            # (Build S frame transform of frozen parent canon): pin
            # every inherited pin's epoch to the split frame so the
            # founding-cohort restriction keeps the full child cohort.
            _ep_split = len(getattr(self, "frame_log", []))
            child_part: Dict[str, Any] = {
                "persist": Persist(n=3),
                "_founded_at": _ep_split,
                "canon_epoch": {},
                "R_ref": (np.array(self._cur_R, float).copy()
                          if getattr(self, "_cur_R", None) is not None
                          else parent.get("R_ref")),
                "t_ref": (np.array(self._cur_t, float).copy()
                          if getattr(self, "_cur_t", None) is not None
                          else parent.get("t_ref"))}
            canon: Dict[str, np.ndarray] = {}
            for t in ctids_all:
                if t in _pcanon:
                    canon[t] = self._world_to_frame(
                        self._frame_to_world(
                            np.array(_pcanon[t], float), parent),
                        child_part)
                elif t in meas:
                    # defensive fallback: same-epoch HEAD place + head
                    # z (never current place with stale z), expressed
                    # via the previous step's extrinsic.
                    _hp = getattr(self, "_head_place_by_tid", {}).get(t)
                    _pl = _hp if _hp is not None else meas[t][0]
                    canon[t] = self._to_part_frame(
                        self._backproject(_pl, meas[t][1]), child_part,
                        getattr(self, "_prev_R", "cur"),
                        getattr(self, "_prev_t", "cur"))
                if t in canon:
                    child_part["canon_epoch"][t] = _ep_split
            # [Build V] rotate per-pin enrollment covariances into
            # the child frame with the same linear map as canon
            # (R_child @ R_parent^T).  Re-raying reference_cov along
            # Z_split discarded the enrollment-axis depth
            # uncertainty the pins were actually triangulated with.
            _pcov = parent.get("cov_ref") or {}
            child_cov: Dict[str, np.ndarray] = {}
            if _pcov:
                _Rp = parent.get("R_ref")
                _Rc = child_part.get("R_ref")
                _dR = ((np.eye(3) if _Rc is None
                        else np.array(_Rc, float))
                       @ (np.eye(3) if _Rp is None
                          else np.array(_Rp, float)).T)
                for _t in ctids_all:
                    if _t in _pcov:
                        child_cov[_t] = _dR @ np.asarray(_pcov[_t],
                                                         float) @ _dR.T
            fvid = str(pm.view_id)
            pinned: List[str] = []
            if self._depths:
                try:
                    kept = require_frame(list(self._depths),
                                         self._depths_view_id)
                    fvid = str(self._depths_view_id)
                    kept_ids = {d.place_id for d in kept}
                    _hpid = getattr(self, "_head_pid_by_tid", {})
                    pinned = [_hpid[t] for t in ctids
                              if t in _hpid and _hpid[t] in kept_ids]
                except ValueError:
                    pass
            anchors = np.array([meas[t][0].anchor for t in ctids], float)
            mask = self._hull_mask(anchors)
            self._parts[cid] = {
                "canon": canon, "persist": Persist(n=3),
                # [p6ext audit] transfer the founding epoch + per-pin
                # canon epochs into the STORED child dict (they were
                # set on the temp child_part only, so the stored
                # part read them as absent downstream).
                "_founded_at": child_part["_founded_at"],
                "canon_epoch": child_part["canon_epoch"],
                "frame_view_id": fvid, "pinned_places": pinned,
                "R_ref": child_part["R_ref"],
                "t_ref": child_part["t_ref"],
                "part_fg_mask": mask,
                "baseline": float(parent.get("baseline",
                                             self.stage2_baseline)),
                "cov_ref": child_cov,
                "observable": {t: (bool(meas[t][2].observable)
                                   if meas[t][2] is not None else True)
                               if t in meas else False
                               for t in ctids_all}}
            child_entries[cid] = self._parts[cid]
            for t in ctids_all:
                self._track_part[t] = cid
            children[cid] = ctids_all
            self._reslice_child(cid, ctids, meas, mask)
            # re-accumulate L5 per child: exactly once per retained
            # keyframe via the Evidence scorer (prior x conf x combo
            # x LLR applied once inside score()).
            for kf in self._keyframes:
                info: Dict[str, float] = {}
                _snap = kf.get("track_ids") or {}
                _kf_pm = kf["place_map"]
                _keep = []
                for _i, pl in enumerate(_kf_pm.places):
                    # [Build S] identity from the keyframe's own
                    # {place_id: track_id} snapshot (bind() pops old
                    # place_ids from the live map).
                    t = _snap.get(pl.place_id) \
                        or self.tracks.track_of(pl.place_id)
                    if t in cset:
                        info[t] = float(pl.figure_weight)
                        _keep.append(_i)
                if info:
                    # [Build W/X] degenerate keyframe: <3 child pins
                    # cannot form a masked child map (Build X floor
                    # matches match_pair's <3 correspondence floor).
                    # SKIP the replay -- scoring with place_map=None
                    # would score the CURRENT split frame as this
                    # historical keyframe (double-counting the
                    # split view under the kf's bin_key).
                    if len(_keep) < 3:
                        continue
                    # [Build V] score THIS keyframe's map masked to
                    # the child -- not the frozen t_split reslice
                    # (the old fallback replayed the split view for
                    # every historical keyframe).
                    # [Build X] the shared _mask_place_map helper
                    # recomputes centroid/extent over the masked
                    # places (child-local frame, extent > 0).
                    _kf_child = self._mask_place_map(_kf_pm, _keep)
                    self.evidence(cid, str(kf["view_id"]), info,
                                  place_map=_kf_child)
        # (occluded parent tracks are already assigned above via
        # _assign -- no separate carry-over pass needed.)
        self._split_children[pid] = list(children)
        # [Build V] parallax anchors: children start fresh from the
        # split pose; the popped parent's anchor is dropped.
        if isinstance(getattr(self, "_par_R_anchor", None), dict):
            self._par_R_anchor.pop(pid, None)
            _Rc3 = getattr(self, "_cur_R", None)
            if _Rc3 is not None and self._valid_rotation(_Rc3):
                for _cid in children:
                    self._par_R_anchor[_cid] = np.array(_Rc3,
                                                         float).copy()
        # [Build V] replace the popped parent in ITS parent's child
        # list with the new children, so the tree never references
        # dead intermediates (defence in depth alongside the
        # recursive _leaf_children walk in _stage2_enroll).
        for _par0, _kids0 in list(self._split_children.items()):
            if _par0 != pid and pid in _kids0:
                _i0 = _kids0.index(pid)
                self._split_children[_par0] = (_kids0[:_i0]
                                               + list(children)
                                               + _kids0[_i0 + 1:])
                break
        # [L15a Site B] instant deform-graph cut from the confirmed
        # stage-2 split assignment.  ``_assign`` is already keyed by
        # TrackIDMap tids (parent-enrolled tracks), matching the
        # deform graph's rest keys, so no translation is needed.
        # Opt-in; cuts join the same cut_set the strain hysteresis
        # maintains and rejoin only through that hysteresis.
        if getattr(self, "_deform", None) is not None:  # [Part 4] instant cut sole path
            try:
                _mapped = ({t: 0 for t in _assign.get("a", ())}
                           | {t: 1 for t in _assign.get("b", ())})
                if _mapped:
                    self._deform.cut_by_labels(_mapped)
            except (TypeError, ValueError, KeyError, AttributeError,
                    IndexError):
                pass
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
        """Re-slice the current frame for one child part.
        [Part 3] was build_place_map(fg_mask=part_hull) gating the
        STRUCTURE v2 annulus; v1 has no annulus/mask gate -- the
        pruned tracked graph (keep_ids) is the isolation mechanism.
        Best-effort: the hull mask and per-slot observable mask are
        always stored."""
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
            # [Build S] prune non-child nodes from the tracked graph
            # so the child PlaceMap cannot carry parent/sibling
            # Places (the hull mask remains the hard boundary).  If
            # the pruned graph is too sparse for build_place_map's
            # candidate floor, fall back to the unpruned tracked
            # view (Build R behaviour) -- mask retained regardless.
            entry["n_child_nodes"] = len(positions)
            # [L8 audit] child reslices carry the same enclosure
            # interior as the primary builds (single helper;
            # (None, False) when the flag is off).
            _imap_rc = self._l8_interior_map()  # [Part 4] unconditional L8
            try:
                view = tracked_view_input(self._prev_graph, self._image,
                                          positions,
                                          keep_ids=set(positions))
                entry["place_map"] = build_place_map(
                    "unused", view_id="%s@%s" % (cid, pm.view_id),
                    object_id=getattr(pm, "object_id", "part"),
                    view_input=view,  # [Part 3] v1 default; fg_mask kwarg deleted
                    interior_map=_imap_rc)
                entry["pruned"] = True
            except Exception as _exc:
                entry["prune_error"] = repr(_exc)
                view = tracked_view_input(self._prev_graph, self._image,
                                          positions)
                entry["place_map"] = build_place_map(
                    "unused", view_id="%s@%s" % (cid, pm.view_id),
                    object_id=getattr(pm, "object_id", "part"),
                    view_input=view,  # [Part 3] v1 default; fg_mask kwarg deleted
                    interior_map=_imap_rc)
                entry["pruned"] = False
            cset = set(ctids)
            # [Build V] self._depths carry PREVIOUS-epoch place_ids,
            # popped from the live track map by tracks.inherit --
            # resolve identity via the head-pid snapshot instead
            # (was always {} post-inherit).
            _hpid_rev = {pid_: tid_ for tid_, pid_ in
                         getattr(self, "_head_pid_by_tid", {}).items()}
            entry["observable_places"] = {
                d.place_id: bool(d.observable) for d in self._depths
                if _hpid_rev.get(d.place_id) in cset
                or self.tracks.track_of(d.place_id) in cset}
        except Exception as exc:  # mask retained regardless
            entry["error"] = repr(exc)
        lst = self.child_keyframes.setdefault(cid, [])
        lst.append(entry)
        if len(lst) > 4:
            del lst[:-4]


```
