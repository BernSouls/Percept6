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
        # [D3d] minimum support: a handful of scattered tracks with a
        # degenerate fg_frac denominator (4 weighted places, all >= 0.5
        # -> conf 1.0) activated a belief whose bbox was 3-4 noise
        # points (cat5 t8-t12: bbox on the blinds, conf 1.0, pts=4).
        # _robust_fg_keep itself refuses to cluster below n=8; the
        # belief requires >= 16 points AFTER the keep (the n=8 floor
        # alone still admitted cat5 t9's 8-point blinds cluster,
        # x[105,112] y[77,90], carried back ever after).
        # [E1/D3d+] Root-cause guard for the cat5-t9 blinds activation:
        # conf's fg_frac denominator (len(weights_tid)) must itself be
        # non-degenerate -- 4 weighted places all >= 0.5 read conf 1.0
        # and an 8-point noise cluster then activated.  The pts>=16
        # cluster-mass floor stays as shipped (verified at 79ba105):
        # a scale-relative variant was considered and rejected --
        # live-track counts do not scale cleanly with frame size in
        # this runner, and any formula dipping below 16 at small
        # frames re-admits the blinds class.  The denominator guard
        # is frame-size free and targets the degeneracy directly.
        active = bool(conf >= 0.6 and len(pts) >= 16
                      and (not cf_ok or len(weights_tid) >= 16))
        labels = ({t: self._part_label_for_tid(t) for t in fg_tids}
                  if active else {})
        # [E1/D3d+] Inactive => confidence 0.0, source "abstain" (see
        # _decay_top_down): no reader may see a dead belief's stale
        # evidence strength or source.
        self.last_top_down_belief = TopDownBelief(
            active=active, source=source if active else "abstain",
            object_id=(self._pm.object_id if self._pm is not None
                       else str(getattr(self, "_cur_part_id", "part"))),
            confidence=float(np.clip(conf, 0.0, 1.0)) if active else 0.0,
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
                from fixed_features.keypoints import as_detections as _kp_dets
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
        from consensus.consensus import compute_boundary_layers
        from enclosure.enclosure import _enclosure_map
        _layers = compute_boundary_layers(arr)
        _enc, _ = _enclosure_map(arr, arr.ndim == 3, _layers,
                                 texture_ridge=True)
        self._enc_cache = (arr, _enc)
        return _enc

    def _freeze_enc_contrast(self, snap):
        """Delegate: see p6ext.freeze_witnesses.freeze_enc_contrast."""
        return freeze_enc_contrast(self._image, self._frame_enc_map, snap)

    def _freeze_fg_motion_frac(self, snap, prev_pos=None, cur_pos=None):
        """Delegate: see p6ext.freeze_witnesses.freeze_fg_motion_frac."""
        return freeze_fg_motion_frac(
            snap, prev_pos, cur_pos, getattr(self, "_last_ego_T", None))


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
        from channels_placemap.placemap_v2_precompute import _rgb_to_lab
        from consensus.consensus import compute_boundary_layers
        from figure.figure import FigureConfig, SeedFilterConfig, TemporalFigurePersistence, _enclosure_map, belief_present, build_figure, clip_seed_stamp, filter_seed_points, lab_gate_trim, rasterize_depth_order, resolve_store_mask, seeds_from_points, trim_prototype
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
            # [Speedup Step 4] disk flow cache (content key on the
            # two grey frames; Farneback params are fixed above).
            # Fail-soft: any cache error recomputes identically.
            _flow_hit = None
            _flow_key = None
            if g0.size >= 4096:
                try:
                    from consensus.layer_cache import array_part as _lc_part_f
                    from consensus.layer_cache import load_arrays as _lc_la_f
                    from consensus.layer_cache import make_key as _lc_kf_f
                    _flow_key = _lc_kf_f(
                        "flow-v1",
                        [_lc_part_f(g0), _lc_part_f(g1),
                         "0.5,3,15,3,5,1.2,0"])
                    _flow_hit = _lc_la_f("flow", _flow_key,
                                         ("flow", "flow_bwd"))
                except Exception:
                    _flow_hit = None
                    _flow_key = None
            if _flow_hit is not None:
                flow = _flow_hit["flow"]
                flow_bwd = _flow_hit["flow_bwd"]
            else:
                flow = np.asarray(cv2.calcOpticalFlowFarneback(
                    g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0), float)
                flow_bwd = np.asarray(cv2.calcOpticalFlowFarneback(
                    g1, g0, None, 0.5, 3, 15, 3, 5, 1.2, 0), float)  # persist warp + parallax residual (not a sidecar)
                if _flow_key is not None:
                    try:
                        from consensus.layer_cache import save_arrays as _lc_sa_f
                        _lc_sa_f("flow", _flow_key,
                                 {"flow": flow, "flow_bwd": flow_bwd})
                    except Exception:
                        pass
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
            # [Speedup Step 4] disk enc_map cache: _enclosure_map is
            # motion-independent (reads colour_pre/texture only --
            # see _enc_cache note above), so the key covers arr +
            # those layer fields + the interior-field constants +
            # defining-module tags.  Fail-soft recompute.
            _enc_hit = None
            _enc_key = None
            if arr.size >= 4096:
                try:
                    import os as _lc_os_e
                    from consensus.layer_cache import array_part as _lc_part_e
                    from consensus.layer_cache import load_npy as _lc_ln_e
                    from consensus.layer_cache import make_key as _lc_kf_e
                    import contracts._text as _P_e
                    _repo_e = _lc_os_e.path.dirname(_lc_os_e.path.dirname(
                        _lc_os_e.path.abspath(__file__)))
                    _enc_key = _lc_kf_e(
                        "enc-v1",
                        [_lc_part_e(arr),
                         _lc_part_e(getattr(layers, "texture", None)),
                         _lc_part_e(getattr(layers, "colour_pre", None)
                                    if getattr(layers, "colour_pre", None) is not None
                                    else getattr(layers, "colour", None)),
                         "colour=%s,ridge=True" % (arr.ndim == 3),
                         repr((float(getattr(_P_e, "INTERIOR_DS_PCTILE", 75.0)),
                               float(getattr(_P_e, "INTERIOR_EDGE_NOISE_K", 2.0)),
                               float(getattr(_P_e, "INTERIOR_EDGE_SCALE_PCT", 90.0))))],
                        files=[_lc_os_e.path.join(_repo_e, "enclosure",
                                                  "enclosure.py"),
                               _lc_os_e.path.join(_repo_e, "enclosure",
                                                  "interior_field.py"),
                               _lc_os_e.path.join(_repo_e, "consensus",
                                                  "consensus.py")])
                    _enc_hit = _lc_ln_e("enc", _enc_key)
                except Exception:
                    _enc_hit = None
                    _enc_key = None
            if _enc_hit is not None:
                enc_map, _signed = _enc_hit, None
            else:
                enc_map, _signed = _enclosure_map(
                    arr, arr.ndim == 3, layers, texture_ridge=True)
                if _enc_key is not None:
                    try:
                        from consensus.layer_cache import save_npy as _lc_sn_e
                        _lc_sn_e("enc", _enc_key, enc_map)
                    except Exception:
                        pass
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
        # cold start) — extracted verbatim logic lives in
        # p6ext.provisional_seeds.provisional_seed_points; the
        # provisional_no_store guard at the persist block below
        # stays in this method, visible at the call site's flow.
        _stage_provisional = 0
        # [Phase 3.2(c)] engage whenever every verified pool is
        # empty -- pre-bank OR post-bank fg_empty/no_match (cat3
        # t100: banked, 48 matched, zero fg identity -> honest
        # abstain forever).  Provisional pops stay render-only
        # (provisional_no_store) and the cold-start gate above the
        # persist block bounds any bad rescue pop.
        if not pools:
            _pts_p = provisional_seed_points(
                getattr(self, "_last_bg_tracks", None), enc_map, w, h)
            if _pts_p is not None:
                _stage_provisional = int(len(_pts_p))
                pools.append((_pts_p, None, "provisional"))
        kept = np.zeros((0, 2), float)
        # [Phase 3.2(b)] cold-start flag for the flood/sparse gate
        # at the persist block: True unless a warped belief mask
        # actually gated the seed filter this frame.
        _belief_absent = True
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
            _belief_absent = True
            if persist.active and warped is not None:
                from scipy.ndimage import binary_erosion as _erode
                _core = _erode(warped, structure=np.ones((3, 3), bool),
                               iterations=2)
                bmask = _core if _core.any() else warped
                blab = persist.lab
                # [F4/S3] an empty warped belief is belief-ABSENT,
                # not a gating belief (flood gate below applies).
                _belief_absent = not belief_present(persist.active, warped)
                if _belief_absent:
                    # [Audit fix] blab leaks with bmask: the
                    # filter's Lab gate keys on belief_lab alone
                    # (figure.py), so a stale prototype would gate
                    # temporal candidates with no belief mask.
                    bmask = None
                    blab = None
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
                    from figure.figure import border_appearance_modes as _bam
                    _border_modes = _bam(lab_img, (h, w), _seed_cfg)
                except Exception:
                    _border_modes = None
            kept, finfo = filter_seed_points(
                pts, pc, plab, belief_mask=bmask, belief_lab=blab,
                shape=(h, w), point_enc=penc,
                is_cold=is_cold_arr,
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
                    from consensus.consensus import CAUSE_COLOUR_ONLY as _CCO, CAUSE_MULTI as _CMU, CAUSE_TEXTURE_ONLY as _CTO
                    # [Phase 3] parallax corroboration is
                    # evidence gating figure's veto exemption, so
                    # it reads the UNSUPPRESSED typing when
                    # consensus exported it (periodic suppression
                    # must not strip corroboration).
                    _par_corr = np.isin(
                        np.asarray(layers.cause_raw
                                   if getattr(layers, 'cause_raw', None)
                                   is not None else layers.cause),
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
        # [F4/S6 + Stage1/N2,N7] boundary-aware stamp: clip stamp
        # px on hard walls so iteration-0 cannot start across
        # them; centres preserved.  Ownership stays caller-side:
        # build_figure's seed_mask also feeds the eroded-prototype
        # source and seed_info/debug accounting, and an internal
        # clip would over-clip H3b interior rinds that growth
        # legitimately waives.  Thresholds read from _fig_cfg (no
        # duplicated literals); the typed wall reads the raw
        # unsuppressed typing via strong_typed_wall (identical
        # evidence to the in-loop wall gate).
        # [Stage A/M3] UNION of both walls (was if/elif: on
        # parallax-present frames the typed wall never clipped).
        _swall = _stamp_wall_union(_par_map, layers, _fig_cfg)
        if _swall is not None and _swall.any():
            seeds = clip_seed_stamp(seeds, kept, _swall)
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
        # [Phase 3.2(b)] cold-start credibility gate: with no
        # warped belief mask gating the seed filter, a pop is
        # unverified cold-start evidence (provisional or cold
        # anchors).  Two measured failure modes (unp/pro cat5
        # traces): floods -- maskfrac 0.43-0.83 from clustered
        # seeds (t231 cold flood 0.829 stored and temporally
        # carried into the t236/t239 wrong locks, IoU 0.079/0.092
        # -- two of cat5_pro's wrong=3); sparse locks -- <6 kept
        # seeds on an enclosed background pocket (t100 cold pop
        # kept=5, IoU 0.036 -- the third wrong).  Hollow either to
        # an honest abstention before it can be stored/scored.
        if region.abstain_reason is None and _belief_absent:
            from attention_memory.provisional_seeds import \
                provisional_pop_is_flood as _prov_flood
            _is_flood, _flood_info = _prov_flood(
                region.mask, kept,
                float(getattr(_seed_cfg, "link_radius", 12.0)))
            # Sparse-pocket rule: <6 kept seeds AND a small mask
            # (enclosed background pocket, cat5_pro t100: kept=5,
            # maskfrac 0.074).  Object-scale pops with few seeds
            # (cat1 t26/t54: kept=4, maskfrac 0.38-0.42, coverage
            # 0.16-0.37) are legit and must survive.
            _sparse = (len(kept) < 6
                       and float(_flood_info.get("mask_frac", 0.0)) < 0.15)
            if _is_flood or _sparse:
                region.seed_info["coldstart_gate"] = {
                    "flood": _flood_info, "sparse_kept": int(len(kept))}
                _zh, _zw = np.asarray(region.mask).shape
                region.mask = np.zeros((_zh, _zw), bool)
                region.prob = np.zeros((_zh, _zw), np.float32)
                region.contour = np.zeros((_zh, _zw), bool)
                region.abstain_reason = "coldstart_flood" if _is_flood \
                    else "coldstart_sparse"
                #: [G1] contributions describe the PRE-CAP flooded mask;
                #: relabel them so stats never read stale post-cap
                #: values (e.g. enclosure_mean_in_mask of an emptied mask).
                if region.contributions:
                    region.contributions = {
                        f"pre_cap_{k}": v
                        for k, v in region.contributions.items()}
                region.mask_pixels = 0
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
            from figure.figure import corroboration_ok as _corr_ok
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
                # [F4/S2] corroborated store is the seed-connected
                # Lab-gate component of the grown mask (legacy
                # stored the untrimmed mask).
                _store_mask = region.mask
                # [Stage1/N4] first-pop gap: with persist.lab None
                # (nothing stored yet) trim against the cold-point
                # median prototype store() is about to install, so
                # an initial spill cannot enter belief untrimmed.
                _trim_proto = trim_prototype(persist.lab, _clm)
                if lab_img is not None and _trim_proto is not None \
                        and len(kept):
                    # [Audit fix] connectivity from the S6-clipped
                    # stamp `seeds`, not a fresh unclipped stamp.
                    _trim = lab_gate_trim(
                        region.mask, lab_img, _trim_proto,
                        float(_seed_cfg.lab_gate), seeds)
                    _store_mask = resolve_store_mask(region.mask,
                                                     _trim)
                    if _store_mask is not None and _trim is not None \
                            and _trim.any():
                        # [Stage A/M6] NB resolve_store_mask already
                        # IS _trim here (non-empty trim -> trim);
                        # the old redundant re-assignment is gone.
                        # [F4/S2] publish the validated trim on
                        # the reported region (mask/contour/prob),
                        # mirroring the temporal branch below.
                        from scipy.ndimage import binary_erosion \
                            as _berode_c
                        from scipy.ndimage import gaussian_filter \
                            as _gfilt_c
                        from figure.figure import _fuse_gain as _fg_c
                        region.mask = _store_mask.copy()
                        region.mask_pixels = int(_store_mask.sum())
                        region.contour = region.mask & ~_berode_c(
                            region.mask)
                        _pg = np.clip(_gfilt_c(
                            region.mask.astype(np.float64),
                            float(_fig_cfg.soft_sigma),
                            mode="nearest"), 0.0, 1.0)
                        region.prob = _fg_c(
                            enc_map, _pg, dord,
                            tuple(_fig_cfg.ownership_weights))
                if _store_mask is not None:
                    persist.store(_store_mask, arr,
                                  lab_points=cold_kept_pts)
                    persist.note_outcome(True, corroborated=True)
                else:
                    # [Audit fix S2] corroboration contradicted by
                    # pixel evidence (empty validated trim): store
                    # nothing and abstain the reported region,
                    # mirroring the temporal branch below -- never
                    # fall back to the untrimmed grown mask.
                    region.mask = np.zeros_like(region.mask)
                    region.mask_pixels = 0
                    region.contour = np.zeros_like(region.mask)
                    region.prob = np.zeros_like(region.prob)
                    region.ownership = None
                    region.abstain_reason = \
                        "corroborated_validation_empty"
                    persist.note_outcome(False)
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
                    # [F4/S2] shared seed-connected Lab-gate trim
                    # (identical predicate to the corroborated
                    # store above; publishes below as before).
                    _vmask = lab_gate_trim(region.mask, lab_img,
                                           persist.lab,
                                           float(_seed_cfg.lab_gate),
                                           seeds)
                    if _vmask is None:
                        _vmask = region.mask.copy()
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
                        from figure.figure import _fuse_gain as _fg2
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
                   bg_tracked_ids: Optional[Sequence[Any]] = None,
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
        for the tracked rebuild).  ``bg_tracked_ids`` (Commit 2,
        optional) labels every row with its persistent track id;
        only background entries are consumed, updating those graph
        nodes at their current tracked coords by IDENTITY.  When
        omitted, background identity falls back to greedy KD-tree
        proximity against ``_prev_graph`` anchors (prev-epoch
        coords; ``prev_graph`` is caller-pinned -- pc_eval_video
        passes the enrollment graph at t=0 and None after, so the
        fallback anchors stay at enrollment positions and identity
        error grows with drift; supplying ids avoids it entirely).  Depths, when supplied, belong to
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
        # matched on fg rows by tracked_id; bg rows are matched by
        # proximity to the belief's expected foreground points
        # (previous-frame positions) -- this suppression path does
        # not consume bg_tracked_ids (identity there only feeds the
        # tracked rebuild below).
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
                            from motion_ego_rigidity.ego import _spread as _spread_l10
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
            # [Build Z9.5 F2] live background nodes stay current.
            # [Commit 2] when the caller carries persistent per-row
            # track ids (bg_tracked_ids), bg rows update their OWN
            # graph nodes by identity at current coords -- no
            # proximity rematching.  Otherwise fall back to matching
            # bg rows to prev-graph anchors by prev-epoch proximity
            # (greedy 1-to-1, KD-tree; documented fallback, see the
            # step_frame docstring).  Scene-graph population is
            # decoupled from fg identity (fg_idx / _positions2d /
            # cold seeds unchanged); tracked_view_input prunes only
            # nodes no live row explains, floored at PLACE_MIN
            # anchors, so low-fg frames cannot starve the tracked
            # rebuild / belief / freeze.
            _bg_ids_given = (bg_tracked_ids is not None
                             and len(bg_tracked_ids) == len(prev_xy))
            if _bg_ids_given:
                for _gi in np.flatnonzero(bg_mask & finite_xy):
                    _tid = bg_tracked_ids[int(_gi)]
                    if _tid is not None and _tid not in positions:
                        positions[_tid] = tuple(map(float, cur_xy[_gi]))
            _prev_anchors = getattr(
                getattr(self._prev_graph, "subgraph", None),
                "anchor_of_node", None) or {}
            if (not _bg_ids_given and _prev_anchors
                    and len(bg_mask) == len(prev_xy)):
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
                support_radius=_pin_sup,
                interior_map=_imap, ego_sim=_ego_sim,
                prev_pm=getattr(self, "_pm", None))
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
                    support_radius=_pin_sup,
                    interior_map=_imap, ego_sim=_ego_sim,
                prev_pm=getattr(self, "_pm", None))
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
