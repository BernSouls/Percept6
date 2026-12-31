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

### `attention_memory/adapters.py:18-22` — def `require_frame`

```python
def require_frame(depths, view_id):
    bad = [d.place_id for d in depths if d.frame_view_id != view_id]
    if bad:
        raise ValueError(f"depths not in frame {view_id}: {bad[:3]}")
    return [d for d in depths if d.observable]
```

### `attention_memory/adapters.py:25-52` — def `verify_anchor`

```python
def verify_anchor(verify_cloud, build_inputs, refresh_2d=None,
                  min_correspondences=4, **verify_kwargs):
    """build_inputs(obs, reasons, allow_3d) -> None, or
    (cloud, correspondences, depth_order_edges, inlier_ids(result)).
    Edges must be in the target view's frame."""
    def anchor(obs, reasons, allow_3d):
        #: [Build Q guard] allow_3d is enforced HERE, not delegated:
        #: with allow_3d=False the 3D verification never runs (no
        #: cloud build, no verify_cloud) -- fall back to the 2D
        #: refresh on drift, else abstain.
        if not allow_3d:
            if refresh_2d and "drift" in reasons and refresh_2d(obs):
                return AnchorResult(Status.REFRESHED_2D)
            return AnchorResult(Status.ABSTAINED)
        inputs = build_inputs(obs, reasons, allow_3d)
        if inputs is None:
            if refresh_2d and "drift" in reasons and refresh_2d(obs):
                return AnchorResult(Status.REFRESHED_2D)
            return AnchorResult(Status.ABSTAINED)
        cloud, corr, edges, inlier_ids = inputs
        r = verify_cloud(cloud, corr, depth_order_edges=edges,
                         min_correspondences=min_correspondences, **verify_kwargs)
        if r.n_correspondences < min_correspondences:
            return AnchorResult(Status.ABSTAINED)
        if not r.accepted:
            return AnchorResult(Status.REJECTED)
        return AnchorResult(Status.ACCEPTED, tuple(inlier_ids(r)))
    return anchor
```

### `attention_memory/attention_cfg.py:9-32` — def `get_attn`

```python
def get_attn(runner):
    #: [Build Z6] lazily-created MemoryAttention (keyframe bank
    #: + multi-cue verdicts). [Part 4] Z5 bundle sole path: the
    #: attention object always exists (the disabled-Z5 None
    #: return and every ``enable_z5_fixes`` gate are deleted).
    attn = getattr(runner, "_attn", None)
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
        runner._attn = attn
    return attn
```

### `attention_memory/freeze_witnesses.py:13-53` — def `freeze_enc_contrast`

```python
def freeze_enc_contrast(image, frame_enc_map, snap):
    """[Build Z8d L7] same-frame pre-pop enclosure contrast
    at candidate snapshot anchors: median enc_map at anchors
    minus the 2px frame-border median.  None (witness absent,
    never a deferral) when the current frame or anchors are
    unavailable or anything raises."""
    try:
        _arr = image
        if _arr is None or snap is None:
            return None
        _arr = np.asarray(_arr)
        _pts = np.asarray(getattr(snap, "anchors", None), float)
        if _pts.ndim != 2 or len(_pts) == 0:
            return None
        _enc = frame_enc_map(_arr)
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
```

### `attention_memory/freeze_witnesses.py:56-159` — def `freeze_fg_motion_frac`

```python
def freeze_fg_motion_frac(snap, prev_pos=None, cur_pos=None,
                          last_ego_T=None):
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
        _T = last_ego_T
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
```

### `attention_memory/memory_attention.py:80-174` — class `AttentionConfig`

```python
class AttentionConfig:
    """Every knob of the memory-attention rule (Z5 literals retired
    to here: relax 0.66 -> tau_relax_median, veto 0.50 ->
    tau_veto_median, coast horizon 90 stays a runner gate-age
    concern, pair floor 8 -> min_pairs)."""
    min_places: int = 8
    min_pairs: int = 8
    coast_horizon_calls: int = 90
    min_cues: int = 3
    tau_relax_median: float = 0.62
    tau_relax_mean: float = 0.645
    # [Build Z7b] half-width of the borderline abstain band around
    # tau_relax_median: entry medians inside
    # [tau_relax_median - abstain_band, tau_relax_median + abstain_band]
    # abstain ("borderline_band") instead of knife-edge relaxing or
    # blindly holding.  Default 0.0 = disabled (Z6 contract preserved
    # bit-for-bit); the runner enables 0.04.  Width evidence (Z7a
    # traces, slot-0-relative): healthy-hold minima cat1 0.706 /
    # cat5 0.655, historical wrong-pm point 0.61; untouched cat3 was
    # NOT used to tune this (its 0.607 minimum is a check, not a fit).
    abstain_band: float = 0.0
    # [Build Z7f] bottom-up information-content floor for slot-0
    # freezing: freeze_anchor defers (returns False, counted on
    # MemoryAttention.deferred_low_info) while the candidate gated
    # build's snapshot_richness is below this floor, instead of
    # permanently locking slot 0 onto the first gated build even
    # when it spans a flat, low-information uniform surface.
    # Default 0.0 = disabled (Z6/Z7e contract preserved bit-for-bit:
    # richness is below 0.0 never); the live runner opts in.
    # Threshold evidence (fitted on synthetic archetypes + cat1/
    # cat5 gated builds ONLY; cat3/white measured afterwards as
    # untouched checks): with the audit-revised metric (stripped
    # COLOUR MAD + local BOUNDARY variation) accepted freeze
    # builds score cat1 t41 3.43 / cat5 t5 3.24; full gated-series
    # minima 2.86 (cat1) / 2.44 (cat5).  The runner floor sits
    # between the textured-flat synthetic archetype and the
    # weakest gated cat build (see tests for the archetype values
    # under this metric).
    freeze_min_info: float = 0.0
    # [Build Z7f audit revision] provisional warm-up: when the
    # floor is enabled, slot 0 freezes only after this many
    # CONSECUTIVE gated, richness-clearing frames whose stripped-
    # COLOUR prototypes stay within freeze_proto_gate of the
    # streak's first frame (common-fate/fg coherence proxy from
    # existing mats).  A low-info gated frame or a prototype jump
    # restarts the streak.  [Build Z7g bug #5] an UNGATED frame
    # also resets it (note_ungated_frame, called by the runner):
    # Z7f's neutral ungated handling let non-consecutive gated
    # builds complete the streak.  Inert when freeze_min_info == 0
    # (legacy).
    # Consecutive-frame prototype distances on cat1/cat5 gated
    # series: median ~0.9, p90 ~4-5, max 13.7 -- gate 15.0 sits
    # just above the genuine-motion max.
    freeze_warmup_frames: int = 3
    freeze_proto_gate: float = 15.0
    # [Build Z8d L7] pre-pop enclosure-contrast floor for slot-0
    # freezing: when > 0, freeze_anchor additionally defers while
    # the same-frame enclosure contrast at the candidate snapshot
    # anchors (median enc_map at anchors minus frame-border
    # median, measured by the RUNNER on the current frame -- never
    # a stale t-1 map, never an F-mask enc-delta that cannot exist
    # before the first pop) is below this floor.  Default 0.0 =
    # disabled (legacy bit-for-bit); the live runner opts in at
    # 0.05, calibrated from measured freeze-attempt contrasts:
    # cat1 attempts 0.063-0.161 (its gated-snapshot contrast p50
    # is ~0.01, so any floor >= ~0.1 would block slot 0
    # indefinitely), cat5 >= 0.318, cat3 >= 0.485, white >= 0.912.
    # The witness only ever DEFERS (streak reset, counted on
    # deferred_low_enc); it never loosens the richness floor or
    # the gating/warm-up guards, and an unmeasured contrast
    # (None) never defers.
    freeze_min_enc_contrast: float = 0.0
    # [L7 completion; Part 4 split] the fg-motion enclosure rescue
    # and the 10-frame provisional revocation (note_slot0_verdict)
    # are UNCONDITIONAL.  The border-fraction deferral and the
    # periodic-regularity (``median_reg``/L5c) deferral are DELETED:
    # both blocked legitimate freezes (border-touching subjects;
    # tabby fur rating 0.99 periodic).
    tau_veto_median: float = 0.55
    tau_veto_mean: float = 0.60
    min_low_cues: int = 2
    warn_floors: Tuple[Tuple[str, float], ...] = (
        ("COLOUR", 0.80), ("SURFACE", 0.70), ("BOUNDARY", 0.60),
        ("STRUCTURE", 0.55), ("COVERAGE", 0.62))
    slot0_floor_median: float = 0.50
    nonanchor_hold_median: float = 0.72
    # keyframe bank
    max_keyframes: int = 5
    admit_median_min: float = 0.80
    admit_mean_min: float = 0.78
    admit_slot0_median_min: float = 0.65
    admit_distinct_min: float = 0.15
    # memory-verified region expansion (defect-2 repair)
    expand_min_median: float = 0.60
    expand_pair_structure_min: float = 0.30
```

### `attention_memory/memory_attention.py:208-218` — class `AttentionVerdict`

```python
class AttentionVerdict:
    action: str                              # hold|relax|veto|abstain
    combined_score: Optional[float]          # mean over available cues
    median_score: Optional[float]
    cue_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    n_matched: int = 0
    active_kf_count: int = 0
    best_kf: Optional[int] = None
    slot0_median: Optional[float] = None
    regime_guarded: bool = False  # True only on regime_mismatch abstain (see score_against)
    reason: str = ""
```

### `attention_memory/memory_attention.py:720-1202` — class `MemoryAttention`

```python
class MemoryAttention:
    """Pose-safe keyframe bank + multi-cue verdicts."""

    def __init__(self, cfg: Optional[AttentionConfig] = None):
        self.cfg = cfg or AttentionConfig()
        self._bank: list = []
        # [Build Z7f] freeze-guard observability: last candidate
        # richness seen by freeze_anchor and how many gated
        # candidates were deferred as low-information.
        self.last_freeze_info: Optional[float] = None
        self.deferred_low_info: int = 0
        # [Build Z8d L7] enclosure-witness observability (mirror).
        self.last_freeze_enc: Optional[float] = None
        self.deferred_low_enc: int = 0
        # [Build Z7f audit revision] warm-up streak observability.
        self.freeze_streak: int = 0
        self.deferred_warmup: int = 0
        self._streak_proto: Optional[np.ndarray] = None
        # [Part 4] provisional-revocation state (slot-0 age in frames
        # since freeze, consecutive veto streak, revocation count).
        # (deferred_border_frac / deferred_periodic_reg counters
        # deleted with their guards.)
        self.revoked_provisional: int = 0
        self._slot0_age: int = 0
        self._slot0_veto_streak: int = 0

    # -- bank management -------------------------------------------------
    @property
    def bank_size(self) -> int:
        return len(self._bank)

    @property
    def has_anchor(self) -> bool:
        return bool(self._bank)

    def freeze_anchor(self, snap: PlaceSnapshot,
                      enc_contrast: Optional[float] = None, *,
                      fg_motion_frac: Optional[float] = None) -> bool:
        """Slot 0: frozen forever from the first verified seeded
        build; never overwritten (anti-ratchet).

        [Build Z7f] when ``cfg.freeze_min_info > 0`` the candidate
        must also clear the bottom-up information-content floor
        (:func:`snapshot_richness`): a low-information gated build
        (places spanning one flat uniform surface) is DEFERRED --
        counted on ``deferred_low_info``, richness recorded on
        ``last_freeze_info`` -- and slot 0 stays open for a later,
        richer seeded build instead of locking forever onto the
        blanket.  Default floor 0.0 disables the guard entirely
        (legacy behaviour bit-for-bit)."""
        if self._bank or snap is None or not snap.gated:
            return False
        _floor = float(getattr(self.cfg, "freeze_min_info", 0.0) or 0.0)
        _efloor = float(getattr(
            self.cfg, "freeze_min_enc_contrast", 0.0) or 0.0)
        _info = None
        if _floor > 0.0 or _efloor > 0.0:
            _info = snapshot_richness(snap)
            self.last_freeze_info = _info
        # [p6ext audit] _as_float hoisted above its first use so
        # enc_contrast gets the same bool/finite guard as the
        # other guard kwargs (was a raw float()).
        def _as_float(_v):
            # [Audit fix 4] bool is an int subclass (True -> 1.0
            # would spuriously defer/rescue) and inf/nan are not
            # measurements: both read as unmeasured (None).
            if _v is None or isinstance(_v, bool):
                return None
            try:
                _val = float(_v)
            except (TypeError, ValueError):
                return None
            return _val if math.isfinite(_val) else None

        _enc_f = _as_float(enc_contrast)
        if _enc_f is not None:
            self.last_freeze_enc = _enc_f
        # [Part 4] border-fraction and periodic-regularity (L5c)
        # deferrals DELETED (see AttentionConfig note).  Unparseable
        # guard kwargs read as unmeasured (None): they never rescue
        # and must not raise out of freeze_anchor.
        # [Build Z8d L7] independent enclosure witness: a
        # near-zero-contrast candidate (anchors in open,
        # unenclosed surface) defers slot 0 exactly like a
        # low-information one.  Unmeasured (None) never defers.
        # [L7 completion] OR-branch rescue: strong moving-foreground
        # anchor coverage (>= 0.40) overrides the enclosure deferral
        # (the candidate is anchored on the moving subject even
        # though the frame enclosure contrast is low).
        _enc_low = (_efloor > 0.0 and _enc_f is not None
                    and _enc_f < _efloor)
        _fmf = _as_float(fg_motion_frac)
        _enc_rescue = (_fmf is not None and _fmf >= 0.40)  # [Part 4] unconditional
        if _enc_low and not _enc_rescue:
            self.deferred_low_enc += 1
            self.freeze_streak = 0
            self._streak_proto = None
            return False
        if _floor > 0.0:
            if _info < _floor:
                self.deferred_low_info += 1
                self.freeze_streak = 0
                self._streak_proto = None
                return False
            # [Build Z7f audit revision] provisional warm-up:
            # require freeze_warmup_frames consecutive gated,
            # richness-clearing frames with coherent stripped-
            # COLOUR prototypes before the permanent freeze.
            _warm = int(getattr(self.cfg, "freeze_warmup_frames", 3)
                        or 0)
            if _warm > 1:
                _proto = _colour_prototype(snap)
                _pgate = float(getattr(self.cfg, "freeze_proto_gate",
                                       15.0))
                if (_proto is not None and self._streak_proto is not None
                        and float(np.linalg.norm(
                            _proto - self._streak_proto)) > _pgate):
                    # view changed under the streak: restart here
                    self._streak_proto = _proto
                    self.freeze_streak = 1
                else:
                    if self._streak_proto is None and _proto is not None:
                        self._streak_proto = _proto
                    self.freeze_streak += 1
                if self.freeze_streak < _warm:
                    self.deferred_warmup += 1
                    return False
        self._bank.append(snap)
        # [L7 completion] the provisional-revocation clock starts
        # at freeze (10 frames to prove slot 0, then permanent).
        self._slot0_age = 0
        self._slot0_veto_streak = 0
        return True

    def note_slot0_verdict(self, verdict) -> bool:
        """[L7 completion] once-per-frame slot-0 verdict ageing.

        The runner calls this AT MOST once per frame (never from
        code paths that can run 0-2x per frame).  While the bank
        is non-empty and the slot-0 age is under 10 frames, each
        call ages slot 0 by one frame; at age 10 slot 0 is
        permanent and verdicts have no effect.  Within the
        provisional window: three CONSECUTIVE vetoes revoke the
        provisional freeze (bank cleared, streak/age/proto reset,
        ``revoked_provisional`` incremented, True returned so the
        runner can drop dependent state immediately); a hold
        resets the veto streak; an abstain neither increments nor
        resets it (absence of evidence is not evidence either
        way).  Inert (False, no state change) when the bank is empty.
        [Part 4] unconditional (the L7 flag is deleted)."""
        if not self._bank:
            return False
        if self._slot0_age >= 10:
            return False                       # permanent after frame 10
        self._slot0_age += 1
        action = getattr(verdict, "action", None)
        if action == "veto":
            self._slot0_veto_streak += 1
            if self._slot0_veto_streak >= 3:
                self._bank.clear()
                self.freeze_streak = 0
                self._streak_proto = None
                self._slot0_age = 0
                self._slot0_veto_streak = 0
                self.revoked_provisional += 1
                return True
        elif action == "hold":
            self._slot0_veto_streak = 0
        # abstain / unknown: streak untouched, never revokes here
        return False

    def note_ungated_frame(self) -> None:
        """[Build Z7g bug #5 fix] reset the provisional freeze
        warm-up streak.  The warm-up requires CONSECUTIVE gated,
        richness-clearing frames; Z7f left ungated frames neutral
        (neither advancing nor resetting), so gated builds
        separated by ungated frames could still complete a
        'consecutive' streak.  The runner calls this on every
        ungated frame before slot 0 freezes.  Once the bank is
        frozen the streak is meaningless and untouched."""
        if not self._bank:
            self.freeze_streak = 0
            self._streak_proto = None

    def distinctness(self, cand: PlaceSnapshot) -> float:
        """Fraction of candidate anchors with no bank anchor within
        one support radius (0 when the bank is empty/unmeasured)."""
        if not self._bank or cKDTree is None:
            return 0.0
        sup = float(cand.support_radius
                    or self._bank[0].support_radius or 0.0)
        if sup <= 0.0:
            return 0.0
        bank_anchors = np.vstack([e.anchors for e in self._bank])
        tree = cKDTree(bank_anchors)
        dist, _ = tree.query(cand.anchors, distance_upper_bound=sup)
        return float((~np.isfinite(dist)).mean())

    def consider_admission(
            self, cand: PlaceSnapshot
    ) -> Tuple[bool, AttentionVerdict, float]:
        """Admit ``cand`` as a new keyframe iff it clearly verifies
        against the bank AND is sufficiently distinct in layout.
        Slot 0 must never be bypassed: with an empty bank this only
        freezes the anchor (via :meth:`freeze_anchor` callers)."""
        verdict = self.verify(cand)
        distinct = self.distinctness(cand)
        cfg = self.cfg
        ok = (cand.gated and self._bank
              and len(self._bank) < cfg.max_keyframes
              and verdict.median_score is not None
              and verdict.median_score >= cfg.admit_median_min
              and (verdict.combined_score or 0.0) >= cfg.admit_mean_min
              and (verdict.slot0_median is None
                   or verdict.slot0_median >= cfg.admit_slot0_median_min)
              and distinct >= cfg.admit_distinct_min)
        if ok:
            self._bank.append(cand)
        return bool(ok), verdict, distinct

    # -- verification ------------------------------------------------------
    def _score_bank(self, cand: PlaceSnapshot) -> list:
        return [score_against(entry, cand, self.cfg)
                for entry in self._bank]

    def verify(self, cand: Optional[PlaceSnapshot]) -> AttentionVerdict:
        """Best-entry multi-cue verdict for a candidate snapshot."""
        cfg = self.cfg
        base = AttentionVerdict(action="abstain", combined_score=None,
                                median_score=None,
                                cue_scores={c: None for c in ALL_CUES},
                                active_kf_count=len(self._bank))
        if cand is None:
            base.reason = "bad_snapshot"
            return base
        if not self._bank:
            base.reason = "no_bank"
            return base
        # [Build Z7e regime contract] A gated/ungated candidate
        # mismatch no longer abstains wholesale.  Bank entries are
        # frozen/admitted gated-only (descriptor regime pure), but
        # LIVE builds are legitimately ungated whenever the motion
        # gate abstains (cold start, still subject, caller fg mask)
        # -- that is a production regime, not an error, and the Z7d
        # harness's post-hoc snapshot-flag flips were papering over
        # exactly this.  score_against abstains per-cue where the
        # descriptor spaces genuinely differ (STRUCTURE: object
        # frame + landmark-population density), while the patch-local
        # cues (COLOUR/SURFACE/BOUNDARY) and COVERAGE remain
        # comparable -- measured on same-image gated-vs-ungated
        # builds: COLOUR 0.84 / SURFACE 1.00 / BOUNDARY 0.82.
        # The verdict still carries regime_guarded=True whenever the
        # surviving report was scored cross-regime, and min_cues /
        # min_pairs abstentions below still apply unchanged.
        # Cross-regime HOLDs are honoured; veto/relax downgrade to
        # abstain further below (destructive actions need full-cue
        # evidence).
        scored = self._score_bank(cand)
        slot0 = scored[0]
        best_i, best = 0, slot0
        for i, ps in enumerate(scored):
            if ps.median is not None and (
                    best.median is None or ps.median > best.median):
                best_i, best = i, ps
        avail = [best.cue_scores[c] for c in ALL_CUES
                 if best.cue_scores.get(c) is not None]
        base.cue_scores = dict(best.cue_scores)
        base.n_matched = best.n_matched
        base.best_kf = best_i if best.n_matched else None
        base.slot0_median = slot0.median
        base.regime_guarded = best.regime_guarded
        base.active_kf_count = len(self._bank)
        if best.n_matched < cfg.min_pairs:
            base.reason = "too_few_pairs"
            return base
        if len(avail) < cfg.min_cues:
            base.reason = "too_few_cues"
            return base
        # Anti-hostage combine across entries: the frozen anchor
        # holds on its own verdict.  A non-anchor keyframe may
        # rescue a pose the anchor no longer recognises only with
        # a STRONG match (median >= nonanchor_hold_median) and
        # only while the anchor does not egregiously disagree --
        # a merely-adequate extra entry (cat5 wrong lock vs the
        # legitimately admitted t49 keyframe: median 0.638 vs
        # slot-0 0.607) must not vouch for a false lock.  An
        # abstaining anchor (no measurable overlap, e.g. a rotated
        # pose) does not block a strong keyframe rescue.
        # [p6ext audit] an under-cued slot 0 (fewer available cues
        # than cfg.min_cues -- a cross-regime or partially scored
        # frozen anchor) abstains as too_few_cues without _classify:
        # it must neither hold on its own nor veto/block a valid
        # keyframe rescue via the floor-median test below.  A fully
        # cued slot 0 keeps the _classify verdict (and its veto).
        slot0_avail = [slot0.cue_scores[c] for c in ALL_CUES
                       if slot0.cue_scores.get(c) is not None]
        slot0_under_cued = len(slot0_avail) < cfg.min_cues
        if slot0_under_cued:
            slot0_action, slot0_reason = "abstain", "too_few_cues"
        else:
            slot0_action, slot0_reason = _classify(slot0, cfg)
        best_action, best_reason = _classify(best, cfg)
        report, report_i = best, best_i
        if slot0_action == "hold":
            action, reason = "hold", "verified"
            report, report_i = slot0, 0
        elif best_action == "hold" and best_i != 0 \
                and best.median is not None \
                and best.median >= cfg.nonanchor_hold_median \
                and (slot0_under_cued or slot0.median is None
                     or slot0.median >= cfg.slot0_floor_median):
            action, reason = "hold", "verified_keyframe"
        elif slot0_action == "veto" and best_action == "veto":
            action, reason = "veto", "multi_cue_veto"
        elif slot0_action == "abstain" and best_action == "abstain":
            if "borderline_band" in (slot0_reason, best_reason):
                # [Build Z7b] scored but borderline: keep the best
                # report (median/cues stay visible to consumers such
                # as memory-verified seeding expansion).
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "unscorable"
                report = None
        elif slot0_action == "abstain" and best_action == "hold":
            # [Build Z7a fix] unscorable anchor + merely-adequate
            # non-anchor entry: neither verifies nor refutes --
            # abstain honestly instead of falling through to relax.
            # [Build Z7b] a borderline (band) anchor abstention is
            # labelled as such rather than as unscorable.
            if slot0_reason == "borderline_band":
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "anchor_unscorable_weak_keyframe"
        elif slot0_action == "veto":
            # [Build Z7f audit fix] the frozen anchor vetoes and no
            # keyframe met the rescue bar above: the anchor's veto
            # stands.  (Previously this fell into the generic else
            # and emitted relax/"verified" -- _classify's hold
            # reason leaking through a veto override.)
            action, reason = "veto", "slot0_floor_failed"
        else:
            action, reason = "relax", best_reason
        # [Build Z7e regime contract, safety half] cross-regime
        # evidence may HOLD (positive match on the comparable cues)
        # but may not VETO or RELAX: those are the destructive /
        # region-releasing actions consumers act on (the motion
        # gate clears its coasted region on veto), and they must
        # rest on full-cue evidence.  A cross-regime veto/relax is
        # downgraded to an honest abstention (median/cues stay
        # visible for diagnostics; matched-anchor expansion is
        # separately gated on hold, see matched_anchors).
        if cand.gated != self._bank[0].gated \
                and action in ("veto", "relax"):
            action, reason = "abstain", "regime_guarded_abstain"
        if report is not None:
            base.cue_scores = dict(report.cue_scores)
            base.n_matched = report.n_matched
            base.best_kf = report_i if report.n_matched else None
            base.regime_guarded = report.regime_guarded
            base.median_score = report.median
            base.combined_score = report.mean
        else:
            base.median_score = None
            base.combined_score = None
        base.action = action
        base.reason = reason
        return base

    def matched_anchors(self, cand: Optional[PlaceSnapshot],
                        verdict: Optional[AttentionVerdict] = None
                        ) -> Optional[np.ndarray]:
        """Current-map anchors verified against the bank (best
        entry's greedy pairs, STRUCTURE-cosine gated when available)
        -- the memory-verified cloud for region seeding.  None when
        the candidate does not verify (never expand on faith)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z7e] cross-regime expansion requires an actual
        # hold (borderline-band medians stay visible for same-
        # regime consumers; cross-regime pairs have no STRUCTURE
        # gate, so the verdict itself must carry the verification).
        # [Build Z9.5 F4] hold required UNCONDITIONALLY: same-regime
        # pairs DO have a STRUCTURE gate, but a same-regime veto /
        # relax / abstain verdict means the bank entry contradicts
        # the candidate -- expanding on it seeds the figure from a
        # rejected snapshot (slot0 veto 0.301 must not expand kf1).
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
            idx = ps.cand_idx[keep]
        else:
            idx = ps.cand_idx
        if len(idx) < self.cfg.min_pairs:
            return None
        return cand.anchors[idx]

    def matched_anchor_pairs(
            self, cand: Optional[PlaceSnapshot],
            verdict: Optional[AttentionVerdict] = None,
            with_idx: bool = False
            ) -> Optional[Tuple]:
        """[Build Z7e] :meth:`matched_anchors` plus the per-pair
        multi-cue descriptor cosine (median over the cues that
        scored for that pair; STRUCTURE abstains cross-regime).

        Returns ``(anchors, pair_cos)`` aligned row-for-row (plus
        candidate-snapshot row indices when ``with_idx=True``, for
        callers that intersect the pairs with a per-place mask
        such as current-frame foreground identity), or ``None``
        exactly when :meth:`matched_anchors` would return ``None``
        (same verdict gates, same STRUCTURE pair gate).
        The figure seed filter consumes ``pair_cos`` as its
        appearance evidence (see ``figure.filter_seed_points``), so
        the production path computes it here instead of callers
        recomputing descriptor cosines ad hoc -- and, crucially,
        with honest snapshot regime flags (no flag mutation)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z9.5 F4] hold required unconditionally (see
        # matched_anchors); regime_guarded only affects cue gating.
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        ref = self._bank[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
        else:
            keep = np.ones(len(ps.cand_idx), bool)
        idx = np.flatnonzero(keep)
        if len(idx) < self.cfg.min_pairs:
            return None
        # per-pair median cosine over the scored descriptor cues
        cols = []
        for cue in DESCRIPTOR_CUES:
            if ps.regime_guarded and cue == "STRUCTURE":
                continue  # cross-regime: not comparable (see verify)
            if cue == "COLOUR" and ref.mats[cue].shape[1] == 8:
                # [Build Z7f audit fix] same v2 masking as
                # score_against: metadata slots excluded, pairs
                # without a chromatic measurement on both sides
                # contribute NaN (nanmedian over remaining cues).
                # [Phase A] v2-stub-only, as in score_against:
                # production v1 COLOUR (61 dims) has no metadata
                # tail and takes the plain full-width cosine.
                _, cos = _median_cosine(
                    ref.mats[cue], cand.mats[cue],
                    ps.ref_idx, ps.cand_idx, 1,
                    use_cols=slice(0, 6),
                    pair_valid=_colour_pair_valid(
                        ref.mats[cue], cand.mats[cue],
                        ps.ref_idx, ps.cand_idx))
            else:
                _, cos = _median_cosine(ref.mats[cue], cand.mats[cue],
                                        ps.ref_idx, ps.cand_idx, 1)
            cols.append(cos)
        if not cols:
            return None
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            pair_cos = np.nanmedian(np.vstack(cols), axis=0)
        pair_cos = np.where(np.isfinite(pair_cos), pair_cos, 0.0)
        sel = idx
        if with_idx:
            return (cand.anchors[ps.cand_idx[sel]], pair_cos[sel],
                    ps.cand_idx[sel])
        return cand.anchors[ps.cand_idx[sel]], pair_cos[sel]
```

### `attention_memory/memory_attention.py:257-265` — def `try_snapshot`

```python
def try_snapshot(pm, gated: bool,
                 cfg: AttentionConfig) -> Optional[PlaceSnapshot]:
    """Snapshot or None (abstain) on expected shape problems only."""
    if pm is None:
        return None
    try:
        return snapshot_from_pm(pm, gated, cfg)
    except SnapshotError:
        return None
```

### `attention_memory/provisional_seeds.py:27-58` — def `provisional_pop_is_flood`

```python
def provisional_pop_is_flood(mask, kept_pts, link_radius):
    """(is_flood, info) for a provisional-source grown mask.

    Flood signature: the grown region covers a large frame
    fraction while the kept seed points support only a small part
    of it (seeds clustered on enclosed background; growth leaked
    through stripped exterior walls).  ``info`` carries the
    measured maskfrac + seed-coverage for seed_info reporting.
    """
    m = np.asarray(mask, bool)
    h, w = m.shape
    frac = float(m.mean()) if m.size else 0.0
    info = {"mask_frac": frac, "seed_cov": None}
    if frac <= PROVISIONAL_SPARSE_FRAC:
        return False, info
    cov = 0.0
    pts = np.asarray(kept_pts, float) if kept_pts is not None \
        else np.zeros((0, 2))
    if len(pts):
        from scipy.ndimage import binary_dilation
        sm = np.zeros((h, w), bool)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        sm[yi, xi] = True
        dil = binary_dilation(
            sm, iterations=max(1, int(round(float(link_radius)))))
        cov = float((m & dil).sum()) / max(int(m.sum()), 1)
    info["seed_cov"] = cov
    flood = bool(frac > PROVISIONAL_MASK_FRAC_MAX
                 or (frac > PROVISIONAL_SPARSE_FRAC
                     and cov < PROVISIONAL_SPARSE_COV_MAX))
    return flood, info
```

### `attention_memory/provisional_seeds.py:77-276` — def `provisional_seed_points`

```python
def provisional_seed_points(bg_tracks, enc_map, w, h):
    """Motion-proposed provisional seed points for cold start.

    Verbatim logic: fg rows whose displacement residual vs the
    frame median (ego proxy) is >= 1.5px (top-250); if fewer than
    3, fall back to fg rows ranked by enclosure (top-150, enc > 0.5
    STRICT — B5's neutral 0.5 abstain must not count as positive
    enclosure evidence [Cleanup-1]); if that also yields < 3 and an
    enclosure map exists, fall back further to ALL finite rows
    ranked by the same bar [Phase 3.2(c) starve rescue].  Returns
    the (N, 2) point set
    when >= 3 in-frame points survive, else None; any failure
    returns None (never raises), matching the original inline
    try/except-pass.
    """
    if bg_tracks is None:
        return None
    _lbt = bg_tracks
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
                _motion_pts = _pts_p.copy()
                if enc_map is not None and len(_pts_p) >= 3:
                    # [Phase 3.2(c) refinement] motion-selected fg
                    # rows can sit on open background (split
                    # mislabels, camera residual): cat3 t100 had
                    # 41 motion pts but only 1 passed the seed
                    # filter's enclosure gate.  Require enclosure
                    # support (STRICT > 0.5, the Cleanup-1 bar)
                    # when it exists; the fg/all-rows enclosure
                    # fallbacks below then engage, with the legacy
                    # motion set kept as last resort.
                    _mx = np.clip(np.round(
                        _pts_p[:, 0]).astype(int), 0, w - 1)
                    _my = np.clip(np.round(
                        _pts_p[:, 1]).astype(int), 0, h - 1)
                    _mev = np.asarray(enc_map, float)[_my, _mx]
                    _strong = _pts_p[_mev > 0.5]
                    if len(_strong) >= 3:
                        _pts_p = _strong
                    else:
                        _pts_p = _strong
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
                #: [Commit A] the all-rows enclosure ranking is
                #: computed ONCE and shared by the minority union
                #: below and the starve rescue after it (was: two
                #: _enc_ranked_rows calls on the same rows).
                _ranked_all = (_enc_ranked_rows(_cv[_fin],
                                            enc_map, w, h)
                               if enc_map is not None
                               else None)
                # [H3c] enclosure-strong row count BEFORE the
                # top-150 cap: the minority-union trigger below is
                # documented ([Commit 3]) as "<1/3 of ALL
                # enclosure-strong rows", but compared against the
                # CAPPED sample (<=150), so a 132-point motion
                # selection over 1129 strong rows (cat3 t25, 12%)
                # never fired the union and motion-residual bias
                # (rug LK residuals >=1.5px; torso p50 0.73px) went
                # uncorrected.  Measure the minority uncapped.
                _n_strong = 0
                if enc_map is not None and _fin.any():
                    _sx = np.clip(np.round(_cv[_fin][:, 0]).astype(int),
                                  0, w - 1)
                    _sy = np.clip(np.round(_cv[_fin][:, 1]).astype(int),
                                  0, h - 1)
                    _strong_rows = _cv[_fin][np.asarray(
                        enc_map, float)[_sy, _sx] > 0.5]
                    # [I4] count UNIQUE points, not raw track rows:
                    # bg_tracks rows carry duplicated (prev, curr)
                    # pairs (measured raw/unique 1.44-1.65x, cat5),
                    # so the H3c "<1/3 of strong rows" trigger
                    # compared a point count against an inflated
                    # row count.
                    _n_strong = len({(round(float(_r[0]), 6),
                                      round(float(_r[1]), 6))
                                     for _r in _strong_rows})
                if enc_map is not None and len(_pts_p) >= 3:
                    # [Commit 3] decouple provisional support from
                    # the motion-defined fg split: cat1 t15's
                    # split labels only the moving head/front paw
                    # fg (the still body tracks ride the dominant
                    # background motion), so an fg-only selection
                    # seeds a head-sized pop (mask_frac 0.067,
                    # capture 0.33) while the enclosure-strong
                    # body tracks go unseeded.  When the fg
                    # selection is a small minority (<1/3) of ALL
                    # enclosure-strong rows, union the ranked
                    # all-rows set in -- still the STRICT >0.5
                    # enclosure bar, still top-150 ranked, and
                    # the runner's seed filter + cold-start
                    # flood gate downstream re-judge every point
                    # (the measured 79% flood was the UNRANKED
                    # all-rows dump, which stays rejected).  A
                    # sufficient fg selection (>=1/3 of strong
                    # rows) is unchanged (legacy pins).
                    if len(_ranked_all) >= 3 \
                            and len(_pts_p) * 3 < _n_strong:
                        # [Commit A] deduplicate the union (fg rows are a
                        # subset of the all-rows ranking; duplicates
                        # inflated seed clusters downstream).
                        _comb = np.vstack([_pts_p, _ranked_all])
                        _seen = set()
                        _keep = []
                        for _ri, _row in enumerate(_comb):
                            _key = (round(float(_row[0]), 6),
                                    round(float(_row[1]), 6))
                            if _key not in _seen:
                                _seen.add(_key)
                                _keep.append(_ri)
                        _pts_p = _comb[np.asarray(_keep, int)]
                if len(_pts_p) < 3 and enc_map is not None:
                    # [Phase 3.2(c)] starve rescue: the fg identity
                    # can be empty while tracks exist (split
                    # abstained / no fg-matched overlap -- cat3
                    # t100 fg_empty with 48 matched places).
                    # Rank ALL finite rows by the same STRICT
                    # enclosure bar; seed filter + cold-start gate
                    # downstream re-check everything.  Only
                    # replaces a <3 fg selection (legacy fg path
                    # untouched when it yields >= 3).
                    if len(_ranked_all) > len(_pts_p):
                        _pts_p = _ranked_all
                if len(_pts_p) < 3:
                    # last resort: legacy motion set (enclosure
                    # alternatives starved; the seed filter still
                    # judges enclosure on its own).
                    _pts_p = _motion_pts
                if len(_pts_p):
                    # [I4] order-preserving dedup of the returned
                    # set: duplicated track rows otherwise survive
                    # as duplicate seed points (cat3 t15: 51 kept,
                    # 21 unique), inflating downstream cluster
                    # sizes in the cold-start dominance test
                    # without adding seed geometry.
                    _seen = set()
                    _keep = []
                    for _ri, _row in enumerate(_pts_p):
                        _key = (round(float(_row[0]), 6),
                                round(float(_row[1]), 6))
                        if _key not in _seen:
                            _seen.add(_key)
                            _keep.append(_ri)
                    _pts_p = _pts_p[np.asarray(_keep, int)]
                    _inb = ((_pts_p[:, 0] >= 0)
                            & (_pts_p[:, 0] < w)
                            & (_pts_p[:, 1] >= 0)
                            & (_pts_p[:, 1] < h))
                    _pts_p = _pts_p[_inb]
                if len(_pts_p) >= 3:
                    return _pts_p
    except Exception:
        return None
```
