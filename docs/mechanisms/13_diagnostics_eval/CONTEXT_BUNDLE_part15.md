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

### `orchestrator/runner.py:199-259` — def `build_tracked_map`

```python
def build_tracked_map(prev_graph: Any, image: np.ndarray,
                      positions: Mapping[Any, Sequence[float]], *,
                      view_id: str, object_id: str,
                      descriptor_version: str = "v1",  # [Part 3] was "v2"
                      prev_geoms: Optional[Mapping[str, Any]] = None,
                      region: Optional[Sequence[float]] = None,
                      support_radius: Optional[float] = None,
                      live_ids: Any = None,
                      interior_map: Optional[np.ndarray] = None,
                      ego_sim: Any = None,
                      prev_pm: Any = None,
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
    #: [Commit D/F17+F24] tracked-lane temporal inputs from the
    #: previous map: per-place frame prior (nearest-anchor blend in
    #: build_place_map) + border-gate hysteresis verdict.
    _frame_prior = None
    _prev_uniform = None
    if prev_pm is not None:
        try:
            _pplaces = list(getattr(prev_pm, "places", ()) or ())
            if _pplaces:
                _frame_prior = (
                    np.asarray([p.anchor for p in _pplaces], dtype=np.float64),
                    np.asarray([p.frame_angle for p in _pplaces], dtype=np.float64))
            _prev_uniform = bool(getattr(prev_pm, "border_uniform", False))
        except Exception:
            _frame_prior = None
            _prev_uniform = None
    try:
        #: [Part 3] fg_mask/gate_candidates_by_fg_mask were v2-only
        #: placemap params, deleted with v2; candidate isolation is
        #: now the tracked graph's job (tracked_view_input keep_ids).
        pm = build_place_map(
            "unused", view_id=view_id, object_id=object_id,
            descriptor_version=descriptor_version,
            view_input=view_input,
            region=region, support_radius=support_radius,
            interior_map=interior_map,
            prev_uniform_border=_prev_uniform,
            frame_prior=_frame_prior)
    except ValueError:
        return None, (dict(prev_geoms) if prev_geoms else None), False
    if _geoms_reusable(prev_geoms, pm):
        return pm, dict(prev_geoms), True
    #: [Part 4] typed STRUCTURE / additive-first / local colour step
    #: are the sole path in continuity (opt-in params deleted).
    geoms = build_channel_geometries(pm, "unused",
                                     view_fields=view_input.fields)
    return pm, geoms, False
```

### `similarity_scoring/calibration.py:251-382` — def `fit_evidence`

```python
def fit_evidence(values: Sequence[float], labels: Sequence[bool],
                 objs_a: Sequence[str], objs_b: Sequence[str],
                 channel: str, relation: str, *,
                 alpha: Optional[float] = None,
                 shrink: Optional[float] = None,
                 max_abs_llr: Optional[float] = None,
                 root: Optional[Path] = None) -> LLRCurve:
    """Fit one monotone LLR curve on fit32 values (P0-1 + P0-2).

    CURVE-LEVEL zero-signal guard: no positive pairs, no negative pairs,
    or < MIN_SUPPORT distinct objects overall -> exact neutral curve.
    Otherwise quantile bins; EVERY bin (including pure tails) gets a
    Jeffreys-smoothed log-odds; knots shrink by the bin's total distinct
    objects and PAVA is weighted by pair counts (n_same + n_cross).
    ``support`` = min(per-class distinct objects), audit-only.

    [Build K / L2-fix; Part 4] smoothing is the SOLE path: ``alpha``
    pseudo-count replacing ALPHA, ``shrink`` replacing SHRINK,
    ``max_abs_llr`` hard bound on |LLR| (applied after PAVA; clipping
    preserves monotonicity), and one monotone-preserving 3-tap
    ([0.25, 0.5, 0.25]) smoothing pass over the PAVA knots so a
    pure-tail jump ramps over neighbouring bins instead of stepping
    at a single knot.  (The ``smooth_knots`` opt-in is deleted.)
    """
    vals = np.asarray(values, dtype=np.float64)
    labs = np.asarray(labels, dtype=bool)
    #: [Audit] drop non-finite evidence rows (aligned across vals /
    #: labs / objs_a / objs_b) BEFORE the empty/single-class guard and
    #: the length assert, so a NaN/inf pair can neither poison the
    #: quantile bins nor masquerade as a class by itself.
    _keep = np.isfinite(vals)
    if not _keep.all():
        vals = vals[_keep]
        labs = labs[_keep]
        objs_a = [o for o, _k in zip(objs_a, _keep) if _k]
        objs_b = [o for o, _k in zip(objs_b, _keep) if _k]
    if vals.size == 0 or not np.any(labs) or not np.any(~labs):
        return LLRCurve.neutral(channel, relation)
    assert len(objs_a) == len(objs_b) == vals.size
    #: [P0-1 curve-level] too few distinct objects overall -> no evidence
    if len(set(objs_a) | set(objs_b)) < MIN_SUPPORT:
        return LLRCurve.neutral(channel, relation)

    #: quantile edges on the pooled fit values (deduped, rounded -- M15);
    #: [Part 2A1] FIT_NBINS levels warped toward 1 for tail resolution
    _u = np.linspace(0.0, 1.0, FIT_NBINS + 1)
    _levels = 1.0 - (1.0 - _u) ** 1.5
    q = np.quantile(vals, _levels)
    edges = np.unique(np.round(q, 10))
    if edges.size < 3:
        return LLRCurve.neutral(channel, relation)
    k = edges.size - 1

    n_same = np.zeros(k, dtype=np.int64)
    n_cross = np.zeros(k, dtype=np.int64)
    sup = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    for b in range(k):
        lo, hi = float(edges[b]), float(edges[b + 1])
        #: outer bins are open-ended so M15's edge rounding can never drop
        #: the min/max value out of every bin (counts must sum to n)
        if k == 1:
            mask = np.ones(vals.size, dtype=bool)
        elif b == 0:
            mask = vals < hi
        elif b == k - 1:
            mask = vals >= lo
        else:
            mask = (vals >= lo) & (vals < hi)
        s_idx = np.flatnonzero(mask & labs)
        c_idx = np.flatnonzero(mask & ~labs)
        n_same[b] = s_idx.size
        n_cross[b] = c_idx.size
        #: [P0-1 audit] distinct objects per class (both endpoints count)
        s_objs = {objs_a[i] for i in s_idx} | {objs_b[i] for i in s_idx}
        c_objs = {objs_a[i] for i in c_idx} | {objs_b[i] for i in c_idx}
        sup[b] = min(len(s_objs), len(c_objs))
        #: [P0-2] TOTAL distinct objects in the bin -- the shrink weight
        tot[b] = len(s_objs | c_objs)

    a_s = ALPHA if alpha is None else float(alpha)
    s_k = SHRINK if shrink is None else float(shrink)
    if not (math.isfinite(a_s) and a_s > 0.0):
        raise ValueError("alpha must be finite > 0, got %r" % (alpha,))
    if not (math.isfinite(s_k) and s_k >= 0.0):
        raise ValueError("shrink must be finite >= 0, got %r" % (shrink,))
    cap = None
    if max_abs_llr is not None:
        cap = float(max_abs_llr)
        if not (math.isfinite(cap) and cap >= 0.0):
            raise ValueError("max_abs_llr must be finite >= 0, got %r"
                             % (max_abs_llr,))
    n_s = int(n_same.sum())
    n_c = int(n_cross.sum())
    raw = np.zeros(k, dtype=np.float64)
    w = np.zeros(k, dtype=np.float64)
    for b in range(k):
        #: [bugfix] Jeffreys-smoothed log-odds for EVERY bin, pure tails
        #: included (the old `continue` wiped exactly the most
        #: discriminative bins and their evidence)
        raw[b] = (math.log((n_same[b] + a_s) / (n_s + a_s * k))
                  - math.log((n_cross[b] + a_s) / (n_c + a_s * k)))
        #: PAVA weight = pair counts: empty/sparse knots never distort
        #: well-supported neighbours
        w[b] = float(n_same[b] + n_cross[b])
    #: [P0-2] shrink by TOTAL bin distinct objects BEFORE the isotonic fit
    #: (so PAVA's output stays non-decreasing; min(same,cross) here would
    #: zero every pure-tail bin -- the Phase-B floor bug)
    shrunk = [raw[b] * (tot[b] / (tot[b] + s_k)) for b in range(k)]
    llr_list = _pava_non_decreasing(shrunk, w)
    if len(llr_list) >= 3:  # [Part 4] knot smoothing sole path
        #: [Build K] 3-tap smoothing of a non-decreasing sequence stays
        #: non-decreasing (each output difference is a non-negative
        #: combination of input differences) while spreading a tail
        #: jump over the neighbouring knots.
        sm = list(llr_list)
        sm[0] = 0.75 * llr_list[0] + 0.25 * llr_list[1]
        sm[-1] = 0.25 * llr_list[-2] + 0.75 * llr_list[-1]
        for i in range(1, len(llr_list) - 1):
            sm[i] = (0.25 * llr_list[i - 1] + 0.5 * llr_list[i]
                     + 0.25 * llr_list[i + 1])
        llr_list = sm
    if cap is not None:
        llr_list = [min(cap, max(-cap, float(x))) for x in llr_list]
    llr = tuple(float(x) for x in llr_list)
    return LLRCurve(channel=channel, relation=relation,
                    edges=tuple(float(x) for x in edges),
                    llr=llr,
                    support=tuple(int(x) for x in sup),
                    n_same=tuple(int(x) for x in n_same),
                    n_cross=tuple(int(x) for x in n_cross),
                    chance=0.0)
```

### `similarity_scoring/correspondence.py:44-45` — class `NoCorrespondence`

```python
class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""
```

### `similarity_scoring/correspondence.py:74-844` — def `match_pair`

```python
def match_pair(pm_a: PlaceMap, pm_b: PlaceMap, *,
               geoms_a: Optional[Dict[str, ChannelGeometry]] = None,
               geoms_b: Optional[Dict[str, ChannelGeometry]] = None,
               selection: str = "blended",
               coverage_mode: str = "multiply",
               vote_mode: str = "per_channel",
               edge_weight_mode: str = "coupled",
               refine_mode: str = "robust",
               kind_mode: str = "strict",
               assign_mode: str = "hungarian",
               c_out: Optional[float] = 0.5,
               llr_profile=None,
               vsim: Optional[VS.VariableSimilarity] = None,
               vsim_mode: Optional[str] = None,
               diagnostics: bool = False,
               region: Optional[Sequence[float]] = None,
               region_a: Optional[Sequence[float]] = None,
               region_b: Optional[Sequence[float]] = None,
               kernel_mode: str = KERNEL_MODE,
               temperature_override: Optional[Dict[str, float]] = None,
               sharpening: float = 1.0,
               gate_frac: Optional[float] = None,
               use_struct_floor: bool = False,
               rel_pool: str = "mean",
               rel_use_warp: bool = True,
               rel_max_pairs: Optional[int] = None,
               count_missing_edges: bool = False,
               rel_holdout: bool = False,
               channel_fuse_mode: str = "linear",
               local_consistency: bool = True,
               repetition_weighting: bool = True,
               query_weighting: bool = False,
               query_self: Optional[QW.QuerySelfWeights] = None,
               motif_model: Optional[Any] = None,
               motif_weight: float = 0.25,
               motif_max_edges: int = 8,
               active_channels: Optional[Sequence[str]] = None,
               proposal_pool: str = "trimmed",
               orbit_views: Optional[Sequence[Any]] = None,
               pose_known_views: Optional[Sequence[Any]] = None,
               pose_band_width_extent_frac: float = 0.05,
               unified_fusion: bool = False,
               unified_coverage: bool = False,
               model_channel_weights=None,
               condition_confidence=None,
               coverage_llr_weight: float = 1.0,
               kp_meta_a=None
               ) -> Dict[str, Any]:
    """The one shared correspondence for (pm_a -> pm_b).

    [Build A3] default assignment is one-to-one Hungarian with dustbin
    ``c_out=0.5`` (abstains on occluded/infeasible Places).  ``selection":
    * ``selection="blended"`` -- non-negative cost = distance +
      FEAT_LAMBDA * (1 - readout feature) + topology mismatch; ``"geom_first"``
      -- geometry+typed edges decide the pair, readout is a tiny tie-break.
    ``active_channels`` limits score fusion AND proposal generation:
    pose-Hough votes and the refinement feature matrix are computed
    over the included channels only [1C.2]. Proper subsets disable
    cross-channel motif scoring.
    ``proposal_pool`` selects the proposal-vote matrix: ``"trimmed"``
    (build-F default; drops the single weakest channel per pair so one
    collapsed channel cannot veto proposals), ``"linear"`` (plain channel
    mean), or ``"joint"`` (legacy geometric mean, kept only for A/B).
    ``region=(cx, cy, extent)`` (fovea disk) restricts matching itself
    to in-region Places on both sides [Build O] (index masks into
    _refine; places/geoms are never sliced so ids stay aligned);
    ``region=None`` (default) keeps every Place a candidate.
    [Build P] ``region_a`` / ``region_b`` override the legacy
    both-sides ``region`` per side (a side's effective region is its
    ``region_*`` if given, else ``region``); pass ``region_a=region,
    region_b=None`` semantics via ``region=None, region_a=region``
    when the region lives in map A's frame only (pipeline).

    [Build H] ``pose_known_views=(view_a, view_b)`` (elev-azim specs) is an
    explicit ORACLE upper-bound diagnostic: candidate pairs are restricted
    upstream via ``bundle3d.filter_candidates`` (epipolar bands) before
    proposals/pose/assignment.  It is never part of the camera-free
    headline metric; invalid angles raise ``ValueError``.
    [Build M] each entry may instead be a ``camera_adapter.CameraPose``
    or raw 3x3 SO(3) matrix (arbitrary calibrated cameras, opaque
    string view IDs); the ``pairs ⊆ allowed`` hard gate is identical.

    [Build F] ``channel_fuse_mode="linear"`` and ``use_struct_floor=False"
    are the defaults: no Tukey outlier discard and no STRUCTURE hard veto.

    [P0-6] ablation knobs:
    * ``assign_mode`` may be set to ``"union_best"`` or ``"local"``.
    * ``coverage_mode="multiply"`` -- coverage multiplies every channel
      score (shipped).  ``"separate"`` -- coverage is reported only, never
      multiplied into the similarity.

    [M70 Pack 1] additive knobs (defaults preserve baseline):
    * ``use_struct_floor`` -- the STRUCT_FLOOR pose-collapse damp (default
      False; True opts back into the old hard veto ablation).
    * ``rel_pool`` -- pooling of ``_relational_term`` over pair-of-pairs:
      "mean" (shipped) | "trimmed" (10% each tail) | "median".
    * ``rel_use_warp`` -- True warps the A inter-place vector by the fitted
      rotation R (shipped); False compares in the identity frame.
    * ``rel_max_pairs`` -- None (shipped default) uses the FULL pair set;
      an int opts back into the explicit linspace cap.

    ``scores["conf"]`` is geometry-only **conditional on the correspondence
    selected by this match**: its metrics/weights do not use readout values,
    but changing readouts may change the selected pairs and hence the
    conditional statistic. It is not a marginal geometry-only re-match.
    """
    if selection not in ("blended", "geom_first"):
        raise ValueError("unknown selection %r" % (selection,))
    if coverage_mode not in ("multiply", "separate"):
        raise ValueError("unknown coverage_mode %r" % (coverage_mode,))
    if vote_mode not in ("joint", "per_channel"):
        raise ValueError("unknown vote_mode %r" % (vote_mode,))
    if edge_weight_mode not in ("coupled", "geometry_only"):
        raise ValueError("unknown edge_weight_mode %r" % (edge_weight_mode,))
    if refine_mode not in ("robust", "ls"):
        raise ValueError("unknown refine_mode %r" % (refine_mode,))
    if kind_mode not in ("strict", "soft"):
        raise ValueError("unknown kind_mode %r" % (kind_mode,))
    if assign_mode not in ("union_best", "local", "hungarian"):
        raise ValueError("unknown assign_mode %r" % (assign_mode,))
    #: [Build F2] calibrated PAVA hooks: a supplied dustbin LLR curve
    #: replaces the uncalibrated 0.5/0.25/0.25 cost against c_out=0.
    coverage_llr, dustbin_llr = _resolve_llr_profile(llr_profile)
    #: [Build J / L4] unified fusion consumes the profile's per-channel
    #: curves + combo weights; fail loud without them (no silent legacy
    #: fallback that would mask a misconfigured caller).
    _ch_curves, _combo_w = None, None
    if unified_fusion:
        _prof = llr_profile
        if isinstance(_prof, CAL.CalibratedLLRProfile):
            _ch_curves, _combo_w = _prof.channels, _prof.combo_weights
        elif isinstance(_prof, Mapping):
            _ch_curves = _prof.get("channels")
            _combo_w = _prof.get("combo_weights")
        elif _prof is not None:
            _ch_curves = getattr(_prof, "channels", None)
            _combo_w = getattr(_prof, "combo_weights", None)
        if not _ch_curves:
            raise ValueError(
                "unified_fusion requires an LLR profile with per-channel "
                "curves")
    if c_out is None:
        c_out = 0.5
    c_out = float(c_out)
    if not math.isfinite(c_out):
        raise ValueError("c_out must be finite")
    #: [Build F2] calibrated dustbin profile ALWAYS uses c_out = 0 (the
    #: LLR zero-crossing); a caller cannot silently keep the uncalibrated
    #: 0.5 threshold or another value.
    if dustbin_llr is not None:
        c_out = 0.0
    elif c_out <= 0.0:
        raise ValueError("c_out must be finite and > 0")
    if channel_fuse_mode not in ("tukey", "linear"):
        raise ValueError("unknown channel_fuse_mode %r" % (channel_fuse_mode,))
    if not (math.isfinite(float(coverage_llr_weight))
            and float(coverage_llr_weight) >= 0.0):
        raise ValueError("coverage_llr_weight must be finite and >= 0")
    if proposal_pool not in ("joint", "trimmed", "linear"):
        raise ValueError("unknown proposal_pool %r" % (proposal_pool,))
    # [Part 4] Build-G bounded local_warp DELETED (unused by the
    # runner; the legacy local_consistency residual field in _refine
    # -- sigma=2R, elementwise clip -- is the sole local warp).
    if orbit_views is not None and len(tuple(orbit_views)) != 2:
        raise ValueError("orbit_views must be a (view_a, view_b) pair")
    #: [Build H] pose-known candidate restriction (ORACLE diagnostic only,
    #: default OFF): known camera angles (elev-azim view specs) restrict
    #: the correspondence candidate set via bundle3d.filter_candidates
    #: BEFORE any proposal/pose step.  Invalid angles fail loudly here --
    #: an explicit opt-in must never silently degrade to unfiltered.
    _pose_known_diag: Optional[Dict[str, Any]] = None
    if pose_known_views is not None:
        _pk = tuple(pose_known_views)
        if len(_pk) != 2:
            raise ValueError("pose_known_views must be a (view_a, view_b) pair")
        _pw = float(pose_band_width_extent_frac)
        if not (math.isfinite(_pw) and _pw >= 0.0):
            raise ValueError("pose_band_width_extent_frac must be finite >= 0")
        import geometry_3d.bundle3d as _B3D
        #: [Build M] validate via the resolver: elev-azim tags take the
        #: verbatim legacy path; CameraPose / raw SO(3) matrices are
        #: accepted directly (opaque IDs only via CameraPose).
        _B3D._resolve_camera(_pk[0]); _B3D._resolve_camera(_pk[1])
    #: [Build B1] vsim=None stays backward-compatible (fixed kernel); a
    #: supplied fitted profile uses its own active mode unless the caller
    #: explicitly overrides vsim_mode.
    if vsim_mode is None:
        vsim_mode = vsim.mode if vsim is not None else "fixed"
    if vsim_mode not in VS.VSIM_MODES:
        raise ValueError("unknown vsim_mode %r" % (vsim_mode,))
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if not (math.isfinite(float(sharpening)) and float(sharpening) > 0.0):
        raise ValueError("sharpening must be finite and > 0")
    if gate_frac is not None and not (math.isfinite(float(gate_frac))
                                      and float(gate_frac) > 0.0):
        raise ValueError("gate_frac must be finite and > 0")
    if rel_pool not in REL_POOLS:
        raise ValueError("unknown rel_pool %r" % (rel_pool,))
    if rel_max_pairs is not None and int(rel_max_pairs) < 2:
        raise ValueError("rel_max_pairs must be >= 2 or None, got %r"
                         % (rel_max_pairs,))
    if temperature_override is not None:
        bad = [ch for ch, t in temperature_override.items()
               if ch not in CHANNELS or not (math.isfinite(float(t)) and float(t) > 0.0)]
        if bad:
            raise ValueError("invalid temperature override: %r" % (bad,))
    descriptor_version = CT.descriptor_version_of_readouts(pm_a.readouts)
    if CT.descriptor_version_of_readouts(pm_b.readouts) != descriptor_version:
        raise ValueError("descriptor version mismatch between views")
    version_temps = CT.readout_temperature_for(descriptor_version)
    temps = {ch: float((temperature_override or {}).get(
        ch, version_temps[ch])) for ch in CHANNELS}
    t0 = time.perf_counter()
    za = {ch: _normed(pm_a.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    zb = {ch: _normed(pm_b.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    #: [Build O] `region` (fovea disk) restricts MATCHING to in-region
    #: places on both sides via index masks threaded into _refine
    #: (pm places/geoms are never sliced, so place_ids and geoms keys
    #: stay aligned with the full anchor arrays).  It previously only
    #: moved _global_scale's percentiles.
    #: [Build P] per-side region resolution (see docstring).
    _reg_a = region_a if region_a is not None else region
    _reg_b = region_b if region_b is not None else region
    keep_a = _in_region(pa_xy, _reg_a) if _reg_a is not None else None
    keep_b = _in_region(pb_xy, _reg_b) if _reg_b is not None else None
    #: [Build O, clarified Build P] degenerate-region fallback: a
    #: side keeping fewer than 4 places cannot determine any
    #: correspondence family (4 is the codebase's pose/
    #: correspondence floor), so that side is non-restrictive
    #: instead of collapsing matching to NoCorrespondence.  Still
    #: triggers on the B3 fixture (2/6 kept: its 32x32 salience
    #: image is scale-mismatched to the synthetic placemap); after
    #: Build P's per-side scoping it no longer triggers on the
    #: wiring-smoke fixture (candidate side unrestricted).
    if keep_a is not None and int(keep_a.sum()) < 4:
        keep_a = np.ones(len(pa_xy), dtype=bool)
    if keep_b is not None and int(keep_b.sum()) < 4:
        keep_b = np.ones(len(pb_xy), dtype=bool)
    ca = (np.median(pa_xy[keep_a], axis=0) if (keep_a is not None
          and keep_a.any()) else np.median(pa_xy, axis=0))
    cb = (np.median(pb_xy[keep_b], axis=0) if (keep_b is not None
          and keep_b.any()) else np.median(pb_xy, axis=0))
    rs_a = np.asarray([p.r_norm for p in pm_a.places])
    rs_b = np.asarray([p.r_norm for p in pm_b.places])
    fam_a = [p.landmark for p in pm_a.places]
    fam_b = [p.landmark for p in pm_b.places]
    n_a, n_b = len(pm_a.places), len(pm_b.places)
    sx, sy = _global_scale(pm_a, pm_b, region_a=_reg_a, region_b=_reg_b)
    if vsim is not None and vsim_mode != "fixed" and vsim.mode != vsim_mode:
        #: [P0 fix] the EXPLICIT vsim_mode wins over the mode stored in the
        #: profile.  Without this, a learned_static profile passed with
        #: vsim_mode="structure_modulated" left params.mode="learned_static",
        #: so _dim_scale / modulation_scale silently returned 1.0 while
        #: scores reported modulated=True (silent no-op).
        from dataclasses import replace as _dc_replace
        vsim = _dc_replace(vsim, mode=vsim_mode)
    #: [Build O] the vsim=None default takes the INPUTS' descriptor
    #: version -- v1-dim params on v2 readouts silently mis-scored.
    P0 = VS.default_params(descriptor_version) \
        if vsim_mode == "fixed" else (
            vsim if vsim is not None
            else VS.default_params(descriptor_version))
    #: [Build B2] within-view repetition weights (fit-free, query/own view
    #: only), optional query-only weights, and optional fitted motif model.
    rep_a = (QW.repetition_weights_by_channel(pm_a)
             if repetition_weighting else None)
    rep_b = (QW.repetition_weights_by_channel(pm_b)
             if repetition_weighting else None)
    qw_self = (query_self if query_self is not None else
               QW.query_self_weights(pm_a, geoms_a)) if (query_weighting or query_self is not None) else None
    query_motifs, cand_motifs = (), ()
    # [1C.2] This is a scoring ablation: score fusion AND proposal
    # generation (pose-Hough votes + refinement feature matrix) are
    # restricted to `included`; the shared correspondence machinery
    # (families, refinement, assignment) is reused, not duplicated.
    included = tuple(CHANNELS if active_channels is None else active_channels)
    if not included or len(set(included)) != len(included) or set(included) - set(CHANNELS):
        raise ValueError("active_channels must be a nonempty subset of CHANNELS")
    if set(included) != set(CHANNELS):
        motif_model = None
    if motif_model is not None and geoms_a is not None and geoms_b is not None:
        import similarity_scoring.motifs as MOT
        query_motifs = MOT.extract_motifs(pm_a, geoms_a,
                                          max_edges_per_center=motif_max_edges)
        cand_motifs = MOT.extract_motifs(pm_b, geoms_b,
                                         max_edges_per_center=motif_max_edges)

    # --- combined separable similarity (cached pairwise) --------------------
    def comb(i: int, j: int) -> float:
        """GEOMETRIC mean of temperature-scaled channel agreements.

        [root-cause fix] The arithmetic mean let three saturated generic
        channels (BOUNDARY/COLOUR on smooth green objects) drown a STRUCTURE
        collapse, flattening the proposal weights so the pose Hough had no
        signal and a noise/antipodal cell won.  exp(-mean_c(d_c / T_c))
        penalises any-channel disagreement, restoring true-pair dominance in
        the vote.

        [M13] WHY GEOMETRIC HERE BUT ARITHMETIC ELSEWHERE -- the means are
        not mixed casually, they serve different roles:
        * ``comb`` weights a PROPOSAL in a Hough vote: one collapsed
          channel must veto the cell, i.e. a soft-min (geometric mean of
          exp(-d) == exp(-mean d)); averaging would let three saturated
          channels outvote the collapse (the root-cause fix above).
        * ``_score``'s node blend and ``by_channel`` REPORT a match
          quality: channels are complementary evidence there, so the
          unbiased arithmetic mean of per-channel agreements is the
          honest average (coverage/typed terms then modulate it).
        * ``view_evidence`` averages per-channel CALIBRATED LLRs: under the
          working independence approximation, mean of log-likelihood
          ratios == sum/k, i.e. arithmetic in log space is the product of
          likelihood ratios with a k-scaled exponent -- the standard,
          transparent pooling of evidence.
        * ``_place_feature`` averages per-dim z-differences: a plain
          feature mean, no probabilistic claim.
        No other averaging rule is introduced anywhere in Phase A."""
        return float(prop_mat[int(i), int(j)])

    #: [v2.3 Block D / v2.3.1] full vectorized A x B channel-agreement
    #: matrices, feature matrix and proposal-vote matrix, computed once per
    #: pair and shared by every pose-family assignment refinement.
    #: [Part 3] v2 COLOUR abstention masks deleted with v2: v1 has no
    #: abstention flag, so _agreement_matrices always sees None
    #: (all-False semantics) for the only remaining descriptor version.
    col_abst_a = col_abst_b = None
    _allowed = None  #: [Build I] hard gate handed to _refine (pose-known)
    channel_mats, feat_mat, comb_mat = _agreement_matrices(
        za, zb, kernel_mode, temperatures=temps,
        col_abst_a=col_abst_a, col_abst_b=col_abst_b)
    if pose_known_views is not None:
        #: [Build H] restrict candidates UPSTREAM: every agreement matrix
        #: (per-channel, combined, feature) is zeroed outside the epipolar
        #: bands, so proposals, Hough votes, pose fits and assignment costs
        #: all see only pose-feasible pairs.  NaN abstention semantics
        #: INSIDE the bands are preserved (np.where keeps them).
        _allowed_map = _B3D.filter_candidates(
            pm_a, pm_b, _pk[0], _pk[1],
            width_extent_frac=_pw) if _pw > 0 else _B3D.filter_candidates(
            pm_a, pm_b, _pk[0], _pk[1])
        _idx_b = {p.place_id: j for j, p in enumerate(pm_b.places)}
        _allowed = np.zeros((len(pm_a.places), len(pm_b.places)), dtype=bool)
        for _i, _p in enumerate(pm_a.places):
            for _qid in _allowed_map.get(_p.place_id, ()):
                _j = _idx_b.get(_qid)
                if _j is not None:
                    _allowed[_i, _j] = True
        channel_mats = np.where(_allowed[None, :, :], channel_mats, 0.0)
        comb_mat = np.where(_allowed, comb_mat, 0.0)
        #: [Build I] NaN (not 0.0) outside the bands: _refine treats only
        #: non-finite feat as abstention; a finite 0.0 scored
        #: pair_q = 0.5*(1-dj) and could beat the dustbin (Step 0 leak).
        feat_mat = np.where(_allowed, feat_mat, np.nan)
        _n_tot = int(_allowed.size)
        _n_all = int(_allowed.sum())
        #: [Build M] JSON-safe view labels: opaque view_id strings for
        #: CameraPose inputs (never a dataclass repr), str() for tags.
        _pose_known_diag = dict(
            view_a=_B3D._view_label(_pk[0]), view_b=_B3D._view_label(_pk[1]),
            width_extent_frac=float(_pw),
            n_allowed_pairs=_n_all, n_total_pairs=_n_tot,
            allowed_frac=(float(_n_all / _n_tot) if _n_tot else 0.0),
            mean_candidates_per_query=(
                float(_n_all / len(pm_a.places)) if len(pm_a.places) else 0.0))
    if set(included) != set(CHANNELS):
        #: [1C.2 ablation honesty] a strict ``active_channels`` subset
        #: gates PROPOSAL generation too, not only final score fusion:
        #: inactive channels may not vote in the pose Hough
        #: (prop_mat) nor steer refinement through the feature matrix
        #: (feat_mat).  The full-channel default path below is
        #: untouched (bit-identical).
        _idx = [CHANNELS.index(c) for c in included]
        _sub = channel_mats[_idx]
        _fin = np.isfinite(_sub)
        _cnt = _fin.sum(axis=0)
        _sub_comb = np.where(
            _cnt > 0,
            np.exp(np.where(_fin, np.log(np.maximum(_sub, 1e-6)), 0.0
                            ).sum(axis=0) / np.maximum(_cnt, 1)),
            0.0)
        if _allowed is not None:
            _sub_comb = np.where(_allowed, _sub_comb, 0.0)
        if len(_idx) == 1:
            #: "trimmed" would drop the only channel and zero every
            #: proposal; a single included channel votes as itself.
            prop_mat = np.where(_fin[0], _sub[0], 0.0)
        else:
            prop_mat = _proposal_matrix(_sub, _sub_comb, proposal_pool)
        _sub_feat = np.where(
            _cnt > 0,
            np.where(_fin, _sub, 0.0).sum(axis=0) / np.maximum(_cnt, 1),
            0.0)
        #: preserve NaN abstention semantics of the original feat_mat
        #: (pose-band exterior stays NaN, never a finite 0.0 that
        #: could beat the dustbin inside _refine).
        feat_mat = np.where(np.isfinite(feat_mat), _sub_feat, feat_mat)
    else:
        prop_mat = _proposal_matrix(channel_mats, comb_mat, proposal_pool)

    # --- sparse proposals ---------------------------------------------------
    fam_b_idx: Dict[str, List[int]] = {}
    for j, f in enumerate(fam_b):
        fam_b_idx.setdefault(f, []).append(j)

    def _stratified(ids: List[int], k: int) -> List[int]:
        """[root-cause fix] round-robin over a 4x4 grid of B's anchor bbox --
        the old `[:BRIDGE_SAMPLE]` took the first k in salience order, which
        clustered in one map region and starved proposals elsewhere."""
        if len(ids) <= k:
            return list(ids)
        xy = pb_xy[np.asarray(ids, dtype=int)]
        lo = pb_xy.min(axis=0)
        span = np.maximum(pb_xy.max(axis=0) - lo, 1e-6)
        g = np.clip(((xy - lo) / span * 4.0).astype(int), 0, 3)
        buckets: Dict[Tuple[int, int], List[int]] = {}
        for slot, j in enumerate(ids):
            buckets.setdefault((int(g[slot, 0]), int(g[slot, 1])),
                               []).append(int(j))
        out: List[int] = []
        while len(out) < k:
            grew = False
            for key in sorted(buckets):
                if buckets[key]:
                    out.append(buckets[key].pop(0))
                    grew = True
                    if len(out) >= k:
                        break
            if not grew:
                break
        return out

    #: [Build L / audit #17-note] "sample" bridges only TOP-UP small
    #: families: when a family already has >= BRIDGE_SAMPLE (=50)
    #: candidates the bridge sample is skipped for that row — bridges
    #: exist to give sparse families cross-family proposals, not to
    #: dilute well-populated ones.  (Verified: this guard is the
    #: existing `len(cands) < BRIDGE_SAMPLE` condition; unchanged.)
    bridges = _stratified(fam_b_idx.get("sample", []), BRIDGE_SAMPLE)
    prop: List[Tuple[float, int, int]] = []        # coarse, i, j
    for i in range(n_a):
        cands = list(fam_b_idx.get(fam_a[i], ()))
        if len(cands) < BRIDGE_SAMPLE:
            cands = cands + [j for j in bridges if j not in set(cands)]
        for j in cands:
            dr = abs(float(rs_a[i] - rs_b[j]))
            fam_bonus = 1.0 if fam_a[i] == fam_b[j] else 0.7
            coarse = fam_bonus * math.exp(-(dr / 0.25) ** 2) * comb(i, j)
            prop.append((coarse, i, j))
    prop.sort(key=lambda t: (-t[0], t[1], t[2]))
    #: [v2.3 Block F] keep the FULL proposal list for the per-channel vote
    #: diagnostic; the joint Hough vote still uses only the top COARSE_KEEP.
    all_prop = list(prop)
    prop = prop[:COARSE_KEEP]
    if not prop:                                                     # pragma: no cover
        raise NoCorrespondence("no proposals for %r -> %r" % (pm_a.view_id, pm_b.view_id))

    # --- vote pose families (rotation x translation, global aniso scale) ----
    #: [Audit] translation votes live in MAP-B coordinates (tx, ty are
    #: differences of B-frame positions), so the bin width uses map B's
    #: support radius (falling back to A's only when B's is degenerate),
    #: not A's -- with very different map scales the old A-scale bin
    #: smeared/shrank the B-frame translation vote.
    sr_b = (pm_b.support_radius if float(pm_b.support_radius) > 0.0
            else pm_a.support_radius)
    bin_t = max(TRANS_BIN_FRAC * sr_b, 1e-6)
    #: [root-cause fix] vote rotation from ANGLE-SIDE positions warped by the
    #: same model the affine uses (A_mat = R @ diag(sx, sy)): the old frame-
    #: angle difference th_b - th_a ignored the anisotropic scale, so true
    #: upright pairs spread across quadrants and smeared the 0-degree Hough
    #: peak below the noise floor.  Near-centroid levers (unstable angles)
    #: are skipped, mirroring the placemap r_norm guard.
    #: [Build A3] the old code overwrote the median ``cb`` with a mean at
    #: line ~348, mixing a median ca with a mean cb.  Use the median centre
    #: consistently for pose voting and the upright seed (robust to
    #: occluded/outlier Places); ``cb`` is never overwritten.
    va_s = (pa_xy - ca) * np.array([sx, sy])       # A offsets -> B aspect
    vb_o = pb_xy - cb
    ang_a = np.arctan2(va_s[:, 1], va_s[:, 0])
    ang_b = np.arctan2(vb_o[:, 1], vb_o[:, 0])
    #: [Audit] levers gate B-frame offsets by B's scale (vb_o), A-frame
    #: offsets by A's scale (va_s): a single A-scale lever wrongly
    #: rejected near-centroid B partners on a much larger B map.
    lever_min_a = 0.15 * pm_a.support_radius
    lever_min_b = 0.15 * sr_b
    #: [v2 / section 4.2] JOINT vote (shipped) or PER-CHANNEL vote:
    #: each typed channel casts its own Hough votes over its own readout
    #: agreement, and the per-channel vote maps both seed candidate pose
    #: families AND measure cross-channel vote agreement/conflict.  Every
    #: surviving family is still refined into ONE SharedAlignment.
    def _cell_of(i: int, j: int) -> Optional[Tuple[int, int, int]]:
        if (float(np.hypot(va_s[i, 0], va_s[i, 1])) < lever_min_a
                or float(np.hypot(vb_o[j, 0], vb_o[j, 1])) < lever_min_b):
            return None
        rot = _wrap(float(ang_b[j] - ang_a[i]))
        r_bin = int(rot / ROT_BIN) % 24
        A0 = _rot_scale(float(rot), sx, sy)
        pred = _warp(pa_xy[i:i + 1], A0, np.zeros(2), ca)[0]
        tx, ty = pb_xy[j] - pred
        tb = (int(math.floor(tx / bin_t)), int(math.floor(ty / bin_t)))
        return (r_bin, tb[0], tb[1])

    cells: Dict[Tuple[int, int, int], float] = {}
    cells_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    cells_all_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    for coarse, i, j in prop:
        key = _cell_of(i, j)
        if key is None:
            continue
        cells[key] = cells.get(key, 0.0) + coarse
        if vote_mode == "per_channel":
            #: [v2 fix] INDEPENDENT channel votes: weight by this channel's
            #: own fam/dr/agreement term ONLY -- never by the joint all-channel
            #: ``coarse``/``comb``, which pre-suppressed a channel that
            #: disagreed with the others before voting.
            base = ((1.0 if fam_a[i] == fam_b[j] else 0.7)
                    * math.exp(-(abs(float(rs_a[i] - rs_b[j])) / 0.25) ** 2))
            for ci, ch in enumerate(CHANNELS):
                ch_comb = float(channel_mats[ci, i, j])
                if not math.isfinite(ch_comb):
                    #: [Build F3b] abstained COLOUR pair: no COLOUR vote
                    continue
                cells_ch[ch][key] = (cells_ch[ch].get(key, 0.0)
                                     + base * ch_comb)
    if vote_mode == "per_channel":
        #: [v2.3 Block F] per-channel vote DIAGNOSTIC sees ALL proposals, not
        #: just the joint-filtered top COARSE_KEEP.
        for coarse, i, j in all_prop:
            key = _cell_of(i, j)
            if key is None:
                continue
            base = ((1.0 if fam_a[i] == fam_b[j] else 0.7)
                    * math.exp(-(abs(float(rs_a[i] - rs_b[j])) / 0.25) ** 2))
            for ci, ch in enumerate(CHANNELS):
                ch_comb = float(channel_mats[ci, i, j])
                if not math.isfinite(ch_comb):
                    #: [Build F3b] abstained COLOUR pair: no COLOUR vote
                    continue
                cells_all_ch[ch][key] = (cells_all_ch[ch].get(key, 0.0)
                                         + base * ch_comb)
    top_cells = sorted(cells.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_FAMILIES]
    #: [root-cause fix] ALWAYS evaluate an upright (rot ~ 0) hypothesis
    #: centred on the two centroids, so a split/low-vote 0-degree peak is
    #: never dropped in favour of an antipodal or noise cell.
    seed_key = (0, int(math.floor(cb[0] / bin_t)),
                int(math.floor(cb[1] / bin_t)))
    cand_cells = list(top_cells)
    if seed_key not in [key for key, _v in cand_cells]:
        cand_cells.append((seed_key, cells.get(seed_key, 0.0)))
    channel_top: Dict[str, Optional[Tuple[int, int, int]]] = {}
    if vote_mode == "per_channel":
        seen_keys = {k for k, _v in cand_cells}
        for ch in CHANNELS:
            ranked = sorted(cells_ch[ch].items(),
                            key=lambda kv: (-kv[1], kv[0]))[:2]
            #: diagnostic top comes from ALL proposals; family seeding still
            #: uses the joint-filtered cells_ch for backward behavior.
            ranked_all = sorted(cells_all_ch[ch].items(),
                                key=lambda kv: (-kv[1], kv[0]))
            channel_top[ch] = ranked_all[0][0] if ranked_all else None
            for key, val in ranked:
                if key not in seen_keys:
                    cand_cells.append((key, float(cells.get(key, val))))
                    seen_keys.add(key)

    #: [Part 3] the v2 all-abstained-COLOUR vote removal died with
    #: v2 (v1 COLOUR always votes).
    idx_a = _typed_indexes(geoms_a)
    idx_b = _typed_indexes(geoms_b)
    target_b = _typed_target_indexes(geoms_b)
    edge_cache: Dict[Any, float] = {}
    best: Dict[str, Any] = None
    families: List[Dict[str, Any]] = []
    best_key = None
    best_diag: Dict[str, float] = {}
    for (r_bin, bx, by), votes in cand_cells:
        rot = (r_bin + 0.5) * ROT_BIN
        A = _rot_scale(rot, sx, sy)
        t0v = np.array([(bx + 0.5) * bin_t, (by + 0.5) * bin_t])
        fam_diag: Dict[str, float] = {}
        pairs, A, t = _refine(pm_a, pm_b, A, t0v, ca, pb_xy,
                              geoms_a=geoms_a, geoms_b=geoms_b,
                              selection=selection, refine_mode=refine_mode,
                              kind_mode=kind_mode, kernel_mode=kernel_mode,
                              assign_mode=assign_mode, c_out=c_out,
                              dustbin_llr=dustbin_llr,
                              feature_mat=feat_mat,
                              allowed=_allowed,
                              keep_a=keep_a, keep_b=keep_b,
                              local_consistency=local_consistency,
                              idx_a=idx_a, idx_b=idx_b, target_b=target_b,
                              edge_cache=edge_cache, gate_frac=gate_frac,
                              diag_out=fam_diag,
                              kp_meta_a=kp_meta_a)
        if len(pairs) < 3:                                          # pragma: no cover
            families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                             "n": len(pairs), "combined": 0.0})
            continue
        if float(np.linalg.det(A)) <= 0.0:
            families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                             "n": len(pairs), "combined": 0.0})
            continue                        #: [audit 1C] mirror flip
        _pa = pa_xy[np.asarray([p[0] for p in pairs], dtype=int)]
        _pb = pb_xy[np.asarray([p[1] for p in pairs], dtype=int)]
        _res = np.linalg.norm(_warp(_pa, A, t, ca) - _pb, axis=1)
        _med_res = float(np.median(_res)) if len(_res) else float("inf")
        fam_r_geom = float(np.exp(-_med_res / max(float(pm_a.support_radius), 1e-9)))
        #: [Build D3] score motifs AFTER pairs form and require matched
        #: motif centers to agree with the shared correspondence.
        if motif_model is not None and query_motifs and cand_motifs:
            fam_pair_map = {pm_a.place_ids[i]: pm_b.place_ids[j]
                            for i, j in pairs}
            fam_motif_score = float(motif_model.match_score(
                query_motifs, cand_motifs, vsim=P0, pair_map=fam_pair_map))
        else:
            fam_motif_score = 0.0
        score = _score(pairs, za, zb, pm_a, pm_b, geoms_a, geoms_b, A,
                       coverage_mode=coverage_mode, r_geom=fam_r_geom,
                       edge_weight_mode=edge_weight_mode, kind_mode=kind_mode,
                       vsim=P0, vsim_mode=vsim_mode, diagnostics=diagnostics,
                       kernel_mode=kernel_mode, temperatures=temps,
                       sharpening=float(sharpening),
                       use_struct_floor=bool(use_struct_floor),
                       rel_pool=rel_pool,
                       rel_use_warp=bool(rel_use_warp),
                       rel_max_pairs=rel_max_pairs,
                       count_missing_edges=count_missing_edges,
                       rel_holdout=rel_holdout,
                       channel_fuse_mode=channel_fuse_mode,
                       idx_a=idx_a, idx_b=idx_b, target_b=target_b,
                       repetition_a=rep_a, repetition_b=rep_b,
                       repetition_weighting=bool(repetition_weighting),
                       query_self=qw_self, motif_score=fam_motif_score,
                       motif_weight=float(motif_weight), active_channels=included,
                       coverage_llr=coverage_llr,
                       unified_fusion=bool(unified_fusion),
                       unified_coverage=bool(unified_coverage),
                       channel_curves=_ch_curves, combo_weights=_combo_w,
                       model_prior=model_channel_weights,
                       condition_confidence=condition_confidence,
                       coverage_llr_weight=float(coverage_llr_weight))
        families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                         "n": len(pairs),
                         "combined": float(score["combined"])})
        if best is None or score["combined"] > best["score"]:
            best = {"pairs": pairs, "A": A, "t": t, "score": score["combined"],
                    "scores": score, "votes": float(votes), "rot": rot,
                    #: [Audit] report the r_geom _score ACTUALLY used for
                    #: topology modulation (the independent geometry-only
                    #: reliability when that pass ran; fam_r_geom only as
                    #: the no-geometry fallback it was passed in as), so
                    #: the exposed value is not a second, readout-coupled
                    #: number under the same name.  Pinned behaviour
                    #: (test_build_b1) is on _score's own r_geom.
                    "r_geom": float(score.get("r_geom", fam_r_geom)),
                    "family_key": (r_bin, bx, by)}
            best_key = (r_bin, bx, by)
            best_diag = dict(fam_diag)
    if best is None:                                                # pragma: no cover
        raise NoCorrespondence("no correspondence family survived for %r -> %r"
                         % (pm_a.view_id, pm_b.view_id))

    pairs = tuple(sorted((pm_a.place_ids[i], pm_b.place_ids[j])
                         for i, j in best["pairs"]))
    rot_final, sx_f, sy_f = _decompose(best["A"])
    tilt = math.degrees(math.acos(min(max(min(sx_f, sy_f) / max(sx_f, sy_f),
                                          0.0), 1.0)))
    if sy_f < sx_f:
        tilt = -tilt
    ts = best["t"]
    alignment = SharedAlignment(
        query_view=pm_a.view_id, stored_view=pm_b.view_id, pairs=pairs,
        rotation=rot_final % TWO_PI, scale_x=max(sx_f, 1e-3),
        scale_y=max(sy_f, 1e-3), translation=(float(ts[0]), float(ts[1])),
        tilt_deg=float(tilt), combined_score=float(best["score"]),
        channel_scores=tuple((ch, float(best["scores"]["by_channel"][ch]))
                             for ch in CHANNELS))
    #: [Build G] bounded-warp diagnostics + optional orbit depth.  Both
    #: are opt-in: legacy calls (no flags) see neither key.
    _extra_result: Dict[str, Any] = {}
    if _pose_known_diag is not None:
        #: [Build H] oracle-diagnostic provenance (pose-known arm only).
        _extra_result["pose_known"] = dict(_pose_known_diag)
    if orbit_views is not None:
        try:
            import motion_ego_rigidity.dorsal as _dorsal
            _lifted, _depths, _meta = _dorsal.orbit_depth(
                pm_a, pm_b, alignment, orbit_views[0], orbit_views[1])
            _obs = [bool(d.observable) for d in _depths]
            _extra_result["orbit_depth"] = {
                "observable_frac": (float(np.mean(_obs)) if _obs else 0.0),
                "n_observable": int(sum(_obs)),
                "n_places": int(len(_obs)),
                "depths": [d.to_dict() for d in _depths],
                "meta": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in _meta.items()},
            }
        except (ValueError, TypeError, KeyError, IndexError,
                AttributeError) as exc:  # graceful abstention, never fabricated z
            _extra_result["orbit_depth"] = {
                "observable_frac": 0.0, "n_observable": 0,
                "n_places": int(len(pm_a.places)),
                "depths": [], "reason": "abstain: %s" % (exc,),
            }
    return {
        **_extra_result,
        "alignment": alignment,
        "seconds": float(time.perf_counter() - t0),
        "n_matched": len(pairs),
        "assign_mode": assign_mode,
        "c_out": float(c_out),
        "local_consistency": bool(local_consistency),
        "assignment_efficiency": float(best_diag.get(
            "assignment_efficiency", 0.0)),
        "in_gate_frac": float(best_diag.get("in_gate_frac", 1.0)),
        #: [M70 Pack 1] raw affine exports of the winning family: the exact
        #: matrices ``_warp`` refined (``x_b = A (x_a - a_center) + t``),
        #: with ``a_center`` = median of map A's anchors -- no polar
        #: decomposition, so shear survives for post_affine_residual_report
        #: / ARAP decisions.  Additive: every pre-Pack-1 key is preserved.
        "a_matrix": np.asarray(best["A"], dtype=np.float64),
        "translation": (float(ts[0]), float(ts[1])),
        "a_center": (float(ca[0]), float(ca[1])),
        #: [M70 Pack 1] uniqueness margin of the winning assignment:
        #: per matched A place, best feature minus the second-best feature
        #: in the SAME A row (local vs union_best analysis).
        "uniqueness_margin_mean": float(best_diag.get(
            "uniqueness_margin_mean", 0.0)),
        "uniqueness_margin_min": float(best_diag.get(
            "uniqueness_margin_min", 0.0)),
        #: [Item 6] pre-warp global extent ratios: the aspect-mismatch
        #: feature for the GEOM LLR curve (sx != sy = foreshortening).
        "global_scale": (float(sx), float(sy)),
        #: [Build A3] explicit geometry reliability from alignment residual.
        "r_geom": float(best.get("r_geom", 0.0)),
        "family_votes": best["votes"],
        "topology": {ch: float(best["scores"]["topology"][ch])
                     for ch in CHANNELS},
        #: [audit 1A] node + typed summaries exposed for Item-6 LLR
        #: calibration (blend weights both; never max()).
        "scores": best["scores"],
        #: [Build B2] query-only weights and motif evidence (auditable).
        "query_weights": (qw_self.to_dict() if qw_self is not None else None),
        "repetition_weighting": bool(repetition_weighting),
        "motif_score": float(best["scores"].get("motif_score", 0.0)),
        "motif_weight": float(motif_weight),
        #: every evaluated pose family (diagnostics / Item-6 analysis).
        "families": families,
        #: [v2] selectable knobs reported for auditability
        "vote_mode": vote_mode, "proposal_pool": proposal_pool,
        "edge_weight_mode": edge_weight_mode,
        "refine_mode": refine_mode, "kind_mode": kind_mode,
        "vsim_mode": vsim_mode, "kernel_mode": kernel_mode,
        #: [v2 / section 4.2] per-channel voting verdict
        "channel_votes": {ch: (list(channel_top.get(ch))
                               if channel_top.get(ch) is not None else None)
                          for ch in CHANNELS} if vote_mode == "per_channel"
        else {},
        "vote_conflict": _vote_conflict(channel_top, best_key)
        if vote_mode == "per_channel" else None,
        "llr_profile": bool(llr_profile is not None),
        "coverage_llr": bool(coverage_llr is not None),
        "dustbin_llr": bool(dustbin_llr is not None),
        "pair_qualities": list(best_diag.get("pair_qualities", ())),
        "candidate_qualities": list(best_diag.get("candidate_qualities", ())),
    }
```

### `similarity_scoring/pipeline.py:44-69` — class `StoredObject`

```python
class StoredObject:
    object_id: str
    views: Tuple[ViewGraph, ...]
    #: [Build J / L3] per-model channel weights, learned AT ENROLLMENT
    #: (see :func:`fit_stored_object_weights`); None = uniform 1.0
    #: (legacy behaviour).  Test-time scoring uses the CANDIDATE's own
    #: weights -- the query's identity/labels are never read.
    channel_weights: Optional[Mapping[str, float]] = None
    #: Optional enrollment-time category tag used ONLY as a shrinkage
    #: prior source at enrollment; never guessed at test time.
    category: Optional[str] = None

    def __post_init__(self) -> None:
        if self.channel_weights is not None:
            cw: dict = {}
            for k, v in dict(self.channel_weights).items():
                if str(k) not in QW.CHANNELS:
                    raise ValueError("unknown channel weight %r" % (k,))
                fv = float(v)
                if not np.isfinite(fv) or not (
                        ENROLL_WEIGHT_MIN <= fv <= ENROLL_WEIGHT_MAX):
                    raise ValueError(
                        "stored channel weight %s=%r out of bounds"
                        % (k, fv))
                cw[str(k)] = fv
            object.__setattr__(self, "channel_weights", cw)
```

### `similarity_scoring/query_weighting.py:91-213` — def `query_weights`

```python
def query_weights(candidates, reliabilities, *, N_min=10, alpha=.5,
                  w_min=.25, w_max=2.5, eps=1e-12, alpha_mode='fixed',
                  shrink_k=10.0, reliability_mode='standard'):
    """Input {object_id or (object_id, view_id): {channel: log_lr}},
    or rows with object_id, optional view_id and llrs. Repeated rows for
    one view are averaged before taking one mean per distinct object.

    ``alpha_mode='cohort_scaled'`` shrinks alpha_eff =
    alpha * (n - N_min) / (n - N_min + shrink_k), so small cohorts shrink
    harder than large ones.  At exact ``n == N_min`` this yields
    ``alpha_eff = 0.0`` (zero lean right at the floor).  Mixing named view
    IDs with view_id=None for one object is refused as ``invalid_cohort``.

    [Pack 1] reliability modes (see RELIABILITY_MODES):
      * ``reliabilities="uniform"`` -- the shorthand for (a): 1.0 for all
        four channels, isolating the pure per-query spread term.
      * ``reliabilities`` should come from SAME-SCHEME 2-fold OOF AUCs
        (``variable_similarity.reliability_from_auc`` fed with the fusion
        folds' OOF AUCs) -- NEVER stale LOO-21 AUCs (option b).
      * ``reliability_mode='veto_below_chance'`` -- option (c),
        experimental only: channels with reliability <= 0.5 are clamped to
        the weight floor ``w_min`` after weighting.  Not the default:
        STRUCTURE rescued cow/4 & horse/9 on hard fit32 quadrupeds.
    """
    if not (N_min >= 1 and 0 <= alpha <= 1 and 0 <= w_min <= 1 <= w_max
            and eps >= 0 and np.isfinite([eps, w_max]).all()
            and alpha_mode in ('fixed', 'cohort_scaled')
            and np.isfinite(shrink_k) and shrink_k >= 0
            and reliability_mode in RELIABILITY_MODES):
        raise ValueError('invalid controls')
    groups = {}
    rows = candidates.items() if isinstance(candidates, Mapping) else (
        ((r['object_id'], r.get('view_id')), r.get('llrs', r)) for r in candidates)
    for key, row in rows:
        obj, view = key if isinstance(key, tuple) else (key, None)
        groups.setdefault(obj, {}).setdefault(view, []).append(row)
    n = len(groups)
    spread = {}
    def abstain(reason):
        return QueryWeights(dict.fromkeys(CHANNELS, 1.), n, spread, reason, True)
    if n < N_min:
        return abstain('insufficient_cohort')
    if any(None in views and any(v is not None for v in views)
           for views in groups.values()):
        return abstain('invalid_cohort')
    def vector(row):
        return [float(row[ch]) for ch in CHANNELS]
    try:
        cohort = np.array([np.mean([np.mean([vector(row) for row in rows], axis=0)
                                    for rows in views.values()], axis=0)
                           for views in groups.values()])
    except (KeyError, TypeError, ValueError):
        return abstain('invalid_llr')
    if not np.isfinite(cohort).all():
        return abstain('invalid_llr')
    scale = np.max(np.abs(cohort), axis=0)
    sd = np.std(cohort/np.where(scale > 0, scale, 1.), axis=0)*scale
    spread = dict(zip(CHANNELS, map(float, sd)))
    if sd.max() <= eps:
        return abstain('zero_spread')
    if isinstance(reliabilities, str):
        # [Pack 1 option a] "uniform" shorthand: 1.0 for all four channels,
        # isolating the pure per-query spread term.
        if reliabilities != 'uniform':
            raise ValueError('unknown reliabilities shorthand %r'
                             % (reliabilities,))
        rel = np.ones(len(CHANNELS))
    elif reliability_mode == 'uniform':
        # Same isolation, selectable via the mode instead of the shorthand.
        rel = np.ones(len(CHANNELS))
    else:
        try:
            rel = np.maximum(0., vector(reliabilities))
        except (KeyError, TypeError, ValueError):
            return abstain('invalid_reliability')
    if not np.isfinite(rel).all() or not rel.max():
        return abstain('invalid_reliability')
    # Common factors cancel in mean normalization; avoid overflow.
    raw = (rel/rel.max()) * (sd/sd.max())
    if not raw.max():
        return abstain('no_reliable_spread')
    if reliability_mode == 'agreement_scaled':
        #: [Build I] scale rel*spread by relative top-candidate agreement
        #: (max positive LLR over the cohort rows).  Clean abstention when
        #: every channel has collapsed to non-positive LLRs.
        try:
            _all = np.array([vector(r) for _views in groups.values()
                             for _rows in _views.values() for r in _rows])
        except (KeyError, TypeError, ValueError):
            return abstain('invalid_llr')
        _pos = np.clip(_all.max(axis=0), 0.0, None)
        if not _pos.max():
            return abstain('all_channels_collapsed')
        raw = raw * (_pos/_pos.max())
        if not raw.max():
            return abstain('no_reliable_spread')
    normed = raw/raw.mean()
    alpha_eff = alpha
    if alpha_mode == 'cohort_scaled':
        excess = max(0, n - N_min)
        alpha_eff = alpha * excess / (excess + shrink_k) if excess + shrink_k > 0 else 0.0
    w = _cap((1-alpha_eff) + alpha_eff*normed, w_min, w_max)
    if reliability_mode == 'veto_below_chance':
        # [Pack 1 option c -- EXPERIMENTAL, never default] a channel at or
        # below chance is vetoed down to the weight floor after weighting.
        below = rel <= 0.5
        if bool(below.all()):
            return abstain('all_channels_below_chance')
        floor = min(float(w_min), float(w_max))
        active = ~below
        w[below] = floor
        # Preserve the mean-one contract while vetoed channels stay pinned
        # to the floor. Project active weights onto the remaining sum budget.
        budget = len(w) - float(w[below].sum())
        if budget < int(active.sum()) * float(w_min) - 1e-12 or \
                budget > int(active.sum()) * float(w_max) + 1e-12:
            return abstain('veto_budget_infeasible')
        if active.any():
            w[active] = _cap(w[active], float(w_min), float(w_max),
                             target_sum=budget)
        if abs(float(w.mean()) - 1.0) > 1e-9:
            return abstain('veto_budget_infeasible')
    return QueryWeights(dict(zip(CHANNELS, map(float, w))), n, spread, 'ok', False)
```

### `similarity_scoring/recognition.py:46-48` — class `ViewGraph`

```python
class ViewGraph:
    places: PlaceMap
    channels: dict[str, ChannelGeometry]
```

### `similarity_scoring/retrieval.py:68-68` — const `STAGE1_CUTOFF`

```python
STAGE1_CUTOFF: int = 64
```

### caller `attention_memory/attention_wiring.py:31-59` (references `stage1_recall_report`)

```python
    return region


def coarse_gate_with_circle(query_pm, cand_pms, circle=None, *, region=None,
                            top_m=retrieval.PRE_GATE_TOP_M, **kwargs):
    """Wrap retrieval.coarse_gate; optional fovea ROI from an attention circle."""
    if region is None and circle is not None:
        region = circle_region(circle)
    return retrieval.coarse_gate(query_pm, cand_pms, top_m=top_m,
                                 region=region, **kwargs)


def stage1_with_report(query_pm, cand_pms, cand_objects=None, *, ks=(1, 3, 5, 10, 16, 32),
                       region=None, metric='cosine_z', cand_summaries=None):
    """Wrap global_summary + pre_gate + stage1_recall_report (same order/metric)."""
    q_sum = np.asarray(retrieval.global_summary(query_pm, region=region), float)
    if cand_summaries is None:
        c_sum = np.vstack([retrieval.global_summary(p) for p in cand_pms]) \
            if len(cand_pms) else np.zeros((0, q_sum.size))
    else:
        c_sum = np.atleast_2d(np.asarray(cand_summaries, float))
    n = len(cand_pms)
    top, scores = (retrieval.pre_gate(q_sum, c_sum, top_m=n) if n else
                   (np.zeros(0, dtype=int), np.zeros(0, dtype=float)))
    labels = tuple(cand_objects) if cand_objects is not None else \
        tuple(p.object_id for p in cand_pms)
    report = m70_diagnostics.stage1_recall_report(
        q_sum.reshape(1, -1), c_sum, (query_pm.object_id,), labels,
        ks=ks, metric=metric)
```

### caller `attention_memory/attention_wiring.py:81-109` (references `post_affine_residual_report`)

```python
    alignment = result['alignment']
    a_matrix = result.get('a_matrix', result.get('A'))
    translation = result.get('translation', result.get('t'))
    # Real match_pair warps x_b = A @ (x_a - median(map A anchors)) + t.
    # With a fovea region, filter map A places to the ROI disk before median.
    anchors_list = [p.anchor for p in pm_a.places]
    if region is not None:
        cx, cy, extent = (float(v) for v in region)
        anchors_list = [a for a in anchors_list
                        if hypot(a[0] - cx, a[1] - cy) <= 0.5 * extent]
    anchors = np.asarray(anchors_list, dtype=float).reshape(-1, 2)
    source_center = result.get('a_center')
    if source_center is None:
        source_center = tuple(np.median(anchors, axis=0)) if len(anchors) else pm_a.centroid
    residual = m70_diagnostics.post_affine_residual_report(
        pm_a, pm_b, alignment, a_matrix=a_matrix, translation=translation,
        source_center=source_center)
    return {'result': result, 'alignment': alignment, 'residual': residual}


def query_weights_with_auc(llrs, *, loo_aucs=None, reliabilities=None, **kwargs):
    """variable_similarity.reliability_from_auc + query_weighting.query_weights."""
    if reliabilities is None:
        if loo_aucs is None:
            raise ValueError('supply reliabilities or loo_aucs')
        reliabilities = vsim.reliability_from_auc(loo_aucs)
    return query_weighting.query_weights(llrs, reliabilities, **kwargs)


```
