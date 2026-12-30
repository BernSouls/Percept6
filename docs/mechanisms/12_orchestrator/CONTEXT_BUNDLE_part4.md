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

### `lenses/keypoints.py:685-719` — def `as_detections`

```python
def as_detections(image: Any, t: int = 0, **kw: Any) -> Tuple[List[Any], Dict[Any, Tuple[float, float, float]]]:
    """(detections, anchor -> position) for one image.

    The position map is the part that makes the writer real: the binder looks a
    node's position up by its anchor, so every keypoint hands it its own
    sub-pixel (x, y) with z = 0.
    """
    from core.types import Detection
    pts = detect(image, **kw)
    dets: List[Any] = []
    pos: Dict[Any, Tuple[float, float, float]] = {}
    # [M38 / F6] z IS A SALIENCE, SO IT MUST BE ON ONE SCALE.  `z = p.resp` handed the binder a
    # Harris response (order 1e-2), a LoG magnitude (order 1e1) and a gradient magnitude (order
    # 1e-1) as if they were the same quantity: a blob outranked every corner by three orders of
    # magnitude for no reason but its units.  Each kind is divided by its own maximum, so z is the
    # detection's strength RELATIVE TO ITS OWN KIND and a cross-kind comparison is meaningful.
    _zmax: Dict[str, float] = {}
    for _p in pts:
        _zmax[_p.kind] = max(_zmax.get(_p.kind, 0.0), abs(float(_p.resp)))
    for i, p in enumerate(pts):
        a = anchor_of(p, i)
        pos[a] = (float(p.x), float(p.y), 0.0)
        _m = _zmax.get(p.kind, 0.0)
        _z = (abs(float(p.resp)) / _m) if _m > 0.0 else 0.0
        d = Detection(k=LENS_OF_KIND.get(p.kind, "Keypoint"),
                      source_layer=0, scale=0, sigma=signature_of(p),
                      alpha=a, z=float(_z), t=int(t), rho=())
        # The detection's own measured place, so the writer fix carries it even
        # if the map lookup is bypassed by a caller.
        object.__setattr__(d, "_place_pos", (float(p.x), float(p.y)))
        # [L11] the anisotropy side-car (not identity: see
        # core/types.py `_kp_aniso`), for opt-in anisotropic consumers.
        object.__setattr__(d, "_kp_aniso", aniso_meta_of(p))
        dets.append(d)
    return dets, pos
```

### `matching/m70/camera_adapter.py:44-64` — def `validate_rotation`

```python
def validate_rotation(R, *, tol: float = _ROT_TOL) -> np.ndarray:
    """Return ``R`` as a float64 (3, 3) array after validating it is a
    finite proper rotation: orthonormal within ``tol`` and det = +1.
    Raises ValueError otherwise (loudly -- a reflection or NaN pose
    must never silently enter the geometry path)."""
    A = np.asarray(R, dtype=np.float64)
    if A.shape != (3, 3):
        raise ValueError("rotation must be 3x3, got shape %r" % (A.shape,))
    if not np.isfinite(A).all():
        raise ValueError("rotation contains non-finite values")
    err = float(np.max(np.abs(A @ A.T - np.eye(3))))
    if err > tol:
        raise ValueError(
            "rotation not orthonormal (max |R R^T - I| = %.3g > %g)"
            % (err, tol))
    det = float(np.linalg.det(A))
    if abs(det - 1.0) > tol:
        raise ValueError(
            "rotation determinant must be +1 (got %.6g); reflections "
            "and scalings are rejected" % det)
    return A
```

### `matching/m70/continuity.py:302-783` — def `build_channel_geometries`

```python
def build_channel_geometries(pm: PlaceMap, path: str, *,
                             top_k: int = TOP_K,
                             kernel_mode: str = KERNEL_MODE,
                             edge_graph_mode: str = "hybrid",
                             view_fields: Optional[frontend.ViewFields] = None
                             ) -> Dict[str, ChannelGeometry]:
    """The four typed continuity graphs for one view.

    [Part 4] ``emit_mode="top2"`` DELETED: each source Place keeps its
    ``top_k`` strongest edges (``"hard"`` sole path; the top-2-per-kind
    variant was never passed by the runner and only densified graphs).
    ``kernel_mode`` (default ``per_dim``) selects the agreement kernel.
    ``edge_graph_mode`` (default ``"hybrid"``): dense local spatial
    neighbours (LOCAL_K) plus sparse typed long-range links to feature-similar
    Places (LONG_RANGE_K); ``"all_pairs"`` scans every pair O(n^2) and
    ``"knn"`` restricts candidates to k=8 nearest spatial neighbors.
    [Part 4] STRUCTURE typing, additive-first BOUNDARY cue order and
    the local colour-step threshold are the SOLE path (the opt-in
    params and legacy fallbacks were deleted): typed STRUCTURE
    candidate enumeration + per-kind reserves, border_ownership /
    amodal_link evaluated before the collinear/parallel/cocircular
    early returns, contrast_step threshold capped at
    ``max(5.0, 3 * local-neighbour median dE)``.
    """
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
        raise ValueError("unknown edge_graph_mode %r" % (edge_graph_mode,))
    from matching.m70.placemap import (_polarity_and_coherence, _view_precompute,
                                       colour_fields, smoothed_grey_grad)

    fields = frontend.load_fields(path) if view_fields is None else view_fields
    img, field = fields.image, fields.dense
    #: [1A.2] DenseNode positions/theta no longer feed near_th/near_coh
    #: (chromatic-contaminated); the log-lum pair below replaces them.

    #: [AUDIT 3] tangents read the SAME scale-proportional smoothed grey the
    #: map builder's gradients/Hessians use (no 1-px noise).
    grey, _sm, gx, gy, _mag = smoothed_grey_grad(img, pm.support_radius)
    L_map, A_map, B_map = colour_fields(img, pm.colour_constancy)

    n = len(pm.places)
    ids = pm.place_ids
    anchors = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
    extents = pm.extent
    supports = pm.support_radius
    frames = np.asarray([p.frame_angle for p in pm.places])
    rs = np.asarray([p.r_norm for p in pm.places])
    thetas = np.asarray([p.theta for p in pm.places])
    fams = [p.landmark for p in pm.places]

    #: per-place axial TANGENT: the image gradient at the anchor is the edge
    #: normal; its perpendicular is the tangent (axial [0, pi)).
    tang = np.zeros(n)
    gh, gw = grey.shape
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        normal_ax = math.atan2(float(gy[iy, ix]), float(gx[iy, ix])) % math.pi
        tang[i] = (normal_ax + math.pi / 2.0) % math.pi

    #: [v2.1] per-Place gradient coherence + signed isophote curvature
    #: (from the Place contract) gate flat-patch tangents and tell a
    #: C-curve (same curvature sign) from an S-curve (opposite sign).
    coh_place = np.zeros(n)
    for i, (x, y) in enumerate(anchors):
        _pol, _coh = _polarity_and_coherence(gx, gy, float(x), float(y),
                                             supports)
        coh_place[i] = float(_coh)
    curv = np.asarray([float(p.curvature_norm) for p in pm.places],
                      dtype=np.float64)

    #: [1A.2 restore of 3290bcd's Part 2C-GEO] orientation sources are
    #: the per-view precompute fields: BOUNDARY tangents/coherence
    #: derive from the pooled support-disk Di Zenzo tensor over the
    #: log-luminance + log-opponent gradients (multi-channel
    #: outer-product sums), and near_th/near_coh are a matched
    #: LUMINANCE pair (direction from the log-lum gradient at the
    #: anchor, coherence windowed over the Place support).
    #: DenseNode theta/coh are NOT used: node theta still carries the
    #: chromatic bank contribution and is not luminance shading
    #: evidence (the old chromatic fallback is deleted).  The
    #: single-pixel grey values above remain only as the zero-signal
    #: fallback when the pooled gate finds no energy.
    near_th = np.zeros(n)
    near_coh = np.zeros(n)
    _pc = _view_precompute(grey, img, supports)
    _gx_lg, _gy_lg = _pc["gx_lg"], _pc["gy_lg"]
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        gxv, gyv = float(_gx_lg[iy, ix]), float(_gy_lg[iy, ix])
        mag2_lum = gxv * gxv + gyv * gyv
        #: [Part 2C-GEO] pooled support-disk Di Zenzo tensor --
        #: replaces the single-pixel rank-1 tensor whose
        #: coherence was identically ~1 and whose tangent
        #: followed whichever channel dominated the anchor
        #: pixel.
        #: [S2.2-9] pooling is UNCONDITIONAL: the former
        #: single-pixel any-channel energy gate skipped pooling
        #: whenever the anchor pixel alone was flat, discarding
        #: valid disk structure (an edge beside the anchor).  The
        #: helper's own pooled-energy floor abstains instead.
        _pt, _pc_oh, _pe = _pooled_tensor_coherence(
            _gx_lg, _gy_lg, _pc["gx_o1"], _pc["gy_o1"],
            _pc["gx_o2"], _pc["gy_o2"], float(x), float(y),
            supports)
        if _pe > 1e-12:
            tang[i] = _pt
            coh_place[i] = _pc_oh
        #: [Build O] near_th/near_coh are a matched LUMINANCE pair:
        #: direction from the log-lum gradient, coherence windowed
        #: over the Place support.  The single-pixel Di Zenzo
        #: coherence is rank-1-degenerate for one gradient (== 1
        #: identically) and must not feed near_coh; the
        #: multi-channel coherence stays in coh_place (BOUNDARY).
        #: [S2.2-9] on a flat anchor pixel the direction falls back
        #: to the pooled window polarity (axial) instead of the
        #: fabricated 0.0 default, so a coherent window beside a
        #: flat anchor still carries its true normal.
        _pol_i, _coh_i = _polarity_and_coherence(
            _gx_lg, _gy_lg, float(x), float(y), supports)
        if mag2_lum > 1e-12:
            near_th[i] = math.atan2(gyv, gxv) % math.pi
        elif _pol_i is not None:
            near_th[i] = float(_pol_i) % math.pi
        near_coh[i] = float(_coh_i)

    from matching.m70 import contracts as CT
    descriptor_version = CT.descriptor_version_of_readouts(pm.readouts)
    #: [Part 3] v1-only: descriptor_version is validated by
    #: descriptor_version_of_readouts (v2 readouts now raise there).
    z_bnd = _normed(pm.readouts, "BOUNDARY", descriptor_version)
    z_col = _normed(pm.readouts, "COLOUR", descriptor_version)
    z_srf = _normed(pm.readouts, "SURFACE", descriptor_version)
    z_str = _normed(pm.readouts, "STRUCTURE", descriptor_version)
    #: [Part 3] v1-only: there is no COLOUR abstention (that was a v2
    #: mechanism); every Place carries colour.  `abst` stays as the
    #: all-False guard downstream consumers already accept.
    abst = np.zeros(n, dtype=bool)
    #: anchor Lab is [n48+3 : n48+6] = [51:54]; see _COLOUR_ANCHOR.
    labs = np.asarray([r.colour[_COLOUR_ANCHOR] for r in pm.readouts],
                      dtype=np.float64)
    #: [Part 2C-SRF] v1 SURFACE layout (contracts): 24 sector
    #: cells, then 24=roughness, 25=isotropy, 26=mean activity.
    rough = np.asarray([r.surface[24] for r in pm.readouts])
    act = np.asarray([r.surface[26] for r in pm.readouts])
    corner = np.asarray([r.boundary[24] for r in pm.readouts])
    junc = np.asarray([r.boundary[25] for r in pm.readouts])
    border_own = np.asarray([r.boundary[26] for r in pm.readouts],
                            dtype=np.float64)
    t_junc = np.asarray([r.boundary[28] if len(r.boundary) > 28 else 0.0
                         for r in pm.readouts], dtype=np.float64)
    vertex_junc = np.asarray([r.boundary[29] if len(r.boundary) > 29 else 0.0
                              for r in pm.readouts], dtype=np.float64)
    term = np.asarray([r.boundary[30] if len(r.boundary) > 30 else 0.0
                       for r in pm.readouts], dtype=np.float64)
    z_by_ch = {"BOUNDARY": z_bnd, "COLOUR": z_col,
                "SURFACE": z_srf, "STRUCTURE": z_str}
    #: [v2.2] true bilateral mirror axis of the view (principal axis of the
    #: object-centered Place cloud); used by STRUCTURE bilateral_symmetry.
    mirror_alpha = _estimate_mirror_axis(anchors, pm.centroid)

    #: [v2.1] step-branch thresholds: ABSOLUTE physical/noise-floor minimums
    #: (the view-internal 75th percentile is only an adaptive upper part).
    #: A uniform image therefore emits ZERO contrast_step / texture_boundary
    #: / fold_step edges instead of turning noise into ~25% of all pairs.
    pair_i, pair_j = np.triu_indices(n, k=1)
    if len(pair_i):
        #: [Part 3] v1 has no COLOUR abstention: every pair enters the
        #: percentile denominator (the v2 NaN-lab exclusion died with v2).
        dE = np.linalg.norm(labs[pair_i] - labs[pair_j], axis=1)
        med_dE = max(COLOUR_STEP_MIN_LAB,
                     float(np.percentile(dE, STEP_PERCENTILE))
                     if dE.size else COLOUR_STEP_MIN_LAB)
        rgh = np.abs(rough[pair_i] - rough[pair_j])
        acd = np.abs(act[pair_i] - act[pair_j])
        med_rgh = max(SURFACE_ROUGH_STEP_MIN,
                      float(np.percentile(rgh, STEP_PERCENTILE)))
        med_acd = max(SURFACE_ACT_STEP_MIN,
                      float(np.percentile(acd, STEP_PERCENTILE)))
    else:                                                     # pragma: no cover
        med_dE, med_rgh, med_acd = (COLOUR_STEP_MIN_LAB,
                                    SURFACE_ROUGH_STEP_MIN,
                                    SURFACE_ACT_STEP_MIN)
    if n > 1 and len(labs) == n:  # [Part 4] local threshold sole path
        #: [Build Z5] the legacy threshold is the view-global p75 of ALL
        #: pairwise chroma distances, but candidate pairs are local /
        #: feature-similar by construction, so genuine material steps
        #: (local dE ~5) sit far below it.  Cap the threshold at a
        #: LOCAL scale: 3x the median dE of spatial-neighbour pairs,
        #: floored at 5.0 (a clearly visible chroma shift; uniform
        #: views have local medians ~0 and still emit zero steps).
        _loc_d = []
        for _i in range(n):
            if len(abst) == n and bool(abst[_i]):
                continue
            _d = np.hypot(anchors[:, 0] - anchors[_i, 0],
                          anchors[:, 1] - anchors[_i, 1])
            for _j in np.argsort(_d, kind="stable")[1:1 + LOCAL_K]:
                _j = int(_j)
                if len(abst) == n and bool(abst[_j]):
                    continue
                _loc_d.append(float(np.linalg.norm(labs[_i] - labs[_j])))
        if _loc_d:
            med_dE = float(min(med_dE, max(5.0,
                                           3.0 * float(np.median(_loc_d)))))

    #: [Build A3 / Build F] sparse long-range feature-similar neighbours,
    #: computed INDEPENDENTLY PER CHANNEL from only that channel's normalized
    #: readouts (plus the shared spatial distance).  Concatenating all four
    #: channels here made shuffling COLOUR change STRUCTURE/SURFACE/BOUNDARY
    #: edges.  Each channel now has its own neighbour lists and its own
    #: long_range markers.
    feat_long: Dict[str, List[List[int]]] = {
        ch: [[] for _ in range(n)] for ch in CHANNELS}
    long_pairs_by_ch: Dict[str, set] = {ch: set() for ch in CHANNELS}
    if edge_graph_mode == "hybrid" and n > 1:
        d_xy = np.hypot(anchors[:, None, 0] - anchors[None, :, 0],
                        anchors[:, None, 1] - anchors[None, :, 1])
        for ch in CHANNELS:
            #: [1B.1] feature-dim slicing: metadata slots (BOUNDARY
            #: strength gate, COLOUR anchor/coarse) never enter the
            #: long-range feature distances.
            fv = _slice_feature_rows(
                np.asarray(z_by_ch[ch], dtype=np.float64))
            d_feat = np.sqrt(np.maximum(
                ((fv[:, None, :] - fv[None, :, :]) ** 2).sum(axis=2), 0.0))
            #: [Part 2C-IND] abstained COLOUR rows carry NO colour
            #: measurement: they must not enter the COLOUR long-range
            #: pool at all (neither as sources nor as neighbours --
            #: their zero rows would look like the perfect match).
            _ch_abst = abst if ch == "COLOUR" else None
            for ii in range(n):
                if _ch_abst is not None and len(_ch_abst) > ii \
                        and bool(_ch_abst[ii]):
                    feat_long[ch][ii] = []
                    continue
                order = np.argsort(d_feat[ii], kind="stable")
                picked: List[int] = []
                def _ok(j):
                    return _ch_abst is None or len(_ch_abst) <= j \
                        or not bool(_ch_abst[j])
                for jj in order:
                    j = int(jj)
                    if j == ii or not _ok(j):
                        continue
                    if d_xy[ii, j] >= supports:
                        picked.append(j)
                        if len(picked) >= LONG_RANGE_K:
                            break
                if len(picked) < LONG_RANGE_K:
                    for jj in order:
                        j = int(jj)
                        if j != ii and j not in picked and _ok(j):
                            picked.append(j)
                            if len(picked) >= LONG_RANGE_K:
                                break
                feat_long[ch][ii] = picked
                for j in picked:
                    long_pairs_by_ch[ch].add((ii, j))

    #: [Build Z5] typed STRUCTURE candidates (opt-in): containment pairs
    #: (centre place -> same-ray outer place) and bilateral mirror
    #: partners are far apart and feature-DISSIMILAR, so neither the
    #: local-KNN nor the feature-similar long-range lists ever contain
    #: them (measured 0/144 and 0/76 qualifying directed pairs in
    #: hybrid candidates).  Add bounded same-ray outward + mirror
    #: candidates per source for the STRUCTURE channel only.
    ray_cands: Optional[List[List[int]]] = None
    mirror_cands: Optional[List[List[int]]] = None
    if edge_graph_mode == "hybrid" and n > 1:  # [Part 4] typed sole path
        ray_cands = [[] for _ in range(n)]
        mirror_cands = [[] for _ in range(n)]
        for _i in range(n):
            _ray_far = []
            _ray_near = []
            _mir = []
            for _j in range(n):
                if _j == _i:
                    continue
                _dth = abs(_wrap_signed_pi(float(thetas[_i]),
                                           float(thetas[_j])))
                if _dth <= math.pi / 3.0 \
                        and float(rs[_j]) >= float(rs[_i]) + 0.25:
                    _ray_near.append((float(rs[_j]) - float(rs[_i]), _j))
                    if float(rs[_j]) >= 0.45:
                        #: far-outward same-ray: containment needs the
                        #: OUTER place at r >= 0.45, so nearest-outward
                        #: alone (r ~ 0.36) never qualifies.
                        _ray_far.append((_dth, float(rs[_j]) - float(rs[_i]),
                                         _j))
                _me = abs((float(thetas[_i]) + float(thetas[_j])
                           - 2.0 * float(mirror_alpha) + math.pi)
                          % TWO_PI - math.pi)
                if _me <= math.pi / 6.0:
                    _mir.append((_me, _j))
            _ray_far.sort()
            _ray_near.sort()
            _mir.sort()
            _picks = [j for _t, _d, j in _ray_far[:3]]
            for _d, j in _ray_near[:1]:
                if j not in _picks:
                    _picks.append(j)
            ray_cands[_i] = _picks
            mirror_cands[_i] = [j for _d, j in _mir[:3]]

    #: raw directed tuples per channel: (w, i, j, kind, bearing, dist, extra)
    out: Dict[str, List[Tuple[float, int, int, str, float, float,
                              Tuple[Tuple[str, float], ...]]]] = {
        ch: [] for ch in CHANNELS}
    for i in range(n):
        xi, yi = anchors[i]
        if edge_graph_mode == "knn":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            base_cands = [int(j) for j in np.argsort(dists_i, kind="stable")
                          if int(j) != i][:8]
            hybrid_local = None
        elif edge_graph_mode == "hybrid":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            hybrid_local = [int(j) for j in np.argsort(dists_i, kind="stable")
                            if int(j) != i][:LOCAL_K]
            base_cands = None
        else:
            base_cands = [j for j in range(n) if i != j]
            hybrid_local = None
        for ch in CHANNELS:
            if hybrid_local is not None:
                cands_j = sorted(set(hybrid_local) | set(feat_long[ch][i]))
                if ch == "STRUCTURE" and ray_cands is not None:
                    cands_j = sorted(set(cands_j) | set(ray_cands[i])
                                     | set(mirror_cands[i]))
            else:
                cands_j = base_cands
            for j in cands_j:
                xj, yj = anchors[j]
                dx, dy = xj - xi, yj - yi
                gap_px = math.hypot(dx, dy)
                if gap_px <= 0.0:                           # pragma: no cover
                    continue
                bearing = _wrap(math.atan2(dy, dx) - frames[i])
                dist = gap_px / extents
                gap_n = gap_px / supports
                chord = math.atan2(dy, dx)
                if ch == "BOUNDARY":
                    _emit_boundary(out[ch], i, j, gap_n, bearing, dist,
                                   chord, tang, coh_place, corner, junc, curv,
                                   z_bnd, kernel_mode, term=term, t_junc=t_junc,
                                   vertex_junc=vertex_junc,
                                   border_own=border_own)
                elif ch == "COLOUR":
                    _emit_colour(out[ch], i, j, gap_n, bearing, dist, anchors,
                                 labs, L_map, A_map, B_map, z_col, med_dE,
                                 kernel_mode, abstain=abst)
                elif ch == "SURFACE":
                    #: [Build O] NO abstain= here: `abst` is COLOUR's
                    #: mask (COLOUR slot 7) and must never suppress
                    #: SURFACE edges when RGB clips.  SURFACE abstains
                    #: only on its own non-finite readout data (_agr).
                    _emit_surface(out[ch], i, j, gap_n, bearing, dist, z_srf,
                                  rough, act, near_th, near_coh, med_rgh,
                                  med_acd, kernel_mode)
                else:
                    _emit_structure(out[ch], i, j, gap_n, bearing, dist, rs,
                                    thetas, z_str, kernel_mode,
                                    mirror_alpha=mirror_alpha,
                                    typed=True)

    #: [Build A3] store geometric continuity and photometric continuity
    #: SEPARATELY on every edge (extra fields), never only as one coupled
    #: weight.  The legacy ``weight`` remains for backward compatibility.
    for ch in CHANNELS:
        rows2 = []
        for w, i, j, kind, bearing, dist, extra in out[ch]:
            tmp_edge = GeometryEdge(a=ids[i], b=ids[j], kind=kind, weight=w,
                                    bearing=bearing, distance=dist, extra=extra)
            geom_c = geometry_only_weight(tmp_edge)
            photo_c = _agr(z_by_ch[ch], i, j,
                           READOUT_TEMPERATURE[ch], kernel_mode,
                           abstain=abst if ch == "COLOUR" else None)
            ex = tuple((k, v) for k, v in extra
                       if k not in ("geom_continuity", "photo_continuity",
                                    "long_range", "figure_weight"))
            #: [Build A3-patch] soft figure weight is stored separately as
            #: edge metadata.  [Build F] It NEVER overwrites the raw
            #: structural/geometric edge weight: colour-derived figure
            #: weighting is applied explicitly only by the pooling/scoring
            #: stages that opt in.
            fw_i = float(getattr(pm.places[i], "figure_weight", 1.0))
            fw_j = float(getattr(pm.places[j], "figure_weight", 1.0))
            fw_pair = min(max(fw_i, 0.0), max(fw_j, 0.0))
            ex = ex + (("figure_weight", fw_pair),)
            if (i, j) in long_pairs_by_ch[ch]:
                ex = ex + (("long_range", 1.0),)
            #: [Part 3] the v2-only BOUNDARY flag side-car extras died
            #: with the v2 descriptor (v1 flags live in the readouts).
            rows2.append((float(w), i, j, kind, bearing, dist,
                          ex + (("geom_continuity", float(geom_c)),
                                ("photo_continuity", float(photo_c)))))
        out[ch] = rows2

    geoms: Dict[str, ChannelGeometry] = {}
    for ch in CHANNELS:
        by_src: Dict[int, List[Tuple[float, int, int, str, float, float,
                                     Tuple[Tuple[str, float], ...]]]] = {}
        for row in out[ch]:
            if row[0] >= W_MIN:
                by_src.setdefault(row[1], []).append(row)
        kept: List[GeometryEdge] = []
        for a in sorted(by_src):
            #: [v2.2] channel-distinct neighbour priority: BOUNDARY prefers
            #: low-turn contour chains, COLOUR low-dE region links plus strong
            #: steps, SURFACE normal-consistent shading plus texture steps.
            rows = sorted(by_src[a],
                          key=lambda t: (-_row_priority(ch, t), -t[0],
                                         t[2], t[3]))
            if ch == "BOUNDARY":
                #: [Build A3] termination is a node property first: at most
                #: one termination edge per source, never a 45-78% swamp.
                term_seen = 0
                filtered = []
                for t in rows:
                    if t[3] == "termination":
                        if term_seen >= 1:
                            continue
                        term_seen += 1
                    filtered.append(t)
                rows = filtered
            cap = max(int(top_k), 1)
            #: [Build A3] reserve at most ONE sparse typed long-range link
            #: per source so feature-similar distant Places are not starved
            #: by dense local adjacency rows.
            long_rows = [r for r in rows
                         if dict(r[6]).get("long_range", 0.0) > 0.5]
            if long_rows:
                first_long = long_rows[0]
                rest = [r for r in rows if r is not first_long]
                if ch == "STRUCTURE":
                    rows = [first_long] + _select_structure_rows(
                        rest, cap - 1, typed=True)
                else:
                    rows = ([first_long] + rest[:max(cap - 1, 0)])
            elif ch == "STRUCTURE":
                rows = _select_structure_rows(rows, cap,
                                              typed=True)
            else:
                rows = rows[:cap]
            for w, ia, ib, kind, bearing, dist, extra in rows:
                kept.append(GeometryEdge(
                    a=ids[ia], b=ids[ib], kind=kind, weight=w, bearing=bearing,
                    distance=dist, extra=extra))
        if ch == "BOUNDARY" and kept:
            #: global cap: termination <= 15% of BOUNDARY edges (min 1).
            term_edges = [e for e in kept if e.kind == "termination"]
            max_term = max(1, int(0.15 * len(kept)))
            if len(term_edges) > max_term:
                term_edges.sort(key=lambda e: (-e.weight, e.a, e.b))
                drop = {id(e) for e in term_edges[max_term:]}
                kept = [e for e in kept if id(e) not in drop]
        kept.sort(key=lambda e: (e.a, e.b, e.kind))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(kept))
    #: [v2.1] edge reciprocity flag: extra["reciprocal"] = 1.0 when the
    #: reverse edge b -> a (SAME channel and SAME kind) also survives, else
    #: 0.0.  Edges stay directed (frame-relative bearings); correspondence
    #: gets a clean reciprocity cue from the stored extra.
    for ch in CHANNELS:
        g = geoms[ch]
        present = {(e.b, e.a, e.kind) for e in g.edges}
        new_edges = []
        for e in g.edges:
            if any(k == "reciprocal" for k, _v in e.extra):
                new_edges.append(e)
                continue
            recip = 1.0 if (e.a, e.b, e.kind) in present else 0.0
            new_edges.append(GeometryEdge(
                a=e.a, b=e.b, kind=e.kind, weight=e.weight,
                bearing=e.bearing, distance=e.distance,
                extra=tuple(e.extra) + (("reciprocal", recip),)))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(new_edges))
    return geoms
```

### `matching/m70/continuity.py:1552-1653` — def `extract_form_cues`

```python
def extract_form_cues(pm, geoms, *, slant_min_coh=0.25, slant_min_ratio_diff=0.15,
                      surface_convention=None):
    """surface_convention = (fine_band_idx, coarse_band_idx, phi_is_tilt_axis).
    In-repo verified bands: fine=0, coarse=2 (placemap surface_maps)."""
    if not isinstance(geoms, dict):
        geoms = {g.channel: g for g in geoms}
    places = {p.place_id: p for p in pm.places}
    readouts = {r.place_id: r for r in pm.readouts}

    def edges_of(ch):
        g = geoms.get(ch)
        return [e for e in g.edges if e.a in places and e.b in places
                and e.kind in KINDS_BY_CHANNEL[ch]] if g else []

    def coverage(edges):
        return len({i for e in edges for i in (e.a, e.b)}) / max(len(places), 1)

    B, C, S, T = (edges_of(c) for c in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"))
    out = {}

    junctions = (sum(dict(p.edge_flags).get("vertex_junction", 0) > 0 for p in places.values())
                 / len(places)) if places else None
    out["BOUNDARY"] = _form_channel(
        dict(contour_coherence=_kind_frac(B, "contour_collinear", "contour_cocircular"),
             vertex_junction_density=junctions), coverage(B))

    #: [Part 3] v1 has no COLOUR abstention flag: every Place in the
    #: map is measured, so the valid fraction is 1.0 by construction
    #: (was: v2 width-8 rows gated on colour[7] <= 0.5).
    valid = set(readouts)
    CV = [e for e in C if e.a in valid and e.b in valid
          and e.kind in ("colour_smooth", "contrast_step")]
    out["COLOUR"] = _form_channel(
        dict(colour_valid_frac=1.0 if readouts else None,
             colour_smooth_ratio=_kind_frac(CV, "colour_smooth")),
        coverage(CV))

    tex, reason = [], "ok"
    if surface_convention is None:
        reason = "surface_convention_unspecified"
    else:
        fine, coarse, tilt_axis = surface_convention
        blocked = {i for e in S if e.kind == "texture_boundary" for i in (e.a, e.b)}

        def stats(i):
            v = readouts[i].surface if i in readouts else ()
            #: [Part 3] v1-native port (was the v2 width-10 layout:
            #: band energies [0]/[2], tilt [4:6], coherence [6]).
            #: v1 SURFACE slots: [24] roughness = std/mean of sector
            #: activities, [27] coherence, [28:30] canonical tilt
            #: double-angle.  Fineness := 1/(1+roughness): fine
            #: texture pools to near-uniform sector activity at
            #: support scale (roughness -> 0, fineness -> 1); coarse
            #: blotchy texture concentrates in some sectors
            #: (roughness large, fineness -> 0).  The convention band
            #: indices (fine/coarse) are therefore vestigial on v1;
            #: tilt_axis still selects the axis convention.
            if len(v) != 33 or i in blocked or v[27] < slant_min_coh:
                return None
            c2, s2 = float(v[28]), float(v[29])
            if math.hypot(c2, s2) < 1e-6:
                return None
            fineness = 1.0 / (1.0 + max(float(v[24]), 0.0))
            # [Build Z fix] tilt double-angle stored rotated into the
            # place-local frame (placemap: by 2*frame_angle); add
            # frame_angle back for the image-frame tilt axis.
            phi = (0.5 * np.arctan2(s2, c2) + float(places[i].frame_angle)
                   + (0.0 if tilt_axis else np.pi / 2))
            return fineness, float(v[27]), np.array([np.cos(phi), np.sin(phi)])

        done = set()
        for e in S:
            key = frozenset((e.a, e.b))
            if e.kind not in ("texture_consistent", "shading_continuity") or key in done:
                continue
            done.add(key)
            a, b = stats(e.a), stats(e.b)
            if a is None or b is None or abs(a[2] @ b[2]) < np.cos(np.radians(30)):
                continue
            step = np.subtract(places[e.b].anchor, places[e.a].anchor)
            norm = np.linalg.norm(step)
            diff = a[0] - b[0]
            if (norm == 0 or abs(step @ a[2]) / norm < np.cos(np.radians(45))
                    or abs(diff) < slant_min_ratio_diff):
                continue
            near, far = (e.b, e.a) if diff > 0 else (e.a, e.b)     # finer texture is farther
            conf = min(a[1], b[1]) * min(1.0, abs(diff) / (2 * slant_min_ratio_diff))
            tex.append((near, far, float(conf), float(abs(diff))))
        if not tex:
            reason = "no_texture_gradient"
    out["SURFACE"] = _form_channel(
        dict(surface_fold_frac=_kind_frac(S, "surface_fold")), coverage(S))
    out["SURFACE"]["texture_order_reason"] = reason

    out["STRUCTURE"] = _form_channel(
        dict(bilateral_symmetry_frac=_kind_frac(T, "bilateral_symmetry"),
             containment_frac=_kind_frac(T, "containment"),
             part_offset_frac=_kind_frac(T, "part_offset")), coverage(T))

    fields = FormCueSummary.__dataclass_fields__
    flat = {k: v for d in out.values() for k, v in d.items() if k in fields}
    return out, FormCueSummary(**flat, n_texture_order_edges=len(tex)), tuple(tex)
```

### `matching/m70/contracts.py:770-856` — class `PlaceMap`

```python
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"))
```

### `matching/m70/correspondence.py:175-176` — class `NoCorrespondence`

```python
class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""
```

### `matching/m70/correspondence.py:2092-2143` — def `_unified_channel_sum`

```python
def _unified_channel_sum(by_channel, fuse_channels, channel_curves,
                         combo_weights, model_prior,
                         condition_confidence) -> float:
    """[Build J / L4] Single-multiplication unified channel evidence:

        S = sum_ch model_prior[ch] * condition_confidence[ch]
                 * combo_weight[ch] * LLR_ch(by_channel[ch])

    over ``fuse_channels`` only (abstained channels contribute nothing --
    never a fabricated 0.0 agreement penalized by its curve).  Missing
    prior/confidence/combo entries default to 1.0; a channel without a
    curve contributes 0.  This is the ONLY weighting in unified mode:
    vsim channel weights / query-self channel weights / knob scales are
    NOT multiplied on top (non-stacking contract, unit-tested).
    """
    total = 0.0
    prior_d = model_prior or {}
    conf_d = condition_confidence or {}
    combo_d = combo_weights or {}
    # [Build Z8a.1 #4] sign-split visibility: when the runner
    # supplies a geometric visibility fraction (condition_confidence
    # "_visibility" key, STRUCTURE conf already scaled by it), the
    # STRUCTURE term's negative part is attenuated by vis while its
    # positive part is restored to the unscaled (vis==1) weight.
    # Visibility therefore NEVER reduces a positive LLR and only
    # softens negatives; impostors (no "_visibility" key) are
    # untouched bit-identically.
    # [Build Z8d Part 1 #1] the restore now reads the carried
    # "_visibility_unscaled" sentinel directly (no division), so a
    # positive STRUCTURE LLR keeps its full vis==1 weight at EVERY
    # vis in [0, 1] including 0.0; legacy confs without the sentinel
    # fall back to the guarded w/vis restore.
    _vis = conf_d.get("_visibility")
    _vis_unscaled = conf_d.get("_visibility_unscaled")
    for ch in fuse_channels:
        curve = channel_curves.get(ch) if channel_curves else None
        if curve is None:
            continue
        llr = float(curve.score(float(by_channel[ch])))
        w = (float(prior_d.get(ch, 1.0)) * float(conf_d.get(ch, 1.0))
             * float(combo_d.get(ch, 1.0)))
        if ch == "STRUCTURE" and _vis is not None and llr > 0.0:
            if _vis_unscaled is not None:
                w = (float(prior_d.get(ch, 1.0))
                     * float(_vis_unscaled)
                     * float(combo_d.get(ch, 1.0)))
            else:
                _v = float(_vis)
                if 0.0 < _v < 1.0 and float(conf_d.get(ch, 1.0)) > 0.0:
                    w = w / _v      # restore unscaled positive weight
        total += w * llr
    return float(total)
```
