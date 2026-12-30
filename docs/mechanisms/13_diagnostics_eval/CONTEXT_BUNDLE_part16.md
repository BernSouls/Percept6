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
