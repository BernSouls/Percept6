### `p6ext/runner.py:893-6082` — class `Stage1Runner`

```python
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
