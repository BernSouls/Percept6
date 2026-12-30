### `p6ext/memory_attention.py:80-174` — class `AttentionConfig`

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

### `p6ext/memory_attention.py:208-218` — class `AttentionVerdict`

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

### `p6ext/memory_attention.py:720-1202` — class `MemoryAttention`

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

### `p6ext/memory_attention.py:257-265` — def `try_snapshot`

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

### `p6ext/projectors.py:23-35` — class `Ortho`

```python
class Ortho:
    is_perspective = False

    def __init__(self, scale, cx=0.0, cy=0.0):
        self.s, self.c = scale, np.array([cx, cy], float)

    def project(self, X):
        return self.s * X[:, :2] + self.c

    def jacobian(self, X):
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.s
        return J
```

### `p6ext/projectors.py:6-20` — class `Pinhole`

```python
class Pinhole:
    is_perspective = True

    def __init__(self, f, cx=0.0, cy=0.0):
        self.f, self.c = f, np.array([cx, cy], float)

    def project(self, X):
        return self.f * X[:, :2] / np.maximum(X[:, 2:], 1e-6) + self.c

    def jacobian(self, X):
        Z = np.maximum(X[:, 2], 1e-6)
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.f / Z
        J[:, :, 2] = -self.f * X[:, :2] / Z[:, None] ** 2
        return J
```

### `p6ext/projectors.py:57-112` — def `fit_pose`

```python
def fit_pose(X, cov, uv, proj, sigma, R, t, iters=50):
    """Returns R, t, chi2, rank (number of observable pose DOF).

    [Build Q guards] empty input returns (R0, t0, inf, 0); the LM
    damping lam is clamped to [1e-12, 1e12] (previously unbounded
    growth could overflow to inf/nan on divergent residuals); a
    singular (H + lam*D) solve escalates lam instead of crashing,
    and a linearise failure stops the loop keeping the current
    estimate.  Rank-deficient subsets (n=4 seams) therefore return
    cleanly.  Numerics on well-posed inputs are unchanged."""
    X = np.asarray(X, float)
    if len(X) == 0:
        return np.array(R, float), np.array(t, float), float("inf"), 0
    R, t, lam = np.array(R, float), np.array(t, float), 1e-3
    I = np.tile(np.eye(3), (len(X), 1, 1))

    def linearise(R, t):
        Xr = X @ R.T
        W, J = whitener(Xr + t, R @ cov @ R.T, proj, sigma)
        r = np.einsum("nij,nj->ni", W, uv - proj.project(Xr + t)).ravel()
        dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x
        A = (W @ J @ np.concatenate([dw, I], 2)).reshape(-1, 6)
        return W, r, A

    r = A = None
    for _ in range(iters):
        try:
            W, r, A = linearise(R, t)
        except np.linalg.LinAlgError:
            break
        H = A.T @ A
        D = np.diag(np.diag(H) + 1e-6)
        try:
            step = np.linalg.solve(H + lam * D, A.T @ r)
        except np.linalg.LinAlgError:
            if lam >= 1e12:
                break
            lam = min(lam * 10, 1e12)
            continue
        R1 = Rotation.from_rotvec(step[:3]).as_matrix() @ R
        t1 = t + step[3:]
        r1 = np.einsum("nij,nj->ni", W, uv - proj.project(X @ R1.T + t1)).ravel()
        if r1 @ r1 < r @ r:
            R, t, lam = R1, t1, max(lam / 3, 1e-12)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam = min(lam * 10, 1e12)
    if A is None:
        return R, t, float("inf"), 0
    try:
        _, r, A = linearise(R, t)
    except np.linalg.LinAlgError:
        return R, t, float(r @ r), 0
    sv = np.linalg.svd(A, compute_uv=False)
    return R, t, float(r @ r), int((sv > 1e-7 * sv[0]).sum())
```

### `p6ext/provisional_seeds.py:11-86` — def `provisional_seed_points`

```python
def provisional_seed_points(bg_tracks, enc_map, w, h):
    """Motion-proposed provisional seed points for cold start.

    Verbatim logic: fg rows whose displacement residual vs the
    frame median (ego proxy) is >= 1.5px (top-250); if fewer than
    3, fall back to fg rows ranked by enclosure (top-150, enc > 0.5
    STRICT — B5's neutral 0.5 abstain must not count as positive
    enclosure evidence [Cleanup-1]).  Returns the (N, 2) point set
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
                    return _pts_p
    except Exception:
        return None
```

### `p6ext/rigidity.py:78-90` — class `Persist`

```python
class Persist:
    """Act on a verdict only after `n` consecutive repeats; 'unknown' holds."""

    def __init__(self, n=3):
        self.n, self.state, self._c, self._k = n, "unknown", None, 0

    def update(self, v):
        if v != "unknown":
            self._k = self._k + 1 if v == self._c else 1
            self._c = v
            if self._k >= self.n:
                self.state = v
        return self.state
```

### `p6ext/rigidity.py:36-58` — def `perspective_relief_px`

```python
def perspective_relief_px(xy_px, centre_px, z, Z_mean):
    """90th-percentile perspective relief (px).

    [Build V] was np.max: a single outlier depth pin inflated the
    relief-scaled acceptance gate arbitrarily (measured: one z=30
    pin -> _staged_accept 26.2px = 20% of image width).  p90 keeps
    the relief magnitude of the bulk surface while ignoring the
    extreme tail.  Non-finite pins are dropped; a non-positive or
    non-finite Z_mean (only possible when callers pass un-offset
    orbit z -- see runner._build_inputs) returns 0.0 so callers
    fall back to their absolute acceptance floor instead of an
    exploded/infinite gate."""
    z = np.asarray(z, float)
    Z_mean = float(Z_mean)
    if not np.isfinite(Z_mean) or Z_mean <= 0:
        return 0.0
    ok = np.isfinite(z)
    if not ok.any():
        return 0.0
    r = np.linalg.norm(np.asarray(xy_px, float)[ok]
                       - np.asarray(centre_px, float), axis=1)
    vals = np.abs(r * (z[ok] - float(z[ok].mean())) / Z_mean)
    return float(np.percentile(vals, 90)) if len(vals) else 0.0
```

### `p6ext/rigidity.py:11-33` — def `reference_cov`

```python
def reference_cov(X_ref, f, baseline, sigma_px):
    """Pinhole two-view covariance from REFERENCE geometry only.

    [Build S] rows with non-finite or non-positive metric Z (cannot
    occur for enrolled visible points, but CAN under Ortho/relative-z
    callers) get a consistent isotropic fallback instead of ray=None
    division blowups: finite, PD, and honestly wide."""
    X_ref = np.asarray(X_ref, float)
    Z = X_ref[:, 2]
    f = max(float(f), 1e-9)
    baseline = max(float(baseline), 1e-9)
    ok = np.isfinite(Z) & (Z > 1e-9)
    Zc = np.where(ok, Z, float(np.median(Z[ok])) if ok.any() else 1.0)
    ray = X_ref / Zc[:, None]
    sz = Zc ** 2 * np.sqrt(2) * sigma_px / (f * baseline)
    C = sz[:, None, None] ** 2 * ray[:, :, None] * ray[:, None, :]
    lat = (Zc * sigma_px / f) ** 2
    C[:, 0, 0] += lat
    C[:, 1, 1] += lat
    if not ok.all():
        bad_var = lat + sz ** 2
        C[~ok] = np.eye(3)[None] * bad_var[~ok][:, None, None]
    return C
```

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

### `p6ext/tracking_view.py:21-56` — def `_restrict_graph_nodes`

```python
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
```

### `p6ext/tracking_view.py:59-428` — def `tracked_view_input`

```python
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
