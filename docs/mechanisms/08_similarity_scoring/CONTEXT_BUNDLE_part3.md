             for p in pm.places], dtype=np.float64) for ch in CHANNELS}

    _rep_by_a = _rep_vectors(repetition_a, pm_a, n_a)
    _rep_by_b = _rep_vectors(repetition_b, pm_b, n_b)
    _q_place = np.ones(n_a, dtype=np.float64)
    _q_node_by_ch = {ch: np.ones(n_a, dtype=np.float64) for ch in CHANNELS}
    if query_self is not None:
        _q_place = np.asarray([float(query_self.placement_weights.get(p.place_id, 1.0))
                               for p in pm_a.places], dtype=np.float64)
        _q_by = getattr(query_self, "node_weights_by_channel", None) or {}
        for ch in CHANNELS:
            src = _q_by.get(ch, query_self.node_weights)
            if not isinstance(src, Mapping):
                src = query_self.node_weights
            _q_node_by_ch[ch] = np.asarray(
                [float(src.get(p.place_id, 1.0)) for p in pm_a.places],
                dtype=np.float64)
    #: [Build F] figure_weight is derived from border/colour contrast.  It
    #: may weight COLOUR/foreground pooling only; non-colour channels use raw
    #: repetition/query weights so colour cannot leak into them.
    pair_fw = {}
    for ch in CHANNELS:
        if ch == "COLOUR":
            pair_fw[ch] = np.asarray([
                min(max(_fw_a[int(i)], 0.0) * _rep_by_a[ch][int(i)],
                    max(_fw_b[int(j)], 0.0) * _rep_by_b[ch][int(j)])
                * max(_q_node_by_ch[ch][int(i)], 0.0)
                * max(_q_place[int(i)], 0.0)
                for i, j in pairs], dtype=np.float64) if pairs else np.zeros(0)
        else:
            pair_fw[ch] = np.asarray([
                min(max(_rep_by_a[ch][int(i)], 0.0),
                    max(_rep_by_b[ch][int(j)], 0.0))
                * max(_q_node_by_ch[ch][int(i)], 0.0)
                for i, j in pairs], dtype=np.float64) if pairs else np.zeros(0)

    #: [Part 3] v1-only: COLOUR never abstains (the v2 colour[7]
    #: abstention mask and its mean-exclusion died with v2).
    _col_abst_a = np.zeros(n_a, dtype=bool)
    _col_abst_b = np.zeros(n_b, dtype=bool)
    _is_v2 = False
    _pair_col_ok = np.array(
        [not (_col_abst_a[int(i)] or _col_abst_b[int(j)])
         for i, j in pairs], dtype=bool) if pairs else np.zeros(0, bool)
    colour_abstained_frac = (float(1.0 - _pair_col_ok.mean())
                             if _pair_col_ok.size else 0.0)
    colour_pairs_n = int(_pair_col_ok.sum()) if _pair_col_ok.size else 0

    def _pair_mean(vals, ch=None) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        if not arr.size:
            return 0.0
        w = pair_fw.get(ch) if ch is not None else None
        if w is None:
            w = np.mean([pair_fw[c] for c in CHANNELS], axis=0)
        if ch == "COLOUR" and _is_v2 and _pair_col_ok.size == arr.size:
            #: [Build F3 / #2] denominator excludes abstained pairs
            w = np.asarray(w, dtype=np.float64) * _pair_col_ok.astype(float)
            arr = arr * _pair_col_ok.astype(float)
            wsum = float(w.sum()) if w.size == arr.size else 0.0
            if wsum > 1e-12:
                return float(np.sum(arr * w) / wsum)
            return 0.0
        wsum = float(w.sum()) if w.size == arr.size else 0.0
        if wsum > 1e-12:
            return float(np.sum(arr * w) / wsum)
        return float(np.mean(arr))

    cov_a = len(match_ab) / n_a
    cov_b = len(set(match_ab.values())) / n_b
    coverage = math.sqrt(cov_a * cov_b)
    if temperatures is None:
        try:
            _ver = CT.descriptor_version_for_dims(
                {ch: int(np.asarray(za[ch]).shape[1]) for ch in CHANNELS})
            temps = CT.readout_temperature_for(_ver)
        except (ValueError, KeyError):
            temps = READOUT_TEMPERATURE
    else:
        temps = temperatures
    sharp = float(sharpening)

    means: Dict[str, float] = {}
    vnode: Dict[str, float] = {}
    vsim_active = vsim is not None and vsim_mode != "fixed"
    for ch in CHANNELS:
        if not pairs:
            means[ch] = 0.0
            if vsim_active:
                vnode[ch] = 0.0
            continue
        #: [v2 fix] raw ``node`` stays the UNTOUCHED shipped kernel value in
        #: every mode; vsim node similarity is exposed separately below.
        #: [Build B2] query-only feature weights apply per dimension using
        #: only the query view's own reliability (target only supplies values).
        #: [Part 2C-IND / Part 3] agreement over feature dims only:
        #: metadata slots (v1 BOUNDARY strength, v1 COLOUR anchor LAB
        #: + coarse chroma) never enter the distance.  A full-width
        #: qfw is sliced to the same feature dims so its per-dimension
        #: query weights survive instead of silently falling back to
        # the unweighted dim_agreement.
        _fd = CT.feature_dims(ch)
        if za[ch].ndim == 2 and za[ch].shape[1] == int(CT.READOUT_DIMS_V1[ch]):
            _za_ch = za[ch][:, list(_fd)]
            _zb_ch = zb[ch][:, list(_fd)]
        else:
            _za_ch = za[ch]
            _zb_ch = zb[ch]
            _fd = None
        if query_self is not None:
            qfw = np.asarray(query_self.feature_weights.get(ch, ()),
                             dtype=np.float64)
            if _fd is not None and qfw.size == za[ch].shape[1]:
                qfw = qfw[list(_fd)]
            sw = float(qfw.sum()) if qfw.size else 0.0
            qvals = []
            for i, j in pairs:
                a = np.asarray(_za_ch[i], dtype=np.float64)
                b = np.asarray(_zb_ch[j], dtype=np.float64)
                d2 = (a - b) ** 2
                if qfw.size == d2.size and sw > 1e-12:
                    if kernel_mode == "legacy":
                        qv = math.exp(-float(np.dot(qfw, d2)) /
                                      (sw * float(temps[ch])))
                    else:
                        qv = float(np.dot(qfw, np.exp(-d2 / float(temps[ch]))) /
                                   sw)
                else:
                    qv = dim_agreement(a, b, temps[ch], kernel_mode)
                qvals.append(float(qv))
            mval = _pair_mean(qvals, ch)
        else:
            mval = _pair_mean([
                dim_agreement(_za_ch[i], _zb_ch[j], temps[ch], kernel_mode)
                for i, j in pairs], ch)
        if sharp != 1.0:
            mval = float(max(0.0, min(1.0, mval)) ** sharp)
        means[ch] = mval
        if vsim_active:
            #: [v2 / Req 5+6] per-dimension weighted, tolerance-scaled
            #: UNMODULATED vsim node agreement (vsim_node).
            #: [1B.1] feature-sliced rows (VS also slices internally
            #: as the choke point; this keeps the vnode path explicit).
            vnode[ch] = _pair_mean([
                VS.channel_similarity(_za_ch[i], _zb_ch[j], vsim, ch)
                for i, j in pairs], ch)

    typed = {ch: 0.0 for ch in CHANNELS}
    edge_n = {ch: 0 for ch in CHANNELS}
    edge_asserted = {ch: 0 for ch in CHANNELS}  # endpoint-matched assertions
    edge_asserted_total = {ch: 0 for ch in CHANNELS}
    edge_evaluated = {ch: 0 for ch in CHANNELS}  # best_parts updates
    #: [v2] per-channel mean geometry terms of the matched edges (the REAL
    #: bearing / distance_ratio / extra / co_present_frac signals fed to
    #: VS.edge_similarity; ``typed`` is the composite agreement, not "extra").
    edge_acc = {ch: {"bearing": 0.0, "distance_ratio": 0.0, "extra": 0.0}
                for ch in CHANNELS}
    #: [M70 Pack 1 / A5] PURE-GEOMETRY confidence accumulators, computed
    #: REGARDLESS of edge_weight_mode: edge weighting AND co-presence gating
    #: both use ``geometry_only_weight`` (never the readout-coupled
    #: ``min(ea.weight, eb.weight)``), and the agreement is
    #: ``bearing * distance_ratio`` ONLY -- zero node-readout weights, zero
    #: ``_extra_agreement`` readout keys (d_opponent_a/b, delta_e, ...).
    #: ``conf`` is therefore bit-identical when node readouts change and the
    #: coupled edge weights are recomputed on the same geometry.
    geom_tot = {ch: 0.0 for ch in CHANNELS}
    geom_ceil = {ch: 0.0 for ch in CHANNELS}
    geom_n = {ch: 0 for ch in CHANNELS}
    kind_acc = {ch: {} for ch in CHANNELS}
    if idx_a is None:
        idx_a = _typed_indexes(geoms_a)
    if idx_b is None:
        idx_b = _typed_indexes(geoms_b)
    if target_b is None and geoms_b is not None:
        target_b = _typed_target_indexes(geoms_b)
    if idx_a is not None and idx_b is not None and pairs:
        _, ratio = (_pose_ratio(a_matrix, pm_a, pm_b) if a_matrix is not None
                    else (0.0, 1.0))
        for ch in CHANNELS:
            a_out, b_out = idx_a[ch], idx_b[ch]
            tot = 0.0
            ceil = 0.0
            n_edges = 0
            n_asserted = 0
            n_asserted_all = 0
            n_evaluated = 0
            for pid, pjd in pair_pids:
                for ea in a_out.get(pid, ()):
                    n_asserted_all += 1
                    x = match_ids.get(ea.b)
                    if x is None:
                        #: [audit 1A] unmatched target endpoint: no
                        #: corresponding B edge can exist -- no signal,
                        #: so it is SKIPPED instead of counting 0.
                        continue
                    best = 0.0
                    best_parts = None
                    w_comp = 0.0
                    #: [M70 Pack 1 / A5] geometry-only gate + best pure-
                    #: geometric agreement, tracked INDEPENDENTLY of the
                    #: coupled w_comp above.
                    w_geom = 0.0
                    best_geom = 0.0
                    #: corresponding B edge leaves the matched partner j
                    #: toward the matched target x (typed, not ID-set)
                    if target_b is not None:
                        cands = target_b[ch].get((pjd, x), ())
                    else:
                        cands = (eb for eb in b_out.get(pjd, ())
                                 if eb.b == x)
                    saw_cand = False
                    for eb in cands:
                        saw_cand = True
                        parts = _edge_parts(ea, eb, ratio=ratio,
                                            kind_mode=kind_mode)
                        ag = parts["agreement"]
                        if ag > best:
                            best = ag
                            best_parts = parts
                        #: [M70 Pack 1 / A5] pure geometry: bearing and
                        #: distance_ratio only -- never the extra terms
                        #: (d_opponent_a/b, delta_e, ... are readout-
                        #: derived) and never any node agreement.
                        ag_geom = parts["bearing"] * parts["distance_ratio"]
                        if ag_geom > best_geom:
                            best_geom = ag_geom
                        wg = min(geometry_only_weight(ea),
                                 geometry_only_weight(eb))
                        if wg > w_geom:
                            w_geom = wg
                        #: [P0-4] salience pairing is tracked HERE, once
                        #: per A-edge: the strongest min(w_a, w_b) across
                        #: candidate B edges (a light B edge no longer
                        #: caps every comparison inside _edge_agreement).
                        #: [v2 / section 4.3] geometry_only drops the salience
                        #: weight entirely (weights embed node readout agr), so
                        #: edge geometry can be ablated without that coupling.
                        #: [v2 Batch3] geometry_only uses REAL geometry-only
                        #: weights (distance decay + geometric alignment,
                        #: zero readout affinity); coupled is unchanged.
                        w_b = (wg
                               if edge_weight_mode == "geometry_only"
                               else min(float(ea.weight), float(eb.weight)))
                        w_comp = max(w_comp, w_b)
                    #: matched target with no B edge stays 0 -- a genuine
                    #: typed mismatch (A asserts continuity, B has none);
                    #: an edge with no salience (w_comp <= 0) carries no
                    #: signal at all and is skipped entirely.
                    #: [honesty note] the skip means the realised typed
                    #: score measures agreement GIVEN CO-PRESENCE of a
                    #: salient B edge -- absent/zero-salience edges are
                    #: NOT counted as disagreements.  co_present_frac =
                    #: n_edges / n_asserted records how much was skipped.
                    n_asserted += 1
                    #: [M70 Pack 1 / A5] the PURE-GEOMETRY conf pass is
                    #: gated on geometry-only co-presence (w_geom > 0) and
                    #: runs BEFORE the coupled w_comp skip, so it never
                    #: inherits the readout-coupled gate.
                    if w_geom > 0.0:
                        geom_tot[ch] += w_geom * best_geom
                        geom_ceil[ch] += w_geom
                        geom_n[ch] += 1
                    if w_comp <= 0.0:
                        #: [v2 fix] a matched target with NO B edge is a
                        #: genuine missing-edge event, never scored into
                        #: ``typed``: co_present_frac is the single
                        #: missing-edge signal in EVERY edge_weight_mode.
                        if count_missing_edges:
                            w_miss = float(ea.weight) if edge_weight_mode != "geometry_only" else geometry_only_weight(ea)
                            if w_miss > 0.0:
                                ceil += w_miss
                                n_edges += 1
                        continue
                    tot += w_comp * best
                    ceil += w_comp
                    n_edges += 1
                    kind_acc[ch][ea.kind] = (kind_acc[ch].get(ea.kind, 0.0)
                                             + w_comp)
                    if best_parts is not None:
                        n_evaluated += 1
                        edge_acc[ch]["bearing"] += best_parts["bearing"]
                        edge_acc[ch]["distance_ratio"] += best_parts["distance_ratio"]
                        edge_acc[ch]["extra"] += best_parts["extra"]
                    elif saw_cand:
                        #: [Audit] candidate B edges existed (w_comp > 0
                        #: above) but EVERY agreement was 0.0, so
                        #: best_parts stayed None and the edge silently
                        #: vanished from the edge_acc means.  Count it as
                        #: evaluated with literal 0.0 terms -- do NOT
                        #: populate edge_acc from an (incompatible-kind)
                        #: candidate's parts.
                        n_evaluated += 1
                        edge_acc[ch]["bearing"] += 0.0
                        edge_acc[ch]["distance_ratio"] += 0.0
                        edge_acc[ch]["extra"] += 0.0
            typed[ch] = tot / max(ceil, 1e-9)
            edge_n[ch] = n_edges
            edge_asserted[ch] = n_asserted
            edge_asserted_total[ch] = n_asserted_all
            edge_evaluated[ch] = n_evaluated
            if n_evaluated:
                for k in edge_acc[ch]:
                    edge_acc[ch][k] /= float(n_evaluated)

    #: [audit 1A] node readout similarity and typed edge agreement are
    #: COMBINED (never max()): max() discarded the typed term whenever it
    #: fell below the node term -- which was nearly always, since
    #: unmatched endpoints used to be counted as 0.  The blend weight is
    #: TOPO_LAMBDA scaled smoothly by comparable-edge support, so a
    #: channel with no usable edges scores on its node readout alone.
    #: [M13] arithmetic mean of complementary channel evidence (see
    #: ``comb`` for why this differs from the proposal-vote geometric).
    co_present = {ch: (edge_n[ch] / edge_asserted[ch]
                       if edge_asserted[ch] else 0.0)
                  for ch in CHANNELS}
    edge_terms = {ch: {"bearing": edge_acc[ch]["bearing"],
                       "distance_ratio": edge_acc[ch]["distance_ratio"],
                       "extra": edge_acc[ch]["extra"],
                       "co_present_frac": co_present[ch]}
                  for ch in CHANNELS}
    #: B1 per-edge-kind parameters use the dominant evaluated kind per
    #: channel (ties broken deterministically by kind name).
    kind_choice = {
        ch: (max(kind_acc[ch].items(), key=lambda kv: (kv[1], kv[0]))[0]
             if kind_acc[ch] else None)
        for ch in CHANNELS}
    #: [M70 Pack 1 / A5] PURE-GEOMETRY structure confidence (exposed as
    #: ``conf``): 0.5 * (mean geometry-only co-presence + mean geometry-only
    #: typed agreement), where both sides are accumulated with
    #: ``geometry_only_weight`` gating/weighting and ``bearing *
    #: distance_ratio`` agreement only.  ZERO node-readout influence, ZERO
    #: ``_extra_agreement`` readout keys, independent of edge_weight_mode.
    #: 0.5 (neutral) when no typed edges exist at all.
    #: [Build A3] conf is computed by an INDEPENDENT geometry-only matching
    #: pass -- never from the readout-driven correspondence below.
    _geo_stats = (_geometry_only_conf(pm_a, pm_b, geoms_a, geoms_b,
                                      kind_mode=kind_mode, return_stats=True)
                  if geoms_a is not None and geoms_b is not None else None)
    conf = (_geo_stats["conf"] if _geo_stats is not None else 0.5)
    #: [Build B1] leakage invariant: r_geom used for scoring/modulation
    #: comes from the independent geometry-only pass when typed edges are
    #: present, so scrambling node readouts cannot change it.  Fall back to
    #: the caller's alignment residual only when no geometry-only match
    #: exists (e.g. edge-free unit tests).
    if _geo_stats is not None and _geo_stats.get("n_pairs", 0) > 0:
        r_geom = float(_geo_stats["r_geom"])
    #: [v2 design fix / B1] structure modulation uses INDEPENDENT relational
    #: evidence (pure-geometry ``conf`` above -- never the node readouts it
    #: would modulate, and never readout-coupled edges).  Tolerance changes
    #: are shared per feature-group channel and shrink smoothly toward 1.0
    #: when matched support is low.  Raw ``node``/``topology`` stay intact.
    if vsim_active and vsim_mode == "structure_modulated":
        mod_support = float(len(pairs))
        mod_means = {ch: _pair_mean([
            VS.channel_similarity(za[ch][i], zb[ch][j], vsim, ch,
                                  confidence=conf, support=mod_support)
            for i, j in pairs], ch) for ch in CHANNELS}
    elif vsim_active:
        mod_means = dict(vnode)
    else:
        mod_means = means
    by_channel: Dict[str, float] = {}
    blended: Dict[str, float] = {}
    es_ch: Dict[str, float] = {}
    #: [Build A3] topology blend scaled by explicit residual reliability
    #: r_geom (not the old EDGE_SMOOTH = 10.0 edge-count proxy).
    for ch in CHANNELS:
        lam = (TOPO_LAMBDA * r_geom * edge_n[ch] / (edge_n[ch] + 1.0)
               if idx_a is not None and idx_b is not None else 0.0)
        if query_self is not None:
            w = query_self.edge_weights.get(ch, 1.0)
            lam = w * lam / (1.0 - lam + w * lam)
        if vsim_active:
            #: [v2 fix] ALL FOUR real geometry terms (bearing, distance_ratio,
            #: extra, co_present_frac) enter edge_similarity cleanly.  The
            #: composite ``typed`` agreement is NOT mislabeled as "extra".
            es = VS.edge_similarity(edge_terms[ch], vsim,
                                    kind=kind_choice[ch])
            es_ch[ch] = es
            blended[ch] = (1.0 - lam) * mod_means[ch] + lam * es
        else:
            es_ch[ch] = typed[ch]
            blended[ch] = (1.0 - lam) * means[ch] + lam * typed[ch]
        if coverage_llr is not None or unified_fusion:
            #: [Build F2] calibrated coverage enters additively in logit
            #: space after fusion (no multiplicative veto / hard floor).
            #: [Build L / #9] unified fusion likewise NEVER multiplies
            #: by coverage (even with no coverage curve supplied):
            #: coverage would double-count pair survival against the
            #: per-channel LLRs.
            by_channel[ch] = blended[ch]
        elif coverage_mode == "multiply":
            by_channel[ch] = blended[ch] * coverage
        else:
            #: [P0-6c] coverage is a SEPARATE reported term -- never
            #: multiplied into the similarity (still in the result dict)
            by_channel[ch] = blended[ch]
    weights = {ch: (vsim.channel_weights.get(ch, 1.0) if vsim_active else 1.0)
               * (query_self.channel_weights.get(ch, 1.0) if query_self else 1.0)
               for ch in CHANNELS}
    #: [Build F3b] a fully-abstained v2 COLOUR (``colour_pairs_n == 0``
    #: over non-empty pairs) carries NO evidence: exclude it from fusion
    #: entirely instead of dragging ``final`` down with a fabricated 0.0.
    #: ``by_channel["COLOUR"]`` / ``node["COLOUR"]`` stay 0.0 diagnostics;
    #: ``abstained_channels`` records the exclusion.  If every active
    #: channel abstains, ``final`` is 0.0 (never a divide by zero).
    abstained_channels: List[str] = []
    fuse_channels = list(active_channels)
    if (_is_v2 and pairs and colour_pairs_n == 0
            and "COLOUR" in fuse_channels):
        fuse_channels.remove("COLOUR")
        abstained_channels.append("COLOUR")
    unified_sum = None
    if not pairs or not fuse_channels:
        final = 0.0
    elif unified_fusion:
        #: [Build J / L4] unified single-multiplication fusion.  The
        #: legacy ``weights`` dict (vsim x query-self) and
        #: robust_fuse_channels are deliberately NOT consulted here:
        #: stacking them on top of model_prior*conf*combo would
        #: double-count the same channel evidence (non-stacking).
        if not channel_curves:
            raise ValueError(
                "unified_fusion requires per-channel LLR curves")
        unified_sum = _unified_channel_sum(
            by_channel, fuse_channels, channel_curves, combo_weights,
            model_prior, condition_confidence)
        final = float(1.0 / (1.0 + math.exp(
            -max(min(unified_sum, 60.0), -60.0))))
    elif vsim_active or query_self is not None:
        final = VS.robust_fuse_channels(
            {ch: by_channel[ch] for ch in fuse_channels}, weights, channel_fuse_mode=(channel_fuse_mode if vsim_active
                                                   else "linear"))
    else:
        final = float(np.mean([by_channel[ch] for ch in fuse_channels]))
    coverage_base = float(final)
    if unified_fusion:
        if unified_coverage and coverage_llr is not None \
                and unified_sum is not None:
            #: ablation only: coverage LLR as one additive term inside
            #: the unified sum (off = Part 1A-affected path bypassed).
            _logit = max(min(unified_sum, 60.0), -60.0) \
                + float(coverage_llr_weight) \
                * float(coverage_llr.score(coverage))
            final = float(1.0 / (1.0 + math.exp(
                -max(min(_logit, 60.0), -60.0))))
    elif coverage_llr is not None:
        #: additive calibrated coverage LLR in log domain; chance at 0
        #: [Build J / Part 1A] ``coverage_llr_weight`` temperature-scales
        #: the term (default 1.0 = legacy bit-identical).  The warm-gap
        #: trace showed the unweighted term flips 7/24 warm queries:
        #: warm positives lose surviving pairs to the dustbin while a
        #: dense false candidate crosses the fitted curve's high-
        #: coverage cliff (+1.06 logit at coverage >= ~0.86) -- an
        #: intended penalty miscalibrated under corruption, ablated
        #: here (weight 0) and bypassed by unified fusion.
        p_cov = min(max(float(final), 1e-6), 1.0 - 1e-6)
        logit = math.log(p_cov / (1.0 - p_cov)) \
            + float(coverage_llr_weight) * float(coverage_llr.score(coverage))
        final = float(1.0 / (1.0 + math.exp(-max(min(logit, 60.0), -60.0))))
    #: [root-cause fix] a severe STRUCTURE collapse (an upside-down /
    #: antipodal pose) must not be averaged away by three saturated generic
    #: channels: below STRUCT_FLOOR the combined score damps toward 0.4x
    #: (at struct = 0), so an inverted match cannot outscore an upright one
    #: on uniform smooth objects.
    #: [Finding P] the floor tests the PRE-coverage blend: coverage already
    #: lives in by_channel, so a pose-valid match at 50% coverage used to
    #: be damped as if its STRUCTURE had collapsed.
    #: [M70 Pack 1] ``use_struct_floor=False`` ablates the damp entirely
    #: (default True keeps the audited baseline byte-for-byte).
    struct = blended["STRUCTURE"]
    #: [Build L / #9] post-sigmoid modifiers (struct floor, motif boost)
    #: are BYPASSED under unified fusion — the unified sum is the final
    #: score by definition; re-modifying it would stack a second
    #: weighting on top of prior*conf*combo*LLR.
    if use_struct_floor and not unified_fusion \
            and "STRUCTURE" in active_channels and struct < STRUCT_FLOOR:
        #: [Build F] Legacy opt-in ONLY; default False so STRUCTURE cannot
        #: veto the other three channels down to 0.4x.
        final *= (0.4 + 0.6 * struct / STRUCT_FLOOR)
    #: [Build B2] optional fitted 3-Place motif evidence blended into the
    #: final score only (never overwrites raw node/topology evidence).
    _motif_s = float(np.clip(float(motif_score), 0.0, 1.0))
    _motif_w = float(np.clip(float(motif_weight), 0.0, 1.0))
    if _motif_s > 0.0 and _motif_w > 0.0 and not unified_fusion:
        #: bounded additive boost: a high motif score helps weak/ambiguous
        #: matches without lowering an already-perfect match.
        final = final + _motif_w * _motif_s * (1.0 - final)
    #: [M3] co_present_frac = positive-weight evaluated edges / endpoint-
    #: matched asserted A-edges. Assertions whose target endpoint is not
    #: matched are reported separately as edge_asserted_total minus
    #: edge_endpoint_matched. `edge_evaluated` exactly counts best_parts
    #: updates, the denominator of the diagnostic edge-geometry means.
    #: [v2.3 Block E] direct pairwise relational term between matched Place
    #: pairs: bearing consistency + distance ratio, WITHOUT needing any
    #: surviving typed B edge.
    rel = 0.0
    if a_matrix is not None and len(pairs) >= 2:
        pa_xy_r = np.asarray([p.anchor for p in pm_a.places],
                             dtype=np.float64)
        pb_xy_r = np.asarray([p.anchor for p in pm_b.places],
                             dtype=np.float64)
        if rel_holdout:
            if len(pairs) >= 6:
                fit_p = pairs[::2]
                eval_p = pairs[1::2]
                ii = np.asarray([p[0] for p in fit_p])
                jj = np.asarray([p[1] for p in fit_p])
                ca_h = np.median(pa_xy_r[ii], axis=0)
                X = np.hstack([pa_xy_r[ii] - ca_h, np.ones((len(ii), 1))])
                if np.linalg.matrix_rank(X) >= 3:
                    sol, *_ = np.linalg.lstsq(X, pb_xy_r[jj], rcond=None)
                    A_half = sol[:2, :].T
                    if np.isfinite(A_half).all() and float(np.linalg.det(A_half)) > 0.0:
                        rel = _relational_term(eval_p, pa_xy_r, pb_xy_r, A_half,
                                               max_pairs=rel_max_pairs, pool=rel_pool,
                                               use_warp=rel_use_warp)
                    else:
                        rel = 0.0
                else:
                    rel = 0.0
            else:
                rel = 0.0
        else:
            rel = _relational_term(pairs, pa_xy_r, pb_xy_r, a_matrix,
                                   max_pairs=rel_max_pairs, pool=rel_pool,
                                   use_warp=rel_use_warp)
    #: [v2.3 Block E] coverage-aware node/edge stats for calibration/evidence
    #: (raw node/topology stay untouched for backward diagnostics).
    node_cov = {ch: float(means[ch] * coverage) for ch in CHANNELS}
    topology_cov = {ch: float(typed[ch] * coverage) for ch in CHANNELS}
    out = {"by_channel": by_channel, "node": dict(means),
           "topology": typed, "edge_n": dict(edge_n),
           "edge_asserted": dict(edge_asserted),
           "edge_asserted_total": dict(edge_asserted_total),
           "edge_endpoint_matched": dict(edge_asserted),
           "edge_evaluated": dict(edge_evaluated),
           "co_present_frac": co_present,
           #: [Build A3] independent geometry-only confidence + explicit
           #: alignment-residual reliability (not edge-count EDGE_SMOOTH).
           "conf": float(conf),
           "r_geom": float(r_geom),
           "node_cov": node_cov, "topology_cov": topology_cov,
           "matched_pair_count": int(len(pairs)),
           "relational": float(rel),
           "coverage": coverage,            "combined": final,
           #: [Build F3 / #2] abstention diagnostics (v2 COLOUR)
           "colour_abstained_frac": colour_abstained_frac,
           "colour_pairs_n": colour_pairs_n,
           #: [Build F3b] channels excluded from fusion (fully abstained)
           "abstained_channels": list(abstained_channels),
           "fuse_channels": list(fuse_channels),
           "coverage_base": coverage_base,
           "coverage_llr_applied": bool(coverage_llr is not None),
           "coverage_mode": ("llr" if coverage_llr is not None else coverage_mode),
           "edge_weight_mode": edge_weight_mode,
           "kind_mode": kind_mode, "vsim_mode": vsim_mode,
           "kernel_mode": kernel_mode,
           "edge_terms": edge_terms,
           "repetition_weighting": bool(repetition_weighting),
           "query_weighting": bool(query_self is not None),
           "motif_score": _motif_s,
           "motif_weight": _motif_w,
           "modulated": bool(vsim_active
                            and vsim_mode == "structure_modulated"),
           #: [Build J / L4] unified-fusion audit fields (additive only)
           "unified_fusion": bool(unified_fusion),
           "unified_coverage": bool(unified_fusion and unified_coverage),
           "unified_sum": (None if unified_sum is None
                           else float(unified_sum)),
           "coverage_llr_weight": float(coverage_llr_weight)}
    if vsim_active:
        #: [v2] explicit vsim outputs (raw ``node``/``topology`` stay untouched
        #: for LLR calibration): unmodulated vsim node, tolerance-modulated
        #: vsim node (== unmodulated when mode is learned_static), and the
        #: edge-similarity scalar per channel.
        out["vsim_node"] = dict(vnode)
        out["vsim_node_mod"] = dict(mod_means)
        out["vsim_edge"] = dict(es_ch)
    if diagnostics:
        #: [v2] per-dimension READOUT mean squared z-difference on matched
        #: pairs -- the feature matrix the variable-similarity fitter needs
        #: for per-feature tolerances/weights.  Same pair set as ``node``.
        #: [v2.3 Block B] also exposes every MATCHED PLACE pair's per-dim
        #: dz^2 so the fitter/tuner can score mean_place mean_d exp(-dz^2/T),
        #: exactly matching runtime instead of exp(-mean(dz^2)/T).
        mse = {}
        pair_dz: Dict[str, List[List[float]]] = {}
        for ch in CHANNELS:
            if not pairs:
                mse[ch] = [0.0] * za[ch].shape[1]
                pair_dz[ch] = []
                continue
            #: [Build L / #3a] abstained-COLOUR pairs (~_pair_col_ok,
            #: v2 colour[7] > 0.5 on either side) carry saturated
            #: placeholder features ((1/0.05)^2 = 400 spikes, fake 0.0
            #: matches): exclude them from COLOUR feature_mse entirely
            #: so they cannot pollute the vsim_v2 fit.  Other channels
            #: keep every pair (abstention is COLOUR-only by design).
            _keep = list(range(len(pairs)))
            if ch == "COLOUR" and _is_v2 and _pair_col_ok.size == len(pairs):
                _keep = [k for k in range(len(pairs)) if _pair_col_ok[k]]
                if not _keep:
                    mse[ch] = [0.0] * za[ch].shape[1]
                    pair_dz[ch] = []
                    continue
            acc = np.zeros(za[ch].shape[1], dtype=np.float64)
            rows_ch: List[List[float]] = []
            for k in _keep:
                i, j = pairs[k]
                d = (za[ch][i] - zb[ch][j]) ** 2
                acc += d
                rows_ch.append([float(v) for v in d])
            mse[ch] = [float(v) for v in (acc / len(_keep))]
            pair_dz[ch] = rows_ch
        out["feature_mse"] = mse
        out["feature_mse_pairs"] = pair_dz
    return out


def _decompose(A: np.ndarray) -> Tuple[float, float, float]:
    """(rotation, sx, sy) from a 2x2 affine via the polar decomposition.

    [audit 1C] the axis scales come from ``sqrt(A^T A)`` (the symmetric
    polar factor), whose diagonal is the scale along A's OWN x/y axes --
    no SVD-descending-order swap and NO 90-degree rotation jump when the
    y-scale exceeds the x-scale (the old swap block misreported upright
    tall objects as ``rot = 90 degrees``).
    """
    U, S, Vt = np.linalg.svd(A)
    D = np.diag([1.0, 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0])
    R = U @ D @ Vt
    rot = math.atan2(R[1, 0], R[0, 0]) % TWO_PI
    P = Vt.T @ (S[:, None] * Vt)               # sqrt(A^T A), symmetric
    sx, sy = float(P[0, 0]), float(P[1, 1])
    if sx <= 0.0 or sy <= 0.0:                 # pragma: no cover
        sx, sy = max(sx, 1e-3), max(sy, 1e-3)
    return rot, max(sx, 1e-3), max(sy, 1e-3)


# --------------------------------------------------------------------------
# [AUDIT 4] typed continuity-geometry comparison (kind / bearing / distance
# ratio / weight / extra structure).  Never an untyped neighbour-ID set.
# --------------------------------------------------------------------------

def _kinds_compatible(kind_a: str, kind_b: str) -> bool:
    if kind_a == kind_b:
        return True
    fa = KIND_FAMILY.get(kind_a)
    return fa is not None and fa == KIND_FAMILY.get(kind_b)


def _bearing_agreement(bearing_a: float, bearing_b: float) -> float:
    """Wrapped angular agreement of frame-relative bearings.

    [audit 1A] Place-frame bearings are already rotation-invariant (the
    frame rotates with the place under a global rotation), so only the
    direct wrapped difference is compared.  The old ``min(d1, d2)`` with a
    ``bearing_a + rot`` shift was a loophole: a wrong bearing could pass by
    matching under the shifted convention.  [M2] the vestigial ``rot``
    parameter (explicitly unused since that fix) is removed.
    """
    d = abs(_wrap_signed_pi(bearing_a, bearing_b))
    return float(math.exp(-((d / BEARING_TOL) ** 2)))


def _ratio_agreement(dist_a: float, dist_b: float, ratio: float) -> float:
    """Continuous distance-ratio agreement: under the anisotropic pose a
    corresponding edge's normalized length scales by `ratio`
    (= g * extent_a / extent_b)."""
    if dist_a <= 0.0 or ratio <= 0.0:
        return 1.0
    r = float(dist_b) / (float(dist_a) * float(ratio))
    if r <= 0.0:
        return 0.0
    return float(math.exp(-((math.log(r) / RATIO_TOL) ** 2)))


def _relational_term(pairs, pa_xy: np.ndarray, pb_xy: np.ndarray,
                     a_matrix: np.ndarray,
                     max_pairs: Optional[int] = None,
                     pool: str = "mean",
                     use_warp: bool = True) -> float:
    """[v2.3 Block E / v2.3.1 / M70 Pack 1] Direct pairwise relational
    agreement of matched Place pairs ``(i, j) <-> (i', j')``: the warped A
    inter-Place vector must agree with the B inter-Place vector in bearing
    and distance ratio.  Uses only the matched correspondences themselves,
    never a surviving B typed edge, and never ``sim(u) * sim(v)`` (no
    double-dip on node readouts).  Vectorized over ALL pair-of-pairs.

    [Pack 1] knobs (defaults preserve the shipped semantics except the cap):
    * ``max_pairs=None`` (default) -- the FULL pair set.  The old default
      of 64 subsampled the distance-sorted list with ``np.linspace``,
      violating the shared-pair invariant (pair-of-pairs were dropped
      asymmetrically).  An explicit int opts back into that cap.
    * ``pool`` -- "mean" (shipped), "trimmed" (drop REL_TRIM_FRAC from each
      tail before the mean; suppresses O(m^2) outlier blow-up), or
      "median".
    * ``use_warp=True`` -- rotate A's inter-place vector by the fitted
      linear part R; False compares in the identity frame (clean A/B).
    """
    if pool not in REL_POOLS:
        raise ValueError("unknown pool %r (expected one of %r)"
                         % (pool, REL_POOLS))
    if max_pairs is not None and int(max_pairs) < 2:
        raise ValueError("max_pairs must be >= 2 or None, got %r"
                         % (max_pairs,))
    m = len(pairs)
    if m < 2:
        return 0.0
    if max_pairs is not None and m > int(max_pairs):
        idx = np.linspace(0, m - 1, int(max_pairs)).astype(int)
        pairs = [pairs[int(k)] for k in idx]
        m = len(pairs)
    R = np.asarray(a_matrix, dtype=np.float64)[:2, :2]
    if not use_warp:
        R = np.eye(2, dtype=np.float64)
    arr = np.asarray(pairs, dtype=int)
    u, v = np.triu_indices(m, 1)
    pa2 = pa_xy[arr[:, 0]]
    pb2 = pb_xy[arr[:, 1]]
    va = (pa2[v] - pa2[u]) @ R.T
    vb = pb2[v] - pb2[u]
    na = np.hypot(va[:, 0], va[:, 1])
    nb = np.hypot(vb[:, 0], vb[:, 1])
    ok = (na > 1e-9) & (nb > 1e-9)
    if not np.any(ok):
        return 0.0
    va, vb = va[ok], vb[ok]
    na, nb = na[ok], nb[ok]
    ba = np.arctan2(va[:, 1], va[:, 0])
    bb = np.arctan2(vb[:, 1], vb[:, 0])
    d = np.abs((bb - ba + math.pi) % TWO_PI - math.pi)
    bear = np.exp(-((d / BEARING_TOL) ** 2))
    ratio = np.exp(-((np.log(nb / na) / RATIO_TOL) ** 2))
    vals = bear * ratio
    if pool == "median":
        return float(np.median(vals))
    if pool == "trimmed":
        k = int(math.floor(REL_TRIM_FRAC * vals.size))
        if k <= 0:
            return float(np.mean(vals))
        sv = np.sort(vals)
        return float(np.mean(sv[k:sv.size - k]))
    return float(np.mean(vals))


def _extra_agreement(extra_a, extra_b) -> float:
    """Sign agreement on signed keys, tolerance-scaled closeness on magnitude
    keys; keys present on one side only are skipped.

    Accepts either mappings (tests / callers) or GeometryEdge.extra tuples
    without copying both sides into dicts.

    [Finding Q] zero shared keys never AWARDS a free 1.0:
    * both sides keyless -> 1.0 (genuinely nothing to compare: neutral skip);
    * evidence asserted on at least one side but nothing comparable on the
      other -> 0.0 (the extra structure cannot be confirmed)."""
    if not extra_a and not extra_b:
        return 1.0
    if not extra_a or not extra_b:
        return 0.0
    items_a = extra_a.items() if hasattr(extra_a, "items") else extra_a
    if hasattr(extra_b, "get"):
        get_b = extra_b.get
    else:
        db = _EXTRA_DICT_CACHE.get(extra_b)
        if db is None:
            # [Build Z9.5 F22] bounded cache (4096): evict the
            # oldest quarter instead of clearing everything
            # (pure memo -- results bit-identical either way).
            if len(_EXTRA_DICT_CACHE) >= 4096:
                for _old in list(_EXTRA_DICT_CACHE)[:1024]:
                    _EXTRA_DICT_CACHE.pop(_old, None)
            db = dict(extra_b)
            _EXTRA_DICT_CACHE[extra_b] = db
        get_b = db.get
    vals: List[float] = []
    for k, v in items_a:
        if k not in EXTRA_AGREEMENT_KEYS and k not in _EXTRA_FLAG_KEYS:
            continue  #: [Build F3 / #6] derived extras never compared
        w = get_b(k)
        if w is None:
            continue
        if k in _EXTRA_FLAG_KEYS and float(v) == 0.0 and float(w) == 0.0:
            continue  #: both-absent flag is not agreement evidence
        vf, wf = float(v), float(w)
        if k in ("d_opponent_a", "d_opponent_b"):
            if abs(vf) < OPPONENT_DEADBAND or abs(wf) < OPPONENT_DEADBAND:
                vals.append(0.5)
            else:
                vals.append(1.0 if (vf >= 0.0) == (wf >= 0.0) else 0.0)
        elif k in SIGNED_EDGE_KEYS:
            #: [Audit] a zero on either side is UNINFORMATIVE for the
            #: signed keys with a neutral value (bend_sign, and the
            #: border_own_i/j ownership sides just added above): 0.5
            #: instead of a hard sign verdict.
            if k in ("bend_sign", "border_own_i", "border_own_j") \
                    and (vf == 0.0 or wf == 0.0):
                vals.append(0.5)
            else:
                vals.append(1.0 if (vf >= 0.0) == (wf >= 0.0) else 0.0)
        else:
            tol = EDGE_MAGNITUDE_TOLS.get(k, 1.0)
            dv = vf - wf
            if k == "d_theta":
                #: [Audit] d_theta is an ANGLE (tol pi/4): wrap the
                #: difference circularly first, so -pi+eps vs pi-eps
                #: agree instead of reading as maximally different.
                dv = (dv + math.pi) % TWO_PI - math.pi
            vals.append(math.exp(-((dv / tol) ** 2)))
    if vals:
        return float(sum(vals) / len(vals))
    return 0.0


def _edge_affinity(kind_a: str, kind_b: str, kind_mode: str) -> float:
    if kind_mode == "soft":
        return float(kind_affinity(kind_a, kind_b))
    return 1.0 if _kinds_compatible(kind_a, kind_b) else 0.0


def _edge_parts(ea: GeometryEdge, eb: GeometryEdge, *,
                ratio: float, kind_mode: str = "strict") -> Dict[str, float]:
    """Component agreements of two typed edges: affinity, bearing,
    distance_ratio, extra, and their product ``agreement`` in [0, 1].

    [v2] separating the components lets ``_score`` expose the REAL per-term
    signals (bearing / distance_ratio / extra) for VS.edge_similarity instead
    of mislabeling the composite typed agreement as "extra".
    """
    aff = _edge_affinity(ea.kind, eb.kind, kind_mode)
    bearing = _bearing_agreement(ea.bearing, eb.bearing)
    dist = _ratio_agreement(ea.distance, eb.distance, ratio)
    extra = _extra_agreement(ea.extra, eb.extra)
    agreement = aff * bearing * dist * extra if aff > 0.0 else 0.0
    return {"affinity": float(aff), "bearing": float(bearing),
            "distance_ratio": float(dist), "extra": float(extra),
            "agreement": float(agreement)}


def _edge_agreement(ea: GeometryEdge, eb: GeometryEdge, *,
                    ratio: float, kind_mode: str = "strict") -> float:
    """[0, 1] agreement of two typed continuity edges: compatible kind,
    bearing consistency mod 2pi, continuous distance-ratio agreement, and
    the extra-structure terms.

    [P0-4] the ``min(w_a, w_b)`` salience product was REMOVED from here:
    the caller tracks it once per A-edge (``w_comp = max_eb min(w_a, w_b)``)
    and multiplies it into the realised sum, so a light B edge can no
    longer silently cap every candidate comparison before the best one is
    chosen."""
    aff = _edge_affinity(ea.kind, eb.kind, kind_mode)
    if aff <= 0.0:
        return 0.0
    return float(aff * _bearing_agreement(ea.bearing, eb.bearing)
                 * _ratio_agreement(ea.distance, eb.distance, ratio)
                 * _extra_agreement(ea.extra, eb.extra))


def _typed_indexes(geoms: Optional[Dict[str, ChannelGeometry]]):
    """channel -> (source place-id -> out-edges); endpoints are the string
    place IDs the contract pins (None-safe)."""
    if geoms is None:
        return None
    out: Dict[str, Dict[str, List[GeometryEdge]]] = {}
    for ch in CHANNELS:
        m: Dict[str, List[GeometryEdge]] = defaultdict(list)
        for e in geoms[ch].edges:
            m[e.a].append(e)
        out[ch] = m
    return out


def _typed_target_indexes(geoms: Optional[Dict[str, ChannelGeometry]]):
    """channel -> ((source, target) -> ordered B edges), so matching a
    typed A edge never scans every B edge leaving the same source."""
    if geoms is None:
        return None
    out: Dict[str, Dict[Tuple[str, str], List[GeometryEdge]]] = {}
    for ch in CHANNELS:
        m: Dict[Tuple[str, str], List[GeometryEdge]] = defaultdict(list)
        for e in geoms[ch].edges:
            m[(e.a, e.b)].append(e)
        out[ch] = m
    return out


def _pose_ratio(a_matrix: np.ndarray, pm_a: PlaceMap,
                pm_b: PlaceMap) -> Tuple[float, float]:
    """(rot, ratio): global rotation + expected normalized distance ratio
    dist_b/dist_a under the anisotropic pose (g * extent_a / extent_b)."""
    rot = _decompose(a_matrix)[0]
    sv = np.linalg.svd(a_matrix, compute_uv=False)
    g = float(0.5 * (sv[0] + sv[1]))
    ratio = max(g * pm_a.extent, 1e-9) / max(pm_b.extent, 1e-9)
    return rot, ratio

```

### `matching/m70/motifs.py:1-356`

```python
"""Build B2: 3-Place motifs (center + two neighbours) and recurrence weights.

A motif stores node types, the two typed edge kinds/channels, the relative
angle between the two neighbours and their distance ratio.  Matching uses
:mod:`matching.m70.variable_similarity` over those terms plus patch
appearance.  Recurrence weights are counted at most once per view and need
at least two fit views of the same label; single-view flukes get weight 0.
Motifs may join edges from different channels at one shared center Place.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import exp, isfinite, log, pi
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import CHANNELS, contracts as C
from matching.m70 import variable_similarity as VS

TWO_PI = 2.0 * pi
ANGLE_TOL = pi / 9.0
RATIO_TOL = 0.7
MOTIF_KEY_ANGLE_BINS = 12
MOTIF_KEY_RATIO_BINS = 4


def _wrap(x: float) -> float:
    return (x + pi) % TWO_PI - pi


def _canonical_pair(edge_a, edge_b):
    """Order two incident edges deterministically (never by Python id())."""
    def key(e):
        return (e["kind"], e["channel"], e["neighbor"], e["landmark"],
                round(e["bearing"], 9), round(e["distance"], 9))
    return (edge_a, edge_b) if key(edge_a) <= key(edge_b) else (edge_b, edge_a)


@dataclass(frozen=True)
class Motif:
    center_id: str
    center_landmark: str
    neighbor_landmarks: Tuple[str, str]
    kind_a: str
    kind_b: str
    channel_a: str
    channel_b: str
    angle: float
    distance_ratio: float
    channels: Tuple[str, ...]
    key: Tuple[Any, ...]
    center_readouts: Tuple[Tuple[float, ...], ...]

    def to_dict(self):
        return {
            "center_id": self.center_id, "center_landmark": self.center_landmark,
            "neighbor_landmarks": list(self.neighbor_landmarks),
            "kind_a": self.kind_a, "kind_b": self.kind_b,
            "channel_a": self.channel_a, "channel_b": self.channel_b,
            "angle": self.angle, "distance_ratio": self.distance_ratio,
            "channels": list(self.channels), "key": list(self.key),
        }


def _motif_key(center_landmark, landmarks, kind_a, kind_b, channels,
               angle, ratio):
    abin = int(round(angle / (pi / MOTIF_KEY_ANGLE_BINS))) % MOTIF_KEY_ANGLE_BINS
    rbin = int(round(float(np.clip(ratio, 0.0, 1.0)) *
                    MOTIF_KEY_RATIO_BINS))
    ch_pair = tuple(sorted(channels))
    kind_pair = tuple(sorted((kind_a, kind_b)))
    lm_pair = tuple(sorted(landmarks))
    return (center_landmark, lm_pair, kind_pair, ch_pair, abin, rbin)


def extract_motifs(pm: C.PlaceMap,
                   geoms: Optional[Mapping[str, C.ChannelGeometry]] = None,
                   *, max_edges_per_center: int = 8,
                   max_motifs_per_center: int = 24) -> Tuple[Motif, ...]:
    """Extract deterministic 3-Place motifs from shared channel geometries."""
    if max_edges_per_center < 2:
        raise ValueError("max_edges_per_center must be >= 2")
    if not geoms:
        return ()
    places = pm.by_id
    reads = pm.readout_by_id()
    incident = defaultdict(list)
    for ch in CHANNELS:
        g = geoms.get(ch)
        if g is None:
            continue
        for e in g.edges:
            if e.a not in places or e.b not in places:
                continue
            incident[e.a].append({
                "neighbor": e.b, "kind": str(e.kind), "channel": ch,
                "bearing": float(e.bearing) % TWO_PI,
                "distance": max(float(e.distance), 0.0),
                "landmark": places[e.b].landmark,
            })
            incident[e.b].append({
                "neighbor": e.a, "kind": str(e.kind), "channel": ch,
                #: [Audit] continuity stores bearing relative to the
                #: SOURCE place's frame (atan2 - framed[a]); expressing
                #: the reverse direction in e.b's frame needs the frame
                #: correction (world b->a = bearing + frame[a] + pi,
                #: minus frame[b]).  The forward entry above is already
                #: in e.a's frame and stays unchanged.
                "bearing": (float(e.bearing) + pi
                            + places[e.a].frame_angle
                            - places[e.b].frame_angle) % TWO_PI,
                "distance": max(float(e.distance), 0.0),
                "landmark": places[e.a].landmark,
            })
    out = []
    for cid in sorted(incident):
        p = places[cid]
        r = reads[cid]
        ro = tuple(tuple(float(v) for v in getattr(r, ch.lower()))
                   for ch in CHANNELS)
        items = sorted(incident[cid], key=lambda e: (
            e["kind"], e["channel"], e["neighbor"], e["landmark"],
            round(e["bearing"], 9), round(e["distance"], 9)))
        # keep the strongest first if a dense center has many edges: sort is
        # deterministic; prefer shorter distances for local structure.
        if len(items) > max_edges_per_center:
            items = sorted(items, key=lambda e: (
                round(e["distance"], 9), e["kind"], e["channel"],
                e["neighbor"]))[:max_edges_per_center]
            items = sorted(items, key=lambda e: (
                e["kind"], e["channel"], e["neighbor"], e["landmark"],
                round(e["bearing"], 9), round(e["distance"], 9)))
        motifs_here = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                ea, eb = _canonical_pair(items[i], items[j])
                #: [Audit] both entries pointing at the SAME neighbor
                #: (multi-channel duplicates of one geometric spoke)
                #: cannot form a 3-Place motif -- skip the degenerate
                #: same-neighbor pair instead of emitting angle~0 motifs.
                if ea["neighbor"] == eb["neighbor"]:
                    continue
                ang = abs(_wrap(ea["bearing"] - eb["bearing"]))
                if ang > pi:
                    ang = TWO_PI - ang
                d1, d2 = ea["distance"], eb["distance"]
                if d1 <= 1e-12 and d2 <= 1e-12:
                    ratio = 1.0
                elif d1 <= 1e-12 or d2 <= 1e-12:
                    ratio = 0.0
                else:
                    ratio = min(d1, d2) / max(d1, d2)
                channels = tuple(sorted(set((ea["channel"], eb["channel"]))))
                key = _motif_key(p.landmark, (ea["landmark"], eb["landmark"]),
                                 ea["kind"], eb["kind"], channels, ang, ratio)
                motifs_here.append(Motif(
                    center_id=cid, center_landmark=p.landmark,
                    neighbor_landmarks=(ea["landmark"], eb["landmark"]),
                    kind_a=ea["kind"], kind_b=eb["kind"],
                    channel_a=ea["channel"], channel_b=eb["channel"],
                    angle=float(ang), distance_ratio=float(ratio),
                    channels=channels, key=key, center_readouts=ro))
                if len(motifs_here) >= max_motifs_per_center:
                    break
            if len(motifs_here) >= max_motifs_per_center:
                break
        out.extend(motifs_here)
    return tuple(out)


def motif_similarity(m1: Motif, m2: Motif,
                     vsim: Optional[VS.VariableSimilarity] = None) -> float:
    """Match two motifs with variable-similarity over structural terms.

    75% structural (node types, edge kinds, channels, relative angle,
    distance ratio through VS.edge_similarity) + 25% patch appearance
    (VS.channel_similarity).  Structural matching dominates so perturbed
    patch appearance cannot erase a real recurring constellation.
    """
    params = vsim if vsim is not None else VS.default_params()
    d_ang = abs(_wrap(m1.angle - m2.angle))
    if d_ang > pi:
        d_ang = TWO_PI - d_ang
    ang_sim = float(exp(-((d_ang / ANGLE_TOL) ** 2)))
    r1 = max(float(m1.distance_ratio), 1e-6)
    r2 = max(float(m2.distance_ratio), 1e-6)
    ratio_sim = float(exp(-((log(r1 / r2) / RATIO_TOL) ** 2)))
    center_ok = 1.0 if m1.center_landmark == m2.center_landmark else 0.25
    nb_ok = (1.0 if sorted(m1.neighbor_landmarks) ==
             sorted(m2.neighbor_landmarks) else 0.5)
    kinds = 1.0 if sorted((m1.kind_a, m1.kind_b)) == sorted(
        (m2.kind_a, m2.kind_b)) else (0.5 if (
            m1.kind_a in (m2.kind_a, m2.kind_b) or
            m1.kind_b in (m2.kind_a, m2.kind_b)) else 0.0)
    cset1, cset2 = set(m1.channels), set(m2.channels)
    chan_sim = (len(cset1 & cset2) / max(len(cset1 | cset2), 1))
    terms = {
        "bearing": ang_sim,
        "distance_ratio": ratio_sim,
        "co_present_frac": 1.0,
        "extra": float(center_ok * nb_ok * kinds * chan_sim),
    }
    structural = VS.edge_similarity(terms, params)
    #: [Build F3 / #12] appearance over the descriptors' OWN version: v2
    #: center readouts use the v2 scales/temps atomic kernel (the v1
    #: fitted-profile path raises ValueError for v2 dims).  The old code
    #: swallowed that into appearance = 0.0 for EVERY v2 motif pair --
    #: a silent total-appearance loss.  Mixed v1/v2 pairs fail LOUD.
    dims1 = {ch: len(m1.center_readouts[k]) for k, ch in enumerate(CHANNELS)}
    dims2 = {ch: len(m2.center_readouts[k]) for k, ch in enumerate(CHANNELS)}
    v1 = C.descriptor_version_for_dims(dims1)
    v2 = C.descriptor_version_for_dims(dims2)
    if v1 != v2:
        raise ValueError(
            "motif_similarity descriptor version mismatch: %s vs %s"
            % (v1, v2))
    #: [Part 3] v1-only: the v2 scales/temps + COLOUR-abstention-NaN
    #: appearance branch died with the v2 descriptor (mixed-version
    #: pairs already fail loud above; v2 dims raise in
    #: descriptor_version_for_dims).
    app_vals = []
    for k, ch in enumerate(CHANNELS):
        app_vals.append(VS.channel_similarity(
            m1.center_readouts[k], m2.center_readouts[k], params, ch))
    finite_vals = [v for v in app_vals if np.isfinite(v)]
    appearance = float(np.mean(finite_vals)) if finite_vals else 0.0
    return float(np.clip(0.75 * structural + 0.25 * appearance, 0.0, 1.0))


@dataclass(frozen=True)
class MotifModel:
    """Recurrence weights fitted on the FIT split only."""
    weights: Mapping[Tuple[Any, ...], float]
    min_views: int = 2
    label_view_counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "label_view_counts",
                           MappingProxyType(dict(self.label_view_counts)))
        if self.min_views < 1:
            raise ValueError("min_views must be >= 1")
        for k, v in self.weights.items():
            if not isfinite(float(v)) or float(v) < 0.0 or float(v) > 1.0:
                raise ValueError("motif weight out of [0,1]")

    def to_dict(self):
        return {
            "schema": "m70-motif-model-v1",
            "min_views": int(self.min_views),
            "label_view_counts": dict(self.label_view_counts),
            "weights": {repr(k): float(v) for k, v in self.weights.items()},
        }

    @classmethod
    def fit(cls, views: Iterable[Any], *, min_views: int = 2,
            vsim: Optional[VS.VariableSimilarity] = None,
            max_edges_per_center: int = 8) -> "MotifModel":
        """Fit motif recurrence from fit-split labelled views.

        ``views`` yields ``(label, view_id, PlaceMap, geoms)`` or objects
        with attributes ``label, view_id, pm, geoms``.  A key counts at most
        once per view; a label needs >= min_views distinct fit views showing
        the key before it can get any boost.  Weight = label view rate minus
        other-label view rate (bounded [0,1]).
        """
        per_label_keys = defaultdict(lambda: defaultdict(set))
        label_counts = Counter()
        seen_view_labels = {}
        for item in views:
            if isinstance(item, Mapping):
                label = item["label"]
                view_id = item["view_id"]
                pm = item["pm"]
                geoms = item.get("geoms")
            elif isinstance(item, (tuple, list)):
                label, view_id, pm, geoms = item[0], item[1], item[2], item[3]
            else:
                label, view_id, pm, geoms = (item.label, item.view_id,
                                              item.pm, item.geoms)
            label, view_id = str(label), str(view_id)
            if (label, view_id) in seen_view_labels:
                raise ValueError("duplicate view in motif fit: %s/%s"
                                 % (label, view_id))
            seen_view_labels[(label, view_id)] = True
            label_counts[label] += 1
            motifs = extract_motifs(pm, geoms, max_edges_per_center=max_edges_per_center)
            for m in motifs:
                per_label_keys[label][m.key].add(view_id)
        total_views = sum(label_counts.values())
        weights = {}
        for label, keymap in per_label_keys.items():
            n_lab = label_counts[label]
            if n_lab <= 0:
                continue
            for key, vids in keymap.items():
                support = len(vids)
                if support < int(min_views):
                    continue
                other_support = sum(
                    len(per_label_keys[other].get(key, ()))
                    for other in per_label_keys if other != label)
                n_other = total_views - n_lab
                rate_lab = support / float(n_lab)
                rate_other = (other_support / float(n_other)
                              if n_other > 0 else 0.0)
                w = float(np.clip(rate_lab - rate_other, 0.0, 1.0))
                if w > 0.0:
                    weights[key] = max(weights.get(key, 0.0), w)
        return cls(weights=weights, min_views=int(min_views),
                   label_view_counts=label_counts)

    def match_score(self, query_motifs: Sequence[Motif],
                    candidate_motifs: Sequence[Motif], *,
                    threshold: float = 0.55,
                    vsim: Optional[VS.VariableSimilarity] = None,
                    pair_map: Optional[Mapping[str, str]] = None) -> float:
        """Mean best match across distinct query centers, including misses.

        When ``pair_map`` (query_place_id -> cand_place_id) is supplied, a
        query motif centered at ``q.center_id`` may only match a candidate
        motif centered at ``pair_map[q.center_id]`` (pose-consistent scoring).
        """
        if not self.weights or not query_motifs or not candidate_motifs:
            return 0.0
        if pair_map is not None and not pair_map:
            return 0.0
        weighted = []
        by_center = defaultdict(list)
        for c in candidate_motifs:
            w = float(self.weights.get(c.key, 0.0))
            if w > 0.0:
                weighted.append((c, w))
                by_center[c.center_id].append((c, w))
        if not weighted:
            return 0.0
        coverage = {}
        for q in query_motifs:
            best = 0.0
            if pair_map is not None:
                target_id = pair_map.get(q.center_id)
                cands = by_center.get(target_id, ()) if target_id is not None else ()
            else:
                cands = weighted
            for c, w in cands:
                sim = motif_similarity(q, c, vsim)
                if sim >= threshold:
                    best = max(best, w * sim)
            coverage[q.center_id] = max(coverage.get(q.center_id, 0.0), best)
        return float(np.clip(sum(coverage.values()) / len(coverage), 0.0, 1.0))

    def has_weight(self, motif: Motif) -> bool:
        return float(self.weights.get(motif.key, 0.0)) > 0.0

```

### `matching/m70/pipeline.py:1-574`

```python
"""Build B3: clean ordered wiring for the M70 retrieval/match pipeline.

Order is explicit and auditable:

1. ``retrieval``  -- coarse pre-gate / soft pooling selects candidate views.
2. ``query_weighting`` + ``bounded_knobs`` -- query-only self weights and a
   bounded, non-stacking knob decision.
3. ``bundle3d`` -- 3D Place bundles for stored multi-view objects; dorsal
   motion is gated to video/motion inputs only (skipped for still images).
4. ``salience`` + ``attention`` -- spatial salience map, attention circle,
   and optional ROI region passed to the shared correspondence.
5. ``matching`` -- ONE shared correspondence per view pair using fitted vsim,
   motifs, repetition sharing, and query-only weights.

No masks are read here.  Missing inputs abstain with an explicit reason.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import attention_wiring as AW
from matching.m70 import bounded_knobs as BK
from matching.m70 import contracts as CT
from matching.m70 import query_weighting as QW
from matching.m70 import retrieval as RT
from matching.m70 import salience as SAL
from matching.m70 import variable_similarity as VS
from matching.m70.correspondence import (
    NoCorrespondence, _unified_channel_sum, match_pair)
from matching.m70.recognition import ViewGraph


#: [Build J / L3] enrollment channel-weight bounds (same caps as the
#: query-weighting weights they replace in unified mode).
ENROLL_WEIGHT_MIN = 0.25
ENROLL_WEIGHT_MAX = 2.5


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class PipelineConfig:
    vsim: Optional[VS.VariableSimilarity] = None
    motif_model: Optional[Any] = None
    motif_weight: float = 0.25
    motif_max_edges: int = 8
    query_weighting: bool = True
    repetition_weighting: bool = True
    top_m: int = RT.PRE_GATE_TOP_M
    region: Optional[Tuple[float, float, float]] = None
    circle: Optional[Any] = None
    salience_image: Optional[np.ndarray] = None
    video: bool = False
    motion_field: Optional[Any] = None
    eye: Optional[Any] = None
    #: [Build J / L2+L4] calibrated LLR profile (per-channel curves +
    #: combo weights) consumed ONLY by the unified fusion path.
    llr_profile: Optional[Any] = None
    #: [Build J / L4] opt-in unified single-multiplication fusion:
    #: score = sum_ch model_prior*condition_confidence*combo_weight*LLR_ch.
    #: Legacy weighting (vsim x query weights x knob) is NOT stacked on
    #: top when this is on.  Default False = pre-J behaviour exactly.
    unified_fusion: bool = False
    #: [Build K / L4-fix] condition-confidence mode for the unified
    #: path: "cohort" (Build J legacy), "reliability_only" (K3a) or
    #: "smoothed_agreement" (K3b) -- see
    #: query_weighting.condition_confidence.  Consumed ONLY when
    #: unified_fusion is on; validated in run_query.
    condition_mode: str = "cohort"


def _score_rows_to_matrix(rows) -> np.ndarray:
    """Per-pair channel agreements -> (n, 4) array in CHANNELS order."""
    out = []
    for r in rows:
        if isinstance(r, Mapping):
            out.append([float(r.get(ch, 0.0)) for ch in QW.CHANNELS])
        else:
            out.append([float(v) for v in r])
    return np.asarray(out, dtype=np.float64).reshape(len(out), 4)


def _normalize_mean_one(weights: Mapping[str, float]) -> dict:
    """[Build K / L3-fix] Rescale a weight dict to mean exactly ~1.0.

    [Build O] exact bounded projection via ``query_weighting._cap``
    (water-filling to sum == n_channels): the old 2-pass divide-and-
    clip only converged to mean 1.0 when no bound was active.  An
    all-equal
    vector (the Build J saturation case: every channel clipped at the
    same cap, blended to an identical constant) carries NO
    differentiation evidence, so it returns the exact uniform model
    instead of a fake ``c != 1`` constant shared by all objects.
    """
    vals = np.array([float(weights.get(ch, 1.0)) for ch in QW.CHANNELS],
                    dtype=np.float64)
    if not np.isfinite(vals).all() or float(vals.std()) < 1e-9:
        return {ch: 1.0 for ch in QW.CHANNELS}
    _m = float(vals.mean())
    if not (math.isfinite(_m) and _m > 0.0):
        return {ch: 1.0 for ch in QW.CHANNELS}
    vals = QW._cap(vals, ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX,
                   target_sum=float(len(vals)))
    return {ch: float(vals[j]) for j, ch in enumerate(QW.CHANNELS)}


def fit_channel_weights_from_scores(pos_scores, neg_scores, *,
                                    prior=None, shrink_k: float = 8.0,
                                    mean_normalize: bool = True,
                                    enroll_mode: str = "tanh"
                                    ) -> dict:
    """[Build J / L3] Shrunk per-model channel weights from agreements.

    ``pos_scores``: per-pair channel agreements for SAME-object enrolled
    view pairs (enrolled multi-view consistency).  ``neg_scores``: same
    for hard negatives (different-object enrolled views).  Per channel:
    smoothed Cohen's d (same > cross) shrunk by ``n/(n+shrink_k)`` toward
    0, mapped ``w = 1 + gain*tanh(d_shrunk/2)`` with asymmetric gains
    (MAX-1 above, 1-MIN below; [Build O] saturates at the bounds
    without hard-pinning the tail -- ``enroll_mode="clip"`` reproduces
    the legacy ``clip(1 + d)`` exactly), then blended toward
    ``prior`` (default uniform 1.0; a category prior learned from OTHER
    enrolled objects may be passed) with blend ``s = shrink_k /
    (min(n_pos, n_neg) + shrink_k)``.  Zero-signal (no pos or no neg)
    returns the prior unchanged.  Pure math on caller-supplied scores:
    no query, no test labels, nothing to leak.

    [Build K / L3-fix] ``mean_normalize=True`` rescales the blended
    weights to per-object mean 1.0 via :func:`_normalize_mean_one` so
    a model whose discriminative channels all saturate is no longer
    indistinguishable from one whose weights merely sit at a higher
    overall level.  [Build L / #6] it is now the DEFAULT (bounds
    [ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX] always applied): no caller
    can accidentally produce unnormalized per-candidate logit
    temperatures; pass ``mean_normalize=False`` only to reproduce the
    legacy raw-clip behaviour.
    """
    if enroll_mode not in ("tanh", "clip"):
        raise ValueError("enroll_mode must be 'tanh' or 'clip', got %r"
                         % (enroll_mode,))
    prior_d = {ch: 1.0 for ch in QW.CHANNELS}
    if prior:
        for ch, v in prior.items():
            if str(ch) in prior_d:
                prior_d[str(ch)] = float(np.clip(
                    float(v), ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX))
    P = _score_rows_to_matrix(pos_scores)
    N = _score_rows_to_matrix(neg_scores)
    if len(P) == 0 or len(N) == 0:
        return dict(prior_d)
    n_tot = float(len(P) + len(N))
    shrink = n_tot / (n_tot + float(shrink_k))
    n_eff = float(min(len(P), len(N)))
    blend = float(shrink_k) / (n_eff + float(shrink_k))
    out = {}
    for j, ch in enumerate(QW.CHANNELS):
        ms, mc = float(P[:, j].mean()), float(N[:, j].mean())
        pooled = math.sqrt(0.5 * (float(P[:, j].var())
                                  + float(N[:, j].var()))) + 1e-6
        d = (ms - mc) / pooled * shrink
        #: [Build O] asymmetric tanh replaces the hard pre-clip:
        #: clip(1+d) pinned every |d| beyond the bound at the cap, so
        #: after blending + mean-normalization whole objects collapsed
        #: to the exact uniform model (the Build J/L3 saturation
        #: uniforms).  Tanh preserves strict ordering in the tail
        #: while saturating at [MIN, MAX] (gains MAX-1 / 1-MIN).
        if enroll_mode == "tanh":
            if d >= 9.0:
                w_raw = float(ENROLL_WEIGHT_MAX)
            elif d <= -9.0:
                w_raw = float(ENROLL_WEIGHT_MIN)
            elif d >= 0.0:
                w_raw = 1.0 + (ENROLL_WEIGHT_MAX - 1.0) * math.tanh(d / 2.0)
            else:
                w_raw = 1.0 + (1.0 - ENROLL_WEIGHT_MIN) * math.tanh(d / 2.0)
        else:
            w_raw = float(np.clip(1.0 + d, ENROLL_WEIGHT_MIN,
                                  ENROLL_WEIGHT_MAX))
        w = (1.0 - blend) * w_raw + blend * prior_d[ch]
        out[ch] = float(np.clip(w, ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX))
    if mean_normalize:
        out = _normalize_mean_one(out)
    return out


def _by_channel_scorer(ga, gb):
    """Default enrollment scorer: match_pair raw by_channel agreements."""
    try:
        res = match_pair(ga.places, gb.places, geoms_a=ga.channels,
                         geoms_b=gb.channels)
    except (NoCorrespondence, ValueError):
        return None
    return {ch: float(res["scores"]["by_channel"][ch])
            for ch in QW.CHANNELS}


def _evenly_cap(rows, cap):
    if cap is None or len(rows) <= int(cap):
        return rows
    idx = np.linspace(0, len(rows) - 1, int(cap)).round().astype(int)
    return [rows[i] for i in sorted(set(idx.tolist()))]


def fit_stored_object_weights(obj: StoredObject,
                              hard_negative_objects: Sequence[StoredObject],
                              *, prior=None, shrink_k: float = 8.0,
                              scorer=None, max_neg_pairs: int = 30,
                              max_pos_pairs: int = 45,
                              mean_normalize: bool = True,
                              counts_out: Optional[dict] = None
                              ) -> StoredObject:
    """[Build J / L3] Learn ``obj``'s 4 channel weights AT ENROLLMENT.

    Positives: obj's own enrolled view pairs (multi-view consistency).
    Negatives: obj views vs hard-negative objects' enrolled views
    (other ENROLLED gallery objects -- enrollment-time data only).
    ``scorer(a, b) -> {channel: agreement}`` defaults to match_pair's
    raw by_channel.  Pair lists are capped deterministically (evenly
    spaced).  Returns a NEW StoredObject with channel_weights set; the
    input is untouched (frozen).  By construction this function cannot
    read any query or test label -- its inputs are gallery objects.

    [Build K / L3-fix] ``mean_normalize=True`` forwards to
    :func:`fit_channel_weights_from_scores` (per-object mean-1.0
    rescaling).  ``counts_out`` (an optional mutable dict) receives the
    ACTUAL scored counts ``n_pos``/``n_neg`` (after scorer abstentions)
    plus the enumerated ``n_pos_pairs``/``n_neg_pairs`` so callers can
    audit that no object was fitted on a tiny pair count -- e.g. build
    enrollment objects with more enrolled views (multi-view rings)
    instead of the 3-view minimum that saturated Build J's L3.
    """
    sc = scorer if scorer is not None else _by_channel_scorer
    views = list(obj.views)
    pos_pairs = [(views[i], views[j])
                 for i in range(len(views)) for j in range(i + 1, len(views))]
    pos_pairs = _evenly_cap(pos_pairs, max_pos_pairs)
    neg_pairs = [(a, b) for a in views
                 for other in hard_negative_objects for b in other.views]
    neg_pairs = _evenly_cap(neg_pairs, max_neg_pairs)
    pos = [s for s in (sc(a, b) for a, b in pos_pairs) if s is not None]
    neg = [s for s in (sc(a, b) for a, b in neg_pairs) if s is not None]
    if counts_out is not None:
        counts_out.update(n_pos=int(len(pos)), n_neg=int(len(neg)),
                          n_pos_pairs=int(len(pos_pairs)),
                          n_neg_pairs=int(len(neg_pairs)))
    weights = fit_channel_weights_from_scores(pos, neg, prior=prior,
                                              shrink_k=shrink_k,
                                              mean_normalize=mean_normalize)
    return replace(obj, channel_weights=weights)


def run_query(query: ViewGraph,
              stored: Sequence[StoredObject],
              config: PipelineConfig = PipelineConfig()) -> dict:
    """Run one query through retrieval -> weighting -> 3D -> attention -> match."""
    stages = []
    cand_refs = []
    cand_pms = []
    for obj in stored:
        for v in obj.views:
            cand_refs.append((obj, v))
            cand_pms.append(v.places)
    if not cand_pms:
        raise ValueError("stored gallery is empty")
    if config.unified_fusion and config.llr_profile is None:
        raise ValueError(
            "unified_fusion requires PipelineConfig.llr_profile with "
            "per-channel curves")
    if config.condition_mode not in ("cohort", "reliability_only",
                                     "smoothed_agreement"):
        raise ValueError("unknown condition_mode %r"
                         % (config.condition_mode,))

    # ---- 1. retrieval: coarse pre-gate (with circle if caller supplied one)
    top_idx, retrieval_scores = AW.coarse_gate_with_circle(
        query.places, cand_pms, circle=config.circle, region=config.region,
        top_m=config.top_m)
    stages.append({"stage": "retrieval", "top": [int(i) for i in top_idx],
                   "n_candidates": len(cand_pms)})

    # ---- 2. query-only weighting + bounded knob (never peeks at target)
    qweights = QW.query_self_weights(query.places, query.channels)
    rel = qweights.reliability
    order_ch = sorted(rel, key=lambda c: (-float(rel[c]), c))
    mod_ch = order_ch[0]
    sec_ch = order_ch[1] if len(order_ch) > 1 else None
    #: [Build O] the vsim=None fallback takes the QUERY's descriptor
    #: version (active_params() defaults to v1 -- wrong dims/gain on
    #: v2 queries).
    params = config.vsim if config.vsim is not None else VS.active_params(
        descriptor_version=CT.descriptor_version_of_readouts(
            query.places.readouts))
    already = (params.mode == "structure_modulated")
    confidence = float(np.mean(list(rel.values())))
    secondary = (BK.SecondaryEvidence(sec_ch, float(rel[sec_ch]), modulated=False)
                 if sec_ch is not None else None)
    knob = BK.decide_knob(confidence, modulated_channel=mod_ch,
                          secondary_cue_channel=sec_ch,
                          secondary_cue_score=secondary,
                          secondary_threshold=0.0,
                          params=params, already_modulated=already,
                          require_unmodulated=False)
    cond_conf = None
    _knob_scales = None
    _unified_stage = None
    if config.unified_fusion:
        #: [Build J / L4] NON-STACKING: the legacy knob mutation of
        #: qweights.channel_weights is BYPASSED.  Per-channel bounded
        #: scales (decide_channel_scales, anti-stacking guard intact)
        #: fold into condition_confidence instead -- the single place
        #: query-side confidence enters the unified sum.
        #: [Build O audit] STRUCTURE-only guard stands: vsim's
        #: structure_modulated tolerance scaling is driven by the
        #: geometry confidence (structural signal), so re-scaling
        #: STRUCTURE by its own reliability would double-count that
        #: signal; other channels' reliability is independent.
        _already = (frozenset({"STRUCTURE"})
                    if (already and config.vsim is not None)
                    else frozenset())
        _dec = BK.decide_channel_scales(
            dict(rel), params=params, already_modulated=_already)
        _knob_scales = {ch: float(d.scale) for ch, d in _dec.items()}
        #: [Build L / #7] condition_confidence is computed in the
        #: matching stage from a SINGLE pass-1 match_pair per
        #: candidate (cohort LLRs from pass-1 by_channel), then the
        #: unified sum is scored once from those stored terms — no
        #: second match_pair call, and config.condition_mode is
        #: forwarded faithfully (never silently cohort).  The stage
        #: dict is appended NOW (stage order preserved) and its
        #: confidence/cohort entries filled in during matching.
        _unified_stage = {"stage": "query_weighting_bounded_knobs",
                          "query_weights": qweights.to_dict(),
                          "knob_scale": float(knob.scale),
                          "knob_accepted": bool(knob.accepted),
                          "knob_reason": knob.reason,
                          "unified_fusion": True,
                          "condition_mode": config.condition_mode,
                          "knob_bypassed": True,
                          "channel_knob_scales": dict(_knob_scales),
                          "channel_knob_reasons": {
                              ch: d.reason for ch, d in _dec.items()}}
        stages.append(_unified_stage)
    else:
        if knob.accepted and knob.scale != 1.0:
            cw = dict(qweights.channel_weights)
            cw[mod_ch] = float(np.clip(cw[mod_ch] * knob.scale, 0.25, 2.5))
            qweights = replace(qweights, channel_weights=cw)
        stages.append({"stage": "query_weighting_bounded_knobs",
                       "query_weights": qweights.to_dict(),
                       "knob_scale": float(knob.scale),
                       "knob_accepted": bool(knob.accepted),
                       "knob_reason": knob.reason})

    # ---- 3. 3D bundle for stored multi-view objects; dorsal video-only
    top_objects = []
    seen_obj = set()
    for idx in top_idx:
        obj = cand_refs[int(idx)][0]
        if obj.object_id not in seen_obj:
            seen_obj.add(obj.object_id)
            top_objects.append(obj)
    bundles = []
    for obj in top_objects:
        if len(obj.views) < 2:
            continue
        src_views = tuple(v.places.view_id for v in obj.views)
        for v in obj.views:
            bundles.extend(AW.place_bundles(
                v.places, provenance=(f"object:{obj.object_id}",),
                source_views=src_views))
    dorsal_state = {"used": False, "reason": "still_image_no_dorsal"}
    if config.video and config.motion_field is not None:
        from matching.m70 import dorsal
        scene = dorsal.analyze(query.places, config.motion_field)
        dorsal_state = {"used": True, "reason": "video_motion_path",
                        "scene": scene}
    elif config.video:
        dorsal_state = {"used": False, "reason": "video_without_motion_field"}
    stages.append({"stage": "bundle3d",
                   "n_bundles": len(bundles),
                   "multi_view_objects": [o.object_id for o in top_objects
                                          if len(o.views) >= 2],
                   "dorsal": {k: v for k, v in dorsal_state.items()
                              if k != "scene"}})

    # ---- 4. salience + attention
    circles = ()
    region = config.region
    if config.circle is not None:
        circles = (config.circle,)
        if region is None:
            region = AW.circle_region(config.circle)
    elif config.salience_image is not None:
        smap = SAL.build_salience_map(config.salience_image)
        circles = SAL.propose_circles(smap)
        if circles and region is None:
            region = AW.circle_region(circles[0])
    stages.append({"stage": "salience_attention",
                   "n_circles": len(circles),
                   "region": list(region) if region is not None else None})

    # ---- 5. ONE shared correspondence per surviving view pair
    per_view = []
    per_object = {}
    if config.unified_fusion:
        #: [Build L / #7] SINGLE pass-1 match_pair per candidate
        #: (llr_profile attached so pairs/by_channel are identical to
        #: the unified call; its legacy combined is DISCARDED),
        #: cohort LLRs from pass-1 by_channel, ONE condition_confidence
        #: (config.condition_mode forwarded — reliability_only /
        #: smoothed_agreement survive intact), then the unified sum
        #: scored once from the stored pass-1 terms.  Strict
        #: non-stacking: prior*conf*combo*LLR is the only weighting.
        _pass1 = []
        _cohort_rows = []
        for idx in top_idx:
            obj, v = cand_refs[int(idx)]
            try:
                res1 = match_pair(
                    query.places, v.places, geoms_a=query.channels,
                    geoms_b=v.channels, region_a=region, region_b=None,
                    vsim=config.vsim,
                    motif_model=config.motif_model,
                    motif_weight=config.motif_weight,
                    motif_max_edges=config.motif_max_edges,
                    query_weighting=config.query_weighting,
                    query_self=qweights if config.query_weighting else None,
                    repetition_weighting=config.repetition_weighting,
                    llr_profile=config.llr_profile,
                    unified_fusion=False)
            except NoCorrespondence:
                #: [Build P] abstained candidate (no correspondence
                #: family survived): missing evidence downstream,
                #: never a crash of run_query.
                res1 = None
            _pass1.append((obj, v, res1))
            if res1 is None:
                _cohort_rows.append({})
                continue
            _sc1 = res1["scores"]
            _bc1 = _sc1.get("by_channel") or {}
            #: [Build O] absent channels propagate as None (absent
            #: evidence), never a fabricated 0.0 agreement; the cohort
            #: matrix masks them per channel instead of dropping rows.
            _cohort_rows.append({
                ch: (float(config.llr_profile.channel_llr(
                        ch, float(_bc1[ch])))
                     if _bc1.get(ch) is not None else None)
                for ch in _sc1.get("fuse_channels", ())})
        cond_conf = QW.condition_confidence(
            dict(rel), cohort_llrs=_cohort_rows,
            knob_scales=_knob_scales, mode=config.condition_mode)
        if _unified_stage is not None:
            _unified_stage["condition_confidence"] = dict(cond_conf)
            _unified_stage["cohort_n"] = int(len(_cohort_rows))
        _curves = getattr(config.llr_profile, "channels", {}) or {}
        _combo = getattr(config.llr_profile, "combo_weights", {}) or {}
        for obj, v, res1 in _pass1:
            if res1 is None:
                #: [Build P] pass-1 abstention: combined evidence 0.0.
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": 0.0,
                                 "motif_score": 0.0,
                                 "query_weights": None,
                                 "no_correspondence": True})
                per_object.setdefault(obj.object_id, []).append(0.0)
                continue
            _sc1 = res1["scores"]
            if "by_channel" not in _sc1:
                #: degenerate/abstain scores without channel terms:
                #: keep the legacy combined verbatim (never fabricate).
                sc = float(_sc1.get("combined", 0.0))
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": sc,
                                 "motif_score": float(res1.get("motif_score", 0.0)),
                                 "query_weights": res1.get("query_weights")})
                per_object.setdefault(obj.object_id, []).append(sc)
                continue
            _sum = _unified_channel_sum(
                _sc1["by_channel"], _sc1.get("fuse_channels", ()),
                _curves, _combo, obj.channel_weights, cond_conf)
            sc = float(1.0 / (1.0 + math.exp(-max(min(_sum, 60.0), -60.0))))
            per_view.append({"object_id": obj.object_id,
                             "view_id": v.places.view_id,
                             "combined": sc,
                             "motif_score": float(res1.get("motif_score", 0.0)),
                             "query_weights": res1.get("query_weights")})
            per_object.setdefault(obj.object_id, []).append(sc)
    else:
        for idx in top_idx:
            obj, v = cand_refs[int(idx)]
            try:
                res = match_pair(
                    query.places, v.places, geoms_a=query.channels,
                    geoms_b=v.channels, region_a=region, region_b=None,
                    vsim=config.vsim,
                    motif_model=config.motif_model,
                    motif_weight=config.motif_weight,
                    motif_max_edges=config.motif_max_edges,
                    query_weighting=config.query_weighting,
                    query_self=qweights if config.query_weighting else None,
                    repetition_weighting=config.repetition_weighting,
                    unified_fusion=False, model_channel_weights=None,
                    condition_confidence=None)
            except NoCorrespondence:
                #: [Build P] abstained candidate: missing evidence,
                #: never a crash of run_query.
                res = None
            if res is None:
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": 0.0,
                                 "motif_score": 0.0,
                                 "query_weights": None,
                                 "no_correspondence": True})
                per_object.setdefault(obj.object_id, []).append(0.0)
                continue
            sc = float(res["scores"]["combined"])
            per_view.append({"object_id": obj.object_id,
                             "view_id": v.places.view_id,
                             "combined": sc,
                             "motif_score": float(res.get("motif_score", 0.0)),
                             "query_weights": res.get("query_weights")})
            per_object.setdefault(obj.object_id, []).append(sc)
    pooled = {oid: float(RT.soft_pool(vals)) for oid, vals in per_object.items()}
    ranking = sorted(pooled, key=lambda oid: (-round(pooled[oid], 12), oid))
    stages.append({"stage": "matching", "n_pairs": len(per_view)})
    return {
        "stages": stages,
        "stage_order": [s["stage"] for s in stages],
        "retrieval_scores": retrieval_scores,
        "query_weights": qweights,
        "bundles": tuple(bundles),
        "dorsal": dorsal_state,
        "attention_circles": circles,
        "region": region,
        "views": per_view,
        "object_scores": pooled,
        "ranking": ranking,
        "best_object_id": ranking[0] if ranking else None,
    }

```
