### `attention_memory/provisional_seeds.py:77-305` — def `provisional_seed_points`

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
                    # [Stage6b cleanup] both arms of the old
                    # len>=3 if/else assigned _strong (dead
                    # branch): the enclosure-supported subset
                    # unconditionally replaces the motion set
                    # here -- when it has <3 points the fg /
                    # rescue / last-resort fallbacks below engage
                    # (the legacy motion set survives as
                    # _motion_pts, restored at the last resort).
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
                #: [Stage6b proof] ranking ALL finite rows here
                #: (no ~_bgv exclusion, unlike _sel/_rows above) is
                #: DELIBERATE, not an oversight: the Commit-3
                #: minority union exists precisely because still
                #: body tracks ride the dominant background motion
                #: and are labelled bg -- excluding _bgv rows here
                #: would remove exactly the points the union is
                #: meant to rescue (cat1 t15 still body).  The
                #: _n_strong count below uses the same all-rows
                #: universe so the <1/3 trigger compares like with
                #: like; the seed filter + flood gate downstream
                #: re-judge every unioned point.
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
                    # [Stage3/N5] unique-count the fg selection for
                    # the trigger below: _pts_p rows carry duplicated
                    # track rows (raw/unique 1.44-1.65x measured, cat5)
                    # while _n_strong was already I4-corrected to
                    # unique points -- comparing rows*3 against unique
                    # suppressed the minority union whenever the fg
                    # selection was duplication-heavy (probe: 40 rows /
                    # 10 unique fg pts vs 90 unique strong rows never
                    # fired; unique 10*3 < 90 fires).
                    _n_pts_u = len({(round(float(_r[0]), 6),
                                     round(float(_r[1]), 6))
                                    for _r in _pts_p})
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
                            and _n_pts_u * 3 < _n_strong:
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

### `channels_placemap/continuity.py:349-999` — def `build_channel_geometries`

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
    from channels_placemap.placemap_readouts import _polarity_and_coherence, smoothed_grey_grad
    from channels_placemap.placemap_v2_precompute import _view_precompute, colour_fields

    fields = frontend.load_fields(path) if view_fields is None else view_fields
    img, field = fields.image, fields.dense
    #: [1A.2] DenseNode positions/theta no longer feed near_th/near_coh
    #: (chromatic-contaminated); the log-lum pair below replaces them.

    #: [AUDIT 3] tangents read the SAME scale-proportional smoothed grey the
    #: map builder's gradients/Hessians use (no 1-px noise).
    grey, _sm, gx, gy, _mag = smoothed_grey_grad(img, pm.support_radius)
    #: [Commit B/F6] trust the build-time stored verdict: a stored
    #: 'border_illuminant' means the view gate passed at build time.
    L_map, A_map, B_map = colour_fields(
        img, pm.colour_constancy,
        uniform_gate=(True if pm.colour_constancy == "border_illuminant"
                      else None))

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
    place_E = np.zeros(n)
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
        place_E[i] = _pe
        if _pe >= F25_TENSOR_E_MIN:
            tang[i] = _pt
            coh_place[i] = _pc_oh
        else:
            #: [Commit F25] pooled tensor abstains below the absolute
            #: energy floor: zero the polarity-fallback coherence too
            #: (no coherence claim from noise energy; the single-pixel
            #: tangent fallback remains for flag-cue turns only).
            coh_place[i] = 0.0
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
        #: [Commit F25] absolute anchor-energy floor (was 1e-12 on
        #: mag^2: flat-noise anchors passed with random directions);
        #: below it the window-polarity fallback (S2.2-9) applies.
        if mag2_lum > F25_ANCHOR_MAG2_MIN:
            near_th[i] = math.atan2(gyv, gxv) % math.pi
        elif _pol_i is not None:
            near_th[i] = float(_pol_i) % math.pi
        near_coh[i] = float(_coh_i)

    #: [Commit F25] per-view low-quartile MAD noise floor: sigma_e is
    #: the mean summed pixel energy over the frame's lowest-energy
    #: quartile (the quietest pixels carry the sensor-noise estimate;
    #: textured views keep sigma_e ~ 0 because their quiet quartile is
    #: genuinely flat, so only the absolute floor binds there).
    _epix = (_pc["gx_lg"] ** 2 + _pc["gy_lg"] ** 2
             + _pc["gx_o1"] ** 2 + _pc["gy_o1"] ** 2
             + _pc["gx_o2"] ** 2 + _pc["gy_o2"] ** 2)
    if _epix.size:
        _q25 = float(np.percentile(_epix, 25.0))
        _sigma_e = float(_epix[_epix <= _q25].mean())
    else:                                                  # pragma: no cover
        _sigma_e = 0.0
    _flat_e_max = max(F25_TENSOR_E_MIN,
                      min(F25_MAD_MULT * _sigma_e, F25_MAD_E_CEIL))
    flat_places = place_E <= _flat_e_max
    #: [Post-H fixup] view-level flat fraction: when (nearly) every
    #: place is flat the view is degenerate noise and the F25 gates
    #: stay absolute; on a mixed view (a real object with flat
    #: interiors) the STRUCTURE geometry kinds must still emit for
    #: flat-region pairs -- their weights derive from anchor geometry
    #: (r, theta, gap), not from Lab/texture MAD noise, and gating
    #: them wiped adjacency/radial_layout on the cat videos.
    _flat_frac = float(flat_places.mean()) if n else 0.0
    #: [Post-H fixup] scale-relative adjacency threshold.  The legacy
    #: absolute gate gap_n <= 0.35 assumed anchor spacing well under
    #: half a support radius; with the current min-separation ladder
    #: the nearest-neighbour floor sits at ~0.40 gap_n on the cat
    #: videos, so adjacency could never emit (0 rows on cat5/white).
    #: "Adjacent" means immediate spatial neighbours: 1.5x the
    #: view's median nearest-neighbour gap (floored at the legacy
    #: 0.35, capped at one support radius).
    _adj_gap_max = 0.35
    if n > 1:
        _dnn = np.hypot(anchors[:, None, 0] - anchors[None, :, 0],
                        anchors[:, None, 1] - anchors[None, :, 1])
        np.fill_diagonal(_dnn, np.inf)
        _nn_med = float(np.median(_dnn.min(axis=1))) / float(supports)
        _adj_gap_max = min(1.0, max(0.35, 1.5 * _nn_med))
    if flat_places.any():
        coh_place[flat_places] = 0.0

    import contracts.contracts as CT
    descriptor_version = CT.descriptor_version_of_readouts(pm.readouts)
    #: [Part 3] v1-only: descriptor_version is validated by
    #: descriptor_version_of_readouts (v2 readouts now raise there).
    z_bnd = _normed(pm.readouts, "BOUNDARY", descriptor_version)
    z_col = _normed(pm.readouts, "COLOUR", descriptor_version)
    z_srf = _normed(pm.readouts, "SURFACE", descriptor_version)
    z_str = _normed(pm.readouts, "STRUCTURE", descriptor_version)
    #: [Commit B/F4] REAL colour abstention (was an all-False stub):
    #: a Place whose support disk is < 50% colour-valid (clipped /
    #: shadow / beyond the illuminant gate) carries no trustworthy
    #: colour measurement, so _emit_colour/_agr abstain on pairs
    #: touching it instead of comparing fabricated Lab values.
    #: valid_col is the same strict mask the map builder used.
    abst = np.zeros(n, dtype=bool)
    _vc_abst = _pc.get("valid_col") if isinstance(_pc, dict) else None
    if _vc_abst is not None:
        _vc_abst = np.asarray(_vc_abst, dtype=bool)
        _r_abst = max(1, int(round(float(supports))))
        for _ai, (_ax, _ay) in enumerate(anchors):
            _ix = int(round(np.clip(_ax, 0, gw - 1)))
            _iy = int(round(np.clip(_ay, 0, gh - 1)))
            _box = _vc_abst[max(0, _iy - _r_abst):_iy + _r_abst + 1,
                            max(0, _ix - _r_abst):_ix + _r_abst + 1]
            if _box.size == 0 or float(_box.mean()) < 0.5:
                abst[_ai] = True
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
    #: [Commit E/F21] per-place owner-direction vectors (Place field;
    #: (0,0) absent sentinel on legacy maps).
    own_vec = np.asarray([getattr(p, "border_own_vec", (0.0, 0.0))
                          for p in pm.places], dtype=np.float64)
    if own_vec.ndim != 2 or own_vec.shape[1] < 2:
        own_vec = np.zeros((n, 2), dtype=np.float64)
    t_junc = np.asarray([r.boundary[28] if len(r.boundary) > 28 else 0.0
                         for r in pm.readouts], dtype=np.float64)
    vertex_junc = np.asarray([r.boundary[29] if len(r.boundary) > 29 else 0.0
                              for r in pm.readouts], dtype=np.float64)
    term = np.asarray([r.boundary[30] if len(r.boundary) > 30 else 0.0
                       for r in pm.readouts], dtype=np.float64)
    z_by_ch = {"BOUNDARY": z_bnd, "COLOUR": z_col,
                "SURFACE": z_srf, "STRUCTURE": z_str}
    #: [Commit F/F9] per-channel validity matrices ([n x full-width]
    #: bool, aligned with z_by_ch BEFORE feature slicing) from the
    #: emitted per-slot masks; a channel is None when NO readout
    #: carries masks (legacy maps keep the row-abstain path only).
    #: Missing/short masks count as all-valid rows (legacy
    #: synthetic/sidecar readouts).
    def _valid_matrix(_ch):
        _rows = [getattr(_r, _ch.lower() + "_valid", None)
                 for _r in pm.readouts]
        if all(_v is None for _v in _rows):
            return None
        _w = int(z_by_ch[_ch].shape[1])
        _m = np.ones((n, _w), dtype=bool)
        for _i, _v in enumerate(_rows):
            if _v is not None and len(_v) == _w:
                _m[_i] = np.asarray(_v, dtype=bool)
        return _m

    valid_by_ch = {ch: _valid_matrix(ch) for ch in CHANNELS}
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
        #: sit far below the global p75.  Cap the threshold at a LOCAL
        #: scale: 3x the median dE of spatial-neighbour pairs.
        #: [Commit F26] the cap floor is COLOUR_STEP_MIN_LAB (8.0, the
        #: documented absolute minimum above), reconciling the former
        #: hardcoded 5.0 which let the local path undercut the floor
        #: the global path enforces; sub-8 dE "steps" remain
        #: sub-threshold by design (uniform views still emit zero).
        #: [Commit F26] SURFACE caps mirror the COLOUR rule exactly
        #: (was global-p75 only): same LOCAL_K neighbour samples,
        #: 3x local median, floored at the channel's documented
        #: absolute minimum; SURFACE has no abstain mask [Build O],
        #: so its local samples are unfiltered.
        _loc_d = []
        _loc_r = []
        _loc_a = []
        for _i in range(n):
            _d = np.hypot(anchors[:, 0] - anchors[_i, 0],
                          anchors[:, 1] - anchors[_i, 1])
            _nbrs = [int(_j) for _j in
                     np.argsort(_d, kind="stable")[1:1 + LOCAL_K]]
            _i_abst = len(abst) == n and bool(abst[_i])
            for _j in _nbrs:
                _loc_r.append(abs(float(rough[_i] - rough[_j])))
                _loc_a.append(abs(float(act[_i] - act[_j])))
                if _i_abst or (len(abst) == n and bool(abst[_j])):
                    continue
                _loc_d.append(float(np.linalg.norm(labs[_i] - labs[_j])))
        if _loc_d:
            med_dE = float(min(med_dE, max(COLOUR_STEP_MIN_LAB,
                                           3.0 * float(np.median(_loc_d)))))
        if _loc_r:
            med_rgh = float(min(med_rgh, max(SURFACE_ROUGH_STEP_MIN,
                                             3.0 * float(np.median(_loc_r)))))
        if _loc_a:
            med_acd = float(min(med_acd, max(SURFACE_ACT_STEP_MIN,
                                             3.0 * float(np.median(_loc_a)))))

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
                #: [Commit F27] the fallback fill above may pick NEARBY
                #: places (distance gate dropped to fill the quota);
                #: only genuinely far picks earn the long_range tag --
                #: a nearby pair labelled long_range corrupted the
                #: per-source long-link reserve downstream.
                for j in picked:
                    if d_xy[ii, j] >= supports:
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
                    #: [Post-H fixup] the former rs[_j] >= 0.45 gate on
                    #: _ray_far was the pre-F28 absolute-band proxy in
                    #: candidate generation: it dropped genuinely
                    #: enclosed pairs with r_hi < 0.45 (r_lo + rho <=
                    #: r_hi satisfiable) before _emit_structure's real
                    #: enclosure test could judge them.  Candidates now
                    #: flow through; F28 decides.
                    _ray_far.append((_dth, float(rs[_j]) - float(rs[_i]),
                                     _j))
                _me = abs((float(thetas[_i]) + float(thetas[_j])
                           - 2.0 * float(mirror_alpha) + math.pi)
                          % TWO_PI - math.pi)
                #: [Commit B/F5] a bilateral partner sits at (nearly)
                #: the SAME radius from the centroid: filter
                #: |r_j - r_i| <= 0.05 BEFORE the [:3] truncation below
                #: so angularly-close but radially-wrong candidates
                #: cannot consume all three mirror slots.
                if (_me <= math.pi / 6.0
                        and abs(float(rs[_j]) - float(rs[_i])) <= 0.05):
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
                #: [Remediation R2/F14] TWO normalisations, by design
                #: (pinned in test_remediationR2): `dist` (stored on
                #: GeometryEdge.distance) is the Directed-Frame-Rule
                #: layout distance -- extent-normalised, the scale
                #: STRUCTURE_BANDS and downstream layout consumers
                #: are defined in.  `gap_n` is the SUPPORT-normalised
                #: decay scale every emitter's exp(-gap_n) weights
                #: use.  They answer different questions (where in
                #: the object vs how many supports apart); unifying
                #: them would silently re-band STRUCTURE selection.
                dist = gap_px / extents
                gap_n = gap_px / supports
                chord = math.atan2(dy, dx)
                if ch == "BOUNDARY":
                    _emit_boundary(out[ch], i, j, gap_n, bearing, dist,
                                   chord, tang, coh_place, corner, junc, curv,
                                   z_bnd, kernel_mode, term=term, t_junc=t_junc,
                                   vertex_junc=vertex_junc,
                                   border_own=border_own,
                                   border_vec=own_vec,
                                   valid_rows=valid_by_ch["BOUNDARY"],
                                   flat=flat_places)
                elif ch == "COLOUR":
                    _emit_colour(out[ch], i, j, gap_n, bearing, dist, anchors,
                                 labs, L_map, A_map, B_map, z_col, med_dE,
                                 kernel_mode, abstain=abst,
                                 valid_col=_pc.get("valid_col")
                                 if isinstance(_pc, dict) else None,
                                 valid_rows=valid_by_ch["COLOUR"],
                                 flat=flat_places)
                elif ch == "SURFACE":
                    #: [Build O] NO abstain= here: `abst` is COLOUR's
                    #: mask (COLOUR slot 7) and must never suppress
                    #: SURFACE edges when RGB clips.  SURFACE abstains
                    #: only on its own non-finite readout data (_agr).
                    _emit_surface(out[ch], i, j, gap_n, bearing, dist, z_srf,
                                  rough, act, near_th, near_coh, med_rgh,
                                  med_acd, kernel_mode,
                                  valid_rows=valid_by_ch["SURFACE"],
                                  flat=flat_places)
                else:
                    _emit_structure(out[ch], i, j, gap_n, bearing, dist, rs,
                                    thetas, z_str, kernel_mode,
                                    mirror_alpha=mirror_alpha,
                                    typed=True,
                                    valid_rows=valid_by_ch["STRUCTURE"],
                                    #: [Post-H fixup] flat gate only on
                                    #: degenerate all-flat views (F25 pin);
                                    #: mixed views emit geometry kinds for
                                    #: flat-region pairs (see _flat_frac).
                                    flat=(flat_places if _flat_frac >= 0.95
                                          else None),
                                    adj_gap_max=_adj_gap_max)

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
                           abstain=abst if ch == "COLOUR" else None,
                           valid_rows=valid_by_ch.get(ch))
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
                        rest, cap - 1, typed=True,
                        used_nbrs=frozenset((first_long[2],)))
                else:
                    #: [Commit F27] unique-neighbour fill (was a plain
                    #: rows[:cap-1] slice: duplicate kinds for one pair
                    #: ate the budget).
                    rows = _select_unique_rows(
                        rows, cap,
                        reserve_kinds=_SELECT_RESERVE_KINDS.get(ch, ()),
                        first_long=first_long,
                        reserve_cap=_SELECT_RESERVE_CAP.get(ch))
            elif ch == "STRUCTURE":
                rows = _select_structure_rows(rows, cap,
                                              typed=True)
            else:
                rows = _select_unique_rows(
                    rows, cap,
                    reserve_kinds=_SELECT_RESERVE_KINDS.get(ch, ()),
                    reserve_cap=_SELECT_RESERVE_CAP.get(ch))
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

### `channels_placemap/continuity.py:2049-2179` — def `extract_form_cues`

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

    #: [Commit B/F10] vertex_junction density reads the READOUT slot
    #: (boundary[29] = n24+5 vertex_junction flag), NOT
    #: Place.edge_flags -- the map builder never populates edge_flags
    #: (empty tuple on every place), so the old source reported a
    #: fabricated 0.0 density on every view.  Unavailable sidecar
    #: (no/short readouts) -> None (abstain), never 0.0.
    #: [Commit B/F23] dedup by support-sized position cells: several
    #: places seated on ONE junction (dense candidates around a
    #: single vertex) count once, so the density measures distinct
    #: junctions rather than candidate clustering.
    if places and readouts:
        _vj_cells = set()
        _cell_r = max(float(getattr(pm, "support_radius", 1.0) or 1.0), 1.0)
        for _p in places.values():
            _r = readouts.get(_p.place_id)
            if (_r is not None and len(_r.boundary) > 29
                    and float(_r.boundary[29]) > 0.0):
                _vj_cells.add((int(round(float(_p.anchor[0]) / _cell_r)),
                               int(round(float(_p.anchor[1]) / _cell_r))))
        junctions = len(_vj_cells) / len(places)
    else:
        junctions = None
    out["BOUNDARY"] = _form_channel(
        dict(contour_coherence=_kind_frac(B, "contour_collinear", "contour_cocircular"),
             vertex_junction_density=junctions), coverage(B))

    #: [Commit B/F10] MEASURED colour-valid fraction: places whose
    #: COLOUR readout row exists and is fully finite (was a hardcoded
    #: 1.0 that claimed validity on every view, including degenerate
    #: ones).  None when there are no places/readouts to measure.
    valid = set(readouts)
    if places and readouts:
        _cfin = sum(1 for _pid, _r in readouts.items()
                    if _pid in places and len(_r.colour)
                    and bool(np.all(np.isfinite(np.asarray(_r.colour,
                                                            dtype=np.float64)))))
        _colour_valid_frac = _cfin / len(places)
    else:
        _colour_valid_frac = None
    CV = [e for e in C if e.a in valid and e.b in valid
          and e.kind in ("colour_smooth", "contrast_step")]
    out["COLOUR"] = _form_channel(
        dict(colour_valid_frac=_colour_valid_frac,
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

### `channels_placemap/placemap.py:102-864` — def `build_place_map`

```python
def build_place_map(path: str, *, view_id: str, object_id: str,
                    target: int = PLACE_TARGET,
                    region: Optional[Sequence[float]] = None,
                    pool_mode: str = "area",
                    frame_mode: str = "radial",
                    boundary_orient_mode: str = "hist8_soft",
                    boundary_flag_mode: str = "soft",
                                        colour_constancy: Optional[str] = None,
                    surface_lum_only: bool = True,
                    frame_source: str = "anchors",
                    structure_mode: str = "canonical_moments",
                    descriptor_version: str = CT.DEFAULT_DESCRIPTOR_VERSION,
                    view_input: Optional[frontend.ViewInput] = None,
                    support_radius: Optional[float] = None,
                    interior_map: Optional[np.ndarray] = None,
                    # [Commit D/F17+F24] tracked-lane inputs (fresh builds
                    # leave both None -> bit-identical legacy behaviour):
                    prev_uniform_border: Optional[bool] = None,
                    frame_prior=None) -> PlaceMap:
    """One view image -> its shared Place map + four-slot readouts.

    Sources are strictly
    ``frontend.load_view``: graph anchors, signatures and dense measurements,
    with no masks. A caller may supply that snapshot as ``view_input``.

    Readout and region options:
    * ``region`` -- fovea ROI ``(cx, cy, extent)``; only anchors inside it
      enter candidates and ``object_frame``.
    * ``pool_mode`` -- "area" (circular-disk area mean at each site, M5;
      default since Upgrade #4 falsification) or "point" (bilinear).
    * ``frame_mode`` -- "radial" (default) or "polarity_gated" (gradient
      polarity wins at every radius when local coherence clears the floor).
    * ``boundary_orient_mode`` -- "hist8_soft" (circular soft binning;
      default since Upgrade #4 [F19]), "hist8" (hard bins) or "fourier".
    * ``boundary_flag_mode`` -- "soft" (default, graded presence scaling
      matching FLAG_PRESENT_MIN=0.20) or "kernel" (saturated 1-exp(-count)).
    * ``colour_constancy`` -- None -> "border_illuminant" [1B.2 aligned
      default: same uniform-border-gated illuminant policy as the v3
      basis], or explicitly "none", "grey_world", "retinex",
      "border_illuminant".
      [Build F] Illuminant correction is applied ONLY on a uniform border;
      on a cluttered / non-uniform border it abstains (raw Lab is used).
    * ``surface_lum_only`` -- True (default; SURFACE never reads chromatic
      activity) or False for the old coupling ablation.
    * ``frame_source`` -- "anchors" (default) or "objectness".
    * ``structure_mode`` -- "image_polar" or "canonical_moments" (default, axial).
    * ``descriptor_version`` -- "v1" only (58/61/33/29).  The compact
      v2 descriptor, its fg_mask/typed_structure gating and the
      FgMaskAbstain candidate gate were deleted in Part 3 (superseded
      by the atoms v3 basis); other values raise fail-closed.
    * ``support_radius`` -- [Build Z5 opt-in] explicit pooling support
      (px) overriding ``SUPPORT_FRAC * extent``; ``None`` (default) is
      bit-identical.  The tracked lane pins this to the enrollment
      scale so region-gated rebuilds pool descriptors at the same
      scale as enrollment instead of the region-shrunk extent scale.
    * [Commit G2/F29] ``coverage_fill`` parameter removed: the
      grid-site phase always picks from ALL candidates (the former
      top-activity pool restriction is gone; sole path since Part 4).
    """
    if pool_mode not in ("point", "area"):
        raise ValueError("unknown pool_mode %r" % (pool_mode,))
    if frame_mode not in ("radial", "polarity_gated"):
        raise ValueError("unknown frame_mode %r" % (frame_mode,))
    if boundary_orient_mode not in ("hist8", "fourier", "hist8_soft"):
        raise ValueError("unknown boundary_orient_mode %r" % (boundary_orient_mode,))
    if boundary_flag_mode not in ("kernel", "soft"):
        raise ValueError("unknown boundary_flag_mode %r" % (boundary_flag_mode,))
    if (colour_constancy is not None
            and colour_constancy not in COLOUR_CONSTANCY_MODES):
        raise ValueError("unknown colour_constancy %r" % (colour_constancy,))
    if frame_source not in ("anchors", "objectness"):
        raise ValueError("unknown frame_source %r" % (frame_source,))
    if structure_mode not in ("image_polar", "canonical_moments"):
        raise ValueError("unknown structure_mode %r" % (structure_mode,))
    if descriptor_version not in CT.DESCRIPTOR_VERSIONS:
        raise ValueError("unknown descriptor_version %r" % (descriptor_version,))
    #: [Part 3] v1 keeps the historical explicit default "none"
    #: (the v2 border_illuminant default died with the v2 descriptor).
    #: [1B.2 aligned photometry] ONE default policy for m70 COLOUR
    #: and the v3 basis (_view_precompute): border-illuminant
    #: correction whenever the shared uniform-border gate supports
    #: it, raw Lab otherwise.  (Was "none" here vs unconditional
    #: correction in v3 -- the same frame measured under two
    #: photometries depending on the consumer.)
    if colour_constancy is None:
        colour_constancy = "border_illuminant"
    if colour_constancy not in COLOUR_CONSTANCY_MODES:
        raise ValueError("unknown colour_constancy %r" % (colour_constancy,))
    view = frontend.load_view(path) if view_input is None else view_input
    img, field, g = view.fields.image, view.fields.dense, view.graph
    nodes = getattr(field, "nodes", ())
    maps = dict(getattr(field, "maps", {}) or {})

    # --- active structure (the ONLY populations anchors/coverage read) -------
    anchors_u = getattr(g.subgraph, "anchor_of_node", {}) or {}
    gids = sorted(int(u) for u in anchors_u)
    graph_pts = np.asarray([(float(anchors_u[u][0]), float(anchors_u[u][1]))
                            for u in gids], dtype=np.float64)
    #: [v2.2] READ-ONLY side-car: positions of higher-tier detections that
    #: are present in the graph/node_positions but have no anchor_of_node entry
    #: (border ownership, contour peaks, corners, junctions, end-stopped,
    #: colour/texture boundaries, region shape).  anchor_of_node is untouched.
    _sc_ids, _sc_pts = _sidecar_positions(g)
    _anchor_set = set(gids)
    _keep_sc = [k for k, u in enumerate(_sc_ids) if u not in _anchor_set]
    side_ids = [_sc_ids[k] for k in _keep_sc]
    side_pts = (_sc_pts[_keep_sc] if _keep_sc
                else np.zeros((0, 2), dtype=np.float64))
    dense_pts = np.asarray([(float(n.x), float(n.y)) for n in nodes],
                           dtype=np.float64).reshape(-1, 2)
    if len(graph_pts) == 0:
        raise ValueError("view %r has no perception anchors" % (view_id,))
    #: [v2 fovea] filter the active populations to the ROI before the frame
    nodes = list(nodes)
    if region is not None:
        keep_g = _in_region(graph_pts, region)
        gids = [u for u, k in zip(gids, keep_g) if k]
        graph_pts = graph_pts[keep_g]
        if len(dense_pts):
            keep_d = _in_region(dense_pts, region)
            dense_pts = dense_pts[keep_d]
            nodes = [n for n, k in zip(nodes, keep_d) if k]
        if len(side_pts):
            keep_s = _in_region(side_pts, region)
            side_ids = [u for u, k in zip(side_ids, keep_s) if k]
            side_pts = side_pts[keep_s]
        if len(graph_pts) == 0:
            raise ValueError("view %r region has no perception anchors"
                             % (view_id,))
    #: [Build A2] mask-free soft figure map (uniform-border gated).
    #: [Commit D/F24] hysteresis: the tracked lane passes the previous
    #: map's border_uniform verdict; near-threshold borders keep it.
    fig_map, uniform_border = figure_weight_map(
        img, prev_uniform=prev_uniform_border)

    def _fig_vals(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if not len(pts):
            return np.zeros(0, dtype=np.float64)
        return np.clip(_sample(fig_map, pts[:, 0], pts[:, 1]), 0.0, 1.0)

    #: [Phase B/Addendum-2] colour-continuity PROPOSALS (graph
    #: b2_proposers, stamped by tracked_view_input) may become
    #: places but must NOT steer this frame: centroid / extent /
    #: core / seed orientation are computed from measured anchors
    #: only (helped results never count back as evidence).
    _b2_prop = getattr(g, "b2_proposers", None) or {}
    _b2_str = {str(k) for k in _b2_prop}
    if _b2_str and len(graph_pts):
        _frame_mask = np.array([str(u) not in _b2_str for u in gids])
        frame_pts = (graph_pts[_frame_mask]
                     if _frame_mask.any() else graph_pts)
    else:
        frame_pts = graph_pts
    pixel_frame = None
    _frame_origin = "graph"
    if frame_source == "objectness":
        #: [Commit D/F17] background dense `sample` nodes are excluded
        #: from the frame fallback on cluttered borders: without the
        #: figure gate to suppress them, whole-frame grid samples vote
        #: their activity into centroid/extent/seed and steer the
        #: frame by background texture.  Dense samples vote only on
        #: uniform borders (where figure weights suppress backdrop).
        _dense_vote = dense_pts if uniform_border else np.zeros((0, 2))
        if len(_dense_vote):
            all_pts = np.vstack([frame_pts, _dense_vote])
            d_acts = np.asarray([max(float(n.activity), 0.0) for n in nodes], dtype=np.float64)
            g_acts = np.ones(len(frame_pts), dtype=np.float64) * (float(d_acts.mean()) if len(d_acts) else 1.0)
            w_obj = np.concatenate([g_acts, d_acts])
            _frame_origin = "objectness"
        else:
            all_pts = frame_pts
            w_obj = np.ones(len(frame_pts), dtype=np.float64)
            _frame_origin = "objectness-graph"
        if uniform_border:
            w_obj = w_obj * _fig_vals(all_pts)
        w_sum = float(w_obj.sum())
        if w_sum > 1e-12:
            centroid = np.sum(all_pts * w_obj[:, None], axis=0) / w_sum
            r_all = np.linalg.norm(all_pts - centroid, axis=1)
            sort_idx = np.argsort(r_all)
            cum_w = np.cumsum(w_obj[sort_idx]) / w_sum
            p90_idx = np.searchsorted(cum_w, 0.90)
            p90 = float(r_all[sort_idx[min(p90_idx, len(sort_idx) - 1)]])
            extent = max(2.0 * p90, 8.0)
            core_r = p90 * OBJECT_CORE_FRAC
        else:
            centroid, extent, core_r = object_frame(frame_pts)
        seed_orientation = _moment_seed(frame_pts, centroid)
    else:
        #: [Build C1] prefer the pixel-level figure frame when the border gate
        #: produced real figure mass: it is invariant under a 90 deg turn and
        #: a 0.7x dim instead of riding the anchor-cloud sampling.
        pixel_frame = _pixel_figure_frame(
            img, fig_map, uniform_border, region=region)
        if pixel_frame is not None:
            centroid, extent, core_r, seed_orientation = pixel_frame
            _frame_origin = "pixel"
        else:
            if uniform_border:
                centroid, extent, core_r = _weighted_object_frame(
                    frame_pts, _fig_vals(frame_pts))
                _frame_origin = "weighted"
            else:
                centroid, extent, core_r = object_frame(frame_pts)
                _frame_origin = "graph"
            seed_orientation = _moment_seed(frame_pts, centroid)
    support_r = SUPPORT_FRAC * extent
    if support_radius is not None:
        #: [Build Z5] pinned pooling support (enrollment scale); every
        #: downstream consumer reads ``support_r``, so this single
        #: assignment rescales pooling without touching selection.
        _sr_pin = float(support_radius)
        if not (math.isfinite(_sr_pin) and _sr_pin > 0.0):
            raise ValueError("support_radius must be finite and > 0, "
                             "got %r" % (support_radius,))
        support_r = _sr_pin

    #: [Commit D/F17] frame anisotropy report: eigenvalue spread of the
    #: frame cloud's second moment (0 = isotropic cloud, seed axis
    #: meaningless; ->1 = strongly elongated).  -1 when degenerate.
    _frame_aniso = -1.0
    try:
        _fd = np.asarray(frame_pts, dtype=np.float64) - \
            np.asarray(centroid, dtype=np.float64)
        if len(_fd):
            _mu20 = float(np.mean(_fd[:, 0] ** 2)); _mu02 = float(np.mean(_fd[:, 1] ** 2))
            _mu11 = float(np.mean(_fd[:, 0] * _fd[:, 1]))
            _tr_m = _mu20 + _mu02
            if _tr_m > 1e-12:
                _frame_aniso = float(min(1.0, math.hypot(_mu20 - _mu02,
                                                         2.0 * _mu11) / _tr_m))
    except Exception:
        _frame_aniso = -1.0

    #: [Build C1] rotation-covariant seed orientation (already pixel-moment
    #: when the pixel frame is active, graph-moment otherwise).
    if structure_mode == "canonical_moments":
        canonical_orientation = seed_orientation
    else:
        canonical_orientation = 0.0

    core_graph = graph_pts[np.linalg.norm(graph_pts - centroid, axis=1) <= core_r]
    if len(dense_pts):
        dense_core_mask = np.linalg.norm(dense_pts - centroid, axis=1) <= core_r
    else:
        dense_core_mask = np.zeros(0, dtype=bool)
    dense_core = dense_pts[dense_core_mask] if len(dense_pts) else dense_pts
    #: the coverage population: active perception + dense-field anchors in core
    active = (np.vstack([core_graph, dense_core]) if len(dense_core)
              else core_graph)

    # --- per-view measurement fields ---------------------------------------
    #: [Build F] Illuminant correction is only trusted on a uniform border;
    #: cluttered borders make the estimate unreliable, so it abstains.
    effective_constancy = (colour_constancy if (colour_constancy == "none"
                                                or uniform_border) else "none")
    raw_L, raw_A, raw_B = _rgb_to_lab(img)
    L_map, A_map, B_map = ((raw_L, raw_A, raw_B)
                           if effective_constancy == "none"
                           else colour_fields(img, effective_constancy, uniform_gate=uniform_border))
    #: [AUDIT 3] scale-proportional smoothing: gradients/Hessians over
    #: sigma = support_r/8 grey, not raw 1-px noise.
    # Illuminant correction is for colour evidence only. Geometry and
    # shading measure the original scene luminance, without chromatic gains.
    grey, grey_sm, gx, gy, grad_mag = smoothed_grey_grad(img, support_r)
    #: [Commit B/F3] Hessians: differentiate the RAW (pre-mask)
    #: gradients of grey_sm FIRST, then invalidate on the ERODED
    #: luminance-valid mask -- differentiating the already-masked
    #: gx/gy manufactured fake curvature along every mask border.
    _valid_lum_h = (grey > V2_SHADOW_MIN) & (grey <= 1.0)
    from scipy.ndimage import binary_erosion as _berode_h
    _valid_h_er = (_berode_h(_valid_lum_h, iterations=1, border_value=1)
                   if _valid_lum_h.size else _valid_lum_h)
    _gy_raw_h, _gx_raw_h = np.gradient(grey_sm)
    gxx_map = np.where(_valid_h_er, np.gradient(_gx_raw_h, axis=1), 0.0)
    gyy_map = np.where(_valid_h_er, np.gradient(_gy_raw_h, axis=0), 0.0)
    gxy_map = np.where(_valid_h_er,
                       0.5 * (np.gradient(_gx_raw_h, axis=0)
                              + np.gradient(_gy_raw_h, axis=1)), 0.0)
    #: [v2.1] coarse low-frequency colour pass (sigma = support_r / 2) for
    #: stable L* identity / contrast and coarse chroma (fast gaussian_filter).
    from scipy.ndimage import gaussian_filter as _gfilter
    if surface_lum_only:
        #: [Build F3 / #1] PURE log-difference (see `surface_activity_map`):
        #: `grey_sm` is log-luminance (<= ~0), so the old Weber division by
        #: max(grey_bg, 0.05-floor) was ~1/0.05 = 20x almost everywhere.
        act_map = surface_activity_map(grey_sm, support_r, gaussian=_gfilter, valid=_valid_lum_h)
    coarse_sigma = max(1.0, 0.5 * float(support_r))
    #: [Remediation R3/F20] coarse fields are masked-normalized-conv
    #: smoothed over valid_col (shadow/clip pixels cannot bleed into
    #: coarse L*/chroma identities); validity computed here (moved
    #: up from below -- same definitions as _view_precompute).
    _vc_raw_c, _lin_c = _snr_valid_mask(grey, img)
    valid_col_c = (_vc_raw_c & (grey > V2_SHADOW_MIN)
                   & (grey < V2_CLIP_MAX))
    _coarse_den = _gfilter(valid_col_c.astype(np.float64),
                           sigma=coarse_sigma)

    def _masked_coarse(_vals):
        _num = _gfilter(np.where(valid_col_c, _vals, 0.0),
                        sigma=coarse_sigma)
        return np.where(_coarse_den > 1e-8,
                        _num / np.maximum(_coarse_den, 1e-8), _vals)

    coarse_L = _masked_coarse(np.asarray(L_map, dtype=np.float64))
    coarse_chroma = _masked_coarse(
        np.hypot(np.asarray(A_map, dtype=np.float64),
                 np.asarray(B_map, dtype=np.float64)))
    #: [Build F] smooth-shading gradient is ALWAYS raw luminance.
    #: [Commit B/F20] normalized-convolution smoothing over the
    #: luminance-valid mask (shadow/clip pixels cannot bleed into
    #: the shading gradient of valid neighbours).
    _sh_den = _gfilter(_valid_lum_h.astype(np.float64), sigma=coarse_sigma)
    _sh_num = _gfilter(np.where(_valid_lum_h, raw_L, 0.0), sigma=coarse_sigma)
    shade_L = np.where(_sh_den > 1e-8,
                       _sh_num / np.maximum(_sh_den, 1e-8), raw_L)
    _shade_gy, _shade_gx = np.gradient(shade_L)
    #: [Remediation R3/F20] shade gradients gated on the ERODED
    #: luminance-valid mask (same treatment as the Hessians above):
    #: differentiating across the valid/invalid boundary otherwise
    #: manufactures shading direction along every mask border.
    _shade_gx = np.where(_valid_h_er, _shade_gx, 0.0)
    _shade_gy = np.where(_valid_h_er, _shade_gy, 0.0)
    #: [D3c] frame measured shade floor over the POOLED gradient
    #: field (hypot of the signed-mean pooled components -- the
    #: same signed-mean statistic a place's q is drawn from; a
    #: pixel-magnitude floor at k=3 sits above every pooled q on
    #: textured frames and would zero real object shading too).
    #: Studio-backdrop shading sits at this level and was amplified
    #: by _pm_scale into slot-30 claims on every background place;
    #: _readouts_for gates q against it BEFORE amplification.
    #: [H6] pooled with a support-radius DISK (the place-q
    #: footprint), not the former support-side square box -- see
    #: _shade_floor_disk.  k and the med+k*MAD form unchanged.
    _shade_floor, _ = _shade_floor_disk(_shade_gx, _shade_gy, support_r)
    #: [E2 re-check] floor-sweep verdict (mult x {0.5,0.75,1,1.5} on
    #: the frame floor + F9_SHADE_Q_MIN, t=15): cats 14-18% of places
    #: sit in the [0.75,1.0]x floor band vs 11-20% above it, and 0%
    #: of cat3 places exceed 1.5x floor -- the floor DOES slice the
    #: cat place-q distribution, because it is calibrated on
    #: per-pixel pooled magnitudes while place q is |signed mean|
    #: over the disk (|mean| <= mean|.|, strict exactly where fur
    #: texture cancels).  White t15 is cleanly separated (69% above
    #: 1.5x, 4% in-band).  NO k change: k=1.25 was already swept in
    #: D3c (lower admits backdrop claims), and band directions are
    #: partial-cancellation residuals -- unreliable by construction.
    #: The structural remedy (floor aware of the place-q statistic)
    #: was deferred (F4 record) and LANDED in H6 as disk pooling
    #: (_shade_floor_disk): measured floor x1.18 white / x0.89 cat1,
    #: frac(q>floor) white-build 0.75->0.68, cat1 0.21->0.27;
    #: place-population floor agrees with disk floor to ~2-4%.
    #: READOUT_SCALES["SURFACE"][30] (fit32 SD under the box floor)
    #: is NOT refit here -- no fit protocol/dataset in tree; the
    #: ~10-15% scale drift is recorded as carryover in DELTA H6.
    #: F9_SHADE_Q_MIN (2e-3) never binds on
    #: real frames (measured floors 0.50-1.34); it guards only the
    #: blank-frame med=mad=0 case.
    #: [Part 4 extended + 1D.1] Lab opponent gradient fields
    #: (o1 = A, o2 = B) for the chromatic BOUNDARY/STRUCTURE contour
    #: modules: RAW (never constancy-corrected -- illuminant
    #: correction is colour evidence only; BOUNDARY/STRUCTURE stay
    #: bit-identical under colour_constancy, pinned by
    #: test_m70_frontend_isolation) but SMOOTHED + valid_col-masked
    #: (normalized convolution at sigma = support_r/8, mirroring the
    #: luminance path in _view_precompute): the old raw 1-px
    #: gradients amplified chroma noise and bled clipped/shadow
    #: pixels into every disk.  ``valid``/``valid_col`` follow the
    #: _view_precompute definitions exactly (lum validity waives
    #: the upper clip; valid_col stays strict [S2.2-6]).
    #: [Remediation R3] reuse the identical validity call made
    #: above for the coarse fields (same grey/img inputs).
    _vc_raw, _lin = _vc_raw_c, _lin_c
    valid = (grey > V2_SHADOW_MIN) & (grey <= 1.0)
    #: [S2.2-6] valid_col strictly intersects the luminance range
    #: unconditionally -- identical definition to _view_precompute
    #: (the former uniform-border waiver was a no-op: grey <=
    #: max channel, so _vc_raw already implies grey < V2_CLIP_MAX).
    valid_col = valid_col_c  #: identical expression, computed above
    _sig_c = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
    _den_c = _gfilter(valid_col.astype(np.float64), sigma=_sig_c)

    def _msmooth_c(_vals):
        _num = _gfilter(np.where(valid_col, _vals, 0.0), sigma=_sig_c)
        return np.where(_den_c > 1e-8,
                        _num / np.maximum(_den_c, 1e-8), _vals)

    _gy_a_map, _gx_a_map = np.gradient(
        _msmooth_c(np.asarray(raw_A, dtype=np.float64)))
    _gy_b_map, _gx_b_map = np.gradient(
        _msmooth_c(np.asarray(raw_B, dtype=np.float64)))
    #: [S2.2-6] log-opponent gradient fields for the BOUNDARY
    #: log-ratio's matched dimensionless units, mirroring
    #: _view_precompute exactly: o1 = log(R/G), o2 = log((R+G)/2/B)
    #: over linear RGB, masked-smoothed over valid_col (fallback
    #: 0.0), gradients zeroed outside eroded valid_col.
    from scipy.ndimage import binary_erosion as _erode_c
    _vc_grad_c = (_erode_c(valid_col, iterations=1, border_value=1)
                  if valid_col.size else valid_col)
    _eps_o = V2_LOG_EPS
    _o1p = (np.log(np.maximum(_lin[..., 0], 0.0) + _eps_o)
            - np.log(np.maximum(_lin[..., 1], 0.0) + _eps_o))
    _o2p = (np.log(np.maximum(0.5 * (_lin[..., 0] + _lin[..., 1]), 0.0)
                   + _eps_o)
            - np.log(np.maximum(_lin[..., 2], 0.0) + _eps_o))

    def _msmooth_o(_vals):
        _num = _gfilter(np.where(valid_col, _vals, 0.0), sigma=_sig_c)
        return np.where(_den_c > 1e-8,
                        _num / np.maximum(_den_c, 1e-8), 0.0)

    _gy_o1, _gx_o1 = np.gradient(_msmooth_o(_o1p))
    _gy_o2, _gx_o2 = np.gradient(_msmooth_o(_o2p))
    _gx_o1 = np.where(_vc_grad_c, _gx_o1, 0.0)
    _gy_o1 = np.where(_vc_grad_c, _gy_o1, 0.0)
    _gx_o2 = np.where(_vc_grad_c, _gx_o2, 0.0)
    _gy_o2 = np.where(_vc_grad_c, _gy_o2, 0.0)
    if not surface_lum_only:
        act_key = "activity_2" if "activity_2" in maps else next(
            (k for k in sorted(maps) if k.startswith("activity_")), None)
        act_map = np.asarray(maps[act_key], dtype=np.float64) if act_key else None
    #: [Build F2] brightness-only local activity for Place ranking, in
    #: log-luminance so 0.7x dimming/exposure is a constant offset and the
    #: ranking is invariant (never chromatic dense activity).
    _lg_rank = np.log(np.maximum(grey, 0.0) + V2_LOG_EPS)
    #: [Commit B/F20] masked (normalized-convolution) background;
    #: activity is 0 outside the luminance-valid mask.
    _sig_rank = max(1.0, float(support_r))
    _rank_den = _gfilter(valid.astype(np.float64), sigma=_sig_rank)
    _rank_num = _gfilter(np.where(valid, _lg_rank, 0.0), sigma=_sig_rank)
    _lum_bg = np.where(_rank_den > 1e-8,
                       _rank_num / np.maximum(_rank_den, 1e-8), _lg_rank)
    lum_act_map = np.where(valid, np.abs(_lg_rank - _lum_bg), 0.0)
    # --- candidates ---------------------------------------------------------
    if len(dense_pts) and len(dense_pts) == len(nodes):
        _dix = np.clip(np.rint(dense_pts[:, 0]).astype(int), 0,
                       lum_act_map.shape[1] - 1)
        _diy = np.clip(np.rint(dense_pts[:, 1]).astype(int), 0,
                       lum_act_map.shape[0] - 1)
        dense_acts = np.asarray(lum_act_map[_diy, _dix], dtype=np.float64)
    else:
        dense_acts = np.zeros(len(nodes), dtype=np.float64)
    act_scale = float(dense_acts.max()) if len(dense_acts) and dense_acts.max() > 0 else 1.0
    cands: List[Tuple[float, float, float, str, str]] = []   # x, y, salience, family, src
    cand_node: List[int] = []                # dense node list index or -1
    gids_set = set(gids)
    for u in sorted(anchors_u):
        a = anchors_u[u]
        x, y = float(a[0]), float(a[1])
        if u not in gids_set:
            continue
        if math.hypot(x - centroid[0], y - centroid[1]) > core_r:
            continue
        s = g.sigs.get(u)
        fam = _sig_family(s)
        cands.append((x, y, _FAMILY_PRIORITY[fam], fam, "graph"))
        cand_node.append(-1)
    p90_act = (float(np.percentile(dense_acts[dense_core_mask], 90))
               if len(dense_acts) and dense_core_mask.any() else None)
    for k, n in enumerate(nodes):
        if len(dense_core_mask) and not dense_core_mask[k]:
            continue
        act = float(dense_acts[k])
        fam = "peak" if (p90_act is not None and act >= p90_act) else "sample"
        sal = _FAMILY_PRIORITY[fam] - 3.0 + 1.0 + act / act_scale   # dense vs graph
        cands.append((float(n.x), float(n.y), sal, fam, "dense"))
        cand_node.append(k)
    #: [v2.2] higher-tier side-car detections become candidates too (where
    #: appropriate: only inside the active object core).
    for u, (sx, sy) in zip(side_ids, side_pts):
        if math.hypot(float(sx) - centroid[0], float(sy) - centroid[1]) > core_r:
            continue
        s = g.sigs.get(int(u))
        if s is None:
            continue
        fam = _sig_family(s)
        cands.append((float(sx), float(sy), _FAMILY_PRIORITY[fam], fam,
                      "sidecar"))
        cand_node.append(-1)
    if len(cands) < PLACE_MIN:
        raise ValueError("view %r has only %d in-core candidates (< %d)"
                         % (view_id, len(cands), PLACE_MIN))

    #: [Commit D/F17] tracked-lane temporal frame prior: (xy (N,2),
    #: phi (N,)) of the PREVIOUS map's places.  Malformed -> ignored.
    _prior_xy = _prior_phi = None
    if frame_prior is not None:
        try:
            _pxy = np.asarray(frame_prior[0], dtype=np.float64).reshape(-1, 2)
            _pph = np.asarray(frame_prior[1], dtype=np.float64).reshape(-1)
            if len(_pxy) and len(_pxy) == len(_pph) and np.isfinite(_pxy).all() \
                    and np.isfinite(_pph).all():
                _prior_xy, _prior_phi = _pxy, _pph
        except Exception:
            _prior_xy = _prior_phi = None

    # --- non-redundant salience selection ----------------------------------
    #: [Build A2] rotation-covariant deterministic tie-break: identical
    #: salience is ordered by object-centered radius, then angle relative to
    #: the moment principal axis (invariant under a 90 deg turn), never by
    #: raster y/x order which changed the selected subset under rotation.
    def _seed_key(c: Tuple[float, float, float, str, str]):
        dx, dy = c[0] - float(centroid[0]), c[1] - float(centroid[1])
        rr = math.hypot(dx, dy)
        ra = (math.atan2(dy, dx) - seed_orientation) % TWO_PI
        return (-round(c[2], 9), round(rr, 6), round(ra, 6),
                c[3], c[4])

    order_c = sorted(range(len(cands)),
                     key=lambda j: _seed_key(cands[j]))
    cands = [cands[j] for j in order_c]
    cand_node = [cand_node[j] for j in order_c]
    xs = np.asarray([c[0] for c in cands])
    ys = np.asarray([c[1] for c in cands])
    n = len(cands)
    accepted: List[int] = []
    acc_xy: List[Tuple[float, float]] = []

    def _far_enough(i: int, sep: float) -> bool:
        if not acc_xy:
            return True
        d = np.hypot(np.asarray([a[0] for a in acc_xy]) - xs[i],
                     np.asarray([a[1] for a in acc_xy]) - ys[i])
        return bool(d.min() >= sep)

    want = int(min(max(target, PLACE_MIN), PLACE_MAX))

    # Use the same rotation-aligned site selection regardless of whether the
    # border classifier supplied a pixel frame. Sites select measured
    # candidates only; the anchor frame is used when the border abstains.
    #: [Commit B/F1] per-site search within ~1 lattice spacing, ranked
    #: by (family priority, activity, distance): landmarks win over a
    #: nearby sample instead of the blind nearest-to-site pass seating
    #: whatever happened to be closest.  Minimum separation is enforced
    #: against already-accepted places; empty sites are SKIPPED so the
    #: MIN_SEP ladder below fills them.  (The previous ranking block --
    #: dense_ids/grid_key/selective-clip blend -- was dead: computed
    #: every build, consulted by nothing.)
    def _cand_activity(i):
        k = cand_node[i]
        return float(dense_acts[k] / act_scale) if k >= 0 else 1.0

    pool = np.arange(n, dtype=np.int64)
    spacing = math.sqrt(math.pi / (want * GRID_SITE_FACTOR)) * core_r
    if spacing > 1e-6:
        ca, sa = math.cos(seed_orientation), math.sin(seed_orientation)
        limit = int(math.ceil(core_r / spacing))
        sites = sorted((i*i + j*j, i, j)
                       for i in range(-limit, limit + 1)
                       for j in range(-limit, limit + 1)
                       if (i*i + j*j) * spacing**2 <= core_r**2 + 1e-9)
        available = np.ones(len(pool), dtype=bool)
        _site_sep = MIN_SEP_LADDER[0] * support_r
        for _, i, j in sites:
            if len(accepted) >= want or not available.any():
                break
            sx = centroid[0] + spacing * (i * ca - j * sa)
            sy = centroid[1] + spacing * (i * sa + j * ca)
            dist = np.where(available, np.hypot(xs[pool] - sx, ys[pool] - sy), np.inf)
            _idxs = np.flatnonzero(dist <= spacing)
            if not len(_idxs):
                continue  # empty site: the ladder below fills it
            _ranked = sorted(
                _idxs,
                key=lambda kk: (-_FAMILY_PRIORITY[cands[int(pool[kk])][3]],
                                -_cand_activity(int(pool[kk])),
                                float(dist[kk]), int(pool[kk])))
            _picked = None
            for _kk in _ranked:
                _ci = int(pool[int(_kk)])
                if _far_enough(_ci, _site_sep):
                    _picked = (_kk, _ci)
                    break
            if _picked is None:
                continue
            _k, ci = _picked
            available[int(_k)] = False
            accepted.append(ci)
            acc_xy.append((xs[ci], ys[ci]))
    taken = set(accepted)
    for step in MIN_SEP_LADDER:
        for i in range(n):
            if len(accepted) >= want:
                break
            if i not in taken and _far_enough(i, step * support_r):
                taken.add(i)
                accepted.append(i)
                acc_xy.append((xs[i], ys[i]))
    #: coverage repair: greedily add the candidate covering the most still-
    #: uncovered active anchors until COVERAGE_GATE or no progress (relaxed
    #: separation).  Distances are precomputed once -- active x candidates.
    if len(active):
        D = np.hypot(active[:, None, 0] - xs[None, :],
                     active[:, None, 1] - ys[None, :])       # (A, N)
        near_act = D <= support_r                            # bool (A, N)
        covered = (near_act[:, np.asarray(accepted, dtype=np.int64)].any(axis=1)
                   if accepted else np.zeros(len(active), dtype=bool))
        repair_sep = MIN_SEP_RELAXED_FRAC * support_r
        taken = set(accepted)
        while covered.mean() < COVERAGE_GATE and len(accepted) < PLACE_MAX:
            gains = (near_act & (~covered)[:, None]).sum(axis=0).astype(np.float64)
            ok = np.ones(n, dtype=bool)
            if taken:
                ok[list(taken)] = False
                ax = np.asarray([a[0] for a in acc_xy])
                ay = np.asarray([a[1] for a in acc_xy])
                sep_ok = np.min(np.hypot(xs[None, :] - ax[:, None],
                                         ys[None, :] - ay[:, None]), axis=0) >= repair_sep
                ok &= sep_ok
            gains[~ok] = -1.0
            best = int(np.argmax(gains))
            if gains[best] <= 0.0:
                break
            accepted.append(best)
            acc_xy.append((xs[best], ys[best]))
            taken.add(best)
            covered = covered | near_act[:, best]

    #: [Commit B/F8] re-check PLACE_MIN against ACCEPTED places (the
    #: raw-candidate check above cannot see a degenerate core /
    #: separation collapse that accepts almost nothing).
    if len(accepted) < PLACE_MIN:
        raise ValueError("view %r selection accepted only %d places (< %d)"
                         % (view_id, len(accepted), PLACE_MIN))

    # --- contracts ----------------------------------------------------------
    places: List[Place] = []
    reads: List[PlaceReadouts] = []
    gh, gw = grey.shape
    for idx, i in enumerate(accepted):
        x, y = xs[i], ys[i]
        fam = cands[i][3]
        r_norm = float(math.hypot(x - centroid[0], y - centroid[1]) / extent)
        #: [AUDIT 3 / v2 frame_mode] radial (default) or polarity-gated at
        #: every radius (opt-in ablation; polarity is noisy on smooth patches)
        polarity, coherence = _polarity_and_coherence(gx, gy, x, y, support_r)
        if frame_mode == "polarity_gated":
            phi = (float(polarity) % TWO_PI if
                   (polarity is not None
                    and coherence >= POLARITY_COHERENCE_MIN)
                   else _directed_frame(x, y, float(centroid[0]),
                                        float(centroid[1]), r_norm=r_norm,
                                        polarity=polarity,
                                        coherence=coherence))
        else:
            phi = _directed_frame(x, y, float(centroid[0]),
                                  float(centroid[1]), r_norm=r_norm,
                                  polarity=polarity, coherence=coherence)
        #: [Commit D/F17] temporal frame prior (tracked lane): blend the
        #: measured frame with the previous map's frame at the nearest
        #: prior anchor (within half a support).  Prior weight grows as
        #: measured coherence falls (0.5*(1-coh)): confident local
        #: structure wins, weak structure inherits last frame's axis
        #: instead of jittering.  Antipodal cancellation keeps measured.
        if _prior_xy is not None:
            _pd = np.hypot(_prior_xy[:, 0] - x, _prior_xy[:, 1] - y)
            _pk = int(np.argmin(_pd))
            if float(_pd[_pk]) <= 0.5 * float(support_r):
                _coh_c = min(max(float(coherence or 0.0), 0.0), 1.0) \
                    if coherence is not None else 0.0
                _w_pr = 0.5 * (1.0 - _coh_c)
                _vx = (1.0 - _w_pr) * math.cos(phi) + _w_pr * math.cos(float(_prior_phi[_pk]))
                _vy = (1.0 - _w_pr) * math.sin(phi) + _w_pr * math.sin(float(_prior_phi[_pk]))
                if math.hypot(_vx, _vy) > 0.05:
                    phi = math.atan2(_vy, _vx) % TWO_PI
        #: scale-normalized curvature of the supporting structure at the anchor
        #: (mean Hessian principal response x extent; dimensionless, bounded).
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        #: [v2.1] REAL signed isophote curvature (replaces the Laplacian
        #: trace, which mixed edge contrast/width with curvature):
        #:   kappa = -(gy^2*gxx - 2*gx*gy*gxy + gx^2*gyy) / |grad|^3
        #: gated to 0.0 where gradient magnitude or local coherence is below
        #: the floor, scaled by support_r [Commit B/F14: was the view
        #: extent], soft-saturated instead of hard-clipped [F16].
        #: Distinguishes convex/concave contour bends; same sign on a
        #: C-curve, opposite sign on an S-curve.
        #: [Commit B/F16] noise-calibrated gradient floor: the flat
        #: constant 0.5/255 sits below smoothed-gradient noise at
        #: support 8 (p95 ~0.010-0.025) and mildly above it at support
        #: 32 (p95 ~0.0007-0.002); scale as (32/support_r)^2 from the
        #: support-32 anchor, capped at 0.02.
        _grad_min_cal = min(0.02, CURVATURE_GRAD_MIN
                            * max(1.0, (32.0 / max(float(support_r),
                                                   1e-6)) ** 2))
        curv_norm = isophote_curvature(
            float(gx[iy, ix]), float(gy[iy, ix]),
            float(gxx_map[iy, ix]), float(gxy_map[iy, ix]),
            float(gyy_map[iy, ix]), float(coherence), float(support_r),
            grad_min=_grad_min_cal)
        pid = "%s:p%03d" % (view_id, idx)
        near_ids = [gids[k] for k in np.flatnonzero(
            _near_mask(graph_pts, x, y, support_r))]
        if side_pts is not None and len(side_pts) and side_ids:
            near_ids.extend(u for u, k in zip(side_ids,
                                             _near_mask(side_pts, x, y,
                                                        support_r)) if k)
        _flags = _graph_flags(g, near_ids, flag_mode=boundary_flag_mode,
                              place_xy=(float(x), float(y)),
                              support_r=support_r)
        fw = _place_figure_weight(fig_map, uniform_border, x, y,
                                   support_r, _flags["border_own"],
                                   interior_map=interior_map,
                                   border_own_vec=_flags.get(
                                       "border_own_vec", (0.0, 0.0)),
                                   centroid=(float(centroid[0]),
                                             float(centroid[1])))
        #: [audit 1B] theta is the OBJECT-CENTERED angle everywhere; only
        #: frame_angle may fall back to gradient polarity near the centroid.
        #: Overwriting theta with phi there corrupted STRUCTURE's
        #: (cos theta, sin theta) plus radial_layout/bilateral_symmetry.
        dx_c, dy_c = x - float(centroid[0]), y - float(centroid[1])
        if dx_c == 0.0 and dy_c == 0.0:
            theta = phi                        #: exact-centre degenerate
        else:
            theta = math.atan2(dy_c, dx_c) % TWO_PI
        #: [Part 3] edge_flags were populated only on the deleted v2
        #: path; v1 places carry none (continuity derives its typed
        #: flags from landmark families instead).
        edge_flags = tuple()
        place = Place(place_id=pid, view_id=view_id, object_id=object_id,
                      landmark=fam, anchor=(x, y),
                      centroid=(float(centroid[0]), float(centroid[1])),
                      extent=extent, frame_angle=phi, r_norm=r_norm,
                      theta=theta, curvature_norm=curv_norm,
                      n_rings=N_RINGS, n_sectors=N_SECTORS,
                      figure_weight=fw, edge_flags=edge_flags,
                      border_own_vec=tuple(_flags.get(
                          "border_own_vec", (0.0, 0.0))))
        reads.append(_readouts_for(
            place=place, grey=grey, grad_mag=grad_mag,
            L=L_map, A=A_map, B=B_map, act_map=act_map,
            g=g, gids=gids, nodes=nodes, graph_pts=graph_pts,
            dense_pts=dense_pts, support_r=support_r, pool_mode=pool_mode,
            coarse_L=coarse_L, coarse_chroma=coarse_chroma,
            side_ids=side_ids, side_pts=side_pts,
            gx=gx, gy=gy,
            shade_grad=(_shade_gx, _shade_gy), shade_floor=_shade_floor,
            #: [Part 4 extended] Lab-opponent gradients (o1=A, o2=B)
            #: + smoothed-grey Hessian fields for the BOUNDARY/
            #: STRUCTURE modules (computed once per view).
            chroma_grad=(_gx_a_map, _gy_a_map, _gx_b_map, _gy_b_map),
            #: [S2.2-6] matched-units log-opponent gradients for
            #: the BOUNDARY[47] log-ratio (v3 vec[17] formulation).
            logopp_grad=(_gx_o1, _gy_o1, _gx_o2, _gy_o2),
            hess=(gxx_map, gxy_map, gyy_map),
            raw_lab=(raw_L, raw_A, raw_B),
            valid=valid, valid_col=valid_col,
            boundary_orient_mode=boundary_orient_mode,
            boundary_flag_mode=boundary_flag_mode,
            surface_lum_only=surface_lum_only,
            structure_mode=structure_mode,
            canonical_orientation=canonical_orientation,
            precomputed_flags=_flags))
        places.append(place)
    return PlaceMap(view_id=view_id, object_id=object_id,
                    centroid=(float(centroid[0]), float(centroid[1])),
                    extent=extent, support_radius=support_r,
                    places=tuple(places), readouts=tuple(reads),
                    colour_constancy=effective_constancy,
                    frame_origin=_frame_origin,
                    frame_anisotropy=float(_frame_aniso),
                    border_uniform=bool(uniform_border))
```

### `channels_placemap/placemap_v2_precompute.py:330-380` — def `_rgb_to_lab`

```python
def _rgb_to_lab(rgb: np.ndarray, *, grey_world: bool = False,
                border_illuminant: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sRGB (uint8 / float 0-255 / float 0-1) -> CIELAB (D65), vectorized.

    [Build F3 / #3] Input scale is normalised by the single ``_rgb01``
    helper (integer or float-max>1.5 -> /255; float [0, 1] untouched), so
    a uint8 frame and its float [0, 1] twin produce identical Lab.
    After illuminant gains, linear values above 1.0 (possible where a
    gain > 1 amplifies a bright sample) are kept as-is on the
    ``border_illuminant`` path [Build H]: clipping them saturates a
    gain-dependent (hence view-dependent) pixel set and distorts a*, b*
    asymmetrically between views of one object.  This is deliberately
    NOT a global ``lin /= lin.max()`` rescale either, which would
    multiply every (including unsaturated) pixel by 1/max and shift
    a*, b* exposure-dependently.  [Build F3b doc check] The
    ``grey_world`` branch below keeps its per-pixel ``np.clip(lin, 0, 1)``
    saturation handling -- no peak rescale anywhere.
    [Build L / #14 audit] the asymmetry is intentional and pinned by
    tests/test_m70_frontend_isolation.py: keep both behaviours as-is.
    """
    #: [Commit B/F8] 2-D grayscale guard: a single-channel frame is
    #: replicated to RGB (grey in = grey Lab out, a*=b*=0) instead of
    #: crashing / mis-broadcasting downstream in srgb_to_linear.
    _rgb_in = np.asarray(rgb)
    if _rgb_in.ndim == 2:
        _rgb_in = np.stack([_rgb_in, _rgb_in, _rgb_in], axis=-1)
    a = _rgb01(_rgb_in)
    from fixed_features.filters import M_srgb_to_xyz, srgb_to_linear

    lin = srgb_to_linear(a)
    if grey_world:
        # Illuminant gains act on linear light, not gamma-coded samples.
        means = lin.mean(axis=(0, 1))
        lin = lin * (float(means.mean()) / np.maximum(means, 1e-4))
        lin = np.clip(lin, 0.0, 1.0)
    elif border_illuminant:
        # No global peak rescale: forcing highlights below 1.0 would
        # multiply every channel by k and shift a*, b* by ~k^(1/3).
        # [Build H] NO per-pixel saturation clip after gains: gains are
        # view-dependent (e.g. R x2.8 on a dark blue backdrop), so clipping
        # at 1.0 saturates DIFFERENT pixel sets in different views of the
        # same object -- a view-dependent a*/b* distortion measured on
        # ETH-80 warm pairs.  Linear light > 1 is legitimate radiance
        # (scene-referred); the cube-root Lab branch handles t > 1.
        # Sensor saturation belongs to the image itself, upstream.
        #: [S2.2-4] gains estimated over measurable border pixels
        #: only (per-channel linear clip/shadow rule, same family
        #: as _snr_valid_mask) so a clipped border cannot skew them.
        lin = lin * _border_illuminant_gains(
            lin, valid=_illuminant_valid_mask(lin))
    return _lab_from_linear(lin)
```

### `consensus/consensus.py:89-89` — const `CAUSE_COLOUR_ONLY`

```python
CAUSE_COLOUR_ONLY = 2
```

### `consensus/consensus.py:92-92` — const `CAUSE_MULTI`

```python
CAUSE_MULTI = 5
```

### `consensus/consensus.py:90-90` — const `CAUSE_TEXTURE_ONLY`

```python
CAUSE_TEXTURE_ONLY = 3
```

### `consensus/consensus.py:704-880` — def `compute_boundary_layers`

```python
def compute_boundary_layers(image, flow=None, flow_bwd=None, *,
                            cfg: Optional[ConsensusConfig] = None
                            ) -> BoundaryLayers:
    """Typed dense boundary layer for one frame.

    ``image``: (H,W,3) RGB (uint8 0–255 or float) or (H,W) greyscale.
    ``flow``: optional dense (H,W,2) flow in px/frame (fx, fy); when
    None the motion cue abstains (``motion=None``) rather than voting.
    ``flow_bwd``: optional backward flow (current->previous frame);
    when supplied, the motion cue abstains per-pixel where the
    forward/backward pair is inconsistent or the warped target is
    unverifiable at the border ([Phase B/Addendum-6]); when None
    the consistency check itself abstains (legacy behaviour).
    """
    cfg = cfg or ConsensusConfig()
    arr, is_colour = _validate_image(image)
    h, w = arr.shape[:2]
    scales = tuple(int(s) for s in cfg.activity_scales)
    lum01 = _lum01(arr, is_colour)
    g_lum, g_lum_pre, g_lum_raw, _periodic_grp = _activity_lum_both(
        lum01, scales, periodic_strength=float(cfg.periodic_strength),
        periodic_min_groups=int(cfg.periodic_min_groups))
    opp = None
    g_col_pre = None
    if is_colour:
        lab_l = np.asarray(_rgb_to_lab(arr)[0], float)
        opp = opponent_channels(arr, linear_chroma=True)
        g_col, g_col_pre = _activity_col_both(
            np.asarray(opp, np.float64), scales)
    else:
        # [p6ext audit] greyscale L* is CIE L* [0, 100], exactly as
        # the colour branch above -- raw [0, 1] grey kept the
        # texture/edge statistics ~100x too small (the Z7b
        # greyscale texture CAUSE misclassification).
        lab_l = np.asarray(
            _rgb_to_lab(np.repeat(arr[..., None], 3, axis=-1))[0], float)
        g_col = None
    # [Build Z7c] physical shadow tag (never alters causes above).
    shadow = _shadow_likelihood(lum01, opp, g_lum, cfg)

    # texture: two-sided local-std difference at offset d (decoupled
    # from the window sigma).  E = local std of L* is a symmetric bump
    # on a pure luminance step, so E(x+d)-E(x-d) nulls exactly on the
    # shadow centreline (shadows stay luminance_only there), while at
    # a material change (fur vs flat tree/blinds) E itself steps and
    # the difference peaks.  Honest limitation: a narrow texture halo
    # (single-cue, occasionally multi where the luminance flank is
    # also strong) forms a few px either side of strong steps.
    # Offset calibration (Build Z7b, synthetic neutral step): d=2,3
    # upgrade the shadow centreline to multi_cue; d=4 is the smallest
    # offset keeping it luminance_only, d>=5 only widens the halo.
    ts = float(cfg.texture_sigma)
    mean1 = gaussian_filter(lab_l, ts, mode="nearest")
    mean2 = gaussian_filter(lab_l * lab_l, ts, mode="nearest")
    local_std = np.sqrt(np.maximum(mean2 - mean1 * mean1, 0.0))
    d = int(cfg.texture_offset)
    if d < 1:
        raise ValueError("texture_offset must be >= 1")
    sp = np.pad(local_std, d, mode="edge")
    diff_x = np.abs(sp[d:d + h, 2 * d:2 * d + w] - sp[d:d + h, 0:w])
    diff_y = np.abs(sp[2 * d:2 * d + h, d:d + w] - sp[0:h, d:d + w])
    g_tex = np.maximum(diff_x, diff_y) / (2.0 * d)

    g_mot: Optional[np.ndarray] = None
    _motion_fb = False
    _motion_valid: Optional[np.ndarray] = None
    if flow is not None:
        fl = _validate_flow(flow, (h, w))
        ms = float(cfg.motion_sigma)
        fx = gaussian_filter(fl[:, :, 0], ms, mode="nearest")
        fy = gaussian_filter(fl[:, :, 1], ms, mode="nearest")
        g_mot = np.sqrt(_grad_mag(fx) ** 2 + _grad_mag(fy) ** 2)
        _motion_valid = np.ones((h, w), bool)  # measured; FB narrows
        if flow_bwd is not None:
            # [Phase B/Addendum-6] FB consistency: sample B at the
            # forward target x+F(x); abstain where the pair does
            # not close (|F+B| > tol), where the target leaves the
            # frame, or lands within the border margin (padded
            # Farneback flow there is unverifiable).
            _motion_fb = True
            _bw = _validate_flow(flow_bwd, (h, w))
            from scipy.ndimage import map_coordinates as _mc
            _yy, _xx = np.mgrid[0:h, 0:w].astype(np.float64)
            _tx = _xx + fl[:, :, 0]
            _ty = _yy + fl[:, :, 1]
            _mg = int(cfg.motion_fb_margin)
            _bad = ((_tx < _mg) | (_tx > (w - 1 - _mg))
                    | (_ty < _mg) | (_ty > (h - 1 - _mg)))
            _bx = _mc(_bw[:, :, 0], [_ty, _tx], order=1,
                      mode="constant", cval=0.0)
            _by = _mc(_bw[:, :, 1], [_ty, _tx], order=1,
                      mode="constant", cval=0.0)
            _res = np.hypot(fl[:, :, 0] + _bx, fl[:, :, 1] + _by)
            _bad |= _res > float(cfg.motion_fb_tol)
            _motion_valid = ~_bad
            g_mot = np.where(_bad, 0.0, g_mot)

    col_hi = (g_col >= cfg.chroma_thr) if g_col is not None \
        else np.zeros((h, w), bool)
    tex_hi = g_tex >= cfg.texture_thr
    mot_hi = (g_mot >= cfg.motion_thr) if g_mot is not None \
        else np.zeros((h, w), bool)
    cap = float(cfg.ratio_cap)

    def _type_maps(g_lum_):
        # Typing with independent cue *groups*: colour and motion are
        # independent physical channels; luminance (activity_lum) and
        # texture (two-sided local-std) are both functionals of the
        # same L* channel, so they form ONE group — counting them as
        # two independent cues would double-count one channel (a
        # material step's energy contrast firing activity_lum is a
        # byproduct of the texture change itself).  multi_cue
        # requires >= 2 groups.  Within the luminance group, texture
        # takes the single label when it fires (material change
        # dominates its energy shadow signature); a pure luminance
        # step stays luminance_only.
        lum_hi = g_lum_ >= cfg.lum_thr
        strength_ = np.clip(g_lum_ / cfg.lum_thr, 0.0, cap).astype(np.float64)
        #: [G3/CF-10] luminance and texture are ONE cue group (same L*
        #: channel -- see _type_maps comment above): within-group
        #: strength is their MAX, not their sum.  Summing double-
        #: counted a single channel's evidence at material steps
        #: (energy contrast firing both terms).  Independent groups
        #: (colour, motion) still add below.
        strength_ = np.maximum(
            strength_, np.clip(g_tex / cfg.texture_thr, 0.0, cap))
        if g_col is not None:
            strength_ += np.clip(g_col / cfg.chroma_thr, 0.0, cap)
        if g_mot is not None:
            strength_ += np.clip(g_mot / cfg.motion_thr, 0.0, cap)
        grp_lumfam = lum_hi | tex_hi
        n_groups = (col_hi.astype(np.int8) + mot_hi.astype(np.int8)
                    + grp_lumfam.astype(np.int8))
        cause_ = np.zeros((h, w), np.int8)
        only_lumfam = grp_lumfam & (n_groups == 1)
        cause_[only_lumfam & tex_hi] = CAUSE_TEXTURE_ONLY
        cause_[only_lumfam & ~tex_hi] = CAUSE_LUMINANCE_ONLY
        cause_[col_hi & (n_groups == 1)] = CAUSE_COLOUR_ONLY
        cause_[mot_hi & (n_groups == 1)] = CAUSE_MOTION_ONLY
        cause_[n_groups >= 2] = CAUSE_MULTI
        return cause_, strength_

    cause, strength = _type_maps(g_lum)
    # [Phase 3] unsuppressed duplicates for wall evidence (only when
    # suppression actually ran; otherwise cause/strength ARE raw).
    if _periodic_grp is not None:
        cause_raw, strength_raw = _type_maps(g_lum_raw)
        periodic_mask = (_periodic_grp
                         >= int(cfg.periodic_min_groups))
    else:
        cause_raw = strength_raw = periodic_mask = None

    return BoundaryLayers(
        cause=cause,
        strength=strength.astype(np.float32),
        luminance=g_lum.astype(np.float32),
        colour=None if g_col is None else g_col.astype(np.float32),
        texture=g_tex.astype(np.float32),
        motion=None if g_mot is None else g_mot.astype(np.float32),
        available={"luminance": True, "colour": bool(is_colour),
                   "texture": True, "motion": g_mot is not None,
                   "motion_fb": bool(_motion_fb),
                   #: [G3/CF-7] greyscale shadow likelihood is
                   #: identically zero (part1 zeroed on achromatic
                   #: sides -- see _shadow_likelihood): report the
                   #: cue unavailable instead of True.
                   "shadow": bool(is_colour)},
        shadow=shadow,
        luminance_pre=g_lum_pre.astype(np.float32),
        colour_pre=None if g_col_pre is None
        else g_col_pre.astype(np.float32),
        motion_valid=_motion_valid,
        cause_raw=cause_raw,
        strength_raw=None if strength_raw is None
        else strength_raw.astype(np.float32),
        periodic_mask=periodic_mask,
    )
```

### `contracts/contracts.py:26-26` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")  # was matching/m70/__init__
```

### `contracts/contracts.py:843-953` — class `PlaceMap`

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
    #: [Commit D/F17] frame PROVENANCE report: which estimator produced
    #: (centroid, extent, seed_orientation) -- "pixel" / "weighted" /
    #: "graph" / "objectness" / "objectness-graph" ("" = unreported,
    #: legacy constructions).  Distinct from build_place_map's
    #: frame_source PARAMETER ("anchors"/"objectness" selector).
    frame_origin: str = ""
    #: [Commit D/F17] moment anisotropy of the frame cloud in [0, 1]
    #: (0 = isotropic: seed orientation is meaningless; -1 = unreported).
    frame_anisotropy: float = -1.0
    #: [Commit D/F24] the uniform-border verdict this map was built
    #: under (hysteresis input for the tracked lane; False = cluttered
    #: or unreported).
    border_uniform: bool = False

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
                "colour_constancy": self.colour_constancy,
                #: [Remediation R2] Commit-D provenance/verdict fields
                #: (were dropped on round-trip, resetting
                #: border_uniform hysteresis input to False).
                "frame_origin": self.frame_origin,
                "frame_anisotropy": self.frame_anisotropy,
                "border_uniform": bool(self.border_uniform)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"),
                   #: [Remediation R2] fallbacks = dataclass defaults
                   #: for pre-R2 artifacts.
                   frame_origin=str(d.get("frame_origin", "") or ""),
                   frame_anisotropy=float(d.get("frame_anisotropy", -1.0)),
                   border_uniform=bool(d.get("border_uniform", False)))
```
