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

### `matching/m70/correspondence.py:293-1063` — def `match_pair`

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
        from matching.m70 import bundle3d as _B3D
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
        from matching.m70 import motifs as MOT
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
            from matching.m70 import dorsal as _dorsal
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

### `matching/m70/placemap.py:64-64` — const `PLACE_MIN`

```python
PLACE_MIN: int = 100
```

### `matching/m70/placemap.py:768-812` — def `_rgb_to_lab`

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
    a = _rgb01(rgb)
    from perception.filters import M_srgb_to_xyz, srgb_to_linear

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
