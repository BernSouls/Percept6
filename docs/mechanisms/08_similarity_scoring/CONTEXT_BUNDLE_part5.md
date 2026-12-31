### `channels_placemap/placemap.py:73-801` — def `build_place_map`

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
            shade_grad=(_shade_gx, _shade_gy),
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

### `contracts/contracts.py:26-26` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")  # was matching/m70/__init__
```

### `contracts/contracts.py:38-38` — const `COLOUR_CONSTANCY_MODES`

```python
COLOUR_CONSTANCY_MODES = ("none", "grey_world", "retinex", "border_illuminant")
```

### `contracts/contracts.py:629-675` — class `ChannelGeometry`

```python
class ChannelGeometry:
    """One channel's continuity graph over a view's shared Place IDs.

    The four graphs built for a view MUST carry byte-identical ``place_ids``
    sets (the Item-3 gate -- see :func:`assert_shared_place_ids`) while keeping
    distinct typed edges.
    """
    channel: str
    view_id: str
    place_ids: Tuple[str, ...]      # canonical: sorted, unique
    edges: Tuple[GeometryEdge, ...]

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        if not isinstance(self.view_id, str) or not self.view_id:
            raise ValueError("view_id must be a non-empty string")
        ids = tuple(sorted(set(self.place_ids)))
        if not ids:
            raise ValueError("place_ids must be non-empty")
        object.__setattr__(self, "place_ids", ids)
        edges = tuple(self.edges)
        known = set(ids)
        for e in edges:
            if not isinstance(e, GeometryEdge):
                raise ValueError("edges must be GeometryEdge instances: %r" % (e,))
            if e.a not in known or e.b not in known:
                raise ValueError(
                    "edge %s->%s references a Place outside place_ids (%s)"
                    % (e.a, e.b, self.channel))
        object.__setattr__(self, "edges", edges)

    @property
    def edge_types(self) -> Tuple[str, ...]:
        return tuple(sorted({e.kind for e in self.edges}))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_GEOMETRY, "channel": self.channel,
                "view_id": self.view_id, "place_ids": list(self.place_ids),
                "edges": [e.to_dict() for e in self.edges]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ChannelGeometry":
        _schema(d, SCHEMA_GEOMETRY)
        return cls(channel=d["channel"], view_id=d["view_id"],
                   place_ids=tuple(d["place_ids"]),
                   edges=tuple(GeometryEdge.from_dict(e) for e in d.get("edges", ())))
```

### `contracts/contracts.py:575-625` — class `GeometryEdge`

```python
class GeometryEdge:
    """One typed continuity relation between two Places of the SAME view.

    All frame-to-frame quantities obey the Directed Frame Rule: ``bearing`` is
    the signed mod-2pi bearing of ``b`` measured in ``a``'s directed frame
    (canonical [0, 2*pi)), ``distance`` is a continuous normalized length
    (r/extent, never floored).  [M3] ``scale_ratio`` was removed (schema v2):
    within a single view's map it could only ever be the dead constant 0.0.
    """
    a: str
    b: str
    kind: str                      # channel-specific typed relation (see ChannelGeometry)
    weight: float                  # graded, continuous in [0, 1]
    bearing: float                 # signed mod-2pi bearing of b in a's frame
    distance: float                # continuous normalized distance, >= 0
    extra: Tuple[Tuple[str, float], ...] = ()   # kind-specific scalars

    def __post_init__(self) -> None:
        for name in ("a", "b", "kind"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        w = _finite(self.weight, "weight")
        if not (0.0 <= w <= 1.0):
            raise ValueError("weight must be in [0, 1], got %r" % (w,))
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "bearing", _mod2pi(self.bearing, "bearing"))
        d = _finite(self.distance, "distance")
        if d < 0.0:
            raise ValueError("distance must be >= 0, got %r" % (d,))
        object.__setattr__(self, "distance", d)
        extra = tuple(self.extra or ())
        for pair in extra:
            if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
                raise ValueError("extra entries must be (name, float): %r" % (pair,))
        object.__setattr__(self, "extra",
                           tuple((str(k), _finite(v, "extra.%s" % k))
                                 for k, v in extra))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EDGE, "a": self.a, "b": self.b, "kind": self.kind,
                "weight": self.weight, "bearing": self.bearing,
                "distance": self.distance,
                "extra": [list(p) for p in self.extra]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GeometryEdge":
        _schema(d, SCHEMA_EDGE)
        return cls(a=d["a"], b=d["b"], kind=d["kind"], weight=d["weight"],
                   bearing=d["bearing"], distance=d["distance"],
                   extra=tuple(tuple(p) for p in d.get("extra", ())))
```

### `contracts/contracts.py:46-46` — const `KERNEL_MODE`

```python
KERNEL_MODE: str = "per_dim"
```

### `contracts/contracts.py:45-45` — const `KERNEL_MODES`

```python
KERNEL_MODES: Tuple[str, ...] = ("per_dim", "legacy")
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

### `contracts/contracts.py:86-86` — const `READOUT_DIMS`

```python
READOUT_DIMS: Dict[str, int] = READOUT_DIMS_V1
```

### `contracts/contracts.py:162-167` — const `READOUT_SCALES`

```python
READOUT_SCALES: Dict[str, Tuple[float, ...]] = {
    "BOUNDARY": (13.273838537465773, 13.732387303732152, 13.803923966363538, 13.738879005395482, 13.538541047519619, 13.524501759387732, 13.768513129642631, 13.294419951308473, 11.615548394607583, 12.196434220664624, 13.295436401001139, 13.766555574428173, 14.095297424514408, 12.925528776485052, 12.663143363217443, 11.541314833751546, 10.801103164678134, 11.293601461993026, 13.02032593079412, 14.029131976824434, 14.140451051122875, 13.057760462554267, 11.568951909063642, 10.604981491307377, 0.33488060639020867, 0.25, 0.5, 1.7172817615996394, 0.25, 0.25, 0.28860850319070136, 0.17308406901162826, 0.11580615014749801, 0.1050638629115845, 0.1, 0.1, 0.11200460963653472, 0.12234153304727985, 0.16314198573764277, 0.20659641289694003, 0.1262648320595738, 0.12014540718616083, 0.10551047407341498, 0.1016613110372295, 0.1220466692243269, 0.13941491270977446, 0.20065502707860874, 1.352043248717239, 0.9219986945820484, 1.4409611331867094, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5, 0.25, 0.25),
    "COLOUR": (11.03696914216386, 35.91359452328967, 11.028883763815266, 36.20207643966836, 11.275157824279368, 36.729935486002795, 11.523217351988372, 36.990290801673, 11.516556174812743, 37.053902976990635, 11.337995454607363, 36.835847917324486, 10.996435456060162, 36.29491451276831, 10.975472194456003, 35.873876666604424, 10.770126707369885, 34.38515510905428, 11.08549283784287, 35.88088028579057, 11.664590622682232, 37.133936732619865, 12.249618987749145, 37.47579249585982, 12.260462173571407, 37.50446272857247, 11.777651910134217, 37.35538669077425, 11.047807830254413, 35.8494831936784, 10.845355032751812, 34.44070865509479, 10.406904657384022, 32.44536067602078, 11.073492094866815, 34.762658301435884, 12.048351472465267, 37.46502579774124, 12.546271141411697, 37.66622909517433, 12.544278557999137, 37.88753864779394, 12.102022476637307, 37.584657144987005, 11.002401621219803, 34.94380369712394, 10.428540115148833, 32.724957446923874, 0.6936536142758163, 0.628121656025176, 0.27369948171678016, 26.42020708260127, 10.942164692797006, 36.26876827310955, 19.577191250522105, 5.617542545872803, 24.92510176569919, 0.07472498333601424, 0.07362234141158033, 0.3050328711762739, 0.15759701838998544),
    "SURFACE": (0.3585964876973973, 0.3605811705873004, 0.37037687143038034, 0.3826525525476853, 0.38343645062210907, 0.3741894646926412, 0.3608525264324598, 0.3583248517151696, 0.3493177004101249, 0.36341610227492016, 0.3823460771802333, 0.411388946697225, 0.4068204080167378, 0.3920129590474516, 0.3516226778211122, 0.34256620460869364, 0.32404767757500086, 0.3505933868493726, 0.38415876855155245, 0.4189364656210868, 0.43147364203263633, 0.3855306229945503, 0.33623151796210865, 0.32119801556890176, 0.2235317307579561, 0.2604141555759669, 0.2733153610977179, 0.26041415557596687, 0.5287925637599077, 0.4555865603014745, 68.78948212962425, 0.8173382614431625, 0.5555126870425816),
    "STRUCTURE": (0.13833864379125035, 0.701976120791498, 0.70694132655574, 0.25, 0.30547504955429033, 0.271526784527773, 0.24565398917862363, 0.23916383867422789, 0.321381836593798, 0.3277008900937983, 0.23047734653175694, 0.23052149649985104, 0.32728986675328453, 0.3367999011428902, 0.22555455704439975, 0.23036885960383183, 0.3096926080409234, 0.3161024670617861, 0.2267849217093854, 0.29788678518562905, 0.21775188843942445, 0.2123829780570925, 0.29828363031363775, 0.3109798593542962, 0.22436673648806169, 0.2223604762218545, 0.3135798646291555, 0.25, 6.99725059440936),
}
```

### `contracts/contracts.py:247-249` — const `READOUT_TEMPERATURE`

```python
READOUT_TEMPERATURE: Dict[str, float] = {
    "BOUNDARY": 0.17905144484792646, "COLOUR": 0.1546289687832384, "SURFACE": 0.2819568149177333, "STRUCTURE": 0.10430189379913782,
}
```

### `contracts/contracts.py:700-784` — class `SharedAlignment`

```python
class SharedAlignment:
    """THE one shared Place A -> Place B correspondence for a view pair.

    Pose carries anisotropic x/y scale and bounded tilt so 45-90 degree
    out-of-plane ETH-80 views are representable without a rigid-2D rejection.
    ``channel_scores`` are evaluated at THIS SAME pair (per channel, no
    per-channel re-alignment).
    """
    query_view: str
    stored_view: str
    pairs: Tuple[Tuple[str, str], ...]      # (place_a, place_b), sorted by a, one-to-one
    rotation: float                         # canonical [0, 2*pi)
    scale_x: float                          # > 0
    scale_y: float                          # > 0
    translation: Tuple[float, float]
    tilt_deg: float                         # out-of-plane tilt, [-90, 90]
    combined_score: float                   # shared-reference score, finite
    channel_scores: Tuple[Tuple[str, float], ...]   # sorted by channel, finite

    def __post_init__(self) -> None:
        for name in ("query_view", "stored_view"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        pairs = tuple(tuple(p) for p in self.pairs)
        seen = set()
        seen_b = set()
        last = None
        for p in pairs:
            if len(p) != 2 or not all(isinstance(s, str) and s for s in p):
                raise ValueError("pairs entries must be (place_id, place_id): %r" % (p,))
            if p[0] in seen:
                raise ValueError("duplicate query place in shared pairs: %r" % (p[0],))
            #: [Finding A] one-to-one means BOTH sides: a duplicate stored
            #: place would silently alias two query Places onto one target.
            if p[1] in seen_b:
                raise ValueError("duplicate stored place in shared pairs: %r" % (p[1],))
            seen.add(p[0])
            seen_b.add(p[1])
            if last is not None and p[0] < last:
                raise ValueError("pairs must be sorted by query place")
            last = p[0]
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "rotation", _mod2pi(self.rotation, "rotation"))
        for name in ("scale_x", "scale_y"):
            s = _finite(getattr(self, name), name)
            if s <= 0.0:
                raise ValueError("%s must be > 0, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, s)
        object.__setattr__(self, "translation", _f2(self.translation, "translation"))
        tilt = _finite(self.tilt_deg, "tilt_deg")
        if not (-90.0 <= tilt <= 90.0):
            raise ValueError("tilt_deg must be in [-90, 90], got %r" % (tilt,))
        object.__setattr__(self, "tilt_deg", tilt)
        object.__setattr__(self, "combined_score", _finite(self.combined_score,
                                                           "combined_score"))
        scores = tuple((str(c), _finite(s, "channel_score")) for c, s in
                       tuple(self.channel_scores or ()))
        got = [c for c, _ in scores]
        if len(set(got)) != len(got) or any(c not in CHANNELS for c in got):
            raise ValueError("channel_scores must be unique M70 channels: %r" % (got,))
        object.__setattr__(self, "channel_scores", tuple(sorted(scores)))

    @property
    def place_pairs(self) -> Tuple[Tuple[str, str], ...]:
        return self.pairs

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_ALIGNMENT, "query_view": self.query_view,
                "stored_view": self.stored_view,
                "pairs": [list(p) for p in self.pairs],
                "rotation": self.rotation, "scale_x": self.scale_x,
                "scale_y": self.scale_y, "translation": list(self.translation),
                "tilt_deg": self.tilt_deg, "combined_score": self.combined_score,
                "channel_scores": [list(s) for s in self.channel_scores]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SharedAlignment":
        _schema(d, SCHEMA_ALIGNMENT)
        return cls(query_view=d["query_view"], stored_view=d["stored_view"],
                   pairs=tuple(tuple(p) for p in d["pairs"]),
                   rotation=d["rotation"], scale_x=d["scale_x"], scale_y=d["scale_y"],
                   translation=tuple(d["translation"]), tilt_deg=d["tilt_deg"],
                   combined_score=d["combined_score"],
                   channel_scores=tuple(tuple(s) for s in d.get("channel_scores", ())))
```

### caller `orchestrator/runner.py:14-42` (references `NoCorrespondence`)

```python
import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import similarity_scoring.query_weighting as QW
from geometry_3d.camera_adapter import validate_rotation
import geometry_3d.bundle3d as _bundle3d
import motion_ego_rigidity.dorsal as _dorsal
from channels_placemap.continuity import build_channel_geometries, extract_form_cues
from contracts.contracts import CHANNELS, PlaceMap
from similarity_scoring.correspondence import NoCorrespondence, match_pair
from similarity_scoring.correspondence_score import _unified_channel_sum
from channels_placemap.placemap import build_place_map
from geometry_3d.verify3d import cloud_depth_order_edges, depth_order_agreement, planar_twin, verify_cloud
from fixed_features.local_difference import DenseField

from motion_ego_rigidity.accumulate import Evidence
from attention_memory.adapters import require_frame, verify_anchor
from motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime, estimate_ego
from motion_ego_rigidity.keyframe import AnchorResult, KeyframeController, PartObs, Ports, Status, TopDownBelief
from motion_ego_rigidity.projectors import Ortho, Pinhole, fit_pose
from motion_ego_rigidity.rigidity import Persist, reference_cov, rigidity_2d_test, rigidity_test, seam_test, perspective_relief_px
import attention_memory.partgraph as _partgraph
from attention_memory.memory_attention import AttentionConfig, AttentionVerdict, MemoryAttention, try_snapshot
```

### caller `orchestrator/runner.py:111-139` (references `match_pair`)

```python
        if prev is not None and prev != place_id:
            self._by_pid.pop(prev, None)
        self._by_track[track_id] = place_id
        self._by_pid[place_id] = track_id
        return track_id

    def register(self, place_id: str) -> str:
        got = self._by_pid.get(place_id)
        return got if got is not None else self.bind(self._mint(), place_id)

    def inherit(self, pairs: Sequence[Tuple[str, str]]) -> None:
        """Propagate track ids across a correspondence.

        ``pairs`` are (prev_place_id, new_place_id) from one
        `match_pair` alignment (prev map first).  Only pairs whose
        prev place already carries a track id inherit it.
        """
        for prev_pid, new_pid in pairs:
            tid = self._by_pid.get(prev_pid)
            if tid is not None:
                self.bind(tid, new_pid)

    def track_of(self, place_id: str) -> Optional[str]:
        return self._by_pid.get(place_id)

    def place_of(self, track_id: str) -> Optional[str]:
        return self._by_track.get(track_id)

    def reset(self) -> None:
```

### caller `orchestrator/runner.py:428-456` (references `condition_confidence`)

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
```

### caller `scripts/build_atoms_fit.py:46-74` (references `fit_evidence`)

```python
import numpy as np

import cv2  # scripts-only
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

import learned_atoms.fit_artifacts as FA
import learned_atoms.tracks as tracks
import learned_atoms.v3_basis as V3
import channels_placemap.placemap as PM
from channels_placemap.placemap_readouts import smoothed_grey_grad
from channels_placemap.placemap_v2_precompute import _view_precompute
from similarity_scoring.calibration import fit_evidence
#: [Part 3] Arm A (placemap v2 readouts + READOUT_SCALES_V2/
#: READOUT_TEMPERATURE_V2 agreement) deleted with the v2
#: descriptor; this script fits/evaluates the atoms v3
#: basis (Arm B) only.


# ------------------------------------------------------------------ io
def _load_pairs(mining_dir: str, stem: str) -> List[dict]:
    path = os.path.join(mining_dir, "%s_pairs.jsonl" % stem)
    if not os.path.exists(path):
        raise SystemExit("pairs file not found: %s" % path)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

```

### caller `scripts/build_atoms_fit.py:483-511` (references `fit_evidence`)

```python



def _variant_transforms(T):
    """[2.5b-a] the three curve-input transforms under comparison:
    production sim_cal, d-space (-d/T), sim_inv (exp(-d/T))."""
    return {
        "sim_cal": lambda d: FA.sim_cal(d, T),
        "dspace": lambda d: -float(d) / T,
        "sim_inv": lambda d: FA.sim_inv(d, T),
    }


def _fit_variant_curve(form, d_pos, o_pos, d_neg, o_neg, xf):
    """fit_evidence on transformed distances (mirrors
    FA.fit_form_curve guards); None when a class is below
    MIN_PAIRS_PER_CURVE or the calibrator returns neutral."""
    import math as _math
    from similarity_scoring.calibration import fit_evidence as _fe
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and _math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and _math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = _fe([v for v, _ in vp + vn],
                [True] * len(vp) + [False] * len(vn),
                [o for _, o in vp + vn], [o for _, o in vp + vn],
                form, FA.RELATION_RAW)
```

### caller `scripts/build_atoms_fit.py:554-582` (references `SCHEMA`)

```python
                    _s22 = artifact.score2(ch, fa2, fb2)
                    if _s22 is not None:
                        per_chan[ch][1].append(_s22[0])
                        per_chan[ch][3].append(_s22[1])
    return per_form, per_form_tot, per_chan, per_chan_tot


def _full_report(artifact, stems, sessions, negs, split_map,
                 d_pos_fit, o_pos, d_neg_fit, o_neg):
    """[2.5b] structured full-mode report: per-form raw/post-curve
    TPR@1%FPR for the three curve variants on dev+test, production
    per-channel score2 lines, and raw-floor GO/STOP verdicts."""
    report = {
        "mode": "full",
        "schema": FA.SCHEMA,
        "basis_version": artifact.basis_version,
        "split_map": dict(split_map),
        "counts": artifact.counts,
        "temperature_v3": {f: float(artifact.temperature_v3[f])
                           for f in FA.FORMS},
        "kernel_temperature": {f: float(artifact.kernel_temperature[f])
                               for f in FA.FORMS},
        "report_floor_tpr": FA.REPORT_FLOOR_TPR,
        "variants": {},
        "production": {},
        "verdicts": {},
        "tier_agreement": {
            "ablated": False,
            "reason": ("measurement-only blocks "
```

### caller `scripts/co3d_eval_adapter.py:48-76` (references `ViewGraph`)

```python
    "pc_eval_build_h", str(ROOT / "scripts" / "pc_eval_build_h.py"))
H = importlib.util.module_from_spec(spec)
sys.modules["pc_eval_build_h"] = H
spec.loader.exec_module(H)

import numpy as np  # noqa: E402

import geometry_3d.bundle3d as B3D
import similarity_scoring.correspondence as COR
import motion_ego_rigidity.dorsal as DOR
import geometry_3d.verify3d as V3
import similarity_scoring.calibration as CAL
import similarity_scoring.variable_similarity as VS
from geometry_3d.camera_adapter import CameraTable, build_frame_graph, normalize_scale
from similarity_scoring.recognition import ViewGraph


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _sanitize(view_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(view_id))
    return s[:100] or "view"


def _resolve_image(image_root: Path, view_id: str):
    cand = image_root / str(view_id)
    if cand.exists():
```

### caller `scripts/co3d_eval_adapter.py:237-265` (references `VariableSimilarity`)

```python
        table = CameraTable.from_colmap_txt(args.annotations,
                                            args.cameras)
    _log("camera table: %d views (%s)" % (len(table), args.source))
    table, scale = normalize_scale(table)
    _log("scale normalization: scale=%.6g" % scale)
    graph = build_frame_graph(table, max_neighbors=args.max_neighbors)
    n_edges = sum(len(v) for v in graph.values()) // 2
    _log("frame graph: %d undirected parallax edges" % n_edges)
    #: [Build N-fix] pixel thresholds were tuned at the 128px working
    #: width; scale them linearly with --size (which MUST equal the
    #: working image width -- load_view does not resize, so the
    #: contract is documented in --help and the applied values are
    #: reported in the summary).
    #: [Build O] optional fitted-profile wiring via CLI flags (never
    #: hardcoded paths): serialized VariableSimilarity /
    #: CalibratedLLRProfile dicts.
    _vsim = None
    if getattr(args, "vsim_json", None):
        _vsim = VS.VariableSimilarity.from_dict(
            json.loads(Path(args.vsim_json).read_text("utf-8")))
    _llr_profile = None
    if getattr(args, "llr_profile_json", None):
        _llr_profile = CAL.CalibratedLLRProfile.from_dict(
            json.loads(Path(args.llr_profile_json).read_text("utf-8")))
    _band = float(getattr(args, "pose_band_width", 0.2))
    _px_scale = max(float(getattr(args, "size", 128) or 128), 1.0) / 128.0
    summary = dict(
        source=args.source, n_views=len(table), scale=scale,
        convention=convention,
```

### caller `scripts/co3d_eval_adapter.py:327-355` (references `match_pair`)

```python
        #: channel geometries unconditionally (load_or_build_view),
        #: per-channel voting, dustbin convention tied to the LLR
        #: profile, pose band 0.05 -> _band (default 0.2, matching
        #: Build H/I POSE_WIDTH_EXTENT_FRAC).
        _mkw = dict(geoms_a=ga.channels, geoms_b=gb.channels,
                    vote_mode="per_channel", llr_profile=_llr_profile,
                    c_out=(0.0 if _llr_profile is not None else None),
                    pose_band_width_extent_frac=_band)
        if _vsim is not None:
            _mkw["vsim"] = _vsim
        for _attempt, kwargs in enumerate(
                (dict(_mkw, pose_known_views=(table[p], table[v])),
                 dict(_mkw))):
            try:
                res = COR.match_pair(ga.places, gb.places, **kwargs)
                if _attempt == 0:
                    summary["n_pose_known"] += 1
                else:
                    #: pose-gate fallback must never be hidden [Build N]
                    summary["n_fallback_unconstrained"] += 1
                break
            except COR.NoCorrespondence:
                continue
        if res is None:
            _log("  no correspondence %r -> %r" % (p, v))
            continue
        pairs = dict(res["alignment"].pairs)
        matches[(p, v)] = pairs
        for a, b in pairs.items():
```

### caller `scripts/diag_atoms_curves.py:6-34` (references `fit_evidence`)

```python
(production score2 semantics), coverage.  FIT split only for curves;
globals/temps mirror build_atoms_fit.build() exactly.
"""
import sys, os, math
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import numpy as np
import build_atoms_fit as BAF
import learned_atoms.fit_artifacts as FA
import learned_atoms.tracks as TR
import learned_atoms.v3_basis as V3
from similarity_scoring.calibration import fit_evidence


def _collect(stems, sessions, negs, split_map, split, spread):
    """dz2 vectors per form for one split (mirror build() FIT loop)."""
    dz_pos = {f: [] for f in FA.FORMS}
    dz_neg = {f: [] for f in FA.FORMS}
    o_pos = {f: [] for f in FA.FORMS}
    o_neg = {f: [] for f in FA.FORMS}
    tot = {f: [0, 0] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
```

### caller `scripts/diag_atoms_curves.py:65-93` (references `fit_evidence`)

```python
    return {
        'sim_cal': lambda d: FA.sim_cal(d, T),
        'dspace': lambda d: -float(d) / T,
        'sim_inv': lambda d: FA.sim_inv(d, T),
    }


def _fit_variant(form, d_pos, o_pos, d_neg, o_neg, xf):
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence([v for v, _ in vp + vn],
                         [True] * len(vp) + [False] * len(vn),
                         [o for _, o in vp + vn], [o for _, o in vp + vn],
                         form, FA.RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None
    return curve


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mining', required=True)
    ap.add_argument('--video', action='append', default=[])
    ap.add_argument('--split-override', action='append', default=[])
```

### caller `scripts/pc_eval_build_f.py:1-27` (references `Motif`)

```python
#!/usr/bin/env python3
"""Build F2 PC handoff runner: one atomic FIT-only v2 calibration + 2 fast
diagnostics + compact same-category smoke check.

This script is intentionally compact and disk-cached.  It does NOT run
multi-axis sweeps.  A non-time-limited PC run does exactly:

1. ONE atomic v2 FIT-only calibration on ``eth_1_1..eth_8_1`` (strictly
   disjoint from CONFIRM): fits ``READOUT_SCALES`` and
   ``READOUT_TEMPERATURE``, then fits weighted-PAVA ``LLR(coverage)`` and
   ``LLR(dustbin)`` at ``c_out = 0`` from same-category + cross-category FIT
   pairs and writes ``fit.json``.
2. Phase 3 Diagnostic #1 -- Motif ``|LLR|`` distribution fitted on FIT;
   recommends parking motifs if ``|LLR| ~ 0``.
3. Phase 3 Diagnostic #2 -- post-affine residual distribution on confirm
   same-object 000-000 -> 090-022 turns: quantifies plane vs smooth depth vs
   occlusion discontinuity residuals to size ``dorsal.orbit_depth`` / bounded
   local warp follow-up.
4. Compact same-category smoke check (``--per-category 3``): per-channel +
   combined correlation matrix (COLOUR<->SURFACE and BOUNDARY<->STRUCTURE
   decorrelation) and ``vote_conflict`` rate.

Example (from the repository root):

    python scripts/pc_eval_build_f.py --cache-dir pc_eval_build_f_cache \
        --size 128 --per-category 3

```

### caller `scripts/pc_eval_build_f.py:47-75` (references `ViewGraph`)

```python
    sys.path.insert(0, str(ROOT))

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import diagnostics_eval.diagnostics as DIAG
import diagnostics_eval.evaluation as EV
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import contracts.m70_digests as DG
import channels_placemap.placemap as PM
from channels_placemap.placemap_v2_precompute import PLACE_MIN
from similarity_scoring.recognition import ViewGraph

FIT_FOLDER = "1"
CONFIRM_FOLDERS = ("2", "3", "4", "5", "6", "7", "8", "9", "10")
DEFAULT_SIZE = 128


# --------------------------------------------------------------- utilities
def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def _json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
```

### caller `scripts/pc_eval_build_f.py:215-243` (references `ViewGraph`)

```python
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PLACE_MIN, colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    _json_write(fp, pm.to_dict())
    return pm


def load_or_build_view(cache_dir: Path, path: Path, label: str,
                       variant: str, *, size: int,
                       colour_constancy: Optional[str] = None,
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1") -> ViewGraph:
    pm = load_or_build_places(
        cache_dir, path, label, variant, size=size,
        colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    scales = CT.readout_scales_for(descriptor_version)
    temps = CT.readout_temperature_for(descriptor_version)
    #: [Build F3 / #9] geoms key carries the edge-graph mode + descriptor
    #: version + code digests (was: scales/temps only -- stale geometries
    #: survived continuity/perception edits).
    key = _sha1(dict(label=label, variant=variant, size=size,
                     edge_graph_mode="hybrid",
                     colour_constancy=colour_constancy,
                     surface_lum_only=bool(surface_lum_only),
```

### caller `scripts/pc_eval_build_h.py:44-72` (references `ViewGraph`)

```python
    sys.path.insert(0, str(ROOT))

from contracts.contracts import CHANNELS
import contracts.contracts as CT
import similarity_scoring.calibration as CAL
import channels_placemap.continuity as CON
import similarity_scoring.correspondence as COR
import diagnostics_eval.diagnostics as DIAG
import diagnostics_eval.evaluation as EV
import fixed_features.frontend as frontend
import similarity_scoring.motifs as MO
import contracts.m70_digests as DG
import channels_placemap.placemap as PM
from channels_placemap.placemap_v2_precompute import PLACE_MIN
from similarity_scoring.recognition import ViewGraph

# [Build G] strictly disjoint multi-object split: FIT objects 1-3,
# CONFIRM objects 4-6 (per-category count still caps CONFIRM),
# objects 7-10 untouched.  "maps/" dirs are excluded by _category_folders.
FIT_FOLDERS = ("1", "2", "3")
CONFIRM_FOLDERS = ("4", "5", "6", "7", "8", "9", "10")
VARIANTS = ("base", "warm", "inplane", "oop")
DEFAULT_SIZE = 128


# --------------------------------------------------------------- utilities
def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()
```

### caller `scripts/pc_eval_build_h.py:246-274` (references `ViewGraph`)

```python
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PLACE_MIN, colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    _json_write(fp, pm.to_dict())
    return pm


def load_or_build_view(cache_dir: Path, path: Path, label: str,
                       variant: str, *, size: int,
                       colour_constancy: Optional[str] = None,
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1",
                       load_size: Optional[int] = None) -> ViewGraph:
    pm = load_or_build_places(
        cache_dir, path, label, variant, size=size,
        colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version,
        load_size=load_size)
    scales = CT.readout_scales_for(descriptor_version)
    temps = CT.readout_temperature_for(descriptor_version)
    #: [Build F3 / #9] geoms key carries the edge-graph mode + descriptor
    #: version + code digests (was: scales/temps only -- stale geometries
    #: survived continuity/perception edits).
    _gd = dict(label=label, variant=variant, size=size,
               edge_graph_mode="hybrid",
               colour_constancy=colour_constancy,
```

### caller `scripts/pc_eval_build_h.py:279-307` (references `ViewGraph`)

```python
    if load_size is not None:
        _gd["load_size"] = int(load_size)
    key = _sha1(_gd)
    fp = cache_dir / "geoms" / (key + ".json")
    if fp.exists():
        raw = json.loads(fp.read_text("utf-8"))
        geoms = {ch: CT.ChannelGeometry.from_dict(raw["channels"][ch])
                 for ch in CHANNELS}
        return ViewGraph(pm, geoms)
    view = frontend.load_view(str(path), size=load_size)
    geoms = CON.build_channel_geometries(
        pm, str(path), edge_graph_mode="hybrid", view_fields=view.fields)
    _json_write(fp, {"channels": {ch: geoms[ch].to_dict()
                                  for ch in CHANNELS}})
    return ViewGraph(pm, geoms)


def _apply_fit(fit: Dict[str, Any]) -> CAL.CalibratedLLRProfile:
    scales = fit.get("scales", fit.get("READOUT_SCALES"))
    temps = fit.get("temps", fit.get("READOUT_TEMPERATURE"))
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS.get(ch, {})
        vals = []
        for k, raw in enumerate(scales[ch]):
            vals.append(max(float(raw), float(floors.get(k, 0.0)), 1e-6))
        CT.READOUT_SCALES[ch] = tuple(vals)
        CT.READOUT_TEMPERATURE[ch] = float(temps[ch])
    cov = fit.get("coverage_llr")
    dust = fit.get("dustbin_llr")
```

### caller `scripts/pc_eval_build_i.py:11-39` (references `query_weights`)

```python
  Step 0  Arm D re-verification (pose-known oracle, oop) post leak-fix,
          plus a hard ``pairs subseteq allowed`` check on positive pairs.
  Step 1  summary_sig shortlist Recall@1/3/5/8 on CONFIRM ring views.
  Step 2  canonical-frame chaining over adjacent ~22deg orbit pairs:
          rigidity-residual distribution, fused-pin counts, adjacent
          orbit_depth observable_frac vs Build G blind-90deg 0.053.
  Step 3  coarse-to-fine verification: (a) held-out intermediate angle
          (090-045) interpolation; (b) wide-baseline (090-090 query vs
          090-000 gallery) BAG head-to-head.  Reported separately.
  Step 4  two-tier scrambled-parts controls (descriptor-level anchor
          permutation; image-level patch permutation, features
          re-measured by a full placemap build): BAG vs 3D separately.
  Step 5  measured rigidity floor (Step 2 p99) for the dorsal hook.
  Step 6  isolated warm corruption-aware weighting (cohort
          query_weights): equal / standard / agreement_scaled fused
          top-1 vs COMBINED / STRUCTURE / COLOUR / BAG.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
```

### caller `scripts/pc_eval_build_i.py:44-72` (references `query_weights`)

```python
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", ROOT / "scripts" / "pc_eval_build_h.py")
H = importlib.util.module_from_spec(_spec)
sys.modules["pc_eval_build_h"] = H   # so fork-pool pickling finds _score_one
_spec.loader.exec_module(H)

import geometry_3d.bundle3d as B3D
import similarity_scoring.correspondence as COR
import motion_ego_rigidity.dorsal as D
import diagnostics_eval.evaluation as EV
import channels_placemap.placemap as PM
import geometry_3d.verify3d as V
from similarity_scoring.query_weighting import query_weights
from channels_placemap.placemap_v2_precompute import PLACE_MIN

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
RING_VIEWS = ["090-%03d" % a for a in
              (0, 22, 45, 68, 90, 112, 135, 158, 180, 202, 225, 248, 270,
               292, 315, 338)]
CHAIN_SEGMENT = ["000-000", "022-000", "045-000", "068-000", "090-000"]
# ^ azimuth-0 meridian, adjacent ~22deg elevation steps (parallax sin~0.37).
# Elevation-90 azimuth steps are roll-only under bundle3d._camera
# (sin_angle ~ 0, orbit_depth can never observe) -- not a usable orbit.
REF_TAG = CHAIN_SEGMENT[0]
HELD_OUT_TAG = "045-000"
WIDE_QUERY_TAG = "090-000"
GALLERY_TAGS = ["000-000", "022-000", "045-000", "068-000", "090-000",
```

### caller `scripts/pc_eval_build_i.py:569-597` (references `match_pair`)

```python
        Image.fromarray(arr2).save(perm_path)
        import fixed_features.frontend as FE
        view = FE.load_view(str(perm_path))
        pm_img = PM.build_place_map(
            str(perm_path), view_id="%s:patchperm" % label,
            object_id="obj/%s" % label, view_input=view,
            target=PLACE_MIN, descriptor_version="v1",  # [Part 3] was "v2"
            surface_lum_only=True)
        pm_base = H.load_or_build_places(cache_dir, src_path, label,
                                         "base", size=128,
                                         descriptor_version="v1")  # [Part 3] was "v2"
        entry = dict(label=label,
                     bag=float(EV.bag_score(pm_base, pm_img)))
        try:
            res = COR.match_pair(pm_base, pm_img)
        except Exception as exc:
            entry.update(verify_accepted=False,
                         verify_reason=type(exc).__name__)
            out["image_level"].append(entry)
            continue
        cloud = {p.place_id: (p.anchor[0] - pm_base.centroid[0],
                              p.anchor[1] - pm_base.centroid[1], 0.0)
                 for p in pm_base.places}
        amap = {q.place_id: q.anchor for q in pm_img.places}
        corr2 = {a: amap[b] for a, b in dict(res["alignment"].pairs).items()
                 if b in amap}
        vr2 = V.verify_cloud(cloud, corr2, scale=1.0, accept_median_px=3.0)
        entry.update(verify_accepted=bool(vr2.accepted),
                     verify_median_residual_px=vr2.median_residual_px,
```

### caller `scripts/pc_eval_build_k.py:52-80` (references `ViewGraph`)

```python
I = importlib.util.module_from_spec(spec_i)
sys.modules["pc_eval_build_i"] = I
spec_i.loader.exec_module(I)

import numpy as np  # noqa: E402

import similarity_scoring.bounded_knobs as BK
import similarity_scoring.calibration as CAL
import similarity_scoring.correspondence as COR
import diagnostics_eval.evaluation as EV
import similarity_scoring.pipeline as PL
import similarity_scoring.query_weighting as QW
import similarity_scoring.variable_similarity as VS
import geometry_3d.verify3d as V3
from similarity_scoring.recognition import ViewGraph

CHANNELS = H.CHANNELS
SIZE = 128
CONDITIONS = [("rot90", "inplane"), ("warm", "warm"), ("oop", "oop")]

#: [Build K] multi-view benchmark conditions.  ``pool_tags`` is the
#: EXACT enrolled view set seen by BOTH verify3d matching/BAG and the
#: multi-view BAG baseline; the query tag is never in the pool.
MV_CONDITIONS = {
    "interpolation": dict(
        query_tag="045-000",
        pool_tags=("000-000", "022-000", "068-000", "090-000"),
        segment=tuple(I.CHAIN_SEGMENT),
        exclude_tags=frozenset({"045-000"})),
```

### caller `scripts/pc_eval_build_k.py:120-148` (references `match_pair`)

```python
        matched=int(sc.get("matched_pair_count", 0)),
        bag=float(EV.bag_score(ga.places, gb.places)),
    )


def _match(ga, gb, use_vsim, diagnostics=False):
    """H._match_pair semantics + optional vsim/diagnostics."""
    kw = dict(vote_mode="per_channel", llr_profile=_WP,
              c_out=(0.0 if _WP is not None else None),
              pose_band_width_extent_frac=H.POSE_WIDTH_EXTENT_FRAC,
              diagnostics=bool(diagnostics))
    if use_vsim:
        kw.update(vsim=_WV2, vsim_mode="learned_static")
    try:
        return COR.match_pair(ga.places, gb.places, geoms_a=ga.channels,
                              geoms_b=gb.channels, **kw)
    except COR.NoCorrespondence:
        return None


def _score_arm(task):
    (la, va, lb, vb, use_vsim) = task
    ga = _WV[(la, va)]
    gb = _WV[(lb, vb)]
    res = _match(ga, gb, use_vsim)
    if res is None:
        return dict(ok=False, a=la, b=lb)
    out = _terms_of(res, ga, gb)
    out.update(a=la, b=lb)
```

### caller `scripts/pc_eval_build_k.py:164-192` (references `_by_channel_scorer`)

```python
    mse = sc.get("feature_mse") or {}
    row = []
    for ch in CHANNELS:
        row.extend(float(x) for x in mse.get(ch, []))
    out.update(a=la, b=lb, va=va, vb=vb, same=bool(same),
               objects=[la, lb], mse=row)
    return out


def _score_enroll(task):
    """L3 enrollment pair scoring (worker): raw by_channel agreements."""
    (ka, kb) = task
    ga = _EV[ka]
    gb = _EV[kb]
    s = PL._by_channel_scorer(ga, gb)
    return (ka, kb, s)


def _pool(fn, tasks, workers):
    if workers and int(workers) > 1 and len(tasks) > 1 \
            and mp.get_start_method() == "fork":
        with mp.Pool(processes=int(workers)) as pool:
            return pool.map(fn, list(tasks), chunksize=4)
    return [fn(t) for t in tasks]


def _pool_log(fn, tasks, workers, label, every=24):
    """_pool with progress logging (multi-view phases are long; the
    operator must be able to see phase rates, not just completions)."""
```

### caller `scripts/pc_eval_build_m.py:47-75` (references `ViewGraph`)

```python
I = importlib.util.module_from_spec(spec_i)
sys.modules["pc_eval_build_i"] = I
spec_i.loader.exec_module(I)

import numpy as np  # noqa: E402

import similarity_scoring.bounded_knobs as BK
import similarity_scoring.calibration as CAL
import similarity_scoring.correspondence as COR
import diagnostics_eval.evaluation as EV
import similarity_scoring.pipeline as PL
import similarity_scoring.query_weighting as QW
import similarity_scoring.variable_similarity as VS
import geometry_3d.verify3d as V3
from similarity_scoring.recognition import ViewGraph

CHANNELS = H.CHANNELS
SIZE = 128
CONDITIONS = [("rot90", "inplane"), ("warm", "warm"), ("oop", "oop")]

#: [Build K] multi-view benchmark conditions.  ``pool_tags`` is the
#: EXACT enrolled view set seen by BOTH verify3d matching/BAG and the
#: multi-view BAG baseline; the query tag is never in the pool.
MV_CONDITIONS = {
    "interpolation": dict(
        query_tag="045-000",
        pool_tags=("000-000", "022-000", "068-000", "090-000"),
        segment=tuple(I.CHAIN_SEGMENT),
        exclude_tags=frozenset({"045-000"})),
```

### caller `scripts/pc_eval_build_m.py:120-148` (references `match_pair`)

```python
        matched=int(sc.get("matched_pair_count", 0)),
        bag=float(EV.bag_score(ga.places, gb.places)),
    )


def _match(ga, gb, use_vsim, diagnostics=False):
    """H._match_pair semantics + optional vsim/diagnostics."""
    kw = dict(vote_mode="per_channel", llr_profile=_WP,
              c_out=(0.0 if _WP is not None else None),
              pose_band_width_extent_frac=H.POSE_WIDTH_EXTENT_FRAC,
              diagnostics=bool(diagnostics))
    if use_vsim:
        kw.update(vsim=_WV2, vsim_mode="learned_static")
    try:
        return COR.match_pair(ga.places, gb.places, geoms_a=ga.channels,
                              geoms_b=gb.channels, **kw)
    except COR.NoCorrespondence:
        return None


def _score_arm(task):
    (la, va, lb, vb, use_vsim) = task
    ga = _WV[(la, va)]
    gb = _WV[(lb, vb)]
    res = _match(ga, gb, use_vsim)
    if res is None:
        return dict(ok=False, a=la, b=lb)
    out = _terms_of(res, ga, gb)
    out.update(a=la, b=lb)
```

### caller `scripts/pc_eval_build_m.py:164-192` (references `_by_channel_scorer`)

```python
    mse = sc.get("feature_mse") or {}
    row = []
    for ch in CHANNELS:
        row.extend(float(x) for x in mse.get(ch, []))
    out.update(a=la, b=lb, va=va, vb=vb, same=bool(same),
               objects=[la, lb], mse=row)
    return out


def _score_enroll(task):
    """L3 enrollment pair scoring (worker): raw by_channel agreements."""
    (ka, kb) = task
    ga = _EV[ka]
    gb = _EV[kb]
    s = PL._by_channel_scorer(ga, gb)
    return (ka, kb, s)


def _pool(fn, tasks, workers):
    if workers and int(workers) > 1 and len(tasks) > 1 \
            and mp.get_start_method() == "fork":
        with mp.Pool(processes=int(workers)) as pool:
            return pool.map(fn, list(tasks), chunksize=4)
    return [fn(t) for t in tasks]


def _pool_log(fn, tasks, workers, label, every=24):
    """_pool with progress logging (multi-view phases are long; the
    operator must be able to see phase rates, not just completions)."""
```

### caller `scripts/pc_eval_video.py:1-18` (references `Evidence`)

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
  enrollment therefore abstains (`observable_z` unknown) on real
  photos; Stage-3 abstains with <2 confirmed parts.  Dynamics of
  L3/L6a on depth-bearing data are covered by the synthetic dense
```

### caller `scripts/pc_eval_video.py:42-70` (references `StoredObject`)

```python
import time
from pathlib import Path

import cv2
cv2.setNumThreads(1)  # [Build Z7a determinism] threaded LK/flow reductions are scheduling-dependent; single-thread for reproducible traces
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import similarity_scoring.calibration as CAL
import fixed_features.frontend as frontend
from channels_placemap.placemap import build_place_map
from similarity_scoring.pipeline import StoredObject
from similarity_scoring.recognition import ViewGraph
from channels_placemap.continuity import build_channel_geometries
from motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from motion_ego_rigidity.fg_split import _spread_cells, split_bg_fg
import orchestrator.runner as R
from orchestrator.runner import Stage1Runner
from dataclasses import replace as _dc_replace  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
import motion_ego_rigidity.dorsal as _DOR
import geometry_3d.bundle3d as _B3D
import geometry_3d.camera_adapter as _CA
from similarity_scoring.correspondence import match_pair as _match_pair
from similarity_scoring.correspondence import NoCorrespondence as _NoCorr

```

### caller `scripts/pc_eval_video.py:254-282` (references `match_pair`)

```python
    b = max(1, min(band, h // 4, w // 4))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    m = np.zeros((h, w), bool)
    m[:b] = m[-b:] = True
    m[:, :b] = m[:, -b:] = True
    frac = float((mag[m] > grad_thresh).mean())
    return frac >= min_frac, frac


# ---------------------------------------------------------- [Build U]
# Real triangulated geometry modes.  Depths fed to the runner come
# ONLY from dorsal.orbit_depth triangulations of real correspondences
# (match_pair at enrollment; LK two-step tracks per step) under
# explicitly-labelled camera models:
#   mode "herz": real calibrated EPFL poses (.png.P), loaded through
#                camera_adapter.CameraTable.from_colmap_txt.
#   mode "ring": COIL-20 turntable ring assumption (5deg steps,
#                stated radius/focal; sign probed, see t-results).
# orbit_depth returns ORTHOGRAPHIC signed depths (px rel. centroid);
# conversion to the runner's metric camera depth uses a scale/shift
# fit: Herz via DLT triangulation under the real P matrices on the
# enrollment pairs; ring via the stated model (a=D, b=+-D/f).


def _rq_from_P(P):
    """P (3x4) -> (K, R_wc, C) with K upper-triangular, det(R)=+1."""
    M = np.asarray(P, float)[:, :3]
```

### caller `attention_memory/attention_wiring.py:21-49` (references `PRE_GATE_TOP_M`)

```python
import similarity_scoring.correspondence as correspondence
import similarity_scoring.retrieval as retrieval
import similarity_scoring.variable_similarity as vsim


def circle_region(circle):
    """AttentionCircle.region -> validated (cx, cy, extent) for repo ROI APIs."""
    region = tuple(float(v) for v in circle.region)
    if len(region) != 3 or not all(map(isfinite, region)) or region[2] <= 0:
        raise ValueError('invalid attention region')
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
```

### caller `attention_memory/attention_wiring.py:50-78` (references `match_pair`)

```python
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
    return {'top': top, 'scores': scores, 'report': report}


def match_with_residual(pm_a, pm_b, *, circle=None, region=None, **match_kwargs):
    """Wrap correspondence.match_pair + post_affine_residual_report.

    Uses raw ``a_matrix`` / ``translation`` from the match result when the
    repo later exposes them; otherwise falls back to SharedAlignment (with
    ``reconstructed_without_shear=True``).
    """
    if region is None and circle is not None:
        region = circle_region(circle)
    if region is None and "region" in match_kwargs:
        region = match_kwargs.pop("region")
    #: [Build P] the circle region lives in map-A (query) pixel
    #: coordinates: scope it to side A only.  The candidate map may
    #: live in a centered/different frame (smoke fixtures warp B
    #: into centered coords), where a both-sides gate keeps 0
    #: places and relied on the degenerate-region fallback.
```

### caller `attention_memory/attention_wiring.py:88-116` (references `query_weights`)

```python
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


def _channel_mask(value):
    if isinstance(value, Mapping):
        return tuple(bool(value.get(ch, False)) for ch in CHANNELS)
    flags = tuple(bool(v) for v in value)
    if len(flags) != len(CHANNELS):
        raise ValueError('channel mask must follow CHANNELS')
    return flags
```

### caller `diagnostics_eval/diagnostics.py:1-26` (references `STAGE1_CUTOFF`)

```python
"""Measurement-only diagnostics for Percept6 / M70.

Measure Stage-1 recall and spatial residuals after affine alignment.
No changes to retrieval, matching, or evidence.
"""
from __future__ import annotations

from math import cos, sin

import numpy as np

from similarity_scoring.retrieval import STAGE1_CUTOFF


def _cosine_z_order(q, c):
    """Match M70 Stage 1 (retrieval.pre_gate): cohort z-scored cosine.

    Per-dim candidate mean/std, clip z to [-4, 4], cosine similarity, then
    rank by similarity (rounded to 12 decimals) with candidate index as a
    deterministic tie-break.  Replicated here so diagnostics stay readable
    while the M70 feature flag is off.
    """
    mu = c.mean(axis=0)
    sd = c.std(axis=0) + 1e-9
    cz = np.clip((c - mu) / sd, -4.0, 4.0)
    qz = np.clip((q - mu) / sd, -4.0, 4.0)
```

### caller `diagnostics_eval/diagnostics.py:44-72` (references `STAGE1_CUTOFF`)

```python
    Also report any-hit at a budget of K views. Macro-average over
    queries with gallery positives. No exact target view IDs are assumed.
    """
    if metric not in ('cosine_z', 'euclidean'):
        raise ValueError("metric must be 'cosine_z' or 'euclidean'")
    ids = tuple(cand_objects)
    queries = tuple(query_objects)
    ks = tuple(ks)
    n = len(ids)
    if n != len(cand_summaries) or len(queries) != len(query_summaries):
        raise ValueError('summary and label counts differ')
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError('expected positive integer budgets')
    report = dict(n_cand=n, n_query=len(queries), metric=metric,
                  stage1_bypassed_by_gate=n <= STAGE1_CUTOFF,
                  note=('coarse_gate skips Stage 1 at n_cand <= '
                        f'{STAGE1_CUTOFF}; measured directly' if n <= STAGE1_CUTOFF
                        else 'direct Stage-1 measurement'))
    def matrix(rows):
        a = np.asarray(rows, dtype=float)
        if not np.isfinite(a).all() or not a.size:
            raise ValueError('expected finite nonempty vectors')
        return a.reshape(len(rows), -1)

    counts = {k: np.zeros(3) for k in ks}
    used = 0
    if n and queries:
        q, c = matrix(query_summaries), matrix(cand_summaries)
        if q.shape[1] != c.shape[1]:
```

### caller `diagnostics_eval/evaluation.py:173-201` (references `place_features`)

```python
                    continue
                img, mask = render_scene(spec, kind, size, clutter=clutter)
                views[split][oid][vname] = _build_vg(root, oid, vname, img)
                masks[split][oid][vname] = mask
    return {"views": views, "masks": masks, "size": int(size)}


# ------------------------------------------------------------ BAG & helpers
def bag_score(query_pm: PM.PlaceMap, cand_pm: PM.PlaceMap,
              keep_channels: Optional[Sequence[str]] = None) -> float:
    """Plain patch-matching baseline: bag-of-Places chamfer similarity."""
    version = CT.descriptor_version_of_readouts(query_pm.readouts)
    if CT.descriptor_version_of_readouts(cand_pm.readouts) != version:
        raise ValueError("descriptor version mismatch in bag_score")
    fa = RT.place_features(query_pm)
    fb = RT.place_features(cand_pm)
    kq = RT.PRE_GATE_KQ
    q = fa[:int(kq)] if kq is not None and len(fa) > int(kq) else fa
    c = fb
    dims = CT.readout_dims_for(version)
    slices = []
    off = 0
    for ch in CHANNELS:
        dim = int(dims[ch])
        if keep_channels is None or ch in keep_channels:
            slices.append((off, off + dim, dim))
        off += dim
    if not slices:
        return 0.0
```

### caller `diagnostics_eval/evaluation.py:232-260` (references `EDGE_TERMS`)

```python
    for ch in CHANNELS:
        m = np.asarray(fm[ch], dtype=np.float64)
        T = float(temps[ch])
        parts.append(np.exp(-m / max(T, 1e-9)))
    return np.concatenate(parts)


def _edge_row(scores: dict) -> np.ndarray:
    et = scores.get("edge_terms")
    if isinstance(et, dict):
        rows = []
        for ch in CHANNELS:
            v = et[ch]
            if isinstance(v, dict):
                rows.append([float(v.get(term, 0.0)) for term in VS.EDGE_TERMS])
            else:
                rows.append([float(x) for x in np.asarray(v).ravel()])
        return np.asarray(rows, dtype=np.float64)
    arr = np.asarray(et, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == len(CHANNELS):
        return arr
    if arr.ndim == 2 and arr.shape[1] == len(CHANNELS):
        return arr.T
    return np.ones((len(CHANNELS), len(VS.EDGE_TERMS)), dtype=np.float64)


def fit_profile(fit_views: dict,
                fit_ids: Sequence[str] = FIT_OBJECTS
                ) -> Tuple[VS.VariableSimilarity, MO.MotifModel, dict]:
```

### caller `diagnostics_eval/evaluation.py:266-294` (references `match_pair`)

```python
                      "rot90" if "rot90" in v else "base"))
        if "warm" in v:
            pairs.append((oid, True, oid, "base", "warm"))
    for a in fit_ids:
        for b in fit_ids:
            if a < b:
                pairs.append((a, False, b, "base",
                              "rot90" if "rot90" in fit_views[b]
                              else "base"))
    X, E, y, objs = [], [], [], []
    for oid, lab, other, va, vb in pairs:
        qa = fit_views[oid][va]
        cb = fit_views[other][vb]
        try:
            res = COR.match_pair(qa.places, cb.places, geoms_a=qa.channels,
                                 geoms_b=cb.channels, diagnostics=True,
                                 vsim_mode="fixed", repetition_weighting=False,
                                 query_weighting=False, motif_max_edges=2)
        except COR.NoCorrespondence:
            continue
        sc = res["scores"]
        X.append(_feature_row(sc))
        E.append(_edge_row(sc))
        y.append(bool(lab))
        objs.append(oid)
    profile = VS.fit_m70_similarity(
        np.asarray(X, dtype=np.float64), y, objs,
        edge_matrix=np.asarray(E, dtype=np.float64),
        min_support=3, mode=VS.ACTIVE_VSIM_MODE)
```

### caller `learned_atoms/fit_artifacts.py:5-33` (references `fit_evidence`)

```python
``assert_split_hygiene``; instance_group isolation is a split-level
property enforced fail-closed before any fitting):

* ``global_mean`` / ``global_spread`` (g_j) per v3 form - per-dim
  location/scale over FIT blocks (valid dims only; spread floored
  relative to |mean| so a constant FIT dim cannot explode dz).
  Global weights are FIXED at 1.0 (no learned per-dim weights in
  2.5a).
* ``READOUT_TEMPERATURE_V3`` (T_c) per form - label-free, fitted by
  bisection on FIT cross-pairs so the mean random-pair agreement
  ``exp(-d_raw / T_c)`` equals e^-1 (the v2 convention).
* ``min_dims_c`` per form (``v3_basis.MIN_DIMS``, frozen).
* ``L_c^raw`` per form - LLR curves over the calibration similarity
  ``sim_cal = 1 / (1 + exp(clip(d_raw / T_c, -60, 60)))`` fitted with
  ``matching.m70.calibration.fit_evidence`` (chance frozen at 0.0).
  A curve ABSTAINS (None) below ``MIN_PAIRS_PER_CURVE`` valid
  positive or negative FIT pairs.

Raw distance (per form): bounded per-dim kernel
``d_raw = mean_{j in V} (1 - exp(-dz_j^2 / T_dim,c))`` with
``V = mask(a) & mask(b)`` and ``dz_j = (a_j - b_j) / g_j``; ``None``
(abstain) when ``|V| < min_dims_c``.  [2.5a audit] the unbounded
mean-dz^2 let one corrupted dim (shadow crossing a ring) sink a
true pair; the bounded kernel (v2's proven per-dim combination)
caps per-dim damage at 1 and closed half the SURFACE dev gap.
``T_dim,c`` is FIT-only label-free (mean FIT-negative kernel
agreement = e^-1, v2 convention).  The invariance similarity is
``sim_inv = exp(-d_raw / T_c)`` (NOT the sigmoid - the sigmoid is
only the calibration input).  Zero masks: any ``*mask*`` keyword to
```

### caller `learned_atoms/fit_artifacts.py:58-86` (references `SCHEMA`)

```python
    "BOUNDARY": V3.BOUNDARY_FORMS, "COLOUR": ("COLOUR",),
    "SURFACE": ("SURFACE",), "LAYOUT": V3.LAYOUT_FORMS,
}
RELATION_RAW = "raw"
MIN_PAIRS_PER_CURVE = 200

#: [2.5b] diagnostic reporting floor: per-form RAW (pre-curve)
#: TPR@1%FPR must reach this on BOTH held-out splits (dev + test)
#: for a GO verdict in the --full report.  Reporting only -- no
#: production gate consumes it; 0.50 = at least half the positives
#: recovered at a 1% false-positive budget.
REPORT_FLOOR_TPR = 0.50
#: per-dim spread floor: max(std, SPREAD_FLOOR_REL * (1 + |mean|))
SPREAD_FLOOR_REL = 1e-3
SCHEMA = "atoms-fit-v4"  # [1D.5] FORM_DIMS changed (BASIS v6: SURFACE 12, LAYOUT-pol 35, LAYOUT-ax 18, BOUNDARY-full 18, COLOUR 8)


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


# --------------------------------------------------------------- globals
def compute_globals(blocks_by_form: Mapping[str, Iterable[V3.V3Block]],
                    **kw) -> Tuple[Dict[str, Tuple[float, ...]],
                                   Dict[str, Tuple[float, ...]]]:
```

### caller `learned_atoms/fit_artifacts.py:273-301` (references `LLRCurve`)

```python
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if float(np.mean(np.exp(-ds / mid))) > target:
            hi = mid
        else:
            lo = mid
    return float(math.sqrt(lo * hi))


# ----------------------------------------------------------------- curves
def fit_form_curve(form: str, d_pos: Sequence[Optional[float]],
                   objs_pos: Sequence[Tuple[str, str]],
                   d_neg: Sequence[Optional[float]],
                   objs_neg: Sequence[Tuple[str, str]],
                   temperature: float, **kw) -> Optional[LLRCurve]:
    """Fit L_c^raw for one form, or None (abstain) when either class
    has < MIN_PAIRS_PER_CURVE valid (finite, non-abstained) pairs or
    the calibrator returns the neutral zero-signal curve."""
    _reject_mask_kwargs(kw)
    if form not in FORMS:
        raise ValueError("unknown form %r" % (form,))
    # [Audit] zip would silently truncate mismatched lists — fail loud.
    if len(d_pos) != len(objs_pos) or len(d_neg) != len(objs_neg):
        raise ValueError(
            "distances/objs length mismatch for %s: pos %d/%d neg %d/%d"
            % (form, len(d_pos), len(objs_pos), len(d_neg), len(objs_neg)))
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
```

### caller `motion_ego_rigidity/dorsal.py:1438-1466` (references `CommonFateSocket`)

```python


def _residual_field(pm, disp):
    return MotionField(tuple(
        Flow(p.place_id, float(disp[p.place_id][0]), float(disp[p.place_id][1]),
             coherence=1.0, confidence=1.0, state="measured")
        if p.place_id in disp else Flow(p.place_id, reason="unmatched")
        for p in pm.places))


def common_fate_fg_weights(pm, prev_xy_by_tid, cur_xy_by_tid, place_to_tid, *,
                           ego_transform=None, prev_fg_weights=None, tolerance_px=0.75,
                           min_fg_speed_px=0.75, rigidity_floor=None,
                           field_builder=None):
    """Returns (CueResult, Scene | None, CommonFateSocket | None).
    ego_transform=None means identity; only pass None for a static camera."""
    from similarity_scoring.salience import CommonFateSocket

    name, held = "common_fate", dict(prev_fg_weights or {})
    s, R, t = ego_transform or (1.0, np.eye(2), np.zeros(2))
    disp = {}
    for p in pm.places:
        tid = place_to_tid.get(p.place_id)
        if tid in prev_xy_by_tid and tid in cur_xy_by_tid:
            d = np.asarray(cur_xy_by_tid[tid], float) - (
                s * R @ np.asarray(prev_xy_by_tid[tid], float) + t)
            if np.isfinite(d).all():
                disp[p.place_id] = d
    if len(disp) < 4:
```

### caller `motion_ego_rigidity/dorsal.py:1483-1511` (references `CommonFateSocket`)

```python
    disp = _sm
    speed = {i: float(np.linalg.norm(d)) for i, d in disp.items()}
    if sum(v >= min_fg_speed_px for v in speed.values()) < 2:
        reason = "static_object_hold" if held else "no_independent_motion"
        return _cue_abstain(name, reason, place_weights=held), None, None

    scene = analyze(pm, (field_builder or _residual_field)(pm, disp), tolerance=tolerance_px,
                    rigidity_floor=rigidity_floor)
    weights = {i: 0.9 * w for i, w in held.items()}
    for i, v in speed.items():
        now = float(np.clip(v / min_fg_speed_px - 0.5, 0.0, 1.0))
        weights[i] = max(now, weights.get(i, 0.0))
    result = CueResult(name, True, float(len(disp) / len(pm.places)), place_weights=weights,
                       values={"ego_assumed_static": ego_transform is None})
    return result, scene, CommonFateSocket.from_scene(scene)


def _reaches(graph, start, goal):
    stack, seen = [start], set()
    while stack:
        u = stack.pop()
        if u == goal:
            return True
        if u not in seen:
            seen.add(u)
            stack.extend(graph.get(u, ()))
    return False


```
