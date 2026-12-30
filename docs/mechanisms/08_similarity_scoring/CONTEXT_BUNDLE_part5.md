### `matching/m70/placemap.py:74-677` — def `build_place_map`

```python
def build_place_map(path: str, *, view_id: str, object_id: str,
                    target: int = PLACE_TARGET,
                    region: Optional[Sequence[float]] = None,
                    pool_mode: str = "point",
                    frame_mode: str = "radial",
                    boundary_orient_mode: str = "hist8",
                    boundary_flag_mode: str = "soft",
                                        colour_constancy: Optional[str] = None,
                    surface_lum_only: bool = True,
                    frame_source: str = "anchors",
                    structure_mode: str = "canonical_moments",
                    descriptor_version: str = CT.DEFAULT_DESCRIPTOR_VERSION,
                    view_input: Optional[frontend.ViewInput] = None,
                    support_radius: Optional[float] = None,
                    coverage_fill: bool = True,  # [Part 4] sole path (param kept for call-site compat; value ignored)
                    interior_map: Optional[np.ndarray] = None) -> PlaceMap:
    """One view image -> its shared Place map + four-slot readouts.

    Sources are strictly
    ``frontend.load_view``: graph anchors, signatures and dense measurements,
    with no masks. A caller may supply that snapshot as ``view_input``.

    Readout and region options:
    * ``region`` -- fovea ROI ``(cx, cy, extent)``; only anchors inside it
      enter candidates and ``object_frame``.
    * ``pool_mode`` -- "point" (bilinear at the 24 polar sites, default) or
      "area" (true small box/disk area mean at each site, M5).
    * ``frame_mode`` -- "radial" (default) or "polarity_gated" (gradient
      polarity wins at every radius when local coherence clears the floor).
    * ``boundary_orient_mode`` -- "hist8" (default) or "fourier" (Fourier magnitudes).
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
    * ``descriptor_version`` -- "v1" only (58/60/33/29).  The compact
      v2 descriptor, its fg_mask/typed_structure gating and the
      FgMaskAbstain candidate gate were deleted in Part 3 (superseded
      by the atoms v3 basis); other values raise fail-closed.
    * ``support_radius`` -- [Build Z5 opt-in] explicit pooling support
      (px) overriding ``SUPPORT_FRAC * extent``; ``None`` (default) is
      bit-identical.  The tracked lane pins this to the enrollment
      scale so region-gated rebuilds pool descriptors at the same
      scale as enrollment instead of the region-shrunk extent scale.
    * ``coverage_fill`` -- [Build Z5 opt-in] when True, the grid-site
      phase may pick from ALL candidates (not only the top-activity
      ``GRID_MAX_NODES`` pool), so low-texture interior regions get
      their nearest candidates instead of only high-contrast peaks.
    """
    if pool_mode not in ("point", "area"):
        raise ValueError("unknown pool_mode %r" % (pool_mode,))
    if frame_mode not in ("radial", "polarity_gated"):
        raise ValueError("unknown frame_mode %r" % (frame_mode,))
    if boundary_orient_mode not in ("hist8", "fourier"):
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
    fig_map, uniform_border = figure_weight_map(img)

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
    if frame_source == "objectness":
        if len(dense_pts):
            all_pts = np.vstack([frame_pts, dense_pts])
            d_acts = np.asarray([max(float(n.activity), 0.0) for n in nodes], dtype=np.float64)
            g_acts = np.ones(len(frame_pts), dtype=np.float64) * (float(d_acts.mean()) if len(d_acts) else 1.0)
            w_obj = np.concatenate([g_acts, d_acts])
        else:
            all_pts = frame_pts
            w_obj = np.ones(len(frame_pts), dtype=np.float64)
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
        else:
            if uniform_border:
                centroid, extent, core_r = _weighted_object_frame(
                    frame_pts, _fig_vals(frame_pts))
            else:
                centroid, extent, core_r = object_frame(frame_pts)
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
                           else colour_fields(img, effective_constancy))
    #: [AUDIT 3] scale-proportional smoothing: gradients/Hessians over
    #: sigma = support_r/8 grey, not raw 1-px noise.
    # Illuminant correction is for colour evidence only. Geometry and
    # shading measure the original scene luminance, without chromatic gains.
    grey, grey_sm, gx, gy, grad_mag = smoothed_grey_grad(img, support_r)
    gxx_map = np.gradient(gx, axis=1)               # d(gx)/dx on smoothed grey
    gyy_map = np.gradient(gy, axis=0)               # d(gy)/dy
    gxy_map = 0.5 * (np.gradient(gx, axis=0) + np.gradient(gy, axis=1))
    #: [v2.1] coarse low-frequency colour pass (sigma = support_r / 2) for
    #: stable L* identity / contrast and coarse chroma (fast gaussian_filter).
    from scipy.ndimage import gaussian_filter as _gfilter
    if surface_lum_only:
        #: [Build F3 / #1] PURE log-difference (see `surface_activity_map`):
        #: `grey_sm` is log-luminance (<= ~0), so the old Weber division by
        #: max(grey_bg, 0.05-floor) was ~1/0.05 = 20x almost everywhere.
        act_map = surface_activity_map(grey_sm, support_r, gaussian=_gfilter)
    coarse_sigma = max(1.0, 0.5 * float(support_r))
    coarse_L = _gfilter(L_map, sigma=coarse_sigma)
    coarse_chroma = _gfilter(np.hypot(A_map, B_map), sigma=coarse_sigma)
    #: [Build F] smooth-shading gradient is ALWAYS raw luminance.
    shade_L = _gfilter(raw_L, sigma=coarse_sigma)
    _shade_gy, _shade_gx = np.gradient(shade_L)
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
    _vc_raw, _lin = _snr_valid_mask(grey, img)
    valid = (grey > V2_SHADOW_MIN) & (grey <= 1.0)
    #: [S2.2-6] valid_col strictly intersects the luminance range
    #: unconditionally -- identical definition to _view_precompute
    #: (the former uniform-border waiver was a no-op: grey <=
    #: max channel, so _vc_raw already implies grey < V2_CLIP_MAX).
    valid_col = _vc_raw & (grey > V2_SHADOW_MIN) & (grey < V2_CLIP_MAX)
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
    _lum_bg = _gfilter(_lg_rank, sigma=max(1.0, float(support_r)))
    lum_act_map = np.abs(_lg_rank - _lum_bg)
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
    # Preserve dense activity in un-clipped views. As selective channel
    # clipping increases, blend toward median per-channel local contrast
    # so a clipped channel cannot dominate the candidate cutoff.
    #: [Build F] ranking contrast and saturation fallback use raw scene
    #: luminance only (never RGB chroma / chromatic dense activity).
    smooth = _gfilter(_lg_rank, sigma=1.0)
    local = _gfilter(_lg_rank, sigma=3.0)
    contrast = np.abs(smooth - local)
    px = np.clip(np.rint(xs).astype(int), 0, grey.shape[1] - 1)
    py = np.clip(np.rint(ys).astype(int), 0, grey.shape[0] - 1)
    dense_ids = [i for i, k in enumerate(cand_node)
                 if k >= 0 and getattr(nodes[k], "scale_index", None) == GRID_SCALE_INDEX]
    #: [Build F3 / #14] `grey` here is LINEAR light: the 248/255 and 7/255
    #: sRGB-code thresholds must be converted with `srgb_to_linear`
    #: BEFORE comparing against it (the old raw comparison treated
    #: 248/255 = 0.9725 as a linear value, starting the ramp at sRGB
    #: ~251 instead of 248 and compressing the blend window).
    from perception.filters import srgb_to_linear
    _clip_lo = float(srgb_to_linear(np.array([248.0 / 255.0]))[0])
    _clip_hi = float(srgb_to_linear(np.array([255.0 / 255.0]))[0])
    high = np.clip((grey - _clip_lo) / max(_clip_hi - _clip_lo, 1e-9),
                   0.0, 1.0)
    selective_clip = high
    # A small saturated highlight should not switch the whole rank policy.
    robust_mix = min(1., 12. * float(selective_clip.mean()))
    if robust_mix == 0.:
        rank = dense_acts
    else:
        fallback = contrast[py, px]
        fallback = fallback / max(float(fallback.max()), 1e-12)
        rank = (1. - robust_mix) * dense_acts / act_scale
    def grid_key(i):
        strength = rank[cand_node[i]]
        if robust_mix:
            strength += robust_mix * fallback[i]
        return (-round(float(strength), 9), *_seed_key(cands[i])[1:3],
                round(float(ys[i]), 6), round(float(xs[i]), 6), cand_node[i])
    dense_ids.sort(key=grid_key)
    #: [Part 4] coverage fill sole path (was the [Build Z5] opt-in):
    #: grid sites keep their coverage role but may pick the nearest
    #: candidate of ANY salience: low-activity interior candidates
    #: (smooth object parts) are no longer starved by the
    #: top-``GRID_MAX_NODES`` activity pool.
    pool = list(range(n))
    pool = np.asarray(pool, dtype=np.int64)
    spacing = math.sqrt(math.pi / (want * GRID_SITE_FACTOR)) * core_r
    if spacing > 1e-6:
        ca, sa = math.cos(seed_orientation), math.sin(seed_orientation)
        limit = int(math.ceil(core_r / spacing))
        sites = sorted((i*i + j*j, i, j)
                       for i in range(-limit, limit + 1)
                       for j in range(-limit, limit + 1)
                       if (i*i + j*j) * spacing**2 <= core_r**2 + 1e-9)
        available = np.ones(len(pool), dtype=bool)
        for _, i, j in sites:
            if len(accepted) >= want or not available.any():
                break
            sx = centroid[0] + spacing * (i * ca - j * sa)
            sy = centroid[1] + spacing * (i * sa + j * ca)
            dist = np.where(available, np.hypot(xs[pool] - sx, ys[pool] - sy), np.inf)
            k = int(np.argmin(dist))
            ci = int(pool[k])
            available[k] = False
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
        #: scale-normalized curvature of the supporting structure at the anchor
        #: (mean Hessian principal response x extent; dimensionless, bounded).
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        #: [v2.1] REAL signed isophote curvature (replaces the Laplacian
        #: trace, which mixed edge contrast/width with curvature):
        #:   kappa = -(gy^2*gxx - 2*gx*gy*gxy + gx^2*gyy) / |grad|^3
        #: gated to 0.0 where gradient magnitude or local coherence is below
        #: the floor, scaled by extent, clipped to [-5, 5].  Distinguishes
        #: convex/concave contour bends; same sign on a C-curve, opposite
        #: sign on an S-curve.
        curv_norm = isophote_curvature(
            float(gx[iy, ix]), float(gy[iy, ix]),
            float(gxx_map[iy, ix]), float(gxy_map[iy, ix]),
            float(gyy_map[iy, ix]), float(coherence), float(extent))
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
                                   interior_map=interior_map)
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
                      figure_weight=fw, edge_flags=edge_flags)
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
                    colour_constancy=effective_constancy)
```

### `matching/m70/placemap_frame.py:217-234` — def `_in_region`

```python
def _in_region(pts: np.ndarray, region: Optional[Sequence[float]]) -> np.ndarray:
    """Boolean mask of points inside ``region=(cx, cy, extent)``.

    The fovea region is the disk of radius ``extent / 2`` around (cx, cy);
    ``None`` keeps every point.  Works for an (N, 2) array or an empty one.
    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if region is None:
        return np.ones(len(arr), dtype=bool)
    if len(region) != 3:
        raise ValueError("region must be (cx, cy, extent), got %r" % (region,))
    cx, cy, ext = float(region[0]), float(region[1]), float(region[2])
    if not (math.isfinite(cx) and math.isfinite(cy)
            and math.isfinite(ext) and ext > 0.0):
        raise ValueError("region must be finite with extent > 0")
    if not len(arr):
        return np.zeros(0, dtype=bool)
    return np.hypot(arr[:, 0] - cx, arr[:, 1] - cy) <= 0.5 * ext
```

### caller `p6ext/runner.py:14-42` (references `NoCorrespondence`)

```python
import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import query_weighting as QW
from matching.m70.camera_adapter import validate_rotation
from matching.m70 import bundle3d as _bundle3d
from matching.m70 import dorsal as _dorsal
from matching.m70.continuity import build_channel_geometries, extract_form_cues
from matching.m70.contracts import CHANNELS, PlaceMap
from matching.m70.correspondence import NoCorrespondence, match_pair
from matching.m70.correspondence_score import _unified_channel_sum
from matching.m70.placemap import build_place_map
from matching.m70.verify3d import (cloud_depth_order_edges,
                                   depth_order_agreement, planar_twin,
                                   verify_cloud)
from perception.local_difference import DenseField

from .accumulate import Evidence
from .adapters import require_frame, verify_anchor
from .deform import DeformGraph, fit_similarity_2d
from .ego import EgoRegime, classify_ego_regime, estimate_ego
from .keyframe import (AnchorResult, KeyframeController, PartObs, Ports,
                       Status, TopDownBelief)
from .projectors import Ortho, Pinhole, fit_pose
```

### caller `p6ext/runner.py:116-144` (references `match_pair`)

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

### caller `p6ext/runner.py:416-444` (references `match_pair`)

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

### caller `scripts/build_atoms_fit.py:45-73` (references `fit_evidence`)

```python

import numpy as np

import cv2  # scripts-only
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from matching.atoms import fit_artifacts as FA  # noqa: E402
from matching.atoms import tracks, v3_basis as V3  # noqa: E402
from matching.m70 import placemap as PM  # noqa: E402
from matching.m70.placemap_readouts import smoothed_grey_grad
from matching.m70.placemap_v2_precompute import _view_precompute
from matching.m70.calibration import fit_evidence  # noqa: E402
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

### caller `scripts/build_atoms_fit.py:482-510` (references `fit_evidence`)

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
    from matching.m70.calibration import fit_evidence as _fe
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

### caller `scripts/build_atoms_fit.py:553-581` (references `SCHEMA`)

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

### caller `scripts/co3d_eval_adapter.py:49-77` (references `ViewGraph`)

```python
H = importlib.util.module_from_spec(spec)
sys.modules["pc_eval_build_h"] = H
spec.loader.exec_module(H)

import numpy as np  # noqa: E402

from matching.m70 import bundle3d as B3D  # noqa: E402
from matching.m70 import correspondence as COR  # noqa: E402
from matching.m70 import dorsal as DOR  # noqa: E402
from matching.m70 import verify3d as V3  # noqa: E402
from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import variable_similarity as VS  # noqa: E402
from matching.m70.camera_adapter import (  # noqa: E402
    CameraTable, build_frame_graph, normalize_scale)
from matching.m70.recognition import ViewGraph  # noqa: E402


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _sanitize(view_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(view_id))
    return s[:100] or "view"


def _resolve_image(image_root: Path, view_id: str):
    cand = image_root / str(view_id)
    if cand.exists():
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
from matching.atoms import fit_artifacts as FA
from matching.atoms import tracks as TR
from matching.atoms import v3_basis as V3
from matching.m70.calibration import fit_evidence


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

### caller `scripts/pc_eval_build_f.py:46-74` (references `ViewGraph`)

```python
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as CT                   # noqa: E402
from matching.m70 import calibration as CAL                          # noqa: E402
from matching.m70 import continuity as CON                           # noqa: E402
from matching.m70 import correspondence as COR                      # noqa: E402
from matching.m70 import diagnostics as DIAG                        # noqa: E402
from matching.m70 import evaluation as EV                           # noqa: E402
from matching.m70 import frontend                                   # noqa: E402
from matching.m70 import motifs as MO                               # noqa: E402
from matching.m70 import digests as DG                               # noqa: E402
from matching.m70 import placemap as PM                             # noqa: E402
from matching.m70.placemap_v2_precompute import PLACE_MIN
from matching.m70.recognition import ViewGraph                      # noqa: E402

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

### caller `scripts/pc_eval_build_f.py:214-242` (references `ViewGraph`)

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

### caller `scripts/pc_eval_build_f.py:243-271` (references `ViewGraph`)

```python
                     descriptor_version=descriptor_version,
                     scales=scales, temps=temps,
                     code_digests=_code_digests()))
    fp = cache_dir / "geoms" / (key + ".json")
    if fp.exists():
        raw = json.loads(fp.read_text("utf-8"))
        geoms = {ch: CT.ChannelGeometry.from_dict(raw["channels"][ch])
                 for ch in CHANNELS}
        return ViewGraph(pm, geoms)
    view = frontend.load_view(str(path))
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

### caller `scripts/pc_eval_build_h.py:43-71` (references `ViewGraph`)

```python
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as CT                   # noqa: E402
from matching.m70 import calibration as CAL                          # noqa: E402
from matching.m70 import continuity as CON                           # noqa: E402
from matching.m70 import correspondence as COR                      # noqa: E402
from matching.m70 import diagnostics as DIAG                        # noqa: E402
from matching.m70 import evaluation as EV                           # noqa: E402
from matching.m70 import frontend                                   # noqa: E402
from matching.m70 import motifs as MO                               # noqa: E402
from matching.m70 import digests as DG                               # noqa: E402
from matching.m70 import placemap as PM                             # noqa: E402
from matching.m70.placemap_v2_precompute import PLACE_MIN
from matching.m70.recognition import ViewGraph                      # noqa: E402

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

### caller `scripts/pc_eval_build_h.py:245-273` (references `ViewGraph`)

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

### caller `scripts/pc_eval_build_h.py:278-306` (references `ViewGraph`)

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

from matching.m70 import bundle3d as B3D                 # noqa: E402
from matching.m70 import correspondence as COR           # noqa: E402
from matching.m70 import dorsal as D                     # noqa: E402
from matching.m70 import evaluation as EV                # noqa: E402
from matching.m70 import placemap as PM                  # noqa: E402
from matching.m70 import verify3d as V                   # noqa: E402
from matching.m70.query_weighting import query_weights   # noqa: E402
from matching.m70.placemap_v2_precompute import PLACE_MIN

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

### caller `scripts/pc_eval_build_i.py:651-679` (references `query_weights`)

```python
        w_by_q = {}
        for q in labels:
            rows = {}
            for c in labels:
                rec = by_qc.get((q, c))
                if rec and rec.get("ok"):
                    rows[c] = {ch: float(rec["by_channel"][ch])
                               for ch in CHANNELS}
            if q not in rows:
                wins.append(False)
                continue
            if mode == "equal":
                w = {ch: 1.0 for ch in CHANNELS}
            else:
                qw = query_weights(rows, "uniform", reliability_mode=mode)
                w = {ch: (1.0 if qw.abstained else float(qw.weights[ch]))
                     for ch in CHANNELS}
            w_by_q[q] = w
            vals = {c: fused(q, c, w) for c in rows}
            wins.append(all(vals[q] > v for c, v in vals.items() if c != q))
        return float(np.mean(wins)), w_by_q

    eq, _ = weighted_top1("equal")
    std, w_std = weighted_top1("standard")
    agr_s, w_agr = weighted_top1("agreement_scaled")
    out = dict(
        n_queries=len(labels),
        bag_top1=top1(bag),
        build_h_bag_top1=0.917,
```

### caller `scripts/pc_eval_build_k.py:52-80` (references `ViewGraph`)

```python
I = importlib.util.module_from_spec(spec_i)
sys.modules["pc_eval_build_i"] = I
spec_i.loader.exec_module(I)

import numpy as np  # noqa: E402

from matching.m70 import bounded_knobs as BK  # noqa: E402
from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import correspondence as COR  # noqa: E402
from matching.m70 import evaluation as EV  # noqa: E402
from matching.m70 import pipeline as PL  # noqa: E402
from matching.m70 import query_weighting as QW  # noqa: E402
from matching.m70 import variable_similarity as VS  # noqa: E402
from matching.m70 import verify3d as V3  # noqa: E402
from matching.m70.recognition import ViewGraph  # noqa: E402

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

### caller `scripts/pc_eval_build_k.py:302-330` (references `ViewGraph`)

```python
    jobs = []
    for lab, folder in sorted(fit.items()):
        cat = lab.split("_")[1]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            jobs.append((str(cache_dir), str(pth), lab, vn))
    I._prewarm(cache_dir, jobs, [], 2)
    fit_views = {}
    for lab, folder in sorted(fit.items()):
        cat = lab.split("_")[1]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            pm = H.load_or_build_places(cache_dir, pth, lab, vn, size=SIZE,
                                        descriptor_version="v1")  # [Part 3] was "v2"
            fit_views[(lab, vn)] = ViewGraph(pm, None)
    return fit_views


# ------------------------------------------------------------------ arms
def _fused_score(rec, curves, combo, prior=None, conf=None):
    if not rec or not rec.get("ok"):
        return None
    total = 0.0
    for ch in rec["fuse"]:
        w = float(combo.get(ch, 1.0))
        if prior is not None:
            w *= float(prior.get(ch, 1.0))
        if conf is not None:
            w *= float(conf.get(ch, 1.0))
```

### caller `scripts/pc_eval_build_k.py:785-813` (references `ViewGraph`)

```python
        for tag in I.CHAIN_SEGMENT:
            p128 = I._ring128_path(cache_dir, folder, lab, tag)
            jobs_v.append((str(cache_dir), str(p128), lab, "%s@128" % tag))
    I._prewarm(cache_dir, jobs_p, jobs_v, args.workers)
    views = {}
    for lab in labels24:
        cat, folder = folder_of[lab]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            views[(lab, vn)] = H.load_or_build_view(
                cache_dir, pth, lab, vn, size=SIZE, descriptor_version="v1")  # [Part 3] was "v2"
        pth, _ = H._variant_image(eth, cat, folder, "warm", SIZE, cache_dir)
        pmw = H.load_or_build_places(cache_dir, pth, lab, "warm", size=SIZE,
                                     descriptor_version="v1")  # [Part 3] was "v2"
        views[(lab, "warm")] = ViewGraph(pmw, None)
    _log("CONFIRM views ready (%.0fs)" % (time.time() - t0))

    rel_by_q = {}
    knob_by_q = {}
    for lab in labels24:
        vg = views[(lab, "base")]
        rel_by_q[lab] = dict(QW.query_self_weights(
            vg.places, vg.channels).reliability)
        dec = BK.decide_channel_scales(rel_by_q[lab], params=vsim_v1)
        knob_by_q[lab] = {ch: float(d.scale) for ch, d in dec.items()}

    # ---- L3 refit: ring-enrolled views, normalized, counts audited -------
    global _EV
    _EV = {}
```

### caller `scripts/pc_eval_build_m.py:47-75` (references `ViewGraph`)

```python
I = importlib.util.module_from_spec(spec_i)
sys.modules["pc_eval_build_i"] = I
spec_i.loader.exec_module(I)

import numpy as np  # noqa: E402

from matching.m70 import bounded_knobs as BK  # noqa: E402
from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import correspondence as COR  # noqa: E402
from matching.m70 import evaluation as EV  # noqa: E402
from matching.m70 import pipeline as PL  # noqa: E402
from matching.m70 import query_weighting as QW  # noqa: E402
from matching.m70 import variable_similarity as VS  # noqa: E402
from matching.m70 import verify3d as V3  # noqa: E402
from matching.m70.recognition import ViewGraph  # noqa: E402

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

```

### caller `scripts/pc_eval_video.py:247-275` (references `match_pair`)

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

### caller `scripts/pc_eval_video.py:388-416` (references `match_pair`)

```python
        view = frontend.load_view(str(pth))
        pm = build_place_map(str(pth), view_id=f"{tag}:raw{i}", object_id=tag,
                             descriptor_version="v1", view_input=view)  # [Part 3] was "v2"
        pms.append(pm); views.append(view)
    return pms, views


def enroll_lifted(frames_sub, tag, tmp_root, R_list, Ps_sub=None,
                  ring_dist=None, ring_focal=None, bsign=1.0,
                  sigma_px=1.0, min_sin=0.15):
    """Enroll frame0 with REAL orbit_depth depths fused into frame0.

    Observations: direct pairs (0,j) + sequential pairs (i,i+1)
    reframed to frame0 (bundle3d.reframe_depth) with identity chained
    via match_pair alignments, fused with fuse_chained_points.
    Ortho->metric conversion: DLT fit under real P matrices if given
    (Herz), else ring (a=dist, b=bsign*dist/focal).
    Returns (stored, view0, (a0, b0), diag)."""
    pms, views = _raw_place_maps(frames_sub, tag, tmp_root)
    pm0, view0 = pms[0], views[0]
    n = len(pms)
    aligns = {}
    pair_ij = [(0, j) for j in range(1, n)] + [(i, i + 1) for i in range(1, n - 1)]
    for (i, j) in sorted(set(pair_ij)):
        try:
            aligns[(i, j)] = _match_pair(pms[i], pms[j])["alignment"]
        except Exception:
            aligns[(i, j)] = None
    by_id = [{pl.place_id: pl for pl in pm.places} for pm in pms]
```

### caller `matching/atoms/fit_artifacts.py:5-33` (references `fit_evidence`)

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

### caller `matching/atoms/fit_artifacts.py:58-86` (references `SCHEMA`)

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

### caller `matching/atoms/fit_artifacts.py:273-301` (references `LLRCurve`)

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

### caller `matching/m70/diagnostics.py:1-26` (references `STAGE1_CUTOFF`)

```python
"""Measurement-only diagnostics for Percept6 / M70.

Measure Stage-1 recall and spatial residuals after affine alignment.
No changes to retrieval, matching, or evidence.
"""
from __future__ import annotations

from math import cos, sin

import numpy as np

from matching.m70.retrieval import STAGE1_CUTOFF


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

### caller `matching/m70/diagnostics.py:44-72` (references `STAGE1_CUTOFF`)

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

### caller `matching/m70/dorsal.py:1323-1351` (references `CommonFateSocket`)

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
    from .salience import CommonFateSocket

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

### caller `matching/m70/dorsal.py:1368-1396` (references `CommonFateSocket`)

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

### caller `matching/m70/evaluation.py:421-449` (references `ViewGraph`)

```python
    for name in result["m70"]:
        for method in ("m70", "bag"):
            m = result[method][name]
            lines.append(f"{name:28s} {method:6s} {m['n_pos']:5d} {m['n_neg']:5d}"
                         f"  {m['abstain_pos']:7d} {m['abstain_neg']:7d}"
                         f"  {fmt(m['positive_mean'], '.4f'):>8s} {fmt(m['negative_mean'], '.4f'):>8s}"
                         f"  {fmt(m['margin'], '+.4f'):>7s}  {m['top1_accuracy']:.3f}")
    return "\n".join(lines)


@lru_cache(maxsize=160)
def _cached_view(root, label, vname, shape, pixels, target, edge_mode,
                 colour_constancy, surface_lum_only=True,
                 descriptor_version="v1"):
    from matching.m70.recognition import ViewGraph
    path = root / f"{label}_{vname}.png"
    Image.fromarray(np.frombuffer(pixels, dtype=np.uint8).reshape(shape)).save(path)
    view = frontend.load_view(path)
    pm = PM.build_place_map(str(path), view_id=f"{label}:{vname}",
                            object_id=f"obj/{label}", view_input=view, target=target,
                            colour_constancy=colour_constancy,
                            surface_lum_only=surface_lum_only,
                            descriptor_version=descriptor_version)
    return ViewGraph(pm, CON.build_channel_geometries(
        pm, str(path), edge_graph_mode=edge_mode, view_fields=view.fields))


def _build_vg(root: Path, label: str, vname: str, img: np.ndarray,
              colour_constancy: Optional[str] = None,
```

## Pin tests (index only — bodies live in tests/)

- `tests/dense_harness.py`: (helpers)
- `tests/test_atoms_part2_5a.py`: `test_artifact_roundtrip_and_guards`, `test_blob_layout_abstains_low_coherence`, `test_boundary_collapsed_survives_partial_occlusion`, `test_compute_globals_mean_spread_and_floor`, `test_fit_form_curve_gate_and_neutral_abstain`, `test_fit_kernel_temperature_bisection`, `test_fit_temperature_bisection`, `test_flat_patch_colour_pair_level_abstain`, `test_invariance_gate_exposure_and_rotation`, `test_old_artifact_schema_raises`, `test_raw_distance_mask_overlap_and_value`, `test_split_isolation_and_unlabelled_guards`, `test_textured_patch_layout_valid_small_radius`
- `tests/test_build_a2_place.py`: `test_a2_canonical_frame_surface_and_colour_invariant_to_90deg`, `test_a2_cluttered_border_abstains_with_weight_one`, `test_a2_place_stability_under_rotation_and_brightness`, `test_a2_real_pipeline_place_stability`, `test_a2_uniform_border_soft_figure_weight_prefers_object`
- `tests/test_build_a3_edges_correspondence.py`: `test_a3_amodal_link_surface_fold_border_ownership_symmetry`, `test_a3_arc_with_20deg_tangents_emits_cocircular`, `test_a3_border_ownership_does_not_swallow_vertex_or_amodal_cues`, `test_a3_collinear_corner_junction_and_graded_single_flag`, `test_a3_default_is_hungarian_dustbin_occlusion`, `test_a3_figure_weight_modulates_edges_and_pair_score`, `test_a3_fit_block_sign_contract`, `test_a3_geometry_only_conf_is_rotation_tolerant_and_feature_independent`, `test_a3_local_consistency_beats_single_global_affine_on_piecewise_depth`, `test_a3_parallel_lines_emit_parallel_not_cocircular`, `test_a3_r_geom_drops_on_noisy_alignment_and_conf_is_independent`, `test_a3_sparse_long_range_edges_and_decoupled_geom_photo_fields`, `test_a3_structure_survives_90_degree_rotation`, `test_a3_t_junction_and_vertex_reach_place_flags_and_family`, `test_a3_termination_is_capped_and_part_offset_has_no_agr_gate`
- `tests/test_build_b1_variable_similarity.py`: `test_b1_conf_and_r_geom_do_not_depend_on_readout_weights`, `test_b1_fit_feature_and_edge_kind_sign_and_bounds`, `test_b1_structure_modulation_both_directions_and_support_shrink`
- `tests/test_build_b2_repetition_motifs_query.py`: `test_b2_motif_blend_raises_score_without_overwriting_raw_evidence`, `test_b2_query_weighting_uses_only_query_self_evidence`, `test_b2_repetition_sharing_does_not_inflate_ten_duplicates`, `test_b2_three_place_motif_recurrence_cross_channel_and_perturbation`
- `tests/test_build_b3_wiring_eval.py`: `test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts`, `test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline`, `test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills`, `test_eth80_builder_split_and_view_cache`
- `tests/test_build_c2_structure.py`: `test_canonical_readout_quarter_turn`, `test_explicit_query_weights_change_fusion_not_channel_scores`, `test_motif_score_counts_distinct_query_centers`, `test_structure_relations_coexist_and_cover_middle_gap`
- `tests/test_build_d_matching.py`: `test_evaluation_reports_abstentions_without_inventing_scores`, `test_motifs_require_the_correct_shared_pair`, `test_proposals_trim_one_channel_without_changing_evidence`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_f_channel_independence.py`: `test_active_channels_gates_proposals_and_feature`, `test_build_place_map_v1_dims_and_gates`, `test_channel_independence_for_readouts_edges_and_repetition`, `test_collapsed_channel_does_not_collapse_default_proposals`, `test_colour_constancy_is_clutter_gated`, `test_descriptor_no_nan_on_flat_empty_and_tiny_patches`, `test_isoluminant_colour_stripes_do_not_change_non_colour_readouts`, `test_linear_fusion_keeps_dissenting_channel`, `test_match_pair_smoke_v1`, `test_retrieval_and_bag_work_for_v1`, `test_struct_floor_does_not_damp_other_channels_by_default`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_h.py`: `test_border_illuminant_applies_no_post_gain_clip`, `test_junction_grid_matches_bruteforce_including_borders`, `test_pose_known_invalid_views_fail_loudly_and_off_by_default`, `test_pose_known_orbit_still_abstains_on_degenerate_views`, `test_pose_known_restricts_candidates_upstream`, `test_query_weighting_prevents_corrupted_channel_dilution`
- `tests/test_build_i.py`: `test_bag_score_anchor_permutation_purity`, `test_canonical_frame_fusion_no_mixed_frames_overlap_inflation`, `test_chained_covariance_rotation_and_offdiagonals`, `test_depth_sign_resolved_by_depth_order_not_point_count`, `test_image_level_patch_permutation_bag_high_3d_rejects`, `test_orthographic_pose_det_plus_one_and_floors`, `test_place_bundle3d_separate_slots_and_summary`, `test_pose_known_llr_profile_no_out_of_band_leak`, `test_query_weights_agreement_scaled_all_collapse_abstains`, `test_query_weights_agreement_scaled_suppresses_babbling_channel`, `test_rigidity_split_hinged_two_part_splits`, `test_rigidity_split_rigid_object_no_split`, `test_verifier_rejects_descriptor_scrambled_correspondences`, `test_visibility_conditioned_dustbin_both_modes`
- `tests/test_build_j.py`: `test_channel_llr_curves_fit_dead_channel_flat`, `test_cloud_depth_order_edges_live_and_pose_transported`, `test_combo_weights_do_not_double_count_correlated_duplicate`, `test_condition_confidence_signed_llr_suppression`, `test_decide_channel_scales_all_channels_and_guard`, `test_llr_profile_roundtrip_and_legacy_backcompat`, `test_lm_refine_never_increases_robust_cost`, `test_part1a_coverage_cliff_flip_and_ablation`, `test_pipeline_unified_wiring_bypasses_knob`, `test_pose_floors_unchanged`, `test_ransac_recovers_at_matcher_noise_floor`, `test_ransac_recovers_pose_with_gross_outliers`, `test_stored_object_weights_enrollment_only_and_shrunk`, `test_unified_sum_formula_and_nonstacking`, `test_verify_accepts_correspondences_from_nonref_view`, `test_vsim_bad_dims_fail_loud`, `test_vsim_v1_bit_identical_and_roundtrip`, `test_vsim_v1_fit_and_eval`
- `tests/test_build_k.py`: `test_l3_mean_one_normalization_and_differentiation`, `test_l3_saturation_guard_and_counts_audit`, `test_l4_nonstacking_invariant_k3_modes`, `test_l4_reliability_only_and_smoothed_agreement`, `test_multiview_pool_parity_constants`, `test_smoothed_llr_monotone_bounded_and_ramped`, `test_smoothed_llr_zero_signal_neutral_and_legacy_default`
- `tests/test_build_l.py`: `test_chain_formation_type_hints_resolve`, `test_condition_confidence_finite_guards`, `test_decide_channel_scales_finite_filter`, `test_fit_channel_weights_default_mean_normalized`, `test_fit_combo_weights_bounded_lbfgsb`, `test_pose_known_diag_out_finite_and_efficient`, `test_query_self_weights_colour_view_guard`, `test_ring_order_cache_keys_link_order`, `test_run_query_single_pass_unified`, `test_unified_skips_coverage_multiply_and_modifiers`, `test_verify3d_planar_z0_recovers_and_depth_disambiguates`, `test_verify3d_rejects_nonfinite_cloud`, `test_verify3d_tilted_arbitrary_plane_recovers`
- `tests/test_build_m.py`: `test_camera_pose_validation`, `test_co3d_loader_dicts_and_gz`, `test_colmap_loader`, `test_end_to_end_synthetic_scene`, `test_filter_candidates_equivalence`, `test_frame_graph_band_and_determinism`, `test_fusion_gated_ranking_direction`, `test_fusion_helper_contract`, `test_hygiene_invariants`, `test_match_pair_pose_known_camera_pose_gate`, `test_normalize_scale_invariance`, `test_orbit_depth_equivalence_and_arbitrary_pose`, `test_resolve_camera_rejects_bad_inputs`, `test_tag_pose_equivalence_bundle3d`
- `tests/test_build_n.py`: `test_binder_module_deleted`, `test_cli_help_shows_build_n_defaults`, `test_cli_nochain_px_thresholds_scale_with_size`, `test_cli_nochain_summary_defaults_and_counters`, `test_co3d_focal_pair_and_principal_point`, `test_co3d_ndarray_R_T_records`, `test_co3d_pytorch3d_convention_exact`, `test_co3d_rejects_bad_focal_length`, `test_co3d_rejects_bad_principal_point`, `test_co3d_scalar_focal_expands_to_pair`, `test_co3d_unknown_convention_rejected`, `test_frame_graph_dot_clause_isolated_at_90deg`, `test_frame_graph_keeps_20_and_35deg_neighbors`, `test_frame_graph_rejects_150deg_flip`, `test_frame_graph_rejects_duplicate_and_keys_every_view`, `test_frame_graph_rejects_opposite_hemisphere_axes`, `test_frame_graph_rejects_roll_only_pair`, `test_lift_edge_obs_asserts_parent_frame`, `test_lift_edge_obs_parent_frame_exact_pins`, `test_member_anchor_three_view_overlapping_place_ids`, `test_structure_temperature_pinned`, `test_verify3d_is_tag_free`
- `tests/test_build_o.py`: `test_adapter_fit_view_pose_rotated_target`, `test_adapter_load_places_wires_geoms`, `test_chromatic_edge_opponent_signal_present`, `test_cohort_matrix_none_becomes_nan_rows_kept`, `test_colmap_txt_comments_blanks_nonmonotonic`, `test_colmap_txt_malformed_raises`, `test_fuse_chained_points_fallbacks`, `test_fuse_chained_points_information_form`, `test_mutual_feat_displacement_cap_rejects_far_identical`, `test_near_coherence_windowed_luminance`, `test_pooled_tensor_not_gated_by_flat_anchor_pixel`, `test_region_degenerate_fallback_keeps_matching_alive`, `test_region_mask_keeps_all_pairs_inside_disk`, `test_shading_continuity_abstains_on_zero_coherence`, `test_surface_edges_never_abstain`, `test_surface_step_floors_pinned_v1_only`, `test_tanh_enrollment_bounds_ordering_mean_one`, `test_tanh_enrollment_extreme_negative_gap_floored`, `test_verify3d_affine_tilt_candidates`, `test_verify3d_correct_and_empty_edges_never_reject`, `test_verify3d_gross_depth_inversion_rejected`, `test_view_precompute_surface_maps_masked_at_clipped_pixels`
- `tests/test_build_p.py`: `test_fit_view_pose_hint_beyond_30deg`, `test_load_view_resize_contract`, `test_match_pair_region_side_scoping`, `test_mutcap_refine_unit_affine_residual`, `test_mutcap_system_pan_survival`, `test_pipeline_no_correspondence_abstains_not_crashes`, `test_radial_relief_null_on_noise_and_shuffle`, `test_radial_relief_recovers_inverse_depth`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_r.py`: `test_abstention_observable_z_false`, `test_abstention_ortho_relief_exceeds_sigma`, `test_drop_part_observable_exactly_once`, `test_hinge_split_clean`, `test_part_hull_mask_lowers_structure_drift`, `test_residual_table_dense_vs_coarse`, `test_rigid_orbit_zero_false_splits`
- `tests/test_build_s.py`: `test_affine_scale_none_tilted_plane`, `test_drift_uses_anchor_predicted_residuals`, `test_estimator_recovers_twin_depth_order`, `test_fuse_chained_points_drops_sentinel_and_validates`, `test_global_scale_regions_independent`, `test_keyframe_track_id_snapshot`, `test_partgraph_calibrate_permutation_null`, `test_partgraph_dustbin_4_vs_6`, `test_partgraph_legs_vs_spokes`, `test_partgraph_polarity_abstains_isotropic_top`, `test_planar_twin_proper_and_involution`, `test_ptp_per_axis_ortho_scale`, `test_reference_cov_frozen_baseline_and_z_guard`, `test_reinit_clears_all_stage2_state`, `test_require_frame_rejects_stale_despite_consistency`, `test_reslice_child_prunes_and_fallback`, `test_score_uses_child_place_map`, `test_seam_band_margin_classification`, `test_stage3_non_stacking_and_abstention`, `test_stage3_top_unambiguous_only`, `test_verify_staged_recovers_proper_pose`, `test_verify_staged_twin_branch_never_mirror`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_v.py`: `test_articulated_hinge_stage3_end_to_end`, `test_causal_pair_selection`, `test_child_live_pose_and_per_part_parallax`, `test_deformgraph_metric_units_pairing`, `test_depth_order_dropped_past_80deg_nonplanar`, `test_enroll_stores_per_pin_covariance`, `test_epipolar_band_scale`, `test_grandchild_routing`, `test_meas_depth_uses_head_pid_vintage`, `test_mixed_baseline_pins_stay_rigid`, `test_perspective_relief_outlier_safe`, `test_phaseb_obs_lock_1to1`, `test_reslice_observable_places_nonempty`, `test_rotation_validation`, `test_score_never_stale_child_map`, `test_stage3_world_frame_unification`, `test_staged_accept_capped_with_outlier_pin`, `test_stale_map_guard_abstains`, `test_synth_map_b_centroid_unbiased`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_calibration_ties.py`: `test_assign_splits_size_balanced`, `test_atomsfit_un_curved_fallback_and_score2`, `test_llr_curve_score2_breaks_top_bin_ties`, `test_tpr_at_fpr_heavy_ties_fast_and_exact`, `test_tpr_at_fpr_lexicographic_tie_break`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l13_amodal_metadata_only_and_gates`, `test_l13_flank_grade_dim0_is_luminance`, `test_l13_flank_tip_dim0_is_luminance_arithmetic_mean`, `test_l13_flank_tip_incoherent_values_do_not_abstain`, `test_l13_flank_tip_skipped_tip_member_keeps_all`, `test_l13_flank_tip_steps_back_one_member`, `test_l13_flat_flank_abstains_never_grade_one`, `test_l13_tangent_mismatch_rejects`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_m64_phase2_3_edge_slots_curve.py`: `test_curvature_chord_none_when_same_point`, `test_curve_complex_absent_members_excluded`, `test_curve_complex_all_absent_position_abstains`, `test_curve_complex_source_excludes_absent_in_max`, `test_derived_circular_radian_range_keeps_radians`, `test_derived_circular_slot_bin_count_metadata`, `test_derived_slots_quantise_correctly`, `test_derived_slots_registered_from_constitutional_ranges`, `test_orientation_texture_rich_left_unregistered`
- `tests/test_m70_audit_fixes.py`: `test_aniso_params_rejects_bool_components`, `test_batch3_bag_channel_weights`, `test_batch3_boundary_upgrades`, `test_batch3_build_place_map_hooks`, `test_batch3_continuity_and_correspondence_hooks`, `test_batch3_continuity_knn_and_missing_edges`, `test_batch3_retrieval_and_pooling`, `test_border_ownership_edge_emits_opposite_signs_only`, `test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance`, `test_dense_field_cache_invalidates_same_path_rewrite`, `test_depth_frame_roundtrip_and_mixed_frame_rejection`, `test_epipolar_band_width_scales_to_map_b_pixels`, `test_estimate_orthographic_pose_tilted_planar_regression`, `test_estimate_orthographic_pose_vertical_plane_regression`, `test_extra_agreement_dtheta_wrap_and_signed_border_own`, `test_extract_motifs_frame_aligned_bearings`, `test_fit_evidence_drops_nonfinite_rows`, `test_item2_hungarian_c_out_validation_and_no_drop`, `test_item2_rel_holdout_guard`, `test_item4_continuity_knn_duplicate_anchors_zero_self_loops`, `test_item6_surface_lum_only_dark_background_guard`, `test_modulation_rejects_nonfinite_confidence`, `test_parallax_parallel_flow_admits_near_zero_negative_rho`, `test_place_bool_and_observable_depth_contract`, `test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts`, `test_place_channel_scores_and_discrimination_run`, `test_refine_stable_ties_and_edge_denominators`, `test_reliability_rejects_nonfinite_auc`, `test_reliability_requires_every_channel`, `test_score_colour_query_weights_sliced_to_features`, `test_score_zero_agreement_edge_counts_evaluated`, `test_structure_mirror_sector_reflection_mapping`, `test_veto_weights_preserve_mean_and_all_veto_abstains`
- `tests/test_m70_calibration.py`: `test_loo_fit_excludes_held_out_pairs`, `test_loo_over_all_21_produces_curves_for_each`, `test_nonzero_chance_is_rejected_at_construction`, `test_pure_tail_bins_keep_smoothed_log_odds`, `test_score_is_non_decreasing_on_dense_grid`, `test_signal_fit_keeps_chance_exactly_zero`, `test_stale_code_digest_refuses_load`, `test_support_is_audit_only_and_score_never_floors`, `test_support_is_recorded_per_bin_and_curve_has_signal`, `test_zero_signal_same_only_is_exact_neutral`
- `tests/test_m70_contracts.py`: `test_channel_geometry_rejects_foreign_place_ids_and_channels`, `test_contract_round_trips_through_dict_and_json`, `test_contracts_are_frozen`, `test_evidence_contract_and_calibration_floor`, `test_geometry_edge_applies_the_directed_frame_rule_to_bearing`, `test_m70_code_digest_moves_with_package_bytes`, `test_map_provenance_is_narrow_and_kind_checked`, `test_place_normalizes_angles_without_folding_to_undirected_pi`, `test_provenance_carries_source_and_settings_digests_and_verify_refuses_stale`, `test_readouts_keep_four_separable_slots`, `test_schema_mismatch_is_refused`, `test_shared_alignment_contract`, `test_shared_place_ids_gate_accepts_identical_sets_and_names_the_diff`
- `tests/test_m70_correspondence.py`: `test_absolute_colour_shift_preserves_ranking`, `test_bearing_agreement_wraps_at_the_2pi_seam`, `test_coverage_penalty_caps_lucky_pairs`, `test_struct_floor_damps_the_collapse_but_not_a_mid_value`, `test_typed_edge_agreement_rules`
- `tests/test_m70_frontend_isolation.py`: `test_constancy_is_stored_and_used_by_colour_edges`, `test_dense_cache_keys_only_dense_settings`, `test_dense_frontend_uses_linear_opponents_and_reflected_borders`, `test_grey_world_keeps_linear_channel_ratios_at_highlights`, `test_image_to_segregated_structural_match_in_clean_process`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_m70_pack1.py`: `test_abstentions`, `test_affine_report_roundtrip_edge`, `test_affine_shear`, `test_affine_twist`, `test_bundle`, `test_capped_weights`, `test_contours`, `test_contracts`, `test_depths`, `test_distinct_objects`, `test_dorsal_fixes`, `test_ior_firewall_and_local_geometry`, `test_knob`, `test_projection`, `test_proposals_and_fallback`, `test_small_gallery`, `test_socket`, `test_stage1_metric`
- `tests/test_m70_pack1_upgrades.py`: `test_conf_bit_identical_under_recomputed_readout_weights`, `test_conf_independent_of_edge_weight_mode`, `test_conf_neutral_without_edges`, `test_lift_sets_observable_z_only_when_measured`, `test_match_pair_conf_geometry_is_readout_independent_on_fixed_correspondence`, `test_match_pair_exports_raw_affine_and_uniqueness_margin`, `test_match_pair_rejects_bad_rel_knob_values`, `test_orbit_depth_alignment_scale_is_informational_only`, `test_orbit_depth_planar_foreshortening_adds_no_false_error`, `test_orbit_depth_rigidity_drift_widens_sigma_z`, `test_orbit_depth_sigma_z_uses_hypot_over_s_not_s_squared`, `test_place_observable_z_default_and_backward_roundtrip`, `test_query_weights_same_scheme_reliabilities_accepted`, `test_query_weights_uniform_reliability_isolates_spread`, `test_query_weights_veto_below_chance_is_experimental`, `test_relational_term_default_uses_full_pair_set`, `test_relational_term_pools_mean_trimmed_median`, `test_relational_term_use_warp_toggle`, `test_struct_floor_toggle`
- `tests/test_m70_part2c.py`: `test_agreement_matrices_metadata_never_enters_distance`, `test_bearing_tol_tightened`, `test_pair_topology_per_channel_averaging`, `test_place_channel_scores_and_place_feature_ignore_metadata`, `test_pooled_tensor_coherent_field`, `test_pooled_tensor_isotropic_noise_low_coherence`, `test_pooled_tensor_zero_field_and_edge_window`, `test_query_self_edge_weights_use_breadth_not_count`, `test_query_self_feat_weights_stop_rewarding_jitter_dims`, `test_query_self_weights_coherence_gate`, `test_slice_feature_rows_widths`, `test_typed_structure_is_continuity_only`, `test_vs_channel_similarity_ignores_metadata_slots`
- `tests/test_m70_retrieval.py`: `test_divisive_normalize_is_order_preserving_and_cohort_relative`, `test_pre_gate_ranks_the_true_candidate_first`, `test_soft_pool_is_a_smooth_max_not_a_linear_graph_average`
- `tests/test_m70_stress_clutter.py`: `test_bundle_fixed_summary_and_frames`, `test_bundle_freshness_and_views`, `test_centroid_shift_miss_rate`, `test_common_fate_socket_cases`, `test_diagnostics_affine_differential`, `test_diagnostics_pre_gate_differential`, `test_extreme_aspect_ratio`, `test_heavy_clutter_centroid`, `test_illumination_gradient_and_occlusion`, `test_ior_distractor_loop_and_firewall`, `test_knob_adversarial_and_stack_guard`, `test_metrics_summary`, `test_outlier_depth_sensitivity_and_guard`, `test_query_cohort_scaling`, `test_query_view_imbalance_and_extremes`, `test_query_weight_fuzz_1000`, `test_robustness_determinism_and_speed`, `test_salience_targeted_fixes`, `test_speckle_does_not_steal_slots`
- `tests/test_m70_v23_synthetic.py`: `test_block_a_fitted_scale_literals_survive_floor_application`, `test_block_d_displaced_counterpart_found_by_union_best_not_local`, `test_block_d_match_pair_exposes_assignment_diagnostics`, `test_block_e_coverage_aware_stats_and_relational_without_edges`, `test_block_f_adjacent_pose_bins_agree_and_disjoint_conflict`, `test_block_f_unpruned_proposals_reach_per_channel_diagnostic`
- `tests/test_m70_v2_e2e_synthetic.py`: `test_e2e_synthetic_image_chain`
- `tests/test_m70_v2_synthetic.py`: `test_border_ownership_opposite_detections_cancel_to_zero`, `test_channel_similarity_and_modulation_are_bounded_and_monotone`, `test_coarse_gate_region_restricts_query_places`, `test_coarse_gate_ties_are_deterministic`, `test_continuity_emit_mode_validates_and_hard_is_default`, `test_edge_similarity_weights_and_co_present_signal`, `test_edge_terms_are_real_four_component_dict_not_composite_label`, `test_every_m70_module_is_covered_by_the_code_digest`, `test_explicit_vsim_mode_overrides_learned_static_profile_mode`, `test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object`, `test_fit_edge_parameters_prefers_discriminative_term`, `test_fit_edge_parameters_zero_signal_and_low_support_uniform`, `test_fovea_region_isolates_frame_scale_and_summary`, `test_geometry_only_edge_weights_and_co_presence_are_selectable`, `test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts`, `test_independent_per_channel_vote_unaffected_by_vetoing_channels`, `test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic`, `test_missing_edge_rows_do_not_poison_geometric_edge_terms`, `test_per_channel_voting_converges_to_one_shared_alignment`, `test_readouts_for_rejects_mismatched_nodes_and_dense_pts`, `test_refine_rollback_keeps_pairs_and_affine_in_sync`, `test_robust_affine_downweights_outliers_and_bounds_reject`, `test_signed_border_ownership_flips_with_figure_side`, `test_soft_edge_kind_compat_and_modes`, `test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact`, `test_variable_similarity_is_bounded_and_shrinks_toward_uniform`, `test_variable_similarity_low_support_and_zero_signal_return_uniform`, `test_vote_conflict_metric_behaves_sensibly`, `test_vsim_outputs_exposed_separately_and_raw_node_untouched`
- `tests/test_m70_v2_v21_synthetic.py`: `test_bilateral_symmetry_fires_on_mirrored_points`, `test_chamfer_distance_per_dim_kernel_and_legacy_selectable`, `test_cocircular_curvature_sign_separates_c_and_s_curves`, `test_collinear_requires_both_endpoints_aligned`, `test_flat_patch_emits_no_spurious_boundary_edges`, `test_geometry_only_weight_corner_turn_keeps_half_weight_at_90deg`, `test_isophote_curvature_distinguishes_curved_contour_and_flat_ramp`, `test_opponent_deadband_and_part_offset_survival`, `test_roughness_floor_and_count_one_isotropy_shrink`, `test_single_outlier_dim_does_not_collapse_channel`, `test_uniform_tiny_noise_emits_zero_step_kinds`
- `tests/test_m70_v2_v21_upgrades_synthetic.py`: `test_bend_sign_zero_is_neutral_not_c_curve`, `test_coarse_colour_dims_are_written_for_low_frequency_stability`, `test_colour_anchor_lab_slice_excludes_coarse_dims`, `test_comb_geometric_mean_vetoes_one_collapsed_channel`, `test_edge_reciprocity_cue_is_soft_in_extra_agreement`, `test_frame_angle_blend_has_no_180_degree_jump_at_r_norm_012`, `test_junction_type_split_distinguishes_T_from_3d_vertices`
- `tests/test_m70_wiring_smoke.py`: `test_adapter_foveated_center_and_channel_mask`, `test_dorsal_geometry_edge_schema_matches_repo`, `test_pack1_end_to_end_smoke`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z8a1_fixes.py`: `test_z8a1_1_gyro_witness_recovers_correct_edges`, `test_z8a1_1_parallel_flow_abstains_without_gyro_witness`, `test_z8a1_1_translate_plus_yaw_centred_near_never_inverts`, `test_z8a1_2_common_fate_not_gated_on_drift_valid`, `test_z8a1_3_place_matching_uses_cur_xy`, `test_z8a1_4_visibility_nan_clamps_zero_and_stays_finite`, `test_z8a1_4_visibility_never_reduces_positive_llr`, `test_z8a1_6_border_app_absent_without_modes`, `test_z8a1_6_border_app_abstains_subject_fills_frame`, `test_z8a1_6_border_app_applies_at_plurality_share`, `test_z8a1_6_border_app_fallback_keeps_all_matching_subject`, `test_z8a1_6_border_app_rejects_dominant_border_seeds`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint1.py`: `test_f11_abstained_colour_rows_do_not_inflate_richness`, `test_f11_all_abstained_colour_term_zero`, `test_f14_cf_weights_keyed_by_track_id_bounded`, `test_f1_collision_nearest_wins_loser_unassigned`, `test_f1_far_tracks_never_claim_cat_places`, `test_f2_no_live_ids_legacy_update_only`, `test_f2_prune_floored_at_place_min`, `test_f2_replenished_added_dead_pruned`, `test_f4_hold_still_expands`, `test_f4_veto_relax_abstain_never_expand`, `test_f7_2d_only_valid_map_is_liveness`, `test_f7_reinit_clears_session_state`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
- `tests/test_z95_phaseA_sigma.py`: `test_reference_cov_uses_frozen_floor_not_live_sigma`, `test_sigma_floor_constant_value`
- `tests/test_z9_phase3.py`: `test_fg_mask_from_box_clips_and_half_open`, `test_gate_caller_mask_gates_and_arms_seed`, `test_gate_caller_mask_gates_even_without_motion_flag`, `test_gate_no_mask_flag_off_legacy`, `test_prompted_box_converts_at_enrollment`, `test_prompted_mask_gates_build_and_freezes_inside_mask`, `test_unprompted_freeze_waits_for_fg_witness`
