### `matching/m70/placemap.py:877-1480` — def `build_place_map`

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

### `matching/m70/verify3d.py:581-614` — def `cloud_depth_order_edges`

```python
def cloud_depth_order_edges(points_by_id, pin_pairs, *, pose=None,
                            min_dz: float = 0.0):
    """LIVE depth-order edges from triangulated cloud depth differences.

    ``pin_pairs``: iterable of (pin_a, pin_b) candidate adjacencies
    (e.g. neighbouring pins in an enrolled view).  For each pair present
    in ``points_by_id`` the NEARER pin is the one with smaller camera z
    under ``pose`` when a pose is supplied (pose-transported ordering:
    the enrolled view nearest the query supplies the ordering, which is
    then tested under the fitted query pose); with ``pose=None`` the
    canonical cloud z orders the pair.  Pairs with |dz| <= ``min_dz``
    are dropped as uninformative.  Returns [(near_id, far_id), ...] in
    deterministic (sorted-pair) order.  This replaces the Build I eval's
    dorsal-``analyze`` edges, which were vacuous ([0, 0]) because
    ``lift_places_3d`` without camera motion yields no observable depths.
    """
    pairs = sorted({(a, b) if a <= b else (b, a) for a, b in pin_pairs})
    usable = [(a, b) for a, b in pairs
              if a in points_by_id and b in points_by_id and a != b]
    if not usable:
        return []
    if pose is not None:
        _, z = predict_points(pose, [points_by_id[a] for a, _ in usable])
        _, zb = predict_points(pose, [points_by_id[b] for _, b in usable])
        dz = np.asarray(z) - np.asarray(zb)
    else:
        dz = np.array([float(points_by_id[a][2])
                       - float(points_by_id[b][2]) for a, b in usable])
    out = []
    for (a, b), d in zip(usable, dz):
        if abs(float(d)) <= float(min_dz):
            continue
        out.append((a, b) if d < 0 else (b, a))
    return out
```

### `matching/m70/verify3d.py:617-629` — def `depth_order_agreement`

```python
def depth_order_agreement(pose: OrthographicPose, points_by_id,
                          edges) -> Tuple[int, int]:
    """(agreements, total) over ``(near_id, far_id)`` edges: the near
    pin must project strictly in front (smaller camera z)."""
    pairs = [(a, b) for a, b in edges
             if a in points_by_id and b in points_by_id]
    near = [a for a, _ in pairs]
    far = [b for _, b in pairs]
    if not near:
        return (0, 0)
    _, z = predict_points(pose, [points_by_id[k] for k in near])
    _, zf = predict_points(pose, [points_by_id[k] for k in far])
    return (int((np.asarray(z) < np.asarray(zf)).sum()), len(near))
```

### `matching/m70/verify3d.py:532-557` — def `planar_twin`

```python
def planar_twin(pose: OrthographicPose, points3d) -> OrthographicPose:
    """Proper-SO(3) depth-sign twin (det = +1) of ``pose`` for a
    (near-)planar cloud [Build S / A1]: reflect rows 0-1 across the
    cloud plane (their plane-normal components flip sign), rebuild
    row 3 as u1 x u2, and shift t so the cloud centroid projects
    identically.  Projects identically on the cloud plane; off-plane
    it is the other +-tilt twin.  Exact involution.  Unlike
    :func:`flipped_pose` (det = -1) this twin is a valid rotation
    and may be returned as a pose."""
    X = np.asarray(points3d, dtype=float)
    R = np.asarray(pose.R, dtype=float)
    t = np.asarray(pose.t, dtype=float)
    xm = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - xm)
    n = Vt[2]
    H = np.eye(3) - 2.0 * np.outer(n, n)
    rows = R[:2] @ H
    u1 = rows[0] / float(np.linalg.norm(rows[0]))
    w = rows[1] - float(rows[1] @ u1) * u1
    u2 = w / float(np.linalg.norm(w))
    Rp = np.array([u1, u2, np.cross(u1, u2)])
    tp = t + pose.scale * (R[:2] @ xm - Rp[:2] @ xm)
    out = OrthographicPose(R=tuple(tuple(map(float, r)) for r in Rp),
                           t=tuple(map(float, tp)), scale=pose.scale)
    assert abs(out.det - 1.0) < 1e-9
    return out
```

### `matching/m70/verify3d.py:673-784` — def `verify_cloud`

```python
def verify_cloud(cloud, correspondences, query_pm=None, *, dustbin_llr=None,
                 scale=None,
                 visibility_radius_px=None, gate_px=None,
                 accept_median_px: float = 2.0, min_correspondences: int = 4,
                 min_visible_fraction: float = 0.5,
                 pose_huber_px: Optional[float] = None,
                 depth_order_edges: Sequence = ()):
    """Verify a gallery cloud against a query view.

    ``cloud``: pin_id -> (x, y, z) (canonical ref frame) or (pin_id, xyz)
    pairs.  ``correspondences``: pin_id -> query anchor (x, y), OR
    pin_id -> query place_id when ``query_pm`` is supplied (anchors are
    resolved from it).  ``dustbin_llr``: optional calibrated curve;
    matched pins score ``LLR(pair_q)``, unmatched penalties use
    ``LLR(0)`` (visibility-conditioned only when the opt-in flag is on).
    """
    ids, X = _cloud_arrays(cloud)
    by_id = {pid: X[i] for i, pid in enumerate(ids)}
    if query_pm is not None:
        anchors = {p.place_id: p.anchor for p in query_pm.places}
        corr = {k: anchors[v] for k, v in correspondences.items()
                if k in by_id and v in anchors}
    else:
        corr = {k: v for k, v in correspondences.items() if k in by_id}
    if gate_px is None:
        gate_px = float(max(1.0, 0.25 * (X.max() - X.min())))
    if not (math.isfinite(gate_px) and gate_px > 0
            and math.isfinite(accept_median_px) and accept_median_px >= 0
            and isinstance(min_correspondences, int)
            and min_correspondences >= 4
            and 0.0 <= min_visible_fraction <= 1.0):
        raise ValueError("invalid verification controls")
    if len(corr) < min_correspondences:
        return VerificationResult(
            False, None, (), None, len(ids), len(corr),
            tuple([True] * len(ids)), len(ids), 0, len(ids), 0, -math.inf,
            (0, 0), (0, 0), "too_few_correspondences")
    paired_ids = [pid for pid in ids if pid in corr]
    Xp = np.array([by_id[pid] for pid in paired_ids], dtype=float)
    xp = np.array([corr[pid] for pid in paired_ids], dtype=float)
    try:
        pose = estimate_orthographic_pose(
            Xp, xp, scale=scale,
            depth_order_edges=(list(depth_order_edges)
                               if depth_order_edges else None),
            points_by_id=by_id,
            **({} if pose_huber_px is None
               else {"huber_px": float(pose_huber_px)}))
    except ValueError as exc:
        return VerificationResult(
            False, None, (), None, len(ids), len(corr),
            tuple([True] * len(ids)), len(ids), 0, len(ids), 0, -math.inf,
            (0, 0), (0, 0), "pose_failed:%s" % exc)
    xy_pred, _ = pose.project(Xp)
    residuals = np.linalg.norm(xp - xy_pred, axis=1)
    xy_all, z_all = pose.project(X)
    # [Build Z9.5 F12 / Part 4] pin footprint radius: half the median
    # nearest-neighbour spacing of the PROJECTED pins (pose-scale
    # consistent by construction) when the caller supplies none.
    # (radius None previously disabled occlusion modelling entirely;
    # the dustbin is now unconditional, so the radius is derived.)
    _vis_radius = visibility_radius_px
    if _vis_radius is None and len(xy_all) > 1:
        _d2 = ((xy_all[:, None, :] - xy_all[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(_d2, np.inf)
        _nn = np.sqrt(_d2.min(axis=1))
        _vis_radius = 0.5 * float(np.median(_nn))
    visible = predict_visible(xy_all, z_all, radius_px=_vis_radius)
    matched = np.array([pid in corr for pid in ids])
    vis_matched = int((visible & matched).sum())
    vis_unmatched = int((visible & ~matched).sum())
    occ_unmatched = int((~visible & ~matched).sum())
    agree = depth_order_agreement(pose, by_id, depth_order_edges)
    agree_flip = depth_order_agreement(flipped_pose(pose), by_id,
                                       depth_order_edges)

    def _llr(q):
        return float(dustbin_llr.score(q)) if dustbin_llr is not None \
            else None

    score = 0.0
    for r in residuals:
        q = min(1.0, max(0.0, 1.0 - float(r) / gate_px))
        v = _llr(q)
        score += v if v is not None else -float(r)
    penalty = _llr(0.0)
    if penalty is None:
        penalty = -float(gate_px)
    score += penalty * vis_unmatched
    # [Part 4] occluded unmatched pins abstain (no penalty) -- sole path.
    median_resid = float(np.median(residuals))
    frac = vis_matched / max(1, int(visible.sum()))
    #: [Build O] coherent depth_order use: reject only GENUINE gross
    #: inversions -- enough edges to mean something AND strictly
    #: fewer agreements than the flipped twin (agree < agree_flip).
    #: Uninformative depth order (few/no edges, ties) never rejects;
    #: the empty-edges path is unchanged (agree total 0).
    _depth_inverted = bool(
        depth_order_edges and agree[1] >= DEPTH_ORDER_MIN_TOTAL
        and agree[0] < agree_flip[0])
    accepted = bool(median_resid <= accept_median_px
                    and vis_matched >= min_correspondences
                    and frac >= min_visible_fraction
                    and not _depth_inverted)
    _reason = ("depth_order_inverted" if _depth_inverted
               else ("ok" if accepted else "rejected"))
    return VerificationResult(
        accepted, pose, tuple(map(float, residuals)), median_resid,
        len(ids), len(corr), tuple(bool(v) for v in visible),
        int(visible.sum()), vis_matched, vis_unmatched, occ_unmatched,
        float(score), agree, agree_flip,
        _reason)
```

### `p6ext/accumulate.py:4-57` — class `Evidence`

```python
class Evidence:
    """score(part_id, {track_id: quality}) -> {object_id: llr or None}.
    Your scorer applies model_prior and condition_confidence, once."""

    def __init__(self, score):
        self.score, self.log = score, []
        # [Build W] finalized segments archived by _reinit: entries
        # already scored into a dead segment stay countable in
        # totals() forever (they were real observations), while the
        # live log restarts clean with the new segment.  Entries are
        # MOVED (never copied), so archive + log always partition
        # the full history -- no double-counting across reinit.
        self.archive = []

    def __call__(self, part_id, bin_key, info, place_map=None):
        # [Build V] place_map is forwarded only when explicitly
        # supplied (split-keyframe replay scoring a masked per-child
        # map); legacy 2-arg scorers and callers are untouched.
        _kw = {} if place_map is None else {"place_map": place_map}
        for obj, llr in self.score(part_id, info, **_kw).items():
            if llr is not None and np.isfinite(llr):
                self.log.append((part_id, bin_key, obj, float(llr)))

    @property
    def n_total(self):
        """Entries across archived segments + the live segment."""
        return len(self.archive) + len(self.log)

    def totals(self):
        out = {}
        for _, _, obj, llr in self.archive + self.log:
            out[obj] = out.get(obj, 0.0) + llr
        return out

    def archive_segment(self):
        """Finalize the live segment across a tracking reinit
        [Build W]: move (not copy) log entries into the archive so
        totals() keeps them while the new segment starts empty.
        Archived entries are immutable from here on -- drop_part
        prunes only the live log, so recycled part ids after a
        reinit can never delete or double-count a dead segment's
        evidence."""
        if self.log:
            self.archive.extend(self.log)
            self.log = []

    def drop_part(self, part_id):          # before re-slicing after a split
        # Live segment only: archived (finalized) entries belong to
        # dead segments and must survive part-id recycling [Build W].
        self.log = [e for e in self.log if e[0] != part_id]

    def reset(self):
        self.log.clear()
        self.archive.clear()
```

### `p6ext/adapters.py:18-22` — def `require_frame`

```python
def require_frame(depths, view_id):
    bad = [d.place_id for d in depths if d.frame_view_id != view_id]
    if bad:
        raise ValueError(f"depths not in frame {view_id}: {bad[:3]}")
    return [d for d in depths if d.observable]
```

### `p6ext/adapters.py:25-52` — def `verify_anchor`

```python
def verify_anchor(verify_cloud, build_inputs, refresh_2d=None,
                  min_correspondences=4, **verify_kwargs):
    """build_inputs(obs, reasons, allow_3d) -> None, or
    (cloud, correspondences, depth_order_edges, inlier_ids(result)).
    Edges must be in the target view's frame."""
    def anchor(obs, reasons, allow_3d):
        #: [Build Q guard] allow_3d is enforced HERE, not delegated:
        #: with allow_3d=False the 3D verification never runs (no
        #: cloud build, no verify_cloud) -- fall back to the 2D
        #: refresh on drift, else abstain.
        if not allow_3d:
            if refresh_2d and "drift" in reasons and refresh_2d(obs):
                return AnchorResult(Status.REFRESHED_2D)
            return AnchorResult(Status.ABSTAINED)
        inputs = build_inputs(obs, reasons, allow_3d)
        if inputs is None:
            if refresh_2d and "drift" in reasons and refresh_2d(obs):
                return AnchorResult(Status.REFRESHED_2D)
            return AnchorResult(Status.ABSTAINED)
        cloud, corr, edges, inlier_ids = inputs
        r = verify_cloud(cloud, corr, depth_order_edges=edges,
                         min_correspondences=min_correspondences, **verify_kwargs)
        if r.n_correspondences < min_correspondences:
            return AnchorResult(Status.ABSTAINED)
        if not r.accepted:
            return AnchorResult(Status.REJECTED)
        return AnchorResult(Status.ACCEPTED, tuple(inlier_ids(r)))
    return anchor
```

### `p6ext/consensus.py:91-91` — const `CAUSE_COLOUR_ONLY`

```python
CAUSE_COLOUR_ONLY = 2
```

### `p6ext/consensus.py:94-94` — const `CAUSE_MULTI`

```python
CAUSE_MULTI = 5
```

### `p6ext/consensus.py:92-92` — const `CAUSE_TEXTURE_ONLY`

```python
CAUSE_TEXTURE_ONLY = 3
```

### `p6ext/consensus.py:623-774` — def `compute_boundary_layers`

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
    g_lum, g_lum_pre = _activity_lum_both(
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

    lum_hi = g_lum >= cfg.lum_thr
    col_hi = (g_col >= cfg.chroma_thr) if g_col is not None \
        else np.zeros((h, w), bool)
    tex_hi = g_tex >= cfg.texture_thr
    mot_hi = (g_mot >= cfg.motion_thr) if g_mot is not None \
        else np.zeros((h, w), bool)

    cap = float(cfg.ratio_cap)
    strength = np.clip(g_lum / cfg.lum_thr, 0.0, cap).astype(np.float64)
    strength += np.clip(g_tex / cfg.texture_thr, 0.0, cap)
    if g_col is not None:
        strength += np.clip(g_col / cfg.chroma_thr, 0.0, cap)
    if g_mot is not None:
        strength += np.clip(g_mot / cfg.motion_thr, 0.0, cap)

    # Typing with independent cue *groups*: colour and motion are
    # independent physical channels; luminance (activity_lum) and
    # texture (two-sided local-std) are both functionals of the same
    # L* channel, so they form ONE group — counting them as two
    # independent cues would double-count one channel (a material
    # step's energy contrast firing activity_lum is a byproduct of
    # the texture change itself).  multi_cue requires >= 2 groups.
    # Within the luminance group, texture takes the single label
    # when it fires (material change dominates its energy shadow
    # signature); a pure luminance step stays luminance_only.
    grp_col = col_hi
    grp_mot = mot_hi
    grp_lumfam = lum_hi | tex_hi
    n_groups = (grp_col.astype(np.int8) + grp_mot.astype(np.int8)
                + grp_lumfam.astype(np.int8))
    cause = np.zeros((h, w), np.int8)
    only_lumfam = grp_lumfam & (n_groups == 1)
    cause[only_lumfam & tex_hi] = CAUSE_TEXTURE_ONLY
    cause[only_lumfam & ~tex_hi] = CAUSE_LUMINANCE_ONLY
    cause[grp_col & (n_groups == 1)] = CAUSE_COLOUR_ONLY
    cause[grp_mot & (n_groups == 1)] = CAUSE_MOTION_ONLY
    cause[n_groups >= 2] = CAUSE_MULTI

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
                   "shadow": True},
        shadow=shadow,
        luminance_pre=g_lum_pre.astype(np.float32),
        colour_pre=None if g_col_pre is None
        else g_col_pre.astype(np.float32),
        motion_valid=_motion_valid,
    )
```

### `p6ext/deform.py:108-397` — class `DeformGraph`

```python
class DeformGraph:
    def __init__(self, projector, sigma_px=1.0, spacing_frac=0.4, k_skin=3, knn=4,
                 sigma_edge=0.05, sigma_rot=0.1, sigma_move=0.2,
                 cut=0.25, join=0.08, k_frames=5):
        self.proj, self.sigma_px = projector, sigma_px
        self.frac, self.k_skin, self.knn = spacing_frac, k_skin, knn
        self.se, self.sr, self.sm = sigma_edge, sigma_rot, sigma_move
        self.cut, self.join, self.k_frames = cut, join, k_frames
        self.G = None

    def build(self, points):
        """Start an anchor epoch. Node layout and scales are frozen until the next build."""
        ids = sorted(points, key=str)
        X = np.array([points[i] for i in ids], float)
        if len(X) < 2 or not np.isfinite(X).all():
            raise ValueError("need >=2 points with real 3D positions")
        r = np.linalg.norm(X - X.mean(0), axis=1)
        self.spacing = self.frac * max(r.max(), 1e-9)
        sel = [int(r.argmax())]
        d = np.linalg.norm(X - X[sel[0]], axis=1)
        while d.max() > self.spacing:                 # farthest point sampling
            sel.append(int(d.argmax()))
            d = np.minimum(d, np.linalg.norm(X - X[sel[-1]], axis=1))
        self.G, self.Q = X[sel].copy(), X[sel].copy()
        self.R = np.tile(np.eye(3), (len(sel), 1, 1))
        self.rest = dict(zip(ids, X))
        self.cut_set, self.count = set(), {}
        self._reskin()

    def add(self, pid, X_cam):
        """Newborn attaches by CURRENT-frame (Q) distance -- see
        [Build Q] note: nearest control node a = argmin ||Q - X_cam||
        in the CURRENT deformed frame; rest position is
        G[a] + R[a]^T (X - Q[a]).  A new control node is born only
        if that rest position is > spacing from every existing
        node.  After a hinge tear (cut_set), a newborn near the
        tear therefore attaches to whichever side is currently
        nearest in the camera frame, which need not be its
        rest-space neighbour; add() before tearing (or accept the
        camera-frame semantics).  Edge cases verified in
        tests/test_build_q.py: M == 1 (single control node, no
        edges) steps/predicts cleanly; len(E) == 0 (all edges cut)
        degrades to prior-only motion for unsupported nodes.
        """
        X = np.asarray(X_cam, float)
        if self.G is None or not np.isfinite(X).all():
            raise ValueError("build first; newborns need a real 3D position")
        a = int(np.linalg.norm(self.Q - X, axis=1).argmin())
        rest = self.G[a] + self.R[a].T @ (X - self.Q[a])
        self.rest[pid] = rest
        if np.linalg.norm(self.G - rest, axis=1).min() > self.spacing:
            self.G = np.vstack([self.G, rest])
            self.Q = np.vstack([self.Q, X])
            self.R = np.concatenate([self.R, self.R[a:a + 1]])
        self._reskin()

    def remove(self, ids):
        for p in ids:
            self.rest.pop(p, None)
        self._reskin()

    def predict(self, R, t):
        self.Q = self.Q @ R.T + t
        self.R = R @ self.R

    def cut_by_labels(self, labels):
        """[L15a] Instant, label-driven cuts.  ``labels`` maps track
        id -> split label (e.g. 0/1 from a confirmed rigidity split).
        Each labeled track votes for its primary control node
        ``I[n, 0]`` (fallback: its highest-W skin entry when that
        weight is zero).  [L15a audit fix] a node that received
        ZERO primary votes additionally collects fallback votes
        from labeled tracks whose skin weight ``W[n, k] > 0.1`` at
        that node -- primary voters are never diluted.  A node's
        label is the STRICT majority of its votes; a 50/50 node
        (or a still-voteless node) abstains.
        Every candidate edge whose endpoints carry differing strict
        labels joins ``cut_set`` immediately (counters reset to 0)
        and ``_reskin()`` runs once if anything was added.  The
        strain-hysteresis join path in :meth:`step` is untouched:
        a cut added here rejoins only through that same hysteresis.

        Returns the number of edges NEWLY added to ``cut_set``
        (0 when the graph is unbuilt/degenerate or labels empty).
        """
        if self.G is None or len(self.G) <= 1 or not labels:
            return 0
        ids = getattr(self, "ids", None)
        if not ids:
            return 0
        votes = {}
        for n, pid in enumerate(ids):
            if pid not in labels:
                continue
            wrow = self.W[n]
            if float(wrow[0]) > 0.0:
                node = int(self.I[n, 0])
            else:
                # Highest-W fallback among this track's skin entries.
                if not np.isfinite(wrow).any() or float(wrow.max()) <= 0.0:
                    continue
                node = int(self.I[n, int(np.argmax(wrow))])
            if not (0 <= node < len(self.G)):
                continue
            votes.setdefault(node, {}).setdefault(
                labels[pid], 0)
            votes[node][labels[pid]] += 1
        # [L15a audit fix] fallback votes for voteless nodes only:
        # strong skin entries (W > 0.1) of labeled tracks whose
        # primary node is elsewhere still evidence this node's
        # allegiance, without diluting nodes that have primaries.
        # (The primary-voted set is snapshotted first: fallback
        # votes accumulate into `votes` itself.)
        _primary_nodes = set(votes)
        for n, pid in enumerate(ids):
            if pid not in labels:
                continue
            wrow = self.W[n]
            for k in range(wrow.shape[0]):
                if float(wrow[k]) <= 0.1:
                    continue
                node = int(self.I[n, k])
                if not (0 <= node < len(self.G)) \
                        or node in _primary_nodes:
                    continue
                votes.setdefault(node, {}).setdefault(
                    labels[pid], 0)
                votes[node][labels[pid]] += 1
        node_label = {}
        for node, counts in votes.items():
            total = sum(counts.values())
            lab, cnt = max(counts.items(), key=lambda kv: kv[1])
            if cnt * 2 > total:      # strict majority; 50/50 abstains
                node_label[node] = lab
        added = 0
        for e in self._pairs():
            i, j = e
            if i not in node_label or j not in node_label:
                continue
            if node_label[i] == node_label[j]:
                continue
            self.count[e] = 0
            if e not in self.cut_set:
                self.cut_set.add(e)
                added += 1
        if added:
            self._reskin()
        return added

    def _pairs(self):
        """Candidate edges: kNN in REST space."""
        M = len(self.G)
        d = np.linalg.norm(self.G[:, None] - self.G[None], axis=2)
        nb = np.argsort(d, axis=1)[:, 1:self.knn + 1]
        return sorted({tuple(sorted((a, int(b)))) for a in range(M) for b in nb[a]})

    def _edges(self):
        return np.array([e for e in self._pairs() if e not in self.cut_set], int).reshape(-1, 2)

    def _reskin(self):
        M, E = len(self.G), self._edges()
        A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(M, M))
        label = connected_components(A, directed=False)[1]
        self.ids = list(self.rest)
        K = min(self.k_skin, M)
        self.I = np.zeros((len(self.ids), K), int)
        self.W = np.zeros((len(self.ids), K))
        for n, pid in enumerate(self.ids):
            d = np.linalg.norm(self.G - self.rest[pid], axis=1)
            comp = np.flatnonzero(label == label[d.argmin()])
            near = comp[np.argsort(d[comp])][:K]
            w = np.exp(-(d[near] / self.spacing) ** 2) + 1e-12
            self.I[n, :len(near)] = near
            self.W[n, :len(near)] = w / w.sum()

    def _points(self, R, Q, rows):
        X = np.array([self.rest[self.ids[n]] for n in rows]).reshape(-1, 3)
        I = self.I[rows]
        Y = np.einsum("nkij,nkj->nki", R[I], X[:, None] - self.G[I]) + Q[I]
        return (Y * self.W[rows][..., None]).sum(1)

    def positions(self):
        rows = np.arange(len(self.ids))
        return dict(zip(self.ids, self._points(self.R, self.Q, rows)))

    def step(self, obs, aniso_meta=None):
        """obs: {id: (uv, weight)}. Returns (positions, info).

        [L11; Part 4 sole path] ``aniso_meta`` maps track id ->
        ``(theta, var_across, var_along, dim)`` (see
        :func:`_aniso_params`).  When metadata is supplied the
        per-observation data residual is projected onto the
        keypoint's (normal, tangent) axes and scaled by
        ``(sigma_n, sigma_t)`` -- still exactly 2 residual rows per
        observation, so the sparsity pattern ``S`` below is unchanged.
        Missing/invalid metadata falls back to the isotropic row for
        that observation.  (The ``enable_anisotropic_kp`` flag is
        deleted; meta presence is the switch.)"""
        # [p6ext audit] the weight must be finite too: an inf/nan
        # weight passed `> 0` and poisoned the sqrt-weighted solve.
        o = np.array([n for n, p in enumerate(self.ids) if p in obs and obs[p][1] > 0
                      and np.isfinite(obs[p][1])
                      and np.isfinite(obs[p][0]).all()], int)
        if len(o) == 0:
            return self.positions(), dict(n_obs=0, prior_driven_frac=1.0)
        uv = np.array([obs[self.ids[n]][0] for n in o], float)
        sw = np.sqrt([obs[self.ids[n]][1] for n in o])[:, None]
        M, G, Q0, R0 = len(self.G), self.G, self.Q.copy(), self.R.copy()
        E = self._edges()
        a, b = E[:, 0], E[:, 1]
        length = np.maximum(np.linalg.norm(G[a] - G[b], axis=1), 1e-9)

        def unpack(x):
            x = x.reshape(M, 6)
            return Rotation.from_rotvec(x[:, :3]).as_matrix() @ R0, Q0 + x[:, 3:], x

        def arap(R, Q, i, j):
            return np.einsum("eij,ej->ei", R[i], G[j] - G[i]) - (Q[j] - Q[i])

        # [L11] per-observation anisotropy params (None = isotropic row).
        _aniso = [None] * len(o)
        if aniso_meta:  # [Part 4] meta presence is the switch
            for r, n in enumerate(o):
                _aniso[r] = _aniso_params(aniso_meta.get(self.ids[n]),
                                          self.sigma_px)
        _use_aniso = any(p is not None for p in _aniso)

        def residual(x):
            R, Q, d = unpack(x)
            _res = self.proj.project(self._points(R, Q, o)) - uv
            if _use_aniso:
                _data = np.empty_like(_res)
                for r, _p in enumerate(_aniso):
                    _w = float(sw[r, 0])
                    if _p is None:
                        _data[r] = _res[r] * _w / self.sigma_px
                    else:
                        (_nx, _ny), (_tx, _ty), _sn, _st = _p
                        _data[r, 0] = (_res[r, 0] * _nx
                                       + _res[r, 1] * _ny) * _w / _sn
                        _data[r, 1] = (_res[r, 0] * _tx
                                       + _res[r, 1] * _ty) * _w / _st
                out = [_data.ravel()]
            else:
                out = [(_res * sw / self.sigma_px).ravel()]
            if len(E):
                s = (self.se * length)[:, None]
                rot = Rotation.from_matrix(R[a].transpose(0, 2, 1) @ R[b]).as_rotvec()
                out.append(np.hstack([arap(R, Q, a, b) / s, arap(R, Q, b, a) / s,
                                      rot / self.sr]).ravel())
            out.append(np.hstack([d[:, :3] / self.sr, d[:, 3:] / (self.sm * self.spacing)]).ravel())
            return np.concatenate(out)

        S = lil_matrix((2 * len(o) + 9 * len(E) + 6 * M, 6 * M), dtype=int)
        for r, n in enumerate(o):
            for q in self.I[n][self.W[n] > 0]:
                S[2 * r:2 * r + 2, 6 * q:6 * q + 6] = 1
        base = 2 * len(o)
        for r, e in enumerate(E):
            for q in e:
                S[base + 9 * r:base + 9 * r + 9, 6 * q:6 * q + 6] = 1
        base += 9 * len(E)
        for q in range(M):
            S[base + 6 * q:base + 6 * q + 6, 6 * q:6 * q + 6] = 1

        sol = least_squares(residual, np.zeros(6 * M), jac_sparsity=S, loss="huber",
                            f_scale=1.5, max_nfev=25)
        self.R, self.Q, _ = unpack(sol.x)

        support = np.zeros(M, int)
        for n in o:
            support[self.I[n][self.W[n] > 0.1]] += 1
        changed = False
        for e in self._pairs():
            i, j = e
            if not (support[i] and support[j]):
                continue                                  # unobserved: counter frozen
            ln = max(np.linalg.norm(G[i] - G[j]), 1e-9)
            strain = max(np.linalg.norm(arap(self.R, self.Q, [i], [j])),
                         np.linalg.norm(arap(self.R, self.Q, [j], [i]))) / ln
            flip = strain < self.join if e in self.cut_set else strain > self.cut
            self.count[e] = self.count.get(e, 0) + 1 if flip else 0
            if self.count[e] >= self.k_frames:
                self.cut_set ^= {e}
                self.count[e] = 0
                changed = True
        if changed:
            self._reskin()
        return self.positions(), dict(n_obs=len(o),
                                      prior_driven_frac=float((support < 3).mean()))
```

### `p6ext/deform.py:82-105` — def `fit_similarity_2d`

```python
def fit_similarity_2d(src, dst, w=None):
    """dst ~ s R src + t, or None if degenerate."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    if len(src) < 2 or w.sum() <= 0:
        return None
    w = w / w.sum()
    a, b = w @ src, w @ dst
    X, Y = src - a, dst - b
    var = w @ (X ** 2).sum(1)
    if var < 1e-12:
        return None
    # [Build Z9.5 F19] degenerate collapsed dst (all points equal)
    # carries no similarity: s would be 0 and every prediction
    # collapses onto the dst centroid, poisoning pred_xy.
    if float((Y ** 2).sum()) < 1e-12:
        return None
    U, S, Vt = np.linalg.svd((Y * w[:, None]).T @ X)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / var
    if not np.isfinite(s) or float(s) <= 1e-6:
        return None
    return s, R, b - s * R @ a
```

### `p6ext/ego.py:56-60` — class `EgoRegime`

```python
class EgoRegime(Enum):
    STATIC = 1
    PLANAR_2D = 2
    TRANSLATION_PARALLAX = 3
    UNOBSERVABLE = 4
```

### `p6ext/ego.py:6-8` — def `_spread`

```python
def _spread(p, wh, grid=3, cells=4):
    c = np.clip((p / np.asarray(wh) * grid).astype(int), 0, grid - 1)
    return len({tuple(x) for x in c}) >= cells
```

### `p6ext/ego.py:153-223` — def `classify_ego_regime`

```python
def classify_ego_regime(prev, cur, background, image_wh, *, noise_px=0.35, min_n=12,
                        min_frac=0.3, min_cells=4, iters=100, seed=0,
                        parallax_norm_px=8.0, gyro_omega=None) -> EgoObs:
    """gyro_omega is reserved: derotation needs a focal length, which is not an input."""
    prev, cur = np.asarray(prev, float), np.asarray(cur, float)
    ok = np.asarray(background, bool) & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    if len(p) < max(min_n, 8):
        return _ego_abstain("insufficient_background_tracks")
    if not _spread(p, image_wh, cells=min_cells):
        return _ego_abstain("insufficient_spread")

    state, T = estimate_ego(prev, cur, background, image_wh, noise=noise_px, min_n=min_n,
                            min_frac=min_frac, iters=iters, seed=seed)
    thr = 3 * noise_px
    # [Build Z8a L1] a successful similarity fit no longer
    # short-circuits unconditionally: a two-depth scene under a
    # lateral pan fits ONE similarity to the dominant plane with
    # frac well below 0.9, and the old code stamped PLANAR_2D and
    # never reached the H/F parallax test.  Short-circuit only on
    # a near-perfect fit (frac >= 0.9 AND median residual below
    # 2*noise); otherwise fall through to H/F and the STATIC/PLANAR
    # observation below survives as the fallback when F cannot
    # prove structured parallax (e.g. a tilted planar wall, whose
    # off-similarity residuals H absorbs -- never abstain there).
    fallback = None
    if state != "unobservable":
        s, R, t = T
        resid = np.linalg.norm(s * p @ R.T + t - c, axis=1)
        frac = float((resid <= thr).mean())
        regime = EgoRegime.STATIC if state == "static" else EgoRegime.PLANAR_2D
        # [Build Z9.5 F6] drift_valid only under the near-perfect
        # criterion: the fallback below survives as a REGIME LABEL
        # when H/F are inconclusive (Z8a L1), but stamping
        # drift_valid=True on a frac<<0.9 similarity made the
        # runner adopt it as THE ego transform (drift compensation
        # + dorsal drift residuals) -- a poor fit trusted as drift.
        _sim_trusted = bool(frac >= 0.9
                            and float(np.median(resid)) < 2 * noise_px)
        fallback = EgoObs(regime, True, T, drift_valid=_sim_trusted,
                          confidence=frac)
        if _sim_trusted:
            return fallback

    rng = np.random.default_rng(seed)
    n_iter = max(iters, 300)
    H, h_in = _ransac(_fit_h, _err_h, p, c, 4, thr, n_iter, rng)
    if H is None:
        return fallback if fallback is not None else _ego_abstain(
            "no_consistent_motion_model")
    if h_in.mean() >= 0.9:          # plane or pure rotation: depth is not observable
        return fallback if fallback is not None else _ego_abstain(
            "planar_or_rotation_degenerate")
    F, f_in = _ransac(_fit_f, _err_f, p, c, 8, thr, n_iter, rng)
    off = f_in & (_err_h(H, p, c) > thr)
    # A degenerate F (plane + a few outliers) cannot collect this many off-plane inliers.
    if F is None or f_in.mean() < 0.7 or off.sum() < max(8, int(0.15 * len(p))):
        return fallback if fallback is not None else _ego_abstain(
            "no_structured_parallax")

    score = float(min(1.0, np.median(_err_h(H, p[off], c[off])) / parallax_norm_px))
    e = np.linalg.svd(F.T)[2][-1]
    foe = (float(e[0] / e[2]), float(e[1] / e[2])) if abs(e[2]) > 1e-6 else None
    # [Build Z9.5 F6] coarse similarity from the F-INLIER set, not
    # all background points: under parallax the LSQ fit over both
    # planes is a mush intermediate; consumers (common-fate ego
    # compensation) need the dominant-plane motion.
    return EgoObs(EgoRegime.TRANSLATION_PARALLAX, True,
                  fit_similarity_2d(p[f_in], c[f_in]),
                  drift_valid=False, parallax_observable=True, parallax_score=score,
                  confidence=float(f_in.mean() * score), foe_xy=foe)
```

### `p6ext/ego.py:11-46` — def `estimate_ego`

```python
def estimate_ego(prev, cur, background, image_wh, noise=0.35, min_n=12,
                 min_frac=0.3, iters=100, seed=0):
    """Returns ('static'|'moving'|'unobservable', (s,R,t) or None)."""
    ok = background & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    none = ("unobservable", None)
    if len(p) < min_n or not _spread(p, image_wh):
        return none

    def good(m):
        return m.sum() >= min_n and m.mean() >= min_frac and _spread(p[m], image_wh)

    mag = np.linalg.norm(c - p, axis=1)
    if np.median(mag) < noise:
        return ("static", (1.0, np.eye(2), np.zeros(2))) if good(mag <= 3 * noise) else none

    def inliers(T):
        s, R, t = T
        return np.linalg.norm(s * p @ R.T + t - c, axis=1) <= 3 * noise

    rng, best = np.random.default_rng(seed), np.zeros(len(p), bool)
    for _ in range(iters):
        i = rng.choice(len(p), 2, replace=False)
        T = fit_similarity_2d(p[i], c[i])
        if T is not None and 0.5 < T[0] < 2 and inliers(T).sum() > best.sum():
            best = inliers(T)
    if not good(best):
        return none
    T = fit_similarity_2d(p[best], c[best])
    if T is None or not good(inliers(T)):
        return none
    s, R, t = T
    q = p[inliers(T)]
    if np.median(np.linalg.norm(s * q @ R.T + t - q, axis=1)) < noise:
        return none
    return "moving", T
```

### `p6ext/figure.py:126-231` — class `FigureConfig`

```python
class FigureConfig:
    """All thresholds of F.

    ``colour_gate``: Lab distance from the running region prototype a
    frontier pixel may have and still join (22 Lab units ~ a clearly
    different surface; measured fur-vs-seed spreads are <10).
    ``texture_gate``: allowance, in L* units, on |local-std(pixel) -
    local region mean local-std| (default 3.0; measured: within-fur
    deviation from local mean p90 ≈ 2, flat-vs-noisy material step
    ≈ 8 — see growth comment).
    ``close_radius``: morphological closing radius (px) bridging
    narrow rejected channels in the surround before hole-filling
    (interior stripe completion).
    ``texture_window``: neighbourhood size (px) of the local texture
    reference.
    ``parallax_hard``: parallax evidence at/above which a pixel is a
    hard depth edge that growth never crosses.
    ``strength_norm``: B.strength value treated as full weight in
    the REPORTING barrier map.
    ``ownership_weights``: per-cue weights of the border-ownership
    gain fusion (enclosure / consistency / parallax depth order).
    ``step_l_gate`` / ``shade_l_gate`` [Build Z7f audit revision]:
    the shading admission pair.  ``step_l_gate`` bounds the L* step
    between the candidate and the MEAN of its admitted 3x3
    neighbours [Build Z7g: the Z7f all-neighbours ``&=`` test let
    one speckle fur pixel veto every valid neighbour; the mean
    keeps the step seal while diluting single-pixel outliers]
    (~15 L*; chroma neighbours are bounded by ``colour_gate``)
    -- a sharp material step seals at the first pixel while a
    gradual ramp walks.  ``shade_l_gate`` bounds cumulative
    |L* - L*_seed| (~35; never > 100), and [Build Z7g] cumulative
    chroma drift from the seed prototype is bounded by the same
    ``colour_gate``: a shading walk may traverse L* but never
    walks hue onto another material.  There is deliberately NO
    global luminance down-weight: the audit showed loosening all
    L* steps everywhere also loosens them at object boundaries.
    ``texture_coh_hi`` / ``texture_coh_min`` [Build Z7f audit
    revision]: the energy-gated ridge block.  A frontier pixel with
    coherence > ``texture_coh_hi`` AND trace above the interior
    noise floor is blocked when its orientation is incoherent with
    the admitted interior neighbourhood (double-angle resultant <
    ``texture_coh_min``).  Dominant-angle matching is absent by
    design.  ``texture_window`` neighbourhoods are read at TWO
    scales for local std (3x3 fine, 9x9 coarse), both gated by
    ``texture_gate``.
    """
    colour_gate: float = 22.0
    texture_gate: float = 3.0
    # [Phase B/Addendum-4] disputed-admission third witness: when
    # the colour claim and the texture claim DISAGREE on a frontier
    # pixel (exactly one passes), the pixel is admitted only if
    # the enclosure wall measurement at the pixel says it sits on
    # the same side as the agreed core (enclosure >= this gate).
    # Both-pass admits as before; both-fail rejects.  texture_gate
    # itself is NOT loosened (measured cat3 floor flood at wider
    # gates).
    dispute_enc_min: float = 0.65
    # [Phase B/Addendum-4 fix] disputed chains are depth-capped:
    # a disputed pixel's chain depth (disputed-only rings from the
    # nearest both-claims-pass pixel) must stay <= this many px.
    # Measured necessities on cat1: the enclosure field saturates
    # (frac>=0.5 almost everywhere) and typed walls also line the
    # object's own outline, so neither alone arbitrates -- but
    # paw/head recoveries sit within a few px of the agreed core
    # while the t40 sofa flood chained tens of px of disputed-only
    # admissions.  Depth bounds the chain; hole-fill still closes
    # interiors beyond the admitted rim.  Calibrated on traces:
    # offline sweep favoured depth5+enc0.8 but that starved the
    # persist chain at t51; shipped depth7 + enc>=0.65 (cat1 mean
    # IoU 0.474->0.541, t40 FN 2715->1021; cat3 t50 IoU 0.233->0.448
    # with FP DOWN 8119->6082, hind leg recovered).
    dispute_max_depth: float = 7.0
    step_l_gate: float = 15.0
    shade_l_gate: float = 35.0
    texture_coh_hi: float = 0.75
    texture_coh_min: float = 0.35
    texture_window: int = 7
    close_radius: int = 2
    parallax_hard: float = 0.8
    parallax_report_weight: float = 0.5
    min_seed_pixels: int = 5
    soft_sigma: float = 1.0         # prob-edge softening (px)
    strength_norm: float = 2.0
    # [Build Z8b Phase 2A] specialist gates (measure-first; see
    # docs/verification/xray_z8b/findings.md probe tables).
    # [Part 4] L5a DELETED: the 3-band DoG spectrum gate (parked
    # since the Step-1 unwind, then verified negative -- step bleed
    # collapsed cat3 recall to 0.000) plus its stacked abstention
    # heuristics are gone, not parked.
    # [Build Z9.5 F9] floor 0.8 -> 0.5: on TEXTURED subjects the
    # consensus likelihood at the crossing pixel measures 0.5-0.7
    # (its Part-2 uniformity term is depressed by texture
    # variance), so the 0.8 floor sealed every textured cast
    # shadow while clean flat scenes read 0.985+.  The allowance
    # stays layered: |du| stability + chroma ratio bounds +
    # seed drift still gate every crossing pixel, and material
    # steps (shadow ~0, chromaticity fails consensus Part 1)
    # stay sealed -- pinned by test.
    shadow_step_shadow_min: float = 0.5   # L4: cast-shadow step allowance, shadow-likelihood floor
    shadow_step_du_max: float = 0.12      # L4: unit-chroma-direction stability for the step allowance
    shade_dir_du_max: float = 0.25        # L4: hue-direction match to seed for drift widening
    shade_dir_cmin: float = 5.0           # L4: chroma-magnitude floor for direction witnesses
    # [Part 4] enc_texture_ridge removed: texture-ridge augmentation
    # is the sole enclosure path (was runner opt-in True).
    ownership_weights: Tuple[Tuple[str, float], ...] = (
        ("enclosure", 1.0), ("consistency", 1.0), ("parallax", 0.7))
```

### `p6ext/figure.py:297-354` — class `SeedFilterConfig`

```python
class SeedFilterConfig:
    """Knobs of the verified-seed core filter (see
    :func:`filter_seed_points`).  ``app_cos_min``: minimum per-pair
    multi-cue descriptor cosine vs the matched bank anchor.
    ``lab_gate``: Lab distance to the belief prototype a candidate
    may have (same units family as FigureConfig.colour_gate, wider
    because a single place sample is noisier than the region median
    it is compared against).  ``link_radius``: single-linkage
    clustering radius (px) for spatial coherence — callers pass the
    place web's support radius (the same scale memory matching
    uses for pairing; adjacent places sit ~one support radius
    apart).  ``core_frac_min``: fraction of a cluster's points that
    must fall inside the warped belief mask for the cluster to count
    as core.  ``dominance_min``: cold-start (no belief)
    largest-cluster share of survivors (strict).  ``border_frac``:
    frame-border strip (fraction of W/H) rejected when enough
    interior candidates remain (runner Z5 precedent).
    ``min_cluster_points``/``min_kept_points``: abstention floors —
    3 points ≈ 39 seed pixels at the default disc radius, above
    build_figure's own 5-pixel floor with margin for one bad point.
    ``enc_min``: minimum enclosure value at a seed point
    (enclosure-supported interior evidence; calibrated on cat1/cat5
    candidate distributions — legitimate kept points measure
    >= 0.33, border/background junk <= 0.12 — cat3 was NOT used).
    ``cold_reacq_cos`` / ``cold_reacq_frac`` [Build Z7g]: a cluster
    OUTSIDE the warped belief mask may still re-acquire when it is
    a verified COLD foreground cluster (see
    :func:`filter_seed_points` step 5)."""
    app_cos_min: float = 0.45
    enc_min: float = 0.30
    lab_gate: float = 34.0
    link_radius: float = 28.0
    core_frac_min: float = 0.5
    dominance_min: float = 0.5
    border_frac: float = 0.02
    min_cluster_points: int = 3
    min_kept_points: int = 3
    cold_reacq_cos: float = 0.65
    cold_reacq_frac: float = 0.80
    # [Build Z8a.1 #6] frame-border "not figure" APPEARANCE witness:
    # the caller summarises the frame-border strip as dominant
    # appearance MODES (greedy cover, each >= border_mode_min_share
    # of strip pixels, medians in Lab).  Candidates within
    # ``border_app_gate`` of any mode match the border background.
    # A single median + dispersion was measured WRONG for this
    # (cat1/cat5 borders are multi-surface: dispersion 17-30 yet
    # uniformly background except a small subject touch), hence
    # modes.  Abstentions: no modes -> absent; one mode covering
    # >= border_fill_share (0.75: dominance, not plurality) of the
    # strip AND matching >= that share of survivors -> the subject
    # likely fills the frame, abstain.  [Measured on cat1 t53: top
    # share 0.51 with a background-majority candidate pool tripped
    # a 0.5 threshold and blocked a correct application; true
    # fills-frame borders are >=0.75 one appearance, and the
    # min_cluster_points fallback below is the second guard.]
    border_app_gate: float = 18.0
    border_mode_min_share: float = 0.15
    border_fill_share: float = 0.75
```

### `p6ext/figure.py:2126-2282` — class `TemporalFigurePersistence`

```python
class TemporalFigurePersistence:
    """Verified-F temporal seed persistence (second seed source).

    Holds the last VERIFIED F mask plus its interior Lab prototype.
    Per frame the caller warps the mask forward with backward-map
    flow (cur->prev) and samples interior core points; those points
    enter :func:`filter_seed_points` gated by the CURRENT frame's
    enclosure and by Lab consistency to the stored prototype, so
    drift onto blanket/blinds/shelf self-terminates.  ``ttl`` bounds
    consecutive unpopped frames: exceeding it drops the state and
    the caller abstains (no coordinate coasting, no Z4-style
    hacks).  Refresh happens ONLY through :meth:`store` on a
    verified pop.  Cold start (no state): no temporal candidates --
    the caller seeds from matched anchors only.
    """
    mask: Optional[np.ndarray] = None
    lab: Optional[np.ndarray] = None
    age: int = 0
    ttl: int = 5

    @property
    def active(self) -> bool:
        return self.mask is not None and bool(np.asarray(self.mask).any())

    def clear(self) -> None:
        self.mask = None
        self.lab = None
        self.age = 0

    def store(self, mask: np.ndarray, image: np.ndarray,
              lab_points: Optional[np.ndarray] = None,
              preserve_lab: bool = False) -> bool:
        """Record a verified F mask + interior Lab prototype.
        Returns False (state untouched) if the mask has no interior
        to prototype from.

        Prototype purity [Build Z7e]: when ``lab_points`` (the
        cold-verified kept seed points of this frame) are given,
        the prototype is the median Lab AT THOSE POINTS -- never
        over the grown mask, whose frontier may have leaked onto
        blanket/blinds (a contaminated prototype would then gate
        temporal points IN instead of out, self-sustaining the
        leak).  Temporal-only pops pass ``preserve_lab=True`` to
        refresh the mask geometry while keeping the pure
        prototype; drifted points then fail the Lab gate and the
        track self-terminates."""
        m = np.asarray(mask, bool)
        if m.ndim != 2 or not m.any():
            return False
        if np.ndim(image) == 3 and np.shape(image)[2] == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab = np.stack(_rgb_to_lab(np.asarray(image)), axis=-1)
        elif np.ndim(image) == 2:
            # [p6ext audit] greyscale: CIE L* prototype (a/b = 0)
            # via the same _rgb_to_lab path -- raw grey medians are
            # NOT L* and gated every temporal point out.
            lab = np.stack(_rgb_to_lab(np.repeat(
                np.asarray(image)[..., None], 3, axis=-1)), axis=-1)
        else:
            lab = None
        proto = None
        if preserve_lab and self.lab is not None:
            proto = self.lab
        elif lab_points is not None and len(lab_points) and lab is not None:
            h, w = m.shape
            pts = np.asarray(lab_points, float)
            xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
            ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
            proto = np.median(lab[ys, xs], axis=0)
        if proto is None:
            core = binary_erosion(m, structure=np.ones((3, 3), bool),
                                  iterations=2)
            src = core if core.any() else m
            if lab is not None:
                proto = np.median(lab[src], axis=0)
            else:
                proto = np.array(
                    [float(np.median(np.asarray(image, float)[src])),
                     0.0, 0.0])
        # [Build Z7e prototype freeze] a later cold refresh may
        # only move the prototype when the new seed Lab agrees
        # with the stored reference (within the seed filter's Lab
        # gate); a far-off candidate (drifted surface) preserves
        # the verified reference instead of re-anchoring onto it.
        if (lab_points is not None and len(lab_points)
                and self.lab is not None and not preserve_lab):
            if float(np.linalg.norm(
                    np.asarray(proto, float) - self.lab)) \
                    > float(SeedFilterConfig().lab_gate):
                proto = self.lab
        self.mask = m.copy()
        self.lab = np.asarray(proto, float)
        # NOTE: age is NOT reset here -- the caller reports the
        # outcome via note_outcome (cold-corroborated pops reset;
        # temporal-only pops age toward TTL expiry).
        return True

    def warp_forward(self, flow_cur_to_prev: np.ndarray) \
            -> Optional[np.ndarray]:
        """Warp the stored mask onto the current grid.  ``flow`` is
        dense backward-map flow (H, W, 2): the prev-frame location
        of current pixel (x, y) is (x + fx, y + fy)."""
        if not self.active:
            return None
        fl = np.asarray(flow_cur_to_prev, float)
        h, w = self.mask.shape
        if fl.shape != (h, w, 2):
            raise ValueError(f"flow shape {fl.shape} != mask {(h, w, 2)}")
        yy, xx = np.mgrid[0:h, 0:w]
        sampled = _sample_bilinear(self.mask.astype(float),
                                   xx + fl[..., 0], yy + fl[..., 1])
        return sampled > 0.5

    def core_points(self, warped: np.ndarray,
                    max_points: int = 48) -> np.ndarray:
        """Interior core candidate points (x, y) from a warped mask:
        eroded-region samples (distance-peak fallback for thin
        masks), stride-capped deterministically."""
        m = np.asarray(warped, bool)
        if m.ndim != 2 or not m.any():
            return np.zeros((0, 2), float)
        core = binary_erosion(m, structure=np.ones((3, 3), bool),
                              iterations=2)
        if not core.any():
            dist = distance_transform_edt(m)
            core = dist >= max(1.0, 0.7 * float(dist.max()))
        ys, xs = np.nonzero(core)
        n = len(xs)
        if n > int(max_points):
            sel = np.linspace(0, n - 1, int(max_points)).round().astype(int)
            xs, ys = xs[sel], ys[sel]
        return np.column_stack([xs.astype(float), ys.astype(float)])

    def note_outcome(self, popped: bool,
                     corroborated: bool = False) -> bool:
        """Age the state by one frame; returns True while it
        survives.

        [Build Z7e decay] only a COLD-CORROBORATED pop (the frame
        contributed bank-matched kept seeds) resets the TTL clock.
        A temporal-only pop -- the stored mask carrying itself --
        ages the state exactly like a failure: after ``ttl``
        consecutive uncorroborated frames the state is dropped and
        the caller abstains, instead of coasting a drifted mask
        forever (measured on cat3: a 29-frame temporal-only carry
        onto the white blanket)."""
        if not self.active:
            return False
        if popped and corroborated:
            self.age = 0
            return True
        self.age += 1
        if self.age > int(self.ttl):
            self.clear()
            return False
        return True
```

### `p6ext/figure.py:998-1052` — def `_enclosure_map`

```python
def _enclosure_map(arr: np.ndarray, is_colour: bool,
                   layers: BoundaryLayers,
                   texture_ridge: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Dense enclosure from a *normalised* composed barrier (HxW
    retained — never collapsed to a scalar here; see
    :func:`_diffuse_enclosure` for why the diffusion is driven
    directly).  Returns (interior [0,1], signed [-1,1]).

    Barrier = max(luminance edge, chroma edge), each normalised to
    [0,1] against the frame's own noise floor + p90 scale:
    ``_edge_magnitude(lum)`` for luminance, and — colour frames —
    ``_normalise_magnitude`` over the *pre-dilation* ``act_col`` map
    (``layers.colour_pre``; pooled ``layers.colour`` only as a
    pre-Z7d fallback).  The Z7c version fed the pooled act_col map
    clipped to [0,1], bypassing all normalisation: cost flooded and
    the enclosure clipped to 1.0 across ~95% of real frames.
    Greyscale frames have no chroma barrier: luminance edge only."""
    if is_colour:
        pl = planes_from_rgb(arr, linear_chroma=True)
        if pl is not None and "lum" in pl:
            lum = np.asarray(pl["lum"], float)
        else:
            # [p6ext audit] fallback: reduce RGB to 2D luminance
            # (_edge_magnitude takes 2D) and scale by dtype BEFORE
            # dividing -- unconditional /255 crushed [0, 1] floats.
            _fb = np.asarray(arr, float)
            if _fb.ndim == 3:
                _fb = _fb.mean(axis=-1)
            if np.asarray(arr).dtype == np.uint8 or \
                    (_fb.size and float(_fb.max()) > 1.5):
                _fb = _fb / 255.0
            lum = _fb
        lum = np.asarray(lum, float)
        edge = _edge_magnitude(lum)
        act = getattr(layers, "colour_pre", None)
        if act is None:
            act = layers.colour  # pre-Z7d layers: pooled fallback
        if act is not None:
            e_col = _normalise_magnitude(np.asarray(act, float))
            edge = np.maximum(edge, e_col)
    else:
        lum = np.asarray(arr, float)
        if np.asarray(arr).dtype == np.uint8 or \
                (lum.size and float(lum.max()) > 1.5):
            lum = lum / 255.0
        edge = _edge_magnitude(lum)
    if texture_ridge:
        # [Build Z8b L6a] ridge-gated texture barrier augmentation.
        # Explicit flag: callers can compute/inspect raw (False) and
        # augmented (True) enclosures independently; raw layers are
        # never mutated.  NEVER raw texture/lstd into the barrier.
        edge = np.maximum(edge, _texture_ridge(arr, layers))
    interior = _diffuse_enclosure(arr.shape[:2], np.clip(edge, 0.0, 1.0))
    signed = (2.0 * interior - 1.0).astype(np.float32)
    return interior, signed
```

### `p6ext/figure.py:1055-1107` — def `_fuse_gain`

```python
def _fuse_gain(enclosure: np.ndarray, growth: np.ndarray,
               depth_order: Optional[np.ndarray],
               weights: Tuple[Tuple[str, float], ...]) -> np.ndarray:
    """Per-pixel border-ownership gain fusion (read-only layer).

    ``enclosure`` in [0, 1] (dense interior field), ``growth`` in
    [0, 1] (soft F-consistency region, 1 inside the grown mask),
    ``depth_order`` signed [-1, 1] or None.  Output prob in [0, 1].

    [Build Z7f audit fix] the previous symmetric log-odds fusion
    let a saturated enclosure (``enc=1.0`` -> +7.60) exactly cancel
    an absent figure (``cons=-1`` -> -7.60), painting the whole
    enclosed background at prob 0.50 (the orange glow), and let
    ``enc=0.0`` (-7.60) punch holes through grown interior.  The
    corrected fusion treats the three cues by their actual type:

    - ``consistency`` (from ``growth``) is the bipolar backbone,
      clipped to [-0.95, +0.95] before logit -- bounded evidence,
      so no single cue can veto the grown region;
    - ``enclosure`` is UNIPOLAR positive support: clipped to
      [0, 0.85] and scaled by 2 (max +1.7 logit at weight 1), never
      negative -- an unenclosed interior pixel loses nothing, and
      an enclosed exterior gains nothing once the growth gate
      (``growth > 0.01``) is off;
    - ``depth_order`` modulates only where growth already exists
      (``growth > 0.05``), preserving ``near != figure``.

    Exterior plateau (growth 0, enclosure 1) now reads
    sigmoid(-2.94) ~= 0.05; grown interior at enclosure 0 reads
    sigmoid(+2.94) ~= 0.95.  Unknown weight names are skipped;
    ``None`` depth order abstains on that cue.  Vectorised;
    scalar-reference parity is unit-tested (< 1e-6)."""
    wmap = dict(weights)
    enc = np.clip(np.asarray(enclosure, np.float64), 0.0, 1.0)
    gro = np.clip(np.asarray(growth, np.float64), 0.0, 1.0)
    cons = np.clip(2.0 * gro - 1.0, -0.95, 0.95)
    lo = np.zeros(enc.shape, np.float64)
    if "consistency" in wmap:
        lo = lo + float(wmap["consistency"]) \
            * np.log((1.0 + cons) / (1.0 - cons))
    if "enclosure" in wmap:
        lo = lo + np.where(
            gro > 0.01,
            float(wmap["enclosure"]) * np.clip(enc, 0.0, 0.85) * 2.0,
            0.0)
    if depth_order is not None and "parallax" in wmap:
        lo = lo + np.where(
            gro > 0.05,
            float(wmap["parallax"])
            * np.clip(np.asarray(depth_order, np.float64), -1.0, 1.0),
            0.0)
    lo = np.clip(lo, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-lo))).astype(np.float32)
```

### `p6ext/figure.py:357-402` — def `border_appearance_modes`

```python
def border_appearance_modes(lab_img, shape, cfg=None):
    """[Build Z8a.1 #6] dominant frame-border appearance modes.

    Greedy cover of the border-strip Lab pixels of ``lab_img``
    (HxWx3): repeatedly take the median of the remainder, keep its
    inliers within ``border_app_gate``; a mode is recorded when its
    share of the whole strip reaches ``border_mode_min_share``.
    Returns a list of (median Lab (3,), share) or None when the
    strip is degenerate.  Shared by the production runner and the
    IoU evaluator so the witness sees identical inputs."""
    cfg = cfg or SeedFilterConfig()
    arr = np.asarray(lab_img, float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    h, w = int(shape[0]), int(shape[1])
    if arr.shape[:2] != (h, w):
        return None
    sw = max(1, int(round(float(cfg.border_frac) * w)))
    sh = max(1, int(round(float(cfg.border_frac) * h)))
    # [Build Z8d Part 1 #3a] mask assembly (corners counted once;
    # the old concatenation double-counted the four corners across
    # the top/bottom and left/right strips, biasing mode shares).
    _smask = np.zeros((h, w), bool)
    _smask[:sh] = True
    _smask[-sh:] = True
    _smask[:, :sw] = True
    _smask[:, -sw:] = True
    strip = arr[_smask]
    total = len(strip)
    if total < 8:
        return None
    modes = []
    rem = strip
    for _ in range(4):
        if len(rem) < max(8, 0.05 * total):
            break
        med = np.median(rem, axis=0)
        d = np.sqrt(((rem - med[None, :]) ** 2).sum(axis=1))
        inl = d <= float(cfg.border_app_gate)
        if float(inl.mean()) < 0.05:
            break
        share = float(inl.mean()) * (len(rem) / max(total, 1))
        if share >= float(cfg.border_mode_min_share):
            modes.append((np.median(rem[inl], axis=0), share))
        rem = rem[~inl]
    return modes or None
```
